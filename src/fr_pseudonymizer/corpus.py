"""Seeded generator of synthetic French documents with gold PII annotations.

Every value is invented: names come from small built-in lists, identifiers are
random but carry valid checksums (a NIR with a wrong key would be a gift to the
regex baseline). Each template mixes real PII with *decoys* that look like PII
but are not: SIREN numbers, order references, appointment dates, a school named
after a writer. The same seed always yields the same corpus.
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
from collections.abc import Callable, Iterator
from pathlib import Path

from pydantic import BaseModel

from fr_pseudonymizer.entities import EntityType, Span
from fr_pseudonymizer.validators import iban_check_digits, luhn_check_digit, nir_key

FIRST_NAMES_F = [
    "Camille",
    "Léa",
    "Manon",
    "Chloé",
    "Inès",
    "Sarah",
    "Julie",
    "Claire",
    "Rose",
    "Marine",
    "Aïcha",
    "Fatou",
    "Nathalie",
    "Sophie",
    "Élodie",
    "Marie-Claire",
    "Anne-Sophie",
    "Yasmine",
    "Océane",
    "Margaux",
    "Lina",
    "Agnès",
    "Brigitte",
    "Hélène",
    "Mélanie",
    "Laure",
]
FIRST_NAMES_M = [
    "Lucas",
    "Hugo",
    "Thomas",
    "Nicolas",
    "Pierre",
    "Julien",
    "Mehdi",
    "Karim",
    "Antoine",
    "Jean-Baptiste",
    "Jean-Marc",
    "Mamadou",
    "Yanis",
    "Théo",
    "Mathis",
    "Olivier",
    "François",
    "Stéphane",
    "Rémi",
    "Bastien",
    "Loïc",
    "Quentin",
    "Sébastien",
    "Guillaume",
    "Adrien",
    "Victor",
]
LAST_NAMES = [
    "Martin",
    "Bernard",
    "Dubois",
    "Durand",
    "Lefebvre",
    "Moreau",
    "Laurent",
    "Simon",
    "Michel",
    "Garcia",
    "Petit",
    "Roux",
    "Boulanger",
    "Marchand",
    "Fontaine",
    "Chevalier",
    "Le Gall",
    "Le Goff",
    "N'Diaye",
    "Nguyen",
    "Benali",
    "Haddad",
    "Da Silva",
    "Ferreira",
    "Lemaire",
    "Dumont",
    "Leclerc",
    "Gauthier",
    "Perrin",
    "Morel",
    "Rousseau",
    "Vasseur",
    "Kowalski",
    "Traoré",
    "Lambert",
    "Bonnet",
    "Mercier",
    "Picard",
    "Caron",
    "Lacroix",
]
STREETS = [
    ("rue", "des Lilas"),
    ("rue", "Jeanne d'Arc"),
    ("avenue", "du Général Leclerc"),
    ("boulevard", "de la République"),
    ("rue", "du Gros-Horloge"),
    ("place", "Saint-Marc"),
    ("chemin", "des Vignes"),
    ("allée", "des Tilleuls"),
    ("impasse", "du Moulin"),
    ("rue", "Victor Hugo"),
    ("quai", "de la Seine"),
    ("route", "de Paris"),
    ("rue", "de l'Église"),
    ("avenue", "Jean Jaurès"),
    ("rue", "Pasteur"),
]
CITIES = [
    ("76000", "Rouen"),
    ("76600", "Le Havre"),
    ("14000", "Caen"),
    ("75011", "Paris"),
    ("69003", "Lyon"),
    ("13008", "Marseille"),
    ("33000", "Bordeaux"),
    ("59000", "Lille"),
    ("44000", "Nantes"),
    ("35000", "Rennes"),
    ("31000", "Toulouse"),
    ("67000", "Strasbourg"),
    ("27000", "Évreux"),
    ("76200", "Dieppe"),
    ("20000", "Ajaccio"),
]
HEALTH = [
    "diabète de type 2",
    "asthme sévère",
    "épisode dépressif",
    "sclérose en plaques",
    "hypertension artérielle",
    "lombalgie chronique",
    "cancer du sein",
    "trouble bipolaire",
    "fracture du poignet",
    "maladie de Crohn",
    "épilepsie",
    "burn-out",
    "hernie discale",
    "insuffisance rénale",
    "polyarthrite rhumatoïde",
]
TREATMENTS = [
    "séances de kinésithérapie",
    "séances d'orthophonie",
    "cure thermale",
    "soins dentaires",
]
SYMPTOMS = ["douleurs abdominales", "vertiges", "troubles du sommeil", "maux de tête"]
MONTHS = [
    "janvier",
    "février",
    "mars",
    "avril",
    "mai",
    "juin",
    "juillet",
    "août",
    "septembre",
    "octobre",
    "novembre",
    "décembre",
]
MAIL_DOMAINS = ["gmail.com", "orange.fr", "free.fr", "laposte.net", "outlook.fr", "exemple.fr"]
COMPANIES = [
    "Normandie Logistique",
    "Atelier Seine",
    "Boulangerie du Port",
    "Optique Martin & Fils",
]


class Document(BaseModel):
    id: str
    domain: str
    text: str
    spans: list[Span]


Value = tuple[str, EntityType | None]


def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


class _Faker:
    """Tiny seeded fake-data source with valid checksums."""

    def __init__(self, rng: random.Random) -> None:
        self.r = rng

    def person(self) -> tuple[str, str, str]:
        gender = self.r.choice("FM")
        first = self.r.choice(FIRST_NAMES_F if gender == "F" else FIRST_NAMES_M)
        return gender, first, self.r.choice(LAST_NAMES)

    def email(self, first: str, last: str) -> str:
        f, ln = _ascii(first).replace(" ", ""), _ascii(last).replace(" ", "").replace("'", "")
        user = self.r.choice(
            [f"{f}.{ln}", f"{f[0]}{ln}", f"{f}{ln}{self.r.randint(1, 99)}", f"{ln}.{f}"]
        )
        return f"{user}@{self.r.choice(MAIL_DOMAINS)}"

    def phone(self) -> str:
        first = self.r.choice("1234567")
        pairs = [f"{self.r.randint(0, 99):02d}" for _ in range(4)]
        style = self.r.randrange(5)
        if style == 0:
            return f"0{first} " + " ".join(pairs)
        if style == 1:
            return f"0{first}." + ".".join(pairs)
        if style == 2:
            return f"0{first}" + "".join(pairs)
        if style == 3:
            return f"+33 {first} " + " ".join(pairs)
        return f"+33{first}" + "".join(pairs)

    def nir(self, gender: str, year: int, month: int) -> str:
        dept = self.r.choice(["76", "75", "14", "27", "69", "13", "59", "2A", "2B", "33"])
        body = f"{1 if gender == 'M' else 2}{year % 100:02d}{month:02d}{dept}"
        body += f"{self.r.randint(1, 999):03d}{self.r.randint(1, 999):03d}"
        key = f"{nir_key(body):02d}"
        if self.r.random() < 0.5:
            return f"{body[0]} {body[1:3]} {body[3:5]} {body[5:7]} {body[7:10]} {body[10:13]} {key}"
        return body + key

    def iban(self) -> str:
        bban = "".join(str(self.r.randint(0, 9)) for _ in range(23))
        raw = "FR" + iban_check_digits("FR", bban) + bban
        if self.r.random() < 0.7:
            return " ".join(raw[i : i + 4] for i in range(0, len(raw), 4))
        return raw

    def card(self) -> str:
        partial = self.r.choice(["4", "51", "53", "55"])
        partial += "".join(str(self.r.randint(0, 9)) for _ in range(15 - len(partial)))
        digits = partial + luhn_check_digit(partial)
        return " ".join(digits[i : i + 4] for i in range(0, 16, 4))

    def address(self) -> str:
        kind, name = self.r.choice(STREETS)
        number = str(self.r.randint(1, 180)) + self.r.choice(["", "", "", " bis"])
        cp, city = self.r.choice(CITIES)
        style = self.r.randrange(6)
        if style == 1:  # postcode on its own line, as on an envelope
            return f"{number} {kind} {name}\n{cp} {city.upper()}"
        if style == 2:  # building / flat before the street
            residence = self.r.choice(
                ["Résidence Les Érables, bât. B", "Appt 12, 3e étage", "Lot. Les Hauts"]
            )
            return f"{residence}, {number} {kind} {name}, {cp} {city}"
        if style == 3:  # abbreviated street type
            short = {"avenue": "av.", "boulevard": "bd", "allée": "all.", "impasse": "imp."}
            return f"{number}, {short.get(kind, kind)} {name} {cp} {city}"
        if style == 4:  # no street number, lieu-dit style
            return f"lieu-dit {self.r.choice(['La Croix Blanche', 'Le Bois Normand', 'Les Mares'])}, {cp} {city}"
        return f"{number} {kind} {name}, {cp} {city}"

    def birth(self) -> tuple[str, int, int]:
        year, month, day = self.r.randint(1950, 2004), self.r.randint(1, 12), self.r.randint(1, 28)
        if self.r.random() < 0.6:
            return f"{day:02d}/{month:02d}/{year}", year, month
        return f"{'1er' if day == 1 else day} {MONTHS[month - 1]} {year}", year, month

    def siren(self) -> str:
        partial = "".join(str(self.r.randint(0, 9)) for _ in range(8))
        d = partial + luhn_check_digit(partial)
        return f"{d[:3]} {d[3:6]} {d[6:]}"

    def date(self) -> str:
        return f"{self.r.randint(1, 28):02d}/{self.r.randint(1, 12):02d}/2025"

    def order(self) -> str:
        return f"CMD-2025-{self.r.randint(1000, 99999):06d}"

    def amount(self) -> str:
        return f"{self.r.randint(12, 4800)},{self.r.randint(0, 99):02d} €"


def _people(f: _Faker, n: int) -> dict[str, Value]:
    """Slots for n people: pN (full name), pN_first, pN_last, pN_upper (NOM Prénom), mailN..."""
    values: dict[str, Value] = {}
    for i in range(1, n + 1):
        gender, first, last = f.person()
        birth, year, month = f.birth()
        values |= {
            f"p{i}": (f"{first} {last}", EntityType.PERSON),
            f"p{i}_first": (first, EntityType.PERSON),
            f"p{i}_first_lc": (first.lower(), EntityType.PERSON),
            f"p{i}_last": (last, EntityType.PERSON),
            f"p{i}_upper": (f"{last.upper()} {first}", EntityType.PERSON),
            f"p{i}_title": ("Mme" if gender == "F" else "M.", None),
            f"mail{i}": (f.email(first, last), EntityType.EMAIL),
            f"tel{i}": (f.phone(), EntityType.PHONE),
            f"nir{i}": (f.nir(gender, year, month), EntityType.NIR),
            f"dob{i}": (birth, EntityType.BIRTH_DATE),
            f"addr{i}": (f.address(), EntityType.ADDRESS),
            f"health{i}": (f.r.choice(HEALTH), EntityType.HEALTH),
        }
    return values


def _common(f: _Faker) -> dict[str, Value]:
    return {
        "iban": (f.iban(), EntityType.IBAN),
        "card": (f.card(), EntityType.CARD),
        # decoys: look like PII, are not personal data
        "siren": (f.siren(), None),
        "date": (f.date(), None),
        "date2": (f.date(), None),
        "order": (f.order(), None),
        "amount": (f.amount(), None),
        "company": (f.r.choice(COMPANIES), None),
        "treatment": (f.r.choice(TREATMENTS), EntityType.HEALTH),
        "symptom": (f.r.choice(SYMPTOMS), EntityType.HEALTH),
        "hotline": ("09 69 32 15 15", None),  # a company switchboard, not a person: see README
    }


# Each template: (domain, text). Slots in {braces}. Decoy slots have no entity type.
TEMPLATES: list[tuple[str, str]] = [
    (
        "hr",
        """Objet : arrêt de travail

Bonjour,

{p1_title} {p1} nous a transmis un arrêt de travail du {date} au {date2} pour {health1}. Merci de mettre à jour son dossier et de prévenir son manager, {p2}.

N° de sécurité sociale : {nir1}
Cordialement,
Service RH — {company}""",
    ),
    (
        "insurance",
        """Demande de remboursement mutuelle

Adhérent : {p1_upper}
Né(e) le {dob1}
NIR : {nir1}
Adresse : {addr1}

Motif : {treatment} suite à {health1}. Montant engagé : {amount}.
Remboursement à effectuer sur l'IBAN {iban}.""",
    ),
    (
        "support",
        """Bonjour,

Je n'ai toujours pas reçu ma commande {order} passée le {date}. J'ai été débité de {amount} sur ma carte {card}.
Vous pouvez me joindre au {tel1} ou par mail : {mail1}.

Merci,
{p1}""",
    ),
    (
        "chat",
        """[09:12] {p1_first_lc}: salut, t'as vu le mail de {p2_first} ?
[09:13] {p3_first}: oui, arrêt jusqu'à lundi, {health2} apparemment
[09:13] {p1_first_lc}: ah mince. je l'appelle au {tel2} pour voir
[09:14] {p3_first}: le client de {company} attend toujours, SIREN {siren}, je lui ai dit de rappeler le standard au {hotline}""",
    ),
    (
        "medical",
        """COMPTE RENDU DE CONSULTATION — {date}

Patient(e) : {p1_title} {p1}, né(e) le {dob1}
Médecin traitant : Dr {p2_last}

Antécédents : {health1}. Pas d'allergie connue.
Le patient signale depuis trois semaines des {symptom} ; hypothèse principale : {health2}.
Prochain rendez-vous le {date2} au cabinet. Contact : {tel1}.""",
    ),
    (
        "gdpr",
        """Objet : demande d'accès à mes données (article 15 RGPD)

Madame, Monsieur,

Je soussigné(e) {p1}, domicilié(e) au {addr1}, souhaite obtenir une copie de l'ensemble des données personnelles me concernant détenues par {company}.
Vous trouverez ci-joint la copie de ma pièce d'identité. Ma date de naissance est le {dob1}.

Réponse attendue à {mail1}.
{p1}""",
    ),
    (
        "payroll",
        """BULLETIN DE PAIE — période du {date} au {date2}
Employeur : {company} — SIREN {siren}

Salarié : {p1_upper}
N° SS : {nir1}
Adresse : {addr1}
Net à payer : {amount}, versé par virement sur {iban}""",
    ),
    (
        "bank",
        """Bonjour {p1_first},

Suite à notre échange, je vous confirme la mise en place du prélèvement mensuel de {amount} à partir du {date}. Compte débité : {iban}.
Pour toute question, votre conseillère {p2} reste joignable au {tel2} ou à {mail2}.

Bien à vous,
{p2}""",
    ),
    (
        "meeting",
        """Compte rendu — réunion d'équipe du {date}
Présents : {p1}, {p2}, {p3}
Excusé : {p4_first} (congés)

1. Le projet {company} est livré. {p2_first} présente les chiffres : {amount} facturés.
2. {p3_first} reprend le suivi de la commande {order}.
3. Prochaine réunion le {date2} au lycée Victor-Hugo, salle Pierre Curie.""",
    ),
    (
        "claim",
        """Déclaration de sinistre

Assuré : {p1_title} {p1_last}
Domicile : {addr1}
Date de naissance : {dob1}
Téléphone : {tel1}

Le {date}, un dégât des eaux s'est produit dans l'appartement du dessus, occupé par {p2}. Celui-ci est joignable au {tel2}. Montant estimé des dégâts : {amount}.""",
    ),
    (
        "school",
        """Fiche d'inscription — année 2025-2026

Élève : {p1_first} {p1_last}, né(e) le {dob1}
Responsable légal : {p2}
Adresse : {addr2}
Mail : {mail2} — Portable : {tel2}

Information médicale (PAI) : {health1}. Traitement à conserver à l'infirmerie.""",
    ),
    (
        "invoice",
        """FACTURE — commande {order}
{company} — SIREN {siren}

Client : {p1}
Livraison : {addr1}
Total TTC : {amount}
Paiement par carte se terminant par 4421 le {date}. Échéance : {date2}.
Service client : {hotline}""",
    ),
    (
        "cv",
        """{p1_upper}
{addr1} · {tel1} · {mail1}

EXPÉRIENCE
2021-2025 — Développeuse back-end, {company}
2018-2021 — Analyste, Banque de Normandie

FORMATION
Master informatique, Université de Rouen — mention bien""",
    ),
    (
        "negative",
        """Note de service — {date}

La réunion trimestrielle de {company} se tiendra le {date2} dans l'amphithéâtre Jules Verne. La commande {order} de mobilier sera livrée avant. Budget validé : {amount}. Standard : {hotline}. Merci de confirmer votre présence auprès de l'accueil.""",
    ),
    (
        "email",
        """De : {mail1}
À : {mail2}
Objet : Re: dossier {order}

Bonjour {p2_first},

Comme convenu au téléphone, je t'envoie le RIB de {p3} pour le remboursement : {iban}.
Nouvelle adresse depuis le mois dernier : {addr3}.

{p1_first}
{tel1}""",
    ),
]

_SLOT = re.compile(r"\{(\w+)\}")


def _render(template: str, values: dict[str, Value]) -> tuple[str, list[Span]]:
    parts: list[str] = []
    spans: list[Span] = []
    pos = 0
    cursor = 0
    for m in _SLOT.finditer(template):
        literal = template[cursor : m.start()]
        parts.append(literal)
        pos += len(literal)
        text, etype = values[m.group(1)]
        if etype is not None:
            spans.append(Span(start=pos, end=pos + len(text), type=etype, text=text))
        parts.append(text)
        pos += len(text)
        cursor = m.end()
    parts.append(template[cursor:])
    return "".join(parts), spans


def generate(n: int = 150, seed: int = 2026) -> list[Document]:
    """Generate ``n`` annotated documents. Deterministic for a given seed."""
    rng = random.Random(seed)
    faker = _Faker(rng)
    docs: list[Document] = []
    for i in range(n):
        domain, template = (
            TEMPLATES[i % len(TEMPLATES)] if i < len(TEMPLATES) else rng.choice(TEMPLATES)
        )
        values = _people(faker, 4) | _common(faker)
        text, spans = _render(template, values)
        docs.append(Document(id=f"doc-{i:04d}", domain=domain, text=text, spans=spans))
    return docs


def save(docs: list[Document], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for doc in docs:
            fh.write(doc.model_dump_json() + "\n")


def load(path: Path) -> list[Document]:
    return list(iter_jsonl(path, Document.model_validate_json))


def iter_jsonl[T](path: Path, parse: Callable[[str], T]) -> Iterator[T]:
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield parse(line)


def stats(docs: list[Document]) -> dict[str, int]:
    counts: dict[str, int] = {t.value: 0 for t in EntityType}
    for doc in docs:
        for span in doc.spans:
            counts[span.type.value] += 1
    return counts


if __name__ == "__main__":  # pragma: no cover
    print(json.dumps(stats(generate()), indent=2))
