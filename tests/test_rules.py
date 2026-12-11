from fr_pseudonymizer.entities import EntityType
from fr_pseudonymizer.rules import RuleDetector
from fr_pseudonymizer.validators import nir_key

TEXT = (
    "Mme Camille Durand, née le 03/04/1985, NIR 2 85 04 76 540 123 {key}, "
    "habite 12 rue des Lilas, 76000 Rouen. Tél. 06 12 34 56 78, camille.durand@exemple.fr. "
    "IBAN FR76 3000 6000 0112 3456 7890 189, carte 4111 1111 1111 1111."
)


def _text() -> str:
    return TEXT.format(key=f"{nir_key('2850476540123'):02d}")


def test_finds_every_type_with_a_cue() -> None:
    found = {(s.type, s.text) for s in RuleDetector().find(_text())}
    assert (EntityType.PERSON, "Camille Durand") in found
    assert (EntityType.BIRTH_DATE, "03/04/1985") in found
    assert (EntityType.ADDRESS, "12 rue des Lilas, 76000 Rouen") in found
    assert (EntityType.PHONE, "06 12 34 56 78") in found
    assert (EntityType.EMAIL, "camille.durand@exemple.fr") in found
    assert (EntityType.IBAN, "FR76 3000 6000 0112 3456 7890 189") in found
    assert (EntityType.CARD, "4111 1111 1111 1111") in found
    assert any(t == EntityType.NIR for t, _ in found)


def test_checksums_reject_lookalikes() -> None:
    text = (
        "Facture 1 85 05 76 540 123 00, "
        "IBAN FR00 1234 5678 9012 3456 7890 123, ref 1234 5678 9012 3456"
    )
    types = {s.type for s in RuleDetector().find(text)}
    assert EntityType.NIR not in types
    assert EntityType.IBAN not in types
    assert EntityType.CARD not in types


def test_names_do_not_cross_lines() -> None:
    spans = RuleDetector().find("Assuré : M. Moreau\nDomicile : inconnu")
    assert [s.text for s in spans] == ["Moreau"]


def test_type_filter() -> None:
    spans = RuleDetector(types={EntityType.EMAIL}).find(_text())
    assert {s.type for s in spans} == {EntityType.EMAIL}
