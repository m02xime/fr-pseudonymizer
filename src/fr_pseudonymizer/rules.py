"""Deterministic detector: regexes plus checksum validation.

Strong on identifiers with a control key (NIR, IBAN, card) or a rigid format
(e-mail, phone). The PERSON / ADDRESS / BIRTH_DATE patterns are deliberately the
kind of heuristics a team writes before reaching for a model: they need a cue
("Mme", "né le", "rue") and miss everything else. HEALTH has no rule at all.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from fr_pseudonymizer.entities import Detection, EntityType, Span, resolve_overlaps
from fr_pseudonymizer.validators import iban_checksum_ok, is_valid_nir, luhn_ok

_UPPER = "A-ZÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŸ"
_LOWER = "a-zàâäçéèêëîïôöùûüÿœ"
_NAME = rf"[{_UPPER}][{_LOWER}]+(?:-[{_UPPER}][{_LOWER}]+)?|[{_UPPER}]{{2,}}(?:-[{_UPPER}]{{2,}})?"
_MONTHS = "janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|septembre|octobre|novembre|décembre|decembre"
_DATE = (
    rf"\d{{1,2}}[/.-]\d{{1,2}}[/.-](?:\d{{4}}|\d{{2}})|\d{{1,2}}(?:er)?\s+(?:{_MONTHS})\s+\d{{4}}"
)
_STREET_TYPES = "rue|avenue|av\\.|boulevard|bd|place|chemin|allée|allee|impasse|quai|route|cours|square|résidence"
_STREET_WORD = (
    rf"(?:(?:(?:de|du|des|la|le|les|aux?|et|sur|en)\b|l'|d'|l’|d’)\s*|[{_UPPER}][\w'’-]*\s*)"
)


@dataclass(frozen=True)
class _Pattern:
    type: EntityType
    regex: re.Pattern[str]
    group: int = 0
    check: Callable[[str], bool] | None = None


_PATTERNS: tuple[_Pattern, ...] = (
    _Pattern(EntityType.EMAIL, re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)*\.[a-zA-Z]{2,}\b")),
    _Pattern(
        EntityType.IBAN,
        re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b"),
        check=iban_checksum_ok,
    ),
    _Pattern(
        EntityType.NIR,
        re.compile(
            r"(?<![\dA-Z])[1-478][ ]?\d{2}[ ]?\d{2}[ ]?(?:\d{2}|2A|2B)[ ]?\d{3}[ ]?\d{3}[ ]?\d{2}(?!\d)"
        ),
        check=is_valid_nir,
    ),
    _Pattern(
        EntityType.CARD,
        re.compile(r"(?<!\d)\d{4}(?:[ -]?\d{4}){3}(?!\d)"),
        check=luhn_ok,
    ),
    _Pattern(
        EntityType.PHONE,
        re.compile(
            r"(?<![\d+])(?:(?:\+|00)33[ .]?\(?0?\)?[ .]?[1-9]|0[1-9])(?:[ .-]?\d{2}){4}(?!\d)"
        ),
    ),
    _Pattern(
        EntityType.PERSON,
        re.compile(
            rf"\b(?:M\.|Mme|Mlle|Madame|Monsieur|Mademoiselle|Dr\.?|Docteur|Pr\.?|Professeur|Me)"
            rf"[ ]+((?:{_NAME})(?:[ ](?:{_NAME})){{0,2}})"
        ),
        group=1,
    ),
    _Pattern(
        EntityType.BIRTH_DATE,
        re.compile(
            rf"(?:\bnée?|\bné\(e\)|date de naissance|DDN)\s*:?\s*(?:le\s+)?({_DATE})",
            re.IGNORECASE,
        ),
        group=1,
    ),
    _Pattern(
        EntityType.ADDRESS,
        re.compile(
            rf"\b\d{{1,4}}(?:\s?(?:bis|ter))?,?\s+(?i:{_STREET_TYPES})\s+{_STREET_WORD}{{1,6}}"
            rf"(?:,?\s*\d{{5}}\s+[{_UPPER}][\w'’-]*(?:[ -][{_UPPER}][\w'’-]*){{0,2}})?",
        ),
    ),
)


class RuleDetector:
    """Regex + checksum detector. Pure, fast, free."""

    name = "rules"

    def __init__(self, types: Iterable[EntityType] | None = None) -> None:
        self.types = frozenset(types) if types is not None else frozenset(EntityType)

    def detect(self, text: str) -> Detection:
        t0 = time.perf_counter()
        return Detection(spans=self.find(text), latency_s=time.perf_counter() - t0)

    def find(self, text: str) -> list[Span]:
        spans: list[Span] = []
        for pattern in _PATTERNS:
            if pattern.type not in self.types:
                continue
            for match in pattern.regex.finditer(text):
                start, end = match.span(pattern.group)
                value = text[start:end].rstrip(" ,.")
                end = start + len(value)
                if not value or (pattern.check is not None and not pattern.check(value)):
                    continue
                spans.append(Span(start=start, end=end, type=pattern.type, text=value))
        return resolve_overlaps(spans)
