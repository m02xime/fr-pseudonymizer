"""Replace detected spans with stable placeholders, and put the originals back.

Typical use: pseudonymize a support ticket, send it to any third-party model,
then restore the names in the answer. The mapping never leaves your process.
"""

from __future__ import annotations

import re
from typing import Protocol

from pydantic import BaseModel

from fr_pseudonymizer.entities import STRUCTURED_TYPES, Detection, EntityType, Span
from fr_pseudonymizer.validators import compact


class Detector(Protocol):
    name: str

    def detect(self, text: str) -> Detection: ...


class PseudonymizedText(BaseModel):
    text: str
    mapping: dict[str, str]  # placeholder -> original value
    spans: list[Span]


def _key(span: Span) -> str:
    """Normalisation so that '06 12 34 56 78' and '0612345678' share one placeholder."""
    if span.type in STRUCTURED_TYPES:
        return f"{span.type}:{compact(span.text).casefold()}"
    return f"{span.type}:{' '.join(span.text.split()).casefold()}"


def pseudonymize_spans(text: str, spans: list[Span]) -> PseudonymizedText:
    counters: dict[EntityType, int] = {}
    by_key: dict[str, str] = {}
    mapping: dict[str, str] = {}
    out: list[str] = []
    cursor = 0
    for span in sorted(spans, key=lambda s: s.start):
        if span.start < cursor:  # overlap: widen the previous mask rather than leak the tail
            cursor = max(cursor, span.end)
            continue
        key = _key(span)
        if key not in by_key:
            counters[span.type] = counters.get(span.type, 0) + 1
            placeholder = f"[{span.type}_{counters[span.type]}]"
            by_key[key] = placeholder
            mapping[placeholder] = span.text
        out.append(text[cursor : span.start])
        out.append(by_key[key])
        cursor = span.end
    out.append(text[cursor:])
    return PseudonymizedText(text="".join(out), mapping=mapping, spans=spans)


_PLACEHOLDER = re.compile(r"\[(?:" + "|".join(t.value for t in EntityType) + r")_\d+\]")


def restore(text: str, mapping: dict[str, str]) -> str:
    """Inverse of pseudonymization: put original values back in place of placeholders."""
    return _PLACEHOLDER.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)


class Pseudonymizer:
    def __init__(self, detector: Detector) -> None:
        self.detector = detector

    def pseudonymize(self, text: str) -> PseudonymizedText:
        return pseudonymize_spans(text, self.detector.detect(text).spans)
