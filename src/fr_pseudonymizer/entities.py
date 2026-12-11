"""Core data types shared by detectors, the corpus generator and the eval harness."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class EntityType(StrEnum):
    """Kinds of personal data the pseudonymizer looks for.

    The first five carry a checksum or a strict format, so deterministic rules
    handle them well. The last four need context: that is where an LLM helps.
    """

    EMAIL = "EMAIL"
    PHONE = "PHONE"
    NIR = "NIR"  # French social security number (numéro de sécurité sociale)
    IBAN = "IBAN"
    CARD = "CARD"  # payment card number
    PERSON = "PERSON"
    ADDRESS = "ADDRESS"
    BIRTH_DATE = "BIRTH_DATE"
    HEALTH = "HEALTH"  # medical condition, treatment or disability (GDPR art. 9)


STRUCTURED_TYPES: frozenset[EntityType] = frozenset(
    {EntityType.EMAIL, EntityType.PHONE, EntityType.NIR, EntityType.IBAN, EntityType.CARD}
)
CONTEXTUAL_TYPES: frozenset[EntityType] = frozenset(EntityType) - STRUCTURED_TYPES


class Span(BaseModel):
    """A typed character range ``text[start:end]``."""

    model_config = ConfigDict(frozen=True)

    start: int = Field(ge=0)
    end: int = Field(gt=0)
    type: EntityType
    text: str

    def overlaps(self, other: Span) -> bool:
        return self.start < other.end and other.start < self.end

    @property
    def length(self) -> int:
        return self.end - self.start


def resolve_overlaps(spans: list[Span]) -> list[Span]:
    """Keep a non-overlapping subset, preferring longer spans, then earlier ones."""
    kept: list[Span] = []
    for span in sorted(spans, key=lambda s: (-s.length, s.start)):
        if not any(span.overlaps(k) for k in kept):
            kept.append(span)
    return sorted(kept, key=lambda s: s.start)


class Usage(BaseModel):
    """Token usage and cost of one model call."""

    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0


class Detection(BaseModel):
    """What a detector returns for one text."""

    spans: list[Span]
    latency_s: float = 0.0
    usage: Usage | None = None
