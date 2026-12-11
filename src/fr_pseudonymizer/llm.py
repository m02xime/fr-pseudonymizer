"""Claude-based detectors.

``ClaudeDetector`` asks Claude for every entity type. ``HybridDetector`` lets the
checksum rules handle identifiers first and *masks them before the call*, so a
NIR or an IBAN never reaches the model provider; Claude only sees the text it
is actually needed for (names, addresses, birth dates, health data).

The model returns the entity strings verbatim through structured outputs; we
locate them in the text ourselves. Character offsets produced by a model are
unreliable, string search is not.
"""

from __future__ import annotations

import re
import time
from collections.abc import Iterable
from typing import Literal

import anthropic
from pydantic import BaseModel, Field

from fr_pseudonymizer.entities import (
    CONTEXTUAL_TYPES,
    STRUCTURED_TYPES,
    Detection,
    EntityType,
    Span,
    Usage,
    resolve_overlaps,
)
from fr_pseudonymizer.pricing import cost_usd
from fr_pseudonymizer.pseudonymize import pseudonymize_spans
from fr_pseudonymizer.rules import RuleDetector

DEFAULT_MODEL = "claude-opus-5-5"
Effort = Literal["low", "medium", "high", "xhigh", "max"]

# Server-side refusal fallback is available on these models (not on Haiku).
_FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"

TYPE_GUIDE: dict[EntityType, str] = {
    EntityType.PERSON: (
        "first and/or last name of a natural person, in any case or order "
        "('Camille', 'DURAND Léa', 'jb'). Exclude titles (M., Mme, Dr). Do not tag people "
        "only present in the name of a street, school, room or building ('lycée Victor-Hugo')."
    ),
    EntityType.EMAIL: "personal e-mail address.",
    EntityType.PHONE: "phone number of a person. A company switchboard or hotline is not personal data.",
    EntityType.NIR: "French social security number (13 digits + 2-digit key, spaces allowed).",
    EntityType.IBAN: "bank account number (IBAN).",
    EntityType.CARD: "full payment card number (not the last 4 digits alone).",
    EntityType.ADDRESS: (
        "postal address of a person: street number, street, and postcode + city when present, "
        "as one entity."
    ),
    EntityType.BIRTH_DATE: "date of birth of a person (only the date). Other dates are not personal data.",
    EntityType.HEALTH: (
        "health data under GDPR art. 9: a disease, diagnosis, symptom, treatment or disability "
        "attached to a person ('diabète de type 2', 'burn-out'). Only the condition phrase."
    ),
}

SYSTEM_PROMPT = """You find personal data in French documents so it can be pseudonymized before the document is shared.

Report every piece of personal data about a natural person, using these types:
{types}

Rules:
- Copy each entity verbatim, character for character, exactly as it appears in the document. Do not normalise case, spacing or accents.
- List each distinct string once; it will be masked everywhere it occurs.
- Company names, SIREN/SIRET numbers, order or invoice references, amounts and generic dates are not personal data.
- Placeholders like [NIR_1] are already masked: ignore them.
- When unsure whether something identifies a person, include it: a missed entity is a data leak, an extra one only costs a little readability."""


class ExtractedEntity(BaseModel):
    type: EntityType
    text: str = Field(description="The entity copied verbatim from the document.")


class Extraction(BaseModel):
    entities: list[ExtractedEntity]


def build_system_prompt(types: Iterable[EntityType]) -> str:
    lines = "\n".join(f"- {t.value}: {TYPE_GUIDE[t]}" for t in EntityType if t in set(types))
    return SYSTEM_PROMPT.format(types=lines)


def locate(
    text: str, entities: Iterable[ExtractedEntity], allowed: frozenset[EntityType]
) -> list[Span]:
    """Find every occurrence of each returned string; tolerate whitespace and case drift."""
    spans: list[Span] = []
    for ent in entities:
        needle = ent.text.strip()
        if ent.type not in allowed or len(needle) < 2:
            continue
        pattern = r"\s+".join(re.escape(part) for part in needle.split())
        matches = list(re.finditer(rf"(?<!\w){pattern}(?!\w)", text))
        if not matches:
            matches = list(re.finditer(rf"(?<!\w){pattern}(?!\w)", text, re.IGNORECASE))
        spans.extend(
            Span(start=m.start(), end=m.end(), type=ent.type, text=m.group(0)) for m in matches
        )
    return resolve_overlaps(spans)


class ClaudeDetector:
    """Detect entities with one structured-output call to Claude."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        effort: Effort = "low",
        types: Iterable[EntityType] | None = None,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self.model = model
        self.effort: Effort = effort
        self.types = frozenset(types) if types is not None else frozenset(EntityType)
        self.system = build_system_prompt(self.types)
        self._client = client
        self.name = f"claude:{model}:{effort}"

    @property
    def client(self) -> anthropic.Anthropic:
        if self._client is None:
            self._client = anthropic.Anthropic(max_retries=4)
        return self._client

    def extract(self, text: str) -> tuple[Extraction, Usage]:
        """One API call. Returns an empty extraction if the whole fallback chain refuses."""
        fallback = self.model in _FALLBACK_MODELS
        response = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=8000,
            system=self.system,
            messages=[{"role": "user", "content": f"<document>\n{text}\n</document>"}],
            output_format=Extraction,
            output_config={"effort": self.effort},
            betas=[_FALLBACK_BETA] if fallback else anthropic.omit,
            fallbacks="default" if fallback else anthropic.omit,
        )
        served_by = response.model
        usage = Usage(
            model=served_by,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cost_usd=cost_usd(served_by, response.usage.input_tokens, response.usage.output_tokens),
        )
        if response.stop_reason == "refusal" or response.parsed_output is None:
            return Extraction(entities=[]), usage
        return response.parsed_output, usage

    def detect(self, text: str) -> Detection:
        t0 = time.perf_counter()
        extraction, usage = self.extract(text)
        spans = locate(text, extraction.entities, self.types)
        return Detection(spans=spans, latency_s=time.perf_counter() - t0, usage=usage)


class HybridDetector:
    """Checksum rules for identifiers, then Claude on the masked text for everything else."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        effort: Effort = "low",
        client: anthropic.Anthropic | None = None,
    ) -> None:
        self.rules = RuleDetector(types=STRUCTURED_TYPES)
        self.llm = ClaudeDetector(model=model, effort=effort, types=CONTEXTUAL_TYPES, client=client)
        self.name = f"hybrid:{model}:{effort}"

    def detect(self, text: str) -> Detection:
        t0 = time.perf_counter()
        structured = self.rules.find(text)
        masked = pseudonymize_spans(text, structured).text
        extraction, usage = self.llm.extract(masked)
        contextual = locate(text, extraction.entities, self.llm.types)
        contextual = [s for s in contextual if not any(s.overlaps(x) for x in structured)]
        return Detection(
            spans=sorted(structured + contextual, key=lambda s: s.start),
            latency_s=time.perf_counter() - t0,
            usage=usage,
        )
