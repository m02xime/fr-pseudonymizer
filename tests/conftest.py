from __future__ import annotations

from collections.abc import Callable

import pytest

from fr_pseudonymizer.entities import EntityType, Usage
from fr_pseudonymizer.llm import ClaudeDetector, ExtractedEntity, Extraction


@pytest.fixture
def fake_extract(monkeypatch: pytest.MonkeyPatch) -> Callable[[dict[str, EntityType]], list[str]]:
    """Replace the API call with a canned answer; returns the list of texts sent to 'Claude'."""

    def install(answer: dict[str, EntityType]) -> list[str]:
        seen: list[str] = []

        def extract(self: ClaudeDetector, text: str) -> tuple[Extraction, Usage]:
            seen.append(text)
            ents = [ExtractedEntity(type=t, text=s) for s, t in answer.items()]
            return Extraction(entities=ents), Usage(
                model=self.model, input_tokens=100, output_tokens=20, cost_usd=0.001
            )

        monkeypatch.setattr(ClaudeDetector, "extract", extract)
        return seen

    return install
