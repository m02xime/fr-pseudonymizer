from collections.abc import Callable
from types import SimpleNamespace

import anthropic

from fr_pseudonymizer.entities import CONTEXTUAL_TYPES, EntityType
from fr_pseudonymizer.llm import (
    ClaudeDetector,
    ExtractedEntity,
    Extraction,
    HybridDetector,
    build_system_prompt,
    locate,
)
from fr_pseudonymizer.validators import nir_key

ALL = frozenset(EntityType)


def test_locate_finds_all_occurrences_and_tolerates_drift() -> None:
    text = "Jean-Marc   Durand a vu jean-marc hier. Durandal n'est pas Durand."
    ents = [
        ExtractedEntity(type=EntityType.PERSON, text="Jean-Marc Durand"),
        ExtractedEntity(type=EntityType.PERSON, text="Durand"),
    ]
    found = [(s.start, s.text) for s in locate(text, ents, ALL)]
    assert (0, "Jean-Marc   Durand") in found
    assert any(t == "Durand" and start > 30 for start, t in found)
    assert all(t != "Durandal" for _, t in found)


def test_locate_drops_hallucinations_and_disallowed_types() -> None:
    ents = [
        ExtractedEntity(type=EntityType.PERSON, text="Absent"),
        ExtractedEntity(type=EntityType.EMAIL, text="Hugo"),
    ]
    assert locate("Hugo est là", ents, frozenset({EntityType.PERSON})) == []


def test_system_prompt_only_lists_requested_types() -> None:
    prompt = build_system_prompt(CONTEXTUAL_TYPES)
    assert "- PERSON:" in prompt
    assert "- NIR:" not in prompt


def test_claude_detector(fake_extract: Callable[..., list[str]]) -> None:
    fake_extract({"Hugo Lambert": EntityType.PERSON, "asthme sévère": EntityType.HEALTH})
    det = ClaudeDetector("claude-haiku-5-5").detect("Hugo Lambert souffre d'un asthme sévère.")
    assert [s.type for s in det.spans] == [EntityType.PERSON, EntityType.HEALTH]
    assert det.usage is not None
    assert det.usage.cost_usd > 0


def test_hybrid_never_sends_identifiers(fake_extract: Callable[..., list[str]]) -> None:
    nir = f"1850576540123{nir_key('1850576540123'):02d}"
    text = f"M. Hugo Lambert, NIR {nir}, mail hugo@exemple.fr"
    seen = fake_extract({"Hugo Lambert": EntityType.PERSON})
    det = HybridDetector("claude-haiku-5-5").detect(text)
    assert nir not in seen[0]
    assert "hugo@exemple.fr" not in seen[0]
    assert "[NIR_1]" in seen[0]
    assert {s.type for s in det.spans} == {EntityType.PERSON, EntityType.NIR, EntityType.EMAIL}


class _FakeMessages:
    def __init__(self, response: object) -> None:
        self.response = response
        self.kwargs: dict[str, object] = {}

    def parse(self, **kwargs: object) -> object:
        self.kwargs = kwargs
        return self.response


def _client(response: object) -> tuple[object, _FakeMessages]:
    messages = _FakeMessages(response)
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


def _response(model: str, stop: str, parsed: Extraction | None) -> object:
    usage = SimpleNamespace(input_tokens=1000, output_tokens=100)
    return SimpleNamespace(model=model, stop_reason=stop, parsed_output=parsed, usage=usage)


def test_extract_request_shape_and_cost() -> None:
    parsed = Extraction(entities=[ExtractedEntity(type=EntityType.PERSON, text="Hugo")])
    client, messages = _client(_response("claude-opus-5-5", "end_turn", parsed))
    det = ClaudeDetector("claude-opus-5-5", client=client)  # type: ignore[arg-type]
    extraction, usage = det.extract("Hugo")
    assert extraction == parsed
    assert usage.cost_usd == (1000 * 4 + 100 * 20) / 1e6
    assert messages.kwargs["output_config"] == {"effort": "low"}
    assert messages.kwargs["fallbacks"] == "default"


def test_haiku_has_no_fallback_and_refusal_yields_nothing() -> None:
    client, messages = _client(_response("claude-haiku-5-5", "refusal", None))
    det = ClaudeDetector("claude-haiku-5-5", client=client)  # type: ignore[arg-type]
    extraction, _ = det.extract("x")
    assert extraction.entities == []
    assert messages.kwargs["fallbacks"] is anthropic.omit
