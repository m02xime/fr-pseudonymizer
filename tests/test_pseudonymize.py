from fr_pseudonymizer import Pseudonymizer
from fr_pseudonymizer.entities import EntityType, Span
from fr_pseudonymizer.pseudonymize import pseudonymize_spans, restore
from fr_pseudonymizer.rules import RuleDetector


def test_same_value_same_placeholder() -> None:
    text = "Appelez le 06 12 34 56 78 ou le 0612345678, pas le 07 00 00 00 00."
    result = Pseudonymizer(RuleDetector()).pseudonymize(text)
    assert result.text == "Appelez le [PHONE_1] ou le [PHONE_1], pas le [PHONE_2]."
    assert result.mapping["[PHONE_2]"] == "07 00 00 00 00"


def test_restore_roundtrip() -> None:
    text = "Mme Léa Petit écrit depuis lea.petit@exemple.fr"
    result = Pseudonymizer(RuleDetector()).pseudonymize(text)
    assert "Léa" not in result.text
    assert "@" not in result.text
    assert restore(result.text, result.mapping) == text


def test_restore_leaves_unknown_placeholders() -> None:
    assert restore("[PERSON_9] et [PERSON_1]", {"[PERSON_1]": "Hugo"}) == "[PERSON_9] et Hugo"


def test_overlapping_spans_keep_first() -> None:
    spans = [
        Span(start=0, end=4, type=EntityType.PERSON, text="Hugo"),
        Span(start=2, end=6, type=EntityType.PERSON, text="go L"),
    ]
    assert pseudonymize_spans("Hugo Lambert", spans).text == "[PERSON_1]ambert"
