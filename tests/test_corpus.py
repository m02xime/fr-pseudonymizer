from pathlib import Path

from fr_pseudonymizer.corpus import TEMPLATES, generate, load, save, stats
from fr_pseudonymizer.entities import EntityType
from fr_pseudonymizer.validators import iban_checksum_ok, is_valid_nir, luhn_ok


def test_deterministic() -> None:
    assert generate(20, seed=7) == generate(20, seed=7)
    assert generate(20, seed=7) != generate(20, seed=8)


def test_spans_align_with_text() -> None:
    for doc in generate(60):
        for span in doc.spans:
            assert doc.text[span.start : span.end] == span.text


def test_identifiers_carry_valid_checksums() -> None:
    checks = {
        EntityType.NIR: is_valid_nir,
        EntityType.IBAN: iban_checksum_ok,
        EntityType.CARD: luhn_ok,
    }
    for doc in generate(60):
        for span in doc.spans:
            if span.type in checks:
                assert checks[span.type](span.text), span.text


def test_every_template_used_and_all_types_present() -> None:
    docs = generate(len(TEMPLATES))
    assert {d.domain for d in docs} == {d for d, _ in TEMPLATES}
    assert all(v > 0 for v in stats(generate(150)).values())


def test_roundtrip(tmp_path: Path) -> None:
    docs = generate(5)
    save(docs, tmp_path / "c.jsonl")
    assert load(tmp_path / "c.jsonl") == docs
