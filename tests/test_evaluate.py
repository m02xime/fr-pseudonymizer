from pathlib import Path

from fr_pseudonymizer.corpus import generate
from fr_pseudonymizer.entities import Detection
from fr_pseudonymizer.evaluate import Record, load_records, run, score
from fr_pseudonymizer.rules import RuleDetector


def test_perfect_predictions_score_one() -> None:
    docs = generate(30)
    records = [Record(doc_id=d.id, detection=Detection(spans=d.spans)) for d in docs]
    report = score("oracle", docs, records)
    assert report.micro_f1 == 1.0
    assert report.exact_f1 == 1.0
    assert report.masked_entities == 1.0
    assert report.leak_free_docs == 1.0


def test_empty_predictions_leak_everything() -> None:
    docs = generate(30)
    records = [Record(doc_id=d.id, detection=Detection(spans=[])) for d in docs]
    report = score("nothing", docs, records)
    assert report.micro_recall == 0.0
    assert report.masked_entities == 0.0


def test_run_is_resumable(tmp_path: Path) -> None:
    docs = generate(10)
    out = tmp_path / "r.jsonl"
    run(RuleDetector(), docs[:4], out, workers=2)
    calls: list[str] = []
    run(RuleDetector(), docs, out, workers=2, on_done=lambda r: calls.append(r.doc_id))
    assert len(calls) == 6
    assert len(load_records(out)) == 10


def test_errors_are_recorded_not_raised(tmp_path: Path) -> None:
    class Boom:
        name = "boom"

        def detect(self, text: str) -> Detection:
            raise RuntimeError("API down")

    docs = generate(3)
    records = run(Boom(), docs, tmp_path / "b.jsonl")
    assert all(r.error and "API down" in r.error for r in records)
    assert score("boom", docs, records).errors == 3
