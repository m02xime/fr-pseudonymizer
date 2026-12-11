"""Eval harness: run a detector over the corpus, store raw predictions, score them.

Predictions are written to JSONL as they arrive, so a paid run can be resumed
after a crash and every metric can be recomputed offline from committed files.
"""

from __future__ import annotations

import statistics
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pydantic import BaseModel

from fr_pseudonymizer.corpus import Document, iter_jsonl
from fr_pseudonymizer.entities import Detection, EntityType, Span
from fr_pseudonymizer.llm import ClaudeDetector, HybridDetector
from fr_pseudonymizer.pseudonymize import Detector
from fr_pseudonymizer.rules import RuleDetector

CONFIGS: dict[str, Callable[[], Detector]] = {
    "rules": RuleDetector,
    "claude-haiku-5-5": lambda: ClaudeDetector("claude-haiku-5-5"),
    "claude-sonnet-5-5": lambda: ClaudeDetector("claude-sonnet-5-5"),
    "claude-opus-5-5": lambda: ClaudeDetector("claude-opus-5-5"),
    "hybrid-haiku-5-5": lambda: HybridDetector("claude-haiku-5-5"),
    "hybrid-sonnet-5-5": lambda: HybridDetector("claude-sonnet-5-5"),
    "hybrid-opus-5-5": lambda: HybridDetector("claude-opus-5-5"),
}


class Record(BaseModel):
    doc_id: str
    detection: Detection | None = None
    error: str | None = None


def run(
    detector: Detector,
    docs: list[Document],
    out: Path,
    workers: int = 8,
    on_done: Callable[[Record], None] | None = None,
) -> list[Record]:
    """Run ``detector`` on every document not already in ``out`` (resumable)."""
    done: dict[str, Record] = {}
    if out.exists():
        done = {r.doc_id: r for r in iter_jsonl(out, Record.model_validate_json) if r.error is None}
    todo = [d for d in docs if d.id not in done]

    def one(doc: Document) -> Record:
        try:
            return Record(doc_id=doc.id, detection=detector.detect(doc.text))
        except Exception as exc:
            return Record(doc_id=doc.id, error=f"{type(exc).__name__}: {exc}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with (
        out.open("a", encoding="utf-8", newline="\n") as fh,
        ThreadPoolExecutor(max_workers=workers) as pool,
    ):
        for record in pool.map(one, todo):
            fh.write(record.model_dump_json() + "\n")
            fh.flush()
            done[record.doc_id] = record
            if on_done is not None:
                on_done(record)
    return [done[d.id] for d in docs if d.id in done]


def load_records(path: Path) -> list[Record]:
    latest: dict[str, Record] = {}
    for r in iter_jsonl(path, Record.model_validate_json):
        if r.doc_id not in latest or r.error is None:
            latest[r.doc_id] = r
    return list(latest.values())


class TypeScore(BaseModel):
    type: str
    support: int
    precision: float
    recall: float
    f1: float


class Report(BaseModel):
    config: str
    docs: int
    errors: int
    per_type: list[TypeScore]
    micro_precision: float
    micro_recall: float
    micro_f1: float
    exact_f1: float
    masked_entities: float  # share of gold entities fully covered by some prediction
    leak_free_docs: float  # share of documents where every gold entity is fully covered
    cost_per_1k_docs_usd: float
    latency_p50_s: float
    latency_p95_s: float


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def _fully_covered(gold: Span, preds: list[Span]) -> bool:
    covered = [False] * gold.length
    for p in preds:
        for i in range(max(p.start, gold.start), min(p.end, gold.end)):
            covered[i - gold.start] = True
    return all(covered)


def score(config: str, docs: list[Document], records: list[Record]) -> Report:
    by_id = {r.doc_id: r for r in records}
    tp_p: dict[EntityType, int] = dict.fromkeys(EntityType, 0)  # predictions that hit
    n_p: dict[EntityType, int] = dict.fromkeys(EntityType, 0)
    tp_r: dict[EntityType, int] = dict.fromkeys(EntityType, 0)  # gold entities found
    n_g: dict[EntityType, int] = dict.fromkeys(EntityType, 0)
    exact_tp = exact_pred = exact_gold = 0
    masked = total_gold = leak_free = 0
    costs: list[float] = []
    latencies: list[float] = []
    errors = 0
    scored = 0

    for doc in docs:
        record = by_id.get(doc.id)
        if record is None or record.detection is None:
            errors += 1
            continue
        scored += 1
        preds = record.detection.spans
        latencies.append(record.detection.latency_s)
        costs.append(record.detection.usage.cost_usd if record.detection.usage else 0.0)
        for p in preds:
            n_p[p.type] += 1
            tp_p[p.type] += any(p.type == g.type and p.overlaps(g) for g in doc.spans)
        doc_ok = True
        for g in doc.spans:
            n_g[g.type] += 1
            tp_r[g.type] += any(p.type == g.type and p.overlaps(g) for p in preds)
            covered = _fully_covered(g, preds)
            masked += covered
            doc_ok &= covered
        total_gold += len(doc.spans)
        leak_free += doc_ok
        gold_set = {(g.start, g.end, g.type) for g in doc.spans}
        pred_set = {(p.start, p.end, p.type) for p in preds}
        exact_tp += len(gold_set & pred_set)
        exact_pred += len(pred_set)
        exact_gold += len(gold_set)

    per_type = []
    for t in EntityType:
        prec = tp_p[t] / n_p[t] if n_p[t] else 0.0
        rec = tp_r[t] / n_g[t] if n_g[t] else 0.0
        per_type.append(
            TypeScore(type=t.value, support=n_g[t], precision=prec, recall=rec, f1=_f1(prec, rec))
        )
    mp = sum(tp_p.values()) / max(1, sum(n_p.values()))
    mr = sum(tp_r.values()) / max(1, sum(n_g.values()))
    ep = exact_tp / max(1, exact_pred)
    er = exact_tp / max(1, exact_gold)
    lat = sorted(latencies) or [0.0]
    return Report(
        config=config,
        docs=scored,
        errors=errors,
        per_type=per_type,
        micro_precision=mp,
        micro_recall=mr,
        micro_f1=_f1(mp, mr),
        exact_f1=_f1(ep, er),
        masked_entities=masked / max(1, total_gold),
        leak_free_docs=leak_free / max(1, scored),
        cost_per_1k_docs_usd=1000 * statistics.fmean(costs) if costs else 0.0,
        latency_p50_s=statistics.median(lat),
        latency_p95_s=lat[min(len(lat) - 1, round(0.95 * (len(lat) - 1)))],
    )
