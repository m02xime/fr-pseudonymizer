"""Command-line interface: ``frpseudo --help``."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import Progress, TaskID
from rich.table import Table

from fr_pseudonymizer import corpus
from fr_pseudonymizer.evaluate import CONFIGS, Record, Report, load_records, run, score
from fr_pseudonymizer.pricing import PRICES
from fr_pseudonymizer.pseudonymize import Detector, pseudonymize_spans, restore

app = typer.Typer(
    no_args_is_help=True, help="Pseudonymize French text (GDPR) and evaluate detectors."
)
console = Console()

CORPUS = Path("data/corpus.jsonl")
RESULTS = Path("results")
ConfigOpt = Annotated[str, typer.Option("--config", "-c", help=f"One of: {', '.join(CONFIGS)}")]


def _detector(config: str) -> Detector:
    if config not in CONFIGS:
        raise typer.BadParameter(f"unknown config {config!r}; choose from {', '.join(CONFIGS)}")
    return CONFIGS[config]()


def _read_input(file: Path | None) -> str:
    return file.read_text(encoding="utf-8") if file else sys.stdin.read()


@app.command()
def generate(
    n: int = 150,
    seed: int = 2026,
    out: Path = CORPUS,
) -> None:
    """Generate the synthetic annotated corpus."""
    docs = corpus.generate(n=n, seed=seed)
    corpus.save(docs, out)
    console.print(f"[green]{len(docs)} documents[/green] -> {out}")
    console.print(corpus.stats(docs))


@app.command()
def pseudonymize(
    file: Annotated[Path | None, typer.Argument(help="Text file (default: stdin)")] = None,
    config: ConfigOpt = "rules",
    mapping: Annotated[Path | None, typer.Option(help="Write the placeholder mapping here")] = None,
) -> None:
    """Replace personal data with placeholders like [PERSON_1]."""
    text = _read_input(file)
    result = pseudonymize_spans(text, _detector(config).detect(text).spans)
    if mapping:
        mapping.write_text(
            json.dumps(result.mapping, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    typer.echo(result.text)


@app.command("restore")
def restore_cmd(
    mapping: Annotated[Path, typer.Option(help="Mapping written by `pseudonymize`")],
    file: Annotated[Path | None, typer.Argument(help="Text file (default: stdin)")] = None,
) -> None:
    """Put the original values back in place of placeholders."""
    typer.echo(restore(_read_input(file), json.loads(mapping.read_text(encoding="utf-8"))))


@app.command()
def detect(
    file: Annotated[Path | None, typer.Argument(help="Text file (default: stdin)")] = None,
    config: ConfigOpt = "rules",
) -> None:
    """List the entities found, with their type and position."""
    detection = _detector(config).detect(_read_input(file))
    table = Table("type", "text", "start", "end")
    for s in detection.spans:
        table.add_row(s.type.value, s.text, str(s.start), str(s.end))
    console.print(table)
    if detection.usage:
        u = detection.usage
        console.print(f"{u.model}: {u.input_tokens} in / {u.output_tokens} out, ${u.cost_usd:.5f}")


@app.command()
def estimate(
    limit: int = 0, configs: Annotated[list[str] | None, typer.Option("--config")] = None
) -> None:
    """Rough cost of an eval run, before spending anything (~3.2 chars per token)."""
    docs = corpus.load(CORPUS)[: limit or None]
    chars = sum(len(d.text) for d in docs)
    system_tokens, output_tokens = (
        650,
        700,
    )  # measured prompt size; output incl. low-effort thinking
    table = Table("config", "docs", "input tok", "output tok (est.)", "USD (est.)")
    total = 0.0
    for name in configs or list(CONFIGS):
        model = "claude-" + name.split("-", 1)[1] if name.startswith("hybrid") else name
        if model not in PRICES:
            continue
        tin = len(docs) * system_tokens + int(chars / 3.2)
        tout = len(docs) * output_tokens
        usd = (tin * PRICES[model][0] + tout * PRICES[model][1]) / 1e6
        total += usd
        table.add_row(name, str(len(docs)), f"{tin:,}", f"{tout:,}", f"${usd:.2f}")
    console.print(table)
    console.print(f"[bold]Total ~ ${total:.2f}[/bold]")


@app.command("eval")
def eval_cmd(
    configs: Annotated[list[str], typer.Option("--config", "-c")],
    limit: int = 0,
    workers: int = 8,
) -> None:
    """Run detectors on the corpus (resumable) and print their scores."""
    docs = corpus.load(CORPUS)[: limit or None]
    for name in configs:
        detector = _detector(name)
        with Progress(console=console) as progress:
            task = progress.add_task(name, total=len(docs))

            def tick(_record: Record, task: TaskID = task) -> None:
                progress.advance(task)

            records = run(detector, docs, RESULTS / f"{name}.jsonl", workers=workers, on_done=tick)
            progress.update(task, completed=len(docs))
        _print_report(score(name, docs, records))


@app.command()
def report(out: Path = RESULTS / "summary.md") -> None:
    """Score every results/*.jsonl file and write the Markdown table used in the README."""
    docs = corpus.load(CORPUS)
    reports = [
        score(name, docs, load_records(RESULTS / f"{name}.jsonl"))
        for name in CONFIGS
        if (RESULTS / f"{name}.jsonl").exists()
    ]
    for r in reports:
        _print_report(r)
    out.write_text(to_markdown(reports), encoding="utf-8", newline="\n")
    (RESULTS / "summary.json").write_text(
        json.dumps([r.model_dump() for r in reports], indent=2), encoding="utf-8", newline="\n"
    )
    console.print(f"-> {out}")


def to_markdown(reports: list[Report]) -> str:
    lines = [
        "| Detector | Masked entities | Leak-free docs | Precision | Recall | F1 | Cost / 1k docs | p50 latency |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in reports:
        lines.append(
            f"| `{r.config}` | {r.masked_entities:.1%} | {r.leak_free_docs:.1%} | "
            f"{r.micro_precision:.1%} | {r.micro_recall:.1%} | {r.micro_f1:.3f} | "
            f"${r.cost_per_1k_docs_usd:.2f} | {r.latency_p50_s:.2f} s |"
        )
    types = [t.type for t in reports[0].per_type] if reports else []
    lines += ["", "Recall by entity type:", ""]
    lines.append("| Detector | " + " | ".join(types) + " |")
    lines.append("|---|" + "---:|" * len(types))
    for r in reports:
        lines.append(
            f"| `{r.config}` | " + " | ".join(f"{t.recall:.0%}" for t in r.per_type) + " |"
        )
    lines += ["", "Precision by entity type:", ""]
    lines.append("| Detector | " + " | ".join(types) + " |")
    lines.append("|---|" + "---:|" * len(types))
    for r in reports:
        lines.append(
            f"| `{r.config}` | " + " | ".join(f"{t.precision:.0%}" for t in r.per_type) + " |"
        )
    return "\n".join(lines) + "\n"


def _print_report(r: Report) -> None:
    table = Table(title=f"{r.config} — {r.docs} docs, {r.errors} errors")
    table.add_column("type")
    table.add_column("support", justify="right")
    table.add_column("precision", justify="right")
    table.add_column("recall", justify="right")
    table.add_column("F1", justify="right")
    for t in r.per_type:
        table.add_row(
            t.type, str(t.support), f"{t.precision:.1%}", f"{t.recall:.1%}", f"{t.f1:.3f}"
        )
    table.add_row(
        "[bold]micro[/bold]",
        "",
        f"{r.micro_precision:.1%}",
        f"{r.micro_recall:.1%}",
        f"{r.micro_f1:.3f}",
    )
    console.print(table)
    console.print(
        f"masked entities {r.masked_entities:.1%} · leak-free docs {r.leak_free_docs:.1%} · "
        f"exact-span F1 {r.exact_f1:.3f} · ${r.cost_per_1k_docs_usd:.2f}/1k docs · "
        f"p50 {r.latency_p50_s:.2f}s p95 {r.latency_p95_s:.2f}s"
    )


if __name__ == "__main__":  # pragma: no cover
    app()
