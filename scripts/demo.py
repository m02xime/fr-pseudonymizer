"""Render docs/demo.svg: one real hybrid call on a synthetic ticket (costs < $0.01)."""

from __future__ import annotations

import re
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from fr_pseudonymizer.llm import HybridDetector
from fr_pseudonymizer.pseudonymize import pseudonymize_spans

TICKET = """Bonjour, ici Camille Le Goff (née le 14/02/1987).
Mon arrêt pour burn-out est prolongé, merci de prévenir Julien.
Remboursement sur FR76 3000 6000 0112 3456 7890 189, je reste joignable au 06 12 34 56 78.
Adresse : 8 rue des Lilas, 76000 Rouen."""


def main() -> None:
    console = Console(record=True, width=100)
    detector = HybridDetector("claude-opus-5-5")
    detection = detector.detect(TICKET)
    result = pseudonymize_spans(TICKET, detection.spans)

    console.print("[bold]$ frpseudo pseudonymize ticket.txt --config hybrid-opus-5-5[/bold]")
    console.print(Panel(TICKET, title="input", border_style="red"))
    out = Text(result.text)
    for m in re.finditer(r"\[[A-Z_]+_\d+\]", result.text):
        out.stylize("bold green", m.start(), m.end())
    console.print(Panel(out, title="sent to any LLM", border_style="green"))
    table = Table("placeholder", "original (stays on your machine)")
    for k, v in result.mapping.items():
        table.add_row(k, v)
    console.print(table)
    if detection.usage:
        u = detection.usage
        console.print(
            f"[dim]{u.model} · {u.input_tokens} in / {u.output_tokens} out · "
            f"${u.cost_usd:.4f} · {detection.latency_s:.2f}s · IBAN and phone masked by rules "
            "before the call[/dim]"
        )
    Path("docs").mkdir(exist_ok=True)
    console.save_svg("docs/demo.svg", title="fr-pseudonymizer")


if __name__ == "__main__":
    main()
