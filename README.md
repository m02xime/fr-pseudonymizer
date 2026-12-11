# fr-pseudonymizer

[![CI](https://github.com/m02xime/fr-pseudonymizer/actions/workflows/ci.yml/badge.svg)](https://github.com/m02xime/fr-pseudonymizer/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
![mypy strict](https://img.shields.io/badge/mypy-strict-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**GDPR pseudonymization for French text: checksum-validated rules for identifiers, Claude for everything that needs context, and an eval suite that measures what leaks.**

Before a support ticket, an HR e-mail or a medical note goes to a third-party LLM, a ticketing tool or a data warehouse, the personal data in it has to go. Regexes catch the NIR and the IBAN. They do not catch `salut camille`, `Dr Garcia` or `épisode dépressif`. This project combines both approaches and measures the result on a reproducible synthetic corpus.

![demo](docs/demo.svg)

## Results

150 synthetic French documents (15 domains: HR, payroll, health insurance, medical notes, chat, GDPR requests, invoices…), 778 annotated entities. All models run at `effort: "low"`. Total cost of the full run: **about $3.40**.

| Detector | Masked entities | Leak-free docs | Precision | Recall | F1 | Cost / 1k docs | p50 latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| `rules` | 45.1% | 5.3% | 93.1% | 46.8% | 0.623 | $0.00 | 0.00 s |
| `claude-haiku-5-5` | 96.5% | 85.3% | 99.3% | 97.3% | 0.983 | $0.20 | 0.93 s |
| `claude-sonnet-5-5` | 98.6% | 92.7% | 99.5% | 99.1% | 0.993 | $4.04 | 1.20 s |
| `claude-opus-5-5` | **100.0%** | **100.0%** | 99.5% | 100.0% | **0.997** | $8.10 | 1.55 s |
| `hybrid-haiku-5-5` | 96.3% | 83.3% | 95.9% | 97.2% | 0.965 | $0.17 | 0.90 s |
| `hybrid-sonnet-5-5` | 98.7% | 93.3% | 96.1% | 99.2% | 0.976 | $3.39 | 1.07 s |
| `hybrid-opus-5-5` | **100.0%** | **100.0%** | 96.1% | 100.0% | 0.980 | $6.79 | 1.26 s |

Recall by entity type:

| Detector | EMAIL | PHONE | NIR | IBAN | CARD | PERSON | ADDRESS | BIRTH_DATE | HEALTH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rules` | 100% | 100% | 100% | 100% | 100% | 10% | 81% | 72% | 0% |
| `claude-haiku-5-5` | 100% | 99% | 100% | 100% | 100% | 98% | 100% | 100% | 79% |
| `claude-sonnet-5-5` | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 90% |
| `claude-opus-5-5` | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |
| `hybrid-haiku-5-5` | 100% | 100% | 100% | 100% | 100% | 98% | 100% | 100% | 79% |
| `hybrid-sonnet-5-5` | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 91% |
| `hybrid-opus-5-5` | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% | 100% |

The full tables, including precision by type, are in [`results/summary.md`](results/summary.md). Raw predictions for every document are in `results/*.jsonl`.

### What the numbers say

- **Rules alone leak almost everything that matters.** They are perfect on identifiers with a checksum, but they find 10% of person names and no health data at all. 95% of documents still contain personal data.
- **The leak metric is stricter than F1.** An entity counts as masked only if every one of its characters is covered, so `Jean-[PERSON_1]` counts as a leak. Sonnet has an F1 of 0.993, yet 7% of its documents still leak something.
- **The hard cases are at the edge of "health data".** Most of the health data Sonnet and Haiku miss is treatments (`soins dentaires`, `cure thermale`). Under GDPR art. 9 these are health data, but they read like administrative wording. Opus catches all of them.
- **Hybrid mode costs ~16% less and keeps identifiers off the wire.** NIR, IBAN, card numbers, e-mails and phone numbers are masked locally *before* the call, so the model provider never sees them. Recall is unchanged.
- **Hybrid loses precision on one known trap.** A company switchboard number (`09 69 …`) is not personal data. Claude leaves it alone, but a regex cannot tell it apart from a mobile number. Masking a few extra numbers is usually the right trade-off for pseudonymization.

## How it works

```
text ──► RuleDetector ──► NIR / IBAN / CARD / EMAIL / PHONE      (regex + checksum: mod 97, Luhn)
   │                         │
   │                 masked locally: "[NIR_1]"
   │                         ▼
   └──────────────► Claude (structured outputs) ──► PERSON / ADDRESS / BIRTH_DATE / HEALTH
                             │
                             ▼
             Pseudonymizer: stable placeholders + reversible mapping
```

- **Checksums, not only regexes.** A NIR is valid only if `97 - (first 13 digits mod 97)` equals its key (Corsica `2A`/`2B` included), and an IBAN only if it passes ISO 13616 mod 97. Invoice numbers and order references that look like identifiers are rejected.
- **The model returns strings, not offsets.** Claude answers through a Pydantic schema (`client.beta.messages.parse`), and the code locates each string in the text itself. Character offsets produced by a model are unreliable; string search, tolerant to whitespace and case, is not. Strings that do not exist in the text are dropped.
- **Placeholders are stable and reversible.** `06 12 34 56 78` and `0612345678` map to the same `[PHONE_1]`. `restore()` puts the original values back, for instance in an LLM's answer.
- **Refusal fallbacks.** Opus 5.5 and Sonnet 5.5 calls use server-side `fallbacks: "default"`. A refusal yields an empty detection instead of a crash, and the eval counts it.

## Quickstart

```bash
uv sync --all-extras
export ANTHROPIC_API_KEY=...          # only needed for the Claude / hybrid detectors

echo "Mme Léa Petit, tél. 06 12 34 56 78" | uv run frpseudo pseudonymize
# Mme [PERSON_1], tél. [PHONE_1]

uv run frpseudo pseudonymize ticket.txt -c hybrid-opus-5-5 --mapping map.json > safe.txt
uv run frpseudo restore --mapping map.json answer.txt
uv run frpseudo detect ticket.txt -c claude-haiku-5-5     # table of entities + cost
```

```python
from fr_pseudonymizer import Pseudonymizer
from fr_pseudonymizer.llm import HybridDetector
from fr_pseudonymizer.pseudonymize import restore

result = Pseudonymizer(HybridDetector("claude-opus-5-5")).pseudonymize(text)
answer = call_any_llm(result.text)  # personal data never leaves your process
print(restore(answer, result.mapping))
```

HTTP API (FastAPI):

```bash
uv run uvicorn fr_pseudonymizer.api:app
curl -s localhost:8000/pseudonymize -H 'content-type: application/json' \
     -d '{"text": "Écrire à Mme Léa Petit", "detector": "rules"}'
```

## Reproducing the evals

```bash
uv run frpseudo generate                      # data/corpus.jsonl, seed 2026, deterministic
uv run frpseudo estimate                      # rough cost before spending anything
uv run frpseudo eval -c rules -c claude-haiku-5-5 --limit 10   # resumable, writes results/*.jsonl
uv run frpseudo report                        # recomputes results/summary.md offline
```

CI regenerates the corpus and rescores the committed predictions on every push, without calling the API. If a change to the generator or the scorer moves a number, the build fails.

### Metrics

- **Precision / recall** are per entity type, with overlap matching: a predicted span counts if it overlaps a gold span of the same type. Exact-boundary F1 is reported by `frpseudo eval`.
- **Masked entities** is the share of gold entities whose characters are all covered by some prediction, whatever its type. This is what matters for privacy.
- **Leak-free docs** is the share of documents where every entity is fully masked.
- **Cost** comes from the `usage` returned by the API, multiplied by list prices ([`pricing.py`](src/fr_pseudonymizer/pricing.py)).

### The corpus

[`corpus.py`](src/fr_pseudonymizer/corpus.py) fills 15 document templates with invented values. NIR, IBAN and card numbers carry valid checksums, so the regex baseline gets no free win. Names include compound and lowercase forms (`Jean-Baptiste`, `salut loïc`), names that are also common words (`Rose`, `Petit`, `Boulanger`) and `NOM Prénom` order. Addresses come in six layouts. The templates also contain decoys that are not personal data: SIREN numbers, order references, appointment dates, a company switchboard, and a school or room named after a famous person.

**Limitations.** This is a synthetic, template-based corpus of 150 documents. It measures relative behaviour, not production accuracy on your data. Real text is messier: OCR noise, nicknames, indirect identifiers ("the only left-handed accountant in the Rouen office"). Treat a 100% score here as "no known failure on this benchmark".

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run mypy src tests      # strict
uv run pytest --cov=fr_pseudonymizer
```

## License

MIT. All data in this repository is synthetic: no real person is described.
