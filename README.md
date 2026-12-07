# prompt-eval-lite

A lightweight, **zero-dependency Python CLI & library** for **eval-driven LLM prompt development**. Define test cases and deterministic assertions in JSON, run concurrently against any OpenAI-compatible endpoint or offline mock fixture, detect prompt regressions against saved baselines, and export PR-ready Markdown or self-contained HTML dashboards.

## Why prompt-eval-lite?

- **Zero external runtime dependencies:** Pure Python 3.10+ standard library (`urllib.request`, `concurrent.futures`, `json`, `html`, `unittest`).
- **9 Deterministic Assertions:** `contains`, `not_contains`, `regex`, `exact`, `max_chars`, `max_latency_ms`, `json_valid` (raw or fenced), `json_schema` (recursive validator), and `json_equals` (dot-path lookup).
- **Regression Gate for CI/CD:** Compare candidate prompt runs (`v2`) against saved baseline reports (`v1`) with `--fail-on-regression` and `--min-pass-rate`.
- **Single-File Visual Reports:** Generates terminal tables, GitHub PR Markdown summaries, and a responsive single-file HTML dashboard with inline SVG latency charts (see `examples/sample_report.html`).

---

## Quick Start (Offline Replay Demo)

Run the included 6-case bilingual (EN/TH) support triage suite without any API key:

```bash
# Windows PowerShell
$env:PYTHONPATH = "src"

# 1. Run v1 baseline and save JSON report
python -m prompt_eval_lite run examples/support_triage_suite.json --provider mock --mock-file examples/mock_v1.json --out-json baseline_v1.json

# 2. Run v2 candidate, compare vs v1, and render HTML + Markdown reports
python -m prompt_eval_lite run examples/support_triage_suite.json --provider mock --mock-file examples/mock_v2.json --baseline baseline_v1.json --fail-on-regression --min-pass-rate 0.9 --out-html examples/sample_report.html
```

## Live OpenAI-Compatible Endpoint Usage

Works with OpenAI, OpenRouter, Ollama, or any `/v1/chat/completions` API:

```bash
python -m prompt_eval_lite run examples/support_triage_suite.json \
  --provider openai \
  --model gpt-4o-mini \
  --base-url https://api.openai.com/v1 \
  --api-key-env OPENAI_API_KEY \
  --min-pass-rate 0.90 \
  --out-html report.html \
  --out-md pr_comment.md
```

---

## Project Structure

```
src/prompt_eval_lite/
├── types.py        # EvalSuite, EvalReport, RegressionDiff dataclasses
├── assertions.py   # 9 deterministic checks + recursive JSON Schema subset validator
├── providers.py    # MockProvider (offline) & OpenAICompatProvider (stdlib HTTP)
├── runner.py       # Concurrent ThreadPoolExecutor runner & baseline comparator
├── reporter.py     # Terminal, Markdown PR summary, and self-contained HTML dashboard
└── cli.py          # CLI entrypoints (`run` and `compare`)
```

## Running Tests

```bash
# PowerShell
$env:PYTHONPATH = "src"; python -m unittest discover -s tests -v
```

```bash
# macOS / Linux
PYTHONPATH=src python -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
