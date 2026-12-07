"""Command-line interface for running and comparing prompt evaluation suites."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .providers import BaseProvider, MockProvider, OpenAICompatProvider
from .reporter import render_html, render_markdown, render_terminal
from .runner import compare_reports, load_suite, run_suite
from .types import EvalReport


def _build_provider(args: argparse.Namespace) -> BaseProvider:
    if args.provider == "mock":
        if not args.mock_file:
            raise ValueError("--mock-file is required when --provider=mock.")
        return MockProvider.from_file(args.mock_file)
    return OpenAICompatProvider(
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="prompt-eval-lite",
        description="Zero-dependency eval-driven prompt testing & regression CLI.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run an evaluation suite against a provider.")
    p_run.add_argument("suite", help="Path to evaluation suite JSON file.")
    p_run.add_argument(
        "--provider", choices=["mock", "openai"], default="mock"
    )
    p_run.add_argument("--mock-file", help="Path to mock response map JSON.")
    p_run.add_argument("--prompt-file", help="Override suite system prompt from file.")
    p_run.add_argument("--model", default="gpt-4o-mini")
    p_run.add_argument("--base-url", default="https://api.openai.com/v1")
    p_run.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p_run.add_argument("--workers", type=int, default=4)
    p_run.add_argument("--baseline", help="Baseline EvalReport JSON for diffing.")
    p_run.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit non-zero if any baseline-passing case fails.",
    )
    p_run.add_argument(
        "--min-pass-rate",
        type=float,
        default=None,
        help="Exit non-zero if pass_rate is strictly below this threshold (0.0-1.0).",
    )
    p_run.add_argument("--out-json")
    p_run.add_argument("--out-md")
    p_run.add_argument("--out-html")

    p_cmp = sub.add_parser("compare", help="Compare two saved EvalReport JSON files.")
    p_cmp.add_argument("baseline")
    p_cmp.add_argument("candidate")
    p_cmp.add_argument("--fail-on-regression", action="store_true")
    p_cmp.add_argument("--out-md")
    p_cmp.add_argument("--out-html")

    args = parser.parse_args(argv)

    if args.cmd == "run":
        suite = load_suite(args.suite)
        prompt_override = (
            Path(args.prompt_file).read_text(encoding="utf-8")
            if args.prompt_file
            else None
        )
        provider = _build_provider(args)
        report = run_suite(
            suite,
            provider,
            prompt_override=prompt_override,
            max_workers=args.workers,
        )
        diff = None
        if args.baseline:
            base_data = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
            baseline_report = EvalReport.from_dict(base_data)
            diff = compare_reports(baseline_report, report)

        print(render_terminal(report, diff))

        if args.out_json:
            out_p = Path(args.out_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(
                json.dumps(report.to_dict(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        if args.out_md:
            out_p = Path(args.out_md)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(render_markdown(report, diff), encoding="utf-8")
        if args.out_html:
            out_p = Path(args.out_html)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(render_html(report, diff), encoding="utf-8")

        if args.fail_on_regression and diff and diff.regressions:
            return 1
        if args.min_pass_rate is not None and report.summary.pass_rate < args.min_pass_rate:
            return 1
        return 0

    if args.cmd == "compare":
        base = EvalReport.from_dict(
            json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        )
        cand = EvalReport.from_dict(
            json.loads(Path(args.candidate).read_text(encoding="utf-8"))
        )
        diff = compare_reports(base, cand)
        print(render_terminal(cand, diff))
        if args.out_md:
            out_p = Path(args.out_md)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(render_markdown(cand, diff), encoding="utf-8")
        if args.out_html:
            out_p = Path(args.out_html)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(render_html(cand, diff), encoding="utf-8")
        if args.fail_on_regression and diff.regressions:
            return 1
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
