"""Suite execution engine, summary metrics, and regression comparator."""

from __future__ import annotations

import datetime as dt
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .assertions import evaluate_assertion
from .providers import BaseProvider
from .types import (
    CaseResult,
    EvalReport,
    EvalSuite,
    RegressionDiff,
    SuiteSummary,
    TestCase,
)


def load_suite(path: str | Path) -> EvalSuite:
    """Load an evaluation suite JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return EvalSuite.from_dict(data)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    rank = (len(sorted_vals) - 1) * pct
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return sorted_vals[low]
    return sorted_vals[low] * (high - rank) + sorted_vals[high] * (rank - low)


def _run_single_case(
    case: TestCase, system_prompt: str, provider: BaseProvider
) -> CaseResult:
    resp = provider.generate(system_prompt, case.input, case.id)
    assertion_results = [evaluate_assertion(spec, resp) for spec in case.assertions]
    if resp.error:
        passed = False
    elif assertion_results:
        passed = all(a.passed for a in assertion_results)
    else:
        passed = True

    return CaseResult(
        case_id=case.id,
        passed=passed,
        output=resp.output,
        latency_ms=round(resp.latency_ms, 2),
        prompt_tokens=resp.prompt_tokens,
        completion_tokens=resp.completion_tokens,
        model=resp.model,
        assertions=assertion_results,
        error=resp.error,
        tags=list(case.tags),
    )


def run_suite(
    suite: EvalSuite,
    provider: BaseProvider,
    prompt_override: str | None = None,
    max_workers: int = 4,
) -> EvalReport:
    """Execute all suite cases concurrently while preserving deterministic order."""
    sys_prompt = prompt_override if prompt_override is not None else suite.system_prompt
    worker_count = max(1, min(max_workers, max(1, len(suite.cases))))

    with ThreadPoolExecutor(max_workers=worker_count) as pool:
        results = list(
            pool.map(
                lambda c: _run_single_case(c, sys_prompt, provider),
                suite.cases,
            )
        )

    total = len(results)
    passed = sum(1 for r in results if r.passed)
    failed = total - passed
    pass_rate = round((passed / total) if total else 0.0, 4)

    latencies = sorted(r.latency_ms for r in results)
    avg_lat = round(sum(latencies) / total, 2) if total else 0.0
    p50_lat = round(_percentile(latencies, 0.50), 2)
    p95_lat = round(_percentile(latencies, 0.95), 2)
    total_tokens = sum(r.prompt_tokens + r.completion_tokens for r in results)

    summary = SuiteSummary(
        total=total,
        passed=passed,
        failed=failed,
        pass_rate=pass_rate,
        avg_latency_ms=avg_lat,
        p50_latency_ms=p50_lat,
        p95_latency_ms=p95_lat,
        total_tokens=total_tokens,
    )

    preview = sys_prompt.strip().replace("\n", " ")[:120]
    created_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    return EvalReport(
        suite_name=suite.name,
        model=provider.model_name,
        system_prompt_preview=preview,
        created_at=created_at,
        summary=summary,
        results=results,
    )


def compare_reports(baseline: EvalReport, candidate: EvalReport) -> RegressionDiff:
    """Compare candidate eval report against baseline to detect regressions and fixes."""
    base_map = {r.case_id: r.passed for r in baseline.results}
    cand_map = {r.case_id: r.passed for r in candidate.results}

    regressions: list[str] = []
    fixes: list[str] = []
    unchanged_pass: list[str] = []
    unchanged_fail: list[str] = []

    for cid, c_passed in cand_map.items():
        if cid not in base_map:
            continue
        b_passed = base_map[cid]
        if b_passed and not c_passed:
            regressions.append(cid)
        elif not b_passed and c_passed:
            fixes.append(cid)
        elif b_passed and c_passed:
            unchanged_pass.append(cid)
        else:
            unchanged_fail.append(cid)

    return RegressionDiff(
        baseline_pass_rate=baseline.summary.pass_rate,
        candidate_pass_rate=candidate.summary.pass_rate,
        pass_rate_delta=round(
            candidate.summary.pass_rate - baseline.summary.pass_rate, 4
        ),
        p95_latency_delta_ms=round(
            candidate.summary.p95_latency_ms - baseline.summary.p95_latency_ms, 2
        ),
        regressions=regressions,
        fixes=fixes,
        unchanged_pass=unchanged_pass,
        unchanged_fail=unchanged_fail,
    )
