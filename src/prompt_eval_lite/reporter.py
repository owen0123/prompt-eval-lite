"""Terminal, Markdown PR-comment, and self-contained HTML report renderers."""

from __future__ import annotations

import html

from .types import EvalReport, RegressionDiff


def render_terminal(report: EvalReport, diff: RegressionDiff | None = None) -> str:
    """Format a compact plain-text summary for CLI output."""
    s = report.summary
    lines = [
        f"=== Prompt Eval Report: {report.suite_name} ({report.model}) ===",
        f"Passed: {s.passed}/{s.total} ({s.pass_rate * 100:.1f}%) | "
        f"Latency p50={s.p50_latency_ms:.1f}ms p95={s.p95_latency_ms:.1f}ms | "
        f"Tokens={s.total_tokens}",
    ]
    if diff is not None:
        sign = "+" if diff.pass_rate_delta >= 0 else ""
        lines.append(
            f"Diff vs Baseline: {diff.baseline_pass_rate * 100:.1f}% -> "
            f"{diff.candidate_pass_rate * 100:.1f}% ({sign}{diff.pass_rate_delta * 100:.1f}pp) | "
            f"Fixes={len(diff.fixes)}, Regressions={len(diff.regressions)}"
        )
    lines.append("-" * 68)
    for res in report.results:
        badge = "PASS" if res.passed else "FAIL"
        lines.append(
            f"[{badge}] {res.case_id:<24} {res.latency_ms:>7.1f} ms  "
            f"({sum(1 for a in res.assertions if a.passed)}/{len(res.assertions)} assertions)"
        )
        if not res.passed:
            if res.error:
                lines.append(f"       error: {res.error}")
            for a in res.assertions:
                if not a.passed:
                    lines.append(f"       - {a.type}: {a.message}")
    return "\n".join(lines)


def render_markdown(report: EvalReport, diff: RegressionDiff | None = None) -> str:
    """Generate a GitHub PR-comment friendly Markdown evaluation summary."""
    s = report.summary
    lines = [
        f"## Prompt Eval Report: `{report.suite_name}`",
        "",
        f"- **Model:** `{report.model}`",
        f"- **Pass Rate:** **{s.passed}/{s.total} ({s.pass_rate * 100:.1f}%)**",
        f"- **Latency:** p50 `{s.p50_latency_ms:.1f} ms` · p95 `{s.p95_latency_ms:.1f} ms`",
        f"- **Total Tokens:** `{s.total_tokens}`",
    ]
    if diff is not None:
        sign = "+" if diff.pass_rate_delta >= 0 else ""
        lines.extend(
            [
                "",
                "### Baseline Comparison",
                f"- **Delta:** {diff.baseline_pass_rate * 100:.1f}% → {diff.candidate_pass_rate * 100:.1f}% (`{sign}{diff.pass_rate_delta * 100:.1f} pp`)",
                f"- **Fixes:** {', '.join(f'`{c}`' for c in diff.fixes) if diff.fixes else 'None'}",
                f"- **Regressions:** {', '.join(f'`{c}`' for c in diff.regressions) if diff.regressions else 'None'}",
            ]
        )

    lines.extend(
        [
            "",
            "| Case | Status | Latency (ms) | Assertions | Notes |",
            "|---|---|---:|---:|---|",
        ]
    )
    for res in report.results:
        status = "PASS" if res.passed else "FAIL"
        passed_cnt = sum(1 for a in res.assertions if a.passed)
        notes = res.error or "; ".join(a.message for a in res.assertions if not a.passed) or "OK"
        notes = notes.replace("|", "\\|").replace("\n", " ")[:110]
        lines.append(
            f"| `{res.case_id}` | **{status}** | {res.latency_ms:.1f} | {passed_cnt}/{len(res.assertions)} | {notes} |"
        )
    return "\n".join(lines) + "\n"


def render_html(report: EvalReport, diff: RegressionDiff | None = None) -> str:
    """Render a self-contained single-file HTML evaluation dashboard."""
    s = report.summary
    esc = html.escape
    max_lat = max([r.latency_ms for r in report.results] + [1.0])

    svg_rows: list[str] = []
    row_h = 30
    bar_max_w = 340
    for idx, res in enumerate(report.results):
        y = 14 + idx * row_h
        w = max(4.0, (res.latency_ms / max_lat) * bar_max_w)
        fill = "#0072B2" if res.passed else "#D55E00"
        svg_rows.append(
            f'<text x="0" y="{y + 13}" font-size="12" fill="#1e293b" font-family="monospace">{esc(res.case_id[:20])}</text>'
            f'<rect x="175" y="{y}" width="{w:.1f}" height="18" rx="4" fill="{fill}" />'
            f'<text x="{182 + w:.1f}" y="{y + 13}" font-size="11" fill="#475569">{res.latency_ms:.1f} ms</text>'
        )
    svg_height = max(60, 24 + len(report.results) * row_h)
    chart_svg = (
        f'<svg viewBox="0 0 600 {svg_height}" width="100%" height="{svg_height}" '
        f'role="img" aria-label="Per-case latency chart">{"".join(svg_rows)}</svg>'
    )

    diff_html = ""
    if diff is not None:
        sign = "+" if diff.pass_rate_delta >= 0 else ""
        diff_cls = "banner-good" if not diff.regressions else "banner-bad"
        diff_html = (
            f'<div class="banner {diff_cls}">'
            f'<strong>Baseline Comparison:</strong> '
            f'{diff.baseline_pass_rate * 100:.1f}% &rarr; {diff.candidate_pass_rate * 100:.1f}% '
            f'({sign}{diff.pass_rate_delta * 100:.1f} pp) &middot; '
            f'Fixes: {len(diff.fixes)} &middot; Regressions: {len(diff.regressions)}'
            f"</div>"
        )

    case_rows: list[str] = []
    for res in report.results:
        badge_cls = "pass" if res.passed else "fail"
        badge_txt = "PASS" if res.passed else "FAIL"
        checks_html = "".join(
            f'<li class="{"ok" if a.passed else "err"}">'
            f'<code>{esc(a.type)}</code>: {esc(a.message)}</li>'
            for a in res.assertions
        )
        err_block = (
            f'<p class="err-msg"><strong>Error:</strong> {esc(res.error)}</p>'
            if res.error
            else ""
        )
        case_rows.append(
            f"""
            <details class="case-card">
              <summary>
                <span class="badge {badge_cls}">{badge_txt}</span>
                <code>{esc(res.case_id)}</code>
                <span class="meta">{res.latency_ms:.1f} ms &middot; {res.prompt_tokens + res.completion_tokens} tok</span>
              </summary>
              <div class="case-body">
                {err_block}
                <ul>{checks_html}</ul>
                <pre>{esc(res.output)}</pre>
              </div>
            </details>
            """
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Prompt Eval Report — {esc(report.suite_name)}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 28px; }}
    .wrap {{ max-width: 920px; margin: 0 auto; }}
    h1 {{ margin: 0 0 6px; font-size: 24px; }}
    .sub {{ color: #475569; margin: 0 0 20px; font-size: 14px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 18px; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; }}
    .kpi {{ font-size: 24px; font-weight: 700; margin-top: 4px; color: #0072B2; }}
    .lbl {{ font-size: 12px; color: #64748b; text-transform: uppercase; letter-spacing: .04em; }}
    .banner {{ padding: 12px 16px; border-radius: 8px; margin-bottom: 18px; font-size: 14px; }}
    .banner-good {{ background: #ecfdf5; border: 1px solid #a7f3d0; color: #065f46; }}
    .banner-bad {{ background: #fef2f2; border: 1px solid #fecaca; color: #991b1b; }}
    .panel {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; margin-bottom: 18px; }}
    .case-card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; margin-bottom: 10px; padding: 10px 14px; }}
    .case-card summary {{ cursor: pointer; display: flex; align-items: center; gap: 10px; font-weight: 600; }}
    .meta {{ margin-left: auto; font-weight: 400; font-size: 13px; color: #64748b; }}
    .badge {{ font-size: 11px; padding: 2px 8px; border-radius: 999px; font-weight: 700; }}
    .pass {{ background: #dbeafe; color: #0072B2; }}
    .fail {{ background: #ffedd5; color: #c2410c; }}
    .case-body {{ margin-top: 10px; padding-top: 10px; border-top: 1px solid #f1f5f9; }}
    .ok {{ color: #047857; }}
    .err, .err-msg {{ color: #b91c1c; }}
    pre {{ background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 12.5px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>{esc(report.suite_name)}</h1>
    <p class="sub">Model: <code>{esc(report.model)}</code> &middot; Generated: {esc(report.created_at)}</p>
    {diff_html}
    <div class="grid">
      <div class="card"><div class="lbl">Pass Rate</div><div class="kpi">{s.pass_rate * 100:.1f}% ({s.passed}/{s.total})</div></div>
      <div class="card"><div class="lbl">p50 Latency</div><div class="kpi">{s.p50_latency_ms:.1f} ms</div></div>
      <div class="card"><div class="lbl">p95 Latency</div><div class="kpi">{s.p95_latency_ms:.1f} ms</div></div>
      <div class="card"><div class="lbl">Total Tokens</div><div class="kpi">{s.total_tokens}</div></div>
    </div>
    <div class="panel">
      <div class="lbl" style="margin-bottom:8px;">Per-Case Latency &amp; Status (Blue = Pass, Vermilion = Fail)</div>
      {chart_svg}
    </div>
    {"".join(case_rows)}
  </div>
</body>
</html>
"""
