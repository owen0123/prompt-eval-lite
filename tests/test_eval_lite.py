import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from prompt_eval_lite import (
    AssertionSpec,
    EvalSuite,
    MockProvider,
    ProviderResponse,
    TestCase,
    compare_reports,
    load_suite,
    run_suite,
)
from prompt_eval_lite.assertions import evaluate_assertion, validate_json_schema
from prompt_eval_lite.cli import main as cli_main
from prompt_eval_lite.providers import OpenAICompatProvider
from prompt_eval_lite.reporter import render_html, render_markdown


class TestAssertions(unittest.TestCase):
    def _resp(self, output: str, latency_ms: float = 50.0, error: str | None = None) -> ProviderResponse:
        return ProviderResponse(output=output, latency_ms=latency_ms, error=error)

    def test_text_regex_exact_and_limits(self) -> None:
        resp = self._resp("Order ID: ORD-42 confirmed", latency_ms=120.0)
        self.assertTrue(evaluate_assertion(AssertionSpec("contains", "ord-42", ignore_case=True), resp).passed)
        self.assertTrue(evaluate_assertion(AssertionSpec("not_contains", "failed"), resp).passed)
        self.assertTrue(evaluate_assertion(AssertionSpec("regex", r"ORD-\d+"), resp).passed)
        self.assertTrue(evaluate_assertion(AssertionSpec("exact", "Order ID: ORD-42 confirmed"), resp).passed)
        self.assertTrue(evaluate_assertion(AssertionSpec("max_chars", 50), resp).passed)
        self.assertFalse(evaluate_assertion(AssertionSpec("max_chars", 10), resp).passed)
        self.assertTrue(evaluate_assertion(AssertionSpec("max_latency_ms", 200), resp).passed)
        self.assertFalse(evaluate_assertion(AssertionSpec("max_latency_ms", 100), resp).passed)

    def test_json_fenced_schema_and_dot_path(self) -> None:
        fenced = '```json\n{"category": "billing", "meta": {"priority": 2}, "tags": ["a"]}\n```'
        resp = self._resp(fenced)
        self.assertTrue(evaluate_assertion(AssertionSpec("json_valid"), resp).passed)

        schema = {
            "type": "object",
            "required": ["category", "meta", "tags"],
            "additionalProperties": False,
            "properties": {
                "category": {"type": "string", "enum": ["billing", "bug"]},
                "meta": {
                    "type": "object",
                    "required": ["priority"],
                    "properties": {"priority": {"type": "integer", "minimum": 1, "maximum": 5}},
                },
                "tags": {"type": "array", "items": {"type": "string", "minLength": 1}},
            },
        }
        self.assertTrue(evaluate_assertion(AssertionSpec("json_schema", schema), resp).passed)
        self.assertTrue(evaluate_assertion(AssertionSpec("json_equals", 2, path="meta.priority"), resp).passed)
        self.assertFalse(evaluate_assertion(AssertionSpec("json_equals", 1, path="meta.priority"), resp).passed)

        errs = validate_json_schema({"category": "other"}, schema)
        self.assertGreaterEqual(len(errs), 2)


class TestRunnerProvidersAndReporters(unittest.TestCase):
    def test_concurrent_runner_preserves_order_and_computes_regression_diff(self) -> None:
        root = Path(__file__).resolve().parent.parent
        suite = load_suite(root / "examples" / "support_triage_suite.json")
        v1 = MockProvider.from_file(root / "examples" / "mock_v1.json")
        v2 = MockProvider.from_file(root / "examples" / "mock_v2.json")

        r1 = run_suite(suite, v1, max_workers=3)
        r2 = run_suite(suite, v2, max_workers=3)

        self.assertEqual([r.case_id for r in r1.results], [c.id for c in suite.cases])
        self.assertEqual(r1.summary.passed, 4)
        self.assertEqual(r2.summary.passed, 6)
        self.assertEqual(r2.summary.pass_rate, 1.0)

        diff = compare_reports(r1, r2)
        self.assertEqual(set(diff.fixes), {"thai_login_otp_fail", "thai_invoice_receipt"})
        self.assertEqual(diff.regressions, [])
        self.assertGreater(diff.pass_rate_delta, 0.3)

        # Verify reverse direction catches regressions
        rev_diff = compare_reports(r2, r1)
        self.assertEqual(set(rev_diff.regressions), {"thai_login_otp_fail", "thai_invoice_receipt"})

    def test_openai_compat_provider_mocked_http_and_error(self) -> None:
        provider = OpenAICompatProvider(model="gpt-4o-mini")
        mock_body = json.dumps(
            {
                "model": "gpt-4o-mini",
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5},
            }
        ).encode("utf-8")

        fake_resp = MagicMock()
        fake_resp.read.return_value = mock_body
        fake_resp.__enter__.return_value = fake_resp

        with patch("urllib.request.urlopen", return_value=fake_resp):
            res = provider.generate("sys", "usr", "c1")
        self.assertIsNone(res.error)
        self.assertEqual(res.output, '{"ok": true}')
        self.assertEqual(res.prompt_tokens, 12)

        with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            err_res = provider.generate("sys", "usr", "c2")
        self.assertIn("timed out", err_res.error or "")

    def test_html_escaping_and_markdown_output(self) -> None:
        suite = EvalSuite(
            name="<XSS Suite>",
            system_prompt="Return greeting",
            cases=[TestCase(id="case<1>", input="hi", assertions=[AssertionSpec("contains", "<script>")])],
        )
        provider = MockProvider({"case<1>": "<script>alert(1)</script>"})
        report = run_suite(suite, provider)
        html_out = render_html(report)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html_out)
        self.assertNotIn("<script>alert(1)</script>", html_out)
        md_out = render_markdown(report)
        self.assertIn("## Prompt Eval Report", md_out)
        self.assertIn("100.0%", md_out)

    def test_cli_exit_codes_for_min_pass_rate_and_regression(self) -> None:
        root = Path(__file__).resolve().parent.parent
        suite_p = str(root / "examples" / "support_triage_suite.json")
        v1_p = str(root / "examples" / "mock_v1.json")
        v2_p = str(root / "examples" / "mock_v2.json")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            b_json = tmp_dir / "v1.json"
            c_json = tmp_dir / "v2.json"
            with patch("sys.stdout", new_callable=io.StringIO):
                code_v1 = cli_main(["run", suite_p, "--mock-file", v1_p, "--min-pass-rate", "0.9", "--out-json", str(b_json)])
                code_v2 = cli_main(["run", suite_p, "--mock-file", v2_p, "--baseline", str(b_json), "--fail-on-regression", "--min-pass-rate", "0.9", "--out-json", str(c_json)])
                code_rev = cli_main(["compare", str(c_json), str(b_json), "--fail-on-regression"])
            self.assertEqual(code_v1, 1)
            self.assertEqual(code_v2, 0)
            self.assertEqual(code_rev, 1)


if __name__ == "__main__":
    unittest.main()
