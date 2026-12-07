"""prompt-eval-lite: Zero-dependency eval-driven prompt testing & regression CLI."""

from .providers import BaseProvider, MockProvider, OpenAICompatProvider
from .runner import compare_reports, load_suite, run_suite
from .types import (
    AssertionResult,
    AssertionSpec,
    CaseResult,
    EvalReport,
    EvalSuite,
    ProviderResponse,
    RegressionDiff,
    SuiteSummary,
    TestCase,
)

__all__ = [
    "AssertionResult",
    "AssertionSpec",
    "BaseProvider",
    "CaseResult",
    "EvalReport",
    "EvalSuite",
    "MockProvider",
    "OpenAICompatProvider",
    "ProviderResponse",
    "RegressionDiff",
    "SuiteSummary",
    "TestCase",
    "compare_reports",
    "load_suite",
    "run_suite",
]

__version__ = "0.1.0"
