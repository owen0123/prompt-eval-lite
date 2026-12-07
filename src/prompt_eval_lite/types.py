"""Core data models and JSON serialization for prompt-eval-lite."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class AssertionSpec:
    type: str
    value: Any = None
    path: str | None = None
    ignore_case: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AssertionSpec":
        return cls(
            type=str(data["type"]),
            value=data.get("value"),
            path=data.get("path"),
            ignore_case=bool(data.get("ignore_case", False)),
        )


@dataclass
class TestCase:
    id: str
    input: str
    assertions: list[AssertionSpec] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TestCase":
        return cls(
            id=str(data["id"]),
            input=str(data["input"]),
            assertions=[AssertionSpec.from_dict(a) for a in data.get("assertions", [])],
            tags=[str(t) for t in data.get("tags", [])],
        )


@dataclass
class EvalSuite:
    name: str
    system_prompt: str
    cases: list[TestCase] = field(default_factory=list)
    description: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalSuite":
        return cls(
            name=str(data["name"]),
            system_prompt=str(data.get("system_prompt", "")),
            description=str(data.get("description", "")),
            cases=[TestCase.from_dict(c) for c in data.get("cases", [])],
        )


@dataclass
class ProviderResponse:
    output: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = "mock"
    error: str | None = None


@dataclass
class AssertionResult:
    type: str
    passed: bool
    message: str
    expected: Any = None
    actual: Any = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AssertionResult":
        return cls(
            type=str(data["type"]),
            passed=bool(data["passed"]),
            message=str(data["message"]),
            expected=data.get("expected"),
            actual=data.get("actual"),
        )


@dataclass
class CaseResult:
    case_id: str
    passed: bool
    output: str
    latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    model: str
    assertions: list[AssertionResult] = field(default_factory=list)
    error: str | None = None
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CaseResult":
        return cls(
            case_id=str(data["case_id"]),
            passed=bool(data["passed"]),
            output=str(data.get("output", "")),
            latency_ms=float(data.get("latency_ms", 0.0)),
            prompt_tokens=int(data.get("prompt_tokens", 0)),
            completion_tokens=int(data.get("completion_tokens", 0)),
            model=str(data.get("model", "")),
            assertions=[AssertionResult.from_dict(a) for a in data.get("assertions", [])],
            error=data.get("error"),
            tags=[str(t) for t in data.get("tags", [])],
        )


@dataclass
class SuiteSummary:
    total: int
    passed: int
    failed: int
    pass_rate: float
    avg_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_tokens: int

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SuiteSummary":
        return cls(
            total=int(data["total"]),
            passed=int(data["passed"]),
            failed=int(data["failed"]),
            pass_rate=float(data["pass_rate"]),
            avg_latency_ms=float(data["avg_latency_ms"]),
            p50_latency_ms=float(data["p50_latency_ms"]),
            p95_latency_ms=float(data["p95_latency_ms"]),
            total_tokens=int(data["total_tokens"]),
        )


@dataclass
class EvalReport:
    suite_name: str
    model: str
    system_prompt_preview: str
    created_at: str
    summary: SuiteSummary
    results: list[CaseResult]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalReport":
        return cls(
            suite_name=str(data["suite_name"]),
            model=str(data["model"]),
            system_prompt_preview=str(data.get("system_prompt_preview", "")),
            created_at=str(data.get("created_at", "")),
            summary=SuiteSummary.from_dict(data["summary"]),
            results=[CaseResult.from_dict(r) for r in data.get("results", [])],
        )


@dataclass
class RegressionDiff:
    baseline_pass_rate: float
    candidate_pass_rate: float
    pass_rate_delta: float
    p95_latency_delta_ms: float
    regressions: list[str]
    fixes: list[str]
    unchanged_pass: list[str]
    unchanged_fail: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
