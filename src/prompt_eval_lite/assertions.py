"""Deterministic assertion evaluators for LLM outputs."""

from __future__ import annotations

import json
import re
from typing import Any

from .types import AssertionResult, AssertionSpec, ProviderResponse

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def extract_json_payload(text: str) -> Any:
    """Parse raw JSON text or extract the first fenced ```json ... ``` block."""
    stripped = text.strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    match = _JSON_FENCE_RE.search(stripped)
    if match:
        return json.loads(match.group(1).strip())
    raise ValueError("Output is not valid JSON or fenced JSON block.")


def _check_json_type(val: Any, expected_type: str) -> bool:
    if expected_type == "object":
        return isinstance(val, dict)
    if expected_type == "array":
        return isinstance(val, list)
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected_type == "boolean":
        return isinstance(val, bool)
    if expected_type == "null":
        return val is None
    return True


def validate_json_schema(data: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Pure-stdlib recursive JSON Schema subset validator."""
    errors: list[str] = []

    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _check_json_type(data, expected_type):
            errors.append(f"{path}: expected type '{expected_type}', got {type(data).__name__}")
            return errors
    elif isinstance(expected_type, list):
        if not any(_check_json_type(data, t) for t in expected_type):
            errors.append(f"{path}: expected one of types {expected_type}, got {type(data).__name__}")
            return errors

    if "enum" in schema and data not in schema["enum"]:
        errors.append(f"{path}: value {data!r} not in enum {schema['enum']!r}")

    if isinstance(data, str):
        if "minLength" in schema and len(data) < int(schema["minLength"]):
            errors.append(f"{path}: length {len(data)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(data) > int(schema["maxLength"]):
            errors.append(f"{path}: length {len(data)} > maxLength {schema['maxLength']}")

    if isinstance(data, (int, float)) and not isinstance(data, bool):
        if "minimum" in schema and data < schema["minimum"]:
            errors.append(f"{path}: {data} < minimum {schema['minimum']}")
        if "maximum" in schema and data > schema["maximum"]:
            errors.append(f"{path}: {data} > maximum {schema['maximum']}")

    if isinstance(data, dict):
        for req in schema.get("required", []):
            if req not in data:
                errors.append(f"{path}: missing required key '{req}'")
        props = schema.get("properties", {})
        for key, sub_schema in props.items():
            if key in data and isinstance(sub_schema, dict):
                errors.extend(validate_json_schema(data[key], sub_schema, f"{path}.{key}"))
        if schema.get("additionalProperties") is False:
            extra = [k for k in data if k not in props]
            if extra:
                errors.append(f"{path}: unexpected additional properties {extra}")

    if isinstance(data, list) and isinstance(schema.get("items"), dict):
        for idx, item in enumerate(data):
            errors.extend(validate_json_schema(item, schema["items"], f"{path}[{idx}]"))

    return errors


def _lookup_dot_path(data: Any, dot_path: str) -> tuple[bool, Any]:
    cur = data
    for part in dot_path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and 0 <= int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return False, None
    return True, cur


def evaluate_assertion(spec: AssertionSpec, response: ProviderResponse) -> AssertionResult:
    """Evaluate a single AssertionSpec against a ProviderResponse."""
    text = response.output
    atype = spec.type

    if response.error:
        return AssertionResult(
            type=atype,
            passed=False,
            message=f"Provider error prevented evaluation: {response.error}",
            expected=spec.value,
            actual=None,
        )

    if atype == "contains":
        needle = str(spec.value)
        haystack = text.lower() if spec.ignore_case else text
        target = needle.lower() if spec.ignore_case else needle
        ok = target in haystack
        return AssertionResult(
            type=atype,
            passed=ok,
            message="Substring found." if ok else f"Expected output to contain {needle!r}.",
            expected=needle,
            actual=text[:120],
        )

    if atype == "not_contains":
        needle = str(spec.value)
        haystack = text.lower() if spec.ignore_case else text
        target = needle.lower() if spec.ignore_case else needle
        ok = target not in haystack
        return AssertionResult(
            type=atype,
            passed=ok,
            message="Forbidden substring absent." if ok else f"Output must not contain {needle!r}.",
            expected=f"not {needle!r}",
            actual=text[:120],
        )

    if atype == "regex":
        flags = re.IGNORECASE if spec.ignore_case else 0
        ok = re.search(str(spec.value), text, flags=flags) is not None
        return AssertionResult(
            type=atype,
            passed=ok,
            message="Regex matched." if ok else f"Regex {spec.value!r} did not match output.",
            expected=spec.value,
            actual=text[:120],
        )

    if atype == "exact":
        exp = str(spec.value).strip()
        act = text.strip()
        ok = (act.lower() == exp.lower()) if spec.ignore_case else (act == exp)
        return AssertionResult(
            type=atype,
            passed=ok,
            message="Exact match." if ok else "Output did not match expected text exactly.",
            expected=exp,
            actual=act[:120],
        )

    if atype == "max_chars":
        limit = int(spec.value)
        ok = len(text) <= limit
        return AssertionResult(
            type=atype,
            passed=ok,
            message=f"Length {len(text)} <= {limit}." if ok else f"Length {len(text)} exceeds max_chars {limit}.",
            expected=limit,
            actual=len(text),
        )

    if atype == "max_latency_ms":
        limit = float(spec.value)
        ok = response.latency_ms <= limit
        return AssertionResult(
            type=atype,
            passed=ok,
            message=(
                f"Latency {response.latency_ms:.1f} ms <= {limit:.1f} ms."
                if ok
                else f"Latency {response.latency_ms:.1f} ms exceeded {limit:.1f} ms."
            ),
            expected=limit,
            actual=round(response.latency_ms, 2),
        )

    if atype == "json_valid":
        try:
            extract_json_payload(text)
            return AssertionResult(type=atype, passed=True, message="Valid JSON output.")
        except ValueError as exc:
            return AssertionResult(
                type=atype,
                passed=False,
                message=str(exc),
                expected="valid JSON",
                actual=text[:120],
            )

    if atype == "json_schema":
        try:
            parsed = extract_json_payload(text)
        except ValueError as exc:
            return AssertionResult(type=atype, passed=False, message=str(exc), actual=text[:120])
        schema = spec.value if isinstance(spec.value, dict) else {}
        errs = validate_json_schema(parsed, schema)
        ok = len(errs) == 0
        return AssertionResult(
            type=atype,
            passed=ok,
            message="JSON matches schema." if ok else "; ".join(errs),
            expected=schema,
            actual=parsed if ok else errs,
        )

    if atype == "json_equals":
        if not spec.path:
            return AssertionResult(
                type=atype,
                passed=False,
                message="json_equals assertion requires a 'path' field.",
            )
        try:
            parsed = extract_json_payload(text)
        except ValueError as exc:
            return AssertionResult(type=atype, passed=False, message=str(exc), actual=text[:120])
        found, actual_val = _lookup_dot_path(parsed, spec.path)
        if not found:
            return AssertionResult(
                type=atype,
                passed=False,
                message=f"JSON path '{spec.path}' not found.",
                expected=spec.value,
                actual=None,
            )
        ok = actual_val == spec.value
        return AssertionResult(
            type=atype,
            passed=ok,
            message=f"{spec.path} == {spec.value!r}." if ok else f"{spec.path} expected {spec.value!r}, got {actual_val!r}.",
            expected=spec.value,
            actual=actual_val,
        )

    return AssertionResult(
        type=atype,
        passed=False,
        message=f"Unknown assertion type '{atype}'.",
    )
