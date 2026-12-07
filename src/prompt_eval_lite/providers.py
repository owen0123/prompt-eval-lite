"""Model provider adapters (offline MockProvider and stdlib OpenAICompatProvider)."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .types import ProviderResponse


class BaseProvider:
    model_name: str = "base"

    def generate(
        self, system_prompt: str, user_prompt: str, case_id: str
    ) -> ProviderResponse:
        raise NotImplementedError


class MockProvider(BaseProvider):
    """Deterministic offline provider backed by a JSON/dict map keyed by case_id."""

    def __init__(
        self,
        responses: dict[str, Any],
        model_name: str = "mock-replay",
    ) -> None:
        self.responses = responses
        self.model_name = model_name

    @classmethod
    def from_file(cls, path: str | Path) -> "MockProvider":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        model = str(data.get("model", "mock-replay")) if "cases" in data else "mock-replay"
        mapping = data["cases"] if "cases" in data else data
        return cls(responses=mapping, model_name=model)

    def generate(
        self, system_prompt: str, user_prompt: str, case_id: str
    ) -> ProviderResponse:
        entry = self.responses.get(case_id)
        if entry is None:
            return ProviderResponse(
                output="",
                latency_ms=0.0,
                model=self.model_name,
                error=f"No mock response defined for case '{case_id}'.",
            )
        if isinstance(entry, str):
            return ProviderResponse(
                output=entry,
                latency_ms=12.0,
                prompt_tokens=max(1, len(system_prompt + user_prompt) // 4),
                completion_tokens=max(1, len(entry) // 4),
                model=self.model_name,
            )
        output = str(entry.get("output", ""))
        return ProviderResponse(
            output=output,
            latency_ms=float(entry.get("latency_ms", 15.0)),
            prompt_tokens=int(entry.get("prompt_tokens", max(1, len(user_prompt) // 4))),
            completion_tokens=int(entry.get("completion_tokens", max(1, len(output) // 4))),
            model=str(entry.get("model", self.model_name)),
            error=entry.get("error"),
        )


class OpenAICompatProvider(BaseProvider):
    """Pure-stdlib HTTP client for any OpenAI-compatible /chat/completions endpoint."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
        timeout_sec: float = 30.0,
    ) -> None:
        self.model_name = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.temperature = temperature
        self.timeout_sec = timeout_sec

    def generate(
        self, system_prompt: str, user_prompt: str, case_id: str
    ) -> ProviderResponse:
        api_key = os.environ.get(self.api_key_env, "")
        url = f"{self.base_url}/chat/completions"
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        payload = json.dumps(
            {
                "model": self.model_name,
                "temperature": self.temperature,
                "messages": messages,
            }
        ).encode("utf-8")

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                raw = resp.read().decode("utf-8")
            latency_ms = (time.perf_counter() - t0) * 1000.0
            body = json.loads(raw)
            content = body["choices"][0]["message"]["content"]
            usage = body.get("usage", {})
            return ProviderResponse(
                output=content or "",
                latency_ms=latency_ms,
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
                model=str(body.get("model", self.model_name)),
            )
        except urllib.error.HTTPError as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return ProviderResponse(
                output="",
                latency_ms=latency_ms,
                model=self.model_name,
                error=f"HTTP {exc.code}: {exc.reason}",
            )
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return ProviderResponse(
                output="",
                latency_ms=latency_ms,
                model=self.model_name,
                error=str(exc),
            )
