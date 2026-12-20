"""Small environment-configured OpenAI-compatible client with safe fallback."""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from decimal import Decimal
from pathlib import Path
from typing import Any

from usage import UsageRecorder


class LLMError(RuntimeError):
    """Raised when a configured model call cannot be completed safely."""


def _load_local_env() -> None:
    """Load simple KEY=VALUE settings without overriding process variables."""
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


class OpenAICompatibleClient:
    def __init__(self, recorder: UsageRecorder) -> None:
        _load_local_env()
        self.recorder = recorder
        self.provider = os.getenv("BUY_WAIT_LLM_PROVIDER", "openai-compatible")
        self.model = os.getenv("BUY_WAIT_LLM_MODEL", "")
        self.base_url = os.getenv("BUY_WAIT_LLM_BASE_URL", "").rstrip("/")
        self.api_key = os.getenv("BUY_WAIT_LLM_API_KEY", "")
        self.offline = os.getenv("BUY_WAIT_OFFLINE", "0").lower() in {"1", "true", "yes"}
        self.input_cost = Decimal(os.getenv("BUY_WAIT_INPUT_COST_PER_TOKEN", "0"))
        self.output_cost = Decimal(os.getenv("BUY_WAIT_OUTPUT_COST_PER_TOKEN", "0"))
        self._cache: dict[str, Any] = {}

    def _cache_key(self, purpose: str, payload: object) -> str:
        encoded = json.dumps([purpose, payload], sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def complete_json(self, request_id: str, purpose: str, payload: object) -> dict[str, Any] | None:
        key = self._cache_key(purpose, payload)
        if key in self._cache:
            return self._cache[key]
        if self.offline:
            self.recorder.add(request_id, self.provider, self.model or "offline", purpose, status="fallback")
            return None
        if not self.api_key or not self.base_url or not self.model:
            raise LLMError("BUY_WAIT_LLM_API_KEY, BUY_WAIT_LLM_BASE_URL, and BUY_WAIT_LLM_MODEL are required")
        prompt = json.dumps(payload, ensure_ascii=True, sort_keys=True)
        request_body = json.dumps(
            {"model": self.model, "messages": [{"role": "user", "content": prompt}], "response_format": {"type": "json_object"}}
        ).encode("utf-8")
        http_request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=request_body,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(http_request, timeout=60) as response:
                body = json.loads(response.read().decode("utf-8"))
            content = body["choices"][0]["message"]["content"]
            result = json.loads(content)
            usage = body.get("usage", {})
            input_tokens = int(usage.get("prompt_tokens", len(prompt) // 4))
            output_tokens = int(usage.get("completion_tokens", len(content) // 4))
            cost = input_tokens * self.input_cost + output_tokens * self.output_cost
            self.recorder.add(request_id, self.provider, self.model, purpose, input_tokens, output_tokens, cost)
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise LLMError(f"model call failed for {purpose}: {exc}") from exc
        self._cache[key] = result
        return result

    def interpret_request(self, request_id: str, request_text: str, request_type: str) -> dict[str, Any] | None:
        return self.complete_json(
            request_id,
            "interpret_request",
            {"request_type": request_type, "request_text": request_text},
        )

    def extract_message_facts(self, request_id: str, messages: list[dict[str, str]]) -> list[dict[str, Any]]:
        result = self.complete_json(request_id, "extract_message_facts", {"messages": messages})
        if not isinstance(result, dict) or not isinstance(result.get("facts"), list):
            return []
        return [fact for fact in result["facts"] if isinstance(fact, dict)]

    def extract_image_amount(self, request_id: str, image_path: str, event_id: str) -> dict[str, Any] | None:
        return self.complete_json(
            request_id,
            "extract_image_amount",
            {"image_path": image_path, "event_id": event_id},
        )

    def explain_decision(self, request_id: str, deterministic_result: dict[str, Any], evidence_summary: object) -> str | None:
        result = self.complete_json(
            request_id,
            "explain_decision",
            {"deterministic_result": deterministic_result, "evidence_summary": evidence_summary},
        )
        if not isinstance(result, dict):
            return None
        explanation = result.get("explanation")
        return explanation.strip() if isinstance(explanation, str) and explanation.strip() else None