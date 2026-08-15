from __future__ import annotations

import json
import http.client
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from backend import config


@dataclass
class ModelResult:
    data: dict[str, Any] | None
    raw_text: str = ""
    error: str | None = None
    status_code: int | None = None
    provider: str = field(default_factory=lambda: config.MODEL_PROVIDER)
    model: str = field(default_factory=lambda: config.MODEL_NAME)
    base_url: str = field(default_factory=lambda: config.OPENAI_BASE_URL)

    @property
    def ok(self) -> bool:
        return self.data is not None and self.error is None

    def diagnostics(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "provider": self.provider,
            "model": self.model,
            "base_url": self.base_url,
            "status_code": self.status_code,
            "error": self.error,
        }


class ModelGateway:
    """OpenAI-compatible JSON client with explicit, inspectable failures."""

    @property
    def enabled(self) -> bool:
        return config.MODEL_PROVIDER in {"openai", "deepseek"} and bool(config.OPENAI_API_KEY)

    def require_enabled(self) -> None:
        if config.MODEL_PROVIDER not in {"openai", "deepseek"}:
            raise RuntimeError('MODEL_SETTINGS["provider"] must be openai or deepseek for LLM mode')
        if not config.OPENAI_API_KEY:
            raise RuntimeError('MODEL_SETTINGS["api_key"] is required for LLM mode')

    def generate_json(self, system_prompt: str, user_payload: dict[str, Any]) -> ModelResult:
        if not self.enabled:
            return ModelResult(None, error="model gateway is disabled")
        stage = user_payload.get("stage")
        # Runtime copy is deliberately short; a large global completion budget
        # makes interactive turns wait for tokens they are forbidden to use.
        stage_max_tokens = {
            "designer_narrative": 8000,
            "designer_measurement": 12000,
            "opening": 1200,
            "realize_round": 1800,
            "realize_stem": 1700,
            "extract_scene_memory": 2400,
            "realize_options": 2600,
            "semantic_audit": 1800,
            "semantic_audit_challenge": 1800,
            "propose": 3000,
            "evaluate": 2400,
            "interpret_free_text": 600,
            "critic": 3000,
        }.get(stage, config.MODEL_MAX_TOKENS)
        payload = {
            "model": config.MODEL_NAME,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
            ],
            "response_format": {"type": "json_object"},
            "temperature": config.MODEL_TEMPERATURE,
            "max_tokens": stage_max_tokens,
        }
        request = urllib.request.Request(
            f"{config.OPENAI_BASE_URL}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Authorization": f"Bearer {config.OPENAI_API_KEY}", "Content-Type": "application/json"},
            method="POST",
        )
        last_network_error = None
        # Transient EOF/TLS resets are common on long DeepSeek completions.
        # Keep the request idempotent and retry transport failures with
        # exponential backoff before surfacing an error to the agent layer.
        # This is deliberately bounded so a genuinely unavailable provider
        # still fails cleanly.
        transport_attempts = 6
        for attempt in range(transport_attempts):
            try:
                with urllib.request.urlopen(request, timeout=config.MODEL_REQUEST_TIMEOUT_SECONDS) as response:
                    status = response.status
                    result = json.loads(response.read().decode("utf-8"))
                choice = result["choices"][0]
                raw = choice["message"]["content"]
                if choice.get("finish_reason") == "length":
                    return ModelResult(
                        None, raw_text=raw, status_code=status,
                        error=f"model output truncated at token limit ({stage_max_tokens} tokens)",
                    )
                return ModelResult(self._parse_json(raw), raw_text=raw, status_code=status)
            except urllib.error.HTTPError as error:
                body = error.read().decode("utf-8", errors="replace")[:2000]
                if error.code not in {408, 409, 425, 429, 500, 502, 503, 504} or attempt == transport_attempts - 1:
                    return ModelResult(None, error=f"HTTP {error.code}: {body}", status_code=error.code)
                last_network_error = f"HTTP {error.code}: {body}"
            except (urllib.error.URLError, TimeoutError, http.client.IncompleteRead, ConnectionError) as error:
                last_network_error = f"network error: {error}"
                if attempt == transport_attempts - 1:
                    return ModelResult(None, error=last_network_error)
            except (KeyError, ValueError, json.JSONDecodeError) as error:
                return ModelResult(None, error=f"invalid model response: {error}")
            time.sleep(min(12, 1.8 ** attempt))
        return ModelResult(None, error=last_network_error or "model request failed")

    @staticmethod
    def _parse_json(text: str) -> dict[str, Any]:
        cleaned = text.strip()
        fenced = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.S)
        if fenced:
            cleaned = fenced.group(1).strip()
        try:
            value = json.loads(cleaned)
        except json.JSONDecodeError:
            start, end = cleaned.find("{"), cleaned.rfind("}")
            if start < 0 or end <= start:
                raise
            value = json.loads(cleaned[start : end + 1])
        if not isinstance(value, dict):
            raise ValueError("model JSON root must be an object")
        return value
