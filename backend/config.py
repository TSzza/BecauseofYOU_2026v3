from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PROMPT_DIR = ROOT / "prompts"
DESIGN_DIR = ROOT / "game_design"

# Source-code model configuration.
# Fill API key here when you want the demo to call a real model.
# provider: "mock", "openai", or "deepseek".
MODEL_SETTINGS = {
    "provider": "deepseek",
    "model": "deepseek-chat",
    "api_key": "sk-2506b59e698544cb8621d00e3c6ece08",
    "base_url": "https://api.deepseek.com/v1",
    "failure_policy": "raise",
    "temperature": 0.2,
    "max_tokens": 16000,
    # A DNS/connectivity failure should fail fast enough for the caller's
    # bounded retry protocol to recover, while allowing normal completions.
    "request_timeout_seconds": 60,
}

MODEL_PROVIDER = str(MODEL_SETTINGS["provider"]).lower()
MODEL_NAME = str(MODEL_SETTINGS["model"])
MODEL_FAILURE_POLICY = str(MODEL_SETTINGS["failure_policy"]).lower()
OPENAI_API_KEY = str(MODEL_SETTINGS["api_key"])
OPENAI_BASE_URL = str(MODEL_SETTINGS["base_url"]).rstrip("/")
MODEL_TEMPERATURE = float(MODEL_SETTINGS["temperature"])
MODEL_MAX_TOKENS = int(MODEL_SETTINGS["max_tokens"])
MODEL_REQUEST_TIMEOUT_SECONDS = int(MODEL_SETTINGS["request_timeout_seconds"])


def apply_model_settings(settings: dict[str, str]) -> None:
    """Update runtime model settings for tests and explicit in-process tools."""
    global MODEL_PROVIDER, MODEL_NAME, MODEL_FAILURE_POLICY, OPENAI_API_KEY, OPENAI_BASE_URL, MODEL_TEMPERATURE, MODEL_MAX_TOKENS, MODEL_REQUEST_TIMEOUT_SECONDS
    MODEL_SETTINGS.update(settings)
    MODEL_PROVIDER = str(MODEL_SETTINGS["provider"]).lower()
    MODEL_NAME = str(MODEL_SETTINGS["model"])
    MODEL_FAILURE_POLICY = str(MODEL_SETTINGS["failure_policy"]).lower()
    OPENAI_API_KEY = str(MODEL_SETTINGS["api_key"])
    OPENAI_BASE_URL = str(MODEL_SETTINGS["base_url"]).rstrip("/")
    MODEL_TEMPERATURE = float(MODEL_SETTINGS["temperature"])
    MODEL_MAX_TOKENS = int(MODEL_SETTINGS["max_tokens"])
    MODEL_REQUEST_TIMEOUT_SECONDS = int(MODEL_SETTINGS["request_timeout_seconds"])
