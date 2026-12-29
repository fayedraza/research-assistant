"""Thin wrapper around the Anthropic Messages API.

This is the only module that imports the `anthropic` SDK. Everything else
talks to the `LLM` protocol, so tests can pass a fake.

Requests built elsewhere must not contain `temperature`, `top_p`, `top_k`
or a forced `tool_choice`; current models refuse them.
"""
from __future__ import annotations

from typing import Any, Protocol

DEFAULT_MODEL = "claude-opus-5-5"  # fallback only; the real value comes from config


class LLM(Protocol):
    def messages_create(self, **kwargs: Any) -> Any: ...


class LLMError(RuntimeError):
    """A call to the model failed. The message is safe to show to the user."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


class LLMConfigError(LLMError):
    """The client cannot be built (for example, no API key)."""


_BANNED_KWARGS = ("temperature", "top_p", "top_k", "tool_choice")


class AnthropicLLM:
    """`LLM` backed by `anthropic.Anthropic().messages.create`."""

    def __init__(self, api_key: str | None = None, client: Any = None) -> None:
        if client is not None:
            self._client = client
            return
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise LLMConfigError("The 'anthropic' package is not installed.") from exc
        if not api_key:
            raise LLMConfigError(
                "ANTHROPIC_API_KEY is not set. Add it to your .env file or environment."
            )
        # The SDK's default retries (with backoff) are kept on purpose.
        self._client = anthropic.Anthropic(api_key=api_key)

    def messages_create(self, **kwargs: Any) -> Any:
        for key in _BANNED_KWARGS:
            if key in kwargs:
                raise ValueError(f"'{key}' must not be sent to current models")
        try:
            import anthropic
        except ImportError:  # pragma: no cover - only with an injected client
            return self._client.messages.create(**kwargs)
        try:
            return self._client.messages.create(**kwargs)
        except anthropic.APIStatusError as exc:
            raise LLMError(_status_message(exc.status_code, kwargs.get("model")), exc.status_code) from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"Could not reach the Anthropic API: {exc}") from exc
        except anthropic.APIError as exc:
            raise LLMError(f"Anthropic API error: {exc}") from exc


def _status_message(status: int, model: Any) -> str:
    if status == 401:
        return "Anthropic rejected the API key (401). Check ANTHROPIC_API_KEY."
    if status == 403:
        return "The API key is not allowed to use this model or feature (403)."
    if status == 404:
        return (
            f"Model {model!r} was not found (404). Check ANSWER_MODEL / POLICY_MODEL "
            "in your configuration."
        )
    if status == 400:
        return (
            "Anthropic rejected the request (400). The installed SDK or the model may "
            "not support a feature used here (citations or structured outputs)."
        )
    if status == 429:
        return "Anthropic rate limit reached (429). Wait a moment and retry."
    if status in (500, 502, 503, 529):
        return f"The Anthropic API is unavailable or overloaded ({status}). Retry shortly."
    return f"Anthropic API returned status {status}."


def make_llm(settings: Any) -> AnthropicLLM:
    """Build the real client from Settings (reads `anthropic_api_key`)."""
    return AnthropicLLM(api_key=getattr(settings, "anthropic_api_key", None))
