"""LLM backend interface plus one real (OpenAI) and one offline (Fake) implementation.

The backend is language + plumbing only. It never decides a verdict; a baseline calls it
and parses the text. Tests and dry runs use FakeBackend, so M0 needs no network or API key.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import os
import threading
from typing import Any, Callable, Protocol, runtime_checkable


@runtime_checkable
class LLMBackend(Protocol):
    id: str

    def complete(self, prompt: str, *, system: str | None = None) -> str: ...


class OpenAIBackend:
    """Thin OpenAI-compatible adapter.

    The default path targets OpenAI. Passing ``base_url`` (or setting ``OPENAI_BASE_URL``)
    lets the same harness run against OpenAI-compatible providers such as DeepSeek.
    """

    def __init__(
        self,
        model: str,
        *,
        temperature: float = 0.0,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float | None = None,
        max_retries: int | None = None,
        thinking: str | None = None,
    ) -> None:
        from openai import OpenAI  # lazy: offline tests do not import openai

        resolved_base_url, resolved_api_key = resolve_openai_compatible_endpoint(
            model=model,
            base_url=base_url,
            api_key=api_key,
        )
        kwargs: dict[str, object] = {}
        if resolved_api_key:
            kwargs["api_key"] = resolved_api_key
        if resolved_base_url:
            kwargs["base_url"] = resolved_base_url
        if timeout_s is not None:
            kwargs["timeout"] = timeout_s
        if max_retries is not None:
            kwargs["max_retries"] = max_retries
        self._client = OpenAI(**kwargs)
        self._model = model
        self._temperature = temperature
        if thinking not in {None, "enabled", "disabled"}:
            raise ValueError("thinking must be enabled, disabled, or None")
        self._thinking = thinking
        self._base_url = resolved_base_url
        self._response_models: set[str] = set()
        self._request_receipts: list[dict[str, Any]] = []
        self._next_call_index = 0
        self._response_models_lock = threading.Lock()
        self.id = f"{_provider_id(model, resolved_base_url)}:{model}"

    @property
    def response_models(self) -> tuple[str, ...]:
        """Return provider-reported model IDs observed by this backend instance."""

        with self._response_models_lock:
            return tuple(sorted(self._response_models))

    @property
    def request_receipts(self) -> tuple[dict[str, Any], ...]:
        """Return secret-free hashes and provider metadata for every attempted call."""

        with self._response_models_lock:
            return tuple(dict(item) for item in self._request_receipts)

    def complete(self, prompt: str, *, system: str | None = None) -> str:
        with self._response_models_lock:
            call_index = self._next_call_index
            self._next_call_index += 1
        started_at = datetime.now(timezone.utc).isoformat()
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        try:
            request: dict[str, Any] = {
                "model": self._model,
                "messages": messages,
                "temperature": self._temperature,
            }
            if self._thinking is not None:
                request["extra_body"] = {"thinking": {"type": self._thinking}}
            resp = self._client.chat.completions.create(**request)
            response_text = resp.choices[0].message.content or ""
        except Exception as exc:
            with self._response_models_lock:
                self._request_receipts.append(
                    {
                        "call_index": call_index,
                        "started_at_utc": started_at,
                        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                        "requested_model": self._model,
                        "temperature": self._temperature,
                        "thinking": self._thinking,
                        "system_sha256": _text_sha256(system or ""),
                        "prompt_sha256": _text_sha256(prompt),
                        "status": "error",
                        "error_type": type(exc).__name__,
                    }
                )
            raise
        receipt = {
            "call_index": call_index,
            "started_at_utc": started_at,
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "requested_model": self._model,
            "provider_response_model": resp.model or None,
            "temperature": self._temperature,
            "thinking": self._thinking,
            "system_sha256": _text_sha256(system or ""),
            "prompt_sha256": _text_sha256(prompt),
            "response_sha256": _text_sha256(response_text),
            "finish_reason": (
                str(resp.choices[0].finish_reason)
                if resp.choices and resp.choices[0].finish_reason is not None
                else None
            ),
            "usage": _usage_receipt(resp.usage),
            "status": "completed",
            "error_type": None,
        }
        with self._response_models_lock:
            if resp.model:
                self._response_models.add(resp.model)
            self._request_receipts.append(receipt)
        return response_text


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _usage_receipt(usage: object | None) -> dict[str, int] | None:
    if usage is None:
        return None
    out: dict[str, int] = {}
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = getattr(usage, name, None)
        if isinstance(value, int):
            out[name] = value
    return out or None


def resolve_openai_compatible_endpoint(
    *,
    model: str,
    base_url: str | None = None,
    api_key: str | None = None,
) -> tuple[str | None, str | None]:
    """Resolve a host-side OpenAI-compatible endpoint without exposing its key."""

    resolved_base_url = _resolve_base_url(model, base_url)
    resolved_api_key = _resolve_api_key(
        model=model,
        base_url=resolved_base_url,
        api_key=api_key,
    )
    return resolved_base_url, resolved_api_key


def _resolve_base_url(model: str, base_url: str | None) -> str | None:
    if base_url:
        return base_url.rstrip("/")
    if model.startswith("deepseek-"):
        selected = (
            os.environ.get("DEEPSEEK_BASE_URL")
            or os.environ.get("DEEPSEEK_API_BASE")
            or "https://api.deepseek.com"
        )
    else:
        selected = os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_BASE")
    if selected:
        return selected.rstrip("/")
    return None


def _resolve_api_key(*, model: str, base_url: str | None, api_key: str | None) -> str | None:
    if api_key:
        return api_key
    names = ("OPENAI_API_KEY",)
    if _provider_id(model, base_url) == "deepseek":
        names = ("DEEPSEEK_API_KEY", "OPENAI_API_KEY")
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def _provider_id(model: str, base_url: str | None) -> str:
    if model.startswith("deepseek-") or (base_url is not None and "deepseek" in base_url):
        return "deepseek"
    if base_url:
        return "openai-compatible"
    return "openai"


class FakeBackend:
    """Deterministic, offline backend for tests and dry runs.

    Pass a ``script`` callable to map a prompt to a canned completion; otherwise it
    returns a fixed inconclusive answer.
    """

    def __init__(
        self,
        script: Callable[[str], str] | None = None,
        *,
        id: str = "fake:deterministic",
    ) -> None:
        self._script = script
        self.id = id

    def complete(self, prompt: str, *, system: str | None = None) -> str:
        if self._script is not None:
            return self._script(prompt)
        return "inc\nreason: fake backend default"
