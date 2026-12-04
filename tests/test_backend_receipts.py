"""Secret-free provider receipts and frozen DeepSeek plumbing."""

from __future__ import annotations

from importlib import import_module
from types import SimpleNamespace

import openai

OpenAIBackend = import_module("0xreviewer.harness.backends").OpenAIBackend


def test_openai_backend_sends_disabled_thinking_and_records_hashes(monkeypatch) -> None:
    init_kwargs: dict[str, object] = {}
    request_kwargs: dict[str, object] = {}

    class Completions:
        @staticmethod
        def create(**kwargs):
            request_kwargs.update(kwargs)
            return SimpleNamespace(
                model="deepseek-v4-flash",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='{"atoms":[]}'),
                        finish_reason="stop",
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=12,
                    completion_tokens=4,
                    total_tokens=16,
                ),
            )

    def fake_openai(**kwargs):
        init_kwargs.update(kwargs)
        return SimpleNamespace(chat=SimpleNamespace(completions=Completions()))

    monkeypatch.setattr(openai, "OpenAI", fake_openai)
    backend = OpenAIBackend(
        "deepseek-v4-flash",
        api_key="test-only-secret",
        base_url="https://api.deepseek.com",
        temperature=0.0,
        timeout_s=30,
        max_retries=0,
        thinking="disabled",
    )

    assert backend.complete("label-free prompt") == '{"atoms":[]}'
    assert init_kwargs == {
        "api_key": "test-only-secret",
        "base_url": "https://api.deepseek.com",
        "timeout": 30,
        "max_retries": 0,
    }
    assert request_kwargs["model"] == "deepseek-v4-flash"
    assert request_kwargs["temperature"] == 0.0
    assert request_kwargs["extra_body"] == {"thinking": {"type": "disabled"}}
    receipts = backend.request_receipts
    assert len(receipts) == 1
    assert receipts[0]["status"] == "completed"
    assert receipts[0]["provider_response_model"] == "deepseek-v4-flash"
    assert receipts[0]["thinking"] == "disabled"
    assert receipts[0]["usage"] == {
        "prompt_tokens": 12,
        "completion_tokens": 4,
        "total_tokens": 16,
    }
    assert "label-free prompt" not in str(receipts)
    assert "test-only-secret" not in str(receipts)


def test_openai_backend_records_failed_call_without_prompt(monkeypatch) -> None:
    class Completions:
        @staticmethod
        def create(**kwargs):
            del kwargs
            raise TimeoutError("provider timeout")

    monkeypatch.setattr(
        openai,
        "OpenAI",
        lambda **kwargs: SimpleNamespace(
            chat=SimpleNamespace(completions=Completions()), init_kwargs=kwargs
        ),
    )
    backend = OpenAIBackend(
        "deepseek-v4-flash",
        api_key="test-only-secret",
        base_url="https://api.deepseek.com",
        timeout_s=30,
        max_retries=0,
        thinking="disabled",
    )

    try:
        backend.complete("sensitive source excerpt")
    except TimeoutError:
        pass
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("fake backend must raise")

    receipts = backend.request_receipts
    assert receipts[0]["status"] == "error"
    assert receipts[0]["error_type"] == "TimeoutError"
    assert "sensitive source excerpt" not in str(receipts)
    assert "provider timeout" not in str(receipts)
