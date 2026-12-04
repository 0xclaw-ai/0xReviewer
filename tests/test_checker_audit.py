from __future__ import annotations

from benchmark.checker_audit import _contains_secret


def test_secret_scan_allows_normal_sk_hyphenated_words() -> None:
    assert not _contains_secret("This is sk-related evidence.")


def test_secret_scan_rejects_key_like_values() -> None:
    assert _contains_secret("OPENAI_API_KEY = value")
    assert _contains_secret("token=sk-abcdefghijklmnopqrstuvwxyz012345")
