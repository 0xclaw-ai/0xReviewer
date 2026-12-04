from __future__ import annotations

from benchmark.audit import _package_version


def test_missing_package_version_is_none() -> None:
    assert _package_version("package-that-must-not-exist-0xreviewer") is None
