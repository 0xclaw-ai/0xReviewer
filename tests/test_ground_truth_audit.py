from importlib import import_module
from io import BytesIO
import zipfile

import pytest

_ground_truth_audit = import_module("0xreviewer.bench.ground_truth_audit")

EvidencePointer = _ground_truth_audit.EvidencePointer
_resolve_pointer = _ground_truth_audit._resolve_pointer
artifact_category = _ground_truth_audit.artifact_category
parse_structured_note = _ground_truth_audit.parse_structured_note


def test_structured_note_parses_pointers_and_inner_semicolon() -> None:
    evidence, observation, rationale, pointers = parse_structured_note(
        "evidence=repo0:src/app.ts:3-7, repo1:flow/Main.xaml:9; "
        "observation=first fact; second fact; rationale=the dependency is reached"
    )

    assert evidence == "repo0:src/app.ts:3-7, repo1:flow/Main.xaml:9"
    assert observation == "first fact; second fact"
    assert rationale == "the dependency is reached"
    assert pointers == (
        EvidencePointer(repo_index=0, path="src/app.ts", start=3, end=7),
        EvidencePointer(repo_index=1, path="flow/Main.xaml", start=9, end=9),
    )


def test_structured_note_accepts_only_exact_unavailable_phrase() -> None:
    parsed = parse_structured_note(
        "evidence=repository unavailable at submission-time cutoff; "
        "observation=no pinned snapshot; rationale=review is inconclusive"
    )
    assert parsed[3] == ()

    with pytest.raises(ValueError, match="repoN"):
        parse_structured_note(
            "evidence=README only; observation=no source; rationale=review is inconclusive"
        )


def test_pointer_resolution_reads_direct_and_archive_member_bytes() -> None:
    archive_bytes = BytesIO()
    with zipfile.ZipFile(archive_bytes, "w") as archive:
        archive.writestr("workflow/Main.xaml", "one\ntwo\nthree\n")
    states = {
        ("real-labeled-001", 0): {
            "commit": "a" * 40,
            "by_path": {
                "src/app.ts": ("100644", "blob", "1" * 40, 17, "src/app.ts"),
                "bundle.uis": ("100644", "blob", "2" * 40, 10, "bundle.uis"),
            },
            "contents": {
                "1" * 40: b"line one\nline two\n",
                "2" * 40: archive_bytes.getvalue(),
            },
        }
    }
    issues: list[dict[str, str | None]] = []

    direct = _resolve_pointer(
        "real-labeled-001",
        EvidencePointer(repo_index=0, path="src/app.ts", start=2, end=2),
        states,
        issues,
        [],
    )
    member = _resolve_pointer(
        "real-labeled-001",
        EvidencePointer(
            repo_index=0,
            path="bundle.uis!workflow/Main.xaml",
            start=2,
            end=3,
        ),
        states,
        issues,
        [],
    )

    assert issues == []
    assert direct["valid"] is True
    assert direct["excerpt"] == "line two"
    assert member["valid"] is True
    assert member["archive_member"] == "workflow/Main.xaml"
    assert member["excerpt"] == "two\nthree"


def test_pointer_resolution_rejects_out_of_range_lines() -> None:
    states = {
        ("real-labeled-001", 0): {
            "commit": "a" * 40,
            "by_path": {"app.py": ("100644", "blob", "1" * 40, 2, "app.py")},
            "contents": {"1" * 40: b"x\n"},
        }
    }
    issues: list[dict[str, str | None]] = []
    result = _resolve_pointer(
        "real-labeled-001",
        EvidencePointer(repo_index=0, path="app.py", start=2, end=2),
        states,
        issues,
        [],
    )

    assert result["valid"] is False
    assert issues[0]["field"] == "evidence"
    assert "exceeds" in str(issues[0]["message"])


def test_pointer_resolution_clips_an_approximate_end_to_pinned_eof() -> None:
    states = {
        ("real-labeled-001", 0): {
            "commit": "a" * 40,
            "by_path": {"app.py": ("100644", "blob", "1" * 40, 2, "app.py")},
            "contents": {"1" * 40: b"x\n"},
        }
    }
    issues: list[dict[str, str | None]] = []
    warnings: list[dict[str, str | None]] = []
    result = _resolve_pointer(
        "real-labeled-001",
        EvidencePointer(repo_index=0, path="app.py", start=1, end=2),
        states,
        issues,
        warnings,
    )

    assert issues == []
    assert result["valid"] is True
    assert result["normalized_end_line"] == 1
    assert warnings[0]["field"] == "evidence_line_end"


def test_artifact_categories_distinguish_code_docs_and_native_packages() -> None:
    assert artifact_category("src/app.ts") == "source_code"
    assert artifact_category("CMakeLists.txt") == "build_source"
    assert artifact_category("bundle.uis!workflow/Main.xaml") == "executable_workflow"
    assert artifact_category("outer.zip!inner/package.nupkg") == "native_package"
    assert artifact_category("README.md") == "documentation"
