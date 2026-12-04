"""Fail-closed audit for a code-referenced Final-151 human annotation table.

This module never accepts prediction paths.  It binds a completed human table to the frozen
label-free cohort, then resolves every cited source location from the exact pinned Git object
tree.  Host worktree projection is deliberately not used for evidence reads.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
from typing import Any
import zipfile

from .annotation import _project_rows, validate_annotation_markdown
from .git_snapshot import _batch_contents, _tree_entries
from .prediction_manifest import load_prediction_manifest
from .real_labeled import parse_real_labeled_markdown
from .repo_pins import load_repo_pins, normalized_github_url
from .repos import github_repo_specs
from ..schema import Verdict


SCHEMA_VERSION = "final-151-code-evidence-audit-v1"
UNAVAILABLE_EVIDENCE = "repository unavailable at submission-time cutoff"
_POINTER_RE = re.compile(
    r"repo(?P<repo_index>\d+):(?P<path>.*?):(?P<start>\d+)"
    r"(?:-(?P<end>\d+))?(?=,\s*repo\d+:|$)"
)
_SOURCE_SUFFIXES = frozenset(
    {
        ".c",
        ".cc",
        ".cpp",
        ".cs",
        ".cxx",
        ".dart",
        ".go",
        ".h",
        ".hpp",
        ".htm",
        ".html",
        ".ipynb",
        ".jac",
        ".java",
        ".js",
        ".jsx",
        ".kt",
        ".kts",
        ".mjs",
        ".move",
        ".php",
        ".py",
        ".pyi",
        ".rb",
        ".rs",
        ".sh",
        ".sol",
        ".svelte",
        ".swift",
        ".ts",
        ".tsx",
        ".vue",
    }
)
_WORKFLOW_SUFFIXES = frozenset({".bpmn", ".flow", ".xaml"})
_PACKAGE_SUFFIXES = frozenset({".apk", ".jar", ".nupkg", ".uis", ".wasm", ".whl"})
_ARCHIVE_SUFFIXES = frozenset({".tar", ".tgz", ".zip"})
_BUILD_NAMES = frozenset(
    {"cmakelists.txt", "dockerfile", "gemfile", "makefile", "meson.build"}
)
_IMPLEMENTATION_CATEGORIES = frozenset(
    {"source_code", "executable_workflow", "native_package", "build_source"}
)


@dataclass(frozen=True)
class EvidencePointer:
    repo_index: int
    path: str
    start: int
    end: int


def parse_structured_note(note: str) -> tuple[str, str, str, tuple[EvidencePointer, ...]]:
    """Parse the rater's evidence/observation/rationale note without losing inner semicolons."""

    observation_marker = "; observation="
    rationale_marker = "; rationale="
    if not note.startswith("evidence="):
        raise ValueError("annotation_notes must start with evidence=")
    observation_at = note.find(observation_marker)
    rationale_at = note.rfind(rationale_marker)
    if observation_at < 0 or rationale_at <= observation_at:
        raise ValueError("annotation_notes must contain observation= and rationale=")
    evidence = note[len("evidence=") : observation_at].strip()
    observation = note[observation_at + len(observation_marker) : rationale_at].strip()
    rationale = note[rationale_at + len(rationale_marker) :].strip()
    if not evidence or not observation or not rationale:
        raise ValueError("structured annotation note fields must not be empty")
    if evidence == UNAVAILABLE_EVIDENCE:
        return evidence, observation, rationale, ()

    matches = tuple(_POINTER_RE.finditer(evidence))
    if not matches:
        raise ValueError("evidence must contain a repoN:path:line pointer")
    cursor = 0
    pointers: list[EvidencePointer] = []
    for match in matches:
        separator = evidence[cursor : match.start()]
        if separator not in {"", ", "}:
            raise ValueError(f"unparsed evidence text: {separator!r}")
        start = int(match.group("start"))
        end = int(match.group("end") or start)
        if start < 1 or end < start:
            raise ValueError("evidence line ranges must be positive and ordered")
        pointers.append(
            EvidencePointer(
                repo_index=int(match.group("repo_index")),
                path=match.group("path"),
                start=start,
                end=end,
            )
        )
        cursor = match.end()
    if evidence[cursor:]:
        raise ValueError(f"unparsed evidence text: {evidence[cursor:]!r}")
    return evidence, observation, rationale, tuple(pointers)


def audit_ground_truth(
    *,
    labels_path: str | Path,
    prediction_manifest_path: str | Path,
    assignments_path: str | Path,
    availability_path: str | Path,
    repo_pins_path: str | Path,
    primary_cache_dir: str | Path,
    fallback_cache_dir: str | Path | None = None,
    adjudication_receipt_path: str | Path | None = None,
    expected_rows: int = 151,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Audit one candidate ground truth and return a receipt plus a per-row evidence ledger."""

    label_source = Path(labels_path)
    text = label_source.read_text(encoding="utf-8")
    validation = validate_annotation_markdown(text)
    issues: list[dict[str, str | None]] = []
    warnings: list[dict[str, str | None]] = []
    if not validation.complete:
        issues.extend(
            {
                "submission_id": None,
                "field": issue.field,
                "message": issue.message,
            }
            for issue in validation.issues
        )
    if validation.total_rows != expected_rows:
        _issue(issues, None, "row_count", f"expected {expected_rows}, got {validation.total_rows}")

    header, raw_rows = _project_rows(text)
    for raw in raw_rows:
        submission_id = _submission_id(raw.get("新编号", ""))
        if raw.get("是否存在cem", "").strip():
            _issue(issues, submission_id, "是否存在cem", "hidden legacy verdict is not empty")
        if raw.get("证据", "").strip():
            _issue(issues, submission_id, "证据", "hidden legacy evidence is not empty")
    if not set(("human_verdict", "annotator_id", "annotation_notes")).issubset(header):
        _issue(issues, None, "table", "required audited annotation columns are missing")

    candidate_records = parse_real_labeled_markdown(text)
    candidate_by_id = {record.id: record for record in candidate_records}
    manifest_records = load_prediction_manifest(prediction_manifest_path)
    manifest_by_id = {record.id: record for record in manifest_records}
    assignments = _read_jsonl(assignments_path)
    expected_assignments = {
        str(row["submission_id"]): row
        for row in assignments
        if row.get("eligible") is True and row.get("cohort") in {"prevalence", "accuracy"}
    }
    expected_ids = set(expected_assignments)
    if len(expected_ids) != expected_rows:
        _issue(
            issues,
            None,
            "assignments",
            f"frozen assignments contain {len(expected_ids)} eligible Final rows",
        )
    if set(manifest_by_id) != expected_ids:
        _issue(issues, None, "prediction_manifest", "label-free manifest does not match cohort")
    if set(candidate_by_id) != expected_ids:
        _issue(issues, None, "claim_coverage", "annotation rows do not exactly match Final cohort")

    metadata_fields = (
        "source",
        "project",
        "event",
        "award_status",
        "project_url",
        "repo_url",
        "dependency_clues",
    )
    for submission_id in sorted(expected_ids & set(candidate_by_id) & set(manifest_by_id)):
        candidate = candidate_by_id[submission_id]
        manifest = manifest_by_id[submission_id]
        if candidate.claim.id != manifest.claim.id:
            _issue(issues, submission_id, "claim_id", "claim differs from label-free manifest")
        for field in metadata_fields:
            if getattr(candidate, field) != getattr(manifest, field):
                _issue(issues, submission_id, field, "metadata differs from label-free manifest")

    availability_rows = _read_jsonl(availability_path)
    availability = {str(row["submission_id"]): row for row in availability_rows}
    if set(availability) != expected_ids:
        _issue(issues, None, "availability", "availability rows do not exactly match Final cohort")
    unavailable_ids = {
        submission_id
        for submission_id, row in availability.items()
        if row.get("repository_status") == "unavailable_submission_time"
    }

    parsed_notes: dict[str, tuple[str, str, str, tuple[EvidencePointer, ...]]] = {}
    for record in candidate_records:
        try:
            parsed_notes[record.id] = parse_structured_note(record.label.notes or "")
        except ValueError as exc:
            _issue(issues, record.id, "annotation_notes", str(exc))

    pins = {
        (pin.submission_id, normalized_github_url(str(pin.repo_url))): pin
        for pin in load_repo_pins(repo_pins_path)
    }
    primary_root = Path(primary_cache_dir)
    fallback_root = Path(fallback_cache_dir) if fallback_cache_dir is not None else None
    repo_states: dict[tuple[str, int], dict[str, Any]] = {}
    for submission_id in sorted(expected_ids & set(manifest_by_id)):
        if submission_id in unavailable_ids:
            continue
        record = manifest_by_id[submission_id]
        specs = github_repo_specs(record.repo_url)
        for repo_index, spec in enumerate(specs):
            pin = pins.get((submission_id, normalized_github_url(spec.canonical_url)))
            if pin is None:
                _issue(issues, submission_id, "repo_pin", f"repo{repo_index} has no exact pin")
                continue
            root = _select_exact_cache(
                submission_id,
                repo_index,
                pin.commit_sha,
                primary_root,
                fallback_root,
            )
            if root is None:
                _issue(
                    issues,
                    submission_id,
                    "repo_cache",
                    f"repo{repo_index} has no cache at pinned commit {pin.commit_sha}",
                )
                continue
            try:
                entries = _tree_entries(root)
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                _issue(issues, submission_id, "git_tree", f"repo{repo_index}: {type(exc).__name__}")
                continue
            by_path = {entry[4]: entry for entry in entries}
            repo_states[(submission_id, repo_index)] = {
                "root": root,
                "commit": pin.commit_sha,
                "entries": entries,
                "by_path": by_path,
                "implementation_inventory": sum(
                    entry[1] == "blob"
                    and artifact_category(entry[4]) in _IMPLEMENTATION_CATEGORIES
                    for entry in entries
                ),
            }

    references_by_repo: dict[tuple[str, int], list[EvidencePointer]] = defaultdict(list)
    for submission_id, parsed in parsed_notes.items():
        for pointer in parsed[3]:
            references_by_repo[(submission_id, pointer.repo_index)].append(pointer)

    for key, pointers in references_by_repo.items():
        state = repo_states.get(key)
        if state is None:
            continue
        outer_oids: list[str] = []
        for pointer in pointers:
            outer_path = pointer.path.split("!", 1)[0]
            entry = state["by_path"].get(outer_path)
            if entry is not None and entry[1] == "blob":
                outer_oids.append(entry[2])
        try:
            state["contents"] = _batch_contents(
                state["root"], tuple(dict.fromkeys(outer_oids))
            )
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            state["contents"] = {}
            _issue(issues, key[0], "git_blob", f"repo{key[1]}: {type(exc).__name__}")

    ledger: list[dict[str, Any]] = []
    projects_with_implementation_evidence: set[str] = set()
    documentation_only_no_implementation: set[str] = set()
    pointer_category_counts: Counter[str] = Counter()
    direct_pointer_count = 0
    archive_pointer_count = 0
    for submission_id in sorted(expected_ids & set(candidate_by_id)):
        record = candidate_by_id[submission_id]
        parsed = parsed_notes.get(submission_id)
        evidence, observation, rationale, pointers = parsed or ("", "", "", ())
        row_references: list[dict[str, Any]] = []
        row_implementation_count = 0
        if submission_id in unavailable_ids:
            if evidence != UNAVAILABLE_EVIDENCE or pointers:
                _issue(
                    issues,
                    submission_id,
                    "evidence",
                    "frozen unavailable row must use only repository-unavailable evidence",
                )
            if record.label.verdict is not Verdict.INC:
                _issue(issues, submission_id, "human_verdict", "unavailable row must be INC")
        else:
            if not pointers:
                _issue(issues, submission_id, "evidence", "available row has no code pointer")
            for pointer in pointers:
                resolved = _resolve_pointer(
                    submission_id, pointer, repo_states, issues, warnings
                )
                row_references.append(resolved)
                category = str(resolved.get("category", "unresolved"))
                pointer_category_counts[category] += 1
                if resolved.get("archive_member"):
                    archive_pointer_count += 1
                else:
                    direct_pointer_count += 1
                if resolved.get("valid") and category in _IMPLEMENTATION_CATEGORIES:
                    row_implementation_count += 1
            if row_implementation_count:
                projects_with_implementation_evidence.add(submission_id)
            else:
                inventory_count = sum(
                    int(state["implementation_inventory"])
                    for key, state in repo_states.items()
                    if key[0] == submission_id
                )
                if record.label.verdict is Verdict.INC and inventory_count == 0:
                    documentation_only_no_implementation.add(submission_id)
                else:
                    _issue(
                        issues,
                        submission_id,
                        "code_coverage",
                        "no cited implementation artifact despite an available repository",
                    )

        ledger.append(
            {
                "submission_id": submission_id,
                "claim_id": record.claim.id,
                "cohort": expected_assignments.get(submission_id, {}).get("cohort"),
                "verdict": record.label.verdict.value,
                "cem_type": record.label.cem_type.value,
                "repository_status": availability.get(submission_id, {}).get(
                    "repository_status"
                ),
                "evidence": evidence,
                "observation": observation,
                "rationale": rationale,
                "references": row_references,
                "implementation_reference_count": row_implementation_count,
            }
        )

    adjudication = _validated_adjudication_receipt(
        labels_path=label_source,
        receipt_path=adjudication_receipt_path,
        issues=issues,
    )
    verdict_counts = Counter(record.label.verdict.value for record in candidate_records)
    cohort_counts = Counter(row["cohort"] for row in expected_assignments.values())
    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "passed": not issues,
        "labels_sha256": _sha256(label_source),
        "prediction_manifest_sha256": _sha256(Path(prediction_manifest_path)),
        "assignments_sha256": _sha256(Path(assignments_path)),
        "availability_sha256": _sha256(Path(availability_path)),
        "repo_pins_sha256": _sha256(Path(repo_pins_path)),
        "row_count": len(candidate_records),
        "annotator_ids": sorted(
            {record.label.annotator_id for record in candidate_records if record.label.annotator_id}
        ),
        "legacy_label_columns_empty": all(
            not row.get("是否存在cem", "").strip() and not row.get("证据", "").strip()
            for row in raw_rows
        ),
        "verdict_counts": dict(sorted(verdict_counts.items())),
        "cohort_counts": dict(sorted(cohort_counts.items())),
        "available_project_count": len(expected_ids - unavailable_ids),
        "frozen_unavailable_submission_ids": sorted(unavailable_ids),
        "projects_with_implementation_evidence": len(projects_with_implementation_evidence),
        "documentation_only_inc_without_implementation": sorted(
            documentation_only_no_implementation
        ),
        "evidence_pointer_count": direct_pointer_count + archive_pointer_count,
        "direct_pointer_count": direct_pointer_count,
        "archive_member_pointer_count": archive_pointer_count,
        "pointer_category_counts": dict(sorted(pointer_category_counts.items())),
        "issues": issues,
        "warnings": warnings,
        "scoring_reference_status": (
            "two_human_third_human_adjudicated_code_audited"
            if not issues and adjudication is not None
            else "single_human_code_audited"
            if not issues
            else "rejected"
        ),
        "formal_gold": not issues and adjudication is not None,
        "publication_eligible": not issues and adjudication is not None,
        "adjudication_receipt_sha256": (
            adjudication["receipt_sha256"] if adjudication is not None else None
        ),
        "source_annotator_ids": (
            adjudication["source_annotator_ids"] if adjudication is not None else []
        ),
        "adjudicator_id": (
            adjudication["adjudicator_id"] if adjudication is not None else None
        ),
        "limitations": (
            [
                (
                    "pointer validation proves source provenance and line coverage, "
                    "not semantic correctness"
                )
            ]
            if adjudication is not None
            else [
                "one human annotator; no independent second-human agreement or adjudication",
                (
                    "pointer validation proves source provenance and line coverage, "
                    "not semantic correctness"
                ),
            ]
        ),
        "evidence_ledger_sha256": hashlib.sha256(
            _ledger_text(ledger).encode("utf-8")
        ).hexdigest(),
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    return receipt, ledger


def write_audit_artifacts(
    *,
    receipt: dict[str, Any],
    ledger: list[dict[str, Any]],
    receipt_path: str | Path,
    ledger_path: str | Path,
    labels_path: str | Path,
    sealed_labels_path: str | Path | None = None,
) -> None:
    """Write a deterministic receipt/ledger and copy labels only after a passing audit."""

    receipt_target = Path(receipt_path)
    ledger_target = Path(ledger_path)
    receipt_target.parent.mkdir(parents=True, exist_ok=True)
    ledger_target.parent.mkdir(parents=True, exist_ok=True)
    receipt_target.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    ledger_target.write_text(
        _ledger_text(ledger),
        encoding="utf-8",
        newline="\n",
    )
    if receipt["passed"] and sealed_labels_path is not None:
        sealed_target = Path(sealed_labels_path)
        sealed_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(labels_path, sealed_target)
        if _sha256(sealed_target) != receipt["labels_sha256"]:
            raise ValueError("sealed label copy changed bytes")


def artifact_category(path: str) -> str:
    """Classify a direct or archive-member evidence path."""

    logical = path.rsplit("!", 1)[-1]
    posix = PurePosixPath(logical)
    name = posix.name.casefold()
    suffix = posix.suffix.casefold()
    if name in _BUILD_NAMES:
        return "build_source"
    if suffix in _SOURCE_SUFFIXES:
        return "source_code"
    if suffix in _WORKFLOW_SUFFIXES:
        return "executable_workflow"
    if suffix in _PACKAGE_SUFFIXES:
        return "native_package"
    if suffix in _ARCHIVE_SUFFIXES:
        return "archive"
    if suffix in {".md", ".rst", ".txt"}:
        return "documentation"
    if suffix in {".json", ".toml", ".xml", ".yaml", ".yml"}:
        return "configuration"
    return "other"


def _resolve_pointer(
    submission_id: str,
    pointer: EvidencePointer,
    repo_states: dict[tuple[str, int], dict[str, Any]],
    issues: list[dict[str, str | None]],
    warnings: list[dict[str, str | None]] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "pointer": (
            f"repo{pointer.repo_index}:{pointer.path}:{pointer.start}"
            + (f"-{pointer.end}" if pointer.end != pointer.start else "")
        ),
        "category": artifact_category(pointer.path),
        "valid": False,
    }
    state = repo_states.get((submission_id, pointer.repo_index))
    if state is None:
        _issue(issues, submission_id, "evidence", f"repo{pointer.repo_index} is unavailable")
        return result
    outer_path, separator, member = pointer.path.partition("!")
    entry = state["by_path"].get(outer_path)
    if entry is None:
        _issue(issues, submission_id, "evidence", f"missing pinned path: {outer_path}")
        return result
    mode, kind, oid, _size, _raw_path = entry
    if kind != "blob" or mode == "120000":
        _issue(issues, submission_id, "evidence", f"path is not a regular blob: {outer_path}")
        return result
    content = state.get("contents", {}).get(oid)
    if content is None:
        _issue(issues, submission_id, "evidence", f"blob content missing: {outer_path}")
        return result
    if separator:
        try:
            with zipfile.ZipFile(BytesIO(content)) as archive:
                if member not in archive.namelist():
                    raise KeyError(member)
                content = archive.read(member)
        except (KeyError, OSError, zipfile.BadZipFile, zipfile.LargeZipFile) as exc:
            _issue(
                issues,
                submission_id,
                "evidence",
                f"archive member unavailable: {pointer.path} ({type(exc).__name__})",
            )
            return result
        result["archive_member"] = member
    result.update(
        {
            "commit_sha": state["commit"],
            "outer_blob_oid": oid,
            "content_sha256": hashlib.sha256(content).hexdigest(),
        }
    )
    category = str(result["category"])
    binary = b"\0" in content
    if binary:
        if category != "native_package" or pointer.start != 1 or pointer.end != 1:
            _issue(
                issues,
                submission_id,
                "evidence",
                f"binary evidence cannot support a line range: {pointer.path}",
            )
            return result
        result.update({"binary_artifact": True, "byte_size": len(content), "valid": True})
        return result
    text = content.decode("utf-8", errors="replace")
    lines = text.splitlines()
    if pointer.start > len(lines):
        _issue(
            issues,
            submission_id,
            "evidence",
            f"line range {pointer.start}-{pointer.end} exceeds {pointer.path} ({len(lines)} lines)",
        )
        return result
    normalized_end = min(pointer.end, len(lines))
    if pointer.end > len(lines) and warnings is not None:
        _issue(
            warnings,
            submission_id,
            "evidence_line_end",
            f"clipped {pointer.path}:{pointer.end} to pinned EOF {len(lines)}",
        )
    excerpt = "\n".join(lines[pointer.start - 1 : normalized_end])
    result.update(
        {
            "line_count": len(lines),
            "normalized_end_line": normalized_end,
            "excerpt": excerpt[:1000],
            "valid": True,
        }
    )
    return result


def _select_exact_cache(
    submission_id: str,
    repo_index: int,
    expected_commit: str,
    primary_root: Path,
    fallback_root: Path | None,
) -> Path | None:
    candidates = []
    if fallback_root is not None:
        candidates.append(fallback_root / submission_id / str(repo_index))
    candidates.append(primary_root / submission_id / str(repo_index))
    for candidate in candidates:
        if not candidate.is_dir():
            continue
        completed = subprocess.run(
            ("git", "-c", f"safe.directory={candidate.resolve()}", "-C", str(candidate),
             "rev-parse", "HEAD"),
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        if completed.returncode == 0 and completed.stdout.strip() == expected_commit:
            return candidate
    return None


def _read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line]


def _ledger_text(ledger: list[dict[str, Any]]) -> str:
    return "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
        for row in ledger
    )


def _submission_id(raw_id: str) -> str | None:
    return f"real-labeled-{int(raw_id):03d}" if raw_id.isdigit() else None


def _issue(
    issues: list[dict[str, str | None]],
    submission_id: str | None,
    field: str,
    message: str,
) -> None:
    issues.append({"submission_id": submission_id, "field": field, "message": message})


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _validated_adjudication_receipt(
    *,
    labels_path: Path,
    receipt_path: str | Path | None,
    issues: list[dict[str, str | None]],
) -> dict[str, Any] | None:
    if receipt_path is None:
        return None
    try:
        receipt = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _issue(issues, None, "adjudication_receipt", f"cannot load receipt: {exc}")
        return None
    expected_digest = _canonical_sha256(receipt)
    if receipt.get("schema_version") != "final-151-human-adjudication-v1":
        _issue(issues, None, "adjudication_receipt", "unsupported schema")
    if receipt.get("receipt_sha256") != expected_digest:
        _issue(issues, None, "adjudication_receipt", "receipt digest is invalid")
    if not receipt.get("passed") or not receipt.get("human_provenance_confirmed"):
        _issue(issues, None, "adjudication_receipt", "human adjudication is not confirmed")
    if receipt.get("adjudicated_labels_sha256") != _sha256(labels_path):
        _issue(issues, None, "adjudication_receipt", "labels hash does not match")
    if any(issue["field"] == "adjudication_receipt" for issue in issues):
        return None
    return receipt


def _canonical_sha256(payload: dict[str, Any]) -> str:
    body = {key: value for key, value in payload.items() if key != "receipt_sha256"}
    encoded = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit a code-referenced Final-151 ground truth")
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--prediction-manifest", type=Path, required=True)
    parser.add_argument("--assignments", type=Path, required=True)
    parser.add_argument("--availability", type=Path, required=True)
    parser.add_argument("--repo-pins", type=Path, required=True)
    parser.add_argument("--primary-cache", type=Path, required=True)
    parser.add_argument("--fallback-cache", type=Path)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--sealed-labels", type=Path)
    parser.add_argument("--adjudication-receipt", type=Path)
    args = parser.parse_args(argv)
    receipt, ledger = audit_ground_truth(
        labels_path=args.labels,
        prediction_manifest_path=args.prediction_manifest,
        assignments_path=args.assignments,
        availability_path=args.availability,
        repo_pins_path=args.repo_pins,
        primary_cache_dir=args.primary_cache,
        fallback_cache_dir=args.fallback_cache,
        adjudication_receipt_path=args.adjudication_receipt,
    )
    write_audit_artifacts(
        receipt=receipt,
        ledger=ledger,
        receipt_path=args.receipt,
        ledger_path=args.ledger,
        labels_path=args.labels,
        sealed_labels_path=args.sealed_labels,
    )
    print(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
