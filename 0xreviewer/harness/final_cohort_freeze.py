"""Freeze label-blind final cohorts and GitHub repository relationship evidence.

This module deliberately does not create gold labels or submission-time repository pins.  It
commits the immutable project universe, checks GitHub fork networks, excludes every development
reuse group, draws a simple-random prevalence cohort, and assigns every other eligible project to
a disjoint accuracy cohort.  Formal scoring remains blocked until verified deadline pins, sealed
predictions, two blind human annotations, and independent adjudication exist.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ..bench.annotation import load_completed_annotations, render_blind_template
from ..bench.real_labeled import RealLabeledRecord, load_real_labeled_markdown
from ..bench.repos import github_repo_specs


SCHEMA_VERSION = "final-cohort-freeze-v1"
RELATIONSHIP_SCHEMA_VERSION = "github-repository-relationships-v1"


def audit_github_relationships(
    *,
    dataset_path: str | Path,
    out_path: str | Path,
    token: str | None,
    workers: int = 8,
) -> dict[str, Any]:
    """Resolve every unique GitHub repository to its root fork network."""

    dataset = Path(dataset_path)
    records = load_real_labeled_markdown(dataset)
    specs = {
        spec.canonical_url: spec
        for record in records
        for spec in github_repo_specs(record.repo_url)
    }

    def resolve(url: str) -> dict[str, Any]:
        spec = specs[url]
        return _github_repository_metadata(spec.owner, spec.repo, token=token)

    relationships: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {executor.submit(resolve, url): url for url in sorted(specs)}
        for future in as_completed(futures):
            url = futures[future]
            try:
                item = future.result()
            except Exception as exc:  # pragma: no cover - defensive network boundary
                item = {
                    "canonical_url": url,
                    "status": "error",
                    "error": f"unexpected resolver error: {type(exc).__name__}",
                }
            relationships.append(item)

    relationships.sort(key=lambda item: item["canonical_url"])
    resolved = sum(item["status"] == "resolved" for item in relationships)
    payload = {
        "schema_version": RELATIONSHIP_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": dataset.as_posix(),
        "dataset_sha256": _sha256_file(dataset),
        "repository_count": len(relationships),
        "resolved_count": resolved,
        "unresolved_count": len(relationships) - resolved,
        "complete": resolved == len(relationships),
        "relationships": relationships,
    }
    _write_json_immutable(Path(out_path), payload)
    return payload


def freeze_final_cohorts(
    *,
    dataset_path: str | Path,
    relationships_path: str | Path,
    development_annotation_paths: Sequence[str | Path],
    method_config_path: str | Path,
    out_dir: str | Path,
    prevalence_size: int,
    seed: int,
) -> dict[str, Any]:
    """Freeze disjoint prevalence/accuracy cohorts without consulting legacy verdicts."""

    if prevalence_size < 1:
        raise ValueError("prevalence_size must be positive")
    dataset = Path(dataset_path)
    relationship_source = Path(relationships_path)
    method_config_source = Path(method_config_path)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    records = load_real_labeled_markdown(dataset)
    relationships_payload = json.loads(relationship_source.read_text(encoding="utf-8"))
    if relationships_payload.get("schema_version") != RELATIONSHIP_SCHEMA_VERSION:
        raise ValueError("unsupported repository relationship schema")
    if relationships_payload.get("dataset_sha256") != _sha256_file(dataset):
        raise ValueError("repository relationship audit belongs to a different dataset")

    development_ids = _development_submission_ids(development_annotation_paths)
    assignment_rows, project_rows, freeze_summary = _assign_cohorts(
        records,
        relationships_payload["relationships"],
        development_ids=development_ids,
        prevalence_size=prevalence_size,
        seed=seed,
    )

    projects_path = root / "project_manifest.jsonl"
    assignments_path = root / "cohort_assignments.jsonl"
    pin_requests_path = root / "repo_pin_requests.jsonl"
    _write_jsonl_immutable(projects_path, project_rows)
    _write_jsonl_immutable(assignments_path, assignment_rows)
    _write_jsonl_immutable(pin_requests_path, _pin_requests(records))

    source_text = dataset.read_text(encoding="utf-8")
    cohort_ids = {
        cohort: {
            _source_row_id(row["submission_id"])
            for row in assignment_rows
            if row["cohort"] == cohort
        }
        for cohort in ("prevalence", "accuracy")
    }
    template_paths: list[Path] = []
    for cohort in ("prevalence", "accuracy"):
        for annotator in ("human-rater-a", "human-rater-b"):
            target = root / f"{cohort}-{annotator}.blank.md"
            _write_text_immutable(
                target,
                render_blind_template(
                    source_text,
                    annotator_id=annotator,
                    included_row_ids=cohort_ids[cohort],
                ),
            )
            template_paths.append(target)

    relationship_copy = root / "repository_relationships.json"
    if relationship_copy.resolve() != relationship_source.resolve():
        _write_text_immutable(
            relationship_copy,
            relationship_source.read_text(encoding="utf-8"),
        )
    else:
        relationship_copy = relationship_source

    artifact_paths = (
        dataset,
        relationship_copy,
        method_config_source,
        projects_path,
        assignments_path,
        pin_requests_path,
        *template_paths,
    )
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "selection_method": "sha256_ordered_simple_random_reuse_group_sample_v1",
        "prevalence_design": "simple_random_sample_of_eligible_project_reuse_groups",
        "accuracy_design": "all_remaining_eligible_project_reuse_groups",
        "legacy_verdict_fields_used_for_selection": False,
        "development_submission_ids": sorted(development_ids),
        **freeze_summary,
        "artifacts": {
            path.name: {
                "path": path.as_posix(),
                "sha256": _sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
            for path in artifact_paths
        },
        "verified_submission_time_repo_pin_count": 0,
        "predictions_sealed": False,
        "formal_labels_complete": False,
        "publication_ready": False,
        "formal_blockers": [
            "repo_pin_requests are not verified latest-at-submission-deadline pins",
            "predictions have not been sealed on the frozen cohorts",
            "two blind human annotations and independent adjudication are incomplete",
        ],
    }
    manifest["manifest_sha256"] = _canonical_sha256(manifest)
    _write_json_immutable(root / "freeze_manifest.json", manifest)
    return manifest


def seal_final_predictions(
    *,
    freeze_manifest_path: str | Path,
    prediction_specs: Sequence[tuple[str, str, str | Path]],
    out_path: str | Path,
    workspace_root: str | Path = ".",
    repository_availability_manifest_path: str | Path | None = None,
) -> dict[str, Any]:
    """Seal complete label-free predictions for every registered method and cohort."""

    root = Path(workspace_root).resolve()
    freeze_path = _resolve_artifact_path(Path(freeze_manifest_path), root)
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    _verify_final_freeze(freeze, root)
    artifacts = freeze["artifacts"]
    assignments_path = _resolve_artifact_path(
        Path(artifacts["cohort_assignments.jsonl"]["path"]), root
    )
    method_config_path = _resolve_artifact_path(
        Path(artifacts["method_config.json"]["path"]), root
    )
    assignments = _read_jsonl(assignments_path)
    cohort_ids = {
        cohort: {
            row["submission_id"] for row in assignments if row["cohort"] == cohort
        }
        for cohort in ("prevalence", "accuracy")
    }
    method_config = json.loads(method_config_path.read_text(encoding="utf-8"))
    method_ids = {item["method_id"] for item in method_config.get("methods", [])}
    availability_manifest: dict[str, Any] | None = None
    availability_by_id: dict[str, dict[str, Any]] = {}
    if repository_availability_manifest_path is not None:
        from .submission_time_pins import (
            load_cohort_repository_availability,
        )

        availability_manifest, availability_rows = load_cohort_repository_availability(
            manifest_path=repository_availability_manifest_path,
            workspace_root=root,
        )
        if (
            availability_manifest["inputs"]["cohort_assignments_sha256"]
            != artifacts["cohort_assignments.jsonl"]["sha256"]
        ):
            raise ValueError("repository availability belongs to different cohort assignments")
        if (
            availability_manifest["inputs"]["method_config_sha256"]
            != artifacts["method_config.json"]["sha256"]
        ):
            raise ValueError("repository availability belongs to a different method config")
        availability_by_id = {row["submission_id"]: row for row in availability_rows}
        expected_ids = set().union(*cohort_ids.values())
        if set(availability_by_id) != expected_ids:
            raise ValueError("repository availability does not exactly cover final cohorts")
    elif method_config.get("formal_inference_requires_verified_repo_pins") is True:
        raise ValueError(
            "formal method config requires a frozen repository availability manifest"
        )
    expected = {(method_id, cohort) for method_id in method_ids for cohort in cohort_ids}
    provided = {(method_id, cohort) for method_id, cohort, _path in prediction_specs}
    if expected != provided or len(provided) != len(prediction_specs):
        raise ValueError(
            "prediction specs must cover every method/cohort pair exactly once; "
            f"missing={sorted(expected - provided)}, extra={sorted(provided - expected)}"
        )

    sealed: list[dict[str, Any]] = []
    forbidden = {"gold", "gold_verdict", "label", "human_verdict", "expected"}
    for method_id, cohort, raw_path in sorted(
        prediction_specs, key=lambda item: (item[0], item[1])
    ):
        path = _resolve_artifact_path(Path(raw_path), root)
        rows = _read_jsonl(path)
        if any(forbidden & set(row) for row in rows):
            raise ValueError(f"prediction artifact contains forbidden gold fields: {path}")
        ids = [str(row.get("submission_id", "")) for row in rows]
        if len(ids) != len(set(ids)) or set(ids) != cohort_ids[cohort]:
            raise ValueError(
                f"prediction IDs do not exactly cover {cohort} for {method_id}"
            )
        _enforce_repository_availability(
            rows,
            method_id=method_id,
            availability_by_id=availability_by_id,
        )
        sealed.append(
            {
                "method_id": method_id,
                "cohort": cohort,
                "path": path.relative_to(root).as_posix(),
                "sha256": _sha256_file(path),
                "size_bytes": path.stat().st_size,
                "row_count": len(rows),
            }
        )

    payload = {
        "schema_version": "final-prediction-seal-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "freeze_manifest_sha256": freeze["manifest_sha256"],
        "formal_label_accessed": False,
        "repository_availability_manifest_sha256": (
            availability_manifest["manifest_sha256"]
            if availability_manifest is not None
            else None
        ),
        "repository_unavailable_project_count": sum(
            row["repository_status"] == "unavailable_submission_time"
            for row in availability_by_id.values()
        ),
        "missing_repository_projects_removed": False,
        "missing_repository_metric_denominator_included": bool(availability_by_id),
        "predictions": sealed,
    }
    payload["seal_sha256"] = _canonical_sha256(payload)
    _write_json_immutable(Path(out_path), payload)
    return payload


def _enforce_repository_availability(
    rows: Sequence[dict[str, Any]],
    *,
    method_id: str,
    availability_by_id: dict[str, dict[str, Any]],
) -> None:
    allowed = {"sup", "cem", "part", "inc"}
    for row in rows:
        submission_id = str(row.get("submission_id", ""))
        verdict = str(row.get("verdict", "")).strip().lower()
        if verdict not in allowed:
            raise ValueError(
                f"prediction has invalid or missing verdict for {method_id}/{submission_id}"
            )
        availability = availability_by_id.get(submission_id)
        if availability is None:
            continue
        if method_id in set(availability.get("forced_inc_method_ids", [])) and verdict != "inc":
            raise ValueError(
                "repository-dependent prediction must be INC when no verified "
                f"submission-time repository exists: {method_id}/{submission_id}"
            )


def verify_final_freeze(
    *, freeze_manifest_path: str | Path, workspace_root: str | Path = "."
) -> dict[str, Any]:
    root = Path(workspace_root).resolve()
    path = _resolve_artifact_path(Path(freeze_manifest_path), root)
    freeze = json.loads(path.read_text(encoding="utf-8"))
    _verify_final_freeze(freeze, root)
    return {
        "status": "valid",
        "schema_version": freeze["schema_version"],
        "manifest_sha256": freeze["manifest_sha256"],
        "prevalence_project_count": freeze["prevalence_project_count"],
        "accuracy_project_count": freeze["accuracy_project_count"],
        "publication_ready": freeze["publication_ready"],
    }


def _verify_final_freeze(freeze: dict[str, Any], workspace_root: Path) -> None:
    if freeze.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported final cohort freeze schema")
    expected_manifest = dict(freeze)
    actual = expected_manifest.pop("manifest_sha256", None)
    if actual != _canonical_sha256(expected_manifest):
        raise ValueError("final cohort freeze manifest digest is invalid")
    for name, artifact in freeze.get("artifacts", {}).items():
        path = _resolve_artifact_path(Path(artifact["path"]), workspace_root)
        if _sha256_file(path) != artifact["sha256"]:
            raise ValueError(f"frozen artifact hash mismatch: {name}")
        if path.stat().st_size != artifact["size_bytes"]:
            raise ValueError(f"frozen artifact size mismatch: {name}")


def _resolve_artifact_path(path: Path, workspace_root: Path) -> Path:
    resolved = path.resolve() if path.is_absolute() else (workspace_root / path).resolve()
    if not resolved.is_relative_to(workspace_root) or not resolved.is_file():
        raise ValueError(f"artifact is missing or escapes workspace root: {path}")
    return resolved


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"JSONL row {number} is not an object: {path}")
        rows.append(value)
    return rows


def _assign_cohorts(
    records: Sequence[RealLabeledRecord],
    relationships: Sequence[dict[str, Any]],
    *,
    development_ids: set[str],
    prevalence_size: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    relation_by_url = {item["canonical_url"]: item for item in relationships}
    parents = {record.id: record.id for record in records}

    def find(value: str) -> str:
        while parents[value] != value:
            parents[value] = parents[parents[value]]
            value = parents[value]
        return value

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parents[max(left_root, right_root)] = min(left_root, right_root)

    identity_projects: dict[str, list[str]] = defaultdict(list)
    metadata: dict[str, dict[str, Any]] = {}
    for record in records:
        specs = github_repo_specs(record.repo_url)
        unresolved: list[str] = []
        roots: list[str] = []
        urls: list[str] = []
        for spec in specs:
            urls.append(spec.canonical_url)
            relation = relation_by_url.get(spec.canonical_url)
            if relation is None or relation.get("status") != "resolved":
                unresolved.append(spec.canonical_url)
                continue
            network_root = str(relation["network_root_url"])
            roots.append(network_root)
            identity_projects[f"url:{spec.canonical_url}"].append(record.id)
            identity_projects[f"network:{network_root}"].append(record.id)
        if not specs:
            unresolved.append("no_canonical_github_repository")
        metadata[record.id] = {
            "repo_urls": sorted(set(urls)),
            "network_roots": sorted(set(roots)),
            "unresolved_repositories": sorted(set(unresolved)),
        }

    for project_ids in identity_projects.values():
        for project_id in project_ids[1:]:
            union(project_ids[0], project_id)

    members_by_root: dict[str, list[str]] = defaultdict(list)
    for record in records:
        members_by_root[find(record.id)].append(record.id)

    group_by_submission: dict[str, str] = {}
    group_members: dict[str, list[str]] = {}
    for members in members_by_root.values():
        ordered = sorted(members)
        group_id = "reuse:" + hashlib.sha256("\n".join(ordered).encode()).hexdigest()[:16]
        group_members[group_id] = ordered
        for submission_id in ordered:
            group_by_submission[submission_id] = group_id

    group_status: dict[str, tuple[bool, str | None]] = {}
    for group_id, members in group_members.items():
        if any(member in development_ids for member in members):
            group_status[group_id] = (False, "development_touched_reuse_group")
        elif any(metadata[member]["unresolved_repositories"] for member in members):
            group_status[group_id] = (False, "repository_relationship_unresolved")
        else:
            group_status[group_id] = (True, None)

    eligible_groups = [
        group_id for group_id, (eligible, _reason) in group_status.items() if eligible
    ]
    eligible_groups.sort(key=lambda value: _selection_key(seed, value))
    prevalence_groups: set[str] = set()
    realized = 0
    for group_id in eligible_groups:
        size = len(group_members[group_id])
        if realized + size <= prevalence_size:
            prevalence_groups.add(group_id)
            realized += size
        if realized == prevalence_size:
            break
    if realized != prevalence_size:
        raise ValueError(
            "could not realize the exact prevalence size without splitting a reuse group; "
            f"requested={prevalence_size}, realized={realized}"
        )

    accuracy_groups = set(eligible_groups) - prevalence_groups
    assignment_rows: list[dict[str, Any]] = []
    project_rows: list[dict[str, Any]] = []
    by_id = {record.id: record for record in records}
    for submission_id in sorted(by_id):
        record = by_id[submission_id]
        group_id = group_by_submission[submission_id]
        eligible, exclusion_reason = group_status[group_id]
        cohort = (
            "prevalence"
            if group_id in prevalence_groups
            else "accuracy"
            if group_id in accuracy_groups
            else "excluded"
        )
        assignment_rows.append(
            {
                "schema_version": SCHEMA_VERSION,
                "submission_id": submission_id,
                "claim_id": record.claim.id,
                "reuse_group_id": group_id,
                "reuse_group_submission_ids": group_members[group_id],
                "cohort": cohort,
                "eligible": eligible,
                "exclusion_reason": exclusion_reason,
                "selection_key": _selection_key(seed, group_id),
            }
        )
        project_rows.append(
            {
                "schema_version": "frozen-project-manifest-v1",
                "submission_id": submission_id,
                "claim_id": record.claim.id,
                "source": record.source,
                "project": record.project,
                "event": record.event,
                "project_url": record.project_url,
                "repo_urls": metadata[submission_id]["repo_urls"],
                "network_roots": metadata[submission_id]["network_roots"],
                "reuse_group_id": group_id,
            }
        )

    return assignment_rows, project_rows, {
        "project_count": len(records),
        "reuse_group_count": len(group_members),
        "eligible_project_count": sum(row["eligible"] for row in assignment_rows),
        "excluded_project_count": sum(not row["eligible"] for row in assignment_rows),
        "prevalence_project_count": sum(
            row["cohort"] == "prevalence" for row in assignment_rows
        ),
        "accuracy_project_count": sum(row["cohort"] == "accuracy" for row in assignment_rows),
        "cohorts_disjoint": not (prevalence_groups & accuracy_groups),
        "development_reuse_groups_excluded": True,
    }


def _development_submission_ids(paths: Sequence[str | Path]) -> set[str]:
    ids: set[str] = set()
    for path in paths:
        ids.update(label.submission_id for label in load_completed_annotations(path))
    return ids


def _pin_requests(records: Sequence[RealLabeledRecord]) -> Iterable[dict[str, Any]]:
    for record in records:
        for spec in github_repo_specs(record.repo_url):
            yield {
                "schema_version": "repo-pin-request-v1",
                "submission_id": record.id,
                "repo_url": spec.canonical_url,
                "event": record.event,
                "status": "requires_verified_submission_deadline",
                "required_selection_rule": "latest commit at or before verified deadline",
                "commit_sha": None,
                "submission_deadline": None,
                "deadline_source": None,
                "commit_history_source": None,
                "verified_submission_time": False,
            }


def _github_repository_metadata(owner: str, repo: str, *, token: str | None) -> dict[str, Any]:
    canonical_url = f"https://github.com/{owner}/{repo}"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "0xReviewer-final-cohort-freezer",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(
        f"https://api.github.com/repos/{owner}/{repo}",
        headers=headers,
    )
    try:
        with urlopen(request, timeout=30) as response:
            payload = json.load(response)
    except HTTPError as exc:
        return {
            "canonical_url": canonical_url,
            "status": f"http_{exc.code}",
            "error": str(exc.reason),
        }
    except (URLError, TimeoutError, OSError) as exc:
        return {
            "canonical_url": canonical_url,
            "status": "network_error",
            "error": type(exc).__name__,
        }
    html_url = str(payload.get("html_url") or canonical_url)
    source = payload.get("source") or {}
    parent = payload.get("parent") or {}
    network_root = str(source.get("html_url") or html_url)
    return {
        "canonical_url": canonical_url,
        "status": "resolved",
        "github_full_name": payload.get("full_name"),
        "github_node_id": payload.get("node_id"),
        "html_url": html_url,
        "fork": bool(payload.get("fork")),
        "parent_url": parent.get("html_url"),
        "source_url": source.get("html_url"),
        "network_root_url": network_root,
        "default_branch": payload.get("default_branch"),
        "archived": bool(payload.get("archived")),
        "disabled": bool(payload.get("disabled")),
        "visibility": payload.get("visibility"),
    }


def _selection_key(seed: int, group_id: str) -> str:
    return hashlib.sha256(f"{seed}:{group_id}".encode()).hexdigest()


def _source_row_id(submission_id: str) -> str:
    return str(int(submission_id.rsplit("-", 1)[-1]))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _write_text_immutable(path: Path, text: str) -> None:
    if path.exists():
        raise ValueError(f"refusing to overwrite immutable artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def _write_json_immutable(path: Path, payload: object) -> None:
    _write_text_immutable(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def _write_jsonl_immutable(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    _write_text_immutable(
        path,
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
        ),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("github-audit")
    audit.add_argument("--dataset", required=True)
    audit.add_argument("--out", required=True)
    audit.add_argument("--token-env", default="GITHUB_TOKEN")
    audit.add_argument("--workers", type=int, default=8)

    freeze = subparsers.add_parser("freeze")
    freeze.add_argument("--dataset", required=True)
    freeze.add_argument("--relationships", required=True)
    freeze.add_argument("--development-annotations", action="append", default=[])
    freeze.add_argument("--method-config", required=True)
    freeze.add_argument("--prevalence-size", type=int, default=50)
    freeze.add_argument("--seed", type=int, default=20260722)
    freeze.add_argument("--out-dir", required=True)

    seal = subparsers.add_parser("seal-predictions")
    seal.add_argument("--freeze", required=True)
    seal.add_argument(
        "--prediction",
        action="append",
        required=True,
        help="METHOD=COHORT=PATH; provide every registered method for both cohorts",
    )
    seal.add_argument("--workspace-root", default=".")
    seal.add_argument("--repository-availability")
    seal.add_argument("--out", required=True)

    verify = subparsers.add_parser("verify")
    verify.add_argument("--freeze", required=True)
    verify.add_argument("--workspace-root", default=".")

    args = parser.parse_args(argv)
    try:
        if args.command == "github-audit":
            result = audit_github_relationships(
                dataset_path=args.dataset,
                out_path=args.out,
                token=os.getenv(args.token_env),
                workers=args.workers,
            )
        elif args.command == "freeze":
            result = freeze_final_cohorts(
                dataset_path=args.dataset,
                relationships_path=args.relationships,
                development_annotation_paths=args.development_annotations,
                method_config_path=args.method_config,
                out_dir=args.out_dir,
                prevalence_size=args.prevalence_size,
                seed=args.seed,
            )
        elif args.command == "seal-predictions":
            specs: list[tuple[str, str, str]] = []
            for raw in args.prediction:
                parts = raw.split("=", 2)
                if len(parts) != 3 or parts[1] not in {"prevalence", "accuracy"}:
                    raise ValueError(
                        "--prediction must use METHOD=prevalence|accuracy=PATH"
                    )
                specs.append((parts[0], parts[1], parts[2]))
            result = seal_final_predictions(
                freeze_manifest_path=args.freeze,
                prediction_specs=specs,
                out_path=args.out,
                workspace_root=args.workspace_root,
                repository_availability_manifest_path=args.repository_availability,
            )
        else:
            result = verify_final_freeze(
                freeze_manifest_path=args.freeze,
                workspace_root=args.workspace_root,
            )
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, sort_keys=True))
        return 1
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
