"""Resolve verified event deadlines and latest-at-deadline GitHub commits.

Only two official, machine-readable deadline fields are accepted: Devpost ``endDate`` on the
challenge page linked by the project, and ETHGlobal ``submissionDeadline`` on the event page
linked by the showcase entry.  A missing or ambiguous deadline fails closed.  Current repository
HEAD is never used as a substitute for a submission-time snapshot.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from html import unescape
from html.parser import HTMLParser
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin, urlparse
from urllib.request import Request, urlopen

from ..bench.repo_pins import RepoPinRecord, load_repo_pins, normalized_github_url
from ..bench.repos import RepoSpec, github_repo_specs


EVENT_DEADLINE_SCHEMA_VERSION = "event-deadline-v1"
PIN_BUNDLE_SCHEMA_VERSION = "submission-time-pin-bundle-v1"
COHORT_AVAILABILITY_SCHEMA_VERSION = "cohort-repository-availability-v1"
COHORT_AVAILABILITY_MANIFEST_VERSION = "cohort-repository-availability-manifest-v1"
SELECTION_RULE = "latest commit at or before verified submission deadline"

FetchText = Callable[[str], str]
CommitLookup = Callable[[RepoSpec, datetime, str | None], dict[str, Any]]


class _AnchorParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._href: str | None = None
        self._text: list[str] = []
        self.anchors: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a" or self._href is not None:
            return
        values = dict(attrs)
        if values.get("href"):
            self._href = values["href"]
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "a" and self._href is not None:
            self.anchors.append((self._href, " ".join(self._text)))
            self._href = None
            self._text = []


def resolve_submission_time_pins(
    *,
    project_manifest_path: str | Path,
    out_dir: str | Path,
    github_token: str | None,
    workers: int = 8,
    fetch_text: FetchText | None = None,
    commit_lookup: CommitLookup | None = None,
) -> dict[str, Any]:
    """Resolve official deadlines and GitHub commits, writing an immutable audit bundle."""

    projects_path = Path(project_manifest_path)
    projects = _read_jsonl(projects_path)
    if not projects:
        raise ValueError("project manifest is empty")
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    fetch = fetch_text or _fetch_text
    lookup = commit_lookup or _latest_commit_at_or_before

    by_event: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in projects:
        by_event[str(row["event"])].append(row)

    deadlines: list[dict[str, Any]] = []
    deadline_failures: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(_resolve_event_deadline, event, rows, fetch): event
            for event, rows in sorted(by_event.items())
        }
        for future in as_completed(futures):
            event = futures[future]
            try:
                deadlines.append(future.result())
            except Exception as exc:
                deadline_failures.append(
                    {
                        "schema_version": "event-deadline-failure-v1",
                        "event": event,
                        "status": "unresolved",
                        "reason": _safe_error(exc),
                    }
                )
    deadlines.sort(key=lambda row: row["event"])
    deadline_failures.sort(key=lambda row: row["event"])
    deadline_by_event = {row["event"]: row for row in deadlines}

    requests: list[tuple[dict[str, Any], RepoSpec]] = []
    pin_failures: list[dict[str, Any]] = []
    for project in projects:
        repo_specs = {
            (spec.canonical_url, spec.ref): spec
            for raw_url in project.get("repo_urls", [])
            for spec in github_repo_specs(raw_url)
        }
        if not repo_specs:
            pin_failures.append(
                _pin_failure(project, None, "no canonical GitHub repository URL")
            )
        for spec in repo_specs.values():
            requests.append((project, spec))

    pins: list[RepoPinRecord] = []

    def resolve_pin(project: dict[str, Any], spec: RepoSpec) -> RepoPinRecord:
        deadline_row = deadline_by_event.get(str(project["event"]))
        if deadline_row is None:
            raise ValueError("official event submission deadline is unresolved")
        deadline = _parse_datetime(deadline_row["submission_deadline"])
        commit = lookup(spec, deadline, github_token)
        return RepoPinRecord(
            submission_id=str(project["submission_id"]),
            repo_url=spec.canonical_url,
            commit_sha=commit["commit_sha"],
            commit_timestamp=_parse_datetime(commit["commit_timestamp"]),
            submission_deadline=deadline,
            deadline_source=deadline_row["deadline_source"],
            commit_history_source=commit["commit_history_source"],
            selection_rule=SELECTION_RULE,
            verified_submission_time=True,
        )

    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        futures = {
            executor.submit(resolve_pin, project, spec): (project, spec)
            for project, spec in requests
        }
        for future in as_completed(futures):
            project, spec = futures[future]
            try:
                pins.append(future.result())
            except Exception as exc:
                failure = _pin_failure(project, spec, _safe_error(exc))
                deadline_row = deadline_by_event.get(str(project["event"]))
                if deadline_row is not None:
                    deadline = _parse_datetime(deadline_row["submission_deadline"])
                    failure.update(
                        {
                            "submission_deadline": deadline_row["submission_deadline"],
                            "deadline_source": deadline_row["deadline_source"],
                            "commit_history_source": _commit_history_query_url(
                                spec, deadline
                            ),
                        }
                    )
                pin_failures.append(failure)

    pins.sort(key=lambda row: (row.submission_id, str(row.repo_url)))
    pin_failures.sort(key=lambda row: (row["submission_id"], row.get("repo_url") or ""))
    _reject_duplicate_pins(pins)

    paths = {
        "event_deadlines": root / "event_deadlines.jsonl",
        "event_deadline_failures": root / "event_deadline_failures.jsonl",
        "repo_pins": root / "repo_pins_v1.jsonl",
        "repo_pin_failures": root / "repo_pin_failures.jsonl",
    }
    _write_jsonl_immutable(paths["event_deadlines"], deadlines)
    _write_jsonl_immutable(paths["event_deadline_failures"], deadline_failures)
    _write_text_immutable(
        paths["repo_pins"],
        "".join(row.model_dump_json() + "\n" for row in pins),
    )
    _write_jsonl_immutable(paths["repo_pin_failures"], pin_failures)
    load_repo_pins(paths["repo_pins"])

    complete = (
        len(deadlines) == len(by_event)
        and not deadline_failures
        and len(pins) == len(requests)
        and not pin_failures
    )
    manifest = {
        "schema_version": PIN_BUNDLE_SCHEMA_VERSION,
        "project_manifest": {
            "path": projects_path.as_posix(),
            "sha256": _sha256_file(projects_path),
        },
        "project_count": len(projects),
        "event_count": len(by_event),
        "verified_event_deadline_count": len(deadlines),
        "expected_repository_count": len(requests),
        "verified_submission_time_repo_pin_count": len(pins),
        "event_deadline_failure_count": len(deadline_failures),
        "repo_pin_failure_count": len(pin_failures),
        "selection_rule": SELECTION_RULE,
        "current_head_used_as_submission_pin": False,
        "complete": complete,
        "artifacts": {
            name: {
                "path": path.relative_to(root).as_posix(),
                "sha256": _sha256_file(path),
            }
            for name, path in paths.items()
        },
    }
    manifest["manifest_sha256"] = _canonical_digest(manifest)
    _write_json_immutable(root / "pin_manifest.json", manifest)
    return manifest


def verify_submission_time_pin_bundle(
    *, manifest_path: str | Path, workspace_root: str | Path = "."
) -> dict[str, Any]:
    """Verify hashes, schema validation, row counts, and completeness of a pin bundle."""

    path = Path(manifest_path)
    root = Path(workspace_root)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != PIN_BUNDLE_SCHEMA_VERSION:
        raise ValueError("unsupported submission-time pin bundle schema")
    expected = dict(manifest)
    digest = expected.pop("manifest_sha256", None)
    if digest != _canonical_digest(expected):
        raise ValueError("submission-time pin manifest digest is invalid")
    project_manifest = manifest["project_manifest"]
    project_manifest_path = _resolve_file(
        Path(project_manifest["path"]), Path(root).resolve()
    )
    if _sha256_file(project_manifest_path) != project_manifest["sha256"]:
        raise ValueError("submission-time pin project manifest hash mismatch")
    resolved_artifacts: dict[str, Path] = {}
    for name, artifact in manifest["artifacts"].items():
        artifact_path = Path(artifact["path"])
        candidate = artifact_path if artifact_path.is_absolute() else path.parent / artifact_path
        if not candidate.is_file():
            candidate = root / artifact_path
        if _sha256_file(candidate) != artifact["sha256"]:
            raise ValueError(f"submission-time pin artifact hash mismatch: {name}")
        resolved_artifacts[name] = candidate
    pins = load_repo_pins(resolved_artifacts["repo_pins"])
    if len(pins) != manifest["verified_submission_time_repo_pin_count"]:
        raise ValueError("repo pin row count does not match manifest")
    if manifest["complete"] and (
        manifest["event_deadline_failure_count"]
        or manifest["repo_pin_failure_count"]
        or manifest["verified_event_deadline_count"] != manifest["event_count"]
        or len(pins) != manifest["expected_repository_count"]
    ):
        raise ValueError("complete pin bundle contains unresolved coverage")
    return {
        "schema_version": manifest["schema_version"],
        "manifest_sha256": manifest["manifest_sha256"],
        "project_count": manifest["project_count"],
        "event_count": manifest["event_count"],
        "verified_submission_time_repo_pin_count": len(pins),
        "complete": manifest["complete"],
    }


def freeze_cohort_repository_availability(
    *,
    pin_manifest_path: str | Path,
    cohort_assignments_path: str | Path,
    method_config_path: str | Path,
    out_dir: str | Path,
    workspace_root: str | Path = ".",
) -> dict[str, Any]:
    """Freeze label-blind final-cohort availability without changing cohort membership."""

    root = Path(workspace_root).resolve()
    pin_manifest_file = _resolve_file(Path(pin_manifest_path), root)
    assignments_file = _resolve_file(Path(cohort_assignments_path), root)
    method_config_file = _resolve_file(Path(method_config_path), root)
    verify_submission_time_pin_bundle(
        manifest_path=pin_manifest_file,
        workspace_root=root,
    )
    pin_manifest = json.loads(pin_manifest_file.read_text(encoding="utf-8"))
    project_manifest_file = _resolve_file(
        Path(pin_manifest["project_manifest"]["path"]), root
    )
    if _sha256_file(project_manifest_file) != pin_manifest["project_manifest"]["sha256"]:
        raise ValueError("pin bundle project manifest hash mismatch")
    pin_file = _pin_artifact_path(pin_manifest_file, pin_manifest, "repo_pins", root)
    failure_file = _pin_artifact_path(
        pin_manifest_file, pin_manifest, "repo_pin_failures", root
    )
    pins = load_repo_pins(pin_file)
    failures = _read_jsonl(failure_file)
    assignments = _read_jsonl(assignments_file)
    projects = _read_jsonl(project_manifest_file)
    method_config = json.loads(method_config_file.read_text(encoding="utf-8"))

    projects_by_id = {str(row["submission_id"]): row for row in projects}
    final_assignments = [
        row for row in assignments if row.get("cohort") in {"prevalence", "accuracy"}
    ]
    if len(final_assignments) != len({row["submission_id"] for row in final_assignments}):
        raise ValueError("final cohort assignments contain duplicate submission IDs")
    missing_projects = {
        str(row["submission_id"]) for row in final_assignments
    } - set(projects_by_id)
    if missing_projects:
        raise ValueError(
            "cohort assignments reference unknown projects: "
            + ", ".join(sorted(missing_projects))
        )
    repository_method_ids = tuple(
        sorted(
            str(item["method_id"])
            for item in method_config.get("methods", [])
            if str(item.get("source_access", "none")).strip().lower() != "none"
        )
    )
    if method_config.get("formal_inference_requires_verified_repo_pins") is True and not (
        repository_method_ids
    ):
        raise ValueError("formal method config requires pins but names no repository methods")

    pin_keys = {
        (pin.submission_id, _normalized_repo(str(pin.repo_url))) for pin in pins
    }
    failures_by_key = {
        (str(row["submission_id"]), _normalized_repo(str(row.get("repo_url") or ""))): row
        for row in failures
        if row.get("repo_url")
    }
    availability_rows: list[dict[str, Any]] = []
    for assignment in sorted(final_assignments, key=lambda row: row["submission_id"]):
        submission_id = str(assignment["submission_id"])
        project = projects_by_id[submission_id]
        expected_repos = sorted(
            {
                spec.canonical_url
                for raw_url in project.get("repo_urls", [])
                for spec in github_repo_specs(raw_url)
            }
        )
        pinned_repos = [
            url for url in expected_repos if (submission_id, _normalized_repo(url)) in pin_keys
        ]
        missing_repos = [url for url in expected_repos if url not in pinned_repos]
        reasons = [
            failures_by_key[(submission_id, _normalized_repo(url))]["reason"]
            for url in missing_repos
            if (submission_id, _normalized_repo(url)) in failures_by_key
        ]
        available = bool(expected_repos) and not missing_repos
        availability_rows.append(
            {
                "schema_version": COHORT_AVAILABILITY_SCHEMA_VERSION,
                "submission_id": submission_id,
                "claim_id": project["claim_id"],
                "cohort": assignment["cohort"],
                "reuse_group_id": assignment["reuse_group_id"],
                "repository_status": (
                    "available_submission_time" if available else "unavailable_submission_time"
                ),
                "expected_repository_count": len(expected_repos),
                "verified_repo_pin_count": len(pinned_repos),
                "missing_repo_urls": missing_repos,
                "failure_reasons": sorted(set(reasons)) or (
                    [] if available else ["no verified submission-time repository pin"]
                ),
                "forced_inc_method_ids": [] if available else list(repository_method_ids),
                "cohort_assignment_unchanged": True,
                "included_in_metric_denominator": True,
                "prediction_policy": (
                    "normal"
                    if available
                    else "force_inc_for_repository_dependent_methods"
                ),
            }
        )

    coverage = {
        "schema_version": "cohort-repository-coverage-v1",
        "cohort_assignment_changed": False,
        "missing_projects_removed": False,
        "unavailable_prediction_policy": "force_inc_for_repository_dependent_methods",
        "metric_denominator_policy": "include_all_frozen_cohort_projects",
        "overall": _availability_counts(availability_rows),
        "by_cohort": {
            cohort: _availability_counts(
                [row for row in availability_rows if row["cohort"] == cohort]
            )
            for cohort in ("prevalence", "accuracy")
        },
    }
    target = Path(out_dir)
    if not target.is_absolute():
        target = root / target
    target = target.resolve()
    if not target.is_relative_to(root):
        raise ValueError("availability output directory escapes workspace root")
    availability_path = target / "cohort_repository_availability.jsonl"
    coverage_path = target / "cohort_repository_coverage.json"
    _write_jsonl_immutable(availability_path, availability_rows)
    _write_json_immutable(coverage_path, coverage)
    manifest = {
        "schema_version": COHORT_AVAILABILITY_MANIFEST_VERSION,
        "inputs": {
            "pin_manifest_sha256": pin_manifest["manifest_sha256"],
            "project_manifest_sha256": _sha256_file(project_manifest_file),
            "cohort_assignments_sha256": _sha256_file(assignments_file),
            "method_config_sha256": _sha256_file(method_config_file),
        },
        "final_cohort_project_count": len(availability_rows),
        "repository_dependent_method_ids": list(repository_method_ids),
        "cohort_assignment_changed": False,
        "missing_projects_removed": False,
        "artifacts": {
            "availability": {
                "path": availability_path.relative_to(target).as_posix(),
                "sha256": _sha256_file(availability_path),
            },
            "coverage": {
                "path": coverage_path.relative_to(target).as_posix(),
                "sha256": _sha256_file(coverage_path),
            },
        },
    }
    manifest["manifest_sha256"] = _canonical_digest(manifest)
    _write_json_immutable(target / "availability_manifest.json", manifest)
    return {**manifest, "coverage": coverage}


def load_cohort_repository_availability(
    *, manifest_path: str | Path, workspace_root: str | Path = "."
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Validate and load a frozen final-cohort repository-availability manifest."""

    root = Path(workspace_root).resolve()
    path = _resolve_file(Path(manifest_path), root)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != COHORT_AVAILABILITY_MANIFEST_VERSION:
        raise ValueError("unsupported cohort repository availability schema")
    expected = dict(manifest)
    digest = expected.pop("manifest_sha256", None)
    if digest != _canonical_digest(expected):
        raise ValueError("cohort repository availability manifest digest is invalid")
    artifacts: dict[str, Path] = {}
    for name, artifact in manifest["artifacts"].items():
        candidate = _resolve_relative_artifact(path, Path(artifact["path"]), root)
        if _sha256_file(candidate) != artifact["sha256"]:
            raise ValueError(f"cohort repository availability hash mismatch: {name}")
        artifacts[name] = candidate
    rows = _read_jsonl(artifacts["availability"])
    if len(rows) != manifest["final_cohort_project_count"]:
        raise ValueError("cohort repository availability row count mismatch")
    if len(rows) != len({row["submission_id"] for row in rows}):
        raise ValueError("cohort repository availability contains duplicate projects")
    if any(
        not row.get("cohort_assignment_unchanged")
        or not row.get("included_in_metric_denominator")
        for row in rows
    ):
        raise ValueError("availability policy removed or reassigned a frozen cohort project")
    return manifest, rows


def verify_cohort_repository_availability(
    *, manifest_path: str | Path, workspace_root: str | Path = "."
) -> dict[str, Any]:
    manifest, rows = load_cohort_repository_availability(
        manifest_path=manifest_path,
        workspace_root=workspace_root,
    )
    unavailable = [
        row for row in rows if row["repository_status"] == "unavailable_submission_time"
    ]
    return {
        "schema_version": manifest["schema_version"],
        "manifest_sha256": manifest["manifest_sha256"],
        "final_cohort_project_count": len(rows),
        "repository_available_project_count": len(rows) - len(unavailable),
        "repository_unavailable_project_count": len(unavailable),
        "unavailable_submission_ids": sorted(row["submission_id"] for row in unavailable),
        "cohort_assignment_changed": False,
        "missing_projects_removed": False,
    }


def _resolve_event_deadline(
    event: str, projects: Sequence[dict[str, Any]], fetch: FetchText
) -> dict[str, Any]:
    errors: list[str] = []
    for project in sorted(projects, key=lambda row: row["submission_id"]):
        try:
            project_url = str(project["project_url"])
            project_html = fetch(project_url)
            source = str(project["source"])
            if source == "Devpost":
                event_url = _extract_devpost_event_url(project_html, event)
                event_html = fetch(event_url)
                deadline = _extract_unique_datetime(event_html, "endDate")
                extraction_field = "Devpost challenge endDate"
            elif source == "ETHGlobal":
                event_url = _extract_ethglobal_event_url(project_html, project_url)
                event_html = fetch(event_url)
                deadline = _extract_unique_datetime(event_html, "submissionDeadline")
                extraction_field = "ETHGlobal event submissionDeadline"
            else:
                raise ValueError(f"unsupported official project source: {source}")
            return {
                "schema_version": EVENT_DEADLINE_SCHEMA_VERSION,
                "event": event,
                "platform": source,
                "project_source_url": project_url,
                "deadline_source": event_url,
                "submission_deadline": deadline.astimezone(timezone.utc).isoformat(),
                "extraction_field": extraction_field,
                "verified": True,
            }
        except Exception as exc:
            errors.append(f"{project['submission_id']}: {_safe_error(exc)}")
    preview = "; ".join(errors[:3])
    raise ValueError(f"no project link resolved an official deadline ({preview})")


def _extract_devpost_event_url(page: str, expected_event: str) -> str:
    parser = _AnchorParser()
    parser.feed(page)
    candidates: list[tuple[str, str]] = []
    for href, text in parser.anchors:
        parsed = urlparse(unescape(href))
        host = parsed.netloc.lower()
        if host.endswith(".devpost.com") and host not in {
            "api.devpost.com",
            "help.devpost.com",
            "info.devpost.com",
            "secure.devpost.com",
            "www.devpost.com",
        }:
            candidates.append((f"https://{host}/", _normalize_text(text)))
    exact = sorted({url for url, text in candidates if text == _normalize_text(expected_event)})
    all_urls = sorted({url for url, _text in candidates})
    if len(exact) == 1:
        return exact[0]
    if not exact and len(all_urls) == 1:
        return all_urls[0]
    raise ValueError("Devpost project page has no unambiguous official challenge link")


def _extract_ethglobal_event_url(page: str, project_url: str) -> str:
    parser = _AnchorParser()
    parser.feed(page)
    urls = sorted(
        {
            urljoin(project_url, href).split("?", 1)[0].rstrip("/")
            for href, _text in parser.anchors
            if re.fullmatch(r"/events/[a-z0-9-]+/?", href)
        }
    )
    if len(urls) != 1:
        raise ValueError("ETHGlobal showcase page has no unambiguous official event link")
    return urls[0]


def _extract_unique_datetime(page: str, field: str) -> datetime:
    # ETHGlobal serializes event data inside a Next.js string, so JSON quotes appear as \".
    # Normalizing those delimiters does not decode or otherwise transform the timestamp value.
    normalized_page = page.replace('\\"', '"')
    values = sorted(
        {
            unescape(value).replace("\\u0026", "&")
            for value in re.findall(
                rf'"{re.escape(field)}"\s*:\s*"([^"]+)"', normalized_page
            )
        }
    )
    if len(values) != 1:
        raise ValueError(f"official page contains {len(values)} distinct {field} values")
    return _parse_datetime(values[0])


def _latest_commit_at_or_before(
    spec: RepoSpec, deadline: datetime, github_token: str | None
) -> dict[str, Any]:
    api_url = _commit_history_query_url(spec, deadline)
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "0xReviewer-submission-time-pin-resolver",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if github_token:
        headers["Authorization"] = f"Bearer {github_token}"
    request = Request(api_url, headers=headers)
    try:
        with urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise ValueError(f"GitHub commits API returned HTTP {exc.code}") from exc
    except URLError as exc:
        raise ValueError("GitHub commits API was unreachable") from exc
    if not isinstance(payload, list) or not payload:
        raise ValueError("no commit exists at or before the verified deadline")
    item = payload[0]
    sha = str(item.get("sha", "")).lower()
    timestamp = item.get("commit", {}).get("committer", {}).get("date")
    if not re.fullmatch(r"[0-9a-f]{40}", sha) or not timestamp:
        raise ValueError("GitHub commits API returned an incomplete commit record")
    parsed_timestamp = _parse_datetime(str(timestamp))
    if parsed_timestamp > deadline:
        raise ValueError("GitHub commits API returned a post-deadline commit")
    return {
        "commit_sha": sha,
        "commit_timestamp": parsed_timestamp.isoformat(),
        "commit_history_source": api_url,
    }


def _commit_history_query_url(spec: RepoSpec, deadline: datetime) -> str:
    query: dict[str, str | int] = {
        "until": deadline.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "per_page": 1,
    }
    if spec.ref:
        query["sha"] = spec.ref
    return (
        f"https://api.github.com/repos/{spec.owner}/{spec.repo}/commits?"
        + urlencode(query)
    )


def _fetch_text(url: str) -> str:
    request = Request(
        url,
        headers={
            "Accept": "text/html,application/xhtml+xml",
            "User-Agent": "0xReviewer-submission-time-pin-resolver",
        },
    )
    try:
        with urlopen(request, timeout=30) as response:
            return response.read().decode("utf-8", errors="replace")
    except HTTPError as exc:
        raise ValueError(f"official source returned HTTP {exc.code}") from exc
    except URLError as exc:
        raise ValueError("official source was unreachable") from exc


def _github_token_from_cli() -> str | None:
    for name in ("GITHUB_TOKEN", "GH_TOKEN"):
        if os.getenv(name):
            return os.environ[name]
    try:
        completed = subprocess.run(
            ["gh", "auth", "token"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    token = completed.stdout.strip()
    return token if completed.returncode == 0 and token else None


def _pin_failure(
    project: dict[str, Any], spec: RepoSpec | None, reason: str
) -> dict[str, Any]:
    return {
        "schema_version": "repo-pin-failure-v1",
        "submission_id": project["submission_id"],
        "event": project["event"],
        "repo_url": spec.canonical_url if spec else None,
        "status": "unresolved",
        "reason": reason,
    }


def _availability_counts(rows: Sequence[dict[str, Any]]) -> dict[str, int | float]:
    total = len(rows)
    available = sum(
        row["repository_status"] == "available_submission_time" for row in rows
    )
    unavailable = total - available
    return {
        "project_count": total,
        "repository_available_project_count": available,
        "repository_unavailable_project_count": unavailable,
        "repository_coverage": available / total if total else 0.0,
        "expected_repository_count": sum(row["expected_repository_count"] for row in rows),
        "verified_repo_pin_count": sum(row["verified_repo_pin_count"] for row in rows),
    }


def _normalized_repo(value: str) -> str:
    return normalized_github_url(value)


def _resolve_file(path: Path, workspace_root: Path) -> Path:
    candidate = path if path.is_absolute() else workspace_root / path
    resolved = candidate.resolve()
    if not resolved.is_relative_to(workspace_root) or not resolved.is_file():
        raise ValueError(f"artifact is missing or escapes workspace root: {path}")
    return resolved


def _resolve_relative_artifact(
    manifest_path: Path, artifact_path: Path, workspace_root: Path
) -> Path:
    candidates = (
        artifact_path if artifact_path.is_absolute() else manifest_path.parent / artifact_path,
        artifact_path if artifact_path.is_absolute() else workspace_root / artifact_path,
    )
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_relative_to(workspace_root) and resolved.is_file():
            return resolved
    raise ValueError(f"artifact is missing or escapes workspace root: {artifact_path}")


def _pin_artifact_path(
    manifest_path: Path,
    manifest: dict[str, Any],
    artifact_name: str,
    workspace_root: Path,
) -> Path:
    artifact = manifest["artifacts"][artifact_name]
    path = _resolve_relative_artifact(
        manifest_path,
        Path(artifact["path"]),
        workspace_root,
    )
    if _sha256_file(path) != artifact["sha256"]:
        raise ValueError(f"submission-time pin artifact hash mismatch: {artifact_name}")
    return path


def _reject_duplicate_pins(pins: Sequence[RepoPinRecord]) -> None:
    keys = [(pin.submission_id, str(pin.repo_url).lower().rstrip("/")) for pin in pins]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate submission/repository pair in resolved pins")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _parse_datetime(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("deadline/commit timestamp must include a timezone")
    return parsed


def _normalize_text(value: str) -> str:
    return " ".join(unescape(value).split()).casefold()


def _safe_error(exc: Exception) -> str:
    text = " ".join(str(exc).split())
    return text[:500] or type(exc).__name__


def _canonical_digest(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_jsonl_immutable(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    _write_text_immutable(
        path,
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
    )


def _write_json_immutable(path: Path, payload: dict[str, Any]) -> None:
    _write_text_immutable(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _write_text_immutable(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text(encoding="utf-8") != value:
            raise ValueError(f"refusing to overwrite immutable artifact: {path}")
        return
    path.write_text(value, encoding="utf-8", newline="\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    resolve = subparsers.add_parser("resolve")
    resolve.add_argument("--projects", required=True)
    resolve.add_argument("--out-dir", required=True)
    resolve.add_argument("--workers", type=int, default=8)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--manifest", required=True)
    verify.add_argument("--workspace-root", default=".")
    availability = subparsers.add_parser("freeze-cohort-availability")
    availability.add_argument("--pin-manifest", required=True)
    availability.add_argument("--cohort-assignments", required=True)
    availability.add_argument("--method-config", required=True)
    availability.add_argument("--out-dir", required=True)
    availability.add_argument("--workspace-root", default=".")
    verify_availability = subparsers.add_parser("verify-cohort-availability")
    verify_availability.add_argument("--manifest", required=True)
    verify_availability.add_argument("--workspace-root", default=".")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "resolve":
            result = resolve_submission_time_pins(
                project_manifest_path=args.projects,
                out_dir=args.out_dir,
                github_token=_github_token_from_cli(),
                workers=args.workers,
            )
        elif args.command == "verify":
            result = verify_submission_time_pin_bundle(
                manifest_path=args.manifest,
                workspace_root=args.workspace_root,
            )
        elif args.command == "freeze-cohort-availability":
            result = freeze_cohort_repository_availability(
                pin_manifest_path=args.pin_manifest,
                cohort_assignments_path=args.cohort_assignments,
                method_config_path=args.method_config,
                out_dir=args.out_dir,
                workspace_root=args.workspace_root,
            )
        else:
            result = verify_cohort_repository_availability(
                manifest_path=args.manifest,
                workspace_root=args.workspace_root,
            )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(json.dumps({"status": "invalid", "error": _safe_error(exc)}, sort_keys=True))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
