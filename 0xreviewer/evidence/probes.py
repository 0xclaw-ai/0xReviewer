"""Allowlisted deterministic probe adapters for compiled evidence atoms."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import shlex
from typing import Any

from ..baselines.dependencies import (
    canonical_dependency_candidates,
    canonical_js_dependency_candidates,
)
from ..eg.dynamic import (
    REASON_COMPLETED_NO_CALL,
    REASON_OBSERVED_CALL,
    parse_dynamic_diagnostic_detail,
)
from ..eg.onchain import parse_onchain_diagnostic_detail
from ..eg.static import _dep_imports
from .models import (
    AtomObservation,
    AtomOutcome,
    CompiledEvidenceAtom,
    CompiledEvidencePlan,
    ProbeTemplate,
)
from ..evolve.probe import HardcodedOutputProbe
from ..schema import Claim, ClaimVerdict, Evidence, EvidenceKind, Submission


_MANIFEST_NAMES = {
    "package.json",
    "package-lock.json",
    "pnpm-lock.yaml",
    "pyproject.toml",
    "requirements.txt",
    "setup.cfg",
    "setup.py",
    "yarn.lock",
}
_JS_SUFFIXES = {".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"}
_ENTRY_SUFFIXES = {".py", *_JS_SUFFIXES}
_SKIP_DIRS = {".git", ".venv", "venv", "env", "node_modules", "build", "dist"}


class AllowlistedProbeExecutor:
    """Derive atom observations from repository facts and existing EG diagnostics."""

    def execute(
        self,
        plan: CompiledEvidencePlan,
        submission: Submission,
        claim: Claim,
        legacy: ClaimVerdict,
    ) -> tuple[AtomObservation, ...]:
        dynamic = _dynamic_diagnostics(legacy)
        onchain = _onchain_diagnostics(legacy)
        return tuple(
            self._execute_atom(atom, submission, claim, legacy, dynamic, onchain)
            for atom in plan.atoms
        )

    def _execute_atom(
        self,
        atom: CompiledEvidenceAtom,
        submission: Submission,
        claim: Claim,
        legacy: ClaimVerdict,
        dynamic: tuple[tuple[Evidence, dict[str, Any]], ...],
        onchain: tuple[tuple[Evidence, dict[str, Any]], ...],
    ) -> AtomObservation:
        probe = atom.probe_template
        if probe is ProbeTemplate.DEPENDENCY_CANONICAL:
            return _dependency_canonical(atom, claim)
        if probe is ProbeTemplate.DEPENDENCY_DECLARED:
            return _dependency_declared(atom, submission, claim)
        if probe is ProbeTemplate.DEPENDENCY_IMPORTED:
            return _dependency_imported(atom, submission, claim)
        if probe is ProbeTemplate.DEMO_ENTRY_EXPLICIT:
            return _demo_entry(atom, submission, claim)
        if probe is ProbeTemplate.SANDBOX_PREPARED:
            return _sandbox_prepared(atom, dynamic)
        if probe is ProbeTemplate.TRACE_COMPLETE:
            return _trace_complete(atom, dynamic)
        if probe is ProbeTemplate.CALL_OBSERVED:
            return _call_observed(atom, dynamic)
        if probe is ProbeTemplate.NO_HARDCODED_OUTPUT:
            return _not_hardcoded(atom, submission, claim)
        if probe is ProbeTemplate.ANCHOR_TRUSTED:
            return _anchor_trusted(atom, onchain)
        if probe is ProbeTemplate.CONTRACT_DEPLOYED:
            return _contract_deployed(atom, onchain)
        if probe is ProbeTemplate.SOURCE_VERIFIED:
            return _source_verified(atom, onchain)
        if probe is ProbeTemplate.DEMO_TX_SUCCESS:
            return _demo_tx_success(atom, onchain)
        if probe is ProbeTemplate.TX_LINKS_CONTRACT:
            return _tx_links_contract(atom, onchain)
        return _observation(
            atom,
            AtomOutcome.UNKNOWN,
            False,
            reason=f"probe {probe.value} is allowlisted but has no complete v0 executor",
        )


def _dependency_canonical(
    atom: CompiledEvidenceAtom,
    claim: Claim,
) -> AtomObservation:
    candidates = _dependency_candidates(claim.dependency)
    if len(candidates) == 1:
        return _observation(
            atom,
            AtomOutcome.PASS,
            True,
            reason=f"claim resolves uniquely to {candidates[0]!r}",
        )
    return _unknown(
        atom,
        "dependency mapping is absent or ambiguous; negative inference is disabled",
    )


def _dependency_declared(
    atom: CompiledEvidenceAtom,
    submission: Submission,
    claim: Claim,
) -> AtomObservation:
    repo = _repo(submission)
    if repo is None:
        return _unknown(atom, "repository unavailable")
    candidates = _dependency_candidates(claim.dependency)
    manifests = [
        path
        for path in sorted(repo.rglob("*"))
        if path.is_file() and path.name.lower() in _MANIFEST_NAMES and _analyzable(repo, path)
    ]
    if not manifests or not candidates:
        return _unknown(atom, "no supported manifest or canonical dependency candidate")
    for path in manifests:
        try:
            text = path.read_text(encoding="utf-8", errors="replace").lower()
        except OSError:
            continue
        for candidate in candidates:
            aliases = {
                candidate.lower(),
                candidate.lower().replace("_", "-"),
                candidate.lower().replace(".", "-"),
            }
            if any(alias in text for alias in aliases):
                pointer = path.relative_to(repo).as_posix()
                return _observation(
                    atom,
                    AtomOutcome.PASS,
                    True,
                    evidence=(Evidence(kind=EvidenceKind.STATIC, pointer=pointer),),
                    reason=f"manifest declares canonical candidate {candidate!r}",
                )
    return _observation(
        atom,
        AtomOutcome.FAIL,
        True,
        reason="complete supported-manifest scan found no canonical candidate",
    )


def _dependency_imported(
    atom: CompiledEvidenceAtom,
    submission: Submission,
    claim: Claim,
) -> AtomObservation:
    repo = _repo(submission)
    if repo is None:
        return _unknown(atom, "repository unavailable")
    candidates = _dependency_candidates(claim.dependency)
    if not candidates:
        return _unknown(atom, "dependency clue has no canonical candidate")
    scanned = 0
    parse_failures = 0
    for path in sorted(repo.rglob("*")):
        if not path.is_file() or not _analyzable(repo, path):
            continue
        rel = path.relative_to(repo).as_posix()
        if path.suffix.lower() == ".py":
            scanned += 1
            try:
                tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
            except (OSError, SyntaxError):
                parse_failures += 1
                continue
            for candidate in candidates:
                imports = _dep_imports(tree, candidate)
                if imports:
                    line = min(item[0] for item in imports)
                    return _observation(
                        atom,
                        AtomOutcome.PASS,
                        True,
                        evidence=(Evidence(kind=EvidenceKind.STATIC, pointer=f"{rel}:{line}"),),
                        reason=f"source imports canonical candidate {candidate!r}",
                    )
        elif path.suffix.lower() in _JS_SUFFIXES:
            scanned += 1
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                parse_failures += 1
                continue
            for candidate in candidates:
                pattern = re.compile(
                    rf"(?:from\s+|require\s*\(|import\s*\()?['\"]{re.escape(candidate)}(?:/[^'\"]*)?['\"]"
                )
                match = pattern.search(text)
                if match:
                    line = text.count("\n", 0, match.start()) + 1
                    return _observation(
                        atom,
                        AtomOutcome.PASS,
                        True,
                        evidence=(Evidence(kind=EvidenceKind.STATIC, pointer=f"{rel}:{line}"),),
                        reason=f"source imports canonical candidate {candidate!r}",
                    )
    if scanned == 0 or parse_failures:
        return _unknown(atom, "supported-source scan was empty or incomplete")
    return _observation(
        atom,
        AtomOutcome.FAIL,
        True,
        reason="complete supported-source scan found no canonical import",
    )


def _demo_entry(
    atom: CompiledEvidenceAtom,
    submission: Submission,
    claim: Claim,
) -> AtomObservation:
    repo = _repo(submission)
    if repo is None:
        return _unknown(atom, "repository unavailable")
    declared: list[str] = []
    values = submission.meta.get("entry_points")
    if isinstance(values, (list, tuple)):
        declared.extend(str(item) for item in values)
    if claim.demo_anchor:
        declared.append(claim.demo_anchor)
    entries: list[str] = []
    for value in declared:
        try:
            tokens = shlex.split(value)
        except ValueError:
            tokens = value.split()
        for token in tokens:
            cleaned = token.strip("'\"`()[]{}:,;").removeprefix("./")
            path = Path(cleaned)
            if path.suffix.lower() in _ENTRY_SUFFIXES and not path.is_absolute():
                entries.append(path.as_posix())
    entries = list(dict.fromkeys(entries))
    existing = [entry for entry in entries if (repo / entry).is_file()]
    if len(entries) == 1 and len(existing) == 1:
        return _observation(
            atom,
            AtomOutcome.PASS,
            True,
            evidence=(Evidence(kind=EvidenceKind.FILE_LINE, pointer=existing[0]),),
            reason="one explicitly declared demo entry exists",
        )
    if entries:
        return _observation(
            atom,
            AtomOutcome.FAIL,
            True,
            reason="declared demo entry is missing or ambiguous",
        )
    return _unknown(atom, "no explicit demo entry was declared")


def _sandbox_prepared(
    atom: CompiledEvidenceAtom,
    diagnostics: tuple[tuple[Evidence, dict[str, Any]], ...],
) -> AtomObservation:
    for evidence, diagnostic in diagnostics:
        steps = diagnostic.get("steps")
        if not isinstance(steps, list) or not steps:
            if diagnostic.get("reason") in {REASON_OBSERVED_CALL, REASON_COMPLETED_NO_CALL}:
                return _observation(
                    atom,
                    AtomOutcome.PASS,
                    True,
                    evidence=(evidence,),
                    reason="local isolated dynamic runner completed preparation",
                )
            continue
        clone_ok = any(
            isinstance(step, dict)
            and step.get("stage") == "clone"
            and step.get("status") == "completed"
            for step in steps
        )
        install_steps = [
            step
            for step in steps
            if isinstance(step, dict) and step.get("stage") == "python_install"
        ]
        if clone_ok and any(step.get("status") == "completed" for step in install_steps):
            return _observation(
                atom,
                AtomOutcome.PASS,
                True,
                evidence=(evidence,),
                reason="E2B clone and Python installation completed",
            )
        if any(step.get("status") != "completed" for step in install_steps) or not clone_ok:
            return _observation(
                atom,
                AtomOutcome.FAIL,
                True,
                evidence=(evidence,),
                reason="E2B clone or Python installation failed",
            )
    return _unknown(atom, "no complete E2B preparation diagnostic")


def _trace_complete(
    atom: CompiledEvidenceAtom,
    diagnostics: tuple[tuple[Evidence, dict[str, Any]], ...],
) -> AtomObservation:
    for evidence, diagnostic in diagnostics:
        reason = diagnostic.get("reason")
        active = diagnostic.get("instrumentation_active")
        trace_status = diagnostic.get("trace_status")
        if trace_status == "completed" and active is True:
            return _observation(
                atom,
                AtomOutcome.PASS,
                True,
                evidence=(evidence,),
                reason="active instrumentation emitted a complete trace",
            )
        if reason in {REASON_OBSERVED_CALL, REASON_COMPLETED_NO_CALL} and trace_status is None:
            return _observation(
                atom,
                AtomOutcome.PASS,
                True,
                evidence=(evidence,),
                reason="local dynamic runner emitted a decisive complete trace",
            )
    return _unknown(atom, "trace was absent, incomplete, or instrumentation was inactive")


def _call_observed(
    atom: CompiledEvidenceAtom,
    diagnostics: tuple[tuple[Evidence, dict[str, Any]], ...],
) -> AtomObservation:
    for evidence, diagnostic in diagnostics:
        if diagnostic.get("reason") == REASON_OBSERVED_CALL:
            return _observation(
                atom,
                AtomOutcome.PASS,
                True,
                evidence=(evidence,),
                reason="runtime trace contains a matching dependency call",
            )
    for evidence, diagnostic in diagnostics:
        if diagnostic.get("reason") == REASON_COMPLETED_NO_CALL:
            return _observation(
                atom,
                AtomOutcome.FAIL,
                True,
                evidence=(evidence,),
                reason="complete runtime trace contains no matching dependency call",
            )
    return _unknown(atom, "no decisive runtime invocation observation")


def _not_hardcoded(
    atom: CompiledEvidenceAtom,
    submission: Submission,
    claim: Claim,
) -> AtomObservation:
    detected = HardcodedOutputProbe().check(submission, claim)
    if detected is not None:
        return _observation(
            atom,
            AtomOutcome.FAIL,
            True,
            evidence=detected.evidence,
            reason="dependency call is discarded and replaced by a constant",
        )
    return _unknown(atom, "static hardcoded-output pattern was not proven either way")


def _anchor_trusted(
    atom: CompiledEvidenceAtom,
    diagnostics: tuple[tuple[Evidence, dict[str, Any]], ...],
) -> AtomObservation:
    item = _last_diagnostic(diagnostics)
    if item is None:
        return _unknown(atom, "no on-chain provenance diagnostic")
    evidence, diagnostic = item
    trusted_address = bool(diagnostic.get("claim_bound_addresses"))
    explicit_tx = bool(diagnostic.get("explicit_demo_tx_hashes"))
    if trusted_address and explicit_tx:
        return _observation(
            atom,
            AtomOutcome.PASS,
            True,
            evidence=(evidence,),
            reason="claim-bound address and explicit demo transaction are present",
        )
    if diagnostic.get("addresses") or diagnostic.get("tx_hashes"):
        return _observation(
            atom,
            AtomOutcome.FAIL,
            True,
            evidence=(evidence,),
            reason="on-chain anchors are repository-only or lack explicit demo provenance",
        )
    return _unknown(atom, "no candidate on-chain anchors")


def _contract_deployed(
    atom: CompiledEvidenceAtom,
    diagnostics: tuple[tuple[Evidence, dict[str, Any]], ...],
) -> AtomObservation:
    item = _last_diagnostic(diagnostics)
    if item is None:
        return _unknown(atom, "no on-chain address checks")
    evidence, diagnostic = item
    checks = _dict_list(diagnostic.get("address_checks"))
    if any(check.get("code_found") is True for check in checks):
        return _observation(
            atom,
            AtomOutcome.PASS,
            True,
            evidence=(evidence,),
            reason="contract bytecode exists on the selected chain",
        )
    if checks and all(check.get("code_found") is False for check in checks):
        return _observation(
            atom,
            AtomOutcome.FAIL,
            True,
            evidence=(evidence,),
            reason="complete address checks found no contract bytecode",
        )
    return _unknown(atom, "contract deployment lookup incomplete")


def _source_verified(
    atom: CompiledEvidenceAtom,
    diagnostics: tuple[tuple[Evidence, dict[str, Any]], ...],
) -> AtomObservation:
    item = _last_diagnostic(diagnostics)
    if item is None:
        return _unknown(atom, "no Etherscan source checks")
    evidence, diagnostic = item
    checks = _dict_list(diagnostic.get("address_checks"))
    if any(check.get("verified_source") is True for check in checks):
        return _observation(
            atom,
            AtomOutcome.PASS,
            True,
            evidence=(evidence,),
            reason="Etherscan reports verified contract source",
        )
    if checks and all(check.get("verified_source") is False for check in checks):
        return _observation(
            atom,
            AtomOutcome.FAIL,
            True,
            evidence=(evidence,),
            reason="complete Etherscan checks report unverified source",
        )
    return _unknown(atom, "verified-source lookup incomplete or unconfigured")


def _demo_tx_success(
    atom: CompiledEvidenceAtom,
    diagnostics: tuple[tuple[Evidence, dict[str, Any]], ...],
) -> AtomObservation:
    item = _last_diagnostic(diagnostics)
    if item is None:
        return _unknown(atom, "no demonstrated transaction checks")
    evidence, diagnostic = item
    explicit = set(diagnostic.get("explicit_demo_tx_hashes") or [])
    checks = [
        check
        for check in _dict_list(diagnostic.get("tx_checks"))
        if check.get("tx_hash") in explicit
    ]
    if any(check.get("found") and check.get("status") in (None, "0x1", "1") for check in checks):
        return _observation(
            atom,
            AtomOutcome.PASS,
            True,
            evidence=(evidence,),
            reason="explicit demonstrated transaction succeeded",
        )
    if any(
        check.get("found") and check.get("status") not in (None, "0x1", "1") for check in checks
    ):
        return _observation(
            atom,
            AtomOutcome.FAIL,
            True,
            evidence=(evidence,),
            reason="explicit demonstrated transaction failed",
        )
    return _unknown(atom, "explicit demonstrated transaction was not completely checked")


def _tx_links_contract(
    atom: CompiledEvidenceAtom,
    diagnostics: tuple[tuple[Evidence, dict[str, Any]], ...],
) -> AtomObservation:
    item = _last_diagnostic(diagnostics)
    if item is None:
        return _unknown(atom, "no transaction-link checks")
    evidence, diagnostic = item
    explicit = set(diagnostic.get("explicit_demo_tx_hashes") or [])
    claim_addresses = set(diagnostic.get("claim_bound_addresses") or [])
    checks = [
        check
        for check in _dict_list(diagnostic.get("tx_checks"))
        if check.get("tx_hash") in explicit and check.get("found")
    ]
    for check in checks:
        linked = set(check.get("linked_addresses") or [])
        if linked & claim_addresses:
            return _observation(
                atom,
                AtomOutcome.PASS,
                True,
                evidence=(evidence,),
                reason="explicit transaction links to the claim-bound contract",
            )
    if checks and claim_addresses:
        return _observation(
            atom,
            AtomOutcome.FAIL,
            True,
            evidence=(evidence,),
            reason="checked explicit transaction has no claim-bound contract link",
        )
    return _unknown(atom, "transaction or claim-bound contract link is incomplete")


def _dynamic_diagnostics(
    verdict: ClaimVerdict,
) -> tuple[tuple[Evidence, dict[str, Any]], ...]:
    out = []
    for evidence in verdict.evidence:
        parsed = parse_dynamic_diagnostic_detail(evidence.detail)
        if parsed is not None:
            out.append((evidence, parsed))
    return tuple(out)


def _onchain_diagnostics(
    verdict: ClaimVerdict,
) -> tuple[tuple[Evidence, dict[str, Any]], ...]:
    out = []
    for evidence in verdict.evidence:
        parsed = parse_onchain_diagnostic_detail(evidence.detail)
        if parsed is not None:
            out.append((evidence, parsed))
    return tuple(out)


def _last_diagnostic(
    diagnostics: tuple[tuple[Evidence, dict[str, Any]], ...],
) -> tuple[Evidence, dict[str, Any]] | None:
    return diagnostics[-1] if diagnostics else None


def _dependency_candidates(raw: str) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            (*canonical_dependency_candidates(raw), *canonical_js_dependency_candidates(raw))
        )
    )


def _repo(submission: Submission) -> Path | None:
    if not submission.repo_path:
        return None
    path = Path(submission.repo_path)
    return path if path.is_dir() else None


def _analyzable(repo: Path, path: Path) -> bool:
    return not bool(set(path.relative_to(repo).parts) & _SKIP_DIRS)


def _dict_list(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def _unknown(atom: CompiledEvidenceAtom, reason: str) -> AtomObservation:
    return _observation(atom, AtomOutcome.UNKNOWN, False, reason=reason)


def _observation(
    atom: CompiledEvidenceAtom,
    outcome: AtomOutcome,
    complete: bool,
    *,
    evidence: tuple[Evidence, ...] = (),
    reason: str,
) -> AtomObservation:
    return AtomObservation(
        atom_id=atom.id,
        dimension=atom.dimension,
        outcome=outcome,
        complete=complete,
        evidence=evidence,
        reason=reason,
    )
