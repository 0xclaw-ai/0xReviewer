"""Frozen v0 evidence templates instantiated per resolved claim."""

from __future__ import annotations

from .compiler import EvidencePlanCompiler
from .models import (
    CompiledEvidencePlan,
    EvidenceAtomDraft,
    EvidenceDimension,
    EvidencePlanDraft,
    ProbeTemplate,
)
from ..schema import Claim, ClaimType


def default_evidence_plan(claim: Claim) -> CompiledEvidencePlan:
    """Instantiate the initial frozen atomic template for one claim."""
    atoms = (
        _onchain_atoms(claim) if claim.type is ClaimType.ONCHAIN_CONTRACT else _code_atoms(claim)
    )
    return EvidencePlanCompiler().compile(
        EvidencePlanDraft(
            claim_id=claim.id,
            atoms=atoms,
            proposer_id="frozen:atomic-evidence-v0",
            source_span=claim.text,
        )
    )


def _code_atoms(claim: Claim) -> tuple[EvidenceAtomDraft, ...]:
    dependency = claim.dependency
    return (
        _atom(
            "identity.canonical",
            EvidenceDimension.DEPENDENCY_IDENTITY,
            "The claim resolves to one canonical dependency",
            ProbeTemplate.DEPENDENCY_CANONICAL,
            dependency,
            "exactly one canonical dependency candidate is validated",
            "dependency mapping is absent or ambiguous",
        ),
        _atom(
            "identity.declared",
            EvidenceDimension.DEPENDENCY_IDENTITY,
            "The claimed dependency is declared by a repository manifest",
            ProbeTemplate.DEPENDENCY_DECLARED,
            dependency,
            "manifest contains the canonical dependency",
            "complete manifest scan does not contain it",
        ),
        _atom(
            "identity.imported",
            EvidenceDimension.DEPENDENCY_IDENTITY,
            "Repository source imports the claimed dependency",
            ProbeTemplate.DEPENDENCY_IMPORTED,
            dependency,
            "an import resolves to the canonical dependency",
            "complete supported-source scan finds no import",
        ),
        _atom(
            "entry.explicit",
            EvidenceDimension.DEMO_ENTRY,
            "One existing demonstrated entry is explicitly declared",
            ProbeTemplate.DEMO_ENTRY_EXPLICIT,
            claim.demo_anchor or "submission.entry_points",
            "exactly one declared entry exists in the repository",
            "a declared entry is missing or multiple entries remain",
        ),
        _atom(
            "setup.sandbox",
            EvidenceDimension.SETUP_COMPLETENESS,
            "Sandbox preparation completes",
            ProbeTemplate.SANDBOX_PREPARED,
            "e2b",
            "clone and install stages complete",
            "clone or install stage fails",
            depends_on=("entry.explicit",),
            cost=20,
        ),
        _atom(
            "path.trace",
            EvidenceDimension.DEMONSTRATED_PATH,
            "The explicit demo entry produces a complete instrumentation trace",
            ProbeTemplate.TRACE_COMPLETE,
            claim.demo_anchor or "submission.entry_points",
            "instrumentation is active and the trace completes",
            "the entry crashes, times out, or emits no complete trace",
            depends_on=("setup.sandbox",),
            cost=30,
        ),
        _atom(
            "invocation.call",
            EvidenceDimension.INVOCATION,
            "The demonstrated path invokes the claimed dependency",
            ProbeTemplate.CALL_OBSERVED,
            dependency,
            "a matching runtime call is observed",
            "a complete trace contains no matching call",
            depends_on=("path.trace",),
            target_defects=("absent", "dead_import", "off_path", "stub"),
            cost=30,
        ),
        _atom(
            "contribution.consumed",
            EvidenceDimension.BEHAVIORAL_CONTRIBUTION,
            "The claimed dependency result is consumed by demonstrated behavior",
            ProbeTemplate.RESULT_CONSUMED,
            dependency,
            "return value, state change, event, or side effect is consumed",
            "the operation result is discarded",
            depends_on=("invocation.call",),
            target_defects=("stub", "no_op", "hardcoded_output"),
            cost=50,
        ),
        _atom(
            "contribution.counterfactual",
            EvidenceDimension.BEHAVIORAL_CONTRIBUTION,
            "Disabling the dependency changes the claimed demonstrated output",
            ProbeTemplate.COUNTERFACTUAL_EFFECT,
            dependency,
            "a controlled dependency-disabled run changes the claimed output",
            "the claimed output is invariant under a valid disabled run",
            depends_on=("invocation.call",),
            target_defects=("no_op", "hardcoded_output"),
            cost=80,
        ),
        _atom(
            "contribution.not_hardcoded",
            EvidenceDimension.BEHAVIORAL_CONTRIBUTION,
            "No hardcoded value replaces the demonstrated dependency result",
            ProbeTemplate.NO_HARDCODED_OUTPUT,
            dependency,
            "dependency result flows to the output without a hardcoded replacement",
            "a dependency call is discarded and replaced with a constant",
            depends_on=("invocation.call",),
            target_defects=("hardcoded_output",),
            cost=5,
        ),
    )


def _onchain_atoms(claim: Claim) -> tuple[EvidenceAtomDraft, ...]:
    dependency = claim.dependency
    return (
        _atom(
            "provenance.anchor",
            EvidenceDimension.ANCHOR_PROVENANCE,
            "On-chain anchors have trusted claim or demo provenance",
            ProbeTemplate.ANCHOR_TRUSTED,
            dependency,
            "claim-bound address and explicit demo transaction are present",
            "anchors are README/repository-only or provenance is unknown",
        ),
        _atom(
            "identity.deployed",
            EvidenceDimension.DEPENDENCY_IDENTITY,
            "The claim-bound contract is deployed on the selected chain",
            ProbeTemplate.CONTRACT_DEPLOYED,
            dependency,
            "contract bytecode exists",
            "a complete lookup finds no bytecode",
            depends_on=("provenance.anchor",),
            cost=20,
        ),
        _atom(
            "identity.verified",
            EvidenceDimension.DEPENDENCY_IDENTITY,
            "The claim-bound contract source is verified",
            ProbeTemplate.SOURCE_VERIFIED,
            dependency,
            "Etherscan reports verified source",
            "a complete Etherscan lookup reports unverified source",
            depends_on=("provenance.anchor",),
            cost=20,
        ),
        _atom(
            "path.demo_tx",
            EvidenceDimension.DEMONSTRATED_PATH,
            "The explicit demonstrated transaction succeeds on the selected chain",
            ProbeTemplate.DEMO_TX_SUCCESS,
            claim.demo_anchor or "explicit_demo_tx",
            "transaction receipt exists and succeeds",
            "transaction exists and fails",
            depends_on=("provenance.anchor",),
            cost=30,
        ),
        _atom(
            "invocation.tx_link",
            EvidenceDimension.INVOCATION,
            "The successful demonstrated transaction links to the claimed contract",
            ProbeTemplate.TX_LINKS_CONTRACT,
            dependency,
            "to, created contract, or log address matches the claim-bound contract",
            "a successful explicit transaction has no claimed-contract link",
            depends_on=("path.demo_tx", "identity.deployed"),
            target_defects=("unlinked_tx",),
            cost=30,
        ),
        _atom(
            "contribution.onchain",
            EvidenceDimension.BEHAVIORAL_CONTRIBUTION,
            "The linked transaction contributes to the claimed behavior",
            ProbeTemplate.RESULT_CONSUMED,
            dependency,
            "a claimed state transition or event is observed",
            "a valid causal check shows no claimed state or event effect",
            depends_on=("invocation.tx_link",),
            target_defects=("no_op",),
            cost=60,
        ),
    )


def _atom(
    atom_id: str,
    dimension: EvidenceDimension,
    predicate: str,
    probe: ProbeTemplate,
    target: str,
    pass_condition: str,
    fail_condition: str,
    *,
    depends_on: tuple[str, ...] = (),
    target_defects: tuple[str, ...] = (),
    cost: int = 1,
) -> EvidenceAtomDraft:
    return EvidenceAtomDraft(
        id=atom_id,
        dimension=dimension,
        predicate=predicate,
        probe_template=probe.value,
        target=target,
        depends_on=depends_on,
        pass_condition=pass_condition,
        fail_condition=fail_condition,
        target_defects=target_defects,
        estimated_cost=cost,
    )
