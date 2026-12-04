"""On-chain execution grounding.

This rung is deterministic and conservative. It extracts Ethereum addresses and transaction
hashes from the claim, metadata, README, and lightweight repository text files, then verifies
them with JSON-RPC and optional Etherscan v2 contract metadata. A strong SUP requires a real
transaction that links to the claimed contract address. Deployment/source evidence without a
demonstrated transaction stays PART, not SUP.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

from ..repository_files import repository_files
from ..schema import Claim, ClaimVerdict, Evidence, EvidenceKind, Submission, Verdict

ONCHAIN_DIAGNOSTIC_PREFIX = "onchain_diagnostic="
_ADDRESS_RE = re.compile(r"\b0x[a-fA-F0-9]{40}\b")
_TX_RE = re.compile(r"\b0x[a-fA-F0-9]{64}\b")
_TEXT_SUFFIXES = {
    ".md",
    ".mdx",
    ".txt",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
    ".sol",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".py",
}
_SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".cache",
    ".venv",
    "venv",
    "env",
    "broadcast",
    "node_modules",
    "build",
    "cache",
    "dist",
    "out",
    "target",
}
_ETHERSCAN_API_URL = "https://api.etherscan.io/v2/api"
_PROJECT_CANDIDATE = "project_candidate"
_PLACEHOLDER = "placeholder"
_COMMON_PROTOCOL = "common_protocol"
_INVALID_TX_LIKE_HASH = "invalid_tx_like_hash"
_PROVENANCE_EXPLICIT_DEMO = "explicit_demo"
_PROVENANCE_CLAIM = "claim"
_PROVENANCE_SUBMISSION = "submission"
_PROVENANCE_README = "readme"
_PROVENANCE_REPO_SOURCE = "repo_source"
_PROVENANCE_REPO_ARTIFACT = "repo_artifact"
_EXPLICIT_ONCHAIN_META_KEYS = {
    "contract_address",
    "demo_transaction",
    "demo_tx",
    "demo_tx_hash",
    "deployed_contract",
    "deployment_address",
    "transaction_hash",
    "tx_hash",
}
_ARTIFACT_DIRS = {"broadcast", "build", "cache", "dist", "out", "target"}
_ZERO_ADDRESS = "0x0000000000000000000000000000000000000000"
_URL_RE = re.compile(r"https?://[^\s)>\]}\"']+")
_EIP1967_SLOTS = {
    # Common proxy storage slots often appear in Solidity docs/tests and look like tx hashes.
    "0x360894a13ba1a3210667c828492db98dca3e2076cc3735a920a3ca505d382bbc",
    "0xb53127684a568b3173ae13b9f8a6016e243e63b6e8ee1178d6a717850b5d6103",
    "0xa3f0ad74e5423aebfd80d3ef4346578335a9a72aeaee59ff6cb3582b35133d50",
}
_PLACEHOLDER_ADDRESSES = {
    _ZERO_ADDRESS,
    "0x0000000000000000000000000000000000000001",
    "0x000000000000000000000000000000000000dead",
    "0x0000000000000000000000000000000000000000",
    "0x1111111111111111111111111111111111111111",
    "0x1234567890123456789012345678901234567890",
    "0xabcdefabcdefabcdefabcdefabcdefabcdefabcd",
    "0xdead000000000000000000000000000000000000",
    "0xdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
    # Hardhat/Anvil default accounts and deployed-contract examples.
    "0xf39fd6e51aad88f6f4ce6ab8827279cfffb92266",
    "0x70997970c51812dc3a010c7d01b50e0d17dc79c8",
    "0x3c44cdddb6a900fa2b585dd299e03d12fa4293bc",
    "0x90f79bf6eb2c4f870365e785982e1f101e93b906",
    "0x15d34aaf54267db7d7c367839aaf71a00a2c6a65",
    "0x9965507d1a55bcc2695c58ba16fb37d819b0a4dc",
    "0x976ea74026e726554db657fa54763abd0c3a0aa9",
    "0x5fbdb2315678afecb367f032d93f642f64180aa3",
    "0xe7f1725e7734ce288f8367e1bb143e90bb3f0512",
    "0x9fe46736679d2d9a65f0992f2272de9f3c7fa6e0",
}
_COMMON_PROTOCOL_ADDRESSES = {
    # Mainnet blue-chip / infrastructure addresses that prove context, not project ownership.
    "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48": "USDC mainnet",
    "0xdac17f958d2ee523a2206206994597c13d831ec7": "USDT mainnet",
    "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2": "WETH mainnet",
    "0x6b175474e89094c44da98b954eedeac495271d0f": "DAI mainnet",
    "0x7a250d5630b4cf539739df2c5dacb4c659f2488d": "Uniswap V2 router",
    "0x1f9840a85d5af5bf1d1762f925bdaddc4201f984": "UNI token",
    "0xd8da6bf26964af9d7eed9e03e53415d37aa96045": "well-known public EOA",
    "0x742d35cc6634c0532925a3b844bc9e7595f2bd18": "well-known exchange wallet",
    # Common L2/native assets seen in hackathon examples.
    "0x4200000000000000000000000000000000000006": "OP/Base WETH",
    "0x833589fcd6edb6e08f4c7c32d4f71b54bda02913": "Base USDC",
    "0xb31f66aa3c1e785363f0875a1b74e27b85fd66c7": "Avalanche WAVAX",
}
_COMMON_CONTRACT_NAMES = {
    "adminupgradeabilityproxy",
    "baseregistrarimplementation",
    "ensregistrywithfallback",
    "fiattokenproxy",
    "multicall3",
    "publicresolver",
    "safeproxy",
    "transparentupgradeableproxy",
    "uniswapv2pair",
    "uniswapv2router02",
    "uniswapv3pool",
}


@dataclass(frozen=True)
class ChainSpec:
    chain_id: str
    name: str
    rpc_env_vars: tuple[str, ...] = ()
    explorer_hosts: tuple[str, ...] = ()
    text_patterns: tuple[str, ...] = ()


_CHAIN_SPECS = {
    "1": ChainSpec(
        chain_id="1",
        name="ethereum",
        rpc_env_vars=("ETH_RPC_URL", "WEB3_PROVIDER_URI", "WEB3_RPC_URL"),
        explorer_hosts=("etherscan.io", "www.etherscan.io"),
        text_patterns=(r"\bethereum\s+mainnet\b", r"\beth\s+mainnet\b"),
    ),
    "11155111": ChainSpec(
        chain_id="11155111",
        name="sepolia",
        rpc_env_vars=("SEPOLIA_RPC_URL", "ETH_SEPOLIA_RPC_URL", "ETHEREUM_SEPOLIA_RPC_URL"),
        explorer_hosts=("sepolia.etherscan.io",),
        text_patterns=(r"\bethereum\s+sepolia\b", r"\bsepolia\s+(testnet|ethereum)\b"),
    ),
    "8453": ChainSpec(
        chain_id="8453",
        name="base",
        rpc_env_vars=("BASE_RPC_URL", "BASE_MAINNET_RPC_URL"),
        explorer_hosts=("basescan.org", "www.basescan.org"),
        text_patterns=(r"\bbase\s+(mainnet|chain|network)\b",),
    ),
    "84532": ChainSpec(
        chain_id="84532",
        name="base-sepolia",
        rpc_env_vars=("BASE_SEPOLIA_RPC_URL",),
        explorer_hosts=("sepolia.basescan.org",),
        text_patterns=(r"\bbase\s+sepolia\b",),
    ),
    "137": ChainSpec(
        chain_id="137",
        name="polygon",
        rpc_env_vars=("POLYGON_RPC_URL", "POLYGON_MAINNET_RPC_URL", "MATIC_RPC_URL"),
        explorer_hosts=("polygonscan.com", "www.polygonscan.com"),
        text_patterns=(r"\bpolygon\s+(mainnet|pos|chain|network)\b",),
    ),
    "80002": ChainSpec(
        chain_id="80002",
        name="polygon-amoy",
        rpc_env_vars=("POLYGON_AMOY_RPC_URL", "AMOY_RPC_URL"),
        explorer_hosts=("amoy.polygonscan.com",),
        text_patterns=(r"\bpolygon\s+amoy\b", r"\bamoy\b"),
    ),
    "42161": ChainSpec(
        chain_id="42161",
        name="arbitrum",
        rpc_env_vars=("ARBITRUM_RPC_URL", "ARBITRUM_ONE_RPC_URL", "ARB_RPC_URL"),
        explorer_hosts=("arbiscan.io", "www.arbiscan.io"),
        text_patterns=(r"\barbitrum\s+(one|mainnet|chain|network)\b",),
    ),
    "421614": ChainSpec(
        chain_id="421614",
        name="arbitrum-sepolia",
        rpc_env_vars=("ARBITRUM_SEPOLIA_RPC_URL", "ARB_SEPOLIA_RPC_URL"),
        explorer_hosts=("sepolia.arbiscan.io",),
        text_patterns=(r"\barbitrum\s+sepolia\b",),
    ),
    "10": ChainSpec(
        chain_id="10",
        name="optimism",
        rpc_env_vars=("OPTIMISM_RPC_URL", "OPTIMISM_MAINNET_RPC_URL", "OP_RPC_URL"),
        explorer_hosts=("optimistic.etherscan.io",),
        text_patterns=(r"\boptimism\s+(mainnet|chain|network)\b", r"\bop\s+mainnet\b"),
    ),
    "11155420": ChainSpec(
        chain_id="11155420",
        name="optimism-sepolia",
        rpc_env_vars=("OPTIMISM_SEPOLIA_RPC_URL", "OP_SEPOLIA_RPC_URL"),
        explorer_hosts=("sepolia-optimism.etherscan.io",),
        text_patterns=(r"\boptimism\s+sepolia\b", r"\bop\s+sepolia\b"),
    ),
    "43114": ChainSpec(
        chain_id="43114",
        name="avalanche",
        rpc_env_vars=("AVALANCHE_RPC_URL", "AVAX_RPC_URL"),
        explorer_hosts=("snowtrace.io", "www.snowtrace.io"),
        text_patterns=(r"\bavalanche\s+(c-chain|mainnet|chain|network)\b",),
    ),
}


@dataclass(frozen=True)
class AnchorClassification:
    value: str
    kind: str
    classification: str
    reason: str

    def to_payload(self) -> dict[str, str]:
        return {
            "classification": self.classification,
            "kind": self.kind,
            "reason": self.reason,
            "value": self.value,
        }


@dataclass(frozen=True)
class AnchorProvenance:
    value: str
    kind: str
    source: str
    trust: str

    @property
    def explicit_demo(self) -> bool:
        return self.trust == _PROVENANCE_EXPLICIT_DEMO

    @property
    def repo_only(self) -> bool:
        return self.trust in {
            _PROVENANCE_README,
            _PROVENANCE_REPO_SOURCE,
            _PROVENANCE_REPO_ARTIFACT,
        }

    def to_payload(self) -> dict[str, Any]:
        return {
            "explicit_demo": self.explicit_demo,
            "kind": self.kind,
            "repo_only": self.repo_only,
            "source": self.source,
            "trust": self.trust,
            "value": self.value,
        }


@dataclass(frozen=True)
class ChainHint:
    chain_id: str
    name: str
    source: str
    matched: str
    origin: str = ""
    trust: str = ""

    def to_payload(self) -> dict[str, str]:
        return {
            "chain_id": self.chain_id,
            "matched": self.matched,
            "name": self.name,
            "origin": self.origin,
            "source": self.source,
            "trust": self.trust,
        }


@dataclass(frozen=True)
class OnchainAnchors:
    addresses: tuple[str, ...]
    tx_hashes: tuple[str, ...]
    raw_addresses: tuple[str, ...] = ()
    raw_tx_hashes: tuple[str, ...] = ()
    ignored_addresses: tuple[AnchorClassification, ...] = ()
    ignored_tx_hashes: tuple[AnchorClassification, ...] = ()
    chain_hints: tuple[ChainHint, ...] = ()
    address_provenance: tuple[AnchorProvenance, ...] = ()
    tx_hash_provenance: tuple[AnchorProvenance, ...] = ()


@dataclass(frozen=True)
class ChainContext:
    spec: ChainSpec
    rpc_url: str | None
    etherscan: EtherscanClient

    @property
    def chain_id(self) -> str:
        return self.spec.chain_id

    @property
    def chain_name(self) -> str:
        return self.spec.name


@dataclass(frozen=True)
class TxCheck:
    tx_hash: str
    found: bool
    chain_id: str | None = None
    chain_name: str | None = None
    status: str | None = None
    to_address: str | None = None
    contract_address: str | None = None
    log_addresses: tuple[str, ...] = ()
    input_selector: str | None = None
    selector_matches: tuple[str, ...] = ()
    linked_addresses: tuple[str, ...] = ()
    error: str | None = None

    @property
    def successful(self) -> bool:
        return self.found and self.status in (None, "0x1", "1")

    def to_payload(self) -> dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "chain_name": self.chain_name,
            "contract_address": self.contract_address,
            "error": self.error,
            "found": self.found,
            "input_selector": self.input_selector,
            "linked_addresses": list(self.linked_addresses),
            "log_addresses": list(self.log_addresses[:20]),
            "selector_matches": list(self.selector_matches),
            "status": self.status,
            "to_address": self.to_address,
            "tx_hash": self.tx_hash,
        }


@dataclass(frozen=True)
class AddressCheck:
    address: str
    chain_id: str | None = None
    chain_name: str | None = None
    code_found: bool | None = None
    code_size_bytes: int | None = None
    verified_source: bool | None = None
    abi_available: bool | None = None
    abi_function_count: int = 0
    contract_name: str | None = None
    creator: str | None = None
    creation_tx_hash: str | None = None
    etherscan_error: str | None = None
    rpc_error: str | None = None
    function_selectors: dict[str, str] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        return {
            "abi_available": self.abi_available,
            "abi_function_count": self.abi_function_count,
            "address": self.address,
            "chain_id": self.chain_id,
            "chain_name": self.chain_name,
            "code_found": self.code_found,
            "code_size_bytes": self.code_size_bytes,
            "contract_name": self.contract_name,
            "creation_tx_hash": self.creation_tx_hash,
            "creator": self.creator,
            "etherscan_error": self.etherscan_error,
            "function_selectors": self.function_selectors,
            "rpc_error": self.rpc_error,
            "verified_source": self.verified_source,
        }


@dataclass(frozen=True)
class EtherscanContractInfo:
    address: str
    verified_source: bool | None
    abi_available: bool | None
    abi_function_count: int
    contract_name: str | None = None
    creator: str | None = None
    creation_tx_hash: str | None = None
    error: str | None = None
    function_selectors: dict[str, str] = field(default_factory=dict)


class OnchainGrounder:
    """Verify on-chain anchors with JSON-RPC plus optional Etherscan v2 metadata."""

    def __init__(
        self,
        *,
        rpc_url: str | None = None,
        etherscan_api_key: str | None = None,
        etherscan_api_url: str | None = None,
        chain_id: str | None = None,
        timeout_s: float = 8.0,
    ) -> None:
        self.default_chain_id = str(chain_id or _chain_id())
        self.etherscan_api_key = etherscan_api_key or os.environ.get("ETHERSCAN_API_KEY")
        self.etherscan_api_url = etherscan_api_url or _etherscan_api_url()
        self.rpc_url = rpc_url or _chain_rpc_url(self.default_chain_id) or _rpc_url()
        self.timeout_s = timeout_s
        self.etherscan = self._etherscan_for_chain(self.default_chain_id)

    @property
    def backbone_id(self) -> str:
        return "onchain:json-rpc+etherscan-v2"

    def ground(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        anchors = collect_onchain_anchors(submission, claim)
        if not anchors.addresses and not anchors.tx_hashes:
            ignored = bool(anchors.ignored_addresses or anchors.ignored_tx_hashes)
            reason = "no_candidate_onchain_anchor" if ignored else "no_onchain_anchor"
            detail = (
                "only placeholder/common on-chain anchors were found"
                if ignored
                else "no address or tx hash anchor found"
            )
            return self._inc(claim, anchors, reason, detail)

        contexts = self._chain_contexts(anchors)
        attempts: list[ClaimVerdict] = []
        candidate_chains = tuple(item.spec for item in contexts)
        for context in contexts:
            address_checks = self._address_checks(anchors.addresses, context)
            tx_checks = self._tx_checks(anchors, address_checks, context) if context.rpc_url else ()
            attempts.append(
                self._decide(
                    claim,
                    anchors,
                    context,
                    tx_checks,
                    address_checks,
                    candidate_chains=candidate_chains,
                )
            )
        return _strongest_verdict(attempts) if attempts else self._inc(
            claim,
            anchors,
            "no_chain_candidate",
            "no chain candidate could be selected for on-chain lookup",
        )

    def _chain_contexts(self, anchors: OnchainAnchors) -> tuple[ChainContext, ...]:
        hinted_ids = _dedupe([hint.chain_id for hint in anchors.chain_hints])
        candidate_ids = hinted_ids or (self.default_chain_id,)
        contexts: list[ChainContext] = []
        for chain_id in candidate_ids[:4]:
            spec = _chain_spec(chain_id)
            rpc_url = self.rpc_url if chain_id == self.default_chain_id else _chain_rpc_url(chain_id)
            contexts.append(
                ChainContext(
                    spec=spec,
                    rpc_url=rpc_url,
                    etherscan=self._etherscan_for_chain(chain_id),
                )
            )
        return tuple(contexts)

    def _etherscan_for_chain(self, chain_id: str) -> EtherscanClient:
        return EtherscanClient(
            api_key=self.etherscan_api_key,
            api_url=self.etherscan_api_url,
            chain_id=chain_id,
            timeout_s=self.timeout_s,
        )

    def _decide(
        self,
        claim: Claim,
        anchors: OnchainAnchors,
        context: ChainContext,
        tx_checks: tuple[TxCheck, ...],
        address_checks: tuple[AddressCheck, ...],
        *,
        candidate_chains: tuple[ChainSpec, ...] = (),
    ) -> ClaimVerdict:
        claim_addresses = set(_claim_bound_addresses(anchors))
        explicit_demo_txs = set(_explicit_demo_tx_hashes(anchors))
        claim_chain_ids = set(_claim_chain_ids(anchors))
        chain_matches_claim = context.chain_id in claim_chain_ids
        linked_success = [
            check
            for check in tx_checks
            if check.successful
            and check.tx_hash in explicit_demo_txs
            and chain_matches_claim
            and any(address in claim_addresses for address in check.linked_addresses)
        ]
        if linked_success:
            tx = linked_success[0]
            return self._verdict(
                claim,
                Verdict.SUP,
                EvidenceKind.TX_HASH,
                tx.tx_hash,
                "tx_invoked_contract",
                "demonstrated transaction exists and links to the claimed contract",
                anchors,
                context=context,
                candidate_chains=candidate_chains,
                tx_checks=tx_checks,
                address_checks=address_checks,
            )

        linked_failed = [
            check
            for check in tx_checks
            if check.found
            and check.tx_hash in explicit_demo_txs
            and chain_matches_claim
            and any(address in claim_addresses for address in check.linked_addresses)
        ]
        if linked_failed:
            return self._verdict(
                claim,
                Verdict.PART,
                EvidenceKind.TX_HASH,
                linked_failed[0].tx_hash,
                "linked_tx_failed",
                "transaction links to the claimed contract, but did not succeed",
                anchors,
                context=context,
                candidate_chains=candidate_chains,
                tx_checks=tx_checks,
                address_checks=address_checks,
            )

        found_without_address_anchor = [
            check
            for check in tx_checks
            if check.found
            and check.successful
            and check.tx_hash in explicit_demo_txs
            and chain_matches_claim
            and not claim_addresses
        ]
        if found_without_address_anchor:
            return self._inc(
                claim,
                anchors,
                "tx_found_no_contract_anchor",
                "transaction exists, but no candidate contract address anchor links it to the claim",
                context=context,
                candidate_chains=candidate_chains,
                tx_checks=tx_checks,
                address_checks=address_checks,
            )

        found_unlinked = [
            check
            for check in tx_checks
            if check.found and check.tx_hash in explicit_demo_txs and chain_matches_claim
        ]
        if found_unlinked:
            return self._inc(
                claim,
                anchors,
                "tx_found_unlinked",
                "transaction exists, but does not link to the claimed contract address",
                context=context,
                candidate_chains=candidate_chains,
                tx_checks=tx_checks,
                address_checks=address_checks,
            )

        contract_addresses = [
            check
            for check in _project_contract_checks(address_checks)
            if check.address in claim_addresses and chain_matches_claim
        ]
        if contract_addresses:
            reason = "verified_contract_no_demo_tx" if any(
                check.verified_source for check in contract_addresses
            ) else "contract_code_no_demo_tx"
            detail = "contract is deployed"
            if reason == "verified_contract_no_demo_tx":
                detail = "contract is deployed and source is verified, but no demo transaction links to it"
            else:
                detail = "contract bytecode exists, but no demo transaction links to it"
            return self._verdict(
                claim,
                Verdict.PART,
                EvidenceKind.ONCHAIN,
                contract_addresses[0].address,
                reason,
                detail,
                anchors,
                context=context,
                candidate_chains=candidate_chains,
                tx_checks=tx_checks,
                address_checks=address_checks,
            )

        found_claim_link_without_chain_match = any(
            check.found
            and check.tx_hash in explicit_demo_txs
            and any(address in claim_addresses for address in check.linked_addresses)
            for check in tx_checks
        )
        deployed_claim_address_without_chain_match = any(
            check.address in claim_addresses for check in _project_contract_checks(address_checks)
        )
        if found_claim_link_without_chain_match or deployed_claim_address_without_chain_match:
            return self._inc(
                claim,
                anchors,
                "chain_mismatch_or_ambiguous",
                (
                    "on-chain facts were found, but no trusted claim/demo chain hint matches "
                    "the checked chain"
                ),
                context=context,
                candidate_chains=candidate_chains,
                tx_checks=tx_checks,
                address_checks=address_checks,
            )

        if anchors.addresses or anchors.tx_hashes:
            untrusted_addresses = _untrusted_anchor_values(
                anchors.addresses,
                anchors.address_provenance,
                allowed_trust={
                    _PROVENANCE_EXPLICIT_DEMO,
                    _PROVENANCE_CLAIM,
                    _PROVENANCE_SUBMISSION,
                },
            )
            untrusted_txs = _untrusted_anchor_values(
                anchors.tx_hashes,
                anchors.tx_hash_provenance,
                allowed_trust={_PROVENANCE_EXPLICIT_DEMO},
            )
            if untrusted_addresses or untrusted_txs:
                return self._inc(
                    claim,
                    anchors,
                    "untrusted_anchor_provenance",
                    (
                        "on-chain anchors were found, but the contract/transaction link is "
                        "repo-only or is not an explicit demonstrated transaction; "
                        "submitter-controlled anchors cannot independently support the claim"
                    ),
                    context=context,
                    candidate_chains=candidate_chains,
                    tx_checks=tx_checks,
                    address_checks=address_checks,
                )

        if anchors.tx_hashes and context.rpc_url and tx_checks and any(check.error for check in tx_checks):
            return self._inc(
                claim,
                anchors,
                "tx_lookup_error",
                "transaction lookup failed; cannot treat missing results as CEM",
                context=context,
                candidate_chains=candidate_chains,
                tx_checks=tx_checks,
                address_checks=address_checks,
            )

        if anchors.addresses and context.rpc_url and all(
            check.code_found is False for check in address_checks
        ):
            return self._inc(
                claim,
                anchors,
                "no_contract_code_on_configured_chain",
                "address anchors have no contract bytecode on the configured chain; chain ambiguity prevents CEM",
                context=context,
                candidate_chains=candidate_chains,
                tx_checks=tx_checks,
                address_checks=address_checks,
            )

        if anchors.tx_hashes and context.rpc_url and tx_checks and all(not check.found for check in tx_checks):
            return self._inc(
                claim,
                anchors,
                "tx_not_found_on_configured_chain",
                "transaction hash anchors were not found on the configured chain; chain ambiguity prevents CEM",
                context=context,
                candidate_chains=candidate_chains,
                tx_checks=tx_checks,
                address_checks=address_checks,
            )

        if anchors.tx_hashes and not context.rpc_url:
            return self._inc(
                claim,
                anchors,
                "rpc_unavailable",
                "transaction anchors found, but no JSON-RPC endpoint is configured",
                context=context,
                candidate_chains=candidate_chains,
                address_checks=address_checks,
            )

        return self._inc(
            claim,
            anchors,
            "insufficient_onchain_evidence",
            "on-chain anchors were found, but configured evidence was insufficient",
            context=context,
            candidate_chains=candidate_chains,
            tx_checks=tx_checks,
            address_checks=address_checks,
        )

    def _tx_checks(
        self,
        anchors: OnchainAnchors,
        address_checks: tuple[AddressCheck, ...],
        context: ChainContext,
    ) -> tuple[TxCheck, ...]:
        return tuple(
            self._tx_check(tx_hash, anchors, address_checks, context) for tx_hash in anchors.tx_hashes
        )

    def _tx_check(
        self,
        tx_hash: str,
        anchors: OnchainAnchors,
        address_checks: tuple[AddressCheck, ...],
        context: ChainContext,
    ) -> TxCheck:
        tx_resp = self._rpc("eth_getTransactionByHash", [tx_hash], context)
        if tx_resp.get("error"):
            return TxCheck(
                tx_hash=tx_hash,
                found=False,
                chain_id=context.chain_id,
                chain_name=context.chain_name,
                error=str(tx_resp["error"]),
            )
        tx = tx_resp.get("result")
        if not isinstance(tx, dict):
            return TxCheck(
                tx_hash=tx_hash,
                found=False,
                chain_id=context.chain_id,
                chain_name=context.chain_name,
            )

        receipt_resp = self._rpc("eth_getTransactionReceipt", [tx_hash], context)
        if receipt_resp.get("error"):
            return TxCheck(
                tx_hash=tx_hash,
                found=True,
                chain_id=context.chain_id,
                chain_name=context.chain_name,
                error=str(receipt_resp["error"]),
            )
        receipt = receipt_resp.get("result") if isinstance(receipt_resp.get("result"), dict) else {}
        assert isinstance(receipt, dict)

        to_address = _normalize_address(tx.get("to"))
        contract_address = _normalize_address(receipt.get("contractAddress"))
        logs = receipt.get("logs") if isinstance(receipt.get("logs"), list) else []
        log_addresses = _dedupe(
            [
                address
                for log in logs
                if isinstance(log, dict)
                if (address := _normalize_address(log.get("address"))) is not None
            ]
        )
        input_selector = _input_selector(tx.get("input"))
        selector_matches = _selector_matches(input_selector, address_checks)
        linked = _linked_addresses(
            anchors.addresses,
            to_address=to_address,
            contract_address=contract_address,
            log_addresses=log_addresses,
        )
        return TxCheck(
            tx_hash=tx_hash,
            found=True,
            chain_id=context.chain_id,
            chain_name=context.chain_name,
            status=str(receipt.get("status")) if receipt.get("status") is not None else None,
            to_address=to_address,
            contract_address=contract_address,
            log_addresses=log_addresses,
            input_selector=input_selector,
            selector_matches=selector_matches,
            linked_addresses=linked,
        )

    def _address_checks(
        self,
        addresses: tuple[str, ...],
        context: ChainContext,
    ) -> tuple[AddressCheck, ...]:
        return tuple(self._address_check(address, context) for address in addresses)

    def _address_check(self, address: str, context: ChainContext) -> AddressCheck:
        code_found: bool | None = None
        code_size: int | None = None
        rpc_error: str | None = None
        if context.rpc_url:
            resp = self._rpc("eth_getCode", [address, "latest"], context)
            if resp.get("error"):
                rpc_error = str(resp["error"])
            else:
                code = str(resp.get("result") or "")
                code_found = bool(code and code != "0x")
                code_size = max((len(code.removeprefix("0x")) // 2), 0) if code_found else 0

        info = context.etherscan.contract_info(address)
        return AddressCheck(
            address=address,
            chain_id=context.chain_id,
            chain_name=context.chain_name,
            code_found=code_found,
            code_size_bytes=code_size,
            verified_source=info.verified_source,
            abi_available=info.abi_available,
            abi_function_count=info.abi_function_count,
            contract_name=info.contract_name,
            creator=info.creator,
            creation_tx_hash=info.creation_tx_hash,
            etherscan_error=info.error,
            rpc_error=rpc_error,
            function_selectors=info.function_selectors,
        )

    def _rpc(self, method: str, params: list[Any], context: ChainContext) -> dict[str, Any]:
        assert context.rpc_url is not None
        payload = json.dumps(
            {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        ).encode("utf-8")
        request = urllib.request.Request(
            context.rpc_url,
            data=payload,
            headers={"content-type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}
        return parsed if isinstance(parsed, dict) else {"error": "non-object JSON-RPC response"}

    def _verdict(
        self,
        claim: Claim,
        verdict: Verdict,
        evidence_kind: EvidenceKind,
        pointer: str,
        reason: str,
        detail: str,
        anchors: OnchainAnchors,
        *,
        context: ChainContext | None = None,
        candidate_chains: tuple[ChainSpec, ...] = (),
        tx_checks: tuple[TxCheck, ...] = (),
        address_checks: tuple[AddressCheck, ...] = (),
    ) -> ClaimVerdict:
        etherscan = context.etherscan if context is not None else self.etherscan
        return ClaimVerdict(
            claim_id=claim.id,
            verdict=verdict,
            rung="onchain",
            evidence=(
                Evidence(
                    kind=evidence_kind,
                    pointer=pointer,
                    detail=onchain_diagnostic_detail(
                        reason=reason,
                        detail=detail,
                        anchors=anchors,
                        verdict=verdict.value,
                        rpc_configured=bool(context.rpc_url if context is not None else self.rpc_url),
                        etherscan_configured=etherscan.configured,
                        etherscan_chain_id=etherscan.chain_id,
                        selected_chain=context.spec if context is not None else None,
                        candidate_chains=candidate_chains,
                        tx_checks=tx_checks,
                        address_checks=address_checks,
                    ),
                ),
            ),
            rationale=detail,
        )

    def _inc(
        self,
        claim: Claim,
        anchors: OnchainAnchors,
        reason: str,
        detail: str,
        *,
        context: ChainContext | None = None,
        candidate_chains: tuple[ChainSpec, ...] = (),
        tx_checks: tuple[TxCheck, ...] = (),
        address_checks: tuple[AddressCheck, ...] = (),
    ) -> ClaimVerdict:
        return self._verdict(
            claim,
            Verdict.INC,
            EvidenceKind.ONCHAIN,
            ",".join((*anchors.addresses, *anchors.tx_hashes)),
            reason,
            detail,
            anchors,
            context=context,
            candidate_chains=candidate_chains,
            tx_checks=tx_checks,
            address_checks=address_checks,
        )


class EtherscanClient:
    """Small Etherscan v2 client for verified source / ABI / creation metadata."""

    def __init__(
        self,
        *,
        api_key: str | None,
        api_url: str,
        chain_id: str,
        timeout_s: float,
    ) -> None:
        self.api_key = api_key
        self.api_url = api_url
        self.chain_id = chain_id
        self.timeout_s = timeout_s

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def contract_info(self, address: str) -> EtherscanContractInfo:
        if not self.configured:
            return EtherscanContractInfo(
                address=address,
                verified_source=None,
                abi_available=None,
                abi_function_count=0,
                error="etherscan_api_key_unavailable",
            )

        source = self._get_contract_source(address)
        creator = self._get_contract_creation(address)
        return EtherscanContractInfo(
            address=address,
            verified_source=source["verified_source"],
            abi_available=source["abi_available"],
            abi_function_count=source["abi_function_count"],
            contract_name=source["contract_name"],
            creator=creator.get("creator"),
            creation_tx_hash=creator.get("creation_tx_hash"),
            error=source.get("error") or creator.get("error"),
            function_selectors=source["function_selectors"],
        )

    def _get_contract_source(self, address: str) -> dict[str, Any]:
        response = self._api(
            module="contract",
            action="getsourcecode",
            address=address,
        )
        if response.get("error"):
            return _empty_source_info(error=str(response["error"]))
        result = response.get("result")
        if not isinstance(result, list) or not result:
            return _empty_source_info(error="etherscan source response missing result")
        first = result[0]
        if not isinstance(first, dict):
            return _empty_source_info(error="etherscan source result was not an object")

        source_code = str(first.get("SourceCode") or "")
        abi_text = str(first.get("ABI") or "")
        abi_available = abi_text not in ("", "Contract source code not verified")
        selectors = _function_selectors(abi_text) if abi_available else {}
        return {
            "abi_available": abi_available,
            "abi_function_count": len(selectors),
            "contract_name": str(first.get("ContractName") or "") or None,
            "error": None,
            "function_selectors": selectors,
            "verified_source": bool(source_code.strip()),
        }

    def _get_contract_creation(self, address: str) -> dict[str, str | None]:
        response = self._api(
            module="contract",
            action="getcontractcreation",
            contractaddresses=address,
        )
        if response.get("error"):
            return {"creator": None, "creation_tx_hash": None, "error": str(response["error"])}
        result = response.get("result")
        if not isinstance(result, list) or not result or not isinstance(result[0], dict):
            return {
                "creator": None,
                "creation_tx_hash": None,
                "error": "etherscan creation response missing result",
            }
        first = result[0]
        return {
            "creator": _normalize_address(first.get("contractCreator")),
            "creation_tx_hash": str(first.get("txHash") or "") or None,
            "error": None,
        }

    def _api(self, **params: str) -> dict[str, Any]:
        assert self.api_key is not None
        query = {
            "apikey": self.api_key,
            "chainid": self.chain_id,
            **params,
        }
        url = f"{self.api_url}?{urllib.parse.urlencode(query)}"
        request = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as resp:
                parsed = json.loads(resp.read().decode("utf-8"))
        except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}
        if not isinstance(parsed, dict):
            return {"error": "non-object Etherscan response"}
        if parsed.get("status") == "0":
            message = parsed.get("message") or "NOTOK"
            result = parsed.get("result")
            return {"error": f"{message}: {result}"}
        return parsed


def collect_onchain_anchors(submission: Submission, claim: Claim) -> OnchainAnchors:
    sources: list[tuple[str, str, str]] = [
        ("claim.dependency", _PROVENANCE_CLAIM, claim.dependency),
        ("claim.text", _PROVENANCE_CLAIM, claim.text),
        ("claim.demo_anchor", _PROVENANCE_EXPLICIT_DEMO, claim.demo_anchor or ""),
        ("submission.pitch", _PROVENANCE_SUBMISSION, submission.pitch),
        ("submission.readme", _PROVENANCE_README, submission.readme),
    ]
    for key, value in sorted(submission.meta.items()):
        if isinstance(value, str):
            trust = (
                _PROVENANCE_EXPLICIT_DEMO
                if key.lower() in _EXPLICIT_ONCHAIN_META_KEYS
                else _PROVENANCE_SUBMISSION
            )
            sources.append((f"submission.meta.{key}", trust, value))
    if submission.repo_path:
        sources.extend(_repo_text_sources(Path(submission.repo_path)))

    address_provenance = _anchor_provenance(sources, _ADDRESS_RE, kind="address")
    tx_hash_provenance = _anchor_provenance(sources, _TX_RE, kind="tx_hash")
    raw_addresses = _dedupe([item.value for item in address_provenance])
    raw_tx_hashes = _dedupe([item.value for item in tx_hash_provenance])
    address_classes = tuple(_classify_address(address) for address in raw_addresses)
    tx_classes = tuple(_classify_tx_hash(tx_hash) for tx_hash in raw_tx_hashes)
    return OnchainAnchors(
        addresses=tuple(
            item.value for item in address_classes if item.classification == _PROJECT_CANDIDATE
        ),
        tx_hashes=tuple(
            item.value for item in tx_classes if item.classification == _PROJECT_CANDIDATE
        ),
        raw_addresses=raw_addresses,
        raw_tx_hashes=raw_tx_hashes,
        ignored_addresses=tuple(
            item for item in address_classes if item.classification != _PROJECT_CANDIDATE
        ),
        ignored_tx_hashes=tuple(
            item for item in tx_classes if item.classification != _PROJECT_CANDIDATE
        ),
        chain_hints=_detect_chain_hints_from_sources(sources),
        address_provenance=address_provenance,
        tx_hash_provenance=tx_hash_provenance,
    )


def _anchor_provenance(
    sources: list[tuple[str, str, str]],
    pattern: re.Pattern[str],
    *,
    kind: str,
) -> tuple[AnchorProvenance, ...]:
    out: list[AnchorProvenance] = []
    seen: set[tuple[str, str, str]] = set()
    for source, trust, text in sources:
        for match in pattern.findall(text):
            value = match.lower()
            key = (value, source, trust)
            if key in seen:
                continue
            seen.add(key)
            out.append(AnchorProvenance(value=value, kind=kind, source=source, trust=trust))
    return tuple(out)


def _anchor_values_with_trust(
    values: tuple[str, ...],
    provenance: tuple[AnchorProvenance, ...],
    *,
    allowed_trust: set[str],
) -> tuple[str, ...]:
    return tuple(
        value
        for value in values
        if any(item.value == value and item.trust in allowed_trust for item in provenance)
    )


def _untrusted_anchor_values(
    values: tuple[str, ...],
    provenance: tuple[AnchorProvenance, ...],
    *,
    allowed_trust: set[str],
) -> tuple[str, ...]:
    trusted = set(_anchor_values_with_trust(values, provenance, allowed_trust=allowed_trust))
    return tuple(value for value in values if value not in trusted)


def _claim_bound_addresses(anchors: OnchainAnchors) -> tuple[str, ...]:
    return _anchor_values_with_trust(
        anchors.addresses,
        anchors.address_provenance,
        allowed_trust={
            _PROVENANCE_EXPLICIT_DEMO,
            _PROVENANCE_CLAIM,
            _PROVENANCE_SUBMISSION,
        },
    )


def _explicit_demo_tx_hashes(anchors: OnchainAnchors) -> tuple[str, ...]:
    return _anchor_values_with_trust(
        anchors.tx_hashes,
        anchors.tx_hash_provenance,
        allowed_trust={_PROVENANCE_EXPLICIT_DEMO},
    )


def _claim_chain_ids(anchors: OnchainAnchors) -> tuple[str, ...]:
    return _dedupe(
        [
            hint.chain_id
            for hint in anchors.chain_hints
            if hint.trust
            in {
                _PROVENANCE_EXPLICIT_DEMO,
                _PROVENANCE_CLAIM,
                _PROVENANCE_SUBMISSION,
            }
        ]
    )


def onchain_diagnostic_detail(
    *,
    reason: str,
    detail: str,
    anchors: OnchainAnchors,
    verdict: str,
    rpc_configured: bool = False,
    etherscan_configured: bool = False,
    etherscan_chain_id: str | None = None,
    selected_chain: ChainSpec | None = None,
    candidate_chains: tuple[ChainSpec, ...] = (),
    tx_checks: tuple[TxCheck, ...] = (),
    address_checks: tuple[AddressCheck, ...] = (),
) -> str:
    payload = {
        "address_checks": [check.to_payload() for check in address_checks],
        "address_provenance": [item.to_payload() for item in anchors.address_provenance[:50]],
        "addresses": list(anchors.addresses[:10]),
        "candidate_chain_ids": [chain.chain_id for chain in candidate_chains],
        "candidate_chain_names": [chain.name for chain in candidate_chains],
        "chain_hints": [hint.to_payload() for hint in anchors.chain_hints[:20]],
        "detail": detail,
        "etherscan_chain_id": etherscan_chain_id,
        "etherscan_configured": etherscan_configured,
        "ignored_addresses": [item.to_payload() for item in anchors.ignored_addresses[:20]],
        "ignored_tx_hashes": [item.to_payload() for item in anchors.ignored_tx_hashes[:20]],
        "claim_bound_addresses": list(_claim_bound_addresses(anchors)[:10]),
        "claim_chain_ids": list(_claim_chain_ids(anchors)[:10]),
        "explicit_demo_tx_hashes": list(_explicit_demo_tx_hashes(anchors)[:10]),
        "gaming_risk": bool(anchors.addresses or anchors.tx_hashes),
        "gaming_risk_note": (
            "anchor links are submitter-controlled; on-chain checks prove transaction/contract "
            "facts, not project ownership or semantic use"
            if anchors.addresses or anchors.tx_hashes
            else None
        ),
        "reason": reason,
        "raw_addresses": list((anchors.raw_addresses or anchors.addresses)[:20]),
        "raw_tx_hashes": list((anchors.raw_tx_hashes or anchors.tx_hashes)[:20]),
        "rpc_configured": rpc_configured,
        "selected_chain_id": selected_chain.chain_id if selected_chain else etherscan_chain_id,
        "selected_chain_name": selected_chain.name if selected_chain else None,
        "tx_checks": [check.to_payload() for check in tx_checks],
        "tx_hashes": list(anchors.tx_hashes[:10]),
        "tx_hash_provenance": [item.to_payload() for item in anchors.tx_hash_provenance[:50]],
        "verdict": verdict,
    }
    return ONCHAIN_DIAGNOSTIC_PREFIX + json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
    )


def parse_onchain_diagnostic_detail(detail: str | None) -> dict[str, Any] | None:
    if not detail or not detail.startswith(ONCHAIN_DIAGNOSTIC_PREFIX):
        return None
    try:
        parsed = json.loads(detail.removeprefix(ONCHAIN_DIAGNOSTIC_PREFIX))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _detect_chain_hints_from_sources(
    sources: list[tuple[str, str, str]],
) -> tuple[ChainHint, ...]:
    hints: list[ChainHint] = []
    seen: set[tuple[str, str, str, str, str]] = set()
    for origin, trust, text in sources:
        for hint in _detect_chain_hints(text, origin=origin, trust=trust):
            key = (hint.chain_id, hint.source, hint.matched, hint.origin, hint.trust)
            if key not in seen:
                seen.add(key)
                hints.append(hint)
    return tuple(hints)


def _detect_chain_hints(
    text: str,
    *,
    origin: str = "",
    trust: str = "",
) -> tuple[ChainHint, ...]:
    hints: list[ChainHint] = []
    seen: set[tuple[str, str, str, str, str]] = set()
    lower = text.lower()
    origin_key = origin.rsplit(".", 1)[-1].lower()

    if origin_key in {"chain_id", "chainid", "network_id"} and lower.strip().isdigit():
        chain_id = lower.strip()
        _append_chain_hint(
            hints,
            seen,
            _chain_spec(chain_id),
            "metadata_chain_id",
            chain_id,
            origin=origin,
            trust=trust,
        )
    if origin_key in {"chain", "chain_name", "network"}:
        normalized_name = lower.strip().replace("_", "-")
        for spec in _CHAIN_SPECS.values():
            if normalized_name == spec.name:
                _append_chain_hint(
                    hints,
                    seen,
                    spec,
                    "metadata_chain_name",
                    normalized_name,
                    origin=origin,
                    trust=trust,
                )

    for url in _URL_RE.findall(text):
        host = urllib.parse.urlparse(url).netloc.lower().removeprefix("www.")
        if not host:
            continue
        for spec in _CHAIN_SPECS.values():
            for explorer_host in spec.explorer_hosts:
                normalized = explorer_host.lower().removeprefix("www.")
                if host == normalized:
                    _append_chain_hint(
                        hints,
                        seen,
                        spec,
                        "explorer_host",
                        host,
                        origin=origin,
                        trust=trust,
                    )

    for spec in _CHAIN_SPECS.values():
        for pattern in spec.text_patterns:
            match = re.search(pattern, lower)
            if match:
                _append_chain_hint(
                    hints,
                    seen,
                    spec,
                    "text",
                    match.group(0),
                    origin=origin,
                    trust=trust,
                )

    for match in re.finditer(r"\bchain[-_\s]?id[\"'\s:=]+(\d{1,10})\b", lower):
        chain_id = match.group(1)
        _append_chain_hint(
            hints,
            seen,
            _chain_spec(chain_id),
            "chain_id",
            chain_id,
            origin=origin,
            trust=trust,
        )

    return tuple(hints)


def _append_chain_hint(
    hints: list[ChainHint],
    seen: set[tuple[str, str, str, str, str]],
    spec: ChainSpec,
    source: str,
    matched: str,
    *,
    origin: str = "",
    trust: str = "",
) -> None:
    key = (spec.chain_id, source, matched, origin, trust)
    if key in seen:
        return
    seen.add(key)
    hints.append(
        ChainHint(
            spec.chain_id,
            spec.name,
            source,
            matched,
            origin=origin,
            trust=trust,
        )
    )


def _classify_address(address: str) -> AnchorClassification:
    value = address.lower()
    hex_part = value.removeprefix("0x")
    if value in _PLACEHOLDER_ADDRESSES:
        return AnchorClassification(value, "address", _PLACEHOLDER, "known placeholder/test address")
    if value in _COMMON_PROTOCOL_ADDRESSES:
        return AnchorClassification(
            value,
            "address",
            _COMMON_PROTOCOL,
            _COMMON_PROTOCOL_ADDRESSES[value],
        )
    if _is_repeated_hex(hex_part):
        return AnchorClassification(value, "address", _PLACEHOLDER, "repeated hex address")
    if hex_part.startswith("0" * 30):
        return AnchorClassification(value, "address", _PLACEHOLDER, "mostly-zero address")
    if hex_part.startswith("deadbeef") or hex_part.endswith("dead"):
        return AnchorClassification(value, "address", _PLACEHOLDER, "dead/placeholder address")
    return AnchorClassification(value, "address", _PROJECT_CANDIDATE, "candidate project address")


def _classify_tx_hash(tx_hash: str) -> AnchorClassification:
    value = tx_hash.lower()
    hex_part = value.removeprefix("0x")
    if value in _EIP1967_SLOTS:
        return AnchorClassification(value, "tx_hash", _INVALID_TX_LIKE_HASH, "EIP-1967 slot")
    if _is_repeated_hex(hex_part) or _is_repeated_byte(hex_part):
        return AnchorClassification(value, "tx_hash", _PLACEHOLDER, "repeated placeholder hash")
    if _looks_ascii_encoded_hash(hex_part):
        return AnchorClassification(value, "tx_hash", _INVALID_TX_LIKE_HASH, "ASCII-like bytes")
    return AnchorClassification(value, "tx_hash", _PROJECT_CANDIDATE, "candidate transaction hash")


def _is_repeated_hex(hex_part: str) -> bool:
    return bool(hex_part) and len(set(hex_part)) == 1


def _is_repeated_byte(hex_part: str) -> bool:
    if len(hex_part) % 2:
        return False
    return len({hex_part[i : i + 2] for i in range(0, len(hex_part), 2)}) == 1


def _looks_ascii_encoded_hash(hex_part: str) -> bool:
    try:
        raw = bytes.fromhex(hex_part)
    except ValueError:
        return False
    stripped = raw.rstrip(b"\x00")
    if len(stripped) < 8:
        return False
    printable = sum(32 <= byte <= 126 for byte in stripped)
    return printable / len(stripped) >= 0.85


def _repo_text_sources(
    repo: Path,
    *,
    max_files: int = 200,
    max_artifact_files: int = 50,
    max_chars: int = 20000,
) -> list[tuple[str, str, str]]:
    if not repo.is_dir():
        return []
    source_out: list[tuple[str, str, str]] = []
    artifact_out: list[tuple[str, str, str]] = []
    hard_skip_dirs = _SKIP_DIRS - _ARTIFACT_DIRS
    for path in repository_files(repo, skip_dirs=hard_skip_dirs):
        rel = path.relative_to(repo)
        parts = set(rel.parts)
        if parts & hard_skip_dirs:
            continue
        is_artifact = bool(parts & _ARTIFACT_DIRS)
        if is_artifact and len(artifact_out) >= max_artifact_files:
            continue
        if not is_artifact and len(source_out) >= max_files:
            continue
        if path.suffix.lower() not in _TEXT_SUFFIXES and not path.name.lower().startswith("readme"):
            continue
        try:
            with path.open("rb") as f:
                raw = f.read(max_chars)
        except OSError:
            continue
        text = raw.decode("utf-8", errors="replace")
        if "\x00" not in text:
            item = (
                f"repo:{rel.as_posix()}",
                _PROVENANCE_REPO_ARTIFACT if is_artifact else _PROVENANCE_REPO_SOURCE,
                text,
            )
            (artifact_out if is_artifact else source_out).append(item)
    return [*source_out, *artifact_out]


def _linked_addresses(
    anchors: tuple[str, ...],
    *,
    to_address: str | None,
    contract_address: str | None,
    log_addresses: tuple[str, ...],
) -> tuple[str, ...]:
    tx_addresses = {address for address in (to_address, contract_address) if address}
    tx_addresses.update(log_addresses)
    return _dedupe([address for address in anchors if address.lower() in tx_addresses])


def _strongest_verdict(verdicts: list[ClaimVerdict]) -> ClaimVerdict:
    return max(verdicts, key=lambda item: _verdict_rank(item.verdict))


def _verdict_rank(verdict: Verdict) -> int:
    if verdict is Verdict.SUP:
        return 4
    if verdict is Verdict.PART:
        return 3
    if verdict is Verdict.CEM:
        return 2
    return 1


def _project_contract_checks(address_checks: tuple[AddressCheck, ...]) -> list[AddressCheck]:
    out: list[AddressCheck] = []
    for check in address_checks:
        if _is_common_verified_contract(check):
            continue
        if check.code_found is True or (check.code_found is None and check.verified_source):
            out.append(check)
    return out


def _is_common_verified_contract(check: AddressCheck) -> bool:
    name = (check.contract_name or "").strip().lower()
    return name in _COMMON_CONTRACT_NAMES


def _selector_matches(
    selector: str | None,
    address_checks: tuple[AddressCheck, ...],
) -> tuple[str, ...]:
    if not selector:
        return ()
    matches: list[str] = []
    for check in address_checks:
        for signature, candidate in check.function_selectors.items():
            if candidate == selector:
                matches.append(f"{check.address}:{signature}")
    return tuple(matches)


def _function_selectors(abi_text: str) -> dict[str, str]:
    try:
        abi = json.loads(abi_text)
    except json.JSONDecodeError:
        return {}
    if not isinstance(abi, list):
        return {}
    selectors: dict[str, str] = {}
    for item in abi:
        if not isinstance(item, dict) or item.get("type") != "function":
            continue
        name = item.get("name")
        inputs = item.get("inputs")
        if not isinstance(name, str) or not isinstance(inputs, list):
            continue
        types = [entry.get("type") for entry in inputs if isinstance(entry, dict)]
        if not all(isinstance(value, str) for value in types):
            continue
        signature = f"{name}({','.join(types)})"
        digest = _keccak_256(signature.encode("utf-8"))
        if digest is not None:
            selectors[signature] = "0x" + digest[:4].hex()
    return dict(sorted(selectors.items()))


def _keccak_256(data: bytes) -> bytes | None:
    try:
        from Crypto.Hash import keccak  # type: ignore[import-not-found]

        digest = keccak.new(digest_bits=256)
        digest.update(data)
        return digest.digest()
    except Exception:
        pass
    try:
        from eth_utils import keccak as eth_utils_keccak  # type: ignore[import-not-found]

        return eth_utils_keccak(data)
    except Exception:
        pass
    try:
        from web3 import Web3  # type: ignore[import-not-found]

        return bytes(Web3.keccak(data))
    except Exception:
        return None


def _input_selector(input_data: Any) -> str | None:
    if not isinstance(input_data, str):
        return None
    if not input_data.startswith("0x") or len(input_data) < 10:
        return None
    return input_data[:10].lower()


def _normalize_address(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    match = _ADDRESS_RE.fullmatch(value.strip())
    return match.group(0).lower() if match else None


def _empty_source_info(error: str) -> dict[str, Any]:
    return {
        "abi_available": None,
        "abi_function_count": 0,
        "contract_name": None,
        "error": error,
        "function_selectors": {},
        "verified_source": None,
    }


def _chain_spec(chain_id: str) -> ChainSpec:
    normalized = str(chain_id)
    return _CHAIN_SPECS.get(
        normalized,
        ChainSpec(
            chain_id=normalized,
            name=f"chain-{normalized}",
            rpc_env_vars=_generic_rpc_env_vars(normalized),
        ),
    )


def _chain_rpc_url(chain_id: str) -> str | None:
    spec = _chain_spec(chain_id)
    for env_var in (*spec.rpc_env_vars, *_generic_rpc_env_vars(spec.chain_id)):
        value = os.environ.get(env_var)
        if value:
            return value
    return None


def _generic_rpc_env_vars(chain_id: str) -> tuple[str, ...]:
    normalized = str(chain_id).upper()
    return (
        f"CHAIN_{normalized}_RPC_URL",
        f"RPC_URL_{normalized}",
        f"WEB3_RPC_URL_{normalized}",
    )


def _rpc_url() -> str | None:
    return (
        os.environ.get("ETH_RPC_URL")
        or os.environ.get("WEB3_PROVIDER_URI")
        or os.environ.get("WEB3_RPC_URL")
    )


def _etherscan_api_url() -> str:
    return os.environ.get("ETHERSCAN_API_URL") or os.environ.get(
        "ETHERSCAN_BASE_URL",
        _ETHERSCAN_API_URL,
    )


def _chain_id() -> str:
    return os.environ.get("ETHERSCAN_CHAIN_ID") or os.environ.get("CHAIN_ID") or "1"


def _dedupe(values: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = value.lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        out.append(normalized if normalized.startswith("0x") else value)
    return tuple(out)
