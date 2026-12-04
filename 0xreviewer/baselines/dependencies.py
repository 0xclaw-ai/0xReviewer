"""Canonical dependency candidates for non-executing baseline glue.

The real label table often stores human-readable clues ("Gemini API", "OpenAI + Supabase")
instead of importable package names. Static Python reachability needs import/module tokens, so
this module maps common clues to conservative candidate imports. If a clue cannot be normalized
and is not already an import-like token, callers should treat it as inconclusive rather than a
confident static absence.
"""

from __future__ import annotations

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class DependencyCandidateGroup:
    """One semantic dependency and its language-specific import aliases."""

    key: str
    matched_triggers: tuple[str, ...]
    python_candidates: tuple[str, ...]
    js_ts_candidates: tuple[str, ...]


_GROUP_RULES: tuple[
    tuple[str, tuple[str, ...], tuple[str, ...], tuple[str, ...]], ...
] = (
    (
        "gemini",
        ("gemini", "google genai", "google.generativeai", "google.genai"),
        ("google.generativeai", "google.genai"),
        ("@google/genai", "@google/generative-ai"),
    ),
    ("openai", ("openai", "gpt", "gpt-4", "gpt4"), ("openai",), ("openai",)),
    ("anthropic", ("anthropic", "claude"), ("anthropic",), ("@anthropic-ai/sdk",)),
    (
        "langchain",
        ("langchain",),
        ("langchain",),
        ("langchain", "@langchain/openai", "@langchain/core"),
    ),
    ("langgraph", ("langgraph",), ("langgraph",), ("@langchain/langgraph",)),
    ("crewai", ("crewai",), ("crewai",), ()),
    (
        "huggingface",
        ("hugging face", "hugging-face", "huggingface", "transformers"),
        ("transformers", "huggingface_hub"),
        ("@huggingface/inference",),
    ),
    ("tensorflow", ("tensorflow",), ("tensorflow",), ()),
    ("pytorch", ("pytorch", "torch"), ("torch",), ()),
    ("fastapi", ("fastapi",), ("fastapi",), ()),
    ("streamlit", ("streamlit",), ("streamlit",), ()),
    ("flask", ("flask",), ("flask",), ()),
    ("django", ("django",), ("django",), ()),
    ("supabase", ("supabase",), ("supabase",), ("@supabase/supabase-js", "supabase")),
    ("ethers", ("ethers",), ("ethers",), ("ethers",)),
    ("viem", ("viem",), ("viem",), ("viem",)),
    ("wagmi", ("wagmi",), ("wagmi",), ("wagmi",)),
    ("thirdweb", ("thirdweb",), ("thirdweb",), ("thirdweb",)),
    (
        "privy",
        ("privy",),
        ("@privy-io/react-auth", "@privy-io/server-auth"),
        ("@privy-io/react-auth", "@privy-io/server-auth"),
    ),
    (
        "walletconnect",
        ("walletconnect", "wallet connect"),
        ("@walletconnect/ethereum-provider", "@walletconnect/modal", "@reown/appkit"),
        ("@walletconnect/ethereum-provider", "@walletconnect/modal", "@reown/appkit"),
    ),
    (
        "rainbowkit",
        ("rainbowkit",),
        ("@rainbow-me/rainbowkit",),
        ("@rainbow-me/rainbowkit",),
    ),
    ("alchemy", ("alchemy",), ("alchemy-sdk",), ("alchemy-sdk",)),
    ("firebase", ("firebase",), ("firebase",), ("firebase",)),
    ("qdrant", ("qdrant",), ("qdrant_client",), ("@qdrant/js-client-rest",)),
    (
        "pinecone",
        ("pinecone",),
        ("pinecone",),
        ("@pinecone-database/pinecone",),
    ),
    ("chromadb", ("chromadb", "chroma"), ("chromadb",), ("chromadb",)),
    ("modal", ("modal",), ("modal",), ()),
    ("twilio", ("twilio",), ("twilio",), ("twilio",)),
    ("elevenlabs", ("elevenlabs", "eleven labs"), ("elevenlabs",), ("elevenlabs",)),
    (
        "twelvelabs",
        ("twelvelabs", "twelve labs"),
        ("twelvelabs",),
        ("twelvelabs-js",),
    ),
    ("whisper", ("whisper",), ("whisper", "openai"), ("openai",)),
    ("web3", ("web3",), ("web3",), ("web3",)),
)

_IMPORT_LIKE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")
_JS_PACKAGE_LIKE = re.compile(
    r"^(?:@[A-Za-z0-9_.-]+/)?[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*$"
)
_NEGATIVE_COVERAGE_STOPWORDS = {
    "a",
    "an",
    "and",
    "api",
    "apis",
    "claim",
    "claimed",
    "claims",
    "dependency",
    "dependencies",
    "integration",
    "integrations",
    "model",
    "models",
    "sdk",
    "sdks",
    "the",
    "use",
    "uses",
    "using",
    "via",
    "with",
}


def canonical_dependency_candidates(raw: str) -> tuple[str, ...]:
    """Return import-like candidates for a raw dependency clue."""
    text = raw.strip()
    lowered = text.lower()
    candidates: list[str] = []
    # Candidate-constrained callers may already hold an exact repository import
    # (for example ``langchain_core``). Preserve that fact before expanding human
    # aliases such as "LangChain"; otherwise the alias rule erases the exact match.
    if _IMPORT_LIKE.fullmatch(text) and text == text.lower():
        candidates.append(text)
    for _, triggers, python_candidates, _ in _GROUP_RULES:
        if any(trigger in lowered for trigger in triggers):
            candidates.extend(python_candidates)
    if candidates:
        return _dedupe(candidates)
    return ()


def canonical_js_dependency_candidates(raw: str) -> tuple[str, ...]:
    """Return package-like JS/TS candidates for a raw dependency clue."""
    text = raw.strip()
    lowered = text.lower()
    candidates: list[str] = []
    for _, triggers, _, js_ts_candidates in _GROUP_RULES:
        if any(trigger in lowered for trigger in triggers):
            candidates.extend(js_ts_candidates)
    if candidates:
        return _dedupe(candidates)
    if _JS_PACKAGE_LIKE.fullmatch(text):
        return (text,)
    return ()


def dependency_candidate_groups(raw: str) -> tuple[DependencyCandidateGroup, ...]:
    """Split a clue into semantic atoms while preserving cross-language aliases.

    The output is only a deterministic query plan. A group or alias is never evidence by
    itself; a grounder must still find an import/use path before it can support the atom.
    """
    text = raw.strip()
    lowered = text.lower()
    groups: list[DependencyCandidateGroup] = []
    for key, triggers, python_candidates, js_ts_candidates in _GROUP_RULES:
        matched = tuple(trigger for trigger in triggers if trigger in lowered)
        if not matched:
            continue
        groups.append(
            DependencyCandidateGroup(
                key=key,
                matched_triggers=matched,
                python_candidates=python_candidates,
                js_ts_candidates=js_ts_candidates,
            )
        )
    if groups:
        return tuple(groups)

    python_candidates = (text,) if _IMPORT_LIKE.fullmatch(text) and text == lowered else ()
    js_ts_candidates = (text,) if _JS_PACKAGE_LIKE.fullmatch(text) else ()
    if not python_candidates and not js_ts_candidates:
        return ()
    return (
        DependencyCandidateGroup(
            key=lowered,
            matched_triggers=(text,),
            python_candidates=python_candidates,
            js_ts_candidates=js_ts_candidates,
        ),
    )


def dependency_groups_cover_clue(
    raw: str,
    groups: tuple[DependencyCandidateGroup, ...],
) -> bool:
    """Whether every meaningful clue token was mapped before allowing negative evidence.

    This deliberately under-approximates coverage. Unknown named components may coexist with a
    recognized but absent SDK in a composite claim, so they must block a project-level CEM.
    """
    remainder = raw.lower()
    matched = sorted(
        {trigger for group in groups for trigger in group.matched_triggers},
        key=len,
        reverse=True,
    )
    for trigger in matched:
        remainder = remainder.replace(trigger, " ")
    tokens = re.findall(r"[a-z0-9@._-]+", remainder)
    meaningful = [token for token in tokens if token not in _NEGATIVE_COVERAGE_STOPWORDS]
    return not meaningful


def _dedupe(values: list[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen:
            continue
        out.append(value)
        seen.add(value)
    return tuple(out)
