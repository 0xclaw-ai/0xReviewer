"""Tests for LLM-planned but deterministically accepted repository evidence."""

from __future__ import annotations

from importlib import import_module

_evidence_survey = import_module("0xreviewer.baselines.evidence_survey")
_schema = import_module("0xreviewer.schema")

EvidenceSurveyBaseline = _evidence_survey.EvidenceSurveyBaseline
FakeBackend = import_module("0xreviewer.harness.backends").FakeBackend
Claim = _schema.Claim
ClaimType = _schema.ClaimType
ClaimVerdict = _schema.ClaimVerdict
Submission = _schema.Submission
Verdict = _schema.Verdict


class _InconclusiveRouter:
    def judge(self, submission: Submission, claim: Claim) -> ClaimVerdict:
        del submission
        return ClaimVerdict(claim_id=claim.id, verdict=Verdict.INC)


def _submission(tmp_path, dependency: str, *, source: str) -> Submission:
    (tmp_path / "main.py").write_text(source, encoding="utf-8")
    claim = Claim(
        id="claim-0",
        type=ClaimType.SDK,
        dependency=dependency,
        text=f"The application invokes {dependency} on its demonstrated path.",
    )
    return Submission(
        id="submission-0",
        repo_path=str(tmp_path),
        claims=(claim,),
        meta={"entry_points": ["main.py"]},
    )


def _judge(response: str) -> EvidenceSurveyBaseline:
    return EvidenceSurveyBaseline(
        FakeBackend(lambda _prompt: response),
        router=_InconclusiveRouter(),
    )


def test_validated_invocation_on_entry_path_supports_atomic_claim(tmp_path) -> None:
    submission = _submission(
        tmp_path,
        "OpenAI",
        source=(
            "from openai import OpenAI\n\n"
            "client = OpenAI()\n"
            "result = client.responses.create(model='gpt-4.1-mini', input='hello')\n"
        ),
    )
    response = '{"atoms":[{"name":"OpenAI API","aliases":["openai","OpenAI"]}]}'

    verdict = _judge(response).judge(submission, submission.claims[0])

    assert verdict.verdict is Verdict.SUP
    assert '"level": "path_invoked"' in (verdict.evidence[-1].detail or "")


def test_composite_claim_is_partial_when_only_one_atom_is_found(tmp_path) -> None:
    submission = _submission(
        tmp_path,
        "OpenAI + Twilio",
        source="from openai import OpenAI\nclient = OpenAI()\n",
    )
    response = (
        '{"atoms":['
        '{"name":"OpenAI","aliases":["openai","OpenAI"]},'
        '{"name":"Twilio","aliases":["twilio","Twilio"]}'
        "]}"
    )

    verdict = _judge(response).judge(submission, submission.claims[0])

    assert verdict.verdict is Verdict.PART


def test_hallucinated_alias_cannot_create_evidence(tmp_path) -> None:
    submission = _submission(tmp_path, "OpenAI", source="print('hello')\n")
    response = '{"atoms":[{"name":"OpenAI","aliases":["openai","OpenAI"]}]}'

    verdict = _judge(response).judge(submission, submission.claims[0])

    assert verdict.verdict is Verdict.INC


def test_test_only_invocation_is_not_application_path_support(tmp_path) -> None:
    submission = _submission(tmp_path, "OpenAI", source="print('application')\n")
    tests = tmp_path / "tests"
    tests.mkdir()
    (tests / "test_provider.py").write_text(
        "from openai import OpenAI\nclient = OpenAI()\n",
        encoding="utf-8",
    )
    response = '{"atoms":[{"name":"OpenAI","aliases":["openai","OpenAI"]}]}'

    verdict = _judge(response).judge(submission, submission.claims[0])

    assert verdict.verdict is Verdict.PART


def test_per_atom_repository_context_refines_an_inaccurate_alias(tmp_path) -> None:
    (tmp_path / "main.js").write_text(
        "const promptSession = await self.ai.languageModel.create();\n",
        encoding="utf-8",
    )
    claim = Claim(
        id="claim-0",
        type=ClaimType.SDK,
        dependency="Chrome built-in Prompt API",
        text="The extension invokes the Chrome built-in Prompt API.",
    )
    submission = Submission(
        id="submission-0",
        repo_path=str(tmp_path),
        claims=(claim,),
        meta={"entry_points": ["main.js"]},
    )
    prompts: list[str] = []

    def script(prompt: str) -> str:
        prompts.append(prompt)
        if "query-refinement component" in prompt:
            assert "self.ai.languageModel" in prompt
            return (
                '{"atoms":[{"name":"Chrome Prompt API",'
                '"aliases":["self.ai.languageModel"]}]}'
            )
        return (
            '{"atoms":[{"name":"Chrome Prompt API",'
            '"aliases":["window.ai"]}]}'
        )

    judge = EvidenceSurveyBaseline(
        FakeBackend(script),
        router=_InconclusiveRouter(),
    )

    verdict = judge.judge(submission, claim)

    assert verdict.verdict is Verdict.SUP
    assert len(prompts) == 2


def test_weighted_coverage_accepts_invocation_plus_literal_presence(tmp_path) -> None:
    submission = _submission(
        tmp_path,
        "OpenAI + Twilio",
        source=(
            "from openai import OpenAI\n"
            "client = OpenAI()\n"
            "TWILIO_ACCOUNT_SID = 'configured-elsewhere'\n"
        ),
    )
    response = (
        '{"atoms":['
        '{"name":"OpenAI","aliases":["openai","OpenAI"]},'
        '{"name":"Twilio","aliases":["TWILIO_ACCOUNT_SID"]}'
        "]}"
    )

    verdict = _judge(response).judge(submission, submission.claims[0])

    assert verdict.verdict is Verdict.SUP


def test_claim_linked_mock_output_is_a_deterministic_cem(tmp_path) -> None:
    (tmp_path / "main.js").write_text(
        "class PolymarketService {\n"
        "  async getMarkets() {\n"
        "    // Mock data for now - replace with real Polymarket API calls\n"
        "    const mockMarkets = [{ id: 'fixed' }];\n"
        "    return mockMarkets;\n"
        "  }\n"
        "}\n"
        "const service = new PolymarketService();\n"
        "service.getMarkets();\n",
        encoding="utf-8",
    )
    claim = Claim(
        id="claim-0",
        type=ClaimType.SDK,
        dependency="Polymarket",
        text="The application invokes live Polymarket market data.",
    )
    submission = Submission(
        id="submission-0",
        repo_path=str(tmp_path),
        claims=(claim,),
        meta={"entry_points": ["main.js"]},
    )
    response = (
        '{"atoms":[{"name":"Polymarket market data",'
        '"aliases":["PolymarketService"]}]}'
    )

    verdict = _judge(response).judge(submission, claim)

    assert verdict.verdict is Verdict.CEM
    assert "mock_or_hardcoded_output" in (verdict.evidence[-1].detail or "")


def test_tsconfig_path_alias_keeps_claim_linked_mock_reachable(tmp_path) -> None:
    (tmp_path / "tsconfig.json").write_text(
        '{"compilerOptions":{"paths":{"@/*":["./src/*"]}}}',
        encoding="utf-8",
    )
    route = tmp_path / "src" / "app" / "api" / "markets" / "route.ts"
    route.parent.mkdir(parents=True)
    route.write_text(
        "import { marketService } from '@/lib/market'\n"
        "export async function GET() { return marketService.getMarkets(); }\n",
        encoding="utf-8",
    )
    library = tmp_path / "src" / "lib" / "market.ts"
    library.parent.mkdir(parents=True)
    library.write_text(
        "class PolymarketService {\n"
        "  getMarkets() {\n"
        "    // Mock data for now - replace with real Polymarket API calls\n"
        "    return [{ id: 'fixed' }];\n"
        "  }\n"
        "}\n"
        "export const marketService = new PolymarketService();\n",
        encoding="utf-8",
    )
    claim = Claim(
        id="claim-0",
        type=ClaimType.SDK,
        dependency="Polymarket",
        text="The application invokes live Polymarket market data.",
    )
    submission = Submission(id="submission-0", repo_path=str(tmp_path), claims=(claim,))
    response = (
        '{"atoms":[{"name":"Polymarket market data",'
        '"aliases":["PolymarketService"]}]}'
    )

    verdict = _judge(response).judge(submission, claim)

    assert verdict.verdict is Verdict.CEM
    assert "src/lib/market.ts" in (verdict.evidence[-1].detail or "")


def test_explicitly_unwired_composite_component_forces_partial(tmp_path) -> None:
    submission = _submission(
        tmp_path,
        "OpenAI + CrewAI",
        source=(
            "from openai import OpenAI\n"
            "from crewai import Agent\n"
            "client = OpenAI()\n"
            "agent = Agent(role='reviewer')\n"
        ),
    )
    (tmp_path / "README.md").write_text(
        "OpenAI is active. CrewAI was part of the design but was not wired.\n",
        encoding="utf-8",
    )
    response = (
        '{"atoms":['
        '{"name":"OpenAI","aliases":["openai","OpenAI"]},'
        '{"name":"CrewAI","aliases":["crewai","Agent"]}'
        "]}"
    )

    verdict = _judge(response).judge(submission, submission.claims[0])

    assert verdict.verdict is Verdict.PART
    assert "explicit_incomplete_component" in (verdict.evidence[-1].detail or "")


def test_unrelated_nearby_incomplete_feature_does_not_force_partial(tmp_path) -> None:
    submission = _submission(
        tmp_path,
        "OpenAI",
        source="from openai import OpenAI\nclient = OpenAI()\n",
    )
    (tmp_path / "README.md").write_text(
        "OpenAI is active.\nAn unrelated cache feature is not implemented.\n",
        encoding="utf-8",
    )
    response = '{"atoms":[{"name":"OpenAI","aliases":["openai","OpenAI"]}]}'

    verdict = _judge(response).judge(submission, submission.claims[0])

    assert verdict.verdict is Verdict.SUP


def test_nonproduction_only_component_forces_partial(tmp_path) -> None:
    submission = _submission(
        tmp_path,
        "OpenAI + Modal",
        source="from openai import OpenAI\nclient = OpenAI()\n",
    )
    (tmp_path / "seed.py").write_text(
        "import modal\napp = modal.App('forum-example')\n",
        encoding="utf-8",
    )
    response = (
        '{"atoms":['
        '{"name":"OpenAI","aliases":["openai","OpenAI"]},'
        '{"name":"Modal","aliases":["modal"]}'
        "]}"
    )

    verdict = _judge(response).judge(submission, submission.claims[0])

    assert verdict.verdict is Verdict.PART
