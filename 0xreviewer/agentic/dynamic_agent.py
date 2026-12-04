"""OpenAI SandboxAgent discovery inside an E2B workspace.

The model may experiment freely in this first sandbox.  Its output is an untrusted
structured recipe; no observation made here can directly decide a verdict.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
import json
import os
import time
from typing import Any, Protocol
from urllib.parse import urlparse

from .report import redact_sensitive_text
from .dynamic_models import (
    AgentExplorationRecord,
    CompiledDynamicRecipe,
    DynamicVerificationProposal,
    DynamicWorkspace,
    ExplorationRecipeCheck,
)
from .dynamic_workspace import DynamicRecipeCompileError, compile_dynamic_proposal
from .pristine_replay import _dummy_value, _install_command, _matching
from ..eg.dynamic import DynamicEntry, dynamic_trace_shell_command, parse_dynamic_trace_output


StageEvent = Callable[[str, str, float, str | None], None]


class DynamicProposalExplorer(Protocol):
    def explore(
        self,
        workspace: DynamicWorkspace,
        *,
        model_id: str,
        timeout_s: int,
        on_event: StageEvent | None = None,
        feedback: str | None = None,
    ) -> AgentExplorationRecord: ...


class E2BSandboxAgentExplorer:
    """Run one autonomous Agents SDK loop with E2B-backed shell and filesystem tools."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/") if base_url else None
        self.api_key = api_key

    def explore(
        self,
        workspace: DynamicWorkspace,
        *,
        model_id: str,
        timeout_s: int,
        on_event: StageEvent | None = None,
        feedback: str | None = None,
    ) -> AgentExplorationRecord:
        awaitable = self._explore_async(
            workspace,
            model_id=model_id,
            timeout_s=timeout_s,
            on_event=on_event,
            feedback=feedback,
        )
        if os.name != "nt":
            return asyncio.run(awaitable)

        # asyncio.run() waits for the default executor to drain. On Windows, a cancelled
        # E2B transport operation can keep that executor alive beyond the experiment budget.
        # The caller runs this explorer in a killable child process, so close the loop without
        # an unbounded executor wait and return the structured failure/record to the parent.
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(awaitable)
        finally:
            executor = getattr(loop, "_default_executor", None)
            if executor is not None:
                executor.shutdown(wait=False, cancel_futures=True)
            loop.close()
            asyncio.set_event_loop(None)

    async def _explore_async(
        self,
        workspace: DynamicWorkspace,
        *,
        model_id: str,
        timeout_s: int,
        on_event: StageEvent | None,
        feedback: str | None,
    ) -> AgentExplorationRecord:
        started = time.monotonic()
        deadline = started + timeout_s
        session = None
        custom_client = None
        sandbox_id = None
        events: list[dict[str, Any]] = []
        checks: list[ExplorationRecipeCheck] = []
        try:
            (
                ModelSettings,
                Runner,
                RunConfig,
                SandboxAgent,
                SandboxRunConfig,
                Manifest,
                Filesystem,
                Shell,
                Dir,
                File,
                GitRepo,
                E2BSandboxClient,
                E2BSandboxClientOptions,
                E2BSandboxType,
                OpenAIChatCompletionsModel,
                AsyncOpenAI,
                function_tool,
            ) = _agents_sdk()
            manifest_entries: dict[str, Any] = {
                "task": Dir(
                    children={
                        "workspace.json": File(
                            content=workspace.model_dump_json(indent=2).encode("utf-8")
                        ),
                        "instructions.md": File(content=_TASK_FILE.encode("utf-8")),
                        "proposal_schema.json": File(
                            content=json.dumps(
                                DynamicVerificationProposal.model_json_schema(),
                                ensure_ascii=False,
                                indent=2,
                            ).encode("utf-8")
                        ),
                    }
                ),
                "output": Dir(),
            }
            for repository in workspace.repositories:
                manifest_entries[f"repos/repo-{repository.repo_index}"] = GitRepo(
                    repo=_github_slug(repository.canonical_url),
                    ref=repository.commit_sha,
                )
            manifest = Manifest(entries=manifest_entries)
            client = E2BSandboxClient()
            create_started = time.monotonic()
            session = await _before_deadline(
                client.create(
                    manifest=manifest,
                    options=E2BSandboxClientOptions(
                        sandbox_type=E2BSandboxType.E2B,
                        timeout=timeout_s,
                        allow_internet_access=True,
                        pause_on_exit=False,
                    ),
                ),
                deadline,
            )
            if hasattr(session, "start"):
                await _before_deadline(session.start(), deadline)
            sandbox_id = _sandbox_id(session)
            _emit(
                on_event,
                "agent_sandbox_create",
                "completed",
                time.monotonic() - create_started,
                sandbox_id,
            )
            agent_model, custom_client = _openai_compatible_model(
                model_id=model_id,
                base_url=self.base_url,
                api_key=self.api_key,
                model_class=OpenAIChatCompletionsModel,
                client_class=AsyncOpenAI,
            )
            compatible_tools = (
                _compatible_sandbox_tools(session, function_tool, on_event)
                if self.base_url
                else []
            )
            agent = SandboxAgent(
                name="0xReviewer Dynamic Verification Explorer",
                model=agent_model,
                instructions=_AGENT_INSTRUCTIONS,
                tools=compatible_tools,
                capabilities=[] if self.base_url else [Filesystem(), Shell()],
                model_settings=ModelSettings(
                    tool_choice="auto" if self.base_url else "required"
                ),
                output_type=None if self.base_url else DynamicVerificationProposal,
            )
            run_started = time.monotonic()
            run_config = RunConfig(
                sandbox=SandboxRunConfig(session=session),
                tracing_disabled=True,
                workflow_name=f"0xReviewer dynamic discovery {workspace.submission_id}",
            )
            initial_request = (
                "Read task/instructions.md and task/workspace.json. Inspect every supplied "
                "repository, run real diagnostic commands, recover from errors, and return "
                "the smallest valid verification recipes for the compiler-owned targets."
            )
            if feedback:
                initial_request += (
                    "\n\nA previous pristine replay rejected the prior recipe. Treat this as "
                    "diagnostic input, inspect the project again, and find a different real "
                    "project-authored action:\n" + feedback[:12_000]
                )
            result = await _before_deadline(
                Runner.run(
                    agent,
                    initial_request,
                    max_turns=40,
                    run_config=run_config,
                ),
                deadline,
            )
            _emit(
                on_event,
                "agent_exploration",
                "completed",
                time.monotonic() - run_started,
                None,
            )
            events.extend(_result_events(result))
            proposal = None
            accepted_compiled: tuple[CompiledDynamicRecipe, ...] = ()
            for proposal_attempt in range(1, 6):
                try:
                    candidate = _proposal_from_output(result.final_output)
                    compiled = compile_dynamic_proposal(candidate, workspace)
                except (ValueError, DynamicRecipeCompileError) as exc:
                    if proposal_attempt >= 5:
                        raise ValueError(
                            f"agent produced no compiler-valid proposal after {proposal_attempt} attempts: {exc}"
                        ) from exc
                    _emit(
                        on_event,
                        "proposal_validation",
                        "retrying",
                        0.0,
                        str(exc)[:4000],
                    )
                    repair_input = result.to_input_list()
                    repair_input.append(
                        {
                            "role": "user",
                            "content": (
                                "Your final proposal failed trusted Pydantic validation:\n"
                                f"{str(exc)[:4000]}\n\n"
                                "Read task/proposal_schema.json again and return a corrected raw "
                                "JSON object only. Preserve verified repo indices, commits, paths, "
                                "packages and imports. In particular, every python_call action "
                                "must include its callable field. entry must be a project-authored "
                                "indexed Python file, never an installed dependency module. "
                                "Do not return a verdict.\n\nTrusted compiler context:\n"
                                + _proposal_repair_context(workspace)
                            ),
                        }
                    )
                    result = await _before_deadline(
                        Runner.run(
                            agent,
                            repair_input,
                            max_turns=12,
                            run_config=run_config,
                        ),
                        deadline,
                    )
                    events.extend(_result_events(result))
                    continue

                attempt_checks = await _check_exploration_proposal(
                    session,
                    compiled,
                    attempt=proposal_attempt,
                    timeout_s=min(150, max(30, timeout_s // 3)),
                    deadline=deadline,
                    on_event=on_event,
                )
                checks.extend(attempt_checks)
                failed_checks = tuple(item for item in attempt_checks if not item.call_observed)
                if not failed_checks:
                    proposal = candidate
                    accepted_compiled = compiled
                    break
                if proposal_attempt >= 5:
                    detail = _exploration_failure_feedback(failed_checks)
                    raise ValueError(
                        "agent never produced a recipe whose deterministic exploration trace "
                        f"observed every target call: {detail}"
                    )
                detail = _exploration_failure_feedback(failed_checks)
                _emit(on_event, "exploration_trace", "retrying", 0.0, detail)
                repair_input = result.to_input_list()
                repair_input.append(
                    {
                        "role": "user",
                        "content": (
                            "The trusted exploration tracer rejected your proposal because it "
                            "did not observe the target dependency call. A successful import is "
                            "not enough. Continue using the same sandbox terminal, inspect the "
                            "failure, and propose a project-authored action that actually reaches "
                            "the target call. Do not create a harness or edit the recipe schema.\n\n"
                            + detail
                        ),
                    }
                )
                result = await _before_deadline(
                    Runner.run(
                        agent,
                        repair_input,
                        max_turns=16,
                        run_config=run_config,
                    ),
                    deadline,
                )
                events.extend(_result_events(result))
            if proposal is None:
                raise ValueError("agent produced no exploration-verified proposal")
            for event in events:
                _emit(
                    on_event,
                    "agent_tool",
                    "recorded",
                    0.0,
                    json.dumps(event, ensure_ascii=False, default=str)[:20_000],
                )
            diff = (
                await _before_deadline(_workspace_diff(session, workspace), deadline)
                if _seconds_left(deadline) > 1
                else ""
            )
            return AgentExplorationRecord(
                status="completed",
                model_id=model_id,
                sandbox_id=sandbox_id,
                duration_s=time.monotonic() - started,
                proposal=proposal,
                checks=tuple(checks),
                events=tuple(events),
                diff=diff,
                detail=(
                    "exploration tracer observed every proposed dependency call; "
                    f"{len(accepted_compiled)} recipe(s) still require pristine replay"
                ),
            )
        except Exception as exc:  # live SDK/provider errors vary
            _emit(
                on_event,
                "agent_exploration",
                "failed",
                time.monotonic() - started,
                f"{type(exc).__name__}: {exc}",
            )
            return AgentExplorationRecord(
                status="failed",
                model_id=model_id,
                sandbox_id=sandbox_id,
                duration_s=time.monotonic() - started,
                checks=tuple(checks),
                events=tuple(events),
                detail=f"{type(exc).__name__}: {exc}",
            )
        finally:
            if session is not None:
                try:
                    await asyncio.wait_for(session.shutdown(), timeout=10)
                except Exception:
                    pass
            if custom_client is not None:
                try:
                    await asyncio.wait_for(custom_client.close(), timeout=5)
                except Exception:
                    pass


async def _before_deadline(awaitable: Any, deadline: float) -> Any:
    remaining = _seconds_left(deadline)
    if remaining <= 0:
        if hasattr(awaitable, "close"):
            awaitable.close()
        raise TimeoutError("agent exploration exhausted its host-side deadline")
    try:
        return await asyncio.wait_for(awaitable, timeout=remaining)
    except asyncio.TimeoutError as exc:
        raise TimeoutError("agent exploration exhausted its host-side deadline") from exc


def _seconds_left(deadline: float) -> float:
    return max(0.0, deadline - time.monotonic())


def _operation_timeout(timeout_s: int, deadline: float | None) -> int:
    if deadline is None:
        return timeout_s
    remaining = int(_seconds_left(deadline))
    if remaining <= 0:
        raise TimeoutError("agent exploration exhausted its host-side deadline")
    return max(1, min(timeout_s, remaining))


async def _check_exploration_proposal(
    session: Any,
    compiled: tuple[CompiledDynamicRecipe, ...],
    *,
    attempt: int,
    timeout_s: int,
    deadline: float | None = None,
    on_event: StageEvent | None,
) -> tuple[ExplorationRecipeCheck, ...]:
    """Replay compiler-generated actions in the mutable discovery sandbox.

    These checks can reject a weak proposal but can never support a verdict. The exact same
    compiled recipe must still run in a fresh pristine sandbox after discovery.
    """

    checks: list[ExplorationRecipeCheck] = []
    for item in compiled:
        recipe = item.recipe
        # Agents SDK manifests are mounted at /workspace. Keep this absolute: the tracer adds
        # repo_path to sys.path and then chdirs into workdir, so a relative path would silently
        # retarget sys.path to <repo>/repos/repo-N and break project-package imports.
        repo_path = f"/workspace/repos/repo-{recipe.repo_index}"
        install_started = time.monotonic()
        try:
            install_call = session.exec(
                "bash",
                "-lc",
                _install_command(item, repo_path),
                shell=False,
                timeout=_operation_timeout(timeout_s, deadline),
            )
            install = (
                await _before_deadline(install_call, deadline)
                if deadline is not None
                else await install_call
            )
        except Exception as exc:
            check = ExplorationRecipeCheck(
                attempt=attempt,
                claim_id=recipe.claim_id,
                plan_hash=item.plan_hash,
                repo_index=recipe.repo_index,
                import_name=recipe.import_name,
                status="setup_failed",
                stderr=f"{type(exc).__name__}: {exc}"[-8000:],
            )
            checks.append(check)
            _emit(
                on_event,
                "exploration_trace_setup",
                "failed",
                time.monotonic() - install_started,
                _check_event_detail(check),
            )
            continue
        install_exit = getattr(install, "exit_code", None)
        if install_exit not in (None, 0):
            check = ExplorationRecipeCheck(
                attempt=attempt,
                claim_id=recipe.claim_id,
                plan_hash=item.plan_hash,
                repo_index=recipe.repo_index,
                import_name=recipe.import_name,
                status="setup_failed",
                exit_code=install_exit,
                stdout=_decode(getattr(install, "stdout", b""))[-8000:],
                stderr=_decode(getattr(install, "stderr", b""))[-8000:],
            )
            checks.append(check)
            _emit(
                on_event,
                "exploration_trace_setup",
                "failed",
                time.monotonic() - install_started,
                _check_event_detail(check),
            )
            continue

        action = recipe.action.model_dump(mode="json")
        action["type"] = recipe.action.type.value
        env = {
            required.name: _dummy_value(required.kind, name=required.name)
            for required in recipe.setup.required_env
        }
        command = dynamic_trace_shell_command(
            repo_path=repo_path,
            entry=recipe.action.entry,
            dependencies=(recipe.import_name,),
            module=recipe.action.module,
            action=action,
            workdir=recipe.workdir,
            env=env,
        )
        trace_started = time.monotonic()
        try:
            trace_call = session.exec(
                "bash",
                "-lc",
                command,
                shell=False,
                timeout=_operation_timeout(timeout_s, deadline),
            )
            result = (
                await _before_deadline(trace_call, deadline)
                if deadline is not None
                else await trace_call
            )
            exit_code = getattr(result, "exit_code", None)
            stdout = _decode(getattr(result, "stdout", b""))
            stderr = _decode(getattr(result, "stderr", b""))
            trace = parse_dynamic_trace_output(
                entry=DynamicEntry(
                    rel_path=recipe.action.entry,
                    module=recipe.action.module,
                    explicit=item.explicit_action,
                ),
                stdout=stdout,
                stderr=stderr,
                returncode=exit_code,
            )
            call = _matching(trace.events, recipe.import_name, "call")
            check = ExplorationRecipeCheck(
                attempt=attempt,
                claim_id=recipe.claim_id,
                plan_hash=item.plan_hash,
                repo_index=recipe.repo_index,
                import_name=recipe.import_name,
                status="call_observed" if call is not None else "no_call",
                call_observed=call is not None,
                trace_status=trace.status,
                action_status=trace.action_status,
                trace_events=trace.events,
                exit_code=exit_code,
                stdout=stdout[-8000:],
                stderr=stderr[-8000:],
            )
        except Exception as exc:
            check = ExplorationRecipeCheck(
                attempt=attempt,
                claim_id=recipe.claim_id,
                plan_hash=item.plan_hash,
                repo_index=recipe.repo_index,
                import_name=recipe.import_name,
                status="trace_failed",
                stderr=f"{type(exc).__name__}: {exc}"[-8000:],
            )
        checks.append(check)
        _emit(
            on_event,
            "exploration_trace",
            check.status,
            time.monotonic() - trace_started,
            _check_event_detail(check),
        )
    return tuple(checks)


def _exploration_failure_feedback(checks: tuple[ExplorationRecipeCheck, ...]) -> str:
    return json.dumps(
        [
            {
                "claim_id": item.claim_id,
                "dependency": item.import_name,
                "status": item.status,
                "trace_status": item.trace_status,
                "action_status": item.action_status,
                "exit_code": item.exit_code,
                "trace_events": list(item.trace_events)[-30:],
                "stdout_tail": item.stdout[-3000:],
                "stderr_tail": item.stderr[-3000:],
            }
            for item in checks
        ],
        ensure_ascii=False,
        default=str,
    )[:12_000]


def _check_event_detail(check: ExplorationRecipeCheck) -> str:
    return json.dumps(
        {
            "attempt": check.attempt,
            "claim_id": check.claim_id,
            "plan_hash": check.plan_hash,
            "dependency": check.import_name,
            "status": check.status,
            "trace_status": check.trace_status,
            "action_status": check.action_status,
            "exit_code": check.exit_code,
        },
        ensure_ascii=False,
    )


_TASK_FILE = """# Dynamic verification discovery

This is an exploratory workspace, never the verdict environment. Inspect every repository and
every compiler-owned target in `workspace.json`. You may install packages and modify these working
copies while diagnosing failures. Run commands until you have identified a minimal action that
attempts the claimed dependency call. The host will run every proposed recipe through its
deterministic proxy tracer in this same sandbox. A proposal with no observed target call is
rejected and its trace is returned to you for another terminal-driven attempt. Importing the
dependency alone is not success. Return only structured recipes; never return a verdict.
The final answer must be one raw JSON object matching `task/proposal_schema.json`, without a
Markdown fence or commentary.
"""


_AGENT_INSTRUCTIONS = """You are the discovery phase of an invocation-grounded reviewer.

Use the sandbox terminal extensively. First inspect task/workspace.json, then inspect every
repos/repo-N rather than assuming repo-0 is correct. For each target, find a real existing Python
entry and the smallest action that reaches the target import. Start with preferred_repo_index,
which reflects the strongest static evidence, and deviate only when terminal diagnostics justify
it. Run the proposed action in the exploration copy and use its stdout/stderr to correct mistakes.
Do not submit until execution reaches a constructor, function, or method on import_name; a plain
import is insufficient. The host independently traces the recipe and will send no-call failures
back to you so you can continue investigating in the same sandbox. Prefer a requirements file that
contains the target package. extra_packages may contain only packages declared in an indexed
manifest. required_env contains names only; the verifier supplies safe dummy values.

Paths in recipes are relative to the selected repository root. import_name, package_name,
claim_id, repo_index and repo_commit must be copied exactly from workspace.json. Use python_call
for a service function, module_startup for import-time framework construction, script_main only
for an existing main guard, and asgi_request only for a concrete handler. Do not create a harness,
do not include shell commands, do not use real credentials, and do not claim that an external
service succeeded. You may edit the exploratory copy, but those edits will be discarded.
"""


def _agents_sdk() -> tuple[Any, ...]:
    try:
        from agents import ModelSettings, OpenAIChatCompletionsModel, Runner, function_tool
        from agents.extensions.sandbox import (
            E2BSandboxClient,
            E2BSandboxClientOptions,
            E2BSandboxType,
        )
        from agents.run import RunConfig
        from agents.sandbox import Manifest, SandboxAgent, SandboxRunConfig
        from agents.sandbox.capabilities import Filesystem, Shell
        from agents.sandbox.entries import Dir, File, GitRepo
        from openai import AsyncOpenAI
    except ImportError as exc:
        raise RuntimeError(
            "autonomous E2B mode requires the 'agentic-e2b' optional dependency"
        ) from exc
    return (
        ModelSettings,
        Runner,
        RunConfig,
        SandboxAgent,
        SandboxRunConfig,
        Manifest,
        Filesystem,
        Shell,
        Dir,
        File,
        GitRepo,
        E2BSandboxClient,
        E2BSandboxClientOptions,
        E2BSandboxType,
        OpenAIChatCompletionsModel,
        AsyncOpenAI,
        function_tool,
    )


def _github_slug(url: str) -> str:
    parsed = urlparse(url)
    parts = [item for item in parsed.path.strip("/").split("/") if item]
    if parsed.netloc.lower() not in {"github.com", "www.github.com"} or len(parts) != 2:
        raise ValueError(f"unsupported repository URL: {url}")
    return f"{parts[0]}/{parts[1].removesuffix('.git')}"


def _openai_compatible_model(
    *,
    model_id: str,
    base_url: str | None,
    api_key: str | None,
    model_class: Any,
    client_class: Any,
) -> tuple[Any, Any | None]:
    if not base_url:
        return model_id, None
    client_options: dict[str, Any] = {"base_url": base_url}
    if api_key:
        client_options["api_key"] = api_key
    client = client_class(**client_options)
    model = model_class(model=model_id, openai_client=client)
    return model, client


def _proposal_from_output(value: Any) -> DynamicVerificationProposal:
    if isinstance(value, DynamicVerificationProposal):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        try:
            return DynamicVerificationProposal.model_validate_json(text)
        except ValueError:
            start = text.find("{")
            end = text.rfind("}")
            if start >= 0 and end > start:
                return DynamicVerificationProposal.model_validate_json(text[start : end + 1])
            raise
    return DynamicVerificationProposal.model_validate(value)


def _compatible_sandbox_tools(
    session: Any,
    function_tool: Any,
    on_event: StageEvent | None = None,
) -> list[Any]:
    @function_tool
    async def exec_command(command: str, timeout_seconds: int = 120) -> str:
        """Run a shell command inside the E2B exploration workspace.

        Args:
            command: Shell command to execute from the workspace root.
            timeout_seconds: Command timeout, clamped to 1 through 180 seconds.
        """

        timeout = max(1, min(int(timeout_seconds), 180))
        started = time.monotonic()
        _emit(
            on_event,
            "agent_terminal",
            "started",
            0.0,
            redact_sensitive_text(command)[-4000:],
        )
        try:
            result = await session.exec(
                "bash",
                "-lc",
                command,
                shell=False,
                timeout=timeout,
            )
        except Exception as exc:
            _emit(
                on_event,
                "agent_terminal",
                "failed",
                time.monotonic() - started,
                f"{type(exc).__name__}: {exc}",
            )
            raise
        payload = {
            "exit_code": getattr(result, "exit_code", None),
            "stdout": _decode(getattr(result, "stdout", b""))[-20_000:],
            "stderr": _decode(getattr(result, "stderr", b""))[-20_000:],
        }
        _emit(
            on_event,
            "agent_terminal",
            "completed" if payload["exit_code"] in (None, 0) else "failed",
            time.monotonic() - started,
            json.dumps(payload, ensure_ascii=False),
        )
        return json.dumps(payload, ensure_ascii=False)

    return [exec_command]


async def _workspace_diff(session: Any, workspace: DynamicWorkspace) -> str:
    sections: list[str] = []
    for repo in workspace.repositories:
        result = await session.exec(
            "bash",
            "-lc",
            (
                f"git -C repos/repo-{repo.repo_index} diff --binary; "
                f"git -C repos/repo-{repo.repo_index} status --short"
            ),
            shell=False,
            timeout=30,
        )
        stdout = _decode(getattr(result, "stdout", b"")).strip()
        stderr = _decode(getattr(result, "stderr", b"")).strip()
        exit_code = getattr(result, "exit_code", 0)
        if stdout:
            sections.append(f"### repo-{repo.repo_index}\n{stdout}")
        if exit_code not in (None, 0) and stderr:
            sections.append(f"### repo-{repo.repo_index} diff error\n{stderr}")
    return "\n".join(sections)[-100_000:]


def _result_events(result: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for item in getattr(result, "new_items", ()):
        raw = getattr(item, "raw_item", item)
        if hasattr(raw, "model_dump"):
            payload = raw.model_dump(mode="json")
        else:
            payload = {"type": type(raw).__name__, "value": str(raw)}
        encoded = redact_sensitive_text(
            json.dumps(payload, ensure_ascii=False, default=str)
        )
        if len(encoded) <= 20_000:
            out.append(json.loads(encoded))
        else:
            out.append(
                {
                    "type": str(payload.get("type") or type(raw).__name__),
                    "truncated": True,
                    "truncated_json": encoded[:20_000],
                }
            )
    return out


def _decode(value: Any) -> str:
    if isinstance(value, bytes):
        return redact_sensitive_text(value.decode("utf-8", errors="replace"))
    return redact_sensitive_text(str(value or ""))


def _proposal_repair_context(workspace: DynamicWorkspace) -> str:
    repositories = {item.repo_index: item for item in workspace.repositories}
    rows = []
    for target in workspace.targets:
        repository = repositories[target.preferred_repo_index]
        rows.append(
            {
                "claim_id": target.claim_id,
                "import_name": target.import_name,
                "package_name": target.package_name,
                "required_repo_index": target.preferred_repo_index,
                "required_repo_commit": repository.commit_sha,
                "project_source_pointers": list(target.pointers)[:20],
            }
        )
    return json.dumps(rows, ensure_ascii=False, sort_keys=True)[:8000]


def _sandbox_id(session: Any) -> str | None:
    state = getattr(session, "state", None)
    for owner in (state, session):
        for name in ("sandbox_id", "id"):
            value = getattr(owner, name, None)
            if value:
                return str(value)
    return None


def _emit(
    callback: StageEvent | None,
    stage: str,
    status: str,
    duration_s: float,
    detail: str | None,
) -> None:
    if callback is not None:
        callback(stage, status, duration_s, detail)
