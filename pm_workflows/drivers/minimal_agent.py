"""Driver adapter for the separately packaged :mod:`pm_coder` agent."""
from __future__ import annotations

import asyncio
import json
import os
import time
import traceback
from pathlib import Path
from typing import Sequence

from pm_coder import (ModelOutputExhausted, Settings, SkillLibrary, TurnResult, build_settings,
                      open_bash_machine_session, open_session, prompt_text, run_auto, run_turn)

from ..working_target import AgentTarget

try:  # pm-coder 0.9.2+ distinguishes faults a retry cannot fix.
    from pm_coder import PermanentProviderError
    from pm_coder import is_permanent_failure
    _HAS_PERMANENT = True
except ImportError:  # pragma: no cover - older installed coder
    class PermanentProviderError(RuntimeError):
        pass

    def is_permanent_failure(exc: BaseException) -> bool:
        return False

    _HAS_PERMANENT = False

from ..protocol import AgentResult
from ..runtime import WorkflowRuntime, WorkflowTerminated
from .common import deployed_mcp_config, extract_json, trace_write


class ProviderExhaustedError(RuntimeError):
    """The local model endpoint stayed unusable after the provider retries.

    Live loop deployments treat this as a fatal infrastructure fault rather
    than an invalid agent response. Standalone callers keep the historical
    normalization by leaving ``fatal_provider_exhaustion`` disabled.
    """


class PmCoderDriver:
    """Run one fresh role session through the installed ``pm-coder`` package."""

    kind = "pm-coder"
    supports_explicit_mcp_config = True

    def __init__(
        self,
        model: str = "",
        effort: str = "xhigh",
        base_url: str = "",
        api_key_env: str = "OPENAI_API_KEY",
        max_turns: int = 80,
        timeout_seconds: int = 7200,
        fatal_provider_exhaustion: bool = False,
        log_root: Path | None = None,
        *,
        skill_library: SkillLibrary | None = None,
    ) -> None:
        self.model = model
        self.effort = effort
        self.base_url = base_url or "http://127.0.0.1:8080/v1"
        self.api_key_env = api_key_env
        self.max_turns = max_turns
        self.timeout_seconds = timeout_seconds
        self.fatal_provider_exhaustion = fatal_provider_exhaustion
        self.log_root = Path(log_root) if log_root is not None else None
        self.skill_library = skill_library

    def run_session(
        self,
        run_id: str,
        attempt: int,
        skill: str,
        prompt: str,
        work_dir: Path,
        tools: list[str] | None = None,
        result_file: Path | None = None,
        trace_file: Path | None = None,
        mcp_config: Path | None = None,
        runtime: WorkflowRuntime | None = None,
        images: Sequence[tuple[bytes, str]] = (),
    ) -> AgentResult:
        """Run one session. ``images`` are ``(data, media_type)`` pairs sent with the prompt.

        The session model sees those pictures in its first user turn. A model
        without an image projector rejects the request, and the failure
        propagates instead of dropping the image.
        """
        if runtime is not None:
            runtime.check_cancelled()
            if runtime.agent_model is None:
                raise ValueError("A runtime agent requires an explicit model connection.")
            target = runtime.environment.agent_target(Path(work_dir).resolve())
        work_dir = Path(work_dir).resolve()
        discover_workspace = runtime is None and self.skill_library is None
        mcp_config = (
            Path(mcp_config) if mcp_config is not None
            else deployed_mcp_config(work_dir) if discover_workspace else None
        )
        trace_write(trace_file, {
            "event": "start",
            "agent": self.kind,
            "model": runtime.agent_model.model if runtime is not None else self.model,
            "effort": self.effort,
            "skill": skill,
            "skill_library": self.skill_library.identifier if self.skill_library is not None else None,
            "work_dir": str(work_dir),
            "images": len(images),
        })
        try:
            # The workflow role is an independent instruction file. pm-coder
            # owns the catalog and any default skills in the explicit library.
            if skill and not discover_workspace:
                prompt = Path(skill).read_text(encoding="utf-8") + "\n\n" + prompt
            if runtime is not None:
                turn = asyncio.run(_run_bound_agent(
                    runtime, target, prompt, f"{run_id}_{attempt}",
                    self.log_root or (trace_file.parent.parent / "pm-coder" if trace_file else work_dir / "pm-coder"),
                    Path(mcp_config) if mcp_config is not None else None,
                    self.timeout_seconds,
                    images,
                    skill_library=self.skill_library,
                ))
                payload = turn.as_dict()
            else:
                payload = run_auto(
                    prompt,
                    images=images,
                    skill=skill if discover_workspace and skill else None,
                    workspace_discovery=discover_workspace,
                    skill_library=self.skill_library,
                    cwd=work_dir,
                    run_id=f"{run_id}_{attempt}",
                    log_root=self.log_root or (
                        trace_file.parent.parent / "pm-coder"
                        if trace_file
                        else Path.home() / ".pm" / "pm-coder"
                    ),
                    base_url=self.base_url,
                    api_key=os.environ.get(self.api_key_env) or "local",
                    model=self.model or None,
                    mcp_config=mcp_config,
                    enable_thinking=True, # enable, always use whatever endpoint has
                )
            stdout = str(payload.get("response", ""))
            result_json = extract_json(stdout)
            usage = payload.get("tokens_used", {})
            session_ref = str(payload.get("run_id", "") or "")
            error = None
            exit_code = 0
        except WorkflowTerminated:
            raise
        except Exception as exc:  # Standalone agent failures retain legacy normalization.
            if runtime is not None and not isinstance(exc, ModelOutputExhausted):
                raise
            if self.fatal_provider_exhaustion and _is_provider_exhaustion(exc):
                raise ProviderExhaustedError(
                    f"pm-coder exhausted provider retries: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            stdout = ""
            result_json = None
            session_ref = f"{run_id}_{attempt}" if isinstance(exc, ModelOutputExhausted) else ""
            usage = {}
            exception_type = type(exc).__name__
            exception_message = str(exc)
            exception_traceback = traceback.format_exc()
            # Keep the public/kernel error short. The complete diagnostic is
            # written to the private trace artifact below so it cannot be fed
            # back into the model as workflow feedback.
            error = f"{exception_type}: {exception_message}"[-2000:]
            exit_code = 1

        if result_file is not None:
            result_file.parent.mkdir(parents=True, exist_ok=True)
            result_file.write_text(
                json.dumps(result_json, ensure_ascii=False, indent=2)
                if result_json is not None else stdout,
                encoding="utf-8",
            )
        trace_write(trace_file, {
            "event": "end",
            "returncode": exit_code,
            "usage": usage,
            "final_text": stdout,
            "error": error,
            "result": result_json,
            "exception_type": exception_type if exit_code else None,
            "exception_message": exception_message if exit_code else None,
            "exception_traceback": exception_traceback if exit_code else None,
        })
        return AgentResult(
            exit_code=exit_code,
            stdout=stdout,
            result_json=result_json,
            usage=usage if isinstance(usage, dict) else {},
            error=error,
            trace_path=str(trace_file) if trace_file else None,
            session_ref=session_ref,
        )


_PROVIDER_EXHAUSTION_MARKERS = (
    "endpoint did not recover",
    "endpoint unavailable",
    "endpoint not answering",
)


def _is_provider_exhaustion(exc: BaseException) -> bool:
    """True when the failure is the model endpoint, not the model output."""
    # pm-coder raises a typed permanent rejection (auth, billing, config) that
    # no retry can clear; older versions expose no such type.
    if isinstance(exc, PermanentProviderError):
        return True
    if is_permanent_failure(exc):
        return True
    if isinstance(exc, (ConnectionError, OSError, TimeoutError)):
        return True
    message = str(exc).casefold()
    return any(marker in message for marker in _PROVIDER_EXHAUSTION_MARKERS)


# Compatibility name for workflow manifests that still say ``minimal_agent``.
MinimalAgentDriver = PmCoderDriver


async def _native_turn(settings: Settings, target: AgentTarget, prompt: str, run_id: str, log_root: Path,
                       images: Sequence[tuple[bytes, str]]) -> TurnResult:
    if target.bash_machine is None:
        manager = open_session(settings, run_id=run_id, log_root=log_root)
    else:
        manager = open_bash_machine_session(settings, target.bash_machine, user=target.user,
                                            run_id=run_id, log_root=log_root)
    async with manager as opened:
        text = prompt_text(prompt, settings.cwd, bash_machine=target.bash_machine, user=target.user)
        return await run_turn(opened.agent, settings, opened.store, text, images)


async def _run_bound_agent(runtime: WorkflowRuntime, target: AgentTarget, prompt: str,
                           run_id: str, log_root: Path, mcp_config: Path | None, timeout_seconds: int = 7200,
                           images: Sequence[tuple[bytes, str]] = (), *,
                           skill_library: SkillLibrary | None = None) -> TurnResult:
    """Cancel supported asynchronous I/O and await session cleanup before return.

    Synchronous tool effects remain cooperative and cannot be undone.
    Explicit settings prevent endpoint discovery from blocking cancellation.
    The session deadline cancels inference and awaits cleanup without setting
    the caller's shared cancellation signal. ``images`` are ``(data,
    media_type)`` pairs that ride on the first user turn of the session.
    """
    connection = runtime.agent_model
    assert connection is not None
    settings = build_settings(
        cwd=target.cwd,
        base_url=connection.base_url, model=connection.model,
        api_key=connection.api_key, context_window=connection.context_window,
        enable_thinking=connection.enable_thinking, live_test=connection.live_test,
        workspace_discovery=False, mcp_config=mcp_config,
        skill_library=skill_library,
        request_policy=connection.request_policy,
    )
    task = asyncio.create_task(_native_turn(settings, target, prompt, run_id, log_root, images))
    deadline = time.monotonic() + timeout_seconds
    try:
        while not task.done():
            runtime.check_cancelled()
            if time.monotonic() >= deadline:
                raise TimeoutError("The bound agent exceeded its session deadline.")
            await asyncio.wait({task}, timeout=0.05)
        runtime.check_cancelled()
        return task.result()
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
