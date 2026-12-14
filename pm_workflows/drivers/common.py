"""Shared plumbing for CLI-backed agent drivers."""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import json_repair

from ..ratelimit import ProcessError, TokenLimitError, run_agent_process


def deployed_mcp_config(work_dir: Path) -> Path | None:
    """Return the target repository's workflow-local MCP configuration."""
    path = Path(work_dir) / ".mcp.json"
    return path if path.is_file() else None


def codex_mcp_override(
    work_dir: Path, mcp_config: Path | None = None
) -> str | None:
    """Serialize the target .mcp.json servers as a Codex TOML override."""
    path = Path(mcp_config) if mcp_config is not None else deployed_mcp_config(work_dir)
    if path is None:
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    servers = payload.get("mcpServers")
    if not isinstance(servers, dict):
        raise ValueError(f"MCP config must contain mcpServers: {path}")

    def toml(value: object) -> str:
        if isinstance(value, str):
            return json.dumps(value, ensure_ascii=False)
        if value is True:
            return "true"
        if value is False:
            return "false"
        if value is None:
            raise ValueError("Codex MCP config does not support null values")
        if isinstance(value, (int, float)):
            return str(value)
        if isinstance(value, list):
            return "[" + ",".join(toml(item) for item in value) + "]"
        if isinstance(value, dict):
            entries = []
            for key, item in value.items():
                entries.append(f"{json.dumps(str(key))}={toml(item)}")
            return "{" + ",".join(entries) + "}"
        raise ValueError(f"unsupported MCP config value: {type(value).__name__}")

    return "mcp_servers=" + toml(servers)


def _candidate_end(text: str, start: int) -> int | None:
    """Bound repair to one closed container, even when its JSON is invalid."""
    stack = []
    quote = None
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in "'\"":
            quote = char
        elif char in "{[":
            stack.append("}" if char == "{" else "]")
        elif char in "}]":
            if stack.pop() != char:
                return None
            if not stack:
                return index + 1
    return None


def extract_json(text: str) -> dict[str, Any] | None:
    """Read reports in message order, including those inside Markdown fences."""
    if not text:
        return None
    decoder = json.JSONDecoder()
    answer = None
    cursor = 0
    # Ignore prose placeholders like {x, y, z}. Consume arrays as a unit so
    # their elements cannot masquerade as standalone reports.
    candidate = re.compile(
        r"""\{\s*(?=["'}]|[\w.-]+\s*:)"""
        r"""|\[\s*(?=[\[{"'0-9-]|true\b|false\b|null\b)"""
    )
    while match := candidate.search(text, cursor):
        start = match.start()
        try:
            parsed, cursor = decoder.raw_decode(text, start)
        except (ValueError, RecursionError):
            # Never let repair close a truncated report or promote a child.
            end = _candidate_end(text, start)
            if end is None:
                return None
            cursor = end
            if text[start] == "[":
                continue
            try:
                parsed = json_repair.loads(text[start:end], strict=True, skip_json_loads=True)
            except (ValueError, RecursionError):
                answer = None
                continue
            if isinstance(parsed, dict):
                logging.getLogger(__name__).warning("Repaired malformed JSON in agent report")
        if isinstance(parsed, dict):
            answer = parsed
    return answer


def trace_write(trace_file: Path | None, entry: dict[str, Any]) -> None:
    if trace_file is None:
        return
    trace_file.parent.mkdir(parents=True, exist_ok=True)
    with open(trace_file, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")


def write_result_artifact(
    result_file: Path | None,
    result_json: dict[str, Any] | None,
    final_text: str,
    usage: dict[str, Any] | None = None,
) -> None:
    if result_file is None:
        return
    result_file.parent.mkdir(parents=True, exist_ok=True)
    result_file.write_text(
        json.dumps(
            {
                "result": result_json,
                "final_text": final_text,
                "usage": usage or {},
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


@dataclass(frozen=True)
class CommandOutcome:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool = False


def invoke_cli(
    agent_kind: str,
    command: list[str],
    work_dir: Path,
    prompt: str,
    timeout_seconds: int,
) -> CommandOutcome:
    """Run a CLI while preserving token-limit exceptions for the kernel."""
    # The kernel may need PYTHONPATH for a source checkout or repaired venv.
    # Do not leak it into a coding agent: its target interpreter must resolve
    # compiled packages (for example ``regex``) from the target environment.
    child_environment = os.environ.copy()
    child_environment.pop("PYTHONPATH", None)
    try:
        completed = run_agent_process(
            agent_kind,
            command,
            work_dir,
            timeout=timeout_seconds,
            input_text=prompt,
            environment=child_environment,
        )
        return CommandOutcome(
            stdout=completed.stdout or "",
            stderr=completed.stderr or "",
            returncode=completed.returncode,
        )
    except TokenLimitError:
        raise
    except ProcessError as exc:
        return CommandOutcome(
            stdout=exc.stdout or "",
            stderr=exc.stderr or "",
            returncode=exc.returncode,
        )
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout if isinstance(exc.stdout, str) else ""
        stderr = exc.stderr if isinstance(exc.stderr, str) else ""
        return CommandOutcome(
            stdout=stdout,
            stderr=stderr,
            returncode=-1,
            timed_out=True,
        )
