"""Open real pm-coder sessions and inspect the handoff before inference."""
import threading

import pytest
from pm_bash_machine import BashMachine
from pm_coder import SkillLibrary, SkillText, TurnResult

from pm_workflows.drivers import PmCoderDriver
from pm_workflows.kernel import Kernel
from pm_workflows.manifest import ManifestError
from pm_workflows.runtime import AgentModel, WorkflowRuntime
from pm_workflows.working_target import AgentTarget


LIBRARY = SkillLibrary("inspector", (
    SkillText("inspect", "Inspect a record", "Check the original record.", default=True),
))


@pytest.mark.parametrize("virtual", [False, True])
def test_driver_passes_private_library_to_target_only(tmp_path, monkeypatch, virtual):
    target = tmp_path / "target"
    target.mkdir()
    (target / ".mcp.json").write_text("discovery is disabled", encoding="utf-8")
    role = tmp_path / "role.md"
    role.write_text("Role instructions.", encoding="utf-8")
    machine = BashMachine(cwd="/work") if virtual else None

    class Environment:
        def agent_target(self, artifact_workspace):
            return AgentTarget(target, machine)

    runtime = WorkflowRuntime(Environment(), threading.Event(), {}, agent_model=AgentModel(
        base_url="http://127.0.0.1:1/v1", model="offline", api_key="local", context_window=32768,
    ))
    seen = []

    async def inspect_turn(agent, settings, store, prompt, images):
        assert not settings.workspace_discovery
        assert settings.mcp_config is None
        assert settings.cwd == target
        assert prompt == "Role instructions.\n\nTask"
        seen.append(settings.skill_library)
        return TurnResult('{"status":"done"}', "offline", 0.0, {})

    monkeypatch.setattr("pm_workflows.drivers.minimal_agent.run_turn", inspect_turn)
    driver = PmCoderDriver(skill_library=LIBRARY)
    driver.run_session("inspect", 1, str(role), "Task", tmp_path, runtime=runtime)
    relative = ".agents/skills/inspect/SKILL.md"
    assert not (tmp_path / relative).exists()
    if virtual:
        assert machine.read_text(f"/work/{relative}") == LIBRARY.skills[0].content
        assert not (target / relative).exists()
    else:
        assert (target / relative).read_text(encoding="utf-8") == LIBRARY.skills[0].content

    PmCoderDriver().run_session("other", 1, str(role), "Task", tmp_path, runtime=runtime)
    assert seen == [LIBRARY, None]


def test_explicit_standalone_library_keeps_role_and_explicit_mcp(tmp_path, monkeypatch):
    (tmp_path / ".mcp.json").write_text("ignore me", encoding="utf-8")
    role = tmp_path / "role.md"
    role.write_text("Role instructions.", encoding="utf-8")
    explicit = tmp_path / "granted.json"
    configs = []

    def inspect_session(prompt, **kwargs):
        assert prompt == "Role instructions.\n\nTask"
        assert kwargs["log_root"] == tmp_path / "private"
        assert kwargs["skill"] is None
        assert kwargs["skill_library"] is LIBRARY
        assert not kwargs["workspace_discovery"]
        configs.append(kwargs["mcp_config"])
        return {"response": '{"status":"done"}'}

    monkeypatch.setattr("pm_workflows.drivers.minimal_agent.run_auto", inspect_session)
    driver = PmCoderDriver(skill_library=LIBRARY, log_root=tmp_path / "private")
    for attempt, config in enumerate((None, explicit), 1):
        assert driver.run_session("inspect", attempt, str(role), "Task", tmp_path, mcp_config=config).ok
    assert configs == [None, explicit]


def test_kernel_rejects_one_library_shared_across_roles(tmp_path):
    with pytest.raises(ManifestError, match="dedicated role driver"):
        Kernel(tmp_path / "workflow.md", tmp_path, "shared", driver=PmCoderDriver(skill_library=LIBRARY))
