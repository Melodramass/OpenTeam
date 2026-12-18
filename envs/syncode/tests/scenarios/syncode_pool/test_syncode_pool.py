"""syncode_pool: tool lists per arm, and grading through the real v3 runner with scripted agents."""

import json
from pathlib import Path

import pytest
from syncode_scenarios.syncode_pool.knobs import SYNCODE_ROOT, SyncodePoolKnobs
from syncode_scenarios.syncode_pool.scenario import SyncodePoolScenario

from glossogen.testing import ToolTurn, assert_no_agent_crashed, never_times_out, run_simulation

INSTANCE = Path(SYNCODE_ROOT) / "banks/pilot_v0/rec_n4_w1_h0_s1014"
SILO_INSTANCE = Path(SYNCODE_ROOT) / "banks/silo_v0/rec_n8_w2_h2_s1228_silo"
ARMS = {
    "solo": {"pool_agent_count": 1, "comms_enabled": False},
    "pool3_comm": {"pool_agent_count": 3, "comms_enabled": True},
    "pool3_nocomm": {"pool_agent_count": 3, "comms_enabled": False},
}

pytestmark = pytest.mark.skipif(not INSTANCE.exists(), reason="syncode bank not present")


def make(arm: str, tmp_path: Path) -> SyncodePoolScenario:
    s = SyncodePoolScenario(SyncodePoolKnobs(instance_dir=str(INSTANCE), **ARMS[arm]))
    s.set_run_dir(tmp_path)
    return s


@pytest.mark.parametrize("arm", list(ARMS))
def test_tools_and_prompts_per_arm(arm: str, tmp_path: Path):
    s = make(arm, tmp_path)
    names = {t.name for t in s.get_mcp_tools()}
    comms = ARMS[arm]["comms_enabled"]
    assert {"act", "observe", "wait", "finish"} <= names
    assert ("wait_for_message" in names) == comms
    assert bool(s.get_hidden_base_tool_names()) != comms
    for agent in s.get_agents("model", "self-hosted"):
        assert agent.interaction_protocol == "workspace_action_v3"
        prompt = s.system_prompt(agent.agent_id)
        assert ("send(" in prompt) == comms
        assert "message" not in prompt.lower() or comms
    stubs = sorted(c.name for c in s.inst.stubs())
    assert sorted(c for cs in s.assignment.values() for c in cs) == stubs
    if len(s.seats) > 1:
        assert s.assignment == s.inst.assignment
        assert "You are responsible for implementing" in s.get_injection(1, "agent_2")


@pytest.mark.skipif(not SILO_INSTANCE.exists(), reason="syncode silo bank not present")
@pytest.mark.parametrize("mode", ["given", "none"])
def test_silo_briefings_are_private(mode: str, tmp_path: Path):
    s = SyncodePoolScenario(
        SyncodePoolKnobs(instance_dir=str(SILO_INSTANCE), pool_agent_count=3, assignment_mode=mode)
    )
    s.set_run_dir(tmp_path)
    for agent in s.seats:
        text = s.get_injection(1, agent)
        assert "CONTRACTS YOU HOLD" in text
        held = set(s.placement["holds"][agent])
        for c in s.inst.comps():
            assert (f"### {c.name}\n" in text) == (c.name in held)
        assert ("You are responsible for implementing" in text) == (mode == "given")


def reference_command(component: str) -> str:
    code = (INSTANCE / "reference" / "pipeline" / f"{component}.py").read_text()
    return f"cat > pipeline/{component}.py <<'SYNCODE_EOF'\n{code}\nSYNCODE_EOF"


@pytest.mark.asyncio
async def test_reference_solution_grades_as_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    s = make("pool3_comm", tmp_path)
    scripts = {
        agent: [ToolTurn("read_notifications", {})]
        + [ToolTurn("act", {"command": reference_command(c)}) for c in comps]
        + [ToolTurn("act", {"command": "python --version && python run_tests.py"})]
        + [ToolTurn("finish", {})]
        for agent, comps in s.assignment.items()
    }
    scripts["agent_1"].insert(1, ToolTurn("send", {"text": "writing aggregate"}))
    result = await run_simulation(
        scenario=s, scripts=scripts, tmp_path=tmp_path, monkeypatch=monkeypatch,
        phase_timed_out=never_times_out,
    )  # fmt: skip
    assert_no_agent_crashed(result)
    resolved = result.of_type(event_type="syncode_resolved")
    assert len(resolved) == 1 and resolved[0]["success"], resolved
    actions = result.of_type(event_type="syncode_action")
    # `python` resolves to the host's /usr/bin/python3 (any 3.x).
    assert any("Python 3." in a["output"] for a in actions)
    on_disk = json.loads((tmp_path / "syncode" / "result.json").read_text())
    assert (
        on_disk["success"]
        and on_disk["grade"]["components_passed"] == on_disk["grade"]["components_total"]
    )
    assert on_disk["actions"] == 6


@pytest.mark.asyncio
async def test_stub_workspace_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    s = make("solo", tmp_path)
    scripts = {"agent_1": [ToolTurn("read_notifications", {}), ToolTurn("finish", {})]}
    result = await run_simulation(
        scenario=s, scripts=scripts, tmp_path=tmp_path, monkeypatch=monkeypatch,
        phase_timed_out=never_times_out,
    )  # fmt: skip
    resolved = result.of_type(event_type="syncode_resolved")
    assert len(resolved) == 1 and not resolved[0]["success"]


def test_runner_passes_workspace_version_wait_to_the_scenario(tmp_path: Path):
    from pydantic_ai.messages import ToolCallPart

    from glossogen.runners.wait_suspension import parse_wait_arguments

    part = ToolCallPart(tool_name="wait", args={"until": {"workspace_version_gt": 7}})
    until = parse_wait_arguments(part=part).until
    assert until == {"any_new_public_message": True, "workspace_version_gt": 7}
    s = make("pool3_nocomm", tmp_path)
    s.closed = False
    condition = s.parse_wait_until("agent_1", until)
    assert not condition.any_new_public_message
    assert condition.workspace_predicate is not None and not condition.workspace_predicate()
    s.version = 8
    assert condition.workspace_predicate()
