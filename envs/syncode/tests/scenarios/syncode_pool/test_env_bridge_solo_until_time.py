"""A solo agent kept on its task until the time limit: keep_working refuses its stop, handoffs_per_seat replaces it."""

import json
from pathlib import Path

import pytest
from syncode_scenarios.env_bridge.knobs import EnvBridgeKnobs
from syncode_scenarios.env_bridge.scenario import EnvBridgeScenario
from syncode_scenarios.syncode_pool.knobs import SYNCODE_ROOT

from glossogen.testing import (
    SayTurn,
    ToolTurn,
    assert_no_agent_crashed,
    never_times_out,
    run_simulation,
)

CLI_INSTANCE = Path(SYNCODE_ROOT) / "banks/cli_tool_k12_v5/cli_k12_202"
pytestmark = pytest.mark.skipif(not CLI_INSTANCE.exists(), reason="CLI-tool bank absent")


def solo_knobs(extra):
    knobs = dict(
        instance_dir=str(CLI_INSTANCE),
        pool_agent_count=1,
        team_protocol="none",
        comms_enabled=False,
        team_harness=True,
        team_channels=["knowledge", "git"],
        serialize_commands=False,
        skill_mode="off",
        check_cap=0,
    )
    knobs.update(extra)
    return EnvBridgeKnobs(**knobs)


def time_runs_out_at_second_stop(scenario, monkeypatch):
    """100 seconds stay left until the agent's second attempt to stop, which finds none: the first stop is
    refused and the second one stands, without the test waiting on a clock."""
    left = [100.0]
    asked = []
    original = scenario.keep_working

    def keep_working(agent_id):
        asked.append(agent_id)
        if len(asked) == 2:
            left[0] = 0.0
        return original(agent_id=agent_id)

    monkeypatch.setattr(scenario, "_seconds_remaining", lambda: left[0])
    monkeypatch.setattr(scenario, "keep_working", keep_working)
    return asked


async def run(scenario, script, tmp_path, monkeypatch):
    scenario.set_run_dir(tmp_path / "run")
    result = await run_simulation(
        scenario=scenario,
        scripts={"agent_1": [ToolTurn("read_notifications", {}), *script]},
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        phase_timed_out=never_times_out,
    )
    assert_no_agent_crashed(result)
    return result


def results_of(result, tool):
    return [
        str(e["result"])
        for e in result.of_type(event_type="tool_result_received")
        if e.get("agent_id") == "agent_1" and e.get("tool_name") == tool
    ]


@pytest.mark.asyncio
async def test_keep_working_refuses_finish_while_time_is_left(tmp_path, monkeypatch):
    s = EnvBridgeScenario(solo_knobs(dict(keep_working=True)))
    asked = time_runs_out_at_second_stop(scenario=s, monkeypatch=monkeypatch)
    script = [
        ToolTurn("finish", {"note": "done"}),
        ToolTurn("bash", {"command": "echo still here"}),
        ToolTurn("finish", {"note": "done"}),
    ]
    result = await run(scenario=s, script=script, tmp_path=tmp_path, monkeypatch=monkeypatch)
    assert asked == ["agent_1", "agent_1"]
    refused, stood = results_of(result=result, tool="finish")
    assert refused == (
        "You cannot stop yet: 100 seconds remain, and origin/main is graded when time runs out. "
        "Keep working on the task."
    )
    assert "lifecycle" in stood, "with no time left, finish() parks the agent until the end"
    assert any("still here" in r for r in results_of(result=result, tool="bash"))
    # The same agent went on: no new agent took the seat, and the task card came once.
    assert not (tmp_path / "run" / "refreshes.jsonl").exists()
    assert [e["agent_id"] for e in result.of_type(event_type="injection_delivered")] == ["agent_1"]


@pytest.mark.asyncio
async def test_keep_working_answers_a_solo_text_turn_with_the_time_left(tmp_path, monkeypatch):
    s = EnvBridgeScenario(solo_knobs(dict(keep_working=True)))
    asked = time_runs_out_at_second_stop(scenario=s, monkeypatch=monkeypatch)
    script = [
        SayTurn("The task is complete."),
        ToolTurn("bash", {"command": "echo still here"}),
        ToolTurn("finish", {}),
    ]
    result = await run(scenario=s, script=script, tmp_path=tmp_path, monkeypatch=monkeypatch)
    assert asked == ["agent_1", "agent_1"]
    assert any("still here" in r for r in results_of(result=result, tool="bash"))


def test_without_keep_working_an_agent_may_stop():
    s = EnvBridgeScenario(solo_knobs(dict()))
    assert s.keep_working(agent_id="agent_1") is None


@pytest.mark.asyncio
async def test_a_solo_seat_gets_new_agents_without_being_told(tmp_path, monkeypatch):
    # A scripted model answers in microseconds, so the new agent's first read_notifications lands inside the
    # window that catches calls issued alongside others; switched off, as the round-gated harness does.
    monkeypatch.setattr("glossogen.runtime.mcp_tools.PARALLEL_DETECTION_WINDOW_SECONDS", 0.0)
    s = EnvBridgeScenario(solo_knobs(dict(handoffs_per_seat=1)))
    finish = {t.name: t for t in s.get_mcp_tools()}["finish"]
    assert "new agent" not in finish.description
    assert "new agent" not in s._team_prompt("agent_1", [])
    script = [
        ToolTurn("finish", {"note": "first"}),
        ToolTurn("read_notifications", {}),
        ToolTurn("finish", {"note": "second"}),
    ]
    result = await run(scenario=s, script=script, tmp_path=tmp_path, monkeypatch=monkeypatch)
    rows = [
        json.loads(line) for line in (tmp_path / "run" / "refreshes.jsonl").read_text().splitlines()
    ]
    assert [(r["agent"], r["refresh"], r["note"]) for r in rows] == [("agent_1", 1, "first")]
    assert len(results_of(result=result, tool="read_notifications")) == 2


def test_keep_working_and_new_agents_do_not_combine():
    with pytest.raises(ValueError, match="keep_working never lets an agent finish"):
        solo_knobs(dict(keep_working=True, handoffs_per_seat=1))


@pytest.mark.asyncio
async def test_a_new_agent_keeps_the_seats_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr("glossogen.runtime.mcp_tools.PARALLEL_DETECTION_WINDOW_SECONDS", 0.0)
    s = EnvBridgeScenario(solo_knobs(dict(handoffs_per_seat=1, handoff_keeps_workspace=True)))
    script = [
        ToolTurn("bash", {"command": "echo unpushed > kept.txt"}),
        ToolTurn("finish", {"note": "first"}),
        ToolTurn("read_notifications", {}),
        ToolTurn("bash", {"command": "cat kept.txt"}),
    ]
    result = await run(scenario=s, script=script, tmp_path=tmp_path, monkeypatch=monkeypatch)
    assert "unpushed" in results_of(result=result, tool="bash")[-1]
    (row,) = [
        json.loads(line) for line in (tmp_path / "run" / "refreshes.jsonl").read_text().splitlines()
    ]
    assert row["kept_workspace"] is True
    assert row["retired"] is None
    assert row["dropped_uncommitted_files"] == 0


@pytest.mark.asyncio
async def test_without_keeping_the_workspace_a_new_agent_starts_from_main(tmp_path, monkeypatch):
    monkeypatch.setattr("glossogen.runtime.mcp_tools.PARALLEL_DETECTION_WINDOW_SECONDS", 0.0)
    s = EnvBridgeScenario(solo_knobs(dict(handoffs_per_seat=1)))
    script = [
        ToolTurn("bash", {"command": "echo unpushed > kept.txt"}),
        ToolTurn("finish", {"note": "first"}),
        ToolTurn("read_notifications", {}),
        ToolTurn("bash", {"command": "cat kept.txt"}),
    ]
    result = await run(scenario=s, script=script, tmp_path=tmp_path, monkeypatch=monkeypatch)
    assert "No such file" in results_of(result=result, tool="bash")[-1]


@pytest.mark.asyncio
async def test_each_agent_of_a_seat_gets_its_own_seat_seconds(tmp_path, monkeypatch):
    """The test drives the wall clock: it jumps 100 s after the first command, past the first
    agent's 60 s, so its next command is refused; the next agent in the seat has its own 60 s."""
    monkeypatch.setattr("glossogen.runtime.mcp_tools.PARALLEL_DETECTION_WINDOW_SECONDS", 0.0)
    s = EnvBridgeScenario(
        solo_knobs(dict(handoffs_per_seat=1, handoff_keeps_workspace=True, seat_seconds=60.0))
    )
    clock = [0.0]
    monkeypatch.setattr(s, "_wall_elapsed", lambda: clock[0])
    monkeypatch.setattr(s, "_seconds_remaining", lambda: 1000.0)
    original = s._run_command

    async def run_command(agent_id, command):
        result = await original(agent_id, command)
        if "one" in command:
            clock[0] = 100.0
        return result

    monkeypatch.setattr(s, "_run_command", run_command)
    script = [
        ToolTurn("bash", {"command": "echo one"}),
        ToolTurn("bash", {"command": "echo two"}),
        ToolTurn("finish", {"note": "time is up"}),
        ToolTurn("read_notifications", {}),
        ToolTurn("bash", {"command": "echo three"}),
    ]
    result = await run(scenario=s, script=script, tmp_path=tmp_path, monkeypatch=monkeypatch)
    one, two, three = results_of(result=result, tool="bash")
    assert "one" in one
    assert "your time is used up" in two and "two" not in two.replace("echo two", "")
    assert "three" in three
    assert json.loads(three)["seconds_remaining"] == 60
    assert s._seat_started == {"agent_1": 100.0}


def test_seat_seconds_needs_the_wall_clock():
    with pytest.raises(ValueError, match="seat_seconds counts wall seconds"):
        EnvBridgeScenario(
            solo_knobs(dict(seat_seconds=60.0, virtual_clock=True, virtual_round_seconds=600))
        )
