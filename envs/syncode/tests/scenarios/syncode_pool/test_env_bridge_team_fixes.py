"""Unit checks for env_bridge team-harness helpers that need no simulation run."""

import pytest

from syncode_scenarios.env_bridge.scenario import PUSH_COMMAND


@pytest.mark.parametrize(
    "command",
    [
        "git push origin HEAD:main",
        "cd /workspace && git push -q origin main",
        "git add -A && git commit -qm x && git push origin main",
        "git -C /workspace/repo push origin main",
        "timeout 60 git push",
        "GIT_TRACE=1 git push",
        "make test; git push",
        "(git push origin main)",
        "git --no-pager push",
    ],
)
def test_push_commands_are_recognised(command):
    assert PUSH_COMMAND.search(command), command


@pytest.mark.parametrize(
    "command",
    [
        "git stash push -m wip",
        'git commit -m "fix push handling"',
        "git log --grep=push",
        "echo git push",
        "grep -n 'git push' notes.md",
        "git pushd",
    ],
)
def test_other_commands_mentioning_push_are_not_pushes(command):
    assert not PUSH_COMMAND.search(command), command


def test_name_lists_stop_at_three_names():
    from syncode_scenarios.env_bridge.scenario import _name_list

    assert _name_list(names=["a", "b"]) == "a, b"
    assert _name_list(names=["a", "b", "c", "d", "e"]) == "a, b, c and 2 more"


@pytest.mark.asyncio
async def test_an_empty_bash_command_is_answered_without_running(tmp_path, monkeypatch):
    from pathlib import Path

    from syncode_scenarios.env_bridge.knobs import EnvBridgeKnobs
    from syncode_scenarios.env_bridge.scenario import EMPTY_COMMAND_NOTE, EnvBridgeScenario
    from syncode_scenarios.syncode_pool.knobs import SYNCODE_ROOT

    from glossogen.testing import ToolTurn, run_simulation, never_times_out

    instance = Path(SYNCODE_ROOT) / "banks/cli_tool_k12_v5/cli_k12_202"
    if not instance.exists():
        pytest.skip("CLI-tool bank absent")
    s = EnvBridgeScenario(
        EnvBridgeKnobs(
            instance_dir=str(instance),
            pool_agent_count=1,
            team_protocol="none",
            comms_enabled=False,
            team_harness=True,
            team_channels=["knowledge", "git"],
            serialize_commands=False,
            skill_mode="off",
            check_cap=0,
        )
    )
    s.set_run_dir(tmp_path / "run")
    scripts = {"agent_1": [ToolTurn("bash", {"command": "  "}), ToolTurn("finish", {})]}
    result = await run_simulation(
        scenario=s,
        scripts=scripts,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        phase_timed_out=never_times_out,
    )
    replies = [
        e["result"]
        for e in result.of_type(event_type="tool_result_received")
        if e["tool_name"] == "bash"
    ]
    assert replies == [EMPTY_COMMAND_NOTE]
    assert result.of_type(event_type="syncode_action") == []
