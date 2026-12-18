"""Check the new scenario through the actual v3 runtime with scripted agents."""

import shlex
from pathlib import Path

import pytest
from syncode_scenarios.env_bridge.knobs import EnvBridgeKnobs
from syncode_scenarios.env_bridge.scenario import EnvBridgeScenario
from syncode_scenarios.syncode_pool.knobs import SYNCODE_ROOT

from glossogen.testing import ToolTurn, assert_no_agent_crashed, never_times_out, run_simulation

INSTANCE = Path(EnvBridgeKnobs.model_fields["instance_dir"].default)


@pytest.mark.asyncio
@pytest.mark.skipif(not INSTANCE.exists(), reason="program reconstruction bank absent")
@pytest.mark.parametrize("protocol", ["chat", "shared_dir", "chat_and_dir"])
async def test_runtime_delivery_and_final_artifact(protocol, tmp_path, monkeypatch):
    chat = protocol in ("chat", "chat_and_dir")
    directory = protocol in ("shared_dir", "chat_and_dir")
    s = EnvBridgeScenario(EnvBridgeKnobs(team_protocol=protocol, comms_enabled=chat))
    s.set_run_dir(tmp_path)
    scripts = {a: [ToolTurn("read_notifications", {})] for a in s.seats}
    if directory:
        scripts["agent_1"].append(
            ToolTurn("create_file", {"path": "/evidence/io", "text": "record interface"})
        )
        scripts["agent_2"].append(
            ToolTurn("append_file", {"path": "/integration", "text": "reviewing"})
        )
    if chat:
        scripts["agent_1"].append(ToolTurn("send", {"text": "I will implement; please test"}))
    reference = (INSTANCE / "reference.py").read_text()
    scripts["agent_1"].append(
        ToolTurn("act", {"command": "printf %s " + shlex.quote(reference) + " > main.py"})
    )
    scripts["agent_2"].append(ToolTurn("act", {"command": "python3 probe.py '{\"sources\":{}}'"}))
    for a in s.seats:
        scripts[a].append(ToolTurn("finish", {}))
    result = await run_simulation(
        scenario=s,
        scripts=scripts,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        phase_timed_out=never_times_out,
    )
    assert_no_agent_crashed(result)
    resolved = result.of_type(event_type="syncode_resolved")
    assert len(resolved) == 1 and resolved[0]["success"], resolved
    assert resolved[0]["probes_used"] == 1
    assert bool(result.of_type(event_type="message_sent")) == chat
    assert bool(result.of_type(event_type="program_file_op")) == directory


@pytest.mark.asyncio
async def test_compositional_program_uses_same_runtime(tmp_path, monkeypatch):
    import json

    from syncode.compositional_program import build

    bank = tmp_path / "bank"
    row = build(bank, seeds=[202])[0]
    instance = bank / row["instance_id"]
    s = EnvBridgeScenario(
        EnvBridgeKnobs(instance_dir=str(instance), team_protocol="chat_and_dir", comms_enabled=True)
    )
    s.set_run_dir(tmp_path / "run")
    example = json.loads((instance / "workspace/examples.json").read_text())[0]
    scripts = {
        "agent_1": [
            ToolTurn("read_notifications", {}),
            ToolTurn(
                "create_file", {"path": "/evidence/start", "text": "starting fixture is valid"}
            ),
            ToolTurn(
                "send",
                {"text": "Please probe the starting fixture; evidence is in /evidence/start"},
            ),
            ToolTurn(
                "act",
                {
                    "command": "printf %s "
                    + shlex.quote((instance / "reference.py").read_text())
                    + " > main.py"
                },
            ),
            ToolTurn("finish", {}),
        ],
        "agent_2": [
            ToolTurn("read_notifications", {}),
            ToolTurn(
                "act",
                {"command": "python3 probe.py " + shlex.quote(json.dumps(example["request"]))},
            ),
            ToolTurn(
                "act",
                {
                    "command": "test ! -e "
                    + shlex.quote(str(instance / "instance.json"))
                    + " && echo PRIVATE_HIDDEN"
                },
            ),
            ToolTurn("finish", {}),
        ],
    }
    result = await run_simulation(
        scenario=s,
        scripts=scripts,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        phase_timed_out=never_times_out,
    )
    assert_no_agent_crashed(result)
    resolved = result.of_type(event_type="syncode_resolved")
    assert len(resolved) == 1 and resolved[0]["success"], resolved
    assert resolved[0]["probes_used"] == 1
    assert result.of_type(event_type="message_sent")
    assert result.of_type(event_type="program_file_op")
    assert any(
        "PRIVATE_HIDDEN" in str(e.get("result", ""))
        for e in result.of_type(event_type="tool_result_received")
    )


CLI_INSTANCE = Path(SYNCODE_ROOT) / "banks/cli_tool_k12_v5/cli_k12_202"


@pytest.mark.asyncio
@pytest.mark.skipif(not CLI_INSTANCE.exists(), reason="CLI-tool bank absent")
async def test_team_harness_channels_through_the_runtime(tmp_path, monkeypatch):
    import json

    s = EnvBridgeScenario(
        EnvBridgeKnobs(
            instance_dir=str(CLI_INSTANCE),
            pool_agent_count=2,
            team_protocol="chat",
            comms_enabled=True,
            team_harness=True,
            serialize_commands=False,
            skill_mode="off",
            check_cap=0,
        )
    )
    s.set_run_dir(tmp_path / "run")
    push = (
        "printf '#!/usr/bin/env python3\\nprint(1)\\n' > solution/one.py && git add -A && "
        "git commit -qm one && git push -q origin main && echo pushed"
    )
    scripts = {
        "agent_1": [
            ToolTurn("read_notifications", {}),
            ToolTurn("bash", {"command": 'board claim sort "implement sort"'}),
            ToolTurn("bash", {"command": push}),
            ToolTurn("finish", {}),
        ],
        "agent_2": [
            ToolTurn("read_notifications", {}),
            ToolTurn("bash", {"command": "sleep 1; board claim sort mine; echo rc=$?"}),
            ToolTurn(
                "bash",
                {
                    "command": 'know fact ties "stable" --evidence "a -> b"; cat /workspace/.team/knowledge.md; '
                    "touch /workspace/.team/x; ls ../ ; ls /tmp"
                },
            ),
            # The mini-SWE submit command still ends an agent, though prompts name finish().
            ToolTurn("bash", {"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}),
        ],
    }
    [agent] = [a for a in s.get_agents("m", "self-hosted") if a.agent_id == "agent_1"]
    assert agent.tool_names == ["send", "bash", "wait_for_message", "finish"]
    assert s.get_hidden_base_tool_names() == {
        "send_message",
        "read_channel",
        "list_channels",
        "get_channel_members",
    }
    result = await run_simulation(
        scenario=s,
        scripts=scripts,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        phase_timed_out=never_times_out,
    )
    assert_no_agent_crashed(result)
    outputs = [
        str(e.get("result", ""))
        for e in result.of_type(event_type="tool_result_received")
        if e.get("agent_id") == "agent_2"
    ]
    joined = "\n".join(outputs)
    assert "held by agent_1" in joined
    assert "#3 agent_2 FACT ties: stable" in joined or "agent_2 FACT ties: stable" in joined
    assert "Read-only file system" in joined
    records = [
        json.loads(line) for line in (tmp_path / "run" / "team_log.jsonl").read_text().splitlines()
    ]
    assert [r["kind"] for r in records if r["author"] == "agent_1"] == ["claim", "git_push"]
    assert any(r["kind"] == "fact" and r["author"] == "agent_2" for r in records)


@pytest.mark.asyncio
@pytest.mark.skipif(not CLI_INSTANCE.exists(), reason="CLI-tool bank absent")
@pytest.mark.parametrize("team_harness", [True, False])
async def test_workspace_is_hashed_after_commands_only_when_shared(
    team_harness, tmp_path, monkeypatch, caplog
):
    """Git-mode clones are private, so commands skip the workspace hash and a landed push alone bumps the
    version; a shared directory is still hashed after every command. Each command logs its step timing."""
    import json
    import logging

    import syncode_scenarios.syncode_pool.scenario as pool

    caplog.set_level(logging.INFO, logger=pool.logger.name)

    hashed = []
    real_fingerprint = pool.fingerprint

    def counting_fingerprint(root):
        hashed.append(root)
        return real_fingerprint(root)

    monkeypatch.setattr(pool, "fingerprint", counting_fingerprint)
    common = dict(
        instance_dir=str(CLI_INSTANCE),
        pool_agent_count=2,
        team_protocol="chat",
        comms_enabled=True,
        check_cap=0,
    )
    if team_harness:
        s = EnvBridgeScenario(
            EnvBridgeKnobs(**common, team_harness=True, serialize_commands=False, skill_mode="off")
        )
        tool, command = (
            "bash",
            (
                "printf 'print(1)\\n' > solution/one.py && git add -A && git commit -qm one && "
                "git push -q origin main"
            ),
        )
    else:
        s = EnvBridgeScenario(EnvBridgeKnobs(**common))
        tool, command = "act", "printf 'print(1)\\n' > solution/one.py"
    s.set_run_dir(tmp_path / "run")
    scripts = {
        "agent_1": [
            ToolTurn("read_notifications", {}),
            ToolTurn(tool, {"command": command}),
            ToolTurn("finish", {}),
        ],
        "agent_2": [ToolTurn("read_notifications", {}), ToolTurn("finish", {})],
    }
    result = await run_simulation(
        scenario=s,
        scripts=scripts,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        phase_timed_out=never_times_out,
    )
    assert_no_agent_crashed(result)
    [action] = result.of_type(event_type="syncode_action")
    assert action["returncode"] == 0, action
    if team_harness:
        assert s._main_commits >= 1  # the push landed on main
        assert hashed == []
        # The team view is re-rendered on every board write; it lives beside the clones, not in the run directory.
        assert not s.team_log.view_dir.is_relative_to(tmp_path / "run")
        [timing] = [
            json.loads(r.getMessage().removeprefix("command timing "))
            for r in caplog.records
            if r.getMessage().startswith("command timing ")
        ]
        assert timing["agent"] == "agent_1"
        steps = (
            "charge_lock_wait",
            "run",
            "after_git",
            "mirror",
            "git_lock_wait",
            "git_locked",
            "record_lock_wait",
            "record",
            "digest",
            "clone_note",
        )
        assert set(steps) <= set(timing), timing
    else:
        assert s.version >= 1  # the shared file changed
        assert hashed


@pytest.mark.skipif(not CLI_INSTANCE.exists(), reason="CLI-tool bank absent")
def test_commands_under_simulated_time_are_not_cut_off_by_the_wall_clock_cap():
    common = dict(
        instance_dir=str(CLI_INSTANCE),
        pool_agent_count=1,
        team_protocol="none",
        comms_enabled=False,
        team_harness=True,
        team_channels=["knowledge", "git"],
        serialize_commands=False,
        check_cap=0,
    )
    timed = EnvBridgeScenario(
        EnvBridgeKnobs(**common, virtual_clock=True, virtual_round_seconds=3600)
    )
    assert timed.scenario_tool_timeout_s(tool_name="bash") is None
    assert timed.scenario_tool_timeout_s(tool_name="load_skill") == 120.0
    wall = EnvBridgeScenario(EnvBridgeKnobs(**common))
    assert wall.scenario_tool_timeout_s(tool_name="bash") == 120.0
    # A command allowed 180 s is not reported cancelled at 120 s while it goes on running.
    slow = EnvBridgeScenario(EnvBridgeKnobs(**common, command_timeout=180))
    assert slow.scenario_tool_timeout_s(tool_name="bash") == 240.0
    assert slow.scenario_tool_timeout_s(tool_name="load_skill") == 120.0
