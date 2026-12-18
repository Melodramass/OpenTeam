"""Peer status in the team harness: push checks, wip mirrors, intents and rewrite notes, through the runtime."""

import inspect
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic_ai.messages import ToolCallPart
from syncode_scenarios.env_bridge.knobs import EnvBridgeKnobs
from syncode_scenarios.env_bridge.scenario import EnvBridgeScenario
from syncode_scenarios.syncode_pool.knobs import SYNCODE_ROOT

from glossogen.event_parsing import parse_event
from glossogen.message_history_builder import build_message_history
from glossogen.team_workspace.directory_archive import extract_archive
from glossogen.team_workspace.git_workspace import WipStatus
from glossogen.team_workspace.team_log import RULE_FACT_USAGE, TeamLog
from glossogen.testing import ToolTurn, assert_no_agent_crashed, never_times_out, run_simulation

CLI_INSTANCE = Path(SYNCODE_ROOT) / "banks/cli_tool_k12_v5/cli_k12_202"
pytestmark = pytest.mark.skipif(not CLI_INSTANCE.exists(), reason="CLI-tool bank absent")


def team(**extra):
    knobs = dict(
        instance_dir=str(CLI_INSTANCE),
        pool_agent_count=2,
        team_protocol="chat",
        comms_enabled=True,
        team_harness=True,
        serialize_commands=False,
        skill_mode="off",
        check_cap=0,
    )
    knobs.update(extra)
    return EnvBridgeScenario(EnvBridgeKnobs(**knobs))


def commit(name, lines=1):
    body = "\\n".join(f"line {i}" for i in range(lines))
    return f"printf '{body}\\n' > solution/{name}.txt && git add -A && git commit -qm {name}"


async def run(s, scripts, tmp_path, monkeypatch):
    s.set_run_dir(tmp_path / "run")
    for script in scripts.values():
        script.insert(0, ToolTurn("read_notifications", {}))
        script.append(ToolTurn("finish", {}))
    result = await run_simulation(
        scenario=s,
        scripts=scripts,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        phase_timed_out=never_times_out,
    )
    assert_no_agent_crashed(result)
    return result


def results_of(result, agent):
    return [
        json.loads(e["result"])
        for e in result.of_type(event_type="tool_result_received")
        if e.get("agent_id") == agent
        and e.get("tool_name") == "bash"
        and str(e.get("result", "")).startswith("{")
    ]


def racing_pushes():
    """Both agents commit on the same base and push with the output cut, then pull and push again.

    Whichever push reaches origin second is refused, so exactly one agent's first push does not land.
    """
    return {
        agent: [
            ToolTurn(
                "bash",
                {
                    "command": commit(agent)
                    + "; git push -q origin main 2>&1 | tail -1; echo pushed",
                    "intent": f"add {agent}",
                },
            ),
            ToolTurn(
                "bash",
                {
                    "command": "git pull -q --rebase origin main && git push -q origin main; echo ok",
                    "intent": f"land {agent}",
                },
            ),
        ]
        for agent in ("agent_1", "agent_2")
    }


def assert_one_push_reported_missing(result):
    firsts, seconds = [], []
    for agent in ("agent_1", "agent_2"):
        first, second = results_of(result, agent)
        assert first["result"]["returncode"] == 0, "the cut-off output hides the rejection"
        firsts.append((agent, first))
        seconds.append(second)
    missing = [
        (agent, first)
        for agent, first in firsts
        if "did not reach origin/main" in str(first.get("reminders"))
    ]
    assert len(missing) == 1, firsts
    agent, first = missing[0]
    assert (
        first["reminders"][0].startswith("Your push did not reach origin/main")
        and agent in first["reminders"][0]
    )
    assert not any("did not reach" in str(second.get("reminders")) for second in seconds)


@pytest.mark.asyncio
async def test_a_push_that_did_not_land_is_reported_even_with_its_output_cut(tmp_path, monkeypatch):
    s = team()
    result = await run(s, racing_pushes(), tmp_path, monkeypatch)
    assert_one_push_reported_missing(result)
    records = [
        json.loads(line) for line in (tmp_path / "run" / "team_log.jsonl").read_text().splitlines()
    ]
    assert sorted(r["author"] for r in records if r["kind"] == "git_push") == ["agent_1", "agent_2"]


@pytest.mark.asyncio
async def test_unpushed_commits_are_mirrored_to_wip_and_listed_for_teammates(tmp_path, monkeypatch):
    s = team()
    scripts = {
        "agent_1": [
            ToolTurn("wait_for_message", {}),
            ToolTurn(
                "bash",
                {
                    "command": "git fetch -q origin && git log --format=%s origin/main..origin/wip/agent_2",
                    "intent": "check what agent_2 has",
                },
            ),
        ],
        "agent_2": [
            ToolTurn("bash", {"command": commit("parser"), "intent": "csv parser: quoted fields"}),
            ToolTurn("send", {"text": "parser committed"}),
        ],
    }
    result = await run(s, scripts, tmp_path, monkeypatch)
    [look] = results_of(result, "agent_1")
    assert look["result"]["output"].strip() == "parser"
    assert "team_table" not in look, "no team table is pushed"
    intents = [
        e["arguments"].get("intent")
        for e in result.of_type(event_type="tool_call_invoked")
        if e["agent_id"] == "agent_2" and e["tool_name"] == "bash"
    ]
    assert intents == ["csv parser: quoted fields"], "the intent is recorded with the call"


@pytest.mark.asyncio
async def test_a_push_that_rewrites_a_teammates_file_says_so(tmp_path, monkeypatch):
    s = team()
    scripts = {
        "agent_1": [
            ToolTurn(
                "bash",
                {
                    "command": commit("table", lines=40) + " && git push -q origin main",
                    "intent": "table writer",
                },
            ),
            ToolTurn("send", {"text": "table writer pushed"}),
        ],
        "agent_2": [
            ToolTurn("wait_for_message", {}),
            ToolTurn(
                "bash",
                {
                    "command": "git pull -q --rebase origin main && "
                    + commit("table")
                    + " && git push -q origin main",
                    "intent": "redo table writer",
                },
            ),
        ],
    }
    await run(s, scripts, tmp_path, monkeypatch)
    records = [
        json.loads(line) for line in (tmp_path / "run" / "team_log.jsonl").read_text().splitlines()
    ]
    pushes = {r["author"]: r["text"] for r in records if r["kind"] == "git_push"}
    assert (
        "[+40 -0: solution/table.txt]" in pushes["agent_1"] and "REWROTE" not in pushes["agent_1"]
    )
    assert "REWROTE 39 lines agent_1 changed last in solution/table.txt" in pushes["agent_2"]


@pytest.mark.asyncio
async def test_a_missing_intent_is_reminded_and_still_runs(tmp_path, monkeypatch):
    s = team()
    scripts = {
        "agent_1": [
            ToolTurn("bash", {"command": "echo hi"}),
            ToolTurn("bash", {"command": "echo again", "intent": "say hi"}),
        ],
        "agent_2": [],
    }
    result = await run(s, scripts, tmp_path, monkeypatch)
    first, second = results_of(result, "agent_1")
    assert first["result"]["output"].strip() == "hi"
    assert any("Give bash an intent" in r for r in first["reminders"])
    assert not any("Give bash an intent" in r for r in second.get("reminders", []))


def test_peer_status_off_keeps_the_old_surface():
    off = team(peer_status=False)
    bash = next(t for t in off.get_mcp_tools() if t.name == "bash")
    assert "intent" not in inspect.signature(bash.executor).parameters
    assert "nobody sees your files until you push" in off.system_prompt("agent_1")
    on = team()
    bash = next(t for t in on.get_mcp_tools() if t.name == "bash")
    assert "intent" in inspect.signature(bash.executor).parameters
    prompt = on.system_prompt("agent_1")
    assert "origin/wip/agent_1" in prompt and "bash(command, intent)" in prompt
    solo = team(
        pool_agent_count=1,
        team_protocol="none",
        comms_enabled=False,
        team_channels=["knowledge", "git"],
    )
    bash = next(t for t in solo.get_mcp_tools() if t.name == "bash")
    assert "intent" not in inspect.signature(bash.executor).parameters


@pytest.mark.asyncio
async def test_concurrent_commands_under_simulated_time_keep_the_push_check(tmp_path, monkeypatch):
    # Concurrent commands need an instance without timed probes.
    instance = tmp_path / "instance"
    shutil.copytree(CLI_INSTANCE, instance)
    config = json.loads((instance / "instance.json").read_text())
    config["probe_seconds"] = 0
    (instance / "instance.json").write_text(json.dumps(config))
    s = team(
        instance_dir=str(instance),
        virtual_clock=True,
        virtual_round_seconds=3600,
        concurrent_commands=True,
    )
    result = await run(s, racing_pushes(), tmp_path, monkeypatch)
    assert_one_push_reported_missing(result)
    assert all(s._wip[agent].ahead == 0 for agent in ("agent_1", "agent_2")), (
        "landed work leaves nothing on wip"
    )


@pytest.mark.asyncio
async def test_per_agent_time_keeps_the_push_check_and_charges_each_agent_its_own_time(
    tmp_path, monkeypatch
):
    instance = tmp_path / "instance"
    shutil.copytree(CLI_INSTANCE, instance)
    config = json.loads((instance / "instance.json").read_text())
    config["probe_seconds"] = 0
    (instance / "instance.json").write_text(json.dumps(config))
    s = team(
        instance_dir=str(instance),
        virtual_clock=True,
        virtual_round_seconds=3600,
        concurrent_commands=True,
        virtual_time_per_agent=True,
    )
    result = await run(s, racing_pushes(), tmp_path, monkeypatch)
    assert_one_push_reported_missing(result)
    assert all(s._wip[agent].ahead == 0 for agent in ("agent_1", "agent_2")), (
        "landed work leaves nothing on wip"
    )
    times = s.runtime.virtual_clock.agent_times()
    assert set(times) == {"agent_1", "agent_2"} and all(t > 0 for t in times.values())
    assert s.virtual_elapsed == round(max(times.values()), 1), (
        "the episode reports the team frontier"
    )


@pytest.mark.asyncio
async def test_snapshots_and_the_end_state_reach_the_run_directory_as_archives(
    tmp_path, monkeypatch
):
    s = team(virtual_clock=True, virtual_round_seconds=3600)
    push = commit("one") + " && git push -q origin main && echo scratch > /tmp/note; echo ok"
    scripts = {
        "agent_1": [ToolTurn("bash", {"command": push, "intent": "push one"})],
        "agent_2": [],
    }
    await run(s, scripts, tmp_path, monkeypatch)
    snapshots = sorted((tmp_path / "run" / "snapshots").iterdir())
    assert len(snapshots) == 1 and snapshots[0].name.endswith(".tar.gz"), (
        "one archive per main snapshot"
    )
    snapshot = extract_archive(archive=snapshots[0], directory=tmp_path / "snapshot")
    assert (snapshot / "solution" / "one.txt").exists()
    syncode = tmp_path / "run" / "syncode"
    for name in (
        "checkpoint/team.tar.gz",
        "checkpoint/tmp.tar.gz",
        "checkpoint/state.json",
        "origin.git.tar.gz",
        "final_main.tar.gz",
    ):
        assert (syncode / name).exists(), name
    assert not (syncode / "origin.git").exists() and not (syncode / "final_main").exists()
    final = extract_archive(archive=syncode / "final_main.tar.gz", directory=tmp_path / "final")
    assert (final / "solution" / "one.txt").exists()
    agent_tmp = extract_archive(
        archive=syncode / "checkpoint" / "tmp.tar.gz", directory=tmp_path / "agent_tmp"
    )
    assert (agent_tmp / "agent_1" / "note").read_text() == "scratch\n"
    assert json.loads((syncode / "result.json").read_text())["grade"] is not None
    assert s._local_dir is None, "the node-local scratch is removed once the episode is graded"


def test_skills_mention_wip_and_intent_only_with_peer_status():
    on = team(skill_mode="index")
    assert "- intent:" in on.skills.index()
    git = on.skills.load("agent_1", "git_workspace", reason="test")[0]["text"]
    assert "origin/main..origin/wip/agent_2" in git and "uncommitted edits included" in git
    assert "never push there yourself" in git
    off = team(skill_mode="index", peer_status=False)
    assert "- intent:" not in off.skills.index()
    git = off.skills.load("agent_1", "git_workspace", reason="test")[0]["text"]
    assert "wip" not in git and "teammates cannot see your files until you push" in git


def test_delm_opening_gives_the_first_agent_the_queue_and_the_others_directions():
    s = team(pool_agent_count=5, opening="delm", skill_mode="index")
    prompts = {agent: s.system_prompt(agent) for agent in s.seats}
    assert all("Only agent_1 creates the initial items" in p for p in prompts.values())
    assert "Claim your own piece and add independently actionable work" in prompts["agent_1"]
    assert "inspect the actual entry point" in prompts["agent_2"]
    assert "identify existing components" in prompts["agent_3"]
    assert "unresolved design assumption" in prompts["agent_4"]
    assert "inspect the actual entry point" in prompts["agent_5"], (
        "directions cycle after the third"
    )
    assert 'board add KEY "WHAT"' in s.skills.load("agent_2", "board", reason="test")[0]["text"]
    free = team(pool_agent_count=3)
    assert "initial items" not in free.system_prompt("agent_1")


@pytest.mark.asyncio
async def test_uncommitted_edits_reach_the_wip_mirror(tmp_path, monkeypatch):
    s = team()
    scripts = {
        "agent_1": [
            ToolTurn("wait_for_message", {}),
            ToolTurn(
                "bash",
                {
                    "command": "git fetch -q origin && git diff --name-only origin/main...origin/wip/agent_2 "
                    "&& git status --porcelain",
                    "intent": "look at agent_2's wip",
                },
            ),
        ],
        "agent_2": [
            ToolTurn(
                "bash",
                {
                    "command": "printf 'x\\n' > solution/templates.py && git status --porcelain",
                    "intent": "template engine parser",
                },
            ),
            ToolTurn("send", {"text": "started templates"}),
        ],
    }
    result = await run(s, scripts, tmp_path, monkeypatch)
    [look] = results_of(result, "agent_1")
    assert look["result"]["output"].strip() == "solution/templates.py", (
        "agent_1's own clone stays clean"
    )
    [mine] = results_of(result, "agent_2")
    assert mine["result"]["output"].strip() == "?? solution/templates.py", (
        "the snapshot leaves the index alone"
    )


@pytest.mark.asyncio
async def test_a_push_to_another_branch_is_named_as_such(tmp_path, monkeypatch):
    s = team()
    scripts = {
        "agent_1": [
            ToolTurn(
                "bash",
                {
                    "command": commit("reader") + " && git push -q origin HEAD:wip/agent_1",
                    "intent": "share reader",
                },
            )
        ],
        "agent_2": [],
    }
    result = await run(s, scripts, tmp_path, monkeypatch)
    [first] = results_of(result, "agent_1")
    assert first["reminders"][0].startswith("Your push went to wip/agent_1, not main")
    assert "git push origin HEAD:main" in first["reminders"][0]


def tool_results(result, agent, tool):
    return [
        str(e["result"])
        for e in result.of_type(event_type="tool_result_received")
        if e.get("agent_id") == agent and e.get("tool_name") == tool
    ]


@pytest.mark.asyncio
async def test_finish_gives_the_seat_a_new_agent_without_the_note(tmp_path, monkeypatch):
    # A scripted model answers in microseconds, so the new agent's first read_notifications lands inside the
    # window that catches calls issued alongside others; switched off, as the round-gated harness does.
    monkeypatch.setattr("glossogen.runtime.mcp_tools.PARALLEL_DETECTION_WINDOW_SECONDS", 0.0)
    s = team(handoffs_per_seat=1)
    scripts = {
        "agent_1": [
            ToolTurn(
                "bash",
                {"command": commit("draft") + " && echo scratch > /tmp/note", "intent": "draft"},
            ),
            ToolTurn("finish", {"note": "draft.txt was never pushed"}),
            ToolTurn("read_notifications", {}),
            ToolTurn(
                "bash",
                {"command": "git log --format=%s; ls solution; ls /tmp", "intent": "look around"},
            ),
        ],
        "agent_2": [],
    }
    result = await run(s, scripts, tmp_path, monkeypatch)
    cards = tool_results(result, "agent_1", "read_notifications")
    assert len(cards) == 2 and all(s.task_text.splitlines()[0] in card for card in cards)
    assert all("draft.txt was never pushed" not in card for card in cards), (
        "the new agent gets no note"
    )
    assert [e["agent_id"] for e in result.of_type(event_type="injection_delivered")].count(
        "agent_1"
    ) == 2
    _draft, look = results_of(result, "agent_1")
    # Only the seed commit and the seed's solution/tabkit: no draft commit, nothing in /tmp. The sandbox's mount
    # of origin (under the host's /tmp) leaves an empty program_probe_* mountpoint in every agent's /tmp.
    listed = [
        word for word in look["result"]["output"].split() if not word.startswith("program_probe_")
    ]
    assert listed == ["Task", "start", "tabkit"], "a fresh clone of main, an empty /tmp"
    # The allowance is one new agent per seat, so each seat's second finish() parks and the run ends.
    rows = [
        json.loads(line) for line in (tmp_path / "run" / "refreshes.jsonl").read_text().splitlines()
    ]
    rows = {r["agent"]: r for r in rows}
    assert {a: (r["refresh"], r["note"]) for a, r in rows.items()} == {
        "agent_1": (1, "draft.txt was never pushed"),
        "agent_2": (1, ""),
    }
    assert rows["agent_1"]["dropped_unpushed_commits"] == 1
    # The retired clone and /tmp reach the run directory as one archive per seat and handoff.
    archive = Path(rows["agent_1"]["retired"])
    assert archive == tmp_path / "run" / "retired" / "agent_1_1.tar.gz"
    retired = extract_archive(archive=archive, directory=tmp_path / "retired_agent_1")
    assert (retired / "clone" / "solution" / "draft.txt").exists() and (
        retired / "tmp" / "note"
    ).exists()
    assert s._summary("test")["refreshes"] == {"agent_1": 1, "agent_2": 1}
    # A --resume rebuilds the seat's history from the new agent's turns only.
    events = [parse_event(e) for e in result.events]
    history = build_message_history(
        events=events,
        agent_id="agent_1",
        system_prompt="system",
        target_timestamp=datetime.now(UTC),
        cutoff_round=None,
        tool_calls_only=False,
        channel_visibility={},
        filter_below_round=None,
        split_parallel_tool_calls=True,
    )
    intents = [
        part.args_as_dict().get("intent")
        for message in history
        for part in message.parts
        if isinstance(part, ToolCallPart) and part.tool_name == "bash"
    ]
    assert intents == ["look around"]
    # The checkpoint keeps the per-seat count, so a resumed run neither resets the allowance nor reuses retired/.
    checkpoint = tmp_path / "checkpoint"
    # The episode's repositories are gone after the run; only the state file matters here.
    monkeypatch.setattr(s.git, "save", lambda archive: archive)
    s._save_checkpoint(dest=checkpoint, phase="end", trigger="all_agents_finished", event_id=None)
    state = json.loads((checkpoint / "state.json").read_text())
    assert state["refreshes"] == {"agent_1": 1, "agent_2": 1}
    s._refreshes = {}
    s._restore_state(state)
    assert s._refreshes == {"agent_1": 1, "agent_2": 1}


def test_finish_explains_the_new_agent_only_with_an_allowance():
    on, off = team(handoffs_per_seat=2), team()
    finish = {t.name: t for t in on.get_mcp_tools()}["finish"]
    assert (
        "a new agent takes your seat" in finish.description
        and "After 2 new agents" in finish.description
    )
    assert "new agent" not in {t.name: t for t in off.get_mcp_tools()}["finish"].description
    assert "handoff" not in {t.name for t in on.get_mcp_tools()}
    assert "not just your part: a new agent then takes your seat" in on._team_prompt(
        "agent_1", ["agent_2"]
    )
    assert "new agent" not in off._team_prompt("agent_1", ["agent_2"])


def test_handoff_needs_the_team_harness():
    with pytest.raises(ValueError, match="handoffs_per_seat needs the team harness"):
        EnvBridgeKnobs(
            instance_dir=str(CLI_INSTANCE),
            pool_agent_count=1,
            team_protocol="none",
            comms_enabled=False,
            team_harness=False,
            serialize_commands=False,
            skill_mode="off",
            check_cap=0,
            handoffs_per_seat=1,
        )


def _scenario_with_log(pool_agent_count):
    s = team(pool_agent_count=pool_agent_count)
    channels = frozenset({"message", "board", "knowledge", "git"})
    s.team_log = TeamLog(
        private=False,
        seats=s.seats,
        channels=channels,
        clock=lambda: 0.0,
        push_mode="files",
        digest_chars=1500,
        view_dir=None,
        fact_usage=RULE_FACT_USAGE,
        queue=False,
    )
    return s


def test_two_seats_changing_one_file_are_told_once():
    s = _scenario_with_log(pool_agent_count=3)
    after = {
        "agent_1": WipStatus(ahead=1, uncommitted=False, files=["solution/a.py"]),
        "agent_2": WipStatus(ahead=0, uncommitted=True, files=["solution/a.py", "tests/t.py"]),
        "agent_3": WipStatus(ahead=0, uncommitted=True, files=["tests/t.py"]),
    }
    s._tell_overlaps(before={}, after=after)
    assert s.team_log.notices["agent_1"] == [
        'Teammates also changing a.py: agent_2 (uncommitted edits). `send(to=["@a.py"])` reaches everyone on it.'
    ]
    assert s.team_log.notices["agent_2"] == [
        "agent_1 (1 unpushed commit(s)) started changing a.py, which you change or claim."
    ]
    assert s.team_log.notices["agent_3"] == [], "files outside the deliverable are not grouped"
    s.team_log.notices = {seat: [] for seat in s.seats}
    s._tell_overlaps(before={}, after=after)
    assert all(not lines for lines in s.team_log.notices.values()), "once per pair and file"


def test_a_file_group_is_the_teammates_changing_or_lately_pushing_the_file():
    s = _scenario_with_log(pool_agent_count=3)
    s._wip = {
        "agent_1": WipStatus(ahead=0, uncommitted=True, files=["solution/a.py"]),
        "agent_2": WipStatus(ahead=1, uncommitted=False, files=["solution/a.py"]),
    }
    s.team_log.git_push(author="agent_3", commit="abc1234", subject="b", files=["solution/b.py"])
    assert s.resolve_recipients(agent_id="agent_1", to=["@a.py"]) == ["agent_2"]
    assert s.resolve_recipients(agent_id="agent_1", to=["@solution/b.py", "agent_2"]) == [
        "agent_3",
        "agent_2",
    ]
    with pytest.raises(ValueError, match="nobody else is changing c.py, holds it in a claim"):
        s.resolve_recipients(agent_id="agent_1", to=["@c.py"])


@pytest.mark.asyncio
async def test_send_to_a_file_reaches_the_teammate_changing_it(tmp_path, monkeypatch):
    s = team(pool_agent_count=3)
    scripts = {
        "agent_1": [
            ToolTurn("wait_for_message", {}),
            ToolTurn("send", {"text": "templates use $var$", "to": ["@templates.py"]}),
        ],
        "agent_2": [
            ToolTurn(
                "bash", {"command": "printf 'x\\n' > solution/templates.py", "intent": "templates"}
            ),
            ToolTurn("send", {"text": "started templates"}),
        ],
        "agent_3": [],
    }
    result = await run(s, scripts, tmp_path, monkeypatch)
    sent = [
        json.loads(e["message"]) if isinstance(e["message"], str) else e["message"]
        for e in result.of_type(event_type="message_sent")
    ]
    [to_file] = [
        m
        for m in sent
        if m.get("text") == "templates use $var$" or m.get("content") == "templates use $var$"
    ]
    assert to_file["recipient_agent_ids"] == ["agent_2"]


def test_a_claimed_file_joins_its_holder_to_the_group_and_is_noted_to_whoever_starts_on_it():
    s = _scenario_with_log(pool_agent_count=3)
    s.team_log.deliverable = "solution/"
    s.team_log.handle(
        agent="agent_3", tool="board", argv=["claim", "parser", "csv parser", "--files", "parse.py"]
    )
    assert s.resolve_recipients(agent_id="agent_1", to=["@parse.py"]) == ["agent_3"]
    s._tell_overlaps(
        before={},
        after={"agent_1": WipStatus(ahead=0, uncommitted=True, files=["solution/parse.py"])},
    )
    assert s.team_log.notices["agent_1"] == [
        "parse.py is named in a teammate's claim: agent_3 (claim parser). "
        '`send(to=["@parse.py"])` to split the work.'
    ]
    assert s.team_log.notices["agent_3"] == [
        "agent_1 (uncommitted edits) started changing parse.py, which you change or claim."
    ]


def test_your_clone_reports_unpushed_work_when_a_mark_is_first_reached():
    from types import SimpleNamespace

    s = _scenario_with_log(pool_agent_count=2)
    state = {"dirty": 3, "ahead": 1, "now": 0.0}
    s._team_clock = lambda: state["now"]

    def note(payload, failed):
        # The status is read after each command in the worker thread; here it is set by hand.
        s._clone_status["agent_1"] = SimpleNamespace(
            uncommitted_files=state["dirty"], unpushed_commits=state["ahead"]
        )
        s._clone_note(agent_id="agent_1", payload=payload, failed=failed)

    payload = {}
    note(payload=payload, failed=False)
    assert "your_clone" not in payload, "no mark reached yet"
    state["now"] = 1800.0
    note(payload=payload, failed=False)
    assert payload["your_clone"] == (
        "solution/: 3 file(s) changed and not committed, 1 commit(s) not pushed to "
        "origin/main, for 1800 s. Only origin/main is graded."
    )
    again = {}
    state["now"] = 1900.0
    note(payload=again, failed=False)
    assert "your_clone" not in again, "once per mark"
    note(payload=again, failed=True)
    assert "your_clone" in again, "a failed push always shows it"
    state["dirty"], state["ahead"] = 0, 0
    note(payload={}, failed=False)
    assert "agent_1" not in s._unshared_since, "a clean clone resets the clock"


def test_no_command_limit_leaves_out_the_count():
    s = team(team_action_limit=None)
    assert s.actions_remaining(agent_id="agent_1") is None
    assert (
        s.get_early_round_end_trigger() is None
        or s.get_early_round_end_trigger() != "actions_exhausted"
    )
    prompt = s._team_prompt("agent_1", ["agent_2"])
    assert "commands across the team" not in prompt
    with pytest.raises(ValueError, match="needs team_harness"):
        EnvBridgeKnobs(
            instance_dir=str(CLI_INSTANCE),
            pool_agent_count=2,
            team_protocol="chat",
            comms_enabled=True,
            team_harness=False,
            skill_mode="off",
            check_cap=0,
            team_action_limit=None,
        )
