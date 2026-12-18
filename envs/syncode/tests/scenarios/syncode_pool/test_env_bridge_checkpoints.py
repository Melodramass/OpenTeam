"""Checkpoints saved during the round, resuming from them, grade-only segments and wall-clock snapshots."""

import asyncio
import json
import time
from pathlib import Path

import pytest
from syncode_scenarios.env_bridge.checkpoint_resume import (
    CHECKPOINT_PAUSE_ALLOWANCE_SECONDS,
    cut_run_at_checkpoint,
    read_checkpoint,
)
from syncode_scenarios.env_bridge.events import SyncodeCheckpointSaved
from syncode_scenarios.env_bridge.knobs import EnvBridgeKnobs
from syncode_scenarios.env_bridge.scenario import AGENT_TMP_CACHES, EnvBridgeScenario
from syncode_scenarios.syncode_pool.knobs import SYNCODE_ROOT

from glossogen.team_workspace.directory_archive import extract_archive, write_archive
from glossogen.team_workspace.run_dir_archiver import RunDirArchiver
from glossogen.testing import ToolTurn, assert_no_agent_crashed, never_times_out, run_simulation

CLI_INSTANCE = Path(SYNCODE_ROOT) / "banks/cli_tool_k12_v5/cli_k12_202"
needs_bank = pytest.mark.skipif(not CLI_INSTANCE.exists(), reason="CLI-tool bank absent")


def knobs(**extra):
    values = dict(
        instance_dir=str(CLI_INSTANCE),
        pool_agent_count=2,
        team_protocol="chat",
        comms_enabled=True,
        team_harness=True,
        serialize_commands=False,
        skill_mode="off",
        check_cap=0,
    )
    values.update(extra)
    return EnvBridgeKnobs(**values)


def push(name):
    return (
        f"printf 'x\\n' > solution/{name}.txt && git add -A && git commit -qm {name} "
        "&& git push -q origin main; echo ok"
    )


async def run(scenario, run_dir, scripts, tmp_path, monkeypatch):
    scenario.set_run_dir(run_dir)
    for script in scripts.values():
        script.insert(0, ToolTurn("read_notifications", {}))
        script.append(ToolTurn("finish", {}))
    result = await run_simulation(
        scenario=scenario,
        scripts=scripts,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        phase_timed_out=never_times_out,
    )
    assert_no_agent_crashed(result)
    return result


def save_once_after_first_push(scenario, monkeypatch):
    """Make one mid-round checkpoint due as soon as a push lands on main, instead of after a wall interval."""
    landed = asyncio.Event()
    loops = []
    original = scenario._after_git_command_locked

    def after_git_command_locked(agent_id, first_probe, command):
        moved = original(agent_id=agent_id, first_probe=first_probe, command=command)
        if moved:  # runs in a worker thread
            loops[0].call_soon_threadsafe(landed.set)
        return moved

    calls = []

    async def due():
        calls.append(1)
        if len(calls) == 1:
            await landed.wait()
            return True
        await scenario._checkpoint_stop.wait()
        return False

    async def save(settle_seconds, lock_wait_seconds):
        _ = settle_seconds, lock_wait_seconds
        await original_save(settle_seconds=0.0, lock_wait_seconds=60.0)

    original_save = scenario.save_mid_checkpoint
    monkeypatch.setattr(scenario, "_after_git_command_locked", after_git_command_locked)
    monkeypatch.setattr(scenario, "_wait_for_checkpoint_due", due)
    monkeypatch.setattr(scenario, "save_mid_checkpoint", save)
    original_advanced = scenario.on_round_advanced

    async def on_round_advanced(round_number):
        loops.append(asyncio.get_running_loop())
        await original_advanced(round_number=round_number)

    monkeypatch.setattr(scenario, "on_round_advanced", on_round_advanced)


def test_checkpoints_during_the_round_are_for_wall_clock_team_episodes():
    with pytest.raises(ValueError, match="virtual_clock off"):
        knobs(checkpoint_interval_s=60, virtual_clock=True, virtual_round_seconds=600)
    with pytest.raises(ValueError, match="team harness"):
        EnvBridgeKnobs(
            instance_dir=str(CLI_INSTANCE),
            pool_agent_count=1,
            team_protocol="none",
            comms_enabled=False,
            check_cap=0,
            grade_only=True,
        )
    assert knobs(checkpoint_interval_s=60).checkpoint_interval_s == 60


@needs_bank
async def test_a_mid_round_checkpoint_stops_idle_agents_while_it_waits_for_a_busy_one():
    s = EnvBridgeScenario(knobs())
    busy, idle = s._agent_locks["agent_1"], s._agent_locks["agent_2"]
    await busy.acquire()  # agent_1's command is still running
    s.closed = True  # the save returns once it holds every lock
    save = asyncio.create_task(s.save_mid_checkpoint(settle_seconds=0.0, lock_wait_seconds=60.0))
    for _ in range(3):
        await asyncio.sleep(0)
    assert idle.locked(), "agent_2 cannot start a command while the save waits for agent_1"
    assert not save.done()
    busy.release()
    await save
    assert not busy.locked() and not idle.locked()


@needs_bank
async def test_a_mid_round_checkpoint_does_not_wait_past_its_bound_for_a_busy_agent():
    s = EnvBridgeScenario(knobs())
    busy, idle = s._agent_locks["agent_1"], s._agent_locks["agent_2"]
    await busy.acquire()  # agent_1's command never ends within the bound
    s.closed = True  # the save returns once it has the locks it could get
    await s.save_mid_checkpoint(settle_seconds=0.0, lock_wait_seconds=0.0)
    assert busy.locked(), "the checkpoint must not release a lock it never took"
    assert not idle.locked()
    busy.release()


@needs_bank
async def test_commands_run_in_a_thread_pool_sized_to_the_team(tmp_path, monkeypatch):
    s = EnvBridgeScenario(knobs())
    pools = []
    original = s.on_round_advanced

    async def on_round_advanced(round_number):
        await original(round_number=round_number)
        pools.append(asyncio.get_running_loop()._default_executor)

    monkeypatch.setattr(s, "on_round_advanced", on_round_advanced)
    await run(
        scenario=s,
        run_dir=tmp_path / "run",
        scripts={"agent_1": [], "agent_2": []},
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
    )
    assert pools and pools[0]._max_workers == 64  # the floor; a 128-seat team gets 256


@needs_bank
@pytest.mark.asyncio
async def test_a_mid_round_checkpoint_saves_the_clones_and_marks_its_place_in_the_log(
    tmp_path, monkeypatch
):
    s = EnvBridgeScenario(knobs(checkpoint_interval_s=1800))
    save_once_after_first_push(scenario=s, monkeypatch=monkeypatch)
    scripts = {
        "agent_1": [
            ToolTurn("bash", {"command": push("one"), "intent": "push one"}),
            ToolTurn(
                "bash", {"command": "echo later > solution/later.txt; echo ok", "intent": "more"}
            ),
        ],
        "agent_2": [],
    }
    result = await run(
        scenario=s,
        run_dir=tmp_path / "run",
        scripts=scripts,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
    )
    syncode = tmp_path / "run" / "syncode"
    saved = sorted((syncode / "checkpoints").iterdir())
    assert len(saved) == 1 and saved[0].name.startswith("wall_")
    state = json.loads((saved[0] / "state.json").read_text())
    assert state["phase"] == "mid" and state["trigger"] is None
    marks = result.of_type(event_type="syncode_checkpoint_saved")
    assert [m["event_id"] for m in marks] == [state["event_id"]]
    assert marks[0]["name"] == saved[0].name
    team = extract_archive(archive=saved[0] / "team.tar.gz", directory=tmp_path / "team")
    assert list(team.rglob("one.txt")), "the pushed file is in the saved repositories"
    # The round's end saved its own checkpoint over the link, with the trigger it ended with.
    end = syncode / "checkpoint"
    assert end.is_dir() and not end.is_symlink()
    end_state = json.loads((end / "state.json").read_text())
    assert end_state["phase"] == "end" and end_state["trigger"] == "all_agents_finished"
    assert len(end_state["checkpoint_seconds"]) == 1
    # The mid-round save stopped the agents; the end-of-round state carries that stop, finished.
    assert 0 < state["paused_seconds"] <= end_state["paused_seconds"]


@needs_bank
@pytest.mark.asyncio
async def test_without_a_virtual_clock_each_push_to_main_is_snapshotted_by_wall_seconds(
    tmp_path, monkeypatch
):
    s = EnvBridgeScenario(knobs())
    scripts = {
        "agent_1": [ToolTurn("bash", {"command": push("one"), "intent": "push"})],
        "agent_2": [],
    }
    await run(
        scenario=s,
        run_dir=tmp_path / "run",
        scripts=scripts,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
    )
    snapshots = sorted((tmp_path / "run" / "snapshots").iterdir())
    assert len(snapshots) == 1 and snapshots[0].name.startswith("0001_")
    snapshot = extract_archive(archive=snapshots[0], directory=tmp_path / "snapshot")
    assert (snapshot / "solution" / "one.txt").exists()


@needs_bank
@pytest.mark.asyncio
async def test_a_snapshot_no_live_grade_needs_leaves_node_local_disk_once_archived(
    tmp_path, monkeypatch
):
    submitted = []
    original_submit = RunDirArchiver.submit

    def submit(self, directory, archive, remove):
        if directory.parent.name == "snapshots":
            submitted.append(remove)
        original_submit(self, directory=directory, archive=archive, remove=remove)

    monkeypatch.setattr(RunDirArchiver, "submit", submit)
    s = EnvBridgeScenario(knobs())  # no wandb tracker, so no snapshot is graded live
    scripts = {
        "agent_1": [
            ToolTurn("bash", {"command": push("one"), "intent": "push"}),
            ToolTurn("bash", {"command": push("two"), "intent": "push"}),
        ],
        "agent_2": [],
    }
    await run(
        scenario=s,
        run_dir=tmp_path / "run",
        scripts=scripts,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
    )
    assert submitted == [True, True]
    assert len(list((tmp_path / "run" / "snapshots").iterdir())) == 2


@needs_bank
@pytest.mark.asyncio
async def test_a_grade_only_segment_ends_as_the_round_did_and_runs_no_command(
    tmp_path, monkeypatch
):
    run_dir = tmp_path / "run"
    first = {
        "agent_1": [ToolTurn("bash", {"command": push("one"), "intent": "push"})],
        "agent_2": [],
    }
    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    await run(
        scenario=EnvBridgeScenario(knobs()),
        run_dir=run_dir,
        scripts=first,
        tmp_path=tmp_path / "first",
        monkeypatch=monkeypatch,
    )
    again = {
        "agent_1": [ToolTurn("bash", {"command": "echo ran > /tmp/ran; echo ok", "intent": "x"})],
        "agent_2": [],
    }
    result = await run(
        scenario=EnvBridgeScenario(knobs(grade_only=True)),
        run_dir=run_dir,
        scripts=again,
        tmp_path=tmp_path / "second",
        monkeypatch=monkeypatch,
    )
    assert not result.of_type(event_type="syncode_action"), "no command ran"
    resolved = result.of_type(event_type="syncode_resolved")
    assert [r["trigger"] for r in resolved] == ["all_agents_finished"]
    assert resolved[0]["grade"], "main was graded again"


def test_a_grade_only_segment_refuses_commands_from_the_start(tmp_path):
    s = EnvBridgeScenario(knobs(grade_only=True))
    s._resumed_phase, s._resumed_trigger = "end", "round_timeout"
    s._round_started, s.closed = time.monotonic(), False  # as on_round_advanced leaves them
    assert s.get_early_round_end_trigger() == "round_timeout"
    assert s._charge_action(agent_id="agent_1") == "Round closed."


def test_a_resumed_wall_clock_segment_ends_when_the_whole_budget_is_used():
    s = EnvBridgeScenario(knobs(max_round_duration_seconds=120))
    s._wall_offset, s.closed = 100.0, False
    s._round_started = time.monotonic() - 30
    assert s._seconds_remaining() < 0
    assert s.get_early_round_end_trigger() == "round_timeout"
    s._round_started = time.monotonic()
    assert s.get_early_round_end_trigger() is None


def test_checkpoint_stops_do_not_count_against_the_time_limit():
    s = EnvBridgeScenario(knobs(max_round_duration_seconds=120))
    s.closed = False
    s._round_started = time.monotonic() - 130
    s._paused_seconds = 20.0
    assert 0 < s._seconds_remaining() <= 10
    assert s.get_early_round_end_trigger() is None
    s._pause_started = time.monotonic() - 15  # a stop in progress counts too
    assert 15 < s._seconds_remaining() <= 25
    s._paused_seconds, s._pause_started = 0.0, None
    assert s.get_early_round_end_trigger() == "round_timeout"
    # The runtime's own wall limit only backs the scenario's check up.
    assert s.get_max_round_duration_seconds() == 120 + CHECKPOINT_PAUSE_ALLOWANCE_SECONDS


def test_a_checkpoint_carries_its_stops_to_the_resumed_segment(tmp_path):
    saved = tmp_path / "syncode" / "checkpoint"
    saved.mkdir(parents=True)
    state = dict(phase="mid", event_id="e", wall_elapsed=500.0, paused_seconds=40.0, snapshots=1)
    (saved / "state.json").write_text(json.dumps(state))
    info = read_checkpoint(run_dir=tmp_path)
    assert info.wall_elapsed - info.paused_seconds == 460.0
    del state["paused_seconds"]  # saved before stops were left out of the time limit
    (saved / "state.json").write_text(json.dumps(state))
    assert read_checkpoint(run_dir=tmp_path).paused_seconds == 0.0


def test_checkpoints_leave_tool_caches_out_of_agents_tmp(tmp_path):
    tmp = tmp_path / "tmp"
    for path in (
        "agent_1/notes.md",
        "agent_1/fresh/src/a.py",
        "agent_1/fresh/src/__pycache__/a.cpython-314.pyc",
        "agent_1/.cache/go-build/00/x",
        "agent_2/check/.pytest_cache/v/x",
    ):
        (tmp / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp / path).write_text("x")
    archive = write_archive(
        directory=tmp, archive=tmp_path / "tmp.tar.gz", exclude=AGENT_TMP_CACHES
    )
    out = extract_archive(archive=archive, directory=tmp_path / "out")
    kept = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
    assert kept == ["agent_1/fresh/src/a.py", "agent_1/notes.md"]


def mid_checkpoint(run_dir, event_id, snapshots):
    saved = run_dir / "syncode" / "checkpoints" / "wall_000100"
    saved.mkdir(parents=True)
    (saved / "state.json").write_text(
        json.dumps(
            dict(
                phase="mid",
                trigger=None,
                event_id=event_id,
                wall_elapsed=100.0,
                snapshots=snapshots,
            )
        )
    )
    (run_dir / "syncode" / "checkpoint").symlink_to(target=Path("checkpoints") / "wall_000100")


def test_resuming_needs_the_log_cut_at_a_mid_round_checkpoint(tmp_path):
    s = EnvBridgeScenario(knobs())
    s.set_run_dir(run_dir=tmp_path)
    mark = SyncodeCheckpointSaved(round_number=1, name="wall_000100", wall_elapsed=100.0)
    later = SyncodeCheckpointSaved(round_number=1, name="wall_000200", wall_elapsed=200.0)
    mid_checkpoint(run_dir=tmp_path, event_id=mark.event_id, snapshots=0)
    with pytest.raises(ValueError, match="cut_run_at_checkpoint"):
        s.restore_state_from_events(events=[mark, later])
    s.restore_state_from_events(events=[later, mark])


def test_cutting_a_run_at_its_checkpoint_keeps_what_it_moves_aside(tmp_path):
    lines = [{"event_id": "a"}, {"event_id": "mark"}, {"event_id": "b"}, {"event_id": "c"}]
    log = tmp_path / "env_bridge.jsonl"
    log.write_text("".join(json.dumps(line) + "\n" for line in lines))
    mid_checkpoint(run_dir=tmp_path, event_id="mark", snapshots=2)
    (tmp_path / "snapshots").mkdir()
    for name in ("0001_10.0", "0002_50.0", "0003_150.0", "0004_160.0"):
        (tmp_path / "snapshots" / f"{name}.tar.gz").write_text(name)
    cut = cut_run_at_checkpoint(run_dir=tmp_path, log_path=log, label="segment1")
    assert [json.loads(line)["event_id"] for line in log.read_text().splitlines()] == ["a", "mark"]
    assert [json.loads(line)["event_id"] for line in cut.log_tail.read_text().splitlines()] == [
        "b",
        "c",
    ]
    assert cut.snapshots_moved == 2
    assert sorted(p.name for p in (tmp_path / "snapshots").iterdir()) == [
        "0001_10.0.tar.gz",
        "0002_50.0.tar.gz",
    ]
    assert len(list((tmp_path / "snapshots_after_segment1").iterdir())) == 2


def test_checkpoints_from_before_mid_round_saves_read_as_end_of_round(tmp_path):
    saved = tmp_path / "syncode" / "checkpoint"
    saved.mkdir(parents=True)
    (saved / "state.json").write_text(json.dumps(dict(virtual_elapsed=None, snapshots=3)))
    info = read_checkpoint(run_dir=tmp_path)
    assert info.phase == "end" and info.trigger is None and info.snapshots == 3
    assert read_checkpoint(run_dir=tmp_path / "none") is None


def test_a_snapshot_is_graded_live_once_both_the_interval_and_the_commits_have_passed():
    s = EnvBridgeScenario(knobs(wandb_grade_interval_s=600, wandb_grade_min_commits=5))
    assert s._grade_due(vt=10.0), "the first snapshot is always graded"
    s._graded_vt, s._graded_commits = 10.0, 3
    s._main_commits = 20
    assert not s._grade_due(vt=500.0), "too soon, though many commits landed"
    s._main_commits = 7
    assert not s._grade_due(vt=700.0), "late enough, but only 4 commits since"
    s._main_commits = 8
    assert s._grade_due(vt=700.0)


@pytest.mark.asyncio
async def test_finish_parks_the_seat_when_too_little_time_is_left_for_a_new_agent(monkeypatch):
    s = EnvBridgeScenario(knobs(handoffs_per_seat=10, handoff_min_seconds_left=300))
    s.closed = False
    monkeypatch.setattr(s, "_seconds_remaining", lambda: 120.0)
    refusal = await s.hand_off_seat(agent_id="agent_1", note="done")
    assert refusal == "Only 120 seconds are left, too few for a new agent to start."
    assert s._refreshes == {}


@needs_bank
@pytest.mark.asyncio
async def test_a_commands_events_are_written_after_the_team_lock_is_released(tmp_path, monkeypatch):
    s = EnvBridgeScenario(knobs())
    seen = []
    original_round_advanced = s.on_round_advanced

    async def on_round_advanced(round_number):
        await original_round_advanced(round_number=round_number)
        logger = s.runtime.event_logger
        original_log = logger.log

        async def log(event):
            if event.event_type in ("syncode_action", "syncode_delivery"):
                seen.append((event.event_type, s._lock.locked()))
            await original_log(event=event)

        monkeypatch.setattr(logger, "log", log)

    monkeypatch.setattr(s, "on_round_advanced", on_round_advanced)
    scripts = {
        "agent_1": [
            ToolTurn("send_message", {"text": "hello", "to": ["agent_2"]}),
            ToolTurn("bash", {"command": "echo one", "intent": "one"}),
        ],
        "agent_2": [ToolTurn("bash", {"command": "echo two", "intent": "two"})],
    }
    await run(
        scenario=s,
        run_dir=tmp_path / "run",
        scripts=scripts,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
    )
    actions = [locked for kind, locked in seen if kind == "syncode_action"]
    assert len(actions) >= 2 and not any(actions)
