"""Teams of agents on one instance of an environment, through the team harness.

Each agent works in a private git clone of one origin with a sandboxed shell. The team log behind the
board, knowledge and message tools coordinates the team. Instance kinds (envs/*) supply the task, the
sandbox mounts and the grader. Code marked "Legacy track" serves the shared-directory protocol and runs
without the team harness, which the experiments in the paper do not use.
"""

import asyncio
import concurrent.futures
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Annotated, Any, Callable, NamedTuple

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from pydantic import Field

from glossogen.agent_skills import AgentSkills, SkillContext
from glossogen.engine.round_world import RoundWorld
from glossogen.engine.team_declaration import NoDebrief, RoleSpec, TaskChannel, TeamSpec
from glossogen.runtime.scenario_mcp_tool import ScenarioMcpTool, ToolContext, resolve_agent_id
from glossogen.runtime.virtual_clock import VirtualClock, VirtualClockConfig
from glossogen.runtime.wait_registry import WaitCondition
from glossogen.team_workspace.directory_archive import extract_archive, write_archive
from glossogen.team_workspace.git_workspace import CloneStatus, GitWorkspace, WipStatus
from glossogen.team_workspace.run_dir_archiver import RunDirArchiver
from glossogen.team_workspace.sandbox_command import SandboxMounts, run_argv, sandbox_argv
from glossogen.team_workspace.shared_directory import SharedDirectory
from glossogen.team_workspace.team_log import (
    DOCUMENT_FACT_USAGE,
    FILE_FACT_USAGE,
    RULE_FACT_USAGE,
    TeamLog,
)
from glossogen.team_workspace.team_socket_server import SANDBOX_SOCKET, TeamSocketServer
from syncode_scenarios.syncode_pool.events import SyncodeTaskStarted
from syncode_scenarios.syncode_pool.scenario import (
    CHANNEL,
    HIDDEN_WITHOUT_COMMS,
    TOOLS_COMMS,
    TOOLS_SILENT,
    SyncodePoolScenario,
    blocking,
    fingerprint,
    run_shell,
)

from .checkpoint_resume import CHECKPOINT_PAUSE_ALLOWANCE_SECONDS
from .events import ProgramFileOp, SyncodeCheckpointSaved
from .knobs import EnvBridgeKnobs
from .skills import render_harness_skills, render_skill
from .wandb_log import EpisodeTracker

logger = logging.getLogger(__name__)

PROMPTS = Path(__file__).parent / "prompts"
SUBMIT_COMMAND = "finish()"
# Where a lean_project_v1 sandbox finds the Lean toolchain (its bin/ is first on PATH).
LEAN_TOOLCHAIN_DIR = "/opt/lean"
# Wall seconds between re-evaluations of the virtual clock while a command runs outside its slot.
COMMAND_RECHECK_SECONDS = 0.25
# A command that pushes; afterwards the environment checks whether the agent's commits reached main.
# `git push` as a command of its own: at the start or after ; & | ( or a newline, with optional
# prefixes (VAR=value, timeout N, env, nice, command) and git's global options before the
# subcommand. `git stash push`, `git log --grep=push` or `echo git push` do not match.
PUSH_COMMAND = re.compile(
    r"(?:^|[;&|(\n])\s*(?:\w+=\S*\s+)*(?:(?:timeout\s+\S+|env|nice|command)\s+)*"
    r"git(?:\s+(?:-[Cc]\s+\S+|--[\w-]+(?:=\S+)?))*\s+push\b"
)
# your_clone appears when the unpushed commits or the unshared time first reach one of these marks.
UNPUSHED_MARKS = (5, 10, 20, 40)
UNSHARED_SECONDS_MARKS = (1800, 3600, 7200)
# Fractions of the time budget left at which an agent gets a time note on its next command; the
# last one is the wrap-up note. Passing several marks in one step gives one note, the latest one's.
TIME_LEFT_MARKS = (0.4, 0.1)
# send(to=["@PATH"]) reaches teammates changing PATH and those who pushed it within this many
# simulated (wall without a virtual clock) seconds.
FILE_GROUP_PUSH_SECONDS = 3600.0
# A mid-round checkpoint holds every agent's lock for this many seconds before it saves. The runner logs a
# command's result after an MCP round trip, so a command that finished just before the lock was taken gets
# its result into the log ahead of the checkpoint event.
CHECKPOINT_SETTLE_SECONDS = 5.0
# A mid-round checkpoint waits at most this long for agents to finish the command they are running. Agents
# still running one after that are not stopped: their clones are saved as they are. Waiting for the longest
# command (up to command_timeout) froze every other agent for minutes (seen with 128 agents on pandoc).
CHECKPOINT_LOCK_WAIT_SECONDS = 20.0
# Worker threads per seat in the event loop's default executor. Every shell command, the git bookkeeping after
# it and each event-log write run in that executor; Python's default of min(32, cores + 4) threads let long
# commands of a 128-seat team queue every other agent's command past the tool timeout (seen with 128 agents on pandoc).
EXECUTOR_THREADS_PER_SEAT = 2
# Tool caches in agents' /tmp (their HOME), left out of checkpoints: tools rebuild them. Agents' own files,
# scratch clones included, are kept. In a pandoc t128 checkpoint these caches were 56 MB of 5 GB.
AGENT_TMP_CACHES = ("__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".cache")
EXECUTOR_MIN_THREADS = 64
# Margin over command_timeout before a wall-clock command's tool call is cut off: the git bookkeeping and the
# result's recording run after the command itself.
TOOL_TIMEOUT_MARGIN_SECONDS = 60.0
# Wall seconds between geometric repacks of origin during a team episode (see GitWorkspace.repack).
REPACK_INTERVAL_SECONDS = 900.0
RESUMED_AT_CHECKPOINT_NOTE = (
    "Everything after the last checkpoint was lost: origin and your clone are as they were then. A command "
    "you ran just before it may have run without its output reaching you; check git status and git log."
)
INTENT_LIMIT = 160
INTENT_HELP = (
    "One line: what you are doing and on what, for example "
    "'fix markdown reader: nested list indent' or 'html writer: wrap at 72 cols, 3/6 cases pass'. "
    "Name the module or feature; change it when you switch work."
)
# A reply cut off at the output-token limit arrives as a bash call with no command.
EMPTY_COMMAND_NOTE = (
    "No command received: your reply was probably cut off at the output length limit. "
    "Write large files in several smaller commands (one file per command)."
)
# Bash commands that first trigger a skill (team harness): the command is held back until the skill is read.
HARNESS_TRIGGERS = (
    ("board", re.compile(r"(?:^|[;&|(\s])board\s")),
    ("know", re.compile(r"(?:^|[;&|(\s])know\s")),
    ("git", re.compile(r"\bgit\s+(commit|push)\b")),
)
# Hints shown in the reference-probing skill for the CLI-tool track: categories of shared input rules.
CLI_TOOL_PROBING_HINTS = (
    "how input lines are read: comment lines? quoted fields? a header line printed back unchanged? blank lines?",
    "spaces around fields, missing columns, number formats such as 1,234",
    "the exact error text and exit code",
)


def _wip_text(status: WipStatus) -> str:
    """A seat's unpushed work in a few words: commits main lacks and uncommitted edits."""
    pending = []
    if status.ahead:
        pending.append(f"{status.ahead} unpushed commit(s)")
    if status.uncommitted:
        pending.append("uncommitted edits")
    if not pending:
        return "no unpushed work"
    return " + ".join(pending)


def time_marks_passed(left_s: float, budget_s: float) -> int:
    """How many of TIME_LEFT_MARKS the time left has fallen below."""
    return sum(1 for mark in TIME_LEFT_MARKS if left_s < mark * budget_s)


def _name_list(names: list[str]) -> str:
    """Up to three names, then how many more."""
    shown = ", ".join(names[:3])
    if len(names) > 3:
        shown += f" and {len(names) - 3} more"
    return shown


def _stat_note(stat):
    """Suffix of a git_push record: size, files, and files rewritten that a teammate wrote last."""
    note = ""
    if stat.files:
        files = ", ".join(stat.files[:3])
        if len(stat.files) > 3:
            files += f" +{len(stat.files) - 3} more"
        note = f" [+{stat.added} -{stat.deleted}: {files}]"
    for path, deleted, previous in stat.rewrites[:2]:
        note += f" REWROTE {deleted} lines {previous} changed last in {path}"
    return note


def env_manifest(
    instance_version: str,
) -> tuple[dict[str, object], tuple[tuple[str, re.Pattern[str]], ...], frozenset[str]]:
    """Skill placeholders, command triggers and capabilities of this environment."""
    if instance_version == "cli_tool_v1":
        values: dict[str, object] = dict(
            deliverable="solution/",
            reference_cmd="./tabkit",
            test_cmd="python3 run_public_tests.py",
            submit_cmd=SUBMIT_COMMAND,
            kind="coding",
            probing_hints=list(CLI_TOOL_PROBING_HINTS),
            probe_example="printf 'b,2\\na,10\\n' | ./tabkit sort --key 2 --num; echo \"exit=$?\"",
            layout_hint="one file per command (solution/<command>.py), shared input parsing in one module, and a "
            "small solution/tabkit that only dispatches; when you add a command, change only its dispatch line",
        )
        triggers = (
            ("reference", re.compile(r"(?<![\w/.])\./tabkit\b")),
            ("test", re.compile(r"\bpython3?\s+(?:\./)?run_public_tests")),
        )
        return values, triggers, frozenset({"has_reference"})
    if instance_version == "external_program_v1":
        # An existing program (ProgramBench style): its executable is mounted read-only, runs are free.
        values = dict(
            deliverable="solution/",
            reference_cmd="/workspace/reference/executable",
            test_cmd="",
            submit_cmd=SUBMIT_COMMAND,
            kind="coding",
            probing_hints=[],
            probe_example="printf 'INPUT' | /workspace/reference/executable ARGS; echo \"exit=$?\"",
            layout_hint="",
        )
        triggers = (("reference", re.compile(r"/workspace/reference/executable\b")),)
        return values, triggers, frozenset({"has_reference"})
    if instance_version == "external_program_v2":
        # ProgramBench's own protocol, in its task image: the whole repository is the submission,
        # built by its root compile.sh; the reference is the image's execute-only
        # /opt/pbench/executable.
        values = dict(
            deliverable="",
            reference_cmd="/opt/pbench/executable",
            test_cmd="",
            submit_cmd=SUBMIT_COMMAND,
            kind="coding",
            probing_hints=[],
            probe_example="printf 'INPUT' | /opt/pbench/executable ARGS; echo \"exit=$?\"",
            layout_hint="",
        )
        triggers = (("reference", re.compile(r"/opt/pbench/executable\b")),)
        return values, triggers, frozenset({"has_reference"})
    if instance_version == "diligence_v1":
        # A document review (Harvey LAB diligence): the data room is mounted read-only and the
        # deliverable is a report.
        values = dict(
            deliverable="red-flags-report.md",
            reference_cmd="",
            test_cmd="",
            submit_cmd=SUBMIT_COMMAND,
            kind="document",
            probing_hints=[],
            probe_example="",
            layout_hint="",
            source_id="FILE",
            source_name="file path",
        )
        return values, (), frozenset()
    if instance_version == "lean_project_v1":
        # A Lean project without its proofs: the deliverable is the repository, built with lake.
        values = dict(
            deliverable="",
            reference_cmd="",
            test_cmd="lake build",
            submit_cmd=SUBMIT_COMMAND,
            kind="proof",
            probing_hints=[],
            probe_example="",
            layout_hint="",
        )
        triggers = (("test", re.compile(r"\blake\s+(?:build|env\s+lean)\b")),)
        return values, triggers, frozenset()
    if instance_version == "kernel_opt_v1":
        # A PyTorch model to make fast on the GPU: the deliverable is the repository (solution.py), checked with
        # the bench tool, which reports correctness and the speedup over eager PyTorch.
        values = dict(
            deliverable="",
            reference_cmd="",
            test_cmd="bench",
            submit_cmd=SUBMIT_COMMAND,
            kind="coding",
            probing_hints=[],
            probe_example="",
            layout_hint="",
        )
        triggers = (("test", re.compile(r"(?:^|[;&|(\s])bench(?:\s|$)")),)
        return values, triggers, frozenset()
    if instance_version == "plancraft_v1":
        # One PlanCraft crafting task: ./plancraft acts on the episode's single environment through the probe
        # socket, and that environment's state is graded, not the repository.
        values = dict(
            deliverable="",
            reference_cmd="",
            test_cmd="",
            submit_cmd=SUBMIT_COMMAND,
            kind="crafting",
            probing_hints=[],
            probe_example="",
            layout_hint="",
        )
        return values, (), frozenset()
    if instance_version == "browsecomp_v1":
        # One BrowseComp-Plus question: ./search reaches the collection through the probe socket and the
        # deliverable is the answer file.
        values = dict(
            deliverable="ANSWER.md",
            reference_cmd="",
            test_cmd="",
            submit_cmd=SUBMIT_COMMAND,
            kind="research",
            probing_hints=[],
            probe_example="",
            layout_hint="",
            source_id="DOCID",
            source_name="docid",
        )
        triggers = (
            ("exploration", re.compile(r"(?<![\w/.])\./search\b")),
            ("verification", re.compile(r"\bANSWER\.md\b")),
        )
        return values, triggers, frozenset()
    values = dict(
        deliverable="",
        reference_cmd="",
        test_cmd="",
        submit_cmd=SUBMIT_COMMAND,
        kind="coding",
        probing_hints=[],
        probe_example="",
        layout_hint="",
    )
    return values, (), frozenset()


def grader(instance_version: str) -> Callable[[str, str], dict[str, Any]]:
    """evaluate(workspace, instance_dir) for an instance version, from the syncode kind registry."""
    from syncode.instance_kinds import grader as kind_grader

    return kind_grader(instance_version)


class EnvBridgeScenario(SyncodePoolScenario):
    @classmethod
    def knobs_model(cls):
        return EnvBridgeKnobs

    def __init__(self, knobs: EnvBridgeKnobs) -> None:
        self._knobs = knobs
        root = str(Path(knobs.syncode_root).resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
        from syncode.program_rebuild import load_instance

        self.instance_dir = Path(knobs.instance_dir).resolve()
        self.inst = load_instance(self.instance_dir / "instance.json")
        if knobs.concurrent_commands and self.inst.probe_seconds > 0:
            # Probes are charged to the command that ran meanwhile, which needs one command at a time.
            raise ValueError("concurrent_commands needs an instance without timed probes")
        # Kinds whose workspace is an official task tree keep the task card next to it, not in it.
        task_card = self.instance_dir / "TASK.md"
        if not task_card.exists():
            task_card = self.instance_dir / "workspace" / "TASK.md"
        self.task_text = task_card.read_text()
        self.seats = [r.agent_id for r in self.get_agent_roles(knobs.model_dump())]
        self.assignment = {s: [] for s in self.seats}
        tools = TOOLS_COMMS if knobs.comms_enabled else TOOLS_SILENT
        # Legacy track: the shared directory (team_protocol shared_dir / chat_and_dir).
        self.has_dir = knobs.team_protocol in ("shared_dir", "chat_and_dir")
        self.fs = SharedDirectory(self.seats)
        if self.has_dir:
            tools = (*tools, "list_dir", "read_file", "create_file", "append_file")
        self._tool_names = tools
        role_tools = tools
        self.skills = None
        self.manifest, env_triggers, capabilities = env_manifest(instance_version=self.inst.version)
        self.skill_triggers = (*HARNESS_TRIGGERS, *env_triggers)
        from syncode.instance_kinds import kind_module

        # Kinds whose deliverable holds one answer: an agent that finished is called back when the answer on
        # origin/main changes to another one (_refresh_wakes).
        self._answer_wake = knobs.team_harness and hasattr(
            kind_module(self.inst.version), "answer_key_of"
        )
        if self._answer_wake and knobs.handoffs_per_seat > 0:
            raise ValueError(
                f"{self.inst.version} instances park finished agents; drop handoffs_per_seat"
            )
        if knobs.seat_seconds is not None and knobs.virtual_clock:
            raise ValueError("seat_seconds counts wall seconds; drop it or the virtual clock")
        if knobs.handoff_keeps_workspace and knobs.handoffs_per_seat == 0:
            raise ValueError("handoff_keeps_workspace needs handoffs_per_seat")
        if knobs.team_harness:
            # Parent tools are still built (act is wrapped as bash); agents are offered only these.
            if knobs.comms_enabled:
                role_tools = ("send", "bash", "wait_for_message", "finish")
            else:
                role_tools = ("bash", "finish")
            if knobs.skill_mode != "off":
                if self._peer_status():
                    capabilities = capabilities | {"peer_status"}
                if knobs.team_records == "shared":
                    capabilities = capabilities | {"shared_records"}
                context = SkillContext(
                    channels=frozenset(knobs.team_channels),
                    capabilities=capabilities,
                    env=dict(
                        self.manifest,
                        peer_status=self._peer_status(),
                        private_records=knobs.team_records == "private",
                        queue=knobs.opening == "delm",
                        team_push=knobs.team_push,
                    ),
                )
                pack = "coding.json"
                if self.manifest["kind"] == "document":
                    pack = "document.json"
                elif self.manifest["kind"] == "research":
                    pack = "research_answer.json"
                elif self.manifest["kind"] == "proof":
                    pack = "proof.json"
                elif self.manifest["kind"] == "crafting":
                    pack = "crafting.json"
                self.skills = AgentSkills(
                    knobs.skills_root(),
                    pack,
                    self.seats,
                    context,
                    auto_disclose=knobs.skill_mode != "index",
                )
            if knobs.skill_mode in ("index", "attach", "progressive"):
                role_tools += ("load_skill",)
        self._teams = (
            TeamSpec(
                team_id=CHANNEL,
                task=TaskChannel(CHANNEL, "coding workspace", "coding workspace"),
                debrief=NoDebrief(),
                roles=tuple(
                    RoleSpec(
                        agent_id=r.agent_id,
                        role_name=r.role_name,
                        system_template="",
                        tool_names=role_tools,
                        joins_debrief=False,
                        starts_as_member=True,
                    )
                    for r in self.get_agent_roles(knobs.model_dump())
                ),
            ),
        )
        self.world = RoundWorld(
            team_specs=self._teams,
            round_budget_thresholds=(),
            postmortem_channel_ids=frozenset(),
            postmortem_globally_disabled=True,
        )
        self._lock = asyncio.Lock()
        # serialize_commands=false: a member's commands still run one at a time, under its own lock.
        self._agent_locks = {s: asyncio.Lock() for s in self.seats}
        self._held_events = {}
        # Seconds per step of each agent's command in flight, for its "command timing" log line.
        self._step_seconds: dict[str, dict[str, float]] = {s: {} for s in self.seats}
        self.closed = True
        self.version = 0  # content changes across every workspace
        self._fingerprints: dict[Path, str] = {}
        self.path_versions: dict[Path, int] = {}
        self.actions = dict.fromkeys(self.seats, 0)
        total = knobs.team_action_limit
        self.allowances: dict[str, int] = {}
        if total is not None:
            self.allowances = {
                s: total // len(self.seats) + (i < total % len(self.seats))
                for i, s in enumerate(self.seats)
            }
        self.tokens_used = 0
        self.usage = {
            s: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0} for s in self.seats
        }
        self.outcomes: dict[int, Any] = {}
        self.run_dir: Path | None = None
        self.episode: Any = None
        self.workspaces: dict[
            str, Path
        ] = {}  # seat -> its workspace (one shared path in shared mode)
        self._env: dict[str, str] = {}
        self._round_started: float | None = None
        # Simulated time: the probe channel's next free instant, each probe's completion instant
        # (by probe log index), each agent's pending command duration, and the round's end.
        self._channel_free = 0.0
        self._probe_done: dict[int, float] = {}
        self._feed_seen: dict[str, set[int]] = {s: set() for s in self.seats}
        self._command_seconds: dict[str, float] = {}
        self.virtual_timed_out = False
        self.virtual_elapsed: float | None = None
        self._vt_offset = (
            0.0  # simulated seconds already used by earlier segments of a resumed episode
        )
        self._wall_offset = 0.0  # wall seconds of the earlier segments of a resumed episode
        # The checkpoint this segment resumed from: "mid" (saved during the round), "end" (saved
        # when it ended), or None for a fresh episode; and the trigger an "end" checkpoint's round
        # ended with.
        self._resumed_phase: str | None = None
        self._resumed_trigger: str | None = None
        # Mid-round checkpoints: the loop task, the event that stops it, and each save's wall seconds.
        self._checkpoint_task: asyncio.Task[None] | None = None
        self._checkpoint_stop = asyncio.Event()
        self._checkpoint_seconds: list[float] = []
        # Wall seconds agents were stopped by mid-round checkpoints, across segments, and the start of the
        # stop in progress. The round's time limit does not count them.
        self._paused_seconds = 0.0
        self._pause_started: float | None = None
        # Periodic repacks of origin: the loop task and the event that stops it.
        self._repack_task: asyncio.Task[None] | None = None
        self._repack_stop = asyncio.Event()
        self._resume_notice: set[str] = set()  # agents not yet told that the episode was resumed
        self._resume_note = ""  # extra resume text from a checkpoint rebuilt after the fact
        self.probe_wait_seconds = 0.0
        # Answer kinds: main's Exact Answer and its comparison key when last read, the (key, answer) each parked
        # agent finished on, notes for woken agents' next tool result, and the log of answer changes and wakes.
        self._main_answer: str | None = None
        self._main_answer_key: str | None = None
        self._finished_on: dict[str, tuple[str | None, str | None]] = {}
        # finish() records into _finished_on on the event loop; _refresh_wakes reads it in a thread.
        self._wake_lock = threading.Lock()
        self._answer_notes: dict[str, list[str]] = {}
        self.wake_log: list[dict[str, Any]] = []
        self._snapshots = 0
        # Time and main's commit count at the last snapshot graded live (wandb_grade_interval_s/_min_commits).
        self._graded_vt: float | None = None
        self._graded_commits = 0
        # Node-local scratch for main's snapshots, retired clones and the final main. The run directory may
        # be on a network filesystem where each file created costs a server round trip, so these are written
        # here first and reach the run directory as one archive each, from a background thread.
        self._local_dir: Path | None = None
        self._archiver: RunDirArchiver | None = None
        self.team = None  # syncode.team_tools.TeamState when team_tools is on
        self._oracle_posted: set[str] = set()
        # agent -> how many TIME_LEFT_MARKS had passed when it last got a time note
        self._time_notes: dict[str, int] = {}
        self._recent: dict[str, list[str]] = {}
        self.git: GitWorkspace | None = None  # when team_harness is on
        self.team_log: TeamLog | None = None
        self.team_server: TeamSocketServer | None = None
        self._main_commits = 0
        self._worker_scores: dict[str, float] = {}
        # Post-command git bookkeeping (main scan, snapshots, wip mirror) runs in worker threads; with
        # concurrent commands two agents' commands can end together.
        self._git_lock = threading.Lock()
        # A wip mirror touches only its seat's clone and its own ref in origin, so seats mirror in
        # parallel; the seat's agent lock, held by every caller, allows one mirror per seat at a
        # time.
        # Re-reading every seat's wip status has a lock of its own.
        self._wip_lock = threading.Lock()
        # One agent's tool calls run back to back, so a second bash call of one response starts only once
        # the first has ended in simulated time (and is charged its own run time).
        self._act_locks = {s: asyncio.Lock() for s in self.seats}
        self._push_failed: dict[str, list[str]] = {}  # agent -> its commits a push left off main
        self._unshared_since: dict[
            str, float
        ] = {}  # agent -> team-clock time its clone stopped matching main
        self._clone_marks: dict[
            str, tuple[int, int]
        ] = {}  # agent -> (unpushed, unshared-time) marks shown
        self._intent_missing = dict.fromkeys(self.seats, 0)
        self._intent_missed_now: set[str] = (
            set()
        )  # agents whose current bash call came without an intent
        self._wip: dict[str, WipStatus] = {}  # agent -> WipStatus of origin's wip/<agent>
        # agent -> its clone's status, read in the worker thread after its command for your_clone.
        self._clone_status: dict[str, CloneStatus] = {}
        # (seat, seat, file) pairs already told they both change the file, seats in sorted order.
        self._overlaps_told: set[tuple[str, str, str]] = set()
        self._tracker: EpisodeTracker | None = None
        self._refreshes: dict[
            str, int
        ] = {}  # agent -> new agents its seat has had (handoffs_per_seat)
        # agent -> wall seconds into the episode when its seat's current agent took over (seat_seconds)
        self._seat_started: dict[str, float] = {}
        self._repeats_blocked = 0
        self._alternatives = None

    def _peer_status(self):
        """Intents, wip mirrors and overlap notices: on for teams of the team harness."""
        return (
            self._knobs.team_harness
            and self._knobs.peer_status
            and self._knobs.pool_agent_count > 1
        )

    def scenario_description(self):
        return "Rebuild a small program from documentation and black-box observations."

    @staticmethod
    def _prompts():
        return Environment(
            loader=FileSystemLoader(PROMPTS),
            undefined=StrictUndefined,
            autoescape=False,
            keep_trailing_newline=False,
        )

    def _team_prompt(self, agent_id, peers):
        k = self._knobs
        env = self._prompts()
        round_seconds = k.virtual_round_seconds
        if round_seconds is None:
            round_seconds = k.max_round_duration_seconds
        return (
            env.get_template("team_system.jinja")
            .render(
                agent_id=agent_id,
                peers=peers,
                channels=list(k.team_channels),
                command_timeout=k.command_timeout,
                output_limit=k.output_limit,
                skills_text=self._skills_prompt(agent_id),
                oracle_facts=k.oracle in ("facts", "both"),
                oracle_plan=k.oracle in ("plan", "both") and bool(peers),
                virtual_clock=k.virtual_clock,
                time_per_agent=k.virtual_time_per_agent,
                base_latency=f"{k.virtual_base_latency_s:g}",
                peer_status=self._peer_status(),
                tokens_per_second=f"{k.virtual_output_tokens_per_second:g}",
                round_seconds=f"{round_seconds:g}",
                action_limit=k.team_action_limit,
                opening=k.opening,
                first=self.seats[0],
                team_size=len(self.seats),
                slot=self.seats.index(agent_id),
                handoff=self._handoff_announced(),
                push_mode=k.team_push,
                kind=self.manifest["kind"],
                deliverable=self.manifest["deliverable"],
                private_records=k.team_records == "private",
            )
            .strip()
        )

    def _skills_prompt(self, agent_id):
        """Skill index with a situation -> skill list (progressive), or every applicable skill's text (inline)."""
        if self.skills is None:
            return ""
        if self._knobs.skill_mode == "inline":
            texts = [
                x["text"]
                for name in self.skills.entries
                if self.skills.applicable(name)
                for x in self.skills.load(agent_id, name, reason="inline")
            ]
            return "SKILLS\n\n" + "\n\n".join(texts)
        if self._knobs.skill_mode == "index":
            return (
                "SKILLS: short how-to guides for this environment. load_skill(name) shows one; read a skill when "
                "its 'When' applies. Which skill when:\n" + self.skills.index()
            )
        if self._knobs.skill_mode == "attach":
            return (
                "SKILLS: short how-to guides for this environment. load_skill(name) shows one. The first time you do "
                "something a skill covers, that skill comes with the result. Which skill when:\n"
                + self.skills.index()
            )
        return (
            "SKILLS: short how-to guides for this environment. load_skill(name) shows one. The first time you do "
            "something a skill covers, the environment shows that skill instead of running your command: read it, "
            "then send the command again. Which skill when:\n" + self.skills.index()
        )

    def _skill_gate(self, agent_id, triggers):
        """Skills not yet seen for these triggers, as a held-back command result; None when there are none."""
        if self.skills is None:
            return None
        if self._knobs.skill_mode == "attach":
            self.skills.queue(agent_id, triggers)
            return None
        if self._knobs.skill_mode != "progressive":
            return None
        guidance = [x for t in triggers for x in self.skills.require(agent_id, t)]
        if not guidance:
            return None
        self._save_skill_history()
        return json.dumps(
            dict(
                action_executed=False,
                skills=guidance,
                instruction="Read these skills, reconsider the command, then run it again. "
                "The command was not run and cost no time.",
            )
        )

    def _save_skill_history(self):
        if self.skills is not None and self.run_dir is not None:
            (self.run_dir / "skill_loads.json").write_text(
                json.dumps(dict(**self.skills.summary(), history=self.skills.history), indent=2)
            )

    def validate_outgoing_message(self, agent_id, channel_id):
        refusal = super().validate_outgoing_message(agent_id, channel_id)
        if refusal is None and self._knobs.team_harness:
            return self._skill_gate(agent_id, ["communication"])
        return refusal

    def system_prompt(self, agent_id):
        k = self._knobs
        peers = [s for s in self.seats if s != agent_id]
        if k.team_harness:
            return self._team_prompt(agent_id, peers)
        lines = [f"Your agent ID: {agent_id}."]
        if peers:
            lines.append(
                f"Teammates: {', '.join(peers)}. You jointly deliver ONE program in a shared code workspace. "
                "Everyone can read, edit and test every file and query the reference. No roles or modules are assigned. "
                "Edits are immediately visible to everyone. This shared code/artifact channel exists in every condition."
            )
        else:
            lines.append("You are a coding agent independently reconstructing a program.")
        lines.extend(
            [
                "Read TASK.md and follow it; choose your own internal architecture. Only external behavior is graded.",
                f"act(command): run Bash in the workspace, costing one of {k.team_action_limit} shared actions. "
                f"Use python3. Commands time out after {k.command_timeout}s; output is limited to {k.output_limit} characters.",
                (
                    "Commands are serialized in arrival order. "
                    if k.serialize_commands
                    else "Each agent's commands run one at a time; teammates' commands run concurrently. "
                )
                + "A command may include multiple shell steps. "
                "Probe results and command output are private to the caller unless shared.",
                "observe(): free status (including seconds_remaining) and newly delivered coordination information. "
                "workspace_version counts changes to code or the coordination directory.",
                'wait(until={"workspace_version_gt": N}): suspend until workspace changes after N or an enabled message arrives. '
                "Optional deadline_s. Do not poll while waiting for teammates.",
                "finish(): stop participating. When everyone finishes or a limit is reached, the shared code is graded. "
                "finish/wait must each be the only tool call in a turn. Finishing does not run a public test.",
            ]
        )
        if k.comms_enabled:
            lines.append(
                "send(text, to=None, reply_to=None): send to teammates, omit to for broadcast. "
                "Unread messages arrive in tool results. wait_for_message() suspends until a message; call it alone."
            )
        if self.has_dir:
            lines.append(
                "list_dir(path), read_file(path), create_file(path,text), append_file(path,text): "
                "a separate shared coordination directory, not the code filesystem. create is exclusive/atomic; "
                "append never overwrites. Tool results list changed paths and short latest-line previews. "
                "Read a file to get its full contents. These tools do not cost shell actions."
            )
        if k.probe_feed and peers:
            lines.append(
                "Every teammate's probe (request and full response) is delivered to you in later tool results "
                "under teammate_probes, so you never need to repeat a teammate's query."
            )
        if k.oracle_split and peers:
            mine = self._split().get(agent_id, [])
            lines.append(
                f"Your operations: {', '.join(mine) or 'none'}. Teammates own the others "
                f"({'; '.join(f'{s}: ' + ', '.join(ops) for s, ops in self._split().items() if s != agent_id and ops)}). "
                "Investigate and implement your own operations, each in its own file op_<name>.py exposing "
                "handle(request) -> (stdout, stderr, exit code), so edits do not collide; main.py dispatches to them."
            )
        if k.team_tools:
            lines.append(render_harness_skills(team=bool(peers)))
        if k.oracle_harness:
            lines.append(
                "The environment itself also writes to the board (author 'oracle'): a verified FACT the first time "
                "anyone's run of the reference reveals it"
                + (", and the initial work split as CLAIM entries." if peers else ".")
            )
        skill = render_skill(k.skill, self.has_dir, k.comms_enabled)
        if skill:
            lines.append(skill)
        if k.virtual_clock:
            seconds = k.virtual_round_seconds
            shared = ", the same for every agent"
            if k.virtual_time_per_agent:
                shared = " and each agent has its own clock"
            lines.append(
                f"Time is simulated{shared}: each of your replies takes "
                f"{k.virtual_base_latency_s:g} s plus 1 s per {k.virtual_output_tokens_per_second:g} output tokens; "
                "a command takes its run time plus the probe time described in TASK.md (command_seconds in its result). "
                "seconds_remaining in tool results counts down this simulated time."
            )
        else:
            seconds = k.max_round_duration_seconds
        lines.append(
            f"Limits: {seconds:g} seconds, {k.team_action_limit} shell actions, "
            f"{k.team_token_limit} total prompt+completion tokens across all agents. "
            "Reference queries share the separate allowance shown in tool results."
        )
        return "\n\n".join(lines)

    def get_injection(self, round_number, agent_id):
        _ = agent_id  # every seat gets the same task card, a new agent on a seat too
        if self._knobs.team_harness:
            return self.task_text + "\nYour clone is bash's current directory. Use python3."
        return self.task_text + "\nThe workspace is act()'s current directory. Use python3."

    async def on_round_advanced(self, round_number):
        from syncode.program_rebuild import ProgramEpisode

        if self.run_dir is None:
            raise RuntimeError("Runtime must provide a run directory")
        asyncio.get_running_loop().set_default_executor(
            concurrent.futures.ThreadPoolExecutor(
                max_workers=max(EXECUTOR_MIN_THREADS, EXECUTOR_THREADS_PER_SEAT * len(self.seats)),
                thread_name_prefix="env-bridge",
            )
        )
        self.world.begin_round()
        self.episode = ProgramEpisode(
            self.instance_dir,
            self.run_dir / "syncode",
            real_time_probes=not self._knobs.virtual_clock,
        )
        # Next to the episode's directory, which holds the clones, so retiring a clone is a rename.
        self._local_dir = Path(
            tempfile.mkdtemp(
                prefix="env_bridge_local_", dir=Path(self.episode.sock_path).parent.parent
            )
        )
        self._archiver = RunDirArchiver()
        if self._knobs.wandb_project and self._tracker is None:
            try:
                self._tracker = EpisodeTracker(
                    project=self._knobs.wandb_project,
                    entity=self._knobs.wandb_entity,
                    name=self._knobs.wandb_name,
                    group=self._knobs.wandb_group,
                    run_dir=self.run_dir,
                    config=dict(
                        self._knobs.model_dump(mode="json"), instance_id=self.inst.instance_id
                    ),
                    grade_workers=self._knobs.wandb_grade_workers,
                )
            except Exception:
                logger.exception("wandb tracking could not start; the episode runs without it")
        if self._knobs.team_harness:
            saved = self.run_dir / "syncode" / "checkpoint"
            sock_dir = Path(self.episode.sock_path).parent
            channels = set(self._knobs.team_channels)
            view_dir = None
            if channels & {"board", "knowledge"}:
                # Node-local, beside the clones: every board or knowledge write re-renders these
                # files under the team log's lock, which the event loop also takes, and on a
                # network filesystem one render took 2.7 s (1,431 records, 36 files).
                # team_log.jsonl in the run directory stays the record.
                view_dir = sock_dir / "team_view"
                view_dir.mkdir(parents=True, exist_ok=True)
            # The evidence a FACT cites: a run and its output, a file of the data room, or a docid.
            fact_usage = RULE_FACT_USAGE
            if self.manifest["kind"] == "document":
                fact_usage = FILE_FACT_USAGE
            elif self.manifest["kind"] == "research":
                fact_usage = DOCUMENT_FACT_USAGE
            self.team_log = TeamLog(
                private=self._knobs.team_records == "private",
                seats=self.seats,
                channels=frozenset(channels),
                clock=self._team_clock,
                push_mode=self._knobs.team_push,
                digest_chars=self._knobs.team_digest_chars,
                view_dir=view_dir,
                fact_usage=fact_usage,
                queue=self._knobs.opening == "delm",
            )
            if self._peer_status():
                self.team_log.wip_files = self._wip_files
            self.team_log.deliverable = str(self.manifest["deliverable"])
            self.team_server = TeamSocketServer(team_log=self.team_log)
            if (saved / "state.json").exists():
                # Resumed episode: continue from the repositories and state saved when the last segment ended.
                # Checkpoints are archives; older ones are directory copies.
                team_saved = saved / "team.tar.gz"
                if not team_saved.exists():
                    team_saved = saved / "team"
                self.git = await blocking(
                    GitWorkspace.restore, team_saved, sock_dir / "team", self.seats
                )
                if (saved / "tmp.tar.gz").exists():
                    await blocking(extract_archive, saved / "tmp.tar.gz", sock_dir / "tmp")
                elif (saved / "tmp").is_dir():
                    shutil.copytree(saved / "tmp", sock_dir / "tmp", symlinks=True)
                self._restore_state(json.loads((saved / "state.json").read_text()))
            else:
                self.git = await blocking(
                    GitWorkspace.create,
                    self.instance_dir / "workspace",
                    sock_dir / "team",
                    self.seats,
                )
                if self._knobs.oracle in ("plan", "both") and len(self.seats) > 1:
                    cmds = sorted(self.inst.rules["commands"])
                    for i, seat in enumerate(self.seats):
                        for command in cmds[i :: len(self.seats)]:
                            self.team_log.oracle_claim(
                                key=command,
                                holder=seat,
                                text=f"implement {command} in solution/{command}.py",
                            )
            self.workspaces = dict((s, self.git.clones[s]) for s in self.seats)
            shared = self.git.origin
            for path in self.workspaces.values():
                self.path_versions[path] = 0
        else:
            shared = self.episode.workspace()
            self.workspaces = {s: shared for s in self.seats}
        # Legacy track: the team_tools board of the h*/o* arms.
        if self._knobs.team_tools:
            from syncode.team_tools import TeamState, install

            self.team = TeamState(shared, self.seats)
            install(Path(self.episode.sock_path).parent / "bin")
            self.episode.team = self.team
            self.team.scan("setup")
            if self._knobs.oracle_harness and len(self.seats) > 1:
                cmds = sorted(self.inst.rules["commands"])
                for i, seat in enumerate(self.seats):
                    mine = cmds[i :: len(self.seats)]
                    if mine:
                        self.team.post(
                            "oracle",
                            "CLAIM",
                            f"{seat}: {', '.join(mine)}"[:100],
                            "suggested files: " + ", ".join(f"solution/{c}.py" for c in mine),
                            origin="oracle",
                        )
                        for c in mine:
                            self.team.claims[f"solution/{c}.py"] = seat
        if not self._knobs.team_harness:
            self._fingerprints[shared] = fingerprint(shared)
            self.path_versions[shared] = 0
        self._env = {
            "PATH": "/usr/bin:/bin",
            "HOME": "/tmp",
            "LANG": "C.UTF-8",
            "SYNCODE_PROBE_SOCK": self.episode.sock_path,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        self.closed = False
        self._round_started = time.monotonic()
        clock = self._clock()
        if self.team is not None and clock is not None:
            self.team.clock = self._elapsed
        if clock is not None:

            def on_deadline():
                self.virtual_timed_out = True

            limit = self._knobs.virtual_round_seconds
            clock.start_round(
                limit_s=None if limit is None else max(0.0, limit - self._vt_offset),
                on_deadline=on_deadline,
            )
        await self.runtime.event_logger.log(
            event=SyncodeTaskStarted(
                round_number=round_number,
                instance_id=self.inst.instance_id,
                workspace=str(shared),
                assignment=self.assignment,
                comms_enabled=self._knobs.comms_enabled,
            )
        )
        if self._knobs.grade_only and self._resumed_phase != "end":
            raise ValueError(
                "grade_only needs the checkpoint saved when the episode's round ended; "
                f"this segment resumed from {self._resumed_phase or 'no checkpoint'}"
            )
        if self._knobs.checkpoint_interval_s > 0 and not self._knobs.grade_only:
            self._checkpoint_task = asyncio.create_task(
                self._checkpoint_loop(), name="env-bridge-checkpoints"
            )
        if self.git is not None and not self._knobs.grade_only:
            self._repack_task = asyncio.create_task(self._repack_loop(), name="env-bridge-repack")

    def restore_state_from_events(self, events):
        """Allow --resume only when the last segment left a checkpoint; on_round_advanced restores from it.

        A checkpoint saved during the round matches the log only up to its SyncodeCheckpointSaved event, so
        the log must end there (cut_run_at_checkpoint)."""
        saved = (
            None if self.run_dir is None else self.run_dir / "syncode" / "checkpoint" / "state.json"
        )
        if saved is None or not saved.exists():
            raise ValueError("this episode has no checkpoint to resume from; start a fresh run")
        state = json.loads(saved.read_text())
        if state.get("phase") == "mid":
            last = events[-1] if events else None
            if not isinstance(last, SyncodeCheckpointSaved) or last.event_id != state["event_id"]:
                raise ValueError(
                    "the checkpoint was saved during the round, so the log must end at its "
                    f"syncode_checkpoint_saved event {state['event_id']}: cut it with cut_run_at_checkpoint"
                )

    def resumes_at_log_end(self) -> bool:
        # Agents act through bash between messages; a resumed episode continues after their last command.
        return True

    def get_virtual_clock_config(self) -> VirtualClockConfig | None:
        k = self._knobs
        if not k.virtual_clock:
            return None
        return VirtualClockConfig(
            base_latency_s=k.virtual_base_latency_s,
            output_tokens_per_second=k.virtual_output_tokens_per_second,
            input_tokens_per_second=k.virtual_input_tokens_per_second,
            per_agent_time=k.virtual_time_per_agent,
            start_stagger_s=k.virtual_start_stagger_s,
        )

    def _clock(self) -> VirtualClock | None:
        """The runtime's virtual clock, or None at wall-clock pace."""
        if not self._knobs.virtual_clock:
            return None
        return self.runtime.virtual_clock

    def get_early_round_end_trigger(self):
        trigger = super().get_early_round_end_trigger()
        if trigger is not None or self.closed:
            return trigger
        if self.virtual_timed_out:
            return "virtual_timeout"
        if self._knobs.grade_only and self._round_started is not None:
            # The round already ended in an earlier segment: end it again, as it ended then, before any
            # command runs (commands are refused while this returns a trigger).
            if self._resumed_trigger is not None:
                return self._resumed_trigger
            return "grade_only"
        if self._clock() is None and self._round_started is not None:
            # The runtime times a segment from its own start and counts checkpoint stops, so the budget
            # (earlier segments included, checkpoint stops left out) is checked here.
            left = self._seconds_remaining()
            if left is not None and left <= 0:
                return "round_timeout"
        return None

    async def _run_command(self, agent_id, command):
        if self._knobs.seat_seconds is not None:
            own = self._agent_seconds_remaining(agent_id)
            if own is not None and own <= 0:
                self._command_seconds.pop(agent_id, None)
                return {
                    "returncode": 125,
                    "seconds": 0.0,
                    "output": "[harness] Not run: your time is used up. Call finish() now.",
                }
        recent = self._recent.setdefault(agent_id, [])
        recent.append(command)
        del recent[:-3]
        if len(recent) == 3 and len(set(recent)) == 1:
            # Open models can collapse into re-issuing one command; its output would not change.
            self._repeats_blocked += 1
            self._command_seconds.pop(agent_id, None)
            return {
                "returncode": 125,
                "seconds": 0.0,
                "output": "[harness] Not run: this is the same command as your previous two, and its output "
                "would be the same. Use what you already saw and do something different.",
            }
        clock = self._clock()
        before = self.episode.probe.used
        concurrent = clock is not None and self._knobs.concurrent_commands
        command_start = 0.0
        if clock is not None:
            command_start = clock.time()
        started = time.monotonic()
        if concurrent:
            assert clock is not None
            clock.begin_command(
                agent_id=agent_id,
                elapsed_s=lambda: time.monotonic() - started,
                recheck_interval_s=COMMAND_RECHECK_SECONDS,
            )
        try:
            if self.git is not None:
                result = await blocking(
                    run_argv,
                    self._sandbox_argv(agent_id, command),
                    self.workspaces[agent_id],
                    {},
                    self._knobs.command_timeout,
                    self._knobs.output_limit,
                )
            else:
                # Legacy track: runs without the team harness share one workspace, no sandbox.
                result = await blocking(
                    run_shell,
                    command,
                    self.workspaces[agent_id],
                    dict(self._env, SYNCODE_AGENT=agent_id),
                    self._knobs.command_timeout,
                    self._knobs.output_limit,
                    True,
                )
        finally:
            ran = (
                time.monotonic() - started
            )  # the environment's own bookkeeping below is not the agent's time
            if concurrent:
                assert clock is not None
                clock.command_ran(agent_id=agent_id, ran_s=ran)
        self._time_step(agent_id=agent_id, step="run", seconds=ran)
        if self.git is not None:
            bookkeeping = time.monotonic()
            await blocking(self._after_git_command, agent_id, before, command)
            self._time_step(
                agent_id=agent_id, step="after_git", seconds=time.monotonic() - bookkeeping
            )
            if self._answer_wake:
                async with self._lock:
                    woken = await blocking(self._refresh_wakes)
                if woken:
                    self.version += 1
                    self.runtime.notify_workspace_changed()  # wakes agents that finished on another answer
        # Legacy track: the team_tools board of the h*/o* arms.
        if self.team is not None:
            board_before = len(self.team.board)
            await blocking(self.team.scan, agent_id)
            if self._knobs.oracle_harness:
                await blocking(self._oracle_facts, before)
            if len(self.team.board) != board_before:
                self.version += 1  # wakes teammates waiting on workspace changes
                self.runtime.notify_workspace_changed()
        if clock is not None:
            # Only the released agent executes, so every probe charged meanwhile is this command's.
            # Its probes queue on the team channel in simulated time, one probe_seconds each.
            # The command started at command_start; with concurrent commands the clock may have moved on.
            now = command_start
            probes = self.episode.probe.used - before
            end = now + ran
            if probes:
                shared = self.inst.probe_channel == "team"
                start = max(now, self._channel_free) if shared else now
                self.probe_wait_seconds += start - now
                for i in range(probes):
                    self._probe_done[before + i] = start + (i + 1) * self.inst.probe_seconds
                finish = start + probes * self.inst.probe_seconds
                if shared:
                    self._channel_free = finish
                end = max(end, finish)
            self._command_seconds[agent_id] = end - now
        return result

    def scenario_tool_timeout_s(self, tool_name):
        """Under simulated time a command returns only after its simulated duration, which waits on every
        teammate's in-flight request; cutting it off at the wall-clock cap hides the output of a command that
        already ran (files written, pushes made, reference runs charged). The command itself stays bounded
        by command_timeout. In wall-clock time the cut-off sits above command_timeout, so a command that is still
        running is never reported as cancelled while it goes on holding the agent's lock."""
        if tool_name in ("act", "bash") and self._knobs.virtual_clock:
            return None
        default = super().scenario_tool_timeout_s(tool_name=tool_name)
        if tool_name in ("act", "bash") and default is not None:
            return max(default, self._knobs.command_timeout + TOOL_TIMEOUT_MARGIN_SECONDS)
        return default

    def _team_clock(self):
        """Simulated seconds for team records; wall seconds since the round started without a virtual clock."""
        if self._clock() is not None:
            return self._elapsed()
        return self._wall_elapsed()

    def _sandbox_argv(self, agent_id, command):
        """bwrap argv for one agent: its clone, origin, the team view and its own team socket; no teammates' clones."""
        sock_dir = Path(self.episode.sock_path).parent
        server = self.team_server
        view = None
        if self.team_log is not None and self.team_log.view_dir is not None:
            view = self.team_log.view_dir
        reference = None
        if self.inst.version == "external_program_v1":
            reference = Path(self.inst.rules["reference_dir"])
        image = None
        overlay = None
        if self.inst.version == "external_program_v2":
            image = Path(self.inst.rules["image"])
            overlay = sock_dir / "overlay" / agent_id
        data_room = None
        if self.inst.version == "diligence_v1":
            data_room = Path(self.inst.rules["dataroom_dir"])
        read_only = {}
        path_dirs = ()
        if self.inst.version == "lean_project_v1":
            # The Lean toolchain, and the project's built dependencies where Lake looks for them.
            read_only = {
                LEAN_TOOLCHAIN_DIR: Path(self.inst.rules["toolchain_dir"]),
                "/workspace/repo/.lake/packages": Path(self.inst.rules["packages_dir"]),
            }
            path_dirs = (LEAN_TOOLCHAIN_DIR + "/bin",)
        devices = ()
        read_write = {}
        kernel_env = {}
        if self.inst.version == "kernel_opt_v1":
            read_only, path_dirs, devices, read_write, kernel_env = self._kernel_sandbox(
                agent_id=agent_id
            )
        mounts = SandboxMounts(
            clone=self.workspaces[agent_id],
            origin=self.git.origin,
            team_view=view,
            team_socket=server.sockets[agent_id],
            team_bin=server.bin_dir,
            tmp=sock_dir / "tmp" / agent_id,
            env_sockets={"probe": Path(self.episode.sock_path)},
            reference=reference,
            data_room=data_room,
            image=image,
            overlay=overlay,
            read_only=read_only,
            path_dirs=path_dirs,
            devices=devices,
            read_write=read_write,
        )
        env = {
            "SYNCODE_AGENT": agent_id,
            "SYNCODE_PROBE_SOCK": "/run/env/probe.sock",
            "TEAM_SOCK": SANDBOX_SOCKET,
            "PYTHONDONTWRITEBYTECODE": "1",
            **kernel_env,
        }
        return sandbox_argv(command=command, mounts=mounts, env=env)

    def _kernel_sandbox(self, agent_id):
        """kernel_opt_v1 sandbox additions for one agent (kernelopt.task.sandbox_layout), on the GPU its seat
        takes from KERNEL_AGENT_GPUS or the instance's agent_gpus."""
        from kernelopt import task as kernel_task

        gpu = kernel_task.agent_gpu(rules=self.inst.rules, seat_index=self.seats.index(agent_id))
        layout = kernel_task.sandbox_layout(
            instance_dir=self.instance_dir, rules=self.inst.rules, gpu=gpu
        )
        return layout.read_only, layout.path_dirs, layout.devices, layout.read_write, layout.env

    def _after_git_command(self, agent_id, first_probe, command):
        """The agent's wip mirror, oracle facts, main's new commits into the team log and a snapshot of main,
        and whether a push in this command left the agent's commits off main. Only the main bookkeeping
        holds the team-wide git lock."""
        moved = False
        step = time.monotonic()
        if self._peer_status():
            moved = self.git.mirror_wip(seat=agent_id)
        waited = time.monotonic()
        self._time_step(agent_id=agent_id, step="mirror", seconds=waited - step)
        with self._git_lock:
            locked = time.monotonic()
            self._time_step(agent_id=agent_id, step="git_lock_wait", seconds=locked - waited)
            landed = self._after_git_command_locked(
                agent_id=agent_id, first_probe=first_probe, command=command
            )
            self._time_step(agent_id=agent_id, step="git_locked", seconds=time.monotonic() - locked)
        if self._peer_status() and (moved or landed):
            refreshing = time.monotonic()
            self._refresh_wip()
            self._time_step(
                agent_id=agent_id, step="refresh_wip", seconds=time.monotonic() - refreshing
            )
        reading = time.monotonic()
        self._clone_status[agent_id] = self.git.clone_status(
            seat=agent_id, path_filter=self._deliverable_filter()
        )
        self._time_step(agent_id=agent_id, step="clone_status", seconds=time.monotonic() - reading)

    def _refresh_wip(self):
        """Re-read every seat's wip status: after its mirror moved, or main moved, which changes every distance.

        A deliverable file that newly appears in one seat's wip while another seat's wip changes it, or
        another seat's open claim names it, gets both seats a one-line notice, once per pair and file.
        """
        with self._wip_lock:
            before = self._wip
            self._wip = self.git.wip_statuses()
            self._tell_overlaps(before=before, after=self._wip)

    def _tell_overlaps(self, before: dict[str, WipStatus], after: dict[str, WipStatus]):
        """Notices for files that two seats' wip both change, or that one seat's wip changes while
        another's open claim names them, for the pairs and files not told yet: one line per seat
        and file. A file deliverable gets none, since every seat edits that one file."""
        deliverable = str(self.manifest["deliverable"])
        if deliverable and not deliverable.endswith("/"):
            return
        # (recipient, path) -> teammates changing it, teammates holding it in a claim, and
        # teammates who just started changing it.
        changing: dict[tuple[str, str], list[str]] = {}
        holding: dict[tuple[str, str], list[str]] = {}
        started: dict[tuple[str, str], list[str]] = {}
        for seat, status in after.items():
            old = set()
            if seat in before:
                old = set(before[seat].files)
            for path in status.files:
                if path in old or not path.startswith(deliverable):
                    continue
                for other, theirs in after.items():
                    if other == seat or path not in theirs.files:
                        continue
                    if not self._first_told(seat, other, path):
                        continue
                    changing.setdefault((seat, path), []).append(
                        f"{other} ({_wip_text(status=theirs)})"
                    )
                    started.setdefault((other, path), []).append(
                        f"{seat} ({_wip_text(status=status)})"
                    )
                with self.team_log.lock:
                    claims = self.team_log.claimed_files(path=path)
                for holder, claim in claims:
                    if holder == seat or not self._first_told(seat, holder, path):
                        continue
                    holding.setdefault((seat, path), []).append(f"{holder} (claim {claim})")
                    started.setdefault((holder, path), []).append(
                        f"{seat} ({_wip_text(status=status)})"
                    )
        notices: list[tuple[str, str]] = []
        # Without the message channel (messages ablation) the notices leave out the send() hint.
        comms = self._knobs.comms_enabled
        for (seat, path), names in changing.items():
            shown = path.removeprefix(deliverable)
            hint = ""
            if comms:
                hint = f' `send(to=["@{shown}"])` reaches everyone on it.'
            notices.append(
                (
                    seat,
                    f"Teammates also changing {shown}: {_name_list(names=names)}.{hint}",
                )
            )
        for (seat, path), names in holding.items():
            shown = path.removeprefix(deliverable)
            hint = ""
            if comms:
                hint = f' `send(to=["@{shown}"])` to split the work.'
            notices.append(
                (
                    seat,
                    f"{shown} is named in a teammate's claim: {_name_list(names=names)}.{hint}",
                )
            )
        for (seat, path), names in started.items():
            shown = path.removeprefix(deliverable)
            notices.append(
                (
                    seat,
                    f"{_name_list(names=sorted(set(names)))} started changing {shown}, "
                    "which you change or claim.",
                )
            )
        if not notices:
            return
        with self.team_log.lock:
            for seat, line in notices:
                self.team_log.notices[seat].append(line)

    def _clone_note(self, agent_id: str, payload: dict[str, Any], failed: bool):
        """your_clone: the agent's uncommitted files and unpushed commits under the deliverable,
        and for how long.

        Shown after a failed push or when the unpushed commits or the time the clone has differed from
        main first reach one of UNPUSHED_MARKS / UNSHARED_SECONDS_MARKS, so it is news when it comes.
        """
        status = self._clone_status.pop(agent_id, None)
        if status is None:
            return
        dirty, ahead = status.uncommitted_files, status.unpushed_commits
        if not dirty and not ahead:
            self._unshared_since.pop(agent_id, None)
            self._clone_marks.pop(agent_id, None)
            return
        since = self._unshared_since.setdefault(agent_id, self._team_clock())
        unshared = self._team_clock() - since
        marks = (
            sum(ahead >= m for m in UNPUSHED_MARKS),
            sum(unshared >= m for m in UNSHARED_SECONDS_MARKS),
        )
        shown = self._clone_marks.get(agent_id, (0, 0))
        if failed or marks[0] > shown[0] or marks[1] > shown[1]:
            parts = []
            if dirty:
                parts.append(f"{dirty} file(s) changed and not committed")
            if ahead:
                parts.append(f"{ahead} commit(s) not pushed to origin/main")
            where = self.manifest["deliverable"] or "your clone"
            payload["your_clone"] = (
                f"{where}: {', '.join(parts)}, for {round(unshared)} s. Only origin/main is graded."
            )
        self._clone_marks[agent_id] = (max(marks[0], shown[0]), max(marks[1], shown[1]))

    def _first_told(self, seat: str, other: str, path: str) -> bool:
        """True the first time this pair of seats is told about ``path``; records it."""
        key = (min(seat, other), max(seat, other), path)
        if key in self._overlaps_told:
            return False
        self._overlaps_told.add(key)
        return True

    def resolve_recipients(self, agent_id: str, to: list[str]) -> list[str]:
        """Agent IDs as given; ``@PATH`` expands to the teammates changing PATH or who pushed it lately."""
        resolved: list[str] = []
        for name in to:
            if not name.startswith("@"):
                resolved.append(name)
                continue
            group = self._file_group(agent_id=agent_id, path=name[1:])
            if not group:
                raise ValueError(
                    f"nobody else is changing {name[1:]}, holds it in a claim or pushed it in the last "
                    f"{FILE_GROUP_PUSH_SECONDS:g} s; send to agent IDs or omit to"
                )
            resolved.extend(group)
        return list(dict.fromkeys(resolved))

    def _file_group(self, agent_id: str, path: str) -> list[str]:
        """Teammates whose wip changes ``path``, whose open claim names it, or who pushed it within
        FILE_GROUP_PUSH_SECONDS.

        ``path`` may be given relative to the deliverable.
        """
        deliverable = str(self.manifest["deliverable"])
        wanted = {path, deliverable + path}
        members = [seat for seat, status in self._wip.items() if wanted & set(status.files)]
        if self.team_log is not None:
            since = self._team_clock() - FILE_GROUP_PUSH_SECONDS
            with self.team_log.lock:
                members.extend(
                    record.author
                    for record in self.team_log.records
                    if record.kind == "git_push"
                    and record.vt >= since
                    and wanted & set(record.files)
                )
                for name in wanted:
                    members.extend(holder for holder, _ in self.team_log.claimed_files(path=name))
        return [seat for seat in dict.fromkeys(members) if seat != agent_id and seat in self.seats]

    def _after_git_command_locked(self, agent_id, first_probe, command):
        """The main bookkeeping, under the team-wide git lock; True when new commits reached main."""
        if self._knobs.oracle in ("facts", "both"):
            self._oracle_facts(first_probe)
        if PUSH_COMMAND.search(command):
            unlanded = self.git.unlanded(seat=agent_id)
            if unlanded:
                self._push_failed[agent_id] = (
                    unlanded,
                    self._push_targets(agent_id=agent_id, command=command),
                )
            else:
                self._push_failed.pop(agent_id, None)
        commits = self.git.new_commits()
        if not commits:
            return False
        self._main_commits += len(commits)
        for commit in commits:
            stat = self.git.commit_stat(commit=commit.commit, author=commit.author)
            self.team_log.git_push(
                author=commit.author,
                commit=commit.commit,
                subject=commit.subject + _stat_note(stat=stat),
                files=stat.files,
            )
        if self.run_dir is not None:
            self._snapshots += 1
            # Named and logged by the team's simulated time, or by wall seconds without a virtual clock.
            if self._clock() is not None:
                vt = self._team_elapsed()
            else:
                vt = self._wall_elapsed()
            name = f"{self._snapshots:04d}_{vt:.1f}"
            dest = self._local_dir / "snapshots" / name
            self.git.export(dest, "main")
            graded = self._tracker is not None and self._grade_due(vt=vt)
            # Only a snapshot left for a live grade stays on node-local disk (until the episode's local
            # directory is removed); every other one goes once its archive is in the run directory. Keeping
            # an uncompressed copy of main per push filled a 157 GB /tmp within hours (seen with 128 agents on pandoc).
            self._archiver.submit(
                directory=dest,
                archive=self.run_dir / "snapshots" / f"{name}.tar.gz",
                remove=not graded,
            )
            if graded:
                self._graded_vt, self._graded_commits = vt, self._main_commits
                evaluate, instance_dir = (
                    grader(instance_version=self.inst.version),
                    str(self.instance_dir),
                )
                self._tracker.snapshot(
                    vt=vt,
                    wall=self._wall_elapsed(),
                    index=self._snapshots,
                    path=dest,
                    grade=lambda path: evaluate(path, instance_dir).get("score", 0.0),
                    team=self.team_log.summary(),
                    totals={agent: dict(u) for agent, u in self.usage.items()},
                )
        return True

    def _grade_due(self, vt: float) -> bool:
        """Whether main's snapshot at `vt` is graded live (wandb_grade_interval_s, wandb_grade_min_commits)."""
        if self._graded_vt is None:
            return True
        k = self._knobs
        return (
            vt - self._graded_vt >= k.wandb_grade_interval_s
            and self._main_commits - self._graded_commits >= k.wandb_grade_min_commits
        )

    def _finish_git(self, trigger, final_grades):
        """Save the checkpoint, grade each clone (DeLM-style per-worker scores), keep origin.git, and grade main
        as the team result. The checkpoint goes first: after a wall-clock cut the driver kills the episode a few
        minutes later, and a team's clones take one full test suite each. A cut (round_timeout under a
        virtual clock) skips the per-clone grades, since the episode resumes and grades them when it really
        ends. The clone grades go to `final_grades` ahead of the snapshot grades still queued for wandb.

        origin.git and final_main are stored as origin.git.tar.gz and final_main.tar.gz; main is graded from a
        node-local export."""
        out = self.run_dir / "syncode"
        self._archiver.drain()  # snapshots and retired clones reach the run directory before the checkpoint
        self._save_checkpoint(dest=out / "checkpoint", phase="end", trigger=trigger, event_id=None)
        futures = {}
        # Under a virtual clock, round_timeout is the wall safety net cutting the episode, which resumes
        # later. Without one it is the budget running out: the episode's real end.
        cut = trigger == "round_timeout" and self._clock() is not None
        if not cut and os.environ.get("PB_FINAL_WORKERS"):
            # The agents have stopped, so the final grades (and the live grades still queued) may use more test
            # workers than the live grades did while the agents needed the CPUs (local bench, pb_pandoc_bench).
            os.environ["PB_WORKERS"] = os.environ["PB_FINAL_WORKERS"]
        if not cut:
            evaluate = grader(instance_version=self.inst.version)
            futures = {
                seat: final_grades.submit(evaluate, str(clone), str(self.instance_dir))
                for seat, clone in self.workspaces.items()
                # Only a directory deliverable (a program) is graded per clone: a file deliverable
                # (a report or an answer) is graded by judge calls, too many to repeat per clone.
                if seat in self.seats and (clone / self.manifest["deliverable"]).is_dir()
            }
        if self._tracker is not None:
            self._tracker.drain_into(final_grades)
        for seat, future in futures.items():
            self._worker_scores[seat] = round(future.result().get("score", 0.0), 4)
        for old in (
            "origin.git",
            "final_main",
        ):  # written by an earlier segment of a resumed episode
            shutil.rmtree(out / old, ignore_errors=True)
        write_archive(directory=self.git.origin, archive=out / "origin.git.tar.gz", exclude=())
        local_main = self._local_dir / "final_main"
        shutil.rmtree(local_main, ignore_errors=True)
        main = self.git.export(local_main, "main")
        write_archive(directory=main, archive=out / "final_main.tar.gz", exclude=())
        self.team_log.export(self.run_dir / "team_log.jsonl")
        self.workspaces = dict.fromkeys(self.seats, main)

    def _elapsed(self):
        """The calling agent's simulated seconds since the episode started, across resumed segments."""
        return self._vt_offset + self._clock().round_elapsed_s()

    def _team_elapsed(self):
        """Simulated seconds the team has reached (the latest agent's, with per-agent time), across segments."""
        return self._vt_offset + self._clock().team_elapsed_s()

    def _wall_elapsed(self):
        """Wall seconds since the episode started, across resumed segments (for tracking only)."""
        if self._round_started is None:
            return self._wall_offset
        return self._wall_offset + time.monotonic() - self._round_started

    def _paused_now(self):
        """Wall seconds agents were stopped by mid-round checkpoints so far, the stop in progress included."""
        if self._pause_started is None:
            return self._paused_seconds
        return self._paused_seconds + time.monotonic() - self._pause_started

    def _budget_elapsed(self):
        """Wall seconds of the round's time limit used so far: wall seconds without checkpoint stops."""
        return self._wall_elapsed() - self._paused_now()

    def get_max_round_duration_seconds(self):
        """The runtime's wall limit for the round. Without a virtual clock the scenario ends the round at
        its time limit (get_early_round_end_trigger), which does not count checkpoint stops, so the runtime's
        limit is a later safety net."""
        if self._knobs.virtual_clock:
            return self._knobs.max_round_duration_seconds
        return self._knobs.max_round_duration_seconds + CHECKPOINT_PAUSE_ALLOWANCE_SECONDS

    async def on_round_ended(self, round_number: int, trigger: str) -> None:
        # A mid-round save in progress finishes before the round's end takes the locks and grades.
        self._checkpoint_stop.set()
        if self._checkpoint_task is not None:
            await self._checkpoint_task
            self._checkpoint_task = None
        self._repack_stop.set()
        if self._repack_task is not None:
            await self._repack_task
            self._repack_task = None
        await super().on_round_ended(round_number=round_number, trigger=trigger)

    async def _repack_loop(self) -> None:
        """Repack origin every REPACK_INTERVAL_SECONDS until the round ends. It takes no lock: a repack runs
        safely beside pushes and wip mirrors."""
        while True:
            try:
                await asyncio.wait_for(self._repack_stop.wait(), timeout=REPACK_INTERVAL_SECONDS)
                return
            except asyncio.TimeoutError:
                pass
            started = time.monotonic()
            try:
                packs = await blocking(self.git.repack)
            except Exception:
                logger.exception("repacking origin failed; the episode goes on")
                continue
            logger.info("origin repacked in %.1f s: %d packs", time.monotonic() - started, packs)

    async def _checkpoint_loop(self) -> None:
        """Save a mid-round checkpoint whenever one is due, until the round ends."""
        while await self._wait_for_checkpoint_due():
            try:
                await self.save_mid_checkpoint(
                    settle_seconds=CHECKPOINT_SETTLE_SECONDS,
                    lock_wait_seconds=CHECKPOINT_LOCK_WAIT_SECONDS,
                )
            except Exception:
                logger.exception("mid-round checkpoint failed; the episode goes on without it")

    async def _wait_for_checkpoint_due(self) -> bool:
        """True once checkpoint_interval_s wall seconds have passed, False when the round ends first."""
        try:
            await asyncio.wait_for(
                self._checkpoint_stop.wait(), timeout=self._knobs.checkpoint_interval_s
            )
        except asyncio.TimeoutError:
            return True
        return False

    async def save_mid_checkpoint(self, settle_seconds: float, lock_wait_seconds: float) -> None:
        """Save a checkpoint during the round and log the SyncodeCheckpointSaved event a resumed run's log is
        cut after. Agents' model requests go on meanwhile. Every agent lock is requested at once; an agent is
        stopped as soon as its command in flight ends. After `lock_wait_seconds` the save goes ahead without the
        agents still running a command: their clones are saved mid-command, which only matters if the episode
        is resumed from this checkpoint (the resume note tells agents to check git status). The team lock and
        the git lock are held for the save, so those agents cannot record or start another command until it
        ends. on_round_ended does not run alongside: it waits for a save in progress first."""
        # Agents stop as their locks are taken, so the stop is counted from the first request.
        self._pause_started = time.monotonic()
        requests = {
            agent: asyncio.ensure_future(lock.acquire())
            for agent, lock in self._agent_locks.items()
        }
        await asyncio.wait(requests.values(), timeout=lock_wait_seconds)
        held = []
        for agent, request in requests.items():
            if not request.done():
                request.cancel()
                try:
                    await request
                except asyncio.CancelledError:
                    continue
            held.append(self._agent_locks[agent])
        busy = len(requests) - len(held)
        try:
            await asyncio.sleep(settle_seconds)
            async with self._lock:
                if self.closed:
                    return
                started = time.monotonic()
                wall = self._wall_elapsed()
                name = f"wall_{int(wall):06d}"
                event = SyncodeCheckpointSaved(
                    round_number=self.runtime.current_round, name=name, wall_elapsed=round(wall, 1)
                )
                await self.runtime.event_logger.log(event=event)
                await blocking(self._write_mid_checkpoint, name=name, event_id=event.event_id)
                self._checkpoint_seconds.append(round(time.monotonic() - started, 1))
                logger.info(
                    "checkpoint %s saved in %.1f s (%d agents still in a command were saved as they were)",
                    name,
                    self._checkpoint_seconds[-1],
                    busy,
                )
        finally:
            self._paused_seconds = self._paused_now()
            self._pause_started = None
            for lock in held:
                lock.release()

    def _write_mid_checkpoint(self, name: str, event_id: str) -> None:
        """Write syncode/checkpoints/<name> and point syncode/checkpoint at it."""
        assert self.run_dir is not None and self._archiver is not None
        out = self.run_dir / "syncode"
        self._archiver.drain()  # snapshots taken so far reach the run directory first
        with self._git_lock:
            self._save_checkpoint(
                dest=out / "checkpoints" / name, phase="mid", trigger=None, event_id=event_id
            )
        link = out / "checkpoint"
        if link.exists() and not link.is_symlink():
            shutil.rmtree(link)  # the end-of-round checkpoint of an earlier segment
        staged = out / "checkpoint.link"
        staged.unlink(missing_ok=True)
        staged.symlink_to(target=Path("checkpoints") / name)
        staged.replace(target=link)

    def _save_checkpoint(
        self, dest: Path, phase: str, trigger: str | None, event_id: str | None
    ) -> None:
        """Repositories, agents' /tmp (team.tar.gz, tmp.tar.gz) and environment state, so `--resume` can continue
        this episode. `phase` is "end" (the round ended, with `trigger`) or "mid" (saved during the round, at the
        SyncodeCheckpointSaved event `event_id`). Written beside `dest` and moved into place, so a save cut off
        halfway leaves the previous checkpoint."""
        partial = dest.with_name(dest.name + ".partial")
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        self.git.save(archive=partial / "team.tar.gz")
        tmp = Path(self.episode.sock_path).parent / "tmp"
        if tmp.is_dir():
            write_archive(directory=tmp, archive=partial / "tmp.tar.gz", exclude=AGENT_TMP_CACHES)
        clock = self._clock()
        state = dict(
            phase=phase,
            trigger=trigger,
            event_id=event_id,
            checkpoint_seconds=self._checkpoint_seconds,
            virtual_elapsed=self._team_elapsed() if clock is not None else None,
            wall_elapsed=self._wall_elapsed(),
            paused_seconds=self._paused_now(),
            snapshots=self._snapshots,
            version=self.version,
            actions=self.actions,
            tokens_used=self.tokens_used,
            usage=self.usage,
            probe_wait_seconds=self.probe_wait_seconds,
            oracle_posted=sorted(self._oracle_posted),
            team_log=self.team_log.state(),
            time_notes=self._time_notes,
            unshared_since=self._unshared_since,
            refreshes=self._refreshes,
            seat_started=self._seat_started,
            overlaps_told=sorted(self._overlaps_told),
            main_commits=self._main_commits,
            repeats_blocked=self._repeats_blocked,
            recent=self._recent,
            skills_loaded=(
                {s: sorted(v) for s, v in self.skills.loaded.items()} if self.skills else None
            ),
            skills_history=self.skills.history if self.skills else None,
        )
        (partial / "state.json").write_text(json.dumps(state, indent=1))
        if dest.is_symlink():
            dest.unlink()
        else:
            shutil.rmtree(dest, ignore_errors=True)
        partial.rename(dest)

    def _restore_state(self, state):
        self._resume_notice = set(self.seats)
        self._resume_note = state.get("resume_note", "")
        # Checkpoints from before mid-round saves were all saved when the round ended.
        self._resumed_phase = state.get("phase", "end")
        self._resumed_trigger = state.get("trigger")
        self._checkpoint_seconds = state.get("checkpoint_seconds", [])
        if self._resumed_phase == "mid":
            self._resume_note = " ".join(
                n for n in (self._resume_note, RESUMED_AT_CHECKPOINT_NOTE) if n
            )
        self._vt_offset = state["virtual_elapsed"] or 0.0
        self._wall_offset = state.get(
            "wall_elapsed", 0.0
        )  # absent in older checkpoints
        # Absent in older checkpoints, whose time limit counted checkpoint stops.
        self._paused_seconds = state.get("paused_seconds", 0.0)
        self._snapshots = state["snapshots"]
        self.version = state["version"]
        self.actions.update(state["actions"])
        self.tokens_used = state["tokens_used"]
        self.usage.update(state["usage"])
        self.probe_wait_seconds = state["probe_wait_seconds"]
        self._oracle_posted = set(state["oracle_posted"])
        self.team_log.restore(state["team_log"])
        if "time_notes" in state:
            self._time_notes = state["time_notes"]
        else:
            # Checkpoints from before the 40%-left note list the agents that got the
            # wrap-up note.
            self._time_notes = dict.fromkeys(state["wrapped"], len(TIME_LEFT_MARKS))
        # Absent in checkpoints written while your_clone was off.
        self._unshared_since = state.get("unshared_since", {})
        self._overlaps_told = {tuple(k) for k in state.get("overlaps_told", [])}
        self._refreshes = state.get(
            "refreshes", {}
        )  # absent in checkpoints from before seats could get new agents
        self._seat_started = state.get("seat_started", {})  # absent before seat_seconds
        self._main_commits = state["main_commits"]
        self._repeats_blocked = state["repeats_blocked"]
        self._recent = state["recent"]
        if self.skills is not None and state["skills_loaded"] is not None:
            self.skills.loaded = {s: set(v) for s, v in state["skills_loaded"].items()}
            self.skills.history = state["skills_history"]
        if self._knobs.oracle in ("facts", "both"):
            self._oracle_facts(
                0
            )  # rebuild which alternatives the logged runs ruled out; posted facts stay posted

    # Oracle facts (oracle facts/both, or oracle_harness): cli_tool banks only, whose rules name
    # the facts.
    def _oracle_facts(self, first_probe):
        """Post a FACT once the team's runs, pooled, have ruled out every other option of that fact."""
        from syncode.cli_tool import alternatives, behavior, describe

        if self._alternatives is None:
            self._alternatives = list(alternatives(self.inst.rules))
            self._open = {}  # fact -> alternative rule sets not yet ruled out
            for fact, alt in self._alternatives:
                self._open.setdefault(fact, []).append(alt)
        log = Path(self.episode.probe.log)
        rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        for row in rows[first_probe:]:
            request = row.get("request") or {}
            truth = behavior(request, self.inst.rules)
            for fact, alts in self._open.items():
                if fact not in self._oracle_posted:
                    alts[:] = [alt for alt in alts if behavior(request, alt) == truth]
            for fact in sorted(
                f for f, alts in self._open.items() if not alts and f not in self._oracle_posted
            ):
                self._oracle_posted.add(fact)
                if self.team_log is not None:
                    self.team_log.oracle_fact(
                        key=str(fact).lower()[:60],
                        text=describe(fact, self.inst.rules),
                        evidence="the team's runs of the reference, pooled, rule out every alternative",
                    )
                else:
                    self.team.post(
                        "oracle",
                        "FACT",
                        describe(fact, self.inst.rules)[:100],
                        f"fact={fact}",
                        origin="oracle",
                    )

    def _deliverable_filter(self):
        """The path prefix clone status reports on: the deliverable directory, or None for all."""
        return str(self.manifest["deliverable"]) or None

    def _seconds_remaining(self):
        clock = self._clock()
        if clock is not None:
            if self._knobs.virtual_round_seconds is None:
                return None
            return self._knobs.virtual_round_seconds - self._elapsed()
        if self._round_started is None:
            return None
        return self._knobs.max_round_duration_seconds - self._budget_elapsed()

    def _agent_seconds_remaining(self, agent_id):
        """Seconds left for the agent now in this seat: its own seat_seconds when set, never past
        the episode's end; otherwise the episode's."""
        left = self._seconds_remaining()
        if self._knobs.seat_seconds is None or self._round_started is None:
            return left
        own = self._knobs.seat_seconds - (
            self._wall_elapsed() - self._seat_started.get(agent_id, 0.0)
        )
        if left is None:
            return own
        return min(own, left)

    def _agent_budget(self):
        """The time limit an agent is told and its time notes are measured against."""
        if self._knobs.seat_seconds is not None:
            return self._knobs.seat_seconds
        if self._knobs.virtual_clock:
            return self._knobs.virtual_round_seconds
        return self._knobs.max_round_duration_seconds

    def _versions_workspace_content(self):
        """Only a shared directory is hashed after each command. In git mode every clone is
        private: teammates see work through pushes, which bump the version in
        _after_git_command, and no tool waits on a workspace version."""
        return self.git is None

    def _workspace_version(self, agent_id):
        return self.version

    # Legacy track: the oracle split of the *_oracle arms (cli_tool banks).
    def _split(self):
        """Operations in dependency order, dealt round robin: roots spread over everyone first."""
        nodes = self.inst.rules["nodes"]
        depth = {}

        def level(name):
            if name not in depth:
                depth[name] = 1 + max((level(p) for p in nodes[name]["parents"]), default=-1)
            return depth[name]

        ops = sorted(nodes, key=lambda n: (level(n), n))
        return {s: ops[i :: len(self.seats)] for i, s in enumerate(self.seats)}

    # Legacy track: the probe feed of the *_feed arms.
    def _teammate_probes(self, agent_id, limit=40):
        if self.episode is None or not self._knobs.probe_feed:
            return None
        log = Path(self.episode.probe.log)
        rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        clock = self._clock()
        now = clock.time() if clock is not None else None
        seen = self._feed_seen[agent_id]
        # Under simulated time a teammate's probe is visible once it has finished on the channel.
        ready = [
            i
            for i in range(len(rows))
            if i not in seen
            and rows[i].get("agent") != agent_id
            and (now is None or self._probe_done.get(i, 0.0) <= now)
        ]
        seen.update(ready)
        new = [rows[i] for i in ready]
        feed = [
            dict(
                by=r.get("agent"),
                id=r["response"].get("probe_id"),
                request=r.get("request"),
                stdout=r["response"].get("stdout"),
                stderr=r["response"].get("stderr"),
                returncode=r["response"].get("returncode"),
            )
            for r in new
        ]
        if (
            len(feed) > limit
        ):  # keep tool results bounded; the oldest are dropped, not hidden silently
            return dict(omitted=len(feed) - limit, probes=feed[-limit:])
        return feed

    async def _delivery(self, agent_id, carrier, result=""):
        payload = json.loads(await super()._delivery(agent_id, carrier, result))
        if self._knobs.team_harness:
            payload.pop(
                "workspace_version"
            )  # only wait(until=...) reads it, and the harness has no wait
        reminders, skills = [], []
        if agent_id in self._resume_notice:
            self._resume_notice.discard(agent_id)
            reminders.append(
                "The episode was paused and has now resumed where it stopped. Tool calls rejected while "
                'it paused ("The episode has ended") did not run: run them again if you still need them.'
                + (" " + self._resume_note if self._resume_note else "")
            )
        left_now = self._agent_seconds_remaining(agent_id)
        budget = self._agent_budget()
        passed = 0
        if left_now is not None and budget:
            passed = time_marks_passed(left_s=left_now, budget_s=budget)
        if 0 < passed < len(TIME_LEFT_MARKS) and passed > self._time_notes.get(agent_id, 0):
            self._time_notes[agent_id] = passed
            percent = 100 - round(100 * left_now / budget)
            used = f"{percent}% of the time is used ({round(left_now)} s left)"
            if self.git is not None:
                reminders.append(
                    f"{used}: finish what you have started and push it to origin/main before you "
                    "take on new work."
                )
            else:
                reminders.append(
                    f"{used}: finish what you have started before you take on new work."
                )
        if passed == len(TIME_LEFT_MARKS) and self._time_notes.get(agent_id, 0) < passed:
            self._time_notes[agent_id] = passed
            if self.manifest["kind"] == "crafting":
                # The environment's state is graded, not the repository.
                reminders.append(
                    "Less than 10% of the time is left: finish the crafting task in TASK.md."
                )
            elif self.git is not None:
                checks = "your program runs"
                if self.manifest["kind"] == "proof":
                    checks = "every file you changed compiles"
                if self.manifest["kind"] == "research":
                    checks = f"{self.manifest['deliverable']} on origin/main holds your best answer"
                elif self.manifest["kind"] == "document":
                    checks = f"{self.manifest['deliverable']} on origin/main holds your findings"
                if self.manifest["test_cmd"]:
                    checks += f", {self.manifest['test_cmd']} passes"
                reminders.append(
                    f"Less than 10% of the time is left: stop exploring, make sure {checks} and your work "
                    "is pushed to origin/main; fix only what is broken (skill submission_check)."
                )
            else:
                reminders.append(
                    "Less than 10% of the time is left: stop exploring, make sure solution/tabkit runs, "
                    "run_public_tests.py passes; fix only what is broken."
                )
            if self.skills is not None:
                skills.extend(self.skills.require(agent_id, "wrap_up"))
        if self.git is not None and carrier == "act":
            failed = self._push_failed.pop(agent_id, None)
            if failed:
                # Checked against origin's main itself, so `-q` or `| tail -1` cannot hide it.
                unlanded, targets = failed
                if targets:
                    reminders.insert(
                        0,
                        f"Your push went to {', '.join(targets)}, not main, so {len(unlanded)} commit(s) "
                        f'of yours are not on origin/main (newest: "{unlanded[0][:80]}"). Only main is '
                        "merged and graded, and the environment already mirrors your clone to "
                        f"origin/wip/{agent_id}: git pull --rebase origin main && git push origin HEAD:main.",
                    )
                else:
                    reminders.insert(
                        0,
                        f"Your push did not reach origin/main: {len(unlanded)} commit(s) of yours are not "
                        f'on it (newest: "{unlanded[0][:80]}"). A teammate probably pushed first: git '
                        "pull --rebase origin main, then push again, and check git log origin/main -1 "
                        "(skill git_workspace).",
                    )
            reminders.extend(self._git_hints(payload.get("result")))
            noting = time.monotonic()
            self._clone_note(agent_id=agent_id, payload=payload, failed=bool(failed))
            self._time_step(agent_id=agent_id, step="clone_note", seconds=time.monotonic() - noting)
            missed = agent_id in self._intent_missed_now
            self._intent_missed_now.discard(agent_id)
            if missed and self._intent_missing[agent_id] in (1, 5, 15, 30):
                reminders.append(
                    "Give bash an intent (one line: what you are doing and on what); it is "
                    "recorded with the command (skill intent)."
                )
        if self.skills is not None and payload.get("messages") and len(self.seats) > 1:
            skills.extend(self.skills.require(agent_id, "incoming_message"))
        if self._answer_wake:
            reminders.extend(self._answer_notes.pop(agent_id, []))
        if reminders:
            payload["reminders"] = reminders
        if self.team_log is not None:
            digesting = time.monotonic()
            digest = self.team_log.digest(agent=agent_id)
            if carrier == "act":
                # Includes waiting for the team log's lock, which board and know commands hold.
                self._time_step(
                    agent_id=agent_id, step="digest", seconds=time.monotonic() - digesting
                )
            if digest is not None:
                team = list(digest.lines)
                if digest.more:
                    team.append(f"{digest.more} more: run `team inbox`")
                payload["team"] = team
                if self.skills is not None:
                    skills.extend(self.skills.require(agent_id, "team_update"))
        if self.skills is not None:
            skills.extend(self.skills.take_pending(agent_id))
        if skills:
            payload["skills"] = skills
            self._save_skill_history()
        # Legacy track: the team_tools board of the h*/o* arms.
        if self.team is not None:
            new, notes = self.team.pending(agent_id)
            if new:
                payload["board_updates"] = new
            if notes:
                payload["file_notices"] = notes
        # Runs of the reference are not counted against an allowance, and some tasks have no
        # reference to run: neither has a probe count to show.
        if self.inst.probe_cap == 0 or self.inst.version in (
            "cli_tool_v1",
            "external_program_v1",
            "external_program_v2",
            "browsecomp_v1",
            "plancraft_v1",
        ):
            payload.pop("probes_remaining", None)
        left = self._agent_seconds_remaining(agent_id)
        if left is not None:
            payload["seconds_remaining"] = max(0, round(left))
        if carrier == "act" and agent_id in self._command_seconds:
            payload["command_seconds"] = round(self._command_seconds[agent_id], 1)
        feed = self._teammate_probes(agent_id)
        if feed:
            payload["teammate_probes"] = feed
        # Legacy track: the shared directory.
        if self.has_dir:
            payload["shared_dir"] = {
                "version": self.fs.version,
                "changes": [c._asdict() for c in self.fs.changes_for(agent_id)],
            }
        return json.dumps(payload)

    def parse_wait_until(self, agent_id, until):
        """For answer kinds, finish() records origin/main's Exact Answer and parks the agent until main's answer
        changes to another one."""
        if until != {"finished": True} or not self._answer_wake:
            return super().parse_wait_until(agent_id=agent_id, until=until)
        from syncode.instance_kinds import kind_module

        module = kind_module(self.inst.version)
        text = self._main_deliverable_text()
        with self._wake_lock:
            self._finished_on[agent_id] = (
                module.answer_key_of(text),
                module.exact_answer_of(text),
            )
        return WaitCondition(
            any_new_public_message=False,
            workspace_predicate=lambda: not self.closed and agent_id not in self._finished_on,
            description=until,
            workspace_version=self.version,
            default_deadline_s=None,
        )

    def _main_deliverable_text(self):
        """The deliverable file's text on origin/main, or None when main has no such file."""
        shown = subprocess.run(
            ["git", "show", f"main:{self.manifest['deliverable']}"],
            cwd=self.git.origin,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if shown.returncode != 0:
            return None
        return shown.stdout

    def _refresh_wakes(self):
        """Answer kinds: re-read main's Exact Answer. When it changed, release every parked agent that finished on
        another answer and leave it a note saying what changed. Returns whether any agent was released. Call with
        the lock held."""
        from syncode.instance_kinds import kind_module

        module = kind_module(self.inst.version)
        text = self._main_deliverable_text()
        key = module.answer_key_of(text)
        if key == self._main_answer_key:
            return False
        old = self._main_answer
        self._main_answer_key = key
        self._main_answer = module.exact_answer_of(text)
        deliverable = self.manifest["deliverable"]
        last = subprocess.run(
            ["git", "log", "-1", "--format=%an%x00%s", "main", "--", deliverable],
            cwd=self.git.origin,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout.strip()
        author, _, subject = last.partition("\0")
        now = round(self._team_clock(), 1)
        self.wake_log.append(
            dict(event="changed", by=author, answer=old, new_answer=self._main_answer, time=now)
        )
        with self._wake_lock:
            woken = sorted(seat for seat, (k, _) in self._finished_on.items() if k != key)
            answers = {seat: self._finished_on.pop(seat)[1] for seat in woken}
        for seat in woken:
            at_finish = answers[seat]
            self._answer_notes.setdefault(seat, []).append(
                f"You were called back: origin/main's Exact Answer changed after you finished. It was {at_finish!r} "
                f"when you finished and is now {self._main_answer!r} ({author}: {subject}). Read the new "
                f"{deliverable} and its evidence, and tell the team (send) whether you agree and why. If it is "
                "wrong, say which constraint it fails, with docids, and push a correction. Call finish() again "
                "when you are done."
            )
            self.wake_log.append(
                dict(
                    event="woken",
                    agent=seat,
                    answer=at_finish,
                    new_answer=self._main_answer,
                    by=author,
                    time=now,
                )
            )
        return bool(woken)

    def keep_working(self, agent_id):
        """With keep_working: while time is left, an agent's finish() (or a solo agent's text turn) is answered with
        the time remaining and the agent goes on with its history."""
        _ = agent_id
        left = self._seconds_remaining()
        if not self._knobs.keep_working or self.closed or left is None or left <= 0:
            return None
        return (
            self._prompts()
            .get_template("keep_working.jinja")
            .render(seconds_left=round(left), simulated=self._knobs.virtual_clock)
            .strip()
        )

    def _handoff_announced(self):
        """Whether the prompt and finish() say that a new agent takes the seat. A solo seat's new agents are not
        announced, so a solo agent sees the same prompt as without them."""
        return self._knobs.handoffs_per_seat > 0 and len(self.seats) > 1

    async def hand_off_seat(self, agent_id, note):
        """finish(): give the seat to a new agent, which starts from the task card alone (no note), while time and the
        seat's allowance (handoffs_per_seat) are left; otherwise say why not, and the agent parks.

        The old clone and /tmp move to node-local disk and are stored as retired/<seat>_<n>.tar.gz, and the
        seat gets a fresh clone of origin's main and an empty /tmp. Unpushed work stays in the retired clone only.
        With handoff_keeps_workspace the clone, /tmp and image changes stay as they are and only the history
        is new.
        Cursors for team records and messages are kept, so the new agent gets only what is new, as
        the old one would have."""
        left = self._seconds_remaining()
        if self.closed or (left is not None and left <= 0):
            return "The episode is over."
        if self._refreshes.get(agent_id, 0) >= self._knobs.handoffs_per_seat:
            return f"This seat has had its {self._knobs.handoffs_per_seat} new agents."
        if left is not None and left < self._knobs.handoff_min_seconds_left:
            return f"Only {round(left)} seconds are left, too few for a new agent to start."
        async with self._act_locks[agent_id], self._agent_locks[agent_id]:
            # The round can end while this call waits for the locks (the end-of-round bookkeeping
            # holds them), and then the episode's local directory and archiver are gone.
            left = self._seconds_remaining()
            if self.closed or self._local_dir is None or (left is not None and left <= 0):
                return "The episode is over."
            n = self._refreshes.get(agent_id, 0) + 1
            # Node-local, next to the clones, so retiring is a rename; the archive is written in the background.
            retired = self._local_dir / "retired" / f"{agent_id}_{n}"
            archive = self.run_dir / "retired" / f"{agent_id}_{n}.tar.gz"
            tmp = Path(self.episode.sock_path).parent / "tmp" / agent_id
            overlay = Path(self.episode.sock_path).parent / "overlay" / agent_id

            keep = self._knobs.handoff_keeps_workspace

            def swap() -> CloneStatus:
                dropped = self.git.clone_status(
                    seat=agent_id, path_filter=self._deliverable_filter()
                )
                if keep:
                    return dropped
                with self._git_lock:
                    self.git.reclone(seat=agent_id, retired=retired / "clone")
                    if tmp.is_dir():
                        shutil.move(src=str(tmp), dst=str(retired / "tmp"))
                    # The image changes the old agent made (caches, installed files) are not kept.
                    if overlay.is_dir():
                        subprocess.run(
                            ["chmod", "-R", "u+rwX", str(overlay)], capture_output=True, check=False
                        )
                        shutil.rmtree(overlay, ignore_errors=True)
                    if self._peer_status():
                        self.git.mirror_wip(seat=agent_id)
                if self._peer_status():
                    self._refresh_wip()
                return dropped

            status = await blocking(swap)
            if not keep:
                self._archiver.submit(directory=retired, archive=archive, remove=True)
            self._refreshes[agent_id] = n
            self._seat_started[agent_id] = self._wall_elapsed()
            for state in (
                self._push_failed,
                self._command_seconds,
                self._unshared_since,
                self._clone_marks,
                self._clone_status,
                self._recent,
            ):
                state.pop(agent_id, None)
            self._intent_missing[agent_id] = 0
            self._intent_missed_now.discard(agent_id)
            self._resume_notice.discard(agent_id)
            # The new agent gets the time note due by then (40% or 10% left) on its first command.
            self._time_notes.pop(agent_id, None)
            if self.skills is not None:
                self.skills.forget(agent_id)
            record = dict(
                agent=agent_id,
                refresh=n,
                vt=round(self._team_clock(), 1),
                seconds_left=None if left is None else round(left),
                main=self.git.main_head()[:10],
                kept_workspace=keep,
                uncommitted_files=status.uncommitted_files,
                unpushed_commits=status.unpushed_commits,
                note=note,
            )
            if keep:
                record.update(retired=None, dropped_uncommitted_files=0, dropped_unpushed_commits=0)
            else:
                record.update(
                    retired=str(archive),
                    dropped_uncommitted_files=status.uncommitted_files,
                    dropped_unpushed_commits=status.unpushed_commits,
                )
            with (self.run_dir / "refreshes.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
        logger.info("handoff: %s given to a new agent (%s)", agent_id, record)
        return None

    def _note_intent(self, agent_id, intent):
        """Remember an agent's latest intent (empty ones count as missing)."""
        text = " ".join(str(intent or "").split())[:INTENT_LIMIT]
        if not text:
            self._intent_missing[agent_id] += 1
            self._intent_missed_now.add(agent_id)
            return
        self._intent_missed_now.discard(agent_id)

    def _push_targets(self, agent_id, command):
        """Branches other than main that the command's pushes name, or the clone's branch when one names none."""
        targets = []
        for match in PUSH_COMMAND.finditer(command):
            tail = re.split(r"[;&|\n]", command[match.end() :], maxsplit=1)[0]
            words = [w for w in tail.split() if not w.startswith("-")]
            if len(words) >= 2:
                target = words[1].split(":")[-1].removeprefix("refs/heads/")
            else:
                branch = subprocess.run(
                    ["git", "symbolic-ref", "--short", "-q", "HEAD"],
                    cwd=self.workspaces[agent_id],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                target = branch.stdout.strip()
            if target and target not in ("main", "HEAD") and target not in targets:
                targets.append(target)
        return targets

    def _wip_files(self, agent: str) -> list[str]:
        """Files the agent's wip mirror changes against main."""
        if agent in self._wip:
            return list(self._wip[agent].files)
        return []

    @staticmethod
    def _git_hints(result):
        """Short pointers to the skill that handles what the command's output shows."""
        output = result.get("output", "") if isinstance(result, dict) else ""
        hints = []
        if "tabkit (reference): refused" in output:
            hints.append(
                "A run of the reference was refused (too many input lines) and not charged. Use at most 5 lines "
                "per input and one question per run (skill reference_probing)."
            )
        if "CONFLICT" in output:
            hints.append(
                "Rebase conflict: keep both sides' changes, remove the markers, git add the file, "
                "git rebase --continue (skill git_workspace)."
            )
        return hints

    # Legacy track: the shared directory's file tools.
    async def _file_op(self, agent, op, path, text=""):
        async with self._lock:
            if not self.has_dir:
                return "Shared directory disabled."
            if self.closed or self.get_early_round_end_trigger():
                return "Round closed."
            before = self.fs.version
            if op == "list":
                result = self.fs.listing(path)
            elif op == "read":
                result = self.fs.read(agent, path)
            elif op == "create":
                result = self.fs.create(agent, path, text)
            else:
                result = self.fs.append(agent, path, text)
            if before != self.fs.version:
                self.version += 1
                self.runtime.notify_workspace_changed()
            await self.runtime.event_logger.log(
                event=ProgramFileOp(
                    round_number=self.runtime.current_round,
                    agent_id=agent,
                    op=op,
                    path=path,
                    text=text if op in ("create", "append") else "",
                    ok=result.ok,
                    version=self.fs.version,
                )
            )
            detail = result.text
            if not result.ok and op == "read":
                detail += " This tool reads the coordination directory only. Read code files and TASK.md using act(command='cat <filename>')."
            return await self._delivery(agent, op, detail)

    def get_hidden_base_tool_names(self):
        """The team harness messages through send alone, so the base channel tools are hidden."""
        if self._knobs.team_harness:
            return HIDDEN_WITHOUT_COMMS
        return super().get_hidden_base_tool_names()

    def get_mcp_tools(self):
        tools = super().get_mcp_tools()
        if self._knobs.virtual_clock:
            tools = [self._timed_act(t) if t.name == "act" else t for t in tools]
        if self._knobs.team_harness:
            act = next(t for t in tools if t.name == "act")

            async def run_bash(ctx: ToolContext, command: str) -> str:
                if not command.strip():
                    return EMPTY_COMMAND_NOTE
                triggers = [t for t, rx in self.skill_triggers if rx.search(command)]
                held = self._skill_gate(resolve_agent_id(ctx), triggers)
                if held is not None:
                    return held
                return await act.executor(ctx, command)

            async def bash(ctx: ToolContext, command: str = "") -> str:
                return await run_bash(ctx=ctx, command=command)

            async def bash_with_intent(
                ctx: ToolContext,
                command: str = "",
                intent: Annotated[str, Field(description=INTENT_HELP)] = "",
            ) -> str:
                self._note_intent(agent_id=resolve_agent_id(ctx), intent=intent)
                return await run_bash(ctx=ctx, command=command)

            async def load_skill(ctx: ToolContext, name: str) -> str:
                agent = resolve_agent_id(ctx)
                try:
                    shown = self.skills.load(agent, name, reason="explicit", reload=True)
                except ValueError as exc:
                    return json.dumps(dict(error=str(exc), catalog=self.skills.index()))
                self._save_skill_history()
                return json.dumps(dict(skills=shown))

            extra = "."
            if len(self.seats) > 1:
                team = "teammates' new team records and pushes"
                if self._knobs.team_push != "all":
                    team = "the team records and pushes that concern you (`team inbox` shows all)"
                extra = f", plus {team}."
                if self._knobs.comms_enabled:
                    extra = f", plus new messages and {team}."
            finish_text = (
                "Stop participating. origin/main is graded once every agent has stopped or time runs out. "
                "Must be the only call."
            )
            if self._handoff_announced():
                finish_text = (
                    "Stop, and a new agent takes your seat: it starts with an empty history, a fresh clone of "
                    "origin/main and an empty /tmp, and gets the task and the team's news as you would. Work you have "
                    "not pushed stays behind: push what is worth keeping first. "
                    f"After {self._knobs.handoffs_per_seat} new agents the seat stays empty. origin/main is graded "
                    "once every agent has stopped or time runs out. Must be the only call."
                )
            tools = [
                ScenarioMcpTool("finish", finish_text, t.executor) if t.name == "finish" else t
                for t in tools
            ]
            if self._peer_status():
                extra += " Give each call an intent: one line on what it is for, recorded with the command."
            executor = bash
            if self._peer_status():
                executor = bash_with_intent
            tools.append(
                ScenarioMcpTool(
                    "bash",
                    "Run one Bash command in your own clone of the "
                    + ("team" if len(self.seats) > 1 else "task")
                    + " repository. Returns the exit code and output"
                    + extra,
                    executor,
                )
            )
            tools.append(
                ScenarioMcpTool(
                    "load_skill",
                    "Show one skill from the catalog by name (and any skill it depends on). Costs no command.",
                    load_skill,
                )
            )
        # Legacy track: the shared directory's file tools.
        if not self.has_dir:
            return tools

        async def list_dir(ctx: ToolContext, path: str) -> str:
            return await self._file_op(resolve_agent_id(ctx), "list", path)

        async def read_file(ctx: ToolContext, path: str) -> str:
            return await self._file_op(resolve_agent_id(ctx), "read", path)

        async def create_file(ctx: ToolContext, path: str, text: str) -> str:
            return await self._file_op(resolve_agent_id(ctx), "create", path, text)

        async def append_file(ctx: ToolContext, path: str, text: str) -> str:
            return await self._file_op(resolve_agent_id(ctx), "append", path, text)

        return tools + [
            ScenarioMcpTool(
                "list_dir",
                "List shared coordination notes under path. Code files are separate: use act('ls').",
                list_dir,
            ),
            ScenarioMcpTool(
                "read_file",
                "Read a coordination note. For code, TASK.md, examples or tests use act('cat <filename>').",
                read_file,
            ),
            ScenarioMcpTool(
                "create_file",
                "Atomically create a coordination note; fails if it exists. To create code use act().",
                create_file,
            ),
            ScenarioMcpTool(
                "append_file",
                "Append to a coordination note; creates if absent. To edit code use act().",
                append_file,
            ),
        ]

    def _timed_act(self, tool):
        """act that returns once its command's simulated duration (run time plus probes) has passed."""
        inner = tool.executor

        async def act(ctx: ToolContext, command: str = "") -> str:
            async with self._act_locks[resolve_agent_id(ctx)]:
                return await timed(ctx=ctx, command=command)

        async def timed(ctx: ToolContext, command: str) -> str:
            agent = resolve_agent_id(ctx)
            if not command.strip():
                return EMPTY_COMMAND_NOTE
            self._command_seconds.pop(agent, None)
            version = self.version
            text = await inner(ctx, command)
            if (
                self.version != version and self.git is None
            ):  # git mode snapshots main as it advances
                self._snapshot()
            seconds = self._command_seconds.get(agent)
            clock = self._clock()
            if clock is not None and self._knobs.concurrent_commands:
                # A no-op when no command ran (a refused or repeated command).
                await clock.end_command(agent_id=agent, duration_s=seconds or 0.0)
            if seconds and clock is not None:
                if not self._knobs.concurrent_commands:
                    await clock.occupy(agent_id=agent, duration_s=seconds)
                left = self._seconds_remaining()
                try:
                    payload = json.loads(text)
                except ValueError:  # a refusal, not a delivery
                    return text
                if left is not None:
                    payload["seconds_remaining"] = max(0, round(left))  # as of the command's end
                return json.dumps(payload)
            return text

        return ScenarioMcpTool(tool.name, tool.description, act)

    # Legacy track: snapshots of runs without the team harness (git mode snapshots main).
    def _snapshot(self):
        """Copy solution/ after a command changed the workspace, named by simulated time, for offline T60 grading."""
        clock, src = self._clock(), self.workspaces[self.seats[0]] / "solution"
        if clock is None or self.run_dir is None or not src.is_dir():
            return
        self._snapshots += 1
        name = f"{self._snapshots:04d}_{self._team_elapsed():.1f}"
        dest = self._local_dir / "snapshots" / name
        shutil.copytree(src, dest / "solution", ignore=shutil.ignore_patterns("__pycache__"))
        self._archiver.submit(
            directory=dest, archive=self.run_dir / "snapshots" / f"{name}.tar.gz", remove=False
        )

    def _summary(self, trigger):
        result = super()._summary(trigger)
        result.update(
            team_protocol=self._knobs.team_protocol,
            skill=self._knobs.skill,
            directory_reads=self.fs.reads,
            directory_writes=self.fs.writes,
            probe_feed=self._knobs.probe_feed,
            oracle_split=self._knobs.oracle_split,
            virtual_clock=self._knobs.virtual_clock,
            virtual_elapsed_seconds=self.virtual_elapsed,
            virtual_round_seconds=self._knobs.virtual_round_seconds,
            probe_seconds=self.inst.probe_seconds,
            probe_wait_seconds=round(self.probe_wait_seconds, 1),
            team_tools=self._knobs.team_tools,
            oracle_harness=self._knobs.oracle_harness,
            team_harness=self._knobs.team_harness,
            team_channels=list(self._knobs.team_channels),
            oracle=self._knobs.oracle,
            team_records=self.team_log.summary() if self.team_log else None,
            board_entries=len(self.team.board) if self.team else 0,
            oracle_facts=len(self._oracle_posted),
            repeats_blocked=self._repeats_blocked,
            main_commits=self._main_commits,
            worker_scores=self._worker_scores,
            handoffs_per_seat=self._knobs.handoffs_per_seat,
            refreshes=dict(self._refreshes),
            skill_mode=self._knobs.skill_mode if self.skills else None,
            skills=self.skills.summary() if self.skills else None,
            wake_log=self.wake_log,
        )
        return result

    async def _resolve(self, round_number, trigger):
        clock = self._clock()
        if clock is not None and self.virtual_elapsed is None:
            self.virtual_elapsed = round(self._team_elapsed(), 1)
        # One pool for the grades that wait for the episode's end: the clones' and the queued snapshots'.
        final_grades = concurrent.futures.ThreadPoolExecutor(
            max_workers=self._knobs.final_grade_workers, thread_name_prefix="final-grade"
        )
        if self.git is not None and self.run_dir is not None:
            await blocking(self._finish_git, trigger, final_grades)
        elif self._tracker is not None:
            self._tracker.drain_into(final_grades)
        if self.run_dir is not None:
            (self.run_dir / "shared_dir.json").write_text(json.dumps(self.fs.files, indent=2))
            if self.team is not None:
                (self.run_dir / "team.json").write_text(
                    json.dumps(
                        dict(board=self.team.board, claims=self.team.claims, log=self.team.log),
                        indent=1,
                    )
                )
        if self.team_server is not None:
            self.team_server.close()
            self.team_server = None
        await super()._resolve(round_number, trigger)
        await blocking(final_grades.shutdown, wait=True)
        if self._tracker is not None and self.run_dir is not None:
            result_path = self.run_dir / "syncode" / "result.json"
            result = json.loads(result_path.read_text()) if result_path.exists() else {}
            grade = result.get("grade") or {}
            await blocking(
                self._tracker.finish,
                dict(
                    final_score=grade.get("score"),
                    final_passed=grade.get("passed"),
                    final_total=grade.get("total"),
                    worker_scores=self._worker_scores,
                    virtual_elapsed=self.virtual_elapsed,
                    trigger=trigger,
                    main_commits=self._main_commits,
                    team_records=self.team_log.summary() if self.team_log else None,
                ),
            )
            self._tracker = None
        # Snapshot grades are done (the tracker waits for them), so the node-local copies can go.
        if self._archiver is not None:
            self._archiver.close()
            self._archiver = None
        if self._local_dir is not None:
            shutil.rmtree(self._local_dir, ignore_errors=True)
            self._local_dir = None

    def on_model_usage(self, agent_id, input_tokens, output_tokens):
        super().on_model_usage(
            agent_id=agent_id, input_tokens=input_tokens, output_tokens=output_tokens
        )
        if self._tracker is not None and self._clock() is not None:
            self._tracker.usage(
                vt=self._elapsed(), wall=self._wall_elapsed(), agent_id=agent_id, totals=self.usage
            )


class ProgramRebuildScenario(EnvBridgeScenario):
    """env_bridge under its name before its rename, so runs recorded as program_rebuild
    still load in glossogen evaluate, the run viewer and --resume."""

    @classmethod
    def name(cls):
        return "program_rebuild"
