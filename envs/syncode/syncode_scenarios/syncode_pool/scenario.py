"""The v3 runner on a syncode instance: one shared workspace, or one private
workspace per agent, with local shell actions."""

import asyncio
import hashlib
import json
import logging
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from glossogen.engine import team_structure
from glossogen.engine.round_world import RoundWorld
from glossogen.engine.team_declaration import NoDebrief, RoleSpec, TaskChannel, TeamSpec
from glossogen.models.agent_config import AgentConfig, AgentRole
from glossogen.models.channel import Channel, ChannelTemplateEntry
from glossogen.models.event_base import EventBase
from glossogen.models.message import SimulationMessage
from glossogen.runtime.scenario_mcp_tool import ScenarioMcpTool, ToolContext, resolve_agent_id
from glossogen.runtime.wait_registry import WaitCondition
from glossogen.scenario_protocol import PrimaryChannel, RoundResult, SimulationScenario
from glossogen.team_workspace.sandbox_command import run_argv

from .events import SyncodeAction, SyncodeDelivery, SyncodeResolved, SyncodeTaskStarted
from .knobs import SyncodePoolKnobs

logger = logging.getLogger(__name__)

CHANNEL = "workspace"
TOOLS_COMMS = ("send", "act", "observe", "wait", "wait_for_message", "finish", "read_channel")
TOOLS_SILENT = ("act", "observe", "wait", "finish")
HIDDEN_WITHOUT_COMMS = frozenset(
    {"send_message", "read_channel", "list_channels", "get_channel_members"}
)


async def blocking[T, **P](function: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """Do not release a workspace lock while a cancelled shell call still writes."""
    task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        await task
        raise


def run_shell(
    command: str, cwd: Path, env: dict[str, str], timeout: int, limit: int, sandbox: bool = False
) -> dict[str, Any]:
    """One Bash command in its own session, killed as a group on timeout."""
    argv = ["bash", "--noprofile", "--norc", "-c", command]
    if sandbox:
        from syncode.sandbox import shell_argv

        argv = shell_argv(command, cwd, env["SYNCODE_PROBE_SOCK"], env["SYNCODE_AGENT"])
    return run_argv(argv=argv, cwd=cwd, env=env, timeout=timeout, limit=limit)


def fingerprint(root: Path) -> str:
    """Content hash of the workspace, so pure reads do not bump the version."""
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if "__pycache__" in path.parts or not path.is_file():
            continue
        digest.update(str(path.relative_to(root)).encode())
        try:
            digest.update(path.read_bytes())
        except OSError:
            pass
    return digest.hexdigest()


class SyncodePoolScenario(SimulationScenario):
    @classmethod
    def knobs_model(cls) -> type[SyncodePoolKnobs]:
        return SyncodePoolKnobs

    @classmethod
    def get_agent_roles(cls, knobs: dict[str, Any] | None) -> list[AgentRole]:
        return [
            AgentRole(f"agent_{i + 1}", f"Agent {i + 1}")
            for i in range((knobs or {}).get("pool_agent_count", 3))
        ]

    def __init__(self, knobs: SyncodePoolKnobs) -> None:
        self._knobs = knobs
        root = str(Path(knobs.syncode_root).resolve())
        if root not in sys.path:
            sys.path.insert(0, root)
        from syncode.task import load_instance, placement, render_briefing

        self.instance_dir = Path(knobs.instance_dir).resolve()
        self.inst = load_instance(self.instance_dir / "instance.json")
        self.task_text = (self.instance_dir / "workspace" / "TASK.md").read_text()
        self.seats = [r.agent_id for r in self.get_agent_roles(knobs.model_dump())]
        # Placement (ownership, held contracts, probe access, update recipients) comes from syncode, so every
        # harness gets the same split for a team size. Seat ids agent_1..agent_k are syncode's canonical names.
        self.placement = placement(self.inst, len(self.seats))
        self.assignment = self.placement["assignment"]
        self._render_briefing = render_briefing
        tools = TOOLS_COMMS if knobs.comms_enabled else TOOLS_SILENT
        if knobs.workspace_mode == "private" and not knobs.comms_enabled:
            # A silent member has nothing to wait for: only its own commands change its workspace.
            tools = tuple(t for t in tools if t != "wait")
        self._tool_names = tools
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
                        tool_names=tools,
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
        # Events an agent's command produced under the team lock, written once act() has left it.
        self._held_events: dict[str, list[EventBase]] = {}
        # Seconds per step of each agent's command in flight, for its "command timing" log line.
        self._step_seconds: dict[str, dict[str, float]] = {s: {} for s in self.seats}
        self.closed = True
        self.version = 0  # content changes across every workspace
        self._fingerprints: dict[Path, str] = {}
        self.path_versions: dict[Path, int] = {}
        self.actions = dict.fromkeys(self.seats, 0)
        total = knobs.team_action_limit
        self.allowances = {
            s: total // len(self.seats) + (i < total % len(self.seats))
            for i, s in enumerate(self.seats)
        }
        self.tokens_used = 0
        self.usage = {
            s: {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0} for s in self.seats
        }
        self.outcomes: dict[int, SyncodeResolved] = {}
        self.run_dir: Path | None = None
        self.episode: Any = None
        self.workspaces: dict[
            str, Path
        ] = {}  # seat -> its workspace (one shared path in shared mode)
        self._env: dict[str, str] = {}

    # ------------------------------------------------------------------ declaration
    def scenario_description(self) -> str:
        return (
            "syncode pool: agents jointly implement the stub components of a small Python"
            " pipeline in one shared workspace using workspace_action_v3."
        )

    def get_knobs(self) -> SyncodePoolKnobs:
        return self._knobs

    def get_world(self) -> RoundWorld:
        return self.world

    def get_channels(self) -> list[Channel]:
        return team_structure.channels(self._teams)

    def get_primary_channels(self) -> list[PrimaryChannel]:
        return [PrimaryChannel(CHANNEL, None)]

    def get_hidden_base_tool_names(self) -> frozenset[str]:
        return frozenset() if self._knobs.comms_enabled else HIDDEN_WITHOUT_COMMS

    def system_prompt(self, agent_id: str) -> str:
        k = self._knobs
        peers = [s for s in self.seats if s != agent_id]
        comms = k.comms_enabled
        team_actions = k.shared_action_pool
        lines = [f"Your agent ID: {agent_id}."]
        if peers:
            lines.append(f"Teammate IDs: {', '.join(peers)}.")
            lines.append(
                f"\nYou are one of {len(self.seats)} coding agents in a cooperative team. All"
                " agents edit ONE shared workspace: a directory holding a small Python program."
                " Edits are visible to everyone immediately. Each agent owns a fixed set of"
                " components (listed in your briefing) and should edit only its own components'"
                " files; you may read every file and run every test. The team succeeds only if"
                " the whole program passes the hidden tests."
            )
        else:
            lines.append(
                "\nYou are a coding agent working alone in a workspace: a directory holding a small"
                " Python program. You implement every missing component."
            )
        private = k.workspace_mode == "private" and bool(peers)
        if private:
            lines[-1] = (
                "You are coding agents, each working in its OWN private copy of the workspace (a"
                " directory holding a small Python program). Nobody can see another agent's files."
                " The team submission takes each component's file from the workspace of the member"
                " responsible for it (see the briefing)."
            )
        elif self.inst.track == "shared_investigation" and peers:
            lines[-1] = (
                "You are coding agents working in ONE shared workspace. Initial responsibilities "
                "are listed in the briefing. Every member may read, investigate, test and edit "
                "every component. The whole program is the team submission."
            )
        if team_actions and peers:
            budget = f"from the team's shared allowance of {k.team_action_limit} actions"
        elif peers:
            budget = f"from your own allowance of {self.allowances[agent_id]} actions"
        else:
            budget = f"from your allowance of {k.team_action_limit} actions"
        lines.append(
            "\nOPERATIONS\n"
            f"- act(command): run one Bash command in the workspace directory (a fresh shell each"
            f" time, starting in the workspace root). Costs one action {budget}. `python` is"
            f" Python 3.9. Output is truncated to {k.output_limit} characters; commands are killed"
            f" after {k.command_timeout} s. Write files with heredocs, e.g."
            " cat > pipeline/NAME.py <<'EOF' ... EOF. Several shell steps may be joined with"
            " && in one command."
        )
        if comms:
            lines.append(
                "- observe(): the workspace version, remaining actions and probes, and new"
                " messages. Free."
            )
            lines.append(
                "- send(text, to=None, reply_to=None): message teammates (to=[IDs]; omit to"
                " broadcast). Costs no action."
            )
            if private:
                lines.append("- wait(): pause, without model calls, until a message arrives. Free.")
            else:
                lines.append(
                    '- wait(until={"workspace_version_gt": N}): pause, without model calls, until'
                    " the workspace changes after version N or a message arrives. Free."
                )
            lines.append("- wait_for_message(): pause until a teammate's message arrives. Free.")
        else:
            lines.append(
                "- observe(): the workspace version and remaining actions and probes. Free."
            )
            if peers and not private:
                lines.append(
                    '- wait(until={"workspace_version_gt": N}): pause, without model calls, until'
                    " the workspace changes after version N. Free."
                )
        lines.append(
            "- finish(): stop participating. Grading happens once every agent has finished or a"
            " limit is reached; it is not a test result."
        )
        if comms:
            lines.append("wait, wait_for_message and finish must each be the only call in a turn.")
        elif "wait" in self._tool_names:
            lines.append("wait and finish must each be the only call in a turn.")
        else:
            lines.append("finish must be the only call in a turn.")
        if private:
            lines.append(
                "\nYour commands run in your own workspace. Probes of the whole team queue on the"
                " legacy channel. The workspace version counts content changes of your workspace."
            )
        elif peers and k.serialize_commands:
            lines.append(
                "\nCommands run atomically, one at a time in arrival order. Do not undo or"
                " overwrite another agent's work. The workspace version counts content changes."
            )
        elif peers:
            lines.append(
                "\nCommands of different agents run at the same time; probes queue on the legacy"
                " channel. Do not undo or overwrite another agent's work. The workspace version"
                " counts content changes."
            )
        limit_tokens = (
            f", {k.team_token_limit} model tokens (prompt plus completion"
            + (", all agents)" if peers else ")")
            if k.team_token_limit
            else ""
        )
        who = "Team" if peers else "Your"
        lines.append(
            f"\n{who} limits: {k.team_action_limit} actions{limit_tokens} and"
            f" {int(k.max_round_duration_seconds)} s of wall time. When a limit is reached the"
            " workspace is graded as it stands."
        )
        if comms:
            lines.append(
                (
                    "Messages are optional; use them when useful."
                    if self.inst.track == "shared_investigation"
                    else "Coordinate with your teammates by message as needed."
                )
                + (
                    f" The team shares {k.round_time_budget_seconds} message characters."
                    if k.round_time_budget_seconds >= 0
                    else ""
                )
            )
        return "\n".join(lines)

    def get_agents(self, default_model: str, default_provider: str) -> list[AgentConfig]:
        def system(role: RoleSpec, channels: list[ChannelTemplateEntry]) -> str:
            _ = channels
            return self.system_prompt(role.agent_id)

        agents = team_structure.build_agent_configs(
            teams=self._teams,
            render_system_prompt=system,
            default_model=default_model,
            default_provider=default_provider,
            max_tokens=self._knobs.agent_max_tokens,
            compaction=self._knobs.compaction,
            send_back_thinking=self._knobs.send_back_thinking,
        )
        for agent in agents:
            agent.interaction_protocol = "workspace_action_v3"
        return agents

    def get_injection(self, round_number: int, agent_id: str) -> str:
        _ = round_number
        parts = [
            "HARNESS NOTE: the workspace is your current directory for act() (TASK.md, SPEC.md,"
            " pipeline/, run_tests.py, probe.py, inbox.py, check.py). TASK.md and your private briefing follow.",
            "",
            self.task_text.strip(),
            "",
            self._render_briefing(
                self.inst,
                self.placement,
                agent_id,
                self._knobs.assignment_mode,
                self._knobs.check_cap,
                self._knobs.salience,
                self._knobs.workspace_mode,
            ).strip(),
        ]
        if len(self.seats) > 1:
            parts.append("The probe allowance is shared by the team.")
        return "\n".join(parts)

    # ------------------------------------------------------------------ lifecycle
    def set_run_dir(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)

    async def on_round_advanced(self, round_number: int) -> None:
        if self.run_dir is None:
            raise RuntimeError("Runtime must provide a run directory")
        from syncode.episode import Episode

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.world.begin_round()
        self.episode = Episode(
            self.instance_dir,
            self.run_dir / "syncode",
            team_size=len(self.seats),
            assignment=self._knobs.assignment_mode,
            agent_names=self.seats,
            check_cap=self._knobs.check_cap,
            salience=self._knobs.salience,
            update_trigger=self._knobs.update_trigger,
            conflict=self._knobs.conflict,
        )
        if self._knobs.workspace_mode == "private":
            self.workspaces = {s: self.episode.workspace(s) for s in self.seats}
        else:
            shared: Path = self.episode.workspace("shared")
            self.workspaces = {s: shared for s in self.seats}
        shim = self.run_dir / "syncode" / "bin"
        shim.mkdir(parents=True, exist_ok=True)
        for name in ("python", "python3"):
            link = shim / name
            if not link.exists():
                link.symlink_to(self._knobs.python_binary)
        self._env = {
            "PATH": f"{shim}:/usr/local/bin:/usr/bin:/bin",
            "HOME": os.environ.get("HOME", str(self.run_dir)),
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "TERM": "dumb",
            "PYTHONDONTWRITEBYTECODE": "1",
            "SYNCODE_PROBE_SOCK": self.episode.sock_path,
        }
        for path in set(self.workspaces.values()):
            self._fingerprints[path] = fingerprint(path)
            self.path_versions[path] = 0
        self.closed = False
        await self.runtime.event_logger.log(
            event=SyncodeTaskStarted(
                round_number=round_number,
                instance_id=self.inst.instance_id,
                workspace=str(self.run_dir / "syncode" / "workspaces"),
                assignment=self.assignment,
                comms_enabled=self._knobs.comms_enabled,
            )
        )

    @property
    def budget_exceeded(self) -> bool:
        cap = self._knobs.round_time_budget_seconds
        return cap >= 0 and self.world.characters_used(CHANNEL) > cap

    @property
    def tokens_exhausted(self) -> bool:
        limit = self._knobs.team_token_limit
        return limit is not None and self.tokens_used > limit

    def actions_remaining(self, agent_id: str) -> int | None:
        """Commands the agent may still run; None when the run has no command limit."""
        if self._knobs.team_action_limit is None:
            return None
        if self._knobs.shared_action_pool:
            return self._knobs.team_action_limit - sum(self.actions.values())
        return self.allowances[agent_id] - self.actions[agent_id]

    def get_early_round_end_trigger(self) -> str | None:
        if self.closed:
            return None
        if self.budget_exceeded:
            return "budget_exhausted"
        if self.tokens_exhausted:
            return "team_tokens_exhausted"
        remaining = [self.actions_remaining(s) for s in self.seats]
        if all(left is not None and left <= 0 for left in remaining):
            return "actions_exhausted"
        return None

    def on_model_usage(self, agent_id: str, input_tokens: int, output_tokens: int) -> None:
        usage = self.usage.setdefault(
            agent_id, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        )
        usage["calls"] += 1
        usage["prompt_tokens"] += input_tokens
        usage["completion_tokens"] += output_tokens
        if not self.closed:
            self.tokens_used += input_tokens + output_tokens

    def ends_round_when_all_agents_idle(self) -> bool:
        return False

    def ends_round_when_all_agents_waiting(self) -> bool:
        return True

    def validate_outgoing_message(self, agent_id: str, channel_id: str) -> str | None:
        if agent_id not in self.seats or channel_id != CHANNEL:
            return "Only the coding workspace channel is available."
        if not self._knobs.comms_enabled:
            return "Messaging is disabled in this condition."
        if self.closed or self.get_early_round_end_trigger():
            return "Round closed."
        return None

    # ------------------------------------------------------------------ deliveries
    def _probes_remaining(self) -> int | None:
        if self.episode is None:
            return None
        return self.inst.probe_cap - self.episode.probe.used

    async def _delivery(
        self, agent_id: str, carrier: str, result: str | dict[str, Any] = ""
    ) -> str:
        payload: dict[str, Any] = {
            "result": result,
            "workspace_version": self._workspace_version(agent_id),
            "probes_remaining": self._probes_remaining(),
        }
        left = self.actions_remaining(agent_id)
        if left is not None:
            payload["actions_remaining"] = left
        if self._knobs.comms_enabled:
            messages = [
                m
                for m in self.runtime.drain_unread_channel_messages(agent_id, CHANNEL)
                if m.sender_agent_id != agent_id
            ]
            await self.record_send_delivery(agent_id, CHANNEL, messages, carrier)
            payload["messages"] = [
                {
                    "id": m.message_id,
                    "from": m.sender_agent_id,
                    "to": m.recipient_agent_ids,
                    "reply_to": m.reply_to,
                    "text": m.text,
                }
                for m in messages
            ]
        return json.dumps(payload)

    def _workspace_version(self, agent_id: str) -> int:
        """Content changes of the agent's workspace (the team counter before the round starts)."""
        path = self.workspaces.get(agent_id)
        if path is None:
            return self.version
        return self.path_versions[path]

    async def record_send_delivery(
        self, agent_id: str, channel_id: str, messages: list[SimulationMessage], carrier: str
    ) -> None:
        _ = channel_id
        ids = [m.message_id for m in messages if m.sender_agent_id != agent_id]
        if ids:
            await self._log_or_defer(
                agent_id=agent_id,
                event=SyncodeDelivery(
                    round_number=self.runtime.current_round,
                    agent_id=agent_id,
                    delivery_carrier=carrier,
                    message_ids=ids,
                ),
            )

    async def _log_or_defer(self, agent_id: str, event: EventBase) -> None:
        """Log `event` now, or, while act() records `agent_id`'s command under the team lock, hold it until
        act() has left that lock. act() writes held events while it still holds the agent's own lock, and a
        checkpoint takes every agent lock before it logs its own event, so no held event lands after one.
        """
        held = self._held_events.get(agent_id)
        if held is not None:
            held.append(event)
            return
        await self.runtime.event_logger.log(event=event)

    async def deliver_send_context(self, agent_id: str, channel_id: str) -> str | None:
        _ = channel_id
        async with self._lock:
            return await self._delivery(agent_id, "send", "Message queued.")

    async def deliver_wake_context(self, agent_id: str, wake_reasons: list[str]) -> str | None:
        async with self._lock:
            return await self._delivery(agent_id, "wake", ", ".join(wake_reasons))

    def parse_wait_until(self, agent_id: str, until: dict[str, Any]) -> WaitCondition:
        _ = agent_id
        if until == {"finished": True}:
            return WaitCondition(
                any_new_public_message=False,
                workspace_predicate=None,
                description=until,
                workspace_version=self.version,
                default_deadline_s=None,
            )
        unknown = set(until) - {"any_new_public_message", "workspace_version_gt"}
        if unknown:
            raise ValueError(f"Unknown wait conditions: {sorted(unknown)}")
        message = until.get("any_new_public_message", self._knobs.comms_enabled)
        version = until.get("workspace_version_gt")
        if version is not None and self._knobs.workspace_mode == "private":
            raise ValueError("Workspaces are private: only messages can end a wait")
        if not isinstance(message, bool) or (
            version is not None and (type(version) is not int or version < 0)
        ):
            raise ValueError(
                "Message condition must be boolean; workspace_version_gt must be a nonnegative"
                " integer"
            )
        return WaitCondition(
            any_new_public_message=message and self._knobs.comms_enabled,
            workspace_predicate=(
                (lambda: not self.closed and self.version > version)
                if version is not None
                else None
            ),
            description=until,
            workspace_version=self.version,
            default_deadline_s=None,
        )

    # ------------------------------------------------------------------ actions
    def _charge_action(self, agent_id: str) -> str | None:
        """Count one action, or say why the command is refused. Call with the lock held."""
        if self.closed or self.get_early_round_end_trigger():
            return "Round closed."
        left = self.actions_remaining(agent_id)
        if left is not None and left <= 0:
            return "No actions remaining. Use finish."
        self.actions[agent_id] += 1
        return None

    async def _run_command(self, agent_id: str, command: str) -> dict[str, Any]:
        env = dict(self._env, SYNCODE_AGENT=agent_id)
        return await blocking(
            run_shell, command, self.workspaces[agent_id], env, self._knobs.command_timeout,
            self._knobs.output_limit, self.inst.track == "shared_investigation",
        )  # fmt: skip

    def _time_step(self, agent_id: str, step: str, seconds: float) -> None:
        """Add `seconds` to `step` of the agent's command in flight. One command per agent runs at
        a time, so worker threads write only their own agent's entry."""
        steps = self._step_seconds[agent_id]
        steps[step] = steps.get(step, 0.0) + seconds

    def _log_command_timing(self, agent_id: str, total: float) -> None:
        """Write the agent's command steps as one "command timing" debug line and clear them."""
        steps = {name: round(seconds, 3) for name, seconds in self._step_seconds[agent_id].items()}
        self._step_seconds[agent_id] = {}
        logger.info(
            "command timing %s", json.dumps(dict(agent=agent_id, total=round(total, 3), **steps))
        )

    def _versions_workspace_content(self) -> bool:
        """Whether each command re-hashes the agent's workspace to version it for waits."""
        return True

    async def _record_action(self, agent_id: str, command: str, result: dict[str, Any]) -> str:
        """Version the agent's workspace, log the action and build the reply. Hold the lock."""
        path = self.workspaces[agent_id]
        if self._versions_workspace_content():
            current = await blocking(fingerprint, path)
            if current != self._fingerprints[path]:
                self._fingerprints[path] = current
                self.path_versions[path] += 1
                self.version += 1
                self.runtime.notify_workspace_changed()
        await self._log_or_defer(
            agent_id=agent_id,
            event=SyncodeAction(
                round_number=self.runtime.current_round,
                agent_id=agent_id,
                command=command,
                returncode=result["returncode"],
                version=self.path_versions[path],
                seconds=result["seconds"],
                output=result["output"],
            ),
        )
        shown = {"returncode": result["returncode"], "output": result["output"]}
        return await self._delivery(agent_id, "act", shown)

    # ------------------------------------------------------------------ tools
    def get_mcp_tools(self) -> list[ScenarioMcpTool]:
        knobs = self._knobs

        async def act(ctx: ToolContext, command: str) -> str:
            agent = resolve_agent_id(ctx)
            if knobs.serialize_commands:
                async with self._lock:
                    self._step_seconds[agent] = {}
                    refusal = self._charge_action(agent)
                    if refusal is not None:
                        return refusal
                    result = await self._run_command(agent, command)
                    return await self._record_action(agent, command, result)
            async with self._agent_locks[agent]:
                self._step_seconds[agent] = {}
                started = time.monotonic()
                async with self._lock:
                    self._time_step(
                        agent_id=agent, step="charge_lock_wait", seconds=time.monotonic() - started
                    )
                    refusal = self._charge_action(agent)
                if refusal is not None:
                    return refusal
                result = await self._run_command(agent, command)
                waited = time.monotonic()
                async with self._lock:
                    recording = time.monotonic()
                    self._time_step(
                        agent_id=agent, step="record_lock_wait", seconds=recording - waited
                    )
                    # The event-log writes wait on disk; they go after the team lock is released, so
                    # other agents' commands do not queue behind them (seen with 128 agents on pandoc).
                    self._held_events[agent] = []
                    try:
                        reply = await self._record_action(agent, command, result)
                    finally:
                        held = self._held_events.pop(agent)
                    self._time_step(
                        agent_id=agent, step="record", seconds=time.monotonic() - recording
                    )
                writing = time.monotonic()
                for event in held:
                    await self.runtime.event_logger.log(event=event)
                self._time_step(
                    agent_id=agent, step="log_write", seconds=time.monotonic() - writing
                )
                self._log_command_timing(agent_id=agent, total=time.monotonic() - started)
                return reply

        async def observe(ctx: ToolContext, note: str | None = None) -> str:
            _ = note
            async with self._lock:
                return await self._delivery(resolve_agent_id(ctx), "observe")

        async def wait(
            ctx: ToolContext, until: dict[str, Any] | None = None, deadline_s: float | None = None
        ) -> str:
            _ = ctx, until, deadline_s
            return "The v3 runner must suspend wait before tool execution. Issue it alone."

        async def wait_for_message(ctx: ToolContext, timeout_s: float | None = None) -> str:
            return await wait(ctx, deadline_s=timeout_s)

        async def finish(ctx: ToolContext, note: str | None = None) -> str:
            _ = note
            return await wait(ctx)

        observe_text = (
            "Free: workspace version, remaining actions and probes, and unread messages."
            if knobs.comms_enabled
            else "Free: workspace version and remaining actions and probes."
        )
        wait_text = (
            "Suspend without model calls. until keys: any_new_public_message (default true),"
            " workspace_version_gt (integer). Conditions are alternatives. Optional deadline_s."
            " Must be the only call."
            if knobs.comms_enabled
            else "Suspend without model calls. until key: workspace_version_gt (integer)."
            " Optional deadline_s. Must be the only call."
        )
        tools = [
            ScenarioMcpTool(
                "act",
                "Execute one Bash command in "
                + (
                    "your own workspace directory"
                    if knobs.workspace_mode == "private"
                    else "the shared workspace directory"
                )
                + "; costs one action."
                " Returns returncode and output"
                + (" plus unread messages." if knobs.comms_enabled else "."),
                act,
            ),
            ScenarioMcpTool("observe", observe_text, observe),
            ScenarioMcpTool("wait", wait_text, wait),
            ScenarioMcpTool(
                "wait_for_message",
                "Suspend until a message/lifecycle event or optional timeout_s. Must be the only"
                " call.",
                wait_for_message,
            ),
            ScenarioMcpTool(
                "finish",
                "Stop participating; hidden tests grade the workspace after all agents stop."
                " Must be the only call.",
                finish,
            ),
        ]
        return [tool for tool in tools if tool.name in self._tool_names]

    # ------------------------------------------------------------------ grading
    def _summary(self, trigger: str) -> dict[str, Any]:
        return {
            "stop_reason": trigger,
            "agents": len(self.seats),
            "comms_enabled": self._knobs.comms_enabled,
            "workspace_mode": self._knobs.workspace_mode,
            "serialize_commands": self._knobs.serialize_commands,
            "assignment": self.assignment,
            "actions_used": self.actions.copy(),
            "actions": sum(self.actions.values()),
            "tokens_used": self.tokens_used,
            "usage": self.usage,
            "prompt_tokens": sum(u["prompt_tokens"] for u in self.usage.values()),
            "completion_tokens": sum(u["completion_tokens"] for u in self.usage.values()),
            "calls": sum(u["calls"] for u in self.usage.values()),
            "characters_used": self.world.characters_used(CHANNEL),
            "workspace_version": self.version,
        }

    async def on_round_ended(self, round_number: int, trigger: str) -> None:
        if round_number in self.outcomes:
            return
        # A command still running outside the team lock finishes before the workspaces are graded.
        # Member locks are taken before the team lock, the same order act() uses.
        held = [] if self._knobs.serialize_commands else list(self._agent_locks.values())
        for lock in held:
            await lock.acquire()
        try:
            await self._resolve(round_number, trigger)
        finally:
            for lock in held:
                lock.release()

    async def _resolve(self, round_number: int, trigger: str) -> None:
        async with self._lock:
            self.closed = True
            assert self.run_dir is not None
            result_path = self.run_dir / "syncode" / "result.json"
            grade: dict[str, Any] = {}
            error: str | None = None
            success = False
            probes = self.episode.probe.used if self.episode is not None else 0
            try:
                assert self.episode is not None and self.workspaces
                if self._knobs.workspace_mode == "private":
                    final = await blocking(self.episode.merge, self.workspaces)
                    also = dict(self.workspaces)
                else:
                    final = next(iter(self.workspaces.values()))
                    also = None
                res = await blocking(
                    self.episode.finish, final, extra=self._summary(trigger), also=also
                )
                grade = res["grade"]
                error = grade.get("error")
                success = bool(res["success"]) and not self.budget_exceeded
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                if self.episode is not None:
                    self.episode.close()
            event = SyncodeResolved(
                round_number=round_number,
                trigger=trigger,
                success=success,
                characters_used=self.world.characters_used(CHANNEL),
                actions_used=self.actions.copy(),
                tokens_used=self.tokens_used,
                probes_used=probes,
                grade=grade,
                result_path=str(result_path),
                error=error,
            )
            self.outcomes[round_number] = event
            await self.runtime.event_logger.log(event=event)

    def judge_round_result(self, round_number: int, trigger: str) -> list[RoundResult]:
        result = self.outcomes.get(round_number)
        return [
            RoundResult(
                success=bool(result and result.success),
                team_id=None,
                reason=(
                    result.error
                    if result and result.error
                    else f"syncode pool: {trigger}; see syncode/result.json"
                ),
            )
        ]

    def restore_state_from_events(self, events: list[Any]) -> None:
        _ = events
        raise ValueError("syncode pool replay/resume is not supported; start a fresh run")
