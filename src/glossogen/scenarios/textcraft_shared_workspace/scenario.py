"""Private goals/recipes and finite shared resources, with metered broadcast."""

import asyncio
import json
import random
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, NamedTuple

from glossogen.agent_skills import AgentSkills, SkillContext
from glossogen.engine import team_structure
from glossogen.engine.team_declaration import RoleSpec
from glossogen.models.agent_config import AgentConfig, AgentRole
from glossogen.models.channel import Channel, ChannelTemplateEntry
from glossogen.models.message import SimulationMessage
from glossogen.models.public_message_block import (
    NO_PUBLIC_MESSAGES,
    PUBLIC_MESSAGES_DISABLED,
    PUBLIC_MESSAGES_HEADER,
)
from glossogen.runners.wait_suspension import DepotWaitUntil, WaitUntil
from glossogen.runtime.scenario_mcp_tool import ScenarioMcpTool, ToolContext, resolve_agent_id
from glossogen.runtime.virtual_clock import VirtualClock, VirtualClockConfig
from glossogen.runtime.wait_registry import WaitCondition, WakeReason
from glossogen.scenario_protocol import PrimaryChannel, RoundResult, SimulationScenario
from glossogen.scenarios.channel_noise import apply_character_noise
from glossogen.scenarios.textcraft_shared_workspace.events import (
    WorkspaceActionExecuted,
    WorkspaceCraftCompleted,
    WorkspaceMessageContextDelivered,
    WorkspaceRecipesDealt,
    WorkspaceRoundResolved,
    WorkspaceTaskStarted,
)
from glossogen.scenarios.textcraft_shared_workspace.knobs import SharedWorkspaceKnobs
from glossogen.scenarios.textcraft_shared_workspace.oracle_plan import list_schedule
from glossogen.scenarios.textcraft_shared_workspace.recipe_dealing import deal_recipes
from glossogen.scenarios.textcraft_shared_workspace.state import (
    DepotState,
    PendingCraft,
    initially_unlocked,
)
from glossogen.scenarios.textcraft_shared_workspace.tasks import WorkspaceTask, generate_task
from glossogen.scenarios.textcraft_shared_workspace.wait_conditions import (
    DepotItemsWaitUntil,
    SilentDepotItemsWaitUntil,
)
from glossogen.scenarios.textcraft_shared_workspace.world import (
    CHANNEL,
    TEAM,
    SharedWorkspaceWorld,
    card_ids,
    harness_tool_names,
    seat_ids,
    seat_role_name,
    workspace_teams,
)
from glossogen.team_workspace.team_session import TeamSession
from glossogen.template_renderer import TemplateRenderer

BASH_TIMEOUT_SECONDS = 30
BASH_OUTPUT_LIMIT = 8000
# Values the team skills fill in; crafting has no program to build or test.
CRAFTING_MANIFEST: dict[str, object] = dict(
    deliverable="",
    reference_cmd="",
    test_cmd="",
    submit_cmd="finish",
    probing_hints=[],
    probe_example="",
    layout_hint="",
    kind="crafting",
)
# Bash commands that first trigger a skill: the command is held back until the skill is read.
BASH_TRIGGERS = (
    ("board", re.compile(r"(?:^|[;&|(\s])board\s")),
    ("know", re.compile(r"(?:^|[;&|(\s])know\s")),
    ("git", re.compile(r"\bgit\s+(commit|push)\b")),
)
TEAM_README = """# Crafting workspace

Your private notes, plans and scripts. Push to origin/main what teammates can use.
Team records (board, know) are commands, readable under /workspace/.team/.
"""


class PublicInboxDelivery(NamedTuple):
    """Message bodies and their rendered block for one tool response."""

    messages: list[SimulationMessage]
    rendered: str


class TextcraftSharedWorkspaceScenario(SimulationScenario):
    """All targets stay private; success requires all of them simultaneously."""

    @classmethod
    def knobs_model(cls) -> type[SharedWorkspaceKnobs]:
        """Return the scenario's validated factors."""
        return SharedWorkspaceKnobs

    @classmethod
    def get_agent_roles(cls, knobs: dict[str, Any] | None) -> list[AgentRole]:
        """Resolve symmetric seats before a runtime exists."""
        values = knobs or {}
        agent_count = int(values.get("crafter_count", 3))
        if values.get("card_view") == "pool" and values.get("pool_agent_count") is not None:
            agent_count = int(values["pool_agent_count"])
        seats = seat_ids(agent_count=agent_count)
        return [AgentRole(agent_id=seat, role_name=seat_role_name(seat=seat)) for seat in seats]

    def __init__(self, knobs: SharedWorkspaceKnobs) -> None:
        self._knobs = knobs
        self.world = SharedWorkspaceWorld(knobs)
        self._teams = workspace_teams(
            seats=self.world.seats,
            interaction_protocol=knobs.interaction_protocol,
            comms_enabled=knobs.comms_enabled,
            harness_tools=harness_tool_names(knobs=knobs),
        )
        self._renderer = TemplateRenderer(prompts_dirs=[Path(__file__).parent / "prompts"])
        self._noise_rng = random.Random(knobs.seed)
        self._lock = asyncio.Lock()
        # A crafter makes one timed craft at a time, even when it issues several.
        self._craft_locks = {seat: asyncio.Lock() for seat in self.world.seats}
        self._outcomes: dict[int, WorkspaceRoundResolved] = {}
        self._virtual_terminal_at: dict[int, float] = {}
        # The items each agent's pending wait watches, for the wake's explanation.
        self._depot_item_waits: dict[str, frozenset[str]] = {}
        self._tasks = self._load_tasks()
        self.run_dir: Path | None = None
        self.team: TeamSession | None = None
        self._team_summaries: dict[int, dict[str, Any]] = {}
        self.skills: AgentSkills | None = None
        if knobs.team_harness and knobs.skill_mode != "off":
            context = SkillContext(
                channels=frozenset(knobs.team_channels),
                capabilities=frozenset(),
                env=CRAFTING_MANIFEST,
            )
            self.skills = AgentSkills(
                knobs.skills_root(),
                "crafting.json",
                self.world.seats,
                context,
                auto_disclose=knobs.skill_mode != "index",
            )

    def set_run_dir(self, run_dir: Path) -> None:
        self.run_dir = run_dir

    def _load_tasks(self) -> list[WorkspaceTask]:
        """Read offline manifests, or generate the same instances in every arm."""
        tasks: list[WorkspaceTask]
        if self._knobs.task_manifest:
            rows = json.loads(Path(self._knobs.task_manifest).read_text())
            tasks = [WorkspaceTask.model_validate(row) for row in rows]
            if len(tasks) < self._knobs.round_count:
                raise ValueError("manifest must contain at least round_count tasks")
            tasks = tasks[: self._knobs.round_count]
        else:
            tasks = []
            for index in range(self._knobs.round_count):
                family = self._knobs.task_family
                if family == "mixed":
                    family = "chain" if index % 2 == 0 else "fork_join"
                tasks.append(
                    generate_task(
                        seed=self._knobs.seed + index,
                        family=family,
                        crafter_count=self._knobs.crafter_count,
                        steps_per_agent=self._knobs.steps_per_agent,
                        resource_slack=self._knobs.resource_slack,
                        quantity_scale=self._knobs.quantity_scale,
                        resource_slack_fraction=self._knobs.resource_slack_fraction,
                        dag_depth=self._knobs.dag_depth,
                        dag_max_fan_in=self._knobs.dag_max_fan_in,
                        dag_branching_factor=self._knobs.dag_branching_factor,
                        dag_cross_edge_density=self._knobs.dag_cross_edge_density,
                        dag_overlap_probability=self._knobs.dag_overlap_probability,
                        dag_bottleneck_position=self._knobs.dag_bottleneck_position,
                        dag_raw_material_count=self._knobs.dag_raw_material_count,
                        dag_max_raw_inputs=self._knobs.dag_max_raw_inputs,
                        raw_ownership=self._knobs.raw_ownership,
                    )
                )
        expected = set(card_ids(crafter_count=self._knobs.crafter_count))
        for task in tasks:
            if set(task.cards) != expected:
                raise ValueError("manifest crafter IDs must match crafter_count cards")
            task.certify()
        return tasks

    def get_knobs(self) -> SharedWorkspaceKnobs:
        """Return the active experiment configuration."""
        return self._knobs

    def get_world(self) -> SharedWorkspaceWorld:
        """Return the platform world."""
        return self.world

    def scenario_description(self) -> str:
        """Describe the experiment without disclosing any private target."""
        return self._renderer.render(
            template_name="description.jinja",
            template_variables={
                "crafter_count": self._knobs.crafter_count,
                "state_visible": self._knobs.state_visible,
                "comms_enabled": self._knobs.comms_enabled,
            },
        )

    def _system(self, role: RoleSpec, channels: list[ChannelTemplateEntry]) -> str:
        """Render versioned public guidance; task cards remain private."""
        if self._knobs.prompt_variant == "mechanics_v1":
            template_name = role.system_template
        elif self._knobs.interaction_protocol == "workspace_action_v3":
            template_name = "crafter_system_v3.jinja"
        else:
            template_name = "crafter_system_v2.jinja"
        return self._renderer.render(
            template_name=template_name,
            template_variables={
                "channels": channels,
                "state_visible": self._knobs.state_visible,
                "comms_enabled": self._knobs.comms_enabled,
                "budget": self._knobs.round_time_budget_seconds,
                "prompt_variant": self._knobs.prompt_variant,
                "card_view": self._knobs.card_view,
                "agent_count": self._knobs.agent_count,
                "uncraft_enabled": self._knobs.uncraft_enabled,
                "craft_duration_s": self._knobs.craft_duration_s,
                "recipe_holders": self._knobs.recipe_holders,
                "recipe_reveal": self._knobs.recipe_reveal,
                "depot_view": self._knobs.depot_view,
                "depot_wait": self._knobs.depot_wait,
                "team_feed": self._knobs.team_feed,
                "agent_id": role.agent_id,
                "teammates": [seat for seat in self.world.seats if seat != role.agent_id],
                "team_harness": self._knobs.team_harness,
                "harness_channels": list(self._knobs.team_channels),
                "bash_timeout": BASH_TIMEOUT_SECONDS,
                "skill_mode": self._knobs.skill_mode,
                "skills_text": self._skills_text(agent_id=role.agent_id),
            },
        )

    def _skills_text(self, agent_id: str) -> str:
        """Skill index (progressive) or every applicable skill (inline); empty without skills."""
        if self.skills is None:
            return ""
        if self._knobs.skill_mode == "inline":
            texts = [
                item["text"]
                for name in self.skills.entries
                if self.skills.applicable(name)
                for item in self.skills.load(agent_id, name, reason="inline")
            ]
            return "\n\n".join(texts)
        return self.skills.index()

    def _skill_gate(self, agent_id: str, triggers: list[str]) -> str | None:
        """Skills not yet seen for these triggers, as a held-back result; None when there are none."""
        if self.skills is None:
            return None
        if self._knobs.skill_mode == "attach":
            self.skills.queue(agent_id, triggers)
            return None
        if self._knobs.skill_mode != "progressive":
            return None
        guidance = [item for trigger in triggers for item in self.skills.require(agent_id, trigger)]
        if not guidance:
            return None
        self._save_skill_history()
        return json.dumps(
            dict(
                action_executed=False,
                skills=guidance,
                instruction="Read these skills, reconsider the action, then retry. "
                "The action was not run and cost no time.",
            )
        )

    def _save_skill_history(self) -> None:
        if self.skills is not None and self.run_dir is not None:
            (self.run_dir / "skill_loads.json").write_text(
                json.dumps(dict(**self.skills.summary(), history=self.skills.history), indent=2)
            )

    def get_agents(self, default_model: str, default_provider: str) -> list[AgentConfig]:
        """Attach the shared tool and channel to each private agent session."""
        agents = team_structure.build_agent_configs(
            teams=self._teams,
            render_system_prompt=self._system,
            default_model=default_model,
            default_provider=default_provider,
            max_tokens=self._knobs.agent_max_tokens,
            compaction=self._knobs.compaction,
            send_back_thinking=self._knobs.send_back_thinking,
        )
        for agent in agents:
            agent.interaction_protocol = self._knobs.interaction_protocol
        return agents

    def get_virtual_clock_config(self) -> VirtualClockConfig | None:
        """Simulate hosted-API latency when the ``virtual_clock`` knob asks for it."""
        if not self._knobs.virtual_clock:
            return None
        return VirtualClockConfig(
            base_latency_s=self._knobs.virtual_base_latency_s,
            output_tokens_per_second=self._knobs.virtual_output_tokens_per_second,
            input_tokens_per_second=self._knobs.virtual_input_tokens_per_second,
            per_agent_time=False,
            start_stagger_s=0.0,
        )

    def on_model_usage(self, agent_id: str, input_tokens: int, output_tokens: int) -> None:
        """Charge each released response to the team token pool, when one is set."""
        _ = agent_id
        if self._knobs.team_token_limit is None or self._runtime is None:
            return
        self.world.record_model_usage(tokens=input_tokens + output_tokens)
        self._note_virtual_terminal(round_number=self._runtime.current_round)

    def _virtual_clock(self) -> VirtualClock | None:
        """The runtime's virtual clock, or None offline or at wall-clock pace."""
        if not self._knobs.virtual_clock or self._runtime is None:
            return None
        return self._runtime.virtual_clock

    def _note_virtual_terminal(self, round_number: int) -> None:
        """Remember the virtual instant this round first met a terminal condition."""
        clock = self._virtual_clock()
        if clock is None or round_number in self._virtual_terminal_at:
            return
        if self.world.terminal_trigger is not None:
            self._virtual_terminal_at[round_number] = clock.round_elapsed_s()

    def ends_round_when_all_agents_idle(self) -> bool:
        """V2 uses bounded, action-priced listen rather than generic idle termination."""
        return self._knobs.interaction_protocol == "workspace_action_v1"

    def ends_round_when_all_agents_waiting(self) -> bool:
        """The depot changes only through agents' actions, so a fully parked v3 team is final."""
        return self._knobs.interaction_protocol == "workspace_action_v3"

    def get_channels(self) -> list[Channel]:
        """One public broadcast; DM routing is not part of this version."""
        return team_structure.channels(teams=self._teams)

    def get_primary_channels(self) -> list[PrimaryChannel]:
        """Keep silent conditions present in generic communication metrics."""
        return [PrimaryChannel(channel_id=CHANNEL, team_id=None)]

    def get_injection(self, round_number: int, agent_id: str) -> str:
        """Pure round-start briefing, also callable by offline validation."""
        task = self._tasks[round_number - 1]
        initial_depot = ", ".join(f"{i}={n}" for i, n in sorted(task.initial_depot.items()))
        allowances = self.world.action_allowances(task=task)
        actions = allowances[agent_id]
        if self._knobs.shared_action_pool:
            actions = sum(allowances.values())
        if self._knobs.card_view == "private":
            card = task.cards[agent_id]
            return self._renderer.render(
                template_name="crafter_injection.jinja",
                template_variables={
                    "round_number": round_number,
                    "target": card.target,
                    "recipes": [r.command for r in card.recipes],
                    "initial_depot": initial_depot,
                    "actions": actions,
                    "shared_actions": self._knobs.shared_action_pool,
                },
            )
        targets = Counter(card.target for card in task.cards.values())
        recipes = sorted(recipe.command for card in task.cards.values() for recipe in card.recipes)
        recipe_total = len(recipes)
        holders = self._knobs.recipe_holders
        if holders is not None:
            recipes = self._recipe_hands(task=task)[agent_id]
        if self._knobs.recipe_reveal == "frontier":
            recipes = initially_unlocked(task=task)
        briefing = self._renderer.render(
            template_name="crafter_injection_pool.jinja",
            template_variables={
                "round_number": round_number,
                "agent_count": self._knobs.agent_count,
                "targets": [
                    item if count == 1 else f"{item} x{count}"
                    for item, count in sorted(targets.items())
                ],
                "recipes": recipes,
                "recipe_holders": holders,
                "recipe_total": recipe_total,
                "recipe_reveal": self._knobs.recipe_reveal,
                "initial_depot": initial_depot,
                "actions": actions,
                "shared_actions": self._knobs.shared_action_pool,
            },
        )
        if not self._knobs.oracle_plan or self._knobs.agent_count == 1:
            return briefing
        plan = list_schedule(task=task, seats=self.world.seats)
        others = [
            f"{seat}: {len(crafts)} crafts" for seat, crafts in plan.items() if seat != agent_id
        ]
        oracle = self._renderer.render(
            template_name="oracle_plan.jinja",
            template_variables={
                "crafts": plan[agent_id],
                "others": others,
                "frontier": self._knobs.recipe_reveal == "frontier",
            },
        )
        return f"{briefing}\n\n{oracle}"

    def _recipe_hands(self, task: WorkspaceTask) -> dict[str, list[str]]:
        """Each pool agent's dealt recipes under ``recipe_holders``."""
        holders = self._knobs.recipe_holders
        assert holders is not None
        return deal_recipes(task=task, seats=self.world.seats, holders=holders)

    def get_redeliverable_injection(self, round_number: int, agent_id: str) -> str | None:
        """Re-send the private card to a v2 agent that polls during an open round.

        v1 agents idle on ``read_notifications`` to end the round, so their empty
        polls must keep returning ``no_activity``. A closed round returns None so
        a stale card is never sent between rounds.
        """
        if self._knobs.interaction_protocol != "workspace_action_v2":
            return None
        if self.world.closed or self.world.state is None:
            return None
        if self.world.terminal_trigger is not None:
            return None
        return self.get_injection(round_number=round_number, agent_id=agent_id)

    async def on_round_advanced(self, round_number: int) -> None:
        """Start the task, reset observer cursors, and log private ground truth."""
        async with self._lock:
            task = self._tasks[round_number - 1]
            self.world.start(task)
            if self._knobs.team_harness:
                if self.run_dir is None:
                    raise RuntimeError("the team harness needs a run directory")
                self.team = await asyncio.to_thread(
                    TeamSession,
                    root=self.run_dir / "team" / f"round_{round_number}",
                    seed_files={"README.md": TEAM_README},
                    seats=list(self.world.seats),
                    channels=frozenset(self._knobs.team_channels),
                    clock=self._team_clock,
                    push_mode=self._knobs.team_push,
                    digest_chars=self._knobs.team_digest_chars,
                )
            clock = self._virtual_clock()
            if clock is not None:

                def on_deadline() -> None:
                    self.world.virtual_timed_out = True
                    self._note_virtual_terminal(round_number=round_number)

                clock.start_round(
                    limit_s=self._knobs.virtual_round_seconds, on_deadline=on_deadline
                )
            await self.runtime.event_logger.log(
                event=WorkspaceTaskStarted(
                    round_number=round_number,
                    task_id=task.task_id,
                    manifest=task.model_dump(),
                    state_visible=self._knobs.state_visible,
                    comms_enabled=self._knobs.comms_enabled,
                )
            )
            if self._knobs.recipe_holders is not None:
                await self.runtime.event_logger.log(
                    event=WorkspaceRecipesDealt(
                        round_number=round_number,
                        task_id=task.task_id,
                        holders=self._knobs.recipe_holders,
                        hands=self._recipe_hands(task=task),
                    )
                )

    def get_early_round_end_trigger(self) -> str | None:
        """Finish on collective completion or exhausted budgets."""
        return self.world.terminal_trigger

    def _result(self, round_number: int, trigger: str) -> WorkspaceRoundResolved:
        """Freeze one outcome; repeated judgement cannot change a finished round."""
        if round_number not in self._outcomes:
            state = self.world.state
            if state is None:
                raise RuntimeError("round has not started")
            # A pool's agents are not the cards the dependency edges name.
            dependencies_total = 0
            if state.track_dependencies:
                dependencies_total = len(state.task.dependencies)
            self._outcomes[round_number] = WorkspaceRoundResolved(
                round_number=round_number,
                task_id=state.task.task_id,
                success=state.solved and not self.world.budget_exceeded,
                trigger=trigger,
                characters_used=self.world.characters_used(TEAM),
                actions_used=dict(self.world.actions),
                transitions=state.version,
                failed_crafts=state.failed_crafts,
                dependencies_total=dependencies_total,
                dependencies_completed=len(state.completed_dependencies),
                targets_satisfied=sum(
                    state.depot[c.target] >= 1 for c in state.task.cards.values()
                ),
                depot=dict(state.depot),
                virtual_elapsed_seconds=self._virtual_elapsed(round_number=round_number),
            )
        return self._outcomes[round_number]

    def _virtual_elapsed(self, round_number: int) -> float | None:
        """Virtual seconds to the terminal condition, else to now; None at wall-clock pace."""
        clock = self._virtual_clock()
        if clock is None:
            return None
        return self._virtual_terminal_at.get(round_number, clock.round_elapsed_s())

    def scenario_tool_timeout_s(self, tool_name: str) -> float | None:
        """A timed craft waits on virtual time, which waits on every teammate's request, so under load
        ``act`` can run past the wall-clock cap; cancelling it then takes the inputs and loses the output.
        """
        if tool_name == "act" and self._knobs.craft_duration_s > 0 and self._knobs.virtual_clock:
            return None
        return super().scenario_tool_timeout_s(tool_name=tool_name)

    def _team_clock(self) -> float:
        clock = self._virtual_clock()
        if clock is None:
            return 0.0
        return clock.round_elapsed_s()

    async def on_round_ended(self, round_number: int, trigger: str) -> None:
        """Close action/message admission and write the deterministic outcome."""
        async with self._lock:
            self.world.closed = True
            if self.team is not None and self.run_dir is not None:
                self._team_summaries[round_number] = self.team.summary()
                self.team.close(export_path=self.run_dir / f"team_log_round_{round_number}.jsonl")
                (self.run_dir / "team_summary.json").write_text(
                    json.dumps(self._team_summaries, indent=1)
                )
                self.team = None
            await self.runtime.event_logger.log(event=self._result(round_number, trigger))

    def judge_round_result(self, round_number: int, trigger: str) -> list[RoundResult]:
        """No LLM judge; targets coexist and speech stays within budget."""
        result = self._result(round_number, trigger)
        return [
            RoundResult(
                success=result.success,
                team_id=None,
                reason=(
                    f"{result.targets_satisfied}/{self._knobs.crafter_count} targets; "
                    f"{result.trigger}"
                ),
            )
        ]

    def _v3_without_messaging(self) -> bool:
        """A v3 condition whose agents are never shown a way to message."""
        return (
            self._knobs.interaction_protocol == "workspace_action_v3"
            and not self._knobs.comms_enabled
        )

    def get_hidden_base_tool_names(self) -> frozenset[str]:
        """Without messaging, v3 agents see no channel tools; read_notifications stays."""
        if not self._v3_without_messaging():
            return frozenset()
        return frozenset({"send_message", "read_channel", "list_channels", "get_channel_members"})

    def validate_outgoing_message(self, agent_id: str, channel_id: str) -> str | None:
        """Gate base send_message too, including unregistered/free channels."""
        if channel_id != CHANNEL or agent_id not in {
            r.agent_id for r in self.get_agent_roles(self._knobs.model_dump())
        }:
            return "Only the workspace public broadcast is available."
        if not self._knobs.comms_enabled:
            return "Broadcast is disabled in this condition."
        if self.world.closed or self.world.terminal_trigger is not None:
            return "Round closed."
        return self._skill_gate(agent_id=agent_id, triggers=["communication"])

    def transform_outgoing_message(self, agent_id: str, channel_id: str, text: str) -> str:
        """Use the platform's noise mechanism on the metered channel."""
        _ = agent_id
        if channel_id != CHANNEL:
            return text
        return apply_character_noise(
            text=text,
            noise_level=self._knobs.channel_noise_level,
            mode=self._knobs.noise_replacement_mode,
            rng=self._noise_rng,
        )

    def _delivery_enabled(self) -> bool:
        """Whether tool results carry unread public messages (v2 and v3)."""
        return self._knobs.interaction_protocol in ("workspace_action_v2", "workspace_action_v3")

    def _public_inbox(self, agent: str) -> PublicInboxDelivery:
        """Unread public messages, then teammates' new team records when the harness is on."""
        delivery = self._message_inbox(agent=agent)
        blocks = []
        if self.team is not None:
            updates = self.team.digest_text(agent=agent)
            if updates:
                blocks.append(updates)
                if self.skills is not None:
                    self.skills.queue(agent, ["team_update"])
        if self.skills is not None:
            queued = self.skills.take_pending(agent)
            if queued:
                self._save_skill_history()
                blocks.extend(f"SKILL {item['name']}:\n{item['text']}" for item in queued)
        if not blocks:
            return delivery
        updates = "\n\n".join(blocks)
        if not delivery.rendered:
            return PublicInboxDelivery(messages=delivery.messages, rendered=updates)
        return PublicInboxDelivery(
            messages=delivery.messages, rendered=f"{delivery.rendered}\n\n{updates}"
        )

    def _message_inbox(self, agent: str) -> PublicInboxDelivery:
        """Drain the agent's unread public messages and render them for a tool result.

        The agent's own messages advance its cursor but are never rendered back.
        """
        if not self._delivery_enabled():
            return PublicInboxDelivery(messages=[], rendered="")
        if self._v3_without_messaging():
            # Nothing is said about messages to an agent that cannot send any.
            return PublicInboxDelivery(messages=[], rendered="")
        if not self._knobs.comms_enabled:
            return PublicInboxDelivery(
                messages=[], rendered=f"{PUBLIC_MESSAGES_HEADER}\n{PUBLIC_MESSAGES_DISABLED}"
            )
        messages = [
            message
            for message in self.runtime.drain_unread_channel_messages(
                agent_id=agent,
                channel_id=CHANNEL,
            )
            if message.sender_agent_id != agent
        ]
        if not messages:
            return PublicInboxDelivery(
                messages=[], rendered=f"{PUBLIC_MESSAGES_HEADER}\n{NO_PUBLIC_MESSAGES}"
            )
        lines = [PUBLIC_MESSAGES_HEADER]
        for message in messages:
            metadata = ""
            if self._knobs.interaction_protocol == "workspace_action_v3":
                audience = (
                    ",".join(message.recipient_agent_ids) if message.recipient_agent_ids else "all"
                )
                metadata = f"; id={message.message_id}; to={audience}"
                if message.reply_to:
                    metadata += f"; reply_to={message.reply_to}"
            lines.append(
                f"[round {message.round_number}; "
                f"{message.sender_display_name} via {CHANNEL}{metadata}] {message.text}"
            )
        return PublicInboxDelivery(messages=messages, rendered="\n".join(lines))

    async def record_send_delivery(
        self,
        agent_id: str,
        channel_id: str,
        messages: list[SimulationMessage],
        carrier: Literal["send_conflict", "send_forced", "read_channel"],
    ) -> None:
        """Log public messages a v2 ``send_message`` result carried to the sender."""
        if channel_id != CHANNEL:
            return
        delivered = [message for message in messages if message.sender_agent_id != agent_id]
        await self._log_inbox(
            agent=agent_id,
            carrier=carrier,
            delivery=PublicInboxDelivery(messages=delivered, rendered=""),
            round_number=self.runtime.current_round,
        )

    async def _log_inbox(
        self,
        agent: str,
        carrier: Literal[
            "act",
            "listen",
            "send",
            "observe",
            "wake",
            "send_conflict",
            "send_forced",
            "read_channel",
        ],
        delivery: PublicInboxDelivery,
        round_number: int,
    ) -> None:
        """Record which message bodies one tool result carried into the agent's context."""
        if not delivery.messages:
            return
        await self.runtime.event_logger.log(
            event=WorkspaceMessageContextDelivered(
                round_number=round_number,
                agent_id=agent,
                channel_id=CHANNEL,
                delivery_carrier=carrier,
                message_ids=[message.message_id for message in delivery.messages],
            )
        )

    @staticmethod
    def _with_inbox(observation: str, delivery: PublicInboxDelivery) -> str:
        """Append the rendered inbox block to an observation."""
        if not delivery.rendered:
            return observation
        return f"{observation}\n\n{delivery.rendered}"

    async def _deliver(
        self,
        agent: str,
        carrier: Literal["send", "observe", "wake"],
        action_result: str,
    ) -> str:
        """The one delivery path for observations that are not workspace actions.

        Takes the world lock, renders the permitted depot view (advancing the
        agent's observation cursor), drains the inbox (advancing its message
        cursor) and logs the delivery. ``send``, ``observe`` and wake-ups all go
        through here so a message is delivered exactly once whichever carried it.
        """
        async with self._lock:
            observation = self.world.observe(agent=agent, action_result=action_result)
            delivery = self._public_inbox(agent=agent)
            observation = self._with_inbox(observation=observation, delivery=delivery)
            await self._log_inbox(
                agent=agent,
                carrier=carrier,
                delivery=delivery,
                round_number=self.runtime.current_round,
            )
            return observation

    def parse_wait_until(self, agent_id: str, until: dict[str, Any]) -> WaitCondition:
        """Translate a v3 ``wait(until=...)`` argument into a runtime condition.

        ``any_new_public_message``, ``depot_at_least`` and, under ``depot_wait``,
        ``depot_items`` are alternatives; the quantities inside ``depot_at_least``
        must all hold at once, while ``depot_items`` holds once any one of its items
        increased after the agent's last observation or a recipe unlocked. An empty
        ``until`` waits for incoming messages and lifecycle events.
        """
        self._depot_item_waits.pop(agent_id, None)
        if until == {"finished": True}:
            return WaitCondition(
                any_new_public_message=False,
                workspace_predicate=None,
                description={"finished": True},
                workspace_version=None,
                default_deadline_s=None,
            )
        allowed = {"any_new_public_message", "depot_at_least"}
        if self._knobs.depot_wait:
            allowed.add("depot_items")
        unknown = sorted(set(until) - allowed)
        if unknown:
            raise ValueError(f"unknown until keys {unknown}; allowed: {sorted(allowed)}")
        any_new = until.get("any_new_public_message", True)
        if not isinstance(any_new, bool):
            raise ValueError("any_new_public_message must be true or false")
        required: dict[str, int] | None = None
        if "depot_at_least" in until:
            raw = until["depot_at_least"]
            if not isinstance(raw, dict) or not raw:
                raise ValueError("depot_at_least must be a non-empty object of item: quantity")
            required = {}
            for item, quantity in raw.items():  # pyright: ignore[reportUnknownVariableType]
                if (
                    not isinstance(item, str)
                    or isinstance(quantity, bool)
                    or not isinstance(quantity, int)
                    or quantity < 1
                ):
                    raise ValueError("depot_at_least quantities must be positive integers")
                required[item] = quantity
        conditions: list[Callable[[], bool]] = []
        if required is not None:
            needed = required

            def depot_holds() -> bool:
                state = self.world.state
                if state is None or self.world.closed:
                    return False
                return all(state.depot[item] >= quantity for item, quantity in needed.items())

            conditions.append(depot_holds)
        if "depot_items" in until:
            # A pydantic ValidationError is a ValueError, which the runner hands back.
            listed = SilentDepotItemsWaitUntil.model_validate(
                {"depot_items": until["depot_items"]}
            ).depot_items
            if listed is None:
                raise ValueError("depot_items must be a non-empty list of item names")
            watched = frozenset(listed)

            def depot_items_moved() -> bool:
                return self._depot_wake_detail(agent_id=agent_id, items=watched) is not None

            conditions.append(depot_items_moved)
            self._depot_item_waits[agent_id] = watched
        predicate: Callable[[], bool] | None = None
        if conditions:

            def any_condition_holds() -> bool:
                return any(condition() for condition in conditions)

            predicate = any_condition_holds
        state = self.world.state
        version = None
        if state is not None and agent_id in state.cursors:
            version = state.cursors[agent_id]
        return WaitCondition(
            any_new_public_message=any_new,
            workspace_predicate=predicate,
            description=dict(until),
            workspace_version=version,
            default_deadline_s=self._knobs.wait_deadline_seconds,
        )

    def _depot_wake_detail(self, agent_id: str, items: frozenset[str]) -> str | None:
        """Why a depot-items wait on ``items`` holds now, or None while it does not."""
        state = self.world.state
        if state is None or self.world.closed:
            return None
        increased = state.increased_since_seen(agent_id=agent_id, items=items)
        if increased:
            return f"{', '.join(increased)} increased"
        if state.unlocked_since_seen(agent_id=agent_id):
            return "a recipe unlocked"
        return None

    async def deliver_wake_context(self, agent_id: str, wake_reasons: list[str]) -> str | None:
        """The workspace part of a v3 wake package.

        A depot-items wait that resumed on its condition says which watched item
        increased, or that a recipe unlocked, before the observation moves the
        agent's cursors past it.
        """
        if self.world.state is None:
            return None
        action_result = f"Woke: {', '.join(wake_reasons)}."
        watched = self._depot_item_waits.pop(agent_id, None)
        if watched is not None and WakeReason.WORKSPACE_CONDITION.value in wake_reasons:
            detail = self._depot_wake_detail(agent_id=agent_id, items=watched)
            if detail is not None:
                action_result = f"Woke: {', '.join(wake_reasons)} ({detail})."
        return await self._deliver(agent=agent_id, carrier="wake", action_result=action_result)

    async def deliver_send_context(self, agent_id: str, channel_id: str) -> str | None:
        """The observation attached to a v3 send receipt."""
        _ = channel_id
        if self.world.state is None:
            return None
        return await self._deliver(agent=agent_id, carrier="send", action_result="Message sent.")

    def get_mcp_tools(self) -> list[ScenarioMcpTool]:
        """The workspace tools, plus bash and load_skill under the team harness."""
        tools = self._workspace_tools()
        if not self._knobs.team_harness:
            return tools

        async def bash(ctx: ToolContext, command: str) -> str:
            agent = resolve_agent_id(ctx=ctx)
            held = self._skill_gate(
                agent_id=agent,
                triggers=[t for t, pattern in BASH_TRIGGERS if pattern.search(command)],
            )
            if held is not None:
                return held
            team = self.team
            if team is None or self.world.closed:
                return "Round closed."
            result = await asyncio.to_thread(
                team.run_bash, agent, command, BASH_TIMEOUT_SECONDS, BASH_OUTPUT_LIMIT
            )
            clock = self._virtual_clock()
            if clock is not None:
                await clock.occupy(agent_id=agent, duration_s=result["seconds"])
            text = f"exit code {result['returncode']}\n{result['output']}"
            async with self._lock:
                delivery = self._public_inbox(agent=agent)
                await self._log_inbox(
                    agent=agent,
                    carrier="act",
                    delivery=delivery,
                    round_number=self.runtime.current_round,
                )
            return self._with_inbox(observation=text, delivery=delivery)

        async def load_skill(ctx: ToolContext, name: str) -> str:
            agent = resolve_agent_id(ctx=ctx)
            if self.skills is None:
                return json.dumps(dict(error="no skills in this condition"))
            try:
                shown = self.skills.load(agent, name, reason="explicit", reload=True)
            except ValueError as exc:
                return json.dumps(dict(error=str(exc), catalog=self.skills.index()))
            self._save_skill_history()
            return json.dumps(dict(skills=shown))

        tools.append(
            ScenarioMcpTool(
                name="bash",
                executor=bash,
                description=(
                    f"Run one Bash command in your private git clone of the team repository (git and "
                    f"python3, no network, {BASH_TIMEOUT_SECONDS}-second limit). Crafting is not done "
                    "here: use act. Results include teammates' new team records."
                ),
            )
        )
        if self._knobs.skill_mode in ("index", "attach", "progressive"):
            tools.append(
                ScenarioMcpTool(
                    name="load_skill",
                    executor=load_skill,
                    description="Show one skill from the catalog by name (and any skill it depends on). Free.",
                )
            )
        return tools

    def _workspace_tools(self) -> list[ScenarioMcpTool]:
        """Serialize state mutation with logging, including concurrent tool calls."""

        public_inbox = self._public_inbox
        log_inbox = self._log_inbox
        with_inbox = self._with_inbox
        v3 = self._knobs.interaction_protocol == "workspace_action_v3"

        async def act(ctx: ToolContext, command: str) -> str:
            agent = resolve_agent_id(ctx=ctx)
            clock = self._virtual_clock()
            if clock is None or not self._knobs.craft_duration_s:
                return await act_now(agent=agent, command=command, timed=False)
            async with self._craft_locks[agent]:
                return await act_now(agent=agent, command=command, timed=True)

        async def act_now(agent: str, command: str, timed: bool) -> str:
            """Run one act; a timed craft returns only once its output has landed."""
            runtime = self._runtime
            requested_round = runtime.current_round if runtime else 0
            async with self._lock:
                if runtime and requested_round != runtime.current_round:
                    return "Round changed; use your new private card."
                if timed:
                    record, observation = self.world.execute_timed(agent=agent, command=command)
                else:
                    record, observation = self.world.execute(agent=agent, command=command)
                if v3 and record is not None and record.accepted and runtime is not None:
                    runtime.notify_workspace_changed()
                self._note_virtual_terminal(round_number=requested_round)
                virtual_time_s: float | None = None
                clock = self._virtual_clock()
                if clock is not None:
                    virtual_time_s = clock.round_elapsed_s()
                state = self.world.state
                pending: PendingCraft | None = None
                if record is not None:
                    pending = record.pending
                if (
                    record is not None
                    and pending is not None
                    and state is not None
                    and runtime is not None
                ):
                    await runtime.event_logger.log(
                        event=WorkspaceActionExecuted(
                            round_number=requested_round,
                            agent_id=agent,
                            command=record.command,
                            accepted=record.accepted,
                            version=state.version,
                            delta=record.delta,
                            depot=dict(state.depot),
                            consumed_from=record.consumed_from,
                            observation=observation,
                            virtual_time_s=virtual_time_s,
                        )
                    )
            if pending is not None and state is not None and clock is not None:
                assert virtual_time_s is not None
                return await land(
                    agent=agent,
                    state=state,
                    pending=pending,
                    clock=clock,
                    round_number=requested_round,
                    started_at_s=virtual_time_s,
                )
            async with self._lock:
                delivery = public_inbox(agent=agent)
                observation = with_inbox(observation=observation, delivery=delivery)
                state = self.world.state
                if record is not None and state is not None and runtime is not None:
                    await runtime.event_logger.log(
                        event=WorkspaceActionExecuted(
                            round_number=requested_round,
                            agent_id=agent,
                            command=record.command,
                            accepted=record.accepted,
                            version=state.version,
                            delta=record.delta,
                            depot=dict(state.depot),
                            consumed_from=record.consumed_from,
                            observation=observation,
                            virtual_time_s=virtual_time_s,
                        )
                    )
                if runtime is not None:
                    await log_inbox(
                        agent=agent,
                        carrier="act",
                        delivery=delivery,
                        round_number=requested_round,
                    )
                return observation

        async def land(
            agent: str,
            state: DepotState,
            pending: PendingCraft,
            clock: VirtualClock,
            round_number: int,
            started_at_s: float,
        ) -> str:
            """Keep the crafter busy for the craft's duration, then land its output."""
            await clock.occupy(agent_id=agent, duration_s=self._knobs.craft_duration_s)
            runtime = self.runtime
            async with self._lock:
                record = self.world.finish_craft(state=state, pending=pending)
                if record is None:
                    return (
                        f"The round ended before the craft of {pending.count} "
                        f"{pending.output} finished."
                    )
                runtime.notify_workspace_changed()
                self._note_virtual_terminal(round_number=round_number)
                await runtime.event_logger.log(
                    event=WorkspaceCraftCompleted(
                        round_number=round_number,
                        agent_id=agent,
                        command=record.command,
                        version=state.version,
                        delta=record.delta,
                        depot=dict(state.depot),
                        started_at_s=started_at_s,
                        virtual_time_s=clock.round_elapsed_s(),
                    )
                )
                observation = self.world.observe(agent=agent, action_result=record.observation)
                delivery = public_inbox(agent=agent)
                observation = with_inbox(observation=observation, delivery=delivery)
                await log_inbox(
                    agent=agent, carrier="act", delivery=delivery, round_number=round_number
                )
                return observation

        async def listen(ctx: ToolContext) -> str:
            agent = resolve_agent_id(ctx=ctx)
            if self._knobs.interaction_protocol != "workspace_action_v2":
                return "listen is unavailable under workspace interaction protocol v1."
            runtime = self.runtime
            requested_round = runtime.current_round
            async with self._lock:
                start = self.world.begin_listen(agent=agent)
                if start.record is None:
                    assert start.rejection is not None
                    return start.rejection

            timeout_task = asyncio.create_task(asyncio.sleep(self._knobs.listen_timeout_seconds))
            waiters: dict[asyncio.Task[Any], str] = {timeout_task: "timeout"}
            if self._knobs.comms_enabled:
                message_task = asyncio.create_task(
                    runtime.wait_for_unread_channel_messages(
                        agent_id=agent,
                        channel_id=CHANNEL,
                    )
                )
                waiters[message_task] = "new public message"
            done, pending = await asyncio.wait(waiters, return_when=asyncio.FIRST_COMPLETED)
            wake_reason = "timeout"
            for task, reason in waiters.items():
                if task in done and reason == "new public message":
                    wake_reason = reason
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

            async with self._lock:
                if requested_round != runtime.current_round:
                    return "Round changed; use your new private card."
                state = self.world.state
                if state is None:
                    return "Round closed."
                observation = self.world.observe(
                    agent=agent,
                    action_result=f"Listen completed: {wake_reason}.",
                )
                delivery = public_inbox(agent=agent)
                observation = with_inbox(observation=observation, delivery=delivery)
                await runtime.event_logger.log(
                    event=WorkspaceActionExecuted(
                        round_number=requested_round,
                        agent_id=agent,
                        command=start.record.command,
                        accepted=start.record.accepted,
                        version=state.version,
                        delta=start.record.delta,
                        depot=dict(state.depot),
                        consumed_from=start.record.consumed_from,
                        observation=observation,
                    )
                )
                await log_inbox(
                    agent=agent,
                    carrier="listen",
                    delivery=delivery,
                    round_number=requested_round,
                )
                return observation

        async def observe(ctx: ToolContext, note: str | None = None) -> str:
            _ = note
            agent = resolve_agent_id(ctx=ctx)
            if self.world.state is None:
                return "Round closed."
            return await self._deliver(agent=agent, carrier="observe", action_result="Observation.")

        async def wait(
            ctx: ToolContext, until: WaitUntil | None = None, deadline_s: float | None = None
        ) -> str:
            _ = until, deadline_s
            agent = resolve_agent_id(ctx=ctx)
            return (
                f"wait for {agent} reached the workspace server; the runner suspends this "
                "call before execution, so this reply means wait was issued alongside "
                "another tool or from an unsupported client. Call wait by itself."
            )

        async def wait_for_depot(
            ctx: ToolContext, until: DepotWaitUntil | None = None, deadline_s: float | None = None
        ) -> str:
            _ = until
            return await wait(ctx, deadline_s=deadline_s)

        async def wait_with_depot_items(
            ctx: ToolContext,
            until: DepotItemsWaitUntil | None = None,
            deadline_s: float | None = None,
        ) -> str:
            _ = until
            return await wait(ctx, deadline_s=deadline_s)

        async def silent_wait_with_depot_items(
            ctx: ToolContext,
            until: SilentDepotItemsWaitUntil | None = None,
            deadline_s: float | None = None,
        ) -> str:
            _ = until
            return await wait(ctx, deadline_s=deadline_s)

        async def wait_for_message(ctx: ToolContext, timeout_s: float | None = None) -> str:
            return await wait(ctx, deadline_s=timeout_s)

        async def finish(ctx: ToolContext, note: str | None = None) -> str:
            _ = note
            return await wait(ctx)

        act_description = (
            "Apply one exact crafting command to the shared depot. Costs one action; "
            "resources are finite; no get/deposit/withdraw. Results include current "
            "quantities, ordered deltas (when state observation is enabled) and unseen "
            "public messages."
        )
        if self._v3_without_messaging():
            act_description = (
                "Apply one exact crafting command to the shared depot. Costs one action; "
                "resources are finite; no get/deposit/withdraw. Results include current "
                "quantities and ordered deltas (when state observation is enabled)."
            )
        if self._knobs.uncraft_enabled:
            act_description += (
                " 'uncraft <exact crafting command>' reverses one earlier craft of that "
                "recipe: its output leaves the depot and its inputs return."
            )
        act_tool = ScenarioMcpTool(name="act", description=act_description, executor=act)
        finish_tool = ScenarioMcpTool(
            name="finish",
            description=(
                "Declare you have finished this round and stop participating until the "
                "next round. This does not certify team success. Must be the only call."
            ),
            executor=finish,
        )
        depot_items_note = ""
        silent_wait_executor: Callable[..., Any] = wait_for_depot
        wait_executor: Callable[..., Any] = wait
        if self._knobs.depot_wait:
            unlock_note = ""
            if self._knobs.recipe_reveal == "frontier":
                unlock_note = ", or as soon as any recipe unlocks"
            depot_items_note = (
                " Optional key depot_items ([item, ...]) holds once one of those items "
                "increases in the "
                f"depot after your last observation{unlock_note}."
            )
            silent_wait_executor = silent_wait_with_depot_items
            wait_executor = wait_with_depot_items
        if self._v3_without_messaging():
            return [
                act_tool,
                ScenarioMcpTool(
                    name="observe",
                    description=(
                        "Free. Return the current permitted depot observation and the ordered "
                        "deltas since your last observation."
                    ),
                    executor=observe,
                ),
                ScenarioMcpTool(
                    name="wait",
                    description=(
                        "Free. End your turn and suspend until a condition holds. until is an "
                        "object with optional key depot_at_least ({item: quantity}); the "
                        "quantities must all hold."
                        f"{depot_items_note} deadline_s optionally wakes you after that "
                        "many seconds. Lifecycle events always wake you. Must be the only tool "
                        "call in its response."
                    ),
                    executor=silent_wait_executor,
                ),
                finish_tool,
            ]
        if v3:
            return [
                act_tool,
                ScenarioMcpTool(
                    name="observe",
                    description=(
                        "Free. Return the current permitted depot observation, the ordered "
                        "deltas since your last observation, and unseen public messages."
                    ),
                    executor=observe,
                ),
                ScenarioMcpTool(
                    name="wait",
                    description=(
                        "Free. End your turn and suspend until a condition holds. until is an "
                        "object with optional keys any_new_public_message (defaults true) and "
                        "depot_at_least ({item: quantity}); keys are alternatives, quantities "
                        "must all hold."
                        f"{depot_items_note} deadline_s optionally wakes you after that many "
                        "seconds. Lifecycle events always wake you. Must be the only tool "
                        "call in its response."
                    ),
                    executor=wait_executor,
                ),
                ScenarioMcpTool(
                    name="wait_for_message",
                    description=(
                        "Suspend until an incoming message or lifecycle event. Optional timeout_s "
                        "wakes after that many seconds. Must be the only call."
                    ),
                    executor=wait_for_message,
                ),
                finish_tool,
            ]
        return [
            ScenarioMcpTool(
                name="act",
                description=(
                    "Apply one exact crafting command to the shared depot, or use 'depot' "
                    "to inspect, 'wait' to yield. All calls cost one action; resources are "
                    "finite; no get/deposit/withdraw. Results include current quantities "
                    "and ordered deltas only when state observation is enabled."
                ),
                executor=act,
            ),
            ScenarioMcpTool(
                name="listen",
                description=(
                    "Spend one workspace action waiting up to the configured bounded interval "
                    "for a new public message. Return the latest permitted depot observation "
                    "and every newly delivered public message. Use this only when your next "
                    "useful action depends on an update."
                ),
                executor=listen,
            ),
        ]
