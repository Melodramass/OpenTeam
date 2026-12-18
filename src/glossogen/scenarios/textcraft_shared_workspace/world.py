"""Round lifecycle and communication/action budgets around the shared depot."""

import math
from typing import NamedTuple

from glossogen.engine.round_world import RoundWorld
from glossogen.engine.team_declaration import NoDebrief, RoleSpec, TaskChannel, TeamSpec
from glossogen.scenarios.textcraft_shared_workspace.knobs import SharedWorkspaceKnobs
from glossogen.scenarios.textcraft_shared_workspace.state import (
    DepotState,
    PendingCraft,
    Transition,
)
from glossogen.scenarios.textcraft_shared_workspace.tasks import WorkspaceTask

CHANNEL = "workspace"
TEAM = "workspace"


def card_ids(crafter_count: int) -> list[str]:
    """Task card ids, which are also the agents of a private-card run."""
    return [f"crafter_{i + 1}" for i in range(crafter_count)]


def seat_ids(agent_count: int) -> list[str]:
    """The agents that take part, ``crafter_1`` onward."""
    return [f"crafter_{i + 1}" for i in range(agent_count)]


def seat_role_name(seat: str) -> str:
    """Display name of an agent."""
    return seat.replace("crafter_", "Crafter ")


class ListenStart(NamedTuple):
    """The reserved action and any admission failure for one listen call."""

    record: Transition | None
    rejection: str | None


PSEUDO_COMMANDS = ("depot", "wait")
"""Non-crafting ``act`` commands; v3 replaces them with ``observe`` and ``wait`` tools."""


def workspace_tool_names(interaction_protocol: str, comms_enabled: bool) -> tuple[str, ...]:
    """The scenario tools each protocol version exposes.

    v2 adds bounded ``listen``. v3 replaces ``send_message`` with the receipt-
    carrying ``send``, adds a free ``observe``, and exposes ``wait`` for the
    runner to intercept. A v3 condition without messaging offers neither ``send``
    nor ``wait_for_message``.
    """
    if interaction_protocol == "workspace_action_v3":
        if not comms_enabled:
            return ("act", "observe", "wait", "finish")
        return ("send", "act", "observe", "wait", "wait_for_message", "finish")
    if interaction_protocol == "workspace_action_v2":
        return ("send_message", "act", "listen")
    return ("send_message", "act")


def harness_tool_names(knobs: SharedWorkspaceKnobs) -> tuple[str, ...]:
    """Tools the team harness adds: a sandboxed shell, and load_skill when skills are disclosed progressively."""
    if not knobs.team_harness:
        return ()
    if knobs.skill_mode in ("index", "attach", "progressive"):
        return ("bash", "load_skill")
    return ("bash",)


def is_pseudo_command(command: str) -> bool:
    """True for ``depot``, ``wait`` and ``think:`` commands, which move no resources."""
    stripped = command.strip()
    return stripped in PSEUDO_COMMANDS or stripped.startswith("think:")


def workspace_teams(
    seats: list[str], interaction_protocol: str, comms_enabled: bool, harness_tools: tuple[str, ...]
) -> tuple[TeamSpec, ...]:
    """One broadcast channel; no direct messages or free debrief."""
    return (
        TeamSpec(
            team_id=TEAM,
            task=TaskChannel(
                channel_id=CHANNEL, name="workspace broadcast", display_name="workspace broadcast"
            ),
            debrief=NoDebrief(),
            roles=tuple(
                RoleSpec(
                    agent_id=seat,
                    role_name=seat_role_name(seat=seat),
                    system_template="crafter_system.jinja",
                    tool_names=workspace_tool_names(
                        interaction_protocol=interaction_protocol, comms_enabled=comms_enabled
                    )
                    + harness_tools,
                    joins_debrief=False,
                    starts_as_member=True,
                )
                for seat in seats
            ),
        ),
    )


class SharedWorkspaceWorld(RoundWorld):
    """Finite resources; speech metering never pays for hidden state inspection."""

    def __init__(self, knobs: SharedWorkspaceKnobs) -> None:
        self.seats = seat_ids(agent_count=knobs.agent_count)
        super().__init__(
            team_specs=workspace_teams(
                seats=self.seats,
                interaction_protocol=knobs.interaction_protocol,
                comms_enabled=knobs.comms_enabled,
                harness_tools=harness_tool_names(knobs=knobs),
            ),
            round_budget_thresholds=(),
            postmortem_channel_ids=frozenset(),
            postmortem_globally_disabled=True,
        )
        self.knobs = knobs
        self.state: DepotState | None = None
        self.actions: dict[str, int] = {}
        self.allowances: dict[str, int] = {}
        self.tokens_used = 0
        self.closed = True
        self.virtual_timed_out = False

    def action_allowances(self, task: WorkspaceTask) -> dict[str, int]:
        """Workspace action attempts each agent gets for ``task``.

        The budget is per card. A private agent holds one card. A pool splits the
        team total, per card times card count, as evenly as possible, earlier
        seats taking the remainder.
        """
        per_card = self.knobs.actions_per_agent
        factor = self.knobs.actions_per_witness_step
        if factor is not None:
            per_card = math.ceil(factor * len(task.witness) / len(task.cards))
        if self.knobs.card_view == "private":
            return dict.fromkeys(self.seats, per_card)
        share, remainder = divmod(per_card * len(task.cards), len(self.seats))
        allowances: dict[str, int] = {}
        for index, seat in enumerate(self.seats):
            allowances[seat] = share
            if index < remainder:
                allowances[seat] = share + 1
        return allowances

    def start(self, task: WorkspaceTask) -> None:
        """Clear resources, observation cursors, and budgets at the round boundary."""
        self.begin_round()
        self.state = DepotState(
            task=task,
            seats=self.seats,
            track_dependencies=self.knobs.card_view == "private",
            uncraft_enabled=self.knobs.uncraft_enabled,
            recipe_reveal=self.knobs.recipe_reveal,
            depot_view=self.knobs.depot_view,
            team_feed=self.knobs.team_feed,
        )
        self.actions = dict.fromkeys(self.seats, 0)
        self.allowances = self.action_allowances(task=task)
        self.tokens_used = 0
        self.closed = False
        self.virtual_timed_out = False

    def actions_left(self, agent: str) -> int:
        """Attempts ``agent`` may still make: its own allowance, or the team's pool."""
        if self.knobs.shared_action_pool:
            return sum(self.allowances.values()) - sum(self.actions.values())
        return self.allowances[agent] - self.actions[agent]

    def record_model_usage(self, tokens: int) -> None:
        """Charge one model response's prompt and completion tokens to the open round."""
        if self.closed or self.state is None:
            return
        self.tokens_used += tokens

    @property
    def tokens_exhausted(self) -> bool:
        """True once the team has spent more than ``team_token_limit`` this round."""
        limit = self.knobs.team_token_limit
        return limit is not None and self.tokens_used > limit

    @property
    def budget_exceeded(self) -> bool:
        """Exact-cap usage is allowed; crossing it makes the round unaffordable."""
        cap = self.knobs.round_time_budget_seconds
        return cap >= 0 and self.characters_used(TEAM) > cap

    @property
    def terminal_trigger(self) -> str | None:
        """The tool and clock consult the same terminal rule."""
        if self.state is None:
            return None
        if self.budget_exceeded:
            return "budget_exhausted"
        if self.state.solved:
            return "all_private_targets_satisfied"
        if not self.state.in_progress and all(
            self.actions_left(agent=seat) <= 0 for seat in self.actions
        ):
            # A started craft still lands, so spent actions end the round after it.
            return "actions_exhausted"
        if self.tokens_exhausted:
            return "team_tokens_exhausted"
        if self.virtual_timed_out:
            return "virtual_round_timeout"
        return None

    def execute(self, agent: str, command: str) -> tuple[Transition | None, str]:
        """All attempts, including polling/reasoning, consume a bounded action."""
        return self._execute(agent=agent, command=command, timed=False)

    def execute_timed(self, agent: str, command: str) -> tuple[Transition | None, str]:
        """Like ``execute``, but an accepted craft only starts; see ``finish_craft``."""
        return self._execute(agent=agent, command=command, timed=True)

    def _execute(self, agent: str, command: str, timed: bool) -> tuple[Transition | None, str]:
        """Charge one action and run ``command``, starting rather than finishing a timed craft."""
        if self.closed or self.state is None or self.terminal_trigger is not None:
            return None, "Round closed."
        if agent not in self.actions:
            return None, "Unknown crafter."
        if self.actions_left(agent=agent) <= 0:
            return None, "No actions remaining."
        if self.knobs.interaction_protocol == "workspace_action_v3" and is_pseudo_command(command):
            return None, (
                "act only accepts crafting commands in this protocol. "
                "Use observe() to inspect the depot and wait() to pause; neither costs an action."
            )
        self.actions[agent] += 1
        if timed:
            record = self.state.start(agent_id=agent, command=command)
        else:
            record = self.state.step(agent_id=agent, command=command)
        return record, self.observe(agent=agent, action_result=record.observation)

    def finish_craft(self, state: DepotState, pending: PendingCraft) -> Transition | None:
        """Land a craft started on ``state``; None once that round's depot is gone."""
        if self.state is not state or self.closed:
            return None
        return state.finish(pending=pending)

    def begin_listen(self, agent: str) -> ListenStart:
        """Reserve one action without taking a depot snapshot before the wait."""
        if self.closed or self.state is None or self.terminal_trigger is not None:
            return ListenStart(record=None, rejection="Round closed.")
        if agent not in self.actions:
            return ListenStart(record=None, rejection="Unknown crafter.")
        if self.actions_left(agent=agent) <= 0:
            return ListenStart(record=None, rejection="No actions remaining.")
        self.actions[agent] += 1
        return ListenStart(
            record=Transition(command="listen", accepted=True, observation="No resources changed."),
            rejection=None,
        )

    def observe(self, agent: str, action_result: str) -> str:
        """Build the condition-permitted observation after an action or listen."""
        if self.state is None:
            return "Round closed."
        view = self.state.observe(agent, self.knobs.state_visible)
        left = self.actions_left(agent=agent)
        scope = "Actions"
        if self.knobs.shared_action_pool:
            scope = "Team actions"
        cap = self.knobs.round_time_budget_seconds
        budget = "unlimited" if cap == -1 else str(max(0, cap - self.characters_used(TEAM)))
        observation = (
            f"{action_result}\n{view}\n{scope} remaining: {left}. "
            f"Broadcast characters remaining: {budget}."
        )
        if self.knobs.interaction_protocol in ("workspace_action_v2", "workspace_action_v3"):
            status = self.terminal_trigger
            if status is None:
                status = "closed" if self.closed else "active"
            observation += f"\nRound status: {status}."
        return observation
