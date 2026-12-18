"""Experimental factors for finite shared-workspace crafting."""

from typing import Literal

from pydantic import Field, model_validator

from glossogen.scenarios.base_knobs import BaseKnobs
from glossogen.team_workspace.harness_knobs import TeamHarnessKnobs


class SharedWorkspaceKnobs(BaseKnobs, TeamHarnessKnobs):
    """Control visibility and speech independently on identical generated tasks.

    ``crafter_count`` is the number of task cards the generator writes. Under
    ``card_view="private"`` each card is one agent's own briefing. Under
    ``card_view="pool"`` every agent gets the same briefing holding every target
    and every recipe, assigned to nobody, and ``pool_agent_count`` agents take part
    (``crafter_count`` when unset; 1 is the single-agent baseline).

    Action budgets are per card: ``actions_per_agent``, or, when
    ``actions_per_witness_step`` is set, that multiple of the task's witness length
    divided by the card count, rounded up. A private agent gets its card's budget. A
    pool splits the team total, per card times card count, as evenly as possible.
    ``shared_action_pool`` keeps that team total as one pool that any agent's
    attempt draws from, instead of fixed per-agent shares.

    ``team_token_limit`` caps the prompt plus completion tokens of every model
    response in a round, summed over the team. Crossing it ends the round with
    ``team_tokens_exhausted``.

    ``uncraft_enabled`` lets ``act`` reverse a craft: ``uncraft <exact craft command>``
    removes that recipe's output, returns its full inputs and costs one action.

    ``task_family="layered"`` reads ``crafter_count`` as the grid width W and
    ``steps_per_agent`` as the span L: work W*L, span L, parallelism W exactly.
    W may be 1, a pure chain. ``resource_slack_fraction`` adds that fraction of
    each raw item's exact need, rounded up; it is written for this family only.
    ``raw_ownership="private"`` gives each column its own raw items instead of one
    set every column shares (layered only).

    ``recipe_holders`` (``card_view="pool"`` only) gives each pool agent only part
    of the recipes: every recipe is dealt to that many of the agents, the hands as
    even as possible, while every agent still sees every target and the depot.
    Unset, every agent holds every recipe. Any agent may still run any recipe
    whose exact command it has, so the gap is one of knowledge, not permission.

    ``virtual_clock`` (``workspace_action_v3`` only) orders agents by simulated
    hosted-API latency instead of by when the inference server answered: each
    request costs ``virtual_base_latency_s`` plus its output tokens at
    ``virtual_output_tokens_per_second``, plus uncached input tokens at
    ``virtual_input_tokens_per_second`` when set. Wait deadlines count virtual
    seconds. ``virtual_round_seconds`` caps a round's virtual duration.
    ``craft_duration_s`` makes each accepted craft a tool call that lasts that
    many virtual seconds: its inputs leave the depot when it starts, its output
    lands when it ends, and the crafter is busy in between while teammates act.
    Uncraft stays instantaneous.

    ``recipe_reveal="frontier"`` (``card_view="pool"``, v3 only) makes a recipe
    usable and announced to every agent once each of its inputs has been in the
    depot: the briefing lists the recipes the initial depot can feed, and later
    ones appear in observations as they unlock. An unlock is never withdrawn.
    ``depot_view="nonzero"`` leaves items at zero out of the depot snapshot.
    ``depot_wait`` (v3, visible state) offers ``wait(until={"depot_items": [...]})``,
    which resumes once one of those items increases after the agent's last
    observation of the depot, or a recipe unlocks.

    ``team_feed`` and ``oracle_plan`` are oracle communication. ``team_feed`` (v3,
    visible state) lists, in each observation, which teammate started, finished,
    made or undid which craft since the agent last observed, and who is making
    each in-progress craft. ``oracle_plan`` (``card_view="pool"``) appends to each
    agent's briefing its share of a highest-level-first list schedule of the
    task's witness; a single agent gets no plan.
    """

    crafter_count: int = Field(default=3, ge=1, le=12)
    task_family: Literal["chain", "fork_join", "random_dag", "layered", "mixed"] = "mixed"
    steps_per_agent: int = Field(default=2, ge=1, le=20)
    quantity_scale: int = Field(default=2, ge=1, le=20)
    resource_slack: int = Field(default=0, ge=0, le=100)
    resource_slack_fraction: float = Field(default=0.0, ge=0, le=1)
    dag_depth: int | None = Field(default=None, ge=2, le=12)
    dag_max_fan_in: int = Field(default=3, ge=1, le=12)
    dag_branching_factor: int = Field(default=3, ge=1, le=12)
    dag_cross_edge_density: float = Field(default=0.25, ge=0, le=1)
    dag_overlap_probability: float = Field(default=0.5, ge=0, le=1)
    dag_bottleneck_position: Literal["random", "early", "middle", "late"] = "random"
    dag_raw_material_count: int | None = Field(default=None, ge=1, le=3)
    dag_max_raw_inputs: int = Field(default=3, ge=1, le=3)
    raw_ownership: Literal["shared", "private"] = "shared"
    actions_per_agent: int = Field(default=40, ge=1)
    actions_per_witness_step: float | None = Field(default=None, gt=0)
    shared_action_pool: bool = False
    team_token_limit: int | None = Field(default=None, gt=0)
    card_view: Literal["private", "pool"] = "private"
    recipe_holders: int | None = Field(default=None, ge=1, le=12)
    pool_agent_count: int | None = Field(default=None, ge=1, le=12)
    state_visible: bool = True
    comms_enabled: bool = True
    round_time_budget_seconds: int = 800
    seed: int = 42
    task_manifest: str | None = None
    prompt_variant: Literal["mechanics_v1", "resource_v2", "inference_v2"] = "mechanics_v1"
    interaction_protocol: Literal[
        "workspace_action_v1", "workspace_action_v2", "workspace_action_v3"
    ] = "workspace_action_v1"
    listen_timeout_seconds: float = Field(default=5.0, gt=0, le=30)
    wait_deadline_seconds: float | None = Field(default=None, gt=0)
    uncraft_enabled: bool = False
    virtual_clock: bool = False
    virtual_base_latency_s: float = Field(default=1.0, ge=0, le=600)
    virtual_output_tokens_per_second: float = Field(default=50.0, gt=0)
    virtual_input_tokens_per_second: float | None = Field(default=None, gt=0)
    virtual_round_seconds: float | None = Field(default=None, gt=0)
    craft_duration_s: float = Field(default=0.0, ge=0, le=3600)
    recipe_reveal: Literal["full", "frontier"] = "full"
    depot_view: Literal["full", "nonzero"] = "full"
    depot_wait: bool = False
    team_feed: bool = False
    oracle_plan: bool = False

    @model_validator(mode="after")
    def validate_experiment(self) -> "SharedWorkspaceKnobs":
        """Reject impossible dimensions and accidental free communication."""
        if self.team_harness:
            if self.interaction_protocol != "workspace_action_v3":
                raise ValueError("team_harness needs interaction_protocol=workspace_action_v3")
            if self.oracle != "off":
                raise ValueError("textcraft's oracle is oracle_plan; leave oracle=off")
            if self.team_records != "shared":
                raise ValueError(
                    "textcraft keeps team records shared; team_records=private is env_bridge only"
                )
            errors = self.harness_errors(
                agent_count=self.agent_count, comms_enabled=self.comms_enabled
            )
            if errors:
                raise ValueError("; ".join(errors))
        if self.task_family != "layered" and self.crafter_count < 2:
            raise ValueError("only the layered family allows a single card")
        if self.task_family != "layered" and self.resource_slack_fraction:
            raise ValueError("resource_slack_fraction is written for task_family=layered")
        if self.task_family in ("fork_join", "mixed") and self.crafter_count < 3:
            raise ValueError("fork_join/mixed requires at least three crafters")
        if self.task_family == "random_dag":
            if self.crafter_count > 5:
                raise ValueError("random_dag supports at most five crafters")
            if self.dag_depth is not None and self.dag_depth > self.crafter_count:
                raise ValueError("dag_depth cannot exceed crafter_count")
        if self.round_count < 1 or self.max_round_duration_seconds <= 0:
            raise ValueError("round count and duration must be positive")
        if self.round_time_budget_seconds < -1:
            raise ValueError("budget must be -1 (unlimited) or nonnegative")
        if self.comms_enabled and self.round_time_budget_seconds == 0:
            raise ValueError("use comms_enabled=false for zero language budget")
        if self.postmortem_enabled:
            raise ValueError("this experiment has no unmetered debrief")
        if self.uncraft_enabled and self.interaction_protocol != "workspace_action_v3":
            raise ValueError(
                "uncraft_enabled is written for interaction_protocol=workspace_action_v3"
            )
        if self.virtual_clock and self.interaction_protocol != "workspace_action_v3":
            raise ValueError(
                "virtual_clock is written for interaction_protocol=workspace_action_v3"
            )
        if self.virtual_round_seconds is not None and not self.virtual_clock:
            raise ValueError("virtual_round_seconds applies only with virtual_clock=true")
        if self.craft_duration_s and not self.virtual_clock:
            raise ValueError("craft_duration_s applies only with virtual_clock=true")
        if self.task_family != "layered" and self.raw_ownership != "shared":
            raise ValueError("raw_ownership is written for task_family=layered")
        if self.card_view == "private" and self.pool_agent_count is not None:
            raise ValueError("pool_agent_count applies only to card_view=pool")
        if self.card_view == "pool":
            if self.prompt_variant != "resource_v2":
                raise ValueError("card_view=pool is written for prompt_variant=resource_v2")
        if self.recipe_holders is not None:
            if self.card_view != "pool":
                raise ValueError("recipe_holders applies only to card_view=pool")
            if self.recipe_holders > self.agent_count:
                raise ValueError("recipe_holders cannot exceed the number of agents")
        if self.recipe_reveal == "frontier":
            if self.card_view != "pool" or self.interaction_protocol != "workspace_action_v3":
                raise ValueError(
                    "recipe_reveal=frontier is written for card_view=pool with workspace_action_v3"
                )
            if self.recipe_holders is not None:
                raise ValueError(
                    "recipe_reveal=frontier announces recipes to everyone; unset recipe_holders"
                )
            if not self.state_visible:
                raise ValueError("recipe_reveal=frontier announces unlocks in observations")
        if self.depot_wait:
            if self.interaction_protocol != "workspace_action_v3":
                raise ValueError(
                    "depot_wait is written for interaction_protocol=workspace_action_v3"
                )
            if not self.state_visible:
                raise ValueError("depot_wait reads the agent's depot observations")
        if self.team_feed:
            if self.interaction_protocol != "workspace_action_v3":
                raise ValueError(
                    "team_feed is written for interaction_protocol=workspace_action_v3"
                )
            if not self.state_visible:
                raise ValueError("team_feed travels in depot observations")
        if self.oracle_plan and self.card_view != "pool":
            raise ValueError("oracle_plan applies only to card_view=pool")
        if self.agent_count == 1 and self.comms_enabled:
            raise ValueError("a single agent has no one to broadcast to; comms_enabled=false")
        return self

    @property
    def agent_count(self) -> int:
        """How many agents take part: one per card, or the pool's own count."""
        if self.card_view == "pool" and self.pool_agent_count is not None:
            return self.pool_agent_count
        return self.crafter_count
