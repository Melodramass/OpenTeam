"""Frontier recipe unlocking, depot-items waits and the nonzero depot view.

Most tests call the tools directly, as the MCP server registers them, and park
waits on the runtime's registry the way the runner does, so the order of acts
and waits is the test's, not the scheduler's. One test runs the real runner on
the virtual clock to check when a woken agent acts again.
"""

import asyncio
import inspect
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import TypeAdapter, ValidationError
from pydantic_ai.messages import ToolCallPart

from glossogen.llm.token_counter import TokenCounter
from glossogen.runners.wait_suspension import parse_wait_arguments
from glossogen.runtime.agent_session import AgentSession
from glossogen.runtime.mcp_tools import register_tools
from glossogen.runtime.scenario_mcp_tool import calling_agent_id
from glossogen.runtime.scenario_world import WorldContext
from glossogen.runtime.simulation_state import SimulationRuntime
from glossogen.runtime.wait_registry import RegisteredWait
from glossogen.scenarios.textcraft_shared_workspace.scenario import (
    TextcraftSharedWorkspaceScenario,
)
from glossogen.scenarios.textcraft_shared_workspace.state import DepotState
from glossogen.scenarios.textcraft_shared_workspace.tasks import WorkspaceTask, generate_task
from glossogen.testing.scenario_runtime import (
    assert_no_agent_crashed,
    assert_round_loop_completed,
    build_scenario,
)
from glossogen.testing.scripted_agent import ScriptedTurn, ToolTurn
from glossogen.testing.simulation_harness import never_times_out, run_simulation

TWO_BY_TWO: dict[str, Any] = {
    "round_count": 1,
    "crafter_count": 2,
    "steps_per_agent": 2,
    "pool_agent_count": 2,
    "dag_cross_edge_density": 0.0,
    "resource_slack_fraction": 0.0,
    "comms_enabled": False,
}


class RecordingMcp:
    """Collects tool functions the way FastMCP registers them."""

    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def tool(self, name: str, description: str) -> Any:
        _ = description

        def register(fn: Any) -> Any:
            self.tools[name] = fn
            return fn

        return register


class RecordingLogger:
    """Keeps logged events in memory."""

    def __init__(self) -> None:
        self.events: list[Any] = []

    async def log(self, event: Any) -> None:
        self.events.append(event)


class WordCounter(TokenCounter):
    """Counts words, so no provider is contacted."""

    async def _count_impl(self, text: str) -> int:
        return len(text.split())


def local_token_counter(provider: str, model: str) -> TokenCounter:
    """Stand in for the provider-backed counter."""
    _ = provider, model
    return WordCounter()


class Wired:
    """A started round with its MCP tools registered."""

    def __init__(
        self,
        scenario: TextcraftSharedWorkspaceScenario,
        runtime: SimulationRuntime,
        tools: dict[str, Any],
    ) -> None:
        self.scenario = scenario
        self.runtime = runtime
        self.tools = tools

    @property
    def task(self) -> WorkspaceTask:
        return self.scenario._tasks[0]  # pyright: ignore[reportPrivateUsage]

    async def call(self, agent_id: str, tool_name: str, **arguments: Any) -> Any:
        token = calling_agent_id.set(agent_id)
        try:
            ctx = SimpleNamespace(request_context=SimpleNamespace(request=None))
            return await self.tools[tool_name](ctx=ctx, **arguments)
        finally:
            calling_agent_id.reset(token)

    def park(self, agent_id: str, until: dict[str, Any]) -> RegisteredWait:
        """Register a wait the way the runner does after parsing a ``wait`` call."""
        return self.runtime.wait_registry.register(
            agent_id=agent_id,
            round_id=self.runtime.current_round,
            condition=self.scenario.parse_wait_until(agent_id=agent_id, until=until),
            deadline_s=None,
            implicit=False,
        )

    def layer(self, index: int) -> list[str]:
        """The witness commands of one layer, in column order."""
        width = len(self.task.cards)
        return [command for _, command in self.task.witness[index * width : (index + 1) * width]]


async def wire(monkeypatch: pytest.MonkeyPatch, overrides: dict[str, Any]) -> Wired:
    monkeypatch.setattr(
        "glossogen.runtime.simulation_state.create_token_counter", local_token_counter
    )
    scenario = build_scenario(
        scenario_name="textcraft_shared_workspace",
        preset_name="knobs_layered_pool",
        overrides={**TWO_BY_TWO, **overrides},
    )
    assert isinstance(scenario, TextcraftSharedWorkspaceScenario)
    agents = scenario.get_agents("test", "self-hosted")
    sessions = {agent.agent_id: AgentSession(agent_id=agent.agent_id) for agent in agents}
    logger = RecordingLogger()
    runtime = SimulationRuntime(
        scenario=scenario,
        channels=scenario.get_channels(),
        event_logger=logger,  # type: ignore[arg-type]
        agent_sessions=sessions,
        agent_tool_allowlists={agent.agent_id: frozenset(agent.tool_names) for agent in agents},
        world_context=WorldContext(
            agent_sessions=sessions, event_logger=logger  # type: ignore[arg-type]
        ),
        agent_configs=agents,
        simulation_start_time=datetime.now(tz=UTC),
    )
    scenario.bind_runtime(runtime=runtime)
    await scenario.on_round_advanced(round_number=1)
    mcp = RecordingMcp()
    register_tools(mcp=mcp, runtime=runtime)  # type: ignore[arg-type]
    return Wired(scenario=scenario, runtime=runtime, tools=mcp.tools)


def output_of(command: str) -> str:
    """The item a ``craft N item using ...`` command makes."""
    return command.split()[2]


async def test_frontier_briefing_lists_only_the_first_layer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = await wire(monkeypatch=monkeypatch, overrides={"recipe_reveal": "frontier"})
    briefing = wired.scenario.get_injection(round_number=1, agent_id="crafter_1")
    assert "UNLOCKED RECIPES (2 of 4" in briefing
    for command in wired.layer(index=0):
        assert command in briefing
    for command in wired.layer(index=1):
        assert command not in briefing
    system = wired.scenario.get_agents("test", "self-hosted")[0].system_prompt
    assert "RECIPE UNLOCKING" in system


async def test_frontier_recipes_unlock_for_everyone_when_their_inputs_land(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = await wire(monkeypatch=monkeypatch, overrides={"recipe_reveal": "frontier"})
    first, _ = wired.layer(index=0)
    later = next(command for command in wired.layer(index=1) if output_of(first) in command)
    refused = await wired.call("crafter_1", "act", command=later)
    assert refused.startswith("Invalid command.")
    await wired.call("crafter_1", "act", command=first)
    seen = await wired.call("crafter_2", "observe")
    assert "Recipes unlocked since your last observation:" in seen
    assert later in seen
    assert "Recipes unlocked" not in await wired.call("crafter_2", "observe")
    crafted = await wired.call("crafter_2", "act", command=later)
    assert crafted.startswith("Crafted")


async def test_an_unlock_survives_an_uncraft_of_its_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = await wire(
        monkeypatch=monkeypatch,
        overrides={"recipe_reveal": "frontier", "uncraft_enabled": True},
    )
    first, _ = wired.layer(index=0)
    later = next(command for command in wired.layer(index=1) if output_of(first) in command)
    await wired.call("crafter_1", "act", command=first)
    await wired.call("crafter_1", "act", command=f"uncraft {first}")
    state = wired.scenario.world.state
    assert state is not None
    assert later in state.unlocked


async def test_full_reveal_never_announces_unlocks(monkeypatch: pytest.MonkeyPatch) -> None:
    wired = await wire(monkeypatch=monkeypatch, overrides={})
    first, _ = wired.layer(index=0)
    seen = await wired.call("crafter_1", "act", command=first)
    assert "Recipes unlocked" not in seen
    briefing = wired.scenario.get_injection(round_number=1, agent_id="crafter_1")
    assert "ALL RECIPES" in briefing


# One unit of each column's own raw item, so the first craft depletes it.
DEPLETING: dict[str, Any] = {"quantity_scale": 1, "raw_ownership": "private"}


async def test_nonzero_view_leaves_out_depleted_items(monkeypatch: pytest.MonkeyPatch) -> None:
    wired = await wire(monkeypatch=monkeypatch, overrides={**DEPLETING, "depot_view": "nonzero"})
    first, _ = wired.layer(index=0)
    seen = await wired.call("crafter_1", "act", command=first)
    snapshot = seen.split("\n")[1]
    assert "unlisted items are 0" in snapshot
    assert "=0" not in snapshot


async def test_full_view_keeps_zeros(monkeypatch: pytest.MonkeyPatch) -> None:
    wired = await wire(monkeypatch=monkeypatch, overrides=DEPLETING)
    first, _ = wired.layer(index=0)
    seen = await wired.call("crafter_1", "act", command=first)
    snapshot = seen.split("\n")[1]
    assert snapshot.startswith("Depot now (v1): ")
    assert "=0" in snapshot


def test_frontier_unlocks_follow_the_witness_with_private_raws() -> None:
    task = generate_task(
        seed=7,
        family="layered",
        crafter_count=6,
        steps_per_agent=3,
        quantity_scale=2,
        dag_cross_edge_density=0.5,
        dag_max_fan_in=2,
        dag_raw_material_count=1,
        raw_ownership="private",
    )
    state = DepotState(
        task=task,
        seats=["crafter_1"],
        track_dependencies=False,
        uncraft_enabled=False,
        recipe_reveal="frontier",
        depot_view="full",
        team_feed=False,
    )
    assert len(state.unlocked) == 6
    for _, command in task.witness:
        assert command in state.unlocked
        assert state.step(agent_id="crafter_1", command=command).accepted
    assert state.solved
    assert len(state.unlocked) == 18


@pytest.mark.parametrize(
    "overrides",
    [
        {"recipe_reveal": "frontier", "card_view": "private", "pool_agent_count": None},
        {"recipe_reveal": "frontier", "interaction_protocol": "workspace_action_v2"},
        {"recipe_reveal": "frontier", "recipe_holders": 1},
        {"recipe_reveal": "frontier", "state_visible": False},
    ],
)
def test_frontier_needs_a_v3_pool_with_visible_state_and_every_recipe(
    overrides: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        build_scenario(
            scenario_name="textcraft_shared_workspace",
            preset_name="knobs_layered_pool",
            overrides={**TWO_BY_TWO, **overrides},
        )


async def test_a_depot_items_wait_resumes_when_a_watched_item_lands(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = await wire(monkeypatch=monkeypatch, overrides={"depot_wait": True})
    first, second = wired.layer(index=0)
    await wired.call("crafter_2", "observe")
    parked = wired.park(agent_id="crafter_2", until={"depot_items": [output_of(first)]})
    assert not parked.resumed
    await wired.call("crafter_1", "act", command=second)
    assert not parked.resumed
    await wired.call("crafter_1", "act", command=first)
    assert parked.resumed
    woke = await wired.scenario.deliver_wake_context(
        agent_id="crafter_2", wake_reasons=["workspace_condition"]
    )
    assert woke is not None
    assert woke.startswith(f"Woke: workspace_condition ({output_of(first)} increased).")


async def test_a_depot_items_wait_resumes_at_once_on_an_increase_not_yet_seen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = await wire(monkeypatch=monkeypatch, overrides={"depot_wait": True})
    first, _ = wired.layer(index=0)
    await wired.call("crafter_2", "observe")
    await wired.call("crafter_1", "act", command=first)
    assert wired.park(agent_id="crafter_2", until={"depot_items": [output_of(first)]}).resumed
    # Once observed, the same increase no longer satisfies a new wait.
    await wired.call("crafter_2", "observe")
    again = wired.park(agent_id="crafter_2", until={"depot_items": [output_of(first)]})
    assert not again.resumed
    wired.runtime.wait_registry.cancel(agent_id="crafter_2")


async def test_a_depot_items_wait_resumes_when_a_recipe_unlocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = await wire(
        monkeypatch=monkeypatch, overrides={"depot_wait": True, "recipe_reveal": "frontier"}
    )
    first, second = wired.layer(index=0)
    later = next(command for command in wired.layer(index=1) if output_of(first) in command)
    await wired.call("crafter_2", "observe")
    parked = wired.park(agent_id="crafter_2", until={"depot_items": [output_of(second)]})
    await wired.call("crafter_1", "act", command=first)
    assert parked.resumed
    woke = await wired.scenario.deliver_wake_context(
        agent_id="crafter_2", wake_reasons=["workspace_condition"]
    )
    assert woke is not None
    assert "(a recipe unlocked)" in woke
    assert later in woke


async def test_a_depot_items_wait_ignores_decreases_and_unwatched_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = await wire(
        monkeypatch=monkeypatch, overrides={"depot_wait": True, "uncraft_enabled": True}
    )
    first, second = wired.layer(index=0)
    await wired.call("crafter_1", "act", command=first)
    await wired.call("crafter_2", "observe")
    parked = wired.park(agent_id="crafter_2", until={"depot_items": [output_of(first)]})
    await wired.call("crafter_1", "act", command=f"uncraft {first}")
    await wired.call("crafter_1", "act", command=second)
    assert not parked.resumed
    wired.runtime.wait_registry.cancel(agent_id="crafter_2")


async def test_depot_items_and_depot_at_least_are_alternatives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = await wire(monkeypatch=monkeypatch, overrides={"depot_wait": True})
    first, second = wired.layer(index=0)
    await wired.call("crafter_2", "observe")
    parked = wired.park(
        agent_id="crafter_2",
        until={"depot_items": [output_of(first)], "depot_at_least": {output_of(second): 1}},
    )
    await wired.call("crafter_1", "act", command=second)
    assert parked.resumed


@pytest.mark.parametrize(
    ("overrides", "until", "message"),
    [
        ({}, {"depot_items": ["x"]}, "unknown until keys"),
        ({"depot_wait": True}, {"depot_items": []}, "depot_items"),
        ({"depot_wait": True}, {"depot_items": "x"}, "depot_items"),
        ({"depot_wait": True}, {"depot_items": [1]}, "depot_items"),
        ({"depot_wait": True}, {"depot_items": None}, "depot_items"),
    ],
)
async def test_depot_items_needs_the_knob_and_a_list_of_names(
    monkeypatch: pytest.MonkeyPatch, overrides: dict[str, Any], until: dict[str, Any], message: str
) -> None:
    wired = await wire(monkeypatch=monkeypatch, overrides=overrides)
    with pytest.raises(ValueError, match=message):
        wired.scenario.parse_wait_until(agent_id="crafter_1", until=until)


@pytest.mark.parametrize(
    "overrides",
    [
        {"depot_wait": True, "interaction_protocol": "workspace_action_v2"},
        {"depot_wait": True, "state_visible": False},
    ],
)
def test_depot_wait_needs_v3_and_visible_state(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        build_scenario(
            scenario_name="textcraft_shared_workspace",
            preset_name="knobs_layered_pool",
            overrides={**TWO_BY_TWO, **overrides},
        )


def test_the_runner_hands_depot_items_to_the_scenario() -> None:
    part = ToolCallPart(tool_name="wait", args={"until": {"depot_items": ["a", "b"]}})
    until = parse_wait_arguments(part=part).until
    assert until == {"any_new_public_message": True, "depot_items": ["a", "b"]}


@pytest.mark.parametrize("comms_enabled", [True, False])
@pytest.mark.parametrize("depot_wait", [True, False])
def test_depot_items_is_advertised_only_under_the_knob(
    comms_enabled: bool, depot_wait: bool
) -> None:
    overrides: dict[str, Any] = {
        **TWO_BY_TWO,
        "comms_enabled": comms_enabled,
        "depot_wait": depot_wait,
    }
    scenario = build_scenario(
        scenario_name="textcraft_shared_workspace",
        preset_name="knobs_layered_pool",
        overrides=overrides,
    )
    tools = {tool.name: tool for tool in scenario.get_mcp_tools()}
    annotation = inspect.signature(tools["wait"].executor).parameters["until"].annotation
    schema = TypeAdapter(annotation).json_schema()
    assert ("depot_items" in json.dumps(schema)) is depot_wait
    assert ("depot_items" in tools["wait"].description) is depot_wait
    system = scenario.get_agents("test", "self-hosted")[0].system_prompt
    assert ('"depot_items"' in system) is depot_wait


async def test_a_woken_agent_acts_at_the_virtual_instant_the_watched_craft_landed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = build_scenario(
        scenario_name="textcraft_shared_workspace",
        preset_name="knobs_layered_pool",
        overrides={
            **TWO_BY_TWO,
            "depot_wait": True,
            "recipe_reveal": "frontier",
            "virtual_clock": True,
            "virtual_output_tokens_per_second": 10.0,
            "craft_duration_s": 20.0,
        },
    )
    assert isinstance(scenario, TextcraftSharedWorkspaceScenario)
    task = scenario._tasks[0]  # pyright: ignore[reportPrivateUsage]
    first = task.witness[0][1]
    later = next(command for _, command in task.witness[2:] if output_of(first) in command.split())
    scripts: dict[str, list[ScriptedTurn]] = {
        "crafter_1": [
            ToolTurn(tool_name="act", args={"command": first}),
            ToolTurn(tool_name="finish", args={}),
        ],
        "crafter_2": [
            # Take the briefing first; a queued one would wake the wait at once.
            ToolTurn(tool_name="read_notifications", args={}),
            ToolTurn(tool_name="wait", args={"until": {"depot_items": [output_of(first)]}}),
            ToolTurn(tool_name="act", args={"command": later}),
            ToolTurn(tool_name="finish", args={}),
        ],
    }
    async with asyncio.timeout(30):
        result = await run_simulation(
            scenario=scenario,
            scripts=scripts,
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
            phase_timed_out=never_times_out,
        )
    assert_no_agent_crashed(result)
    assert_round_loop_completed(result, 1)
    explicit = [
        event
        for event in result.of_type(event_type="wait_registered")
        if event["agent_id"] == "crafter_2" and not event["implicit"]
    ]
    assert explicit[0]["until"] == {
        "any_new_public_message": True,
        "depot_items": [output_of(first)],
    }
    woke = next(
        event
        for event in result.of_type(event_type="agent_resumed")
        if event["wait_id"] == explicit[0]["wait_id"]
    )
    assert woke["wake_reasons"] == ["workspace_condition"]
    assert f"({output_of(first)} increased)" in woke["wake_package"]["workspace"]
    landing = result.of_type(event_type="workspace_craft_completed")[0]
    assert landing["virtual_time_s"] == landing["started_at_s"] + 20.0
    releases = [
        release
        for release in result.of_type(event_type="virtual_request_released")
        if release["agent_id"] == "crafter_2"
    ]
    # The request after the wake starts when the craft landed, not before.
    assert releases[2]["started_at_s"] == landing["virtual_time_s"]
    later_start = next(
        action
        for action in result.of_type(event_type="workspace_action_executed")
        if action["command"] == later
    )
    assert later_start["accepted"]
    assert later_start["virtual_time_s"] == releases[2]["completed_at_s"]
