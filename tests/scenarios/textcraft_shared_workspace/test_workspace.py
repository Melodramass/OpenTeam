"""Scientific invariants: scarcity, visibility, private cards and real handoffs."""

from collections import Counter

import pytest

from glossogen.scenarios.textcraft_shared_workspace.graph import analyze_task, task_to_dot
from glossogen.scenarios.textcraft_shared_workspace.scenario import TextcraftSharedWorkspaceScenario
from glossogen.scenarios.textcraft_shared_workspace.state import DepotState
from glossogen.scenarios.textcraft_shared_workspace.tasks import (
    WorkspaceTask,
    generate_task,
    sample_random_dag_agent_count,
)
from glossogen.scenarios.textcraft_shared_workspace.world import CHANNEL, TEAM
from glossogen.testing.scenario_runtime import build_scenario


def build(preset="knobs_default", **overrides):
    """Use real shipped configuration through the registry."""
    return build_scenario("textcraft_shared_workspace", preset, overrides)


@pytest.mark.parametrize("family", ["chain", "fork_join"])
@pytest.mark.parametrize("steps", [1, 2, 5])
def test_certified_instances_run_with_all_targets_and_real_handoffs(family, steps):
    for seed in range(20):
        task = generate_task(seed, family, steps_per_agent=steps)
        state = DepotState(
            task=task,
            seats=list(task.cards),
            track_dependencies=True,
            uncraft_enabled=False,
            recipe_reveal="full",
            depot_view="full",
            team_feed=False,
        )
        for actor, command in task.witness:
            assert state.step(actor, command).accepted
            assert all(n >= 0 for n in state.depot.values())
        assert state.solved
        assert state.completed_dependencies == set(task.dependencies)
        assert all(state.depot[i] == 0 for i in task.initial_depot)


def test_random_dag_is_deterministic_diverse_and_certified():
    tasks = [
        generate_task(
            seed,
            "random_dag",
            crafter_count=5,
            steps_per_agent=3,
            dag_depth=4,
            dag_max_fan_in=3,
            dag_branching_factor=3,
            dag_cross_edge_density=0.35,
            dag_overlap_probability=1,
            dag_bottleneck_position="early",
            dag_raw_material_count=3,
        )
        for seed in range(20)
    ]
    assert tasks[0] == generate_task(
        0,
        "random_dag",
        crafter_count=5,
        steps_per_agent=3,
        dag_depth=4,
        dag_max_fan_in=3,
        dag_branching_factor=3,
        dag_cross_edge_density=0.35,
        dag_overlap_probability=1,
        dag_bottleneck_position="early",
        dag_raw_material_count=3,
    )
    assert len({task.task_id for task in tasks}) == len(tasks)
    for task in tasks:
        state = DepotState(
            task=task,
            seats=list(task.cards),
            track_dependencies=True,
            uncraft_enabled=False,
            recipe_reveal="full",
            depot_view="full",
            team_feed=False,
        )
        for actor, command in task.witness:
            assert state.step(actor, command).accepted
        assert state.solved
        assert state.completed_dependencies == set(task.dependencies)
        assert len(task.initial_depot) == 3
        assert all(state.depot[item] == 0 for item in task.initial_depot)
        metrics = analyze_task(task)
        assert metrics["agent_dag_depth"] == 4
        assert metrics["root_agents"] == 1
        assert metrics["max_agent_fan_in"] <= 3
        assert metrics["max_item_fan_out"] >= 3
        assert metrics["overlap_edges"] == len(task.dependencies)
    assert any(
        len(task.cards[agent].recipes[0].inputs.keys() & task.initial_depot.keys()) > 1
        for task in tasks
        for agent in task.cards
    )


def test_random_dag_output_yields_cover_all_consumption_and_target_retention():
    task = generate_task(91, "random_dag", crafter_count=5, steps_per_agent=4)
    required = Counter(card.target for card in task.cards.values())
    for card in task.cards.values():
        for recipe in card.recipes:
            required.update(recipe.inputs)
    for card in task.cards.values():
        for recipe in card.recipes:
            assert recipe.count == required[recipe.output]


def test_random_dag_samples_two_to_five_agents_and_one_to_three_raw_materials():
    tasks = [
        generate_task(
            seed,
            "random_dag",
            crafter_count=sample_random_dag_agent_count(seed),
        )
        for seed in range(100)
    ]
    assert {len(task.cards) for task in tasks} == {2, 3, 4, 5}
    assert {len(task.initial_depot) for task in tasks} == {1, 2, 3}
    assert any(len(task.cards) == 2 and len(task.initial_depot) == 3 for task in tasks)
    for task in tasks:
        assert 1 <= len(task.initial_depot) <= 3
        assert all(
            1
            <= len(card.recipes[0].inputs.keys() & task.initial_depot.keys())
            <= len(task.initial_depot)
            for card in task.cards.values()
        )


def test_random_dag_rejects_team_sizes_outside_current_range():
    with pytest.raises(ValueError, match="two and five"):
        generate_task(0, "random_dag", crafter_count=6)


def test_random_dag_dot_marks_agents_cross_edges_targets_and_bottlenecks():
    task = generate_task(7, "random_dag", crafter_count=5, steps_per_agent=3, dag_depth=4)
    dot = task_to_dot(task)
    assert dot.startswith("digraph task")
    assert dot.count('subgraph "cluster_crafter_') == 5
    assert "style=dashed" in dot
    assert "TARGET" in dot
    assert "penwidth=3" in dot


def test_legacy_generator_content_ids_are_unchanged():
    assert generate_task(42, "chain").task_id == "149fb1877b85bbd1d799"
    assert generate_task(43, "fork_join").task_id == "50d5e06db10562c87ae5"


def test_task_manifest_replay_and_condition_matching():
    signatures = []
    for preset in ("knobs_state_only", "knobs_broadcast_only", "knobs_neither", "knobs_hybrid"):
        scenario = build(preset)
        task = scenario._tasks[0]
        replay = WorkspaceTask.model_validate_json(task.model_dump_json())
        replay.certify()
        assert replay.task_id == task.task_id
        signatures.append(task.task_id)
    assert len(set(signatures)) == 1


def test_v2_uses_explicit_listen_and_scenario_owned_round_termination():
    current = build()
    legacy = build(interaction_protocol="workspace_action_v1")
    current_agent = current.get_agents("test", "self-hosted")[0]
    legacy_agent = legacy.get_agents("test", "self-hosted")[0]
    assert "listen" in current_agent.tool_names
    assert "listen" not in legacy_agent.tool_names
    assert not current.ends_round_when_all_agents_idle()
    assert legacy.ends_round_when_all_agents_idle()


def test_private_cards_and_initial_state_are_the_only_round_briefing():
    scenario = build()
    for round_number, task in enumerate(scenario._tasks, 1):
        for actor, own in task.cards.items():
            view = scenario.get_injection(round_number, actor)
            assert own.target in view
            for other, card in task.cards.items():
                if other != actor:
                    for recipe in card.recipes:
                        assert recipe.command not in view
            assert all(r.command in view for r in own.recipes)
            assert task.task_id not in view


def test_v2_card_is_redeliverable_only_while_its_round_is_open():
    scenario = build()
    assert scenario.get_redeliverable_injection(1, "crafter_1") is None
    scenario.world.start(scenario._tasks[0])
    assert scenario.get_redeliverable_injection(1, "crafter_1") == scenario.get_injection(
        1, "crafter_1"
    )
    scenario.world.closed = True
    assert scenario.get_redeliverable_injection(1, "crafter_1") is None


def test_v1_empty_polls_stay_empty_so_idle_rounds_can_end():
    scenario = build(interaction_protocol="workspace_action_v1")
    scenario.world.start(scenario._tasks[0])
    assert scenario.get_redeliverable_injection(1, "crafter_1") is None


def test_missing_inputs_do_not_partially_consume_available_resources():
    task = generate_task(42, "chain")
    state = DepotState(
        task=task,
        seats=list(task.cards),
        track_dependencies=True,
        uncraft_enabled=False,
        recipe_reveal="full",
        depot_view="full",
        team_feed=False,
    )
    dependent = task.dependencies[0][1]
    recipe = task.cards[dependent].recipes[0]
    before = dict(state.depot)
    result = state.step(dependent, recipe.command)
    assert not result.accepted
    assert dict(state.depot) == before
    assert state.version == 0
    assert result.observation == "Craft failed: insufficient inputs."


def test_snapshot_contains_absolute_zeroes_and_cursor_is_per_observer():
    task = generate_task(42)
    state = DepotState(
        task=task,
        seats=list(task.cards),
        track_dependencies=True,
        uncraft_enabled=False,
        recipe_reveal="full",
        depot_view="full",
        team_feed=False,
    )
    actor, command = task.witness[0]
    other = next(a for a in task.cards if a != actor)
    state.step(actor, command)
    first = state.observe(actor, True)
    second = state.observe(actor, True)
    peer = state.observe(other, True)
    assert "v1:" in first and "v1:" in peer
    assert "none" in second
    for who, command in task.witness[1:]:
        state.step(who, command)
    assert f"{next(iter(task.initial_depot))}=0" in state.observe(actor, True)
    assert "crafter_" not in peer


def test_hidden_observation_does_not_leak_versions_deltas_or_target_status():
    state = DepotState(
        task=generate_task(42),
        seats=list(generate_task(42).cards),
        track_dependencies=True,
        uncraft_enabled=False,
        recipe_reveal="full",
        depot_view="full",
        team_feed=False,
    )
    actor, command = state.task.witness[0]
    before = state.observe(actor, False)
    state.step(actor, command)
    assert state.observe(actor, False) == before
    assert not any(item in before for item in state.depot)


def test_scarcity_is_real_and_no_fetch_or_transfer_backdoor_exists():
    task = generate_task(42)
    state = DepotState(
        task=task,
        seats=list(task.cards),
        track_dependencies=True,
        uncraft_enabled=False,
        recipe_reveal="full",
        depot_view="full",
        team_feed=False,
    )
    actor, command = task.witness[0]
    for forbidden in ("get 100 r1", "deposit 1 r1", "withdraw 1 r1", "craft 0 fake using 0 fake"):
        assert not state.step(actor, forbidden).accepted
    while state.step(actor, command).accepted:
        pass
    for who, command in task.witness[1:]:
        state.step(who, command)
    assert not state.solved  # repeated work consumed another agent's raw allocation


def test_all_calls_are_bounded_and_round_reset_clears_state():
    scenario = build("knobs_state_only", actions_per_agent=2)
    world = scenario.world
    world.start(scenario._tasks[0])
    actor = "crafter_1"
    world.execute(actor, "think: consider")
    world.execute(actor, "depot")
    assert world.execute(actor, "wait")[0] is None
    assert world.actions["crafter_2"] == 0
    world.start(scenario._tasks[1])
    assert world.actions[actor] == 0 and world.state.version == 0
    assert world.state.depot == Counter(scenario._tasks[1].initial_depot)


def test_budget_exact_cap_unlimited_disabled_and_late_action_gates():
    scenario = build(round_time_budget_seconds=10)
    world = scenario.world
    world.start(scenario._tasks[0])
    world.on_message("crafter_1", CHANNEL, "x" * 10, 1)
    assert not world.budget_exceeded
    world.on_message("crafter_1", CHANNEL, "x", 1)
    assert world.terminal_trigger == "budget_exhausted"
    assert world.execute("crafter_1", "depot")[0] is None
    assert scenario.validate_outgoing_message("crafter_1", CHANNEL)
    assert scenario.validate_outgoing_message("crafter_1", "free_dm")
    silent = build("knobs_state_only")
    assert silent.validate_outgoing_message("crafter_1", CHANNEL)
    unlimited = build(round_time_budget_seconds=-1)
    unlimited.world.start(unlimited._tasks[0])
    unlimited.world.on_message("crafter_1", CHANNEL, "x" * 10000, 1)
    assert not unlimited.world.budget_exceeded
    assert unlimited.world.characters_used(TEAM) == 10000


def test_completed_round_rejects_further_mutations_and_freezes_verdict():
    scenario = build()
    world = scenario.world
    world.start(scenario._tasks[0])
    for actor, command in scenario._tasks[0].witness:
        world.execute(actor, command)
    assert world.state.solved
    assert world.execute("crafter_1", "depot")[0] is None
    verdict = scenario.judge_round_result(1, "solved")
    world.start(scenario._tasks[1])
    assert scenario.judge_round_result(1, "late") == verdict


def test_manifest_path_replays_offline_tasks(tmp_path):
    task = generate_task(123, "fork_join")
    manifest = tmp_path / "tasks.json"
    manifest.write_text("[" + task.model_dump_json() + "]")
    scenario = build(task_manifest=str(manifest), round_count=1)
    assert scenario._tasks[0].task_id == task.task_id
    assert isinstance(scenario, TextcraftSharedWorkspaceScenario)
