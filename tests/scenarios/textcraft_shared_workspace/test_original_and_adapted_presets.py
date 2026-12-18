"""The original and adapted presets differ only in the environment features they name."""

import json
from pathlib import Path

import pytest

import glossogen.scenarios.textcraft_shared_workspace as package
from glossogen.scenarios.textcraft_shared_workspace.scenario import (
    TextcraftSharedWorkspaceScenario,
)
from glossogen.testing.scenario_runtime import build_scenario

DIFFERENCES = {"raw_ownership", "recipe_reveal", "uncraft_enabled", "craft_duration_s"}


def preset(name: str) -> dict[str, object]:
    return json.loads((Path(package.__file__).parent / f"{name}.json").read_text())


def build(name: str, overrides: dict[str, object]) -> TextcraftSharedWorkspaceScenario:
    scenario = build_scenario(
        scenario_name="textcraft_shared_workspace",
        preset_name=name,
        overrides=overrides,
    )
    assert isinstance(scenario, TextcraftSharedWorkspaceScenario)
    return scenario


def test_the_presets_differ_only_in_the_adapted_features() -> None:
    original = preset(name="knobs_original")
    adapted = preset(name="knobs_adapted")
    assert set(original) == set(adapted)
    assert {key for key in original if original[key] != adapted[key]} == DIFFERENCES
    assert adapted["virtual_clock"] and adapted["craft_duration_s"] == 30.0


def test_original_briefs_every_recipe_and_adapted_the_first_layer() -> None:
    original = build(name="knobs_original", overrides={})
    adapted = build(name="knobs_adapted", overrides={})
    for scenario, listed in [(original, 72), (adapted, 12)]:
        briefing = scenario.get_injection(round_number=1, agent_id="crafter_1")
        assert briefing is not None
        assert len([line for line in briefing.splitlines() if line.startswith("craft ")]) == listed
    task = adapted._tasks[0]  # pyright: ignore[reportPrivateUsage]
    assert len(task.initial_depot) == 12


@pytest.mark.parametrize("name", ["knobs_original", "knobs_adapted"])
@pytest.mark.parametrize(
    "overrides",
    [
        {"pool_agent_count": 1, "comms_enabled": False},
        {"pool_agent_count": 3, "comms_enabled": False},
        {"pool_agent_count": 10},
    ],
)
def test_team_size_and_messaging_are_overrides(name: str, overrides: dict[str, object]) -> None:
    scenario = build(name=name, overrides=overrides)
    assert len(scenario.world.seats) == overrides["pool_agent_count"]
