"""Runner prompts for a workspace_action_v3 agent on the team harness name only the tools it has."""

import pytest

from glossogen.runners.communication_protocol import (
    build_full_system_prompt,
    harness_observation,
    interaction_prompts,
    render_implicit_wake_prompt,
)

CODING_TEAM = ("send", "bash", "wait_for_message", "finish", "load_skill")
RESEARCH_SOLO = ("search", "submit_answer", "finish", "bash", "load_skill")
CRAFTING = ("send", "act", "observe", "wait", "wait_for_message", "finish")


def prompts(tool_names: tuple[str, ...]) -> str:
    system = build_full_system_prompt(
        base_prompt="BASE",
        role_name="Agent 1",
        interaction_protocol="workspace_action_v3",
        tool_names=tool_names,
    )
    initial, continuation = interaction_prompts(
        interaction_protocol="workspace_action_v3", tool_names=tool_names
    )
    wake = render_implicit_wake_prompt(package_json="{}", tool_names=tool_names)
    return "\n".join([system, initial, continuation, wake])


@pytest.mark.parametrize("tool_names", [CODING_TEAM, RESEARCH_SOLO])
def test_harness_prompts_never_name_a_tool_the_agent_lacks(tool_names: tuple[str, ...]) -> None:
    text = prompts(tool_names=tool_names)
    assert "TEAM PROTOCOL" in text
    for missing in ("act(", "observe(", "wait(until", "wait("):
        assert missing not in text
    assert ("send(text" in text) == ("send" in tool_names)
    assert ("wait_for_message(" in text) == ("wait_for_message" in tool_names)
    assert "finish()" in text


def test_agents_with_act_observe_and_wait_keep_the_v3_prompts() -> None:
    text = prompts(tool_names=CRAFTING)
    assert "WORKSPACE INTERACTION PROTOCOL v3" in text
    assert "TEAM PROTOCOL" not in text
    assert "observe()" in text


def test_a_harness_agent_gets_observations_as_objects_and_others_as_text() -> None:
    observation = '{"result": "Message queued.", "messages": []}'
    assert harness_observation(observation=observation, tool_names=CODING_TEAM) == {
        "result": "Message queued.",
        "messages": [],
    }
    assert harness_observation(observation=observation, tool_names=CRAFTING) == observation
    assert harness_observation(observation="plain text", tool_names=CODING_TEAM) == "plain text"
    assert harness_observation(observation=None, tool_names=CODING_TEAM) is None
