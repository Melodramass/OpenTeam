"""Shared prompts and constants for the agent communication protocol.

Legacy agents use the communication protocol. Action-driven scenarios explicitly
select a versioned alternative, preserved in registration events for replay.
Prompt text lives in Jinja2 templates under ``runners/prompts/``.
"""

import json
from collections.abc import Collection
from pathlib import Path
from typing import Any

from glossogen.models.interaction_protocol import InteractionProtocol
from glossogen.template_renderer import TemplateRenderer

PROMPTS_DIR = Path(__file__).parent / "prompts"

_renderer = TemplateRenderer(prompts_dirs=[PROMPTS_DIR])

V3_SEND_TOOL_NAME = "send"
"""The ``workspace_action_v3`` broadcast tool. An agent without it cannot message."""


def can_send(tool_names: Collection[str]) -> bool:
    """Whether an agent with these tools can message on ``workspace_action_v3``.

    The v3 prompts describe messaging only to such agents. Runs recorded before
    a scenario could withhold ``send`` always registered it, so they render as
    before.
    """
    return V3_SEND_TOOL_NAME in tool_names


WORKSPACE_V3_TOOL_NAMES = frozenset({"act", "observe", "wait"})
"""The tools the classic ``workspace_action_v3`` prompts describe."""


def uses_team_harness_prompts(tool_names: Collection[str]) -> bool:
    """Whether a ``workspace_action_v3`` agent gets the team-harness prompts.

    A team-harness agent has none of ``act``, ``observe`` and ``wait``: it works
    through its scenario's own tools and ``bash``. Its prompts describe only the
    tools it has, so they never name a tool it cannot call.
    """
    return not WORKSPACE_V3_TOOL_NAMES & set(tool_names)


def harness_observation(
    observation: str | None, tool_names: Collection[str]
) -> str | dict[str, Any] | None:
    """A scenario observation as a team-harness agent receives it inside a tool result.

    Scenarios render observations as JSON text. Nested as a string inside a send
    receipt or a wake package, that text reaches the model escaped a second time,
    so a team-harness agent gets the JSON object instead. Other agents get the
    text unchanged.
    """
    if observation is None or not uses_team_harness_prompts(tool_names=tool_names):
        return observation
    if not observation.startswith("{"):
        return observation
    parsed = json.loads(observation)
    if isinstance(parsed, dict):
        return parsed
    return observation


INITIAL_PROMPT = _renderer.render(
    template_name="initial_prompt.jinja",
    template_variables={},
)

CONTINUE_PROMPT = _renderer.render(
    template_name="continue_prompt.jinja",
    template_variables={},
)

COMPACTION_INSTRUCTIONS = _renderer.render(
    template_name="compaction_instructions.jinja",
    template_variables={},
)


def render_context_summary_request(max_tokens: int) -> str:
    """The instruction that asks an agent to write notes before its older history is dropped."""
    return _renderer.render(
        template_name="context_summary_request.jinja",
        template_variables={"max_tokens": max_tokens},
    )


def render_context_notes_request(max_tokens: int) -> str:
    """The instruction asking an agent for notes before its history is trimmed (``trim_notes``)."""
    return _renderer.render(
        template_name="context_notes_request.jinja",
        template_variables={"max_tokens": max_tokens},
    )


def render_context_notes(summary: str, simulated_time_s: float) -> str:
    """The block after the first prompt carrying the notes of the latest trim (``trim_notes``)."""
    return _renderer.render(
        template_name="context_notes.jinja",
        template_variables={"summary": summary, "simulated_time_s": simulated_time_s},
    )


def render_context_summary_notes(
    summary: str, simulated_time_s: float, briefing: str | None, team_table: list[str]
) -> str:
    """The block that stands for an agent's dropped history: its notes, briefing and team table."""
    return _renderer.render(
        template_name="context_summary_notes.jinja",
        template_variables={
            "summary": summary,
            "simulated_time_s": simulated_time_s,
            "briefing": briefing,
            "team_table": team_table,
        },
    )


def build_full_system_prompt(
    base_prompt: str,
    role_name: str,
    interaction_protocol: InteractionProtocol,
    tool_names: Collection[str],
) -> str:
    """Combine an agent's base system prompt with the communication protocol instructions.

    ``tool_names`` is the agent's registered tool list; the v3 suffix leaves out
    messaging when it has no ``send``.
    """
    template_name = "system_suffix.jinja"
    if interaction_protocol == "workspace_action_v1":
        template_name = "workspace_action_suffix_v1.jinja"
    elif interaction_protocol == "workspace_action_v2":
        template_name = "workspace_action_suffix_v2.jinja"
    elif interaction_protocol == "workspace_action_v3":
        template_name = "workspace_action_suffix_v3.jinja"
    variables: dict[str, object] = {
        "role_name": role_name,
        "can_send": can_send(tool_names=tool_names),
    }
    if interaction_protocol == "workspace_action_v3" and uses_team_harness_prompts(
        tool_names=tool_names
    ):
        template_name = "team_harness_suffix.jinja"
        variables = {
            "can_send": can_send(tool_names=tool_names),
            "can_finish": "finish" in tool_names,
        }
    suffix = _renderer.render(template_name=template_name, template_variables=variables)
    return base_prompt + "\n\n" + suffix


def interaction_prompts(
    interaction_protocol: InteractionProtocol, tool_names: Collection[str]
) -> tuple[str, str]:
    """Return the initial/continuation prompts for execution and reconstruction.

    The v3 prompts name ``send`` only for an agent whose ``tool_names`` has it.
    """
    if interaction_protocol == "communication":
        return INITIAL_PROMPT, CONTINUE_PROMPT
    if interaction_protocol == "workspace_action_v2":
        return (
            _renderer.render(
                template_name="workspace_action_initial_v2.jinja", template_variables={}
            ),
            _renderer.render(
                template_name="workspace_action_continue_v2.jinja", template_variables={}
            ),
        )
    if interaction_protocol == "workspace_action_v3" and uses_team_harness_prompts(
        tool_names=tool_names
    ):
        harness: dict[str, object] = {
            "can_send": can_send(tool_names=tool_names),
            "can_finish": "finish" in tool_names,
        }
        return (
            _renderer.render(
                template_name="team_harness_initial.jinja", template_variables=harness
            ),
            _renderer.render(
                template_name="team_harness_continue.jinja", template_variables=harness
            ),
        )
    if interaction_protocol == "workspace_action_v3":
        messaging: dict[str, object] = {"can_send": can_send(tool_names=tool_names)}
        return (
            _renderer.render(
                template_name="workspace_action_initial_v3.jinja", template_variables=messaging
            ),
            _renderer.render(
                template_name="workspace_action_continue_v3.jinja", template_variables=messaging
            ),
        )
    return (
        _renderer.render(template_name="workspace_action_initial_v1.jinja", template_variables={}),
        _renderer.render(template_name="workspace_action_continue_v1.jinja", template_variables={}),
    )


def render_implicit_wake_prompt(package_json: str, tool_names: Collection[str]) -> str:
    """The user prompt that resumes a v3 agent whose turn ended in text, not a wait call."""
    template_name = "workspace_action_wake_v3.jinja"
    if uses_team_harness_prompts(tool_names=tool_names):
        template_name = "team_harness_wake.jinja"
    return _renderer.render(
        template_name=template_name,
        template_variables={
            "package_json": package_json,
            "can_send": can_send(tool_names=tool_names),
        },
    )
