"""Versioned agent interaction profiles, shared by configs and event records."""

from typing import Literal

InteractionProtocol = Literal[
    "communication", "workspace_action_v1", "workspace_action_v2", "workspace_action_v3"
]


def is_workspace_action_protocol(value: InteractionProtocol) -> bool:
    """Return whether the runner should use an action-driven lifecycle."""
    return value in ("workspace_action_v1", "workspace_action_v2", "workspace_action_v3")


def delivers_messages_in_tool_results(value: InteractionProtocol) -> bool:
    """Return whether public messages reach the agent inside tool results.

    Such agents get no generic ``new_messages`` notification for a public send,
    and their lifecycle polls are bounded so they cannot stall a round.
    """
    return value in ("workspace_action_v2", "workspace_action_v3")


def suspends_on_wait(value: InteractionProtocol) -> bool:
    """Return whether the runner handles ``wait`` by suspending the agent's cycle."""
    return value == "workspace_action_v3"


def is_legacy_protocol(value: InteractionProtocol) -> bool:
    """Keep legacy registration JSON unchanged when no profile was selected."""
    return value == "communication"
