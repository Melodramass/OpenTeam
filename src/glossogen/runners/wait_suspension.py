"""What the runner exchanges with a ``workspace_action_v3`` agent around a ``wait``.

The model calls a ``wait`` tool whose schema the MCP server advertises. The runner
intercepts the call before any tool executes, registers the agent with the
runtime's wait registry, and later answers the call with a wake package. This
module holds the argument model, the wake package model, and the message
construction for both the wake and the rejection of a response that mixed
``wait`` with other calls.
"""

import json
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_ai.messages import ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart

from glossogen.runtime.activity_notification import (
    ActivityNotification,
    DoneNotification,
    NewInfoNotification,
    NewMessagesNotification,
    NotificationType,
)
from glossogen.runtime.agent_session import AgentSession
from glossogen.runtime.wait_registry import WakeReason

WAIT_TOOL_NAME = "wait"
SUSPEND_TOOL_NAMES = {WAIT_TOOL_NAME, "wait_for_message", "finish"}
# Calls that end an agent's stay on its seat. handoff was a separate tool for a while; runs from
# then carry its calls, and a resumed seat whose agent made one gets the new agent it asked for.
SEAT_LEAVING_TOOL_NAMES = ("finish", "handoff")
SUBMIT_SENTINEL = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
"""mini-SWE-agent's way to end: a `bash` call whose whole command echoes this word acts as `finish`."""

SCENARIO_UNTIL_KEYS = ("workspace_version_gt", "depot_items")
"""``until`` keys the runner hands to the scenario's ``parse_wait_until`` unvalidated.

``workspace_version_gt`` is a version the scenario counts; ``depot_items`` names
items whose increase a crafting scenario watches. A scenario that does not know
the key rejects it there.
"""

MIXED_WAIT_ERROR = (
    "Rejected: wait, wait_for_message, or finish must be the only tool call in a response. "
    "None of this "
    "response's calls were executed. Issue your other calls first, read their "
    "results, then call wait by itself."
)


class WaitCallArguments(BaseModel):
    """The arguments a model passes to ``wait``."""

    model_config = ConfigDict(extra="forbid")

    until: dict[str, Any] = {}
    deadline_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class WaitUntil(BaseModel):
    """Typed schema for optional resource waits; messages wake by default."""

    model_config = ConfigDict(extra="forbid")
    any_new_public_message: bool = Field(default=True, strict=True)
    depot_at_least: dict[str, Annotated[int, Field(gt=0, strict=True)]] | None = Field(
        default=None, min_length=1
    )


class DepotWaitUntil(BaseModel):
    """``WaitUntil`` without message wake-ups, for agents that cannot message."""

    model_config = ConfigDict(extra="forbid")
    depot_at_least: dict[str, Annotated[int, Field(gt=0, strict=True)]] | None = Field(
        default=None, min_length=1
    )


class MessageWaitArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    timeout_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class FinishArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")
    note: str | None = None


class LifecycleEntry(BaseModel):
    """One notification drained from the agent's queue at wake-up."""

    type: str
    text: str | None
    reason: str | None


class WakePackage(BaseModel):
    """What a resumed agent receives as the ``wait`` tool's result."""

    wake_reasons: list[str]
    round: int
    waited_seconds: float
    workspace: str | dict[str, Any] | None
    lifecycle: list[LifecycleEntry]

    @property
    def terminated(self) -> bool:
        """True when the run ended while the agent was parked."""
        return any(entry.type == NotificationType.DONE.value for entry in self.lifecycle)


def tool_calls_of(response: ModelResponse) -> list[ToolCallPart]:
    """The tool calls a model response carries, in order."""
    return [part for part in response.parts if isinstance(part, ToolCallPart)]


def is_submit_call(part: ToolCallPart) -> bool:
    """True for `bash` whose command is only `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` (quotes allowed)."""
    if part.tool_name != "bash":
        return False
    command = str(part.args_as_dict().get("command", "")).strip().strip(";").strip()
    return command.replace("'", "").replace('"', "") == f"echo {SUBMIT_SENTINEL}"


def contains_wait_call(response: ModelResponse) -> bool:
    """True when the response contains a wait or round-completion call."""
    return any(
        part.tool_name in SUSPEND_TOOL_NAMES or is_submit_call(part)
        for part in tool_calls_of(response)
    )


def parse_wait_arguments(part: ToolCallPart) -> WaitCallArguments:
    """Validate a ``wait`` call's arguments; raises ``ValueError`` describing a bad call."""
    try:
        if part.tool_name == "finish":
            FinishArguments.model_validate(part.args_as_dict())
            return WaitCallArguments(until={"finished": True})
        if is_submit_call(part):
            return WaitCallArguments(until={"finished": True})
        if part.tool_name == "wait_for_message":
            arguments = MessageWaitArguments.model_validate(part.args_as_dict())
            return WaitCallArguments(
                until={"any_new_public_message": True}, deadline_s=arguments.timeout_s
            )
        raw: dict[str, Any] = part.args_as_dict()
        if raw.get("until") is None:
            raw = {**raw, "until": {}}
        arguments = WaitCallArguments.model_validate(raw)
        # Scenario-specific conditions are the scenario's to validate in parse_wait_until.
        until = dict(arguments.until)
        passed_through: dict[str, Any] = {}
        for key in SCENARIO_UNTIL_KEYS:
            value = until.pop(key, None)
            if value is not None:
                passed_through[key] = value
        arguments.until = WaitUntil.model_validate(until).model_dump(exclude_none=True)
        arguments.until.update(passed_through)
        return arguments
    except ValidationError as exc:
        raise ValueError(f"wait arguments are invalid: {exc.errors(include_url=False)}") from exc


def drain_lifecycle(session: AgentSession) -> list[LifecycleEntry]:
    """Take every queued notification off the session without blocking.

    A parked agent's lifecycle events (its next task card, the run's end) queue on
    the session while it sleeps; the wake package carries them all, in order, and
    the queue is empty afterwards. Generic new-message pointers are dropped: the
    messages themselves are in the workspace part of the package.
    """
    entries: list[LifecycleEntry] = []
    while session.has_pending_notifications():
        notification = session.pop_notification()
        entry = _lifecycle_entry(notification=notification)
        if entry is not None:
            entries.append(entry)
    if session.terminated and not any(
        entry.type == NotificationType.DONE.value for entry in entries
    ):
        entries.append(
            LifecycleEntry(type=NotificationType.DONE.value, text=None, reason=session.done_reason)
        )
    return entries


def _lifecycle_entry(notification: ActivityNotification) -> LifecycleEntry | None:
    """Render one notification for the wake package, or None for a message pointer."""
    if isinstance(notification, NewInfoNotification):
        return LifecycleEntry(type=notification.type.value, text=notification.text, reason=None)
    if isinstance(notification, DoneNotification):
        return LifecycleEntry(type=notification.type.value, text=None, reason=notification.reason)
    if isinstance(notification, NewMessagesNotification):
        return None
    return LifecycleEntry(type=notification.type.value, text=notification.detail, reason=None)


def build_wake_package(
    reasons: list[WakeReason],
    round_number: int,
    waited_seconds: float,
    workspace: str | dict[str, Any] | None,
    lifecycle: list[LifecycleEntry],
) -> WakePackage:
    """Assemble the package from the registry's signal and the scenario's observation."""
    return WakePackage(
        wake_reasons=[reason.value for reason in reasons],
        round=round_number,
        waited_seconds=round(waited_seconds, 3),
        workspace=workspace,
        lifecycle=lifecycle,
    )


def wake_return_request(tool_call: ToolCallPart, package: WakePackage) -> ModelRequest:
    """The request that answers the intercepted ``wait`` call with its wake package."""
    return ModelRequest(
        parts=[
            ToolReturnPart(
                tool_name=tool_call.tool_name,
                content=package.model_dump(),
                tool_call_id=tool_call.tool_call_id,
            )
        ]
    )


def error_return_request(tool_calls: list[ToolCallPart], error: str) -> ModelRequest:
    """The request that answers every call in a rejected response with ``error``."""
    return ModelRequest(
        parts=[
            ToolReturnPart(
                tool_name=tool_call.tool_name,
                content=error,
                tool_call_id=tool_call.tool_call_id,
            )
            for tool_call in tool_calls
        ]
    )


def package_json(package: WakePackage) -> str:
    """The wake package as the text logged and shown for an implicit wait."""
    return json.dumps(package.model_dump())
