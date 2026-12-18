"""Synthetic coding workspace artifacts and deliveries in the event log."""

from typing import Any, Literal

from glossogen.models.event_base import EventBase


class SyncodeTaskStarted(EventBase):
    event_type: Literal["syncode_task_started"] = "syncode_task_started"
    round_number: int
    instance_id: str
    workspace: str
    assignment: dict[str, list[str]]
    comms_enabled: bool


class SyncodeAction(EventBase):
    event_type: Literal["syncode_action"] = "syncode_action"
    round_number: int
    agent_id: str
    command: str
    returncode: int
    version: int
    seconds: float
    output: str


class SyncodeDelivery(EventBase):
    event_type: Literal["syncode_delivery"] = "syncode_delivery"
    round_number: int
    agent_id: str
    channel_id: str = "workspace"
    delivery_carrier: str
    message_ids: list[str]


class SyncodeResolved(EventBase):
    event_type: Literal["syncode_resolved"] = "syncode_resolved"
    round_number: int
    trigger: str
    success: bool
    characters_used: int
    actions_used: dict[str, int]
    tokens_used: int
    probes_used: int
    grade: dict[str, Any]
    result_path: str
    error: str | None = None
