from typing import Literal

from glossogen.models.event_base import EventBase


class ProgramFileOp(EventBase):
    event_type: Literal["program_file_op"] = "program_file_op"
    round_number: int
    agent_id: str
    op: str
    path: str
    text: str
    ok: bool
    version: int


class SyncodeCheckpointSaved(EventBase):
    """A checkpoint saved during the round. A run resumed from it has its log cut right after this event."""

    event_type: Literal["syncode_checkpoint_saved"] = "syncode_checkpoint_saved"
    round_number: int
    name: str  # syncode/checkpoints/<name>
    wall_elapsed: float  # wall seconds of the episode at the save, across resumed segments
