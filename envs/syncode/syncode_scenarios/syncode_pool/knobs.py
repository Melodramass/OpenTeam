"""Explicit experiment definition for the shared synthetic-code workspace."""

from pathlib import Path
from typing import Literal

import syncode
from pydantic import Field, model_validator

from glossogen.scenarios.base_knobs import AgentModelOverride, BaseKnobs

# envs/syncode, the directory the syncode package is installed from (editable); banks/ sit there.
SYNCODE_ROOT = str(Path(syncode.__file__).resolve().parent.parent)


class SyncodePoolKnobs(BaseKnobs):
    """One syncode instance, one shared workspace, k symmetric agents.

    ``comms_enabled=false`` offers no message tool and no prompt mentions messages.
    ``team_action_limit`` is one pool shared by every agent when
    ``shared_action_pool`` (else split evenly). ``team_token_limit`` caps the
    prompt plus completion tokens of every model response of the team; crossing
    it ends the round, and the workspace is graded as it stands.
    """

    round_count: int = Field(default=1, ge=1, le=1)
    max_round_duration_seconds: float = Field(default=1200, gt=0)
    model_overrides: dict[str, AgentModelOverride] = Field(default_factory=dict)
    agent_max_tokens: int = Field(default=8192, gt=0)
    send_back_thinking: bool = False
    syncode_root: str = SYNCODE_ROOT
    instance_dir: str = f"{SYNCODE_ROOT}/banks/pilot_v0/rec_n4_w1_h0_s1014"
    pool_agent_count: int = Field(default=3, ge=1, le=12)
    comms_enabled: bool = True
    assignment_mode: Literal["given", "none"] = Field(
        default="given",
        description="given: each agent is told which components it implements; none: the team must divide the work",
    )
    salience: Literal["implicit", "explicit"] = Field(
        default="implicit",
        description="explicit: the tenant-case reference and update notices name the agent to ask or tell",
    )
    update_trigger: Literal["env_calls", "progress"] = Field(
        default="env_calls",
        description="progress: an update arrives once its component first passes its public examples",
    )
    conflict: bool = Field(
        default=False,
        description="the updated component's owner also receives a stale v1 of the update",
    )
    check_cap: int = Field(
        default=0,
        ge=0,
        description="team allowance of `python check.py` progress checks on a development set; 0: off",
    )
    team_action_limit: int = Field(default=120, ge=1)
    shared_action_pool: bool = True
    team_token_limit: int | None = Field(default=1_500_000, gt=0)
    round_time_budget_seconds: int = Field(
        default=-1, ge=-1, description="Shared message character cap; -1 means unlimited"
    )
    workspace_mode: Literal["shared", "private"] = Field(
        default="shared",
        description="private: one workspace per agent; the submission takes each component from"
        " its owner's workspace",
    )
    serialize_commands: bool = Field(
        default=True,
        description="true: the team's commands run one at a time, so a timed probe blocks every"
        " member; false: only a member's own commands are serialized and probes queue on the"
        " environment's channel",
    )
    command_timeout: int = Field(default=60, ge=1, le=600)
    output_limit: int = Field(default=6000, ge=500, le=100000)
    python_binary: str = "/usr/bin/python3"
    interaction_protocol: Literal["workspace_action_v3"] = "workspace_action_v3"

    @model_validator(mode="after")
    def validate_experiment(self) -> "SyncodePoolKnobs":
        if self.pool_agent_count == 1 and self.comms_enabled:
            raise ValueError("a single agent has no one to message; set comms_enabled=false")
        if self.workspace_mode == "private" and self.assignment_mode != "given":
            raise ValueError(
                "private workspaces are merged by owner, so they need assignment_mode=given"
            )
        # None (env_bridge): no command limit.
        if self.team_action_limit is not None and self.team_action_limit < self.pool_agent_count:
            raise ValueError("Action budget must permit at least one action per agent")
        if self.postmortem_enabled or self.scheduled_events:
            raise ValueError("This single-task adapter does not support postmortem or agent swaps")
        return self
