"""Knobs every scenario with the team harness shares: channels, delivery, skills and the oracle."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from glossogen.team_workspace.team_log import PushMode

TeamChannel = Literal["message", "board", "knowledge", "git"]
ALL_CHANNELS: list[TeamChannel] = ["message", "board", "knowledge", "git"]
TEAM_ONLY_CHANNELS = frozenset({"message", "board"})
SKILLS_ROOT = str(Path(__file__).resolve().parents[3] / "skills")


class TeamHarnessKnobs(BaseModel):
    """Team harness settings. `team_harness=false` leaves a scenario on its earlier tools."""

    team_harness: bool = False
    team_channels: list[TeamChannel] = Field(default_factory=lambda: list(ALL_CHANNELS))
    team_push: PushMode = "all"
    # private: each agent sees only the board/knowledge records it wrote and no teammate pushes (the ablation
    # without team coordination keeps knowledge as private notes).
    team_records: Literal["shared", "private"] = "shared"
    team_digest_chars: int = Field(default=1500, ge=200)
    # index: only the index, agents call load_skill themselves; attach: the first action a skill covers runs, and
    # the skill comes with its result; progressive: that action is held back until the skill is read (the v9
    # behaviour); inline: every skill in the system prompt.
    skill_mode: Literal["off", "inline", "index", "attach", "progressive"] = "index"
    skills_dir: str = ""  # empty: the skills/ directory shipped with this repository
    oracle: Literal["off", "facts", "plan", "both"] = "off"

    def skills_root(self) -> str:
        """The skill catalog directory these knobs name."""
        if self.skills_dir:
            return self.skills_dir
        return SKILLS_ROOT

    def harness_errors(self, agent_count: int, comms_enabled: bool) -> list[str]:
        """Cross-field problems of these knobs for a team of `agent_count`."""
        errors = []
        if not self.team_harness:
            return errors
        if len(set(self.team_channels)) != len(self.team_channels):
            errors.append("team_channels lists a channel twice")
        if agent_count < 2 and TEAM_ONLY_CHANNELS & set(self.team_channels):
            errors.append(
                "a single agent has no one to message or share a board with: drop message and board"
            )
        if comms_enabled != ("message" in self.team_channels):
            errors.append("comms_enabled must be true exactly when team_channels includes message")
        if self.oracle in ("plan", "both") and agent_count < 2:
            errors.append(
                "oracle plan splits work across a team; a single agent has nothing to split"
            )
        if self.oracle in ("plan", "both") and "board" not in self.team_channels:
            errors.append("oracle plan posts its split on the board; enable the board channel")
        if self.oracle in ("facts", "both") and "knowledge" not in self.team_channels:
            errors.append("oracle facts are knowledge records; enable the knowledge channel")
        return errors
