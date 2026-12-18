"""Small, adapter-neutral catalog and per-agent progressive disclosure state.

A catalog entry may declare `requires` (team channels that must be on), `applies_if` (environment
capabilities, such as having a reference program to run) and `team_only`. Skill bodies are Jinja
templates rendered with the agent, the team size, the enabled channels and the environment's
manifest values, so one skill text serves every benchmark of a kind.
"""

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

from jinja2 import Environment, StrictUndefined


class SkillContext(NamedTuple):
    """What decides which skills apply and what their placeholders say."""

    channels: frozenset[str]
    capabilities: frozenset[str]
    env: dict[str, object]


class AgentSkills:
    def __init__(
        self,
        root: str | Path,
        catalog: str,
        seats: list[str],
        context: SkillContext,
        auto_disclose: bool,
    ):
        self.root = Path(root).resolve()
        self.context = context
        # False: triggers disclose nothing; agents read skills only through load (index mode).
        self.auto_disclose = auto_disclose
        raw = (self.root / catalog).read_bytes()
        self.catalog = json.loads(raw)
        if self.catalog["schema_version"] != 1:
            raise ValueError("Unsupported agent skill catalog schema")
        self.seats = seats
        entries = self.catalog["skills"]
        self.entries = {e["name"]: e for e in entries}
        if len(entries) != len(self.entries):
            raise ValueError("Duplicate skill name")
        self.bodies = {}
        self.hashes = {}
        digest = hashlib.sha256(raw)
        for name, entry in self.entries.items():
            path = (self.root / entry["path"]).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError("Skill path leaves catalog root")
            body = path.read_text()
            self.bodies[name] = body
            self.hashes[name] = hashlib.sha256(body.encode()).hexdigest()
            digest.update(entry["path"].encode())
            digest.update(body.encode())
        self.pack_hash = digest.hexdigest()
        for name in self.entries:
            self._order(name, [])  # fail at setup on cycles/missing dependencies
        self.loaded = {seat: set() for seat in seats}
        self.pending: dict[str, list[dict]] = {seat: [] for seat in seats}
        self.history = []
        env = Environment(undefined=StrictUndefined, autoescape=False)
        self.rendered = {
            seat: {
                name: env.from_string(body).render(
                    agent_id=seat,
                    slot=i + 1,
                    team_size=len(seats),
                    channels=sorted(context.channels),
                    env=context.env,
                )
                for name, body in self.bodies.items()
                if self.applicable(name)
            }
            for i, seat in enumerate(seats)
        }

    def applicable(self, name: str) -> bool:
        if name not in self.entries:
            return False
        entry = self.entries[name]
        if entry.get("team_only") and len(self.seats) < 2:
            return False
        if not set(entry.get("requires", [])) <= self.context.channels:
            return False
        return set(entry.get("applies_if", [])) <= self.context.capabilities

    def _order(self, name: str, ancestors: list[str]) -> list[str]:
        if name not in self.entries:
            raise ValueError(f"Unknown skill dependency: {name}")
        if name in ancestors:
            raise ValueError(f"Skill dependency cycle: {ancestors + [name]}")
        order = []
        for dep in self.entries[name].get("dependencies", []):
            order.extend(self._order(dep, ancestors + [name]))
        return list(dict.fromkeys([*order, name]))

    def index(self) -> str:
        # Summaries and triggers are templates too, so a line can depend on the team's channels.
        env = Environment(undefined=StrictUndefined, autoescape=False)
        channels = sorted(self.context.channels)
        lines = []
        for name, entry in self.entries.items():
            if not self.applicable(name):
                continue
            summary = env.from_string(entry["summary"]).render(channels=channels)
            when = env.from_string(entry["when"]).render(channels=channels)
            lines.append(f"- {name}: {summary} When: {when}")
        return "\n".join(lines)

    def load(self, seat: str, name: str, reason: str, reload: bool = False) -> list[dict]:
        if not self.applicable(name):
            raise ValueError(f"Skill unavailable in this condition: {name}")
        result = []
        for item in self._order(name, []):
            if not self.applicable(item):
                raise ValueError(f"Dependency unavailable in this condition: {item}")
            previous = item in self.loaded[seat]
            if previous and not (reload and item == name):
                continue
            text = self.rendered[seat][item]
            record = dict(
                sequence=len(self.history) + 1,
                agent_id=seat,
                name=item,
                reason=reason,
                reload=previous,
                version=self.catalog["version"],
                sha256=self.hashes[item],
                rendered_characters=len(text),
            )
            self.history.append(record)
            self.loaded[seat].add(item)
            result.append(dict(name=item, version=self.catalog["version"], text=text))
        return result

    def require(self, seat: str, trigger: str) -> list[dict]:
        if not self.auto_disclose:
            return []
        result = []
        for name, entry in self.entries.items():
            if self.applicable(name) and trigger in entry.get("triggers", []):
                result.extend(self.load(seat, name, reason=f"trigger:{trigger}"))
        return result

    def queue(self, seat: str, triggers: list[str]) -> None:
        """Disclose the skills these triggers name with the agent's next result instead of holding the action."""
        for trigger in triggers:
            self.pending[seat].extend(self.require(seat, trigger))

    def take_pending(self, seat: str) -> list[dict]:
        """Skills queued for the agent's next result, cleared once taken."""
        taken, self.pending[seat] = self.pending[seat], []
        return taken

    def forget(self, seat: str) -> None:
        """Treat the seat as never having seen a skill, for a new agent taking it over."""
        self.loaded[seat] = set()
        self.pending[seat] = []

    def summary(self) -> dict:
        return dict(
            pack=self.catalog["pack"],
            version=self.catalog["version"],
            pack_sha256=self.pack_hash,
            loaded={s: sorted(v) for s, v in self.loaded.items()},
            exposures=len(self.history),
        )
