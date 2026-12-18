"""Uniform episode lifecycle shared by all harness adapters.

    ep = Episode(instance_dir, run_dir, team_size=3, assignment="given")
    ws = ep.workspace("shared")          # one shared workspace (or one per agent)
    prompt_i = ep.briefing(i)            # TASK.md + agent i's private briefing (0-based i)
    env: SYNCODE_AGENT=ep.agent_name(i), SYNCODE_PROBE_SOCK=ep.sock_path
    ...  run agents; they call `python probe.py`, `python run_tests.py`, `python inbox.py` (unix socket)
    result = ep.finish(final_ws, extra={...})   # grades and writes run_dir/result.json

The open track reproduces the v0 behaviour. In the silo track each agent sees only the contracts it holds, may
probe only the endpoints it has access to, sees only its own components' public examples, and some requirement
updates reach an agent that does not own the changed component.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

from .evaluate import evaluate
from .probe_service import ProbeService, serve
from .task import CLIENT_SCRIPTS, SALIENCE, dev_cases, load_instance, placement, render_briefing, render_shared_spec


def _rename(pl: dict, display: dict) -> dict:
    """The placement with every agent id replaced by its display name (for text shown to agents)."""
    d = lambda a: display.get(a, a)
    return dict(
        agents=[d(a) for a in pl["agents"]],
        assignment={d(a): v for a, v in pl["assignment"].items()},
        owner={c: d(a) for c, a in pl["owner"].items()},
        holds={d(a): v for a, v in pl["holds"].items()},
        probe_rights={c: (d(a) if a else a) for c, a in pl["probe_rights"].items()},
        recipients={i: d(a) for i, a in pl["recipients"].items()},
    )


class Episode:
    def __init__(self, instance_dir, run_dir, team_size: int = 1, assignment: str = "given",
                 agent_names: list[str] | None = None, check_cap: int = 0, salience: str = "implicit",
                 update_trigger: str = "env_calls", conflict: bool = False):
        if salience not in SALIENCE:
            raise ValueError(f"salience must be one of {SALIENCE}, not {salience!r}")
        self.salience = salience
        if update_trigger not in ("env_calls", "progress"):
            raise ValueError(f"update_trigger must be 'env_calls' or 'progress', not {update_trigger!r}")
        self.update_trigger, self.conflict = update_trigger, conflict
        if assignment not in ("given", "none"):
            raise ValueError(f"assignment must be 'given' or 'none', not {assignment!r}")
        self.instance_dir = Path(instance_dir)
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.inst = load_instance(self.instance_dir / "instance.json")
        self.team_size = team_size
        self.assignment_mode = assignment
        self.pl = placement(self.inst, team_size)
        names = agent_names or self.pl["agents"]
        if len(names) != team_size:
            raise ValueError(f"agent_names has {len(names)} names for a team of {team_size}")
        self.display = dict(zip(self.pl["agents"], names))
        self.shown = _rename(self.pl, self.display)
        pub = self.instance_dir / "public_cases.json"
        if not pub.exists():  # banks built before v0.2 keep the examples only in the workspace
            pub = self.instance_dir / "workspace" / "examples" / "public_cases.json"
        public_cases = json.loads(pub.read_text()) if pub.exists() else None
        self.check_cap = check_cap
        self.probe_channel = self.inst.knobs.get("probe_channel") or {}  # single timed legacy channel (bank knob)
        dev = self.instance_dir / "dev_cases.json"
        if check_cap and not dev.exists():  # banks built before progress checks: derive it, keep the bank untouched
            dev = self.run_dir / "dev_cases.json"
            dev.write_text(json.dumps(dev_cases(self.inst)))
        self.probe = ProbeService(self.inst, self.run_dir / "probes.jsonl", placement=self.pl,
                                  public_cases=public_cases, display=self.display,
                                  instance_dir=self.instance_dir, dev_path=dev, check_cap=check_cap,
                                  salience=salience, update_trigger=update_trigger, conflict=conflict,
                                  probe_seconds=self.probe_channel.get("seconds", 0.0),
                                  probe_max_items=self.probe_channel.get("max_items"),
                                  release=self.inst.knobs.get("staged_release"))
        # Unix socket paths must be short (<108 bytes): keep them in /tmp.
        self._sockdir = Path(tempfile.mkdtemp(prefix="syncode-"))
        self.sock_path = str(self._sockdir / "probe.sock")
        self._srv = serve(self.probe, self.sock_path)
        self.started = time.time()
        (self.run_dir / "placement.json").write_text(json.dumps(
            dict(team_size=team_size, assignment_mode=assignment, track=self.inst.track,
                 **{k: v for k, v in self.pl.items() if k != "recipients"},
                 recipients={str(k): v for k, v in self.pl["recipients"].items()}), indent=1))

    def agent_name(self, i: int) -> str:
        """Canonical name of the i-th agent (0-based); pass it as SYNCODE_AGENT."""
        return self.pl["agents"][i]

    def workspace(self, name: str) -> Path:
        ws = self.run_dir / "workspaces" / name
        if not ws.exists():
            shutil.copytree(self.instance_dir / "workspace", ws)
            (ws / ".probe_socket").write_text(self.sock_path + "\n")
            tpl = Path(__file__).parent / "templates"
            for script in CLIENT_SCRIPTS:  # always the current clients: a bank may hold older copies
                shutil.copy(tpl / script, ws / script)
            if self.inst.track == "silo":
                (ws / "SPEC.md").write_text(render_shared_spec(self.inst, self.shown))
        # The probe service checks a member's own files for a knowledge-gated release.
        for agent in (self.pl["agents"] if name == "shared" else [name] if name in self.pl["agents"] else []):
            self.probe.workspaces[agent] = ws
        return ws

    def merge(self, workspaces: dict[str, Path]) -> Path:
        """Team submission from private workspaces (canonical agent -> workspace): the bank workspace with each
        stub component's file taken from its owner's workspace. No other file of any member is used."""
        out = self.run_dir / "workspaces" / "merged"
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(self.instance_dir / "workspace", out)
        for component, agent in self.pl["owner"].items():
            src = Path(workspaces[agent]) / "pipeline" / f"{component}.py"
            if src.exists():
                shutil.copy(src, out / "pipeline" / f"{component}.py")
        return out

    def task_text(self) -> str:
        return (self.instance_dir / "workspace" / "TASK.md").read_text()

    def briefing(self, i: int, workspaces: str = "shared") -> str:
        """Everything agent i should be told at start: TASK.md plus its private briefing."""
        name = self.display[self.agent_name(i)]
        return self.task_text() + "\n" + render_briefing(self.inst, self.shown, name, self.assignment_mode,
                                                          self.check_cap, self.salience, workspaces)

    def grade(self, ws: Path) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "cand"
            shutil.copytree(ws, cand, ignore=shutil.ignore_patterns("__pycache__", ".probe_socket"))
            return evaluate(cand, self.instance_dir)

    def finish(self, final_ws, extra: dict | None = None, also: dict | None = None) -> dict:
        """Grade ``final_ws`` (team submission). ``also`` maps label -> workspace for per-agent grades."""
        res = {"instance_id": self.inst.instance_id, "knobs": self.inst.knobs, "stats": self.inst.stats,
               "track": self.inst.track, "team_size": self.team_size, "assignment_mode": self.assignment_mode,
               "salience": self.salience, "update_trigger": self.update_trigger, "conflict": self.conflict,
               "components_passed_public": sorted(self.probe.passed_once),
               "wall_seconds": time.time() - self.started, "probes_used": self.probe.used,
               "env_calls": self.probe.env_calls, "checks_used": self.probe.checks_used,
               "probe_channel": self.probe_channel, "probe_wait_seconds": round(self.probe.probe_wait_seconds, 1),
               "release_seconds": (round(self.probe.released_at - self.probe.started, 1)
                                   if self.probe.release and self.probe.released_at else None),
               "updates_delivered": {a: len(v) for a, v in self.probe.delivered.items()}}
        res["grade"] = self.grade(Path(final_ws)) if final_ws else {"success": False, "error": "no submission"}
        res["success"] = res["grade"].get("success", False)
        if also:
            res["per_agent_grades"] = {k: self.grade(Path(v)) for k, v in also.items()}
        if extra:
            res.update(extra)
        (self.run_dir / "result.json").write_text(json.dumps(res, indent=1))
        self.close()
        return res

    def close(self):
        if self._srv:
            self._srv.shutdown()
            self._srv.server_close()
            self._srv = None
            shutil.rmtree(self._sockdir, ignore_errors=True)
