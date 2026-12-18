"""Environment service behind probe.py, run_tests.py and inbox.py.

Answers legacy-endpoint probes from the private spec under a team-wide cap, serves each agent the public examples
it may see, and delivers mid-run requirement updates. In the silo track probe access and example visibility are
per agent; the caller is identified by SYNCODE_AGENT (any name ending in its 1-based index: agent_2, A2, worker-2).
Every call through this service is an "env call"; an update is delivered on its recipient's first env call after
the team has made ``after_env_calls`` of them, appended to that call's output.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import socketserver
import tempfile
import threading
import time
from pathlib import Path

from . import primitives as P
from .evaluate import evaluate
from .task import Instance, render_update, stale_value

PROGRESS_FALLBACK_ENV_CALLS = 40
"""With update_trigger="progress", an update whose component never reports passing is delivered after this many
team env calls."""


_ARG_SHAPES = {  # type tag -> (check, description, JSON example of one argument)
    P.LINES: (lambda a: isinstance(a, list) and all(isinstance(x, str) for x in a),
              "a list of strings (input lines)", '["line one", "line two"]'),
    P.RECS: (lambda a: isinstance(a, list) and all(isinstance(x, dict) for x in a),
             "a list of record objects", '[{"tenant": "acme", "id": "e1", "ts": 5, "amt": 1, "cur": "USD"}]'),
    P.RATES: (lambda a: isinstance(a, dict), "an object", '{"EUR": [3, 2]}'),
    P.POLICY: (lambda a: isinstance(a, dict), "an object", '{"acme": 10}'),
    P.TABLE: (lambda a: isinstance(a, dict), "an object", '{"acme": 7}'),
}


def _shape_error(c, args) -> str | None:
    """Why ``args`` cannot be a call of component ``c`` (None if the shape fits).

    The arguments are a JSON list holding one value per function parameter. A probe such as
    `probe.py parse_events_1 '["a,b,c"]'` passes a string where the list of lines belongs; the legacy
    function would iterate its characters and return an empty result."""
    sig = P.SIGNATURES.get(c.kind)
    if sig is None:
        return None
    if not isinstance(args, list):
        return "the arguments must be a JSON list with one value per parameter."
    tags = [P.RECS] * len(args) if sig[0] is None else sig[0]
    example = "[" + ", ".join(_ARG_SHAPES[t][2] for t in tags) + "]"
    if len(args) != len(tags):
        return (f"{c.name} takes {len(tags)} argument(s) but the probe passed {len(args)}. "
                f"The JSON list holds one value per parameter, e.g. '{example}'.")
    for i, (a, t) in enumerate(zip(args, tags), 1):
        check, what, _ = _ARG_SHAPES[t]
        if not check(a):
            got = type(a).__name__.replace("str", "string").replace("dict", "object")
            return (f"argument {i} of {c.name} must be {what}, but it is a {got}. The JSON list holds one value "
                    f"per parameter, so a probe of {c.name} looks like '{example}'.")
    return None


def canonical_agent(name: str | None) -> str | None:
    m = re.search(r"(\d+)\s*$", name or "")
    return f"agent_{int(m.group(1))}" if m else None


class ProbeService:
    def __init__(self, inst: Instance, log_path: Path | None = None, placement: dict | None = None,
                 public_cases: dict | None = None, display: dict | None = None,
                 instance_dir: Path | None = None, dev_path: Path | None = None, check_cap: int = 0,
                 salience: str = "implicit", update_trigger: str = "env_calls", conflict: bool = False,
                 probe_seconds: float = 0.0, probe_max_items: int | None = None, release: dict | None = None):
        self.inst = inst
        # Staged release: release["components"] (contracts, examples, endpoints) are withheld until every
        # release["after_passed"] component has passed its public examples, or release["fallback_seconds"] after
        # the start. Then every agent gets release["notice"] (default: the text) on its next env call, and inbox.py
        # shows release["text"].
        # With release["gate_cases"] (rule-distinguishing inputs of the first stream) the progress trigger also
        # requires knowledge: once the after_passed components have passed their public examples, the release
        # opens only when the reporting agent's workspace reproduces the legacy behaviour on gate_cases.
        self.release = release
        self.released_at = None if release else time.time()
        self.release_seen: set[str] = set()
        self.workspaces: dict[str, Path] = {}  # canonical agent -> its workspace (Episode.workspace registers)
        self._gate_results: dict[str, bool] = {}  # hash of the gated files -> passed
        self.started = time.time()
        # Single legacy channel: with probe_seconds > 0 the team's probes run one at a time, first come first
        # served, each holding the channel for probe_seconds of real time. probe_max_items caps every list/map
        # argument of a probe; an oversized probe is refused before queueing and is not charged.
        self.probe_seconds, self.probe_max_items = probe_seconds, probe_max_items
        self._chan = threading.Condition()
        self._next_ticket = 0
        self._serving = 0
        self.probe_wait_seconds = 0.0
        self.display = display or {}
        self.instance_dir, self.dev_path, self.check_cap = instance_dir, dev_path, check_cap
        self.salience = salience
        self.update_trigger, self.conflict = update_trigger, conflict
        self.passed_once: set[str] = set()  # components some agent has reported passing their public examples
        self.stale_delivered: set[int] = set()
        self.checks_used = 0
        self.last_check: dict[str, dict] = {}  # agent -> {"hash", "result"}: for the per-agent change figure
        self.check_cache: dict[str, dict] = {}  # code hash -> result; identical code is never charged twice
        self.pl = placement
        self.public_cases = public_cases
        self.used = 0
        self.env_calls = 0
        self.delivered: dict[str, list[int]] = {}
        self.lock = threading.Lock()
        self.log_path = log_path
        self.allowed = {c.name for c in inst.comps() if c.hidden}
        self.silo = inst.track == "silo" and placement is not None

    # ------------------------------------------------------------------ helpers
    def _log(self, rec: dict):
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    def _due(self, i: int) -> bool:
        u = self.inst.updates[i]
        if self.update_trigger == "progress":
            return u["component"] in self.passed_once or self.env_calls >= PROGRESS_FALLBACK_ENV_CALLS
        return self.env_calls >= u["after_env_calls"]

    def _notices(self, agent: str | None) -> list[str]:
        """Deliver due updates to ``agent``; called with the lock held after counting the env call."""
        self._maybe_release()
        if not self.pl or agent is None:
            return []
        out = []
        if self.release and self.released_at is not None and agent not in self.release_seen:
            self.release_seen.add(agent)
            out.append(self.release.get("notice", self.release["text"]))
            self._log({"t": time.time(), "op": "release_delivered", "agent": agent})
        for i, u in enumerate(self.inst.updates):
            # Conflict mode: the component's owner gets a stale v1 notice at the same moment.
            owner = self.pl["owner"].get(u["component"])
            if self.conflict and owner == agent and i not in self.stale_delivered and self._due(i):
                self.stale_delivered.add(i)
                out.append(render_update(self.inst, u, version=1, value=stale_value(self.inst, u)))
                self._log({"t": time.time(), "op": "stale_update_delivered", "agent": agent, "update": i,
                           "env_calls": self.env_calls})
            if self.pl["recipients"].get(i) != agent or i in self.delivered.get(agent, []):
                continue
            if self._due(i):
                self.delivered.setdefault(agent, []).append(i)
                out.append(self._update_text(i))
                self._log({"t": time.time(), "op": "update_delivered", "agent": agent, "update": i,
                           "env_calls": self.env_calls})
        return out

    def _update_text(self, i: int) -> str:
        u = self.inst.updates[i]
        owner = None
        if self.salience == "explicit" and self.pl:
            o = self.pl["owner"].get(u["component"])
            if o and o != self.pl["recipients"].get(i):
                owner = self.display.get(o, o)
        return render_update(self.inst, u, owner, version=2 if self.conflict else None)

    def _maybe_release(self):
        """Open a staged release once its condition holds; call with the lock held."""
        if self.released_at is not None:
            return
        r = self.release
        progress = set(r["after_passed"]) <= self.passed_once and not r.get("gate_cases")
        if progress or time.time() - self.started >= r["fallback_seconds"]:
            self._open_release("progress" if progress else "fallback")

    def _open_release(self, trigger: str, agent: str | None = None):
        """Open the staged release now; call with the lock held."""
        self.released_at = time.time()
        self._log({"t": self.released_at, "op": "release", "after_seconds": round(self.released_at - self.started, 1),
                   "trigger": trigger, "agent": agent})

    def _gate_passes(self, ws: Path) -> bool:
        """Whether the gated components in ``ws`` reproduce the legacy behaviour on the gate cases."""
        cases = self.release["gate_cases"]
        names = sorted({c["component"] for c in cases})
        digest = hashlib.sha256()
        for name in names:
            f = ws / "pipeline" / f"{name}.py"
            digest.update(name.encode() + b"\0" + (f.read_bytes() if f.exists() else b"") + b"\0")
        key = digest.hexdigest()
        if key not in self._gate_results:
            with tempfile.TemporaryDirectory() as tmp:
                cand, path = Path(tmp) / "cand", Path(tmp) / "gate_cases.json"
                shutil.copytree(ws, cand, ignore=shutil.ignore_patterns("__pycache__", ".probe_socket"))
                path.write_text(json.dumps({"local": cases, "integration": []}))
                g = evaluate(cand, self.instance_dir, cases_path=path)
            self._gate_results[key] = all(g.get("component_scores", {}).get(n) == 1.0 for n in names)
        return self._gate_results[key]

    def _is_released(self, component: str) -> bool:
        return self.released_at is not None or component not in self.release["components"]

    def _caller(self, agent: str) -> str | None:
        if self.pl and len(self.pl["agents"]) == 1:
            return self.pl["agents"][0]
        return canonical_agent(agent)

    # ------------------------------------------------------------------ operations
    def _refusal(self, component: str, args, who: str | None) -> str | None:
        """Why a probe is refused without being charged (None if it would run). Call with the lock held."""
        right = (self.pl or {}).get("probe_rights", {}).get(component)
        self._maybe_release()
        if not self._is_released(component):
            return (f"the legacy {component} endpoint belongs to a data feed that is not onboarded yet. "
                    f"Nothing was charged.")
        if component not in self.allowed:
            return f"no legacy endpoint for {component!r}; probe-able: {sorted(self.allowed)}"
        if self.silo and right is not None and who != right:
            shown = lambda a: self.display.get(a, a)
            return (f"you ({shown(who)}) have no access to the legacy {component} endpoint; "
                    f"access is held by {shown(right)}")
        if self.used >= self.inst.probe_cap:
            return "probe allowance exhausted"
        shape = _shape_error(self.inst.comp(component), args)
        if shape:
            return shape + " Nothing was charged."
        if self.probe_max_items and isinstance(args, list):
            for a in args:
                if isinstance(a, (list, dict)) and len(a) > self.probe_max_items:
                    return (f"the legacy system accepts at most {self.probe_max_items} item(s) per argument; "
                            f"got {len(a)}. Nothing was charged.")
        return None

    def query(self, component: str, args, agent: str = "") -> dict:
        """Probe the legacy implementation of ``component``, waiting for the single channel if it has one."""
        if self.probe_seconds <= 0:
            return self._answer(component, args, agent)
        with self.lock:
            refused = self._refusal(component, args, self._caller(agent)) is not None
        if refused:  # refused probes never queue
            return self._answer(component, args, agent)
        with self._chan:
            ticket = self._next_ticket
            self._next_ticket += 1
            queued = time.time()
            while self._serving != ticket:
                self._chan.wait()
            waited = time.time() - queued
        try:
            time.sleep(self.probe_seconds)
            return self._answer(component, args, agent, waited)
        finally:
            with self._chan:
                self._serving += 1
                self._chan.notify_all()

    def _answer(self, component: str, args, agent: str = "", waited: float | None = None) -> dict:
        with self.lock:
            who = self._caller(agent)
            self.env_calls += 1
            rec = {"t": time.time(), "op": "probe", "agent": agent, "component": component, "args": args}
            refusal = self._refusal(component, args, who)
            if refusal:
                resp = {"ok": False, "error": refusal}
            else:
                self.used += 1
                c = self.inst.comp(component)
                try:
                    if not isinstance(args, list):
                        raise TypeError("arguments must be a JSON list")
                    if c.kind == "convert" and len(args) == 2 and isinstance(args[1], dict):
                        args = [args[0], {k: tuple(v) for k, v in args[1].items()}]
                    out = P.oracle(c.kind, c.rules, c.params, *args)
                    resp = {"ok": True, "result": json.loads(json.dumps(out))}
                except Exception as e:  # malformed probe input still costs a probe
                    resp = {"ok": False, "error": f"legacy system rejected the input: {type(e).__name__}: {e}"}
            resp["remaining"] = self.inst.probe_cap - self.used
            if waited is not None:
                self.probe_wait_seconds += waited
                resp["channel"] = {"waited_s": round(waited, 1), "probe_s": self.probe_seconds}
            resp["notices"] = self._notices(who)
            rec.update(resp)
            self._log(rec)
            return resp

    def cases(self, agent: str = "") -> dict:
        """Public examples visible to ``agent``: its held components plus the end-to-end examples."""
        with self.lock:
            who = self._caller(agent)
            self.env_calls += 1
            cases = self.public_cases or {"local": [], "integration": []}
            self._maybe_release()
            cases = {"local": [c for c in cases["local"] if self._is_released(c["component"])],
                     "integration": cases["integration"]}
            if self.silo:
                held = set(self.pl["holds"].get(who, []))
                cases = {"local": [c for c in cases["local"] if c["component"] in held],
                         "integration": cases["integration"]}
            resp = {"ok": True, "cases": cases, "notices": self._notices(who)}
            self._log({"t": time.time(), "op": "cases", "agent": agent, "n_local": len(cases["local"]),
                       "notices": resp["notices"]})
            return resp

    def inbox(self, agent: str = "") -> dict:
        """Every update delivered to ``agent`` so far (including any that just became due)."""
        with self.lock:
            who = self._caller(agent)
            self.env_calls += 1
            fresh = self._notices(who)
            got = [self._update_text(i) for i in self.delivered.get(who, [])]
            if self.release and who in self.release_seen:
                got.insert(0, self.release["text"])
            self._log({"t": time.time(), "op": "inbox", "agent": agent, "n": len(got)})
            return {"ok": True, "updates": got, "notices": fresh}

    def check(self, agent: str = "", files: dict | None = None) -> dict:
        """Score the caller's pipeline files on the development set (optional progress feedback)."""
        with self.lock:
            who = self._caller(agent)
            self.env_calls += 1
            notices = self._notices(who)
            if not self.check_cap or self.dev_path is None:
                return {"ok": False, "error": "progress checks are not enabled in this episode", "notices": notices}
            files = {k: v for k, v in (files or {}).items()
                     if re.fullmatch(r"\w+\.py", k) and k != "runner.py" and isinstance(v, str)}
            digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
            prev = self.last_check.get(who)
            if digest in self.check_cache:
                result = self.check_cache[digest]
                delta = round(result["score"] - prev["result"]["score"], 4) if prev else None
                self.last_check[who] = {"hash": digest, "result": result}
                resp = dict(result, ok=True, unchanged=True, delta=delta,
                            remaining=self.check_cap - self.checks_used, notices=notices)
                self._log({"t": time.time(), "op": "check", "agent": agent, "unchanged": True})
                return resp
            if self.checks_used >= self.check_cap:
                return {"ok": False, "error": "progress-check allowance exhausted", "notices": notices}
            self.checks_used += 1
        # Grade outside the lock: other agents' probes need not wait for a test run.
        with tempfile.TemporaryDirectory() as tmp:
            cand = Path(tmp) / "cand"
            shutil.copytree(self.instance_dir / "reference", cand)
            for name, code in files.items():
                (cand / "pipeline" / name).write_text(code)
            for c in self.inst.comps():  # a component the caller did not send is graded as its stub
                if f"{c.name}.py" not in files and not c.prefilled:
                    shutil.copy(self.instance_dir / "workspace" / "pipeline" / f"{c.name}.py", cand / "pipeline")
            g = evaluate(cand, self.instance_dir, cases_path=self.dev_path)
        comp = g.get("component_scores", {})
        score = (sum(comp.values()) + g.get("integration_score", 0.0)) / (len(comp) + 1) if comp else 0.0
        result = {"score": round(score, 4), "component_scores": {k: round(v, 3) for k, v in comp.items()},
                  "integration_score": round(g.get("integration_score", 0.0), 3)}
        with self.lock:
            delta = round(score - prev["result"]["score"], 4) if prev else None
            self.last_check[who] = {"hash": digest, "result": result}
            self.check_cache[digest] = result
            resp = dict(result, ok=True, unchanged=False, delta=delta, remaining=self.check_cap - self.checks_used,
                        notices=notices)
            self._log({"t": time.time(), "op": "check", "agent": agent, **result, "delta": delta})
            return resp

    def report(self, agent: str = "", passed=None) -> dict:
        """run_tests.py reports which components passed all their public examples (progress trigger)."""
        with self.lock:
            who = self._caller(agent)
            fresh = [c for c in (passed or []) if isinstance(c, str) and c not in self.passed_once]
            self.passed_once.update(fresh)
            if fresh:
                self._log({"t": time.time(), "op": "progress", "agent": agent, "passed": fresh})
            r = self.release
            ws = self.workspaces.get(who)
            gate = (r is not None and r.get("gate_cases") and self.released_at is None and ws is not None
                    and set(r["after_passed"]) <= self.passed_once
                    and set(r["after_passed"]) & set(passed or []))
        if gate:  # grade outside the lock: other agents' probes need not wait for it
            ok = self._gate_passes(ws)
            with self.lock:
                self._log({"t": time.time(), "op": "release_gate", "agent": agent, "passed": ok})
                if ok and self.released_at is None:
                    self._open_release("knowledge", who)
        with self.lock:
            return {"ok": True, "notices": self._notices(who)}

    def handle(self, req: dict) -> dict:
        op = req.get("op", "probe")
        agent = req.get("agent", "")
        if op == "probe":
            return self.query(req.get("component", ""), req.get("args"), agent)
        if op == "cases":
            return self.cases(agent)
        if op == "inbox":
            return self.inbox(agent)
        if op == "report":
            return self.report(agent, req.get("passed"))
        if op == "check":
            return self.check(agent, req.get("files"))
        return {"ok": False, "error": f"unknown op {op!r}"}


class _Handler(socketserver.StreamRequestHandler):
    def handle(self):
        line = self.rfile.readline()
        try:
            resp = self.server.svc.handle(json.loads(line))
        except Exception as e:
            resp = {"ok": False, "error": f"bad request: {e}"}
        self.wfile.write(json.dumps(resp).encode() + b"\n")


class _Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def serve(svc: ProbeService, sock_path: str) -> _Server:
    """Start a background Unix-socket server; returns it (call .shutdown())."""
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    srv = _Server(sock_path, _Handler)
    srv.svc = svc
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
