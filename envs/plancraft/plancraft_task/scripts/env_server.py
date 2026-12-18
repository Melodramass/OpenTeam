"""HTTP server holding PlanCraft environments, one per episode session, for the plancraft_v1 instance kind.

It needs the `plancraft` package (pip install plancraft==0.4.9), so it runs in its own Python environment, as the
BrowseComp-Plus retriever does:

    /path/to/plancraft-venv/bin/python -I env_server.py --port 8095

Every request is a JSON POST and every reply JSON:
  /open   {session, split, example_id, max_steps}  creates the session's environment (no-op when it exists)
  /obs    {session}                                the target and current inventory
  /act    {session, action}                        one PlanCraft step: "move: ...", "smelt: ..." or "impossible: ..."
  /search {item}                                   the recipes for an item (PlanCraft's gold search tool)
  /state  {session}                                success, steps used and the actions taken, for grading
GET /health answers {"ok": true}. Requests are served one at a time (one lock), so a team's actions on one
environment apply in the order they arrive.
"""

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from plancraft.environment.actions import (
    ImpossibleActionHandler,
    MoveActionHandler,
    SmeltActionHandler,
)
from plancraft.environment.search import gold_search_recipe
from plancraft.simple import PlancraftGymWrapper, get_plancraft_examples

LOCK = threading.Lock()
EXAMPLES = {}  # split -> {example id: PlancraftExample}
SESSIONS = {}  # session -> Session


class Session:
    """One PlanCraft environment and what has been done to it."""

    def __init__(self, example, max_steps):
        self.example = example
        self.env = PlancraftGymWrapper(
            example,
            actions=[MoveActionHandler(), SmeltActionHandler(), ImpossibleActionHandler()],
            max_steps=max_steps,
            resolution="low",
            use_text_inventory=True,
        )
        observation, _, _, _, _ = self.env.step(None)
        self.text = observation["text"]
        self.done = False
        self.reason = ""
        self.actions = []

    def status(self):
        return dict(
            text=self.text,
            steps=self.env.current_step,
            max_steps=self.env.max_steps,
            done=self.done,
            success=bool(self.env.success),
            reason=self.reason,
        )


def example(split, example_id):
    if split not in EXAMPLES:
        EXAMPLES[split] = {e.id: e for e in get_plancraft_examples(split)}
    return EXAMPLES[split][example_id]


def handle(path, body):
    """The reply to one request: (HTTP status, JSON body)."""
    if path == "/search":
        return 200, dict(text=gold_search_recipe(str(body.get("item", "")).strip()))
    session = str(body.get("session", ""))
    if path == "/open":
        if session not in SESSIONS:
            SESSIONS[session] = Session(
                example(split=body["split"], example_id=body["example_id"]), int(body["max_steps"])
            )
        return 200, SESSIONS[session].status()
    if session not in SESSIONS:
        return 404, dict(error=f"no session {session!r}")
    s = SESSIONS[session]
    if path == "/obs":
        return 200, s.status()
    if path == "/state":
        return 200, dict(
            s.status(), actions=s.actions, impossible=s.example.impossible, target=s.example.target
        )
    if path == "/act":
        action = str(body.get("action", "")).strip()
        if s.done:
            return 200, dict(s.status(), already_done=True)
        observation, _, terminated, truncated, info = s.env.step(action)
        s.actions.append(action)
        s.text = observation["text"]
        if terminated or truncated:
            s.done = True
            s.reason = info.get("reason", "")
        return 200, s.status()
    return 404, dict(error=f"unknown path {path}")


class Handler(BaseHTTPRequestHandler):
    def _reply(self, status, reply):
        payload = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/health":
            self._reply(200, dict(ok=True, sessions=len(SESSIONS)))
        else:
            self._reply(404, dict(error="unknown path"))

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        try:
            with LOCK:
                status, reply = handle(self.path, body)
        except Exception as e:  # a bad request must not take the server down
            status, reply = 500, dict(error=f"{type(e).__name__}: {e}")
        self._reply(status, reply)

    def log_message(self, format, *args):
        _ = format, args


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8095)
    a = ap.parse_args()
    server = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"plancraft env server on http://{a.host}:{a.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
