"""The plancraft_v1 instance kind under env_bridge: ./plancraft through the probe socket, one environment per
episode, and that environment's state graded. The PlanCraft server is a local stub with a one-move recipe; the
sandbox is real (SYNCODE_BWRAP)."""

import json
import os
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from glossogen.testing import ToolTurn, assert_no_agent_crashed, never_times_out, run_simulation
from plancraft_task import task

EXAMPLE = dict(
    id="TEST0001",
    target="stick",
    slotted_inventory={
        "10": {"type": "bamboo", "quantity": 2},
        "4": {"type": "dirt", "quantity": 1},
    },
    impossible=False,
    complexity_split="easy",
    optimal_path_length=1,
)
GOOD_MOVE = "move: from [I1] to [I2] with quantity 1"
NEEDS_BWRAP = pytest.mark.skipif(
    not os.environ.get("SYNCODE_BWRAP") and not shutil.which("bwrap"), reason="no bwrap"
)


class StubEnv(BaseHTTPRequestHandler):
    """A PlanCraft stand-in: GOOD_MOVE crafts the target, any other action is a wasted step."""

    sessions = {}

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        status, reply = 200, {}
        if self.path == "/search":
            reply = dict(text=f"Recipes to craft {body['item']}:\nrecipe 1:\nbamboo at [A1]\n")
        else:
            session = self.sessions.get(body["session"])
            if self.path == "/open":
                session = self.sessions.setdefault(
                    body["session"],
                    dict(
                        steps=0,
                        max_steps=body["max_steps"],
                        done=False,
                        success=False,
                        reason="",
                        actions=[],
                    ),
                )
            if session is None:
                status, reply = 404, dict(error="no session")
            else:
                if self.path == "/act" and session["done"]:
                    reply = dict(already_done=True)
                elif self.path == "/act":
                    session["steps"] += 1
                    session["actions"].append(body["action"])
                    if body["action"] == GOOD_MOVE:
                        session.update(done=True, success=True, reason="success")
                text = "Craft an item of type: stick\ninventory:\n - bamboo [I1] quantity 2"
                reply = dict(
                    reply,
                    text=text,
                    **{k: session[k] for k in ("steps", "max_steps", "done", "success", "reason")},
                )
                if self.path == "/state":
                    reply.update(actions=session["actions"], impossible=False, target="stick")
        payload = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):
        _ = format, args


@pytest.fixture
def stub_env(monkeypatch):
    StubEnv.sessions = {}
    server = ThreadingHTTPServer(("127.0.0.1", 0), StubEnv)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv("PLANCRAFT_ENV_URL", f"http://127.0.0.1:{server.server_port}")
    yield StubEnv.sessions
    server.shutdown()
    server.server_close()


def build_instance(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "test.small.json").write_text(json.dumps([EXAMPLE]))
    bank = task.build(
        bank=tmp_path / "bank",
        data=data,
        split="test.small",
        ids=["TEST0001"],
        max_steps=30,
        command_timeout=30,
    )
    return bank / "TEST0001"


def test_build_writes_the_task_card_tool_and_rules(tmp_path):
    instance = build_instance(tmp_path)
    assert sorted(p.name for p in (instance / "workspace").iterdir()) == ["TASK.md", "plancraft"]
    card = (instance / "workspace" / "TASK.md").read_text()
    assert "Craft an item of type: stick" in card
    assert " - dirt [B1] quantity 1\n - bamboo [I1] quantity 2" in card
    rules = json.loads((instance / "instance.json").read_text())["rules"]
    assert (
        rules["example_id"] == "TEST0001"
        and rules["max_steps"] == 30
        and rules["impossible"] is False
    )


@pytest.mark.usefixtures("stub_env")
def test_an_untouched_environment_scores_zero(tmp_path):
    instance = build_instance(tmp_path)
    result = task.evaluate(instance / "workspace", instance)
    assert result["score"] == 0.0 and result["steps"] == 0 and "error" not in result


@pytest.mark.asyncio
@pytest.mark.usefixtures("stub_env")
@NEEDS_BWRAP
async def test_episode_grades_the_environment(tmp_path, monkeypatch):
    from syncode_scenarios.env_bridge.knobs import EnvBridgeKnobs
    from syncode_scenarios.env_bridge.scenario import EnvBridgeScenario

    instance = build_instance(tmp_path)
    s = EnvBridgeScenario(
        EnvBridgeKnobs(
            instance_dir=str(instance),
            pool_agent_count=1,
            team_protocol="none",
            comms_enabled=False,
            team_harness=True,
            team_channels=["knowledge", "git"],
            serialize_commands=False,
            skill_mode="off",
            check_cap=0,
            team_action_limit=None,
        )
    )
    s.set_run_dir(tmp_path / "run")
    scripts = {
        "agent_1": [
            ToolTurn("read_notifications", {}),
            ToolTurn("bash", {"command": "./plancraft search stick"}),
            ToolTurn(
                "bash", {"command": './plancraft act "move: from [I1] to [A1] with quantity 1"'}
            ),
            ToolTurn("bash", {"command": f'./plancraft act "{GOOD_MOVE}"'}),
            ToolTurn("finish", {}),
        ]
    }
    result = await run_simulation(
        scenario=s,
        scripts=scripts,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        phase_timed_out=never_times_out,
    )
    assert_no_agent_crashed(result)
    joined = "\n".join(
        str(e.get("result", "")) for e in result.of_type(event_type="tool_result_received")
    )
    assert "steps used: 2 of 30" in joined and "Task complete" in joined
    [resolved] = result.of_type(event_type="syncode_resolved")
    assert resolved["success"] is True and resolved["grade"]["steps"] == 2
    probes = [
        json.loads(line)
        for line in (tmp_path / "run" / "syncode" / "probes.jsonl").read_text().splitlines()
    ]
    assert [p["request"]["kind"] for p in probes] == ["search", "act", "act"]


def test_team_prompt_names_the_shared_environment(tmp_path):
    from syncode_scenarios.env_bridge.knobs import EnvBridgeKnobs
    from syncode_scenarios.env_bridge.scenario import EnvBridgeScenario

    instance = build_instance(tmp_path)
    s = EnvBridgeScenario(
        EnvBridgeKnobs(
            instance_dir=str(instance),
            pool_agent_count=8,
            team_protocol="chat",
            comms_enabled=True,
            team_harness=True,
            serialize_commands=False,
            skill_mode="progressive",
            check_cap=0,
            team_action_limit=None,
        )
    )
    prompt = s.system_prompt("agent_3")
    assert "Together you complete ONE crafting task in ONE environment" in prompt
    assert "reference program" not in prompt and "Pull from and push to origin/main" not in prompt
    assert "Call finish() when the crafting task is complete or has stopped" in prompt
