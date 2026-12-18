"""The browsecomp_v1 instance kind under env_bridge: the search and browser tools through the probe socket,
ANSWER.md graded on origin/main, and agents that finished called back when main's answer changes. The retriever and
the judge are local stub servers; the sandbox is real (SYNCODE_BWRAP)."""

import asyncio
import json
import os
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from browsecomp_plus import task

from glossogen.testing import ToolTurn, assert_no_agent_crashed, never_times_out, run_simulation

QUESTION = "Which bridge opened in 1932 and was designed by an engineer born in Lyon?"
GOLD = "Pont Example"
DOCUMENTS = {
    "100": "---\ntitle: Pont Example\n---\nThe Pont Example opened to traffic in 1932.",
    "200": "Its engineer was born in Lyon.",
    "300": "---\ntitle: Long history\n---\n"
    + "\n".join(f"Paragraph {i} about bridges." for i in range(300))
    + "\nThe acknowledgements thank Dr Gostick for the laughs.\n",
}
GOOD_ANSWER = """Explanation: [100] opened to traffic in 1932; [200] its engineer was born in Lyon.
Exact Answer: Pont Example
Confidence: 80%
"""
OTHER_ANSWER = GOOD_ANSWER.replace("Exact Answer: Pont Example", "Exact Answer: Pont Other")
NEEDS_BWRAP = pytest.mark.skipif(
    not os.environ.get("SYNCODE_BWRAP") and not shutil.which("bwrap"), reason="no bwrap"
)


class StubHandler(BaseHTTPRequestHandler):
    """/search returns every document; /get_document knows DOCUMENTS; /chat/completions judges by substring."""

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        status, reply = 200, {}
        if self.path == "/search":
            reply = dict(
                hits=[
                    dict(docid=d, score=1.0, snippet=t, url=f"https://example.org/{d}")
                    for d, t in DOCUMENTS.items()
                ][: body["k"]]
            )
        elif self.path == "/get_document":
            if body["docid"] not in DOCUMENTS:
                status, reply = 404, dict(detail="no such docid")
            else:
                reply = dict(
                    docid=body["docid"],
                    text=DOCUMENTS[body["docid"]],
                    url=f"https://example.org/{body['docid']}",
                )
        elif self.path == "/v1/chat/completions":
            prompt = body["messages"][0]["content"]
            response = prompt.split("[response]:", 1)[1].split("[correct_answer]:", 1)[0]
            verdict = "yes" if f"Exact Answer: {GOLD}" in response else "no"
            text = f"extracted_final_answer: x\n\nreasoning: stub\n\ncorrect: {verdict}\n\nconfidence: 80"
            reply = dict(choices=[dict(message=dict(content=text))])
        payload = json.dumps(reply).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format, *args):
        _ = format, args


@pytest.fixture
def stub_services(monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), StubHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    monkeypatch.setenv("BCP_RETRIEVAL_URL", url)
    monkeypatch.setenv("SYNCODE_JUDGE_BASE_URL", url + "/v1")
    monkeypatch.setenv("SYNCODE_JUDGE_MODEL", "stub-judge")
    yield url
    server.shutdown()
    server.server_close()


def build_bank(tmp_path, tools):
    truth = tmp_path / "truth.jsonl"
    truth.write_text(json.dumps(dict(query_id="7", query=QUESTION, answer=GOLD)) + "\n")
    bank = task.build(
        bank=tmp_path / "bank", ground_truth=truth, query_ids=["7"], command_timeout=30, tools=tools
    )
    return bank / "q7"


def push(text, message):
    return (
        f"git pull -q --rebase origin main; cat > ANSWER.md <<'EOF'\n{text}EOF\n"
        f"git add -A && git commit -qm '{message}' && git push -q origin main"
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("stub_services")
@NEEDS_BWRAP
async def test_search_episode_grades_the_answer_on_main(tmp_path, monkeypatch):
    from syncode_scenarios.env_bridge.knobs import EnvBridgeKnobs
    from syncode_scenarios.env_bridge.scenario import EnvBridgeScenario

    instance = build_bank(tmp_path, tools="search")
    assert sorted(p.name for p in (instance / "workspace").iterdir()) == ["TASK.md", "search"]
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
            ToolTurn("bash", {"command": './search "bridge 1932"'}),
            ToolTurn("bash", {"command": push(GOOD_ANSWER, "answer")}),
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
    assert "[100] score 1.0000" in joined
    [resolved] = result.of_type(event_type="syncode_resolved")
    assert resolved["success"] is True and resolved["grade"]["correct"] is True
    probes = [
        json.loads(line)
        for line in (tmp_path / "run" / "syncode" / "probes.jsonl").read_text().splitlines()
    ]
    assert [p["request"]["kind"] for p in probes] == ["search"]
    assert probes[0]["response"]["docids"] == ["100", "200", "300"]


def test_a_missing_answer_scores_zero_without_a_grading_error(tmp_path):
    instance = build_bank(tmp_path, tools="search")
    result = task.evaluate(instance / "workspace", instance)
    assert result["missing_answer"] is True and result["score"] == 0.0 and "error" not in result


def test_skill_pack_renders_for_a_team(tmp_path):
    from syncode_scenarios.env_bridge.knobs import EnvBridgeKnobs
    from syncode_scenarios.env_bridge.scenario import EnvBridgeScenario

    instance = build_bank(tmp_path, tools="browser")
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
            virtual_clock=True,
            virtual_round_seconds=1800,
        )
    )
    prompt = s.system_prompt("agent_3")
    assert "Together you deliver ONE ANSWER.md" in prompt
    assert "[DOCID] SUPPORTING WORDS" in prompt
    assert "reference program" not in prompt
    shown = s.skills.require("agent_3", "verification")
    assert any("rewrite ANSWER.md and push it" in x["text"] for x in shown)
    assert [t for t, rx in s.skill_triggers if rx.search('./search "x"')] == ["exploration"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("stub_services")
@NEEDS_BWRAP
async def test_agents_that_finished_on_another_answer_are_called_back(tmp_path, monkeypatch):
    from syncode_scenarios.env_bridge.knobs import EnvBridgeKnobs
    from syncode_scenarios.env_bridge.scenario import EnvBridgeScenario

    instance = build_bank(tmp_path, tools="search")
    s = EnvBridgeScenario(
        EnvBridgeKnobs(
            instance_dir=str(instance),
            pool_agent_count=2,
            team_protocol="chat",
            comms_enabled=True,
            team_harness=True,
            serialize_commands=False,
            skill_mode="off",
            check_cap=0,
            team_action_limit=None,
        )
    )
    s.set_run_dir(tmp_path / "run")
    assert "called back" not in s.system_prompt(
        "agent_1"
    )  # the prompt is t8's: only a woken agent is told

    # Each push waits until the teammate it should reach has parked in finish(), so the order is the script's.
    parked = {seat: asyncio.Event() for seat in s.seats}
    gates = {"push other": "agent_1", "push revert": "agent_2"}
    parse_wait_until, run_command = s.parse_wait_until, s._run_command

    def wait_until(agent_id, until):
        condition = parse_wait_until(agent_id=agent_id, until=until)
        if until == {"finished": True}:
            parked[agent_id].set()
        return condition

    async def gated_run(agent_id, command):
        for mark, seat in gates.items():
            if mark in command:
                await parked[seat].wait()
        return await run_command(agent_id, command)

    monkeypatch.setattr(s, "parse_wait_until", wait_until)
    monkeypatch.setattr(s, "_run_command", gated_run)

    scripts = {
        "agent_1": [
            ToolTurn("read_notifications", {}),
            ToolTurn("bash", {"command": push(GOOD_ANSWER, "push good")}),
            ToolTurn("finish", {}),
            # called back once agent_2 replaces the answer
            ToolTurn(
                "send", {"text": "Pont Other is wrong: [100] says Pont Example opened in 1932"}
            ),
            ToolTurn("bash", {"command": push(GOOD_ANSWER, "push revert")}),
            ToolTurn("finish", {}),
        ],
        "agent_2": [
            ToolTurn("read_notifications", {}),
            ToolTurn("bash", {"command": push(OTHER_ANSWER, "push other")}),
            ToolTurn("finish", {}),
            # called back once agent_1 reverts it
            ToolTurn("finish", {}),
        ],
    }
    result = await run_simulation(
        scenario=s,
        scripts=scripts,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        phase_timed_out=never_times_out,
    )
    assert_no_agent_crashed(result)
    outputs = {
        a: "\n".join(
            str(e.get("result", ""))
            for e in result.of_type(event_type="tool_result_received")
            if e.get("agent_id") == a
        )
        for a in s.seats
    }
    assert (
        "It was 'Pont Example' when you finished and is now 'Pont Other' (agent_2: push other)"
        in outputs["agent_1"]
    )
    assert (
        "It was 'Pont Other' when you finished and is now 'Pont Example' (agent_1: push revert)"
        in outputs["agent_2"]
    )
    [resolved] = result.of_type(event_type="syncode_resolved")
    assert resolved["trigger"] == "all_agents_finished"
    assert resolved["grade"]["correct"] is True
    summary = json.loads(Path(tmp_path / "run" / "syncode" / "result.json").read_text())
    woken = [
        (e["agent"], e["answer"], e["new_answer"])
        for e in summary["wake_log"]
        if e["event"] == "woken"
    ]
    assert woken == [
        ("agent_1", "Pont Example", "Pont Other"),
        ("agent_2", "Pont Other", "Pont Example"),
    ]


@pytest.mark.usefixtures("stub_services")
def test_browser_tools_render_pages_and_find_text_past_the_first_window():
    rules = dict(tools="browser", search_k=5)
    found = task.behavior(dict(kind="browse_search", query="bridge", topn=2), rules)
    assert found["docids"] == ["100", "200"]
    assert (
        "[0] Pont Example  (docid 100" in found["stdout"]
        and "https://example.org/100" in found["stdout"]
    )
    opened = task.behavior(dict(kind="browse_open", docid="300", loc=0, num_lines=5), rules)
    assert "lines 0-4 of" in opened["stdout"] and "L0: ---" in opened["stdout"]
    hit = task.behavior(dict(kind="browse_find", docid="300", pattern="GOSTICK"), rules)
    assert hit["matches"] == 1 and "Dr Gostick" in hit["stdout"]
    line = int(hit["stdout"].split("match at L")[1].split(":")[0])
    assert line > 300
    late = task.behavior(dict(kind="browse_open", docid="300", loc=line, num_lines=2), rules)
    assert "Gostick" in late["stdout"]
    assert (
        task.behavior(dict(kind="browse_open", docid="300", loc=10_000, num_lines=5), rules)[
            "returncode"
        ]
        == 1
    )
    assert (
        task.behavior(dict(kind="browse_open", docid="999", loc=0, num_lines=5), rules)[
            "returncode"
        ]
        == 1
    )
    # the official-setting instances answer no browser requests
    assert (
        task.behavior(dict(kind="browse_search", query="bridge"), dict(tools="search"))[
            "returncode"
        ]
        == 2
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("stub_services")
@NEEDS_BWRAP
async def test_browser_commands_keep_state_between_bash_calls(tmp_path, monkeypatch):
    from syncode_scenarios.env_bridge.knobs import EnvBridgeKnobs
    from syncode_scenarios.env_bridge.scenario import EnvBridgeScenario

    instance = build_bank(tmp_path, tools="browser")
    assert sorted(p.name for p in (instance / "workspace").iterdir()) == [
        "TASK.md",
        "find",
        "open",
        "search",
    ]
    assert "./open R [-l LINE] [-k LINES]" in (instance / "workspace/TASK.md").read_text()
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
            ToolTurn("bash", {"command": "./find gostick; echo rc=$?"}),
            ToolTurn(
                "bash", {"command": './search "long history of bridges" -n 3 && ./open 2 -k 3'}
            ),
            ToolTurn("bash", {"command": "./find gostick"}),
            ToolTurn("bash", {"command": "./open --docid 100"}),
            ToolTurn("bash", {"command": push(GOOD_ANSWER, "answer")}),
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
    assert "nothing is open" in joined and "rc=2" in joined
    assert "docid 300: Long history" in joined and "lines 0-2 of" in joined
    assert "Dr Gostick" in joined
    assert "docid 100: Pont Example" in joined
    [resolved] = result.of_type(event_type="syncode_resolved")
    assert resolved["grade"]["correct"] is True
