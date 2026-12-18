"""external_program_v2 end to end, on a node with Apptainer and a built cleanroom work directory.

Skipped unless PB_CLEANROOM_WORK names a work directory with the ctags image, the evaluator (gold_eval.sh
run once) and the staged documents, and `apptainer` is on PATH.
"""

import json
import os
import shutil
import subprocess
import tarfile
import time
from pathlib import Path

import pytest

from glossogen.team_workspace.sandbox_command import SandboxMounts, run_argv, sandbox_argv
from glossogen.testing import ToolTurn, assert_no_agent_crashed, never_times_out, run_simulation
from programbench import cleanroom_program
from syncode_scenarios.env_bridge.knobs import EnvBridgeKnobs
from syncode_scenarios.env_bridge.scenario import EnvBridgeScenario

WORK = Path(os.environ.get("PB_CLEANROOM_WORK", "/nonexistent"))
NEEDED = (
    WORK / "ctags" / "ctags_cleanroom_arm64.sif",
    WORK / "ctags" / "files",
    WORK / "pbenv" / "bin" / "programbench",
    WORK / "images.json",
)
pytestmark = pytest.mark.skipif(
    shutil.which("apptainer") is None or not all(p.exists() for p in NEEDED),
    reason="needs apptainer and a cleanroom work directory (PB_CLEANROOM_WORK)",
)


def git(*args: str, cwd: Path) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def test_commands_run_offline_in_the_task_image(tmp_path: Path) -> None:
    origin = tmp_path / "origin.git"
    git("init", "-q", "--bare", "-b", "main", str(origin), cwd=tmp_path)
    clone = tmp_path / "clone"
    git("clone", "-q", str(origin), str(clone), cwd=tmp_path)
    git("config", "user.email", "a@b", cwd=clone)
    git("config", "user.name", "a", cwd=clone)
    mounts = SandboxMounts(
        clone=clone,
        origin=origin,
        team_view=None,
        team_socket=None,
        team_bin=None,
        tmp=tmp_path / "tmp",
        env_sockets={},
        reference=None,
        data_room=None,
        image=WORK / "ctags" / "ctags_cleanroom_arm64.sif",
        overlay=tmp_path / "overlay",
        read_only={},
        path_dirs=(),
        devices=(),
        read_write={},
    )

    def run(command: str, timeout: int) -> dict[str, object]:
        argv = sandbox_argv(command=command, mounts=mounts, env={})
        return run_argv(argv=argv, cwd=clone, env=dict(os.environ), timeout=timeout, limit=20000)

    out = run(
        "pwd; /opt/pbench/executable --version | head -1; cat /opt/pbench/executable > /dev/null 2>&1 "
        "|| echo cannot-read; timeout 3 bash -c '</dev/tcp/1.1.1.1/443' 2>/dev/null && echo ONLINE "
        "|| echo OFFLINE",
        timeout=60,
    )["output"]
    assert "/workspace" in str(out) and "Universal Ctags" in str(out)
    assert "cannot-read" in str(out) and "OFFLINE" in str(out)
    run("echo kept > /tmp/a; touch /usr/local/cargo/kept", timeout=60)
    assert "kept" in str(run("cat /tmp/a; ls /usr/local/cargo", timeout=60)["output"])
    pushed = run(
        "echo x > f && git add f && git commit -qm f && git push -q origin HEAD:main && echo pushed",
        timeout=60,
    )
    assert "pushed" in str(pushed["output"])
    assert git("log", "--format=%s", "main", cwd=origin).strip() == "f"
    built = run(
        "cargo new -q --vcs none hello && cd hello && cargo build -q --offline && ./target/debug/hello",
        timeout=300,
    )
    assert "Hello, world!" in str(built["output"])
    started = time.monotonic()
    killed = run("sleep 300 & sleep 301", timeout=5)
    assert killed["returncode"] == 124 and time.monotonic() - started < 60
    left = subprocess.run(["pgrep", "-u", str(os.getuid()), "-f", "sleep 30[01]"], capture_output=True)
    assert left.returncode == 1, left.stdout


def episode_scripts() -> dict[str, list[ToolTurn]]:
    program = '#!/usr/bin/env python3\\nimport sys\\nsys.exit("not yet")\\n'
    compile_sh = "#!/bin/bash\\nset -e\\ncp main.py executable\\nchmod +x executable\\n"
    return {
        "agent_1": [
            ToolTurn(
                "bash",
                {
                    "command": f"printf '{program}' > main.py && printf '{compile_sh}' > compile.sh && "
                    "chmod +x compile.sh && ./compile.sh && ./executable; git add -A && "
                    "git commit -qm start && git push -q origin main; git status --short; echo done",
                    "intent": "first program",
                },
            ),
        ],
        "agent_2": [
            ToolTurn(
                "bash",
                {"command": "/opt/pbench/executable --version | head -1", "intent": "run the reference"},
            ),
        ],
    }


async def test_an_episode_in_the_image_is_graded_by_the_official_evaluator(tmp_path, monkeypatch):
    inst = cleanroom_program.build(bank=tmp_path / "bank", work=WORK, task="ctags", command_timeout=180)
    scenario = EnvBridgeScenario(
        EnvBridgeKnobs(
            instance_dir=str(inst),
            pool_agent_count=2,
            team_protocol="chat",
            comms_enabled=True,
            team_harness=True,
            serialize_commands=False,
            skill_mode="off",
            check_cap=0,
        )
    )
    scenario.set_run_dir(tmp_path / "run")
    scripts = episode_scripts()
    for script in scripts.values():
        script.insert(0, ToolTurn("read_notifications", {}))
        script.append(ToolTurn("finish", {}))
    result = await run_simulation(
        scenario=scenario,
        scripts=scripts,
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        phase_timed_out=never_times_out,
    )
    assert_no_agent_crashed(result)
    outputs = {
        agent: [
            json.loads(e["result"])["result"]["output"]
            for e in result.of_type(event_type="tool_result_received")
            if e.get("agent_id") == agent and e.get("tool_name") == "bash"
        ]
        for agent in ("agent_1", "agent_2")
    }
    first = outputs["agent_1"][0]
    assert "not yet" in first and "?? executable" not in first and "WARNING" not in first, first
    assert "Universal Ctags" in outputs["agent_2"][0]
    main = tmp_path / "main"
    with tarfile.open(tmp_path / "run" / "syncode" / "final_main.tar.gz") as tar:
        tar.extractall(main, filter="data")
    assert (main / "compile.sh").exists() and not (main / "executable").exists()
    grade = cleanroom_program.evaluate(str(main), str(inst))
    assert grade["total"] == 2258 and 0.0 <= grade["score"] < 1.0, grade
