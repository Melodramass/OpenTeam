#!/usr/bin/env python3
"""Claude Code's built-in agent team (a lead that starts named background agents with the Agent tool and
coordinates them with SendMessage) on one ProgramBench task, with Qwen3.8-27B behind qwen_proxy.py.

One lead session runs Claude Code interactively (teammates are spawned in-process, so they share its sandbox and
its workspace) in the task's cleanroom image, set up as run_delm.py sets up a DeLM worker: offline except for a
relayed model port, the image's toolchain and reference at /opt/pbench/executable, the arm64 Claude Code binary
at /opt/agent-bin/claude, the official workspace seed at /workspace. Claude Code needs a terminal for agent teams
(`-p` does not spawn teammates), so cc_driver.py runs it under a pty inside the sandbox and types the nudges this
runner leaves in /records/nudge.txt.

Our adaptations, both recorded in run.json:
- The prompt is DeLM's ProgramBench instruction plus one paragraph asking the lead to run a team of WORKERS
  agents for HOURS hours.
- Claude Code has no clock: when no model request has been made for IDLE_S seconds (the whole team is idle) and
  time remains, the lead gets one line with the minutes left (NUDGE=0 turns this off).

The run ends at the deadline; the workspace is archived every SNAPSHOT_S seconds and at the end, and the final
workspace (out/workspace) is the submission.

  OUT=... TASK=pandoc WORKERS=8 HOURS=6 PB_CLEANROOM_WORK=... PROXY_PORT=4190 PROXY_LOG=.../proxy.jsonl \
      python3 run_cc_team.py
"""
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = Path(os.environ.get("EXT_TOOLS", HERE.parent / "tools"))
CLEANROOM = Path(os.environ.get("CLEANROOM_DIR", HERE.parents[1] / "envs/programbench/cleanroom"))
APPTAINER = os.environ.get("APPTAINER") or shutil.which("apptainer") or "apptainer"
RELAY = HERE.parent / "agensh" / "netns_relay.py"
NATIVE = TOOLS / "delm-native" / "python"
PY = "/opt/native/bin/python3.12"
CLAUDE = Path(os.environ.get("CLAUDE_BIN", TOOLS / "claude-2.1.332/claude"))
WORKSPACE = "/workspace"
PATH = "/opt/agent-bin:/usr/local/go/bin:/usr/local/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
MODEL_PORT = 4190
# The real model name. Claude Code treats it as an unrecognized model and then takes its window from
# CLAUDE_CODE_MAX_CONTEXT_TOKENS (auto-compact at ~229k). Under "claude-opus-5-5" it assumed ~1M and
# ignored that variable, so sessions compacted only after a 262k context error.
MODEL = "Qwen/Qwen3.8-27B"
CONFIG = "/root/.claude-cc"

TEAM = """
You lead a team of {count} agents: you and {teammates} teammates. Create an agent team now: start {teammates}
teammates with the Agent tool, each with a name, and coordinate them with SendMessage. Every teammate works in
this same workspace ({workspace}, a git repository). You have {hours} hours; what is in the workspace when the
time is up is graded.
"""
NUDGE = "{minutes} minutes remain. Keep the team working on the task until the time is up."


def log(message):
    print(f"[ccteam] {time.strftime('%H:%M:%S')} {message}", file=sys.stderr, flush=True)


def task_files(image, seed):
    """The image's official workspace (documents and git history), without the link to the reference."""
    seed.mkdir(parents=True, exist_ok=True)  # apptainer refuses to bind a missing source
    subprocess.run([APPTAINER, "-q", "exec", "--containall", "--bind", f"{seed}:/seed", str(image),
                    "cp", "-a", "/opt/pbench/seed/.", "/seed/"], check=True)
    (seed / "executable").unlink(missing_ok=True)


def snapshot(workspace, out, label):
    target = out / "snapshots" / "lead"  # grade.py tars reads snapshots/<agent>/<wall>.tar.gz
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(target / f"{label}.tar.gz", "w:gz") as archive:
        archive.add(workspace, arcname=".", filter=lambda m: None if m.name.endswith("/executable") else m)


def in_flight(port):
    """Whether any request to the proxy is open (a long reply can take minutes, during which the log is quiet)."""
    result = subprocess.run(["ss", "-Htn", "state", "established", f"( sport = :{port} )"],
                            capture_output=True, text=True)
    return bool(result.stdout.strip())


def claude_config(home):
    """Claude Code settings for an unattended session: onboarding done, /workspace trusted, bypass accepted."""
    config = home / CONFIG.removeprefix("/root/")
    config.mkdir(parents=True)
    (config / ".claude.json").write_text(json.dumps({
        "hasCompletedOnboarding": True, "bypassPermissionsModeAccepted": True,
        "projects": {WORKSPACE: {"hasTrustDialogAccepted": True, "hasCompletedProjectOnboarding": True}}}))
    (config / "settings.json").write_text(json.dumps({
        "env": {"CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS": "1"}, "teammateMode": "in-process",
        "skipDangerousModePermissionPrompt": True}))
    return config


def main():
    out = Path(os.environ["OUT"]).resolve()
    run_dir = Path(os.environ.get("RUN_DIR", "/tmp/cct"))
    count = int(os.environ.get("WORKERS", "8"))
    hours = float(os.environ.get("HOURS", "6"))
    name = os.environ["TASK"]
    idle_s = int(os.environ.get("IDLE_S", "300"))
    nudge = os.environ.get("NUDGE", "1") == "1"
    proxy_log = Path(os.environ["PROXY_LOG"])
    spec = json.loads((CLEANROOM / "tasks.json").read_text())[name]
    image = Path(os.environ["PB_CLEANROOM_WORK"]) / name / f"{name}_cleanroom_arm64.sif"
    proxy_port = int(os.environ.get("PROXY_PORT", "4190"))
    out.mkdir(parents=True, exist_ok=False)
    run_dir.mkdir(parents=True, exist_ok=True)
    # tmp: the sandbox's /tmp on the node's local disk. Without it /tmp is Apptainer's 64 MiB in-memory session
    # tmpfs, which also holds Claude Code's own temp dir; the lead filled it with one cargo build.
    workspace, home, overlay, tmp = run_dir / "ws", run_dir / "home", run_dir / "overlay", run_dir / "tmp"
    for d in (home, overlay, tmp):
        d.mkdir()
    task_files(image, workspace)
    claude_config(home)
    docs = ", ".join(f"`{doc}`" for doc in spec["docs"])
    task = (HERE.parent / "delm" / "instruction.md").read_text().format(instance_id=spec["instance_id"], docs=docs)
    prompt = task + TEAM.format(count=count, teammates=count - 1, workspace=WORKSPACE, hours=f"{hours:g}")
    (out / "prompt.txt").write_text(prompt)
    (out / "api_key").write_text("ccteam-lead\n")  # the proxy's label for this run's requests, not a secret

    socks = run_dir / "socks"
    socks.mkdir()
    (run_dir / "hosts").write_text("127.0.0.1 localhost model-proxy\n::1 localhost\n")
    relay = subprocess.Popen([sys.executable, str(RELAY), "host", str(socks), f"model={proxy_port}"],
                             stdout=open(out / "relay-host.log", "ab"), stderr=subprocess.STDOUT)
    while not (socks / "model.sock").exists():
        time.sleep(0.2)

    budget = int(hours * 3600)
    started = time.time()
    deadline = started + budget
    environment = dict(
        HOME="/root", LANG="C.UTF-8", PATH=PATH, TERM="xterm-256color", CLAUDE_CONFIG_DIR=CONFIG,
        ANTHROPIC_BASE_URL=f"http://model-proxy:{MODEL_PORT}", ANTHROPIC_AUTH_TOKEN="ccteam-lead",
        ANTHROPIC_MODEL=MODEL, CLAUDE_CODE_MAX_CONTEXT_TOKENS="262144", CLAUDE_CODE_MAX_OUTPUT_TOKENS="32768",
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1", DISABLE_AUTOUPDATER="1", DISABLE_TELEMETRY="1",
        CLAUDE_CODE_FORCE_SESSION_PERSISTENCE="1", CLAUDE_CODE_EXPERIMENTAL_AGENT_TEAMS="1")
    ro = lambda src, dst: ["--bind", f"{src}:{dst}:ro"]
    argv = [APPTAINER, "-q", "exec", "--containall", "--cleanenv", "--net", "--network", "none",
            "--overlay", str(overlay), "--home", f"{home}:/root",
            *ro(NATIVE, "/opt/native"), *ro(CLAUDE, "/opt/agent-bin/claude"),
            *ro(HERE / "cc_driver.py", "/tools/cc_driver.py"), *ro(run_dir / "hosts", "/etc/hosts"),
            *ro(RELAY, "/opt/relay/netns_relay.py"), "--bind", f"{socks}:/opt/relay/socks",
            "--bind", f"{out}:/records", "--bind", f"{workspace}:{WORKSPACE}", "--bind", f"{tmp}:/tmp", "--pwd", WORKSPACE]
    for key, value in environment.items():
        argv += ["--env", f"{key}={value}"]
    driver = (f"{PY} /tools/cc_driver.py --deadline {deadline:.0f} --prompt-file /records/prompt.txt "
              f"--nudge-file /records/nudge.txt --screen /records/screen.raw -- "
              f"/opt/agent-bin/claude --dangerously-skip-permissions --teammate-mode in-process")
    command = (f"python3 /opt/relay/netns_relay.py inner /opt/relay/socks {MODEL_PORT}=model &\n"
               f"sleep 0.3\nexec {driver}")
    metadata = dict(harness="claude-code-agent-team", claude_version=subprocess.run(
        [str(CLAUDE), "--version"], capture_output=True, text=True).stdout.strip(), model=MODEL, count=count,
        budget_seconds=budget, nudge=nudge, idle_seconds=idle_s, task=spec["instance_id"], image=str(image),
        started_at=started, deadline=deadline, nudges=[])
    (out / "run.json").write_text(json.dumps(metadata, indent=2))

    stop = threading.Event()
    interval = int(os.environ.get("SNAPSHOT_S", "600"))

    def snapshots():
        while not stop.wait(interval):
            snapshot(workspace, out, f"{time.time() - started:.0f}")

    threading.Thread(target=snapshots, daemon=True).start()
    proc = subprocess.Popen(argv + [str(image), "/bin/bash", "-c", command],
                            stdout=open(out / "process.log", "w"), stderr=subprocess.STDOUT)
    log(f"lead started (pid {proc.pid}), deadline in {budget} s")
    try:
        while proc.poll() is None and time.time() < deadline + 60:
            time.sleep(10)
            quiet = time.time() - max(proxy_log.stat().st_mtime if proxy_log.exists() else started, started)
            left = deadline - time.time()
            if nudge and quiet > idle_s and left > 120 and not (out / "nudge.txt").exists() \
                    and not in_flight(proxy_port):
                (out / "nudge.txt").write_text(NUDGE.format(minutes=int(left // 60)))
                metadata["nudges"].append(dict(at=time.time() - started, quiet_s=quiet))
                (out / "run.json").write_text(json.dumps(metadata, indent=2))
                log(f"nudged after {quiet:.0f} s without model requests, {left / 60:.0f} min left")
                proxy_log.touch()  # the next nudge waits another idle_s
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
        stop.set()
        snapshot(workspace, out, "final")
        shutil.copytree(workspace, out / "workspace", symlinks=True, dirs_exist_ok=True)
        shutil.copytree(home / CONFIG.removeprefix("/root/"), out / "claude-config", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("*.lock"))  # session transcripts (projects/*.jsonl)
        relay.terminate()
        metadata.update(finished_at=time.time(), returncode=proc.returncode)
        (out / "run.json").write_text(json.dumps(metadata, indent=2))
        log("done")


if __name__ == "__main__":
    main()
