#!/usr/bin/env python3
"""Claude Code solo baseline (one `claude -p` agent, Opus 5.5) on one ProgramBench task, wall-clock budget.

The Claude Code invocation follows rm206/multi_agent_coding code/engine/runner/claude_code.py
(ClaudeCodeRunner.for_backend("claude")): `claude -p PROMPT --output-format json --permission-mode
bypassPermissions --model M --effort E`, with CLAUDE_CODE_SUBAGENT_MODEL=M and CLAUDE_CODE_EFFORT_LEVEL=E so
subagents use the same model and effort, DISABLE_AUTOUPDATER=1, a pinned binary, and the session JSONL kept.

What differs, for ProgramBench (recorded in run.json):
- It runs in the task's cleanroom image (as cc_team/run_cc_team.py), not on the host: the image's toolchain and
  the reference at /opt/pbench/executable, the official workspace seed at /workspace, `--network none`. The only
  way out is an HTTPS CONNECT proxy on the host (connect_proxy.py) that tunnels to Anthropic's API hosts and
  nothing else; WebSearch/WebFetch are disallowed (WebSearch runs on Anthropic's side and would bypass it), and
  MCP servers are off (--strict-mcp-config, ENABLE_CLAUDEAI_MCP_SERVERS=false: the account's claude.ai connectors).
- Prompts are ProgramBench's own (mini-swe-agent 2.4.6 config/benchmarks/programbench.yaml, see PROMPTS_SOURCE.md):
  its system_template, verbatim, is appended to Claude Code's system prompt (--append-system-prompt, on every
  segment), and its instance_template up to "## Command Execution Rules" is the task prompt. As upstream, the
  workspace is the image's seed with ./executable linking to the reference, and the budget is not stated.
  Upstream's "<10 min left, wrap up" observation cannot be injected into a running `claude -p`; it is left out.
- Wall clock: the run is killed after HOURS of active time (upstream wall_time_limit_seconds 21600); the workspace
  then is the submission. The clock stops while usage limits block every login (as run_cc_task.py): a wait starts
  when a segment ends on a usage limit and ends when a retry gets past it; retries that hit the limit at once count
  as waiting. Snapshots are taken every SNAPSHOT_S of active time and named by it. MAX_PAUSE_S (default 6 h) of
  waiting marks the run invalid and stops it; HARD_STOP (epoch seconds) stops it at that time.
- If the session ends early: CONTINUE=0 (default) stops there and records the time; CONTINUE=1 resumes the same
  session (`--resume`) with one line giving the minutes left, until the deadline.
- A failed segment (is_error, no envelope, non-zero exit) is resumed after a backoff (300 s for usage limits,
  20 s * 2^k up to 300 s otherwise) while time remains; rm206's runner instead reruns the turn from scratch.
- Several logins: CLAUDE_PROFILES=~/.claude-pb,~/.claude-pb2 (default: CLAUDE_PROFILE alone). When a segment hits a
  usage limit, the run moves at once to the next profile: the session's files are copied into that profile's
  projects/ and the same session is resumed there. Only when every profile has hit its limit since the last
  clean segment does it wait 300 s. Each segment's profile is in run.json.

- Under CONTINUE=1, MAX_SHORT (default 5) clean segments in a row that each end within 120 s stop the run
  (recorded as gave_up): the session keeps declaring itself done, and each nudge would only buy another summary.
- RESUME_FROM=<earlier OUT> continues a run whose session ended itself: its final workspace, its session (resumed
  with the NUDGE line) and its Claude Code memory, with the active seconds it used counted against HOURS.
  Snapshots continue on the same active-time grid.

  OUT=... TASK=pandoc HOURS=6 PB_CLEANROOM_WORK=... CLAUDE_PROFILE=~/.claude-pb python3 run_cc_solo.py
"""
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLEANROOM = Path(os.environ.get("CLEANROOM_DIR", HERE.parents[1] / "envs/programbench/cleanroom"))
APPTAINER = os.environ.get("APPTAINER") or shutil.which("apptainer") or "apptainer"
RELAY = HERE.parent / "agensh" / "netns_relay.py"
CLAUDE_VERSION = "2.1.339"
CLAUDE = Path(os.environ.get("CLAUDE_BIN", HERE.parent / f"tools/claude-{CLAUDE_VERSION}/claude"))
MODEL = os.environ.get("MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("EFFORT", "high")
WORKSPACE = "/workspace"
CONFIG = "/root/.claude-profile"
PROXY_PORT = int(os.environ.get("CONNECT_PORT", "4391"))
PATH = "/opt/agent-bin:/usr/local/go/bin:/usr/local/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
LIMIT_MARKERS = ("session limit", "usage limit", "rate limit", "hit your limit", "quota", "resets ")
NUDGE = "{minutes} minutes remain. Keep working on the task until the time is up."
RESUME = "Continue working on the task. {minutes} minutes remain."


def log(message):
    print(f"[ccsolo] {time.strftime('%H:%M:%S')} {message}", file=sys.stderr, flush=True)


def task_files(image, seed):
    """The image's official workspace: documents, git history and ./executable linking to the reference."""
    seed.mkdir(parents=True, exist_ok=True)
    subprocess.run([APPTAINER, "-q", "exec", "--containall", "--bind", f"{seed}:/seed", str(image),
                    "cp", "-a", "/opt/pbench/seed/.", "/seed/"], check=True)


def snapshot(workspace, out, label):
    target = out / "snapshots" / "solo"  # grade.py tars reads snapshots/<agent>/<wall>.tar.gz
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(target / f"{label}.tar.gz", "w:gz") as archive:
        archive.add(workspace, arcname=".", filter=lambda m: None if m.name.endswith("/executable") else m)


def prepare_profile(profile, run_name):
    """Mark onboarding done and /workspace trusted in the login profile, and keep the autoupdater off.

    Earlier runs' /workspace project state (sessions and CC's auto-memory) is moved to projects-archive/, so each
    run starts as Claude Code does on a fresh machine and nothing carries over between runs.
    """
    profile.mkdir(parents=True, exist_ok=True)
    project = profile / "projects" / "-workspace"
    if project.exists():
        archive = profile / "projects-archive" / f"{time.strftime('%Y%m%d_%H%M%S')}_before_{run_name}"
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(project), str(archive))
    state_path = profile / ".claude.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    state.update(hasCompletedOnboarding=True, bypassPermissionsModeAccepted=True)
    state.setdefault("projects", {}).setdefault(WORKSPACE, {}).update(
        hasTrustDialogAccepted=True, hasCompletedProjectOnboarding=True)
    state_path.write_text(json.dumps(state, indent=2))
    settings_path = profile / "settings.json"
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    settings.setdefault("env", {})["DISABLE_AUTOUPDATER"] = "1"
    settings["skipDangerousModePermissionPrompt"] = True
    settings_path.write_text(json.dumps(settings, indent=2))


def envelope(text):
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def rate_limited(env):
    if env is None:
        return False
    if str(env.get("api_error_status")) == "429":
        return True
    message = env.get("result")
    return isinstance(message, str) and any(m in message.lower() for m in LIMIT_MARKERS)


def usage(env):
    models = (env or {}).get("modelUsage") or {}
    return dict(cost_usd=(env or {}).get("total_cost_usd"), num_turns=(env or {}).get("num_turns"),
                input_tokens=sum(m.get("inputTokens", 0) for m in models.values()),
                output_tokens=sum(m.get("outputTokens", 0) for m in models.values()),
                cache_read_tokens=sum(m.get("cacheReadInputTokens", 0) for m in models.values()),
                cache_creation_tokens=sum(m.get("cacheCreationInputTokens", 0) for m in models.values()),
                by_model={k: dict(cost_usd=m.get("costUSD"), output_tokens=m.get("outputTokens", 0))
                          for k, m in models.items()})


def main():
    out = Path(os.environ["OUT"]).resolve()
    run_dir = Path(os.environ.get("RUN_DIR", "/tmp/ccsolo"))
    hours = float(os.environ.get("HOURS", "6"))
    name = os.environ["TASK"]
    keep_going = os.environ.get("CONTINUE", "0") == "1"
    # NO_AGENT=1: also take away subagents (Agent), Workflow and cloud agents (RemoteTrigger): one context, a strict t1.
    disallowed = ["WebSearch", "WebFetch"] + (["Agent", "Workflow", "RemoteTrigger"] if os.environ.get("NO_AGENT", "0") == "1" else [])
    profiles = [Path(os.path.expanduser(p.strip())).resolve() for p in
                os.environ.get("CLAUDE_PROFILES", os.environ.get("CLAUDE_PROFILE", "~/.claude-pb")).split(",") if p.strip()]
    spec = json.loads((CLEANROOM / "tasks.json").read_text())[name]
    image = Path(os.environ["PB_CLEANROOM_WORK"]) / name / f"{name}_cleanroom_arm64.sif"
    version = subprocess.run([str(CLAUDE), "--version"], capture_output=True, text=True).stdout.strip()
    if version.split()[:1] != [CLAUDE_VERSION]:
        sys.exit(f"{CLAUDE} reports {version!r}, expected {CLAUDE_VERSION}")
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    prior = Path(os.environ["RESUME_FROM"]).resolve() if os.environ.get("RESUME_FROM") else None
    resume = None
    if prior:
        meta = json.loads((prior / "run.json").read_text())
        used = meta.get("active_seconds") or meta.get("ended_early_at")
        sid = next((r["session_id"] for r in reversed(meta["segments"]) if r.get("session_id")), None)
        if used is None or sid is None or not (prior / "workspace").is_dir():
            sys.exit(f"{prior}: no active time, session or workspace to resume from")
        resume = dict(active=float(used), session=sid)
    if out.exists():
        sys.exit(f"{out} exists")
    for profile in profiles:
        if not api_key and not (profile / ".credentials.json").exists():
            sys.exit(f"no login in {profile}: run `CLAUDE_CONFIG_DIR={profile} {CLAUDE}` and /login, "
                     "or export ANTHROPIC_API_KEY")
        prepare_profile(profile, out.name)

    out.mkdir(parents=True, exist_ok=False)
    if run_dir.exists():
        subprocess.run(["chmod", "-R", "u+rwX", str(run_dir)])
        shutil.rmtree(run_dir)
    # tmp: the sandbox's /tmp on node-local disk (Apptainer's default is a 64 MiB tmpfs; see run_cc_team.py).
    workspace, home, overlay, tmp, socks = (run_dir / d for d in ("ws", "home", "overlay", "tmp", "socks"))
    for d in (home, overlay, tmp, socks):
        d.mkdir(parents=True)
    if resume:
        shutil.copytree(prior / "workspace", workspace, symlinks=True)
        for profile in profiles:  # the session (and its tool-results dir) and the memory it wrote
            project = profile / "projects" / "-workspace"
            project.mkdir(parents=True, exist_ok=True)
            for path in (prior / "sessions").iterdir():
                if path.is_dir():
                    shutil.copytree(path, project / path.name, dirs_exist_ok=True)
                else:
                    shutil.copy2(path, project / path.name)
            if (prior / "memory").is_dir():
                shutil.copytree(prior / "memory", project / "memory", dirs_exist_ok=True)
    else:
        task_files(image, workspace)
    (out / "prompt.txt").write_text((HERE / "programbench_task.txt").read_text())
    (out / "system_prompt.txt").write_text((HERE / "programbench_system.txt").read_text())

    # Host side: the allowlist CONNECT proxy, and the unix-socket relay that carries it into the sandbox.
    proxy = subprocess.Popen([sys.executable, str(HERE / "connect_proxy.py"), str(PROXY_PORT), str(out / "egress.jsonl")],
                             stdout=open(out / "connect-proxy.log", "ab"), stderr=subprocess.STDOUT)
    relay = subprocess.Popen([sys.executable, str(RELAY), "host", str(socks), f"anthropic={PROXY_PORT}"],
                             stdout=open(out / "relay-host.log", "ab"), stderr=subprocess.STDOUT)
    while not (socks / "anthropic.sock").exists():
        time.sleep(0.2)

    environment = dict(
        HOME="/root", LANG="C.UTF-8", PATH=PATH, TERM="dumb", CLAUDE_CONFIG_DIR=CONFIG,
        HTTPS_PROXY=f"http://127.0.0.1:{PROXY_PORT}", HTTP_PROXY=f"http://127.0.0.1:{PROXY_PORT}", NO_PROXY="",
        CLAUDE_CODE_SUBAGENT_MODEL=MODEL, CLAUDE_CODE_EFFORT_LEVEL=EFFORT, DISABLE_AUTOUPDATER="1",
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1", ENABLE_CLAUDEAI_MCP_SERVERS="false")
    if api_key:
        environment["ANTHROPIC_API_KEY"] = api_key
    ro = lambda src, dst: ["--bind", f"{src}:{dst}:ro"]
    base = [APPTAINER, "-q", "exec", "--containall", "--cleanenv", "--net", "--network", "none",
            "--overlay", str(overlay), "--home", f"{home}:/root",
            *ro(CLAUDE, "/opt/agent-bin/claude"), *ro(RELAY, "/opt/relay/netns_relay.py"),
            "--bind", f"{socks}:/opt/relay/socks", "--bind", f"{out}:/records",
            "--bind", f"{workspace}:{WORKSPACE}", "--bind", f"{tmp}:/tmp", "--pwd", WORKSPACE]
    for key, value in environment.items():
        base += ["--env", f"{key}={value}"]

    budget = int(hours * 3600)
    started = time.time()
    clock = dict(paused=0.0, since=None)  # waiting seconds so far, and when the current wait began
    hard_stop = float(os.environ.get("HARD_STOP", "inf"))
    max_pause = float(os.environ.get("MAX_PAUSE_S", str(6 * 3600)))

    def waited():
        return clock["paused"] + (time.time() - clock["since"] if clock["since"] is not None else 0)

    offset = resume["active"] if resume else 0  # active seconds the earlier run already used

    def active():
        return time.time() - started - waited() + offset

    def deadline():  # wall-clock end of the budget, given the waits so far
        return min(time.time() + budget - active(), hard_stop)

    metadata = dict(harness="claude-code-solo", runner_source="rm206/multi_agent_coding engine/runner/claude_code.py",
                    claude_version=version, model=MODEL, effort=EFFORT, budget_seconds=budget, continue_on_end=keep_going,
                    auth="api_key" if api_key else [str(p) for p in profiles], task=spec["instance_id"], image=str(image),
                    disallowed_tools=disallowed, mcp="off",
                    prompts="programbench mini-swe-agent 2.4.6 system_template (appended) + instance_template", started_at=started, hard_stop=hard_stop if hard_stop != float("inf") else None,
                    segments=[], waits=[], paused_seconds=0)
    if resume:
        metadata.update(resumed_from=str(prior), resume_session=resume["session"], resume_active_seconds=offset)
    (out / "run.json").write_text(json.dumps(metadata, indent=2))

    stop = threading.Event()
    interval = int(os.environ.get("SNAPSHOT_S", "1800"))

    def snapshots():  # every `interval` of active time, named by it; none while waiting on a usage limit
        due = (int(offset) // interval + 1) * interval
        while not stop.wait(5):
            if clock["since"] is None and active() >= due:
                snapshot(workspace, out, f"{due}")
                due += interval

    threading.Thread(target=snapshots, daemon=True).start()
    (out / "segments").mkdir()
    session, failures, index = (resume["session"] if resume else None), 0, 0
    short, max_short = 0, int(os.environ.get("MAX_SHORT", "5"))  # clean segments in a row that ended within 120 s
    current, limited = 0, set()  # current profile; profiles that hit a usage limit since the last clean segment

    def move_session(src, dst):
        """Copy the session's transcript (and its subagents/tool-results dir) so dst can --resume it."""
        for path in (src / "projects").glob(f"*/{session}*"):
            target = dst / "projects" / path.parent.name / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if path.is_dir():
                shutil.copytree(path, target, dirs_exist_ok=True)
            else:
                shutil.copy2(path, target)
    try:
        while time.time() < deadline() - 60:
            left = deadline() - time.time()
            if session is None:
                message = "$(cat /records/prompt.txt)"
            else:
                (out / "segments" / f"{index}.prompt.txt").write_text(
                    (RESUME if failures else NUDGE).format(minutes=int(left // 60)))
                message = f"$(cat /records/segments/{index}.prompt.txt)"
            claude = (f"/opt/agent-bin/claude -p \"{message}\" --output-format json --permission-mode bypassPermissions "
                      f"--append-system-prompt \"$(cat /records/system_prompt.txt)\" --model {shlex.quote(MODEL)} --effort {shlex.quote(EFFORT)} --strict-mcp-config --disallowedTools {' '.join(disallowed)}"
                      + (f" --resume {shlex.quote(session)}" if session else ""))
            command = (f"python3 /opt/relay/netns_relay.py inner /opt/relay/socks {PROXY_PORT}=anthropic &\n"
                       f"sleep 0.3\n{claude} < /dev/null > /records/segments/{index}.json 2> /records/segments/{index}.err")
            begun = time.time()
            was_waiting = clock["since"] is not None
            if was_waiting:  # a retry: the wait ends here unless this one hits the limit at once
                clock["paused"] += begun - clock["since"]
                clock["since"] = None
            profile = profiles[current]
            proc = subprocess.Popen(base + ["--bind", f"{profile}:{CONFIG}", str(image), "/bin/bash", "-c", command], start_new_session=True,
                                    stdout=open(out / "process.log", "ab"), stderr=subprocess.STDOUT)
            log(f"segment {index} started (pid {proc.pid}, profile={profile.name}, resume={session}), {left / 60:.0f} min left")
            timed_out = False
            try:
                proc.wait(timeout=max(1, deadline() - time.time()))
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            env = envelope((out / "segments" / f"{index}.json").read_text())
            clean = proc.returncode == 0 and env is not None and not env.get("is_error")
            session = (env or {}).get("session_id") or session
            if session is None:  # killed at the deadline or crashed: no envelope; the transcript is still on disk
                session_files = sorted((profile / "projects").glob("-workspace/*.jsonl"), key=os.path.getmtime)
                if session_files and os.path.getmtime(session_files[-1]) > begun:
                    session = session_files[-1].stem
            limit_hit = rate_limited(env)
            if limit_hit:  # the clock stops: from this segment's start if it was a retry during a wait, else from now
                clock["since"] = begun if was_waiting else time.time()
                if not was_waiting:
                    metadata["waits"].append(dict(start=round(clock["since"] - started), segment=index))
            elif was_waiting and metadata["waits"]:
                metadata["waits"][-1]["end"] = round(begun - started)
            metadata["paused_seconds"] = round(waited())
            row = dict(index=index, profile=str(profile), start=begun - started, end=time.time() - started,
                       active_end=round(active()), limit=limit_hit, returncode=proc.returncode,
                       timed_out=timed_out, clean=clean, session_id=session, subtype=(env or {}).get("subtype"),
                       result=str((env or {}).get("result", ""))[:300], **usage(env))
            metadata["segments"].append(row)
            (out / "run.json").write_text(json.dumps(metadata, indent=2))
            log(f"segment {index} ended after {row['end'] - row['start']:.0f} s: clean={clean} timed_out={timed_out} "
                f"cost={row['cost_usd']}")
            index += 1
            if timed_out:
                break
            if clean:
                failures = 0
                limited.clear()
                short = short + 1 if row["end"] - row["start"] < 120 else 0
                if keep_going and short >= max_short:
                    metadata["gave_up"] = f"{short} clean segments in a row ended within 120 s"
                    log(metadata["gave_up"])
                    break
                if not keep_going:
                    metadata["ended_early_at"] = active()
                    break
                continue
            failures += 1
            delay = min(300, 20 * 2 ** (failures - 1))
            if waited() > max_pause:
                metadata["invalid"] = f"usage limits stopped the run for {waited() / 3600:.1f} h"
                log(metadata["invalid"])
                break
            if limit_hit:
                limited.add(current)
                delay = 300 if len(limited) == len(profiles) else 0
                if len(profiles) > 1:
                    nxt = (current + 1) % len(profiles)
                    if session:
                        move_session(profile, profiles[nxt])
                    log(f"usage limit on {profile.name}; moving session to {profiles[nxt].name}")
                    current = nxt
            log(f"segment failed ({row['result'][:120]!r}); retrying in {delay} s")
            time.sleep(min(delay, max(0, deadline() - time.time() - 60)))
    finally:
        stop.set()
        if clock["since"] is not None:
            clock["paused"] += time.time() - clock["since"]
            clock["since"] = None
        metadata["paused_seconds"] = round(waited())
        metadata["active_seconds"] = round(active())
        if time.time() >= hard_stop - 60 and active() < budget - 120:
            metadata["stopped_by_job_limit"] = True
        snapshot(workspace, out, "final")
        shutil.copytree(workspace, out / "workspace", symlinks=True, dirs_exist_ok=True)
        sessions = out / "sessions"
        sessions.mkdir(exist_ok=True)
        for row in metadata["segments"]:
            sid = row.get("session_id")
            for path in (profiles[current] / "projects").glob(f"*/{sid}*") if sid else []:
                if path.is_dir():
                    shutil.copytree(path, sessions / path.name, dirs_exist_ok=True)
                else:
                    shutil.copy2(path, sessions / path.name)
        proxy.terminate()
        relay.terminate()
        metadata.update(finished_at=time.time(), cost_usd=max([r["cost_usd"] or 0 for r in metadata["segments"]] or [0]))  # a resumed session reports its running total
        (out / "run.json").write_text(json.dumps(metadata, indent=2))
        log("done")


if __name__ == "__main__":
    main()
