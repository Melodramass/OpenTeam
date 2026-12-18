#!/usr/bin/env python3
"""Claude Code solo baseline (one `claude -p` agent, Opus 5.5) on a Lean, kernel, diligence or BrowseComp-Plus task.

The Claude Code side is run_cc_solo.py's: same pinned binary, model, effort, disallowed tools, MCP off, allowlist
CONNECT proxy to Anthropic only, segment loop with profile failover on usage limits. What differs:

- No container image. The sandbox is bwrap over the host's /usr, laid out as our own harness lays out one agent's
  sandbox for the task (team_workspace/sandbox_command.py): the clone at /workspace/repo, the task's read-only mounts
  (Lean toolchain and packages, kernel env + one GPU, the data room, the BCP search socket), no network.
- The repository works as in our runs: a bare origin seeded with the bank's workspace, the agent's clone of it, and
  origin/main is what gets graded. Pushes that rewrite main are refused.
- The prompt is the task's TASK.md, verbatim, and nothing is appended to Claude Code's system prompt.
- Bash commands time out after the task's command_timeout (BASH_DEFAULT_TIMEOUT_MS = BASH_MAX_TIMEOUT_MS).
- The session id is set up front (--session-id), so several runs can share a login profile.
- Snapshots record origin/main's commit every SNAPSHOT_S of active time; the bare origin is copied to OUT at the end.
- The clock stops while usage limits block every login: the budget counts only time in which Claude Code can call
  the API. A wait starts when a segment ends on a usage limit and ends when a retry gets past it; retries that hit the
  limit at once count as waiting. MAX_PAUSE_S (default 6 h) of waiting in total marks the run invalid and stops it,
  and HARD_STOP (epoch seconds, the job's end minus the grading time) stops it at that time.
- RESUME_FROM=<earlier OUT> continues an earlier run from where usage limits first stopped it (RESUME_SEGMENT, the
  first segment that hit the limit at once, default 1): origin/main as it was then, the session cut before that
  segment, and the rest of the budget. Its uncommitted files are lost (the earlier run directory is gone).
  RESUME_AT=<epoch> instead cuts at that moment (a run stopped by hand), and RESUME_STATE=<dir> restores the work
  tree and home saved there at that moment (repo/, home/), so nothing uncommitted is lost. RESUME_NUDGE=1 opens with
  the CONTINUE=1 nudge instead of the usage-limit line (continuing a run whose session ended itself).

  OUT=... TASK=lean|kernel|diligence|bcp/q1021 CLAUDE_PROFILES=~/.claude-pb2,~/.claude-pb python3 run_cc_task.py
  PREPARE_ONLY=1 ... prepares the login profiles and exits (a batch does this once, then runs with PREPARE=0).
"""
import calendar
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_cc_solo import CLAUDE, CLAUDE_VERSION, EFFORT, MODEL, RESUME, NUDGE, envelope, log, rate_limited, usage  # noqa: E402

AC = AK = HERE.parents[1]  # the repository root
# BrowseComp-Plus banks hold the decrypted answers, so they live outside the repository.
BCP_BANK = Path(os.environ.get("BCP_BANK", AC / "envs/browsecomp/banks/bcp100_browser"))
RELAY = HERE.parent / "agensh" / "netns_relay.py"
BWRAP = os.environ.get("SYNCODE_BWRAP", "bwrap")
REPO = "/workspace/repo"
CONFIG = "/opt/claude-profile"
PROJECT = "-workspace-repo"  # Claude Code's projects/ directory for cwd /workspace/repo
SYSTEM = ("/usr", "/bin", "/lib", "/lib64", "/etc/alternatives", "/etc/ssl", "/etc/pki", "/etc/crypto-policies",
          "/etc/passwd", "/etc/group", "/etc/nsswitch.conf", "/etc/hosts", "/etc/localtime")
IGNORE = "__pycache__/\n*.pyc\n"
# Claude Code's auto-memory stays on, as in the ProgramBench runs, but in this run's own home: runs sharing a login
# profile would otherwise share projects/-workspace-repo/memory (BCP questions would read earlier questions' notes).
MEMORY_SETTINGS = json.dumps({"autoMemoryDirectory": "/home/agent/.claude-memory"})


def task_spec(name):
    """Instance dir, prompt file, command timeout (s) and wall budget (h) of task `name`."""
    if name == "lean":
        inst = AC / "envs/lean/banks/lean_v1/tlb"
        return dict(instance=inst, prompt=inst / "TASK.md", timeout=600, hours=6.0)
    if name == "kernel":
        inst = AK / "envs/kernel/banks/kernel_pack_v1/kbgpt2_bf16"
        return dict(instance=inst, prompt=inst / "TASK.md", timeout=600, hours=6.0)
    if name == "diligence":
        inst = AC / "envs/diligence/banks/diligence_v1/oil-gas-horizontal-merger"
        return dict(instance=inst, prompt=inst / "workspace/TASK.md", timeout=180, hours=2.0)
    if name.startswith("bcp/"):
        inst = BCP_BANK / name.split("/", 1)[1]
        return dict(instance=inst, prompt=inst / "workspace/TASK.md", timeout=60, hours=0.5)
    sys.exit(f"unknown TASK {name!r}")


def git(*args, cwd=None):
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def seed_repo(workspace, origin, clone):
    """A bare origin holding the bank's workspace as one commit on main, and a clone of it."""
    stage = origin.parent / "seed"
    shutil.copytree(workspace, stage, symlinks=True)
    with open(stage / ".gitignore", "a") as f:
        f.write(("\n" if (stage / ".gitignore").stat().st_size else "") + IGNORE)
    git("init", "-q", "-b", "main", str(stage))
    git("add", "-A", cwd=stage)
    git("-c", "user.name=task", "-c", "user.email=task@localhost", "commit", "-q", "-m", "task", cwd=stage)
    git("clone", "-q", "--bare", str(stage), str(origin))
    git("config", "receive.denyNonFastForwards", "true", cwd=origin)
    git("config", "receive.denyDeletes", "true", cwd=origin)
    shutil.rmtree(stage)
    git("clone", "-q", str(origin), str(clone))
    git("config", "user.name", "agent", cwd=clone)
    git("config", "user.email", "agent@localhost", cwd=clone)


def main_commit(origin):
    out = subprocess.run(["git", "rev-parse", "main"], cwd=origin, capture_output=True, text=True)
    return out.stdout.strip() or None


def kernel_layout(instance, gpu, lock_dir):
    """kernelopt.task.sandbox_layout for one agent on `gpu`, from the kernel env's own venv."""
    code = ("import json,sys; from kernelopt import task as t; i=sys.argv[1]; "
            "r=json.load(open(i+'/instance.json'))['rules']; l=t.sandbox_layout(instance_dir=i, rules=r, gpu=sys.argv[2]); "
            "print(json.dumps(dict(read_only={k:str(v) for k,v in l.read_only.items()}, path_dirs=list(l.path_dirs), "
            "devices=list(l.devices), read_write={k:str(v) for k,v in l.read_write.items()}, env=l.env)))")
    env = dict(os.environ, KERNEL_LOCK_DIR=str(lock_dir))
    out = subprocess.run([str(AK / ".venv/bin/python"), "-c", code, str(instance), str(gpu)], env=env,
                         capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def probe_server(sock_path, rules, stop):
    """Answer the BCP ./search, ./open and ./find requests on a unix socket, as our harness's probe does."""
    sys.path.insert(0, str(AC / "envs/browsecomp"))
    from browsecomp_plus import task as bcp

    server = socket.socket(socket.AF_UNIX)
    server.bind(str(sock_path))
    server.listen(16)
    server.settimeout(1.0)

    def handle(conn):
        with conn:
            try:
                line = conn.makefile().readline()
                result = bcp.behavior(json.loads(line).get("request"), rules)
            except Exception as e:  # a bad request answers an error, as the harness does
                result = dict(error=f"{type(e).__name__}: {e}")
            conn.sendall((json.dumps(result) + "\n").encode())

    while not stop.is_set():
        try:
            conn, _ = server.accept()
        except socket.timeout:
            continue
        threading.Thread(target=handle, args=(conn,), daemon=True).start()
    server.close()


def resume_point(prior):
    """Where run `prior` first got stuck on usage limits: active seconds used, origin/main then, the transcript cut there."""
    meta = json.loads((prior / "run.json").read_text())
    if meta.get("paused_seconds"):
        sys.exit(f"{prior} already ran with the paused clock; resume it by hand")
    if os.environ.get("RESUME_AT"):  # nothing in the earlier run was waiting, so active time = its offset + wall time
        cut = float(os.environ["RESUME_AT"])
        used = meta.get("resume_active_seconds", 0) + cut - meta["started_at"]
    else:
        cut_segment = meta["segments"][int(os.environ.get("RESUME_SEGMENT", "1"))]
        cut = meta["started_at"] + cut_segment["start"]  # nothing before this segment was waiting
        used = cut_segment["start"]
    commit = subprocess.run(["git", "rev-list", "-1", f"--before={int(cut)}", "main"], cwd=prior / "origin.git",
                            capture_output=True, text=True, check=True).stdout.strip()
    session = meta["session_id"]
    kept = []
    for line in (prior / "sessions" / f"{session}.jsonl").read_text().splitlines(keepends=True):
        stamp = json.loads(line).get("timestamp")
        if stamp and calendar.timegm(time.strptime(stamp[:19], "%Y-%m-%dT%H:%M:%S")) >= cut:
            break
        kept.append(line)
    snaps = [x for x in meta["snapshots"] if x["t"] <= used and x["label"] == "periodic"]
    return dict(dir=prior, active=int(used), cut=cut, commit=commit, session=session,
                transcript="".join(kept), snapshots=snaps)


def prepare_profile(profile):
    """Onboarding done, bypass accepted and /workspace/repo trusted; earlier runs' sessions for it archived."""
    profile.mkdir(parents=True, exist_ok=True)
    project = profile / "projects" / PROJECT
    if project.exists():
        archive = profile / "projects-archive" / f"{time.strftime('%Y%m%d_%H%M%S')}_{PROJECT}"
        archive.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(project), str(archive))
    state_path = profile / ".claude.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    state.update(hasCompletedOnboarding=True, bypassPermissionsModeAccepted=True)
    state.setdefault("projects", {}).setdefault(REPO, {}).update(
        hasTrustDialogAccepted=True, hasCompletedProjectOnboarding=True)
    state_path.write_text(json.dumps(state, indent=2))
    settings_path = profile / "settings.json"
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    settings.setdefault("env", {})["DISABLE_AUTOUPDATER"] = "1"
    settings["skipDangerousModePermissionPrompt"] = True
    settings_path.write_text(json.dumps(settings, indent=2))


def main():
    profiles = [Path(os.path.expanduser(p.strip())).resolve() for p in
                os.environ.get("CLAUDE_PROFILES", os.environ.get("CLAUDE_PROFILE", "~/.claude-pb")).split(",") if p.strip()]
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    for profile in profiles:
        if not api_key and not (profile / ".credentials.json").exists():
            sys.exit(f"no login in {profile}")
    if os.environ.get("PREPARE", "1") == "1":
        for profile in profiles:
            prepare_profile(profile)
    if os.environ.get("PREPARE_ONLY") == "1":
        return
    name = os.environ["TASK"]
    spec = task_spec(name)
    instance = json.loads((spec["instance"] / "instance.json").read_text())
    hours = float(os.environ.get("HOURS", spec["hours"]))
    timeout_ms = int(spec["timeout"] * 1000)
    out = Path(os.environ["OUT"]).resolve()
    run_dir = Path(os.environ.get("RUN_DIR", f"/tmp/cctask_{os.getpid()}"))
    port = int(os.environ.get("CONNECT_PORT", "4391"))
    disallowed = ["WebSearch", "WebFetch"] + (["Agent", "Workflow", "RemoteTrigger"] if os.environ.get("NO_AGENT", "1") == "1" else [])
    version = subprocess.run([str(CLAUDE), "--version"], capture_output=True, text=True).stdout.strip()
    if version.split()[:1] != [CLAUDE_VERSION]:
        sys.exit(f"{CLAUDE} reports {version!r}, expected {CLAUDE_VERSION}")
    if out.exists():
        sys.exit(f"{out} exists")
    out.mkdir(parents=True)
    if run_dir.exists():
        subprocess.run(["chmod", "-R", "u+rwX", str(run_dir)])
        shutil.rmtree(run_dir)
    origin, clone, home, tmp, socks = (run_dir / d for d in ("origin.git", "repo", "home", "tmp", "socks"))
    for d in (home, tmp, socks):
        d.mkdir(parents=True)
    resume = resume_point(Path(os.environ["RESUME_FROM"]).resolve()) if os.environ.get("RESUME_FROM") else None
    if resume:
        shutil.copytree(resume["dir"] / "origin.git", origin, symlinks=True)
        git("update-ref", "refs/heads/main", resume["commit"], cwd=origin)
        git("reflog", "expire", "--expire=now", "--all", cwd=origin)
        git("gc", "-q", "--prune=now", cwd=origin)  # drop the commits made after the cut
        state = Path(os.environ["RESUME_STATE"]) if os.environ.get("RESUME_STATE") else None
        if state:  # the work tree and home as they were at the cut (same RUN_DIR, so the clone's origin path holds)
            shutil.copytree(state / "repo", clone, symlinks=True)
            shutil.rmtree(home)
            shutil.copytree(state / "home", home, symlinks=True)
        else:
            git("clone", "-q", str(origin), str(clone))
            git("config", "user.name", "agent", cwd=clone)
            git("config", "user.email", "agent@localhost", cwd=clone)
            if (resume["dir"] / "memory").exists():
                shutil.copytree(resume["dir"] / "memory", home / ".claude-memory")
        project = profiles[0] / "projects" / PROJECT
        project.mkdir(parents=True, exist_ok=True)
        (project / f"{resume['session']}.jsonl").write_text(resume["transcript"])
        side = resume["dir"] / "sessions" / resume["session"]
        if side.is_dir():
            shutil.copytree(side, project / resume["session"], dirs_exist_ok=True)
    else:
        seed_repo(spec["instance"] / "workspace", origin, clone)
    (out / "prompt.txt").write_text(spec["prompt"].read_text())

    # Task mounts, as our harness gives one agent of this task.
    read_only, read_write, devices, path_dirs, env = {}, {}, [], [], {}
    stop = threading.Event()
    if name == "lean":
        read_only = {"/opt/lean": instance["rules"]["toolchain_dir"],
                     f"{REPO}/.lake/packages": instance["rules"]["packages_dir"]}
        path_dirs = ["/opt/lean/bin"]
    elif name == "kernel":
        lock_dir = run_dir / "locks"
        lock_dir.mkdir()
        layout = kernel_layout(spec["instance"], os.environ.get("KERNEL_AGENT_GPU", "0"), lock_dir)
        read_only, read_write, devices = layout["read_only"], layout["read_write"], layout["devices"]
        path_dirs, env = layout["path_dirs"], layout["env"]
    elif name == "diligence":
        read_only = {"/workspace/dataroom": instance["rules"]["dataroom_dir"]}
    else:
        sock = socks / "probe.sock"
        threading.Thread(target=probe_server, args=(sock, instance["rules"], stop), daemon=True).start()
        while not sock.exists():
            time.sleep(0.1)
        read_write = {"/run/env/probe.sock": str(sock)}
        env = {"SYNCODE_PROBE_SOCK": "/run/env/probe.sock", "SYNCODE_AGENT": "agent_1"}

    proxy = subprocess.Popen([sys.executable, str(HERE / "connect_proxy.py"), str(port), str(out / "egress.jsonl")],
                             stdout=open(out / "connect-proxy.log", "ab"), stderr=subprocess.STDOUT)
    relay = subprocess.Popen([sys.executable, str(RELAY), "host", str(socks), f"anthropic={port}"],
                             stdout=open(out / "relay-host.log", "ab"), stderr=subprocess.STDOUT)
    while not (socks / "anthropic.sock").exists():
        if relay.poll() is not None:
            proxy.terminate()
            sys.exit(f"relay exited, see {out / 'relay-host.log'} (unix socket paths must stay short: RUN_DIR)")
        time.sleep(0.2)

    path = ":".join([*path_dirs, "/opt/agent-bin", "/usr/bin", "/bin"])
    environment = dict(
        env, HOME="/home/agent", LANG="C.UTF-8", PATH=path, TERM="dumb", CLAUDE_CONFIG_DIR=CONFIG,
        PYTHONDONTWRITEBYTECODE="1", HTTPS_PROXY=f"http://127.0.0.1:{port}", HTTP_PROXY=f"http://127.0.0.1:{port}",
        NO_PROXY="", CLAUDE_CODE_SUBAGENT_MODEL=MODEL, CLAUDE_CODE_EFFORT_LEVEL=EFFORT, DISABLE_AUTOUPDATER="1",
        CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1", ENABLE_CLAUDEAI_MCP_SERVERS="false",
        BASH_DEFAULT_TIMEOUT_MS=str(timeout_ms), BASH_MAX_TIMEOUT_MS=str(timeout_ms))
    if api_key:
        environment["ANTHROPIC_API_KEY"] = api_key
    base = [BWRAP, "--unshare-all", "--die-with-parent", "--new-session"]
    for d in SYSTEM:
        if Path(d).exists():
            base += ["--ro-bind", d, d]
    base += ["--proc", "/proc", "--dev", "/dev", "--bind", str(tmp), "/tmp", "--bind", str(home), "/home/agent",
             "--bind", str(clone), REPO, "--bind", str(origin), str(origin),
             "--ro-bind", str(CLAUDE), "/opt/agent-bin/claude", "--ro-bind", str(RELAY), "/opt/relay/netns_relay.py",
             "--bind", str(socks), "/opt/relay/socks", "--bind", str(out), "/records"]
    for target, host in sorted(read_only.items()):
        base += ["--ro-bind", str(host), target]
    for target, host in sorted(read_write.items()):
        base += ["--bind", str(host), target]
    for device in devices:
        base += ["--dev-bind", device, device]
    base += ["--chdir", REPO, "--clearenv"]
    for key, value in sorted(environment.items()):
        base += ["--setenv", key, value]

    budget = int(hours * 3600)
    started = time.time()
    offset = resume["active"] if resume else 0  # active seconds the earlier run already used
    clock = dict(paused=0.0, since=None)  # waiting seconds so far, and when the current wait began
    hard_stop = float(os.environ.get("HARD_STOP", "inf"))
    max_pause = float(os.environ.get("MAX_PAUSE_S", str(6 * 3600)))

    def waited():
        return clock["paused"] + (time.time() - clock["since"] if clock["since"] is not None else 0)

    def active():
        return time.time() - started - waited() + offset

    def deadline():  # wall-clock end of the budget, given the waits so far
        return min(time.time() + budget - active(), hard_stop)

    session = resume["session"] if resume else str(uuid.uuid4())
    metadata = dict(harness="claude-code-solo-task", claude_version=version, model=MODEL, effort=EFFORT, task=name,
                    instance=str(spec["instance"]), budget_seconds=budget, bash_timeout_ms=timeout_ms,
                    auth="api_key" if api_key else [str(p) for p in profiles], disallowed_tools=disallowed, mcp="off",
                    prompt="TASK.md verbatim", session_id=session, started_at=started,
                    segments=[], snapshots=list(resume["snapshots"]) if resume else [], waits=[], paused_seconds=0)
    if resume:
        metadata.update(resumed_from=str(resume["dir"]), resume_commit=resume["commit"], resume_active_seconds=offset,
                        resume_cut_wall=resume["cut"])
    (out / "run.json").write_text(json.dumps(metadata, indent=2))

    def record(label):
        metadata["snapshots"].append(dict(t=round(active()), wall=round(time.time() - started), label=label,
                                          main=main_commit(origin)))
        metadata["paused_seconds"] = round(waited())
        (out / "run.json").write_text(json.dumps(metadata, indent=2))

    interval = int(os.environ.get("SNAPSHOT_S", "1800"))

    def snapshots():  # every `interval` of active time; none while waiting on a usage limit
        due = (offset // interval + 1) * interval
        while not stop.wait(5):
            if clock["since"] is None and active() >= due:
                record("periodic")
                due += interval

    threading.Thread(target=snapshots, daemon=True).start()
    (out / "segments").mkdir()
    # A resume after a usage limit opens with RESUME; RESUME_NUDGE=1 (a session that ended itself, continued under
    # CONTINUE=1) opens with NUDGE, the same line CONTINUE=1 sends.
    started_session, failures, index, current, limited = bool(resume), (1 if resume and os.environ.get("RESUME_NUDGE") != "1" else 0), 0, 0, set()

    def move_session(src, dst):
        for path in (src / "projects" / PROJECT).glob(f"{session}*"):
            target = dst / "projects" / PROJECT / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if path.is_dir():
                shutil.copytree(path, target, dirs_exist_ok=True)
            else:
                shutil.copy2(path, target)
    try:
        while time.time() < deadline() - 30:
            left = deadline() - time.time()
            if not started_session:
                message, sid = "$(cat /records/prompt.txt)", f"--session-id {session}"
            else:
                (out / "segments" / f"{index}.prompt.txt").write_text(
                    (RESUME if failures else NUDGE).format(minutes=int(left // 60)))
                message, sid = f"$(cat /records/segments/{index}.prompt.txt)", f"--resume {session}"
            claude = (f"/opt/agent-bin/claude -p \"{message}\" --output-format json --permission-mode bypassPermissions "
                      f"--model {shlex.quote(MODEL)} --effort {shlex.quote(EFFORT)} --strict-mcp-config "
                      f"--disallowedTools {' '.join(disallowed)} --settings {shlex.quote(MEMORY_SETTINGS)} {sid}")
            command = (f"python3 /opt/relay/netns_relay.py inner /opt/relay/socks {port}=anthropic &\n"
                       f"sleep 0.3\n{claude} < /dev/null > /records/segments/{index}.json 2> /records/segments/{index}.err")
            if os.environ.get("DRY_COMMAND"):  # sandbox check: run this instead of Claude Code, once
                command = (f"python3 /opt/relay/netns_relay.py inner /opt/relay/socks {port}=anthropic &\n"
                           f"sleep 0.3\n{os.environ['DRY_COMMAND']}")
            begun = time.time()
            was_waiting = clock["since"] is not None
            if was_waiting:  # a retry: the wait ends here unless this one hits the limit at once
                clock["paused"] += begun - clock["since"]
                clock["since"] = None
            profile = profiles[current]
            proc = subprocess.Popen(base[:1] + ["--bind", str(profile), CONFIG] + base[1:] + ["/bin/bash", "-c", command],
                                    start_new_session=True, stdout=open(out / "process.log", "ab"), stderr=subprocess.STDOUT)
            log(f"{name} segment {index} started (profile={profile.name}), {left / 60:.0f} min left")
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
            seg_json = out / "segments" / f"{index}.json"
            env_ = envelope(seg_json.read_text() if seg_json.exists() else "")
            clean = proc.returncode == 0 and env_ is not None and not env_.get("is_error")
            started_session = started_session or any((profile / "projects" / PROJECT).glob(f"{session}.jsonl"))
            limit_hit = rate_limited(env_)
            if limit_hit:  # the clock stops: from this segment's start if it was a retry during a wait, else from now
                clock["since"] = begun if was_waiting else time.time()
                if not was_waiting:
                    metadata["waits"].append(dict(start=round(clock["since"] - started), segment=index))
            elif was_waiting and metadata["waits"]:
                metadata["waits"][-1]["end"] = round(begun - started)
            row = dict(index=index, profile=str(profile), start=begun - started, end=time.time() - started,
                       active_end=round(active()), limit=limit_hit,
                       returncode=proc.returncode, timed_out=timed_out, clean=clean, subtype=(env_ or {}).get("subtype"),
                       result=str((env_ or {}).get("result", ""))[:300], **usage(env_))
            metadata["segments"].append(row)
            (out / "run.json").write_text(json.dumps(metadata, indent=2))
            log(f"{name} segment {index} ended after {row['end'] - row['start']:.0f} s: clean={clean} "
                f"timed_out={timed_out} cost={row['cost_usd']}")
            index += 1
            if timed_out or os.environ.get("DRY_COMMAND"):
                break
            if clean:
                failures = 0
                limited.clear()
                if os.environ.get("CONTINUE", "0") != "1":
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
                    if started_session:
                        move_session(profile, profiles[nxt])
                    log(f"usage limit on {profile.name}; moving session to {profiles[nxt].name}")
                    current = nxt
            log(f"segment failed ({row['result'][:120]!r}); retrying in {delay} s")
            time.sleep(min(delay, max(0, deadline() - time.time() - 30)))
    finally:
        stop.set()
        if clock["since"] is not None:
            clock["paused"] += time.time() - clock["since"]
            clock["since"] = None
        if time.time() >= hard_stop - 30 and active() < budget - 60:
            metadata["stopped_by_job_limit"] = True
        record("final")
        shutil.copytree(origin, out / "origin.git", symlinks=True)
        if (home / ".claude-memory").exists():
            shutil.copytree(home / ".claude-memory", out / "memory")
        sessions = out / "sessions"
        sessions.mkdir(exist_ok=True)
        for profile in [p for i, p in enumerate(profiles) if i != current] + [profiles[current]]:
            for path in (profile / "projects" / PROJECT).glob(f"{session}*"):
                if path.is_dir():
                    shutil.copytree(path, sessions / path.name, dirs_exist_ok=True)
                else:
                    shutil.copy2(path, sessions / path.name)
        proxy.terminate()
        relay.terminate()
        metadata.update(finished_at=time.time(), cost_usd=max([r["cost_usd"] or 0 for r in metadata["segments"]] or [0]))  # a resumed session reports its running total
        (out / "run.json").write_text(json.dumps(metadata, indent=2))
        subprocess.run(["chmod", "-R", "u+rwX", str(run_dir)])
        shutil.rmtree(run_dir, ignore_errors=True)
        log("done")


if __name__ == "__main__":
    main()
