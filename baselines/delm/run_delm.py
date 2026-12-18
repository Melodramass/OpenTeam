#!/usr/bin/env python3
"""DeLM's runner (runtime/runner.py) on one node, with Apptainer instead of Docker.

Kept from DeLM unchanged: the board (ProtectedBoard behind runtime.containers.handler, one secret token per
worker), the worker program (runtime/claude_api.py: the pinned Humanize driver running Claude Code
2.1.280 with DeLM's flags, tool restrictions and official time limit), /tools/context.sh, and its records
(/records/{prompt.txt, runtime.json, trajectory.jsonl, native-trajectory.jsonl, result.json}).
Changed: each worker runs in the task's cleanroom image (the arm64 rebuild of ProgramBench's
task_cleanroom_v6, envs/programbench/cleanroom), as upstream runs it in task_cleanroom_v6 plus its
/opt/native layer: the image's toolchain and reference (/opt/pbench/executable), DeLM's Python runtime
(tools/delm-native: a standalone Python 3.12 with the same packages, Humanize pinned) at /opt/native and
the arm64 Claude Code binary at /opt/agent-bin/claude, its own workspace copy at /workspace seeded with the
image's official workspace (documents and its "Initial commit"; the executable link is left out), a
per-worker overlay for its changes to the image, and its own network namespace that reaches only the board
and the Qwen proxy. Original files come from the seed directory instead of a stopped container; the
prompt is prompts/prompts_nN.py (the n=4 text without the headcount) around instruction.md. Claude Code's
model requests go to the Qwen proxy (DELM_MODEL_BASE_URL), labelled per worker.

Added for ProgramBench, which grades ONE submission per run (DeLM's own design has every worker submit to a
per-worker verifier): the last INTEGRATE_S seconds (default 900) of the TIMEOUT_S budget go to an integrator,
the same agent program (model, Claude Code flags, tool restrictions), which sees every worker's final
workspace read-only at /workers/<agent> and assembles the single solution in its own workspace; workers get
TIMEOUT_S - INTEGRATE_S. The integrator is not on the board, so the workers' roster is unchanged.
INTEGRATE_S=0 skips it.

Every SNAPSHOT_S wall seconds each running agent's workspace is archived (snapshots/<agent>/<wall>.tar.gz),
and every agent's final workspace as snapshots/<agent>/final.tar.gz. The run's result is the integrator's
final workspace; the workers' are kept for comparison (best worker, mean over workers).

  OUT=... WORKERS=8 TIMEOUT_S=9000 TASK=cppcheck PB_CLEANROOM_WORK=/path/to/pb_cleanroom PROXY_PORT=4190 \
      python3 run_delm.py
Needs `apptainer` on PATH and the task image built (cleanroom/build.sh).
"""
import json
import os
import secrets
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
DELM = Path(os.environ.get("DELM_ROOT_DIR", HERE.parent / "upstream" / "delm"))
TOOLS = Path(os.environ.get("EXT_TOOLS", HERE.parent / "tools"))
CLEANROOM = Path(os.environ.get("CLEANROOM_DIR", HERE.parents[1] / "envs/programbench/cleanroom"))
APPTAINER = os.environ.get("APPTAINER") or shutil.which("apptainer") or "apptainer"
RELAY = HERE.parent / "agensh" / "netns_relay.py"
NATIVE = TOOLS / "delm-native" / "python"
PY = "/opt/native/bin/python3.12"
CLAUDE = TOOLS / "claude-cli/node_modules/@anthropic-ai/claude-code-linux-arm64/claude"
WORKSPACE = "/workspace"
# The task image's PATH, after upstream's /opt/agent-bin.
PATH = "/opt/agent-bin:/usr/local/go/bin:/usr/local/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
# Where the model relay listens inside each worker's network namespace.
MODEL_PORT = 4190
MODEL = "claude-opus-5-5"
EFFORT = "xhigh"

sys.path.insert(0, str(DELM))
sys.path.insert(0, str(HERE.parent))
from board.protected_board import ProtectedBoard  # noqa: E402
from prompts.prompts_nN import worker_prompt  # noqa: E402
from runtime.containers import handler  # noqa: E402


def log(message):
    print(f"[delm] {time.strftime('%H:%M:%S')} {message}", file=sys.stderr, flush=True)


def seed_fetch(seed):
    def fetch(path):
        target = Path(path if path.startswith("/") else f"{WORKSPACE}/{path}")
        try:
            relative = target.relative_to(WORKSPACE)
        except ValueError:
            return None
        file = seed / relative
        return file.read_bytes() if file.is_file() else None
    return fetch


def sandbox(image, worker_dir, workspace, home, overlay, socks, environment, command, extra):
    """One worker process in the task image: offline except for the relayed board and model, its own PID
    namespace (stopping it stops everything it started), the image's /etc with our hosts file."""
    ro = lambda src, dst: ["--bind", f"{src}:{dst}:ro"]
    argv = [APPTAINER, "-q", "exec", "--containall", "--cleanenv", "--net", "--network", "none",
            "--overlay", str(overlay), "--home", f"{home}:/root",
            *ro(NATIVE, "/opt/native"), *ro(CLAUDE, "/opt/agent-bin/claude"),
            *ro(DELM / "runtime/__init__.py", "/tools/runtime/__init__.py"),
            *ro(DELM / "runtime/config.py", "/tools/runtime/config.py"),
            *ro(DELM / "runtime/claude_api.py", "/tools/worker.py"),
            *ro(DELM / "runtime/native_worker.py", "/tools/native_worker.py"),
            *ro(DELM / "board/context_client.py", "/tools/context_client.py"),
            *ro(DELM / "board/context.sh", "/tools/context.sh"),
            *ro(worker_dir / "api_key", "/run/secrets/anthropic_api_key"),
            *ro(socks.parent / "hosts", "/etc/hosts"),
            *ro(RELAY, "/opt/relay/netns_relay.py"), "--bind", f"{socks}:/opt/relay/socks",
            "--bind", f"{worker_dir}:/records", "--bind", f"{workspace}:{WORKSPACE}", "--pwd", WORKSPACE]
    for source, target in extra:
        argv += ro(source, target)
    for key, value in environment.items():
        argv += ["--env", f"{key}={value}"]
    relay = (f"python3 /opt/relay/netns_relay.py inner /opt/relay/socks {environment['_BOARD_PORT']}=board "
             f"{MODEL_PORT}=model &")
    return argv + [str(image), "/bin/bash", "-c", f"{relay}\nsleep 0.3\nexec {PY} {command}"]


INTEGRATOR = """{task}

You are the integrator of a team of {count} workers who worked on this task in parallel, each in a workspace of
its own, sharing findings and files through a board. Their final workspaces are read-only at {workers}.
The team submits ONE solution: your workspace, which starts as the task's original files. Within {minutes}
minutes, put the team's best complete solution in it. Look at what each worker built, check which ones build
with their compile.sh and how closely their ./executable matches the reference on inputs you choose, and
combine or pick their work. Before you finish, make sure that ./compile.sh at the root of your workspace builds
./executable there.
"""


def task_files(image, seed):
    """The image's official workspace (documents and git history) as the seed, without the link to the
    reference: workers find it at /opt/pbench/executable, and ./executable is what compile.sh builds."""
    subprocess.run([APPTAINER, "-q", "exec", "--containall", "--bind", f"{seed}:/seed", str(image),
                    "cp", "-a", "/opt/pbench/seed/.", "/seed/"], check=True)
    (seed / "executable").unlink(missing_ok=True)


def snapshot_loop(workers, out, stop, interval):
    while not stop.wait(interval):
        snapshot(workers, out)


def snapshot(workers, out, label=None):
    stamp = label or f"{time.time():.0f}"
    for name, workspace in list(workers.items()):
        target = out / "snapshots" / name
        target.mkdir(parents=True, exist_ok=True)
        with tarfile.open(target / f"{stamp}.tar.gz", "w:gz") as archive:
            archive.add(workspace, arcname=".", filter=lambda m: None if m.name.endswith("/executable") else m)


def main():
    out = Path(os.environ["OUT"]).resolve()
    run_dir = Path(os.environ.get("RUN_DIR", "/tmp/dl"))
    count = int(os.environ.get("WORKERS", "8"))
    timeout = int(os.environ.get("TIMEOUT_S", "9000"))
    name = os.environ["TASK"]
    spec = json.loads((CLEANROOM / "tasks.json").read_text())[name]
    image = Path(os.environ["PB_CLEANROOM_WORK"]) / name / f"{name}_cleanroom_arm64.sif"
    proxy_port = int(os.environ.get("PROXY_PORT", "4190"))
    out.mkdir(parents=True, exist_ok=False)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed = out / "seed"
    seed.mkdir()
    task_files(image, seed)
    docs = ", ".join(f"`{doc}`" for doc in spec["docs"])
    task = (HERE / "instruction.md").read_text().format(instance_id=spec["instance_id"], docs=docs)
    roster = [f"agent-{i}" for i in range(1, count + 1)]
    actors = {secrets.token_hex(16): actor for actor in roster}

    context = ProtectedBoard(out / "context.sqlite", roster, seed_fetch(seed))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(context, actors))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    board_port = server.server_port
    socks = run_dir / "socks"
    socks.mkdir(exist_ok=True)
    (run_dir / "hosts").write_text("127.0.0.1 localhost host.docker.internal model-proxy\n::1 localhost\n")
    relay_log = open(out / "relay-host.log", "ab")
    relay = subprocess.Popen([sys.executable, str(RELAY), "host", str(socks), f"board={board_port}", f"model={proxy_port}"],
                             stdout=relay_log, stderr=subprocess.STDOUT)
    while not all((socks / f"{n}.sock").exists() for n in ("board", "model")):
        time.sleep(0.2)
    integrate = int(os.environ.get("INTEGRATE_S", "900"))
    worker_timeout = timeout - integrate
    if worker_timeout <= 0:
        raise ValueError("TIMEOUT_S must exceed INTEGRATE_S")
    metadata = dict(count=count, model=MODEL, effort=EFFORT, harness="claude-code", timeout_seconds=timeout,
                    worker_timeout_seconds=worker_timeout, integrate_seconds=integrate,
                    startup_protocol="worker-planned-nN", board_port=board_port, started_at=time.time(),
                    task=spec["instance_id"], image=str(image))
    active = {}  # workspaces the snapshot thread archives: the workers', then the integrator's
    stop = threading.Event()

    def prepare(actor, token, prompt, agent_timeout, extra):
        """An agent's records, workspace (a copy of the seed), home and overlay, and DeLM's preflight in it."""
        worker_dir, workspace, home = out / actor, run_dir / "ws" / actor, run_dir / "home" / actor
        overlay = run_dir / "overlay" / actor
        overlay.mkdir(parents=True)
        worker_dir.mkdir()
        shutil.copytree(seed, workspace)
        home.mkdir(parents=True)
        (worker_dir / "api_key").write_text(f"delm-{actor}\n")  # the proxy's per-worker label, not a secret
        (worker_dir / "api_key").chmod(0o600)
        (worker_dir / "context-command-errors.jsonl").touch()
        (worker_dir / "prompt.txt").write_text(prompt)
        environment = dict(WORKER_NAME=actor, TASK_WORKSPACE=WORKSPACE, AGENT_MODEL=MODEL, AGENT_EFFORT=EFFORT,
                           AGENT_TIMEOUT_SECONDS=agent_timeout, AGENT_AUTHENTICATION="api-key",
                           CONTEXT_URL=f"http://host.docker.internal:{board_port}", CONTEXT_TOKEN=token,
                           CONTEXT_PYTHON=PY, CONTEXT_LIBRARY_PATH="", LANG="C.UTF-8", PATH=PATH,
                           DELM_MODEL_BASE_URL=f"http://model-proxy:{MODEL_PORT}", _BOARD_PORT=board_port)
        # DeLM's preflight, minus the TLS probe of the provider (the sandbox is offline by design).
        check = ("import json,os,sys; sys.path.insert(0,'/tools'); import worker; worker.clean_environment(os.environ); "
                 "import urllib.request; "
                 f"assert json.load(urllib.request.urlopen('http://host.docker.internal:{board_port}/health',timeout=5))['ready']; "
                 "print(json.dumps(worker.preflight(os.environ)))")
        argv = sandbox(image, worker_dir, workspace, home, overlay, socks, environment, f"-c {json.dumps(check)}", extra)
        result = subprocess.run(argv, capture_output=True, text=True, timeout=120)
        (worker_dir / "preflight.json").write_text(json.dumps(dict(returncode=result.returncode,
                                                                   stdout=result.stdout, stderr=result.stderr)))
        if result.returncode:
            raise RuntimeError(f"preflight failed for {actor}: {result.stderr[-2000:]}")
        (worker_dir / "runtime.json").write_text(json.dumps(json.loads(result.stdout.strip().splitlines()[-1]), indent=2))
        return (actor, worker_dir, workspace, home, overlay, environment, extra)

    def launch(prepared):
        live = []
        for actor, worker_dir, workspace, home, overlay, environment, extra in prepared:
            log_file = (worker_dir / "process.log").open("w")
            proc = subprocess.Popen(sandbox(image, worker_dir, workspace, home, overlay, socks, environment,
                                            "/tools/worker.py", extra), stdout=log_file, stderr=subprocess.STDOUT)
            live.append((actor, proc, log_file))
            active[actor] = workspace
            log(f"launched {actor}")
        return live

    def wait(live, deadline, on_end):
        while any(p.poll() is None for _, p, _ in live) and time.time() < deadline:
            for actor, proc, _ in live:
                if proc.poll() is not None and not metadata.get(f"ended_{actor}"):
                    metadata[f"ended_{actor}"] = time.time()
                    on_end(actor)
                    log(f"{actor} ended rc={proc.returncode}")
            time.sleep(2)

    def finish(live):
        """Stop what still runs, then the final snapshot and a copy of each workspace."""
        for actor, proc, log_file in live:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                log(f"{actor} stopped")
            log_file.close()
        finished = {actor: active.pop(actor) for actor, _, _ in live}
        snapshot(finished, out, label="final")
        for actor, workspace in finished.items():
            shutil.copytree(workspace, out / actor / "workspace", symlinks=True, dirs_exist_ok=True)

    workers, integrator = [], []
    try:
        prepared = [prepare(actor, token, worker_prompt(task, actor, roster, WORKSPACE), worker_timeout, ())
                    for token, actor in actors.items()]
        threading.Thread(target=snapshot_loop, args=(active, out, stop, int(os.environ.get("SNAPSHOT_S", "600"))),
                         daemon=True).start()
        workers = launch(prepared)
        for actor in roster:
            context.session_state(actor, "running")
        metadata["launched_at"] = time.time()
        (out / "run.json").write_text(json.dumps(metadata, indent=2))
        # Each worker's own timer ends it worker_timeout after its model start; the grace covers shutdown.
        wait(workers, time.time() + worker_timeout + 120, lambda actor: context.session_state(actor, "ended"))
        finish(workers)
        workers = []
        if integrate:
            # Our adaptation to ProgramBench, which grades ONE submission per run: the same agent program reads
            # every worker's final workspace and assembles the team's single solution in its own workspace.
            extra = [(run_dir / "ws" / actor, f"/workers/{actor}") for actor in roster]
            prompt = INTEGRATOR.format(task=task, count=count, workers=", ".join(f"/workers/{a}" for a in roster),
                                       minutes=integrate // 60)
            integrator = launch([prepare("integrator", "none", prompt, integrate, extra)])
            metadata["integrator_launched_at"] = time.time()
            (out / "run.json").write_text(json.dumps(metadata, indent=2))
            wait(integrator, time.time() + integrate + 120, lambda actor: None)
            finish(integrator)
            integrator = []
    finally:
        stop.set()
        for live in (workers, integrator):
            if live:
                finish(live)
        context.stop()
        server.shutdown()
        (out / "context-events.json").write_text(json.dumps(context.export(), indent=1, default=str))
        relay.terminate()
        metadata["finished_at"] = time.time()
        (out / "run.json").write_text(json.dumps(metadata, indent=2))
        log("done")


if __name__ == "__main__":
    main()
