#!/usr/bin/env python3
"""mini-SWE-agent's ProgramBench baseline (`mini-extra programbench`) on one instance, without Docker.

The agent is upstream's, unchanged: ProgramBenchAgent from minisweagent.run.benchmarks.programbench, the
shipped config/benchmarks/programbench.yaml (prompts, wall_time_limit_seconds 21600, 180 s command timeout,
observation template) and LitellmModel; MODEL_CONFIG sets the model and removes upstream's 1000-step limit. One
agent, no relay: the run ends when it submits, its context overflows or the wall limit is reached. Only the environment is ours. Upstream starts a
docker container of the x86 task_cleanroom_v6 image and runs each command with `docker exec`; without
docker, each command runs in our image sandbox (glossogen team_workspace.sandbox_command, the
`apptainer exec` of our arm64 cleanroom image that our own agents use), one fresh process per command
as with docker exec, without network. /workspace is a host directory seeded from the image's
/opt/pbench/seed (the documents, the initial commit, ./executable linking to the run-only reference). The
submission is that directory, as upstream's submission.tar.gz is the container's /workspace.

The model and sampling come from a second config merged over upstream's (MODEL_CONFIG). Every SNAPSHOT_S
seconds the workspace is archived to snapshots/<elapsed>.tar.gz for a score-vs-time curve.

  OUT=... IMAGE=.../pandoc_cleanroom_arm64.sif INSTANCE_ID=jgm__pandoc.5caad90 MODEL_CONFIG=qwen38.yaml \
      python run_miniswe.py
"""
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import tarfile
import threading
import time
import traceback
from pathlib import Path

import yaml
from minisweagent.config import builtin_config_dir
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models import get_model
from minisweagent.run.benchmarks.programbench import ProgramBenchAgent
from minisweagent.utils.serialize import recursive_merge

AGENT_COM = Path(os.environ.get("OPENTEAM_ROOT", Path(__file__).resolve().parents[2]))
_spec = importlib.util.spec_from_file_location(
    "sandbox_command", AGENT_COM / "src/glossogen/team_workspace/sandbox_command.py")
sandbox_command = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sandbox_command)

UPSTREAM_CONFIG = builtin_config_dir / "benchmarks" / "programbench.yaml"
OUTPUT_LIMIT = 50_000_000  # upstream's observation template elides long output itself


class SandboxEnvironment(LocalEnvironment):
    """Each command is one `apptainer exec` of the task image with /workspace bound to a host directory."""

    def __init__(self, *, workspace, tmp, overlay, image, **kwargs):
        super().__init__(**kwargs)
        self.workspace = workspace
        self.mounts = sandbox_command.SandboxMounts(
            clone=workspace, origin=None, team_view=None, team_socket=None, team_bin=None, tmp=tmp,
            env_sockets={}, reference=None, data_room=None, image=image, overlay=overlay, read_only={},
            path_dirs=())

    def execute(self, action, cwd="", *, timeout=None):
        command = action.get("command", "")
        if cwd and cwd != "/workspace":
            command = f"cd {shlex.quote(cwd)} && {command}"
        timeout = timeout or self.config.timeout
        argv = sandbox_command.sandbox_argv(command=command, mounts=self.mounts, env=dict(self.config.env))
        result = sandbox_command.run_argv(argv=argv, cwd=self.workspace, env={}, timeout=timeout,
                                          limit=OUTPUT_LIMIT)
        output = {"output": result["output"], "returncode": result["returncode"], "exception_info": ""}
        if result["returncode"] == 124 and result["output"].endswith("time limit]"):
            # What upstream's docker environment reports for a command that times out.
            output["exception_info"] = f"An error occurred while executing the command: Command timed out after {timeout} seconds"
            output["extra"] = {"exception_type": "TimeoutExpired"}
        self._check_finished(output)
        return output


def snapshot(workspace, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".partial")
    with tarfile.open(partial, "w:gz") as archive:
        archive.add(workspace, arcname=".")
    partial.rename(target)


def main():
    out = Path(os.environ["OUT"]).resolve()
    image = Path(os.environ["IMAGE"])
    iid = os.environ["INSTANCE_ID"]
    interval = int(os.environ.get("SNAPSHOT_S", "1800"))
    instance_dir = out / iid
    # The overlay (and the sandbox's /tmp) must be on node-local disk: Apptainer refuses an NFS upper dir.
    local = Path(os.environ.get("SANDBOX_DIR", f"/tmp/{os.environ.get('USER', 'user')}/miniswe_{os.getpid()}"))
    workspace, tmp, overlay = out / "workspace", local / "tmp", local / "overlay"
    if workspace.exists():
        raise SystemExit(f"{workspace} exists: this runner does not resume")
    workspace.mkdir(parents=True)
    apptainer = os.environ.get("SYNCODE_APPTAINER") or shutil.which("apptainer")
    subprocess.run([apptainer, "-q", "exec", "--bind", f"{workspace}:/seed_out", str(image),
                    "cp", "-a", "/opt/pbench/seed/.", "/seed_out/"], check=True)

    config = recursive_merge(yaml.safe_load(UPSTREAM_CONFIG.read_text()),
                             yaml.safe_load(Path(os.environ["MODEL_CONFIG"]).read_text()))
    if os.environ.get("WALL_S"):  # smoke tests only; the baseline runs upstream's 21600 s
        config["agent"]["wall_time_limit_seconds"] = int(os.environ["WALL_S"])
    (out / "config.json").write_text(json.dumps(config, indent=1, default=str))
    env_config = {k: config["environment"][k] for k in ("cwd", "env", "timeout")}
    env = SandboxEnvironment(workspace=workspace, tmp=tmp, overlay=overlay, image=image, **env_config)
    env.execute({"command": 'git config user.name "mini-swe-agent" && git config user.email "mini-swe-agent@proton.me"'})

    started = time.time()
    stop = threading.Event()

    def snapshot_loop():
        while not stop.wait(interval):
            snapshot(workspace, out / "snapshots" / f"{int(time.time() - started)}.tar.gz")

    threading.Thread(target=snapshot_loop, daemon=True).start()
    agent, exit_status, extra = None, None, {}
    try:
        model = get_model(config=config["model"])
        agent_config = dict(config["agent"], output_path=str(instance_dir / f"{iid}.traj.json"))
        agent = ProgramBenchAgent(model, env, progress_manager=_NoProgress(), instance_id=iid, **agent_config)
        agent.extra_template_vars = {"instance": {"instance_id": iid}}
        exit_status = agent.run().get("exit_status")
    except Exception as e:  # upstream records the exception as the exit status and still submits
        exit_status = type(e).__name__
        extra = {"traceback": traceback.format_exc(), "exception_str": str(e)}
    finally:
        stop.set()
        elapsed = time.time() - started
        snapshot(workspace, instance_dir / "submission.tar.gz")
        (out / "snapshots").mkdir(exist_ok=True)
        shutil.copy(instance_dir / "submission.tar.gz", out / "snapshots" / "final.tar.gz")
        if agent is not None:
            agent.save(instance_dir / f"{iid}.traj.json",
                       {"info": {"exit_status": exit_status, **extra}, "instance_id": iid})
        (out / "result.json").write_text(json.dumps(dict(exit_status=exit_status, elapsed_seconds=round(elapsed),
                                                         steps=getattr(agent, "n_calls", None), **extra), indent=1))
        print(f"exit_status={exit_status} elapsed={elapsed:.0f}s", flush=True)


class _NoProgress:
    """The progress manager ProgressTrackingAgent reports to; batch progress has no meaning for one instance."""

    def update_instance_status(self, *args, **kwargs):
        pass

    def on_instance_start(self, *args, **kwargs):
        pass

    def on_instance_end(self, *args, **kwargs):
        pass


if __name__ == "__main__":
    main()
