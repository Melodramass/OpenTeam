#!/usr/bin/env python3
"""Agensh's team driver (agensh/team_run.py) on the process stack of stack.py instead of Docker Compose.

Only the methods that reach Docker are replaced; waking, reminders, the idle watchdog, board and Mattermost
logic run unchanged. Additions for the comparison with our harness:
  - the ProgramBench prepare hook is replaced: as upstream's prepare.sh, the seed is the task image's official
    /workspace without its .git and its executable (taken from the arm64 cleanroom image,
    envs/programbench/cleanroom, instead of `docker cp`), and the reference is the image's own
    /opt/pbench/executable, since workers run in that image (stack.py);
  - snapshots.jsonl: every SNAPSHOT_S wall seconds the head of main (sha + wall time) is fetched into a local
    mirror, for score-over-time curves (grade.py).

  RUN_DIR=/tmp/ah WORKERS=8 HOURS=2.5 OUT=... TASK=cppcheck PB_CLEANROOM_WORK=/path/to/pb_cleanroom \
      UPSTREAM=http://127.0.0.1:4190 python3 team_run.py
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stack as stack_module  # noqa: E402
from stack import AGENSH, PORTS, Stack, write_profile  # noqa: E402

sys.path.insert(0, str(AGENSH))
from agensh import schedule, team_run  # noqa: E402
from agensh.pack import load_pack  # noqa: E402
from agensh.team_run import Fatal, TeamRun, log, output, read_profile, render_prompt, run  # noqa: E402

CLEANROOM = Path(os.environ.get("CLEANROOM_DIR", HERE.parents[1] / "envs/programbench/cleanroom"))
# The task (pandoc | cppcheck | ctags) as the driver is started; TASK is then reset to the ProgramBench id,
# which is what the pack's ${TASK} means.
NAME = os.environ.get("TASK", "pandoc")
SPEC = json.loads((CLEANROOM / "tasks.json").read_text())[NAME]
PROFILE = f"programbench-{NAME}"
TASK = SPEC["instance_id"]
IMAGE = Path(os.environ.get("PB_CLEANROOM_WORK", "/nonexistent")) / NAME / f"{NAME}_cleanroom_arm64.sif"


def http_json(url, data=None, method=None):
    request = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=15) as response:
        return json.loads(response.read().decode())


class BwrapRun(TeamRun):
    def __init__(self, pack, stack):
        super().__init__(pack)
        self.stack = stack
        self.snapshot_dir = Path(os.environ["OUT"]) / "snapshots"

    # ---------------------------------------------------------------- prepare and bring-up
    def prepare(self):
        seed = self.task_out / "_seed"
        if seed.exists():
            shutil.rmtree(seed)
        seed.mkdir(parents=True)
        subprocess.run([stack_module.APPTAINER, "-q", "exec", "--containall", "--bind", f"{seed}:/seed", str(IMAGE),
                        "cp", "-a", "/opt/pbench/seed/.", "/seed/"], check=True)
        shutil.rmtree(seed / ".git")
        (seed / "executable").unlink()
        (self.task_out / ".seed_path").write_text(f"{seed}\n")
        (self.task_out / "compose.env").write_text(f"PBENCH_IMAGE={IMAGE}\n")

    def bring_up(self):
        log(f"bringing up {self.profile} as host processes (no Docker)")
        self.stack.infra()

    def start_agent_containers(self, index, name):
        self.stack.start_agent(index)
        log(f"started worker and router for {name}")

    def make(self, *arguments, quiet=False, check=False):
        if "down" in arguments:
            self.stack.down()
        return subprocess.CompletedProcess(arguments, 0)

    # ---------------------------------------------------------------- stand-ins for agensh's docker exec
    def docker_ps(self, *filters, all_containers=False, fmt=None):
        return []

    def mysql_query(self, sql):
        code, text = self.stack.mysql_cli(sql, database="omcgitea")
        return code, text

    def fresh_sessions(self):
        code, _ = self.mysql_query("DELETE FROM agent_kv WHERE k LIKE 'acp_session_id:%';")
        if code != 0:
            raise Fatal("could not clear the stored ACP sessions for a fresh resume")

    def mysql_pending(self, container, password, agent):
        code, text = self.mysql_query(f"SELECT COUNT(*) FROM events WHERE agent='{agent}' "
                                      "AND state IN ('pending','sending','retrying','failed');")
        return text.strip() if code == 0 else None

    def board_note(self, kind, content):
        body = json.dumps({"thread_id": "harness", "type": kind, "content": content[:100]}).encode()
        try:
            http_json(f"http://127.0.0.1:{PORTS['board']}/board/{self.pack.board_id}/note", body, "POST")
        except OSError:
            log(f"WARN: could not post the {kind} board entry")

    def board_entries(self):
        try:
            return http_json(f"http://127.0.0.1:{PORTS['board']}/board/{self.pack.board_id}/read_all?viewer=harness"
                             ).get("entries", [])
        except OSError:
            return None

    def team_tokens(self):
        try:
            agents = http_json(f"http://127.0.0.1:{PORTS['egress']}/usage").get("agents", {})
        except OSError:
            return None
        return sum(a.get("input_tokens", 0) + a.get("output_tokens", 0) for a in agents.values())

    def dump_board_lifecycle(self):
        with open(self.task_out / "board-lifecycle.log", "a") as stream:
            try:
                for board in http_json(f"http://127.0.0.1:{PORTS['board']}/healthz")["boards"]:
                    path = http_json(f"http://127.0.0.1:{PORTS['board']}/board/{board}/lifecycle?viewer=harness",
                                     b"", "POST").get("path")
                    print(board, path, file=stream)
            except OSError as error:
                print("lifecycle dump failed:", error, file=stream)

    def quiesce(self):
        log("quiesce: stopping routers, then letting workers archive (up to 600s)")
        self.stack.stop_routers()
        self.stack.stop_workers(grace=600)
        return run([sys.executable, str(AGENSH / "agent/archive.py"), "check", str(self.profile_data)]).returncode == 0

    def save_service_logs(self):
        directory = self.task_out / "service-logs"
        shutil.copytree(self.stack.logs, directory, dirs_exist_ok=True)
        (directory / "captured-at.txt").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")

    def watchdog(self, total_seconds):
        """team_run.watchdog, reading the session journals directly instead of through `sudo -n find`."""
        agents_root = Path(self.values.get("DATA_ROOT")) / self.profile / "agents"
        dedup = self.task_out / "_watchdog"
        dedup.mkdir(parents=True, exist_ok=True)
        session_subdir = team_run.SESSION_DIRS.get(self.values.get("AGENT_HARNESS", ""), team_run.DEFAULT_SESSION_DIR)
        threshold = team_run.env_int("WORKER_IDLE_THRESHOLD", 600)
        repeat = team_run.env_int("WORKER_IDLE_REPEAT", 600)
        interval = team_run.env_int("WORKER_CHECK_INTERVAL", 60)
        start = time.time()
        while not self.stop.is_set():
            now = time.time()
            elapsed = now - start
            if elapsed >= total_seconds:
                break
            phase = schedule.idle_phase(total_seconds, total_seconds - int(elapsed))
            for agent_dir in sorted(glob.glob(str(agents_root / f"{self.org}-*worker*"))):
                times = [os.path.getmtime(p) for p in glob.glob(os.path.join(agent_dir, session_subdir, "**", "*.jsonl"),
                                                                 recursive=True)]
                if not times:
                    continue
                self.consider_nudge(os.path.basename(agent_dir), int(now) - int(max(times)), int(now), dedup, phase,
                                    threshold, repeat, "local", "local")
            self.stop.wait(interval)

    # ---------------------------------------------------------------- snapshots of main
    def snapshot_loop(self, interval):
        mirror = self.snapshot_dir / "main.git"
        record = self.snapshot_dir / "snapshots.jsonl"
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        if not mirror.exists():
            run(["git", "init", "-q", "--bare", str(mirror)], check=True)
        last = None
        while True:
            fetched = run(["git", "-C", str(mirror), "fetch", "-q", self.gitea_url(), "+refs/heads/main:refs/heads/main"],
                          quiet=True).returncode == 0
            if fetched:
                code, sha = output(["git", "-C", str(mirror), "rev-parse", "refs/heads/main"])
                sha = sha.strip()
                if code == 0 and sha != last:
                    run(["git", "-C", str(mirror), "tag", "-f", f"snap-{int(time.time())}", sha], quiet=True)
                with open(record, "a") as f:
                    f.write(json.dumps({"wall": time.time(), "sha": sha if code == 0 else None,
                                        "since_wake": time.time() - (self.run_t0 or time.time())}) + "\n")
                last = sha
            if self.stop.wait(interval):
                break

    def drive(self):
        self.start_thread(self.snapshot_loop, int(os.environ.get("SNAPSHOT_S", "300")))
        super().drive()

    def resume_drive(self):
        self.start_thread(self.snapshot_loop, int(os.environ.get("SNAPSHOT_S", "300")))
        super().resume_drive()

    def finalize(self, reason, workers_running=True):
        self.snapshot_once_more()
        super().finalize(reason, workers_running)

    def teardown(self, code):
        self.snapshot_once_more()
        super().teardown(code)

    def snapshot_once_more(self):
        mirror = self.snapshot_dir / "main.git"
        if mirror.exists():
            run(["git", "-C", str(mirror), "fetch", "-q", self.gitea_url(), "+refs/heads/main:refs/heads/main"], quiet=True)
            code, sha = output(["git", "-C", str(mirror), "rev-parse", "refs/heads/main"])
            with open(self.snapshot_dir / "snapshots.jsonl", "a") as f:
                f.write(json.dumps({"wall": time.time(), "sha": sha.strip() if code == 0 else None, "final": True,
                                    "since_wake": time.time() - (self.run_t0 or time.time())}) + "\n")


def main():
    run_dir = Path(os.environ.get("RUN_DIR", "/tmp/ah"))
    out = Path(os.environ["OUT"])
    out.mkdir(parents=True, exist_ok=True)
    workers = int(os.environ.get("WORKERS", "8"))
    harness = Path(os.environ.get("HARNESS_CONFIG", HERE / "harness_qwen.json"))
    env_file = AGENSH / f".env.{PROFILE}"
    if os.environ.get("AGENSH_MODE") == "resume":
        # Agensh's own resume: same services and passwords (the restored DATA_ROOT needs them), fresh native
        # sessions, a resume brief with the team's state (agensh/team_run.py resume_drive).
        shutil.copy(out / "profile.env", env_file)
        values = read_profile(env_file)
        state = out / "agensh" / TASK / "run_state.json"
        if not state.exists():  # the ProgramBench pack never writes one; the stopped segment counts as paused
            state.write_text(json.dumps({"state": "paused", "segments": [{"mode": "run", "ended": "interrupted"}]}))
    else:
        values = write_profile(env_file, run_dir, workers, harness)
        shutil.copy(env_file, out / "profile.env")
    os.environ.update(PROFILE=PROFILE, TASK=TASK, OUT_DIR=str(out / "agensh"), SKIP_EVAL="1",
                      HARNESS_CONFIG=str(harness), AGENSH_PACK="programbench")
    os.environ.setdefault("HOURS", "2.5")
    run_dir.mkdir(parents=True, exist_ok=True)
    stack = Stack(values, run_dir, out / "logs", IMAGE, os.environ.get("UPSTREAM", "http://127.0.0.1:4190"))
    pack = load_pack("programbench")
    if os.environ.get("AGENSH_MODE") == "resume":
        import dataclasses
        pack = dataclasses.replace(pack, resumable=True)
    try:
        BwrapRun(pack, stack).main()
    finally:
        stack.down()


if __name__ == "__main__":
    main()
