"""Command line for one agent's shell: its own clone, the team view read-only, nothing else.

The sandbox mounts the system read-only, the agent's clone at /workspace/repo, the team's bare
origin at its host path (so `git push origin main` works), the read-only team view at
/workspace/.team, the agent's own team socket and command directory under /run/team, any extra
sockets the scenario needs (for example a reference-program socket) under /run/env, a reference
program directory read-only at /workspace/reference when the task has one, a document collection
read-only at /workspace/dataroom when the task has one, further read-only directories at the paths
the task names (for example a toolchain and its packages), writable paths the task names (for
example a lock file the agents share), device nodes the task names (for example a GPU's
/dev/nvidia*), and a private /tmp kept across the agent's commands. Teammates' clones are never
mounted.

With `image` set, the command runs in that Apptainer image instead of over the host system: the
image supplies the system and toolchain, the clone is at /workspace (where task images keep their
workspace), origin is mounted at /run/team/origin.git with git told to use it for the host path,
and `overlay` is a per-agent directory holding the agent's changes to the image (caches, installed
files) across commands.
The network is off in both backends.
"""

import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, NamedTuple

SYSTEM_DIRECTORIES = ("/usr", "/bin", "/lib", "/lib64", "/etc/alternatives")
# In an image sandbox: where origin is mounted, and PATH (the ProgramBench task images' own, which
# puts the Go and Rust toolchains first).
IMAGE_ORIGIN = "/run/team/origin.git"
IMAGE_PATH = ":".join(
    (
        "/usr/local/go/bin",
        "/usr/local/cargo/bin",
        "/usr/local/sbin",
        "/usr/local/bin",
        "/usr/sbin",
        "/usr/bin",
        "/sbin",
        "/bin",
    )
)


class SandboxMounts(NamedTuple):
    """Host paths one agent's sandbox exposes."""

    clone: Path
    origin: Path | None
    team_view: Path | None
    team_socket: Path | None
    team_bin: Path | None
    tmp: Path
    env_sockets: dict[str, Path]
    reference: Path | None
    data_room: Path | None
    image: Path | None
    overlay: Path | None
    # Further read-only mounts, {path in the sandbox: host path}, and directories put first on PATH.
    read_only: dict[str, Path]
    path_dirs: tuple[str, ...]
    # Device nodes bound at the same path (for example a GPU's /dev/nvidia*), and further
    # writable mounts, {path in the sandbox: host path}.
    devices: tuple[str, ...]
    read_write: dict[str, Path]


def sandbox_argv(command: str, mounts: SandboxMounts, env: dict[str, str]) -> list[str]:
    """argv that runs `command` with bash inside the sandbox; `env` is the whole environment."""
    if mounts.image is not None:
        return _apptainer_argv(command=command, mounts=mounts, env=env)
    args = [
        os.environ.get("SYNCODE_BWRAP", "/usr/bin/bwrap"),
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
    ]
    for directory in SYSTEM_DIRECTORIES:
        if Path(directory).exists():
            args += ["--ro-bind", directory, directory]
    mounts.tmp.mkdir(parents=True, exist_ok=True)
    args += [
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--bind",
        str(mounts.tmp),
        "/tmp",
        "--bind",
        str(mounts.clone),
        "/workspace/repo",
    ]
    if mounts.origin is not None:
        args += ["--bind", str(mounts.origin), str(mounts.origin)]
    if mounts.team_view is not None:
        args += ["--ro-bind", str(mounts.team_view), "/workspace/.team"]
    path = "/usr/bin:/bin"
    if mounts.team_socket is not None:
        args += ["--bind", str(mounts.team_socket), "/run/team/team.sock"]
    if mounts.team_bin is not None:
        args += ["--ro-bind", str(mounts.team_bin), "/run/team/bin"]
        path = "/run/team/bin:" + path
    for name, socket_path in sorted(mounts.env_sockets.items()):
        args += ["--bind", str(socket_path), f"/run/env/{name}.sock"]
    if mounts.reference is not None:
        args += ["--ro-bind", str(mounts.reference), "/workspace/reference"]
    if mounts.data_room is not None:
        args += ["--ro-bind", str(mounts.data_room), "/workspace/dataroom"]
    for target, host in sorted(mounts.read_only.items()):
        args += ["--ro-bind", str(host), target]
    for target, host in sorted(mounts.read_write.items()):
        args += ["--bind", str(host), target]
    for device in mounts.devices:
        args += ["--dev-bind", device, device]
    if mounts.path_dirs:
        path = ":".join(mounts.path_dirs) + ":" + path
    args += ["--chdir", "/workspace/repo", "--clearenv"]
    for key, value in sorted({**env, "PATH": path, "HOME": "/tmp", "LANG": "C.UTF-8"}.items()):
        args += ["--setenv", key, value]
    args += ["/bin/bash", "--noprofile", "--norc", "-c", command]
    return args


def _apptainer_argv(command: str, mounts: SandboxMounts, env: dict[str, str]) -> list[str]:
    """The sandbox as one `apptainer exec` of `mounts.image`, with its own PID namespace (so killing
    the command's process group on a timeout ends everything it started) and no network."""
    assert mounts.image is not None and mounts.overlay is not None
    if (
        mounts.reference is not None
        or mounts.data_room is not None
        or mounts.read_only
        or mounts.path_dirs
        or mounts.devices
        or mounts.read_write
    ):
        raise ValueError(
            "an image sandbox takes its reference program, documents and tools from the image"
        )
    mounts.tmp.mkdir(parents=True, exist_ok=True)
    mounts.overlay.mkdir(parents=True, exist_ok=True)
    apptainer = os.environ.get("SYNCODE_APPTAINER") or shutil.which("apptainer")
    if apptainer is None:
        raise FileNotFoundError("apptainer is not on PATH (set SYNCODE_APPTAINER)")
    # Callers run the argv with an empty environment; Apptainer itself needs PATH (its helper
    # programs) and HOME. The command inside still gets only `env` (--cleanenv).
    host = {k: os.environ[k] for k in ("PATH", "HOME", "USER") if k in os.environ}
    args = [
        "/usr/bin/env",
        *(f"{k}={v}" for k, v in sorted(host.items())),
        apptainer,
        "-q",
        "exec",
        "--containall",
        "--cleanenv",
        "--net",
        "--network",
        "none",
        "--overlay",
        str(mounts.overlay),
        # The agent's own /tmp, also its HOME (Apptainer sets HOME and refuses --env HOME).
        "--home",
        f"{mounts.tmp}:/tmp",
        "--bind",
        f"{mounts.clone}:/workspace",
    ]
    git_env = {}
    if mounts.origin is not None:
        args += ["--bind", f"{mounts.origin}:{IMAGE_ORIGIN}"]
        git_env = {
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": f"url.{IMAGE_ORIGIN}.insteadOf",
            "GIT_CONFIG_VALUE_0": str(mounts.origin),
        }
    if mounts.team_view is not None:
        # The mount point lives in the clone; the task's .gitignore keeps it out of commits.
        (mounts.clone / ".team").mkdir(exist_ok=True)
        args += ["--bind", f"{mounts.team_view}:/workspace/.team:ro"]
    path = IMAGE_PATH
    if mounts.team_socket is not None:
        args += ["--bind", f"{mounts.team_socket}:/run/team/team.sock"]
    if mounts.team_bin is not None:
        args += ["--bind", f"{mounts.team_bin}:/run/team/bin:ro"]
        path = "/run/team/bin:" + path
    for name, socket_path in sorted(mounts.env_sockets.items()):
        args += ["--bind", f"{socket_path}:/run/env/{name}.sock"]
    args += ["--pwd", "/workspace"]
    full_env = {**env, **git_env, "PATH": path, "LANG": "C.UTF-8"}
    for key, value in sorted(full_env.items()):
        args += ["--env", f"{key}={value}"]
    args += [str(mounts.image), "/bin/bash", "--noprofile", "--norc", "-c", command]
    return args


def truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    omitted = len(text) - head - tail
    return f"{text[:head]}\n...[{omitted} characters omitted]...\n{text[-tail:]}"


def run_argv(
    argv: list[str], cwd: Path, env: dict[str, str], timeout: int, limit: int
) -> dict[str, Any]:
    """Run `argv` in its own session, killed as a group on timeout; output truncated to `limit`."""
    started = time.monotonic()
    process = subprocess.Popen(
        argv,
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        start_new_session=True,
    )
    try:
        output, _ = process.communicate(timeout=timeout)
        returncode = process.returncode
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            output, _ = process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            output = ""
        output = (output or "") + f"\n[command killed after the {timeout} s time limit]"
        returncode = 124
    return {
        "returncode": returncode,
        "output": truncate(output or "", limit),
        "seconds": round(time.monotonic() - started, 3),
    }
