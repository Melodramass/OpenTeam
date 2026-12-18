"""Shell sandbox for the investigation adapter; private bank files are never mounted."""
import os
from pathlib import Path


def shell_argv(command, workspace, sock_path, agent):
    args = [os.environ.get("SYNCODE_BWRAP", "/usr/bin/bwrap"), "--unshare-all", "--die-with-parent", "--new-session"]
    # /etc/alternatives: the host's /usr/bin/ld links through it, so without it gcc compiles but cannot link.
    for directory in ("/usr", "/bin", "/lib", "/lib64", "/etc/alternatives"):
        if Path(directory).exists():
            args += ["--ro-bind", directory, directory]
    sock_dir = str(Path(sock_path).parent)
    if agent == "grader":
        tmp = ["--tmpfs", "/tmp"]
    else:
        # Each agent keeps one /tmp across its commands, as a normal shell would.
        keep = Path(sock_dir, "tmp", agent)
        keep.mkdir(parents=True, exist_ok=True)
        tmp = ["--bind", str(keep), "/tmp"]
    args += ["--proc", "/proc", "--dev", "/dev", *tmp,
             "--bind", str(workspace), "/workspace/repo", "--bind", sock_dir, sock_dir,
             "--chdir", "/workspace/repo", "--clearenv",
             "--setenv", "PATH", (sock_dir + "/bin:" if Path(sock_dir, "bin").is_dir() else "") + "/usr/bin:/bin",
             "--setenv", "HOME", "/tmp", "--setenv", "LANG", "C.UTF-8",
             "--setenv", "SYNCODE_AGENT", agent, "--setenv", "SYNCODE_PROBE_SOCK", str(sock_path),
             "--setenv", "PYTHONDONTWRITEBYTECODE", "1",
             "/bin/bash", "--noprofile", "--norc", "-c", command]
    return args
