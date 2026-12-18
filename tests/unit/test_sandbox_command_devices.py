"""The bwrap sandbox binds the device nodes and writable paths a task names.

An image sandbox refuses them.
"""

from pathlib import Path

import pytest

from glossogen.team_workspace.sandbox_command import SandboxMounts, sandbox_argv


def mounts_with(
    tmp_path: Path, devices: tuple[str, ...], read_write: dict[str, Path], image: Path | None
):
    return SandboxMounts(
        clone=tmp_path / "clone",
        origin=None,
        team_view=None,
        team_socket=None,
        team_bin=None,
        tmp=tmp_path / "tmp",
        env_sockets={},
        reference=None,
        data_room=None,
        image=image,
        overlay=tmp_path / "overlay",
        read_only={},
        path_dirs=(),
        devices=devices,
        read_write=read_write,
    )


def test_bwrap_binds_devices_and_writable_paths(tmp_path: Path) -> None:
    lock_dir = tmp_path / "locks"
    mounts = mounts_with(
        tmp_path=tmp_path,
        devices=("/dev/nvidia0", "/dev/nvidiactl"),
        read_write={"/run/kernel/locks": lock_dir},
        image=None,
    )
    argv = sandbox_argv(command="true", mounts=mounts, env={})
    joined = " ".join(argv)
    assert "--dev-bind /dev/nvidia0 /dev/nvidia0" in joined
    assert "--dev-bind /dev/nvidiactl /dev/nvidiactl" in joined
    assert f"--bind {lock_dir} /run/kernel/locks" in joined
    # The device binds come after the minimal /dev, so they are not hidden by it.
    assert argv.index("--dev") < argv.index("--dev-bind")


def test_image_sandbox_refuses_devices(tmp_path: Path) -> None:
    mounts = mounts_with(
        tmp_path=tmp_path, devices=("/dev/nvidia0",), read_write={}, image=tmp_path / "x.sif"
    )
    with pytest.raises(ValueError):
        sandbox_argv(command="true", mounts=mounts, env={})
