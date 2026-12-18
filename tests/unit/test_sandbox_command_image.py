"""The Apptainer backend of sandbox_argv: which mounts map where, and what it refuses."""

from pathlib import Path

import pytest

from glossogen.team_workspace.sandbox_command import IMAGE_ORIGIN, SandboxMounts, sandbox_argv

APPTAINER = "/opt/apptainer/bin/apptainer"


@pytest.fixture(autouse=True)
def apptainer_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYNCODE_APPTAINER", APPTAINER)


def mounts(tmp_path: Path, reference: Path | None) -> SandboxMounts:
    return SandboxMounts(
        clone=tmp_path / "clone",
        origin=tmp_path / "origin.git",
        team_view=tmp_path / "view",
        team_socket=tmp_path / "agent_1.sock",
        team_bin=tmp_path / "bin",
        tmp=tmp_path / "tmp",
        env_sockets={"probe": tmp_path / "probe.sock"},
        reference=reference,
        data_room=None,
        image=tmp_path / "task.sif",
        overlay=tmp_path / "overlay",
        read_only={},
        path_dirs=(),
        devices=(),
        read_write={},
    )


def binds(argv: list[str]) -> dict[str, str]:
    """{container path: host path} of every --bind."""
    pairs = [argv[i + 1] for i, a in enumerate(argv) if a == "--bind"]
    return {p.split(":")[1]: p.split(":")[0] for p in pairs}


def env(argv: list[str]) -> dict[str, str]:
    pairs = [argv[i + 1] for i, a in enumerate(argv) if a == "--env"]
    return dict(p.split("=", 1) for p in pairs)


def test_the_image_runs_the_command_offline_with_the_clone_at_workspace(tmp_path: Path) -> None:
    (tmp_path / "clone").mkdir()
    argv = sandbox_argv(
        command="make", mounts=mounts(tmp_path=tmp_path, reference=None), env={"A": "1"}
    )
    assert argv[0] == "/usr/bin/env" and any(a.startswith("PATH=") for a in argv[1:4])
    start = argv.index(APPTAINER)
    assert argv[start + 1 : start + 3] == ["-q", "exec"]
    assert {"--containall", "--cleanenv"} <= set(argv)
    assert argv[argv.index("--network") + 1] == "none"
    assert argv[argv.index("--overlay") + 1] == str(tmp_path / "overlay")
    assert argv[-6:] == [
        str(tmp_path / "task.sif"),
        "/bin/bash",
        "--noprofile",
        "--norc",
        "-c",
        "make",
    ]
    mapped = binds(argv)
    assert mapped["/workspace"] == str(tmp_path / "clone")
    assert argv[argv.index("--home") + 1] == f"{tmp_path / 'tmp'}:/tmp"
    assert mapped[IMAGE_ORIGIN] == str(tmp_path / "origin.git")
    assert mapped["/run/env/probe.sock"] == str(tmp_path / "probe.sock")
    assert argv[argv.index("--pwd") + 1] == "/workspace"


def test_git_reaches_origin_through_its_host_path(tmp_path: Path) -> None:
    (tmp_path / "clone").mkdir()
    variables = env(
        sandbox_argv(command="git push", mounts=mounts(tmp_path=tmp_path, reference=None), env={})
    )
    assert variables["GIT_CONFIG_KEY_0"] == f"url.{IMAGE_ORIGIN}.insteadOf"
    assert variables["GIT_CONFIG_VALUE_0"] == str(tmp_path / "origin.git")
    assert variables["PATH"].startswith("/run/team/bin:/usr/local/go/bin:/usr/local/cargo/bin:")


def test_the_team_view_mount_point_is_made_in_the_clone(tmp_path: Path) -> None:
    (tmp_path / "clone").mkdir()
    sandbox_argv(command="true", mounts=mounts(tmp_path=tmp_path, reference=None), env={})
    assert (tmp_path / "clone" / ".team").is_dir()


def test_an_image_sandbox_refuses_a_host_reference(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        sandbox_argv(
            command="true", mounts=mounts(tmp_path=tmp_path, reference=tmp_path / "ref"), env={}
        )
