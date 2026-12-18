"""Directories stored as one archive: round trip, background archiver, git workspace checkpoints."""

import subprocess
from pathlib import Path

from glossogen.team_workspace.directory_archive import extract_archive, write_archive
from glossogen.team_workspace.git_workspace import GitWorkspace
from glossogen.team_workspace.run_dir_archiver import RunDirArchiver


def test_an_archive_unpacks_to_the_same_tree_and_excludes_only_the_top_level_match(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    (source / "seed").mkdir(parents=True)
    (source / "seed" / "a.txt").write_text("dropped")
    (source / "clones" / "seed").mkdir(parents=True)
    (source / "clones" / "seed" / "b.txt").write_text("kept")
    (source / "link").symlink_to("clones")
    archive = write_archive(
        directory=source, archive=tmp_path / "out" / "x.tar.gz", exclude=("./seed",)
    )
    assert archive.exists() and not (tmp_path / "out" / "x.tar.gz.part").exists()
    copy = extract_archive(archive=archive, directory=tmp_path / "copy")
    assert not (copy / "seed").exists()
    assert (copy / "clones" / "seed" / "b.txt").read_text() == "kept"
    assert (copy / "link").is_symlink()


def test_an_unreadable_file_is_left_out_and_the_rest_is_archived(tmp_path: Path) -> None:
    source = tmp_path / "source"
    (source / "agent_1").mkdir(parents=True)
    (source / "agent_1" / "notes.md").write_text("kept")
    locked = source / "agent_1" / "noperm.md"
    locked.write_text("secret")
    locked.chmod(0)
    try:
        archive = write_archive(directory=source, archive=tmp_path / "x.tar.gz", exclude=())
    finally:
        locked.chmod(0o644)
    copy = extract_archive(archive=archive, directory=tmp_path / "copy")
    assert (copy / "agent_1" / "notes.md").read_text() == "kept"
    assert not (copy / "agent_1" / "noperm.md").exists()


def test_the_archiver_writes_every_submitted_directory_before_drain_returns(tmp_path: Path) -> None:
    archiver = RunDirArchiver()
    for index in range(3):
        directory = tmp_path / "local" / f"{index:04d}"
        (directory / "solution").mkdir(parents=True)
        (directory / "solution" / "main.py").write_text(f"print({index})\n")
        archiver.submit(
            directory=directory,
            archive=tmp_path / "run" / "snapshots" / f"{index:04d}.tar.gz",
            remove=index == 0,
        )
    archiver.drain()
    names = sorted(p.name for p in (tmp_path / "run" / "snapshots").iterdir())
    assert names == ["0000.tar.gz", "0001.tar.gz", "0002.tar.gz"]
    assert not (tmp_path / "local" / "0000").exists() and (tmp_path / "local" / "0001").is_dir()
    copy = extract_archive(
        archive=tmp_path / "run" / "snapshots" / "0002.tar.gz", directory=tmp_path / "copy"
    )
    assert (copy / "solution" / "main.py").read_text() == "print(2)\n"
    archiver.close()


def test_a_failed_archive_does_not_stop_the_ones_after_it(tmp_path: Path) -> None:
    archiver = RunDirArchiver()
    archiver.submit(
        directory=tmp_path / "missing", archive=tmp_path / "run" / "missing.tar.gz", remove=False
    )
    (tmp_path / "present").mkdir()
    archiver.submit(
        directory=tmp_path / "present", archive=tmp_path / "run" / "present.tar.gz", remove=False
    )
    archiver.drain()
    assert (tmp_path / "run" / "present.tar.gz").exists()
    archiver.close()


def test_a_saved_git_workspace_restores_with_uncommitted_work_and_working_remotes(
    tmp_path: Path,
) -> None:
    seed = tmp_path / "seed_workspace"
    (seed / "solution").mkdir(parents=True)
    (seed / "solution" / "tool.py").write_text("print(1)\n")
    workspace = GitWorkspace.create(
        seed_workspace=seed, home=tmp_path / "home", seats=["agent_1", "agent_2"]
    )
    (workspace.clones["agent_1"] / "solution" / "draft.py").write_text("unsaved\n")
    archive = workspace.save(archive=tmp_path / "checkpoint" / "team.tar.gz")
    restored = GitWorkspace.restore(
        saved=archive, home=tmp_path / "elsewhere", seats=["agent_1", "agent_2"]
    )
    clone = restored.clones["agent_1"]
    assert (clone / "solution" / "draft.py").read_text() == "unsaved\n"
    url = subprocess.run(
        ["git", "remote", "get-url", "origin"],
        cwd=clone,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert Path(url) == tmp_path / "elsewhere" / "origin.git"
    assert restored.main_head() == workspace.main_head()


def test_an_older_directory_checkpoint_still_restores(tmp_path: Path) -> None:
    seed = tmp_path / "seed_workspace"
    seed.mkdir()
    (seed / "README").write_text("x\n")
    workspace = GitWorkspace.create(seed_workspace=seed, home=tmp_path / "home", seats=["agent_1"])
    restored = GitWorkspace.restore(
        saved=tmp_path / "home", home=tmp_path / "copy", seats=["agent_1"]
    )
    assert restored.main_head() == workspace.main_head()


def _origin_setting(origin: Path, key: str) -> str:
    return subprocess.run(
        ["git", "config", "--get", key], cwd=origin, capture_output=True, text=True, check=True
    ).stdout.strip()


def test_origin_never_runs_automatic_gc_when_created_or_restored(tmp_path: Path) -> None:
    seed = tmp_path / "seed_workspace"
    seed.mkdir()
    (seed / "README").write_text("x\n")
    workspace = GitWorkspace.create(seed_workspace=seed, home=tmp_path / "home", seats=["agent_1"])
    assert _origin_setting(origin=workspace.origin, key="gc.auto") == "0"
    assert _origin_setting(origin=workspace.origin, key="receive.autogc") == "false"
    for key in ("gc.auto", "receive.autogc"):
        subprocess.run(["git", "config", "--unset", key], cwd=workspace.origin, check=True)
    restored = GitWorkspace.restore(
        saved=tmp_path / "home", home=tmp_path / "copy", seats=["agent_1"]
    )
    assert _origin_setting(origin=restored.origin, key="gc.auto") == "0"
    assert _origin_setting(origin=restored.origin, key="receive.autogc") == "false"


def test_an_unreadable_file_is_skipped_instead_of_failing_the_archive(tmp_path: Path) -> None:
    source = tmp_path / "tmp_of_agent"
    (source / "edge").mkdir(parents=True)
    (source / "kept.md").write_text("kept")
    unreadable = source / "edge" / "unreadable.md"
    unreadable.write_text("secret")
    unreadable.chmod(0)
    try:
        archive = write_archive(
            directory=source, archive=tmp_path / "out" / "tmp.tar.gz", exclude=()
        )
    finally:
        unreadable.chmod(0o644)
    restored = extract_archive(archive=archive, directory=tmp_path / "restored")
    assert (restored / "kept.md").read_text() == "kept"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


def test_repacking_origin_packs_its_loose_objects_and_pushes_still_land(tmp_path: Path) -> None:
    seed = tmp_path / "seed_workspace"
    seed.mkdir()
    (seed / "README").write_text("x\n")
    workspace = GitWorkspace.create(seed_workspace=seed, home=tmp_path / "home", seats=["agent_1"])
    clone = workspace.clones["agent_1"]
    for i in range(5):
        (clone / f"f{i}.txt").write_text(f"{i}\n")
        _git(clone, "add", "-A")
        _git(clone, "-c", "user.name=a", "-c", "user.email=a@x", "commit", "-qm", f"c{i}")
        _git(clone, "push", "-q", "origin", "HEAD:main")
    head = workspace.main_head()
    assert "count: 0" not in _git(workspace.origin, "count-objects", "-v")
    packs = workspace.repack()
    assert packs >= 1
    assert "count: 0" in _git(workspace.origin, "count-objects", "-v")
    assert workspace.main_head() == head
    (clone / "after.txt").write_text("y\n")
    _git(clone, "add", "-A")
    _git(clone, "-c", "user.name=a", "-c", "user.email=a@x", "commit", "-qm", "after")
    _git(clone, "push", "-q", "origin", "HEAD:main")
    assert workspace.main_head() != head
