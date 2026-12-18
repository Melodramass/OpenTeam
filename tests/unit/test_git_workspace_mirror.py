"""GitWorkspace.mirror_wip: when a clone's working tree moves origin's wip/<seat> ref."""

import subprocess
from pathlib import Path

from glossogen.team_workspace.git_workspace import WIP_PREFIX, GitWorkspace


def git(args: list[str], cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def make_workspace(tmp_path: Path) -> GitWorkspace:
    seed = tmp_path / "seed"
    seed.mkdir()
    (seed / "README.md").write_text("seed\n")
    return GitWorkspace.create(seed_workspace=seed, home=tmp_path / "team", seats=["agent_1"])


def wip_tip(ws: GitWorkspace) -> str:
    return git(args=["rev-parse", WIP_PREFIX + "agent_1"], cwd=ws.origin)


def test_an_unchanged_dirty_tree_does_not_move_the_mirror(tmp_path: Path, monkeypatch) -> None:
    ws = make_workspace(tmp_path=tmp_path)
    clone = ws.clones["agent_1"]
    (clone / "notes.md").write_text("draft\n")
    assert ws.mirror_wip(seat="agent_1")
    first = wip_tip(ws=ws)
    # commit-tree stamps the time; at a later time the same tree must not make a new commit.
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2030-01-01T00:00:00")
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2030-01-01T00:00:00")
    assert not ws.mirror_wip(seat="agent_1")
    assert wip_tip(ws=ws) == first
    (clone / "notes.md").write_text("draft 2\n")
    assert ws.mirror_wip(seat="agent_1")
    assert wip_tip(ws=ws) != first
    tree = git(args=["rev-parse", f"{wip_tip(ws=ws)}^{{tree}}"], cwd=ws.origin)
    assert git(args=["cat-file", "-p", f"{tree}:notes.md"], cwd=ws.origin) == "draft 2"


def test_the_snapshot_leaves_the_agents_index_alone_and_a_clean_tree_mirrors_head(
    tmp_path: Path,
) -> None:
    ws = make_workspace(tmp_path=tmp_path)
    clone = ws.clones["agent_1"]
    (clone / "staged.md").write_text("staged\n")
    git(args=["add", "staged.md"], cwd=clone)
    (clone / "untracked.md").write_text("untracked\n")
    assert ws.mirror_wip(seat="agent_1")
    tree = git(args=["rev-parse", f"{wip_tip(ws=ws)}^{{tree}}"], cwd=ws.origin)
    names = set(git(args=["ls-tree", "--name-only", tree], cwd=ws.origin).split())
    assert {"README.md", "staged.md", "untracked.md"} <= names
    assert git(args=["diff", "--cached", "--name-only"], cwd=clone) == "staged.md"
    git(args=["add", "-A"], cwd=clone)
    git(args=["-c", "user.name=a", "-c", "user.email=a@x", "commit", "-qm", "work"], cwd=clone)
    assert ws.mirror_wip(seat="agent_1")
    assert wip_tip(ws=ws) == git(args=["rev-parse", "HEAD"], cwd=clone)
