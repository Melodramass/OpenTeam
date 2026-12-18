"""Team git workspace: a bare origin whose main is shared, and one private clone per agent.

The origin refuses non-fast-forward pushes and branch deletion. The scenario reads main after
each command to announce new commits and snapshot the deliverable. Board and knowledge do not
live in the repository; the repository holds the agents' work products only.

With peer status on, the environment also mirrors each clone to origin's wip/<seat> after every
command, uncommitted edits included, so teammates can read unpushed work with plain git (git fetch
origin; git diff --stat origin/main...origin/wip/agent_2). Only main is integrated and graded.
"""

import os
import shutil
import subprocess
from pathlib import Path
from typing import NamedTuple

from glossogen.team_workspace.directory_archive import extract_archive, write_archive

IGNORE_LINES = ".probe_socket\n__pycache__/\n*.pyc\n"


class MainCommit(NamedTuple):
    """A commit that reached main."""

    author: str
    commit: str
    subject: str


class CommitStat(NamedTuple):
    """What one commit on main changed: lines added and deleted, files, and files it rewrote.

    ``rewrites`` lists (path, deleted lines, previous author) for files whose earlier version was
    last changed by someone else and lost at least ``REWRITE_LINES`` lines.
    """

    added: int
    deleted: int
    files: list[str]
    rewrites: list[tuple[str, int, str]]


class WipStatus(NamedTuple):
    """A seat's mirrored clone against main: its commits main lacks, whether it has uncommitted edits, and
    the files both change."""

    ahead: int
    uncommitted: bool
    files: list[str]


REWRITE_LINES = 30
WIP_PREFIX = "refs/heads/wip/"
# A ref in the clone that points at the snapshot of its working tree while origin fetches it.
SNAPSHOT_REF = "refs/peer-status/snapshot"
SNAPSHOT_SUBJECT = "uncommitted changes (mirrored by the environment)"


class KnownWip(NamedTuple):
    """A wip mirror's tip and commit count ahead of main when its status was last computed."""

    tip: str
    ahead: int
    status: WipStatus


class CloneStatus(NamedTuple):
    """Work in one clone that origin/main does not have yet."""

    uncommitted_files: int
    unpushed_commits: int


def run_git(args: list[str], cwd: Path | None, check: bool) -> str:
    process = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=120)
    if check and process.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed: {process.stderr.strip()}")
    return process.stdout


def set_identity(repo: Path, name: str) -> None:
    run_git(args=["config", "user.name", name], cwd=repo, check=True)
    run_git(args=["config", "user.email", f"{name}@team.local"], cwd=repo, check=True)
    run_git(args=["config", "pull.rebase", "true"], cwd=repo, check=True)


def disable_auto_gc(origin: Path) -> None:
    """Turn off origin's automatic gc, including the one a push triggers.

    An automatic `git gc --cruft` running while other seats push can prune objects a push still
    references. In one team run it removed the commit main pointed to, and every later git call
    failed.
    """
    run_git(args=["config", "gc.auto", "0"], cwd=origin, check=True)
    run_git(args=["config", "receive.autogc", "false"], cwd=origin, check=True)


class GitWorkspace:
    """origin.git plus one clone per seat under `home`."""

    def __init__(self, home: Path, seats: list[str], origin: Path, clones: dict[str, Path]) -> None:
        self.home = home
        self.seats = list(seats)
        self.origin = origin
        self.clones = clones
        self.head = self.main_head()
        self.known_wip: dict[str, KnownWip] = {}

    @classmethod
    def create(cls, seed_workspace: Path, home: Path, seats: list[str]) -> "GitWorkspace":
        """Initialize origin from `seed_workspace` and clone it once per seat."""
        origin = home / "origin.git"
        run_git(args=["init", "--bare", "-b", "main", str(origin)], cwd=None, check=True)
        run_git(args=["config", "receive.denyNonFastForwards", "true"], cwd=origin, check=True)
        run_git(args=["config", "receive.denyDeletes", "true"], cwd=origin, check=True)
        disable_auto_gc(origin=origin)
        seed = home / "seed"
        shutil.copytree(
            seed_workspace, seed, ignore=shutil.ignore_patterns(".probe_socket", "__pycache__")
        )
        # The task's own ignore rules (if it ships any) come first.
        own = seed / ".gitignore"
        own.write_text((own.read_text() if own.exists() else "") + IGNORE_LINES)
        run_git(args=["init", "-b", "main"], cwd=seed, check=True)
        set_identity(repo=seed, name="environment")
        run_git(args=["add", "-A"], cwd=seed, check=True)
        run_git(args=["commit", "-m", "Task start", "--allow-empty"], cwd=seed, check=True)
        run_git(args=["remote", "add", "origin", str(origin)], cwd=seed, check=True)
        run_git(args=["push", "origin", "main"], cwd=seed, check=True)
        shutil.rmtree(seed)
        clones = {}
        for seat in seats:
            path = home / "clones" / seat
            run_git(args=["clone", "-q", str(origin), str(path)], cwd=None, check=True)
            set_identity(repo=path, name=seat)
            clones[seat] = path
        return cls(home=home, seats=seats, origin=origin, clones=clones)

    @classmethod
    def restore(cls, saved: Path, home: Path, seats: list[str]) -> "GitWorkspace":
        """Rebuild at `home` from an archive written by save(), or from a directory copy (older checkpoints)."""
        if saved.is_dir():
            shutil.copytree(saved, home, symlinks=True)
        else:
            extract_archive(archive=saved, directory=home)
        origin = home / "origin.git"
        disable_auto_gc(origin=origin)  # checkpoints written before this setting existed lack it
        clones = {}
        for seat in seats:
            path = home / "clones" / seat
            run_git(args=["remote", "set-url", "origin", str(origin)], cwd=path, check=True)
            clones[seat] = path
        return cls(home=home, seats=seats, origin=origin, clones=clones)

    def reclone(self, seat: str, retired: Path) -> None:
        """Move the seat's clone to `retired` (which must not exist) and clone origin anew in its place."""
        path = self.clones[seat]
        retired.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(src=str(path), dst=str(retired))
        run_git(args=["clone", "-q", str(self.origin), str(path)], cwd=None, check=True)
        set_identity(repo=path, name=seat)

    def repack(self) -> int:
        """Merge origin's packs geometrically and pack its loose objects; returns the pack count after.

        Origin runs no automatic gc, so every push and every wip mirror leaves a pack behind, and each
        object lookup checks every pack index (777 packs after a 6 h pandoc t128 run). A geometric repack
        rewrites only the small packs, and it is safe while pushes and fetches run: it removes only the
        packs it rewrote.
        """
        subprocess.run(
            ["git", "-c", "pack.threads=4", "repack", "-d", "-q", "--geometric=2"],
            cwd=self.origin,
            capture_output=True,
            text=True,
            timeout=600,
            check=True,
        )
        return len(list((self.origin / "objects" / "pack").glob("*.pack")))

    def save(self, archive: Path) -> Path:
        """Write origin and every clone, uncommitted work included, to one tar.gz file for restore()."""
        return write_archive(directory=self.home, archive=archive, exclude=("./seed",))

    def main_head(self) -> str:
        return run_git(args=["rev-parse", "refs/heads/main"], cwd=self.origin, check=True).strip()

    def new_commits(self) -> list[MainCommit]:
        """Commits that reached main since the last call, oldest first."""
        head = self.main_head()
        if head == self.head:
            return []
        log = run_git(
            args=["log", "--format=%an%x09%h%x09%s", f"{self.head}..{head}"],
            cwd=self.origin,
            check=True,
        )
        self.head = head
        commits = []
        for line in reversed(log.splitlines()):
            if line:
                author, commit, subject = line.split("\t", 2)
                commits.append(MainCommit(author=author, commit=commit, subject=subject))
        return commits

    def clone_status(self, seat: str, path_filter: str | None) -> CloneStatus:
        """Uncommitted files (under `path_filter` when given) and commits main does not contain."""
        repo = self.clones[seat]
        status_args = ["status", "--porcelain"]
        if path_filter is not None:
            status_args += ["--", path_filter]
        dirty = run_git(args=status_args, cwd=repo, check=False).splitlines()
        return CloneStatus(
            uncommitted_files=len(dirty), unpushed_commits=len(self.unlanded(seat=seat))
        )

    def unlanded(self, seat: str) -> list[str]:
        """Subjects of the clone's commits that origin's main does not contain, newest first.

        Compared with origin's actual main, not the clone's possibly stale origin/main. Origin's
        objects are lent to this one git process, so nothing in the clone changes.
        """
        repo = self.clones[seat]
        main = self.main_head()
        env = dict(os.environ, GIT_ALTERNATE_OBJECT_DIRECTORIES=str(self.origin / "objects"))
        process = subprocess.run(
            ["git", "log", "--format=%s", "HEAD", "--not", main],
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if process.returncode:
            return []
        return [line for line in process.stdout.splitlines() if line.strip()]

    def mirror_wip(self, seat: str) -> bool:
        """Point origin's wip/<seat> at the clone's working tree; True when it moved.

        A clean tree mirrors HEAD itself. Otherwise the working tree (untracked files too, .gitignore
        respected) becomes one snapshot commit on top of HEAD, built with a separate index file, so the
        agent's index, branch and files are untouched. Origin fetches from the clone, so its no-force-push
        rule (which guards pushes) does not apply.
        """
        repo = self.clones[seat]
        head = run_git(args=["rev-parse", "-q", "--verify", "HEAD"], cwd=repo, check=False).strip()
        if not head:
            return False
        ref = WIP_PREFIX + seat
        current = run_git(
            args=["rev-parse", "-q", "--verify", ref], cwd=self.origin, check=False
        ).strip()
        tip = self._working_tree_commit(repo=repo, head=head, seat=seat, current=current)
        if current == tip:
            return False
        if tip == head:
            run_git(
                args=["fetch", "-q", "--no-tags", str(repo), f"+{head}:{ref}"],
                cwd=self.origin,
                check=False,
            )
            return True
        run_git(args=["update-ref", SNAPSHOT_REF, tip], cwd=repo, check=False)
        run_git(
            args=["fetch", "-q", "--no-tags", str(repo), f"+{SNAPSHOT_REF}:{ref}"],
            cwd=self.origin,
            check=False,
        )
        run_git(args=["update-ref", "-d", SNAPSHOT_REF], cwd=repo, check=False)
        return True

    def _working_tree_commit(self, repo: Path, head: str, seat: str, current: str) -> str:
        """HEAD when the working tree matches it; `current` (the seat's wip tip in origin) when that
        already snapshots this tree on top of HEAD; else a new commit of the working tree whose
        parent is HEAD.

        The separate index starts as a copy of the clone's own, so `git add -A` re-reads only files
        whose stat data changed rather than every file."""
        index = self.home / f"peer-status-index-{seat}"
        env = dict(
            os.environ,
            GIT_INDEX_FILE=str(index),
            GIT_AUTHOR_NAME=seat,
            GIT_COMMITTER_NAME=seat,
            GIT_AUTHOR_EMAIL=f"{seat}@team.local",
            GIT_COMMITTER_EMAIL=f"{seat}@team.local",
        )
        own_index = repo / ".git" / "index"
        steps: tuple[list[str], ...] = (["read-tree", head], ["add", "-A"], ["write-tree"])
        if own_index.is_file():
            shutil.copyfile(src=own_index, dst=index)
            steps = (["add", "-A"], ["write-tree"])
        output = ""
        for step in steps:
            process = subprocess.run(
                ["git", *step], cwd=repo, env=env, capture_output=True, text=True, timeout=120
            )
            if process.returncode:
                return head
            output = process.stdout
        tree = output.strip()
        if tree == run_git(args=["rev-parse", f"{head}^{{tree}}"], cwd=repo, check=False).strip():
            return head
        if current:
            # commit-tree stamps the time, so an unchanged dirty tree would otherwise make a new
            # commit, move the mirror and refresh every seat's wip status on each command.
            same = run_git(
                args=["rev-parse", f"{current}^{{tree}}", f"{current}^"],
                cwd=self.origin,
                check=False,
            ).split()
            if same == [tree, head]:
                return current
        process = subprocess.run(
            ["git", "commit-tree", tree, "-p", head, "-m", SNAPSHOT_SUBJECT],
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        if process.returncode:
            return head
        return process.stdout.strip()

    def wip_statuses(self) -> dict[str, WipStatus]:
        """Each mirrored seat's commits main lacks, uncommitted edits and files changed since main.

        One `for-each-ref` reads each wip ref's tip, its distance from main and its subject. The
        changed files are diffed again only for a mirror whose tip or distance from main moved since
        the last call: with both unchanged, the commits main lacks and so their files are the same.
        """
        listing = run_git(
            args=[
                "for-each-ref",
                "--format=%(refname:lstrip=3)%09%(objectname)%09%(ahead-behind:main)%09%(subject)",
                WIP_PREFIX.rstrip("/"),
            ],
            cwd=self.origin,
            check=False,
        )
        known: dict[str, KnownWip] = {}
        for line in listing.splitlines():
            fields = line.split("\t", 3)
            if len(fields) < 4:
                continue
            seat, tip, distance, subject = fields
            ahead = int(distance.split()[0])
            previous = self.known_wip.get(seat)
            if previous is not None and previous.tip == tip and previous.ahead == ahead:
                known[seat] = previous
                continue
            uncommitted = subject == SNAPSHOT_SUBJECT
            commits = ahead
            if uncommitted:
                commits -= 1  # the snapshot is not one of the agent's commits
            files: list[str] = []
            if ahead > 0:
                files = run_git(
                    args=["diff", "--name-only", f"main...{tip}"], cwd=self.origin, check=False
                ).split()
            status = WipStatus(ahead=max(commits, 0), uncommitted=uncommitted, files=files)
            known[seat] = KnownWip(tip=tip, ahead=ahead, status=status)
        self.known_wip = known
        return {seat: entry.status for seat, entry in known.items()}

    def commit_stat(self, commit: str, author: str) -> CommitStat:
        """Lines and files one commit changed, and the files it rewrote that someone else wrote last."""
        numstat = run_git(
            args=["show", "--numstat", "--format=", commit], cwd=self.origin, check=False
        )
        added = deleted = 0
        files: list[str] = []
        rewrites: list[tuple[str, int, str]] = []
        for line in numstat.splitlines():
            parts = line.split("\t", 2)
            if len(parts) != 3:
                continue
            plus, minus, path = parts
            files.append(path)
            if not (plus.isdigit() and minus.isdigit()):
                continue  # binary
            added += int(plus)
            deleted += int(minus)
            if int(minus) < REWRITE_LINES:
                continue
            previous = run_git(
                args=["log", "-1", "--format=%an", f"{commit}^", "--", path],
                cwd=self.origin,
                check=False,
            ).strip()
            if previous and previous != author:
                rewrites.append((path, int(minus), previous))
        return CommitStat(added=added, deleted=deleted, files=files, rewrites=rewrites)

    def export(self, dest: Path, ref: str) -> Path:
        """Write the tree of `ref` into `dest`, which must not exist yet."""
        dest.mkdir(parents=True)
        archive = subprocess.run(
            ["git", "archive", ref], cwd=self.origin, capture_output=True, check=True
        ).stdout
        subprocess.run(["tar", "-x", "-C", str(dest)], input=archive, check=True)
        return dest
