"""Team workspace as git: one bare `origin.git` whose main is the deliverable, one clone per agent.

The bare repository lives in the episode's socket directory, which the sandbox already mounts
at the same path, so `git push origin main` works from inside every agent's sandbox. The server
refuses non-fast-forward pushes and branch deletion. The environment reads main after each
command to announce new commits, snapshot main, and commit oracle notes as author `oracle`.
Notes are per author: knowledge/<seat>.md (verified behaviour) and board/<seat>.md (work state).
"""
import shutil
import subprocess
from pathlib import Path

KNOWLEDGE_HEADER = "# Knowledge of {seat}: FACT / FAIL lines, each with the run that shows it\n\n"
BOARD_HEADER = "# Board of {seat}: CLAIM / DONE / OPEN lines\n\n"
IGNORE = ".probe_socket\n__pycache__/\n*.pyc\n"


def git(*args, cwd=None, check=True, inp=None):
    p = subprocess.run(["git", *args], cwd=cwd, input=inp, capture_output=True, text=True, timeout=120)
    if check and p.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed: {p.stderr.strip()}")
    return p.stdout


def identity(repo, name):
    git("config", "user.name", name, cwd=repo)
    git("config", "user.email", f"{name}@team.local", cwd=repo)
    git("config", "pull.rebase", "true", cwd=repo)


class GitTeam:
    def __init__(self, seed_workspace, home, seats, sock_path, board_lines=()):
        """Create origin.git under `home` from `seed_workspace` and a clone per seat; `board_lines` seed board/oracle.md."""
        self.home = Path(home)
        self.origin = self.home / "origin.git"
        self.seats = list(seats)
        git("init", "--bare", "-b", "main", str(self.origin))
        git("config", "receive.denyNonFastForwards", "true", cwd=self.origin)
        git("config", "receive.denyDeletes", "true", cwd=self.origin)
        seed = self.home / "seed"
        shutil.copytree(seed_workspace, seed, ignore=shutil.ignore_patterns(".probe_socket", "__pycache__"))
        for kind, header in (("knowledge", KNOWLEDGE_HEADER), ("board", BOARD_HEADER)):
            (seed / kind).mkdir()
            for seat in self.seats:
                (seed / kind / f"{seat}.md").write_text(header.format(seat=seat))
        if board_lines:
            (seed / "board" / "oracle.md").write_text(
                BOARD_HEADER.format(seat="oracle") + "".join(line + "\n" for line in board_lines))
        (seed / ".gitignore").write_text(IGNORE)
        # Notes files are append-mostly; if two agents do touch one, git's union driver keeps both sides' lines.
        (seed / ".gitattributes").write_text("knowledge/*.md merge=union\nboard/*.md merge=union\n")
        git("init", "-b", "main", cwd=seed)
        identity(seed, "environment")
        git("add", "-A", cwd=seed)
        git("commit", "-m", "Task start", cwd=seed)
        git("remote", "add", "origin", str(self.origin), cwd=seed)
        git("push", "origin", "main", cwd=seed)
        shutil.rmtree(seed)
        self.clones = {}
        for seat in self.seats + ["oracle"]:
            path = self.home / "clones" / seat
            git("clone", "-q", str(self.origin), str(path))
            identity(path, seat)
            (path / ".probe_socket").write_text(sock_path)
            self.clones[seat] = path
        self.head = self.main_head()
        self.stub_solution = self.solution_tree()

    def unpushed(self, seat):
        """(changed files under solution/ not committed, local commits not on main) in a seat's clone."""
        repo = self.clones[seat]
        dirty = git("status", "--porcelain", "--", "solution/", cwd=repo, check=False).splitlines()
        local = git("rev-parse", "HEAD", cwd=repo, check=False).strip()
        ahead = 0
        if local and local != self.main_head():
            # Commits in the clone that main does not contain (the clone fetches main's objects on pull).
            ahead = len(git("rev-list", local, "--not", "origin/main", cwd=repo, check=False).split())
        return len(dirty), ahead

    def solution_tree(self):
        """Tree id of solution/ on main; equal to stub_solution until someone pushes code."""
        return git("rev-parse", "main:solution", cwd=self.origin, check=False).strip()

    @classmethod
    def restore(cls, saved, home, seats, sock_path):
        """Rebuild a team from `saved` (a copy of an earlier team's home) at `home`, served by `sock_path`."""
        team = cls.__new__(cls)
        team.home = Path(home)
        team.origin = team.home / "origin.git"
        team.seats = list(seats)
        shutil.copytree(saved, team.home, symlinks=True)
        team.clones = {}
        for seat in team.seats + ["oracle"]:
            path = team.home / "clones" / seat
            git("remote", "set-url", "origin", str(team.origin), cwd=path)
            (path / ".probe_socket").write_text(sock_path)
            team.clones[seat] = path
        team.head = team.main_head()
        root = git("rev-list", "--max-parents=0", "main", cwd=team.origin).split()[-1]
        team.stub_solution = git("rev-parse", f"{root}:solution", cwd=team.origin, check=False).strip()
        return team

    def save(self, dest):
        """Copy origin.git and every clone (with uncommitted work) to `dest`, for a later restore."""
        shutil.copytree(self.home, dest, symlinks=True, ignore=shutil.ignore_patterns("seed"))

    def main_head(self):
        return git("rev-parse", "refs/heads/main", cwd=self.origin).strip()

    def new_commits(self):
        """(author, short hash, subject) of commits that reached main since the last call."""
        head = self.main_head()
        if head == self.head:
            return []
        log = git("log", "--format=%an%x09%h%x09%s", f"{self.head}..{head}", cwd=self.origin)
        self.head = head
        return [tuple(line.split("\t", 2)) for line in reversed(log.splitlines()) if line]

    def export(self, dest, ref="main"):
        """Write the tree of `ref` (default: main) into `dest`, which must not exist yet."""
        dest = Path(dest)
        dest.mkdir(parents=True)
        archive = subprocess.run(["git", "archive", ref], cwd=self.origin, capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(dest)], input=archive, check=True)
        return dest

    def oracle_note(self, line, message):
        """Append a line to knowledge/oracle.md on main as author `oracle`; retried if an agent pushed meanwhile."""
        repo = self.clones["oracle"]
        for _ in range(5):
            git("fetch", "-q", "origin", cwd=repo)
            git("reset", "-q", "--hard", "origin/main", cwd=repo)
            path = repo / "knowledge" / "oracle.md"
            if not path.exists():
                path.write_text(KNOWLEDGE_HEADER.format(seat="oracle"))
            with path.open("a") as f:
                f.write(line + "\n")
            git("add", "knowledge/oracle.md", cwd=repo)
            git("commit", "-q", "-m", message, cwd=repo)
            if subprocess.run(["git", "push", "-q", "origin", "main"], cwd=repo, capture_output=True).returncode == 0:
                return True
        return False
