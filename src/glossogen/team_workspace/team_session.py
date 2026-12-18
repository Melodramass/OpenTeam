"""One episode's team harness for scenarios whose own actions are tools: clones, team log and shell.

A scenario creates a TeamSession when a round starts, runs agents' bash commands through it,
appends `digest_text` to their tool results, and closes it when the round ends.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from .git_workspace import GitWorkspace
from .sandbox_command import SandboxMounts, run_argv, sandbox_argv
from .team_log import RULE_FACT_USAGE, PushMode, TeamLog
from .team_socket_server import SANDBOX_SOCKET, TeamSocketServer


class TeamSession:
    """Private git clones of a seeded origin, the team log behind board / know, and their sandbox."""

    def __init__(
        self,
        root: Path,
        seed_files: dict[str, str],
        seats: list[str],
        channels: frozenset[str],
        clock: Callable[[], float],
        push_mode: PushMode,
        digest_chars: int,
    ) -> None:
        self.root = root
        seed = root / "seed"
        seed.mkdir(parents=True)
        for name, text in seed_files.items():
            (seed / name).write_text(text)
        self.git = GitWorkspace.create(seed_workspace=seed, home=root / "git", seats=seats)
        view_dir = None
        if channels & {"board", "knowledge"}:
            view_dir = root / "view"
        self.log = TeamLog(
            private=False,
            seats=seats,
            channels=channels,
            clock=clock,
            push_mode=push_mode,
            queue=False,
            digest_chars=digest_chars,
            view_dir=view_dir,
            fact_usage=RULE_FACT_USAGE,
        )
        self.server = TeamSocketServer(team_log=self.log)
        self.commands = dict.fromkeys(seats, 0)

    def run_bash(self, agent: str, command: str, timeout: int, output_limit: int) -> dict[str, Any]:
        """One sandboxed command in the agent's clone; commits that reached main become team records."""
        self.commands[agent] += 1
        mounts = SandboxMounts(
            clone=self.git.clones[agent],
            origin=self.git.origin,
            team_view=self.log.view_dir,
            team_socket=self.server.sockets[agent],
            team_bin=self.server.bin_dir,
            tmp=self.root / "tmp" / agent,
            env_sockets={},
            reference=None,
            data_room=None,
            image=None,
            overlay=None,
            read_only={},
            path_dirs=(),
            devices=(),
            read_write={},
        )
        argv = sandbox_argv(
            command=command,
            mounts=mounts,
            env={"TEAM_SOCK": SANDBOX_SOCKET, "GIT_EDITOR": "true", "PYTHONDONTWRITEBYTECODE": "1"},
        )
        result = run_argv(
            argv=argv, cwd=self.git.clones[agent], env={}, timeout=timeout, limit=output_limit
        )
        for commit in self.git.new_commits():
            stat = self.git.commit_stat(commit=commit.commit, author=commit.author)
            self.log.git_push(
                author=commit.author, commit=commit.commit, subject=commit.subject, files=stat.files
            )
        return result

    def digest_text(self, agent: str) -> str:
        """Teammates' unseen records as a block for a text tool result; empty when there are none."""
        digest = self.log.digest(agent=agent)
        if digest is None:
            return ""
        lines = ["TEAM UPDATES:", *digest.lines]
        if digest.more:
            lines.append(f"{digest.more} more: run `team inbox`")
        return "\n".join(lines)

    def summary(self) -> dict[str, Any]:
        return dict(
            records=self.log.summary(), bash_commands=self.commands, main=self.git.main_head()
        )

    def close(self, export_path: Path) -> None:
        self.log.export(export_path)
        self.server.close()
