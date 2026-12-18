"""The team log: one append-only record list behind the board and knowledge channels.

Every write names its author (filled in by the server from the requesting agent, never by the
agent), a virtual timestamp, a kind and a key. The board is the latest state per key; knowledge
is the list of FACT and FAIL records, where a later record may supersede an earlier one. Each
agent has two cursors: one for the digest appended to its tool results, one for `team inbox`.
"""

import json
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, NamedTuple

from pydantic import BaseModel, Field

BOARD_KINDS = ("add", "claim", "done", "release")
KNOWLEDGE_KINDS = ("fact", "fail")
RecordKind = Literal["add", "claim", "done", "release", "fact", "fail", "git_push"]
# Which teammates' records the digest shows (TeamLog._relevant).
PushMode = Literal["all", "relevant", "files"]
TEXT_LIMIT = 400
RELATED_LIMIT = 3
STOP_WORDS = frozenset(
    """the and for are but not with that this from into when then than only also each every
none have has was were will would should could their there these those what which while about after before
line lines value values field fields output input command commands""".split()
)
EVIDENCE_LIMIT = 800
# One `team inbox` page, well under the bash output limit so the middle is never cut out.
INBOX_CHARS = 6000
LINE_LIMIT = 300
# Where sandboxes mount an agent's clone: /workspace/repo, or /workspace in task images.
CLONE_MOUNTS = ("/workspace/repo/", "/workspace/")
# The options each command takes; parse_args refuses any other name.
COMMAND_OPTIONS = {
    ("board", "claim"): ("files",),
    ("board", "list"): ("all",),
    ("know", "fact"): ("evidence", "supersedes"),
    ("know", "fail"): ("evidence", "supersedes"),
    ("know", "list"): ("agent", "key"),
}
OPTION_NAMES = frozenset(name for names in COMMAND_OPTIONS.values() for name in names)
FLAG_OPTIONS = ("all",)
KEY_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_.:/-]{0,59}$")
ORACLE = "oracle"

READ_BEFORE_WRITE_USAGE = "Writing to a KEY a teammate already used shows their records first: supersede or pick another KEY."
COMMAND_USAGE = {
    "board": """board claim KEY "PLAN" [--files A,B]  claim one piece of work (refused if a teammate holds KEY);
                              --files names the files you will change for it
board done KEY ["NOTE"]       close your claim
board release KEY             give your claim up
board list [--all]            open keys (--all: closed ones too)""",
    "know": """{fact_usage} [--supersedes ID]
know fail KEY "WHAT IS RULED OUT" [--evidence "..."] [--supersedes ID]
know grep PATTERN             search knowledge (case-insensitive regular expression)
know list [--agent A] [--key K]
know show ID
"""
    + READ_BEFORE_WRITE_USAGE,
    "team": "team inbox                    teammates' records since your last team inbox, oldest first, a page at a time",
}
QUEUE_USAGE = """board add KEY "WHAT"          add a piece of work for anyone to claim (it stays open)
One unfinished claim each: finish (board done) or give up (board release) before claiming another."""
RULE_FACT_USAGE = 'know fact KEY "RULE" --evidence "COMMAND -> OUTPUT"'
"""The `know fact` line for environments whose evidence is a run and its output."""
DOCUMENT_FACT_USAGE = 'know fact KEY "FACT" --evidence "[DOCID] SUPPORTING WORDS"'
"""The `know fact` line for environments whose evidence is a retrieved document."""
FILE_FACT_USAGE = 'know fact KEY "FACT" --evidence "[FILE] SUPPORTING WORDS"'
"""The `know fact` line for environments whose evidence is a file of a mounted document set."""
KEY_USAGE = (
    "KEY: lowercase letters, digits and _ . : / - (for example sort, sort:ties, parse/header)."
)


class TeamRecord(BaseModel):
    """One write to the team log. ``files`` lists the paths a git_push commit changed; it is empty
    for other kinds and in records from logs written before it was recorded."""

    record_id: int
    vt: float
    author: str
    kind: RecordKind
    key: str
    text: str
    evidence: str
    supersedes: int | None
    holder: str
    files: list[str] = Field(default_factory=list)


class BoardKey(NamedTuple):
    """Latest board state of one key."""

    status: str
    holder: str
    text: str
    record_id: int
    vt: float
    files: list[str]


class CommandResult(NamedTuple):
    """Exit code and output of one board / know / team command."""

    returncode: int
    output: str


class TeamDigest(NamedTuple):
    """Lines shown to one agent after its tool call, and how many more `team inbox` holds."""

    lines: list[str]
    more: int


class ParsedArgs(NamedTuple):
    """Positional words and --option values of one command."""

    words: list[str]
    options: dict[str, str]


def parse_args(argv: list[str]) -> ParsedArgs:
    """Split argv into words and ``--name value`` (or ``--name=value``) options. An argument with
    whitespace is a word even when it starts with ``--``; an unknown option name is an error."""
    words: list[str] = []
    options: dict[str, str] = {}
    index = 0
    while index < len(argv):
        item = argv[index]
        if item.startswith("--") and not any(c.isspace() for c in item):
            name, _, value = item[2:].partition("=")
            if name not in OPTION_NAMES:
                raise ValueError(f"unknown option --{name}")
            if name in FLAG_OPTIONS:
                options[name] = "1"
                index += 1
                continue
            if value:
                options[name] = value
                index += 1
                continue
            if index + 1 >= len(argv):
                raise ValueError(f"--{name} needs a value")
            options[name] = argv[index + 1]
            index += 2
            continue
        words.append(item)
        index += 1
    return ParsedArgs(words=words, options=options)


class TeamLog:
    """Board and knowledge records of one team, safe to call from the socket server's threads."""

    def __init__(
        self,
        seats: list[str],
        channels: frozenset[str],
        clock: Callable[[], float],
        push_mode: PushMode,
        digest_chars: int,
        view_dir: Path | None,
        fact_usage: str,
        queue: bool,
        private: bool,
    ) -> None:
        self.seats = list(seats)
        self.channels = channels
        self.clock = clock
        self.push_mode = push_mode
        self.digest_chars = digest_chars
        self.view_dir = view_dir
        self.fact_usage = fact_usage
        # DeLM-style task queue: open items anyone can claim (`board add`), and one unfinished claim per agent.
        self.queue = queue
        # Private: each agent sees only the records it wrote (an ablation without team coordination: knowledge
        # stays as the agent's own notes, and no teammate record or push reaches it).
        self.private = private
        # Claim records whose holder was already told, after a push, to close them.
        self.push_noted: set[int] = set()
        # The scenario's deliverable directory (with a trailing slash), set by the scenario: claimed file
        # paths are stored under it, as its diffs name them.
        self.deliverable = ""
        self.records: list[TeamRecord] = []
        self.board: dict[str, BoardKey] = {}
        self.superseded_by: dict[int, int] = {}
        self.digest_cursor = dict.fromkeys(self.seats, 0)
        self.inbox_cursor = dict.fromkeys(self.seats, 0)
        self.refusals = 0
        self.notices: dict[str, list[str]] = {seat: [] for seat in self.seats}
        # Push mode `files`: the files an agent changes and has not pushed, when the scenario
        # mirrors them.
        self.wip_files: Callable[[str], list[str]] | None = None
        # Reentrant: the scenario reads the board under it while the team log holds it.
        self.lock = threading.RLock()
        if self.view_dir is not None:
            self.render_views()

    @property
    def version(self) -> int:
        return len(self.records)

    # ------------------------------------------------------------------ writes
    def _append(
        self,
        author: str,
        kind: RecordKind,
        key: str,
        text: str,
        evidence: str,
        supersedes: int | None,
        holder: str,
        files: list[str],
    ) -> TeamRecord:
        record = TeamRecord(
            record_id=len(self.records) + 1,
            vt=round(self.clock(), 1),
            author=author,
            kind=kind,
            key=key,
            text=text,
            evidence=evidence,
            supersedes=supersedes,
            holder=holder,
            files=files,
        )
        self.records.append(record)
        self._index(record=record)
        return record

    def _index(self, record: TeamRecord) -> None:
        """Update the board and the supersede map for a record just added to ``records``."""
        if record.kind in BOARD_KINDS:
            status = {"add": "OPEN", "claim": "CLAIMED", "done": "DONE", "release": "RELEASED"}[
                record.kind
            ]
            previous = self.board.get(record.key)
            note = record.text
            if not note and previous is not None:
                note = previous.text
            self.board[record.key] = BoardKey(
                status=status,
                holder=record.holder,
                text=note,
                record_id=record.record_id,
                vt=record.vt,
                files=record.files,
            )
        if record.supersedes is not None:
            self.superseded_by[record.supersedes] = record.record_id

    def claimed_files(self, path: str) -> list[tuple[str, str]]:
        """(holder, key) of every open claim that names ``path`` among its files."""
        return [
            (state.holder, key)
            for key, state in sorted(self.board.items())
            if state.status == "CLAIMED" and path in state.files
        ]

    def file_path(self, path: str) -> str:
        """``path`` as the scenario's diffs name it: relative to the clone (an absolute path under
        the sandbox's clone mount loses that prefix) and, when the deliverable is a directory,
        under it."""
        path = path.strip()
        for mount in CLONE_MOUNTS:
            if path.startswith(mount):
                path = path[len(mount) :]
                break
        path = path.removeprefix("./")
        if self.deliverable.endswith("/") and not path.startswith(self.deliverable):
            path = self.deliverable + path
        return path

    def _board_write(
        self, author: str, kind: str, key: str, text: str, files: list[str]
    ) -> CommandResult:
        current = self.board.get(key)
        held_by_other = (
            current is not None and current.status == "CLAIMED" and current.holder != author
        )
        if kind == "add":
            if current is not None and current.status != "RELEASED":
                return CommandResult(
                    returncode=1,
                    output=(
                        f"{key} already exists: {current.status} by {current.holder} ({current.text}). "
                        "Add a different piece, or claim this one if it is open."
                    ),
                )
            if not text:
                return CommandResult(
                    returncode=2, output='board add KEY "WHAT": say what the piece of work is'
                )
            record = self._append(
                author=author,
                kind="add",
                key=key,
                text=text,
                evidence="",
                supersedes=None,
                holder=author,
                files=[],
            )
            return CommandResult(
                returncode=0,
                output=f"added {key} (#{record.record_id}); it is open for anyone to claim",
            )
        if kind == "claim":
            if self.queue:
                held = [
                    k
                    for k, state in sorted(self.board.items())
                    if k != key and state.holder == author and state.status == "CLAIMED"
                ]
                if held:
                    self.refusals += 1
                    return CommandResult(
                        returncode=1,
                        output=(
                            f"refused: you already hold {held[0]} ({self.board[held[0]].text}). One unfinished claim each: "
                            f"board done {held[0]} when it is on main, or board release {held[0]}, then claim the next."
                        ),
                    )
            if held_by_other:
                self.refusals += 1
                return CommandResult(
                    returncode=1,
                    output=(
                        f"refused: {key} is held by {current.holder} since t={current.vt:g} ({current.text}). "
                        "Pick unclaimed work."
                    ),
                )
            if current is not None and current.status == "DONE":
                self.refusals += 1
                return CommandResult(
                    returncode=1,
                    output=(
                        f"refused: {key} was closed as DONE by {current.holder} (#{current.record_id}). "
                        "Claim a new, more specific key for follow-up work."
                    ),
                )
            if not text:
                return CommandResult(
                    returncode=2, output='board claim KEY "PLAN": say what you will do'
                )
            # Files are declared, not locked: a teammate's open claim naming the same file is shown.
            shared = [
                (path, holder, other)
                for path in files
                for holder, other in self.claimed_files(path=path)
                if holder != author
            ]
            if (
                current is not None
                and current.holder == author
                and current.status == "CLAIMED"
                and current.text == text
                and current.files == files
            ):
                return CommandResult(
                    returncode=0, output=f"you already hold {key} (#{current.record_id})"
                )
            record = self._append(
                author=author,
                kind="claim",
                key=key,
                text=text,
                evidence="",
                supersedes=None,
                holder=author,
                files=files,
            )
            output = f"claimed {key} (#{record.record_id})"
            if shared:
                lines = [
                    f"  {path.removeprefix(self.deliverable)}: {holder} holds it in {other}"
                    for path, holder, other in shared
                ]
                output += "\nfiles also named in teammates' open claims:\n" + "\n".join(lines)
                if "message" in self.channels:
                    shown = shared[0][0].removeprefix(self.deliverable)
                    output += f'\nAgree who writes what: send(text, to=["@{shown}"]).'
            return CommandResult(returncode=0, output=output)
        if current is None or current.holder != author or current.status != "CLAIMED":
            self.refusals += 1
            owner = "nobody"
            if current is not None:
                owner = f"{current.holder} ({current.status})"
            return CommandResult(
                returncode=1, output=f"refused: you do not hold {key}; it is held by {owner}"
            )
        record = self._append(
            author=author,
            kind=kind,
            key=key,
            text=text,
            evidence="",
            supersedes=None,
            holder=author,
            files=[],
        )
        return CommandResult(returncode=0, output=f"{kind} {key} (#{record.record_id})")

    def _knowledge_write(
        self, author: str, kind: str, key: str, text: str, evidence: str, supersedes: int | None
    ) -> CommandResult:
        if not text:
            return CommandResult(returncode=2, output=f'know {kind} KEY "TEXT": the text is empty')
        if kind == "fact" and not evidence:
            return CommandResult(
                returncode=2,
                output=(
                    f"know fact needs --evidence: {self.fact_usage}. Without evidence it is not "
                    "a fact yet: check it first."
                ),
            )
        if len(text) > TEXT_LIMIT or len(evidence) > EVIDENCE_LIMIT:
            return CommandResult(
                returncode=2,
                output=(
                    f"too long: text <= {TEXT_LIMIT} and evidence <= {EVIDENCE_LIMIT} characters"
                ),
            )
        notes = []
        target = None
        if supersedes is not None:
            target = next((r for r in self.records if r.record_id == supersedes), None)
            if (
                target is None
                or target.kind not in KNOWLEDGE_KINDS
                or not self._visible(agent=author, record=target)
            ):
                return CommandResult(
                    returncode=2, output=f"--supersedes {supersedes}: no FACT or FAIL with that ID"
                )
            if supersedes in self.superseded_by:
                notes.append(
                    f"#{supersedes} was already superseded by #{self.superseded_by[supersedes]}"
                )
        if not self.private and (target is None or target.key != key):
            theirs = [
                r
                for r in self.records
                if r.kind in KNOWLEDGE_KINDS
                and r.key == key
                and r.author != author
                and r.record_id not in self.superseded_by
            ]
            if theirs:
                # Read before write: the agent sees what teammates recorded under this key before adding to it.
                self.refusals += 1
                shown = "\n".join("  " + self._line(r) for r in theirs[-RELATED_LIMIT:])
                return CommandResult(
                    returncode=1,
                    output=(
                        f"not recorded: teammates already recorded {key}:\n{shown}\n"
                        "If one already says what you found, it is recorded. Otherwise choose one:\n"
                        f'  know {kind} {key} "..." --supersedes ID   it is wrong and yours replaces it\n'
                        f'  know {kind} <another key> "..."         it is a different fact'
                    ),
                )
        related = self._related(agent=author, key=key, text=text, exclude=supersedes)
        record = self._append(
            author=author,
            kind=kind,
            key=key,
            text=text,
            evidence=evidence,
            supersedes=supersedes,
            holder=author,
            files=[],
        )
        lines = [" ".join([f"recorded {kind.upper()} #{record.record_id}", *notes])]
        if related:
            lines.append("related records (check they agree):")
            lines.extend("  " + self._line(r) for r in related)
        return CommandResult(returncode=0, output="\n".join(lines))

    @staticmethod
    def _words(text: str) -> set[str]:
        return {w for w in re.findall(r"[a-z][a-z0-9]{3,}", text.lower()) if w not in STOP_WORDS}

    def _visible(self, agent: str, record: TeamRecord) -> bool:
        """Whether `agent` may see `record`: every record, or in private mode its own and the
        oracle's."""
        return not self.private or record.author in (agent, ORACLE)

    def _related(self, agent: str, key: str, text: str, exclude: int | None) -> list[TeamRecord]:
        """Live FACT/FAIL records the agent may see whose key shares a part with `key` or whose text shares
        several words."""
        parts = {p for p in re.split(r"[:._/-]+", key) if len(p) >= 3}
        words = self._words(text)
        scored = []
        for r in self.records:
            if (
                r.kind not in KNOWLEDGE_KINDS
                or r.record_id in self.superseded_by
                or r.record_id == exclude
            ):
                continue
            if not self._visible(agent=agent, record=r):
                continue
            shared_parts = parts & {p for p in re.split(r"[:._/-]+", r.key) if len(p) >= 3}
            shared_words = words & self._words(f"{r.key} {r.text}")
            score = 3 * len(shared_parts) + len(shared_words)
            if shared_parts or len(shared_words) >= 3:
                scored.append((score, r.record_id, r))
        scored.sort(key=lambda item: (-item[0], -item[1]))
        return [r for _, _, r in scored[:RELATED_LIMIT]]

    def oracle_fact(self, key: str, text: str, evidence: str) -> None:
        """Record a FACT authored by the environment's oracle."""
        with self.lock:
            self._append(
                author=ORACLE,
                kind="fact",
                key=key,
                text=text,
                evidence=evidence,
                supersedes=None,
                holder=ORACLE,
                files=[],
            )
            self._refresh()

    def oracle_claim(self, key: str, holder: str, text: str) -> None:
        """Assign `key` to `holder` as an oracle-authored claim."""
        with self.lock:
            self._append(
                author=ORACLE,
                kind="claim",
                key=key,
                text=text,
                evidence="",
                supersedes=None,
                holder=holder,
                files=[],
            )
            self._refresh()

    def git_push(self, author: str, commit: str, subject: str, files: list[str]) -> None:
        """Record a commit that reached origin/main and the files it changed."""
        with self.lock:
            self._append(
                author=author,
                kind="git_push",
                key="main",
                text=f"{commit} {subject}",
                evidence="",
                supersedes=None,
                holder=author,
                files=files,
            )
            # Once per claim: the first push to main while holding it.
            held = sorted(
                k
                for k, state in self.board.items()
                if state.holder == author
                and state.status == "CLAIMED"
                and state.record_id not in self.push_noted
            )
            self.push_noted.update(self.board[k].record_id for k in held)
            if held:
                self.notices[author].append(
                    f"You pushed to main and still hold {', '.join(held)}: `board done KEY \"NOTE\"` for what this "
                    "push finished, so teammates see it."
                )

    # ------------------------------------------------------------------ commands
    def commands(self) -> tuple[str, ...]:
        """The team commands this condition offers: board, know, and team for a team with either."""
        offered = []
        if "board" in self.channels:
            offered.append("board")
        if "knowledge" in self.channels:
            offered.append("know")
        if offered and len(self.seats) > 1 and not self.private:
            offered.append("team")
        return tuple(offered)

    def usage(self) -> str:
        """Usage of the commands this condition offers."""
        lines = [
            COMMAND_USAGE[name].replace("{fact_usage}", self.fact_usage) for name in self.commands()
        ]
        if self.private:
            lines = [line.replace(f"\n{READ_BEFORE_WRITE_USAGE}", "") for line in lines]
        if "board" in self.commands() and self.queue:
            lines.append(QUEUE_USAGE)
        return "\n".join([*lines, KEY_USAGE])

    def handle(self, agent: str, tool: str, argv: list[str]) -> CommandResult:
        """Run one `board`, `know` or `team` command for `agent`."""
        if agent not in self.seats:
            return CommandResult(returncode=2, output=f"unknown agent {agent}")
        if tool not in self.commands():
            return CommandResult(returncode=127, output=f"{tool}: command not found")
        try:
            parsed = parse_args(argv=argv)
        except ValueError as exc:
            return CommandResult(returncode=2, output=f"{exc}\n{self.usage()}")
        with self.lock:
            before = len(self.records)
            result = self._dispatch(agent=agent, tool=tool, parsed=parsed)
            if len(self.records) != before:
                self._refresh()
            return result

    def _dispatch(self, agent: str, tool: str, parsed: ParsedArgs) -> CommandResult:
        words, options = parsed.words, parsed.options
        if not words or words[0] in ("help", "-h"):
            return CommandResult(returncode=0, output=self.usage())
        op = words[0]
        extra = sorted(set(options) - set(COMMAND_OPTIONS.get((tool, op), ())))
        if extra:
            return CommandResult(
                returncode=2,
                output=f"{tool} {op} takes no --{extra[0]}\n{self.usage()}",
            )
        if tool == "team":
            if op == "inbox":
                return CommandResult(returncode=0, output=self._inbox(agent=agent))
            return CommandResult(returncode=2, output=self.usage())
        if tool == "board" and op == "list":
            return CommandResult(
                returncode=0,
                output=self._board_table(include_closed="all" in options, show_age=True),
            )
        if tool == "know" and op in ("grep", "list", "show"):
            return self._knowledge_read(agent=agent, op=op, words=words[1:], options=options)
        if len(words) < 2:
            return CommandResult(returncode=2, output=f"{tool} {op} needs a KEY\n{self.usage()}")
        key = words[1].strip().lower()
        if not KEY_PATTERN.match(key):
            return CommandResult(returncode=2, output=f"bad KEY {words[1]!r}\n{self.usage()}")
        text = " ".join(words[2:]).strip()
        if len(text) > TEXT_LIMIT:
            return CommandResult(returncode=2, output=f"text longer than {TEXT_LIMIT} characters")
        if tool == "board" and op == "add" and not self.queue:
            return CommandResult(returncode=2, output=f"unknown command: board add\n{self.usage()}")
        if tool == "board" and op in BOARD_KINDS:
            files: list[str] = []
            if "files" in options:
                files = list(
                    dict.fromkeys(
                        self.file_path(path=part)
                        for part in options["files"].split(",")
                        if part.strip()
                    )
                )
            return self._board_write(author=agent, kind=op, key=key, text=text, files=files)
        if tool == "know" and op in KNOWLEDGE_KINDS:
            supersedes = None
            if "supersedes" in options:
                raw = options["supersedes"].lstrip("#")
                if not raw.isdigit():
                    return CommandResult(
                        returncode=2, output="--supersedes takes a record ID such as 12"
                    )
                supersedes = int(raw)
            return self._knowledge_write(
                author=agent,
                kind=op,
                key=key,
                text=text,
                evidence=options.get("evidence", "").strip(),
                supersedes=supersedes,
            )
        return CommandResult(returncode=2, output=f"unknown command: {tool} {op}\n{self.usage()}")

    # ------------------------------------------------------------------ reads
    def _line(self, record: TeamRecord) -> str:
        if record.kind == "git_push":
            return f"#{record.record_id} {record.author} pushed to main: {record.text}"[:LINE_LIMIT]
        label = record.kind.upper()
        if record.author != record.holder:
            label = f"{label} for {record.holder}"
        # Status markers come before the text, so truncating a long record never drops them.
        line = f"#{record.record_id} {record.author} {label} {record.key}"
        if record.supersedes is not None:
            line += f" (supersedes #{record.supersedes})"
        if record.record_id in self.superseded_by:
            line += f" [superseded by #{self.superseded_by[record.record_id]}]"
        if record.text:
            line += f": {record.text}"
        if record.evidence:
            line += f" | evidence: {record.evidence}"
        return line[:LINE_LIMIT]

    def _board_table(self, include_closed: bool, show_age: bool) -> str:
        rows = []
        for key, state in sorted(self.board.items()):
            if state.status in ("DONE", "RELEASED") and not include_closed:
                continue
            age = ""
            if state.status == "CLAIMED" and show_age:
                age = f" (held {round(self.clock() - state.vt)} s)"
            holder = state.holder
            if state.status == "OPEN":
                holder = f"added by {state.holder}"
            line = f"{key}  {state.status}  {holder}  t={state.vt:g}{age}  {state.text}"
            if state.status == "CLAIMED" and state.files:
                line += "  files: " + ", ".join(
                    path.removeprefix(self.deliverable) for path in state.files
                )
            rows.append(line)
        if not rows:
            return "(no open keys)"
        return "\n".join(rows)

    def _knowledge_read(
        self, agent: str, op: str, words: list[str], options: dict[str, str]
    ) -> CommandResult:
        known = [
            r
            for r in self.records
            if r.kind in KNOWLEDGE_KINDS and self._visible(agent=agent, record=r)
        ]
        if op == "show":
            if not words or not words[0].lstrip("#").isdigit():
                return CommandResult(returncode=2, output="know show ID")
            wanted = int(words[0].lstrip("#"))
            found = [
                r
                for r in self.records
                if r.record_id == wanted and self._visible(agent=agent, record=r)
            ]
            if not found:
                return CommandResult(returncode=1, output=f"no record #{wanted}")
            return CommandResult(returncode=0, output=self._line(found[0]))
        if op == "grep":
            # Agents type grep habits (`know grep -i x`, `know grep "a|b"`): leading -flags are
            # dropped and the pattern is a case-insensitive regular expression.
            while words and words[0].startswith("-"):
                words = words[1:]
            pattern = " ".join(words).strip()
            if not pattern:
                return CommandResult(returncode=2, output="know grep PATTERN")
            try:
                matcher = re.compile(pattern, re.IGNORECASE)
            except re.error:
                matcher = re.compile(re.escape(pattern), re.IGNORECASE)
            hits = [r for r in known if matcher.search(f"{r.key} {r.text} {r.evidence}")]
        else:
            hits = known
            if "agent" in options:
                hits = [r for r in hits if r.author == options["agent"]]
            if "key" in options:
                hits = [r for r in hits if r.key == options["key"].lower()]
        if not hits:
            return CommandResult(returncode=0, output="(no matching knowledge)")
        return CommandResult(returncode=0, output="\n".join(self._line(r) for r in hits))

    def _own_files(self, agent: str) -> set[str]:
        """Files the agent has pushed to main, and its unpushed changes when the scenario reports
        them."""
        pushes = [r for r in self.records if r.kind == "git_push" and r.author == agent]
        files = {path for r in pushes for path in r.files}
        if self.wip_files is not None:
            files.update(self.wip_files(agent))
        return files

    def _relevant(self, agent: str, record: TeamRecord, own_files: set[str]) -> bool:
        """Whether the digest shows `record` to `agent`. `all`: every record. `relevant`:
        pushes, oracle records, records for the agent and records superseding its own. `files`: the
        same, but only pushes that changed one of `own_files`."""
        if self.push_mode == "all":
            return True
        if record.kind == "git_push":
            if self.push_mode == "files":
                return bool(own_files.intersection(record.files))
            return True
        if record.author == ORACLE or record.holder == agent:
            return True
        if record.supersedes is not None:
            target = self.records[record.supersedes - 1]
            return target.author == agent
        return False

    def digest(self, agent: str) -> TeamDigest | None:
        """Teammates' records the agent has not been shown, within the character budget."""
        with self.lock:
            start = self.digest_cursor[agent]
            self.digest_cursor[agent] = len(self.records)
            new = [
                r
                for r in self.records[start:]
                if r.author != agent and self._visible(agent=agent, record=r)
            ]
            lines: list[str] = list(self.notices[agent])
            self.notices[agent] = []
            used = sum(len(line) for line in lines)
            more = 0
            own_files: set[str] = set()
            if self.push_mode == "files":
                own_files = self._own_files(agent=agent)
            for record in new:
                line = self._line(record)
                if not self._relevant(agent=agent, record=record, own_files=own_files):
                    continue
                if used + len(line) > self.digest_chars:
                    more += 1
                    continue
                lines.append(line)
                used += len(line)
            if not lines and not more:
                return None
            return TeamDigest(lines=lines, more=more)

    def _inbox(self, agent: str) -> str:
        """Teammates' records since the agent's last inbox, oldest first, up to INBOX_CHARS; the
        cursor moves past the printed ones only, so a long backlog comes a page per call."""
        start = self.inbox_cursor[agent]
        lines: list[str] = []
        used = 0
        cursor = start
        left = 0
        for index in range(start, len(self.records)):
            record = self.records[index]
            if record.author == agent or not self._visible(agent=agent, record=record):
                if not left:
                    cursor = index + 1
                continue
            line = self._line(record)
            if left or (lines and used + len(line) > INBOX_CHARS):
                left += 1
                continue
            lines.append(line)
            used += len(line)
            cursor = index + 1
        self.inbox_cursor[agent] = cursor
        if not lines:
            return "(nothing new)"
        if left:
            lines.append(f"{left} more: run `team inbox` again")
        return "\n".join(lines)

    # ------------------------------------------------------------------ views
    def _refresh(self) -> None:
        if self.view_dir is not None:
            self.render_views()

    def render_views(self) -> None:
        """Rewrite the read-only files agents see under /workspace/.team (atomic per file)."""
        root = self.view_dir
        if root is None:
            return
        root.mkdir(parents=True, exist_ok=True)
        known = [r for r in self.records if r.kind in KNOWLEDGE_KINDS]
        by_key = sorted(known, key=lambda r: (r.key, r.record_id))
        files = {
            "README.md": "Team records, read-only. Write them with these commands.\n\n"
            + self.usage()
            + "\n",
        }
        if "board" in self.channels:
            files["board.md"] = (
                "# Board: latest state per key\n\n"
                + self._board_table(include_closed=True, show_age=False)
                + "\n"
            )
        if "knowledge" in self.channels and not self.private:
            (root / "knowledge").mkdir(exist_ok=True)
            files["knowledge.md"] = (
                "# Knowledge by key\n\n" + "\n".join(self._line(r) for r in by_key) + "\n"
            )
            for seat in [*self.seats, ORACLE]:
                mine = [self._line(r) for r in known if r.author == seat]
                files[f"knowledge/{seat}.md"] = (
                    f"# Knowledge recorded by {seat}\n\n" + "\n".join(mine) + "\n"
                )
        for name, text in files.items():
            target = root / name
            temporary = target.with_name(target.name + ".tmp")
            temporary.write_text(text)
            temporary.replace(target)

    def export(self, path: Path) -> None:
        """Write every record, one JSON object per line."""
        with self.lock:
            path.write_text("".join(r.model_dump_json() + "\n" for r in self.records))

    def summary(self) -> dict[str, int]:
        with self.lock:
            counts = {kind: 0 for kind in (*BOARD_KINDS, *KNOWLEDGE_KINDS, "git_push")}
            for record in self.records:
                counts[record.kind] += 1
            counts["superseded"] = len(self.superseded_by)
            counts["refusals"] = self.refusals
            return counts

    def state(self) -> dict[str, object]:
        """Records and cursors, for a checkpoint."""
        with self.lock:
            return dict(
                records=[r.model_dump() for r in self.records],
                digest_cursor=self.digest_cursor,
                inbox_cursor=self.inbox_cursor,
                refusals=self.refusals,
                push_noted=sorted(self.push_noted),
                notices=self.notices,
            )

    def restore(self, state: dict[str, Any]) -> None:
        """Replay a checkpoint written by state()."""
        with self.lock:
            self.records = []
            self.board = {}
            self.superseded_by = {}
            for raw in state["records"]:
                record = TeamRecord.model_validate(raw)
                self.records.append(record)
                self._index(record=record)
            self.digest_cursor.update(state["digest_cursor"])
            self.inbox_cursor.update(state["inbox_cursor"])
            self.refusals = state["refusals"]
            self.push_noted = set(state["push_noted"])
            for seat, lines in state.get("notices", {}).items():
                if seat in self.notices:
                    self.notices[seat] = list(lines)
            self._refresh()


def load_records(path: Path) -> list[TeamRecord]:
    """Read a team log written by TeamLog.export."""
    return [
        TeamRecord.model_validate(json.loads(line))
        for line in path.read_text().splitlines()
        if line
    ]
