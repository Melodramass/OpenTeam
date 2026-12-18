"""The team's shared directory: append-only files and exclusive creates, versioned per write.

Agents coordinate through files instead of chat. ``create`` fails when the path exists, so
claiming a path is atomic. ``append`` adds text to the end of a file and never rewrites it. Each
agent has a per-path cursor, so a tool result can list the files that changed since that agent
last read them.
"""

import posixpath
from typing import NamedTuple

MAX_FILE_CHARS = 40000
MAX_WRITE_CHARS = 4000
MAX_PATH_CHARS = 120
MAX_FILES = 400


class FileChange(NamedTuple):
    path: str
    new_chars: int
    latest_line: str


class FileOpResult(NamedTuple):
    ok: bool
    text: str
    version: int


class SharedDirectory:
    """Files keyed by normalized absolute path; the version counts successful writes."""

    def __init__(self, agent_ids: list[str]) -> None:
        self.files: dict[str, str] = {}
        self.path_versions: dict[str, int] = {}
        self.version = 0
        # Per agent and path: how many characters of the file the agent has read.
        self.read_upto: dict[str, dict[str, int]] = {a: {} for a in agent_ids}
        self.writes = dict.fromkeys(agent_ids, 0)
        self.reads = dict.fromkeys(agent_ids, 0)

    @staticmethod
    def normalize(path: str) -> str | None:
        """An absolute path with no traversal, or None when the path is unusable."""
        raw = path.strip()
        if not raw or len(raw) > MAX_PATH_CHARS or "\x00" in raw:
            return None
        normalized = posixpath.normpath("/" + raw.lstrip("/"))
        if normalized == "/" or normalized.startswith("//"):
            return None
        return normalized

    def _write(self, agent_id: str, path: str, text: str) -> None:
        self.files[path] = text
        self.version += 1
        self.path_versions[path] = self.version
        self.writes[agent_id] += 1
        # Writing a file counts as having read what one wrote.
        self.read_upto[agent_id][path] = len(text)

    def create(self, agent_id: str, path: str, text: str) -> FileOpResult:
        normalized = self.normalize(path)
        if normalized is None:
            return FileOpResult(False, f"Invalid path {path!r}.", self.version)
        if normalized in self.files:
            return FileOpResult(
                False,
                f"{normalized} already exists (created by someone else or earlier). Read it"
                " instead, or choose another path.",
                self.version,
            )
        if len(self.files) >= MAX_FILES:
            return FileOpResult(False, "The shared directory is full.", self.version)
        if len(text) > MAX_WRITE_CHARS:
            return FileOpResult(
                False, f"Text is {len(text)} characters; the limit is {MAX_WRITE_CHARS}.",
                self.version,
            )  # fmt: skip
        self._write(agent_id, normalized, text)
        return FileOpResult(True, f"Created {normalized}.", self.version)

    def append(self, agent_id: str, path: str, text: str) -> FileOpResult:
        normalized = self.normalize(path)
        if normalized is None:
            return FileOpResult(False, f"Invalid path {path!r}.", self.version)
        if len(text) > MAX_WRITE_CHARS:
            return FileOpResult(
                False, f"Text is {len(text)} characters; the limit is {MAX_WRITE_CHARS}.",
                self.version,
            )  # fmt: skip
        current = self.files.get(normalized)
        if current is None and len(self.files) >= MAX_FILES:
            return FileOpResult(False, "The shared directory is full.", self.version)
        line = text.rstrip("\n") + "\n"
        # A file created without a final newline still gets the appended text on its own line.
        if current and not current.endswith("\n"):
            line = "\n" + line
        updated = (current or "") + line
        if len(updated) > MAX_FILE_CHARS:
            return FileOpResult(
                False,
                f"{normalized} would exceed {MAX_FILE_CHARS} characters; start a new file.",
                self.version,
            )
        unread_before = current is not None and self.read_upto[agent_id].get(normalized, 0) < len(
            current
        )
        self._write(agent_id, normalized, updated)
        if unread_before:
            # The writer has not read everything others appended before it.
            self.read_upto[agent_id][normalized] = len(current or "")
            return FileOpResult(
                True,
                f"Appended to {normalized}. Others had appended text you have not read; read"
                " the file.",
                self.version,
            )
        return FileOpResult(True, f"Appended to {normalized}.", self.version)

    def read(self, agent_id: str, path: str) -> FileOpResult:
        normalized = self.normalize(path)
        if normalized is None:
            return FileOpResult(False, f"Invalid path {path!r}.", self.version)
        text = self.files.get(normalized)
        if text is None:
            return FileOpResult(False, f"{normalized} does not exist.", self.version)
        self.reads[agent_id] += 1
        self.read_upto[agent_id][normalized] = len(text)
        return FileOpResult(True, text, self.version)

    def listing(self, path: str) -> FileOpResult:
        """Every file under ``path`` with its size and the version of its last write."""
        prefix = "/"
        if path.strip() not in ("", "/"):
            normalized = self.normalize(path)
            if normalized is None:
                return FileOpResult(False, f"Invalid path {path!r}.", self.version)
            prefix = normalized.rstrip("/") + "/"
        rows = [
            f"{p}  ({len(self.files[p])} chars, v{self.path_versions[p]})"
            for p in sorted(self.files)
            if p.startswith(prefix) or p == prefix.rstrip("/")
        ]
        if not rows:
            return FileOpResult(True, f"No files under {prefix}.", self.version)
        return FileOpResult(True, "\n".join(rows), self.version)

    def changes_for(self, agent_id: str) -> list[FileChange]:
        """Files whose content grew past what ``agent_id`` has read, newest last line shown."""
        changes: list[FileChange] = []
        for path in sorted(self.files, key=lambda p: self.path_versions[p]):
            text = self.files[path]
            seen = self.read_upto[agent_id].get(path, 0)
            if len(text) > seen:
                lines = [line for line in text[seen:].splitlines() if line.strip()]
                latest = ""
                if lines:
                    latest = lines[-1][:160]
                changes.append(
                    FileChange(path=path, new_chars=len(text) - seen, latest_line=latest)
                )
        return changes
