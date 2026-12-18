"""Background copies of node-local directories into the run directory, one tar.gz file each.

The episode writes main's snapshots and retired clones to node-local disk while it holds the git
lock, which takes milliseconds. This thread then stores each one in the run directory as a single
archive, outside the lock, so a slow network filesystem never stalls the team.
"""

import logging
import queue
import shutil
import threading
from pathlib import Path
from typing import NamedTuple

from glossogen.team_workspace.directory_archive import write_archive

logger = logging.getLogger(__name__)


class ArchiveJob(NamedTuple):
    """One directory to store, the archive it becomes, and whether the directory goes after."""

    directory: Path
    archive: Path
    remove: bool


class RunDirArchiver:
    """Writes submitted directories to their archives in submission order, on one daemon thread."""

    def __init__(self) -> None:
        self._jobs: queue.Queue[ArchiveJob | None] = queue.Queue()
        self._thread = threading.Thread(target=self._work, name="run-dir-archiver", daemon=True)
        self._thread.start()

    def submit(self, directory: Path, archive: Path, remove: bool) -> None:
        """Queue `directory` to be written to `archive`; it must not change afterwards. With
        `remove`, the directory is deleted once its archive is written."""
        self._jobs.put(ArchiveJob(directory=directory, archive=archive, remove=remove))

    def drain(self) -> None:
        """Block until every submitted directory is in its archive."""
        self._jobs.join()

    def close(self) -> None:
        """Finish the queued archives and stop the thread."""
        self._jobs.put(None)
        self._thread.join()

    def _work(self) -> None:
        while True:
            job = self._jobs.get()
            try:
                if job is None:
                    return
                write_archive(directory=job.directory, archive=job.archive, exclude=())
                if job.remove:
                    shutil.rmtree(job.directory)
            except Exception:
                logger.exception("could not archive %s", job)
            finally:
                self._jobs.task_done()
