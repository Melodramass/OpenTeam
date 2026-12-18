"""Directories stored as one tar.gz file, for run directories on network filesystems.

On a network filesystem each file created costs a round trip to the server, so copying a clone of
ten thousand small files can take many minutes while the same bytes written as one archive take a
second. A team episode keeps its repositories, snapshots and retired clones on node-local disk and
stores them in the run directory with these helpers.
"""

import logging
import os
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

# GNU tar exits 1 when a file changed or vanished while it was read; the archive is still written.
TAR_FILES_CHANGED = 1
# Parallel gzip: the output is ordinary gzip, so readers (tar -xzf, Python tarfile) are unchanged.
COMPRESSOR = "pigz -p 32"


def write_archive(directory: Path, archive: Path, exclude: tuple[str, ...]) -> Path:
    """Write the contents of `directory` (members relative to it) to the tar.gz file `archive`.

    `exclude` holds tar --exclude patterns, matched against members that start with "./". The
    archive appears under its name only once complete, so a reader never sees half of one. A file
    tar cannot read (an agent's chmod 000 test input) is left out with a warning instead of failing
    the whole archive.
    """
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_name(archive.name + ".part")
    # An agent may leave a file it cannot read (a linter task tests unreadable inputs); --ignore-failed-read
    # skips such a file with a warning instead of failing every later checkpoint and the final grade.
    argv = [
        "tar",
        "-I",
        COMPRESSOR,
        "--ignore-failed-read",
        "-cf",
        str(partial),
        "-C",
        str(directory),
    ]
    for pattern in exclude:
        argv.append(f"--exclude={pattern}")
    argv.append(".")
    done = subprocess.run(argv, capture_output=True, text=True, check=False)
    if done.returncode == TAR_FILES_CHANGED or (done.returncode == 0 and done.stderr.strip()):
        logger.warning(
            "files changed or unreadable while archiving %s: %s",
            directory,
            done.stderr.strip()[-500:],
        )
    elif done.returncode != 0:
        raise RuntimeError(
            f"tar of {directory} exited {done.returncode}: {done.stderr.strip()[-500:]}"
        )
    os.replace(partial, archive)
    return archive


def extract_archive(archive: Path, directory: Path) -> Path:
    """Unpack a write_archive() file into `directory`, which must not exist yet."""
    directory.mkdir(parents=True)
    subprocess.run(["tar", "-xzf", str(archive), "-C", str(directory)], check=True)
    return directory
