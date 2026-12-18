"""Main snapshots of an env_bridge episode, as directories <n>_<vt>/ (older runs) or <n>_<vt>.tar.gz.

The scenario stores each snapshot as one archive because creating thousands of small files on a network
filesystem stalls the team. Graders take a directory, so snapshot_dir() unpacks an archive into a
temporary directory for as long as the grade runs.
"""
import contextlib
import subprocess
import tempfile
from pathlib import Path

ARCHIVE_SUFFIX = ".tar.gz"


def snapshot_name(path):
    """<n>_<vt> for either form."""
    name = Path(path).name
    if name.endswith(ARCHIVE_SUFFIX):
        return name[: -len(ARCHIVE_SUFFIX)]
    return name


def snapshot_index(path):
    return int(snapshot_name(path).split("_")[0])


def snapshot_vt(path):
    return float(snapshot_name(path).split("_")[1])


def is_snapshot(path):
    """A finished snapshot (an archive still being written ends in .part)."""
    path = Path(path)
    return path.is_dir() or path.name.endswith(ARCHIVE_SUFFIX)


@contextlib.contextmanager
def snapshot_dir(path):
    """The snapshot as a directory holding solution/: itself, or the archive unpacked to a temporary one."""
    path = Path(path)
    if path.is_dir():
        yield path
        return
    with tempfile.TemporaryDirectory(prefix="snapshot_") as tmp:
        subprocess.run(["tar", "-xzf", str(path), "-C", tmp], check=True)
        yield Path(tmp)
