#!/usr/bin/env python3
"""Stage the inputs of one task image build under WORK, every download checked against tasks.json.

  prepare.py TASK WORK      (TASK: a key of tasks.json)

Writes:
  WORK/TASK/files/<doc>          the official /workspace documents, taken from the task layers (18-19) of the
                                 official image on Docker Hub (only those two layers are downloaded)
  WORK/TASK/files/executable     pandoc: the arm64 release binary (the others build from source)
  WORK/src/<tarball>             cppcheck, ctags, duckdb, rumdl: the upstream source at the task commit
  WORK/src/<toolchain>           rumdl: the Rust release its rust-toolchain.toml pins (the build is offline)
  WORK/src/<vendor tarball>      rumdl: checked to exist only; made with `cargo vendor` (tasks.json made_by)
  WORK/TASK/TASK_cleanroom_arm64.def   copied from defs/, so its relative paths resolve inside WORK

Fails if a layer, document or download differs from its pinned sha256, or if the official workspace holds
files tasks.json does not list.
"""

import hashlib
import io
import json
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def fetch(url, headers):
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers)) as r:
        return r.read()


def workspace_files(task):
    """{path under /workspace: bytes} after applying the task layers in order (whiteouts included)."""
    repo = task["image"].split(":")[0]
    token = json.loads(
        fetch(
            f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull",
            {},
        )
    )["token"]
    files = {}
    for index in sorted(task["task_layers"], key=int):
        digest = task["task_layers"][index]
        blob = fetch(
            f"https://registry-1.docker.io/v2/{repo}/blobs/{digest}",
            {"Authorization": f"Bearer {token}"},
        )
        if "sha256:" + sha256(blob) != digest:
            sys.exit(f"layer {index}: digest mismatch")
        with tarfile.open(fileobj=io.BytesIO(blob)) as t:
            for m in t.getmembers():
                name = m.name.removeprefix("./")
                if not name.startswith("workspace/"):
                    continue
                path = name.removeprefix("workspace/")
                base = Path(path).name
                if base == ".wh..wh..opq":
                    parent = str(Path(path).parent)
                    files = {k: v for k, v in files.items() if not k.startswith(parent + "/")}
                elif base.startswith(".wh."):
                    gone = str(Path(path).parent / base[4:])
                    files = {
                        k: v for k, v in files.items() if k != gone and not k.startswith(gone + "/")
                    }
                elif m.isfile():
                    files[path] = t.extractfile(m).read()
    return {k: v for k, v in files.items() if not k.startswith(".git/") and k != "executable"}


def main():
    name, work = sys.argv[1], Path(sys.argv[2]).resolve()
    task = json.loads((HERE / "tasks.json").read_text())[name]
    out = work / name
    files = out / "files"
    shutil.rmtree(files, ignore_errors=True)
    files.mkdir(parents=True)
    docs = workspace_files(task)
    if set(docs) != set(task["docs"]):
        sys.exit(f"official workspace has {sorted(docs)}, tasks.json lists {sorted(task['docs'])}")
    for path, data in docs.items():
        if sha256(data) != task["docs"][path]:
            sys.exit(f"{path}: sha256 mismatch")
        (files / path).parent.mkdir(parents=True, exist_ok=True)
        (files / path).write_bytes(data)
    ref = task["reference"]
    blob = fetch(ref["url"], {})
    if sha256(blob) != ref["sha256"]:
        sys.exit(f"{ref['url']}: sha256 mismatch")
    if ref["kind"] == "release":
        with tarfile.open(fileobj=io.BytesIO(blob)) as t:
            binary = t.extractfile(ref["member"]).read()
        if sha256(binary) != ref["binary_sha256"]:
            sys.exit(f"{ref['member']}: sha256 mismatch")
        (files / "executable").write_bytes(binary)
    else:
        (work / "src").mkdir(parents=True, exist_ok=True)
        (work / "src" / ref["file"]).write_bytes(blob)
    if "toolchain" in ref:  # a compiler release the build installs offline (rumdl: Rust 1.91.0)
        tool = ref["toolchain"]
        data = fetch(tool["url"], {})
        if sha256(data) != tool["sha256"]:
            sys.exit(f"{tool['url']}: sha256 mismatch")
        (work / "src" / tool["file"]).write_bytes(data)
    for key in ("vendor", "debs"):  # not downloadable as one file; made beforehand (see made_by)
        if key in ref and not (work / "src" / ref[key]["file"]).exists():
            sys.exit(f"missing {work / 'src' / ref[key]['file']}: {ref[key]['made_by']}")
    shutil.copy(HERE / "defs" / f"{name}_cleanroom_arm64.def", out / f"{name}_cleanroom_arm64.def")
    print(f"{name}: staged {len(docs)} documents and the reference inputs in {out}")


if __name__ == "__main__":
    main()
