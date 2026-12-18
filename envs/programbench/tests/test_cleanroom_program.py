"""external_program_v2: what goes into a submission, and the instance a build writes."""

import json
import subprocess
from pathlib import Path

import pytest

from programbench import cleanroom_program


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_a_clone_submits_its_tracked_and_unignored_files(tmp_path):
    repo = tmp_path / "clone"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / ".gitignore").write_text(cleanroom_program.GITIGNORE + "build/\n")
    (repo / "compile.sh").write_text("#!/bin/sh\n")
    (repo / "src.c").write_text("int main(){}\n")
    (repo / "executable").write_text("built\n")
    (repo / "build").mkdir()
    (repo / "build" / "x.o").write_text("")
    (repo / ".team").mkdir()
    git(repo, "add", "compile.sh")
    assert sorted(cleanroom_program._submission_files(repo)) == [".gitignore", "compile.sh", "src.c"]


def test_an_exported_tree_submits_everything_but_the_executable(tmp_path):
    tree = tmp_path / "main"
    (tree / "lib").mkdir(parents=True)
    (tree / "compile.sh").write_text("")
    (tree / "lib" / "a.py").write_text("")
    (tree / "executable").write_text("")
    assert sorted(cleanroom_program._submission_files(tree)) == ["compile.sh", "lib/a.py"]


def test_build_writes_the_task_card_beside_the_workspace(tmp_path):
    work = tmp_path / "work"
    (work / "ctags" / "files").mkdir(parents=True)
    for doc in ("COPYING", "README.md"):
        (work / "ctags" / "files" / doc).write_text(doc)
    (work / "ctags" / "ctags_cleanroom_arm64.sif").write_text("")
    (work / "pbenv" / "bin").mkdir(parents=True)
    (work / "pbenv" / "bin" / "programbench").write_text("")
    (work / "images.json").write_text("{}")
    inst = cleanroom_program.build(bank=tmp_path / "bank", work=work, task="ctags", command_timeout=180)
    assert sorted(p.name for p in (inst / "workspace").iterdir()) == [".gitignore", "COPYING", "README.md"]
    assert "/opt/pbench/executable" in (inst / "TASK.md").read_text()
    record = json.loads((inst / "instance.json").read_text())
    assert record["version"] == "external_program_v2"
    assert record["rules"]["image"] == str(work / "ctags" / "ctags_cleanroom_arm64.sif")


def test_build_needs_the_image_and_the_evaluator(tmp_path):
    with pytest.raises(FileNotFoundError):
        cleanroom_program.build(bank=tmp_path / "bank", work=tmp_path / "work", task="ctags", command_timeout=180)
