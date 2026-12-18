# ProgramBench cleanroom images for arm64 (Apptainer)

ProgramBench ships its task images (`programbench/<id>:task_cleanroom_v6`) for x86-64 Docker only. This
folder rebuilds them for arm64 with Apptainer, which needs no root, and runs the official evaluator
(`programbench eval`, unmodified) on them through a `docker` stand-in. Tasks: pandoc, cppcheck, ctags, duckdb, rumdl, php.

| File | What it is |
|---|---|
| `defs/pb_base_arm64.def` | Official layers 0-17, identical across tasks, rebuilt command by command from the build history in `official/` |
| `defs/<task>_cleanroom_arm64.def` | Task layer: the official `/workspace` documents and an arm64 build of the reference |
| `tasks.json` | Per task: image, task layer digests, document hashes, where the reference comes from (all sha256-pinned) |
| `official/<instance>.json` | Manifest and config (build history) of each official image |
| `prepare.py` | Downloads the task layers and reference inputs, checks every hash, stages a build directory |
| `build.sh` | `build.sh base`, then `build.sh <task>`; run on a compute node |
| `probe_task.sh` | Runs a task image the way an agent sees it and checks it |
| `shim/docker` | The `docker` stand-in for `programbench eval`; `shim/selftest.sh` exercises it |
| `gold_eval.sh` | Submits each reference as the solution and runs the official evaluator through the shim |
| `check_snapshot.sh` | Whether the Ubuntu snapshot service answers for every suite the base image uses |

Build artifacts go to `$PB_CLEANROOM_WORK`, never into the repository.

```bash
export PB_CLEANROOM_WORK=/path/to/pb_cleanroom
./check_snapshot.sh || export APT_SOURCE=live     # see "apt packages" below
./build.sh base                                   # ~30 min
./build.sh cppcheck; ./build.sh ctags; ./build.sh pandoc
./probe_task.sh cppcheck
./gold_eval.sh                                    # ~3 min for the three tasks
```

## What matches the official images

Base system (`ubuntu:jammy-20260509`, the arm64 build of the same tag), every install command, the toolchain
versions (gcc 11.4, Python 3.10, Rust 1.92.0, Go 1.21.0, pytest 9.0.3), the offline crate and Go module caches,
and the workspace: the same documents, one "Initial commit", `executable` in `/workspace`.

The reference executable can be run but not read, copied or chmod-ed: it sits in the read-only image at
`/opt/pbench/executable` and `/workspace/executable` links to it.

- pandoc: the 3.9.0.2 arm64 release. The official x86-64 reference is the same release, which is 43 commits
  behind the task commit 5caad90.
- cppcheck and ctags: built from the task commit. The build flags were read off the official binaries
  (compiler identification, linked libraries, strings) and each build checks them: cppcheck is a CMake Release
  build with the match compiler and `FILESDIR=/usr/local/share/Cppcheck`; ctags uses the autotools defaults and
  links libxml2, jansson, libyaml, libseccomp and pcre2. The official cppcheck image ships no `cfg/`, so the
  reference reports `Failed to load std.cfg` there and here.

## Differences

- apt packages: the base image pins apt to the 2026-06-01 Ubuntu snapshot like the official one
  (`APT_SOURCE=snapshot`). When that service fails, `APT_SOURCE=live` takes the current jammy updates instead;
  `/etc/programbench-apt-source` records which one an image used.
- Build-time workarounds for fakeroot without subuid ranges (root is the only mapped id): apt fetches as root,
  and package scripts that chown to other ids are allowed to fail, so ssh-agent and utempter end up group root.
- Resource limits: the official runs use `--cpus 20 --memory 60g`. Apptainer cannot set cgroup limits without
  cgroup delegation, so the shim does not enforce them.

## The evaluator shim

`programbench eval` drives containers only through `programbench/container.py`, with `run`, `exec`, `cp`,
`commit`, `stop`, `rm` and `rmi`. `shim/docker` implements those, and `PROGRAMBENCH_DOCKER_EXECUTABLE` points
the evaluator at it. An image is an unpacked root filesystem and a container a writable copy of it (in
`/dev/shm` when it exists, since `/tmp` on compute nodes is often small), started as an `apptainer instance --fakeroot --writable`.
`commit` turns the container's copy into the new image. Overlays are not used because under fakeroot the
kernel overlay cannot delete a directory from a lower layer, which `pip install -U` in the test scripts does.

The shim changes the evaluator's containers in three ways, all listed in its docstring:

- `/opt/pbench` (our copy of the reference) is removed. The official image has the reference only in
  `/workspace`, which the evaluator wipes before compiling.
- apt fetches as root, for test scripts that `apt-get install` their dependencies.
- pip is constrained to the Python packages the image already has. Some test scripts run an unpinned
  `pip install -U pytest`. When the images were built (June 2026) that changed nothing; since pytest 9.1 it
  upgrades pytest, and the image's libtmux plugin then stops pytest from starting. Today this breaks the
  official x86-64 evaluation as well.

## Gold results

The official evaluator, with each arm64 reference submitted as the solution, scored with ProgramBench's own
helpers:

| Task | Passed | Failures |
|---|---|---|
| cppcheck | 2126 / 2126 | |
| ctags | 2255 / 2258 | `--list-features` and `--list-languages` goldens lack `pcre2` and `RDoc`, which the official binary also has; one optscript prelude test exits 126 (not investigated) |
| pandoc | 5128 / 5214 | the 3.9.0.2 release lags the task commit (LaTeX templates, error messages) |
