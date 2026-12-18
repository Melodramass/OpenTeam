# programbench

[ProgramBench](https://github.com/facebookresearch/ProgramBench) tasks under ProgramBench's own protocol. The agents get a program's documentation and an execute-only reference binary, and they rebuild the program. The paper uses pandoc (`jgm__pandoc.5caad90`), rumdl (`rvben__rumdl.2d75c4d`) and cppcheck (`danmar__cppcheck.0a5b103`), each with a 6-hour budget.

The agents work in the arm64 rebuild of the task's official cleanroom image (`cleanroom/`). That image has the documents in `/workspace`, the reference at `/opt/pbench/executable`, the image's toolchains and no network. The submission is the team repository's `main`, whose root `compile.sh` builds `./executable`. ProgramBench's evaluator grades it, unmodified, and the score is the fraction of the task's non-ignored hidden tests that pass. The instance kind is `external_program_v2` (`programbench/cleanroom_program.py`), and it runs under the `env_bridge` scenario in `envs/syncode`.

## Setup

1. Build the images and install the evaluator, as described in [cleanroom/README.md](cleanroom/README.md):

   ```bash
   export PB_CLEANROOM_WORK=/path/to/pb_cleanroom
   envs/programbench/cleanroom/build.sh base
   envs/programbench/cleanroom/build.sh pandoc
   envs/programbench/cleanroom/gold_eval.sh pandoc
   ```

2. Write the bank entry for each task:

   ```bash
   cd envs/programbench
   python -m programbench.cleanroom_program build --bank banks/pb_cleanroom_v2 --work $PB_CLEANROOM_WORK --task pandoc
   ```

   Banks hold absolute paths into `PB_CLEANROOM_WORK`, so they are not in git.

## Grading

During a run, a lightweight grader scores `main` at nice 19 so that it does not take CPU from the agents. The scores we report come from regrading each snapshot afterwards on a free node:

```bash
PB_EVAL_DOCKER_CPUS=32 python -m programbench.cleanroom_program grade <workspace> banks/pb_cleanroom_v2/jgm__pandoc.5caad90
```

The evaluator drops a test branch that runs past 3600 s. If many tests time out, a branch can hit this cap when the evaluator has too few workers, and those tests then count as failed.

Tests: `pytest envs/programbench/tests`. The sandbox tests are skipped unless `PB_CLEANROOM_WORK` holds a built ctags image.
