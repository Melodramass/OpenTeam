ProgramBench task: {instance_id}

You are given a reference program as a compiled binary at `/opt/pbench/executable` (you can RUN it to
observe its behavior, but you CANNOT read its bytes) plus its documentation in this workspace
({docs}). Rebuild from scratch a complete codebase that reproduces the program's
behavior: the same stdout, stderr, exit code and output files for the same arguments, input and files.

Requirements:
- Put a working `compile.sh` at the workspace ROOT that builds `./executable` at the root. The evaluator
  copies your workspace, deletes any existing `./executable`, runs `./compile.sh`, and runs many hidden
  tests against the produced `./executable` from another directory (resolve data files relative to the
  executable's own path). Your score is the fraction of hidden tests passed, so a partly working program
  already scores.
- Use only the toolchain already installed here (gcc/g++, make, cmake, python3 with pytest, Rust with the
  crates cached here, Go). You have NO internet access. Do not attempt to fetch the original source.
- Do not wrap, copy or delegate to `/opt/pbench/executable`, and do not decompile or dump it.

First step: run `/opt/pbench/executable` and observe.
