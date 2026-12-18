# lean

Lean project rebuild. Every `theorem`/`lemma` proof of a Lean 4 project is replaced by `by sorry`, and the team
proves them again. The statements, definitions and the project's blueprint are given. Instances have version
`lean_project_v1` and run under the `env_bridge` scenario (kind `proof`, skill pack `skills/proof.json`).

The agents' sandbox mounts the Lean toolchain read-only at `/opt/lean` (its `bin/` first on PATH) and the
project's built dependencies (Mathlib and the rest of `.lake/packages`) read-only at `.lake/packages` in each
clone. `lake build` and `lake env lean FILE` work offline; each clone builds its own `.lake/build`.

## Grading

`leanproj/task.py` grades the repository on origin/main:

1. Every library file is rebuilt onto its skeleton (`leanproj/source.py`). Statements, definitions, instances,
   `variable`/`open`/imports and every other non-proof line come from the skeleton. The submission supplies the
   text after each theorem's `:=`, new `theorem`/`lemma` declarations (with a short attribute allowlist), and
   `open ... in` / `set_option ... in` lines right before a declaration. Text with forbidden content (`axiom`,
   `native_decide`, `implemented_by`, `#eval`, metaprogramming, `debug.*` options, heartbeat limits above
   1,000,000) is not taken.
2. The project is built in a bwrap sandbox without network. A proof with an error becomes `sorry`, a new lemma
   whose statement fails is removed, and a file with an error anywhere else is graded as its skeleton. This
   repeats until the project builds.
3. A Lean probe lists every project constant with a hash of its type and the project constants and axioms it
   uses.

A target counts as **proved** when its type hash equals the gold one and its own proof, with the other targets
taken as given, uses only `propext`, `Classical.choice` and `Quot.sound`. `score` is the fraction of eligible
targets proved; a target is eligible when the original proofs prove it under the same check (targets the
original project left as `sorry` are not). `verified` also requires every target the proof depends on to be
proved. `category_scores` gives the fraction per file.

## Building an instance

The gold project is a git checkout whose `.lake/packages` holds the built dependencies
(`lake exe cache get` for Mathlib, then `lake build`).

```bash
python -m leanproj.task build --bank banks/lean_v1 --gold <checkout> --toolchain <elan>/toolchains/<version> \
    --lib TestingLowerBounds --instance-id tlb --title "Testing lower bounds (TLB)"
python -m leanproj.task grade <workspace> banks/lean_v1/tlb
```

`build` grades the gold proofs (which fixes the eligible targets and their type hashes) and the skeleton (which
must build and score 0), and writes `build_report.json`. Instances record absolute paths to the toolchain and the
dependencies, so a bank belongs to the machine that built it.

`banks/lean_v1/tlb` is [testing-lower-bounds](https://github.com/remydegenne/testing-lower-bounds) at commit
0f09ff1 (the commit RLMEval pins), Lean v4.13.0-rc3, with 1,010 eligible targets. The paper runs it with a 6-hour budget. Its tests need a toolchain:
`LEANPROJ_TEST_TOOLCHAIN=<toolchain dir> SYNCODE_BWRAP=<bwrap> pytest envs/lean/tests`.
