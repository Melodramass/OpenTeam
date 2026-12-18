# Task rec_n4_w1_h0_s1014

Implement the missing components of a small record-processing program.

- Read `SPEC.md`. Implement every component marked TO IMPLEMENT: `dedup_2`, `aggregate`, `format`.
  Each lives in `pipeline/<name>.py` and currently raises NotImplementedError.
- Do not modify `pipeline/runner.py`, `run_tests.py`, `probe.py` or `examples/`. Use only the Python standard library (Python 3.9).
- `python run_tests.py` runs the public examples (per component and end to end). `python run_tests.py NAME` runs one component.
  Public examples are not the full test suite: hidden tests check every contract rule, including edge cases.
- Some behaviour is UNDOCUMENTED in SPEC.md (none in this instance). Discover it with the legacy system:
  `python probe.py NAME '<json list of arguments>'` prints what the legacy implementation of component NAME returns for those
  arguments, e.g. `python probe.py dedup_3 '[[{"tenant": "acme", "id": "e1", "ts": 5, "amt": 1, "cur": "USD"}]]'`.
  Probes are limited to 24 per team in total; choose inputs that distinguish the alternatives.
- The final program is graded by hidden tests of every component and of the whole pipeline.
