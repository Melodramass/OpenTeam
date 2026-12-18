# Task rec_n8_w2_h2_s1228_silo

Implement the missing components of a small record-processing program.

- `SPEC.md` holds the shared part of the specification: wiring, signatures, data formats, and which agent holds
  each component's full contract. Full contracts are given privately in each agent's briefing.
  Components to implement: `parse_events_1`, `parse_events_2`, `dedup_3`, `merge`, `exclude_5`, `aggregate`, `format`. Each lives in `pipeline/<name>.py`.
- Do not modify `pipeline/runner.py`, `run_tests.py`, `probe.py` or `inbox.py`. Use only the Python standard library (Python 3.9).
- `python run_tests.py` runs the public examples you are allowed to see (your components and the whole pipeline);
  `python run_tests.py NAME` runs one component. Examples never reveal undocumented or privately held conventions,
  and hidden tests check every contract rule.
- Undocumented legacy behaviour can be queried with `python probe.py NAME '<json list of arguments>'`, but only by
  the agent with probe access to NAME (listed in SPEC.md). Probes are limited to 24 per team in total.
- Requirements may change while you work. An update is shown in the output of `run_tests.py` or `probe.py` to the
  agent who receives it, and `python inbox.py` lists every update you have received. Updates apply to the final
  program whoever receives them.
- The final program in this shared workspace is graded by hidden tests of every component and of the whole pipeline.
