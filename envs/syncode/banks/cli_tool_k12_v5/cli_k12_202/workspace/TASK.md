# Task: rebuild tabkit

`./tabkit` is a working command-line tool. `MANUAL.md` lists its commands and options but not
every detail of their behaviour. Write your own implementation so that `solution/tabkit`
behaves like `./tabkit`: same stdout, same stderr, same exit code on the documented commands
and options with ordinary small inputs.

Your score is the fraction of hidden tests passed, so a partly correct program already scores.
Work in this order: a few runs to learn the shared input rules, then a first working
`solution/tabkit` covering every command as far as you know it, then more runs to fix
what differs. Rare corner cases are worth little; an unwritten program is worth nothing.

- Run `./tabkit` to observe it, e.g.
  `printf 'b,2\na,10\n' | ./tabkit sort --key 2 --num; echo "exit=$?"`.
  Files named on its command line (for `join`) are read from the current directory.
  Each run reads at most 5 lines of stdin and 5 lines per file; a bigger run is
  refused (and costs nothing). Choose small inputs that test one question at a time.
  Time is simulated: each run of `./tabkit` costs 10 s of your time budget, other
  commands cost their own run time, and every model reply costs time too.
- `solution/tabkit` must be an executable file (any language available here; `#!/usr/bin/env python3`
  works). It must not call `./tabkit`, which is not available when your solution is graded.
- Build the implementation in several files (for example one per command, plus a small
  `solution/tabkit` that dispatches) and write each file with its own command. A single reply
  is limited in length, so one giant heredoc gets cut off.
- `python3 run_public_tests.py` compares `solution/tabkit` with a few documented examples.
- Grading runs many hidden tests of the documented commands and options on ordinary inputs,
  comparing stdout, stderr and exit code exactly. Your score is the fraction passed.
