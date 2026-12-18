# syncode

The team scenario and its driver. Every task in the paper runs as an instance of the `env_bridge` scenario.

- `syncode_scenarios/env_bridge/` is the scenario (registered under `glossogen.scenarios.v1`). Each agent works in its own git clone of one origin repository, with a sandboxed shell. Agents on a team share a board, a knowledge store, direct messages and git. The scenario also handles replacement (`finish()` or a context overflow gives the seat to a fresh agent), checkpoints and grading at the end. `prompts/` holds the system prompt and the DeLM-style opening, and `knobs.py` holds every setting.
- `syncode_scenarios/syncode_pool/` is the base scenario that `env_bridge` extends.
- `syncode/` holds the instance plumbing: episodes and their run directories, the bwrap sandbox, the probe service, and the registry of instance kinds (`instance_kinds.py`). Each environment package (`envs/programbench`, `envs/lean`, ...) adds its kind under the `syncode.instance_kinds` entry point.
- `experiments/env_bridge.py` runs arms on the instances of a bank. Without `--execute` it is a dry run.

## Running

```bash
python envs/syncode/experiments/env_bridge.py --bank <bank dir> --out runs/<name> \
    --model Qwen/Qwen3.8-27B --api-base http://127.0.0.1:8100/v1 --arms t1r,t8,t32 --instances '*' \
    --parallel 1 --seconds 21600 --tokens 1000000000000 --send-back-thinking \
    --max-model-len 262144 --max-output-tokens 32768 \
    --opening delm --handoffs-per-seat 10000 --handoff-min-seconds-left 300 --execute
```

Arms are `t1` to `t128` (team size), `t1r` (one agent, replaced at every `finish()`) and `t1x8` (one seat run by eight agents in sequence, each keeping the seat's workspace). The plan is written to `<out>/plan.json`. A rerun with the same plan resumes stopped episodes from their last checkpoint. `--summarize` merges the episodes' `comparison.json` files without calling the model.

Agent shells run in bubblewrap. Set `SYNCODE_BWRAP` when `bwrap` is not at `/usr/bin/bwrap`.

Tests: `pytest envs/syncode/tests`.
