<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/title-dark.svg">
    <img src="assets/title-light.svg" width="900" alt="OpenTeam: Scaling Up While Scaling Down. Enabling Coordination for Teams of Smaller Open-Weight Agents">
  </picture>
</p>

<p align="center">
  Liaoyaqi Wang<sup>1</sup> &nbsp; Yang Shen<sup>2</sup> &nbsp; Lihe Li<sup>1</sup> &nbsp; Joydeep Biswas<sup>1</sup> &nbsp; Peter Stone<sup>1</sup> &nbsp; Elias Stengel-Eskin<sup>1</sup>
  <br>
  <sup>1</sup>The University of Texas at Austin &nbsp; <sup>2</sup>Johns Hopkins University
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.31619"><img alt="Paper on arXiv" src="https://img.shields.io/badge/Paper-arXiv%3A2612.31619-b31b1b"></a>
  <a href="https://gincolab.github.io/OpenTeam"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-4a9d6e"></a>
  <a href="https://huggingface.co/datasets/Melodramas/OPENTEAM"><img alt="Traces on Hugging Face" src="https://img.shields.io/badge/Traces-Hugging%20Face-f5b301"></a>
</p>

OpenTeam is a harness for decentralized teams of open-weight agents. It runs up to 128 agents on one task, all backed by a single model (Qwen3.8-27B in the paper). Each agent works in its own git clone of a shared repository, inside a sandboxed shell.

![The three issues OpenTeam addresses and its three components](assets/method.png)

The harness has three parts:

- **Two-dimensional agent scaling.** Agents work in parallel, and an agent that finishes or overflows hands its seat to a fresh agent, so every seat stays busy for the whole budget.
- **Context management.** An agent whose history fills its context window has stale reasoning and tool output trimmed, then the rest compacted into notes.
- **Multi-channel coordination.** The team coordinates through direct messages, a board of claimed work items, a shared knowledge store and git.

## Results

![Score over wall-clock time for teams of 1, 8, 32 and 128 agents](assets/results.png)

Score over wall-clock time for teams of 1, 8 and 32 Qwen3.8-27B agents, and 128 agents on pandoc. The dashed line is Claude Code with Claude Opus 5.5 as a single agent. On pandoc, the team of 128 agents passes 53.3% of the tests, against 35.2% for Opus 5.5.

## Traces

The full traces of the pandoc runs with 1, 8, 32 and 128 agents are on [Hugging Face](https://huggingface.co/datasets/Melodramas/OPENTEAM). Each run has the complete event log (model reasoning, tool calls, shell commands, messages), the team's shared records and the final repository.

```bash
hf download Melodramas/OPENTEAM --repo-type dataset --local-dir openteam-traces
```

## Layout

| Path | Contents |
|---|---|
| `src/glossogen/` | The agent runtime: runners, context management, the team harness (`team_workspace/`) and event logs. Forked from [GlossoGen](https://github.com/agencyenterprise/GlossoGen). |
| `skills/` | The skill packs agents load: team coordination, coding, proofs, documents, research and crafting. |
| `envs/syncode/` | The `env_bridge` team scenario and `experiments/env_bridge.py`, which runs teams on a bank of instances. |
| `envs/programbench/` | ProgramBench (pandoc, rumdl, cppcheck) in arm64 cleanroom images, graded by the official evaluator. |
| `envs/lean/` | Reproving a Lean 4 project (testing-lower-bounds). |
| `envs/kernel/` | GPU kernel optimization (GPT-2 from KernelBench level 4). |
| `envs/diligence/` | Legal due diligence from Harvey LAB. |
| `envs/browsecomp/` | BrowseComp-Plus deep research. |
| `envs/plancraft/` | PlanCraft. |
| `serving/` | SGLang serving scripts and patches for Qwen3.8-27B and DeepSeek-V4.1-Flash. |
| `baselines/` | Runners for Agensh, DeLM, Claude Code agent teams, mini-SWE-agent and Claude Code with Opus 5.5. |

Each environment's README covers its setup, data and grading.

## Install

Linux with Python 3.12 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --all-packages
```

Agent shells run in [bubblewrap](https://github.com/containers/bubblewrap). Set `SYNCODE_BWRAP` if `bwrap` is not at `/usr/bin/bwrap`. ProgramBench also needs Apptainer.

## Serve the model

```bash
GPUS=0,1,2,3 PORT=8100 HF_CACHE=/path/to/hf_cache bash serving/serve_qwen.sh
```

This starts one SGLang server with tensor parallelism 4. In the paper, teams of up to 32 agents share one such server, and the 128-agent run uses five behind a router. See [serving/README.md](serving/README.md).

## Run a team

Build a bank for the task first (see the environment's README), then:

```bash
export SELF_HOSTED_STREAMING=1
.venv/bin/python envs/syncode/experiments/env_bridge.py \
    --bank envs/programbench/banks/pb_cleanroom_v2 --instances jgm__pandoc.5caad90 --out runs/pandoc \
    --model Qwen/Qwen3.8-27B --api-base http://127.0.0.1:8100/v1 --arms t8 \
    --parallel 1 --seconds 21600 --tokens 1000000000000 --send-back-thinking \
    --max-model-len 262144 --max-output-tokens 32768 \
    --opening delm --handoffs-per-seat 10000 --handoff-min-seconds-left 300 \
    --execute
```

`--arms` takes `t1` to `t128` for a team of that size, `t1r` for a single agent that a fresh agent replaces whenever it finishes or overflows, and `t1x8` for eight agents that take turns on one seat. Results land in `runs/pandoc/`. Each episode writes its event log, every agent's commands, git snapshots of `main` and the final grade (`comparison.json`). Running the same command again resumes stopped episodes from their last checkpoint.

To run Claude instead, pass `--provider anthropic --api-base <Messages API base> --model <model or deployment> --effort high` with `ANTHROPIC_API_KEY` set (on Microsoft Foundry the base is `https://<resource>.services.ai.azure.com/anthropic`). The agents then trim and compact their histories as the self-hosted ones do; each trim also drops all earlier reasoning, because Anthropic signs every thinking block over the conversation before it.

Budgets and settings per task in the paper:

| Task | Bank | Budget (`--seconds`) | Other flags |
|---|---|---|---|
| pandoc, rumdl, cppcheck | `pb_cleanroom_v2` | 21600 | as above |
| Lean (TLB) | `lean_v1` | 21600 | as above |
| GPU kernel (GPT-2) | `kernel_pack_v1` | 21600 | as above |
| Due diligence (oil and gas) | `diligence_v1` | 7200 | as above |
| BrowseComp-Plus | `bcp100_browser` | 1800 | `--opening free --handoffs-per-seat 0` |
| PlanCraft | `test_small117` | 900 | `--opening free --handoffs-per-seat 0` |

Ablations from the paper:

| Flag | Effect |
|---|---|
| `--context-mode off` | no context management: an agent stops when its context is full |
| `--handoffs-per-seat 0` | no replacement: an agent that finishes or overflows is not replaced |
| `--coordination off` | no team coordination: each agent keeps the solo harness on the shared origin, with no board, messages or shared knowledge |
| `--messages off` | no direct messages |
| `--skill-mode off` | no skills |
| `--opening free` | no DeLM-style opening, which has the team split the work at the start |

## Baselines

See [baselines/README.md](baselines/README.md).

## Tests

```bash
.venv/bin/python -m pytest -n 16
```

Tests that need a GPU, a built cleanroom image or a Lean toolchain are skipped when those are missing.

## License

MIT. See [LICENSE](LICENSE). The runtime is forked from GlossoGen (MIT), and the environments wrap benchmarks under their own licenses.

## Citation

```bibtex
@misc{wang2026scalingscalingdownenabling,
  title         = {Scaling Up While Scaling Down: Enabling Coordination for Teams of Smaller Open-Weight Agents},
  author        = {Liaoyaqi Wang and Yang Shen and Lihe Li and Joydeep Biswas and Peter Stone and Elias Stengel-Eskin},
  year          = {2026},
  eprint        = {2612.31619},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2612.31619}
}
```
