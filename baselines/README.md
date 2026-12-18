# Baselines

These are the runners for the baselines in the paper. Every baseline uses the same Qwen3.8-27B server and the same ProgramBench cleanroom images and grader as OpenTeam. Each harness is kept as close to upstream as we could run it on one GPU node without Docker. Every change we made is listed below and recorded in the run's `run.json`.

| Directory | Baseline | Upstream |
|---|---|---|
| `agensh/` | Agensh, 8 workers | [microsoft/Agensh](https://github.com/microsoft/Agensh) at `2dae4e1` plus `patches/agensh.diff` |
| `delm/` | DeLM, 8 workers and an integrator | [yuzhenmao/DeLM](https://github.com/yuzhenmao/DeLM) at `6661761` plus `patches/delm.diff` |
| `cc_team/` | Claude Code agent teams, 8 agents | Claude Code 2.1.332 |
| `mini_swe/` | mini-SWE-agent, one agent | `mini-swe-agent` 2.4.6, `mini-extra programbench` |
| `cc_solo/` | Claude Code with Claude Opus 5.5, one agent | Claude Code 2.1.339 |

`proxy/qwen_proxy.py` stands between every harness and the model server. It accepts the OpenAI Responses, chat completions and Anthropic Messages APIs, forwards them as chat completions, and sets Qwen3.8's thinking-mode sampling (temperature 1.0, top-p 0.95, 32,768 output tokens) on every request. `grade.py` grades a final workspace, or each snapshot of one, with the ProgramBench evaluator in `envs/programbench`.

## Setup

1. Build the task's cleanroom image (`envs/programbench/cleanroom/build.sh`) and set `PB_CLEANROOM_WORK` to the directory that holds it.
2. Clone the upstream harnesses and apply our patches:

   ```bash
   git clone https://github.com/microsoft/Agensh baselines/upstream/agensh
   git -C baselines/upstream/agensh checkout 2dae4e1 && git -C baselines/upstream/agensh apply ../../patches/agensh.diff
   git clone https://github.com/yuzhenmao/DeLM baselines/upstream/delm
   git -C baselines/upstream/delm checkout 6661761 && git -C baselines/upstream/delm apply ../../patches/delm.diff
   ```

   The patches are small. In Agensh, the ACP bridge runs its child process as the same unprivileged user, because workers run in a bwrap sandbox. In DeLM, we add a copy of the four-worker prompt without the headcount (`prompts/prompts_nN.py`) and a base URL setting for a local model proxy.
3. Put the agent runtimes under `baselines/tools/`, or point `EXT_TOOLS` somewhere else. All of them are arm64 builds:

   | Path | Contents |
   |---|---|
   | `mysql/`, `gitea`, `mattermost/` | MySQL 8.4, Gitea 1.22.6, Mattermost 10.6 (Agensh) |
   | `node-v22.14.0-linux-arm64/`, `copilot-cli/` | Node.js and GitHub Copilot CLI 1.0.70 (Agensh workers) |
   | `gitea-mcp/`, `mm-mcp/` | gitea-mcp, and a venv with `mcp-server-mattermost` 0.5.1 |
   | `mini-router/` | Agensh's `mini-router`, built (`dist/main.js`) |
   | `jammy-gettext/envsubst` | `envsubst` from Ubuntu jammy (`gettext-base` 0.21-4ubuntu4) |
   | `delm-native/` | a standalone Python 3.12 with DeLM's runtime packages |
   | `claude-cli/` | Claude Code 2.1.280 from npm, DeLM's pinned version |
   | `claude-2.1.332/`, `claude-2.1.339/` | Claude Code binaries for `cc_team` and `cc_solo` |

4. Start the model server (`serving/serve_qwen.sh`).

## Team baselines

```bash
HARNESS=agensh UPSTREAM=http://127.0.0.1:8100/v1 OUT=runs/pandoc_agensh_t8 \
  PB_CLEANROOM_WORK=/path/to/pb_cleanroom TASK=pandoc HOURS=6 WORKERS=8 \
  bash baselines/run_team_baselines.sh
```

`HARNESS` is `agensh`, `delm` or `ccteam`. The script starts the proxy, runs the harness for `HOURS`, archives the final workspace and the harness's own state, and grades the result.

- **Agensh** (`agensh/`). Agensh's Docker Compose stack runs as plain processes (`stack.py`). Each worker runs in the task image with its own network namespace, and the only services it can reach are Gitea, Mattermost, the board and the egress proxy. Its team driver (`team_run.py`) runs unchanged except for the ProgramBench prepare step. Copilot uses the chat completions wire API with a 180k-token prompt budget (`harness_qwen.json`).
- **DeLM** (`delm/`). DeLM's runner runs on one node with Apptainer in place of Docker, and its board, worker program and records are unchanged. ProgramBench grades one submission per run, so we give the last `INTEGRATE_S` seconds (900 by default) to an integrator. The integrator is the same agent program. It sees every worker's final workspace read-only and assembles the single submission.
- **Claude Code agent teams** (`cc_team/`). A lead session spawns teammates with the Agent tool. Agent teams need an interactive terminal, so `cc_driver.py` runs Claude Code under a pty. Claude Code has no clock of its own. When the whole team has been idle for `IDLE_S` seconds and time remains, the lead gets one line with the minutes left.

## Single-agent baselines

- **mini-SWE-agent** (`mini_swe/run_miniswe.py`). This is upstream's ProgramBench agent and config with no step limit. Each command runs in our cleanroom image in place of `docker exec`. `qwen38.yaml` sets the model and sampling.
- **Claude Code with Opus 5.5** (`cc_solo/`). `run_cc_solo.py` runs ProgramBench. It uses ProgramBench's own mini-SWE-agent prompts (`PROMPTS_SOURCE.md`) and a `--network none` sandbox whose only exit is a CONNECT proxy to the Anthropic API. The clock stops while every login is blocked by a usage limit. `run_cc_task.py` runs the same agent on Lean, the kernel task, Due Diligence and BrowseComp-Plus. It uses the sandbox, repository layout and `TASK.md` of our own runs. `grade_cc_task.py` grades the Lean, kernel and Due Diligence runs with each environment's own grader.
