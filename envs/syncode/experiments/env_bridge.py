"""Run teams on env_bridge instances from a bank; a dry run unless --execute.

Each selected arm (team size and harness variant) runs on each selected instance. The plan (model, bank,
code fingerprint, settings) is written to <out>/plan.json, and a rerun with the same plan resumes stopped
episodes from their last checkpoint. --shards N --shard-index K splits the jobs over N model servers.
--summarize merges the comparison.json files below --out without model calls.
"""

import argparse
import concurrent.futures
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The repository root. Its .venv needs every environment installed: `uv sync --all-packages`.
AC = Path(os.environ.get("OPENTEAM_ROOT") or ROOT.parents[1])
sys.path.insert(0, str(ROOT))
from syncode.episode_dirs import event_log, run_dirs  # noqa: E402
from syncode_scenarios.env_bridge.arm_progress import ArmProgress, open_arm_run  # noqa: E402
from syncode_scenarios.env_bridge.checkpoint_resume import (  # noqa: E402
    CHECKPOINT_PAUSE_ALLOWANCE_SECONDS,
    cut_run_at_checkpoint,
    read_checkpoint,
)

KNOBS_DEFAULT = ROOT / "syncode_scenarios/env_bridge/knobs_default.json"
MODEL = "Qwen/Qwen3.8-27B"
# Thinking mode with Qwen3.8's thinking-mode sampling: temperature 1.0 and top_p 0.95 here; top_k 20, min_p 0,
# presence_penalty 0 and repetition_penalty 1.0 are set as the server's defaults (serving/serve_sglang.sh).
# Without thinking, Qwen3.8 tends to repeat one command for the rest of an episode.
THINKING_BODY = (
    '{"chat_template_kwargs": {"enable_thinking": true}, "temperature": 1.0, "top_p": 0.95}'
)
ARMS = {}
HARNESS = {}
# tN: N agents on the team harness. Each works in a private git clone of one origin with a sandboxed shell;
# a team has message, board, knowledge and git channels, a single agent keeps knowledge and git.
for n in (1, 2, 4, 8, 16, 32, 64, 128):
    channels = ["message", "board", "knowledge", "git"] if n > 1 else ["knowledge", "git"]
    ARMS[f"t{n}"] = (n, "chat" if n > 1 else "none", "none")
    HARNESS[f"t{n}"] = dict(team_harness=True, team_channels=channels)
# t1r: one agent whose seat goes to a new agent at every finish() (effectively unlimited handoffs). The new
# agent starts from origin/main with an empty history.
ARMS["t1r"] = ARMS["t1"]
HARNESS["t1r"] = dict(HARNESS["t1"], handoffs_per_seat=10_000)
# t1x8: one seat run by eight agents one after another, matching t8's eight context windows in series. Each new
# agent (after finish() or a context overflow) keeps the seat's clone, /tmp and image changes, unpushed work
# included, and starts with an empty history; with --seat-seconds each agent gets its own time limit.
ARMS["t1x8"] = ARMS["t1"]
HARNESS["t1x8"] = dict(HARNESS["t1"], handoffs_per_seat=7, handoff_keeps_workspace=True)


def dump(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def fingerprint(bank):
    # An external program's reference is execute-only; its sha256 is part of instance.json.
    paths = [p for p in bank.rglob("*") if p.is_file() and p.parent.name != "reference"]
    for root in (
        ROOT / "syncode",
        ROOT / "syncode_scenarios",
        AC / "envs/programbench/programbench",
        AC / "envs/diligence/diligence",
        AC / "envs/browsecomp/browsecomp_plus",
        AC / "envs/plancraft/plancraft_task",
        AC / "envs/lean/leanproj",
        AC / "envs/kernel/kernelopt",
        AC / "src/glossogen",
    ):
        for pattern in ("*.py", "*.jinja"):
            paths.extend(root.rglob(pattern))
    paths.extend(p for p in (AC / "skills").rglob("*") if p.is_file())
    paths.append(Path(__file__))
    paths.append(KNOBS_DEFAULT)
    h = hashlib.sha256()
    for p in sorted(paths):
        if "__pycache__" not in p.parts:
            h.update(str(p.relative_to(AC) if p.is_relative_to(AC) else p).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def result(attempt):
    events = []
    for p in (event_log(d) for d in run_dirs(attempt)):
        if not p.exists():
            continue
        for line in p.read_text().splitlines():
            try:
                events.append(json.loads(line))
            except ValueError:
                pass  # a killed process may leave a partial final line
    resolved = [e for e in events if e.get("event_type") == "syncode_resolved"]
    req = [e for e in events if e.get("event_type") == "model_request_completed"]
    # The runner handles a reply that hit the output-token limit (it retries with a note), a request the
    # server rejected for its context length (it trims the history and retries) and a reply without a tool
    # call when SELF_HOSTED_TEXT_TURN_RETRIES is set (it resends the request); none is a failure.
    errors = [
        e
        for e in events
        if e.get("event_type") in ("agent_run_cycle_failed", "agent_crashed")
        and "token limit" not in (e.get("message") or "")
        and "context length" not in (e.get("message") or "")
        and e.get("error_type") != "TextTurnRetry"
    ]
    r = dict(
        success=None,
        grade=None,
        calls=len(req),
        prompt_tokens=sum(e.get("input_tokens", 0) for e in req),
        completion_tokens=sum(e.get("output_tokens", 0) for e in req),
        cache_read_input_tokens=sum(e.get("cache_read_input_tokens", 0) for e in req),
        messages_sent=sum(e.get("event_type") == "message_sent" for e in events),
        directory_reads=sum(
            e.get("event_type") == "program_file_op" and e.get("op") == "read" and e.get("ok")
            for e in events
        ),
        directory_writes=sum(
            e.get("event_type") == "program_file_op"
            and e.get("op") in ("create", "append")
            and e.get("ok")
            for e in events
        ),
        agent_failures=len(errors),
        infrastructure_error=bool(errors) or not resolved,
    )
    if resolved:
        last = resolved[-1]
        r.update(
            success=last["success"],
            grade=last["grade"],
            stop_reason=last["trigger"],
            probes_used=last["probes_used"],
            actions_used=last["actions_used"],
            error=last.get("error"),
        )
        r["infrastructure_error"] |= bool(last.get("error"))
    probes = []
    for p in (
        d / "syncode/probes.jsonl"
        for d in run_dirs(attempt)
        if (d / "syncode/probes.jsonl").exists()
    ):
        probes.extend(json.loads(line) for line in p.read_text().splitlines())
    seen = {}
    duplicates = cross = 0
    for p in probes:
        key = json.dumps(p.get("request"), sort_keys=True)
        if key in seen:
            duplicates += 1
            cross += p.get("agent") not in seen[key]
        seen.setdefault(key, set()).add(p.get("agent"))
    r.update(duplicate_probes=duplicates, cross_agent_duplicate_probes=cross)
    return r


def summarize(out):
    rows = [json.loads(p.read_text()) for p in sorted(out.rglob("comparison.json"))]
    summary = {}
    for arm in ARMS:
        rs = [r for r in rows if r["arm"] == arm]
        if not rs:
            continue
        valid = [r for r in rs if r["status"] == "completed"]
        summary[arm] = dict(
            episodes=len(rs),
            completed=len(valid),
            wall_capped=sum(r["status"] == "wall_capped" for r in rs),
            successes=sum(r["success"] is True for r in valid),
            infrastructure_errors=len(rs) - len(valid),
        )
        summary[arm]["stop_reasons"] = {
            reason: sum(r.get("stop_reason") == reason for r in valid)
            for reason in sorted({r.get("stop_reason", "unknown") for r in valid})
        }
        for key in (
            "score",
            "completion_tokens",
            "prompt_tokens",
            "probes_used",
            "duplicate_probes",
            "cross_agent_duplicate_probes",
            "messages_sent",
            "directory_reads",
            "directory_writes",
            "elapsed_seconds",
            "virtual_elapsed_seconds",
            "probe_wait_seconds",
        ):
            vals = [
                (r.get("grade") or {}).get("score") if key == "score" else r.get(key) for r in valid
            ]
            vals = [v for v in vals if v is not None]
            summary[arm]["mean_" + key] = sum(vals) / len(vals) if vals else None
        summary[arm]["hit_probe_cap"] = sum(
            r.get("probes_used") is not None
            and r.get("probe_cap") is not None
            and r["probes_used"] >= r["probe_cap"]
            for r in valid
        )
    dump(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
    return rows


def check_served_model(api_base: str, model: str, max_model_len: int) -> None:
    """Exit unless the OpenAI-compatible server serves ``model`` with ``max_model_len``."""
    request = urllib.request.Request(
        api_base.rstrip("/") + "/models", headers={"Authorization": "Bearer glossogen-local"}
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        served = {m["id"]: m for m in json.load(response)["data"]}
    if model not in served:
        raise SystemExit("Unexpected served model")
    if served[model].get("max_model_len") not in (None, max_model_len):
        raise SystemExit(
            f"Server context length {served[model]['max_model_len']} "
            f"!= --max-model-len {max_model_len}"
        )


def check_anthropic_model(api_base: str, model: str) -> None:
    """Exit unless the Messages API at ``api_base`` answers a short request to ``model``."""
    request = urllib.request.Request(
        api_base.rstrip("/") + "/v1/messages",
        data=json.dumps(
            {
                "model": model,
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "Reply with OK."}],
            }
        ).encode(),
        headers={
            "x-api-key": os.environ["ANTHROPIC_API_KEY"],
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            reply = json.load(response)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"{model} at {api_base}: HTTP {e.code} {e.read()[:300]!r}") from e
    stop = reply.get("stop_reason")
    print(f"Model check: {model} answered ({reply.get('model')}, {stop})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bank", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--provider",
        choices=("self-hosted", "anthropic"),
        default="self-hosted",
        help="self-hosted: an OpenAI-compatible server at --api-base (SGLang, vLLM). anthropic: "
        "the Messages API at --api-base (Microsoft Foundry: "
        "https://<resource>.services.ai.azure.com/anthropic), key from ANTHROPIC_API_KEY",
    )
    ap.add_argument("--api-base", default="http://localhost:8010/v1")
    ap.add_argument(
        "--model",
        default=MODEL,
        help="exact served model ID (with --provider anthropic, the model or deployment name); "
        "checked before launching",
    )
    ap.add_argument(
        "--effort",
        choices=("low", "medium", "high", "xhigh", "max"),
        default=None,
        help="--provider anthropic: output_config.effort of every request; unset = the model's "
        "default",
    )
    ap.add_argument("--instances", default="*")
    ap.add_argument("--arms", required=True, help=f"comma-separated, from: {', '.join(ARMS)}")
    ap.add_argument("--parallel", type=int, default=2)
    ap.add_argument("--seconds", type=int, default=900)
    ap.add_argument("--tokens", type=int, default=6_000_000)
    ap.add_argument(
        "--actions",
        type=int,
        default=None,
        help="team command limit; unset = none (knob team_action_limit None, team harness only)",
    )
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument(
        "--launch-window",
        type=int,
        default=5400,
        help="stop launching new episodes after this many seconds",
    )
    ap.add_argument(
        "--virtual-seconds",
        type=float,
        default=None,
        help="simulated time limit (runtime virtual clock); --seconds is then only the wall safety net",
    )
    ap.add_argument(
        "--deadline",
        type=float,
        default=None,
        help="epoch seconds by which every episode must end, its final grades included. With "
        "--virtual-seconds, wall limits shrink to fit and an episode stopped by a shrunk wall "
        "limit continues next time instead of being recorded. Without it the wall limit is the "
        "budget, so an episode that cannot get all of --seconds is not started",
    )
    ap.add_argument(
        "--grade-seconds",
        type=int,
        default=1800,
        help="wall seconds an episode may take after its round ends: the last command, its final "
        "grades and the snapshot grades still queued. Reserved before --deadline and added to "
        "the time the driver waits before it kills an episode",
    )
    ap.add_argument("--ac-python", default=str(AC / ".venv/bin/python"))
    ap.add_argument(
        "--skill-mode",
        choices=("index", "attach", "progressive", "inline", "off"),
        default="progressive",
        help="team-harness arms: skill index only, agents load skills themselves (index), index + skill "
        "attached to the first result it covers (attach), first use held back until read "
        "(progressive), every skill in the system prompt, or none",
    )
    ap.add_argument(
        "--send-back-thinking",
        action="store_true",
        help="send each agent's earlier reasoning back in later requests (Qwen3.8's default preserved "
        "thinking); off, only the latest reply's reasoning is seen",
    )
    ap.add_argument(
        "--max-output-tokens",
        type=int,
        default=32768,
        help="output cap of each model reply, reasoning included (Qwen3.8's own coding evals use 32768)",
    )
    ap.add_argument(
        "--max-model-len",
        type=int,
        default=131072,
        help="the server's context length (checked against /v1/models); history is trimmed above "
        "this minus two output caps",
    )
    ap.add_argument(
        "--wandb-project",
        default=None,
        help="track each episode live in this Weights & Biases project (key from WANDB_API_KEY or "
        "`wandb login`); tracking is not part of the plan, so it can change between allocations",
    )
    ap.add_argument("--wandb-entity", default=None)
    ap.add_argument(
        "--progress-wandb-project",
        default=None,
        help="one wandb run per arm in this project: episodes answered correctly against the arm's "
        "wall hours, summed over resubmitted jobs (arm_progress.py); independent of --wandb-project",
    )
    ap.add_argument(
        "--wandb-grade-workers",
        type=int,
        default=None,
        help="main snapshots graded at once for wandb, logged in snapshot order regardless "
        "(unset keeps the scenario's default)",
    )
    ap.add_argument(
        "--wandb-grade-interval",
        type=float,
        default=None,
        help="grade a main snapshot for wandb only this many simulated seconds (wall seconds without "
        "--virtual-seconds) after the last graded one (knob wandb_grade_interval_s; unset "
        "grades every snapshot)",
    )
    ap.add_argument(
        "--wandb-grade-min-commits",
        type=int,
        default=None,
        help="and only once this many commits reached main since the last graded snapshot "
        "(knob wandb_grade_min_commits)",
    )
    ap.add_argument(
        "--checkpoint-interval",
        type=float,
        default=None,
        help="without --virtual-seconds: wall seconds between checkpoints saved during the round, "
        "for resuming a stopped episode and branching ablations (knob "
        "checkpoint_interval_s; default 1800, 0 = only the end-of-round checkpoint)",
    )
    ap.add_argument(
        "--final-grade-workers",
        type=int,
        default=None,
        help="grades run at once when an episode ends (each clone's and the snapshot grades still "
        "queued for wandb; knob final_grade_workers); unset keeps the scenario's default",
    )
    ap.add_argument(
        "--concurrent-commands",
        action="store_true",
        help="with --virtual-seconds: run each command outside the virtual clock's one execution slot, "
        "so teammates whose events come earlier act while it runs (knob concurrent_commands)",
    )
    ap.add_argument(
        "--shared-time",
        action="store_true",
        help="with --virtual-seconds: put the team on one simulated clock whose replies are released "
        "in simulated order (knob virtual_time_per_agent=false). By default each agent keeps "
        "its own simulated time and is released as soon as its reply is back, without waiting for "
        "teammates' simulated turns; main snapshots are then stamped with the latest agent's time",
    )
    ap.add_argument(
        "--start-stagger",
        type=float,
        default=0.0,
        help="with --virtual-seconds and without --shared-time: seat k starts k times this many "
        "simulated seconds into the episode, after the seats before it got there (knob "
        "virtual_start_stagger_s; 0 = all at once)",
    )
    ap.add_argument(
        "--opening",
        choices=("free", "delm"),
        default="free",
        help="how a team splits the work at the start (knob opening): free, or DeLM's opening "
        "with a one-claim board queue",
    )
    ap.add_argument(
        "--coordination",
        choices=("on", "off"),
        default="on",
        help="off: the ablation without team coordination. Each agent keeps the solo harness (its own "
        "knowledge notes and git) on the shared origin: no message or board channel, knowledge and "
        "pushes private (knob team_records=private), no peer status, free opening, no stagger",
    )
    ap.add_argument(
        "--messages",
        choices=("on", "off"),
        default="on",
        help="off: the ablation without direct messages. The team harness keeps the board, knowledge, git, "
        "peer status and harness notices; agents get no send / wait_for_message tool and the prompt "
        "and skills do not mention messages",
    )
    ap.add_argument(
        "--no-peer-status",
        action="store_true",
        help="team harness without intents, wip mirrors and overlap notices (knob peer_status=false)",
    )
    ap.add_argument(
        "--team-push",
        choices=("all", "relevant", "files"),
        default=None,
        help="team harness: which teammates' pushes the digest in tool results shows (knob team_push): "
        "all, relevant (pushes, but other records only when they concern the agent), or files "
        "(pushes that change a file the agent pushed or has in its wip); unset keeps the scenario's "
        "default",
    )
    ap.add_argument(
        "--handoffs-per-seat",
        type=int,
        default=3,
        metavar="N",
        help="team harness with more than one agent: an agent's finish(note) gives its seat to a new "
        "agent with an empty history and the starting inputs (not the note), up to N new agents "
        "per seat; after that finish() parks the seat (knob handoffs_per_seat; default 3, "
        "0 = finish always parks). A solo arm gets new agents only as t1r",
    )
    ap.add_argument(
        "--seat-seconds",
        type=float,
        default=None,
        metavar="S",
        help="team harness, wall clock: each agent of a seat gets S seconds from when it takes the "
        "seat, which seconds_remaining counts down (knob seat_seconds); --seconds stays "
        "the episode's limit",
    )
    ap.add_argument(
        "--handoff-min-seconds-left",
        type=float,
        default=0.0,
        help="finish() gives the seat to a new agent only while at least this many seconds are left "
        "(knob handoff_min_seconds_left; 0 = no limit)",
    )
    ap.add_argument(
        "--thinking-budget",
        type=int,
        default=0,
        metavar="N",
        help="thinking tokens after which SGLang's strict-thinking grammar closes the reasoning and the "
        "reply goes on to its answer (custom_params.thinking_budget in every request; the server "
        "needs --enable-strict-thinking); 0 = no budget",
    )
    ap.add_argument(
        "--context-mode",
        choices=("trim", "compact", "trim_notes", "trim_compact", "truncate", "off"),
        default="trim_compact",
        help="what a self-hosted agent does when its history passes the context budget (knob "
        "compaction.mode): trim older reasoning, tool results and long tool-call arguments, or "
        "compact: write its own notes, after which older history is dropped, or trim_notes: "
        "write notes, then trim (tool calls and results stay), or trim_compact: trim, and "
        "compact once a trim leaves the history over the budget or the server rejects a "
        "request as too long, or off: no context "
        "management (knob compaction disabled), so an agent stops once the server rejects "
        "its history as too long three times in a row (with --handoffs-per-seat 0 nobody takes "
        "the seat over)",
    )
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    out, bank = a.out.resolve(), a.bank.resolve()
    self_hosted = a.provider == "self-hosted"
    if self_hosted and a.effort is not None:
        ap.error("--effort applies to --provider anthropic")
    if not self_hosted and not os.environ.get("ANTHROPIC_API_KEY"):
        ap.error("--provider anthropic needs ANTHROPIC_API_KEY")
    if not self_hosted and not a.send_back_thinking:
        ap.error("--provider anthropic sends reasoning back: add --send-back-thinking")
    if not self_hosted and a.context_mode == "truncate":
        ap.error("--context-mode truncate is self-hosted only")
    if a.effort is not None:
        os.environ["ANTHROPIC_EFFORT"] = a.effort  # inherited by every episode process
    extra_body = os.environ.get("SELF_HOSTED_EXTRA_BODY") or THINKING_BODY
    os.environ["SELF_HOSTED_EXTRA_BODY"] = extra_body  # inherited by every episode process
    if a.thinking_budget > 0:
        body = json.loads(extra_body)
        body["custom_params"] = {"thinking_budget": a.thinking_budget}
        extra_body = json.dumps(body)
        os.environ["SELF_HOSTED_EXTRA_BODY"] = extra_body
    if a.summarize:
        summarize(out)
        return
    arms = a.arms.split(",")
    if a.concurrent_commands and a.virtual_seconds is None:
        ap.error("--concurrent-commands needs --virtual-seconds")
    if a.shared_time and a.virtual_seconds is None:
        ap.error("--shared-time needs --virtual-seconds")
    if a.seat_seconds is not None and a.virtual_seconds is not None:
        ap.error("--seat-seconds counts wall seconds: drop it or --virtual-seconds")
    if a.checkpoint_interval and a.virtual_seconds is not None:
        ap.error("--checkpoint-interval is for wall-clock episodes: drop it or --virtual-seconds")
    per_agent_time = a.virtual_seconds is not None and not a.shared_time
    if a.messages == "off" and a.coordination == "off":
        ap.error("--coordination off already drops messages: drop --messages off")
    if a.coordination == "off" and (a.start_stagger or a.opening != "free"):
        ap.error(
            "--coordination off starts everyone at once with a free opening: drop --start-stagger/--opening"
        )
    if a.start_stagger and not per_agent_time:
        ap.error("--start-stagger needs --virtual-seconds without --shared-time")
    if set(arms) - ARMS.keys() or not 0 <= a.shard_index < a.shards or a.parallel < 1:
        ap.error("invalid arms/shard/parallel settings")
    selected = [
        r
        for r in json.loads((bank / "manifest.json").read_text())
        if Path(r["instance_id"]).match(a.instances)
    ]
    if not selected or not all(r["valid"] for r in selected):
        ap.error("selected tasks must be nonempty and mutation-validated")
    jobs = [
        dict(instance=r["instance_id"], variant=r["variant"], seed=r["seed"], arm=arm)
        for r in selected
        for arm in arms
    ][a.shard_index :: a.shards]
    # The server address and concurrency change between allocations; they are not part of the plan.
    plan = dict(
        model=a.model,
        fingerprint=fingerprint(bank),
        bank=str(bank),
        jobs=jobs,
        seconds=a.seconds,
        virtual_seconds=a.virtual_seconds,
        tokens=a.tokens,
        actions=a.actions,
        skill_mode=a.skill_mode,
        ac_python=a.ac_python,
        thinking=json.loads(extra_body)
        .get("chat_template_kwargs", {})
        .get("enable_thinking", False)
        if self_hosted
        else True,
        extra_body=json.loads(extra_body) if self_hosted else {},
        # Absent for self-hosted, so plans written before the flag still match on resume.
        **({} if self_hosted else {"provider": a.provider}),
        **({"effort": a.effort} if a.effort is not None else {}),
        output_limit=12000,
        max_output_tokens=a.max_output_tokens,
        shared_code_workspace=True,
        send_back_thinking=a.send_back_thinking,
        max_model_len=a.max_model_len,
        concurrent_commands=a.concurrent_commands,
        opening=a.opening,
        peer_status=not a.no_peer_status,
        handoffs_per_seat=a.handoffs_per_seat,
        **(
            {"handoff_min_seconds_left": a.handoff_min_seconds_left}
            if a.handoff_min_seconds_left
            else {}
        ),
        **({"seat_seconds": a.seat_seconds} if a.seat_seconds is not None else {}),
        **({"team_push": a.team_push} if a.team_push is not None else {}),
        **({"per_agent_time": True} if per_agent_time else {}),
        **({"start_stagger_s": a.start_stagger} if a.start_stagger else {}),
        **({"coordination": "off"} if a.coordination == "off" else {}),
        **({"messages": "off"} if a.messages == "off" else {}),
        context_mode=a.context_mode,
        **({"thinking_budget": a.thinking_budget} if a.thinking_budget > 0 else {}),
        context_budget=a.max_model_len - 2 * a.max_output_tokens,
        serialized_commands=not any(
            json.loads((bank / r["instance_id"] / "instance.json").read_text()).get(
                "probe_seconds", 0
            )
            > 0
            for r in selected
        ),
    )
    out.mkdir(parents=True, exist_ok=True)
    if (out / "plan.json").exists() and json.loads((out / "plan.json").read_text()) != plan:
        raise SystemExit("Code/bank/config changed; use a new output directory")
    dump(out / "plan.json", plan)
    print(f"Prepared {len(jobs)} episodes; execute={a.execute}", flush=True)
    if not a.execute:
        return
    if self_hosted:
        check_served_model(api_base=a.api_base, model=a.model, max_model_len=a.max_model_len)
    else:
        check_anthropic_model(api_base=a.api_base, model=a.model)
    deadline = time.monotonic() + a.launch_window
    progress = {}
    for arm in arms:
        arm_run = None
        if a.progress_wandb_project:
            arm_run = open_arm_run(
                project=a.progress_wandb_project,
                entity=a.wandb_entity,
                out=out,
                arm=arm,
                name_suffix="",
            )
        progress[arm] = ArmProgress(out=out, arm=arm, run=arm_run, now=time.monotonic)
        progress[arm].start_autosave(interval_s=60)
        progress[arm].record()

    def run(j):
        directory = out / f"{j['instance']}__{j['arm']}"
        directory.mkdir(exist_ok=True)
        if (directory / "comparison.json").exists():
            return
        # An episode stopped before its result continues from its last checkpoint (glossogen --resume)
        # instead of starting over. Under a virtual clock that is an allocation cut, marked by
        # allocation_truncated.json (earlier segments' markers are kept as allocation_truncated_<k>.json).
        # Without one, an attempt that left no comparison.json was stopped by a lost node, server or
        # allocation: a checkpoint saved during the round continues with the wall budget it had left, and
        # one saved when the round ended only grades (grade_only).
        resume_dir, resume = None, None
        previous = sorted((directory / "attempts").glob("*"), key=lambda p: int(p.name))[-1:]
        if previous and (
            (previous[0] / "allocation_truncated.json").exists() or a.virtual_seconds is None
        ):
            states = [d for d in run_dirs(previous[0]) if read_checkpoint(run_dir=d) is not None]
            if states:
                resume_dir = states[-1]
                resume = read_checkpoint(run_dir=resume_dir)
        grade_only = resume is not None and a.virtual_seconds is None and resume.phase == "end"
        budget = a.seconds  # wall seconds this segment needs
        if resume is not None and a.virtual_seconds is None:
            budget = 0
            if not grade_only:
                # The time limit does not count checkpoint stops (scenario._budget_elapsed).
                budget = max(0, int(a.seconds - (resume.wall_elapsed - resume.paused_seconds)))
        wall = budget
        if a.deadline is not None:
            wall = min(budget, int(a.deadline - time.time() - a.grade_seconds))
        # Without a virtual clock the wall limit is the budget the agents are told and the result is
        # measured at, so a segment starts only with all of the budget it has left.
        if a.virtual_seconds is None:
            short = wall < budget
        else:
            short = wall < 600
        if time.monotonic() >= deadline or short:
            print("DEFERRED", j, flush=True)
            return
        if resume_dir is not None:
            attempt = previous[0]
            if (attempt / "allocation_truncated.json").exists():
                segment = len(list(attempt.glob("allocation_truncated*.json")))
                (attempt / "allocation_truncated.json").rename(
                    attempt / f"allocation_truncated_{segment}.json"
                )
            else:
                segment = len(list(attempt.glob("config*.json")))  # one config file per segment
            if resume.phase == "mid":
                cut = cut_run_at_checkpoint(
                    run_dir=resume_dir, log_path=event_log(resume_dir), label=f"segment{segment}"
                )
                print("CUT", j, f"at {resume.wall_elapsed:.0f} s:", cut, flush=True)
        else:
            attempt = directory / "attempts" / str(time.time_ns())
            attempt.mkdir(parents=True)
            segment = 0
        n, protocol, skill = ARMS[j["arm"]]
        # A timed probe channel blocks its caller for probe_seconds plus queueing: let teammates'
        # commands run meanwhile and give one command room for several queued probes.
        instance = json.loads((bank / j["instance"] / "instance.json").read_text())
        timed = instance.get("probe_seconds", 0) > 0
        command_timeout = instance.get("command_timeout", 300 if timed else 60)
        config = json.loads(KNOBS_DEFAULT.read_text())
        config.update(
            instance_dir=str(bank / j["instance"]),
            syncode_root=str(ROOT),
            pool_agent_count=n,
            team_protocol=protocol,
            skill=skill,
            comms_enabled=protocol in ("chat", "chat_and_dir"),
            team_token_limit=a.tokens,
            team_action_limit=a.actions,
            shared_action_pool=True,
            # Without a virtual clock the whole budget: a resumed segment ends when the earlier
            # segments' wall seconds plus its own reach it (the scenario keeps the count).
            max_round_duration_seconds=wall if a.virtual_seconds is not None else a.seconds,
            agent_max_tokens=plan["max_output_tokens"],
            check_cap=0,
            round_time_budget_seconds=-1,
            # Team-harness agents work in their own clones, so their commands never take the team lock.
            serialize_commands=not timed
            and a.virtual_seconds is None
            and not HARNESS.get(j["arm"], {}).get("team_harness", False),
            virtual_clock=a.virtual_seconds is not None,
            virtual_round_seconds=a.virtual_seconds,
            command_timeout=command_timeout,
            output_limit=12000,
            send_back_thinking=plan["send_back_thinking"],
            compaction=(
                dict(enabled=False)
                if plan["context_mode"] == "off"
                else dict(
                    enabled=True,
                    token_threshold=plan["context_budget"],
                    mode=plan["context_mode"],
                    # Claude agents trim and compact locally too, as the self-hosted ones do.
                    **({"provider_native": False} if "provider" in plan else {}),
                )
            ),
            concurrent_commands=plan["concurrent_commands"],
            virtual_time_per_agent=plan.get("per_agent_time", False),
            virtual_start_stagger_s=plan.get("start_stagger_s", 0.0),
            **HARNESS.get(j["arm"], {}),
        )
        if a.wandb_project:
            config.update(
                wandb_project=a.wandb_project,
                wandb_entity=a.wandb_entity,
                wandb_group=out.name,
                wandb_name=f"{out.name}/{j['instance']}__{j['arm']}",
            )
            if a.wandb_grade_workers is not None:
                config.update(wandb_grade_workers=a.wandb_grade_workers)
            if a.wandb_grade_interval is not None:
                config.update(wandb_grade_interval_s=a.wandb_grade_interval)
            if a.wandb_grade_min_commits is not None:
                config.update(wandb_grade_min_commits=a.wandb_grade_min_commits)
        if a.final_grade_workers is not None:
            config.update(final_grade_workers=a.final_grade_workers)
        if config.get("team_harness") and a.virtual_seconds is None:
            interval = a.checkpoint_interval
            if interval is None:
                interval = 1800.0
            config.update(checkpoint_interval_s=interval, grade_only=grade_only)
        if (
            plan.get("opening", "free") != "free"
            and config.get("team_harness")
            and config["pool_agent_count"] > 1
        ):
            config["opening"] = plan["opening"]  # a solo agent has no one to split the work with
        if not plan.get("peer_status", True) and config.get("team_harness"):
            config["peer_status"] = False
        if (
            plan.get("handoffs_per_seat", 0)
            and config.get("team_harness")
            and config["pool_agent_count"] > 1
        ):
            config["handoffs_per_seat"] = plan["handoffs_per_seat"]
        if plan.get("seat_seconds") is not None and config.get("team_harness"):
            config["seat_seconds"] = plan["seat_seconds"]
        if plan.get("handoff_min_seconds_left") and config.get("team_harness"):
            config["handoff_min_seconds_left"] = plan["handoff_min_seconds_left"]
        if "team_push" in plan and config.get("team_harness"):
            config["team_push"] = plan["team_push"]
        if (
            plan.get("coordination", "on") == "off"
            and config.get("team_harness")
            and config["pool_agent_count"] > 1
        ):
            config.update(
                team_channels=["knowledge", "git"],
                team_records="private",
                peer_status=False,
                opening="free",
                team_protocol="none",
                comms_enabled=False,
            )
        if (
            plan.get("messages", "on") == "off"
            and config.get("team_harness")
            and config["pool_agent_count"] > 1
        ):
            config.update(
                team_channels=[c for c in config["team_channels"] if c != "message"],
                team_protocol="none",
                comms_enabled=False,
            )
        if config.get("team_harness") and "skill_mode" not in HARNESS.get(j["arm"], {}):
            config["skill_mode"] = a.skill_mode
        config_path = attempt / ("config.json" if segment == 0 else f"config_{segment}.json")
        dump(config_path, config)
        # The scenario and instance kinds are found through installed entry points, not PYTHONPATH.
        if self_hosted:
            env = dict(
                os.environ,
                SELF_HOSTED_BASE_URLS=json.dumps({a.model: a.api_base}),
                SELF_HOSTED_API_KEY="glossogen-local",
            )
        else:
            env = dict(os.environ, ANTHROPIC_BASE_URL=a.api_base)
        cmd = [
            a.ac_python,
            "-m",
            "glossogen",
            "run",
            "env_bridge",
            "--model",
            a.model,
            "--provider",
            a.provider,
            "--config",
            str(config_path),
            "--max-agent-turns",
            "2000",
        ]
        cmd += (
            ["--resume", str(resume_dir)]
            if resume_dir is not None
            else ["--runs-dir", str(attempt / "runs")]
        )
        dump(attempt / ("command.json" if segment == 0 else f"command_{segment}.json"), cmd)
        print("RESUME" if resume_dir is not None else "START", j, flush=True)
        started = time.monotonic()
        timed_out = False
        with (attempt / ("console.log" if segment == 0 else f"console_{segment}.log")).open(
            "w"
        ) as log:
            p = subprocess.Popen(
                cmd, cwd=AC, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                # Without a virtual clock, checkpoint stops lengthen the round past `wall`.
                pauses = CHECKPOINT_PAUSE_ALLOWANCE_SECONDS if a.virtual_seconds is None else 0
                rc = p.wait(timeout=wall + pauses + command_timeout + 180 + a.grade_seconds)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(p.pid, signal.SIGTERM)
                try:
                    rc = p.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    rc = p.wait()
        r = result(attempt)
        r.update(
            j,
            attempt=str(attempt),
            returncode=rc,
            outer_timeout=timed_out,
            probe_cap=json.loads((bank / j["instance"] / "instance.json").read_text())["probe_cap"],
            elapsed_seconds=time.monotonic() - started,
        )
        # A graded episode counts even if the process was killed while shutting down afterwards.
        graded = r["success"] is not None and not r["infrastructure_error"]
        r["status"] = "completed" if graded else "infrastructure_error"
        r["wall_limit_seconds"] = wall
        r["segments"] = segment + 1
        r["grade_only"] = grade_only
        if resume is not None:
            r["resumed_at_wall_seconds"] = resume.wall_elapsed
        for summary in (
            d / "syncode/result.json"
            for d in run_dirs(attempt)
            if (d / "syncode/result.json").exists()
        ):
            s = json.loads(summary.read_text())
            r.update(
                {
                    k: s.get(k)
                    for k in ("virtual_elapsed_seconds", "probe_wait_seconds", "probe_seconds")
                }
            )
        if graded and a.virtual_seconds is not None and r.get("stop_reason") == "round_timeout":
            # The wall safety net, not the simulated limit, ended it: no result at this budget.
            r["status"] = "wall_capped"
            if wall < a.seconds:
                dump(attempt / "allocation_truncated.json", r)
                print("TRUNCATED", j, flush=True)
                return
        r["arm_wall_hours"] = progress[j["arm"]].save_clock()
        dump(directory / "comparison.json", r)
        progress[j["arm"]].record()
        print("END", j, r["status"], r["success"], flush=True)

    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.parallel) as pool:
            list(pool.map(run, jobs))
    finally:
        for tracker in progress.values():
            tracker.close()
    summarize(out)


if __name__ == "__main__":
    main()
