"""PlanCraft (Dagan et al. 2024) as an env_bridge instance kind (plancraft_v1): one crafting task per instance.

Each instance is one PlanCraft example: a target item and a starting inventory. The repository holds TASK.md and
the `./plancraft` tool, which sends requests over the probe socket to this module's `behavior`, which forwards them
to the PlanCraft environment server (scripts/env_server.py, PLANCRAFT_ENV_URL, default http://127.0.0.1:8095). The
episode has ONE environment: every agent of the team acts on the same crafting table and inventory, so with a team
the actions of all agents interleave on one state, as in the multi-agent PlanCraft setting of Kim et al. 2025
(arXiv 2512.08296). The environment's state when the episode ends is graded: success when the target is in an
inventory slot, or when `impossible` was declared on an example that really is impossible. The repository is not
graded. Every request is a probe, so probes.jsonl keeps every action in order.

  python3 -m plancraft_task.task build --bank <dir> --data <plancraft package data dir> --split test.small \
      --ids TEST0487 TEST0123 [--max-steps 30]
  python3 -m plancraft_task.task grade <workspace> <instance_dir>    # needs the episode's process; see evaluate

The environment of an episode is the server session named after the instance and the episode's process id, so
`evaluate` reads it only from the process that ran the episode (env_bridge grades in that process).
"""

import argparse
import json
import os
import shutil
import urllib.error
import urllib.request
from pathlib import Path

VERSION = "plancraft_v1"
PROBE_CAP = 1_000_000  # tool calls are free and unlimited; the step limit is the environment's own
REQUEST_TIMEOUT_SECONDS = 60
DEFAULT_MAX_STEPS = 30  # PlanCraft's evaluator default

GRID = {
    0: "[0]",
    1: "[A1]",
    2: "[A2]",
    3: "[A3]",
    4: "[B1]",
    5: "[B2]",
    6: "[B3]",
    7: "[C1]",
    8: "[C2]",
    9: "[C3]",
}

# The crafting-table description and constraints follow PlanCraft's system prompt (plancraft.environment.prompts,
# MIT); the commands replace its one-action-per-reply format.
TASK = """# Task

You are crafting in Minecraft. Craft an item of type: {target}

## The crafting table

The crafting table is organized into a 3x3 grid. Each slot in the grid has a unique identifier:
    - Top row: [A1] [A2] [A3]
    - Middle row: [B1] [B2] [B3]
    - Bottom row: [C1] [C2] [C3]

The output of the crafting process is placed in a designated output slot labeled [0]. You cannot move or smelt
items directly into slot [0]. The remaining inventory slots (outside of the crafting grid) are used for storing
items. These slots are labeled as [I1] to [I36].

## Commands

    ./plancraft obs
        shows the target and the current inventory.
    ./plancraft act "move: from [I2] to [A1] with quantity 3"
        transfers a specific quantity of an item from one slot to another.
    ./plancraft act "smelt: from [I5] to [I6] with quantity 1"
        smelts an item in a furnace and moves the output to a specific slot.
    ./plancraft act "impossible: <reason>"
        stops the task, if it is certain that it is impossible with the given inventory.
    ./plancraft search ITEM
        lists recipes that craft ITEM (one valid grid placement per recipe).

Each `act` is one step, and the environment allows {max_steps} steps in all; `obs` and `search` are free.
Constraints:
   - You cannot move or smelt items into [0]
   - If an item is not in slot [0] then the recipe is incorrect
   - You need to move items from [0] to a free inventory slot to complete the crafting process

There is one crafting table and one inventory: every `act`, by anyone working on this task, changes them.

## Goal

The task is complete when an item of type {target} is in one of the slots [I1] to [I36]. If it cannot be crafted
from this inventory, `impossible` ends the task, and that counts only when it really is impossible. The
environment's state when the episode ends is graded; the repository is not.

## Start

{observation}
"""

CLIENT = '''#!/usr/bin/env python3
"""PlanCraft: ./plancraft obs | ./plancraft act "ACTION" | ./plancraft search ITEM"""
import json, os, socket, sys
USAGE = 'usage: ./plancraft obs | ./plancraft act "move: from [I2] to [A1] with quantity 1" | ./plancraft search ITEM\\n'
args = sys.argv[1:]
if not args or args[0] not in ("obs", "act", "search") or (args[0] != "obs" and len(args) < 2):
    sys.stderr.write(USAGE); sys.exit(2)
request = dict(kind=args[0])
if args[0] == "act":
    request["action"] = " ".join(args[1:])
elif args[0] == "search":
    request["item"] = " ".join(args[1:])
with socket.socket(socket.AF_UNIX) as s:
    s.connect(os.environ["SYNCODE_PROBE_SOCK"])
    s.sendall((json.dumps(dict(agent=os.environ.get("SYNCODE_AGENT", "agent_1"), request=request)) + "\\n").encode())
    resp = json.loads(s.makefile().readline())
if "stdout" not in resp:
    sys.stderr.write("unavailable: " + str(resp.get("error")) + "\\n"); sys.exit(125)
sys.stdout.write(resp["stdout"]); sys.stderr.write(resp["stderr"]); sys.exit(resp["returncode"])
'''


def slot_name(index):
    index = int(index)
    if index < 10:
        return GRID[index]
    return f"[I{index - 9}]"


def observation_text(target, slotted_inventory):
    """PlanCraft's text observation (plancraft.environment.env.target_and_inventory_to_text_obs) of a starting
    inventory, {slot index: {type, quantity}}."""
    lines = [f"Craft an item of type: {target}", "inventory:"]
    for slot, item in sorted(slotted_inventory.items(), key=lambda kv: int(kv[0])):
        if item["quantity"] > 0:
            lines.append(f" - {item['type']} {slot_name(slot)} quantity {item['quantity']}")
    return "\n".join(lines)


def build(bank, data, split, ids, max_steps, command_timeout):
    """Write one instance per PlanCraft example id (instance.json, the starting repository) and the bank's
    manifest.json. `data` is the plancraft package's data directory, holding <split>.json."""
    bank = Path(bank).resolve()
    examples = {e["id"]: e for e in json.loads((Path(data) / f"{split}.json").read_text())}
    missing = [i for i in ids if i not in examples]
    if missing:
        raise SystemExit(f"example ids not in {split}: {missing}")
    entries = []
    for example_id in ids:
        e = examples[example_id]
        inst = bank / example_id
        if inst.exists():
            shutil.rmtree(inst)
        workspace = inst / "workspace"
        workspace.mkdir(parents=True)
        (workspace / "TASK.md").write_text(
            TASK.format(
                target=e["target"],
                max_steps=max_steps,
                observation=observation_text(e["target"], e["slotted_inventory"]),
            )
        )
        tool = workspace / "plancraft"
        tool.write_text(CLIENT)
        tool.chmod(0o755)
        rules = dict(
            instance_id=example_id,
            split=split,
            example_id=example_id,
            max_steps=max_steps,
            target=e["target"],
            impossible=e["impossible"],
            complexity_split=e["complexity_split"],
            optimal_path_length=e["optimal_path_length"],
        )
        (inst / "instance.json").write_text(
            json.dumps(
                dict(
                    instance_id=example_id,
                    version=VERSION,
                    seed=0,
                    variant="plancraft",
                    probe_cap=PROBE_CAP,
                    probe_seconds=0.0,
                    probe_channel="per_agent",
                    command_timeout=command_timeout,
                    rules=rules,
                ),
                indent=1,
            )
        )
        entries.append(dict(instance_id=example_id, variant="plancraft", seed=0, valid=True))
    (bank / "manifest.json").write_text(json.dumps(entries, indent=1))
    return bank


def env_url():
    return os.environ.get("PLANCRAFT_ENV_URL", "http://127.0.0.1:8095").rstrip("/")


def post(path, body):
    """POST JSON to the environment server: (status, parsed body or None)."""
    request = urllib.request.Request(
        env_url() + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.load(e)
        except ValueError:
            return e.code, None


def session_of(rules):
    """The episode's environment: one per instance and episode process."""
    return f"{rules['instance_id']}:{os.getpid()}"


def open_session(rules):
    return post(
        "/open",
        dict(
            session=session_of(rules),
            split=rules["split"],
            example_id=rules["example_id"],
            max_steps=rules["max_steps"],
        ),
    )


def footer(status, target):
    """The step count and, once the environment stopped, why (without saying whether `impossible` was right)."""
    line = f"\n[steps used: {status['steps']} of {status['max_steps']}]"
    if status["done"]:
        if status["success"] and status["reason"] == "success":
            line += f"\nTask complete: an item of type {target} is in the inventory. The environment has stopped."
        elif status["reason"] == "max_steps_reached":
            line += "\nThe step limit is reached. The environment has stopped."
        else:
            line += "\nThe task was declared impossible. The environment has stopped."
    return line + "\n"


def behavior(request, rules):
    """Answer one probe: obs, act or search."""
    request = request or {}
    kind = request.get("kind")
    if kind == "search":
        item = str(request.get("item") or "").strip()
        if not item:
            return dict(stdout="", stderr="usage: ./plancraft search ITEM\n", returncode=2)
        status, body = post("/search", dict(item=item))
        if status != 200 or body is None:
            return dict(stdout="", stderr=f"search failed: HTTP {status}\n", returncode=1)
        return dict(stdout=body["text"].rstrip("\n") + "\n", stderr="", returncode=0)
    if kind not in ("obs", "act"):
        return dict(stdout="", stderr="unknown request\n", returncode=2)
    status, body = open_session(rules)
    if status != 200 or body is None:
        return dict(
            stdout="", stderr=f"environment unavailable: HTTP {status} {body}\n", returncode=1
        )
    if kind == "act":
        action = str(request.get("action") or "").strip()
        if not action:
            return dict(stdout="", stderr='usage: ./plancraft act "ACTION"\n', returncode=2)
        status, body = post("/act", dict(session=session_of(rules), action=action))
        if status != 200 or body is None:
            return dict(stdout="", stderr=f"act failed: HTTP {status} {body}\n", returncode=1)
        if body.get("already_done"):
            return dict(
                stdout="",
                stderr="The environment has stopped; no more actions.\n"
                + footer(body, rules["target"]),
                returncode=1,
                steps=body["steps"],
            )
    return dict(
        stdout=body["text"].rstrip("\n") + "\n" + footer(body, rules["target"]),
        stderr="",
        returncode=0,
        steps=body["steps"],
        done=body["done"],
    )


def evaluate(workspace, private, sandbox=True):
    """Grade the episode's environment: success when the target was crafted into the inventory, or `impossible` was
    declared on an impossible example. The workspace is not read."""
    _ = workspace, sandbox
    inst = json.loads((Path(private) / "instance.json").read_text())
    rules = inst["rules"]
    status, body = open_session(rules)
    if status == 200:
        status, body = post("/state", dict(session=session_of(rules)))
    if status != 200 or body is None:
        return dict(
            success=False,
            score=0.0,
            passed=0,
            total=1,
            category_scores={},
            error=f"environment unavailable: HTTP {status} {body}",
        )
    success = bool(body["success"])
    return dict(
        success=success,
        score=float(success),
        passed=int(success),
        total=1,
        category_scores={},
        steps=body["steps"],
        done=body["done"],
        reason=body["reason"],
        actions=len(body["actions"]),
        impossible=body["impossible"],
        complexity_split=rules["complexity_split"],
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--bank", required=True)
    b.add_argument("--data", required=True, help="the plancraft package's data directory")
    b.add_argument("--split", default="test.small")
    b.add_argument("--ids", nargs="+", required=True)
    b.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    b.add_argument("--command-timeout", type=int, default=60)
    g = sub.add_parser("grade")
    g.add_argument("workspace")
    g.add_argument("instance_dir")
    a = ap.parse_args()
    if a.cmd == "build":
        print(build(a.bank, a.data, a.split, a.ids, a.max_steps, a.command_timeout))
    else:
        print(json.dumps(evaluate(a.workspace, a.instance_dir), indent=1))
