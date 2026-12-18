"""Build and validate a bank of instances.

python -m syncode.build --out BANK --grid "n=4,8,12;width=1,2,3;hidden=0,2" --seeds 1 2
Each instance directory holds:
  instance.json            private spec (never copied into a workspace)
  hidden_cases.json        private evaluator cases
  reference/               private reference solution
  workspace/               template workspace given to agents
  validation.json          Milestone-1 checks
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import shutil
import tempfile
from pathlib import Path

from . import primitives as P
from .evaluate import evaluate
from .task import (GENERATOR_VERSION, dev_cases, _jsonable, add_comm_facts, gen_inputs, generate, make_cases, placement,
                   render_workspace, run_oracle, save_instance, silent_team_success)


def build_one(out: Path, seed: int, cross_facts: int = 0, updates: int = 0, update_after: int = 6,
              max_silent: float | None = None, **knobs) -> dict:
    inst = generate(seed, **knobs)
    d = out / inst.instance_id
    d.mkdir(parents=True, exist_ok=True)
    rng_pub, rng_hid, rng_rel = random.Random(seed * 7 + 1), random.Random(seed * 7 + 2), random.Random(seed * 7 + 3)
    comm = None
    if cross_facts or updates:
        rng_comm = random.Random(seed * 7 + 4)
        pool = [gen_inputs(inst, rng_comm, "rich") for _ in range(16)]
        comm = add_comm_facts(inst, rng_comm, cross_facts, updates, update_after, pool)
    hidden = make_cases(inst, "hidden", rng_hid, per_comp=8, integ=16)
    public = make_cases(inst, "public", rng_pub, per_comp=2, integ=2)
    save_instance(inst, d / "instance.json")
    (d / "hidden_cases.json").write_text(json.dumps(hidden))
    (d / "dev_cases.json").write_text(json.dumps(dev_cases(inst)))
    render_workspace(inst, d / "workspace", public, d)
    val = validate(inst, d, hidden, public, rng_rel)
    val["comm_facts"] = comm
    if inst.track == "silo":
        val["silent_team_success"] = {k: silent_team_success(inst, placement(inst, k), hidden) for k in (2, 3, 4)}
        if max_silent is not None and val["silent_team_success"][knobs.get("agents", 3)] > max_silent:
            val["valid"] = False
            val["invalid_reason"] = f"a silent team of {knobs.get('agents', 3)} passes with p > {max_silent}"
    (d / "validation.json").write_text(json.dumps(val, indent=1))
    h = hashlib.sha256()
    for f in sorted((d / "workspace").rglob("*")):
        if f.is_file():
            h.update(f.read_bytes())
    h.update((d / "hidden_cases.json").read_bytes())
    return {"instance_id": inst.instance_id, "seed": seed, "knobs": inst.knobs, "stats": inst.stats,
            "valid": val["valid"], "content_hash": h.hexdigest()[:16], "generator": GENERATOR_VERSION,
            "comm_facts": comm, "silent_team_success": val.get("silent_team_success")}


def validate(inst, d: Path, hidden: dict, public: dict, rng) -> dict:
    v = {}
    with tempfile.TemporaryDirectory() as tmp:
        ref = Path(tmp) / "ref"
        shutil.copytree(d / "reference", ref)
        v["reference"] = evaluate(ref, d)
        stub = Path(tmp) / "stub"
        shutil.copytree(d / "workspace", stub)
        v["stub"] = evaluate(stub, d)
    v["public_counts"] = {"local": len(public["local"]), "integration": len(public["integration"])}
    # Every stub should keep at least one public example; invariance filtering can starve one.
    covered = {c["component"] for c in public["local"]}
    v["stubs_without_public_examples"] = sorted(c.name for c in inst.stubs() if c.name not in covered)
    # Relevance of every rule at the integration level, and of hidden rules in the hidden suite.
    rel = {}
    for c in inst.comps():
        for r, alts in P.RULE_CHOICES[c.kind].items():
            if c.kind == "parse_events" and r == "case" and c.refs.get("case_from"):
                continue
            n_alt, n_hit = 0, 0
            for alt in alts:
                if alt == c.rules[r]:
                    continue
                n_alt += 1
                for case in hidden["integration"]:
                    base = case["expected"]
                    if _jsonable(run_oracle(inst, case["inputs"], {(c.name, r): alt})[inst.output]) != base:
                        n_hit += 1
                        break
            rel[f"{c.name}.{r}"] = {"alternatives": n_alt, "exposed_end_to_end": n_hit, "hidden": r in c.hidden}
    v["rule_relevance"] = rel
    v["hidden_rules_fully_exposed"] = all(x["exposed_end_to_end"] == x["alternatives"] for x in rel.values() if x["hidden"])
    v["valid"] = bool(v["reference"]["success"] and not v["stub"]["success"])
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", default="n=8;width=2;hidden=2")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1])
    ap.add_argument("--agents", type=int, default=3)
    ap.add_argument("--prefill", type=int, default=1)
    ap.add_argument("--probe-cap", type=int, default=24)
    ap.add_argument("--track", choices=["open", "silo"], default="open")
    ap.add_argument("--cross", type=int, default=0, help="hidden-fact components probe-able only by a non-owner")
    ap.add_argument("--updates", type=int, default=0, help="mid-run requirement updates sent to a non-owner")
    ap.add_argument("--update-after", type=int, default=6, help="team env calls before an update is delivered")
    ap.add_argument("--max-silent", type=float, default=None,
                    help="mark invalid if a silent team of --agents passes with higher probability")
    a = ap.parse_args()
    grid = {k: [int(x) for x in vs.split(",")] for k, vs in (kv.split("=") for kv in a.grid.split(";"))}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for combo in itertools.product(*grid.values()):
        knobs = dict(zip(grid.keys(), combo))
        for s in a.seeds:
            seed = s * 1000 + sum(v * 10 ** i for i, v in enumerate(combo))
            try:
                row = build_one(out, seed, agents=a.agents, prefill=a.prefill, probe_cap=a.probe_cap, track=a.track,
                                cross_facts=a.cross, updates=a.updates, update_after=a.update_after,
                                max_silent=a.max_silent, **knobs)
            except ValueError as e:
                row = {"knobs": knobs, "seed": seed, "error": str(e)}
            print(json.dumps({k: row.get(k) for k in ("instance_id", "valid", "error", "comm_facts",
                                                      "silent_team_success")}))
            rows.append(row)
    (out / "manifest.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
