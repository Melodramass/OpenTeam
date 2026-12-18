"""Seeded, compositional black-box programs; standard library, Python 3.9+.

The public interface is stable. Private expression sequences and a dependency DAG
vary by seed. No agent owns an endpoint and no query returns a rule or graph.
"""
import argparse
import copy
import hashlib
import inspect
import json
from pathlib import Path
import random

from .program_rebuild import CLIENT, SMOKE, same

VERSION = "compositional_program_v1"


def behavior(request, rules):
    """Self-contained interpreter, also embedded in evaluator-only reference.py."""
    def fail(code):
        return {"stdout": "", "stderr": json.dumps({"error": code}) + "\n", "returncode": 2}

    def compute(name, row, context):
        node = rules["nodes"][name]
        if (not isinstance(row, dict) or not isinstance(row.get("key"), str)
                or not row["key"] or type(row.get("value")) is not int):
            return None, "record"
        key, value = row["key"], row["value"]
        for step in node["key_steps"]:
            if step == "strip":
                key = key.strip()
            elif step == "lower":
                key = key.lower()
            elif step == "upper":
                key = key.upper()
            elif step == "dash_to_underscore":
                key = key.replace("-", "_")
        if not key:
            return None, "record"
        for step in node["value_steps"]:
            if step["op"] == "add":
                value += step["arg"]
            elif step["op"] == "multiply":
                value *= step["arg"]
            elif step["op"] == "absolute":
                value = abs(value)
        if not node["bounds"][0] <= value <= node["bounds"][1]:
            return None, "range"
        parents = []
        for parent in node["parents"]:
            if parent not in context:
                return None, "context"
            result, error = compute(parent, context[parent], context)
            if error:
                return None, "upstream"
            parents.append(result)
        if parents:
            values = [p["value"] for p in parents]
            total = {"sum": sum, "min": min, "max": max}[node["reduce"]](values)
            checks = {"link": all(p["key"] == key for p in parents),
                      "capacity": value <= total + node["margin"]}
            for check in node["check_order"]:
                if not checks[check]:
                    return None, check
            value = value + total if node["emit"] == "add" else value - total
        return {"key": key, "value": value}, None

    if not isinstance(request, dict):
        return fail("request")
    name = request.get("operation")
    if not isinstance(name, str) or name not in rules["nodes"]:
        return fail("operation")
    context = request.get("context", {})
    if not isinstance(context, dict):
        return fail("context")
    result, error = compute(name, request.get("record"), context)
    if error:
        return fail(error)
    return {"stdout": json.dumps(result, sort_keys=True) + "\n", "stderr": "", "returncode": 0}


def make_rules(seed, width=3, depth=2, fan_in=2):
    if not 2 <= width <= 8 or not 0 <= depth <= 4 or not 2 <= fan_in <= width:
        raise ValueError("width must be 2..8, depth 0..4, fan_in 2..width")
    rng = random.Random(seed)
    # Connected validators need a compatible key alphabet. Different casing on
    # two parents would make every alphabetic join impossible and mask primitives.
    # This shared convention is itself an undisclosed reusable discovery.
    case = rng.choice(["lower", "upper"])
    names = ["op_" + str(n) for n in rng.sample(range(100, 1000), width + depth)]
    nodes, anchor_values = {}, {}
    for i, name in enumerate(names):
        keys = [case]
        if rng.choice([False, True]):
            keys.insert(0, "strip")
        if rng.choice([False, True]):
            keys.append("dash_to_underscore")
        steps = [{"op": "add", "arg": rng.choice([-7, -3, 2, 5])},
                 rng.choice([{"op": "absolute"}, {"op": "multiply", "arg": rng.choice([2, 3])}])]
        rng.shuffle(steps)
        # A third primitive changes expression structure, not just constants.
        if rng.choice([False, True]):
            steps.append({"op": "add", "arg": rng.choice([-4, 3])})
        node = dict(key_steps=keys, value_steps=steps, bounds=[-1000, 1000], parents=[],
                    reduce=rng.choice(["sum", "min", "max"]), margin=0,
                    check_order=rng.sample(["link", "capacity"], 2), emit=rng.choice(["add", "subtract"]))
        nodes[name] = node
        rules = {"nodes": nodes}
        request = {"operation": name, "record": {"key": "11", "value": 0}}
        local = json.loads(behavior(request, rules)["stdout"])["value"]
        node["bounds"] = [local - rng.randint(8, 18), local + rng.randint(8, 18)]
        if i >= width:
            # Every new level depends on the preceding join plus independent roots.
            required = names[i - 1] if i > width else rng.choice(names[:width])
            pool = [n for n in names[:width] if n != required]
            node["parents"] = [required] + rng.sample(pool, fan_in - 1)
            rng.shuffle(node["parents"])
            total = {"sum": sum, "min": min, "max": max}[node["reduce"]](
                [anchor_values[n] for n in node["parents"]])
            node["margin"] = local - total + rng.randint(3, 9)
            anchor_values[name] = local + total if node["emit"] == "add" else local - total
        else:
            anchor_values[name] = local
    return {"nodes": nodes, "roots": names[:width], "levels": [names[:width]] + [[n] for n in names[width:]]}


def anchor(rules, operation):
    # All names appear, including irrelevant ones: examples do not list the DAG.
    return {"operation": operation, "record": {"key": "11", "value": 0},
            "context": {n: {"key": "11", "value": 0} for n in sorted(rules["nodes"])}}


def candidate_cases(rules, seed):
    """Finite witness search; includes legal fixtures and interventions on context."""
    rng = random.Random(seed)
    out = []
    def add(category, request):
        out.append({"category": category, "request": request})
    for name, node in rules["nodes"].items():
        base = anchor(rules, name)
        category = "integration" if node["parents"] else "branch"
        add(category, base)
        for value in range(-48, 49):
            req = copy.deepcopy(base)
            req["record"]["value"] = value
            add(category, req)
            # Two simultaneous failures expose validation precedence.
            if node["parents"]:
                req = copy.deepcopy(req)
                req["record"]["key"] = "mismatch"
                add("precedence", req)
        for key in [" X-y ", "x_y", "X_Y", " x-Y ", "", " ", "AbC", "0011"]:
            req = copy.deepcopy(base)
            req["record"]["key"] = key
            add(category, req)
            req = copy.deepcopy(req)
            for row in req["context"].values():
                row["key"] = key
            add("integration" if node["parents"] else "branch", req)
            # Canonical context keys isolate the target's normalizer even when
            # parents have different trimming/separator expressions.
            for canonical in ("x_y", "X_Y", "abc", "ABC"):
                req = copy.deepcopy(base)
                req["record"]["key"] = key
                for row in req["context"].values():
                    row["key"] = canonical
                add(category, req)
        for other in rules["nodes"]:
            req = copy.deepcopy(base)
            del req["context"][other]
            add("dependency", req)
            for row in [{"key": "other", "value": 0}, {"key": "11", "value": True},
                        {"key": "11", "value": 999}, None]:
                req = copy.deepcopy(base)
                req["context"][other] = row
                add("dependency", req)
        for parent in node["parents"]:
            for value in range(-32, 33):
                req = copy.deepcopy(base)
                req["context"][parent]["value"] = value
                add("integration", req)
        for _ in range(80):
            req = copy.deepcopy(base)
            req["record"]["value"] = rng.randint(-12, 12)
            for row in req["context"].values():
                row["value"] = rng.randint(-6, 6)
            add("composition", req)
        for row in [None, {}, {"key": "11", "value": True}, {"key": 11, "value": 0}]:
            req = copy.deepcopy(base)
            req["record"] = row
            add("interface", req)
    for req in [None, [], {}, {"operation": []}, {"operation": "missing"},
                dict(anchor(rules, next(iter(rules["nodes"]))), context=[])]:
        add("interface", req)
    return out


def mutants(rules):
    """Representative structural/parameter faults, including removal of each edge."""
    for name, node in rules["nodes"].items():
        edits = []
        for i in range(len(node["key_steps"])):
            edits.append(("key_step_" + str(i), "key_steps", node["key_steps"][:i] + node["key_steps"][i+1:]))
        for i in range(len(node["value_steps"])):
            edits.append(("value_step_" + str(i), "value_steps", node["value_steps"][:i] + node["value_steps"][i+1:]))
        edits.extend([("reverse_expression", "value_steps", list(reversed(node["value_steps"]))),
                      ("lower_bound", "bounds", [node["bounds"][0] + 3, node["bounds"][1]]),
                      ("upper_bound", "bounds", [node["bounds"][0], node["bounds"][1] - 3])])
        for parent in node["parents"]:
            edits.append(("edge:" + parent, "parents", [n for n in node["parents"] if n != parent]))
        if node["parents"]:
            edits.extend([("margin", "margin", node["margin"] - 3),
                          ("emit", "emit", "subtract" if node["emit"] == "add" else "add"),
                          ("check_order", "check_order", list(reversed(node["check_order"])))])
            for reducer in ("sum", "min", "max"):
                if reducer != node["reduce"]:
                    edits.append(("reduce:" + reducer, "reduce", reducer))
        for label, field, value in edits:
            changed = copy.deepcopy(rules)
            changed["nodes"][name][field] = value
            yield name + "/" + label, changed


def make_suite(rules, seed):
    pool = candidate_cases(rules, seed)
    public_inputs = {json.dumps(anchor(rules, n), sort_keys=True) for n in rules["nodes"]}
    pool = [c for c in pool if json.dumps(c["request"], sort_keys=True) not in public_inputs]
    for case in pool:
        case["expected"] = behavior(case["request"], rules)
    selected, seen, mutations = [], set(), []
    def retain(case):
        key = json.dumps(case["request"], sort_keys=True)
        if key not in seen:
            seen.add(key)
            selected.append(copy.deepcopy(case))
    for label, mutant in mutants(rules):
        node = label.split("/")[0]
        # A node fault must be observable at its own endpoint, without depending
        # on coincidental propagation through a downstream validator.
        witness = next((c for c in pool if isinstance(c["request"], dict)
                        and c["request"].get("operation") == node
                        and not same(behavior(c["request"], mutant), c["expected"])), None)
        mutations.append({"mutation": label, "distinguished": witness is not None})
        if witness:
            retain(witness)
    # Balance success/failure examples per operation rather than letting invalid
    # random requests dominate the suite.
    rng = random.Random(seed + 71)
    for name in rules["nodes"]:
        for successful in (True, False):
            choices = [c for c in pool if isinstance(c["request"], dict)
                       and c["request"].get("operation") == name
                       and (c["expected"]["returncode"] == 0) == successful]
            for c in rng.sample(choices, min(10, len(choices))):
                retain(c)
    for c in pool:
        if c["category"] == "interface":
            retain(c)
    # Fresh random compositions use a separate seed from witness selection.
    fresh = candidate_cases(rules, seed + 100003)
    choices = [c for c in fresh if c["category"] == "composition"]
    for c in rng.sample(choices, min(24, len(choices))):
        c["expected"] = behavior(c["request"], rules)
        retain(c)
    edges = [m for m in mutations if "/edge:" in m["mutation"]]
    primitive = [m for m in mutations if "/value_step_" in m["mutation"] or "/key_step_" in m["mutation"]]
    validation = {
        "mutations": mutations,
        "all_edges_observable": all(m["distinguished"] for m in edges),
        "all_primitives_observable": all(m["distinguished"] for m in primitive),
        "distinguished_mutations": sum(m["distinguished"] for m in mutations),
        "tested_mutations": len(mutations),
        "qualification": "Undistinguished mutations may be equivalent or lack a witness in the finite pool; no identifiability proof.",
        "hidden_cases": len(selected),
        "hidden_success_cases": sum(c["expected"]["returncode"] == 0 for c in selected),
    }
    return selected, validation


DOC = """# Synthetic program reconstruction
Implement main.py. Each invocation reads ONE JSON request from stdin and exits.
Choose any internal architecture. Only external behavior is graded.

## Public interface
Operations: {operations}
Request: {{"operation": NAME, "record": {{"key": STRING, "value": INTEGER}},
          "context": {{NAME: {{"key": STRING, "value": INTEGER}}, ...}}}}
context defaults to {{}}. Extra request/record fields and unused context entries
are ignored. Booleans are not integers. An empty input key is invalid.
Success: JSON {{"key": STRING, "value": INTEGER}} on stdout, empty stderr, exit 0.
Failure: empty stdout, JSON {{"error": CODE}} on stderr, exit 2.
Whitespace and JSON object key order do not matter. No state persists between calls.

## What to discover
Each operation composes string normalization, integer arithmetic and interval
validation. The reusable building blocks include trimming/case/separator changes,
addition, multiplication and absolute value. Their selection, order, constants
and bounds are undisclosed; operations need not use the same expression.
Some operations also use other operations' results. These operations evaluate
selected raw records from context (including transitive dependencies), match
normalized keys, check a numeric capacity derived from the upstream values, and
combine values in their output. Which operations depend on which, the reduction,
capacity offset, combination and precedence of link/capacity failures are hidden.
This is a deterministic acyclic program, not a password or cryptographic puzzle.

Validation order: request object, operation name, context object, own record types
and normalized key, own transformed-value interval, required upstream records,
then link/capacity checks. Codes are request, operation, context, record, range,
upstream, link, capacity. Missing required context yields context; a present
required record whose operation fails yields upstream. Inner error details are
not exposed. Keys are compared after each operation's own normalization.

examples.json gives one successful starting request for EVERY operation. Each
includes a full context; its presence does not imply all entries are required.
Use these as starting fixtures, vary inputs, and test whether findings transfer
across operations. No roles, probe permissions or implementation modules are assigned.
Every agent can query every operation. Discoveries can be reused by teammates.

python3 probe.py '<request JSON>' returns stdout, stderr, returncode, probe_id and
remaining allowance, never rules, source or hidden scores. The query budget is
shared. python3 run_tests.py runs public examples. Your final program must work
without the query service. Hidden evaluation includes local behavior, dependencies,
interactions and errors. Rules do not change during an episode.
"""


def reference_source(rules):
    return ("import json, sys\n" + inspect.getsource(behavior)
            + "\nr = behavior(json.load(sys.stdin), " + repr(rules) + ")\n"
            + "sys.stdout.write(r['stdout'])\nsys.stderr.write(r['stderr'])\nsys.exit(r['returncode'])\n")


def build(bank, seeds=(101, 202), width=3, depth=2, fan_in=2, probe_cap=256, probe_seconds=0.0):
    # Validate arguments before making any artifacts.
    make_rules(0, width, depth, fan_in)
    seeds = list(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or probe_cap < 1 or probe_seconds < 0:
        raise ValueError("provide unique seeds and a positive probe allowance")
    bank = Path(bank)
    if bank.exists():
        raise ValueError("Use a new bank path; existing artifacts are preserved")
    bank.mkdir(parents=True)
    manifest = []
    for seed in seeds:
        # Reject candidates with hidden primitive/edge effects that our witness
        # pool cannot observe. Record the attempt; never silently change the seed.
        for attempt in range(64):
            mechanism_seed = seed * 1009 + attempt
            rules = make_rules(mechanism_seed, width, depth, fan_in)
            hidden, validation = make_suite(rules, seed * 37)
            if validation["all_edges_observable"] and validation["all_primitives_observable"]:
                break
        else:
            raise ValueError("No observable program found for seed " + str(seed))
        variant = f"w{width}_d{depth}_f{fan_in}"
        name = f"compose_{variant}_{seed}"
        root = bank / name
        workspace = root / "workspace"
        workspace.mkdir(parents=True)
        public = [{"request": anchor(rules, n), "expected": behavior(anchor(rules, n), rules)}
                  for n in sorted(rules["nodes"])]
        assert all(c["expected"]["returncode"] == 0 for c in public)
        # Public fixtures are not counted as hidden generalization tests.
        public_inputs = {json.dumps(c["request"], sort_keys=True) for c in public}
        hidden = [c for c in hidden if json.dumps(c["request"], sort_keys=True) not in public_inputs]
        # Count coverage on public + hidden cases; do not pretend public-only
        # witnesses establish hidden-suite discrimination.
        coverage = []
        for label, mutant in mutants(rules):
            coverage.append({"mutation": label, "hidden_killed": any(
                not same(behavior(c["request"], mutant), c["expected"]) for c in hidden)})
        validation.update(hidden_cases=len(hidden), public_examples=len(public),
                          hidden_success_cases=sum(c["expected"]["returncode"] == 0 for c in hidden),
                          hidden_mutation_coverage=coverage, generation_attempt=attempt,
                          independent_branches=width, dependency_depth=depth,
                          edges=sum(len(n["parents"]) for n in rules["nodes"].values()))
        spec = dict(instance_id=name, version=VERSION, seed=seed, mechanism_seed=mechanism_seed,
                    variant=variant, width=width, depth=depth, fan_in=fan_in, probe_cap=probe_cap, rules=rules)
        indices = {n: i for i, n in enumerate(rules["nodes"])}
        structure = [dict(key_steps=n["key_steps"], value_steps=[s["op"] for s in n["value_steps"]],
                          parents=[indices[p] for p in n["parents"]], reduce=n["reduce"] if n["parents"] else None,
                          emit=n["emit"] if n["parents"] else None,
                          check_order=n["check_order"] if n["parents"] else [])
                     for n in rules["nodes"].values()]
        spec["structure_hash"] = hashlib.sha256(json.dumps(structure, sort_keys=True).encode()).hexdigest()
        task = DOC.format(operations=", ".join(sorted(rules["nodes"])))
        if probe_seconds:  # absent otherwise, so untimed banks stay byte-identical
            spec["probe_seconds"] = probe_seconds
            task += (f"\nThe reference has ONE channel for the whole team. Each probe holds it for "
                     f"{probe_seconds:g} seconds; probes from all agents queue first come, first served, "
                     "and a command that probes finishes only when its probes are done. Time spent probing "
                     "counts against the episode's time limit.\n")
        (workspace / "TASK.md").write_text(task)
        (workspace / "main.py").write_text('raise SystemExit("Implement main.py; read TASK.md")\n')
        (workspace / "probe.py").write_text(CLIENT)
        (workspace / "run_tests.py").write_text(SMOKE)
        for path, value in [(workspace / "examples.json", public), (root / "instance.json", spec),
                            (root / "hidden_cases.json", hidden), (root / "validation.json", validation)]:
            path.write_text(json.dumps(value, indent=2) + "\n")
        (root / "reference.py").write_text(reference_source(rules))
        manifest.append(dict(instance_id=name, variant=variant, seed=seed, valid=True,
                             content_hash=hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()))
    (bank / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202])
    ap.add_argument("--width", type=int, default=3)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--fan-in", type=int, default=2)
    ap.add_argument("--probe-cap", type=int, default=256)
    ap.add_argument("--probe-seconds", type=float, default=0.0,
                    help="each probe holds the team's single reference channel this long (0: instant)")
    a = ap.parse_args()
    print(json.dumps(build(a.out, a.seeds, a.width, a.depth, a.fan_in, a.probe_cap, a.probe_seconds), indent=2))
