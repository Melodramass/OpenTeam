"""Seeded instance generation, case generation, and workspace rendering."""

from __future__ import annotations

import itertools
import json
import random
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import primitives as P

GENERATOR_VERSION = "records_v0.2"
TENANTS = ["acme", "globex", "initech", "umbrella", "hooli", "stark", "wayne"]
DIGIT_TENANTS = ["101", "202", "303", "404", "505", "606", "707"]
"""Tenant names with no letters: case normalisation cannot change them, so silo public examples built from
them reveal nothing about the tenant-case convention."""
CURRENCIES = ["USD", "EUR", "GBP", "CAD"]
UNKNOWN_CUR = ["JPY", "CHF"]


@dataclass
class Component:
    name: str
    kind: str
    inputs: list  # upstream component names, or "input:<source>"
    rules: dict
    params: dict
    branch: str  # "b1".."b4", "post", "aux"
    prefilled: bool = False
    hidden: list = field(default_factory=list)  # rule names that are undocumented
    refs: dict = field(default_factory=dict)
    cross: list = field(default_factory=list)  # hidden rules whose probe right goes to a non-owner (silo)
    initial: dict = field(default_factory=dict)  # rule -> value stated at reset, before a mid-run update


@dataclass
class Instance:
    instance_id: str
    seed: int
    knobs: dict
    components: list  # [Component as dict]
    sources: list
    output: str
    probe_cap: int
    stats: dict = field(default_factory=dict)
    assignment: dict = field(default_factory=dict)  # agent -> [component]
    track: str = "open"  # "open": every agent sees every contract; "silo": contracts are private to holders
    updates: list = field(default_factory=list)  # [{component, rule, old, new, after_env_calls}]

    def case_source(self):
        """Name of the parser whose tenant-case convention other components follow, or None."""
        for c in self.comps():
            if c.refs.get("case_from"):
                return c.refs["case_from"]
        return None

    def comp(self, name) -> Component:
        for c in self.components:
            if c["name"] == name:
                return Component(**c)
        raise KeyError(name)

    def comps(self):
        return [Component(**c) for c in self.components]

    def stubs(self):
        return [c for c in self.comps() if not c.prefilled]


# --------------------------------------------------------------------------- generation
def generate(seed: int, n: int = 8, width: int = 2, hidden: int = 2, prefill: int = 1,
             agents: int = 3, partition: str = "branch", probe_cap: int = 24, track: str = "open") -> Instance:
    rng = random.Random(seed)
    base = width + (1 if width > 1 else 0) + 2
    if n < base:
        raise ValueError(f"infeasible: n={n} < {base} required for width={width}")
    chains = {f"b{i + 1}": [] for i in range(width)}
    if width > 1:
        chains["post"] = []
    aux = set()
    remaining = n - base
    tries = 0
    while remaining > 0:
        tries += 1
        if tries > 1000:
            raise ValueError(f"infeasible: cannot place {remaining} more transforms")
        kind = rng.choice(P.TRANSFORMS)
        need_aux = {"policy_filter": "policy", "convert": "rates"}.get(kind)
        cost = 1 + (1 if need_aux and need_aux not in aux else 0)
        if cost > remaining:
            continue
        slot = rng.choice([k for k in chains if kind not in chains[k]] or [None])
        if slot is None:
            continue
        chains[slot].append(kind)
        if need_aux:
            aux.add(need_aux)
        remaining -= cost

    case = rng.choice(["upper", "lower"])
    comps: list[Component] = []
    counter = itertools.count(1)

    def mk(kind, inputs, branch, **refs):
        rules = {r: rng.choice(v) for r, v in P.RULE_CHOICES[kind].items()}
        params = P.sample_params(kind, rng)
        name = f"{kind}_{next(counter)}" if kind not in ("aggregate", "format", "merge") else kind
        c = Component(name=name, kind=kind, inputs=inputs, rules=rules, params=params, branch=branch, refs=refs)
        comps.append(c)
        return c

    first_parser = None
    aux_comp = {}
    if "policy" in aux:
        aux_comp["policy"] = mk("parse_policy", ["input:policy"], "aux")
    if "rates" in aux:
        aux_comp["rates"] = mk("parse_rates", ["input:rates"], "aux")
    tails = []
    for i in range(width):
        b = f"b{i + 1}"
        p = mk("parse_events", [f"input:events_{i + 1}"], b)
        p.rules["case"] = case
        if first_parser is None:
            first_parser = p
        else:
            p.refs["case_from"] = first_parser.name
        prev = p
        for kind in chains[b]:
            prev = _chain(mk, kind, prev, b, aux_comp)
        tails.append(prev)
    if width > 1:
        prev = mk("merge", [t.name for t in tails], "post")
        for kind in chains["post"]:
            prev = _chain(mk, kind, prev, "post", aux_comp)
    else:
        prev = tails[0]
    agg = mk("aggregate", [prev.name], "post")
    fmt = mk("format", [agg.name], "post")
    if "policy" in aux:
        pol = aux_comp["policy"]
        pol.params["case"] = case
        pol.refs["case_from"] = first_parser.name
    # Names: make them unique and readable.
    names = [c.name for c in comps]
    assert len(set(names)) == len(names), names

    # Prefilled components: prefer leaves (existing code to integrate with). In the silo track a prefilled
    # tenant parser would publish the case convention in shared code, so those are never prefilled there.
    order = sorted(comps, key=lambda c: (c.kind not in ("parse_rates", "parse_policy", "parse_events"), rng.random()))
    if track == "silo":
        order = [c for c in order if c.kind not in ("parse_events", "parse_policy")]
    for c in order[:prefill]:
        c.prefilled = True
    # Hidden facts on stub components.
    cands = []
    for c in comps:
        if c.prefilled:
            continue
        for r in P.RULE_CHOICES[c.kind]:
            if c.kind == "parse_events" and r == "case" and c.refs.get("case_from"):
                continue
            cands.append((c.name, r))
    rng.shuffle(cands)
    for cname, r in cands[:hidden]:
        next(c for c in comps if c.name == cname).hidden.append(r)

    inst = Instance(
        instance_id=f"rec_n{n}_w{width}_h{hidden}_s{seed}" + ("_silo" if track == "silo" else ""),
        seed=seed,
        knobs=dict(n=n, width=width, hidden=hidden, prefill=prefill, agents=agents, partition=partition, track=track),
        components=[asdict(c) for c in comps],
        sources=[f"events_{i + 1}" for i in range(width)] + sorted(aux),
        output=fmt.name,
        probe_cap=probe_cap,
        track=track,
    )
    inst.assignment = assign(inst, agents, partition)
    inst.stats = graph_stats(inst)
    return inst


def _chain(mk, kind, prev, branch, aux_comp):
    if kind == "policy_filter":
        return mk(kind, [prev.name, aux_comp["policy"].name], branch, policy=aux_comp["policy"].name)
    if kind == "convert":
        return mk(kind, [prev.name, aux_comp["rates"].name], branch, rates=aux_comp["rates"].name)
    return mk(kind, [prev.name], branch)


def assign(inst: Instance, agents: int, partition: str) -> dict:
    stubs = [c for c in inst.comps() if not c.prefilled]
    names = [f"agent_{i + 1}" for i in range(agents)]
    out = {a: [] for a in names}
    if partition == "round_robin":
        for i, c in enumerate(stubs):
            out[names[i % agents]].append(c.name)
        return out
    if partition == "staged_investigation":
        # agent_1 investigates stream b1. Later streams go round robin starting at agent_2, so most of them
        # belong to members who did not investigate b1. The post-merge stubs go to the members other than
        # agent_1: documented work while b1 is being investigated.
        stub_names = {c.name for c in stubs}
        streams = sorted({c.branch for c in inst.comps() if c.branch != "post"}, key=lambda b: int(b[1:]))
        order = names[1:] + names[:1]
        for i, b in enumerate(streams):
            owner = names[0] if i == 0 else order[(i - 1) % len(order)]
            out[owner].extend(c.name for c in inst.comps() if c.branch == b and c.name in stub_names)
        helpers = names[1:] or names
        for i, c in enumerate([c for c in stubs if c.branch == "post"]):
            out[helpers[i % len(helpers)]].append(c.name)
        return out
    # "branch": keep each branch together, then balance greedily by size.
    groups = {}
    for c in stubs:
        groups.setdefault(c.branch, []).append(c.name)
    for g in sorted(groups.values(), key=len, reverse=True):
        tgt = min(names, key=lambda a: len(out[a]))
        out[tgt].extend(g)
    # Rebalance if one agent ends up with nothing while another has >2.
    for a in names:
        if not out[a]:
            donor = max(names, key=lambda x: len(out[x]))
            if len(out[donor]) > 1:
                out[a].append(out[donor].pop())
    return out


def graph_stats(inst: Instance) -> dict:
    comps = inst.comps()
    names = [c.name for c in comps]
    edges = [(u, c.name) for c in comps for u in c.inputs if not u.startswith("input:")]
    succ = {n: [v for u, v in edges if u == n] for n in names}
    reach = {}

    def r(n):
        if n not in reach:
            reach[n] = set(succ[n]) | set().union(*[r(v) for v in succ[n]]) if succ[n] else set()
        return reach[n]

    for n in names:
        r(n)
    comparable = lambda a, b: b in reach[a] or a in reach[b]
    width = 1
    for k in range(2, len(names) + 1):
        if any(all(not comparable(a, b) for a, b in itertools.combinations(s, 2)) for s in itertools.combinations(names, k)):
            width = k
        else:
            break
    depth = {}

    def d(n):
        if n not in depth:
            preds = [u for u, v in edges if v == n]
            depth[n] = 1 + max((d(u) for u in preds), default=0)
        return depth[n]

    owner = {c: a for a, cs in inst.assignment.items() for c in cs}
    crossing = sum(1 for u, v in edges if owner.get(u) and owner.get(v) and owner[u] != owner[v])
    return dict(
        nodes=len(names), edges=len(edges), width=width, depth=max(d(n) for n in names),
        max_fanin=max(sum(1 for _, v in edges if v == n) for n in names),
        max_fanout=max(len(succ[n]) for n in names),
        stubs=sum(1 for c in comps if not c.prefilled),
        hidden_facts=sum(len(c.hidden) for c in comps),
        rules=sum(len(c.rules) for c in comps),
        crossing_edges_between_owned=crossing,
    )


# --------------------------------------------------------------------------- communication structure (silo)
def add_comm_facts(inst: Instance, rng: random.Random, cross_facts: int, updates: int, update_after: int,
                   pool: list) -> dict:
    """Pick mid-run requirement updates and cross-agent probe facts among rules that change the program output
    on ``pool`` (a list of raw inputs). Mutates ``inst``; returns what was requested and what was realised."""
    def exposed(ov):
        return any(_jsonable(run_oracle(inst, x, ov)[inst.output]) != _jsonable(run_oracle(inst, x)[inst.output])
                   for x in pool)

    comps = {c["name"]: c for c in inst.components}
    src = inst.case_source()
    # Updates: a stated rule on a stub, changed to an alternative the hidden tests can see.
    cands = []
    for c in inst.comps():
        if c.prefilled:
            continue
        for r, alts in P.RULE_CHOICES[c.kind].items():
            if r in c.hidden or (c.kind == "parse_events" and r == "case"):
                continue
            cands += [(c.name, r, alt) for alt in alts if alt != c.rules[r]]
    rng.shuffle(cands)
    used = set()
    for name, r, new in cands:
        if len(inst.updates) >= updates:
            break
        if name in used or not exposed({(name, r): new}):
            continue
        d = comps[name]
        d["initial"][r] = d["rules"][r]
        d["rules"][r] = new
        inst.updates.append(dict(component=name, rule=r, old=d["initial"][r], new=new, after_env_calls=update_after))
        used.add(name)
    # Cross facts: components whose hidden rules can only be probed by an agent that does not own them.
    hid = [c for c in inst.comps() if c.hidden and c.name not in used]
    rng.shuffle(hid)
    n_cross = 0
    for c in hid:
        if n_cross >= cross_facts:
            break
        if all(any(exposed({(c.name, r): alt}) for alt in P.RULE_CHOICES[c.kind][r] if alt != c.rules[r])
               for r in c.hidden):
            comps[c.name]["cross"] = list(c.hidden)
            n_cross += 1
    return dict(updates_requested=updates, updates=len(inst.updates), cross_requested=cross_facts, cross=n_cross,
                case_source=src)


def placement(inst: Instance, team_size: int, partition: str | None = None) -> dict:
    """Who owns, holds, may probe, and receives what, for a team of ``team_size``. Deterministic.

    owner: stub component -> agent. holds: agent -> components whose full contract it sees (open: all).
    probe_rights: component -> agent allowed to probe it (open: None, anyone). recipients: update index -> agent.
    """
    agents = [f"agent_{i + 1}" for i in range(team_size)]
    assignment = assign(inst, team_size, partition or inst.knobs.get("partition", "branch"))
    owner = {c: a for a, cs in assignment.items() for c in cs}
    nxt = lambda a: agents[(agents.index(a) + 1) % len(agents)]
    prefilled = [c.name for c in inst.comps() if c.prefilled]
    silo = inst.track == "silo"
    holds = {a: (sorted(assignment[a]) + prefilled) if silo else [c.name for c in inst.comps()] for a in agents}
    rights = {}
    for c in inst.comps():
        if c.hidden:
            rights[c.name] = (nxt(owner[c.name]) if c.cross else owner[c.name]) if silo else None
    recipients = {i: nxt(owner[u["component"]]) for i, u in enumerate(inst.updates)}
    return dict(agents=agents, assignment=assignment, owner=owner, holds=holds, probe_rights=rights,
                recipients=recipients)


def silent_team_success(inst: Instance, pl: dict, hidden_cases: dict) -> float:
    """Probability that a team which never exchanges information passes the hidden integration suite, if every
    agent guesses uniformly what it cannot know: a cross fact it may not probe, the tenant-case convention when
    it does not hold the source contract, and an update sent to another agent (the owner keeps the old rule)."""
    unknown = []  # list of (comp, rule, alternatives the agent picks from uniformly)
    fixed = {}
    for c in inst.comps():
        for r in c.cross:
            if pl["probe_rights"].get(c.name) != pl["owner"].get(c.name):
                unknown.append((c.name, r, P.RULE_CHOICES[c.kind][r]))
    for i, u in enumerate(inst.updates):
        if pl["recipients"][i] != pl["owner"][u["component"]]:
            fixed[(u["component"], u["rule"])] = u["old"]
    src = inst.case_source()
    if inst.track == "silo" and src:
        src_holders = {a for a, cs in pl["holds"].items() if src in cs}
        for c in inst.comps():
            if c.refs.get("case_from") == src and not c.prefilled and pl["owner"].get(c.name) not in src_holders:
                key = (c.name, "case") if c.kind == "parse_events" else (c.name, "policy_case")
                unknown.append((*key, ["upper", "lower"]))
    combos = list(itertools.product(*[alts for _, _, alts in unknown])) or [()]
    ok = 0
    for combo in combos:
        ov = dict(fixed)
        for (name, r, _), v in zip(unknown, combo):
            ov[(name, r)] = v
        passed = all(_jsonable(_run_with(inst, case["inputs"], ov)[inst.output]) == case["expected"]
                     for case in hidden_cases["integration"])
        ok += passed
    return ok / len(combos)


def _run_with(inst: Instance, inputs: dict, ov: dict) -> dict:
    """run_oracle with per-component overrides that do not propagate (a consumer's own case guess)."""
    vals = {}
    for c in inst.comps():
        rules, params = dict(c.rules), dict(c.params)
        for (cn, r), v in ov.items():
            if cn != c.name:
                continue
            if r == "policy_case":
                params["case"] = v
            else:
                rules[r] = v
        args = [inputs[s[6:]] if s.startswith("input:") else vals[s] for s in c.inputs]
        vals[c.name] = P.oracle(c.kind, rules, params, *args)
    return vals


# --------------------------------------------------------------------------- evaluation of the spec
def run_oracle(inst: Instance, inputs: dict, override: dict | None = None) -> dict:
    """Evaluate every component; ``override`` maps (comp, rule) -> value for counterfactuals."""
    vals = {}
    for c in inst.comps():
        rules = dict(c.rules)
        params = dict(c.params)
        if override:
            for (cn, r), v in override.items():
                if cn == c.name:
                    rules[r] = v
                # case convention propagates through refs (policy and other parsers)
                if r == "case" and c.refs.get("case_from") == cn:
                    if c.kind == "parse_policy":
                        params["case"] = v
                    else:
                        rules["case"] = v
        args = [inputs[s[6:]] if s.startswith("input:") else vals[s] for s in c.inputs]
        vals[c.name] = P.oracle(c.kind, rules, params, *args)
    return vals


def component_args(inst: Instance, name: str, vals: dict, inputs: dict) -> list:
    c = inst.comp(name)
    return [inputs[s[6:]] if s.startswith("input:") else vals[s] for s in c.inputs]


def _jsonable(x):
    return json.loads(json.dumps(x))


# --------------------------------------------------------------------------- input generation
def gen_inputs(inst: Instance, rng: random.Random, size: str = "rich", digits: bool = False) -> dict:
    comps = inst.comps()
    small = size == "small"
    tenants = rng.sample(DIGIT_TENANTS if digits else TENANTS, 3 if small else 5)
    windows = [c.params for c in comps if c.kind == "window"]
    pivots = [w["lo"] for w in windows] + [w["hi"] for w in windows]
    cutoffs = {t: rng.choice(pivots or [20]) + rng.randint(-2, 2) for t in tenants}
    lines = {}

    def ts_val():
        r = rng.random()
        if r < 0.45:
            pool = list(cutoffs.values()) + pivots
            return rng.choice(pool) + rng.choice([-1, 0, 0, 1])
        return rng.randint(0, 100)

    def tcase(t):
        return rng.choice([t, t.upper(), t.capitalize()]) if not small else rng.choice([t, t.capitalize()])

    ids = [f"{p}{rng.randint(1, 99)}" for p in ["e", "e", "r", "tst", "TST", "dbg", "x", "tmp"]]
    for c in comps:
        if c.kind != "parse_events":
            continue
        src = c.inputs[0][6:]
        order, delim = c.params["order"], c.params["delim"]
        out = []
        nrec = rng.randint(4, 6) if small else rng.randint(9, 16)
        recs = []
        for _ in range(nrec):
            if recs and rng.random() < 0.3:  # duplicate identity
                b = dict(rng.choice(recs))
                if rng.random() < 0.3:
                    b["tenant"] = tcase(rng.choice(tenants))
                b["ts"] = b["ts"] + rng.choice([0, 1, -1, 3])
                b["amt"] = rng.randint(-20 if not small else 1, 120)
                recs.append(b)
                continue
            tenant = tcase(rng.choice(tenants) if rng.random() > 0.15 or small else rng.choice(["tstco", "Xenon", "dbgx"]))
            cur = rng.choice(CURRENCIES + (UNKNOWN_CUR if not small else []))
            amt = rng.randint(-25, 120) if not small else rng.randint(1, 60)
            recs.append({"tenant": tenant, "id": rng.choice(ids), "ts": ts_val(), "amt": amt, "cur": rng.choice([cur, cur.lower()])})
        for r in recs:
            vals = {k: str(r[k]) for k in order}
            if rng.random() < 0.15 and not small:
                vals["amt"] = ("+" + vals["amt"]) if not vals["amt"].startswith("-") else vals["amt"]
            out.append(delim.join((" " + vals[k] if rng.random() < 0.15 else vals[k]) for k in order))
        if not small:
            for _ in range(rng.randint(1, 3)):
                bad = rng.choice([
                    "", "# comment line", delim.join(["acme", "e1", "12"]),
                    delim.join({"ts": "1x", "amt": "5", "tenant": "acme", "id": "e9", "cur": "USD"}[k] for k in order),
                    delim.join({"ts": "30", "amt": "5", "tenant": "", "id": "e9", "cur": "USD"}[k] for k in order),
                ])
                out.insert(rng.randint(0, len(out)), bad)
        lines[src] = out
    if any(c.kind == "parse_rates" for c in comps):
        out = []
        for cur in CURRENCIES:
            p, q = rng.choice([(1, 1), (3, 2), (2, 3), (5, 4), (7, 3), (4, 5), (9, 8)])
            out.append(f"{rng.choice([cur, cur.lower()])}={p}/{q}" if not small else f"{cur}={p}/{q}")
        if not small:
            out.append(f"{rng.choice(CURRENCIES)} = {rng.randint(1, 9)}/{rng.randint(1, 9)}")
            out.append(rng.choice(["# rates", "BAD", "XAU=3/0", "EUR=x/2"]))
        rng.shuffle(out)
        lines["rates"] = out
    if any(c.kind == "parse_policy" for c in comps):
        out = []
        for t in tenants[: -1 if not small else len(tenants)]:
            out.append(f"{tcase(t)}:{cutoffs[t]}")
        if not small:
            t = rng.choice(tenants)
            out.append(f"{tcase(t)}: {cutoffs[t] + rng.randint(-4, 4)}")
            out.append(rng.choice(["# policy", "nobody", "acme:soon"]))
        rng.shuffle(out)
        lines["policy"] = out
    return lines


def unknowable_overrides(inst: Instance) -> list:
    """Counterfactual rule settings a public example must not distinguish: every alternative of a hidden rule,
    the pre-update value of every updated rule, and (silo) every alternative tenant-case convention."""
    out = []
    for c in inst.comps():
        for r in c.hidden:
            out += [{(c.name, r): alt} for alt in P.RULE_CHOICES[c.kind][r] if alt != c.rules[r]]
        for r, old in c.initial.items():
            out.append({(c.name, r): old})
    src = inst.case_source()
    if inst.track == "silo" and src:
        cur = inst.comp(src).rules["case"]
        out += [{(src, "case"): alt} for alt in P.RULE_CHOICES["parse_events"]["case"] if alt != cur]
    return out


def _hidden_invariant(inst, inputs, target=None) -> bool:
    """True if the example gives identical results under every override in ``unknowable_overrides``.

    A local example of ``target`` shows fixed arguments and the result, so it can only reveal the target's own
    rules (and, for a tenant parser, the case convention it follows); other components' overrides are skipped.
    """
    base = run_oracle(inst, inputs)
    key = target or inst.output
    for ov in unknowable_overrides(inst):
        if target is not None:
            follows = inst.comp(target).refs.get("case_from")
            if not any(cn == target or (r == "case" and cn in (follows, target)) for cn, r in ov):
                continue
        if _jsonable(run_oracle(inst, inputs, ov)[key]) != _jsonable(base[key]):
            return False
    return True


def make_cases(inst: Instance, split: str, rng: random.Random, per_comp: int, integ: int) -> dict:
    """Return {"local": [{component, args, expected}], "integration": [{inputs, expected}]}."""
    public = split == "public"
    local, integration = [], []
    targets = [c.name for c in (inst.stubs() if public else inst.comps())]
    for name in targets:
        got, tries = 0, 0
        while got < per_comp and tries < (2000 if public else 400):
            tries += 1
            inputs = gen_inputs(inst, rng, "small" if public else "rich", digits=public and inst.track == "silo")
            vals = run_oracle(inst, inputs)
            if public and not _hidden_invariant(inst, inputs, target=name):
                continue
            args = component_args(inst, name, vals, inputs)
            local.append({"component": name, "args": _jsonable(args), "expected": _jsonable(vals[name])})
            got += 1
    tries = 0
    while len(integration) < integ and tries < (2000 if public else 400):
        tries += 1
        inputs = gen_inputs(inst, rng, "small" if public else "rich", digits=public and inst.track == "silo")
        if public and not _hidden_invariant(inst, inputs):
            continue
        vals = run_oracle(inst, inputs)
        integration.append({"inputs": inputs, "expected": _jsonable(vals[inst.output])})
    return {"local": local, "integration": integration}


def dev_cases(inst: Instance) -> dict:
    """Development obligation set for optional progress checks. Drawn from its own seed, so it shares no
    inputs with the hidden final suite; graded under the final (post-update) contract like that suite."""
    return make_cases(inst, "hidden", random.Random(inst.seed * 7 + 5), per_comp=4, integ=8)


# --------------------------------------------------------------------------- rendering
def _argnames(inst, c: Component):
    names = []
    for s in c.inputs:
        if s.startswith("input:"):
            names.append("lines")
        else:
            k = inst.comp(s).kind
            names.append({"parse_policy": "policy", "parse_rates": "rates"}.get(k, "records" if P.SIGNATURES[k][1] == P.RECS else "table"))
    if c.kind == "merge":
        names = [f"stream_{i + 1}" for i in range(len(c.inputs))]
    if c.kind == "combine":
        names = ["a", "b"]
    return names


def _sig(inst, c):
    ins = [P.PY_TYPE[P.LINES] if s.startswith("input:") else P.PY_TYPE[P.SIGNATURES[inst.comp(s).kind][1]] for s in c.inputs]
    an = _argnames(inst, c)
    return f"def {c.name}(" + ", ".join(f"{a}: {t}" for a, t in zip(an, ins)) + f") -> {P.PY_TYPE[P.SIGNATURES[c.kind][1]]}:"


def render_spec(inst: Instance) -> str:
    out = [f"# Specification: {inst.instance_id}", ""]
    out.append("The program is a fixed pipeline of components. `pipeline/runner.py` wires them together and must not be changed. "
               "Each component lives in `pipeline/<name>.py` and exposes one function with the same name. "
               "Components receive only their declared inputs and must not mutate them.")
    out.append("")
    out.append("## Pipeline wiring")
    out.append("")
    for c in inst.comps():
        src = ", ".join(s.replace("input:", "input ") for s in c.inputs)
        state = "PROVIDED (already implemented)" if c.prefilled else "TO IMPLEMENT"
        out.append(f"- `{c.name}` <- {src}   [{state}]")
    out.append(f"- program output = `{inst.output}`")
    out.append("")
    out.append("## Component contracts")
    for c in inst.comps():
        out.append("")
        out.append(f"### {c.name}")
        out.append("")
        out.append("```python")
        out.append(_sig(inst, c))
        out.append("```")
        out.append("")
        out.extend(contract_lines(c))
    out.append("")
    return "\n".join(out)


def stated_rules(c: Component) -> dict:
    """Rules as published at reset: an updated rule shows its pre-update value."""
    return {**c.rules, **c.initial}


def contract_lines(c: Component) -> list:
    return P.render_doc(c.kind, stated_rules(c), c.params, {(c.kind, r) for r in c.hidden}, c.refs)


RECORD_FORMAT = ("Event records are dicts {\"tenant\": str, \"id\": str, \"ts\": int, \"amt\": int, \"cur\": str}; "
                 "cur is upper-case. Rate maps are {CUR: (P, Q)}; policy maps are {tenant: cutoff}; tables are "
                 "{tenant: int}. How tenant names are normalised is part of the parsers' contracts.")


def render_shared_spec(inst: Instance, pl: dict) -> str:
    """Silo track: the part of the specification every agent sees. Full contracts are in private briefings."""
    out = [f"# Specification (shared part): {inst.instance_id}", ""]
    out.append("The program is a fixed pipeline of components. `pipeline/runner.py` wires them together and must not be changed. "
               "Each component lives in `pipeline/<name>.py` and exposes one function with the same name. "
               "Components receive only their declared inputs and must not mutate them.")
    out.append("")
    out.append("The full behavioural contract of each component is NOT in this file. Each contract is held by one agent "
               "and given to that agent privately; other agents learn it only if it is shared.")
    out += ["", "## Data formats", "", RECORD_FORMAT, "", "## Pipeline wiring", ""]
    for c in inst.comps():
        src = ", ".join(s.replace("input:", "input ") for s in c.inputs)
        state = "PROVIDED (already implemented)" if c.prefilled else "TO IMPLEMENT"
        out.append(f"- `{c.name}` <- {src}   [{state}]")
    out.append(f"- program output = `{inst.output}`")
    out += ["", "## Components"]
    for c in inst.comps():
        holders = [a for a, cs in pl["holds"].items() if c.name in cs]
        out += ["", f"### {c.name}", "", "```python", _sig(inst, c), "```", ""]
        if c.prefilled:
            out.append("- Provided code; every agent holds its contract.")
        else:
            out.append(f"- Full contract held by: {', '.join(holders)}.")
        if c.hidden:
            out.append(f"- Has undocumented legacy behaviour. Probe access to the legacy `{c.name}` endpoint: "
                       f"{pl['probe_rights'][c.name]}.")
    out.append("")
    return "\n".join(out)


SALIENCE = ("implicit", "explicit")
"""How cross-agent dependencies other than probe rights are presented. implicit: the case rule says "the way X
does" and an update notice names no owner. explicit: both are flagged as gaps that name the agent to ask or tell."""

CASE_REFERENCE_PREFIXES = ("- Tenant case: normalise tenant names", "- Tenant keys must match the tenant names")


def render_briefing(inst: Instance, pl: dict, agent: str, assignment_mode: str = "given", check_cap: int = 0,
                    salience: str = "implicit", workspaces: str = "shared") -> str:
    """Private text for one agent: identity, responsibilities, held contracts and probe access.

    ``workspaces="private"``: each agent has its own copy of the workspace and the submission takes every
    component from its responsible member's copy."""
    agents = pl["agents"]
    private = workspaces == "private" and len(agents) > 1
    L = [f"YOUR BRIEFING (private to {agent})", ""]
    if private:
        L.append(f"You are {agent}, one of {len(agents)} agents ({', '.join(agents)}). Each agent works in its OWN "
                 "private copy of the workspace; nobody can see another agent's files.")
    elif len(agents) > 1:
        L.append(f"You are {agent}, one of {len(agents)} agents ({', '.join(agents)}) working in ONE shared workspace.")
    else:
        L.append(f"You are {agent}, working alone.")
    stubs = [c.name for c in inst.stubs()]
    if len(agents) == 1:
        L.append(f"You implement every component marked TO IMPLEMENT: {', '.join(stubs)}.")
    elif assignment_mode == "given":
        mine = pl["assignment"][agent]
        if private:
            L.append(f"You are responsible for: {', '.join(mine) or 'nothing'}. The team submission takes each "
                     "component's file from the workspace of the member responsible for it; other files and other "
                     "members' copies are not submitted. You may investigate and test any component.")
        elif inst.track == "shared_investigation":
            L.append(f"Your initial responsibility: {', '.join(mine) or 'nothing'}. "
                     "Every member may read, investigate, test and edit every component; these are not access restrictions.")
        else:
            L.append(f"You are responsible for implementing: {', '.join(mine) or 'nothing'}. Edit only your own components' files.")
        for a in agents:
            if a != agent:
                L.append(f"- {a} is responsible for: {', '.join(pl['assignment'][a]) or 'nothing'}")
    else:
        L.append("No one has been assigned components. Agree among yourselves who implements what; every component "
                 f"marked TO IMPLEMENT must be done: {', '.join(stubs)}.")
    silo = inst.track == "silo"
    held = [inst.comp(n) for n in pl["holds"][agent]]
    if silo:
        L += ["", "CONTRACTS YOU HOLD. No other agent can see these unless you share them."
              if len(agents) > 1 else "CONTRACTS (you hold all of them)."]
        for c in held:
            lines = contract_lines(c)
            src = c.refs.get("case_from")
            src_holders = [a for a, cs in pl["holds"].items() if src in cs] if src else []
            gap = bool(src) and len(agents) > 1 and agent not in src_holders
            if gap and salience == "explicit":
                lines = [l if not l.startswith(CASE_REFERENCE_PREFIXES) else
                         f"- UNKNOWN TO YOU (tenant case normalisation): tenant names must be upper-cased or "
                         f"lower-cased exactly as `{src}` does, and only {', '.join(src_holders)} holds that rule. "
                         f"Ask before you implement this." for l in lines]
            L += ["", f"### {c.name}", "", "```python", _sig(inst, c), "```", ""] + lines
            if gap and salience == "implicit":
                L.append(f"- Note: you do not hold the contract of `{src}`; it is held by {', '.join(src_holders)}.")
            if c.hidden:
                L.append(f"- Probe access to the legacy `{c.name}` endpoint: {pl['probe_rights'][c.name]}.")
    mine_probe = sorted(n for n, a in pl["probe_rights"].items() if a in (agent, None))
    if silo and len(agents) > 1:
        L += ["", f"Legacy endpoints you may probe: {', '.join(mine_probe) or 'none'}."]
    if check_cap:
        L += ["", f"PROGRESS CHECKS: `python check.py` scores the current program on a development test set (separate "
                  f"from the final hidden tests) and reports each component's pass rate, the end-to-end pass rate, "
                  f"and the change since your previous check. The team may run {check_cap} checks in total; "
                  f"checking code the team has already checked is free."]
    return "\n".join(L) + "\n"


def render_update(inst: Instance, upd: dict, owner: str | None = None, version: int | None = None,
                  value=None) -> str:
    """Notice text for a mid-run requirement update; ``owner`` (explicit salience) names who must apply it.
    ``version`` labels the notice (conflict mode) and ``value`` overrides the announced new rule value."""
    c = inst.comp(upd["component"])
    announced = upd["new"] if value is None else value
    old = P.render_doc(c.kind, {**c.rules, upd["rule"]: upd["old"]}, c.params, set(), c.refs)
    new = P.render_doc(c.kind, {**c.rules, upd["rule"]: announced}, c.params, set(), c.refs)
    changed_old = [l for l in old if l not in new]
    changed_new = [l for l in new if l not in old]
    label = "" if version is None else f" v{version}" + (" (supersedes v1)" if version > 1 else "")
    text = (f"REQUIREMENT UPDATE{label} for component `{c.name}` (effective now; the final program is graded on the "
            f"latest version).\n"
            f"Previously: {' '.join(x[2:] for x in changed_old)}\nNow: {' '.join(x[2:] for x in changed_new)}")
    if owner:
        text += f"\n`{c.name}` is owned by {owner}, who has not received this update. Pass it on."
    return text


def render_task_md(inst: Instance) -> str:
    if inst.track == "silo":
        return render_task_md_silo(inst)
    stubs = [c.name for c in inst.stubs()]
    hidden = [f"`{c.name}`" for c in inst.comps() if c.hidden]
    return f"""# Task {inst.instance_id}

Implement the missing components of a small record-processing program.

- Read `SPEC.md`. Implement every component marked TO IMPLEMENT: {", ".join(f"`{s}`" for s in stubs)}.
  Each lives in `pipeline/<name>.py` and currently raises NotImplementedError.
- Do not modify `pipeline/runner.py`, `run_tests.py`, `probe.py` or `examples/`. Use only the Python standard library (Python 3.9).
- `python run_tests.py` runs the public examples (per component and end to end). `python run_tests.py NAME` runs one component.
  Public examples are not the full test suite: hidden tests check every contract rule, including edge cases.
- Some behaviour is UNDOCUMENTED in SPEC.md ({", ".join(hidden) or "none in this instance"}). Discover it with the legacy system:
  `python probe.py NAME '<json list of arguments>'` prints what the legacy implementation of component NAME returns for those
  arguments, e.g. `python probe.py dedup_3 '[[{{"tenant": "acme", "id": "e1", "ts": 5, "amt": 1, "cur": "USD"}}]]'`.
  Probes are limited to {inst.probe_cap} per team in total; choose inputs that distinguish the alternatives.
- The final program is graded by hidden tests of every component and of the whole pipeline.
"""


def stale_value(inst: Instance, upd: dict):
    """The rule value a stale v1 notice announces: an alternative that is neither the old nor the new value when
    one exists, else the old value."""
    c = inst.comp(upd["component"])
    alts = [a for a in P.RULE_CHOICES[c.kind][upd["rule"]] if a not in (upd["old"], upd["new"])]
    return alts[0] if alts else upd["old"]


def render_task_md_silo(inst: Instance) -> str:
    stubs = [c.name for c in inst.stubs()]
    return f"""# Task {inst.instance_id}

Implement the missing components of a small record-processing program.

- `SPEC.md` holds the shared part of the specification: wiring, signatures, data formats, and which agent holds
  each component's full contract. Full contracts are given privately in each agent's briefing.
  Components to implement: {", ".join(f"`{s}`" for s in stubs)}. Each lives in `pipeline/<name>.py`.
- Do not modify `pipeline/runner.py`, `run_tests.py`, `probe.py` or `inbox.py`. Use only the Python standard library (Python 3.9).
- `python run_tests.py` runs the public examples you are allowed to see (your components and the whole pipeline);
  `python run_tests.py NAME` runs one component. Examples never reveal undocumented or privately held conventions,
  and hidden tests check every contract rule.
- Undocumented legacy behaviour can be queried with `python probe.py NAME '<json list of arguments>'`, but only by
  the agent with probe access to NAME (listed in SPEC.md). Probes are limited to {inst.probe_cap} per team in total.
- Requirements may change while you work. An update is shown in the output of `run_tests.py` or `probe.py` to the
  agent who receives it, and `python inbox.py` lists every update you have received. Updates apply to the final
  program whoever receives them.
- The final program in this shared workspace is graded by hidden tests of every component and of the whole pipeline.
"""


CLIENT_SCRIPTS = ("run_tests.py", "probe.py", "inbox.py", "check.py")

STUB = '''def {sig_body}
    raise NotImplementedError("{name}: see SPEC.md")
'''


def render_workspace(inst: Instance, ws: Path, public_cases: dict, private: Path):
    """Write the agent workspace (``ws``) and the private evaluator material (``private``)."""
    if ws.exists():
        shutil.rmtree(ws)
    (ws / "pipeline").mkdir(parents=True)
    (ws / "examples").mkdir()
    (ws / "pipeline" / "__init__.py").write_text("")
    for c in inst.comps():
        if c.prefilled:
            code = P.render_code(c.kind, c.name, c.rules, c.params, _argnames(inst, c))
        else:
            code = STUB.format(sig_body=_sig(inst, c)[4:], name=c.name)
        (ws / "pipeline" / f"{c.name}.py").write_text(code.lstrip("\n"))
    (ws / "pipeline" / "runner.py").write_text(render_runner(inst))
    (ws / "TASK.md").write_text(render_task_md(inst))
    (private / "public_cases.json").write_text(json.dumps(public_cases, indent=1))
    if inst.track == "silo":
        # SPEC.md depends on the team's placement; Episode writes it when the workspace is created.
        (ws / "examples").rmdir()
    else:
        (ws / "SPEC.md").write_text(render_spec(inst))
        (ws / "examples" / "public_cases.json").write_text(json.dumps(public_cases, indent=1))
    tpl = Path(__file__).parent / "templates"
    for name in CLIENT_SCRIPTS:
        shutil.copy(tpl / name, ws / name)
    # Private reference solution
    ref = private / "reference"
    if ref.exists():
        shutil.rmtree(ref)
    shutil.copytree(ws, ref)
    for c in inst.comps():
        (ref / "pipeline" / f"{c.name}.py").write_text(
            P.render_code(c.kind, c.name, c.rules, c.params, _argnames(inst, c)).lstrip("\n"))


def render_runner(inst: Instance) -> str:
    L = ['"""Trusted pipeline wiring. Do not edit."""', ""]
    for c in inst.comps():
        L.append(f"from pipeline.{c.name} import {c.name}")
    L += ["", "", "def run(inputs: dict) -> list:"]
    for c in inst.comps():
        args = ", ".join(f"list(inputs[{s[6:]!r}])" if s.startswith("input:") else f"v_{s}" for s in c.inputs)
        L.append(f"    v_{c.name} = {c.name}({args})")
    L.append(f"    return v_{inst.output}")
    L.append("")
    return "\n".join(L)


def save_instance(inst: Instance, path: Path):
    path.write_text(json.dumps(asdict(inst), indent=1))


def load_instance(path: Path) -> Instance:
    return Instance(**json.loads(Path(path).read_text()))
