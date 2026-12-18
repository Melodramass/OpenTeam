"""Typed record-processing primitives.

Each primitive has three independent pieces:
  * ``oracle``: the semantic interpreter used for grading and probes,
  * ``code``:   a rendered reference implementation (used for prefilled
                components and to validate the oracle),
  * ``doc``:    the behavioural contract shown to agents.

Records are dicts with keys tenant (str), id (str), ts (int), amt (int), cur (str).
"""

from __future__ import annotations

import math
from fractions import Fraction

FIELDS = ("tenant", "id", "ts", "amt", "cur")

# --------------------------------------------------------------------------- types
LINES, RECS, RATES, POLICY, TABLE, REPORT = "LINES", "RECS", "RATES", "POLICY", "TABLE", "REPORT"
PY_TYPE = {
    LINES: "list[str]",
    RECS: "list[dict]",
    RATES: "dict[str, tuple[int, int]]",
    POLICY: "dict[str, int]",
    TABLE: "dict[str, int]",
    REPORT: "list[str]",
}

# Rule alternatives. A rule listed here may be hidden (made discoverable only by probing).
RULE_CHOICES = {
    "parse_events": {"case": ["upper", "lower"], "neg": ["keep", "drop", "abs"]},
    "parse_rates": {"dup": ["first", "last"]},
    "parse_policy": {"dup": ["min", "max", "last"]},
    "dedup": {"key": ["tenant_id", "id"], "keep": ["latest", "earliest", "first", "last"]},
    "window": {"lo_incl": [True, False], "hi_incl": [True, False]},
    "policy_filter": {"incl": [True, False], "missing": ["keep", "drop"]},
    "convert": {"rounding": ["floor", "half_up", "half_even", "trunc"], "unknown": ["drop", "keep"]},
    "clamp": {},
    "exclude": {"field": ["id", "tenant"], "icase": [True, False]},
    "merge": {"order": ["concat", "ts_stable"]},
    "aggregate": {"how": ["sum", "count", "max"], "zero": ["keep", "omit"]},
    "combine": {"how": ["add", "sub", "max"]},
    "format": {"sort": ["value_desc", "key_asc"], "fmt": ["{k}={v}", "{k}: {v}", "{k},{v}"]},
}

TRANSFORMS = ["dedup", "window", "clamp", "exclude", "policy_filter", "convert"]

SIGNATURES = {
    "parse_events": ([LINES], RECS),
    "parse_rates": ([LINES], RATES),
    "parse_policy": ([LINES], POLICY),
    "dedup": ([RECS], RECS),
    "window": ([RECS], RECS),
    "policy_filter": ([RECS, POLICY], RECS),
    "convert": ([RECS, RATES], RECS),
    "clamp": ([RECS], RECS),
    "exclude": ([RECS], RECS),
    "merge": (None, RECS),  # variadic RECS
    "aggregate": ([RECS], TABLE),
    "combine": ([TABLE, TABLE], TABLE),
    "format": ([TABLE], REPORT),
}


def sample_params(kind: str, rng) -> dict:
    if kind == "parse_events":
        order = list(FIELDS)
        rng.shuffle(order)
        return {"delim": rng.choice(["|", ",", ";"]), "order": order}
    if kind == "window":
        lo = rng.randint(5, 30)
        return {"lo": lo, "hi": lo + rng.randint(30, 60)}
    if kind == "clamp":
        lo = rng.randint(-20, 0)
        return {"lo": lo, "hi": rng.randint(40, 90)}
    if kind == "exclude":
        return {"prefix": rng.choice(["tst", "dbg", "tmp", "x"])}
    if kind == "convert":
        return {"target": rng.choice(["USD", "EUR", "GBP"])}
    if kind == "format":
        return {"top_k": rng.choice([None, 3, 4])}
    return {}


# --------------------------------------------------------------------------- oracle
def _is_int(s: str) -> bool:
    s = s.strip()
    if s[:1] in "+-":
        s = s[1:]
    return s.isdigit()


def _round(x: Fraction, mode: str) -> int:
    if mode == "floor":
        return math.floor(x)
    if mode == "trunc":
        return int(x)  # Fraction -> int truncates toward zero
    if mode == "half_up":
        return math.floor(x + Fraction(1, 2))
    if mode == "half_even":
        return round(x)  # Fraction.__round__ is banker's rounding
    raise ValueError(mode)


def oracle(kind: str, rules: dict, params: dict, *args):
    if kind == "parse_events":
        (lines,) = args
        out = []
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(params["delim"])]
            if len(parts) != 5:
                continue
            rec = dict(zip(params["order"], parts))
            if not rec["tenant"] or not rec["id"] or not rec["cur"]:
                continue
            if not _is_int(rec["ts"]) or not _is_int(rec["amt"]):
                continue
            ts, amt = int(rec["ts"]), int(rec["amt"])
            if amt < 0:
                if rules["neg"] == "drop":
                    continue
                if rules["neg"] == "abs":
                    amt = -amt
            tenant = rec["tenant"].upper() if rules["case"] == "upper" else rec["tenant"].lower()
            out.append({"tenant": tenant, "id": rec["id"], "ts": ts, "amt": amt, "cur": rec["cur"].upper()})
        return out
    if kind == "parse_rates":
        (lines,) = args
        out = {}
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            cur, _, frac = line.partition("=")
            cur = cur.strip().upper()
            num, slash, den = frac.strip().partition("/")
            if not cur or not slash or not num.strip().isdigit() or not den.strip().isdigit():
                continue
            p, q = int(num), int(den)
            if q == 0:
                continue
            if cur in out and rules["dup"] == "first":
                continue
            out[cur] = (p, q)
        return out
    if kind == "parse_policy":
        (lines,) = args
        out = {}
        for raw in lines:
            line = raw.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            tenant, _, cut = line.partition(":")
            tenant = tenant.strip()
            if not tenant or not _is_int(cut):
                continue
            tenant = tenant.upper() if params["case"] == "upper" else tenant.lower()
            c = int(cut)
            if tenant in out:
                if rules["dup"] == "min":
                    c = min(c, out[tenant])
                elif rules["dup"] == "max":
                    c = max(c, out[tenant])
            out[tenant] = c
        return out
    if kind == "dedup":
        (recs,) = args
        keyf = (lambda r: (r["tenant"], r["id"])) if rules["key"] == "tenant_id" else (lambda r: r["id"])
        best = {}
        for i, r in enumerate(recs):
            k = keyf(r)
            if k not in best:
                best[k] = i
                continue
            j = best[k]
            keep = rules["keep"]
            if keep == "latest" and r["ts"] > recs[j]["ts"]:
                best[k] = i
            elif keep == "earliest" and r["ts"] < recs[j]["ts"]:
                best[k] = i
            elif keep == "last":
                best[k] = i
        kept = sorted(best.values())
        return [dict(recs[i]) for i in kept]
    if kind == "window":
        (recs,) = args
        lo, hi = params["lo"], params["hi"]
        out = []
        for r in recs:
            ok_lo = r["ts"] >= lo if rules["lo_incl"] else r["ts"] > lo
            ok_hi = r["ts"] <= hi if rules["hi_incl"] else r["ts"] < hi
            if ok_lo and ok_hi:
                out.append(dict(r))
        return out
    if kind == "policy_filter":
        recs, pol = args
        out = []
        for r in recs:
            if r["tenant"] not in pol:
                if rules["missing"] == "keep":
                    out.append(dict(r))
                continue
            c = pol[r["tenant"]]
            if (r["ts"] >= c) if rules["incl"] else (r["ts"] > c):
                out.append(dict(r))
        return out
    if kind == "convert":
        recs, rates = args
        out = []
        for r in recs:
            if r["cur"] not in rates:
                if rules["unknown"] == "keep":
                    out.append(dict(r))
                continue
            p, q = rates[r["cur"]]
            nr = dict(r)
            nr["amt"] = _round(Fraction(r["amt"] * p, q), rules["rounding"])
            nr["cur"] = params["target"]
            out.append(nr)
        return out
    if kind == "clamp":
        (recs,) = args
        return [dict(r, amt=min(max(r["amt"], params["lo"]), params["hi"])) for r in recs]
    if kind == "exclude":
        (recs,) = args
        pre = params["prefix"]
        out = []
        for r in recs:
            v = r[rules["field"]]
            hit = v.lower().startswith(pre.lower()) if rules["icase"] else v.startswith(pre)
            if not hit:
                out.append(dict(r))
        return out
    if kind == "merge":
        streams = args
        tagged = [(r["ts"], s, i, r) for s, recs in enumerate(streams) for i, r in enumerate(recs)]
        if rules["order"] == "ts_stable":
            tagged.sort(key=lambda t: (t[0], t[1], t[2]))
        return [dict(t[3]) for t in tagged]
    if kind == "aggregate":
        (recs,) = args
        out = {}
        for r in recs:
            t = r["tenant"]
            if rules["how"] == "sum":
                out[t] = out.get(t, 0) + r["amt"]
            elif rules["how"] == "count":
                out[t] = out.get(t, 0) + 1
            else:
                out[t] = max(out.get(t, r["amt"]), r["amt"])
        if rules["zero"] == "omit":
            out = {k: v for k, v in out.items() if v != 0}
        return dict(sorted(out.items()))
    if kind == "combine":
        a, b = args
        out = {}
        for k in sorted(set(a) | set(b)):
            x, y = a.get(k, 0), b.get(k, 0)
            out[k] = x + y if rules["how"] == "add" else (x - y if rules["how"] == "sub" else max(x, y))
        return out
    if kind == "format":
        (table,) = args
        items = list(table.items())
        if rules["sort"] == "value_desc":
            items.sort(key=lambda kv: (-kv[1], kv[0]))
        else:
            items.sort(key=lambda kv: kv[0])
        if params["top_k"] is not None:
            items = items[: params["top_k"]]
        return [rules["fmt"].format(k=k, v=v) for k, v in items]
    raise KeyError(kind)


# --------------------------------------------------------------------------- reference code
def render_code(kind: str, fn: str, rules: dict, params: dict, argnames: list[str]) -> str:
    """Reference implementation, written independently of ``oracle``."""
    a = argnames
    if kind == "parse_events":
        order = params["order"]
        idx = {f: order.index(f) for f in FIELDS}
        case = ".upper()" if rules["case"] == "upper" else ".lower()"
        neg = {
            "keep": "",
            "drop": "        if amt < 0:\n            continue\n",
            "abs": "        amt = abs(amt)\n",
        }[rules["neg"]]
        return f'''import re

_INT = re.compile(r"^[+-]?\\d+$")


def {fn}({a[0]}):
    out = []
    for line in {a[0]}:
        line = line.strip()
        if line == "" or line[0] == "#":
            continue
        cols = [c.strip() for c in line.split({params["delim"]!r})]
        if len(cols) != 5:
            continue
        tenant, rid, ts, amt, cur = cols[{idx["tenant"]}], cols[{idx["id"]}], cols[{idx["ts"]}], cols[{idx["amt"]}], cols[{idx["cur"]}]
        if not (tenant and rid and cur and _INT.match(ts) and _INT.match(amt)):
            continue
        amt = int(amt)
{neg}        out.append({{"tenant": tenant{case}, "id": rid, "ts": int(ts), "amt": amt, "cur": cur.upper()}})
    return out
'''
    if kind == "parse_rates":
        dup = "        if cur in out:\n            continue\n" if rules["dup"] == "first" else ""
        return f'''def {fn}({a[0]}):
    out = {{}}
    for line in {a[0]}:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        cur, frac = line.split("=", 1)
        cur = cur.strip().upper()
        if "/" not in frac:
            continue
        num, den = (s.strip() for s in frac.split("/", 1))
        if not cur or not num.isdigit() or not den.isdigit() or int(den) == 0:
            continue
{dup}        out[cur] = (int(num), int(den))
    return out
'''
    if kind == "parse_policy":
        case = ".upper()" if params["case"] == "upper" else ".lower()"
        merge = {"min": "min(out[t], c)", "max": "max(out[t], c)", "last": "c"}[rules["dup"]]
        return f'''import re


def {fn}({a[0]}):
    out = {{}}
    for line in {a[0]}:
        line = line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        t, c = line.split(":", 1)
        t, c = t.strip(), c.strip()
        if not t or not re.fullmatch(r"[+-]?\\d+", c):
            continue
        t, c = t{case}, int(c)
        out[t] = {merge} if t in out else c
    return out
'''
    if kind == "dedup":
        key = '(r["tenant"], r["id"])' if rules["key"] == "tenant_id" else 'r["id"]'
        repl = {
            "latest": 'r["ts"] > recs[slot[k]]["ts"]',
            "earliest": 'r["ts"] < recs[slot[k]]["ts"]',
            "first": "False",
            "last": "True",
        }[rules["keep"]]
        return f'''def {fn}({a[0]}):
    recs = {a[0]}
    slot = {{}}
    for i, r in enumerate(recs):
        k = {key}
        if k not in slot or ({repl}):
            slot[k] = i
    return [dict(recs[i]) for i in sorted(slot.values())]
'''
    if kind == "window":
        lo = ">=" if rules["lo_incl"] else ">"
        hi = "<=" if rules["hi_incl"] else "<"
        return f'''def {fn}({a[0]}):
    return [dict(r) for r in {a[0]} if r["ts"] {lo} {params["lo"]} and r["ts"] {hi} {params["hi"]}]
'''
    if kind == "policy_filter":
        cmp = ">=" if rules["incl"] else ">"
        miss = "True" if rules["missing"] == "keep" else "False"
        return f'''def {fn}({a[0]}, {a[1]}):
    out = []
    for r in {a[0]}:
        cut = {a[1]}.get(r["tenant"])
        ok = {miss} if cut is None else r["ts"] {cmp} cut
        if ok:
            out.append(dict(r))
    return out
'''
    if kind == "convert":
        rnd = {
            "floor": "n // d",
            "trunc": "-((-n) // d) if n < 0 else n // d",
            "half_up": "(2 * n + d) // (2 * d)",
            "half_even": "_half_even(n, d)",
        }[rules["rounding"]]
        unk = "            out.append(dict(r))\n" if rules["unknown"] == "keep" else ""
        helper = '''

def _half_even(n, d):
    q, rem = divmod(n, d)
    if 2 * rem > d or (2 * rem == d and q % 2 == 1):
        q += 1
    return q
''' if rules["rounding"] == "half_even" else ""
        return f'''{helper}

def {fn}({a[0]}, {a[1]}):
    out = []
    for r in {a[0]}:
        if r["cur"] not in {a[1]}:
{unk}            continue
        p, q = {a[1]}[r["cur"]]
        n, d = r["amt"] * p, q
        nr = dict(r)
        nr["amt"] = {rnd}
        nr["cur"] = {params["target"]!r}
        out.append(nr)
    return out
'''
    if kind == "clamp":
        return f'''def {fn}({a[0]}):
    return [dict(r, amt=max({params["lo"]}, min({params["hi"]}, r["amt"]))) for r in {a[0]}]
'''
    if kind == "exclude":
        f = rules["field"]
        if rules["icase"]:
            cond = f'r[{f!r}].lower().startswith({params["prefix"].lower()!r})'
        else:
            cond = f'r[{f!r}].startswith({params["prefix"]!r})'
        return f'''def {fn}({a[0]}):
    return [dict(r) for r in {a[0]} if not {cond}]
'''
    if kind == "merge":
        args = ", ".join(a)
        if rules["order"] == "concat":
            body = f"    return [dict(r) for s in ({args},) for r in s]\n"
        else:
            body = (f"    rows = [(r[\"ts\"], si, ri, r) for si, s in enumerate(({args},)) for ri, r in enumerate(s)]\n"
                    "    rows.sort(key=lambda t: t[:3])\n"
                    "    return [dict(t[3]) for t in rows]\n")
        return f"def {fn}({args}):\n{body}"
    if kind == "aggregate":
        step = {
            "sum": 'acc[t] = acc.get(t, 0) + r["amt"]',
            "count": "acc[t] = acc.get(t, 0) + 1",
            "max": 'acc[t] = r["amt"] if t not in acc else max(acc[t], r["amt"])',
        }[rules["how"]]
        filt = "v != 0" if rules["zero"] == "omit" else "True"
        return f'''def {fn}({a[0]}):
    acc = {{}}
    for r in {a[0]}:
        t = r["tenant"]
        {step}
    return {{k: v for k, v in sorted(acc.items()) if {filt}}}
'''
    if kind == "combine":
        op = {"add": "x + y", "sub": "x - y", "max": "max(x, y)"}[rules["how"]]
        return f'''def {fn}({a[0]}, {a[1]}):
    out = {{}}
    for k in sorted(set({a[0]}) | set({a[1]})):
        x, y = {a[0]}.get(k, 0), {a[1]}.get(k, 0)
        out[k] = {op}
    return out
'''
    if kind == "format":
        key = "lambda kv: (-kv[1], kv[0])" if rules["sort"] == "value_desc" else "lambda kv: kv[0]"
        cut = f"[:{params['top_k']}]" if params["top_k"] is not None else ""
        return f'''def {fn}({a[0]}):
    items = sorted({a[0]}.items(), key={key}){cut}
    return [{rules["fmt"]!r}.format(k=k, v=v) for k, v in items]
'''
    raise KeyError(kind)


# --------------------------------------------------------------------------- contracts
HIDDEN_TEXT = {
    ("parse_events", "case"): ("tenant case normalisation", "all upper case, or all lower case"),
    ("parse_events", "neg"): ("handling of negative amounts", "keep them unchanged, drop the record, or replace the amount by its absolute value"),
    ("parse_rates", "dup"): ("repeated currency codes", "the first valid line wins, or the last valid line wins"),
    ("parse_policy", "dup"): ("repeated tenants", "keep the minimum cutoff, the maximum cutoff, or the last valid line"),
    ("dedup", "key"): ("record identity", "the pair (tenant, id), or the id alone"),
    ("dedup", "keep"): ("which duplicate survives", "the one with the largest ts (earliest input position wins ties), the smallest ts (earliest position wins ties), the first in input order, or the last in input order"),
    ("window", "lo_incl"): ("whether the lower bound is inclusive", "inclusive or exclusive"),
    ("window", "hi_incl"): ("whether the upper bound is inclusive", "inclusive or exclusive"),
    ("policy_filter", "incl"): ("whether the cutoff is inclusive", "ts >= cutoff, or ts > cutoff"),
    ("policy_filter", "missing"): ("tenants absent from the policy", "keep all their records, or drop them"),
    ("convert", "rounding"): ("rounding of converted amounts", "floor, round half up (floor(x + 1/2)), round half to even, or truncate toward zero"),
    ("convert", "unknown"): ("records whose currency has no rate", "drop them, or keep them unchanged (amount and currency untouched)"),
    ("exclude", "field"): ("which field the prefix applies to", "id or tenant"),
    ("exclude", "icase"): ("case sensitivity of the prefix match", "case sensitive or case insensitive"),
    ("merge", "order"): ("output order", "concatenate the streams in argument order, or stable-sort all records by ts (ties: lower argument index first, then input position)"),
    ("aggregate", "how"): ("the per-tenant statistic", "sum of amt, number of records, or maximum amt"),
    ("aggregate", "zero"): ("tenants whose value is 0", "keep them, or omit them"),
    ("combine", "how"): ("how two values are combined", "a + b, a - b, or max(a, b), with a missing key counting as 0"),
    ("format", "sort"): ("line order", "by value descending (ties by key ascending), or by key ascending"),
    ("format", "fmt"): ("line format", "'KEY=VALUE', 'KEY: VALUE', or 'KEY,VALUE'"),
}


def _rule_line(kind, rule, text, hidden):
    if (kind, rule) in hidden:
        what, alts = HIDDEN_TEXT[(kind, rule)]
        return f"- UNDOCUMENTED ({what}): the legacy system does one of: {alts}. Determine which with `probe`."
    return f"- {text}"


def render_doc(kind: str, rules: dict, params: dict, hidden: set, refs: dict) -> list[str]:
    """Bullet-point contract. ``hidden`` holds (kind, rule) pairs. ``refs`` names related components."""
    h = hidden
    L = []
    if kind == "parse_events":
        order = ", ".join(params["order"])
        L.append(f"- Each line holds five fields separated by {params['delim']!r}, in this order: {order}. Strip whitespace around each field.")
        L.append("- Skip blank lines, lines starting with '#', lines with the wrong number of fields, lines with an empty tenant, id or cur, and lines whose ts or amt is not an integer (an optional leading + or - is allowed).")
        L.append("- Output one record per kept line, in input order: {\"tenant\": str, \"id\": str, \"ts\": int, \"amt\": int, \"cur\": str}. cur is upper-cased; id is kept as written.")
        if refs.get("case_from"):
            L.append(f"- Tenant case: normalise tenant names exactly the way `{refs['case_from']}` does.")
        else:
            L.append(_rule_line(kind, "case", f"Tenant names are converted to {rules['case']} case.", h))
        L.append(_rule_line(kind, "neg", {
            "keep": "Negative amounts are kept unchanged.",
            "drop": "Records with a negative amount are dropped.",
            "abs": "A negative amount is replaced by its absolute value.",
        }[rules["neg"]], h))
    elif kind == "parse_rates":
        L.append("- Each line has the form CUR=P/Q with non-negative integers P and Q. Strip whitespace around CUR, P and Q; upper-case CUR.")
        L.append("- Skip blank lines, '#' comments, malformed lines, and lines with Q = 0. Return {CUR: (P, Q)}.")
        L.append(_rule_line(kind, "dup", f"If a currency appears on several valid lines, the {rules['dup']} valid line wins.", h))
    elif kind == "parse_policy":
        L.append("- Each line has the form TENANT:CUTOFF where CUTOFF is an integer (optional sign). Strip whitespace; skip blank, '#', and malformed lines. Return {tenant: cutoff}.")
        L.append(f"- Tenant keys must match the tenant names produced by `{refs['case_from']}` (same case normalisation).")
        L.append(_rule_line(kind, "dup", {
            "min": "If a tenant appears several times, keep the minimum cutoff.",
            "max": "If a tenant appears several times, keep the maximum cutoff.",
            "last": "If a tenant appears several times, the last valid line wins.",
        }[rules["dup"]], h))
    elif kind == "dedup":
        L.append("- Remove duplicate records. Output the surviving records in their original input order.")
        L.append(_rule_line(kind, "key", "Two records are duplicates when they have the same tenant and the same id." if rules["key"] == "tenant_id" else "Two records are duplicates when they have the same id, regardless of tenant.", h))
        L.append(_rule_line(kind, "keep", {
            "latest": "Within a duplicate group keep the record with the largest ts; on equal ts keep the one that appears first.",
            "earliest": "Within a duplicate group keep the record with the smallest ts; on equal ts keep the one that appears first.",
            "first": "Within a duplicate group keep the first record in input order.",
            "last": "Within a duplicate group keep the last record in input order.",
        }[rules["keep"]], h))
    elif kind == "window":
        L.append(f"- Keep only records whose ts lies between {params['lo']} and {params['hi']}; preserve order.")
        L.append(_rule_line(kind, "lo_incl", f"The lower bound {params['lo']} is {'inclusive' if rules['lo_incl'] else 'exclusive'}.", h))
        L.append(_rule_line(kind, "hi_incl", f"The upper bound {params['hi']} is {'inclusive' if rules['hi_incl'] else 'exclusive'}.", h))
    elif kind == "policy_filter":
        L.append(f"- Second argument is the policy map produced by `{refs['policy']}` (tenant -> cutoff). Keep a record only if its ts passes its tenant's cutoff; preserve order.")
        L.append(_rule_line(kind, "incl", "A record passes when ts >= cutoff." if rules["incl"] else "A record passes when ts > cutoff (strictly).", h))
        L.append(_rule_line(kind, "missing", "Records of tenants that are not in the policy are kept." if rules["missing"] == "keep" else "Records of tenants that are not in the policy are dropped.", h))
    elif kind == "convert":
        L.append(f"- Second argument is the rate map produced by `{refs['rates']}` (CUR -> (P, Q)). A record in currency CUR gets amt = round(amt * P / Q) and cur = {params['target']!r}. Use exact integer or rational arithmetic, not floats. Preserve order.")
        L.append(_rule_line(kind, "rounding", {
            "floor": "Rounding is floor (toward negative infinity).",
            "half_up": "Rounding is round-half-up: floor(x + 1/2).",
            "half_even": "Rounding is round-half-to-even (banker's rounding).",
            "trunc": "Rounding truncates toward zero.",
        }[rules["rounding"]], h))
        L.append(_rule_line(kind, "unknown", "Records whose currency has no rate are dropped." if rules["unknown"] == "drop" else "Records whose currency has no rate are kept unchanged (amount and currency untouched).", h))
    elif kind == "clamp":
        L.append(f"- Clamp every amount into the closed range [{params['lo']}, {params['hi']}]; other fields and order unchanged.")
    elif kind == "exclude":
        L.append(f"- Remove records whose field starts with the prefix {params['prefix']!r}; preserve order of the rest.")
        L.append(_rule_line(kind, "field", f"The prefix test applies to the {rules['field']} field.", h))
        L.append(_rule_line(kind, "icase", "The prefix match is case insensitive." if rules["icase"] else "The prefix match is case sensitive.", h))
    elif kind == "merge":
        L.append("- Combine several record lists (the arguments, in the given order) into one list.")
        L.append(_rule_line(kind, "order", "Concatenate the lists in argument order." if rules["order"] == "concat" else "Stable-sort all records by ts; ties go to the lower argument index, then the earlier input position.", h))
    elif kind == "aggregate":
        L.append("- Build a table {tenant: value} with keys in ascending order.")
        L.append(_rule_line(kind, "how", {"sum": "value = sum of amt.", "count": "value = number of records.", "max": "value = maximum amt."}[rules["how"]], h))
        L.append(_rule_line(kind, "zero", "Tenants whose value is 0 are kept." if rules["zero"] == "keep" else "Tenants whose value is 0 are omitted.", h))
    elif kind == "combine":
        L.append("- Combine two tables a and b (the arguments, in order) over the union of their keys, with a missing key counting as 0. Return keys in ascending order.")
        L.append(_rule_line(kind, "how", {"add": "value = a + b.", "sub": "value = a - b.", "max": "value = max(a, b)."}[rules["how"]], h))
    elif kind == "format":
        L.append("- Render the table as a list of strings, one per entry.")
        L.append(_rule_line(kind, "sort", "Order by value descending, ties by key ascending." if rules["sort"] == "value_desc" else "Order by key ascending.", h))
        if params["top_k"] is not None:
            L.append(f"- Keep only the first {params['top_k']} lines after ordering.")
        L.append(_rule_line(kind, "fmt", f"Each line is formatted as {rules['fmt'].replace('{k}', 'KEY').replace('{v}', 'VALUE')!r}.", h))
    return L
