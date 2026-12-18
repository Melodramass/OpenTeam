"""Generated mini command-line tools (ProgramBench-lite prototype).

A task is one tool, `tabkit`, reading comma-separated rows on stdin. It has K subcommands
drawn from SUBCOMMANDS, each with local behaviour choices ("facts"), plus GLOBAL facts every
subcommand shares. Every fact picks one option from a list of common behaviours. Agents get a
manual that names subcommands and flags but not the facts, a `./tabkit` client that runs the
reference through the probe socket, and must write `solution/tabkit`. Hidden tests compare
stdout, stderr and exit code exactly.

  python3 -m syncode.cli_tool --out banks/cli_tool_k12_v1 --seeds 101 202 --subcommands 12
"""
import argparse
import hashlib
import json
import random
import re
from pathlib import Path

VERSION = "cli_tool_v1"

GLOBAL = {
    "error_format": ["tabkit: error: {msg}", "error: {msg}", "tabkit: {msg}"],
    "exit_code": [1, 2],
    "blank_lines": ["skip", "empty_row"],
    "missing_column": ["empty", "error"],
    "strip": ["strip", "keep"],
    "case_output": ["first_seen", "lower"],
    "num_format": ["plain", "thousands"],
    # Input dialect shared by every command: a prerequisite for reading any output correctly.
    "comments": ["data", "hash"],
    "quote": ["none", "double"],
    "header": ["none", "first_line"],
}
ROW_COMMANDS = {"sort", "dedup", "head", "cut", "filter", "join", "top", "fmt", "explode"}
"""Commands that print rows; with a header line they print it first, unchanged."""
PROBE_MAX_LINES = 5
LEGACY_DIALECT = {"comments": "data", "quote": "none", "header": "none"}
"""Banks built before the input dialect existed behave as if it had these options."""

SUBCOMMANDS = {
    "count": {"order": ["count_desc", "key_asc", "first_seen"]},
    "sort": {"tie": ["stable", "line"], "nonnum": ["first", "last", "error"], "rev": ["reverse_all", "keep_ties"]},
    "dedup": {"keep": ["first", "last"], "order": ["input", "key"]},
    "head": {"default": [2, 4], "negative": ["error", "all_but"]},
    "cut": {"range": ["skip", "empty"], "order": ["listed", "ascending"]},
    "filter": {"gt_nonnum": ["exclude", "error", "string"], "eq": ["string", "numeric"]},
    "sum": {"nonnum": ["skip", "error"], "empty": ["zero", "nothing"]},
    "join": {"unmatched": ["drop", "keep"], "unsorted": ["error", "proceed"], "layout": ["key_first", "left_then_right"],
             "case": ["follow_flag", "always_exact"]},
    "top": {"default": [3, 5], "tie": ["first_seen", "line"]},
    "fmt": {"pad": ["left", "right"], "gap": [1, 2], "numbers": ["same", "opposite"]},
    "explode": {"default_on": [";", "|"], "empty": ["drop", "keep"]},
    "stats": {"mean": ["2dp", "round_int"], "empty": ["error", "zeros"]},
}

USAGE = {
    "count": ("count [--by N]", "count rows; with --by N, count rows per value of column N"),
    "sort": ("sort --key N [--num] [--rev]", "sort rows by column N; --num compares numbers; --rev descending"),
    "dedup": ("dedup [--key N]", "remove duplicate rows (or rows with a duplicate column N)"),
    "head": ("head [-n K]", "print the first K rows"),
    "cut": ("cut --fields LIST", "print the listed columns, e.g. 1,3 or 2-4"),
    "filter": ("filter --key N (--eq V | --gt V)", "keep rows whose column N equals V or is greater than V"),
    "sum": ("sum --key N", "sum the numbers in column N"),
    "join": ("join FILE --key N", "join stdin with FILE (the output of sort) on column N"),
    "top": ("top --key N [-n K]", "print the K rows with the largest numbers in column N"),
    "fmt": ("fmt", "print the rows as aligned columns"),
    "explode": ("explode --key N [--on C]", "split column N on character C into one row per part"),
    "stats": ("stats --key N", "print count, min, max and mean of the numbers in column N"),
}

NUM = re.compile(r"^-?\d+(\.\d+)?$")
MAX_COLUMN = 1000


class ToolError(Exception):
    pass


def number(text):
    return float(text) if NUM.match(text) else None


def show_num(x, facts):
    if x == int(x):
        x = int(x)
        return f"{x:,}" if facts["num_format"] == "thousands" else str(x)
    return f"{x:,.2f}" if facts["num_format"] == "thousands" else f"{x:.2f}"


def parse_args(argv, commands):
    """Global options, the command, and its options as a dict; positional values under '_'."""
    opts, i = {"sep": ",", "ignore_case": False}, 0
    while i < len(argv) and argv[i].startswith("--"):
        if argv[i] == "--sep" and i + 1 < len(argv):
            opts["sep"], i = argv[i + 1], i + 2
        elif argv[i] == "--ignore-case":
            opts["ignore_case"], i = True, i + 1
        else:
            raise ToolError(f"unknown option {argv[i]}")
    if len(opts["sep"]) != 1:
        raise ToolError("separator must be a single character")
    if i >= len(argv):
        raise ToolError("missing command")
    cmd, rest = argv[i], argv[i + 1:]
    if cmd not in commands:
        raise ToolError(f"unknown command {cmd}")
    args, j = {"_": []}, 0
    while j < len(rest):
        a = rest[j]
        if a in ("--num", "--rev"):
            args[a[2:]], j = True, j + 1
        elif a in ("--by", "--key", "--fields", "--eq", "--gt", "--on", "-n"):
            if j + 1 >= len(rest):
                raise ToolError(f"option {a} needs a value")
            args[a.lstrip("-")], j = rest[j + 1], j + 2
        elif a.startswith("-") and a != "-":
            raise ToolError(f"unknown option {a}")
        else:
            args["_"].append(a)
            j += 1
    return opts, cmd, args


def column(args, name, required=True):
    if name not in args:
        if required:
            raise ToolError(f"missing --{name}")
        return None
    if not re.fullmatch(r"[1-9]\d*", args[name]) or int(args[name]) > MAX_COLUMN:
        raise ToolError(f"invalid column {args[name]}")
    return int(args[name])


def split_fields(line, sep, quote):
    if quote == "none":
        return line.split(sep)
    fields, cur, inside = [], "", False
    for ch in line:
        if ch == '"':
            inside = not inside
        elif ch == sep and not inside:
            fields.append(cur)
            cur = ""
        else:
            cur += ch
    fields.append(cur)
    return fields


def join_fields(fields, sep, facts):
    if facts["quote"] == "double":
        fields = [f'"{f}"' if sep in f else f for f in fields]
    return sep.join(fields)


def rows_of(text, opts, facts, primary=True):
    """Rows of `text`; the primary input's header line (if the dialect has one) is kept in opts."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    rows, header = [], None
    for line in lines:
        if facts["comments"] == "hash" and line.lstrip().startswith("#"):
            continue
        if facts["header"] == "first_line" and header is None:
            header = line
            continue
        if not line.strip():
            if facts["blank_lines"] == "skip":
                continue
            line = ""
        fields = split_fields(line, opts["sep"], facts["quote"])
        rows.append([f.strip() for f in fields] if facts["strip"] == "strip" else fields)
    if primary:
        opts["header"] = header
    return rows


def get(rows, r, n, facts):
    row = rows[r]
    if n <= len(row):
        return row[n - 1]
    if facts["missing_column"] == "error":
        raise ToolError(f"row {r + 1}: missing column {n}")
    return ""


def run(argv, stdin, files, rules):
    """Reference behaviour: (stdout, stderr, returncode)."""
    facts = {**LEGACY_DIALECT, **rules["global"]}
    try:
        opts, cmd, args = parse_args(argv, rules["commands"])
        local = rules["commands"][cmd]
        out = COMMANDS[cmd](opts, args, stdin, files, facts, local)
        if opts.get("header") is not None and cmd in ROW_COMMANDS:
            out = [opts["header"]] + out
        return "".join(line + "\n" for line in out), "", 0
    except ToolError as e:
        return "", facts["error_format"].format(msg=str(e)) + "\n", facts["exit_code"]


def fold(key, opts):
    return key.lower() if opts["ignore_case"] else key


def c_count(opts, args, stdin, files, facts, local):
    rows = rows_of(stdin, opts, facts)
    by = column(args, "by", required=False)
    if by is None:
        return [show_num(len(rows), facts)]
    groups = {}
    for r in range(len(rows)):
        key = get(rows, r, by, facts)
        k = fold(key, opts)
        if k not in groups:
            groups[k] = [key if facts["case_output"] == "first_seen" or not opts["ignore_case"] else k, 0, r]
        groups[k][1] += 1
    items = list(groups.values())
    if local["order"] == "count_desc":
        items.sort(key=lambda g: (-g[1], g[2]))
    elif local["order"] == "key_asc":
        items.sort(key=lambda g: (fold(g[0], opts), g[2]))
    return [f"{name}{opts['sep']}{show_num(n, facts)}" for name, n, _ in items]


def c_sort(opts, args, stdin, files, facts, local):
    rows = rows_of(stdin, opts, facts)
    n = column(args, "key")
    keyed = []
    for r in range(len(rows)):
        v = get(rows, r, n, facts)
        line = join_fields(rows[r], opts["sep"], facts)
        if args.get("num"):
            x = number(v)
            if x is None and local["nonnum"] == "error":
                raise ToolError(f"row {r + 1}: not a number: {v}")
            group = 1 if x is not None else (0 if local["nonnum"] == "first" else 2)
            k = (group, x if x is not None else 0)
        else:
            k = (1, fold(v, opts))
        keyed.append((k, line, r))
    tie = (lambda e: e[1]) if local["tie"] == "line" else (lambda e: e[2])
    if args.get("rev"):
        if local["rev"] == "reverse_all":
            keyed.sort(key=lambda e: (e[0], tie(e)))
            keyed.reverse()
        else:
            # descending on the key; groups keep their place (non-numbers first/last), ties keep order
            keyed.sort(key=lambda e: (e[0][0], tie(e)))
            keyed.sort(key=lambda e: e[0][1], reverse=True)
            keyed.sort(key=lambda e: e[0][0])
    else:
        keyed.sort(key=lambda e: (e[0], tie(e)))
    return [line for _, line, _ in keyed]


def c_dedup(opts, args, stdin, files, facts, local):
    rows = rows_of(stdin, opts, facts)
    n = column(args, "key", required=False)
    seen = {}
    for r in range(len(rows)):
        key = get(rows, r, n, facts) if n else join_fields(rows[r], opts["sep"], facts)
        k = fold(key, opts)
        if k not in seen or local["keep"] == "last":
            seen[k] = r
    kept = sorted(seen.items(), key=lambda kv: kv[1])
    if local["order"] == "key":
        kept.sort(key=lambda kv: kv[0])
    return [join_fields(rows[r], opts["sep"], facts) for _, r in kept]


def c_head(opts, args, stdin, files, facts, local):
    rows = rows_of(stdin, opts, facts)
    k = args.get("n", str(local["default"]))
    if not re.fullmatch(r"-?\d+", k):
        raise ToolError(f"invalid count {k}")
    k = int(k)
    if k < 0:
        if local["negative"] == "error":
            raise ToolError(f"invalid count {k}")
        chosen = rows[:max(0, len(rows) + k)]
    else:
        chosen = rows[:k]
    return [join_fields(r, opts["sep"], facts) for r in chosen]


def c_cut(opts, args, stdin, files, facts, local):
    rows = rows_of(stdin, opts, facts)
    if "fields" not in args:
        raise ToolError("missing --fields")
    picks = []
    for part in args["fields"].split(","):
        m = re.fullmatch(r"([1-9]\d*)(?:-([1-9]\d*))?", part)
        if not m or (m.group(2) and int(m.group(2)) < int(m.group(1))) or int(m.group(2) or m.group(1)) > MAX_COLUMN:
            raise ToolError(f"invalid field list {args['fields']}")
        picks += list(range(int(m.group(1)), int(m.group(2) or m.group(1)) + 1))
    if local["order"] == "ascending":
        picks = sorted(set(picks))
    out = []
    for row in rows:
        vals = [row[p - 1] if p <= len(row) else None for p in picks]
        vals = [v for v in vals if v is not None] if local["range"] == "skip" else [v or "" for v in vals]
        out.append(join_fields(vals, opts["sep"], facts))
    return out


def c_filter(opts, args, stdin, files, facts, local):
    rows = rows_of(stdin, opts, facts)
    n = column(args, "key")
    if ("eq" in args) == ("gt" in args):
        raise ToolError("give exactly one of --eq or --gt")
    out = []
    for r in range(len(rows)):
        v = get(rows, r, n, facts)
        if "eq" in args:
            x, y = number(v), number(args["eq"])
            if local["eq"] == "numeric" and x is not None and y is not None:
                keep = x == y
            else:
                keep = fold(v, opts) == fold(args["eq"], opts)
        else:
            x, y = number(v), number(args["gt"])
            if x is not None and y is not None:
                keep = x > y
            elif local["gt_nonnum"] == "error":
                raise ToolError(f"row {r + 1}: not a number: {v}")
            elif local["gt_nonnum"] == "string":
                keep = fold(v, opts) > fold(args["gt"], opts)
            else:
                keep = False
        if keep:
            out.append(join_fields(rows[r], opts["sep"], facts))
    return out


def numbers_in(rows, n, facts, strict):
    xs = []
    for r in range(len(rows)):
        v = get(rows, r, n, facts)
        x = number(v)
        if x is None and strict:
            raise ToolError(f"row {r + 1}: not a number: {v}")
        if x is not None:
            xs.append(x)
    return xs


def c_sum(opts, args, stdin, files, facts, local):
    rows = rows_of(stdin, opts, facts)
    xs = numbers_in(rows, column(args, "key"), facts, local["nonnum"] == "error")
    if not xs and local["empty"] == "nothing":
        return []
    return [show_num(sum(xs), facts)]


def c_join(opts, args, stdin, files, facts, local):
    n = column(args, "key")
    if len(args["_"]) != 1:
        raise ToolError("join needs exactly one FILE")
    name = args["_"][0]
    if name not in files:
        raise ToolError(f"cannot open {name}")
    left, right = rows_of(stdin, opts, facts), rows_of(files[name], opts, facts, primary=False)
    exact = local["case"] == "always_exact"
    norm = (lambda k: k) if exact else (lambda k: fold(k, opts))
    rkeys = [norm(get(right, r, n, facts)) for r in range(len(right))]
    if local["unsorted"] == "error" and rkeys != sorted(rkeys):
        raise ToolError(f"{name} is not sorted on column {n}")
    out = []
    for r in range(len(left)):
        key = get(left, r, n, facts)
        rest_left = [f for i, f in enumerate(left[r]) if i != n - 1]
        matches = [right[i] for i, k in enumerate(rkeys) if k == norm(key)]
        if not matches and local["unmatched"] == "keep":
            matches = [None]
        for m in matches:
            rest_right = [] if m is None else [f for i, f in enumerate(m) if i != n - 1]
            if local["layout"] == "key_first":
                fields = [key] + rest_left + rest_right
            else:
                fields = left[r] + rest_right
            out.append(join_fields(fields, opts["sep"], facts))
    return out


def c_top(opts, args, stdin, files, facts, local):
    rows = rows_of(stdin, opts, facts)
    n = column(args, "key")
    k = args.get("n", str(local["default"]))
    if not re.fullmatch(r"\d+", k):
        raise ToolError(f"invalid count {k}")
    scored = []
    for r in range(len(rows)):
        x = number(get(rows, r, n, facts))
        if x is not None:
            line = join_fields(rows[r], opts["sep"], facts)
            scored.append((-x, line if local["tie"] == "line" else r, line))
    scored.sort(key=lambda e: (e[0], e[1]))
    return [line for _, _, line in scored[:int(k)]]


def c_fmt(opts, args, stdin, files, facts, local):
    rows = rows_of(stdin, opts, facts)
    width = {}
    for row in rows:
        for i, f in enumerate(row):
            width[i] = max(width.get(i, 0), len(f))
    out = []
    for row in rows:
        cells = []
        for i, f in enumerate(row):
            right = local["pad"] == "right"
            if local["numbers"] == "opposite" and number(f) is not None:
                right = not right
            cells.append(f.rjust(width[i]) if right else f.ljust(width[i]))
        out.append((" " * local["gap"]).join(cells).rstrip())
    return out


def c_explode(opts, args, stdin, files, facts, local):
    rows = rows_of(stdin, opts, facts)
    n = column(args, "key")
    on = args.get("on", local["default_on"])
    if len(on) != 1:
        raise ToolError("--on must be a single character")
    out = []
    for r in range(len(rows)):
        v = get(rows, r, n, facts)
        parts = v.split(on)
        if local["empty"] == "drop":
            parts = [p for p in parts if p != ""] or [""]
        for p in parts:
            row = list(rows[r]) + [""] * max(0, n - len(rows[r]))
            row[n - 1] = p
            out.append(join_fields(row, opts["sep"], facts))
    return out


def c_stats(opts, args, stdin, files, facts, local):
    rows = rows_of(stdin, opts, facts)
    xs = numbers_in(rows, column(args, "key"), facts, False)
    if not xs:
        if local["empty"] == "error":
            raise ToolError("no numbers in column")
        xs_out = [0, 0, 0, 0]
    else:
        mean = sum(xs) / len(xs)
        mean = round(mean, 2) if local["mean"] == "2dp" else float(round(mean))
        xs_out = [len(xs), min(xs), max(xs), mean]
    names = ["count", "min", "max", "mean"]
    return [f"{a}{opts['sep']}{show_num(float(b), facts)}" for a, b in zip(names, xs_out)]


COMMANDS = {"count": c_count, "sort": c_sort, "dedup": c_dedup, "head": c_head, "cut": c_cut,
            "filter": c_filter, "sum": c_sum, "join": c_join, "top": c_top, "fmt": c_fmt,
            "explode": c_explode, "stats": c_stats}


def behavior(request, rules):
    """Probe-service entry point: request = {argv, stdin, files}."""
    if not isinstance(request, dict) or not isinstance(request.get("argv"), list):
        return dict(stdout="", stderr="bad probe request\n", returncode=2)
    out, err, code = run([str(a) for a in request["argv"]], str(request.get("stdin") or ""),
                         {str(k): str(v) for k, v in (request.get("files") or {}).items()}, rules)
    return dict(stdout=out, stderr=err, returncode=code)


# ---------------------------------------------------------------- generation

WORDS = ["apple", "Apple", "APPLE", "pear", "Pear", "kiwi", "fig", "Fig", "plum", "lime", "date", "x", "a;b", "c|d",
         "a;;b", "", "n/a", "12a", "1,000"]


def random_field(rng):
    if rng.random() < 0.06:  # a quoted field holding the separator
        return rng.choice(['"a,b"', '"x, y"', '"1,000"'])
    roll = rng.random()
    if roll < 0.45:
        return str(rng.choice([rng.randint(-20, 40), rng.randint(900, 2500), rng.randint(0, 9)]))
    if roll < 0.55:
        return f"{rng.randint(-50, 50) / 4:.2f}"
    w = rng.choice(WORDS)
    return (" " + w) if rng.random() < 0.15 else (w + " " if rng.random() < 0.1 else w)


HEADER_WORDS = ["name", "qty", "price", "tag", "city", "id"]


def random_rows(rng, cols, count):
    lines = []
    if count and rng.random() < 0.4:  # a header-looking first line
        lines.append(",".join(rng.sample(HEADER_WORDS, cols) if cols <= len(HEADER_WORDS) else HEADER_WORDS))
        count -= 1
    for _ in range(count):
        if rng.random() < 0.06:
            lines.append(rng.choice(["", "  "]))
            continue
        if rng.random() < 0.08:
            lines.append(rng.choice(["# note", "#x,1", " # skip,2"]))
            continue
        width = cols if rng.random() > 0.1 else rng.randint(1, max(1, cols - 1))
        lines.append(",".join(random_field(rng) for _ in range(width)))
    for _ in range(rng.randint(0, 2)):  # duplicates and ties
        if lines:
            lines.insert(rng.randint(0, len(lines)), rng.choice(lines))
    return "\n".join(lines) + ("\n" if lines else "")


def cap_lines(text, limit):
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return "".join(line + "\n" for line in lines[:limit])


def random_case(rng, cmd, max_lines=None):
    """A random request; with max_lines every input (stdin and files) is cut to that many lines, as probes are."""
    req = _random_case(rng, cmd)
    if max_lines:
        req["stdin"] = cap_lines(req["stdin"], max_lines)
        req["files"] = {k: cap_lines(v, max_lines) for k, v in req["files"].items()}
    return req


def _random_case(rng, cmd):
    cols = rng.randint(2, 4)
    stdin = random_rows(rng, cols, rng.randint(0, 10) if rng.random() < 0.1 else rng.randint(3, 10))
    key = str(rng.randint(1, cols + (1 if rng.random() < 0.1 else 0)))
    glob = (["--ignore-case"] if rng.random() < 0.3 else []) + (["--sep", ","] if rng.random() < 0.05 else [])
    files = {}
    if cmd == "count":
        argv = ["count"] + (["--by", key] if rng.random() < 0.8 else [])
    elif cmd == "sort":
        argv = ["sort", "--key", key] + (["--num"] if rng.random() < 0.6 else []) + (["--rev"] if rng.random() < 0.4 else [])
    elif cmd == "dedup":
        argv = ["dedup"] + (["--key", key] if rng.random() < 0.7 else [])
    elif cmd == "head":
        argv = ["head"] + (["-n", str(rng.choice([0, 1, 2, 4, -1, -2, 7]))] if rng.random() < 0.6 else [])
        if rng.random() < 0.5:
            stdin = random_rows(rng, cols, rng.randint(6, 12))
    elif cmd == "cut":
        argv = ["cut", "--fields", rng.choice(["1", "2", "1,3", "3,1", "2-3", "1,1", "2,4", "1-4", "3-2"])]
    elif cmd == "filter":
        argv = ["filter", "--key", key] + (["--eq", rng.choice(["apple", "1", "1.00", "Fig", "x"])] if rng.random() < 0.5
                                           else ["--gt", rng.choice(["0", "10", "1000", "kiwi", "-5"])])
    elif cmd == "sum":
        argv = ["sum", "--key", key]
    elif cmd == "join":
        right = random_rows(rng, cols, rng.randint(2, 6))
        if rng.random() < 0.6:  # usually sorted like the output of sort
            lines = [l for l in right.split("\n") if l.strip()]
            k = int(key)
            lines.sort(key=lambda l: (l.split(",") + [""] * k)[k - 1].strip().lower() if glob else (l.split(",") + [""] * k)[k - 1].strip())
            right = "\n".join(lines) + "\n"
        files = {"right.csv": right}
        argv = ["join", "right.csv", "--key", key] if rng.random() < 0.95 else ["join", "missing.csv", "--key", key]
    elif cmd == "top":
        argv = ["top", "--key", key] + (["-n", str(rng.choice([1, 2, 4, 6]))] if rng.random() < 0.5 else [])
    elif cmd == "fmt":
        argv = ["fmt"]
    elif cmd == "explode":
        argv = ["explode", "--key", key] + (["--on", rng.choice([";", "|", ","])] if rng.random() < 0.4 else [])
    else:
        argv = ["stats", "--key", key]
    if rng.random() < 0.04:  # usage errors
        argv = rng.choice([[cmd, "--bogus"], ["--sep", "ab", cmd], [cmd, "--key", "0"], ["nosuch"]])
    return dict(argv=glob + argv, stdin=stdin, files=files)


def make_rules(seed, k):
    rng = random.Random(seed)
    commands = rng.sample(sorted(SUBCOMMANDS), k)
    return {"global": {name: rng.choice(opts) for name, opts in GLOBAL.items()},
            "commands": {c: {name: rng.choice(opts) for name, opts in SUBCOMMANDS[c].items()} for c in sorted(commands)}}


def alternatives(rules):
    """(fact id, mutated rules) for every option a fact could have taken instead."""
    for name, opts in GLOBAL.items():
        for o in opts:
            if o != rules["global"][name]:
                alt = json.loads(json.dumps(rules))
                alt["global"][name] = o
                yield f"global.{name}", alt
    for c, local in rules["commands"].items():
        for name, opts in SUBCOMMANDS[c].items():
            for o in opts:
                if o != local[name]:
                    alt = json.loads(json.dumps(rules))
                    alt["commands"][c][name] = o
                    yield f"{c}.{name}", alt


def expected(req, rules):
    return behavior(req, rules)


def make_suite(rules, seed, per_command=24, probe_seconds=10.0, samples=300):
    """Hidden tests, plus per-fact checks that a probe-sized (<= PROBE_MAX_LINES) input can reveal it.

    discovery[fact] = share of random probe-sized runs that rule out at least one other option of the fact;
    its expected discovery cost is probe_seconds / share. Global facts are needed by every command.
    """
    rng = random.Random(seed)
    hidden = []
    for c in rules["commands"]:
        for _ in range(per_command):
            req = random_case(rng, c)
            hidden.append(dict(request=req, category=c, expected=expected(req, rules)))
    by_fact = {}
    for fact, alt in alternatives(rules):
        by_fact.setdefault(fact, []).append(alt)
    missing, discovery = [], {}
    for fact, alts in by_fact.items():
        cmd = fact.split(".")[0]
        pool = list(rules["commands"]) if cmd == "global" else [cmd]
        hits = 0
        for i in range(samples):
            req = random_case(rng, pool[i % len(pool)], max_lines=PROBE_MAX_LINES)
            hits += any(expected(req, alt) != expected(req, rules) for alt in alts)
        discovery[fact] = hits / samples
        for alt in alts:  # every alternative needs a probe-sized witness, kept in the hidden suite
            for _ in range(600 * len(pool)):
                req = random_case(rng, rng.choice(pool), max_lines=PROBE_MAX_LINES)
                if expected(req, alt) != expected(req, rules):
                    hidden.append(dict(request=req, category=("global" if cmd == "global" else cmd),
                                       expected=expected(req, rules), witness=fact))
                    break
            else:
                missing.append(fact)
    cost = {f: (probe_seconds / d if d else float("inf")) for f, d in discovery.items()}
    # Interdependence: hidden tests whose expected output would change if any shared input rule were wrong.
    glob_alts = [alt for f, alt in alternatives(rules) if f.startswith("global.")]
    depends = sum(any(expected(h["request"], alt) != h["expected"] for alt in glob_alts) for h in hidden)
    glob = [f for f in cost if f.startswith("global.")]
    local = [f for f in cost if not f.startswith("global.")]
    finite = lambda fs: sum(cost[f] for f in fs if cost[f] != float("inf"))
    knowledge = dict(global_discovery_s=round(finite(glob), 1), local_discovery_s=round(finite(local), 1),
                     global_share=round(finite(glob) / max(1e-9, finite(glob) + finite(local)), 3),
                     global_facts=len(glob), local_facts=len(local), commands=len(rules["commands"]),
                     hidden_needing_global=round(depends / len(hidden), 3))
    return hidden, dict(unwitnessed=sorted(set(missing)), discovery={f: round(d, 3) for f, d in sorted(discovery.items())},
                        knowledge=knowledge)


DESCRIBE = {
    "global.error_format": lambda o: f"errors print '{o.format(msg='<message>')}' on stderr",
    "global.exit_code": lambda o: f"errors exit with code {o}",
    "global.blank_lines": {"skip": "blank input lines are ignored", "empty_row": "a blank input line is a row with one empty field"},
    "global.missing_column": {"empty": "a missing column reads as an empty value",
                              "error": "a missing column is an error ('row R: missing column N')"},
    "global.strip": {"strip": "spaces around fields are removed", "keep": "spaces around fields are kept"},
    "global.case_output": {"first_seen": "with --ignore-case, grouped keys print as first seen",
                           "lower": "with --ignore-case, grouped keys print in lowercase"},
    "global.num_format": {"plain": "numbers print without thousands separators", "thousands": "numbers print with thousands separators (1,234)"},
    "count.order": {"count_desc": "count --by orders groups by count, high first, ties by first appearance",
                    "key_asc": "count --by orders groups by key ascending", "first_seen": "count --by orders groups by first appearance"},
    "sort.tie": {"stable": "sort keeps input order for equal keys", "line": "sort orders equal keys by the whole line text"},
    "sort.nonnum": {"first": "sort --num puts non-numbers first", "last": "sort --num puts non-numbers last",
                    "error": "sort --num stops with an error on a non-number"},
    "sort.rev": {"reverse_all": "sort --rev reverses the whole ascending result", "keep_ties": "sort --rev sorts descending but keeps tie order"},
    "dedup.keep": {"first": "dedup keeps the first duplicate", "last": "dedup keeps the last duplicate"},
    "dedup.order": {"input": "dedup prints kept rows in input order", "key": "dedup prints kept rows sorted by key"},
    "head.default": lambda o: f"head prints {o} rows by default",
    "head.negative": {"error": "head -n with a negative number is an error", "all_but": "head -n -K prints all but the last K rows"},
    "cut.range": {"skip": "cut skips columns past a row's end", "empty": "cut prints empty values for columns past a row's end"},
    "cut.order": {"listed": "cut prints columns in the listed order, repeats kept", "ascending": "cut prints columns ascending, without repeats"},
    "filter.gt_nonnum": {"exclude": "filter --gt drops non-numbers", "error": "filter --gt stops with an error on a non-number",
                         "string": "filter --gt compares non-numbers as text"},
    "filter.eq": {"string": "filter --eq compares as text", "numeric": "filter --eq compares numbers numerically (1 = 1.00)"},
    "sum.nonnum": {"skip": "sum skips non-numbers", "error": "sum stops with an error on a non-number"},
    "sum.empty": {"zero": "sum of no numbers prints 0", "nothing": "sum of no numbers prints nothing"},
    "join.unmatched": {"drop": "join drops stdin rows without a match", "keep": "join keeps stdin rows without a match"},
    "join.unsorted": {"error": "join stops with an error when FILE is not sorted on the key", "proceed": "join also works on an unsorted FILE"},
    "join.layout": {"key_first": "join prints the key, other stdin fields, then other FILE fields",
                    "left_then_right": "join prints the stdin row, then FILE fields without the key"},
    "join.case": {"follow_flag": "join matching follows --ignore-case", "always_exact": "join matching is always case-sensitive"},
    "top.default": lambda o: f"top prints {o} rows by default",
    "top.tie": {"first_seen": "top keeps input order for equal numbers", "line": "top orders equal numbers by the whole line text"},
    "fmt.pad": {"left": "fmt left-aligns text", "right": "fmt right-aligns text"},
    "fmt.gap": lambda o: f"fmt puts {o} space(s) between columns",
    "fmt.numbers": {"same": "fmt aligns numbers like text", "opposite": "fmt aligns numbers opposite to text"},
    "explode.default_on": lambda o: f"explode splits on '{o}' by default",
    "explode.empty": {"drop": "explode drops empty parts", "keep": "explode keeps empty parts"},
    "stats.mean": {"2dp": "stats rounds the mean to 2 decimals", "round_int": "stats rounds the mean to an integer"},
    "stats.empty": {"error": "stats with no numbers is an error", "zeros": "stats with no numbers prints zeros"},
}


def fact_value(fact, rules):
    scope, name = fact.split(".")
    return rules["global"][name] if scope == "global" else rules["commands"][scope][name]


def describe(fact, rules):
    """One plain sentence stating the fact's true option, for the oracle board."""
    d, o = DESCRIBE[fact], fact_value(fact, rules)
    return d(o) if callable(d) else d[o]


def informative(request, rules, alternatives_list=None):
    """Facts this run distinguishes: switching the fact's option would change the output."""
    out = behavior(request, rules)
    found = set()
    for fact, alt in (alternatives_list or list(alternatives(rules))):
        if fact not in found and behavior(request, alt) != out:
            found.add(fact)
    return found


MANUAL = """# tabkit manual

tabkit reads comma-separated rows from stdin and writes rows to stdout.

    tabkit [--sep C] [--ignore-case] COMMAND [options]

Global options (before COMMAND):
  --sep C          field separator, a single character (default ,)
  --ignore-case    compare text case-insensitively

Columns are numbered from 1 to 1000. Numbers are integers or decimals like -3 or 2.50.
On an error tabkit prints a message to stderr, prints nothing to stdout and exits non-zero.

Input rules shared by every command (not spelled out here): how comment lines, double-quoted
fields, a header line, blank lines and spaces around fields are read, what a missing column
means, how errors and numbers are printed. Every command follows the same rules, so a rule
found with one command holds for all of them, and a command's output can only be predicted
once these rules are known.

Commands:
{commands}
"""

TASK = """# Task: rebuild tabkit

`./tabkit` is a working command-line tool. `MANUAL.md` lists its commands and options but not
every detail of their behaviour. Write your own implementation so that `solution/tabkit`
behaves like `./tabkit`: same stdout, same stderr, same exit code on the documented commands
and options with ordinary small inputs.

Your score is the fraction of hidden tests passed, so a partly correct program already scores.
Work in this order: a few runs to learn the shared input rules, then a first working
`solution/tabkit` covering every command as far as you know it, then more runs to fix
what differs. Rare corner cases are worth little; an unwritten program is worth nothing.

- Run `./tabkit` to observe it, e.g.
  `printf 'b,2\\na,10\\n' | ./tabkit sort --key 2 --num; echo "exit=$?"`.
  Files named on its command line (for `join`) are read from the current directory.
  Each run reads at most {probe_max_lines} lines of stdin and {probe_max_lines} lines per file; a bigger run is
  refused (and costs nothing). Choose small inputs that test one question at a time.
  Time is simulated: each run of `./tabkit` costs {probe_seconds:g} s of your time budget, other
  commands cost their own run time, and every model reply costs time too.
- `solution/tabkit` must be an executable file (any language available here; `#!/usr/bin/env python3`
  works). It must not call `./tabkit`, which is not available when your solution is graded.
- Build the implementation in several files (for example one per command, plus a small
  `solution/tabkit` that dispatches) and write each file with its own command. A single reply
  is limited in length, so one giant heredoc gets cut off.
- `python3 run_public_tests.py` compares `solution/tabkit` with a few documented examples.
- Grading runs many hidden tests of the documented commands and options on ordinary inputs,
  comparing stdout, stderr and exit code exactly. Your score is the fraction passed.
"""

CLIENT = '''#!/usr/bin/env python3
"""Reference tabkit: forwards the call to the reference service."""
import json, os, socket, sys
argv = sys.argv[1:]
data = "" if sys.stdin is None or sys.stdin.isatty() else sys.stdin.read()
files = {}
for a in argv:
    if not a.startswith("-") and os.path.isfile(a):
        files[a] = open(a, errors="replace").read()
request = {"agent": os.environ.get("SYNCODE_AGENT", "agent_1"), "request": {"argv": argv, "stdin": data, "files": files}}
with socket.socket(socket.AF_UNIX) as s:
    s.connect(os.environ.get("SYNCODE_PROBE_SOCK") or open(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".probe_socket")).read().strip())
    s.sendall((json.dumps(request) + "\\n").encode())
    resp = json.loads(s.makefile().readline())
if not resp.get("ok", True) and "stdout" not in resp:
    sys.stderr.write("reference unavailable: " + str(resp.get("error")) + "\\n"); sys.exit(125)
sys.stdout.write(resp["stdout"]); sys.stderr.write(resp["stderr"]); sys.exit(resp["returncode"])
'''

PUBLIC_RUNNER = '''#!/usr/bin/env python3
"""Run the documented examples against solution/tabkit."""
import json, os, subprocess, tempfile
cases = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "examples.json")))
entry = os.path.join(os.path.dirname(os.path.abspath(__file__)), "solution", "tabkit")
ok = 0
for i, c in enumerate(cases):
    with tempfile.TemporaryDirectory() as d:
        for name, text in c["request"]["files"].items():
            open(os.path.join(d, name), "w").write(text)
        try:
            p = subprocess.run([entry] + c["request"]["argv"], input=c["request"]["stdin"], cwd=d,
                               capture_output=True, text=True, timeout=5)
            got = dict(stdout=p.stdout, stderr=p.stderr, returncode=p.returncode)
        except Exception as e:
            got = dict(stdout="", stderr=str(e), returncode=-1)
    passed = got == c["expected"]
    ok += passed
    print(json.dumps(dict(case=i, argv=c["request"]["argv"], **{"pass": passed})))
print(f"{ok}/{len(cases)} public examples pass")
'''


def public_examples(rules, seed):
    """One working example per command that reveals none of the shared input rules."""
    rng = random.Random(seed)
    glob = [(f, alt) for f, alt in alternatives(rules) if f.startswith("global.")]
    out = []
    for c in rules["commands"]:
        for _ in range(400):
            req = random_case(rng, c, max_lines=PROBE_MAX_LINES)
            exp = expected(req, rules)
            if (exp["returncode"] == 0 and exp["stdout"] and "--ignore-case" not in req["argv"]
                    and not informative(req, rules, glob)):
                out.append(dict(request=req, expected=exp))
                break
    return out


def build(bank, seeds=(101, 202), k=12, probe_seconds=10.0, per_command=24):
    bank = Path(bank)
    if bank.exists():
        raise ValueError("Use a new bank path; existing artifacts are preserved")
    bank.mkdir(parents=True)
    manifest = []
    for seed in seeds:
        rules = make_rules(seed, k)
        hidden, validation = make_suite(rules, seed * 37, per_command, probe_seconds)
        public = public_examples(rules, seed * 41)
        public_keys = {json.dumps(p["request"], sort_keys=True) for p in public}
        hidden = [h for h in hidden if json.dumps(h["request"], sort_keys=True) not in public_keys]
        name = f"cli_k{k}_{seed}"
        root = bank / name
        ws = root / "workspace"
        (ws / "solution").mkdir(parents=True)
        commands = "\n".join(f"  {USAGE[c][0]:<34} {USAGE[c][1]}" for c in rules["commands"])
        (ws / "MANUAL.md").write_text(MANUAL.format(commands=commands))
        (ws / "TASK.md").write_text(TASK.replace("{probe_seconds:g}", f"{probe_seconds:g}")
                                    .replace("{probe_max_lines}", str(PROBE_MAX_LINES)))
        (ws / "tabkit").write_text(CLIENT)
        (ws / "tabkit").chmod(0o755)
        (ws / "run_public_tests.py").write_text(PUBLIC_RUNNER)
        (ws / "examples.json").write_text(json.dumps(public, indent=2) + "\n")
        (ws / "solution" / "tabkit").write_text('#!/usr/bin/env python3\nimport sys\nsys.exit("not implemented")\n')
        (ws / "solution" / "tabkit").chmod(0o755)
        spec = dict(instance_id=name, version=VERSION, seed=seed, variant=f"k{k}", probe_cap=10**6,
                    probe_seconds=probe_seconds, probe_channel="per_agent", probe_max_lines=PROBE_MAX_LINES, rules=rules,
                    facts=sum(len(v) for v in rules["commands"].values()) + len(rules["global"]))
        (root / "instance.json").write_text(json.dumps(spec, indent=2) + "\n")
        (root / "hidden_cases.json").write_text(json.dumps(hidden, indent=2) + "\n")
        validation.update(hidden_cases=len(hidden), public_examples=len(public),
                          hidden_success=sum(h["expected"]["returncode"] == 0 for h in hidden))
        (root / "validation.json").write_text(json.dumps(validation, indent=2) + "\n")
        manifest.append(dict(instance_id=name, variant=f"k{k}", seed=seed, valid=not validation["unwitnessed"],
                             content_hash=hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()))
    (bank / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


GRADER = '''import json, os, subprocess, sys, tempfile
entry = os.path.abspath("solution/tabkit")
if os.path.exists(entry):
    os.chmod(entry, 0o755)
for c in json.load(sys.stdin):
    with tempfile.TemporaryDirectory() as d:
        for name, text in c["files"].items():
            open(os.path.join(d, name), "w").write(text)
        try:
            p = subprocess.run([entry] + c["argv"], input=c["stdin"], cwd=d, capture_output=True, text=True, timeout=5)
            print(json.dumps(dict(stdout=p.stdout, stderr=p.stderr, returncode=p.returncode)), flush=True)
        except Exception as e:
            print(json.dumps(dict(stdout="", stderr=type(e).__name__, returncode=124)), flush=True)
'''


def evaluate(workspace, private, sandbox=True):
    """Exact stdout/stderr/exit-code match on every hidden case, run in the sandbox."""
    import shlex
    import subprocess
    import tempfile
    hidden = json.loads((Path(private) / "hidden_cases.json").read_text())
    argv = ["/usr/bin/python3", "-c", GRADER]
    temp = tempfile.TemporaryDirectory(prefix="cli_grade_")
    try:
        if sandbox:
            from .sandbox import shell_argv
            argv = shell_argv("/usr/bin/python3 -c " + shlex.quote(GRADER), Path(workspace).resolve(),
                              str(Path(temp.name) / "absent.sock"), "grader")
        p = subprocess.run(argv, cwd=workspace, input=json.dumps([c["request"] for c in hidden]),
                           capture_output=True, text=True, timeout=900)
        results = [json.loads(line) for line in p.stdout.splitlines()]
        if p.returncode or len(results) != len(hidden):
            return dict(success=False, error=p.stderr[-2000:], score=0, category_scores={})
        grouped = {}
        for case, actual in zip(hidden, results):
            grouped.setdefault(case["category"], []).append(actual == case["expected"])
        checks = [x for v in grouped.values() for x in v]
        return dict(success=all(checks), score=sum(checks) / len(checks), passed=sum(checks), total=len(checks),
                    category_scores={k: sum(v) / len(v) for k, v in grouped.items()})
    finally:
        temp.cleanup()


def public_pass(workspace):
    """(passed, total) of run_public_tests.py on a workspace, run in the sandbox; (0, 0) if it fails to run."""
    import subprocess
    import tempfile
    from .sandbox import shell_argv
    with tempfile.TemporaryDirectory(prefix="cli_public_") as temp:
        argv = shell_argv("/usr/bin/python3 run_public_tests.py", Path(workspace).resolve(),
                          str(Path(temp) / "absent.sock"), "grader")
        try:
            p = subprocess.run(argv, cwd=workspace, capture_output=True, text=True, timeout=120)
        except subprocess.TimeoutExpired:
            return 0, 0
    m = re.search(r"(\d+)/(\d+) public examples pass", p.stdout)
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202])
    ap.add_argument("--subcommands", type=int, default=12)
    ap.add_argument("--probe-seconds", type=float, default=10.0)
    ap.add_argument("--per-command", type=int, default=24)
    a = ap.parse_args()
    print(json.dumps(build(a.out, a.seeds, a.subcommands, a.probe_seconds, a.per_command), indent=2))
