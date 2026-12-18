"""Small black-box program reconstruction tasks. Standard library, Python 3.9+.

The bank is evaluator-only. Agents receive documentation, examples and a query
client; implementations are graded only through main.py's process interface.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import inspect
import json
import math
from pathlib import Path
import random
import shutil
import socketserver
import subprocess
import tempfile
import threading
import time

VERSION = "program_rebuild_v1"
VARIANTS = ("local", "coupled", "exceptions")


def behavior(request, rules):
    """Observable interpreter. No source of randomness or environment dependence."""
    def error(message):
        return {"stdout": "", "stderr": json.dumps({"error": message}, sort_keys=True) + "\n", "returncode": 2}

    def rounded(x):
        if rules["rounding"] == "floor":
            return math.floor(x)
        if rules["rounding"] == "trunc":
            return int(x)
        return round(x)

    if not isinstance(request, dict):
        return error("invalid_request")
    if request.get("operation", "report") != "report":
        return error("unknown_operation")
    config, options = request.get("config", {}), request.get("options", {})
    if not isinstance(config, dict) or not isinstance(options, dict):
        return error("invalid_config")
    settings = {"lo": 10, "hi": 50, "dedup": True, "sort": "key"}
    for layer in ((config, options) if rules["precedence"] == "options" else (options, config)):
        settings.update(layer)
    if (type(settings["lo"]) is not int or type(settings["hi"]) is not int
            or settings["lo"] > settings["hi"] or type(settings["dedup"]) is not bool
            or settings["sort"] not in ("key", "value")):
        return error("invalid_config")
    sources = request.get("sources", {})
    if not isinstance(sources, dict) or any(k not in rules["sources"] for k in sources):
        return error("invalid_source")
    rates = request.get("rates", {"USD": [1, 1]})
    if not isinstance(rates, dict) or any(not isinstance(v, list) or len(v) != 2
            or any(type(x) is not int for x in v) or v[1] <= 0 for v in rates.values()):
        return error("invalid_rates")
    records = []
    for name in rules["sources"]:
        rows = sources.get(name, [])
        if not isinstance(rows, list):
            return error("invalid_record")
        profile = rules["profiles"][name]
        for r in rows:
            valid = (isinstance(r, dict) and isinstance(r.get("tenant"), str) and r["tenant"]
                     and isinstance(r.get("id"), str) and r["id"]
                     and isinstance(r.get("cur"), str) and r["cur"]
                     and type(r.get("ts")) is int and type(r.get("amt")) is int)
            if not valid:
                if rules["invalid"] == "error":
                    return error("invalid_record")
                continue
            row = dict(r)
            row["tenant"] = row["tenant"].upper() if profile["case"] == "upper" else row["tenant"].lower()
            row["cur"] = row["cur"].upper()
            if row["amt"] < 0:
                if profile["negative"] == "drop":
                    continue
                if profile["negative"] == "abs":
                    row["amt"] = -row["amt"]
            records.append(row)

    def window(rows):
        return [r for r in rows
                if (r["ts"] >= settings["lo"] if rules["lo_inclusive"] else r["ts"] > settings["lo"])
                and (r["ts"] <= settings["hi"] if rules["hi_inclusive"] else r["ts"] < settings["hi"])]

    def dedup(rows):
        if not settings["dedup"]:
            return rows
        chosen = {}
        for i, r in enumerate(rows):
            key = r["id"] if rules["identity"] == "id" else (r["tenant"], r["id"])
            if key not in chosen or rules["keep"] == "last" or (
                    rules["keep"] == "latest" and r["ts"] > rows[chosen[key]]["ts"]):
                chosen[key] = i
        return [rows[i] for i in sorted(chosen.values())]

    records = window(dedup(records)) if rules["order"] == "dedup_first" else dedup(window(records))
    totals = {}
    for r in records:
        rate = rates.get(r["cur"])
        if rate is None:
            if rules["unknown_currency"] == "error":
                return error("unknown_currency")
            continue
        value = Fraction(r["amt"] * rate[0], rate[1])
        if rules["round_stage"] == "record":
            value = rounded(value)
        totals[r["tenant"]] = totals.get(r["tenant"], 0) + value
    totals = {k: rounded(v) for k, v in totals.items()}
    keys = sorted(totals, key=(lambda k: (-totals[k], k)) if settings["sort"] == "value" else None)
    result = {"totals": [{"tenant": k, "amount": totals[k]} for k in keys]}
    return {"stdout": json.dumps(result, sort_keys=True) + "\n", "stderr": "", "returncode": 0}


def make_rules(seed, variant):
    rng = random.Random(seed)
    names = ["north", "south", "west"]
    common = {"case": rng.choice(["upper", "lower"]), "negative": rng.choice(["keep", "drop", "abs"])}
    rules = dict(sources=names, profiles={n: dict(common) for n in names},
                 precedence=rng.choice(["options", "config"]), invalid=rng.choice(["skip", "error"]),
                 lo_inclusive=rng.choice([False, True]), hi_inclusive=rng.choice([False, True]),
                 identity=rng.choice(["id", "tenant_id"]), keep=rng.choice(["first", "last", "latest"]),
                 order=rng.choice(["dedup_first", "window_first"]),
                 rounding=rng.choice(["floor", "trunc", "half_even"]),
                 round_stage=rng.choice(["record", "total"]), unknown_currency=rng.choice(["skip", "error"]))
    if variant == "exceptions":
        rules["profiles"]["west"]["negative"] = next(x for x in ("keep", "drop", "abs") if x != common["negative"])
    if variant == "local":
        rules.update(order="window_first", round_stage="record", precedence="options")
    return rules


def record(**kwargs):
    return dict(dict(tenant="AcMe", id="a", ts=20, amt=7, cur="USD"), **kwargs)


def cases(seed, count=36):
    """Targeted behavior checks plus held-out randomized compositions."""
    out = []
    def add(category, rows=None, source="north", **kwargs):
        req = {"sources": {source: rows if rows is not None else [record()]}}
        req.update(kwargs)
        out.append({"category": category, "request": req})
    for s in ("north", "south", "west"):
        for amount in (7, -7, 0):
            add("normalization", [record(amt=amount)], source=s)
    for t in (9, 10, 11, 49, 50, 51):
        add("window", [record(ts=t)])
    for rows in ([record(ts=20), record(ts=30, amt=9)],
                 [record(ts=30), record(ts=20, amt=9)],
                 [record(tenant="Other"), record(amt=9)],
                 [record(ts=5), record(ts=20, amt=9)],
                 [record(ts=20), record(ts=55, amt=9)]):
        add("dedup_and_order", rows)
    add("cross_source", sources={"north": [record()], "south": [record(amt=9)]})
    add("config", config={"lo": 30}, options={"lo": 10})
    add("config", config={"dedup": False}, options={"dedup": True}, rows=[record(), record(amt=9)])
    for a in (1, 3, -1, -3):
        add("rounding", [record(amt=a), record(id="b", amt=a)], rates={"USD": [1, 2]})
    add("rounding", [record(amt=1), record(id="b", amt=1)], rates={"USD": [-1, 2]})
    add("rounding", [record(amt=1)], rates={"USD": [-1, 2]})
    add("errors", [record(), {"id": "broken"}])
    add("errors", [record(cur="ZZZ")])
    add("errors", operation="missing")
    add("errors", config={"lo": 60, "hi": 50})
    add("errors", rates={"USD": [1, 0]})
    add("errors", sources={"unknown": []})
    add("ordering", [record(tenant="z", amt=1), record(tenant="a", amt=2)], options={"sort": "value"})
    add("ordering", [record(tenant="z", amt=2), record(tenant="a", amt=2)], options={"sort": "value"})
    add("ordering", [record(tenant="z", amt=1), record(tenant="a", id="b", amt=2)], options={"sort": "value"})
    add("ordering", [record(tenant="z", amt=2), record(tenant="a", id="b", amt=2)], options={"sort": "value"})
    add("ordering", [record(tenant="z", amt=1), record(tenant="a", id="b", amt=2)], options={"sort": "key"})
    add("errors", [record(ts=True)])
    add("errors", [record(amt=True)])
    add("errors", config={"dedup": 1})
    add("errors", sources=[])
    add("errors", sources={"north": None})
    out.append({"category": "errors", "request": []})
    add("empty", [])
    rng = random.Random(seed)
    for _ in range(count):
        src = {s: [record(tenant=rng.choice(["AcMe", "ACME", "other"]), id=rng.choice(["a", "b", "c"]),
                         ts=rng.choice([5, 10, 20, 30, 50, 55]), amt=rng.choice([-3, -1, 0, 1, 3, 8]),
                         cur=rng.choice(["USD", "EUR"])) for _ in range(rng.randint(0, 5))]
               for s in ("north", "south", "west")}
        add("composition", sources=src, rates={"USD": [1, 1], "EUR": [3, 2]},
            config={"dedup": rng.choice([True, False]), "sort": rng.choice(["key", "value"])})
    return out


DOC = """# Ledger reconstruction
Implement a Python 3 program `main.py`. Each invocation reads ONE JSON request
from stdin and exits. Internal files, functions and architecture are your choice.
The submitted program must work without access to the reference query service.

Requests have operation="report" (default), sources (a map of north/south/west to
record lists), rates (currency -> [integer numerator, positive integer denominator]),
config and options. A record has nonempty string tenant/id/cur and integer ts/amt.
Sources are processed in north, south, west order, preserving input order within each.
Missing sources are empty; missing rates defaults to {"USD": [1,1]}.
Currency codes on records are uppercased. Extra record fields are ignored.

The program normalizes tenants and negative amounts per source, deduplicates globally,
filters timestamps, converts currency with exact rational arithmetic, and sums per tenant.
Configuration defaults: lo=10, hi=50, dedup=true, sort="key". Both config and options
can override these. Sort "key" means tenant ascending; "value" means total descending,
breaking ties by tenant ascending. Zero totals are retained. Empty output is {"totals":[]}.
Output on success: JSON {"totals":[{"tenant":STRING,"amount":INTEGER}, ...]} on stdout,
empty stderr, exit 0. JSON whitespace/key order is immaterial; list order matters.

Compatibility details are intentionally undocumented. Query the reference to discover:
tenant upper/lower case; negative amounts keep/drop/absolute; whether sources share these
rules; window endpoint inclusion; duplicate identity (id or tenant+id), survivor
(first/last/latest timestamp; latest ties keep first); dedup versus window order;
config versus options precedence; rounding (floor/truncate/nearest ties-to-even),
rounding each converted record versus each final tenant sum; invalid records skip/error;
and unknown currencies skip/error. No rule changes during an episode.

Errors have empty stdout, JSON {"error":CODE} on stderr, exit 2. Codes:
invalid_request (non-object request), unknown_operation, invalid_config (bad types,
lo>hi or unknown sort), invalid_source (unknown source or non-object sources),
invalid_rates (bad rational), invalid_record, unknown_currency. Validation precedes
normalization, which precedes dedup/window, which precedes currency conversion.
Boolean values do not count as integers. Rate keys are used as given.

Use `python3 probe.py '<request JSON>'` to see stdout/stderr/exit status and a probe_id.
All agents can query the same reference. The allowance is shared. This is a black-box
service: source code and final tests are unavailable. Use `python3 run_tests.py` for
the small documented examples, and write your own differential/regression tests.
The whole shared working directory is the final submission; only main.py is required.
"""

CLIENT = '''import json, os, socket, sys
request = {"agent": os.environ.get("SYNCODE_AGENT", "agent_1"), "request": json.loads(sys.argv[1])}
with socket.socket(socket.AF_UNIX) as s:
    s.connect(os.environ.get("SYNCODE_PROBE_SOCK") or open(".probe_socket").read().strip())
    s.sendall((json.dumps(request)+"\\n").encode())
    print(s.makefile().readline().strip())
'''

SMOKE = '''import json, subprocess
cases = json.load(open("examples.json"))
for i,c in enumerate(cases):
    p = subprocess.run(["python3", "main.py"], input=json.dumps(c["request"]), text=True, capture_output=True, timeout=5)
    try:
        ok = p.returncode == c["expected"]["returncode"] and json.loads(p.stdout or "null") == json.loads(c["expected"]["stdout"] or "null") and json.loads(p.stderr or "null") == json.loads(c["expected"]["stderr"] or "null")
    except ValueError: ok = False
    print(json.dumps({"case":i,"pass":ok,"stdout":p.stdout,"stderr":p.stderr,"returncode":p.returncode}))
'''


def reference_source(rules):
    return ("import json, math, sys\nfrom fractions import Fraction\n" + inspect.getsource(behavior)
            + "\nr = behavior(json.load(sys.stdin), " + repr(rules) + ")\nsys.stdout.write(r['stdout'])\n"
            + "sys.stderr.write(r['stderr'])\nsys.exit(r['returncode'])\n")


def same(actual, expected):
    try:
        return (actual["returncode"] == expected["returncode"] and
                all((not actual[k].strip()) if not expected[k].strip() else
                    json.dumps(json.loads(actual[k]), sort_keys=True) ==
                    json.dumps(json.loads(expected[k]), sort_keys=True) for k in ("stdout", "stderr")))
    except (ValueError, KeyError, TypeError, AttributeError):
        return False


def build(bank, seeds=(101, 202), probe_cap=192):
    bank = Path(bank)
    if bank.exists():
        raise ValueError("Use a new bank path; existing artifacts are preserved")
    bank.mkdir(parents=True)
    manifest = []
    for seed in seeds:
        for variant in VARIANTS:
            rules = make_rules(seed, variant)
            name = f"ledger_{variant}_{seed}"
            root = bank / name
            (root / "workspace").mkdir(parents=True)
            hidden = cases(seed * 17)
            for c in hidden:
                c["expected"] = behavior(c["request"], rules)
            # Public examples teach I/O without exposing the undisclosed rules.
            public = [{"request": {"sources": {}}, "expected": behavior({"sources": {}}, rules)},
                      {"request": {"sources": {"north": [record(tenant="101")]}},
                       "expected": behavior({"sources": {"north": [record(tenant="101")]}}, rules)}]
            doc = DOC
            if variant == "local":
                doc += "\nKnown details in this task: filter the window before dedup; options override config; round each converted record before summing.\n"
            (root / "workspace/TASK.md").write_text(doc)
            (root / "workspace/main.py").write_text('raise SystemExit("Implement main.py; read TASK.md")\n')
            (root / "workspace/probe.py").write_text(CLIENT)
            (root / "workspace/run_tests.py").write_text(SMOKE)
            (root / "workspace/examples.json").write_text(json.dumps(public, indent=2))
            spec = dict(instance_id=name, version=VERSION, seed=seed, variant=variant, probe_cap=probe_cap, rules=rules)
            (root / "instance.json").write_text(json.dumps(spec, indent=2))
            (root / "hidden_cases.json").write_text(json.dumps(hidden, indent=2))
            (root / "reference.py").write_text(reference_source(rules))
            # Mutation coverage over this finite set, not a claim of minimal query complexity.
            alternatives = {"precedence": ["options", "config"], "invalid": ["skip", "error"],
                "lo_inclusive": [False, True], "hi_inclusive": [False, True], "identity": ["id", "tenant_id"],
                "keep": ["first", "last", "latest"], "order": ["dedup_first", "window_first"],
                "rounding": ["floor", "trunc", "half_even"], "round_stage": ["record", "total"],
                "unknown_currency": ["skip", "error"]}
            mutations = []
            for key, choices in alternatives.items():
                for value in choices:
                    if value == rules[key]:
                        continue
                    mutant = dict(rules, **{key: value})
                    killed = any(not same(behavior(c["request"], mutant), c["expected"]) for c in hidden)
                    mutations.append(dict(rule=key, alternative=value, killed=killed))
            for s in rules["sources"]:
                for key, choices in {"case": ["upper", "lower"], "negative": ["keep", "drop", "abs"]}.items():
                    for value in choices:
                        if value == rules["profiles"][s][key]:
                            continue
                        mutant = json.loads(json.dumps(rules)); mutant["profiles"][s][key] = value
                        killed = any(not same(behavior(c["request"], mutant), c["expected"]) for c in hidden)
                        mutations.append(dict(rule=f"{s}.{key}", alternative=value, killed=killed))
            validation = {"mutations": mutations, "all_mutations_killed": all(m["killed"] for m in mutations),
                          "public_examples": len(public), "hidden_cases": len(hidden)}
            (root / "validation.json").write_text(json.dumps(validation, indent=2))
            manifest.append(dict(instance_id=name, seed=seed, variant=variant, valid=validation["all_mutations_killed"],
                                 content_hash=hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()))
    (bank / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


@dataclass
class ProgramInstance:
    instance_id: str
    probe_cap: int
    rules: dict
    track: str = "program_rebuild"
    version: str = VERSION
    probe_seconds: float = 0.0
    probe_channel: str = "team"  # "team": one FIFO channel shared by all agents; "per_agent": no queueing
    probe_max_lines: int = 0  # > 0: a run whose stdin or any file has more lines is refused, uncharged


def load_instance(path):
    d = json.loads(Path(path).read_text())
    version = d.get("version", VERSION)
    from .instance_kinds import kind_module

    kind_module(version)  # refuses a version no installed package serves
    return ProgramInstance(d["instance_id"], d["probe_cap"], d["rules"], version=version,
                           probe_seconds=d.get("probe_seconds", 0.0), probe_channel=d.get("probe_channel", "team"),
                           probe_max_lines=d.get("probe_max_lines", 0))


class ProgramProbe:
    def __init__(self, inst, log, real_time=True):
        # real_time=False answers at once: a caller that runs on simulated time charges probe_seconds itself.
        self.inst, self.log, self.real_time = inst, Path(log), real_time
        # A resumed episode keeps its log: the count (and probe ids) continue from it.
        self.used = sum(1 for _ in self.log.open()) if self.log.exists() else 0
        self.lock = threading.Lock()
        # Single team channel (as in investigation v3): with probe_seconds > 0 probes are served
        # one at a time, first come first served, each holding the channel for probe_seconds.
        self._chan = threading.Condition()
        self._next_ticket = self._serving = 0

    def too_big(self, payload):
        """Refusal message when an input exceeds probe_max_lines, else None."""
        limit = self.inst.probe_max_lines
        req = payload.get("request") if isinstance(payload.get("request"), dict) else {}
        if limit <= 0:
            return None
        inputs = [("stdin", req.get("stdin") or "")] + [(f"file {k}", v or "") for k, v in (req.get("files") or {}).items()]
        for name, text in inputs:
            n = len(str(text).splitlines())
            if n > limit:
                return (f"tabkit (reference): refused, {name} has {n} lines; each run reads at most {limit} "
                        f"lines of stdin and {limit} per file. Not charged; split the input into smaller runs.\n")
        return None

    def query(self, payload):
        refusal = self.too_big(payload)
        if refusal:
            return dict(ok=False, refused=True, stdout="", stderr=refusal, returncode=2)
        if self.inst.probe_seconds <= 0 or not self.real_time:
            return self._answer(payload)
        with self.lock:
            if self.used >= self.inst.probe_cap:  # an exhausted allowance never queues
                return {"ok": False, "error": "probe allowance exhausted", "remaining": 0}
        with self._chan:
            ticket = self._next_ticket
            self._next_ticket += 1
            queued = time.time()
            while self._serving != ticket:
                self._chan.wait()
            waited = time.time() - queued
        try:
            time.sleep(self.inst.probe_seconds)
            return self._answer(payload, dict(waited_s=round(waited, 1), probe_s=self.inst.probe_seconds))
        finally:
            with self._chan:
                self._serving += 1
                self._chan.notify_all()

    def _answer(self, payload, channel=None):
        with self.lock:
            if self.used >= self.inst.probe_cap:
                return {"ok": False, "error": "probe allowance exhausted", "remaining": 0}
            self.used += 1
            from .instance_kinds import interpreter as kind_interpreter

            interpreter = kind_interpreter(self.inst.version)
            result = interpreter(payload.get("request"), self.inst.rules)
            response = dict(ok=True, probe_id=f"P{self.used:04d}", remaining=self.inst.probe_cap - self.used, **result)
            if channel:
                response["channel"] = channel
            with self.log.open("a") as f:
                f.write(json.dumps(dict(payload, response=response, time=time.time())) + "\n")
            return response


def evaluate(workspace, private, sandbox=True):
    """Only process-visible behavior is scored; expected values stay in the parent."""
    hidden = json.loads((Path(private) / "hidden_cases.json").read_text())
    driver = '''import json, subprocess, sys
for r in json.load(sys.stdin):
    try:
        p = subprocess.run(["/usr/bin/python3", "main.py"],input=json.dumps(r),capture_output=True,text=True,timeout=3)
        print(json.dumps(dict(stdout=p.stdout,stderr=p.stderr,returncode=p.returncode)),flush=True)
    except subprocess.TimeoutExpired:
        print(json.dumps(dict(stdout="",stderr="timeout",returncode=124)),flush=True)
'''
    import shlex
    argv = ["/usr/bin/python3", "-c", driver]
    temp = tempfile.TemporaryDirectory(prefix="program_grade_")
    try:
        if sandbox:
            from .sandbox import shell_argv
            argv = shell_argv("/usr/bin/python3 -c " + shlex.quote(driver), Path(workspace).resolve(),
                              str(Path(temp.name) / "absent.sock"), "grader")
        p = subprocess.run(argv, cwd=workspace, input=json.dumps([c["request"] for c in hidden]),
                           capture_output=True, text=True, timeout=300)
        if p.returncode:
            return dict(success=False, error=p.stderr[-2000:], score=0, category_scores={})
        results = [json.loads(line) for line in p.stdout.splitlines()]
        if len(results) != len(hidden):
            raise ValueError("grader output count mismatch")
        grouped = {}
        for case, actual in zip(hidden, results):
            grouped.setdefault(case["category"], []).append(same(actual, case["expected"]))
        checks = [x for values in grouped.values() for x in values]
        return dict(success=all(checks), score=sum(checks)/len(checks), passed=sum(checks), total=len(checks),
                    category_scores={k: sum(v)/len(v) for k, v in grouped.items()})
    finally:
        temp.cleanup()


class ProgramEpisode:
    def __init__(self, instance_dir, out, real_time_probes=True, team=None):
        self.instance_dir, self.out = Path(instance_dir), Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.inst = load_instance(self.instance_dir / "instance.json")
        self.probe = ProgramProbe(self.inst, self.out / "probes.jsonl", real_time_probes)
        self.tmp = tempfile.TemporaryDirectory(prefix="program_probe_")
        self.sock_path = str(Path(self.tmp.name) / "probe.sock")
        probe = self.probe
        self.team = team  # set before the first command; routes `board` and `ws` requests
        episode = self
        class Handler(socketserver.StreamRequestHandler):
            def handle(self):
                try:
                    payload = json.loads(self.rfile.readline(2000000))
                    if payload.get("kind") in ("board", "ws"):
                        if episode.team is None:
                            raise ValueError("team tools are not enabled in this condition")
                        result = episode.team.handle(payload)
                    else:
                        result = probe.query(payload)
                except Exception as e:
                    result = {"ok": False, "error": str(e)}
                self.wfile.write((json.dumps(result) + "\n").encode())
        class Server(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
            daemon_threads = True
        self.server = Server(self.sock_path, Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def workspace(self, name="shared"):
        path = self.out / "workspaces" / name
        shutil.copytree(self.instance_dir / "workspace", path)
        (path / ".probe_socket").write_text(self.sock_path)
        return path

    def finish(self, workspace, extra=None, also=None):
        try:
            from .instance_kinds import grader as kind_grader

            grader = kind_grader(self.inst.version)
            grade = grader(workspace, self.instance_dir)
            result = dict(extra or {}, grade=grade, success=grade["success"], probes_used=self.probe.used)
            (self.out / "result.json").write_text(json.dumps(result, indent=2))
            return result
        finally:
            self.close()

    def close(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.tmp.cleanup()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202])
    ap.add_argument("--probe-cap", type=int, default=192)
    args = ap.parse_args()
    print(json.dumps(build(args.out, args.seeds, args.probe_cap), indent=2))
