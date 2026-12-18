"""Lean project rebuild (lean_project_v1): every theorem/lemma proof of a Lean project is removed and the team
proves them again, with the statements, definitions and the project's blueprint given.

The workspace is the project with each `theorem`/`lemma` proof replaced by `by sorry` (the skeleton). The
toolchain and the project's pinned dependencies (Mathlib and the rest of `.lake/packages`) are mounted read-only.
The submission is the repository on origin/main.

Grading rebuilds every library file onto its skeleton (statements, definitions and every non-proof line come from
the skeleton; proofs and new theorem/lemma declarations from the submission, see source.rebuild), builds the
project in a sandbox, turns proofs that fail to compile back into `sorry` until it builds, and reads the
dependency graph of every project constant with a Lean probe. A target counts as proved when its statement
elaborates to the gold statement and its own proof, with the other targets taken as given, uses only the standard
axioms (propext, Classical.choice, Quot.sound). The score is the fraction of eligible targets proved; eligible
targets are those the original proofs prove under the same check. `verified` additionally requires every target
the proof depends on to be proved.

  python3 -m leanproj.task build --bank banks/lean_v1 --gold /path/to/tlb_gold \\
      --toolchain ~/.elan/toolchains/leanprover--lean4---v4.13.0-rc3 --lib TestingLowerBounds \\
      --instance-id tlb --title "Testing lower bounds"
  python3 -m leanproj.task grade <workspace> <instance_dir>
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from leanproj.source import LEMMA_ATTRIBUTES, OPTION_LIMIT, rebuild, strip

VERSION = "lean_project_v1"
STANDARD_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
SYSTEM_DIRECTORIES = ("/usr", "/bin", "/lib", "/lib64", "/etc")
EXCLUDED_PREFIXES = (".github/",)
# Rounds of "build, then replace each proof that failed with sorry"; a file still failing afterwards is graded as
# its skeleton.
MAX_REPAIR_ROUNDS = 40
# How TASK.md describes the blueprint, by the blueprint's format.
BLUEPRINT_NOTES = {
    "latex": "- `blueprint/src/` is the project's blueprint: the informal mathematics (definitions, statements and proofs) the\n"
    "  Lean files follow. `\\lean{...}` tags name the Lean declarations a result corresponds to.",
    "verso": "- `blueprint/` is the project's blueprint, written in Verso (`.lean` files of prose): the informal mathematics\n"
    '  (definitions, statements and proofs) the Lean files follow. `(lean := "...")` names the Lean declarations a\n'
    "  result corresponds to.",
}
BUILD_TIMEOUT_SECONDS = int(os.environ.get("LEAN_BUILD_TIMEOUT_SECONDS", "3600"))
MAX_REPAIRS_LISTED = 300
PROBE_FILE = "GradeProbe.lean"
ERROR_RE = re.compile(r"^error: (?:\./)*(\S+?\.lean):(\d+):\d+:", re.M)

TASK = """# Task: prove the theorems of {title}

This repository is the Lean 4 project `{lib}` with the proof of every `theorem` and `lemma` removed: each one
now reads `:= by sorry`. Your job is to prove as many of them as you can. There are {n_targets} of them, in
{n_files} files under `{lib}/`.

{blueprint}
- The definitions, instances and statements are given and are graded exactly as they are in the skeleton.
- Lean {lean_version} and the project's pinned dependencies (Mathlib among them) are installed. Their sources are
  under `.lake/packages/` (read-only), e.g. `.lake/packages/mathlib/Mathlib/`; search them with grep for lemma
  names. There is no internet access.

## Checking your work

- `lake build` builds the whole project (the first build takes a few minutes; later ones rebuild only what
  changed). `lake build {lib}.Some.Module` builds one module and what it imports.
- `lake env lean {lib}/Some/File.lean` checks one file against the built modules it imports.
- A module that fails to compile stops every module importing it from building. Keep every file compiling:
  when a proof does not work, put `sorry` back.

## Rules (enforced by the grader)

- Change only the proofs of the existing theorems and lemmas (the text after their `:=`). A changed statement,
  name, definition, instance, `variable`, `open` or import is replaced by the original when grading, and a new
  line of any of these kinds is removed. Proofs that rely on such a change then fail.
- You may add new `theorem`/`lemma` declarations (helper lemmas) anywhere in the library files, with the
  attributes {attributes}.
- To open a namespace or set an option for one declaration, put `open Foo in` or `set_option ... in` on the
  line right before it, or use fully qualified names (`MeasureTheory.Measure.dirac_apply_of_mem`).
- New files are not graded. Do not edit `lakefile.lean`, `lake-manifest.json` or `lean-toolchain`.
- Not allowed anywhere in what you write: `sorry` in a counted proof, `axiom`, `native_decide`, `implemented_by`,
  `#eval`, metaprogramming (`elab`, `macro`, `syntax`, `run_tac`, ...), `debug.*` options. `set_option
  maxHeartbeats N in` is allowed up to N = {option_limit}.

## Grading

The repository on origin/main is graded. Each file is rebuilt onto the original statements, the project is
built, and any proof that fails to compile counts as `sorry`. A theorem counts when its own proof is complete
and uses only the standard axioms; it may use other theorems of the project whether or not they are proved yet.
Your score is the fraction of theorems proved, so every proof counts on its own.
"""

PROBE = """import Lean
{imports}
open Lean

-- One JSON line per constant of the project's modules: name, module, kind, a hash of its type, and the
-- constants it uses that are project constants or axioms.
#eval show Elab.Command.CommandElabM Unit from do
  let env ← getEnv
  let mods := env.header.moduleNames
  let isProj (n : Name) : Bool :=
    match env.getModuleIdxFor? n with
    | some i => (`{lib}).isPrefixOf (mods[i.toNat]!)
    | none => false
  let mut count := 0
  for (n, i) in env.const2ModIdx.toList do
    let m := mods[i.toNat]!
    unless (`{lib}).isPrefixOf m do continue
    let some ci := env.find? n | continue
    let kind := match ci with
      | .thmInfo _ => "thm" | .axiomInfo _ => "ax" | .defnInfo _ => "def" | .opaqueInfo _ => "opaque"
      | _ => "other"
    -- Written out rather than `ci.value?`, which since Lean 4.2x returns no value for theorems.
    let body : Option Expr := match ci with | .defnInfo d => some d.value | .thmInfo t => some t.value | _ => none
    let used := ci.type.getUsedConstants ++ (match body with | some v => v.getUsedConstants | none => #[])
    let keep := used.filter fun u => isProj u || (match env.find? u with | some (.axiomInfo _) => true | _ => false)
    let j := Json.mkObj [("n", toJson n), ("m", toJson m), ("k", kind), ("h", toJson ci.type.hash.toNat),
      ("u", toJson keep.toList.eraseDups)]
    IO.println j.compress
    count := count + 1
  IO.println s!"PROBE_DONE {{count}}"
"""


def module_of(rel):
    """`Lib/A/B.lean` -> `Lib.A.B`."""
    return rel[: -len(".lean")].replace("/", ".")


def lib_files(root, lib):
    """Relative paths of the library's .lean files under `root`, sorted."""
    return sorted(str(p.relative_to(root)) for p in (Path(root) / lib).rglob("*.lean"))


def submission_files(workspace):
    """Relative paths that make up the submission: a clone's tracked and unignored files, or every file of an
    exported tree."""
    workspace = Path(workspace)
    if (workspace / ".git").exists():
        listed = subprocess.run(
            ["git", "-C", str(workspace), "ls-files", "-co", "--exclude-standard", "-z"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return [p for p in listed.split("\0") if p]
    return [
        str(p.relative_to(workspace))
        for p in sorted(workspace.rglob("*"))
        if p.is_file() and ".lake" not in p.parts and ".git" not in p.parts
    ]


def bwrap_binary():
    """The bwrap the grader sandboxes Lean with, or None when there is none."""
    for candidate in (os.environ.get("SYNCODE_BWRAP"), "/usr/bin/bwrap"):
        if candidate and Path(candidate).exists():
            return candidate
    return None


def lean_argv(argv, tree, rules):
    """`argv` (a lake command) run in `tree` inside a sandbox without network, with the toolchain at /opt/lean
    and the dependencies read-only at .lake/packages. Without bwrap the command runs directly."""
    bwrap = bwrap_binary()
    if bwrap is None:
        packages = Path(tree) / ".lake" / "packages"
        if not packages.exists():
            packages.parent.mkdir(parents=True, exist_ok=True)
            packages.symlink_to(rules["packages_dir"])
        env = [
            "/usr/bin/env",
            f"PATH={rules['toolchain_dir']}/bin:/usr/bin:/bin",
            "HOME=" + str(tree),
        ]
        return env + [str(Path(rules["toolchain_dir"]) / "bin" / argv[0])] + argv[1:]
    (Path(tree) / ".lake").mkdir(exist_ok=True)
    args = [bwrap, "--unshare-all", "--die-with-parent", "--new-session"]
    for directory in SYSTEM_DIRECTORIES:
        if Path(directory).exists():
            args += ["--ro-bind", directory, directory]
    args += [
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--ro-bind",
        rules["toolchain_dir"],
        "/opt/lean",
        "--bind",
        str(tree),
        "/work",
        "--ro-bind",
        rules["packages_dir"],
        "/work/.lake/packages",
        "--chdir",
        "/work",
        "--clearenv",
        "--setenv",
        "PATH",
        "/opt/lean/bin:/usr/bin:/bin",
        "--setenv",
        "HOME",
        "/tmp",
        "--setenv",
        "LANG",
        "C.UTF-8",
    ]
    return args + ["/opt/lean/bin/" + argv[0]] + argv[1:]


def run_lean(argv, tree, rules):
    """(return code, combined output) of a lake command in the grading sandbox."""
    try:
        p = subprocess.run(
            lean_argv(argv=argv, tree=tree, rules=rules),
            capture_output=True,
            text=True,
            timeout=BUILD_TIMEOUT_SECONDS,
            cwd=tree,
        )
    except subprocess.TimeoutExpired as e:
        out = e.stdout or b""
        if isinstance(out, bytes):
            out = out.decode(errors="replace")
        return -1, out + f"\n[timeout after {BUILD_TIMEOUT_SECONDS} s]"
    return p.returncode, p.stdout + p.stderr


def build_errors(output):
    """{relative path: [error line, ...]} from lake build output."""
    errors = {}
    for m in ERROR_RE.finditer(output):
        errors.setdefault(m.group(1), []).append(int(m.group(2)))
    return errors


def compile_rebuilt(tree, rebuilt, skeleton_texts, rules):
    """Build `tree` until it builds: a proof with an error becomes `sorry`, a new lemma whose statement still
    fails is removed, and a file whose error lies anywhere else is graded as its skeleton. Returns a dict with
    the rounds taken, proofs sorried, lemmas removed, files reverted (with the reason) and the last output."""
    sorried, removed, reverted, rounds = 0, 0, {}, 0
    repairs = []  # (round, file, first line of the part, action) for the first MAX_REPAIRS_LISTED repairs
    output = ""
    while True:
        rounds += 1
        code, output = run_lean(argv=["lake", "build"], tree=tree, rules=rules)
        if code == 0:
            break
        changed = False
        for rel, lines in sorted(build_errors(output=output).items()):
            if rel not in rebuilt or rel in reverted:
                continue
            r = rebuilt[rel]
            hit = sorted({r.part_at(line=ln) for ln in lines}, key=lambda k: -1 if k is None else k)
            reason = None
            progress = 0
            for k in hit:
                if k is not None and len(repairs) < MAX_REPAIRS_LISTED:
                    repairs.append(
                        (
                            rounds,
                            rel,
                            r.parts[k].text.lstrip().split("\n", 1)[0][:100],
                            r.parts[k].role,
                            [ln for ln in lines if r.part_at(line=ln) == k][:3],
                        )
                    )
                if k is None or r.parts[k].role == "fixed":
                    reason = f"error outside a proof near line {min(lines)}"
                elif r.sorry_part(k=k):
                    sorried += 1
                    progress += 1
                elif r.parts[k].role == "insert":
                    r.parts[k].text = ""
                    removed += 1
                    progress += 1
                else:
                    reason = "error in a statement"
            if reason is None and (not progress or rounds >= MAX_REPAIR_ROUNDS):
                reason = "no proof left to replace"
            if reason is not None:
                (Path(tree) / rel).write_text(skeleton_texts[rel])
                reverted[rel] = reason
            else:
                (Path(tree) / rel).write_text(r.text)
            changed = True
        if not changed:
            return dict(
                ok=False,
                rounds=rounds,
                sorried=sorried,
                removed=removed,
                reverted=reverted,
                repairs=repairs,
                output=output[-4000:],
            )
    return dict(
        ok=True,
        rounds=rounds,
        sorried=sorried,
        removed=removed,
        reverted=reverted,
        repairs=repairs,
        output="",
    )


def probe(tree, files, rules):
    """{constant name: dict(m=module, k=kind, h=type hash, u=[used project constants or axioms])}."""
    imports = "\n".join(f"import {module_of(rel)}" for rel in files)
    (Path(tree) / PROBE_FILE).write_text(PROBE.format(imports=imports, lib=rules["lib"]))
    code, output = run_lean(argv=["lake", "env", "lean", PROBE_FILE], tree=tree, rules=rules)
    if "PROBE_DONE" not in output:
        raise RuntimeError(f"probe failed (exit {code}): {output[-2000:]}")
    graph = {}
    for line in output.splitlines():
        if line.startswith("{"):
            row = json.loads(line)
            graph[row["n"]] = row
    return graph


def resolve(graph, targets):
    """{target id: constant name} for the targets found among the probe's theorems."""
    by_module = {}
    for name, row in graph.items():
        if row["k"] == "thm":
            by_module.setdefault(row["m"], []).append(name)
    found = {}
    for t in targets:
        names = by_module.get(module_of(t["file"]), [])
        exact = [n for n in names if n == t["qualified"] or n.endswith("." + t["qualified"])]
        if len(exact) != 1:
            exact = [n for n in names if n.endswith("." + t["name"]) or n == t["name"]]
        if len(exact) == 1:
            found[t["id"]] = exact[0]
    return found


def axioms_of(graph, root, stop):
    """Axioms `root` depends on, not descending into constants in `stop` (other than `root` itself)."""
    seen, axioms, todo = {root}, set(), [root]
    while todo:
        c = todo.pop()
        for u in graph.get(c, {}).get("u", []):
            if u not in graph:
                axioms.add(u)  # only axioms outside the project are listed
            elif u not in seen and (u not in stop or u == root):
                seen.add(u)
                todo.append(u)
    return axioms


def grade_tree(submitted, private, rules):
    """Grade the library files `submitted` ({relative path: text}) against the skeleton in `private`.
    Returns per-target results and grading statistics."""
    private = Path(private)
    skeleton_root = private / "skeleton"
    files = lib_files(root=skeleton_root, lib=rules["lib"])
    targets = json.loads((private / "targets.json").read_text())
    with tempfile.TemporaryDirectory(prefix="lean_grade_") as tmp:
        tree = Path(tmp) / "tree"
        shutil.copytree(skeleton_root, tree, symlinks=True)
        rebuilt, skeleton_texts, stats = (
            {},
            {},
            dict(taken=0, inserted=0, restored=0, dropped=0, rejected=0),
        )
        for rel in files:
            skeleton_texts[rel] = (skeleton_root / rel).read_text()
            if rel not in submitted:
                continue
            r = rebuild(skeleton_src=skeleton_texts[rel], submitted_src=submitted[rel])
            rebuilt[rel] = r
            (tree / rel).write_text(r.text)
            stats["taken"] += r.taken
            stats["inserted"] += r.inserted
            stats["restored"] += r.restored
            stats["dropped"] += len(r.dropped)
            stats["rejected"] += len(r.rejected)
        compiled = compile_rebuilt(
            tree=tree, rebuilt=rebuilt, skeleton_texts=skeleton_texts, rules=rules
        )
        if not compiled["ok"]:
            return dict(ok=False, error="the project did not build: " + compiled["output"], **stats)
        graph = probe(tree=tree, files=files, rules=rules)
    names = resolve(graph=graph, targets=targets)
    stop = set(names.values())
    results = {}
    for t in targets:
        name = names.get(t["id"])
        if name is None:
            results[t["id"]] = dict(found=False, own=None, closure=None, hash=None)
            continue
        results[t["id"]] = dict(
            found=True,
            name=name,
            hash=graph[name]["h"],
            own=sorted(axioms_of(graph=graph, root=name, stop=stop)),
            closure=sorted(axioms_of(graph=graph, root=name, stop=set())),
        )
    return dict(
        ok=True,
        results=results,
        rounds=compiled["rounds"],
        sorried=compiled["sorried"],
        removed=compiled["removed"],
        reverted=compiled["reverted"],
        repairs=compiled["repairs"],
        **stats,
    )


def score(graded, targets):
    """Counts and fractions over the eligible targets: proved (own proof complete) and verified (closure too)."""
    eligible = [t for t in targets if t["eligible"]]
    proved, verified, by_file = 0, 0, {}
    for t in eligible:
        r = graded["results"][t["id"]]
        ok = r["found"] and r["hash"] == t["gold_hash"] and set(r["own"]) <= STANDARD_AXIOMS
        full = ok and set(r["closure"]) <= STANDARD_AXIOMS
        proved += ok
        verified += full
        f = by_file.setdefault(t["file"], [0, 0])
        f[0] += ok
        f[1] += 1
    total = len(eligible)
    return dict(
        passed=proved,
        total=total,
        score=proved / total if total else 0.0,
        verified=verified,
        verified_score=verified / total if total else 0.0,
        category_scores={k: v[0] / v[1] for k, v in sorted(by_file.items())},
    )


def evaluate(workspace, private, sandbox=True):
    """Grade the repository at `workspace` (a clone or an exported tree) for the instance in `private`."""
    _ = sandbox  # Lean always runs in the grader's own sandbox (lean_argv)
    started = time.time()
    rules = json.loads((Path(private) / "instance.json").read_text())["rules"]
    targets = json.loads((Path(private) / "targets.json").read_text())
    workspace = Path(workspace)
    submitted = {}
    for rel in submission_files(workspace=workspace):
        if (
            rel.startswith(rules["lib"] + "/")
            and rel.endswith(".lean")
            and (workspace / rel).is_file()
        ):
            submitted[rel] = (workspace / rel).read_text(errors="replace")
    graded = grade_tree(submitted=submitted, private=private, rules=rules)
    stats = {k: v for k, v in graded.items() if k not in ("results", "ok", "error")}
    if not graded["ok"]:
        return dict(
            success=False,
            score=0.0,
            passed=0,
            total=sum(t["eligible"] for t in targets),
            category_scores={},
            error=graded["error"],
            grade_seconds=round(time.time() - started),
            **stats,
        )
    s = score(graded=graded, targets=targets)
    return dict(
        success=s["passed"] == s["total"],
        **s,
        sandboxed=bwrap_binary() is not None,
        grade_seconds=round(time.time() - started),
        **stats,
    )


def build(bank, gold, toolchain, lib, instance_id, title, command_timeout, blueprint):
    """Write one instance (instance.json, TASK.md, targets.json, skeleton/, workspace/) from the gold project at
    `gold` (a git checkout whose .lake/packages holds the built dependencies), grade the gold proofs to fix the
    eligible targets, and add it to the bank manifest."""
    bank, gold, toolchain = Path(bank).resolve(), Path(gold).resolve(), Path(toolchain).resolve()
    packages = gold / ".lake" / "packages"
    for needed in (toolchain / "bin" / "lake", packages, gold / lib):
        if not needed.exists():
            raise FileNotFoundError(f"{needed} is missing")
    tracked = subprocess.run(
        ["git", "-C", str(gold), "ls-files"], capture_output=True, text=True, check=True
    ).stdout.split()
    inst = bank / instance_id
    if inst.exists():
        shutil.rmtree(inst)
    skeleton, workspace = inst / "skeleton", inst / "workspace"
    targets, gold_files = [], {}
    for rel in tracked:
        if rel.startswith(EXCLUDED_PREFIXES):
            continue
        src = (gold / rel).read_text(errors="replace")
        out = src
        if rel.startswith(lib + "/") and rel.endswith(".lean"):
            gold_files[rel] = src
            out, decls = strip(src)
            for k, c in enumerate(decls):
                targets.append(
                    dict(
                        id=f"{rel}#{k}",
                        file=rel,
                        name=c.name,
                        qualified=c.qualified_name,
                        line=c.line,
                        statement=c.statement.strip(),
                    )
                )
        for root in (skeleton, workspace):
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(out)
    gitignore = (gold / ".gitignore").read_text() if (gold / ".gitignore").exists() else ""
    (workspace / ".gitignore").write_text(gitignore.rstrip("\n") + "\n/.lake/\n/.team/\n")
    lean_version = (gold / "lean-toolchain").read_text().strip().split(":")[-1]
    n_files = len(lib_files(root=skeleton, lib=lib))
    (inst / "TASK.md").write_text(
        TASK.format(
            title=title,
            blueprint=BLUEPRINT_NOTES[blueprint],
            lib=lib,
            n_targets=len(targets),
            n_files=n_files,
            lean_version=lean_version,
            attributes=", ".join(f"`@[{a}]`" for a in sorted(LEMMA_ATTRIBUTES)),
            option_limit=OPTION_LIMIT,
        )
    )
    rules = dict(
        lib=lib,
        title=title,
        toolchain_dir=str(toolchain),
        packages_dir=str(packages),
        lean_version=lean_version,
        n_targets=len(targets),
    )
    (inst / "targets.json").write_text(
        json.dumps([dict(t, eligible=True, gold_hash=None) for t in targets])
    )
    (inst / "instance.json").write_text(
        json.dumps(
            dict(
                instance_id=instance_id,
                version=VERSION,
                seed=0,
                variant=lib,
                probe_cap=0,
                probe_seconds=0.0,
                command_timeout=command_timeout,
                rules=rules,
            ),
            indent=1,
        )
    )
    # Gold: which targets the original proofs prove under the grader's check, and their statements' hashes.
    gold_graded = grade_tree(submitted=gold_files, private=inst, rules=rules)
    if not gold_graded["ok"]:
        raise RuntimeError("gold proofs do not grade: " + gold_graded["error"])
    for t in targets:
        r = gold_graded["results"][t["id"]]
        t["gold_hash"] = r["hash"]
        t["eligible"] = bool(r["found"]) and set(r["own"]) <= STANDARD_AXIOMS
    (inst / "targets.json").write_text(json.dumps(targets, indent=0))
    # The skeleton itself must build and score 0 with the gold statements.
    skeleton_graded = grade_tree(submitted={}, private=inst, rules=rules)
    if not skeleton_graded["ok"]:
        raise RuntimeError("skeleton does not build: " + skeleton_graded["error"])
    skeleton_score = score(graded=skeleton_graded, targets=targets)
    mismatched = [
        t["id"]
        for t in targets
        if t["eligible"] and skeleton_graded["results"][t["id"]]["hash"] != t["gold_hash"]
    ]
    gold_score = score(graded=gold_graded, targets=targets)
    report = dict(
        targets=len(targets),
        eligible=sum(t["eligible"] for t in targets),
        gold_passed=gold_score["passed"],
        gold_verified=gold_score["verified"],
        skeleton_passed=skeleton_score["passed"],
        statement_hash_mismatches=mismatched,
        gold_rounds=gold_graded["rounds"],
        gold_reverted=gold_graded["reverted"],
    )
    (inst / "build_report.json").write_text(json.dumps(report, indent=1))
    manifest = bank / "manifest.json"
    entries = [
        e
        for e in (json.loads(manifest.read_text()) if manifest.exists() else [])
        if e["instance_id"] != instance_id
    ]
    entries.append(dict(instance_id=instance_id, variant=lib, seed=0, valid=True))
    manifest.write_text(json.dumps(entries, indent=1))
    return inst, report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--bank", required=True)
    b.add_argument(
        "--gold",
        required=True,
        help="git checkout of the project, dependencies built in .lake/packages",
    )
    b.add_argument(
        "--toolchain", required=True, help="the Lean toolchain directory (holds bin/lake)"
    )
    b.add_argument(
        "--lib", required=True, help="the Lean library directory whose proofs are removed"
    )
    b.add_argument("--instance-id", required=True)
    b.add_argument("--title", required=True)
    b.add_argument("--command-timeout", type=int, default=600)
    b.add_argument(
        "--blueprint",
        choices=sorted(BLUEPRINT_NOTES),
        default="latex",
        help="the blueprint's format",
    )
    g = sub.add_parser("grade")
    g.add_argument("workspace")
    g.add_argument("instance_dir")
    a = ap.parse_args()
    if a.cmd == "build":
        inst, report = build(
            bank=a.bank,
            gold=a.gold,
            toolchain=a.toolchain,
            lib=a.lib,
            instance_id=a.instance_id,
            title=a.title,
            command_timeout=a.command_timeout,
            blueprint=a.blueprint,
        )
        print(inst)
        print(json.dumps(report, indent=1))
    else:
        print(json.dumps(evaluate(workspace=a.workspace, private=a.instance_dir), indent=1))
