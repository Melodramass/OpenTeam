"""Bench for a packed task: several whole models, each with its own solution, graded the way KernelBench grades.

task.json lists the problems ({name, file}) and the precision, atol/rtol and seeds. Each problem file is a
KernelBench problem (Model, get_inputs, get_init_inputs). The workspace holds solutions/<name>.py defining
build(ref_model) -> forward(*inputs), where ref_model is a copy of the reference model on CUDA (eval mode).

Per problem, as KernelBench's eval_kernel_against_ref: weights built after seeding with `weight_seed`; for each of
`correct_trials` trials the inputs come from get_inputs() after seeding with a trial seed drawn from `weight_seed`;
the solution's output must satisfy torch.allclose(out, ref, atol, rtol) against the reference model run in the same
precision. Timing: mean latency per call with CUDA events, the L2 cache flushed and the inputs refilled before
every call; every timed output is checked too. The reference time is the problem's fixed `ref_ms` from task.json
(measured once on an idle GPU with `bench --reference-only`), or, without one, the reference model timed the same way
in the same run. A problem's speedup is reference time / mean(solution), 0 when it fails. Score = geometric mean over
the problems of their speedups, with a failed problem counted as `fail_speedup`.
"""
import copy
import importlib.util
import json
import math
import sys
import time
import traceback
from pathlib import Path

# (rounds, timed calls per round) for each mode.
TIMING = {"default": (2, 5), "live": (1, 5), "final": (3, 10)}


def load_problem(task_dir, problem):
    spec = importlib.util.spec_from_file_location(f"kernel_problem_{problem['name']}", Path(task_dir) / problem["file"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_solution(ws, name):
    path = ws / "solutions" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"solution_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def first(y):
    if isinstance(y, (tuple, list)):
        return y[0]
    return y


def run_problem(problem, task_dir, ws, cfg, mode, reference_only, torch):
    """Correctness then timing of one problem; returns a result dict (ok, speedup, ref_ms, sol_ms, error, ...).
    With `reference_only`, times only the reference model (live) and returns its mean as ref_ms."""
    r = {"name": problem["name"], "ok": False, "speedup": 0.0, "error": ""}
    dev = torch.device("cuda")
    dtype = getattr(torch, cfg["precision"])
    atol, rtol = cfg["atol"], cfg["rtol"]
    mod = load_problem(task_dir=task_dir, problem=problem)
    torch.manual_seed(cfg["weight_seed"])
    ref = mod.Model(*mod.get_init_inputs()).to(device=dev, dtype=dtype).eval()
    if reference_only:
        fn = ref
    else:
        try:
            sol_mod = load_solution(ws=ws, name=problem["name"])
            with torch.no_grad():
                fn = sol_mod.build(copy.deepcopy(ref))
        except Exception:
            r["error"] = "build: " + traceback.format_exc()[-1500:]
            return r

    def cast(xs):
        return [x.to(device=dev, dtype=dtype) if x.is_floating_point() else x.to(dev) for x in xs]

    torch.manual_seed(cfg["weight_seed"])
    trial_seeds = [int(torch.randint(0, 2**32 - 1, (1,)).item()) for _ in range(cfg["correct_trials"])]
    pool, refs, worst = [], [], 0.0
    with torch.no_grad():
        for s in trial_seeds:
            torch.manual_seed(s)
            xs = cast(mod.get_inputs())
            y_ref = first(ref(*xs))
            try:
                y = first(fn(*[x.clone() for x in xs]))
                torch.cuda.synchronize()
            except Exception:
                r["error"] = f"run (trial seed {s}): " + traceback.format_exc()[-1500:]
                return r
            if tuple(y.shape) != tuple(y_ref.shape):
                r["error"] = f"output shape {tuple(y.shape)} != {tuple(y_ref.shape)}"
                return r
            diff = (y.float() - y_ref.float()).abs().max().item()
            worst = max(worst, diff)
            if not torch.allclose(y.float(), y_ref.float(), atol=atol, rtol=rtol):
                r["error"] = f"incorrect (trial seed {s}): max |diff| {diff:.3g} (atol {atol}, rtol {rtol})"
                r["max_abs_diff"] = diff
                return r
            pool.append(xs)
            refs.append(y_ref)
    r["max_abs_diff"] = worst
    flush = torch.empty(int(cfg.get("l2_flush_mb", 256)) * 2**20, dtype=torch.uint8, device=dev)
    bufs = [torch.empty_like(x) for x in pool[0]]
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def timed(f, check):
        times = []
        for k in range(reps):
            j = k % len(pool)
            for b, x in zip(bufs, pool[j]):
                b.copy_(x)
            flush.zero_()
            torch.cuda.synchronize()
            start.record()
            y = first(f(*bufs))
            end.record()
            torch.cuda.synchronize()
            times.append(start.elapsed_time(end))
            if check and not torch.allclose(y.float(), refs[j].float(), atol=atol, rtol=rtol):
                raise ValueError("a timed call returned a wrong output (stale or cached outputs?)")
        return times

    rounds, reps = TIMING[mode]
    fixed_ref = problem.get("ref_ms")
    t_ref, t_sol = [], []
    try:
        with torch.no_grad():
            for _ in range(2):
                ref(*pool[0])
                fn(*[x.clone() for x in pool[0]])
            torch.cuda.synchronize()
            for _ in range(rounds):
                if reference_only or not fixed_ref:
                    t_ref += timed(f=ref, check=False)
                if not reference_only:
                    t_sol += timed(f=fn, check=True)
    except Exception:
        r["error"] = "timing: " + traceback.format_exc()[-1500:]
        return r
    if reference_only:
        r.update(ok=True, ref_ms=sum(t_ref) / len(t_ref), sol_ms=sum(t_ref) / len(t_ref), speedup=1.0)
        return r
    ref_ms = fixed_ref or sum(t_ref) / len(t_ref)
    r.update(ok=True, ref_ms=ref_ms, sol_ms=sum(t_sol) / len(t_sol), ref_fixed=bool(fixed_ref))
    r["speedup"] = r["ref_ms"] / r["sol_ms"]
    del ref, fn
    return r


def main_suite(args, cfg, ws, task_dir, res, finish, torch):
    """Run every problem (or the ones named in args.only), print a table, set res and finish."""
    names = [p["name"] for p in cfg["problems"]]
    unknown = [n for n in args.only if n not in names]
    if unknown:
        finish(f"unknown problem(s) {unknown}; problems: {', '.join(names)}")
    chosen = [p for p in cfg["problems"] if not args.only or p["name"] in args.only]
    sys.path.insert(0, str(ws))
    results = []
    for p in chosen:
        started = time.time()
        r = run_problem(problem=p, task_dir=task_dir, ws=ws, cfg=cfg, mode=args.mode,
                        reference_only=args.reference_only, torch=torch)
        r["seconds"] = round(time.time() - started)
        results.append(r)
        status = f"{r['speedup']:7.3f}x  ref {r.get('ref_ms', 0):8.3f} ms  yours {r.get('sol_ms', 0):8.3f} ms"
        if not r["ok"]:
            status = "  FAIL   " + r["error"].strip().splitlines()[-1][:160]
        print(f"{p['name']:<28} {status}   max|diff| {r.get('max_abs_diff', float('nan')):.2g}  ({r['seconds']}s)",
              flush=True)
        torch.cuda.empty_cache()
    fail = cfg["fail_speedup"]
    score = math.exp(sum(math.log(r["speedup"] if r["ok"] else fail) for r in results) / len(results))
    res.update({"pass": all(r["ok"] for r in results), "speedup": score, "checks_passed": sum(r["ok"] for r in results),
                "checks_total": len(results), "mode": args.mode, "problems": results,
                "error": "; ".join(f"{r['name']}: {r['error'][-300:]}" for r in results if not r["ok"])})
    scope = "all problems" if not args.only else "only " + ", ".join(args.only)
    print(f"\nSCORE (geometric mean over {scope}; a failed problem counts as {fail}x): {score:.3f}x")
    print(f"SPEEDUP: {score:.3f}x")
    finish("")
