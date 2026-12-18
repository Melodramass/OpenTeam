"""Correctness and end-to-end latency of a workspace's solution.py against eager PyTorch, on one GPU.

The task directory holds the reference model (model_ref.py) and task.json (batch, input shape, output shape,
dtype, weight seeds, tolerance). solution.py in the workspace defines build(ref_model) -> forward, where
ref_model is the reference model in the task dtype on CUDA (eval mode) holding the weights.

Correctness: for each weight seed and each input distribution, the solution's output is compared with an FP32
reference (TF32 off) of the same weights. Relative error = max|y - y32| / max|y32|; a check passes when it is at
most max(tol_factor * the eager error, tol_floor). Timing: every timed call first refills the input buffer with a
different tensor from a pool and its output is checked afterwards, so cached outputs fail. Latency is measured per
call with CUDA events after a sync, interleaved with eager in rounds; score = median(eager) / median(solution).
The GPU is taken through an exclusive lock file shared by everyone using that GPU (KERNEL_LOCK_DIR).

A task.json with a "problems" list is a packed task: suite_bench.py grades it, KernelBench style.

usage: bench.py [PROBLEM ...] [--profile] [--mode default|live|final] [--workspace DIR] [--task-dir DIR] [--json OUT]
"""
import argparse
import fcntl
import importlib.util
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

# Source text that is not allowed anywhere in the workspace: compilation and graph capture are out of scope.
FORBIDDEN = ("torch.compile", "torch._dynamo", "_inductor", "CUDAGraph", "cuda.graph", "cudaGraph", "torch.jit",
             "make_graphed_callables", "cudaStreamBeginCapture")
SOURCE_SUFFIXES = (".py", ".cu", ".cuh", ".cpp", ".h", ".c")
# (rounds, timed calls per round) for each mode.
TIMING = {"default": (3, 20), "live": (2, 15), "final": (5, 60)}


def load_reference(task_dir, cfg):
    spec = importlib.util.spec_from_file_location("kernel_model_ref", Path(task_dir) / cfg["model_file"])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return getattr(module, cfg["model_class"])


def source_check(workspace):
    bad = []
    for f in sorted(workspace.rglob("*")):
        if f.is_file() and f.suffix in SOURCE_SUFFIXES and ".git" not in f.parts:
            text = f.read_text(errors="ignore")
            bad += [f"{f.relative_to(workspace)}: contains '{s}'" for s in FORBIDDEN if s in text]
    return bad


def make_inputs(cfg, torch):
    g = torch.Generator(device="cpu").manual_seed(1234)
    shape = (cfg["batch"], *cfg["input_shape"])
    base = lambda: torch.rand(*shape, generator=g)
    return {"rand_a": base(), "rand_b": base(), "randn": torch.randn(*shape, generator=g), "rand_x3": base() * 3,
            "rand_x0.01": base() * 0.01, "neg_rand": -base(), "rand_plus_1": base() + 1.0}


def rel_err(y, y32):
    y = y.float()
    return ((y - y32).abs().max() / (y32.abs().max() + 1e-12)).item()


def time_calls(fn, xbuf, pool, refs, reps, torch):
    """Per-call latency (ms) with the input refilled before each call; returns (times, worst relative error)."""
    times, worst = [], 0.0
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for k in range(reps):
        j = k % len(pool)
        xbuf.copy_(pool[j])
        torch.cuda.synchronize()
        start.record()
        y = fn(xbuf)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
        worst = max(worst, rel_err(y, refs[j]))
    return times, worst


def profile(fn, x, torch, forwards=5):
    """Top GPU kernels of fn(x) from CUPTI activity records (the torch profiler records no kernels on some aarch64 nodes)."""
    from collections import defaultdict

    from cupti import cupti
    from sol_execbench.core.bench.cupti_utils import collect_cupti_activities

    with torch.no_grad():
        fn(x)
        torch.cuda.synchronize()
        kinds = (cupti.ActivityKind.CONCURRENT_KERNEL, cupti.ActivityKind.MEMCPY, cupti.ActivityKind.MEMSET)
        with collect_cupti_activities(activity_kinds=kinds) as buf:
            for _ in range(forwards):
                fn(x)
                torch.cuda.synchronize()
    agg = defaultdict(lambda: [0, 0.0])
    for k in buf.kernels:
        agg[k.name][0] += 1
        agg[k.name][1] += (k.end - k.start) / 1e6
    return agg, forwards


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("only", nargs="*", help="packed tasks: bench only these problems (default: all)")
    ap.add_argument("--profile", action="store_true", help="also list the solution's top GPU kernels")
    ap.add_argument("--reference-only", action="store_true", help="packed tasks: time only the reference models")
    ap.add_argument("--mode", choices=sorted(TIMING), default="default")
    ap.add_argument("--workspace", default=os.getcwd())
    ap.add_argument("--task-dir", default=os.environ.get("KERNEL_TASK_DIR", ""))
    ap.add_argument("--json", default=None, help="write the result as JSON here")
    a = ap.parse_args()
    ws, task_dir = Path(a.workspace).resolve(), Path(a.task_dir)
    cfg = json.loads((task_dir / "task.json").read_text())
    res = {"pass": False, "speedup": 0.0, "checks_passed": 0, "checks_total": 0, "error": ""}

    def finish(msg):
        if msg:
            print(msg)
        if a.json:
            Path(a.json).write_text(json.dumps(res, indent=1))
        sys.exit(0)

    bad = source_check(ws)
    if bad:
        res["error"] = "forbidden: " + "; ".join(bad)
        finish("FAIL: forbidden constructs (no torch.compile / dynamo / inductor / CUDA graphs / torch.jit):\n  "
               + "\n  ".join(bad))

    import torch

    lock_dir = Path(os.environ.get("KERNEL_LOCK_DIR", "/tmp"))
    lock = open(lock_dir / f"gpu{os.environ.get('KERNEL_GPU') or os.environ.get('CUDA_VISIBLE_DEVICES', 'x')}.lock", "a")
    waited = time.time()
    fcntl.flock(lock, fcntl.LOCK_EX)
    waited = time.time() - waited

    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print(f"[bench] waited {waited:.0f}s for the GPU", flush=True)
    if cfg.get("problems"):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from suite_bench import main_suite

        main_suite(args=a, cfg=cfg, ws=ws, task_dir=task_dir, res=res, finish=finish, torch=torch)
    dtype = getattr(torch, cfg["dtype"])
    Model = load_reference(task_dir=task_dir, cfg=cfg)
    sys.path.insert(0, str(ws))
    try:
        import solution
    except Exception:
        res["error"] = "import: " + traceback.format_exc()[-1500:]
        finish("FAIL: could not import solution.py\n" + res["error"])

    inputs = make_inputs(cfg=cfg, torch=torch)
    checks, built = [], {}
    out_shape = (cfg["batch"], *cfg["output_shape"])
    for seed in cfg["weight_seeds"]:
        torch.manual_seed(seed)
        m32 = Model().to(dev).eval()
        mref = Model().to(dev).eval()
        mref.load_state_dict(m32.state_dict())
        mref = mref.to(dtype)
        try:
            with torch.no_grad():
                fn = solution.build(mref)
        except Exception:
            res["error"] = f"build (seed {seed}): " + traceback.format_exc()[-1500:]
            finish("FAIL: build() raised\n" + res["error"])
        built[seed] = (fn, mref, m32)
        for name, x in inputs.items():
            with torch.no_grad():
                x = x.to(dev)
                y32 = m32(x.float())
                eager_err = rel_err(mref(x.to(dtype)), y32)
                try:
                    y = fn(x.to(dtype).contiguous())
                    torch.cuda.synchronize()
                    if tuple(y.shape) != out_shape:
                        raise ValueError(f"output shape {tuple(y.shape)} != {out_shape}")
                    err = rel_err(y, y32)
                except Exception:
                    res["error"] = f"run (seed {seed}, input {name}): " + traceback.format_exc()[-1500:]
                    finish("FAIL: solution raised\n" + res["error"])
            tol = max(cfg["tol_factor"] * eager_err, cfg["tol_floor"])
            checks.append(dict(seed=seed, input=name, err=err, eager_err=eager_err, tol=tol, ok=err <= tol))
    res["checks_total"] = len(checks)
    res["checks_passed"] = sum(c["ok"] for c in checks)
    print(f"{'seed':>4} {'input':<12} {'rel_err':>9} {'eager':>9} {'tol':>8}  ok")
    for c in checks:
        print(f"{c['seed']:>4} {c['input']:<12} {c['err']:>9.5f} {c['eager_err']:>9.5f} {c['tol']:>8.4f}  "
              f"{'yes' if c['ok'] else 'NO'}")
    if res["checks_passed"] < res["checks_total"]:
        res["error"] = "incorrect"
        finish("\nFAIL: output differs from the reference beyond tolerance -> score 0")

    fn, mref, m32 = built[cfg["weight_seeds"][0]]
    g = torch.Generator(device="cpu").manual_seed(99)
    pool = [torch.rand(cfg["batch"], *cfg["input_shape"], generator=g).to(dev, dtype) for _ in range(6)]
    with torch.no_grad():
        refs = [m32(p.float()) for p in pool]
    xbuf = torch.empty_like(pool[0])
    rounds, reps = TIMING[a.mode]
    t_eager, t_sol, worst = [], [], 0.0
    with torch.no_grad():
        for _ in range(3):
            mref(pool[0])
            fn(pool[0].clone())
        torch.cuda.synchronize()
        for _ in range(rounds):
            t, _ = time_calls(fn=mref, xbuf=xbuf, pool=pool, refs=refs, reps=reps, torch=torch)
            t_eager += t
            t, w = time_calls(fn=fn, xbuf=xbuf, pool=pool, refs=refs, reps=reps, torch=torch)
            t_sol += t
            worst = max(worst, w)
    tol = max(c["tol"] for c in checks if c["seed"] == cfg["weight_seeds"][0])
    if worst > tol:
        res["error"] = f"timed calls gave wrong outputs (relative error {worst:.4f})"
        finish("\nFAIL: outputs during timing were wrong (stale or cached outputs?) -> score 0")
    me, ms = statistics.median(t_eager), statistics.median(t_sol)
    res.update({"pass": True, "eager_ms": me, "solution_ms": ms, "speedup": me / ms, "mode": a.mode})
    print(f"\neager {cfg['dtype']}: {me:.3f} ms   solution: {ms:.3f} ms   (median per call, batch {cfg['batch']})")
    print(f"SPEEDUP: {me / ms:.3f}x")
    if a.profile:
        agg, nf = profile(fn=fn, x=pool[0], torch=torch)
        total = sum(v[1] for v in agg.values()) or 1e-9
        print(f"\n[profile] {sum(v[0] for v in agg.values()) / nf:.0f} GPU kernels/copies per forward, "
              f"{total / nf:.3f} ms GPU busy per forward (vs {ms:.3f} ms latency; the gap is launch/CPU overhead)")
        for name, (count, t) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:15]:
            print(f"  {t / total * 100:5.1f}%  {t / nf:8.3f} ms/fwd  x{count // nf:<4} {name[:100]}")
    finish("")


if __name__ == "__main__":
    main()
