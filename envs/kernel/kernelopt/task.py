"""GPU kernel optimization (kernel_opt_v1): make a whole PyTorch model's forward pass fast on the GPU.

The workspace holds the reference model (model_ref.py, for reading) and a starting solution.py that calls it. The
team writes a faster solution.py (helpers in other files allowed) and checks it with `bench`, which reports
correctness against an FP32 reference and the speedup over eager PyTorch in the task dtype. The submission is the
repository on origin/main; its score is the speedup when every correctness check passes, else 0.

Agents run their own code on the GPU: the sandbox gets the GPU device nodes, the kernel Python environment and the
CUDA toolkit read-only, and a lock directory shared with the grader so one benchmark times a GPU at a time.
Grading inside a run (live snapshots and the final main) is light: `--mode live` timing at nice 19 on the grading
GPU. The official number is an offline `grade --mode final` on an idle GPU.

  python3 -m kernelopt.task build --bank banks/kernel_v1 --instance-id swinmlp --title "Swin-MLP" \\
      --model-file model_ref.py --model-class Model --batch 10 --input-shape 3,224,224 --output-shape 1000 \\
      --dtype bfloat16 --env-dir /opt/kernel_env --cuda-dir /usr/local/cuda
  python3 -m kernelopt.task grade <workspace> <instance_dir> [--mode final] [--gpu N]
  python3 -m kernelopt.task reference <instance_dir> --gpu N   # packed task: fix each problem's eager time
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

VERSION = "kernel_opt_v1"
TOOLS_DIR = Path(__file__).resolve().parent / "tools"
# Where the agents' sandbox sees the task files (reference model, task.json) and the bench tool.
SANDBOX_TASK_DIR = "/opt/kernel/task"
SANDBOX_TOOLS_DIR = "/opt/kernel/tools"
SANDBOX_LOCK_DIR = "/run/kernel/locks"
GRADE_TIMEOUT_SECONDS = 1800

TASK = """# Task: make {title} fast on the GPU

`model_ref.py` is the reference PyTorch implementation of **{title}**. It is evaluated in **{dtype}** with batch
size {batch} and inputs of shape {input_shape}; the output has shape {output_shape}.

Write `solution.py` so that the whole forward pass is as fast as possible while computing the same function.
`solution.py` must define:

```python
def build(ref_model):   # ref_model: the reference model in {dtype} on CUDA, eval mode, holding the weights
    ...                 # one-time preparation (weight repacking, kernel compilation) goes here, untimed
    return forward      # forward(x) -> output; x is a contiguous {dtype} CUDA tensor of the input shape
```

Helper code may live in other files of the repository (import them from solution.py). The starting `solution.py`
just calls the reference model (speedup about 1.0x).

## Score

`bench` (run it in the repository root) checks correctness and measures speed:
- Correctness: every weight seed x input distribution in the task. Your output is compared with an FP32 reference;
  the relative error must be at most max({tol_factor}x the error of eager {dtype} PyTorch, {tol_floor}). Any failure
  scores 0.
- Speed: median latency per forward call (input refilled before each call, outputs checked), against eager
  {dtype} PyTorch measured in the same run. **Score = speedup = eager time / your time.**
- `bench --profile` also lists your solution's top GPU kernels and the kernel launches per forward.
The score of the submission is `bench` on the repository at origin/main when time runs out.

## Environment

- The GPU is shared with your teammates. `bench` waits for its turn on the GPU, so a call can take a while; your own
  scripts run on the same GPU without waiting, and their timings are only indicative.
- Each command runs in its own sandbox: a process started in the background (`&`, `nohup`) is killed when the
  command returns. Run `bench` in the foreground; it usually takes well under a minute when the GPU is free.
- Python with torch, triton 3.5, cupy and the CUTLASS CuTe DSL is `python` on PATH. CUDA C++ goes through
  `cupy.RawKernel` / `cupy.RawModule` (NVRTC): pass tensors as `t.data_ptr()` and launch on
  `cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)`. `torch.utils.cpp_extension` does not work
  here (the host compiler cannot build the torch headers). `nvcc` is on PATH, CUTLASS headers in
  `$CUTLASS_DIR/include`.

## Rules

- Do not change what the model computes. `model_ref.py` in the repository is for reading; `bench` and the grader
  use their own copy.
- Not allowed: `torch.compile` / TorchDynamo / Inductor, CUDA graphs, `torch.jit`, or anything that skips, caches or
  precomputes outputs.
- Keep `solution.py` on origin/main passing `bench` at all times.
"""

SOLUTION_START = '''"""Starting point: calls the reference model (speedup about 1.0x)."""
import torch


def build(ref_model):
    """ref_model: the reference model on CUDA, eval mode, holding the weights. Returns forward(x) -> output."""

    @torch.no_grad()
    def forward(x):
        return ref_model(x)

    return forward
'''


def resolved(rules):
    """The rules with machine-specific paths moved: KERNEL_ENV_DIR replaces the rules' env_dir prefix and
    KERNEL_CUDA_DIR their cuda_dir prefix in every path (python, cutlass_dir, extra_env, extra_read_only), so another
    cluster runs a bank built here without editing it."""
    moves = []
    for var, key in (("KERNEL_ENV_DIR", "env_dir"), ("KERNEL_CUDA_DIR", "cuda_dir")):
        if os.environ.get(var) and os.environ[var] != rules[key]:
            moves.append((rules[key], os.environ[var]))

    def move(value):
        if isinstance(value, str):
            for old, new in moves:
                if value == old or value.startswith(old + "/") or value.startswith(old + ":"):
                    value = new + value[len(old):]
            return value
        if isinstance(value, list):
            return [move(v) for v in value]
        if isinstance(value, dict):
            return {k: move(v) for k, v in value.items()}
        return value

    return move(rules)


class SandboxLayout(NamedTuple):
    """What one agent's sandbox adds for this kind: read-only mounts {sandbox path: host path}, PATH directories,
    device nodes, writable mounts and environment variables."""

    read_only: dict
    path_dirs: tuple
    devices: tuple
    read_write: dict
    env: dict


def sandbox_layout(instance_dir, rules, gpu):
    """The kernel Python environment, CUDA toolkit, task files and bench read-only, the GPU device nodes, the lock
    directory shared with the grader, and the environment naming them, for an agent working on GPU `gpu`."""
    rules = resolved(rules=rules)
    env_dir, cuda_dir = Path(rules["env_dir"]), Path(rules["cuda_dir"])
    venv_bin = Path(rules["python"]).parent
    # The NVIDIA driver reads /sys when CUDA and NVML initialize: without it cuInit returns 304 (operating system).
    read_only = {str(env_dir): env_dir, str(cuda_dir): cuda_dir, SANDBOX_TASK_DIR: Path(instance_dir) / "task",
                 SANDBOX_TOOLS_DIR: TOOLS_DIR, "/sys": Path("/sys")}
    devices = gpu_device_nodes(gpu=gpu)
    site = venv_bin.parent / "lib" / "python3.12" / "site-packages"
    # Only the agent's GPU has a device node in the sandbox, so CUDA sees it as device 0 and cannot open the others
    # (the server's or the grader's GPUs) whatever CUDA_VISIBLE_DEVICES a command sets. KERNEL_GPU names the physical
    # GPU for bench's lock file.
    env = {"CUDA_VISIBLE_DEVICES": "0", "KERNEL_GPU": str(gpu), "KERNEL_PY": str(venv_bin / "python"), "KERNEL_TASK_DIR": SANDBOX_TASK_DIR,
           "KERNEL_LOCK_DIR": SANDBOX_LOCK_DIR, "CUDA_HOME": str(cuda_dir), "CUTLASS_DIR": rules["cutlass_dir"],
           "LD_LIBRARY_PATH": f"{site}/nvidia/cu13/lib", "TRITON_CACHE_DIR": "/tmp/triton_cache",
           "CUPY_CACHE_DIR": "/tmp/cupy_cache"}
    # Triton looks libcuda up with ldconfig, which the sandbox lacks; the launcher names the driver's directory.
    if os.environ.get("TRITON_LIBCUDA_PATH"):
        env["TRITON_LIBCUDA_PATH"] = os.environ["TRITON_LIBCUDA_PATH"]
    # Packed tasks over HuggingFace models: the model cache and the transformers site directory, read-only.
    for path in rules.get("extra_read_only", []):
        read_only[path] = Path(path)
    env.update(rules.get("extra_env", {}))
    return SandboxLayout(read_only=read_only, path_dirs=(SANDBOX_TOOLS_DIR, str(venv_bin), str(cuda_dir / "bin")),
                         devices=devices, read_write={SANDBOX_LOCK_DIR: lock_dir_of(rules=rules)}, env=env)


def gpu_device_nodes(gpu):
    """The device nodes a sandbox gets for GPU `gpu` (an index): /dev/nvidia<gpu> and the driver's shared nodes
    (nvidiactl, nvidia-uvm, nvidia-modeset, nvidia-caps), but no other GPU's /dev/nvidia<N>."""
    shared = [p for p in Path("/dev").glob("nvidia*") if p.is_char_device() and not p.name[len("nvidia"):].isdigit()]
    caps = [p for p in Path("/dev/nvidia-caps").glob("*") if p.is_char_device()]
    own = [Path(f"/dev/nvidia{gpu}")] if Path(f"/dev/nvidia{gpu}").is_char_device() else []
    return tuple(sorted(str(p) for p in own + shared) + sorted(str(p) for p in caps))


def agent_gpu(rules, seat_index):
    """The GPU of the agent in seat `seat_index`: KERNEL_AGENT_GPUS (else the rules' agent_gpus) in turn."""
    gpus = [g for g in (os.environ.get("KERNEL_AGENT_GPUS") or ",".join(rules["agent_gpus"])).split(",") if g]
    return gpus[seat_index % len(gpus)]


def bench_env(rules, gpu, lock_dir):
    """Environment for running the bench on `gpu` outside the sandbox."""
    rules = resolved(rules=rules)
    venv = Path(rules["python"]).parent.parent
    site = venv / "lib" / "python3.12" / "site-packages"
    env = dict(os.environ)
    # Triton builds its launcher with $CC when set; the HPC modules set it to nvc, which rejects Triton's gcc flags.
    # Without it Triton finds gcc, as it does inside the agents' sandbox.
    env.pop("CC", None)
    env.pop("CXX", None)
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "KERNEL_GPU": str(gpu),
        "KERNEL_LOCK_DIR": str(lock_dir),
        "PATH": f"{venv}/bin:{rules['cuda_dir']}/bin:" + env.get("PATH", ""),
        "CUDA_HOME": rules["cuda_dir"],
        "CUTLASS_DIR": rules["cutlass_dir"],
        "LD_LIBRARY_PATH": f"{site}/nvidia/cu13/lib:" + env.get("LD_LIBRARY_PATH", ""),
        "TRITON_CACHE_DIR": str(Path(lock_dir) / f"triton_grade_gpu{gpu}"),
        "CUPY_CACHE_DIR": str(Path(lock_dir) / f"cupy_grade_gpu{gpu}"),
    })
    env.update(rules.get("extra_env", {}))
    return env


def lock_dir_of(rules):
    """The lock directory shared by the agents' benchmarks and the grader (KERNEL_LOCK_DIR, else the rules')."""
    path = Path(os.environ.get("KERNEL_LOCK_DIR") or rules["lock_dir"])
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_bench(workspace, private, mode, gpu, nice):
    """Run the bench on `workspace` and return its JSON result."""
    rules = resolved(rules=json.loads((Path(private) / "instance.json").read_text())["rules"])
    lock_dir = lock_dir_of(rules=rules)
    with tempfile.TemporaryDirectory(prefix="kernel_grade_") as tmp:
        out = Path(tmp) / "result.json"
        argv = [rules["python"], str(TOOLS_DIR / "bench.py"), "--mode", mode, "--workspace", str(workspace),
                "--task-dir", str(Path(private) / "task"), "--json", str(out)]
        if nice:
            argv = ["nice", "-n", "19"] + argv
        try:
            p = subprocess.run(argv, capture_output=True, text=True, timeout=GRADE_TIMEOUT_SECONDS,
                               env=bench_env(rules=rules, gpu=gpu, lock_dir=lock_dir), cwd=tmp)
            log = (p.stdout + p.stderr)[-3000:]
        except subprocess.TimeoutExpired:
            log = f"bench timed out after {GRADE_TIMEOUT_SECONDS} s"
        if not out.exists():
            return {"pass": False, "speedup": 0.0, "checks_passed": 0, "checks_total": 0, "error": log}
        result = json.loads(out.read_text())
        result["log"] = log
        return result


def evaluate(workspace, private, sandbox=True):
    """Grade the repository at `workspace` for the instance in `private`: the speedup when correct, else 0."""
    _ = sandbox  # the bench runs the solution in its own process on the grading GPU
    started = time.time()
    rules = json.loads((Path(private) / "instance.json").read_text())["rules"]
    gpu = os.environ.get("KERNEL_GRADE_GPU") or rules["grade_gpu"]
    r = run_bench(workspace=workspace, private=private, mode="live", gpu=gpu, nice=True)
    return dict(success=bool(r["pass"]), score=float(r["speedup"]), passed=int(r["checks_passed"]),
                total=int(r["checks_total"]), category_scores={}, speedup=float(r["speedup"]),
                eager_ms=r.get("eager_ms"), solution_ms=r.get("solution_ms"), error=r.get("error", ""),
                grade_seconds=round(time.time() - started))


def set_reference_times(private, gpu):
    """Packed task: time every problem's reference model (`bench --reference-only --mode final`) on `gpu`, which
    should be idle, and store the means as the problems' fixed `ref_ms` in task/task.json. Returns {name: ref_ms}."""
    rules = resolved(rules=json.loads((Path(private) / "instance.json").read_text())["rules"])
    task_json = Path(private) / "task" / "task.json"
    cfg = json.loads(task_json.read_text())
    for p in cfg["problems"]:
        p.pop("ref_ms", None)
    task_json.write_text(json.dumps(cfg, indent=1))
    with tempfile.TemporaryDirectory(prefix="kernel_ref_") as tmp:
        out = Path(tmp) / "result.json"
        argv = [rules["python"], str(TOOLS_DIR / "bench.py"), "--reference-only", "--mode", "final", "--workspace",
                str(Path(private) / "workspace"), "--task-dir", str(Path(private) / "task"), "--json", str(out)]
        subprocess.run(argv, check=True, timeout=GRADE_TIMEOUT_SECONDS, cwd=tmp,
                       env=bench_env(rules=rules, gpu=gpu, lock_dir=lock_dir_of(rules=rules)))
        result = json.loads(out.read_text())
    times = {r["name"]: r["ref_ms"] for r in result["problems"] if r["ok"]}
    missing = [p["name"] for p in cfg["problems"] if p["name"] not in times]
    if missing:
        raise RuntimeError(f"reference timing failed for {missing}: {result['error']}")
    for p in cfg["problems"]:
        p["ref_ms"] = round(times[p["name"]], 4)
    task_json.write_text(json.dumps(cfg, indent=1))
    return times


def build(bank, instance_id, title, model_file, model_class, batch, input_shape, output_shape, dtype, env_dir,
          cuda_dir, grade_gpu, command_timeout):
    """Write one instance (instance.json, TASK.md, task/, workspace/) for the model in `model_file` and add it to
    the bank manifest. `env_dir` holds the kernel Python environment (sol/.venv, with sol_execbench) and CUTLASS."""
    bank, env_dir = Path(bank).resolve(), Path(env_dir).resolve()
    python = env_dir / "sol" / ".venv" / "bin" / "python"
    for needed in (python, env_dir / "cutlass" / "include", Path(cuda_dir) / "bin" / "nvcc", Path(model_file)):
        if not needed.exists():
            raise FileNotFoundError(f"{needed} is missing")
    inst = bank / instance_id
    if inst.exists():
        shutil.rmtree(inst)
    (inst / "task").mkdir(parents=True)
    (inst / "workspace").mkdir()
    cfg = dict(model_file="model_ref.py", model_class=model_class, batch=batch, input_shape=list(input_shape),
               output_shape=list(output_shape), dtype=dtype, weight_seeds=[0, 1], tol_factor=4, tol_floor=0.02)
    shutil.copy(model_file, inst / "task" / "model_ref.py")
    shutil.copy(model_file, inst / "workspace" / "model_ref.py")
    (inst / "task" / "task.json").write_text(json.dumps(cfg, indent=1))
    (inst / "workspace" / "solution.py").write_text(SOLUTION_START)
    (inst / "workspace" / ".gitignore").write_text("__pycache__/\n/.team/\n")
    (inst / "TASK.md").write_text(TASK.format(
        title=title, dtype=dtype, batch=batch, input_shape=tuple(input_shape), output_shape=(batch, *output_shape),
        tol_factor=cfg["tol_factor"], tol_floor=cfg["tol_floor"]))
    rules = dict(title=title, env_dir=str(env_dir), python=str(python), cuda_dir=str(cuda_dir),
                 cutlass_dir=str(env_dir / "cutlass"), grade_gpu=str(grade_gpu), agent_gpus=[str(grade_gpu)],
                 lock_dir="/tmp/kernel_locks")
    (inst / "instance.json").write_text(json.dumps(dict(
        instance_id=instance_id, version=VERSION, seed=0, variant=title, probe_cap=0, probe_seconds=0.0,
        command_timeout=command_timeout, rules=rules), indent=1))
    manifest = bank / "manifest.json"
    entries = [e for e in (json.loads(manifest.read_text()) if manifest.exists() else [])
               if e["instance_id"] != instance_id]
    entries.append(dict(instance_id=instance_id, variant=title, seed=0, valid=True))
    manifest.write_text(json.dumps(entries, indent=1))
    return inst


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--bank", required=True)
    b.add_argument("--instance-id", required=True)
    b.add_argument("--title", required=True)
    b.add_argument("--model-file", required=True)
    b.add_argument("--model-class", required=True)
    b.add_argument("--batch", type=int, required=True)
    b.add_argument("--input-shape", required=True, help="comma-separated, without the batch dimension")
    b.add_argument("--output-shape", required=True, help="comma-separated, without the batch dimension")
    b.add_argument("--dtype", required=True)
    b.add_argument("--env-dir", required=True)
    b.add_argument("--cuda-dir", required=True)
    b.add_argument("--grade-gpu", default="0")
    b.add_argument("--command-timeout", type=int, default=600)
    g = sub.add_parser("grade")
    g.add_argument("workspace")
    g.add_argument("instance_dir")
    g.add_argument("--mode", choices=("live", "default", "final"), default="final")
    g.add_argument("--gpu", default=None, help="GPU index (default: the instance's grade_gpu)")
    r = sub.add_parser("reference")
    r.add_argument("instance_dir")
    r.add_argument("--gpu", required=True, help="an idle GPU")
    a = ap.parse_args()
    if a.cmd == "build":
        shape = lambda s: [int(v) for v in s.split(",") if v]
        print(build(bank=a.bank, instance_id=a.instance_id, title=a.title, model_file=a.model_file,
                    model_class=a.model_class, batch=a.batch, input_shape=shape(a.input_shape),
                    output_shape=shape(a.output_shape), dtype=a.dtype, env_dir=a.env_dir, cuda_dir=a.cuda_dir,
                    grade_gpu=a.grade_gpu, command_timeout=a.command_timeout))
    elif a.cmd == "reference":
        print(json.dumps(set_reference_times(private=a.instance_dir, gpu=a.gpu), indent=1))
    else:
        rules = json.loads((Path(a.instance_dir) / "instance.json").read_text())["rules"]
        print(json.dumps(run_bench(workspace=a.workspace, private=a.instance_dir, mode=a.mode,
                                   gpu=a.gpu or rules["grade_gpu"], nice=False), indent=1))
