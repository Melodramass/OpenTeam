"""GPU smoke test for kernel_opt_v1, run by hand on a GPU node (not collected by pytest).

Builds the same bwrap sandbox an env_bridge agent gets (kernelopt.task.sandbox_layout) around a scratch clone of the instance workspace, then inside it: shows the GPU, checks that no other GPU is reachable, runs a Triton kernel,
runs a cupy RawKernel, and runs `bench` and `bench --profile` on the starting solution. Finally grades the workspace with evaluate().

  KERNEL_AGENT_GPUS=2 KERNEL_GRADE_GPU=3 \\
      .venv/bin/python envs/kernel/tests/gpu_smoke.py envs/kernel/banks/kernel_pack_v1/kbgpt2_bf16
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from glossogen.team_workspace.sandbox_command import SandboxMounts, sandbox_argv
from kernelopt import task as kernel_task

TRITON_TEST = r'''
import torch, triton, triton.language as tl
@triton.jit
def add(x, y, o, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B); m = i < n
    tl.store(o + i, tl.load(x + i, mask=m) + tl.load(y + i, mask=m), mask=m)
x = torch.randn(4096, device="cuda"); y = torch.randn_like(x); o = torch.empty_like(x)
add[(4,)](x, y, o, 4096, B=1024); torch.cuda.synchronize()
print("triton", triton.__version__, "ok" if torch.allclose(o, x + y) else "WRONG")
'''
CUPY_TEST = r'''
import torch, cupy as cp
k = cp.RawKernel(r"""extern "C" __global__ void dbl(const float* x, float* y, int n){
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) y[i] = 2.f * x[i];}""", "dbl")
x = torch.randn(1000, device="cuda"); y = torch.empty_like(x)
k((4,), (256,), (x.data_ptr(), y.data_ptr(), cp.int32(1000)),
  stream=cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream))
torch.cuda.synchronize(); print("cupy", "ok" if torch.allclose(y, 2 * x) else "WRONG")
'''


ISOLATION_TEST = """
import os, subprocess, sys
import torch
visible = torch.cuda.device_count()
other = subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.device_count())"], capture_output=True,
                       text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "1"}).stdout.strip()
print("isolation ok" if visible == 1 and other == "0" else f"isolation FAILED: visible={visible} other_gpu={other}")
"""


def main():
    instance_dir = Path(sys.argv[1]).resolve()
    rules = json.loads((instance_dir / "instance.json").read_text())["rules"]
    gpu = kernel_task.agent_gpu(rules=rules, seat_index=0)
    with tempfile.TemporaryDirectory(prefix="kernel_smoke_") as tmp:
        clone = Path(tmp) / "clone"
        shutil.copytree(instance_dir / "workspace", clone)
        (clone / "triton_test.py").write_text(TRITON_TEST)
        (clone / "cupy_test.py").write_text(CUPY_TEST)
        (clone / "isolation_test.py").write_text(ISOLATION_TEST)
        layout = kernel_task.sandbox_layout(instance_dir=instance_dir, rules=rules, gpu=gpu)
        mounts = SandboxMounts(clone=clone, origin=None, team_view=None, team_socket=None, team_bin=None,
                               tmp=Path(tmp) / "tmp", env_sockets={}, reference=None, data_room=None, image=None,
                               overlay=None, read_only=layout.read_only, path_dirs=layout.path_dirs,
                               devices=layout.devices, read_write=layout.read_write)
        print("gpu:", gpu, "devices:", " ".join(layout.devices))
        for name, command in (("gpu", "nvidia-smi -L; python -c 'import torch; print(torch.cuda.get_device_name(0))'"),
                              ("isolation", "python isolation_test.py"),
                              ("triton", "python triton_test.py"), ("cupy", "python cupy_test.py"),
                              ("bench", "rm -f triton_test.py cupy_test.py isolation_test.py; bench"),
                              ("profile", "bench --profile")):
            argv = sandbox_argv(command=command, mounts=mounts, env=layout.env)
            p = subprocess.run(argv, capture_output=True, text=True, timeout=1200, env={})
            print(f"===== {name} (exit {p.returncode})\n{(p.stdout + p.stderr)[-2500:]}")
        print("===== evaluate() on the workspace:")
        print(json.dumps(kernel_task.evaluate(workspace=clone, private=instance_dir), indent=1))


if __name__ == "__main__":
    main()
