# kernel

GPU kernel optimization as the `kernel_opt_v1` instance kind of the `env_bridge` scenario. The team gets a PyTorch model and makes its forward pass fast on the GPU, working in one shared repository. The paper uses GPT-2 from KernelBench level 4 (`level4/16_gpt2_bs1_seq1023.py`, BF16, batch 1, sequence length 1023) with a 6-hour budget. That instance is `banks/kernel_pack_v1/kbgpt2_bf16`.

## Scoring

The agents' `bench` command (`kernelopt/tools/bench.py`, which hands packed tasks to `suite_bench.py`) grades `solutions/<problem>.py` the way KernelBench does. It checks the output against the reference model with `torch.allclose` on several input trials, using the `atol` and `rtol` in `task/task.json`. Then it times the solution with CUDA events, flushing the L2 cache and refilling the inputs before every call. A problem's speedup is its fixed eager time (`ref_ms`, 7.5115 ms on a GB200) divided by the solution's mean latency. A problem that fails counts as `fail_speedup` (0.5). Source that uses `torch.compile`, Dynamo or Inductor, CUDA graphs or `torch.jit` is rejected.

Timing has three modes. `default` is the agents' `bench`. `live` grades during a run with fewer calls at nice 19. `final` gives the reported number, measured offline on an idle GPU:

```bash
python -m kernelopt.task grade <workspace> banks/kernel_pack_v1/kbgpt2_bf16 --mode final --gpu 0
```

`ref_ms` depends on the GPU. On other hardware, measure it again before a run with `python -m kernelopt.task reference banks/kernel_pack_v1/kbgpt2_bf16 --gpu 0` on an idle GPU.

## GPUs and the sandbox

The agents' bwrap sandbox gets these read-only: the kernel Python environment (`rules.env_dir`), the CUDA toolkit, the task files at `/opt/kernel/task` and the bench at `/opt/kernel/tools`, which is on `PATH`. It also gets the GPU device nodes and the lock directory at `/run/kernel/locks`. The lock directory is shared with the grader, so only one benchmark times a GPU at a time.

Agents take GPUs from `KERNEL_AGENT_GPUS` (comma-separated, else `rules.agent_gpus`) in seat order. Grading uses `KERNEL_GRADE_GPU` (else `rules.grade_gpu`), and `KERNEL_LOCK_DIR` overrides `rules.lock_dir`. If Triton cannot find `libcuda.so.1` inside the sandbox, set `TRITON_LIBCUDA_PATH` to the directory that holds it.

## Kernel environment

The instance expects the environment at `/opt/kernel_env` and CUDA at `/usr/local/cuda`. `KERNEL_ENV_DIR` and `KERNEL_CUDA_DIR` move both prefixes, everywhere they appear in the instance's rules. The environment holds:

- `sol/`: [NVIDIA SOL-ExecBench](https://github.com/NVIDIA/SOL-ExecBench) at `a9fa080`, with its uv environment in `sol/.venv` (torch 2.9.0+cu130, triton 3.5.0, cupy-cuda13x 14.0.1). On aarch64 we use triton 3.5.0 because the fbtriton build in its Dockerfile has no `launch.h`.
- `cutlass/`: CUTLASS v4.4.1.
- `hf_site2/`: transformers 4.57.1, which the GPT-2 reference imports (on `PYTHONPATH`).
- `hf_home/`: the `gpt2` config, for offline loading.

On our nodes, `torch.utils.cpp_extension` could not build against the torch headers with the host gcc (14 and later), so agents compile CUDA C++ through cupy (NVRTC). The bench's `--profile` uses SOL-ExecBench's CUPTI collector, because the torch profiler recorded no CUDA kernels on these nodes.

Tests: `pytest envs/kernel/tests`. `tests/gpu_smoke.py` needs a GPU and the environment.
