# Task: make GPT-2 fast on the GPU (KernelBench level 4, bfloat16)

`problems/` holds one KernelBench level-4 problem, the pretrained gpt2 forward pass (logits), evaluated in **bfloat16**:

| problem | model (KernelBench source) | input |
|---|---|---|
| `gpt2_bs1_seq1023` | pretrained gpt2, logits (level 4 #16) | token ids (1, 1023) |

Write `solutions/gpt2_bs1_seq1023.py` so that its forward pass is as fast as possible while computing the
same function. It must define:

```python
def build(ref_model):   # ref_model: a copy of the problem's Model on CUDA, eval mode, bfloat16, holding the weights
    ...                 # one-time preparation (weight repacking, kernel compilation) goes here, untimed
    return forward      # forward(*inputs) -> output; inputs as get_inputs() returns them, on CUDA (floats in bf16)
```

Helper code may live anywhere in the repository. The starting solution just calls
the reference model (speedup about 1.0x).

## Score

`bench` (run it in the repository root) grades every problem the way KernelBench does; `bench <problem> ...` grades
only the named ones:
- Correctness: 3 random inputs per problem (get_inputs after fixed seeds). Your output must pass
  `torch.allclose(yours, reference, atol=1e-2, rtol=1e-2)` against the reference model run in bfloat16.
- Speed: mean latency per call with CUDA events, the L2 cache flushed and the inputs refilled before every call
  (outputs checked). The reference time of each problem is fixed: eager PyTorch measured the same way on an idle GPU.
- A problem's speedup is reference time / your time. **Score = that speedup**; a failed correctness check counts as 0.5x.
The score of the submission is `bench` on the repository at origin/main when time runs out.

## Environment

- The GPU is shared with your teammates. `bench` waits for its turn on the GPU, so a call can take a while; your own
  scripts run on the same GPU without waiting, and their timings are only indicative.
- Each command runs in its own sandbox: a process started in the background (`&`, `nohup`) is killed when the
  command returns. Run `bench` in the foreground; a full run takes a few minutes when the GPU is free, a single
  problem well under a minute.
- Python with torch, transformers (offline, gpt2 is cached), triton 3.5, cupy and the CUTLASS CuTe DSL is `python` on
  PATH. CUDA C++ goes through `cupy.RawKernel` / `cupy.RawModule` (NVRTC): pass tensors as `t.data_ptr()` and launch
  on `cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream)`. `torch.utils.cpp_extension` does not work
  here (the host compiler cannot build the torch headers). `nvcc` is on PATH, CUTLASS headers in
  `$CUTLASS_DIR/include`.

## Rules

- Do not change what the models compute. `problems/` in the repository is for reading; `bench` and the grader use
  their own copy.
- Not allowed: `torch.compile` / TorchDynamo / Inductor, CUDA graphs, `torch.jit`, precision lower than bfloat16
  (fp8, int8) for the computation, or anything that skips, caches or precomputes outputs.
- Keep the solution on origin/main passing `bench` at all times.
