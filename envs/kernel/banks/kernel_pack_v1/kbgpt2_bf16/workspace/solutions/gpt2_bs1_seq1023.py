"""Starting point for gpt2_bs1_seq1023: calls the reference model (speedup about 1.0x)."""
import torch


def build(ref_model):
    """ref_model: a copy of the reference model on CUDA (eval mode, bfloat16). Returns forward(*inputs) -> output."""

    @torch.no_grad()
    def forward(*inputs):
        return ref_model(*inputs)

    return forward
