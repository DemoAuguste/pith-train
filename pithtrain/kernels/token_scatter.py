"""
Picker of scatter_by_expert: the CuTe-DSL kernel in token_scatter_sm90 on SM90, the TIRx kernel in
token_scatter_sm100 on SM100.
"""

from itertools import accumulate
from typing import Optional

import torch

from pithtrain.kernels.arch import ARCH_MAJOR, BACKEND

__all__ = ["GEMM_ALLOC_ALIGNMENT", "scatter_by_expert"]

GEMM_ALLOC_ALIGNMENT = 1024


def npu_scatter_by_expert(input_tokens: torch.Tensor, expert_idxs: torch.Tensor, num_groups: int, padding_alignment: int = 128, group_counts: Optional[list[int]] = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """
    Stable, portable scatter_by_expert. Groups are padded to padding_alignment and the returned
    allocation is padded to GEMM_ALLOC_ALIGNMENT rows, matching the kernel contract.
    """
    device = input_tokens.device
    num_tokens = input_tokens.shape[0]
    if expert_idxs.numel() != num_tokens:
        raise ValueError("expert_idxs length does not match input_tokens")
    if num_tokens == 0:
        empty = input_tokens.new_empty((0, *input_tokens.shape[1:]))
        return (
            empty,
            torch.empty(0, dtype=torch.long, device=device),
            torch.empty(0, dtype=torch.int32, device=device),
            torch.empty(0, dtype=torch.int32, device=device),
            [],
        )
    ids = expert_idxs.to(torch.long)
    if group_counts is None:
        counts = torch.zeros(num_groups, dtype=torch.long, device=device)
        counts.scatter_add_(0, ids, torch.ones(num_tokens, dtype=torch.long, device=device))
        counts_host = counts.tolist()
    else:
        counts_host = list(group_counts)
        if len(counts_host) != num_groups or sum(counts_host) != num_tokens:
            raise ValueError("group_counts must have num_groups entries summing to num_tokens")
        counts = torch.tensor(counts_host, dtype=torch.long, device=device)
    ks_host = [((count + padding_alignment - 1) // padding_alignment) * padding_alignment for count in counts_host]
    offs_host = list(accumulate(ks_host))
    total = offs_host[-1] if offs_host else 0
    offs = torch.tensor(offs_host, dtype=torch.long, device=device)
    ks = torch.tensor(ks_host, dtype=torch.long, device=device)
    group_starts = offs - ks
    first_in_order = torch.cumsum(counts, 0) - counts
    order = torch.argsort(ids, stable=True)
    sorted_ids = ids[order]
    destination = group_starts[sorted_ids] + torch.arange(num_tokens, device=device) - first_in_order[sorted_ids]
    reverse = torch.empty_like(destination)
    reverse[order] = destination
    alloc_rows = (total + GEMM_ALLOC_ALIGNMENT - 1) // GEMM_ALLOC_ALIGNMENT * GEMM_ALLOC_ALIGNMENT
    output = torch.zeros((alloc_rows, *input_tokens.shape[1:]), dtype=input_tokens.dtype, device=device)
    output[destination] = input_tokens[order]
    return output[:total], reverse, offs.to(torch.int32), ks.to(torch.int32), ks_host


def scatter_by_expert(input_tokens: torch.Tensor, expert_idxs: torch.Tensor, num_groups: int, padding_alignment: int = 128, group_counts: Optional[list[int]] = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """
    Reorder input_tokens by expert_idxs into expert-major groups, each padded with zero rows to
    a multiple of padding_alignment. Returns (output_tokens, reverse_shuffle_idxs,
    grouped_mm_offs, ks_tensor, ks).

    - input_tokens: (num_tokens, hidden) with unit inner stride (any row stride, any dtype).
      expert_idxs: int64 (num_tokens,) contiguous, values in [0, num_groups), length num_tokens.
      Inputs are not modified.
    - group_counts: the true rows per group on the host, if known; ks then follows without the
      device-to-host copy (and host sync), and must match expert_idxs.
    - output_tokens: (sum(ks), hidden) row-major in input_tokens' dtype, a prefix view of an
      allocation whose rows past sum(ks), up to a multiple of 1024, are zero too. Group g occupies
      rows [grouped_mm_offs[g - 1], grouped_mm_offs[g]), its tokens first, then zero rows.
    - reverse_shuffle_idxs: int64 (num_tokens,), the output row of each input token.
    - grouped_mm_offs: int32 (G,) cumulative padded group ends. ks_tensor: int32 (G,) padded group
      sizes (zero for an empty group). ks: the same as a host list.
    - num_tokens == 0 returns empty tensors, grouped_mm_offs and ks_tensor of shape (0,), and
      ks == [].

    Rows are copied exactly. Placement within a group: token order on SM90 (so every output is
    deterministic); unspecified on SM100 (atomic_add order, not deterministic; with more than 1024
    groups SM100 takes a PyTorch path, in token order). Consumers locate a token only through
    reverse_shuffle_idxs. An expert_idxs length other than num_tokens raises ValueError (also for
    num_tokens == 0).
    """
    if BACKEND != "cuda":
        return npu_scatter_by_expert(input_tokens, expert_idxs, num_groups, padding_alignment, group_counts)
    match ARCH_MAJOR:
        case 9:
            from pithtrain.kernels.token_scatter_sm90 import scatter_by_expert_sm90
            return scatter_by_expert_sm90(input_tokens, expert_idxs, num_groups, padding_alignment, group_counts)
        case 10:
            from pithtrain.kernels.token_scatter_sm100 import scatter_by_expert_sm100
            return scatter_by_expert_sm100(input_tokens, expert_idxs, num_groups, padding_alignment, group_counts)
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")
