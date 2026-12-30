"""
Distributed runtime state.

Context-parallelism and expert-parallelism are decoupled by MoE parallel folding.
"""

from contextlib import contextmanager
from typing import Iterator, Optional

import torch

rank: int
"""
Global rank of this process, in [0, world_size).
"""

world_size: int
"""
Total number of processes across all nodes.
"""

device: torch.device
"""
The device for this process. Prefer it over a literal device string when allocating.
"""

device_type: Optional[str] = None
"""
The accelerator type of this process ("cuda" or "npu"), set by setup_device_mesh.

None before setup, in which case the helpers below detect the active accelerator. Keeping this
state here lets the pipeline and operators use one small device boundary without a backend class or
registry.
"""

attn_mesh: torch.distributed.DeviceMesh
"""
Attention view of the rank space: (pp, dp, cp), CP innermost so each CP group is contiguous.

The flattened dp x cp submesh is the FSDP mesh for the attention parameters, meaning everything
outside the routed experts, and the group the load-balance statistics reduce over.
"""

expt_mesh: torch.distributed.DeviceMesh
"""
Expert view of the same rank space: (pp, dp, ep), EP innermost so each EP group is contiguous.

The dp axis of this view groups the ranks holding the same experts, and is the FSDP mesh for
the routed expert weights.
"""

pp_group: torch.distributed.ProcessGroup
"""
Pipeline-parallel group. DualPipeV sends activations and gradients over it point to point.
"""

cp_group: torch.distributed.ProcessGroup
"""
Context-parallel group. Ring attention exchanges K/V over it.
"""

ep_group: torch.distributed.ProcessGroup
"""
Expert-parallel group. The MoE dispatch and combine all-to-alls run over it.
"""

pp_rank: int
"""
Index within the pipeline. Under DualPipeV, rank r holds chunks r and 2 * pp_size - 1 - r.
"""

pp_size: int
"""
Pipeline-parallel degree, set by DistributedCfg.pipeline_parallel_size.
"""

dp_rank: int
"""
Index along the dp axis of attn_mesh, and the only thing deciding which data this rank loads.
"""

dp_size: int
"""
Data-parallel degree of the attention view, world_size // (pp_size * cp_size).
"""

cp_rank: int
"""
Index within the CP group. In ring mode this rank holds blocks cp_rank and
2 * cp_size - cp_rank - 1. In head mode it holds contiguous shard cp_rank.
"""

cp_size: int
"""
Context-parallel degree, set by DistributedCfg.context_parallel_size.
"""

ep_rank: int
"""
Index within the EP group, naming the contiguous block of experts this rank hosts.
"""

ep_size: int
"""
Expert-parallel degree, set by DistributedCfg.expert_parallel_size.
"""


def current_device_type() -> str:
    """
    Return "cuda" or "npu" for this process. Explicit setup state wins; otherwise ask PyTorch's
    device-agnostic accelerator API, then fall back to the available hardware.
    """
    if device_type is not None:
        return device_type
    accelerator = getattr(torch, "accelerator", None)
    if accelerator is not None and accelerator.is_available():
        current = accelerator.current_accelerator()
        if current is not None:
            return current.type
    return "npu" if hasattr(torch, "npu") and torch.npu.is_available() else "cuda"


def current_device() -> int:
    """
    Index of the current accelerator.
    """
    return torch.npu.current_device() if current_device_type() == "npu" else torch.cuda.current_device()


def get_device(index: Optional[int] = None) -> torch.device:
    """
    Device object for this process, at index or at the current accelerator index. The module also
    holds the selected device as the `device` attribute once setup_device_mesh runs.
    """
    return torch.device(current_device_type(), current_device() if index is None else index)


def set_device(device_or_index: torch.device | int) -> None:
    """
    Select this process's accelerator; accepts a torch.device or an index.
    """
    if current_device_type() == "npu":
        index = device_or_index.index if isinstance(device_or_index, torch.device) else device_or_index
        torch.npu.set_device(index)
    else:
        torch.cuda.set_device(device_or_index)


def new_stream(device: Optional[torch.device] = None):
    """
    A new communication stream. CUDA keeps the caller's explicit device.
    """
    if current_device_type() == "npu":
        return torch.npu.Stream()
    return torch.cuda.Stream() if device is None else torch.cuda.Stream(device=device)


def new_event(enable_timing: bool = False):
    """
    A new event for stream ordering. NPU timing is not used by the training path.
    """
    if current_device_type() == "npu":
        return torch.npu.Event()
    return torch.cuda.Event(enable_timing=enable_timing)


def current_stream(device: Optional[torch.device] = None):
    """
    The current stream of this process.
    """
    if current_device_type() == "npu":
        return torch.npu.current_stream()
    return torch.cuda.current_stream() if device is None else torch.cuda.current_stream(device)


def default_stream(device: Optional[torch.device] = None):
    """
    The default compute stream. On NPU the current stream is the default stream outside a
    stream_context, which is where execution contexts are created.
    """
    if current_device_type() == "npu":
        return torch.npu.current_stream()
    return torch.cuda.default_stream() if device is None else torch.cuda.default_stream(device)


@contextmanager
def stream_context(stream) -> Iterator[None]:
    """
    Run the enclosed calls on stream. CUDA keeps the two direct stream switches of execution.py;
    NPU uses torch.npu.stream, whose context is the verified API.
    """
    if current_device_type() == "npu":
        with torch.npu.stream(stream):
            yield
        return
    prev = torch._C._cuda_getCurrentStream(stream.device_index)
    torch._C._cuda_setStream(stream.stream_id, stream.device_index, stream.device_type)
    try:
        yield
    finally:
        torch._C._cuda_setStream(*prev)


def synchronize() -> None:
    """
    Wait for all queued work on this accelerator.
    """
    if current_device_type() == "npu":
        torch.npu.synchronize()
    else:
        torch.cuda.synchronize()


def empty_cache() -> None:
    """
    Release cached accelerator memory.
    """
    if current_device_type() == "npu":
        torch.npu.empty_cache()
    else:
        torch.cuda.empty_cache()


def max_memory_allocated() -> int:
    """
    Peak allocated accelerator bytes since the last reset.
    """
    return torch.npu.max_memory_allocated() if current_device_type() == "npu" else torch.cuda.max_memory_allocated()


def reset_peak_memory_stats() -> None:
    """
    Reset the peak allocated-memory counter.
    """
    if current_device_type() == "npu":
        torch.npu.reset_peak_memory_stats()
    else:
        torch.cuda.reset_peak_memory_stats()


def manual_seed_all(seed: int) -> None:
    """
    Seed every accelerator RNG.
    """
    if current_device_type() == "npu":
        torch.npu.manual_seed_all(seed)
    else:
        torch.cuda.manual_seed_all(seed)


def get_rng_state():
    """
    This accelerator's RNG state, for checkpointing.
    """
    return torch.npu.get_rng_state() if current_device_type() == "npu" else torch.cuda.get_rng_state()


def set_rng_state(state) -> None:
    """
    Restore this accelerator's RNG state.
    """
    if current_device_type() == "npu":
        torch.npu.set_rng_state(state)
    else:
        torch.cuda.set_rng_state(state)


def range_push(name: str) -> None:
    """
    Begin a profiler range on CUDA; no-op on NPU until an NPU profiler integration is added.
    """
    if current_device_type() == "cuda":
        import torch.cuda.nvtx as nvtx

        nvtx.range_push(name)


def range_pop() -> None:
    """
    End a profiler range on CUDA; no-op on NPU.
    """
    if current_device_type() == "cuda":
        import torch.cuda.nvtx as nvtx

        nvtx.range_pop()
