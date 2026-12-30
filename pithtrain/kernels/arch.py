"""
Device capability of this process, the one place in pithtrain that probes it.

CUDA gets the SM90/SM100 capability and multiprocessor count as before. NPU reports its backend
without touching torch.cuda, so importing pithtrain.kernels is safe there; the kernel pickers read
BACKEND to take their pure-PyTorch branches or reject an unsupported feature.
"""

import torch

__all__ = ["ARCH_MAJOR", "BACKEND", "NATIVE_E8M0", "SM_COUNT"]


def detect_backend() -> str:
    """
    Return the active accelerator type without requiring CUDA.
    """
    accelerator = getattr(torch, "accelerator", None)
    if accelerator is not None and accelerator.is_available():
        current = accelerator.current_accelerator()
        if current is not None:
            return current.type
    if hasattr(torch, "npu") and torch.npu.is_available():
        return "npu"
    return "cuda"


BACKEND = detect_backend()
"""
Accelerator family of this process: "cuda" or "npu".
"""

if BACKEND == "cuda":
    ARCH_MAJOR = torch.cuda.get_device_capability()[0]
    SM_COUNT = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    NATIVE_E8M0 = ARCH_MAJOR >= 10
else:
    ARCH_MAJOR = None
    SM_COUNT = None
    NATIVE_E8M0 = False
