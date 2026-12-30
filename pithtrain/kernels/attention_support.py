"""
Capability query for the FlashAttention-4 attention backend.
"""

import importlib.util

from pithtrain.kernels.arch import BACKEND

__all__ = ["flash_attn4_supported"]


def flash_attn4_supported() -> bool:
    """
    Whether this process can run the FA4 attention operators: CUDA with the flash_attn package
    importable. NPU and other backends use the operator's portable attention fallback instead.
    """
    return BACKEND == "cuda" and importlib.util.find_spec("flash_attn") is not None
