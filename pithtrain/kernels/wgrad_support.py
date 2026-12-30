"""
Capability query for CUDA's fp32 main_grad weight-gradient path.
"""

from pithtrain.kernels.arch import BACKEND

__all__ = ["main_grad_supported"]


def main_grad_supported() -> bool:
    """
    Whether the layer-owned fp32 main_grad path is available. CUDA runs it through the registered
    CUDA custom op and DeepGEMM; NPU currently uses ordinary autograd and FSDP2 gradient reduction.
    """
    return BACKEND == "cuda"
