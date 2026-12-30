"""
Inductor options and the small stage-compile wrapper, chosen per architecture by the kernel
library like its capability queries.
"""

import torch

from pithtrain.kernels.arch import ARCH_MAJOR, BACKEND

__all__ = ["stage_compile", "stage_compile_options", "stage_compile_supported"]


def stage_compile_supported() -> bool:
    """
    Whether transformer stages are compiled in this process. CUDA keeps its fullgraph Inductor
    path; NPU starts eager until its Inductor backend is validated.
    """
    return BACKEND == "cuda"


def stage_compile_options() -> dict:
    """
    A fresh dict of Inductor options for the models' compiled stages. SM90: Inductor's pointwise
    autotuning off (triton.autotune_pointwise), so each 1-D pointwise kernel gets the one heuristic
    launch config instead of a pick that can change from run to run. SM100: empty.
    """
    if BACKEND != "cuda":
        return {}
    match ARCH_MAJOR:
        case 9:
            return {"triton.autotune_pointwise": False}
        case 10:
            return {}
        case _:
            raise NotImplementedError(f"pithtrain.kernels supports SM90 and SM100, not compute capability {ARCH_MAJOR}.x")


def stage_compile(fn=None, *, cpp_wrapper: bool = True):
    """
    Decorate a model stage with torch.compile(fullgraph=True) on a supported backend. On NPU the
    function is returned unchanged, so eager execution keeps the same source path.
    """

    def decorate(function):
        if not stage_compile_supported():
            return function
        options = stage_compile_options()
        if cpp_wrapper:
            options = {"cpp_wrapper": True, **options}
        if options:
            return torch.compile(function, fullgraph=True, options=options)
        return torch.compile(function, fullgraph=True)

    return decorate(fn) if fn is not None else decorate
