"""Operator-level activation-memory savings for Dory2 on NPU.

The Dory2 gated-group RMSNorm is cheap to recompute.  Its forward builds six FP32 tensors that
the stock autograd graph keeps alive for backward (``x.float()``, ``gate.float()``,
``silu(gate)``, ``gated``, the grouped tensor and the normalised tensor): 288 MiB per call at
T=4096, D=3072, measured with ``saved_tensors_hooks`` on NPU.  This module replaces that graph
with one custom ``torch.autograd.Function`` that saves only the low-precision inputs it was
given (``x``, ``gate`` and ``weight``, 48 MiB at the same shape) and recomputes the FP32
intermediates during backward, saving 240 MiB per call.

Environment switches (read when the operator is called, so a run can compare both paths):

* ``DORY2_OPMEM_RMSNORM=0`` disables the custom function and uses the original expression.
* ``DORY2_OPMEM_RMSNORM=1`` or unset enables it for low-precision inputs (BF16 / FP16).
* ``DORY2_OPMEM_RMSNORM_FUSED=0`` keeps the manual FP32 RMSNorm arithmetic inside the custom
  function; unset/1 uses the NPU fused ``npu_rms_norm`` forward and ``npu_rms_norm_backward``
  when available (saves ~7 ms/step on two cards, peak unchanged, BF16-rounding-level parity).
* ``DORY2_OPMEM_RMSNORM_KERNEL=0`` disables the fused AscendC gated-group RMSNorm kernel
  (``fused_gated_group_rmsnorm_fwd`` / ``_bwd`` from a ``fla_npu`` build that provides them);
  unset/1 uses it when available on BF16 NPU inputs whose group geometry fits, saving about
  0.42 ms per call (~24 ms/step on two cards) with the same peak memory and BF16-rounding-level
  parity.  When the loaded ``fla_npu`` does not expose the two ops, the existing fused/manual
  path is used unchanged, so enabling the default is a no-op for older packages.
* ``DORY2_OPMEM_RELU2_KERNEL=0`` disables the fused AscendC relu-square ops
  (``relu_square_fwd`` / ``_bwd``: ``y = relu(x)^2`` and ``dx = 2*relu(x)*dy``); unset/1 uses
  them for BF16 NPU 2D inputs when the loaded ``fla_npu`` provides them, replacing the
  ``relu``+``square`` forward and ``relu``+``2*r``+``mul`` backward with one kernel each
  (bitwise identical, about 5 ms/step saved on two cards, peak unchanged).  Older packages
  fall back to the existing eager/custom path unchanged.
* ``DORY2_FUSED_LINEAR_GRAD=0`` disables ``FusedGradLinear``, whose backward accumulates the
  weight gradient directly into ``weight.grad`` with an in-place ``addmm_`` (beta=1) instead of
  letting autograd add a fresh weight gradient.  Unset/1 saves about 44 ms/step on two cards
  (3.1%) for the recurrent-loop weights, which are reused several times per step, with the
  same peak memory and BF16-rounding-level parity.  The module input gradient still flows
  through the custom Function, so FSDP2's post-backward hook fires and reduces
  ``unsharded_param.grad`` as usual.
* FP32 inputs and any shape that does not fit the grouped layout always use the original
  expression, so FP32 runs keep the exact reference behaviour.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

__all__ = [
    "MultiProjFunction",
    "multi_linear",
    "ModulatedRMSNormFunction",
    "modulated_rms_norm",
    "modulated_rms_norm_eligible",
    "modulated_rmsnorm_enabled",
    "FusedGradLinear",
    "FusedGradLinearFunction",
    "fused_linear_grad_enabled",
    "GatedGroupRMSNorm",
    "ReluSquare",
    "gated_group_rms_norm",
    "gated_group_rms_norm_reference",
    "opmem_rmsnorm_enabled",
    "relu_square",
    "relu_square_enabled",
    "relu2_kernel_enabled",
    "rmsnorm_kernel_enabled",
]

_TORCH_NPU = None
_ONES_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _npu_rmsnorm_ops():
    """
    Lazily resolve the NPU fused RMSNorm ops; returns ``None`` off NPU or when unavailable.
    """
    global _TORCH_NPU
    if _TORCH_NPU is None:
        try:
            import torch_npu

            _TORCH_NPU = torch_npu
        except Exception:
            _TORCH_NPU = False
    if not _TORCH_NPU or not hasattr(_TORCH_NPU, "npu_rms_norm"):
        return None
    backward = getattr(torch.ops.npu, "npu_rms_norm_backward", None)
    if backward is None:
        return None
    return _TORCH_NPU.npu_rms_norm, backward


_FUSED_RMSNORM_KERNEL = None


def _fused_rmsnorm_kernel_ops():
    """
    Lazily resolve the private fla_npu fused gated-group RMSNorm fwd/bwd ops.

    Returns ``None`` when the private wheel is not importable or lacks either op, so the
    caller falls back to the existing fused/manual path.
    """
    global _FUSED_RMSNORM_KERNEL
    if _FUSED_RMSNORM_KERNEL is None:
        try:
            from fla_npu.ops.ascendc import _stable

            fwd = getattr(_stable, "npu_fused_gated_group_rmsnorm_fwd", None)
            bwd = getattr(_stable, "npu_fused_gated_group_rmsnorm_bwd", None)
        except Exception:
            fwd = bwd = None
        _FUSED_RMSNORM_KERNEL = (fwd, bwd) if fwd is not None and bwd is not None else False
    return _FUSED_RMSNORM_KERNEL or None


def rmsnorm_kernel_enabled() -> bool:
    """
    Whether the fused AscendC gated-group RMSNorm kernel path is requested.
    """
    return _env_flag("DORY2_OPMEM_RMSNORM_KERNEL", "1")


def _kernel_eligible(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group: int) -> bool:
    if not rmsnorm_kernel_enabled() or not opmem_rmsnorm_enabled():
        return False
    if x.device.type != "npu":
        return False
    if x.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    if x.shape != gate.shape or x.ndim < 2 or weight.ndim != 1:
        return False
    if group < 64 or group > 1024 or weight.numel() != x.shape[-1] or x.shape[-1] % group:
        return False
    return _fused_rmsnorm_kernel_ops() is not None


def _ones(group: int, device: torch.device) -> torch.Tensor:
    key = (group, str(device))
    ones = _ONES_CACHE.get(key)
    if ones is None:
        ones = torch.ones(group, dtype=torch.float32, device=device)
        _ONES_CACHE[key] = ones
    return ones


def _env_flag(name: str, default: str = "1") -> bool:
    value = os.environ.get(name, default)
    return value.strip().lower() not in ("0", "false", "off", "no", "")


def opmem_rmsnorm_enabled() -> bool:
    """
    Whether the custom gated-group RMSNorm autograd path is enabled for this call.
    """
    return _env_flag("DORY2_OPMEM_RMSNORM", "1")


def relu_square_enabled() -> bool:
    """
    Whether the ``relu(x).square()`` custom autograd path is enabled.

    The custom path saves only ``x`` and recomputes ``relu(x)`` in backward, removing the
    saved ``relu(x)`` tensor (one [T, intermediate] activation per MLP visit).
    """
    return _env_flag("DORY2_OPMEM_RELU2", "1")


_RELU2_KERNEL = None


def _relu2_kernel_ops():
    """
    Lazily resolve the private fla_npu fused relu_square fwd/bwd ops; None when unavailable.
    """
    global _RELU2_KERNEL
    if _RELU2_KERNEL is None:
        try:
            from fla_npu.ops.ascendc import _stable

            fwd = getattr(_stable, "npu_relu_square_fwd", None)
            bwd = getattr(_stable, "npu_relu_square_bwd", None)
        except Exception:
            fwd = bwd = None
        _RELU2_KERNEL = (fwd, bwd) if fwd is not None and bwd is not None else False
    return _RELU2_KERNEL or None


def relu2_kernel_enabled() -> bool:
    """
    Whether the fused AscendC relu_square fwd/bwd kernel path is requested.
    """
    return _env_flag("DORY2_OPMEM_RELU2_KERNEL", "1")


def _relu2_kernel_eligible(x: torch.Tensor) -> bool:
    if not relu2_kernel_enabled() or not relu_square_enabled():
        return False
    if x.device.type != "npu" or x.dtype != torch.bfloat16 or x.ndim != 2:
        return False
    if (x.shape[0] * x.shape[1]) % 16 != 0:
        return False
    return _relu2_kernel_ops() is not None


class ReluSquare(torch.autograd.Function):
    """
    ``y = relu(x).square()`` saving only ``x`` (not ``relu(x)``); backward recomputes ``relu``.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        if _relu2_kernel_eligible(x):
            fwd_op, _ = _relu2_kernel_ops()
            out = fwd_op(x.contiguous())
            ctx.save_for_backward(x)
            ctx.kernel = True
            return out
        ctx.save_for_backward(x)
        ctx.kernel = False
        return F.relu(x).square()

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        if grad_out is None:
            return None
        if getattr(ctx, "kernel", False):
            _, bwd_op = _relu2_kernel_ops()
            return bwd_op(x.contiguous(), grad_out.contiguous())
        r = F.relu(x)
        return (2.0 * r) * grad_out


def relu_square(x: torch.Tensor) -> torch.Tensor:
    """
    Squared-ReLU with a memory-saving custom autograd when enabled, eager otherwise.
    """
    if relu_square_enabled() and x.is_floating_point():
        return ReluSquare.apply(x)
    return F.relu(x).square()


def _eligible(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group: int) -> bool:
    if not opmem_rmsnorm_enabled():
        return False
    if x.dtype not in (torch.bfloat16, torch.float16):
        return False
    if not x.is_floating_point() or not gate.is_floating_point() or not weight.is_floating_point():
        return False
    if x.shape != gate.shape:
        return False
    if group <= 0 or x.ndim < 1 or x.shape[-1] % group:
        return False
    if weight.numel() != x.shape[-1] or weight.ndim != 1:
        return False
    return True


def gated_group_rms_norm_reference(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group: int, eps: float
) -> torch.Tensor:
    """
    Original eager expression, kept as the fallback and the parity reference.
    """
    gated = x.float() * F.silu(gate.float())
    grouped = gated.view(*gated.shape[:-1], -1, group)
    grouped = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + eps)
    return (grouped.view_as(gated) * weight.float()).to(x.dtype)


class GatedGroupRMSNorm(torch.autograd.Function):
    """
    ``out = (h * rsqrt(mean_group(h^2) + eps)) * weight`` with ``h = x * silu(gate)``.

    Forward is the same FP32 arithmetic as the reference expression.  Only the original ``x``,
    ``gate`` and ``weight`` tensors are saved; backward recomputes ``silu(gate)``, ``h``, the
    per-group RMS, ``y = h * rms`` and the gradient in FP32.
    """

    @staticmethod
    def forward(
        ctx, x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group: int, eps: float
    ) -> torch.Tensor:
        if _kernel_eligible(x, gate, weight, group):
            fwd_op, _ = _fused_rmsnorm_kernel_ops()
            shape = x.shape
            d = shape[-1]
            out_flat, rstd = fwd_op(
                x.reshape(-1, d).contiguous(),
                gate.reshape(-1, d).contiguous(),
                weight.contiguous(),
                group,
                eps,
            )
            ctx.save_for_backward(x, gate, weight, rstd)
            ctx.kernel = True
            ctx.shape = shape
            ctx.fused_npu = False
            ctx.group = group
            ctx.eps = eps
            ctx.x_dtype = x.dtype
            ctx.gate_dtype = gate.dtype
            return out_flat.reshape(shape)
        gated = x.float() * F.silu(gate.float())
        grouped = gated.reshape(*gated.shape[:-1], -1, group)
        ops = (
            _npu_rmsnorm_ops()
            if (x.device.type == "npu" and _env_flag("DORY2_OPMEM_RMSNORM_FUSED", "1"))
            else None
        )
        if ops is not None:
            fwd_op, _ = ops
            normed_flat, rstd = fwd_op(grouped.reshape(-1, group), _ones(group, x.device), epsilon=eps)
            normed = normed_flat.reshape(grouped.shape)
            out = (normed.reshape(gated.shape) * weight.float()).to(x.dtype)
            ctx.save_for_backward(x, gate, weight, rstd)
            ctx.fused_npu = True
            ctx.group = group
            ctx.eps = eps
            ctx.x_dtype = x.dtype
            ctx.gate_dtype = gate.dtype
            return out
        rms = torch.rsqrt(grouped.square().mean(-1, keepdim=True) + eps)
        normed = grouped * rms
        out = (normed.reshape(gated.shape) * weight.float()).to(x.dtype)
        ctx.save_for_backward(x, gate, weight)
        ctx.fused_npu = False
        ctx.group = group
        ctx.eps = eps
        ctx.x_dtype = x.dtype
        ctx.gate_dtype = gate.dtype
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        group = ctx.group
        eps = ctx.eps
        if grad_out is None:
            return None, None, None, None, None
        if getattr(ctx, "kernel", False):
            x, gate, weight, rstd = ctx.saved_tensors
            _, bwd_op = _fused_rmsnorm_kernel_ops()
            shape = ctx.shape
            d = shape[-1]
            dx_flat, dgate_flat, dw = bwd_op(
                x.reshape(-1, d).contiguous(),
                gate.reshape(-1, d).contiguous(),
                weight.contiguous(),
                grad_out.reshape(-1, d).contiguous(),
                rstd,
                group,
            )
            return (
                dx_flat.reshape(shape),
                dgate_flat.reshape(shape),
                dw.to(weight.dtype),
                None,
                None,
            )
        if ctx.fused_npu:
            x, gate, weight, rstd = ctx.saved_tensors
            ops = _npu_rmsnorm_ops()
            _, bwd_op = ops
            xf = x.float()
            gf = gate.float()
            sig = torch.sigmoid(gf)
            silu = F.silu(gf)
            gated = xf * silu
            grouped = gated.reshape(-1, group)
            do = grad_out.float()
            dyg = (do * weight.float()).reshape(-1, group)
            dhg, _ = bwd_op(dyg, grouped, _ones(group, x.device), rstd)
            dh = dhg.reshape(gated.shape)
            normed = (grouped * rstd).reshape(gated.shape)
            dx = (dh * silu).to(ctx.x_dtype)
            dsilu = sig + silu * (1.0 - sig)
            dgate = (dh * xf * dsilu).to(ctx.gate_dtype)
            dw = (do * normed).sum(dim=tuple(range(do.ndim - 1))).to(weight.dtype)
            return dx, dgate, dw, None, None
        x, gate, weight = ctx.saved_tensors
        xf = x.float()
        gf = gate.float()
        sig = torch.sigmoid(gf)
        silu = F.silu(gf)
        h = xf * silu
        hg = h.reshape(*h.shape[:-1], -1, group)
        rms = torch.rsqrt(hg.square().mean(-1, keepdim=True) + eps)
        y = hg * rms
        do = grad_out.float()
        wf = weight.float()
        dy = do * wf
        dyg = dy.reshape(*dy.shape[:-1], -1, group)
        # d/dh of (h * rms), with rms = rsqrt(mean_group(h^2) + eps):
        #   d_h = rms * (dy - y * mean_group(dy * y))
        mean = (dyg * y).mean(-1, keepdim=True)
        dh = (rms * (dyg - y * mean)).reshape(h.shape)
        dx = (dh * silu).to(ctx.x_dtype)
        # silu'(g) = sigmoid(g) + silu(g) * (1 - sigmoid(g))
        dsilu = sig + silu * (1.0 - sig)
        dgate = (dh * xf * dsilu).to(ctx.gate_dtype)
        dw = (do * y.reshape(dy.shape)).sum(dim=tuple(range(do.ndim - 1))).to(weight.dtype)
        return dx, dgate, dw, None, None


def gated_group_rms_norm(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group: int, eps: float
) -> torch.Tensor:
    """
    Gated-group RMSNorm: custom low-precision autograd when eligible, reference otherwise.

    ``x`` and ``gate`` have the same shape ``[..., value_dim]``; the last dimension is grouped
    into ``group``-sized groups and the output has the input shape and dtype.
    """
    if _eligible(x, gate, weight, group):
        return GatedGroupRMSNorm.apply(x, gate, weight, group, eps)
    return gated_group_rms_norm_reference(x, gate, weight, group, eps)


def fused_linear_grad_enabled() -> bool:
    """
    Whether Linear weight gradients are accumulated directly into ``weight.grad`` with ``addmm_``.
    """
    return _env_flag("DORY2_FUSED_LINEAR_GRAD", "1")


class FusedGradLinearFunction(torch.autograd.Function):
    """
    ``y = x @ weight.T + bias`` whose backward accumulates the weight gradient into
    ``weight.grad`` with an in-place ``addmm_`` (beta=1).

    A weight used several times per step (the recurrent loop) then needs no separate
    ``grad = grad + wgrad`` kernel: the GEMM epilogue adds the new gradient into the existing
    ``weight.grad`` buffer.  The module input gradient still flows through this Function, so
    FSDP2's post-backward hook (registered on the module's input tensors) fires as usual and
    reduces ``unsharded_param.grad``, which is the buffer accumulated here.
    """

    @staticmethod
    def forward(ctx, x, weight, bias):
        ctx.save_for_backward(x)
        ctx.weight = weight
        return F.linear(x, weight, bias)

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        weight = ctx.weight
        g = grad_out.contiguous()
        x2 = x.reshape(-1, x.shape[-1])
        g2 = g.reshape(-1, g.shape[-1])
        if ctx.needs_input_grad[1]:
            acc = weight.grad
            if acc is None:
                weight.grad = torch.matmul(g2.t(), x2)
            else:
                acc.addmm_(g2.t(), x2)
        dx = g @ weight if ctx.needs_input_grad[0] else None
        db = g2.sum(dim=0) if ctx.needs_input_grad[2] else None
        return dx, None, db


class FusedGradLinear(torch.nn.Linear):
    """
    ``nn.Linear`` whose weight-gradient accumulation can use the ``addmm_`` epilogue.
    """

    def forward(self, input):
        if (
            fused_linear_grad_enabled()
            and torch.is_grad_enabled()
            and (self.weight.requires_grad or input.requires_grad)
        ):
            return FusedGradLinearFunction.apply(input, self.weight, self.bias)
        return F.linear(input, self.weight, self.bias)


class MultiProjFunction(torch.autograd.Function):
    """
    Several bias-free projections of the same input: ``y_i = x @ W_i.T``.

    Forward runs one ``F.linear`` per weight (identical to separate FusedGradLinear calls).
    Backward accumulates the input gradient with ``addmm_`` (beta=1) into the first GEMM's
    output instead of letting autograd sum the per-projection gradients with separate Add
    kernels, and accumulates each weight gradient into ``weight.grad`` the same way
    FusedGradLinearFunction does.
    """

    @staticmethod
    def forward(ctx, x, *weights):
        ctx.save_for_backward(x)
        ctx.weights = weights
        return tuple(F.linear(x, w) for w in weights)

    @staticmethod
    def backward(ctx, *grads):
        (x,) = ctx.saved_tensors
        weights = ctx.weights
        x2 = x.reshape(-1, x.shape[-1])
        dx = None
        for index, (g, w) in enumerate(zip(grads, weights)):
            if g is None:
                continue
            g2 = g.contiguous().reshape(-1, g.shape[-1])
            if ctx.needs_input_grad[index + 1]:
                acc = w.grad
                if acc is None:
                    w.grad = torch.matmul(g2.t(), x2)
                else:
                    acc.addmm_(g2.t(), x2)
            if ctx.needs_input_grad[0]:
                if dx is None:
                    dx = g2 @ w
                else:
                    dx.addmm_(g2, w)
        return (dx,) + (None,) * len(weights)


def multi_linear(x, modules):
    """
    Apply several bias-free Linear layers to the same input with fused dx accumulation.
    """
    if (
        fused_linear_grad_enabled()
        and torch.is_grad_enabled()
        and any(m.weight.requires_grad for m in modules)
        and all(m.bias is None for m in modules)
    ):
        return MultiProjFunction.apply(x, *[m.weight for m in modules])
    return tuple(m(x) for m in modules)


_MODRMS_OPS = None


def _modrms_ops():
    """
    Lazily resolve the private fla_npu modulated-RMSNorm fwd/bwd ops; None when unavailable.
    """
    global _MODRMS_OPS
    if _MODRMS_OPS is None:
        try:
            from fla_npu.ops.ascendc import _stable

            fwd = getattr(_stable, "npu_modulated_rmsnorm_fwd", None)
            bwd = getattr(_stable, "npu_modulated_rmsnorm_bwd", None)
        except Exception:
            fwd = bwd = None
        _MODRMS_OPS = (fwd, bwd) if fwd is not None and bwd is not None else False
    return _MODRMS_OPS or None


def modulated_rmsnorm_enabled() -> bool:
    """
    Whether the fused AscendC modulated-RMSNorm kernel path is requested.
    """
    return _env_flag("DORY2_MODULATED_RMSNORM_KERNEL", "1")


def modulated_rms_norm_eligible(x, weight, gamma, beta) -> bool:
    if not modulated_rmsnorm_enabled() or _modrms_ops() is None:
        return False
    if x.device.type != "npu" or x.dtype != torch.bfloat16 or x.ndim != 2:
        return False
    d = x.shape[-1]
    if d < 64 or d > 4096 or d % 64 != 0:
        return False
    for t in (weight, gamma, beta):
        if t.dtype != torch.bfloat16 or t.ndim != 1 or t.shape[0] != d:
            return False
    return True


class ModulatedRMSNormFunction(torch.autograd.Function):
    """
    ``out = (1 + gamma) * rmsnorm(x, weight) + beta`` computed in FP32 by the fused AscendC ops.
    """

    @staticmethod
    def forward(ctx, x, weight, gamma, beta, eps):
        fwd, _ = _modrms_ops()
        out = fwd(x.contiguous(), weight.contiguous(), gamma.contiguous(), beta.contiguous(), eps)
        ctx.save_for_backward(x, weight, gamma)
        ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, gamma = ctx.saved_tensors
        _, bwd = _modrms_ops()
        dx, dw, dgamma, dbeta = bwd(
            x.contiguous(), weight.contiguous(), gamma.contiguous(), grad_out.contiguous(), ctx.eps
        )
        return dx, dw, dgamma, dbeta, None


def modulated_rms_norm(x, weight, gamma, beta, eps):
    return ModulatedRMSNormFunction.apply(x, weight, gamma, beta, eps)
