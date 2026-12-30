"""AscendC fused operators used by Dory2 on NPU.

The GDP recurrence and causal depthwise convolution call the same ``fla_npu`` AscendC kernels the
FSDPTurbo Dory2 adapter uses, including the layout conversion, key/value channel padding, native
grouped value heads and compact saved value tensor. Attention uses ``npu_fusion_attention`` with
the kernel's causal mode and RMSNorm uses ``torch_npu.npu_rms_norm``. These helpers are imported
only by the Dory2 model; ``fla_npu`` itself is imported lazily so CUDA and CPU environments keep
working without the NPU package.

``DORY2_GDN_PACK_KERNEL`` (default 1) selects the fused ``bnsd_pack``/``bnsd_unpack`` layout
kernels when the loaded ``fla_npu`` provides them and the geometry is 32-byte block aligned
(key/value dims multiples of 16); otherwise the token-major to BNSD conversions fall back to the
existing transpose+copy path. ``DORY2_GDN_PACK_KERNEL=0`` forces that fallback for A/B runs.
"""

from __future__ import annotations

import functools
import os

import torch
import torch.nn.functional as F

__all__ = [
    "ascendc_available",
    "dory2_attention",
    "dory2_causal_conv",
    "dory2_gdn",
    "dory2_rms_norm",
    "gdn_pack_kernel_enabled",
]


@functools.cache
def ascendc_available() -> bool:
    """
    Whether the NPU runtime and the Dory2 AscendC kernels are importable in this process.
    """
    try:
        import torch_npu  # noqa: F401
        from fla_npu.ops.ascendc import chunk_gated_delta_rule_fwd  # noqa: F401
    except (ImportError, OSError):
        return False
    return True


_ASCENDC = None
_TORCH_NPU = None
_SCRATCH: dict = {}
_SCRATCH_ENABLED = os.environ.get("DORY2_HOST_SCRATCH", "0") == "1"


def _scratch(key, shape, dtype, device) -> torch.Tensor:
    """
    Reusable zero-initialized scratch for the GDN layout/padding buffers.

    Callers overwrite the same slice on every use and never write the zero-padding region, so a
    buffer can be reused without refilling it, saving a full zero-fill of the padded V/dO tensors
    per layer. Reuse assumes the single compute stream the model runs on (kernels are ordered).
    """
    full_key = (key, dtype, device)
    if not _SCRATCH_ENABLED:
        return torch.zeros(shape, dtype=dtype, device=device)
    buffer = _SCRATCH.get(full_key)
    if buffer is None:
        buffer = torch.zeros(shape, dtype=dtype, device=device)
        if len(_SCRATCH) >= 32:
            _SCRATCH.clear()
        _SCRATCH[full_key] = buffer
    return buffer


def _ascendc_ops():
    """
    Import the ``fla_npu`` AscendC module once and resolve its entry points lazily.

    Reading the attributes off the cached module lets ``fla_npu``'s one-time wrapper
    resolution replace each entry point with the direct binding; re-importing the names on
    every call is unnecessary, and the deprecated ``causal_conv1d`` compatibility wrapper
    would otherwise rebuild a warning and re-run its input checks on every call.
    """
    global _ASCENDC
    if _ASCENDC is None:
        from fla_npu.ops import ascendc

        _ASCENDC = ascendc
    return _ASCENDC


def _torch_npu():
    """
    Import ``torch_npu`` once on the NPU path.
    """
    global _TORCH_NPU
    if _TORCH_NPU is None:
        import torch_npu

        _TORCH_NPU = torch_npu
    return _TORCH_NPU


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _chunk_indices(cu_seqlens: list[int], chunk_size: int) -> list[int]:
    indices: list[int] = []
    for i in range(len(cu_seqlens) - 1):
        length = cu_seqlens[i + 1] - cu_seqlens[i]
        if length <= 0:
            continue
        for chunk_id in range((length + chunk_size - 1) // chunk_size):
            indices.extend((i, chunk_id))
    return indices


def _to_bnsd_padded(x: torch.Tensor, target: int, role: str) -> torch.Tensor:
    """
    Convert token-major ``[1, N, H, D]`` to head-major ``[1, H, N, target]`` with zero padding.
    """
    dim = x.shape[-1]
    shape = (x.shape[0], x.shape[2], x.shape[1], target)
    out = _scratch((role, shape, dim), shape, x.dtype, x.device)
    out[:, :, :, :dim].copy_(x.transpose(1, 2))
    return out


def _from_bnsd(x: torch.Tensor, dim: int, rows: slice) -> torch.Tensor:
    """
    Convert head-major ``[1, H, N, target]`` to token-major compact ``[1, N', H, dim]``.
    """
    out = x[:, :, rows, :dim]
    return out.transpose(1, 2).contiguous()


_GDN_PACK_OPS = None


def _gdn_pack_ops():
    """
    Lazily resolve the fused bnsd_pack / bnsd_unpack ops; None when unavailable.
    """
    global _GDN_PACK_OPS
    if _GDN_PACK_OPS is None:
        try:
            from fla_npu.ops.ascendc import _stable

            pack = getattr(_stable, "npu_bnsd_pack", None)
            unpack = getattr(_stable, "npu_bnsd_unpack", None)
        except Exception:
            pack = unpack = None
        _GDN_PACK_OPS = (pack, unpack) if pack is not None and unpack is not None else False
    return _GDN_PACK_OPS or None


def gdn_pack_kernel_enabled() -> bool:
    """
    Whether the fused bnsd_pack / bnsd_unpack layout kernels are requested.
    """
    value = os.environ.get("DORY2_GDN_PACK_KERNEL", "1").strip().lower()
    return value not in ("0", "false", "off", "no", "")


def _gdn_pack_eligible(q, k, v, target) -> bool:
    """
    The pack kernels move 32-byte blocks, so every moved dim must be a multiple of 16.
    """
    if target % 16 != 0 or q.shape[-1] > 128 or k.shape[-1] > 128 or v.shape[-1] > target:
        return False
    for tensor in (q, k, v):
        if tensor.dtype != torch.bfloat16 or tensor.device.type != "npu":
            return False
        if tensor.shape[-1] % 16 != 0:
            return False
    return True


def _pack_bnsd(x, h, n_in, d, target, n_out, row_offset, row_stride, role):
    pack, _ = _gdn_pack_ops()
    shape = (1, h, n_out, target)
    out = _scratch((role, shape, d), shape, x.dtype, x.device)
    pack(x, out, h, n_in, d, target, n_out, row_offset, row_stride)
    return out


def _unpack_bnsd(x, h, n, target, d_out, n_in, row_offset, row_stride):
    _, unpack = _gdn_pack_ops()
    out = torch.empty((1, n_in, h, d_out), dtype=x.dtype, device=x.device)
    unpack(x.contiguous(), out, h, n, target, d_out, n_in, row_offset, row_stride)
    return out


class _ChunkGatedDeltaRule(torch.autograd.Function):
    """
    AscendC GDN with token-major compact inputs and internal BNSD layout/padding conversion.

    Q and K are padded to the kernel's required 128 key channels and V to 128 (or 256 when Dv
    exceeds 128); padding is mathematically neutral. All layout copies in the forward and backward
    are done directly from the compact token-major tensors, and only one output row per token is
    materialized, so the autograd graph has no intermediate transpose/pad/slice copies.
    """

    @staticmethod
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        log_decay: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        cu_seqlens: list[int] | None,
        chunk_indices: list[int] | None,
        chunk_size: int,
        m: int,
        value_dim: int,
        value_pad: int,
    ) -> torch.Tensor:
        ops = _ascendc_ops()
        gdn_fwd = ops.npu_chunk_gated_delta_rule_fwd
        tokens = q.shape[1]
        rows = tokens * m
        use_pack = (
            gdn_pack_kernel_enabled()
            and _gdn_pack_ops() is not None
            and _gdn_pack_eligible(q, k, v, value_dim + value_pad)
        )
        if use_pack:
            key_dim_in = q.shape[-1]
            q_bnsd = _pack_bnsd(q, q.shape[2], tokens, key_dim_in, 128, rows, m - 1, m, "qpad")
            k_bnsd = _pack_bnsd(k, k.shape[2], rows, k.shape[3], 128, rows, 0, 1, "kpad")
            v_bnsd = _pack_bnsd(
                v, v.shape[2], rows, v.shape[3], value_dim + value_pad, rows, 0, 1, "vpad"
            )
            if m == 1:
                virtual_g = log_decay.contiguous()
            else:
                g_shape = (1, rows, log_decay.shape[2])
                virtual_g = _scratch(("vg", g_shape, m), g_shape, log_decay.dtype, log_decay.device)
                virtual_g[:, 0::m] = log_decay
        else:
            if m == 1:
                virtual_q = q.contiguous()
                virtual_g = log_decay.contiguous()
            else:
                q_shape = (1, rows, q.shape[2], q.shape[3])
                virtual_q = _scratch(("vq", q_shape, m), q_shape, q.dtype, q.device)
                virtual_q[:, m - 1 :: m] = q
                g_shape = (1, rows, log_decay.shape[2])
                virtual_g = _scratch(("vg", g_shape, m), g_shape, log_decay.dtype, log_decay.device)
                virtual_g[:, 0::m] = log_decay
            q_bnsd = _to_bnsd_padded(virtual_q, 128, "qpad")
            k_bnsd = _to_bnsd_padded(k, 128, "kpad")
            v_bnsd = _to_bnsd_padded(v, value_dim + value_pad, "vpad")
        beta = beta.contiguous()
        o, final_state, g_out, A, _, _, q_hat, k_hat, q_rstd, k_rstd = gdn_fwd(
            q_bnsd,
            k_bnsd,
            v_bnsd,
            virtual_g,
            beta,
            initial_state=None,
            output_final_state=False,
            chunk_size=chunk_size,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            scale=scale,
            disable_recompute=True,
            return_intermediate_states=False,
            use_qk_l2norm_in_kernel=True,
            layout="BNSD",
        )
        ctx.save_for_backward(v, g_out, beta, A)
        ctx.q_rstd = q_rstd
        ctx.k_rstd = k_rstd
        ctx.q_hat = q_hat
        ctx.k_hat = k_hat
        ctx.q_dtype = q.dtype
        ctx.k_dtype = k.dtype
        ctx.v_dtype = v.dtype
        ctx.g_dtype = log_decay.dtype
        ctx.beta_dtype = beta.dtype
        ctx.key_dim = q.shape[-1]
        ctx.value_dim = value_dim
        ctx.value_pad = value_pad
        ctx.m = m
        ctx.cu_seqlens = cu_seqlens
        ctx.chunk_indices = chunk_indices
        ctx.chunk_size = chunk_size
        ctx.scale = scale
        return o[:, m - 1 :: m, :, :value_dim].contiguous()

    @staticmethod
    def backward(ctx, do: torch.Tensor, _dht=None):
        ops = _ascendc_ops()
        gdn_bwd = ops.npu_chunk_gated_delta_rule_bwd
        v, g_out, beta, A = ctx.saved_tensors
        m = ctx.m
        target = ctx.value_dim + ctx.value_pad
        rows = v.shape[1]
        do_shape = (1, rows, do.shape[2], target)
        do_full = _scratch(
            ("do", do_shape, m, ctx.value_dim), do_shape, do.dtype, do.device
        )
        do_full[:, m - 1 :: m, :, :ctx.value_dim].copy_(do)
        use_pack = (
            gdn_pack_kernel_enabled()
            and _gdn_pack_ops() is not None
            and _gdn_pack_eligible(ctx.q_hat, ctx.k_hat, v, target)
        )
        if use_pack:
            v_bnsd = _pack_bnsd(v, v.shape[2], rows, v.shape[3], target, rows, 0, 1, "vpad")
        else:
            v_bnsd = _to_bnsd_padded(v, target, "vpad")
        dq, dk, dv, db, dg, dh0, _, _ = gdn_bwd(
            ctx.q_hat,
            ctx.k_hat,
            v_bnsd,
            g_out,
            beta,
            A,
            do_full,
            ctx.scale,
            chunk_size=ctx.chunk_size,
            cu_seqlens=ctx.cu_seqlens,
            chunk_indices=ctx.chunk_indices,
            initial_state=None,
            dht=None,
            q_rstd=ctx.q_rstd,
            k_rstd=ctx.k_rstd,
            use_qk_l2norm_in_kernel=True,
            layout="BNSD",
        )
        if use_pack:
            tokens_bwd = rows // m
            dq = _unpack_bnsd(dq, dq.shape[1], dq.shape[2], dq.shape[3], ctx.key_dim, tokens_bwd, m - 1, m).to(ctx.q_dtype)
            dk = _unpack_bnsd(dk, dk.shape[1], dk.shape[2], dk.shape[3], ctx.key_dim, rows, 0, 1).to(ctx.k_dtype)
            dv = _unpack_bnsd(dv, dv.shape[1], dv.shape[2], dv.shape[3], ctx.value_dim, rows, 0, 1).to(ctx.v_dtype)
        else:
            dq = _from_bnsd(dq, ctx.key_dim, slice(m - 1, None, m)).to(ctx.q_dtype)
            dk = _from_bnsd(dk, ctx.key_dim, slice(None)).to(ctx.k_dtype)
            dv = _from_bnsd(dv, ctx.value_dim, slice(None)).to(ctx.v_dtype)
        dg = dg[:, 0::m, :].contiguous().to(ctx.g_dtype)
        db = db.contiguous().to(ctx.beta_dtype)
        return (
            dq,
            dk,
            dv,
            dg,
            db,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def dory2_gdn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    *,
    chunk_size: int = 64,
) -> torch.Tensor:
    """
    Dory2 gated delta product through the AscendC chunked GDN kernel.

    query [T, Hk, Dk], key [T*m, Hk, Dk], value [T*m, Hv, Dv], log_decay [T, Hv],
    beta [T*m, Hv], cu_seqlens [B+1] over the token axis. The m Householder steps of each token
    become m virtual steps: log_decay is placed on the first virtual step and query on the last;
    cu_seqlens is scaled by m. Returns [T, Hv, Dv] in the dtype of value.
    """
    tokens = query.shape[0]
    m = key.shape[0] // max(tokens, 1)
    if key.shape[0] != tokens * m or value.shape[0] != tokens * m:
        raise ValueError("key and value must have T*m rows")
    if m < 1:
        raise ValueError("m must be positive")
    if query.dtype != key.dtype or key.dtype != value.dtype:
        raise ValueError(f"q={query.dtype}, k={key.dtype}, v={value.dtype}; they must match")
    if query.dtype == torch.float32:
        raise ValueError("AscendC GDN does not support float32; use bfloat16 or float16")
    if not _is_power_of_two(chunk_size):
        raise ValueError(f"chunk_size must be a power of two, got {chunk_size}")
    key_dim, value_dim = query.shape[-1], value.shape[-1]
    if key_dim > 128 or value_dim > 256:
        raise ValueError(f"AscendC GDN supports key_dim <= 128, value_dim <= 256, got {key_dim}/{value_dim}")
    cu_list = cu_seqlens.tolist() if isinstance(cu_seqlens, torch.Tensor) else [int(v) for v in cu_seqlens]
    # A single contiguous sequence uses the dense kernel path, matching the FSDPTurbo adapter.
    if len(cu_list) == 2 and cu_list[0] == 0 and cu_list[1] == tokens:
        virtual_cu = None
    else:
        virtual_cu = [x * m for x in cu_list]
    chunk_indices = _chunk_indices(virtual_cu, chunk_size) if virtual_cu is not None else None
    value_target = 128 if value_dim <= 128 else 256
    out = _ChunkGatedDeltaRule.apply(
        query.unsqueeze(0),
        key.unsqueeze(0),
        value.unsqueeze(0),
        log_decay.unsqueeze(0).contiguous(),
        beta.unsqueeze(0).contiguous(),
        query.shape[-1] ** -0.5,
        virtual_cu,
        chunk_indices,
        chunk_size,
        m,
        value_dim,
        value_target - value_dim,
    )
    return out.squeeze(0).to(value.dtype)


class _CausalConv1d(torch.autograd.Function):
    """
    Single-sequence causal depthwise convolution with SiLU on AscendC.
    """

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, recompute_pre: bool) -> torch.Tensor:
        ops = _ascendc_ops()
        x = x.contiguous()
        weight = weight.contiguous()
        pre = _causal_conv1d_preactivation(ops, x, weight)
        if recompute_pre:
            # Keep only the conv input and weight alive between forward and backward; the
            # pre-SiLU activation is regenerated in backward by the same forward kernel.
            ctx.save_for_backward(x, weight)
        else:
            ctx.save_for_backward(x, pre, weight)
        ctx.recompute_pre = recompute_pre
        # The AscendC op returns [B, head_num=1, T, C]; keep that layout inside the custom
        # function and flatten it in the wrapper, matching the kernel's backward convention.
        return F.silu(pre)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        ops = _ascendc_ops()
        causal_conv1d_bwd = ops.npu_causal_conv1d_bwd
        if ctx.recompute_pre:
            x, weight = ctx.saved_tensors
            pre = _causal_conv1d_preactivation(ops, x, weight)
        else:
            x, pre, weight = ctx.saved_tensors
        dx, dw, _, _ = causal_conv1d_bwd(
            x=x,
            y=pre,
            weight=weight,
            dy=dy.contiguous(),
            initial_state=None,
            dht=None,
            query_start_loc=None,
            activation=1,
            input_layout="BNSD",
        )
        return dx, dw, None


def _causal_conv1d_preactivation(
    ops, x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """
    Compute the causal-conv pre-SiLU activation.

    Shared by the forward and the backward recomputation so both issue the exact same
    ``npu_causal_conv1d_fn(activation=None)`` call on zero initial states (the kernel does not
    carry state across the segments of a packed batch).
    """
    batch, _, channels = x.shape
    width = weight.shape[0]
    states = torch.zeros(batch, width - 1, channels, dtype=x.dtype, device=x.device)
    # The prefilling entry point is the non-deprecated wrapper around the same AscendC kernel;
    # ``activation=None`` keeps the preactivation, which the backward kernel applies SiLU to.
    pre = ops.npu_causal_conv1d_fn(
        x,
        weight,
        None,
        states,
        query_start_loc=None,
        cache_indices=None,
        has_initial_state=None,
        activation=None,
        pad_slot_id=-1,
        head_num=1,
    )
    return pre.contiguous()


def conv_pre_recompute_enabled() -> bool:
    """
    Whether the causal-conv pre-SiLU activation is recomputed in backward.

    ``DORY2_OPMEM_CONV_PRE=1`` (or true/on/yes) enables the recomputation; the default ``0``
    keeps the saved-preactivation path. Read on every call so a run can compare both paths.
    """
    value = os.environ.get("DORY2_OPMEM_CONV_PRE", "0")
    return value.strip().lower() in ("1", "true", "on", "yes")


def dory2_causal_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_seqlens: torch.Tensor,
) -> torch.Tensor:
    """
    Causal depthwise conv + SiLU over packed token rows.

    x is [T, channels] (BF16), weight is [kernel, channels] in the same layout as the ``fla_npu``
    AscendC kernel (channels-first storage transposed to ``[K, C]``). Each sequence segment is run
    separately so a packed batch never leaks conv taps across document boundaries.
    """
    bounds = cu_seqlens.tolist() if isinstance(cu_seqlens, torch.Tensor) else [int(v) for v in cu_seqlens]
    segments = [(start, end) for start, end in zip(bounds[:-1], bounds[1:]) if end > start]
    if not segments:
        return x.new_zeros(0, x.shape[-1])
    recompute_pre = conv_pre_recompute_enabled()
    if len(segments) == 1:
        start, end = segments[0]
        segment = x if (start == 0 and end == x.shape[0]) else x[start:end]
        out = _CausalConv1d.apply(segment.unsqueeze(0), weight, recompute_pre)
        return out.squeeze(1).squeeze(0)
    parts: list[torch.Tensor] = []
    for start, end in segments:
        segment = x[start:end].unsqueeze(0)
        out = _CausalConv1d.apply(segment, weight, recompute_pre)
        parts.append(out.squeeze(1).squeeze(0))
    if len(parts) == 1:
        # The single-document case is the training fast path; torch.cat would copy the whole
        # [tokens, channels] result (tens of MiB per call) for no benefit.
        return parts[0]
    return torch.cat(parts)


_ATTN_MASK_CACHE: dict[torch.device, torch.Tensor] = {}


def _causal_mask(device: torch.device) -> torch.Tensor:
    mask = _ATTN_MASK_CACHE.get(device)
    if mask is None:
        mask = torch.triu(torch.ones((2048, 2048), dtype=torch.bool, device=device), diagonal=1)
        _ATTN_MASK_CACHE[device] = mask
    return mask


def dory2_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """
    Causal fused attention for BSND tensors through ``torch_npu.npu_fusion_attention``.

    The query and KV head counts may differ (Dory2 uses 24 query and 8 KV heads); the fused
    kernel's BSND path accepts the native GQA head counts, so KV is not repeated. ``sparse_mode=3``
    is causal; the cached 2048x2048 bool mask is required (passing None gives wrong results on
    this stack). Returns BSND output.
    """
    npu = _torch_npu()
    return npu.npu_fusion_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        query.shape[2],
        "BSND",
        pse=None,
        padding_mask=None,
        atten_mask=_causal_mask(query.device),
        actual_seq_qlen=None,
        actual_seq_kvlen=None,
        scale=scaling,
        keep_prob=1.0,
        inner_precise=0,
        sparse_mode=3,
    )[0]


def dory2_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """
    RMSNorm through ``torch_npu.npu_rms_norm``, with the scale in the activation dtype.
    """
    return _torch_npu().npu_rms_norm(x, weight, epsilon=eps)[0]
