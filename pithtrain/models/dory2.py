"""
Dory2.0 looped hybrid model (GDP / attention / relu2 MLP) for dense pretraining.

The forward follows NVIDIA NeMo Automodel's Dory2 reference (Apache-2.0) and the released
Dory2.0-4B config. On NPU with BF16 activations, the GDP recurrence, causal convolution, causal
GQA and RMSNorm dispatch to the same AscendC / ``npu_fusion_attention`` operators used by the
FSDPTurbo Dory2 adapter; all other devices and FP32 keep the exact pure-PyTorch reference. No
generation cache or context parallelism is implemented here.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from pithtrain.contexts import distributed
from pithtrain.operators.dory2_fused import (
    ascendc_available,
    dory2_attention,
    dory2_causal_conv,
    dory2_gdn,
    dory2_rms_norm,
)
from pithtrain.operators.dory2_opmem import (
    FusedGradLinear,
    gated_group_rms_norm,
    modulated_rms_norm,
    modulated_rms_norm_eligible,
    modulated_rmsnorm_enabled,
    multi_linear,
    relu_square,
)

__all__ = ["Dory2Config", "Dory2ForCausalLM", "load_dory2_config"]


def _fused_ok(x: torch.Tensor) -> bool:
    """
    Whether the AscendC Dory2 operators can run on this activation.

    The fused GDP kernel supports BF16/FP16 only; FP32 on NPU keeps the pure-PyTorch path so
    the existing CPU/NPU smoke test can compare directly.
    """
    return (
        x.device.type == "npu"
        and x.dtype in (torch.bfloat16, torch.float16)
        and ascendc_available()
    )


@dataclass
class Dory2Config:
    """Fields of the released Dory2.0-4B config.json that affect the model."""

    vocab_size: int = 131072
    hidden_size: int = 3072
    num_hidden_layers: int = 52
    layer_types: list[str] = field(default_factory=list)
    n_input_layers: int = 14
    n_recurrent_layers: int = 24
    n_output_layers: int = 14
    n_recurrent_loops: int = 4
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 12288
    hidden_act: str = "relu2"
    linear_num_value_heads: int = 96
    linear_value_head_dim: int = 32
    linear_num_key_heads: int = 8
    linear_key_head_dim: int = 64
    linear_conv_kernel_dim: int = 4
    linear_num_householder: int = 3
    loop_conditioning_hidden_size: int = 256
    loop_conditioning_max_loops: int = 4
    loop_adapter_rank: int = 256
    loop_input_mixing: bool = True
    rms_norm_eps: float = 1e-5
    max_position_embeddings: int = 262144
    initializer_range: float = 0.0162
    tie_word_embeddings: bool = False
    model_type: str = "dory2"

    @classmethod
    def from_dict(cls, raw: dict) -> "Dory2Config":
        """
        Build from a released config.json, ignoring non-model keys.
        """
        known = {f.name for f in fields(cls)}
        config = cls(**{key: value for key, value in raw.items() if key in known})
        config.validate()
        return config

    def validate(self) -> None:
        """
        Check the layer partition and fixed Dory2 choices.
        """
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types must have num_hidden_layers entries")
        if set(self.layer_types) - {"linear_attention", "full_attention", "mlp"}:
            raise ValueError(f"Unsupported Dory2 layer types: {sorted(set(self.layer_types))}")
        if self.n_input_layers + self.n_recurrent_layers + self.n_output_layers != self.num_hidden_layers:
            raise ValueError("input/recurrent/output layers must partition num_hidden_layers")
        if self.hidden_act != "relu2" or self.tie_word_embeddings:
            raise ValueError("Dory2 requires relu2 MLPs and untied embeddings")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads")


def load_dory2_config(model_path: Path) -> Dory2Config:
    """
    Read a Dory2 config.json without requiring transformers' dory2 implementation.
    """
    return Dory2Config.from_dict(json.loads(Path(model_path, "config.json").read_text()))


class Dory2RMSNorm(nn.Module):
    """
    RMSNorm computed in fp32, cast back to the input dtype, then scaled by the weight.
    """

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _fused_ok(x):
            return dory2_rms_norm(x, self.weight, self.eps)
        xf = x.float()
        xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.eps)
        return xf.to(x.dtype) * self.weight.to(x.dtype)


def _l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + eps)


def _cu_bounds(cu_seqlens: torch.Tensor | Sequence[int]) -> list[int]:
    """
    Host-side document boundaries, converted once per reader.
    """
    if isinstance(cu_seqlens, torch.Tensor):
        return cu_seqlens.tolist()
    return [int(value) for value in cu_seqlens]


def _gdp_loop(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor | Sequence[int],
) -> torch.Tensor:
    """
    Token-by-token fp32 gated delta-product reference (m updates per token).

    query: [tokens, key_heads, key_dim]; key: [tokens*m, key_heads, key_dim];
    value: [tokens*m, value_heads, value_dim]; beta: [tokens*m, value_heads];
    log_decay: [tokens, value_heads].
    """
    tokens, key_heads, key_dim = query.shape
    m = key.shape[0] // max(tokens, 1)
    value_heads, value_dim = value.shape[1:]
    retained = 4 * (m + 1) * tokens * value_heads * key_dim * value_dim
    if torch.is_grad_enabled() and query.requires_grad and retained > 8 * 2**30:
        raise RuntimeError(
            f"Dory2 torch GDP would retain ~{retained / 2**30:.1f} GiB of fp32 states; "
            "use a shorter sequence or an NPU GDP kernel"
        )
    groups = value_heads // key_heads
    q = _l2_normalize(query.float()).repeat_interleave(groups, dim=1) * key_dim**-0.5
    k = _l2_normalize(key.float()).repeat_interleave(groups, dim=1).view(tokens, m, value_heads, -1)
    v = value.float().view(tokens, m, value_heads, value_dim)
    b = beta.float().view(tokens, m, value_heads)
    decay = log_decay.float().exp()
    outputs = []
    bounds = _cu_bounds(cu_seqlens)
    for start, end in zip(bounds[:-1], bounds[1:]):
        state = q.new_zeros(value_heads, key_dim, value_dim)
        for t in range(start, end):
            state = state * decay[t][:, None, None]
            for step in range(m):
                err = v[t, step] - torch.einsum("hk,hkv->hv", k[t, step], state)
                state = state + torch.einsum("hk,hv->hkv", k[t, step], b[t, step, :, None] * err)
            outputs.append(torch.einsum("hk,hkv->hv", q[t], state))
    if not outputs:
        return value.new_zeros(0, value_heads, value_dim)
    return torch.stack(outputs).to(value.dtype)


def _gated_group_rms_norm(
    x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, group: int, eps: float
) -> torch.Tensor:
    return gated_group_rms_norm(x, gate, weight, group, eps)


class Dory2Attention(nn.Module):
    """
    Causal grouped-query attention without positional embedding, over packed sequences.
    """

    def __init__(self, config: Dory2Config) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        hidden = config.hidden_size
        self.q_proj = FusedGradLinear(hidden, self.num_heads * self.head_dim, bias=False)
        self.k_proj = FusedGradLinear(hidden, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = FusedGradLinear(hidden, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = FusedGradLinear(self.num_heads * self.head_dim, hidden, bias=False)

    def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor | Sequence[int]) -> torch.Tensor:
        tokens = x.shape[0]
        q, k, v = multi_linear(x, (self.q_proj, self.k_proj, self.v_proj))
        q = q.view(tokens, self.num_heads, self.head_dim)
        k = k.view(tokens, self.num_kv_heads, self.head_dim)
        v = v.view(tokens, self.num_kv_heads, self.head_dim)
        fused = _fused_ok(q)
        bounds = _cu_bounds(cu_seqlens)
        if len(bounds) == 2 and bounds[0] == 0 and bounds[1] == tokens:
            q_i = q.unsqueeze(0)
            k_i = k.unsqueeze(0)
            v_i = v.unsqueeze(0)
            if fused:
                out = dory2_attention(q_i, k_i, v_i, self.scale)
            else:
                out = F.scaled_dot_product_attention(
                    q_i.transpose(1, 2),
                    k_i.transpose(1, 2),
                    v_i.transpose(1, 2),
                    is_causal=True,
                    scale=self.scale,
                    enable_gqa=self.num_heads != self.num_kv_heads,
                ).transpose(1, 2)
            return self.o_proj(out.reshape(tokens, -1))
        outputs = []
        for start, end in zip(bounds[:-1], bounds[1:]):
            if end == start:
                continue
            q_i = q[start:end].unsqueeze(0)
            k_i = k[start:end].unsqueeze(0)
            v_i = v[start:end].unsqueeze(0)
            if fused:
                out = dory2_attention(q_i, k_i, v_i, self.scale)
            else:
                out = F.scaled_dot_product_attention(
                    q_i.transpose(1, 2),
                    k_i.transpose(1, 2),
                    v_i.transpose(1, 2),
                    is_causal=True,
                    scale=self.scale,
                    enable_gqa=self.num_heads != self.num_kv_heads,
                ).transpose(1, 2)
            outputs.append(out.squeeze(0))
        out = torch.cat(outputs) if outputs else torch.empty_like(q)
        return self.o_proj(out.reshape(tokens, -1))


class Dory2MLP(nn.Module):
    """
    Squared-ReLU MLP.
    """

    def __init__(self, config: Dory2Config) -> None:
        super().__init__()
        self.up_proj = FusedGradLinear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = FusedGradLinear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor, cu_seqlens: torch.Tensor) -> torch.Tensor:
        return self.down_proj(relu_square(self.up_proj(x)))


class Dory2GatedDeltaProduct(nn.Module):
    """
    Gated DeltaProduct mixer with m delta-rule updates per token.
    """

    def __init__(self, config: Dory2Config) -> None:
        super().__init__()
        self.m = config.linear_num_householder
        self.key_heads = config.linear_num_key_heads
        self.value_heads = config.linear_num_value_heads
        self.key_head_dim = config.linear_key_head_dim
        self.value_head_dim = config.linear_value_head_dim
        self.key_dim = self.key_heads * self.key_head_dim
        self.value_dim = self.value_heads * self.value_head_dim
        self.norm_group = self.value_dim // self.key_heads
        self.eps = config.rms_norm_eps
        hidden = config.hidden_size
        self.z_proj = FusedGradLinear(hidden, self.value_dim, bias=False)
        self.v_proj = FusedGradLinear(hidden, self.m * self.value_dim, bias=False)
        self.k_proj = FusedGradLinear(hidden, self.m * self.key_dim, bias=False)
        self.q_proj = FusedGradLinear(hidden, self.key_dim, bias=False)
        self.b_proj = FusedGradLinear(hidden, self.m * self.value_heads, bias=False)
        self.a_proj = FusedGradLinear(hidden, self.value_heads, bias=False)
        conv_dim = self.m * self.value_dim + (self.m + 1) * self.key_dim
        self.conv_blocks = (self.m * self.value_dim, self.m * self.key_dim, self.key_dim)
        self.conv1d = nn.Conv1d(
            conv_dim,
            conv_dim,
            kernel_size=config.linear_conv_kernel_dim,
            groups=conv_dim,
            padding=config.linear_conv_kernel_dim - 1,
            bias=False,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.value_heads))
        self.A_log = nn.Parameter(torch.zeros(self.value_heads))
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(torch.ones(self.value_dim))
        self.out_proj = FusedGradLinear(self.value_dim, hidden, bias=False)

    def _causal_conv(self, mixed: torch.Tensor, cu_seqlens) -> torch.Tensor:
        if _fused_ok(mixed):
            weight = self.conv1d.weight.squeeze(1).transpose(0, 1).contiguous()
            return dory2_causal_conv(mixed, weight, cu_seqlens)
        weight = self.conv1d.weight.squeeze(1).float()
        width = weight.shape[-1]
        channels = mixed.shape[-1]
        outputs = []
        bounds = _cu_bounds(cu_seqlens)
        for start, end in zip(bounds[:-1], bounds[1:]):
            if end == start:
                continue
            seg = mixed[start:end].transpose(0, 1).unsqueeze(0).float()
            out = F.conv1d(seg, weight.unsqueeze(1), groups=channels, padding=width - 1)[..., : end - start]
            outputs.append(F.silu(out).squeeze(0).transpose(0, 1).to(mixed.dtype))
        return torch.cat(outputs) if outputs else mixed.new_zeros((0, channels))

    def _fused_causal_conv_parts(
        self, parts: tuple[torch.Tensor, ...], cu_seqlens
    ) -> tuple[torch.Tensor, ...]:
        # Run the depthwise convolution per projection block so each block stays contiguous:
        # the split then produces views and avoids the full-width concat copy and the per-block
        # reshape copies. Depthwise channels are independent, so the result is bit-identical.
        weight = self.conv1d.weight.squeeze(1)
        outputs = []
        offset = 0
        for part, block in zip(parts, self.conv_blocks):
            block_weight = weight[offset : offset + block].transpose(0, 1).contiguous()
            outputs.append(dory2_causal_conv(part, block_weight, cu_seqlens))
            offset += block
        return tuple(outputs)

    def forward(self, x: torch.Tensor, cu_seqlens) -> torch.Tensor:
        tokens = x.shape[0]
        m = self.m
        fused = _fused_ok(x)
        gate, value_in, key_in, query_in, b, a = multi_linear(
            x, (self.z_proj, self.v_proj, self.k_proj, self.q_proj, self.b_proj, self.a_proj)
        )
        if fused:
            value, key, query = self._fused_causal_conv_parts(
                (value_in, key_in, query_in), cu_seqlens
            )
        else:
            mixed = torch.cat((value_in, key_in, query_in), dim=-1)
            convolved = self._causal_conv(mixed, cu_seqlens)
            value, key, query = convolved.split(self.conv_blocks, dim=-1)
        value = value.reshape(tokens * m, self.value_heads, self.value_head_dim)
        key = key.reshape(tokens * m, self.key_heads, self.key_head_dim)
        query = query.reshape(tokens, self.key_heads, self.key_head_dim)
        log_decay = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias.float())
        beta = torch.sigmoid(b).reshape(tokens * m, self.value_heads)
        if fused:
            out = dory2_gdn(query, key, value, log_decay, beta, cu_seqlens)
        else:
            out = _gdp_loop(query, key, value, log_decay, beta, cu_seqlens)
        out = _gated_group_rms_norm(
            out.reshape(tokens, self.value_dim), gate, self.norm.weight, self.norm_group, self.eps
        )
        return self.out_proj(out)


class Dory2LoopConditioner(nn.Module):
    """
    (progress, budget) -> conditioning vector via sinusoidal features and a two-layer MLP.
    """

    def __init__(self, cond_dim: int) -> None:
        super().__init__()
        self.cond_dim = cond_dim
        self.mlp = nn.Sequential(FusedGradLinear(2 * cond_dim, cond_dim), nn.SiLU(), FusedGradLinear(cond_dim, cond_dim))

    def forward(self, progress: torch.Tensor, budget: torch.Tensor) -> torch.Tensor:
        weight = self.mlp[0].weight
        embedding = torch.cat(
            (_sinusoidal(progress, self.cond_dim), _sinusoidal(budget, self.cond_dim)), dim=-1
        )
        return self.mlp(embedding.to(weight.dtype))


def _sinusoidal(value: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(100.0) * torch.arange(half, device=value.device, dtype=torch.float32) / half)
    args = value[:, None].float() * freqs * 100.0
    return torch.cat((torch.cos(args), torch.sin(args)), dim=-1)


class ZeroInitLinear(FusedGradLinear):
    """
    A linear head initialized to zero by Dory2ForCausalLM.init_weights.
    """


class Dory2LoopConditioning(nn.Module):
    """
    AdaLN scale/shift, gated low-rank adapter and output gate of one conditioned layer.
    """

    def __init__(self, config: Dory2Config) -> None:
        super().__init__()
        hidden, cond, rank = config.hidden_size, config.loop_conditioning_hidden_size, config.loop_adapter_rank
        self.gamma_head = ZeroInitLinear(cond, hidden)
        self.beta_head = ZeroInitLinear(cond, hidden)
        self.gate_head = ZeroInitLinear(cond, hidden)
        self.adapter_gate = ZeroInitLinear(cond, rank) if rank else None
        self.down_proj = FusedGradLinear(hidden, rank, bias=False) if rank else None
        self.up_proj = FusedGradLinear(rank, hidden, bias=False) if rank else None

    def modulate(self, normed: torch.Tensor, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = (1 + self.gamma_head(cond)) * normed + self.beta_head(cond)
        if self.adapter_gate is not None:
            hidden = hidden + self.up_proj(self.adapter_gate(cond) * self.down_proj(hidden))
        return hidden, 1 + self.gate_head(cond)

    def modulate_norm(self, norm, x: torch.Tensor, cond: torch.Tensor):
        gamma = self.gamma_head(cond)
        beta = self.beta_head(cond)
        if modulated_rmsnorm_enabled() and modulated_rms_norm_eligible(x, norm.weight, gamma, beta):
            hidden = modulated_rms_norm(x, norm.weight, gamma, beta, norm.eps)
        else:
            hidden = norm(x)
            hidden = (1 + gamma) * hidden + beta
        if self.adapter_gate is not None:
            hidden = hidden + self.up_proj(self.adapter_gate(cond) * self.down_proj(hidden))
        return hidden, 1 + self.gate_head(cond)


class Dory2LoopSeam(nn.Module):
    """
    Entry conditioning and exit gating of the recurrent loop.
    """

    def __init__(self, config: Dory2Config) -> None:
        super().__init__()
        hidden, cond = config.hidden_size, config.loop_conditioning_hidden_size
        self.entry_norm = Dory2RMSNorm(hidden, config.rms_norm_eps)
        self.entry_gamma = ZeroInitLinear(cond, hidden)
        self.entry_beta = ZeroInitLinear(cond, hidden)
        self.exit_gate = ZeroInitLinear(cond, hidden)
        self.input_mix = ZeroInitLinear(cond, hidden) if config.loop_input_mixing else None

    def entry(self, loop_input: torch.Tensor, input_h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        out = (1 + self.entry_gamma(cond)) * self.entry_norm(loop_input) + self.entry_beta(cond)
        if self.input_mix is not None:
            out = out + self.input_mix(cond) * input_h
        return out

    def exit(self, state: torch.Tensor, new_state: torch.Tensor, cond: torch.Tensor, loop: int) -> torch.Tensor:
        gate = (1.0 if loop == 0 else 0.0) + self.exit_gate(cond)
        return state + gate * (new_state - state)


class Dory2StateUpdate(nn.Module):
    """
    State update between loops: state + gate * (new_state - state).
    """

    def __init__(self, config: Dory2Config) -> None:
        super().__init__()
        self.proj = FusedGradLinear(config.hidden_size, config.hidden_size)
        self.base_alpha_raw = nn.Parameter(torch.zeros(config.hidden_size))

    def forward(self, state: torch.Tensor, new_state: torch.Tensor, loop_input: torch.Tensor) -> torch.Tensor:
        step = torch.sigmoid(self.proj(loop_input)) * F.softplus(self.base_alpha_raw)
        return state + step * (new_state - state)


class Dory2DecoderLayer(nn.Module):
    """
    One pre-norm residual sublayer (GDP, attention or MLP), optionally loop-conditioned.
    """

    def __init__(self, config: Dory2Config, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.norm = Dory2RMSNorm(config.hidden_size, config.rms_norm_eps)
        if self.layer_type == "linear_attention":
            self.mixer = Dory2GatedDeltaProduct(config)
        elif self.layer_type == "full_attention":
            self.mixer = Dory2Attention(config)
        elif self.layer_type == "mlp":
            self.mixer = Dory2MLP(config)
        else:
            raise ValueError(f"Unsupported Dory2 layer type: {self.layer_type}")
        self.loop_conditioning = Dory2LoopConditioning(config) if layer_idx >= config.n_input_layers else None
        self.use_checkpoint = False

    def forward(self, x: torch.Tensor, cu_seqlens, cond: torch.Tensor | None) -> torch.Tensor:
        gate = None
        if cond is not None and self.loop_conditioning is not None:
            hidden, gate = self.loop_conditioning.modulate_norm(self.norm, x, cond)
        else:
            hidden = self.norm(x)
        hidden = self.mixer(hidden, cu_seqlens)
        if gate is not None:
            hidden = hidden * gate
        return x + hidden


class Dory2Model(nn.Module):
    """
    Embedding, input/recurrent/output blocks, loop conditioning/seam/state update and final norm.
    """

    def __init__(self, config: Dory2Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Dory2DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.norm_f = Dory2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.loop_conditioner = Dory2LoopConditioner(config.loop_conditioning_hidden_size)
        self.loop_seam = Dory2LoopSeam(config)
        self.state_update = Dory2StateUpdate(config)

    def loop_conditions(self, num_loops: int) -> torch.Tensor:
        max_loops = self.config.loop_conditioning_max_loops
        device = self.loop_conditioner.mlp[0].weight.device
        progress = torch.tensor(
            [(t + 1) / num_loops for t in range(num_loops)] + [1.0], device=device, dtype=torch.float32
        )
        budget = torch.full_like(progress, min(num_loops, max_loops) / max_loops)
        return self.loop_conditioner(progress, budget)

    def forward(self, inputs_embeds: torch.Tensor, cu_seqlens, num_loops: int | None = None) -> torch.Tensor:
        c = self.config
        num_loops = c.n_recurrent_loops if num_loops is None else int(num_loops)
        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")
        n_in, n_rec = c.n_input_layers, c.n_recurrent_layers
        conds = self.loop_conditions(num_loops)

        def run_layer(layer: Dory2DecoderLayer, hidden_states: torch.Tensor, cond: torch.Tensor | None):
            if layer.use_checkpoint and torch.is_grad_enabled():
                return activation_checkpoint(
                    lambda state: layer(state, cu_seqlens, cond),
                    hidden_states,
                    use_reentrant=False,
                )
            return layer(hidden_states, cu_seqlens, cond)

        h = inputs_embeds
        for layer in self.layers[:n_in]:
            h = run_layer(layer, h, None)
        input_h, state = h, h
        for loop in range(num_loops):
            loop_input = state + input_h
            x = loop_input if loop == 0 else self.loop_seam.entry(loop_input, input_h, conds[loop])
            for layer in self.layers[n_in : n_in + n_rec]:
                x = run_layer(layer, x, conds[loop])
            new_state = self.state_update(state, x, loop_input)
            state = self.loop_seam.exit(state, new_state, conds[loop], loop)
        if num_loops == 1 and torch.is_grad_enabled():
            # Keep the entry heads in the autograd graph, as in the reference, for FSDP reductions.
            touch = self.loop_seam.entry(state[:1], input_h[:1], conds[0]).sum()
            state = state + 0.0 * touch
        h = state
        for layer in self.layers[n_in + n_rec :]:
            h = run_layer(layer, h, conds[num_loops])
        return self.norm_f(h)


class Dory2ForCausalLM(nn.Module):
    """
    Causal LM wrapper with names matching the Hugging Face Dory2 checkpoint.
    """

    def __init__(self, config: Dory2Config) -> None:
        super().__init__()
        self.config = config
        self.model = Dory2Model(config)
        self.lm_head = FusedGradLinear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, num_loops: int | None = None) -> torch.Tensor:
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        batch, seq = input_ids.shape
        # Sequence boundaries are only consumed on the host by the document loop; keeping them
        # on CPU avoids a device-to-host sync in every attention/GDP/conv layer.
        cu_seqlens = tuple(range(0, (batch + 1) * seq, seq))
        hidden = self.model.embed_tokens(input_ids).reshape(batch * seq, self.config.hidden_size)
        hidden = self.model(hidden, cu_seqlens, num_loops)
        # Project the batch-shaped hidden states directly: the returned tensor is not a view,
        # which keeps FSDP2's root pre-backward hook on an owned output.
        return self.lm_head(hidden.view(batch, seq, self.config.hidden_size))

    @torch.no_grad()
    def init_weights(self, seed: int = 0) -> None:
        """
        Initialize parameters in place after FSDP's to_empty, for random-weight smoke tests.

        Handles both plain and sharded (DTensor) parameters by initializing their local shard.
        """
        from torch.distributed.tensor import DTensor

        torch.manual_seed(seed)
        distributed.manual_seed_all(seed)
        std = self.config.initializer_range
        for name, param in self.named_parameters():
            local = param.to_local() if isinstance(param, DTensor) else param
            if name.endswith("base_alpha_raw") or name.endswith("A_log"):
                local.zero_()
            elif name.endswith("dt_bias"):
                local.fill_(1.0)
            elif "norm" in name and name.endswith(".weight"):
                local.fill_(1.0)
            elif any(key in name for key in ("loop_conditioning", "loop_seam")) and (
                name.endswith(("gamma_head.weight", "gamma_head.bias", "beta_head.weight", "beta_head.bias", "gate_head.weight", "gate_head.bias", "entry_gamma.weight", "entry_gamma.bias", "entry_beta.weight", "entry_beta.bias", "exit_gate.weight", "exit_gate.bias", "input_mix.weight", "input_mix.bias", "adapter_gate.weight", "adapter_gate.bias"))
            ):
                local.zero_()
            elif name.endswith(".bias"):
                local.zero_()
            else:
                local.normal_(0.0, std)
