"""Single-card NPU parity for the Dory2 AscendC ops against pure-PyTorch references.

Covers the GDP recurrence (packed cu_seqlens), causal depthwise conv + SiLU, causal GQA and
RMSNorm, including gradients. Run with the fla_npu package on PYTHONPATH and
ASCEND_CUSTOM_OPP_PATH set to its fla_npu_transformer vendor directory.
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pithtrain.models.dory2 import _gdp_loop  # noqa: E402
from pithtrain.operators.dory2_fused import (  # noqa: E402
    ascendc_available,
    dory2_attention,
    dory2_causal_conv,
    dory2_gdn,
    dory2_rms_norm,
)

DEV = torch.device("npu:0")


def stats(name, ref, got):
    ref_f, got_f = ref.float(), got.float()
    diff = (got_f - ref_f).abs()
    rel = diff.max().item() / max(ref_f.abs().max().item(), 1e-9)
    cos = F.cosine_similarity(got_f.flatten(), ref_f.flatten(), dim=0).item()
    print(f"{name:12s} max_abs={diff.max().item():.4g} rel_max={rel:.4g} cosine={cos:.6f}")
    return diff.max().item(), rel


def check(name, ref, got, atol, rtol):
    max_abs, rel = stats(name, ref, got)
    assert torch.isfinite(got_f := got.float()).all(), f"{name}: non-finite"
    assert max_abs <= atol or rel <= rtol, f"{name}: max_abs={max_abs}, rel={rel}"


def run_grad_pair(name, ref_fn, got_fn, inputs, atol=2e-2, rtol=2e-2):
    ref_inputs = [t.detach().clone().requires_grad_(True) for t in inputs]
    got_inputs = [t.detach().clone().requires_grad_(True) for t in inputs]
    ref_out = ref_fn(*ref_inputs)
    got_out = got_fn(*got_inputs)
    check(name + ".out", ref_out, got_out, atol, rtol)
    ref_loss = ref_out.float().square().mean()
    got_loss = got_out.float().square().mean()
    ref_loss.backward()
    got_loss.backward()
    for i, (r, g) in enumerate(zip(ref_inputs, got_inputs)):
        rg = r.grad.float()
        gg = g.grad.float()
        if rg.abs().max().item() < 1e-8 and gg.abs().max().item() < 1e-8:
            continue
        check(f"{name}.grad{i}", rg, gg, atol=max(atol, 5e-2), rtol=5e-2)


print("torch", torch.__version__, "ascendc_available", ascendc_available())
assert ascendc_available()
torch.npu.set_device(0)
torch.manual_seed(1234)

# 1) GDP with packed documents and native grouped key heads.
T, Hk, Hv, Dk, Dv, M = 8, 8, 96, 64, 32, 3
cu = torch.tensor([0, 3, 8], dtype=torch.int32)
q = (torch.randn(T, Hk, Dk, device=DEV) * 0.1).to(torch.bfloat16)
k = (torch.randn(T * M, Hk, Dk, device=DEV) * 0.1).to(torch.bfloat16)
v = (torch.randn(T * M, Hv, Dv, device=DEV) * 0.1).to(torch.bfloat16)
decay = (-torch.rand(T, Hv, device=DEV, dtype=torch.float32) * 0.2)
beta = (torch.rand(T * M, Hv, device=DEV) * 0.8 + 0.1).to(torch.bfloat16)
run_grad_pair(
    "gdn",
    lambda q_, k_, v_, d_, b_: _gdp_loop(q_, k_, v_, d_, b_, cu),
    lambda q_, k_, v_, d_, b_: dory2_gdn(q_, k_, v_, d_, b_, cu),
    [q, k, v, decay, beta],
    atol=2e-2,
    rtol=2e-2,
)
print("GDP parity done")

# 2) Causal depthwise conv + SiLU over packed documents.
C, K = 11264, 4
x = (torch.randn(T, C, device=DEV) * 0.1).to(torch.bfloat16)
w = (torch.randn(K, C, device=DEV) * 0.1).to(torch.bfloat16)


def conv_ref(x_, w_):
    parts = []
    w_ck = w_.transpose(0, 1).unsqueeze(1)
    for s, e in ((0, 3), (3, 8)):
        seg = x_[s:e].transpose(0, 1).unsqueeze(0).float()
        out = F.conv1d(seg, w_ck.float(), groups=C, padding=K - 1)[..., : e - s]
        parts.append(F.silu(out).squeeze(0).transpose(0, 1).to(x_.dtype))
    return torch.cat(parts)


run_grad_pair(
    "conv",
    conv_ref,
    lambda x_, w_: dory2_causal_conv(x_, w_, cu),
    [x, w],
    atol=2e-2,
    rtol=2e-2,
)
print("conv parity done")

# 3) Causal GQA attention (BSND inputs, native GQA: 24 query heads, 8 KV heads).
B, S, Hq, Hkv, D = 1, 64, 24, 8, 128
aq = (torch.randn(B, S, Hq, D, device=DEV) * 0.1).to(torch.bfloat16)
ak = (torch.randn(B, S, Hkv, D, device=DEV) * 0.1).to(torch.bfloat16)
av = (torch.randn(B, S, Hkv, D, device=DEV) * 0.1).to(torch.bfloat16)


def attn_ref(q_, k_, v_):
    q = q_.transpose(1, 2)
    k = k_.transpose(1, 2).repeat_interleave(Hq // Hkv, dim=1)
    v = v_.transpose(1, 2).repeat_interleave(Hq // Hkv, dim=1)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=D**-0.5)
    return out.transpose(1, 2)


run_grad_pair(
    "attn",
    attn_ref,
    lambda q_, k_, v_: dory2_attention(q_, k_, v_, D**-0.5),
    [aq, ak, av],
    atol=2e-2,
    rtol=2e-2,
)
print("attention parity done")

# 4) RMSNorm.
H = 3072
rx = (torch.randn(16, H, device=DEV) * 0.5).to(torch.bfloat16)
rw = (torch.randn(H, device=DEV) * 0.1 + 1.0).to(torch.bfloat16)


def rms_ref(x_, w_):
    xf = x_.float()
    out = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-5)
    return out.to(x_.dtype) * w_.to(x_.dtype)


run_grad_pair(
    "rmsnorm",
    rms_ref,
    lambda x_, w_: dory2_rms_norm(x_, w_, 1e-5),
    [rx, rw],
    atol=2e-2,
    rtol=2e-2,
)
print("rmsnorm parity done")
print("DORY2 FUSED OPS PARITY PASSED")
