"""Tiny Dory2 BF16 model parity: CPU pure-PyTorch reference vs NPU AscendC fused path."""

import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pithtrain.models.dory2 import Dory2Config, Dory2ForCausalLM  # noqa: E402
from pithtrain.operators.dory2_fused import ascendc_available  # noqa: E402


def compare(name, ref, got):
    ref_f, got_f = ref.float().cpu(), got.float().cpu()
    diff = (got_f - ref_f).abs()
    rel = diff.max().item() / max(ref_f.abs().max().item(), 1e-9)
    cos = torch.nn.functional.cosine_similarity(got_f.flatten(), ref_f.flatten(), dim=0).item()
    print(f"{name:12s} max_abs={diff.max().item():.4g} rel_max={rel:.4g} mean_abs={diff.mean().item():.4g} cosine={cos:.6f}")
    return diff.max().item(), rel, cos


print("ascendc_available", ascendc_available())
assert ascendc_available()
torch.npu.set_device(0)
cfg = Dory2Config.from_dict(json.loads((Path(__file__).parent / "config.json").read_text()))
torch.manual_seed(0)
cpu = Dory2ForCausalLM(cfg)
cpu.init_weights(0)
cpu = cpu.to(torch.bfloat16).eval()
tokens = torch.randint(0, cfg.vocab_size, (2, 16))
with torch.no_grad():
    ref_logits = cpu(tokens)

npu = Dory2ForCausalLM(cfg)
npu.load_state_dict(cpu.state_dict())
npu = npu.to(torch.bfloat16).to("npu:0").eval()
with torch.no_grad():
    got_logits = npu(tokens.to("npu:0"))
max_abs, rel, cos = compare("tiny.logits", ref_logits, got_logits)
assert cos > 0.999, cos
assert rel < 5e-2, rel

# Also run one backward on NPU with one checkpointed layer to cover the recompute wrapper.
npu.train()
npu.model.layers[2].use_checkpoint = True
npu_loss = npu(tokens.to("npu:0")).float().square().mean()
npu_loss.backward()
grads = [p.grad for p in npu.parameters() if p.grad is not None]
assert grads and all(torch.isfinite(g).all() for g in grads)
print("tiny fused backward: grad params", len(grads), "loss", npu_loss.item())

# CPU reference backward for the same loss.
cpu.train()
cpu_loss = cpu(tokens).float().square().mean()
cpu_loss.backward()
cpu_norm = torch.sqrt(sum(p.grad.float().pow(2).sum() for p in cpu.parameters() if p.grad is not None)).item()
npu_norm = torch.sqrt(sum(p.grad.float().pow(2).sum() for p in npu.parameters() if p.grad is not None)).item()
print("grad norm cpu", cpu_norm, "npu", npu_norm, "ratio", npu_norm / max(cpu_norm, 1e-12))
assert abs(npu_norm / max(cpu_norm, 1e-12) - 1.0) < 0.1
print("DORY2 FUSED MODEL PARITY PASSED")
