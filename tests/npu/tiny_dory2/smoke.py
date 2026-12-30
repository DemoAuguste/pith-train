"""Single-card Dory2 math smoke: forward/backward on CPU vs NPU with identical weights."""

import json
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from pithtrain.models.dory2 import Dory2Config, Dory2ForCausalLM

cfg = Dory2Config.from_dict(json.loads((Path(__file__).parent / "config.json").read_text()))
torch.manual_seed(0)
cpu = Dory2ForCausalLM(cfg)
cpu.init_weights(0)
cpu.eval()
tokens = torch.randint(0, cfg.vocab_size, (2, 8))
with torch.no_grad():
    cpu_logits = cpu(tokens)
npu = Dory2ForCausalLM(cfg)
npu.load_state_dict(cpu.state_dict())
npu = npu.to("npu:0")
npu.eval()
with torch.no_grad():
    npu_logits = npu(tokens.to("npu:0"))
diff = (cpu_logits.float() - npu_logits.float().cpu()).abs().max().item()
print("logits shape", tuple(npu_logits.shape), "max abs diff", diff)
assert diff < 2e-2, diff
npu.train()
loss = npu(tokens.to("npu:0")).float().square().mean()
loss.backward()
grads = [p for p in npu.parameters() if p.grad is not None]
print("loss", loss.item(), "grad params", len(grads), "finite", all(torch.isfinite(p.grad).all() for p in grads))
assert grads and all(torch.isfinite(p.grad).all() for p in grads)
print("DORY2 TINY SMOKE PASSED")
