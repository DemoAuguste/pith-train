"""Full Dory2-4B checkpoint logits parity: PithTrain fused AscendC vs FSDPTurbo adapter.

Both models are loaded with that framework's strict checkpoint loader on one NPU card and run
with the same BF16 checkpoint, token batch, 4 loops and fused operators.
"""

import json
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

WORKTREE = Path("/home/zh/npu_probe/pith-train-npu")
FSDP_ROOT = Path("/home/zh/pith_dory2_fused/FSDPTurbo-ultra")
MODEL_DIR = Path("/home/zh/dory2_work/hf/Dory2-4B-BF16")
sys.path.insert(0, str(WORKTREE))
sys.path.insert(0, str(FSDP_ROOT))

from fsdp_turbo.models.nvidia.dory2 import (  # noqa: E402
    Dory2Config as FConfig,
    Dory2ForCausalLM as FModel,
    load_dory2_weights,
)
from pithtrain.models.dory2 import (  # noqa: E402
    Dory2Config as PConfig,
    Dory2ForCausalLM as PModel,
)
from pithtrain.operators.dory2_fused import ascendc_available  # noqa: E402

print("ascendc_available", ascendc_available())
assert ascendc_available()
torch.npu.set_device(0)
raw = json.loads((MODEL_DIR / "config.json").read_text())

torch.set_default_dtype(torch.bfloat16)
with torch.device("meta"):
    pmodel = PModel(PConfig.from_dict(raw))
pmodel.to_empty(device="npu:0")
load_dory2_weights(pmodel, str(MODEL_DIR), dtype=torch.bfloat16, strict=True)
pmodel.eval()
print("PithTrain model loaded", flush=True)

torch.set_default_dtype(torch.bfloat16)
with torch.device("meta"):
    fmodel = FModel(FConfig.from_pretrained(str(MODEL_DIR)))
fmodel.to_empty(device="npu:0")
load_dory2_weights(fmodel, str(MODEL_DIR), dtype=torch.bfloat16, strict=True)
fmodel.eval()
print("FSDPTurbo model loaded", flush=True)

tokens = torch.tensor([[1, 1234, 5678, 42, 9001, 77, 31415, 271]], device="npu:0")
with torch.no_grad():
    p_out = pmodel(tokens)
    f_out = fmodel(input_ids=tokens).logits
print("shapes", tuple(p_out.shape), tuple(f_out.shape))
diff = (p_out.float() - f_out.float()).abs()
rel = diff.max().item() / max(f_out.float().abs().max().item(), 1e-9)
cos = torch.nn.functional.cosine_similarity(p_out.float().flatten(), f_out.float().flatten(), dim=0).item()
print(
    "full4B parity max_abs=%.5g mean_abs=%.5g rel_max=%.5g cosine=%.6f top1_agree=%.3f"
    % (
        diff.max().item(),
        diff.mean().item(),
        rel,
        cos,
        (p_out.argmax(-1) == f_out.argmax(-1)).float().mean().item(),
    )
)
assert cos > 0.999, cos
assert rel < 0.05, rel
print("DORY2 FULL FUSED PARITY PASSED")
