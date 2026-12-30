"""Independent Dory2 forward parity against rishikksh20/dory-2-nvidia (CPU, tiny random weights)."""

import importlib
import json
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from pithtrain.models.dory2 import Dory2Config, Dory2ForCausalLM  # noqa: E402

REF_SRC = Path(os.environ["DORY2_REF_SRC"])
sys.path.insert(0, str(REF_SRC.parent))
ref_pkg = importlib.import_module(REF_SRC.name)
ref_mod = importlib.import_module(f"{REF_SRC.name}.modeling_dory2")
ref_cfg_mod = importlib.import_module(f"{REF_SRC.name}.configuration_dory2")

raw = json.loads((Path(__file__).parent / "config.json").read_text())

torch.manual_seed(0)
ours = Dory2ForCausalLM(Dory2Config.from_dict(raw))
ours.init_weights(0)
ours.eval()

ref = ref_mod.Dory2ForCausalLM(ref_cfg_mod.Dory2Config(**raw))
missing, unexpected = ref.load_state_dict(ours.state_dict(), strict=False)
print("missing:", sorted(missing)[:10], "unexpected:", sorted(unexpected)[:10])
assert not unexpected, unexpected
if missing:
    # Reference may carry cache-only buffers; report and require no parameter gaps.
    ref_params = set(dict(ref.named_parameters()))
    assert not [name for name in missing if name in ref_params], [n for n in missing if n in ref_params]
ref.eval()

tokens = torch.randint(0, raw["vocab_size"], (2, 6))
with torch.no_grad():
    out_ours = ours(tokens)
    out_ref = ref(input_ids=tokens).logits
assert out_ours.shape == out_ref.shape, (out_ours.shape, out_ref.shape)
diff = (out_ours - out_ref).abs()
print("shape", tuple(out_ours.shape), "max", diff.max().item(), "mean", diff.mean().item())
assert diff.max().item() < 1e-4, diff.max().item()
print("DORY2 INDEPENDENT PARITY PASSED")
