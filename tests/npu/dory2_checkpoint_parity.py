"""Full Dory2.0-4B checkpoint parity against rishikksh20/dory-2-nvidia on CPU.

Run on a host with the released checkpoint and the reference repo's ``src`` package:
    DORY2_MODEL_DIR=... DORY2_REF_SRC=.../dory-2-nvidia/src python tests/npu/dory2_checkpoint_parity.py
Optional: DORY2_DTYPE=bfloat16|float32, DORY2_LOOPS=4, DORY2_SEQ=8, DORY2_THREADS=64.
"""

import importlib
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pithtrain.models.dory2 import Dory2Config, Dory2ForCausalLM  # noqa: E402

model_dir = Path(os.environ["DORY2_MODEL_DIR"])
ref_src = Path(os.environ["DORY2_REF_SRC"])
sys.path.insert(0, str(ref_src.parent))
ref_pkg = importlib.import_module(ref_src.name)
ref_weights = importlib.import_module(f"{ref_src.name}.weights")

dtype = getattr(torch, os.environ.get("DORY2_DTYPE", "bfloat16"))
raw = json.loads((Path(model_dir) / "config.json").read_text())
t0 = time.monotonic()
with torch.device("meta"):
    ours = Dory2ForCausalLM(Dory2Config.from_dict(raw))
ours.to_empty(device="cpu")
ours.to(dtype)
ref_weights.load_weights(ours, str(model_dir), strict=True)
ours.eval()
print("ours loaded in %.1fs dtype=%s" % (time.monotonic() - t0, dtype), flush=True)

t0 = time.monotonic()
ref = ref_pkg.Dory2ForCausalLM.from_pretrained(
    str(model_dir), dtype=dtype, device="cpu", strict=True
)
ref.eval()
print("reference loaded in %.1fs" % (time.monotonic() - t0), flush=True)

torch.set_num_threads(int(os.environ.get("DORY2_THREADS", "32")))
seq = int(os.environ.get("DORY2_SEQ", "8"))
tokens = torch.tensor([[1, 1234, 5678, 42, 9001, 77, 31415, 271][:seq]], dtype=torch.long)
for loops in (int(x) for x in os.environ.get("DORY2_LOOPS", "4").split(",")):
    with torch.no_grad():
        t0 = time.monotonic()
        out_ours = ours(tokens, num_loops=loops)
        t_ours = time.monotonic() - t0
        t0 = time.monotonic()
        out_ref = ref(input_ids=tokens, num_loops=loops).logits
        t_ref = time.monotonic() - t0
    diff = (out_ours.float() - out_ref.float()).abs()
    top1_ours = out_ours.argmax(-1)
    top1_ref = out_ref.argmax(-1)
    agree = (top1_ours == top1_ref).float().mean().item()
    scale = out_ref.float().abs().mean().item()
    print(
        f"dtype={dtype} seq={seq} loops={loops} max={diff.max().item():.6g} "
        f"mean={diff.mean().item():.6g} rel_mean={diff.mean().item() / max(scale, 1e-9):.4g} "
        f"top1_agree={agree:.3f} logit_absmean={scale:.4g} ours={t_ours:.1f}s ref={t_ref:.1f}s",
        flush=True,
    )
    assert torch.isfinite(out_ours).all() and torch.isfinite(out_ref).all()
    if dtype == torch.float32:
        assert diff.max().item() < 5e-3, diff.max().item()
print("DORY2 CHECKPOINT PARITY FINISHED")
