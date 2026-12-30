"""Dory2.0-4B fused AscendC + FSDP2 recipe for framework comparison.

Matches the FSDPTurbo Dory2 final operating point: full official checkpoint, BF16, 4 recurrent
loops, seq=4096, micro-batch 1, AdamW (0.9/0.95), zero weight decay, and an FSDP unit plan that
keeps the shared recurrent block in the root unit while embedding/input/output layers/lm_head are
separate units. The default uses BF16 gradient reduction (matching FSDPTurbo's reduce_dtype=null),
the fused NPU cross-entropy, and the gated-group RMSNorm custom autograd (``DORY2_OPMEM_RMSNORM=1``)
that recomputes FP32 intermediates instead of retaining them. That removes about 8-9 GiB of saved
activations and lets the recipe run with **no GDP activation recomputation** at 77.30 GiB peak and
about 1.469 s per step on two cards (20 steps, cards 2,3). Optional plans: one recompute layer
[37] gives 75.05 GiB / about 1.494 s, two layers [35, 37] give 72.81 GiB / about 1.516 s; with
``DORY2_OPMEM_RMSNORM=0`` fall back to three layers [32, 35, 37] at 78.64 GiB / about 1.529 s.
With FP32 gradients or the FP32 cross-entropy fallback, use five layers [28, 30, 32, 35, 37].
Override with DORY2_REDUCE_DTYPE / DORY2_RECOMPUTE_LAYERS / DORY2_OPMEM_RMSNORM.
Optional extra memory headroom for longer sequences or more cards:
``DORY2_OPMEM_CONV_PRE=1`` recomputes the causal-conv pre-SiLU activation in backward
(about -4 GiB, +6.5 ms/step; default 0).

Launch with torchrun on the desired number of cards; DORY2_GB defaults to the world size.
"""

import os
from pathlib import Path

# Reuse the GDN padding/layout scratch buffers (the 2-card benchmark shows ~20 ms/step at
# +0.07 GiB peak). This must be set before ``pithtrain`` reads it at import time.
os.environ.setdefault("DORY2_HOST_SCRATCH", "1")
# Cyclic collection is not needed every step; keep it periodic to preserve the inter-step gap
# saving without letting step temporaries accumulate indefinitely.
os.environ.setdefault("PITHTRAIN_GC_INTERVAL", "4")
# Fold gradient normalization and clipping into one NPU foreach sweep (fewer kernels/launches).
os.environ.setdefault("PITHTRAIN_FUSED_GRAD_CLIP", "1")
# Recompute the cheap FP32 gated-group RMSNorm intermediates in backward instead of retaining
# them; this is what makes zero-layer activation recomputation fit on two cards.
os.environ.setdefault("DORY2_OPMEM_RMSNORM", "1")
os.environ.setdefault("DORY2_OPMEM_CONV_PRE", "0")

import torch
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard

from pithtrain.contexts import training
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch

MODEL_DIR = Path(os.environ.get("DORY2_MODEL_DIR", "/home/zh/dory2_work/hf/Dory2-4B-BF16"))
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", "1"))
_OPMEM = os.environ.get("DORY2_OPMEM_RMSNORM", "1").strip().lower() not in (
    "0",
    "false",
    "off",
    "no",
    "",
)
RECOMPUTE_LAYERS = tuple(
    int(value)
    for value in os.environ.get(
        "DORY2_RECOMPUTE_LAYERS", "" if _OPMEM else "32,35,37"
    ).split(",")
    if value.strip()
)


def prepare(model):
    """Use the same FSDP unit split and partial GDP recompute as the FSDPTurbo final recipe."""
    reduce_name = os.environ.get("DORY2_REDUCE_DTYPE", "bf16")
    reduce_dtype = torch.bfloat16 if reduce_name == "bf16" else torch.float32
    mp = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=reduce_dtype,
        cast_forward_inputs=False,
    )
    for index in RECOMPUTE_LAYERS:
        model.model.layers[index].use_checkpoint = True
    fully_shard(model.model.embed_tokens, mp_policy=mp, reshard_after_forward=False)
    for index in list(range(0, 14)) + list(range(38, 52)):
        fully_shard(model.model.layers[index], mp_policy=mp, reshard_after_forward=False)
    fully_shard(model.lm_head, mp_policy=mp, reshard_after_forward=False)
    fully_shard(model, mp_policy=mp, reshard_after_forward=False)
    # Match FSDPTurbo's --fsdp-sum: use SUM collectives and skip the divide inside
    # reduce-scatter; the task normalizes gradients by the global token count below.
    for module in model.modules():
        if isinstance(module, FSDPModule) and hasattr(module, "set_force_sum_reduction_for_comms"):
            module.set_force_sum_reduction_for_comms(True)


def make_adamw(cfg):
    """Match the FSDPTurbo AdamW hyperparameters."""
    return (
        torch.optim.AdamW(
            training.model.parameters(),
            lr=cfg.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.0,
        ),
    )


def make_cosine(cfg):
    """Cosine schedule to the configured minimum learning rate."""
    eta_min = float(os.environ.get("DORY2_MIN_LR", "2e-6"))
    return tuple(
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.max_steps, eta_min=eta_min)
        for optimizer in training.optimizers
    )


cfg = PretrainLMCfg()
cfg.dataset = Path("/synthetic")

distributed = cfg.distributed
distributed.device = "npu"
distributed.pipeline_parallel_size = 1
distributed.context_parallel_size = 1
distributed.expert_parallel_size = 1

training_cfg = cfg.training
training_cfg.model = MODEL_DIR
training_cfg.hf_import_path = MODEL_DIR
training_cfg.prepare = prepare
training_cfg.optimizer = make_adamw
training_cfg.scheduler = make_cosine
training_cfg.lr = float(os.environ.get("DORY2_LR", "2e-5"))
training_cfg.max_steps = int(os.environ.get("DORY2_STEPS", "8"))
training_cfg.micro_batch_size = 1
training_cfg.global_batch_size = int(os.environ.get("DORY2_GB", str(WORLD_SIZE)))
training_cfg.sequence_length = int(os.environ.get("DORY2_SEQ", "4096"))
training_cfg.moe_load_balance_coef = 0.0
training_cfg.fp8 = False
training_cfg.benchmark = True
training_cfg.seed = int(os.environ.get("DORY2_SEED", "42"))

if __name__ == "__main__":
    launch(cfg)
