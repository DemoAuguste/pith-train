"""
Single-node NPU smoke for the tiny Qwen3 MoE model.

Run with torchrun --nproc-per-node=<ep>, setting TINY_EP to the same expert-parallel size.
This exercises DualPipeV, FSDP2, EP dispatch/combine, the portable attention and loss fallbacks,
and one optimizer step on synthetic tokens.
"""

import os
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from pithtrain.modules.training import (
    make_adamw_optimizer,
    make_constant_scheduler,
    make_muon_optimizer,
)
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch

EP = int(os.environ.get("TINY_EP", "1"))
STEPS = int(os.environ.get("TINY_STEPS", "1"))
MODEL_DIR = Path(os.environ.get("TINY_MODEL_DIR", Path(__file__).resolve().parent))
OPTIMIZER = os.environ.get("TINY_OPT", "adamw")

cfg = PretrainLMCfg()
cfg.dataset = Path("/synthetic")
cfg.distributed.device = "npu"
cfg.distributed.pipeline_parallel_size = 1
cfg.distributed.context_parallel_size = 1
cfg.distributed.expert_parallel_size = EP
cfg.training.model = MODEL_DIR
cfg.training.optimizer = make_muon_optimizer if OPTIMIZER == "muon" else make_adamw_optimizer
cfg.training.scheduler = make_constant_scheduler
cfg.training.lr = 1.0e-4
cfg.training.max_steps = STEPS
cfg.training.micro_batch_size = 1
cfg.training.global_batch_size = EP
cfg.training.sequence_length = 64
cfg.training.moe_load_balance_coef = 0.0
cfg.training.fp8 = False
cfg.training.benchmark = True
cfg.training.seed = 1234

if __name__ == "__main__":
    launch(cfg)
