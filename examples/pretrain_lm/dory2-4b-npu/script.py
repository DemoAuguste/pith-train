"""Dory2.0-4B NPU deployment check: dense FSDP2 on 4 A5 cards (pp=cp=ep=1).

Uses the released BF16 checkpoint through training.hf_import_path. Start with a short sequence:
the ported GDP reference is token-by-token, so this validates weight loading, the looped forward,
backward and 4-card FSDP2, not 4K training throughput.
"""

import os
from pathlib import Path

import torch
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from pithtrain.modules.training import make_adamw_optimizer, make_constant_scheduler
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch


def prepare(model):
    """Shard the whole Dory2 model as one FSDP2 unit so the shared recurrent block gathers once."""
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False)
    fully_shard(model, mp_policy=mp, reshard_after_forward=False)


MODEL_DIR = Path(os.environ.get("DORY2_MODEL_DIR", "workspace/models/Dory2-4B-BF16"))

cfg = PretrainLMCfg()
cfg.dataset = Path("/synthetic")

distributed = cfg.distributed
distributed.device = "npu"
distributed.pipeline_parallel_size = 1
distributed.context_parallel_size = 1
distributed.expert_parallel_size = 1

training = cfg.training
training.model = MODEL_DIR
training.hf_import_path = MODEL_DIR
training.prepare = prepare
training.optimizer = make_adamw_optimizer
training.scheduler = make_constant_scheduler
training.lr = 1.0e-5
training.max_steps = int(os.environ.get("DORY2_STEPS", "1"))
training.micro_batch_size = 1
training.global_batch_size = 4
training.sequence_length = int(os.environ.get("DORY2_SEQ", "16"))
training.moe_load_balance_coef = 0.0
training.fp8 = False
training.benchmark = True
training.seed = 1234

save_dir = os.environ.get("DORY2_SAVE_DIR")
if save_dir:
    training.save_location = Path(save_dir)
    training.save_interval = int(os.environ.get("DORY2_SAVE_INTERVAL", "1"))

if __name__ == "__main__":
    launch(cfg)
