"""2-card tiny Dory2 with the final FSDP unit split and partial recompute (fused AscendC path)."""

import os
from pathlib import Path

import torch
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from pithtrain.contexts import training
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch


def prepare(model):
    mp = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
    )
    # Tiny config: input layers 0-1, recurrent layers 2-3, output layers 4-5.
    model.model.layers[3].use_checkpoint = True
    fully_shard(model.model.embed_tokens, mp_policy=mp, reshard_after_forward=False)
    for index in [0, 1, 4, 5]:
        fully_shard(model.model.layers[index], mp_policy=mp, reshard_after_forward=False)
    fully_shard(model.lm_head, mp_policy=mp, reshard_after_forward=False)
    fully_shard(model, mp_policy=mp, reshard_after_forward=False)


def make_adamw(cfg):
    return (
        torch.optim.AdamW(
            training.model.parameters(),
            lr=cfg.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=0.0,
        ),
    )


def make_constant(cfg):
    return tuple(torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0) for opt in training.optimizers)


cfg = PretrainLMCfg()
cfg.dataset = Path("/synthetic")
cfg.distributed.device = "npu"
cfg.distributed.pipeline_parallel_size = 1
cfg.distributed.context_parallel_size = 1
cfg.distributed.expert_parallel_size = 1
cfg.training.model = Path(__file__).resolve().parent
cfg.training.prepare = prepare
cfg.training.optimizer = make_adamw
cfg.training.scheduler = make_constant
cfg.training.lr = 1.0e-4
cfg.training.max_steps = int(os.environ.get("DORY2_STEPS", "2"))
cfg.training.micro_batch_size = 1
cfg.training.global_batch_size = int(os.environ.get("DORY2_GB", "2"))
cfg.training.sequence_length = int(os.environ.get("DORY2_SEQ", "16"))
cfg.training.fp8 = False
cfg.training.benchmark = True
cfg.training.seed = 1234

if __name__ == "__main__":
    launch(cfg)
