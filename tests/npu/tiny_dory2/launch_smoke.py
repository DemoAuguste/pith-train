"""4-card PithTrain launch smoke for tiny Dory2 (dense FSDP2, random init)."""

from pathlib import Path

import torch
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from pithtrain.modules.training import make_adamw_optimizer, make_constant_scheduler
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch


def prepare(model):
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False)
    fully_shard(model, mp_policy=mp, reshard_after_forward=False)


cfg = PretrainLMCfg()
cfg.dataset = Path("/synthetic")
cfg.distributed.device = "npu"
cfg.distributed.pipeline_parallel_size = 1
cfg.distributed.context_parallel_size = 1
cfg.distributed.expert_parallel_size = 1
cfg.training.model = Path(__file__).resolve().parent
cfg.training.prepare = prepare
cfg.training.optimizer = make_adamw_optimizer
cfg.training.scheduler = make_constant_scheduler
cfg.training.lr = 1.0e-4
cfg.training.max_steps = 1
cfg.training.micro_batch_size = 1
cfg.training.global_batch_size = 4
cfg.training.sequence_length = 8
cfg.training.fp8 = False
cfg.training.benchmark = True
cfg.training.seed = 1234

if __name__ == "__main__":
    launch(cfg)
