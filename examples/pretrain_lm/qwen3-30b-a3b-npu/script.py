"""Pretrain Qwen3-30B-A3B on one 8-NPU Ascend A5 node: PP=1, EP=8, BF16."""

from pathlib import Path

from pithtrain.modules.training import make_adamw_optimizer, make_constant_scheduler
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch

cfg = PretrainLMCfg()
cfg.dataset = Path("/synthetic")

distributed = cfg.distributed
distributed.device = "npu"
distributed.pipeline_parallel_size = 1
distributed.context_parallel_size = 1
distributed.expert_parallel_size = 8

training = cfg.training
training.model = Path("examples/pretrain_lm/qwen3-30b-a3b")
training.optimizer = make_adamw_optimizer
training.scheduler = make_constant_scheduler
training.lr = 1.0e-4
training.max_steps = 1
training.micro_batch_size = 1
training.global_batch_size = 8
training.sequence_length = 2048
training.moe_load_balance_coef = 0.0
training.fp8 = False
training.benchmark = True
training.seed = 1234

if __name__ == "__main__":
    launch(cfg)
