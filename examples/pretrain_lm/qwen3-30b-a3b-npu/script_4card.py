"""4-NPU deployment check for Qwen3-30B-A3B: PP=1, EP=4, BF16, Muon, 1K context.

Muon's single fp32 momentum buffer is required here: AdamW's two fp32 states would need ~107 GB
at EP=4, while the usable A5 card memory is ~92 GiB. The first smoke uses seq=1024 and one
micro-batch per rank; inspect the logged peak memory before raising the context length.
"""

from pathlib import Path

from pithtrain.modules.training import make_constant_scheduler, make_muon_optimizer
from pithtrain.tasks.pretrain_lm import PretrainLMCfg, launch

cfg = PretrainLMCfg()
cfg.dataset = Path("/synthetic")

distributed = cfg.distributed
distributed.device = "npu"
distributed.pipeline_parallel_size = 1
distributed.context_parallel_size = 1
distributed.expert_parallel_size = 4

training = cfg.training
training.model = Path("examples/pretrain_lm/qwen3-30b-a3b")
training.optimizer = make_muon_optimizer
training.scheduler = make_constant_scheduler
training.lr = 1.0e-4
training.max_steps = 1
training.micro_batch_size = 1
training.global_batch_size = 4
training.sequence_length = 1024
training.moe_load_balance_coef = 0.0
training.fp8 = False
training.benchmark = True
training.seed = 1234

if __name__ == "__main__":
    launch(cfg)
