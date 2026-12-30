# PithTrain NPU 适配实施记录（M0/M1 首轮）

- 分支/工作树：`feat/npu`（`C:\code\pith-train-npu`），基于 `main` `3110943`。
- 目标环境：A5 单机 8 × Ascend950DT；隔离环境 `/home/zh/npu215`，`torch 2.15.0+cpu` + `torch_npu 2.15.0`，CANN 9.3.0，Python 3.13.18。
- 规划文档：主工作树 `docs/npu-adaptation-plan.md`；证据审计：主工作树 `.npu-plan/audits/`。
- 本记录只陈述本次实际运行过的检查；未运行项明确标 UNVERIFIED。

## 1. 已落地改动

### 1.1 平台/导入期

- `pithtrain/kernels/arch.py`：新增 `BACKEND`（cuda/npu）探测；NPU 不再调用 `torch.cuda`；CUDA 保留 SM 信息。
- 新增能力查询：`flash_attn4_supported()`、`main_grad_supported()`、`log_prob_supported()`、`stage_compile_supported()`；`kernels/__init__.py` 按黑盒接口导出。
- `fp8_gemm.py`、`operators/grouped_linear.py`：移除顶层 `import deep_gemm`，改为实际 CUDA FP8/main_grad 路径内导入。
- `operators/flash_attn_v4.py`、`operators/cp_ring.py`：FA4 改为惰性导入；新增 SDPA 稠密注意力回退（BSHD→BHSD、`enable_gqa`）。
- `tasks/pretrain_lm.py`、`modules/logging.py`、`contexts/logging.py`：`wandb` 改为可选/惰性导入。
- `kernels/tuning.py`：非 CUDA 直接返回空 dict，不触碰 `torch.cuda`。
- `kernels/compile_options.py`：新增 `stage_compile`；CUDA 保留 fullgraph + `cpp_wrapper` 选项，NPU 默认 eager；`qwen3_moe.py` 使用统一装饰器。

### 1.2 设备、流、事件与任务

- `DistributedCfg.device: Literal["cuda","npu"] = "cuda"`；默认 CUDA 行为不变。
- `contexts/distributed.py` 增加单一设备边界：`current_device_type/current_device/get_device/set_device/new_stream/new_event/current_stream/default_stream/stream_context/synchronize/empty_cache/max_memory_allocated/reset_peak_memory_stats/manual_seed_all/get_rng_state/set_rng_state/range_push/range_pop`。
- `modules/distributed.py` 按 `cfg.device` 选择 `nccl-legacy`/`hccl`、`DeviceMesh("cuda"/"npu")`；非 CUDA 跳过 CPU PCI 亲和与 CUDA tf32 设置；HCCL 初始化不传 CUDA 的 `device_id`。
- `pipeline/execution.py`、`pipeline/dualpipev.py`：流/事件/NVTX 接入边界；CUDA 保留 `_cuda_getCurrentStream/_cuda_setStream` 快速路径，NPU 用 `torch.npu.stream`。
- `modules/checkpoint.py`、`hf_loader.py`、`dataset.py`、`imbalance.py`、`training.py`、`operators/ep_dispatch.py`：清除 MVP 路径上的 `torch.cuda` 硬编码；`offload_training_state` 在 NPU 显式报 `NotImplementedError`；`training.fp8=True` 在 NPU 显式报错。
- `operators/linear.py`：仅在 `main_grad_supported()` 时注册 CUDA `wgrad_accumulate_`。
- `modules/wgrad_accumulation.py`：NPU 跳过 `main_grad` 安装（保留 `install_side_grads` 处理 FSDP2 梯度 dtype）。

### 1.3 算子回退

- `kernels/silu_mul.py`：NPU/eager 走现有 fp32 公式。
- `kernels/token_scatter.py`：新增稳定、可移植的 `scatter_by_expert` 回退（pad 到 128、分配对齐 1024、reverse 索引）。
- `kernels/ep_dispatch.py`：新增 `ep_dispatch_send_idx` / `ep_dispatch_recv_idx` 的回退；`expand_idx` 为 rank 内局部位置、按 expert 排序；`send_meta` 为独立 buffer；与 `tests/kernels/test_ep_dispatch.py` 的参考语义一致。
- `operators/cross_entropy.py`：`log_prob_supported()` 为 False 时回退 `F.cross_entropy(inp.float(), ...)`。
- `operators/grouped_linear.py`：非 `main_grad` 路径在 FSDP2 `grad_dtype=fp32` 时把 bf16 wgrad 转 fp32 再赋值。
- `operators/all_to_all.py`：NPU 走标准 `torch.distributed.all_to_all_single`（不再使用 CUDA 的进程组 lean/options 快速路径）；CUDA 路径不变。

### 1.4 新增测试/冒烟入口

- `tests/npu/test_fallbacks.py`：EP dispatch（2/4/8 卡、m=0/128 等）与 token scatter（空输入、padding、分组）对照参考测试。
- `tests/npu/tiny_qwen3/{config.json,smoke.py}`：tiny Qwen3 MoE 单机 NPU 冒烟，环境变量 `TINY_EP` 控制 EP 大小，`TINY_STEPS` 控制步数。
- `tests/npu/tiny_qwen3_8e/config.json`：8 experts 的 tiny 配置，用于 EP=8 验证；`smoke.py` 支持 `TINY_MODEL_DIR`。
- `examples/pretrain_lm/qwen3-30b-a3b-npu/{script.py,launch.sh}`：完整 Qwen3-30B-A3B 的 PP1 EP8 BF16 冒烟入口（seq=2048、mb=1、gb=8、AdamW、synthetic）；launch 脚本默认设置 `HCCL_OP_EXPANSION_MODE=AIV`。
- `examples/pretrain_lm/qwen3-30b-a3b-npu/{script_4card.py,launch_4card.sh}`：4 卡完整模型部署入口（PP1 EP4、Muon、seq=1024、mb=1、gb=4、synthetic）；Muon 是为 4 卡显存约束选择的优化器（见 §2.1）。

## 2. 实测结果（2026-12-28，隔离环境 2.15）

| 检查 | 结果 | 证据 |
|---|---|---|
| 隔离环境 | `torch 2.15.0+cpu` + `torch_npu 2.15.0`，`torch.npu.is_available()=True`、8 卡、bf16 matmul PASS | `/home/zh/npu215`；安装日志 `.npu-plan/npu215_install.log` |
| Import 链 | `pithtrain.kernels`、`operators.flash_attn_v4`、`operators.grouped_linear`、`pipeline.execution`、`modules.fsdp`、`modules.training`、`tasks.pretrain_lm`、`models.qwen3_moe` 全部 `OK` | 2.15 import probe |
| 静态规则 | `pytest -q tests/test_import_layers.py` | 2 passed |
| 回退算子 | `pytest -q tests/npu/test_fallbacks.py` | 8 passed（EP dispatch 4 组、token scatter 4 组） |
| tiny Qwen3 EP=1 | 1 step：loss 5.5374、grad-norm 4.1771、step-time 4.882s、peak 0.04GB | `/home/zh/npu_probe/tiny_qwen3`；运行 `tests/npu/tiny_qwen3/smoke.py` |
| tiny Qwen3 EP=2 | 1 step：loss 5.5522、grad-norm 3.2727、step-time 21.221s、peak 0.04GB | 2 卡（6,7）；同一 smoke，`TINY_EP=2` |
| tiny Qwen3 EP=4 | 1 step：loss 5.5484、grad-norm 2.8791、step-time 8.039s、peak 0.03GB | 4 卡（0,2,4,5，全部空闲）；`smoke_ep4.py` |
| tiny Qwen3 EP=8（2 层，8 experts） | 1 step：loss 5.5576、grad-norm 2.6177、step-time 19.244s、peak 0.03GB | 8 卡（0..7）；`HCCL_OP_EXPANSION_MODE=AIV` |
| tiny Qwen3 EP=8（8 层，8 experts） | 1 step：loss 5.5576、grad-norm 2.6177、step-time 36.089s、peak 0.03GB | 8 卡（0..7）；`HCCL_OP_EXPANSION_MODE=AIV` |
| tiny Qwen3 EP=8（48 层，8 experts） | 1 step：loss 5.5576、grad-norm 2.6177、step-time 31.981s、peak 0.03GB | 8 卡（0..7）；`HCCL_OP_EXPANSION_MODE=AIV`；说明层数本身不触发故障 |
| checkpoint 保存 | 2 step 保存成功，含 `.metadata`、`__0_0.distcp`、`rng-rank-00000.pt` | `/home/zh/npu_probe/tiny_ckpt` |
| checkpoint 加载/续训 | 加载 step 2，继续跑 step 3：loss 5.5233、grad-norm 5.0940 | 1 卡（6）；`smoke_ckpt.py` |
| FSDP2 单卡 | 2.12 探针 `fully_shard + DeviceMesh("npu")` PASS；2.15 tiny EP1 端到端实际使用 FSDP2 并完成前反向 | `.npu-plan/audits/npu-probe.md` §D2；tiny EP1 |
| HCCL 2 卡 | 修正 `all_to_all` 路径后，EP=2 tiny 端到端 PASS（dispatch/combine 均走 `all_to_all_single`） | 2 卡（6,7）运行日志 |
| HCCL 4 卡 | 在完全空闲的 0,2,4,5 上 EP=4 tiny PASS；在 0,2,3,6 上（当时卡 3 有 11GB 其他进程）曾报 `HcclAllGather` AICPU page fault | `/tmp/tiny_ep4_0245.log`（成功）；`/tmp/tiny_ep4.log`（失败） |
| HCCL 8 卡 | 2 层/8 层 tiny EP=8 在 `HCCL_OP_EXPANSION_MODE=AIV` 下 PASS；默认模式下曾报 `HcclAllGather` AICPU page fault | `/tmp/tiny_ep8_aiv.log`、`/tmp/tiny_8e_8l.log` |
| 最小 8 卡 all_gather/all_reduce | 1/8/32/64MB 与 128/256/512MB 全部 PASS（AIV）；证明基础 8 卡 HCCL 可用 | `/tmp/probe_large_aiv.log`、`/tmp/probe_large2_aiv.log` |
| 完整 Qwen3-30B EP8 | **未通过**：首次因卡上外部占用 OOM（FSDP 初始化时仅分配 13.6GB 即无 free）；重试后跑到首层前向，在 `HcclAllGather` 报 AICPU 异常（`RunAicpuIndOpThreadInit` / `RunAicpuEpMemTableInit`，error 11003）；`AIV` 与 `CCU_MS` 模式均未通过，后者还出现 `Resources are exhausted` 的 stream/sq/cq 分配失败 | `/tmp/qwen3_30b_ep8.log`、`/tmp/qwen3_30b_ccu.log`（远程临时） |
| 完整 Qwen3-30B EP4（4 卡） | **未通过**：Muon、seq=1024、mb=1、gb=4，跑到首层前向，在 `HcclAllGather` 报 AICPU 异常（`RunAicpuEpMemTableInit`，device 6） | `/tmp/qwen3_30b_4card.log`（远程临时） |
| torch.compile NPU | 未启用；2.12 探针已证默认 inductor 不支持，`npugraph_ex` 仅简单 MLP PASS | `.npu-plan/audits/npu-probe.md` §D1 |
| CUDA 回归 | 未运行（本机无 GPU）；仅 `tests/test_import_layers.py` 静态通过 | UNVERIFIED |

### 2.1 4 卡部署分析（PP1 EP4）

**参数与显存估算**（按 Qwen3-30B-A3B 配置：hidden=2048、48 层、128 experts、moe_intermediate=768、vocab=151936）：

- 总参数约 30.53B：专家 28.99B、attention 0.91B、embedding + lm_head 0.62B、router 0.013B、norm 少量。
- 4 卡 PP1 EP4 下，每卡持有 1/4 路由专家（7.25B 参数）和 1/4 非专家参数（0.385B 参数）；由于 FSDP2 ZeRO-1 在 step 内保留完整未分片参数，非专家参数的完整副本也会占显存。
- 估算（不含激活/通信 workspace）：
  - BF16 权重约 15.3GB（计入完整非专家参数约 17.6GB）；
  - FP32 梯度约 30.5GB（专家不切分，非专家有完整/分片缓冲；实际更高）；
  - **Muon**：专家 fp32 momentum 约 29.0GB，非专家 AdamW 状态约 3.1GB；静态合计约 **78GB**（若计入完整非专家权重/梯度缓冲，约 80–85GB）；
  - **AdamW**：两个 fp32 状态使静态合计约 **107GB**，超过 91.75GiB 可用显存 → **4 卡不应使用 AdamW 跑完整模型**。
- 实测 `setup_distributed + setup_training`（不执行 forward/backward）在 rank 3 上 `allocated=28.44GiB`、`peak=28.98GiB`（权重 + FSDP 缓冲，优化器状态尚未在首次 step 分配）；该次探测在另一 rank 因外部进程占用 OOM（13.62GiB allocated 时仅剩 26MiB free），说明共享卡污染会直接干扰 4 卡验证。
- 结论：**4 卡完整部署在显存上非常紧**。以 Muon 跑 seq=1024 时，静态估算已接近 85GB，留给激活/通信 workspace 的空间仅数 GB；实际 step 尚未完成，不能确认不 OOM。若需稳定部署，应优先尝试 seq=512（减少激活）、确认峰值，或增加显存优化（offload/更细粒度 FSDP/激活重算）；AdamW 方案在 4 卡上不可行。

**实测 4 卡完整模型**：

- `script_4card.py`（PP1 EP4、Muon、seq=1024、mb=1、gb=4、synthetic、`HCCL_OP_EXPANSION_MODE=AIV`）通过模型/FSDP 初始化并进入首层前向，但随后在 `HcclAllGather` 报 AICPU 异常（`RunAicpuEpMemTableInit`，error 11003）。
- 因此 **4 卡并没有消除完整模型规模的 HCCL AICPU 问题**；当前 4 卡完整部署既未取得 step 成功，也未能测得 step 峰值显存。不能把 tiny EP4 的通过外推为 4 卡完整模型可用。

## 3. 已知问题与阻塞

1. **HCCL 在完整模型规模上仍触发 AICPU/资源异常**：4 卡 EP4 在完全空闲卡上 PASS；2/8/48 层 tiny EP8 在 `HCCL_OP_EXPANSION_MODE=AIV` 下 PASS；最小 8 卡 all_gather 到 512MB 也 PASS。但完整 Qwen3-30B（48 层、真实 hidden/expert 维度）在 FSDP/前向阶段仍报 `HcclAllGather` 的 AICPU 异常（`RunAicpuIndOpThreadInit` / `RunAicpuEpMemTableInit`），`AIV` 与 `CCU_MS` 都未通过；`CCU_MS` 还伴随 stream/sq/cq 资源耗尽。当前证据排除了“层数本身”和“单次 all_gather ≤512MB”两个简单原因，更像完整模型的多组/大权重 FSDP allgather 并发或 CANN 9.3.0/torch_npu 2.15 的通信资源上限问题，需要进一步隔离 FSDP 组数/并发 allgather 或向 CANN/torch_npu 侧确认。
2. **完整 Qwen3-30B-A3B 未通过**：一次 OOM 是卡上外部进程占用（非模型本身）；清空后重试仍卡在 HCCL AICPU 异常，尚未产生 step 日志；不能把 tiny 结果外推为 30B 端到端通过。
3. **Muon/global-batch load balance/真实语料/HF loader 尚未验证**：tiny 冒烟使用 AdamW、`moe_load_balance_coef=0`、合成数据。
4. **compile 未启用**：NPU 目前 eager；`stage_compile_supported()` 在 NPU 返回 False，后续 M5 需针对 `npugraph_ex`/`npu` 后端逐 stage 实测。
5. **CUDA 路径未做 GPU 实跑回归**：改动按分支保持 CUDA 调用，但必须在 GPU 节点复跑现有测试后再合并。
6. **FP8 明确拒绝**：NPU 上 `fp8_fused_experts_supported()` 为 False，`training.fp8=True` 在 `setup_training` 报 `NotImplementedError`。
7. **offload/CP/GDN/MLA/GPT-OSS 等未支持**：保持显式能力为 False/NotImplementedError，不半实现。

## 4. 复现命令（2.15 隔离环境）

```bash
source /home/zh/cann/ascend-toolkit/set_env.sh
source /home/zh/cann/nnal/atb/set_env.sh
export PATH=/home/zh/npu215/bin:/usr/bin:/bin:$PATH
cd /home/zh/npu_probe/pith-train-npu

# 静态规则 + 回退算子
ASCEND_RT_VISIBLE_DEVICES=6 pytest -q tests/test_import_layers.py tests/npu/test_fallbacks.py

# tiny Qwen3，EP=1 / EP=2
ASCEND_RT_VISIBLE_DEVICES=6 TINY_EP=1 TINY_STEPS=1 torchrun --standalone --nproc-per-node=1 tests/npu/tiny_qwen3/smoke.py
ASCEND_RT_VISIBLE_DEVICES=6,7 TINY_EP=2 TINY_STEPS=1 torchrun --standalone --nproc-per-node=2 tests/npu/tiny_qwen3/smoke.py
```

## 5. 下一步

1. 在完整模型规模上定位 HCCL AICPU 异常：单次 allgather 已测到 512MB 均通过；下一步比较 `AICPU_TS`/`AIV` 等模式下的 FSDP 多组/并发 allgather 行为，必要时减少 FSDP 组或定位到具体层的 allgather 尺寸/并发关系；若确认为 CANN/torch_npu 侧问题，记录最小复现并向环境/厂商侧确认。tiny 的 AIV 结果只作为缩小问题范围的证据。
2. 用完整 Qwen3-30B-A3B 配置推进 M3：先解决上述 HCCL 问题，再扩 seq=4096 与真实语料；当前入口 `examples/pretrain_lm/qwen3-30b-a3b-npu/` 已可复现失败。
3. 验证 Muon、`global-batch` load balance、真实 corpus 的 `torch.Generator("npu")`/`randperm`、HF loader。
4. 做 CUDA 回归（GPU 节点）后再谈合并；当前 `feat/npu` 分支尚未合并。
