# Dory2.0-4B NPU 适配实施状态与证据

- 记录日期：2026-12-28
- 工作树：`C:\code\pith-train-npu`，分支 `feat/npu`，基线 `main` `3110943`
- 目标环境：`/home/zh/npu215`，`torch 2.15.0+cpu`、`torch_npu 2.15.0`、CANN 9.3.0、Python 3.13.18
- 目标卡：Ascend950DT 卡 `3,4,6,7`，`HCCL_OP_EXPANSION_MODE=AIV`
- 模型目录：`/home/zh/dory2_work/hf/Dory2-4B-BF16`（只读使用）
- 模型配置 SHA256：`7fb26c7c33532b8274c150c00b412e771c2d8cd051cf92dbd269efbda3ee8105`

> **2026-12-29 更新**：已新增 NPU 融合路径（`pithtrain/operators/dory2_fused.py` 与 Dory2 模型调度），在 2 卡、`seq=4096`、4 loops 下完成 8 步训练，并与 FSDPTurbo 在同卡同窗口完成对照；完整 4B 融合前向 logits 与 FSDPTurbo 逐位一致。完成 BF16 梯度归约、融合 BF16 CE、4 层重算、host 优化与 scratch 复用后，优化终态为 **1.561 s / 75.65 GiB**（同卡对照 FSDPTurbo 终态 1.5859 s / 79.87 GiB）；30% 目标受 GDN 内核物理上限阻挡，证据与后续计划见 [dory2-npu-performance-optimization-report.md](./dory2-npu-performance-optimization-report.md)。下面的阶段 A 记录（含纯 PyTorch 的 4K 守卫与旧 4 卡短序列结果）保留为历史；融合路径的规划与早期对照见 [dory2-fused-npu-comparison.md](./dory2-fused-npu-comparison.md)。

## 1. 已落地改动

| 文件 | 状态 | 说明 |
|---|---|---|
| `pithtrain/models/dory2.py` | 新增 | 本地 `Dory2Config`、`Dory2ForCausalLM`、GDP 纯 PyTorch 参考、SDPA GQA、ReLU² MLP、循环条件与 seam/state update |
| `pithtrain/modules/hf_converters/dory2.py` | 新增 | Dory2 checkpoint 转换器，处理 `model.` 根前缀映射 |
| `pithtrain/modules/hf_converters/_registry.py` | 修改 | 注册 `Dory2Converter` 并置于转换器列表首位 |
| `pithtrain/modules/training.py` | 修改 | `load_model_config` 支持无 transformers `dory2` 实现；新增 Dory2 稠密 FSDP2 分支与 HF/恢复分支判断 |
| `pithtrain/modules/fsdp.py` | 修改 | `configure_fsdp` 兼容根级包装的 `model.model.layers` |
| `pithtrain/tasks/pretrain_lm.py` | 修改 | 合成数据词表大小经 `load_model_config` 获取，移除未使用的 `AutoConfig` 导入 |
| `examples/pretrain_lm/dory2-4b-npu/script.py` | 新增 | 4 卡 Dory2-4B 入口；`DORY2_SEQ`、`DORY2_STEPS`、`DORY2_SAVE_DIR`、`DORY2_SAVE_INTERVAL` 可配置 |
| `examples/pretrain_lm/dory2-4b-npu/launch.sh` | 新增 | 默认 AIV、卡号、模型目录与启动命令 |
| `tests/npu/tiny_dory2/config.json` | 新增 | 6 子层 tiny Dory2 配置 |
| `tests/npu/tiny_dory2/smoke.py` | 新增 | 单卡 CPU/NPU 同权重 logits 与反向梯度检查 |
| `tests/npu/tiny_dory2/launch_smoke.py` | 新增 | tiny 4 卡 PithTrain `launch` 单步 |
| `tests/npu/tiny_dory2/checkpoint_smoke.py` | 新增 | tiny 4 卡 DCP 保存与恢复 |
| `tests/npu/tiny_dory2/ref_parity.py` | 新增 | tiny 与独立 `rishikksh20/dory-2-nvidia` 实现逐参数、逐 logits 对照 |
| `tests/npu/dory2_checkpoint_parity.py` | 新增 | 完整 4B checkpoint 与独立参考的 CPU logits 对照 |

### 1.1 关键实现细节

- **FSDP2 根级包装**：`prepare` 对整个模型执行 `fully_shard(model, mp_policy=bf16/fp32, reshard_after_forward=False)`，保证共享 recurrent 块多次调用时的集合通信一致。
- **输出视图修复**：`lm_head` 直接作用于 `[batch, seq, hidden]`，避免 FSDP2 根模块返回 view tensor 的警告；最新日志中不再出现该警告。
- **加载恢复分支**：Dory2 分支以 `find_checkpoint(cfg.save_location)` 判断是否存在可恢复 DCP；即使设置了 `save_location`，首次运行仍从 HF checkpoint 加载，恢复运行则走 DCP，不再错误地跳过 HF 加载或随机初始化。
- **显式能力边界**：Dory2 分支要求 `pp=cp=ep=1`、`fp8=False`、必须提供 `prepare`；GDP 梯度保留估算超过 8 GiB 时抛出明确错误。
- **第三方代码边界**：未安装、未导入、未修改 `/home/zh/dory2_work/FSDPTurbo` 或 `fla_npu`；独立参考仓库仅下载到本地/远端只读目录用于对照。

## 2. 实测结果

以下结果均在 2026-12-28 的共享 A5 环境实测；原始日志副本保存在 `C:\code\pith-train\.npu-plan\dory2_evidence\`（远端 `/tmp/dory2_*.log`）。步时受共享卡其他进程影响，只作为当前环境观测值，不作为性能承诺。

| 检查 | 结果 | 证据 / 备注 |
|---|---|---|
| 本地静态检查 | `py_compile` 通过；`python -m pytest tests/test_import_layers.py -q` → 2 passed | 2026-12-28，本地 CPU；未运行 CUDA 回归 |
| tiny 单卡 CPU/NPU | PASS：logits shape `(2,8,256)`，max abs diff `1.9076e-05`；loss `0.0256`，97 个参数有梯度且全部有限 | `tests/npu/tiny_dory2/smoke.py`；卡 6 |
| tiny 独立参考对照（CPU） | PASS：与 `rishikksh20/dory-2-nvidia` 同权重、同 token；全部参数键匹配；logits max `1.0431e-07`，mean `1.5937e-08` | `tests/npu/tiny_dory2/ref_parity.py`；参考源码路径 `.npu-plan/dory2_rishik_repo/dory-2-nvidia-master/src` |
| tiny 4 卡单步（首次通过） | PASS：loss `5.5438`，grad-norm `2.3325`，step-time `6.278 s`，peak `0.03 GB` | `/tmp/dory2_tiny_4card.log`；卡 3,4,6,7，AIV |
| tiny 4 卡修复后复测 | PASS：loss `5.5438`，grad-norm `2.3325`，无 FSDP view 警告；本次共享环境步时 `18.236 s` | `dory2_tiny_4card.log`（最新副本）；步时波动不用于性能结论 |
| 完整 4B 4 卡首次单步 | PASS：HF loader `dory2`；774 ops（380 + 394）；`seq=8`，step-time `4.077 s`，loss `15.3774`，grad-norm `195.7165`，四卡峰值最大值 `42.23 GB` | `dory2_4b_4card.log`；旧版本含已修复的 FSDP view 警告 |
| 完整 4B 4 卡加载与保存 | PASS：加载 774 ops，min `3.5 s`/max `4.2 s`；step 1 loss `15.3774`，grad `195.7165`，step-time `4.125 s`，四卡峰值最大值 `42.23 GB`；保存耗时 `10.2–10.3 s` | `dory2_4b_ckpt_a.log`；保存到 `/tmp/dory2_4b_ckpt_a/torch-dcp/00000001` |
| 完整 4B 4 卡 DCP 恢复 | PASS：加载 step 1（`11.9–26.4 s`），继续 step 2：loss `14.3043`，grad `178.3985`，step-time `4.466 s`，四卡峰值最大值 `49.98 GB` | `dory2_4b_ckpt_b.log` |
| 完整 4B 4 卡不中断对照 | PASS：从 HF 重新跑两步，step 2 同为 loss `14.3043`、grad `178.3985`；四卡峰值最大值 `49.90 GB`；step-time `1.973 s`（共享环境，不用于性能承诺） | `dory2_4b_ckpt_c.log`；说明 DCP 恢复后的参数/优化器/调度器状态与连续运行一致到日志精度 |
| 4 卡 `seq=32` | PASS：step-time `8.622 s`，loss `14.6467`，grad `131.7126`，peak `42.25 GB`，tokens/s `15` | `dory2_4b_seq32.log` |
| 4 卡 `seq=64` | PASS：step-time `15.370 s`，loss `14.0781`，grad `155.7329`，peak `42.25 GB`，tokens/s `17` | `dory2_4b_seq64.log` |
| 4 卡 `seq=4096` | **被能力守卫阻止**：加载 774 ops 后，在 GDP 层抛出 `RuntimeError: Dory2 torch GDP would retain ~12.0 GiB of fp32 states; use a shorter sequence or an NPU GDP kernel` | `dory2_4b_seq4096.log`；没有 step 日志，不是 OOM 或 HCCL 失败 |
| 完整 4B 独立参考对照（FP32，CPU） | PASS：`seq=8`、loops=1：max abs diff `1.8024e-04`，mean `9.8688e-06`，top-1 一致率 `1.000`；loops=4：max `2.3460e-04`，mean `1.2166e-05`，top-1 `1.000` | `dory2_ckpt_parity_fp32.log`；ours 加载 1.6 s，reference 1.2 s；loops=4 单次前向 ours 73.0 s、ref 86.4 s |
| 完整 4B 独立参考对照（BF16，CPU） | 参考结果：loops=1：max `0.625`，mean `0.0503`，top-1 `1.000`；loops=4：max `0.6094`，mean `0.0591`，top-1 `0.750`，logit absmean 约 `3.0` | `dory2_ckpt_parity_bf16.log`；差异主要来自第三方实现将 conv+SiLU 中间结果保留在 FP32，而 NeMo/本实现按输入 dtype 存储；FP32 严格对照已排除语义错误 |
| DCP 产物规模 | 一个完整 step 保存约 `47 GB`（4 个 rank 各约 12 GB，另有 RNG 文件）；两个 step 目录合计 `93 GB` | `/tmp/dory2_4b_ckpt_a`、`/tmp/dory2_4b_ckpt_c` 的 `du -sh`；验证后临时 checkpoint 已清理，日志保留 |

### 2.1 完整 4B 权重加载

- 首次运行因通用 loader 查找 `model.embed_tokens.weight` 失败；补充 `Dory2Converter` 后成功。
- 最新运行的日志顺序：`Load HF checkpoint` → `Selected HF loader: dory2` → 两个 shard（380、394 ops）→ `Load HF checkpoint: 774 ops`。
- 774 个 checkpoint 张量全部有对应模型参数；严格权重对照（`load_weights(..., strict=True)`）通过。

### 2.2 数值一致性说明

1. **语义正确性**：tiny 随机权重（FP32）与独立第三方实现逐参数完全匹配，logits max 约 `1e-7`；完整 4B checkpoint 在 FP32 下 1/4 loops 的 logits max 约 `1.8e-4/2.3e-4`，top-1 全部一致。该结果覆盖了循环条件、loop seam、state update、GDP 顺序、注意力与 MLP。
2. **BF16 跨实现差异**：第三方 `rishikksh20` 实现将 GDP 的 conv+SiLU 结果保留在 FP32 到 recurrence 结束；NeMo `causal_conv1d` 与我们的实现将其转回输入 dtype（BF16）。因此 BF16 对比出现 0.05–0.06 的平均绝对差（相对 logit 均值约 2%），4 loops 时 top-1 一致率为 75%。这是数值精度路径差异，不是循环或算子语义差异；FP32 对照已验证语义。若要进一步对齐 BF16，应在确认官方训练精度路径后单独评估是否保留 FP32 conv 输出，而不是为通过第三方参考而随意改变生产 dtype。

### 2.3 已消除的警告

- 早期 4B 运行出现 `FSDPDory2ForCausalLM returned a view tensor` 警告；通过让 `lm_head` 直接处理 `[batch, seq, hidden]` 输出已消除。最新 `dory2_4b_ckpt_a/b/c`、`dory2_4b_seq32/64` 日志中不再出现该警告。
- 仍有 HCCL watchdog 超时提示、`barrier()` 使用当前设备提示以及 `HCCL doesn't support gather` 的提示；这些是当前 NPU 运行环境的通用提示，未阻止 step 或 checkpoint。

## 3. 未完成与未验证项

| 项目 | 状态 | 说明 |
|---|---|---|
| 4K/8K 训练 | **未通过 / 当前不支持** | 被 8 GiB GDP 状态守卫阻止；纯 PyTorch token-loop 不具备长序列训练性能。需要阶段 B 的 NPU GDP 训练内核。 |
| NPU GDP 训练内核 | **未实现** | 仅有纯 PyTorch fp32 参考路径；`npu_chunk_gated_delta_rule` 只支持推理且几何不匹配。 |
| 真实语料/真实 prompt 质量 | **UNVERIFIED** | 所有 4 卡 step 使用 `/synthetic` 随机 token；只能证明加载、前反向、FSDP2、DCP 机制，不证明语言质量或收敛性。 |
| CUDA 回归 | **UNVERIFIED** | 本机无 GPU；Dory2 新分支不改变现有 CUDA 路径，但合并前应在 GPU 节点复跑现有测试和至少一个既有模型短跑。 |
| PP / CP / EP / FP8 / generation cache | **未实现，显式限制** | Dory2 分支拒绝 `pp/cp/ep != 1` 与 `fp8=True`；不实现 generation cache；不宣称支持这些并行/推理模式。 |
| HF 权重导出 | **未实现** | 已验证 PithTrain DCP 保存恢复；未验证反向写回 HF safetensors 格式。 |
| 独立权重全 key 对账脚本 | **通过加载器间接验证** | 774 ops 全部加载且严格 `load_state_dict` 对照通过；未单独产出逐 key shape/dtype 的独立审计文件。 |
| 稳定性/性能基线 | **仅单次观测** | 共享 A5 卡存在外部负载，步时受干扰；未做多轮稳态中位数与租约隔离，不能把 `4.125 s` 等单次值作为性能承诺。 |

## 4. 复现与环境说明

远端命令模板：

```bash
source /home/zh/cann/ascend-toolkit/set_env.sh
source /home/zh/cann/nnal/atb/set_env.sh
export PATH=/home/zh/npu215/bin:/usr/bin:/bin:$PATH
export ASCEND_RT_VISIBLE_DEVICES=3,4,6,7
export HCCL_OP_EXPANSION_MODE=AIV
cd /home/zh/npu_probe/pith-train-npu
```

完整 4B 三步验证（首次加载并保存、恢复续跑、无中断对照）：

```bash
export DORY2_MODEL_DIR=/home/zh/dory2_work/hf/Dory2-4B-BF16
export DORY2_SEQ=8
DORY2_SAVE_DIR=/tmp/dory2_4b_ckpt_a DORY2_STEPS=1 \
  torchrun --standalone --nproc-per-node=4 examples/pretrain_lm/dory2-4b-npu/script.py
DORY2_SAVE_DIR=/tmp/dory2_4b_ckpt_a DORY2_STEPS=2 \
  torchrun --standalone --nproc-per-node=4 examples/pretrain_lm/dory2-4b-npu/script.py
DORY2_SAVE_DIR=/tmp/dory2_4b_ckpt_c DORY2_STEPS=2 \
  torchrun --standalone --nproc-per-node=4 examples/pretrain_lm/dory2-4b-npu/script.py
```

完整 4B 短序列和 4K 边界验证：

```bash
DORY2_SEQ=32 DORY2_STEPS=1 torchrun --standalone --nproc-per-node=4 examples/pretrain_lm/dory2-4b-npu/script.py
DORY2_SEQ=64 DORY2_STEPS=1 torchrun --standalone --nproc-per-node=4 examples/pretrain_lm/dory2-4b-npu/script.py
DORY2_SEQ=4096 DORY2_STEPS=1 torchrun --standalone --nproc-per-node=4 examples/pretrain_lm/dory2-4b-npu/script.py
```

说明：4K 命令预期在第一个 GDP 层收到 8 GiB 守卫错误；阶段 B 完成后应更新此预期。

## 5. 交付结论

- **已完成**：Dory2.0-4B 的配置解析、模型实现、HF 权重加载、4 卡 FSDP2 短序列前反向、独立数值对照、DCP 保存恢复，以及阶段 A 的详细规划与状态记录。
- **4 卡部署结论**：显存和并行配置可行；在 `pp=cp=ep=1, dp=4` 下完整 4B 已实际完成多步训练冒烟，峰值显存低于单卡容量。
- **当前不可宣称**：4K 完整训练可用、NPU GDP 内核已就绪、真实语料质量已验证、CUDA 回归已通过。
- **下一步优先级**：阶段 B 的 NPU GDP 训练内核；其输入契约、候选后端、验收标准见 [dory2-npu-adaptation-plan.md](./dory2-npu-adaptation-plan.md) 第 4 节。
