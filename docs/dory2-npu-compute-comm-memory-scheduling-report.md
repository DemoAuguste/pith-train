# Dory2.0-4B PithTrain vs FSDPTurbo：计算/通信/Free、内存与调度开销对比及优化实施报告

> **迭代 I 最新（2026-12-29 15:45）**：OP1（gated-group RMSNorm 自定义 autograd）已合入，**0 层整层重算 + OP1** 成为默认：卡 2,3 干净窗口 **1.470 s（生产 1.474 s）/ 77.30 GiB / 0 mapping failure**（20 步），相对 FSDPTurbo 终态 1.5886–1.5908 s / 79.87 GiB 快约 7.2%–7.4%、峰值低 2.57 GiB；3 层 / 2 层 / 1 层 + OP1 分别为 70.57 / 72.81 / 75.05 GiB。详见 [dory2-npu-op1-zero-recompute-report.md](./dory2-npu-op1-zero-recompute-report.md)。本报告 §1–§4 的 3 层/2 层数据与 4 层 profile 为迭代前基线，计算/通信/Free/内存分解与"30% 仍受 GDN 内核限制"的结论仍有效。

> 续篇，时间：2026-12-29 14:00–14:30（CST）。环境：Ascend A5（Ascend 950），2 卡，`seq=4096`，micro-batch 1，global batch 2，BF16 主参数与计算，4 loops，AdamW（0.9/0.95，wd=0，lr=2e-5），合成数据（PithTrain Zipf，FSDPTurbo 固定均匀随机 token，loss 不可横向比较）。每卡可用 HBM 为 **91.75 GiB**（`torch.npu` 报 `total_memory=98515812352`），不是 98.5 GiB。

## 0. 结论摘要

1. **同卡同窗口终态（卡 2,3，14:24–14:26，无外部占用）**：PithTrain 默认 **3 层重算 `[32,35,37]` + 融合梯度归一化/裁剪** 稳态中位 **1.529 s**、峰值 **78.64 GiB**；FSDPTurbo 终态（4 层重算）中位 **1.5886 s**、峰值 **79.87 GiB**。PithTrain 快 **3.75%**、吞吐高 **3.9%**（5,358 vs 5,157 tok/s）、峰值低 **1.23 GiB**。
2. **2 层重算不是稳健默认值**：在干净卡 4,5 上它达到 1.507 s / 81.63 GiB（比 FSDPTurbo 快 4.96%，但峰值高 1.76 GiB），但在卡 2,3 上同一生产代码 20 步出现 **19 次 20 MB mapping failure**，步时退化到约 1.9 s；因此保留为“专用干净卡”可选项，默认改回 3 层。
3. **同 4 层重算下的公平对照**：PithTrain 1.561 s / 75.65 GiB vs FSDPTurbo 1.581 s / 79.87 GiB（同窗口卡 4,5），PithTrain 快 1.25%、峰值低 **4.22 GiB**。3 层与 2 层是在此基础上用显存换速度。
4. **设备侧计算/通信/Free（匹配 4 层 profile，13:58–14:02，卡 4,5）**：PithTrain 计算 1540.7 ms、通信 38.34 ms（未掩盖 16.18、已掩盖 22.16）、Free 11.26 ms、任务 20,729/步；FSDPTurbo 计算 1553.2 ms、通信 38.76 ms（未掩盖 15.89、已掩盖 22.87）、Free 28.87 ms、任务 18,271/步。PithTrain 计算时间反而低 12.5 ms，Free 低 17.6 ms；明显差距已不在 host。
5. **PithTrain 峰值显存更低的分解（4 层）**：前向阶段占用低约 **2.45 GiB**（紧凑 GDN/conv 布局，减少 pad/slice/concat/zeros 中间量，`cast_forward_inputs=False`）；融合 BF16 CE 把 loss 阶段的峰值增量从约 **4.00 GiB** 降到 **2.22 GiB**（省约 1.78 GiB）；合计 **−4.22 GiB**。随后把省出的显存用于减少重算层：4 层 75.65 GiB → 3 层 78.64 GiB → 2 层 81.63 GiB（卡 4,5）→ 1 层 84.62 GiB 触及悬崖。
6. **调度开销**：FSDPTurbo 的 `clip_grad_norm` host 208 ms 包含约 1,890 次 `_local_scalar_dense` 与设备追平；PithTrain 无同步到 step 末，`optimizer_step` 62 ms 与 `final_sync` 163 ms 中大部分是设备反压/追平，不是多做的 host 工作。两者 `zero_grad`（1.8 vs 1.1 ms）、scheduler、AdamW foreach 路径一致；不要为“看起来更快”在裁剪处加同步，那只会把等待从尾部搬到裁剪处并可能制造设备空洞。
7. **剩余优化空间**：本轮已实施梯度缩放合并（约 8.9 ms 设备时间、1,548 次启动，实测 1.515→1.507 s）与 3 层默认（相对 4 层再省约 32 ms）。在本机现有 GDN 内核下，非计算总余量仅约 28 ms（Free 11 + 暴露通信 16，约 1.8%），30% 仍不可达；继续框架层可争取的仅约 10–30 ms 量级。真正的量级提升仍取决于原生小尺寸 GDN 内核。

## 1. 口径与环境

- 最终配对窗口：**2026-12-29 14:24:23–14:26:25**，卡 **2,3**，PithTrain 先跑、FSDPTurbo 后跑，各 8 步；`flock /tmp/dory2_perf.lock` 串行；运行前确认两卡无外部进程。峰值显存取日志 `peak-gpu-memory`（GiB 口径）。
- 2 层对照窗口：14:11–14:13，卡 4,5，无外部占用；14:21–14:22 卡 2,3 生产 20 步复测出现 mapping failure（见 §4.3）。
- 3 层长跑：14:23，卡 2,3，20 步，0 次 mapping failure，峰值恒定 78.64 GiB。
- 匹配 profile：13:58–14:02，卡 4,5，4 层 PithTrain（含本节之前已落地的 scratch、单段 cat、gc=4）与 FSDPTurbo 终态；每侧 2 个稳态步，`torch_npu.profiler` PipeUtilization Level1。profile 自身会引入约 +7 ms（PithTrain）/ +17 ms（FSDPTurbo）开销，步时以未 profile 日志为准。
- 训练步时定义：两侧日志均为“step 开始到同步/记录前”的计时，不含日志输出与 PithTrain 的周期性 `gc.collect()`（见 §3.2）；PithTrain 的平均实际墙钟还要加约 3–6 ms/步的 gc 摊销，结论仍同向，但报告不把该差额藏起来。

## 2. 计算、通信、未掩盖通信与 Free time

### 2.1 匹配设备 profile（4 层重算，卡 4,5）

| 指标（ms/步） | PithTrain 4 层（新 profile） | FSDPTurbo 终态（4 层） | 差值（Pith − FSDP） |
|---|---:|---:|---:|
| Device Stage | 1,568.12 | 1,597.97（1,596.0–1,600.3） | −29.85 |
| **Computing** | **1,540.68** | **1,553.22** | **−12.54** |
| Communication（未掩盖） | 16.18 | 15.89 | +0.29 |
| Communication（已掩盖/Overlapped） | 22.16 | 22.87 | −0.71 |
| Communication（总） | 38.34 | 38.76 | −0.42 |
| **Free** | **11.26** | **28.87**（26.7–31.0） | **−17.61** |
| Preparing | 2.57 | 3.03 | −0.46 |
| 任务数/步 | 20,729 | 18,271 | +2,458 |
| 计算占 Stage | 98.25% | 97.19% | +1.06 pp |

- 未 profile 的同窗口步时：PithTrain 1.5610 s（第 3–8 步）vs FSDPTurbo 1.5808 s（第 3–8 步），PithTrain 快 1.25%。设备 Stage 扣除 profile 开销后同样如此。
- 通信总量两侧都在 38–39 ms，**未掩盖通信仅 16 ms**，且 PithTrain 的未掩盖通信略高 0.29 ms（噪声级）；差异不是通信。
- PithTrain 的 Free 11.3 ms 低于 FSDPTurbo 的 28.9 ms；FSDPTurbo 的 Free 主要落在 `clip_grad_norm` 同步后的 optimizer 区域（3–9 ms 的空档与 `Foreach*` 之间的等待），一部分是 profile 开销，但未 profile 步时仍更慢。
- 关键修正：PithTrain 并非“计算更慢”。新 profile 中 PithTrain Computing 比 FSDPTurbo **低 12.5 ms**，原因是紧凑布局省下的 pad/slice/concat/zeros（约 40 ms）抵消并超过了额外 ViewCopy/conv 与两次梯度缩放的成本；PithTrain 之前的慢来自 FP32 梯度归约、legacy CE、多一层重算和 host，而这些问题已解决。

### 2.2 3 层与 2 层终态（未 profile）

| 配置（卡对，窗口） | 第 2–8 步步时（s） | 稳态中位（s） | 峰值（GiB） | 吞吐（tok/s） |
|---|---|---:|---:|---:|
| **PithTrain 3 层默认（卡 2,3，14:24）** | 1.608, 1.529, 1.529, 1.532, 1.529, 1.529, 1.529 | **1.529** | **78.64** | **≈5,358** |
| **FSDPTurbo 终态（卡 2,3，14:25）** | 1.6549, 1.5860, 1.5861, 1.5918, 1.5886, 1.5891, 1.5948 | **1.5886** | **79.87** | **≈5,157** |
| PithTrain 2 层（干净卡 4,5，14:11） | 1.851, 1.507, 1.506, 1.516, 1.508, 1.507, 1.507 | **1.507**（第 3–8 步） | 81.63 | ≈5,436 |
| FSDPTurbo 终态（卡 4,5，14:12） | 1.6564, 1.5819, 1.5859, 1.5852, 1.5857, 1.5818, 1.5870 | **1.5854**（第 3–8 步） | 79.87 | ≈5,167 |
| PithTrain 4 层（卡 4,5，13:58） | 1.570, 1.561, 1.562, 1.562, 1.561, 1.561, 1.561 | **1.561** | 75.65（生产日志） | ≈5,247 |

- 最终默认（3 层）相对 FSDPTurbo：步时 −3.75%，吞吐 +3.9%，峰值 −1.23 GiB。
- 2 层在卡 4,5 上更快（−4.96%），但见 §4.3：卡 2,3 上出现 mapping failure，**不作为默认值**。
- 相对最初 5 层 FP32 基线 1.648–1.651 s，3 层默认步时下降约 **7.4%**，峰值从 75.88 GiB 升到 78.64 GiB（仍在安全线内）。

### 2.3 算子族与逐 kernel 差分（4 层匹配 profile）

| 族（ms/步） | PithTrain | FSDPTurbo |
|---|---:|---:|
| GDN 家族（含 Prepare/ChunkFwdH/FwdO/BwdDhu/BwdIntra/BwdFinalize 等） | 726.73（1,535 任务） | 715.09（1,279 任务） |
| MatMulV3 | 501.09 | 501.48 |
| FlashAttention | 16.40 | 16.37 |
| allGather | 18.33 | 18.46 |
| reduceScatter | 19.95 | 20.27 |
| HcclLaunch | 5.31 | 5.04 |
| AI_VECTOR | 313.79 | 337.79 |
| MIX_AIV | 51.84 | 37.83 |
| AI_CORE / MIX_AIC | 428.40 / 751.78 | 429.08 / 751.45 |

PithTrain 相对 FSDPTurbo 的 kernel 差分（4 层、合并梯度缩放之前）：

- PithTrain 多出：ViewCopy +12.74 ms（472 vs 256 次）、InplaceMul_Mul +10.73 ms（1,548 vs 0）、CausalConv1dBwd +10.29 ms（168 vs 56）、InplaceMul_Cast +3.54 ms（774 vs 0）、CausalConv1d +2.33 ms（216 vs 72）、ForeachCopy +2.15 ms、Transpose +1.86 ms、AsStrided +1.45 ms。
- PithTrain 节省：PadV3 −18.34 ms（0 vs 272）、InplaceCopy_Slice −11.23 ms（184 vs 528）、ConcatD −6.45 ms（3 vs 131）、ZerosLike −6.20 ms、Matmul_Slice −3.28 ms、ForeachMulScalarV2 −2.50 ms、legacy CE（LogSoftmaxGrad/LogSoftmax/NLLLossGrad）约 −4.54 ms、Cast −1.72 ms、TensorMove −1.04 ms、StridedSlice −1.30 ms。
- 净结果：紧凑布局省下约 40 ms 的向量/pad/slice/concat/zeros 拷贝，抵消 ViewCopy 与 conv 拆分后，Computing 仍低 12.5 ms。**conv 拆 3 块**虽然比 FSDPTurbo 单次全宽 conv 多约 12.6 ms kernel 时间，但它是显存稳定性所必需（去掉拆分后 2 层重算出现 20 次 mapping failure、步时 3.8–8.9 s，见 §5）。
- 梯度缩放合并前：PithTrain 的两次 `_foreach_mul_`（`1/num_tokens` 与 `clip_coef`）共 1,548 次 InplaceMul + 774 次 InplaceMul_Cast = 14.28 ms。合并后的 2 层 profile（该窗口通信被 mapping failure 污染，但 kernel 计数与 kernel 时间可用）实测：InplaceMul **774 次、4.72 ms**，InplaceMul_Cast **0 次、0 ms**，直接减少 1,548 次启动、约 9.5 ms kernel 时间；同窗口任务数从 4 层的 20,729 降到 18,632/步（其中也包含少 2 层重算层的贡献）。

## 3. 调度开销

### 3.1 分阶段 host 计时（未 profile，rank 0 稳态中位，4 层）

| 阶段（ms） | PithTrain | FSDPTurbo | 说明 |
|---|---:|---:|---|
| data | 3.8 | 0.2 | PithTrain 每步从 CPU 构造/搬运 batch |
| forward（host 入队） | 148.8 | 136.7 | 两侧 host 都领先设备约 300 ms |
| loss 准备 | 0.4 | 0.2 | fused CE 在 forward 内计算 loss；FSDPTurbo 在返回后 |
| backward（host 入队） | 1,156.6 | 1,189.3 | PithTrain 多约 2,458 次启动，但设备计算更低 |
| allreduce totals | 1.4 | — | PithTrain 归一化前全局 token 计数 |
| scale_grads（旧） | 6.8 | — | 旧两步缩放的第一次；现合并进 clip |
| clip_grad_norm | 13.5 | 208.4 | **FSDPTurbo 这里含 `.item()` 与设备追平**；PithTrain 无同步 |
| optimizer_step | 62.4 | 36.0 | PithTrain 此处承受设备反压（见下） |
| zero_grad | 1.8 | 1.1 | 两侧同为 `set_to_none=True`、774 个 DTensor |
| scheduler | 0.2 | 0.4 | 可忽略 |
| sync_loss | — | 0.3 | |
| final_sync | 162.9 | — | PithTrain 在 step 末排空设备；FSDPTurbo 的等待在 clip |
| log / misc | ~2.6 | 6.3 | |
| gc（每 4 步；step 4 43.0、step 8 5.7） | 计入墙钟、不计入日志步时 | — | PithTrain `gc.disable()` 后显式周期回收 |
| total_host（含 gc 的 hook 统计） | 1,562.4（8 步平均约 +6 ms/步） | 1,581.2 | |

### 3.2 为什么 PithTrain 的 `optimizer_step` 看起来比 FSDPTurbo 多 26 ms

- 不是 zero_grad/scheduler：实测 PithTrain zero_grad 1.8 ms、scheduler 0.2 ms；FSDPTurbo 1.1 / 0.4 ms。
- 不是混合 DTensor/普通参数分组：Dory2 的 774 个参数全部是 DTensor（root 434 + 30 个 unit），FSDPTurbo 的 `_split_tensor_kinds` 对 Dory2 退化为一个 DTensor 组，与 PithTrain 单组等价。
- 不是 AdamW 内核不同：两侧都走 `torch.optim.AdamW` 的 foreach 路径，`ForeachAddcmulScalar/ForeachLerpScalar/ForeachSqrt` 等调用数一致；设备 AdamW 约 25.6 ms（PithTrain）vs 30 ms（FSDPTurbo）。
- 真正原因是**阶段边界**：FSDPTurbo 在 `clip_grad_norm` 内做 `.item()`（约 1,890 次 `_local_scalar_dense`/步），把约 200 ms 的设备追平算进 clip；随后 optimizer 开始时设备队列已空，host 只需 36 ms。PithTrain 全程无同步，optimizer 入队时设备队列里还有约 150–170 ms 的工作，host 被任务队列反压，同一段 AdamW 启动花 62 ms；这部分等待最终在 `final_sync` 中体现。两者总步时差异远小于 26 ms，不能用 optimizer 单段比较。
- 因此**不应**为对齐分段而在 PithTrain 裁剪处加同步：那会提前暴露 optimizer host 入队，可能制造设备空洞，步时不降反升。这也解释了 FSDPTurbo 的 Free（约 29 ms）高于 PithTrain（约 11 ms）。

### 3.3 其他调度结论

- FSDP 预取 1/1 在 PithTrain 无收益（1.614 vs 1.615 s）：FSDP2 已在独立 all-gather stream 上预取，host 领先设备约 300 ms；暴露的通信主要是 root 单元 all-gather（约 7 ms）与 root reduce-scatter。无需要移植 FSDPTurbo 的 hook_modules 预取列表。
- 根单元 reshard / 单元拆分 / force-sum 两边有效语义一致；root-only FSDP 6.27–8.05 s 不稳定，已弃用。
- 图模式/编译仍不可行：全模型 capture OOM（静态图 > 96 GB）、`npu_fusion_attention` 不可 capture（107025）、FSDP2 跨流 capture 报 107025、`npugraph_ex` 缺反向且 `fla_npu` 无 fake impl、`torchair` 缺 `decorator`、`jit_compile=True` 被设备拒绝。即使成功，设备侧非计算余量只有约 28 ms；host 入队已隐藏，预计收益 ≤1–2%。
- `torch.optim.AdamW(fused=True)` 在 NPU 上能跑但**慢约 35 ms/步**（1.655 vs 1.619 s，旧 4 层日志）；`NpuFusedAdamW` 不支持 BF16/DTensor；均不采用。

## 4. 内存开销与 PithTrain 如何降低峰值显存

### 4.1 显存容量与峰值对照

- 每卡 `torch.npu` 可用容量 **91.75 GiB**；日志的 `peak-gpu-memory` 是分配器 `max_memory_allocated`，不是“已保留”。

| 配置（2 卡，seq=4096） | 峰值（GiB） | 相对 FSDPTurbo | 稳态步时（s） | 稳定性 |
|---|---:|---:|---:|---|
| FSDPTurbo 终态（4 层，legacy CE） | 79.87 | — | 1.5886（卡 2,3） | 稳定 |
| PithTrain 4 层 `[30,32,35,37]` | **75.65** | **−4.22** | 1.561 | 稳定（多卡对） |
| PithTrain 3 层 `[32,35,37]`（默认） | **78.64** | **−1.23** | **1.529** | 卡 2,3 20 步 0 failure |
| PithTrain 2 层 `[35,37]` | 81.63 | +1.76 | 1.507（卡 4,5） | **卡 2,3 出现 19 次 mapping failure，~1.9 s/步** |
| PithTrain 1 层 `[37]` | 84.62 | +4.75 | — | **不可用：27 次 mapping failure，3.8–8.9 s/步** |

- 重算层数的显存-速度斜率：每减少 1 层重算，峰值约 +3.0 GiB，步时约 −21–32 ms（4→3 −25 ms，3→2 −29 ms，2→1 失败）。
- 分配器悬崖不在总显存上限，而在 **allocated ~84–85 GiB 时碎片化导致 20 MB 映射失败**（`expandable_segments`）；2 层 81.63 GiB 在卡 4,5 可通过，在卡 2,3 上同一代码却退化，说明它离悬崖只有约 1 GiB 余量。3 层 78.64 GiB 留出约 3 GiB 余量，20 步稳定，因此作为默认。

### 4.2 阶段显存与峰值的定量分解

4 层匹配 profile 的 `torch.npu.memory_allocated()`（GiB；PithTrain 侧旧 harness 保留了 logits 约 1.07 GiB，已在括号中校正）：

| 阶段/指标 | PithTrain 4 层（harness） | FSDPTurbo（harness） | 说明 |
|---|---:|---:|---|
| pre-loop（模型加载后，优化器前） | 3.834 | 3.834 | 两侧参数量/分片一致 |
| step 开始 data 标记 | 12.130 | 11.505 | 含优化器状态；PithTrain 高 0.625 GiB（未逐项拆分） |
| forward 结束 | 74.498（校正 −1.074 → **73.424**） | 75.872 | PithTrain 前向占用低 **2.45 GiB** |
| loss 结束 | 75.498（校正 → 74.424） | 75.872 | FSDPTurbo legacy CE 在 loss 前不变，峰值在 CE 内 |
| **step 峰值** | **76.646**（生产等效 **75.65**） | **79.871** | 总差 **−4.22 GiB** |
| backward 结束 | 19.630 | 19.004 | 激活释放后仅剩参数+梯度+优化器状态 |
| optimizer 结束 | 19.630 | 15.338 | FSDPTurbo 在 clip 后已释放梯度相关缓冲 |
| zero_grad / 步末 | 15.796 | 11.505 | PithTrain harness 的 step 级引用/GC 差异；生产下步前回到 12.13 |

峰值差的分解（4 层）：

1. **前向阶段占用 −2.45 GiB**：PithTrain 的紧凑 GDN/卷积布局避免/减少了 PadV3、Slice 拷贝、Concat、ZerosLike 等中间量（kernel 差分约 −40 ms），`cast_forward_inputs=False` 也避免额外输入转换；具体每项贡献未单独隔离，但总差由 `[mem] forward` 直接测得（PithTrain 73.424 vs FSDPTurbo 75.872 GiB）。
2. **Loss 阶段峰值增量 −1.78 GiB**：FSDPTurbo 的 legacy CE 把 4096×131072 logits 上采到 FP32（单份 2.147 GiB）并物化 LogSoftmax 等中间量，峰值从 forward 的 75.872 再升到 79.871（+4.00 GiB）；PithTrain 的融合 BF16 `npu_cross_entropy_loss` + mask 不需要 FP32 logits 副本，生产峰值相对 forward 只增加约 **2.22 GiB**（75.65 − 73.42）。CE 设备时间也从约 4.5 ms 降到约 2.2 ms。
3. 两者相加 = 2.45 + 1.78 = **4.23 GiB**，与实测 −4.22 GiB 一致。

- 步末 15.796 vs 11.505 的差不能解读为 PithTrain 静态显存多 4.29 GiB：profile harness 每步保留的引用与 Python 循环引用在 `gc.collect()` 后才释放；生产脚本下 PithTrain 每 4 步显式 gc（step 4 43 ms、step 8 5.7 ms），步前回到 12.13 GiB。两侧静态（pre-loop）均为 3.834 GiB。
- PithTrain 降低峰值的完整链条：`compact GDN/conv` 前向省约 2.45 GiB → 融合 BF16 CE 省约 1.78 GiB；合计把 4 层重算峰值从旧配置的分配器悬崖（79.87 GiB，legacy CE）降到 75.65 GiB，从而允许把重算从 5 层减到 4 层（旧基线 5 层 75.88 GiB/1.65 s），再在安全余量内减到 3 层（78.64 GiB/1.529 s）。2 层虽然还能在干净卡上运行，但余量不足，不作为默认。

## 5. PithTrain 是否还有优化空间

### 5.1 物理上限更新

- 现代码设备侧 Computing 约 1.53–1.54 s（占 Stage 98%+），非计算部分：Free 约 11 ms + 未掩盖通信约 16 ms + Preparing 约 3 ms ≈ 30 ms（约 2%）。即使全部消除，也最多再快约 2%，不可能达到 30%。
- GDN 家族仍约 0.70–0.73 s/步，MatMul 0.50 s，Vector 0.31–0.35 s，FA 0.016 s；GDN 唯一训练有效配置仍是 chunk64/BF16/K=V=128/L2 in kernel；原生 K=64,V=32 内核需重写 fwd+bwd，约数周。“吞吐 +30%”（步时 ≤1.22 s）至少需约 2.2× GDN（2× 约 1.26 s，还需约 40 ms 其它节省）；“步时降低 30%”（≤1.11 s）需约 3.6× GDN（详见旧报告 §4）。本轮所有框架层优化都没有改变该地板。

### 5.2 本轮已回收与剩余可回收项

| 项目 | 状态 | 实测/预期 | 结论 |
|---|---|---|---|
| 梯度归一化 + 裁剪合并为一次 foreach，标量按 BF16 组转换 | **已实施** | 实测 InplaceMul 1,548→774 次（10.73→4.72 ms）、InplaceMul_Cast 774→0（3.54→0 ms），共省约 9.5 ms kernel 时间与 1,548 次启动；端到端 1.515 → 1.507 s（2 层，卡 4,5） | 保留，用 `PITHTRAIN_FUSED_GRAD_CLIP=1` 在 NPU 配方开启；CUDA 默认路径不变 |
| 重算 4 → 3 层 | **已实施（默认）** | 1.561 → 1.529 s，峰值 +3.0 GiB（75.65→78.64） | 保留，卡 2,3 20 步稳定 |
| 重算 3 → 2 层 | 已测，**不设为默认** | 1.507 s，峰值 81.63 GiB；卡 4,5 20 步稳定，但卡 2,3 20 步 19 次 mapping failure | 仅专用干净卡可选用 `DORY2_RECOMPUTE_LAYERS=35,37` |
| 重算 2 → 1 层 | 已测，不可行 | 84.62 GiB，27 次 mapping failure，3.8–8.9 s | 拒绝 |
| 分块融合 CE（`PITHTRAIN_NPU_CE_CHUNK=512`） | 已测，负结果 | 与整块 loss/梯度逐位一致，但 1 层峰值反而 85.35 GiB、出现 28 次 mapping failure | 未保留（已回退） |
| 全宽单次 conv 替代 3 块拆分 | 已测，负结果 | 2 层 81.63 GiB 下出现 20 次 mapping failure、3.8–8.9 s；多 12.6 ms kernel 是稳定性成本 | 保留 3 块拆分 |
| 提高 gc 间隔到 8 | 测试被外部占用污染（卡 4 被 `atk` 占 13–29 GiB），不作为结论；且 2 层本身对余量敏感 | — | 保留 4；不追求更小 gc 频率 |
| 进一步用 Python float + `.Scalar` 融合（FSDPTurbo 方式） | 未采用 | 还可省约 5 ms 设备、774 次启动，但需 `.item()` 同步；会提前暴露 optimizer host 入队 | 风险大于收益，暂不做 |
| 剩余 ViewCopy +12.7 ms、conv 拆分 +12.6 ms、剩余 InplaceMul 约 5.4 ms | 未消除 | 若全部消除理论约 25–30 ms（约 2%） | 需自定义融合/内存安全全宽 conv；目前无低风险路径 |
| Fused AdamW / NpuFusedAdamW / 参数分组 | 已评估 | fused=True 慢约 35 ms；NpuFusedAdamW 不支持 BF16/DTensor；Dory2 全为 DTensor，分组无收益 | 拒绝 |
| 图模式 / 编译 | 已证伪 | 捕获失败/OOM/缺依赖；理论 ≤1–2% | 不排期 |
| 原生小尺寸 GDN 内核 | 未实施 | 2× GDN 约快 20.7%；3× 约 27.5%；步时 −30% 需约 3.6× | 唯一能改变量级的方向，需数周内核开发 |

**综合判断**：在保持现有算子与安全显存余量的前提下，PithTrain 剩余可争取的端到端收益约为 **20–40 ms（1.3%–2.6%）**，主要是 conv/ViewCopy/剩余缩放启动，且部分会触碰显存悬崖；本轮已把默认配方从 1.65 s 降到 1.53 s（较最初基线约 −7%），相对 FSDPTurbo 从慢 4% 变为快 3.75%。30% 必须依赖 GDN 内核级突破，框架层已接近可榨取上限。

## 6. 本轮实施与改动

1. `examples/pretrain_lm/dory2-4b-npu/script_fused.py`
   - 默认重算层从 `[30,32,35,37]` 改为 **`[32,35,37]`**（3 层），并更新 docstring 说明 3 层默认、2 层次优与 1 层悬崖。
   - 新增 `os.environ.setdefault("PITHTRAIN_FUSED_GRAD_CLIP", "1")`（在 `import pithtrain` 前）。
   - 保留 `DORY2_HOST_SCRATCH=1`、`PITHTRAIN_GC_INTERVAL=4`、BF16 reduce、融合 BF16 CE。
2. `examples/pretrain_lm/dory2-4b-npu/launch_fused.sh`
   - 默认 `DORY2_RECOMPUTE_LAYERS=32,35,37`、`PITHTRAIN_FUSED_GRAD_CLIP=1`。
3. `pithtrain/modules/optimizer.py`
   - `scale_grads_`：仅在 NPU 上把张量标量先转到该 group 的 dtype（BF16 group 不再产生 `InplaceMul_Cast`）；其它后端保持原语义。
   - `clip_grad_norm(..., scale=None)`：新增可选 `scale`，在无 host 同步的前提下把归一化与裁剪合并为一次 foreach 缩放；数学关系 `g ← g·s·min(1, M/||g·s||)`，`||g·s|| = s·||g||`；保留 clamp、NaN/Inf、无梯度早退等边界；返回缩放后的裁剪前范数。
4. `pithtrain/tasks/pretrain_lm.py`
   - `train_step` 在 `PITHTRAIN_FUSED_GRAD_CLIP=1` 时调用一次 `clip_grad_norm(..., scale=1.0/num_tokens)`；否则保持原两步路径，CUDA 默认行为完全不变。
   - `local_grads`/`scale_grads_` 仍保留给旧路径与其他调用者。
5. 本轮负结果已回退、未留在生产：分块 CE（`cross_entropy.py` 已恢复原状）、全宽 conv 开关（`dory2.py` 恢复为原来的 3 块 split，md5 与上一轮一致）、2 层默认（仅通过环境变量可选）。

## 7. 验证与未验证项

已验证：
- 最终默认 3 层：卡 2,3 20 步 0 次 mapping failure，峰值恒定 78.64 GiB，步时 1.528–1.539 s；卡 2,3 8 步配对 1.529 s vs FSDPTurbo 1.5886 s。
- 2 层：卡 4,5 8 步 + 20 步稳定（1.507 / 1.514–1.515 s，81.63 GiB）；卡 2,3 20 步 19 次 mapping failure（~1.9 s）——作为脆弱性证据保留。
- 4 层：75.65 GiB / 1.561 s；与 FSDPTurbo 4.22 GiB 峰值差、以及 -1.25% 步时差均由同窗口日志与 profile 支撑。
- 梯度缩放合并：与旧两步路径的 8 步 loss 差 0.0009–0.0022、grad-norm 差 ≤0.25（~1%），处于 BF16 归约/非确定性噪声量级；CPU bf16 合成测试最终梯度逐位一致（0/179,520 差异），NPU 端真实模型仅做短程对账，未做逐位断言。
- 融合 CE 分块原型：真实形状（4096×131072）loss 与梯度与整块路径逐位一致（diff 0），但显存更高、无收益，已回退。
- 完整 4B 前向与 FSDPTurbo 逐位一致、tiny 算子/模型 parity、`tests/test_import_layers.py`（2 passed）、CPU 独立 parity、`py_compile` 通过（本轮算子/模型文件未变，梯度与任务层改动已通过端到端 8/20 步）。

未验证 / 限制：
- **真实语料与收敛质量**：全部步时来自合成数据，两侧分布不同，loss 不可横向比较；3 层/2 层与融合梯度的长期收敛、下游质量未验证。
- **CUDA 回归**：本轮把新行为限定在 NPU 与显式环境开关后；CUDA 默认仍走原 `scale_grads_` + `clip_grad_norm` 两步路径，但仍建议在 GPU 节点复跑既有测试确认。
- **组合数值**：BF16 reduce、融合 CE、3 层重算、合并梯度缩放的长期数值影响仅 8–20 步短程检查；clip_grad_norm 合并后的最终梯度与旧路径在 NPU 上可能有 1 ULP 差异，未做逐元素长期 A/B。
- **2 层与更多卡**：2 层只在卡 4,5 通过、卡 2,3 失败；是否其他卡对可用未系统验证；3 层只在卡 2,3 20 步与卡 4,5 8 步验证；4 卡最新组合未测。
- **显存悬崖与外部占用**：本机为共享节点（测试期间卡 4 出现 `atk` 13–29 GiB、卡 6,7 出现 vLLM 约 74 GiB）；14:17 一次 2 层 20 步运行因外部 `atk` 占用卡 4 失败，属于污染证据，不计入算法结论。2 层在干净卡 2,3 上的 mapping failure 是真实稳定性风险。
- **gc 间隔**：`PITHTRAIN_GC_INTERVAL=8` 的测试被外部占用污染，无法下结论；默认保持 4；gc 运行在日志步时之外，实际墙钟比日志步时多约 3–6 ms/步，未完全消除。
- **profile 开销与单窗口**：设备 profile 有约 +7 ms（PithTrain）/+17 ms（FSDPTurbo）开销；匹配 profile 为每侧 2 个稳态步、单一窗口；2 层/3 层/4 层的不同卡对结果存在 5–10 ms 级波动，<5 ms 不作结论。
- **3 层设备 profile 未取得**：共享节点在 14:30 之后频繁被外部 `atk`（最高 66 GiB）与 vLLM（卡 6,7）占用；3 层 harness 尝试先遇 HCCL AICPU 瞬态异常（`RunAicpuIndOpThreadInit`，重试），后又因卡占用中止。本文设备侧计算/通信/Free 使用 4 层匹配 profile；3 层的步时/峰值来自生产日志（8 步配对与 20 步稳定），它相对 4 层仅少一层 GDN 重算（约 32 ms），未把 4 层 profile 的数字冒充成 3 层实测。

## 8. 复现命令

```bash
source /home/zh/cann/ascend-toolkit/set_env.sh
source /home/zh/cann/nnal/atb/set_env.sh
export PATH=/home/zh/npu215/bin:/usr/bin:/bin
export PYTHONPATH=/home/zh/npu_probe/pith-train-npu:/home/zh/pith_dory2_fused
export ASCEND_CUSTOM_OPP_PATH=/home/zh/pith_dory2_fused/fla_npu/opp/vendors/fla_npu_transformer:${ASCEND_CUSTOM_OPP_PATH:-}
export ASCEND_RT_VISIBLE_DEVICES=2,3
export HCCL_OP_EXPANSION_MODE=AIV HCCL_ALGO=ring TASK_QUEUE_ENABLE=1 MULTI_STREAM_MEMORY_REUSE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export DORY2_MODEL_DIR=/home/zh/dory2_work/hf/Dory2-4B-BF16 DORY2_SEQ=4096 DORY2_STEPS=8 DORY2_GB=2
cd /home/zh/npu_probe/pith-train-npu
flock -w 300 /tmp/dory2_perf.lock env ASCEND_RT_VISIBLE_DEVICES=2,3 \
  torchrun --standalone --nproc-per-node=2 examples/pretrain_lm/dory2-4b-npu/script_fused.py
```

- 3 层默认：不传 `DORY2_RECOMPUTE_LAYERS`（默认 `32,35,37`）；2 层实验：`DORY2_RECOMPUTE_LAYERS=35,37`（仅建议干净专用卡）；4 层对照：`DORY2_RECOMPUTE_LAYERS=30,32,35,37`。
- 关闭梯度缩放合并：`PITHTRAIN_FUSED_GRAD_CLIP=0`；关闭 scratch：`DORY2_HOST_SCRATCH=0`；关闭融合 CE：`PITHTRAIN_NPU_FUSED_CE=0`。
- FSDPTurbo 同卡对照：`CARDS=2,3 CONFIG=config_2p_final.yaml STEPS=8 bash /home/zh/pith_dory2_fused/run_fsdp_variant.sh`。
- profile 复现：`agent_profiler2` 下的 `run_pith_final.sh` / `run_fsdp2.sh`（旧 4 层快照）与最终 3 层快照；分析脚本 `analyze_profile.py`、`family_totals.py`、`diff_kernels.py`。

## 9. 证据索引

- 终态同卡日志：[final3_pith.log](</C:/code/pith-train/.npu-plan/dory2_fused_evidence/final3_pith.log>)、[final3_fsdp.log](</C:/code/pith-train/.npu-plan/dory2_fused_evidence/final3_fsdp.log>)（卡 2,3，14:24–14:26）。
- 2 层对照日志：[final2_pith.log](</C:/code/pith-train/.npu-plan/dory2_fused_evidence/final2_pith.log>)、[final2_fsdp.log](</C:/code/pith-train/.npu-plan/dory2_fused_evidence/final2_fsdp.log>)（卡 4,5）；20 步 3 层稳定性：[lead_recompute3_final_cards23_20step.log](</C:/code/pith-train/.npu-plan/dory2_fused_evidence/lead_recompute3_final_cards23_20step.log>)；2 层卡 2,3 失败证据：[pith2layer_cards23_plain20_mapping_fail.log](</C:/code/pith-train/.npu-plan/dory2_fused_evidence/pith2layer_cards23_plain20_mapping_fail.log>)、[pith2layer_cards23_hooked_mapping_fail.log](</C:/code/pith-train/.npu-plan/dory2_fused_evidence/pith2layer_cards23_hooked_mapping_fail.log>)（19 次 20 MB mapping failure，步时约 1.9 s）。
- 其他单变量负结果：[lead_recompute1_8step.log](</C:/code/pith-train/.npu-plan/dory2_fused_evidence/lead_recompute1_8step.log>)（1 层，27 次 mapping failure）、[lead_recompute2_fullsconv_8step.log](</C:/code/pith-train/.npu-plan/dory2_fused_evidence/lead_recompute2_fullsconv_8step.log>)（全宽 conv，20 次 mapping failure）、[lead_recompute2_gradcombine_8step.log](</C:/code/pith-train/.npu-plan/dory2_fused_evidence/lead_recompute2_gradcombine_8step.log>)（梯度缩放合并）、[lead_recompute2_20step.log](</C:/code/pith-train/.npu-plan/dory2_fused_evidence/lead_recompute2_20step.log>)（2 层旧路径 20 步，卡 4,5）、[lead_final_gc8_20step.log](</C:/code/pith-train/.npu-plan/dory2_fused_evidence/lead_final_gc8_20step.log>)（gc=8，受外部 `atk` 占用污染，不计结论）。
- 4 层匹配 profile 与日志：[fresh_logs](</C:/code/pith-train/.npu-plan/agents/profiler/fresh_logs>)、[fresh_REPORT2.md](</C:/code/pith-train/.npu-plan/agents/profiler/fresh_REPORT2.md>)（若本地不存在，见远端 `/home/zh/pith_dory2_fused/agent_profiler2/REPORT2.md`）。
- 调度/内存/优化设计：[fsdp_OPTIMIZATION_IDEAS.md](</C:/code/pith-train/.npu-plan/dory2_fused_evidence/agents/fsdp_OPTIMIZATION_IDEAS.md>)、[profiler_REPORT.md](</C:/code/pith-train/.npu-plan/dory2_fused_evidence/agents/profiler_REPORT.md>)、[REPORT4.md](</C:/code/pith-train/.npu-plan/agents/profiler/fresh3_REPORT4.md>)（3 层 profile 不可得的说明、2 层稳健性证据、融合梯度缩放 kernel 计数）。
- 前一轮 4 层阶段报告：[dory2-npu-performance-optimization-report.md](</C:/code/pith-train-npu/docs/dory2-npu-performance-optimization-report.md>)；30% 物理上限与 GDN 内核证据见该报告 §4。
