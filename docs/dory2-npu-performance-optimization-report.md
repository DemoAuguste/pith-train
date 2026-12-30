# Dory2.0-4B PithTrain NPU 2 卡性能优化与物理上限报告

> **迭代 I 最新（2026-12-29 15:45）**：已合入 OP1（gated-group RMSNorm 自定义 autograd）并改为 **0 层整层重算** 默认：卡 2,3 干净窗口 20 步 **1.470 s（生产 1.474 s）/ 77.30 GiB / 0 mapping failure**；相对 FSDPTurbo 终态 1.5886–1.5908 s / 79.87 GiB 快约 **7.2%–7.4%**、峰值低 **2.57 GiB**。详见 [dory2-npu-op1-zero-recompute-report.md](./dory2-npu-op1-zero-recompute-report.md)。本报告的 4 层阶段与 30% 物理上限（GDN 内核）分析仍有效；旧的 1.561 s/75.65 GiB 与本文件顶部 14:20 更新为历史阶段。

> **后续更新（2026-12-29 14:20）**：在融合 CE + BF16 归约把 4 层重算峰值降到 75.65 GiB 后，进一步实测了更少重算层与梯度缩放合并：3 层重算中位约 1.536 s / 78.64 GiB，2 层在干净的卡 4,5 上可达 1.507 s / 81.63 GiB（20 步无 mapping failure），但 1 层（84.62 GiB）已触及 91.75 GiB 可用显存的分配器悬崖；梯度归一化与裁剪合并为单次 NPU foreach 缩放，省约 8.9 ms 设备时间和 1,548 次启动。详细对比（计算/通信/未掩盖通信/Free、内存分解、调度开销与剩余优化空间）见 [dory2-npu-compute-comm-memory-scheduling-report.md](./dory2-npu-compute-comm-memory-scheduling-report.md)。本报告保留 4 层阶段的分析与 30% 物理上限证据。

> 环境：Ascend A5（Ascend 950），2 卡，`seq=4096`，micro-batch 1，global batch 2，BF16 主参数，4 个 recurrent loops，AdamW（`beta=(0.9, 0.95)`，`wd=0`，`lr=2e-5`），8 步，合成数据。PithTrain 使用 Zipf 合成 token，FSDPTurbo 使用固定均匀随机 token，两者 loss 不可横向比较。
>
> 结论先行：**在保持现有 GDN 内核的前提下，30% 目标不可达**。优化后 PithTrain 2 卡稳态中位 **1.561 s**、峰值 **75.65 GiB**；同一对卡（2,3）同一窗口的 FSDPTurbo 终态为 **1.5859 s**、**79.87 GiB**。PithTrain 快约 **1.6%**、峰值低 **4.22 GiB**，但距离“步时降低 30%”（≤1.11 s）或“吞吐提升 30%”（≤1.22 s）仍有数量级差距，差距全部在 GDN 内核的计算时间预算内。

## 1. 目标与口径

| 口径 | 定义 |
|---|---|
| 目标 | 用户要求“理论上 PithTrain 应优于 FSDPTurbo 30% 以上”；本报告同时按两种解释核对：步时降低 30%（≤1.11 s）与吞吐提升 30%（≤1.22 s） |
| 训练配置 | 2 卡、`seq=4096`、`mb=1`、`gb=2`、BF16 主参数与计算、4 loops、AdamW、8 步；第 1 步含编译/分配抖动，步时取第 2–8 步 |
| 指标 | 稳态步时取第 2–8 步中位数并保留全部原始值；峰值显存取日志 `peak-gpu-memory`（二进制 GiB）；吞吐按 `8192 / 步时` 折算 |
| 配对原则 | 最终对照使用同一对卡（2,3）、同一 `flock` 串行窗口；优化过程中的单变量对照注明卡对与时间窗 |
| 数据与对账 | 结论只引用本报告列出的日志与 profile 产物（见 §10）；单次运行、跨卡对差异按噪声处理，不把 <10 ms 差异当作确定收益 |

## 2. 最终同卡同窗口结果

窗口：2026-12-29 12:10–12:19（CST），卡 2,3，先跑 PithTrain 再跑 FSDPTurbo，均 8 步、无其他任务占用。

| 框架 / 配置 | 第 2–8 步步时（s） | 中位（s） | 均值（s） | 峰值（GiB） | 吞吐（tok/s） |
|---|---|---:|---:|---:|---:|
| **PithTrain 优化终态**（4 层重算 `[30,32,35,37]`、BF16 reduce、融合 BF16 CE、host 优化、scratch 复用、`gc_interval=4`） | 1.575, 1.561, 1.562, 1.561, 1.562, 1.561, 1.560 | **1.561** | 1.563 | **75.65** | **≈5,247** |
| **FSDPTurbo 终态**（同 4 层重算、prefetch 1/1、`reduce_dtype: null`、legacy CE） | 1.5956, 1.5958, 1.5982, 1.5818, 1.5829, 1.5849, 1.5859 | **1.5859** | 1.589 | **79.87** | **≈5,165** |

- PithTrain 比 FSDPTurbo 终态快 **1.57%**（`1.5859 → 1.561`，约 25 ms），吞吐高约 **1.6%**；峰值显存低 **4.22 GiB（−5.3%）**。
- 历史窗口复测同向：FSDPTurbo 终态在卡 1,2 为 1.587 s，在卡 2,3 为 1.5859 s；PithTrain 优化终态在卡 2,3 多次为 1.561 s。差异稳定在 1.6%–1.7% 量级。
- 与 FSDPTurbo 5 层重算（1.606 s）相比，PithTrain 终态快 **2.80%**。
- 优化前 PithTrain 旧基线为 5 层重算、FP32 梯度归约、FP32 CE、旧 host 实现：1.648–1.651 s、75.88 GiB；优化后步时下降约 **5.3%–5.5%**，但峰值因 4 层重算 + 融合 CE 反而略低。

## 3. 优化前为什么慢：根因与定量拆分

### 3.1 FSDP 配置差异（约 33–35 ms）

- PithTrain 原 `prepare` 设 `reduce_dtype=torch.float32`；FSDPTurbo 配置文件写 `reduce_dtype: null`，实测 `reduceScatter` kernel 为 19.9–20.4 ms/step，与 BF16 归约（PithTrain 20.7 ms）一致，而 PithTrain FP32 归约为 41.3 ms。
- 单变量实测（2 卡、seq=4096、5 层重算、6–8 步，`flock` 串行）：FP32 reduce 基线 1.648 s → BF16 reduce **1.613–1.616 s**（约 −33 ms）；`prefetch 1/1` 在 BF16 下 1.614 s（无额外收益），在 FP32 下 1.648 s（同样无收益）。
- BF16 归约下 `install_side_grads` 的遍历钩子只做 dtype 相等检查即返回，属于无操作；生产代码已改为仅当存在 FP32 reduce 组时才安装。
- 数值对账（6 步，同一数据与调度）：loss 最大绝对差 **0.0013**，grad-norm 最大差 **0.25/41 = 0.6%**；与 FSDPTurbo 自身 BF16 归约口径一致。

### 3.2 4 层重算的分配器悬崖与融合 CE（约 19 ms + 稳定性）

- PithTrain 原在 4 层重算 `[30,32,35,37]` 下峰值 79.87 GiB，反复触发 `expandable_segments: memory mapping failed ... 20971520 bytes`，步时退化到 2.2–7.8 s，不可用；被迫加第 5 层（28），每步多约 **19 ms**（4 个额外 GDN forward）。
- 根因之一是 legacy CE 把完整 logits 上采到 FP32 并物化大中间量：`LogSoftmax`、FP32 cast、`NLLLoss`/`LogSoftmaxGrad` 共约 5.8 ms 设备时间，并多占约 2.1 GiB。
- 实现 `torch_npu.npu_cross_entropy_loss` 融合 BF16 CE：`ignore_index=-100` 在 NPU 上传负值会设备异常，因此用安全目标 + `reduction="none"` + mask 归一化实现，支持 ignored 行零梯度。实测 loss 差 **0.035%**、梯度 cosine **0.999998**、ignored 行梯度为 0。
- 效果：峰值从 79.87 GiB 降至 **75.56 GiB**（约 −4.3 GiB），4 层重算稳定；CE 设备时间 5.8 → 2.2 ms。由此消除悬崖并省下第 5 层重算约 19 ms。

### 3.3 host / 模型封装开销（约 20–35 ms）

- PithTrain 原封装每步 2 万+ kernel 启动，cProfile 中可复现的 Python 热点包括：逐次 import / `warnings` 上下文、attention 与 conv 的 list/cat、重复 `repeat_interleave(...).contiguous()`、GDN 包装层多次 transpose/pad/slice、`cu_seqlens` tensor `.tolist()`。
- patch1（缓存 `fla_npu`/`torch_npu`、移除逐次 warnings、切换非弃用 `npu_causal_conv1d_fn`、单文档 attention/conv 快路径、缓存 attention mask、移除无谓 sanitize）：5 层重算下 1.648 → **1.638 s**（约 −10 ms），tiny 97 个参数梯度与 baseline 位精确，完整 4B 前向与 FSDPTurbo `max_abs=0`。
- patch2（GDN custom Function 改为紧凑 token-major 输入/输出，函数内部完成 BNSD+零填充，只物化输出最后 m 行；causal conv 拆 3 个投影块避免全宽 cat；`cu_seqlens` 传 host tuple）：单算子/模型/完整 4B 前向 parity 均通过（full 4B `max_abs=0`）；端到端相对 patch1 中位持平（1.638 s），作为结构性清理保留。
- 可选 `DORY2_HOST_SCRATCH=1`：复用零初始化的 GDN padding/layout scratch，跳过每步 memset。干净 2 卡实测 **1.584 → 1.561 s**（约 −23 ms），峰值仅 +0.07 GiB（75.58 → 75.65 GiB），8 步无 mapping failure；已设为 `script_fused.py` / `launch_fused.sh` 默认开启，`DORY2_HOST_SCRATCH=0` 可关闭。
- 额外修复：`dory2_causal_conv` 单段仍走 `torch.cat(parts)`，profile 中该 `Cat_TensorMove` 每步 72 次 / 3.95 ms（每步复制约 6.6 GB）；已改为单段直接返回。`pretrain_lm.py` 的每步 `gc.collect()` 增加 `PITHTRAIN_GC_INTERVAL`（默认 1，配方设 4），profile 中 gc 为 6.7–9.8 ms/step；端到端仍为 1.561 s，收益落在噪声内，按 host 侧减负保留。
- 未采纳：attention 原生 GQA（`npu_fusion_attention`/SDPA `enable_gqa`）前向位精确、每步约省 7 ms，但反向 `dk/dv` 最大差 0.0078/0.03125（BF16），与“与 FSDPTurbo 逐位一致”目标冲突，故不启用。

### 3.4 已证伪或不可用的方向

- **FSDP 预取**：`prefetch_fwd/bwd 1/1` 在 PithTrain 无收益（1.614 vs 1.615 s）。原因是 FSDP 已在独立的 `all_gather_stream` 上前向预取所有单元，host 领先设备约 300 ms；暴露的通信主要是 root 单元 all-gather（约 7 ms）与 root reduce-scatter，不在 hook 范围内。之前遇到的 AICPU/HCCL 失败是卡 1/共享机瞬态，重试成功，不是配置错误。
- **root-only FSDP**：步时 6.27–8.05 s 不稳定、峰值 79.28 GiB，弃用。
- **root reshard / 单元计划 / force-sum**：两边有效语义一致（root 不前向后 reshard；单元拆分相同；force-sum 等价）；root reshard True 只增加反向通信，未纳入。
- **图模式 / 编译**：`npu_fusion_attention` 不可 ACL graph capture；全模型 capture OOM；FSDP2 跨流 capture 报 107025（子流最后任务不是 event record）；`npugraph_ex` 缺反向且 `fla_npu` 无 fake impl；`torchair` 缺 `decorator`；`jit_compile=True` 被设备拒绝（只支持 `jit_compile=False`）。ACL graph 能捕获 HCCL 与 AdamW，但 AdamW 设备时间不变（15.36 ms），host 入队本已隐藏；全部非计算时间上限仅约 33 ms，图模式即使成功也不足以改变量级。
- **GDN 内核替代路径**：见 §4。

## 4. 物理上限：为什么 30% 达不到

### 4.1 算子预算

FSDPTurbo 终态设备 profile（2 卡，稳态，`torch_npu.profiler` PipeUtilization Level1，profile 有约 +25 ms 开销）：

| 分项 | ms/step |
|---|---:|
| GDN 家族（BwdFinalize 215.8、FwdPrepare 141.5、ChunkFwdH 122.0、BwdDhu 88.5、ChunkGdnBwdIntra 48.2、ChunkFwdO 47.0、ChunkCat、CausalConv 等） | ≈700（纯 GDN 算子口径约 662） |
| MatMulV3 | 501.5 |
| 向量/逐元素/搬运（Add、Mul、Transpose、Slice、Pad、Cast 等） | ≈337–351 |
| FlashAttention（fwd+grad） | ≈16 |
| 计算合计（Computing） | 1,553.8 |
| 暴露通信（non-overlapped） | 15.8 |
| 其他（Free/Preparing；含 profiler 开销，未 profiling 时更小） | ≈42 |
| 设备 Stage | 1,611.5 |

PithTrain 优化终态的设备 profile：Stage 1,599.5 ms，Computing 1,566.0 ms（97.9%），暴露通信 16.3 ms，Free 17.3 ms，任务数 20,885（FSDPTurbo 18,271）；GDN 内核家族与 FSDPTurbo 一致到 0.1–0.5 ms。未做 profile 的同卡对照步时 1.561 s 与 1.586 s，进一步说明计算占比 >97%。

- 去掉全部暴露通信与空洞的理论下限：约 1.54–1.57 s，相对 FSDPTurbo 最多约 **1%–2%**。
- 30% 目标：步时降低 30% 需从约 1.56 s 砍掉 **约 450–480 ms** 计算；吞吐提升 30%（步时 ≤1.22 s）也需砍掉 **约 340–370 ms**。当前全部非计算开销加总仅约 33 ms，host/FSDP/图模式不可能提供该量级。

### 4.2 GDN 内核事实（kernel-opt 单变量实测）

在 Dory2 精确几何（B=1，T=12288=3×4096，Hk=8，Hv=96，K=V=128，BF16，BNSD，L2 in kernel）上，`fla_npu` 唯一训练有效配置为 **chunk_size=64、BF16、K=V=128、L2 in kernel**：

- 单次 fwd 3.73 ms、bwd 7.57 ms、fwd+bwd **11.30 ms**；每步 56 次 GDN 调用（23 个 linear-attention 层中 11 个在 24 层 recurrent block 内 ×4 loops）→ **0.633 s/step**，与 profile 的 GDN 0.662 s 吻合。
- `chunk32/128/256`：反向仅支持 64（aclnn 源码硬检查 `chunkSize != CHUNK_64` 直接拒绝）；chunk32 fwd 仅在原始 beta logits 下有推理版，无 bwd；chunk128 无 bwd。`chunk16`、L2-on 的 chunk128 前向报 `qHatOut ... reserved`。
- `use_exp2=True`：总时间 +1.1%（11.42 ms），更慢；数值与 base 一致到 4e-5/3e-4。
- external-L2（L2 关闭，外部归一化）：kernel 本体 −2.2%（11.06 ms），但需额外 FP32 normalize/div/cast 前反向 kernel，净收益约 0 或更差，且破坏 `q_hat` 保存语义。
- 原生小尺寸（K=64、V=32）被 fwd 以训练输出（L2/hat/extended outputs）拒绝；`torch_npu` 内置 `npu_chunk_gated_delta_rule` 为推理算子且约束 `Nk<=64, Nv<=64, Dk=Dv=128`，Dory2 的 Hv=96、虚拟 T=12288 不满足且无反向；没有 Triton/MindSpeed GDN 实现。现有 `fla_npu` 的 `_stable.py` 与 `/opt/c00999747` 源码 build 字节一致；26.11.0 wheel API 相同但速度未验证。
- 自定义 AscendC/CATLASS 小尺寸 GDN fwd+bwd 是唯一能大幅削减 GDN 0.66 s 的路径；参考同机 inference-only 自定义 GDN 仅约 1.7–2.4× 原生，训练前反向含 L2、GVA、beta 梯度，需数周开发与高精度/收敛验证，本轮无法交付。

### 4.3 达到 30% 的条件测算

以 FSDPTurbo 终态 1.586 s、GDN 0.662 s 为基准（假设其他项不变）：

| 场景 | 预计步时 | 相对 FSDPTurbo 速度 |
|---|---:|---:|
| GDN 2×（0.662 → 0.331 s） | ≈1.26 s | 快约 20.7%（吞吐 1.26×） |
| GDN 3×（→0.221 s） | ≈1.15 s | 快约 27.5%（吞吐 1.38×） |
| GDN 3.6×（→0.184 s） | ≈1.11 s | 步时降低 30%（吞吐 1.43×） |
| 2× GDN + 去掉 4 个重算层（约 −76 ms，且需解决显存） | ≈1.18 s | 快约 25.5%（仍不到 30%） |
| 3× GDN + 去掉 4 个重算层 | ≈1.07 s | 快约 32%（但去掉重算与显存需另行验证） |

因此：**“吞吐 +30%”至少需要约 2× GDN 再叠加约 40 ms 的其他节省（或 ~2.2× GDN）；“步时 −30%”需要约 3.6× GDN，或 3× GDN 加消除重算/向量搬运。** 这些都在 GDN 内核与显存策略范围内，host 调度、FSDP 配置、图模式均已证明不够。

## 5. 优化实施规划与执行记录

并行工作流（均为隔离 worktree / 只读副本，共享 `flock` 串行卡时）：

1. **根因与内核审计**：审计 PithTrain/FSDPTurbo 的 CUDA/NCCL 绑定、Ascend 能力、GDN 内核可选路径；产出内核事实与预算。
2. **FSDP 对照**：核对单元拆分、root reshard、prefetch、force-sum、归约 dtype；单变量实测。
3. **host/模型封装**：cProfile 定位 Python 热点，patch1/patch2，tiny 与完整 4B parity；可选 scratch。
4. **profiler**：对两侧做同 phase 计时与设备 profile；逐算子差分；确认 final_sync 是设备追平而非 PithTrain 缺陷。
5. **内核优化探索**：GDN chunk/exp2/external-L2/native 维度/替代库；给出不可行证据。
6. **图模式探索**：全模型/FSDP 子图/ACL graph/`torch.compile` 可行性；给出阻断与上限。

单变量结果（2 卡，seq=4096，第 2–8 步中位；除注明外为 5 层重算）：

| 步骤 | 配置 | 中位步时（s） | 峰值（GiB） | 结论 |
|---|---|---:|---:|---|
| 旧基线 | 5 层、FP32 reduce、legacy CE、旧 host | 1.648–1.651 | 75.88 | 起点 |
| FSDP 归约 | 5 层、BF16 reduce | 1.613–1.616 | 75.88 | −33 ms，保留 |
| 融合 CE + 4 层 | BF16 reduce、融合 CE、4 层 `[30,32,35,37]` | 1.588 | 75.56 | 消除悬崖，−约 19 ms，保留 |
| host patch2 | 上项 + patch1+patch2，scratch=0 | 1.584 | 75.58 | 小幅/结构收益，保留 |
| scratch 复用 | 上项 + `DORY2_HOST_SCRATCH=1` | 1.561 | 75.65 | −约 23 ms，设默认开启 |
| 单段 cat + gc 间隔 | 上项 + 单段直接返回 + `PITHTRAIN_GC_INTERVAL=4` | 1.561 | 75.65 | 消除 3.95 ms Cat kernel 与部分 gc host 时间，端到端在噪声内 |

## 6. 最终改动文件

- `pithtrain/operators/dory2_fused.py`：GDN 紧凑 token-major 输入/输出与内部 BNSD/零填充；conv 拆分块；缓存 `fla_npu`/`torch_npu`；非弃用 `npu_causal_conv1d_fn`；单文档快路径；单段 conv 不再 `torch.cat`；可选 scratch 复用（env `DORY2_HOST_SCRATCH`）。
- `pithtrain/models/dory2.py`：attention/conv 单文档快路径；`cu_seqlens` host tuple 传递；conv 3 投影块调用；移除无谓布局复制。
- `pithtrain/operators/cross_entropy.py`：NPU BF16 融合 CE（`npu_cross_entropy_loss`，安全目标 + mask 支持 `ignore_index=-100`），env `PITHTRAIN_NPU_FUSED_CE` 默认开启。
- `pithtrain/modules/training.py`：BF16 归约支持；仅 FP32 reduce 组安装 side-grad hooks；Dory2 BF16 主参数分支。
- `pithtrain/tasks/pretrain_lm.py`：`PITHTRAIN_GC_INTERVAL` 周期控制（默认 1，配方 4）。
- `examples/pretrain_lm/dory2-4b-npu/script_fused.py`：默认重算 `[30,32,35,37]`、默认 `DORY2_REDUCE_DTYPE=bf16`、默认 `DORY2_HOST_SCRATCH=1`、`PITHTRAIN_GC_INTERVAL=4`（在 `import pithtrain` 前设置）。
- `examples/pretrain_lm/dory2-4b-npu/launch_fused.sh`：同步上述默认值。

## 7. 验证与未验证项

已验证：
- CPU 独立参考 parity：`tests/npu/tiny_dory2/ref_parity.py` PASSED。
- 单卡 NPU 融合算子 parity（patch2 + scratch + 单段 cat）：`test_fused_ops.py` PASSED（GDN out max_abs 6.1e-5、cos 0.999991；conv max_abs 2.44e-4；RMSNorm 在 BF16 容差内）。
- tiny 融合模型 parity：`test_fused_model.py` PASSED（logits max_abs 0.004036、cos 0.999992；97 参数梯度范数比 1.00022）；patch1/patch2 与旧实现 97 参数 bit-exact。
- 完整 4B checkpoint 前向 vs FSDPTurbo：`max_abs=0`、`mean_abs=0`、`cosine=1.0`、top-1 一致率 1.0（scratch on/off 均通过）。
- 2 卡 seq=4096 8 步终态：1.561 s / 75.65 GiB，无 mapping failure、无 Traceback。
- `py_compile`、`tests/test_import_layers.py`（2 passed）、CPU parity 通过。
- BF16 reduce 与融合 CE 的短程数值对账（见 §3.1、§3.2）。

未验证 / 限制：
- **真实语料与收敛质量**：两侧都是 synthetic token（且分布不同），loss 不可横向比较；长程训练稳定性、下游质量未测。
- **BF16 归约与融合 CE 的长期数值影响**：仅 6–8 步短程对账（loss 最大差 0.0013、0.035% 量级），未做长程收敛/多 seed。
- **4 卡最新组合**：最新 4 层/融合 CE/BF16 reduce/scratch 组合未在 4 卡复测；旧 4 卡 5 层基线为 1.630 s / 70.13 GiB（PithTrain）vs 1.602 s / 71.13 GiB（FSDPTurbo）。
- **CUDA 回归**：本机无 GPU；Dory2 融合分支仅在 NPU + BF16/FP16 + `fla_npu` 可用时进入；合并前需在 GPU 节点跑既有测试。
- **scratch 复用**：仅在单模型、单进程、当前 2 卡训练流验证；多流/多模型/并发复用未验证；默认开启，可用 `DORY2_HOST_SCRATCH=0` 回退。
- **`PITHTRAIN_GC_INTERVAL=4`**：内存长程累积未做 100+ 步验证；若出现峰值爬升可设回 1。
- **未逐项隔离**：`install_side_grads` 跳过、单段 cat 修复、gc 间隔的独立端到端收益未做重复统计；profiler 单次 profile 有约 +10 ms（PithTrain）/ +25 ms（FSDPTurbo）开销，步时以未 profiling 日志为准。
- **共享机波动**：单次运行、单卡对，第 2 步偶有抖动；结论按稳态中位数，不构成绝对性能承诺。
- **30% 目标**：未达成；仅在全量 GDN 内核重写后才有现实可能（见 §4.3）。

## 8. 复现命令

环境（远程 Ascend 节点）：

```bash
source /home/zh/cann/ascend-toolkit/set_env.sh
source /home/zh/cann/nnal/atb/set_env.sh
export PATH=/home/zh/npu215/bin:/usr/bin:/bin
export PYTHONPATH=/home/zh/npu_probe/pith-train-npu:/home/zh/pith_dory2_fused
export ASCEND_CUSTOM_OPP_PATH=/home/zh/pith_dory2_fused/fla_npu/opp/vendors/fla_npu_transformer:${ASCEND_CUSTOM_OPP_PATH:-}
export ASCEND_RT_VISIBLE_DEVICES=2,3
export HCCL_OP_EXPANSION_MODE=AIV HCCL_ALGO=ring TASK_QUEUE_ENABLE=1 MULTI_STREAM_MEMORY_REUSE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export DORY2_MODEL_DIR=/home/zh/dory2_work/hf/Dory2-4B-BF16
export DORY2_SEQ=4096 DORY2_STEPS=8 DORY2_GB=2
```

PithTrain 终态（默认值已含 4 层重算、BF16 reduce、scratch=1、gc=4）：

```bash
cd /home/zh/npu_probe/pith-train-npu
flock -w 240 /tmp/dory2_perf.lock env ASCEND_RT_VISIBLE_DEVICES=2,3 \
  torchrun --standalone --nproc-per-node=2 examples/pretrain_lm/dory2-4b-npu/script_fused.py
```

FSDPTurbo 同卡对照（只读副本）：

```bash
export PYTHONPATH=/home/zh/pith_dory2_fused/FSDPTurbo-ultra:/home/zh/pith_dory2_fused
cd /home/zh/pith_dory2_fused/FSDPTurbo-ultra/examples/nvidia_dory2
flock -w 240 /tmp/dory2_perf.lock env ASCEND_RT_VISIBLE_DEVICES=2,3 \
  torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29915 \
  train.py --config config_2p_final.yaml --synthetic-data --max-steps 8 --fsdp-sum
```

数值自检：

```bash
python tests/npu/tiny_dory2/test_fused_ops.py
python tests/npu/tiny_dory2/test_fused_model.py
python tests/npu/dory2_fused_full_parity.py
python -m pytest tests/test_import_layers.py -q
```

## 9. 若要继续冲 30%：下一阶段内核计划（未实施）

1. **冻结接口与验收口径**：目标内核在 Dory2 几何（Hk=8，Hv=96，K=64，V=32，chunk=64，BF16，L2 in kernel，packed varlen）上实现 fwd+bwd，单次 ≤5.7 ms（2×）、≤3.1 ms（约 3.6×）；先以单卡微基准、再 tiny 全模型、再完整 4B 前向/梯度、最后 2 卡 8 步逐级 gate。
2. **实现路径**：在独立 `fla_npu` fork 写 AscendC/CATLASS 三阶段 chunked GDN（fwd 的 ChunkFwdH/ChunkFwdO/Prepare、bwd 的 BwdDhu/BwdIntra/BwdFinalize 合并为少 kernel），保留 GVA 映射、q_hat/k_hat 或反向重算、beta/decay 输入约定；不 vendor 进 PithTrain。
3. **同时争取重算层数下降**：原生维度缩小状态/中间量后，评估把 4 个重算层减为 2–3 个（每层约 19 ms）乃至 0，但必须通过显存悬崖与 mapping failure 检验。
4. **预算与风险**：约数周开发；高风险在 chunked GDN 反向的 L2/状态精度与 A5 内存层级；若 2× 达不到，则 30% 不立项。先做 fwd+bwd 微基准，2 轮无显著收益即停。

## 10. 证据索引

- 最终日志：`/tmp/pair_pith_final2.log`、`/tmp/pair_fsdp_final.log`（同卡 2,3，12:10–12:19）。
- 历史对照：`/tmp/final_pith_scratch_8step.log`（1.561 s）、`/tmp/final_pith_8step.log`（scratch=0，1.584 s）、`/tmp/fsdp_final_cards12.log`（1.587 s）、`/tmp/fsdp_rec5_cards12.log`（1.606 s）、`/tmp/lead_prod_fusedce_rec4_bf16_8step.log`（1.588 s）。
- 本地证据目录：`.npu-plan/dory2_fused_evidence/`（日志镜像）、`.npu-plan/agents/`（`web-research/`、`fsdp/FINDINGS.md`、`kernel-opt/logs_quick.txt`、`graph-opt/SUMMARY.md`、`model-host/`、`profiler/REPORT.md`、`lead/observed/`）。
- 远端 profile：`/home/zh/pith_dory2_fused/agent_profiler/profiles/` 与 `agent_profiler/logs/`；分析脚本与 JSON 见 `.npu-plan/agents/profiler/`。
- 模型/算子验证日志：`/tmp/final_ops.log`、`/tmp/final_model.log`、`.npu-plan/agents/lead/observed/model_logs/`。
