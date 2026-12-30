# Dory2-4B PithTrain / FSDPTurbo 逐组件最小值差距表与长期优化路线图

> 长期目标（2026-12-29 起）：以 2 卡、`seq=4096`、4 loops、BF16 为基线，逐阶段/逐算子对比 FSDPTurbo，吸收其更快项，使 PithTrain 达到或优于两框架逐项较优值，并借助 CommMentor 的显存/流水/Roofline 方法探索算法、kernel 封装、调度与内存优化，最大化硬件利用率；所有结论需有同卡配对、数值与显存稳定性证据。后续扩展到 4/8 卡与并行/流水排布。

> **迭代 I 更新（2026-12-29 15:45，16:35 补 4/8 卡与 conv-pre）**：已实现并合入 **OP1（gated-group RMSNorm 自定义 autograd，反向重算 FP32 中间量）**，并验证 **0 层整层重算 + OP1** 在卡 2,3 干净窗口 20 步稳定：**1.470 s（生产复测 1.474 s）/ 77.30 GiB / 0 mapping failure**；相对 3 层默认 1.529 s/78.64 GiB 快约 3.6%–3.9%、峰值低 1.34 GiB；相对 FSDPTurbo 终态 1.5886–1.5908 s/79.87 GiB 快约 **7.2%–7.4%**、峰值低 2.57 GiB。**4 卡 0L+OP1 20 步：1.455 s / 71.32 GiB / 11,263 tok/s / 0 failure（吞吐 2.03×）**；**8 卡 0L+OP1 8 步：1.445 s / 68.35 GiB / 22,680 tok/s / 0 failure（吞吐 4.08×）**；可选 conv-pre 与 0L+OP1 组合：72.48 GiB / 约 1.475 s。详见 [dory2-npu-op1-zero-recompute-report.md](./dory2-npu-op1-zero-recompute-report.md)。本文件 §1 的 3 层数据保留为迭代前基线；当前默认已改为 0 层 + OP1。

## 1. 当前实测基线（2026-12-29 14:24–14:26，卡 2,3，同窗口配对）

| 配置 | 稳态步时（s） | 峰值（GiB） | 吞吐（tok/s） | 稳定性 |
|---|---:|---:|---:|---|
| FSDPTurbo 终态（4 层，legacy CE） | 1.5886 | 79.87 | ≈5,157 | 稳定 |
| PithTrain 4 层 + 融合梯度缩放 | 1.561（4 层旧窗口） | 75.65 | ≈5,247 | 稳定 |
| PithTrain 3 层 `[32,35,37]`（迭代 I 前默认） | **1.529** | **78.64** | **≈5,358** | 卡 2,3 20 步 0 map failure |
| PithTrain 2 层 `[35,37]` | 1.507（卡 4,5） | 81.63 | ≈5,436 | 卡 2,3 20 步 19 次 20MB map failure，~1.9 s/步 |
| PithTrain 1 层 `[37]` | — | 84.62 | — | 27 次 map failure，不可用 |
| PithTrain 3 层 + OP1 | 1.535 | 70.57 | ≈5,337 | 卡 2,3 8 步 0 failure |
| PithTrain 2 层 + OP1 | 1.515 | 72.81 | ≈5,407 | 卡 2,3 8 步 0 failure |
| PithTrain 1 层 + OP1 | 1.494 | 75.05 | ≈5,481 | 卡 2,3 20 步 0 failure |
| **PithTrain 0 层 + OP1（当前默认）** | **1.470**（生产 1.474） | **77.30** | **≈5,558** | **卡 2,3 20 步 0 failure** |

- 每卡可用 HBM：**91.75 GiB**（`total_memory=98515812352`）。分配器碎片化悬崖位于 allocated 约 84–85 GiB；2 层 81.63 GiB 仅剩约 10.1 GiB 余量，卡 2,3 上出现 20 MB mapping failure；3 层 78.64 GiB 余量约 13.1 GiB，稳定。
- 4 层公平对照：PithTrain 1.561 s vs FSDPTurbo 1.581 s（同窗口卡 4,5），Pith 快 1.25%，峰值低 4.22 GiB；该 4.22 GiB = 前向阶段占用低 2.45 GiB + loss 峰值增量低 1.78 GiB（融合 BF16 CE 避免 FP32 logits 2.147 GiB 及 LogSoftmax 中间量）。
- 融合梯度缩放实测（2 层 profile 的 kernel 计数可用）：InplaceMul 1,548→774 次（10.73→4.72 ms），InplaceMul_Cast 774→0（3.54→0 ms），约省 9.5 ms kernel 时间与 1,548 次启动；端到端 2 层 1.515→1.507 s。

## 2. 逐组件对比：FSDPTurbo 更快的项与 PithTrain 更快的项

数据来自 4 层匹配设备 profile（13:58–14:02，卡 4,5；梯度缩放合并之前；见 `.npu-plan/agents/profiler/fresh_logs`）：

| 组件（ms/步） | PithTrain 4 层 | FSDPTurbo 终态 | 谁更快 | 备注 |
|---|---:|---:|---|---|
| Device Stage | 1,568.12 | 1,597.97 | Pith −29.85 | profile 开销 Pith ≈+6、FSDP ≈+17 |
| Computing | 1,540.68 | 1,553.22 | **Pith −12.54** | Pith 纯计算已更低 |
| 通信未掩盖 | 16.18 | 15.89 | FSDP −0.29 | 噪声级；预取 1/1 无收益 |
| 通信已掩盖 | 22.16 | 22.87 | Pith −0.71 | |
| 通信总 | 38.34 | 38.76 | Pith −0.42 | |
| Free | 11.26 | 28.87 | Pith −17.61 | FSDP Free 在 clip/optimizer 区域 |
| Preparing | 2.57 | 3.03 | Pith −0.46 | |
| 任务数/步 | 20,729 | 18,271 | **FSDP −2,458** | Pith 启动更多小 kernel |
| Forward host | 148.8 | 136.7 | **FSDP −12.1** | Pith 前向 Python/入队更多 |
| Backward host | 1,156.6 | 1,189.3 | Pith −32.7 | Pith 反向 host 更少 |
| Clip host | 13.5 | 208.4 | Pith（不同阶段边界） | FSDP clip 含同步/追平与 ~1,890 次 `_local_scalar_dense` |
| Optimizer host | 62.4 | 36.0 | 表面 FSDP −26.4 | Pith 此处受设备反压；总步时 Pith 更快；不要加同步 |
| Total host | 1,562.4（+gc 摊销） | 1,581.2 | Pith | |

### 2.1 FSDPTurbo 更快的 kernel（4 层 profile；正值 = Pith 更慢）

| kernel（ms/步） | PithTrain | FSDPTurbo | Pith 多出 | 说明 |
|---|---:|---:|---:|---|
| CausalConv1dBwd | 31.07（168 调用） | 20.78（56） | +10.29 | Pith 拆 3 投影块，每层多 2 次反向 |
| CausalConv1d | 7.61（216） | 5.27（72） | +2.33 | 拆分前向也多 2 次 |
| ViewCopy | 22.64（472） | 9.90（256） | +12.74 | GDN 布局/填充/输出 copy 的差异 |
| InplaceMul/Cast（合并前） | 10.73+3.54 | 0 | +14.27 | 已由融合梯度缩放降至 4.72 ms、Cast 0（仍 774 次 vs FSDP 34 次） |
| Transpose | 18.56（938） | 16.69（738） | +1.86 | 多 200 次转置 |
| AsStrided | 1.45（112） | 0 | +1.45 | Pith 独有 strided 视图 |
| ForeachCopy | 6.53（40） | 4.38（40） | +2.15 | 同调用数、Pith 更慢 |

FSDPTurbo 多出的项：ConcatD 6.45 ms（131 调用，`mixed = cat(v,k,q)`）与 PadV3 18.34 ms（272 调用）；PithTrain 用 3 块 conv 省掉全宽 cat 和大部分 pad，用 strided copy 写入零填充 scratch，因此换来 PadV3 −18.34、Slice −11.23、ZerosLike −6.20、Matmul_Slice −3.28、ConcatD −6.45 等收益。**净 conv+cat**：FSDPTurbo 20.78+5.27+6.46 = 32.51 ms，PithTrain 31.07+7.61 = 38.68 ms，FSDPTurbo 净快约 **6.17 ms**。因此全宽单次 conv 是值得在 3 层（78.64 GiB）安全余量下重测的候选；2 层 81.63 GiB 下曾失败（20 次 mapping failure）。

纯 GDN 内核（BwdFinalize 216、FwdPrepare 141.5、ChunkFwdH 122、BwdDhu 88.4、BwdIntra 48、ChunkFwdO 47）两侧完全相同，约 662.9 ms；GDN 族 726.7 vs 715.1 的差主要是 conv 拆分/ChunkCat。**GDN 本身没有框架级差距，只有内核级算法空间。**

### 2.2 逐组件“min envelope”与可实现目标

若只对 4 层 profile 的**已测组件**取小：

- `min(Computing)=1540.68`（Pith）、`min(CommNotOverlapped)=15.89`（FSDP）、`min(Free)=11.26`（Pith）→ 理想 Stage ≈ 1,567.8 ms，仅比 Pith 当前 1,568.1 低 0.3 ms；说明 **Pith 在计算/通信/Free 的宏观分项上已基本位于两框架包络线上**。
- 真正能低于包络线的空间来自：
  1. **减少重算层**：3→2 层 −约 22 ms（1.529→1.507）；2→1 −约 22–25 ms；4→3 −约 32 ms。受显存悬崖限制；需要把峰值再降 2–3 GiB 让 2 层在卡 2,3 稳健，或降 5–6 GiB 让 1 层可行。
  2. **吸收 FSDPTurbo 更快的 kernel**：全宽 conv 净约 −6 ms（若 3 层稳定）；ViewCopy/Transpose/AsStrided/ForeachCopy 合计约 +18 ms 的 Pith 额外项，但其中部分与省下的 PadV3/Slice/Zeros/ConcatD 绑定，需逐项微基准验证，不能盲目回退。
  3. **任务数/启动与 forward host**：Pith 多 2,458 次启动、forward host 多 12 ms；降低 conv/布局/循环条件/小算子启动可改善 host 余量，但当前 host 领先设备，直接步时收益有限。
  4. **内核/算法级**：GDN 纯 663 ms、MatMul 501 ms、Vector 314–338 ms、FA 16 ms；原生小尺寸 GDN（K=64,V=32 替代 128 padding）或融合/并发才能带来 100 ms+ 量级。
5. **并行/流水**：4/8 卡通过 FSDP 分片释放静态显存，可能允许去掉重算并提高吞吐；PP/CP 对 24 层共享 recurrent block×4 的收益需用 CommMentor 建模，不先验假定。

初步综合目标：**本轮（1–2 天级）争取 2 层稳健 + 全宽 conv + 部分布局优化，稳健步时约 1.49–1.51 s；中期 1 层/0 层重算或内核封装优化约 1.46–1.48 s；长期原生 GDN 内核目标 1.1–1.3 s（20–30%）**。所有数值为可行性目标，不是实测承诺。

### 2.3 4 卡与显存/排布的先行探测

- 2026-12-29 14:49–14:53 尝试 4 卡 PithTrain 0 层重算（`DORY2_GB=4`、卡 1,2,3,5 与 0,1,2,3 两种组合）三次，均在 step 1 的 `HcclAllGather` 因 AICPU `RunAicpuIndOpThreadInit`（retCode 0x2a，transient）失败；无 mapping failure、无完成步。4 卡数据暂记 **UNVERIFIED / 环境阻塞**，不据此判断 0 重算是否 OOM；后续在安静节点复测，并用 CommMentor 账本先做可行性预筛。
- 4 卡 FSDP 分片主要降低参数/梯度/优化器状态的每卡占用，**不降低每卡激活占用**（dp=4 时每卡仍是 1 个 4096 token 样本）；是否允许去掉重算取决于静态显存节省与峰值的精确关系。PP/CP 对 looped Dory2 需要单独建模与适配，不作为当前默认路线。
- 待验证的 FSDP 显存/调度旋钮：root `reshard_after_forward=True`（当前 False；在输出层/loss 阶段释放 root 未分片参数，反向多一次 root all-gather，代价约数 ms）与将 root recurrent 单元拆成分组单元（如 2×12、4×6 层，减少未分片参数常驻）。已分别交给 `fsdp` 与 `commmentor-model` 工作流做隔离 A/B。
- CE 反向的 BF16 logits 梯度张量约 1.07 GiB（2 层峰值 81.63 − forward 80.48 ≈ 1.15 GiB），若能像 CUDA `CrossEntropy.backward` 一样原地覆盖 logits 再作为梯度返回，可能直接省约 1.07 GiB；已交给 `ce-memory` 验证。

### 2.4 CommMentor Roofline / 显存模型首轮结果（离线，待实测确认）

> 来源：`.npu-plan/agents/roofline-parallel/REPORT.md`、`summary.md`、`analysis.json`、`model.py`；口径：23 GDP / 6 full attention / 23 MLP 物理层，4 loops 展开 visit 为 GDP 56、FA 15、MLP 53；`F_train=49.781 GFLOP/token`（不含重算），2 卡 8192 token/步 = 407.8 TFLOP/step。

- **MFU**：3 层 1.529 s → `MFU_meas=31.21%`、`HFU=32.05%`；4 层 1.561 s → 30.57%/31.67%；FSDPTurbo 4 层 1.5886 s → 30.04%/31.12%。算术峰值地板约 0.477 s；4 层 Stage 1,568 ms 的拆分中，MatMul 已约达实测 GEMM 峰值 95.5%，GDN 按矩阵 FLOPs 仅约 0.73%（即使按 128×128 padding 也只有 5.86%），GDN+vector 占“超出算术地板”部分的约 94%。
- **宏观 min envelope**：Computing 1,540.68 + 未掩盖通信 15.89 + Free 11.26 = Stage 1,567.83 ms（未 profile 约 1.5607 s），PithTrain 4 层实测 1.561 s，仅差 0.3 ms；逐算子族取小是不可同时达到的合成下界（3 层合成约 1.517 s，2 层约 1.495 s），因为 FSDPTurbo 的低 GDN 依赖全宽 conv/PadV3，而 PithTrain 的低其余 vector 依赖紧凑布局。
- **显存与并行**：4 卡静态 state 估计省 5.75–7.67 GiB，但不减每卡激活；模型估计 4 卡 0 层约 79.9–81.9 GiB（贴近悬崖），加 root reshard 可到 77–79 GiB；4 卡 1 层约 78.9 GiB、约 1.475 s、11.1k tok/s；4 卡 0 层+root reshard 约 1.460 s、11.2k tok/s（均 UNVERIFIED，4 卡 HCCL 目前环境阻塞）。2 卡 0 层约 87.6 GiB 不可行；2 卡 1 层+root reshard 约 82.2 GiB 仍贴边。offload/swap 往返约 21.9 ms/GiB，重算约 7.4 ms/GiB，offload 贵约 3 倍，不排期。PP/CP/EP 当前无正收益证据（CP 仅 FA 占比高、seq≥16k 时再评估），4/8 卡走纯 DP+FSDP。
- **root reshard**：`reshard_after_forward=True` 模型估计释放 2.44–2.87 GiB、2 卡 root AG 约 5.9 ms（实测观察约 7 ms）；2 层估计 1.514 s / 79.2 GiB（相对 3 层 −15 ms），是 2 层稳健化首选，已交 `fsdp` 实测。
- **收益排序修正**：2 卡本轮可争取的框架项合计约 20–35 ms（root reshard+2 层 15 ms、全宽 conv 约 6 ms、布局融合 5–15 ms、host 0–5 ms）；MFU 40%（约 1.19 s）需约 2.0× GDN，相对 FSDPTurbo 吞吐 +30% 需约 1.86× GDN；原生小尺寸 GDN/融合是唯一 100 ms+ 路径。该结论与 `kernel-opt` 正在核查的 FlashGDN（`/opt/guijianwei/ops-transformer/attention/flash_gdn`，fwd+grad，当前仅 Dk=Dv=128）可能提供现成加速入口，需验证可安装性、训练有效性与速度。

### 2.5 算子级“少存多算”发现（CommMentor 账本 + 探针）

> 来源：`.npu-plan/agents/commmentor-model/REPORT.md`、`ledger.json`、`saved_tensors_probe.json`、`analyze_saved.py`；模型基于逐层 saved_tensors hook 与 NPU 单层探针，属预测/离线账本，须实测。

- 单个循环 GDP 层索引被 4 loops 各调用一次：每次调用 autograd 保存约 0.819 GiB（非参数 790 MiB + ctx 25 MiB），4 次理论 3.276 GiB，实测峰值斜率 2.99 GiB/层（0.913 为 backward 重算峰存活比例）。2.99 GiB 的主要来源：gated-group RMSNorm 的 5 个 FP32 中间量 **0.88 GiB（29.5%）**、GDN A(KKT) 0.53 GiB、conv 输入 + pre-SiLU 0.64 GiB、BF16 hidden/modulate/norm 等 0.53 GiB、GDN compact v 0.26 GiB。
- **OP1（gated-group RMSNorm 自定义 autograd）**：现有纯 PyTorch 实现保存 5×48 MiB=240 MiB FP32/调用；自定义 Function 只保存 BF16 x/gate/weight（48 MiB）并在反向重算 FP32，净少 **192 MiB/调用**。2 层 48 次调用 → 预测峰值 81.63→**73.4 GiB（保守 76.2）**、额外向量重算约 **10–20 ms**；1 层 + OP1 预测 75.7 GiB（保守 78.8）；0 层 + OP1 预测 78.0 GiB。单算子 parity（op-memory 初测）：forward 逐位一致；dx/dgate 仅极少数元素有 1 ULP 差异（cos≈1.0），dw 逐位一致；单调用 fwd+bwd 从 0.861→0.994 ms（+0.133 ms/call，折合 48–56 次约 **+6–8 ms/步**）。正在做整模型 3/2/1/0 层验证。
- **conv pre-SiLU 重算**：`_CausalConv1d` 现存 x 与 pre（各约 88 MiB/调用）；反向只需 x、weight 与 pre，pre 可由同一 conv 前向重算（总 conv 前向 7.6 ms/216 次，重算 48–56 次约 2–4 ms），预计省 **约 4–5 GiB** 峰值。已交 `conv-mem` 实现与验证；若成立，OP1+conv-pre 可使 **2 卡 0 层重算** 峰值降到约 73–75 GiB，步时约 **1.47–1.49 s**（去掉 3 个 GDP 重算层约 −66 ms，加 OP1/conv 重算约 +9–12 ms）。
- **OP2 修正**：仅包 ReLU² 激活不省显存（baseline 同时保存 relu 输出与 down_proj 输入）。OP2b 需融合 ReLU² + down_proj 输入（−4.54 GiB，+5–10 ms 向量，但需兼容 FSDP 权重的自定义 linear）；OP2c 完整 MLP 重算 up_proj 可 −13.4 GiB 但 +42–47 ms（up GEMM 实测 0.733 ms/次×53≈39 ms），不如 GDP/attention 重算划算。优先 OP1 + conv-pre，不优先 OP2。
- **子层 attention 重算备选**：2 层 + checkpoint {19,26,33} 预测 78.74 GiB / 1.518 s（+10.8 ms）；不如 OP1 收益大，但可作为 OP1 不可用时的回退。
- **流式 CE**：单算子探针将 CE 峰值增量从约 2.0 GiB 降到 0.2 GiB，但整模型 2 层仍 81.63 GiB / mapping failure（峰值在 backward 分支，1.07 GiB dlogits 与激活叠加），单独不能稳定 2 层；需与子层/算子显存优化组合。ce-memory 继续验证。

## 3. 长期迭代路线图与工作流

| 迭代 | 主瓶颈/假设 | 具体动作 | 预期收益 | 门禁 | 负责 |
|---|---|---|---|---:|---|
| 1a | 2 层显存贴边（卡 2,3 mapping failure） | CommMentor 静态显存账本；流式/分块 CE 自定义 Function；allocator 配置；MLP 部分子层重算 | 稳定 2 层 −22 ms；或 1 层 −45 ms | 同卡 20 步 0 map failure、loss/grad 对账、峰值 ≤安全水位 | ce-memory + commmentor-model + lead |
| 1b | conv 拆分比 FSDPTurbo 净慢 6.2 ms | 3 层下全宽 conv + cat 路径 A/B；ViewCopy/Transpose/AsStrided 替代布局 | −6 ms 至 −12 ms | 3 层 20 步 0 map failure、数值 parity、同窗口中位 | conv-layout + lead |
| 1c | forward host +12 ms、任务数多 | loop conditions 缓存、checkpoint/模型包装、gated norm/attention 小算子、启动数 | host 余量 +；步时 0–10 ms | cProfile 分段、步时/任务数、数值 parity | host-opt + lead |
| 2 | 计算/显存预算与排布未最优 | CommMentor 显存/流水账本；4 卡无重算/低重算、microbatch/seq、offload/swap、PP/CP 可行域；dag-roofline 校准 | 4 卡吞吐/步时；明确下一步 | 4 卡同窗口、峰值/稳定、tokens/s；未验证项标注 | roofline-parallel + commmentor-model + lead |
| 3 | 纯 GDN/Vector/Attention 算子地板 | 原生 K=64,V=32 GDN fwd+bwd 可行性/原型；gated norm/decay/beta fusion；attention GQA 精度权衡；多流/管道并发 | 100–400 ms（长期） | 微基准→tiny→4B parity→2 卡 20 步；精度/收敛门禁 | kernel-opt + lead |
| 4 | 更多卡/流水排布与集群效率 | FSDP 分片/预取/并行搜索；PP 流水与 looped block 排布；通信 overlap；CommMentor 校准留出 | 吞吐/硬件利用率 | 同口径 MFU/tokens/s、通信门禁、显存与复现 | roofline-parallel + lead |

### 当前并行工作流（2026-12-29 启动）

1. `commmentor-model`：用 CommMentor `training-memory-estimator`/`training-config-optimizer` 建 Dory2 显存账本，拆解 3.0 GiB/层，评估 MLP/attention 子层重算、CE 流式化、allocator 的收益/风险。
2. `roofline-parallel`：用 CommMentor `dag-roofline-planner`/通信/算子/MFU 方法算当前 2 卡理论下限、min envelope、4/8 卡与 PP/CP/offload 可行域，输出 roadmap。
3. `conv-layout`：隔离实现全宽 conv（3 层 A/B）与 ViewCopy/Transpose/AsStrided 布局替代，测峰值/步时/稳定性与 parity。
4. `host-opt`：当前 3 层 forward/backward host 与 Python 热点，实施安全 host 优化并验证是否进入关键路径。
5. `ce-memory`：流式/分块融合 CE 自定义 Function、allocator 配置、MLP 部分重算原型，目标让 2 层（或 1 层）在卡 2,3 稳定。
6. `kernel-opt`：原生小尺寸 GDN kernel、向量融合、attention/GQA、多流并发与 100 ms+ 路径的可行性/路线。

所有 agent 在隔离副本工作，不直接改生产；实验必须用 `flock /tmp/dory2_perf.lock`、检查两卡空闲、保留原始日志与负结果；lead 统一审核、合入、做同卡配对与门禁复测。

### 迭代 I 完成情况（2026-12-29 15:45）

- **1a（显存/重算）完成，路线改为 OP1**：CommMentor 账本发现 gated-group RMSNorm 的 FP32 中间量 288 MiB/调用；自定义 autograd（OP1）只存 BF16 x/gate/weight（48 MiB），反向重算，净省 240 MiB/调用。实现在 `pithtrain/operators/dory2_opmem.py` + `dory2.py` 1 行委托，默认开启。实测 3 层 78.64→70.57 GiB、2 层 81.63→72.81、1 层 84.62→75.05、0 层（相对外推 87.61）→77.30 GiB；**0 层 + OP1 20 步 1.470 s / 77.30 GiB / 0 failure**（生产 8 步 1.474 s），已设新默认 `DORY2_RECOMPUTE_LAYERS=""`（OP1=1）并在 OP1=0 时回退 3 层 `[32,35,37]`。
- **1b（conv/布局）结论**：3 层全宽单次 conv 1.529 s / 78.64 GiB，与 3 块基线相同（无净收益；省下 conv kernel 被 cat/reshape/split 拷贝抵消）；保留 3 块拆分。ViewCopy/Transpose/AsStrided 是紧凑布局换取 PadV3/Slice/ZerosLike/ConcatD 节省的代价，未找到安全单算子替代。
- **1c（host）结论**：单卡模型级基准显示 Pith 模型 Python host 反而比 FSDPTurbo 快（forward 91.4 vs 99.6 ms；backward 176.6 vs 182.2 ms）；双卡 forward host 差来自 FSDP all-gather/rank0/阶段边界且不在关键路径；缓存 loop embedding/边界复用补丁 CPU 逐位一致，预计端到端 0–1 ms，未合入。
- **其他负结果**：root reshard True 峰值/步时更差（3 层 +1.72 GiB/+6 ms；2 层 83.35 GiB/23 mappings）；unit-level reshard partial 且仍 mapping failure；流式 CE 逐位一致但整机峰值不变（峰值在 GDN backward 瞬态）；GDN tail 重算单层 −0.211 GiB 但整机未验证且被 OP1 覆盖；OP2 MLP 重算 +39–47 ms 性价比差；FlashGDN 前向 parity 通过但训练反向不可用（公共 API NotImplemented，persistent 梯度 NaN，staged 缺 cache/需 Akk）且硬编码 128 维度；attention GQA 证据冲突/无收益；allocator 整机 A/B 未执行；4 卡 0 层三次尝试被 HCCL AICPU 瞬态错误阻塞（UNVERIFIED）。

**N1 已完成（2026-12-29 16:00，16:35 补 8 卡）**：4 卡 0 层 + OP1（纯 DP+FSDP）在卡 0–3 干净窗口 8/20 步稳定：**1.455 s / 71.32 GiB / 约 11,263 tok/s / 0 mapping failure**；8 卡 0 层 + OP1 在卡 0–7 干净窗口 8 步：**1.445 s / 68.35 GiB / 约 22,680 tok/s / 0 mapping failure**（相对 2 卡吞吐 **4.08×**、峰值 −8.95 GiB）；卡 0,1 第二卡对复测 1.470 s / 77.30 GiB / 0 failure。4 卡 FSDPTurbo 同配方（4 层重算）两次遇 HCCL AICPU/mapping failure，未完成；8 卡早先一次 AICPU 失败已由全卡干净窗口复测成功。**N4 conv-pre 已完成**：0L+OP1+conv-pre 实测 72.48 GiB / 约 1.475 s（−4.82 GiB，+5 ms），默认 0。下一轮优先级：N2 原生 K=64/V=32 + m=3 稀疏 GDN fwd+bwd（6–10 工程周，目标 2.1–3.5× GDN → 步时 1.06–1.19 s）；N3 vector/布局融合与 A 重算（A 约 6.6 GiB、20–100 ms 潜力）；N5 8 卡 20 步与 4/8 卡 FSDPTurbo 同配方对照（待安静 HCCL 窗口）。

**第 4–6 轮补充**：当前 0L+OP1 设备 profile：Stage 1,473.2 ms、Computing 1,447.6 ms、通信未掩盖 16.25 ms、Free 9.35 ms、任务 18,528/步；GDN 604.5 ms、MatMul 482.6 ms、向量/布局约 300 ms。N3 的 `addcmul`/`lerp` 候选已完成 CPU FP32/BF16 对拍并在卡 2,3 做 NPU A/B：基线中位 1.469 s/77.30 GiB vs 候选 1.469 s/77.37 GiB，**无收益**（loss 首步 12.6650→12.6698），按门禁不合并；仅 PyTorch 级融合无法突破向量瓶颈，后续 N3 需自定义融合 AIV 内核。4 卡 FSDPTurbo 同配方对照第 3 次仍因 AICPU 异常失败（环境阻塞）；SSH 节点在 17:03 后短暂超时，相关远程日志待恢复后归档。

**第 7–9 轮补充（2026-12-29 19:22 恢复后）**：SSH 恢复，9 个生产文件本地/远端 md5 全部一致，`docs/` 已同步，FSDPTurbo 4 卡第 3 次失败日志已归档。**8 卡 0L+OP1 20 步**在干净窗口完成：稳态中位 **1.447 s**（1.444–1.458，均值 1.4475）/ **68.35 GiB** / **22,643 tok/s** / **0 failure**，loss 12.577→9.508，grad norm 有限；相对 2 卡吞吐 4.08×、峰值 −8.95 GiB。**N2 P0 完成**：模型语义核实为每 token 组内 log_decay 只在第 0 个虚拟步、query 只在第 m-1 个虚拟步；token 级 vs 虚拟步级参考的 o/dq/dk/dv/dlog_decay/dbeta 全部 max_abs=0；native K=64/V=32 vs 零填充 K=V=128 全部 0（dg 7.15e-7）；varlen 两文档 0；已生成 FP32/BF16 输入/varlen golden（`iteration1/n2_p0/`）。**FSDPTurbo 对照修正**：旧 4 卡配置 `chunk_gated_delta_rule: eager` 与 2 卡终态 `ascendc` 不一致，已生成 4/8 卡 × 4 层/0 层重算的 `ascendc` 修正配置并排队干净窗口重测。**共享节点新约束**：外部 megamoe 任务（`case_more.py`/`benchflex.py`）会随机占满 8 卡并占用 HCCL 16666 端口；一次并发运行在第 2 步后停滞且步时 2.013 s，已判污染并终止；改用 `/tmp/wait_and_run_8card.sh`、`/tmp/wait_fsdp_queue.sh` 干净窗口脚本。

**第 9 轮补充（19:35–19:45）**：**FSDPTurbo 同配方（ascendc、4 层重算）4 卡与 8 卡干净窗口 8 步均完成**：4 卡稳态中位 **1.5905 s**（1.5805–1.616）/ **74.12 GiB** / 10,301 tok/s；8 卡稳态中位 **1.5824 s**（1.5745–1.8165，第 2 步离群）/ **71.25 GiB** / 20,707 tok/s。PithTrain 相对其：4 卡步时 **−8.5%**、吞吐 **+9.3%**、峰值 **−2.80 GiB**；8 卡步时 **−8.6%**、吞吐 **+9.4%**、峰值 **−2.90 GiB**。首次 8 卡/4 卡 0 层尝试因共享节点其他 HCCL 任务占用端口 16666（EI0020）失败（非模型/代码问题），重试队列已成功补上 8 卡 4 层重算；4 卡/8 卡 0 层重算变体仍在重试队列中。共享节点上外部任务（megamoe、qwen4 docker、pytest 等）会在数秒内抢占 HCCL 端口与卡，重试是必需的。

**第 9 轮收尾（19:42–19:46）**：FSDPTurbo 0 层重算变体也已完成：**4 卡 0 层重算** 8 步但显存悬崖（峰值 **86.09 GiB**、步时 **7.22–8.13 s**，中位 7.826 s；4 卡最优仍是 4 层重算 1.5905 s/74.12 GiB）；**8 卡 0 层重算** 8 步 **1.4881 s**（1.4838–1.5983，第 2 步离群；第 3–8 步 1.484–1.489）/ **83.21 GiB** / 22,020 tok/s，是 FSDPTurbo 8 卡最优。**逐卡两框架较优值对比**：2 卡 Pith 1.470 s/77.30 GiB vs FSDP 1.5886–1.5908 s/79.87 GiB（步时 −7.4%–7.6%、峰值 −2.57 GiB）；4 卡 Pith 1.455 s/71.32 GiB vs FSDP 1.5905 s/74.12 GiB（−8.5%、−2.80 GiB）；8 卡 Pith 1.447 s/68.35 GiB vs FSDP 1.4881 s/83.21 GiB（−2.8%、吞吐 +2.8%、峰值 −14.86 GiB）。**2/4/8 卡上 PithTrain 的步时与峰值均不劣于 FSDPTurbo 逐项最优**；8 卡步时优势最小（约 2.8%），是后续 N2/N3 需要扩大的边际。另核实 `torch_npu.npu_chunk_gated_delta_rule` 仅推理（L_i≤8、Nk,Nv≤64、Dk=Dv=128，`_op_plugin_docs.py:12091-12142`），不可用于 Dory2 训练。

**第 9 轮 N2 P1 前置探针（19:48–19:54）**：① 内置 `torch_npu.npu_chunk_gated_delta_rule` 实测：文档推理几何 forward 可跑但 backward 不写任何梯度（dq/dk/dv/dg/dbeta 全 None + 无 autograd kernel 警告），Dory2 几何（T=192、Hv=96、K=64/V=32 或 K=V=128）tiling 失败 561002/EZ1008 → 排除。② 布局 A/B：`fla_npu` GDN 的 BSND 与 BNSD 数值逐位一致（o/dq/dk/dv/db/dg 全 0.0），完整 wrapper 等价单调用 BNSD 中位 **11.74–11.75 ms**、BSND **11.85–11.93 ms** → BSND 无收益不采用；得到 P1 基线 **≈11.74 ms/call**（目标 ≤5.7 ms/call 为 2×）。③ 安装版 AscendC 源码路径已定位（`fla_npu/opp/.../ascendc/chunk_gated_delta_rule_fwd*` 等），可作为独立 fork 改造对象。证据：`iteration1/n2_p0/{probe_builtin_v2.log,layout_ab.log,n2_layout_ab.py}`。

**第 9 轮 N2 P1 私有 fork 构建闭环（20:04–20:18）**：复制 fla_npu 源码 + third_party 缓存到 `/home/zh/npu_probe/fla_npu_native`（308 MB，不改共享包）；环境自检通过（CANN 9.3.0 + bisheng + c00999747 Python 3.11）；构建 4 个 GDN 前向算子成功（20:04:44–20:12:12，wheel 7.3 MB，sha256 `91f95edf…fcf532`）；隔离安装到 `/home/zh/npu_probe/fla_native_env` 后运行前向，输出与共享 fla_npu **逐位一致（o/A/g max_abs=0.0）**，kernel-only 前向 T=12288 私有 **3.675 ms** vs 共享 **3.653 ms**（0.6%，噪声级）。私有 fork 的“改源码→重编→隔离加载→对拍”闭环打通，下一步直接改 K=64/V=32。证据 `iteration1/n2_p1/`。另：8 卡 40 步延长测试 20:02–20:11 三次尝试均因外部任务并发（AICPU 0x2a / ACL 507018 / EI0020）失败，队列继续等待干净窗口；已有 8 卡 20 步证据不变。

**第 9 轮收尾（20:22–20:24）**：**2 卡第三卡对（卡 1,2）20 步复测成功**：稳态中位 **1.469 s（1.468–1.470）/ 77.30 GiB / 5,577 tok/s / 0 failure**，loss 12.665→9.524；2 卡结果在卡 2,3（1.470 s）与卡 1,2（1.469 s）两对卡上一致。8 卡 40 步因外部 flashinfer（卡 0）与 VLLM（卡 6,7）占用未取得全干净窗口，已停掉等待队列；已有 8 卡 20 步（1.447 s/68.35 GiB/22,643 tok/s/0 failure）为当前稳定性证据，40 步待下一窗口补做。

**第 10 轮微项排查与 N2 源码评估（20:27–20:40）**：① 优化器：1.51B BF16 参数单卡 step，`AdamW` 默认 **23.72 ms** < `foreach=True` 25.28 ms < `foreach=False` 29.02 ms；`NpuFusedAdamW` 不支持 BF16（TypeError）→ 无提速空间。② `chunk_size=128`：kernel 内 L2 前向报保留输出不支持；L2 外置前向可跑但反向拒绝 `chunkSize must be 64` → 训练仅支持 64。③ `allow_internal_format=True` 被设备直接回退为 False（OptionRegister 警告）→ 无效。④ `TASK_QUEUE_ENABLE=2` 同卡 2,3 8 步 A/B：基线中位 1.473 s vs 候选 1.472 s，峰值均 77.30 GiB，loss 10.2018 vs 10.2021 → 无收益，保持 1。⑤ N2 源码评估：复合 arch35 fwd 在 `gdn_common.h:68-71` 用单一 `kDim=128` 表示 K 与 V（状态 128×128），`ho_pipeline_context.h:21-41`、host tiling `:50-56,207,213,292`、`chunk_gated_delta_rule_fwd_arch35.cpp:385,429,522,530` 均按 128 实例化；native K=64/V=32 需把状态/W/U 拆成 K、V 两维并同步改 host/pipeline/arch22/bwd，属多内核重写。⑥ 排障教训：直接跑 `script_fused.py` 的 A/B 必须显式设置 `ASCEND_CUSTOM_OPP_PATH`，否则自定义 `CausalConv1d` tiling 失败（561002），非算子回归；修正后基线 1.470–1.473 s 正常。证据：`iteration1/logs/tq_ab_*.log`、`fmt_ab_candidate_causalconv_fail.log`、`iteration1/n2_p1/`。

**第 10 轮 N2 算法原型（20:45–20:55）**：PyTorch 实现 native K=64/V=32 chunked GDN 前向（KKT→SolveTri→W/U→状态递推），CPU fp32 对拍顺序参考 max_abs **7.45e-8**、rel **2.86e-7**；NPU T=192/12288 均输出有限。但 `torch.linalg.inv` 走 CPU/OpenBLAS 回退、Python 192 chunk 循环开销大，**计时不可用**；原型仅作算法/数值参考，真实 kernel 需片上分块三角求解。证据：`iteration1/n2_p1/proto/`。

**第 11 轮 OP1 融合 NPU RMSNorm（21:00–21:24，已合入生产默认）**：`GatedGroupRMSNorm` 在 NPU 上用 `torch_npu.npu_rms_norm` + `torch.ops.npu.npu_rms_norm_backward` 融合前反向，仅额外保存 `rstd`（128 KB/调用）；新增 `DORY2_OPMEM_RMSNORM_FUSED`（默认 1，0 回退手动）。微基准融合前向 0.039 vs 0.073 ms、反向 0.091 vs 0.251 ms；NPU 对拍 out rel 1.27e-5、dx 1.18e-5、dgate 1.78e-5、dw 1.33e-7；同卡 2,3 20 步 A/B：手动 **1.472 s** vs 融合 **1.464 s**（峰值均 77.30 GiB，loss 12.665→12.6684 首步/9.5235→9.5254 末步）；合入生产后 2 卡 20 步复测中位 **1.461 s（1.460–1.519）/ 77.30 GiB / 5,608 tok/s / 0 failure**，**4 卡 20 步（卡 2–5）中位 1.449 s（1.445–1.452）/ 71.33 GiB / 11,307 tok/s / 0 failure**，**4 卡 40 步（卡 1–4）稳态中位 1.450 s（1.446–1.468）/ 71.33 GiB / 11,298 tok/s / 0 failure（loss 12.6103→8.9982）**（融合前 1.455 s/71.32 GiB）；相对手动再省约 6–9 ms/步（0.4%–0.6%）、内核数减少约 250–500/步；tiny NPU 测试 PASS（融合与手动回退均 PASS）。8 卡 40 步与 8 卡融合 OP1 复测在 21:16–21:20 三次尝试仍因外部任务并发（AICPU 0x2a）失败，待下一干净窗口。

**第 13 轮补充排查与 N3 立项（21:27–21:33）**：① DTensor AdamW 探针：1.07B/卡 DTensor 参数下默认 16.18 ms / `foreach=True` 16.08 ms / `foreach=False` 15.27 ms → 无提速空间。② `addcmul/lerp` 微基准：残差 39.2→28.0 µs、lerp 47.1→30.5 µs（内核级更快），但 modulate 无收益（47.6 vs 48.3 µs）；端到端折算仅约 1–1.5 ms/步，低于 2% 门禁，维持 N3 候选不合入。③ **OP1 成本量化**：生产融合 OP1 实测 **0.940 ms/调用 × 56 = 52.6 ms/步**（约 3.6%），理论访存下限约 4.5 ms/步 → 自定义融合 gated-RMSNorm 内核（N3）可再省 **25–40 ms/步（1.7%–2.7%）**；已写出设计文档 [dory2-fused-gated-rmsnorm-kernel-plan.md](./dory2-fused-gated-rmsnorm-kernel-plan.md)（AIV 前向/反向、UB 布局、dw 两阶段归约、私有 fork 注册路径、K0–K5 门禁）。④ 8 卡融合 OP1 20/40 步复测仍因外部任务占用卡 0,1,4,6,7 未取得干净窗口。证据：`iteration1/logs/{dtensor_opt_probe.log,addcmul_probe.log,op1_cost.log}`。

**第 14 轮 N3 K0 完成（21:36–21:40）**：生成 fused gated-RMSNorm 的 CPU golden（`iteration1/n3_rmsnorm/golden/`：small T=256、full T=4096，含 x/gate/weight/do/rstd/out/dx/dgate/dw）；与生产参考对拍 small out rel 2.2e-6/dx 2.6e-5/dgate 4.4e-5，full out 1.1e-5/dx 1.2e-5/dgate 1.6e-5，dw 1.6e-3（参考 dw 为 BF16 舍入，golden 保留 FP32）。已复制 fla_npu 最小自定义算子 `kda_gate_cumsum` 全结构作为 K1 模板（`iteration1/n3_rmsnorm/template_ref/`）；确认新 op 需接入 `stable_ops.cpp`、`_stable.py`、`__init__.py` 与 `check_packaged_wheel_api.py`。8 卡 40 步（融合 OP1）21:37/21:39 两次尝试仍因外部任务抢占端口 16666（EI0020）失败，8 卡融合复测待窗口。

**第 15 轮 relu2 自定义 autograd（21:44–21:51，已合入生产默认）**：`saved_tensors_hooks` 实测 `F.relu(up).square()` 每次 MLP visit 保存 3 份 `[T,12288]`（up、relu 输出、down_proj 输入）；自定义 `ReluSquare` 只保存 `up`、反向重算 `relu`，省 1 份（100.7 MB × 53 ≈ 5.34 GB 保存张量）。CPU 前向/反向 BF16 与 FP32 **逐位一致（max 0.0）**，CPU 参考对拍与 NPU tiny 测试 PASS。同卡 2,3 20 步 A/B：基线 1.461 s（1.461–1.463）vs relu2 1.456 s（1.455–1.456），峰值均 77.30 GiB，loss 12.6684→9.5253 vs 9.5231；合入生产后 20 步复测 **1.455 s（1.455–1.457）/ 77.30 GiB / 5,629 tok/s / 0 failure**（相对融合 OP1 1.461 s 再省约 6 ms，0.4%）。整体步峰值不变（峰值在 backward，不由 MLP 保存张量主导）；`DORY2_OPMEM_RELU2=0` 可回退。证据：`iteration1/logs/relu2_ab_*.log`、`pith_2card_20step_relu2_prod.log`、`patches/relu2/`。

**第 16 轮 N3 K1 前向内核（22:00–22:10，已构建/对拍通过）**：私有 fork 新增 `fused_gated_group_rmsnorm_fwd`（op_def/tiling/op_api/aclnn/AIV kernel/stable 适配/Python 包装/注册），`FLA_NPU_OPS=fused_gated_group_rmsnorm_fwd` 构建成功（wheel 3.2 MB），隔离安装 `/home/zh/npu_probe/fla_native_env2`。NPU golden 对拍（T=256,D=3072,G=384）：out rel **8.59e-6**、rstd rel **6.58e-8**（修正 `WholeReduceSum` `srcRepStride` 单位后 NaN 消失）。v1 性能 0.338 ms/前向，慢于生产 PyTorch 融合前向 0.170 ms（按组循环的 512 次小 DMA + rstd 4 字节写 + 屏障主导）；v2 计划按行/多行批处理 + shape-based `ReduceSum<AR>` + 事件同步/双缓冲（目标 ≤0.10–0.12 ms），再做反向与 PithTrain 接入。详见 [dory2-fused-gated-rmsnorm-kernel-plan.md](./dory2-fused-gated-rmsnorm-kernel-plan.md) §7；证据 `iteration1/n3_rmsnorm/k1_fwd/`。

**第 17 轮 N3 K1 v2 与 K2 反向（22:20–23:40，已构建/对拍通过）**：前向 v2 按整行批处理 + shape-based `ReduceSum<AR>`，T=4096 前向 **0.1138 ms**（生产 0.170 ms），对拍 out rel 7.37e-6、rstd rel 6.55e-8。反向新增 `fused_gated_group_rmsnorm_bwd`（按行重算 + 每核 `[D]` FP32 `dw` 累加 + `dw_partial[64,D].sum(0)` 确定性归约）；对拍 dx rel **7.60e-7**、dgate rel **5.90e-6**、dw rel **1.50e-7**；T=4096 **fwd+bwd 0.3308 ms**（生产 0.940 ms/调用 → 约 34 ms/步、2.3%）。修复 `extern "C"` 内匿名命名空间导致 `MakeContiguous`/`CheckParams` 重复定义（改唯一函数名）。隔离副本 `pith-train-exp-rmsk` 已加 `DORY2_OPMEM_RMSNORM_KERNEL` 开关并接入私有 `_stable` 调用；正在构建 Dory2 所需 25 个 GDN/conv 算子 + 2 新算子的私有 wheel，随后做算子级/tiny 对拍与同卡 2 卡 20 步三臂 A/B。证据 `iteration1/n3_rmsnorm/{k1_fwd,k2_bwd}/`；详见 [dory2-fused-gated-rmsnorm-kernel-plan.md](./dory2-fused-gated-rmsnorm-kernel-plan.md) §8。

**第 17 轮 K3/K4 接入与 2 卡三臂 A/B（23:40–00:56，通过 K4 门禁）**：私有完整 wheel（25 GDN/conv 算子 + 2 新算子 + 复合 `chunk_gated_delta_rule_bwd`，sha256 `2e710886…9cae1cdc`）安装 `/home/zh/npu_probe/fla_native_full`；补 `chunk_gated_delta_rule_bwd` 后 aclnn 符号与共享包仅差 KDA。算子级 autograd 对拍：kernel vs 融合 out 5.24e-6/dx 1.64e-5/dgate 6.54e-6/dw 1.54e-8；kernel vs eager dw 0.0；完整 autograd 调用 0.5185 vs 0.9409 ms。同卡 2 卡 20 步（卡 0,1）：base 1.4550 s、pkgoff 1.4550 s、kernel **1.4270 s**（−28 ms、1.99%、tps 5,742）、峰值均 77.30 GiB、20 步 0 failure、loss 差 ≤0.0028 → 通过（内核数下降 + 数值/峰值无回退）；4/8 卡复测与默认开关切换进行中。证据 `iteration1/n3_rmsnorm/k3_e2e/`。

**第 17 轮合入**：`dory2_opmem.py` 新增 `DORY2_OPMEM_RMSNORM_KERNEL`（默认 1）与 `GatedGroupRMSNorm` kernel 分支（不可用自动回退既有融合路径）；`py_compile`、`git diff --check`、`tests/test_import_layers.py`（2 passed）通过，本地/远端 md5 `e89b8a6c…6ac751` 一致。4/8 卡复测（K5）待窗口。

**第 18 轮 K5 4 卡 A/B（01:30–01:32，通过）**：生产默认 1 + 共享包回退冒烟 PASS（tiny logits max_abs 0.004036、cosine 0.999992、grad ratio 1.000224）。同卡 4 卡 20 步（卡 0–3）：base 1.4420 s（含 1 步离群 2.589）/71.33 GiB/11,365 tok/s vs kernel **1.4140 s**（1.413–1.417）/71.33 GiB/11,586 tok/s，差 −28 ms（1.94%）、峰值不变、loss 差 ≤0.0031、0 failure；并补齐 4 卡 relu2 后复测（1.442 vs relu2 前 1.449–1.450 s）。8 卡 A/B 继续等全 8 卡窗口。证据 `iteration1/n3_rmsnorm/k3_e2e/`。

**第 18 轮 K5 8 卡 40 步 A/B（01:42–01:46，通过，K5 完成）**：同卡 8 卡 40 步（卡 0–7）：base 1.4320 s（1.431–1.437）/68.36 GiB/22,881 tok/s/loss 12.5769→8.8990 vs kernel **1.4080 s**（1.404–1.654 含 1 步外部离群）/68.36 GiB/23,272 tok/s/loss 12.5764→8.8977，差 −24 ms（1.68%）、峰值不变、loss 差 ≤0.0048、40 步 0 failure；补齐“8 卡 relu2 后复测”与“8 卡 40 步”。N3 主线 K0–K5 完成（2/4/8 卡 −28/−28/−24 ms，峰值不变，默认已合入且旧包回退 PASS）；下一步按设计文档 §9 评估 v3 或转 N2 原生 GDN。证据 `iteration1/n3_rmsnorm/k3_e2e/`。

**第 19 轮 N3 v3、N3-era profile、GDN BSND 负结果与 relu2 融合算子（02:00–02:25）**：N3 v3（事件同步 + `dw_partial` 去零初始化）对拍一致，fwd+bwd 0.3138 vs 0.3308 ms（−1 ms/步、0.07%）→ 收益不足，保留 fork 源码/2 算子 wheel，**冻结 N3 主线**。N3-era profile（kernel+relu2）：MatMulV3 474 ms/步、GDN 内部 ~626 ms/步（BwdFinalize 214、FwdPrepare 110、ChunkFwdH 106、BwdDhu 88、Intra 48、FwdO 36）、Add 63.6（其中循环块权重梯度累加 ~40 ms：`[12288,3072]` 60 次 22 ms 等）、Mul 28.5、CausalConv1dBwd 31.1、Transpose 33.3、ViewCopy 20.2、Addcdiv 12.7；隔离 `add [12288,3072]` 0.079 ms 而 profile 0.55 ms（7×，指向与 FSDP2 HCCL 的 HBM 竞争）；profile 包装先 import pithtrain 使 `DORY2_HOST_SCRATCH` 未生效，ZerosLike 17 ms 为伪影。GDN BSND 布局 A/B：1.4280 vs 1.4290 s（无收益，转置移入复合算子内部）→ 不合入。relu2 融合算子 `relu_square_fwd/bwd` 逐位一致，fwd 0.109 vs 0.138、bwd 0.157 vs 0.242 ms → 约 −6 ms/步（0.42%）、内核数 5→2/visit；全量 28 算子构建中，待 tiny 对拍 + 2 卡 A/B。证据 `iteration1/n4_relu2/`、`logs/profile_n3/`、`logs/bsnd_ab/`。

**第 19 轮 relu2 内核 A/B 与合入（02:55–03:06）**：全量 28 算子 wheel（sha256 `29234327…b99ea`）安装 `fla_native_full28`；tiny 对拍 PASS（数值与基线完全一致）。同卡 2 卡 20 步（卡 1,2）：base 1.4270 s/77.30 GiB/5,740 tok/s vs cand **1.4220 s**/77.30 GiB/5,761 tok/s，差 −5 ms（0.35%）、loss 差 0.0042、0 failure；4 卡 20 步（卡 0–3）：base 1.4120 s vs cand **1.4090 s**（−3 ms、0.21%）、71.33 GiB 不变、0 failure。已合入生产 `dory2_opmem.py`（`DORY2_OPMEM_RELU2_KERNEL` 默认 1，旧包回退冒烟 PASS；md5 `5f870d87…eeb056`）；`py_compile`/`git diff --check`/`tests/test_import_layers.py` 通过。当前最佳：2 卡 1.422 s、4 卡 1.409 s（均含 RMSNorm 内核 + relu2 内核；共享生产包未含新算子时回退为 1.455/1.442 s）。证据 `iteration1/n4_relu2/`。

**第 20 轮 GDN 布局转换探针与 bnsd_pack/bnsd_unpack（03:08–03:58）**：隔离探针测得 GDN 包装层布局转换约 35–37 ms/步（v→BNSD 11.12、dv 解包 12.04、q 2.45、k 1.88、do 2.05、dq 2.06、o 1.95）。新增 `bnsd_pack`/`bnsd_unpack`（`DataCopyParams` 跨步 gather+scatter、纯 MTE 搬运），对拍 q/k/v pack、dv/dq/dk unpack 及 tail 全部逐位一致；计时 v_pack 0.160 vs 0.196、dv_unpack 0.150 vs 0.209、q_pack 0.029 vs 0.038 ms（合计约 −5.6 ms/步）。全量 30 算子 wheel（sha256 `ff2426a0…fb07005`）安装 `fla_native_full30`；tiny（Dk=Dv=8）加 `_gdn_pack_eligible` 回退 PASS。同卡 2 卡 20 步 A/B（RMSNorm+relu2+pack，仅 pack 开关）：base 1.4220 s/77.30 GiB/5,761 tok/s vs cand **1.4150 s**/77.29 GiB/5,788 tok/s，差 −7 ms（0.49%）、loss 差 0.0056、0 failure。已合入生产 `dory2_fused.py`（`DORY2_GDN_PACK_KERNEL` 默认 1，旧包/不对齐几何回退；md5 `44ae43d8…99757e`）；`py_compile`/`git diff --check`/`tests/test_import_layers.py` 通过，生产 tiny 回退冒烟 PASS。当前最佳 2 卡 **1.415 s / 77.29 GiB / 5,788 tok/s**（私有 full30 包；共享包回退 1.455 s）。证据 `iteration1/n5_bnsd/`。

**第 21 轮 FusedGradLinear（04:00–04:15，已合入生产默认）**：针对 profile 中约 40 ms/步的循环块权重梯度累加（Add 内核），实现 `FusedGradLinear`：backward 直接用 `weight.grad.addmm_(g2.t(), x2)` 累加并返回 None（FSDP2 的 post-backward 由模块输入张量触发、读 `unsharded_param.grad`，与权重 AccumulateGrad 无关）；`dory2.py` 18 处 Linear 改用之。CPU 语义测试与参考完全一致；NPU `addmm_` 探针 `[12288,3072]` 逐位一致、其余 bf16 舍入级。同卡 2 卡 20 步 A/B（RMSNorm+relu2+pack+FusedGradLinear，仅最后一项开关）：base 1.4190 s/77.30 GiB/5,775 tok/s vs cand **1.3750 s**/77.30 GiB/5,959 tok/s，差 **−44 ms（3.10%）**、loss 差 0.0062、0 failure。已合入生产（`DORY2_FUSED_LINEAR_GRAD` 默认 1，纯 PyTorch，共享包立即生效；md5 `dory2_opmem.py 73885ffd…`、`dory2.py 31d2f7dd…`）；生产 tiny 冒烟 PASS。当前最佳 2 卡 **1.375 s / 77.30 GiB / 5,959 tok/s**。4 卡 A/B 因 HCCL AICPU 0x2a 瞬态待窗口重试。证据 `iteration1/n6_fuslin/`。

**第 21 轮 4 卡 A/B（04:18–04:21，通过）**：同卡 4 卡 20 步（卡 0,1,3,5）：base 中位 1.4040 s（1.403–1.407）/71.33 GiB/11,669 tok/s/loss 12.6095→9.5970 vs cand **1.3610 s**（1.360–1.365）/71.33 GiB/12,035 tok/s/loss 12.6095→9.5971；差 **−43 ms（3.06%，tps +3.1%）**、峰值不变、loss 差 0.0009、0 failure。当前最佳 4 卡 **1.361 s / 71.33 GiB / 12,035 tok/s**。证据 `iteration1/n6_fuslin/`。

**第 22 轮当前最优 profile 与 pack 资格修正（04:28–04:36）**：新 profile（三内核 + FusedGradLinear + scratch 正确启用）：MatMul 486.8 ms/步（含 FusedMatMul 94.2、771 次 addmm_ 累加）、GDN 内部 ~625 ms/步（BwdFinalize 214.5、FwdPrepare 110.1、ChunkFwdH 106.4、BwdDhu 88.2、Intra 48.2、FwdO 36.4、ChunkCat 10.8）、Add 19.95（前 63.6，−43.6 ✓）、Mul 22.84、Addcdiv 12.65、CausalConv1dBwd 31.0、Transpose 19.11、ViewCopy 12.21、BnsdPack 9.81+BnsdUnpack 9.87、RmsNormGrad 8.15、ReluSquareBwd 7.98。发现 `_gdn_pack_eligible` 的 `q.shape[-1]==128` 只对 backward 的 q_hat/k_hat 成立 → forward 原始 q/k（末维 64）一直回退 torch；修正为 `q/k≤128、v≤target、各末维%16==0`。修正后 2 卡 20 步 A/B（卡 1,2；两臂均开三内核 + FusedGradLinear）：base 1.3790 s/77.30 GiB/5,942 tok/s vs cand **1.3730 s**/77.29 GiB/5,965 tok/s，差 −6 ms（0.36%）、loss 差 0.0028、0 failure（与前次部分 pack −7 ms 在噪声内）。生产 `dory2_fused.py` 已同步（md5 `6199665d…443666`），tiny/生产回退冒烟 PASS。当前最佳 2 卡 **1.373 s / 77.29 GiB / 5,965 tok/s**。8 卡 FusedGradLinear A/B 驱动仍在等干净窗口（多次尝试遇 HCCL AICPU 0x2a 瞬态）。证据 `iteration1/logs/profile_r22/`、`iteration1/n5_bnsd/`。

**第 23 轮生产默认 20 步与 addcdiv 负结果（04:36–04:44）**：生产仓库 + 共享包（仅 FusedGradLinear 生效，新内核自动回退）20 步：中位 **1.4130 s**（1.413–1.493）/77.30 GiB/5,797 tok/s/loss 12.6684→9.5248/0 failure，较此前生产默认 1.455 s −42 ms（2.9%）。r22 设备阶段：Computing 1,354.4 ms/步、通信未掩盖 26.2 ms、Free 9.1 ms。优化器 `addcdiv_` 774 次/步（12.65 ms）来自 AdamW `_foreach_addcdiv_` 的 DTensor 逐参数分解；隔离探针逐个 12.2 ms vs foreach 29.3 ms → 无优化空间（负结果）。8 卡 FusedGradLinear A/B 驱动仍在等窗口（约 04:42 超时未获 8 卡干净窗口）。当前最佳：生产默认 2 卡 1.413 s；私有 full30 包 2 卡 1.373 s、4 卡 1.361 s。证据 `iteration1/n6_fuslin/prod20_fuslin.log`、`iteration1/logs/profile_r22/`。

**第 24 轮循环条件调制 RMSNorm 融合内核（04:48–06:05，v2 通过并合入）**：conditioned 层（110 次/步）norm+调制链融合为 `modulated_rmsnorm_fwd/bwd` 两算子。v1 对拍 rel 3.1–3.9e-3（bf16 舍入级，dβ 逐位 0）；tiny 零初始化条件头 off/on 逐位一致，随机化条件头后 on vs off rel 6.8e-3、cos 0.999992、grad_norm 0.056039（CPU 0.056036、off 0.056063）。v1 2 卡 A/B（卡 0,1）：base 1.3720 s/77.29 GiB vs cand 1.3740 s/**74.73 GiB** → +2 ms（噪声内）、峰值 −2.56 GiB；探针口径修正（`ref_bwd` 含 forward，267.5 µs 是 fwd+bwd）与 modrms-on profile（`iteration1/logs/profile_modrms/`：新内核 fwd 7.46 + bwd 11.38 = 18.84 ms/步，参考链 ≈18.05 ms/步，wrapper ≈2.9 ms/步）确认 v1 内核仅 0.74/0.46 TB/s、逐行串行 DMA + 多次 V_S/S_V 同步受限。v2：2 级行缓冲双缓冲流水 + 每行单次 V_S；bwd 先算两行和（Σx²、Σ(do·u·x)）再一次标量读取，`dx=rstd·(do·u)−x·rstd²·mean`。纯内核微基准（4096×3072）：v1 45.7+79.1=124.8 µs → v2 **28.4+52.3=80.7 µs（−35%）**，对拍 max_abs 与 v1 完全相同；原位验证用 `.o` 替换进 `fla_native_full32`（免全量重编）。**v2 2 卡 20 步 A/B**（卡 1,2，两臂均开三内核 + FusedGradLinear）：base 中位 **1.3730 s**/77.29 GiB/5,967 tok/s vs cand **1.3660 s**/**74.73 GiB**/5,997 tok/s → **−7 ms（0.51%）**、峰值 **−2.56 GiB**、loss 差 ≤0.0088、0 failure。已合入生产（`dory2_opmem.py` md5 `d75a4e3a…c36e7`、`dory2.py` md5 `a49f4461…91c72`；`DORY2_MODULATED_RMSNORM_KERNEL` 默认 1，共享包自动回退；生产 tiny 回退冒烟 PASS；`py_compile`/`git diff --check`/`tests/test_import_layers.py` 2 passed）。当前最佳 2 卡 **1.366 s / 74.73 GiB / 5,997 tok/s**（`fla_native_full32` + 三内核 + FusedGradLinear + modrms v2）；4 卡 1.361 s/71.33 GiB 待复测（modrms 未在 4 卡 A/B）。8 卡 FusedGradLinear A/B 驱动（05:41 起 150 次尝试）仍等 8 卡窗口。证据 `iteration1/n7_modrms/`、`iteration1/logs/profile_modrms/`。

**第 25 轮 8 卡 FusedGradLinear 配对 A/B 通过（06:45–06:47，attempt 96）**：驱动 05:41 起 150 次尝试，前 95 次受共享节点外部任务影响（HCCL AICPU 0x2a、`EI0020` 端口 16666、`EI0006` socket 超时、`507018`、第二臂 OOM）；端口旋钮确认为 `HCCL_NPU_SOCKET_PORT_RANGE`（显式 `61000-61050` 或 `auto`，`HCCL_IF_BASE_PORT` 无效），最终脚本用 `61000-61050`。**attempt 96**（卡 0–7，06:45:00–06:47:34，ALL_OK；两臂均开 RMSNorm/relu2/pack 内核 full30 包，仅 `DORY2_FUSED_LINEAR_GRAD` 不同；同窗口 full32 构建在跑，两臂同条件）：base（off）中位 **1.3950 s**（1.394–1.412，均值 1.3961）/68.35 GiB/23,487 tok/s/loss 12.5764→9.5071/0 failure；cand（on）中位 **1.3500 s**（1.349–1.358，均值 1.3507）/68.35 GiB/**24,278 tok/s**/loss 12.5764→9.5070/0 failure；差 **−45 ms（逐 step 相对差中位 3.23%，tps +3.4%）**、峰值不变、loss 差 ≤0.0014、0 failure。8 卡下 PithTrain 1.350 s 优于 FSDPTurbo 8 卡最优 1.4881 s（0 层重算，−9.3%），峰值 68.35 vs 83.21 GiB（−14.86 GiB）。证据 `iteration1/n6_fuslin/ab8_{base,cand}_ok.log`、`ab8_{driver,out}_final/ok.log`。

**第 25 轮 conv bwd 合并 VF（06:26–07:15，通过）**：`causal_conv1d_bwd` arch35 regbase 激活路径新增合并 `ComputeDxDwDbActivatedB16Vf`（width==4：weight 常驻寄存器、4 个 dw 累加器、每行一次 x 载入、dyAct 4 个 tap 行共享给 dx/dw/db，操作顺序与旧内核一致；逐行指令 57→~36 条）。dx/dw/db 与旧内核**逐位一致**（out3=dh0 在 regbase 路径本不计算且 `initial_state=None` 时未用）；隔离计时 4096×9216 **434.2→243.6 µs（−44%）**、1536 177.0→107.9 µs、512 103.4→66.4 µs。全量 32 算子 wheel（30 + modrms v2 + 合并 conv bwd，25 MB，sha256 `54136009…8c0b`）07:10:13 构建完成装 `fla_native_full32b`。**同卡 2 卡 20 步 A/B**（卡 0,1，07:12–07:14，ALL_OK；两臂均开三内核 + FusedGradLinear + modrms v2）：base 中位 **1.3640 s**/74.73 GiB/6,006 tok/s vs cand **1.3520 s**（1.351–1.424，step2 离群；3–20 步 1.351–1.356）/74.73 GiB/**6,061 tok/s** → **−12 ms（0.95%，tps +0.9%）**、峰值不变、loss 差 ≤0.0013、0 failure。生产代码无需改动（内核在私有 fork，共享包自动回退）。**4 卡 full32b 20 步测量**（卡 0–3，07:17–07:18，单臂）：中位 **1.3350 s**（1.334–1.336）/**68.76 GiB**/12,271 tok/s/loss 12.6156→9.5966/0 failure，较此前 4 卡最佳 1.361 s/71.33 GiB −26 ms、−2.57 GiB。证据 `iteration1/n8_convbwd/`。

**第 26 轮 full32b 多卡验证与新 profile（07:21–07:35）**：**4 卡配对 A/B**（卡 0–3，07:22–07:24，ALL_OK；两臂均开三内核 + FusedGradLinear + modrms v2，仅 conv bwd 内核包不同）：base（full32）中位 **1.3490 s**（1.348–1.353）/68.76 GiB/12,146 tok/s/loss 12.6156→9.5971 vs cand（full32b）**1.3350 s**（1.334–1.337）/68.76 GiB/**12,273 tok/s**/loss 12.6156→9.5971 → **−14 ms（逐 step 相对差中位 1.04%，tps +1.0%）**、峰值不变、loss 差 ≤0.0006、0 failure。**8 卡 full32b 20 步测量**（卡 0–7，07:29–07:30，单臂）：中位 **1.3260 s**（1.324–1.332）/ **65.77 GiB** / 24,720 tok/s/loss 12.5819→9.5102/0 failure；较 full30+FusedGradLinear（1.350 s/68.35 GiB）−24 ms、−2.58 GiB（modrms v2 内存收益在 8 卡复现）。**full32b profile**（`iteration1/logs/profile_full32b/`，卡 0,1）：`CausalConv1dBwd` **31.00→16.61 ms/步**（−46%）、`ModulatedRmsnormFwd/Bwd` **18.84→10.88 ms/步** → 内核侧 **−22.35 ms/步**；`step_trace_time`：Computing **1,330.2 ms/步**、通信未掩盖 17.6 ms、Overlapped 64.5 ms、Free 8.3 ms。剩余杠杆分析：GDN 子内核硬要求 K=V=128，Dk=64/Dv=32 被 pad 到 128（value 4×、key 2× 浪费）→ GDN 内部 ~625 ms + BnsdPack/Unpack 30.6 ms，N2 原生 GDN 为最大长线杠杆；优化器 ~28–40 ms/步已接近内存带宽下限；FSDP2 内部 ChunkCat 10.7 + SplitWithSize 4.6 + ForeachCopy 5.8 ms；残差/gate 元素级逐项融合收益 <1 ms/步。证据 `iteration1/n8_convbwd/`、`iteration1/logs/profile_full32b/`。

**第 27 轮 fused_gated_group_rmsnorm_fwd/bwd 行级双缓冲 v2（07:36–08:03，通过）**：profile 中 N3 fwd 6.48 + bwd 10.08 = 16.6 ms/步（115.7/180 µs/次）；fork 内核为单缓冲逐行串行 DMA + 每行 4 次同步（fwd V_S+S_V，bwd 另加 MTE2_S+S_MTE2）。v2：2 级行缓冲流水（d≤3072；d>3072 串行回退；UB 52d≈160 KB@3072），每行单次 V_S、去 S_V，`Reciprocal(tmp)` 替代 `Div(ones,tmp)`；bwd 先等本行 MTE2_V+MTE2_S 读 rstd 再发下一行预取（首版 MTE2_S 放在预取后导致流水串行化、bwd 无提速）。首版对拍失败（out rel 1.996）根因：`LocalTensor` 切片视图 `GetPhyAddr()` 偏移语义 + Init weight 暂存后向量→MTE2 竞态；改独立 stage TBuf + V_MTE2 同步后解决。对拍：4096×3072/2048（双缓冲）、4096×4096（串行回退）、100×3072（tail）、32×3072（T<64）的 out/rstd/dx/dgate/dw **全部逐位一致**。隔离计时 4096×3072：fwd **119.5→97.4 µs（−18%）**、bwd **215.6→161.0 µs（−25%）**、合计 −23%。**2 卡 A/B**（卡 0,1，07:55:30–07:58:03，ALL_OK；base full32b vs cand full32c=full32b+替换 N3 v2 `.o`）：base 中位 **1.3500 s**/74.73 GiB/6,067 tok/s vs cand **1.3450 s**/74.73 GiB/**6,092 tok/s** → **−5 ms（0.37%，tps +0.4%）**、loss 差 ≤0.0017、0 failure。**4 卡 A/B**（卡 0–3，07:59:20–08:01:48，ALL_OK）：base 中位 **1.3360 s**/68.76 GiB/12,261 tok/s vs cand **1.3280 s**/68.76 GiB/**12,333 tok/s** → **−8 ms（0.60%，tps +0.6%）**、loss 差 ≤0.0084、0 failure。全量 32 算子重编 08:02:44 启动，后为纳入 finalize 算子而于 08:07 停止。当前最佳：2 卡 **1.345 s / 74.73 GiB / 6,092 tok/s**、4 卡 **1.328 s / 68.76 GiB / 12,333 tok/s**（full32c）；8 卡 full32b 单臂 **1.326 s / 65.77 GiB / 24,720 tok/s**。证据 `iteration1/n9_n3v2/`。

**第 28 轮 modulated_rmsnorm_finalize 算子与 33 算子干净全量构建（08:04–08:54）**：新增 `modulated_rmsnorm_finalize(du_partial, db_partial, weight, gamma, t, d) -> (dw, dgamma, dbeta)`（每核 64 列切片、2D DataCopy 载入 `[rows,64]` partial、行 Add 累加、dw=du*(1+γ)/dgamma=du*w/dbeta=db 转 bf16；`rows=min(t, GetCoreNumAiv())` 与 bwd usedCoreNum 一致），`_stable.py` 的 `npu_modulated_rmsnorm_bwd` 改调该算子（PithTrain 侧无需改动）。对拍：4096×3072 dx/dw/dγ/dβ **逐位一致**；128×4096 dγ 差 1 bf16 ULP（rel 2.6e-5）；100×256、32×64 逐位一致 → PARITY_OK；wrapper 隔离计时 4096×3072 189.0→175.7 µs。**33 算子干净全量构建**（32+finalize，含 N3 v2 + modrms v2 + conv bwd 源码）08:17:32–08:48:57 完成（25 MB，sha256 `c9cb26c6…49b3d`），安装 `fla_native_full33`；内核 `.o` md5 与 `full32c` 完全一致（干净重编复现）；tiny PASS。**2 卡 A/B**（卡 1,2，08:50:35–08:53:05，ALL_OK；base full32c=旧 wrapper vs cand full33）：base 中位 **1.3430 s**（1.343–1.361）/74.73 GiB/6,099 tok/s/loss 12.6736→9.5253 vs cand **1.3420 s**（1.342–1.365）/74.73 GiB/6,102 tok/s/loss 12.6736→9.5247 → **−1 ms（逐 step 相对差中位 0.07%，噪声内小幅正收益）**、峰值不变、loss 差 ≤0.0019、0 failure（finalize 内核每 visit 约 10–15 µs 抵消大半预期收益，保留在 full33）。证据 `iteration1/n10_modfin/`。

**第 29 轮 full33 4 卡 A/B 与 full33 profile（08:55–09:08）**：**4 卡 A/B**（卡 0–3，重试后 09:00:57–09:03:31，ALL_OK；base full32c vs cand full33）：base 中位 **1.3290 s**（1.328–1.330）/68.76 GiB/12,329 tok/s/loss 12.6156→9.5953 vs cand **1.3280 s**（1.327–1.330）/68.76 GiB/**12,339 tok/s**/loss 12.6156→9.5967 → **−1 ms（逐 step 相对差中位 0.08%）**、峰值不变、loss 差 ≤0.0017、0 failure（首次 cand 失败为 `NPUEvent` 环境瞬态，重试正常）。**full33 profile**（`iteration1/logs/profile_full33/`，卡 0,1，profiled 步 1.436 s、峰值 74.73 GB）：N3 v2 原位确认 `FusedGatedGroupRmsnormFwd` 6.48→**3.73 ms/步**（−42%）、`Bwd` 10.08→**6.68 ms/步**（−34%）→ −6.15 ms/步；`ModulatedRmsnormFinalize` 110 次 **0.70 ms/步**（6.4 µs/次），wrapper `ReduceSum` 1120→900、`Cast` 965→415、`Mul` 1166→946 → 净约 −0.9 ms/步；**compute 侧内核（非 hcom）1340.93→1332.78 ms/步（−8.15）**（总内核 +34.6 为 hcom 通信噪声 82.1→124.9 ms/步）；`step_trace_time`：Computing **1,321.6 ms/步**、通信未掩盖 20.3 ms、Overlapped 104.6 ms、Free 7.7 ms。GDN `FwdPrepare` 为 MIX AIC+AIV 全核融合内核（~1 万行，blockDim=coreNum），无配置/tiling 杠杆。证据 `iteration1/n10_modfin/modfin_4card_ab_*`、`iteration1/logs/profile_full33/`。

**第 30 轮 attention BSND 布局 + 原生 GQA（09:09–09:30，通过并合入）**：full33 profile 中 attention 相关拷贝/重复 ≈1.03 ms/步（`RepeatInterleave` 0.35、q 转置 0.22、KV repeat 转置 0.21、grad/output 转置 0.25）+ 反向 repeat 归约 ~0.55 ms。探针（T=4096, Hq=24, Hkv=8, D=128）：`nomask` 531.5 µs 且 diff=1.71（错误且更慢）→ mask 必须保留；`BSND mask2d sp3` 302.7 µs diff=0；`GQA_BNSD+mask` 302.9 µs diff=0（原生 GQA 可用）；`sparse_mode=2` 300.5 µs diff=0。改动：`dory2_attention` 改 BSND `[B,T,H,D]` 视图、`query.shape[2]` 头数、**不再 repeat_interleave KV**、输出 reshape 视图；`Dory2Attention.forward` dense/varlen 两路径改 BSND，非 fused 回退 transpose(1,2)。合入生产（`dory2_fused.py` md5 `e41f8738…a0931`、`dory2.py` md5 `e20996de…83bec`；本地写文件 CRLF 已转 LF 后同步，prod/exp md5 一致；prod tiny 冒烟 PASS）。对拍（T=4096）：out **逐位一致**；dq 7.63e-6（rel 9.2e-5）、dk 4.88e-4（rel 4.3e-3）、dv 3.91e-3（rel 5.4e-3）——GQA 原生反向按 query-head 组求和顺序不同的 bf16 舍入级差异；tiny（exp-attn+full33）PASS（logits cos 0.999992 与基线一致，grad ratio 1.000206 vs 旧 1.000224）。**2 卡 A/B**（卡 0,1，09:24:14–09:26:49，ALL_OK；base 旧 attention vs cand 新 attention，均 full33 包+全内核）：base 中位 **1.3440 s**（1.343–1.351）/74.73 GiB/6,097 tok/s/loss 12.6736→9.5241 vs cand **1.3400 s**（1.339–1.343）/**73.68 GiB**/6,114 tok/s/loss 12.6736→9.5248 → **−4 ms（0.22%，tps +0.3%）**、峰值 **−1.05 GiB**、loss 差 ≤0.0026、0 failure。当前最佳 2 卡 **1.340 s / 73.68 GiB / 6,114 tok/s**（full33+新 attention）；4 卡 1.328 s/68.76 GiB（新 attention 未 4 卡复测）；8 卡 1.326 s/65.77 GiB（full32b 单臂）。证据 `iteration1/n11_attn/`。

**第 31 轮 attention 4 卡配对 A/B（09:35–09:41，通过）**：另建 `pith-train-exp-oldattn`（exp 副本回退 attention 补丁，其余相同）以隔离改动。**4 卡 A/B**（卡 0–3，attempt 3，09:38:30–09:41:09，ALL_OK；前两次窗口瞬态失败）：base（旧 BNSD+KV repeat）中位 **1.3290 s**（1.328–1.332）/68.76 GiB/12,332 tok/s/loss 12.6156→9.5969 vs cand（BSND+GQA 原生）**1.3240 s**（1.323–1.327）/**67.70 GiB**/12,377 tok/s/loss 12.6156→9.5978 → **−5 ms（逐 step 相对差中位 0.38%，tps +0.4%）**、峰值 **−1.06 GiB**、loss 差 ≤0.0015、0 failure；与 2 卡（−4 ms、−1.05 GiB）一致。剩余项分析：`Add` 17.0 ms/步中 818 次全张量 [4096,3072] 加（14.7 ms）主要来自 124 次残差加 + 1548 次 `AccumulateGrad`；finalize 内核 6.4 µs/次主要为 2D 跨步 DataCopy 延迟；relu2 与 GEMM 融合需自研 GEMM epilogue（N2 级）。证据 `iteration1/n11_attn/attn4_ab_*`。

**第 32 轮 multi_linear 多投影融合 dx 累加（09:42–09:53，通过并合入）**：full33 profile 的 818 次全张量 [4096,3072] Add/步中，GDN 层 6 个投影共享输入 x → 反向 autograd 做 5 次 `add_`（280 次/步 ≈5.0 ms），attention q/k/v 3 投影 2 次×15=30 次 ≈0.54 ms。实现 `MultiProjFunction` + `multi_linear(x, modules)`（forward 逐 weight `F.linear`；backward 写各 `w.grad` 同 FusedGradLinearFunction，`dx = g_0 @ W_0` 后其余 `dx.addmm_(g_i, W_i)` beta=1 融进 GEMM epilogue；子模块/权重不变，不满足条件回退）。op 级对拍（T=4096）：6 投影 y0..y5、dx、dw0..dw5 **全部逐位一致**；tiny（exp-mproj+full33）PASS（logits cos 0.999992 一致，grad ratio 1.000242 vs 旧 1.000206）。合入生产（`dory2_opmem.py` md5 `2bd00af2…c7d3f`、`dory2.py` md5 `01d5219f…0f8045`；prod/exp md5 一致；prod tiny 回退冒烟 PASS）。**2 卡 A/B**（卡 1,2，09:47:25–09:50:21，ALL_OK；base exp-rmsk vs cand exp-mproj，均 full33 包+全内核）：base 中位 **1.3400 s**（1.339–1.348）/73.68 GiB/6,115 tok/s/loss 12.6736→9.5254 vs cand **1.3370 s**（1.335–1.349）/73.68 GiB/6,128 tok/s/loss 12.6736→9.5248 → **−3 ms（0.22%，tps +0.2%）**、峰值不变、loss 差 ≤0.0021、0 failure。证据 `iteration1/n12_mproj/`。

**第 33 轮 mproj 4 卡配对 A/B 与 lerp/addcmul 探针（09:54–10:04）**：**4 卡 A/B**（卡 2,3,4,5，attempt 8，10:01:37–10:03:57，ALL_OK；base `exp-oldmproj`=回退 mproj vs cand exp=新 mproj，均 full33 包+新 attention+全内核；前两次 base 失败因回退脚本误删 `_MODRMS_OPS = None` 致 `NameError`，修复后正常）：base 中位 **1.3240 s**（1.324–1.381，含 1 步离群，均值 1.3276）/67.70 GiB/12,370 tok/s/loss 12.6156→9.5969 vs cand **1.3200 s**（1.319–1.321，均值 1.3203）/67.70 GiB/**12,408 tok/s**/loss 12.6156→9.5996 → **−4 ms（逐 step 相对差中位 0.30%，tps +0.3%）**、峰值不变、loss 差 ≤0.0122（`addmm_` bf16 舍入路径差异，末步差 0.0027）、0 failure。**lerp/addcmul 探针**（[4096,3072] bf16，fwd+bwd）：手动 3 内核 243.8 µs vs `torch.lerp` 214.0 µs（broadcast gate，−29.8）；full step 217.6 vs 194.4；`out+mix*input_h` 192.7 vs `addcmul` 173.1；fwd 差 0.0156（bf16 舍入级）→ 应用到 4 个 loop 合计仅 ~−0.3 ms/步（0.02%），不采用。证据 `iteration1/n12_mproj/mproj4_ab_*`、`probe_lerp.log`。

**第 34 轮最新配置 profile（10:06–10:10）**：`iteration1/logs/profile_latest/`（卡 1,2，steps 2–3；profiled 步 1.491 s）vs `profile_full33`：attention 拷贝/重复全部消失（`RepeatInterleave` 30→0、`RepeatInterleave Transpose` 30→0、`FA grad Transpose` 15→0；`InplaceCopy_Transpose` 411→336，1.90→1.03；`FA grad` 11.93→**11.04**）；mproj 使 `AddAiCore_Add` 1952→**1642** 次（17.01→**11.34 ms**，−5.67），`MatMulV3` 2483→2173（390.34→348.41）与 `Addmm_FusedMatMul` 771→**1081**（94.24→**138.08**）相抵（`dx.addmm_` epilogue 读写 dx 开销），净 −3.8 ms/步；`ReduceSum` 900→870；**non-hcom compute 内核 1332.78→1324.09 ms/步（−8.69）**；`step_trace_time`：Computing **1,314.9 ms/步**、通信未掩盖 32.1 ms、Overlapped 42.6 ms、Free 8.3 ms。8 卡最新配置测量驱动 10:10:57 启动（150 次尝试，等干净窗口）。当前最佳：2 卡 **1.337 s / 73.68 GiB / 6,128 tok/s**、4 卡 **1.320 s / 67.70 GiB / 12,408 tok/s**（full33+新 attention+multi_linear）；8 卡 1.326 s/65.77 GiB（full32b 单臂，最新代码 8 卡待测）。证据 `iteration1/logs/profile_latest/`。

**第 35 轮汇总文档与显存预算（10:16–10:25）**：新增 [dory2-final-comparison-and-memory-budget.md](./dory2-final-comparison-and-memory-budget.md)：最终对比表（2/4/8 卡）、参数显存预算（总参数 4.1162 B；静态 12 B/参数分片 23.00/11.50/5.75 GiB/rank；非静态 ~50.68/56.20/60.02 GiB/rank）、逐项优化台账（isolated→A/B）、最新算子版图、复现清单、剩余杠杆与负结果。8 卡最新代码测量驱动仍在等窗口（10:10:57 起 150 次尝试）。证据 `iteration1/reports/`。

**第 36 轮 2 卡 40 步稳定性验证（10:29:58–10:32:56）**：最新配置 2 卡 40 步（卡 1,2，RC=0）：步时（步 2–40）中位 **1.3360 s**、1.335–1.340、均值 1.3364、标准差 0.8 ms；显存第 2 步起**恒为 73.68 GiB** 至第 40 步（无泄漏）；loss 12.6736→8.9453；tps 6,130；0 failure。证据 `iteration1/logs/latest_n2_40.log`。8 卡最新配置测量驱动仍在等窗口。

**第 37 轮 8 卡窗口阻塞取证与 FSDP2 内部开销排查（10:42–11:10）**：8 卡驱动第一轮 150 次尝试（10:10:57–11:04:36）无 8 卡窗口（最多 6 卡）→ `TIMEOUT`，证据 `iteration1/logs/latest_n8_wait/`，11:06:17 重启驱动。FSDP2 内部开销（`profile_latest`）：`ChunkCat` 31 次 10.77 ms、`SplitWithSize` 31 次 4.53 ms、`ForeachCopy` 40 次 5.52 ms、`InplaceCopy*` ~8.0 ms，合计 ~28.8 ms/步（2.2%），均按参数字节搬运、无配置杠杆，属 FSDP2 内部结构。11:07 起节点 SSH 密钥交换持续超时（TCP 22 可连），驱动在远端独立运行。

**第 38 轮 8 卡最新配置测量完成（11:09:01–11:10:34，卡 0–7，attempt 6，ALL_OK）**：最新配置（full33 + 新 attention + multi_linear，全内核开关=1）8 卡 20 步：步时中位 **1.3110 s**（1.310–1.335，均值 1.3155，含 3 步 1.33 级离群）、峰值 **64.72 GiB**（步 2 起恒定）、**24,985 tok/s**、loss 12.5819→9.5141、0 failure；较 full32b 单臂（1.326 s/65.77 GiB）−15 ms、−1.05 GiB；相对 FSDPTurbo 8 卡最优（1.4881 s/83.21 GiB）**−11.9% / −18.49 GiB / 吞吐 +13.5%**。SSH 11:07 起默认 chacha20-poly1305 协商无响应（非节点宕机），改用 `-o Ciphers=aes128-ctr` 恢复。证据 `iteration1/logs/latest_n8.log`。

**第 39 轮 生产树端到端复现验证（12:53:07–12:54:44，卡 0,2，ALL_OK）**：生产目录 `pith-train-npu`（与实验副本 md5 一致）直接配 `fla_native_full33` 2 卡 20 步：步时（步 2–20）中位 **1.3370 s**（1.336–1.360，均值 1.3379、标准差 5.3 ms）、峰值 **73.68 GiB**（步 2 起恒定）、6,129 tok/s、loss 12.6736→9.5244、0 failure；与 A/B cand 一致 → 生产树复现确认。证据 `iteration1/logs/prod_n2_latest.log`。

## 4. 参考与证据索引

- 迭代 I 完整报告：[dory2-npu-op1-zero-recompute-report.md](./dory2-npu-op1-zero-recompute-report.md)；归档 `.npu-plan/dory2_fused_evidence/iteration1/`
- 原生 GDN 工程实施规划：[dory2-native-gdn-implementation-plan.md](./dory2-native-gdn-implementation-plan.md)
- N3 融合 gated-RMSNorm 内核设计：[dory2-fused-gated-rmsnorm-kernel-plan.md](./dory2-fused-gated-rmsnorm-kernel-plan.md)
- 当前性能/内存/调度报告：[dory2-npu-compute-comm-memory-scheduling-report.md](./dory2-npu-compute-comm-memory-scheduling-report.md)
- 4 层阶段与 30% 物理上限：[dory2-npu-performance-optimization-report.md](./dory2-npu-performance-optimization-report.md)
- 4 层匹配 profile 与逐 kernel 差分：`.npu-plan/agents/profiler/fresh_logs/`；终稿 `fresh3_REPORT4.md`
- 终态日志：`.npu-plan/dory2_fused_evidence/final3_pith.log`、`final3_fsdp.log`；2 层卡 2,3 失败：`pith2layer_cards23_plain20_mapping_fail.log`
- CommMentor 方法：`C:\code\CommMentor\AGENTS.md`、`skills/training-memory-estimator`、`training-config-optimizer`、`dag-roofline-planner`、`ascend-comm-perf-optimizer`、`ascend-memory-profile-analyzer`
- 代码：`C:\code\pith-train-npu`（生产 worktree，分支 `feat/npu`）；远端 `/home/zh/npu_probe/pith-train-npu`；FSDPTurbo 只读 `C:\code\FSDPTurbo-ultra`。

## 5. 阻塞记录（2026-12-29 17:03 起，连续影响第 6–8 轮）

- **现象**：`177.31.28.1` 的 ICMP 可达、TCP 22 可建立，但 SSH 在收到服务端 `SSH2_MSG_KEXINIT` 后超时（`expecting SSH2_MSG_KEX_ECDH_REPLY`）；15 s 与 60 s ConnectTimeout 均失败，重试多次；疑似节点过载或 sshd/主机异常。
- **无法执行的待办**：① 将本地更新的报告/规划同步远端并核对生产代码 md5；② 归档 4 卡 FSDPTurbo 第 3 次失败日志 `/tmp/fsdp_4card_final4_8step_clean.log`；③ 8 卡 20 步 0L+OP1 稳定性；④ 4/8 卡 FSDPTurbo 同配方对照（`config_4p_final4.yaml`）；⑤ N2 P0/P1 原生 GDN 单调用微基准；⑥ 卡 4,5 干净复测、N3 自定义 AIV 融合立项评估。
- **恢复后第一组命令**：先 `ssh root@177.31.28.1 "uptime; bash /tmp/check_cards.sh"`；同步 `docs/` 与 `dory2_opmem.py`/`dory2_fused.py`/`script_fused.py`/`launch_fused.sh` 并核 md5；随后按 `docs/dory2-native-gdn-implementation-plan.md` §7 的顺序执行。
- **当前安全最优状态（已实测，不依赖远端）**：生产 2 卡 0L+OP1+融合 RMSNorm+relu2 **1.455 s / 77.30 GiB / 5,629 tok/s（20 步，卡 2,3）**；融合 OP1（relu2 前）1.461 s；手动 OP1 回退 1.470–1.474 s；4 卡 0L+OP1+融合 **1.449–1.450 s / 71.33 GiB / 11,298–11,307 tok/s（20/40 步，卡 2–5 与卡 1–4，relu2 前）**；8 卡 1.447 s / 68.35 GiB / 22,643 tok/s（20 步，融合/relu2 前，待复测）；可选 conv-pre 组合 72.48 GiB / 约 1.475 s（2 卡 8 步，融合/relu2 前）。N3 addcmul/lerp 候选已 NPU A/B 判负（1.469 vs 1.469 s、+0.07 GiB），未合入。
- **恢复与更新（19:22–19:35）**：SSH 已恢复；上述待办 ① ② ③ 与 N2 P0 已完成（8 卡 20 步：1.447 s / 68.35 GiB / 22,643 tok/s / 0 failure；FSDPTurbo 失败日志已归档；N2 参考+golden 完成）。剩余：4/8 卡 FSDPTurbo 修正配置（ascendc）干净窗口对照、N2 P1 前向 spike/微基准、卡 4,5 复测、N3 自定义 AIV 内核评估。共享节点外部任务污染已改用干净窗口脚本规避。
