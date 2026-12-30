# Dory2.0-4B 融合 AscendC 算子的 PithTrain 接入与 FSDPTurbo 性能对照

> **更新说明（2026-12-29）**：本文件 §6–§9 保留的是 10:59 之前的 **5 层重算旧基线**（PithTrain 1.651 s vs FSDPTurbo 1.587 s）。随后完成的 BF16 梯度归约、融合 BF16 cross-entropy、4 层重算、host patch2 与 scratch 复用，使 PithTrain 终态达到 **1.561 s / 75.65 GiB**（同卡对比 FSDPTurbo 终态 1.5859 s / 79.87 GiB）；同时已证明 30% 目标受 GDN 内核物理上限阻挡。完整分析、优化清单、失败项与 30% 条件测算见 [dory2-npu-performance-optimization-report.md](./dory2-npu-performance-optimization-report.md)。下文旧基线仅作历史对照；当前默认重算层为 `[30,32,35,37]`，归约 dtype 默认 BF16。

- 日期：2026-12-29
- 工作树：`C:\code\pith-train-npu`（分支 `feat/npu`，基线 `main` `3110943`，未提交）
- 对照仓库：`C:\code\FSDPTurbo-ultra`（只读分析；未修改）
- 环境：`/home/zh/npu215`，Python 3.13.18、`torch 2.15.0+cpu`、`torch_npu 2.15.0`、CANN 9.3.0
- 共享算子包：从 `/root/miniconda3/envs/m4_2card_v211/lib/python3.11/site-packages/fla_npu` 复制到 `/home/zh/pith_dory2_fused/fla_npu`，通过 `PYTHONPATH` 与 `ASCEND_CUSTOM_OPP_PATH` 使用；未修改该包
- 测试卡：2 张 Ascend950DT；最终同窗口对照使用卡 `1,2`（此前诊断使用卡 `0,1`、`3,4`，已在结果中注明）

## 1. 目标与判定口径

目标分三步：

1. 只读分析同事在 FSDPTurbo 中完成的 Dory2 NPU 适配，包括模型改动、底层算子调用、FSDP 单元划分、重算与训练配置。
2. 在当前 PithTrain 代码仓接入**同样的底层算子**（AscendC GDN、AscendC causal_conv1d、`npu_fusion_attention`、`npu_rms_norm`），保持 CUDA/CPU 路径不变，并保证融合路径与参考语义一致。
3. 在**相同卡数、相同输入形状、相同超参数**下比较两个框架的训练步时与峰值显存。

对照口径：

- 卡数：2 卡。同事的 FSDPTurbo Dory2 终态报告与调优结果均在 2 卡上取得（`seq=4096`、micro-batch 1、4 loops、2 卡合计 8192 token/step）；本报告按该口径复测，不把 4 卡基准与 2 卡终态混在一起比较。
- 模型：官方 `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` 全部 774 个张量、BF16、4.116B 参数、4 次循环。
- 优化器/调度：AdamW，`lr=2e-5`、`betas=(0.9,0.95)`、`eps=1e-8`、`weight_decay=0`，CosineAnnealingLR 到 `2e-6`。
- 步时口径：记录每步 `step-time`，比较第 2–8 步中位数（第 1 步包含首次编译、权重加载与初始化，不纳入稳态）；同步记录峰值显存。
- 数据口径：两侧都是随机 token 合成数据；FSDPTurbo 使用固定均匀随机 token，PithTrain `benchmark=True` 使用按 step 变化的 Zipf 分布 token。两者的 token 数、序列长度、层执行次数完全一致，但 loss 数值不可直接横向比较；步时和显存比较仍成立。真实数据收敛与质量仍是未验证项。

## 2. 同事 FSDPTurbo 实现剖析

### 2.1 模型与底层算子

模型实现位于 `fsdp_turbo/models/nvidia/dory2/`，核心算子调用：

| 模块 | FSDPTurbo 调用 | 关键契约 |
|---|---|---|
| GDP 递归 | `fsdp_turbo.ops.chunk_gated_delta_rule` → `fla_npu.ops.ascendc.chunk_gated_delta_rule_fwd/bwd` | 每 token 展开为 `m=3` 个虚拟 step：`log_decay` 只放首 step、`query` 只放末 step、`key/value/beta` 按 `T*m` 展平；`cu_seqlens` 乘 `m`；`K=64→128`、`V=32→128` 零填充；BNSD head-major 输入、token-major 输出；原生 GVA（8 key 头服务 96 value 头），不复制 q/k；autograd 只保存未填充紧凑 V；`use_qk_l2norm_in_kernel=True`；`chunk_size=64`；`output_final_state=False`；不支 `dht` |
| GDP 因果卷积 | `fsdp_turbo.ops.causal_conv1d` → `fla_npu` AscendC `causal_conv1d` / `causal_conv1d_bwd` | 11264 通道 depthwise conv，kernel=4，SiLU；`x=[B,T,C]`、`weight=[K,C]`、`conv_states=[B,K-1,C]`；先转置后 pad；权重从 `conv1d.weight [C,1,K]` 转为 `[K,C]` |
| Full attention | `fsdp_turbo.ops.flash_attn.causal_flash_attention` → `torch_npu.npu_fusion_attention` | BNSD、`sparse_mode=3` 因果模式、24 query 头；8 KV 头先 `repeat_interleave(3)` 到 24；无 RoPE、无位置编码；2048×2048 bool 掩码占位 |
| RMSNorm | `fsdp_turbo.ops.rms_norm` → `torch_npu.npu_rms_norm` | FP32 归一化，输入 dtype 下乘权重；覆盖层 norm、`norm_f`、`entry_norm` |
| ReLU² MLP、gated group RMSNorm、gates | 纯 PyTorch | 未接入自定义融合核；gated group RMSNorm 语义与通用 `rms_norm_gated` 不同，保持纯 torch |

### 2.2 FSDP 与显存策略

- **31 个 FSDP 单元**：`embed_tokens`、输入层 `0..13`、输出层 `38..51`、`lm_head` 各自成单元；root 单元保留共享循环块 `14..37`、`loop_conditioner`、`loop_seam`、`state_update`、`norm_f`。共享循环块仅 all-gather 一次，避免 4 次 loop 重复 gathered。
- **BF16 主参数**：模型在 `torch.set_default_dtype(torch.bfloat16)` 下从 meta 构造，参数与 AdamW 状态均为 BF16；这是 2 卡 4K 能容纳的关键。
- **部分重算**：终态只重算 `model.layers.30/32/35/37` 四个 GDP 层，其余层保留激活；峰值显存 `79.87 GiB`。
- **FSDP SUM 归约**：`--fsdp-sum` 调用 `set_force_sum_reduction_for_comms(True)` 与 `set_gradient_divide_factor(1.0)`，避免 reduce-scatter 内的除法。
- **预取**：配置 `num_to_forward_prefetch=1`、`num_to_backward_prefetch=1`；最终报告中 prefetch 0/0、2/2 与 1/1 的差异在 0.2% 内。
- **报告终态**：2 卡、`seq=4096`、4 loops、8 步稳态中位 `1.5966 s`、`5131 tok/s`、峰值 `79.87 GiB`、`MFU_spec 40.80%`、`MFU_meas 29.67%`。报告本身指出 AscendC GDN 只支持 `K=128`、`V=128/256`，Dory2 的 `K=64`、`V=32` 必须零填充，带来额外 Vector 计算与显存，是 `MFU_meas` 未达 40% 的主要原因。

本报告在本机重新加载 `C:\code\FSDPTurbo-ultra` 的工作树代码（同步到远端临时目录，原目录只读使用）并在 `npu215` 下复测，避免仅引用历史报告：

- FSDPTurbo 终态（4 层重算）：8 步中第 2–8 步 `1.6407, 1.5862, 1.5859, 1.5870, 1.5860, 1.5868, 1.5873 s`，中位 **`1.5868 s`**，峰值 **`79.87 GiB`**。
- FSDPTurbo 相同 5 层重算计划 `[28,30,32,35,37]`：第 2–8 步 `2.3837, 1.6078, 1.6058, 1.6043, 1.6039, 1.6040, 1.6070 s`，中位 **`1.6058 s`**，峰值 **`76.88 GiB`**。
- 在原始 `m4_2card_v211`（torch 2.11）中复测终态 4 步：`1.7393 / 1.6053 / 1.5989 s`，与本机 `npu215`（torch 2.15）结果一致，说明后续 PithTrain 与 FSDPTurbo 的差异不是 torch 2.15 环境本身造成的。

## 3. PithTrain 接入规划

### 3.1 分层与边界

- **算子层**：PithTrain 的 `kernels/` 仍是 CUDA 内核库，不把 NPU 依赖写入 `kernels/`；新增 `pithtrain/operators/dory2_fused.py`，只在 Dory2 的 NPU 路径被调用。`fla_npu` 与 `torch_npu` 均在函数内惰性导入，CUDA/CPU 环境导入 Dory2 模型不依赖它们。
- **模型层**：`pithtrain/models/dory2.py` 的 `_fused_ok(x)` 仅在 `x.device.type == "npu"`、dtype 为 BF16/FP16 且 `fla_npu` 可导入时返回 True；其余情况继续走已验证的纯 PyTorch 参考路径（包括 FP32 tiny 对拍）。不引入模型注册表/Plugin 抽象。
- **训练层**：只改 Dory2 分支与 `configure_fsdp` 的层查找；Dory2 参数改为 BF16 主参数（与 FSDPTurbo 对齐）；保留 `install_side_grads`；不改变其他模型路径。
- **外部依赖**：`fla_npu` 不 vendor 到仓库；由运行环境提供，通过 `PYTHONPATH` 与 `ASCEND_CUSTOM_OPP_PATH` 指向复制出的 `/home/zh/pith_dory2_fused/fla_npu`。启动脚本 `launch_fused.sh` 集中设置这些路径。

### 3.2 需要解决的具体问题

1. **GDP 语义与布局**：Dory2 的 `m=3` 展开、分组 key 头、L2 norm、decay 位置和 query 读取位置必须与 NeMo/FSDPTurbo 一致；AscendC 核需要 K/V 通道零填充，输出和梯度必须裁回原维度。
2. **卷积 layout**：`fla_npu` 的 causal conv 返回 `[B, head_num=1, T, C]`，backward 接收 `y` 为该四维布局、`x` 为 `[B,T,C]`；PithTrain 的 `conv1d.weight` 是 `[C,1,K]`，需转为 `[K,C]`。
3. **Packed 边界与 host 同步**：PithTrain 模型用 `cu_seqlens` 表示 batch 内文档边界；若保留在 NPU 上并每层 `.tolist()`，每个 GDP/conv/attention 调用都会触发设备到主机同步。规划中将其改为 CPU 边界张量，并在单文档时走 dense GDN 路径。
4. **显存**：PithTrain 原 Dory2 分支默认在 FP32 下从 meta 构造参数，FSDP 混合精度只做计算 cast，参数和 AdamW 状态仍为 FP32，导致 2 卡第二步 OOM；必须改为 BF16 主参数。
5. **重算与分配器悬崖**：4 层重算时 PithTrain 峰值 `79.87 GiB`，接近 NPU 分配器上限，出现多次 `expandable_segments: memory mapping failed ... 20971520 bytes`，部分 step 退化到 4–7 秒；需要选择稳定重算集合，不能只看未 OOM。
6. **FSDP 归约语义**：PithTrain `configure_fsdp` 设置 `gradient_divide_factor(1.0)`，但未设置 `set_force_sum_reduction_for_comms(True)`；FSDPTurbo 的 `--fsdp-sum` 两者都设置。为对齐口径，在 PithTrain recipe 中对所有 FSDP 单元设置 force-sum。

## 4. 实施落地

### 4.1 代码改动

| 文件 | 改动 |
|---|---|
| `pithtrain/operators/dory2_fused.py` | 新增；AscendC GDN（含虚拟 `T*m` 展开、GVA、K/V 填充、紧凑 V、autograd 前反向）、AscendC causal_conv1d、`npu_fusion_attention`、`npu_rms_norm`；`ascendc_available()` 惰性探测 |
| `pithtrain/models/dory2.py` | NPU BF16/FP16 时按需调度融合算子；`Dory2RMSNorm`、`Dory2Attention`、`Dory2GatedDeltaProduct` 的 `_causal_conv`/forward 增加融合分支；`cu_seqlens` 改为 CPU 张量；增加 `use_checkpoint` 与 `run_layer`，支持部分 decoder 层激活重算 |
| `pithtrain/modules/training.py` | Dory2 分支在 `torch.set_default_dtype(training.PARAM_DTYPE)` 下从 meta 构造 BF16 参数；保留 `install_side_grads`；HF/恢复分支逻辑不变 |
| `examples/pretrain_lm/dory2-4b-npu/script_fused.py` | 新增；2 卡融合终态配方：官方权重、BF16、4 loops、`seq=4096`、`mb=1`、`gb=world_size`、AdamW（0.9/0.95、wd 0、lr 2e-5）、CosineAnnealingLR、FSDP 单元拆分、force-sum、旧默认重算 `[28,30,32,35,37]`（已更新为 `[30,32,35,37]`） |
| `examples/pretrain_lm/dory2-4b-npu/launch_fused.sh` | 新增；集中设置 PYTHONPATH、fla_npu OPP 路径、2 卡、AIV、ring、任务队列、显存分配器、DORY2 环境变量 |
| `tests/npu/tiny_dory2/test_fused_ops.py` | 新增；四个融合算子前反向与纯 PyTorch 对拍 |
| `tests/npu/tiny_dory2/test_fused_model.py` | 新增；tiny Dory2 BF16 整模型 CPU vs NPU 融合路径对拍（含重算层反向） |
| `tests/npu/tiny_dory2/launch_fused.py` | 新增；2 卡 tiny 的最终 FSDP 单元拆分 + 部分重算冒烟 |
| `tests/npu/dory2_fused_full_parity.py` | 新增；完整 4B 权重 PithTrain 融合 vs FSDPTurbo 模型 logits 逐位对账 |

未修改 `C:\code\FSDPTurbo-ultra` 下任何文件；未修改 `/home/zh/dory2_work` 下 checkpoint 或他人工作目录；未把 `fla_npu` 二进制或 FSDPTurbo 代码复制进 PithTrain 仓库。

### 4.2 关键实现说明

- **GDP**：`dory2_gdn` 生成 `virtual_query`（仅每个 token 的最后一步为 query）和 `virtual_decay`（仅第一步为 decay），`cu_seqlens` 乘 `m`；单个连续序列（`[0, T]`）时传 `cu_seqlens=None` 走 dense 路径，与 FSDPTurbo 模型一致；多文档 packed 时传 `cu_seqlens` 列表。
- **紧凑 V**：`_ChunkGatedDeltaRule.forward` 只把未填充 V 存入 `ctx.save_for_backward`，调用 kernel 前在函数内 pad，反向后再裁回；避免每层 autograd 保存填充后的 4 倍 V。
- **布局**：q/k/v 在 wrapper 中先 `transpose(1,2)` 为 head-major，再对 q/k pad 到 128；`npu_fusion_attention` 统一 BNSD；causal conv 以单文档 `[1,S,C]` 调用。
- **RMSNorm**：融合路径调用 `torch_npu.npu_rms_norm`；纯 torch 路径保持 Dory2 原始 `fp32 归一化 → cast 回输入 dtype → 乘 weight` 语义。
- **重算**：`use_checkpoint` 只标记 recipe 指定的层，`Dory2Model.forward` 对这些层使用 `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`；旧基线为 5 层 `[28,30,32,35,37]`（当前默认已改为 4 层 `[30,32,35,37]`，见更新说明）。
- **BF16 主参数**：这一项是 2 卡 4K 能否完成的必要条件。修改前 FP32 主参数在第二步反向 OOM（`Tried to allocate 2.00 GiB ... 88.37 GiB already allocated`）；改为 BF16 后同配置完成 8 步。

## 5. 数值验证

### 5.1 算子级对拍（单卡 NPU，BF16 输入，纯 PyTorch 参考）

| 算子 | 前向最大绝对/相对误差 | 反向梯度 | 结论 |
|---|---|---|---|
| GDP（packed 2 文档，T=8，m=3，Hk=8，Hv=96，Dk=64，Dv=32） | `6.1e-5` / `4.98e-3`，cosine `0.999991` | dq/dk/dv/ddecay/dbeta 相对 `3.6e-3~1.23e-2`，cosine `≥0.999981` | PASS |
| causal_conv1d（C=11264，K=4，packed 2 文档） | `2.44e-4` / `4.20e-3`，cosine `0.999996` | dx/dw 相对 `4.0e-3~5.6e-3`，cosine `0.999995` | PASS |
| full attention（24Q/8KV，S=64，D=128） | 最大绝对差 `0`，cosine `1.0` | dq/dk/dv 最大绝对差 `0` | PASS |
| RMSNorm（H=3072，S=16） | `1.56e-2` / `3.36e-3`，cosine `0.999996` | dx 相对 `1.56e-2`，dw 相对 `3.7e-3` | PASS |

### 5.2 整模型对拍

- **tiny Dory2（BF16）CPU 参考 vs NPU 融合路径**（2 batch × 16 token、2 loops、含一层重算）：logits 最大绝对差 `4.04e-3`、相对 `5.90e-3`、cosine `0.999992`；反向 97 个参数梯度全部有限，梯度范数比 `npu/cpu = 1.00022`。
- **完整 4B checkpoint（BF16）PithTrain 融合 vs FSDPTurbo 模型**：相同 checkpoint、相同 8-token 输入、4 loops，单卡 NPU；logits shape `(1,8,131072)`，`max_abs=0`、`mean_abs=0`、`cosine=1.000000`、top-1 一致率 `1.000`。这说明两框架的模型结构、循环语义、融合算子布局/填充/紧凑 V/attention/RMSNorm 调用在完整权重下逐位一致，后续步时差异来自框架/调度层而非模型计算语义。

## 6. 性能实测

### 6.1 同卡同窗口 2 卡 8 步对照（卡 1,2；`torch 2.15`/Python 3.13/同一 fla_npu）

| 口径 | 框架 / 重算层 | 第 2–8 步步时（s） | 中位步时（s） | 峰值显存（GiB） | 备注 |
|---|---|---:|---:|---:|---|
| 相同 5 层重算计划 | PithTrain，`[28,30,32,35,37]` | 1.689, 1.649, 1.654, 1.651, 1.651, 1.648, 1.648 | **1.651** | **75.88** | 无 mapping failure；默认配方 |
| 相同 5 层重算计划 | FSDPTurbo，`[28,30,32,35,37]` | 2.384, 1.608, 1.606, 1.604, 1.604, 1.604, 1.607 | **1.606** | **76.88** | 第 2 步有共享机抖动；第 3–8 步 1.604–1.608 |
| 各框架自身终态 | FSDPTurbo，`[30,32,35,37]` | 1.641, 1.586, 1.586, 1.587, 1.586, 1.587, 1.587 | **1.587** | **79.87** | 同事最终推荐配置 |
| 各框架自身稳定配置 | PithTrain，`[28,30,32,35,37]` | 同上 | **1.651** | **75.88** | 4 层重算在 PithTrain 触发分配器悬崖，见 §6.3 |

换算：

- 相同 5 层重算下，PithTrain 中位步时比 FSDPTurbo 高 **约 2.8%**（`1.651` vs `1.606`），峰值低 **1.0 GiB**。
- 各框架自身最优/稳定配置下，PithTrain 中位步时比 FSDPTurbo 终态高 **约 4.0%**（`1.651` vs `1.587`），峰值低 **4.0 GiB**。
- 吞吐：`8192 token/step`；PithTrain 约 `4963 tok/s`（日志约 `4971 tok/s`），FSDPTurbo 终态约 `5163 tok/s`；与同事报告的 `5131 tok/s` 同量级。
- 按同事报告的名义 `F_train=49.781 GFLOP/token` 与 `MFU_spec` 分母 `313 TFLOPS/卡` 折算：PithTrain `≈39.5%`，FSDPTurbo 终态 `≈41.0%`（同事报告 `40.80%`）。该换算为公式推导，不是 PithTrain 上的 profiler 实测；`MFU_meas` 未在 PithTrain 侧测量。

### 6.2 4 卡补充对照（同一 5 层重算计划，卡 4,5,6,7）

为覆盖此前 4 卡部署场景，另在 4 张空闲卡上复测了相同 5 层重算计划的融合路径（两侧均为 `seq=4096`、`mb=1`、每卡一个样本，4 卡合计 16384 token/step、8 步）：

| 框架 | 第 2–8 步步时（s） | 中位步时（s） | 峰值显存（GiB） | 吞吐（tok/s） |
|---|---|---:|---:|---:|
| PithTrain | 1.642, 1.632, 1.629, 1.630, 1.629, 1.631, 1.628 | **1.630** | **70.13** | 约 **10,051** |
| FSDPTurbo | 1.701, 1.601, 1.605, 1.601, 1.598, 1.602, 1.609 | **1.602** | **71.13** | 约 **10,225** |

4 卡、相同 5 层计划下 PithTrain 中位步时比 FSDPTurbo 高约 **1.7%**，峰值低约 **1.0 GiB**；4 卡相对 2 卡主要提升吞吐（约 2 倍 token/s）并降低每卡显存。两侧均在卡 4,5,6,7 上运行；FSDPTurbo 4 卡最终 4 层重算配置未单独复测，不纳入此表。4 卡 8 步 PithTrain loss 从 `12.6100` 降到 `10.2272`，全程有限。

### 6.3 PithTrain 4 层重算的分配器悬崖（负结果）

- `DORY2_RECOMPUTE_LAYERS=30,32,35,37`（与 FSDPTurbo 终态相同）：峰值 `79.87 GiB`，在 step 1 后/forward 阶段反复出现 `expandable_segments: memory mapping failed with OOM on device ... while trying to map 20971520 bytes (free: ~0.3 GiB)`；4 步实测 `2.2–2.5 s / 6.7–7.8 s / 3.7–4.1 s` 不稳定，不能作为稳态性能。
- 把重算集合扩为 5 个 GDP 层 `[28,30,32,35,37]`：峰值降至 `75.88–76.88 GiB`，8 步中不再出现 mapping failure，步时稳定在 `1.648–1.689 s`，中位 `1.651 s`。多出的一层重算带来约 0.07–0.08 s 的代价，但消除了 4–7 s 的分配器退化，因此 PithTrain 默认采用 5 层。
- 尝试过关闭 `install_side_grads`、`AdamW foreach=False`、仅 `set_force_sum_reduction_for_comms(True)`：均未消除 4 层配置的 mapping failure；节省显存的关键仍是多重算一层。
- 尝试过在 PithTrain 中按 FSDPTurbo 方式设置 `set_modules_to_forward_prefetch` / `set_modules_to_backward_prefetch`（1/1），但在首步前向 all-gather 触发 HCCL AICPU 异常（`RunAicpuEpMemTableInit`，error 11003）；该尝试未作为最终配置，预取对剩余 2.8% 差异的影响标为 **UNVERIFIED**。

### 6.4 残留差异归因

在模型语义逐位一致、相同卡/相同 `fla_npu`/相同 torch 2.15 环境、相同 5 层重算计划下，PithTrain 仍比 FSDPTurbo 慢约 2.8%。已排除：

- 不是 torch 2.15 与 2.11 的环境差异：FSDPTurbo 在 `npu215`（torch 2.15）下同样得到 `1.5868 s` 终态中位步时。
- 不是模型/算子语义差异：完整 4B 融合前向 logits 逐位一致；算子级前反向误差在 BF16 容差内。
- 不是 BF16 主参数缺失：PithTrain 已改为 BF16 主参数，否则会 OOM。
- 不是 force-sum 缺失：PithTrain 配方已显式设置 `set_force_sum_reduction_for_comms(True)`。

尚未隔离的候选：FSDPTurbo 的 1/1 预取（PithTrain 尝试时遇到 HCCL AICPU，未在最终配置启用）、PithTrain `install_side_grads` 的逐参数 hook 开销、`clip_grad_norm`/loss 在模型外计算与 FSDPTurbo 训练步骤的调度差异、以及 FSDPTurbo 自带的优化器/调度器封装。上述归因未做单变量隔离，按 **UNVERIFIED** 记录，不能把 2.8% 全部归因于某一项。

## 7. 边界与未验证项

- **4K 状态**：2 卡与 4 卡融合路径均已实际完成 8 步，loss 有限（2 卡 PithTrain step 1 `12.6654` → step 8 `10.2019`；4 卡 `12.6100` → `10.2272`）；纯 PyTorch 回退路径在 4K 仍会被 8 GiB GDP 状态守卫阻止（`dory2_4b_seq4096.log` 为旧纯 torch 证据）。4 卡融合路径仅验证相同 5 层重算计划与 8 步，4 卡 FSDPTurbo 终态 4 层配置未单独测；4 卡纯 torch 短序列阶段 A 结果保留在旧文档。
- **真实语料**：两侧性能均来自 synthetic token；PithTrain 使用 Zipf 分布、FSDPTurbo 使用固定均匀随机 token，loss 不可横向比较；真实文本上的收敛、下游质量、SFT 效果未验证。
- **CUDA 回归**：本机无 GPU；Dory2 新增融合分支只在 `device.type == "npu"` 且 BF16/FP16 且 `fla_npu` 可用时进入，CUDA 仍走原纯 PyTorch 路径；合并前仍应在 GPU 节点复跑既有测试与至少一个既有模型短跑。
- **并行模式**：仅 `pp=cp=ep=1, dp=2`；未实现 CP/PP/EP/FP8/generation cache/HF 导出；4 卡融合部署未测。
- **共享机**：卡 `1,2` 在最终窗口内三次运行（PithTrain 10:22、FSDPTurbo rec5 10:23、FSDPTurbo final 10:25）均无其他任务占用；但共享机存在波动，第 2 步偶有 1.6–2.4 s 抖动；步时对比以第 2–8 步中位与连续稳定段为准，单次结果不能当作绝对性能承诺。
- **默认依赖路径**：`launch_fused.sh` 假设 `fla_npu` 位于 `/home/zh/pith_dory2_fused/fla_npu`；换机器需调整 `DORY2_FUSED_PKG_ROOT` 并设置 `ASCEND_CUSTOM_OPP_PATH`，否则 `ascendc_available()` 为 False，模型退回纯 PyTorch 路径（4K 会触发显存守卫）。

## 8. 复现命令

远端环境准备（2 卡）：

```bash
source /home/zh/cann/ascend-toolkit/set_env.sh
source /home/zh/cann/nnal/atb/set_env.sh
export PATH=/home/zh/npu215/bin:/usr/bin:/bin:$PATH
export PYTHONPATH=/home/zh/npu_probe/pith-train-npu:/home/zh/pith_dory2_fused
export ASCEND_CUSTOM_OPP_PATH=/home/zh/pith_dory2_fused/fla_npu/opp/vendors/fla_npu_transformer:${ASCEND_CUSTOM_OPP_PATH:-}
export ASCEND_RT_VISIBLE_DEVICES=1,2
export HCCL_OP_EXPANSION_MODE=AIV HCCL_ALGO=ring TASK_QUEUE_ENABLE=1 MULTI_STREAM_MEMORY_REUSE=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
cd /home/zh/npu_probe/pith-train-npu
```

旧基线复现：PithTrain 融合 2 卡 8 步（5 层重算，`DORY2_RECOMPUTE_LAYERS=28,30,32,35,37 DORY2_REDUCE_DTYPE=fp32`）：

```bash
export DORY2_MODEL_DIR=/home/zh/dory2_work/hf/Dory2-4B-BF16
export DORY2_SEQ=4096 DORY2_STEPS=8 DORY2_GB=2
torchrun --standalone --nproc-per-node=2 examples/pretrain_lm/dory2-4b-npu/script_fused.py
```

或使用 `bash examples/pretrain_lm/dory2-4b-npu/launch_fused.sh`（先 source CANN，卡号通过 `CARDS` 覆盖）。

FSDPTurbo 终态 2 卡 8 步（临时同步目录；原始 `C:\code\FSDPTurbo-ultra` 只读）：

```bash
export PYTHONPATH=/home/zh/pith_dory2_fused/FSDPTurbo-ultra:/home/zh/pith_dory2_fused
cd /home/zh/pith_dory2_fused/FSDPTurbo-ultra/examples/nvidia_dory2
torchrun --nnodes=1 --nproc_per_node=2 --master_addr=127.0.0.1 --master_port=29915 \
  train.py --config config_2p_final.yaml --synthetic-data --max-steps 8 --fsdp-sum
```

FSDPTurbo 5 层重算对照：把 `--config` 换成 `/home/zh/pith_dory2_fused/config_2p_final_rec5.yaml`。

数值自检：

```bash
# 四算子前反向对拍（单卡）
python tests/npu/tiny_dory2/test_fused_ops.py
# tiny BF16 整模型 CPU/NPU 对拍（单卡）
python tests/npu/tiny_dory2/test_fused_model.py
# 完整 4B 与 FSDPTurbo 模型逐位对拍（单卡）
python tests/npu/dory2_fused_full_parity.py
```

## 9. 历史结论与后续（已被性能优化报告取代）

- PithTrain 已完成与 FSDPTurbo 相同的底层算子接入：AscendC GDN（含 GVA、K/V 零填充、紧凑 V）、AscendC causal_conv1d、`npu_fusion_attention`、`npu_rms_norm`；完整 4B 融合前向与 FSDPTurbo logits 逐位一致。
- 在相同 2 卡、`seq=4096`、4 loops、相同 5 层重算计划下，PithTrain 稳态中位 **`1.651 s`**，FSDPTurbo **`1.606 s`**，PithTrain 慢约 **2.8%**，峰值显存低 **1.0 GiB**。按各自最优/稳定配置，PithTrain **`1.651 s`/`75.88 GiB`**，FSDPTurbo 终态 **`1.587 s`/`79.87 GiB`**，PithTrain 慢约 **4.0%**、峰值低 **4.0 GiB**。
- 4 卡补充对照（同一 5 层重算计划）：PithTrain 中位 **`1.630 s`/`70.13 GiB`**，FSDPTurbo **`1.602 s`/`71.13 GiB`**，PithTrain 慢约 **1.7%**、峰值低 **1.0 GiB**；4 卡吞吐约为 2 卡的 2 倍。
- PithTrain 在 4 层重算时存在分配器碎片化悬崖，5 层重算是当前实际可用的显存-性能折中；FSDPTurbo 4 层终态依赖其自身的显存/分配模式。
- 后续优先级：在 PithTrain 中安全验证预取（需解决/绕过 HCCL AICPU 异常），隔离剩余约 1.7–2.8% 差异；补真实语料/真实质量验证、CUDA 回归与 PithTrain checkpoint 保存恢复验证；`MFU_meas` 与 profiler 对账需在 PithTrain 侧单独测量。
