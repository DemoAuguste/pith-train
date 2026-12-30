# Dory2.0-4B 在 4 卡 Ascend A5 上的 NPU 适配规划

- 基线日期：2026-12-28
- 工作树：`C:\code\pith-train-npu`，分支 `feat/npu`，基于 `main` `3110943`
- 目标硬件：单机 4 张空闲 Ascend950DT（测试卡 `3,4,6,7`），可用显存约 91.75 GiB/卡
- 运行环境：`/home/zh/npu215`，`torch 2.15.0+cpu`、`torch_npu 2.15.0`、CANN 9.3.0、Python 3.13.18
- 模型：`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`，发布日期 2026-12-20，配置哈希 `7fb26c7c33532b8274c150c00b412e771c2d8cd051cf92dbd269efbda3ee8105`

> **2026-12-29 更新**：阶段 B 的算子复用已落地。PithTrain 已接入与 FSDPTurbo 相同的 `fla_npu` AscendC GDN、AscendC causal_conv1d、`npu_fusion_attention` 与 `npu_rms_norm`；2 卡、`seq=4096`、4 loops 的融合路径已完成 8 步训练，并与 FSDPTurbo 做了同卡同窗口性能对照，详见 [dory2-fused-npu-comparison.md](./dory2-fused-npu-comparison.md)。本文件保留阶段 A 的架构、4 卡显存分析和纯 PyTorch 路径说明；纯 PyTorch 回退在 4K 仍受 8 GiB 状态守卫限制，融合路径不受该守卫限制。

## 0. 结论摘要

| 问题 | 结论 |
|---|---|
| 4 卡能否容纳完整 4B 模型 | **能**。BF16 权重总计 8.23 GB（十进制），FSDP2 在 4 卡上分片；实测短序列单步四卡峰值最大值 42.23 GB，AdamW 第二步四卡峰值最大值 49.98 GB，低于约 91.75 GiB/卡。 |
| 是否已完成 NPU 适配 | **已完成模型、权重加载、4 卡 FSDP2 短序列前反向与 DCP 保存恢复**，774 个权重算子全部加载；4K 训练尚未可用。 |
| 4 卡能否直接做 4K 训练 | **当前不能**。纯 PyTorch GDP 是逐 token 循环；4K 时单个 GDP 层显存守卫估算保留约 12.0 GiB fp32 状态并显式报错；即使去掉守卫，串行计算也不具备可用吞吐。 |
| 尚缺的核心能力 | NPU 上的 Gated DeltaProduct（GDP）训练内核：必须同时支持 Dory2 的 `Dk=64`、`Dv=32`、`Nk=8`、`Nv=96`、`m=3`、分组 key 头和反向传播。 |

因此本阶段交付的定位是：**4 卡完整权重部署与短序列训练功能验证通过；4K 训练需要进入阶段 B 的 GDP 内核工作后才可宣称可用**。

## 1. 模型架构与权重事实

### 1.1 架构

Dory2.0-4B 是稠密混合模型，不是 MoE，因此不需要 EP、专家路由或 all-to-all 专家通信。配置关键字段如下：

| 字段 | 值 |
|---|---|
| `architectures` / `model_type` | `Dory2ForCausalLM` / `dory2` |
| 参数总量 | 4,116,202,816（约 4.12B） |
| 层配置 | 52 个子层：23 个 `linear_attention`（GDP）、6 个 `full_attention`（GQA，无位置编码）、23 个 `mlp`（ReLU²） |
| 分区 | `n_input_layers=14`、`n_recurrent_layers=24`、`n_output_layers=14` |
| 循环 | 24 层循环块重复 `n_recurrent_loops=4` 次，可按配置取 1 至 4 次 |
| 隐藏维度 | `hidden_size=3072` |
| 注意力 | 24 个 query 头、8 个 KV 头、`head_dim=128` |
| MLP | `intermediate_size=12288`，`hidden_act=relu2` |
| GDP | `linear_num_householder=3`；key 8 头 × 64 维，value 96 头 × 32 维；卷积核 4；key 头不重复到 value 头；每 token 先 decay，再做 3 次 Householder delta-rule 更新，最后读取 q |
| 循环条件 | `loop_conditioning_hidden_size=256`、`loop_adapter_rank=256`、`loop_input_mixing=true` |
| 词表 / 位置 | `vocab_size=131072`，`max_position_embeddings=262144`；full attention 无位置编码 |

层类型按分区的分布：

- input 14 层：6 GDP、6 MLP、2 full attention
- recurrent 24 层：11 GDP、10 MLP、3 full attention
- output 14 层：6 GDP、7 MLP、1 full attention

### 1.2 参数构成

按 checkpoint 774 个张量逐 key 求和：

| 类别 | 张量数 | 参数量 |
|---|---:|---:|
| MLP（ReLU²） | 46 | 1,736,441,856 |
| GDP 投影（z/v/k/q/b/a） | 138 | 1,040,056,320 |
| `lm_head` | 1 | 402,653,184 |
| `embed_tokens` | 1 | 402,653,184 |
| GDP `out_proj` | 23 | 217,055,232 |
| 循环条件层 | 380 | 152,272,384 |
| full attention | 24 | 150,994,944 |
| `state_update` | 3 | 9,443,328 |
| `loop_seam` 与 `loop_conditioner` | 13 | 3,358,208 |
| GDP `conv1d` | 23 | 1,036,288 |
| 各类 norm | 76 | 233,472 |
| GDP `A_log`、`dt_bias` | 46 | 4,416 |
| 合计 | 774 | 4,116,202,816 |

权重文件：`model-00001-of-00002.safetensors` 约 5.0 GB、`model-00002-of-00002.safetensors` 约 2.7 GB；索引 `total_size=8,232,405,632` 字节（8.23 GB 十进制）。

### 1.3 代码来源与兼容性

- `transformers 5.27.1` 只有 `dory`（Dory1）实现，没有 `dory2`，`AutoConfig.for_model("dory2")` 失败；因此需要本地配置解析和模型实现。
- 参考语义来自 NeMo Automodel 的 `dory2` 实现（`config.py`、`gdp.py`、`layers.py`、`model.py`、`streams.py`）与 HF 发布的 `config.json`、`model.safetensors.index.json`。
- 独立交叉验证使用 `rishikksh20/dory-2-nvidia` 的 `master` 分支实现；本仓库实现与 NeMo 的 dtype 处理保持一致，同时用该独立实现做严格数值对账。
- `torch_npu` 自带的 `npu_chunk_gated_delta_rule` 仅支持推理，约束为 `Dk=Dv=128`、`Nv<=64`、`L_i<=8`、`Nv` 为 `Nk` 的整数倍，不满足 Dory2 的 `Dk=64/Dv=32/Nv=96`、`m=3`、长序列训练和反向传播需求。

## 2. 4 卡可行性分析

### 2.1 显存估算（PP=1, CP=1, EP=1, DP=4）

设 BF16 权重总字节数为 \(W=8.2324\) GB，FP32 梯度字节数为 \(4 \times 4.1162 = 16.4648\) GB，AdamW 的 FP32 一阶与二阶矩合计约 \(2 \times 4 \times 4.1162 = 32.9296\) GB。

FSDP2 分片后，每卡静态占用（不计激活与通信 workspace）：

| 项目 | 每卡估算 |
|---|---:|
| 分片后的 BF16 参数 | 约 2.06 GB |
| 前反向 all-gather 后完整 BF16 参数 | 约 8.23 GB |
| 分片后的 FP32 梯度 | 约 4.12 GB |
| 分片后的 AdamW FP32 状态 | 约 8.23 GB |
| 粗估静态合计 | 约 22.6 GB |

实测（4 卡，`seq=8`、`mb=1`、`gb=4`、AdamW、4 loops）：

- 第一步在加载 774 个权重算子后完成：四卡峰值最大值（日志对 `max_memory_allocated` 做 all-reduce MAX）`42.23 GB`；
- 第二步（已包含优化器状态）四卡峰值最大值 `49.98 GB`。

实测峰值比粗估静态值高，主要来自激活、FSDP 缓冲区、临时张量和运行期 workspace；但相对单卡约 91.75 GiB 仍有明显余量。**4 卡显存可行性成立**。

### 2.2 并行选择

- **DP=4、PP=1、CP=1、EP=1**。模型是稠密模型，EP 没有意义；当前实现不支持 PP 和 CP，配置分支对 `pp/cp/ep != 1` 显式报错。
- **使用根级 FSDP2**：`prepare` 对整个 `Dory2ForCausalLM` 调用一次 `fully_shard`，设置 `param_dtype=torch.bfloat16`、`reduce_dtype=torch.float32`、`reshard_after_forward=False`。原因是 24 层循环块在一次前向中会被调用 4 次；把整模型作为一个 FSDP 单元可以避免按层分片时在不同 loop 次数下出现 all-gather 次数不匹配，也符合 NeMo 对 `fsdp_root_layers` 覆盖循环块的约束。
- **不启用 CP**：GDP 的跨 token 递归和 conv 需要专门的跨 rank 状态传递与分段前缀和；当前仅支持 `cu_seqlens` 内的单卡序列。
- **不启用 FP8**：当前 Dory2 稠密分支拒绝 `fp8=True`，避免误用不存在的矩阵内核。

### 2.3 序列长度与计算可行性

当前 GDP 是 `_gdp_loop` 纯 PyTorch 参考实现：对每个 token 做 `m=3` 次 fp32 状态更新，对每层、每次 loop 串行执行。实测 4 卡、4 loops、`mb=1`、`gb=4`、单步结果：

| `seq` | 步时 | loss | grad-norm | 峰值显存 | tokens/s（全局） |
|---:|---:|---:|---:|---:|---:|
| 8 | 4.125 s | 15.3774 | 195.7165 | 42.23 GB | 8 |
| 32 | 8.622 s | 14.6467 | 131.7126 | 42.25 GB | 15 |
| 64 | 15.370 s | 14.0781 | 155.7329 | 42.25 GB | 17 |
| 4096 | **未完成** | — | — | — | — |

4K 时，每个 GDP 层需要保留的 fp32 状态估算为：

\[
4 \times (m+1) \times T \times H_v \times D_k \times D_v
= 4 \times 4 \times 4096 \times 96 \times 64 \times 32
= 12,884,901,888\ \text{bytes} \approx 12.0\ \text{GiB}
\]

`_gdp_loop` 的显存守卫阈值为 8 GiB，因此 4K 在第一个 GDP 层就显式抛出：

```text
RuntimeError: Dory2 torch GDP would retain ~12.0 GiB of fp32 states;
use a shorter sequence or an NPU GDP kernel
```

该失败发生在完整权重加载之后，属于**有意的能力边界保护**，不是 NPU 通信或 OOM 问题。即使未来移除守卫，逐 token 串行循环在 4K 下的计算时间也不可接受；正确路径是阶段 B 的 NPU GDP 训练内核。

## 3. 实施设计

### 3.1 文件与职责

| 文件 | 作用 |
|---|---|
| `pithtrain/models/dory2.py` | Dory2 本地配置、RMSNorm、SDPA 因果注意力、ReLU² MLP、GDP、循环条件、loop seam、state update、完整模型与权重初始化 |
| `pithtrain/modules/hf_converters/dory2.py` | Dory2 HF checkpoint 转换器；处理 checkpoint 根级 `model.` 前缀映射 |
| `pithtrain/modules/hf_converters/_registry.py` | 注册 Dory2 转换器，保持在转换器列表首位 |
| `pithtrain/modules/training.py` | `load_model_config` 兼容无 transformers 实现的 Dory2；新增 Dory2 稠密 FSDP2 分支；按需加载 HF 权重或随机初始化 |
| `pithtrain/modules/fsdp.py` | `configure_fsdp` 在根级包装时兼容 `model.model.layers` |
| `pithtrain/tasks/pretrain_lm.py` | 合成数据词表大小改走 `load_model_config`，避免依赖 `AutoConfig` |
| `examples/pretrain_lm/dory2-4b-npu/script.py` | 4 卡 Dory2-4B 冒烟/训练入口；可配置序列长度、步数、checkpoint 目录 |
| `examples/pretrain_lm/dory2-4b-npu/launch.sh` | AIV、卡号、默认模型路径与启动脚本 |
| `tests/npu/tiny_dory2/` | tiny 配置、单卡 CPU/NPU 对照、4 卡启动冒烟、DCP 保存恢复冒烟、第三方参考前向对照 |
| `tests/npu/dory2_checkpoint_parity.py` | 完整 4B checkpoint 与第三方参考的 CPU logits 对照 |

### 3.2 模型与权重对齐

- 参数名称按 HF checkpoint 设计：`model.embed_tokens`、`model.layers.N.norm`、`model.layers.N.mixer.*`、`model.layers.N.loop_conditioning.*`、`model.norm_f`、`model.loop_conditioner`、`model.loop_seam`、`model.state_update`、`lm_head`。
- `Dory2Converter` 的 `plan_param` 同时尝试原始 key 与去掉 `model.` 前缀的 key；PithTrain 通用 loader 以无前缀 key 规划，因此 774 个算子全部命中，没有未映射 key 警告。
- 权重加载采用流式 safetensors 拷贝到 FSDP2 分片参数；加载日志显示两个 shard 分别 380 与 394 个算子。
- `Dory2ForCausalLM.forward` 返回 `(batch, seq, vocab)` logits；最终投影直接对 `[batch, seq, hidden]` 调用 `lm_head`，避免 FSDP2 根模块返回 view tensor 的警告。

### 3.3 Dory2 语义要点

- **GDP**：投影 `z/v/k/q/b/a` 后，`v/k/q` 经深度卷积和 SiLU；q、k 做 L2 归一化；每 token 的 decay 为 `-exp(A_log) * softplus(a + dt_bias)`；状态形状按 `(value_heads, key_dim, value_dim)`；每个 token 先乘 decay，再做 `m` 次 `S += k (beta * (v - S^T k))^T`；仅用 q 读取一次；最后经过 `silu(z)` 门控的分组 RMSNorm 和 `out_proj`。
- **分组 key 头**：key 头 8 个、value 头 96 个，采用 `repeat_interleave(12)` 映射到 value 头；不将 key 头当作 value 头重复计数。
- **循环**：input 14 层只执行一次；recurrent 24 层重复 `num_loops` 次；output 14 层使用进度 1 的条件向量；每个 recurrent 层和 output 层都带 `loop_conditioning`；`loop_seam.entry` 从第二次 loop 才使用；`loop_seam.exit` 的首 loop gate 基线为 1，其余为 0。
- **状态更新**：`state + sigmoid(proj(loop_input)) * softplus(base_alpha_raw) * (new_state - state)`。
- **注意力**：SDPA、causal、GQA、无位置编码；按 `cu_seqlens` 逐文档切片；支持 batch 内多条序列。
- **初始化**：`A_log=0`、`dt_bias=1`、norm 权重为 1、循环条件 heads 与 seam heads 为 0、`base_alpha_raw=0`，其余线性/卷积/embedding 用 `initializer_range` 正态初始化；与 NeMo 初始化规则一致。

### 3.4 边界与错误处理

- `Dory2` 分支要求 `pp=cp=ep=1`，否则抛出 `ValueError`；要求 `fp8=False`，否则抛出 `NotImplementedError`；要求 recipe 提供 `prepare`，否则提示调用 `fully_shard`。
- GDP 纯 PyTorch 路径在梯度开启且单层保留状态估算超过 8 GiB 时抛出 `RuntimeError`，并明确提示改用更短序列或 NPU GDP 内核；这只在需要反向时触发，不改变前向诊断能力。
- 不实现 generation cache、CP、FP8、PP、专家并行；不使用其他人的 `FSDPTurbo`/`fla_npu` 工作区代码作为依赖。
- CUDA 默认路径保持不变；Dory2 分支只在 `model_type == "dory2"` 时进入。

## 4. 分阶段实施计划

### 阶段 A：模型接入与 4 卡短序列部署验证（已完成）

目标：在没有 Dory2 transformers 实现的前提下，完成模型、权重加载与 4 卡 FSDP2 短序列闭环。

工作项与验收：

1. 解析 `config.json`，校验层分区、头数整除关系、MLP 激活与 untied embedding。
2. 实现 GDP、attention、MLP、循环条件、loop seam、state update 与完整模型。
3. 注册 Dory2 converter，加载 774 个权重算子。
4. tiny 单卡 CPU/NPU 前反向对照；tiny 4 卡 `launch` 单步；完整 4B 4 卡单步。
5. 独立数值对照：tiny 与第三方实现同权重 logits；完整 4B checkpoint 在 FP32 下同权重 logits。
6. DCP 保存与恢复：完整 4B 4 卡保存 step、恢复后跑下一步，并与不中断运行对照。
7. 记录短序列性能与 4K 守卫行为，明确未完成项。

验收结果见 `docs/dory2-npu-implementation-status.md`，阶段 A 通过，4K 训练明确不在阶段 A 的能力范围。

### 阶段 B：NPU GDP 训练内核（核心缺口，下一步）

目标：让 Dory2 的 GDP 在 NPU 上具备**训练用前向与反向**，解除 4K 的显存守卫和串行瓶颈。

内核契约：

- 输入：`q [T, Nk, Dk]`、`k [T*m, Nk, Dk]`、`v [T*m, Nv, Dv]`、`log_decay [T, Nv]`、`beta [T*m, Nv]`、`cu_seqlens [B+1]`；
- 输出：`out [T, Nv, Dv]`，训练时需要反向；
- 固定 Dory2 形状：`Nk=8, Nv=96, Dk=64, Dv=32, m=3`；q/k 先做 L2 归一化，缩放 `1/sqrt(Dk)`；每个 token 的 decay 只在 token 起点生效，随后连续做 `m` 次 Householder/delta-rule 更新；q 只在最后一步读取；key 头按 `repeat_interleave(Nv/Nk)` 映射到 value 头，不使用 Megatron 风格的 `repeat_interleave` 后重复计数；
- conv1d 与 SiLU 可以单独走现有 NPU 卷积路径；若融合进内核，须明确输入布局、状态边界和 packed sequence 语义；
- 支持 packed `cu_seqlens`；训练时保持必要的 fp32 状态累积，但输出 dtype 与模型一致。

可行路线：

1. **虚拟序列映射到 chunked Gated Delta Rule**：参考 NeMo `_gdp_fla` 的做法，将每个 token 的 `m` 次更新展开为 `T*m` 的虚拟序列；`key/value/beta` 直接按 `T*m` 展开，`q` 仅在每 token 的最后一步非零，`log_decay` 仅在第一步非零，`cu_seqlens` 乘 `m`。用支持分组 key 头（或显式展开 key 头）的 chunked GDN 内核实现前向/反向。
2. **候选后端评估**（按优先级，逐个验证，不把未安装或未验证的能力当作可用）：
   - `fla-core 0.6.2` / `flash-linear-attention 0.6.2` + `triton-ascend 3.6.0.post3`：核对是否支持 `Dv=32`、`Nv=96`、`Dk=64`、分组 key 头、训练反向与 Ascend 后端；不要只看版本号，须检查实际 kernel 约束和运行日志。
   - MindSpeed/Triton-Ascend 的 GDN 训练内核：若支持上述几何与 `m` 展开，优先复用，减少新内核维护成本。
   - 远端 `FSDPTurbo`/`fla_npu` 的 AscendC GDN 代码仅作为只读参考；`fla_npu` 未安装到 `/home/zh/npu215`，且其现有形状约束（若有）须核对；不得修改 `/home/zh/dory2_work` 下他人文件。
   - `torch_npu.npu_chunk_gated_delta_rule` 仅推理且 `Dk=Dv=128`、`Nv<=64`、`L_i<=8`，不能直接用于 Dory2 训练。
3. **适配层**：在 `pithtrain/models/dory2.py` 增加能力查询与 NPU 分支；只有内核前后向均验证通过才在 NPU 上启用；CUDA 保留现有路径。不要在非 Dory2 模型上引入通用插件抽象。

验收标准：

- 数值：与 `_gdp_loop` 在同一输入、同一 dtype 下对照，覆盖 `seq` 8/32/64/512、batch 1/2、packed `cu_seqlens`、`m=1/2/3`、全部 23 个 GDP 层的实际权重形状；前向误差在预先设定的 BF16/FP32 阈值内，反向梯度与 `_gdp_loop` 的余弦相似度/相对误差达到约定阈值；
- 训练闭环：4 卡、实际 Dory2-4B、4 loops、`seq=4096`、`mb=1`、`gb=4` 能完成至少 1 step，loss 有限，无 8 GiB 守卫，无 OOM/HCCL 异常；
- 性能：记录随 `seq` 增长的步时、tokens/s 和峰值显存；与当前 token-loop 在可达短序列上做同配置 A/B，给出实测加速比；不对未测的 4K 绝对吞吐作承诺；
- 回归：`tests/test_import_layers.py`、tiny CPU/NPU、独立参考对照、DCP 保存恢复、至少两个 loop 次数与 packed 序列用例全部通过；CUDA 侧需在 GPU 节点补回归后才能合并。

### 阶段 C：长上下文、性能与交付收尾（阶段 B 之后）

1. 4K/8K 端到端性能与显存标定；按需加入激活重算、分块或 FSDP 缓冲优化。
2. 评估 CP：GDP 的跨 rank 状态、conv 历史与循环块多次调用需要专门设计，未实现前保持 `cp=1` 显式限制。
3. 补齐真实语料/真实 prompt 的质量验证；当前所有 4 卡结果基于 synthetic token，仅证明机制与权重加载，不代表语言质量。
4. 验证 PyTorch/HF 权重导出路径（当前只验证 DCP 保存恢复，不宣称已支持 HF 导出）。
5. 移除或收紧临时的 8 GiB 守卫（以 NPU 内核能力为准），统一 CUDA/NPU 的兼容性测试与发布说明。

## 5. 风险与对策

| 风险 | 影响 | 对策 |
|---|---|---|
| `fla-core`/Triton-Ascend 对 `Dv=32`、`Nv=96`、分组 key 头的训练支持不足 | 阶段 B 需要自研或修改内核 | 先做最小形状探针与反向探针；只读核对 kernel 约束；必要时回退到显式展开 key 头或虚拟序列布局 |
| GDP 反向需要保存的状态量仍过大 | 4K 仍 OOM | 采用 chunked 扫描/重算，分块保存状态；先在 seq 512/1024 标定峰值再升 4K |
| FSDP2 根级循环块调用与 loop 次数变化 | 集合通信不匹配或死锁 | 保持根级 `fully_shard`；混合 loop 次数训练需单测覆盖；不按层拆 FSDP |
| 共享 A5 卡被其他人的任务占用 | 测试结果不可比或 OOM | 每轮先查 `npu-smi info`；记录占用；不把受干扰的步时当基线 |
| 第三方独立实现与 NeMo 的 BF16 累加/卷积精度不同 | 逐位对比出现非零差异 | FP32 做严格语义对照；BF16 只作为参考并报告差异来源；以 NeMo 的 dtype 处理为规范 |
| 尚未做 CUDA 回归 | 可能影响其他模型 | 阶段 A 只新增 `model_type=dory2` 分支；合并前在 GPU 节点运行现有测试与至少一个既有模型的短跑 |

## 6. 复现命令

远端环境（`/home/zh/npu215`）：

```bash
source /home/zh/cann/ascend-toolkit/set_env.sh
source /home/zh/cann/nnal/atb/set_env.sh
export PATH=/home/zh/npu215/bin:/usr/bin:/bin:$PATH
export ASCEND_RT_VISIBLE_DEVICES=3,4,6,7
export HCCL_OP_EXPANSION_MODE=AIV
cd /home/zh/npu_probe/pith-train-npu

# tiny 单卡 CPU/NPU 前反向
python tests/npu/tiny_dory2/smoke.py

# tiny 4 卡 PithTrain 单步
torchrun --standalone --nproc-per-node=4 tests/npu/tiny_dory2/launch_smoke.py

# 完整 Dory2-4B 4 卡单步（短序列）
DORY2_MODEL_DIR=/home/zh/dory2_work/hf/Dory2-4B-BF16 \
DORY2_SEQ=8 DORY2_STEPS=1 \
torchrun --standalone --nproc-per-node=4 examples/pretrain_lm/dory2-4b-npu/script.py

# tiny 与第三方参考对照（CPU）
DORY2_REF_SRC=/home/zh/dory2_work/ref_rishik/src python tests/npu/tiny_dory2/ref_parity.py

# 完整 checkpoint FP32 对照（CPU，较慢）
DORY2_MODEL_DIR=/home/zh/dory2_work/hf/Dory2-4B-BF16 \
DORY2_REF_SRC=/home/zh/dory2_work/ref_rishik/src \
DORY2_DTYPE=float32 DORY2_SEQ=8 DORY2_LOOPS=1,4 DORY2_THREADS=64 \
python tests/npu/dory2_checkpoint_parity.py
```

本地 worktree 同步与卡片约定见状态文档。4K 目前应预期在第一个 GDP 层收到守卫错误；阶段 B 完成后才更新该预期。

## 7. 参考资料

- 模型页面：<https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16>
- 模型配置：<https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16/raw/main/config.json>
- NeMo Automodel Dory2：<https://github.com/NVIDIA-NeMo/Automodel/tree/main/nemo_automodel/components/models/dory2>
- NeMo Automodel GDP 参考：<https://raw.githubusercontent.com/NVIDIA-NeMo/Automodel/main/nemo_automodel/components/models/dory2/gdp.py>
- 独立参考实现：<https://github.com/rishikksh20/dory-2-nvidia>
- NeMo 项目主页：<https://research.nvidia.com/labs/nemotron/dory2.0/>
