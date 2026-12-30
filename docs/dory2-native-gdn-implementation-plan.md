# Dory2 原生小尺寸 GDN（K=64、V=32、m=3 稀疏）实现规划

> 日期：2026-12-29（19:35 更新）。性质：**工程实施计划**，基于已归档源码审计、CommMentor/roofline 模型与实测 profile；所有收益为模型外推，需按 §6 门禁实测确认。**P0 参考与 golden 已完成**（§4、§8）；SSH 已恢复，生产保持 0L+OP1 不变。

## 1. 目标与量化依据

- 当前瓶颈（0L+OP1，2 卡 profile）：Stage 1,473.2 ms，Computing 1,447.6 ms；其中 **GDN 核心约 604.5 ms**（BwdFinalize 215.7、FwdPrepare 110.1、ChunkFwdH 105.8、BwdDhu 88.2、BwdIntra 48.3、ChunkFwdO 36.4 ms），MatMul 482.6 ms，向量/布局约 300 ms，非计算合计约 26 ms（1.7%）。
- 当前扩展实测（0L+OP1）：2 卡 1.470–1.474 s / 77.30 GiB（20 步）；4 卡 1.455 s / 71.32 GiB / 11,263 tok/s（20 步）；8 卡 **1.447 s（1.444–1.458）/ 68.35 GiB / 22,643 tok/s（20 步，0 failure）**。扩展只提升吞吐与静态显存余量，每卡 MFU 仍约 32.5–33.0%；要提升单卡效率只能靠 N2/N3。
- 现有 `fla_npu` 训练有效几何：chunk64、BF16、**K=128、V=128**（Dory2 实际 K=64、V=32，零填充）；状态 [128,128] 对 [64,32] 为 **8×**，GDN 核心 FLOPs padded/native 约 **4.73×**；m=3 虚拟步中 query/do 仅最后一步非零（2/3 行为零），可再省约 20%，综合约 **5.9× FLOPs** 可减。
- 效率假设 0.45–0.75× 当前 TFLOP/s → GDN 加速 **2.1–3.5×**（604.5 ms → 173–288 ms）；2 卡步时预计 **1.06–1.19 s**，相对 FSDPTurbo 1.5886 s 吞吐 **+30% 级别**；若达到 3.6× GDN（或 2× + 消除重算/向量开销）可逼近步时 −30%。
- 额外收益：A 矩阵（KKT）重算可再省约 6.6 GiB（44 次保留调用 × 151 MB）；native dims 让 transient fwd 张量 2.01→0.63 GB，减少 pad/transpose/ViewCopy（当前约 58 ms 的布局/搬运）与 scratch（约 0.61 GiB）。这些收益与 N2 同期实现，避免重复计收益。

## 2. 现有源码约束（审计证据）

归档源码位于 `.npu-plan/agents/kernel-opt/ref/gdn_src/`（来自 CANN/fla_npu 源码审计）：

- `chunk_gdn_bwd/chunk_gated_delta_rule_bwd_dhu/README.md:104-109`：GVA 约束 `HV % HK == 0`；**当前实现仅支持 K=128**（其他 K 在 tiling 阶段拒绝）；A2/A3/A5 支持 V=128/256，A6 仅 V=128；`chunkSize ∈ {64,128}`；变长模式仅 B=1，cuSeqlens/chunkIndices 同时提供。第 158–160 行再次列明 `K=128`、`V∈{128,256}`。
- `chunk_gdn_bwd/chunk_gdn_bwd_intra/README.md`：A5 支持 `G=HV/HK` 1–16（G>4 仅 BF16）；完整参数/layout 约束见 API 文档。
- `chunk_gdn_fwd/chunk_fwd_h/op_kernel/arch35/chunk_fwd_h_vec.h`：`STATE_ROWS` 由 `FWD_H_STATE_BF16_BYTES` 推导（`:172`），`:241` 有 `constexpr uint16_t ROWS = 128`；`chunk_fwd_o/op_kernel/arch35/chunk_fwd_o_common.h` 同样以 chunk/128 状态布局组织。
- `chunk_gdn_fwd/chunk_gated_delta_rule_fwd_prepare/op_kernel/arch35/*`、`chunk_gdn_bwd/chunk_gated_delta_rule_bwd_finalize/op_host/...validation.h`、`chunk_gdn_bwd/chunk_gdn_bwd_intra/op_host/op_tiling/*`：host 校验与 tiling key 固定 K=128/V=128|256/chunk64|128。
- 现状可用的替代：`fla_npu` 26.11 API 相同；torch_npu 内置 GDN 为推理-only；CANN 9.3.0 的 `FlashGDN` 前向 parity 通过但训练反向不可用（公共 API `NotImplementedError`；persistent 梯度全 NaN；staged 缺 cache/需自备 Akk；且硬编码 128）。**必须自研/改内核**，不能修改共享 `fla_npu`，应采用独立 fork/overlay 构建与 OPP 包。

## 3. 接口与数据布局规格

- Dory2 GDP 几何：`Hk=8`、`Hv=96`、`G=12`、`m=3`、`Dk=64`、`Dv=32`、`chunk=64`、`T_virtual = T × m = 12288`（单文档 T=4096）、BF16、L2 norm 在 kernel 内、GVA；q/k/v 可为 token-major `[T',H,D]` 或 BNSD `[1,H,T',D]`，kernel 内部按 native `[B,Hk/T,Hv,Dk/Dv]` 读；**不得再零填充到 128**（或只做硬件对齐所需的局部 padding，但不能按 128 计算完整状态）。
- 输入：`q [1,T*m,Hk,64]`、`k [1,T*m,Hk,64]`、`v [1,T*m,Hv,32]`、`beta [1,T*m,Hv]`、`log_decay/g [1,T*m,Hv]`（或等价 head-major 布局）、`scale=0.125`、`cu_seqlens`（token 级，kernel 内乘 m；单文档 `None` 走 dense 路径）、`chunk_indices`（变长时）。
- **m=3 精确语义（P0 已核实，`dory2_fused.py:278-320` 与 `dory2.py:150-192`）**：每个 token 展开为 m=3 个虚拟步；`log_decay` 只放在虚拟步 `0::m`（其余为 0，exp(0)=1，即每 token 只衰减一次），`query`/`do` 只放在虚拟步 `m-1::m`，`k/v/beta` 在所有虚拟步；`cu_seqlens` 按 m 放大为 `cu_virtual`。token 级递推 = 每 token 先 `state *= exp(log_decay)`，再做 m 次 rank-1 更新，最后 1 次 query 读出。第一阶段保留完整 virtual 布局以简化实现；第二阶段在 fwd_o/bwd_intra/finalize 跳过 2/3 零 q/do 行（需证明数学等价与梯度一致）。
- 需要保存/导出的中间量（与现有 wrapper 对齐）：`q_hat`/`k_hat`（或 L2 rstd，按需重算）、`A`（KKT 矩阵；native 形状 [1,Hv,NT,chunk,64]？实现时以数学定义为准，不再用 K=128 填充）、`g_out`、beta 等；提供 `A_recompute` 开关（反向重算 KKT），以显存/时间权衡。
- 输出：`o [1,T*m,Hv,32]` 或紧凑 `[T,Hv,32]`（wrapper 只取 `m-1::m`）；反向返回 `dq/dk/dv/dbeta/dg` 与初始状态梯度（dht 目前 wrapper 不用；可先声明不支持 dht）。
- 数值：BF16 输入/输出，关键累加 FP32；与现有 `fla_npu` 在填充几何下的语义一致（零填充通道数学不变），native 结果允许 BF16 舍入级差异，需与 float32 CPU 递推参考对拍。

## 4. 内核改造工作分解（fla_npu 私有 fork / overlay）

> 不修改共享 `/home/zh/pith_dory2_fused/fla_npu` 或 CANN 包；在独立目录 fork，产出私有 OPP 包，由 Dory2 wrapper 通过环境变量切换。优先复用现有 arch35 模板与 tiling 框架。

| 阶段 | 文件/模块（参考 `gdn_src`） | 工作内容 | 验收 |
|---|---|---|---|
| **P0 设计/参考（已完成 19:30）** | `n2_p0/native_gdn_ref.py`、`n2_p0/native_gdn_golden.py` | token 级与虚拟步级 FP32 递推；K=64/V=32/G=12/m=3/L2/dense/varlen；BF16 输入 golden | **token vs virtual：o/dq/dk/dv/dlog_decay/dbeta 全 0.0；native vs padded：o/dq/dk/dv/dbeta 0.0，dg 7.15e-7；varlen 0.0；golden_fp32/golden_bf16/golden_varlen 已生成** |
| P1 前向 Prepare | `chunk_gated_delta_rule_fwd_prepare/` host tiling + arch35 kernel | K=64/V=32 的 tiling key、状态/矩阵 tile、L2 norm、q_hat/k_hat/A/g_out；去掉 K=128 硬校验/固定 tile | 单算子 fwd parity（BF16 vs FP32 ref，rel≤5e-3），shape/state 正确 |
| P2 前向 H/O | `chunk_fwd_h/`、`chunk_fwd_o/` | 状态 [64,32] tile（替代 STATE_ROWS=128），输出 [32] head；GVA Hk8/Hv96；query 稀疏（可选） | 单步/多 chunk fwd parity；微基准 vs 现有 11.3 ms/call |
| P3 反向 Intra/Finalize/Dhu | `chunk_gdn_bwd_intra/`、`bwd_finalize/`、`bwd_dhu/` | 反向 WY/局部梯度、dq/dk/dv/dbeta/dg、dh 扫描；native K/V tile；GVA；A 重算可选；dht 不支持声明 | grad parity vs autograd/FP32 ref（dq/dk/dv/dbeta/dg rel≤1e-2，cos>0.999）；无 NaN |
| P4 m=3 稀疏 | fwd_o/bwd_intra/finalize | 跳过零 q/do 行（2/3）；保持 decay/beta 映射与梯度 scatter 正确 | 与 P3 逐位/容差一致；微基准额外收益≥15% |
| P5 封装/集成 | 私有 OPP 包 + `fla_npu` fork Python wrapper；PithTrain Dory2 wrapper 可选切换（不 vendor） | 构建/加载、版本探测、fallback 到现有 padded kernel；环境变量/配置开关 | 独立环境可复现；PithTrain 导入期阻断/回退明确 |
| P6 端到端 | 2 卡 0L+OP1（或按显存选 1L） | 与现有 1.470 s/77.30 GiB、4 卡 1.455 s 对照；同卡同窗口 8/20 步；loss/grad 短程对账 | 微基准 ≤5.7 ms/call（2×）/≤3.1 ms（3.6×）；端到端≥2% 且超噪声；峰值不升；0 mapping failure |
| P7 扩展 | 4/8 卡/A 重算/更大 seq | 8 卡 20 步、4/8 卡吞吐、长上下文；保持 math parity | tokens/s/MFU、稳定性、复现 |

**资源估算**：若复用现有 arch35 模板与 tiling 框架，约 **6–10 工程周**（1 名熟悉 AscendC/CATLASS 的工程师 + 1 名验证）；若从 FlashGDN DSL 重写，10–16 工程周。风险集中在 chunked GDN 反向（Finalize 占 GDN 时间约 33%）、GVA G=12 的 head 映射、L2/beta 梯度的 BF16 精度、Aag/SMEM 容量与 workspace。第一阶段可只做**前向 native + 反向保持现有 padded kernel** 做部分验证，但不能带来训练加速；必须完整 fwd+bwd 才计入收益。

**P1 前向 spike 备选（未计入收益，先微基准）**：由于 native 状态只有 `Hk=64 × Dv=32 = 2048` 元素（FP32 8 KiB/head，96 heads 合计 768 KiB），可评估"单 kernel 顺序递推 + AIV 向量核"路线：每 head 状态常驻 UB，逐 token 做 decay、k^T S、rank-1 更新、q^T S；优点是无需 chunked WY/A 矩阵、无重算/布局搬运、显存极低；风险是 T=12288 的串行深度与 96 heads 在 AIV 核上的并行度（约 1.5 head/core），以及反向同样串行。该路线与 chunked cube 路线并行做 **1 天微基准 spike**（先只做前向单调用，比较与现有 11.3 ms/call 的差距），若前向显著慢于 chunked 路线则放弃，不影响主线。该段为待验证设想，不计入 2.1–3.5× 估算。

**P1 前置探针结果（2026-12-29 19:48–19:54）**：

- **内置算子排除**：`torch_npu.npu_chunk_gated_delta_rule` 文档仅推理（`L_i≤8`、`Nk,Nv≤64`、`Dk=Dv=128`）；实测文档几何 forward 可跑但 backward 无任何梯度（`dq/dk/dv/dg/dbeta` 全 None，无 autograd kernel 注册警告）；Dory2 几何（T=192、Hv=96、K=64/V=32 与 K=V=128）tiling 失败（561002/EZ1008）。**不可替代训练内核**。
- **当前 padded 单调用基线**：完整 wrapper 等价路径（pad/copy→fwd→scatter dO→bwd→抽梯度，T=4096 tokens/12288 虚拟行）`BNSD` 中位 **11.74–11.75 ms/call**；`BSND` 11.85–11.93 ms 且数值逐位一致（0.0）→ 布局改动无收益，不采用。与 profile 604.5 ms/56≈10.8 ms/call 一致。P1 go/no-go 目标 ≤5.7 ms/call 不变。
- **可复用的安装版源码**：`/home/zh/pith_dory2_fused/fla_npu/opp/vendors/fla_npu_transformer/op_impl/ai_core/tbe/fla_npu_transformer_impl/ascendc/` 下已有 `chunk_gated_delta_rule_fwd`、`chunk_gated_delta_rule_fwd_h`、`chunk_gated_delta_rule_fwd_prepare`、`chunk_gated_delta_rule_bwd_finalize`、`chunk_gated_delta_rule_bwd_dhu`、`chunk_gdn_bwd_intra` 的 arch35 源码，可作为独立 fork/overlay 的直接改造对象（不改共享包）。
- **下一步**：在已验证的私有 fork `/home/zh/npu_probe/fla_npu_native` 中先改 P1 前向 Prepare/H/O 的 K=64/V=32 tiling 与固定 tile（host 校验 + kernel 常量 + UB/L1/L0 布局），用 `n2_p0/golden/golden_fp32.pt` 与 `golden_bf16.pt` 做 tiny parity；同时用 1 天微基准评估 AIV 顺序递推备选。达到单调用 fwd+bwd ≤5.7 ms/call 后再排 P2/P3 完整反向。

### 4.1 私有 fork 构建环境（2026-12-29 20:04 已搭建）

- **源码与缓存**：从节点上的 fla_npu 源码树复制到自有目录 `/home/zh/npu_probe/fla_npu_native`（308 MB：`src` 源码 + `third_party` 缓存，含 abseil-cpp、ascend_protobuf、catlass、eigen、json、makeself、opbase）。不修改共享 `/home/zh/pith_dory2_fused/fla_npu` 与 CANN。
- **环境自检通过**：`bash /tmp/fla_native_envcheck.sh` → `Environment check passed`（CANN 9.3.0、`/home/zh/cann/cann-9.3.0/bin/bisheng`、cmake 3.27.9、gcc/g++、torch 2.11.0+cpu、setuptools 81.0.0；Python 3.11.18 来自 `/root/miniconda3/envs/c00999747`）。
- **构建命令**（未改动源码，先验证管线；仅编 4 个 GDN 前向算子）：

```bash
source /home/zh/cann/cann-9.3.0/set_env.sh
export PATH=/root/miniconda3/envs/c00999747/bin:$PATH
export FLA_NPU_DISABLE_PTH=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
export FLA_NPU_SOC=ascend950
export FLA_NPU_OPS=chunk_gated_delta_rule_fwd,chunk_gated_delta_rule_fwd_prepare,chunk_fwd_h,chunk_fwd_o
cd /home/zh/npu_probe/fla_npu_native && python -B scripts/build_wheel.py --no-progress --build-args='-O3 -j8'
```

- **构建结果（20:04:44–20:12:12，rc=0）**：产出 `flash_linear_attention_npu_a5-26.10.0+verify.dev081e025-py3-none-manylinux_2_34_aarch64.whl`（7.3 MB，sha256 `91f95edf…fcf532`），含 `chunk_gated_delta_rule_fwd`、`chunk_gated_delta_rule_fwd_prepare`、`chunk_fwd_h`、`chunk_fwd_o` 的 ascend950 kernel 二进制；完整日志 `n2_p1/build_full.log`。
- **私有 OPP 验证（20:15–20:18）**：安装到隔离目录 `/home/zh/npu_probe/fla_native_env`（`--no-deps --target`，不覆盖共享包）；以 `PYTHONPATH=/home/zh/npu_probe/fla_native_env`、`ASCEND_CUSTOM_OPP_PATH=<私有>/fla_npu/opp/vendors/fla_npu_transformer`、`FLA_NPU_DISABLE_PTH=1` 运行 GDN 前向（BNSD，padded K=V=128，T=192 与 T=12288）。**与共享 fla_npu 输出逐位一致（o/A/g 的 max_abs=0.0）**；kernel-only 前向 T=12288：私有 **3.675 ms** vs 共享 **3.653 ms**（差 0.6%，噪声级）。证明私有 fork 构建→安装→加载→运行→数值闭环可用，后续可直接在 `/home/zh/npu_probe/fla_npu_native` 改 P1 并重编。证据：`iteration1/n2_p1/`（build.log、envcheck.log、install.log、verify_private.log、verify_shared.log、wheel.sha256、脚本）。

### 4.2 原生维度硬编码清单（源码审计，P1 改造对象）

| 算子/文件 | 硬编码位置 | 当前约束 |
|---|---|---|
| fwd_prepare | `chunk_gated_delta_rule_fwd_prepare/op_kernel/arch35/chunk_gated_delta_rule_fwd_prepare_common.h:68`、`:312` | `kGdnHeadDimK = 128`；K 固定 128 |
| fwd_prepare host | `.../op_host/chunk_gated_delta_rule_fwd_prepare_tiling.cpp:169` | `K != 128 \|\| (V != 128 && V != 256) \|\| chunkSize != 64` 拒绝 |
| fwd_prepare API | `.../op_host/op_api/aclnn_chunk_gated_delta_rule_fwd_prepare.cpp:427` | V∈{128,256} |
| fwd_h | `chunk_fwd_h/op_kernel/chunk_fwd_h_policy.h:40-41` | `FWD_H_K=128`、`FWD_H_V=128`；`chunk_fwd_h_vec.h` STATE_ROWS/ROWS=128 |
| fwd_o | `chunk_fwd_o/op_kernel/chunk_fwd_o_a5_constants.h:16-17` | `CHUNK_FWD_O_A5_K=128`、`V=128`；host `aclnn_chunk_fwd_o.cpp:141` 契约 K=128、V∈{128,256} |
| recompute_w_u_fwd | `.../op_host/op_api/aclnn_recompute_w_u_fwd.cpp:147-148`；`op_kernel/recompute_w_u_fwd_cube.h:88-89` | `K==128`、`V==128\|\|256`；kernel `K=128,V=128` |
| bwd_dhu | `gdn_src/.../bwd_dhu/README.md:104-109,158-160`、`op_host/op_api/aclnn_chunk_gated_delta_rule_bwd_dhu.cpp:262-285` | K=128、V∈{128,256}、chunk∈{64,128} |
| bwd_finalize / bwd_intra | `gdn_src/.../bwd_finalize/...`、`bwd_intra/README.md` | 与 K=128/V=128\|256 绑定；bwd 仅 chunk=64（`aclnn` 报错“chunkSize must be 64”） |
| **复合 fwd arch35（实际训练调用的融合路径）** | `.../chunk_gated_delta_rule_fwd/op_kernel/internal/gdn_common.h:68-71` | 注释“Fused forward uses 128-wide heads for both chunk sizes”；`kDim=128`、`kStateElems=128*128`（K/V 共用同一 128 维，状态 128×128） |
| 复合 fwd HO pipeline | `.../op_kernel/internal/arch35/ho_pipeline_context.h:21-41` | `HO_PIPELINE_K_HEAD_DIM=128`、`V_HEAD_DIM=128`、`V_HEAD_DIM_WIDE=256`；`HoPipelineLayoutEligible` 要求 `kHeadDim==128 && vHeadDim∈{128,256}` |
| 复合 fwd host tiling | `.../op_host/op_tiling/arch35/chunk_gated_delta_rule_fwd_arch35_tiling.cpp:50-56,207,213,292` | `SUPPORTED_K_DIM=128`、`SUPPORTED_V_DIM_128=128`、`TILING_KEY_V128=1`；校验消息 `K=128, V=128/256`；仅 `kDim==128 && vDim==128 && chunk==64` 进入 arch35 快速路径 |
| 复合 fwd kernel 内固定实例 | `.../op_kernel/internal/arch35/chunk_gated_delta_rule_fwd_arch35.cpp:385,429,522,530` | `RunSolvePhase<InputT, 128, ...>`、`DispatchRecompute<InputT, float, 128, true>`、`RunPhase6<..., GDNFwdHTileShapes128>` 等 K/V=128 模板实例 |

**P1 改造评估（20:30）**：`gdn_common.h` 把 K 与 V 合并在同一个 `kDim=128`（状态 `kStateElems=kDim*kDim`），且 arch35 融合路径的 tiling key、HO pipeline eligibility、solve/recompute/fwd_o 模板实例均按 128 实例化。要支持 K=64/V=32，需要把状态/矩阵布局拆成 `K` 与 `V` 两个维度（W/U 形状 [chunk,K]/[chunk,V]、state [K,V]、A/KKT [chunk,chunk] 不变），并同步改 host tiling、arch35 pipeline、arch22 回退路径与 bwd 三算子；不是改几个常量即可。下一步优先做 **P1a：在私有 fork 中新建仅前向的 native K=64/V=32 原型 kernel（可先只覆盖 chunk64 dense 路径）**，用 `n2_p0/golden` 对拍；若 1–2 周内不能达到前向 ≤2 ms/call（对应 fwd+bwd ≤5.7 ms/call 的 go 线），则按计划停止并保留结论。

**P1 算法原型（20:45–20:55，PyTorch，仅作正确性参考）**：`n2_p1/proto/chunked_gdn_proto.py` 用 PyTorch 实现 native K=64/V=32 的 chunked GDN 前向（KKT→`(I+L)^{-1}`→W/U→逐 chunk 状态递推），与 `native_gdn_ref` 的顺序参考对拍：CPU fp32 **max_abs=7.45e-8、rel=2.86e-7**；NPU bf16 矩阵乘（gating/inverse fp32）在 T=192 与 T=12288 均跑通且输出有限。但 **NPU 计时不可用**：`torch.linalg.inv` 对 `[96,192,64,64]` 批矩阵走 CPU/OpenBLAS 回退（大量 OpenBLAS 警告、进程数分钟不结束），且 Python 逐 chunk 循环（192 次）开销大，不能代表 fused kernel 的速度上限。结论：该原型保留为算法/数值参考；真实 kernel 必须像 fla 的 solve_tril 那样在片上用分块三角求解（blocked forward substitution）完成 `(I+L)^{-1}`，不能依赖 `torch.linalg.inv`。后续 P1a 可复用本原型的 KKT/WU/状态递推公式与 golden 做逐段对拍。

结论：P1 不是改一个常量，而是需要同时改 host tiling/校验、kernel 模板 tile、UB/L1/L0 布局与 workspace；fwd_prepare/fwd_h/fwd_o 先做前向，bwd_dhu/finalize/intra 再做反向。`chunk_fwd_o` 与 `recompute_w_u_fwd` 的 V=128 假设会同时影响 U/W 的 nSize 与输出写回（`nV > kGdnHeadDimK` 分支），改 V=32 时需一并处理。

## 5. 与现有优化/路线的关系

- 当前生产：**0 层整层重算 + OP1** 默认（2 卡 1.470–1.474 s / 77.30 GiB；4 卡 1.455 s / 71.32 GiB；8 卡 1.445 s / 68.35 GiB）；`DORY2_OPMEM_CONV_PRE=1` 可选（0L+OP1 组合 72.48 GiB / 约 1.475 s）；BF16 归约、融合 BF16 CE、融合梯度缩放、scratch、gc=4。
- N3 已验证：`addcmul/lerp` 候选 2 卡 NPU A/B **无收益**（基线 1.469 s/77.30 GiB vs 候选 1.469 s/77.37 GiB，loss 首步 12.6650→12.6698），不合并；后续 20–50 ms 向量收益需自定义融合 AIV 内核（gated norm/decay/beta、relu2、conv layout）。
- 35%+ 目标目前唯一量级路径是 N2；N3（自定义融合）与 N2 部分重叠，避免重复计收益。A 重算（省 6.6 GiB）可降低重算层需求，但 0L 已经无重算，主要用于更大 seq/4–8 卡余量。

## 6. 门禁与验证清单

1. **环境**：先验证私有 OPP/fork 可加载、版本/哈希登记；不修改共享 fla_npu/CANN；`bash /tmp/check_cards.sh` 确认卡空闲；`flock /tmp/dory2_perf.lock`。
2. **数值**：CPU FP32 递推参考 → native fwd parity（rel≤5e-3）→ native bwd grads（rel≤1e-2, cos>0.999, ignored/zero rows 正确）→ tiny Dory2 全模型 logits/grad → 完整 4B 前向（对现有 padded 路径，max_abs 目标 ≤ BF16 容差）→ 2 卡 8–20 步 loss/grad-norm。
3. **性能**：单调用 fwd+bwd 微基准（B=1,T=12288,Hk8,Hv96,K64,V32,chunk64,L2,BF16）至少 ≤5.7 ms/call（2×）为 go；≤3.1 ms 为 3.6× 目标；端到端 2 卡同窗口 ≥2% 收益且超噪声；4/8 卡 tokens/s/MFU 提升。
4. **显存**：峰值不超过当前 77.30 GiB（2 卡）/71.32 GiB（4 卡）/68.35 GiB（8 卡）；20 步 0 mapping failure；A 重算单独测峰值/时间。
5. **停止条件**：两轮微基准无显著收益或梯度无法通过；保留全部负结果与版本；不把 FlashGDN 推理前向当作训练可用。

## 7. 当前阻塞与下一轮执行顺序

- **SSH 已恢复（19:22）**：9 个生产文件本地/远端 md5 一致，`docs/` 已同步，FSDPTurbo 4 卡第 3 次失败日志已归档。
- **已完成**：① 8 卡 20 步 0L+OP1（1.447 s / 68.35 GiB / 22,643 tok/s / 0 failure）；② N2 P0 参考 + golden（token/virtual/native/padded/varlen 全对拍）；③ 复核发现旧 4 卡 FSDPTurbo 配置 `chunk_gated_delta_rule: eager` 与 2 卡终态 `ascendc` 不一致，已生成 4/8 卡 × 4 层/0 层重算的 `ascendc` 修正配置（`/tmp/config_{4p,8p}_{4recomp,0recomp}_ascendc.yaml`）并排队干净窗口重测。
- **共享节点新约束**：外部 megamoe 任务（`case_more.py`/`benchflex.py`）随机占满 8 卡并占用 HCCL 16666 端口；并发运行曾出现 step 2 后停滞/步时 2.013 s，已判污染并终止。必须用 `/tmp/wait_and_run_8card.sh`、`/tmp/wait_fsdp_queue.sh` 等干净窗口脚本，污染运行不计证据。
- **下一步顺序**：① 4/8 卡 FSDPTurbo 修正配置对照（4 层与 0 层重算，同卡同窗口 8 步）；② N2 P1 前向 spike/单调用微基准（含 AIV 顺序递推备选），按 ≤5.7 ms/call go/no-go；③ 若 go，启动 P1–P3 内核改造（独立 fork/overlay）；④ 卡 4,5 复测与 N3 自定义 AIV 融合仅在有具体方案时立项。

## 8. 参考与证据

- 本轮 N3 负结果与报告：[dory2-npu-op1-zero-recompute-report.md](./dory2-npu-op1-zero-recompute-report.md)、[dory2-component-min-gap-and-roadmap.md](./dory2-component-min-gap-and-roadmap.md)
- N2 roofline/路线：[.npu-plan/agents/kernel-opt/NATIVE_GDN_ROADMAP.md](</C:/code/pith-train/.npu-plan/agents/kernel-opt/NATIVE_GDN_ROADMAP.md>)
- 源码审计副本：`.npu-plan/agents/kernel-opt/ref/gdn_src/`（含 `chunk_gdn_fwd`、`chunk_gdn_bwd`）；关键约束见 `chunk_gated_delta_rule_bwd_dhu/README.md:104-109`、`:158-160` 与 `chunk_fwd_h_vec.h:172,241`
- 当前 profile：`.npu-plan/dory2_fused_evidence/iteration1/logs/profile_op1/`
- N3 候选与 A/B：`.npu-plan/dory2_fused_evidence/iteration1/patches/vec_fusion_candidate/`、`logs/vec_ab_base.log`、`logs/vec_ab_fused.log`
- N2 P0 参考与 golden：`.npu-plan/dory2_fused_evidence/iteration1/n2_p0/`（`native_gdn_ref.py`、`native_gdn_golden.py`、`native_gdn_ref.log`、`golden/manifest.json`、`golden/golden_{fp32,bf16,varlen_fp32}.pt`）
- N2 P1 前置探针：`n2_p0/probe_builtin_v2.log`、`n2_p0/layout_ab.log`、`n2_p0/n2_probe_builtin_v2.py`、`n2_p0/n2_layout_ab.py`
