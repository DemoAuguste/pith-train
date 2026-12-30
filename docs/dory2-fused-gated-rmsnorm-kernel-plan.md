# N3 融合 gated-group RMSNorm 内核设计（AscendC AIV，前向+反向）

> 日期：2026-12-29。性质：**工程实施设计（未开工内核）**；基于当前生产 OP1（`pithtrain/operators/dory2_opmem.py`）与实测成本。收益为实测成本减去理论下限的外推，需按 §6 门禁验证。当前生产为 PyTorch 级融合（`npu_rms_norm` + `npu_rms_norm_backward`，默认开启）。

## 1. 动机与量化依据

- 当前生产 OP1（融合 `npu_rms_norm`，2026-12-29 21:31 实测，真实几何 T=4096、D=3072、group=384、BF16）：**前向+反向 0.940 ms/调用**，每步 56 次调用 → **约 52.6 ms/步**（占 2 卡 1.461 s 的约 3.6%）。
- 该算子理论访存下限：读 x/gate/do（3×25.2 MB）+ 写 dx/dgate（2×25.2 MB）+ dw（12 KB）+ rstd（0.13 MB）≈ **125.8 MB/调用**；按实测向量带宽 ~1.6 TB/s 估算约 **0.08 ms/调用 → 约 4.5 ms/步**。当前 0.94 ms/调用中约 0.86 ms 是 FP32 中间张量的多次读写与内核启动开销。
- 目标：前向+反向单内核融合后 ≤ **0.45 ms/调用（≤25 ms/步）**，即相对当前再省 **≥25 ms/步（约 1.7%）**；理想 0.2–0.3 ms/调用（11–17 ms/步，省 2.5%–3%）。按门禁“收益 ≥2% 或内核数明确下降且数值/峰值无回退”验收。

## 2. 数学定义（与 `dory2_opmem.py` 参考完全一致）

输入：`x`、`gate` 形状 `[T, D]`（BF16，T=4096、D=3072），`weight` 形状 `[D]`（BF16 或 FP32），`group G=384`，`eps=1e-5`。组数 `NG = D/G = 8`，总组数 `M = T*NG = 32768`。

前向（FP32 计算，输出 BF16）：
```
h_j     = x_j * silu(gate_j)                 # silu(g)=g*sigmoid(g)
rms_g   = rsqrt(mean_{j in g}(h_j^2) + eps)  # 每组 384 个元素
y_j     = h_j * rms_g
out_j   = (y_j * weight_j)  -> BF16
```
保存：`x`、`gate`、`weight`（原始低精度）与 `rstd`（FP32，`[M]` 或 `[T,NG]`，共 32768×4B=128 KB/调用）。

反向（输入 `do` 形状 `[T,D]` BF16）：
```
dy_j    = do_j * weight_j
mean_g  = mean_{j in g}(dy_j * y_j)
dh_j    = rms_g * (dy_j - y_j * mean_g)
dx_j    = dh_j * silu(gate_j)                         -> BF16
dsilu_j = sigmoid(gate_j) + silu(gate_j)*(1 - sigmoid(gate_j))
dgate_j = dh_j * x_j * dsilu_j                        -> BF16
dw_j    = sum_{t=0..T-1} do_{t,j} * y_{t,j}           # FP32，[D]
```
注意：`dw` 是对 token 维归约；`dgate` 需要 `x`、`gate`；`dx` 需要 `silu(gate)`。

## 3. 内核方案（AIV 向量核，不依赖 Cube）

### 3.1 前向 `fused_gated_group_rmsnorm_fwd`

- **任务划分**：以“组”为单位，共 M=32768 组；每 AIV 核循环处理若干组（静态 stride 或按核数均分）。每组 384 个元素（BF16 768 B），远小于 UB（192 KB），可一次载入多组（如 8 组 = 6 KB/张量）。
- **UB 布局（单组）**：`x` 384 BF16、`gate` 384 BF16、`weight` 384 BF16（或按组索引缓存 8 组权重共 6 KB）、`h`/`silu`/`sig`/`y` 等 FP32 中间各 1.5 KB；双缓冲两组约 < 30 KB。
- **计算**：`DataCopy` 载入 x/gate → `Cast` 到 FP32 → 向量 `Exp`/`Add` 求 sigmoid 与 silu → `Mul` 得 h → `Mul`+`ReduceSum` 求组平方和（384 元素）→ `Muls`+`Adds`+`Rsqrt` 得 rms → `Mul` 得 y → `Mul` weight → `Cast` 到 BF16 → `DataCopy` 写回；同时写 `rstd`（FP32，每组 1 个值，或每 token 8 个）。
- **尾块**：M=32768 恰为 8 的倍数，无尾块；通用实现仍需处理任意 T（M=T*NG）的尾组。
- **输出**：`out [T,D]` BF16、`rstd [M]` FP32。

### 3.2 反向 `fused_gated_group_rmsnorm_bwd`

- **任务划分**：以 token 块 × 组 为单位；每个 AIV 核处理连续 token 区间（如 64 tokens × 8 组 = 512 组），对每个元素计算 dx/dgate 并累加 `dw_partial`（FP32 [D] 或 [NG,G]）。
- **dw 归约**：两种方案，优先确定性两阶段：
  1. 每个核把本核 token 区间的 `dw_partial`（[D] FP32 = 12 KB）写到 workspace `[num_cores, D]`（64×12 KB = 768 KB）；
  2. 第二个小 kernel（或尾核）对各核 partial 求和得到 `dw [D]` FP32。避免 atomic 的不确定性。
- **UB 布局**：每组载入 x/gate/do（各 768 B）、weight（768 B）、rstd（4 B），FP32 中间若干（每个 1.5 KB）；处理 8 组一批约 40–60 KB，可双缓冲。
- **计算**：`dy = do*w`；`mean = mean(dy*y)`（y = h*rms，h 由 x、gate 重算）；`dh = rms*(dy - y*mean)`；`dx = dh*silu`；`dsilu = sig + silu*(1-sig)`；`dgate = dh*x*dsilu`；`dw_partial += do*y`；输出 dx/dgate（BF16）与 dw（FP32）。
- **重算**：h/y 由 x、gate、rstd 在片上重算，不额外保存大张量（仅 rstd 128 KB/调用）。

### 3.3 接口与注册

- 算子名建议：`fused_gated_group_rmsnorm_fwd` / `fused_gated_group_rmsnorm_bwd`（或一个带 `is_backward` 的 op）。
- 形状：`x/gate/out [T,D]` BF16（或 FP16），`weight [D]` BF16/FP32，`rstd [T*NG]` FP32，`group G`、`eps` 为属性；T、D、G 在 host tiling 中校验（D % G == 0，G 为 8 的倍数且 ≤ 1024，`NG = D/G` 为 8 的倍数且 ≤ 64，D ≤ 4096；`NG % 8 == 0` 是内核按行 32 B 对齐写 `rstd` 的要求；真实 Dory2 D=3072、G=384、NG=8 满足）。
- 注册路径：在私有 fork `/home/zh/npu_probe/fla_npu_native` 的 `fla/ops/ascendc/` 下新增 op 目录（op_proto/op_host/op_kernel/CMakeLists），按仓库 `docs/agents/04-算子开发.md` 与 `scripts/opgen` 模板；在 `torch_custom/fla_npu/csrc/src/` 增加 `stable_<op>.cpp` 并在 `stable_ops.cpp` 包含、在 `fla_npu/ops/ascendc/_stable.py` 增加 op 表与 Python 入口；`scripts/build_wheel.py` 以 `FLA_NPU_OPS=...` 只编该 op + 依赖，产出私有 wheel 安装到隔离目录（不污染共享 `fla_npu`）。
- PithTrain 接入：`dory2_opmem.py` 新增环境变量 `DORY2_OPMEM_RMSNORM_KERNEL=1`（默认 0，验证通过后改默认 1），调用私有 op 的 Python 入口；不可用/非 NPU 时回退当前 `npu_rms_norm` 融合路径，再回退手动路径。

## 4. 工作分解

| 阶段 | 内容 | 验收 |
|---|---|---|
| K0 | CPU golden（可直接复用 `gated_group_rms_norm_reference` 与现有 OP1 测试） | 前向/反向公式与现有参考逐位或 rel≤1e-6（FP32） |
| K1 | 前向 op：op_proto/op_host/op_kernel + stable 适配 + Python 入口；只编前向 | tiny（T=256,D=3072,G=384）前向对拍 rel≤1e-4；T=4096 数值有限 |
| K2 | 反向 op（含 dw 两阶段归约） | dx/dgate rel≤1e-4、dw rel≤1e-5；与参考梯度对拍 |
| K3 | 微基准 | 单调用 fwd+bwd ≤0.45 ms（目标 ≤0.3 ms）；对照当前 0.94 ms |
| K4 | 接入 PithTrain（隔离副本）+ 同卡 2 卡 20 步 A/B | 步时 ≥2% 收益（或内核数明确下降且数值/峰值无回退）；loss 在基线噪声内；峰值不升（额外 rstd 7 MB/步） |
| K5 | 4/8 卡复测与默认开关切换 | 4/8 卡 20 步 0 failure；文档与证据归档 |

## 5. 风险与约束

- AscendC 向量 API（Cast/Silu/ReduceSum/Rsqrt/DataCopy 对齐）与 384 非 2 的幂对齐：需按 64/128 元素对齐分块并处理余数；参考 `fla_npu` 现有 vector 内核的 UB 对齐写法。
- `dw` 跨 token 归约的确定性与 workspace 大小；避免 atomic 以保证可复现。
- 稳定 ABI 注册与 build hash 校验（`stable_ops.cpp`、`_stable.py` 表）；构建一次约 7–10 分钟，需预留迭代时间。
- 精度：FP32 计算、BF16 输出；需保证与当前融合 OP1 的差异在 BF16 舍入级（当前 out rel 1.27e-5、dx 1.18e-5、dgate 1.78e-5）。
- 与 N2 的边界：本内核只覆盖 OP1（gated RMSNorm），不改 GDN；N2（GDN 原生 K=64/V=32）仍是 604.5 ms 的最大杠杆，两条线互不依赖。

## 6. 证据与现状

- **K0 已完成（2026-12-29 21:40）**：`iteration1/n3_rmsnorm/golden/` 生成 `golden_small.pt`（T=256，9.5 MB）与 `golden_full.pt`（T=4096，151 MB），含 `x/gate/weight/do/rstd/out/dx/dgate/dw` 与几何元数据；显式公式与生产参考 `gated_group_rms_norm_reference` 对拍：small out rel 2.2e-6、dx 2.6e-5、dgate 4.4e-5；full out rel 1.1e-5、dx 1.2e-5、dgate 1.6e-5；dw 1.6e-3（参考 dw 为 BF16 舍入，golden 保留 FP32 dw）。生成脚本 `iteration1/n3_rmsnorm/n3_rmsnorm_golden.py`。
- **模板研究**：`iteration1/n3_rmsnorm/template_ref/` 为 fla_npu 最小自定义算子 `kda_gate_cumsum` 的完整结构（op_def、tiling.h/cpp、op_api、aclnn、op_kernel、stable 适配），将作为 K1 克隆模板；构建发现通过 `fla/ops/ascendc/**/CMakeLists.txt` 自动枚举 op 名（`scripts/check_build_ops.py`），新 op 需同时接入 `stable_ops.cpp`、`torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py`、`__init__.py` 与 `scripts/check_packaged_wheel_api.py` 的 ASCENDC_NAMES。
- 当前 OP1 实测：`iteration1/logs/op1_cost.log`（0.940 ms/call，×56 = 52.6 ms/step；理论访存下限 125.8 MB/call）。
- 当前融合 OP1 的 parity/A-B/生产验证：`iteration1/logs/op1rms_*.log`、`pith_{2,4}card_*op1rms*.log`；报告 §4 第 16 条。
- N3 已有结论：PyTorch 级 `addcmul/lerp` 端到端收益 ≤1.5 ms（微基准：残差 39.2→28.0 µs、lerp 47.1→30.5 µs、modulate 无收益），低于门禁，不重排；`A` 重算（约 6.6 GiB）与更大 seq 余量相关，可单独评估。

## 7. K1 前向内核实现进展（2026-12-29 22:10）

- **已实现并构建**：私有 fork `/home/zh/npu_probe/fla_npu_native` 新增算子包 `fla/ops/ascendc/gdn/gdn_preprocess/fused_gated_group_rmsnorm_fwd/`（op_def、tiling、op_api/aclnn、AIV-only kernel）与 stable 适配 `stable_fused_gated_group_rmsnorm_fwd.cpp`；已在 `stable_ops.cpp`、`torch_custom/fla_npu/fla_npu/ops/ascendc/_stable.py`、`__init__.py`、`scripts/check_packaged_wheel_api.py` 注册；以 `FLA_NPU_OPS=fused_gated_group_rmsnorm_fwd` 构建成功（wheel 3.2 MB，sha256 `170ecaee…e83231`），安装到隔离环境 `/home/zh/npu_probe/fla_native_env2` 后可调用 `fla_npu.ops.ascendc._stable.npu_fused_gated_group_rmsnorm_fwd(x, gate, weight, group, eps)`。
- **数值对拍（NPU，golden_small T=256、D=3072、G=384）**：out max_abs 3.906e-3、rel **8.59e-6**；rstd max_abs 7.15e-7、rel **6.58e-8**（BF16/FP32 舍入级）→ **K1 数值正确**。首次运行 NaN 的根因是 `WholeReduceSum` 的 `srcRepStride` 单位（32B block）应为 `64/8=8` 而非 `384/8=48`，已修正。
- **性能现状（v1，未达目标）**：T=4096 前向 **0.338 ms**，而当前生产 PyTorch 融合前向（`npu_rms_norm` + 逐元素）为 **0.170 ms**。v1 按“组”循环（32768 组 / 64 核 = 512 组/核），每组 4 次小 DMA + 4 字节 `DataCopyPad` 写 rstd + 多个屏障，**DMA 次数与同步开销主导**，向量算力未发挥。
- **v2 优化计划（下一步）**：
  1. **按行/多行批处理**：一次 `DataCopy` 载入整行 `D=3072`（或 B 行 = B×D）的 x/gate，权重在 Init 载入一次常驻 UB；输出与 rstd 也按整块写（rstd 每行 NG=8 个值 = 32 B，按行或按 B 行一次写）。
  2. **组归约批量化**：用 shape-based `ReduceSum<float, Pattern::Reduce::AR, true>(dst, src, {rows*NG, G}, true)` 一次得到多组平方和，避免逐组 `WholeReduceSum`；或按 64 元素 chunk 归约后批量合并。
  3. **减少屏障/DMA**：MTE2/V/MTE3 用事件标志（`HardEvent::MTE2_V`、`V_MTE3`）与双缓冲替代 `PipeBarrier<PIPE_ALL>`；`Muls` 按组广播 rstd 时避免逐组同步。
  4. 目标：前向 ≤0.10–0.12 ms（生产 0.170 ms），随后实现反向（dx/dgate 按行批处理，dw 用每核 `[D]` FP32 累加 + 确定性 partial 归约），目标 fwd+bwd ≤0.35–0.45 ms（当前 0.940 ms）。
- **构建/注册经验**：新 op 目录被 CMake 自动枚举（`GLOB_RECURSE` `fla/ops/ascendc/**/CMakeLists.txt`）；`stable_ops.cpp` 需加 include + `m.def(kSchema_…)` + `m.impl("npu_…", boxed_adapter<run_…>)`；`_stable.py` 加同名 Python 包装；`__init__.py` 的 `_ASCENDC_OPS` 加入 op 名；`at_shim::kFloat` 用于输出 FP32 分配；`allocate_sizes({t*ng}, kFloat, x_meta)` 构造 rstd 形状。每次构建约 5–8 分钟。

## 8. K1 v2 与 K2 反向（2026-12-29 23:00–23:40）

### 8.1 K1 v2：按行批处理的前向（已验证）

- 重写为**整行一次 DataCopy**（D=3072，BF16 6 KB），权重在 `Init` 中一次载入并转 FP32 常驻 UB（12 KB）；每行 x/gate/out 各 1 次 DMA，rstd 每行 8 个 FP32（32 B）1 次写。
- 组归约改用 shape-based `ReduceSum<float, Pattern::Reduce::AR, true>(dst, src, {NG, G}, true)`（头文件 `adv_api/reduce/reduce.h`，随 `kernel_operator.h` 引入），一次求出 8 组平方和；同步用 `HardEvent::V_S`/`S_V` 事件替代大部分 `PIPE_ALL`。
- **数值对拍**（T=256、D=3072、G=384）：out max_abs 3.906e-3、rel **7.37e-6**；rstd max_abs 9.54e-7、rel **6.55e-8**。
- **性能**：T=4096 前向 **0.1138 ms**（10 次中位，样本 0.0974–0.1304），较生产 PyTorch 融合前向 0.170 ms 快约 33%。

### 8.2 K2 反向（已构建、对拍通过）

- 新增算子包 `fla/ops/ascendc/gdn/gdn_preprocess/fused_gated_group_rmsnorm_bwd/`（op_def/tiling/op_api/aclnn/AIV kernel/stable 适配）并在 `stable_ops.cpp`、`_stable.py`、`__init__.py`、`check_packaged_wheel_api.py` 注册；`_stable.py` 包装 `npu_fused_gated_group_rmsnorm_bwd(x, gate, weight, do, rstd, group) -> (dx, dgate, dw)`，内部创建 `dw_partial [64, D]` FP32、返回 `dx, dgate, dw_partial.sum(dim=0)`。
- **内核实现**：按行批处理；每行载入 x/gate/do/rstd → FP32 重算 silu/sig/h → `y = h*rstd` → `dy = do*w` → `mean = ReduceSum<AR>([NG,G])` → `dh = rstd*(dy - y*mean)` → `dx = dh*silu`、`dgate = dh*x*dsilu` → `dwAccum[D] += do*y`；循环结束后每核写 `dw_partial[coreIdx*D]`；`dw` 的跨核求和由 `dw_partial.sum(dim=0)` 完成（确定性两阶段）。
- **构建问题与修复**：`libcust_opapi.so` 链接报 `MakeContiguous` / `CheckParams` 重复定义。根因是这两个 `aclnn_*.cpp` 把匿名命名空间放在 `extern "C" { ... }` 块内，GCC 下函数仍获得 C 链接与全局符号（`nm` 显示 `T`），两个算子同名即冲突。修复：把前/反向文件中的辅助函数改名为唯一名字（`FusedRmsFwdMakeContiguous`/`FusedRmsFwdCheckParams` 与 `FusedRmsBwdMakeContiguous`/`FusedRmsBwdCheckParams`）。另修正构建脚本首行 BOM（PowerShell `Set-Content` 引入）。
- **数值对拍**（T=256、D=3072、G=384，golden FP32 参考）：dx max_abs 1.22e-4、rel **7.60e-7**；dgate max_abs 4.88e-4、rel **5.90e-6**；dw max_abs 1.01e-6、rel **1.50e-7**。
- **性能**：T=4096 前向 0.1295 ms、**前向+反向 0.3308 ms**（样本 0.3172–0.3340），对照生产融合 OP1 的 **0.940 ms/调用**，单调用省约 **0.61 ms**；按 56 次/步估算省 **约 34 ms/步（约 2.3%）**。
- 证据：`iteration1/n3_rmsnorm/k1_fwd/`（v1 与 v2 源码、日志）、`iteration1/n3_rmsnorm/k2_bwd/`（反向源码、对拍日志、构建日志、wheel sha256 `e393232f…55aeb2ea`、注册补丁脚本）。

### 8.3 K3/K4：PithTrain 接入与端到端 A/B（进行中）

- 隔离副本 `/home/zh/npu_probe/pith-train-exp-rmsk`（由生产 `pith-train-npu` 复制）：`dory2_opmem.py` 新增 `DORY2_OPMEM_RMSNORM_KERNEL` 开关（默认 0），`GatedGroupRMSNorm` 在 `_kernel_eligible` 时调用私有 `fla_npu.ops.ascendc._stable.npu_fused_gated_group_rmsnorm_fwd/_bwd`，否则回退现有融合/手动路径；`dw` 转回 `weight.dtype`。
- 需构建含 Dory2 所需全部 GDN/conv 算子（共享生产包 36 个 kernel 中的 25 个 + 2 个新算子）的私有 wheel；首次全量 38 op 构建因 KDA 大内核单实例编译 >8 分钟被中止，改为仅构建 Dory2 所需 25 op（清理孤儿 gmake/bisheng 后重启）。
- 门禁：同卡 2 卡 20 步三臂 A/B（生产+共享包 vs 隔离副本+私有包 kernel off vs kernel on），步时 ≥2%、loss 在基线噪声内、峰值不升。
- tiny 模型测试不可行（已核实）：`tests/npu/tiny_dory2/config.json` 的 `linear_num_key_heads=2` → `NG=2`，不满足 `NG % 8 == 0`；而 GDN 要求 `value_dim ≤ 256`，无法同时构造 `NG=8` 且 `norm_group ≥ 64` 的 tiny 配置。因此以真实几何（T=512/T=4096、D=3072、G=384、NG=8）的算子级 autograd 对拍 + 全模型 2 卡 20 步 A/B 作为数值与性能门禁。

### 8.4 算子级 autograd 对拍与同进程计时（2026-12-29 23:54，已验证）

- 私有完整 wheel（Dory2 所需 25 个 GDN/conv 算子 + 2 新算子，24 MB，sha256 `3090cdf2…278e32c`）安装到 `/home/zh/npu_probe/fla_native_full`，导入检查：fwd/bwd、`npu_chunk_gated_delta_rule_fwd/bwd`、`npu_causal_conv1d_fn/bwd` 全部存在。
- **算子级对拍**（T=512、D=3072、G=384、BF16，经 `GatedGroupRMSNorm` autograd）：kernel vs 生产融合：out rel 5.24e-6、dx rel 1.64e-5、dgate rel 6.54e-6、dw rel 1.54e-8；kernel vs eager：out rel 3.80e-6、dx rel 1.79e-5、dgate rel 9.60e-6、**dw 0.0（逐位一致）**。
- **同进程完整 autograd 调用计时**（T=4096，10 次中位）：kernel 路径 **0.5185 ms** vs 生产融合 **0.9409 ms**（快约 45%，单调用省约 0.42 ms → 按 56 次/步约 24 ms/步、1.6%）；相比裸算子 0.331 ms，autograd 包装层（`dw_partial` 零初始化、`sum(dim=0)`、`to(bf16)`）约 0.19 ms。
- 证据：`iteration1/n3_rmsnorm/k3_e2e/rmsnorm_kernel_test.log`、私有 wheel sha256 `k3_wheel.sha256`。

### 8.5 K4：同卡 2 卡 20 步三臂 A/B（2026-12-30 00:53–00:56，卡 0,1，全部通过）

| 臂 | 代码/包 | 稳态步时中位 | 范围 | 峰值 | tok/s | failure | loss（step1→20） |
|---|---|---:|---|---:|---:|---:|---|
| base | 生产 `pith-train-npu` + 共享 `fla_npu`，kernel off | **1.4550 s** | 1.455–1.475 | 77.30 GiB | 5,628 | 0 | 12.6684→9.5239 |
| pkgoff | 隔离副本 `pith-train-exp-rmsk` + 私有 `fla_native_full`，kernel off | **1.4550 s** | 1.454–1.482 | 77.30 GiB | 5,630 | 0 | 12.6684→9.5254 |
| kernel | 隔离副本 + 私有包，`DORY2_OPMEM_RMSNORM_KERNEL=1` | **1.4270 s** | 1.426–1.441 | 77.30 GiB | 5,742 | 0 | 12.6654→9.5241 |

- `pkgoff` 与 base 完全同速（0.00%），说明私有包替换本身不改变性能/行为；kernel vs base 稳态中位 **1.4550→1.4270 s（−28 ms，逐 step 相对差中位 1.99%，tps +2.0%）**，与算子级外推（约 24 ms/步）一致（额外约 4 ms 可能来自内核启动数下降）。
- loss 最大绝对差：pkgoff 0.0026、kernel 0.0028（基线多次运行间噪声约 0.001–0.002），峰值均 77.30 GiB（不升），20 步 0 failure。
- 门禁裁决：步时收益约 2.0%（中位值 1.92%）；同时前向/反向各合并为 1 个自定义内核（生产路径为 `npu_rms_norm` + 逐元素多内核），**内核数明确下降、数值/峰值无回退** → 通过 K4 门禁。K5（4/8 卡复测与默认开关切换）进行中。
- 证据：`iteration1/n3_rmsnorm/k3_e2e/rmsk_ab_{base,pkgoff,kernel}.log`、`rmsk_ab_driver.log`、`ab_summary.txt`、私有 wheel sha256 `2e710886…9cae1cdc`（含 `chunk_gated_delta_rule_bwd` 复合算子符号；此前 25 op 版本缺该符号导致 GDN 反向报 `symbol not found: aclnnChunkGatedDeltaRuleBwdGetWorkspaceSize`，已修复）。
- **已合入生产工作树**：`pithtrain/operators/dory2_opmem.py` 加入 `_fused_rmsnorm_kernel_ops` / `rmsnorm_kernel_enabled`（默认 1，`DORY2_OPMEM_RMSNORM_KERNEL=0` 回退）/ `_kernel_eligible` 与 `GatedGroupRMSNorm` 的 kernel 前/反向分支（`__all__` 增加 `rmsnorm_kernel_enabled`）；`py_compile`、`git diff --check`、`tests/test_import_layers.py`（2 passed）通过，本地与远端 md5 `e89b8a6c…6ac751` 一致。共享生产包 `/home/zh/pith_dory2_fused` 尚无新算子时自动回退到既有融合路径（行为不变）；4/8 卡复测待干净窗口。

### 8.6 K5：4 卡 A/B 与生产默认回退冒烟（2026-12-30 01:28–01:33，卡 0–3）

- **生产默认 1 + 共享包回退冒烟**：`tests/npu/tiny_dory2/test_fused_model.py`（生产 `pith-train-npu` + 共享 `/home/zh/pith_dory2_fused`，未设 `DORY2_OPMEM_RMSNORM_KERNEL`，默认 1 但共享包无新算子 → 回退既有融合路径）：logits max_abs 0.004036、rel_max 0.005904、cosine 0.999992；反向 grad norm ratio 1.000224；`DORY2 FUSED MODEL PARITY PASSED`、`TINY_RC=0` → 默认开关合入后旧包行为不变。
- **同卡 4 卡 20 步 A/B**（卡 0–3，01:30–01:32）：

| 臂 | 代码/包 | 稳态步时中位 | 范围 | 峰值 | tok/s | failure | loss（step1→20） |
|---|---|---:|---|---:|---:|---:|---|
| base | 生产 `pith-train-npu` + 共享包，kernel off | **1.4420 s** | 1.441–2.589（含 1 步外部干扰离群） | 71.33 GiB | 11,365 | 0 | 12.6103→9.5956 |
| kernel | 隔离副本 + 私有包，kernel on | **1.4140 s** | 1.413–1.417 | 71.33 GiB | 11,586 | 0 | 12.6095→9.5963 |

- kernel vs base：稳态中位 **1.4420→1.4140 s（−28 ms，逐 step 相对差中位 1.94%，tps +1.9%）**；峰值不变（71.33 GiB）；loss 最大差 0.0031（噪声级）；20 步 0 failure。同时补齐“4 卡 relu2 后复测”：base（含 relu2）1.442 s vs 此前 4 卡融合 OP1（relu2 前）1.449–1.450 s。
- 首次 4 卡尝试因外部任务占用 HCCL 端口 16666 报 EI0020 失败（非代码问题），等窗口重试后通过。
- 证据：`iteration1/n3_rmsnorm/k3_e2e/rmsk_ab4_{base,kernel}.log`、`rmsk_abn4_{driver,out}.log`、`prod_tiny_r18.log`。

### 8.7 K5：8 卡 40 步 A/B（2026-12-30 01:42–01:46，卡 0–7）

| 臂 | 代码/包 | 稳态步时中位 | 范围 | 峰值 | tok/s | failure | loss（step1→40） |
|---|---|---:|---|---:|---:|---:|---|
| base | 生产 `pith-train-npu` + 共享包，kernel off | **1.4320 s** | 1.431–1.437 | 68.36 GiB | 22,881 | 0 | 12.5769→8.8990 |
| kernel | 隔离副本 + 私有包，kernel on | **1.4080 s** | 1.404–1.654（1 步外部离群） | 68.36 GiB | 23,272 | 0 | 12.5764→8.8977 |

- kernel vs base：稳态中位 **1.4320→1.4080 s（−24 ms，逐 step 相对差中位 1.68%，tps +1.7%）**；峰值不变（68.36 GiB）；loss 最大差 0.0048；40 步 0 failure。同时补齐“8 卡 relu2 后复测”（base 1.432 s vs 此前 8 卡融合 OP1 relu2 前 1.447 s）与“8 卡 40 步”。
- K5 结论：2/4/8 卡 A/B 分别 −28 ms（1.99%）、−28 ms（1.94%）、−24 ms（1.68%），峰值均不变、loss 在噪声级、0 failure；默认开关合入后旧包回退冒烟 PASS。N3 主线（K0–K5）完成；下一轮按 §9 评估 v3 或转向 N2 原生 GDN。
- 证据：`iteration1/n3_rmsnorm/k3_e2e/rmsk_ab8_{base,kernel}.log`、`rmsk_abn8_{driver,out}.log`、`ab8_summary.txt`。

## 9. 下一轮优化候选（v3，未开工，按收益排序）

1. **反向内核按行同步优化**：当前 `ProcessRow` 每行 3 次 `PipeBarrier<PIPE_ALL>`（载入后、写回前/后）与多次 `PIPE_V` 屏障；改为 `HardEvent::MTE2_V`/`V_MTE3` + 事件复用（或 2 行双缓冲），目标把 bwd 从 0.22 ms 降到 ~0.12–0.15 ms（省 4–5 ms/步）。
2. **去掉 `dw_partial` 零初始化**：`_stable.py` 在 `T ≥ 64` 时所有 64 核都写各自 `[D]` 行，可改用 `torch.empty` 省一次 786 KB memset 内核；仅在 `T < 64` 时用 `zeros`。
3. **`dw` 归约 + 类型转换融合**：新增一个小内核读 `dw_partial [64,D]` 并写 BF16 `dw [D]`，替代 `sum(dim=0)` + `to(bf16)` 两个内核（约省 20–30 µs/调用）。
4. **前向多行批处理**：每次 DMA 2–4 行（x/gate 各 12–24 KB），把每行 3 次 DMA + 1 次 rstd 写摊销；目标 fwd 0.11 → ~0.08–0.09 ms（逼近 0.08 ms 访存下限）。
5. 若上述合计再省 8–12 ms/步（约 0.6–0.8%），可在 v3 后复核 2/4 卡 A/B；否则按“两轮无收益即停”冻结 N3，把主力转回 N2 原生 GDN（K=64/V=32）。

## 10. v3 实现结果、N3 冻结决定与新一轮 profile 归因（2026-12-30 02:00–02:25）

### 10.1 v3（已实现、对拍通过、收益不足未做全量重编）

- 前向/反向内核把逐行 `PipeBarrier<PIPE_ALL>` 替换为 `HardEvent` 事件同步（`MTE2_V`/`V_MTE2`/`V_MTE3`/`MTE3_MTE2`/`MTE3_V`/`MTE2_S`/`S_MTE2`），保留必要的 `PIPE_V` 依赖屏障；`_stable.py` 的 bwd 包装在 `T ≥ 64` 时用 `torch.empty` 替代 `torch.zeros` 分配 `dw_partial`（64 核全部写各自行）。
- 2 算子 wheel 构建成功（sha256 `ad5b7665…d82cc83`），golden 对拍与 v2 完全一致（out rel 7.37e-6、rstd 6.55e-8、dx 7.60e-7、dgate 5.90e-6、dw 1.50e-7）；T=4096 fwd 0.1155 ms、**fwd+bwd 0.3138 ms**（v2 0.3308 ms，−17 µs/调用 ≈ −1 ms/步、0.07%）。
- **决定**：收益远低于 30 分钟全量重编 + A/B 的门槛，v3 保留在私有 fork 源码与 2 算子 wheel 中，不单独触发全量构建；下次因其它算子全量重编时自动纳入。

### 10.2 N3-era 设备 profile（02:05，卡 0,1，steps 2–3，kernel 路径 + relu2）

> 注意：本次 profile 包装脚本先 import 了 `pithtrain` 再 import `script_fused`，导致 `DORY2_HOST_SCRATCH` 未在 import 前生效（`_SCRATCH_ENABLED=False`），profile 中 `ZerosLike` 17.1 ms/步、部分 `ViewCopy` 为伪影；生产运行（torchrun script_fused.py）在 import 前设置该环境变量，不包含这部分开销。其余算子占比可作相对参考。

- 每步 top 设备算子（rank0，2 步平均）：MatMulV3 474.4 ms（+aclnnMm 5.8）；GDN 复合内部 BwdFinalize **214.4**、FwdPrepare 110.1、ChunkFwdH 106.4（fwd 53.6 + bwd 52.8）、BwdDhu 88.4、ChunkGdnBwdIntra 48.4、ChunkFwdO 36.4、ChunkCat 10.8、bwd 内部 Transpose 12.1 → GDN 合计约 **626 ms/步**；Add 63.6、Mul 28.5、CausalConv1dBwd 31.1、Transpose 33.3、ViewCopy 20.2、ZerosLike 17.1（伪影）、Addcdiv 12.7、ReduceSum 10.2、Slice 9.1、Relu 6.9、RmsNorm 2.2 + RmsNormGrad 8.3、FusedGatedGroupRmsnormFwd 6.8 + Bwd 10.4。
- **Add 63.6 ms 的 shape 归因**：循环块权重梯度累加占约 40 ms（`[12288,3072]` 60 次/步 22.0 ms、`[9216,3072]` 33 次 8.2 ms、`[3072,3072]` 87 次 6.6 ms、`[786432]` 369 次 3.0 ms）；`[4096,3072]` 隐藏残差/调制 820 次 15.0 ms；`[4096,3072]+[3072]` 广播 113 次 2.3 ms。微基准：隔离 `add [12288,3072]` 仅 0.079 ms（2.9 TB/s）、`add_` 0.060 ms、`addmm(beta=1)` 比 matmul 仅 +0.016 ms；profile 中同一 Add 0.55 ms（约 7× 慢），指向反向期间与 FSDP2 HCCL reduce-scatter/all-gather 的 HBM 竞争（或 profiler/分配器状态）。
- **relu2 元素开销**：Relu 6.93 ms（106 次/步）、Muls 3.75（53）、Mul 5.53（53，[50.3M]）、Square 若干 → MLP relu2 前反向合计约 19 ms/步。
- 结论：GDN 内部（~626 ms）与 MatMul（~480 ms）是主体；其余可动手的高值项是**循环块权重梯度累加**（可考虑 addmm 融合，但需处理 FSDP2/autograd 累加语义，风险高）与 **relu2 元素算子融合**（低风险，见 §10.4）。

### 10.3 GDN BSND 布局负结果（02:14–02:16，卡 0,1）

- 动机：GDN fwd/bwd 均支持 BSND（sequence-major，`q/k [B,T,Hk,K]`、`v [B,T,Hv,V]`、`o` 恒 BSND、`d_o` 要求 BSND），而 Dory2 数据本来就是 token-major；改 BSND 可免去 `_to_bnsd_padded`/`_from_bnsd` 的转置（profile 顶层 Transpose ~24 ms/步）并把 `virtual_q` 拷贝合并进 padded 写入。
- 实现：隔离副本 `dory2_fused.py` 加 `DORY2_GDN_LAYOUT=bsnd|bnsd`（默认 bnsd），BSND 下 `_pad_last`/`_from_bsnd` 直接按最后一维 pad/slice，`q` 直接写入 padded scratch 的 `m-1::m` 行；tiny 模型对拍 PASS（logits max_abs 0.004036、cosine 0.999992、grad ratio 1.000224，与 BNSD 完全一致）。
- 同卡 2 卡 20 步 A/B（同代码同包，仅 layout 不同）：BNSD 中位 **1.4280 s**（1.427–1.473，tps 5,738，峰值 77.30 GiB）vs BSND **1.4290 s**（1.428–1.487，tps 5,733，峰值 77.29 GiB）→ **−0.07%（无收益）**。原因：转置被移进了 GDN 复合算子内部（bwd 内部 Transpose 12.1 ms/步已在 profile 中），外部布局转换只是转移而非消除。**不合入**；`DORY2_GDN_LAYOUT` 仅保留在隔离副本作负结果证据。

### 10.4 relu2 融合算子（已构建、算子级对拍通过；全量 28 算子构建进行中）

- 新增 `relu_square_fwd`（`y = relu(x)^2`）与 `relu_square_bwd`（`dx = 2·relu(x)·dy`）AIV 逐元素算子（op_def/tiling/aclnn/stable 适配/Python 包装），`CHUNK=8192`、事件同步、支持任意 `(t·d)%16==0` 的 2D BF16 形状。
- 2 算子 wheel（sha256 `ad5b7665…d82cc83`）对拍：T=4096、D=12288 前向/反向与 `F.relu(x).square()` / `(2.0*F.relu(x))*dy` **逐位一致（bitwise_equal=True）**；tiny 形状 64×64、3×16、17×128 亦逐位一致。
- 计时（T=4096、D=12288）：fwd **0.1089 vs 0.1377 ms**、bwd **0.1565 vs 0.2420 ms**，合计 0.2653 vs 0.3797 ms（−0.114 ms/visit）；按 53 次 MLP visit/步估算省 **约 6.0 ms/步（0.42%）**，内核数 5→2/visit（−159 内核/步），且反向不再产生 `r`、`2r` 两个 100 MB 临时张量。
- 隔离副本 `dory2_opmem.py` 已加 `DORY2_OPMEM_RELU2_KERNEL`（默认 0）开关：`ReluSquare` 前/反向在可用时调用新算子，否则保持原路径。全量 28 算子 wheel 构建中（`relu_square_fwd,relu_square_bwd` + 原 26 算子），完成后做 tiny 对拍与同卡 2 卡 20 步 A/B（kernel off vs on）。
- 隔离副本 autograd 包装路径验证（2 算子 wheel，T=4096、D=12288）：kernel on/off 前向与反向均 **逐位一致（max_abs 0.0）**；完整 `relu_square(x).backward(do)` 计时 **0.3332 vs 0.4383 ms**（−0.105 ms/visit ≈ −5.6 ms/步、0.39%），与算子级估算一致。
- **全量 28 算子 wheel**（原 26 算子 + `relu_square_fwd/bwd`，25 MB，sha256 `29234327…b99ea`）安装到 `/home/zh/npu_probe/fla_native_full28`；tiny 对拍（RMSNorm 内核 + relu2 内核同时启用）PASS：logits max_abs 0.004036、cosine 0.999992、grad ratio 1.000224，与基线完全一致。
- **同卡 2 卡 20 步 A/B**（卡 1,2，02:59–03:01；均启用 RMSNorm 内核 + 私有包，仅 relu2 内核开关不同）：base（relu2 内核 off）中位 **1.4270 s**（1.427–1.487，均值 1.4306）/77.30 GiB/5,740 tok/s/loss 12.6654→9.5235；cand（on）中位 **1.4220 s**（1.422–1.425，均值 1.4224）/77.30 GiB/5,761 tok/s/loss 12.6654→9.5240；差 **−5 ms（逐 step 相对差中位 0.35%，tps +0.4%）**、峰值不变、loss 差 0.0042、20 步 0 failure。
- **同卡 4 卡 20 步 A/B**（卡 0–3，03:03–03:05）：base 中位 **1.4120 s**（1.412–1.414）/71.33 GiB/11,601 tok/s vs cand **1.4090 s**（1.407–1.422）/71.33 GiB/11,630 tok/s；差 −3 ms（0.21%）、峰值不变、loss 差 0.0084（首步相同 12.6095）、0 failure。
- **合入**：`pithtrain/operators/dory2_opmem.py` 增加 `DORY2_OPMEM_RELU2_KERNEL`（默认 1，0 回退）、`relu2_kernel_enabled`（加入 `__all__`）与 `ReluSquare` 的 kernel 前/反向分支；共享包无新算子时自动回退旧路径（生产默认回退冒烟 PASS：tiny logits 0.004036、cosine 0.999992、grad ratio 1.000224）。本地/远端 md5 `5f870d87…eeb056` 一致；`py_compile`、`git diff --check`、`tests/test_import_layers.py`（2 passed）通过。按门禁（内核数 5→2/visit、逐位一致、峰值不变、2/4 卡步时 −0.35%/−0.21%）通过。
- 证据：`iteration1/n4_relu2/`（源码、生成/补丁脚本、对拍与 A/B 日志、`prod_tiny_relu2.log`、wheel sha256）。

## 11. GDN 布局转换分析与 bnsd_pack / bnsd_unpack 融合算子（2026-12-30 03:08–03:20）

### 11.1 隔离探针（scratch 启用，每调用 → ×56/步）

| 转换 | ms/调用 | ms/步 |
|---|---:|---:|
| fwd q（virtual_q scatter + to_bnsd） | 0.0438 | 2.45 |
| fwd k to_bnsd | 0.0336 | 1.88 |
| fwd v to_bnsd | **0.1986** | **11.12** |
| bwd do_full（BSND scatter） | 0.0366 | 2.05 |
| bwd dv from_bnsd | **0.2149** | **12.04** |
| bwd dq from_bnsd | 0.0368 | 2.06 |
| fwd o slice contiguous | 0.0348 | 1.95 |
| 合计（含 dk/db/dg 估算） | | 约 **35–37 ms/步** |

- 主要成本是 `v` 打包（[1,12288,96,32] → [1,96,12288,128]，写 32/128 列的跨步拷贝）与 `dv` 解包（反向），各约 11–12 ms/步；原因是 padded BNSD 张量 4× 于真实数据，跨步 64 B 小块 DMA 带宽效率低（~1 TB/s vs 连续 2.9 TB/s）。

### 11.2 bnsd_pack / bnsd_unpack 算子（已构建、逐位对拍通过）

- 新增 `bnsd_pack`（`[1,N_in,H,D]` → 零填充 BNSD `[1,H,N_out,target]`，只写真实列；`row_offset/row_stride` 支持 m=3 虚拟步）与 `bnsd_unpack`（BNSD → token-major 紧凑 `[1,N_in,H,D_out]`，支持行切片）；纯 MTE2/MTE3 搬运，`DataCopyParams` 跨步 gather+scatter（`MTE2_MTE3`/`MTE3_MTE2` 事件），`batch≤1024`、UB 64 KB。
- 2 算子 wheel（sha256 `31f5d2e4…a77cb80`）对拍：q/k/v pack、dv/dq/dk unpack 全部 **逐位一致（bitwise_equal=True）**；tail 形状（1000 行非 batch 整数倍）pack/unpack 亦逐位一致。
- 计时：v_pack **0.1603 vs 0.1957 ms**（−1.98 ms/步）；dv_unpack **0.1500 vs 0.2087 ms**（−3.29 ms/步）；q_pack 0.0287 vs 0.0381（−0.53 ms/步）；k_pack 0.0322 vs 0.0291（+0.17）；dq/dk unpack 与 torch 持平（≈0.0305 ms）。合计约 **−5.6 ms/步（0.4%）**；受跨步小块 DMA 限制，低于预期（原估 15–20 ms）。
- 隔离副本 `dory2_fused.py` 已加 `DORY2_GDN_PACK_KERNEL`（默认 0）开关：BNSD 路径下用 pack/unpack 替代 `_to_bnsd_padded`/`_from_bnsd`（q 直接写入 padded scratch 的 m-1::m 行，不再经 virtual_q）；BSND 路径保持原样。全量 30 算子 wheel 构建中（28 + bnsd_pack/unpack），完成后做 tiny 对拍与同卡 2 卡 20 步 A/B。
- 证据：`iteration1/n5_bnsd/`（算子源码、生成/补丁脚本、对拍与探针日志、2 算子 wheel sha256）。

### 11.3 全量 30 算子 wheel、tiny 回退与 2 卡 A/B（03:50–03:58）

- 全量 30 算子 wheel（原 28 + `bnsd_pack/bnsd_unpack`，25 MB，sha256 `ff2426a0…fb07005`）安装 `/home/zh/npu_probe/fla_native_full30`，全部算子可导入。
- tiny 模型（`Dk=Dv=8`）不满足 pack 的 16 元素对齐 → 加几何资格检查 `_gdn_pack_eligible`（q/k/v 末维与 target 均为 16 倍数，且 q 末维 128）自动回退 torch 路径；tiny 对拍 PASS（数值与基线完全一致），共享包（无新算子）生产回退 tiny 亦 PASS。
- **同卡 2 卡 20 步 A/B**（卡 0,1，03:55–03:58；均启用 RMSNorm 内核 + relu2 内核 + full30 包，仅 `DORY2_GDN_PACK_KERNEL` 不同）：base（off）中位 **1.4220 s**（1.422–1.499，均值 1.4262）/77.30 GiB/5,761 tok/s/loss 12.6654→9.5237；cand（on）中位 **1.4150 s**（1.415–1.423，均值 1.4156）/77.29 GiB/5,788 tok/s/loss 12.6654→9.5242；差 **−7 ms（逐 step 相对差中位 0.49%，tps +0.5%）**、峰值不变（−0.01 GiB 噪声级）、loss 差 0.0056、20 步 0 failure。
- **合入**：生产 `dory2_fused.py` 增加 `DORY2_GDN_PACK_KERNEL`（默认 1，0 回退）、`gdn_pack_kernel_enabled`（加入 `__all__`）、`_gdn_pack_eligible`、`_gdn_pack_ops`、`_pack_bnsd`/`_unpack_bnsd`，`_ChunkGatedDeltaRule` 前/反向在可用且几何对齐时走 pack/unpack，否则回退既有 `_to_bnsd_padded`/`_from_bnsd`；共享包无新算子时自动回退（生产 tiny 回退冒烟 PASS）。本地/远端 md5 `44ae43d8…99757e` 一致；`py_compile`、`git diff --check`、`tests/test_import_layers.py`（2 passed）通过。按门禁（逐位一致、内核数减少、峰值不变、−0.49% 步时）通过。
- 证据：`iteration1/n5_bnsd/`（pack/unpack 源码、生成/补丁脚本、对拍与探针日志、A/B 日志、`tiny_pack.log`、`prod_tiny_pack.log`、wheel sha256）。

### 11.4 资格判断修正与完整 pack A/B（2026-12-30 04:29–04:35）

- **发现的 bug**：`_gdn_pack_eligible` 原先要求 `q.shape[-1] == 128`，只对 backward 的 `q_hat/k_hat` 成立；forward 的原始 q/k 末维是 64（key_dim），导致**前向 q/k/v 一直回退 torch 路径**（r22 profile 中 `BnsdPack` 仅 56 次/步 = 仅反向 v pack；前向仍见 `ViewCopy [150M]` 7.72 ms、`Transpose [12288,96,32]` 2.90 ms 等）。修正为 `q.shape[-1] <= 128 && k.shape[-1] <= 128 && v.shape[-1] <= target && 各末维 % 16 == 0`，forward/backward 均走 pack/unpack。
- 修正后 tiny（Dk=Dv=8）仍按几何回退 PASS；**同卡 2 卡 20 步 A/B**（卡 1,2，04:32–04:35；两臂均开 RMSNorm+relu2 内核与 FusedGradLinear，仅 pack 开关不同）：base 中位 **1.3790 s**（1.378–1.394）/77.30 GiB/5,942 tok/s/loss 12.6654→9.5258；cand 中位 **1.3730 s**（1.373–1.412）/77.29 GiB/5,965 tok/s/loss 12.6654→9.5248；差 **−6 ms（逐 step 相对差中位 0.36%，tps +0.4%）**、峰值不变、loss 差 0.0028、20 步 0 failure。与此前“部分 pack”（仅反向 v + 解包）的 −7 ms 在噪声内——前向 pack 的额外收益约 2–3 ms 被 k_pack 略慢与窗口噪声抵消；但代码与 profile 一致、内核数减少。
- 生产 `dory2_fused.py` 已同步修正（md5 `6199665d…443666`），生产 tiny 回退冒烟 PASS；证据 `iteration1/n5_bnsd/pack_ab_fix_{base,cand}.log`、`iteration1/logs/profile_r22/`。

## 13. 第 23 轮补充：生产默认 20 步与优化器 addcdiv 负结果（2026-12-30 04:36–04:44）

- **生产默认 20 步**（生产仓库 `pith-train-npu` + 共享 `/home/zh/pith_dory2_fused`，未设任何开关 → 仅 FusedGradLinear 生效，RMSNorm/relu2/pack 内核在共享包中不可用自动回退；卡 0,1，20 步）：中位 **1.4130 s**（1.413–1.493，含 1 步离群，均值 1.4173）/77.30 GiB/5,797 tok/s/loss 12.6684→9.5248/0 failure。较此前生产默认 1.455 s **−42 ms（2.9%）**，与 A/B 一致（FusedGradLinear 不依赖新 fla_npu 算子，共享包立即生效）。
- **r22 profile 设备阶段**（`step_trace_time.csv`）：2 步合计 Stage 2,779,536 µs → Computing **1,354.4 ms/步**、通信未掩盖 26.2 ms、Overlapped 53.6 ms、Free 9.1 ms → 设备计算受限，host 不在关键路径。
- **优化器 addcdiv 负结果**：r22 中 `aten::addcdiv_` 774 次/步（12.65 ms/步，与 774 个参数一一对应）来自 AdamW 的 `_foreach_addcdiv_` 在 DTensor 下逐个分解（`_foreach_addcdiv_` → 774×`addcdiv_`）；用真实 774 参数形状列表在 NPU 上隔离测试：逐个 `addcdiv_` **12.2 ms/步** vs `_foreach_addcdiv_`（普通张量）**29.3 ms/步** → 逐个反而更快，无优化空间，不处理。
- 证据：`iteration1/n6_fuslin/prod20_fuslin.log`、`iteration1/logs/profile_r22/step_trace_time.csv`。

## 12. 循环块权重梯度累加融合：FusedGradLinear（2026-12-30 04:00–04:15）

### 12.1 动机（来自 N3-era profile）

- profile 中 Add 63.6 ms/步里约 **40 ms/步** 是循环块权重的梯度累加（`[12288,3072]` 60 次/步 22.0 ms、`[9216,3072]` 33 次 8.2 ms、`[3072,3072]` 87 次 6.6 ms、`[786432]` 369 次 3.0 ms）；隔离 `add [12288,3072]` 仅 0.079 ms 而 profile 中同一 Add 0.55 ms（7× 慢，与 FSDP2 HCCL 通信争抢 HBM）。
- 循环块（layers 14–37，属于 root FSDP unit）的权重每步被 4 个 loop 复用 → autograd 每次 visit 产生 wgrad 后由 AccumulateGrad 做 `grad = grad + wgrad`（独立 Add 内核，读写 225 MB）；若把累加融合进 wgrad GEMM 的 epilogue（`addmm_`，beta=1），可完全消除这些 Add 内核。
- FSDP2 兼容性分析：`post_backward` 由模块**输入**张量上的 `RegisterPostBackwardFunction` 触发（`_register_post_backward_hook` 收集 forward args/kwargs 中 requires_grad 的张量），与权重 AccumulateGrad 节点无关；`_take_unsharded_grads_to_reduce` 读取 `unsharded_param.grad`。因此自定义 Function 在 backward 中直接写 `weight.grad`（`weight` 即 forward 时的 unsharded param）并返回 `None`，FSDP2 仍能正常触发 reduce-scatter。

### 12.2 实现与验证

- CPU 语义测试（`test_fused_linear_cpu.py`）：手动 `.grad` 累加 + 返回 None，两次 visit 的 `w.grad`/`b.grad`/`x.grad` 与参考**完全一致（max diff 0.0）**；`grad=None` 后重新 backward 正确。
- NPU `addmm_` 探针：`[12288,3072]` 与 `acc + A@B` **逐位一致**；`[9216,3072]`、`[3072,3072]` max_abs 0.5–1.0（bf16 舍入级）；隔离计时 `addmm_` 0.745 vs 分离 0.795 ms（`[12288,3072]`，省 0.05 ms/次）、`[9216,3072]` 0.587 vs 0.605、`[3072,3072]` 0.200 vs 0.214 ms。
- 隔离副本实现 `FusedGradLinear(nn.Linear)` + `FusedGradLinearFunction`（`DORY2_FUSED_LINEAR_GRAD=1` 开启）：backward 中 `weight.grad` 为 None 时 `weight.grad = g2.t() @ x2`，否则 `weight.grad.addmm_(g2.t(), x2)`；输入梯度 `dx = g @ weight` 正常返回（触发 FSDP2 hook）；bias 梯度 `g2.sum(0)` 照常返回。`dory2.py` 中 18 处 `nn.Linear` 构造改为 `FusedGradLinear`（`ZeroInitLinear` 改为其子类）。
- tiny 模型对拍（fused linear on）：logits max_abs 0.004036、rel_max 0.005904、cosine 0.999992、grad ratio 1.000224，与基线完全一致。
- **同卡 2 卡 20 步 A/B**（卡 0,1，04:06–04:09；RMSNorm+relu2+pack 内核均开 + full30 包，仅 `DORY2_FUSED_LINEAR_GRAD` 不同）：base（off）中位 **1.4190 s**（1.418–1.462，均值 1.4209）/77.30 GiB/5,775 tok/s/loss 12.6654→9.5237；cand（on）中位 **1.3750 s**（1.374–1.472，均值 1.3802）/77.30 GiB/5,959 tok/s/loss 12.6654→9.5246；差 **−44 ms（逐 step 相对差中位 3.10%，tps +3.2%）**、峰值不变、loss 最大差 0.0062（噪声级）、20 步 0 failure（FSDP2 梯度归约正常，loss 正常下降）。
- **合入生产**：`dory2_opmem.py` 新增 `FusedGradLinear`、`FusedGradLinearFunction`、`fused_linear_grad_enabled`（默认 1，`DORY2_FUSED_LINEAR_GRAD=0` 回退；纯 PyTorch `addmm_`，不依赖新 fla_npu 算子，共享包立即生效）；`dory2.py` 全部 Linear 改用 `FusedGradLinear`。生产 tiny 冒烟（共享包、默认 1）PASS；`py_compile`、`git diff --check`、`tests/test_import_layers.py`（2 passed）通过；本地/远端 md5：`dory2_opmem.py` `73885ffd…1085d`、`dory2.py` `31d2f7dd…2b50ef`。
- 4 卡 A/B：前两次尝试均因 HCCL AICPU `RunAicpuIndOpThreadInit` 0x2a 环境瞬态失败（非代码问题），后台窗口驱动继续重试。
- **同卡 4 卡 20 步 A/B**（第 3 次窗口，卡 0,1,3,5，04:18–04:21）：base 中位 **1.4040 s**（1.403–1.407）/71.33 GiB/11,669 tok/s/loss 12.6095→9.5970；cand 中位 **1.3610 s**（1.360–1.365）/71.33 GiB/12,035 tok/s/loss 12.6095→9.5971；差 **−43 ms（逐 step 相对差中位 3.06%，tps +3.1%）**、峰值不变、loss 最大差 0.0009、20 步 0 failure。
- 证据：`iteration1/n6_fuslin/`（CPU 语义测试、addmm_ 探针、tiny 与 A/B 日志、驱动日志）。
- 证据：`iteration1/n4_relu2/`（算子源码、生成/补丁脚本、对拍日志、2 算子 wheel sha256）、`iteration1/logs/profile_n3/`（kernel_details.csv、op_statistic.csv、operator_details.csv、api_statistic.csv 与分析脚本）、`iteration1/logs/bsnd_ab/`。

## 14. 第 24 轮：循环条件调制 RMSNorm 融合内核 modulated_rmsnorm_fwd/bwd（2026-12-30 04:48–06:05）

### 14.1 动机与设计

- conditioned 层（110 次/步）的 norm+调制链：前向 `npu_rms_norm`（17.6 µs）+ `(1+γ)*normed` 广播 mul（21.3 µs）+ `+β` 广播 add（21.3 µs）；反向 `RmsNormGrad`（63.7 µs）+ grad 广播 mul（21.3 µs）+ dγ/dβ 归约等。融合为单算子 `modulated_rmsnorm_fwd`（`out=(x·rstd·w)·(1+γ)+β`）与 `modulated_rmsnorm_bwd`（重算 rstd 与 mean，输出 dx + du/db 部分和）。
- 约束：x 2D bf16、D%64==0、64≤D≤4096；t 任意（t<64 时部分和用 zeros）。两算子由生成器 `gen_modrms_ops.py` 生成并注册到私有 fork（`stable_ops.cpp`/`_stable.py`/`__init__.py`/`check_packaged_wheel_api.py`）。
- 生产接入：`dory2_opmem.py` 新增 `ModulatedRMSNormFunction`/`modulated_rms_norm`/`modulated_rms_norm_eligible`/`modulated_rmsnorm_enabled`（`DORY2_MODULATED_RMSNORM_KERNEL` 默认 1；共享包无算子时自动回退）；`dory2.py` 的 `Dory2LoopConditioning.modulate_norm` 在 eligible 时走融合路径，`Dory2DecoderLayer.forward` 在 cond 存在时调用它。

### 14.2 对拍与 v1 结果（05:00–05:02）

- 2 算子 wheel 构建成功（05:00:05，3.3 MB），对拍（real 4096×3072 / tiny 32×64 / tail 100×256）：out/dx/dw/dγ rel 3.1–3.9e-3、dβ 逐位 0，差异为 BF16 舍入级（融合内核保持 FP32 至最后一次性舍入，参考路径在 normed 处先舍入 BF16）。
- 全量 32 算子 wheel（原 30 + modrms 2，25 MB）05:33:30 构建完成，安装 `fla_native_full32`；tiny 冒烟 off/on 均 PASS（tiny 的 γ/β 头为零初始化 → 调制为恒等，off/on 逐位一致）；将条件头随机化后 on vs off rel 6.8e-3、cos 0.999992，grad norm on 0.056039 比 off 0.056063 更接近 CPU 0.056036。
- **v1 2 卡 20 步 A/B**（卡 0,1，05:38–05:41）：base 1.3720 s/77.29 GiB/5,970 tok/s vs cand 1.3740 s/74.73 GiB/5,964 tok/s → **+2 ms（0.07%，噪声内）**，但峰值 **−2.56 GiB**。
- **探针口径修正**：v1 探针的 `ref_bwd` 同时包含 forward（`out=ref_fwd(); out.backward(do)`），267.5 µs 是 fwd+bwd，不是单 backward；真实节省仅 ~31 µs/visit（3.4 ms/步），不是初估的 12.3 ms/步。

### 14.3 modrms-on profile（`iteration1/logs/profile_modrms/`，卡 2,3，steps 2–3）

- 新内核：`ModulatedRmsnormFwd` 110 次 7.46 ms/步（67.8 µs/次）、`ModulatedRmsnormBwd` 110 次 11.38 ms/步（103.5 µs/次）→ 18.84 ms/步。
- 被替换：RmsNorm 128→18 次（2.25→0.35）、RmsNormGrad 128→18 次（8.15→1.07）、广播 Mul 1276→1166 次（18.13→11.70）、广播 Add 2062→1952 次（19.58→16.93）；wrapper 额外：`1+γ` Adds、2×Muls、casts、2×ReduceSum（du/db partial 归约）≈2.9 ms/步。
- 净账：参考链 ≈18.05 ms/步 vs 新链 ≈18.84 + wrapper ≈2.9 → 与 A/B 的 +2 ms 一致。
- 结论：v1 内核 fwd 仅 0.74 TB/s、bwd 0.46 TB/s（逐行串行 DMA + 每行 3 次 V_S、2 次 S_V 同步），是延迟/同步受限。

### 14.4 v2 内核：行级双缓冲流水 + 每行单次 V_S（05:47–05:57）

- fwd：2 级行缓冲（stage0/1 的 x 与输出缓冲），prologue 预取首行，循环内先预取 k+1 行再计算 k 行，`MTE2_V`/`V_MTE3`/`MTE3_MTE2` 事件配对；去掉无用的 `S_V`；权重 u=w·(1+γ) 与 β 常驻 UB。
- bwd：2 级行缓冲（x、do 各双缓冲，输出写回 x 缓冲）；每行先算两个行和 `s1=Σx²`、`s2=Σ(do·u·x)`，一次 `V_S` 读 rstd 与 s2n，令 `mean=rstd·s2n`、`c=rstd²·mean`，`dx=rstd·(do·u)−c·x`、`du+=do·(x·rstd)`、`db+=do`；去掉 `S_V`。
- **纯内核微基准**（4096×3072 bf16，`bench_modrms_kernels.py`）：v1 fwd 45.7 / bwd 79.1 / 合计 124.8 µs；v2 fwd **28.4** / bwd **52.3** / 合计 **80.7 µs（−44.1 µs，−35%）**。
- v2 对拍与 v1 完全一致（max_abs 相同：out 6.25e-2、dx 7.8e-3、dw 0.125、dγ 0.125、dβ 0）；tiny 非平凡头结果与 v1 相同（cos 0.999989、grad_norm 0.056039）。
- 原位验证免重编：内核二进制是 `op_impl/ai_core/tbe/kernel/ascend950/<op>/*.o`（文件名 hash 相同、大小不同），将 env2 的 v2 `.o` 覆盖进 `fla_native_full32`（v1 `.o` 备份到 `/tmp/modrms_v1_objs`）；fork 源码已含 v2，下次全量 32 算子重编即可从源码复现。
- **v2 2 卡 20 步 A/B**（卡 1,2，05:57–05:59；两臂均开 RMSNorm/relu2/pack 内核 + FusedGradLinear，仅 `DORY2_MODULATED_RMSNORM_KERNEL` 不同）：base 中位 **1.3730 s**（1.372–1.424，均值 1.3756）/77.29 GiB/5,967 tok/s/loss 12.6654→9.5244；cand 中位 **1.3660 s**（1.365–1.397，均值 1.3682）/**74.73 GiB**/5,997 tok/s/loss 12.6736→9.5246；差 **−7 ms（逐 step 相对差中位 0.51%，tps +0.5%）**、峰值 **−2.56 GiB**、loss 差 ≤0.0088、20 步 0 failure。
- **合入生产**：`dory2_opmem.py`（md5 `d75a4e3a…c36e7`）、`dory2.py`（md5 `a49f4461…91c72`），`DORY2_MODULATED_RMSNORM_KERNEL` 默认 1、共享包无算子自动回退；生产 tiny 回退冒烟 PASS；`py_compile`、`git diff --check`、`tests/test_import_layers.py`（2 passed）通过；本地/远端 md5 一致。
- 证据：`iteration1/n7_modrms/`（v1/v2 内核源码、生成/补丁/部署脚本、对拍日志、纯内核微基准、tiny 与 A/B 日志）、`iteration1/logs/profile_modrms/`。
- 当前最佳 2 卡 **1.366 s / 74.73 GiB / 5,997 tok/s**（`fla_native_full32` + 三内核 + FusedGradLinear + modrms v2；其中 full32 的 modrms `.o` 已换为 v2，其余 30 个算子为原 full30 构建）。

### 14.5 8 卡 FusedGradLinear A/B：先遇环境阻塞，第 25 轮 attempt 96 通过（05:41–06:47 驱动，150 次尝试）

- 前 95 次尝试的窗口与失败（环境瞬态，均非代码问题）：attempt 32（05:00）cand 20 步完成（末步 1.350 s）、base 失败；attempt 37（05:04）base 20 步完成（末步 1.394 s）、cand 失败（`libccl_kernel.so RunAicpuIndOpThreadInit` 0x2a）；attempt 46 窗口竞态（7 卡空闲）；attempt 59（06:02）cand 20 步完成（末步 1.349 s）、base 失败；attempt 60（06:05）两臂 `EI0020`（端口 16666 被占用）；attempt 66/67（06:08/06:10）base `ACL stream synchronize failed 507018`、cand `EI0020`；attempt 79/80/85（06:15/06:22/06:30，`HCCL_NPU_SOCKET_PORT_RANGE=auto`）出现 `EI0006`（`HcclAllGather` 握手超时）；attempt 92/93 base 成功（末步 1.394/1.392 s）但第二臂失败（92：rank 7 `expandable_segments` OOM；93：`507018`），模式为“第一臂成功→第二臂在两臂间隔内被外部任务/残留状态影响”。其余尝试无 8 卡空闲。
- 端口经验：`HCCL_IF_BASE_PORT=16700` 不会改变 root-info 通信域端口（仍报 16666）；正确旋钮是 `HCCL_NPU_SOCKET_PORT_RANGE`（CANN 文档：格式 `"61000-61050"` 或 `"auto"`，未设默认 16666）。最终脚本采用显式范围 `61000-61050`；另注意不要在驱动运行中直接覆盖其调用的脚本（bash 增量读取会读到截断内容），应写临时文件后 `mv` 原子替换。
- **attempt 96 通过（06:45:00–06:47:34，卡 0–7，ALL_OK）**：两臂均开 RMSNorm/relu2/pack 内核（full30 包），仅 `DORY2_FUSED_LINEAR_GRAD` 不同；同窗口内 full32 构建在跑（两臂同条件，绝对步时略受影响）。
  - base（off）：中位 **1.3950 s**（1.394–1.412，均值 1.3961）/68.35 GiB/23,487 tok/s/loss 12.5764→9.5071/0 failure。
  - cand（on）：中位 **1.3500 s**（1.349–1.358，均值 1.3507）/68.35 GiB/**24,278 tok/s**/loss 12.5764→9.5070/0 failure。
  - 差 **−45 ms（逐 step 相对差中位 3.23%，tps +3.4%）**、峰值不变、loss 差 ≤0.0014。8 卡下 PithTrain 1.350 s 优于 FSDPTurbo 8 卡最优 1.4881 s（0 层重算，−9.3%），峰值 68.35 vs 83.21 GiB。
- 证据：`iteration1/n6_fuslin/ab8_{base,cand}_ok.log`、`ab8_{driver,out}_final/ok.log`、`ab8_round24_*`（失败记录）、`ab8_round24_run_fuslin_ab.sh`。

## 15. 第 25 轮：causal_conv1d_bwd 合并 dx+dw+db VF（2026-12-30 06:26–07:15）

### 15.1 动机与 profile 依据

- modrms-on profile（`iteration1/logs/profile_modrms/`）：`CausalConv1dBwd` 168 次/步共 **31.0 ms/步**，其中 value 块 `[1,4096,9216]` 56 次 × 369.4 µs = 20.69 ms、`[1,4096,1536]` 56 × 133.1 µs = 7.45 ms、`[1,4096,512]` 56 × 51.0 µs = 2.86 ms；同形状 fwd（`CausalConv1d`）仅 67.9 µs（2.2 TB/s），bwd 只有 0.46–0.81 TB/s → 指令受限而非带宽受限。
- 读 `arch35/causal_conv1d_bwd_regbase.h`：bf16 激活路径逐行指令 ≈ silu bwd 13（8 条向量指令含 Exp/Div + 2 次 bf16 载入 + 1 存储）+ dx 22（每行 Duplicate + 4 taps × (LoadFloat + LoadB16 + Mul + Add) + Store，weight 每行重载）+ dw 20（tap 外层行内层，x 行每 tap 重载一次）+ db 2 ≈ **57 条向量指令/行**；800k 元素/核 ÷ 64 车道 ≈ 12.5k 行 × 57 ≈ 712k 周期 ≈ 0.40 ms，与实测 369 µs 吻合。

### 15.2 内核改动（`causal_conv1d_bwd_regbase.h`，原文件备份 `/tmp/convbwd_v1_backup/`）

- 新增合并 VF `ComputeDxDwDbActivatedB16Vf<T, BD>`（width==4）：4 个 weight tap 常驻寄存器、4 个 dw 累加器 `acc0..3`、db 累加器；每行只载入一次 x，dyAct 的 4 个 tap 行依次载入并**同时**用于 dx、dw 与 db（tap0），操作顺序与旧内核完全一致（dx：`Mul(dy0,w0)` 后逐个 Add；dw：tap 内按行顺序累加；db：行顺序累加）。
- `ComputeTileDirectRegbaseBd` 的 bf16 激活分支：`width == 4` 时调用合并 VF 替换原来的 `ComputeDxActivatedB16Vf` + `ComputeDwOneActivatedB16Vf` + `ComputeDbActivatedB16Vf` 三次调用；`width != 4` 保留原路径。
- 预计指令数 57 → ~36 条/行（−37%）。仍使用 2 个既有 `BF16_ACTIVATED` 内核变体（`.o` hash 不变，内容更新；第三个 `f12e1f…` 变体未变）。

### 15.3 对拍与隔离计时（06:37–06:38，卡 0）

- 参考输出用旧包 `fla_native_full32`，对比用 1 算子新包 `fla_native_convbwd`（`test_convbwd_merge.py`；形状 4096×9216/1536/512、100×9216、32×64，W=4、activation=1、input_layout=BNSD）。
- **dx / dw / db（out0/1/2）全部逐位一致（bitwise=True）**；out3（dh0）在部分形状不同——arch35 regbase 快路径本就不计算 dh0（`(void)dh0Local; (void)computeDh0;`），且 PithTrain 以 `initial_state=None` 调用并忽略第 3/4 个输出，out3 为未初始化内存，非对拍问题。
- 隔离计时：4096×9216 **434.2 → 243.6 µs（−44%）**、4096×1536 177.0 → 107.9 µs（−39%）、4096×512 103.4 → 66.4 µs（−36%）；按比例折算 in-model 约 **−13 ms/步**。
- 全量 32 算子 wheel（30 + modrms v2 + 合并 conv bwd，25 MB，sha256 `54136009…8c0b`）07:10:13 构建完成，安装 `fla_native_full32b`；`fla_native_full32` 保留为旧 conv bwd 的 A/B base。

### 15.4 同卡 2 卡 20 步 A/B（卡 0,1，07:12–07:14，ALL_OK）

- 两臂：exp 副本 + RMSNorm/relu2/pack/modrms/FusedGradLinear 全开、GDN 布局 bnsd；仅 conv bwd 内核包不同（base `fla_native_full32` vs cand `fla_native_full32b`）。

| 臂 | 中位步时 | 范围 | 峰值 | tok/s | failure | loss（step1→20） |
|---|---:|---:|---:|---:|---:|---|
| base（旧 conv bwd） | 1.3640 s | 1.364–1.369 | 74.73 GiB | 6,006 | 0 | 12.6736→9.5251 |
| cand（合并 VF） | **1.3520 s** | 1.351–1.424（step2 离群；step3–20 1.351–1.356） | 74.73 GiB | **6,061** | 0 | 12.6736→9.5244 |

- 差 **−12 ms（逐 step 相对差中位 0.95%，tps +0.9%）**、峰值不变、loss 差 ≤0.0013、20 步 0 failure → 通过门禁；与预期 −13 ms 一致。
- 生产代码无需改动（内核在私有 fork；共享包无新内核时自动回退旧算子）；`fla_native_full32b` 为当前最佳包。
- 证据：`iteration1/n8_convbwd/`（v1 备份与 v2 头文件、补丁/部署/测试脚本、对拍日志 `convbwd_merge_parity.log`、A/B 日志 `convbwd_ab_{base,cand}.log`、驱动日志）。
- 当前最佳 2 卡 **1.352 s / 74.73 GiB / 6,061 tok/s**（`fla_native_full32b` + 三内核 + FusedGradLinear + modrms v2 + conv bwd 合并 VF）。

## 16. 第 26 轮：full32b 4 卡配对 A/B、8 卡测量与 full32b profile（2026-12-30 07:21–07:35）

### 16.1 4 卡配对 A/B（卡 0–3，07:22–07:24，ALL_OK）

- 两臂均开 RMSNorm/relu2/pack/modrms/FusedGradLinear，仅 conv bwd 内核包不同（base `fla_native_full32` vs cand `fla_native_full32b`）。

| 臂 | 中位步时 | 范围 | 峰值 | tok/s | loss |
|---|---:|---:|---:|---:|---|
| base（旧 conv bwd） | 1.3490 s | 1.348–1.353 | 68.76 GiB | 12,146 | 12.6156→9.5971 |
| cand（合并 VF） | **1.3350 s** | 1.334–1.337 | 68.76 GiB | **12,273** | 12.6156→9.5971 |

- 差 **−14 ms（逐 step 相对差中位 1.04%，tps +1.0%）**、峰值不变、loss 差 ≤0.0006、0 failure；与单臂测量 1.3350 s 一致。

### 16.2 8 卡 full32b 20 步测量（卡 0–7，07:29–07:30，单臂）

- 中位 **1.3260 s**（1.324–1.332，均值 1.3262）/ **65.77 GiB** / 24,720 tok/s / loss 12.5819→9.5102 / 0 failure；较 round 25 的 full30+FusedGradLinear（1.350 s / 68.35 GiB）−24 ms、−2.58 GiB（modrms v2 的 −2.56 GiB 在 8 卡复现）。8 卡配对 A/B（full30 vs full32b）待后续窗口。

### 16.3 full32b profile（`iteration1/logs/profile_full32b/`，卡 0,1，steps 2–3）

- `CausalConv1dBwd` **31.00→16.61 ms/步**（−14.39 ms，−46%）；`ModulatedRmsnormFwd` 7.46→4.64、`ModulatedRmsnormBwd` 11.38→6.24（共 −7.96 ms）→ 内核侧 **−22.35 ms/步**（与 2 卡 −19 ms、4 卡 −14 ms、8 卡 −24 ms 的步时变化同量级）。
- `step_trace_time.csv`：Computing **1,330.2 ms/步**、通信未掩盖 17.6 ms、Overlapped 64.5 ms、Free 8.3 ms。
- 其余内核与 modrms profile 同量级：MatMulV3 390.3（2483 次）、BwdFinalize 214.7、FwdPrepare 110.2、FusedMatMul 94.2、BwdDhu 88.2、ChunkFwdH 53.6+53.2、BwdIntra 49.3、FwdO 36.5、BnsdPack 20.7、Add 16.9、Addcdiv 12.5、Mul 11.7、Transpose(GDN) 11.6、ChunkCat 10.7、FusedGatedGroupRmsnormBwd 10.1、BnsdUnpack 9.9、ReluSquareBwd 8.2、ReduceSum 7.0。

### 16.4 剩余杠杆分析（记录，本轮不做改动）

- **GDN padding 结构浪费**：`chunk_gated_delta_rule_bwd_finalize` tiling 硬校验 `K == 128 && V == 128`（`K and V must both be 128`）；Dory2 的 Dk=64、Dv=32 被 pad 到 128 → value 侧 4×、key 侧 2× 浪费，体现在 GDN 内部 ~625 ms/步与 BnsdPack/Unpack 30.6 ms/步。按头维打包会破坏各头独立衰减/状态语义，无法直接利用；N2 原生 GDN（按 Dk=64/Dv=32 定制内核）是最大长线杠杆。
- **优化器**：Addcdiv 774 次 12.53 ms + InplaceMul 774 次 4.71 ms + Foreach* 约 25 ms/步（AddcmulScalarV2 4.30、LerpScalar 4.09、Sqrt 2.87、MulScalarV2 2.70、AddScalarV2 2.66、DivScalarList 2.62、Norm 1.43、ForeachCopy 5.84（FSDP2 内部））。按更新流量（~44 GB/步）估算已接近内存带宽下限；fused AdamW 收益有限；`_foreach_addcdiv_` 在普通张量上 29.3 ms 慢于逐个 12.2 ms（round 23 负结果）。
- **FSDP2 内部**：ChunkCat 10.7 ms（`fsdp::chunk_cat_mixed_dtype` 梯度打包）、SplitWithSize ~4.6 ms（all-gather copy-out）、ForeachCopy 5.8 ms（all-gather 输入拷贝）——属框架机制，不在本仓库改动范围。
- **残差 / gate 元素级**：`aten::add` 319 次/步 4.65 ms（124 次层残差 + loop seam/state 更新）、`aten::mul` 1166 次 11.7 ms（广播反向、gate、seam）；广播乘反向的 `sum(dim=0)` + `add_` 为主要成本，逐项融合收益 <1 ms/步。

## 17. 第 27 轮：fused_gated_group_rmsnorm_fwd/bwd 行级双缓冲 v2（2026-12-30 07:36–08:03）

### 17.1 动机与 profile 依据

- full32b profile（`iteration1/logs/profile_full32b/`）：`FusedGatedGroupRmsnormFwd` 56 次/步 6.48 ms（115.7 µs/次）、`FusedGatedGroupRmsnormBwd` 56 次/步 10.08 ms（180 µs/次），合计 16.6 ms/步；读 fork 内核发现与 modrms v1 同型：**单缓冲逐行串行 DMA**（每行 `WaitFlag<V_MTE2>/<MTE3_MTE2>` → DataCopy x/gate(/do/rstd) → 计算 → 存 out(/dx,dgate) → 置回），无预取；fwd 每行 V_S+S_V，bwd 每行 V_S+S_V+MTE2_S+S_MTE2 四次同步；且每行 12–25 个 `PipeBarrier<PIPE_V>`。
- 形状：Dory2 为 d=3072、group=384、ng=8（tiling 约束：group∈[64,1024] 且 %8==0、ng∈[1,64] 且 %8==0、d≤4096；tiny 的 d=64 不满足 ng%8==0 → 生产自动回退 torch）。

### 17.2 v2 设计

- 2 级行缓冲流水（**d ≤ 3072**）：prologue 预取首行；循环内先等本行 MTE2、计算并写回 stage s，同时上一轮已发出下一行预取（`MTE2_V`/`V_MTE3`/`MTE3_MTE2` 事件按 stage 配对，输出复用 stage 的 bf16 输入缓冲）；**d > 3072 保留原串行路径**（UB 预算：v2 双缓冲需 40d+12d=52d 字节，d=3072 约 160 KB；d=4096 单缓冲 46d≈188 KB）。
- 每行单次 `V_S`（去掉 `S_V`）；fwd 去掉 `onesF_` 缓冲，用 `Reciprocal(tmp)` 替代 `Div(ones, tmp)`（对拍逐位一致）。
- bwd：先 `WaitFlag<MTE2_V>` + `SetFlag/WaitFlag<MTE2_S>` 读本行 rstd 标量，**再**发下一行预取（首版把 MTE2_S 放在预取之后 → 该事件等待所有在途 MTE2 含下一行预取，流水被串行化，bwd 无提速；调整后 bwd 215.6→161.0 µs）。
- 首版对拍失败（out rel 1.996 等）：根因是 `LocalTensor` 切片视图（`buf.Get<T>()[offset]` 的 `GetPhyAddr()` 偏移语义）+ Init 里 weight 暂存后的向量→MTE2 竞态；改为像 modrms v2 那样使用独立 stage TBuf（`xBf0_/xBf1_`、`gateBf0_/gateBf1_`、`doBf0_/doBf1_`、`sums0_/sums1_`、`rstdLocal0_/rstdLocal1_`）并补 `V_MTE2` 同步后逐位一致。

### 17.3 对拍与隔离计时（07:42–07:54，卡 0）

- **PARITY_OK**：4096×3072×384（双缓冲路径）、4096×2048×256（双缓冲）、4096×4096×512（串行回退）、100×3072×384（tail）、32×3072×384（T<64）的 out/rstd/dx/dgate/dw **全部逐位一致**。
- 隔离计时（旧→新）：4096×3072 fwd **119.5→97.4 µs（−18%）**、bwd **215.6→161.0 µs（−25%）**、合计 335.1→258.4 µs（−23%）；4096×2048 fwd 102.9→82.5、bwd 166.5→144.7 µs；4096×4096（串行）fwd 124.7→119.4、bwd 262.5→238.8 µs。

### 17.4 同卡 A/B（`full32b` = N3 v1 vs `full32c` = full32b + 替换 N3 v2 `.o`；`.json` 配置相同）

- **2 卡**（卡 0,1，07:55:30–07:58:03，ALL_OK）：base 中位 **1.3500 s**（1.350–1.377，均值 1.3516）/74.73 GiB/6,067 tok/s/loss 12.6736→9.5249；cand 中位 **1.3450 s**（1.344–1.349，均值 1.3451）/74.73 GiB/**6,092 tok/s**/loss 12.6736→9.5242；差 **−5 ms（逐 step 相对差中位 0.37%，tps +0.4%）**、峰值不变、loss 差 ≤0.0017、0 failure。
- **4 卡**（卡 0–3，07:59:20–08:01:48，ALL_OK）：base 中位 **1.3360 s**（1.335–1.348，均值 1.3367）/68.76 GiB/12,261 tok/s/loss 12.6156→9.5961；cand 中位 **1.3280 s**（1.328–1.336，均值 1.3289）/68.76 GiB/**12,333 tok/s**/loss 12.6156→9.5979；差 **−8 ms（逐 step 相对差中位 0.60%，tps +0.6%）**、峰值不变、loss 差 ≤0.0084、0 failure。
- 全量 32 算子重编（含 N3 v2 + modrms v2 + conv bwd 合并 VF）08:02:44 启动，但为把 finalize 算子一并纳入而于 08:07 停止，改由第 28 轮的 33 算子全量重编（08:17:32–08:48:57）取代；`full32c` 的替换式 `.o` 保留为 N3 v2 A/B 的 base。
- 证据：`iteration1/n9_n3v2/`（v1 备份/v2 内核头文件、部署/测试/替换/AB 脚本、对拍与计时日志 `n3v2_parity.log`、2/4 卡 A/B 日志）。

## 18. 第 28 轮：modulated_rmsnorm_finalize 算子与 33 算子干净全量构建（2026-12-30 08:04–08:54）

### 18.1 动机

- full32b profile 中 `ModulatedRmsnormBwd` 110 次 6.24 ms/步之外，`_stable.npu_modulated_rmsnorm_bwd` 的 Python wrapper 每 visit 还做：`du_partial.sum(dim=0)` + `db_partial.sum(dim=0)`（2×ReduceSum，220 次/步 ≈1.4 ms）+ `1+gamma` Adds（0.26 ms）+ 2×Muls（0.5 ms）+ 3×Casts（0.6 ms）≈ 2.8 ms/步。把这些合成移入一个内核 `modulated_rmsnorm_finalize(du_partial[64,D] fp32, db_partial[64,D] fp32, weight[D], gamma[D], t, d) -> (dw, dgamma, dbeta)`。

### 18.2 实现

- 生成器 `gen_modrms_finalize.py`（`.npu-plan/n10_modfin/`）：op_def（4 输入 3 输出、attr logical_t/logical_d）、tiling（`rows = min(t, GetCoreNumAiv())` 与 bwd 的 usedCoreNum 一致；`blockDim = min(D/64, coreNum)`）、aclnn/l0op、stable 适配器、kernel。
- kernel：每个核负责若干 64 列切片（D=3072 → 48 切片/48 核 = 1 片/核）；用 `DataCopyParams` 2D 一次载入 `[rows,64]` 的 du/db partial（stride `(D-64)/8` blocks）；行循环 `Add` 累加（≤64 次）；`dw=du*(1+gamma)`、`dgamma=du*weight`、`dbeta=db`，`CAST_RINT` 转 bf16 写回；UB 约 26 KB。
- `_stable.py`：新增 `npu_modulated_rmsnorm_finalize` 包装，`npu_modulated_rmsnorm_bwd` 改为调用 finalize 算子（返回签名不变，PithTrain 侧无需改动）；fork 注册（stable_ops.cpp/`_stable.py`/`__init__.py`/check_packaged_wheel_api.py）由 `patch_fork_add_modfin.py` 完成。
- 3 算子 wheel（modrms fwd/bwd/finalize）08:14:22 构建完成；部署时曾因杀掉上一个构建导致 ascend_protobuf 临时目录竞态（`opening dependency file ... No such file or directory`），清 `tmp/pip-*` 后重建成功。

### 18.3 对拍与隔离计时（08:16–08:17，卡 0）

- 旧 wrapper（full32b）vs 新 wrapper（`fla_native_modfin`）：4096×3072 的 dx/dw/dγ/dβ **全部逐位一致**；128×4096 的 dγ 差 1 个 bf16 ULP（max_abs 1.22e-4、rel 2.6e-5，行累加顺序差异，容差内）；100×256、32×64 全逐位一致 → **PARITY_OK**。
- wrapper 隔离计时（含 Python 间隙）：4096×3072 189.0→175.7 µs；128×4096 190.4→155.2 µs。

### 18.4 33 算子干净全量构建与 A/B

- **full33 构建**（32 + `modulated_rmsnorm_finalize`，含 N3 v2 + modrms v2 + conv bwd 合并 VF 源码）08:17:32–08:48:57 完成（25 MB，sha256 `c9cb26c6…49b3d`），安装 `fla_native_full33`；核对内核 `.o`：N3 fwd/bwd、conv bwd 三个变体、modrms fwd/bwd 的 md5 与 `full32c` **完全一致**（干净重编可复现替换式包）；`modulated_rmsnorm_finalize` 内核存在；tiny 冒烟 PASS（logits max_abs 0.004036、cos 0.999992、grad ratio 1.000224，与基线一致）。
- **同卡 2 卡 20 步 A/B**（卡 1,2，08:50:35–08:53:05，ALL_OK；base `full32c`=旧 wrapper vs cand `full33`=finalize 算子 + 干净重编；两臂均开三内核 + FusedGradLinear + modrms v2 + N3 v2 + convbwd）：
  - base：中位 **1.3430 s**（1.343–1.361，均值 1.3441）/74.73 GiB/6,099 tok/s/loss 12.6736→9.5253/0 failure。
  - cand：中位 **1.3420 s**（1.342–1.365，均值 1.3435）/74.73 GiB/6,102 tok/s/loss 12.6736→9.5247/0 failure。
  - 差 **−1 ms（逐 step 相对差中位 0.07%）**、峰值不变、loss 差 ≤0.0019、0 failure：方向一致但幅度小于 profile 估算的 2.8 ms（finalize 内核自身每 visit 约 10–15 µs，抵消了大半），属噪声内的小幅正收益；保留在 full33 中（无回退、逐位对拍通过）。
- 当前最佳 2 卡 **1.342 s / 74.73 GiB / 6,102 tok/s**（`fla_native_full33`）；4 卡 1.328 s/68.76 GiB（full32c，full33 待复测）；8 卡 1.326 s/65.77 GiB（full32b 单臂）。
- 证据：`iteration1/n10_modfin/`（算子包、生成/补丁/部署/测试/AB 脚本、`modfin_parity.log`、A/B 与驱动日志）。

### 18.5 第 29 轮：full33 4 卡 A/B 与 full33 profile（2026-12-30 08:55–09:08）

- **4 卡 A/B**（卡 0–3，重试后 09:00:57–09:03:31，ALL_OK；base full32c vs cand full33）：base 中位 **1.3290 s**（1.328–1.330，均值 1.3290）/68.76 GiB/12,329 tok/s/loss 12.6156→9.5953；cand 中位 **1.3280 s**（1.327–1.330，均值 1.3281）/68.76 GiB/**12,339 tok/s**/loss 12.6156→9.5967；差 **−1 ms（逐 step 相对差中位 0.08%）**、峰值不变、loss 差 ≤0.0017、0 failure。首次尝试 cand 在 08:58 以 `NPUEvent.cpp:136 AclQueryEventRecordedStatus error code 5` 失败（环境瞬态，重试正常）。与 2 卡（−1 ms、0.07%）一致。
- **full33 profile**（`iteration1/logs/profile_full33/`，卡 0,1，steps 2–3；profiled 步 1.436 s、峰值 74.73 GB）：
  - **N3 v2 原位收益确认**：`FusedGatedGroupRmsnormFwd` 6.48→**3.73 ms/步**（−2.75，−42%）、`Bwd` 10.08→**6.68 ms/步**（−3.40，−34%）→ 合计 **−6.15 ms/步**（大于隔离估计 −4.5 ms）。
  - **finalize**：`ModulatedRmsnormFinalize` 110 次 **0.70 ms/步**（6.4 µs/次）；wrapper 侧 `ReduceSum` 1120→900（−220 次，7.04→6.12 ms）、`InplaceCopy_Cast` 965→415（−550 次，1.86→1.03 ms）、`Mul` 1166→946（−220 次，11.71→11.21 ms）→ 净约 −0.9 ms/步，与 A/B −1 ms 一致。`ModulatedRmsnormFwd/Bwd` 不变（4.64/6.23）。
  - **compute 侧内核（非 hcom）**：full32b 1340.93→full33 **1332.78 ms/步（−8.15）**；总内核 1423.04→1457.67 的差异来自 hcom 通信噪声（82.11→124.89 ms/步，外部波动）。`step_trace_time`：Computing **1,321.6 ms/步**、通信未掩盖 20.3 ms、Overlapped 104.6 ms、Free 7.7 ms。
  - 其余内核与 full32b 同量级：MatMulV3 390.34、BwdFinalize 214.63、FwdPrepare 110.12、FusedMatMul 94.24、BwdDhu 88.30、ChunkFwdH 53.63+53.59、BwdIntra 48.95、FwdO 36.45、BnsdPack 20.64、Add 17.01、CausalConv1dBwd 16.62、Addcdiv 12.63、Mul 11.21、BnsdUnpack 9.84、ChunkCat（FSDP2）10.7、ReluSquareBwd 7.82、ReduceSum 6.12、FusedGatedGroupRmsnormBwd 6.68、ModRmsBwd 6.23、FusedGatedGroupRmsnormFwd 3.73、ModRmsFwd 4.64、finalize 0.70。
- GDN `FwdPrepare` 调研：MIX AIC+AIV 融合内核（~1 万行，blockDim=coreNum 全核利用，arch35/arch92 双实现），无配置/tiling 杠杆，进一步优化需 N2 级内核改造。

## 19. 第 30 轮：attention BSND 布局 + 原生 GQA（2026-12-30 09:09–09:30）

### 19.1 动机与探针（`probe_fa.py`/`probe_fa2.py`）

- full33 profile 中 full-attention（15 次/步）：FA fwd 4.19 ms（279.6 µs/次）、FA grad 11.93 ms（795.6 µs/次）；相关拷贝/重复：`RepeatInterleave` 0.35 ms（30 次）、`InplaceCopy_Transpose [4096,24,128]` 0.22、`RepeatInterleave Transpose [4096,8,128]` 0.21、`FA grad Transpose` 0.25 → 约 **1.03 ms/步** + 反向 `repeat_interleave_backward` 的 sum（~0.55 ms）。
- 当前 `dory2_attention`：q/k/v `transpose(0,1).unsqueeze(0).contiguous()`（BNSD，拷贝）、KV `repeat_interleave` 到 24 头、`npu_fusion_attention(..., "BNSD", atten_mask=2048² bool, sparse_mode=3)`、输出转回 [T, H·D]。
- 探针（T=4096, Hq=24, Hkv=8, D=128, bf16）：`BNSD+mask` 302.4 µs（参考，diff=0）；**`nomask` 531.5 µs 且 diff=1.71（错误且更慢）→ mask 必须保留**；`BSND mask2d sp3` 302.7 µs、diff=0；`BSND mask4d sp3` 报错；**`GQA_BNSD+mask`（k/v 8 头直接传，head_num=24）302.9 µs、diff=0 → 原生 GQA 可用**；`sparse_mode=2` 同样 300.5 µs、diff=0。

### 19.2 改动

- `dory2_attention` 改为 BSND：输入 `[B,T,H,D]`（`unsqueeze(0)` 视图，无拷贝），`npu_fusion_attention(..., query.shape[2], "BSND", ...)`，**不再 repeat_interleave KV**（原生 GQA），输出 `[B,T,H,D]` 直接 `reshape(tokens, -1)`（视图）。
- `Dory2Attention.forward`：dense 与 varlen 两路径都改用 BSND 视图；非 fused 回退路径在 `scaled_dot_product_attention` 前后做 transpose(1,2)（保持 [B,H,T,D] 语义）。
- 合入生产 `dory2_fused.py`（md5 `e41f8738…a0931`）、`dory2.py`（md5 `e20996de…83bec`）；注意本地 `Path.write_text` 默认写 CRLF，已统一转回 LF 后同步（prod/exp 副本 md5 一致）。prod tiny 回退冒烟 PASS（grad ratio 1.000206）。

### 19.3 对拍与 A/B

- **op 级对拍**（T=4096, Hq=24, Hkv=8, D=128，卡 0）：out **逐位一致**；dq max_abs 7.63e-6（rel 9.2e-5）；dk 4.88e-4（rel 4.3e-3）、dv 3.91e-3（rel 5.4e-3）——GQA 原生反向按 query-head 组求和顺序与 `repeat_interleave_backward` 不同导致的 bf16 舍入级差异。tiny（exp-attn + full33）PASS：logits 与基线一致（cos 0.999992），grad ratio 1.000206（旧 1.000224）。
- **同卡 2 卡 20 步 A/B**（卡 0,1，09:24:14–09:26:49，ALL_OK；base exp-rmsk=旧 attention vs cand exp-attn=新 attention，均 full33 包 + 全内核；前两次窗口遇瞬态失败，第 3 次干净）：
  - base：中位 **1.3440 s**（1.343–1.351，均值 1.3439）/74.73 GiB/6,097 tok/s/loss 12.6736→9.5241/0 failure。
  - cand：中位 **1.3400 s**（1.339–1.343，均值 1.3401）/**73.68 GiB**/6,114 tok/s/loss 12.6736→9.5248/0 failure。
  - 差 **−4 ms（逐 step 相对差中位 0.22%，tps +0.3%）**、峰值 **−1.05 GiB**、loss 差 ≤0.0026、0 failure → 通过门禁。
- 当前最佳 2 卡 **1.340 s / 73.68 GiB / 6,114 tok/s**（full33 + 新 attention）；4 卡 1.328 s/68.76 GiB（新 attention 未 4 卡复测）；8 卡 1.326 s/65.77 GiB（full32b 单臂）。
- 证据：`iteration1/n11_attn/`（探针脚本与日志、对拍脚本与日志、补丁/部署/AB 脚本、A/B 日志）。

### 19.4 第 31 轮：4 卡配对 A/B（09:35–09:41）

- 为隔离 attention 改动，另建 `pith-train-exp-oldattn` = exp 副本回退 attention 补丁（其余代码相同，均 full33 包 + 全内核）。
- **4 卡 A/B**（卡 0–3，attempt 3，09:38:30–09:41:09，ALL_OK；前两次窗口瞬态失败）：base（旧 BNSD+KV repeat）中位 **1.3290 s**（1.328–1.332，均值 1.3291）/68.76 GiB/12,332 tok/s/loss 12.6156→9.5969；cand（BSND+GQA 原生）中位 **1.3240 s**（1.323–1.327，均值 1.3242）/**67.70 GiB**/12,377 tok/s/loss 12.6156→9.5978；差 **−5 ms（逐 step 相对差中位 0.38%，tps +0.4%）**、峰值 **−1.06 GiB**、loss 差 ≤0.0015、0 failure。与 2 卡（−4 ms、−1.05 GiB）一致。
- 当前最佳：2 卡 **1.340 s / 73.68 GiB / 6,114 tok/s**、4 卡 **1.324 s / 67.70 GiB / 12,377 tok/s**（full33 + 新 attention）；8 卡 1.326 s/65.77 GiB（full32b 单臂，新 attention 未 8 卡复测）。
- 剩余项分析：`Add` 17.0 ms/步中 818 次全张量 [4096,3072] 加（14.7 ms）主要来自 124 次残差加 + 1548 次 `AccumulateGrad`（多 loop 重复访问参数与多用途激活的梯度累加，autograd 结构决定）；finalize 内核 6.4 µs/次主要为 2D 跨步 DataCopy 延迟；relu2 与 GEMM 融合需自研 GEMM epilogue（N2 级）。

## 20. 第 32 轮：多投影共享输入 `multi_linear`（dx 累加融进 GEMM epilogue，2026-12-30 09:42–09:53）

### 20.1 动机（full33 profile 分析）

- 818 次全张量 [4096,3072] Add/步（14.7 ms）的构成：124 次层残差加 + ~1548 次 `AccumulateGrad`。其中 **GDN 层 6 个投影共享输入 x**（z_proj 3072、v_proj 9216、k_proj 1536、q_proj 512、b_proj 288、a_proj 96）→ 反向时 autograd 对 x 的 6 个梯度做 5 次 `add_`（18 µs/次）→ **280 次/步 ≈ 5.0 ms**；attention 的 q/k/v 3 个投影 → 2 次/步 × 15 = 30 次 ≈ 0.54 ms。

### 20.2 实现

- `dory2_opmem.py` 新增 `MultiProjFunction` + `multi_linear(x, modules)`：forward 仍对每个 weight 调 `F.linear(x, w)`（与分别调用 FusedGradLinear 完全一致）；backward 对每个投影先写 `w.grad`（与 FusedGradLinearFunction 相同的 `matmul`/`addmm_` 累加），并把 `dx = g_0 @ W_0` 后对其余投影用 `dx.addmm_(g_i, W_i)`（beta=1）累加——把原来 autograd 的 5 次/2 次独立 Add 换成 GEMM epilogue 内的累加。子模块与权重不变（state dict/checkpoint 兼容）；不满足条件（无 grad、有 bias、非 fused）回退逐模块调用。
- `dory2.py`：`Dory2GatedDeltaProduct.forward` 的 6 个投影改为 `multi_linear(x, (z, v, k, q, b, a))`；`Dory2Attention.forward` 的 q/k/v 改为 `multi_linear(x, (q, k, v))`。
- 合入生产 `dory2_opmem.py`（md5 `2bd00af2…c7d3f`）、`dory2.py`（md5 `01d5219f…0f8045`），prod/exp 副本 md5 一致；prod tiny 回退冒烟 PASS（grad ratio 1.000242）。

### 20.3 对拍与 A/B

- **op 级对拍**（T=4096, D=3072, GDN 6 个投影形状，卡 0）：全部输出 y0..y5、`dx`、`dw0..dw5` **逐位一致（bitwise=True）**。tiny（exp-mproj + full33）：logits max_abs 0.004036、cos 0.999992（一致），grad ratio 1.000242（旧 1.000206），TINY_RC=0。
- **同卡 2 卡 20 步 A/B**（卡 1,2，09:47:25–09:50:21，ALL_OK；base exp-rmsk vs cand exp-mproj，均 full33 包 + 全内核）：base 中位 **1.3400 s**（1.339–1.348，均值 1.3406）/73.68 GiB/6,115 tok/s/loss 12.6736→9.5254/0 failure；cand 中位 **1.3370 s**（1.335–1.349，均值 1.3378）/73.68 GiB/6,128 tok/s/loss 12.6736→9.5248/0 failure；差 **−3 ms（逐 step 相对差中位 0.22%，tps +0.2%）**、峰值不变、loss 差 ≤0.0021、0 failure → 通过门禁（小于按 310 次 Add 估算的 5.5 ms：部分 Add 与通信/其他流重叠，且 `addmm_` 需读写 dx 有额外开销）。
- 当前最佳 2 卡 **1.337 s / 73.68 GiB / 6,128 tok/s**；4 卡 1.324 s/67.70 GiB（mproj 未 4 卡复测）；8 卡 1.326 s/65.77 GiB（full32b 单臂）。
- 证据：`iteration1/n12_mproj/`（补丁/部署/对拍/AB 脚本、`mproj_parity.log`、A/B 与驱动日志）。

### 20.4 第 33 轮：4 卡配对 A/B 与 lerp/addcmul 探针（2026-12-30 09:54–10:04）

- **4 卡 A/B**（卡 2,3,4,5，attempt 8，10:01:37–10:03:57，ALL_OK；base `exp-oldmproj`=回退 mproj vs cand exp=新 mproj，均 full33 包 + 新 attention + 全内核；前两次 base 失败是 `exp-oldmproj` 回退脚本误删 `_MODRMS_OPS = None` 导致 `NameError`，修复后正常）：base 中位 **1.3240 s**（1.324–1.381，含 1 步离群，均值 1.3276）/67.70 GiB/12,370 tok/s/loss 12.6156→9.5969；cand 中位 **1.3200 s**（1.319–1.321，均值 1.3203）/67.70 GiB/**12,408 tok/s**/loss 12.6156→9.5996；差 **−4 ms（逐 step 相对差中位 0.30%，tps +0.3%）**、峰值不变、loss 差 ≤0.0122（`addmm_` 的 bf16 舍入路径差异，末步差 0.0027）、0 failure。
- **`torch.lerp` / `addcmul` 探针**（`probe_lerp.py`，[4096,3072] bf16，fwd+bwd 合计）：`state + gate*(new_state − state)` 手动 3 内核 243.8 µs（broadcast gate）vs `torch.lerp` 214.0 µs（−29.8）；full step 217.6 vs 194.4（−23.2）；`out + mix*input_h` 192.7 vs `addcmul` 173.1（−19.5）。fwd 差 0.0156（bf16 舍入级）。应用到 4 个 loop 的 seam/state_update/entry 合计仅约 **−0.3 ms/步（0.02%）**，收益过小且引入 bf16 舍入差异 → **不采用**。
- 当前最佳：2 卡 **1.337 s / 73.68 GiB / 6,128 tok/s**、4 卡 **1.320 s / 67.70 GiB / 12,408 tok/s**（full33 + 新 attention + multi_linear）；8 卡 1.326 s/65.77 GiB（full32b 单臂，新 attention/mproj 未 8 卡复测）。
- 证据：`iteration1/n12_mproj/mproj4_ab_*`、`probe_lerp.py`/`probe_lerp.log`、`make_exp_oldmproj.py`/`fix_exp_oldmproj.py`。

### 20.5 第 34 轮：最新配置 profile（2026-12-30 10:06–10:10）

- `iteration1/logs/profile_latest/`（卡 1,2，steps 2–3；profiled 步 1.491 s）vs `profile_full33`：
  - **attention 拷贝/重复全部消失**：`RepeatInterleave` 30→0（0.35→0）、`RepeatInterleave Transpose` 30→0（0.21→0）、`FA grad Transpose` 15→0（0.25→0）；`InplaceCopy_Transpose` 411→336（1.90→1.03）；`FA grad` 11.93→**11.04**（−0.89）。
  - **multi_linear**：`AddAiCore_Add` 1952→**1642** 次（17.01→**11.34 ms**，−5.67）；`MatMulV3` 2483→2173 次（390.34→348.41，−41.9）与 `Addmm_FusedMatMul` 771→**1081** 次（94.24→**138.08**，+43.8）相抵——`dx.addmm_` 的 epilogue 需读写 dx，抵消了部分 Add 节省；净 −3.8 ms/步（与 2 卡 A/B −3 ms、4 卡 −4 ms 一致）。
  - `ReduceSum` 900→870（−30，来自 repeat_interleave_backward 的 sum 消失）；其余内核同量级：BwdFinalize 214.86、FwdPrepare 110.16、BwdDhu 88.43、ChunkFwdH 53.76+52.44、BwdIntra 49.04、FwdO 36.48、BnsdPack 20.89、CausalConv1dBwd 16.65、Addcdiv 12.67、GDN Transpose 11.62。
  - **non-hcom compute 内核：full33 1332.78→latest 1324.09 ms/步（−8.69）**（总内核 1457.67→1398.72 的差异主要来自 hcom 通信噪声 124.89→74.63）；`step_trace_time`：Computing **1,314.9 ms/步**、通信未掩盖 32.1 ms、Overlapped 42.6 ms、Free 8.3 ms。
- 8 卡最新配置测量驱动（`wait_and_run_latest_n8.sh`，150 次尝试）10:10:57 启动，等干净 8 卡窗口。

### 20.6 第 36 轮：2 卡 40 步稳定性验证（2026-12-30 10:29:58–10:32:56）

- 最新配置（exp-rmsk + full33 + 新 attention + multi_linear，全部内核开关=1）2 卡 40 步（卡 1,2，`run_latest_n2_40.sh`，RC=0）：
  - **步时**（步 2–40）：中位 **1.3360 s**、范围 1.335–1.340、均值 1.3364、标准差 **0.8 ms**；无任何一步 >1.36 s。
  - **显存**：第 1 步 warmup 66.01 GiB，**第 2 步起恒为 73.68 GiB 直到第 40 步**（无泄漏/漂移）。
  - **loss**：12.6736（步 1）→ 9.0942（步 20）→ 8.9453（步 40），单调下降；tps 中位 6,130；0 failure。
- 证据：`iteration1/logs/latest_n2_40.log`、`latest_n2_40_out.log`、`run_latest_n2_40.sh`。

### 20.7 第 37 轮：8 卡窗口阻塞取证 + FSDP2 内部开销排查（2026-12-30 10:42–11:10）

- **8 卡测量驱动（第一轮）超时**：`wait_and_run_latest_n8.sh` 150 次尝试（10:10:57–11:04:36，约 54 分钟）期间从未出现 8 卡同时空闲的窗口（最多 6 卡；10:25 为 6 卡、10:33 为 5 卡、10:57 仅 1 卡、11:05 为 0 卡），驱动以 `TIMEOUT` 退出。证据：`iteration1/logs/latest_n8_wait/`（驱动日志、检查脚本、卡占用快照）。11:06:17 已重启驱动（150 次尝试）。
- **FSDP2 内部开销排查**（`profile_latest/kernel_details.csv`，2 卡）：`ChunkCat` 31 次/步 10.77 ms、`SplitWithSize` 31 次 4.53 ms、`ForeachCopy` 40 次 5.52 ms、`InplaceCopy_Slice/ViewCopy/Cast/Transpose` 合计 ~8.0 ms，总计约 28.8 ms/步（2.2%）。来源为 torch 2.x FSDP2 `_fsdp_collectives.py` 的 `chunk_cat_mixed_dtype`（reduce-scatter 输入拼装）、`split_with_sizes_copy`（all-gather 输出切分）与 `_foreach_copy_`（all-gather 输入拷贝）；它们按参数字节数搬运，无配置杠杆（已查 `reshard_after_forward` 等设置），如需省只能改通信打包路径（属 FSDP2 内部结构，本轮不动）。
- **备注**：11:07 起节点 SSH 密钥交换持续超时（TCP 22 可连、ping 通，KEX 无响应），远端负载/网络瞬时问题；驱动在远端独立运行不受影响，本机侧等待恢复后再取结果。

### 20.8 第 38 轮：8 卡最新配置测量完成（2026-12-30 11:09:01–11:10:34，卡 0–7，attempt 6，ALL_OK）

- 驱动重启（11:06:17）后 attempt 6 取得 8 卡窗口并完成（RC=0）：最新配置（exp-rmsk + full33 + 新 attention + multi_linear，全内核开关=1）8 卡 20 步：
  - 步时（步 2–20）：中位 **1.3110 s**、范围 1.310–1.335、均值 1.3155、标准差 8.4 ms（含 3 步 1.33 级外部抖动离群）；tps 中位 **24,985**（24,540–25,014）；loss 12.5819→9.5141；0 failure。
  - 显存：步 1 预热 62.80 GiB，**步 2 起恒为 64.72 GiB**。
  - 较 full32b 单臂（1.326 s / 65.77 GiB / 24,720 tok/s）：**−15 ms（−1.1%）、−1.05 GiB、+1.1% tok/s**，与 attention（−1.05 GiB）与 multi_linear（−4 ms）预期一致。
  - 相对 FSDPTurbo 8 卡最优（0 层重算 1.4881 s / 83.21 GiB / 22,020 tok/s）：**步时 −11.9%、峰值 −18.49 GiB、吞吐 +13.5%**。
- 阻塞取证：第一轮驱动（10:10:57–11:04:36，150 次尝试）无 8 卡窗口 → TIMEOUT（`iteration1/logs/latest_n8_wait/`）；11:07 起 SSH 默认 chacha20-poly1305 协商无响应（TCP 22 可连、KEX 超时），节点与驱动实际正常——改用 `-o Ciphers=aes128-ctr -o KexAlgorithms=curve25519-sha256` 后恢复。
- 证据：`iteration1/logs/latest_n8.log`、`latest_n8_driver_attempt2.log`、`latest_n8_out_attempt2.log`、`run_latest_n8.sh`、`wait_and_run_latest_n8.sh`。

### 20.9 第 39 轮：生产树端到端复现验证（2026-12-30 12:53:07–12:54:44，卡 0,2，RC=0）

- 目的：验证**生产目录** `pith-train-npu`（与实验副本 md5 一致：`dory2_opmem.py` `2bd00af2…`、`dory2.py` `01d5219f…`、`dory2_fused.py` `e41f8738…`、`script_fused.py` `e8b23aad…`）直接配 `fla_native_full33` 包，不经实验副本即可复现最终数字。
- 结果（2 卡 20 步，`run_prod_n2_latest.sh`）：步时（步 2–20）中位 **1.3370 s**、范围 1.336–1.360（1 步外部抖动）、均值 1.3379、标准差 5.3 ms；峰值 **73.68 GiB**（步 1 预热 66.01）；tps 中位 **6,129**；loss 12.6736→9.5244；0 failure。
- 与 A/B cand（1.3370 s / 73.68 GiB / 6,128 tok/s）逐项一致 → 生产树复现确认。
- 证据：`iteration1/logs/prod_n2_latest.log`、`prod_n2_driver.log`、`prod_n2_out.log`、`run_prod_n2_latest.sh`、`wait_and_run_prod_n2.sh`。
