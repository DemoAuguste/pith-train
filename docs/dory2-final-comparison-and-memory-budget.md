# Dory2-4B NPU 训练：PithTrain vs FSDPTurbo 最终对比、显存预算与优化台账（截至第 38 轮，2026-12-30）

> 本文件汇总第 1–34 轮的最终结果、显存预算、逐项优化台账、可复现清单与剩余杠杆。逐轮细节见
> [dory2-fused-gated-rmsnorm-kernel-plan.md](./dory2-fused-gated-rmsnorm-kernel-plan.md)、
> [dory2-npu-op1-zero-recompute-report.md](./dory2-npu-op1-zero-recompute-report.md)、
> [dory2-component-min-gap-and-roadmap.md](./dory2-component-min-gap-and-roadmap.md)。
> 所有数值来自同卡配对 A/B 或单臂测量，原始日志见 `.npu-plan/dory2_fused_evidence/iteration1/`。

## 1. 最终对比（PithTrain 最新配置 vs FSDPTurbo）

PithTrain 最新配置：生产/实验代码（`dory2.py`/`dory2_fused.py`/`dory2_opmem.py` 最新 md5 见 §5）+ 私有
`fla_native_full33` 包（33 算子：三内核 N3 v2 / relu2 / pack / modrms v2 / conv bwd 合并 VF / finalize），
BF16、4 loops、seq=4096、micro-batch 1、AdamW、0 层激活重算、`DORY2_HOST_SCRATCH=1`、
`PITHTRAIN_FUSED_GRAD_CLIP=1`、`PITHTRAIN_GC_INTERVAL=4`。

| 卡数 | PithTrain 步时（中位） | 峰值显存 | tok/s | FSDPTurbo 最优（配置） | 步时优势 | 显存优势 |
|---:|---:|---:|---:|---|---:|---:|
| 2 | **1.337 s**（1.335–1.349，A/B cand） | **73.68 GiB** | 6,128 | 1.589 s / 79.87 GiB（终态） | −15.9% | −6.19 GiB |
| 4 | **1.320 s**（1.319–1.321，A/B cand） | **67.70 GiB** | 12,408 | 1.591 s / 74.12 GiB（4 层重算） | −17.0% | −6.42 GiB |
| 8 | **1.311 s**（1.310–1.335，最新代码单臂，卡 0–7） | **64.72 GiB** | 24,985 | 1.488 s / 83.21 GiB（0 层重算） | −11.9% | −18.49 GiB |

- FSDPTurbo 4 卡 0 层重算会显存悬崖（7.826 s / 86.09 GiB）；8 卡 4 层重算 1.582 s / 71.25 GiB。
- PithTrain 在 2/4/8 卡上步时与峰值显存均优于 FSDPTurbo 逐项较优值；8 卡最新代码（full33 + 新 attention
  + multi_linear）单臂测量已取得（11:09:01–11:10:34，卡 0–7，20 步，0 failure）：中位 **1.3110 s**
  （1.310–1.335，均值 1.3155，含 3 步 1.33 级离群）、峰值 **64.72 GiB**（步 1 预热 62.80）、**24,985 tok/s**、
  loss 12.5819→9.5141。较 full32b 单臂（1.326 s/65.77 GiB/24,720 tok/s）**−15 ms、−1.05 GiB、+1.1% tok/s**，
  与 attention（−1.05 GiB）和 multi_linear（−4 ms）的预期一致。
- **稳定性**（第 36 轮，2 卡 40 步，卡 1,2，RC=0）：步时（步 2–40）中位 **1.3360 s**、1.335–1.340、均值 1.3364、
  标准差 0.8 ms；峰值显存第 2 步起恒为 **73.68 GiB** 直到第 40 步（无泄漏/漂移）；loss 12.6736→8.9453；
  tps 6,130；0 failure（证据 `iteration1/logs/latest_n2_40.log`）。
- **生产树端到端复现**（第 39 轮，2 卡 20 步，卡 0,2，RC=0）：直接用生产目录 `pith-train-npu`（与实验副本
  md5 一致：`dory2_opmem.py` `2bd00af2…`、`dory2.py` `01d5219f…`、`dory2_fused.py` `e41f8738…`、
  `script_fused.py` `e8b23aad…`）+ `fla_native_full33` 运行：步时中位 **1.3370 s**（1.336–1.360，均值 1.3379）、
  峰值 **73.68 GiB**、**6,129 tok/s**、loss 12.6736→9.5244、0 failure，与 A/B cand 逐项一致
  （证据 `iteration1/logs/prod_n2_latest.log`）。
- **8 卡最新代码测量窗口取证**（第 37–38 轮）：第一轮驱动 150 次尝试（10:10:57–11:04:36）期间未出现
  8 卡同时空闲（最多 6 卡、11:05 为 0 卡）→ `TIMEOUT`（证据 `iteration1/logs/latest_n8_wait/`）；
  11:06:17 重启驱动后 **attempt 6（11:09:01，卡 0–7）取得窗口，11:10:34 ALL_OK**（证据
  `iteration1/logs/latest_n8.log`、`latest_n8_driver_attempt2.log`）。期间 SSH 默认 chacha20-poly1305
  协商无响应（TCP 22 可连但 KEX 超时），改用 `-o Ciphers=aes128-ctr` 后恢复（节点一直在线、驱动正常完成）。

## 2. 显存预算（模型参数来自 HF safetensors 头精确统计）

| 类别 | 参数量 | 占比 |
|---|---:|---:|
| recurrent_layers（24 层） | 1.5285 B | 37.1% |
| output_layers（14 层） | 0.9380 B | 22.8% |
| input_layers（14 层） | 0.8316 B | 20.2% |
| lm_head | 0.4027 B | 9.8% |
| embed_tokens | 0.4027 B | 9.8% |
| state_update / loop_seam / loop_conditioner / norm_f | 0.0128 B | 0.3% |
| **合计** | **4.1162 B** | 100% |

- 静态占用（BF16 参数 2 B + BF16 梯度 2 B + AdamW FP32 m/v 8 B = 12 B/参数，按卡数分片）：
  **2 卡 23.00 GiB/rank、4 卡 11.50 GiB/rank、8 卡 5.75 GiB/rank**。
- 实测峰值：73.68 / 67.70 / 64.72 GiB → 非静态部分（激活 + 未分片工作副本 + workspace + 通信缓冲）
  约 **50.68 / 56.20 / 58.97 GiB/rank**。FSDP2 单元 `reshard_after_forward=False`（embed/input/output 层、
  lm_head、root）使 forward 后参数保持未分片，unsharded 工作副本约 7.6 GiB（root 2.85 + 其余 4.79）。
- 显存优化来源：OP1 自定义 autograd 重算 FP32 中间量（省 ~8–9 GiB，使 0 层重算可行）、FusedGradLinear
  的 `weight.grad.addmm_` 直接累加（无独立 wgrad 缓冲）、modrms 融合（省 normed 保存，峰值 −2.56 GiB，
  2/4/8 卡复现）、attention BSND+原生 GQA（去掉 KV repeat 与转置临时量，峰值 −1.05/−1.06 GiB）；
  可选余量：`DORY2_OPMEM_CONV_PRE=1` 再省 ~4 GiB（代价 +6.5 ms/步），或 1 层重算 [37]（−2.2 GiB，+24 ms）。

## 3. 逐项优化台账（isolated → 同卡 A/B）

| 轮次 | 优化 | 隔离收益 | 同卡 A/B（步时） | 峰值 | 证据 |
|---|---|---|---|---|---|
| 1–16 | OP1 自定义 autograd（零重算）+ 配置/调度 | 省 ~8–9 GiB | 2 卡 1.469→1.455 s | 77.30 GiB | `iteration1/reports/` |
| 17–18 | N3 融合 gated-group RMSNorm 内核（K0–K5） | fwd/bwd 融合 | 2 卡 −28 ms（1.99%）；4 卡 −28 ms（1.94%）；8 卡 −24 ms（1.68%） | 不变 | `n3_rmsnorm/` |
| 19 | relu2 自定义 autograd + 融合算子 | 逐位一致 | 2 卡 −5 ms（0.35%）；4 卡 −3 ms（0.21%） | 不变 | `n4_relu2/` |
| 20 | GDN `bnsd_pack`/`bnsd_unpack`（含资格修正） | 逐位一致 | 2 卡 −6~−7 ms（0.36–0.49%） | 不变 | `n5_bnsd/` |
| 21 | **FusedGradLinear**（`addmm_` 权重梯度累加） | addmm_ 0.745 vs 0.795 ms | 2 卡 −44 ms（3.10%）；4 卡 −43 ms（3.06%）；8 卡 −45 ms（3.23%） | 不变 | `n6_fuslin/` |
| 22 | pack 资格 bug 修正（前向 q/k/v 也走 pack） | 代码与 profile 一致 | 2 卡 −6 ms（0.36%） | 不变 | `n5_bnsd/pack_ab_fix_*` |
| 23 | 优化器 addcdiv 负结果（逐个 12.2 vs foreach 29.3 ms） | — | 不处理 | — | `n6_fuslin/probe_addcdiv.log` |
| 24 | **modrms v2**（循环条件调制 RMSNorm 融合，行级双缓冲） | fwd 45.7→28.4 µs、bwd 79.1→52.3 µs | 2 卡 −7 ms（0.51%） | −2.56 GiB（77.29→74.73） | `n7_modrms/` |
| 25 | **conv bwd 合并 dx+dw+db VF**（width=4，逐位一致） | 4096×9216 434→244 µs（−44%） | 2 卡 −12 ms（0.95%）；4 卡 −14 ms（1.04%） | 不变 | `n8_convbwd/` |
| 26 | 4 卡/8 卡 full32b 验证与 profile | — | 8 卡 full32b 单臂 1.326 s | 65.77 GiB | `n8_convbwd/`、`logs/profile_full32b/` |
| 27 | **N3 v2**（fused gated-group RMSNorm 行级双缓冲） | fwd 119.5→97.4 µs、bwd 215.6→161.0 µs（−23%） | 2 卡 −5 ms（0.37%）；4 卡 −8 ms（0.60%） | 不变 | `n9_n3v2/` |
| 28 | **modulated_rmsnorm_finalize 算子** + 33 算子干净全量构建 | wrapper 189→176 µs | 2 卡 −1 ms（0.07%）；4 卡 −1 ms（0.08%） | 不变 | `n10_modfin/` |
| 30 | **attention BSND 布局 + 原生 GQA** | 去掉 KV repeat/转置拷贝（~1.0 ms/步） | 2 卡 −4 ms（0.22%）；4 卡 −5 ms（0.38%） | −1.05/−1.06 GiB | `n11_attn/` |
| 32 | **multi_linear 多投影融合 dx 累加**（addmm_ epilogue） | 逐位一致 | 2 卡 −3 ms（0.22%）；4 卡 −4 ms（0.30%） | 不变 | `n12_mproj/` |
| 33 | lerp/addcmul 探针（省 ~0.3 ms/步） | −23~−30 µs/次 | 不采用（收益过小、bf16 舍入变化） | — | `n12_mproj/probe_lerp.log` |
| 34 | 最新配置 profile | non-hcom compute −8.69 ms/步 | — | — | `logs/profile_latest/` |
| 36 | 2 卡 40 步稳定性验证 | 步时标准差 0.8 ms、显存零漂移 | 中位 1.3360 s | 73.68 GiB（恒定） | `logs/latest_n2_40.log` |
| 37–38 | **8 卡最新代码测量**（full33 + 新 attention + multi_linear） | 窗口阻塞取证 + 重启后取得窗口 | 8 卡 **1.311 s**（1.310–1.335） | **64.72 GiB** | `logs/latest_n8.log` |

累计：2 卡 1.469→1.337 s（−9.0%）；4 卡 1.455→1.320 s（−9.3%）；8 卡 full32b 1.326→最新代码 1.311 s（−1.1%）；
相对 FSDPTurbo 2/4/8 卡 **−15.9%/−17.0%/−11.9%**，峰值 **−6.19/−6.42/−18.49 GiB**。

## 4. 最新 profile 算子版图（`iteration1/logs/profile_latest/`，2 卡，steps 2–3，profiled 步 1.491 s）

- 计算受限：`step_trace_time` Computing 1,314.9 ms/步、通信未掩盖 32.1 ms、Overlapped 42.6 ms、Free 8.3 ms。
- 最大项：MatMulV3 348.4 ms（2173 次）+ FusedMatMul 138.1 ms（1081 次）≈ 486.5 ms（37%）；
  GDN 复合算子内部 ~617 ms（BwdFinalize 214.9、FwdPrepare 110.2、BwdDhu 88.4、ChunkFwdH 53.8+52.4、
  BwdIntra 49.0、FwdO 36.5、GDN Transpose 11.6）；BnsdPack 20.9 + BnsdUnpack 9.8；CausalConv1dBwd 16.7；
  CausalConv1d 5.9 + Silu 2.9；N3 v2 3.7+6.7；modrms 4.6+6.2 + finalize 0.7；ReluSquare 6.1+7.8；
  Add 11.3（1642 次）；Addcdiv 12.7（774 次，优化器）；Mul ~11；ReduceSum 5.6；o-slice/do-scatter 5.3；
  FSDP2 内部 ChunkCat ~10.7、SplitWithSize ~4.6、ForeachCopy ~5.8。

## 5. 复现清单

- 生产代码（本地 `C:\code\pith-train-npu` 与远端 `/home/zh/npu_probe/pith-train-npu` md5 一致）：
  - `pithtrain/operators/dory2_opmem.py` `2bd00af24a71c282c952c7282f7c7d3f`
  - `pithtrain/models/dory2.py` `01d5219f9abb601c9392bff3620f8045`
  - `pithtrain/operators/dory2_fused.py` `e41f873836849c91ebffbcb8bdba0931`
- 私有算子包：`fla_native_full33`（33 算子 wheel，sha256 `c9cb26c6300d872c20f70802b9a9bd5b3eaa2721f590c885c500c85203149b3d`）；
  算子源码（含 N3 v2、relu2、modrms v2、modrms finalize、bnsd_pack/unpack、conv bwd 合并 VF 的
  `op_host`/`op_kernel` 与 stable 适配层、构建工程）已 vendor 进仓库 `ops/ascendc/fla_npu_native/`，
  构建入口 `ops/ascendc/build_wheel.sh`，布局与编译/运行/验证步骤见
  [npu-ascendc-ops-build-and-layout.md](./npu-ascendc-ops-build-and-layout.md)。
- 实验副本 `/home/zh/npu_probe/pith-train-exp-rmsk` 与生产代码同步（最新 md5 一致）。
- 入口脚本 `examples/pretrain_lm/dory2-4b-npu/script_fused.py` md5 `e8b23aad16d4e0b1fad815a18a268c5d`（生产与实验副本一致）；
  生产树直接运行 2 卡 20 步复现 1.3370 s / 73.68 GiB（第 39 轮，`iteration1/logs/prod_n2_latest.log`）。
- 运行环境变量：`HCCL_OP_EXPANSION_MODE=AIV HCCL_ALGO=ring TASK_QUEUE_ENABLE=1 MULTI_STREAM_MEMORY_REUSE=1
  HCCL_NPU_SOCKET_PORT_RANGE=61000-61050 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`；
  `DORY2_MODEL_DIR=/home/zh/dory2_work/hf/Dory2-4B-BF16 DORY2_SEQ=4096 DORY2_STEPS=20 DORY2_GB=<N>`；
  脚本内默认 `DORY2_HOST_SCRATCH=1`、`PITHTRAIN_GC_INTERVAL=4`、`PITHTRAIN_FUSED_GRAD_CLIP=1`、
  `DORY2_OPMEM_RMSNORM=1`、`DORY2_OPMEM_CONV_PRE=0`。
- 开关（全默认 1，共享包无算子自动回退）：`DORY2_OPMEM_RMSNORM_KERNEL`、`DORY2_OPMEM_RELU2_KERNEL`、
  `DORY2_GDN_PACK_KERNEL`、`DORY2_FUSED_LINEAR_GRAD`、`DORY2_MODULATED_RMSNORM_KERNEL`、`DORY2_GDN_LAYOUT=bnsd`。
- 命令：`torchrun --standalone --nproc-per-node=N examples/pretrain_lm/dory2-4b-npu/script_fused.py`；
  A/B 驱动脚本模板见 `.npu-plan/`（`wait_and_run_*_ab.sh`）。
- 门禁：`py_compile`、`git diff --check`、`tests/test_import_layers.py`（2 passed）、tiny 对拍
  （logits cos 0.999992、grad ratio 1.000242）、算子级逐位/bf16 舍入级对拍、同卡 A/B（步时、峰值、
  loss、0 failure）。
- 进展与结果 HTML 报告（自包含单文件，含 MFU 换算、逐轮收益来源与 5 张阶梯图）：
  `docs/dory2-progress-report.html`（md5 `778cdbd294526fc48a0c8e25b1e47b2a`），生成脚本
  `.npu-plan/make_dory2_report.py`。

## 6. 剩余杠杆与负结果

- **N2 原生 GDN**（最大长线杠杆）：GDN 子内核硬要求 `K == 128 && V == 128`，Dory2 的 Dk=64/Dv=32 被
  pad 到 128 → value 4×、key 2× 结构浪费，体现在 GDN 内部 ~617 ms/步与 BnsdPack/Unpack 30.7 ms/步；
  按头维打包会破坏各头独立衰减/状态语义，无法利用。
- GDN `FwdPrepare` 为 MIX AIC+AIV 全核融合内核（~1 万行），无配置/tiling 杠杆；`BwdFinalize` 亦为
  MIX 全核（taskGroupSize=4、headGroupNum=8、taskNum=1536、blockDim=min(AIC,1536)）。
- 剩余小项（合计 ~1–3 ms/步，收益递减）：conv fwd+SiLU 融合（需改 conv fwd 输出双写，~2.3 ms）、
  N3 bwd dw partial 归约入内核（~0.3 ms）、finalize 内核 6.4 µs/次（2D 跨步 DataCopy 延迟）、
  lerp/addcmul（~0.3 ms，不采用）。
- 残差加（124 次/步）与 `AccumulateGrad`（~1500 次小加/步）由 autograd 图结构决定；优化器 ~28–40 ms/步
  已接近内存带宽下限；FSDP2 内部 ChunkCat/SplitWithSize/ForeachCopy 属框架机制。
- 负结果：GDN BSND 布局（1.4280 vs 1.4290 s，不合入）、`_foreach_addcdiv_`（29.3 vs 12.2 ms）、
  `chunk_size=128`、`TASK_QUEUE_ENABLE=2`、`allow_internal_format`、`HCCL_IF_BASE_PORT` 无效、
  FA `nomask` 算错且更慢（mask 必须保留）、lerp/addcmul（收益过小）、优化器融合收益有限。
- 环境经验：共享节点外部任务频繁抢占卡/HCCL 端口；`HCCL_NPU_SOCKET_PORT_RANGE=61000-61050` 避免
  端口 16666 冲突；8 卡干净窗口稀少；驱动运行中不要覆盖其调用的脚本（应写临时文件后 `mv` 原子替换）。
  SSH 默认 chacha20-poly1305 协商无响应时用 `-o Ciphers=aes128-ctr`（KEX 用 curve25519-sha256）即可恢复。
  大文件传输若 scp/sftp 报 `Connection reset`/`Connection closed`，用单连接限速流式
  （1 KB 块、20 ms 间隔 `cat > file` 于 ssh stdin，本地脚本 `.npu-plan/push_docs.py`）可稳定完成。
