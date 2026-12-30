# PithTrain NPU（Ascend A5）适配规划

- 基线：`C:\code\pith-train`，`main` 分支 commit `3110943`（2026-12-28）。
- 目标硬件：单机 8 × Ascend950DT（9582，96 GB HBM/卡，CANN 9.3.0，HCCL/UB 全互联）。
- 参考论文：PithTrain: A Compact and Agent-Native MoE Training System，arXiv:2605.31463v1（下称“论文 v1”）。
- 证据材料：`.npu-plan/audits/kernels.md`、`.npu-plan/audits/engine.md`、`.npu-plan/audits/npu-probe.md`、`.npu-plan/audits/lead-extra-probes.md` 与 `.npu-plan/audits/probe-logs/`。
- 本文状态：规划稿 v1；不含实现代码，不修改仓库源码。文中以 **【已确认】【建议】【未验证】** 区分证据等级。

---

## 0. 结论摘要

1. **主要工作量不在“把 CUDA 内核翻译成 AscendC”**，而在三件事：解除 import 与平台绑定；用 PyTorch/torch_npu 原生路径补齐 Qwen3 BF16 必需算子；把 CUDA 专属优化收成显式 capability gate，避免把 CUDA 目录复制成第二个后端。
2. **版本对齐是第 0 个决策门。** 仓库 `pyproject.toml` 要求 `torch>=2.15.0,<2.16`，当前 A5 实际为 `torch 2.12.0+cpu + torch_npu 2.12.0`。在 2.12 上，`import pithtrain.modules.fsdp` 已因缺少 `torch.distributed._spmd_no_typecheck` 失败；而镜像上已有 `torch 2.15.0` 与 `torch_npu 2.15.0`。**首选方案是在隔离环境中验证并切换到 2.15 对**；只有在 2.15 对 A5/CANN 9.3 不兼容时，才退回 2.12 并做私有 API 兼容层，不把版本缺口当成 NPU 适配的长期常态。
3. **MVP 范围收敛为 Qwen3-30B-A3B、BF16、单机 8 卡、PP=1 + EP=8、CP=1**。先避开 HCCL P2P（仅 PP>1 需要），同时 EP=8 让每卡只持有 1/8 路由专家，在 96 GB 卡上比 PP=2 + EP=4 更稳妥。之后再验证 PP=2 + EP=4 的 DualPipeV P2P 与重叠。
4. **已实测的关键原语**（2.12 环境、单卡）：`F.grouped_mm` BF16 前反向、`F.scaled_dot_product_attention`（含真 GQA 与 BSHD 转置）、`nn.RMSNorm`、`torch.addmm(..., out_dtype=torch.float32)`、`F.cross_entropy`、`topk/scatter_add_/index_add_` 均 PASS。**注意**：SDPA 的 4D 输入按 `(N, H, L, E)` 解释，Qwen3 的 BSHD 必须先转置为 BHSD，GQA 要显式 `enable_gqa=True`。
5. **`torch.compile` 不能沿用 CUDA 配置。** 2.12 下默认 `inductor` 报 `Device npu not supported`；`backend="npugraph_ex"` 可编译简单 BF16 MLP，但拒绝 `cpp_wrapper`；`backend="npu"`（torchair）仍缺依赖、未验证。因此 MVP 先 eager；M5 用显式 NPU backend 与选项逐 stage 验证，保留 `fullgraph=True` 的设计约束，不靠删 fullgraph 掩盖 graph break。
6. **HCCL 结论是“尚未可靠建立”，不是简单可用/不可用**：2/4 卡的 all_reduce、all_gather、DeviceMesh（flat）、barrier/broadcast 在部分运行中 PASS；但同一 4 卡 `all_to_all_single(equal)` 在不同轮次出现 PASS 与 rank 1 FAIL，2 卡不等长 `all_to_all_single` 报 `HcclAlltoAllV` 失败，2D DeviceMesh 在 4 卡上 rank 1 报资源耗尽/通信器创建失败；2 卡 `reduce_scatter_tensor` 在修正期望值后失败；P2P 的同步/阻塞单向 `send/recv` 与 2 卡 `batch_isend_irecv` 有 PASS，但 `isend/irecv` 仍 FAIL，4 卡 `batch_isend_irecv` 及其他 P2P 形式超时挂起。**这种 run-to-run/rank 级不稳定必须优先定位（卡 1 故障、共享节点干扰、HCCL 资源/组创建、探针状态），不能据此宣称通信栈已通过。** EP=8 的不等长 all-to-all 与 2D mesh 是 MVP/架构硬依赖，M0/M2 的通信门禁是最高风险项。
7. **代码简洁性护栏**：NPU 适配新增 Python 代码（不含测试/文档）初始目标控制在约 1.5K 行以内；不复制 `_sm90/_sm100` 内核；不引入 Backend 基类/注册表；不用 `torch_npu.contrib.transfer_to_npu` 全局 monkeypatch；每个可选快路径只增加一个按 feature 命名的 capability query；未迁移的 feature 显式返回 False 或抛清晰的 `NotImplementedError`。
8. **Agent 原生交付**：M3 结束时新增可重跑的 NPU 冒烟/正确性技能（`.agents/skills/`），把环境前置条件、可见卡规则、PASS/FAIL 判定和命令固化；同步更新 `AGENTS.md`/用户文档。技能在路径跑通后再写，避免把未经验证的步骤固化成“事实”。

**里程碑总览**

| 里程碑 | 内容 | 退出条件（摘要） | 粗估 |
|---|---|---|---|
| M0 | 版本对齐、环境冻结、基线导入/探针 | 2.15 或 2.12 兼容决策落定；隔离环境可 import；探针日志可复跑 | 1–2 人日 |
| M1 | 平台接缝、单卡 Qwen3 小模型闭环 | 必需算子有 NPU 参考对照测试；单卡前反向 loss 有限、与参考一致 | 5–7 人日 |
| M2 | 分布式底座：HCCL、FSDP2、DCP、流/事件 | 4/8 卡 FSDP2 小模型与单卡一致；DCP 存读通过；all-to-all 能力有定论 | 4–6 人日 |
| M3 | Qwen3-30B-A3B、PP1 EP8、BF16 端到端 | 3 步冒烟 + 20–32 步 loss 包络；checkpoint 续训；性能基线记录 | 5–8 人日 |
| M4 | PP2 EP4 与 DualPipeV 重叠 | P2P/重叠有实测；loss 与 M3 一致；无挂死 | 3–5 人日 |
| M5 | NPU compile、原生算子、性能 | 逐 stage compile 或明确不支持；基准相对 M3/M4 有记录与对照 | 5–8 人日 |
| M6 | 文档、Agent Skill、扩展评估 | Skill 返回 PASS/FAIL；AGENTS/用户文档更新；FP8/更多模型有 go/no-go 结论 | 2–4 人日 + 扩展 |

> 人日为粗略工程量级，按 1 名熟悉 PyTorch 分布式与 Ascend 的工程师计，不含排队、环境审批与长时间调优；实际并行可压缩日历时间，但 M0→M1→M2→M3 是关键路径。

---

## 1. 任务边界与目标

### 1.1 本轮目标

让 PithTrain 在单机 Ascend A5 上**训练 Qwen3-30B-A3B（BF16）**，并尽量保留论文 v1 的系统结构与可读性：

- 保留 `DualPipeV` 的 5-stage 切分与双 chunk 调度；先以 PP=1 验证单 rank 内两 chunk 的正确性，再验证 PP=2 的跨 rank P2P 与重叠。
- 保留 MoE parallel folding（`attn_mesh=(pp,dp,cp)`、`expt_mesh=(pp,dp,ep)`）、FSDP2 参数分片与专家分片语义。
- 保留 `torch.compile(fullgraph=True)` 的设计意图：能编译的 stage 最终要启用；不能编译时显式记录原因，不在源码里静默降级。
- 保留 token 加权 loss、`WeightGradStore` 的延迟 wgrad 语义、`prepare_dispatch/finish` 的延迟 dispatch 语义；MVP 可以先关闭 `main_grad` 优化，但不能改变梯度的数学口径。
- 保留 checkpoint 的 canonical/localized 双向重排与 DCP 格式；至少支持同 mesh 续训，跨 mesh 重排作为加测项。

### 1.2 明确不做或后置

| 项目 | 处置 | 理由 |
|---|---|---|
| 逐 kernel 移植 `_sm90/_sm100` | 不做 | 当前 `_sm90/_sm100` 文件约 4.29 万行；逐项移植会把 NPU 适配变成第二个 CUDA 内核库，直接违背论文的 compactness 约束 |
| FP8（E4M3/E8M0、DeepGEMM 等价物） | M6 后独立评估 | 当前 2.12 栈实测：FP8 dtype 可创建/搬运，但 `aclnnMatmul` 不支持 `float8_e4m3fn/e5m2`（仅 FP32/FP16/BF16），E8M0/fnuz 也不支持原生 matmul；DeepGEMM 与 E8M0 配方绑定 NVIDIA；MVP 用 BF16 |
| Qwen3.5（GDN、causal_conv1d、混合注意力） | 延后 | GDN pinned/CP 无内置回退，需要单独算法与内核工作流 |
| DeepSeek-V2 MLA、ring attention、CP>1 | 延后 | `cp_ring_mla` 与 FA4 耦合最深；MVP CP=1 |
| GPT-OSS（sliding window、learnable sink、MXFP4、clamped SwiGLU） | 延后 | 依赖多个专用融合路径 |
| 多机/多节点 | 本轮不做 | 目标 A5 节点 NPU 侧无 RDMA NIC；先单机 8 卡 |
| CUDA 行为改造 | 不改语义 | 默认 `DistributedCfg.device="cuda"`，CUDA 分支保持原调用与参数；只在 NPU 分支新增路径 |
| 性能与 H200 对齐的承诺 | 不承诺 | 先建立 A5 自身基线，再按实测做优化；论文的吞吐数字不能直接外推跨硬件 |

### 1.3 成功标准（Definition of Done）

**MVP（M3）必须全部满足：**

1. 在 A5 单机 8 卡上，Qwen3-30B-A3B BF16、PP1 EP8、seq≥2048、micro-batch≥1 可完成 ≥3 个完整训练 step（前向、反向、优化器更新、日志、退出码 0），loss/梯度范数有限，无 NaN/Inf。
2. 20–32 步（带 warmup 的固定配置）loss 轨迹落在预先测定的 run-to-run 包络内；rank 0 的 loss 口径与 GPU 版本一致（同一 global batch/micro-batch/mesh 下对比；跨硬件用包络与趋势报告，不伪造“完全一致”）。
3. 必测算子有 NPU vs PyTorch 参考的 PASS/FAIL 记录：`silu_mul`、`scatter_by_expert`、EP dispatch 索引、`F.grouped_mm` 路径、attention 回退、cross entropy 回退；边界输入（空 token、空 expert、GQA、`ignore_index`）覆盖。
4. 4/8 卡 HCCL 下 FSDP2 小模型结果与单卡参考一致；EP all-to-all（含不等长 split）在目标 8 卡上可复现 PASS；若失败，MVP 不宣称完成，记录具体阻塞与回退评估；DCP save/load 同 mesh 续训通过。
5. 生成 ≥25 step 的 synthetic benchmark 记录（tokens/s、step time、峰值显存），并保存原始日志与配置；峰值显存低于设备可用内存并留出余量。
6. NPU 探针/冒烟脚本与 `.agents/skills/` 中的可重跑流程存在，返回明确退出码；`AGENTS.md`/用户文档的硬件与命令说明同步更新。

**最终目标（M4–M5 后）外加：**

- PP2 EP4 的 P2P/DualPipeV 重叠通过正确性门禁；若 HCCL P2P 经重测仍不可用，需在规划/文档中明确降级为 PP1，并列出阻塞项。
- 至少一个 stage 的 NPU compile 路径经实测可用，并给出 eager vs compile 的对照；不支持的 stage 明确标注。
- CUDA 路径回归：`tests/test_import_layers.py` 通过，GPU 侧现有测试在可用节点上复跑；无 CUDA 行为变更。

---

## 2. 论文设计原则对 NPU 适配的约束

论文 v1 §3.1 把 compact codebase、Python-native、no implicit indirection、task-specific agent skills 作为四条设计原则，并明确“compactness 是对增长的约束，additions should respect the four principles”（§3.1）。扩展到 NPU 属于 scope growth，必须服从这一约束。

| 论文原则 | 对 NPU 适配的具体要求 | 禁止做法 |
|---|---|---|
| Compact codebase | 只补 MVP 必需路径；优先复用 PyTorch/torch_npu；NPU 实现集中在少量文件；未迁移 feature 保持显式 False/`NotImplementedError` | 逐 kernel 移植；为每个 feature 写一个 NPU 版本“凑覆盖”；新增厚重抽象层 |
| Python-native | 先用纯 Python/torch_npu API；保留可读的 Python traceback；不把 C++/AscendC 放进初始主路径 | 初始阶段引入 AscendC 编译扩展；让错误沉到不可读的原生栈 |
| No implicit indirection | 现有 picker 的显式分派 + 按 feature 命名的 capability query；设备/后端选择只在一处收口；模型与算子不读架构号 | Backend 基类/注册表/字符串解析；每层 `if npu`；`transfer_to_npu` 全局 monkeypatch |
| Agent skills | 写一个可复跑的 NPU 冒烟/验证 skill：specific scope、explicit prerequisites、可验证 PASS/FAIL | 只写一篇“迁移说明”文档；skill 依赖人的口头判断；把未验证步骤写成事实 |

**代码体量的硬事实**：按当前工作树统计，`pithtrain/` 非 `kernels/` 代码 11,549 行，`kernels/` 下 `_sm90/_sm100` 文件 42,868 行。论文说整套框架约 11K 行；若把 CUDA 内核逐项移植，NPU 适配的代码量会超过论文所述整套框架的规模。因此本规划把“不移植 CUDA 内核”作为设计约束，而不是偷懒。

**论文与当前快照的差异**：论文 v1 提到 “fused Triton kernels for EP token scatter and FP8 quantization”，但当前 commit 的 `pithtrain/` 中没有 Triton 代码，且 `tests/test_import_layers.py` 明确禁止 `triton` import / `@triton.jit`；现有 EP scatter/FP8 量化是 CuTe-DSL（SM90）/TIRx（SM100）。规划以当前代码为准，不按论文这句描述去假设 Triton 可复用。

**Agent-Task Efficiency 的延伸用法**：除了吞吐，NPU 适配本身也应保持“单点可修、上下文可读完、变更局部化”。建议把以下指标作为评审项，而非口号：新增 NPU Python 代码行数、一次 NPU 修复涉及的文件数、新增模型是否只需模型/算子文件而不改 runtime。初始目标为 NPU 适配新增代码（不含测试/文档）控制在约 1.5K 行内；超过时需说明为什么必须突破。

---

## 3. 代码审计：当前绑定与最小改造面

### 3.1 Import 期硬阻断（必须先解决）

| # | 位置 | 现状 | NPU 上的后果 | 最小改法 |
|---|---|---|---|---|
| 1 | `pithtrain/kernels/arch.py:9,14` | import 时调用 `torch.cuda.get_device_capability()` 与 `get_device_properties(...).multi_processor_count` | `AssertionError: Torch not compiled with CUDA enabled`；`import pithtrain.kernels`、`modules.training`、`tasks.pretrain_lm` 全断 | 扩展为“后端 + 设备”探测：CUDA 才取 SM 信息；NPU 给 `BACKEND="npu"`、`ARCH_MAJOR=None`（或哨兵）、`NATIVE_E8M0=False`、`SM_COUNT=None`；探测仍只留在这里 |
| 2 | `pithtrain/kernels/fp8_gemm.py:7` | 模块顶层 `import deep_gemm`，经 `kernels/__init__.py` 整包传递 | 无 `deep_gemm` 时 `import pithtrain.kernels` 直接 `ModuleNotFoundError` | 把 `deep_gemm` 移到实际 FP8 函数的内部；NPU 上 FP8 入口明确报不支持 |
| 3 | `pithtrain/operators/grouped_linear.py:4` | 顶层 `import deep_gemm`；BF16 `main_grad` wgrad 在 `:57` 调 `deep_gemm.k_grouped_bf16_gemm_tn_contiguous` | 无 `deep_gemm` 时 `operators.grouped_linear`、`modules.training` 导入失败；有 `main_grad` 时即使 `F.grouped_mm` 可用也会走到 DeepGEMM | `deep_gemm` 惰性导入；`main_grad` 路径按 capability query 在 NPU 上关闭；`F.grouped_mm` 非融合路径保留（实测基础形状可用） |
| 4 | `pithtrain/operators/flash_attn_v4.py:10`、`pithtrain/operators/cp_ring.py:41` | 顶层 import FA4；attention 无 picker/capability query | 无 `flash_attn` 时模型/算子导入失败；CP>1 另有顶层依赖 | FA4 惰性导入；新增 feature 级 `flash_attn4_supported()`；NPU 走 SDPA（先）或 torch_npu 融合注意力（后）；`cp_ring` 在 CP=1 不执行，但 import 仍需解除 |
| 5 | `pithtrain/kernels/compile_options.py:11-23` | `stage_compile_options()` 在模型类定义期执行；非 9/10 直接抛 `NotImplementedError` | `qwen3_moe` 等模型模块 import 失败 | 增加 NPU 分支返回合法选项；把 `cpp_wrapper: True` 从模型装饰器移到 CUDA 选项里；模型用统一的 `@stage_compile` 入口 |
| 6 | `pithtrain/kernels/tuning.py:142,210,215,265,288` | `tune_kernels()` 即使无 tunable 也访问 `torch.cuda.get_device_name()`、`cuda.Event`、`cuda.empty_cache/synchronize` | 训练入口调用 `tune_kernels()` 即失败 | NPU 无 tunable 时 early-return `{}`；CUDA 路径不变 |
| 7 | `pithtrain/tasks/pretrain_lm.py:9`、`pithtrain/modules/logging.py:8`、`pithtrain/contexts/logging.py:6` | 三处顶层 `import wandb`（`contexts/logging.py` 直接 `from wandb.sdk.wandb_run import Run`）；当前 A5 env 未装 wandb | `import pretrain_lm` 先因缺包失败；即使装上也会被 #1/#3 拦下 | 把 wandb 改为可选/惰性导入（`LoggingCfg.wandb is None` 时不导入）；`contexts/logging.py` 的类型引用用 `TYPE_CHECKING` 或 `Any` 避免运行时依赖；NPU 环境只装实际需要的轻依赖 |

**实测交叉证据**（详见 `.npu-plan/audits/lead-extra-probes.md`）：在 `/home/zh/npu_probe/pith-train-lead` 上逐个 import，首个错误与上表一致；`pithtrain.modules.fsdp` 在 2.12 上另因 `_spmd_no_typecheck` 缺失失败；`pithtrain.pipeline.execution` 可 import，但运行期会撞 NVTX 与私有 CUDA stream 调用。

### 3.2 分布式、pipeline、FSDP、checkpoint

| 领域 | 现状证据 | 最小改法 | 风险/验证 |
|---|---|---|---|
| 进程组/设备 | `modules/distributed.py:93`：`backend="nccl-legacy"`；`:121-122`：`torch.device("cuda", id)`、`torch.cuda.set_device`；`:141-142`：`init_device_mesh("cuda", ...)` | `DistributedCfg.device` 显式字段（默认 `"cuda"`）；`setup_default_process_group` 派生 `"nccl-legacy"`/`"hccl"`；`setup_device_mesh` 用 `torch.device(cfg.device, id)` 与 `init_device_mesh(cfg.device, ...)`；HCCL 是否接受 `device_id` 由实测决定 | HCCL 2/4 卡已 init 成功；8 卡与 `device_id` 传参待测；DeviceMesh("npu") 2 卡已 PASS |
| CPU 亲和 | `modules/distributed.py:67-84` 读 CUDA 设备 PCI sysfs、属性访问在 `try` 外 | 非 CUDA 直接 return；CUDA 路径把属性读取纳入 try；NPU 不做 PCI 亲和 | 不影响正确性；避免 import/启动抛 `AttributeError` |
| CUDA runtime 设置 | `modules/distributed.py:52-54`：`torch.backends.cuda.matmul.allow_tf32`、`set_float32_matmul_precision("high")` | 仅 CUDA 分支设置 tf32；NPU 仅保留 `recompile_limit` 等设备无关项 | NPU 上 `set_float32_matmul_precision` 效果未测，不假设等价 |
| Stream/Event | `pipeline/execution.py:84,86,88,93`；`pipeline/dualpipev.py:116,127,637`；`execution.py:112-113,117` 私有 `torch._C._cuda_getCurrentStream/_cuda_setStream` | 在 `contexts/distributed.py` 增加一组纯 torch 边界函数（new_stream/new_event/current_stream/default_stream/stream_context/synchronize/...）；CUDA 分支逐字保留原调用；NPU 用 `torch.npu.Stream/Event/current_stream/with torch.npu.stream` | `torch.npu.Stream/Event/context` 已 PASS；`_cuda_*` 私有调用无 NPU 等价；`ExecutionCtx` 每对 microbatch 新建 Event 的开销需测 |
| NVTX/profiler | `execution.py:27`、`dualpipev.py:24` 顶层 `torch.cuda.nvtx`；`execution.py` 约 40 余处、`dualpipev.py` 约 15 处 range；`tasks/pretrain_lm.py:151,161,164,169,219,225,274,275,281,282` 全 CUDA profiler/memory API | NVTX 边界函数：CUDA 原调用，NPU no-op（后续接 msprof/torch_npu profiler）；`nsys_*`/memory history 在 NPU 上显式不启用或换 NPU 实现；peak memory 走边界，日志字段 `peak-gpu-memory` 先保留兼容 | 目标机 NVTX 调用会抛 `RuntimeError`；`torch.npu.max_memory_allocated/reset_peak_memory_stats` 已 PASS；profiler 后续验证 |
| P2P / DualPipeV | `dualpipev.py:410-429,481-490` 用 `P2POp(irecv/isend)` + `batch_isend_irecv` + `req.wait()`；`:402-408` 立即 `tensor.data = torch.Tensor()` 释放已发张量 | PP1 不触发 P2P；PP2 需要先实测 HCCL P2P；若不可用，PP2 门禁阻塞或走显式替代，不静默改调度 | 当前 2/4 卡 P2P 探针 FAIL（HcclSend / communicator init timeout）；可能是调用方式、通信器或环境限制，需重测后定性；`free_sent_tensors` 的释放时序在 NPU 上必须验证 |
| FSDP2 | `modules/fsdp.py:13-22` 依赖 `_fully_shard` 私有模块；`:263-278` 按 `__code__` 替换 hook；`dualpipev.py:527-529,636-648` 访问 FSDP 内部状态；`tests/test_import_layers.py` 禁止 `modules` 反向导入 models | 保留 FSDP2 结构；优先用 torch 2.15 对齐版本，避免为 2.12 私有 API 打补丁；若必须 2.12，逐项核对并用最小兼容层（例如 `_spmd_no_typecheck` 的 nullcontext 等价物），并列出所有被核对项 | 2.15 下是否全部可用待验证；2.12 已确认缺 `_spmd_no_typecheck`；`comm_ctx.reduce_scatter_stream` 等内部属性需版本核对 |
| main_grad / wgrad | `modules/wgrad_accumulation.py:52-100` 给 `BF16Linear/GroupedLinear` 挂 fp32 `main_grad`；`operators/linear.py:264` 只注册 `"CUDA"`/`"Meta"` 的 `wgrad_accumulate_`；`grouped_linear.py:57` 的 `main_grad` wgrad 走 DeepGEMM | 增加 `main_grad_supported()`（CUDA True，NPU 初始 False）；`shard_pipeline`/`install_wgrad_accumulation` 据此跳过；BF16Linear 无 main_grad 走 `F.linear`，GroupedLinear 无 main_grad 走 `F.grouped_mm` 的普通 `.grad`；保留 `WeightGradStore` 延迟语义 | `torch.addmm(out_dtype=fp32)` 在 NPU 已 PASS，后续可实现 NPU main_grad；MVP 关闭会多一些显存/拷贝开销，需在基准中量化 |
| offload | `modules/training.py:461` 过滤 `device.type != "cuda"`；NPU 上收集空集却仍置 `offloaded=True`（`:502`），随后 `dualpipev.step` 断言失败 | 改为 `!= distributed.device.type` 或明确 `NotImplementedError`；`pin_memory` 与 `untyped_storage().resize_` 在 NPU 上未验证，MVP 默认不启用 | 这是确定的逻辑缺陷，需加 CPU 单测覆盖；NPU offload 作为后续优化 |
| checkpoint | `modules/checkpoint.py:583,589,591,615,625,627` 全是 CUDA RNG/计时/empty_cache；保存是同步 DCP（`:559-562,586`），没有 async save | RNG/计时/empty_cache 走边界；NPU 用 `torch.npu.get_rng_state/set_rng_state`（待实测）；RNG 文件名/格式加设备标记，避免 CUDA/NPU 状态混用；DCP 本体与 canonical/localized 重排不动 | DCP 在 NPU 上的写线程 `.copy_` 与流序需实测；跨硬件 RNG 不承诺一致 |
| optimizer | `training.py:83` Muon 路径的 AdamW 未 fused；`:88` dense 路径 `AdamW(fused=True)`；`optimizer.py` 纯 PyTorch（Muon/DTensor/broadcast/_foreach_mul_） | 默认 Muon 路径先测；`fused=True` 仅 CUDA；NPU 若 `fused` 不可用则 `fused=False`；`AdamW`/Muon 各自跑一步 | `_foreach_mul_`、DTensor redistribute、`dist.broadcast` 在 HCCL 上需与 FSDP2 联动验证 |
| dataset / imbalance / hf_loader | `dataset.py:56-57`、`imbalance.py:57` 用 `torch.cuda.current_device()`；`hf_loader.py:112,115` 用 cuda empty_cache/计时 | 全部改 `distributed.device`/边界函数；真实语料的 `torch.Generator(device="npu")` 与 `randperm` 待测，必要时 CPU 生成后搬运并记录行为差异 | synthetic 冒烟不依赖 corpus；真实语料验证放 M3 后段 |

### 3.3 算子与模型依赖矩阵

**MVP（Qwen3-30B-A3B BF16，PP1 EP8，CP1）必需算子/路径**

| 调用链 | 现状 | NPU 策略 | 证据/风险 |
|---|---|---|---|
| BF16 dense linear（attention/MLP/lm_head） | `BF16Linear`；无 main_grad 时直接 `F.linear` | 无 main_grad 路径直接用 PyTorch；`main_grad` 关闭 | `F.linear` 基础 NPU 支持由 `bf16 matmul` 与 `addmm` 探针间接支持；需层测试 |
| RMSNorm / RoPE / softmax / topk / scatter_add / index_add / embedding | 纯 PyTorch | 直接使用；`nn.RMSNorm`、topk、scatter/index_add 已单卡 PASS | `nn.Embedding`、`torch.outer`、`cos/sin` 需层测试覆盖 |
| 因果注意力（dense, BSHD, GQA 32/4, D=128） | `flash_attn_func`（FA4） | capability `flash_attn4_supported()`；NPU 先 SDPA：BSHD→BHSD、`enable_gqa=True`、causal；M5 评估 torch_npu 融合注意力 | 真 GQA + BSHD 转置已单卡 PASS；4K 显存/吞吐待测；`window_size`/sink/varlen 暂不支持，显式报错 |
| EP dispatch 索引 | `ep_dispatch_send_idx/recv_idx`（CuTe/TIRx） | 在现有 picker 增加 NPU 纯 PyTorch/向量化实现；保持去重、counts、meta 视图、确定性顺序 | 数学上可复刻；性能与极端规模待测；`pin_memory`/Event 在 `ep_dispatch.py` 需边界化 |
| token scatter | `scatter_by_expert`（CuTe/TIRx） | picker 增加 NPU 纯 PyTorch 实现；保持 padding、`grouped_mm_offs`、`reverse_shuffle_idxs`、空输入语义 | 现有 `tests/kernels/test_token_scatter.py` 可作参考；需 NPU 版/设备化测试 |
| BF16 routed experts | non-fused：`F.grouped_mm` 前向/dgrad + `main_grad` 时 DeepGEMM wgrad | `bf16_experts_supported()` 返回 False 走 non-fused；`F.grouped_mm` 基础 PASS；关闭 `main_grad` 后 wgrad 走普通 `F.grouped_mm`；若边界形状失败再逐专家循环兜底 | **`offs` 语义已做逐元素 value 校验**：当前 PithTrain `grouped_mm_offs` 为累计 ends（长度 G），NPU/torch 2.12 也按 ends 解释（`[64,128,192,256]` 输出全对；传 starts `[0,64,128,192]` 会丢最后一组；传 G+1 长度报 mismatch）；`F.grouped_mm` 直接复用现有约定，不能改成 starts。空 expert、非 128 倍数行、EP8 的 16 groups 仍需测 |
| SwiGLU | `silu_mul`（CuTe/TIRx） | picker 的 NPU 分支用现成纯 torch fp32 公式（compile 路径已有公式） | 需保持 fp32 计算再舍入、≤1 ulp 约定；已确认无数学障碍 |
| cross entropy / log_prob | `cross_entropy` → `log_prob` 融合 kernel | capability `log_prob_supported()` 为 False；`operators/cross_entropy.py` 回退到 `F.cross_entropy`（fp32 logits，保持 token 加权口径）；M5 评估融合 CE | `F.cross_entropy` 已单卡 PASS；放弃原地 bwd 会有额外显存，需测峰值 |
| 负载均衡 | `modules/load_balance.py`；`global-batch` 用 `funcol.all_reduce` 在编译区内 | MVP 先 eager；验证 `funcol.all_reduce`/HCCL 与 `global-batch`；若失败，冒烟可临时用 `micro-batch`，但验收需恢复 `global-batch` | `global-batch` 是 Qwen3 配置默认；不能用 micro-batch 静默替换验收 |
| 权重梯度延迟 | `WeightGradStore` + `stage3_w` | 保留；关闭 main_grad 后 wgrad 写入 `.grad`，延迟调度本身不改 | 需验证 FSDP2 与延迟 wgrad 的 `.grad` 交互 |
| 编译 | `torch.compile(fullgraph=True, ...)` 14 处 | MVP eager；`stage_compile` 统一入口；M5 用 NPU backend 逐 stage 验证 | 默认 inductor 失败；`npugraph_ex` 简单 MLP PASS 但拒绝 `cpp_wrapper`；torchair 未验证 |

**明确延后/应显式拒绝的 feature**

- FP8：`fp8_fused_experts_supported()`、`fp8_fused_experts` 路径、`fp8_param_gather`、DeepGEMM 全部关闭；`training.fp8=True` 在 NPU 启动时直接报错，而不是悄悄忽略。
- BF16 融合专家（`bf16_expert_*`）：`bf16_experts_supported()` 返回 False；不移植。
- Qwen3.5：GDN pinned/CP 无回退；`causal_conv1d` 有 ATen 参考但不能单独支撑完整的 GDN；整个模型先拒绝。
- DeepSeek-V2：MLA / `cp_ring_mla` 与 FA4 耦合深；先拒绝。
- GPT-OSS：sliding window、learnable sink、MXFP4、clamped SwiGLU、raw main_grad；先拒绝。
- CP>1：ring/head/cp_sequence 的 P2P/all-to-all 与 FA4 路径全部先拒绝；期望 future 支线。

### 3.4 测试、启动与文档的绑定

- `examples/pretrain_lm/launch.sh:24` 使用 `--nproc-per-node=gpu`；NPU 上需显式 `--nproc-per-node=${NPROC_PER_NODE:-8}` 或验证 `gpu` 在 torchrun 下的解析。建议新增 `examples/pretrain_lm/qwen3-30b-a3b-npu/`，不改 CUDA 示例的默认行为。
- `tests/test_dualpipev.sh:11` 硬编码 8 卡；`tests/utilities.py:61-62`、`tests/test_ep_dedup_dispatch.py:21-22,26`、`tests/test_offload.py` 等硬编码 CUDA/NCCL；需要 NPU 专用测试入口或参数化设备/后端。
- `tests/test_import_layers.py` 是硬约束：禁止在 `kernels/` 以外读取 `ARCH_MAJOR`/`get_device_capability` 等；禁止 `triton`；`kernels/` 必须扁平；`contexts/` 不导入 pithtrain；`pipeline/` 只能导入白名单模块。把设备边界函数放在 `contexts/distributed.py`（只依赖 torch）符合现有分层；若新增 `contexts/device.py` 也可，但要用该测试验证。
- `tests/kernels` 与 `tests/kernels/common.py` 里的 `DEV`/`cuda` 硬编码是 NPU 复用的前置；建议新增 `tests/npu/` 或把设备 fixture 化，不破坏现有 CUDA 测试。
- 依赖：`pyproject.toml` 当前把 `deep-gemm`、`flash-attn-4[cu13]`、`quack-kernels`、`tvm` 等列为必装，且 torch 要求 2.15；NPU 环境应拆 extras 或先用 `pip install -e . --no-deps` 配合预装栈；`wandb` 建议变为可选。

---

## 4. A5 环境实测基线

> 本节区分“2.12 现状探针”和“2.15 目标栈验证”。当前探针运行在共享 `agent` env（torch 2.12.0+cpu / torch_npu 2.12.0，CANN 9.3.0）；2.15 隔离环境验证是 M0 任务，尚未完成时标 **未验证**。

### 4.1 环境事实（【已确认】）

| 项目 | 实测 |
|---|---|
| 节点 | `rack08os8`，`root@177.31.28.1`，8 × Ascend950DT_9582，单卡 96 GB 级（`npu-smi` 98304 MB；torch 报 93952 MB 可用类内存） |
| 互联 | 8 卡 UB 全互联；NPU 侧无 RDMA NIC（单机范围） |
| 软件 | CANN 9.3.0，Python 3.13.18（`agent` env），torch 2.12.0+cpu，torch_npu 2.12.0；transformers 4.57.6、safetensors、accelerate 已装；缺 wandb、zstandard、pytest、triton、protobuf、deep_gemm、flash_attn、quack、tvm |
| 版本可达性 | 镜像上 `torch_npu` 最高 2.15.0、`torch` 最高 2.16.0；`torch 2.15.0`/`torch_npu 2.15.0` 可选 |
| 卡占用 | 探针期间卡 4/5 有 VLLM 训练进程（约 78 GB/卡），另出现其他 LongCat 训练；可用卡为 0–3/6/7。**全 8 卡端到端需等待或协调卡占用** |
| 可见卡规则 | `ASCEND_RT_VISIBLE_DEVICES` 必须列出与 `nproc` 相同数量的卡；只设单卡时 2-rank 的 rank1 `set_device(1)` 报 107001，不是 HCCL 故障 |

### 4.2 设备与运行时 API（【已确认】，2.12 单卡）

| 能力 | 结果 | 说明 |
|---|---|---|
| `torch.npu.is_available/device_count` | PASS（8 卡；设置可见卡时按可见数量） | — |
| `torch.npu.set_device/current_device/synchronize/get_device_name` | PASS | 设备名 `Ascend950DT_9582` |
| `torch.npu.get_device_capability` | 返回 `None`（带兼容性警告） | **不能**用 SM90/SM100 的 9/10 分派；不能假设数值 |
| `torch.cuda.*` | `is_available=False`、`device_count=0`；`current_device/set_device/synchronize/get_device_name/get_device_capability/get_device_properties`、Stream/Event、NVTX 调用均 FAIL；`memory_allocated/reserved` **静默返回 0**，`reset_peak_memory_stats` FAIL | 不存在自动别名兼容层，且静默返回 0 比报错更危险；必须显式改 |
| `torch.accelerator` | `current_accelerator()=npu`、`is_available=True`、`current_device_index/set_device_index/synchronize/memory` 可用；**没有 `Stream`/`Event` 属性** | 可用于设备识别/部分内存同步，不能替代全部流/事件 API |
| `torch.npu.Stream/Event/current_stream/stream context` | PASS | 可与 `execution.py` 的流/事件边界对接 |
| `torch.npu.memory_allocated/max_memory_allocated/reset_peak_memory_stats/empty_cache/mem_get_info` | PASS | `torch.cuda.memory`/`reset_peak_memory_stats` 在 NPU 上 FAIL |
| `torch.cuda.nvtx.range_push/pop` | FAIL（NVTX functions not installed） | NPU 需 no-op 或接 NPU profiler |
| bf16 matmul / `torch.autocast("npu", bf16)` | PASS | `autocast("cuda")` 被静默禁用，不能混用 |
| `torch.Device("npu")` 与 `.to("npu")` | PASS | 跨卡 `.to("npu:N")` 不可用（见 env 说明）；卡间用 HCCL |

### 4.3 算子与数值原语（【已确认】，2.12 单卡，lead 补充探针）

| 原语 | 结果 |
|---|---|
| `F.grouped_mm` BF16 前向 + 反向（M=256, G=4, D=32, `offs` int32） | PASS；`offs=[64,128,192,256]`（累计 ends，长度=G）逐元素输出 0..255 全对；`offs=[0,64,128,192]`（starts）最后一组全 0；长度 G+1 报 `matrix batch sizes have to match` | 与 PithTrain 当前 `grouped_mm_offs` 约定一致 |
| SDPA 基础 BF16 前反向（BHSD, causal） | PASS |
| SDPA 真 GQA：`q=(1,8,512,64)`、`k/v=(1,2,512,64)`、`enable_gqa=True` | PASS；q/k 梯度存在 |
| SDPA 以 Qwen3 的 BSHD 布局：先 `transpose(1,2)` 再 SDPA，最后转回 | PASS；输出 `(1,512,8,64)` |
| `nn.RMSNorm(256)` BF16 前反向 | PASS |
| `torch.addmm(main_grad, a, b, out_dtype=torch.float32, out=main_grad)`（bf16 输入） | PASS |
| `F.cross_entropy(fp32 logits, ignore_index=-100)` 前反向 | PASS |
| `softmax + topk(sorted=False)`、`scatter_add_`、`index_add_` | PASS |

**实现提示**：SDPA 的 4D 输入按 `(N,H,L,E)` 解释；直接把 `(B,S,H,D)` 喂进去会得到语义错误（不是报错），必须转置。GQA 测试最初只测了等头数，随后用 8/2 真正重测；规划以真 GQA 结果为准。

### 4.4 HCCL 与分布式（**不稳定，尚未形成可靠结论**；完整日志见 `npu-probe.md`）

| 探针 | 已观察结果 | 备注 |
|---|---|---|
| `all_reduce`（fp32/bf16/async/AVG） | 2/4 卡有 PASS | AVG 结果在通过轮次正确；async Work/wait 可完成 |
| `all_gather_into_tensor` / `all_gather(list)` | 2/4 卡有 PASS | — |
| `reduce_scatter_tensor` | 初版 2/4 卡数值正确（2 卡 rank0=2/rank1=4；4 卡=4/8/12/16；初版 expect 写错）；复测 2 卡 FAIL（`HcclReduceScatter`），4 卡进程异常退出 | 不能算稳定 PASS；FSDP2 依赖 reduce-scatter，必须专门复测 |
| `all_to_all_single` equal split | 2 卡修正后 PASS；4 卡在不同轮次 PASS/rank 1 FAIL | 不稳定；需干净进程/独占卡复测 |
| `all_to_all_single` uneven split | 2 卡 FAIL（`HcclAlltoAllV`）；4 卡曾 PASS（`GROUP=WORLD` 与默认组） | MVP 目标 EP=8 必须单独验证；4 卡 PASS 不能替代 8 卡 |
| P2P 同步/阻塞单向 send/recv | 2 卡 PASS | 单向 blocking 有成功证据 |
| P2P `batch_isend_irecv` | 2 卡 PASS（ring 2 ops） | 4 卡及目标规模超时/挂起；DualPipeV 在 PP2/8 卡上仍不可依赖 |
| P2P `isend/irecv` / tagged batch | FAIL/超时（`HcclSend`，NPU 7 曾出现 AICPU page fault） | 异步 P2P 不可依赖 |
| `init_device_mesh("npu", (ws,))` + `get_group` | 2/4 卡 PASS | flat mesh 正常 |
| 2D DeviceMesh + `mesh["ep"].get_group()` + all_reduce | 4 卡 rank 0/2/3 PASS，rank 1 FAIL（`HcclAllreduce` 后 `Resource_Error: DeviceMemory Resources are exhausted` / `hcclCommInitRootInfoConfig error code 1`） | 对 PithTrain 的 `(pp,dp,cp)`/`(pp,dp,ep)` 双 mesh 是关键风险；需干净进程、避开卡 1 复测 |
| `new_group(backend="hccl")` / parity subgroup | 2/4 卡 PASS | 简单子组可建 |
| `barrier` / `broadcast` / `all_gather_object` | 2/4 卡 PASS | — |

**对规划的影响**：

- **先查不稳定原因，再谈支持矩阵**：rank 1 在多类操作中反复失败，需用干净进程、独占空闲卡、一次只测一项，并避开卡 1 做对照（例如 0,2,3,6 或 6,7 + 0,2），判断是物理卡故障、共享节点干扰、HCCL 通信器/资源泄漏，还是探针本身的状态。排查期间不要杀他人进程，也不要复用同一对卡连续跑大量建组测试。
- EP=8 的 MVP 依赖 `all_to_all_single`（不等长 split）。4 卡不等长曾 PASS 是积极信号，但 2 卡不等长失败、目标规模是 8 卡、且 4 卡结果不稳定；M2 必须在目标 8 卡、干净进程得到可复现 PASS，否则 EP 路径不能进入 M3。回退方案需单列：逐 peer P2P（当前仅 2 卡 `batch_isend_irecv`/阻塞 send-recv 有 PASS，`isend/irecv` 与 4 卡 batch 不可用）或 padded equal all-to-all（需接受额外通信量并验证 `Work` 语义）。
- P2P 目前只有同步/阻塞单向与 2 卡 `batch_isend_irecv` 有 PASS；DualPipeV 在 4/8 卡上所需的异步 `batch_isend_irecv` 仍超时。**M3 选择 PP1 EP8 是降低风险的设计选择，不是永久放弃 DualPipeV 的跨 rank 重叠**。M4 前必须重测；若仍不可用，M4 暂停，改用 PP1 下“两 chunk + 多 microbatch”的重叠做能做的部分，并保持阻塞记录。
- 2D DeviceMesh 的部分失败说明“flat mesh 成功”不足以证明完整 PithTrain mesh 可用。M2 必须分别验证 `attn_mesh=(pp,dp,cp)` 与 `expt_mesh=(pp,dp,ep)` 的建组与 `get_local_rank/get_group`，并记录 HCCL 通信器/显存资源占用。若 HCCL 多组创建确有资源上限，需要评估减少组数或替代 mesh 构造；这是架构级风险，不能留到 M3 才暴露。

### 4.5 FSDP2 / DCP / FP8 / profiler / `torch.compile`

- **FSDP2/DCP**：2.12 下 `modules.fsdp` 因缺 `_spmd_no_typecheck` 无法导入；但单卡原语探针显示：`fully_shard` + `DeviceMesh("npu")`（ws=1）BF16 前反向 PASS，单进程 DCP 对 NPU tensor 的 save/load PASS。**多卡 FSDP2、多卡 DCP、跨 mesh 重排仍未验证**（受 HCCL 不稳定与卡占用影响）；2.15 对齐后重跑并以其为准。
- **FP8（实测不支持当前原生 GEMM）**：`torch.float8_e4m3fn`/`e5m2` 可创建/搬运到 NPU，但 `aclnnMatmul` 报 `Tensor matA not implemented for DT_FLOAT8_E4M3FN`（支持列表只有 FP32/FP16/BF16）；`float8_e4m3fnuz`/`e5m2fnuz` 直接不支持；E8M0 matmul 同样不支持。当前 2.12 栈上不能运行原生 FP8 GEMM；**MVP 不做 FP8，M6 后需在更新栈上重新探测**。
- **Profiler**：`torch_npu.profiler.profile` + `ProfilerActivity` 可导出 tiny trace（解析成功）；`torch.profiler` 的 `PrivateUse1` activity 存在；`torch.npu.max_memory_allocated/reset_peak_memory_stats` 可用。M4 的 overlap 观测可用 `torch_npu.profiler`/msprof，不必依赖 Nsight；仍需在真实模型验证采集开销与时间线质量。
- **`torch.compile`**（2.12 单卡、简单 BF16 MLP）：
  - `backend="eager", fullgraph=True` → PASS；
  - 默认 backend（inductor），`fullgraph=True, options={}` → `InductorError: Device npu not supported`；`cpp_wrapper=True`、`dynamic=True` 同样失败；
  - `backend="npugraph_ex"` + `options={}` → PASS（简单 MLP 前向/反向），但可接受选项集有限：`debug=False` 被拒、`cpp_wrapper=True` 被拒；`npugraphs` 因缺 triton 失败；
  - `backend="npu"`（torchair）→ 缺 `protobuf`（安装后仍需 `tbe`，且该次 PYTHONPATH 被覆盖，标 UNVERIFIED，需在干净环境重测）。
  - 结论：现有 CUDA 的 `inductor + cpp_wrapper` 配置不能直接用于 NPU；需要一个 `stage_compile` 入口按 backend 选择选项，不能把 CUDA options 原样传递。NPU 编译是 M5 工作，不是 M0 的前置。

### 4.6 Import 链首错（【已确认】，2.12 快照）

| 模块 | 首个失败 |
|---|---|
| `pithtrain.kernels` | `arch.py` → `AssertionError: Torch not compiled with CUDA enabled` |
| `operators.flash_attn_v4` | `ModuleNotFoundError: flash_attn` |
| `operators.grouped_linear` | `ModuleNotFoundError: deep_gemm` |
| `pipeline.execution` | 可 import；运行期 NVTX/私有 stream 失败 |
| `modules.fsdp` | `ImportError: cannot import name '_spmd_no_typecheck'`（2.12 缺私有 API） |
| `modules.training` | 经 `kernels/arch.py` 失败 |
| `tasks.pretrain_lm` | 先 `ModuleNotFoundError: wandb`，随后仍有上述问题 |

---

## 5. 目标设计与最小改造面

### 5.1 版本与依赖策略（P0 决策）

**推荐：隔离环境升级到 `torch==2.15.0 + torch_npu==2.15.0`（torch 使用与 torch_npu 匹配的构建，优先 CPU 构建，避免把 CUDA wheel 带到 A5），与仓库 `pyproject.toml` 对齐。**

理由：

1. 当前仓库代码强依赖 torch 2.15 的私有/新 API（`_spmd_no_typecheck`、FSDP2 hook 结构、`GuardSkip` 显式只验证 `2.15.`、`torch.compile` 版本行为）；在 2.12 上打补丁会把 NPU 适配变成“跨两个 PyTorch 版本的兼容工程”。
2. 镜像已有 2.15.0 对；隔离环境（不改共享 `agent` env）的验证成本远小于长期维护 2.12 私有 API shim。
3. 论文与现有 GPU 路径的验证基线是 torch 2.15；对齐后可复用现有测试与预期行为，符合“最小改动保持 CUDA 不变”。

**M0 门禁**：

- 新建隔离环境（conda/venv，例如 `/home/zh/npu_probe/venv215`），安装 `torch==2.15.0`、`torch_npu==2.15.0`（按镜像实际依赖配套），加 `transformers`/`safetensors` 等基础包；不要修改共享 `agent` 环境。
- 跑通：`import torch, torch_npu`、`torch.npu.is_available()`、单卡 BF16 matmul、2/4 卡 HCCL 基本集合通信、tiny FSDP2、`import pithtrain.kernels` 前的必要依赖检查。
- 若 2.15 在 A5/CANN 9.3 上有不可解决的阻塞，再启用 **Plan B（2.12 兼容）**：
  - 只对实际被调用的私有 API 做最小兼容（例如 `_spmd_no_typecheck` 缺失时用空上下文；逐项列出 FSDP 内部属性差异）；
  - 保留 `tests/test_import_layers.py` 的约束；不得为了过测试放宽阈值或删除断言；
  - 在文档中标注“torch 2.12 为兼容运行，不是推荐基线”。

**依赖拆分**：`pyproject.toml` 的 CUDA 专属包（`deep-gemm`、`flash-attn-4`、`quack-kernels`、`tvm` 等）改为 extras 或环境标记；NPU 环境只安装基础包 + `torch_npu`。在重构打包前，M0 可用 `pip install -e . --no-deps` 配合预装栈；`wandb` 改为可选/惰性。不要把 `torch_npu` 写进 CUDA extra。

### 5.2 唯一设备边界：`contexts/distributed.py` + `DistributedCfg.device`

不新增 `runtime.py` 或 `Backend` 类；在 `pithtrain/contexts/distributed.py` 增加一组纯 torch 小函数（该模块被 pipeline/operators/modules/tasks 允许导入，满足 `tests/test_import_layers.py`）：

- 设备：`device_type()`、`device(index=None)`、`current_device()`、`set_device()`、`synchronize()`、`empty_cache()`、`max_memory_allocated()`、`reset_peak_memory_stats()`、`manual_seed_all()`、`get_rng_state()`、`set_rng_state()`。
- 流/事件：`new_stream()`、`new_event()`、`current_stream()`、`default_stream()`、`stream_context()`（CUDA 保留原 `torch._C` 快速路径或 `torch.cuda.stream`；NPU 用 `torch.npu` 的对应 API）。
- 观测：`range_push/pop`（CUDA 调 NVTX；NPU no-op，M5 再接 profiler）；`peak_memory_gb()`。
- 约定：CUDA 分支逐字保留现有调用与参数；NPU 分支只调用已验证的 `torch.npu`/`torch.accelerator` API；任何新 API 先有探针记录再进入边界。

`DistributedCfg` 增加显式字段：

```python
device: Literal["cuda", "npu"] = "cuda"
```

- `setup_default_process_group` 由它派生 `nccl-legacy` / `hccl`；`setup_device_mesh` 用它构造 `torch.device(device, id)` 与 `init_device_mesh(device, ...)`；`contexts/distributed.py` 的设备函数读取当前设备类型（或显式传入）。
- 在 `setup_device_mesh` 做一次 fail-fast 检查：`DistributedCfg.device` 与当前可用设备（`torch.accelerator.current_accelerator()`/`torch.npu.is_available()`）一致，避免配置与运行时错配。
- 默认 `"cuda"` 保证 CUDA 脚本零改动；NPU 示例脚本显式设置 `"npu"`，不依赖隐式自动探测。

**为什么不用 `transfer_to_npu`**：它全局改写 `torch.cuda`/设备语义，既违反 no implicit indirection，也覆盖不了 `_C._cuda_*`、`cudart`、memory history、cudnn 属性；错误发生时 traceback 指向被改写的假象而非真实代码。

### 5.3 Kernel/算子层的分派规则

1. `kernels/arch.py` 是唯一探测点：`BACKEND`（`"cuda"`/`"npu"`）；CUDA 才计算 `ARCH_MAJOR`、`SM_COUNT`、`NATIVE_E8M0`；NPU 返回安全默认值。`test_import_layers.py` 的“外部不得读架构号”继续成立。
2. 现有 picker 增加 NPU 分支：
   - 小算子（`silu_mul`、`ep_dispatch`、`token_scatter`）的纯 PyTorch 回退直接写在对应 picker 文件内（或极少数共用 helper），不新开 `kernels/npu/` 目录；这样不引入新文件拓扑与规则变更。
   - 只有当某个 feature 的 NPU 实现明显变长（例如 >150 行）或需要原生 AscendC 时，才拆 `<feature>_npu.py`；命名前缀不触碰现有 `_sm90/_sm100` 规则，但要在 `tests/test_import_layers.py` 中补充命名/导入约束。**MVP 不拆分**。
3. 可选快路径由 **按 feature 命名的 capability query** 决定：
   - 现有：`bf16_experts_supported`、`fp8_fused_experts_supported`、`gated_delta_rule_pinned_supported`、`gated_delta_rule_cp_supported`、`chunk_gdr_cp_supported`。
   - 新增建议：`flash_attn4_supported()`、`main_grad_supported()`、`log_prob_supported()`、`stage_compile_supported()`；`F.grouped_mm` 基础能力可作为 `bf16_grouped_mm_supported()`（若最终直接用 `F.grouped_mm`，也保留该查询便于测试与回退）。
   - 查询在 NPU 上返回 False 的 feature，调用方走已有的普通 PyTorch 回退或清晰的 `NotImplementedError`；不得在半支持状态下静默走错路径。
4. 算子层（`operators/`）不读 `ARCH_MAJOR`/`BACKEND`；它像 `operators/bf16_experts.py` 一样只调用 capability query 选择已有回退。
5. 不迁移的 kernel 文件保持 CUDA 代码原样，不删除；NPU 上因 capability query/显式错误不进入。

### 5.4 关键实现决策

**Attention（MVP）**
- `operators/flash_attn_v4.py` 保持公开 API 不变；FA4 改为函数内惰性 import。
- `flash_attn4_supported()` 为 False 时：
  - dense BSHD：`q.transpose(1,2)` 等转成 BHSD；`F.scaled_dot_product_attention(..., is_causal=True, enable_gqa=True)`；输出转回 BSHD。
  - varlen/packed：MVP 的预训练主路径 `cu_seqlens=None`，可先不实现；若调用 varlen，显式 `NotImplementedError`，M6/SFT 再补（逐文档 mask 或 torch_npu 变长注意力）。
  - `window_size`、`learnable_sink`：GPT-OSS 路径，MVP 显式不支持。
- 4K 序列的 SDPA 峰值显存与吞吐在 M1/M3 实测；若显存过高，M5 再评估 `torch_npu.npu_fusion_attention`（模块中存在，训练语义/签名未验证）。

**GroupedLinear / 专家（MVP）**
- `bf16_experts_supported()` 在 NPU 上 False，Qwen3 自动走 non-fused。
- `F.grouped_mm` 基础前反向已 PASS；`offs` 已用逐元素 value 校验确认是累计 ends（长度 G），与 PithTrain 现有 `grouped_mm_offs` 约定一致，保留为默认路径，不改约定。M1 补测 `G=16`（EP8）、空组、行数非 128 倍数、padding 行；若发现某类形状不支持，再加“逐专家 `torch.mm`/`F.linear` 循环”回退，保持 `reverse_shuffle_idxs`/零填充语义。
- `main_grad` 关闭：`BF16Linear` 走 `F.linear` 普通 autograd；`GroupedLinear` 走普通 `F.grouped_mm` autograd。`WeightGradStore` 延迟 wgrad 保留；`install_wgrad_accumulation`、`install_raw_main_grad` 在 NPU 上跳过。M5 再评估 NPU `main_grad`（`addmm out_dtype=fp32` 已 PASS，可作为 dense 入口；grouped wgrad 需 loop/原生 op）。
- 空的 `input.shape[0]==0` 语义保留；`GroupedLinear` 当前用 `input @ weight[0].T` 保持 grad_fn，NPU 上同样可用。

**Loss（MVP）**
- `log_prob_supported()` 在 NPU 上 False；`operators/cross_entropy.py` 回退 `F.cross_entropy(inp.float(), target, ignore_index=ignore_index, reduction="mean")`。
- `objective` 已乘 `num_tokens` 并做 step 级全局归一化；回退保持相同数学口径，但失去 `log_prob_bwd` 原地覆盖的显存优化；在 4K/vocab 151936 下实测峰值显存，必要时 M5 评估 `torch_npu.npu_cross_entropy_loss` 或分块 log_softmax。
- 注意 `ignore_index` 在 `[0,V)` 内的边界语义：现有实现映射为 `-1`；回退用 `F.cross_entropy(ignore_index=-100)` 时需在测试中覆盖 `-100`、合法越界值，并保持 `labels != -100` 的 token 计数口径一致。

**EP dispatch / token scatter / silu_mul**
- `ep_dispatch_send_idx`/`recv_idx`：向量化纯 PyTorch。要求：不按 token 写 Python 循环；稳定排序/确定性顺序；`meta_out` 视图语义；`send_meta` 有效期同契约；`m==0` 空输入；EP=2/4/8 小规模对照。
- `scatter_by_expert`：稳定 argsort + bincount + cumsum + padded 分配 + `index_copy_`/索引赋值；保持 1024 对齐分配前缀视图可简化（不必 1024 对齐，除非测试/性能需要；但必须返回正确 `grouped_mm_offs`/`ks`/`reverse_shuffle_idxs`）。
- `silu_mul_fwd/bwd`：用现有 fp32 公式，eager 与 compile 路径一致；tolerance 按现有 kernel 测试的 ≤1 ulp/`calc_diff` 约定，不放宽。
- 先保证正确性；性能不足时 M5 再评估 `torch_npu.npu_moe_init_routing`/`npu_moe_token_permute` 等原生 op（模块中存在，语义/反向未验证）。

**Distributed / FSDP / DualPipeV**
- `DistributedCfg.device`；HCCL 初始化先不传 `device_id`（当前探针用 `init_process_group("hccl", timeout=...)` 成功），CUDA 分支保持 `device_id`。
- `bind_cpu_affinity` 非 CUDA 直接 return。
- `ExecutionCtx`/DualPipeV 使用边界函数；`comm_all_to_all` 在 NPU 上用 `with torch.npu.stream(stream):`，CUDA 路径保留原私有快速切换；M5 再优化 host 开销。
- PP1 先跑；PP2 前重测 P2P。若 P2P 可用，保持 `P2POp`/`batch_isend_irecv` 原逻辑，只换流/事件边界；若不可用，PP2 阻塞，不偷偷改调度顺序。
- FSDP2 保留；若 2.15 对齐后 `shard_pipeline` 的私有 hook 正常，不做额外抽象；若某内部属性变化，只在 `fsdp.py` 做版本兼容，并把差异记录到文档。
- `offload_training_state`：MVP 明确不支持（`NotImplementedError` 或设备中性空集修复），避免“置 offloaded=True 后训练断言失败”的静默缺陷。
- cu_seqlens / packed 训练：MVP 主路径 `cu_seqlens=None`；packed/CP/SFT 后置，显式拒绝或未实现，不半支持。

**Compile**
- 引入统一的 `stage_compile`（放在 `kernels/compile_options.py`，经 `kernels/__init__.py` 导出）替代模型里的裸 `@torch.compile`；CUDA 分支保留 `fullgraph=True` + `cpp_wrapper` + 现有 `stage_compile_options()`；NPU 初始返回未装饰函数（eager），M5 打开实验。
- 打开时按 NPU backend 选择选项：`npugraph_ex`（已验证简单 MLP，拒绝 `cpp_wrapper`）或 `npu`/torchair（未验证）；不把 CUDA 的 `cpp_wrapper=True` 硬塞给 NPU。
- `fullgraph=True` 在启用 compile 时保留；任何因 NPU 算子导致的 graph break 以显式错误暴露，再决定补 custom op 还是换实现。

### 5.5 代码/规则变更预算

**建议新增/修改（MVP）**

- 修改：`kernels/arch.py`、`kernels/fp8_gemm.py`、`kernels/tuning.py`、`kernels/compile_options.py`、`kernels/{ep_dispatch,token_scatter,silu_mul}.py`、`operators/{flash_attn_v4,grouped_linear,cross_entropy}.py`、`contexts/distributed.py`、`modules/{distributed,fsdp,wgrad_accumulation,training,checkpoint,hf_loader,dataset,imbalance,logging}.py`、`pipeline/{execution,dualpipev}.py`、`tasks/pretrain_lm.py`、`models/*.py` 的 compile 装饰器、`examples/.../launch.sh`、`pyproject.toml`（依赖策略）。
- 新增：NPU 示例配置（`examples/pretrain_lm/qwen3-30b-a3b-npu/` 或 benchmarks/a5 目录）、`tests/npu/` 或 NPU 测试入口、tiny Qwen3 测试配置、`.agents/skills/` 的 NPU 验证 skill、`docs/` 的 NPU 使用/限制说明。
- 不新增：`pithtrain/kernels/npu/` 子目录；Backend ABC/registry；`npu` 专用模型文件；FP8/GDN/MLA 迁移文件。

**评审红线**

- 任何 `if device == "npu"` 出现在 `models/` 或 `operators/`（除 capability query 调用）→ 拒绝。
- 任何全局 monkeypatch `torch.cuda`、`torch.device`、`torch_npu.contrib.transfer_to_npu` → 拒绝。
- 为过测试放宽 `tests/kernels` 的误差阈值、删除断言、跳过 NPU 失败项 → 拒绝；SKIP 不计 PASS。
- NPU 新增代码复制 CUDA kernel 或引入 Triton-Ascend 而未先改静态规则/立项 → 拒绝。
- 在 NPU 上静默忽略 `training.fp8=True`、静默换成 micro-batch load balance、静默关闭 fullgraph → 拒绝；必须显式报错或记录配置差异。

---

## 6. 分阶段实施路径

### M0：环境对齐与基线（约 1–2 人日）

**任务**

1. 建隔离环境；验证 `torch==2.15.0 + torch_npu==2.15.0` 在 A5/CANN 9.3 上可安装、可运行；记录 pip 源、wheel 版本、CANN 版本、py312/py313 兼容性。
2. 在隔离环境复跑：单卡原语、2/4 卡 HCCL 最小集合、tiny FSDP2、DCP、import 链。
3. 若 2.15 不可行：记录具体失败；决定是否走 2.12 兼容分支；列出需要兼容的私有 API 清单（起点：`_spmd_no_typecheck`、FSDP2 内部属性）。
4. 固化探针脚本（环境/设备/HCCL/FSDP/compile）与退出码，作为后续 skill 的脚本基础。
5. 冻结依赖策略：`pyproject.toml` extras 方案或 `--no-deps` bring-up 方案；`wandb` 可选化；确认 `transformers` 版本与 Qwen3 配置兼容。

**退出条件**：环境版本决策有记录；隔离环境可 `import pithtrain.kernels`（在完成 import 修复后）或至少明确剩余阻断；2/4 卡 HCCL 最小集合有可复现结果（PASS 或定位到具体失败原因；不稳定项不强制在 M0 解决，但必须留下干净进程/独占卡/避开卡 1 的对照结论）；tiny FSDP2 有结果；决定是否继续 2.15 或 2.12。

### M1：平台接缝与单卡 Qwen3 小模型（约 5–7 人日）

**任务**

1. `kernels/arch.py` 后端探测；`kernels/__init__` 导出/import 清理；`fp8_gemm`/`grouped_linear`/`flash_attn_v4` 惰性 import；`tuning` early-return；`compile_options`/`stage_compile`；`wandb` 可选。
2. `contexts/distributed.py` 设备/流/事件/同步/内存/RNG/NVTX 边界函数；`DistributedCfg.device`；`modules/distributed.py` 的 backend/device/mesh/CPU affinity 改造。
3. 小算子 NPU 回退：`silu_mul`、`token_scatter`、`ep_dispatch`；按参考测试。
4. attention 回退（SDPA BSHD↔BHSD + `enable_gqa`）；`grouped_linear` 无 `main_grad` 路径；`cross_entropy` 回退；`main_grad_supported` gating。
5. 构造 tiny Qwen3 MoE 配置（如 2–4 层、hidden 256、8 experts、top-2），在单卡跑通 forward/backward；对照 `reference_forward`/PyTorch 参考。
6. 更新 `tests/test_import_layers.py`（如新增 helper/规则）并新增 NPU 算子/层测试。

**退出条件**：单卡 tiny Qwen3 前反向 loss 有限、与参考在约定误差内；所有新回退算子各有 PASS 记录；`import pithtrain.kernels`/`modules.training` 在 NPU 上成功；CUDA import 路径未被破坏（CPU AST 测试 + 可用 GPU 冒烟）。

### M2：分布式底座（约 4–6 人日）

**任务**

1. **优先定位 HCCL 不稳定**：用干净进程、独占空闲卡、一次只测一项复测；用避开卡 1 的卡组对照（如 0,2,3,6 或 6,7 + 0,2），判断物理卡故障、共享节点干扰、HCCL 通信器/资源泄漏或探针状态；不要连续复用同组卡跑大量建组测试。
2. 修正并重测：不等长 `all_to_all_single`（2/4/8 卡，目标 EP=8）、async/Work、`reduce_scatter` 正确期望值、2D `attn_mesh`/`expt_mesh` 建组；P2P 用显式 group/单向/阻塞 vs 异步分别记录；8 卡做最终结论。
3. 8 卡 `init_process_group("hccl")` + `init_device_mesh("npu", ...)`（pp/dp/cp/ep 折叠）；验证 `attn_mesh`/`expt_mesh` group 与 rank 语义、通信器资源占用。
4. tiny FSDP2：2/4/8 卡模型 vs 单卡参考（loss/grad/参数）；`reduce_scatter`/`all_gather` 正确性；`mp_policy`（bf16 param / fp32 reduce）。
5. DCP save/load：同 mesh 存读；RNG 状态（若 NPU 支持）与计时边界；跨 mesh 重排作为加测。
6. 流/事件/同步基础测试；`ExecutionCtx` 与 `DualPipeV` 在 PP1 下能构造并完成一步（先不开启复杂重叠）。
7. `tests/test_dualpipev.py` 的 NPU 版本（或设备化）小模型验证。

**退出条件**：4/8 卡 FSDP2 tiny 与单卡数值一致；HCCL 不稳定原因有定位结论；`all_to_all_single` 不等长在目标 EP 规模（8 卡）可复现 PASS（否则 EP 阻塞，记录原因与回退评估）；2D mesh 建组通过；DCP 续训通过；P2P 结论明确（同步/异步分别说明，支持/不支持/需替代）。

### M3：Qwen3-30B-A3B PP1 EP8 端到端（约 5–8 人日）

**任务**

1. 新增 NPU 示例配置：`device="npu"`、PP1、EP8、CP1、BF16、`micro_batch_size=1`、`sequence_length=2048`（先）、`global_batch_size` 取 `micro_batch_size * dp_size` 的最小可行值（如 8）做冒烟；`max_steps=3`；`save_interval` 可按需启用。注意 `global_batch=8` 时每个 rank 只有 1 个 microbatch，只适合正确性冒烟；要验证 DualPipeV 的多 microbatch 重叠，需把 `global_batch_size` 提到 16/32（每 rank 2/4 个 microbatch），单列配置与对照。
2. 先 synthetic 冒烟（`training.benchmark=True`），确认可启动、前反向、优化器、日志、退出码；再切真实 routing（`benchmark=False`）和真实 tokenized corpus 做 20–32 步 loss 包络。
3. 验证 `global-batch` load balance、`WeightGradStore`、EP dispatch/combine 多步稳定性；检查 token 计数/梯度范数/峰值显存。
4. Checkpoint：保存到 step 1/2，重载续训与不中断运行对照；记录 DCP 写线程/耗时。
5. 建立 A5 性能基线（≥25 step、median last 10 或与现有 benchmark 约定一致）；扫 `seq=2048/4096`、`micro_batch=1/2`（若显存允许）；记录 tokens/s、step time、峰值显存。
6. 写 NPU 冒烟/正确性 skill 初版与用户文档草稿；只写已验证步骤。

**退出条件**：见 §1.3 MVP DoD 1–6；若 8 卡因占用无法完成，记录阻塞与可复跑命令，不以 4 卡结果冒充 8 卡。

### M4：PP2 EP4 与 DualPipeV 重叠（约 3–5 人日，依赖 P2P 结论）

1. 在 HCCL P2P 可用前提下，用 PP2 EP4 小模型/中模型验证 `P2POp`/`batch_isend_irecv`、`free_sent_tensors` 生命周期、流序。
2. 打开 `overlapped_forward_backward`、`defer_dispatch`、`WeightGradStore` 的完整调度；与 PP1 串行路径对照 loss。
3. 检查 HCCL 通信是否真与计算重叠（CANN profiler/msprof 或 `torch_npu.profiler` 时间线；不能只看 step time）。
4. 若 P2P 不可用：M4 暂停；保持 PP1 EP8 为发布路径；把 P2P 作为外部阻塞项（torch_npu/CANN 升级或替代通信方案）记录，不在代码里写隐式降级。

**退出条件**：PP2 EP4 ≥3 步正确、无挂死、loss 与 PP1 参考在包络内；有 overlap 的观测证据；否则明确记录“M4 blocked”。

### M5：Compile、原生算子与性能（约 5–8 人日）

1. 逐 stage 验证 `npugraph_ex` / `npu`（torchair）backend；记录 `fullgraph=True` 下的 graph break/不支持算子；只在可复现、可回退的前提下启用。
2. 评估 `torch_npu` 原生 op 加速：`npu_fusion_attention`、`npu_grouped_matmul`、`npu_swiglu`、`npu_cross_entropy_loss`、`npu_moe_*` 等；这些 op 位于顶层 `torch_npu` 命名空间（不是 `torch_npu.npu.*`，后者是设备管理模块），已确认存在但训练语义/反向/布局未验证；每个替换保留 PyTorch 参考测试与前后 benchmark。
3. 评估 NPU `main_grad`（`addmm out_dtype=fp32` 已 PASS；grouped wgrad 用逐专家/原生 grouped op）；若实现，补齐 FP32 累加、lazy、空输入、WeightGradStore 语义测试。
4. 优化 EP dispatch/scatter/attention 的 host 开销；用 NPU profiler 定位瓶颈；不要以牺牲正确性/可读性换微基准。
5. 对比 M3/M4 的 tokens/s、step time、峰值显存；报告提升与代价；负结果同样记录。

**退出条件**：至少一个 compile 配置或原生 op 替换有可复现收益与正确性记录；不支持项有明确文档；相对 baseline 的 step time/内存变化可解释；无未经验证的“加速”宣称。

### M6：文档、Skill 与扩展评估（约 2–4 人日 + 扩展）

1. `.agents/skills/npu-validation/SKILL.md`（或类似命名）：specific scope、explicit prerequisites（环境、可见卡、数据/配置）、可验证 PASS/FAIL 的命令与脚本；覆盖单卡原语、tiny 模型、8 卡冒烟、loss 包络、benchmark。
2. 更新 `AGENTS.md`、`README.md`、`docs/user-guide.md`：支持矩阵（A5、BF16、Qwen3、PP1 EP8；未支持项）、版本要求、环境初始化、`ASCEND_RT_VISIBLE_DEVICES` 规则、已知限制。
3. FP8/CP>1/Qwen3.5/DeepSeek/GPT-OSS 的 go/no-go 评估报告；只有验证通过且不破坏简洁性的项才进入后续排期。

---

## 7. 工作分解与 Agent 并行编排

### 7.1 建议任务表（可与 `docs/npu-adaptation-tasks.csv` 对照）

| ID | 任务 | 依赖 | 建议写范围 | 验收 |
|---|---|---|---|---|
| P0-01 | 隔离环境验证 torch 2.15 + torch_npu 2.15；版本决策 | — | 无源码；探针脚本/日志 | 2.15 可运行或明确阻塞；决策记录 |
| P0-02 | 探针脚本化与基线固化（环境/设备/HCCL/FSDP/compile） | P0-01 | `.agents/skills/.../scripts` 或 `tools/`（单 owner） | 退出码 PASS/FAIL；日志可复跑 |
| P0-03 | `arch.py` 后端探测 + `DistributedCfg.device` + 边界函数 | P0-01 | `kernels/arch.py`、`contexts/distributed.py`、`modules/distributed.py` | NPU/CUDA 探测与 import 正确；CPU AST 测试通过 |
| P0-04 | 惰性 import 与依赖清理（deep_gemm/FA4/wandb） | P0-03 | `kernels/fp8_gemm.py`、`operators/grouped_linear.py`、`operators/flash_attn_v4.py`、`cp_ring.py`、`tasks/pretrain_lm.py`、`modules/logging.py` | NPU 无 CUDA 包也可 import 到执行前；CUDA 路径不变 |
| P0-05 | `compile_options`/`stage_compile` NPU 分支 | P0-03 | `kernels/compile_options.py`、`models/*.py` | NPU 可 import；CUDA compile 行为保留 |
| P0-06 | `tuning`/`nvtx`/stream/event 边界 | P0-03 | `kernels/tuning.py`、`pipeline/{execution,dualpipev}.py` | NPU 不调用 `torch.cuda`；单步不因 NVTX 失败 |
| P1-01 | 小算子 NPU 回退（silu/token scatter/EP dispatch） | P0-03 | `kernels/{silu_mul,token_scatter,ep_dispatch}.py` | 对照测试 PASS；边界输入覆盖 |
| P1-02 | Attention 回退（SDPA）与 capability | P0-04 | `operators/flash_attn_v4.py`、`kernels/attention_support.py`（如需要） | 真 GQA/BSHD 转换/causal 测试 PASS |
| P1-03 | GroupedLinear/专家主路径与 main_grad gating | P0-04 | `operators/grouped_linear.py`、`modules/wgrad_accumulation.py`、`modules/fsdp.py` | F.grouped_mm 路径/空输入/.grad 正确；main_grad 在 NPU 关闭 |
| P1-04 | Loss 回退与 token 口径 | P0-03 | `operators/cross_entropy.py`、`kernels/log_prob.py`（query） | CE 回退 vs 参考；ignore_index/加权口径 PASS |
| P1-05 | Tiny Qwen3 单卡闭环 | P1-01..04 | `tests/fixtures/...`、`tests/npu/...` | 前反向 loss 有限、与参考一致 |
| P2-01 | HCCL/DeviceMesh 探针修正与 8 卡验证 | P0-02 | 探针脚本/测试（不碰生产） | uneven all-to-all/P2P 有定论 |
| P2-02 | FSDP2/DCP/流事件集成 | P0-03, P2-01 | `modules/fsdp.py`、`checkpoint.py`、`pipeline/...` | tiny 多卡 vs 单卡；DCP 续训 |
| P2-03 | Task/launch/logging 适配 | P0-03 | `tasks/pretrain_lm.py`、`modules/logging.py`、`examples/launch.sh` | NPU 启动成功；日志字段兼容 |
| P3-01 | Qwen3-30B PP1 EP8 配置与端到端 | P1-05, P2-02, P2-03 | `examples/pretrain_lm/qwen3-30b-a3b-npu/`、测试配置 | 3 步冒烟 + DoD |
| P3-02 | 正确性包络、checkpoint、真实语料 | P3-01 | tests/logs | 20–32 步 envelope；续训通过 |
| P3-03 | A5 性能基线 | P3-01 | benchmark 配置/日志 | ≥25 step 记录；峰值显存 |
| P4-01 | PP2 EP4 / P2P / 重叠 | P3-01, P2-01 | `pipeline/...`、测试 | P2P 结论；loss 一致；overlap 证据 |
| P4-02 | Compile 实验 | P3-03 | `compile_options`、模型装饰器、测试 | 逐 stage 结论；收益记录 |
| P4-03 | 原生 op 与 main_grad 优化评估 | P3-03 | operators/kernels | 参考测试 + benchmark；无回归 |
| P5-01 | Skill 与文档 | P3-02 | `.agents/skills/`、`AGENTS.md`、`docs/` | 脚本退出码；prerequisites 明确 |
| P5-02 | FP8/模型扩展评估 | P4 | 调研报告/分支 | go/no-go；不半实现 |

### 7.2 Agent 角色与并行策略

- **Lead（整合）**：持有最终 diff、共享热点文件（`kernels/__init__.py`、`models/*.py` 的编译装饰器、`tests/test_import_layers.py`、`pyproject.toml`）；统一合并顺序；负责最终门禁与文档口径。
- **Agent-P（平台/运行时）**：P0-01/03/04/05/06、P2-03；写 `kernels/arch.py`、`contexts/distributed.py`、`modules/distributed.py`、`tasks/pretrain_lm.py`、`examples/launch.sh`、依赖文件。
- **Agent-O（算子）**：P1-01..04、P4-03；写 `kernels/{silu_mul,token_scatter,ep_dispatch}.py`、`operators/{flash_attn_v4,grouped_linear,cross_entropy}.py`、`modules/wgrad_accumulation.py`（与 P 协调）。
- **Agent-E（引擎）**：P2-02、P4-01；写 `modules/fsdp.py`、`modules/checkpoint.py`、`pipeline/{execution,dualpipev}.py`（与 P 协调流/事件边界；P 先落地边界函数，E 再接入）。
- **Agent-V（验证）**：P2-01、P3-02/03、P5-01；写测试、benchmark 配置、skill/文档；不碰生产代码；独立跑数值/性能门禁，避免自己改实现自己验收。
- **Agent-X（探索）**：M0 隔离环境/2.15 验证、M5 compile/原生 op 探索、FP8 评估；只写临时探针与报告，不直接合并生产路径。

**并行与冲突规则**

1. M0/M1 期间，P 先产出 `contexts/distributed.py` 的边界 API 与 `DistributedCfg.device` 契约；O 可以在自己的文件里先写纯 PyTorch 回退，不依赖边界实现（测试可 mock）；V 先写测试用例与基准 harness，不依赖最终实现。
2. 共享文件单写者：`kernels/__init__.py`、`models/*.py`、`tests/test_import_layers.py`、`pyproject.toml` 只由 Lead 或明确 owner 改；其他人以补丁建议形式提交。
3. 合并顺序：P0（导入/运行时）→ O（算子）→ E（引擎）→ V（门禁/文档）。每个阶段先跑 `tests/test_import_layers.py`（CPU）与对应 NPU 冒烟，再合并。
4. 基线/特性对照按仓库既有规范使用干净 worktree；`validate-correctness` 要求 clean tree，不可在同一工作区切换分支并行跑；共享机器先看 `npu-smi`，按可见卡列表分配，避免重叠卡集合。
5. 负结果、UNVERIFIED、测试构造失败都保留在日志/报告中，不用“已通过”覆盖；SKIP 不计 PASS。

---

## 8. 验证与验收矩阵

### 8.1 分层测试

| 层级 | 测试内容 | 入口建议 | 判定 |
|---|---|---|---|
| L0 导入/静态 | `import pithtrain.kernels`/`modules.training`/`tasks.pretrain_lm`；AST 规则；CUDA 默认分支不读 NPU | `pytest tests/test_import_layers.py`；NPU 上独立 python import 脚本 | 无 ImportError；静态规则无新增 violation |
| L1 算子 | `silu_mul`、`scatter_by_expert`、EP dispatch、`F.grouped_mm` 路径、attention、CE、RMSNorm/RoPE | `tests/npu/` 或 `pytest -m npu`；每项带 PyTorch 参考 | 前反向数值在约定容差；边界输入 PASS |
| L2 层/模型 | tiny Qwen3 单卡前反向；`reference_forward` 对照；DualPipeV PP1 多 step | `tests/npu/test_tiny_qwen3.py`、`tests/test_dualpipev` NPU 变体 | loss/梯度有限；与参考一致；无 NaN |
| L3 分布式原语 | 2/4/8 卡 HCCL：all_reduce、all_gather、reduce_scatter、all_to_all（含 uneven）、P2P、DeviceMesh、FSDP2 | `tests/npu/` / 探针脚本 | 每项 PASS/FAIL 明确；数值正确 |
| L4 端到端 | Qwen3-30B-A3B PP1 EP8，synthetic 3 步；真实 routing 20–32 步；checkpoint 续训 | `torchrun --nproc-per-node=8 ...` / launch 脚本 | 退出码 0；loss 有限；包络；续训一致 |
| L5 性能 | benchmark 模式 ≥25 step，median last 10；峰值显存；compile/原生 op 对照 | benchmark 配置/脚本 | 数字可复跑；无回归；无 OOM |
| L6 回归 | CUDA 路径：`tests/test_import_layers.py` + GPU 侧现有测试/冒烟 | GPU 节点/CI | CUDA 行为不变；无 NPU 分支污染 |

### 8.2 正确性口径

- **算子/层**：使用现有 `tests/kernels/common.py` 的 `calc_diff`/参考风格；BF16 输出按现有容差，不放宽。纯 PyTorch 回退的“参考”应独立于被替代内核（优先 CPU/fp32 或 `reference_forward`），不能拿同一实现自证。
- **端到端 loss**：
  - 沿用 `validate-correctness` 的方法论：同一配置跑 `base0/base1/feat0`，用 `base0` vs `base1` 建立 run-to-run 包络；比值 <3x PASS、3–5x INVESTIGATE、>5x FAIL；不要用固定绝对容差。
  - NPU 上的 `base0/base1` 与 `feat0` 必须同 mesh、同 `micro_batch_size`、同 `global_batch_size`、同数据/种子；rank 0 的 loss 口径与 GPU 版本一致（`train_step` 目前对 CP 归约但不跨 DP 归约，比较时两边网格/DP 口径一致）。
  - 若 CUDA 参考节点可用：用同种子/同数据/同配置跑 GPU 参考，报告 step-1 前向差与 20–32 步趋势；跨硬件数值差异用 GPU 自身的 run-to-run 包络/合理误差解释，不追求逐位一致。
  - 若没有 CUDA 节点：MVP 门禁用 NPU-NPU 包络 + 算子/层参考；在交付中明确“跨硬件 parity 未验证”，不把它写成已通过。
- **路由确定性**：NPU 的 EP dispatch/token scatter 若采用稳定排序，固定种子/固定输入下应可复现；若某些算子使用原子序，按现有 SM100 契约说明“桶内顺序不保证”，测试只比较集合/计数/最终 loss，不比较中间顺序。
- **Checkpoint**：DCP save → load → 继续两步，与不中断运行对照；比较权重/优化器状态/下一步 loss（容差按 bf16/数值漂移）；RNG 状态支持时再比对随机流；跨硬件 RNG 不承诺一致。

### 8.3 性能口径

- 沿用仓库 benchmark 约定：`training.benchmark=True`（synthetic + measured routing imbalance），固定 `max_steps`（建议 25，论文 §5.1 用 25 步、取最后 10 步中位数；仓库 `validate-performance` 用 8 步），报告 tokens/s、step time、峰值显存；丢弃首步 warmup/compile 窗口。
- 所有对照保持模型、mesh、seq、dtype、global batch 一致；先对比“同一 A5 上的 phase N vs N-1”，不要拿 H200 的绝对吞吐直接承诺 A5 的百分比。
- 显存：用 `torch.npu.max_memory_allocated()`（边界函数）；要求有明确余量（建议不超过设备可用量的约 90%，按 `torch.npu.mem_get_info` 的总量计，约 84–88 GB 量级；具体以 M3 实测的 allocator 行为为准）；若 OOM，优先降 micro-batch/seq，再评估优化，不用 FP8 偷偷绕过。
- 重叠：M4 要用 NPU 时间线（msprof/torch_npu profiler）证明通信与计算重叠；仅 step time 变快不足以证明；若 profiler 不可用，标 UNVERIFIED 并记录后续计划。

### 8.4 验收命令骨架（M3 后可用）

```bash
# 1) 登录与环境（每次新 shell）
source /home/zh/cann/ascend-toolkit/set_env.sh
source /home/zh/cann/nnal/atb/set_env.sh
source /root/miniconda3/etc/profile.d/conda.sh && conda activate <npu-env>
cd /path/to/pith-train

# 2) 先看空闲卡；多卡时必须列出与 nproc 相同数量的卡
npu-smi info
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,6,7   # 示例：仅使用空闲卡；8 卡全量时列全 8 张空闲卡，且 nproc 与列表长度一致

# 3) CPU/静态门禁
pytest tests/test_import_layers.py -q

# 4) 单卡/多卡探针与算子测试（具体脚本由 M0/M1 产出）
python -m tests.npu.probe_env
torchrun --standalone --nproc-per-node=2 -m tests.npu.probe_hccl
pytest -m npu tests/npu -q

# 5) tiny 模型（单卡/多卡）
torchrun --standalone --nproc-per-node=1 tools/npu/tiny_qwen3_smoke.py

# 6) Qwen3-30B-A3B 冒烟（PP1 EP8；示例配置由 M3 产出）
NPROC_PER_NODE=8 bash examples/pretrain_lm/qwen3-30b-a3b-npu/launch.sh smoke

# 7) 正确性/性能（25+ steps；按 skill 脚本）
bash .agents/skills/npu-validation/scripts/validate.sh ...
```

> 上述命令中的脚本/路径是规划建议，不是当前已存在文件；M0–M3 按任务表产出后，再由 skill 固化。

---

## 9. 风险登记与应对

| 风险 | 可能性/影响 | 触发信号 | 应对/回退 | 阶段 |
|---|---|---|---|---|
| 2.15 stack 在 A5/CANN 9.3 不可用 | 中/高 | 安装失败、import/设备报错 | 隔离环境验证；退回 2.12 兼容分支并逐项列私有 API 差异；不长期维护双版本 | M0 |
| HCCL `all_to_all_single` 不等长/async 不支持或性能差 | 中/高 | 2 卡不等长已 FAIL；8 卡 EP 探针 FAIL、hang、结果错 | 先修探针并在 8 卡确认；回退到逐 peer `isend/irecv`（若 P2P 可用）或 padded equal all-to-all；仍不行则暂停 EP 端到端，改小模型/单卡路径；不静默改语义 | M2/M3 |
| 2D DeviceMesh/HCCL 多通信器创建失败或资源耗尽 | 中/高 | 4 卡探针 rank 1 报 Resource exhausted/comm init 失败 | 干净进程、独占空闲卡复测；把 `attn_mesh`/`expt_mesh` 分别建组并记录资源；若确认为 HCCL 限制，评估减少组数/通信器复用/替代 mesh 构造；这是 M2 阻断项 | M0/M2 |
| HCCL P2P 不可用 | 中/高 | isend/irecv/batch 失败/超时 | M3 保持 PP1 EP8；M4 暂停并记录；评估替代通信或等待 torch_npu 修复；不假装 PP2 已通过 | M4 |
| FSDP2/DTensor 在 torch 2.15+NPU 或 2.12 上不兼容 | 中/高 | import 失败、hook 私有属性缺失、reduce-scatter 错 | 版本对齐优先；逐项核对 FSDP 内部属性；必要时最小兼容 shim；不以 DDP 静默替换论文的 FSDP2 结构 | M0/M2 |
| `torch.compile` 在 NPU 上不可用或性能差 | 高/中 | inductor 报 device 不支持；npugraph_ex 在真实模型 graph break/崩溃 | MVP eager；M5 逐 stage 试 `npugraph_ex`/`npu`；保留 fullgraph 并记录不支持项；不在 M3 阻塞 | M5 |
| 96 GB 显存不足（Qwen3-30B，4K） | 中/高 | OOM、峰值接近上限 | 先 seq=2048、mb=1、最小 global batch 冒烟；逐步升 4K；关闭 main_grad 的显存开销需实测；必要时减少 in-flight microbatch；不以 FP8 逃避（未验证） | M3 |
| Attention 回退显存/速度差或 varlen/sink 不支持 | 中/中 | 4K OOM/step time 高、SFT 调用失败 | MVP 只支持 dense causal；varlen/sink 显式报错；M5 评估 torch_npu 融合注意力；保留 FA4 路径给 CUDA | M1/M5 |
| `F.grouped_mm` 边界形状/空组/性能 | 中/中 | 某形状报错/数值错/慢 | M1 覆盖 G=16、空组、非 128 倍数行；失败用逐专家循环回退；M5 优化 | M1/M5 |
| EP dispatch/token scatter 纯 PyTorch 太慢或顺序语义错 | 中/中 | step time 高；测试集合/计数不一致 | 先向量化实现并测试；性能不足 M5 评估原生 `npu_moe_*`；顺序按契约标注 | M1/M5 |
| DCP 在 NPU 上写线程/流序/RNG 问题 | 中/中 | checkpoint 不一致/挂死 | 先同 mesh 简化测试；RNG 加设备标记/可跳过；必要时同步等待；跨硬件不承诺 | M2/M3 |
| 共享 A5 卡被他人占用（4/5 等） | 高/中 | `npu-smi` 高占用、OOM | 先查占用；只用空闲卡；多卡可见列表匹配；全 8 卡运行协调/等待；记录运行卡; 不杀他人进程 | 全程 |
| Agent 并行导致文件冲突/回归 | 中/中 | 合并冲突、CUDA 测试红、行为漂移 | 单写者/写范围；共享文件 Lead 持有；合并顺序 P→O→E→V；每阶段跑静态与 CUDA 门禁 | 全程 |
| 没有 CUDA 参考节点导致跨硬件 parity 无法验证 | 中/中 | 无法给出 GPU 对照 | 用算子/层 CPU 参考 + NPU 包络；交付中明确 UNVERIFIED；必要时向用户申请 GPU 节点 | M3 |
| 范围膨胀（FP8/多模型/CP 同时做） | 高/中 | NPU 代码量超预算、M3 延期 | 按本文非目标裁剪；先让 M3 MVP 可复现；FP8/模型扩展各独立立项 | 全程 |

---

## 10. 待确认决策（不阻塞规划，但需在 M0/M1 前定）

1. **版本栈**：是否允许在 A5 上新建隔离环境并升级到 `torch 2.15.0 + torch_npu 2.15.0`？建议允许；保留现有 `agent` 环境不动。若不升级，是否接受 2.12 兼容分支的额外工作与风险？
2. **MVP mesh**：是否同意先 PP1 EP8、PP2 EP4 作为 M4 条件里程碑？若业务必须首版 PP2，请确认 HCCL P2P 优先级，并接受 P2P 当前失败带来的排期风险。
3. **GPU 参考**：是否有可用的 H200/H100 参考节点做同配置 loss 对照？没有的话，MVP 只能以 NPU-NPU 包络 + 算子/层参考验收，并在交付中标注跨硬件 parity 未验证。
4. **FP8 与模型覆盖**：是否接受 MVP 只做 BF16 Qwen3-30B-A3B？FP8、Qwen3.5、DeepSeek、GPT-OSS 是否各有明确优先级/时间窗？
5. **多节点**：确认本轮仅单机 8 卡（当前 NPU 侧无 RDMA NIC）；多机需求另立。
6. **发布口径**：A5 是先以“experimental/需要显式 `device="npu"`”进入文档，还是达到 M3/M4 后才写入 README 支持矩阵？建议先实验后正式。

---

## 11. 交付物与下一步

**本轮规划交付物**

- 本文：`docs/npu-adaptation-plan.md`。
- 任务清单：`docs/npu-adaptation-tasks.csv`（可按任务板/Agent 分工导入）。
- 支撑审计与探针：`.npu-plan/audits/kernels.md`、`.npu-plan/audits/engine.md`、`.npu-plan/audits/npu-probe.md`、`.npu-plan/audits/lead-extra-probes.md`、`.npu-plan/audits/probe-logs/`。
- 论文原文/文本：`.npu-plan/paper.pdf`、`.npu-plan/paper.txt`（仅本地证据，不提交）。

**M0 立即动作（建议直接开做）**

1. 在隔离环境安装/验证 `torch 2.15.0 + torch_npu 2.15.0`；同步跑 2/4 卡 HCCL 最小集合与 tiny FSDP2。
2. 修正 HCCL 探针的 uneven split 与 P2P 用例，在 8 卡可用时拿到 EP 所需的 all-to-all 结论；至少用 4/6 卡确认不等长 split 语义。
3. 落地 import 清理与 `arch.py`/`contexts/distributed.py` 边界（P0-03/04/05/06），让 `import pithtrain.kernels`/`modules.training` 在 NPU 上通过。
4. 用 tiny Qwen3 配置跑通单卡前反向，再进入 FSDP2/HCCL 多卡；在 M3 前不要同时展开 compile、FP8 或新模型。

**MVP 完成后的下一步**

- M4（P2P/PP2）取决于重测结论；M5（compile/原生 op）按实测收益排序；FP8 作为独立工作流单独立项。
- 将 NPU 验证流程固化进 Agent Skill；每次实现变更后由验证 Agent 重新跑退出码门禁，保持“可验证成功”的论文技能原则。
