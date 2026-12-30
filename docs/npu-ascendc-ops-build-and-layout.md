# NPU 算子源码布局、AscendC 编译与运行验证

本文档说明 PithTrain 仓库中 AscendC 算子源码、Python 集成层与算子包（wheel）的放置规划，以及从源码
编译 AscendC 内核、打包/安装算子包、运行与验证的完整步骤。2026-12-30 起，私有 `fla_npu_native`
fork 中尚未提交的 AscendC 算子源码与工程文件已 vendor 进本仓库 `ops/ascendc/fla_npu_native/`，
仓库不再依赖外部/远端 fork 即可构建 NPU 算子包。

## 1. 目录结构规划

```
pith-train/
├─ pithtrain/                              # 框架 Python 源码（与 CUDA 路径共存，改动保持 CUDA 默认行为）
│  ├─ kernels/                             # 内核层（Python）：CUDA/TIRx 内核 + 平台探测与能力查询
│  │  ├─ arch.py, compile_options.py       # 平台/后端探测与编译选项
│  │  ├─ attention_support.py, wgrad_support.py, *_support.py  # 按 feature 命名的 capability query（NPU 未移植项显式 False）
│  │  └─ ...                               # fp8_gemm, ep_dispatch, token_scatter, log_prob, silu_mul, tuning ...
│  ├─ operators/                           # 算子接入层（Python，不含内核源码）
│  │  ├─ dory2_fused.py                    # Dory2 融合路径：GDN/attention/causal-conv 调用、布局/打包、开关与回退
│  │  ├─ dory2_opmem.py                    # OP1 自定义 autograd、FusedGradLinear、multi_linear、modrms/relu2 语义 wrapper
│  │  └─ linear.py, grouped_linear.py, cross_entropy.py, flash_attn_v4.py, cp_ring.py, ...
│  ├─ models/dory2.py                      # Dory2 模型（Dory2Config / Dory2ForCausalLM / attention / GDP / conv / loop）
│  ├─ models/qwen3_moe.py                  # Qwen3 NPU 适配
│  ├─ modules/                             # 分布式/FSDP/优化器/训练/checkpoint/日志/hf_converters
│  ├─ pipeline/, tasks/, contexts/         # DualPipeV、pretrain_lm、运行上下文
│  └─ ...
├─ ops/                                    # ★ 原生算子源码与构建工程（vendored）
│  └─ ascendc/
│     ├─ README.md                         # 本目录说明（来源、in/out、算子清单、quick start）
│     ├─ build_wheel.sh                    # 一键构建包装：CANN 环境 + ops 列表 + build_wheel.py + 可选安装
│     └─ fla_npu_native/                   # vendored 算子工程（fla_npu_native fork 快照）
│        ├─ fla/ops/ascendc/gdn/gdn_preprocess/<op>/   # 每个算子的 op_host（tiling/def）、op_kernel（AscendC）、CMakeLists.txt
│        ├─ fla/ops/ascendc/gdn/chunk_gdn_fwd|chunk_gdn_bwd|recurrent_gdn/   # GDN 复合算子源码
│        ├─ fla/ops/ascendc/kda|cp|common/               # 其他上游算子与公共 kernel 工具
│        ├─ fla/ops/triton/triton_core/                  # wheel 中 fla_npu.ops.triton.triton_core 的源码映射
│        ├─ torch_custom/fla_npu/          # stable C++ 适配层（csrc/src/stable_*.cpp）+ fla_npu Python 包（_stable.py）+ 构建辅助
│        ├─ scripts/build_wheel.py         # 构建入口（CMake/AscendC 编译 → opp → stable .so → wheel）
│        ├─ scripts/check_build_ops.py, npu_compat.py, stable_build_policy.py, fla_npu_artifacts.py, ...
│        ├─ cmake/, common/, CMakeLists.txt, setup.py, pyproject.toml, version.cmake, version.info
│        ├─ LICENSE, NOTICE, LICENSES/
│        └─ (third_party/、build/、dist/、tmp/、output/ —— 不入库，见 §1.1)
├─ examples/pretrain_lm/dory2-4b-npu/      # Dory2-4B NPU 运行脚本（script_fused.py、launch_fused.sh、script.py、launch.sh）
├─ examples/pretrain_lm/qwen3-30b-a3b-npu/ # Qwen3-30B-A3B NPU 脚本
├─ tests/npu/                              # NPU 正确性/回退/tiny 模型测试（tiny_dory2、tiny_qwen3、test_fallbacks.py）
├─ docs/                                   # 设计、优化报告、显存预算、进度报告 HTML、本构建文档
└─ .npu-plan/                              # 本地探针脚本与证据（308 MB；已 gitignore，不入库）
```

### 1.1 各类文件放置规则

| 类别 | 位置 | 是否入库 | 说明 |
|---|---|---|---|
| AscendC 算子源码（`op_host` tiling/def、`op_kernel` 内核、算子 `CMakeLists.txt`） | `ops/ascendc/fla_npu_native/fla/ops/ascendc/...` | **是** | vendored 源码树，与 fork 快照逐文件 sha256 一致（1581/1581） |
| stable C++ 适配层（`stable_*.cpp`、`_stable.py`、`stable_ops.cpp`） | `ops/ascendc/fla_npu_native/torch_custom/fla_npu/...` | **是** | 把 aclnn 算子注册为 `torch.ops` 可调用项（boxed adapter） |
| 算子构建工程（`build_wheel.py`、`setup.py`、`CMakeLists.txt`、`cmake/`、`common/`、`scripts/`） | `ops/ascendc/fla_npu_native/` | **是** | 使仓库自身可完成 AscendC 编译与 wheel 打包 |
| 构建包装脚本 | `ops/ascendc/build_wheel.sh` | **是** | 设置 CANN/构建环境、ops 列表、可选 third_party 缓存与安装 |
| Python 集成层（调用、autograd 封装、模型、开关、回退） | `pithtrain/operators/dory2_*.py`、`pithtrain/models/dory2.py`、`pithtrain/kernels/*_support.py` | **是** | 按算子名调用 `fla_npu.ops.ascendc` 的 `npu_*` 函数；算子缺失时回退到 PyTorch/共享包 |
| 算子包（wheel 与解包目录） | 构建产物：默认 `ops/ascendc/fla_npu_native/dist/*.whl`；安装到任意 `--install-to` 目录 | **否**（`.gitignore`） | 由源码可重复构建；运行时用 `PYTHONPATH` + `ASCEND_CUSTOM_OPP_PATH` 引用 |
| 第三方 CMake 缓存（catlass/opbase/ascend_protobuf/eigen/abseil 等，~174 MB） | `ops/ascendc/fla_npu_native/third_party/`（按需生成/软链） | **否**（`.gitignore`） | 由 `cmake/third_party/*.cmake` 的 FetchContent 从公开上游拉取；或 `--third-party <已有缓存>` 挂载 |
| 构建中间物 | `ops/ascendc/fla_npu_native/{build,tmp,dist,output}/`、`*.o`、`*.so`、`__pycache__/` | **否**（`.gitignore`） | — |
| 运行入口脚本 | `examples/pretrain_lm/*-npu/` | **是** | `launch_fused.sh` 设 `PYTHONPATH`/`ASCEND_CUSTOM_OPP_PATH` 等并 `torchrun` |
| 测试 | `tests/npu/` | **是** | tiny 模型、算子级对拍、回退测试 |
| 探针脚本与证据 | `.npu-plan/` | **否**（`.gitignore`） | 308 MB（含 golden `.pt`、profile CSV）；保留本地 |

## 2. 算子包（wheel）内容与来源

- wheel 名：`flash_linear_attention_npu_a5-<version>-py3-none-manylinux_2_34_aarch64.whl`（~25 MB），
  dist 名 `flash-linear-attention-npu-a5`，提供 `fla_npu` Python 包。
- 包内包含：`fla_npu/ops/ascendc/_stable.py`（`npu_*` Python 入口）、`libfla_npu_stable.so`（C++
  stable ABI 适配库）、`fla_npu/opp/vendors/fla_npu_transformer/`（AscendC 算子二进制、aclnn 接口与
  算子原型/头文件、`op_impl` 等）。
- 一次完整构建（33 算子）在 Ascend 950 节点约 **30 分钟**；只编少量算子时显著更快（单算子约 1 分钟级）。
- 2026-12-30 已发布的 `fla_native_full33` 包 sha256
  `c9cb26c6300d872c20f70802b9a9bd5b3eaa2721f590c885c500c85203149b3d`（与本仓库 vendored 源码一致的新构建在其后验证）。

## 3. 编译步骤（AscendC 内核 → 算子包）

### 3.1 前置条件

| 项目 | 要求 / 默认值 |
|---|---|
| 硬件 | Ascend 950（`FLA_NPU_SOC=ascend950`，arch35 内核实现） |
| CANN | 9.3.0，`source /home/zh/cann/cann-9.3.0/set_env.sh`（可用 `CANN_ENV` 覆盖） |
| 构建 Python | `/root/miniconda3/envs/c00999747/bin/python`（可用 `PYTHON_BIN` 覆盖） |
| 运行时 Python | `/home/zh/npu215/bin/python`（torch 2.15 + torch_npu 2.15，见 NPU 适配记录） |
| `third_party` | 可选：`--third-party /home/zh/npu_probe/fla_npu_native/third_party`（已有 FetchContent 缓存）；缺省时 CMake 自动从公开上游拉取 |

### 3.2 一键构建

```bash
# 在仓库根目录、Ascend 950 节点上执行：
ops/ascendc/build_wheel.sh \
  --third-party /home/zh/npu_probe/fla_npu_native/third_party
# 产物: ops/ascendc/fla_npu_native/dist/flash_linear_attention_npu_a5-*.whl

# 只编部分算子（例：Dory2 自定义算子）:
ops/ascendc/build_wheel.sh --ops fused_gated_group_rmsnorm_fwd,fused_gated_group_rmsnorm_bwd,relu_square_fwd,relu_square_bwd,modulated_rmsnorm_fwd,modulated_rmsnorm_bwd,modulated_rmsnorm_finalize,bnsd_pack,bnsd_unpack,causal_conv1d_bwd

# 列出默认 33 算子列表:
ops/ascendc/build_wheel.sh --list-ops
```

### 3.3 手动等价命令（无包装脚本时）

```bash
source /home/zh/cann/cann-9.3.0/set_env.sh
export PATH=/root/miniconda3/envs/c00999747/bin:$PATH
export FLA_NPU_DISABLE_PTH=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
unset ASCEND_CUSTOM_OPP_PATH FLA_NPU_OP_API_LIB FLA_NPU_OP_API_LIBS FLA_NPU_OPP_PATH
export FLA_NPU_SOC=ascend950
export FLA_NPU_OPS="modulated_rmsnorm_finalize,modulated_rmsnorm_fwd,modulated_rmsnorm_bwd,bnsd_pack,bnsd_unpack,relu_square_fwd,relu_square_bwd,chunk_gated_delta_rule_bwd,causal_conv1d,causal_conv1d_bwd,chunk_bwd_dqkwg,chunk_bwd_dv_local,chunk_fwd_h,chunk_fwd_o,chunk_gated_delta_rule_bwd_dhu,chunk_gated_delta_rule_bwd_finalize,chunk_gated_delta_rule_fwd,chunk_gated_delta_rule_fwd_h,chunk_gated_delta_rule_fwd_prepare,chunk_gdn_bwd_intra,chunk_local_cumsum,chunk_scaled_dot_kkt,fused_gated_group_rmsnorm_bwd,fused_gated_group_rmsnorm_fwd,merge_fwd_bwd_kernel,prepare_wy_repr_bwd,prepare_wy_repr_bwd_da,prepare_wy_repr_bwd_full,pre_process_bwd_kernel_merged,pre_process_fwd_kernel_merged,recompute_w_u_fwd,recurrent_gated_delta_rule,solve_tri"
export FLA_NPU_BUILD_PROGRESS=0
cd ops/ascendc/fla_npu_native
export TMPDIR=$PWD/tmp XDG_CACHE_HOME=$PWD/tmp/cache PIP_CACHE_DIR=$PWD/tmp/pip \
       TORCH_EXTENSIONS_DIR=$PWD/tmp/torch CCACHE_DIR=$PWD/tmp/ccache
mkdir -p "$TMPDIR"
python -B scripts/build_wheel.py --no-progress --build-args='-O3 -j8'
# 产物: dist/flash_linear_attention_npu_a5-*.whl
```

关键环境变量：`FLA_NPU_SOC`（目标 SoC，`ascend950`）、`FLA_NPU_OPS`（逗号分隔算子名，见
`scripts/check_build_ops.py` 校验）、`FLA_NPU_BUILD_ARGS`（由 `--build-args` 注入）、
`FLA_NPU_DISABLE_PTH`/`PYTHONNOUSERSITE`（干净用户环境）、`TORCH_DEVICE_BACKEND_AUTOLOAD=0`（构建期
不自动加载设备后端）。`third_party/` 若缺失，CMake 的 `cmake/third_party/*.cmake` 会用
FetchContent 从公开上游拉取；若已有缓存，可软链到 `ops/ascendc/fla_npu_native/third_party`。

### 3.4 编译链路（AscendC 内核如何被编译进算子包）

1. `scripts/build_wheel.py` 解析 `FLA_NPU_OPS`（`scripts/check_build_ops.py` 校验）与目标 SoC，
   调用根 `setup.py` 的 `bdist_wheel`（`pyproject.toml` 指定构建后端），并启动原生构建。
2. CMake 工程（`CMakeLists.txt`、`cmake/`、`common/`）以 `ASCEND_COMPUTE_UNIT=ascend950` /
   `VENDOR_NAME=fla_npu` 配置，经 `cmake/third_party/*.cmake` 解析/拉取 catlass、opbase 等依赖。
3. 对 `FLA_NPU_OPS` 中每个算子：
   - `op_host/`（tiling、算子 def、注册与校验）：编译为 host 侧库与算子原型/信息；
   - `op_kernel/`（AscendC 内核，按 `arch35/` 等实现）：由 CANN 的 AscendC 编译器（`bisheng` /
     `asc_opc`）编译为 `.o` 内核二进制；`arch35/` 对应 Ascend 950；
   - CMake 按算子组装 opp vendor 目录（`fla_npu/opp/vendors/fla_npu_transformer/`：`op_impl`、
     `op_proto`、`op_api`、`tiling` 等）。
4. `torch_custom/fla_npu/csrc/src/stable_*.cpp` 等 C++ 适配层经 C++ 编译器编成
   `libfla_npu_stable.so`（torch stable ABI，boxed adapter 注册为 `npu_*` 算子），连同 `_stable.py`
   封装、`fla_npu` Python 包与版本信息一起打 wheel。
5. 产物即 `ops/ascendc/fla_npu_native/dist/flash_linear_attention_npu_a5-*.whl`。

> 说明：`torch_custom/fla_npu/fla_npu/ops/ascendc/__init__.py` 与 `_stable.py` 是 Python 侧算子
> 入口（`npu_fused_gated_group_rmsnorm_fwd/bwd`、`npu_relu_square_fwd/bwd`、`npu_modulated_rmsnorm_*`、
> `npu_bnsd_pack/unpack` 等）；新增算子必须同步在 `csrc/src/stable_ops.cpp`、`csrc/src/stable_<op>.cpp`、
> `fla/ops/ascendc/.../op_host`、`op_kernel` 与 `scripts/check_packaged_wheel_api.py` 中登记，
> 否则 wheel API 校验会失败。

### 3.5 安装算子包

```bash
# 方式 A：构建脚本顺带安装
ops/ascendc/build_wheel.sh --install-to /home/zh/npu_probe/fla_native_vendor \
  --third-party /home/zh/npu_probe/fla_npu_native/third_party

# 方式 B：手动 pip --target 安装（--no-deps 不要拉 torch）
/root/miniconda3/envs/c00999747/bin/python -m pip install --no-deps --no-cache-dir \
  --target /home/zh/npu_probe/fla_native_vendor \
  ops/ascendc/fla_npu_native/dist/flash_linear_attention_npu_a5-*.whl
```

`--install-to` 目录就是运行时“算子包目录”，包含 `fla_npu/`（`opp/vendors/fla_npu_transformer`、
`libfla_npu_stable.so`、`ops/ascendc/_stable.py`）。

## 4. 执行方式（运行）

### 4.1 运行时环境

```bash
source /home/zh/cann/cann-9.3.0/set_env.sh                 # CANN 运行时
export PATH=/home/zh/npu215/bin:$PATH                       # 运行时 Python（torch 2.15 + torch_npu 2.15）
export PYTHONPATH=<repo>:<PKG_DIR>:${PYTHONPATH:-}          # repo=本仓库根；PKG_DIR=算子包安装目录
export ASCEND_CUSTOM_OPP_PATH=<PKG_DIR>/fla_npu/opp/vendors/fla_npu_transformer:${ASCEND_CUSTOM_OPP_PATH:-}
export ASCEND_RT_VISIBLE_DEVICES=0,1                       # 选卡
export HCCL_OP_EXPANSION_MODE=AIV HCCL_ALGO=ring TASK_QUEUE_ENABLE=1 MULTI_STREAM_MEMORY_REUSE=1
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
```

算子选择由 Python 集成层完成：`pithtrain/operators/dory2_opmem.py` 与 `dory2_fused.py` 在导入时
通过 `_ascendc_ops()` 取 `fla_npu.ops.ascendc` 的 `npu_*` 句柄；各融合路径有环境开关（默认 1，
包内缺算子或环境变量置 0 时自动回退到 PyTorch / 共享包路径）：
`DORY2_OPMEM_RMSNORM_KERNEL`、`DORY2_OPMEM_RELU2_KERNEL`、`DORY2_GDN_PACK_KERNEL`、
`DORY2_FUSED_LINEAR_GRAD`、`DORY2_MODULATED_RMSNORM_KERNEL`、`DORY2_GDN_LAYOUT=bnsd`。

### 4.2 运行 Dory2-4B 融合训练

```bash
# 便捷脚本：launch_fused.sh 使用 DORY2_FUSED_PKG_ROOT 作为算子包目录
export DORY2_FUSED_PKG_ROOT=/home/zh/npu_probe/fla_native_vendor   # 或 fla_native_full33
export DORY2_MODEL_DIR=/home/zh/dory2_work/hf/Dory2-4B-BF16
CARDS=0,1 NPROC_PER_NODE=2 DORY2_SEQ=4096 DORY2_STEPS=20 bash examples/pretrain_lm/dory2-4b-npu/launch_fused.sh

# 直接 torchrun：
torchrun --standalone --nproc-per-node=2 examples/pretrain_lm/dory2-4b-npu/script_fused.py
# （环境变量同上：DORY2_MODEL_DIR / DORY2_SEQ=4096 / DORY2_STEPS=20 / DORY2_GB=N / PYTHONPATH / ASCEND_CUSTOM_OPP_PATH）
```

`script_fused.py` 默认 `DORY2_HOST_SCRATCH=1`、`PITHTRAIN_GC_INTERVAL=4`、
`PITHTRAIN_FUSED_GRAD_CLIP=1`、`DORY2_OPMEM_RMSNORM=1`、`DORY2_OPMEM_CONV_PRE=0`；多卡用
`NPROC_PER_NODE=4|8`，`DORY2_GB` 与卡数一致。

### 4.3 Qwen3-30B-A3B NPU 路径

`examples/pretrain_lm/qwen3-30b-a3b-npu/launch_4card.sh`（4 卡）或 `launch.sh`。

## 5. 验证方式

| 层级 | 命令（仓库根目录，NPU 节点） | 通过判据 |
|---|---|---|
| 静态 | `python -m py_compile pithtrain/models/dory2.py pithtrain/operators/dory2_*.py`；`python -m pytest tests/test_import_layers.py -q` | 编译通过；2 passed |
| 算子级对拍（单卡） | `python tests/npu/tiny_dory2/test_fused_ops.py`（GDN/融合算子 parity）；`python tests/npu/tiny_dory2/ref_parity.py`；`python tests/npu/dory2_fused_full_parity.py`（全尺寸对拍） | 逐位一致或 bf16 舍入级；PASS |
| tiny 模型 parity | `python tests/npu/tiny_dory2/test_fused_model.py`；`python tests/npu/tiny_dory2/smoke.py`；`python tests/npu/tiny_dory2/checkpoint_smoke.py` | CPU 参考 vs NPU 融合路径一致（`DORY2 FUSED MODEL PARITY PASSED`） |
| 回退路径 | `python -m pytest tests/npu/test_fallbacks.py -q` | 无 NPU 自动 skip；NPU 上 PASS |
| tiny 分布式 | `torchrun --standalone --nproc-per-node=2 tests/npu/tiny_dory2/launch_fused.py` | 多卡 FSDP 冒烟通过 |
| 全模型稳态（2/4/8 卡） | 见 §4.2，`DORY2_STEPS=20` | 0 failure；2 卡中位 1.337 s / 73.68 GiB；4 卡 1.320 s / 67.70 GiB；8 卡 1.311 s / 64.72 GiB；loss 12.6736→9.524x |
| 数值门禁 | 算子级逐位/bf16 舍入级对拍；同卡配对 A/B（步时、峰值、loss、0 failure）；`tests/npu` 各用例 | 全过才合入 |

构建验证记录（2026-12-30）：

- vendored 快照与 fork 一致：**1581/1581 文件 sha256 一致**（完整子集清单除 git CRLF→LF 规范化的
  9 个文件外与 fork 逐文件相同）；tar sha256 `bf24203d…f028f`。
- **从本仓库 `ops/ascendc/` 的 vendored 树完整构建 33 算子 wheel**：`ops/ascendc/build_wheel.sh`
  （`--third-party /home/zh/npu_probe/fla_npu_native/third_party`）于 14:55:15–15:28:09 完成
  （约 33 分钟），产物 `flash_linear_attention_npu_a5-26.10.0+unknown-py3-none-manylinux_2_34_aarch64.whl`
  （25,448,424 字节，sha256 `bf4b80c777aa7651843347b0cbf741ee27224c19afb661001e6e477cf31155ff`；
  导出的树不含 git 元数据，版本后缀为 `+unknown`，属预期）。
- **安装与验证**：`pip install --no-deps --target /home/zh/npu_probe/vendor_ops_pkg <wheel>` 成功；
  `tests/npu/tiny_dory2/test_fused_ops.py` → **`DORY2 FUSED OPS PARITY PASSED`**（GDP、causal-conv、
  attention、RMSNorm 前反向；attention 段测试已同步为 BSND 布局输入）；以该包运行
  2 卡 20 步 `script_fused.py` → 中位 **1.3340 s**（均值 1.3378，1 步 1.401 外部抖动）、峰值
  **73.68 GiB**、**6,140 tok/s**、loss 12.6736→9.5249、**0 failure**，与已验证的 1.337 s/73.68 GiB
  一致（`/home/zh/npu_probe/vendor_run_n2.log`）。
- 构建过程中遇到并已修复/记录的问题：
  1) `cmake/third_party/build/modules/patch/*.patch` 被通用 `build/` 忽略规则与 tar 排除误伤，导致
     abseil patch 步骤失败 → 已加入 `.gitignore` 例外并补齐（提交 `4abf5b8`）。
  2) 在 `/tmp`（共享 1.2 T tmpfs）下构建时曾遇 `No space left on device`（同节点其他任务占满）→
     请在 `/home/zh/npu_probe/...` 等大盘目录下构建（`TMPDIR` 已指向树内 `tmp/`，日志中的报错出现在
     编译临时输出阶段）；`/` 磁盘尚余 ~900 GB。

## 6. 维护与更新

- **更新 vendored 源码**：在 fork 侧（或上游 `fla_npu_native`）提交/合并后，用同样方式重新导出
  `fla/ torch_custom/ scripts/ cmake/ common/ LICENSES/` 与根文件到 `ops/ascendc/fla_npu_native/`，
  并在 `ops/ascendc/README.md` 更新 HEAD/快照日期，再重新构建与验证。
- **新增算子**：同时修改 `op_host`、`op_kernel`、`CMakeLists.txt`、stable 适配层
  （`stable_ops.cpp` + `stable_<op>.cpp`）、`_stable.py`、`__init__.py` 与
  `scripts/check_packaged_wheel_api.py`；算子名加入 `build_wheel.sh` 的默认 `FLA_NPU_OPS` 列表。
- **不要提交**：`third_party/`、`build/`、`tmp/`、`dist/`、`output/`、`*.o`、`*.so`（`.gitignore` 已覆盖）。
- **注意例外**：`cmake/third_party/build/`（FetchContent patch 模块）是源码，已在 `.gitignore` 中
  单独 `!` 例外，请勿清理。
