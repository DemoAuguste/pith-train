#!/bin/bash
# Build the AscendC operator wheel from the vendored fla_npu_native tree.
#
# Usage (run on an Ascend node with CANN installed):
#   ops/ascendc/build_wheel.sh
#   ops/ascendc/build_wheel.sh --third-party /path/to/third_party_cache
#   ops/ascendc/build_wheel.sh --ops fused_gated_group_rmsnorm_fwd,relu_square_fwd
#   ops/ascendc/build_wheel.sh --install-to /path/to/npu_ops_pkg
#
# Environment overrides:
#   CANN_ENV        CANN set_env.sh (default /home/zh/cann/cann-9.3.0/set_env.sh)
#   PYTHON_BIN      build python (default /root/miniconda3/envs/c00999747/bin/python)
#   FLA_NPU_SOC     target SoC (default ascend950)
#   FLA_NPU_OPS     comma separated op list (default: the 33 Dory2 ops)
#   BUILD_ARGS      passed to build_wheel.py --build-args (default "-O3 -j8")
#   THIRD_PARTY_DIR optional existing CMake FetchContent cache (third_party/)
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TREE="${FLA_NPU_TREE:-$HERE/fla_npu_native}"
CANN_ENV="${CANN_ENV:-/home/zh/cann/cann-9.3.0/set_env.sh}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/c00999747/bin/python}"
FLA_NPU_SOC="${FLA_NPU_SOC:-ascend950}"
BUILD_ARGS="${BUILD_ARGS:--O3 -j8}"
FLA_NPU_OPS="${FLA_NPU_OPS:-modulated_rmsnorm_finalize,modulated_rmsnorm_fwd,modulated_rmsnorm_bwd,bnsd_pack,bnsd_unpack,relu_square_fwd,relu_square_bwd,chunk_gated_delta_rule_bwd,causal_conv1d,causal_conv1d_bwd,chunk_bwd_dqkwg,chunk_bwd_dv_local,chunk_fwd_h,chunk_fwd_o,chunk_gated_delta_rule_bwd_dhu,chunk_gated_delta_rule_bwd_finalize,chunk_gated_delta_rule_fwd,chunk_gated_delta_rule_fwd_h,chunk_gated_delta_rule_fwd_prepare,chunk_gdn_bwd_intra,chunk_local_cumsum,chunk_scaled_dot_kkt,fused_gated_group_rmsnorm_bwd,fused_gated_group_rmsnorm_fwd,merge_fwd_bwd_kernel,prepare_wy_repr_bwd,prepare_wy_repr_bwd_da,prepare_wy_repr_bwd_full,pre_process_bwd_kernel_merged,pre_process_fwd_kernel_merged,recompute_w_u_fwd,recurrent_gated_delta_rule,solve_tri}"
THIRD_PARTY_DIR="${THIRD_PARTY_DIR:-}"
INSTALL_TO=""
PIP_PYTHON="${PIP_PYTHON:-}"

while [ $# -gt 0 ]; do
  case "$1" in
    --ops) FLA_NPU_OPS="$2"; shift 2 ;;
    --soc) FLA_NPU_SOC="$2"; shift 2 ;;
    --third-party) THIRD_PARTY_DIR="$2"; shift 2 ;;
    --install-to) INSTALL_TO="$2"; shift 2 ;;
    --pip-python) PIP_PYTHON="$2"; shift 2 ;;
    --list-ops) echo "$FLA_NPU_OPS" | tr ',' '\n'; exit 0 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

echo "[build_wheel] tree=$TREE"
echo "[build_wheel] soc=$FLA_NPU_SOC  ops=$(echo "$FLA_NPU_OPS" | tr ',' '\n' | grep -c .)"
echo "[build_wheel] build_args=$BUILD_ARGS  start=$(date -Is)"

# 1) CANN environment (AscendC compiler / op packaging tools).
set +u
if [ -f "$CANN_ENV" ]; then
  # shellcheck disable=SC1090
  source "$CANN_ENV" >/dev/null 2>&1 || true
fi
set -u

# 2) Build-time switches (same set used for the verified full33 wheel).
export PATH="$(dirname "$PYTHON_BIN"):$PATH"
export FLA_NPU_DISABLE_PTH=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
unset ASCEND_CUSTOM_OPP_PATH FLA_NPU_OP_API_LIB FLA_NPU_OP_API_LIBS FLA_NPU_OPP_PATH
export FLA_NPU_SOC FLA_NPU_OPS
export FLA_NPU_BUILD_PROGRESS="${FLA_NPU_BUILD_PROGRESS:-0}"

# 3) Optional local third-party (CMake FetchContent) cache.
if [ -n "$THIRD_PARTY_DIR" ] && [ -d "$THIRD_PARTY_DIR" ] && [ ! -e "$TREE/third_party" ]; then
  ln -s "$(cd "$THIRD_PARTY_DIR" && pwd)" "$TREE/third_party"
  echo "[build_wheel] linked third_party -> $THIRD_PARTY_DIR"
fi

# 4) Scratch dirs inside the tree (already git-ignored).
export TMPDIR="$TREE/tmp"
export XDG_CACHE_HOME="$TREE/tmp/cache"
export PIP_CACHE_DIR="$TREE/tmp/pip"
export TORCH_EXTENSIONS_DIR="$TREE/tmp/torch"
export CCACHE_DIR="$TREE/tmp/ccache"
mkdir -p "$TMPDIR"

cd "$TREE"
"$PYTHON_BIN" -B scripts/build_wheel.py --no-progress --build-args="$BUILD_ARGS"

WHEEL="$(ls -t "$TREE"/dist/*.whl 2>/dev/null | head -1 || true)"
if [ -z "$WHEEL" ]; then
  echo "[build_wheel] no wheel produced under $TREE/dist" >&2
  exit 1
fi
echo "[build_wheel] built: $WHEEL"
echo "[build_wheel] done $(date -Is)"

# 5) Optional install (runtime package directory).
if [ -n "$INSTALL_TO" ]; then
  PIP_PY="${PIP_PYTHON:-$PYTHON_BIN}"
  mkdir -p "$INSTALL_TO"
  "$PIP_PY" -m pip install --no-deps --no-cache-dir --target "$INSTALL_TO" "$WHEEL"
  echo "[build_wheel] installed into $INSTALL_TO"
  echo "  export PYTHONPATH=$INSTALL_TO:\${PYTHONPATH:-}"
  echo "  export ASCEND_CUSTOM_OPP_PATH=$INSTALL_TO/fla_npu/opp/vendors/fla_npu_transformer:\${ASCEND_CUSTOM_OPP_PATH:-}"
fi
