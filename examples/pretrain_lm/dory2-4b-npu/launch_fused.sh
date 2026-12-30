#!/bin/bash
# Dory2.0-4B fused AscendC recipe on two Ascend 950DT cards, matching the
# FSDPTurbo Dory2 comparison point. Source the CANN environment before running.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
FUSED_PKG_ROOT="${DORY2_FUSED_PKG_ROOT:-/home/zh/pith_dory2_fused}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_ROOT:$FUSED_PKG_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_CUSTOM_OPP_PATH="$FUSED_PKG_ROOT/fla_npu/opp/vendors/fla_npu_transformer:${ASCEND_CUSTOM_OPP_PATH:-}"
export ASCEND_RT_VISIBLE_DEVICES="${CARDS:-0,1}"
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
export HCCL_ALGO="${HCCL_ALGO:-ring}"
export TASK_QUEUE_ENABLE=1
export MULTI_STREAM_MEMORY_REUSE=1
export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"
export DORY2_MODEL_DIR="${DORY2_MODEL_DIR:-/home/zh/dory2_work/hf/Dory2-4B-BF16}"
export DORY2_SEQ="${DORY2_SEQ:-4096}"
export DORY2_STEPS="${DORY2_STEPS:-8}"
export DORY2_GB="${DORY2_GB:-2}"
export DORY2_REDUCE_DTYPE="${DORY2_REDUCE_DTYPE:-bf16}"
export DORY2_HOST_SCRATCH="${DORY2_HOST_SCRATCH:-1}"
export PITHTRAIN_GC_INTERVAL="${PITHTRAIN_GC_INTERVAL:-4}"
export PITHTRAIN_FUSED_GRAD_CLIP="${PITHTRAIN_FUSED_GRAD_CLIP:-1}"
export DORY2_OPMEM_RMSNORM="${DORY2_OPMEM_RMSNORM:-1}"
export DORY2_OPMEM_CONV_PRE="${DORY2_OPMEM_CONV_PRE:-0}"
if [ "$DORY2_OPMEM_RMSNORM" = "0" ]; then
  export DORY2_RECOMPUTE_LAYERS="${DORY2_RECOMPUTE_LAYERS:-32,35,37}"
else
  export DORY2_RECOMPUTE_LAYERS="${DORY2_RECOMPUTE_LAYERS:-}"
fi
NPROC_PER_NODE="${NPROC_PER_NODE:-2}"

OUTPUT="logging/pretrain_lm/dory2-4b-npu-fused.log"
mkdir -p "$(dirname "$OUTPUT")"
exec > >(tee "$OUTPUT") 2>&1
cd "$REPO_ROOT"
torchrun --standalone --nproc-per-node="$NPROC_PER_NODE" examples/pretrain_lm/dory2-4b-npu/script_fused.py
