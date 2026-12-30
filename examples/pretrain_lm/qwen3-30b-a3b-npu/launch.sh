#!/bin/bash
# Smoke/benchmark Qwen3-30B-A3B on one 8-NPU Ascend A5 node.
# Usage: bash examples/pretrain_lm/qwen3-30b-a3b-npu/launch.sh
set -euo pipefail

export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
# AIV expansion avoids the AICPU page fault seen in FSDP's small all-gathers on A5/CANN 9.3.
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"

SCRIPT=examples/pretrain_lm/qwen3-30b-a3b-npu/script.py
OUTPUT=logging/pretrain_lm/qwen3-30b-a3b-npu.log
mkdir -p "$(dirname "$OUTPUT")"
exec > >(tee "$OUTPUT") 2>&1
torchrun --standalone --nproc-per-node="$NPROC_PER_NODE" "$SCRIPT"
