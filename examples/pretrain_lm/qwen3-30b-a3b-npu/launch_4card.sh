#!/bin/bash
# 4-NPU deployment check for Qwen3-30B-A3B (PP1 EP4, BF16, Muon).
# Use only fully idle cards; override ASCEND_RT_VISIBLE_DEVICES with four free card ids.
set -euo pipefail

export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-3,4,6,7}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"

SCRIPT=examples/pretrain_lm/qwen3-30b-a3b-npu/script_4card.py
OUTPUT=logging/pretrain_lm/qwen3-30b-a3b-npu-4card.log
mkdir -p "$(dirname "$OUTPUT")"
exec > >(tee "$OUTPUT") 2>&1
torchrun --standalone --nproc-per-node="$NPROC_PER_NODE" "$SCRIPT"
