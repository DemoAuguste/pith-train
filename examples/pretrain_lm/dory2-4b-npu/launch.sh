#!/bin/bash
# Dory2.0-4B deployment check on 4 idle Ascend A5 cards (dense FSDP2).
set -euo pipefail

export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-3,4,6,7}"
export DORY2_MODEL_DIR="${DORY2_MODEL_DIR:-/home/zh/dory2_work/hf/Dory2-4B-BF16}"
export DORY2_SEQ="${DORY2_SEQ:-16}"
export DORY2_STEPS="${DORY2_STEPS:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"

OUTPUT=logging/pretrain_lm/dory2-4b-npu.log
mkdir -p "$(dirname "$OUTPUT")"
exec > >(tee "$OUTPUT") 2>&1
torchrun --standalone --nproc-per-node="$NPROC_PER_NODE" examples/pretrain_lm/dory2-4b-npu/script.py
