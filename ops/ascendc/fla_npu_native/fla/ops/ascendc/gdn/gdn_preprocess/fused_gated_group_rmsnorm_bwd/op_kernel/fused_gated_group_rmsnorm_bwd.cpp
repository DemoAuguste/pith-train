/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */

#include "fused_gated_group_rmsnorm_bwd_kernel.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void fused_gated_group_rmsnorm_bwd(
    GM_ADDR x, GM_ADDR gate, GM_ADDR weight, GM_ADDR doGm, GM_ADDR rstd, GM_ADDR dwPartial,
    GM_ADDR dx, GM_ADDR dgate, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    FusedGatedGroupRmsnormBwd::Dispatch(x, gate, weight, doGm, rstd, dwPartial, dx, dgate, tilingData, &pipe);
}
