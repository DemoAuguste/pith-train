/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#include "modulated_rmsnorm_bwd_kernel.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void modulated_rmsnorm_bwd(
    GM_ADDR x, GM_ADDR weight, GM_ADDR gamma, GM_ADDR doGm, GM_ADDR duPartial, GM_ADDR dbPartial,
    GM_ADDR dx, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    ModulatedRmsnormBwd::Dispatch(x, weight, gamma, doGm, duPartial, dbPartial, dx, tilingData, &pipe);
}
