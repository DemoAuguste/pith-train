/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#include "modulated_rmsnorm_finalize_kernel.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void modulated_rmsnorm_finalize(
    GM_ADDR duPartial, GM_ADDR dbPartial, GM_ADDR weight, GM_ADDR gamma,
    GM_ADDR dw, GM_ADDR dgamma, GM_ADDR dbeta, GM_ADDR workspace, GM_ADDR tiling)
{
    (void)workspace;
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    ModulatedRmsnormFinalize::Dispatch(duPartial, dbPartial, weight, gamma, dw, dgamma, dbeta, tilingData, &pipe);
}
