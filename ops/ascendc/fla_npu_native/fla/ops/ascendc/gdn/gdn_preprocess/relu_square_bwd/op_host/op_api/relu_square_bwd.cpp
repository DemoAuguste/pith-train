/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#include "op_common/log/log.h"
#include "relu_square_bwd.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ReluSquareBwd);

const std::array<const aclTensor *, 1> ReluSquareBwd(
    const aclTensor *x,
    const aclTensor *dy,
    int64_t logicalT,
    int64_t logicalD,
    const aclTensor *dx,
    aclOpExecutor *executor)
{
    L0_DFX(ReluSquareBwd, x, dy, logicalT, logicalD, dx);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ReluSquareBwd,
        OP_INPUT(x, dy),
        OP_OUTPUT(dx),
        OP_ATTR(logicalT, logicalD));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "ReluSquareBwd", "Kernel Launch", "kernel launch failed");
        return {nullptr};
    }
    return {dx};
}
} // namespace l0op
