/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#include "op_common/log/log.h"
#include "relu_square_fwd.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ReluSquareFwd);

const std::array<const aclTensor *, 1> ReluSquareFwd(
    const aclTensor *x,
    int64_t logicalT,
    int64_t logicalD,
    const aclTensor *y,
    aclOpExecutor *executor)
{
    L0_DFX(ReluSquareFwd, x, logicalT, logicalD, y);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ReluSquareFwd,
        OP_INPUT(x),
        OP_OUTPUT(y),
        OP_ATTR(logicalT, logicalD));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "ReluSquareFwd", "Kernel Launch", "kernel launch failed");
        return {nullptr};
    }
    return {y};
}
} // namespace l0op
