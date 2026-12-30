/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#include "op_common/log/log.h"
#include "modulated_rmsnorm_fwd.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ModulatedRmsnormFwd);

const std::array<const aclTensor *, 1> ModulatedRmsnormFwd(
    const aclTensor *x,
    const aclTensor *weight,
    const aclTensor *gamma,
    const aclTensor *beta,
    int64_t logicalT,
    int64_t logicalD,
    double eps,
    const aclTensor *out,
    aclOpExecutor *executor)
{
    L0_DFX(ModulatedRmsnormFwd, x, weight, gamma, beta, logicalT, logicalD, eps, out);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ModulatedRmsnormFwd,
        OP_INPUT(x, weight, gamma, beta),
        OP_OUTPUT(out),
        OP_ATTR(logicalT, logicalD, static_cast<float>(eps)));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "ModulatedRmsnormFwd", "Kernel Launch", "kernel launch failed");
        return {nullptr};
    }
    return {out};
}
} // namespace l0op
