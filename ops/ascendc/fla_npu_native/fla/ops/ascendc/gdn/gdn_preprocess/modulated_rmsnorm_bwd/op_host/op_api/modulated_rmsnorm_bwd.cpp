/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#include "op_common/log/log.h"
#include "modulated_rmsnorm_bwd.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ModulatedRmsnormBwd);

const std::array<const aclTensor *, 1> ModulatedRmsnormBwd(
    const aclTensor *x,
    const aclTensor *weight,
    const aclTensor *gamma,
    const aclTensor *doGm,
    const aclTensor *du_partial,
    const aclTensor *db_partial,
    int64_t logicalT,
    int64_t logicalD,
    double eps,
    const aclTensor *dx,
    aclOpExecutor *executor)
{
    L0_DFX(ModulatedRmsnormBwd, x, weight, gamma, doGm, du_partial, db_partial, logicalT, logicalD, eps, dx);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ModulatedRmsnormBwd,
        OP_INPUT(x, weight, gamma, doGm, du_partial, db_partial),
        OP_OUTPUT(dx),
        OP_ATTR(logicalT, logicalD, static_cast<float>(eps)));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "ModulatedRmsnormBwd", "Kernel Launch", "kernel launch failed");
        return {nullptr};
    }
    return {dx};
}
} // namespace l0op
