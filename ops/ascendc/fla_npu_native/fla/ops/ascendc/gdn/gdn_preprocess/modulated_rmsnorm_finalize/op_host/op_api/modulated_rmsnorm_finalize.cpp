/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#include "op_common/log/log.h"
#include "modulated_rmsnorm_finalize.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ModulatedRmsnormFinalize);

const std::array<const aclTensor *, 3> ModulatedRmsnormFinalize(
    const aclTensor *du_partial,
    const aclTensor *db_partial,
    const aclTensor *weight,
    const aclTensor *gamma,
    int64_t logicalT,
    int64_t logicalD,
    const aclTensor *dw,
    const aclTensor *dgamma,
    const aclTensor *dbeta,
    aclOpExecutor *executor)
{
    L0_DFX(ModulatedRmsnormFinalize, du_partial, db_partial, weight, gamma, logicalT, logicalD, dw, dgamma, dbeta);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ModulatedRmsnormFinalize,
        OP_INPUT(du_partial, db_partial, weight, gamma),
        OP_OUTPUT(dw, dgamma, dbeta),
        OP_ATTR(logicalT, logicalD));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "ModulatedRmsnormFinalize", "Kernel Launch", "kernel launch failed");
        return {nullptr, nullptr, nullptr};
    }
    return {dw, dgamma, dbeta};
}
} // namespace l0op
