/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */

#include "op_common/log/log.h"
#include "fused_gated_group_rmsnorm_bwd.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(FusedGatedGroupRmsnormBwd);

const std::array<const aclTensor *, 2> FusedGatedGroupRmsnormBwd(
    const aclTensor *x,
    const aclTensor *gate,
    const aclTensor *weight,
    const aclTensor *doGm,
    const aclTensor *rstd,
    const aclTensor *dwPartial,
    int64_t group,
    int64_t logicalT,
    int64_t logicalD,
    int64_t logicalNG,
    const aclTensor *dx,
    const aclTensor *dgate,
    aclOpExecutor *executor)
{
    L0_DFX(FusedGatedGroupRmsnormBwd, x, gate, weight, doGm, rstd, dwPartial,
           group, logicalT, logicalD, logicalNG, dx, dgate);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        FusedGatedGroupRmsnormBwd,
        OP_INPUT(x, gate, weight, doGm, rstd, dwPartial),
        OP_OUTPUT(dx, dgate),
        OP_ATTR(group, logicalT, logicalD, logicalNG));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "FusedGatedGroupRmsnormBwd", "Kernel Launch", "kernel launch failed");
        return {nullptr, nullptr};
    }
    return {dx, dgate};
}
} // namespace l0op
