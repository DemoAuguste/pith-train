/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */

#include "op_common/log/log.h"
#include "fused_gated_group_rmsnorm_fwd.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(FusedGatedGroupRmsnormFwd);

const std::array<const aclTensor *, 2> FusedGatedGroupRmsnormFwd(
    const aclTensor *x,
    const aclTensor *gate,
    const aclTensor *weight,
    int64_t group,
    double eps,
    int64_t logicalT,
    int64_t logicalD,
    int64_t logicalNG,
    const aclTensor *out,
    const aclTensor *rstd,
    aclOpExecutor *executor)
{
    L0_DFX(FusedGatedGroupRmsnormFwd, x, gate, weight, group, eps, logicalT, logicalD, logicalNG, out, rstd);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        FusedGatedGroupRmsnormFwd,
        OP_INPUT(x, gate, weight),
        OP_OUTPUT(out, rstd),
        OP_ATTR(group, static_cast<float>(eps), logicalT, logicalD, logicalNG));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "FusedGatedGroupRmsnormFwd", "Kernel Launch", "kernel launch failed");
        return {nullptr, nullptr};
    }
    return {out, rstd};
}
} // namespace l0op
