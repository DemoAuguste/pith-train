/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#include "op_common/log/log.h"
#include "aclnn_relu_square_bwd.h"
#include "relu_square_bwd.h"

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

static constexpr const char *OP_NAME = "aclnnReluSquareBwd";

#ifdef __cplusplus
extern "C" {
#endif

namespace {
aclnnStatus ReluSquareBwdCheckParams(const aclTensor *x, const aclTensor *dy,
                                     int64_t logicalT, int64_t logicalD, const aclTensor *dx)
{
    CHECK_COND(x != nullptr && dy != nullptr && dx != nullptr,
               ACLNN_ERR_PARAM_NULLPTR, "x, dy and dx must not be null.");
    CHECK_COND(x->GetDataType() == DataType::DT_BF16 && dy->GetDataType() == DataType::DT_BF16 &&
                   dx->GetDataType() == DataType::DT_BF16,
               ACLNN_ERR_PARAM_INVALID, "x, dy and dx must be bfloat16.");
    const auto &xShape = x->GetViewShape();
    CHECK_COND(xShape.GetDimNum() == 2, ACLNN_ERR_PARAM_INVALID, "x must be rank 2 [T, D].");
    const int64_t t = xShape.GetDim(0);
    const int64_t d = xShape.GetDim(1);
    CHECK_COND(t > 0 && d > 0 && (t * d) % 16 == 0, ACLNN_ERR_PARAM_INVALID, "invalid x shape.");
    CHECK_COND(logicalT == t && logicalD == d, ACLNN_ERR_PARAM_INVALID, "logical attrs must match x shape.");
    const auto &dyShape = dy->GetViewShape();
    CHECK_COND(dyShape.GetDimNum() == 2 && dyShape.GetDim(0) == t && dyShape.GetDim(1) == d,
               ACLNN_ERR_PARAM_INVALID, "dy shape must match x.");
    const auto &dxShape = dx->GetViewShape();
    CHECK_COND(dxShape.GetDimNum() == 2 && dxShape.GetDim(0) == t && dxShape.GetDim(1) == d,
               ACLNN_ERR_PARAM_INVALID, "dx shape must match x.");
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnReluSquareBwdGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *dy,
    int64_t logicalT,
    int64_t logicalD,
    const aclTensor *dx,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    if (workspaceSize == nullptr || executor == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "workspaceSize/executor");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    L2_DFX_PHASE_1(aclnnReluSquareBwd, DFX_IN(x, dy, logicalT, logicalD), DFX_OUT(dx));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto executorPtr = uniqueExecutor.get();
    const aclnnStatus checkRet = ReluSquareBwdCheckParams(x, dy, logicalT, logicalD, dx);
    if (checkRet != ACLNN_SUCCESS) {
        return checkRet;
    }
    x = l0op::Contiguous(x, executorPtr);
    CHECK_RET(x != nullptr, ACLNN_ERR_INNER_NULLPTR);
    dy = l0op::Contiguous(dy, executorPtr);
    CHECK_RET(dy != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto result = l0op::ReluSquareBwd(x, dy, logicalT, logicalD, dx, executorPtr);
    if (result[0] == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "ReluSquareBwd", "L0 execution failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnReluSquareBwd(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnReluSquareBwd);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
