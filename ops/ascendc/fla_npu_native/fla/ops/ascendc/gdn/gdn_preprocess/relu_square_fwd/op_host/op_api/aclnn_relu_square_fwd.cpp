/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#include "op_common/log/log.h"
#include "aclnn_relu_square_fwd.h"
#include "relu_square_fwd.h"

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

static constexpr const char *OP_NAME = "aclnnReluSquareFwd";

#ifdef __cplusplus
extern "C" {
#endif

namespace {
aclnnStatus ReluSquareFwdCheckParams(const aclTensor *x, int64_t logicalT, int64_t logicalD,
                                     const aclTensor *y)
{
    CHECK_COND(x != nullptr && y != nullptr, ACLNN_ERR_PARAM_NULLPTR, "x and y must not be null.");
    CHECK_COND(x->GetDataType() == DataType::DT_BF16 && y->GetDataType() == DataType::DT_BF16,
               ACLNN_ERR_PARAM_INVALID, "x and y must be bfloat16.");
    const auto &xShape = x->GetViewShape();
    CHECK_COND(xShape.GetDimNum() == 2, ACLNN_ERR_PARAM_INVALID, "x must be rank 2 [T, D].");
    const int64_t t = xShape.GetDim(0);
    const int64_t d = xShape.GetDim(1);
    CHECK_COND(t > 0 && d > 0 && (t * d) % 16 == 0, ACLNN_ERR_PARAM_INVALID, "invalid x shape.");
    CHECK_COND(logicalT == t && logicalD == d, ACLNN_ERR_PARAM_INVALID, "logical attrs must match x shape.");
    const auto &yShape = y->GetViewShape();
    CHECK_COND(yShape.GetDimNum() == 2 && yShape.GetDim(0) == t && yShape.GetDim(1) == d,
               ACLNN_ERR_PARAM_INVALID, "y shape must match x.");
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnReluSquareFwdGetWorkspaceSize(
    const aclTensor *x,
    int64_t logicalT,
    int64_t logicalD,
    const aclTensor *y,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    if (workspaceSize == nullptr || executor == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "workspaceSize/executor");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    L2_DFX_PHASE_1(aclnnReluSquareFwd, DFX_IN(x, logicalT, logicalD), DFX_OUT(y));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto executorPtr = uniqueExecutor.get();
    const aclnnStatus checkRet = ReluSquareFwdCheckParams(x, logicalT, logicalD, y);
    if (checkRet != ACLNN_SUCCESS) {
        return checkRet;
    }
    x = l0op::Contiguous(x, executorPtr);
    CHECK_RET(x != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto result = l0op::ReluSquareFwd(x, logicalT, logicalD, y, executorPtr);
    if (result[0] == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "ReluSquareFwd", "L0 execution failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnReluSquareFwd(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnReluSquareFwd);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
