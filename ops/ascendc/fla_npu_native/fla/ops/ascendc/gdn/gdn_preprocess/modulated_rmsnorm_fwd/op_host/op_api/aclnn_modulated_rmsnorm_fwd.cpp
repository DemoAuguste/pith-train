/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#include "op_common/log/log.h"
#include "aclnn_modulated_rmsnorm_fwd.h"
#include "modulated_rmsnorm_fwd.h"

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

static constexpr const char *OP_NAME = "aclnnModulatedRmsnormFwd";

#ifdef __cplusplus
extern "C" {
#endif

namespace {
aclnnStatus ModulatedRmsnormFwdCheckParams(const aclTensor *x, const aclTensor *weight, const aclTensor *gamma,
                              const aclTensor *beta, int64_t logicalT, int64_t logicalD, double eps,
                              const aclTensor *out)
{
    CHECK_COND(x != nullptr && weight != nullptr && gamma != nullptr && beta != nullptr && out != nullptr,
               ACLNN_ERR_PARAM_NULLPTR, "x, weight, gamma, beta and out must not be null.");
    CHECK_COND(x->GetDataType() == DataType::DT_BF16 && weight->GetDataType() == DataType::DT_BF16 &&
                   gamma->GetDataType() == DataType::DT_BF16 && beta->GetDataType() == DataType::DT_BF16 &&
                   out->GetDataType() == DataType::DT_BF16,
               ACLNN_ERR_PARAM_INVALID, "all tensors must be bfloat16.");
    const auto &xShape = x->GetViewShape();
    CHECK_COND(xShape.GetDimNum() == 2, ACLNN_ERR_PARAM_INVALID, "x must be rank 2 [T, D].");
    const int64_t t = xShape.GetDim(0);
    const int64_t d = xShape.GetDim(1);
    CHECK_COND(t > 0 && d >= 64 && d <= 4096 && d % 64 == 0, ACLNN_ERR_PARAM_INVALID, "invalid x shape.");
    CHECK_COND(logicalT == t && logicalD == d, ACLNN_ERR_PARAM_INVALID, "logical attrs must match x shape.");
    CHECK_COND(eps > 0.0, ACLNN_ERR_PARAM_INVALID, "eps must be positive.");
    for (const aclTensor *v : {weight, gamma, beta}) {
        const auto &s = v->GetViewShape();
        CHECK_COND(s.GetDimNum() == 1 && s.GetDim(0) == d, ACLNN_ERR_PARAM_INVALID, "weight/gamma/beta must be [D].");
    }
    const auto &oShape = out->GetViewShape();
    CHECK_COND(oShape.GetDimNum() == 2 && oShape.GetDim(0) == t && oShape.GetDim(1) == d,
               ACLNN_ERR_PARAM_INVALID, "out shape must match x.");
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnModulatedRmsnormFwdGetWorkspaceSize(
    const aclTensor *x,
    const aclTensor *weight,
    const aclTensor *gamma,
    const aclTensor *beta,
    int64_t logicalT,
    int64_t logicalD,
    double eps,
    const aclTensor *out,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    if (workspaceSize == nullptr || executor == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "workspaceSize/executor");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    L2_DFX_PHASE_1(aclnnModulatedRmsnormFwd, DFX_IN(x, weight, gamma, beta, logicalT, logicalD, eps), DFX_OUT(out));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto executorPtr = uniqueExecutor.get();
    const aclnnStatus checkRet = ModulatedRmsnormFwdCheckParams(x, weight, gamma, beta, logicalT, logicalD, eps, out);
    if (checkRet != ACLNN_SUCCESS) {
        return checkRet;
    }
    x = l0op::Contiguous(x, executorPtr);
    CHECK_RET(x != nullptr, ACLNN_ERR_INNER_NULLPTR);
    weight = l0op::Contiguous(weight, executorPtr);
    CHECK_RET(weight != nullptr, ACLNN_ERR_INNER_NULLPTR);
    gamma = l0op::Contiguous(gamma, executorPtr);
    CHECK_RET(gamma != nullptr, ACLNN_ERR_INNER_NULLPTR);
    beta = l0op::Contiguous(beta, executorPtr);
    CHECK_RET(beta != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto result = l0op::ModulatedRmsnormFwd(x, weight, gamma, beta, logicalT, logicalD, eps, out, executorPtr);
    if (result[0] == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "ModulatedRmsnormFwd", "L0 execution failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnModulatedRmsnormFwd(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                        aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnModulatedRmsnormFwd);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
