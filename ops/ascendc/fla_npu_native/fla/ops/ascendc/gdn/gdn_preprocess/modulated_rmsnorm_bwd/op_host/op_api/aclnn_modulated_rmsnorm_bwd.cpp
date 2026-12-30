/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#include "op_common/log/log.h"
#include "aclnn_modulated_rmsnorm_bwd.h"
#include "modulated_rmsnorm_bwd.h"

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

static constexpr const char *OP_NAME = "aclnnModulatedRmsnormBwd";

#ifdef __cplusplus
extern "C" {
#endif

namespace {
aclnnStatus ModulatedRmsnormBwdCheckParams(const aclTensor *x, const aclTensor *weight, const aclTensor *gamma,
                              const aclTensor *doGm, const aclTensor *du_partial, const aclTensor *db_partial,
                              int64_t logicalT, int64_t logicalD, double eps, const aclTensor *dx)
{
    CHECK_COND(x != nullptr && weight != nullptr && gamma != nullptr && doGm != nullptr &&
                   du_partial != nullptr && db_partial != nullptr && dx != nullptr,
               ACLNN_ERR_PARAM_NULLPTR, "all tensors must not be null.");
    CHECK_COND(x->GetDataType() == DataType::DT_BF16 && weight->GetDataType() == DataType::DT_BF16 &&
                   gamma->GetDataType() == DataType::DT_BF16 && doGm->GetDataType() == DataType::DT_BF16 &&
                   dx->GetDataType() == DataType::DT_BF16,
               ACLNN_ERR_PARAM_INVALID, "x, weight, gamma, do and dx must be bfloat16.");
    CHECK_COND(du_partial->GetDataType() == DataType::DT_FLOAT && db_partial->GetDataType() == DataType::DT_FLOAT,
               ACLNN_ERR_PARAM_INVALID, "du_partial and db_partial must be float32.");
    const auto &xShape = x->GetViewShape();
    CHECK_COND(xShape.GetDimNum() == 2, ACLNN_ERR_PARAM_INVALID, "x must be rank 2 [T, D].");
    const int64_t t = xShape.GetDim(0);
    const int64_t d = xShape.GetDim(1);
    CHECK_COND(t > 0 && d >= 64 && d <= 4096 && d % 64 == 0, ACLNN_ERR_PARAM_INVALID, "invalid x shape.");
    CHECK_COND(logicalT == t && logicalD == d, ACLNN_ERR_PARAM_INVALID, "logical attrs must match x shape.");
    CHECK_COND(eps > 0.0, ACLNN_ERR_PARAM_INVALID, "eps must be positive.");
    for (const aclTensor *v : {weight, gamma}) {
        const auto &s = v->GetViewShape();
        CHECK_COND(s.GetDimNum() == 1 && s.GetDim(0) == d, ACLNN_ERR_PARAM_INVALID, "weight/gamma must be [D].");
    }
    const auto &dShape = doGm->GetViewShape();
    CHECK_COND(dShape.GetDimNum() == 2 && dShape.GetDim(0) == t && dShape.GetDim(1) == d,
               ACLNN_ERR_PARAM_INVALID, "do shape must match x.");
    for (const aclTensor *p : {du_partial, db_partial}) {
        const auto &s = p->GetViewShape();
        CHECK_COND(s.GetDimNum() == 2 && s.GetDim(0) == 64 && s.GetDim(1) == d,
                   ACLNN_ERR_PARAM_INVALID, "partial buffers must be [64, D] float32.");
    }
    const auto &oShape = dx->GetViewShape();
    CHECK_COND(oShape.GetDimNum() == 2 && oShape.GetDim(0) == t && oShape.GetDim(1) == d,
               ACLNN_ERR_PARAM_INVALID, "dx shape must match x.");
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnModulatedRmsnormBwdGetWorkspaceSize(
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
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    if (workspaceSize == nullptr || executor == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "workspaceSize/executor");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    L2_DFX_PHASE_1(aclnnModulatedRmsnormBwd, DFX_IN(x, weight, gamma, doGm, du_partial, db_partial, logicalT, logicalD, eps), DFX_OUT(dx));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto executorPtr = uniqueExecutor.get();
    const aclnnStatus checkRet = ModulatedRmsnormBwdCheckParams(x, weight, gamma, doGm, du_partial, db_partial, logicalT, logicalD, eps, dx);
    if (checkRet != ACLNN_SUCCESS) {
        return checkRet;
    }
    x = l0op::Contiguous(x, executorPtr);
    CHECK_RET(x != nullptr, ACLNN_ERR_INNER_NULLPTR);
    weight = l0op::Contiguous(weight, executorPtr);
    CHECK_RET(weight != nullptr, ACLNN_ERR_INNER_NULLPTR);
    gamma = l0op::Contiguous(gamma, executorPtr);
    CHECK_RET(gamma != nullptr, ACLNN_ERR_INNER_NULLPTR);
    doGm = l0op::Contiguous(doGm, executorPtr);
    CHECK_RET(doGm != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto result = l0op::ModulatedRmsnormBwd(x, weight, gamma, doGm, du_partial, db_partial, logicalT, logicalD, eps, dx, executorPtr);
    if (result[0] == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "ModulatedRmsnormBwd", "L0 execution failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnModulatedRmsnormBwd(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                        aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnModulatedRmsnormBwd);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
