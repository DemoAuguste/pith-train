/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */

#include "op_common/log/log.h"
#include "aclnn_fused_gated_group_rmsnorm_fwd.h"
#include "fused_gated_group_rmsnorm_fwd.h"

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

static constexpr const char *OP_NAME = "aclnnFusedGatedGroupRmsnormFwd";
static constexpr int64_t MAX_GROUP_DIM = 1024;
static constexpr int64_t MIN_GROUP_DIM = 64;

#ifdef __cplusplus
extern "C" {
#endif

namespace {
aclnnStatus FusedRmsFwdMakeContiguous(const aclTensor *&tensor, aclOpExecutor *executor)
{
    if (tensor == nullptr) {
        return ACLNN_SUCCESS;
    }
    tensor = l0op::Contiguous(tensor, executor);
    CHECK_RET(tensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

aclnnStatus FusedRmsFwdCheckParams(const aclTensor *x, const aclTensor *gate, const aclTensor *weight,
                        int64_t group, double eps, int64_t logicalT, int64_t logicalD, int64_t logicalNG,
                        const aclTensor *out, const aclTensor *rstd)
{
    CHECK_COND(x != nullptr && gate != nullptr && weight != nullptr && out != nullptr && rstd != nullptr,
               ACLNN_ERR_PARAM_NULLPTR, "x, gate, weight, out and rstd must not be null.");
    CHECK_COND(x->GetDataType() == DataType::DT_BF16 && gate->GetDataType() == DataType::DT_BF16 &&
                   weight->GetDataType() == DataType::DT_BF16 && out->GetDataType() == DataType::DT_BF16,
               ACLNN_ERR_PARAM_INVALID, "x, gate, weight and out must be bfloat16.");
    CHECK_COND(rstd->GetDataType() == DataType::DT_FLOAT, ACLNN_ERR_PARAM_INVALID, "rstd must be float32.");
    CHECK_COND(group >= MIN_GROUP_DIM && group <= MAX_GROUP_DIM && group % 64 == 0,
               ACLNN_ERR_PARAM_INVALID, "group must be a multiple of 64 in [64, 1024].");
    CHECK_COND(eps > 0.0, ACLNN_ERR_PARAM_INVALID, "eps must be positive.");

    const auto &xShape = x->GetViewShape();
    CHECK_COND(xShape.GetDimNum() == 2, ACLNN_ERR_PARAM_INVALID, "x must be rank 2 [T, D].");
    const int64_t t = xShape.GetDim(0);
    const int64_t d = xShape.GetDim(1);
    CHECK_COND(t > 0 && d > 0 && d % group == 0, ACLNN_ERR_PARAM_INVALID, "invalid x shape or D % group != 0.");
    CHECK_COND(logicalT == t && logicalD == d && logicalNG == d / group,
               ACLNN_ERR_PARAM_INVALID, "logical attrs must match x shape and group.");
    const auto &gShape = gate->GetViewShape();
    CHECK_COND(gShape.GetDimNum() == 2 && gShape.GetDim(0) == t && gShape.GetDim(1) == d,
               ACLNN_ERR_PARAM_INVALID, "gate shape must match x.");
    const auto &wShape = weight->GetViewShape();
    CHECK_COND(wShape.GetDimNum() == 1 && wShape.GetDim(0) == d,
               ACLNN_ERR_PARAM_INVALID, "weight must be rank 1 [D].");
    const auto &oShape = out->GetViewShape();
    CHECK_COND(oShape.GetDimNum() == 2 && oShape.GetDim(0) == t && oShape.GetDim(1) == d,
               ACLNN_ERR_PARAM_INVALID, "out shape must match x.");
    const auto &rShape = rstd->GetViewShape();
    CHECK_COND(rShape.GetDimNum() == 1 && rShape.GetDim(0) == t * (d / group),
               ACLNN_ERR_PARAM_INVALID, "rstd must be rank 1 [T * NG].");
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnFusedGatedGroupRmsnormFwdGetWorkspaceSize(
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
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    if (workspaceSize == nullptr || executor == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "workspaceSize/executor");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    L2_DFX_PHASE_1(
        aclnnFusedGatedGroupRmsnormFwd,
        DFX_IN(x, gate, weight, group, eps, logicalT, logicalD, logicalNG),
        DFX_OUT(out, rstd));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto executorPtr = uniqueExecutor.get();

    const aclnnStatus checkRet = FusedRmsFwdCheckParams(x, gate, weight, group, eps, logicalT, logicalD, logicalNG, out, rstd);
    if (checkRet != ACLNN_SUCCESS) {
        return checkRet;
    }
    if (FusedRmsFwdMakeContiguous(x, executorPtr) != ACLNN_SUCCESS ||
        FusedRmsFwdMakeContiguous(gate, executorPtr) != ACLNN_SUCCESS ||
        FusedRmsFwdMakeContiguous(weight, executorPtr) != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "inputs", "contiguous conversion failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }

    auto result = l0op::FusedGatedGroupRmsnormFwd(
        x, gate, weight, group, eps, logicalT, logicalD, logicalNG, out, rstd, executorPtr);
    if (result[0] == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "FusedGatedGroupRmsnormFwd", "L0 execution failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFusedGatedGroupRmsnormFwd(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFusedGatedGroupRmsnormFwd);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
