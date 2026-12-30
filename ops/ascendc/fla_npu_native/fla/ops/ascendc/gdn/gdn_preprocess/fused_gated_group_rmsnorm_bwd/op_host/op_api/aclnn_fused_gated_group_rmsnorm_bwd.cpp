/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */

#include "op_common/log/log.h"
#include "aclnn_fused_gated_group_rmsnorm_bwd.h"
#include "fused_gated_group_rmsnorm_bwd.h"

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

static constexpr const char *OP_NAME = "aclnnFusedGatedGroupRmsnormBwd";
static constexpr int64_t MAX_GROUP_DIM = 1024;
static constexpr int64_t MIN_GROUP_DIM = 64;

#ifdef __cplusplus
extern "C" {
#endif

namespace {
aclnnStatus FusedRmsBwdMakeContiguous(const aclTensor *&tensor, aclOpExecutor *executor)
{
    if (tensor == nullptr) {
        return ACLNN_SUCCESS;
    }
    tensor = l0op::Contiguous(tensor, executor);
    CHECK_RET(tensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

aclnnStatus FusedRmsBwdCheckParams(const aclTensor *x, const aclTensor *gate, const aclTensor *weight,
                        const aclTensor *doGm, const aclTensor *rstd, const aclTensor *dwPartial,
                        int64_t group, int64_t logicalT, int64_t logicalD, int64_t logicalNG,
                        const aclTensor *dx, const aclTensor *dgate)
{
    CHECK_COND(x != nullptr && gate != nullptr && weight != nullptr && doGm != nullptr &&
                   rstd != nullptr && dwPartial != nullptr && dx != nullptr && dgate != nullptr,
               ACLNN_ERR_PARAM_NULLPTR, "inputs and outputs must not be null.");
    CHECK_COND(x->GetDataType() == DataType::DT_BF16 && gate->GetDataType() == DataType::DT_BF16 &&
                   weight->GetDataType() == DataType::DT_BF16 && doGm->GetDataType() == DataType::DT_BF16 &&
                   dx->GetDataType() == DataType::DT_BF16 && dgate->GetDataType() == DataType::DT_BF16,
               ACLNN_ERR_PARAM_INVALID, "x, gate, weight, do, dx and dgate must be bfloat16.");
    CHECK_COND(rstd->GetDataType() == DataType::DT_FLOAT && dwPartial->GetDataType() == DataType::DT_FLOAT,
               ACLNN_ERR_PARAM_INVALID, "rstd and dw_partial must be float32.");
    CHECK_COND(group >= MIN_GROUP_DIM && group <= MAX_GROUP_DIM && group % 8 == 0,
               ACLNN_ERR_PARAM_INVALID, "group must be a multiple of 8 in [64, 1024].");

    const auto &xShape = x->GetViewShape();
    CHECK_COND(xShape.GetDimNum() == 2, ACLNN_ERR_PARAM_INVALID, "x must be rank 2 [T, D].");
    const int64_t t = xShape.GetDim(0);
    const int64_t d = xShape.GetDim(1);
    const int64_t ng = d / group;
    CHECK_COND(t > 0 && d > 0 && d % group == 0 && ng % 8 == 0 && ng <= 64,
               ACLNN_ERR_PARAM_INVALID, "invalid x shape/group geometry.");
    CHECK_COND(logicalT == t && logicalD == d && logicalNG == ng,
               ACLNN_ERR_PARAM_INVALID, "logical attrs must match x shape and group.");
    const auto &gShape = gate->GetViewShape();
    const auto &doShape = doGm->GetViewShape();
    const auto &oShape = dx->GetViewShape();
    const auto &dgShape = dgate->GetViewShape();
    CHECK_COND(gShape.GetDimNum() == 2 && gShape.GetDim(0) == t && gShape.GetDim(1) == d &&
                   doShape.GetDimNum() == 2 && doShape.GetDim(0) == t && doShape.GetDim(1) == d &&
                   oShape.GetDimNum() == 2 && oShape.GetDim(0) == t && oShape.GetDim(1) == d &&
                   dgShape.GetDimNum() == 2 && dgShape.GetDim(0) == t && dgShape.GetDim(1) == d,
               ACLNN_ERR_PARAM_INVALID, "gate, do, dx and dgate shapes must match x.");
    const auto &wShape = weight->GetViewShape();
    CHECK_COND(wShape.GetDimNum() == 1 && wShape.GetDim(0) == d,
               ACLNN_ERR_PARAM_INVALID, "weight must be rank 1 [D].");
    const auto &rShape = rstd->GetViewShape();
    CHECK_COND(rShape.GetDimNum() == 1 && rShape.GetDim(0) == t * ng,
               ACLNN_ERR_PARAM_INVALID, "rstd must be rank 1 [T * NG].");
    const auto &pShape = dwPartial->GetViewShape();
    CHECK_COND(pShape.GetDimNum() == 2 && pShape.GetDim(0) == 64 && pShape.GetDim(1) == d,
               ACLNN_ERR_PARAM_INVALID, "dw_partial must be [64, D] float32.");
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnFusedGatedGroupRmsnormBwdGetWorkspaceSize(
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
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    if (workspaceSize == nullptr || executor == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "workspaceSize/executor");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    L2_DFX_PHASE_1(
        aclnnFusedGatedGroupRmsnormBwd,
        DFX_IN(x, gate, weight, doGm, rstd, dwPartial, group, logicalT, logicalD, logicalNG),
        DFX_OUT(dx, dgate));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto executorPtr = uniqueExecutor.get();

    const aclnnStatus checkRet = FusedRmsBwdCheckParams(
        x, gate, weight, doGm, rstd, dwPartial, group, logicalT, logicalD, logicalNG, dx, dgate);
    if (checkRet != ACLNN_SUCCESS) {
        return checkRet;
    }
    if (FusedRmsBwdMakeContiguous(x, executorPtr) != ACLNN_SUCCESS ||
        FusedRmsBwdMakeContiguous(gate, executorPtr) != ACLNN_SUCCESS ||
        FusedRmsBwdMakeContiguous(weight, executorPtr) != ACLNN_SUCCESS ||
        FusedRmsBwdMakeContiguous(doGm, executorPtr) != ACLNN_SUCCESS ||
        FusedRmsBwdMakeContiguous(rstd, executorPtr) != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "inputs", "contiguous conversion failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }

    auto result = l0op::FusedGatedGroupRmsnormBwd(
        x, gate, weight, doGm, rstd, dwPartial, group, logicalT, logicalD, logicalNG, dx, dgate, executorPtr);
    if (result[0] == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "FusedGatedGroupRmsnormBwd", "L0 execution failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFusedGatedGroupRmsnormBwd(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFusedGatedGroupRmsnormBwd);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
