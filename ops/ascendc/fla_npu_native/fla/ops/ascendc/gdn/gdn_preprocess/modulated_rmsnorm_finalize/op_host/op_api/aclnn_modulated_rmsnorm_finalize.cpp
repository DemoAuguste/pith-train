/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#include "op_common/log/log.h"
#include "aclnn_modulated_rmsnorm_finalize.h"
#include "modulated_rmsnorm_finalize.h"

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

static constexpr const char *OP_NAME = "aclnnModulatedRmsnormFinalize";

#ifdef __cplusplus
extern "C" {
#endif

namespace {
aclnnStatus ModulatedRmsnormFinalizeCheckParams(
    const aclTensor *du_partial,
    const aclTensor *db_partial,
    const aclTensor *weight,
    const aclTensor *gamma,
    int64_t logicalT,
    int64_t logicalD,
    const aclTensor *dw,
    const aclTensor *dgamma,
    const aclTensor *dbeta)
{
    CHECK_RET(du_partial != nullptr && db_partial != nullptr && weight != nullptr && gamma != nullptr &&
              dw != nullptr && dgamma != nullptr && dbeta != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_COND(du_partial->GetDataType() == DataType::DT_FLOAT && db_partial->GetDataType() == DataType::DT_FLOAT,
               ACLNN_ERR_PARAM_INVALID, "du_partial and db_partial must be float32.");
    CHECK_COND(weight->GetDataType() == DataType::DT_BF16 && gamma->GetDataType() == DataType::DT_BF16 &&
               dw->GetDataType() == DataType::DT_BF16 && dgamma->GetDataType() == DataType::DT_BF16 &&
               dbeta->GetDataType() == DataType::DT_BF16,
               ACLNN_ERR_PARAM_INVALID, "weight/gamma and outputs must be bfloat16.");
    CHECK_COND(logicalT > 0 && logicalD >= 64 && logicalD <= 4096 && logicalD % 64 == 0,
               ACLNN_ERR_PARAM_INVALID, "logical_t must be positive and logical_d in [64, 4096] multiple of 64.");
    CHECK_COND(du_partial->GetViewShape().GetDimNum() == 2 && db_partial->GetViewShape().GetDimNum() == 2,
               ACLNN_ERR_PARAM_INVALID, "du_partial and db_partial must be 2D [rows, D].");
    CHECK_COND(du_partial->GetViewShape().GetDim(1) == logicalD &&
               db_partial->GetViewShape().GetDim(1) == logicalD,
               ACLNN_ERR_PARAM_INVALID, "partials must have last dim logical_d.");
    CHECK_COND(weight->GetViewShape().GetDimNum() == 1 && weight->GetViewShape().GetDim(0) == logicalD &&
               gamma->GetViewShape().GetDimNum() == 1 && gamma->GetViewShape().GetDim(0) == logicalD &&
               dw->GetViewShape().GetDimNum() == 1 && dw->GetViewShape().GetDim(0) == logicalD &&
               dgamma->GetViewShape().GetDimNum() == 1 && dgamma->GetViewShape().GetDim(0) == logicalD &&
               dbeta->GetViewShape().GetDimNum() == 1 && dbeta->GetViewShape().GetDim(0) == logicalD,
               ACLNN_ERR_PARAM_INVALID, "weight/gamma and outputs must be 1D [D].");
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnModulatedRmsnormFinalizeGetWorkspaceSize(
    const aclTensor *du_partial,
    const aclTensor *db_partial,
    const aclTensor *weight,
    const aclTensor *gamma,
    int64_t logicalT,
    int64_t logicalD,
    const aclTensor *dw,
    const aclTensor *dgamma,
    const aclTensor *dbeta,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    if (workspaceSize == nullptr || executor == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "workspaceSize/executor");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    L2_DFX_PHASE_1(aclnnModulatedRmsnormFinalize,
                   DFX_IN(du_partial, db_partial, weight, gamma, logicalT, logicalD),
                   DFX_OUT(dw, dgamma, dbeta));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto executorPtr = uniqueExecutor.get();
    const aclnnStatus checkRet = ModulatedRmsnormFinalizeCheckParams(
        du_partial, db_partial, weight, gamma, logicalT, logicalD, dw, dgamma, dbeta);
    if (checkRet != ACLNN_SUCCESS) {
        return checkRet;
    }
    auto result = l0op::ModulatedRmsnormFinalize(
        du_partial, db_partial, weight, gamma, logicalT, logicalD, dw, dgamma, dbeta, executorPtr);
    if (result[0] == nullptr || result[1] == nullptr || result[2] == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "ModulatedRmsnormFinalize", "L0 execution failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnModulatedRmsnormFinalize(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                                           aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnModulatedRmsnormFinalize);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
