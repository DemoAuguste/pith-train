/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#include "op_common/log/log.h"
#include "aclnn_bnsd_pack.h"
#include "bnsd_pack.h"

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

static constexpr const char *OP_NAME = "aclnnBnsdPack";

#ifdef __cplusplus
extern "C" {
#endif

namespace {
aclnnStatus BnsdPackCheckParams(const aclTensor *x, int64_t h, int64_t n_in, int64_t d,
                                int64_t target, int64_t n_out, int64_t row_offset,
                                int64_t row_stride, const aclTensor *y)
{
    CHECK_COND(x != nullptr && y != nullptr, ACLNN_ERR_PARAM_NULLPTR, "x and y must not be null.");
    CHECK_COND(x->GetDataType() == DataType::DT_BF16 && y->GetDataType() == DataType::DT_BF16,
               ACLNN_ERR_PARAM_INVALID, "x and y must be bfloat16.");
    CHECK_COND(h > 0 && n_in > 0 && d > 0 && target >= d && d % 16 == 0 && target % 16 == 0,
               ACLNN_ERR_PARAM_INVALID, "invalid pack geometry.");
    CHECK_COND(row_offset >= 0 && row_stride >= 1 &&
                   n_out == (n_in - 1) * row_stride + row_offset + 1 &&
                   (row_stride * target - d) % 16 == 0,
               ACLNN_ERR_PARAM_INVALID, "invalid row layout attrs.");
    const auto &xShape = x->GetViewShape();
    CHECK_COND(xShape.GetDimNum() == 4 && xShape.GetDim(0) == 1 && xShape.GetDim(1) == n_in &&
                   xShape.GetDim(2) == h && xShape.GetDim(3) == d,
               ACLNN_ERR_PARAM_INVALID, "x must be [1, N_in, H, D].");
    const auto &yShape = y->GetViewShape();
    CHECK_COND(yShape.GetDimNum() == 4 && yShape.GetDim(0) == 1 && yShape.GetDim(1) == h &&
                   yShape.GetDim(2) == n_out && yShape.GetDim(3) == target,
               ACLNN_ERR_PARAM_INVALID, "y must be [1, H, N_out, target].");
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnBnsdPackGetWorkspaceSize(
    const aclTensor *x, int64_t h, int64_t n_in, int64_t d, int64_t target, int64_t n_out,
    int64_t row_offset, int64_t row_stride, const aclTensor *y,
    uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (workspaceSize == nullptr || executor == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(OP_NAME, "workspaceSize/executor");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    L2_DFX_PHASE_1(aclnnBnsdPack,
                   DFX_IN(x, h, n_in, d, target, n_out, row_offset, row_stride), DFX_OUT(y));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto executorPtr = uniqueExecutor.get();
    const aclnnStatus checkRet = BnsdPackCheckParams(x, h, n_in, d, target, n_out, row_offset, row_stride, y);
    if (checkRet != ACLNN_SUCCESS) {
        return checkRet;
    }
    x = l0op::Contiguous(x, executorPtr);
    CHECK_RET(x != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto result = l0op::BnsdPack(x, h, n_in, d, target, n_out, row_offset, row_stride, y, executorPtr);
    if (result[0] == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(OP_NAME, "BnsdPack", "L0 execution failed");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnBnsdPack(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor,
                          aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnBnsdPack);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
