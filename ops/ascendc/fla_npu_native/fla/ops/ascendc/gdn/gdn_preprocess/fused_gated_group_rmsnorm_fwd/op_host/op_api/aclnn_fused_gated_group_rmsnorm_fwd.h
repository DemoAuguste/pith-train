/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */

#ifndef OP_API_INC_ACLNN_FUSED_GATED_GROUP_RMSNORM_FWD_H
#define OP_API_INC_ACLNN_FUSED_GATED_GROUP_RMSNORM_FWD_H

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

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
    aclOpExecutor **executor);

aclnnStatus aclnnFusedGatedGroupRmsnormFwd(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
