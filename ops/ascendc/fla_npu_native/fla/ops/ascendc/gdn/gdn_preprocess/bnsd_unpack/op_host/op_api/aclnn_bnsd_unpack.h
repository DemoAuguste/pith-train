/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#ifndef OP_API_INC_ACLNN_BNSD_UNPACK_H
#define OP_API_INC_ACLNN_BNSD_UNPACK_H

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnBnsdUnpackGetWorkspaceSize(
    const aclTensor *x,
    int64_t h,
    int64_t n,
    int64_t target,
    int64_t d_out,
    int64_t n_in,
    int64_t row_offset,
    int64_t row_stride,
    const aclTensor *y,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

aclnnStatus aclnnBnsdUnpack(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
