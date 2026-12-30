/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#include "op_common/log/log.h"
#include "bnsd_unpack.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(BnsdUnpack);

const std::array<const aclTensor *, 1> BnsdUnpack(
    const aclTensor *x,
    int64_t h,
    int64_t n,
    int64_t target,
    int64_t d_out,
    int64_t n_in,
    int64_t row_offset,
    int64_t row_stride,
    const aclTensor *y,
    aclOpExecutor *executor)
{
    L0_DFX(BnsdUnpack, x, h, n, target, d_out, n_in, row_offset, row_stride, y);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        BnsdUnpack,
        OP_INPUT(x),
        OP_OUTPUT(y),
        OP_ATTR(h, n, target, d_out, n_in, row_offset, row_stride));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "BnsdUnpack", "Kernel Launch", "kernel launch failed");
        return {nullptr};
    }
    return {y};
}
} // namespace l0op
