/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#pragma once

#include "aclnn/aclnn_base.h"
#include <array>

namespace l0op {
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
    aclOpExecutor *executor);
} // namespace l0op
