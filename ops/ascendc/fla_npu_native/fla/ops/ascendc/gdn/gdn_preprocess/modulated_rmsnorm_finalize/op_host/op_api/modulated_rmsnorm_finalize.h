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
const std::array<const aclTensor *, 3> ModulatedRmsnormFinalize(
    const aclTensor *du_partial,
    const aclTensor *db_partial,
    const aclTensor *weight,
    const aclTensor *gamma,
    int64_t logicalT,
    int64_t logicalD,
    const aclTensor *dw,
    const aclTensor *dgamma,
    const aclTensor *dbeta,
    aclOpExecutor *executor);
} // namespace l0op
