/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#pragma once

#include <cstdint>
#include <register/tilingdata_base.h>

namespace optiling {

BEGIN_TILING_DATA_DEF(BnsdUnpackTilingData)
TILING_DATA_FIELD_DEF(int64_t, h);
TILING_DATA_FIELD_DEF(int64_t, n);
TILING_DATA_FIELD_DEF(int64_t, target);
TILING_DATA_FIELD_DEF(int64_t, d_out);
TILING_DATA_FIELD_DEF(int64_t, n_in);
TILING_DATA_FIELD_DEF(int64_t, row_offset);
TILING_DATA_FIELD_DEF(int64_t, row_stride);
TILING_DATA_FIELD_DEF(int64_t, batch);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(BnsdUnpack, BnsdUnpackTilingData)

struct BnsdUnpackCompileInfo {};
} // namespace optiling
