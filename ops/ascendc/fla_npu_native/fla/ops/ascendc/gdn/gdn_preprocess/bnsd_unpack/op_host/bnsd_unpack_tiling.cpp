/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#include "bnsd_unpack_tiling.h"
#include <algorithm>
#include <register/op_impl_registry.h>
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr size_t ATTR_H = 0;
constexpr size_t ATTR_N = 1;
constexpr size_t ATTR_TARGET = 2;
constexpr size_t ATTR_D_OUT = 3;
constexpr size_t ATTR_N_IN = 4;
constexpr size_t ATTR_ROW_OFFSET = 5;
constexpr size_t ATTR_ROW_STRIDE = 6;
constexpr int64_t MAX_BATCH = 1024;
constexpr int64_t UB_BYTES = 65536;
} // namespace

ge::graphStatus Tiling4BnsdUnpack(gert::TilingContext *context)
{
    BnsdUnpackTilingData tiling;
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t h = *attrs->GetAttrPointer<int64_t>(ATTR_H);
    const int64_t n = *attrs->GetAttrPointer<int64_t>(ATTR_N);
    const int64_t target = *attrs->GetAttrPointer<int64_t>(ATTR_TARGET);
    const int64_t d_out = *attrs->GetAttrPointer<int64_t>(ATTR_D_OUT);
    const int64_t n_in = *attrs->GetAttrPointer<int64_t>(ATTR_N_IN);
    const int64_t row_offset = *attrs->GetAttrPointer<int64_t>(ATTR_ROW_OFFSET);
    const int64_t row_stride = *attrs->GetAttrPointer<int64_t>(ATTR_ROW_STRIDE);
    if (h <= 0 || n <= 0 || target < d_out || d_out <= 0 || d_out % 16 != 0 || target % 16 != 0 ||
        row_offset < 0 || row_stride < 1 || n_in <= 0 ||
        row_offset + (n_in - 1) * row_stride >= n ||
        (row_stride * target - d_out) % 16 != 0) {
        return ge::GRAPH_FAILED;
    }
    int64_t batch = std::min<int64_t>(MAX_BATCH, n_in);
    const int64_t ub_batch = UB_BYTES / (d_out * 2);
    if (ub_batch > 0) {
        batch = std::min(batch, ub_batch);
    }
    if (batch < 1) {
        return ge::GRAPH_FAILED;
    }
    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    const int64_t chunks = (n_in + batch - 1) / batch;
    const int64_t totalTasks = h * chunks;
    const uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(totalTasks, coreNum));
    context->SetBlockDim(blockDim == 0 ? 1 : blockDim);
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize();
    tiling.set_h(h);
    tiling.set_n(n);
    tiling.set_target(target);
    tiling.set_d_out(d_out);
    tiling.set_n_in(n_in);
    tiling.set_row_offset(row_offset);
    tiling.set_row_stride(row_stride);
    tiling.set_batch(batch);
    tiling.set_usedCoreNum(blockDim == 0 ? 1 : blockDim);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4BnsdUnpack(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(BnsdUnpack)
    .Tiling(Tiling4BnsdUnpack)
    .TilingParse<BnsdUnpackCompileInfo>(TilingPrepare4BnsdUnpack);
} // namespace optiling
