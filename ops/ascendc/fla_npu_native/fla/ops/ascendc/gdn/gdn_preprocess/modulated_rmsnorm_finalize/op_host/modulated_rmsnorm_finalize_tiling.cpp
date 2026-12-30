/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#include "modulated_rmsnorm_finalize_tiling.h"
#include <algorithm>
#include <register/op_impl_registry.h>
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr size_t ATTR_T = 0;
constexpr size_t ATTR_D = 1;
constexpr int64_t MAX_ROWS = 64;
constexpr int64_t SLICE = 64;
} // namespace

ge::graphStatus Tiling4ModulatedRmsnormFinalize(gert::TilingContext *context)
{
    ModulatedRmsnormFinalizeTilingData tiling;
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t t = *attrs->GetAttrPointer<int64_t>(ATTR_T);
    const int64_t d = *attrs->GetAttrPointer<int64_t>(ATTR_D);
    if (t <= 0 || d < SLICE || d > 4096 || d % SLICE != 0) {
        return ge::GRAPH_FAILED;
    }
    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    const int64_t rows = std::min<int64_t>(t, static_cast<int64_t>(coreNum));
    if (rows <= 0 || rows > MAX_ROWS) {
        return ge::GRAPH_FAILED;
    }
    const int64_t slices = d / SLICE;
    const uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(slices, static_cast<int64_t>(coreNum)));
    context->SetBlockDim(blockDim == 0 ? 1 : blockDim);
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize();
    tiling.set_t(t);
    tiling.set_d(d);
    tiling.set_rows(rows);
    tiling.set_usedCoreNum(blockDim == 0 ? 1 : blockDim);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4ModulatedRmsnormFinalize(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ModulatedRmsnormFinalize)
    .Tiling(Tiling4ModulatedRmsnormFinalize)
    .TilingParse<ModulatedRmsnormFinalizeCompileInfo>(TilingPrepare4ModulatedRmsnormFinalize);
} // namespace optiling
