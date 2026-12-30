/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#include "relu_square_fwd_tiling.h"
#include <algorithm>
#include <register/op_impl_registry.h>
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr size_t ATTR_LOGICAL_T_IDX = 0;
constexpr size_t ATTR_LOGICAL_D_IDX = 1;
} // namespace

ge::graphStatus Tiling4ReluSquareFwd(gert::TilingContext *context)
{
    ReluSquareFwdTilingData tiling;
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t t = *attrs->GetAttrPointer<int64_t>(ATTR_LOGICAL_T_IDX);
    const int64_t d = *attrs->GetAttrPointer<int64_t>(ATTR_LOGICAL_D_IDX);
    if (t <= 0 || d <= 0 || (t * d) % 16 != 0) {
        return ge::GRAPH_FAILED;
    }
    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    const uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(t * d, coreNum));
    context->SetBlockDim(blockDim == 0 ? 1 : blockDim);
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize();
    tiling.set_t(t);
    tiling.set_d(d);
    tiling.set_usedCoreNum(blockDim == 0 ? 1 : blockDim);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4ReluSquareFwd(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ReluSquareFwd)
    .Tiling(Tiling4ReluSquareFwd)
    .TilingParse<ReluSquareFwdCompileInfo>(TilingPrepare4ReluSquareFwd);
} // namespace optiling
