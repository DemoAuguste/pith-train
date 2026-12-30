/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#include "modulated_rmsnorm_bwd_tiling.h"
#include <algorithm>
#include <register/op_impl_registry.h>
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr size_t ATTR_T = 0;
constexpr size_t ATTR_D = 1;
constexpr size_t ATTR_EPS = 2;
} // namespace

ge::graphStatus Tiling4ModulatedRmsnormBwd(gert::TilingContext *context)
{
    ModulatedRmsnormBwdTilingData tiling;
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t t = *attrs->GetAttrPointer<int64_t>(ATTR_T);
    const int64_t d = *attrs->GetAttrPointer<int64_t>(ATTR_D);
    const float eps = *attrs->GetAttrPointer<float>(ATTR_EPS);
    if (t <= 0 || d < 64 || d > 4096 || d % 64 != 0 || eps <= 0.0f) {
        return ge::GRAPH_FAILED;
    }
    const auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    const uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(t, coreNum));
    context->SetBlockDim(blockDim == 0 ? 1 : blockDim);
    size_t *workspace = context->GetWorkspaceSizes(1);
    workspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize();
    tiling.set_t(t);
    tiling.set_d(d);
    tiling.set_usedCoreNum(blockDim == 0 ? 1 : blockDim);
    tiling.set_eps(eps);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4ModulatedRmsnormBwd(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ModulatedRmsnormBwd)
    .Tiling(Tiling4ModulatedRmsnormBwd)
    .TilingParse<ModulatedRmsnormBwdCompileInfo>(TilingPrepare4ModulatedRmsnormBwd);
} // namespace optiling
