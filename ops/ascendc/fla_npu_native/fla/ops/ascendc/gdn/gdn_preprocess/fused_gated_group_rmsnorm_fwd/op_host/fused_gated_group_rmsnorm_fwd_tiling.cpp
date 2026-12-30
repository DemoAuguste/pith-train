/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */

#include "fused_gated_group_rmsnorm_fwd_tiling.h"
#include <algorithm>
#include <register/op_impl_registry.h>
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
constexpr size_t ATTR_GROUP_IDX = 0;
constexpr size_t ATTR_EPS_IDX = 1;
constexpr size_t ATTR_LOGICAL_T_IDX = 2;
constexpr size_t ATTR_LOGICAL_D_IDX = 3;
constexpr size_t ATTR_LOGICAL_NG_IDX = 4;
constexpr int64_t MAX_GROUP_DIM = 1024;
constexpr int64_t MIN_GROUP_DIM = 64;
constexpr int64_t MAX_NG = 64;
constexpr int64_t MAX_D = 4096;
} // namespace

ge::graphStatus Tiling4FusedGatedGroupRmsnormFwd(gert::TilingContext *context)
{
    FusedGatedGroupRmsnormFwdTilingData tiling;
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t group = *attrs->GetAttrPointer<int64_t>(ATTR_GROUP_IDX);
    const float eps = *attrs->GetAttrPointer<float>(ATTR_EPS_IDX);
    const int64_t t = *attrs->GetAttrPointer<int64_t>(ATTR_LOGICAL_T_IDX);
    const int64_t d = *attrs->GetAttrPointer<int64_t>(ATTR_LOGICAL_D_IDX);
    const int64_t ng = *attrs->GetAttrPointer<int64_t>(ATTR_LOGICAL_NG_IDX);
    if (t <= 0 || d <= 0 || d > MAX_D || group < MIN_GROUP_DIM || group > MAX_GROUP_DIM ||
        group % 8 != 0 || d % group != 0 || ng != d / group || ng <= 0 || ng > MAX_NG || ng % 8 != 0) {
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
    tiling.set_group(group);
    tiling.set_ng(ng);
    tiling.set_usedCoreNum(blockDim == 0 ? 1 : blockDim);
    tiling.set_eps(eps);
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingPrepare4FusedGatedGroupRmsnormFwd(gert::TilingParseContext *context)
{
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(FusedGatedGroupRmsnormFwd)
    .Tiling(Tiling4FusedGatedGroupRmsnormFwd)
    .TilingParse<FusedGatedGroupRmsnormFwdCompileInfo>(TilingPrepare4FusedGatedGroupRmsnormFwd);

} // namespace optiling
