/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#include "register/op_def_registry.h"

namespace ops {
class BnsdUnpack : public OpDef {
public:
    explicit BnsdUnpack(const char *name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("y")
            .ParamType(REQUIRED)
            .DataTypeList({ge::DT_BF16})
            .FormatList({ge::FORMAT_ND});
        this->Attr("logical_h").AttrType(REQUIRED).Int(1);
        this->Attr("logical_n").AttrType(REQUIRED).Int(1);
        this->Attr("logical_target").AttrType(REQUIRED).Int(1);
        this->Attr("logical_d_out").AttrType(REQUIRED).Int(1);
        this->Attr("logical_n_in").AttrType(REQUIRED).Int(1);
        this->Attr("logical_row_offset").AttrType(REQUIRED).Int(1);
        this->Attr("logical_row_stride").AttrType(REQUIRED).Int(1);
        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("prebuildPattern.value", "Opaque")
            .ExtendCfgInfo("coreType.value", "AiCore")
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn");
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
        this->AICore().AddConfig("ascend950", aicoreConfig);
    }
};
OP_ADD(BnsdUnpack);
} // namespace ops
