/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#pragma once

#include "kernel_operator.h"

namespace ReluSquareFwd {
using namespace AscendC;

constexpr uint32_t CHUNK = 8192;

template <typename TilingData>
class Kernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const TilingData &td, TPipe *pipe)
    {
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x));
        y_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(y));
        n_ = static_cast<uint64_t>(td.t) * static_cast<uint64_t>(td.d);
        usedCoreNum_ = static_cast<uint64_t>(td.usedCoreNum);
        pipe_ = pipe;
        pipe_->InitBuffer(xBf_, CHUNK * sizeof(bfloat16_t));
        pipe_->InitBuffer(yBf_, CHUNK * sizeof(bfloat16_t));
        pipe_->InitBuffer(xF_, CHUNK * sizeof(float));
        evtM2V_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evtVM2_ = pipe_->AllocEventID<HardEvent::V_MTE2>();
        evtVM3_ = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evtM3M2_ = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
        SetFlag<HardEvent::V_MTE2>(evtVM2_);
        SetFlag<HardEvent::MTE3_MTE2>(evtM3M2_);
    }

    __aicore__ inline void Process()
    {
        const uint64_t coreIdx = static_cast<uint64_t>(GetBlockIdx());
        const uint64_t nChunks = (n_ + CHUNK - 1) / CHUNK;
        for (uint64_t c = coreIdx; c < nChunks; c += usedCoreNum_) {
            const uint64_t offset = c * CHUNK;
            const uint32_t len = static_cast<uint32_t>((n_ - offset) < CHUNK ? (n_ - offset) : CHUNK);
            LocalTensor<bfloat16_t> xBf = xBf_.Get<bfloat16_t>();
            LocalTensor<bfloat16_t> yBf = yBf_.Get<bfloat16_t>();
            LocalTensor<float> xF = xF_.Get<float>();
            WaitFlag<HardEvent::V_MTE2>(evtVM2_);
            WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2_);
            DataCopy(xBf, x_[offset], len);
            SetFlag<HardEvent::MTE2_V>(evtM2V_);
            WaitFlag<HardEvent::MTE2_V>(evtM2V_);
            Cast(xF, xBf, RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();
            Maxs(xF, xF, 0.0f, len);
            PipeBarrier<PIPE_V>();
            Mul(xF, xF, xF, len);
            PipeBarrier<PIPE_V>();
            Cast(yBf, xF, RoundMode::CAST_RINT, len);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE2>(evtVM2_);
            SetFlag<HardEvent::V_MTE3>(evtVM3_);
            WaitFlag<HardEvent::V_MTE3>(evtVM3_);
            DataCopy(y_[offset], yBf, len);
            SetFlag<HardEvent::MTE3_MTE2>(evtM3M2_);
        }
        WaitFlag<HardEvent::V_MTE2>(evtVM2_);
        WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2_);
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(evtM2V_);
        pipe_->ReleaseEventID<HardEvent::V_MTE2>(evtVM2_);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(evtVM3_);
        pipe_->ReleaseEventID<HardEvent::MTE3_MTE2>(evtM3M2_);
    }

private:
    GlobalTensor<bfloat16_t> x_;
    GlobalTensor<bfloat16_t> y_;
    TBuf<TPosition::VECCALC> xBf_;
    TBuf<TPosition::VECCALC> yBf_;
    TBuf<TPosition::VECCALC> xF_;
    TPipe *pipe_ = nullptr;
    uint64_t n_ = 0;
    uint64_t usedCoreNum_ = 1;
    int32_t evtM2V_ = 0;
    int32_t evtVM2_ = 0;
    int32_t evtVM3_ = 0;
    int32_t evtM3M2_ = 0;
};

template <typename TilingData>
__aicore__ inline void Dispatch(GM_ADDR x, GM_ADDR y, const TilingData &td, TPipe *pipe)
{
    Kernel<TilingData> kernel;
    kernel.Init(x, y, td, pipe);
    kernel.Process();
}
} // namespace ReluSquareFwd
