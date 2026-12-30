/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#pragma once

#include "kernel_operator.h"

namespace BnsdUnpack {
using namespace AscendC;

template <typename TilingData>
class Kernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const TilingData &td, TPipe *pipe)
    {
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x));
        y_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(y));
        h_ = static_cast<uint64_t>(td.h);
        n_ = static_cast<uint64_t>(td.n);
        target_ = static_cast<uint64_t>(td.target);
        dOut_ = static_cast<uint64_t>(td.d_out);
        nIn_ = static_cast<uint64_t>(td.n_in);
        rowOffset_ = static_cast<uint64_t>(td.row_offset);
        rowStride_ = static_cast<uint64_t>(td.row_stride);
        batch_ = static_cast<uint64_t>(td.batch);
        usedCoreNum_ = static_cast<uint64_t>(td.usedCoreNum);
        pipe_ = pipe;
        pipe_->InitBuffer(ub_, batch_ * dOut_ * sizeof(bfloat16_t));
        evtM2M3_ = pipe_->AllocEventID<HardEvent::MTE2_MTE3>();
        evtM3M2_ = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
        SetFlag<HardEvent::MTE3_MTE2>(evtM3M2_);
    }

    __aicore__ inline void Process()
    {
        const uint64_t coreIdx = static_cast<uint64_t>(GetBlockIdx());
        const uint64_t chunks = (nIn_ + batch_ - 1) / batch_;
        const uint64_t totalTasks = h_ * chunks;
        const uint16_t blockLen = static_cast<uint16_t>(dOut_ / 16);
        const uint16_t srcGap = static_cast<uint16_t>((rowStride_ * target_ - dOut_) / 16);
        const uint16_t dstGap = static_cast<uint16_t>((h_ * dOut_ - dOut_) / 16);
        LocalTensor<bfloat16_t> ub = ub_.Get<bfloat16_t>();
        for (uint64_t task = coreIdx; task < totalTasks; task += usedCoreNum_) {
            const uint64_t h = task / chunks;
            const uint64_t chunk = task % chunks;
            const uint64_t t0 = chunk * batch_;
            const uint32_t cnt = static_cast<uint32_t>((nIn_ - t0) < batch_ ? (nIn_ - t0) : batch_);
            const uint64_t srcOff = (h * n_ + rowOffset_ + t0 * rowStride_) * target_;
            const uint64_t dstOff = (t0 * h_ + h) * dOut_;
            WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2_);
            DataCopy(ub, x_[srcOff], DataCopyParams(static_cast<uint16_t>(cnt), blockLen, srcGap, 0));
            SetFlag<HardEvent::MTE2_MTE3>(evtM2M3_);
            WaitFlag<HardEvent::MTE2_MTE3>(evtM2M3_);
            DataCopy(y_[dstOff], ub, DataCopyParams(static_cast<uint16_t>(cnt), blockLen, 0, dstGap));
            SetFlag<HardEvent::MTE3_MTE2>(evtM3M2_);
        }
        WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2_);
        pipe_->ReleaseEventID<HardEvent::MTE2_MTE3>(evtM2M3_);
        pipe_->ReleaseEventID<HardEvent::MTE3_MTE2>(evtM3M2_);
    }

private:
    GlobalTensor<bfloat16_t> x_;
    GlobalTensor<bfloat16_t> y_;
    TBuf<TPosition::VECCALC> ub_;
    TPipe *pipe_ = nullptr;
    uint64_t h_ = 0;
    uint64_t n_ = 0;
    uint64_t target_ = 0;
    uint64_t dOut_ = 0;
    uint64_t nIn_ = 0;
    uint64_t rowOffset_ = 0;
    uint64_t rowStride_ = 1;
    uint64_t batch_ = 1;
    uint64_t usedCoreNum_ = 1;
    int32_t evtM2M3_ = 0;
    int32_t evtM3M2_ = 0;
};

template <typename TilingData>
__aicore__ inline void Dispatch(GM_ADDR x, GM_ADDR y, const TilingData &td, TPipe *pipe)
{
    Kernel<TilingData> kernel;
    kernel.Init(x, y, td, pipe);
    kernel.Process();
}
} // namespace BnsdUnpack
