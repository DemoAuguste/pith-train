/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#pragma once

#include "kernel_operator.h"

namespace ModulatedRmsnormFwd {
using namespace AscendC;

// v2: two-stage row pipeline (load k+1 overlaps compute+store k), one V_S per row (no S_V).
template <typename TilingData>
class Kernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR gamma, GM_ADDR beta, GM_ADDR out,
                                const TilingData &td, TPipe *pipe)
    {
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x));
        w_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
        g_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gamma));
        b_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(beta));
        out_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(out));
        t_ = static_cast<uint64_t>(td.t);
        d_ = static_cast<uint64_t>(td.d);
        ng64_ = static_cast<uint32_t>(d_ / 64);
        eps_ = td.eps;
        usedCoreNum_ = static_cast<uint64_t>(td.usedCoreNum);
        pipe_ = pipe;
        const uint32_t bfBytes = static_cast<uint32_t>(d_ * sizeof(bfloat16_t));
        pipe_->InitBuffer(xBf0_, bfBytes);
        pipe_->InitBuffer(xBf1_, bfBytes);
        pipe_->InitBuffer(stageBf_, bfBytes);
        pipe_->InitBuffer(xF_, d_ * sizeof(float));
        pipe_->InitBuffer(tmpF_, d_ * sizeof(float));
        pipe_->InitBuffer(wF_, d_ * sizeof(float));
        pipe_->InitBuffer(gF_, d_ * sizeof(float));
        pipe_->InitBuffer(bF_, d_ * sizeof(float));
        pipe_->InitBuffer(uF_, d_ * sizeof(float));
        pipe_->InitBuffer(sums_, 64 * sizeof(float));
        pipe_->InitBuffer(red_, 64 * sizeof(float));
        evtInit_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evtInit2_ = pipe_->AllocEventID<HardEvent::V_MTE2>();
        evtM2V_[0] = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evtM2V_[1] = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evtVM3_[0] = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evtVM3_[1] = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evtM3M2_[0] = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
        evtM3M2_[1] = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
        evtVS_ = pipe_->AllocEventID<HardEvent::V_S>();
        Duplicate(sums_.Get<float>(), 0.0f, 64);
        Duplicate(red_.Get<float>(), 0.0f, 64);
        const uint32_t d = static_cast<uint32_t>(d_);
        LoadVector(wF_.Get<float>(), w_, d);
        LoadVector(gF_.Get<float>(), g_, d);
        LoadVector(bF_.Get<float>(), b_, d);
        Adds(tmpF_.Get<float>(), gF_.Get<float>(), 1.0f, d);
        PipeBarrier<PIPE_V>();
        Mul(uF_.Get<float>(), wF_.Get<float>(), tmpF_.Get<float>(), d);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::MTE3_MTE2>(evtM3M2_[0]);
        SetFlag<HardEvent::MTE3_MTE2>(evtM3M2_[1]);
    }

    __aicore__ inline void Process()
    {
        const uint64_t coreIdx = static_cast<uint64_t>(GetBlockIdx());
        const uint32_t d = static_cast<uint32_t>(d_);
        const float invD = 1.0f / static_cast<float>(d_);
        uint64_t n = 0;
        if (t_ > coreIdx) {
            n = (t_ - coreIdx + usedCoreNum_ - 1) / usedCoreNum_;
        }
        if (n == 0) {
            WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2_[0]);
            WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2_[1]);
            ReleaseEvents();
            return;
        }
        LocalTensor<float> xF = xF_.Get<float>();
        LocalTensor<float> tmpF = tmpF_.Get<float>();
        LocalTensor<float> bF = bF_.Get<float>();
        LocalTensor<float> uF = uF_.Get<float>();
        LocalTensor<float> sums = sums_.Get<float>();
        LocalTensor<float> red = red_.Get<float>();
        __ubuf__ float *redPtr = reinterpret_cast<__ubuf__ float *>(red.GetPhyAddr());
        uint32_t shape[2] = {ng64_, 64};
        // prologue: load the first row into stage 0
        {
            WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2_[0]);
            LocalTensor<bfloat16_t> xb = xBf0_.Get<bfloat16_t>();
            DataCopy(xb, x_[coreIdx * d_], d);
            SetFlag<HardEvent::MTE2_V>(evtM2V_[0]);
        }
        for (uint64_t k = 0; k < n; k++) {
            const uint32_t s = static_cast<uint32_t>(k & 1);
            const uint32_t s2 = s ^ 1;
            const uint64_t row = coreIdx + k * usedCoreNum_;
            if (k + 1 < n) {
                WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2_[s2]);
                const uint64_t rowNext = coreIdx + (k + 1) * usedCoreNum_;
                if (s2 == 0) {
                    LocalTensor<bfloat16_t> xb = xBf0_.Get<bfloat16_t>();
                    DataCopy(xb, x_[rowNext * d_], d);
                } else {
                    LocalTensor<bfloat16_t> xb = xBf1_.Get<bfloat16_t>();
                    DataCopy(xb, x_[rowNext * d_], d);
                }
                SetFlag<HardEvent::MTE2_V>(evtM2V_[s2]);
            }
            WaitFlag<HardEvent::MTE2_V>(evtM2V_[s]);
            LocalTensor<bfloat16_t> xb = (s == 0) ? xBf0_.Get<bfloat16_t>() : xBf1_.Get<bfloat16_t>();
            Cast(xF, xb, RoundMode::CAST_NONE, d);
            PipeBarrier<PIPE_V>();
            Mul(tmpF, xF, xF, d);
            PipeBarrier<PIPE_V>();
            ReduceSum<float, Pattern::Reduce::AR, true>(sums, tmpF, shape, true);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(red, sums, static_cast<int32_t>(ng64_), 1, 1, 1, 1);
            PipeBarrier<PIPE_V>();
            Muls(red, red, invD, 8);
            PipeBarrier<PIPE_V>();
            Adds(red, red, eps_, 8);
            PipeBarrier<PIPE_V>();
            Rsqrt(red, red, 8);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_S>(evtVS_);
            WaitFlag<HardEvent::V_S>(evtVS_);
            float rstd = redPtr[0];
            Muls(xF, xF, rstd, d);
            PipeBarrier<PIPE_V>();
            Mul(xF, xF, uF, d);
            PipeBarrier<PIPE_V>();
            Add(xF, xF, bF, d);
            PipeBarrier<PIPE_V>();
            Cast(xb, xF, RoundMode::CAST_RINT, d);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(evtVM3_[s]);
            WaitFlag<HardEvent::V_MTE3>(evtVM3_[s]);
            DataCopy(out_[row * d_], xb, d);
            SetFlag<HardEvent::MTE3_MTE2>(evtM3M2_[s]);
        }
        WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2_[0]);
        WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2_[1]);
        ReleaseEvents();
    }

private:
    __aicore__ inline void ReleaseEvents()
    {
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(evtInit_);
        pipe_->ReleaseEventID<HardEvent::V_MTE2>(evtInit2_);
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(evtM2V_[0]);
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(evtM2V_[1]);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(evtVM3_[0]);
        pipe_->ReleaseEventID<HardEvent::V_MTE3>(evtVM3_[1]);
        pipe_->ReleaseEventID<HardEvent::MTE3_MTE2>(evtM3M2_[0]);
        pipe_->ReleaseEventID<HardEvent::MTE3_MTE2>(evtM3M2_[1]);
        pipe_->ReleaseEventID<HardEvent::V_S>(evtVS_);
    }

    __aicore__ inline void LoadVector(LocalTensor<float> dst, GlobalTensor<bfloat16_t> src, uint32_t d)
    {
        LocalTensor<bfloat16_t> stage = stageBf_.Get<bfloat16_t>();
        DataCopy(stage, src[0], d);
        SetFlag<HardEvent::MTE2_V>(evtInit_);
        WaitFlag<HardEvent::MTE2_V>(evtInit_);
        Cast(dst, stage, RoundMode::CAST_NONE, d);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(evtInit2_);
        WaitFlag<HardEvent::V_MTE2>(evtInit2_);
    }

    GlobalTensor<bfloat16_t> x_;
    GlobalTensor<bfloat16_t> w_;
    GlobalTensor<bfloat16_t> g_;
    GlobalTensor<bfloat16_t> b_;
    GlobalTensor<bfloat16_t> out_;
    TBuf<TPosition::VECCALC> xBf0_;
    TBuf<TPosition::VECCALC> xBf1_;
    TBuf<TPosition::VECCALC> stageBf_;
    TBuf<TPosition::VECCALC> xF_;
    TBuf<TPosition::VECCALC> tmpF_;
    TBuf<TPosition::VECCALC> wF_;
    TBuf<TPosition::VECCALC> gF_;
    TBuf<TPosition::VECCALC> bF_;
    TBuf<TPosition::VECCALC> uF_;
    TBuf<TPosition::VECCALC> sums_;
    TBuf<TPosition::VECCALC> red_;
    TPipe *pipe_ = nullptr;
    uint64_t t_ = 0;
    uint64_t d_ = 0;
    uint32_t ng64_ = 0;
    float eps_ = 1e-5f;
    uint64_t usedCoreNum_ = 1;
    int32_t evtInit_ = 0;
    int32_t evtInit2_ = 0;
    int32_t evtM2V_[2] = {0, 0};
    int32_t evtVM3_[2] = {0, 0};
    int32_t evtM3M2_[2] = {0, 0};
    int32_t evtVS_ = 0;
};

template <typename TilingData>
__aicore__ inline void Dispatch(GM_ADDR x, GM_ADDR weight, GM_ADDR gamma, GM_ADDR beta, GM_ADDR out,
                                const TilingData &td, TPipe *pipe)
{
    Kernel<TilingData> kernel;
    kernel.Init(x, weight, gamma, beta, out, td, pipe);
    kernel.Process();
}
} // namespace ModulatedRmsnormFwd
