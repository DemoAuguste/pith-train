/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#pragma once

#include "kernel_operator.h"

namespace ModulatedRmsnormBwd {
using namespace AscendC;

// v2: two-stage row pipeline (x+do loads overlap compute+dx store), one V_S per row (no S_V),
// both row sums computed before the single scalar read:
//   s1 = sum(x^2), s2 = sum(do*u*x), rstd = rsqrt(s1/D + eps), mean = rstd * s2/D
//   dx = rstd*(do*u) - x * rstd * rstd * mean
//   du += do * (x*rstd), db += do
template <typename TilingData>
class Kernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR gamma, GM_ADDR doGm,
                                GM_ADDR duPartial, GM_ADDR dbPartial, GM_ADDR dx,
                                const TilingData &td, TPipe *pipe)
    {
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x));
        w_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
        g_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gamma));
        do_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(doGm));
        duPartial_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(duPartial));
        dbPartial_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dbPartial));
        dx_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dx));
        t_ = static_cast<uint64_t>(td.t);
        d_ = static_cast<uint64_t>(td.d);
        ng64_ = static_cast<uint32_t>(d_ / 64);
        eps_ = td.eps;
        usedCoreNum_ = static_cast<uint64_t>(td.usedCoreNum);
        pipe_ = pipe;
        const uint32_t bfBytes = static_cast<uint32_t>(d_ * sizeof(bfloat16_t));
        pipe_->InitBuffer(xBf0_, bfBytes);
        pipe_->InitBuffer(xBf1_, bfBytes);
        pipe_->InitBuffer(doBf0_, bfBytes);
        pipe_->InitBuffer(doBf1_, bfBytes);
        pipe_->InitBuffer(stageBf_, bfBytes);
        pipe_->InitBuffer(xF_, d_ * sizeof(float));
        pipe_->InitBuffer(doF_, d_ * sizeof(float));
        pipe_->InitBuffer(tmpF_, d_ * sizeof(float));
        pipe_->InitBuffer(tmp2F_, d_ * sizeof(float));
        pipe_->InitBuffer(uF_, d_ * sizeof(float));
        pipe_->InitBuffer(duAccum_, d_ * sizeof(float));
        pipe_->InitBuffer(dbAccum_, d_ * sizeof(float));
        pipe_->InitBuffer(sums_, 64 * sizeof(float));
        pipe_->InitBuffer(sums2_, 64 * sizeof(float));
        pipe_->InitBuffer(redA_, 64 * sizeof(float));
        pipe_->InitBuffer(redB_, 64 * sizeof(float));
        evtInit_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evtInit2_ = pipe_->AllocEventID<HardEvent::V_MTE2>();
        evtM2V_[0] = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evtM2V_[1] = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evtVM3_[0] = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evtVM3_[1] = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evtM3M2_[0] = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
        evtM3M2_[1] = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
        evtVS_ = pipe_->AllocEventID<HardEvent::V_S>();
        Duplicate(duAccum_.Get<float>(), 0.0f, static_cast<int32_t>(d_));
        Duplicate(dbAccum_.Get<float>(), 0.0f, static_cast<int32_t>(d_));
        Duplicate(sums_.Get<float>(), 0.0f, 64);
        Duplicate(sums2_.Get<float>(), 0.0f, 64);
        Duplicate(redA_.Get<float>(), 0.0f, 64);
        Duplicate(redB_.Get<float>(), 0.0f, 64);
        const uint32_t d = static_cast<uint32_t>(d_);
        // u = weight * (1 + gamma); w/g staged in tmpF/tmp2F.
        LoadVector(tmpF_.Get<float>(), w_, d);
        LoadVector(tmp2F_.Get<float>(), g_, d);
        Adds(tmp2F_.Get<float>(), tmp2F_.Get<float>(), 1.0f, d);
        PipeBarrier<PIPE_V>();
        Mul(uF_.Get<float>(), tmpF_.Get<float>(), tmp2F_.Get<float>(), d);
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
        LocalTensor<float> xF = xF_.Get<float>();
        LocalTensor<float> doF = doF_.Get<float>();
        LocalTensor<float> tmpF = tmpF_.Get<float>();
        LocalTensor<float> tmp2F = tmp2F_.Get<float>();
        LocalTensor<float> uF = uF_.Get<float>();
        LocalTensor<float> duAccum = duAccum_.Get<float>();
        LocalTensor<float> dbAccum = dbAccum_.Get<float>();
        LocalTensor<float> sums = sums_.Get<float>();
        LocalTensor<float> sums2 = sums2_.Get<float>();
        LocalTensor<float> redA = redA_.Get<float>();
        LocalTensor<float> redB = redB_.Get<float>();
        __ubuf__ float *redAPtr = reinterpret_cast<__ubuf__ float *>(redA.GetPhyAddr());
        __ubuf__ float *redBPtr = reinterpret_cast<__ubuf__ float *>(redB.GetPhyAddr());
        uint32_t shape[2] = {ng64_, 64};
        if (n > 0) {
            // prologue: load the first row into stage 0
            {
                WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2_[0]);
                LocalTensor<bfloat16_t> xb = xBf0_.Get<bfloat16_t>();
                LocalTensor<bfloat16_t> db = doBf0_.Get<bfloat16_t>();
                DataCopy(xb, x_[coreIdx * d_], d);
                DataCopy(db, do_[coreIdx * d_], d);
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
                        LocalTensor<bfloat16_t> db = doBf0_.Get<bfloat16_t>();
                        DataCopy(xb, x_[rowNext * d_], d);
                        DataCopy(db, do_[rowNext * d_], d);
                    } else {
                        LocalTensor<bfloat16_t> xb = xBf1_.Get<bfloat16_t>();
                        LocalTensor<bfloat16_t> db = doBf1_.Get<bfloat16_t>();
                        DataCopy(xb, x_[rowNext * d_], d);
                        DataCopy(db, do_[rowNext * d_], d);
                    }
                    SetFlag<HardEvent::MTE2_V>(evtM2V_[s2]);
                }
                WaitFlag<HardEvent::MTE2_V>(evtM2V_[s]);
                LocalTensor<bfloat16_t> xb = (s == 0) ? xBf0_.Get<bfloat16_t>() : xBf1_.Get<bfloat16_t>();
                LocalTensor<bfloat16_t> db = (s == 0) ? doBf0_.Get<bfloat16_t>() : doBf1_.Get<bfloat16_t>();
                Cast(xF, xb, RoundMode::CAST_NONE, d);
                Cast(doF, db, RoundMode::CAST_NONE, d);
                PipeBarrier<PIPE_V>();
                // s1 = sum(x^2)
                Mul(tmp2F, xF, xF, d);
                PipeBarrier<PIPE_V>();
                ReduceSum<float, Pattern::Reduce::AR, true>(sums, tmp2F, shape, true);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(redA, sums, static_cast<int32_t>(ng64_), 1, 1, 1, 1);
                PipeBarrier<PIPE_V>();
                // s2 = sum(do * u * x)
                Mul(tmpF, doF, uF, d);
                PipeBarrier<PIPE_V>();
                Mul(tmpF, tmpF, xF, d);
                PipeBarrier<PIPE_V>();
                ReduceSum<float, Pattern::Reduce::AR, true>(sums2, tmpF, shape, true);
                PipeBarrier<PIPE_V>();
                WholeReduceSum(redB, sums2, static_cast<int32_t>(ng64_), 1, 1, 1, 1);
                PipeBarrier<PIPE_V>();
                Muls(redA, redA, invD, 8);
                Adds(redA, redA, eps_, 8);
                Rsqrt(redA, redA, 8);
                Muls(redB, redB, invD, 8);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_S>(evtVS_);
                WaitFlag<HardEvent::V_S>(evtVS_);
                const float rstd = redAPtr[0];
                const float mean = rstd * redBPtr[0];
                const float c = rstd * rstd * mean;
                // dx = rstd*(do*u) - c*x
                Mul(tmpF, doF, uF, d);
                PipeBarrier<PIPE_V>();
                Muls(tmpF, tmpF, rstd, d);
                PipeBarrier<PIPE_V>();
                Muls(tmp2F, xF, c, d);
                PipeBarrier<PIPE_V>();
                Sub(tmpF, tmpF, tmp2F, d);
                PipeBarrier<PIPE_V>();
                Cast(xb, tmpF, RoundMode::CAST_RINT, d);
                PipeBarrier<PIPE_V>();
                // du += do * (x*rstd); db += do
                Muls(tmp2F, xF, rstd, d);
                PipeBarrier<PIPE_V>();
                Mul(tmpF, doF, tmp2F, d);
                PipeBarrier<PIPE_V>();
                Add(duAccum, duAccum, tmpF, d);
                PipeBarrier<PIPE_V>();
                Add(dbAccum, dbAccum, doF, d);
                PipeBarrier<PIPE_V>();
                SetFlag<HardEvent::V_MTE3>(evtVM3_[s]);
                WaitFlag<HardEvent::V_MTE3>(evtVM3_[s]);
                DataCopy(dx_[row * d_], xb, d);
                SetFlag<HardEvent::MTE3_MTE2>(evtM3M2_[s]);
            }
        }
        // write this core's partial accumulators (zeros when the core had no rows)
        SetFlag<HardEvent::V_MTE3>(evtVM3_[0]);
        WaitFlag<HardEvent::V_MTE3>(evtVM3_[0]);
        DataCopy(duPartial_[coreIdx * d_], duAccum, d);
        DataCopy(dbPartial_[coreIdx * d_], dbAccum, d);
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
    GlobalTensor<bfloat16_t> do_;
    GlobalTensor<float> duPartial_;
    GlobalTensor<float> dbPartial_;
    GlobalTensor<bfloat16_t> dx_;
    TBuf<TPosition::VECCALC> xBf0_;
    TBuf<TPosition::VECCALC> xBf1_;
    TBuf<TPosition::VECCALC> doBf0_;
    TBuf<TPosition::VECCALC> doBf1_;
    TBuf<TPosition::VECCALC> stageBf_;
    TBuf<TPosition::VECCALC> xF_;
    TBuf<TPosition::VECCALC> doF_;
    TBuf<TPosition::VECCALC> tmpF_;
    TBuf<TPosition::VECCALC> tmp2F_;
    TBuf<TPosition::VECCALC> uF_;
    TBuf<TPosition::VECCALC> duAccum_;
    TBuf<TPosition::VECCALC> dbAccum_;
    TBuf<TPosition::VECCALC> sums_;
    TBuf<TPosition::VECCALC> sums2_;
    TBuf<TPosition::VECCALC> redA_;
    TBuf<TPosition::VECCALC> redB_;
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
__aicore__ inline void Dispatch(GM_ADDR x, GM_ADDR weight, GM_ADDR gamma, GM_ADDR doGm,
                                GM_ADDR duPartial, GM_ADDR dbPartial, GM_ADDR dx,
                                const TilingData &td, TPipe *pipe)
{
    Kernel<TilingData> kernel;
    kernel.Init(x, weight, gamma, doGm, duPartial, dbPartial, dx, td, pipe);
    kernel.Process();
}
} // namespace ModulatedRmsnormBwd
