/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#pragma once

#include "kernel_operator.h"

namespace FusedGatedGroupRmsnormBwd {
using namespace AscendC;

constexpr uint32_t MAX_NG = 64;

// v2: two-stage row pipeline for d <= 3072 (prefetch x/gate/do/rstd of row k+1 overlaps compute
// and store of row k), same fp32 operation order as v1. d > 3072 keeps the serial path.
template <typename TilingData>
class Kernel {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gate, GM_ADDR weight, GM_ADDR doGm, GM_ADDR rstd,
                                GM_ADDR dwPartial, GM_ADDR dx, GM_ADDR dgate,
                                const TilingData &td, TPipe *pipe)
    {
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(x));
        gate_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gate));
        weight_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
        do_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(doGm));
        rstd_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(rstd));
        dwPartial_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dwPartial));
        dx_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dx));
        dgate_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dgate));
        t_ = static_cast<uint64_t>(td.t);
        d_ = static_cast<uint64_t>(td.d);
        group_ = static_cast<uint64_t>(td.group);
        ng_ = static_cast<uint64_t>(td.ng);
        usedCoreNum_ = static_cast<uint64_t>(td.usedCoreNum);
        pipe_ = pipe;
        stages_ = (d_ <= 3072ULL) ? 2U : 1U;
        const uint32_t bfBytes = static_cast<uint32_t>(d_ * sizeof(bfloat16_t));
        const uint32_t fBytes = static_cast<uint32_t>(d_ * sizeof(float));
        pipe_->InitBuffer(xBf0_, bfBytes);
        pipe_->InitBuffer(xBf1_, bfBytes);
        pipe_->InitBuffer(gateBf0_, bfBytes);
        pipe_->InitBuffer(gateBf1_, bfBytes);
        pipe_->InitBuffer(doBf0_, bfBytes);
        pipe_->InitBuffer(doBf1_, bfBytes);
        pipe_->InitBuffer(stageBf_, bfBytes);
        pipe_->InitBuffer(xF_, fBytes);
        pipe_->InitBuffer(gF_, fBytes);
        pipe_->InitBuffer(doF_, fBytes);
        pipe_->InitBuffer(tmpF_, fBytes);
        pipe_->InitBuffer(sigF_, fBytes);
        pipe_->InitBuffer(siluF_, fBytes);
        pipe_->InitBuffer(hF_, fBytes);
        pipe_->InitBuffer(wF_, fBytes);
        pipe_->InitBuffer(dwAccum_, fBytes);
        pipe_->InitBuffer(rstdLocal0_, MAX_NG * sizeof(float));
        pipe_->InitBuffer(rstdLocal1_, MAX_NG * sizeof(float));
        pipe_->InitBuffer(sums0_, MAX_NG * sizeof(float));
        pipe_->InitBuffer(sums1_, MAX_NG * sizeof(float));
        evtInit_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evtInit2_ = pipe_->AllocEventID<HardEvent::V_MTE2>();
        evtM2V_[0] = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evtM2V_[1] = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evtVM3_[0] = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evtVM3_[1] = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evtM3M2_[0] = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
        evtM3M2_[1] = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
        evtM2S_ = pipe_->AllocEventID<HardEvent::MTE2_S>();
        evtVS_ = pipe_->AllocEventID<HardEvent::V_S>();
        Duplicate(dwAccum_.Get<float>(), 0.0f, static_cast<int32_t>(d_));
        LocalTensor<bfloat16_t> stage = stageBf_.Get<bfloat16_t>();
        DataCopy(stage, weight_[0], static_cast<uint32_t>(d_));
        SetFlag<HardEvent::MTE2_V>(evtInit_);
        WaitFlag<HardEvent::MTE2_V>(evtInit_);
        Cast(wF_.Get<float>(), stage, RoundMode::CAST_NONE, static_cast<uint32_t>(d_));
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_MTE2>(evtInit2_);
        WaitFlag<HardEvent::V_MTE2>(evtInit2_);
        SetFlag<HardEvent::MTE3_MTE2>(evtM3M2_[0]);
        SetFlag<HardEvent::MTE3_MTE2>(evtM3M2_[1]);
    }

    __aicore__ inline void Process()
    {
        const uint64_t coreIdx = static_cast<uint64_t>(GetBlockIdx());
        uint64_t n = 0;
        if (t_ > coreIdx) {
            n = (t_ - coreIdx + usedCoreNum_ - 1) / usedCoreNum_;
        }
        if (n == 0) {
            WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2_[0]);
            WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2_[1]);
            StoreDwPartial(coreIdx);
            ReleaseEvents();
            return;
        }
        if (stages_ == 2U) {
            ProcessPipelined(coreIdx, n);
        } else {
            ProcessSerial(coreIdx, n);
        }
        StoreDwPartial(coreIdx);
        WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2_[0]);
        WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2_[1]);
        ReleaseEvents();
    }

private:
    __aicore__ inline void StoreDwPartial(uint64_t coreIdx)
    {
        SetFlag<HardEvent::V_MTE3>(evtVM3_[0]);
        WaitFlag<HardEvent::V_MTE3>(evtVM3_[0]);
        DataCopy(dwPartial_[coreIdx * d_], dwAccum_.Get<float>(), static_cast<uint32_t>(d_));
    }

    __aicore__ inline void ComputeRow(
        LocalTensor<bfloat16_t> xb, LocalTensor<bfloat16_t> gb, LocalTensor<bfloat16_t> db,
        LocalTensor<float> sums, const float *rstdVals,
        uint32_t d, uint32_t ng, uint32_t group,
        LocalTensor<float> xf, LocalTensor<float> gf, LocalTensor<float> dof, LocalTensor<float> tmp,
        LocalTensor<float> sig, LocalTensor<float> silu, LocalTensor<float> h,
        LocalTensor<float> wf, LocalTensor<float> dwAccum)
    {
        Cast(xf, xb, RoundMode::CAST_NONE, d);
        Cast(gf, gb, RoundMode::CAST_NONE, d);
        Cast(dof, db, RoundMode::CAST_NONE, d);
        PipeBarrier<PIPE_V>();
        Muls(tmp, gf, -1.0f, d);
        PipeBarrier<PIPE_V>();
        Exp(tmp, tmp, d);
        PipeBarrier<PIPE_V>();
        Adds(tmp, tmp, 1.0f, d);
        PipeBarrier<PIPE_V>();
        Reciprocal(sig, tmp, d);
        PipeBarrier<PIPE_V>();
        Mul(silu, gf, sig, d);
        PipeBarrier<PIPE_V>();
        Mul(h, xf, silu, d);
        PipeBarrier<PIPE_V>();
        for (uint32_t g = 0; g < ng; ++g) {
            Muls(h[g * group], h[g * group], rstdVals[g], group);
        }
        PipeBarrier<PIPE_V>();
        Mul(gf, dof, wf, d);
        PipeBarrier<PIPE_V>();
        Mul(tmp, gf, h, d);
        PipeBarrier<PIPE_V>();
        uint32_t shape[2] = {ng, group};
        ReduceSum<float, Pattern::Reduce::AR, true>(sums, tmp, shape, true);
        PipeBarrier<PIPE_V>();
        Muls(sums, sums, 1.0f / static_cast<float>(group), ng);
        PipeBarrier<PIPE_V>();
        SetFlag<HardEvent::V_S>(evtVS_);
        WaitFlag<HardEvent::V_S>(evtVS_);
        __ubuf__ float *sumsPtr = reinterpret_cast<__ubuf__ float *>(sums.GetPhyAddr());
        float means[MAX_NG];
        for (uint32_t g = 0; g < ng; ++g) {
            means[g] = sumsPtr[g];
        }
        for (uint32_t g = 0; g < ng; ++g) {
            Muls(tmp[g * group], h[g * group], means[g], group);
        }
        PipeBarrier<PIPE_V>();
        Sub(tmp, gf, tmp, d);
        PipeBarrier<PIPE_V>();
        for (uint32_t g = 0; g < ng; ++g) {
            Muls(tmp[g * group], tmp[g * group], rstdVals[g], group);
        }
        PipeBarrier<PIPE_V>();
        Mul(gf, tmp, silu, d);
        PipeBarrier<PIPE_V>();
        Cast(xb, gf, RoundMode::CAST_RINT, d);
        PipeBarrier<PIPE_V>();
        Muls(gf, sig, -1.0f, d);
        PipeBarrier<PIPE_V>();
        Adds(gf, gf, 1.0f, d);
        PipeBarrier<PIPE_V>();
        Mul(gf, silu, gf, d);
        PipeBarrier<PIPE_V>();
        Add(gf, sig, gf, d);
        PipeBarrier<PIPE_V>();
        Mul(tmp, tmp, xf, d);
        PipeBarrier<PIPE_V>();
        Mul(tmp, tmp, gf, d);
        PipeBarrier<PIPE_V>();
        Cast(gb, tmp, RoundMode::CAST_RINT, d);
        PipeBarrier<PIPE_V>();
        Mul(tmp, dof, h, d);
        PipeBarrier<PIPE_V>();
        Add(dwAccum, dwAccum, tmp, d);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ProcessPipelined(uint64_t coreIdx, uint64_t n)
    {
        const uint32_t d = static_cast<uint32_t>(d_);
        const uint32_t ng = static_cast<uint32_t>(ng_);
        const uint32_t group = static_cast<uint32_t>(group_);
        LocalTensor<float> xf = xF_.Get<float>();
        LocalTensor<float> gf = gF_.Get<float>();
        LocalTensor<float> dof = doF_.Get<float>();
        LocalTensor<float> tmp = tmpF_.Get<float>();
        LocalTensor<float> sig = sigF_.Get<float>();
        LocalTensor<float> silu = siluF_.Get<float>();
        LocalTensor<float> h = hF_.Get<float>();
        LocalTensor<float> wf = wF_.Get<float>();
        LocalTensor<float> dwAccum = dwAccum_.Get<float>();
        {
            WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2_[0]);
            LocalTensor<bfloat16_t> xb = xBf0_.Get<bfloat16_t>();
            LocalTensor<bfloat16_t> gb = gateBf0_.Get<bfloat16_t>();
            LocalTensor<bfloat16_t> db = doBf0_.Get<bfloat16_t>();
            LocalTensor<float> rl = rstdLocal0_.Get<float>();
            DataCopy(xb, x_[coreIdx * d_], d);
            DataCopy(gb, gate_[coreIdx * d_], d);
            DataCopy(db, do_[coreIdx * d_], d);
            DataCopy(rl, rstd_[coreIdx * ng_], ng);
            SetFlag<HardEvent::MTE2_V>(evtM2V_[0]);
        }
        for (uint64_t k = 0; k < n; k++) {
            const uint32_t s = static_cast<uint32_t>(k & 1);
            const uint32_t s2 = s ^ 1;
            const uint64_t row = coreIdx + k * usedCoreNum_;
            WaitFlag<HardEvent::MTE2_V>(evtM2V_[s]);
            SetFlag<HardEvent::MTE2_S>(evtM2S_);
            WaitFlag<HardEvent::MTE2_S>(evtM2S_);
            LocalTensor<float> rl = (s == 0) ? rstdLocal0_.Get<float>() : rstdLocal1_.Get<float>();
            __ubuf__ float *rstdPtr = reinterpret_cast<__ubuf__ float *>(rl.GetPhyAddr());
            float rstdVals[MAX_NG];
            for (uint32_t g = 0; g < ng; ++g) {
                rstdVals[g] = rstdPtr[g];
            }
            if (k + 1 < n) {
                WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2_[s2]);
                const uint64_t rowNext = coreIdx + (k + 1) * usedCoreNum_;
                if (s2 == 0) {
                    LocalTensor<bfloat16_t> xb = xBf0_.Get<bfloat16_t>();
                    LocalTensor<bfloat16_t> gb = gateBf0_.Get<bfloat16_t>();
                    LocalTensor<bfloat16_t> db = doBf0_.Get<bfloat16_t>();
                    LocalTensor<float> rl = rstdLocal0_.Get<float>();
                    DataCopy(xb, x_[rowNext * d_], d);
                    DataCopy(gb, gate_[rowNext * d_], d);
                    DataCopy(db, do_[rowNext * d_], d);
                    DataCopy(rl, rstd_[rowNext * ng_], ng);
                } else {
                    LocalTensor<bfloat16_t> xb = xBf1_.Get<bfloat16_t>();
                    LocalTensor<bfloat16_t> gb = gateBf1_.Get<bfloat16_t>();
                    LocalTensor<bfloat16_t> db = doBf1_.Get<bfloat16_t>();
                    LocalTensor<float> rl = rstdLocal1_.Get<float>();
                    DataCopy(xb, x_[rowNext * d_], d);
                    DataCopy(gb, gate_[rowNext * d_], d);
                    DataCopy(db, do_[rowNext * d_], d);
                    DataCopy(rl, rstd_[rowNext * ng_], ng);
                }
                SetFlag<HardEvent::MTE2_V>(evtM2V_[s2]);
            }
            LocalTensor<bfloat16_t> xb = (s == 0) ? xBf0_.Get<bfloat16_t>() : xBf1_.Get<bfloat16_t>();
            LocalTensor<bfloat16_t> gb = (s == 0) ? gateBf0_.Get<bfloat16_t>() : gateBf1_.Get<bfloat16_t>();
            LocalTensor<bfloat16_t> db = (s == 0) ? doBf0_.Get<bfloat16_t>() : doBf1_.Get<bfloat16_t>();
            LocalTensor<float> sums = (s == 0) ? sums0_.Get<float>() : sums1_.Get<float>();
            ComputeRow(xb, gb, db, sums, rstdVals, d, ng, group, xf, gf, dof, tmp, sig, silu, h, wf, dwAccum);
            SetFlag<HardEvent::V_MTE3>(evtVM3_[s]);
            WaitFlag<HardEvent::V_MTE3>(evtVM3_[s]);
            DataCopy(dx_[row * d_], xb, d);
            DataCopy(dgate_[row * d_], gb, d);
            SetFlag<HardEvent::MTE3_MTE2>(evtM3M2_[s]);
        }
    }

    __aicore__ inline void ProcessSerial(uint64_t coreIdx, uint64_t n)
    {
        const uint32_t d = static_cast<uint32_t>(d_);
        const uint32_t ng = static_cast<uint32_t>(ng_);
        const uint32_t group = static_cast<uint32_t>(group_);
        LocalTensor<bfloat16_t> xb = xBf0_.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> gb = gateBf0_.Get<bfloat16_t>();
        LocalTensor<bfloat16_t> db = doBf0_.Get<bfloat16_t>();
        LocalTensor<float> rl = rstdLocal0_.Get<float>();
        LocalTensor<float> sums = sums0_.Get<float>();
        LocalTensor<float> xf = xF_.Get<float>();
        LocalTensor<float> gf = gF_.Get<float>();
        LocalTensor<float> dof = doF_.Get<float>();
        LocalTensor<float> tmp = tmpF_.Get<float>();
        LocalTensor<float> sig = sigF_.Get<float>();
        LocalTensor<float> silu = siluF_.Get<float>();
        LocalTensor<float> h = hF_.Get<float>();
        LocalTensor<float> wf = wF_.Get<float>();
        LocalTensor<float> dwAccum = dwAccum_.Get<float>();
        __ubuf__ float *rstdPtr = reinterpret_cast<__ubuf__ float *>(rl.GetPhyAddr());
        for (uint64_t k = 0; k < n; k++) {
            const uint64_t row = coreIdx + k * usedCoreNum_;
            WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2_[0]);
            DataCopy(xb, x_[row * d_], d);
            DataCopy(gb, gate_[row * d_], d);
            DataCopy(db, do_[row * d_], d);
            DataCopy(rl, rstd_[row * ng_], ng);
            SetFlag<HardEvent::MTE2_V>(evtM2V_[0]);
            WaitFlag<HardEvent::MTE2_V>(evtM2V_[0]);
            SetFlag<HardEvent::MTE2_S>(evtM2S_);
            WaitFlag<HardEvent::MTE2_S>(evtM2S_);
            float rstdVals[MAX_NG];
            for (uint32_t g = 0; g < ng; ++g) {
                rstdVals[g] = rstdPtr[g];
            }
            ComputeRow(xb, gb, db, sums, rstdVals, d, ng, group, xf, gf, dof, tmp, sig, silu, h, wf, dwAccum);
            SetFlag<HardEvent::V_MTE3>(evtVM3_[0]);
            WaitFlag<HardEvent::V_MTE3>(evtVM3_[0]);
            DataCopy(dx_[row * d_], xb, d);
            DataCopy(dgate_[row * d_], gb, d);
            SetFlag<HardEvent::MTE3_MTE2>(evtM3M2_[0]);
        }
    }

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
        pipe_->ReleaseEventID<HardEvent::MTE2_S>(evtM2S_);
        pipe_->ReleaseEventID<HardEvent::V_S>(evtVS_);
    }

    GlobalTensor<bfloat16_t> x_;
    GlobalTensor<bfloat16_t> gate_;
    GlobalTensor<bfloat16_t> weight_;
    GlobalTensor<bfloat16_t> do_;
    GlobalTensor<float> rstd_;
    GlobalTensor<float> dwPartial_;
    GlobalTensor<bfloat16_t> dx_;
    GlobalTensor<bfloat16_t> dgate_;
    TBuf<TPosition::VECCALC> xBf0_;
    TBuf<TPosition::VECCALC> xBf1_;
    TBuf<TPosition::VECCALC> gateBf0_;
    TBuf<TPosition::VECCALC> gateBf1_;
    TBuf<TPosition::VECCALC> doBf0_;
    TBuf<TPosition::VECCALC> doBf1_;
    TBuf<TPosition::VECCALC> stageBf_;
    TBuf<TPosition::VECCALC> xF_;
    TBuf<TPosition::VECCALC> gF_;
    TBuf<TPosition::VECCALC> doF_;
    TBuf<TPosition::VECCALC> tmpF_;
    TBuf<TPosition::VECCALC> sigF_;
    TBuf<TPosition::VECCALC> siluF_;
    TBuf<TPosition::VECCALC> hF_;
    TBuf<TPosition::VECCALC> wF_;
    TBuf<TPosition::VECCALC> dwAccum_;
    TBuf<TPosition::VECCALC> rstdLocal0_;
    TBuf<TPosition::VECCALC> rstdLocal1_;
    TBuf<TPosition::VECCALC> sums0_;
    TBuf<TPosition::VECCALC> sums1_;
    TPipe *pipe_ = nullptr;
    uint64_t t_ = 0;
    uint64_t d_ = 0;
    uint64_t group_ = 0;
    uint64_t ng_ = 0;
    uint32_t stages_ = 1;
    uint64_t usedCoreNum_ = 1;
    int32_t evtInit_ = 0;
    int32_t evtInit2_ = 0;
    int32_t evtM2V_[2] = {0, 0};
    int32_t evtVM3_[2] = {0, 0};
    int32_t evtM3M2_[2] = {0, 0};
    int32_t evtM2S_ = 0;
    int32_t evtVS_ = 0;
};

template <typename TilingData>
__aicore__ inline void Dispatch(GM_ADDR x, GM_ADDR gate, GM_ADDR weight, GM_ADDR doGm, GM_ADDR rstd,
                                GM_ADDR dwPartial, GM_ADDR dx, GM_ADDR dgate,
                                const TilingData &td, TPipe *pipe)
{
    Kernel<TilingData> kernel;
    kernel.Init(x, gate, weight, doGm, rstd, dwPartial, dx, dgate, td, pipe);
    kernel.Process();
}
} // namespace FusedGatedGroupRmsnormBwd
