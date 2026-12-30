/**
 * Copyright (c) 2026 Tianjin University, Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the BSD 3-Clause License (the "License"). Please refer to the License for details.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND.
 */
#pragma once

#include "kernel_operator.h"

namespace ModulatedRmsnormFinalize {
using namespace AscendC;

constexpr uint32_t SLICE = 64;
constexpr uint32_t MAX_ROWS = 64;

template <typename TilingData>
class Kernel {
public:
    __aicore__ inline void Init(GM_ADDR duPartial, GM_ADDR dbPartial, GM_ADDR weight, GM_ADDR gamma,
                                GM_ADDR dw, GM_ADDR dgamma, GM_ADDR dbeta,
                                const TilingData &td, TPipe *pipe)
    {
        du_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(duPartial));
        db_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dbPartial));
        w_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(weight));
        g_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(gamma));
        dw_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dw));
        dg_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dgamma));
        dbout_.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(dbeta));
        d_ = static_cast<uint32_t>(td.d);
        rows_ = static_cast<uint32_t>(td.rows);
        usedCoreNum_ = static_cast<uint32_t>(td.usedCoreNum);
        pipe_ = pipe;
        pipe_->InitBuffer(duBuf_, MAX_ROWS * SLICE * sizeof(float));
        pipe_->InitBuffer(dbBuf_, MAX_ROWS * SLICE * sizeof(float));
        pipe_->InitBuffer(wBuf_, SLICE * sizeof(bfloat16_t));
        pipe_->InitBuffer(gBuf_, SLICE * sizeof(bfloat16_t));
        pipe_->InitBuffer(outDw_, SLICE * sizeof(bfloat16_t));
        pipe_->InitBuffer(outDg_, SLICE * sizeof(bfloat16_t));
        pipe_->InitBuffer(outDb_, SLICE * sizeof(bfloat16_t));
        pipe_->InitBuffer(accF_, SLICE * sizeof(float));
        pipe_->InitBuffer(tmpF_, SLICE * sizeof(float));
        pipe_->InitBuffer(wF_, SLICE * sizeof(float));
        pipe_->InitBuffer(gF_, SLICE * sizeof(float));
        pipe_->InitBuffer(dwF_, SLICE * sizeof(float));
        pipe_->InitBuffer(dgF_, SLICE * sizeof(float));
        evtM2V_ = pipe_->AllocEventID<HardEvent::MTE2_V>();
        evtVM2_ = pipe_->AllocEventID<HardEvent::V_MTE2>();
        evtVM3_ = pipe_->AllocEventID<HardEvent::V_MTE3>();
        evtM3M2_ = pipe_->AllocEventID<HardEvent::MTE3_MTE2>();
        SetFlag<HardEvent::V_MTE2>(evtVM2_);
        SetFlag<HardEvent::MTE3_MTE2>(evtM3M2_);
    }

    __aicore__ inline void Process()
    {
        const uint32_t coreIdx = static_cast<uint32_t>(GetBlockIdx());
        const uint32_t d = d_;
        const uint32_t slices = d / SLICE;
        const uint32_t rows = rows_;
        LocalTensor<float> duBuf = duBuf_.Get<float>();
        LocalTensor<float> dbBuf = dbBuf_.Get<float>();
        LocalTensor<float> acc = accF_.Get<float>();
        LocalTensor<float> tmp = tmpF_.Get<float>();
        LocalTensor<float> wf = wF_.Get<float>();
        LocalTensor<float> gf = gF_.Get<float>();
        LocalTensor<float> dwf = dwF_.Get<float>();
        LocalTensor<float> dgf = dgF_.Get<float>();
        for (uint32_t s = coreIdx; s < slices; s += usedCoreNum_) {
            const uint32_t col = s * SLICE;
            WaitFlag<HardEvent::V_MTE2>(evtVM2_);
            WaitFlag<HardEvent::MTE3_MTE2>(evtM3M2_);
            DataCopyParams cp;
            cp.blockCount = static_cast<uint16_t>(rows);
            cp.blockLen = static_cast<uint16_t>(SLICE * sizeof(float) / 32);
            cp.srcStride = static_cast<uint16_t>((d - SLICE) * sizeof(float) / 32);
            cp.dstStride = 0;
            DataCopy(duBuf, du_[col], cp);
            DataCopy(dbBuf, db_[col], cp);
            DataCopy(wBuf_.Get<bfloat16_t>(), w_[col], SLICE);
            DataCopy(gBuf_.Get<bfloat16_t>(), g_[col], SLICE);
            SetFlag<HardEvent::MTE2_V>(evtM2V_);
            WaitFlag<HardEvent::MTE2_V>(evtM2V_);
            Duplicate(acc, 0.0f, SLICE);
            Duplicate(tmp, 0.0f, SLICE);
            PipeBarrier<PIPE_V>();
            for (uint32_t r = 0; r < rows; ++r) {
                Add(acc, acc, duBuf[r * SLICE], SLICE);
                Add(tmp, tmp, dbBuf[r * SLICE], SLICE);
            }
            PipeBarrier<PIPE_V>();
            Cast(wf, wBuf_.Get<bfloat16_t>(), RoundMode::CAST_NONE, SLICE);
            Cast(gf, gBuf_.Get<bfloat16_t>(), RoundMode::CAST_NONE, SLICE);
            PipeBarrier<PIPE_V>();
            Adds(gf, gf, 1.0f, SLICE);
            PipeBarrier<PIPE_V>();
            Mul(dwf, acc, gf, SLICE);
            PipeBarrier<PIPE_V>();
            Mul(dgf, acc, wf, SLICE);
            PipeBarrier<PIPE_V>();
            Cast(outDw_.Get<bfloat16_t>(), dwf, RoundMode::CAST_RINT, SLICE);
            Cast(outDg_.Get<bfloat16_t>(), dgf, RoundMode::CAST_RINT, SLICE);
            Cast(outDb_.Get<bfloat16_t>(), tmp, RoundMode::CAST_RINT, SLICE);
            PipeBarrier<PIPE_V>();
            SetFlag<HardEvent::V_MTE3>(evtVM3_);
            WaitFlag<HardEvent::V_MTE3>(evtVM3_);
            DataCopy(dw_[col], outDw_.Get<bfloat16_t>(), SLICE);
            DataCopy(dg_[col], outDg_.Get<bfloat16_t>(), SLICE);
            DataCopy(dbout_[col], outDb_.Get<bfloat16_t>(), SLICE);
            SetFlag<HardEvent::V_MTE2>(evtVM2_);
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
    GlobalTensor<float> du_;
    GlobalTensor<float> db_;
    GlobalTensor<bfloat16_t> w_;
    GlobalTensor<bfloat16_t> g_;
    GlobalTensor<bfloat16_t> dw_;
    GlobalTensor<bfloat16_t> dg_;
    GlobalTensor<bfloat16_t> dbout_;
    TBuf<TPosition::VECCALC> duBuf_;
    TBuf<TPosition::VECCALC> dbBuf_;
    TBuf<TPosition::VECCALC> wBuf_;
    TBuf<TPosition::VECCALC> gBuf_;
    TBuf<TPosition::VECCALC> outDw_;
    TBuf<TPosition::VECCALC> outDg_;
    TBuf<TPosition::VECCALC> outDb_;
    TBuf<TPosition::VECCALC> accF_;
    TBuf<TPosition::VECCALC> tmpF_;
    TBuf<TPosition::VECCALC> wF_;
    TBuf<TPosition::VECCALC> gF_;
    TBuf<TPosition::VECCALC> dwF_;
    TBuf<TPosition::VECCALC> dgF_;
    TPipe *pipe_ = nullptr;
    uint32_t d_ = 0;
    uint32_t rows_ = 0;
    uint32_t usedCoreNum_ = 1;
    int32_t evtM2V_ = 0;
    int32_t evtVM2_ = 0;
    int32_t evtVM3_ = 0;
    int32_t evtM3M2_ = 0;
};

template <typename TilingData>
__aicore__ inline void Dispatch(GM_ADDR duPartial, GM_ADDR dbPartial, GM_ADDR weight, GM_ADDR gamma,
                                GM_ADDR dw, GM_ADDR dgamma, GM_ADDR dbeta,
                                const TilingData &td, TPipe *pipe)
{
    Kernel<TilingData> kernel;
    kernel.Init(duPartial, dbPartial, weight, gamma, dw, dgamma, dbeta, td, pipe);
    kernel.Process();
}
} // namespace ModulatedRmsnormFinalize
