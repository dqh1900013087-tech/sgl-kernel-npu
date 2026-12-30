/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE.cann-packed-mla in the Python attention package for the full license.
 */

#pragma once

#include "mla_prolog_comm_arch22.h"
namespace PackedMlaProlog {

template <typename GammaType>
__aicore__ inline void RmsNorm(const LocalTensor<float>& outLocal, const LocalTensor<float>& inputLocal,
                               const LocalTensor<GammaType>& gammaLocal, const LocalTensor<uint8_t>& shareTmpUb,
                               const RmsNormParam& rmsNormParams)
{
    uint64_t cnt = rmsNormParams.row * rmsNormParams.col;
    LocalTensor<float> xSquareLocal = shareTmpUb.ReinterpretCast<float>();
    LocalTensor<float> xSumLocal = xSquareLocal[cnt];
    Mul(xSquareLocal, inputLocal, inputLocal, cnt);
    AscendC::PipeBarrier<PIPE_V>();

    // calcNum >> 6 : calcNum / 64(FP32_REPEAT_ELEMENT_NUM)
    uint64_t repeatTimesAdd = static_cast<uint64_t>(cnt) >> 6;
    // dstBlkStride, src0BlkStride, src1BlkStride, dstRepStride, src0RepStride, src1RepStride
    BinaryRepeatParams addParams = {1, 1, 1, 0, 8, 0};
    Add(xSquareLocal, xSquareLocal[FP32_REPEAT_ELEMENT_NUM], xSquareLocal, FP32_REPEAT_ELEMENT_NUM, repeatTimesAdd - 1,
        addParams);
    AscendC::PipeBarrier<PIPE_V>();
    WholeReduceSum(xSumLocal, xSquareLocal, FP32_REPEAT_ELEMENT_NUM, 1, 8, 1, 8);
    AscendC::PipeBarrier<PIPE_V>();

    // Calc: xSum = xSum * reciprocal
    Muls<float>(xSumLocal, xSumLocal, rmsNormParams.reciprocal, 1);
    AscendC::PipeBarrier<PIPE_V>();

    // Calc: xSum = xSum + epsilon
    Adds<float>(xSumLocal, xSumLocal, rmsNormParams.epsilon, 1);
    AscendC::PipeBarrier<PIPE_V>();

    // Calc: xSum = sqrt(xSum)
    Sqrt(xSumLocal, xSumLocal, 1);
    AscendC::PipeBarrier<PIPE_V>();

    // Calc: xSquare[1, 8] = brc(xSum[1,1])
    // dstBlkStride, dstRepStride
    BrcbRepeatParams repeatParams = {1, 1};
    Brcb(xSquareLocal, xSumLocal, 1, repeatParams);
    AscendC::PipeBarrier<PIPE_V>();

    // Calc: inputLocal = inputLocal / xSquareLocal
    uint64_t mask[2] = {UINT64_MAX, UINT64_MAX};
    // dstBlkStride, src0BlkStride, src1BlkStride, dstRepStride, src0RepStride, src1RepStride
    BinaryRepeatParams divParams = {1, 1, 0, 8, 8, 0};
    Div(inputLocal, inputLocal, xSquareLocal, mask, cnt / 64, divParams);

    AscendC::PipeBarrier<PIPE_V>();

    Cast(xSquareLocal, gammaLocal, RoundMode::CAST_NONE, cnt);

    AscendC::PipeBarrier<PIPE_V>();

    Mul(outLocal, inputLocal, xSquareLocal, cnt);

    if (rmsNormParams.isScaleEnable) {
        AscendC::PipeBarrier<PIPE_V>();
        Muls(outLocal, outLocal, rmsNormParams.scale, cnt);
    }
}

template <typename T, typename O>
__aicore__ inline void GatherSinCos(LocalTensor<O>& cosLocal, LocalTensor<O>& sinLocal, const GlobalTensor<T>& cosGm,
                                    const GlobalTensor<T>& sinGm, int64_t tokenIndex, int64_t curVecToken,
                                    LocalTensor<uint8_t>& shareTmpUb, int64_t col)
{
    int64_t offset = tokenIndex * col;
    int64_t curDataSize = curVecToken * col;
    AscendC::SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    AscendC::WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    auto tmpUbBf16 = shareTmpUb.ReinterpretCast<bfloat16_t>();
    DataCopy(tmpUbBf16, cosGm[offset], curDataSize);
    DataCopy(tmpUbBf16[curDataSize], sinGm[offset], curDataSize);
    AscendC::SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    AscendC::WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Cast(cosLocal, tmpUbBf16, RoundMode::CAST_NONE, curDataSize);
    Cast(sinLocal, tmpUbBf16[curDataSize], RoundMode::CAST_NONE, curDataSize);
    AscendC::PipeBarrier<PIPE_V>();
    uint8_t blockNumPerRow = col / (ALIGN_BLOCK_SIZE / sizeof(O));
    Muls<O>(sinLocal, sinLocal, -1.0f, col >> 1, curVecToken, {1, 1, blockNumPerRow, blockNumPerRow});
    AscendC::PipeBarrier<PIPE_V>();
}

template <typename C>
__aicore__ inline void RotaryPosEmb(const LocalTensor<C>& outputLocal, const LocalTensor<C>& inputLocal,
                                    const LocalTensor<C>& cosLocal, const LocalTensor<C>& sinLocal,
                                    const LocalTensor<uint8_t>& shareTmpUb, uint64_t row, uint64_t col,
                                    uint8_t sinCosRepStride)
{
    uint64_t cnt = row * col;
    uint64_t rsvdCnt = 0;
    LocalTensor<C> reArrLocal = shareTmpUb.ReinterpretCast<C>();
    LocalTensor<C> outputLocalSinTmp = shareTmpUb.ReinterpretCast<C>()[cnt];
    GatherMaskParams gatherMaskParams = {
        1, // repeatTimes
        1, // src0BlockStride
        0, // src0RepeatStride
        0  // src1RepeatStride
    };

    GatherMask(reArrLocal, inputLocal, 1, true, col * row, gatherMaskParams, rsvdCnt);

    GatherMask(reArrLocal[cnt >> 1], inputLocal, 2, true, col * row, gatherMaskParams, rsvdCnt);
    AscendC::PipeBarrier<PIPE_V>();
    uint8_t blockNumPerRow = col / (ALIGN_BLOCK_SIZE / sizeof(C));
    uint8_t blockNumPerRowHalf = blockNumPerRow >> 1;
    uint8_t blockNumSinCosRepStride = sinCosRepStride / (ALIGN_BLOCK_SIZE / sizeof(C));
    BinaryRepeatParams mulParams = {
        1,                      // dstBlkStrideIn
        1,                      // src0BlkStrideIn
        1,                      // src1BlkStrideIn
        blockNumPerRow,         // dstRepStrideIn
        blockNumPerRowHalf,     // src0RepStrideIn
        blockNumSinCosRepStride // src1RepStrideIn
    };
    Mul(outputLocal, reArrLocal, cosLocal, col >> 1, row, mulParams);
    Mul(outputLocal[col >> 1], reArrLocal[cnt >> 1], cosLocal[col >> 1], col >> 1, row, mulParams);
    Mul(outputLocalSinTmp, reArrLocal[cnt >> 1], sinLocal, col >> 1, row, mulParams);
    Mul(outputLocalSinTmp[col >> 1], reArrLocal, sinLocal[col >> 1], col >> 1, row, mulParams);
    AscendC::PipeBarrier<PIPE_V>();
    Add(outputLocal, outputLocal, outputLocalSinTmp, cnt);
}

template <HardEvent Event, int Id = EVENT_ID0>
__aicore__ inline void Fence()
{
    SetFlag<Event>(Id);
    WaitFlag<Event>(Id);
}

__aicore__ inline void Normalize(LocalTensor<bfloat16_t> out, GlobalTensor<bfloat16_t> input,
                                  LocalTensor<bfloat16_t> gamma, LocalTensor<uint8_t> tmp, RmsNormParam p)
{
    auto fp = tmp.ReinterpretCast<float>();
    auto scratch = fp[p.col].ReinterpretCast<uint8_t>();
    auto raw = scratch.ReinterpretCast<bfloat16_t>();
    DataCopyPad(raw, input, DataCopyExtParams{1, static_cast<uint32_t>(p.col * sizeof(bfloat16_t)), 0, 0, 0},
                DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
    Fence<HardEvent::MTE2_V, EVENT_ID1>();
    Cast(fp, raw, RoundMode::CAST_NONE, p.col);
    PipeBarrier<PIPE_V>();
    RmsNorm(fp, fp, gamma, scratch, p);
    PipeBarrier<PIPE_V>();
    Cast(out, fp, RoundMode::CAST_RINT, p.col);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void Rotate(LocalTensor<bfloat16_t> out, GlobalTensor<bfloat16_t> input,
                               LocalTensor<float> cos, LocalTensor<float> sin, LocalTensor<uint8_t> tmp, Rectangle p)
{
    const uint32_t count = p.row * p.col;
    auto raw = tmp.ReinterpretCast<bfloat16_t>();
    auto fp = tmp.ReinterpretCast<float>()[count / 2];
    auto scratch = fp[count].ReinterpretCast<uint8_t>();
    auto rotated = fp[3 * count];
    DataCopyExtParams copy{static_cast<uint16_t>(p.row), static_cast<uint32_t>(sizeof(bfloat16_t) * p.col),
                           static_cast<uint32_t>(sizeof(bfloat16_t) * (p.stride - p.col)), 0, 0};
    DataCopyPad(raw, input, copy, DataCopyPadExtParams<bfloat16_t>{false, 0, 0, 0});
    Fence<HardEvent::MTE2_V>();
    Cast(fp, raw, RoundMode::CAST_NONE, count);
    PipeBarrier<PIPE_V>();
    RotaryPosEmb(rotated, fp, cos, sin, scratch, p.row, p.col, 0);
    PipeBarrier<PIPE_V>();
    Cast(out, rotated, RoundMode::CAST_RINT, count);
    PipeBarrier<PIPE_V>();
}
} // namespace PackedMlaProlog
