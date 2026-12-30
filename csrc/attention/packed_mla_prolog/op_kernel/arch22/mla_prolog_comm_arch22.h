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

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"

using namespace AscendC;

namespace PackedMlaProlog {

template <typename T>
__aicore__ inline T CeilDivT(T dividend, T divisor)
{
    if (divisor == 0) {
        return static_cast<T>(0);
    }
    return (dividend + divisor - 1) / divisor;
}

template <typename T>
__aicore__ inline T Align(T value, T alignment)
{
    return (((alignment) == 0) ? 0 : (((value) + (alignment)-1) / (alignment) * (alignment)));
}

constexpr uint8_t ALIGN_BLOCK_SIZE = 32;
constexpr uint32_t BLOCK_CUBE_SIZE = 16;
constexpr uint32_t REPEAT_BLOCK_BYTE = 256;
constexpr uint32_t FP32_REPEAT_ELEMENT_NUM = REPEAT_BLOCK_BYTE / sizeof(float);
constexpr uint32_t MAX_UB_SIZE = 192 * 1024;
constexpr uint32_t BF16_AFULLLOAD_MAX_MSIZE = 32;
constexpr int SYNC_MODE_ALL_VEC = 0x0;
constexpr int SYNC_MODE_CUBE_VEC = 0x2;
constexpr int SYNC_MODE_ALL_CUBE = 0x0;
constexpr int FINISH_MM_CQ = 0x6;
constexpr int FINISH_MM_CKVKR = 0x6;
constexpr int FINISH_MM_QCQR = 0x6;
constexpr int FINISH_MM_ALL = 0x7;
constexpr int FINISH_VEC_RMSNORM_CQ = 0x6;
constexpr int FINISH_VEC_CKVKR = 0x9;
constexpr int FINISH_VEC_ALL = 0x7;
#define L0C_EVENT0 EVENT_ID3
#define L0C_EVENT1 EVENT_ID4

// m <> mte1
#define L0A_EVENT0 EVENT_ID3
#define L0A_EVENT1 EVENT_ID4
#define L0B_EVENT0 EVENT_ID5
#define L0B_EVENT1 EVENT_ID6
#define A_EVENT0 EVENT_ID4
#define A_EVENT1 EVENT_ID5
#define B_EVENT0 EVENT_ID6
#define B_EVENT1 EVENT_ID7

constexpr uint32_t L1_B_SIZE = 128 * 1024; // 512 / 4
constexpr uint32_t L1_A_SIZE = 128 * 1024; // 512 / 4
constexpr uint32_t L0A_PP_SIZE = 32 * 1024;
constexpr uint32_t L0B_PP_SIZE = 32 * 1024;
constexpr uint32_t L0C_PP_SIZE = 64 * 1024;

struct AicOffset {
    int64_t rmsNormCqResOffset;
    int64_t weightUqQrOffset;
    int64_t qcQrResOffset;
};

struct MMBufParams {
    uint32_t bL1BufIter = 0;
    uint32_t aL1BufIter = 0;
    TBuffAddr aL1BufAddr;
    TBuffAddr bL1BufAddr;
    uint32_t aL0BufIter = 0;
    uint32_t bL0BufIter = 0;
    uint32_t cL0BufIter = 0;
    TBuffAddr aL0BufAddr;
    TBuffAddr bL0BufAddr;
    TBuffAddr cL0BufAddr;
};

struct MMParams {
    uint32_t n;
    uint32_t m;
    uint32_t k;
    uint32_t orgKa;
    uint32_t orgKc;
    uint32_t baseN;
    uint32_t baseK;
    uint32_t stepK;
    uint32_t kL1StepSize;
};

template <uint8_t modeId, pipe_t pipe>
__aicore__ inline void WaitAllCore(uint16_t flagId)
{
    AscendC::CrossCoreSetFlag<modeId, pipe>(flagId);
    AscendC::CrossCoreWaitFlag(flagId);
}

struct RmsNormParam {
    float reciprocal;
    float epsilon;
    uint32_t row;
    uint32_t col;
    float scale;
    uint16_t isScaleEnable;
};

struct Rectangle {
    uint32_t row;
    uint32_t col;
    uint32_t stride;
};
} // namespace PackedMlaProlog
