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

#include "service_matmul_arch22.h"
#include "service_vector_arch22.h"
#include "../packed_mla_prolog_tiling_data.h"

namespace PackedMlaProlog {
class PackedBf16Arch22 {
public:
    __aicore__ inline PackedBf16Arch22(TPipe* pipe, const optiling::MlaPrologBaseParams* params)
        : baseParams_(params), pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR tokenX, GM_ADDR weightDq, GM_ADDR weightUqQr, GM_ADDR weightUk, GM_ADDR weightDkvKr,
                                 GM_ADDR gammaCq, GM_ADDR gammaCkv, GM_ADDR sin, GM_ADDR cos, GM_ADDR cacheRef,
                                 GM_ADDR cacheIndex, GM_ADDR query, GM_ADDR queryRope, GM_ADDR queryNorm, GM_ADDR workspace)
    {
        blockIdx_ = GetBlockIdx();
        vectorCoreNum_ = baseParams_->vectorBlockNum;
        curVecTokenMax_ = (baseParams_->stepBatchSize + vectorCoreNum_ - 1) / vectorCoreNum_;
        tokenXGm_.SetGlobalBuffer((__gm__ bfloat16_t*)tokenX);
        weightDqGm_.SetGlobalBuffer((__gm__ bfloat16_t*)weightDq);         // NZ
        weightDkvKrGm_.SetGlobalBuffer((__gm__ bfloat16_t*)weightDkvKr);   // NZ
        weightUqQrGm_.SetGlobalBuffer((__gm__ bfloat16_t*)weightUqQr); // NZ
        weightUkGm_.SetGlobalBuffer((__gm__ bfloat16_t*)weightUk);
        rmsnormGammaCkvGm_.SetGlobalBuffer((__gm__ bfloat16_t*)gammaCkv);
        rmsnormGammaCqGm_.SetGlobalBuffer((__gm__ bfloat16_t*)gammaCq);
        ropeCosGm_.SetGlobalBuffer((__gm__ bfloat16_t*)cos);
        ropeSinGm_.SetGlobalBuffer((__gm__ bfloat16_t*)sin);
        cacheIndexGm_.SetGlobalBuffer((__gm__ int64_t*)cacheIndex);
        kvCacheGm_.SetGlobalBuffer((__gm__ bfloat16_t*)cacheRef);
        qrOutGm_.SetGlobalBuffer((__gm__ bfloat16_t*)queryRope);
        mmQnResGm_.SetGlobalBuffer((__gm__ bfloat16_t*)query);
        rmsNormCqResGm_.SetGlobalBuffer((__gm__ bfloat16_t*)queryNorm);
        const auto& p = *baseParams_;
        auto ws = (__gm__ bfloat16_t*)workspace;
        mmCkvKrResGm_.SetGlobalBuffer(ws);
        ws += p.stepBatchSize * p.dtileSize;
        mmCqResGm_.SetGlobalBuffer(ws);
        ws += p.stepBatchSize * p.headSizeCq;
        mmQcQrResGm_.SetGlobalBuffer(ws);
        if ASCEND_IS_AIC {
            MmParamInit();
            CubeBufferInit();
        } else {
            VectorBufferInit();
        }
    }

    __aicore__ inline void Process()
    {
        const auto& p = *baseParams_;
        for (int64_t batch = 0; batch < p.tokenSize; batch += p.stepBatchSize) {
            uint32_t step = p.tokenSize - batch;
            if (step > p.stepBatchSize) {
                step = p.stepBatchSize;
            }
            if ASCEND_IS_AIC {
                AicProcess(batch, step);
            } else {
                AivProcess(batch, step);
            }
        }
        if ASCEND_IS_AIC {
            AscendC::WaitFlag<HardEvent::MTE1_MTE2>(A_EVENT0);
            AscendC::WaitFlag<HardEvent::MTE1_MTE2>(A_EVENT1);
            AscendC::WaitFlag<HardEvent::MTE1_MTE2>(B_EVENT0);
            AscendC::WaitFlag<HardEvent::MTE1_MTE2>(B_EVENT1);

            AscendC::WaitFlag<HardEvent::M_MTE1>(L0A_EVENT0);
            AscendC::WaitFlag<HardEvent::M_MTE1>(L0A_EVENT1);
            AscendC::WaitFlag<HardEvent::M_MTE1>(L0B_EVENT0);
            AscendC::WaitFlag<HardEvent::M_MTE1>(L0B_EVENT1);

            AscendC::WaitFlag<HardEvent::FIX_M>(L0C_EVENT0);
            AscendC::WaitFlag<HardEvent::FIX_M>(L0C_EVENT1);

            CrossCoreWaitFlag(FINISH_VEC_CKVKR);
        }
    }

private:
    MMParams mmQnParam_;
    MMParams mmQcQrParam_;
    MMParams mmCkvKrParam_;
    MMParams mmCqParam_;
    const optiling::MlaPrologBaseParams* __restrict baseParams_;
    TPipe* pipe_;
    uint32_t blockIdx_ = 0U;
    uint32_t vectorCoreNum_;
    uint32_t curVecTokenMax_;
    GlobalTensor<bfloat16_t> tokenXGm_;
    GlobalTensor<bfloat16_t> weightDqGm_;
    GlobalTensor<bfloat16_t> weightDkvKrGm_;
    GlobalTensor<bfloat16_t> weightUqQrGm_;
    GlobalTensor<bfloat16_t> weightUkGm_;
    GlobalTensor<bfloat16_t> rmsnormGammaCqGm_;
    GlobalTensor<bfloat16_t> rmsnormGammaCkvGm_;
    GlobalTensor<bfloat16_t> ropeSinGm_;
    GlobalTensor<bfloat16_t> ropeCosGm_;
    GlobalTensor<int64_t> cacheIndexGm_;
    GlobalTensor<bfloat16_t> qrOutGm_;
    GlobalTensor<bfloat16_t> kvCacheGm_;
    GlobalTensor<bfloat16_t> mmCqResGm_;
    GlobalTensor<bfloat16_t> mmCkvKrResGm_;
    GlobalTensor<bfloat16_t> mmQcQrResGm_;
    GlobalTensor<bfloat16_t> mmQnResGm_;
    GlobalTensor<bfloat16_t> rmsNormCqResGm_;
    TBuf<TPosition::VECCALC> shareBuffer_;
    TBuf<TPosition::VECCALC> sincosBuffer_;
    TBuf<TPosition::VECCALC> rmsnormGammaCqBuffer_;
    TBuf<TPosition::VECCALC> rmsnormGammaCkvBuffer_;
    LocalTensor<float> sinLocal_;
    LocalTensor<float> cosLocal_;
    LocalTensor<bfloat16_t> rmsnormGammaCkvLocal_;
    LocalTensor<bfloat16_t> rmsnormGammaCqLocal_;
    TBuf<TPosition::B1> bBufL1_;
    TBuf<TPosition::A1> aBufL1_;
    LocalTensor<bfloat16_t> bL1Tensor_;
    LocalTensor<bfloat16_t> aL1Tensor_;
    MMBufParams bufParam_;
    TBuf<TPosition::B2> bBufL0_;
    TBuf<TPosition::A2> aBufL0_;
    TBuf<TPosition::CO1> cBufL0_;

    __aicore__ inline uint32_t Columns(uint32_t width, uint32_t perCore, uint32_t active) const
    {
        return blockIdx_ + 1 == active ? width - perCore * blockIdx_ : perCore;
    }

    __aicore__ inline void Setup(MMParams& mm, uint32_t cols, uint32_t k, uint32_t strideA, uint32_t strideC,
                                 uint32_t baseN, uint32_t baseK, uint32_t stepK)
    {
        mm.n = cols;
        mm.m = baseParams_->stepBatchSize;
        mm.k = k;
        mm.orgKa = strideA;
        mm.orgKc = strideC;
        mm.baseN = baseN;
        mm.baseK = baseK;
        mm.stepK = stepK;
        mm.kL1StepSize = baseK * stepK;
    }

    __aicore__ inline void MmParamInit()
    {
        const auto& p = *baseParams_;
        const uint32_t qWidth = p.headSizeQc + p.headSizeQr;
        // Each K tile fits one L1 half-buffer. The projections use NZ weights,
        // while Qn takes ND weights and reads Qc from interleaved Qc/Qr rows.
        Setup(mmCqParam_, Columns(p.headSizeCq, p.mm1SingleCoreN, p.mm1BlockNum), p.headSizeX, p.headSizeX,
              p.headSizeCq, 128, 128, 4);
        Setup(mmCkvKrParam_, Columns(p.dtileSize, p.mm2SingleCoreN, p.mm2BlockNum), p.headSizeX, p.headSizeX,
              p.dtileSize, 128, 128, 4);
        Setup(mmQcQrParam_, Columns(qWidth, p.mm3SingleCoreN, p.mm3BlockNum), p.headSizeCq, p.headSizeCq,
              qWidth, p.stepBatchSize <= 64 ? 256 : 128, 64, 4);
        const bool splitK = p.dimHeadSizeQc > 128;
        Setup(mmQnParam_, p.headSizeCkv, p.dimHeadSizeQc, qWidth, p.numHeadSize * p.headSizeCkv,
              128, splitK ? 64 : 128, splitK ? 3 : 1);
    }

    __aicore__ inline void VectorBufferInit()
    {
        uint64_t usedBytes = 0;
        uint64_t rmsnormGammaCqSize = baseParams_->headSizeCq * sizeof(bfloat16_t);
        pipe_->InitBuffer(rmsnormGammaCqBuffer_, rmsnormGammaCqSize);
        usedBytes += rmsnormGammaCqSize;
        rmsnormGammaCqLocal_ = rmsnormGammaCqBuffer_.Get<bfloat16_t>();

        uint64_t rmsnormGammaCkvSize = baseParams_->headSizeCkv * sizeof(bfloat16_t);
        pipe_->InitBuffer(rmsnormGammaCkvBuffer_, rmsnormGammaCkvSize);
        usedBytes += rmsnormGammaCkvSize;
        rmsnormGammaCkvLocal_ = rmsnormGammaCkvBuffer_.Get<bfloat16_t>();
        const uint64_t sincosSize = sizeof(float) * 2 * baseParams_->dimHeadRope * curVecTokenMax_;
        pipe_->InitBuffer(sincosBuffer_, sincosSize);
        usedBytes += sincosSize;
        cosLocal_ = sincosBuffer_.Get<float>();
        sinLocal_ = cosLocal_[baseParams_->dimHeadRope * curVecTokenMax_];
        pipe_->InitBuffer(shareBuffer_, MAX_UB_SIZE - usedBytes);
        CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_MTE3>(FINISH_VEC_CKVKR);
    }

    __aicore__ inline void CubeBufferInit()
    {
        pipe_->InitBuffer(aBufL1_, L1_A_SIZE * 2);
        pipe_->InitBuffer(bBufL1_, L1_B_SIZE * 2);

        aL1Tensor_ = aBufL1_.Get<bfloat16_t>();
        bL1Tensor_ = bBufL1_.Get<bfloat16_t>();
        AscendC::SetFlag<HardEvent::MTE1_MTE2>(A_EVENT0);
        AscendC::SetFlag<HardEvent::MTE1_MTE2>(A_EVENT1);
        AscendC::SetFlag<HardEvent::MTE1_MTE2>(B_EVENT0);
        AscendC::SetFlag<HardEvent::MTE1_MTE2>(B_EVENT1);
        bufParam_.aL1BufAddr = aBufL1_.GetBufferAddr(aL1Tensor_.GetBufferHandle());
        bufParam_.bL1BufAddr = bBufL1_.GetBufferAddr(bL1Tensor_.GetBufferHandle());

        pipe_->InitBuffer(cBufL0_, L0C_PP_SIZE * 2); // 128K
        pipe_->InitBuffer(bBufL0_, L0B_PP_SIZE * 2); // 64K
        pipe_->InitBuffer(aBufL0_, L0A_PP_SIZE * 2); // 64K

        AscendC::SetFlag<HardEvent::M_MTE1>(L0A_EVENT0);
        AscendC::SetFlag<HardEvent::M_MTE1>(L0A_EVENT1);
        AscendC::SetFlag<HardEvent::M_MTE1>(L0B_EVENT0);
        AscendC::SetFlag<HardEvent::M_MTE1>(L0B_EVENT1);

        AscendC::SetFlag<HardEvent::FIX_M>(L0C_EVENT0);
        AscendC::SetFlag<HardEvent::FIX_M>(L0C_EVENT1);

        bufParam_.cL0BufAddr = cBufL0_.GetBufferAddr(cBufL0_.Get<float>().GetBufferHandle());
        bufParam_.bL0BufAddr = bBufL0_.GetBufferAddr(bBufL0_.Get<bfloat16_t>().GetBufferHandle());
        bufParam_.aL0BufAddr = aBufL0_.GetBufferAddr(aBufL0_.Get<bfloat16_t>().GetBufferHandle());
    }

    __aicore__ inline void MatmulSplitN(const GlobalTensor<bfloat16_t>& tensorResGm,
                                        const GlobalTensor<bfloat16_t>& tensorAGm,
                                        const GlobalTensor<bfloat16_t>& tensorBGm, const MMParams& mmPara)
    {
        uint32_t nL1SplitSize = mmPara.baseN;
        uint32_t nInput = mmPara.n;
        uint32_t subNL1SplitSize = nL1SplitSize;
        uint32_t nL1loops = CeilDivT(nInput, nL1SplitSize);
        for (int64_t nL1 = 0; nL1 < nL1loops; nL1++) {
            if (nL1 == nL1loops - 1) {
                subNL1SplitSize = nInput - (nL1loops - 1) * nL1SplitSize;
            }
            MatmulSplitK<bfloat16_t, bfloat16_t>(tensorResGm, tensorAGm, tensorBGm, mmPara, bufParam_, nL1 * nL1SplitSize,
                                  subNL1SplitSize);
        }
    }

    __aicore__ inline void MatmulQcQr(AicOffset& aicOffset)
    {
        if (blockIdx_ >= baseParams_->mm3BlockNum) {
            return;
        }
        const bool isAFullLoad = mmQcQrParam_.m <= BF16_AFULLLOAD_MAX_MSIZE;
        uint32_t nL1SplitSize = mmQcQrParam_.baseN;
        uint32_t nInput = mmQcQrParam_.n;
        uint32_t nL1loops = CeilDivT(nInput, nL1SplitSize);
        uint32_t subNL1SplitSize = nL1SplitSize;
        if (isAFullLoad) {
            LoadL1A(rmsNormCqResGm_[aicOffset.rmsNormCqResOffset], mmQcQrParam_.m, mmQcQrParam_.k, mmQcQrParam_.k,
                    bufParam_);
            AscendC::WaitFlag<HardEvent::MTE2_MTE1>(A_EVENT0 + (bufParam_.aL1BufIter & 1u));
        }

        for (int64_t nL1 = 0; nL1 < nL1loops; nL1++) {
            if (nL1 == nL1loops - 1) {
                subNL1SplitSize = nInput - (nL1loops - 1) * nL1SplitSize;
            }
            if (!isAFullLoad) {
                MatmulSplitK<bfloat16_t, bfloat16_t>(
                    mmQcQrResGm_[aicOffset.qcQrResOffset], rmsNormCqResGm_[aicOffset.rmsNormCqResOffset],
                    weightUqQrGm_[aicOffset.weightUqQrOffset], mmQcQrParam_, bufParam_, nL1 * nL1SplitSize,
                    subNL1SplitSize);
            } else {
                MatmulSplitK<bfloat16_t, bfloat16_t, true>(
                    mmQcQrResGm_[aicOffset.qcQrResOffset], rmsNormCqResGm_[aicOffset.rmsNormCqResOffset],
                    weightUqQrGm_[aicOffset.weightUqQrOffset], mmQcQrParam_, bufParam_, nL1 * nL1SplitSize,
                    subNL1SplitSize);
            }
        }
        if (isAFullLoad) {
            AscendC::SetFlag<HardEvent::MTE1_MTE2>(A_EVENT0 + (bufParam_.aL1BufIter & 1u));
            bufParam_.aL1BufIter++;
        }
    }

    __aicore__ inline void MatmulQn(int64_t qcOffset, int64_t weightUkOffset, int64_t qnResOffset,
                                   int64_t subLoopTimes)
    {
        for (int64_t i = 0; i < subLoopTimes; i++) {
            if (mmQnParam_.k > mmQnParam_.baseK) {
                uint32_t nL1SplitSize = mmQnParam_.baseN;
                uint32_t nInput = baseParams_->headSizeCkv;
                uint32_t subNL1SplitSize = nL1SplitSize;
                uint32_t nL1loops = CeilDivT(nInput, nL1SplitSize);
                for (int64_t nL1 = 0; nL1 < nL1loops; nL1++) {
                    if (nL1 == nL1loops - 1) {
                        subNL1SplitSize = nInput - (nL1loops - 1) * nL1SplitSize;
                    }
                    MatmulSplitK<bfloat16_t, bfloat16_t, false, false, DataFormat::ND>(
                        mmQnResGm_[qnResOffset], mmQcQrResGm_[qcOffset], weightUkGm_[weightUkOffset], mmQnParam_,
                        bufParam_, nL1 * nL1SplitSize, subNL1SplitSize);
                }
            } else {
                if (i >= 1) {
                    MatmulFullLoad<bfloat16_t, bfloat16_t, false, true>(
                        mmQnResGm_[qnResOffset], mmQcQrResGm_[qcOffset], weightUkGm_[weightUkOffset], mmQnParam_,
                        bufParam_);
                } else {
                    MatmulFullLoad<bfloat16_t, bfloat16_t, true, true>(
                        mmQnResGm_[qnResOffset], mmQcQrResGm_[qcOffset], weightUkGm_[weightUkOffset], mmQnParam_,
                        bufParam_);
                }
            }
            qcOffset += static_cast<int64_t>(baseParams_->dimHeadRope + baseParams_->dimHeadSizeQc);
            weightUkOffset +=
                static_cast<int64_t>(baseParams_->headSizeCkv) * static_cast<int64_t>(baseParams_->dimHeadSizeQc);
            qnResOffset += static_cast<int64_t>(baseParams_->headSizeCkv);
        }
    }

    __aicore__ inline void AicProcess(int64_t batch, uint32_t step)
    {
        const auto& p = *baseParams_;
        mmCqParam_.m = mmCkvKrParam_.m = mmQcQrParam_.m = mmQnParam_.m = step;
        const int64_t xOffset = batch * p.headSizeX;
        if (blockIdx_ < p.mm1BlockNum) {
            const int64_t col = blockIdx_ * p.mm1SingleCoreN;
            MatmulSplitN(mmCqResGm_[col], tokenXGm_[xOffset], weightDqGm_[col * p.headSizeX], mmCqParam_);
        }
        CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_FIX>(FINISH_MM_CQ);
        CrossCoreWaitFlag(FINISH_VEC_CKVKR);
        if (blockIdx_ < p.mm2BlockNum) {
            const int64_t col = blockIdx_ * p.mm2SingleCoreN;
            MatmulSplitN(mmCkvKrResGm_[col], tokenXGm_[xOffset], weightDkvKrGm_[col * p.headSizeX], mmCkvKrParam_);
        }
        CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_FIX>(FINISH_MM_CKVKR);
        CrossCoreWaitFlag(FINISH_VEC_RMSNORM_CQ);
        AicOffset offset{};
        offset.qcQrResOffset = blockIdx_ * p.mm3SingleCoreN;
        offset.weightUqQrOffset = offset.qcQrResOffset * p.headSizeCq;
        offset.rmsNormCqResOffset = batch * p.headSizeCq;
        MatmulQcQr(offset);

        const int64_t head = blockIdx_ * p.mm4SingleCoreBatch;
        const int64_t weightOffset = head * p.headSizeCkv * p.dimHeadSizeQc;
        if (blockIdx_ < p.mm4BlockNum && mmQnParam_.k <= mmQnParam_.baseK) {
            LoadL1B<bfloat16_t, DataFormat::ND, false>(weightUkGm_[weightOffset], mmQnParam_.n, mmQnParam_.n,
                                                       mmQnParam_.k, mmQnParam_.k, bufParam_);
            WaitFlag<HardEvent::MTE2_MTE1>(B_EVENT0 + (bufParam_.bL1BufIter & 1u));
        }
        CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_FIX>(FINISH_MM_QCQR);
        WaitAllCore<SYNC_MODE_ALL_CUBE, PIPE_FIX>(FINISH_MM_ALL);
        if (blockIdx_ < p.mm4BlockNum) {
            const int64_t heads = blockIdx_ + 1 == p.mm4BlockNum ? p.numHeadSize - head : p.mm4SingleCoreBatch;
            MatmulQn(head * (p.dimHeadSizeQc + p.dimHeadRope), weightOffset,
                     (batch * p.numHeadSize + head) * p.headSizeCkv, heads);
        }
    }

    __aicore__ inline void WriteRow(GlobalTensor<bfloat16_t> dst, LocalTensor<bfloat16_t> src, uint32_t cols)
    {
        Fence<HardEvent::V_MTE3>();
        DataCopy(dst, src, cols);
        Fence<HardEvent::MTE3_V>();
        Fence<HardEvent::MTE3_MTE2>();
    }

    __aicore__ inline void ScatterPackedKV(int64_t token, int64_t row, uint32_t phase)
    {
        const auto& p = *baseParams_;
        int64_t slot = cacheIndexGm_(token);
        if (slot < 0 || slot >= static_cast<int64_t>(p.blockNum) * p.blockSize) {
            return;
        }
        const int64_t offset = (slot / p.blockSize) * p.kvCacheStride0 + (slot % p.blockSize) * p.dtileSize;
        const int64_t input = row * p.dtileSize;
        auto packed = shareBuffer_.Get<bfloat16_t>();
        auto tmp = packed[p.dtileSize].ReinterpretCast<uint8_t>();
        Fence<HardEvent::V_MTE2>();
        Fence<HardEvent::MTE3_MTE2>();
        Normalize(packed, mmCkvKrResGm_[input], rmsnormGammaCkvLocal_, tmp,
                  {p.reciprocalCkv, p.epsilonCkv, 1, p.headSizeCkv, p.kcScale, p.isKcScaleEnable});
        // RoPE reuses only the RMSNorm scratch. Keep both results alive until MTE3 completes.
        Fence<HardEvent::V_MTE2>();
        Rotate(packed[p.headSizeCkv], mmCkvKrResGm_[input + p.headSizeCkv],
               cosLocal_[phase], sinLocal_[phase], tmp, {1, p.dimHeadRope, p.dtileSize});
        WriteRow(kvCacheGm_[offset], packed, p.dtileSize);
    }

    __aicore__ inline void AivProcess(int64_t batch, uint32_t step)
    {
        const auto& p = *baseParams_;
        const uint32_t extra = step % vectorCoreNum_;
        const uint32_t regular = step / vectorCoreNum_;
        const uint32_t rows = blockIdx_ >= vectorCoreNum_ ? 0 : regular + (blockIdx_ < extra);
        const int64_t first = blockIdx_ * regular + (blockIdx_ < extra ? blockIdx_ : extra);
        auto out = shareBuffer_.Get<bfloat16_t>();
        if (batch == 0) {
            DataCopy(rmsnormGammaCqLocal_, rmsnormGammaCqGm_, p.headSizeCq);
            DataCopy(rmsnormGammaCkvLocal_, rmsnormGammaCkvGm_, p.headSizeCkv);
        }
        if (rows != 0) {
            auto tmp = shareBuffer_.Get<uint8_t>();
            GatherSinCos(cosLocal_, sinLocal_, ropeCosGm_, ropeSinGm_, batch + first, rows, tmp, p.dimHeadRope);
        }
        CrossCoreWaitFlag(FINISH_MM_CQ);
        WaitAllCore<SYNC_MODE_ALL_VEC, PIPE_MTE3>(FINISH_VEC_ALL);
        for (uint32_t i = 0; i < rows; i++) {
            Fence<HardEvent::V_MTE2, EVENT_ID1>();
            Normalize(out, mmCqResGm_[(first + i) * p.headSizeCq], rmsnormGammaCqLocal_,
                      out[p.headSizeCq].ReinterpretCast<uint8_t>(),
                      {p.reciprocalCq, p.epsilonCq, 1, p.headSizeCq, p.qcQrScale, p.isQcQrScaleEnable});
            WriteRow(rmsNormCqResGm_[(batch + first + i) * p.headSizeCq], out, p.headSizeCq);
        }
        WaitAllCore<SYNC_MODE_ALL_VEC, PIPE_MTE3>(FINISH_VEC_ALL);
        CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_MTE3>(FINISH_VEC_RMSNORM_CQ);
        CrossCoreWaitFlag(FINISH_MM_CKVKR);
        WaitAllCore<SYNC_MODE_ALL_VEC, PIPE_MTE3>(FINISH_VEC_ALL);
        for (uint32_t i = 0; i < rows; i++) {
            ScatterPackedKV(batch + first + i, first + i, i * p.dimHeadRope);
        }
        CrossCoreSetFlag<SYNC_MODE_CUBE_VEC, PIPE_MTE3>(FINISH_VEC_CKVKR);
        CrossCoreWaitFlag(FINISH_MM_QCQR);
        WaitAllCore<SYNC_MODE_ALL_VEC, PIPE_MTE3>(FINISH_VEC_ALL);
        for (uint32_t i = 0; i < rows; i++) {
            const int64_t src = (first + i) * (p.headSizeQc + p.headSizeQr) + p.dimHeadSizeQc;
            Rotate(out, mmQcQrResGm_[src], cosLocal_[i * p.dimHeadRope], sinLocal_[i * p.dimHeadRope],
                   out[p.headSizeQr].ReinterpretCast<uint8_t>(),
                   {p.numHeadSize, p.dimHeadRope, p.dimHeadSizeQc + p.dimHeadRope});
            WriteRow(qrOutGm_[(batch + first + i) * p.headSizeQr], out, p.headSizeQr);
        }
    }
};

__aicore__ inline void RunArch22(AscendC::TPipe* pipe, const optiling::MlaPrologTilingData* data,
                                 GM_ADDR tokenX, GM_ADDR weightDq, GM_ADDR weightUqQr, GM_ADDR weightUk, GM_ADDR weightDkvKr,
                                 GM_ADDR gammaCq, GM_ADDR gammaCkv, GM_ADDR sin, GM_ADDR cos, GM_ADDR cacheRef,
                                 GM_ADDR cacheIndex, GM_ADDR query, GM_ADDR queryRope, GM_ADDR queryNorm, GM_ADDR workspace)
{
    PackedBf16Arch22 op(pipe, &data->baseParams);
    op.Init(tokenX, weightDq, weightUqQr, weightUk, weightDkvKr, gammaCq, gammaCkv, sin, cos, cacheRef,
            cacheIndex, query, queryRope, queryNorm, workspace);
    op.Process();
}
} // namespace PackedMlaProlog
