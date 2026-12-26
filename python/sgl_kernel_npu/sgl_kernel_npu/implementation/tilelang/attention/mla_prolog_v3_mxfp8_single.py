# BSD 3-Clause License
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Ascend 950 single-launch MXFP8 Prolog for short decode batches.

Native MXFP8 FRACTAL_NZ weights use the explicit split-N implementation
in mla_prolog_v3_mxfp8_nz. The following describes the packed ND path.

The 28 Cube blocks produce disjoint column ranges. Each of the 56 Vector
workers consumes whole rows. Synchronize all producers before publishing to
the companion cores, including workers without a valid row or column.
T.PerCoreTask binds a PIPE_MTE2 wait to its consumer's unconditional copy.
All other pipeline dependencies and buffer lifetimes use AutoSchedule.
"""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu
from tilelang.ascend.language import simd as S


@lru_cache(maxsize=16)
def _compile_single(BM, index_dtype):
    blocks, CORES = 28, 56
    # Keep the two double-buffered MX projections and BF16 Wuk in L1.
    K1, K2 = (1024 if BM == 16 else 512), 512
    D, G, INV = 2048, 64, 1.0 / 2048
    HEADS = 16
    # Use complete tokens for each AIV. An affine row index makes the two
    # AIVs' stores provably disjoint, also on a partial second pass.
    passes = (BM + CORES - 1) // CORES

    @T.macro
    def row_at(core, i, rows):
        return core + i * CORES if passes > 1 else core

    @T.macro
    def normalize_mx(X, Gamma, Y, Scale, rows, eps, gain, core):
        raw = T.alloc_shared((D,), "float32")
        w = T.alloc_shared((D,), "bfloat16")
        x = T.alloc_shared((D + 32,), "bfloat16")
        y = T.alloc_shared((D,), "float8_e4m3fn")
        scale = T.alloc_shared((G,), "uint8")
        with T.PerCoreTask():
            T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 9)
            T.copy(Gamma, w)
        for it in T.serial(passes):
            row = row_at(core, it, rows)
            if row < rows:
                T.copy(X[row, 0:D], raw)
                with T.SimdVF():
                    full = S.pset(32)
                    acc = S.alloc_local((2,), "float32")
                    acc[0] = S.vdup(T.float32(0.0), "float32", full)
                    acc[1] = S.vdup(T.float32(0.0), "float32", full)
                    for i in range(0, D, 128):
                        a = S.vld(raw[i])
                        b = S.vld(raw[i + 64])
                        S.vmula(acc[0], a, a, full)
                        S.vmula(acc[1], b, b, full)
                    sq = S.vcadd(S.vadd(acc[0], acc[1], full), full)
                    var = S.vadds(S.vmuls(sq, T.float32(INV), full), eps, full)
                    rms = S.vdupv(S.vsqrt(var, full), full)
                    for i in range(0, D, 64):
                        value = S.vdiv(S.vld(raw[i]), rms, full)
                        gamma = S.vcvt(S.vld(w[i], "UNPK_B16"), "float32", full)
                        z = S.vmuls(S.vmul(value, gamma, full), gain, full)
                        S.vsts(x[i], S.vcvt(z, "bfloat16", full), full, "PK_B32")
                    # The reference rounds to BF16 before measuring
                    # each group. Keep the same boundary inside UB.
                    S.mem_bar("VST_VLD")
                    half = S.pset(32, "PAT_VL32")
                    one = S.pset(8, "PAT_VL1")
                    zero = S.vdup(T.int32(0), "int32", half)
                    bias2 = S.vdup(T.int32(254), "int32", half)
                    for g in range(G):
                        v = S.vcvt(S.vld(x[g * 32], "UNPK_B16"), "float32", half)
                        peak = S.vdupv(S.vcmax(S.vabs(v, half), half), half)
                        bits = T.reinterpret(peak, "int32x64")
                        exp = S.vshrs(bits, T.int32(23), half)
                        # E4M3 has maximum normal exponent 8. Keep the
                        # exponent bias in the stored E8M0 byte.
                        finite = S.vmax(S.vadds(exp, T.int32(-8), half), zero, half)
                        nonfinite = S.vcmps(exp, T.int32(255), half, "eq")
                        sf = S.vsel(exp, finite, nonfinite)
                        sf_byte = T.reinterpret(sf, "uint8x256")
                        S.vsts(scale[g], sf_byte, one, "ONEPT_B8")
                        # For zero/subnormal groups the output is zero.
                        positive = S.vcmps(exp, T.int32(0), half, "gt")
                        inv = S.vsel(S.vsub(bias2, sf, half), zero, positive)
                        power = S.vshls(inv, T.int32(23), half)
                        z = S.vmul(v, T.reinterpret(power, "float32x64"), half)
                        # The A5 VF conversion can produce the E4M3 NaN code
                        # on overflow even with sat=True. Saturate explicitly.
                        z = S.vmaxs(z, T.float32(-448.0), half)
                        z = S.vmins(z, T.float32(448.0), half)
                        q = S.vcvt(z, "float8_e4m3fn", half, sat=True)
                        S.vsts(y[g * 32], q, half, "PK4_B32", extent=32)
                T.copy(y, Y[row, 0:D])
                T.copy(scale, Scale[row, 0:G])

    @T.macro
    def cache_rows(CkvKr, Gamma, Sin, Cos, Index, Cache, rows, capacity, page, gap, eps, scale, bx, sid):
        x = T.alloc_shared((640,), "float32")
        w = T.alloc_shared((512,), "bfloat16")
        sin = T.alloc_shared((96,), "bfloat16")
        cos = T.alloc_shared((96,), "bfloat16")
        y = T.alloc_shared((576,), "bfloat16")

        T.copy(Gamma, w)
        for irow in T.serial(passes):
            # The allocator gives each valid token a distinct physical slot.
            T.assume_no_conflict(Cache)
            vr = row_at(bx * 2 + sid, irow, rows)
            if vr < rows:
                T.copy(CkvKr[vr, 0:576], x[0:576])
                T.copy(Sin[vr, 0:64], sin[0:64])
                T.copy(Cos[vr, 0:64], cos[0:64])
                slot = T.alloc_var(T.int64, T.int64(Index[vr]))
                with T.SimdVF():
                    full = S.pset(32)
                    half = S.pset(32, "PAT_VL32")
                    acc = S.alloc_local((2,), "float32")
                    acc[0] = S.vdup(T.float32(0.0), "float32", full)
                    acc[1] = S.vdup(T.float32(0.0), "float32", full)
                    for i in range(0, 512, 128):
                        x0 = S.vld(x[i])
                        x1 = S.vld(x[i + 64])
                        S.vmula(acc[0], x0, x0, full)
                        S.vmula(acc[1], x1, x1, full)
                    sq = S.vcadd(S.vadd(acc[0], acc[1], full), full)
                    var = S.vadds(S.vmuls(sq, T.float32(1.0 / 512.0), full), eps, full)
                    rms = S.vdupv(S.vsqrt(var, full), full)
                    for i in range(0, 512, 64):
                        xv = S.vdiv(S.vld(x[i]), rms, full)
                        gamma = S.vcvt(S.vld(w[i], "UNPK_B16"), "float32", full)
                        z = S.vmuls(S.vmul(xv, gamma, full), scale, full)
                        S.vsts(y[i], S.vcvt(z, "bfloat16", full), full, "PK_B32")
                    c0 = S.vcvt(S.vld(cos[0], "UNPK_B16"), "float32", half)
                    c1 = S.vcvt(S.vld(cos[32], "UNPK_B16"), "float32", half)
                    s0 = S.vcvt(S.vld(sin[0], "UNPK_B16"), "float32", half)
                    s1 = S.vcvt(S.vld(sin[32], "UNPK_B16"), "float32", half)
                    even, odd = S.vld2(x[512], "DINTLV_B32")
                    real = S.vsub(S.vmul(even, c0, half), S.vmul(odd, s0, half), half)
                    imag = S.vadd(S.vmul(odd, c1, half), S.vmul(even, s1, half), half)
                    lo = S.vcvt(real, "bfloat16", half)
                    hi = S.vcvt(imag, "bfloat16", half)
                    S.vsts(y[512], lo, half, "PK_B32", extent=32)
                    S.vsts(y[544], hi, half, "PK_B32", extent=32)
                if slot >= 0 and slot < capacity:
                    physical = slot + (slot // page) * gap
                    T.assume_no_conflict(Cache[physical, 0:576])
                    T.copy(y, Cache[physical, 0:576])

    @T.macro
    def rotate(X, Aux, Sin, Cos, Y, rows, core):
        x = T.alloc_shared((passes * HEADS * 256 + 64,), "float32")
        sin = T.alloc_shared((96,), "bfloat16")
        cos = T.alloc_shared((96,), "bfloat16")
        q = T.alloc_shared((HEADS * 192,), "bfloat16")
        r = T.alloc_shared((HEADS * 64,), "bfloat16")
        with T.PerCoreTask():
            T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 13)
            T.copy(Sin[T.min(row_at(core, T.int32(0), rows), rows - 1), 0:64], sin[0:64])
        for i in T.unroll(passes):
            row = row_at(core, i, rows)
            offset = i * HEADS * 256
            if row < rows:
                T.copy(X[row, 0:4096], x[offset : offset + HEADS * 256])
                with T.SimdVF():
                    full = S.pset(32)
                    for h in range(HEADS):
                        for j in range(0, 192, 64):
                            v = S.vld(x[offset + h * 256 + j])
                            S.vsts(q[h * 192 + j], S.vcvt(v, "bfloat16", full), full, "PK_B32")
                T.copy(q, Aux[row, 0:3072])
        # Wuk reads Qc only. Publish it before computing Qr.
        T.ascend_sync_inter_arrive("PIPE_MTE3", 14)
        T.ascend_sync_inter_wait("PIPE_MTE3", 14)
        T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 15)
        for i in T.unroll(passes):
            row = row_at(core, i, rows)
            offset = i * HEADS * 256
            if row < rows:
                if i != 0:
                    T.copy(Sin[row, 0:64], sin[0:64])
                T.copy(Cos[row, 0:64], cos[0:64])
                with T.SimdVF():
                    half = S.pset(32, "PAT_VL32")
                    c0 = S.vcvt(S.vld(cos[0], "UNPK_B16"), "float32", half)
                    c1 = S.vcvt(S.vld(cos[32], "UNPK_B16"), "float32", half)
                    s0 = S.vcvt(S.vld(sin[0], "UNPK_B16"), "float32", half)
                    s1 = S.vcvt(S.vld(sin[32], "UNPK_B16"), "float32", half)
                    for h in range(HEADS):
                        even, odd = S.vld2(x[offset + h * 256 + 192], "DINTLV_B32")
                        real = S.vsub(S.vmul(even, c0, half), S.vmul(odd, s0, half), half)
                        imag = S.vadd(S.vmul(odd, c1, half), S.vmul(even, s1, half), half)
                        S.vsts(r[h * 64], S.vcvt(real, "bfloat16", half), half, "PK_B32", extent=32)
                        S.vsts(r[h * 64 + 32], S.vcvt(imag, "bfloat16", half), half, "PK_B32", extent=32)
                T.copy(r, Y[row, 0:1024])

    @T.prim_func
    def main(
        X: T.Tensor((T.dynamic("R"), 6144), "float8_e4m3fn"),
        Wq: T.Tensor((2048, 6144), "float8_e4m3fn"),
        Wkv: T.Tensor((576, 6144), "float8_e4m3fn"),
        SX: T.Tensor((T.dynamic("R"), 192), "uint8"),
        SQ: T.Tensor((2048, 192), "uint8"),
        SKV: T.Tensor((576, 192), "uint8"),
        Cq: T.Tensor((T.dynamic("R"), 2048), "float32"),
        CkvKr: T.Tensor((T.dynamic("R"), 576), "float32"),
        GammaQ: T.Tensor((2048,), "bfloat16"),
        Norm: T.Tensor((T.dynamic("R"), 2048), "float8_e4m3fn"),
        NS: T.Tensor((T.dynamic("R"), 64), "uint8"),
        W: T.Tensor((4096, 2048), "float8_e4m3fn"),
        SW: T.Tensor((4096, 64), "uint8"),
        QcQr: T.Tensor((T.dynamic("R"), 4096), "float32"),
        Gamma: T.Tensor((512,), "bfloat16"),
        Sin: T.Tensor((T.dynamic("R"), 64), "bfloat16"),
        Cos: T.Tensor((T.dynamic("R"), 64), "bfloat16"),
        Index: T.Tensor((T.dynamic("R"),), index_dtype),
        Cache: T.Tensor((T.dynamic("L"), 576), "bfloat16"),
        Qc: T.Tensor((T.dynamic("R"), 3072), "bfloat16"),
        Qr: T.Tensor((T.dynamic("R"), 1024), "bfloat16"),
        Wuk: T.Tensor((8192, 192), "bfloat16"),
        Q: T.Tensor((T.dynamic("R"), 8192), "bfloat16"),
        rows: T.int32, capacity: T.int64, page: T.int64, gap: T.int64,
        epsq: T.float32, gain: T.float32, eps: T.float32, scale: T.float32,
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            a1 = T.alloc_l1((BM, K1), "float8_e4m3fn")
            b1 = T.alloc_l1((96, K1), "float8_e4m3fn")
            sa1 = T.alloc_l1((BM, 192), "uint8")
            sb1 = T.alloc_l1((96, 192), "uint8")
            c1 = T.alloc_l0c((BM, 96), "float32")
            T.annotate_buffer_versions({a1: 2, b1: 2, sa1: 1, sb1: 1})
            a2 = T.alloc_l1((BM, K2), "float8_e4m3fn")
            b2 = T.alloc_l1((160, K2), "float8_e4m3fn")
            sa2 = T.alloc_l1((BM, 64), "uint8")
            sb2 = T.alloc_l1((160, 64), "uint8")
            c2 = T.alloc_l0c((BM, 160), "float32")
            T.annotate_buffer_versions({a2: 2, b2: 2, sa2: 1, sb2: 1})
            a3 = T.alloc_l1((BM, 192), "bfloat16")
            b3 = T.alloc_l1((64, 192), "bfloat16")
            c3 = T.alloc_l0c((BM, 64), "float32")
            # 22 Cq tiles and 6 CkvKr tiles. Shorten the penultimate Cq
            # store by 64 to give the final full-width tile exclusive ownership.
            col = T.if_then_else(bx >= 21, bx * 96 - 64, bx * 96)
            width = T.if_then_else(bx == 20, 32, 96)
            T.copy(SX[0:rows, 0:192], sa1[0:rows, 0:192])
            if bx < 22:
                T.copy(SQ[col : col + 96, 0:192], sb1)
            else:
                T.copy(SKV[col - 2048 : col - 2048 + 96, 0:192], sb1)
            for j in T.Pipelined(6144 // K1, num_stages=2):
                ks = j * K1
                ss = j * (K1 // 32)
                T.copy(X[0:rows, ks : ks + K1], a1[0:rows, 0:K1])
                if bx < 22:
                    T.copy(Wq[col : col + 96, ks : ks + K1], b1)
                else:
                    T.copy(Wkv[col - 2048 : col - 2048 + 96, ks : ks + K1], b1)
                T.gemm_blockscaled(
                    a1, b1, c1, sa1[0:BM, ss : ss + K1 // 32], sb1[0:96, ss : ss + K1 // 32],
                    transpose_B=True, clear_accum=(j == 0),
                )
            if bx < 22:
                T.copy(c1[0:rows, 0:width], Cq[0:rows, col : col + width])
            else:
                T.copy(c1[0:rows, 0:96], CkvKr[0:rows, col - 2048 : col - 2048 + 96])
            # Publish Cq and CkvKr only after all column stores have completed.
            T.ascend_sync_inter_arrive("PIPE_FIX", 8)
            T.ascend_sync_inter_wait("PIPE_FIX", 8)
            T.ascend_cross_core_set_flag(2, "PIPE_FIX", 9)

            normalize_mx(Cq, GammaQ, Norm, NS, rows, epsq, gain, bx * 2 + sid)
            T.ascend_sync_inter_arrive("PIPE_MTE3", 10)
            T.ascend_sync_inter_wait("PIPE_MTE3", 10)
            T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 11)
            # AIC starts QcQr while the AIVs handle the independent KV rows.
            cache_rows(CkvKr, Gamma, Sin, Cos, Index, Cache, rows, capacity, page, gap, eps, scale, bx, sid)

            with T.PerCoreTask():
                T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 11)
                T.copy(NS[0:rows, 0:64], sa2[0:rows, 0:64])
            # 26 x 160 covers 4096 output columns with a 64-column overlap.
            # The two idle blocks must participate in the barrier below.
            if bx < 26:
                col2 = T.if_then_else(bx == 25, bx * 160 - 64, bx * 160)
                width2 = T.if_then_else(bx == 24, 96, 160)
                T.copy(SW[col2 : col2 + 160, 0:64], sb2)
                for j in T.Pipelined(2048 // K2, num_stages=2):
                    ks = j * K2
                    ss = j * (K2 // 32)
                    T.copy(Norm[0:rows, ks : ks + K2], a2[0:rows, 0:K2])
                    T.copy(W[col2 : col2 + 160, ks : ks + K2], b2)
                    T.gemm_blockscaled(
                        a2, b2, c2, sa2[0:BM, ss : ss + K2 // 32], sb2[0:160, ss : ss + K2 // 32],
                        transpose_B=True, clear_accum=(j == 0),
                    )
                T.copy(c2[0:rows, 0:width2], QcQr[0:rows, col2 : col2 + width2])
            T.ascend_sync_inter_arrive("PIPE_FIX", 12)
            T.ascend_sync_inter_wait("PIPE_FIX", 12)
            T.ascend_cross_core_set_flag(2, "PIPE_FIX", 13)
            rotate(QcQr, Qc, Sin, Cos, Qr, rows, bx * 2 + sid)

            with T.PerCoreTask():
                T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 15)
                T.copy(Qc[0:rows, bx // 8 * 192 : bx // 8 * 192 + 192], a3[0:rows, 0:192])
            # Each head contributes eight 64-column tiles of the final query.
            for it in T.serial(5):
                task = it * blocks + bx
                if task < 128:
                    start = task // 8 * 192
                    out = task * 64
                    if it != 0:
                        T.copy(Qc[0:rows, start : start + 192], a3[0:rows, 0:192])
                    T.copy(Wuk[out : out + 64, 0:192], b3)
                    T.gemm(a3, b3, c3, transpose_B=True, clear_accum=True)
                    T.copy(c3[0:rows, 0:64], Q[0:rows, out : out + 64])
    return tilelang.compile(main, target="ascend")


def run_single(
    x, wq, wkv, wuq, wuk, sx, sq, skv, suq,
    gamma_q, gamma_kv, sin, cos, slots, cache, batch, stride,
    eps_q, gain, eps_kv, scale, query_norm_flag,
):
    """Accept the original three NZ weights and ND Wuk, or prepared ND inputs."""
    rows = x.shape[0]
    weights = (wq, wkv, wuq)
    nz = tuple(torch_npu.get_npu_format(w) == 29 for w in weights)
    if any(nz):
        if (
            not all(nz)
            or any(not w.is_contiguous() or w.storage_offset() for w in weights)
            or torch_npu.get_npu_format(wuk) == 29
            or not wuk.is_contiguous()
        ):
            raise ValueError("Expected full NZ matrices for all three MX weights and dense ND Wuk")
    else:
        if any(not w.t().is_contiguous() for w in weights) or not wuk.transpose(-1, -2).is_contiguous():
            raise ValueError("Use native NZ weights or call prepare_weights once for ND weights")
        wq, wkv, wuq = (w.t() for w in weights)
        wuk = wuk.transpose(-1, -2).view(8192, 192)
    if (sx.shape != (rows, 192) or sq.shape != (2048, 192)
            or skv.shape != (576, 192) or suq.shape != (4096, 64)):
        raise ValueError("Expected one E8M0 scale per 32 K elements of each MXFP8 matrix")
    pages, page = cache.shape[:2]
    physical = cache.as_strided(((pages - 1) * stride + page, 576), (576, 1))
    cq = x.new_empty((rows, 2048), dtype=torch.float32)
    ckv_kr = cq.new_empty((rows, 576))
    norm = x.new_empty((rows, 2048))
    norm_scale = sx.new_empty((rows, 64))
    qc_qr = cq.new_empty((rows, 4096))
    qc = cache.new_empty((rows, 3072))
    qr = cache.new_empty((rows, 1024))
    query = cache.new_empty((rows, 8192))
    bm = ((rows + 15) // 16) * 16
    index_dtype = "int64" if slots.dtype == torch.int64 else "int32"
    # For 33-48 ND rows the automatic schedule can return stale Qc/Qr data
    # on 950. Use the same explicit handoffs as the native NZ path.
    if all(nz) or bm == 48:
        from .mla_prolog_v3_mxfp8_nz import compile_aligned

        kernel = compile_aligned(bm, index_dtype, all(nz))
    else:
        kernel = _compile_single(bm, index_dtype)
    kernel(
        x, wq, wkv, sx.contiguous().view(torch.uint8), sq.contiguous().view(torch.uint8),
        skv.contiguous().view(torch.uint8), cq, ckv_kr, gamma_q.contiguous(), norm, norm_scale.view(torch.uint8),
        wuq, suq.contiguous().view(torch.uint8), qc_qr, gamma_kv.contiguous(), sin, cos, slots,
        physical, qc, qr, wuk, query, rows, pages * page, page, stride - page,
        float(eps_q), float(gain), float(eps_kv), float(scale),
    )
    return (
        query.view(*batch, 16, 512),
        qr.view(*batch, 16, 64),
        x.new_empty((0,), dtype=torch.float32),
        norm.view(*batch, 2048) if query_norm_flag else norm.new_empty((0,)),
        norm_scale if query_norm_flag else norm_scale.new_empty((0,)),
    )
