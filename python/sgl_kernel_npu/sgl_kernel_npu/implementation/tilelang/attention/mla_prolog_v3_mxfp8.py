# BSD 3-Clause License
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""MXFP8 projections and BF16 cache for Ascend 950 MLA Prolog V3."""

import math
from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S

from ...utils.device_utils import device_index_of, get_npu_core_counts
from .mla_prolog_v3 import _backtrack, _nd, _project, _row_tile


def prepare_mx_weights(inputs):
    """Pack immutable projection weights once before capture or benchmarking.

    Preserve the logical [K,N] dimensions, but make K the contiguous axis.
    Reinterpreting FP8 as bytes avoids an FP8-specific transpose operation.
    """
    result = dict(inputs)
    for name in ("weight_dq", "weight_dkv_kr", "weight_uq_qr"):
        w = inputs[name]
        if w.stride() != (1, w.size(0)):
            packed = _nd(w).view(torch.uint8).t().contiguous()
            result[name] = packed.view(w.dtype).t()
    w_uk = inputs["weight_uk"]
    if w_uk.stride(-2) != 1 or not w_uk.transpose(-1, -2).is_contiguous():
        result["weight_uk"] = _nd(w_uk).transpose(-1, -2).contiguous().transpose(-1, -2)
    return result


@lru_cache(maxsize=64)
def _compile_mx_projection(blocks, k, n, bm, bn, bk, packed, backtrack=0):
    # One E8M0 byte per 32 elements along K. The SF_K layout inferred from
    # gemm_blockscaled pairs adjacent bytes during the GM -> L1 copy.
    BM, BN, BK = bm, bn, bk
    K, N, SK = k, n, k // 32
    NT, KT, BS = N // BN, K // BK, BK // 32
    W0, W1 = (N, K) if packed else (K, N)
    STAGES = 2 if KT > 1 else 0

    @T.prim_func
    def main(
        X: T.Tensor((T.dynamic("R"), K), "float8_e4m3fn"),
        W: T.Tensor((W0, W1), "float8_e4m3fn"),
        SX: T.Tensor((T.dynamic("R"), SK), "uint8"),
        SW: T.Tensor((N, SK), "uint8"),
        Y: T.Tensor((T.dynamic("R"), N), "float32"),
        rows: T.int32,
    ):
        with T.Kernel(blocks) as bx:
            a = T.alloc_l1((BM, BK), "float8_e4m3fn")
            b = T.alloc_l1((BN, BK), "float8_e4m3fn")
            sa = T.alloc_l1((BM, SK), "uint8")
            sb = T.alloc_l1((BN, SK), "uint8")
            c = T.alloc_l0c((BM, BN), "float32")
            total = ((rows + BM - 1) // BM) * NT
            for it in T.serial((total + blocks - 1) // blocks):
                task = it * blocks + bx
                if task < total:
                    row = task // NT * BM
                    col = task % NT * BN
                    load = T.min(rows - row, BM)
                    extra = T.if_then_else(load < BM, backtrack, 0) if backtrack else 0
                    valid = T.if_then_else((rows - row > BM) & (rows - row < 2 * BM), BM - backtrack, load + extra) if backtrack else load
                    src = row - extra
                    # Load all E8M0 bytes once per output tile, retaining
                    # them in L1 while A/B alternate in the pipeline.
                    T.copy(SX[src : src + load + extra, 0:SK], sa[0:load + extra, 0:SK])
                    T.copy(SW[col : col + BN, 0:SK], sb)
                    for j in T.Pipelined(KT, num_stages=STAGES):
                        ks = j * BK
                        ss = j * BS
                        T.copy(X[src : src + load + extra, ks : ks + BK], a[0:load + extra, 0:BK])
                        if packed:
                            T.copy(W[col : col + BN, ks : ks + BK], b)
                        else:
                            T.copy(W[ks : ks + BK, col : col + BN], b, transpose=True)
                        T.gemm_blockscaled(
                            a, b, c, sa[0:BM, ss : ss + BS], sb[0:BN, ss : ss + BS],
                            transpose_B=True, clear_accum=(j == 0),
                        )
                    T.copy(c[0:valid, 0:BN], Y[src : src + valid, col : col + BN])

    return tilelang.compile(main, target="ascend")


@lru_cache(maxsize=32)
def _compile_mx_first_pair(blocks, k, rank, bm, bk, backtrack=0):
    """Issue Cq then CkvKr tiles from a single queue of work per Cube.

    Two independent output tensors preserve each consumer's contiguous rows.
    The two sets of weights and scales can reside in unrelated allocations.
    """
    # 22 Cq tiles and 6 CkvKr tiles occupy exactly one wave on 28 Cubes.
    bn = 96 if (blocks, k, rank) == (28, 6144, 2048) else 64
    BM, BN, BK = bm, bn, bk
    K, N, SK = k, rank, k // 32
    NQ = (N + BN - 1) // BN
    NT, KT, BS = NQ + 576 // BN, K // BK, BK // 32
    # Back up the final full-width Cq load, reduce the preceding store
    # by the overlap, then start CkvKr exactly at column N.
    OVER = NQ * BN - N
    STAGES = 2 if KT > 1 else 0

    @T.prim_func
    def main(
        X: T.Tensor((T.dynamic("R"), K), "float8_e4m3fn"),
        Wq: T.Tensor((N, K), "float8_e4m3fn"),
        Wkv: T.Tensor((576, K), "float8_e4m3fn"),
        SX: T.Tensor((T.dynamic("R"), SK), "uint8"),
        SQ: T.Tensor((N, SK), "uint8"),
        SKV: T.Tensor((576, SK), "uint8"),
        Cq: T.Tensor((T.dynamic("R"), N), "float32"),
        CkvKr: T.Tensor((T.dynamic("R"), 576), "float32"),
        rows: T.int32,
    ):
        with T.Kernel(blocks) as bx:
            a = T.alloc_l1((BM, BK), "float8_e4m3fn")
            b = T.alloc_l1((BN, BK), "float8_e4m3fn")
            sa = T.alloc_l1((BM, SK), "uint8")
            sb = T.alloc_l1((BN, SK), "uint8")
            c = T.alloc_l0c((BM, BN), "float32")
            if KT > 1:
                T.annotate_buffer_versions({a: 2, b: 2, sa: 1, sb: 1})
            total = ((rows + BM - 1) // BM) * NT
            for it in T.serial((total + blocks - 1) // blocks):
                task = it * blocks + bx
                if task < total:
                    row = task // NT * BM
                    tile = task % NT
                    col = T.if_then_else(tile >= NQ - 1, tile * BN - OVER, tile * BN) if OVER else tile * BN
                    width = T.if_then_else(tile == NQ - 2, BN - OVER, BN) if OVER else BN
                    load = T.min(rows - row, BM)
                    extra = T.if_then_else(load < BM, backtrack, 0) if backtrack else 0
                    valid = T.if_then_else((rows - row > BM) & (rows - row < 2 * BM), BM - backtrack, load + extra) if backtrack else load
                    src = row - extra
                    T.copy(SX[src : src + load + extra, 0:SK], sa[0:load + extra, 0:SK])
                    if col < N:
                        T.copy(SQ[col : col + BN, 0:SK], sb)
                    else:
                        T.copy(SKV[col - N : col - N + BN, 0:SK], sb)
                    for j in T.Pipelined(KT, num_stages=STAGES):
                        ks = j * BK
                        ss = j * BS
                        T.copy(X[src : src + load + extra, ks : ks + BK], a[0:load + extra, 0:BK])
                        if col < N:
                            T.copy(Wq[col : col + BN, ks : ks + BK], b)
                        else:
                            T.copy(Wkv[col - N : col - N + BN, ks : ks + BK], b)
                        T.gemm_blockscaled(
                            a, b, c, sa[0:BM, ss : ss + BS], sb[0:BN, ss : ss + BS],
                            transpose_B=True, clear_accum=(j == 0),
                        )
                    if col < N:
                        T.copy(c[0:valid, 0:width], Cq[src : src + valid, col : col + width])
                    else:
                        T.copy(c[0:valid, 0:BN], CkvKr[src : src + valid, col - N : col - N + BN])

    return tilelang.compile(main, target="ascend")


def _mx_tile(rows, k):
    bm = _row_tile(rows)
    bk = 1024 if k % 1024 == 0 else 512 if k % 512 == 0 else 256
    return bm, bk


def _project_mx_pair(x, wq, wkv, sx, sq, skv, blocks):
    rows, k = x.shape
    rank = wq.size(1)
    if wq.stride() != (1, k) or wkv.stride() != (1, k):
        # Raw ND or NZ caller. Never transpose or concatenate the two
        # weight matrices at runtime just to enable the paired launch.
        return _project_mx(x, wq, sx, sq, blocks), _project_mx(x, wkv, sx, skv, blocks)
    if (
        k % 256 or k > 16384 or rank % 64 or wq.shape != (k, rank) or wkv.shape != (k, 576)
        or sx.shape != (rows, k // 32) or sq.shape != (rank, k // 32) or skv.shape != (576, k // 32)
    ):
        raise ValueError("Invalid paired MXFP8 projection weights or E8M0 scales")
    cq = x.new_empty((rows, rank), dtype=torch.float32)
    ckv_kr = x.new_empty((rows, 576), dtype=torch.float32)
    bm, bk = _mx_tile(rows, k)
    if (blocks, k, rank) == (28, 6144, 2048) and 64 < rows <= 128:
        # One M tile, using the NZ pitch of the valid rows.
        bm = (rows + 15) // 16 * 16
    _compile_mx_first_pair(blocks, k, rank, bm, bk, _backtrack(rows, bm))(
        x, wq.t(), wkv.t(), sx.contiguous().view(torch.uint8),
        sq.contiguous().view(torch.uint8), skv.contiguous().view(torch.uint8), cq, ckv_kr, rows,
    )
    return cq, ckv_kr


def _project_mx(x, w, sx, sw, blocks):
    rows, k = x.shape
    n = w.size(1)
    if k % 256 or k > 16384 or n % 64 or w.shape != (k, n):
        raise ValueError("MXFP8 projection requires [R,K] x [K,N], K % 256 == N % 64 == 0")
    if sx.shape != (rows, k // 32) or sw.shape != (n, k // 32):
        raise ValueError("Expected E8M0 scales [rows,K/32] and [N,K/32]")
    y = x.new_empty((rows, n), dtype=torch.float32)
    bm, bk = _mx_tile(rows, k)
    bn = 128 if n >= 4096 and n % 128 == 0 else 64
    packed = w.stride() == (1, k)
    _compile_mx_projection(blocks, k, n, bm, bn, bk, packed, _backtrack(rows, bm))(
        x, w.t() if packed else _nd(w), sx.contiguous().view(torch.uint8), sw.contiguous().view(torch.uint8), y, rows
    )
    return y


@lru_cache(maxsize=16)
def _compile_mx_quant(cores, rank, normalize):
    """RMSNorm and group-32 MX quantization with the BF16 intermediate in UB."""
    D, G, INV = rank, rank // 32, 1.0 / rank
    IN = "float32" if normalize else "bfloat16"

    @T.prim_func
    def main(
        X: T.Tensor((T.dynamic("R"), D), IN),
        Gamma: T.Tensor((D,), "bfloat16"),
        Y: T.Tensor((T.dynamic("R"), D), "float8_e4m3fn"),
        Scale: T.Tensor((T.dynamic("R"), G), "uint8"),
        rows: T.int32,
        eps: T.float32,
        gain: T.float32,
    ):
        with T.Kernel(cores) as core:
            raw = T.alloc_shared((D,), "float32")
            w = T.alloc_shared((D,), "bfloat16")
            x = T.alloc_shared((D + 32,), "bfloat16")
            y = T.alloc_shared((D,), "float8_e4m3fn")
            scale = T.alloc_shared((G,), "uint8")
            if normalize:
                T.copy(Gamma, w)
            for it in T.serial((rows + cores - 1) // cores):
                row = it * cores + core
                if row < rows:
                    if normalize:
                        T.copy(X[row, 0:D], raw)
                    else:
                        T.copy(X[row, 0:D], x[0:D])
                    with T.SimdVF():
                        if normalize:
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

    return tilelang.compile(main, target="ascend")


def _quant_mx(x, cores, gamma=None, epsilon=1e-5, gain=1.0):
    """Quantize BF16 rows, or normalize FP32 Cq and quantize in the same VF."""
    rows, rank = x.shape
    normalize = gamma is not None
    if normalize:
        if rank % 128 or x.dtype != torch.float32 or gamma.shape != (rank,) or gamma.dtype != torch.bfloat16:
            raise ValueError("Expected FP32 Cq and BF16 gamma with a width divisible by 128")
        gamma = gamma.contiguous()
    elif rank % 32 or x.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 rows of whole 32-element groups")
    if not x.is_contiguous():
        raise ValueError("MX quantization requires contiguous rows")
    y = x.new_empty((rows, rank), dtype=torch.float8_e4m3fn)
    raw = x.new_empty((rows, rank // 32), dtype=torch.uint8)
    if rows:
        # The standalone specialization does not access the Gamma argument.
        _compile_mx_quant(cores, rank, normalize)(
            x, gamma if normalize else x[0], y, raw, rows, float(epsilon), float(gain)
        )
    return y, raw.view(torch.float8_e8m0fnu)


@lru_cache(maxsize=32)
def _compile_mx_rope(cores, heads, dim, index_dtype, write_cache, group):
    # Process complete FP32 heads so that no separate FP32 -> BF16 cast
    # or Ckv normalization kernel is needed. In the K specialization Aux
    # is gamma[1,512]. In the Q specialization it receives packed Qc rows.
    H, D, G = heads, dim, group
    P = H * (D + 64)
    SPAN = G * (D + 64)
    OFFSET = G * D
    OUT = 576 if write_cache else H * 64
    GROUPS = H // G

    @T.prim_func
    def main(
        X: T.Tensor((T.dynamic("R"), P), "float32"),
        Aux: T.Tensor((T.dynamic("A"), H * D), "bfloat16"),
        Sin: T.Tensor((T.dynamic("R"), 64), "bfloat16"),
        Cos: T.Tensor((T.dynamic("R"), 64), "bfloat16"),
        Index: T.Tensor((T.dynamic("R"),), index_dtype),
        Y: T.Tensor((T.dynamic("N"), OUT), "bfloat16"),
        rows: T.int32,
        capacity: T.int64,
        page: T.int64,
        gap: T.int64,
        eps: T.float32,
        scale: T.float32,
    ):
        with T.Kernel(cores) as core:
            x = T.alloc_shared((SPAN + 64,), "float32")
            w = T.alloc_shared((D,), "bfloat16")
            sin = T.alloc_shared((96,), "bfloat16")
            cos = T.alloc_shared((96,), "bfloat16")
            y = T.alloc_shared((SPAN,), "bfloat16")
            if write_cache:
                T.copy(Aux[0, 0:D], w)
            total = rows * GROUPS
            for it in T.serial((total + cores - 1) // cores):
                tid = it * cores + core
                if tid < total:
                    row = tid // GROUPS
                    head = tid % GROUPS * G
                    start = head * (D + 64)
                    T.copy(X[row, start : start + SPAN], x[0:SPAN])
                    T.copy(Sin[row, 0:64], sin[0:64])
                    T.copy(Cos[row, 0:64], cos[0:64])
                    with T.SimdVF():
                        full = S.pset(32)
                        half = S.pset(32, "PAT_VL32")
                        if write_cache:
                            acc = S.alloc_local((2,), "float32")
                            acc[0] = S.vdup(T.float32(0.0), "float32", full)
                            acc[1] = S.vdup(T.float32(0.0), "float32", full)
                            for i in range(0, D, 128):
                                a = S.vld(x[i])
                                b = S.vld(x[i + 64])
                                S.vmula(acc[0], a, a, full)
                                S.vmula(acc[1], b, b, full)
                            sq = S.vcadd(S.vadd(acc[0], acc[1], full), full)
                            var = S.vadds(S.vmuls(sq, T.float32(1.0 / 512.0), full), eps, full)
                            rms = S.vdupv(S.vsqrt(var, full), full)
                            for i in range(0, D, 64):
                                xv = S.vdiv(S.vld(x[i]), rms, full)
                                gamma = S.vcvt(S.vld(w[i], "UNPK_B16"), "float32", full)
                                z = S.vmuls(S.vmul(xv, gamma, full), scale, full)
                                S.vsts(y[i], S.vcvt(z, "bfloat16", full), full, "PK_B32")
                        c0 = S.vcvt(S.vld(cos[0], "UNPK_B16"), "float32", half)
                        c1 = S.vcvt(S.vld(cos[32], "UNPK_B16"), "float32", half)
                        s0 = S.vcvt(S.vld(sin[0], "UNPK_B16"), "float32", half)
                        s1 = S.vcvt(S.vld(sin[32], "UNPK_B16"), "float32", half)
                        for h in range(G):
                            if not write_cache:
                                for i in range(0, D, 64):
                                    v = S.vld(x[h * (D + 64) + i])
                                    bf = S.vcvt(v, "bfloat16", full)
                                    S.vsts(y[h * D + i], bf, full, "PK_B32")
                            even, odd = S.vld2(x[h * (D + 64) + D], "DINTLV_B32")
                            real = S.vsub(S.vmul(even, c0, half), S.vmul(odd, s0, half), half)
                            imag = S.vadd(S.vmul(odd, c1, half), S.vmul(even, s1, half), half)
                            lo = S.vcvt(real, "bfloat16", half)
                            hi = S.vcvt(imag, "bfloat16", half)
                            S.vsts(y[OFFSET + h * 64], lo, half, "PK_B32", extent=32)
                            S.vsts(y[OFFSET + h * 64 + 32], hi, half, "PK_B32", extent=32)
                    if write_cache:
                        slot = T.alloc_var(T.int64, T.int64(Index[row]))
                        if slot >= 0 and slot < capacity:
                            physical = slot + (slot // page) * gap
                            T.copy(y, Y[physical, 0:576])
                    else:
                        T.copy(y[0:OFFSET], Aux[row, head * D : head * D + OFFSET])
                        T.copy(y[OFFSET:SPAN], Y[row, head * 64 : head * 64 + G * 64])

    return tilelang.compile(main, target="ascend")


@lru_cache(maxsize=32)
def _compile_mx_parallel(blocks, k, n, bm, bn, bk, index_dtype, backtrack=0):
    """Overlap the Qc/Qr projection with the independent packed KV writer.

    The preceding projections and RMSNorm have already completed in this
    stream. The AIC and the two AIVs have no producer/consumer dependency
    inside this launch. The next launch consumes the complete QcQr result.
    """
    BM, BN, BK = bm, bn, bk
    K, N, SK = k, n, k // 32
    NT, KT, BS = (N + BN - 1) // BN, K // BK, BK // 32
    # For N=4096, the last 160-wide read backs up 64 columns.
    # Shorten the previous store so the two Cubes never race.
    OVER = NT * BN - N
    STAGES = 2 if KT > 1 else 0
    CORES = 2 * blocks
    # Budget two FP8 panels and the full E8M0 scales together in L1.
    DOUBLE = KT > 1 and (BM + BN) * (2 * BK + SK) <= 480 * 1024

    @T.prim_func
    def main(
        X: T.Tensor((T.dynamic("R"), K), "float8_e4m3fn"),
        W: T.Tensor((N, K), "float8_e4m3fn"),
        SX: T.Tensor((T.dynamic("R"), SK), "uint8"),
        SW: T.Tensor((N, SK), "uint8"),
        QcQr: T.Tensor((T.dynamic("R"), N), "float32"),
        CkvKr: T.Tensor((T.dynamic("R"), 576), "float32"),
        Gamma: T.Tensor((512,), "bfloat16"),
        Sin: T.Tensor((T.dynamic("R"), 64), "bfloat16"),
        Cos: T.Tensor((T.dynamic("R"), 64), "bfloat16"),
        Index: T.Tensor((T.dynamic("R"),), index_dtype),
        Cache: T.Tensor((T.dynamic("L"), 576), "bfloat16"),
        rows: T.int32,
        capacity: T.int64,
        page: T.int64,
        gap: T.int64,
        eps: T.float32,
        scale: T.float32,
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            T.assume_no_conflict(Cache)
            # TileLang assigns the L1/L0C loop to the AIC and the UB
            # loop to the AIVs. Only the latter uses the sub-block id.
            a = T.alloc_l1((BM, BK), "float8_e4m3fn")
            b = T.alloc_l1((BN, BK), "float8_e4m3fn")
            sa = T.alloc_l1((BM, SK), "uint8")
            sb = T.alloc_l1((BN, SK), "uint8")
            c = T.alloc_l0c((BM, BN), "float32")
            if DOUBLE:
                T.annotate_buffer_versions({a: 2, b: 2, sa: 1, sb: 1})
            x = T.alloc_shared((640,), "float32")
            w = T.alloc_shared((512,), "bfloat16")
            sin = T.alloc_shared((96,), "bfloat16")
            cos = T.alloc_shared((96,), "bfloat16")
            y = T.alloc_shared((576,), "bfloat16")

            total = ((rows + BM - 1) // BM) * NT
            for it in T.serial((total + blocks - 1) // blocks):
                task = it * blocks + bx
                if task < total:
                    row = task // NT * BM
                    tile = task % NT
                    col = T.if_then_else(tile == NT - 1, tile * BN - OVER, tile * BN) if OVER else tile * BN
                    width = T.if_then_else(tile == NT - 2, BN - OVER, BN) if OVER else BN
                    load = T.min(rows - row, BM)
                    extra = T.if_then_else(load < BM, backtrack, 0) if backtrack else 0
                    valid = T.if_then_else((rows - row > BM) & (rows - row < 2 * BM), BM - backtrack, load + extra) if backtrack else load
                    src = row - extra
                    T.copy(SX[src : src + load + extra, 0:SK], sa[0:load + extra, 0:SK])
                    T.copy(SW[col : col + BN, 0:SK], sb)
                    for j in T.Pipelined(KT, num_stages=STAGES):
                        ks = j * BK
                        ss = j * BS
                        T.copy(X[src : src + load + extra, ks : ks + BK], a[0:load + extra, 0:BK])
                        T.copy(W[col : col + BN, ks : ks + BK], b)
                        T.gemm_blockscaled(
                            a, b, c, sa[0:BM, ss : ss + BS], sb[0:BN, ss : ss + BS],
                            transpose_B=True, clear_accum=(j == 0),
                        )
                    T.copy(c[0:valid, 0:width], QcQr[src : src + valid, col : col + width])

            T.copy(Gamma, w)
            for irow in T.serial((rows + CORES - 1) // CORES):
                # The allocator gives each valid token a distinct physical slot.
                T.assume_no_conflict(Cache)
                vr = irow * CORES + bx * 2 + sid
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

    return tilelang.compile(main, target="ascend")


def mla_prolog_v3_mxfp8(
    token_x,
    weight_dq,
    weight_uq_qr,
    weight_uk,
    weight_dkv_kr,
    rmsnorm_gamma_cq,
    rmsnorm_gamma_ckv,
    rope_sin,
    rope_cos,
    kv_cache,
    kr_cache,
    *,
    dequant_scale_x,
    dequant_scale_w_dq,
    dequant_scale_w_uq_qr,
    dequant_scale_w_dkv_kr,
    cache_index,
    cache_mode="PA_BSND",
    query_norm_flag=False,
    weight_quant_mode=3,
    kv_cache_quant_mode=0,
    query_quant_mode=0,
    ckvkr_repo_mode=0,
    quant_scale_repo_mode=0,
    rmsnorm_epsilon_cq=1e-5,
    rmsnorm_epsilon_ckv=1e-5,
    qc_qr_scale=1.0,
    kc_scale=1.0,
    tile_size=128,
    _single_kernel=False,
    **kwargs,
):
    """Return the five V3 outputs using MX projections and a packed BF16 cache."""
    if (
        (weight_quant_mode, kv_cache_quant_mode, query_quant_mode) != (3, 0, 0)
        or quant_scale_repo_mode or ckvkr_repo_mode != 1
        or cache_mode != "PA_BSND" or kr_cache.numel()
        or any(value is not None for value in kwargs.values())
    ):
        raise NotImplementedError("Expected MXFP8 with BF16 packed PA_BSND and empty kr_cache")
    fp8 = (token_x, weight_dq, weight_uq_qr, weight_dkv_kr)
    scales = (dequant_scale_x, dequant_scale_w_dq, dequant_scale_w_uq_qr, dequant_scale_w_dkv_kr)
    bf16 = (weight_uk, rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos, kv_cache, kr_cache)
    if (
        token_x.device.type != "npu"
        or any(t is None or t.device != token_x.device for t in fp8 + scales + bf16 + (cache_index,))
        or any(t.dtype != torch.float8_e4m3fn for t in fp8)
        or any(t.dtype != torch.float8_e8m0fnu for t in scales)
        or any(t.dtype != torch.bfloat16 for t in bf16)
        or cache_index.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("Expected E4M3 projections, E8M0 scales, BF16 auxiliaries and integer slots on one NPU")
    if token_x.ndim not in (2, 3) or weight_uk.ndim != 3:
        raise ValueError("Expected token_x[T,H] or [B,S,H] and weight_uk[N,D,512]")
    batch = tuple(token_x.shape[:-1])
    rows, hidden = math.prod(batch), token_x.size(-1)
    heads, dim, latent = weight_uk.shape
    rank = rmsnorm_gamma_cq.numel()
    if (
        rows <= 0 or hidden <= 0 or hidden % 256 or rank <= 0 or rank > 16384 or rank % 256
        or heads <= 0 or dim not in (128, 192) or latent != 512
        or weight_dq.shape != (hidden, rank)
        or weight_dkv_kr.shape != (hidden, 576)
        or weight_uq_qr.shape != (rank, heads * (dim + 64))
        or rmsnorm_gamma_cq.shape != (rank,) or rmsnorm_gamma_ckv.shape != (512,)
        or rope_sin.shape != (*batch, 64) or rope_cos.shape != (*batch, 64)
        or kv_cache.ndim != 4 or kv_cache.shape[2:] != (1, 576)
        or cache_index.numel() != rows
    ):
        raise ValueError("Unsupported MXFP8 projection, normalization or cache shape")
    pages, page = kv_cache.shape[:2]
    stride, rem = divmod(kv_cache.stride(0), 576)
    if (
        not pages or not page or rem or stride < page
        or kv_cache.stride(1) != 576 or kv_cache.stride(3) != 1
    ):
        raise ValueError("Expected whole-row padding between non-empty cache pages")
    if not all(math.isfinite(v) and v > 0 for v in (rmsnorm_epsilon_cq, rmsnorm_epsilon_ckv)):
        raise ValueError("RMSNorm epsilon must be finite and positive")
    if not all(math.isfinite(v) for v in (kc_scale, qc_qr_scale)):
        raise ValueError("Projection scales must be finite")

    aic, aiv = get_npu_core_counts(device_index_of(token_x))
    x = token_x.contiguous().view(rows, hidden)
    slots = cache_index.contiguous().view(rows)
    sin = rope_sin.contiguous().view(rows, 64)
    cos = rope_cos.contiguous().view(rows, 64)
    sx = dequant_scale_x.reshape(rows, -1)
    if _single_kernel:
        from .mla_prolog_v3_mxfp8_single import run_single

        if (aic, aiv, hidden, rank, heads, dim) != (28, 56, 6144, 2048, 16, 192) or rows > 64:
            raise NotImplementedError(
                "tilelang_single requires 28 AICs, 56 AIVs, H=6144, rank=2048, 16 heads of 192+64, and 1-64 rows"
            )
        return run_single(
            x, weight_dq, weight_dkv_kr, weight_uq_qr, weight_uk, sx,
            dequant_scale_w_dq, dequant_scale_w_dkv_kr, dequant_scale_w_uq_qr,
            rmsnorm_gamma_cq, rmsnorm_gamma_ckv, sin, cos, slots, kv_cache, batch, stride,
            rmsnorm_epsilon_cq, qc_qr_scale, rmsnorm_epsilon_ckv, kc_scale, query_norm_flag,
        )
    cq, ckv_kr = _project_mx_pair(
        x, weight_dq, weight_dkv_kr, sx, dequant_scale_w_dq, dequant_scale_w_dkv_kr, aic
    )
    norm, norm_scale = _quant_mx(cq, aiv, rmsnorm_gamma_cq, rmsnorm_epsilon_cq, qc_qr_scale)
    idx_type = "int64" if slots.dtype == torch.int64 else "int32"
    physical = kv_cache.as_strided(((pages - 1) * stride + page, 576), (576, 1))
    n = heads * (dim + 64)
    if dequant_scale_w_uq_qr.shape != (n, rank // 32):
        raise ValueError("Expected WuqQr E8M0 scales [heads * (dim + 64), rank / 32]")
    uk_tile = None
    if aiv == 2 * aic and weight_uq_qr.stride() == (1, rank):
        bm, bk = _mx_tile(rows, rank)
        bn = 128 if n >= 4096 and n % 128 == 0 else 64
        if (aic, hidden, rank, n) == (28, 6144, 2048, 4096):
            # 26 column tiles fit in one wave. Reduce BK for taller panels.
            bn = 160
            if 64 < rows <= 128:
                bm = (rows + 15) // 16 * 16
                bk = 512
                if weight_uk.stride(-2) == 1 and weight_uk.transpose(-1, -2).is_contiguous():
                    uk_tile = bm
        qc_qr = cq.new_empty((rows, n))
        _compile_mx_parallel(aic, rank, n, bm, bn, bk, idx_type, _backtrack(rows, bm))(
            norm, weight_uq_qr.t(), norm_scale.view(torch.uint8),
            dequant_scale_w_uq_qr.contiguous().view(torch.uint8), qc_qr,
            ckv_kr, rmsnorm_gamma_ckv.contiguous(), sin, cos, slots, physical,
            rows, pages * page, page, stride - page, float(rmsnorm_epsilon_ckv), float(kc_scale),
        )
    else:
        qc_qr = _project_mx(norm, weight_uq_qr, norm_scale, dequant_scale_w_uq_qr, aic)
        _compile_mx_rope(aiv, 1, 512, idx_type, True, 1)(
            ckv_kr, rmsnorm_gamma_ckv.contiguous().view(1, 512), sin, cos, slots,
            physical, rows, pages * page, page, stride - page, float(rmsnorm_epsilon_ckv), float(kc_scale),
        )
    qc = kv_cache.new_empty((rows, heads * dim))
    qr = kv_cache.new_empty((rows, heads * 64))
    group = 4 if rows * heads >= 4 * aiv and heads % 4 == 0 else 1
    _compile_mx_rope(aiv, heads, dim, idx_type, False, group)(
        qc_qr, qc, sin, cos, slots, qr, rows, pages * page, page, stride - page, 0.0, 1.0
    )
    query = _project(qc, weight_uk, aic, row_tile=uk_tile)
    return (
        query.view(*batch, heads, 512),
        qr.view(*batch, heads, 64),
        x.new_empty((0,), dtype=torch.float32),
        norm.view(*batch, rank) if query_norm_flag else norm.new_empty((0,)),
        norm_scale if query_norm_flag else norm_scale.new_empty((0,)),
    )
