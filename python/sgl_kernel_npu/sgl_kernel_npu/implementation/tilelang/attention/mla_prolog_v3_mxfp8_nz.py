# BSD 3-Clause License
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""Ascend 950 single-kernel MLA Prolog for native FRACTAL_NZ MXFP8 weights.

In native mode the three E4M3 weights have logical shape [K, N], with physical order
[N // 32, K, 32]. Keep their existing storage and transpose on L1 -> L0B.
The BF16 [16, 192, 512] projection remains in ordinary row-major order.
This kernel uses the 22 / 9 / 16 / 16 split-N mapping, with two AIVs per AIC.
The ND specialization can also consume pretransposed weights with the same tiling.
All workers participate in the stage handoffs, including idle workers.
"""

from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tvm import tirx


@lru_cache(maxsize=16)
def compile_aligned(BM, index_dtype, native_nz):
    blocks, CORES = 28, 56
    # L1 K step for the down projections and the per-head up projection.
    K1, K2 = 1024, 512
    D, G, INV = 2048, 64, 1.0 / 2048
    # Balance contiguous token ranges among the RMSNorm and KV workers.
    passes = (BM + CORES - 1) // CORES

    @T.macro
    def row_at(core, i, rows):
        extra = T.max(0, rows - CORES)
        start = core + T.min(core, extra)
        return T.if_then_else((i == 0) | (core < extra), start + i, rows) if passes > 1 else core

    @T.macro
    def normalize_mx(X, w, Y, Scale, rows, eps, gain, core):
        raw = T.alloc_shared((D,), "float32")
        y = T.alloc_shared((D,), "float8_e4m3fn")
        scale = T.alloc_shared((G,), "uint8")
        T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 9)
        for it in T.serial(passes):
            # Each token has exactly one producer. The following MTE3 barrier
            # and flag 11 protect the later Cube reads of Norm and NS.
            row = row_at(core, it, rows)
            if row < rows:
                T.copy(X[row, 0:D], raw)
                T.ascend_set_flag("MTE2_V", 0)
                T.ascend_wait_flag("MTE2_V", 0)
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
                    # Quantize two independent 32-element groups in one register.
                    # Preserve the intermediate BF16 rounding before computing peaks.
                    low = S.pset(32, "PAT_VL32")
                    high = S.pnot(low, full)
                    one = S.pset(8, "PAT_VL1")
                    zero = S.vdup(T.int32(0), "int32", full)
                    bias2 = S.vdup(T.int32(254), "int32", full)
                    for i in range(0, D, 64):
                        value = S.vdiv(S.vld(raw[i]), rms, full)
                        gamma = S.vcvt(S.vld(w[i], "UNPK_B16"), "float32", full)
                        z = S.vmuls(S.vmul(value, gamma, full), gain, full)
                        rounded = S.vcvt(z, "bfloat16", full)
                        v = S.vcvt(rounded, "float32", full)
                        magnitude = S.vabs(v, full)
                        low_peak = S.vdupv(S.vcmax(magnitude, low), full)
                        high_peak = S.vdupv(S.vcmax(magnitude, high), full)
                        peak = S.vsel(low_peak, high_peak, low)
                        bits = T.reinterpret(peak, "int32x64")
                        exp = S.vshrs(bits, T.int32(23), full)
                        finite = S.vmax(S.vadds(exp, T.int32(-8), full), zero, full)
                        nonfinite = S.vcmps(exp, T.int32(255), full, "eq")
                        sf = S.vsel(exp, finite, nonfinite)
                        high_sf = S.vdupv(sf, full, "POS_HIGHEST")
                        S.vsts(scale[i // 32], T.reinterpret(sf, "uint8x256"), one, "ONEPT_B8")
                        S.vsts(
                            scale[i // 32 + 1], T.reinterpret(high_sf, "uint8x256"), one, "ONEPT_B8"
                        )
                        positive = S.vcmps(exp, T.int32(0), full, "gt")
                        inv = S.vsel(S.vsub(bias2, sf, full), zero, positive)
                        power = S.vshls(inv, T.int32(23), full)
                        scaled = S.vmul(v, T.reinterpret(power, "float32x64"), full)
                        clipped = S.vmins(
                            S.vmaxs(scaled, T.float32(-448.0), full), T.float32(448.0), full
                        )
                        q = S.vcvt(clipped, "float8_e4m3fn", full, sat=True)
                        S.vsts(y[i], q, full, "PK4_B32", extent=64)
                T.ascend_set_flag("V_MTE3", 0)
                T.ascend_wait_flag("V_MTE3", 0)
                T.copy(y, Y[row, 0:D])
                T.copy(scale, Scale[row, 0:G])
                T.ascend_set_flag("MTE3_MTE2", 0)
                T.ascend_wait_flag("MTE3_MTE2", 0)

    @T.macro
    def cache_rows(
        CkvKr, w, Sin, Cos, Index, Cache, rows, capacity, page, gap, eps, scale, bx, sid
    ):
        x = T.alloc_shared((640,), "float32")
        sin = T.alloc_shared((96,), "bfloat16")
        cos = T.alloc_shared((96,), "bfloat16")
        y = T.alloc_shared((576,), "bfloat16")

        T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 7)
        for irow in T.serial(passes):
            # The allocator gives each valid token a distinct physical slot.
            vr = row_at(bx * 2 + sid, irow, rows)
            if vr < rows:
                T.copy(CkvKr[vr, 0:576], x[0:576])
                T.copy(Sin[vr, 0:64], sin[0:64])
                T.copy(Cos[vr, 0:64], cos[0:64])
                slot = T.alloc_var(T.int64, T.int64(Index[vr]))
                T.ascend_set_flag("MTE2_V", 1)
                T.ascend_wait_flag("MTE2_V", 1)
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
                T.ascend_set_flag("V_MTE3", 1)
                T.ascend_wait_flag("V_MTE3", 1)
                if slot >= 0 and slot < capacity:
                    physical = slot + (slot // page) * gap
                    T.copy(y, Cache[physical, 0:576])
                T.ascend_set_flag("MTE3_MTE2", 1)
                T.ascend_wait_flag("MTE3_MTE2", 1)

    @T.macro
    def rotate(X, Aux, sin, cos, Y, rows, bx, sid):
        # Paired Vector workers own one head. Qc is split by channel, Qr by row.
        xq = T.alloc_shared((BM, 96), "float32")
        q = T.alloc_shared((BM, 96), "bfloat16")
        xr = T.alloc_shared((BM // 2, 64), "float32")
        r = T.alloc_shared((BM // 2, 64), "bfloat16")
        T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 13)
        if bx < 16:
            srcq = bx * 256 + sid * 96
            dstq = bx * 192 + sid * 96
            T.copy(X[0:rows, srcq : srcq + 96], xq[0:rows, 0:96])
            T.ascend_set_flag("MTE2_V", 2)
            T.ascend_wait_flag("MTE2_V", 2)
            with T.SimdVF():
                full = S.pset(32)
                for j in range(0, BM * 96, 64):
                    v = S.vld(xq[j // 96, j % 96])
                    S.vsts(q[j // 96, j % 96], S.vcvt(v, "bfloat16", full), full, "PK_B32")
            T.ascend_set_flag("V_MTE3", 2)
            T.ascend_wait_flag("V_MTE3", 2)
            T.copy(q[0:rows, 0:96], Aux[0:rows, dstq : dstq + 96])
            T.ascend_set_flag("MTE3_MTE2", 2)
            T.ascend_wait_flag("MTE3_MTE2", 2)
        # Qn consumes only this Cube's own two 96-column halves.
        T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 15)
        if bx < 16:
            nr = (rows + sid) // 2
            lo = (rows // 2) * sid
            if nr > 0:
                srcr = bx * 256 + 192
                dstr = bx * 64
                T.copy(X[lo : lo + nr, srcr : srcr + 64], xr[0:nr, 0:64])
                T.ascend_set_flag("MTE2_V", 3)
                T.ascend_wait_flag("MTE2_V", 3)
                with T.SimdVF():
                    half = S.pset(32, "PAT_VL32")
                    for h in range(BM // 2):
                        c0 = S.vcvt(S.vld(cos[h, 0], "UNPK_B16"), "float32", half)
                        c1 = S.vcvt(S.vld(cos[h, 32], "UNPK_B16"), "float32", half)
                        s0 = S.vcvt(S.vld(sin[h, 0], "UNPK_B16"), "float32", half)
                        s1 = S.vcvt(S.vld(sin[h, 32], "UNPK_B16"), "float32", half)
                        even, odd = S.vld2(xr[h, 0], "DINTLV_B32")
                        real = S.vsub(S.vmul(even, c0, half), S.vmul(odd, s0, half), half)
                        imag = S.vadd(S.vmul(odd, c1, half), S.vmul(even, s1, half), half)
                        S.vsts(r[h, 0], S.vcvt(real, "bfloat16", half), half, "PK_B32", extent=32)
                        S.vsts(r[h, 32], S.vcvt(imag, "bfloat16", half), half, "PK_B32", extent=32)
                T.ascend_set_flag("V_MTE3", 3)
                T.ascend_wait_flag("V_MTE3", 3)
                T.copy(r[0:nr, 0:64], Y[lo : lo + nr, dstr : dstr + 64])

    @T.macro
    def load_weight(gm, l1, col, j, width, depth, stride):
        # Each burst takes depth rows from one 32-channel NZ panel.
        # C API lengths and pitches are in bytes. T.copy would run ND2NZ again.
        if native_nz:
            T.evaluate(
                tirx.call_extern(
                    "void",
                    "asc_copy_gm2l1_align",
                    tirx.call_extern(
                        "handle",
                        "reinterpret_cast<__cbuf__ uint8_t*>",
                        T.access_ptr(l1[j % 2, 0, 0], "w", extent=width * depth),
                    ),
                    tirx.call_extern(
                        "handle",
                        "reinterpret_cast<__gm__ uint8_t*>",
                        gm.access_ptr(
                            "r",
                            offset=col * stride + j * depth * 32,
                            extent=(width - 32) * stride + depth * 32,
                        ),
                    ),
                    width // 32,
                    depth * 32,
                    0,
                    0,
                    True,
                    tirx.call_extern("int32", "static_cast<asc_load_l2_cache_mode>", 0),
                    stride * 32,
                    depth * 32,
                )
            )
        else:
            T.copy(gm[col : col + width, j * depth : (j + 1) * depth], l1[j % 2, :, :])


    @T.macro
    def transpose_weight(l1, l0, j, z, width, depth):
        # Four reduction steps per L1 tile. A single step is depth/4 by width.
        if native_nz:
            T.evaluate(
                tirx.call_extern(
                    "void",
                    "asc_copy_l12l0b_transpose",
                    T.access_ptr(l0[z % 2, 0, 0], "w", extent=width * depth // 4),
                    l1.access_ptr(
                        "r",
                        offset=(j % 2) * width * depth + z * depth * 8,
                        extent=(width - 32) * depth + depth * 8,
                    ),
                    0,
                    0,
                    depth // 64,
                    width // 32,
                    depth // 16,
                    width // 16,
                )
            )
        else:
            T.copy(
                l1[j % 2, :, z * (depth // 4) : (z + 1) * (depth // 4)],
                l0[z % 2, 0:width, :],
            )


    @T.macro
    def down_proj(X, Weight, Scale, Out, col, width, rows, a, b, sa, sb, la, lb, lsa, lsb, acc):
        # Events 0/1 protect L1. Events 2/3 keep each L0 data slot and its MX
        # scale together until the Cube has consumed the corresponding MMAD.
        T.copy(Scale[col : col + width, 0:192], sb)
        T.ascend_set_flag("MTE1_MTE2", 0)
        T.ascend_set_flag("MTE1_MTE2", 1)
        for j in T.serial(6):
            T.ascend_wait_flag("MTE1_MTE2", j % 2)
            T.copy(X[0:rows, j * K1 : j * K1 + K1], a[j % 2, 0:rows, 0:K1])
            load_weight(Weight, b, col, j, width, K1, 6144)
            T.ascend_set_flag("MTE2_MTE1", j % 2)
            T.ascend_wait_flag("MTE2_MTE1", j % 2)
            for z in T.serial(4):
                T.ascend_wait_flag("M_MTE1", 2 + z % 2)
                T.copy(a[j % 2, :, z * 256 : z * 256 + 256], la[z % 2, :, :])
                transpose_weight(b, lb, j, z, width, K1)
                T.copy(sa[:, j * 32 + z * 8 : j * 32 + z * 8 + 8], lsa[z % 2, :, :])
                T.copy(sb[:, j * 32 + z * 8 : j * 32 + z * 8 + 8], lsb[z % 2, 0:width, :])
                T.ascend_set_flag("MTE1_M", 2 + z % 2)
                T.ascend_wait_flag("MTE1_M", 2 + z % 2)
                T.gemm_blockscaled(
                    la[z % 2, :, :],
                    lb[z % 2, 0:width, :],
                    acc,
                    lsa[z % 2, :, :],
                    lsb[z % 2, 0:width, :],
                    transpose_B=True,
                    clear_accum=(j * 4 + z == 0),
                )
                T.ascend_set_flag("M_MTE1", 2 + z % 2)
            T.ascend_set_flag("MTE1_MTE2", j % 2)
        T.ascend_wait_flag("MTE1_MTE2", 0)
        T.ascend_wait_flag("MTE1_MTE2", 1)
        T.ascend_set_flag("M_FIX", 2)
        T.ascend_wait_flag("M_FIX", 2)
        T.copy(acc[0:rows, 0:width], Out[0:rows, col : col + width])

    @T.prim_func
    def main(
        X: T.Tensor((T.dynamic("R"), 6144), "float8_e4m3fn"),
        Wq: T.Tensor((6144, 2048) if native_nz else (2048, 6144), "float8_e4m3fn"),
        Wkv: T.Tensor((6144, 576) if native_nz else (576, 6144), "float8_e4m3fn"),
        SX: T.Tensor((T.dynamic("R"), 192), "uint8"),
        SQ: T.Tensor((2048, 192), "uint8"),
        SKV: T.Tensor((576, 192), "uint8"),
        Cq: T.Tensor((T.dynamic("R"), 2048), "float32"),
        CkvKr: T.Tensor((T.dynamic("R"), 576), "float32"),
        GammaQ: T.Tensor((2048,), "bfloat16"),
        Norm: T.Tensor((T.dynamic("R"), 2048), "float8_e4m3fn"),
        NS: T.Tensor((T.dynamic("R"), 64), "uint8"),
        W: T.Tensor((2048, 4096) if native_nz else (4096, 2048), "float8_e4m3fn"),
        SW: T.Tensor((4096, 64), "uint8"),
        QcQr: T.Tensor((T.dynamic("R"), 4096), "float32"),
        Gamma: T.Tensor((512,), "bfloat16"),
        Sin: T.Tensor((T.dynamic("R"), 64), "bfloat16"),
        Cos: T.Tensor((T.dynamic("R"), 64), "bfloat16"),
        Index: T.Tensor((T.dynamic("R"),), index_dtype),
        Cache: T.Tensor((T.dynamic("L"), 576), "bfloat16"),
        Qc: T.Tensor((T.dynamic("R"), 3072), "bfloat16"),
        Qr: T.Tensor((T.dynamic("R"), 1024), "bfloat16"),
        Wuk: T.Tensor((16, 192, 512) if native_nz else (8192, 192), "bfloat16"),
        Q: T.Tensor((T.dynamic("R"), 8192), "bfloat16"),
        rows: T.int32,
        capacity: T.int64,
        page: T.int64,
        gap: T.int64,
        epsq: T.float32,
        gain: T.float32,
        eps: T.float32,
        scale: T.float32,
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            a1 = T.alloc_l1((2, BM, K1), "float8_e4m3fn")
            b1 = T.alloc_l1((2, 64, K1), "float8_e4m3fn")
            sa1 = T.alloc_l1((BM, 192), "uint8")
            sb1 = T.alloc_l1((64, 192), "uint8")
            c1 = T.alloc_l0c((BM, 64), "float32")
            ct = T.alloc_l0c((BM, 32), "float32")
            # The first two projections drain both L1 slots before QcQr uses
            # that storage for the full normalized [BM,2048] matrix.
            a2full = T.view(a1, shape=(BM, 2048))
            a2 = T.view(a1, shape=(4, BM, 512))
            b2 = T.view(b1, shape=(2, 128, 512))
            sa2 = T.alloc_l1((BM, 64), "uint8")
            sb2 = T.alloc_l1((128, 64), "uint8")
            c2 = T.alloc_l0c((2, BM, 128), "float32")
            a3 = T.alloc_l1((BM, 192), "bfloat16")
            b3 = T.alloc_l1((2, 128, 192), "bfloat16")
            aqn = T.view(a3, shape=(3, BM, 64))
            bqn = T.view(b3, shape=(2, 3, 128, 64))
            c3 = T.alloc_l0c((2, BM, 128), "float32")
            # Cq and CkvKr use the same Cube ids in successive stages.
            # Active widths are [96]*21+[32], then [64]*9.
            bt = T.alloc_l1((2, 32, K1), "float8_e4m3fn")
            sbt = T.alloc_l1((32, 192), "uint8")
            ck = T.alloc_l0c((BM, 64), "float32")
            la1 = T.alloc_l0a((2, BM, 256), "float8_e4m3fn")
            lb1 = T.alloc_l0b((2, 64, 256), "float8_e4m3fn")
            lsa1 = T.alloc_l0a_sf(la1, "uint8")
            lsb1 = T.alloc_l0b_sf(lb1, "uint8")
            la2 = T.alloc_l0a((2, BM, 128), "float8_e4m3fn")
            lb2 = T.alloc_l0b((2, 128, 128), "float8_e4m3fn")
            lsa2 = T.alloc_l0a_sf(la2, "uint8")
            lsb2 = T.alloc_l0b_sf(lb2, "uint8")
            with T.Cube():
                T.ascend_set_flag("M_MTE1", 2)
                T.ascend_set_flag("M_MTE1", 3)
                T.copy(SX[0:rows, 0:192], sa1[0:rows, 0:192])
                if bx < 21:
                    down_proj(
                        X, Wq, SQ, Cq, bx * 96, 64, rows, a1, b1, sa1, sb1, la1, lb1, lsa1, lsb1, c1
                    )
                if bx < 22:
                    col = bx * 96 + T.if_then_else(bx < 21, 64, 0)
                    down_proj(
                        X, Wq, SQ, Cq, col, 32, rows, a1, bt, sa1, sbt, la1, lb1, lsa1, lsb1, ct
                    )
                T.ascend_sync_inter_arrive("PIPE_FIX", 8)
                T.ascend_sync_inter_wait("PIPE_FIX", 8)
                T.ascend_cross_core_set_flag(2, "PIPE_FIX", 9)
                if bx < 9:
                    down_proj(
                        X,
                        Wkv,
                        SKV,
                        CkvKr,
                        bx * 64,
                        64,
                        rows,
                        a1,
                        b1,
                        sa1,
                        sb1,
                        la1,
                        lb1,
                        lsa1,
                        lsb1,
                        ck,
                    )
                T.ascend_sync_inter_arrive("PIPE_FIX", 6)
                T.ascend_sync_inter_wait("PIPE_FIX", 6)
                T.ascend_cross_core_set_flag(2, "PIPE_FIX", 7)
                # Every AIV has published its portion of Norm and NS.
                T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 11)
                T.copy(NS[0:rows, 0:64], sa2[0:rows, 0:64])
                if bx < 16:
                    T.copy(Norm[0:rows, 0:2048], a2full[0:rows, 0:2048])
                    for sub in T.serial(2):
                        col2 = bx * 256 + sub * 128
                        T.copy(SW[col2 : col2 + 128, 0:64], sb2)
                        T.ascend_set_flag("MTE1_MTE2", 0)
                        T.ascend_set_flag("MTE1_MTE2", 1)

                        for j in T.serial(4):
                            T.ascend_wait_flag("MTE1_MTE2", (j) % 2)
                            load_weight(W, b2, col2, j, 128, K2, 2048)
                            T.ascend_set_flag("MTE2_MTE1", (j) % 2)
                            T.ascend_wait_flag("MTE2_MTE1", j % 2)
                            for z in T.serial(4):
                                T.ascend_wait_flag("M_MTE1", 2 + z % 2)
                                T.copy(a2[j, :, z * 128 : z * 128 + 128], la2[z % 2, :, :])
                                transpose_weight(b2, lb2, j, z, 128, K2)
                                T.copy(
                                    sa2[:, j * 16 + z * 4 : j * 16 + z * 4 + 4], lsa2[z % 2, :, :]
                                )
                                T.copy(
                                    sb2[:, j * 16 + z * 4 : j * 16 + z * 4 + 4],
                                    lsb2[z % 2, 0:128, :],
                                )
                                T.ascend_set_flag("MTE1_M", 2 + z % 2)
                                T.ascend_wait_flag("MTE1_M", 2 + z % 2)
                                T.gemm_blockscaled(
                                    la2[z % 2, :, :],
                                    lb2[z % 2, 0:128, :],
                                    c2[sub, :, :],
                                    lsa2[z % 2, :, :],
                                    lsb2[z % 2, 0:128, :],
                                    transpose_B=True,
                                    clear_accum=(j * 4 + z == 0),
                                )
                                T.ascend_set_flag("M_MTE1", 2 + z % 2)
                            T.ascend_set_flag("MTE1_MTE2", j % 2)
                        T.ascend_wait_flag("MTE1_MTE2", 0)
                        T.ascend_wait_flag("MTE1_MTE2", 1)
                        T.ascend_set_flag("M_FIX", 2)
                        T.ascend_wait_flag("M_FIX", 2)
                        T.copy(c2[sub, 0:rows, 0:128], QcQr[0:rows, col2 : col2 + 128])
                T.ascend_wait_flag("M_MTE1", 2)
                T.ascend_wait_flag("M_MTE1", 3)
                T.ascend_cross_core_set_flag(2, "PIPE_FIX", 13)
                T.ascend_cross_core_wait_flag(2, "PIPE_MTE2", 15)
                if bx < 16:
                    start = bx * 192
                    T.copy(Qc[0:rows, start : start + 192], a3[0:rows, 0:192])
                    T.ascend_set_flag("MTE1_MTE2", 0)
                    T.ascend_set_flag("MTE1_MTE2", 1)
                    T.ascend_set_flag("FIX_M", 0)
                    T.ascend_set_flag("FIX_M", 1)
                    for it in T.serial(4):
                        out = bx * 512 + it * 128
                        T.ascend_wait_flag("MTE1_MTE2", it % 2)
                        if native_nz:
                            T.copy(
                                Wuk[bx, 0:192, it * 128 : it * 128 + 128],
                                b3[it % 2, :, :],
                                transpose=True,
                            )
                        else:
                            T.copy(Wuk[out : out + 128, 0:192], b3[it % 2, :, :])
                        T.ascend_set_flag("MTE2_MTE1", it % 2)
                        T.ascend_wait_flag("MTE2_MTE1", it % 2)
                        T.ascend_wait_flag("FIX_M", it % 2)
                        for k3 in T.serial(3):
                            T.gemm(
                                aqn[k3, :, :],
                                bqn[it % 2, k3, :, :],
                                c3[it % 2, :, :],
                                transpose_B=True,
                                clear_accum=(k3 == 0),
                            )
                        T.ascend_set_flag("MTE1_MTE2", it % 2)
                        T.ascend_set_flag("M_FIX", it % 2)
                        T.ascend_wait_flag("M_FIX", it % 2)
                        T.copy(c3[it % 2, 0:rows, 0:128], Q[0:rows, out : out + 128])
                        T.ascend_set_flag("FIX_M", it % 2)
                    T.ascend_wait_flag("MTE1_MTE2", 0)
                    T.ascend_wait_flag("MTE1_MTE2", 1)
                    T.ascend_wait_flag("FIX_M", 0)
                    T.ascend_wait_flag("FIX_M", 1)
            with T.Vector():
                wq_ub = T.alloc_shared((D,), "bfloat16")
                wkv_ub = T.alloc_shared((512,), "bfloat16")
                sin_qr = T.alloc_shared((BM // 2 + 1, 64), "bfloat16")
                cos_qr = T.alloc_shared((BM // 2 + 1, 64), "bfloat16")
                if bx * 2 + sid < rows:
                    T.copy(GammaQ, wq_ub)
                    T.copy(Gamma, wkv_ub)
                if bx < 16:
                    pre_n = (rows + sid) // 2
                    pre_lo = (rows // 2) * sid
                    if pre_n > 0:
                        T.copy(Sin[pre_lo : pre_lo + pre_n, 0:64], sin_qr[0:pre_n, 0:64])
                        T.copy(Cos[pre_lo : pre_lo + pre_n, 0:64], cos_qr[0:pre_n, 0:64])
                normalize_mx(Cq, wq_ub, Norm, NS, rows, epsq, gain, bx * 2 + sid)
                T.ascend_sync_inter_arrive("PIPE_MTE3", 10)
                T.ascend_sync_inter_wait("PIPE_MTE3", 10)
                T.ascend_cross_core_set_flag(2, "PIPE_MTE3", 11)
                cache_rows(
                    CkvKr,
                    wkv_ub,
                    Sin,
                    Cos,
                    Index,
                    Cache,
                    rows,
                    capacity,
                    page,
                    gap,
                    eps,
                    scale,
                    bx,
                    sid,
                )
                rotate(QcQr, Qc, sin_qr, cos_qr, Qr, rows, bx, sid)

    return tilelang.compile(main, target="ascend", pass_configs={"tl.enable_auto_schedule": False})
