# BSD 3-Clause License
# Copyright (c) 2026, Huawei Technologies Co., Ltd. All rights reserved.
"""MLA Prolog V3 with a BF16 paged [latent | RoPE] cache on Ascend 950.

The two input projections share one Cube kernel for prepacked weights. The
final projection only reads NoPE columns, so splitting Qc/Qr needs no copy.
Weights are logical [in, out] tensors. For immutable NZ model weights, call
prepare_weights once at load time, before timing or capturing an ACL graph.
"""

import math
from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu
from tilelang.ascend.language import simd as S

from ...utils.device_utils import device_index_of, get_npu_core_counts


def _nd(x):
    if torch_npu.get_npu_format(x) == 29:  # FRACTAL_NZ -> ND
        x = torch_npu.npu_format_cast(x, 2)
    return x.contiguous()


def prepare_weights(inputs):
    """Return a shallow copy with ND projection weights, leaving caches aliased."""
    if inputs.get("weight_quant_mode", 0) == 3:
        from .mla_prolog_v3_mxfp8 import prepare_mx_weights

        return prepare_mx_weights(inputs)
    result = dict(inputs)
    for key in ("weight_dq", "weight_uq_qr", "weight_dkv_kr", "weight_uk"):
        w = inputs[key]
        if w.stride(-2) != 1 or not w.transpose(-1, -2).is_contiguous():
            result[key] = _nd(w).transpose(-1, -2).contiguous().transpose(-1, -2)
    return result


@lru_cache(maxsize=64)
def _compile_projection(blocks, groups, stride, k, n, bm, packed, backtrack=0):
    # K/N are static and 64-aligned. The final group projection consumes
    # [T, heads * stride] with stride = q_head_dim + rope_dim, K = q_head_dim.
    G, P, K, N = groups, stride, k, n
    BM, BN = bm, 64
    BK = 192 if K == 192 else next(v for v in (512, 256, 128, 64) if K % v == 0)
    W0, W1 = (G * N, K) if packed else (G * K, N)
    NT = N // BN
    KT = K // BK
    STAGES = 2 if KT > 1 else 0

    @T.prim_func
    def main(
        X: T.Tensor((T.dynamic("R"), G * P), "bfloat16"),
        W: T.Tensor((W0, W1), "bfloat16"),
        Y: T.Tensor((T.dynamic("R"), G * N), "bfloat16"),
        R_s: T.int32,
    ):
        with T.Kernel(blocks) as bx:
            a = T.alloc_l1((BM, BK), "bfloat16")
            b = T.alloc_l1((BN, BK), "bfloat16")
            c = T.alloc_l0c((BM, BN), "float32")
            total = ((R_s + BM - 1) // BM) * G * NT
            for it in T.serial((total + blocks - 1) // blocks):
                task = it * blocks + bx
                if task < total:
                    row = task // (G * NT) * BM
                    head = task // NT % G
                    col = task % NT * BN
                    load = T.min(R_s - row, BM)
                    extra = T.if_then_else(load < BM, backtrack, 0) if backtrack else 0
                    valid = T.if_then_else((R_s - row > BM) & (R_s - row < 2 * BM), BM - backtrack, load + extra) if backtrack else load
                    src = row - extra
                    for j in T.Pipelined(KT, num_stages=STAGES):
                        xk = head * P + j * BK
                        wk = head * K + j * BK
                        T.copy(X[src : src + load + extra, xk : xk + BK], a[0:load + extra, 0:BK])
                        if packed:
                            wc = head * N + col
                            T.copy(W[wc : wc + BN, j * BK : j * BK + BK], b)
                        else:
                            T.copy(W[wk : wk + BK, col : col + BN], b, transpose=True)
                        T.gemm(a, b, c, transpose_B=True, clear_accum=(j == 0))
                    out_col = head * N + col
                    T.copy(
                        c[0:valid, 0:BN],
                        Y[src : src + valid, out_col : out_col + BN],
                    )

    return tilelang.compile(main, target="ascend")


def _row_tile(rows):
    # GM->L1 uses ceil(valid_rows / 16) NZ fractals as its pitch. The
    # tail must occupy every M fractal of the static L1 tile, even if
    # the final fractal contains fewer than 16 valid rows.
    for tile in (64, 48, 32):
        if (rows - 1) % tile >= tile - 16:
            return tile
    return 64 if rows > 64 else 16


def _backtrack(rows, bm):
    # A very short last tile would otherwise force all tiles to 16 rows.
    # Read earlier whole fractals to keep the NZ pitch. The previous
    # tile shortens its write so that output rows are owned exactly once.
    return ((-rows) % bm) // 16 * 16


def _project(x, w, blocks, *, row_tile=None):
    rows, width = x.shape
    groups = w.shape[0] if w.ndim == 3 else 1
    k, n = w.shape[-2:]
    y = x.new_empty((rows, groups * n))
    bm = row_tile if row_tile is not None else _row_tile(rows)
    packed = w.stride(-2) == 1 and w.transpose(-1, -2).is_contiguous()
    matrix = w.transpose(-1, -2).view(groups * n, k) if packed else _nd(w).view(groups * k, n)
    kernel = _compile_projection(blocks, groups, width // groups, k, n, bm, packed, _backtrack(rows, bm))
    kernel(x, matrix, y, rows)
    return y


@lru_cache(maxsize=32)
def _compile_first_pair(blocks, hidden, rank, bm, backtrack=0):
    """Distribute Cq and CkvKr column tiles over the same Cube grid."""
    # For 1536 + 576 columns, 16 + 6 tiles fit on 28 Cubes in one wave.
    bn = 96 if (blocks, hidden, rank) == (28, 7168, 1536) else 64
    BM, BN, BK = bm, bn, 512
    K, N = hidden, rank
    NT, KT = (N + 576) // BN, K // BK

    @T.prim_func
    def main(
        X: T.Tensor((T.dynamic("R"), K), "bfloat16"),
        Wq: T.Tensor((N, K), "bfloat16"),
        Wkv: T.Tensor((576, K), "bfloat16"),
        Cq: T.Tensor((T.dynamic("R"), N), "bfloat16"),
        CkvKr: T.Tensor((T.dynamic("R"), 576), "bfloat16"),
        rows: T.int32,
    ):
        with T.Kernel(blocks) as bx:
            a = T.alloc_l1((BM, BK), "bfloat16")
            b = T.alloc_l1((BN, BK), "bfloat16")
            c = T.alloc_l0c((BM, BN), "float32")
            T.annotate_buffer_versions({a: 2, b: 2})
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
                    for j in T.Pipelined(KT, num_stages=2):
                        ks = j * BK
                        T.copy(X[src : src + load + extra, ks : ks + BK], a[0:load + extra, 0:BK])
                        if col < N:
                            T.copy(Wq[col : col + BN, ks : ks + BK], b)
                        else:
                            T.copy(Wkv[col - N : col - N + BN, ks : ks + BK], b)
                        T.gemm(a, b, c, transpose_B=True, clear_accum=(j == 0))
                    if col < N:
                        T.copy(c[0:valid, 0:BN], Cq[src : src + valid, col : col + BN])
                    else:
                        T.copy(c[0:valid, 0:BN], CkvKr[src : src + valid, col - N : col - N + BN])

    return tilelang.compile(main, target="ascend")


def _project_pair(x, wq, wkv, blocks):
    rows, hidden = x.shape
    rank = wq.size(1)
    if hidden % 512 or hidden < 1024 or not (wq.t().is_contiguous() and wkv.t().is_contiguous()):
        return _project(x, wq, blocks), _project(x, wkv, blocks)
    bm = _row_tile(rows)
    cq = x.new_empty((rows, rank))
    ckv_kr = x.new_empty((rows, 576))
    _compile_first_pair(blocks, hidden, rank, bm, _backtrack(rows, bm))(x, wq.t(), wkv.t(), cq, ckv_kr, rows)
    return cq, ckv_kr


@lru_cache(maxsize=16)
def _compile_cq_norm(blocks, rank):
    # Register reduction pattern shared with grouped_gemma_rmsnorm. V3's
    # learned gamma is used directly, without Gemma's extra additive one.
    D, VL, INV = rank, 64, 1.0 / rank

    @T.prim_func
    def main(
        X: T.Tensor((T.dynamic("R"), D), "bfloat16"),
        W: T.Tensor((D,), "bfloat16"),
        Y: T.Tensor((T.dynamic("R"), D), "bfloat16"),
        R_s: T.int32,
        eps_s: T.float32,
        scale_s: T.float32,
    ):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((D,), "bfloat16")
            w = T.alloc_shared((D,), "bfloat16")
            y = T.alloc_shared((D,), "bfloat16")
            T.copy(W, w)
            for it in T.serial((R_s + blocks - 1) // blocks):
                r = it * blocks + bx
                if r < R_s:
                    T.copy(X[r, 0:D], x)
                    with T.SimdVF():
                        mask = S.pset(32, "PAT_ALL")
                        acc = S.alloc_local((2,), "float32")
                        acc[0] = S.vdup(T.float32(0.0), "float32", mask)
                        acc[1] = S.vdup(T.float32(0.0), "float32", mask)
                        for c in range(0, D, VL * 2):
                            x0 = S.vcvt(S.vld(x[c], "UNPK_B16"), "float32", mask)
                            x1 = S.vcvt(S.vld(x[c + VL], "UNPK_B16"), "float32", mask)
                            S.vmula(acc[0], x0, x0, mask)
                            S.vmula(acc[1], x1, x1, mask)
                        sq = S.vcadd(S.vadd(acc[0], acc[1], mask), mask)
                        var = S.vadds(S.vmuls(sq, T.float32(INV), mask), eps_s, mask)
                        one = S.vdup(T.float32(1.0), "float32", mask)
                        inv = S.vdupv(S.vdiv(one, S.vsqrt(var, mask), mask), mask)
                        for c in range(0, D, VL):
                            xv = S.vcvt(S.vld(x[c], "UNPK_B16"), "float32", mask)
                            wv = S.vcvt(S.vld(w[c], "UNPK_B16"), "float32", mask)
                            out = S.vmuls(S.vmul(S.vmul(xv, inv, mask), wv, mask), scale_s, mask)
                            S.vsts(y[c], S.vcvt(out, "bfloat16", mask), mask, "PK_B32")
                    T.copy(y, Y[r, 0:D])

    return tilelang.compile(main, target="ascend")


@lru_cache(maxsize=32)
def _compile_query_rope(blocks, heads, dim, group=1):
    if group == 1:
        return _compile_query_rope_one(blocks, heads, dim)
    if group not in (4, 8) or heads % group:
        raise ValueError("Query RoPE group must divide the head count")
    H, D, G = heads, dim, group
    NG = H // G

    @T.prim_func
    def main(
        X: T.Tensor((T.dynamic("RH"), D + 64), "bfloat16"),
        Sin: T.Tensor((T.dynamic("R"), 64), "bfloat16"),
        Cos: T.Tensor((T.dynamic("R"), 64), "bfloat16"),
        Y: T.Tensor((T.dynamic("R"), H * 64), "bfloat16"),
        R_s: T.int32,
    ):
        with T.Kernel(blocks) as bx:
            # Every DMA row is 128 B. An extra row covers the final
            # 256 B vld, of which only the first 32 pairs are consumed.
            x = T.alloc_shared((G + 1, 64), "bfloat16")
            sin = T.alloc_shared((128,), "bfloat16")
            cos = T.alloc_shared((128,), "bfloat16")
            y = T.alloc_shared((G * 64,), "bfloat16")
            total = R_s * NG
            for it in T.serial((total + blocks - 1) // blocks):
                tid = it * blocks + bx
                if tid < total:
                    row = tid // NG
                    head = (tid % NG) * G
                    base = tid * G
                    T.copy(X[base : base + G, D : D + 64], x[0:G, 0:64])
                    T.copy(Sin[row, 0:64], sin[0:64])
                    T.copy(Cos[row, 0:64], cos[0:64])
                    with T.SimdVF():
                        mask = S.pset(32, "PAT_VL32")
                        pairs = S.pset(16)
                        ca = S.vcvt(S.vld(cos[0], "UNPK_B16"), "float32", mask)
                        sa = S.vcvt(S.vld(sin[0], "UNPK_B16"), "float32", mask)
                        cb = S.vcvt(S.vld(cos[32], "UNPK_B16"), "float32", mask)
                        sb = S.vcvt(S.vld(sin[32], "UNPK_B16"), "float32", mask)
                        for j in range(G):
                            v = S.vld(x[j, 0], "NORM")
                            even = S.vcvt(v, "float32", pairs, part=0)
                            odd = S.vcvt(v, "float32", pairs, part=1)
                            lo = S.vsub(S.vmul(even, ca, mask), S.vmul(odd, sa, mask), mask)
                            hi = S.vadd(S.vmul(even, sb, mask), S.vmul(odd, cb, mask), mask)
                            S.vsts(y[j * 64], S.vcvt(lo, "bfloat16", mask), mask, "PK_B32", extent=32)
                            S.vsts(y[j * 64 + 32], S.vcvt(hi, "bfloat16", mask), mask, "PK_B32", extent=32)
                    T.copy(y, Y[row, head * 64 : head * 64 + G * 64])

    return tilelang.compile(main, target="ascend")


@lru_cache(maxsize=32)
def _compile_query_rope_one(blocks, heads, dim):
    H, D = heads, dim
    WIDTH = H * (D + 64)

    @T.prim_func
    def main(
        X: T.Tensor((T.dynamic("R"), WIDTH), "bfloat16"),
        Sin: T.Tensor((T.dynamic("R"), 64), "bfloat16"),
        Cos: T.Tensor((T.dynamic("R"), 64), "bfloat16"),
        Y: T.Tensor((T.dynamic("R"), H * 64), "bfloat16"),
        R_s: T.int32,
    ):
        with T.Kernel(blocks) as bx:
            # The 128-element allocations cover the full BF16 register loads.
            x = T.alloc_shared((128,), "bfloat16")
            sin = T.alloc_shared((128,), "bfloat16")
            cos = T.alloc_shared((128,), "bfloat16")
            y = T.alloc_shared((128,), "bfloat16")
            total = R_s * H
            for it in T.serial((total + blocks - 1) // blocks):
                tid = it * blocks + bx
                if tid < total:
                    row = tid // H
                    head = tid % H
                    start = head * (D + 64) + D
                    T.copy(X[row, start : start + 64], x[0:64])
                    T.copy(Sin[row, 0:64], sin[0:64])
                    T.copy(Cos[row, 0:64], cos[0:64])
                    with T.SimdVF():
                        mask = S.pset(32, "PAT_VL32")
                        pairs = S.pset(16)
                        v = S.vld(x[0], "NORM")
                        even = S.vcvt(v, "float32", pairs, part=0)
                        odd = S.vcvt(v, "float32", pairs, part=1)
                        ca = S.vcvt(S.vld(cos[0], "UNPK_B16"), "float32", mask)
                        sa = S.vcvt(S.vld(sin[0], "UNPK_B16"), "float32", mask)
                        cb = S.vcvt(S.vld(cos[32], "UNPK_B16"), "float32", mask)
                        sb = S.vcvt(S.vld(sin[32], "UNPK_B16"), "float32", mask)
                        lo = S.vsub(S.vmul(even, ca, mask), S.vmul(odd, sa, mask), mask)
                        hi = S.vadd(S.vmul(even, sb, mask), S.vmul(odd, cb, mask), mask)
                        S.vsts(y[0], S.vcvt(lo, "bfloat16", mask), mask, "PK_B32", extent=32)
                        S.vsts(y[32], S.vcvt(hi, "bfloat16", mask), mask, "PK_B32", extent=32)
                    T.copy(y[0:64], Y[row, head * 64 : head * 64 + 64])

    return tilelang.compile(main, target="ascend")


def mla_prolog_v3(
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
    cache_index=None,
    cache_mode="PA_BSND",
    query_norm_flag=False,
    weight_quant_mode=0,
    kv_cache_quant_mode=0,
    query_quant_mode=0,
    ckvkr_repo_mode=0,
    quant_scale_repo_mode=0,
    rmsnorm_epsilon_cq=1e-5,
    rmsnorm_epsilon_ckv=1e-5,
    qc_qr_scale=1.0,
    kc_scale=1.0,
    tile_size=128,
    **kwargs,
):
    """Return all five V3 tensors. Only KV cache storage is mutated."""
    from ..mem_cache.kv_rmsnorm_rope_cache import kv_rmsnorm_rope_cache

    if any((weight_quant_mode, kv_cache_quant_mode, query_quant_mode, quant_scale_repo_mode)):
        raise NotImplementedError("TileLang MLA V3 requires unquantized BF16 inputs and outputs")
    if any(value is not None for value in kwargs.values()):
        raise NotImplementedError(f"Unsupported TileLang MLA V3 options: {sorted(kwargs)}")
    if cache_mode != "PA_BSND" or ckvkr_repo_mode != 1 or kr_cache.numel() != 0:
        raise NotImplementedError("TileLang MLA V3 requires packed PA_BSND with empty kr_cache")
    tensors = (
        token_x, weight_dq, weight_uq_qr, weight_uk, weight_dkv_kr,
        rmsnorm_gamma_cq, rmsnorm_gamma_ckv, rope_sin, rope_cos, kv_cache,
    )
    if token_x.device.type != "npu" or any(
        t.device != token_x.device or t.dtype != torch.bfloat16 for t in tensors
    ):
        raise ValueError("All projections, angles and cache must be BF16 on one NPU")
    if token_x.ndim not in (2, 3) or weight_uk.ndim != 3:
        raise ValueError("Expected token_x[T,H] or [B,S,H] and weight_uk[N,D,512]")
    batch = tuple(token_x.shape[:-1])
    rows, hidden = math.prod(batch), token_x.size(-1)
    heads, dim, latent = weight_uk.shape
    rank = rmsnorm_gamma_cq.numel()
    if (
        rows <= 0 or hidden <= 0 or hidden % 64 or rank <= 0 or rank > 16384 or rank % 128
        or heads <= 0 or dim not in (128, 192) or latent != 512
        or weight_dq.shape != (hidden, rank)
        or weight_dkv_kr.shape != (hidden, 576)
        or weight_uq_qr.shape != (rank, heads * (dim + 64))
        or rmsnorm_gamma_cq.shape != (rank,) or rmsnorm_gamma_ckv.shape != (512,)
        or rope_sin.shape != (*batch, 64) or rope_cos.shape != (*batch, 64)
        or kv_cache.ndim != 4 or kv_cache.shape[2:] != (1, 576)
    ):
        raise ValueError("Unsupported MLA projection, normalization or packed-cache shape")
    if (
        cache_index is None or cache_index.numel() != rows or cache_index.device != token_x.device
        or cache_index.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("cache_index must hold one integer slot per token on the same NPU")
    if not all(math.isfinite(v) and v > 0 for v in (rmsnorm_epsilon_cq, rmsnorm_epsilon_ckv)):
        raise ValueError("RMSNorm epsilon must be finite and positive")

    aic, aiv = get_npu_core_counts(device_index_of(token_x))
    x = token_x.contiguous().view(rows, hidden)
    sin = rope_sin.contiguous().view(rows, 64)
    cos = rope_cos.contiguous().view(rows, 64)
    cq, ckv_kr = _project_pair(x, weight_dq, weight_dkv_kr, aic)
    norm = torch.empty_like(cq)
    _compile_cq_norm(aiv, rank)(
        cq, rmsnorm_gamma_cq.contiguous(), norm, rows, float(rmsnorm_epsilon_cq), float(qc_qr_scale)
    )
    qc_qr = _project(norm, weight_uq_qr, aic)
    query = _project(qc_qr, weight_uk, aic)
    qr = x.new_empty((rows, heads * 64))
    # Reuse each sine/cosine vector across eight heads of the same token.
    group = 8 if (aic, heads, dim) == (28, 16, 128) and rows <= 128 else 1
    rope_input = qc_qr.view(rows * heads, dim + 64) if group > 1 else qc_qr
    _compile_query_rope(aiv, heads, dim, group)(rope_input, sin, cos, qr, rows)
    kv_rmsnorm_rope_cache(
        ckv_kr.view(rows, 1, 1, 576), rmsnorm_gamma_ckv.contiguous(),
        cos.view(rows, 1, 1, 64), sin.view(rows, 1, 1, 64),
        cache_index.contiguous().view(rows), kr_cache, kv_cache,
        epsilon=rmsnorm_epsilon_ckv, cache_mode="PA_BNSD", is_output_kv=False, kc_scale=kc_scale,
    )
    return (
        query.view(*batch, heads, 512),
        qr.view(*batch, heads, 64),
        x.new_empty((0,), dtype=torch.float32),
        norm.view(*batch, rank) if query_norm_flag else x.new_empty((0,)),
        x.new_empty((0,), dtype=torch.float32),
    )
