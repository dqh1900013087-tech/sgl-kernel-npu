"""Ascend 950 BF16 paged MLA cache update in a single TileLang AIV kernel."""

import math
from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S

from ...utils.device_utils import device_index_of, get_npu_core_counts


@lru_cache(maxsize=64)
def _compile(cores, index_dtype, emit_kv, scale_ckv, tile=1, padded=False, tail=False):
    stages = 2 if tile > 1 else 0

    @T.prim_func
    def main(
        X: T.Tensor((T.dynamic("R"), 576), "bfloat16"),
        Gamma: T.Tensor((512,), "bfloat16"),
        Cos: T.Tensor((T.dynamic("A"), 64), "bfloat16"),
        Sin: T.Tensor((T.dynamic("A"), 64), "bfloat16"),
        Index: T.Tensor((T.dynamic("R"),), index_dtype),
        Cache: T.Tensor((T.dynamic("N"), 576), "bfloat16"),
        Rope: T.Tensor((T.dynamic("R"), 64), "bfloat16"),
        Latent: T.Tensor((T.dynamic("R"), 512), "bfloat16"),
        rows: T.int32,
        angle_span: T.int32,
        capacity: T.int64,
        page: T.int64,
        gap: T.int64,
        eps: T.float32,
        kc_scale: T.float32,
    ):
        with T.Kernel(cores) as core:
            # One guard row in UB for the final vector loads. Do not fetch it
            # from GM. An input row has only 32 RoPE pairs.
            x = T.alloc_shared((tile + 1, 576), "bfloat16")
            w = T.alloc_shared((512,), "bfloat16")
            cos = T.alloc_shared((tile + 1, 64), "bfloat16")
            sin = T.alloc_shared((tile + 1, 64), "bfloat16")
            partial = T.alloc_shared((tile, 64), "float32")
            y = T.alloc_shared((tile, 576), "bfloat16")
            if tile > 1:
                T.annotate_buffer_versions({x: 2, cos: 2, sin: 2, y: 2, w: 1, partial: 1})
            T.copy(Gamma, w)
            # Keep gamma resident. The final partial tile reuses the last
            # complete input window, but only commits its previously unseen rows.
            tiles = (rows + tile - 1) // tile
            rounds = (tiles + cores - 1 - core) // cores
            for it in T.Pipelined(rounds, num_stages=stages):
                # Valid slots are unique by the paged-cache allocator contract.
                # Avoid a PIPE_MTE3 drain between unrelated scatter destinations.
                T.assume_no_conflict(Cache, cross=True)
                start = (core + it * cores) * tile
                row = T.min(start, rows - tile) if tail else start
                skip = start - row
                if tile == 1:
                    angle = row // angle_span
                    T.copy(X[row, 0:576], x[0, 0:576])
                    T.copy(Cos[angle, 0:64], cos[0, 0:64])
                    T.copy(Sin[angle, 0:64], sin[0, 0:64])
                    slot = T.alloc_var(T.int64, T.int64(Index[row]))
                else:
                    T.copy(X[row : row + tile, 0:576], x[0:tile, 0:576])
                    T.copy(Cos[row : row + tile, 0:64], cos[0:tile, 0:64])
                    T.copy(Sin[row : row + tile, 0:64], sin[0:tile, 0:64])

                # Both vector functions write directly to the same packed row.
                with T.SimdVF():
                    bf16_full = S.pset(16, "PAT_ALL")
                    half = S.pset(32, "PAT_VL32")
                    for j in T.serial(tile):
                        # Interleaved input pairs become two adjacent halves.
                        pairs = S.vld(x[j, 512])
                        even = S.vcvt(pairs, "float32", bf16_full, part=0)
                        odd = S.vcvt(pairs, "float32", bf16_full, part=1)
                        c0 = S.vcvt(S.vld(cos[j, 0], "UNPK_B16"), "float32", half)
                        c1 = S.vcvt(S.vld(cos[j, 32], "UNPK_B16"), "float32", half)
                        s0 = S.vcvt(S.vld(sin[j, 0], "UNPK_B16"), "float32", half)
                        s1 = S.vcvt(S.vld(sin[j, 32], "UNPK_B16"), "float32", half)
                        real = S.vsub(S.vmul(even, c0, half), S.vmul(odd, s0, half), half)
                        imag = S.vadd(S.vmul(odd, c1, half), S.vmul(even, s1, half), half)
                        S.vsts(y[j, 512], S.vcvt(real, "bfloat16", half), half, "PK_B32", extent=32)
                        S.vsts(y[j, 544], S.vcvt(imag, "bfloat16", half), half, "PK_B32", extent=32)
                with T.SimdVF():
                    full = S.pset(32, "PAT_ALL")
                    one = S.pset(32, "PAT_VL1")
                    four = S.pset(32, "PAT_VL4")
                    # Match the 512-channel reduction tree. Fold vectors
                    # 0..3 with 4..7, reduce each pair, then the four sums.
                    for j in T.serial(tile):
                        for i in range(4):
                            a = S.vcvt(S.vld(x[j, i * 64], "UNPK_B16"), "float32", full)
                            b = S.vcvt(S.vld(x[j, i * 64 + 256], "UNPK_B16"), "float32", full)
                            sq = S.vadd(S.vmul(a, a, full), S.vmul(b, b, full), full)
                            S.vsts(partial[j, i], S.vcadd(sq, full), one, "ONEPT_B32")
                    S.mem_bar("VST_VLD")
                    for j in T.serial(tile):
                        total = S.vcadd(S.vld(partial[j, 0]), four)
                        var = S.vadds(S.vmuls(total, T.float32(1.0 / 512.0), full), eps, full)
                        rms = S.vdupv(S.vsqrt(var, full), full)
                        for c in range(0, 512, 64):
                            xv = S.vcvt(S.vld(x[j, c], "UNPK_B16"), "float32", full)
                            wv = S.vcvt(S.vld(w[c], "UNPK_B16"), "float32", full)
                            v = S.vmul(S.vdiv(xv, rms, full), wv, full)
                            if scale_ckv:
                                v = S.vmuls(v, kc_scale, full)
                            S.vsts(y[j, c], S.vcvt(v, "bfloat16", full), full, "PK_B32")

                if tile == 1:
                    if slot >= 0 and slot < capacity:
                        if padded:
                            physical_row = slot + (slot // page) * gap
                            T.copy(y[0, 0:576], Cache[physical_row, 0:576])
                        else:
                            T.copy(y[0, 0:576], Cache[slot, 0:576])
                else:
                    # As in ScatterUpdateV, the scalar pipe reads each slot
                    # directly from GM, while MTE3 writes the full 576 elements.
                    for group in T.serial(tile // 4):
                        for lane in T.unroll(4):
                            T.assume_no_conflict(Cache, cross=True)
                            j = group * 4 + lane
                            dst = T.alloc_var(T.int64, T.int64(Index[row + j]))
                            if j >= skip and dst >= 0 and dst < capacity:
                                if padded:
                                    target = dst + (dst // page) * gap
                                    T.copy(y[j, 0:576], Cache[target, 0:576])
                                else:
                                    T.copy(y[j, 0:576], Cache[dst, 0:576])
                if emit_kv:
                    T.copy(y[skip:tile, 512:576], Rope[start : row + tile, 0:64])
                    T.copy(y[skip:tile, 0:512], Latent[start : row + tile, 0:512])

    return tilelang.compile(main, target="ascend")


def kv_rmsnorm_rope_cache(
    kv,
    gamma,
    cos,
    sin,
    index,
    k_cache,
    ckv_cache,
    *,
    k_rope_scale=None,
    c_kv_scale=None,
    k_rope_offset=None,
    c_kv_offset=None,
    v=None,
    epsilon=1e-5,
    cache_mode="PA_BNSD",
    is_output_kv=False,
    kc_scale=1.0,
):
    """Write distinct valid slots. Prolog may scale the latent before BF16 rounding."""
    if cache_mode != "PA_BNSD" or any(
        arg is not None for arg in (k_rope_scale, c_kv_scale, k_rope_offset, c_kv_offset, v)
    ):
        raise NotImplementedError("TileLang requires non-quantized PA_BNSD")
    if kv.device.type != "npu" or any(
        t.device != kv.device or t.dtype != torch.bfloat16
        for t in (kv, gamma, cos, sin, k_cache, ckv_cache)
    ):
        raise ValueError("Expected BF16 tensors on the same NPU")
    if kv.ndim != 4 or kv.size(1) != 1 or kv.size(3) != 576 or gamma.shape != (512,):
        raise ValueError("Expected kv[B,1,S,576] and gamma[512]")
    batch, _, seq, _ = kv.shape
    rows = batch * seq
    if cos.shape != sin.shape or cos.shape not in ((batch, 1, seq, 64), (batch, 1, 1, 64)):
        raise ValueError("Expected cos/sin[B,1,S,64] or [B,1,1,64]")
    if index.device != kv.device or index.dtype not in (torch.int32, torch.int64) or index.numel() != rows:
        raise ValueError("Expected one int32/int64 slot per token on the same NPU")
    if any(not t.is_contiguous() for t in (kv, gamma, cos, sin, index)):
        raise ValueError("Expected contiguous inputs")
    if k_cache.numel() or ckv_cache.ndim != 4 or ckv_cache.shape[2:] != (1, 576):
        raise ValueError("Expected an empty k_cache and packed ckv_cache[P,L,1,576]")
    pages, page = ckv_cache.shape[:2]
    stride, rem = divmod(ckv_cache.stride(0), 576)
    if rem or stride < page or ckv_cache.stride(1) != 576 or ckv_cache.stride(3) != 1:
        raise ValueError("Only whole-row padding between cache pages is supported")
    if not pages or not page or not math.isfinite(epsilon) or epsilon <= 0 or not math.isfinite(kc_scale):
        raise ValueError("Expected nonempty pages, positive finite epsilon and finite kc_scale")
    rope = kv.new_empty((batch, 1, seq, 64))
    latent = kv.new_empty((batch, 1, seq, 512))
    if rows:
        # Expose the physical rows without moving the cache or crossing the end
        # of the final page. Padding is skipped explicitly in the scatter.
        cache = ckv_cache.as_strided(((pages - 1) * stride + page, 576), (576, 1))
        _, cores = get_npu_core_counts(device_index_of(kv))
        # One row per AIV for short decodes. Share three launch sizes across lengths.
        if rows <= 16:
            cores = min(cores, max(4, 1 << (rows - 1).bit_length()))
        index_dtype = "int64" if index.dtype == torch.int64 else "int32"
        # Broadcast angles use one source row for several input rows.
        tile = 1
        if rows >= 256 and cos.numel() == rows * 64:
            tile = 8
        kernel = _compile(
            cores, index_dtype, bool(is_output_kv), kc_scale != 1.0, tile, stride != page, rows % tile != 0
        )
        kernel(
            kv.view(rows, 576),
            gamma,
            cos.view(-1, 64),
            sin.view(-1, 64),
            index.view(-1),
            cache,
            rope.view(rows, 64),
            latent.view(rows, 512),
            rows,
            seq if cos.size(2) == 1 else 1,
            pages * page,
            page,
            stride - page,
            float(epsilon),
            float(kc_scale),
        )
    return k_cache, ckv_cache, rope, latent
