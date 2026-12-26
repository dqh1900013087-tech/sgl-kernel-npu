"""Ascend 950 TileLang BF16 MLA decode for a paged [latent, RoPE] cache.

The two GM query inputs stay separate. Each group of 16, 32 or 64 heads consumes 128 rows
per physical page, loading each KV row once. The Cube accumulates QK
over four 128-column tiles plus 64 RoPE columns, then reuses the latent portion in L1 for PV.
Each vector core tracks an FP32 online softmax for half the group. Short batches distribute
the sequence across cores and reuse the TileLang split-reduction kernel.
"""

import math
from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S
from tilelang.layout import (
    make_ascend_compact_nz_layout,
    make_ascend_l0c_layout,
    make_ascend_nz_layout,
)

from ...utils.device_utils import get_npu_core_counts
from .qsa_sparse_attention import _MAX_SPLITS, _compile_merge


@lru_cache(None)
def _compile_decode(heads: int, blocks: int, full: bool, bypass_l2: bool, tile_heads: int = 16):
    M, N, D, K = tile_heads, 128, 512, 576
    R = M // 2
    groups = heads // M
    wide = M == 64
    q_tiles = 2 if wide else 4
    p_stride = K // M if wide else 1
    hint = "NOTALLOC_KEEP" if bypass_l2 else "NORMAL_FV"

    # Mode 4 pairs one Cube with two Vector cores. Cube explicitly handles
    # id and id + 16. Each Vector uses its own local id.
    # 0/1 logits ready, 2/3 probabilities ready, 4/5 PV ready, 6 task drained.
    @T.macro
    def publish(flag):
        T.ascend_cross_core_set_flag(4, "PIPE_FIX", flag + 16)
        T.ascend_cross_core_set_flag(4, "PIPE_FIX", flag)

    @T.macro
    def acquire(flag):
        T.ascend_cross_core_wait_flag(4, "PIPE_FIX", flag + 16)
        T.ascend_cross_core_wait_flag(4, "PIPE_FIX", flag)

    @T.macro
    def load_page(cache, slot, page, remain, buf):
        if full:
            T.copy(cache[page, :, :], buf[slot, :, :], l2_cache_ctrl=hint)
        else:
            if remain >= N:
                T.copy(cache[page, :, :], buf[slot, :, :], l2_cache_ctrl=hint)
            else:
                # Bound the source without moving it. ND2NZ copies 'remain'
                # rows at pitch 128 and fills the rest of all 36 NZ groups
                # with zeros. Masking logits alone cannot prevent 0 * NaN in PV.
                clipped = T.Tensor((page * N + remain, K), "bfloat16", cache.data)
                T.copy(clipped[page * N : page * N + N, :], buf[slot, :, :], l2_cache_ctrl=hint)

    @T.prim_func
    def main(
        Q: T.Tensor((T.dynamic("B"), heads, D), "bfloat16"),
        QR: T.Tensor((T.dynamic("B"), heads, 64), "bfloat16"),
        KV: T.Tensor((T.dynamic("S"), N, K), "bfloat16"),
        Table: T.Tensor((T.dynamic("B"), T.dynamic("W")), "int32"),
        Lens: T.Tensor((T.dynamic("L"),), "int32"),
        Out: T.Tensor((T.dynamic("B"), heads, D), "bfloat16"),
        Part: T.Tensor((T.dynamic("U"), D), "float32"),
        Maxima: T.Tensor((T.dynamic("U"),), "float32"),
        Sums: T.Tensor((T.dynamic("U"),), "float32"),
        batch: T.int32,
        width: T.int32,
        pages: T.int32,
        uniform: T.int32,
        splits: T.int32,
        prefix: T.int32,
        scale: T.float32,
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            q_l1 = T.alloc_l1((M, D), "bfloat16")
            qr_l1 = T.alloc_l1((M, 64), "bfloat16")
            # Three KV slots take 432 KiB. At M=64 the 72 KiB Q tile leaves
            # too little L1 for separate P slots. Once QK reads Kr, its final
            # 128 x 64 elements can hold P as 64 x 128 until PV consumes it.
            kv_l1 = T.alloc_l1((3, N, K), "bfloat16")
            if wide:
                p_l1 = T.view(kv_l1, shape=(3 * p_stride, M, N))
                T.annotate_layout({p_l1: make_ascend_nz_layout(p_l1)})
            else:
                p_l1 = T.alloc_l1((3, M, N), "bfloat16")
            # Q stays in L0A for M<=32. At M=64, alternate its two 128-column
            # tiles along with L0B, leaving space for the RoPE and P inputs.
            qa = T.alloc_l0a((q_tiles, M, N), "bfloat16")
            ra = T.alloc_l0a((M, 64), "bfloat16")
            pa = T.alloc_l0a((M, N), "bfloat16")
            kb = T.alloc_l0b((2, N, N), "bfloat16")
            score = T.alloc_l0c((M, N), "float32")
            pv = T.alloc_l0c((4, M, N), "float32")
            # Each PV column tile has the same 16 rows, hence four adjacent
            # NZ tiles can be transferred by FIX as a single 16 x 512 result.
            pv_full = T.view(pv, shape=(M, D))
            logits = T.alloc_shared((2, R, N), "float32")
            update = T.alloc_shared((2, R, D), "float32")
            prob_nz = T.alloc_shared((R + 1, N), "bfloat16")
            T.annotate_layout(
                {
                    pv_full: make_ascend_l0c_layout(pv_full),
                    prob_nz: make_ascend_compact_nz_layout(prob_nz),
                }
            )
            acc = T.alloc_shared((R, D), "float32")
            if wide:
                # Final normalization runs after the last PV update. The next
                # task cannot publish P until the output DMA has drained.
                dst = T.view(update, shape=(4, R, D), dtype="bfloat16")
            else:
                dst = T.alloc_shared((1, R, D), "bfloat16")
            maxima = T.alloc_shared((64,), "float32")
            sums = T.alloc_shared((64,), "float32")
            alpha = T.alloc_shared((2, 64), "float32")
            # The prefix writes directly to Out. Only the suffix needs Part,
            # Maxima, Sums and the second kernel for the split reduction.
            total = prefix + (batch * groups - prefix) * splits
            for it in T.serial((total + blocks - 1) // blocks):
                tid = it * blocks + bx
                if tid < total:
                    unit = T.alloc_var("int32", init=tid)
                    split = T.alloc_var("int32", init=0)
                    if tid >= prefix:
                        unit = prefix + (tid - prefix) // splits
                        split = (tid - prefix) % splits
                    row = unit // groups
                    h = unit % groups * M
                    length = T.alloc_var("int32", init=uniform)
                    if not full:
                        if uniform == 0:
                            length = T.min(width * N, T.max(0, Lens[row]))
                    nt = (length + N - 1) // N
                    begin = T.alloc_var("int32", init=0)
                    end = T.alloc_var("int32", init=nt)
                    if tid >= prefix:
                        begin = nt * split // splits
                        end = nt * (split + 1) // splits
                    count = end - begin
                    with T.Cube():
                        if count > 0:
                            # M->MTE1 slots 2/3 protect L0B and slot 4 protects P.
                            # FIX->M slots 0/1 protect the two distinct L0C regions.
                            T.ascend_set_flag("M_MTE1", 2)
                            T.ascend_set_flag("M_MTE1", 3)
                            T.ascend_set_flag("M_MTE1", 4)
                            T.ascend_set_flag("FIX_M", 0)
                            T.ascend_set_flag("FIX_M", 1)
                            T.ascend_set_flag("MTE1_MTE2", 1)
                            T.ascend_set_flag("MTE1_MTE2", 2)
                            T.copy(Q[row, h : h + M, 0:D], q_l1)
                            T.copy(QR[row, h : h + M, 0:64], qr_l1)
                            T.ascend_set_flag("MTE2_MTE1", 3)
                            base0 = T.min(pages - 1, T.max(0, Table[row, begin]))
                            load_page(KV, 0, base0, length - begin * N, kv_l1)
                            T.ascend_set_flag("MTE2_MTE1", 0)
                            T.ascend_wait_flag("MTE2_MTE1", 3)
                            if not wide:
                                for k in T.unroll(4):
                                    T.copy(q_l1[:, k * N : k * N + N], qa[k, :, :])
                            T.copy(qr_l1, ra)
                            # Prefetch i+1, compute QK(i), then consume P(i-1).
                            # Slot i-1 is reusable only after its final V load.
                            for i in T.serial(count + 1):
                                if i + 1 < count:
                                    nxt = (i + 1) % 3
                                    base = T.min(pages - 1, T.max(0, Table[row, begin + i + 1]))
                                    T.ascend_wait_flag("MTE1_MTE2", nxt)
                                    load_page(KV, nxt, base, length - (begin + i + 1) * N, kv_l1)
                                    T.ascend_set_flag("MTE2_MTE1", nxt)
                                if i < count:
                                    cur = i % 3
                                    st = i % 2
                                    T.ascend_wait_flag("MTE2_MTE1", cur)
                                    T.ascend_wait_flag("FIX_M", 0)
                                    for k in T.unroll(4):
                                        z = (i + k) % 2
                                        T.ascend_wait_flag("M_MTE1", 2 + z)
                                        if wide:
                                            T.copy(q_l1[:, k * N : k * N + N], qa[z, :, :])
                                        T.copy(kv_l1[cur, :, k * N : k * N + N], kb[z, :, :])
                                        T.ascend_set_flag("MTE1_M", 2 + z)
                                        T.ascend_wait_flag("MTE1_M", 2 + z)
                                        T.gemm(
                                            qa[z if wide else k, :, :],
                                            kb[z, :, :],
                                            score,
                                            transpose_B=True,
                                            clear_accum=(k == 0),
                                        )
                                        T.ascend_set_flag("M_MTE1", 2 + z)
                                    T.ascend_wait_flag("M_MTE1", 2 + st)
                                    T.copy(kv_l1[cur, :, D:K], kb[st, :, 0:64])
                                    T.ascend_set_flag("MTE1_M", 2 + st)
                                    T.ascend_wait_flag("MTE1_M", 2 + st)
                                    T.gemm(
                                        ra,
                                        kb[st, :, 0:64],
                                        score,
                                        transpose_B=True,
                                        clear_accum=False,
                                    )
                                    T.ascend_set_flag("M_MTE1", 2 + st)
                                    T.ascend_set_flag("M_FIX", 0)
                                    T.ascend_wait_flag("M_FIX", 0)
                                    T.dual_copy(score, logits[st, :, :])
                                    publish(st)
                                    T.ascend_set_flag("FIX_M", 0)
                                if i > 0:
                                    old = (i + 2) % 3
                                    prev_stage = (i + 1) % 2
                                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 18 + prev_stage)
                                    T.ascend_cross_core_wait_flag(4, "PIPE_MTE1", 2 + prev_stage)
                                    T.ascend_wait_flag("M_MTE1", 4)
                                    T.copy(p_l1[(old + 1) * p_stride - 1, :, :], pa)
                                    T.ascend_wait_flag("FIX_M", 1)
                                    for col in T.unroll(4):
                                        u = (i + col + 1) % 2
                                        T.ascend_wait_flag("M_MTE1", 2 + u)
                                        T.copy(
                                            kv_l1[old, :, col * N : col * N + N],
                                            kb[u, :, :],
                                            transpose=True,
                                        )
                                        T.ascend_set_flag("MTE1_M", 2 + u)
                                        T.ascend_wait_flag("MTE1_M", 2 + u)
                                        T.gemm(
                                            pa,
                                            kb[u, :, :],
                                            pv[col, :, :],
                                            transpose_B=True,
                                            clear_accum=True,
                                        )
                                        T.ascend_set_flag("M_MTE1", 2 + u)
                                    T.ascend_set_flag("MTE1_MTE2", old)
                                    T.ascend_set_flag("M_MTE1", 4)
                                    T.ascend_set_flag("M_FIX", 1)
                                    T.ascend_wait_flag("M_FIX", 1)
                                    T.dual_copy(pv_full, update[prev_stage, :, :])
                                    publish(4 + prev_stage)
                                    T.ascend_set_flag("FIX_M", 1)
                            T.ascend_wait_flag("MTE1_MTE2", 0)
                            T.ascend_wait_flag("MTE1_MTE2", 1)
                            T.ascend_wait_flag("MTE1_MTE2", 2)
                            T.ascend_wait_flag("M_MTE1", 2)
                            T.ascend_wait_flag("M_MTE1", 3)
                            T.ascend_wait_flag("M_MTE1", 4)
                            T.ascend_wait_flag("FIX_M", 0)
                            T.ascend_wait_flag("FIX_M", 1)
                            # Reading P(i) protects logits(i) from QK(i+2).
                            # P(i+2) in turn follows the Vector update for i.
                            # Drain the final outstanding update before changing tasks.
                            acquire(6)
                    with T.Vector():
                        T.ascend_set_flag("MTE3_V", 0)
                        with T.SimdVF():
                            mask = S.pset(32, "PAT_ALL")
                            zero = S.vdup(T.float32(0.0), "float32", mask)
                            neg = S.vdup(-T.infinity("float32"), "float32", mask)
                            S.vsts(maxima[0], neg, mask, "NORM_B32")
                            S.vsts(sums[0], zero, mask, "NORM_B32")
                            for r in range(R):
                                for d in range(0, D, 64):
                                    S.vsts(acc[r, d], zero, mask, "NORM_B32")

                        # Preserve alpha(i-1) while producing alpha(i).
                        for i in T.serial(count + 1):
                            if i < count:
                                st = i % 2
                                cur = i % 3
                                T.ascend_wait_flag("MTE3_V", 0)
                                T.ascend_cross_core_wait_flag(4, "PIPE_V", st)
                                valid = T.alloc_var(
                                    "int32", init=T.min(N, length - (begin + i) * N)
                                )
                                with T.SimdVF():
                                    mask = S.pset(32, "PAT_ALL")
                                    first = S.pset(32, "PAT_VL1")
                                    if not full:
                                        ev_mask = S.update_mask((valid + 1) // 2, 32)
                                        od_mask = S.update_mask(valid // 2, 32)
                                        fill = S.vdup(-T.infinity("float32"), "float32", mask)
                                    # Load even/odd pairs and pack the two BF16 halves
                                    # directly into compact NZ at pitch R+1.
                                    m16 = S.pset(16, "PAT_VL128")
                                    ptr = S.make_ubuf_ptr(
                                        T.access_ptr(prob_nz[0, 0], "w", R + 1, N), "bfloat16"
                                    )
                                    for r in range(R):
                                        even, odd = S.vld2(logits[st, r, 0], "DINTLV_B32")
                                        x = S.vmuls(even, scale, mask)
                                        y = S.vmuls(odd, scale, mask)
                                        if not full:
                                            x = S.vsel(x, fill, ev_mask)
                                            y = S.vsel(y, fill, od_mask)
                                        max_pair = S.vmax(x, y, mask)
                                        prev = S.vld(maxima[r], "BRC_B32")
                                        nxt = S.vmax(
                                            prev, S.vdupv(S.vcmax(max_pair, mask), mask), mask
                                        )
                                        corr = S.vexpdif(prev, nxt, mask)
                                        w = S.vexpdif(x, nxt, mask)
                                        w1 = S.vexpdif(y, nxt, mask)
                                        pair_sum = S.vadd(w, w1, mask)
                                        old = S.vld(sums[r], "BRC_B32")
                                        next_sum = S.vadd(
                                            S.vmul(old, corr, mask),
                                            S.vcadd(pair_sum, mask),
                                            mask,
                                        )
                                        S.vsts(maxima[r], nxt, first, "ONEPT_B32")
                                        S.vsts(sums[r], next_sum, first, "ONEPT_B32")
                                        S.vsts(alpha[st, r], corr, first, "ONEPT_B32")
                                        be = S.vcvt(w, "bfloat16", mask, sat=False, part=0)
                                        bo = S.vcvt(w1, "bfloat16", mask, sat=False, part=1)
                                        packed = S.vor(
                                            T.reinterpret(be, "uint16x128"),
                                            T.reinterpret(bo, "uint16x128"),
                                            m16,
                                        )
                                        ptr = S.vsstb(
                                            T.reinterpret(packed, "bfloat16x128"),
                                            ptr,
                                            T.int32(((R + 1) << 16) | 1),
                                            m16,
                                            update=True,
                                        )
                                T.ascend_set_flag("V_MTE3", 0)
                                T.ascend_wait_flag("V_MTE3", 0)
                                T.copy(
                                    prob_nz[0:R, :],
                                    p_l1[(cur + 1) * p_stride - 1, sid * R : sid * R + R, :],
                                )
                                T.ascend_set_flag("MTE3_V", 0)
                                T.ascend_cross_core_set_flag(4, "PIPE_MTE3", 2 + st)
                            if i > 0:
                                prev_stage = (i + 1) % 2
                                T.ascend_cross_core_wait_flag(4, "PIPE_V", 4 + prev_stage)
                                with T.SimdVF():
                                    mask = S.pset(32, "PAT_ALL")
                                    for r in range(R):
                                        corr = S.vld(alpha[prev_stage, r], "BRC_B32")
                                        for d in range(0, D, 64):
                                            prev = S.vld(acc[r, d], "NORM")
                                            curval = S.vld(update[prev_stage, r, d], "NORM")
                                            val = S.vadd(S.vmul(prev, corr, mask), curval, mask)
                                            S.vsts(acc[r, d], val, mask, "NORM_B32")
                        if count > 0:
                            T.ascend_cross_core_set_flag(4, "PIPE_V", 6)
                        T.ascend_wait_flag("MTE3_V", 0)
                        if tid >= prefix:
                            T.ascend_set_flag("V_MTE3", 1)
                            T.ascend_wait_flag("V_MTE3", 1)
                            T.ascend_set_flag("V_S", 0)
                            T.ascend_wait_flag("V_S", 0)
                            for r in T.serial(R):
                                # (unit, head, split) identifies a unique output row.
                                idx = ((unit - prefix) * M + sid * R + r) * splits + split
                                T.copy(acc[r, 0:D], Part[idx, 0:D])
                                Maxima[idx] = maxima[r]
                                Sums[idx] = sums[r]
                        else:
                            with T.SimdVF():
                                mask = S.pset(32, "PAT_ALL")
                                one = S.vdup(T.float32(1.0), "float32", mask)
                                for r in range(R):
                                    den = S.vmax(S.vld(sums[r], "BRC_B32"), one, mask)
                                    for d in range(0, D, 64):
                                        y = S.vdiv(S.vld(acc[r, d], "NORM"), den, mask)
                                        S.vsts(
                                            dst[0, r, d],
                                            S.vcvt(y, "bfloat16", mask, sat=False),
                                            mask,
                                            "PK_B32",
                                        )
                            T.ascend_set_flag("V_MTE3", 1)
                            T.ascend_wait_flag("V_MTE3", 1)
                            T.copy(dst[0, :, :], Out[row, h + sid * R : h + sid * R + R, 0:D])

                        T.ascend_set_flag("MTE3_V", 1)
                        T.ascend_wait_flag("MTE3_V", 1)

    return tilelang.compile(main, target="ascend", pass_configs={"tl.enable_auto_schedule": False})


def _partition(units: int, pages: int, cores: int):
    """Return direct output units followed by a suffix with the same split count."""
    tail = units % cores
    # Avoid an extra reduction launch on short rows. Otherwise spread the
    # final, partially occupied wave across the remaining Cube cores.
    if pages <= 6 or not tail:
        return units, 1
    splits = min(cores // tail, _MAX_SPLITS, pages)
    if splits <= 3 and pages <= 8:
        return units, 1
    if units < cores and units * 2 >= cores and pages >= 16:
        # With more than half a wave, a few extra waves can still lower
        # the maximum page count per core. Estimate in quarter-page units.
        def cost(n):
            waves = (units * n + cores - 1) // cores
            depth = (pages + n - 1) // n
            return waves * (4 * depth + 3) + (10 if n > 1 else 0)

        splits = min(range(1, min(pages, _MAX_SPLITS, 7) + 1), key=cost)
    return (units - tail, splits) if splits > 1 else (units, 1)


def _lengths(lengths, table, batch, width):
    if isinstance(lengths, torch.Tensor):
        if not (
            lengths.device == table.device
            and lengths.dtype == torch.int32
            and lengths.shape == (batch,)
            and lengths.is_contiguous()
        ):
            raise ValueError("actual_seq_lengths_kv must be a contiguous NPU int32 [B] tensor")
        return lengths, 0, width * 128
    if not isinstance(lengths, (tuple, list)) or len(lengths) != batch:
        raise ValueError("Provide one actual_seq_lengths_kv value per batch row")
    if not all(isinstance(n, int) and 0 < n <= width * 128 for n in lengths):
        raise ValueError("All KV lengths must lie in [1, block_table width * 128]")
    n = max(lengths)
    if min(lengths) == n:
        # Uniform lengths need no host-to-device allocation. The unused tensor
        # is still a legal [>=B] view if the compiler lowers a predicated load.
        return table.view(-1), n, n
    return torch.tensor(lengths, dtype=torch.int32, device=table.device), 0, n


def fused_infer_attention_score(
    query,
    key,
    value,
    *,
    query_rope,
    block_table,
    actual_seq_lengths_kv,
    num_heads,
    num_key_value_heads,
    block_size,
    input_layout,
    key_rope=None,
    scale=1.0,
    sparse_mode=0,
    antiquant_mode=0,
    softmax_lse_flag=False,
    out=None,
    workspace=None,
):
    """Compute one-token MLA decode with shared unquantized paged KV.

    The page table contains physical page IDs. On-device int32 lengths and
    the page table must be valid at execution time (also during graph replay).
    Host lengths are convenient for eager use; use an NPU tensor for graphs.
    """
    if (
        input_layout != "BSND"
        or num_key_value_heads != 1
        or block_size != 128
        or key_rope is not None
        or sparse_mode != 0
        or antiquant_mode != 0
        or softmax_lse_flag
    ):
        raise NotImplementedError(
            "TileLang FIA supports only unmasked BSND packed MLA decode without LSE"
        )
    if query.ndim != 4 or query.shape[1:] != (1, num_heads, 512) or not num_heads or num_heads % 16:
        raise ValueError("Expected query [B, 1, H, 512] with H a positive multiple of 16")
    batch = query.shape[0]
    if not batch or query_rope.shape != (batch, 1, num_heads, 64):
        raise ValueError("Expected query_rope [B, 1, H, 64] with B > 0")
    if key.shape[1:] not in ((128, 576), (1, 128, 576)) or not key.shape[0]:
        raise ValueError("Expected packed KV [P, 128, 576] or [P, 1, 128, 576]")
    if key.data_ptr() != value.data_ptr() or key.shape != value.shape:
        raise ValueError("Packed value must alias the key cache")
    device = query.device
    if device.type != "npu" or any(
        x.device != device or x.dtype != torch.bfloat16 or not x.is_contiguous()
        for x in (query, query_rope, key, value)
    ):
        raise ValueError("Expected contiguous BF16 tensors on the same NPU")
    if any(x.numel() >= 2**31 for x in (query, key, block_table)):
        raise ValueError("Packed FIA requires int32 tensor offsets")
    if (
        block_table.device != device
        or block_table.dtype != torch.int32
        or block_table.ndim != 2
        or block_table.shape[0] != batch
        or not block_table.shape[1]
        or not block_table.is_contiguous()
    ):
        raise ValueError("Expected contiguous NPU int32 block_table [B, max_pages]")
    if not isinstance(scale, (int, float)) or not math.isfinite(scale):
        raise ValueError("scale must be a finite Python number")
    if out is None:
        output = torch.empty_like(query)
        lse = torch.empty(0, dtype=torch.float32, device=device)
    else:
        output, lse = out
        if (
            output.shape != query.shape
            or output.dtype != query.dtype
            or output.device != device
            or not output.is_contiguous()
            or lse.device != device
            or lse.dtype != torch.float32
            or lse.numel() != 0
        ):
            raise ValueError(
                "Expected out=[contiguous tensor like query, empty NPU float32 tensor]"
            )

    width = block_table.shape[1]
    lens, uniform, max_len = _lengths(actual_seq_lengths_kv, block_table, batch, width)
    aic, aiv = get_npu_core_counts(device.index or 0)
    npages = (max_len + 127) // 128
    # Larger groups reuse the same KV page across more heads. Keep smaller
    # groups for short rows and when even a maximum split would underfill
    # the Cube grid at 64 heads per group.
    tile_heads = 16
    if num_heads % 32 == 0 and (npages > 8 or batch * (num_heads // 16) > aic):
        tile_heads = 32
        if num_heads % 64 == 0 and batch * (num_heads // 64) * min(_MAX_SPLITS, npages) >= aic:
            tile_heads = 64
    units = batch * (num_heads // tile_heads)
    prefix, splits = _partition(units, npages, aic)
    full = uniform > 0 and uniform % 128 == 0
    # The 192 MiB threshold comes from an A5 random-page sweep.
    # Tensor lengths use the table capacity to avoid reading the NPU from the host.
    # Multiple head groups may reuse the same cache lines.
    bypass_l2 = num_heads == 16 and batch * npages * 128 * 576 * 2 >= 192 * 1024**2
    items = (units - prefix) * tile_heads
    count = items * splits if splits > 1 else 1
    partial = torch.empty((count, 512), dtype=torch.float32, device=device)
    maxima = torch.empty(count, dtype=torch.float32, device=device)
    sums = torch.empty_like(maxima)
    _compile_decode(num_heads, aic, full, bypass_l2, tile_heads)(
        query.view(batch, num_heads, 512),
        query_rope.view(batch, num_heads, 64),
        key.view(-1, 128, 576),
        block_table,
        lens,
        output.view(batch, num_heads, 512),
        partial,
        maxima,
        sums,
        batch,
        width,
        key.shape[0],
        uniform,
        splits,
        prefix,
        float(scale),
    )
    if splits > 1:
        _compile_merge(512, aiv)(
            partial.view(items, splits, 512),
            maxima.view(items, splits),
            sums.view(items, splits),
            output.view(-1, 512)[prefix * tile_heads :],
            items,
            splits,
        )
    return output, lse
