"""Ascend 950 TileLang BF16 MLA decode for a paged [latent, RoPE] cache.

The two GM query inputs stay separate. Each 16-head tile consumes 128 rows
per physical page, loading each KV row once. The Cube accumulates QK
over four 128-column tiles plus 64 RoPE columns, then reuses the latent portion in L1 for PV.
Each vector core tracks an FP32 online softmax for eight heads. Short batches distribute
the sequence across cores and reuse the TileLang split-reduction kernel.
"""

import math
from functools import lru_cache

import tilelang
import tilelang.ascend.language as T
import torch
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout

from ...utils.device_utils import get_npu_core_counts
from .qsa_sparse_attention import _MAX_SPLITS, _compile_merge


@lru_cache(None)
def _compile_decode(heads: int, split_kv: bool, blocks: int):
    M, N, D, K = 16, 128, 512, 576
    R = M // 2
    groups = heads // M

    @T.prim_func
    def main(
        Q: T.Tensor((T.dynamic("B"), heads, D), "bfloat16"),
        QR: T.Tensor((T.dynamic("B"), heads, 64), "bfloat16"),
        KV: T.Tensor((T.dynamic("S"), K), "bfloat16"),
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
        scale: T.float32,
    ):
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            q_l1 = T.alloc_l1((M, D), "bfloat16")
            qr_l1 = T.alloc_l1((M, 64), "bfloat16")
            kv_l1 = T.alloc_l1((N, K), "bfloat16")
            p_l1 = T.alloc_l1((M, N), "bfloat16")
            # The four query tiles stay in L0A throughout this split.
            # QK and PV share two 32 KiB L0B tiles.
            qa = T.alloc_l0a((4, M, N), "bfloat16")
            ra = T.alloc_l0a((M, 64), "bfloat16")
            pa = T.alloc_l0a((M, N), "bfloat16")
            kb = T.alloc_l0b((N, N), "bfloat16")
            score = T.alloc_l0c((M, N), "float32")
            pv = T.alloc_l0c((M, N), "float32")

            tail = T.alloc_shared((16, K), "bfloat16")
            logits = T.alloc_shared((R, N), "float32")
            # ND-to-NZ scatter needs 16 logical rows. Fold the two
            # 64-column halves of each AIV's eight rows onto the row axis.
            prob = T.alloc_shared((M, 64), "bfloat16")
            prob_nz = T.alloc_shared((M + 1, 64), "bfloat16")
            T.annotate_layout({prob_nz: make_ascend_compact_nz_layout(prob_nz)})
            update = T.alloc_shared((R, N), "float32")
            acc = T.alloc_shared((R, D), "float32")
            dst = T.alloc_shared((R, D), "bfloat16")
            maxima = T.alloc_shared((64,), "float32")
            sums = T.alloc_shared((64,), "float32")
            alpha = T.alloc_shared((64,), "float32")

            # Keep the next KV page in a separate L1 tile. The tail staging
            # tile, online state and QK accumulator are reused in place.
            T.annotate_buffer_versions(
                {kv_l1: 2, kb: 2, score: 1, tail: 1, acc: 1, maxima: 1, sums: 1}
            )
            total = batch * groups * splits
            for it in T.serial((total + blocks - 1) // blocks):
                tid = it * blocks + bx
                if tid < total:
                    unit = tid // splits
                    split = tid % splits
                    row = unit // groups
                    h = (unit % groups) * M
                    length = T.alloc_var("int32", init=uniform)
                    if uniform == 0:
                        length = T.min(width * 128, T.max(0, Lens[row]))
                    nt = (length + N - 1) // N
                    begin = T.alloc_var("int32", init=nt * split // splits)
                    end = T.alloc_var("int32", init=nt * (split + 1) // splits)

                    with T.SimdVF():
                        mask = S.pset(32, "PAT_ALL")
                        zero = S.vdup(T.float32(0.0), "float32", mask)
                        neg = S.vdup(-T.infinity("float32"), "float32", mask)
                        S.vsts(maxima[0], neg, mask, "NORM_B32")
                        S.vsts(sums[0], zero, mask, "NORM_B32")
                        for r in range(R):
                            for d in range(0, D, 64):
                                S.vsts(acc[r, d], zero, mask, "NORM_B32")

                    T.copy(Q[row, h : h + M, 0:D], q_l1)
                    T.copy(QR[row, h : h + M, 0:64], qr_l1)
                    for k in T.serial(4):
                        T.assume_conflict(qa)
                        T.copy(q_l1[0:M, k * N : (k + 1) * N], qa[k, 0:M, 0:N])
                    T.copy(qr_l1, ra)
                    for dt in T.Pipelined(end - begin, num_stages=2):
                        # The same scratch tiles are reused serially. Treat their
                        # dependencies conservatively instead of asking the
                        # scheduler to prove overlap for each dynamic split.
                        T.assume_conflict(q_l1)
                        T.assume_conflict(qr_l1)
                        # The two AIVs own disjoint rows. Keep dependencies
                        # from both half-tiles to the Cube's full-tile read.
                        T.assume_no_conflict(p_l1[0:R, 0:64], p_l1[R:M, 0:64])
                        T.assume_no_conflict(p_l1[0:R, 64:N], p_l1[R:M, 64:N])
                        T.assume_conflict(qa)
                        T.assume_conflict(ra)
                        T.assume_conflict(pa)
                        T.assume_conflict(kb)
                        T.assume_conflict(score)
                        T.assume_conflict(tail)
                        T.assume_conflict(logits)
                        T.assume_conflict(prob)
                        T.assume_conflict(prob_nz)
                        T.assume_conflict(maxima)
                        T.assume_conflict(sums)
                        T.assume_conflict(alpha)
                        t = begin + dt
                        page = T.max(0, T.min(pages - 1, Table[row, t]))
                        base = page * N
                        valid = T.alloc_var("int32", init=T.min(N, length - t * N))
                        if valid == N:
                            T.copy(KV[base : base + N, 0:K], kv_l1)
                        else:
                            # Inactive cache rows may contain NaNs. Masking the
                            # scores alone would still allow 0 * NaN in PV.
                            # ND-to-NZ conversion also uses UB scratch. Stage
                            # only a quarter of the physical page at a time.
                            for chunk in T.serial(4):
                                T.assume_conflict(tail)
                                c0 = chunk * 32
                                r0 = c0 + sid * 16
                                T.assume_no_conflict(
                                    kv_l1[c0 : c0 + 16, 0:K],
                                    kv_l1[c0 + 16 : c0 + 32, 0:K],
                                )
                                count = T.alloc_var(
                                    "int32", init=T.min(16, T.max(0, valid - r0))
                                )
                                with T.SimdVF():
                                    mask = S.pset(32, "PAT_ALL")
                                    z = S.vdup(T.float32(0.0), "float32", mask)
                                    zb = S.vcvt(z, "bfloat16", mask)
                                    for r in range(16):
                                        for d in range(0, K, 64):
                                            S.vsts(tail[r, d], zb, mask, "PK_B32")
                                if count > 0:
                                    T.copy(
                                        KV[base + r0 : base + r0 + count, 0:K],
                                        tail[0:count, 0:K],
                                    )
                                T.dual_copy(tail, kv_l1[c0 : c0 + 32, 0:K])

                        # Separate the four equal-width tiles from the RoPE tail.
                        # A conditional inside a five-step loop serializes L0B
                        # reuse on A5. Keep the final step pipelined to advance
                        # the same ping-pong counter before PV starts.
                        for k in T.Pipelined(4, num_stages=2):
                            T.assume_conflict(kb)
                            T.assume_conflict(score)
                            T.copy(kv_l1[0:N, k * N : (k + 1) * N], kb)
                            T.gemm(
                                qa[k, 0:M, 0:N],
                                kb,
                                score,
                                transpose_B=True,
                                clear_accum=(k == 0),
                            )
                        for k_last in T.Pipelined(1, num_stages=2):
                            T.copy(kv_l1[0:N, D:K], kb[0:N, 0:64])
                            T.gemm(
                                ra,
                                kb[0:N, 0:64],
                                score,
                                transpose_B=True,
                                clear_accum=False,
                            )
                        T.dual_copy(score, logits)

                        with T.SimdVF():
                            mask = S.pset(32, "PAT_ALL")
                            first = S.pset(32, "PAT_VL1")
                            first_half = S.update_mask(T.min(valid, 64), 32)
                            second_half = S.update_mask(T.max(valid - 64, 0), 32)
                            neg = S.vdup(-T.infinity("float32"), "float32", mask)
                            for r in range(R):
                                x = S.vmuls(S.vld(logits[r, 0], "NORM"), scale, mask)
                                y = S.vmuls(S.vld(logits[r, 64], "NORM"), scale, mask)
                                x = S.vsel(x, neg, first_half)
                                y = S.vsel(y, neg, second_half)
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
                                new = S.vadd(
                                    S.vmul(old, corr, mask),
                                    S.vcadd(pair_sum, mask),
                                    mask,
                                )
                                S.vsts(maxima[r], nxt, first, "ONEPT_B32")
                                S.vsts(sums[r], new, first, "ONEPT_B32")
                                S.vsts(alpha[r], corr, first, "ONEPT_B32")
                                S.vsts(
                                    prob[r, 0],
                                    S.vcvt(w, "bfloat16", mask, sat=False),
                                    mask,
                                    "PK_B32",
                                )

                                S.vsts(
                                    prob[r + R, 0],
                                    S.vcvt(w1, "bfloat16", mask, sat=False),
                                    mask,
                                    "PK_B32",
                                )

                        T.copy(prob, prob_nz[0:M, 0:64])
                        T.dual_copy(prob_nz[0:R, 0:64], p_l1[0:M, 0:64])
                        T.dual_copy(prob_nz[R:M, 0:64], p_l1[0:M, 64:N])
                        T.copy(p_l1, pa)
                        for col in T.Pipelined(4, num_stages=2):
                            T.assume_conflict(kb)
                            T.assume_conflict(pv)
                            T.assume_conflict(update)
                            T.assume_conflict(acc)
                            d0 = col * N
                            T.copy(kv_l1[0:N, d0 : d0 + N], kb, transpose=True)
                            T.gemm(pa, kb, pv, transpose_B=True, clear_accum=True)
                            T.dual_copy(pv, update)
                            with T.SimdVF():
                                mask = S.pset(32, "PAT_ALL")
                                for r in range(R):
                                    corr = S.vld(alpha[r], "BRC_B32")
                                    for d in range(0, N, 64):
                                        prev = S.vld(acc[r, d0 + d], "NORM")
                                        cur = S.vld(update[r, d], "NORM")
                                        val = S.vadd(
                                            S.vmul(prev, corr, mask), cur, mask
                                        )
                                        S.vsts(acc[r, d0 + d], val, mask, "NORM_B32")

                    if split_kv:
                        for r in T.serial(R):
                            # (unit, head, split) identifies a unique output row.
                            T.assume_no_conflict(Part, cross=True)
                            T.assume_no_conflict(Maxima, cross=True)
                            T.assume_no_conflict(Sums, cross=True)
                            idx = (unit * M + sid * R + r) * splits + split
                            T.copy(acc[r, 0:D], Part[idx, 0:D])
                            Maxima[idx] = maxima[r]
                            Sums[idx] = sums[r]
                    else:
                        T.assume_conflict(dst)
                        T.assume_no_conflict(Out, cross=True)
                        with T.SimdVF():
                            mask = S.pset(32, "PAT_ALL")
                            one = S.vdup(T.float32(1.0), "float32", mask)
                            for r in range(R):
                                den = S.vmax(S.vld(sums[r], "BRC_B32"), one, mask)
                                for d in range(0, D, 64):
                                    y = S.vdiv(S.vld(acc[r, d], "NORM"), den, mask)
                                    S.vsts(
                                        dst[r, d],
                                        S.vcvt(y, "bfloat16", mask, sat=False),
                                        mask,
                                        "PK_B32",
                                    )
                        T.dual_copy(dst, Out[row, h : h + M, 0:D])

    return tilelang.compile(main, target="ascend")


def _decode_splits(units, pages, cores):
    """Balance long rows across the Cube grid without splitting short pages."""
    base = max(1, min(_MAX_SPLITS, cores // units, pages))
    if pages < 16 or units * 2 < cores or units >= 2 * cores:
        return base

    def cost(splits):
        waves = (units * splits + cores - 1) // cores
        depth = (pages + splits - 1) // splits
        # A5 estimate in quarter-page units. Each wave reloads Q, and
        # splitting adds a separate vector reduction. Prefer fewer splits
        # on ties and cap temporary storage when the table is overprovisioned.
        return waves * (4 * depth + 3) + (10 if splits > 1 else 0)

    return min(range(1, min(pages, _MAX_SPLITS, 7) + 1), key=cost)


def _lengths(lengths, table, batch, width):
    if isinstance(lengths, torch.Tensor):
        if not (
            lengths.device == table.device
            and lengths.dtype == torch.int32
            and lengths.shape == (batch,)
            and lengths.is_contiguous()
        ):
            raise ValueError(
                "actual_seq_lengths_kv must be a contiguous NPU int32 [B] tensor"
            )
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
    if (
        query.ndim != 4
        or query.shape[1:] != (1, num_heads, 512)
        or not num_heads
        or num_heads % 16
    ):
        raise ValueError(
            "Expected query [B, 1, H, 512] with H a positive multiple of 16"
        )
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
    units = batch * (num_heads // 16)
    splits = _decode_splits(units, (max_len + 127) // 128, aic)
    items = batch * num_heads
    count = items * splits if splits > 1 else 1
    partial = torch.empty((count, 512), dtype=torch.float32, device=device)
    maxima = torch.empty(count, dtype=torch.float32, device=device)
    sums = torch.empty_like(maxima)
    _compile_decode(num_heads, splits > 1, aic)(
        query.view(batch, num_heads, 512),
        query_rope.view(batch, num_heads, 64),
        key.view(-1, 576),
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
        float(scale),
    )
    if splits > 1:
        _compile_merge(512, aiv)(
            partial.view(items, splits, 512),
            maxima.view(items, splits),
            sums.view(items, splits),
            output.view(items, 512),
            items,
            splits,
        )
    return output, lse
