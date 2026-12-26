# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Deterministic KV and MLA Prolog inputs shared by the two benchmark backends.

Adapted from the ops-transformer tests
posembedding/kv_rms_norm_rope_cache/tests/pytest/test_bf16_packed_kv_rms_rope.py
and attention/mla_prolog_v3/tests/pytest/test_bf16_packed_kv.py.
"""

import sgl_kernel_npu  # Set the bundled vendor path before importing TorchNPU.
import torch
import torch_npu

from sgl_kernel_npu.operators.attention import mla_prolog_v3
from sgl_kernel_npu.operators.mem_cache import kv_rmsnorm_rope_cache

__all__ = [
    "PAGE",
    "kv_rmsnorm_rope_cache",
    "make_cache",
    "make_case",
    "make_inputs",
    "mla_prolog_v3",
    "pack_inputs",
]

BF16 = torch.bfloat16
PAGE = 128
HIDDEN, RANK, HEADS, DIM, LATENT, ROTARY = 7168, 1536, 16, 128, 512, 64
KV_FILL, PROLOG_FILL = -73.0, -37.0


def make_case(batch, seq, page):
    count = batch * seq
    pages = (count + page - 1) // page + 2
    limit = pages * page
    rng = torch.Generator().manual_seed(17)
    fixed = [page - 1, page, 0, limit - 1]
    other = [i for i in torch.randperm(limit, generator=rng).tolist() if i not in fixed]
    slots = torch.tensor((fixed + other)[:count], dtype=torch.int64)

    def rand(*shape):
        return torch.randn(shape, generator=rng).bfloat16()

    kv = rand(batch, 1, seq, LATENT + ROTARY)
    gamma = 1 + 0.1 * rand(LATENT)
    angles = rand(batch, 1, seq, ROTARY // 2).float().repeat(1, 1, 1, 2)
    inputs = (kv, gamma, angles.cos().bfloat16(), angles.sin().bfloat16(), slots)
    return tuple(t.npu() for t in inputs), pages


def make_cache(pages, page, packed):
    def alloc(width):
        # Keep canary pages on both sides of the visible cache.
        data = torch.full((pages + 2, page, 1, width), KV_FILL, dtype=BF16, device="npu")
        return data[1:-1]

    return alloc(0 if packed else ROTARY), alloc(LATENT + ROTARY if packed else LATENT)


def _prolog_cache(pages, width):
    return torch.full((pages, PAGE, 1, width), PROLOG_FILL, dtype=BF16, device="npu")


def make_inputs(tokens, *, mxfp8=False):
    """Use GLM-5.3 dimensions for MXFP8 and the original dimensions for BF16."""
    hidden, rank, dim = (6144, 2048, 192) if mxfp8 else (HIDDEN, RANK, DIM)
    rng = torch.Generator(device="cpu").manual_seed(42)

    def random(*dims, scale=1.0):
        x = torch.randn(dims, generator=rng, device="cpu")
        return x.mul_(scale).to(BF16).npu()

    def fp8(*dims):
        return torch.randn(dims, generator=rng, device="cpu").to(torch.float8_e4m3fn).npu()

    def nz(k, n):
        weight = fp8(k, n) if mxfp8 else random(k, n, scale=k**-0.5)
        return torch_npu.npu_format_cast(weight, 29)

    def mx_scale(n, k, exponent):
        raw = torch.full((n, k // 32), 127 + exponent, dtype=torch.uint8, device="cpu")
        return raw.view(torch.float8_e8m0fnu).npu()

    pages = (tokens + PAGE - 1) // PAGE + 2
    edges = [PAGE - 1, PAGE, 0, pages * PAGE - 1]
    other = [i for i in range(pages * PAGE) if i not in edges]
    slots = (edges + list(reversed(other[::2])) + other[1::2])[:tokens]
    positions = 17 + 3 * torch.arange(tokens, dtype=torch.float32)
    phase = positions[:, None] * (10000.0 ** (-torch.arange(0, ROTARY, 2) / ROTARY))
    phase = phase.repeat(1, 2)
    inputs = dict(
        token_x=fp8(tokens, hidden) if mxfp8 else random(tokens, hidden),
        weight_dq=nz(hidden, rank),
        weight_uq_qr=nz(rank, HEADS * (dim + ROTARY)),
        weight_uk=random(HEADS, dim, LATENT, scale=dim**-0.5),
        weight_dkv_kr=nz(hidden, LATENT + ROTARY),
        rmsnorm_gamma_cq=1 + random(rank, scale=0.05),
        rmsnorm_gamma_ckv=1 + random(LATENT, scale=0.05),
        rope_sin=phase.sin().to(BF16).npu(),
        rope_cos=phase.cos().to(BF16).npu(),
        kv_cache=_prolog_cache(pages, LATENT),
        kr_cache=_prolog_cache(pages, ROTARY),
        cache_index=torch.tensor(slots, dtype=torch.int64, device="npu"),
        cache_mode="PA_BSND",
        query_norm_flag=True,
        weight_quant_mode=0,
        kv_cache_quant_mode=0,
        query_quant_mode=0,
        ckvkr_repo_mode=0,
        quant_scale_repo_mode=0,
    )
    if mxfp8:
        inputs.update(
            weight_quant_mode=3,
            dequant_scale_x=mx_scale(tokens, hidden, 0),
            dequant_scale_w_dq=mx_scale(rank, hidden, -6),
            dequant_scale_w_uq_qr=mx_scale(HEADS * (dim + ROTARY), rank, -5),
            dequant_scale_w_dkv_kr=mx_scale(LATENT + ROTARY, hidden, -6),
        )
    return inputs


def pack_inputs(split):
    """Use the same projections and a fresh, interleaved per-slot KV/RoPE cache."""
    kv = split["kv_cache"]
    return dict(
        split,
        kv_cache=_prolog_cache(len(kv), LATENT + ROTARY),
        kr_cache=kv.new_empty(0),
        ckvkr_repo_mode=1,
    )
