#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Deterministic BF16 MLA decode inputs and a standalone FP32 reference.

Adapted from ops-transformer
attention/fused_infer_attention_score/tests/pytest/mla_packed_kv/test_mla_packed_kv.py
"""

from typing import NamedTuple

import torch

PAGE = 128
LATENT = 512
ROPE = 64
SCALE = 192**-0.5
CASES = {
    "kv128": (16, [128]),
    "kv512": (16, [512]),
    # Exercise direct MTE2 copies with and without Flash Decode.
    "kv2048": (16, [2048]),
    "fd_boundary": (16, [2048] * 13),
    "batch16": (16, [4096] * 16),
    "long_fd": (16, [8320] * 8),
    "mixed_tail": (16, [256, 511]),
    "short_tail": (16, [1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127]),
    "lookahead_tail": (16, [129, 143, 161, 191, 193, 225, 241, 255]),
    "long_fd_tail": (16, [8193, 8209, 8225, 8241, 8257, 8273, 8289, 8305]),
    "tail": (32, [129]),
    "batch": (64, [17, 255, 385]),
}


class Inputs(NamedTuple):
    q: torch.Tensor
    qr: torch.Tensor
    k: torch.Tensor
    kr: torch.Tensor
    table: torch.Tensor
    lengths: list


def make_inputs(name):
    heads, lengths = CASES[name]
    gen = torch.Generator().manual_seed(20261222)
    batch = len(lengths)
    width = (max(lengths) + PAGE - 1) // PAGE
    # Descending odd IDs leave holes between pages. Reading the cache in
    # physical order or assuming an identity block table yields a different result.
    pages = 2 * batch * width
    table = torch.arange(pages - 1, 0, -2, dtype=torch.int32).view(batch, width)

    def rand(*shape):
        return torch.randn(shape, generator=gen).to(torch.bfloat16)

    return Inputs(
        rand(batch, 1, heads, LATENT),
        rand(batch, 1, heads, ROPE),
        rand(pages, PAGE, LATENT),
        rand(pages, PAGE, ROPE),
        table,
        lengths,
    )


def golden(x):
    """FP32 CPU reference using separate NoPE and RoPE dot products."""
    rows = []
    for b, length in enumerate(x.lengths):
        ids = x.table[b, : (length + PAGE - 1) // PAGE].long()
        latent = x.k.index_select(0, ids).flatten(0, 1)[:length].float()
        rope = x.kr.index_select(0, ids).flatten(0, 1)[:length].float()
        score = x.q[b, 0].float() @ latent.T + x.qr[b, 0].float() @ rope.T
        rows.append(torch.softmax(score * SCALE, dim=-1) @ latent)
    return torch.stack(rows).unsqueeze(1)
