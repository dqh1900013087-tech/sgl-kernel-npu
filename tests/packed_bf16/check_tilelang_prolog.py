"""Ascend 950 checks for TileLang Prolog, including nonuniform MX scales."""

import argparse

import sgl_kernel_npu
import torch
import torch_npu

from sgl_kernel_npu.implementation.tilelang.attention.mla_prolog_v3 import prepare_weights
from sgl_kernel_npu.implementation.tilelang.attention.mla_prolog_v3_mxfp8 import (
    _project_mx,
    _project_mx_pair,
    _quant_mx,
)
from sgl_kernel_npu.implementation.utils.device_utils import get_npu_core_counts
from sgl_kernel_npu.operators.attention import mla_prolog_v3


def check_project(tokens, k, n, packed):
    """Exercise both SF_K strides and all K offsets against exact CPU products."""
    rng = torch.Generator().manual_seed(721)

    def data(rows):
        x = torch.randint(-2, 3, (rows, k), generator=rng).float()
        e = torch.randint(-2, 3, (rows, k // 32), generator=rng)
        expected = (x.view(rows, -1, 32) * torch.exp2(e.float()).unsqueeze(-1)).view(rows, k)
        scale = (127 + e).byte().view(torch.float8_e8m0fnu)
        return x.to(torch.float8_e4m3fn).npu(), scale.npu(), expected

    x, sx, a = data(tokens)
    w, sw, b = data(n)
    w = w.t() if packed else w.view(torch.uint8).t().contiguous().view(torch.float8_e4m3fn)
    actual = _project_mx(x, w, sx, sw, get_npu_core_counts()[0])
    torch.testing.assert_close(actual.cpu(), a @ b.t(), rtol=0, atol=0)
    print(f"PASS MX projection T={tokens} K={k} N={n} packed={packed}", flush=True)


def make_case(rows, mx, padded, norm, batch):
    """Build host-side projections, angles, references, and independent cache guards."""
    rng = torch.Generator().manual_seed(42)
    hidden, rank, dim = (6144, 2048, 192) if mx else (7168, 1536, 128)
    heads, page = 16, 128
    shape = (batch, rows // batch) if batch else (rows,)
    kw = {}
    bf16 = torch.bfloat16
    f8, e8 = torch.float8_e4m3fn, torch.float8_e8m0fnu

    def rand(*dims):
        return torch.randn(dims, generator=rng)

    def scaled(name, n, k, exponent):
        x = rand(n, k).to(f8)
        # Different per-row and per-group scales exercise the full K stride.
        e = torch.randint(exponent - 1, exponent + 2, (n, k // 32), generator=rng)
        kw[name] = (127 + e).byte().view(e8).npu()
        true_x = x.float().view(n, -1, 32) * torch.exp2(e.float()).unsqueeze(-1)
        return x, true_x.view(n, k)

    def weight(key, k, n):
        if mx:
            # Weight E8M0 scales use [N, K/32] even for logical [K,N] weights.
            data, full = scaled("dequant_scale_w_" + key, n, k, -6 if k > rank else -5)
            w = data.t().contiguous()
            value = full.t()
        else:
            w = (rand(k, n) * k**-0.5).bfloat16()
            value = w.float()
        kw["weight_" + key] = w.npu()
        return value

    if mx:
        raw, x = scaled("dequant_scale_x", rows, hidden, 0)
    else:
        raw = rand(rows, hidden).bfloat16()
        x = raw.float()
    cq = x @ weight("dq", hidden, rank)
    kv = x @ weight("dkv_kr", hidden, 576)
    if not mx:
        cq, kv = cq.bfloat16().float(), kv.bfloat16().float()
    gamma_q = (1 + rand(rank) * 0.05).bfloat16()
    gamma_k = (1 + rand(512) * 0.05).bfloat16()
    eps = 1e-5

    def rms(t, gamma):
        variance = t.square().mean(-1, keepdim=True)
        return (t / torch.sqrt(variance + eps) * gamma.float()).bfloat16()

    q = rms(cq, gamma_q)
    ckv = rms(kv[:, :512], gamma_k)
    if mx:
        grouped = q.float().view(rows, -1, 32)
        exp = (grouped.abs().amax(-1).view(torch.int32) >> 23) - 8
        bits = exp.clamp_min(0).byte()
        scale = torch.exp2(bits.float() - 127).unsqueeze(-1)
        q = (grouped / scale).clamp(-448.0, 448.0).to(f8)
        q_float = (q.float() * scale).view(rows, rank)
        qscale = bits.view(e8)
    else:
        q_float, qscale = q.float(), torch.empty(0)
    qc_qr = (q_float @ weight("uq_qr", rank, heads * (dim + 64))).view(rows, heads, dim + 64)
    w_uk = (rand(heads, dim, 512) * dim**-0.5).bfloat16()
    query = torch.einsum("thd,hdc->thc", qc_qr[..., :dim].bfloat16().float(), w_uk.float()).bfloat16()
    phase = rand(rows, 64)
    sin, cos = phase.sin().bfloat16(), phase.cos().bfloat16()

    def rotate(t):
        v = t if mx else t.bfloat16().float()
        a, b = v[..., ::2], v[..., 1::2]
        c, s = cos.float()[:, None], sin.float()[:, None]
        lo = a * c[..., :32] - b * s[..., :32]
        hi = a * s[..., 32:] + b * c[..., 32:]
        return torch.cat((lo, hi), -1).bfloat16()

    rope = rotate(qc_qr[..., dim:])
    kr = rotate(kv[:, None, 512:]).view(rows, 64)
    slots = torch.arange(rows) * 2 + page - 1
    if rows > 1:
        slots[-1] = -1
    pages = (2 * rows + page - 1) // page + 2
    backing = torch.full((pages, page + int(padded), 1, 576), -73, dtype=bf16).npu()
    kw.update(
        token_x=raw.view(*shape, hidden).npu(),
        weight_uk=w_uk.npu(),
        rmsnorm_gamma_cq=gamma_q.npu(),
        rmsnorm_gamma_ckv=gamma_k.npu(),
        rope_sin=sin.view(*shape, 64).npu(),
        rope_cos=cos.view(*shape, 64).npu(),
        kv_cache=backing[:, :page],
        kr_cache=backing.new_empty(0),
        cache_index=slots.view(*shape).npu(),
        cache_mode="PA_BSND",
        query_norm_flag=norm,
        weight_quant_mode=3 if mx else 0,
        ckvkr_repo_mode=1,
        rmsnorm_epsilon_cq=eps,
        rmsnorm_epsilon_ckv=eps,
    )
    expected = (
        query.view(*shape, heads, 512),
        rope.view(*shape, heads, 64),
        torch.empty(0),
        q.view(*shape, rank) if norm else q.new_empty(0),
        qscale if norm else qscale.new_empty(0),
    )
    return prepare_weights(kw), expected, slots, backing, torch.cat((ckv, kr), dim=-1)


def check_prolog(tokens, mxfp8, padded=True, norm=True, batch=None):
    inputs, expected, slots, backing, ref_cache = make_case(tokens, mxfp8, padded, norm, batch)
    outputs = mla_prolog_v3(**inputs, impl="tilelang")
    assert len(outputs) == len(expected)
    used = slots >= 0
    page = inputs["kv_cache"].size(1)
    p, r = slots[used] // page, slots[used] % page
    actual = backing.cpu()
    guard = torch.ones(actual.shape[:2], dtype=torch.bool)
    guard[p, r] = False
    assert (actual[guard] == -73).all(), "cache padding or unselected rows changed"
    actual_cache = actual[p, r, 0]
    errors = {}
    for name, t, ref in zip(
        ("query", "rope", "q_scale", "norm", "norm_scale", "cache"),
        (*outputs, actual_cache),
        (*expected, ref_cache[used]),
    ):
        assert t.shape == ref.shape and t.dtype == ref.dtype, (name, t.shape, t.dtype)
        if not t.numel():
            continue
        t = t.cpu().float()
        assert torch.isfinite(t).all(), name
        if name == "norm_scale":
            torch.testing.assert_close(t, ref.float(), rtol=0, atol=0)
        rel = (t - ref.float()).norm() / ref.float().norm().clamp_min(1e-12)
        errors[name] = round(rel.item(), 7)
        assert rel.item() <= 0.01, (name, rel)
    print(f"PASS T={tokens} MX={mxfp8} padded={padded} norm={norm} relative_l2={errors}", flush=True)


def check_quant():
    rng = torch.Generator().manual_seed(608)
    x = torch.randn(17, 2048, generator=rng).bfloat16()
    x[0].zero_()
    x[1].fill_(1.0)
    x = x.npu()
    expected = torch.ops.npu.npu_dynamic_mx_quant(
        x, axis=1, dst_type=torch.float8_e4m3fn, block_size=32, scale_alg=None
    )
    actual = _quant_mx(x, get_npu_core_counts()[1])
    for result, ref in zip(actual, expected):
        torch.testing.assert_close(
            result.cpu().view(torch.uint8).flatten(), ref.cpu().view(torch.uint8).flatten(),
            rtol=0, atol=0,
        )
    print("PASS standalone MX quantization", flush=True)


def check_fusion():
    """Compare the paired projection and BF16 rounding boundary independently."""
    aic, aiv = get_npu_core_counts()
    inputs, *_ = make_case(17, True, True, True, None)
    x = inputs["token_x"]
    wq = inputs["weight_dq"]
    wkv = inputs["weight_dkv_kr"]
    sx, sq, skv = (inputs["dequant_scale_" + key] for key in ("x", "w_dq", "w_dkv_kr"))
    pair = _project_mx_pair(x, wq, wkv, sx, sq, skv, aic)
    for result, w, s in zip(pair, (wq, wkv), (sq, skv)):
        ref = _project_mx(x, w, sx, s, aic)
        torch.testing.assert_close(result.cpu(), ref.cpu(), rtol=0, atol=0)
    print("PASS paired MX projection", flush=True)

    # 1.0625 is an E4M3 midpoint. A small gain moves it above that
    # midpoint in FP32, but the intermediate BF16 rounds it back.
    cq = torch.ones(17, 2048, dtype=torch.float32)
    cq[1::2] *= -1
    gamma = torch.ones(2048, dtype=torch.bfloat16)
    gamma[::2] = 1.0625
    gain = 1.0 + 2**-10
    rounded = (cq * gamma.float() * gain).bfloat16()
    ref = _quant_mx(rounded.npu(), aiv)
    actual = _quant_mx(cq.npu(), aiv, gamma.npu(), 1e-8, gain)
    for result, expected in zip(actual, ref):
        torch.testing.assert_close(
            result.cpu().view(torch.uint8), expected.cpu().view(torch.uint8), rtol=0, atol=0,
        )
    print("PASS fused FP32 RMSNorm -> BF16 -> MX", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--only", choices=("project", "prolog", "quant", "fusion"))
    parser.add_argument("--tokens", nargs="+", type=int, default=[1, 17, 32, 33, 128])
    parser.add_argument("--projection", choices=("mx", "bf16", "both"), default="both")
    args = parser.parse_args()
    torch_npu.npu.set_device(args.device)
    print(sgl_kernel_npu.__file__, torch.npu.get_device_name(), flush=True)
    if args.only in (None, "project"):
        check_project(17, 6144, 576, True)
        check_project(65, 2048, 4096, True)
        check_project(1, 2048, 128, False)
    if args.only in (None, "prolog"):
        for mx in (False, True):
            if args.projection == "both" or args.projection == ("mx" if mx else "bf16"):
                for tokens in args.tokens:
                    check_prolog(tokens, mx, padded=tokens != 1, norm=tokens != 17, batch=8 if tokens == 32 else None)
    if args.only == "quant":
        check_quant()
    if args.only == "fusion":
        check_fusion()
