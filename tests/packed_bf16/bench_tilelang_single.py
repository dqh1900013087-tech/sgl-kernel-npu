"""Compare MXFP8 Prolog on Ascend 950. Run from the repo or put tests/packed_bf16 on PYTHONPATH."""

import argparse
import json
import statistics

import bench_tilelang as bench
import tilelang_bench_inputs as inputs
import torch
from sgl_kernel_npu.implementation.tilelang.attention.mla_prolog_v3 import prepare_weights

TAGS = ("asc", "five", "single")
FIELDS = "query,qr,dequant,norm,scale,kv"


def change_inputs(a, trial):
    """Update the graph's existing pointers, including nonuniform E8M0 scales."""
    g = torch.Generator().manual_seed(400 + trial)
    x, scale = a["token_x"], a["dequant_scale_x"]
    new_x = torch.randn(x.shape, generator=g).to(x.dtype)
    x.view(torch.uint8).copy_(new_x.view(torch.uint8))
    scale.view(torch.uint8).copy_(torch.randint(126, 129, scale.shape, generator=g, dtype=torch.uint8))
    phase = torch.randn((len(x), 32), generator=g).repeat(1, 2)
    a["rope_sin"].copy_(phase.sin().bfloat16())
    a["rope_cos"].copy_(phase.cos().bfloat16())
    slots = torch.randperm(a["kv_cache"].numel() // 576, generator=g)[:len(x)]
    if trial % 2 and len(x) > 1:
        slots[-1] = -1
    a["cache_index"].copy_(slots)


def snapshot(out, slots):
    # Validate the slot mask separately. A valid BF16 channel may itself equal -37.
    cache = out[-1].cpu().view(-1, 576)
    valid = slots[slots >= 0]
    untouched = torch.ones(len(cache), dtype=torch.bool)
    untouched[valid] = False
    assert (cache[untouched] == inputs.PROLOG_FILL).all(), "wrote outside selected slots"
    kv = cache[valid]
    for part in (kv[:, :512], kv[:, 512:]):
        assert (part != inputs.PROLOG_FILL).any(1).all(), "missing cache row or field"
    return (*[t.cpu() for t in out[:-1]], kv)


def compare(ref, got, tol):
    stats = bench.compare(ref, got, FIELDS)
    if any(d["rel_l2"] > tol for d in stats.values()):
        raise AssertionError(f"relative L2 above {tol}: {stats}")
    return dict(rel_l2=max(d["rel_l2"] for d in stats.values()),
                equal=min(d["equal"] for d in stats.values()), by_field=stats)


def run(n, args):
    print("START", n, flush=True)
    if not 1 <= n <= 64:
        raise ValueError("tilelang_single supports 1-64 rows")
    raw = inputs.pack_inputs(inputs.make_inputs(n, mxfp8=True))
    if args.vary_weight_scales:
        g = torch.Generator().manual_seed(964)
        for name in ("dequant_scale_w_dq", "dequant_scale_w_dkv_kr", "dequant_scale_w_uq_qr"):
            data = raw[name].view(torch.uint8)
            jitter = torch.randint(-1, 2, data.shape, generator=g, dtype=torch.int16)
            data.copy_((data.cpu().short() + jitter).byte())

    if args.native_nz:
        tags = ("asc", "native_nz")
        impls = ("ops-transformer", "tilelang_single")
        params = [raw, dict(raw, kv_cache=raw["kv_cache"].clone())]
    else:
        tags = TAGS
        impls = ("ops-transformer", "tilelang", "tilelang_single")
        prepared = prepare_weights(raw)
        params = [raw] + [dict(prepared, kv_cache=raw["kv_cache"].clone()) for _ in range(2)]

    # AscendC requires INT64 slots here. Keep its contract and test the
    # TileLang INT32 specialization with identical slot values outside timing.
    if args.int32:
        for a in params[1:]:
            a["cache_index"] = raw["cache_index"].int()

    def call(i):
        a = params[i]
        result = inputs.mla_prolog_v3(**a, impl=impls[i])
        return (*result, a["kv_cache"])

    calls = [lambda i=i: call(i) for i in range(len(tags))]

    def check(tag, captured=None, ref=None):
        if args.int32:
            for a in params[1:]:
                a["cache_index"].copy_(raw["cache_index"])
        slots = raw["cache_index"].cpu()
        outputs = []
        for i, fn in enumerate(calls):
            params[i]["kv_cache"].fill_(inputs.PROLOG_FILL)
            if captured is None:
                out = fn()
            else:
                graph, out = captured[i]
                graph.replay()
            torch.npu.synchronize()
            outputs.append(snapshot(out, slots))
        stats = {name: compare(outputs[0], out, 0.02) for name, out in zip(tags[1:], outputs[1:])}
        if not args.native_nz:
            stats["single_vs_five"] = compare(outputs[1], outputs[2], 0.01)
        if ref is not None:
            for old, replayed in zip(ref, outputs):
                compare(old, replayed, 0.0)
        print("PASS", n, tag, json.dumps(stats), flush=True)
        return outputs

    original = {key: raw[key].view(torch.uint8).clone() for key in
                ("token_x", "dequant_scale_x", "rope_sin", "rope_cos", "cache_index")}
    baseline = check("eager-0")
    captured = None
    if not args.eager_only:
        for fn in calls:
            for _ in range(3):
                fn()
        torch.npu.synchronize()
        # A repeated graph could hide stale state from the previous invocation.
        captured = [bench.capture(fn, 1) for fn in calls]
        check("replay-0", captured, baseline)
    for trial in range(1, args.cases):
        change_inputs(raw, trial)
        ref = check(f"eager-{trial}")
        if captured:
            check(f"replay-{trial}", captured, ref)
        del ref
    if args.check_only or args.eager_only or not args.rounds:
        return

    for key, value in original.items():
        raw[key].view(torch.uint8).copy_(value)
    if args.unroll != 1:
        del captured
        captured = [bench.capture(fn, args.unroll) for fn in calls]
    check("before-timing", captured, baseline)
    for _ in range(4):
        for graph, _out in captured:
            graph.replay()
    torch.npu.synchronize()
    samples = {key: [] for key in tags}
    for r in range(args.rounds):
        for j in range(len(tags)):
            i = (r + j) % len(tags)
            us = bench.measure(captured[i][0].replay, args.reps, args.unroll)
            assert 0 < us < float("inf"), us
            samples[tags[i]].append(us)
    check("after-timing", captured, baseline)
    med = {tag: statistics.median(seq) for tag, seq in samples.items()}
    print("RESULT", json.dumps(dict(tokens=n, median_us=med, samples_us=samples,
          rounds=args.rounds, reps=args.reps, unroll=args.unroll)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("sizes", nargs="*", type=int)
    p.add_argument("--tokens", nargs="+", type=int)
    p.add_argument("--native-nz", action="store_true",
                   help="pass the original NZ projection weights and dense Wuk to both kernels")
    p.add_argument("--vary-weight-scales", action="store_true",
                   help="randomize E8M0 per-group exponents in all three projection weights")
    p.add_argument("--int32", action="store_true", help="use INT32 slots on TileLang only")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--check-only", action="store_true", help="eager and single-replay checks without timing")
    p.add_argument("--eager-only", action="store_true", help="skip graph capture and timing")
    p.add_argument("--cases", type=int, default=3)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--reps", type=int, default=8)
    p.add_argument("--unroll", type=int, default=8)
    args = p.parse_args()
    sizes = args.sizes + (args.tokens or [])
    if not __debug__ or not sizes or min(*sizes, args.cases, args.reps, args.unroll) < 1 or args.rounds < 0:
        p.error("Use assertions, positive token counts/cases/reps/unroll and nonnegative rounds.")
    torch.npu.set_device(args.device)
    with torch.inference_mode(), torch.npu.stream(torch.npu.Stream()):
        for n in sizes:
            run(n, args)
