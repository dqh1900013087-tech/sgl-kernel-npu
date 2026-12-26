"""Compare A5 packed BF16 paths on the same inputs, separately from JIT and weight conversion.

Use with the packed_bf16 vendor profile and TileLang-Ascend installed. The optional
CANN baseline is for this experiment only. Measurements are NPU event times per
call in a warmed ACL graph; --eager includes possible host dispatch gaps.
"""
import argparse
import json
import math
import statistics
import time

import tilelang_bench_inputs as inputs
import tilelang_fia_cases as fia
import torch
import torch_npu
from sgl_kernel_npu.operators.attention import fused_infer_attention_score_out


def case(op, size):
    if op == "kv":
        args, pages = inputs.make_case(int(size), 1, inputs.PAGE)
        a, b = (inputs.make_cache(pages, inputs.PAGE, True) for _ in range(2))

        def call(buf, impl):
            return inputs.kv_rmsnorm_rope_cache(
                *args, *buf, cache_mode="PA_BNSD", is_output_kv=False, impl=impl
            )[1]

        return lambda: call(a, "ops-transformer"), lambda: call(b, "tilelang"), "cache", 0.0
    if op == "fia":
        if size.startswith("b"):
            batch, length = map(int, size[1:].split("x"))
            fia.CASES[size] = (16, [length] * batch)
        x = fia.make_inputs(size)
        q, qr = x.q.npu(), x.qr.npu()
        key = torch.cat([x.k, x.kr], -1).npu()
        table = x.table.npu()
        # Stage mixed lengths before graph capture, never during replay.
        lengths = torch.tensor(x.lengths, dtype=torch.int32, device=q.device)
        a, b = torch.empty_like(q), torch.empty_like(q)
        lse = q.new_empty(0, dtype=torch.float32)
        kwargs = dict(
            query_rope=qr, key_rope=None, num_heads=q.shape[2], num_key_value_heads=1,
            input_layout="BSND", scale=fia.SCALE, block_table=table, block_size=fia.PAGE,
            sparse_mode=0, antiquant_mode=0, softmax_lse_flag=False,
        )

        def call(out, impl):
            fused_infer_attention_score_out(
                q, key, key, out=[out, lse], impl=impl, **kwargs,
                actual_seq_lengths_kv=lengths if impl == "tilelang" else x.lengths,
            )
            return out

        return lambda: call(a, "ops-transformer"), lambda: call(b, "tilelang"), "attention", 0.0
    from sgl_kernel_npu.implementation.tilelang.attention.mla_prolog_v3 import prepare_weights

    a = inputs.pack_inputs(inputs.make_inputs(int(size), mxfp8=op == "mx"))
    torch.npu.synchronize()
    start = time.perf_counter()
    b = prepare_weights(a)
    torch.npu.synchronize()
    setup = (time.perf_counter() - start) * 1000
    b["kv_cache"] = a["kv_cache"].clone()

    def call(params, impl):
        o = inputs.mla_prolog_v3(**params, impl=impl)
        return (*o, params["kv_cache"])

    return (lambda: call(a, "ops-transformer"), lambda: call(b, "tilelang"),
            "query,qr,dequant,norm,scale,cache", setup)


def compare(a, b, names):
    if torch.is_tensor(a):
        a, b = [a], [b]
    assert len(a) == len(b) == len(names.split(","))
    stats = {}
    for name, x, y in zip(names.split(","), a, b):
        assert x.shape == y.shape and x.dtype == y.dtype
        if x.numel() == 0:
            continue
        xx, yy = x.cpu().float(), y.cpu().float()
        if name == "cache":
            if not torch.equal(xx == -37, yy == -37) or not torch.equal(xx == -73, yy == -73):
                raise AssertionError("cache slot guard mismatch")
            mask = (xx != -37) & (xx != -73)
            xx, yy = xx[mask], yy[mask]
        assert xx.numel() > 0 and torch.isfinite(xx).all() and torch.isfinite(yy).all()
        err = xx - yy
        stats[name] = {
            "max_abs": err.abs().max().item(),
            "rel_l2": (err.norm() / xx.norm().clamp_min(1e-12)).item(),
            "equal": (err == 0).float().mean().item(),
        }
    return stats


def capture(fn, count):
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(count):
            result = fn()
    # Keep outputs alive for post-capture validation.
    return graph, result


def measure(fn, reps, count):
    start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(reps):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / (reps * count)


def bench(op, size, args):
    a, b, names, setup = case(op, size)
    print("init", op, size, flush=True)
    a0, b0 = a(), b()
    torch.npu.synchronize()
    stats = compare(a0, b0, names)
    print("accuracy", json.dumps(stats), flush=True)
    if any(val["rel_l2"] > 0.02 for val in stats.values()):
        raise AssertionError("relative L2 above 2% diagnostic threshold; no timings recorded")
    for _ in range(4):
        a()
        b()
    torch.npu.synchronize()
    count = 1 if args.eager else args.unroll
    ga_stats = None
    if not args.eager:
        ga, ao = capture(a, count)
        gb, bo = capture(b, count)
        a, b = ga.replay, gb.replay
        a()
        b()
        torch.npu.synchronize()
        ga_stats = compare(ao, bo, names)
        if any(val["rel_l2"] > 0.02 for val in ga_stats.values()):
            raise AssertionError(f"graph mismatch: {ga_stats}")
    for _ in range(4):
        a()
        b()
    torch.npu.synchronize()
    seq = [[], []]
    for i in range(args.rounds):
        for j in (i % 2, 1 - i % 2):
            seq[j].append(measure((a, b)[j], args.reps, count))
    old, tl = map(statistics.median, seq)
    assert old > 0 and tl > 0 and math.isfinite(old + tl)
    result = dict(op=op, size=size, mode="eager" if args.eager else "aclgraph", count=count,
                  reps=args.reps, rounds=args.rounds, weights_ms=setup, accuracy=stats, graph_accuracy=ga_stats,
                  vendor_us=old, tilelang_us=tl, delta_pct=(tl/old - 1)*100,
                  vendor_samples=seq[0], tilelang_samples=seq[1])
    print("RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("op", choices=["kv", "fia", "mla", "mx"])
    parser.add_argument("sizes", nargs="+")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--unroll", type=int, default=8)
    parser.add_argument("--eager", action="store_true")
    opts = parser.parse_args()
    torch.npu.set_device(opts.device)
    print("device",torch.npu.get_device_name(),torch.npu.mem_get_info(),flush=True)
    with torch.inference_mode(), torch.npu.stream(torch.npu.Stream()):
        for size in opts.sizes:
            bench(opts.op, size, opts)
