"""A5 packed BF16 TileLang FIA checks, plus optional CANN split comparison.

Use --quick for one full-page and one ragged case, or --case NAME --bench
for the median event latency of an already-compiled, hot-cache call.
"""

import argparse
import json
import statistics

import sgl_kernel_npu  # noqa: F401  # Set vendor paths before loading TorchNPU.
import tilelang_fia_cases as ref
import torch
from sgl_kernel_npu.operators.attention import fused_infer_attention_score_out


def make_call(x, *, packed, rank4, tensor_lengths):
    q, qr = x.q.npu(), x.qr.npu()
    key = torch.cat((x.k, x.kr), -1) if packed else x.k
    if packed:
        # Padded rows must not affect either QK or PV, even if cache
        # allocation left NaNs in the tail of an active physical page.
        for row, length in enumerate(x.lengths):
            used = length % ref.PAGE
            if used:
                page = x.table[row, length // ref.PAGE].item()
                key[page, used:] = float("nan")

    def to_device(t):
        return (t.unsqueeze(1) if rank4 else t).npu()

    key = to_device(key)
    lengths = (
        torch.tensor(x.lengths, device=q.device, dtype=torch.int32)
        if tensor_lengths
        else x.lengths
    )
    out = torch.empty_like(q)
    args = dict(
        query_rope=qr,
        key_rope=None if packed else to_device(x.kr),
        num_heads=q.shape[2],
        num_key_value_heads=1,
        input_layout="BSND",
        scale=ref.SCALE,
        block_table=x.table.npu(),
        block_size=ref.PAGE,
        actual_seq_lengths_kv=lengths,
        sparse_mode=0,
        antiquant_mode=0,
        softmax_lse_flag=False,
        out=[out, q.new_empty(0, dtype=torch.float32)],
        impl="tilelang" if packed else "ops-transformer",
    )

    def run():
        fused_infer_attention_score_out(q, key, key, **args)
        return out

    return run


def time_call(fn, iters):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


def check_case(name, rank4, bench, rounds, iters):
    x = ref.make_inputs(name)
    expected = ref.golden(x)
    runs = {"tilelang": make_call(x, packed=True, rank4=rank4, tensor_lengths=False)}
    if bench:
        runs["cann_split"] = make_call(
            x, packed=False, rank4=rank4, tensor_lengths=False
        )
    device_lens = make_call(x, packed=True, rank4=rank4, tensor_lengths=True)
    result = dict(
        case=name, rank=4 if rank4 else 3, batch=len(x.lengths), heads=x.q.shape[2]
    )
    for label, f in {**runs, "device_lengths": device_lens}.items():
        actual = f().cpu().float()
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
        result[label + "_max_abs"] = (actual - expected).abs().max().item()

    if bench:
        for f in runs.values():
            for _ in range(10):
                f()
        torch.npu.synchronize()
        samples = {name: [] for name in runs}
        for r in range(rounds):
            for label in list(runs) if r % 2 == 0 else list(reversed(runs)):
                samples[label].append(time_call(runs[label], iters))
        result.update(rounds=rounds, iters=iters, event_us=samples)
        for label, times in samples.items():
            result[label + "_median_us"] = statistics.median(times)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--case", choices=ref.CASES)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--rank4", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--iters", type=int, default=30)
    args = parser.parse_args()
    if args.rounds < 1 or args.iters < 1:
        parser.error("rounds and iters must be positive")
    torch.npu.set_device(args.device)
    cases = ("kv512", "mixed_tail") if args.quick else ref.CASES
    for name in [args.case] if args.case else cases:
        check_case(name, args.rank4, args.bench, args.rounds, args.iters)
