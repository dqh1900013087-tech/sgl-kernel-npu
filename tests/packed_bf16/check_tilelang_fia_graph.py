"""Check packed BF16 MLA with NaN padding and changing lengths on graph replay."""

import argparse
import random
from importlib import import_module

import torch
import torch_npu  # noqa: F401

fm = import_module("sgl_kernel_npu.implementation.tilelang.attention.fused_infer_attention_score")
PAGE, D, K, SCALE = 128, 512, 576, 192**-0.5
# The number of physical pages, input addresses, ranks and shape are fixed
# within a case. The page mappings and live lengths change between replays.
CASES = {
    "wide64": (64, 4, 33, [[4096] * 4, [4097, 819, 33, 1], [1] * 4]),
    "wide32": (32, 3, 17, [[2048] * 4, [1, 128, 385, 2049], [1] * 4]),
    "empty_splits": (16, 3, 32, [[1, 127, 4095, 4096] * 4, [1] * 16, [4096] * 16]),
    "suffix": (16, 4, 16, [[2048] * 29, [769] * 28 + [1], [1] * 28 + [2047]]),
    "wrap": (16, 3, 7, [[769] * 28, [895] * 28, [896] * 28]),
    "heads64": (64, 4, 9, [[1024] * 4, [1, 127, 129, 1025]]),
    "one": (16, 3, 1, [[128, 128], [1, 127], [65, 64]]),
    "ragged": (16, 4, 5, [[1, 128, 129, 513], [640] * 4, [257, 31, 385, 511]]),
    "heads32": (32, 3, 5, [[17, 127, 256, 384, 639], [129] * 5, [385, 1, 32, 513, 257]]),
    "long": (16, 3, 33, [[4097], [4224], [1], [2047]]),
    # Enough 16-head groups to force multi-page work without split-KV on 28 AICs.
    "multi": (
        16,
        3,
        5,
        [[640] * 28, [1, 17, 127, 128, 129, 256, 257, 384, 385, 511, 512, 513, 639, 640] * 2],
    ),
    "multi32": (
        32,
        4,
        5,
        [[513] * 14, [15, 16, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 512, 640]],
    ),
}


def host_inputs(heads, rank, width, lengths, seed):
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    b = len(lengths)
    npages = b * width + 3

    def rand(*shape):
        return torch.randn(shape, generator=g).bfloat16()

    q = rand(b, 1, heads, D)
    qr = rand(b, 1, heads, K - D)
    # Page 1 is always poison. All table entries are legal page IDs, including
    # unused logical pages. A mistaken read or an unmasked 0 * NaN must fail.
    ids = [i for i in range(npages) if i != 1]
    rng.shuffle(ids)
    table = torch.full((b, width), 1, dtype=torch.int32)
    cache = torch.full((npages, PAGE, K), float("nan"), dtype=torch.bfloat16)
    result = []
    for row, n in enumerate(lengths):
        assert 0 < n <= PAGE * width
        values = rand(n, K)
        for j, chunk in enumerate(values.split(PAGE)):
            physical = ids.pop()
            table[row, j] = physical
            cache[physical, : len(chunk)] = chunk
        # Independent CPU oracle using the original logical token sequence.
        v = values[:, :D].float()
        logits = q[row, 0].float() @ v.T + qr[row, 0].float() @ values[:, D:].float().T
        result.append(torch.softmax(logits * SCALE, dim=-1) @ v)
    if rank == 4:
        cache = cache.unsqueeze(1)
    return (q, qr, cache, table, torch.tensor(lengths, dtype=torch.int32)), torch.stack(result)[
        :, None
    ]


def invoke(data, lens, out=None, key=None, value=None):
    q, qr, cache, table, _ = data
    key = cache if key is None else key
    return fm.fused_infer_attention_score(
        q,
        key,
        key if value is None else value,
        query_rope=qr,
        block_table=table,
        actual_seq_lengths_kv=lens,
        num_heads=q.shape[2],
        num_key_value_heads=1,
        block_size=PAGE,
        input_layout="BSND",
        scale=SCALE,
        out=out,
    )


def check(result, expected, label, out=None, eager=None):
    y, lse = result
    if y.dtype != torch.bfloat16 or y.shape != expected.shape or y.device.type != "npu":
        raise AssertionError(f"{label} unexpected output {y.shape}/{y.dtype}/{y.device}")
    if lse.numel() or lse.dtype != torch.float32:
        raise AssertionError(f"{label} expected empty FP32 LSE")
    if out is not None and y.data_ptr() != out[0].data_ptr():
        raise AssertionError(f"{label} did not honor preallocated out")
    actual = y.cpu().float()
    if not torch.isfinite(actual).all():
        raise AssertionError(
            f"{label} nonfinite output at {torch.nonzero(~torch.isfinite(actual))[0].tolist()}"
        )
    try:
        torch.testing.assert_close(actual, expected, atol=0.02, rtol=0.02)
        if eager is not None:
            torch.testing.assert_close(actual, eager, atol=0, rtol=0)
    except AssertionError as e:
        raise AssertionError(f"{label}\n{e}") from e
    print(f"PASS {label} max_abs={(actual - expected).abs().max().item():.6g}", flush=True)
    return actual


def reject_invalid(data):
    cache = data[2]
    # Use only legal page IDs and overallocate malformed rows. Never send a
    # deliberately out-of-range device index or a short buffer to the NPU.
    for label, kwargs in (
        ("nonalias", dict(value=cache.clone())),
        ("wrong-width", dict(key=cache.new_empty((*cache.shape[:-1], K + 16)))),
        ("strided", dict(key=cache.new_empty((*cache.shape[:-1], K + 16))[..., :K])),
    ):
        try:
            invoke(data, data[-1], **kwargs)
        except (ValueError, NotImplementedError):
            print("PASS invalid/" + label, flush=True)
        else:
            raise AssertionError("Malformed cache accepted: " + label)


def run(name, args):
    heads, rank, width, trials = CASES[name]
    print(f"CASE {name} B={len(trials[0])} H={heads} rank={rank} pages={width}", flush=True)
    graph = None
    for i in list(range(len(trials))) + ([0] if not args.eager_only else []):
        lengths = trials[i]
        host, ref = host_inputs(heads, rank, width, lengths, 8711 + heads * 10 + i)
        if i == 0 and graph is None:
            data = tuple(t.npu() for t in host)
            out = [torch.empty_like(data[0]), data[0].new_empty(0, dtype=torch.float32)]
            if name == "one":
                reject_invalid(data)
        else:
            for dst, src in zip(data, host):
                dst.copy_(src)
        del host
        label = f"{name}/{i}"
        check(invoke(data, lengths), ref, label + "/list")
        out[0].fill_(float("nan"))
        eager = check(invoke(data, data[-1], out), ref, label + "/tensor", out)
        if args.eager_only:
            continue
        if graph is None:
            for _ in range(3):
                invoke(data, data[-1], out)
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                captured = invoke(data, data[-1], out)
        # Poison the existing destination so stale or missing writes fail
        # even when the eager path just produced the right answer.
        out[0].fill_(float("nan"))
        graph.replay()
        torch.npu.synchronize()
        check(captured, ref, label + "/replay", out, eager)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--case", nargs="+", choices=CASES, default=list(CASES))
    p.add_argument("--eager-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.npu.set_device(args.device)
    print(f"FIA_TEST={fm.__name__} device={args.device}", flush=True)
    with torch.inference_mode(), torch.npu.stream(torch.npu.Stream()):
        for name in args.case:
            run(name, args)
    print("ALL PASS", flush=True)
