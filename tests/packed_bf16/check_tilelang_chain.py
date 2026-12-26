"""Exercise the same KV storage across prefill, prolog and graph-replayed decode."""

import argparse

import tilelang_bench_inputs as cases
import torch
from sgl_kernel_npu.implementation.tilelang.attention.mla_prolog_v3 import prepare_weights
from sgl_kernel_npu.operators.attention import fused_infer_attention_score_out


def check(mx):
    # Two requests share a physical pool, with four non-monotonic page IDs.
    table = torch.tensor([[2, 0], [1, 3]], dtype=torch.int32)
    lengths = [129, 255]
    slots = [
        [int(table[b, i // 128]) * 128 + (i % 128) for i in range(n)]
        for b, n in enumerate(lengths)
    ]
    prefix = [i for seq in slots for i in seq[:-1]]
    tail = [seq[-1] for seq in slots]
    args, _ = cases.make_case(len(prefix), 1, 128)
    empty, cache = cases.make_cache(4, 128, True)
    cases.kv_rmsnorm_rope_cache(
        *args[:-1], torch.tensor(prefix, device="npu"), empty, cache,
        cache_mode="PA_BNSD", impl="tilelang",
    )
    inputs = prepare_weights(cases.make_inputs(2, mxfp8=mx))
    inputs.update(
        kv_cache=cache, kr_cache=empty, ckvkr_repo_mode=1, query_norm_flag=False,
        cache_index=torch.tensor(tail, device="npu"),
    )
    query, qr, *_ = cases.mla_prolog_v3(**inputs, impl="tilelang")
    page_table = table.npu()
    lens = torch.tensor(lengths, device="npu", dtype=torch.int32)
    query, qr = query[:, None], qr[:, None]
    key = cache.squeeze(2)
    out = torch.empty_like(query)
    lse = out.new_empty(0, dtype=torch.float32)
    scale = (query.shape[-1] + qr.shape[-1]) ** -0.5

    def decode():
        fused_infer_attention_score_out(
            query, key, key, out=[out, lse], query_rope=qr, block_table=page_table,
            actual_seq_lengths_kv=lens, num_heads=query.size(2), num_key_value_heads=1,
            input_layout="BSND", block_size=128, scale=scale, impl="tilelang",
        )

    decode()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        decode()
    q = torch.cat([query, qr], -1).cpu().float()[:, 0]
    pool = cache.cpu().float().view(-1, 576)
    assert torch.all(pool[tail] != cases.KV_FILL)
    for ns in (lengths, [64, 127], [128, 1]):
        lens.copy_(torch.tensor(ns, dtype=torch.int32))
        graph.replay()
        actual = out.cpu().float()[:, 0]
        for row, n in enumerate(ns):
            k = pool[slots[row][:n]]
            score = (q[row] @ k.t()) * scale
            ref = torch.softmax(score, -1) @ k[:, :512]
            torch.testing.assert_close(actual[row], ref, atol=0.02, rtol=0.02)
        print(f"PASS KV -> Prolog -> FIA graph replay MX={mx} lengths={ns}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch.npu.set_device(args.device)
    with torch.inference_mode(), torch.npu.stream(torch.npu.Stream()):
        check(False)
        check(True)
