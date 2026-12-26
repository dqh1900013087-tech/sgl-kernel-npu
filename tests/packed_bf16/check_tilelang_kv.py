"""Check the TileLang PA writer with a CPU reference and padded pages on Ascend 950."""

import argparse

import sgl_kernel_npu
import torch
import torch_npu

from sgl_kernel_npu.operators.mem_cache import kv_rmsnorm_rope_cache


def check_case(batch, seq, page, index_dtype, broadcast, emit, padded):
    rng = torch.Generator().manual_seed(157)
    count = batch * seq
    pages = 2 + (count + page - 1) // page
    capacity = pages * page
    epsilon = 1e-6

    def rand(*shape):
        return torch.randn(shape, generator=rng, dtype=torch.float32).bfloat16()

    kv = rand(batch, 1, seq, 576)
    gamma = rand(512)
    # Independent halves catch reusing columns 0..31 for both outputs.
    phase = rand(batch, 1, 1 if broadcast else seq, 64).float()
    cos, sin = phase.cos().bfloat16(), phase.sin().bfloat16()
    slots = torch.randperm(capacity, generator=rng, dtype=index_dtype)[:count]
    if count >= 3:
        slots[:2] = torch.tensor([-1, capacity], dtype=index_dtype)

    x = kv[..., :512].float()
    norm = x / (x.square().mean(-1, keepdim=True) + epsilon).sqrt()
    latent = (norm * gamma.float()).bfloat16()
    even, odd = kv[..., 512::2].float(), kv[..., 513::2].float()
    rotated = torch.cat(
        (
            even * cos[..., :32].float() - odd * sin[..., :32].float(),
            odd * cos[..., 32:].float() + even * sin[..., 32:].float(),
        ),
        dim=-1,
    ).bfloat16()
    expected = torch.cat((latent, rotated), dim=-1).view(count, 576)
    backing = torch.full((pages + 2, page + padded, 1, 576), -73.0, dtype=kv.dtype).npu()
    cache = backing[1:-1, :page]
    empty = cache.new_empty(0)
    k_out, ckv_out, rope_out, latent_out = kv_rmsnorm_rope_cache(
        kv.npu(),
        gamma.npu(),
        cos.npu(),
        sin.npu(),
        slots.npu(),
        empty,
        cache,
        epsilon=epsilon,
        cache_mode="PA_BNSD",
        is_output_kv=emit,
        impl="tilelang",
    )
    assert k_out is empty and ckv_out is cache
    valid = (slots >= 0) & (slots < capacity)
    p, r = slots[valid].long() // page + 1, slots[valid].long() % page
    actual = backing.cpu()
    untouched = torch.ones(actual.shape[:2], dtype=torch.bool)
    untouched[p, r] = False
    assert (actual[untouched] == -73).all(), "cache guards or unused slots changed"
    torch.testing.assert_close(
        actual[p, r, 0], expected[valid], atol=1e-5, rtol=0.008
    )
    if emit:
        torch.testing.assert_close(rope_out.cpu(), rotated, atol=1e-5, rtol=0.008)
        torch.testing.assert_close(latent_out.cpu(), latent, atol=1e-5, rtol=0.008)
        dense = torch.cat((latent_out.cpu(), rope_out.cpu()), dim=-1).view(count, 576)
        assert torch.equal(actual[p, r, 0], dense[valid])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    torch_npu.npu.set_device(args.device)
    print(sgl_kernel_npu.__file__, torch.npu.get_device_name(), flush=True)
    for case in [
        (1, 1, 128, torch.int64, False, True, 0),
        (3, 43, 16, torch.int64, True, True, 1),
        (256, 1, 128, torch.int64, False, False, 0),
        (1024, 1, 128, torch.int64, False, True, 1),
        (5, 7, 64, torch.int32, False, False, 1),
        (1, 4097, 256, torch.int32, False, True, 0),
    ]:
        check_case(*case)
        print("PASS", case, flush=True)
