"""Compare packed BF16 Prolog with the CANN V3 split-cache implementation."""

import pytest

torch = pytest.importorskip("torch")
torch_npu = pytest.importorskip("torch_npu")


@pytest.fixture(scope="module", autouse=True)
def _nz_weights():
    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT")
    torch_npu.npu.set_option({"ALLOW_INTERNAL_FORMAT": "enable"})
    try:
        yield
    finally:
        if previous:
            torch_npu.npu.set_option({"ALLOW_INTERNAL_FORMAT": previous.decode()})


def _inputs(hidden, rank, dim, heads, tokens):
    rng = torch.Generator(device="cpu").manual_seed(111 + tokens)

    def rand(*shape, scale=1.0):
        values = torch.randn(shape, generator=rng, device="cpu")
        return (values * scale).bfloat16().npu()

    def nz(k, n):
        return torch_npu.npu_format_cast(rand(k, n, scale=k**-0.5), 29)

    phase = (17 + 3 * torch.arange(tokens, dtype=torch.float32, device="cpu"))[:, None]
    frequencies = 10000.0 ** (-torch.arange(0, 64, 2, device="cpu") / 64)
    phase = (phase * frequencies).repeat(1, 2)
    return dict(
        token_x=rand(tokens, hidden),
        weight_dq=nz(hidden, rank),
        weight_uq_qr=nz(rank, heads * (dim + 64)),
        weight_uk=rand(heads, dim, 512, scale=dim**-0.5),
        weight_dkv_kr=nz(hidden, 576),
        rmsnorm_gamma_cq=1 + rand(rank, scale=0.05),
        rmsnorm_gamma_ckv=1 + rand(512, scale=0.05),
        rope_sin=phase.sin().bfloat16().npu(),
        rope_cos=phase.cos().bfloat16().npu(),
    )


@pytest.mark.parametrize(
    "hidden,rank,dim,heads,tokens,batch,pad",
    [
        (6144, 2048, 192, 4, 1, 0, 0),
        (6144, 2048, 192, 4, 32, 0, 0),
        (6144, 2048, 192, 8, 33, 0, 1),
        (6144, 2048, 192, 4, 65, 0, 1),
        (6144, 2048, 192, 16, 97, 0, 0),
        (7168, 1536, 128, 16, 31, 0, 0),
        (7168, 1536, 128, 8, 129, 3, 1),
    ],
)
def test_packed_mla_prolog(hidden, rank, dim, heads, tokens, batch, pad):
    from sgl_kernel_npu.operators.attention import packed_mla_prolog

    kwargs = _inputs(hidden, rank, dim, heads, tokens)
    page, pages = 128, 4
    positions = torch.arange(tokens, dtype=torch.int64, device="cpu")
    slots = (127 + positions * 131) % (pages * page)
    if pad:
        slots[-2] = -1
    kwargs["cache_index"] = slots.npu()
    if tokens == 97:
        kwargs.update(qc_qr_scale=0.75, kc_scale=1.25, rmsnorm_epsilon_cq=1e-6)
    if batch:
        for k in ("token_x", "rope_sin", "rope_cos", "cache_index"):
            kwargs[k] = kwargs[k].unflatten(0, (batch, tokens // batch))

    def cache(width, extra=0):
        return torch.full(
            (pages, page + extra, 1, width), -7.0, dtype=torch.bfloat16, device="npu"
        )

    kv, kr, storage = cache(512), cache(64), cache(576, pad)
    expected = torch_npu.npu_mla_prolog_v3(
        **kwargs,
        kv_cache=kv,
        kr_cache=kr,
        cache_mode="PA_BSND",
        query_norm_flag=True,
    )
    actual = packed_mla_prolog(**kwargs, kv_cache=storage[:, :page])
    assert actual[3] is None
    for a, b in zip(actual[:3], (expected[0], expected[1], expected[3])):
        torch.testing.assert_close(a.cpu(), b.cpu(), atol=0, rtol=0)
    merged = torch.cat((kv.cpu(), kr.cpu()), dim=-1)
    torch.testing.assert_close(storage[:, :page].cpu(), merged, atol=0, rtol=0)
    if pad:
        assert torch.all(storage[:, page:].cpu() == -7.0)


def test_packed_mla_prolog_graph():
    """Replay with new slots, a padded page stride and both kinds of invalid slot."""
    from sgl_kernel_npu.operators.attention import packed_mla_prolog

    args = _inputs(6144, 2048, 192, 4, 4)
    slots = torch.arange(4, dtype=torch.int64, device="npu")
    storage = torch.full((3, 65, 1, 576), -7.0, dtype=torch.bfloat16, device="npu")
    cache = storage[:, :64]

    def run():
        return packed_mla_prolog(
            **args, kv_cache=cache, cache_index=slots, impl="ascendc"
        )

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        for _ in range(3):
            run()
    torch.npu.current_stream().wait_stream(stream)
    first = storage[0, :4].cpu()
    assert torch.all((first != -7).any(dim=-1))
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph, stream=stream):
        outputs = run()
    storage.fill_(-7)
    slots.copy_(torch.tensor([63, -1, 192, 64], dtype=torch.int64, device="npu"))
    graph.replay()
    assert outputs[0].shape == (4, 4, 512)
    expected = torch.full(storage.shape, -7.0, dtype=torch.bfloat16, device="cpu")
    expected[0, 63], expected[1, 0] = first[0], first[3]
    torch.testing.assert_close(storage.cpu(), expected, atol=0, rtol=0)
