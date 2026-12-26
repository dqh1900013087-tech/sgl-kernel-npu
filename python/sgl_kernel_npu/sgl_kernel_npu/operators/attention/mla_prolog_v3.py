"""TorchNPU MLA prolog with the V3 calling convention."""

import torch_npu

from ..utils.generation import Generation
from ..utils.registry import get_impl_by_name, register_impl, register_operator

_OP_NAME = "attention.mla_prolog_v3"
_native_impl = None


@register_impl(_OP_NAME, "auto")
@register_impl(_OP_NAME, "ops-transformer")
def _torch_npu_impl(*args, **kwargs):
    return torch_npu.npu_mla_prolog_v3(*args, **kwargs)


@register_impl(_OP_NAME, "torch_native")
def _torch_native_impl(*args, **kwargs):
    global _native_impl
    if _native_impl is None:
        from ...implementation.torch_native.attention.mla_prolog_v3 import mla_prolog_v3

        _native_impl = mla_prolog_v3
    return _native_impl(*args, **kwargs)


@register_impl(_OP_NAME, "tilelang", supported_generations={Generation.ARCH35})
def _tilelang_impl(*args, **kwargs):
    if kwargs.get("weight_quant_mode", 0) == 3:
        from ...implementation.tilelang.attention.mla_prolog_v3_mxfp8 import mla_prolog_v3_mxfp8

        return mla_prolog_v3_mxfp8(*args, **kwargs)

    from ...implementation.tilelang.attention.mla_prolog_v3 import mla_prolog_v3

    return mla_prolog_v3(*args, **kwargs)


@register_impl(_OP_NAME, "tilelang_single", supported_generations={Generation.ARCH35})
def _tilelang_single_impl(*args, **kwargs):
    if kwargs.get("weight_quant_mode", 0) != 3:
        raise NotImplementedError("tilelang_single requires MXFP8 projection weights")
    from ...implementation.tilelang.attention.mla_prolog_v3_mxfp8 import mla_prolog_v3_mxfp8

    return mla_prolog_v3_mxfp8(*args, **kwargs, _single_kernel=True)


@register_operator(_OP_NAME)
def mla_prolog_v3(
    token_x,
    weight_dq,
    weight_uq_qr,
    weight_uk,
    weight_dkv_kr,
    rmsnorm_gamma_cq,
    rmsnorm_gamma_ckv,
    rope_sin,
    rope_cos,
    kv_cache,
    kr_cache,
    *,
    impl="auto",
    **kwargs,
):
    """Project and normalize MLA queries and update the supplied caches in place.

    The V3 SDK accepts token activations, Q/KV projection weights, normalization
    weights, rotary tensors, and the latent and rotary caches. cache_index,
    quantization attributes and other optional SDK keywords pass through.
    Returns the five V3 outputs. auto selects ops-transformer. On Ascend 950,
    impl="tilelang" selects packed BF16 paged caches with BF16 or MXFP8
    projection weights (weight_quant_mode=0 or 3). Supply ND weights for
    repeated calls to avoid unpacking NZ projections in the hot path.
    impl="tilelang_single" opts into the 28-Cube MXFP8 decode specialization
    with 16 local heads and 1-64 token rows. It requires prepacked weights.
    """
    return get_impl_by_name(_OP_NAME, impl)(
        token_x,
        weight_dq,
        weight_uq_qr,
        weight_uk,
        weight_dkv_kr,
        rmsnorm_gamma_cq,
        rmsnorm_gamma_ckv,
        rope_sin,
        rope_cos,
        kv_cache,
        kr_cache,
        **kwargs,
    )
