# Packed BF16 MLA on Ascend 950

These opt-in implementations run through TileLang-Ascend. They do not load the
three patched ops-transformer operators. They still use the Ascend driver,
CANN compiler and runtime, a compatible PyTorch and torch_npu, and the
sgl-kernel-npu Python package. The A5 tests used TileLang 0.1.16.

Install the regular package in the target environment and use the repository's
`bash scripts/install_tilelang.sh 0.1.16` if TileLang is missing. The first
call JIT-compiles kernels. Warm up every shape and option family before
ACL graph capture. Select `impl="tilelang"` explicitly. The default backend
is unchanged. These functions cover the packed path only.

| Operator | Inputs and behavior |
|---|---|
| `kv_rmsnorm_rope_cache` | BF16 `[B,1,S,576]`, `cache_mode="PA_BNSD"`, empty k_cache, ckv_cache `[P,L,1,576]`. Writes one row per valid index. Optional dense outputs are valid only with is_output_kv. |
| `mla_prolog_v3` | `cache_mode="PA_BSND"`, `ckvkr_repo_mode=1`, empty kr_cache, kv_cache `[P,L,1,576]`. BF16 or MXFP8 projections (weight_quant_mode 0 or 3). Q outputs and KV storage are BF16. |
| `fused_infer_attention_score` and its `.out` wrapper | BSND decode, `Q[B,1,H,512]` and separate Q-RoPE with 64 channels, H a multiple of 16, one KV head, 128-token pages, no mask or LSE. Key and value alias the same contiguous `[P,128,576]` or `[P,1,128,576]` tensor. Output is 512 wide. |

The caller must provide unique valid write slots, correctly sized caches,
valid physical page IDs and lengths within the page table. Cache writes
allow whole-row padding between pages. For FIA use a contiguous cache and
a contiguous int32 device tensor of lengths for graph replay. A Python list
of mixed lengths allocates a device tensor and is for eager use only.
Use `cache.squeeze(2)` to pass a contiguous write cache to FIA.

## Prolog weights

```python
from sgl_kernel_npu.implementation.tilelang.attention.mla_prolog_v3 import prepare_weights
from sgl_kernel_npu.operators.attention import mla_prolog_v3

# Do this once per layer at model load, before graph capture.
static_weights = prepare_weights(projection_weights)
outputs = mla_prolog_v3(**static_weights, **runtime_inputs, impl="tilelang")
```

The weight dictionary contains weight_dq, weight_uq_qr, weight_dkv_kr and
weight_uk. Include weight_quant_mode=3 for MXFP8. Keep E8M0 scales separate
with one byte per group of 32 along K. Preparation changes the physical
layout while keeping the logical shapes. It can temporarily duplicate
weights. Raw NZ weights require format casts on the hot path.

## Checks on one visible device

```bash
cd tests/packed_bf16
python3 check_tilelang_kv.py
python3 check_tilelang_fia.py --rank4
python3 check_tilelang_prolog.py --tokens 1 17 31 32 33 49 64 65 128 129
python3 check_tilelang_prolog.py --only fusion
python3 check_tilelang_prolog.py --only quant
python3 check_tilelang_chain.py
```

The optional quant check compares against stock npu_dynamic_mx_quant.
The other correctness checks do not require the customized operators.
The chain check writes prefill and decode tokens to one paged cache and
changes device lengths between graph replays.

## Timing against the patched AscendC baseline

Only the comparative benchmark requires the previous packed_bf16 vendor
profile to be available alongside the new Python sources. A stock FIA
package may reject packed inputs. Run from the same test directory.

```bash
python3 bench_tilelang.py kv 1 32 128 1024 4096 4097 16384 --rounds 13
python3 bench_tilelang.py mla 1 16 17 32 33 64 65 128 129 --rounds 13
python3 bench_tilelang.py mx 1 16 17 32 33 64 65 128 129 --rounds 13
python3 bench_tilelang.py fia kv512 b1x4096 b16x4096 b64x1024 mixed_tail --rounds 13
```

The benchmark alternates backend order. It reports the median NPU event
time per call for an eight-call graph replayed ten times per round, plus
all samples and eager and replay accuracy. It excludes JIT, input
generation, one-time weight preparation and graph capture. These repeated
inputs characterize a warmed cache. Results do not measure model throughput.

## Single-launch MXFP8 Prolog on Ascend 950

Select `impl="tilelang_single"` with `weight_quant_mode=3` after preparing
the weights once with `prepare_weights`. This opt-in path requires 28 AICs,
56 AIVs, 1 to 64 tokens, hidden size 6144, query rank 2048, 16 local
heads with 192 NoPE and 64 RoPE channels, and packed BF16 paged KV.
Use distinct slots for valid tokens. All 16 heads of one token are
processed by the same Vector worker in the Qc/Qr split and RoPE stage.
The normal `auto` and `tilelang` routes keep their existing dispatch.

From this directory, compare the three paths using the packed AscendC
build. The following command uses one timed graph replay per backend
and size, with one call per graph, following warm-up. It also checks
eager and replay outputs and cache writes outside the timed region.

```bash
python3 bench_tilelang_single.py {1..16} 32 64 --cases 1 --rounds 1 --reps 1 --unroll 1
```

Single samples include possible submission gaps and queue delays. Use
the default multi-round settings to estimate steady-state latency.
Use `--check-only --cases 3` for additional inputs with changing scales
and slots. A pass uses relative L2 thresholds. Inspect the per-field
`max_abs` and `equal` values for exact numerical agreement.
