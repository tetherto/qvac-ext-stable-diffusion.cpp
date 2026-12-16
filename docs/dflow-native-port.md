# DFlow 2B v0.7 development component

The native denoiser and text-refiner graph are in
[`src/model/diffusion/dflow.hpp`](../src/model/diffusion/dflow.hpp).
The component targets `data-archetype/dflow_2b` v0.7, model revision
`df87cbeabc1a1e16980614ab74746e4ab1b0e024`. Public model registration and the
complete native text-to-image pipeline remain unfinished.

## Graph contract

The component uses the original `denoiser.*` GGUF tensor names and preserves
stored parameter types, including compressed Q4_K projection weights. Arithmetic
and accumulation use F32 with explicit rounding at the model's BF16 storage
boundaries. Q4_K describes the weight format; temporary dequantization and
floating-point arithmetic remain. The validated CUDA configuration leaves
`GGML_CUDA_CUBLAS_COMPUTE_TYPE` unset.

`prepare_text` evaluates two text-refiner blocks. `forward` evaluates six prefix,
eighteen middle and six suffix blocks, with full or path-drop routing. The caller
supplies adapter output, timestep features, centered adjacent-pair rotary
matrices and attention masks. The component supports batch one. Prompt emphasis,
stochastic three-quarter routing and LoRA integration are not exposed.

GGML dimensions list the contiguous axis first:

| Value | Shape and type |
| --- | --- |
| Latents | F32 `[96, image_tokens]` |
| Prepared text | F32 `[2304, text_tokens]`, including suffix tokens |
| Timestep features | F32 `[256, 1]`, sine before cosine |
| Rotary matrices | F32 `[2, 2, 64, image_tokens + text_tokens]` |
| Base/register attention mask | Optional F16 `[total_tokens, padded_queries]` |
| Suffix attention mask | Same shape; includes base/register and caption bias |
| Velocity | F32 `[96, image_tokens]`, rounded at the head's storage boundary |

Masks are contiguous additive biases: dimension zero addresses keys and dimension
one addresses queries, which may be padded. Prefix and middle blocks use the
base mask. Suffix blocks use the suffix override when present, otherwise the
base mask. A per-key bias must be expanded across queries. Restore graph inputs
before every evaluation because their buffers can be reused after the last read.

## Backend pairing

The standalone engine on `2026-11-01` can consume GGML from
`qvac-fabric/temp-12429` through an existing `ggml` target or
`SD_GGML_SOURCE_DIR`. The existing CMake feature check selects fused RoPE with
`SD_GGML_HAS_ROPE_FLUX`. That path uses strided Q/K/V views; the generic rotary
matrix path remains available. This component does not change the bundled GGML
gitlink or add a new CUDA kernel.

The optional backend pointer enables a supported Q4_K/BF16 activation-storage
projection path. Leaving it null retains the F32 activation interface used for
CUDA validation. Explicit F32 accumulation remains required. K/V use F16 storage
for the existing flash-attention implementation.

## Validation boundary

The standalone component was built from `2026-11-01` at
`7698d9346b5f44e7eefc9f0a5992fe54c109a7d7`, using Fabric GGML from `temp-12429`
at `cf0742e76835824ea3fadf4f6705eb35b43918ef`. Eight real Q4_K fixtures passed
the 2% relative-RMSE gate on CUDA, Metal and Vulkan, with identical repeated
outputs. Maximum relative RMSE was 0.01778305, 0.01699691 and 0.01750033,
respectively. The validated GGUF SHA256 is
`4eb8749c2e434cb8a4d067a34241509107bf732ab4cba6b7eb173d38a0befb6b`.

On 16 December 2026, the external low-memory CUDA harness repeated a 1120x1664,
50-step, seed-7002 render on an RTX 5090 in 52.354 seconds after warmup. It
completed 50 full, 50 path-drop and two refiner calls, retained 120 compressed
Q4_K weight tensors, and reproduced its previous image and latents byte for
byte. Sampled whole-process GPU memory peaked at 3.014 GiB; sampling can miss
brief peaks. Timing includes sampling, native denoising, host staging, finite
checks and VAE decoding; it excludes loading, validation, warmup and PNG saving.

That memory result depends on the external bridge's one-graph cache, sequential
model residency and tiled VAE head. Those policies are not implemented by this
header and are not public engine options. Reference PyTorch CUDA components
still provide text encoding/adapter, sampling/guidance and dinac3 VAE. This is
single-image execution evidence, not broad quality parity or a native pipeline
memory guarantee.

## Integration still required

Remaining work includes the runner/model registry, native text
encoder/tokenizer/adapter, dinac3 VAE, resolution-dependent scheduling, guidance,
public image-generation tests and production memory-policy integration. The
corresponding graph in Fabric is tracked by
[qvac-fabric PR #762](https://github.com/tetherto/qvac-fabric/pull/762).

## Runtime and sampled GPU memory (16 December 2026)

All rows use the same DFlow v0.7 Q4_K artifact (120 compressed projection tensors), perfume prompt, 1120x1664 output, 50 steps and seed 7002. Times are synchronized generation after warmup, including sampling, transfers, denoising and VAE output conversion; initial loading, fixture validation, warmup and PNG saving are excluded. These are individual runs, not repeated benchmark averages.

| Backend / system | Runtime mode | Generation (s) | Sampled peak GPU allocation (GiB) | Text / VAE companions |
| --- | --- | ---: | ---: | --- |
| CUDA / RTX 5090 | Strict rounding, per-route graph cache | 48.414 | 10.1133 | CUDA |
| CUDA / RTX 5090 | Strict rounding, one graph, sequential residency, tiled VAE head | 52.335 | 3.0137 | CUDA |
| Vulkan / Radeon 8060S | Exact BF16 cast fusion, per-route graph cache | 295.717 | 2.9801 | CPU |
| Vulkan / Radeon 8060S | Relaxed rounding, one-graph cache | 256.964 | 2.4003 | CPU |
| Metal / M3 Ultra | Exact BF16 cast fusion, per-route graph cache | 272.539 | 8.8921 | MPS |
| Metal / M3 Ultra | Relaxed rounding, one graph, isolated GPU stages, tiled VAE head | 227.215 | 2.1854 | MPS workers |

The native denoiser and text refiner execute on the named GPU backend. Python reference components still provide text encoding/adapter, sampling/guidance and VAE. CUDA sampling remains on CUDA; Metal/Vulkan experimental sampling runs on CPU. The low-memory policies and relaxed-rounding overlay belong to external development runners, not public engine options in this PR. No full BF16 denoiser or BF16 cuBLAS computation override is substituted.

The strict component fixtures pass the original 0.02 relative-RMSE gate on all three backends. Relaxed Metal and Vulkan modes reach 0.02018934 and 0.02041361 respectively, slightly above that gate; these modes require explicit acceptance of numerical drift. The CUDA low-memory mode preserves baseline denoising latents byte for byte; its tiled VAE changes RGB values slightly (mean absolute pixel error 0.09534 on the 0-255 scale, maximum 3). The Metal tiled VAE comparison reproduced identical float RGB for one retained latent, but the isolated mode changes the sampling device and does not promise identical noise across devices. These checks cover one prompt, not broad quality parity.

GPU peaks span loading, validation, warmup, generation and saving, with a target 0.2-second sample interval (observed CUDA median 0.291 seconds); brief peaks can be missed. CUDA uses per-process NVML accounting, including GGML, CUDA workspaces and PyTorch caches. Vulkan uses process DRM fdinfo VRAM + GTT allocation; its CPU companions are excluded from GPU usage. Metal uses process MTLDevice.currentAllocatedSize, including caches; the isolated mode also accounts for sequential worker allocations. These counters and companion placements differ, so compare modes within each system rather than treating absolute totals as equivalent. GPU allocations overlap host RSS on unified-memory systems and must not be added to RSS.

## Exact Metal and Vulkan kernel fusion

The Fabric backend update fuses eligible contiguous F32 -> BF16 -> F32 casts into a single pass, preserving the original BF16 conversion. It rejects retained intermediate outputs, additional readers, unsupported layouts and unsafe source/output overlap. It does not enable relaxed rounding or change quantized weights.

| Backend / system | Before fusion (s) | After fusion (s) | Time reduction | Image comparison |
| --- | ---: | ---: | ---: | --- |
| Metal / M3 Ultra | 412.594 | 271.980 | 34.1% | Byte-identical PNG |
| Vulkan / Radeon 8060S | 320.060 | 306.324 | 4.3% | Byte-identical PNG |

These earlier timing pairs are separate runs from the memory-instrumented table. Eleven regression cases per backend compare fused and unfused results bit for bit, covering rounding ties, random bit patterns, signed zero, subnormals, infinities, NaNs, tail lengths and non-fusion cases. Existing CPU-reference CPY coverage passed 91/91 cases on each backend; all eight strict Q4_K fixtures and both full renders passed. Fabric includes the regression test for static Metal/Vulkan builds. Broader hardware validation and full CI remain separate checks.

CUDA uses the existing fused RoPE operator selected by the graph feature check; this update adds no CUDA kernel. The earlier larger Metal Q4 matmul/epilogue/attention/RoPE patch remains a separate unported candidate and is not included in this update.
