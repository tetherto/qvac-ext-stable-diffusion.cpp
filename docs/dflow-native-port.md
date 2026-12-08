# DFlow native denoiser development

The initial DFlow implementation is in
[`src/model/diffusion/dflow.hpp`](../src/model/diffusion/dflow.hpp). It is a
development component, not a registered text-to-image model. The normal public
pipeline does not yet support DFlow.

The implementation targets `data-archetype/dflow_2b` v0.55, revision
`8368474e30769cea12dbe2334d951a12fbb0c1fb`.
It uses the original `denoiser.*` GGUF tensor namespace. Quantized projection
weights remain Q8_0 or Q4_K in backend storage; norms and other parameters retain
their stored precision. These are GGUF weight quantizations, not ConvRot W8A8.

## Implemented component

- Two text-refiner blocks, with an F32 residual stream.
- The 6-prefix, 18-middle and 6-suffix denoiser blocks.
- Sandwich RMSNorm, scale-and-tanh-gate modulation, QK normalization, adjacent
  pair RoPE, dense joint attention and exact-erf GELU MLPs.
- Timestep projections, 1×1 latent projection, tail join and velocity head.
- Full and path-drop routing, including an optional suffix attention mask for
  the path-drop guidance caption bias.
- Explicit BF16 rounding at the reference model's storage boundaries, with F32
  arithmetic for normalization, modulation and RoPE.

The graph uses existing GGML operations. On CUDA, attention receives the
BF16-rounded Q/K/V values, with F16 K/V storage for the existing flash-attention
kernel and F32 accumulation. This is numerically checked, not bit-identical to
PyTorch BF16 attention. The cuBLAS quantized matmul route can reconstruct
temporary F16 weights while retaining the compressed resident weights.

## Input contract

This first component supports a single sample. GGML shapes list the contiguous
dimension first:

| Input | Type and shape |
| --- | --- |
| Latent tokens | F32 `[96, H*W]`, channel-contiguous, row-major spatial grid |
| Prepared text | F32 `[2304, L]`, including the learned suffix tokens |
| Timestep features | F32 `[256, 1]`, sine features followed by cosine features |
| RoPE matrices | F32 `[2, 2, 64, H*W+L]`, image tokens before text tokens |
| Optional suffix mask | Contiguous F16 additive mask `[H*W+L, H*W+L]`, keys first; query dimension may be padded larger |
| Velocity output | F32 `[96, H*W]`, containing the BF16-rounded head output |

`prepare_text` accepts the adapter's F32 text tokens and text-only RoPE matrices.
`forward` accepts already refined text and applies the complete image denoiser.
The caller supplies sinusoidal time features, centred positional matrices and
the optional suffix mask. A per-key `[H*W+L, 1]` bias must be expanded across
all query rows before it is passed as a suffix mask. Graph inputs must be restored
before each evaluation; the graph allocator can reuse their buffers after their
last read.

Prompt emphasis, stochastic three-quarter routing, multiple samples and LoRA
adapters are not exposed by this component. Unsupported paths must not be
silently mapped to full or path-drop routing.

## Pinned development bases

- sd.cpp `2026-11-01`: `e3be5a483a75421df32f44cda787b8baf57d2d9a`.
- GGML package `2026-11-01#3`: `0e034bf158440e94e4f7952e452a73e5f4127677`.
- Registry port tree: `f70f99c9255e1d1f600efd720202fccb2f1e357f`.

The package's `#3` is its vcpkg port revision. The source commit comes from that
port's `REF`; it is also the GGML gitlink in this sd.cpp base. No dependency
repinning or public C API change is part of this initial component.

## Validation boundary and remaining integration

A separate local development harness loads the GGUF using the production reader,
verifies GPU uploads byte for byte, and runs standalone C++ GGML graphs on CUDA against
explicit reference inputs. Cases cover the text refiner, full denoiser,
path-drop denoiser and default caption bias at 512 and 768 for BF16/Q8_0/Q4_K.
The initial tests use one prompt and one midpoint timestep. They establish a
component baseline; broad numerical/image parity and end-to-end quality remain
open.

Next integration requires the runner and model registry, the bundled text
encoder/tokenizer/adapter, dinac3 VAE, resolution-dependent schedule and path-drop
guidance sampler, and the diffusion-cpp addon contract. Final native image
timings and memory must be measured after those pieces are connected. Existing
hybrid PyTorch/GGML image results remain a separate evidence set.
