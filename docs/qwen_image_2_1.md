# Qwen-Image-2.1

Qwen-Image-2.1 supports text-to-image generation and ordered reference-image
editing. The engine detects this architecture from the weights and selects its
flow schedule automatically. Use the dedicated 2.1 VAE and a Qwen3-VL-8B
encoder; earlier Qwen Image model components are not interchangeable.

## Validated model files

| File | Source revision |
| --- | --- |
| `qwen_image_2.1-Q4_K.gguf` | [leejet/Qwen-Image-2.1-GGUF](https://huggingface.co/leejet/Qwen-Image-2.1-GGUF/tree/cc11433936a06e9765f7c0c0b1f0436cfd2b9856) |
| `Qwen3VL-8B-Instruct-Q4_K_M.gguf` | [Qwen/Qwen3-VL-8B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct-GGUF/tree/f982a07559d4a2f6c8744d840bf6fccab30eea96) |
| `mmproj-Qwen3VL-8B-Instruct-F16.gguf` | Same encoder repository and revision; required for editing with the separate GGUF encoder |
| `qwen_image_2.1_vae_bf16.safetensors` | [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1/tree/a8342359c61979b06a8dafb1a47991fe1f30e994/vae) |

Weights retain their own licenses. See the [official model license](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/d26bb61231c349cf6b7896fa83353113880e1ba3/LICENSE)
before using or distributing them.

## Native CLI

With a CUDA-enabled build and the model files under `models/`:

```sh
CUDA_VISIBLE_DEVICES=0 ./build/bin/sd-cli \
  --diffusion-model models/qwen_image_2.1-Q4_K.gguf \
  --llm models/Qwen3VL-8B-Instruct-Q4_K_M.gguf \
  --vae models/qwen_image_2.1_vae_bf16.safetensors \
  --backend cuda0 --params-backend cuda0 --diffusion-fa \
  --steps 30 --cfg-scale 6 --sampling-method euler \
  -W 512 -H 512 --seed 42 \
  -p 'A red ceramic teapot on a wooden table, soft daylight.' \
  -o teapot.png
```

Dimensions must be multiples of 32. Dynamic-backend builds must make their CUDA
module discoverable; `GGML_BACKEND_PATH` can point to the backend library file.
The CLI loads backend modules before context creation.

## C API reference editing and RGBA

Set `sd_ctx_params_t.llm_vision_path` to the projector file when using the split
GGUF encoder. Leave prediction and scheduler automatic. Supply references in
`sd_img_gen_params_t.ref_images`, with their count in `ref_images_count`.
References are interpreted in array order, and target generation starts from
noise. FLUX `@imageN` prompt tags are not required.

`sd_ctx_uses_reference_images()` identifies contexts whose reference images
should use that path. `sd_ctx_get_image_channels()` returns the decoded channel
count expected by the context (four for Qwen-Image-2.1, zero for an invalid
context). Decode transparent inputs as RGBA and preserve the channel count when
saving the returned image. The CLI's existing RGB input loader does not preserve
reference alpha; use the C API for transparent references.

The VAE produces RGBA output. Describe an RGBA image on a transparent background
to request transparent content. Alpha values are preserved without thresholding;
model-generated RGB beneath transparent pixels need not be neutral.

## Core ML decoder on macOS

Build the library with `SD_COREML=ON`. Export the official Diffusers VAE
from its local `vae/` directory with PyTorch 2.7, diffusers 0.43, coremltools 9
and NumPy 1.26.4. The exporter uses FP32 to preserve RGB and alpha.

```sh
python script/coreml/convert_qwen_image_21_decoder.py \
  --vae /path/to/Qwen-Image-2.1/vae --size 512x512,768x768,1024x768,1024x1024 \
  --out qwen-image-21-vae.mlpackage
xcrun coremlcompiler compile qwen-image-21-vae.mlpackage .
```

Several sizes give a multifunction model (macOS 15 or later) with one function
per size. The functions share one copy of the weights, so four sizes take
966 MB, the same as one.

Pass `--model-args qwen_image_2_1_coreml_decoder=qwen-image-21-vae.mlmodelc`
alongside the usual model and VAE paths. The same key is accepted by the C API
in `sd_ctx_params_t.model_args`. Core ML uses CPU and GPU to decode untiled
images of the exported sizes. Other sizes and tiled or circular decoding use
the GGML VAE. Reference encoding and the denoiser also use the existing GGML
runners.

## Core ML denoiser on macOS

The first denoising step of each sampling run uses GGML, which caches every
layer's K/V for the prefix (prompt and reference images). With
`--coreml-diffusion` (`sd_ctx_params_t.coreml_diffusion_path`), the later
steps run on Core ML: the target image's tokens attend to that prefix and to
themselves. The prefix length and the image size are flexible inputs, so one
export serves any prompt, reference layout, and image size up to 2048×2048
(`--max-size`). GGML still loads the denoiser for the first step.

Export from the official Diffusers `transformer/` folder
([Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1/tree/d26bb61231c349cf6b7896fa83353113880e1ba3/transformer))
with the same Python packages as the decoder. Each chunk holds eight layers
with 8-bit k-means palettes (1.75–1.83 GB, 7.1 GB in total). Run one chunk per
process; each converts in about 5 minutes and palettizes in about 20 minutes on
an M3 Ultra.

```sh
for k in 1 2 3 4; do
  python script/coreml/export_qwen_image_21_coreml.py chunk \
    --weights /path/to/Qwen-Image-2.1/transformer --output qwen21_dit --chunk $k
done
```

Pass the folder with `--coreml-diffusion qwen21_dit`. `--size WIDTHxHEIGHT`
exports one fixed size instead; other sizes then use GGML for every step, as do
prefixes longer than `--max-prefix` (8192 tokens) and prefix caches in other
types than F16 and F32 (`qwen_image_2_1_prefix_cache_type`). The weights must
match the export's 32 layers, hidden size 4096 and 64 latent channels;
otherwise loading fails. LoRAs are rejected. Core ML uses CPU and GPU by
default; set `SD_COREML_COMPUTE_UNITS` to override this. The prefix copies are
released when sampling ends or is cancelled.

To check an export, capture a GGML step into a new folder and compare the
chunks with it. The capture writes `manifest.json` last, and `verify` rejects
a folder without it:

```sh
SDCPP_QWEN21_CAPTURE_DIR=fixture ./build/bin/sd-cli ... --steps 3
python script/coreml/export_qwen_image_21_coreml.py verify \
  --weights /path/to/transformer --fixture fixture --output qwen21_dit
```

`check` runs the same step in PyTorch, in FP32 or FP16. The residual stream is
divided by 16 (`--rescale`), an exact rewrite, because every read of it goes
through a LayerNorm without affine parameters. This keeps FP16 activations
finite.

Measured on a Mac Studio with an M3 Ultra (96 GB) running macOS 26.7.1, at
512×512 with 30 Euler steps, CFG 6 and seed 42. The `sd-cli` numbers are the
second run of each configuration.

| Configuration | Text encoding | Sampling | Decode | Image |
| --- | --- | --- | --- | --- |
| GGML Metal | 4.40 s | 118.49 s | 2.47 s | 125.38 s |
| Core ML decoder | 4.36 s | 118.48 s | 0.59 s | 123.45 s |
| Core ML denoiser and decoder | 4.50 s | 64.99 s | 0.57 s | 70.08 s |
| Same, `sd-server`, second request | 0.27 s | 60.91 s | – | 61.69 s |

A Core ML step takes 1.04 s against about 2.0 s for each GGML Metal pass.
Against a captured GGML step, its output has a normalized RMSE of 0.069 and a
cosine similarity of 0.998. PyTorch in FP32 gives 0.067, so most of this gap
comes from the Q4_K GGML weights. The full images share their composition with
Metal's at 28.3 dB PSNR; repeated runs are identical. Reference editing at
512×512 with one reference took 82.88 s of sampling against 128.65 s on Metal
(29.5 dB PSNR).

With one any-size export and a decoder holding four sizes, `sd-server`
requests after a 512×512 warm-up took:

| Size | Metal sampling | Core ML sampling | Metal image | Core ML image | PSNR |
| --- | --- | --- | --- | --- | --- |
| 512×512 | 114.70 s | 62.71 s | 116.49 s | 63.11 s | 26.1 dB |
| 768×768 | 259.23 s | 138.00 s | 263.49 s | 144.45 s | 35.8 dB |
| 1024×768 | 353.54 s | 184.80 s | 359.22 s | 190.89 s | 34.9 dB |
| 1024×1024 | 474.94 s | 248.86 s | 482.36 s | 255.44 s | 30.3 dB |

Against captured GGML steps at the three larger sizes, the output has a
normalized RMSE of 0.054–0.080. Each decoder function loads on the first
latent of its size: in a new compile cache this took about 6 s, from a warm
cache 2.2 s at 1024×1024. Later decodes took 0.56–0.94 s.

On this machine the Neural Engine is slower than the GPU for this model: four
real layers took 152–216 ms each on CPU and Neural Engine against 34 ms on CPU
and GPU. Int8 linear weight quantization also takes 149 ms per layer on the
GPU, so the export uses palettes. In `sd-server`, the text encoder loads once.
Later requests reuse its weights.

Peak resident memory rises from 11.2 GB to 19.3 GB, because GGML keeps its
denoiser loaded for the first step and Core ML expands the palettes on the GPU.
The first load of the chunks in a new process took 18.4 s; later loads took
4.3 s.

Core ML keeps its compiled GPU programs in the process's cache folder (7.6 GB
for `sd-cli` after these runs). When the disk is nearly full, macOS can delete
files from it. Core ML then logs `resources.bin missing` or `Original module
missing`, and in one run the decoder then aborted with an MPSGraph assertion.
Keep free disk space, or delete `~/Library/Caches/<program>/com.apple.e5rt.e5bundlecache`
so Core ML compiles the models again.

## Validation and limits

Validated with the model files above on RTX 5090 device 0 using CUDA 13.3.
Text-to-image, single/two-reference edits, and transparent generation/editing
were exercised through the C API via a separately modified QVAC addon. The
addon and registry changes are maintained separately from this engine change.
Cancellation, subsequent generation, repeated unload, and missing-projector
failure/recovery were also checked. Other hardware, Turbo, prefix KV caching,
and broad LoRA compatibility have not been validated.

The Qwen VAE skips temporal upsampling on its first frame; applying the existing
Wan video path here corrupts the decoded image. `test-qwen-image-21` checks this
behavior while retaining Wan's temporal convolution, as well as reference-token
ordering and the model's flow schedule:

```sh
ctest --test-dir build --output-on-failure \
  -R 'qwen-image-21|vae-routing|vae-name-conversion|fit-params|lora-validation'
```
