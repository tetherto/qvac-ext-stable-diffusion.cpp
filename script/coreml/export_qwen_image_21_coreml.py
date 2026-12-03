#!/usr/bin/env python3
"""Export the Qwen-Image-2.1 denoiser's cached-prefix step to Core ML.

sd.cpp computes the first step of a sampling run with GGML, which caches every layer's K/V for the prefix (prompt
and reference images). This model runs the later steps: the target image's tokens attend to that prefix and to
themselves. The prefix length is a flexible input dimension, so one export serves any prompt and reference
layout. It targets Core ML's CPU and GPU, which outrun the Neural Engine for this 7B model on Max and Ultra chips.

  check  run the PyTorch step against a captured GGML step (SDCPP_QWEN21_CAPTURE_DIR) and print the error and
         the largest activations
  chunk  export layers [lo, hi) as <output>/chunk<k>.mlmodelc, FP16 with 8-bit k-means palettes; run each chunk
         in its own process
  verify run the exported chunks on a captured step and print the error and time per call

--weights is the official Diffusers transformer/ folder (Qwen/Qwen-Image-2.1).
"""

import argparse
import gc
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

HIDDEN, HEADS, HEAD_DIM, CHANNELS, LAYERS = 4096, 32, 128, 64, 32


def load_weights(folder, wanted, torch):
    """{name: tensor} for the Diffusers weights whose names wanted(name) accepts."""
    from safetensors import safe_open

    index = json.loads((folder / "diffusion_pytorch_model.safetensors.index.json").read_text())["weight_map"]
    names = [name for name in index if wanted(name)]
    weights = {}
    for file in sorted({index[name] for name in names}):
        with safe_open(str(folder / file), framework="pt") as handle:
            for name in names:
                if index[name] == file:
                    weights[name] = handle.get_tensor(name)
    return weights


def build_step(torch, weights, lo, hi, dtype, rescale=1.0):
    """The cached-prefix step restricted to layers [lo, hi).

    Inputs (Core ML order): the first chunk takes latent, timesteps, rope_cos, rope_sin; later chunks take
    hidden_<lo>, mod, temb, rope_cos, rope_sin. Every chunk takes prefix_k_<i> [1, 32, P, 128] and prefix_v_<i> [1, P, 32, 128]
    for its layers. The last chunk returns output [1, 64, h*w]; the others return hidden_<hi> (and mod and temb
    from the first chunk). No image size is fixed in the graph.

    rescale divides the residual stream by a power of two. Every read of the stream is a LayerNorm without affine
    parameters, so with eps scaled to match this changes nothing but keeps FP16 activations finite.
    """
    F = torch.nn.functional

    def param(name, scale=1.0):
        value = weights[name].float() * scale
        return torch.nn.Parameter(value.to(dtype), requires_grad=False)

    class Layer(torch.nn.Module):
        def __init__(self, i):
            super().__init__()
            p = f"transformer_blocks.{i}."
            self.q = param(p + "attn.to_q.weight")
            self.k = param(p + "attn.to_k.weight")
            self.v = param(p + "attn.to_v.weight")
            self.o = param(p + "attn.to_out.0.weight", 1 / rescale)
            self.norm_q = param(p + "attn.norm_q.weight")
            self.norm_k = param(p + "attn.norm_k.weight")
            self.gate = param(p + "img_mlp.gate_layer.weight")
            self.proj = param(p + "img_mlp.proj.weight")
            self.out = param(p + "img_mlp.out.weight", 1 / rescale)

        @staticmethod
        def rms(x, weight):
            # LayerNorm of [x, -x] (mean 0, variance mean(x^2)) is RMSNorm; its reduction stays accurate in FP16.
            y = F.layer_norm(torch.cat((x, -x), -1), (2 * x.shape[-1],), eps=1e-6)
            return y[..., : x.shape[-1]] * weight

        def forward(self, x, mod, cos, sin, prefix_k, prefix_v):
            scale1, gate1, scale2, gate2 = mod.chunk(4, -1)
            eps = 1e-6 / (rescale * rescale)
            h = F.layer_norm(x, (HIDDEN,), eps=eps) * (1 + scale1)
            q = self.rms(F.linear(h, self.q).view(1, -1, HEADS, HEAD_DIM), self.norm_q).transpose(1, 2)
            k = self.rms(F.linear(h, self.k).view(1, -1, HEADS, HEAD_DIM), self.norm_k).transpose(1, 2)
            v = F.linear(h, self.v).view(1, -1, HEADS, HEAD_DIM).transpose(1, 2)

            def rope(t):  # interleaved pairs, as GGML's Rope::apply_rope
                a, b = t[..., 0::2], t[..., 1::2]
                return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)

            k = torch.cat((prefix_k, rope(k)), 2)
            v = torch.cat((prefix_v.transpose(1, 2), v), 2)
            attention = F.scaled_dot_product_attention(rope(q), k, v)
            attention = attention.transpose(1, 2).reshape(1, -1, HIDDEN)
            x = x + torch.tanh(gate1) * F.linear(attention, self.o)
            h = F.layer_norm(x, (HIDDEN,), eps=eps) * (1 + scale2)
            return x + torch.tanh(gate2) * F.linear(F.silu(F.linear(h, self.gate)) * F.linear(h, self.proj), self.out)

    class Step(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(Layer(i) for i in range(lo, hi))
            if lo == 0:
                self.img_in = param("img_in.weight", 1 / rescale)
                self.time_1 = param("time_text_embed.timestep_embedder.linear_1.weight")
                self.time_2 = param("time_text_embed.timestep_embedder.linear_2.weight")
                self.modulation = param("modulation.1.weight")
                half = 128
                freqs = torch.exp(-math.log(10000) * torch.arange(half, dtype=torch.float32) / half)
                self.register_buffer("freqs", freqs, persistent=False)
            if hi == LAYERS:
                self.norm_out = param("norm_out.linear.weight")
                self.proj_out = param("proj_out.weight")

        def forward(self, *args):
            n = hi - lo
            prefix_k, prefix_v = args[-2 * n:-n], args[-n:]
            if lo == 0:
                latent, timesteps, cos, sin = args[:4]
                # Timesteps are already on the [0, 1000] scale; cos occupies the first half.
                angles = timesteps.float().reshape(1, 1) * self.freqs[None]
                embedding = torch.cat((torch.cos(angles), torch.sin(angles)), -1).to(dtype)
                temb = F.silu(F.linear(F.silu(F.linear(embedding, self.time_1)), self.time_2))
                mod = F.linear(temb, self.modulation)
                x = F.linear(latent.to(dtype).flatten(2).transpose(1, 2), self.img_in)
            else:
                x, mod, temb, cos, sin = args[:5]
            cos, sin = cos.to(dtype), sin.to(dtype)
            for layer, k, v in zip(self.layers, prefix_k, prefix_v):
                x = layer(x, mod[:, None], cos, sin, k.to(dtype), v.to(dtype))
            if hi < LAYERS:
                return (x, mod, temb) if lo == 0 else x
            scale = F.linear(temb, self.norm_out)[:, None]
            x = F.layer_norm(x, (HIDDEN,), eps=1e-6 / (rescale * rescale)) * (1 + scale)
            x = F.linear(x, self.proj_out)
            # [1, 64, h*w] has the memory order of the latent, so no size is baked into the graph.
            return x.transpose(1, 2).float()

    return Step().eval()


def read_fixture(folder, np):
    """The step's inputs and, separately, GGML's output. A capture without manifest.json is incomplete."""
    if not (folder / "manifest.json").is_file():
        raise SystemExit(f"{folder} has no manifest.json; capture again into a new folder")
    manifest = json.loads((folder / "manifest.json").read_text())
    _, _, h, w = manifest["latent"]
    prefix, layers = manifest["prefix_length"], manifest["layers"]
    read = lambda name, dtype: np.fromfile(folder / name, dtype=dtype)
    fixture = {
        # GGML [w, h, 64, 1] memory is Core ML [1, 64, h, w].
        "latent": read("latent.f32", np.float32).reshape(1, CHANNELS, h, w),
        "timesteps": read("timestep.f32", np.float32).reshape(1),
        "rope_cos": read("rope_cos.f32", np.float32).reshape(1, 1, h * w, HEAD_DIM // 2),
        "rope_sin": read("rope_sin.f32", np.float32).reshape(1, 1, h * w, HEAD_DIM // 2),
    }
    reference = read("output.f32", np.float32).reshape(1, CHANNELS, h, w)
    for i in range(layers):
        fixture[f"prefix_k_{i}"] = read(f"prefix_k_{i}.f16", np.float16).reshape(1, HEADS, prefix, HEAD_DIM)
        fixture[f"prefix_v_{i}"] = read(f"prefix_v_{i}.f16", np.float16).reshape(1, prefix, HEADS, HEAD_DIM)
    return fixture, reference, h, w, prefix


def metrics(actual, reference, np):
    actual, reference = actual.astype(np.float64).ravel(), reference.astype(np.float64).ravel()
    rmse = float(np.sqrt(np.mean((actual - reference) ** 2)))
    return {"normalized_rmse": rmse / float(np.sqrt(np.mean(reference ** 2))),
            "cosine": float(actual @ reference / (np.linalg.norm(actual) * np.linalg.norm(reference))),
            "max_abs_error": float(np.max(np.abs(actual - reference)))}


def chunk_inputs(lo, hi):
    """The hidden state passed between chunks is named after the layer it enters: hidden_<layer>."""
    head = ["latent", "timesteps", "rope_cos", "rope_sin"] if lo == 0 else [f"hidden_{lo}", "mod", "temb", "rope_cos", "rope_sin"]
    return head + [f"prefix_k_{i}" for i in range(lo, hi)] + [f"prefix_v_{i}" for i in range(lo, hi)]


def chunk_outputs(lo, hi):
    if hi == LAYERS:
        return ["output"]
    return [f"hidden_{hi}", "mod", "temb"] if lo == 0 else [f"hidden_{hi}"]


def run_chunks(models, bounds, inputs):
    """Runs the chunks in order on the step's inputs and returns the last chunk's output."""
    values = dict(inputs)
    for k, (model, lo, hi) in enumerate(zip(models, bounds[:-1], bounds[1:]), 1):
        produced = model.predict({name: values[name] for name in chunk_inputs(lo, hi)})
        missing = [name for name in chunk_outputs(lo, hi) if name not in produced]
        if missing:
            raise SystemExit(f"chunk {k} does not return {', '.join(missing)}")
        values.update(produced)
    return values["output"]


def judge(actual, reference, max_nrmse, np):
    """The comparison with GGML's output, and why it fails (None when it passes)."""
    if actual.size != reference.size:
        return {"finite": False}, f"Core ML returned {actual.size} values, GGML {reference.size}"
    result = {"finite": bool(np.isfinite(actual).all()), **metrics(actual, reference, np)}
    if not result["finite"]:
        return result, "Core ML output has non-finite values"
    if not all(math.isfinite(result[key]) for key in ("normalized_rmse", "cosine", "max_abs_error")):
        return result, "the error metrics are not finite"
    if result["normalized_rmse"] > max_nrmse:
        return result, "Core ML output does not match the GGML step"
    return result, None


def check(args, np, torch):
    fixture, reference, h, w, prefix = read_fixture(args.fixture, np)
    dtype = {"fp32": torch.float32, "fp16": torch.float16}[args.dtype]
    print(f"Loading the transformer as {dtype} ({w * 16}x{h * 16}, {prefix} prefix tokens)", flush=True)
    weights = load_weights(args.weights, lambda name: True, torch)
    step = build_step(torch, weights, 0, LAYERS, dtype, args.rescale)
    del weights
    gc.collect()
    peak = {"value": 0.0}

    def watch(module, inputs, output):
        peak["value"] = max(peak["value"], float(output.float().abs().max()))

    for layer in step.layers:
        layer.register_forward_hook(watch)
    inputs = [torch.from_numpy(fixture[name]) for name in chunk_inputs(0, LAYERS)]
    with torch.inference_mode():
        actual = step(*inputs).numpy()
    result = {"dtype": args.dtype, "rescale": args.rescale, "max_abs_residual": peak["value"],
              "finite": bool(np.isfinite(actual).all()), **metrics(actual, reference, np)}
    print(json.dumps(result, indent=2), flush=True)


def timestep_only_ops(program, input_name):
    """Ops before any matmul that depend only on input_name: the sinusoidal timestep embedding stays FP32."""
    depends, keep = {input_name}, set()
    for op in program.functions["main"].operations:
        if op.op_type in ("linear", "matmul", "conv"):
            continue
        values = []
        for value in op.inputs.values():
            values.extend(value if isinstance(value, (list, tuple)) else [value])
        computed = [v for v in values if getattr(v, "op", None) is not None and v.op.op_type != "const"]
        if (computed and all(v.name in depends for v in computed)) or \
                (not computed and any(getattr(v, "name", None) == input_name for v in values)):
            keep.add(op.name)
            depends.update(o.name for o in op.outputs)
    return keep


PALETTIZE = """
import shutil, sys
import coremltools as ct
package, bits, workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
config = ct.optimize.coreml.OptimizationConfig(ct.optimize.coreml.OpPalettizerConfig(
    mode="kmeans", nbits=bits, weight_threshold=2048, num_kmeans_workers=workers))
model = ct.optimize.coreml.palettize_weights(ct.models.MLModel(package, skip_model_load=True), config)
shutil.rmtree(package)
model.save(package)
"""


def export_chunk(args, np, torch):
    import coremltools as ct

    bounds = [0, *args.cuts, LAYERS]
    if not 1 <= args.chunk < len(bounds):
        raise SystemExit(f"--chunk must be between 1 and {len(bounds) - 1}")
    lo, hi = bounds[args.chunk - 1], bounds[args.chunk]
    final = args.output / f"chunk{args.chunk}.mlmodelc"
    if final.exists():
        raise SystemExit(f"{final} already exists")
    flexible = args.size == "any"
    if flexible:
        width = height = 512  # trace example; the exported model takes any size up to --max-size
    else:
        width, height = (int(v) for v in args.size.lower().split("x"))
        if width % 16 or height % 16:
            raise SystemExit("--size must be a multiple of 16 in each dimension, or 'any'")
    h, w, tokens = height // 16, width // 16, (height // 16) * (width // 16)
    print(f"Chunk {args.chunk}: layers {lo}-{hi - 1}, " +
          (f"any size up to {args.max_size}x{args.max_size}" if flexible else f"{width}x{height}"), flush=True)
    started = time.perf_counter()
    shared = (("img_in.", "time_text_embed.", "modulation.") if lo == 0 else ()) + \
             (("norm_out.", "proj_out.") if hi == LAYERS else ())
    layers = tuple(f"transformer_blocks.{i}." for i in range(lo, hi))
    weights = load_weights(args.weights, lambda name: name.startswith(shared + layers), torch)
    step = build_step(torch, weights, lo, hi, torch.float16, args.rescale)
    del weights
    gc.collect()

    example_prefix = 32
    shapes = {"latent": (1, CHANNELS, h, w), "timesteps": (1,), "rope_cos": (1, 1, tokens, HEAD_DIM // 2),
              "rope_sin": (1, 1, tokens, HEAD_DIM // 2), f"hidden_{lo}": (1, tokens, HIDDEN),
              "mod": (1, 4 * HIDDEN), "temb": (1, HIDDEN)}
    names = chunk_inputs(lo, hi)
    engine_f32 = {"latent", "timesteps", "rope_cos", "rope_sin"}
    example = []
    for name in names:
        if name.startswith("prefix_k_"):
            example.append(torch.zeros(1, HEADS, example_prefix, HEAD_DIM, dtype=torch.float16))
        elif name.startswith("prefix_v_"):
            example.append(torch.zeros(1, example_prefix, HEADS, HEAD_DIM, dtype=torch.float16))
        else:
            example.append(torch.zeros(*shapes[name], dtype=torch.float32 if name in engine_f32 else torch.float16))
    with torch.inference_mode():
        traced = torch.jit.trace(step, tuple(example), check_trace=False)
    del step
    gc.collect()
    prefix_dim = ct.RangeDim(lower_bound=1, upper_bound=args.max_prefix, default=example_prefix)
    if flexible:
        # Core ML's GPU runs dynamic shapes, so one function serves every image size.
        side = ct.RangeDim(lower_bound=1, upper_bound=args.max_size // 16, default=h)
        token_dim = ct.RangeDim(lower_bound=1, upper_bound=(args.max_size // 16) ** 2, default=tokens)
        shapes.update({"latent": (1, CHANNELS, side, ct.RangeDim(lower_bound=1, upper_bound=args.max_size // 16, default=w)),
                       "rope_cos": (1, 1, token_dim, HEAD_DIM // 2), "rope_sin": (1, 1, token_dim, HEAD_DIM // 2),
                       f"hidden_{lo}": (1, token_dim, HIDDEN)})
    inputs = []
    for name in names:
        if name.startswith("prefix_k_"):
            shape = (1, HEADS, prefix_dim, HEAD_DIM)
        elif name.startswith("prefix_v_"):
            shape = (1, prefix_dim, HEADS, HEAD_DIM)
        else:
            shape = shapes[name]
        inputs.append(ct.TensorType(name=name, shape=shape,
                                    dtype=np.float32 if name in engine_f32 else np.float16))
    outputs = [ct.TensorType(name=name, dtype=np.float32 if name == "output" else np.float16)
               for name in chunk_outputs(lo, hi)]
    target = ct.target.macOS15
    fp32_ops = set()
    if lo == 0:
        program = ct.convert(traced, convert_to="milinternal", inputs=inputs, minimum_deployment_target=target)
        fp32_ops = timestep_only_ops(program, "timesteps")
        del program
    model = ct.convert(traced, convert_to="mlprogram", inputs=inputs, outputs=outputs,
                       compute_precision=ct.transform.FP16ComputePrecision(op_selector=lambda op: op.name not in fp32_ops),
                       minimum_deployment_target=target, skip_model_load=True)
    del traced
    gc.collect()
    args.output.mkdir(parents=True, exist_ok=True)
    package = args.output / f".chunk{args.chunk}.mlpackage"
    shutil.rmtree(package, ignore_errors=True)
    model.save(str(package))
    del model
    gc.collect()
    print(f"converted in {time.perf_counter() - started:.0f}s", flush=True)
    if args.palette_bits:
        started = time.perf_counter()
        subprocess.run([sys.executable, "-c", PALETTIZE, str(package), str(args.palette_bits), str(args.kmeans_workers)],
                       check=True)
        print(f"palettized to {args.palette_bits} bits in {time.perf_counter() - started:.0f}s", flush=True)
    ct.utils.compile_model(str(package), str(final))
    shutil.rmtree(package, ignore_errors=True)
    size = sum(f.stat().st_size for f in final.rglob("*") if f.is_file())
    print(f"Saved {final} ({size / 1e9:.2f} GB)", flush=True)


def verify(args, np):
    """Runs the exported chunks on a captured step and compares them with GGML's output."""
    import coremltools as ct

    fixture, reference, _, _, _ = read_fixture(args.fixture, np)
    chunks = sorted(args.output.glob("chunk*.mlmodelc"), key=lambda p: int(p.stem[5:]))
    units = {"cpu_gpu": ct.ComputeUnit.CPU_AND_GPU, "cpu_ne": ct.ComputeUnit.CPU_AND_NE,
             "all": ct.ComputeUnit.ALL}[args.compute_units]
    started = time.perf_counter()
    models = [ct.models.CompiledMLModel(str(chunk), compute_units=units) for chunk in chunks]
    print(f"loaded {len(models)} chunk(s) in {time.perf_counter() - started:.1f}s", flush=True)

    bounds = [0, *args.cuts, LAYERS]
    if len(chunks) != len(bounds) - 1:
        raise SystemExit(f"found {len(chunks)} chunks; --cuts implies {len(bounds) - 1}")

    actual = run_chunks(models, bounds, fixture)
    times = []
    for _ in range(args.iterations):
        started = time.perf_counter()
        run_chunks(models, bounds, fixture)
        times.append(time.perf_counter() - started)
    comparison, failure = judge(actual, reference, args.max_nrmse, np)
    result = {"compute_units": args.compute_units, "median_seconds": float(np.median(times)), **comparison}
    print(json.dumps(result, indent=2), flush=True)
    if failure:
        raise SystemExit(failure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("check", "chunk", "verify"))
    parser.add_argument("--weights", type=Path, required=True, help="Diffusers transformer/ folder")
    parser.add_argument("--fixture", type=Path, help="check: SDCPP_QWEN21_CAPTURE_DIR output")
    parser.add_argument("--dtype", choices=("fp32", "fp16"), default="fp32", help="check: precision")
    parser.add_argument("--rescale", type=float, default=16.0,
                        help="divide the residual stream by this power of two (exact; keeps FP16 finite)")
    parser.add_argument("--output", type=Path, help="chunk: output folder")
    parser.add_argument("--chunk", type=int, help="chunk: which chunk to export (1-based)")
    parser.add_argument("--cuts", default="8,16,24", help="chunk: layer indices to cut before")
    parser.add_argument("--size", default="any",
                        help="chunk: 'any' for every size up to --max-size, or one fixed WIDTHxHEIGHT (multiples of 16)")
    parser.add_argument("--max-size", type=int, default=2048, help="chunk: largest width or height for --size any")
    parser.add_argument("--max-prefix", type=int, default=8192, help="chunk: largest prefix length accepted")
    parser.add_argument("--palette-bits", type=int, choices=(0, 6, 8), default=8, help="chunk: 0 keeps FP16 weights")
    parser.add_argument("--kmeans-workers", type=int, default=8)
    parser.add_argument("--compute-units", choices=("cpu_gpu", "cpu_ne", "all"), default="cpu_gpu", help="verify")
    parser.add_argument("--iterations", type=int, default=3, help="verify: timed runs after a warm-up")
    parser.add_argument("--max-nrmse", type=float, default=0.1, help="verify: largest normalized RMSE accepted")
    args = parser.parse_args()
    if args.rescale < 1 or not math.log2(args.rescale).is_integer():
        parser.error("--rescale must be a power of two")
    args.cuts = sorted(int(c) for c in args.cuts.split(","))

    import numpy as np
    import torch

    torch.set_grad_enabled(False)
    if args.mode == "check":
        if not args.fixture:
            parser.error("check requires --fixture")
        check(args, np, torch)
    elif args.mode == "verify":
        if not args.fixture or not args.output:
            parser.error("verify requires --fixture and --output (the chunk folder)")
        verify(args, np)
    else:
        if not args.output or not args.chunk:
            parser.error("chunk requires --output and --chunk")
        export_chunk(args, np, torch)


if __name__ == "__main__":
    main()
