"""Export the full Qwen-Image-2.1 VAE decoder for one or more desktop image sizes."""

import argparse
import re
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from diffusers import AutoencoderKLQwenImage21


class SingleImageDecoder(torch.nn.Module):
    def __init__(self, vae):
        super().__init__()
        self.vae = vae

    def forward(self, latent):
        image = self.vae.decode(latent.unsqueeze(2), return_dict=False)[0]
        return image.squeeze(2)


def parse_sizes(parser, text):
    sizes = []
    for item in text.split(","):
        match = re.fullmatch(r"([1-9][0-9]*)x([1-9][0-9]*)", item.strip())
        if not match:
            parser.error("--size must be WIDTHxHEIGHT[,WIDTHxHEIGHT...]")
        width, height = map(int, match.groups())
        if width % 32 or height % 32:
            parser.error("width and height must be multiples of 32")
        sizes.append((width, height))
    if len(set(sizes)) != len(sizes):
        parser.error("a size is listed twice")
    return sizes


def convert(decoder, width, height):
    latent = torch.randn((1, 64, height // 16, width // 16),
                         generator=torch.Generator().manual_seed(42))
    with torch.inference_mode():
        traced = torch.jit.trace(decoder, latent, check_trace=False)
    # FP16 can distort both RGB and alpha. Keep the weights and graph in FP32.
    return ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="latent", shape=tuple(latent.shape), dtype=np.float32)],
        outputs=[ct.TensorType(name="image", dtype=np.float32)],
        compute_precision=ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.macOS14,
        skip_model_load=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vae", required=True, type=Path, help="local Qwen-Image-2.1 Diffusers vae/ directory")
    parser.add_argument("--size", default="512x512",
                        help="image sizes in pixels, WIDTHxHEIGHT[,WIDTHxHEIGHT...]; several give a multifunction "
                             "model (macOS 15) with one function per size sharing one copy of the weights")
    parser.add_argument("--out", required=True, type=Path, help="output .mlpackage")
    args = parser.parse_args()

    sizes = parse_sizes(parser, args.size)
    if args.out.suffix != ".mlpackage" or args.out.exists():
        parser.error("--out must be a new .mlpackage path")

    vae = AutoencoderKLQwenImage21.from_pretrained(
        args.vae, torch_dtype=torch.float32, local_files_only=True,
    ).eval()
    if (vae.config.z_dim, vae.config.out_channels, vae.spatial_compression_ratio) != (64, 4, 16):
        parser.error("expected the Qwen-Image-2.1 VAE (64 latent channels, RGBA, 16x spatial scale)")

    decoder = SingleImageDecoder(vae).eval()
    latent = torch.randn((1, 64, sizes[0][1] // 16, sizes[0][0] // 16),
                         generator=torch.Generator().manual_seed(42))
    with torch.inference_mode():
        reference = decoder(latent)
        # The Torch frontend does not lower nearest-exact. For 2x, nearest selects the same pixels.
        for layer in vae.decoder.modules():
            if isinstance(layer, torch.nn.Upsample) and layer.mode == "nearest-exact":
                if layer.scale_factor != (2.0, 2.0):
                    raise ValueError(f"Unsupported nearest-exact scale factor: {layer.scale_factor}")
                layer.mode = "nearest"
        torch.testing.assert_close(decoder(latent), reference, rtol=0, atol=0)

    description = "Qwen-Image-2.1 RGBA VAE decoder"
    if len(sizes) == 1:
        model = convert(decoder, *sizes[0])
        model.short_description = description
        model.save(str(args.out))
        return

    import tempfile

    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        multifunction = ct.utils.MultiFunctionDescriptor()
        for width, height in sizes:
            part = Path(tmp) / f"{width}x{height}.mlpackage"
            convert(decoder, width, height).save(str(part))
            multifunction.add_function(str(part), src_function_name="main",
                                       target_function_name=f"image_{width}x{height}")
        multifunction.default_function_name = f"image_{sizes[0][0]}x{sizes[0][1]}"
        ct.utils.save_multifunction(multifunction, str(args.out))


if __name__ == "__main__":
    main()
