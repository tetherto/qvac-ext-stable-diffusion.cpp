"""Export the full Qwen-Image-2.1 VAE decoder for one desktop image size."""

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vae", required=True, type=Path, help="local Qwen-Image-2.1 Diffusers vae/ directory")
    parser.add_argument("--size", default="512x512", help="image size in pixels, WIDTHxHEIGHT")
    parser.add_argument("--out", required=True, type=Path, help="output .mlpackage")
    args = parser.parse_args()

    match = re.fullmatch(r"([1-9][0-9]*)x([1-9][0-9]*)", args.size)
    if not match:
        parser.error("--size must be WIDTHxHEIGHT")
    width, height = map(int, match.groups())
    if width % 32 or height % 32:
        parser.error("width and height must be multiples of 32")
    if args.out.suffix != ".mlpackage" or args.out.exists():
        parser.error("--out must be a new .mlpackage path")

    vae = AutoencoderKLQwenImage21.from_pretrained(
        args.vae, torch_dtype=torch.float32, local_files_only=True,
    ).eval()
    if (vae.config.z_dim, vae.config.out_channels, vae.spatial_compression_ratio) != (64, 4, 16):
        parser.error("expected the Qwen-Image-2.1 VAE (64 latent channels, RGBA, 16x spatial scale)")

    decoder = SingleImageDecoder(vae).eval()
    latent = torch.randn((1, 64, height // 16, width // 16),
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
        traced = torch.jit.trace(decoder, latent, check_trace=False)

    # FP16 can distort both RGB and alpha. Keep the weights and graph in FP32.
    model = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name="latent", shape=tuple(latent.shape), dtype=np.float32)],
        outputs=[ct.TensorType(name="image", dtype=np.float32)],
        compute_precision=ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.macOS14,
        skip_model_load=True,
    )
    model.short_description = "Single-image Qwen-Image-2.1 RGBA VAE decoder"
    model.save(str(args.out))


if __name__ == "__main__":
    main()
