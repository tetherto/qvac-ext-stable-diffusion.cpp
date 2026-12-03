"""Tests for the verify mode of export_qwen_image_21_coreml.py, with stand-in chunks instead of Core ML models.

  python -m unittest script/coreml/test_export_qwen_image_21.py

pip install numpy==1.26.4
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import export_qwen_image_21_coreml as export  # noqa: E402

H, W, PREFIX = 2, 3, 4
BOUNDS = [0, 16, export.LAYERS]


class Chunk:
    """Returns fixed outputs for the names chunk_outputs expects, minus any in drop."""

    def __init__(self, lo, hi, output, drop=(), with_prefix=False):
        self.lo, self.hi, self.output, self.drop, self.with_prefix = lo, hi, output, set(drop), with_prefix

    def predict(self, feed):
        missing = set(export.chunk_inputs(self.lo, self.hi, self.with_prefix)) - set(feed)
        assert not missing, missing
        produced = {}
        for name in export.chunk_outputs(self.lo, self.hi, self.with_prefix):
            if name not in self.drop:
                produced[name] = self.output if name == "output" else np.zeros(1, np.float32)
        return produced


def write_fixture(folder):
    rng = np.random.default_rng(0)
    tokens = H * W
    files = {
        "latent.f32": rng.standard_normal(export.CHANNELS * tokens).astype(np.float32),
        "timestep.f32": np.array([500.0], np.float32),
        "rope_cos.f32": rng.standard_normal(tokens * export.HEAD_DIM // 2).astype(np.float32),
        "rope_sin.f32": rng.standard_normal(tokens * export.HEAD_DIM // 2).astype(np.float32),
        "output.f32": rng.standard_normal(export.CHANNELS * tokens).astype(np.float32),
    }
    for i in range(export.LAYERS):
        for kind in "kv":
            files[f"prefix_{kind}_{i}.f16"] = np.zeros(export.HIDDEN * PREFIX, np.float16)
    for name, values in files.items():
        values.tofile(folder / name)
    manifest = {"latent": [1, export.CHANNELS, H, W], "prefix_length": PREFIX, "layers": export.LAYERS}
    (folder / "manifest.json").write_text(json.dumps(manifest))


class VerifyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        write_fixture(self.folder)
        self.inputs, self.reference, _, _, _ = export.read_fixture(self.folder, np)

    def tearDown(self):
        self.tmp.cleanup()

    def chunks(self, output, drop=(), with_prefix=False):
        return [Chunk(lo, hi, output, drop if hi == export.LAYERS else (), with_prefix)
                for lo, hi in zip(BOUNDS[:-1], BOUNDS[1:])]

    def test_reference_is_not_an_input(self):
        self.assertNotIn("output", self.inputs)

    def test_matching_output_passes(self):
        actual, _ = export.run_chunks(self.chunks(self.reference.reshape(1, export.CHANNELS, -1)), BOUNDS, self.inputs)
        result, failure = export.judge(actual, self.reference, 0.1, np)
        self.assertIsNone(failure)
        self.assertLess(result["normalized_rmse"], 1e-6)

    def test_final_chunk_without_output_fails(self):
        with self.assertRaises(SystemExit) as raised:
            export.run_chunks(self.chunks(self.reference, drop={"output"}), BOUNDS, self.inputs)
        self.assertIn("does not return output", str(raised.exception))

    def test_nan_output_fails(self):
        actual = self.reference.copy()
        actual.flat[0] = np.nan
        actual, _ = export.run_chunks(self.chunks(actual), BOUNDS, self.inputs)
        _, failure = export.judge(actual, self.reference, 0.1, np)
        self.assertEqual(failure, "Core ML output has non-finite values")

    def test_prefix_outputs_are_returned(self):
        inputs = {**self.inputs, **export.placeholder_prefix(np), **export.placeholder_cache(np),
                  "key_bias": export.key_bias(1, 1, True, np)}
        _, new = export.run_chunks(self.chunks(self.reference, with_prefix=True), BOUNDS, inputs, True)
        self.assertEqual(len(new), 2 * export.LAYERS)
        with self.assertRaises(SystemExit) as raised:
            export.run_chunks(self.chunks(self.reference, drop={"new_k_31"}, with_prefix=True), BOUNDS, inputs, True)
        self.assertIn("does not return new_k_31", str(raised.exception))

    def test_key_bias_hides_one_placeholder(self):
        first, later = export.key_bias(1, 3, True, np), export.key_bias(3, 1, False, np)
        self.assertEqual(first.ravel().tolist(), [-60000, 0, 0, 0])
        self.assertEqual(later.ravel().tolist(), [0, 0, 0, -60000])

    def test_large_error_fails(self):
        _, failure = export.judge(self.reference * -1, self.reference, 0.1, np)
        self.assertEqual(failure, "Core ML output does not match the GGML step")

    def test_wrong_size_fails(self):
        _, failure = export.judge(self.reference[..., :2], self.reference, 0.1, np)
        self.assertIn("returned", failure)

    def test_capture_without_manifest_is_rejected(self):
        (self.folder / "manifest.json").unlink()
        with self.assertRaises(SystemExit):
            export.read_fixture(self.folder, np)


if __name__ == "__main__":
    unittest.main()
