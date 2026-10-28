"""Small end-to-end builder tests using synthetic images and a toy critic.

No downloaded weights, dataset files or GPU are needed. Requires the normal
pipeline dependencies including torch and torchvision, but not pytest.
Run: python -m unittest emotion_pipeline.tests.test_revision_prototype_builders
These are software checks, not experimental evidence for the manuscript.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from emotion_pipeline.palette_transfer.palette_builder_global import GlobalPaletteBuilder
from emotion_pipeline.palette_transfer.palette_builder_regional import RegionalPaletteBuilder
from emotion_pipeline.palette_transfer.importance_transfer import load_prototypes
from emotion_pipeline.palette_transfer.prototype_palette import collect_weighted_lab_samples
from emotion_pipeline.superpixel_extractor import SuperpixelPaletteExtractor


class ToyCritic(torch.nn.Module):
    def forward(self, tensor):
        score = (tensor[:, 0] - tensor[:, 2]).mean(dim=(1, 2))
        return score[:, None], torch.zeros((len(tensor), 2), device=tensor.device)


class StripeExtractor:
    def __init__(self, regions):
        self.regions = regions

    def extract_palette(self, tensor):
        height, width = tensor.shape[1:]
        segments = np.repeat((np.arange(height) * self.regions // height)[:, None], width, axis=1)
        return None, None, None, None, segments, None


class BuilderTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.cfg = SimpleNamespace(image_size=32, device="cpu")
        self.dataset = []
        for split in (12, 20):
            rgb = np.full((32, 32, 3), [20, 30, 210], dtype=np.uint8)
            rgb[:, :split] = [220, 30, 20]
            self.dataset.append((Image.fromarray(rgb), torch.tensor(0), torch.zeros(2)))

    def tearDown(self):
        self.temporary.cleanup()

    def build(self, mode, filename, extractor=None, negative=False):
        builder_class = GlobalPaletteBuilder if mode == "global" else RegionalPaletteBuilder
        builder = builder_class(ToyCritic().eval(), self.cfg, ["example"], seed=42)
        if negative:
            def negative_drops(**kwargs):
                k = int(kwargs["color_labels"].max()) + 1
                return -np.ones(k, dtype=np.float32), np.ones(k) / k
            builder.compute_global_color_drops = negative_drops
        output = self.root / filename
        kwargs = dict(dataset=self.dataset, output_path=output, palette_k=2, global_k=2,
                      sample_size=100, max_images_per_class=2, max_pixels_per_image=100)
        if mode == "global":
            kwargs.update(topk_colors=2, max_pixels_per_class=200)
        else:
            kwargs.update(k_colors_per_sp=2, max_pixels_per_bucket=200,
                          extractor=extractor or SuperpixelPaletteExtractor(n_segments=8, n_clusters=2))
        builder.build(**kwargs)
        return output

    def assert_valid_palette(self, output):
        palettes = load_prototypes(output)
        self.assertIn("example", palettes)
        palette = palettes["example"]
        self.assertTrue(np.isfinite(palette.centers_lab).all())
        self.assertTrue(np.isfinite(palette.weights).all())
        self.assertTrue((palette.weights >= 0).all())
        np.testing.assert_allclose(palette.weights.sum(), 1.0, atol=1e-6)

    def test_global_and_regional_build_and_share_frozen_reference(self):
        global_output = self.build("global", "global.npz")
        regional_output = self.build("regional", "regional.npz")
        self.assert_valid_palette(global_output)
        self.assert_valid_palette(regional_output)
        with np.load(global_output) as global_data, np.load(regional_output) as regional_data:
            for suffix in ("frequency_centers", "frequency_weights", "frequency_source_indices"):
                np.testing.assert_allclose(global_data[f"example_{suffix}"], regional_data[f"example_{suffix}"])
            np.testing.assert_array_equal(global_data["example_frequency_source_indices"], [0, 1])

    def test_region_count_cannot_change_class_frequency(self):
        first = self.build("regional", "one.npz", StripeExtractor(1))
        second = self.build("regional", "four.npz", StripeExtractor(4))
        with np.load(first) as a, np.load(second) as b:
            np.testing.assert_allclose(a["example_frequency_weights"], b["example_frequency_weights"])
            np.testing.assert_allclose(a["example_frequency_centers"], b["example_frequency_centers"])

    def test_non_supportive_global_images_do_not_create_palette(self):
        output = self.build("global", "negative_global.npz", negative=True)
        self.assertEqual(load_prototypes(output), {})
        with np.load(output) as data:
            np.testing.assert_array_equal(data["contributing_image_counts"], [0])
            np.testing.assert_array_equal(data["example_frequency_source_indices"], [0, 1])

    def test_non_supportive_regions_do_not_create_negative_weights(self):
        output = self.build("regional", "negative_regional.npz", negative=True)
        self.assertEqual(load_prototypes(output), {})
        with np.load(output) as data:
            np.testing.assert_array_equal(data["contributing_image_counts"], [0])

    def test_regional_sampling_preserves_selected_color_mass_and_pixel_budget(self):
        sampled_counts = []

        def checked_sampling(**kwargs):
            samples, weights = collect_weighted_lab_samples(**kwargs)
            sampled_counts.append(len(samples))
            self.assertLessEqual(len(samples), kwargs["max_pixels"])
            if len(samples):
                self.assertTrue((weights > 0).all())
                np.testing.assert_allclose(weights.sum(), kwargs["seg_weights"].sum(), rtol=1e-5)
            return samples, weights

        with patch("emotion_pipeline.palette_transfer.prototype_palette.collect_weighted_lab_samples", checked_sampling):
            self.build("regional", "sampling.npz", StripeExtractor(4))
        self.assertEqual(len(sampled_counts), 8)  # two images, four regions each
        self.assertLessEqual(sum(sampled_counts[:4]), 100)
        self.assertLessEqual(sum(sampled_counts[4:]), 100)


if __name__ == "__main__":
    unittest.main()
