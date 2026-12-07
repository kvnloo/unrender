"""Unit tests for full-RGB de-lit PBR extraction, 3-channel overlap tiling and relight audits."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from unrender.look.pbr import (
    delight_rgb,
    extract_pbr_set,
    linear_to_srgb,
    normal_from_height,
    relight_response_audit,
    srgb_to_linear,
)
from unrender.look.pigment import overlap_tile


class TestRGBDelightPBR(unittest.TestCase):
    def test_overlap_tile_supports_both_2d_and_3d_rgb(self):
        y, x = np.indices((64, 64), dtype=np.float32)
        scalar = np.uint8(128 + 60 * np.sin(x * 0.25) * np.cos(y * 0.25))
        t2 = overlap_tile(scalar, (8, 8))
        self.assertEqual(t2.shape, (56, 56))
        self.assertEqual(t2.dtype, np.uint8)

        rgb = np.stack((scalar, np.roll(scalar, 5, axis=1), np.roll(scalar, 5, axis=0)), axis=-1)
        t3 = overlap_tile(rgb, (8, 8))
        self.assertEqual(t3.shape, (56, 56, 3))
        self.assertEqual(t3.dtype, np.uint8)
        # Channel 0 must match scalar wrap identically.
        np.testing.assert_array_equal(t3[..., 0], t2)

    def test_delight_rgb_removes_sun_gradient_and_preserves_chromaticity(self):
        h, w = 192, 192
        y, x = np.indices((h, w), dtype=np.float32)
        # True coloured sandstone (warm ochre + cool quartz flecks)
        rng = np.random.default_rng(42)
        fleck = rng.normal(0.0, 0.03, size=(h, w)).astype(np.float32)
        true_albedo = np.stack(
            (
                np.clip(0.42 + fleck, 0.05, 0.9),
                np.clip(0.28 + fleck * 0.7, 0.05, 0.9),
                np.clip(0.14 + fleck * 0.4, 0.05, 0.9),
            ),
            axis=-1,
        )
        # Strong 2.4x diagonal lighting gradient across the swatch
        illum = 0.55 + 0.85 * ((x / w) * 0.7 + (y / h) * 0.3)
        lit = np.clip(true_albedo * illum[..., None], 0.0, 1.0)

        delit, stats = delight_rgb(lit, sigma_px=36.0, despike_percentile=None)
        # Illumination non-uniformity (CV) must collapse dramatically.
        self.assertLess(stats["output_illum_cv"], stats["input_illum_cv"] * 0.2)
        # Chromaticity ratio R/B must be preserved accurately (not collapsed to grayscale!).
        ratio_true = float(np.mean(true_albedo[..., 0] / true_albedo[..., 2]))
        ratio_delit = float(np.mean(delit[..., 0] / np.maximum(delit[..., 2], 1e-4)))
        self.assertAlmostEqual(ratio_delit, ratio_true, delta=0.05)

    def test_extract_pbr_set_writes_all_maps_and_provenance(self):
        y, x = np.indices((160, 160), dtype=np.float32)
        srgb = np.stack(
            (
                140 + 35 * np.sin(x * 0.35) + 25 * (x / 160.0),
                122 + 30 * np.cos(y * 0.35) + 22 * (x / 160.0),
                98 + 20 * np.sin((x + y) * 0.25) + 18 * (x / 160.0),
            ),
            axis=-1,
        ).clip(0, 255).astype(np.uint8)

        with tempfile.TemporaryDirectory() as td:
            res = extract_pbr_set(
                srgb,
                sigma_px=32.0,
                overlap_xy=(16, 16),
                physical_size_m=0.20,
                height_scale_m=0.003,
                roughness_range=(0.35, 0.80),
                source_px=(64, 64),
                out_dir=td,
                name="granite",
            )
            self.assertEqual(res["albedo"].shape, (144, 144, 3))
            self.assertEqual(res["normal"].shape, (144, 144, 3))
            self.assertEqual(res["roughness"].shape, (144, 144))
            self.assertEqual(res["height"].dtype, np.uint16)

            # Check normal vectors are unit-length with +Z pointing outward.
            n_vec = (res["normal"].astype(np.float32) / 255.0) * 2.0 - 1.0
            norms = np.linalg.norm(n_vec, axis=-1)
            self.assertLess(float(np.max(np.abs(norms - 1.0))), 0.03)
            self.assertGreater(float(np.min(n_vec[..., 2])), 0.2)

            # Check roughness spans the requested range and is non-flat.
            r_norm = res["roughness"].astype(np.float32) / 255.0
            self.assertGreaterEqual(float(r_norm.min()), 0.34)
            self.assertLessEqual(float(r_norm.max()), 0.81)
            self.assertGreater(float(r_norm.std()), 0.03)

            manifest = json.loads((Path(td) / "granite-pbr.json").read_text())
            self.assertEqual(manifest["source_px"], [64, 64])
            self.assertEqual(manifest["canvas_px"], [144, 144])
            for key in ("albedo", "normal", "roughness", "height"):
                self.assertTrue((Path(td) / manifest["maps"][key]["file"]).is_file())

    def test_relight_response_audit_distinguishes_pbr_from_baked_photo(self):
        y, x = np.indices((128, 128), dtype=np.float32)
        h = 0.5 + 0.5 * np.sin(x * 0.25) * np.cos(y * 0.20)
        n_u8 = normal_from_height(h, physical_size_m=0.5, height_scale_m=0.05)
        n = (n_u8.astype(np.float32) / 255.0) * 2.0 - 1.0

        # Physical PBR lit from +55 deg vs -55 deg sun
        l1 = np.array([0.82, 0.0, 0.57], dtype=np.float32)
        l2 = np.array([-0.82, 0.0, 0.57], dtype=np.float32)
        lit_a = np.clip((n @ l1).clip(0.1, 1.0)[..., None] * 220, 0, 255).astype(np.uint8)
        lit_b = np.clip((n @ l2).clip(0.1, 1.0)[..., None] * 220, 0, 255).astype(np.uint8)
        lit_a = np.repeat(lit_a, 3, axis=2)
        lit_b = np.repeat(lit_b, 3, axis=2)

        pbr_verdict = relight_response_audit(lit_a, lit_b)
        self.assertTrue(pbr_verdict["passed"])
        self.assertFalse(pbr_verdict["baked_lighting_suspected"])
        self.assertGreater(pbr_verdict["directional_rms"], 20.0)

        # Baked photo (just uniform exposure scale, shading direction never moves!)
        baked_b = np.clip(lit_a.astype(np.float32) * 0.85, 0, 255).astype(np.uint8)
        baked_verdict = relight_response_audit(lit_a, baked_b)
        self.assertFalse(baked_verdict["passed"])
        self.assertTrue(baked_verdict["baked_lighting_suspected"])

    def test_srgb_linear_roundtrip(self):
        vals = np.linspace(0, 255, 256, dtype=np.uint8)
        lin = srgb_to_linear(vals)
        back = np.rint(linear_to_srgb(lin) * 255.0).astype(np.uint8)
        np.testing.assert_array_equal(back, vals)


if __name__ == "__main__":
    unittest.main()
