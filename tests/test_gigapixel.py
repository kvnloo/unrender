"""Unit tests for the 3-band frequency-locked gigapixel refinement engine."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from unrender.look.gigapixel import (
    band_energy,
    align_tile,
    build_pyramid,
    match_tone_lut,
    merge_frequency_locked,
    split_tiles,
    stitch_tiles,
)


def _synthetic_woven_cloth(h: int = 256, w: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Return (blurry_parent_u8, true_hi_res_weave_u8) with identical macro bass."""
    y, x = np.indices((h, w), dtype=np.float32)
    u, v = x / w, y / h
    # Slow macro cloth drape + warm/cool shading (bass, wavelength >> 100 px)
    fold = 0.55 + 0.22 * np.sin(u * 3.2 + v * 1.1) + 0.12 * np.cos(v * 2.8 - u * 0.9)
    bass = np.stack((175 * fold + 20, 152 * fold + 18, 125 * fold + 15), axis=-1)

    # Mid-band physical knit / stone grain (wavelength ~28 px -> lives squarely in 4-48 px band!)
    weave = (
        np.sin(x * 0.22) * 24.0
        + np.sin(y * 0.22) * 24.0
        + 14.0 * np.sin(x * 0.22) * np.sin(y * 0.22)
    )[..., None]

    # Fine treble fiber sheen (~2 px)
    rng = np.random.default_rng(7)
    treble = rng.normal(0.0, 4.0, size=(h, w, 1)).astype(np.float32)

    hi_res = np.clip(np.rint(bass + weave + treble), 0, 255).astype(np.uint8)
    # Simulate an optical low-res photo crop (diffraction/sensor blur removes midrange without aliasing)
    parent = cv2.GaussianBlur(hi_res, (0, 0), 18.0, borderType=cv2.BORDER_REPLICATE)
    return parent, hi_res


class TestGigapixelFrequencyLock(unittest.TestCase):
    def test_three_band_chord_sigma48_beats_trap_b_highpass(self):
        parent, hi_res = _synthetic_woven_cloth(256, 256)
        # Trap B: narrow high-pass sigma = 3 px erases the physical midrange weave.
        trap_b, m_trap = merge_frequency_locked(
            parent, hi_res, sigma_px=3.0, align=False, match_tone=False
        )
        # Breakthrough: sigma = 48 px locks only bass and keeps the full midrange weave.
        fixed, m_fix = merge_frequency_locked(
            parent, hi_res, sigma_px=48.0, align=False, match_tone=False
        )

        self.assertTrue(m_trap["mid_band_risk"])
        self.assertFalse(m_fix["mid_band_risk"])
        self.assertTrue(m_fix["accepted"])
        self.assertLess(m_fix["bass_mae"], 2.0)
        self.assertLess(m_fix["max_channel_drift"], 1.5)
        # Midrange energy under sigma=48 must vastly exceed sigma=3 Trap B!
        self.assertGreater(
            m_fix["merged_bands"]["mid_rms"],
            m_trap["merged_bands"]["mid_rms"] * 2.5,
        )
        self.assertGreater(m_fix["mid_band_gain"], 3.0)
        self.assertEqual(trap_b.shape, fixed.shape)

    def test_align_tile_recovers_subpixel_shift(self):
        _, img = _synthetic_woven_cloth(256, 256)
        # Add an asymmetric macro landmark so translation is uniquely defined.
        cv2.circle(img, (96, 120), 28, (235, 195, 130), -1)
        cv2.rectangle(img, (150, 50), (210, 175), (75, 95, 135), -1)
        # Shift candidate by (-2.5, +1.75) so align_tile must shift it by (+2.5, -1.75).
        shift = np.array([[1.0, 0.0, -2.5], [0.0, 1.0, 1.75]], dtype=np.float32)
        shifted = cv2.warpAffine(
            img, shift, (256, 256), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        aligned, info = align_tile(img, shifted, max_shift_px=12.0)
        self.assertFalse(info["clamped"])
        self.assertAlmostEqual(info["dx"], 2.5, delta=0.4)
        self.assertAlmostEqual(info["dy"], -1.75, delta=0.4)
        mae_before = float(np.mean(np.abs(img[24:-24, 24:-24].astype(np.float32) - shifted[24:-24, 24:-24])))
        mae_after = float(np.mean(np.abs(img[24:-24, 24:-24].astype(np.float32) - aligned[24:-24, 24:-24])))
        self.assertLess(mae_after, mae_before * 0.25)

    def test_tone_lut_eliminates_blue_channel_drift(self):
        parent, hi_res = _synthetic_woven_cloth(192, 192)
        drifted = hi_res.astype(np.float32)
        drifted[..., 2] = np.clip(drifted[..., 2] + 22.0, 0, 255)
        drifted[..., 0] = np.clip(drifted[..., 0] - 8.0, 0, 255)
        matched, stats = match_tone_lut(drifted, parent)
        self.assertGreater(abs(stats["before_channel_drift"][2]), 15.0)
        self.assertLess(abs(stats["after_channel_drift"][2]), 1.0)
        self.assertLess(abs(stats["after_channel_drift"][0]), 1.0)
        self.assertEqual(matched.shape, parent.shape)

    def test_split_and_stitch_tiles_exact_and_seamless(self):
        _, img = _synthetic_woven_cloth(320, 384)
        tiles = split_tiles(img, tile_size=160, overlap=24)
        self.assertGreaterEqual(len(tiles), 4)
        stitched, info = stitch_tiles(np.zeros_like(img), tiles, feather_mode="cosine")
        self.assertEqual(stitched.shape, img.shape)
        self.assertAlmostEqual(info["coverage_fraction"], 1.0, places=4)
        max_err = float(np.max(np.abs(stitched.astype(np.int32) - img.astype(np.int32))))
        self.assertLessEqual(max_err, 1.0)

        # Dropping one tile falls back seamlessly onto base without NaN or black hole.
        partial, pinfo = stitch_tiles(img, tiles[:-1], feather_mode="cosine")
        self.assertEqual(partial.shape, img.shape)
        self.assertLessEqual(float(np.max(np.abs(partial.astype(np.int32) - img.astype(np.int32)))), 1.0)
        self.assertLess(pinfo["coverage_fraction"], 1.0)

    def test_build_pyramid_writes_manifest_and_levels(self):
        parent, _ = _synthetic_woven_cloth(128, 128)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "pyr"
            manifest = build_pyramid(
                parent,
                out_dir,
                target_long_edge=512,
                scale_per_level=2.0,
                tile_size=192,
                overlap=24,
                sigma_px=32.0,
            )
            self.assertEqual(manifest["source_size"], [128, 128])
            self.assertEqual(manifest["final_size"], [512, 512])
            self.assertEqual(len(manifest["levels"]), 3)  # L0 128 -> L1 256 -> L2 512
            self.assertAlmostEqual(manifest["levels"][0]["observed_area_fraction"], 1.0)
            self.assertAlmostEqual(manifest["levels"][-1]["observed_area_fraction"], 1 / 16, places=4)
            mpath = out_dir / "manifest.json"
            self.assertTrue(mpath.is_file())
            loaded = json.loads(mpath.read_text())
            for lvl in loaded["levels"]:
                self.assertTrue((out_dir / lvl["path"]).is_file())
                self.assertEqual(len(lvl["sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
