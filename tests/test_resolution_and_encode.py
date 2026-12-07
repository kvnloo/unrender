"""Unit tests for delivery resolution presets and 10-bit BT.709 H.264 mastering."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from unrender.camera.develop.io import encode_video
from unrender.core.resolution import DELIVERY_PRESETS, resolve_short_edge, working_size


class TestResolutionAndMastering(unittest.TestCase):
    def test_resolution_presets(self):
        self.assertEqual(resolve_short_edge("working"), 1000)
        self.assertEqual(resolve_short_edge("hd"), 1080)
        self.assertEqual(resolve_short_edge("2k"), 1440)
        self.assertEqual(resolve_short_edge("4k"), 2160)
        self.assertEqual(working_size((4000, 3000), "working"), (1333, 1000))
        self.assertEqual(working_size((4000, 3000), "4k"), (2880, 2160))
        # Upscaling allowed only when explicitly requested.
        self.assertEqual(working_size((800, 600), "4k"), (800, 600))
        self.assertEqual(working_size((800, 600), "4k", allow_upscale=True), (2880, 2160))
        self.assertIn("4k", DELIVERY_PRESETS)

    def test_encode_video_10bit_bt709_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for i in range(6):
                # Subtle dark gradient (where 8-bit bands and 10-bit shines)
                grad = np.linspace(12 + i, 44 + i, 128, dtype=np.uint8)
                frame = np.tile(grad[None, :], (96, 1))
                rgb = np.stack((frame, frame, np.clip(frame + 4, 0, 255)), axis=-1)
                Image.fromarray(rgb).save(root / f"{i:06d}.png")

            out10 = root / "cinema_10bit.mp4"
            encode_video(
                root / "%06d.png",
                out10,
                fps=24,
                crf=14,
                frames=6,
                pixel_format="yuv420p10le",
            )
            self.assertTrue(out10.is_file())
            probe = json.loads(
                subprocess.check_output(
                    [
                        "ffprobe",
                        "-v", "error",
                        "-select_streams", "v:0",
                        "-show_entries", "stream=pix_fmt,color_space,color_primaries,nb_frames,width,height",
                        "-of", "json",
                        str(out10),
                    ],
                    text=True,
                )
            )
            st = probe["streams"][0]
            self.assertEqual(st["pix_fmt"], "yuv420p10le")
            self.assertEqual(st["color_space"], "bt709")
            self.assertEqual(st["color_primaries"], "bt709")
            self.assertEqual(int(st["nb_frames"]), 6)
            self.assertEqual((int(st["width"]), int(st["height"])), (128, 96))


if __name__ == "__main__":
    unittest.main()
