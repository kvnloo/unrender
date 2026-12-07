"""Run a 90-degree sun-swing relight test on a Blender scene to verify zero baked lighting."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from unrender.pipeline.common import argv
from unrender.review.inspect.scene import parser
from unrender.review.inspect.relight import run


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--angles", nargs="+", type=float, default=[0.0, 90.0, -90.0],
                   help="sun azimuth offsets in degrees (first angle is reference)")
    p.add_argument("--sheet", type=Path, help="optional side-by-side contact sheet PNG path")
    p.add_argument("--min-rms", type=float, default=5.0, help="minimum directional luminance RMS")
    run(p.parse_args(argv()))
