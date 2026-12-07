"""Audit screen-space UV-Jacobian Canvas vs. Truth texel density on a Blender scene."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from unrender.pipeline.common import argv
from unrender.review.inspect.scene import parser
from unrender.review.inspect.texel_density import run


if __name__ == "__main__":
    p = parser(__doc__)
    p.add_argument("--grid", type=int, default=160, help="short-edge ray sample grid density")
    p.add_argument("--threshold", type=float, default=1.0, help="minimum texels/pixel pass threshold")
    p.add_argument("--heatmap", type=Path, help="optional PNG heatmap output path")
    run(p.parse_args(argv()))
