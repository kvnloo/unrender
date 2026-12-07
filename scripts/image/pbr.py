"""Extract a seamless, full-RGB de-lit 4-map PBR bundle from a photo swatch or gigapixel tile."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from unrender.core.exr import read_exr
from unrender.core.reference import reference_rgb
from unrender.look.pbr import extract_pbr_set


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("swatch", type=Path, help="Rectified display image or linear EXR")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--name", default="material")
    p.add_argument("--sigma-px", type=float, default=48.0)
    p.add_argument("--mask", type=Path, help="Optional valid-pixel mask")
    p.add_argument("--overlap-xy", nargs=2, type=int, metavar=("OX", "OY"))
    p.add_argument("--physical-size-m", type=float, default=0.25)
    p.add_argument("--height-scale-m", type=float, default=0.002)
    p.add_argument("--roughness-range", nargs=2, type=float, default=(0.30, 0.85))
    p.add_argument("--source-px", nargs=2, type=int, metavar=("W", "H"),
                   help="True independent source pixel dimensions (before any upscaling)")
    a = p.parse_args()

    is_linear = a.swatch.suffix.lower() == ".exr"
    img = read_exr(a.swatch) if is_linear else np.asarray(reference_rgb(a.swatch, short_edge=None))
    result = extract_pbr_set(
        img,
        is_linear=is_linear,
        sigma_px=a.sigma_px,
        valid=a.mask,
        overlap_xy=tuple(a.overlap_xy) if a.overlap_xy else None,
        physical_size_m=a.physical_size_m,
        height_scale_m=a.height_scale_m,
        roughness_range=tuple(a.roughness_range),
        source_px=tuple(a.source_px) if a.source_px else None,
        out_dir=a.out_dir,
        name=a.name,
    )
    print(json.dumps(result["manifest"], indent=2))


if __name__ == "__main__":
    main()
