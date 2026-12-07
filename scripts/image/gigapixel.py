"""Frequency-locked gigapixel merge, feathered tiling and pyramid builder CLI."""

import argparse
import json
from pathlib import Path
import sys

from PIL import Image
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from unrender.core.io import save_image
from unrender.core.reference import reference_rgb
from unrender.look.gigapixel import (
    DEFAULT_LOWPASS_SIGMA,
    MergeGate,
    band_energy,
    build_pyramid,
    command_tile_provider,
    merge_frequency_locked,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("merge", help="Frequency-lock merge a generated tile onto a parent crop")
    m.add_argument("parent", type=Path)
    m.add_argument("generated", type=Path)
    m.add_argument("--sigma-px", type=float, default=DEFAULT_LOWPASS_SIGMA)
    m.add_argument("--strength", type=float, default=1.0)
    m.add_argument("--no-align", action="store_true")
    m.add_argument("--no-tone-lut", action="store_true")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--metrics", type=Path)

    py = sub.add_parser("pyramid", help="Build a hierarchical frequency-locked gigapixel pyramid")
    py.add_argument("source", type=Path)
    py.add_argument("--out-dir", type=Path, required=True)
    py.add_argument("--target-long-edge", type=int, default=4096)
    py.add_argument("--scale-per-level", type=float, default=2.0)
    py.add_argument("--tile-size", type=int, default=1024)
    py.add_argument("--overlap", type=int, default=128)
    py.add_argument("--sigma-px", type=float, default=DEFAULT_LOWPASS_SIGMA)
    py.add_argument("--provider-cmd", help="Shell command template using {tile} and {out}")
    py.add_argument("--provider-label", default="deterministic-multiband")

    ins = sub.add_parser("inspect", help="Measure 3-band spatial frequency energy of an image")
    ins.add_argument("image", type=Path)

    a = p.parse_args()
    if a.cmd == "merge":
        parent = np.asarray(reference_rgb(a.parent, short_edge=None))
        gen = np.asarray(Image.open(a.generated).convert("RGB"))
        merged, metrics = merge_frequency_locked(
            parent,
            gen,
            sigma_px=a.sigma_px,
            align=not a.no_align,
            match_tone=not a.no_tone_lut,
            strength=a.strength,
        )
        save_image(a.out, merged)
        if a.metrics:
            a.metrics.parent.mkdir(parents=True, exist_ok=True)
            a.metrics.write_text(json.dumps(metrics, indent=2) + "\n")
        print(json.dumps(metrics, indent=2))
    elif a.cmd == "pyramid":
        src = np.asarray(reference_rgb(a.source, short_edge=None))
        provider = command_tile_provider(a.provider_cmd) if a.provider_cmd else None
        label = a.provider_label if not a.provider_cmd else f"cmd:{a.provider_label}"
        manifest = build_pyramid(
            src,
            a.out_dir,
            target_long_edge=a.target_long_edge,
            scale_per_level=a.scale_per_level,
            tile_size=a.tile_size,
            overlap=a.overlap,
            sigma_px=a.sigma_px,
            tile_provider=provider,
            provider_label=label,
            gate=MergeGate(),
        )
        print(json.dumps({k: v for k, v in manifest.items() if k != "levels"}, indent=2))
        print(f"Built {len(manifest['levels'])} pyramid levels in {a.out_dir}")
    elif a.cmd == "inspect":
        img = np.asarray(reference_rgb(a.image, short_edge=None))
        print(json.dumps(band_energy(img), indent=2))


if __name__ == "__main__":
    main()
