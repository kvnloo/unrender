"""Read top-left, scene-linear RGB/depth EXRs and upright sRGB reference images.

RGB uses Rec.709 primaries; depth retains the renderer's units. Still and
ordered video outputs consume developed 8-bit RGB (x right, y down).
"""

import io
import os
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from PIL import Image

from unrender.core.exr import read_exr
from unrender.core.io import read_json as load_json
from unrender.core.io import write_json
from unrender.core.reference import reference_rgb
from unrender.core.resolution import WORKING_SHORT_EDGE, working_size

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def read_linear_frame(path, short_edge=WORKING_SHORT_EDGE, reference_size=None):
    """Read a linear EXR and resample radiance before any nonlinear camera operations."""
    rgb = read_exr(path)
    original = rgb.shape[:2]
    size = rgb.shape[1::-1]
    if short_edge is not None:
        size = working_size(size, short_edge)
    if reference_size is not None:
        w, h = reference_size
        # Compare at the coarser pitch, allowing one rounded output pixel.
        if abs(h / w - size[1] / size[0]) * min(w, size[0]) > 1:
            raise ValueError("Reference aspect ratio differs from EXR; register the images first")
        scale = min(1.0, w / size[0], h / size[1])
        size = tuple(max(1, round(n * scale)) for n in size)
    if size != rgb.shape[1::-1]:
        rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
    return rgb, original


def read_depth(path, shape, size=None):
    z = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if z is None or z.dtype != np.float32 or z.shape[:2] != shape:
        raise ValueError(f"Expected a float depth pass matching {shape} at {path}")
    z = z if z.ndim == 2 else z[..., 0]
    if size and z.shape[1::-1] != size:
        z = cv2.resize(z, size, interpolation=cv2.INTER_NEAREST)
    return z


def read_registered(raw, reference, short_edge):
    """Downsample both inputs to their common working grid, retaining the original EXR shape for depth."""
    ref = reference_rgb(reference, short_edge=None)
    linear, original = read_linear_frame(raw, short_edge, ref.size)
    size = linear.shape[1::-1]
    if ref.size != size:
        ref = ref.resize(size, Image.Resampling.LANCZOS)
    return linear, np.asarray(ref), original


def srgb(linear):
    x = np.maximum(linear, 0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def jpeg_roundtrip(rgb, tables, subsampling=2):
    with io.BytesIO() as stream:
        Image.fromarray(rgb).save(stream, format="JPEG", qtables=tables, subsampling=subsampling)
        stream.seek(0)
        return np.asarray(Image.open(stream).convert("RGB"))


def load_profile(path):
    """Resolve the optional grayscale scatter density map relative to the profile."""
    cfg = load_json(path)
    if cfg.get("density_map"):
        cfg["density_map"] = str((Path(path).resolve().parent / cfg["density_map"]).resolve())
    return cfg


def write_profile(path, cfg):
    """Keep lens asset paths portable when a fit saves a profile in another directory."""
    if cfg.get("density_map"):
        cfg = {**cfg, "density_map": os.path.relpath(cfg["density_map"], Path(path).resolve().parent)}
    write_json(path, cfg)


def encode_video(pattern, out, *, fps, crf=17, start=0, frames=None, tag_srgb=True, pixel_format="yuv420p"):
    """Encode numbered developed stills (printf pattern) as H.264, fps in Hz."""
    if fps <= 0 or (frames is not None and frames < 1):
        raise ValueError("Frame rate and frame count must be positive")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if frames is not None:
        for index in range(start, start + frames):
            path = Path(str(pattern) % index)
            if not path.is_file():
                raise FileNotFoundError(path)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-start_number",
        str(start),
        "-i",
        str(pattern),
    ]
    if frames is not None:
        cmd.extend(["-frames:v", str(frames)])
    # 4:2:0 needs even dimensions; preserve every working pixel on odd-sized frames.
    if pixel_format not in ("yuv420p", "yuv444p", "yuv420p10le", "yuv444p10le"):
        raise ValueError("Expected yuv420p, yuv444p, yuv420p10le or yuv444p10le")
    filters = ["pad=ceil(iw/2)*2:ceil(ih/2)*2"] if pixel_format.startswith("yuv420") else []
    profile_args = []
    if pixel_format == "yuv420p10le":
        profile_args = ["-profile:v", "high10"]
    elif pixel_format == "yuv444p10le":
        profile_args = ["-profile:v", "high444"]
    if tag_srgb:
        filters.extend(["scale=out_color_matrix=bt709:out_range=tv",
                        "setparams=range=limited:colorspace=bt709:color_primaries=bt709:color_trc=iec61966-2-1"])
        cmd.extend(
            [
                "-color_range",
                "tv",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "iec61966-2-1",
            ]
        )
    with NamedTemporaryFile(dir=out.parent, suffix=out.suffix, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        subprocess.run(
            [
                *cmd,
                *(["-vf", ",".join(filters)] if filters else []),
                "-c:v",
                "libx264",
                *profile_args,
                "-crf",
                str(crf),
                "-pix_fmt",
                pixel_format,
                "-movflags",
                "+faststart",
                str(tmp_path),
            ],
            check=True,
        )
        tmp_path.replace(out)
    finally:
        tmp_path.unlink(missing_ok=True)
