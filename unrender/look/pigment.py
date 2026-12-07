"""De-light rectified swatches and make seamless scalar texture tiles."""

import cv2
import numpy as np

from unrender.core.reference import as_rgb
from unrender.core.labels import mask_plane


def overlap_tile(swatch, overlap_xy):
    """Wrap a 2D scalar or 3D multi-channel swatch by cosine-blending opposite edges."""
    tile = np.asarray(swatch)
    if tile.ndim not in (2, 3):
        raise ValueError("Expected a 2D scalar or 3D multi-channel swatch")
    for axis, overlap in zip((1, 0), overlap_xy, strict=True):
        if not 2 <= overlap < tile.shape[axis] // 2:
            raise ValueError("Expected a blend at least two pixels wide and less than half the swatch")
        rows = np.moveaxis(tile, axis, -1)
        joined = rows[..., :-overlap].copy()
        # The seam lies inside the tile. At the wrap, consecutive texels are
        # still neighbours from the source. The cosine has zero slope at both ends.
        t = .5 - .5 * np.cos(np.linspace(0, np.pi, overlap))
        blend = rows[..., -overlap:] * (1 - t) + rows[..., :overlap] * t
        joined[..., :overlap] = np.rint(blend) if np.issubdtype(tile.dtype, np.integer) else blend
        tile = np.moveaxis(joined, -1, axis)
    return tile


def pigment(linear_swatch, sigma_px, strength=1, *, valid=None, overlap_xy=None):
    """Return a de-lit tile. Supply an (x,y) pixel overlap for a single-orientation photo tile."""
    lum = np.asarray(linear_swatch, np.float32)
    if lum.ndim == 3 and lum.shape[2] == 3:
        lum = cv2.cvtColor(lum, cv2.COLOR_RGB2GRAY)
    if lum.ndim != 2 or sigma_px <= 0:
        raise ValueError("expected scalar luminance or linear RGB and positive blur sigma in pixels")
    mask = np.ones_like(lum, dtype=bool) if valid is None else mask_plane(valid)
    if lum.shape != mask.shape or not np.isfinite(lum[mask]).all():
        raise ValueError("valid mask and finite swatch samples must agree")
    if mask.all():
        base = cv2.GaussianBlur(lum, (0, 0), sigma_px)
    else:
        weight = cv2.GaussianBlur(mask.astype("f"), (0, 0), sigma_px)
        blurred = cv2.GaussianBlur(np.where(mask, lum, 0), (0, 0), sigma_px)
        base = blurred / np.maximum(weight, 1e-8)
    ratio = np.where(mask, lum/np.maximum(.002, base), 1)
    signal = np.uint8(np.clip(.5 + strength*(ratio-1), 0, 1)*255)
    if overlap_xy is not None:
        return overlap_tile(signal, overlap_xy)
    tile = np.vstack((signal, signal[::-1]))
    return np.hstack((tile, tile[:, ::-1]))


def pigment_image(image, sigma_px, strength=1, *, valid=None):
    """Convert a display swatch using the case helper's gray-level power 2.2, or read a linear EXR."""
    from pathlib import Path
    if Path(image).suffix.lower() == ".exr":
        from unrender.core.exr import read_exr
        linear = read_exr(image)
    else:
        gray = cv2.cvtColor(np.asarray(as_rgb(image)), cv2.COLOR_RGB2GRAY)
        linear = (gray.astype(np.float32)/255)**2.2
    return pigment(linear, sigma_px, strength, valid=valid)
