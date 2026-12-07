"""Full-RGB de-lit PBR material extraction (albedo, normal, roughness, height) and relight auditing.

Replaces 1-channel grayscale luminance-only pigment tiles with physically calibrated,
chromaticity-preserving 4-map PBR bundles carrying source texel provenance so UV-Jacobian
audits can distinguish true source resolution from inflated UV canvas resolution.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from unrender.core.labels import mask_plane
from unrender.look.gigapixel import band_energy
from unrender.look.pigment import overlap_tile

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Convert display sRGB [0, 1] or uint8 [0, 255] to scene-linear Rec.709 float32."""
    arr = np.asarray(srgb)
    if np.issubdtype(arr.dtype, np.integer):
        x = arr.astype(np.float32) / 255.0
    else:
        x = arr.astype(np.float32, copy=False)
        if x.max() > 1.5:
            x = x / 255.0
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Convert scene-linear Rec.709 float32 to display sRGB float32 in [0, 1]."""
    x = np.clip(np.asarray(linear, dtype=np.float32), 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055).astype(np.float32)


def delight_rgb(
    linear_rgb: np.ndarray,
    sigma_px: float = 48.0,
    *,
    valid=None,
    strength: float = 1.0,
    despike_percentile: float | None = 99.2,
    gain_bounds: tuple[float, float] = (0.25, 4.0),
) -> tuple[np.ndarray, dict[str, float]]:
    """De-light a linear RGB swatch by dividing out slow illumination while preserving RGB chromaticity."""
    rgb = np.asarray(linear_rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or sigma_px <= 0:
        raise ValueError("Expected HxWx3 linear RGB array and positive sigma_px")
    if not np.isfinite(rgb).all():
        raise ValueError("Linear RGB swatch contains non-finite values")

    mask = np.ones(rgb.shape[:2], dtype=bool) if valid is None else mask_plane(valid)
    if mask.shape != rgb.shape[:2] or not mask.any():
        raise ValueError("valid mask must match swatch spatial shape and be nonempty")

    lum = np.maximum(rgb @ LUMA, 1e-5).astype(np.float32)
    if mask.all():
        illum = cv2.GaussianBlur(lum, (0, 0), sigma_px, borderType=cv2.BORDER_REPLICATE)
    else:
        w = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma_px, borderType=cv2.BORDER_REPLICATE)
        b = cv2.GaussianBlur(np.where(mask, lum, 0.0), (0, 0), sigma_px, borderType=cv2.BORDER_REPLICATE)
        illum = b / np.maximum(w, 1e-8)

    mean_lum = float(np.median(lum[mask]))
    ratio = mean_lum / np.maximum(illum, 1e-4)
    gain = np.clip(np.power(ratio, strength), gain_bounds[0], gain_bounds[1])
    albedo = np.where(mask[..., None], rgb * gain[..., None], mean_lum)

    despiked_frac = 0.0
    if despike_percentile is not None and 50.0 < despike_percentile < 100.0:
        a_lum = np.maximum(albedo @ LUMA, 1e-5)
        thresh = float(np.percentile(a_lum[mask], despike_percentile))
        excess = a_lum > thresh
        if np.any(excess & mask):
            despiked_frac = float(np.mean(excess & mask))
            # Soft knee preserves colour ratio while pulling isolated specular spikes down.
            compressed = thresh + 0.25 * (a_lum - thresh)
            scale = np.where(excess, compressed / a_lum, 1.0)
            albedo = albedo * scale[..., None]

    albedo = np.clip(albedo, 0.0, 1.0).astype(np.float32)
    out_lum = albedo @ LUMA
    out_illum = cv2.GaussianBlur(out_lum, (0, 0), sigma_px, borderType=cv2.BORDER_REPLICATE)
    stats = {
        "sigma_px": float(sigma_px),
        "input_illum_cv": float(np.std(illum[mask]) / max(float(np.mean(illum[mask])), 1e-6)),
        "output_illum_cv": float(np.std(out_illum[mask]) / max(float(np.mean(out_illum[mask])), 1e-6)),
        "mean_luminance": float(np.mean(out_lum[mask])),
        "despiked_fraction": despiked_frac,
    }
    return albedo, stats


def height_from_albedo(
    linear_rgb: np.ndarray,
    *,
    micro_sigma: float = 1.0,
    macro_sigma: float = 24.0,
) -> np.ndarray:
    """Estimate a zero-drift [0, 1] relief height map from band-passed log-luminance."""
    rgb = np.asarray(linear_rgb, dtype=np.float32)
    lum = np.maximum(rgb @ LUMA, 1e-4)
    log_y = np.log(lum)
    smooth = cv2.GaussianBlur(log_y, (0, 0), micro_sigma, borderType=cv2.BORDER_REPLICATE)
    macro = cv2.GaussianBlur(log_y, (0, 0), macro_sigma, borderType=cv2.BORDER_REPLICATE)
    band = smooth - macro
    p02, p98 = np.percentile(band, (2.0, 98.0))
    span = max(float(p98 - p02), 1e-4)
    return np.clip((band - p02) / span, 0.0, 1.0).astype(np.float32)


def normal_from_height(
    height: np.ndarray,
    *,
    physical_size_m: float = 0.25,
    height_scale_m: float = 0.002,
    convention: str = "opengl",
) -> np.ndarray:
    """Compute physically scaled unit tangent-space normals encoded to uint8 RGB."""
    if convention not in ("opengl", "directx"):
        raise ValueError("convention must be 'opengl' (+Y up) or 'directx' (-Y down)")
    if physical_size_m <= 0 or height_scale_m < 0:
        raise ValueError("physical_size_m must be positive and height_scale_m non-negative")
    h = np.asarray(height, dtype=np.float32)
    if h.ndim != 2:
        raise ValueError("Expected 2D height map")
    texel_m = physical_size_m / max(h.shape)
    # Scharr kernel has derivative sum 32 across pixel spacing 2 -> divide by 32*texel_m.
    scale = height_scale_m / max(32.0 * texel_m, 1e-7)
    dx = cv2.Scharr(h, cv2.CV_32F, 1, 0, borderType=cv2.BORDER_REPLICATE) * scale
    dy = cv2.Scharr(h, cv2.CV_32F, 0, 1, borderType=cv2.BORDER_REPLICATE) * scale
    # Image y increases downward; OpenGL tangent +Y points upward -> flip dy sign.
    nx = -dx
    ny = dy if convention == "opengl" else -dy
    nz = np.ones_like(nx, dtype=np.float32)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz)
    n = np.stack((nx / norm, ny / norm, nz / norm), axis=-1)
    return np.clip(np.rint((0.5 + 0.5 * n) * 255.0), 0, 255).astype(np.uint8)


def roughness_from_surface(
    linear_rgb: np.ndarray,
    height: np.ndarray,
    *,
    roughness_range: tuple[float, float] = (0.30, 0.85),
) -> np.ndarray:
    """Derive a physically varied roughness map from micro-cavity depth and local surface variance."""
    r_min, r_max = roughness_range
    if not (0.0 <= r_min < r_max <= 1.0):
        raise ValueError("Expected 0 <= r_min < r_max <= 1")
    h = np.clip(np.asarray(height, dtype=np.float32), 0.0, 1.0)
    lum = np.maximum(np.asarray(linear_rgb, dtype=np.float32) @ LUMA, 1e-5)
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REPLICATE)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REPLICATE)
    grad = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 2.5, borderType=cv2.BORDER_REPLICATE)
    g95 = max(float(np.percentile(grad, 95.0)), 1e-5)
    micro_rough = np.clip(grad / g95, 0.0, 1.0)
    # Recessed cavities (low height) trap light and scatter diffusely -> higher roughness.
    cavity = 1.0 - h
    raw = 0.65 * cavity + 0.35 * micro_rough
    rough = r_min + (r_max - r_min) * np.clip(raw, 0.0, 1.0)
    return np.clip(np.rint(rough * 255.0), 0, 255).astype(np.uint8)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_pbr_set(
    image,
    *,
    is_linear: bool = False,
    sigma_px: float = 48.0,
    valid=None,
    overlap_xy: tuple[int, int] | None = None,
    physical_size_m: float = 0.25,
    height_scale_m: float = 0.002,
    roughness_range: tuple[float, float] = (0.30, 0.85),
    source_px: tuple[int, int] | None = None,
    out_dir: str | Path | None = None,
    name: str = "material",
) -> dict:
    """Extract a seamless, de-lit 4-map RGB PBR bundle with source texel provenance."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    linear = arr[..., :3].astype(np.float32) if is_linear else srgb_to_linear(arr[..., :3])
    src_h, src_w = linear.shape[:2]
    truth_size = tuple(source_px) if source_px is not None else (src_w, src_h)

    albedo_lin, delight_stats = delight_rgb(linear, sigma_px=sigma_px, valid=valid)
    height = height_from_albedo(albedo_lin, macro_sigma=min(sigma_px * 0.5, 32.0))
    normal_u8 = normal_from_height(
        height, physical_size_m=physical_size_m, height_scale_m=height_scale_m
    )
    rough_u8 = roughness_from_surface(albedo_lin, height, roughness_range=roughness_range)
    albedo_srgb = np.clip(np.rint(linear_to_srgb(albedo_lin) * 255.0), 0, 255).astype(np.uint8)
    height_u16 = np.clip(np.rint(height * 65535.0), 0, 65535).astype(np.uint16)

    if overlap_xy is not None:
        albedo_srgb = overlap_tile(albedo_srgb, overlap_xy)
        rough_u8 = overlap_tile(rough_u8, overlap_xy)
        height_f = overlap_tile(height, overlap_xy)
        height_u16 = np.clip(np.rint(height_f * 65535.0), 0, 65535).astype(np.uint16)
        # Recompute normals from the wrapped height so tangent vectors stay unit-length across seams.
        normal_u8 = normal_from_height(
            height_f, physical_size_m=physical_size_m, height_scale_m=height_scale_m
        )

    out_h, out_w = albedo_srgb.shape[:2]
    manifest = {
        "schema": "unrender.pbr.v1",
        "name": name,
        "canvas_px": [out_w, out_h],
        "source_px": [int(truth_size[0]), int(truth_size[1])],
        "physical_size_m": float(physical_size_m),
        "height_scale_m": float(height_scale_m),
        "roughness_range": [float(roughness_range[0]), float(roughness_range[1])],
        "delight": delight_stats,
        "bands": band_energy(albedo_srgb),
        "maps": {},
    }

    if out_dir is not None:
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        files = {
            "albedo": (root / f"{name}-albedo.png", Image.fromarray(albedo_srgb, mode="RGB")),
            "normal": (root / f"{name}-normal.png", Image.fromarray(normal_u8, mode="RGB")),
            "roughness": (root / f"{name}-roughness.png", Image.fromarray(rough_u8, mode="L")),
            "height": (root / f"{name}-height.png", Image.fromarray(height_u16, mode="I;16")),
        }
        for key, (path, pil_img) in files.items():
            pil_img.save(path)
            manifest["maps"][key] = {
                "file": path.name,
                "sha256": _sha256_file(path),
            }
        (root / f"{name}-pbr.json").write_text(json.dumps(manifest, indent=2) + "\n")

    return {
        "albedo": albedo_srgb,
        "normal": normal_u8,
        "roughness": rough_u8,
        "height": height_u16,
        "manifest": manifest,
    }


def relight_response_audit(
    lit_a_rgb,
    lit_b_rgb,
    *,
    mask: np.ndarray | None = None,
    min_directional_rms: float = 6.0,
) -> dict[str, float | bool]:
    """Audit a 90-degree sun-swing relight pair: real PBR responds; baked photos stay frozen."""
    a = np.asarray(lit_a_rgb, dtype=np.float32)
    b = np.asarray(lit_b_rgb, dtype=np.float32)
    if a.shape != b.shape or a.ndim != 3 or a.shape[2] < 3:
        raise ValueError("Expected matching HxWx3 RGB renders for relight audit")
    ya = a[..., :3] @ LUMA
    yb = b[..., :3] @ LUMA
    m = np.ones(ya.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if not m.any():
        raise ValueError("Empty mask in relight_response_audit")

    # Normalize global exposure difference so pure brightness scaling cannot spoof directional relight.
    scale = float(np.mean(ya[m]) / max(float(np.mean(yb[m])), 1e-4))
    yb_norm = yb * scale
    diff = ya - yb_norm
    directional_rms = float(np.sqrt(np.mean(diff[m] ** 2)))
    # Local shading gradient correlation: when sun swings 90 deg, directional gradients rotate.
    gxa = cv2.Sobel(ya, cv2.CV_32F, 1, 0, ksize=3)
    gxb = cv2.Sobel(yb_norm, cv2.CV_32F, 1, 0, ksize=3)
    va = gxa[m] - gxa[m].mean()
    vb = gxb[m] - gxb[m].mean()
    denom = float(np.sqrt(np.sum(va * va) * np.sum(vb * vb)))
    grad_x_corr = float(np.sum(va * vb) / denom) if denom > 1e-6 else 1.0
    baked_suspected = directional_rms < min_directional_rms and grad_x_corr > 0.92
    return {
        "directional_rms": directional_rms,
        "exposure_scale": scale,
        "grad_x_corr": grad_x_corr,
        "passed": not baked_suspected,
        "baked_lighting_suspected": baked_suspected,
    }
