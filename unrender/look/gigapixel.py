"""Hierarchical frequency-locked gigapixel refinement, feathered tiling and pyramid manifests.

Every physical material lives across three spatial frequency bands:
  - Bass (sigma >= 32-64 px): macro silhouette, lighting gradients and global colour.
  - Midrange (4-48 px): physical cloth weave, stone mineral grains, pores and feather barbs.
  - Treble (1-3 px): razor edges and micro-highlights.

Chaining sharp 4x super-resolution destroys midrange into crackle/colour drift; narrow
high-pass merges (sigma <= 5 px) strip away the 4-48 px midrange. Locking only ultra-low
frequencies from the parent (sigma_px >= 32-64) while taking the aligned, tone-matched
whole generative tile preserves both parent truth and real physical micro-matter.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter1d

Image.MAX_IMAGE_PIXELS = None

DEFAULT_LOWPASS_SIGMA = 48.0
MIN_SAFE_SIGMA = 24.0
DEFAULT_MID_BAND = (4.0, 32.0)
DEFAULT_TREBLE_SIGMA = 2.0


@dataclass(frozen=True)
class TileSpec:
    """One overlapping tile covering a core rectangle inside an image canvas."""

    index: int
    row: int
    col: int
    rows: int
    cols: int
    core_x0: int
    core_y0: int
    core_x1: int
    core_y1: int
    overlap: int
    tile_w: int
    tile_h: int


@dataclass(frozen=True)
class MergeGate:
    """Acceptance thresholds guarding against geometric drift, tone shift and mid-band loss."""

    max_bass_mae: float = 4.0
    max_channel_drift: float = 3.0
    max_shift_px: float = 16.0
    min_mid_band_gain: float = 0.85


def _as_float_rgb(image) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {arr.shape}")
    arr = arr[..., :3].astype(np.float32, copy=False)
    if arr.max() <= 1.0 and np.issubdtype(np.asarray(image).dtype, np.floating):
        arr = arr * 255.0
    return np.ascontiguousarray(arr)


def _luma(rgb_f32: np.ndarray) -> np.ndarray:
    return (
        0.2126 * rgb_f32[..., 0]
        + 0.7152 * rgb_f32[..., 1]
        + 0.0722 * rgb_f32[..., 2]
    ).astype(np.float32)


def band_energy(
    image,
    *,
    mid_band: tuple[float, float] = DEFAULT_MID_BAND,
    treble_sigma: float = DEFAULT_TREBLE_SIGMA,
) -> dict[str, float | list[float]]:
    """Measure luminance energy in bass, midrange (material weave/grain) and treble bands."""
    rgb = _as_float_rgb(image)
    y = _luma(rgb)
    lo_s, hi_s = mid_band
    if not (0 < treble_sigma <= lo_s < hi_s):
        raise ValueError("Expected 0 < treble_sigma <= mid_band[0] < mid_band[1]")
    lp_treble = cv2.GaussianBlur(y, (0, 0), treble_sigma, borderType=cv2.BORDER_REPLICATE)
    lp_lo = cv2.GaussianBlur(y, (0, 0), lo_s, borderType=cv2.BORDER_REPLICATE)
    lp_hi = cv2.GaussianBlur(y, (0, 0), hi_s, borderType=cv2.BORDER_REPLICATE)
    treble = y - lp_treble
    mid = lp_lo - lp_hi
    return {
        "bass_std": float(np.std(lp_hi)),
        "mid_rms": float(np.sqrt(np.mean(mid * mid))),
        "treble_rms": float(np.sqrt(np.mean(treble * treble))),
        "channel_mean": [float(rgb[..., c].mean()) for c in range(3)],
    }


def align_tile(
    parent_rgb,
    candidate_rgb,
    *,
    max_shift_px: float = 16.0,
    refine_ecc: bool = True,
) -> tuple[np.ndarray, dict[str, float | bool]]:
    """Sub-pixel register candidate_rgb onto parent_rgb via phase correlation + optional ECC."""
    parent = _as_float_rgb(parent_rgb)
    cand = _as_float_rgb(candidate_rgb)
    h, w = parent.shape[:2]
    if cand.shape[:2] != (h, w):
        cand = cv2.resize(cand, (w, h), interpolation=cv2.INTER_LANCZOS4)

    p_gray = _luma(parent)
    c_gray = _luma(cand)
    # Use a zero-mean bandpass structure image so slow macro lighting gradients
    # (DC/bass) and pure micro-texture additions never hijack the phase peak.
    p_struct = cv2.GaussianBlur(p_gray, (0, 0), 2.0, borderType=cv2.BORDER_REPLICATE) - cv2.GaussianBlur(
        p_gray, (0, 0), 16.0, borderType=cv2.BORDER_REPLICATE
    )
    c_struct = cv2.GaussianBlur(c_gray, (0, 0), 2.0, borderType=cv2.BORDER_REPLICATE) - cv2.GaussianBlur(
        c_gray, (0, 0), 16.0, borderType=cv2.BORDER_REPLICATE
    )
    win = cv2.createHanningWindow((w, h), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(c_struct, p_struct, win)
    dx, dy, response = float(dx), float(dy), float(response)

    if refine_ecc and math.hypot(dx, dy) <= max_shift_px and min(h, w) >= 32:
        warp = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 1e-4)
        try:
            # findTransformECC(template, input, warp) solves warp such that
            # warpAffine(input, warp, flags=WARP_INVERSE_MAP) aligns input -> template.
            # Pass (p_struct, c_struct) with initial (-dx, -dy) then negate back to forward warp!
            warp_inv = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], dtype=np.float32)
            _, refined = cv2.findTransformECC(
                p_struct, c_struct, warp_inv, cv2.MOTION_TRANSLATION, criteria
            )
            rx, ry = float(-refined[0, 2]), float(-refined[1, 2])
            if math.hypot(rx, ry) <= max_shift_px:
                dx, dy = rx, ry
        except cv2.error:
            pass

    shift_mag = math.hypot(dx, dy)
    clamped = shift_mag > max_shift_px
    if clamped:
        return cand, {
            "dx": dx,
            "dy": dy,
            "shift_px": shift_mag,
            "response": response,
            "clamped": True,
        }

    matrix = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
    warped = cv2.warpAffine(
        cand,
        matrix,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped, {
        "dx": dx,
        "dy": dy,
        "shift_px": shift_mag,
        "response": response,
        "clamped": False,
    }


def match_tone_lut(
    source_rgb,
    reference_rgb,
    *,
    smooth_sigma: float = 6.0,
) -> tuple[np.ndarray, dict[str, list[float]]]:
    """Match per-channel global tone via a smooth, monotonic 1D LUT (zero colour/blue drift)."""
    src = _as_float_rgb(source_rgb)
    ref = _as_float_rgb(reference_rgb)
    out = np.empty_like(src)
    before_drift: list[float] = []
    after_drift: list[float] = []
    grid = np.arange(256, dtype=np.float32)

    for c in range(3):
        s_ch = np.clip(src[..., c], 0.0, 255.0)
        r_ch = np.clip(ref[..., c], 0.0, 255.0)
        before_drift.append(float(s_ch.mean() - r_ch.mean()))

        s_hist, _ = np.histogram(s_ch, bins=256, range=(0.0, 256.0))
        r_hist, _ = np.histogram(r_ch, bins=256, range=(0.0, 256.0))
        s_cdf = np.cumsum(s_hist, dtype=np.float64)
        r_cdf = np.cumsum(r_hist, dtype=np.float64)
        s_cdf = s_cdf / max(s_cdf[-1], 1.0)
        r_cdf = r_cdf / max(r_cdf[-1], 1.0)

        lut = np.interp(s_cdf, r_cdf, grid).astype(np.float32)
        if smooth_sigma > 0:
            lut = gaussian_filter1d(lut, sigma=smooth_sigma, mode="nearest")
        # Enforce strict non-decreasing monotonicity so highlights never invert.
        lut = np.maximum.accumulate(np.clip(lut, 0.0, 255.0))
        mapped = np.interp(s_ch, grid, lut).astype(np.float32)
        # Remove residual mean offset left by smoothing at boundaries.
        mapped = np.clip(mapped + (r_ch.mean() - mapped.mean()), 0.0, 255.0)
        out[..., c] = mapped
        after_drift.append(float(mapped.mean() - r_ch.mean()))

    return out, {
        "before_channel_drift": before_drift,
        "after_channel_drift": after_drift,
    }


def merge_frequency_locked(
    parent_rgb,
    generated_rgb,
    *,
    sigma_px: float = DEFAULT_LOWPASS_SIGMA,
    align: bool = True,
    match_tone: bool = True,
    strength: float = 1.0,
    detail_mask: np.ndarray | None = None,
    gate: MergeGate | None = None,
) -> tuple[np.ndarray, dict]:
    """Merge a generative high-res tile onto a parent crop by locking ONLY bass (sigma_px).

    out = LP(parent, sigma_px) + strength * (aligned_tone_gen - LP(aligned_tone_gen, sigma_px))

    Set sigma_px >= 32-64 px so the full 4-48 px material midrange (cloth weave, granite
    crystals, feather barbs) transfers cleanly while silhouette and macro colour remain locked.
    """
    if sigma_px <= 0:
        raise ValueError("sigma_px must be positive")
    if not 0.0 <= strength <= 2.0:
        raise ValueError("strength must lie in [0, 2]")

    gate = gate or MergeGate()
    gen = _as_float_rgb(generated_rgb)
    parent = _as_float_rgb(parent_rgb)
    th, tw = gen.shape[:2]
    if parent.shape[:2] != (th, tw):
        parent = cv2.resize(parent, (tw, th), interpolation=cv2.INTER_LANCZOS4)

    align_info = {"dx": 0.0, "dy": 0.0, "shift_px": 0.0, "response": 1.0, "clamped": False}
    if align:
        gen, align_info = align_tile(parent, gen, max_shift_px=gate.max_shift_px)

    tone_info = {"before_channel_drift": [0.0, 0.0, 0.0], "after_channel_drift": [0.0, 0.0, 0.0]}
    if match_tone:
        gen, tone_info = match_tone_lut(gen, parent)

    lp_parent = cv2.GaussianBlur(parent, (0, 0), sigma_px, borderType=cv2.BORDER_REPLICATE)
    lp_gen = cv2.GaussianBlur(gen, (0, 0), sigma_px, borderType=cv2.BORDER_REPLICATE)
    merged = lp_parent + strength * (gen - lp_gen)

    if detail_mask is not None:
        m = np.asarray(detail_mask, dtype=np.float32)
        if m.ndim == 2:
            m = m[..., None]
        if m.shape[:2] != (th, tw):
            m = cv2.resize(m, (tw, th), interpolation=cv2.INTER_LINEAR)
            if m.ndim == 2:
                m = m[..., None]
        m = np.clip(m, 0.0, 1.0)
        merged = parent * (1.0 - m) + merged * m

    merged_u8 = np.clip(np.rint(merged), 0, 255).astype(np.uint8)
    merged_f = merged_u8.astype(np.float32)

    lp_merged = cv2.GaussianBlur(merged_f, (0, 0), sigma_px, borderType=cv2.BORDER_REPLICATE)
    bass_mae = float(np.mean(np.abs(lp_merged - lp_parent)))
    channel_drift = [float(merged_f[..., c].mean() - parent[..., c].mean()) for c in range(3)]
    max_drift = float(max(abs(v) for v in channel_drift))

    p_bands = band_energy(parent)
    m_bands = band_energy(merged_f)
    mid_gain = float(m_bands["mid_rms"] / max(p_bands["mid_rms"], 1e-4))

    reasons: list[str] = []
    if align_info["clamped"]:
        reasons.append(f"shift {align_info['shift_px']:.2f}px > {gate.max_shift_px}")
    if bass_mae > gate.max_bass_mae:
        reasons.append(f"bass_mae {bass_mae:.2f} > {gate.max_bass_mae}")
    if max_drift > gate.max_channel_drift:
        reasons.append(f"channel_drift {max_drift:.2f} > {gate.max_channel_drift}")
    if mid_gain < gate.min_mid_band_gain:
        reasons.append(f"mid_band_gain {mid_gain:.2f} < {gate.min_mid_band_gain}")

    metrics = {
        "sigma_px": float(sigma_px),
        "mid_band_risk": bool(sigma_px < MIN_SAFE_SIGMA),
        "bass_mae": bass_mae,
        "channel_drift_rgb": channel_drift,
        "max_channel_drift": max_drift,
        "parent_bands": p_bands,
        "merged_bands": m_bands,
        "mid_band_gain": mid_gain,
        "alignment": align_info,
        "tone_lut": tone_info,
        "accepted": len(reasons) == 0,
        "reject_reasons": reasons,
    }
    return merged_u8, metrics


def split_tiles(
    image,
    *,
    tile_size: int = 1024,
    overlap: int = 128,
) -> list[tuple[TileSpec, np.ndarray]]:
    """Split an image into overlapping replicate-padded tiles suitable for feathered stitching."""
    rgb = np.asarray(image)
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError("Expected HxWx3 RGB image")
    rgb = np.ascontiguousarray(rgb[..., :3])
    h, w = rgb.shape[:2]
    if tile_size < 64 or overlap < 4 or 2 * overlap >= tile_size:
        raise ValueError("Require tile_size >= 64, overlap >= 4 and 2 * overlap < tile_size")

    core_step = tile_size - 2 * overlap
    cols = max(1, math.ceil(w / core_step))
    rows = max(1, math.ceil(h / core_step))
    cw = math.ceil(w / cols)
    ch = math.ceil(h / rows)

    padded = cv2.copyMakeBorder(
        rgb, overlap, overlap + ch, overlap, overlap + cw, borderType=cv2.BORDER_REPLICATE
    )

    tiles: list[tuple[TileSpec, np.ndarray]] = []
    idx = 0
    for r in range(rows):
        y0 = r * ch
        y1 = min(h, (r + 1) * ch)
        th = (y1 - y0) + 2 * overlap
        for c in range(cols):
            x0 = c * cw
            x1 = min(w, (c + 1) * cw)
            tw = (x1 - x0) + 2 * overlap
            # In padded coordinates, canvas (0, 0) sits at (overlap, overlap).
            crop = padded[y0 : y0 + th, x0 : x0 + tw].copy()
            spec = TileSpec(
                index=idx,
                row=r,
                col=c,
                rows=rows,
                cols=cols,
                core_x0=x0,
                core_y0=y0,
                core_x1=x1,
                core_y1=y1,
                overlap=overlap,
                tile_w=tw,
                tile_h=th,
            )
            tiles.append((spec, crop))
            idx += 1
    return tiles


def _feather_ramp(length: int, band: int, *, mode: str = "cosine") -> np.ndarray:
    w = np.ones(length, dtype=np.float32)
    if band <= 0 or 2 * band >= length:
        return w
    t = np.linspace(0.0, 1.0, 2 * band + 2, dtype=np.float32)[1:-1]
    ramp = 0.5 - 0.5 * np.cos(np.pi * t) if mode == "cosine" else t
    w[: 2 * band] = ramp
    w[-2 * band :] = ramp[::-1]
    return w


def stitch_tiles(
    base_rgb,
    tiles: list[tuple[TileSpec, np.ndarray]],
    *,
    feather_mode: str = "cosine",
) -> tuple[np.ndarray, dict[str, float | int]]:
    """Feather-stitch accepted tiles onto base_rgb with zero-slope cosine ramps in overlaps."""
    if feather_mode not in ("cosine", "linear"):
        raise ValueError("feather_mode must be 'cosine' or 'linear'")
    base = _as_float_rgb(base_rgb)
    h, w = base.shape[:2]
    acc = np.zeros_like(base, dtype=np.float32)
    wsum = np.zeros((h, w, 1), dtype=np.float32)

    for spec, tile in tiles:
        t = _as_float_rgb(tile)
        if t.shape[:2] != (spec.tile_h, spec.tile_w):
            raise ValueError(
                f"Tile {spec.index} shape {t.shape[:2]} != expected {(spec.tile_h, spec.tile_w)}"
            )
        ov = spec.overlap
        wy = _feather_ramp(spec.tile_h, ov, mode=feather_mode).copy()
        wx = _feather_ramp(spec.tile_w, ov, mode=feather_mode).copy()
        # Keep full weight along outer image borders where padding lies outside the canvas.
        if spec.row == 0:
            wy[: 2 * ov] = 1.0
        if spec.row == spec.rows - 1:
            wy[-2 * ov :] = 1.0
        if spec.col == 0:
            wx[: 2 * ov] = 1.0
        if spec.col == spec.cols - 1:
            wx[-2 * ov :] = 1.0
        weight = (wy[:, None] * wx[None, :])[..., None]

        # Canvas coordinates covered by this padded tile:
        y0 = spec.core_y0 - ov
        x0 = spec.core_x0 - ov
        sy0 = max(0, -y0)
        sx0 = max(0, -x0)
        cy0 = y0 + sy0
        cx0 = x0 + sx0
        cy1 = min(h, y0 + spec.tile_h)
        cx1 = min(w, x0 + spec.tile_w)
        sy1 = sy0 + (cy1 - cy0)
        sx1 = sx0 + (cx1 - cx0)

        acc[cy0:cy1, cx0:cx1] += t[sy0:sy1, sx0:sx1] * weight[sy0:sy1, sx0:sx1]
        wsum[cy0:cy1, cx0:cx1] += weight[sy0:sy1, sx0:sx1]

    rest = np.clip(1.0 - wsum, 0.0, None)
    out = (acc + base * rest) / np.maximum(wsum + rest, 1e-8)
    out_u8 = np.clip(np.rint(out), 0, 255).astype(np.uint8)

    # Measure seam discontinuity across interior tile boundaries.
    seam_deltas: list[float] = []
    for spec, _ in tiles:
        if 0 < spec.core_x0 < w - 1:
            seam_deltas.append(
                float(np.mean(np.abs(out_u8[:, spec.core_x0].astype(np.float32) - out_u8[:, spec.core_x0 - 1].astype(np.float32))))
            )
        if 0 < spec.core_y0 < h - 1:
            seam_deltas.append(
                float(np.mean(np.abs(out_u8[spec.core_y0, :].astype(np.float32) - out_u8[spec.core_y0 - 1, :].astype(np.float32))))
            )

    return out_u8, {
        "tiles_stitched": len(tiles),
        "coverage_fraction": float(np.mean(wsum > 1e-4)),
        "mean_seam_step": float(np.mean(seam_deltas)) if seam_deltas else 0.0,
        "max_seam_step": float(np.max(seam_deltas)) if seam_deltas else 0.0,
    }


def frequency_detail_enhancer(
    tile_rgb: np.ndarray,
    _spec: TileSpec | None = None,
    *,
    mid_boost: float = 0.35,
    treble_boost: float = 0.15,
) -> np.ndarray:
    """Deterministic multi-band structure enhancer (offline reference provider, no hallucination)."""
    arr = _as_float_rgb(tile_rgb)
    lp_bass = cv2.GaussianBlur(arr, (0, 0), 24.0, borderType=cv2.BORDER_REPLICATE)
    lp_mid = cv2.GaussianBlur(arr, (0, 0), 3.0, borderType=cv2.BORDER_REPLICATE)
    mid = lp_mid - lp_bass
    treble = arr - lp_mid
    # Mild soft-clipping prevents ringing/crackle at sharp contrast edges.
    mid_clean = 36.0 * np.tanh(mid / 36.0)
    treble_clean = 24.0 * np.tanh(treble / 24.0)
    out = arr + mid_boost * mid_clean + treble_boost * treble_clean
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def command_tile_provider(cmd_template: str):
    """Wrap any external image-edit CLI (e.g. codex_tile.sh) as a gigapixel tile provider.

    cmd_template receives {tile}, {out}, {index}, {row}, {col} format arguments.
    """

    def provider(tile_rgb: np.ndarray, spec: TileSpec) -> np.ndarray:
        with TemporaryDirectory() as stage:
            td = Path(stage)
            in_path = td / f"tile_{spec.index:04d}.png"
            out_path = td / f"gen_{spec.index:04d}.png"
            Image.fromarray(tile_rgb).save(in_path)
            cmd = cmd_template.format(
                tile=str(in_path),
                out=str(out_path),
                index=spec.index,
                row=spec.row,
                col=spec.col,
            )
            subprocess.run(cmd, shell=True, check=True)
            if not out_path.is_file():
                raise FileNotFoundError(f"Tile provider did not produce {out_path}")
            return np.asarray(Image.open(out_path).convert("RGB"))

    return provider


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_pyramid(
    source_rgb,
    out_dir: str | Path,
    *,
    target_long_edge: int = 4096,
    scale_per_level: float = 2.0,
    tile_size: int = 1024,
    overlap: int = 128,
    sigma_px: float = DEFAULT_LOWPASS_SIGMA,
    tile_provider=None,
    provider_label: str = "deterministic-multiband",
    gate: MergeGate | None = None,
) -> dict:
    """Build a multi-level frequency-locked gigapixel pyramid with provenance manifest."""
    if scale_per_level <= 1.0:
        raise ValueError("scale_per_level must exceed 1.0")
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    provider = tile_provider or frequency_detail_enhancer
    gate = gate or MergeGate()

    current = np.clip(np.rint(_as_float_rgb(source_rgb)), 0, 255).astype(np.uint8)
    src_h, src_w = current.shape[:2]
    l0_path = out_root / f"L0_{max(src_w, src_h)}.png"
    Image.fromarray(current).save(l0_path)

    levels: list[dict] = [
        {
            "level": 0,
            "path": l0_path.name,
            "size": [src_w, src_h],
            "megapixels": round((src_w * src_h) / 1e6, 3),
            "provenance": "observed_source",
            "observed_area_fraction": 1.0,
            "bands": band_energy(current),
            "sha256": _sha256_file(l0_path),
        }
    ]

    level_idx = 0
    while max(current.shape[:2]) < target_long_edge:
        level_idx += 1
        h, w = current.shape[:2]
        long_edge = max(h, w)
        next_long = min(target_long_edge, int(round(long_edge * scale_per_level)))
        scale = next_long / long_edge
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))

        base = cv2.resize(current, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
        eff_tile = min(tile_size, max(64, min(nw, nh)))
        eff_overlap = min(overlap, max(4, eff_tile // 6))
        split = split_tiles(base, tile_size=eff_tile, overlap=eff_overlap)

        accepted_tiles: list[tuple[TileSpec, np.ndarray]] = []
        tile_reports: list[dict] = []
        for spec, crop in split:
            gen = provider(crop, spec)
            merged, metrics = merge_frequency_locked(
                crop,
                gen,
                sigma_px=sigma_px,
                align=True,
                match_tone=True,
                gate=gate,
            )
            tile_reports.append(
                {
                    "index": spec.index,
                    "row": spec.row,
                    "col": spec.col,
                    "accepted": metrics["accepted"],
                    "bass_mae": round(metrics["bass_mae"], 4),
                    "mid_band_gain": round(metrics["mid_band_gain"], 4),
                    "max_channel_drift": round(metrics["max_channel_drift"], 4),
                    "shift_px": round(metrics["alignment"]["shift_px"], 4),
                    "reject_reasons": metrics["reject_reasons"],
                }
            )
            if metrics["accepted"]:
                accepted_tiles.append((spec, merged))

        stitched, stitch_info = stitch_tiles(base, accepted_tiles, feather_mode="cosine")
        level_path = out_root / f"L{level_idx}_{max(nw, nh)}.png"
        Image.fromarray(stitched).save(level_path)
        obs_frac = min(1.0, (src_w * src_h) / max(nw * nh, 1))
        levels.append(
            {
                "level": level_idx,
                "path": level_path.name,
                "size": [nw, nh],
                "megapixels": round((nw * nh) / 1e6, 3),
                "provenance": f"frequency_locked:{provider_label}",
                "sigma_px": float(sigma_px),
                "observed_area_fraction": round(obs_frac, 5),
                "synthesized_area_fraction": round(1.0 - obs_frac, 5),
                "tiles_total": len(split),
                "tiles_accepted": len(accepted_tiles),
                "stitch": stitch_info,
                "bands": band_energy(stitched),
                "tiles": tile_reports,
                "sha256": _sha256_file(level_path),
            }
        )
        current = stitched

    manifest = {
        "schema": "unrender.gigapixel.v1",
        "source_size": [src_w, src_h],
        "final_size": [current.shape[1], current.shape[0]],
        "sigma_px": float(sigma_px),
        "provider": provider_label,
        "levels": levels,
    }
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
