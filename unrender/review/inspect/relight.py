"""Automated 90-degree sun-swing relight verification inside Blender Cycles.

Keeps camera, exposure and view transform locked while rotating directional sun light(s)
by 0, +90 and -90 degrees around world Z, proving that shadows and specular highlights
respond physically rather than staying baked into projected textures.
"""

from __future__ import annotations

import math
from pathlib import Path
from tempfile import TemporaryDirectory

import bpy
from mathutils import Euler, Matrix
import numpy as np

from unrender.pipeline import render
from unrender.pipeline.common import from_args
from .scene import write


def _load_png_rgb(path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(path), check_existing=False)
    try:
        w, h = int(img.size[0]), int(img.size[1])
        px = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        arr = px.reshape(h, w, 4)[::-1, :, :3]
        return np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    finally:
        bpy.data.images.remove(img)


def _save_rgb_png(rgb: np.ndarray, path: Path) -> None:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = rgb.shape[:2]
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., :3] = rgb[::-1, :, :].astype(np.float32) / 255.0
    img = bpy.data.images.new("_unrender_relight_sheet", width=w, height=h, alpha=False)
    try:
        img.pixels.foreach_set(rgba.ravel())
        img.filepath_raw = str(path)
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)


def _directional_response(a_u8: np.ndarray, b_u8: np.ndarray, min_rms: float = 5.0) -> dict:
    luma = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    ya = a_u8.astype(np.float32) @ luma
    yb = b_u8.astype(np.float32) @ luma
    scale = float(ya.mean() / max(float(yb.mean()), 1e-4))
    yb_norm = yb * scale
    diff = ya - yb_norm
    rms = float(np.sqrt(np.mean(diff * diff)))
    # Finite-difference horizontal shading gradient correlation
    gxa = ya[:, 2:] - ya[:, :-2]
    gxb = yb_norm[:, 2:] - yb_norm[:, :-2]
    va = gxa - gxa.mean()
    vb = gxb - gxb.mean()
    denom = float(np.sqrt(np.sum(va * va) * np.sum(vb * vb)))
    corr = float(np.sum(va * vb) / denom) if denom > 1e-6 else 1.0
    baked = rms < min_rms and corr > 0.92
    return {
        "directional_rms": round(rms, 4),
        "exposure_scale": round(scale, 4),
        "grad_x_corr": round(corr, 4),
        "passed": not baked,
        "baked_lighting_suspected": baked,
    }


def audit(
    scene,
    *,
    angles_deg: tuple[float, ...] = (0.0, 90.0, -90.0),
    sheet_out: str | Path | None = None,
    min_rms: float = 5.0,
) -> dict:
    """Render locked camera across sun azimuth swings and quantify directional relight response."""
    suns = [obj for obj in scene.objects if obj.type == "LIGHT" and obj.data.type == "SUN" and not obj.hide_render]
    temp_sun = None
    if not suns:
        data = bpy.data.lights.new("Relight Probe Sun", "SUN")
        data.energy = 3.0
        data.angle = math.radians(1.5)
        temp_sun = bpy.data.objects.new("Relight Probe Sun", data)
        temp_sun.rotation_euler = Euler((math.radians(45.0), 0.0, math.radians(30.0)), "XYZ")
        scene.collection.objects.link(temp_sun)
        suns = [temp_sun]

    bpy.context.view_layer.update()
    saved_mats = {s: s.matrix_world.copy() for s in suns}
    renders: dict[float, np.ndarray] = {}
    try:
        with TemporaryDirectory() as stage:
            td = Path(stage)
            for idx, deg in enumerate(angles_deg):
                rot = Matrix.Rotation(math.radians(deg), 4, "Z")
                for s, orig in saved_mats.items():
                    s.matrix_world = rot @ orig
                bpy.context.view_layer.update()
                out_png = td / f"relight_{idx:02d}.png"
                render.still(scene, out_png)
                renders[deg] = _load_png_rgb(out_png)
    finally:
        for s, orig in saved_mats.items():
            s.matrix_world = orig
        if temp_sun is not None:
            ldata = temp_sun.data
            bpy.data.objects.remove(temp_sun, do_unlink=True)
            bpy.data.lights.remove(ldata)
        bpy.context.view_layer.update()

    base_deg = angles_deg[0]
    base_img = renders[base_deg]
    comparisons = {}
    all_passed = True
    for deg in angles_deg[1:]:
        stats = _directional_response(base_img, renders[deg], min_rms=min_rms)
        comparisons[f"{base_deg:+.0f}_vs_{deg:+.0f}"] = stats
        if not stats["passed"]:
            all_passed = False

    if sheet_out is not None:
        gap = 8
        h = base_img.shape[0]
        bar = np.full((h, gap, 3), 24, dtype=np.uint8)
        panels = []
        for i, deg in enumerate(angles_deg):
            if i > 0:
                panels.append(bar)
            panels.append(renders[deg])
        _save_rgb_png(np.concatenate(panels, axis=1), Path(sheet_out))

    return {
        "schema": "unrender.relight_test.v1",
        "camera": scene.camera.name,
        "suns_rotated": [s.name for s in suns],
        "angles_deg": list(angles_deg),
        "comparisons": comparisons,
        "passed": all_passed,
        "sheet": str(Path(sheet_out).resolve()) if sheet_out is not None else None,
    }


def run(a):
    scene, _, _ = from_args(a)
    data = audit(
        scene,
        angles_deg=tuple(a.angles),
        sheet_out=a.sheet,
        min_rms=a.min_rms,
    )
    return write(a.out, data)
