"""Screen-space UV-Jacobian texel density audit separating Canvas Texels from Truth Texels.

Evaluates the exact 2x2 texture-to-screen Jacobian J = d(u, v) / d(px, py) across visible
camera rays (handling both UV-mapped meshes and Object-coordinate BOX projections), then
takes its smallest singular value min_sigma (texels per screen pixel in the worst oblique
or anisotropically stretched direction).

Reads optional provenance metadata (`source_px` custom property on bpy.types.Image or a
companion `*-pbr.json` manifest) so inflating a low-res swatch onto a giant 16K UV canvas
cannot fool the Truth Texel budget.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import bpy
from mathutils import Vector
import numpy as np

from unrender.pipeline.common import from_args
from .scene import write


def _singular_values_2x2(j00: float, j01: float, j10: float, j11: float) -> tuple[float, float]:
    """Exact (sigma_min, sigma_max) of a 2x2 Jacobian via closed-form SVD of J^T J."""
    a = j00 * j00 + j10 * j10
    b = j00 * j01 + j10 * j11
    c = j01 * j01 + j11 * j11
    tr = a + c
    disc = math.sqrt(max(0.0, (a - c) * (a - c) + 4.0 * b * b))
    s_max = math.sqrt(max(0.0, 0.5 * (tr + disc)))
    s_min = math.sqrt(max(0.0, 0.5 * (tr - disc)))
    return s_min, s_max


def _resolve_truth_px(image) -> tuple[int, int]:
    """Return independent source texel dimensions (w, h), reading PBR provenance if present."""
    canvas_w, canvas_h = int(image.size[0]), int(image.size[1])
    if "source_px" in image:
        sp = image["source_px"]
        if len(sp) == 2 and int(sp[0]) > 0 and int(sp[1]) > 0:
            return int(sp[0]), int(sp[1])

    filepath = bpy.path.abspath(image.filepath) if image.filepath else ""
    if filepath:
        p = Path(filepath)
        candidates = [p.with_suffix(".pbr.json")]
        stem = p.stem
        for suffix in ("-albedo", "-normal", "-roughness", "-height"):
            if stem.endswith(suffix):
                candidates.append(p.parent / f"{stem[:-len(suffix)]}-pbr.json")
        candidates.append(p.parent / f"{stem}-pbr.json")
        for cand in candidates:
            if cand.is_file():
                try:
                    data = json.loads(cand.read_text())
                    sp = data.get("source_px")
                    if isinstance(sp, (list, tuple)) and len(sp) == 2:
                        return int(sp[0]), int(sp[1])
                except (OSError, ValueError, TypeError):
                    pass
    return canvas_w, canvas_h


def _trace_vector_mapping(socket, default_obj):
    """Walk upstream from a TexImage Vector socket to identify UV vs Object/BOX mapping + scale."""
    scale = Vector((1.0, 1.0, 1.0))
    mode = "UV"
    coord_obj = default_obj
    visited = set()
    cur = socket
    while cur and cur.is_linked:
        link = cur.links[0]
        node = link.from_node
        if node in visited:
            break
        visited.add(node)
        if node.type == "VECT_MATH" and node.operation == "MULTIPLY":
            in0, in1 = node.inputs[0], node.inputs[1]
            if in0.is_linked and not in1.is_linked:
                v = in1.default_value
                scale = Vector((scale.x * abs(v[0]), scale.y * abs(v[1]), scale.z * abs(v[2])))
                cur = in0
                continue
            if in1.is_linked and not in0.is_linked:
                v = in0.default_value
                scale = Vector((scale.x * abs(v[0]), scale.y * abs(v[1]), scale.z * abs(v[2])))
                cur = in1
                continue
            break
        if node.type == "VECT_MATH" and node.operation == "SCALE":
            s = abs(float(node.inputs["Scale"].default_value))
            scale = Vector((scale.x * s, scale.y * s, scale.z * s))
            cur = node.inputs[0]
            continue
        if node.type == "VECT_MATH" and node.operation in ("ADD", "SUBTRACT"):
            cur = node.inputs[0] if node.inputs[0].is_linked else node.inputs[1]
            continue
        if node.type == "MAPPING":
            s = node.inputs["Scale"].default_value
            scale = Vector((scale.x * abs(s[0]), scale.y * abs(s[1]), scale.z * abs(s[2])))
            cur = node.inputs["Vector"]
            continue
        if node.type == "TEX_COORD":
            out_name = link.from_socket.name
            if out_name in ("Object", "Generated"):
                mode = "OBJECT_BOX"
                coord_obj = node.object or default_obj
            else:
                mode = "UV"
            break
        if node.type == "UVMAP":
            mode = "UV"
            break
        break
    return mode, coord_obj, scale


def _material_textures(mat, owner_obj) -> list[dict]:
    """Collect active image textures bound on a material with mapping and truth-size provenance."""
    if mat is None or not mat.use_nodes or mat.node_tree is None:
        return []
    entries = []
    for node in mat.node_tree.nodes:
        if node.type != "TEX_IMAGE" or node.image is None:
            continue
        img = node.image
        cw, ch = int(img.size[0]), int(img.size[1])
        if cw <= 0 or ch <= 0:
            continue
        mode, coord_obj, scale = _trace_vector_mapping(node.inputs["Vector"], owner_obj)
        if node.projection == "BOX" and mode != "OBJECT_BOX":
            mode = "OBJECT_BOX"
        tw, th = _resolve_truth_px(img)
        entries.append(
            {
                "image_name": img.name,
                "canvas_px": (cw, ch),
                "truth_px": (tw, th),
                "mode": mode,
                "coord_obj": coord_obj,
                "scale": scale,
            }
        )
    return entries


def _camera_ray_basis(scene):
    """Return a function ray(px, py) -> (origin, direction) matching exact camera intrinsics."""
    cam = scene.camera
    if cam is None:
        raise ValueError("Scene has no active camera")
    r = scene.render
    w = r.resolution_x * r.resolution_percentage // 100
    h = r.resolution_y * r.resolution_percentage // 100
    corners = list(cam.data.view_frame(scene=scene))
    top = sorted(corners, key=lambda v: v.y, reverse=True)[:2]
    bot = sorted(corners, key=lambda v: v.y)[:2]
    tl, tr = sorted(top, key=lambda v: v.x)
    bl, br = sorted(bot, key=lambda v: v.x)
    cam_world = cam.matrix_world.copy()
    is_ortho = cam.data.type == "ORTHO"
    ortho_dir = (cam_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    persp_origin = cam_world.translation.copy()

    def ray(px: float, py: float):
        u = (px + 0.5) / w
        v = (py + 0.5) / h
        pt_local = tl.lerp(tr, u).lerp(bl.lerp(br, u), v)
        if is_ortho:
            orig = cam_world @ Vector((pt_local.x, pt_local.y, 0.0))
            return orig, ortho_dir
        pt_world = cam_world @ pt_local
        return persp_origin, (pt_world - persp_origin).normalized()

    return w, h, ray


def _intersect_plane(orig: Vector, direction: Vector, plane_pt: Vector, plane_n: Vector) -> Vector | None:
    denom = direction.dot(plane_n)
    if abs(denom) < 1e-7:
        return None
    t = (plane_pt - orig).dot(plane_n) / denom
    if t <= 0:
        return None
    return orig + direction * t


def _uv_jacobian_on_poly(mesh, world_mat, poly, dP_dx: Vector, dP_dy: Vector):
    """Return (dU_dx, dU_dy, dV_dx, dV_dy) on a UV-mapped polygon via tangent least squares."""
    uv_layer = mesh.uv_layers.active
    if uv_layer is None or poly.loop_total < 3:
        return None
    l0 = poly.loop_start
    li = [l0, l0 + 1, l0 + 2]
    p0, p1, p2 = (world_mat @ mesh.vertices[mesh.loops[i].vertex_index].co for i in li)
    t0, t1, t2 = (uv_layer.data[i].uv for i in li)
    e1 = p1 - p0
    e2 = p2 - p0
    g11 = e1.dot(e1)
    g12 = e1.dot(e2)
    g22 = e2.dot(e2)
    det = g11 * g22 - g12 * g12
    if abs(det) < 1e-14:
        return None
    inv_det = 1.0 / det
    du1, dv1 = t1.x - t0.x, t1.y - t0.y
    du2, dv2 = t2.x - t0.x, t2.y - t0.y

    def project_duv(dp: Vector):
        b1 = dp.dot(e1)
        b2 = dp.dot(e2)
        a1 = (g22 * b1 - g12 * b2) * inv_det
        a2 = (-g12 * b1 + g11 * b2) * inv_det
        return a1 * du1 + a2 * du2, a1 * dv1 + a2 * dv2

    du_dx, dv_dx = project_duv(dP_dx)
    du_dy, dv_dy = project_duv(dP_dy)
    return du_dx, du_dy, dv_dx, dv_dy


def _box_jacobian(coord_obj, scale: Vector, normal_world: Vector, dP_dx: Vector, dP_dy: Vector):
    """Return (dU_dx, dU_dy, dV_dx, dV_dy) for Object-coordinate BOX/triplanar texture projection."""
    inv_rot = coord_obj.matrix_world.inverted().to_3x3()
    n_loc = (inv_rot @ normal_world).normalized()
    dx_loc = inv_rot @ dP_dx
    dy_loc = inv_rot @ dP_dy
    sx, sy, sz = scale.x, scale.y, scale.z
    v_dx = (dx_loc.x * sx, dx_loc.y * sy, dx_loc.z * sz)
    v_dy = (dy_loc.x * sx, dy_loc.y * sy, dy_loc.z * sz)
    dom = int(np.argmax([abs(n_loc.x), abs(n_loc.y), abs(n_loc.z)]))
    axes = [i for i in (0, 1, 2) if i != dom]
    return v_dx[axes[0]], v_dy[axes[0]], v_dx[axes[1]], v_dy[axes[1]]


def _save_heatmap_png(grid_rgb: np.ndarray, path: Path) -> None:
    """Save an HxWx3 uint8 heatmap image using Blender's native Image writer (zero external deps)."""
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = grid_rgb.shape[:2]
    # Blender Image pixels are bottom-to-top RGBA float32 in [0, 1].
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., :3] = grid_rgb[::-1, :, :].astype(np.float32) / 255.0
    img = bpy.data.images.new("_unrender_texel_heatmap", width=w, height=h, alpha=False)
    try:
        img.pixels.foreach_set(rgba.ravel())
        img.filepath_raw = str(path)
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)


def audit(
    scene,
    *,
    grid_short_edge: int = 160,
    pass_threshold: float = 1.0,
    heatmap_out: str | Path | None = None,
) -> dict:
    """Measure UV-Jacobian Canvas vs. Truth texel density across the active camera frame."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    w, h, ray = _camera_ray_basis(scene)
    step = max(1, int(round(min(w, h) / max(grid_short_edge, 16))))
    xs = list(range(step // 2, w, step))
    ys = list(range(step // 2, h, step))
    gh, gw = len(ys), len(xs)

    heatmap = np.full((gh, gw, 3), (26, 30, 38), dtype=np.uint8)
    mat_cache: dict[tuple[str, str], list[dict]] = {}
    eval_cache: dict[str, tuple] = {}

    per_material: dict[str, dict[str, list[float]]] = {}
    per_texture: dict[str, dict] = {}
    all_canvas: list[float] = []
    all_truth: list[float] = []
    hits_total = 0
    hits_textured = 0

    for gy, py in enumerate(ys):
        for gx, px in enumerate(xs):
            orig, direction = ray(px, py)
            hit, loc, normal, poly_idx, obj, mat_world = scene.ray_cast(depsgraph, orig, direction)
            if not hit or obj is None or obj.type != "MESH":
                continue
            hits_total += 1
            ev_data = eval_cache.get(obj.name)
            if ev_data is None:
                ev = obj.evaluated_get(depsgraph)
                ev_data = (ev, ev.to_mesh())
                eval_cache[obj.name] = ev_data
            ev, mesh = ev_data
            if poly_idx < 0 or poly_idx >= len(mesh.polygons):
                continue
            poly = mesh.polygons[poly_idx]
            mat = (
                ev.material_slots[poly.material_index].material
                if poly.material_index < len(ev.material_slots)
                else None
            )
            if mat is None:
                continue
            key = (obj.name, mat.name)
            textures = mat_cache.get(key)
            if textures is None:
                textures = _material_textures(mat, ev)
                mat_cache[key] = textures
            if not textures:
                # Procedural-only surface (no image texel cap) -> cool blue-gray in heatmap.
                heatmap[gy, gx] = (62, 86, 118)
                continue

            ox, dx_ray = ray(px + 1, py)
            oy, dy_ray = ray(px, py + 1)
            px_hit = _intersect_plane(ox, dx_ray, loc, normal)
            py_hit = _intersect_plane(oy, dy_ray, loc, normal)
            if px_hit is None or py_hit is None:
                continue
            dP_dx = px_hit - loc
            dP_dy = py_hit - loc

            pixel_min_truth = float("inf")
            pixel_min_canvas = float("inf")
            for tex in textures:
                if tex["mode"] == "UV":
                    duv = _uv_jacobian_on_poly(mesh, mat_world, poly, dP_dx, dP_dy)
                else:
                    duv = _box_jacobian(tex["coord_obj"], tex["scale"], normal, dP_dx, dP_dy)
                if duv is None:
                    continue
                du_dx, du_dy, dv_dx, dv_dy = duv
                cw, ch = tex["canvas_px"]
                tw, th = tex["truth_px"]
                s_canvas, _ = _singular_values_2x2(du_dx * cw, du_dy * cw, dv_dx * ch, dv_dy * ch)
                s_truth, _ = _singular_values_2x2(du_dx * tw, du_dy * tw, dv_dx * th, dv_dy * th)
                pixel_min_canvas = min(pixel_min_canvas, s_canvas)
                pixel_min_truth = min(pixel_min_truth, s_truth)

                trec = per_texture.setdefault(
                    tex["image_name"],
                    {
                        "canvas_px": list(tex["canvas_px"]),
                        "truth_px": list(tex["truth_px"]),
                        "mode": tex["mode"],
                        "canvas": [],
                        "truth": [],
                    },
                )
                trec["canvas"].append(s_canvas)
                trec["truth"].append(s_truth)

            if not math.isfinite(pixel_min_truth):
                continue

            hits_textured += 1
            all_canvas.append(pixel_min_canvas)
            all_truth.append(pixel_min_truth)
            mrec = per_material.setdefault(mat.name, {"canvas": [], "truth": []})
            mrec["canvas"].append(pixel_min_canvas)
            mrec["truth"].append(pixel_min_truth)

            if pixel_min_truth >= pass_threshold:
                heatmap[gy, gx] = (46, 204, 113)
            elif pixel_min_truth >= 0.5 * pass_threshold:
                heatmap[gy, gx] = (241, 196, 15)
            else:
                heatmap[gy, gx] = (231, 76, 60)

    for ev, _mesh in eval_cache.values():
        ev.to_mesh_clear()

    def summarize(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"count": 0, "p05": 0.0, "p50": 0.0, "p95": 0.0, "pass_fraction": 0.0}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(arr.size),
            "p05": round(float(np.percentile(arr, 5)), 4),
            "p50": round(float(np.percentile(arr, 50)), 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "pass_fraction": round(float(np.mean(arr >= pass_threshold)), 4),
        }

    tex_summary = {}
    fake_upscale_textures = []
    for name, rec in sorted(per_texture.items()):
        c_sum = summarize(rec["canvas"])
        t_sum = summarize(rec["truth"])
        fake = c_sum["p50"] >= pass_threshold and t_sum["p50"] < pass_threshold
        if fake:
            fake_upscale_textures.append(name)
        tex_summary[name] = {
            "mode": rec["mode"],
            "canvas_px": rec["canvas_px"],
            "truth_px": rec["truth_px"],
            "canvas_sigma": c_sum,
            "truth_sigma": t_sum,
            "fake_upscale_detected": fake,
        }

    mat_summary = {
        name: {
            "canvas_sigma": summarize(rec["canvas"]),
            "truth_sigma": summarize(rec["truth"]),
        }
        for name, rec in sorted(per_material.items())
    }

    overall_canvas = summarize(all_canvas)
    overall_truth = summarize(all_truth)
    result = {
        "schema": "unrender.texel_density.v1",
        "camera": scene.camera.name,
        "resolution": [w, h],
        "sample_grid": [gw, gh],
        "pass_threshold": float(pass_threshold),
        "hits_total": hits_total,
        "hits_textured": hits_textured,
        "overall_canvas_sigma": overall_canvas,
        "overall_truth_sigma": overall_truth,
        "passed": hits_textured == 0 or overall_truth["p05"] >= pass_threshold,
        "fake_upscale_detected": len(fake_upscale_textures) > 0,
        "fake_upscale_textures": fake_upscale_textures,
        "textures": tex_summary,
        "materials": mat_summary,
    }
    if heatmap_out is not None:
        _save_heatmap_png(heatmap, Path(heatmap_out))
        result["heatmap"] = str(Path(heatmap_out).resolve())
    return result


def run(a):
    scene, _, _ = from_args(a)
    data = audit(
        scene,
        grid_short_edge=a.grid,
        pass_threshold=a.threshold,
        heatmap_out=a.heatmap,
    )
    return write(a.out, data)
