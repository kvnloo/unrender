"""End-to-end headless Blender 5.3 integration tests for UV-Jacobian density, relight and temporal denoising."""

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BLENDER = shutil.which("blender")


@unittest.skipUnless(BLENDER, "Blender binary not available on PATH")
class TestBlenderIntegration(unittest.TestCase):
    def _run_blender(self, code: str) -> dict:
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "probe.py"
            out_json = Path(td) / "result.json"
            wrapped = (
                f"import sys, json\n"
                f"sys.path.insert(0, {str(REPO_ROOT)!r})\n"
                f"OUT_JSON = {str(out_json)!r}\n"
                f"TMP_DIR = {str(td)!r}\n"
                + code
            )
            script.write_text(wrapped)
            proc = subprocess.run(
                [BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(script)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                self.fail(f"Blender exited {proc.returncode}:\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}")
            return json.loads(out_json.read_text())

    def test_uv_jacobian_catches_fake_16k_and_passes_real_truth(self):
        data = self._run_blender(
            """
from pathlib import Path
import bpy
import numpy as np
from unrender.review.inspect import texel_density

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.resolution_x = 400
scene.render.resolution_y = 400
scene.render.resolution_percentage = 100

bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0, 0, 0))
plane = bpy.context.active_object
bpy.ops.object.camera_add(location=(0, 0, 2.2), rotation=(0, 0, 0))
scene.camera = bpy.context.active_object

# Build a 1024x1024 image texture on disk + companion pbr.json declaring source_px=[32, 32] (Quackles fake-bake trap!)
td = Path(TMP_DIR)
tex_path = td / "wall-albedo.png"
img = bpy.data.images.new("wall-albedo", width=1024, height=1024, alpha=False)
img.pixels.foreach_set(np.full(1024 * 1024 * 4, 0.5, dtype=np.float32))
img.filepath_raw = str(tex_path)
img.file_format = "PNG"
img.save()
(td / "wall-pbr.json").write_text(json.dumps({"source_px": [32, 32], "canvas_px": [1024, 1024]}))

mat = bpy.data.materials.new("Wall")
mat.use_nodes = True
tree = mat.node_tree
tex = tree.nodes.new("ShaderNodeTexImage")
tex.image = bpy.data.images.load(str(tex_path))
tree.links.new(tex.outputs["Color"], tree.nodes["Principled BSDF"].inputs["Base Color"])
plane.data.materials.append(mat)
bpy.context.view_layer.update()

heatmap = td / "heat.png"
fake_audit = texel_density.audit(scene, grid_short_edge=40, pass_threshold=1.0, heatmap_out=heatmap)

# Now replace provenance with true 1024x1024 source resolution.
(td / "wall-pbr.json").write_text(json.dumps({"source_px": [1024, 1024], "canvas_px": [1024, 1024]}))
real_audit = texel_density.audit(scene, grid_short_edge=40, pass_threshold=1.0)

Path(OUT_JSON).write_text(json.dumps({
    "fake": fake_audit,
    "real": real_audit,
    "heatmap_exists": heatmap.is_file(),
}))
"""
        )
        self.assertTrue(data["heatmap_exists"])
        fake = data["fake"]
        self.assertTrue(fake["fake_upscale_detected"])
        self.assertFalse(fake["passed"])
        self.assertGreater(fake["overall_canvas_sigma"]["p50"], 1.0)
        self.assertLess(fake["overall_truth_sigma"]["p50"], 0.25)

        real = data["real"]
        self.assertFalse(real["fake_upscale_detected"])
        self.assertTrue(real["passed"])
        self.assertGreater(real["overall_truth_sigma"]["p05"], 1.0)

    def test_relight_audit_and_temporal_10bit_animation(self):
        data = self._run_blender(
            """
import math, subprocess
from pathlib import Path
import bpy
from unrender.pipeline import render
from unrender.review.inspect import relight

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
render.cinema(scene, samples=8, filter_width=1.0)
scene.render.resolution_x = 128
scene.render.resolution_y = 128
scene.render.resolution_percentage = 100
scene.render.fps = 24

# Curved UV sphere (real PBR diffuse/roughness) responds strongly to 90 deg sun swing.
bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=1.0, location=(0, 0, 0))
sphere = bpy.context.active_object
mat_pbr = bpy.data.materials.new("RealPBR")
mat_pbr.use_nodes = True
mat_pbr.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.65, 0.55, 0.45, 1.0)
mat_pbr.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.45
sphere.data.materials.append(mat_pbr)

bpy.ops.object.camera_add(location=(0, -3.5, 0.4), rotation=(math.radians(84), 0, 0))
scene.camera = bpy.context.active_object
bpy.ops.object.light_add(type="SUN", location=(2, -2, 4))
sun = bpy.context.active_object
sun.data.energy = 4.0
sun.rotation_euler = (math.radians(50), 0, math.radians(35))

td = Path(TMP_DIR)
sheet = td / "relight.png"
pbr_relight = relight.audit(scene, angles_deg=(0.0, 90.0), sheet_out=sheet, min_rms=5.0)

# Swap to Emission (baked photo cheat) -> relight test must fail!
mat_baked = bpy.data.materials.new("BakedCheat")
mat_baked.use_nodes = True
t = mat_baked.node_tree
t.nodes.clear()
em = t.nodes.new("ShaderNodeEmission")
em.inputs["Color"].default_value = (0.5, 0.45, 0.4, 1.0)
out = t.nodes.new("ShaderNodeOutputMaterial")
t.links.new(em.outputs[0], out.inputs[0])
sphere.data.materials[0] = mat_baked
baked_relight = relight.audit(scene, angles_deg=(0.0, 90.0), min_rms=5.0)

# Restore real PBR and render a 4-frame moving camera temporal-denoised 10-bit clip!
sphere.data.materials[0] = mat_pbr
scene.frame_start = 1
scene.frame_end = 4
for f in range(1, 5):
    sphere.location.x = (f - 1) * 0.12
    sphere.keyframe_insert("location", frame=f)

mp4 = td / "temporal_10bit.mp4"
render.animation_temporal(scene, mp4, crf=15, bit_depth=10)
probe = json.loads(subprocess.check_output([
    "ffprobe", "-v", "error", "-select_streams", "v:0",
    "-show_entries", "stream=pix_fmt,color_space,nb_frames",
    "-of", "json", str(mp4),
], text=True))

Path(OUT_JSON).write_text(json.dumps({
    "pbr_relight": pbr_relight,
    "baked_relight": baked_relight,
    "sheet_exists": sheet.is_file(),
    "video_stream": probe["streams"][0],
    "filter_width": scene.cycles.filter_width,
}))
"""
        )
        self.assertTrue(data["sheet_exists"])
        self.assertAlmostEqual(data["filter_width"], 1.0, places=3)
        self.assertTrue(data["pbr_relight"]["passed"])
        self.assertFalse(data["baked_relight"]["passed"])
        self.assertEqual(data["video_stream"]["pix_fmt"], "yuv420p10le")
        self.assertEqual(data["video_stream"]["color_space"], "bt709")
        self.assertEqual(int(data["video_stream"]["nb_frames"]), 4)


if __name__ == "__main__":
    unittest.main()
