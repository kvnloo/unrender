# Library by stage

`unrender/` is layered: `core` (resolution, projection, labels, mesh objects, image/JSON I/O) ← `geometry` (quad, shapes, solids, curves, decals, soft, garment, feathers, creature) ← `structures` (assembly). `placement` (vegetation), `look` (pigment), `light` (basis), `environment` (sky, far, water) and `camera` (intrinsics, orientation, develop) sit beside geometry. `shots` (turntable, wire), `review` (image, inspect) and `pipeline` (build entries, render) are on top. Lower layers never import upper ones; the package docstrings list each module.

`scripts/` is grouped by how a tool runs: `image/` and `fit/` (Python, no Blender), `blender/` (inside Blender) and `video/`. Run Python tools with `"$PYTHON" scripts/GROUP/TOOL.py`. Run Blender tools with `"$BLENDER" -b --python-exit-code 1 -P scripts/blender/TOOL.py -- CASE`, followed by the arguments shown below. In a stage project, `CASE` is `.`. Pixel boxes use top-left, half-open coordinates. Prepare the working reference once and use its grid for measurements. Each CLI describes its inputs with `--help`.

## S0–S5 · Image review

| Job | Tool | Arguments or usage |
|---|---|---|
| Orient and colour-manage a reference | [image/reference_rgb.py](../scripts/image/reference_rgb.py) | `photo.jpg --out ref.png` |
| Locate a feature on a grid | [image/grid.py](../scripts/image/grid.py) | `ref.png --step 50 --out grid.png` |
| Pair registered views | [image/plate.py](../scripts/image/plate.py) | `ref.png render.png --row back-ref.png back.png --labels Reference Render --out plate.jpg` |
| Extract matching crops | [image/crop.py](../scripts/image/crop.py) | `ref.png crops --render render.png --regions boxes.json` |
| Split a generated sheet | [image/split_views.py](../scripts/image/split_views.py) | `row.png --outputs left.png right.png --cuts 512` |
| Rectify a measured plane | [image/rectify.py](../scripts/image/rectify.py) | `ref.png --plane plane.json --transform transform.json --out plane.png` |
| De-light a swatch and join its edges | [unrender.look.pigment](../unrender/look/pigment.py) | `pigment(linear_swatch, sigma_px, overlap_xy=(x, y))` trims the overlap in texels. `overlap_tile(swatch, (x, y))` works on both 2D scalar masks and 3D RGB/normal tiles. Omitting the overlap gives the mirrored output of [image/pigment.py](../scripts/image/pigment.py). |
| Build a frequency-locked gigapixel pyramid | [image/gigapixel.py](../scripts/image/gigapixel.py), [unrender.look.gigapixel](../unrender/look/gigapixel.py) | `merge parent.png gen.png --sigma-px 48 --out merged.png` locks only bass (`sigma >= 32-64 px`) so the `4-48 px` material midrange transfers with zero drift. `pyramid src.png --out-dir pyr --target-long-edge 4096 [--provider-cmd ...]` builds feathered multi-level tiles with `manifest.json`. |
| Extract a full-RGB de-lit PBR bundle | [image/pbr.py](../scripts/image/pbr.py), [unrender.look.pbr](../unrender/look/pbr.py) | `swatch.png --out-dir assets/pbr --name granite --sigma-px 48 --overlap-xy 64 64 --physical-size-m 0.25 --source-px W H` writes seamless `albedo`, `normal` (OpenGL `+Y`), `roughness`, 16-bit `height` and `*-pbr.json` provenance. |
| Compare shape by ID and landmarks | [image/silhouette.py](../scripts/image/silhouette.py) | `ref-ids.png ids.png --label 3 --overlay shape.png --out shape.json` |
| Measure signed edge offsets and widths | [image/edge_profiles.py](../scripts/image/edge_profiles.py) | `ref.png render.png --traces edges.json --offsets -23 23 .25 --out widths.json` |
| Score named colour chips | [image/patch_stats.py](../scripts/image/patch_stats.py) | `ref.png render.png --regions chips.json --out chips-scored.json` |
| Rank visible residuals by entity | [image/rank_residuals.py](../scripts/image/rank_residuals.py) | `ref.png render.png --labels ids.png --window 160 120 --out residuals.json` |
| Compare whole-frame RGB | [image/compare.py](../scripts/image/compare.py) | `ref.png render.png --out comparison` |
| Inspect alternating registered crops | [image/flicker.py](../scripts/image/flicker.py) | `ref.png render.png --duration-ms 320 --out flicker.gif` |
| Display a linear exposure | [image/exr_display.py](../scripts/image/exr_display.py) | `scene.exr --ev 0.25 --out display.png` |
| Decode a shot and check timing | [video/video_check.py](../scripts/video/video_check.py) | `move.mp4 --expect spec.json --sheet frames.jpg --out video.json` |
| Assemble the build-up and orbit page | [video/buildup.py](../scripts/video/buildup.py) | `--step clay.png Clay --step render.png Camera --video walk.mp4 Walk --turntables bed.mp4 desk.mp4 Furniture --out buildup.mp4` |

## S1, S3, S4 · Camera development and fits

| Job | Module or tool | Arguments or usage |
|---|---|---|
| Fit camera axes to measured lines | [fit/orientation.py](../scripts/fit/orientation.py) | `lines.json --intrinsics K.json --initial pose.json --out orientation.json` |
| Fit bounded light gains | [fit/basis.py](../scripts/fit/basis.py) | `basis.json --samples regions.json --bounds bounds.json --out fit.json` |
| Fit tone and colour on chips | [fit/response.py](../scripts/fit/response.py) | `raw.exr ref.png --chips chips.json --initial profile.json --metrics errors.json --out fitted.json` |
| Fit blur and seeded noise | [fit/sensor.py](../scripts/fit/sensor.py) | `raw.exr ref.png --profile profile.json --samples samples.json --seed 7 --out sensor.json` |
| Develop linear RGB and optional depth | [unrender.camera.develop](../unrender/camera/develop/__init__.py) | `develop_still(raw, out, profile, depth=z, short_edge=None)` delivers the source resolution. Select channel, luminance or dual exposure in the profile. |
| Develop and encode a sequence | [unrender.camera.develop](../unrender/camera/develop/__init__.py) | Pass ordered exposures to `develop_frames`, then call `encode_video(pattern, out, fps=fps, frames=count, crf=crf, pixel_format=fmt)`. Supports 8-bit (`yuv420p`, `yuv444p`) and 10-bit BT.709 mastering (`yuv420p10le`, `yuv444p10le`). |

## S1–S5 · Build entry by scene type

Supply `scene/cameras.json` and a `scene/build.py` implementing `build(scene, *, upto=None)`. Call the entry beneath the case’s main guard. Common options include `--camera`, `--upto`, `--samples`, `--scale` (working/native/percentage or `hd`/`2k`/`4k`), `--cinema` (Blackman-Harris `filter_width=1.0` + accurate OIDN + 10-bit default), `--temporal-denoise`, `--fps`, `--bit-depth`, `--frame-range`, `--clear-out` and `--out`.

| Scene | Module | Usage |
|---|---|---|
| Studio object | [unrender.pipeline.object](../unrender/pipeline/object.py) | Call `object.main()` for a registered still or `--turntable COLLECTION`. |
| Interior | [unrender.pipeline.indoor](../unrender/pipeline/indoor.py) | Call `indoor.main()`. Supply `setup_walk(scene)` for `--walk`. Optional `indoor_defaults(args)` returns `indoor.Defaults` for camera, samples, layer, panel size and wire width. |
| Road or outdoor setting | [unrender.pipeline.outdoor](../unrender/pipeline/outdoor.py) | Register shots in `register_shots(register)` and call `outdoor.main()`. For a custom developer use `register(name, setup, renderer, frame_renderer=write_frame)`. With `--shot NAME --shot-frames FIRST LAST --out frames`, both zero-based endpoints are included. Legacy `setup_drive(scene)`, `render_drive(scene, out)` and `--drive-frame N` remain supported. |
| Shared registration and rendering | [unrender.pipeline.common](../unrender/pipeline/common.py) | `build_case(root, name, samples=32, upto='clay')` builds a fresh scene. A case can implement `render_still(scene, out)` for phone development. |

## S1–S5 · Blender inspection

| Job | Tool | Arguments after the case path |
|---|---|---|
| Batch registered cameras | [blender/render_views.py](../scripts/blender/render_views.py) | `--names front back left right --out views` |
| Render a native detail window | [blender/render_crop.py](../scripts/blender/render_crop.py) | `--camera photo --box 120 100 560 340 --scale native --out detail.png` |
| Render clay, wire, IDs, depth or occluded masks | [blender/render_pass.py](../scripts/blender/render_pass.py) | `mask --camera photo --collection bed rack --out furniture.png`. Use EXR for depth and IDs. |
| Measure antialiased opaque silhouettes, including bevelled cables and lettering | [blender/render_pass.py](../scripts/blender/render_pass.py) | `coverage --camera photo --collection Cables --samples 12 --out coverage.png` keeps other opaque surfaces as occluders. |
| Audit evaluated and cage meshes | [blender/mesh_audit.py](../scripts/blender/mesh_audit.py) | `--collection bed --intersections --out mesh.json` |
| Measure contact or penetration | [blender/contacts.py](../scripts/blender/contacts.py) | `--subject Pillow --support Mattress --xy samples.json --tolerance-m .002 --out contact.json` |
| Measure frame margins | [blender/frame_bounds.py](../scripts/blender/frame_bounds.py) | `--collection bed --names front back --out framing.json` |
| Check a walk through an enclosure | [blender/walk_clearance.py](../scripts/blender/walk_clearance.py) | `--camera photo --poses poses.json --enclosure envelope --out clearance.json` |
| Bound clearance along a moving shot | [unrender.review.inspect.walk_clearance](../unrender/review/inspect/walk_clearance.py) | `rigid_path_clearance(scene, objects, speed_limits=speeds, closed=loop)` checks a linearly translating camera against evaluated rigid surfaces. Bound each object's fastest point in metres per second, including rotation. |
| Orbit one or several collections | [blender/turntable.py](../scripts/blender/turntable.py) | `--collection desk office --passes rgb,normal,wire --frames 72 --res 1000 --out office.mp4` |
| Render linear light bases | [blender/render_basis.py](../scripts/blender/render_basis.py) | `--camera photo --upto light --samples 8 --out basis`. Subtract the dark exposure from each basis before fitting with a fixed dark offset. |
| Audit UV-Jacobian texel density (Canvas vs. Truth) | [blender/texel_density.py](../scripts/blender/texel_density.py), [unrender.review.inspect.texel_density](../unrender/review/inspect/texel_density.py) | `--camera photo --scale 2k --heatmap density.png --out density.json`. Measures worst-direction `min sigma` for UV and BOX maps, catching fake upscales when `source_px` in `*-pbr.json` falls below 1.0 texel/px. |
| Run 90° sun-swing relight audit | [blender/relight_test.py](../scripts/blender/relight_test.py), [unrender.review.inspect.relight](../unrender/review/inspect/relight.py) | `--camera photo --upto dirt --samples 16 --sheet relight.png --out relight.json`. Rotates directional sun lights by `0°/+90°/-90°` at locked camera/exposure to verify zero baked lighting. |

## S1–S4 · Modeling helpers

| Job | Module or tool | Usage |
|---|---|---|
| Register perspective and orthographic cameras | [unrender.camera.intrinsics](../unrender/camera/intrinsics.py), [unrender.core.projection](../unrender/core/projection.py) | Load camera specs with `intrinsics.load` (scene code imports it as `from unrender.camera import intrinsics as camera`). Use `project(spec, points)` and `unproject(spec, pixels, depth)` for survey geometry. |
| Build quad cages, rings and turned forms | [unrender.geometry.quad](../unrender/geometry/quad.py) | Use `skin` for connected rings or `lathe` for a measured profile. |
| Group placed parts and assign a matte ID | [unrender.structures.assembly](../unrender/structures/assembly.py) | Create `Parts(name, location=(x, y, z), yaw_degrees=yaw, pass_index=label)`. Add a `mesh`, `box`, `rod` or `cylinder` in local metres. |
| Batch repetitive solids and instances | [unrender.geometry.solids](../unrender/geometry/solids.py) | Assemble a `Batch`, then `finish(collection, materials)`. Reuse a complete assembly with `collection_instance`. |
| Construct rails, welts and beads | [unrender.geometry.shapes](../unrender/geometry/shapes.py) | Sample a centreline with `spline_centerline` and pass it to `tube`, `welt` or `bead`. |
| Sew and place soft goods | [unrender.geometry.garment](../unrender/geometry/garment.py), [unrender.geometry.soft](../unrender/geometry/soft.py) | Build a `Pattern` shell, then `settle` on scoped colliders or `seat_on_peg` along a chosen axis. |
| Build an editable animal shell | [unrender.geometry.creature](../unrender/geometry/creature.py) | Loft measured sections with `shell` or a mirrored, relaxed quad cage with `sagittal_shell`. Attach mirrored parts with `paired`, and shape limbs and foot webs with `limb` and `web`. |
| Layer feathers and groom a shell | [unrender.geometry.feathers](../unrender/geometry/feathers.py) | Use `prototype`, `row` and `fan` for guide-rooted tracts and rectrices. Use `rounded_outline` with `closed_vane` for fitted, overlapping wing feathers. Use `contour` with `guide_flow`, a density mask and optional UV-bound down for dense plumage. |
| Scatter rooted leaves and floating objects | [unrender.placement.vegetation](../unrender/placement/vegetation.py) | Scatter `blade` or `leaf_fan` meshes with seeded `clump` over a footprint or along a waterline. Use `scatter_surface(..., spacing=s, animated=True)` to ride an evaluated water mesh. |
| Keep floating objects on animated water | [unrender.review.inspect.contacts](../unrender/review/inspect/contacts.py) | `surface_tracks(scene, support, xy_world_m, frames)` ray-casts the evaluated surface per frame; key object Z from it. |
| Render visible authored cage edges | [unrender.shots.wire](../unrender/shots/wire.py) | Use `configure(scene)` on the registered camera, or select the wire pass in render_pass.py. |
| Obtain CC0 PBR texture sets | [fetch_textures.py](../scripts/fetch_textures.py) | `scene/textures.json --out assets/polyhaven` retrieves the specified files and verifies their checksums. |
| Measure sky coverage and sun direction | [image/sky_mask.py](../scripts/image/sky_mask.py), [unrender.environment.sky](../unrender/environment/sky.py) | Run `photo.jpg --regions regions.json --out mask.png`. Use `infill_from_donor` to register a clean cloud patch and `estimate_sun` for the light direction. |
| Light the scene with a registered sky | [unrender.environment.sky](../unrender/environment/sky.py) | `world` accepts an RGBA patch or a colour patch with `plate_mask`. Supply `ground_color` in linear RGB for an upper-hemisphere panorama. Place the directional light with `sun`. |
| Model a far ridge and aerial perspective | [unrender.environment.far](../unrender/environment/far.py) | Fit contrast with `fit_extinction` and use `ridge` or `plane` for surveyed depth. `aerial_surface(material, air=rgb, extinction=beta)` applies airlight along the camera ray, with extinction in inverse metres. |
| Place cables, hangers and repeated fixtures | [unrender.geometry.curves](../unrender/geometry/curves.py) | Sample a `suspension` curve, then use `hangers` or `instances` along the measured path. |
| Apply road markings and lettering | [unrender.geometry.decals](../unrender/geometry/decals.py) | Use `dashes`, `chevron` or `font_text` with a measured placement and paint material. |
| Match water movement and surface detail | [unrender.environment.water](../unrender/environment/water.py) | Use `dominant_wave` or `directional_spectrum` on a metric patch. Estimate roughness with `glint_roughness` from angular widths in radians. Integer cycles in `wave` close the animated `surface` loop. |
