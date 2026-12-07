"""Configure a Blender scene for seeded Cycles sampling, temporal denoising, and PNG/EXR/10-bit MP4 output."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import bpy


def visible_objects(scene, collection=None):
    """Objects linked through a render-enabled branch of the primary view layer."""
    names = {collection} if isinstance(collection, str) else set(collection or ())
    objects = set()

    def visit(layer, selected):
        if layer.exclude or layer.collection.hide_render:
            return
        selected = selected or layer.collection.name in names
        if selected:
            objects.update(obj for obj in layer.collection.objects if not obj.hide_render)
        for child in layer.children:
            visit(child, selected)

    visit(scene.view_layers[0].layer_collection, collection is None)
    return objects


def gpu(scene):
    """Use the Metal GPU when present (with fast JIT compilation), else CPU."""
    prefs = bpy.context.preferences.addons['cycles'].preferences
    scene.cycles.device = 'CPU'
    try:
        prefs.compute_device_type = 'METAL'
        if hasattr(prefs, 'kernel_optimization_level'):
            prefs.kernel_optimization_level = 'OFF'
        prefs.refresh_devices()
        metal = [d for d in prefs.devices if d.type == 'METAL']
        for d in prefs.devices:
            d.use = d in metal
        if metal:
            scene.cycles.device = 'GPU'
    except (TypeError, RuntimeError):
        pass


def cycles(scene, samples=128, seed=0, denoise=True, view_transform='AgX'):
    """Comparable renders: fixed seed, sample count and view transform."""
    scene.render.engine = 'CYCLES'
    scene.cycles.samples = samples
    scene.cycles.seed = seed
    scene.cycles.use_denoising = denoise
    scene.view_settings.view_transform = view_transform
    gpu(scene)


def cinema(
    scene,
    *,
    samples=64,
    seed=0,
    filter_width=1.0,
    motion_blur=False,
    shutter=0.5,
    use_light_tree=None,
    view_transform='AgX',
):
    """Configure crisp optical sharpness (Blackman-Harris 1.0), accurate OIDN and optional 180-deg shutter."""
    cycles(scene, samples=samples, seed=seed, denoise=True, view_transform=view_transform)
    scene.cycles.pixel_filter_type = 'BLACKMAN_HARRIS'
    scene.cycles.filter_width = float(filter_width)
    scene.cycles.denoiser = 'OPENIMAGEDENOISE'
    scene.cycles.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
    if hasattr(scene.cycles, 'denoising_prefilter'):
        scene.cycles.denoising_prefilter = 'ACCURATE'
    if hasattr(scene.cycles, 'denoising_quality'):
        scene.cycles.denoising_quality = 'HIGH'
    if use_light_tree is not None and hasattr(scene.cycles, 'use_light_tree'):
        scene.cycles.use_light_tree = bool(use_light_tree)
    scene.render.use_motion_blur = bool(motion_blur)
    if motion_blur:
        scene.render.motion_blur_shutter = float(shutter)


def output(scene, path, linear=False):
    """PNG for display, or 32-bit scene-linear EXR when camera effects develop it later."""
    settings = scene.render.image_settings
    if hasattr(settings, 'media_type'):
        settings.media_type = 'IMAGE'
    if linear:
        settings.file_format, settings.color_depth = 'OPEN_EXR', '32'
        settings.color_mode = 'RGB'
    else:
        settings.file_format, settings.color_mode, settings.color_depth = 'PNG', 'RGB', '8'
    scene.render.filepath = str(path)


def clay(scene, grey=0.6, *, material=None):
    """Override every material with a neutral grey for L1/L2 renders."""
    mat = material or bpy.data.materials.get('unrender clay') or bpy.data.materials.new('unrender clay')
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes['Principled BSDF']
    bsdf.inputs['Base Color'].default_value = (grey, grey, grey, 1)
    bsdf.inputs['Roughness'].default_value = 0.6
    scene.view_layers[0].material_override = mat


def still(scene, path):
    """Render the active camera to a PNG or 32-bit linear EXR, preserving film alpha."""
    path = Path(path).resolve()
    if path.suffix.lower() not in ('.png', '.exr'):
        raise ValueError(f'Expected a .png or .exr output: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    output(scene, path, linear=path.suffix.lower() == '.exr')
    if scene.render.film_transparent:
        scene.render.image_settings.color_mode = 'RGBA'
    bpy.ops.render.render(write_still=True, scene=scene.name)
    return path


def _encode_png_sequence(folder, path, fps, *, width, height, crf=17, bit_depth=8):
    """Encode numbered %06d.png frames to 8-bit or 10-bit BT.709 H.264 MP4."""
    if bit_depth not in (8, 10):
        raise ValueError('bit_depth must be 8 or 10')
    odd = bool(width % 2 or height % 2)
    if bit_depth == 10:
        pixel_format = 'yuv444p10le' if odd else 'yuv420p10le'
        profile_args = ['-profile:v', 'high444' if odd else 'high10']
    else:
        pixel_format = 'yuv444p' if odd else 'yuv420p'
        profile_args = []
    movie = Path(folder) / 'motion.mp4'
    subprocess.run(
        [
            'ffmpeg', '-y', '-loglevel', 'error',
            '-framerate', str(fps),
            '-i', str(Path(folder) / '%06d.png'),
            '-vf', 'scale=out_color_matrix=bt709:out_range=tv,'
                   'setparams=range=limited:colorspace=bt709:color_primaries=bt709:color_trc=iec61966-2-1',
            '-color_range', 'tv',
            '-colorspace', 'bt709',
            '-color_primaries', 'bt709',
            '-color_trc', 'iec61966-2-1',
            '-c:v', 'libx264',
            *profile_args,
            '-crf', str(crf),
            '-pix_fmt', pixel_format,
            '-movflags', '+faststart',
            str(movie),
        ],
        check=True,
    )
    movie.replace(path)
    return path


def animation(scene, path, *, crf=17, bit_depth=8):
    """Encode the configured inclusive frame range at the scene fps into H.264 MP4."""
    path = Path(path).resolve()
    if path.suffix.lower() != '.mp4':
        raise ValueError('A camera move requires an .mp4 output')
    path.parent.mkdir(parents=True, exist_ok=True)
    r = scene.render
    width = r.resolution_x * r.resolution_percentage // 100
    height = r.resolution_y * r.resolution_percentage // 100
    first, subframe = scene.frame_current, scene.frame_subframe
    previous_path = r.filepath
    try:
        with TemporaryDirectory(dir=path.parent) as stage:
            folder = Path(stage)
            for index, frame in enumerate(range(scene.frame_start, scene.frame_end + 1)):
                scene.frame_set(frame)
                still(scene, folder / f'{index:06d}.png')
            _encode_png_sequence(
                folder, path, r.fps / r.fps_base,
                width=width, height=height, crf=crf, bit_depth=bit_depth,
            )
    finally:
        scene.frame_set(first, subframe=subframe)
        r.filepath = previous_path
    return path


def extract_multilayer_combined(scene, exr_paths, out_dir, *, linear=False, layer_name=None):
    """Extract Combined RGB from multilayer EXR frames into single-layer linear EXRs or display PNGs."""
    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    r = scene.render
    width = r.resolution_x * r.resolution_percentage // 100
    height = r.resolution_y * r.resolution_percentage // 100
    layer_name = layer_name or scene.view_layers[0].name

    comp = bpy.data.scenes.new('_unrender_extract_combined')
    tree = bpy.data.node_groups.new('_unrender_extract_tree', 'CompositorNodeTree')
    written = []
    try:
        comp.render.resolution_x = width
        comp.render.resolution_y = height
        comp.render.resolution_percentage = 100
        comp.render.use_compositing = True
        comp.view_settings.view_transform = scene.view_settings.view_transform
        comp.view_settings.look = scene.view_settings.look
        comp.view_settings.exposure = scene.view_settings.exposure
        comp.view_settings.gamma = scene.view_settings.gamma

        tree.interface.new_socket(name='Image', in_out='OUTPUT', socket_type='NodeSocketColor')
        img_node = tree.nodes.new('CompositorNodeImage')
        out_node = tree.nodes.new('NodeGroupOutput')
        comp.compositing_node_group = tree

        settings = comp.render.image_settings
        if hasattr(settings, 'media_type'):
            settings.media_type = 'IMAGE'
        if linear:
            settings.file_format, settings.color_mode, settings.color_depth = 'OPEN_EXR', 'RGB', '32'
            ext = '.exr'
        else:
            settings.file_format, settings.color_mode, settings.color_depth = 'PNG', 'RGB', '8'
            ext = '.png'

        for index, exr_path in enumerate(exr_paths):
            im = bpy.data.images.load(str(exr_path), check_existing=False)
            try:
                img_node.image = im
                if hasattr(img_node, 'layer'):
                    img_node.layer = layer_name
                socket = img_node.outputs.get('Combined') or img_node.outputs[0]
                tree.links.new(socket, out_node.inputs['Image'])
                out_path = out_dir / f'{index:06d}{ext}'
                comp.render.filepath = str(out_path)
                bpy.ops.render.render(write_still=True, scene=comp.name)
                written.append(out_path)
            finally:
                bpy.data.images.remove(im)
    finally:
        bpy.data.scenes.remove(comp)
        bpy.data.node_groups.remove(tree)
    return written


def animation_temporal(
    scene,
    path,
    *,
    crf=15,
    bit_depth=10,
    frame_developer=None,
    keep_exr_dir=None,
    clear_out=None,
):
    """Render multilayer EXRs with motion vectors, run Cycles temporal denoise_animation, and master to MP4.

    Eliminates per-frame spatial OIDN boiling across camera and object motion. Supply an
    optional frame_developer(linear_exr, png_out, frame_index) for L5 camera development, and
    optional clear_out to emit a parallel raw AgX CLEAR movie for CLEAR-vs-LOOK review.
    """
    path = Path(path).resolve()
    if path.suffix.lower() != '.mp4':
        raise ValueError('A camera move requires an .mp4 output')
    path.parent.mkdir(parents=True, exist_ok=True)
    r = scene.render
    vl = scene.view_layers[0]
    width = r.resolution_x * r.resolution_percentage // 100
    height = r.resolution_y * r.resolution_percentage // 100
    fps = r.fps / r.fps_base

    settings = r.image_settings
    saved_media = getattr(settings, 'media_type', None)
    saved = (
        scene.frame_current,
        scene.frame_subframe,
        r.filepath,
        settings.file_format,
        settings.color_mode,
        settings.color_depth,
        scene.cycles.use_denoising,
        vl.use_pass_vector,
        vl.cycles.denoising_store_passes,
        getattr(vl.cycles, 'denoising_store_motion_passes', None),
    )

    try:
        with TemporaryDirectory(dir=path.parent) as stage:
            stage_root = Path(stage)
            exr_dir = Path(keep_exr_dir).resolve() if keep_exr_dir else (stage_root / 'multilayer')
            exr_dir.mkdir(parents=True, exist_ok=True)

            # Configure multilayer EXR with Cycles denoising data + motion vector passes.
            scene.cycles.use_denoising = False
            vl.use_pass_vector = True
            vl.cycles.denoising_store_passes = True
            if hasattr(vl.cycles, 'denoising_store_motion_passes'):
                vl.cycles.denoising_store_motion_passes = True
            if hasattr(settings, 'media_type'):
                settings.media_type = 'MULTI_LAYER_IMAGE'
            settings.file_format = 'OPEN_EXR_MULTILAYER'
            settings.color_depth = '32'
            r.filepath = str(exr_dir / 'frame_####.exr')

            bpy.ops.render.render(animation=True, scene=scene.name)
            bpy.ops.cycles.denoise_animation()

            exr_paths = [
                exr_dir / f'frame_{frame:04d}.exr'
                for frame in range(scene.frame_start, scene.frame_end + 1)
            ]
            missing = [p for p in exr_paths if not p.is_file()]
            if missing:
                raise FileNotFoundError(f'Missing multilayer EXR frames: {missing[0]}')

            if clear_out is not None or frame_developer is None:
                clear_dir = stage_root / 'clear_png'
                extract_multilayer_combined(scene, exr_paths, clear_dir, linear=False)
                if frame_developer is None:
                    _encode_png_sequence(
                        clear_dir, path, fps,
                        width=width, height=height, crf=crf, bit_depth=bit_depth,
                    )
                if clear_out is not None:
                    clear_path = Path(clear_out).resolve()
                    clear_path.parent.mkdir(parents=True, exist_ok=True)
                    _encode_png_sequence(
                        clear_dir, clear_path, fps,
                        width=width, height=height, crf=crf, bit_depth=bit_depth,
                    )

            if frame_developer is not None:
                lin_dir = stage_root / 'linear_exr'
                dev_dir = stage_root / 'developed_png'
                dev_dir.mkdir(parents=True, exist_ok=True)
                linear_paths = extract_multilayer_combined(scene, exr_paths, lin_dir, linear=True)
                for idx, lin_exr in enumerate(linear_paths):
                    frame_developer(lin_exr, dev_dir / f'{idx:06d}.png', idx)
                _encode_png_sequence(
                    dev_dir, path, fps,
                    width=width, height=height, crf=crf, bit_depth=bit_depth,
                )
    finally:
        (
            first, subframe, prev_path, prev_fmt, prev_mode, prev_depth,
            prev_denoise, prev_vec, prev_store, prev_motion,
        ) = saved
        scene.frame_set(first, subframe=subframe)
        r.filepath = prev_path
        if saved_media is not None:
            settings.media_type = saved_media
        settings.file_format = prev_fmt
        settings.color_mode = prev_mode
        settings.color_depth = prev_depth
        scene.cycles.use_denoising = prev_denoise
        vl.use_pass_vector = prev_vec
        vl.cycles.denoising_store_passes = prev_store
        if prev_motion is not None and hasattr(vl.cycles, 'denoising_store_motion_passes'):
            vl.cycles.denoising_store_motion_passes = prev_motion
        if keep_exr_dir is None:
            # TemporaryDirectory cleans up automatically; kept EXRs remain on disk.
            pass
    return path
