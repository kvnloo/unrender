"""Build Z-up outdoor scenes. Drive rigs move in metres/second at frame-based exposure centres."""
import sys
from pathlib import Path

import bpy
from . import common
from unrender.pipeline import render


def sky_sun(scene, color, strength, rotation, irradiance, angle):
    """Set a uniform RGB world and a directional sun. Euler rotation and sun angle in radians."""
    if scene.world is None:
        scene.world = bpy.data.worlds.new('Sky')
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get('Background')
    bg.inputs['Color'].default_value = (*color, 1)
    bg.inputs['Strength'].default_value = strength
    data = bpy.data.lights.new('Sun', 'SUN')
    data.energy, data.angle = irradiance, angle
    obj = bpy.data.objects.new('Sun', data)
    scene.collection.objects.link(obj)
    obj.rotation_euler = rotation
    return obj


def constant_travel(scene, rig, speed, count, first=1):
    """Translate the rig along +Y from its current position, extending both ends for shutter blur."""
    if count < 1:
        raise ValueError('Drive needs at least one frame')
    origin = rig.location.y
    scene.frame_start, scene.frame_end = first, first + count - 1
    for frame in (first - 2, scene.frame_end + 2):
        rig.location.y = origin + (frame-first) * speed * scene.render.fps_base / scene.render.fps
        rig.keyframe_insert(data_path='location', index=1, frame=frame)
    common.linear_keys(rig)
    scene.frame_set(first)


def main(module=None):
    """Cases may define register_shots(register) and call register(name, setup[, renderer]).

    setup(scene) configures the active camera and inclusive frame range. By default
    render.animation encodes them. A custom renderer takes (scene, output_path).
    Supply frame_renderer(scene, path) to develop the same shot in frame ranges.
    An explicitly registered 'drive' takes precedence over legacy drive hooks.
    """
    module = module or sys.modules['__main__']
    shots = {}

    def register(name, setup, renderer=render.animation, *, frame_renderer=None):
        if not isinstance(name, str) or not name.strip() or name in shots:
            raise ValueError(f'Empty or duplicate outdoor shot name: {name!r}')
        if not callable(setup) or not callable(renderer):
            raise TypeError(f'Shot {name!r} needs callable setup and renderer')
        if frame_renderer is not None and not callable(frame_renderer):
            raise TypeError(f'Shot {name!r} needs a callable frame renderer')
        if frame_renderer is None and renderer is render.animation:
            frame_renderer = render.still
        shots[name] = setup, renderer, frame_renderer

    if hasattr(module, 'register_shots'):
        module.register_shots(register)
    if 'drive' not in shots and hasattr(module, 'setup_drive'):
        register('drive', module.setup_drive, getattr(module, 'render_drive', render.animation))
    p = common.parser(__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--shot', choices=sorted(shots))
    group.add_argument('--drive-frame', type=int, help='zero-based offset from the first exposure')
    p.add_argument('--shot-frames', nargs=2, type=int, metavar=('FIRST','LAST'),
                   help='render an inclusive zero-based interval from --shot to numbered PNGs in --out')
    p.add_argument('--frame-range', nargs=2, type=int, metavar=('FIRST', 'LAST'),
                   help='clamp a --shot movie render to an inclusive zero-based frame interval')
    a = p.parse_args(common.argv())
    if a.shot_frames and not a.shot:
        p.error('--shot-frames requires --shot')
    if a.frame_range and not a.shot:
        p.error('--frame-range requires --shot')
    if a.drive_frame is not None and 'drive' not in shots:
        p.error('This case has no drive shot')
    scene = common.entry(module, a)
    if a.shot or a.drive_frame is not None:
        setup, renderer, frame_renderer = shots[a.shot or 'drive']
        setup(scene)
        if a.frame_range:
            start, stop = a.frame_range
            if not 0 <= start <= stop <= scene.frame_end - scene.frame_start:
                p.error('--frame-range lies outside the shot')
            base_start = scene.frame_start
            scene.frame_start = base_start + start
            scene.frame_end = base_start + stop
        if a.shot_frames:
            start, stop = a.shot_frames
            if not 0 <= start <= stop <= scene.frame_end-scene.frame_start:
                p.error('--shot-frames lies outside the shot')
            if frame_renderer is None:
                p.error('--shot-frames requires a registered frame renderer')
            directory = Path(a.out)
            directory.mkdir(parents=True, exist_ok=True)
            for index in range(start, stop+1):
                scene.frame_set(scene.frame_start+index)
                path = directory / f'{index:06d}.png'
                pending = path.with_suffix('.partial.png')
                frame_renderer(scene, pending)
                pending.replace(path)
            return
        if a.shot:
            bit_depth = a.bit_depth if a.bit_depth is not None else (10 if a.cinema else 8)
            if a.temporal_denoise:
                hook = getattr(module, 'develop_linear_frame', None)
                active = getattr(module, 'uses_linear_developer', None)
                if hook is not None and (active is None or active(scene)):
                    developer = lambda exr, out, idx: hook(scene, exr, out, idx)
                else:
                    developer = None
                return render.animation_temporal(
                    scene,
                    a.out,
                    crf=14 if a.cinema else 16,
                    bit_depth=bit_depth,
                    frame_developer=developer,
                    clear_out=a.clear_out,
                )
            if a.cinema and renderer is render.animation:
                return render.animation(scene, a.out, crf=14, bit_depth=bit_depth)
            return renderer(scene, a.out)
        frame = scene.frame_start + a.drive_frame
        if not scene.frame_start <= frame <= scene.frame_end:
            p.error('--drive-frame lies outside the drive')
        scene.frame_set(frame)
    return common.still(module, scene, a.out)
