"""Create registered Blender cameras from a JSON name map or array.

Use top-left square-pixel intrinsics and a camera-to-world matrix (-Z forward, +Y up),
or an orbit target in metres, angles in degrees and a lens in mm. Sizes are (width, height).
"""
import json
import math
from pathlib import Path

import bpy
from mathutils import Matrix, Vector
from unrender.core.resolution import DELIVERY_PRESETS, WORKING_SHORT_EDGE, working_size


def load(path):
    entries = json.loads(Path(path).read_text())
    if isinstance(entries, dict):
        return {name: dict(spec, name=name) for name, spec in entries.items()}
    return {spec['name']: spec for spec in entries}


def add(spec, collection, clip=(0.02, 1000.0)):
    """Create the camera object for one cameras.json entry."""
    data = bpy.data.cameras.new(spec['name'])
    obj = bpy.data.objects.new(spec['name'], data)
    collection.objects.link(obj)
    w, h = spec['resolution']
    data.sensor_fit = 'HORIZONTAL'
    data.sensor_width = spec.get('sensor_width_mm', 36.0)
    if spec['type'] == 'ortho':
        data.type = 'ORTHO'
        data.ortho_scale = spec['ortho_scale']
    elif 'lens_mm' in spec:
        data.lens = spec['lens_mm']
    else:
        data.lens = data.sensor_width * spec['fx'] / w
        data.shift_x = (w / 2 - spec['cx']) / w
        data.shift_y = (spec['cy'] - h / 2) / w
    data.shift_x = spec.get('shift_x', data.shift_x)
    data.shift_y = spec.get('shift_y', data.shift_y)
    data.clip_start, data.clip_end = spec.get('clip', (clip[0], spec.get('clip_end', clip[1])))
    if 'camera_to_world' in spec:
        obj.matrix_world = Matrix(spec['camera_to_world'])
    else:
        az, el = map(math.radians, (spec['azimuth_deg'], spec['elevation_deg']))
        direction = Vector((math.sin(az)*math.cos(el), -math.cos(az)*math.cos(el), math.sin(el)))
        obj.location = Vector(spec['target']) + spec['distance']*direction
        obj.rotation_euler = (-direction).to_track_quat('-Z', 'Y').to_euler()
    obj['resolution'] = spec['resolution']
    return obj



def render_size(resolution, scale=None, *, window_size=None):
    """Size a registered frame, or a crop inside it, to a working short edge of 1000 px.

    A smaller reference stays at 1:1 under default/percentage scaling. Named delivery
    presets ('hd', '2k', '4k', 'working') scale proportionally to that short edge.
    Explicit 'native' uses the registered pixels, including smaller camera registrations.
    """
    w, h = resolution
    short = min(window_size or resolution)
    if short <= 0:
        raise ValueError('Camera and window dimensions must be positive')
    if scale == 'native':
        return w, h
    if isinstance(scale, str) and scale.strip().lower() in DELIVERY_PRESETS:
        target = DELIVERY_PRESETS[scale.strip().lower()]
        if window_size is None:
            return working_size(resolution, target, allow_upscale=True)
        factor = target / short
        return tuple(max(1, round(n * factor)) for n in (w, h))
    if scale is not None and (not math.isfinite(float(scale)) or float(scale) <= 0):
        raise ValueError('Use a positive scale percentage, native, or delivery preset (hd/2k/4k)')
    target = max(WORKING_SHORT_EDGE, round(short * float(scale or 0)/100))
    if window_size is None:
        return working_size(resolution, target)
    factor = min(1, target/short)
    return tuple(round(n*factor) for n in (w, h))


def use(scene, obj, spec, scale=None):
    """Select the working raster by default. An explicit integer retains Blender percentage semantics."""
    scene.camera = obj
    resolution = spec['resolution'] if scale is not None else render_size(spec['resolution'])
    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.resolution_percentage = scale if scale is not None else 100


def look_at(origin, target, up=(0, 0, 1)):
    """camera_to_world matrix (as nested lists) for a camera at origin looking at target."""
    origin, target = Vector(origin), Vector(target)
    m = (target - origin).to_track_quat('-Z', 'Y').to_matrix().to_4x4()
    m.translation = origin
    return [list(row) for row in m]


def orbit(target, distance, azimuth_deg, elevation_deg):
    """camera_to_world for a view around target; azimuth 0 looks along +Y (camera at -Y)."""
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    d = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
    return look_at(Vector(target) + distance * d, target)
