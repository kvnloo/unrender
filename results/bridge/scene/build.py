"""Build the registered bridge drive and its orthographic layout studies."""
from contextlib import contextmanager
from pathlib import Path
import sys

CASE=Path(__file__).resolve().parents[1]
SHARED=next(p for p in (CASE,*CASE.parents) if (p/'unrender').is_dir())
sys.path[:0]=list(dict.fromkeys([str(CASE),str(SHARED)]))
import bpy
from unrender.pipeline import render
from unrender.pipeline import outdoor
from scene.layout import Context
from scene import lights, materials, phone, phone_render
from scene.entities import cables,deck,environment,guardrails,hangers,lamps,markings,screens,signs,towers,vehicles
from scene.shots import drive, summit

setup_drive=drive.setup


def register_shots(register):
    register('drive', setup_drive, phone_render.drive_video, frame_renderer=render_still)
    register('drive-long', lambda scene: drive.setup(scene, frames=20*drive.FPS),
             phone_render.drive_video, frame_renderer=render_still)
    register('summit', summit.setup)

def build(scene,*,upto=None):
    scene['construction_layer'] = upto or 'camera'
    ctx=Context(scene)
    ctx.fitted_light = upto not in ('wire', 'clay', 'base')
    scene.view_settings.view_transform='Standard'
    scene.cycles.max_bounces=3
    scene.cycles.use_denoising=True
    scene.render.fps=24
    for entity in (environment,deck,markings,cables,hangers,towers,guardrails,screens,lamps,signs,vehicles):
        entity.build(ctx)
    if upto not in ('wire', 'clay'):
        materials.build(ctx, wear=upto not in ('base','light','gloss'),
                        reflections=upto not in ('base','light'))
    if ctx.fitted_light:
        lights.atmosphere(ctx)
    scene['phone_exposure'] = upto in (None, 'camera') and scene.camera.name in ('photo', 'drive_preview')
    if scene['phone_exposure']:
        phone.setup(scene)

@contextmanager
def isolated(scene,name):
    group=bpy.data.collections.get(name)
    keep=set(group.all_objects)
    hidden=[o for o in scene.objects if o.type in {'MESH','CURVE'} and o not in keep and not o.hide_render]
    world=scene.world
    studio=bpy.data.worlds.get('Elevation studio') or bpy.data.worlds.new('Elevation studio')
    studio.use_nodes=True
    studio.node_tree.nodes['Background'].inputs['Color'].default_value=(.75,.75,.75,1)
    fitted = bpy.data.node_groups.get('Asphalt in bridge metres') is not None
    sun = scene.objects.get('Cloud-filtered sun')
    if fitted:
        studio = lights.evaluation_world(scene)
    sun_hidden = sun.hide_render if sun else False
    exposure = scene.view_settings.exposure
    alpha=scene.render.film_transparent
    try:
        for obj in hidden:
            obj.hide_render=True
        if fitted:
            if sun:
                sun.hide_render = True
            scene.view_settings.exposure = lights.STUDIO_EXPOSURE
        scene.world=studio
        scene.render.film_transparent=True
        with lights.clear_studio():
            yield
    finally:
        scene.world=world
        scene.view_settings.exposure = exposure
        if sun:
            sun.hide_render = sun_hidden
        scene.render.film_transparent=alpha
        for obj in hidden:
            obj.hide_render=False

@contextmanager
def cutaway(scene,name,res):
    # The studio world also lights the hidden sides in the diagnostic orbits.
    if isinstance(name,str) and bpy.data.collections.get(name):
        with isolated(scene,name):
            yield
    else:
        yield


def render_still(scene,out):
    name=scene.camera.name
    if name == 'photo' and scene['construction_layer'] in ('wire','clay'):
        from unrender.review.inspect.passes import render_pass
        return render_pass(scene, Path(out), scene['construction_layer'])
    if '_' in name and scene.camera.data.type=='ORTHO':
        with isolated(scene,name.split('_')[0]):
            return render.still(scene,out)
    if scene.get('phone_exposure') and name in ('photo', 'drive_preview'):
        return phone_render.still(scene, out)
    return render.still(scene,out)

def render_sensor_crop(scene, out, box):
    if scene.get('phone_exposure') and Path(out).suffix.lower() == '.png':
        return phone_render.still(scene, out, crop=box)

def uses_linear_developer(scene):
    return bool(scene.get('phone_exposure'))


def develop_linear_frame(_scene, linear_exr, png_out, frame_index):
    phone_render.post(linear_exr, png_out, '--frame', frame_index)


if __name__=='__main__':
    outdoor.main()
