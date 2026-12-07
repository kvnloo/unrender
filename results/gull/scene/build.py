"""Build the registered gull, granite pier and lakeshore from source."""
import os
import sys
from contextlib import contextmanager
from pathlib import Path

CASE=Path(__file__).resolve().parents[1]
LIB=next(p for p in (CASE,*CASE.parents) if (p/'unrender').is_dir())
sys.path[:0]=[str(CASE),str(LIB),str(CASE/'scene/lake')]

import bpy
from mathutils import Vector
from unrender.pipeline import render
from unrender.pipeline import outdoor
from scene.entities import bank, boats, environment, floating, flock, gull, post, railing, reeds
from scene.lake.demo_common import principled
from scene.shots import orbit
from scene import layers, lights, materials, phone_render
from scene.lights import light_sources

COLLECTIONS=('Gull','Post','Rail bay','Rail run','Bank','Lake','Reed clump','Reed stands','Flock','Boats')
TONES={'primary':(.039,.035,.033),'stone':(.35,.34,.32),'metal':(.75,.77,.79),'plume':(.82,.82,.80),'wing':(.49,.50,.50),
       'bill':(.30,.17,.10),'legs':(.21,.12,.088),'paving':(.34,.33,.30),'masonry':(.27,.26,.24),
       'grass':(.16,.19,.125),'reed':(.100,.134,.049),'reed light':(.16,.18,.061),
       'soil':(.034,.027,.016),'reed shade':(.016,.022,.008),'hull':(.044,.046,.052),'flock':(.78,.78,.77)}

class Context(dict):
    def __init__(self,scene):
        super().__init__()
        self.scene=scene
        self.materials={key:principled('Layout '+key,color) for key,color in TONES.items()}
        for name in COLLECTIONS:
            col=bpy.data.collections.new(name)
            scene.collection.children.link(col)
            self[name]=col

def build(scene, *, upto=None):
    ctx=Context(scene)
    ctx.finished = upto not in ('wire','clay')
    if ctx.finished:
        materials.prepare(ctx, weathered=upto not in ('base', 'light', 'gloss'))
    names={'lake','bank','post','railing','gull','reeds','flock','boats'}
    requested=os.environ.get('UNRENDER_ENTITIES')
    selected=set(requested.split(',')) if requested else names
    if selected-names:
        raise ValueError(f'Unknown scene entities: {sorted(selected-names)}')
    if selected & {'lake','flock','boats'}:
        environment.build(ctx)
        swimmers=[]
        for key,entity in [('flock',flock),('boats',boats)]:
            if key in selected:swimmers.extend(entity.build(ctx))
        if swimmers:floating.bind(scene,swimmers)
    else:
        from scene.lake import demo_common
        demo_common.environment(scene,CASE/'scene/lake',lake=True,upto='base',
                                sky_extension=CASE/'assets/lakeside-sky.jpg' if ctx.finished else None)
    if 'bank' in selected:bank.build(ctx)
    if selected & {'post','railing','gull'}:post.build(ctx)
    if ctx.finished and ctx['Post'].objects:
        materials.finish_post(ctx)
    if 'railing' in selected:railing.build(ctx,repeat=not requested)
    if 'gull' in selected:gull.build(ctx)
    if 'reeds' in selected:reeds.build(ctx)
    if ctx.finished:
        materials.finish_surfaces(ctx)
        if upto != 'base':
            lights.apply(scene)
    if upto in ('base', 'light'):
        layers.diffuse(scene, base_only=upto == 'base')
    if upto in ('wire','clay'):
        layers.clay_lighting(scene)
        render.clay(scene, grey=.38)
        if upto == 'wire':
            layers.wireframe(scene)
    if upto in (None, 'camera') and scene.camera.name == 'photo':
        phone_render.setup(scene)
    scene['develop_studio'] = upto in (None, 'camera')
    scene.frame_set(1)

@contextmanager
def studio(scene,collection):
    groups=[collection] if isinstance(collection,str) else collection
    keep={o for name in groups for o in bpy.data.collections[name].all_objects}
    hidden=[obj for obj in scene.objects if obj not in keep and not obj.hide_render
            and (obj.type in ('MESH','LIGHT','CURVE','CURVES') or obj.instance_type=='COLLECTION')]
    world=scene.world
    neutral=bpy.data.worlds.new('Elevation studio')
    neutral.use_nodes=True
    neutral.node_tree.nodes['Background'].inputs[0].default_value=(.40,.40,.40,1)
    data=bpy.data.lights.new('Elevation softbox','SUN')
    data.energy=2.3;data.angle=.34
    lamp=bpy.data.objects.new('Elevation softbox',data)
    scene.collection.objects.link(lamp)
    direction=scene.camera.matrix_world.to_quaternion()@Vector((.5,-.76,-1))
    lamp.rotation_euler=direction.to_track_quat('-Z','Y').to_euler()
    original=scene.render.film_transparent
    exposure=scene.view_settings.exposure
    if collection=='Gull' and scene.view_layers[0].material_override is None:
        data.energy=2.3*.36732865
        scene.view_settings.exposure=.68053962
    try:
        for obj in hidden:obj.hide_render=True
        scene.world=neutral
        scene.render.film_transparent=True
        yield
    finally:
        scene.world=world
        scene.view_settings.exposure=exposure
        scene.render.film_transparent=original
        for obj in hidden:obj.hide_render=False
        bpy.data.objects.remove(lamp,do_unlink=True)
        bpy.data.lights.remove(data)
        bpy.data.worlds.remove(neutral)

def render_still(scene,out):
    family=scene.camera.name.split('_',1)[0]
    match={'gull':'Gull','post':'Post','rail':'Rail bay','reed':'Reed clump'}.get(family)
    if match:
        with studio(scene,match):
            return phone_render.studio_still(scene,out) if scene.get('develop_studio') else render.still(scene,out)
    return phone_render.still(scene,out)


@contextmanager
def cutaway(scene, collection, res):
    # The repository turntable calls this case hook before framing the assembly.
    kind=os.environ.get('GULL_STUDIO_PASS')
    if not kind:
        yield
        return
    if collection != 'Gull':
        from scene.layout import BAY, RAIL_X
        group=bpy.data.collections['Post']
        for source in list(group.objects):
            other=source.copy()
            group.objects.link(other)
            other.location += Vector(RAIL_X*BAY)
    with studio(scene,collection):
        if kind=='wire':
            layers.studio_wire(scene,collection)
        if kind=='rgb':
            bpy.app.handlers.render_write.append(phone_render.studio_capture)
        try:
            yield
        finally:
            if kind=='rgb':
                bpy.app.handlers.render_write.remove(phone_render.studio_capture)

def uses_linear_developer(scene):
    return bool(scene.get('develop_phone'))


def develop_linear_frame(_scene, linear_exr, png_out, frame_index):
    phone_render.post(linear_exr, png_out, '--frame', frame_index)


def register_shots(register):
    register('orbit', orbit.setup, phone_render.video, frame_renderer=phone_render.still)
    register('water-loop', orbit.water_loop, phone_render.video, frame_renderer=phone_render.still)
    register('drive', orbit.setup, phone_render.video, frame_renderer=phone_render.still)

if __name__=='__main__':
    outdoor.main()
