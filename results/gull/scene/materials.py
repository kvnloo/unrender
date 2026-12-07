"""Lakeshore surface finishes. All spatial textures use local metre coordinates."""
import os
from pathlib import Path

import bpy
from scene.layout import CAP_SIDE, CASE, SHAFT
from scene.lake.demo_common import principled


def _pbr_bundle(slug):
    root = os.environ.get('UNRENDER_PBR_DIR')
    if not root:
        return None
    base = Path(root)
    albedo = base / f'{slug}-albedo.png'
    if not albedo.is_file():
        return None
    return {
        'albedo': albedo,
        'normal': base / f'{slug}-normal.png',
        'roughness': base / f'{slug}-roughness.png',
        'height': base / f'{slug}-height.png',
    }


def scaled(tree, vector, scale):
    node=tree.nodes.new('ShaderNodeVectorMath')
    node.operation='MULTIPLY'
    tree.links.new(vector,node.inputs[0])
    node.inputs[1].default_value=scale
    return node.outputs[0]


def noise(tree, vector, frequency, detail=2.0):
    n=tree.nodes.new('ShaderNodeTexNoise')
    n.inputs['Scale'].default_value=frequency
    n.inputs['Detail'].default_value=detail
    tree.links.new(vector,n.inputs['Vector'])
    return n.outputs['Fac']


def palette(tree, value, stops):
    node=tree.nodes.new('ShaderNodeValToRGB')
    ramp=node.color_ramp
    for i,(pos,color) in enumerate(stops):
        elem=ramp.elements[i] if i<2 else ramp.elements.new(pos)
        elem.position=pos
        elem.color=(*color,1)
    tree.links.new(value,node.inputs[0])
    return node.outputs['Color']


def bump(tree, value, distance, strength):
    n=tree.nodes.new('ShaderNodeBump')
    n.inputs['Distance'].default_value=distance
    n.inputs['Strength'].default_value=strength
    tree.links.new(value,n.inputs['Height'])
    tree.links.new(n.outputs['Normal'],tree.nodes['Principled BSDF'].inputs['Normal'])


def granite(mat, *, polished=False, weathered=True):
    tree=mat.node_tree
    p=tree.nodes['Principled BSDF']
    slug='granite-grain' if polished else 'shaft-minerals'
    bundle=_pbr_bundle(slug)
    vec=tree.nodes.new('ShaderNodeTexCoord').outputs['Object']
    repeat=13.18667 if polished else 12.57979
    scaled_vec=scaled(tree,vec,(repeat,)*3)
    if bundle is not None:
        tex=tree.nodes.new('ShaderNodeTexImage')
        tex.image=bpy.data.images.load(str(bundle['albedo']),check_existing=True)
        tex.image.colorspace_settings.name='sRGB'
        tex.projection='BOX'
        tex.projection_blend=.08
        tree.links.new(scaled_vec,tex.inputs['Vector'])
        base=tex.outputs['Color']
        if bundle['roughness'].is_file():
            rtex=tree.nodes.new('ShaderNodeTexImage')
            rtex.image=bpy.data.images.load(str(bundle['roughness']),check_existing=True)
            rtex.image.colorspace_settings.name='Non-Color'
            rtex.projection='BOX';rtex.projection_blend=.08
            tree.links.new(scaled_vec,rtex.inputs['Vector'])
            tree.links.new(rtex.outputs['Color'],p.inputs['Roughness'])
        else:
            p.inputs['Roughness'].default_value=.54
        p.inputs['IOR'].default_value=1.52
        if polished and weathered:
            uv=tree.nodes.new('ShaderNodeVectorMath')
            uv.operation='ADD'
            tree.links.new(scaled(tree,vec,(1/CAP_SIDE,)*3),uv.inputs[0])
            uv.inputs[1].default_value=(.5,.5,0)
            wet=tree.nodes.new('ShaderNodeTexImage')
            wet.image=bpy.data.images.load(str(CASE/'assets/cap-wetness.png'),check_existing=True)
            wet.image.colorspace_settings.name='Non-Color'
            wet.extension='EXTEND'
            tree.links.new(uv.outputs[0],wet.inputs['Vector'])
            film=tree.nodes.new('ShaderNodeMixRGB')
            film.blend_type='MULTIPLY'
            tree.links.new(wet.outputs['Color'],film.inputs[0])
            tree.links.new(base,film.inputs[1])
            film.inputs[2].default_value=(.83,.81,.77,1)
            base=film.outputs[0]
            tree.links.new(wet.outputs['Color'],p.inputs['Coat Weight'])
            p.inputs['Coat IOR'].default_value=1.333
            p.inputs['Coat Roughness'].default_value=.085
        tree.links.new(base,p.inputs['Base Color'])
        if bundle['height'].is_file():
            htex=tree.nodes.new('ShaderNodeTexImage')
            htex.image=bpy.data.images.load(str(bundle['height']),check_existing=True)
            htex.image.colorspace_settings.name='Non-Color'
            htex.projection='BOX';htex.projection_blend=.08
            tree.links.new(scaled_vec,htex.inputs['Vector'])
            bump(tree,htex.outputs['Color'],.00022 if polished else .00038,.28 if polished else .40)
        return
    tex=tree.nodes.new('ShaderNodeTexImage')
    file='granite-grain.jpg' if polished else 'shaft-minerals.jpg'
    tex.image=bpy.data.images.load(str(CASE/'assets'/file),check_existing=True)
    tex.image.colorspace_settings.name='Non-Color'
    tex.projection='BOX'
    tex.projection_blend=.08
    tree.links.new(scaled_vec,tex.inputs['Vector'])
    if polished:
        colors=[(0,(.071,.074,.084)),(.34,(.195,.201,.209)),
                (.60,(.345,.350,.355)),(.88,(.58,.575,.55)),(1,(.73,.72,.67))]
    else:
        colors=[(0,(.006,.008,.012)),(.32,(.042,.050,.064)),
                (.53,(.128,.139,.158)),(.80,(.294,.303,.312)),(1,(.463,.461,.44))]
    base=palette(tree,tex.outputs['Color'],colors)
    p.inputs['Roughness'].default_value=.54
    p.inputs['IOR'].default_value=1.52
    if polished:
        uv=tree.nodes.new('ShaderNodeVectorMath')
        uv.operation='ADD'
        tree.links.new(scaled(tree,vec,(1/CAP_SIDE,)*3),uv.inputs[0])
        uv.inputs[1].default_value=(.5,.5,0)
        # Sparse warm mineral inclusions, scattered across the sawn face.
        seeds=tree.nodes.new('ShaderNodeTexVoronoi')
        seeds.voronoi_dimensions='2D'
        seeds.inputs['Scale'].default_value=24.
        tree.links.new(uv.outputs[0],seeds.inputs['Vector'])
        tips=palette(tree,seeds.outputs['Distance'],[(.023,(1.,)*3),(.073,(0.,)*3)])
        crystal=tree.nodes.new('ShaderNodeMixRGB')
        tree.links.new(tips,crystal.inputs[0])
        tree.links.new(base,crystal.inputs[1])
        crystal.inputs[2].default_value=(.71,.49,.24,1)
        base=crystal.outputs[0]
        if not weathered:
            p.inputs['Roughness'].default_value=.375
            tree.links.new(base,p.inputs['Base Color'])
            bump(tree,tex.outputs['Color'],.00014,.19)
            return
        wet=tree.nodes.new('ShaderNodeTexImage')
        wet.image=bpy.data.images.load(str(CASE/'assets/cap-wetness.png'),check_existing=True)
        wet.image.colorspace_settings.name='Non-Color'
        wet.extension='EXTEND'
        tree.links.new(uv.outputs[0],wet.inputs['Vector'])
        film=tree.nodes.new('ShaderNodeMixRGB')
        film.blend_type='MULTIPLY'
        tree.links.new(wet.outputs['Color'],film.inputs[0])
        tree.links.new(base,film.inputs[1])
        film.inputs[2].default_value=(.83,.81,.77,1)
        base=film.outputs[0]
        rough=palette(tree,wet.outputs['Color'],[(0,(.375,)*3),(1,(.16,)*3)])
        tree.links.new(rough,p.inputs['Roughness'])
        # A thin film picks up the bright sky at grazing angles on wet patches.
        tree.links.new(wet.outputs['Color'],p.inputs['Coat Weight'])
        p.inputs['Coat IOR'].default_value=1.333
        p.inputs['Coat Roughness'].default_value=.085
    tree.links.new(base,p.inputs['Base Color'])
    bump(tree,tex.outputs['Color'],.00014 if polished else .00027,.19 if polished else .30)


def steel(mat, *, socket=False, weathered=True):
    tree=mat.node_tree
    p=tree.nodes['Principled BSDF']
    vec=tree.nodes.new('ShaderNodeTexCoord').outputs['Object']
    grain=noise(tree,scaled(tree,vec,(.43,4.5,6.2)),210,2.3)
    # Rubbed marks aligned with the tube and accumulated soil on the collar.
    if socket:
        colors=[(.18,(.045,.038,.030)),(.37,(.24,.24,.22)),(.54,(.48,.51,.51)),
                (.78,(.59,.61,.61))]
    else:
        colors=[(.18,(.11,.098,.078)),(.29,(.44,.46,.46)),(.37,(.58,.64,.69)),
                (.82,(.63,.69,.74))]
    if weathered:
        tree.links.new(palette(tree,grain,colors),p.inputs['Base Color'])
    else:
        p.inputs['Base Color'].default_value=(*colors[-1][1],1)
    p.inputs['Roughness'].default_value=.47 if socket else .31
    p.inputs['Coat Weight'].default_value=.12
    p.inputs['Coat Roughness'].default_value=.25
    if weathered:
        bump(tree,grain,.00010,.22)


def prepare(ctx, *, weathered=True):
    granite(ctx.materials['stone'])
    steel(ctx.materials['metal'],weathered=weathered)
    ctx.materials['polished granite']=principled('Polished granite',(.2,.2,.2))
    granite(ctx.materials['polished granite'],polished=True,weathered=weathered)
    ctx.materials['channel']=principled('Sheltered cut granite',(.025,.024,.023),.86)
    ctx.materials['collar']=principled('Socket enamel and dirt',(.50,.52,.52))
    steel(ctx.materials['collar'],socket=True,weathered=weathered)


def finish_post(ctx):
    cap=ctx['Post'].objects['Cap and drip']
    cap.data.materials.append(ctx.materials['polished granite'])
    for f in cap.data.polygons:
        if f.center.z>-.0004 and f.normal.z>.99:
            f.material_index=1
    shaft=ctx['Post'].objects['Pier shaft']
    shaft.data.materials.append(ctx.materials['channel'])
    for f in shaft.data.polygons:
        depth=f.center.y+SHAFT/2
        if .0012<depth<.0059 and abs(f.normal.y)<.90:
            f.material_index=1
    for ob in ctx['Post'].objects:
        if ob.name.startswith('Socket'):
            ob.data.materials[0]=ctx.materials['collar']


def grass(mat):
    t=mat.node_tree
    p=t.nodes['Principled BSDF']
    vec=t.nodes.new('ShaderNodeTexCoord').outputs['Object']
    # Alternating mower passes, broad soil variations and short blade flecks.
    wave=t.nodes.new('ShaderNodeTexWave')
    wave.bands_direction='X'
    wave.inputs['Scale'].default_value=.26
    wave.inputs['Distortion'].default_value=.42
    wave.inputs['Detail Scale'].default_value=.6
    t.links.new(vec,wave.inputs['Vector'])
    field=noise(t,vec,.63,3.4)
    blade=noise(t,scaled(t,vec,(1.4,.6,1)),54,2.4)
    base=p.inputs['Base Color'].default_value
    green=tuple(base[i]*v for i,v in enumerate((.79,1.04,.61)))
    mix=t.nodes.new('ShaderNodeMixRGB')
    t.links.new(field,mix.inputs[1]);t.links.new(blade,mix.inputs[2])
    mix.inputs[0].default_value=.63
    stripes=t.nodes.new('ShaderNodeMixRGB')
    t.links.new(mix.outputs[0],stripes.inputs[1]);t.links.new(wave.outputs['Fac'],stripes.inputs[2])
    stripes.inputs[0].default_value=.14
    colors=[(.17,tuple(v*.46 for v in green)),(.55,green),(.83,tuple(v*1.55 for v in green))]
    t.links.new(palette(t,stripes.outputs[0],colors),p.inputs['Base Color'])
    p.inputs['Roughness'].default_value=.94
    bump(t,blade,.002,.24)


def finish_surfaces(ctx):
    """Apply the fine-scale finishes to geometry created by the entity builders."""
    for name in ('Auricular and body plumage','Snow plumage','Down pearl','Underwing silver','Barbed vane pigment'):
        mat=bpy.data.materials.get(name)
        if mat is None:
            continue
        p=mat.node_tree.nodes['Principled BSDF']
        p.inputs['Sheen Weight'].default_value=.15
        p.inputs['Sheen Roughness'].default_value=.72
        p.inputs['Roughness'].default_value=.77
        p.inputs['Specular IOR Level'].default_value=.13

    skin=bpy.data.materials.get('Auricular and body plumage')
    if skin:
        t=skin.node_tree
        p=t.nodes['Principled BSDF']
        original=p.inputs['Base Color'].links[0].from_socket
        coord=t.nodes.new('ShaderNodeTexCoord').outputs['Object']
        # Down on the breast follows the long axis of the feather, with fine
        # transverse separation. Rotate the fibre field with the gull's pose.
        sweep=t.nodes.new('ShaderNodeVectorRotate')
        sweep.rotation_type='X_AXIS'
        sweep.inputs['Angle'].default_value=.44
        t.links.new(coord,sweep.inputs['Vector'])
        flow=scaled(t,sweep.outputs[0],(2.4,2.1,.35))
        fine=noise(t,flow,685,2.2)
        factor=palette(t,fine,[(.22,(.76,)*3),(.53,(.96,)*3),(.80,(1.,)*3)])
        mod=t.nodes.new('ShaderNodeMixRGB')
        mod.blend_type='MULTIPLY'
        mod.inputs[0].default_value=.82
        t.links.new(original,mod.inputs[1]);t.links.new(factor,mod.inputs[2])
        t.links.new(mod.outputs[0],p.inputs['Base Color'])
        bump(t,fine,.00048,.47)
    for name in ('Reed olive','Reed sage','Sun-facing leaf','Layout reed shade','Interwoven dry culms','Dry reed tip'):
        mat=bpy.data.materials.get(name)
        if mat:
            p=mat.node_tree.nodes['Principled BSDF']
            color=p.inputs['Base Color'].default_value
            color[:]=[color[0]*.64,color[1]*.84,color[2]*.48,1]
            p.inputs['Specular IOR Level'].default_value=.13
    bird_details(ctx)


def feather_relief(mat, trunk, texture, repeat, distance, strength):
    """Bind a small de-lit feather swatch (or upgraded PBR bundle) to the bird, across separate vane meshes."""
    t=mat.node_tree
    p=t.nodes['Principled BSDF']
    original=p.inputs['Base Color'].links[0].from_socket
    bundle=_pbr_bundle(Path(texture).stem)
    coords=t.nodes.new('ShaderNodeTexCoord');coords.object=trunk
    scaled_vec=scaled(t,coords.outputs['Object'],repeat)
    if bundle is not None:
        tex=t.nodes.new('ShaderNodeTexImage')
        tex.image=bpy.data.images.load(str(bundle['albedo']),check_existing=True)
        tex.image.colorspace_settings.name='sRGB'
        tex.projection='BOX';tex.projection_blend=.15
        t.links.new(scaled_vec,tex.inputs[0])
        variation=t.nodes.new('ShaderNodeMixRGB')
        variation.blend_type='MULTIPLY';variation.inputs[0].default_value=.55
        t.links.new(original,variation.inputs[1]);t.links.new(tex.outputs['Color'],variation.inputs[2])
        t.links.new(variation.outputs[0],p.inputs['Base Color'])
        htex=tex
        if bundle['height'].is_file():
            htex=t.nodes.new('ShaderNodeTexImage')
            htex.image=bpy.data.images.load(str(bundle['height']),check_existing=True)
            htex.image.colorspace_settings.name='Non-Color'
            htex.projection='BOX';htex.projection_blend=.15
            t.links.new(scaled_vec,htex.inputs[0])
        old=p.inputs['Normal'].links
        underneath=old[0].from_socket if old else None
        ridge=t.nodes.new('ShaderNodeBump')
        ridge.label='Feather microrelief'
        ridge.inputs['Strength'].default_value=strength
        ridge.inputs['Distance'].default_value=distance
        if underneath:t.links.new(underneath,ridge.inputs['Normal'])
        t.links.new(htex.outputs['Color'],ridge.inputs['Height']);t.links.new(ridge.outputs[0],p.inputs['Normal'])
        return
    tex=t.nodes.new('ShaderNodeTexImage')
    tex.image=bpy.data.images.load(str(CASE/'assets'/texture),check_existing=True)
    tex.image.colorspace_settings.name='Non-Color'
    tex.projection='BOX';tex.projection_blend=.15
    t.links.new(scaled_vec,tex.inputs[0])
    pigment=palette(t,tex.outputs['Color'],[(.05,(.58,)*3),(.49,(.97,)*3),(.95,(1.,)*3)])
    variation=t.nodes.new('ShaderNodeMixRGB')
    variation.blend_type='MULTIPLY';variation.inputs[0].default_value=.66
    t.links.new(original,variation.inputs[1]);t.links.new(pigment,variation.inputs[2])
    t.links.new(variation.outputs[0],p.inputs['Base Color'])
    old=p.inputs['Normal'].links
    underneath=old[0].from_socket if old else None
    ridge=t.nodes.new('ShaderNodeBump')
    ridge.label='Feather microrelief'
    ridge.inputs['Strength'].default_value=strength
    ridge.inputs['Distance'].default_value=distance
    if underneath:t.links.new(underneath,ridge.inputs['Normal'])
    t.links.new(tex.outputs['Color'],ridge.inputs['Height']);t.links.new(ridge.outputs[0],p.inputs['Normal'])


def bird_details(ctx):
    trunk=ctx['Gull'].objects.get('Trunk, neck and crown')
    if trunk is None:return
    skin=bpy.data.materials['Auricular and body plumage']
    feather_relief(skin,trunk,'breast-plumage.jpg',(59.42857,52.57143,41.14286),.00061,.62)
    vane=bpy.data.materials['Barbed vane pigment']
    cheek=vane.copy();cheek.name='Fine cheek vanes'
    feather_relief(cheek,trunk,'cheek-plumage.jpg',(138.75,111,83.25),.00073,.78)
    # Light passes through the thin white webs on the face. The same point
    # pigment attenuates both the lit and transmitted components around the eye.
    t=cheek.node_tree
    bs=t.nodes['Principled BSDF']
    transmission=t.nodes.new('ShaderNodeBsdfTranslucent')
    t.links.new(bs.inputs['Base Color'].links[0].from_socket,transmission.inputs['Color'])
    t.links.new(bs.inputs['Normal'].links[0].from_socket,transmission.inputs['Normal'])
    scatter=t.nodes.new('ShaderNodeMixShader')
    scatter.inputs[0].default_value=.19
    t.links.new(bs.outputs[0],scatter.inputs[1])
    t.links.new(transmission.outputs[0],scatter.inputs[2])
    t.links.new(scatter.outputs[0],t.nodes['Material Output'].inputs['Surface'])
    for side in ('L','R'):
        ctx['Gull'].objects['Orbital and loral vanes.'+side].data.materials[0]=cheek
    feather_relief(vane,trunk,'breast-plumage.jpg',(52.57143,52.57143,43.42857),.00028,.34)
    legs=bpy.data.materials['Tarsus umber rose']
    t=legs.node_tree;p=t.nodes['Principled BSDF']
    coord=t.nodes.new('ShaderNodeTexCoord');coord.object=trunk
    fleck=noise(t,scaled(t,coord.outputs['Object'],(.85,1,2.2)),369,2.8)
    c=palette(t,fleck,[(.18,(.075,.020,.013)),(.52,(.224,.076,.045)),(.80,(.465,.199,.128))])
    t.links.new(c,p.inputs['Base Color'])
    p.inputs['Roughness'].default_value=.36
    p.inputs['Coat Weight'].default_value=.15
    wave=next(n for n in t.nodes if n.type=='TEX_WAVE')
    wave.inputs['Distortion'].default_value=5.3
    bump(t,fleck,.00035,.42)
