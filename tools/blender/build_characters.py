"""Builds the game's characters with Blender: python build_characters.py <variant> <models dir>

Sculpted surface (sculpt.py) -> marching cubes -> Blender decimate + UV unwrap -> colour, normal and
roughness/metalness textures sampled from the sculpt -> skeleton + skin weights -> .glb and .blend.
Needs: pip install bpy numpy scipy scikit-image pillow
"""
import os
import sys

import bpy
import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sculpt as S

TRIS, HEAD_TRIS, ARM_TRIS, TEX, ARM_TEX = 13500, 5000, 3000, 1024, 512
to_blender = lambda v: np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1)
to_game = lambda v: np.stack([v[:, 0], v[:, 2], -v[:, 1]], 1)


SPLIT, SIDE = 1.505, .120     # head and neck are meshed separately, twice as finely; the pieces overlap by a centimetre beside the neck


def clipped(layers, fn):
    out = []
    for l in layers:
        c = S.Layer(l.name, (lambda p, f=l.fn: np.maximum(f(p), fn(p))), 0, l.rough, l.metal, l.cloth); c.color = l.color; out.append(c)
    return out


def open_seam(ob):
    """Remove the flat caps left where a piece was cut, so they don't bend the shading."""
    import bmesh
    bm = bmesh.new(); bm.from_mesh(ob.data)
    def cap(f):
        c = f.calc_center_median()
        if abs(c.x) < SIDE + .007 and abs(abs(c.z - SPLIT) - .005) < .002 and abs(f.normal.z) > .8: return True
        return c.z > SPLIT - .007 and abs(abs(abs(c.x) - SIDE) - .005) < .002 and abs(f.normal.x) > .8
    caps = [f for f in bm.faces if cap(f)]
    bmesh.ops.delete(bm, geom=caps, context='FACES'); bm.to_mesh(ob.data); bm.free(); return ob


def normals(ob, layers):
    """Vertex normals; near the head seam they come from the sculpt so both pieces shade alike."""
    me = ob.data; N = np.empty(len(me.vertices) * 3, np.float32); me.vertex_normals.foreach_get('vector', N); N = to_game(N.reshape(-1, 3)); P = verts(ob)
    k = np.clip(1.5 - np.where(np.abs(P[:, 0]) > SIDE, np.hypot(np.abs(P[:, 0]) - SIDE, np.minimum(P[:, 1] - SPLIT, 0)), np.minimum(np.abs(P[:, 1] - SPLIT), np.where(P[:, 1] > SPLIT, SIDE - np.abs(P[:, 0]), 9))) / .014, 0, 1)[:, None] * (len(P) > 4000)
    N = N * (1 - k) + S.gradient(layers, P, .004) * k
    return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-9)


def joined(parts):
    bpy.ops.object.select_all(action='DESELECT')
    for o in parts: o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]; bpy.ops.object.join(); return parts[0]


def decimated(name, layers, lo, hi, h, tris):
    v, f = S.mesh_volume(layers, lo, hi, h)
    me = bpy.data.meshes.new(name)
    me.from_pydata(to_blender(v).tolist(), [], f.tolist()); me.update()
    ob = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob; ob.select_set(True)
    # Drop loose specks, then spend triangles where players look: face, hands, headgear
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.remove_doubles(threshold=1e-5); bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode='OBJECT')
    co = verts(ob)
    vg = ob.vertex_groups.new(name='reduce')
    hand = np.linalg.norm(S.mirror(co) - (S.WRIST + S.ARM_DIR * .06), axis=1) < .11
    w = np.where(hi[1] - lo[1] < .5, np.where((co[:, 2] > .04) & (co[:, 1] < 1.72), .22, 1.0), np.where(hand, .35, 1.0))
    for val in np.unique(w):
        vg.add(np.nonzero(w == val)[0].tolist(), float(val), 'REPLACE')
    m = ob.modifiers.new('decimate', 'DECIMATE'); m.vertex_group = 'reduce'; m.vertex_group_factor = 1.0
    m.ratio = tris / len(me.polygons); m.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=m.name)
    ob.vertex_groups.clear()
    me = ob.data
    me.validate()
    for p in me.polygons: p.use_smooth = True
    co = snap(layers, verts(ob), .006)
    me.vertices.foreach_set('co', to_blender(co).astype(np.float32).ravel()); me.update()
    return ob


def verts(ob):
    a = np.empty(len(ob.data.vertices) * 3, np.float32); ob.data.vertices.foreach_get('co', a)
    return to_game(a.reshape(-1, 3)).astype(np.float32)


def snap(layers, p, limit):
    p0 = p.copy()
    for _ in range(4):
        p = p - S.gradient(layers, p) * S.distance(layers, p)[:, None] * .8
    off = p - p0; n = np.linalg.norm(off, axis=1, keepdims=True)
    return p0 + off * np.minimum(1, limit / (n + 1e-9))


def unwrap(ob, head_scale):
    me = ob.data; me.uv_layers.new(name='UVMap')
    centre = np.array([p.center for p in me.polygons]); y = centre[:, 2]
    groups = [y > 1.575, y <= 1.575] if head_scale else [y > -1]
    density = []
    bpy.context.scene.tool_settings.mesh_select_mode = (False, False, True)
    bpy.context.scene.tool_settings.use_uv_select_sync = False
    for g in groups:
        bpy.ops.object.mode_set(mode='OBJECT')
        me.polygons.foreach_set('select', g); me.update()
        bpy.ops.object.mode_set(mode='EDIT')
        bpy.ops.uv.smart_project(angle_limit=np.radians(72), island_margin=.004, area_weight=.3)
        bpy.ops.object.mode_set(mode='OBJECT')
        uv, li = uvs(me), loops(me)
        t = uv[li]; e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]; a = .5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
        area = np.array([p.area for p in me.polygons])
        density.append(np.sqrt(a[g].sum() / area[g].sum()))
    if head_scale:
        uv, li = uvs(me), loops(me)
        uv[li[groups[0]].ravel()] *= density[1] / density[0] * head_scale
        me.uv_layers[0].data.foreach_set('uv', uv.astype(np.float32).ravel())
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(rotate=True, scale=True, margin=.005, shape_method='CONCAVE')
    bpy.ops.object.mode_set(mode='OBJECT')


def uvs(me):
    a = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[0].data.foreach_get('uv', a); return a.reshape(-1, 2)


def loops(me):
    a = np.empty(len(me.polygons) * 3, np.int32); me.polygons.foreach_get('loop_start', a[:len(me.polygons)])
    s = a[:len(me.polygons)].copy(); return s[:, None] + np.arange(3)


def tri_verts(me):
    a = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', a); return a[loops(me)]


def textures(ob, layers, paint, size, folder, tag):
    """Sample the sculpt at every texel: colour with soft occlusion, tangent-space normal, roughness/metalness."""
    me = ob.data
    P = verts(ob)
    N = normals(ob, layers)
    T, U = tri_verts(me), uvs(me)[loops(me)]
    pos = np.zeros((size, size, 3), np.float32); nor = pos.copy(); tan = pos.copy(); bit = pos.copy(); got = np.zeros((size, size), bool)
    for t, uv in zip(T, U):
        q = uv * size - .5
        x0, y0 = np.maximum(np.floor(q.min(0)).astype(int) - 1, 0); x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 2, size)
        e1, e2 = q[1] - q[0], q[2] - q[0]; det = e1[0] * e2[1] - e1[1] * e2[0]
        if abs(det) < 1e-7 or x1 <= x0 or y1 <= y0: continue
        X, Y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1)); dx, dy = X - q[0, 0], Y - q[0, 1]
        b = (dx * e2[1] - dy * e2[0]) / det; c = (dy * e1[0] - dx * e1[1]) / det
        m = (b > -.02) & (c > -.02) & (b + c < 1.02)
        if not m.any(): continue
        X, Y, b, c = X[m], Y[m], b[m][:, None], c[m][:, None]
        E1, E2 = P[t[1]] - P[t[0]], P[t[2]] - P[t[0]]
        pos[Y, X] = P[t[0]] + b * E1 + c * E2
        nor[Y, X] = N[t[0]] * (1 - b - c) + N[t[1]] * b + N[t[2]] * c
        tan[Y, X] = (E1 * e2[1] - E2 * e1[1]) / det; bit[Y, X] = (E2 * e1[0] - E1 * e2[0]) / det
        got[Y, X] = True
    p = snap(layers, pos[got], .010)
    unit = lambda v: v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    n0 = unit(nor[got])
    k = S.eval_layers(layers, p).argmin(0)
    names = np.array([l.name for l in layers])[k]
    col = np.stack([l.color for l in layers])[k].copy(); rough = np.array([l.rough for l in layers], np.float32)[k].copy()
    metal = np.array([l.metal for l in layers], np.float32)[k]; cloth = np.array([l.cloth for l in layers], np.float32)[k]
    S.common_paint(p, names, col, rough, None); paint(p, names, col, rough)
    col *= (1 + .07 * S.noise(p, 38, 12) + .05 * cloth * S.noise(p, 700, 13))[:, None]
    dirt = np.exp(-np.clip(p[:, 1], 0, 1) / .10) * .22 * (names != 'sole')
    col += (np.array([.36, .29, .22]) - col) * dirt[:, None]
    n = S.gradient(layers, p)
    ao = np.ones(len(p), np.float32)
    for e, w in ((.010, .55), (.030, .50), (.075, .40)):
        ao *= 1 - w * np.clip((e - S.distance(layers, p + n * e)) / e, 0, 1)
    col = np.clip(col, 0, 1) * (.42 + .58 * ao)[:, None]
    weave = lambda q: .00016 * (np.sin(q[:, 0] * 2100 + q[:, 2] * 900) + np.sin(q[:, 1] * 2300)) + .00035 * S.noise(q, 330, 14)
    nd = S.gradient(layers, p, .0010, weave); n = unit(n * (1 - cloth[:, None] * .5) + nd * cloth[:, None] * .5)
    eye = names == 'eyes'                                                    # lids would roughen the eyeball's own normals
    if eye.any(): n[eye] = unit(S.mirror(p[eye]) - S.B['eye']) * np.stack([np.sign(p[eye, 0]), np.ones(eye.sum()), np.ones(eye.sum())], 1)
    back = (n * n0).sum(1) < .15; n[back] = n0[back]
    t = unit(tan[got] - n0 * (tan[got] * n0).sum(1, keepdims=True)); hand = np.sign((np.cross(n0, t) * bit[got]).sum(1, keepdims=True)); b = np.cross(n0, t) * hand
    ts = np.stack([(n * t).sum(1), (n * b).sum(1), np.maximum((n * n0).sum(1), .1)], 1); ts = unit(ts)
    maps = dict(color=col, normal=ts * .5 + .5, orm=np.stack([ao, np.clip(rough + .06 * S.noise(p, 60, 15), .05, 1), metal], 1))
    near = ndimage.distance_transform_edt(~got, return_distances=False, return_indices=True)
    out = {}
    for key, val in maps.items():
        im = np.zeros((size, size, 3), np.float32); im[got] = val; im = im[near[0], near[1]][::-1]
        img = Image.fromarray((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8))
        if key == 'orm' and size > 512: img = img.resize((512, 512), Image.LANCZOS)
        out[key] = f'{folder}/{tag}_{key}.png'; img.save(out[key])
    return out


def material(ob, tex, tag):
    mat = bpy.data.materials.new(tag); mat.use_nodes = True
    nt = mat.node_tree; bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')

    def image(key, data):
        node = nt.nodes.new('ShaderNodeTexImage'); node.image = bpy.data.images.load(tex[key]); node.image.pack()
        if data: node.image.colorspace_settings.name = 'Non-Color'
        return node
    nt.links.new(image('color', False).outputs['Color'], bsdf.inputs['Base Color'])
    sep = nt.nodes.new('ShaderNodeSeparateColor'); nt.links.new(image('orm', True).outputs['Color'], sep.inputs['Color'])
    nt.links.new(sep.outputs['Green'], bsdf.inputs['Roughness']); nt.links.new(sep.outputs['Blue'], bsdf.inputs['Metallic'])
    nm = nt.nodes.new('ShaderNodeNormalMap'); nt.links.new(image('normal', True).outputs['Color'], nm.inputs['Color'])
    nt.links.new(nm.outputs['Normal'], bsdf.inputs['Normal'])
    ob.data.materials.append(mat)


def bones():
    b = {'hips': (None, (0, S.HIP_Y, 0)), 'spine': ('hips', (0, S.SPINE_Y, 0)), 'head': ('spine', (0, S.HEAD_Y, 0)), 'arms': ('spine', (0, S.ARMS_Y, 0))}
    for t, sx in (('L', -1), ('R', 1)):
        m = lambda v: (v[0] * sx, v[1], v[2])
        b['leg' + t] = ('hips', (sx * S.LEG_X, S.LEG_Y, 0)); b['knee' + t] = ('leg' + t, (sx * S.LEG_X, S.KNEE_Y, 0)); b['ankle' + t] = ('knee' + t, (sx * S.LEG_X, S.ANKLE_Y, 0))
        b['shoulder' + t] = ('arms', m(S.SHOULDER)); b['elbow' + t] = ('shoulder' + t, m(S.ELBOW)); b['hand' + t] = ('elbow' + t, m(S.WRIST))
    return b


def skeleton():
    """Every bone points straight up, so its rest rotation is identity and the game can pose it like a plain group."""
    arm = bpy.data.objects.new('Rig', bpy.data.armatures.new('Rig')); bpy.context.collection.objects.link(arm)
    bpy.context.view_layer.objects.active = arm; bpy.ops.object.mode_set(mode='EDIT')
    for name, (parent, h) in bones().items():
        e = arm.data.edit_bones.new(name); e.head = (h[0], -h[2], h[1]); e.tail = (h[0], -h[2], h[1] + .08)
        if parent: e.parent = arm.data.edit_bones[parent]
    bpy.ops.object.mode_set(mode='OBJECT')
    return arm


# MakeHuman bone -> game bones. The shoulder girdle is shared with the chest so raised arms don't balloon.
def share(b):
    side = {'L': 'R', 'R': 'L'}.get(b[-1]) if b[-2:-1] == '.' else None     # the game's R bones are on +x, MakeHuman's L
    n = b.split('.')[0]
    if n.startswith(('neck', )): return {'neck01': {'spine': .7, 'head': .3}, 'neck02': {'spine': .35, 'head': .65}}.get(n, {'head': 1})
    if n in ('root', 'pelvis', 'spine05'): return {'hips': 1}
    if n == 'spine04': return {'hips': .5, 'spine': .5}
    if n.startswith(('spine', 'breast')): return {'spine': 1}
    if n == 'clavicle': return {'spine': 1}
    if n == 'shoulder01': return {'spine': .55, 'shoulder' + side: .45}
    if n.startswith('upperarm'): return {'shoulder' + side: 1}
    if n == 'lowerarm02': return {'elbow' + side: .8, 'hand' + side: .2}
    if n.startswith('lowerarm'): return {'elbow' + side: 1}
    if n.startswith(('wrist', 'metacarpal', 'finger')): return {'hand' + side: 1}
    if n.startswith('upperleg'): return {'leg' + side: 1}
    if n.startswith('lowerleg'): return {'knee' + side: 1}
    if n.startswith(('foot', 'toe')): return {'ankle' + side: 1}
    return {'head': 1}


def weights(p, edges, layer):
    """Skin weights from the human underneath; rigid gear follows one bone."""
    from scipy.spatial import cKDTree
    H = S.B['human']; names = [b for b in bones() if b != 'arms']; base = np.zeros((len(H.v), len(names)), np.float32)
    for b, (i, w) in H.bones.items():
        for n, k in share(b).items(): base[i, names.index(n)] += w * k
    body = np.unique(H.f); dist, near = cKDTree(H.v[body]).query(p, k=6)
    k = 1 / (dist + .004) ** 2; M = (base[body][near] * k[..., None]).sum(1); M /= M.sum(1, keepdims=True) + 1e-9
    only = lambda mask, *want: np.where(mask[:, None], np.array([[1.0 / len(want) if n in want else 0 for n in names]], np.float32), M)
    M = only(np.isin(layer, ['vest', 'pouch', 'radio', 'collar', 'cord', 'chain', 'strap', 'bag']), 'spine')
    up = (S.step(1.53, 1.63, p[:, 1]) * (layer == 'hood') * (p[layer == 'hood', 1].max(initial=0) > 1.7))[:, None]   # a worn hood turns with the head
    M = np.where((layer == 'hood')[:, None], np.array([[n == 'head' for n in names]]) * up + np.array([[n == 'spine' for n in names]]) * (1 - up), M).astype(np.float32)
    M = only(np.isin(layer, ['cap', 'peak', 'badge', 'visor', 'shades', 'eyes', 'hair', 'mask']), 'head')
    M = only(np.isin(layer, ['belt', 'buckle']), 'hips')
    foot = np.isin(layer, ['boot', 'sole'])
    for t, side in (('L', p[:, 0] < 0), ('R', p[:, 0] > 0)):
        a = S.step(.15, .085, p[:, 1]) * (foot & side); a = a[:, None]
        one = lambda b: np.array([[n == b for n in names]], np.float32)
        M = np.where((foot & side)[:, None], one('ankle' + t) * a + one('knee' + t) * (1 - a), M)
    rigid = np.isin(layer, ['pouch', 'radio', 'cap', 'peak', 'badge', 'visor', 'shades', 'eyes', 'belt', 'buckle', 'hood', 'collar', 'chain', 'cord', 'bag'])
    deg = np.bincount(edges.ravel(), minlength=len(p))[:, None]
    for _ in range(4):
        acc = np.zeros_like(M); np.add.at(acc, edges[:, 0], M[edges[:, 1]]); np.add.at(acc, edges[:, 1], M[edges[:, 0]])
        M = np.where(rigid[:, None], M, M * .5 + acc / np.maximum(deg, 1) * .5)
    top = np.sort(M, 1)[:, -4][:, None]; M[M < np.maximum(top, .02)] = 0
    return names, M / M.sum(1, keepdims=True)


def main(name, out):
    import time; t0 = time.time(); log = lambda s: print(f'{time.time() - t0:5.0f}s {s}', flush=True)
    tmp = f'{out}/.tmp'; os.makedirs(tmp, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    layers, paint, _ = S.build(name)
    body = joined([open_seam(o) for o in (decimated('Body', clipped(layers, lambda p: np.minimum(p[:, 1] - SPLIT - .005, SIDE - .005 - np.abs(p[:, 0]))), (-.72, -.02, -.24), (.72, 1.64, .24), .0034, TRIS - HEAD_TRIS),
                   decimated('Head', clipped(layers, lambda p: np.maximum(SPLIT - .005 - p[:, 1], np.abs(p[:, 0]) - SIDE - .005)), (-.17, 1.47, -.20), (.17, 1.86, .20), .0017, HEAD_TRIS))])
    log('body mesh'); unwrap(body, 2.6); log('unwrapped'); material(body, textures(body, layers, paint, TEX, tmp, name), name)
    bpy.ops.object.select_all(action='DESELECT')
    log('body textured')
    # First-person arm: right forearm and hand only, at higher resolution, origin at the wrist
    cut = lambda fn: (lambda p: np.maximum(fn(p), -(S.arm_uv(p) - (S.UPPER - .10))))
    sleeve = [S.Layer(l.name, cut(l.fn), 0, l.rough, l.metal, l.cloth) for l in layers if l.name in ('shirt', 'trim', 'glove', 'hand')]
    for l, src in zip(sleeve, [l for l in layers if l.name in ('shirt', 'trim', 'glove', 'hand')]): l.color = src.color
    arm = decimated('FPArm', sleeve, (.34, .98, -.12), (.76, 1.42, .12), .0022, ARM_TRIS)
    unwrap(arm, None); material(arm, textures(arm, sleeve, paint, ARM_TEX, tmp, name + '_arm'), name + '_arm')
    # Re-express the arm in hand space: x = along the fingers, y = thumb side, z = out of the palm
    H = np.stack([S.ARM_DIR, [0, 0, 1], S.PALM_DIR], 1)
    arm.data.vertices.foreach_set('co', to_blender((verts(arm) - S.WRIST) @ H).astype(np.float32).ravel()); arm.data.update()
    if np.linalg.det(H) < 0: arm.data.flip_normals()

    rig = skeleton()
    e = np.empty(len(body.data.edges) * 2, np.int32); body.data.edges.foreach_get('vertices', e)
    co = verts(body); lay = np.array([l.name for l in layers])[S.eval_layers(layers, co).argmin(0)]
    names, M = weights(co, e.reshape(-1, 2), lay)
    for j, n in enumerate(names):
        g = body.vertex_groups.new(name=n)
        for i in np.nonzero(M[:, j])[0]: g.add([int(i)], float(M[i, j]), 'REPLACE')
    body.data.normals_split_custom_set_from_vertices(to_blender(normals(body, layers)).tolist())
    body.parent = rig; body.modifiers.new('Rig', 'ARMATURE').object = rig
    os.makedirs(f'{out}/source', exist_ok=True)
    bpy.ops.export_scene.gltf(filepath=f'{out}/{name}.glb', export_format='GLB', export_image_format='WEBP', export_image_quality=82,
                              export_animations=False, export_skins=True, export_yup=True, export_tangents=False)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(f'{out}/source/{name}.blend'), compress=True)
    print('BUILT', name, len(body.data.polygons), len(arm.data.polygons), os.path.getsize(f'{out}/{name}.glb') // 1024, 'KB')


main(sys.argv[1], sys.argv[2])
