"""Builds guns and vehicles with Blender: python build_props.py <models dir>  ->  guns.glb, vehicles.glb, source/props.blend

Game space: metres, y up. Vehicles face +z and match the colliders in shooter.html; guns point along -z.
Vehicle material names are looked up in the game's own material table, so night lighting and reflections keep working.
"""
import math
import os
import sys

import bpy
import bmesh  # only importable once bpy is loaded

COLOURS = dict(steel=(0x3b3f45, .38, .75), dark=(0x17191c, .5, .3), poly=(0x24272b, .7, 0), orange=(0xf0660f, .5, 0), yellow=(0xf5c211, .45, 0), wood=(0x6b4023, .55, 0),
               brass=(0xc9a13a, .3, 1), glow=(0xff2a1a, .3, 0), danfo=(0xf2b705, .45, .2), black=(0x161616, .6, 0), glass=(0x1b2730, .12, .6), metal=(0x8a8f96, .45, .6),
               tire=(0x1a1a1a, .95, 0), chrome=(0xc8ccd2, .25, .9), lampGlow=(0xfff2c8, .3, 0), lightRed=(0xef4444, .3, 0), lightBlue=(0x3b82f6, .3, 0), white=(0xe8e8e8, .5, 0),
               navy=(0x2a3b5f, .4, .3), brt=(0x1d4ed8, .4, .3), keke=(0x2f9e44, .5, .2), genYellow=(0xe0a800, .6, .3), paint=(0xb91c1c, .35, .45))
V = lambda x, y, z: (x, -z, y)
mats = {}


def mat(name):
    if name not in mats:
        c, r, m = COLOURS[name]
        k = bpy.data.materials.new(name); k.use_nodes = True
        b = next(n for n in k.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
        lin = [((v / 255 + .055) / 1.055) ** 2.4 if v / 255 > .04045 else v / 255 / 12.92 for v in ((c >> 16) & 255, (c >> 8) & 255, c & 255)]
        b.inputs['Base Color'].default_value = (*lin, 1); b.inputs['Roughness'].default_value = r; b.inputs['Metallic'].default_value = m
        mats[name] = k
    return mats[name]


class Model:
    """Collects parts, each bevelled on its own, then joins them into one object with one slot per material."""
    def __init__(self, name): self.name, self.parts = name, []

    def finish(self, bm, m, bevel=0.0, seg=2, angle=35):
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        me = bpy.data.meshes.new('part'); bm.to_mesh(me); bm.free(); me.materials.append(mat(m))
        ob = bpy.data.objects.new('part', me); bpy.context.collection.objects.link(ob); self.parts.append(ob)
        if bevel:
            b = ob.modifiers.new('bevel', 'BEVEL'); b.width = bevel; b.segments = seg; b.limit_method = 'ANGLE'; b.angle_limit = math.radians(angle); b.harden_normals = False
        for p in me.polygons: p.use_smooth = True
        w = ob.modifiers.new('normals', 'WEIGHTED_NORMAL'); w.keep_sharp = False; w.weight = 80
        return ob

    def prism(self, pts, x0, x1, m, bevel=.003, width=None, cuts=(), seg=2):
        """Side outline [(z, y)...] extruded from x0 to x1. width(y) scales x, cuts add edge loops at those heights."""
        bm = bmesh.new(); a = [bm.verts.new(V(x0, y, z)) for z, y in pts]; b = [bm.verts.new(V(x1, y, z)) for z, y in pts]
        n = len(pts); bm.faces.new(a); bm.faces.new(b[::-1])
        for i in range(n): bm.faces.new((a[i], b[i], b[(i + 1) % n], a[(i + 1) % n]))
        for y in cuts: bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, y), plane_no=(0, 0, 1))
        if width:
            for v in bm.verts: v.co.x *= width(v.co.z)
        return self.finish(bm, m, bevel, seg)

    def slab(self, outline, place, depth, m, bevel=0.0, r=.06):
        """A rounded panel: 2D outline mapped to 3D by place(u, v, offset); offset runs from 0 to depth."""
        pts = rounded(outline, r); bm = bmesh.new()
        a = [bm.verts.new(V(*place(u, v, 0))) for u, v in pts]; b = [bm.verts.new(V(*place(u, v, depth))) for u, v in pts]
        n = len(pts); bm.faces.new(a); bm.faces.new(b[::-1])
        for i in range(n): bm.faces.new((a[i], b[i], b[(i + 1) % n], a[(i + 1) % n]))
        return self.finish(bm, m, bevel, 1)

    def box(self, x, y, z, w, h, d, m, bevel=.004, rx=0.0, seg=2):
        c, s = math.cos(rx), math.sin(rx)
        return self.prism([(z + dz * c + dy * s, y + dy * c - dz * s) for dz, dy in ((-d / 2, -h / 2), (d / 2, -h / 2), (d / 2, h / 2), (-d / 2, h / 2))], x - w / 2, x + w / 2, m, bevel, seg=seg)

    def tube(self, a, b, r, m, r2=None, n=16, bevel=0.0):
        bm = bmesh.new(); from mathutils import Vector
        A, B = Vector(V(*a)), Vector(V(*b)); d = B - A
        bmesh.ops.create_cone(bm, cap_ends=True, segments=n, radius1=r, radius2=r if r2 is None else r2, depth=d.length)
        bmesh.ops.transform(bm, matrix=d.to_track_quat('Z', 'Y').to_matrix().to_4x4(), verts=bm.verts)
        bmesh.ops.translate(bm, vec=(A + B) / 2, verts=bm.verts)
        return self.finish(bm, m, bevel, 2, 50)

    def path(self, pts, r, m, n=8):
        for a, b in zip(pts, pts[1:]): self.tube(a, b, r, m, n=n)

    def lathe(self, prof, x, y, z, m, n=28):
        """Wheel-like solid turned about the x axis; prof = [(x offset, radius)...]."""
        bm = bmesh.new(); rings = [[bm.verts.new(V(x + o, y + r * math.cos(t * math.tau / n), z + r * math.sin(t * math.tau / n))) for t in range(n)] for o, r in prof]
        for a, b in zip(rings, rings[1:]):
            for i in range(n): bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
        bm.faces.new(rings[0]); bm.faces.new(rings[-1][::-1])
        return self.finish(bm, m, 0)

    def wheel(self, x, y, z, r=.36, w=.22, rim='metal', n=24):
        s = 1 if x > 0 else -1; q = r * .62
        self.lathe([(s * o, k) for o, k in ((-w / 2, q), (-w / 2, r * .93), (-w * .36, r), (w * .36, r), (w / 2, r * .93), (w / 2, q))], x, y, z, 'tire', n)
        self.lathe([(s * o, k) for o, k in ((w * .1, q), (w * .47, q), (w * .40, q * .86), (w * .22, q * .55), (w * .30, q * .28), (w * .52, q * .20), (w * .52, .01))], x, y, z, rim, n)

    def ball(self, x, y, z, rx, ry, rz, m, n=14):
        bm = bmesh.new(); bmesh.ops.create_uvsphere(bm, u_segments=n, v_segments=max(6, n // 2) if n > 8 else 4, radius=1)
        for v in bm.verts: v.co = (x + v.co.x * rx, -z + v.co.y * rz, y + v.co.z * ry)
        return self.finish(bm, m, 0)

    def done(self):
        bpy.ops.object.select_all(action='DESELECT')
        for o in self.parts:
            o.select_set(True); bpy.context.view_layer.objects.active = o
            for mod in list(o.modifiers): bpy.ops.object.modifier_apply(modifier=mod.name)
            if not o.data.uv_layers: o.data.uv_layers.new(name='UVMap')
            o.data.uv_layers[0].name = 'UVMap'
            project(o.data)
        bpy.ops.object.join(); ob = bpy.context.object; ob.name = self.name; ob.data.name = self.name
        bpy.ops.object.modifier_add(type='TRIANGULATE'); bpy.ops.object.modifier_apply(modifier=ob.modifiers[0].name)
        print('  ', self.name, len(ob.data.polygons), 'triangles')
        return ob


TILE = {}   # material -> metres per texture repeat, for materials that carry a texture in the game


def project(me):
    """Box-mapped UVs in metres for textured materials; a single shared UV for plain ones, so vertices can weld."""
    t = TILE.get(me.materials[0].name); uv = me.uv_layers[0].data
    for p in me.polygons:
        n = [abs(c) for c in p.normal]; a = (1, 2) if n[0] >= max(n[1], n[2]) else (0, 2) if n[1] >= n[2] else (0, 1)
        for i in p.loop_indices:
            c = me.vertices[me.loops[i].vertex_index].co; uv[i].uv = (c[a[0]] / t, c[a[1]] / t) if t else (0, 0)


def rounded(pts, r, seg=4):
    out = []; n = len(pts)
    for i in range(n):
        p0, p, p1 = pts[i - 1], pts[i], pts[(i + 1) % n]
        a = (p0[0] - p[0], p0[1] - p[1]); b = (p1[0] - p[0], p1[1] - p[1]); la, lb = math.hypot(*a), math.hypot(*b); k = min(r, la * .45, lb * .45)
        s = (p[0] + a[0] / la * k, p[1] + a[1] / la * k); e = (p[0] + b[0] / lb * k, p[1] + b[1] / lb * k)
        for j in range(seg + 1):
            t = j / seg; out.append(tuple((1 - t) ** 2 * s[c] + 2 * t * (1 - t) * p[c] + t * t * e[c] for c in (0, 1)))
    return out


def arc(cz, cy, r, a0, a1, n=8):
    return [(cz + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cy + r * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


def lerp_at(table):
    def f(y):
        for (y0, a), (y1, b) in zip(table, table[1:]):
            if y <= y1: return a + (b - a) * max(0, (y - y0) / (y1 - y0))
        return table[-1][1]
    return f


# --- Guns -----------------------------------------------------------------
def rifle():
    g = Model('rifle')
    g.prism([(-.20, -.028), (.20, -.028), (.20, .018), (.185, .032), (-.20, .032)], -.021, .021, 'steel')                                  # receiver
    g.prism([(-.185, .030), (.185, .030), (.180, .050), (.150, .060), (-.180, .060)], -.0185, .0185, 'steel', .006, seg=3)                    # ribbed top cover
    for i in range(5): g.box(0, .0605, -.13 + i * .055, .024, .004, .010, 'dark', .001)
    g.box(.022, .012, .04, .004, .010, .13, 'dark', .001); g.tube((.022, .022, -.06), (.046, .022, -.06), .005, 'steel', n=10)               # selector, charging handle
    g.box(.0215, .014, -.05, .002, .022, .085, 'dark', .0005)
    g.tube((0, .020, -.20), (0, .020, -.505), .0085, 'steel'); g.tube((0, .046, -.20), (0, .046, -.40), .0095, 'steel')                       # barrel, gas tube
    g.box(0, .034, -.405, .018, .040, .026, 'steel', .003); g.tube((0, .003, -.31), (0, .003, -.46), .0035, 'steel', n=8)                      # gas block, rod
    g.prism([(-.205, -.026), (-.205, .030), (-.225, .036), (-.330, .032), (-.345, .024), (-.345, -.012), (-.330, -.026)], -.027, .027, 'orange', .008, seg=3)
    for s in (-1, 1):
        for i in range(3): g.box(s * .0268, .004, -.245 - i * .032, .002, .030, .008, 'dark', .0005)
    g.prism([(-.215, .036), (-.215, .058), (-.335, .056), (-.335, .036)], -.019, .019, 'orange', .008, seg=3)
    g.tube((0, .020, -.50), (0, .020, -.56), .0135, 'dark', r2=.0125); g.box(0, .028, -.535, .030, .005, .030, 'dark', .001)                 # brake
    g.box(0, .058, -.472, .008, .052, .010, 'steel', .002); g.box(0, .045, -.472, .017, .018, .020, 'steel', .003)                            # front sight
    for s in (-1, 1): g.box(s * .009, .078, -.472, .0025, .020, .009, 'steel', .0008)
    g.box(0, .066, -.17, .020, .012, .055, 'steel', .003, rx=-.10); g.box(0, .076, -.150, .022, .010, .008, 'steel', .001)                    # rear sight
    mag = [(-.105, -.028), (-.035, -.028), (-.043, -.085), (-.062, -.140), (-.092, -.195), (-.150, -.170), (-.125, -.120), (-.110, -.070)]
    g.prism(mag, -.0135, .0135, 'dark', .004)
    g.prism([(-.060, -.050), (-.095, -.050), (-.108, -.105), (-.128, -.160), (-.100, -.178), (-.076, -.135)], -.0155, .0155, 'dark', .003)              # pressed rib
    g.prism([(.055, -.028), (.105, -.028), (.150, -.128), (.108, -.136), (.066, -.052)], -.0155, .0155, 'poly', .007, seg=3)                   # grip
    g.path([(0, -.030, -.028), (0, -.062, -.022), (0, -.064, .040), (0, -.034, .062)], .0032, 'steel'); g.box(0, -.043, .020, .006, .028, .007, 'steel', .002, rx=.3)
    g.prism([(.195, .022), (.195, -.026), (.235, -.040), (.400, -.092), (.412, -.088), (.412, .016), (.400, .020)], -.0185, .0185, 'orange', .008, seg=3)
    g.box(0, -.037, .4175, .036, .112, .016, 'dark', .005)
    return g.done()


def shotgun():
    g = Model('shotgun')
    g.prism([(-.155, -.044), (.115, -.044), (.150, -.010), (.150, .022), (.128, .048), (-.155, .048)], -.0225, .0225, 'steel', .007, seg=3)
    g.box(.0232, .016, -.03, .002, .030, .085, 'dark', .0006); g.box(0, -.046, -.05, .030, .004, .080, 'dark', .001)
    g.tube((0, .026, -.15), (0, .026, -.655), .0135, 'steel', n=20); g.tube((0, -.012, -.15), (0, -.012, -.575), .0145, 'steel', n=20)
    g.tube((0, -.012, -.575), (0, -.012, -.600), .0160, 'dark', n=20); g.box(0, .007, -.560, .020, .055, .016, 'dark', .004)
    g.prism([(-.185, -.036), (-.185, .010), (-.200, .015), (-.385, .015), (-.400, .008), (-.400, -.030), (-.385, -.040), (-.200, -.040)], -.026, .026, 'orange', .009, seg=3)
    for i in range(7): g.box(0, -.013, -.215 - i * .026, .0545, .044, .007, 'dark', .002)
    for s in (-1, 1): g.box(s * .016, -.004, -.17, .003, .010, .06, 'steel', .001)
    g.tube((0, .043, -.640), (0, .050, -.640), .004, 'brass', n=10); g.box(0, .055, -.045, .020, .010, .155, 'dark', .002)
    for i in range(9): g.box(0, .061, -.112 + i * .017, .021, .005, .008, 'dark', .0008)
    g.path([(0, -.046, -.010), (0, -.080, -.002), (0, -.080, .058), (0, -.046, .072)], .0035, 'steel'); g.box(0, -.060, .030, .006, .026, .007, 'steel', .002, rx=.3)
    g.prism([(.118, .018), (.112, -.042), (.140, -.066), (.180, -.086), (.215, -.070), (.420, -.108), (.434, -.104), (.434, .010), (.420, .014), (.200, -.002), (.160, .022)], -.020, .020, 'orange', .010, seg=3)
    g.box(0, -.047, .4430, .040, .122, .020, 'dark', .007)
    for i in range(5): g.tube((-.027, -.006, -.095 + i * .030), (-.027, .046, -.095 + i * .030), .0105, 'orange' if i % 2 else 'yellow', n=12)
    for i in range(5): g.tube((-.027, -.020, -.095 + i * .030), (-.027, -.006, -.095 + i * .030), .0110, 'brass', n=12)
    return g.done()


def pistol():
    g = Model('pistol')
    g.prism([(-.115, -.032), (.050, -.032), (.074, -.006), (.074, .024), (.058, .038), (-.100, .038), (-.115, .028)], -.0205, .0205, 'yellow', .006, seg=3)
    g.prism([(-.165, -.036), (-.112, -.036), (-.112, .034), (-.150, .034), (-.165, .022)], -.0235, .0235, 'dark', .005, seg=3)
    for y in (-.014, .014): g.box(0, y, -.1655, .030, .016, .004, 'orange', .001)
    g.box(0, -.046, -.080, .026, .026, .070, 'dark', .005); g.tube((0, -.046, -.116), (0, -.046, -.112), .007, 'glow', n=12)
    for s in (-1, 1):
        g.box(s * .0208, .006, -.030, .002, .026, .075, 'dark', .001)
        for i in range(4): g.box(s * .0208, .010, .040 + i * .0075, .002, .030, .003, 'dark', .0004)
    g.prism([(-.002, -.030), (.052, -.030), (.066, -.050), (.088, -.142), (.036, -.150), (.012, -.060)], -.0165, .0165, 'dark', .008, seg=3)
    for i in range(4): g.box(0, -.066 - i * .018, .046 + i * .0045, .0345, .005, .034, 'poly', .001)
    g.path([(0, -.034, -.046), (0, -.066, -.036), (0, -.066, .006), (0, -.058, .014)], .0045, 'yellow'); g.box(0, -.046, -.008, .007, .026, .008, 'dark', .002, rx=.3)
    g.box(0, .043, -.088, .006, .010, .012, 'dark', .001)
    for s in (-1, 1): g.box(s * .008, .043, .052, .005, .010, .010, 'dark', .001)
    return g.done()


# --- Vehicles ---------------------------------------------------------------
def shell(g, m, half, bottom, top_pts, wheels, wr, widths, cuts, bevel=.05):
    """Body from a side outline with wheel arches cut into the sill. top_pts run from the front sill, over the roof, to the rear sill."""
    pts = list(top_pts)
    for z in sorted(wheels): pts += [(z + wr * math.cos(math.radians(a)), bottom + wr * .95 * math.sin(math.radians(a))) for a in range(180, -1, -20)]
    w = lerp_at(widths)
    g.prism(pts, -half, half, m, bevel, w, cuts, 3)
    g.box(0, bottom + .22, 0, half * 1.7, .42, abs(top_pts[0][0]) * 1.7, 'black', .02)
    return lambda y: half * w(y)


def side(hw, s): return lambda u, v, o: (s * (hw(v) + .004 + o * .5 - .02 * (o == 0)), v, u)
def face(zf, s=1): return lambda u, v, o: (u, v, zf(v) + s * (.004 + o * .5 - .03 * (o == 0)))


def lamp(g, x, y, z, w, h, m, s=1): g.box(x, y, z, w + .05, h + .05, .05, 'chrome', .02); g.box(x, y, z + s * .022, w, h, .03, m, .015)


def danfo():
    g = Model('danfo'); L = 2.56
    front = lerp_at([(.4, L), (.95, L), (1.22, L - .06), (2.02, L - .62), (2.3, L - .8)])
    hw = shell(g, 'danfo', .985, .34, [(L - .03, .34), (L, .55), (L, .95), (L - .06, 1.22), (L - .62, 2.02), (L - .86, 2.20), (L - 1.2, 2.24), (-L + .35, 2.24), (-L + .12, 2.16), (-L + .03, 1.9), (-L, 1.2), (-L, .5), (-L + .03, .34)],
               (-1.6, 1.62), .43, [(.34, .97), (.75, 1.0), (1.22, .995), (2.05, .90), (2.24, .84)], (.62, 1.22, 2.05))
    for s in (-1, 1):
        S = side(hw, s)
        for a, b in ((-2.38, -1.52), (-1.44, -.52), (-.44, .48), (.56, 1.12)): g.slab([(a, 1.33), (b, 1.33), (b, 1.97), (a, 1.97)], S, .012, 'black', r=.09); g.slab([(a + .035, 1.365), (b - .035, 1.365), (b - .035, 1.935), (a + .035, 1.935)], S, .02, 'glass', r=.07)
        g.slab([(1.20, 1.33), (2.20, 1.33), (1.84, 1.97), (1.20, 1.97)], S, .012, 'black', r=.08); g.slab([(1.235, 1.365), (2.12, 1.365), (1.81, 1.935), (1.235, 1.935)], S, .02, 'glass', r=.06)
        for y in (.80, 1.08): g.slab([(-2.5, y - .045), (2.5, y - .045), (2.5, y + .045), (-2.5, y + .045)], S, .012, 'black', r=.01)       # the black danfo stripes
        for z in (.52, 1.16, 2.24): g.slab([(z - .006, .42), (z + .006, .42), (z + .006, 1.30), (z - .006, 1.30)], S, .006, 'black', r=.002)     # door lines
        g.slab([(-1.05, 1.20), (.5, 1.20), (.5, 1.235), (-1.05, 1.235)], S, .03, 'metal', r=.01)                                               # sliding-door rail
        for z in (.66, 1.32): g.box(s * (hw(1.16) + .02), 1.17, z, .03, .03, .14, 'chrome', .01)
        for z in (-1.6, 1.62): g.slab([(z + .47 * math.cos(math.radians(a)), .34 + .45 * math.sin(math.radians(a))) for a in range(0, 181, 20)] + [(z + .41 * math.cos(math.radians(a)), .34 + .39 * math.sin(math.radians(a))) for a in range(180, -1, -20)], S, .03, 'black', r=.005)
        for z in (-1.6, 1.62): g.wheel(s * .87, .37, z, .37, .22)
        g.path([(s * .95, 1.30, 1.98), (s * 1.10, 1.36, 2.02)], .012, 'black'); g.box(s * 1.13, 1.44, 2.02, .05, .26, .15, 'black', .03)
        lamp(g, s * .70, .84, L, .30, .20, 'lampGlow'); lamp(g, s * .84, .92, -L, .13, .34, 'lightRed', -1); g.box(s * .93, .84, L - .01, .08, .16, .06, 'genYellow', .02)
    F = face(front)
    g.slab([(-.86, 1.30), (.86, 1.30), (.76, 1.98), (-.76, 1.98)], F, .012, 'black', r=.12); g.slab([(-.82, 1.34), (.82, 1.34), (.72, 1.94), (-.72, 1.94)], F, .02, 'glass', r=.10)
    g.slab([(-.52, .70), (.52, .70), (.52, .98), (-.52, .98)], F, .02, 'black', r=.04)
    for i in range(4): g.box(0, .74 + i * .067, L + .018, .98, .022, .02, 'chrome', .006)
    g.tube((0, 1.10, L - .02), (0, 1.10, L + .03), .10, 'chrome', n=24)
    for s in (-1, 1): g.tube((s * .1, 1.31, front(1.31) + .03), (s * .62, 1.62, front(1.62) + .03), .009, 'black', n=6)
    B = face(lambda v: -L + max(0, v - 1.2) * .04, -1)
    for s in (-1, 1): g.slab([(s * .06, 1.36), (s * .80, 1.36), (s * .76, 1.92), (s * .06, 1.92)], B, .02, 'glass', r=.08)
    g.box(0, 1.1, -L, .012, 1.4, .012, 'black', .002)
    for z in (L + .04, -L - .04): g.box(0, .48, z, 1.96, .17, .13, 'metal', .04); g.box(0, .50, z + (.055 if z > 0 else -.055), .50, .12, .02, 'white', .005)
    for x in (-.72, .72): g.tube((x, 2.32, -2.0), (x, 2.32, 1.2), .018, 'metal', n=8)                                                         # roof rack
    for i in range(7): g.tube((-.72, 2.32, -2.0 + i * .533), (.72, 2.32, -2.0 + i * .533), .014, 'metal', n=6)
    for x in (-.72, .72):
        for z in (-1.9, -.4, 1.1): g.tube((x, 2.19, z), (x, 2.32, z), .014, 'metal', n=6)
    return g.done()


def car():
    g = Model('car'); L = 2.2
    hw = shell(g, 'paint', .90, .24, [(L - .04, .26), (L, .45), (L - .03, .66), (L - .18, .78), (.98, .93), (.28, 1.36), (.02, 1.42), (-.86, 1.42), (-1.12, 1.36), (-1.66, .99), (-L + .06, .94), (-L, .70), (-L + .02, .40), (-L + .06, .26)],
               (-1.35, 1.36), .37, [(.24, .95), (.55, 1.0), (.88, .975), (1.34, .76), (1.42, .70)], (.55, .92, 1.33), .035)
    zf = lerp_at([(.93, .98), (1.36, .28)]); zb = lerp_at([(.99, -1.66), (1.36, -1.12)])
    for s in (-1, 1):
        S = side(hw, s)
        g.slab([(.80, .95), (.24, 1.31), (-.38, 1.31), (-.38, .95)], S, .018, 'glass', r=.03); g.slab([(-.45, .95), (-.45, 1.31), (-1.02, 1.31), (-1.42, 1.02), (-1.34, .95)], S, .018, 'glass', r=.03)
        for z in (.86, -.415, -1.36): g.slab([(z - .005, .34), (z + .005, .34), (z + .005, .93), (z - .005, .93)], S, .004, 'black', r=.002)
        g.slab([(-.95, .52), (.92, .52), (.92, .56), (-.95, .56)], S, .03, 'black', r=.01)
        for z in (-.25, -1.15): g.box(s * (hw(.84) + .012), .84, z, .025, .026, .13, 'chrome', .008)
        for z in (-1.35, 1.36): g.wheel(s * .80, .315, z, .315, .20, 'chrome')
        g.box(s * .97, .99, .72, .15, .10, .09, 'paint', .03); lamp(g, s * .64, .64, L - .06, .34, .13, 'lampGlow'); lamp(g, s * .66, .76, -L + .02, .34, .13, 'lightRed', -1)
    g.slab([(-.74, .985), (.74, .985), (.60, 1.325), (-.60, 1.325)], face(zf), .018, 'glass', r=.06); g.slab([(-.72, 1.035), (.72, 1.035), (.58, 1.325), (-.58, 1.325)], face(zb, -1), .018, 'glass', r=.06)
    g.box(0, .60, L - .02, .74, .12, .05, 'black', .02)
    for i in range(3): g.box(0, .565 + i * .035, L + .006, .70, .010, .02, 'chrome', .003)
    for z in (L, -L): g.box(0, .40, z, 1.70, .16, .12, 'black', .04); g.box(0, .42, z + (.055 if z > 0 else -.055), .46, .11, .02, 'white', .004)
    return g.done()


def keke():
    g = Model('keke')
    w = lerp_at([(.3, .92), (.7, 1.0), (1.5, .96), (1.75, .86)])
    g.prism([(.42, .34), (.42, .52), (-.18, .52), (-.24, .86), (-1.02, .92), (-1.16, .80), (-1.18, .42), (-1.08, .34)], -.63, .63, 'keke', .04, w, (.7,), 3)
    g.prism([(.40, .34), (.46, .36), (.98, .62), (1.02, .80), (.88, 1.06), (.78, 1.08), (.70, .98), (.76, .74), (.40, .50)], -.40, .40, 'keke', .05, lerp_at([(.3, 1.35), (.6, 1.1), (1.08, 1.0)]), (.7,), 3)
    g.prism([(.80, 1.60), (.62, 1.70), (-1.06, 1.70), (-1.18, 1.60), (-1.18, 1.55), (.78, 1.55)], -.64, .64, 'black', .05, seg=3)                 # canvas roof
    g.prism([(-1.10, .90), (-1.02, .90), (-1.06, 1.56), (-1.16, 1.56)], -.60, .60, 'black', .02)
    g.slab([(-.54, 1.10), (.54, 1.10), (.50, 1.54), (-.50, 1.54)], lambda u, v, o: (u, v, .86 - (v - 1.10) * .16 + o), .012, 'glass', r=.05)
    for s in (-1, 1):
        g.path([(s * .56, 1.06, .86), (s * .57, 1.57, .76)], .022, 'black'); g.path([(s * .60, .84, -.22), (s * .60, 1.57, -.26)], .020, 'black'); g.path([(s * .42, 1.06, .85), (s * .56, 1.06, .86)], .022, 'black')
        g.box(s * .635, .62, -.70, .02, .08, .80, 'genYellow', .008); g.wheel(s * .53, .235, -.72, .235, .13, 'metal', 20); lamp(g, s * .50, .70, -1.18, .14, .10, 'lightRed', -1)
        g.path([(s * .02, 1.10, .60), (s * .30, 1.14, .52), (s * .36, 1.13, .46)], .014, 'metal'); g.tube((s * .30, 1.137, .52), (s * .37, 1.128, .44), .020, 'black', n=10)
        g.path([(s * .40, 1.12, .84), (s * .60, 1.22, .86)], .008, 'metal'); g.box(s * .64, 1.26, .86, .13, .09, .025, 'black', .015)
    g.box(0, .74, -.02, .54, .12, .34, 'black', .04, seg=3); g.box(0, .95, -.55, 1.12, .14, .44, 'black', .05, seg=3); g.box(0, 1.22, -.92, 1.12, .48, .12, 'black', .05, rx=-.12, seg=3); g.box(0, .60, -.02, .36, .20, .26, 'black', .02)
    g.wheel(.001, .235, .92, .235, .12, 'metal', 20); g.wheel(-.001, .235, .92, .235, .12, 'metal', 20)
    g.prism([(.92 + .29 * math.cos(math.radians(a)), .235 + .29 * math.sin(math.radians(a))) for a in range(20, 171, 15)] + [(.92 + .265 * math.cos(math.radians(a)), .235 + .265 * math.sin(math.radians(a))) for a in range(170, 19, -15)], -.09, .09, 'keke', .008)
    lamp(g, 0, .86, 1.0, .17, .17, 'lampGlow'); g.box(0, .40, -1.19, 1.1, .07, .06, 'metal', .02); g.box(0, .56, -1.195, .34, .10, .02, 'white', .004)
    return g.done()


def okada():
    g = Model('okada')
    for z in (-.66, .68):
        g.lathe([(-.045, .235), (-.045, .275), (-.025, .300), (.025, .300), (.045, .275), (.045, .235)], 0, .30, z, 'tire', 26); g.lathe([(-.05, .03), (-.05, .055), (.05, .055), (.05, .03)], 0, .30, z, 'metal', 14)
        g.lathe([(-.028, .222), (-.028, .240), (.028, .240), (.028, .222), (-.028, .222)], 0, .30, z, 'chrome', 26)
        for i in range(12): a = i * math.tau / 12; g.tube((.02 * (-1) ** i, .30, z), (0, .30 + .23 * math.cos(a), z + .23 * math.sin(a)), .0035, 'chrome', n=5)
        f = z > 0; a0, a1 = (25, 150) if f else (35, 165)
        g.prism(arc(z, .30, .345, a0, a1) + arc(z, .30, .332, a1, a0), -.055, .055, 'paint', .004)
    for s in (-1, 1):
        g.tube((s * .075, .30, .68), (s * .075, .92, .50), .018, 'chrome', n=10); g.tube((s * .075, .30, -.66), (s * .06, .42, -.10), .016, 'black', n=8)
        g.tube((s * .10, .34, -.60), (s * .10, .76, -.46), .016, 'black', n=8); g.tube((s * .10, .36, -.595), (s * .10, .60, -.515), .030, 'chrome', n=10)
        g.path([(0, .98, .50), (s * .14, 1.04, .46), (s * .33, 1.02, .36)], .012, 'chrome'); g.tube((s * .25, 1.03, .40), (s * .36, 1.015, .345), .018, 'black', n=10)
        g.path([(s * .17, 1.04, .44), (s * .24, 1.20, .42)], .006, 'chrome'); g.ball(s * .25, 1.22, .42, .055, .04, .012, 'black'); g.tube((s * .06, .40, .10), (s * .20, .40, .10), .012, 'black', n=8)
        g.ball(s * .13, .88, -.62, .022, .022, .028, 'genYellow', 10); g.ball(s * .15, .90, .52, .022, .022, .028, 'genYellow', 10)
    g.path([(0, .88, .46), (0, .74, -.05), (0, .72, -.55)], .024, 'black'); g.path([(0, .84, .45), (0, .38, .26), (0, .34, -.08)], .022, 'black')
    g.prism([(.38, .86), (.34, .95), (.18, .985), (.00, .92), (-.08, .82), (.02, .775), (.30, .78)], -.115, .115, 'paint', .045, seg=4)                       # tank
    g.tube((0, .97, .20), (0, .995, .20), .028, 'chrome', n=14)
    g.prism([(.02, .84), (-.05, .895), (-.35, .875), (-.72, .925), (-.76, .895), (-.70, .84), (-.30, .79), (.0, .79)], -.125, .125, 'black', .03, seg=3)   # seat
    g.prism([(-.06, .78), (-.55, .80), (-.72, .84), (-.60, .72), (-.20, .60)], -.10, .10, 'paint', .015)
    g.box(0, .40, .06, .24, .19, .27, 'metal', .03, seg=3); g.tube((0, .46, .12), (0, .68, .17), .062, 'metal', n=16)
    for i in range(6): g.box(0, .50 + i * .028, .13 + i * .0065, .155, .007, .155, 'metal', .002)
    g.path([(.05, .62, .24), (.09, .44, .32), (.13, .28, .18), (.14, .30, -.20)], .019, 'chrome', 10); g.tube((.14, .30, -.18), (.15, .36, -.72), .036, 'chrome', r2=.044, n=14)
    lamp(g, 0, .92, .60, .13, .13, 'lampGlow'); g.tube((0, .84, -.80), (0, .84, -.76), .045, 'lightRed', n=12)
    for s in (-1, 1): g.path([(s * .09, .84, -.60), (s * .09, .90, -.92)], .010, 'chrome')
    for i in range(4): g.tube((-.09, .85 + i * .013, -.66 - i * .075), (.09, .85 + i * .013, -.66 - i * .075), .008, 'chrome', n=6)
    return g.done()


def brt():
    g = Model('brt'); L = 5.98
    hw = shell(g, 'brt', 1.26, .30, [(L, .32), (L, 1.0), (L - .02, 1.62), (L - .02, 1.64), (-L, 1.64), (-L, .5), (-L + .02, .32)], (-3.55, 3.75), .55, [(.3, .97), (.7, 1), (1.64, 1)], (.7,), .05)
    g.prism([(L - .02, 1.62), (L - .16, 2.70), (L - .30, 2.92), (L - .6, 3.0), (-L + .3, 3.0), (-L + .06, 2.88), (-L, 1.62)], -1.255, 1.255, 'white', .08, lerp_at([(1.6, 1), (2.6, .985), (3.0, .95)]), (2.6,), 3)
    zf = lerp_at([(1.62, L - .02), (2.70, L - .16)]); hw2 = lerp_at([(1.6, 1.255), (2.6, 1.235), (3, 1.19)])
    for s in (-1, 1):
        S = side(hw2, s); lo = side(hw, s); doors = s < 0
        for i in range(8):
            a = -5.75 + i * 1.40; b = a + 1.32
            if doors and i in (3, 7): continue
            g.slab([(a, 1.74), (min(b, 5.62), 1.74), (min(b, 5.62), 2.58), (a, 2.58)], S, .022, 'glass', r=.07)
        if doors:
            for a in (-1.55, 4.05):
                g.slab([(a, .42), (a + 1.32, .42), (a + 1.32, 2.60), (a, 2.60)], lo, .014, 'black', r=.03)
                for k in (0, 1): g.slab([(a + .05 + k * .63, .52), (a + .64 + k * .63, .52), (a + .64 + k * .63, 2.50), (a + .05 + k * .63, 2.50)], lo, .03, 'glass', r=.05)
        g.slab([(-5.9, 1.56), (5.9, 1.56), (5.9, 1.66), (-5.9, 1.66)], lo, .014, 'white', r=.01); g.slab([(-5.9, .46), (5.9, .46), (5.9, .54), (-5.9, .54)], lo, .012, 'white', r=.01) if not doors else None
        for z in (-3.55, 3.75): g.wheel(s * 1.09, .48, z, .48, .30, 'metal', 28)
        lamp(g, s * .92, .78, L, .36, .22, 'lampGlow'); lamp(g, s * 1.05, 1.2, -L, .16, .60, 'lightRed', -1); g.path([(s * 1.15, 2.62, L - .15), (s * 1.38, 2.52, L + .16)], .02, 'black'); g.box(s * 1.38, 2.28, L + .17, .20, .42, .10, 'black', .04)
    g.slab([(-1.14, 1.22), (1.14, 1.22), (1.10, 2.50), (-1.10, 2.50)], face(zf), .024, 'glass', r=.12); g.box(0, 2.70, L - .12, 1.9, .30, .06, 'black', .02)
    for s in (-1, 1): g.tube((s * .12, 1.24, L + .03), (s * .75, 1.80, L), .011, 'black', n=6)
    g.slab([(-.95, 1.80), (.95, 1.80), (.95, 2.55), (-.95, 2.55)], face(lambda v: -L, -1), .02, 'glass', r=.08); g.box(0, .95, -L, 1.6, .60, .03, 'black', .01)
    for i in range(6): g.box(0, .72 + i * .09, -L - .02, 1.5, .03, .03, 'metal', .005)
    for z in (L + .02, -L - .02): g.box(0, .46, z, 2.44, .24, .12, 'black', .04); g.box(0, .46, z + (.06 if z > 0 else -.06), .52, .12, .02, 'white', .004)
    for z in (-3.2, 1.6): g.box(0, 3.06, z, 1.6, .22, 2.0, 'white', .07, seg=3); [g.box(0, 3.172, z - .7 + i * .2, 1.2, .012, .08, 'black', .002) for i in range(8)]
    return g.done()


def blackmaria():
    g = Model('blackmaria')
    hw = shell(g, 'navy', 1.10, .42, [(2.92, .44), (2.95, .80), (2.92, 1.18), (2.70, 1.32), (2.36, 1.38), (1.98, 2.10), (1.80, 2.20), (1.36, 2.22), (1.30, 2.1), (1.30, .60), (-2.90, .60), (-2.90, .44)], (-1.75, 2.15), .52, [(.42, .98), (1.3, 1), (2.22, .88)], (1.36,), .05)
    g.prism([(1.42, .62), (1.42, 2.50), (1.32, 2.60), (-2.84, 2.60), (-2.94, 2.50), (-2.94, .62)], -1.15, 1.15, 'navy', .05, seg=3)
    zf = lerp_at([(1.38, 2.36), (2.10, 1.98)]); box_ = lambda s: (lambda u, v, o: (s * (1.151 + o * .5 - .02 * (o == 0)), v, u))
    for s in (-1, 1):
        S = side(hw, s); g.slab([(1.50, 1.44), (2.24, 1.44), (1.92, 2.06), (1.50, 2.06)], S, .02, 'glass', r=.05); g.slab([(1.455, .66), (1.467, .66), (1.467, 2.1), (1.455, 2.1)], S, .006, 'black', r=.002)
        g.box(s * (hw(1.2) + .02), 1.22, 1.62, .03, .035, .16, 'chrome', .01); B = box_(s)
        g.slab([(-2.9, 1.00), (1.36, 1.00), (1.36, 1.18), (-2.9, 1.18)], B, .012, 'white', r=.01)
        for i in range(3):
            a = -2.55 + i * 1.28; g.slab([(a, 2.08), (a + 1.06, 2.08), (a + 1.06, 2.42), (a, 2.42)], B, .014, 'black', r=.03)
            for k in range(8): g.tube((s * 1.172, 2.08, a + .10 + k * .123), (s * 1.172, 2.42, a + .10 + k * .123), .011, 'metal', n=6)                    # barred windows
        for z in (-1.75, 2.15): g.wheel(s * .99, .44, z, .44, .28, 'metal', 26)
        for z in (-1.75,): g.slab([(z + .60 * math.cos(math.radians(a)), .60 + .50 * math.sin(math.radians(a))) for a in range(0, 181, 20)] + [(z + .52 * math.cos(math.radians(a)), .60 + .42 * math.sin(math.radians(a))) for a in range(180, -1, -20)], B, .05, 'black', r=.005)
        lamp(g, s * .80, .98, 2.93, .30, .22, 'lampGlow'); lamp(g, s * 1.02, .82, -2.93, .14, .30, 'lightRed', -1); g.path([(s * 1.02, 1.5, 2.12), (s * 1.22, 1.56, 2.18)], .014, 'black'); g.box(s * 1.24, 1.68, 2.18, .06, .34, .18, 'black', .03)
        g.tube((s * .62, .55, 3.08), (s * .62, 1.28, 3.10), .035, 'metal', n=12)                                                                        # bull bar
    for y in (.70, 1.0, 1.24): g.tube((-.95, y, 3.09), (.95, y, 3.09), .030, 'metal', n=12)
    g.slab([(-.93, 1.44), (.93, 1.44), (.82, 2.05), (-.82, 2.05)], face(zf), .02, 'glass', r=.08); g.slab([(-.55, .80), (.55, .80), (.55, 1.14), (-.55, 1.14)], lambda u, v, o: (u, v, 2.93 + o), .02, 'black', r=.04)
    for i in range(5): g.box(0, .84 + i * .065, 2.958, 1.04, .020, .02, 'chrome', .004)
    g.box(0, 2.30, 1.62, 1.34, .05, .24, 'black', .02)
    for x, m in ((-.42, 'lightBlue'), (.42, 'lightRed')): g.box(x, 2.38, 1.62, .46, .13, .22, m, .04, seg=3)
    g.box(0, 2.38, 1.62, .30, .13, .22, 'white', .03)
    for s in (-1, 1): g.slab([(s * .04, .72), (s * 1.06, .72), (s * 1.06, 2.44), (s * .04, 2.44)], lambda u, v, o: (u, v, -2.935 - o), .025, 'navy', r=.03); g.box(s * .16, 1.5, -2.98, .04, .34, .03, 'chrome', .01); g.box(s * .55, 2.12, -2.965, .50, .26, .02, 'glass', .01)
    g.box(0, .50, -3.0, 2.2, .10, .22, 'metal', .02); g.box(0, .52, 3.0, 2.14, .20, .10, 'black', .04)
    return g.done()


def truck():
    """Tractor unit and flatbed; the container on the back is a separate model. Same boxes as the collider."""
    g = Model('truck')
    g.prism([(6.60, .62), (6.62, 1.30), (6.52, 1.72), (6.22, 2.72), (6.02, 2.90), (4.62, 2.92), (4.24, 2.80), (4.22, .62)], -1.22, 1.22, 'paint', .07, lerp_at([(.6, 1), (1.7, 1), (2.9, .93)]), (1.72,), 3)
    zf = lerp_at([(1.72, 6.52), (2.72, 6.22)]); hw = lerp_at([(1.7, 1.22), (2.9, 1.135)])
    g.slab([(-1.04, 1.78), (1.04, 1.78), (.98, 2.62), (-.98, 2.62)], face(zf), .02, 'glass', r=.10); g.box(0, 1.16, 6.62, 1.7, .62, .05, 'black', .03)
    for i in range(6): g.box(0, .92 + i * .095, 6.655, 1.6, .03, .02, 'chrome', .006)
    g.box(0, .58, 6.58, 2.44, .36, .22, 'black', .05); g.box(0, 2.98, 6.1, 1.9, .10, .30, 'black', .03)
    for s in (-1, 1):
        S = side(hw, s); g.slab([(5.0, 1.80), (6.14, 1.80), (5.98, 2.56), (5.0, 2.56)], S, .02, 'glass', r=.06)
        for z in (4.92, 6.16): g.slab([(z - .006, .8), (z + .006, .8), (z + .006, 2.6), (z - .006, 2.6)], S, .005, 'black', r=.002)
        lamp(g, s * .98, .92, 6.62, .30, .22, 'lampGlow'); g.path([(s * 1.16, 2.4, 6.2), (s * 1.42, 2.42, 6.42)], .016, 'black'); g.box(s * 1.44, 2.06, 6.42, .07, .60, .22, 'black', .03)
        g.wheel(s * 1.05, .5, 5.6, .5, .30, 'metal', 26); g.box(s * 1.02, .72, 4.75, .34, .10, .5, 'metal', .02); g.tube((s * .95, .72, 3.3), (s * .95, .72, 4.1), .27, 'chrome', n=18)
        for z in (-3.5, -4.6): g.wheel(s * 1.08, .5, z, .5, .30, 'metal', 26); g.wheel(s * .74, .5, z, .5, .26, 'metal', 20)
        g.box(s * .5, 1.02, -.8, .14, .34, 9.3, 'black', .02); g.box(s * 1.20, 1.28, -.8, .08, .22, 9.4, 'paint', .02); lamp(g, s * 1.0, 1.05, -5.48, .26, .14, 'lightRed', -1)
        for i in range(6): g.box(s * 1.243, 1.28, -5 + i * 1.7, .01, .10, .5, 'lightRed' if i % 2 else 'white', .002)
    g.box(0, 1.32, -.8, 2.4, .14, 9.4, 'metal', .02); g.box(0, .52, -5.45, 2.2, .14, .10, 'metal', .03); g.tube((1.0, 1.0, 4.05), (1.0, 3.05, 4.05), .07, 'chrome', n=14)
    return g.done()


if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(f'{out}/source', exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for name, fns in (('guns', (rifle, shotgun, pistol)), ('vehicles', (danfo, car, keke, okada, brt, blackmaria, truck))):
        obs = [f() for f in fns]
        bpy.ops.object.select_all(action='DESELECT')
        for o in obs: o.select_set(True)
        bpy.ops.export_scene.gltf(filepath=f'{out}/{name}.glb', export_format='GLB', use_selection=True, export_yup=True)
        print(name, os.path.getsize(f'{out}/{name}.glb') // 1024, 'KB')
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(f'{out}/source/props.blend'), compress=True)
