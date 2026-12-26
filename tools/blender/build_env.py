"""Builds Oshodi's street furniture, market and building parts: python build_env.py <models dir>  ->  env.glb, source/env.blend

Game space: metres, y up, fronts face +z. Sizes match the colliders in shooter.html. Soft shadows in corners are
baked into vertex colours with Cycles. Material names map to the game's materials; 'paint' and 'pane' are chosen per placement.
"""
import math
import os
import random
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_props as P
from build_props import Model, V, lerp_at

import bmesh

P.COLOURS.update(woodM=(0x8a6239, .9, 0), concrete=(0xb5afa4, .9, 0), roofSlab=(0xb7b0a3, .9, 0), roof=(0x8c5a3c, .7, .25), lamp=(0x5b6168, .5, .6), pane=(0x1b2730, .12, .6), shopIn=(0x3a3028, .9, 0),
                 plastic=(0x2563eb, .6, 0), plasticR=(0xdc2626, .6, 0), cable=(0x111111, .7, 0), tankBlack=(0x1d1f22, .55, 0), checker=(0xc04040, .8, 0), pole=(0x9a948a, .9, 0), bridge=(0xd9d6cf, .9, 0), litter=(0xf1f5f9, .4, 0),
                 **{f'goods{i}': (c, .8, 0) for i, c in enumerate((0xc0392b, 0xe67e22, 0x8e5a2b, 0xd4ac0d, 0x7d3c98, 0x27ae60, 0xecf0f1, 0x2e86c1))})
P.COLOURS['wood'] = P.COLOURS.pop('woodM')
P.TILE.update(wood=1.2, concrete=2, roofSlab=2, roof=2, pole=2, bridge=4, checker=.45)
R = random.Random(7)


def sheet(g, f, nu, nv, m, thick=0.0):
    """Surface f(u, v) -> (x, y, z) for u, v in 0..1, both sides if thick."""
    bm = bmesh.new(); vs = [[bm.verts.new(V(*f(i / nu, j / nv))) for j in range(nv + 1)] for i in range(nu + 1)]
    for i in range(nu):
        for j in range(nv): bm.faces.new((vs[i][j], vs[i + 1][j], vs[i + 1][j + 1], vs[i][j + 1]))
    if thick: bmesh.ops.solidify(bm, geom=bm.faces[:], thickness=thick)
    return g.finish(bm, m)


def heap(g, x, y, z, r, m, size, layers=3, sq=.9):
    for k in range(layers):
        n = max(1, round((layers - k - 1) * 3.1 + 1)); rr = r * (layers - k - 1) / max(1, layers - .6)
        for i in range(n): a = i / n * math.tau + k * .5; g.ball(x + rr * math.cos(a), y + size * (.8 + k * 1.35), z + rr * math.sin(a), size, size * sq, size, m, 6)


def bowl(g, x, y, z, r, m):
    bm = bmesh.new(); n = 14; rings = [[bm.verts.new(V(x + q * math.cos(i * math.tau / n), y + h, z + q * math.sin(i * math.tau / n))) for i in range(n)] for q, h in ((r * .6, 0), (r, r * .5), (r * .9, r * .5), (r * .55, .03))]
    for a, b in zip(rings, rings[1:]):
        for i in range(n): bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
    bm.faces.new(rings[-1]); g.finish(bm, m)


# --- Market goods: each sits on a table top, about 0.85 x 0.75 m
def tomatoes():
    g = Model('tomatoes')
    for x, z, m in ((-.24, .16, 'goods0'), (.2, .18, 'goods1'), (-.02, -.18, 'goods0')): bowl(g, x, 0, z, .20, 'metal'); heap(g, x, .06, z, .15, m, .045)
    return g.done()


def yams():
    g = Model('yams')
    for k in range(3):
        for i in range(4 - k): z = -.2 + i * .13 + k * .065; dx = R.uniform(-.04, .04); g.tube((-.30 + dx, .06 + k * .105, z), (.26 + dx, .06 + k * .105, z + R.uniform(-.03, .03)), .062, 'goods2', r2=.045, n=8, bevel=.02)
    return g.done()


def peppers():
    g = Model('peppers')
    for i, m in enumerate(('goods0', 'goods5', 'goods3', 'goods1')):
        x, z = -.2 + (i % 2) * .4, -.17 + (i // 2) * .34; g.box(x, .07, z, .36, .14, .30, 'wood', .006, seg=1)
        for _ in range(9): g.ball(x + R.uniform(-.13, .13), .15 + R.uniform(0, .03), z + R.uniform(-.1, .1), .045, .035, .03, m, 6)
    return g.done()


def plantain():
    g = Model('plantain')
    for x, m in ((-.2, 'goods3'), (.2, 'goods5')):
        for i in range(8): a = -1.1 + i * .31; p = [(x + math.sin(a) * r, .03 + h, -.05 + math.cos(a) * r * .8) for r, h in ((.05, .16), (.16, .14), (.25, .03))]; g.path(p, .024, m, 6)
    return g.done()


def fabric():
    g = Model('fabric')
    for s, x in enumerate((-.27, 0, .27)):
        for k in range(R.randint(4, 6)): g.box(x + R.uniform(-.01, .01), .03 + k * .055, 0, .24, .05, .58, f'goods{(s * 3 + k * 2) % 8}', .015, seg=1)
    return g.done()


def bottles():
    g = Model('bottles')
    for s, m in ((-1, 'plasticR'), (1, 'plastic')):
        g.box(s * .21, .10, 0, .38, .20, .50, m, .012, seg=1)
        for i in range(3):
            for j in range(4): x, z = s * .21 - .12 + i * .12, -.18 + j * .12; g.tube((x, .18, z), (x, .28, z), .034, 'goods1' if s < 0 else 'goods6', n=7); g.tube((x, .28, z), (x, .34, z), .03, 'goods1' if s < 0 else 'goods6', r2=.012, n=7)
    return g.done()


def shoes():
    g = Model('shoes')
    for i in range(4):
        for j in range(2):
            for k in (-.045, .045): x, z = -.3 + i * .2 + k, -.17 + j * .34; m = ('goods6', 'black', 'goods0', 'goods7')[(i + j) % 4]; g.box(x, .015, z, .075, .03, .25, 'goods6', 0); g.ball(x, .045, z + .05, .036, .035, .075, m, 6); g.ball(x, .06, z - .06, .036, .05, .06, m, 6)
    return g.done()


def boxes():
    g = Model('boxes')
    for x, z, w, h, d, m in ((-.25, -.12, .3, .34, .3, 'goods6'), (.1, -.14, .34, .22, .28, 'goods7'), (.1, -.14, .28, .16, .24, 'goods0'), (-.2, .2, .26, .12, .2, 'goods3'), (.16, .2, .36, .10, .22, 'black')): g.box(x, (.22 if m == 'goods0' else 0) + h / 2, z, w, h, d, m, .008, seg=1)
    for i in range(4): g.box(.03 + i * .09, .115, .2, .07, .012, .14, 'goods7', .004, seg=1)
    return g.done()


# --- Stalls
def table(g, w, h, d, x=0.0, z=0.0, cloth=None):
    for i in range(5): g.box(x, h - .025, z - d / 2 + (i + .5) * d / 5, w, .05, d / 5 - .012, 'wood', 0)
    for sx in (-1, 1):
        for sz in (-1, 1): g.box(x + sx * (w / 2 - .07), h / 2 - .03, z + sz * (d / 2 - .07), .08, h - .06, .08, 'wood', 0)
    for sz in (-1, 1): g.box(x, h - .10, z + sz * (d / 2 - .07), w - .1, .10, .035, 'wood', 0)
    g.box(x, .22, z, w - .12, .03, d - .1, 'wood', 0)
    if cloth:
        fz = z + (d / 2 + .012) * cloth[1]
        sheet(g, lambda u, v: (x - w / 2 + u * w, h + .004 - v * h * .72, fz + cloth[1] * .035 * v * math.sin(u * w * 13)), max(8, int(w * 6)), 2, cloth[0])


def stall():
    g = Model('stall'); table(g, 2.0, .9, 1.1, cloth=('paint', 1))
    for x, m in ((-.55, 'checker'), (.2, 'goods2'), (.6, 'plasticR')): g.box(x, .36, -.05, .42, .26, .5, m, .04, seg=2)
    return g.done()


def umbrella():
    g = Model('umbrella'); n = 8
    g.tube((0, 0, 0), (0, 2.78, 0), .026, 'white', n=10); g.tube((0, 0, 0), (0, .10, 0), .24, 'concrete', r2=.2, n=14)
    def f(u, v):
        a = u * math.tau; q = (u * n) % 1; r = v * 1.62 * (1 - .05 * math.sin(q * math.pi) * v); return (r * math.cos(a), 2.80 - .62 * v ** 1.35 + .05 * v * math.sin(q * math.pi), r * math.sin(a))
    sheet(g, f, n * 3, 4, 'paint', .008)
    def skirt(u, v):
        a = u * math.tau; q = (u * n * 2) % 1; x, y, z = f(u, 1); return (x * 1.004, y - v * (.13 + .05 * math.sin(q * math.pi)), z * 1.004)
    sheet(g, skirt, n * 4, 1, 'white', .006)
    for i in range(n): a = i / n * math.tau; g.tube((0, 2.30, 0), (.85 * math.cos(a), 2.50, .85 * math.sin(a)), .008, 'metal', n=5)
    return g.done()


def market():
    """A 10 m double-sided market block under one sagging tarpaulin."""
    g = Model('market'); L = 10.0
    for s in (-1, 1):
        for i in range(4): table(g, 2.44, 1.0, 1.0, -3.75 + i * 2.5, s * 1.7, ('paint' if i % 2 else f'goods{(i + s) % 8}', s))
        for i in range(5): x = -5 + i * 2.5; g.tube((x, 0, s * 2.55), (x, 2.72, s * 2.55), .045, 'wood', r2=.038, n=8)
        g.tube((-5.2, 2.70, s * 2.55), (5.2, 2.70, s * 2.55), .035, 'wood', n=7)
    for i in range(5): x = -5 + i * 2.5; g.tube((x, 0, 0), (x, 3.12, 0), .05, 'wood', n=8); [g.tube((x, 3.08, 0), (x, 2.70, s * 2.6), .03, 'wood', n=6) for s in (-1, 1)]
    for i in range(8): g.box(-4.375 + i * 1.25, 1.1, 0, 1.20, 2.15, .06, 'wood', 0)
    for s in (-1, 1):
        sheet(g, lambda u, v, s=s: (-5.35 + u * 10.7, 3.16 - .42 * v - .085 * math.sin(u * 4 * math.pi) ** 2 * math.sin(v * math.pi) - .11 * max(0, v - .9) * 10 * (.6 + .4 * math.sin(u * 60)), s * v * 2.95), 32, 5, 'paint')
        for i in range(11): x = -4.6 + i * .92; m = f'goods{(i * 3 + (s > 0)) % 8}'; sheet(g, lambda u, v, x=x, s=s: (x - .2 + u * .4, 2.28 - v * (.62 + .1 * (i % 3)), s * (.09 + .02 * math.sin(u * 9))), 3, 1, m); g.tube((x - .1, 2.30, s * .09), (x + .1, 2.30, s * .09), .008, 'metal', n=4)   # hung clothes
    for x in (-2.5, 2.5): g.tube((x, 2.72, 0), (x, 3.0, 0), .006, 'cable', n=4); g.ball(x, 2.68, 1.2, .05, .06, .05, 'lampGlow', 8); g.tube((x, 2.72, 1.2), (x, 2.98, 1.2), .005, 'cable', n=4)
    return g.done()


def stool():
    g = Model('stool'); g.box(0, .42, 0, .34, .04, .34, 'paint', .015)
    for sx in (-1, 1):
        for sz in (-1, 1): g.tube((sx * .13, .41, sz * .13), (sx * .17, 0, sz * .17), .02, 'paint', n=7)
    return g.done()


def bag():
    """Ghana-must-go bag."""
    g = Model('bag'); g.box(0, .25, 0, .75, .50, .45, 'checker', .07, seg=3)
    for z in (-.12, .12): g.path([(-.16, .49, z), (-.12, .60, z), (.12, .60, z), (.16, .49, z)], .012, 'black', 6)
    g.box(0, .50, 0, .66, .008, .02, 'black', .002, seg=1); return g.done()


def kiosk():
    g = Model('kiosk'); W, H, D = 2.4, 2.2, 2.0
    for s in (-1, 1):
        for i in range(10): g.box(s * (W / 2 - .02), H / 2, -D / 2 + .1 + i * .2, .05, H - .1, .13, 'paint', .015, seg=1)
        g.box(s * (W / 2 - .04), H / 2, 0, .04, H, D - .02, 'paint', .004, seg=1); g.box(s * (W / 2 - .13), H / 2, D / 2 - .03, .26, H, .06, 'paint', .01, seg=1)
    for i in range(12): g.box(-1.1 + i * .2, H / 2, -D / 2 + .02, .13, H - .1, .05, 'paint', .015, seg=1)
    g.box(0, .48, D / 2 - .03, 2.16, .96, .06, 'paint', .01, seg=1); g.box(0, 2.08, D / 2 - .03, 2.16, .24, .06, 'paint', .01, seg=1); g.box(0, 1.1, -D / 2 + .06, 2.3, 2.1, .03, 'shopIn', 0)
    g.box(0, .97, 1.12, 2.3, .05, .45, 'wood', .01); g.box(0, .04, 0, 2.5, .08, 2.1, 'concrete', .01)
    for i in range(6): g.tube((-.95 + i * .38, .98, .97), (-.95 + i * .38, 1.96, .97), .010, 'metal', n=6)
    for y in (1.15, 1.55):
        g.box(0, y, .55, 2.2, .03, .3, 'wood', .004, seg=1)
        for i in range(11): h = R.uniform(.14, .26); g.box(-1.0 + i * .2, y + .015 + h / 2, .56, R.uniform(.08, .15), h, .14, f'goods{R.randint(0, 7)}', 0)
    sheet(g, lambda u, v: (-1.42 + u * 2.84, 2.42 - v * .26 + .018 * math.sin(u * 28 * math.pi), -1.1 + v * 2.75), 56, 1, 'roof', .012)
    for s in (-1, 1): g.tube((s * 1.15, 2.05, .98), (s * 1.3, 2.16, 1.6), .015, 'metal', n=6)
    return g.done()


def container():
    g = Model('container'); L, H, D = 6.06, 2.6, 2.44; n = 20
    def ribs(at, length, count, m):
        pts = []
        for i in range(count): a = -length / 2 + i * length / count; s = length / count; pts += [(a, 0), (a + s * .32, 0), (a + s * .5, .045), (a + s * .82, .045)]
        pts.append((length / 2, 0)); bm = bmesh.new(); lo = [bm.verts.new(V(*at(u, .16, w))) for u, w in pts]; hi = [bm.verts.new(V(*at(u, H - .12, w))) for u, w in pts]
        for i in range(len(pts) - 1): bm.faces.new((lo[i], lo[i + 1], hi[i + 1], hi[i]))
        o = g.finish(bm, m)
        for p in o.data.polygons: p.use_smooth = False
    ribs(lambda u, y, w: (-u, y, D / 2 - .06 + w), L - .24, n, 'paint'); ribs(lambda u, y, w: (u, y, -D / 2 + .06 - w), L - .24, n, 'paint'); ribs(lambda u, y, w: (-L / 2 + .06 - w, y, -u), D - .24, 8, 'paint')
    for x in (-1, 1):
        for z in (-1, 1): g.box(x * (L / 2 - .08), H / 2, z * (D / 2 - .08), .16, H, .16, 'paint', .015, seg=1); [g.box(x * (L / 2 - .09), y, z * (D / 2 - .08), .19, .12, .17, 'metal', .01, seg=1) for y in (.06, H - .06)]
    for y in (.08, H - .07):
        for z in (-1, 1): g.box(0, y, z * (D / 2 - .05), L - .2, .15, .09, 'paint', .012, seg=1)
        for x in (-1, 1): g.box(x * (L / 2 - .05), y, 0, .09, .15, D - .2, 'paint', .012, seg=1)
    g.box(0, H - .05, 0, L - .1, .05, D - .1, 'paint', .005, seg=1); g.box(0, .1, 0, L - .1, .05, D - .1, 'black', 0)
    for s in (-1, 1):
        g.box(L / 2 - .035, H / 2, s * .55, .05, H - .30, 1.04, 'paint', .01, seg=1)
        for z in (.28, .82):
            g.tube((L / 2 + .015, .14, s * z), (L / 2 + .015, H - .14, s * z), .018, 'metal', n=7); g.box(L / 2 + .025, 1.05, s * (z - .10), .02, .035, .24, 'metal', .005, seg=1)
            for y in (.35, 1.3, 2.25): g.box(L / 2 + .012, y, s * z, .03, .07, .09, 'metal', .005, seg=1)
    g.box(L / 2 - .008, 1.9, .55, .006, .34, .5, 'white', 0)
    return g.done()


def genset():
    g = Model('genset')
    for z in (-.27, .27):
        g.path([(-.44, .06, z), (-.44, .66, z), (.44, .66, z), (.44, .06, z), (-.44, .06, z)], .018, 'black', 8)
    for x in (-.44, .44):
        for y in (.06, .66): g.tube((x, y, -.27), (x, y, .27), .018, 'black', n=8)
    g.box(0, .60, 0, .74, .16, .46, 'paint', .05, seg=3); g.tube((0, .67, 0), (0, .71, 0), .045, 'black', n=12); g.box(-.2, .32, 0, .32, .34, .36, 'metal', .03); g.tube((-.02, .32, 0), (.36, .32, 0), .15, 'metal', n=18)
    for i in range(6): g.box(-.2, .22 + i * .045, 0, .36, .010, .40, 'black', .002, seg=1)
    g.box(.24, .40, .235, .32, .22, .05, 'black', .012); [g.tube((.14 + i * .1, .40, .26), (.14 + i * .1, .40, .27), .028, 'white', n=10) for i in range(3)]; g.tube((-.36, .44, -.22), (-.12, .44, -.22), .07, 'metal', n=12)
    return g.done()


def drum():
    g = Model('drum'); prof = [(0, .28), (.02, .30), (.28, .295), (.30, .31), (.32, .295), (.58, .295), (.60, .31), (.62, .295), (.88, .30), (.90, .285), (.875, .27)]
    bm = bmesh.new(); n = 18; rings = [[bm.verts.new(V(r * math.cos(i * math.tau / n), y, r * math.sin(i * math.tau / n))) for i in range(n)] for y, r in prof]
    for a, b in zip(rings, rings[1:]):
        for i in range(n): bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
    bm.faces.new(rings[-1]); g.finish(bm, 'paint'); g.tube((.16, .875, 0), (.16, .895, 0), .035, 'metal', n=8); return g.done()


def lamppost():
    g = Model('lamppost'); g.tube((0, 0, 0), (0, .5, 0), .13, 'lamp', r2=.11, n=12); g.box(0, .02, 0, .36, .04, .36, 'lamp', .01, seg=1); g.tube((0, .5, 0), (0, 6.3, 0), .085, 'lamp', r2=.055, n=10)
    g.path([(0, 6.3, 0), (0, 6.65, .10), (0, 6.86, .40), (0, 6.93, .85), (0, 6.93, 1.2)], .042, 'lamp', 8); g.box(0, 6.92, 1.52, .27, .11, .72, 'lamp', .045, seg=3); g.box(0, 6.858, 1.55, .19, .02, .52, 'lampGlow', .005, seg=1); g.box(0, 1.0, .10, .14, .3, .05, 'black', .01, seg=1)
    return g.done()


def watertank():
    """Ribbed plastic tank on a steel stand; base at roof level."""
    g = Model('watertank')
    for x in (-.5, .5):
        for z in (-.5, .5): g.box(x, .45, z, .07, .9, .07, 'metal', .005, seg=1)
    for z in (-.5, .5): g.tube((-.5, .1, z), (.5, .85, z), .018, 'metal', n=5); g.tube((.5, .1, z), (-.5, .85, z), .018, 'metal', n=5)
    for i in range(6): g.box(-.6 + i * .24, .92, 0, .14, .04, 1.3, 'wood', .005, seg=1)
    prof = [(.94, .58)]
    for i in range(5): y = 1.0 + i * .24; prof += [(y, .62), (y + .16, .62), (y + .18, .595), (y + .22, .595)]
    prof += [(2.2, .60), (2.36, .46), (2.44, .24), (2.46, .22), (2.54, .22), (2.55, .02)]
    bm = bmesh.new(); n = 20; rings = [[bm.verts.new(V(r * math.cos(i * math.tau / n), y, r * math.sin(i * math.tau / n))) for i in range(n)] for y, r in prof]
    for a, b in zip(rings, rings[1:]):
        for i in range(n): bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
    g.finish(bm, 'paint'); g.path([(.62, 1.05, 0), (.75, 1.0, 0), (.75, 0, 0)], .025, 'white', 6); return g.done()


def dish():
    g = Model('dish'); g.tube((0, 0, 0), (0, .8, 0), .03, 'metal', n=8)
    t = math.radians(48); c = lambda r, a, h: (r * math.cos(a), .95 + r * math.sin(a) * math.cos(t) + h * math.sin(t), .05 - r * math.sin(a) * math.sin(t) + h * math.cos(t))
    sheet(g, lambda u, v: c(v * .5 + .001, u * math.tau, .16 * v * v), 20, 4, 'white', .012); g.tube(c(.45, -1.57, .13), c(0, 0, .5), .012, 'metal', n=6); g.tube(c(0, 0, .46), c(0, 0, .56), .035, 'black', n=8); return g.done()


def aircon():
    g = Model('aircon'); g.box(0, 0, .17, .82, .54, .30, 'white', .03, seg=2); g.tube((-.12, 0, .32), (-.12, 0, .325), .215, 'black', n=20)
    for i in range(5): a = i * math.pi / 5; g.tube((-.12 - .21 * math.cos(a), -.21 * math.sin(a), .335), (-.12 + .21 * math.cos(a), .21 * math.sin(a), .335), .005, 'metal', n=4)
    for i in range(6): g.box(.28, -.16 + i * .065, .325, .16, .02, .01, 'black', .002, seg=1)
    for x in (-.3, .3): g.box(x, -.29, .14, .04, .04, .32, 'metal', .004, seg=1)
    g.path([(.38, -.1, .1), (.46, -.3, .06), (.46, -1.1, .04)], .015, 'cable', 5); return g.done()


# --- Building parts. z=0 is the wall face
def bay(name, open_):
    """4 m of ground floor: columns, lintel and a recessed shop front."""
    g = Model(name); D = .45
    for s in (-1, 1): g.box(s * 1.84, 1.8, -.16, .32, 3.6, .44, 'paint', .02, seg=1); g.box(s * 1.84, .14, .08, .40, .28, .10, 'concrete', .01, seg=1)
    g.box(0, 3.15, -.2, 3.40, .9, .40, 'paint', .01, seg=1); g.box(0, .06, .12, 3.9, .12, .5, 'concrete', .02, seg=1)
    if open_:
        g.box(0, 1.4, -D + .02, 3.36, 2.7, .03, 'shopIn', 0)
        for y in (1.18, 1.64, 2.10):
            g.box(0, y, -D + .15, 3.3, .035, .26, 'wood', .004, seg=1); x = -1.55
            while x < 1.55: w, h = R.uniform(.09, .2), R.uniform(.14, .36); g.box(x + w / 2, y + .018 + h / 2, -D + .15, w, h, .17, f'goods{R.randint(0, 7)}', 0); x += w + R.uniform(.01, .05)
        g.box(.35, .50, -.04, 2.6, .94, .20, 'wood', .015, seg=1); g.box(.35, .985, -.02, 2.7, .05, .30, 'wood', .012, seg=1)
        for s in (-1, 1): g.tube((s * .9, 2.70, -.1), (s * .9, 2.56, -.1), .005, 'cable', n=4); g.ball(s * .9, 2.52, -.1, .045, .055, .045, 'lampGlow', 8)
        for i in range(4): g.box(-1.2 + i * .75, 2.58, .0, .3, .30, .015, f'goods{(i * 3 + 1) % 8}', .004, seg=1)          # hanging sachets
    else:
        for i in range(26): g.box(0, .17 + i * .1, -.2, 3.36, .078, .05, 'metal', .018, seg=1)
        g.box(0, .14, -.17, 3.36, .10, .08, 'black', .01, seg=1)
        for s in (-1, 1): g.box(s * 1.65, 1.4, -.16, .07, 2.7, .10, 'lamp', .008, seg=1); g.box(s * .5, .22, -.13, .12, .06, .05, 'chrome', .01, seg=1)
    return g.done()


def window(name, bars):
    """Centre at the origin, 1.9 x 1.5 m."""
    g = Model(name); w, h = 1.9, 1.5
    g.box(0, 0, .01, w, h, .02, 'pane', 0)
    for s in (-1, 1): g.box(s * (w / 2 + .05), 0, .05, .11, h + .2, .12, 'white', .012, seg=1); g.box(0, s * (h / 2 + .05), .05, w + .2, .11, .12, 'white', .012, seg=1)
    g.box(0, -h / 2 - .13, .11, w + .46, .09, .26, 'roofSlab', .015, seg=1); g.box(0, h / 2 + .2, .19, w + .5, .09, .42, 'roofSlab', .015, seg=1)       # sill and sun hood
    if bars:
        for i in range(11): g.tube((-w / 2 + .09 + i * .172, -h / 2, .13), (-w / 2 + .09 + i * .172, h / 2, .13), .010, 'black', n=5)
        for y in (-.4, 0, .4): g.box(0, y, .13, w, .025, .012, 'black', .002, seg=1)
        for i in range(3): bm = [( -.55 + i * .55 + .13 * math.cos(a * math.tau / 10), .2 + .13 * math.sin(a * math.tau / 10), .13) for a in range(11)]; g.path(bm, .008, 'black', 4)
    else:
        for i in range(12): g.box(0, -h / 2 + .07 + i * .124, .05, w, .085, .008, 'pane', 0, rx=-.55)                                        # louvre blades
        g.box(0, 0, .06, .05, h, .09, 'white', .006, seg=1)
    return g.done()


def balcony():
    """4.2 m wide; slab top at y=0."""
    g = Model('balcony'); g.box(0, -.07, .55, 4.2, .14, 1.1, 'roofSlab', .02); g.box(0, .97, 1.05, 4.2, .07, .09, 'roofSlab', .015)
    prof = lerp_at([(0, .05), (.25, .075), (.5, .04), (.8, .055), (1, .05)])
    for i in range(15):
        x = -2.0 + i * .286; pts = [0, .12, .28, .52, .8, .94]
        for a, b in zip(pts, pts[1:]): g.tube((x, a, 1.05), (x, b, 1.05), prof(a), 'white', r2=prof(b), n=7)
    for s in (-1, 1): g.box(s * 2.06, .48, .55, .06, .98, 1.08, 'roofSlab', .01, seg=1)
    sheet(g, lambda u, v: (-1.5 + u * .9, 1.0 - v * .62, 1.12 + .015 * math.sin(u * 12)), 8, 2, 'goods7', .01); sheet(g, lambda u, v: (.3 + u * .6, 1.0 - v * .5, 1.12 + .015 * math.sin(u * 9)), 6, 2, 'goods0', .01)   # washing
    return g.done()


def awning():
    """4 m wide; hangs from y=0 on the wall."""
    g = Model('awning'); sheet(g, lambda u, v: (-2 + u * 4, -.42 * v - .03 * math.sin(v * math.pi), v * 1.7), 8, 4, 'paint', .012)
    sheet(g, lambda u, v: (-2 + u * 4, -.42 - v * (.13 + .05 * abs(math.sin(u * 10 * math.pi))), 1.7), 40, 1, 'white', .008)
    for s in (-1, 0, 1): g.tube((s * 1.9, -.75, .02), (s * 1.9, -.44, 1.66), .016, 'metal', n=6)
    return g.done()


def parapet():
    """Roof edge, 4 m wide."""
    g = Model('parapet'); g.box(0, .40, 0, 4, .8, .2, 'paint', .01, seg=1); g.box(0, .84, 0, 4.0, .10, .34, 'roofSlab', .015, seg=1)
    for i in range(7): g.box(-1.71 + i * .57, .42, .11, .36, .42, .05, 'roofSlab', .012, seg=1)
    return g.done()


# --- Bridge and street
def pier():
    """Bridge support; deck underside at 4.7 m, columns match the 1.1 m colliders."""
    g = Model('pier')
    for s in (-1, 1):
        g.prism([(-.55, 0), (.55, 0), (.55, 3.6), (-.55, 3.6)], s * 2.6 - .55, s * 2.6 + .55, 'concrete', .12, seg=3); g.box(s * 2.6, .15, 0, 1.24, .30, 1.24, 'concrete', .04); g.box(s * 2.6, .62, 0, 1.17, .46, 1.17, 'goods3', .06, seg=1); g.box(s * 2.6, .93, 0, 1.18, .16, 1.18, 'black', .06, seg=1)
    bm_pts = [(-3.75, 4.12), (-3.75, 4.02), (-3.2, 3.42), (3.2, 3.42), (3.75, 4.02), (3.75, 4.12)]
    bm = bmesh.new(); a = [bm.verts.new(V(x, y, -.62)) for x, y in bm_pts]; b = [bm.verts.new(V(x, y, .62)) for x, y in bm_pts]; bm.faces.new(a); bm.faces.new(b[::-1])
    for i in range(6): bm.faces.new((a[i], b[i], b[(i + 1) % 6], a[(i + 1) % 6]))
    g.finish(bm, 'concrete', .04)
    for x in (-2.7, -.9, .9, 2.7): g.box(x, 4.16, 0, .5, .09, .5, 'black', .01, seg=1)
    g.path([(3.9, 4.6, .2), (3.3, 3.3, .66), (3.2, .3, .66)], .06, 'lamp', 8); return g.done()


def girders():
    """11 m of deck underside: four I-beams with cross bracing."""
    g = Model('girders')
    for x in (-2.7, -.9, .9, 2.7):
        g.box(x, 4.45, 0, .09, .46, 11, 'concrete', .01, seg=1); g.box(x, 4.24, 0, .42, .09, 11, 'concrete', .015, seg=1); g.box(x, 4.66, 0, .5, .08, 11, 'concrete', .015, seg=1)
    for z in (-3.6, 0, 3.6): g.box(0, 4.5, z, 5.4, .26, .12, 'concrete', .01, seg=1)
    for s in (-1, 1): g.tube((s * 3.7, 4.55, -5.5), (s * 3.7, 4.55, 5.5), .05, 'lamp', n=8); g.box(s * 1.8, 4.62, 1.8, .22, .06, 1.2, 'lampGlow', .01, seg=1)
    return g.done()


def handrail():
    """Steel rail on the bridge parapet, 4 m."""
    g = Model('handrail')
    for i in range(3): g.box(0, .16, -1.6 + i * 1.6, .05, .32, .07, 'lamp', .008, seg=1)
    for y in (.17, .32): g.tube((0, y, -2), (0, y, 2), .026, 'lamp', n=8)
    return g.done()


def powerpole():
    g = Model('powerpole'); g.prism([(-.13, 0), (.13, 0), (.085, 8.4), (-.085, 8.4)], -.12, .12, 'pole', .02, seg=1)
    g.box(0, 7.9, 0, .12, .12, 2.0, 'wood', .01, seg=1); g.box(0, 7.3, 0, .12, .10, 1.3, 'wood', .01, seg=1)
    for s in (-1, 1): g.tube((0, 7.4, s * .1), (0, 7.86, s * .7), .018, 'metal', n=5)
    for z in (-.8, 0, .8): g.tube((0, 7.95, z), (0, 8.10, z), .05, 'white', r2=.03, n=8); g.ball(0, 8.10, z, .035, .03, .035, 'white', 8)
    for i in range(5): g.path([(.14, 6.6 + i * .1, .02 * i), (.20, 6.5 + i * .08, .14), (.13, 6.3 + i * .1, .1)], .010, 'cable', 4)
    g.box(.16, 1.9, 0, .1, .4, .28, 'lamp', .015, seg=1); return g.done()


def xformer():
    g = Model('xformer'); g.box(0, 6.0, .36, 1.0, .08, .8, 'metal', .01, seg=1); g.box(0, 6.55, .38, .74, .95, .5, 'lamp', .04)
    for s in (-1, 1): [g.box(-.3 + i * .12, 6.5, .38 + s * .31, .03, .7, .13, 'lamp', .005, seg=1) for i in range(6)]
    for x in (-.25, 0, .25): [g.tube((x, 7.02 + k * .055, .38), (x, 7.06 + k * .055, .38), .06, 'goods2', r2=.035, n=8) for k in range(4)]
    return g.done()


def billboard():
    """Frame only; the poster itself stays a separate surface. Base of the panel at y=0."""
    g = Model('billboard')
    for y in (-.04, 3.44 + .0): g.box(0, y, -.1, 8.5, .14, .26, 'lamp', .02, seg=1)
    for s in (-1, 1): g.box(s * 4.2, 1.7, -.1, .14, 3.6, .26, 'lamp', .02, seg=1)
    for i in range(6):
        x = -3.75 + i * 1.5; g.tube((x, 0, -.3), (x, 3.4, -.3), .04, 'lamp', n=6)
        if i < 5: g.tube((x, 0, -.3), (x + 1.5, 3.4, -.3), .025, 'lamp', n=5)
    g.box(0, -.35, .55, 8.2, .04, .7, 'metal', .005, seg=1); g.path([(-4.1, .15, .9), (4.1, .15, .9)], .02, 'metal', 6)
    for i in range(7): g.tube((-4.05 + i * 1.35, -.35, .9), (-4.05 + i * 1.35, .15, .9), .016, 'metal', n=5)
    for i in range(4): x = -3 + i * 2; g.path([(x, -.3, .85), (x, -.1, 1.25)], .02, 'lamp', 5); g.box(x, -.06, 1.27, .34, .12, .18, 'black', .02, seg=1); g.box(x, .005, 1.25, .28, .015, .13, 'lampGlow', 0)
    return g.done()


MODELS = (tomatoes, yams, peppers, plantain, fabric, bottles, shoes, boxes, stall, umbrella, market, stool, bag, kiosk, container, genset, drum, lamppost, watertank, dish, aircon,
          lambda: bay('shopopen', True), lambda: bay('shopshut', False), lambda: window('louvre', False), lambda: window('barred', True), balcony, awning, parapet, pier, girders, handrail, powerpole, xformer, billboard)


def bake_ao(obs):
    """Cycles ambient occlusion into vertex colours, one object at a time so models don't shade each other."""
    sc = bpy.context.scene; sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 24; sc.world = sc.world or bpy.data.worlds.new('World'); sc.world.light_settings.distance = .9
    for o in obs: o.hide_render = True
    for o in obs:
        o.hide_render = False; a = o.data.color_attributes.new('Col', 'FLOAT_COLOR', 'POINT'); o.data.color_attributes.active_color = a
        bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o
        bpy.ops.object.bake(type='AO', target='VERTEX_COLORS')
        n = len(a.data); v = [0.0] * (4 * n); a.data.foreach_get('color', v)
        for i in range(n):
            k = .5 + .5 * min(1, v[4 * i] * 1.12); k = round(k * 24) / 24; v[4 * i:4 * i + 4] = (k, k, k, 1)
        a.data.foreach_set('color', v); o.hide_render = True


if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(f'{out}/source', exist_ok=True); bpy.ops.wm.read_factory_settings(use_empty=True)
    obs = [f() for f in MODELS]; bake_ao(obs)
    bpy.ops.object.select_all(action='DESELECT')
    for o in obs: o.hide_render = False; o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=f'{out}/env.glb', export_format='GLB', use_selection=True, export_yup=True, export_vertex_color='ACTIVE', export_active_vertex_color_when_no_material=True)
    x = 0
    for o in obs: o.location.x = x + o.dimensions.x / 2; x += o.dimensions.x + .6     # laid out in a row for hand editing
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(f'{out}/source/env.blend'), compress=True); print('env', os.path.getsize(f'{out}/env.glb') // 1024, 'KB')
