"""A real human body for the sculpt: MakeHuman's CC0 base mesh, shaped, posed to the game rig and turned into distance grids.

Point MAKEHUMAN at makehuman/data from https://github.com/makehumancommunity/makehuman (its assets are CC0).
"""
import json
import os

import numpy as np
from scipy import ndimage

DATA = os.environ.get('MAKEHUMAN', 'makehuman/makehuman/data')
unit = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

# Shared build: fit young West African man. Faces add their own targets on top.
BUILD = {'macrodetails/african-male-young': 1.0, 'macrodetails/universal-male-young-averagemuscle-averageweight': .65,
         'macrodetails/universal-male-young-maxmuscle-averageweight': .35}


def swing(a, b):
    """Rotation matrix taking direction a to direction b the short way."""
    a, b = unit(np.asarray(a, float)), unit(np.asarray(b, float))
    v, c = np.cross(a, b), a @ b
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c + 1e-9)


def load_base():
    v, faces, groups, g = [], [], [], ''
    for line in open(f'{DATA}/3dobjs/base.obj'):
        if line.startswith('v '): v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith('g '): g = line[2:].strip()
        elif line.startswith('f '): faces.append([int(t.split('/')[0]) - 1 for t in line.split()[1:]]); groups.append(g)
    return np.array(v), faces, np.array(groups)


def target(name, v, w):
    sides = [name] if '/r-' not in name else [name, name.replace('/r-', '/l-')]
    for n in sides:
        t = np.array([[float(x) for x in l.split()] for l in open(f'{DATA}/targets/{n}.target') if l.strip() and l[0] != '#']).reshape(-1, 4)
        v[t[:, 0].astype(int)] += t[:, 1:] * w


class Human:
    def __init__(self, J, face=()):
        """J holds the game rig: joint positions, ARM_DIR/PALM_DIR and the finger paths of the gripping hand (x > 0 side)."""
        v, faces, groups = load_base()
        for n, w in {**BUILD, **dict(face)}.items(): target(n, v, w)
        v *= .1                                                             # decimetres to metres
        rig = json.load(open(f'{DATA}/rigs/default.mhskel'))
        mhw = json.load(open(f'{DATA}/rigs/default_weights.mhw'))['weights']
        jp = {k: v[i].mean(0) for k, i in rig['joints'].items()}
        head = {b: jp[d['head']] for b, d in rig['bones'].items()}; tail = {b: jp[d['tail']] for b, d in rig['bones'].items()}
        parent = {b: d['parent'] for b, d in rig['bones'].items()}
        self.rest = head
        X = {}                                                              # bone -> (3x3, offset): p' = A p + t
        def put(b, A, src, dst): X[b] = (A, np.asarray(dst) - A @ src)
        # Torso: move the pelvis and shoulders onto the rig, stretching evenly between them
        hip = (head['upperleg01.L'] + head['upperleg01.R']) / 2; sh = (head['upperarm01.L'] + head['upperarm01.R']) / 2
        ky = (J['SHOULDER'][1] - J['LEG'][1]) / (sh[1] - hip[1]); kx = J['SHOULDER'][0] / head['upperarm01.L'][0]
        T = np.diag([kx, ky, 1.0]); torso = (T, np.array([0, J['LEG'][1], 0]) - T @ np.array([0, hip[1], (hip[2] + sh[2]) / 2]))
        for b in rig['bones']: X[b] = torso
        neck = lambda b: b.startswith('neck') or b == 'head' or (parent[b] and neck(parent[b]))
        k = J['HEAD_SCALE']; base = torso[0] @ head['neck01'] + torso[1]
        for b in rig['bones']:
            if neck(b): X[b] = (np.eye(3) * k, base + np.array([0, J['NECK_UP'], J['NECK_FWD']]) - k * head['neck01'])
        blend = lambda a, b, w: (a[0] * (1 - w) + b[0] * w, a[1] * (1 - w) + b[1] * w)
        X['neck01'] = blend(torso, X['head'], .4); X['neck02'] = blend(torso, X['head'], .75)
        for s, sx in (('L', 1), ('R', -1)):
            f = np.array([sx, 1, 1.0]); m = lambda p: np.asarray(p) * f
            def limb(names, a, b, A, B, twist=None):
                R = swing(b - a, B - A)
                if twist is not None: R = twist(R)
                d = unit(np.asarray(b) - a); k = np.linalg.norm(B - A) / np.linalg.norm(b - a)
                M = R @ (np.eye(3) + (k - 1) * np.outer(d, d))              # stretch along the bone only
                for n in names: put(f'{n}.{s}', M, a, A)
                return R
            H = lambda n: head[f'{n}.{s}']
            limb(['upperleg01', 'upperleg02'], H('upperleg01'), H('lowerleg01'), m(J['LEG']), m(J['KNEE']))
            limb(['lowerleg01', 'lowerleg02'], H('lowerleg01'), H('foot'), m(J['KNEE']), m(J['ANKLE']))
            for b in rig['bones']:
                if b.endswith('.' + s) and (b.startswith('foot') or b.startswith('toe')): put(b, np.eye(3), H('foot'), m(J['ANKLE']))
            limb(['upperarm01', 'upperarm02'], H('upperarm01'), H('lowerarm01'), m(J['SHOULDER']), m(J['ELBOW']))
            # Hand: knuckle line forward, palm facing the thigh; the forearm takes half of that twist
            across = unit(H('finger2-1') - H('finger5-1')); along = unit((H('finger3-1') + H('finger4-1')) / 2 - H('wrist'))
            across = unit(across - along * (across @ along)); src = np.stack([along, across, np.cross(along, across)], 1)
            ad, fwd = m(J['ARM_DIR']), np.array([0, 0, 1.0]); dst = np.stack([ad, fwd, np.cross(ad, fwd)], 1)
            RH = dst @ src.T
            R0 = limb(['lowerarm01'], H('lowerarm01'), H('wrist'), m(J['ELBOW']), m(J['WRIST']))
            tw = RH @ R0.T; ang = np.arctan2(np.cross(R0 @ across, fwd) @ ad, (R0 @ across) @ fwd)
            def axis(a, t):
                K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
            limb(['lowerarm01'], H('lowerarm01'), H('wrist'), m(J['ELBOW']), m(J['WRIST']), lambda R: axis(ad, ang * .3) @ R)
            limb(['lowerarm02'], H('lowerarm01'), H('wrist'), m(J['ELBOW']), m(J['WRIST']), lambda R: axis(ad, ang * .7) @ R)
            for n in ['wrist'] + [f'metacarpal{i}' for i in range(1, 5)]: put(f'{n}.{s}', RH, H('wrist'), m(J['WRIST']))
            for i, path in enumerate(J['FINGERS'], 1):                      # thumb first; each phalanx follows its path segment
                prev = RH; at = RH @ (H(f'finger{i}-1') - H('wrist')) + m(J['WRIST'])
                for j in range(1, 4):
                    b = f'finger{i}-{j}.{s}'; d = m(np.asarray(path[j]) - path[j - 1])
                    A = swing(prev @ (tail[b] - head[b]), d) @ prev; put(b, A, head[b], at)
                    at = A @ (tail[b] - head[b]) + at; prev = A
        out, tot = np.zeros_like(v), np.zeros(len(v)); self.bones = {}
        for b, w in mhw.items():
            w = np.array(w); i = w[:, 0].astype(int); A, t = X[b]
            out[i] += w[:, 1:] * (v[i] @ A.T + t); tot[i] += w[:, 1]; self.bones[b] = (i, w[:, 1])
        ok = tot > .01; out[ok] /= tot[ok, None]
        self.v, self.ok = out, ok
        tri = lambda q: [(q[0], q[1], q[2]), (q[0], q[2], q[3])] if len(q) == 4 else [tuple(q)]
        pick = lambda f: np.array([t for q, g in zip(faces, groups) if f(g) for t in tri(q)])
        self.f = pick(lambda g: g == 'body'); self.eye_f = pick(lambda g: g == 'helper-l-eye')
        self.eye = out[np.unique(self.eye_f)]
        self.X = X

    def smooth(self, f=None):
        import igl
        f = self.f if f is None else f
        used, inv = np.unique(f, return_inverse=True)
        return igl.loop(np.asfortranarray(self.v[used]), np.asfortranarray(inv.reshape(-1, 3)), 1)[:2]


class Grid:
    """Signed distance on a regular grid over x >= 0 (the body is symmetric), sampled with cubic interpolation."""
    def __init__(self, V, F, lo, hi, h, soft=0.0):
        import igl
        self.lo, self.h = np.array(lo, np.float32), h
        n = np.ceil((np.array(hi) - lo) / h).astype(int) + 1
        P = np.stack(np.meshgrid(*[lo[i] + np.arange(n[i]) * h for i in range(3)], indexing='ij'), -1).reshape(-1, 3)
        S = igl.signed_distance(P, V, F.astype(np.int64), sign_type=igl.SIGNED_DISTANCE_TYPE_FAST_WINDING_NUMBER)[0]
        S = np.asarray(S, np.float32).reshape(n)
        if soft: S = ndimage.gaussian_filter(S, soft / h, mode='nearest')
        self.raw, self.c, self.memo = S, ndimage.spline_filter(S, 3, output=np.float32), {}

    def __call__(self, q):
        # Many layers ask about the same points in a row, so remember the last answers
        key = (len(q), q[::61].tobytes(), q[-1:].tobytes())
        if key in self.memo: return self.memo[key].copy()
        u = (q - self.lo) / self.h; top = np.array(self.c.shape, np.float32) - 1; w = np.clip(u, 0, top)
        far = np.linalg.norm(u - w, axis=1) * self.h                       # outside the box: at least this far away
        d = ndimage.map_coordinates(self.raw, w.T, order=1, mode='nearest') + far
        near = np.abs(d) < .03
        d[near] = ndimage.map_coordinates(self.c, w[near].T, order=3, prefilter=False, mode='nearest') + far[near]
        if len(self.memo) > 1: self.memo.pop(next(iter(self.memo)))
        self.memo[key] = d
        return d.copy()
