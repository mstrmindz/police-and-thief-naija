"""Character sculpting with signed distance fields: clothes and gear built over a real human body (anatomy.py).

Space: metres, y up, the character faces +z, feet at y=0. Arms are sculpted in an A-pose.
Each Layer is one material region: a distance function plus base colour, roughness and metalness.
build(name) returns the layers and a paint function for one character variant.
"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# --- Joints shared with the game rig (shooter.html drives bones with these positions)
HIP_Y, LEG_X, LEG_Y, KNEE_Y, ANKLE_Y = 0.97, 0.095, 0.94, 0.49, 0.06
SPINE_Y, ARMS_Y, HEAD_Y, SHOULDER_X = 1.02, 1.49, 1.57, 0.20
UPPER, FORE, ARM_ANGLE = 0.29, 0.26, np.radians(50)
ARM_DIR = np.array([np.sin(ARM_ANGLE), -np.cos(ARM_ANGLE), 0.0])      # right arm (+x); mirrored for the left
PALM_DIR = np.array([-np.cos(ARM_ANGLE), -np.sin(ARM_ANGLE), 0.0])    # palm faces the thigh
SHOULDER = np.array([SHOULDER_X, ARMS_Y, 0.0])
ELBOW = SHOULDER + ARM_DIR * UPPER
WRIST = ELBOW + ARM_DIR * FORE


EYE = np.array([.0293, 1.671, .0775])      # where the head is placed; hats and face paint are laid out around it


# --- The body underneath: MakeHuman mesh as distance grids, one shared body plus one head per face
def hand_pts(*uvw):
    return [WRIST + ARM_DIR * u + np.array([0, 0, 1.0]) * v + PALM_DIR * w for u, v, w in uvw]


FACES = {   # MakeHuman face targets, one real-looking individual each
    'police_cap': {'head/head-square': .5, 'chin/chin-width-incr': .4, 'nose/nose-width3-incr': .3, 'cheek/r-cheek-bones-incr': .4, 'head/head-age-incr': .35},
    'police_beret': {'head/head-oval': .7, 'nose/nose-scale-horiz-decr': .3, 'mouth/mouth-lowerlip-volume-incr': .3, 'cheek/r-cheek-bones-incr': .7},
    'police_helmet': {'head/head-rectangular': .5, 'nose/nose-volume-incr': .35, 'chin/chin-prominent-incr': .4, 'head/head-fat-incr': .25},
    'thief_hood': {'head/head-oval': .4, 'cheek/r-cheek-inner-decr': .5, 'forehead/forehead-nubian-incr': .4},
    'thief_snap': {'head/head-round': .5, 'nose/nose-width3-incr': .5, 'mouth/mouth-scale-horiz-incr': .3, 'head/head-fat-incr': .2},
    'thief_beanie': {'head/head-triangular': .4, 'forehead/forehead-nubian-incr': .3, 'cheek/r-cheek-volume-decr': .4},
    'thief_shades': {'head/head-diamond': .5, 'chin/chin-height-incr': .3, 'mouth/mouth-upperlip-volume-incr': .3, 'head/head-fat-decr': .4},
}
B = {}      # current body: grids 'body', 'torso', 'head', 'skull', 'hand' plus vertices and weights


def load_body(name):
    import anatomy as A
    fingers = [hand_pts((.022, .034, .010), (.050, .050, .026), (.082, .046, .048), (.104, .036, .058))]
    fingers += [hand_pts((.078, v, .000), (.116, v, .012), (.120, v * .97, .044), (.090, v * .92, .058)) for v in (.031, .0105, -.0105, -.030)]
    J = dict(SHOULDER=SHOULDER, ELBOW=ELBOW, WRIST=WRIST, ARM_DIR=ARM_DIR, LEG=np.array([LEG_X, LEG_Y, 0]), KNEE=np.array([LEG_X, KNEE_Y, 0]),
             ANKLE=np.array([LEG_X, ANKLE_Y + .02, -.02]), HEAD_SCALE=1.0, NECK_UP=0.0, NECK_FWD=0.0, FINGERS=fingers)
    e = A.Human(J, FACES[name]).eye.mean(0)
    J.update(NECK_UP=EYE[1] - e[1], NECK_FWD=EYE[2] - e[2])
    H = A.Human(J, FACES[name]); V, F = H.smooth()
    arm = np.zeros(len(H.v))
    for b, (i, w) in H.bones.items():
        if b[:-2] in ('upperarm01', 'upperarm02', 'lowerarm01', 'lowerarm02', 'wrist') or b.startswith(('metacarpal', 'finger')): arm[i] += w
    TV, TF = H.smooth(H.f[(arm[H.f] < .5).all(1)])
    h = WRIST + ARM_DIR * .05
    B.update(eye=H.eye.mean(0), eye_r=float(np.ptp(H.eye[:, 1]) / 2), human=H,
             body=A.Grid(V, F, (0, .05, -.21), (.70, 1.62, .21), .006, soft=.011),
             torso=A.Grid(TV, TF, (0, .80, -.21), (.30, 1.62, .21), .006, soft=.013),
             head=A.Grid(V, F, (0, 1.44, -.14), (.11, 1.81, .13), .0015),
             skull=A.Grid(V, F, (0, 1.50, -.14), (.11, 1.81, .13), .004, soft=.007),
             hand=A.Grid(V, F, h - np.array([.10, .12, .075]), h + np.array([.10, .10, .085]), .0014))
    return B


def surface(x, y, side=1):
    """Where the clothed torso's front (side 1) or back (-1) is at (x, y), so gear sits on it."""
    t = np.linspace(.22, .0, 441); p = np.stack([np.full(441, abs(x)), np.full(441, y), t * side], 1).astype(np.float32)
    return float(t[np.argmax(torso_core(p) < 0)] * side)


def flank(y):
    t = np.linspace(.27, .05, 441); p = np.stack([t, np.full(441, y), np.zeros(441)], 1).astype(np.float32)
    return float(t[np.argmax(B['body'](p) - .012 < 0)])


# --- Distance primitives (p is an (N, 3) float32 array)
def ell(p, c, r):
    r = np.asarray(r, np.float32)
    q = (p - np.asarray(c, np.float32)) / r
    k0 = np.sqrt((q * q).sum(1)) + 1e-9
    k1 = np.sqrt(((q / r) ** 2).sum(1)) + 1e-9
    return k0 * (k0 - 1) / k1


def cone(p, a, b, ra, rb):
    """Capsule whose radius goes from ra at a to rb at b."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    d = p - a - t[:, None] * ab
    return np.sqrt((d * d).sum(1)) - (ra + (rb - ra) * t)


def box(p, c, h, r=0.004, ry=0.0, rx=0.0, rz=0.0):
    q = p - np.asarray(c, np.float32)
    if ry or rx or rz:
        q = q @ rot(rx, ry, rz)
    q = np.abs(q) - (np.asarray(h, np.float32) - r)
    return np.sqrt((np.maximum(q, 0) ** 2).sum(1)) + np.minimum(q.max(1), 0) - r


def ring(p, c, R, r, sz=1.0, rx=0.0):
    q = p - np.asarray(c, np.float32)
    if rx:
        q = q @ rot(rx, 0, 0)
    d = np.sqrt(q[:, 0] ** 2 + (q[:, 2] / sz) ** 2) - R
    return np.sqrt(d * d + q[:, 1] ** 2) - r


def rot(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    X = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return (Y @ X @ Z).astype(np.float32)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def many(k, *ds):
    d = ds[0]
    for e in ds[1:]:
        d = smin(d, e, k)
    return d


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def band(y, lo, hi):
    return np.maximum(lo - y, y - hi)


def noise(p, f, seed=0):
    """Cheap smooth 3D noise in [-1, 1] from rotated sines."""
    r = np.random.default_rng(seed)
    out = np.zeros(len(p), np.float32)
    for _ in range(5):
        v = r.normal(size=3); v /= np.linalg.norm(v)
        w = r.normal(size=3); w /= np.linalg.norm(w)
        out += np.sin(p @ (v * f * r.uniform(.7, 1.4)).astype(np.float32) + r.uniform(0, 6) + 1.7 * np.sin(p @ (w * f * .6).astype(np.float32)))
    return out / 5


def srgb(h):
    c = np.array([(h >> 16) & 255, (h >> 8) & 255, h & 255], np.float32) / 255
    return c


def mirror(p):
    q = p.copy(); q[:, 0] = np.abs(q[:, 0]); return q


class Layer:
    def __init__(self, name, fn, color, rough=0.85, metal=0.0, cloth=0.0):
        self.name, self.fn, self.color, self.rough, self.metal, self.cloth = name, fn, srgb(color), rough, metal, cloth


# --- Body regions
def arm_uv(q):
    """Along-arm distance, and signed offsets, for the mirrored right arm."""
    d = q - SHOULDER.astype(np.float32)
    return d @ ARM_DIR.astype(np.float32)


def folds(q, amp=0.0035):
    """Cloth creases: sharp ridges running round the limbs, bunched where joints bend and cloth gathers."""
    y, u = q[:, 1], arm_uv(q)
    w = (q - SHOULDER.astype(np.float32)) @ PALM_DIR.astype(np.float32)
    ridge = lambda c, s: np.clip(1 - 1.6 * np.abs(noise(np.stack(c, 1).astype(np.float32), 1.0, s)), 0, 1) ** 2 - .35
    on_arm = step(.03, .09, u) * (q[:, 0] > .15)
    arm = ridge((u * 62 + w * 26, q[:, 2] * 15, w * 15), 3) * (.35 + 1.0 * np.exp(-((u - UPPER) / .07) ** 2) + .8 * np.exp(-((u - .47) / .06) ** 2))
    leg = ridge((y * 48 + q[:, 2] * 22, q[:, 0] * 14, q[:, 2] * 14), 4) * (.30 + 1.0 * np.exp(-((y - KNEE_Y + .02) / .08) ** 2) + 1.3 * np.exp(-((y - .20) / .07) ** 2) + .8 * np.exp(-((y - .86) / .07) ** 2))
    body = ridge((y * 34 + q[:, 0] * 24, q[:, 0] * 11, q[:, 2] * 9), 5) * (.35 + .9 * np.exp(-((y - 1.10) / .08) ** 2) + .5 * np.exp(-((y - 1.36) / .06) ** 2) * step(.05, .13, q[:, 0]))
    low = y < 1.0
    return amp * (arm * on_arm + (1 - on_arm) * np.where(low, leg, body)) + amp * .5 * noise(q, 17, 8)


def pants_fn(jeans):
    ks = np.array([.05, .16, .24, KNEE_Y, .72, .95, 1.10])
    ts = np.array([.014, .013, .012, .010, .012, .012, .011]) if jeans else np.array([.006, .012, .016, .012, .016, .014, .012])
    def f(p):
        q = mirror(p)
        d = B['body'](q) - np.interp(p[:, 1], ks, ts).astype(np.float32)
        d = smin(d, cone(q, (LEG_X, KNEE_Y, -.005), (LEG_X, .13, -.010), .054, .055 if jeans else .049), .03)
        if not jeans:                                    # cargo pockets
            x = flank(.72) + .010
            d = smin(d, box(q, (x, .70, 0), (.016, .075, .058), .010), .012)
            d = smin(d, box(q, (x + .004, .762, 0), (.016, .017, .061), .007), .005)
        d = np.maximum(np.maximum(d, .10 - p[:, 1]), np.maximum(p[:, 1] - 1.06, q[:, 0] - .30))
        return d - folds(q, .0075)
    return f


def torso_core(q, grow=0.0):
    """Outside of the shirt on the trunk, without arms."""
    return B['torso'](q) - .011 - grow


def sleeve(q, grow, wrist_r):
    w = SHOULDER + ARM_DIR * .515
    return smin(B['body'](q) - .008 - grow, cone(q, ELBOW, w, .041 + grow, wrist_r), .02)


def neckline(p):
    """Height of a collar's edge: high at the nape, low at the throat, rising over the trapezius."""
    return 1.552 - .55 * np.clip(p[:, 2], -.06, .09) + np.maximum(np.abs(p[:, 0]) - .060, 0) * 1.6


def top_fn(hoodie):
    g = .008 if hoodie else .0
    def f(p):
        q = mirror(p); u = arm_uv(q)
        loose = g + (.010 * np.exp(-((p[:, 1] - 1.09) / .06) ** 2) + .007 * step(.05, .2, u) if hoodie else .003 * np.exp(-((p[:, 1] - 1.10) / .05) ** 2))
        d = smin(torso_core(q, loose), sleeve(q, loose, .041 if hoodie else .036), .015)
        d = smax(d, (p[:, 1] - neckline(p)) * .8, .008)
        d = np.maximum(d, np.maximum((1.0 if hoodie else 1.02) - p[:, 1], u - .53))
        return d - folds(q, .0085 if hoodie else .0060)
    return f


def hand_fn(grow=0.0, wrist_r=.028):
    """The real hand, closed round a 36 mm handle so it sits properly on a grip or handguard."""
    def f(p):
        q = mirror(p)
        near = np.sqrt(((q - WRIST.astype(np.float32)) ** 2).sum(1)); out = near - .15; m = near < .20
        if m.any(): out[m] = smax(B['hand'](q[m]) - grow, UPPER + FORE - .055 - arm_uv(q[m]), .003)
        return out
    return f


def head_core(p):
    """The head without ears or fine features, for anything worn on it."""
    return B['skull'](mirror(p)) - .0015


def skin_fn(p):
    q = mirror(p)
    return np.maximum(B['head'](q), np.maximum(1.475 - p[:, 1], q[:, 0] + (1.60 - p[:, 1]) * .1 - .104))


def eyes_fn(p):
    return ell(mirror(p), B['eye'], (B['eye_r'] - .0004,) * 3)


def hair_fn(p):
    d = head_core(p) - .0030 - .0010 * noise(p, 420, 9)
    line = 1.716 - np.clip((.055 - p[:, 2]) * .85, -.02, .095)
    return smax(d, line - p[:, 1], .004)


def boot_fn(sneaker):
    def f(p):
        q = mirror(p); q = (q - np.array([LEG_X, 0, 0], np.float32)) / 1.09
        q = q @ rot(0, -.10, 0)
        d = many(.03, cone(q, (0, .06, -.030), (0, .055, .035), .040, .037), cone(q, (0, .050, .04), (.004, .040, .128), .038, .034),
                 cone(q, (0, .07, -.012), (0, (.105 if sneaker else .215), -.006), .043, .049))
        if sneaker:
            d = smin(d, box(q, (0, .098, .035), (.020, .012, .030), .008, rx=.5), .015)  # tongue
        return np.maximum(d, .020 - q[:, 1]) * 1.09
    return f


def sole_fn(sneaker):
    h = .019 if sneaker else .014
    def f(p):
        q = mirror(p); q = (q - np.array([LEG_X, 0, 0], np.float32)) / 1.09
        q = q @ rot(0, -.10, 0)
        d = many(.025, box(q, (0, h, -.035), (.041, h, .042), .012), box(q, (.002, h, .085), (.046, h, .078), .012))
        return d * 1.09
    return f


# --- Outfit builders
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'


def text_mask(text, w=1024, h=256):
    img = Image.new('L', (w, h)); d = ImageDraw.Draw(img); size = 10
    try:
        while d.textlength(text, font=ImageFont.truetype(FONT, size + 4)) < w * .96 and size < h * .95:
            size += 4
        f = ImageFont.truetype(FONT, size)
    except OSError:
        f = ImageFont.load_default(h * .8)
    d.text((w / 2, h / 2), text, fill=255, font=f, anchor='mm')
    return np.asarray(img, np.float32) / 255


def stamp(mask, x, y, cx, cy, w, h):
    """Sample a text mask on the plane rectangle centred at (cx, cy)."""
    u, v = (x - cx) / w + .5, .5 - (y - cy) / h
    ok = (u > 0) & (u < 1) & (v > 0) & (v < 1)
    out = np.zeros(len(x), np.float32)
    H, W = mask.shape
    out[ok] = mask[(v[ok] * (H - 1)).astype(int), (u[ok] * (W - 1)).astype(int)]
    return out


def police(kind, skin):
    zf = lambda x, y: surface(x, y) + .021                       # vest front
    zb = surface(0, 1.30, -1) - .021
    fl = flank(1.0)
    NAVY, BLACK, VEST = 0x2a3246, 0x15171b, 0x1b1f27
    shirt = top_fn(False)
    L = [Layer('skin', skin_fn, skin, .50), Layer('eyes', eyes_fn, 0xc9c0b4, .32), Layer('hair', hair_fn, 0x0d0b0a, .95),
         Layer('pants', pants_fn(False), 0x222936, .88, cloth=1), Layer('shirt', shirt, NAVY, .85, cloth=1),
         Layer('glove', lambda p: np.minimum(hand_fn(.0012)(p), smax(sleeve(mirror(p), .003, .042), np.abs(arm_uv(mirror(p)) - .515) - .022, .004)), BLACK, .62, cloth=.5),
         Layer('boot', boot_fn(False), 0x100f10, .38), Layer('sole', sole_fn(False), 0x0a0a0a, .9)]

    def collar(p):
        q = mirror(p); e = p[:, 1] - np.minimum(neckline(p), 1.572 - .55 * np.clip(p[:, 2], -.06, .09))
        d = np.abs(np.minimum(B['body'](q), B['head'](q)) - .011 - np.clip(e, -.02, .03) * .15) - .0030
        d = smax(d, np.maximum(band(e * .85, -.012, .024), q[:, 0] - .088), .003)
        return smax(d, np.where(p[:, 2] > 0, .004 + np.clip(e + .012, 0, 1) * .75 - q[:, 0], -.1), .003)      # open notch at the throat
    L.append(Layer('collar', collar, NAVY, .85, cloth=1))

    def vest(p):
        q = mirror(p)
        d = torso_core(q, .002) - .018
        d = smax(d, band(p[:, 1], 1.10, 1.60), .010)
        d = smax(d, .092 - np.sqrt((q[:, 0] - .235) ** 2 + ((q[:, 1] - 1.46) * .62) ** 2), .010)   # arm holes
        d = smax(d, .092 - np.sqrt(q[:, 0] ** 2 + (q[:, 1] - 1.585) ** 2), .008)                     # neck hole
        for y in (1.27, 1.305, 1.34):                                                                # MOLLE webbing
            d = smin(d, smax(torso_core(q, .002) - .0215, np.maximum(np.abs(p[:, 1] - y) - .009, q[:, 0] - .125), .002), .0015)
        return d
    L.append(Layer('vest', vest, VEST, .80, cloth=1))

    def gear(p):
        q = mirror(p)
        d = np.minimum(box(q, (.080, 1.185, zf(.08, 1.185) + .008), (.034, .046, .017), .007, ry=.22), box(p, (0, 1.185, zf(0, 1.185) + .010), (.034, .046, .017), .007))
        d = smin(d, np.minimum(box(q, (.080, 1.222, zf(.08, 1.222) + .011), (.036, .014, .018), .005, ry=.22), box(p, (0, 1.222, zf(0, 1.222) + .013), (.036, .014, .018), .005)), .002)
        return np.minimum(d, box(p, (.0, 1.30, zb - .006), (.10, .065, .018), .012))
    L.append(Layer('pouch', gear, 0x262b35, .8, cloth=1))

    zr = zf(.10, 1.405)
    def radio(p):
        d = box(p, (-.100, 1.405, zr + .012), (.021, .042, .014), .005, ry=-.25)
        d = np.minimum(d, cone(p, (-.112, 1.44, zr + .010), (-.117, 1.545, zr - .012), .0045, .003))
        d = np.minimum(d, cone(p, (-.100, 1.36, zr + .014), (-.05, 1.28, zf(.05, 1.28) + .002), .003, .003))
        return np.minimum(d, box(p, (.118, 1.490, zf(.118, 1.49) + .006), (.016, .022, .011), .004, rx=-.45))
    L.append(Layer('radio', radio, 0x0c0d10, .45))

    def belt(p):
        p = p * np.array([-1, 1, 1], np.float32)          # holster on the right hip (-x), pouches on the left
        q = mirror(p)
        d = smax(np.minimum(B['body'](q), B['torso'](q)) - .026, np.maximum(np.abs(p[:, 1] - 1.035) - .024, q[:, 0] - .26), .004)
        d = np.minimum(d, box(p, (fl + .030, .965, .005), (.022, .070, .042), .009, rz=.08))            # holster
        d = np.minimum(d, box(p, (fl + .036, 1.040, .012), (.012, .026, .020), .006))                   # sidearm butt
        d = np.minimum(d, box(p, (-.105, 1.03, surface(.105, 1.03) + .014), (.030, .030, .018), .007, ry=-.6))          # cuff case
        d = np.minimum(d, box(p, (-fl - .022, 1.02, .015), (.018, .040, .030), .007))
        return np.minimum(d, cone(p, (-fl - .012, 1.02, -.055), (-fl - .026, .80, -.055), .013, .012))        # baton
    L.append(Layer('belt', belt, 0x111214, .42))
    L.append(Layer('buckle', lambda p: box(p, (0, 1.035, surface(0, 1.035) + .014), (.024, .019, .006), .003), 0xb9bdc4, .28, 1.0))

    def pads(p):
        q = mirror(p)
        s = B['body'](q) - .026
        d = smax(s - .010, np.maximum(np.hypot((q[:, 0] - LEG_X) / .052, (p[:, 1] - KNEE_Y) / .078) * .06 - .06, .015 - q[:, 2]), .010)
        straps = np.maximum(s, np.minimum(np.abs(p[:, 1] - KNEE_Y - .038), np.abs(p[:, 1] - KNEE_Y + .038)) - .008)
        return smin(d, straps, .004)
    L.append(Layer('pads', pads, 0x14161a, .5))

    if kind == 'cap':
        def cap(p):
            c = p - np.array([0, 1.745, -.004], np.float32); c = c @ rot(-.10, 0, 0)
            d = smax(ell(c, (0, .0, 0), (.091, .30, .107)), band(c[:, 1], -.022, .024), .004)
            top = smax(ell(c, (0, .036, .006), (.130, .030, .140)), -.012 - c[:, 1], .006)
            return np.minimum(smin(d, top, .018), np.maximum(head_core(p) - .010, 1.735 - p[:, 1]))
        def peak(p):
            c = p - np.array([0, 1.728, .070], np.float32); c = c @ rot(.42, 0, 0)
            d = smax(np.sqrt(c[:, 0] ** 2 + (c[:, 2] * .95) ** 2) - .084, np.abs(c[:, 1] + c[:, 0] ** 2 * 1.6) - .0028, .002)
            d = smax(d, .010 - c[:, 2], .002)
            hat = p - np.array([0, 1.745, -.004], np.float32)
            strap = smax(ell(hat, (0, -.014, 0), (.0935, .3, .1095)), np.abs(hat[:, 1] + .014) - .006, .002)
            return np.minimum(d, np.maximum(strap, -p[:, 2]))
        L += [Layer('cap', cap, 0x171b24, .85, cloth=1), Layer('peak', peak, 0x07080a, .18),
              Layer('badge', lambda p: smin(ell(p, (0, 1.762, .109), (.013, .017, .007)), box(p, (0, 1.783, .118), (.010, .005, .004), .002), .004), 0xd9ae3c, .28, 1.0)]
    elif kind == 'beret':
        def beret(p):
            c = p - np.array([.006, 1.768, -.010], np.float32); c = c @ rot(-.05, 0, -.20)
            d = smax(ell(c, (.012, 0, 0), (.108, .036, .112)), -.024 - c[:, 1], .012)
            return smin(d, smax(head_core(p) - .012, np.abs(p[:, 1] - 1.735 - p[:, 0] * -.1) - .012, .004), .012)
        L += [Layer('cap', beret, 0x5a1420, .92, cloth=1),
              Layer('badge', lambda p: ell(p, (-.036, 1.768, .090), (.013, .016, .008)), 0xd9ae3c, .28, 1.0)]
    else:
        def helmet(p):
            d = many(.02, ell(p, (0, 1.708, -.012), (.103, .092, .122)), ell(mirror(p), (.082, 1.672, -.015), (.024, .046, .050)))
            d = smax(d, 1.700 - np.clip((.05 - p[:, 2]) * 1.1, 0, .07) - p[:, 1], .005)
            return d
        def visor(p):
            q = mirror(p)
            d = np.minimum(smax(ell(p, (0, 1.708, -.012), (.108, .098, .127)), np.abs(p[:, 1] - 1.722) - .006, .002),
                           box(q, (.036, 1.738, .108), (.034, .020, .012), .010, ry=.35))
            strap = np.abs(cone(q, (.080, 1.68, 0), (.0, 1.572, .045), .006, .006)) - .0015
            return np.minimum(d, np.maximum(strap, .0))
        L += [Layer('cap', helmet, 0x20242e, .55), Layer('visor', visor, 0x0a0c10, .15)]

    police_t, name_t = text_mask('POLICE'), text_mask(dict(cap='MUSA', beret='BAYO').get(kind, 'TUNDE'), 512, 128)

    def paint(p, lay, col, rough):
        x, y, z = p.T
        v = lay == 'vest'
        m = stamp(police_t, x, y, 0, 1.418, .155, .040) * (v & (z > 0)) + stamp(police_t, -x, y, 0, 1.415, .235, .062) * (z < 0) * (v | (lay == 'pouch'))
        col += (srgb(0xf2f4f6) - col) * m[:, None]
        tape = v & (z > 0) & (np.abs(x - .075) < .036) & (np.abs(y - 1.372) < .009)
        col[tape] = srgb(0xb9a36a)
        n = stamp(name_t, x, y, .075, 1.372, .060, .014) * tape
        col += (srgb(0x1a1a1a) - col) * n[:, None]
        # Nigerian flag patch on the left sleeve
        q = mirror(p); u = arm_uv(q)
        f = (lay == 'shirt') & (x < 0) & (np.abs(u - .115) < .021) & (np.abs(z) < .032) & (((q - SHOULDER) @ PALM_DIR) < 0)
        col[f] = srgb(0x0b8a4b)
        col[f & (np.abs(z) < .0107)] = srgb(0xf5f5f5)
        # belt keepers, cap band
        if kind == 'cap':
            col[(lay == 'cap') & (y < 1.752 + z * .1) & (y > 1.727 + z * .1)] *= .55
    return L, paint, dict(sleeve=NAVY, hand=BLACK, glove=True)


def thief(kind, skin, hoodie, jeans, shoe, extra):
    top = top_fn(True)
    dark = lambda h, k: (int(((h >> 16) & 255) * k) << 16) | (int(((h >> 8) & 255) * k) << 8) | int((h & 255) * k)
    L = [Layer('skin', skin_fn, skin, .50), Layer('eyes', eyes_fn, 0xc9c0b4, .32), Layer('hair', hair_fn, 0x0d0b0a, .95),
         Layer('pants', pants_fn(True), jeans, .88, cloth=1), Layer('hand', hand_fn(), skin, .52),
         Layer('shirt', top, hoodie, .93, cloth=1), Layer('boot', boot_fn(True), shoe, .6), Layer('sole', sole_fn(True), 0xeeece6, .7)]

    def trims(p):
        q = mirror(p); u = arm_uv(q)
        hem = smax(torso_core(q, .010) - .003, np.abs(p[:, 1] - 1.012) - .024, .006)
        hem = np.maximum(hem, .97 - p[:, 1])
        ax = q - SHOULDER.astype(np.float32); r = np.sqrt(np.maximum((ax * ax).sum(1) - u * u, 0))
        cuff = smax(r - .041, np.abs(u - .515) - .026, .006)
        return np.minimum(hem, cuff) - .0010 * np.sin(np.arctan2(p[:, 2], p[:, 0]) * 90) * (p[:, 1] < 1.05)
    L.append(Layer('trim', trims, dark(hoodie, .72), .95, cloth=1))

    def pocket(p):
        q = mirror(p)
        d = smax(torso_core(q, .010) - .0085, band(p[:, 1], 1.052, 1.195), .004)
        d = smax(d, q[:, 0] - (.118 - np.clip((p[:, 1] - 1.09) * .55, 0, .06)), .004)
        return np.maximum(d, -p[:, 2])
    L.append(Layer('pocket', pocket, dark(hoodie, .88), .95, cloth=1))
    def cords(p):                                        # lie on the chest, with a knot at the end
        q = mirror(p); t = torso_core(q, .010)
        d = np.hypot(t - .003, q[:, 0] - .036 - (1.5 - p[:, 1]) * .03) - (.0044 + .0022 * (p[:, 1] < 1.365))
        return np.maximum(smax(d, band(p[:, 1], 1.35, 1.525), .002), -p[:, 2])
    L.append(Layer('cord', cords, 0xe8e6df, .8))
    if kind == 'hood':
        def hood(p):
            d = np.abs(many(.03, np.where(p[:, 1] > 1.6, head_core(p) - .024, .1), ell(p, (0, 1.690, -.022), (.106, .118, .122)), ell(p, (0, 1.575, -.026), (.112, .080, .100)))) - .006
            d = smax(d, -many(.02, ell(p, (0, 1.672, .115), (.074, .094, .100)), ell(p, (0, 1.59, .11), (.052, .06, .085))), .006)
            d = smax(d, 1.500 - p[:, 1], .01)
            return d - .002 * noise(p, 40, 5)
        L.append(Layer('hood', hood, hoodie, .93, cloth=1))
    else:
        def hood_down(p):
            c = p - np.array([0, 1.562, -.030], np.float32); c = c @ rot(.50, 0, 0)
            back = np.clip(-c[:, 2] / .1, 0, 1)
            d = np.sqrt((np.sqrt(c[:, 0] ** 2 + (c[:, 2] * 1.02) ** 2) - .094) ** 2 + (c[:, 1] * (1 - .25 * back)) ** 2) - (.021 + .020 * back)
            return d - .003 * noise(p, 45, 5)
        L.append(Layer('hood', hood_down, hoodie, .93, cloth=1))
    if kind == 'snap':
        cc = extra['cap']
        def cap(p):
            d = smax(ell(p, (0, 1.700, -.010), (.088, .100, .106)), 1.722 - p[:, 1], .003)
            c = p - np.array([0, 1.731, .085], np.float32); c = c @ rot(.16, 0, 0)
            b = smax(np.sqrt(c[:, 0] ** 2 + (c[:, 2] * .82) ** 2) - .082, np.abs(c[:, 1] + c[:, 0] ** 2 * 2.2) - .0028, .002)
            b = smax(b, -c[:, 2] - .012, .002)
            return many(.004, d, np.maximum(head_core(p) - .008, 1.722 - p[:, 1]), b, ell(p, (0, 1.800, -.010), (.008, .006, .008)))
        L.append(Layer('cap', cap, cc, .85, cloth=1))
    if kind == 'beanie':
        def beanie(p):
            d = smax(ell(p, (0, 1.702, -.012), (.089, .108, .107)), 1.735 - p[:, 1], .004)
            d = d - .0016 * np.sin(np.arctan2(p[:, 0], p[:, 2] + .012) * 60)
            fold = smax(ell(p, (0, 1.702, -.012), (.0945, .150, .1125)), np.abs(p[:, 1] - 1.735) - .019, .006)
            d = np.minimum(d, np.maximum(head_core(p) - .008, 1.73 - p[:, 1]))
            return np.minimum(d, fold - .0013 * np.sin(np.arctan2(p[:, 0], p[:, 2] + .012) * 60))
        L.append(Layer('cap', beanie, extra['cap'], .95, cloth=1))
    if extra.get('mask'):
        def mask(p):
            q = mirror(p)
            d = many(.02, head_core(p) - .008, ell(q, (0, 1.622, .090), (.026, .036, .026)))
            top_ = 1.650 + np.clip(.012 - np.abs(p[:, 0]) * .25, 0, .012)
            d = smax(d, p[:, 1] - top_, .003)
            d = smax(d, 1.535 - p[:, 1] - np.clip(p[:, 2], 0, .1) * .35, .004)
            knot = many(.006, ell(p, (0, 1.640, -.118), (.018, .014, .014)), cone(p, (.004, 1.636, -.120), (.030, 1.565, -.128), .009, .012), cone(p, (-.004, 1.636, -.120), (-.022, 1.575, -.132), .009, .011))
            return np.minimum(d, knot) - .0016 * noise(p, 60, 8)
        L.append(Layer('mask', mask, extra['mask'], .9, cloth=1))
    if extra.get('shades'):
        def shades(p):
            q = mirror(p)
            d = smax(ell(q, (.034, 1.671, .088), (.026, .017, .022)), .078 - p[:, 2], .003)
            d = smin(d, cone(q, (0, 1.677, .106), (.012, 1.677, .104), .003, .003), .003)
            return np.minimum(d, cone(q, (.058, 1.676, .080), (.084, 1.672, -.010), .0032, .0028))
        L.append(Layer('shades', shades, 0x08090b, .08))
    if extra.get('chain'):
        def chain(p):
            x, y, z = p.T
            t = torso_core(mirror(p), .010) - .004
            f = 1.392 + x * x * 11; g = np.sqrt(1 + (22 * x) ** 2)
            d = np.hypot(t, (y - f) / g) - (.0050 + .0007 * np.sin(np.hypot(x * 1.6, y - 1.39) * 700))
            d = np.maximum(np.maximum(d, y - 1.585), -z)
            return np.minimum(d, np.maximum(box(np.stack([x, y, t], 1), (0, 1.375, .001), (.015, .019, .006), .004), -z))
        L.append(Layer('chain', chain, 0xe0b23c, .22, 1.0))
    if extra.get('bag'):
        def strap(p):
            n = np.array([.64, .768, 0], np.float32)
            off = p @ n - (n @ np.array([0, 1.30, 0], np.float32))
            return np.maximum(smax(torso_core(mirror(p), .010) - .0075, np.abs(off) - .019, .003), p[:, 1] - 1.60)
        bz = surface(.05, 1.205) + .034
        def bag(p):
            return smin(box(p, (.055, 1.205, bz), (.085, .055, .030), .018, rz=.18), box(p, (.050, 1.20, bz + .028), (.060, .030, .008), .007, rz=.18), .004)
        L += [Layer('strap', strap, 0x17181b, .7, cloth=1), Layer('bag', bag, 0x1c1e22, .7, cloth=1)]

    def paint(p, lay, col, rough):
        x, y, z = p.T
        j = lay == 'pants'
        q = mirror(p)
        fade = np.exp(-((y - .72) / .13) ** 2) * step(.0, .08, z) + .6 * np.exp(-((y - KNEE_Y) / .06) ** 2) * step(.02, .06, z)
        col += (col * 1.75 + .05 - col) * (fade * .55 * j)[:, None]
        seam = j & (np.abs(q[:, 2]) < .0022) & (q[:, 0] > .1)
        col[seam] *= .55
        if extra.get('rip'):
            r = j & (x > 0) & (z > .03) & (np.abs(y - KNEE_Y - .012) + .012 * noise(p, 300, 2) < .020) & (np.abs(x - LEG_X) < .036)
            col[r] = srgb(skin)
            t = r & (np.sin(y * 1100) > .55); col[t] = srgb(0xd9dce2)
        s = lay == 'boot'
        stripe = s & (z > .0) & (z < .085) & (np.abs(y - .062 - (z - .04) * .5) < .0065) & (np.abs(q[:, 0] - LEG_X) > .022)
        col[stripe] = srgb(0x15161a if shoe > 0x909090 else 0xf4f4f4)
        lace = s & (np.abs(q[:, 0] - LEG_X) < .018) & (z > .045) & (z < .11) & (np.sin(z * 620) > .2)
        col[lace] = srgb(0xf4f4f4 if shoe < 0x909090 else 0x2a2a2a)
        if extra.get('mask'):                             # bandana print
            m = lay == 'mask'
            a, b = x * 260, y * 260
            dots = (np.sin(a) * np.sin(b) > .72) | ((np.sin(a * .5 + 1) * np.sin(b * .5 + 2)) > .88)
            col[m & dots] = srgb(0xe9e4da)
        if kind == 'snap':
            logo = (lay == 'cap') & (z > .06) & (np.hypot(x, y - 1.766) < .019)
            col[logo] = srgb(0xf4f4f4)
            col[logo & (np.hypot(x, y - 1.766) < .013)] = srgb(0x0b8a4b)
    return L, paint, dict(sleeve=hoodie, hand=skin, glove=False)


_variants = {
    'police_cap': lambda: police('cap', 0x5f3b26),
    'police_beret': lambda: police('beret', 0x74482d),
    'police_helmet': lambda: police('helmet', 0x4b2d1e),
    'thief_hood': lambda: thief('hood', 0x5a3723, 0x7d1f24, 0x2f4263, 0xeeeeee, dict(mask=0x16171a, chain=1)),
    'thief_snap': lambda: thief('snap', 0x6d432a, 0x4c5a34, 0x25272c, 0xb32025, dict(cap=0x14161a, chain=1, bag=1)),
    'thief_beanie': lambda: thief('beanie', 0x472a1c, 0xb98a22, 0x37507c, 0x16171a, dict(cap=0x17181b, mask=0xa51d22, rip=1)),
    'thief_shades': lambda: thief('bare', 0x7b4d31, 0x2c4f73, 0x4a4438, 0xf0f0f0, dict(shades=1, bag=1, rip=1)),
}


def build(name):
    load_body(name)
    return _variants[name]()


# --- Shared surface evaluation
LIP = 1.5915


def common_paint(p, lay, col, rough, skin):
    """Skin tone variation, lips, brows, irises, stubble."""
    x, y, z = p.T
    q = mirror(p); ax = q[:, 0]
    s = lay == 'skin'
    n = noise(p, 55, 4) * .5 + noise(p, 190, 6) * .5
    col *= (1 + .05 * n * s)[:, None]
    warm = np.exp(-(((ax - .043) / .02) ** 2 + ((y - 1.635) / .018) ** 2)) + np.exp(-((ax / .016) ** 2 + ((y - 1.625) / .012) ** 2))
    col += (np.array([.10, .02, .0], np.float32)) * (warm * s * (z > .05) * .35)[:, None]
    up, lo = LIP + (.0150 - .0025 * np.exp(-(ax / .005) ** 2)) * np.sqrt(np.clip(1 - (ax / .027) ** 2, 0, 1)), LIP - .0185 * np.sqrt(np.clip(1 - (ax / .025) ** 2, 0, 1))
    lk = (s & (z > .05) & (ax < .027)) * np.clip(np.minimum(up - y, y - lo) / .0022, 0, 1)
    lip = lk > .5
    col += (col * np.where(y < LIP, 1.12, .82)[:, None] * np.array([1.0, .86, .86], np.float32) + np.array([.02, .0, .005], np.float32) - col) * lk[:, None]
    rough[lip] = .34
    crease = s & (z > .05) & (ax < .026) & (np.abs(y - LIP) < .0011); col[crease] *= .35
    brow = s & (z > .045) & (np.abs(y - 1.6925 + (ax - .03) ** 2 * 5) < .0036 * np.clip((.056 - ax) / .03, .3, 1) + .0005 * np.sin(ax * 2600 + y * 900)) & (ax > .012) & (ax < .053)
    col[brow] = srgb(0x120d0a)
    socket = np.exp(-(((ax - EYE[0]) / .017) ** 2 + ((y - 1.671) / .012) ** 2)) * s * (z > .05)
    col *= (1 - .32 * socket)[:, None]
    jaw = s * step(1.632, 1.605, y) * step(1.515, 1.545, y) * step(-.03, .02, z) * ~lip                 # shaved stubble
    col *= (1 - jaw * (.16 + .05 * noise(p, 900, 3)))[:, None]
    edge = 1.716 - np.clip((.055 - z) * .85, -.02, .095) - y                                              # hairline fade
    fade = s * np.clip(1 - edge / .026, 0, 1) * (.80 + .20 * noise(p, 700, 21))
    col += (srgb(0x17110e) - col) * np.clip(fade * .85, 0, 1)[:, None]
    e = lay == 'eyes'
    r = np.hypot(ax - EYE[0], y - EYE[1])
    col[e & (r < .0068)] = srgb(0x2c170c); col[e & (r < .0032)] = srgb(0x050505)
    col[e & (r < .0076) & (r > .0062)] = srgb(0x140b07)
    glint = e & (np.hypot(ax - EYE[0] - .002, y - 1.6735) < .0013); col[glint] = 1
    knuckle = noise(p, 160, 7)
    hand = lay == 'hand'
    col *= (1 + .07 * knuckle * hand)[:, None]


def eval_layers(layers, p):
    d = np.stack([l.fn(p) for l in layers])
    return d


def distance(layers, p):
    d = layers[0].fn(p)
    for l in layers[1:]:
        d = np.minimum(d, l.fn(p))
    return d


def gradient(layers, p, e=.0012, detail=None):
    g = np.zeros_like(p)
    for i, s in enumerate(((1, -1, -1), (-1, -1, 1), (-1, 1, -1), (1, 1, 1))):
        v = np.array(s, np.float32)
        q = p + v * e
        d = distance(layers, q)
        if detail is not None:
            d = d - detail(q)
        g += v * d[:, None]
    return g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-9)


def mesh_volume(layers, lo, hi, h, block=16):
    """Marching cubes over a sparse block grid; only blocks near the surface are evaluated."""
    from skimage.measure import marching_cubes
    lo, hi = np.array(lo, np.float32), np.array(hi, np.float32)
    n = (np.ceil((hi - lo) / h / block).astype(int)) * block + 1
    vol = np.full(n, .1, np.float32)
    bs = (n - 1) // block
    idx = np.stack(np.meshgrid(*[np.arange(b) for b in bs], indexing='ij'), -1).reshape(-1, 3)
    centre = lo + (idx * block + block / 2) * h
    each = eval_layers(layers, centre.astype(np.float32)); dc = each.min(0)
    R = block * h * .87
    o = np.stack(np.meshgrid(*[np.arange(block + 1)] * 3, indexing='ij'), -1).reshape(-1, 3)
    vol[:] = .1
    for j, (i, d) in enumerate(zip(idx, dc)):
        a = i * block; sl = tuple(slice(k, k + block + 1) for k in a)
        if abs(d) > R * 1.5 + .015:
            if d < 0: vol[sl] = -.1
            continue
        near = [l for l, e in zip(layers, each[:, j]) if e < d + R * 2.6 + .015]   # layers that can reach this block
        vol[sl] = distance(near, (lo + (a + o) * h).astype(np.float32)).reshape([block + 1] * 3)
    v, f, _, _ = marching_cubes(vol, 0, spacing=(h, h, h))
    return (v + lo).astype(np.float32), f[:, ::-1]
