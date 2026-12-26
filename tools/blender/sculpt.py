"""Character sculpting with signed distance fields (numpy only, no Blender needed).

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
    """Cloth compression folds: strongest at elbows, knees, waist and above the boots."""
    y, u = q[:, 1], arm_uv(q)
    n = noise(q, 26, 3)
    leg = np.exp(-((y - KNEE_Y) / .07) ** 2) + .9 * np.exp(-((y - .22) / .06) ** 2) + .7 * np.exp(-((y - .86) / .06) ** 2)
    leg = leg * (q[:, 1] < 1.0)
    arm = (np.exp(-((u - UPPER) / .06) ** 2) + .8 * np.exp(-((u - .47) / .05) ** 2) + .5 * np.exp(-((u - .07) / .05) ** 2)) * (q[:, 0] > .2)
    waist = .9 * np.exp(-((y - 1.1) / .06) ** 2) * (q[:, 0] < .2)
    wave = np.sin(y * 150 + n * 3.2 + q[:, 0] * 45) * (leg + waist) + np.sin(u * 160 + n * 3.0 + q[:, 2] * 35) * arm
    return amp * wave + amp * .7 * n


def pants_fn(jeans):
    def f(p):
        q = mirror(p)
        flare = .058 if jeans else .054
        leg = many(.03, cone(q, (.098, .90, 0), (LEG_X, KNEE_Y + .01, .006), .084, .063),
                   cone(q, (LEG_X, KNEE_Y, .006), (LEG_X, .13, -.004), .061, flare),
                   ell(q, (LEG_X, .36, -.02), (.052, .11, .054)))
        pel = many(.04, ell(q, (0, .985, 0), (.162, .105, .108)), ell(q, (.07, .93, -.035), (.085, .085, .085)))
        d = smin(leg, pel, .035)
        if not jeans:                                    # cargo pockets
            d = smin(d, box(q, (.176, .70, 0), (.014, .075, .055), .008), .012)
            d = smin(d, box(q, (.180, .762, 0), (.014, .016, .058), .006), .005)
        d = np.maximum(d, .10 - p[:, 1])
        return d - folds(q)
    return f


def torso_core(q, grow=0.0):
    return many(.05, ell(q, (0, 1.355, -.004), (.168 + grow, .165, .112 + grow)),
                ell(q, (0, 1.12, 0), (.157 + grow, .20, .110 + grow)),
                ell(q, (.070, 1.395, .032), (.082 + grow, .06, .062 + grow)),
                cone(q, (0, 1.475, -.012), (.165, 1.478, -.006), .062 + grow, .058 + grow),
                cone(q, (0, 1.545, -.022), (.13, 1.485, -.012), .042, .046))


def sleeve(q, grow, wrist_r):
    e, w = ELBOW, SHOULDER + ARM_DIR * .515
    return many(.03, ell(q, (SHOULDER_X - .006, ARMS_Y - .006, 0), (.066 + grow, .068 + grow, .064 + grow)),
                cone(q, SHOULDER, e, .058 + grow, .047 + grow),
                cone(q, e, w, .048 + grow, wrist_r))


def top_fn(hoodie):
    g = .010 if hoodie else .0
    def f(p):
        q = mirror(p)
        d = smin(torso_core(q, g), sleeve(q, g * .6, .042 if hoodie else .037), .035)
        neck = ell(p, (0, 1.60, .012), (.068, .085, .072))
        d = smax(d, -neck, .01)
        d = np.maximum(d, (1.0 if hoodie else 1.02) - p[:, 1])
        return d - folds(q, .0045 if hoodie else .003)
    return f


def hand_pts(*uvw):
    return [WRIST + ARM_DIR * u + np.array([0, 0, 1.0]) * v + PALM_DIR * w for u, v, w in uvw]


def hand_fn(grow=0.0, wrist_r=.028):
    """A hand curled round a 36 mm handle, so it sits properly on a grip or handguard."""
    chains = []
    for v, r in ((.031, .0098), (.0105, .0102), (-.0105, .0098), (-.030, .0088)):
        chains.append((hand_pts((.078, v, .000), (.116, v, .012), (.120, v * .97, .044), (.090, v * .92, .058)), r + grow))
    thumb = hand_pts((.022, .034, .010), (.050, .050, .026), (.082, .046, .048), (.104, .036, .058))

    def f(p):
        q = mirror(p)
        near = np.sqrt(((q - WRIST.astype(np.float32)) ** 2).sum(1))
        out = near - .15
        m = near < .20
        if not m.any():
            return out
        s = q[m]
        R = np.stack([ARM_DIR, [0, 0, 1], PALM_DIR], 1).astype(np.float32)
        loc = (s - WRIST.astype(np.float32)) @ R
        d = many(.02, box(loc, (.050, .000, .004), (.040, .040 + grow, .014 + grow), .013),
                 cone(loc, (-.06, 0, 0), (.02, 0, .002), wrist_r + .002, wrist_r))
        d = smin(d, ell(loc, (.035, .030, .014), (.030, .018, .016)), .012)          # thumb pad
        fingers = None
        for pts, r in chains:
            c = many(.004, *[cone(s, pts[i], pts[i + 1], r, r * .97) for i in range(3)])
            fingers = c if fingers is None else smin(fingers, c, .0025)
        d = smin(d, fingers, .010)
        d = smin(d, many(.005, cone(s, thumb[0], thumb[1], .015 + grow, .0125 + grow), cone(s, thumb[1], thumb[2], .0125 + grow, .011 + grow),
                         cone(s, thumb[2], thumb[3], .011 + grow, .0095 + grow)), .010)
        out[m] = d
        return out
    return f


def head_core(p):
    q = mirror(p)
    d = many(.03, ell(q, (0, 1.690, -.014), (.076, .094, .096)), ell(q, (0, 1.652, .022), (.063, .088, .072)),
             ell(q, (0, 1.605, .034), (.050, .034, .050)))
    d = smin(d, ell(q, (0, 1.586, .066), (.022, .017, .020)), .022)
    d = smin(d, ell(q, (.043, 1.652, .058), (.022, .017, .024)), .022)
    d = smin(d, cone(q, (.012, 1.690, .087), (.050, 1.690, .068), .010, .009), .016)     # brow ridge
    return d


def skin_fn(p):
    q = mirror(p)
    d = head_core(p)
    d = smax(d, -ell(q, (.031, 1.671, .101), (.0185, .0115, .017)), .010)                # sockets
    lid = ell(q, (.031, 1.671, .0772), (.0180, .0158, .0165))
    slit = .0052 - ((q[:, 0] - .031) / .0165) ** 2 * .0045                                # almond opening
    d = smin(d, np.maximum(lid, slit - np.abs(q[:, 1] - 1.6700 - (q[:, 0] - .031) * .08)), .003)
    nose = many(.010, cone(q, (0, 1.684, .086), (0, 1.645, .104), .0075, .0125), ell(q, (.0130, 1.640, .096), (.0110, .0085, .0115)))
    d = smin(d, nose, .010)
    d = smax(d, -ell(q, (.0072, 1.6330, .102), (.0042, .004, .006)), .003)
    d = smin(d, ell(q, (0, 1.6165, .0885), (.025, .0068, .0125)), .005)
    d = smin(d, ell(q, (0, 1.6045, .0865), (.022, .0078, .0125)), .005)
    d = smax(d, -box(q, (0, 1.6108, .105), (.024, .0009, .010), .0005), .003)
    e = q @ rot(0, .25, 0)
    ear = smax(ell(e, (.080, 1.664, .008), (.010, .031, .019)), -ell(e, (.0895, 1.667, .010), (.007, .021, .011)), .004)
    d = smin(d, ear, .006)
    d = smin(d, cone(p, (0, 1.47, -.020), (0, 1.615, -.012), .056, .053), .022)
    return d


def eyes_fn(p):
    return ell(mirror(p), (.031, 1.671, .0775), (.0143, .0143, .0143))


def hair_fn(p):
    d = head_core(p) - .0045 - .0012 * noise(p, 420, 9)
    line = 1.716 - np.clip((.055 - p[:, 2]) * .85, -.02, .095)
    return smax(d, line - p[:, 1], .004)


def boot_fn(sneaker):
    def f(p):
        q = mirror(p); q = q - np.array([LEG_X, 0, 0], np.float32)
        q = q @ rot(0, -.06, 0)
        d = many(.03, cone(q, (0, .06, -.030), (0, .055, .035), .040, .037), cone(q, (0, .050, .04), (.004, .040, .128), .038, .034),
                 cone(q, (0, .07, -.012), (0, (.105 if sneaker else .215), -.006), .043, .049))
        if sneaker:
            d = smin(d, box(q, (0, .098, .035), (.020, .012, .030), .008, rx=.5), .015)  # tongue
        return np.maximum(d, .020 - p[:, 1])
    return f


def sole_fn(sneaker):
    h = .019 if sneaker else .014
    def f(p):
        q = mirror(p); q = q - np.array([LEG_X, 0, 0], np.float32)
        q = q @ rot(0, -.06, 0)
        d = many(.025, box(q, (0, h, -.035), (.041, h, .042), .012), box(q, (.002, h, .085), (.046, h, .078), .012))
        return d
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
    NAVY, BLACK, VEST = 0x2a3246, 0x15171b, 0x1b1f27
    shirt = top_fn(False)
    L = [Layer('skin', skin_fn, skin, .50), Layer('eyes', eyes_fn, 0xe9e2d8, .12), Layer('hair', hair_fn, 0x0d0b0a, .95),
         Layer('pants', pants_fn(False), 0x222936, .88, cloth=1), Layer('shirt', shirt, NAVY, .85, cloth=1),
         Layer('glove', lambda p: np.minimum(hand_fn(.0012)(p), smax(sleeve(mirror(p), .003, .042), np.abs(arm_uv(mirror(p)) - .515) - .022, .004)), BLACK, .62, cloth=.5),
         Layer('boot', boot_fn(False), 0x100f10, .38), Layer('sole', sole_fn(False), 0x0a0a0a, .9)]

    def collar(p):
        q = mirror(p)
        d = np.abs(cone(p, (0, 1.505, -.010), (0, 1.556, -.016), .080, .067)) - .0040
        d = smax(d, band(p[:, 1], 1.500, 1.552), .003)
        return smax(d, np.where(p[:, 2] > 0, .004 + np.clip(p[:, 1] - 1.500, 0, 1) * .55 - q[:, 0], -.1), .003)   # open notch at the throat
    L.append(Layer('collar', collar, NAVY, .85, cloth=1))

    def vest(p):
        q = mirror(p)
        d = torso_core(q, .004) - .021
        d = smax(d, band(p[:, 1], 1.10, 1.515), .010)
        d = smax(d, .085 - np.sqrt((q[:, 0] - .215) ** 2 + ((q[:, 1] - 1.45) * .62) ** 2), .010)   # arm holes
        d = smax(d, .088 - np.sqrt(q[:, 0] ** 2 + (q[:, 1] - 1.555) ** 2), .008)                     # neck hole
        for y in (1.27, 1.305, 1.34):                                                                # MOLLE webbing
            d = smin(d, smax(torso_core(q, .004) - .0245, np.maximum(np.abs(p[:, 1] - y) - .009, q[:, 0] - .125), .002), .0015)
        return d
    L.append(Layer('vest', vest, VEST, .80, cloth=1))

    def gear(p):
        q = mirror(p)
        d = np.minimum(box(q, (.088, 1.185, .135), (.034, .046, .019), .007), box(p, (0, 1.185, .141), (.034, .046, .019), .007))
        d = smin(d, np.minimum(box(q, (.088, 1.222, .139), (.036, .014, .020), .005), box(p, (0, 1.222, .145), (.036, .014, .020), .005)), .002)
        return np.minimum(d, box(p, (.02, 1.30, -.152), (.10, .065, .018), .012))
    L.append(Layer('pouch', gear, 0x262b35, .8, cloth=1))

    def radio(p):
        d = box(p, (-.105, 1.405, .142), (.021, .042, .014), .005, ry=-.25)
        d = np.minimum(d, cone(p, (-.117, 1.44, .138), (-.122, 1.545, .112), .0045, .003))
        d = np.minimum(d, cone(p, (-.105, 1.36, .15), (-.06, 1.28, .15), .003, .003))
        return np.minimum(d, box(p, (.135, 1.478, .065), (.016, .022, .011), .004, rx=-.5))
    L.append(Layer('radio', radio, 0x0c0d10, .45))

    def belt(p):
        p = p * np.array([-1, 1, 1], np.float32)          # holster on the right hip (-x), pouches on the left
        q = mirror(p)
        d = smax(ell(q, (0, 1.01, 0), (.172, .30, .120)), np.abs(p[:, 1] - 1.035) - .024, .004)
        d = np.minimum(d, box(p, (.178, .975, .005), (.022, .070, .042), .009, rz=.08))            # holster
        d = np.minimum(d, box(p, (.186, 1.045, .012), (.012, .026, .020), .006))                   # sidearm butt
        d = np.minimum(d, box(p, (-.125, 1.03, .092), (.030, .030, .018), .007, ry=-.75))          # cuff case
        d = np.minimum(d, box(p, (-.172, 1.02, .015), (.018, .040, .030), .007))
        return np.minimum(d, cone(p, (-.16, 1.02, -.055), (-.172, .80, -.055), .013, .012))        # baton
    L.append(Layer('belt', belt, 0x111214, .42))
    L.append(Layer('buckle', lambda p: box(p, (0, 1.035, .121), (.024, .019, .006), .003), 0xb9bdc4, .28, 1.0))

    def pads(p):
        q = mirror(p)
        d = smax(ell(q, (LEG_X, KNEE_Y, .038), (.058, .078, .052)), .034 - q[:, 2], .006)
        s = cone(q, (LEG_X, KNEE_Y + .035, 0), (LEG_X, KNEE_Y - .035, 0), .073, .071)
        straps = np.maximum(s, np.minimum(np.abs(p[:, 1] - KNEE_Y - .038), np.abs(p[:, 1] - KNEE_Y + .038)) - .008)
        return smin(d, straps, .004)
    L.append(Layer('pads', pads, 0x14161a, .5))

    if kind == 'cap':
        def cap(p):
            c = p - np.array([0, 1.745, -.004], np.float32); c = c @ rot(-.10, 0, 0)
            d = smax(ell(c, (0, .0, 0), (.091, .30, .107)), band(c[:, 1], -.022, .024), .004)
            top = smax(ell(c, (0, .036, .006), (.130, .030, .140)), -.012 - c[:, 1], .006)
            return smin(d, top, .018)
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

    police_t, name_t = text_mask('POLICE'), text_mask(dict(cap='MUSA', beret='ADAEZE').get(kind, 'TUNDE'), 512, 128)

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
    L = [Layer('skin', skin_fn, skin, .50), Layer('eyes', eyes_fn, 0xe9e2d8, .12), Layer('hair', hair_fn, 0x0d0b0a, .95),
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
        d = np.hypot(t - .003, q[:, 0] - .036 - (1.5 - p[:, 1]) * .03) - (.0034 + .0022 * (p[:, 1] < 1.365))
        return np.maximum(smax(d, band(p[:, 1], 1.35, 1.52), .002), -p[:, 2])
    L.append(Layer('cord', cords, 0xe8e6df, .8))
    if kind == 'hood':
        def hood(p):
            d = np.abs(many(.03, ell(p, (0, 1.690, -.022), (.106, .118, .122)), ell(p, (0, 1.575, -.030), (.100, .070, .088)))) - .006
            d = smax(d, -many(.02, ell(p, (0, 1.672, .115), (.074, .094, .100)), ell(p, (0, 1.59, .11), (.052, .06, .085))), .006)
            d = smax(d, 1.505 - p[:, 1], .01)
            return d - .002 * noise(p, 40, 5)
        L.append(Layer('hood', hood, hoodie, .93, cloth=1))
    else:
        def hood_down(p):
            c = p - np.array([0, 1.530, -.030], np.float32); c = c @ rot(.42, 0, 0)
            back = np.clip(-c[:, 2] / .1, 0, 1)
            d = np.sqrt((np.sqrt(c[:, 0] ** 2 + (c[:, 2] * 1.02) ** 2) - .086) ** 2 + (c[:, 1] * (1 - .25 * back)) ** 2) - (.021 + .020 * back)
            return d - .003 * noise(p, 45, 5)
        L.append(Layer('hood', hood_down, hoodie, .93, cloth=1))
    if kind == 'snap':
        cc = extra['cap']
        def cap(p):
            d = smax(ell(p, (0, 1.700, -.010), (.088, .100, .106)), 1.722 - p[:, 1], .003)
            c = p - np.array([0, 1.731, .085], np.float32); c = c @ rot(.16, 0, 0)
            b = smax(np.sqrt(c[:, 0] ** 2 + (c[:, 2] * .82) ** 2) - .082, np.abs(c[:, 1] + c[:, 0] ** 2 * 2.2) - .0028, .002)
            b = smax(b, -c[:, 2] - .012, .002)
            return many(.004, d, b, ell(p, (0, 1.800, -.010), (.008, .006, .008)))
        L.append(Layer('cap', cap, cc, .85, cloth=1))
    if kind == 'beanie':
        def beanie(p):
            d = smax(ell(p, (0, 1.702, -.012), (.089, .108, .107)), 1.735 - p[:, 1], .004)
            d = d - .0016 * np.sin(np.arctan2(p[:, 0], p[:, 2] + .012) * 60)
            fold = smax(ell(p, (0, 1.702, -.012), (.0945, .150, .1125)), np.abs(p[:, 1] - 1.735) - .019, .006)
            return np.minimum(d, fold - .0013 * np.sin(np.arctan2(p[:, 0], p[:, 2] + .012) * 60))
        L.append(Layer('cap', beanie, extra['cap'], .95, cloth=1))
    if extra.get('mask'):
        def mask(p):
            q = mirror(p)
            d = many(.02, head_core(p) - .008, ell(q, (0, 1.632, .100), (.027, .036, .026)))
            top_ = 1.650 + np.clip(.012 - np.abs(p[:, 0]) * .25, 0, .012)
            d = smax(d, p[:, 1] - top_, .003)
            d = smax(d, 1.560 - p[:, 1] - np.clip(p[:, 2], 0, .1) * .35, .004)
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
            d = np.maximum(np.maximum(d, y - 1.545), -z)
            return np.minimum(d, np.maximum(box(np.stack([x, y, t], 1), (0, 1.375, .001), (.015, .019, .006), .004), -z))
        L.append(Layer('chain', chain, 0xe0b23c, .22, 1.0))
    if extra.get('bag'):
        def strap(p):
            n = np.array([.64, .768, 0], np.float32)
            off = p @ n - (n @ np.array([0, 1.30, 0], np.float32))
            return np.maximum(smax(torso_core(mirror(p), .010) - .0075, np.abs(off) - .019, .003), p[:, 1] - 1.56)
        def bag(p):
            return smin(box(p, (.055, 1.205, .148), (.085, .055, .030), .018, rz=.18), box(p, (.050, 1.20, .176), (.060, .030, .008), .007, rz=.18), .004)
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


VARIANTS = {
    'police_cap': lambda: police('cap', 0x5f3b26),
    'police_beret': lambda: police('beret', 0x74482d),
    'police_helmet': lambda: police('helmet', 0x4b2d1e),
    'thief_hood': lambda: thief('hood', 0x5a3723, 0x7d1f24, 0x2f4263, 0xeeeeee, dict(mask=0x16171a, chain=1)),
    'thief_snap': lambda: thief('snap', 0x6d432a, 0x4c5a34, 0x25272c, 0xb32025, dict(cap=0x14161a, chain=1, bag=1)),
    'thief_beanie': lambda: thief('beanie', 0x472a1c, 0xb98a22, 0x37507c, 0x16171a, dict(cap=0x17181b, mask=0xa51d22, rip=1)),
    'thief_shades': lambda: thief('bare', 0x7b4d31, 0x2c4f73, 0x4a4438, 0xf0f0f0, dict(shades=1, bag=1, rip=1)),
}


# --- Shared surface evaluation
def common_paint(p, lay, col, rough, skin):
    """Skin tone variation, lips, brows, irises, stubble."""
    x, y, z = p.T
    q = mirror(p); ax = q[:, 0]
    s = lay == 'skin'
    n = noise(p, 55, 4) * .5 + noise(p, 190, 6) * .5
    col *= (1 + .05 * n * s)[:, None]
    warm = np.exp(-(((ax - .043) / .02) ** 2 + ((y - 1.645) / .018) ** 2)) + np.exp(-((ax / .016) ** 2 + ((y - 1.643) / .012) ** 2))
    col += (np.array([.10, .02, .0], np.float32)) * (warm * s * (z > .05) * .35)[:, None]
    lip = s & (z > .080) & ((ax / .025) ** 2 + ((y - 1.6105) / .0135) ** 2 < 1)
    col[lip] = col[lip] * np.array([.80, .68, .68], np.float32) + np.array([.035, .0, .01], np.float32)
    rough[lip] = .32
    brow = s & (z > .045) & (np.abs(y - 1.6925 + (ax - .03) ** 2 * 5) < .0036 * np.clip((.056 - ax) / .03, .3, 1) + .0005 * np.sin(ax * 2600 + y * 900)) & (ax > .012) & (ax < .053)
    col[brow] = srgb(0x120d0a)
    socket = np.exp(-(((ax - .031) / .017) ** 2 + ((y - 1.671) / .012) ** 2)) * s * (z > .05)
    col *= (1 - .32 * socket)[:, None]
    jaw = s * step(1.645, 1.612, y) * step(1.55, 1.575, y) * step(-.03, .02, z) * ~lip                 # shaved stubble
    col *= (1 - jaw * (.16 + .05 * noise(p, 900, 3)))[:, None]
    e = lay == 'eyes'
    r = np.hypot(ax - .031, y - 1.671)
    col[e & (r < .0068)] = srgb(0x2c170c); col[e & (r < .0032)] = srgb(0x050505)
    col[e & (r < .0076) & (r > .0062)] = srgb(0x140b07)
    glint = e & (np.hypot(ax - .0335, y - 1.6735) < .0013); col[glint] = 1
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
