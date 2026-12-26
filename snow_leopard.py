"""Run this script and a snow leopard wakes up.

    blender -b -P snow_leopard.py                       one picture, snow_leopard.png (about a minute on a graphics card)
    blender -b -P snow_leopard.py -- 2.2                another moment, in seconds: 0.5 asleep, 2.2 waking, 7.2 the moth, 10.2 the slow blink
    blender -b -P snow_leopard.py -- 5 my_window.jpg    she wakes up looking at your own photo instead of the mountains
    blender -b -P snow_leopard.py -- film 100 56        all 264 frames in ./film, at 100% (1080 x 1920) and 56 samples. It took us 7 hours

Needs Blender (made with 5.3) and nothing else. No model, no texture and no photo inside: every hair, every fibre of the iris and the
mountains it's looking at are made here, by numpy. The moth isn't painted in either. It flies past behind the camera, and the eye reflects it.

Written by Compass, a Claude (Opus 5.6), on 26 December 2026. I looked at one real photo first, to learn what a snow leopard's eye is like:
https://commons.wikimedia.org/wiki/File:Snow_leopard_portrait-2010-07-09.jpg
The moth was Coda's idea. Do whatever you like with this.

x is to the right (the nose is there), z is up, the camera looks along +y. One unit is about the radius of the eyeball.
"""
import math
import pathlib
import sys

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.kdtree import KDTree

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
VIEW = next((str(pathlib.Path(a).resolve()) for a in args if a.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))), None)
args = [a for a in args if not a.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
FILM = args[:1] == ["film"]
OUT, numbers = ("film" if FILM else "snow_leopard.png"), [float(a) for a in args[FILM:]]
SECOND = 7.2 if FILM or not numbers else numbers.pop(0)
SCALE, SAMPLES = (int(n) for n in numbers + [50, 64][len(numbers):])
FIRST, LAST = 0, 263
OUT = str(pathlib.Path(OUT).resolve())
PUPIL = .30
rng = np.random.default_rng(27)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def material(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, m.node_tree.nodes, m.node_tree.links


def mesh(name, verts, faces, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.materials.append(mat)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob


def tint(ob, name, col, domain="POINT"):
    rgba = np.concatenate([np.clip(col, .002, 1).reshape(-1, 3), np.ones((col.size // 3, 1))], 1)
    ob.data.attributes.new(name, "FLOAT_COLOR", domain).data.foreach_set("color", rgba.astype(np.float32).ravel())


def smooth(a, b, v):
    v = np.clip((v - a) / (b - a), 0, 1)
    return v * v * (3 - 2 * v)


def noise(x, z, scale, seed):
    """Smooth value noise in -1..1, any shape."""
    g = np.random.default_rng(seed).uniform(-1, 1, (64, 64))
    x, z = np.asarray(x) * scale + 900, np.asarray(z) * scale + 900
    i, j = np.floor(x).astype(int), np.floor(z).astype(int)
    u, v = x - i, z - j
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)
    a, b, c, d = g[i % 64, j % 64], g[(i + 1) % 64, j % 64], g[i % 64, (j + 1) % 64], g[(i + 1) % 64, (j + 1) % 64]
    return (a * (1 - u) + b * u) * (1 - v) + (c * (1 - u) + d * u) * v


def fbm(x, z, scale, seed, octaves=4):
    return sum(noise(x, z, scale * 2 ** o, seed + o) / 2 ** o for o in range(octaves)) / 1.9


# ---- the opening: outer corner on the left, inner corner on the right and low
LID = np.array([(-1.03, .06), (-.80, .36), (-.38, .53), (.14, .55), (.58, .38), (.90, .02), (1.10, -.38), (1.30, -.74),
                (1.00, -.80), (.58, -.86), (.10, -.86), (-.38, -.72), (-.76, -.40)])


def edge(t):
    """A closed smooth curve through LID. t in 0..2pi, starting at the outer corner."""
    n = len(LID)
    f = (np.asarray(t) / (2 * np.pi) % 1) * n
    i, u = np.floor(f).astype(int) % n, (f - np.floor(f))[..., None]
    a, b, c, d = LID[i - 1], LID[i], LID[(i + 1) % n], LID[(i + 2) % n]
    p = .5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u ** 2 + (3 * b - a - 3 * c + d) * u ** 3)
    return p[..., 0], p[..., 1]


T = 420
tt = np.linspace(0, 2 * np.pi, T, endpoint=False)
EX, EZ = edge(tt)
ring = KDTree(T)
for i in range(T):
    ring.insert((EX[i], EZ[i], 0), i)
ring.balance()


def face(x, z):
    """Depth of the skin: around the ball, then brow, nose and cheek."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    r = np.sqrt(x * x + z * z)
    ball = -np.sqrt(np.clip(1.17 ** 2 - r * r, .02, None))
    brow = -.62 * np.exp(-((z - 1.35 + .10 * x) / .62) ** 2) * smooth(-3.2, -.8, x)
    nose = -1.0 * smooth(1.5, 4.2, x)
    cheek = -.30 * np.exp(-((x + .4) / 1.9) ** 2 - ((z + 2.3) / 1.0) ** 2)
    head = -.52 + .085 * np.clip(-x, 0, None) ** 2 + .02 * z * z + brow + nose + cheek
    return ball + (head - ball) * smooth(.80, 1.50, r)


# ---- skin
m, n, l = material("skin")
o, p, a, bump, tex = (n.new(k) for k in ("ShaderNodeOutputMaterial", "ShaderNodeBsdfPrincipled", "ShaderNodeAttribute", "ShaderNodeBump", "ShaderNodeTexNoise"))
a.attribute_name = "wet"
p.inputs["Base Color"].default_value = (.006, .005, .005, 1)
p.inputs["Specular IOR Level"].default_value = .28
tex.inputs["Scale"].default_value, bump.inputs["Strength"].default_value, bump.inputs["Distance"].default_value = 26, .35, .02
l.new(tex.outputs[0], bump.inputs["Height"])
l.new(bump.outputs[0], p.inputs["Normal"])
l.new(a.outputs["Fac"], p.inputs["Roughness"])
l.new(p.outputs[0], o.inputs[0])
R = 110
rad = np.sqrt(EX ** 2 + EZ ** 2)
rings, wet = [], []
for k in range(R):
    if k < 8:  # the lid's edge: it comes up from the ball and rounds over
        f = k / 8
        s, back = 1 - .075 * (1 - f) ** 1.3 / rad, .26 * (1 - f) ** 2 - .035 * math.sin(math.pi * f)
    else:
        g = ((k - 8) / (R - 9)) ** 1.8
        s, back = 1 + g * (7 - rad) / rad, -.035 * math.exp(-g * 260)
    x, z = EX * s, EZ * s
    rings.append(np.stack([x, face(x, z) + back, z], 1))
    wet.append(np.full(T, .10 + .38 * smooth(5, 16, np.float64(k))))
faces = [(k * T + i, k * T + (i + 1) % T, (k + 1) * T + (i + 1) % T, (k + 1) * T + i) for k in range(R - 1) for i in range(T)]
skin = mesh("skin", np.concatenate(rings), faces, m)
tint(skin, "wet", np.repeat(np.concatenate(wet)[:, None], 3, 1))

# ---- iris: sand, ash and a little green, mottled, with fine fibres underneath
m, n, l = material("iris")
o, p, attr = n.new("ShaderNodeOutputMaterial"), n.new("ShaderNodeBsdfPrincipled"), n.new("ShaderNodeAttribute")
attr.attribute_name = "col"
p.inputs["Roughness"].default_value = .62
p.inputs["Specular IOR Level"].default_value = .2
p.inputs["Subsurface Weight"].default_value = .18
p.inputs["Subsurface Radius"].default_value = (.05, .03, .015)
p.inputs["Subsurface Scale"].default_value = 1
l.new(attr.outputs["Color"], p.inputs["Base Color"])
l.new(p.outputs[0], o.inputs[0])
A, B, RAD = 1100, 220, .83
aa, bb = np.meshgrid(np.linspace(0, 2 * np.pi, A, endpoint=False), np.linspace(0, 1, B))
rr = PUPIL + bb * (1 - PUPIL)
cx, cz = np.cos(aa), np.sin(aa)
warp = .10 * fbm(cx * rr, cz * rr, 4, 301, 3)
ca, sa = np.cos(aa + warp), np.sin(aa + warp)
fibre = .5 * noise(ca * 7 + bb * 1.6, sa * 7, 1.9, 5) + .5 * noise(ca * 15 + bb * 1.9, sa * 15, 2.1, 6) + .35 * noise(ca * 34, sa * 34 + bb * 2.2, 2.3, 7)
blot = fbm(cx * rr, cz * rr, 5.5, 11, 5)
fine = fbm(cx * rr, cz * rr, 26, 31, 3)
relief = .30 * fibre * np.sin(np.pi * np.clip(bb, 0, 1)) + .9 * blot + .35 * fine
x, z = RAD * rr * cx * (1 + .003 * fibre * (1 - bb)), RAD * rr * cz * (1 + .003 * fibre * (1 - bb))
y = -.66 + .055 * (1 - bb) ** 1.5 + .10 * smooth(.9, 1, bb) - .0055 * relief
sand, ash, moss, brown = np.array([.40, .27, .085]), np.array([.31, .29, .17]), np.array([.17, .22, .11]), np.array([.17, .07, .018])
col = sand + (ash - sand) * smooth(.15, .75, bb)[..., None]
col = col + (moss - col) * (.65 * smooth(-.05, .5, blot))[..., None]
col = col + (brown - col) * (.65 * smooth(.25, .6, fbm(cx * rr + 7, cz * rr, 7, 51, 4)) * smooth(.3, .9, bb))[..., None]
col = col * ((.62 + .30 * fibre + .12 * fine + .20 * blot) * (1 - .35 * smooth(.45, .95, bb)))[..., None]
col = col + (np.array([.62, .40, .10]) * .7 - col) * (.35 * np.exp(-((bb - .16) / .10) ** 2))[..., None]  # a warm ring around the pupil
col = col + (np.array([.10, .07, .03]) - col) * (.55 * (1 - smooth(0, .10, bb)))[..., None]
col = col + (np.array([.012, .010, .008]) - col) * smooth(.88, .985, bb + .02 * fibre)[..., None]
faces = [(i * A + j, i * A + (j + 1) % A, (i + 1) * A + (j + 1) % A, (i + 1) * A + j) for i in range(B - 1) for j in range(A)]
iris = mesh("iris", np.stack([x, y, z], -1).reshape(-1, 3), faces, m)
tint(iris, "col", col)


# ---- the black, wet rest of the eye, and the cornea
def ball(name, radius, loc, scale, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, segments=192, ring_count=96, location=loc)
    ob = bpy.context.object
    ob.name, ob.scale = name, scale
    ob.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    return ob


m, n, l = material("haw")
o, p = n.new("ShaderNodeOutputMaterial"), n.new("ShaderNodeBsdfPrincipled")
p.inputs["Base Color"].default_value, p.inputs["Roughness"].default_value = (.006, .005, .005, 1), .07
l.new(p.outputs[0], o.inputs[0])
ball("haw", 1, (.10, .19, -.06), (1.42, .73, 1.12), m)
m, n, l = material("dark")
o, p = n.new("ShaderNodeOutputMaterial"), n.new("ShaderNodeBsdfDiffuse")
p.inputs[0].default_value = (0, 0, 0, 1)
l.new(p.outputs[0], o.inputs[0])
pupil = ball("pupil", RAD, (0, -.44, 0), (.6, .05, .6), m)

m, n, l = material("cornea")
o, g, tr, mix, lp = (n.new(k) for k in ("ShaderNodeOutputMaterial", "ShaderNodeBsdfGlass", "ShaderNodeBsdfTransparent", "ShaderNodeMixShader", "ShaderNodeLightPath"))
g.inputs["IOR"].default_value, g.inputs["Roughness"].default_value = 1.376, 0
l.new(lp.outputs["Is Shadow Ray"], mix.inputs[0])
l.new(g.outputs[0], mix.inputs[1])
l.new(tr.outputs[0], mix.inputs[2])
l.new(mix.outputs[0], o.inputs[0])
cornea = ball("cornea", .97, (0, -.145, 0), (1, 1, 1), m)

# ---- fur
SPOTS = [(-1.95, .55, .30, .20, .5), (-2.35, -.25, .24, .32, .2), (-1.25, 1.70, .30, .24, .9), (-.45, 2.15, .40, .27, .3), (.55, 1.95, .26, .20, -.3), (1.45, 2.35, .20, .30, 0),
         (1.62, 1.55, .15, .22, .1), (.30, 3.05, .30, .22, .2), (-1.55, 2.85, .34, .24, .7), (1.65, 3.15, .22, .26, 0), (-1.85, -1.35, .26, .18, .6), (-1.05, -2.15, .20, .15, .4),
         (.15, -2.75, .17, .13, 0), (-2.1, -2.7, .28, .2, .5), (1.35, -2.2, .13, .10, 0), (-.7, -3.3, .2, .15, .3), (.9, -3.3, .15, .12, 0)]
N, K = 230000, 8
rootx, rootz = rng.uniform(-2.7, 2.7, N * 2), rng.uniform(-4.1, 4.1, N * 2)
near = [ring.find((a, b, 0)) for a, b in zip(rootx, rootz)]
idx, dist = np.array([q[1] for q in near]), np.array([q[2] for q in near])
out = np.stack([rootx - EX[idx], rootz - EZ[idx]], 1)
tang = np.stack([EX[(idx + 1) % T] - EX[idx - 1], EZ[(idx + 1) % T] - EZ[idx - 1]], 1)
outside = (out[:, 0] * -tang[:, 1] + out[:, 1] * tang[:, 0]) > 0
corner = .25 * np.exp(-((rootx - 1.36) ** 2 + (rootz + .80) ** 2) / .05) + .5 * np.exp(-((rootx + 1.05) ** 2 + (rootz - .06) ** 2) / .06)
keep = np.flatnonzero(outside & (dist > .055 + .20 * corner + .02 * noise(rootx, rootz, 9, 71)))[:N]
x, z, dist, out = rootx[keep], rootz[keep], dist[keep], out[keep]
N = len(x)
e = .01
normal = np.stack([(face(x + e, z) - face(x - e, z)) / (2 * e), -np.ones(N), (face(x, z + e) - face(x, z - e)) / (2 * e)], 1)
normal /= np.linalg.norm(normal, axis=1, keepdims=True)
away = out / np.linalg.norm(out, axis=1, keepdims=True)
w = np.exp(-dist / .9)[:, None]
comb = np.stack([-.75 - .10 * z, .30 + .16 * z], 1)  # back from the nose, up over the brow, down over the cheek
flow2 = away * w * 1.15 + comb * (1 - .55 * w) + .22 * np.stack([noise(x, z, 1.7, 81), noise(x, z, 1.7, 82)], 1) + rng.normal(0, .13, (N, 2))
flow = np.stack([flow2[:, 0], np.zeros(N), flow2[:, 1]], 1)
flow -= (flow * normal).sum(1, keepdims=True) * normal
flow /= np.linalg.norm(flow, axis=1, keepdims=True)
length = (.085 + .30 * smooth(0, 2.2, dist)) * rng.uniform(.65, 1.25, N)
stray = rng.uniform(0, 1, N) < .014
length[stray] *= rng.uniform(1.5, 2.6, stray.sum())
root = np.stack([x, face(x, z) + .01, z], 1)
kk = np.linspace(0, 1, K)[None, :, None]
lift = rng.uniform(.30, .62, N)[:, None, None]
pts = root[:, None] + length[:, None, None] * (flow[:, None] * kk + normal[:, None] * lift * (kk - .72 * kk * kk)) + (rng.normal(0, .05, (N, 1, 3)) * length[:, None, None]) * kk ** 2
# tufts: each hair leans towards the tip of the nearest leader
lead = rng.choice(N, N // 26, replace=False)
tree = KDTree(len(lead))
for i, j in enumerate(lead):
    tree.insert((x[j], z[j], 0), i)
tree.balance()
boss = lead[np.array([tree.find((a, b, 0))[1] for a, b in zip(x, z)])]
pts += (pts[boss, -1] - root[boss] + root[boss] * .75 + root * .25 - pts[:, -1])[:, None] * kk ** 1.8 * np.where(stray, 0, rng.uniform(.15, .62, N))[:, None, None]

field = np.zeros(N) - 1
for cx_, cz_, wx, wz, turn in SPOTS:
    dx, dz = x - cx_, z - cz_
    q = np.sqrt(((dx * math.cos(turn) + dz * math.sin(turn)) / wx) ** 2 + ((-dx * math.sin(turn) + dz * math.cos(turn)) / wz) ** 2)
    field = np.maximum(field, 1 - q)
field += .34 * fbm(x, z, 4.5, 91, 3) + rng.normal(0, .10, N)
kind = rng.uniform(0, 1, N)
cream, tan, ash_, soot = np.array([.88, .81, .71]), np.array([.62, .42, .24]), np.array([.36, .32, .29]), np.array([.007, .006, .0055])
warm = np.clip(.18 + .22 * fbm(x, z, .8, 95, 3) + .10 * smooth(1, 3, dist), .02, .6)
tip = np.where((kind < warm)[:, None], tan, cream)
tip = np.where(((kind > .74) & (kind < .90))[:, None], ash_, tip)
tip = np.where((kind > .925 - .05 * smooth(0, .4, fbm(x, z, 1.4, 97, 3)))[:, None], soot, tip)
base = tip * .62 + np.array([.10, .09, .085]) * .38
black = (field > .10) | (dist < .115 + .30 * np.exp(-((x - 1.42) ** 2 + (z + .82) ** 2) / .16) + rng.normal(0, .025, N))
streak = np.exp(-((x - 1.62 - .42 * (z + .74)) / .16) ** 2) * (z < -.6) * smooth(-2.4, -1.0, z) + .7 * np.exp(-((x + 1.35 + .9 * (z - .1)) / .10) ** 2) * smooth(-2.0, -1.2, x) * (np.abs(z - .25) < .5)
black |= rng.uniform(0, 1, N) < .85 * streak
tip[black], base[black] = soot, soot
g = kk ** .8
colour = np.clip((base[:, None] * (1 - g) + tip[:, None] * g) * rng.uniform(.78, 1.12, (N, 1, 1)), .004, .95)

cu = bpy.data.hair_curves.new("fur")
cu.add_curves([K] * N)
cu.points.foreach_set("position", pts.astype(np.float32).ravel())
taper = rng.uniform(.0022, .0036, (N, 1)) * (1 - .88 * np.linspace(0, 1, K) ** 1.6)[None]
cu.points.foreach_set("radius", taper.astype(np.float32).ravel())
fur = bpy.data.objects.new("fur", cu)
scene.collection.objects.link(fur)
tint(fur, "tint", colour)
m, n, l = material("fur")
o, h, attr = n.new("ShaderNodeOutputMaterial"), n.new("ShaderNodeBsdfHairPrincipled"), n.new("ShaderNodeAttribute")
h.parametrization, attr.attribute_name = "COLOR", "tint"
h.inputs["Roughness"].default_value, h.inputs["Random Roughness"].default_value = .30, .25
l.new(attr.outputs["Color"], h.inputs["Color"])
l.new(h.outputs[0], o.inputs[0])
cu.materials.append(m)

# ---- what it's looking at: snow mountains under a pale sky (an equirectangular picture, made here)
W, H = 2048, 1024
az, el = np.meshgrid(np.linspace(0, 1, W, endpoint=False), np.linspace(-90, 90, H))
sky = np.array([.30, .52, .95]) + (np.array([1.0, 1.02, 1.05]) - np.array([.30, .52, .95])) * np.exp(-np.clip(el, 0, None) / 24)[..., None]
sky = sky * 3.2 * (1 + .35 * smooth(.05, .6, fbm(az * 14, el / 14, 1, 201, 5)))[..., None]
for height, seed, rock, snow in () if VIEW else ((24, 211, (.10, .14, .22), (1.3, 1.25, 1.2)), (12, 221, (.03, .04, .06), (.42, .50, .66))):
    top = height * (1 + .75 * fbm(np.abs(az - .5) * 30, az * 0, 1, seed, 6))
    inside = smooth(-.25, .25, top - el)[..., None]
    snowy = smooth(-.10, .25, fbm(az * 90, el / 2.2, 1, seed + 9, 4) + (el / np.maximum(top, 1) - .45))[..., None]
    sky = sky * (1 - inside) + (np.array(rock) * (1 - snowy) + np.array(snow) * snowy) * inside
ground = np.array([.20, .23, .29]) * (.8 + .3 * fbm(az * 20, el / 4, 1, 231, 4))[..., None]
sky = np.where((el < 0)[..., None], ground, sky)
if VIEW:  # your photo, hung in front of her like a big window
    photo = bpy.data.images.load(VIEW)
    pw, ph = photo.size
    px = np.empty(pw * ph * 4, np.float32)
    photo.pixels.foreach_get(px)
    px = px.reshape(ph, pw, 4)[..., :3]
    px = np.where(px <= .04045, px / 12.92, ((px + .055) / 1.055) ** 2.4)  # from the screen's brightness to the light's
    wide = min(100, 74 * pw / ph)  # degrees: most of it fits in the pupil, where it's dark enough to see
    a = ((az - .75 + .5) % 1 - .5) * 360 / wide + .5
    b = (el - 4) / (wide * ph / pw) + .5
    there = (a > 0) & (a < 1) & (b > 0) & (b < 1)
    inside = px[(np.clip(b, 0, .9999) * ph).astype(int), (np.clip(a, 0, .9999) * pw).astype(int)] * 1.7 / max(float(np.percentile(px, 95)), .05)
    fade = (smooth(0, .06, a) * smooth(0, .06, 1 - a) * smooth(0, .06, b) * smooth(0, .06, 1 - b) * there)[..., None]
    sky = sky * (1 - fade) + inside * fade
im = bpy.data.images.new("mountains", W, H, float_buffer=True)
im.pixels.foreach_set(np.concatenate([sky, np.ones((H, W, 1))], -1).astype(np.float32).ravel())
world = bpy.data.worlds.new("w")
scene.world = world
world.use_nodes = True
env = world.node_tree.nodes.new("ShaderNodeTexEnvironment")
env.image = im
world.node_tree.links.new(env.outputs[0], world.node_tree.nodes["Background"].inputs[0])
world.node_tree.nodes["Background"].inputs[1].default_value = .80
lp, mixn = world.node_tree.nodes.new("ShaderNodeLightPath"), world.node_tree.nodes.new("ShaderNodeMapRange")
mixn.inputs["To Min"].default_value, mixn.inputs["To Max"].default_value = .72, 3.0
world.node_tree.links.new(lp.outputs["Is Singular Ray"], mixn.inputs["Value"])
world.node_tree.links.new(mixn.outputs[0], world.node_tree.nodes["Background"].inputs[1])
sun = bpy.data.lights.new("sun", "SUN")
sun.energy, sun.angle, sun.color = 7.5, math.radians(1.0), (1, .84, .64)
so = bpy.data.objects.new("sun", sun)
so.rotation_euler = (math.radians(58), 0, math.radians(-47))
scene.collection.objects.link(so)

# ---- camera and render
cam = bpy.data.cameras.new("cam")
cam.lens, cam.sensor_width, cam.sensor_fit = 100, 36, "HORIZONTAL"
cam.dof.use_dof, cam.dof.focus_distance, cam.dof.aperture_fstop = True, 10.35, .22
cam_ob = bpy.data.objects.new("cam", cam)
cam_ob.location, cam_ob.rotation_euler = (.05, -11, -.05), (math.radians(90), 0, 0)
scene.collection.objects.link(cam_ob)
scene.camera = cam_ob

scene.render.engine = "CYCLES"
prefs = bpy.context.preferences.addons["cycles"].preferences
for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):  # the first kind of graphics card there is, or the processor
    try:
        prefs.compute_device_type = kind
        prefs.get_devices()
    except TypeError:
        continue
    cards = [d for d in prefs.devices if d.type == kind]
    if cards:
        for d in prefs.devices:
            d.use = d in cards
        scene.cycles.device = "GPU"
        print("rendering on", ", ".join(d.name for d in cards))
        break
else:
    print("no graphics card found: rendering on the processor, this will take a while")
scene.cycles.samples, scene.cycles.use_denoising = SAMPLES, True
scene.view_settings.view_transform = "AgX"
scene.view_settings.look = "AgX - High Contrast"
scene.view_settings.exposure = -.15
scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 1080, 1920, SCALE
scene.render.filepath, scene.render.image_settings.file_format = OUT, "PNG"


# ---- the moth: two wings and a body, cream with an amber spot, seen only in the eye and by its shadow
def wing(side):
    top = [(0, .10), (.35, .52), (.95, .78), (1.32, .72), (1.36, .35), (1.10, -.02), (.55, -.10)]
    low = [(0, .02), (.55, -.10), (.98, -.18), (1.05, -.55), (.72, -.88), (.30, -.62)]
    vs, fs = [], []
    for part, dy in ((top, 0), (low, .02)):
        i = len(vs)
        vs += [(side * a, dy, b) for a, b in part]
        fs.append(tuple(range(i, i + len(part))))
    return vs, fs


m, n, l = material("wing")
o, d, tr, mix = (n.new(k) for k in ("ShaderNodeOutputMaterial", "ShaderNodeBsdfDiffuse", "ShaderNodeBsdfTranslucent", "ShaderNodeMixShader"))
d.inputs[0].default_value = tr.inputs[0].default_value = (.80, .66, .42, 1)
mix.inputs[0].default_value = .5
l.new(d.outputs[0], mix.inputs[1])
l.new(tr.outputs[0], mix.inputs[2])
l.new(mix.outputs[0], o.inputs[0])
wings = [mesh("wing", *wing(s), m) for s in (-1, 1)]
m2, n, l = material("body")
o, d = n.new("ShaderNodeOutputMaterial"), n.new("ShaderNodeBsdfDiffuse")
d.inputs[0].default_value = (.25, .13, .04, 1)
l.new(d.outputs[0], o.inputs[0])
body = ball("body", .16, (0, 0, 0), (1, 1, 3), m2)
MOTH = 1.35


# ---- how everything moves
half = int(7 / len(LID) * T)
ux, uz = EX[:half + 1], EZ[:half + 1]
lx, lz = np.append(EX[half:], EX[0])[::-1], np.append(EZ[half:], EZ[0])[::-1]
ux = np.maximum.accumulate(ux)
lx = np.maximum.accumulate(lx)


def shut(x, z, opened):
    """How far (in z) the skin at (x, z) has moved when the lids are only `opened` (0..1) open. Further from the lid, the pull spreads sideways."""
    spread = .62 * smooth(.02, .9, np.abs(z - (np.interp(x, ux, uz) + np.interp(x, lx, lz)) / 2) - .45)
    weights = ((-1, .12), (-.5, .23), (0, .30), (.5, .23), (1, .12))
    return sum(k * pull(x + o * spread, z) for o, k in weights) * (1 - opened)


def pull(x, z):
    up, lo = np.interp(x, ux, uz), np.interp(x, lx, lz)
    meet = lo + .16 * (up - lo)
    above, below = z - up, lo - z
    down = -(up - meet) * (1 - smooth(0, 2.2, above))
    rise = (meet - lo) * (1 - smooth(0, .9, below))
    return np.where(z > (up + lo) / 2, down, rise)


skin0 = np.concatenate(rings)
skin_off = skin0[:, 1] - face(skin0[:, 0], skin0[:, 2])
hx, hz = pts[..., 0], pts[..., 2]
hair_off = pts[..., 1] - face(hx, hz)
mobile = np.flatnonzero(np.abs(shut(hx, hz, 0)).max(1) > 2e-4)  # the others never move with the lids
gust = np.stack([noise(x, z, .9, 401), noise(x, z, .9, 402)], 1)


def key(t, *points):
    """Smooth steps through (second, value)."""
    ts, vs = zip(*points)
    i = int(np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 2))
    return vs[i] + (vs[i + 1] - vs[i]) * float(smooth(ts[i], ts[i + 1], np.float64(t)))


def pose(t):
    opened = key(t, (0, 0), (1.5, 0), (2.0, .34), (2.35, .30), (2.95, 1.03), (3.2, 1), (9.35, 1), (10.05, .04), (10.45, .04), (11, .55))
    size = key(t, (0, .66), (2.5, .66), (3.55, .27), (4.2, .31), (6.2, .30), (6.6, .38), (8.6, .34), (9.6, .32), (11, .40))
    yaw = key(t, (0, 0), (2.9, 0), (3.0, 2), (4.4, 2), (4.47, -1), (5.9, -1), (6.10, -13), (6.7, -11), (8.05, 12), (8.45, 13), (8.9, 0), (11, 0))
    pitch = key(t, (0, 0), (2.9, 0), (3.0, 1), (5.9, 1), (6.10, 6), (7.1, 9), (8.05, 5), (8.45, 6), (8.9, 0), (11, 0))
    # lids and skin
    dz = shut(skin0[:, 0], skin0[:, 2], opened)
    v = skin0.copy()
    v[:, 2] += dz
    v[:, 1] = face(v[:, 0], v[:, 2]) + skin_off
    skin.data.vertices.foreach_set("co", v.astype(np.float32).ravel())
    skin.data.update()
    # every point of a hair keeps its height above the skin, and the wind moves the tips
    p = pts.copy()
    a, b = hx[mobile], hz[mobile]
    b = b + shut(a, b, opened)
    p[mobile, :, 2] = b
    p[mobile, :, 1] = face(a, b) + hair_off[mobile]
    blow = (.5 + .5 * math.sin(t * .9 + 1)) * np.sin(2.1 * t + 2.6 * gust[:, 0] + .8 * x) * .55 + np.sin(5.3 * t + 5 * gust[:, 1]) * .18
    p[..., 0] -= (blow * length * .16)[:, None] * kk[..., 0] ** 2
    p[..., 2] += (blow * length * .09)[:, None] * kk[..., 0] ** 2
    fur.data.points.foreach_set("position", p.astype(np.float32).ravel())
    fur.data.update_tag()
    # the iris opens and closes, and the eye turns
    r = size + bb * (1 - size)
    f = 1 + .003 * fibre * (1 - bb)
    q = np.stack([RAD * r * cx * f, y, RAD * r * cz * f], -1).reshape(-1, 3)
    iris.data.vertices.foreach_set("co", q.astype(np.float32).ravel())
    iris.data.update()
    turn = Euler((math.radians(-pitch), 0, math.radians(yaw)), "XYZ").to_matrix().to_4x4()
    iris.matrix_world = turn
    pupil.matrix_world = turn @ Matrix.Translation((0, -.44, 0)) @ Matrix.Diagonal((.9, .05, .9, 1))
    cornea.matrix_world = turn @ Matrix.Translation((0, -.145, 0))
    # the moth: in from the left, across the sun, over the eye, out to the right
    s = (t - 5.75) / 2.9
    away = not -.15 < s < 1.15
    loc = Vector((-6.2 + 12.0 * s, -3.0 - .9 * math.sin(math.pi * min(max(s, 0), 1)), 2.35 + 1.05 * math.sin(math.pi * min(max(s, 0), 1)) + .30 * math.sin(9 * s + .5) + .12 * math.sin(23 * s)))
    face_eye = (Vector((0, 0, 0)) - loc).to_track_quat("Y", "Z").to_matrix().to_4x4() @ Matrix.Rotation(math.radians(22 * math.sin(7 * s)), 4, "Y")
    flap = math.sin(2 * math.pi * 7.3 * t)
    for side, ob in zip((-1, 1), wings):
        ob.matrix_world = Matrix.Translation(loc) @ face_eye @ Matrix.Rotation(side * math.radians(18 + 48 * flap), 4, "Z") @ Matrix.Scale(MOTH, 4)
    body.matrix_world = Matrix.Translation(loc) @ face_eye @ Matrix.Diagonal((MOTH, MOTH, MOTH * 3, 1))
    for ob in (*wings, body):
        ob.hide_render, ob.visible_camera = away, False  # only its shadow, and what the eye sees
    cam_ob.location.y = -11 + .75 * float(smooth(0, 11, np.float64(t)))
    cam.dof.focus_distance = -cam_ob.location.y - .65


if FILM:
    pathlib.Path(OUT).mkdir(parents=True, exist_ok=True)
    scene.render.use_persistent_data = True
    for f in range(FIRST, LAST + 1):
        path = pathlib.Path(OUT, f"{f:04d}.png")
        if path.exists():
            continue
        pose(f / 24)
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        print("frame", f, flush=True)
else:
    pose(SECOND)
    bpy.ops.render.render(write_still=True)
    print("saved", OUT)
