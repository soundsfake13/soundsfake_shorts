"""Day 97 — SUN-SHELTER style (the Sahara used to be green).
A sunlit sandstone rock shelter in the desert, seen in hard midday light (the opposite of day 43's torch-lit cave):
- the wall is procedural pink-orange sandstone: wavy strata bands, relief lit from the upper left, fresh pale
  spalls, dark desert-varnish streaks running down from the lip, sand grain; the overhang throws a cool blue shadow
  across the top of the frame that breathes slowly; sunlit dust motes drift;
- every scene is a different part of the same wall (the camera pans across the panel, with a slow push-in);
- pictures are original Saharan-style BICHROME paintings: red-ochre silhouettes with kaolin-white outlines and spots
  (hippo, giraffe, elephant, people, fish), soaked into the rock grain and painted in with a ragged dabbed edge;
- titles are PECKED like petroglyphs: thousands of pale hammer-dots appear in random order inside Bowlby One letters,
  over a faint abraded fill and a dark halo (always readable);
- GREEN = rain: a ragged wet front spreads over the wall, the sandstone darkens, painted grass tufts and acacias grow;
  drying = the front retreats and a dune slides in with blowing sand;
- cuts are SAND GUSTS: a streaky band of blown sand sweeps across the frame;
- captions: Archivo Black cream with a dark umber outline, active word in fresh-grass lime; progress = row of ochre
  finger dots; ending = painted switch whose knob is a yellow-ochre sun; on "It's" it rolls to TRUE, the track
  repaints green and the wall greens out from the knob; last frames dissolve into the hook.
Music: original D-minor-pentatonic plucked ngoni-like lute (100 bpm) + frame drum + shaker, desert wind bed,
rain hiss in the rain scene, pecking ticks when titles appear.
Usage: python3 engine/styles/day97_sunshelter.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

OCHRE = (166, 52, 34); KAO = (246, 238, 222); YOCH = (232, 170, 56); MANG = (58, 34, 28)
GRASS = (108, 150, 60); LAKE = (70, 122, 146); PALE = (252, 238, 214); UMBER = (52, 30, 20); LIME = (196, 236, 96)
SANDC = (238, 204, 156)
CAP_Y = 1622

FONTFILE = {"B": "BowlbyOne-Regular.ttf", "A": "ArchivoBlack-Regular.ttf"}
_F = {}
def font(kind, s):
    k = (kind, int(s))
    if k not in _F: _F[k] = ImageFont.truetype(os.path.join(FONTS, FONTFILE[kind]), int(s))
    return _F[k]

LINES = spec["lines"]
voice, words, total = narrate(spec, lead=0.08)
def kw(ln, word, after=0):
    for i in range(ln["_w0"] + after, ln["_w1"]):
        if word.lower() in words[i][0].lower(): return words[i][1] - ln["_s"]
    return 0.0
def wt(ln, k): return words[min(ln["_w0"] + k, ln["_w1"] - 1)][1] - ln["_s"]
def seq(lt, a, d): return float(np.clip((lt - a) / d, 0, 1))
SC = {ln["scene"]["type"]: ln for ln in LINES}

# ---------------- textures ----------------
def fbm(seed, h, w, scales, amps):
    rr = np.random.default_rng(seed); acc = np.zeros((h, w), np.float32)
    for s, a in zip(scales, amps):
        g = rr.random((max(2, h // s + 2), max(2, w // s + 2))).astype(np.float32)
        acc += a * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
    acc -= acc.min(); return acc / max(1e-6, acc.max())

RH, RW = 2500, 1700
def make_rock():
    warp = fbm(11, RH, RW, [600, 200, 60], [1, 0.5, 0.2])
    Y, X = np.mgrid[0:RH, 0:RW].astype(np.float32)
    s = Y + 90 * warp + 0.06 * X
    band = 0.5 + 0.32 * np.sin(s / 27) + 0.18 * np.sin(s / 9.3 + 1.7) + 0.12 * np.sin(s / 61 + 0.3)
    tone_ = fbm(12, RH, RW, [800, 300, 100, 30], [1, 0.6, 0.3, 0.12])
    light = np.array([238, 182, 134], np.float32); dark = np.array([194, 118, 80], np.float32)
    k = np.clip(0.55 * band + 0.45 * tone_, 0, 1)[..., None]
    col = dark + (light - dark) * k
    pale = np.clip((np.sin(s / 140 + 2) - 0.86) * 6, 0, 1)[..., None]          # occasional pale bands
    col = col * (1 - 0.6 * pale) + np.array([242, 212, 172], np.float32) * 0.6 * pale
    h = fbm(13, RH, RW, [500, 200, 80, 30, 10], [1, 0.7, 0.3, 0.1, 0.04])
    gy, gx = np.gradient(h * 160)
    shade = np.clip(1.0 + (-gx * 0.55 - gy * 0.75) * 0.22, 0.82, 1.15)
    col *= shade[..., None]
    sp = fbm(14, RH, RW, [260, 90, 30], [1, 0.5, 0.25])                         # fresh spalls (pinker, paler)
    spm = np.clip((sp - 0.72) * 12, 0, 1)[..., None]
    col = col * (1 - 0.45 * spm) + np.array([246, 196, 160], np.float32) * 0.45 * spm
    vr = np.zeros((RH, RW), np.float32); rnd = random.Random(97)              # desert varnish streaks
    for _ in range(45):
        x = rnd.uniform(0, RW); y0 = rnd.uniform(-200, RH * 0.6); L = rnd.uniform(200, 1100)
        cv2.line(vr, (int(x), int(y0)), (int(x + rnd.uniform(-30, 30)), int(y0 + L)), rnd.uniform(0.4, 1.0), int(rnd.uniform(6, 40)))
    vr = cv2.GaussianBlur(vr, (0, 0), sigmaX=7, sigmaY=40) * (0.6 + 0.6 * fbm(15, RH, RW, [120, 40], [1, 0.5]))
    col = col * (1 - 0.26 * np.clip(vr, 0, 1)[..., None] * np.array([0.85, 1.0, 1.05], np.float32))
    n = np.random.default_rng(16).normal(0, 1, (RH, RW)).astype(np.float32)
    col *= (1 + 0.08 * cv2.GaussianBlur(n, (0, 0), 0.6))[..., None]
    im = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im, "RGBA")
    for _ in range(16):                                                         # cracks
        x, y = rnd.uniform(0, RW), rnd.uniform(0, RH); a = rnd.uniform(0, 6.28); pts = [(x, y)]
        for _ in range(rnd.randint(6, 18)):
            a += rnd.uniform(-0.5, 0.5); x += 24 * math.cos(a); y += 24 * math.sin(a); pts.append((x, y))
        d.line([(p[0] + 2, p[1] + 2) for p in pts], fill=(255, 230, 200, 50), width=3)
        d.line(pts, fill=(70, 36, 24, 130), width=rnd.choice([2, 3]))
    return np.asarray(im).astype(np.float32)
ROCK = make_rock()

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
GRAIN = (0.55 + 0.5 * fbm(17, H, W, [6, 3, 2, 1], [1, 0.8, 0.6, 0.5])).clip(0, 1)
GRAIN = np.where(np.random.default_rng(18).random((H, W)) < 0.035, 0.25, GRAIN).astype(np.float32)

# sunlight: warm from the upper left; overhang shadow along the top
LIGHT = np.clip(1.12 - 0.22 * (XX / W * 0.5 + YY / H * 0.8), 0.82, 1.12)[..., None] * np.array([1.04, 1.0, 0.92], np.float32)
_edge = fbm(19, 1, W, [180, 60, 20], [1, 0.5, 0.25])[0]
SHADOW_EDGE = 150 + 90 * _edge
VIG = np.clip(1.1 - 0.55 * (((XX - W / 2) / W) ** 2 + ((YY - H * 0.5) / H) ** 2) * 2.0, 0.66, 1.05)[..., None]
CAPBAND = (1 - 0.36 * np.exp(-((YY[:, :1] - CAP_Y) / 100) ** 2))[..., None]

# ---------------- green (rain) map ----------------
QH, QW = H // 4, W // 4
NZQ = fbm(20, QH, QW, [80, 30, 10, 4], [1, 0.6, 0.3, 0.15])
qY, qX = np.mgrid[0:QH, 0:QW].astype(np.float32) * 4
def green_map(level, ox=None, oy=None, mode="ramp"):
    """0..1 wetness/greenness. level<0 -> none, level>1.3 -> all."""
    if level <= -0.5: return None
    if mode == "ramp": base = 0.6 * qX / W + 0.4 * qY / H
    elif mode == "up": base = 1.0 - qY / H
    else: base = np.hypot(qX - ox, qY - oy) / 1400
    g = np.clip((level - base - 0.35 * NZQ) * 5, 0, 1).astype(np.float32)
    if g.max() <= 0: return None
    return cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)

def make_grass():
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    rnd = random.Random(5)
    greens = [(96, 140, 54), (124, 166, 66), (78, 120, 50), (140, 176, 74)]
    for _ in range(62):
        cx, cy = rnd.uniform(-40, W + 40), rnd.uniform(600, 1560)
        for _ in range(rnd.randint(3, 8)):
            x, y = cx + rnd.gauss(0, 70), cy + rnd.gauss(0, 30)
            col = rnd.choice(greens)
            for k in range(rnd.randint(4, 7)):
                L = rnd.uniform(26, 70); a = -math.pi / 2 + rnd.uniform(-0.7, 0.7)
                pts = [(x, y), (x + L * 0.5 * math.cos(a) + rnd.uniform(-5, 5), y + L * 0.5 * math.sin(a)),
                       (x + L * math.cos(a) + 0.25 * L * math.cos(a), y + L * math.sin(a))]
                d.line(pts, fill=col + (235,), width=rnd.choice([4, 5, 6]), joint="curve")
    for _ in range(36):   # stray tufts higher up
        x, y = rnd.uniform(0, W), rnd.uniform(200, 720); col = rnd.choice(greens)
        for k in range(4):
            a = -math.pi / 2 + rnd.uniform(-0.6, 0.6); L = rnd.uniform(20, 44)
            d.line([(x, y), (x + L * math.cos(a), y + L * math.sin(a))], fill=col + (220,), width=4)
    a = np.asarray(im).astype(np.float32)
    return a[..., :3], a[..., 3] / 255 * GRAIN
GRS_C, GRS_A = make_grass()

# ---------------- pigment layers ----------------
class Layer:
    """A painted shape on the wall. draw(d) draws in white on an L canvas (frame coords)."""
    def __init__(self, draw, seed=0, mode="sweep", outline=0, cx=None, cy=None):
        im = Image.new("L", (W, H), 0); draw(ImageDraw.Draw(im))
        m = np.asarray(im).astype(np.float32) / 255
        ys, xs = np.where(m > 0.01)
        p = 16 + outline
        self.y0, self.y1 = max(0, ys.min() - p), min(H, ys.max() + p)
        self.x0, self.x1 = max(0, xs.min() - p), min(W, xs.max() + p)
        m = m[self.y0:self.y1, self.x0:self.x1]
        h, w = m.shape
        n = fbm(seed + 100, h, w, [12, 5, 2], [1, 0.6, 0.4])
        m = np.clip((cv2.GaussianBlur(m, (0, 0), 1.3) - 0.5 + 0.35 * (n - 0.5)) * 3.5 + 0.5, 0, 1)
        self.m = m
        self.ring = None
        if outline:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * outline + 1, 2 * outline + 1))
            r = np.clip(cv2.dilate(m, k) - m, 0, 1)
            self.ring = np.clip((r - 0.3 + 0.4 * (n - 0.5)) * 2.5, 0, 1)
        nz = fbm(seed + 200, h, w, [40, 14, 5], [1, 0.5, 0.3])
        if mode == "sweep": ramp = np.mgrid[0:h, 0:w][1].astype(np.float32) / max(w, 1)
        elif mode == "down": ramp = np.mgrid[0:h, 0:w][0].astype(np.float32) / max(h, 1)
        else:
            gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
            ccx = (cx - self.x0) if cx is not None else w / 2; ccy = (cy - self.y0) if cy is not None else h / 2
            ramp = np.hypot(gx - ccx, gy - ccy); ramp /= max(1, ramp.max())
        self.rn = 0.72 * ramp + 0.28 * nz
        wear = fbm(seed + 300, h, w, [60, 20, 7], [1, 0.6, 0.4])
        self.gr = GRAIN[self.y0:self.y1, self.x0:self.x1, None] * np.clip(0.62 + 0.55 * wear, 0, 1)[..., None]
    def apply(self, img, u, col, a=1.0, ocol=KAO, ou=None):
        if a <= 0.01: return
        sl = img[self.y0:self.y1, self.x0:self.x1]
        lum = sl.mean(axis=2, keepdims=True) / 185.0
        tex = np.clip(0.8 + 0.25 * lum, 0.75, 1.15)
        if u > 0:
            rev = np.clip((u * 1.3 - self.rn) * 9, 0, 1)[..., None]
            al = self.m[..., None] * rev * self.gr * a * 0.94
            sl[:] = sl * (1 - al) + np.array(col, np.float32) * tex * al
        if self.ring is not None and ocol is not None:
            ou = (u - 0.25) / 0.75 if ou is None else ou
            if ou > 0:
                rev = np.clip((ou * 1.3 - self.rn) * 9, 0, 1)[..., None]
                al = self.ring[..., None] * rev * self.gr * a * 0.92
                sl[:] = sl * (1 - al) + np.array(ocol, np.float32) * tex * al

def T(cx, cy, s, pts): return [(cx + x * s, cy + y * s) for x, y in pts]
def E(cx, cy, s, b): return [cx + b[0] * s, cy + b[1] * s, cx + b[2] * s, cy + b[3] * s]

def hippo(d, cx, cy, s):
    d.ellipse(E(cx, cy, s, (-120, -62, 110, 58)), fill=255)
    d.ellipse(E(cx, cy, s, (70, -58, 170, 22)), fill=255)
    d.ellipse(E(cx, cy, s, (130, -34, 205, 34)), fill=255)
    for b in ((92, -76, 114, -50), (118, -74, 138, -48)): d.ellipse(E(cx, cy, s, b), fill=255)
    for x0 in (-92, -46, 34, 78): d.rounded_rectangle(E(cx, cy, s, (x0, 20, x0 + 34, 92)), radius=int(10 * s), fill=255)
    d.line(T(cx, cy, s, [(-116, -10), (-140, 8)]), fill=255, width=int(9 * s))
def giraffe(d, cx, cy, s):
    d.ellipse(E(cx, cy, s, (-80, -40, 72, 34)), fill=255)
    d.polygon(T(cx, cy, s, [(30, -30), (70, -14), (128, -204), (104, -214)]), fill=255)
    d.ellipse(E(cx, cy, s, (98, -236, 160, -202)), fill=255)
    for x in (110, 124): d.line(T(cx, cy, s, [(x, -226), (x - 4, -252)]), fill=255, width=int(6 * s))
    for x0, x1 in ((-62, -70), (-38, -34), (36, 30), (56, 66)):
        d.line(T(cx, cy, s, [(x0, 10), (x1, 160)]), fill=255, width=int(13 * s))
    d.line(T(cx, cy, s, [(-76, -16), (-100, 50)]), fill=255, width=int(5 * s))
def gspots(d, cx, cy, s):
    r = random.Random(3)
    for _ in range(13):
        x, y = r.uniform(-58, 52), r.uniform(-22, 18); rr = r.uniform(6, 10)
        d.ellipse(E(cx, cy, s, (x - rr, y - rr, x + rr, y + rr)), fill=255)
    for k in range(5):
        y = -40 - 32 * k; x = 62 + 11 * k
        d.ellipse(E(cx, cy, s, (x - 7, y - 7, x + 7, y + 7)), fill=255)
def elephant(d, cx, cy, s):
    d.ellipse(E(cx, cy, s, (-130, -78, 112, 62)), fill=255)
    d.ellipse(E(cx, cy, s, (66, -100, 168, 14)), fill=255)
    d.line(T(cx, cy, s, [(150, -20), (182, 30), (184, 92), (204, 120)]), fill=255, width=int(24 * s), joint="curve")
    for x0 in (-104, -58, 30, 74): d.rounded_rectangle(E(cx, cy, s, (x0, 20, x0 + 40, 118)), radius=int(10 * s), fill=255)
    d.line(T(cx, cy, s, [(-126, -20), (-150, 20)]), fill=255, width=int(8 * s))
def eear(d, cx, cy, s): d.ellipse(E(cx, cy, s, (62, -86, 128, 6)), fill=255)
def tusk(d, cx, cy, s): d.line(T(cx, cy, s, [(150, 6), (176, 26), (198, 24)]), fill=255, width=int(9 * s), joint="curve")
def person(d, x, y, s, pose=0):
    w = int(9 * s)
    d.ellipse([x - 13 * s, y - 72 * s, x + 13 * s, y - 46 * s], fill=255)
    d.line([(x, y - 46 * s), (x + 3 * s, y + 4 * s)], fill=255, width=w)
    arm = [(-34, -50), (34, -54)] if pose == 0 else [(-30, -2), (32, -64)]
    d.line([(x - 0 * s, y - 34 * s), (x + arm[0][0] * s, y + arm[0][1] * s)], fill=255, width=w)
    d.line([(x, y - 34 * s), (x + arm[1][0] * s, y + arm[1][1] * s)], fill=255, width=w)
    d.line([(x + 3 * s, y + 4 * s), (x - 22 * s, y + 62 * s)], fill=255, width=w)
    d.line([(x + 3 * s, y + 4 * s), (x + 26 * s, y + 60 * s)], fill=255, width=w)
def fish(d, x, y, s, flip=1):
    d.ellipse([x - 46 * s, y - 18 * s, x + 46 * s, y + 18 * s], fill=255)
    d.polygon([(x - flip * 40 * s, y), (x - flip * 76 * s, y - 24 * s), (x - flip * 76 * s, y + 24 * s)], fill=255)
def acacia(d, x, y, s):
    d.line([(x, y), (x - 6 * s, y - 70 * s), (x - 30 * s, y - 120 * s)], fill=255, width=int(10 * s))
    d.line([(x - 6 * s, y - 70 * s), (x + 30 * s, y - 118 * s)], fill=255, width=int(9 * s))
def crown(d, x, y, s):
    for dx, dy, rx, ry in ((-40, -132, 70, 20), (26, -132, 66, 18), (-8, -146, 60, 16)):
        d.ellipse([x + (dx - rx) * s, y + (dy - ry) * s, x + (dx + rx) * s, y + (dy + ry) * s], fill=255)
def lake_shape(d, cx, cy, R):
    r = random.Random(9); pts = []
    for k in range(48):
        a = 2 * math.pi * k / 48
        rr = R * (1 + 0.12 * math.sin(3 * a + 1) + 0.07 * math.sin(7 * a) + r.uniform(-0.03, 0.03))
        pts.append((cx + rr * math.cos(a) * 1.05, cy + rr * math.sin(a) * 0.78))
    d.polygon(pts, fill=255)
def waves(d, cx, cy, R):
    for k, (dx, dy, L) in enumerate(((-0.45, -0.35, 0.5), (0.05, -0.12, 0.6), (-0.3, 0.2, 0.45), (0.2, 0.42, 0.4))):
        x0 = cx + dx * R; y0 = cy + dy * R * 0.78
        pts = [(x0 + i * 10, y0 + 9 * math.sin(i * 0.9)) for i in range(int(L * R / 10))]
        d.line(pts, fill=255, width=6)

L_ = {}
def lay(key, fn, **kw_):
    if key not in L_: L_[key] = Layer(fn, **kw_)
    return L_[key]

# hook
L_["hk_hippo"] = Layer(lambda d: hippo(d, 470, 1100, 2.6), seed=1, outline=9)
# animals scene
L_["el"] = Layer(lambda d: elephant(d, 310, 840, 1.45), seed=2, outline=7)
L_["el_ear"] = Layer(lambda d: eear(d, 310, 840, 1.45), seed=3)
L_["el_tusk"] = Layer(lambda d: tusk(d, 310, 840, 1.45), seed=4)
L_["gi"] = Layer(lambda d: giraffe(d, 790, 900, 1.6), seed=5, outline=7, mode="down")
L_["gi_sp"] = Layer(lambda d: gspots(d, 790, 900, 1.6), seed=6)
L_["hi"] = Layer(lambda d: hippo(d, 390, 1250, 1.45), seed=7, outline=7)
L_["ppl"] = Layer(lambda d: [person(d, 690 + 82 * k, 1370, 1.05, k % 2) for k in range(4)], seed=8)
# rains / lake
L_["tree1"] = Layer(lambda d: acacia(d, 860, 1170, 1.7), seed=9, mode="down")
L_["crown1"] = Layer(lambda d: crown(d, 860, 1170, 1.7), seed=10)
L_["tree2"] = Layer(lambda d: acacia(d, 190, 1080, 1.3), seed=11, mode="down")
L_["crown2"] = Layer(lambda d: crown(d, 190, 1080, 1.3), seed=12)
L_["lake"] = Layer(lambda d: lake_shape(d, 540, 1060, 390), seed=13, mode="radial", outline=8, cx=540, cy=1060)
L_["waves"] = Layer(lambda d: waves(d, 540, 1060, 390), seed=14)
L_["fish"] = Layer(lambda d: [fish(d, 420, 980, 1.2), fish(d, 650, 1120, 1.0, -1), fish(d, 560, 900, 0.8)], seed=15, outline=5)

# ---------------- pecked (petroglyph) titles ----------------
_PK = {}
def pecked(txt, size, col=PALE, maxw=980, seed=0):
    k = (txt, size, col, maxw)
    if k in _PK: return _PK[k]
    while font("B", size).getlength(txt) > maxw and size > 40: size -= 4
    f = font("B", size); tw = int(f.getlength(txt)); pad = int(size * 0.35)
    w, h = tw + 2 * pad, int(size * 1.35) + 2 * pad
    im = Image.new("L", (w, h), 0); ImageDraw.Draw(im).text((w / 2, h / 2), txt, font=f, fill=255, anchor="mm")
    m = np.asarray(im).astype(np.float32) / 255
    sp = max(5.0, size / 14); r = max(2, int(sp * 0.62))
    rnd = np.random.default_rng(len(txt) * 7 + size + seed)
    pts = []
    for y in np.arange(sp / 2, h, sp):
        for x in np.arange(sp / 2, w, sp):
            xx, yy = x + rnd.uniform(-0.35, 0.35) * sp, y + rnd.uniform(-0.35, 0.35) * sp
            if m[min(h - 1, int(yy)), min(w - 1, int(xx))] > 0.5: pts.append((xx, yy))
    order = rnd.permutation(len(pts)) / max(1, len(pts))
    A = np.zeros((h, w), np.float32); O = np.full((h, w), 2.0, np.float32)
    for (x, y), o in zip(pts, order):
        rr = r * rnd.uniform(0.8, 1.15)
        cv2.circle(A, (int(x * 4), int(y * 4)), int(rr * 4), 1.0, -1, cv2.LINE_AA, shift=2)
        cv2.circle(O, (int(x * 4), int(y * 4)), int(rr * 4 + 4), float(o), -1, shift=2)
    halo = cv2.GaussianBlur(m, (0, 0), size / 16)
    _PK[k] = dict(A=A, O=O, fill=cv2.GaussianBlur(m, (0, 0), 1.0) * 0.33, halo=halo, col=col, w=w, h=h)
    return _PK[k]

def put_pecked(img, P, cx, cy, u, a=1.0):
    if u <= 0 or a <= 0: return
    w, h = P["w"], P["h"]; x0, y0 = int(cx - w / 2), int(cy - h / 2)
    X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    ry_, rx_ = slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0)
    sl = img[Y0:Y1, X0:X1]
    hu = min(1.0, u * 1.6) * a
    halo = P["halo"][ry_, rx_, None] * 0.74 * hu
    sl[:] = sl * (1 - halo) + np.array((60, 30, 18), np.float32) * halo
    fl = P["fill"][ry_, rx_, None] * hu
    sl[:] = sl * (1 - fl) + np.array(P["col"], np.float32) * fl
    vis = (P["A"][ry_, rx_] * (P["O"][ry_, rx_] < u * 1.02))[..., None] * a
    g = GRAIN[Y0:Y1, X0:X1, None]
    sl[:] = sl * (1 - vis) + np.array(P["col"], np.float32) * (0.9 + 0.12 * g) * vis

def pk(img, txt, size, cx, cy, lt, at, col=PALE, dur=0.45, a=1.0, maxw=980):
    put_pecked(img, pecked(txt, size, col, maxw), cx, cy, seq(lt, at, dur), a)

# ---------------- wall ----------------
CAM = {"hook": (260, 120), "tease": (300, 160), "rains": (520, 380), "lake": (160, 520), "animals": (420, 30),
       "wobble": (60, 300), "dry": (380, 60), "end": (240, 420)}
def wall(typ, lt):
    ox, oy = CAM[typ]; ox = int(ox + 14 * lt); oy = int(oy + 4 * lt)
    return ROCK[oy:oy + H, ox:ox + W].copy()

def greenify(img, g, grass=1.0):
    if g is None: return
    gg = g[..., None]
    img[:] = img * (1 - 0.34 * gg) + gg * np.array([44, 66, 26], np.float32)
    a = GRS_A[..., None] * gg * grass
    img[:] = img * (1 - a) + GRS_C * a

# ---------------- scenes ----------------
def sc_hook(img, ln, lt, t, dur):
    img[:] = wall("hook", lt)
    greenify(img, green_map(0.78 + 0.12 * ease(lt / max(dur, 0.1)), mode="up"))
    L_["hk_hippo"].apply(img, 1.0, OCHRE)
    pk(img, "THE SAHARA", 150, 540, 330, 1, 0)
    pk(img, "WAS GREEN", 176, 540, 520, 1, 0, col=LIME)

def sc_tease(img, ln, lt, t, dur):
    img[:] = wall("tease", lt)
    k = kw(ln, "off")
    lev = 0.9 - 1.6 * ease(seq(lt, k - 0.15, 0.7))
    greenify(img, green_map(lev, mode="up"))
    L_["hk_hippo"].apply(img, 1.0, OCHRE, a=1 - 0.45 * seq(lt, k, 0.8))
    pk(img, "WHAT SWITCHED", 120, 540, 330, lt, -0.1, dur=0.35)
    pk(img, "IT OFF?", 190, 540, 520, lt, 0.25, dur=0.4)
    pk(img, "EVEN STRANGER", 84, 540, 1450 - 40, lt, kw(ln, "stranger") - 0.1, col=YOCH)

def rain(img, t, a):
    if a <= 0: return
    ov = img.copy(); r = random.Random(int(t * 30))
    for _ in range(140):
        x = r.uniform(-100, W); y = (r.uniform(0, H) + t * 1400) % (H + 200) - 100
        cv2.line(ov, (int(x), int(y)), (int(x - 14), int(y + 46)), KAO, 3, cv2.LINE_AA)
    img[:] = img * (1 - 0.45 * a) + ov * 0.45 * a

def sc_rains(img, ln, lt, t, dur):
    img[:] = wall("rains", lt)
    lev = -0.3 + 1.9 * ease(seq(lt, kw(ln, "rains") - 0.3, 1.8))
    greenify(img, green_map(lev, mode="up"))
    L_["tree1"].apply(img, seq(lt, kw(ln, "grassland") - 0.2, 0.5), (122, 62, 40))
    L_["crown1"].apply(img, seq(lt, kw(ln, "grassland"), 0.5), (50, 86, 40))
    L_["tree2"].apply(img, seq(lt, kw(ln, "grassland") + 0.2, 0.5), (122, 62, 40))
    L_["crown2"].apply(img, seq(lt, kw(ln, "grassland") + 0.4, 0.5), (50, 86, 40))
    L_["lake"].apply(img, 0.38 * seq(lt, kw(ln, "lakes") - 0.15, 0.6), LAKE, ocol=KAO, ou=0)
    rain(img, t, seq(lt, kw(ln, "rains") - 0.4, 0.3) * (1 - 0.6 * seq(lt, dur - 0.6, 0.5)))
    pk(img, "11,000", 210, 540, 330, lt, -0.1, dur=0.35)
    pk(img, "YEARS AGO", 100, 540, 500, lt, 0.2, dur=0.35)

def sc_lake(img, ln, lt, t, dur):
    img[:] = wall("lake", lt)
    greenify(img, green_map(2.0))
    u = 0.38 + 0.62 * ease(seq(lt, 0.0, 1.8))
    L_["lake"].apply(img, u, LAKE, ocol=KAO, ou=seq(lt, 1.2, 0.8))
    L_["waves"].apply(img, seq(lt, 1.5, 0.6), KAO)
    L_["fish"].apply(img, seq(lt, kw(ln, "Caspian") - 0.4, 0.6), OCHRE)
    k = kw(ln, "almost") - 0.1
    if lt < k:
        pk(img, "ONE LAKE", 150, 540, 310, lt, -0.1, dur=0.35)
        pk(img, "GREW...", 110, 540, 470, lt, 0.2, dur=0.35)
    else:
        pk(img, "ALMOST AS BIG AS", 92, 540, 290, lt, k, dur=0.35)
        pk(img, "THE CASPIAN SEA", 118, 540, 440, lt, kw(ln, "Caspian") - 0.15, col=LIME, dur=0.35)

def sc_animals(img, ln, lt, t, dur):
    img[:] = wall("animals", lt)
    greenify(img, green_map(2.0), grass=0.8)
    a1, a2, a3 = kw(ln, "Hippos") - 0.1, kw(ln, "giraffes") - 0.1, kw(ln, "elephants") - 0.1
    L_["hi"].apply(img, seq(lt, a1, 0.55), OCHRE)
    L_["gi"].apply(img, seq(lt, a2, 0.55), OCHRE)
    L_["gi_sp"].apply(img, seq(lt, a2 + 0.4, 0.4), KAO)
    L_["el"].apply(img, seq(lt, a3, 0.55), OCHRE)
    L_["el_ear"].apply(img, seq(lt, a3 + 0.4, 0.3), (120, 36, 24))
    L_["el_tusk"].apply(img, seq(lt, a3 + 0.5, 0.3), KAO)
    p = kw(ln, "painted") - 0.2
    L_["ppl"].apply(img, seq(lt, kw(ln, "People") - 0.1, 0.6), MANG)
    if lt < p:
        pk(img, "THEY LIVED HERE", 112, 540, 340, lt, -0.1, dur=0.35)
    else:
        pk(img, "PAINTED ON", 120, 540, 300, lt, p, dur=0.35)
        pk(img, "THE ROCKS", 150, 540, 460, lt, p + 0.15, col=YOCH, dur=0.35)

def sc_wobble(img, ln, lt, t, dur):
    img[:] = wall("wobble", lt)
    greenify(img, green_map(0.9 - 0.5 * seq(lt, 0, 1.0)), grass=0.5)
    ex, ey, R = 640, 1010, 250
    # sun
    def sun(d):
        d.ellipse([170 - 92, 840 - 92, 170 + 92, 840 + 92], fill=255)
        for k in range(12):
            a = 2 * math.pi * k / 12 + 0.1
            d.line([(170 + 116 * math.cos(a), 840 + 116 * math.sin(a)), (170 + 160 * math.cos(a), 840 + 160 * math.sin(a))], fill=255, width=12)
    lay("sun", sun, seed=30, mode="radial", cx=170, cy=840).apply(img, seq(lt, -0.2, 0.5), YOCH)
    lay("earth", lambda d: d.ellipse([ex - R, ey - R, ex + R, ey + R], fill=255), seed=31, outline=9, mode="radial",
        cx=ex, cy=ey).apply(img, seq(lt, -0.2, 0.5), OCHRE)
    # rain belt: a green band on the disc that slides north on "north"
    n0 = kw(ln, "pulled") - 0.2
    by = ey + R * (0.28 - 0.62 * ease(seq(lt, n0, 1.2)))
    msk = np.zeros((H, W), np.float32)
    cv2.ellipse(msk, (ex, int(by)), (int(R * 0.98), 52), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    disc = np.zeros((H, W), np.float32); cv2.circle(disc, (ex, ey), R - 6, 1.0, -1, cv2.LINE_AA)
    msk = cv2.GaussianBlur(msk * disc, (0, 0), 3)[..., None] * GRAIN[..., None] * 0.95 * seq(lt, 0.3, 0.5)
    img[:] = img * (1 - msk) + np.array(GRASS, np.float32) * msk
    # 'Sahara' mark: kaolin tick + label
    sy = int(ey - R * 0.34)
    cv2.line(img, (ex + R - 40, sy), (ex + R + 50, sy), KAO, 7, cv2.LINE_AA)
    pk(img, "SAHARA", 54, ex + R - 40, sy - 52, lt, 0.4, maxw=400)
    # wobbling axis
    ph = 1.6 * lt; ang = 0.42 * math.sin(ph); tilt = 0.35 * math.cos(ph)
    top = (ex + (R + 110) * math.sin(ang), ey - (R + 110) * math.cos(ang) * (0.9 + 0.1 * tilt))
    bot = (2 * ex - top[0], 2 * ey - top[1])
    ov = img.copy()
    for k in range(0, 360, 20):   # dotted precession circle above the pole
        a = math.radians(k); x = ex + (R + 110) * math.sin(0.42 * math.sin(a)) ; y = ey - (R + 110) + 26 * math.cos(a)
        cv2.circle(ov, (int(x), int(y + 14)), 6, KAO, -1, cv2.LINE_AA)
    cv2.line(ov, (int(top[0]), int(top[1])), (int(bot[0]), int(bot[1])), KAO, 9, cv2.LINE_AA)
    cv2.circle(ov, (int(top[0]), int(top[1])), 14, KAO, -1, cv2.LINE_AA)
    av = seq(lt, kw(ln, "wobble") - 0.4, 0.4)
    img[:] = img * (1 - 0.92 * av) + ov * 0.92 * av
    if lt < kw(ln, "wobble") - 0.3:
        pk(img, "WHAT DID IT?", 130, 540, 360, lt, -0.1, dur=0.35)
    else:
        pk(img, "EARTH", 110, 540, 300, lt, kw(ln, "wobble") - 0.3, dur=0.3)
        pk(img, "WOBBLES", 160, 540, 450, lt, kw(ln, "wobble") - 0.15, col=YOCH, dur=0.35)
    pk(img, "RAINS MOVE NORTH", 82, 540, 1420, lt, kw(ln, "north") - 0.2, col=LIME)

def dune(img, lt, s):
    if s <= 0: return
    top = 1560 - 560 * ease(s)
    prof = top + 60 * np.sin(XX[0] / 260 + 1.0 + 0.3 * lt) + 30 * np.sin(XX[0] / 90 + 2)
    m = np.clip((YY - prof[None, :]) / 6, 0, 1)
    rip = 0.93 + 0.07 * np.sin((YY - 0.35 * XX) / 11 + 2 * np.sin(XX / 140))
    col = np.array(SANDC, np.float32) * (rip * (1 - 0.12 * np.clip((YY - prof[None, :]) / 500, 0, 1)))[..., None]
    lip = np.exp(-((YY - prof[None, :] - 4) / 6) ** 2)[..., None] * 0.25
    img[:] = img * (1 - m[..., None]) + col * m[..., None]
    img[:] = img * (1 - lip) + np.array((255, 236, 200), np.float32) * lip

def blowing(img, t, a):
    if a <= 0: return
    ov = img.copy(); r = random.Random(int(t * 30))
    for _ in range(220):
        y = r.uniform(300, H); x = (r.uniform(0, W) + t * 900 * r.uniform(0.6, 1.4)) % (W + 200) - 100
        L = r.uniform(10, 60)
        cv2.line(ov, (int(x), int(y)), (int(x + L), int(y - L * 0.08)), SANDC, r.choice([1, 2, 3]), cv2.LINE_AA)
    img[:] = img * (1 - 0.6 * a) + ov * 0.6 * a

def sc_dry(img, ln, lt, t, dur):
    img[:] = wall("animals", lt + 6)
    k = kw(ln, "retreated") - 0.3
    lev = 2.0 - 2.6 * ease(seq(lt, k, 1.4))
    greenify(img, green_map(lev), grass=0.8)
    fade = 1 - 0.5 * seq(lt, k, 2.0)
    for key, col in (("hi", OCHRE), ("gi", OCHRE), ("gi_sp", KAO), ("el", OCHRE), ("el_ear", (120, 36, 24)), ("el_tusk", KAO), ("ppl", MANG)):
        L_[key].apply(img, 1.0, col, a=fade)
    dune(img, lt, seq(lt, kw(ln, "dried") - 0.4, 1.8))
    blowing(img, t, seq(lt, k, 0.6))
    kd = kw(ln, "dried") - 0.2
    if lt < kd:
        pk(img, "5,000", 210, 540, 330, lt, -0.1, dur=0.35)
        pk(img, "YEARS AGO", 100, 540, 500, lt, 0.2, dur=0.35)
    else:
        pk(img, "DRY IN A FEW", 110, 540, 300, lt, kd, dur=0.35)
        pk(img, "HUNDRED YEARS", 130, 540, 460, lt, kw(ln, "hundred") - 0.15, col=YOCH, dur=0.35)

def sc_end(img, ln, lt, t, dur):
    img[:] = wall("end", lt)
    ca = wt(ln, 2) - 0.03; on = eout(seq(lt, ca, 0.3))
    kx, ky = 330 + 420 * on, 960
    g = seq(lt, ca, 1.4)
    if g > 0: greenify(img, green_map(0.05 + 1.6 * eout(g), kx, ky, mode="radial"))
    pk(img, "SOUNDS", 150, 540, 330, 1, 0)
    pk(img, "FAKE?", 210, 540, 530, lt, -0.1, col=YOCH, dur=0.3)
    # track: painted pill, ochre -> green repaint sweeping from the left
    tr = lay("track", lambda d: d.rounded_rectangle([230, ky - 95, 850, ky + 95], radius=95, fill=255), seed=40, outline=10)
    tr.apply(img, 1.0, (150, 58, 38), ou=1.0)
    trg = lay("trackg", lambda d: d.rounded_rectangle([236, ky - 89, 844, ky + 89], radius=89, fill=255), seed=41)
    if g > 0: trg.apply(img, min(1, g * 1.6), GRASS)
    pk(img, "FAKE", 80, 330, ky + 175, 1, 0, col=PALE if on < 0.5 else (196, 150, 120), maxw=400)
    pk(img, "TRUE", 80, 750, ky + 175, 1, 0, col=LIME if on >= 0.5 else (196, 150, 120), maxw=400)
    # knob: yellow-ochre sun (drawn each frame, it rolls)
    rot = on * 2.2
    def knob(d):
        d.ellipse([kx - 72, ky - 72, kx + 72, ky + 72], fill=255)
    m = Image.new("L", (W, H), 0); dd = ImageDraw.Draw(m); knob(dd)
    for k_ in range(10):
        a = 2 * math.pi * k_ / 10 + rot
        dd.line([(kx + 82 * math.cos(a), ky + 82 * math.sin(a)), (kx + 100 * math.cos(a), ky + 100 * math.sin(a))], fill=255, width=9)
    mm = cv2.GaussianBlur(np.asarray(m).astype(np.float32) / 255, (0, 0), 1.2)[..., None]
    sh = np.roll(np.roll(cv2.GaussianBlur(mm[..., 0], (0, 0), 8), 10, 0), 6, 1)[..., None] * 0.4
    img[:] = img * (1 - sh)
    al = mm * (0.6 + 0.4 * GRAIN[..., None])
    img[:] = img * (1 - al) + np.array(YOCH, np.float32) * al
    pk(img, "IT'S TRUE.", 140, 540, 1300, lt, ca + 0.05, col=LIME, dur=0.35)
    pk(img, "FOLLOW FOR MORE", 70, 540, 1450, lt, kw(ln, "Follow") - 0.05, col=PALE, dur=0.35)

SCN = {"hook": sc_hook, "tease": sc_tease, "rains": sc_rains, "lake": sc_lake, "animals": sc_animals,
       "wobble": sc_wobble, "dry": sc_dry, "end": sc_end}

# ---------------- music ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(97)
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def pluck(at, m_, g=0.05):
    x = np.arange(int(0.9 * SR)) / SR; f = mf(m_)
    s = sum(np.sin(2 * np.pi * f * h * x) * (0.9 ** h) / h for h in range(1, 7)) * np.exp(-x * 7)
    s += 0.3 * np.sin(2 * np.pi * f * 2 * x) * np.exp(-x * 30)
    place(music, at, s.astype(np.float32), g)
def drum(at, g=0.18):
    x = np.arange(int(0.4 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (62 + 50 * np.exp(-x * 30)) * x) * np.exp(-x * 9)).astype(np.float32), g)
def slap(at, g=0.05):
    x = np.arange(int(0.08 * SR)) / SR
    place(music, at, (rngm.normal(0, 1, len(x)) * np.exp(-x * 60)).astype(np.float32), g)
def tick(at, g=0.05):
    x = np.arange(int(0.03 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * 2400 * x) * np.exp(-x * 220) + rngm.normal(0, 0.4, len(x)) * np.exp(-x * 300)).astype(np.float32), g)
BPM = 100; E8 = 60 / BPM / 2
SCALE = [50, 53, 55, 57, 60, 62, 65, 67, 69, 72]
PAT = [0, 4, 2, 5, 3, 6, 4, 2, 1, 4, 3, 7, 5, 4, 2, 0]
step = 0
while step * E8 < total - 0.3:
    k = step % 16; bar = step // 16
    if k not in (3, 11): pluck(step * E8, SCALE[(PAT[k] + (2 if bar % 2 else 0)) % len(SCALE)] + 12, 0.045 if k % 4 else 0.06)
    if k % 8 == 0: drum(step * E8, 0.16)
    if k % 8 == 5: drum(step * E8, 0.09)
    if k % 2 == 1: slap(step * E8, 0.025)
    step += 1
tt = np.arange(n) / SR
wind = cv2.GaussianBlur(rngm.normal(0, 1, (1, n)).astype(np.float32), (0, 0), sigmaX=18)[0]
wind = wind / (np.abs(wind).max() + 1e-6)
def env_between(a, b, ramp=0.5):
    return np.clip((tt - a) / ramp, 0, 1) * np.clip((b - tt) / ramp, 0, 1)
dry_ln, rain_ln = SC["dry"], SC["rains"]
music += (wind * (0.12 + 0.4 * env_between(dry_ln["_s"] + 1.0, dry_ln["_se"])) * (0.7 + 0.3 * np.sin(tt * 0.7))).astype(np.float32)
hiss = rngm.normal(0, 1, n).astype(np.float32); hiss = hiss - np.convolve(hiss, np.ones(4) / 4, mode="same")
music += (hiss * 0.06 * env_between(rain_ln["_s"] + 0.8, rain_ln["_se"] + 0.3)).astype(np.float32)
hook_hit(music, 0.3)
for i, ln in enumerate(LINES):
    s0 = ln["_s"]
    if i > 0: whoosh(music, s0, 0.14, 0.4)
    for j in range(6): tick(s0 + 0.02 + j * 0.06, 0.03)
    if ln["scene"]["type"] == "end":
        c = s0 + wt(ln, 2)
        for j, m_ in enumerate((62, 65, 69, 72, 74)): pluck(c + j * 0.07, m_ + 12, 0.05)
        drum(c, 0.2)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
_CW = {}
def cap_word(wd, size):
    k = (wd, size)
    if k not in _CW:
        f = font("A", size); tw = f.getlength(wd); pad = 18
        im = Image.new("L", (int(tw + 2 * pad), int(size * 1.5 + 2 * pad)), 0)
        ImageDraw.Draw(im).text((pad, pad + size * 0.75), wd, font=f, fill=255, anchor="lm")
        m = np.asarray(im).astype(np.float32) / 255
        o = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        o = cv2.GaussianBlur(o, (0, 0), 0.8)
        _CW[k] = (m, o, int(tw), pad)
    return _CW[k]

def blendm(img, x0, y0, col, a):
    h, w = a.shape; X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    aa = a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None]
    img[Y0:Y1, X0:X1] = img[Y0:Y1, X0:X1] * (1 - aa) + np.array(col, np.float32) * aa

def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 76
    def width(sz): return sum(cap_word(w_, sz)[2] for w_ in ws) + 24 * (len(ws) - 1)
    while width(size) > 960 and size > 46: size -= 4
    x = (W - width(size)) / 2
    for i, w_ in zip(g, ws):
        m, o, tw, pad = cap_word(w_, size); act = words[i][1] <= t < words[i][2]
        x0, y0 = int(x - pad), int(CAP_Y - m.shape[0] / 2)
        blendm(img, x0 + 4, y0 + 7, (0, 0, 0), cv2.GaussianBlur(o, (0, 0), 6) * 0.45)
        blendm(img, x0, y0, UMBER, o)
        blendm(img, x0, y0, LIME if act else (252, 244, 228), m)
        x += tw + 24

# ---------------- frame ----------------
MOTES = [(random.Random(i).uniform(0, W), random.Random(i + 50).uniform(200, 1500), random.Random(i + 9).uniform(0.4, 1.2)) for i in range(34)]
GUST = 0.4
_gn = fbm(60, QH, 64, [8, 3], [1, 0.5])
def frame_img(t, fi):
    ln = active_line(spec, t, lead=0.0) or LINES[0]; i = LINES.index(ln)
    lt = max(0.0, t - ln["_s"]) if i else t
    dur = ln["_se"] - ln["_s"]
    img = np.zeros((H, W, 3), np.float32)
    SCN[ln["scene"]["type"]](img, ln, lt, t, dur)
    z = 1 + 0.045 * ease(lt / max(dur, 0.1))
    if z > 1.001:
        M = cv2.getRotationMatrix2D((W / 2, H * 0.46), 0, z)
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    img *= LIGHT
    # overhang shadow along the top
    edge = SHADOW_EDGE + 18 * math.sin(t * 0.5) + 10 * np.sin(XX[0] / 300 + t * 0.4)
    shm = np.clip((edge[None, :] - YY) / 28, 0, 1)[..., None]
    img *= 1 - shm * (1 - np.array([0.5, 0.55, 0.72], np.float32))
    img *= VIG
    # dust motes in the sun
    for mx, my, sp in MOTES:
        x = (mx + 30 * math.sin(t * 0.6 * sp + my)) % W; y = (my - 18 * t * sp) % 1400 + 200
        r = 2 + int(2 * sp); a = 0.35 + 0.3 * math.sin(t * 3 * sp + mx)
        x0, y0 = int(x), int(y)
        img[y0 - r:y0 + r, x0 - r:x0 + r] = img[y0 - r:y0 + r, x0 - r:x0 + r] * (1 - a) + np.array((255, 244, 214), np.float32) * a
    # cut = a gust of blown sand sweeping across
    if i > 0 and lt < GUST:
        u = lt / GUST; bx = -350 + (W + 700) * eout(u)
        gq = np.exp(-(((qX - bx) + 120 * (_gn[:, :1] - 0.5) * 2) / 260) ** 2) * (0.55 + 0.45 * fbm(int(fi), QH, QW, [6, 2], [1, 0.5]))
        ga = cv2.resize(gq.astype(np.float32), (W, H))[..., None] * 0.92
        img = img * (1 - ga) + np.array(SANDC, np.float32) * (0.9 + 0.1 * GRAIN[..., None]) * ga
    img *= CAPBAND
    xt = 60
    for w_ in "SOUNDS FAKE · Nº 97".split():
        m, o, tw, pad = cap_word(w_, 30); blendm(img, xt - pad, 84 - m.shape[0] // 2, UMBER, o * 0.8); blendm(img, xt - pad, 84 - m.shape[0] // 2, PALE, m); xt += tw + 12
    # progress: a row of ochre finger dots
    y = 1868; x0, x1 = 70, W - 70; px = x0 + (x1 - x0) * t / total
    for xd in range(x0, x1 + 1, 22):
        if xd <= px: cv2.circle(img, (xd, y), 8, OCHRE, -1, cv2.LINE_AA)
        else: cv2.circle(img, (xd, y), 3, (110, 70, 50), -1, cv2.LINE_AA)
    cv2.circle(img, (int(px), y), 11, YOCH, -1, cv2.LINE_AA)
    caption(img, t)
    return img

_HOOK0 = {}
def frame(t, fi):
    img = frame_img(t, fi)
    if t > total - 0.4:
        if "h" not in _HOOK0: _HOOK0["h"] = frame_img(0.0, 0)
        a = ease((t - (total - 0.4)) / 0.4); img = img * (1 - a) + _HOOK0["h"] * a
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=26); print(f"done {total:.1f}s")
