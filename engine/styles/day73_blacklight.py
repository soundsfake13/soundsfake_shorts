"""Day 73 — BLACKLIGHT-VELVET style (platypuses glow under UV light).
A 1970s flocked black-velvet blacklight poster that is lit two ways:
- every element is painted with TWO inks: its 'room-light' colour (what the poster looks like with the lamp off:
  muted cream / brown / grey on near-black velvet) and its 'UV' colour (day-glo cyan-green, magenta, UV-yellow,
  pink, optical-brightener blue-white). A per-pixel UV field U(x, y) blends the two renders, so the same frame can
  be half room light, half blacklight (the UV-torch beam scene sweeps the glow across a plain brown platypus);
- black velvet nap (fbm + fine fibre noise) that turns deep violet under UV, flock texture inside every ink,
  drifting fluorescent lint specks, soft bloom on everything that glows;
- a blacklight TUBE fixture across the top of the poster; scene cuts are tube FLICKERS (the glow stutters off/on,
  briefly revealing the pale room-light paint underneath), with a fluorescent 'zap' on the soundtrack;
- fonts: Bowlby One (fat flocked headlines), Righteous (labels, captions);
- ending: 'FAKE' is painted in ordinary cream paint, 'TRUE' in INVISIBLE UV ink; a pull-chain switch clicks the
  tube on, FAKE goes dark and TRUE blazes yellow.
Music: original slow 70s lounge-funk bed (filtered saw bass, tremolo electric-piano 9th chords, hats, finger snaps).
Usage: python3 engine/styles/day73_blacklight.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

_F = {}
def F(kind, s):
    k = (kind, int(s))
    if k not in _F:
        name = {"b": "BowlbyOne-Regular.ttf", "r": "Righteous.ttf"}[kind]
        _F[k] = ImageFont.truetype(f"{FONTS}/{name}", int(s))
    return _F[k]

C = lambda *v: np.array(v, np.float32)
# ink pairs: (room colour, uv colour)
CREAM = ((222, 212, 188), (120, 255, 236))
FUR = ((132, 92, 58), (70, 255, 205))
BILL = ((58, 52, 54), (52, 30, 92))
EYE = ((12, 10, 12), (8, 4, 14))
SHINE = ((230, 230, 230), (230, 240, 255))
YEL = ((214, 200, 150), (255, 244, 60))
MAG = ((196, 150, 170), (255, 46, 190))
PINK = ((150, 128, 124), (255, 120, 215))
BLUE = ((170, 176, 196), (120, 160, 255))
TAG = ((214, 206, 182), (205, 222, 255))      # museum tag paper: optical brighteners glow
TAGINK = ((40, 34, 30), (30, 18, 60))
WOOD = ((92, 60, 36), (44, 22, 58))
WOOD2 = ((66, 42, 26), (30, 14, 42))
BRASS = ((178, 140, 70), (120, 80, 110))
FAKEP = ((232, 220, 192), (54, 34, 84))       # ordinary paint: bright in room light, dull under UV
INVIS = (None, (255, 244, 60))                # invisible UV ink (transparent in room light)
INVISC = (None, (80, 255, 220))
INVISM = (None, (255, 60, 200))
TAGTXT = ((40, 34, 30), (34, 20, 64))
WATER = ((54, 58, 76), (70, 110, 255))

def fbm(h, w, seed, octaves=4, base=32):
    r = np.random.default_rng(seed); out = np.zeros((h, w), np.float32); amp = 1.0
    for o in range(octaves):
        s = max(2, base >> o)
        n = r.normal(0, 1, (h // s + 2, w // s + 2)).astype(np.float32)
        out += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) * amp; amp *= 0.5
    return out / 1.6

# ---------- static textures ----------
def make_velvet():
    n1 = fbm(H, W, 1, 4, 160); n2 = fbm(H, W, 2, 2, 6)
    fib = np.random.default_rng(3).normal(0, 1, (H, W)).astype(np.float32)
    fib = cv2.GaussianBlur(fib, (0, 0), 0.8)
    nap = 1 + 0.10 * n1 + 0.05 * n2 + 0.06 * fib
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vig = 1 - 0.55 * ((((xx - W / 2) / W) ** 2 * 1.6 + ((yy - H * 0.45) / H) ** 2 * 1.4))
    room = C(30, 27, 30) * (nap * vig)[..., None]
    room *= (0.75 + 0.45 * np.exp(-((yy - 200) / 1300) ** 2))[..., None]   # warm ceiling light falloff
    uv = C(34, 10, 64) * (nap * vig)[..., None] * (0.7 + 0.5 * np.exp(-((yy - 120) / 900) ** 2))[..., None]
    return room.astype(np.float32), uv.astype(np.float32)
VEL_ROOM, VEL_UV = make_velvet()

def make_flock():
    t = 1 - 0.16 * np.clip(fbm(H, W, 11, 2, 5), -1.5, 1.5) * 0.6 - 0.08 * np.clip(fbm(H, W, 12, 3, 60), -1.5, 1.5)
    return t.astype(np.float32)
FLOCK = make_flock()

def make_fur():
    r = np.random.default_rng(21); f = np.zeros((H, W), np.float32)
    for _ in range(26000):
        x, y = r.uniform(0, W), r.uniform(0, H); a = r.normal(0.15, 0.35); L = r.uniform(8, 22)
        cv2.line(f, (int(x), int(y)), (int(x + math.cos(a) * L), int(y + math.sin(a) * L)), float(r.choice([-1, 1]) * r.uniform(0.4, 1)), 1, cv2.LINE_AA)
    f = cv2.GaussianBlur(f, (0, 0), 0.7)
    return np.clip(1 + 0.28 * f, 0.6, 1.3).astype(np.float32)
FURTEX = make_fur()
TEX = {None: FLOCK, "fur": FURTEX * FLOCK}

LINT = [(np.random.default_rng(5).uniform(0, W, 70)), (np.random.default_rng(6).uniform(0, H, 70)),
        np.random.default_rng(7).uniform(1.2, 3.2, 70), np.random.default_rng(8).uniform(0, 6.3, 70)]

# ---------- canvas: masks keyed by ink pair ----------
class Canvas:
    def __init__(self):
        self.order = []; self.np = {}; self.pil = {}
    def m(self, ink, tex=None):
        k = (ink, tex)
        if k not in self.np: self.np[k] = np.zeros((H, W), np.float32); self.order.append(k)
        return self.np[k]
    def d(self, ink):
        self.m(ink)
        k = (ink, None)
        if k not in self.pil: self.pil[k] = Image.new("L", (W, H), 0)
        return ImageDraw.Draw(self.pil[k])
    def text(self, s, kind, size, y, ink, x=None, maxw=W - 110, anchor="center", alpha=1.0, dy=0):
        f = F(kind, size)
        while f.getlength(s) > maxw and size > 30: size -= 3; f = F(kind, size)
        w = f.getlength(s)
        x0 = (W - w) / 2 if x is None else (x - w / 2 if anchor == "center" else x)
        self.d(ink).text((x0, y + dy - size * 0.1), s, font=f, fill=int(255 * max(0, min(1, alpha))))
        return y + size, size
    def compose(self, U):
        room = VEL_ROOM.copy(); uv = VEL_UV.copy()
        for k in self.order:
            (rc, uc), tex = k
            a = self.np[k]
            if k in self.pil: a = np.maximum(a, np.asarray(self.pil[k], np.float32) / 255)
            if a.max() <= 0: continue
            T = TEX[tex][..., None]; al = np.clip(a, 0, 1)[..., None]
            if rc is not None: room = room * (1 - al) + C(*rc) * T * al
            if uc is not None: uv = uv * (1 - al) + C(*uc) * T * al
        return room, uv

def blend(room, uv, U, tube=1.0):
    if np.isscalar(U):
        out = room * (1 - U) + uv * U; g = uv * U
    else:
        Ua = U[..., None]; out = room * (1 - Ua) + uv * Ua; g = uv * Ua
    small = cv2.resize(np.clip(g - 40, 0, 255), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    bl = cv2.GaussianBlur(small, (0, 0), 3) * 0.55 + cv2.GaussianBlur(small, (0, 0), 12) * 0.5
    out = out + cv2.resize(bl, (W, H), interpolation=cv2.INTER_LINEAR)
    return out

# ---------- drawing pieces ----------
def platypus(c, cx, cy, s, t=0.0, flip=False, a=1.0, swim=True):
    """side-view platypus built from soft shapes; fur ink + bill/feet ink + eye."""
    sg = -1 if flip else 1
    bob = math.sin(t * 3.1) * 0.03 if swim else 0.0
    def P(x, y): return (int(cx + sg * x * s), int(cy + (y + bob) * s))
    def A(ax, ay): return (max(1, int(ax * s)), max(1, int(ay * s)))
    fur = c.m(FUR, "fur"); bill = c.m(BILL); paddle = math.sin(t * 6.0) * 0.06 if swim else 0
    # feet behind body
    for fx, ph in ((-0.5, 0), (0.52, 1.7)):
        cv2.line(bill, P(fx, 0.25), P(fx - 0.08 * sg * 0 + paddle * math.cos(ph), 0.45), a, max(2, int(0.1 * s)), cv2.LINE_AA)
        cv2.ellipse(bill, P(fx - 0.06 + paddle * math.cos(ph), 0.47), A(0.17, 0.07), sg * -8, 0, 360, a, -1, cv2.LINE_AA)
    cv2.ellipse(fur, P(1.12, 0.05 + 0.03 * math.sin(t * 2)), A(0.52, 0.19), sg * -4, 0, 360, a, -1, cv2.LINE_AA)   # tail
    cv2.ellipse(fur, P(0.0, 0.0), A(1.0, 0.42), 0, 0, 360, a, -1, cv2.LINE_AA)                                    # body
    cv2.ellipse(fur, P(-0.82, -0.05), A(0.38, 0.29), 0, 0, 360, a, -1, cv2.LINE_AA)                               # head
    cv2.ellipse(bill, P(-1.40, 0.01), A(0.42, 0.135), sg * 4, 0, 360, a, -1, cv2.LINE_AA)                         # bill
    cv2.ellipse(bill, P(-1.13, 0.0), A(0.10, 0.2), 0, 0, 360, a, -1, cv2.LINE_AA)                                  # bill shield
    hi = c.m(((150, 106, 70), (170, 255, 230)), "fur")                                                             # back highlight
    tmp = np.zeros_like(hi); cv2.ellipse(tmp, P(-0.05, -0.12), A(0.8, 0.22), 0, 180, 360, a * 0.5, -1, cv2.LINE_AA)
    np.maximum(hi, cv2.GaussianBlur(tmp, (0, 0), max(2, 0.07 * s)), out=hi)
    cv2.circle(c.m(EYE), P(-0.92, -0.13), max(2, int(0.05 * s)), a, -1, cv2.LINE_AA)
    cv2.circle(c.m(SHINE), P(-0.935, -0.145), max(1, int(0.016 * s)), a, -1, cv2.LINE_AA)
    cv2.circle(c.m(BILL), P(-1.62, -0.03), max(1, int(0.018 * s)), a, -1, cv2.LINE_AA)                             # nostril

def squirrel(c, cx, cy, s, a=1.0, ink=PINK):
    """flying-squirrel study skin seen from above, lying left-right (head to the left)."""
    m = c.m(ink, "fur")
    def P(x, y): return (int(cx + x * s), int(cy + y * s))
    # gliding membrane: soft concave-edged sheet between wrists and ankles
    pts = []
    corners = [(-0.38, -0.46), (0.42, -0.40), (0.42, 0.40), (-0.38, 0.46)]
    for j in range(4):
        (x0, y0), (x1, y1) = corners[j], corners[(j + 1) % 4]
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        for q in range(9):
            u = q / 8; sag = 0.10 * math.sin(math.pi * u)
            px, py = x0 + (x1 - x0) * u, y0 + (y1 - y0) * u
            pts.append(P(px - sag * mx / max(1e-3, math.hypot(mx, my)), py - sag * my / max(1e-3, math.hypot(mx, my))))
    cv2.fillPoly(m, [np.array(pts, np.int32)], a * 0.85, cv2.LINE_AA)
    cv2.ellipse(m, P(0.02, 0), (int(0.5 * s), int(0.2 * s)), 0, 0, 360, a, -1, cv2.LINE_AA)
    cv2.circle(m, P(-0.56, 0), int(0.16 * s), a, -1, cv2.LINE_AA)
    for ex in (-0.07, 0.07): cv2.circle(m, P(-0.6, ex * 1.6), int(0.06 * s), a, -1, cv2.LINE_AA)  # ears
    for (x, y) in corners: cv2.circle(m, P(x * 1.05, y * 1.05), int(0.05 * s), a, -1, cv2.LINE_AA)  # paws
    tail = []   # flat, feathery tail: smooth taper widening toward the tip
    for q in range(21):
        u = q / 20; tail.append(P(0.45 + 0.75 * u, -(0.15 * math.sqrt(max(0.0, 1 - ((u - 0.5) / 0.505) ** 2)) + 0.05 * (1 - u))))
    for q in range(20, -1, -1):
        u = q / 20; tail.append(P(0.45 + 0.75 * u, (0.15 * math.sqrt(max(0.0, 1 - ((u - 0.5) / 0.505) ** 2)) + 0.05 * (1 - u))))
    cv2.fillPoly(m, [np.array(tail, np.int32)], a, cv2.LINE_AA)
    cv2.circle(c.m(EYE), P(-0.74, -0.08), max(2, int(0.035 * s)), a, -1, cv2.LINE_AA)
    cv2.circle(c.m(EYE), P(-0.74, 0.08), max(2, int(0.035 * s)), a, -1, cv2.LINE_AA)

def tag(c, x, y, label, a=1.0, rot=0):
    cv2.line(c.m(TAGINK), (int(x - 70), int(y - 40)), (int(x - 10), int(y - 4)), a * 0.8, 2, cv2.LINE_AA)
    cv2.rectangle(c.m(TAG), (int(x - 10), int(y - 30)), (int(x + 190), int(y + 34)), a, -1)
    c.text(label, "r", 38, y - 18, TAGTXT, x=x + 90, alpha=a)

def drawer(c, top=300, bot=1440):
    """museum specimen drawer from above: wood frame, pale liner."""
    x0, x1 = 70, W - 70
    cv2.rectangle(c.m(WOOD), (x0, top), (x1, bot), 1.0, -1)
    cv2.rectangle(c.m(((40, 36, 40), (22, 8, 40))), (x0 + 40, top + 40), (x1 - 40, bot - 40), 1.0, -1)
    w2 = c.m(WOOD2)
    for k in range(5):
        cv2.line(w2, (x0 + 8, top + 8 + k * 6), (x1 - 8, top + 8 + k * 6), 0.4, 1, cv2.LINE_AA)
    cv2.rectangle(w2, (x0 + 40, top + 40), (x1 - 40, bot - 40), 1.0, 6)

def tube(c, on):
    """blacklight tube fixture across the top."""
    cv2.rectangle(c.m(((52, 50, 54), (40, 26, 60))), (110, 36), (W - 110, 104), 1.0, -1)
    cv2.rectangle(c.m(((80, 78, 84), (70, 50, 96))), (110, 36), (W - 110, 44), 1.0, -1)
    lit = ((150, 146, 150), (220, 170, 255)) if on else ((150, 146, 150), (90, 60, 120))
    cv2.rectangle(c.m(lit), (140, 62), (W - 140, 86), 1.0, -1)
    for x in (128, W - 140):
        cv2.rectangle(c.m(((110, 108, 112), (80, 60, 100))), (x, 56), (x + 12, 92), 1.0, -1)

def lint(c, t):
    m = c.m(((60, 56, 60), (200, 230, 255)))
    xs, ys, rs, ph = LINT
    for x, y, r, p in zip(xs, ys, rs, ph):
        yy = (y - t * 14 * r) % H; xx = x + 14 * math.sin(t * 0.8 + p)
        cv2.circle(m, (int(xx), int(yy)), int(r), 0.5 + 0.4 * math.sin(t * 2 + p), -1, cv2.LINE_AA)

def headline(c, lines, y, lt, stag=0.0, gap=6):
    for i, (s, kind, size, ink) in enumerate(lines):
        a = 1.0 if stag == 0 else ease((lt - i * stag) / 0.18)
        sz = int(size * (1 + 0.25 * (1 - a)))
        y2, _ = c.text(s, kind, sz, y, ink, alpha=a)
        y = y + size + gap
    return y

def qmark(c, cx, cy, size, ink, a=1.0, rot=0.0):
    c.text("?", "b", size, cy - size // 2, ink, x=cx, alpha=a)

# ---------- scenes: draw into canvas, return U (scalar or field) and tube state ----------
def hook(c, lt, dur):
    tube(c, True)
    headline(c, [("PLATYPUSES", "b", 118, CREAM), ("GLOW", "b", 300, YEL), ("UNDER UV LIGHT", "b", 96, MAG)], 190, lt, 0, 16)
    platypus(c, W // 2 + 30, 1110, 275, lt + 1.0)
    return 1.0, True

def tease(c, lt, dur):
    tube(c, True)
    headline(c, [("HOW WE", "b", 130, CREAM), ("FOUND OUT", "b", 130, CREAM), ("IS EVEN", "b", 120, MAG),
                 ("STRANGER", "b", 160, YEL)], 160, lt, 0.12)
    # museum drawer front, half open, light leaking out
    x0, x1, y0 = 170, W - 170, 1080
    u = eout(lt / max(0.6, dur * 0.8)); op = int(40 + 120 * u)
    leak = c.m(((40, 36, 40), (60, 255, 210)))
    for k in range(10):
        yk = y0 - 6 - k * 12
        cv2.rectangle(leak, (x0 + 30 + k * 6, yk), (x1 - 30 - k * 6, yk + 10), (1 - k / 10) * 0.75 * u, -1)
    cv2.rectangle(c.m(WOOD2), (x0 - 20, y0 - 8), (x1 + 20, y0 + op - 8), 1.0, -1)
    cv2.rectangle(c.m(WOOD), (x0 - 40, y0 + op - 10), (x1 + 40, y0 + op + 260), 1.0, -1)
    cv2.rectangle(c.m(WOOD2), (x0 - 40, y0 + op - 10), (x1 + 40, y0 + op + 260), 1.0, 6)
    cv2.rectangle(c.m(TAG), (W // 2 - 190, y0 + op + 40), (W // 2 + 190, y0 + op + 120), 1.0, -1)
    c.text("MONOTREMES", "r", 50, y0 + op + 52, TAGINK)
    cv2.rectangle(c.m(BRASS), (W // 2 - 110, y0 + op + 170), (W // 2 + 110, y0 + op + 200), 1.0, -1)
    for hx in (W // 2 - 120, W // 2 + 120): cv2.circle(c.m(BRASS), (hx, y0 + op + 185), 22, 1.0, -1, cv2.LINE_AA)
    return 1.0, True

def normal(c, lt, dur):
    tube(c, False)
    headline(c, [("NORMAL LIGHT", "b", 112, CREAM), ("PLAIN BROWN", "b", 132, YEL)], 200, lt, 0.15)
    platypus(c, W // 2 + 20, 1050, 240, lt)
    return 0.0, False

def beam(c, lt, dur):
    tube(c, False)
    headline(c, [("UNDER UV", "b", 124, CREAM), ("BLUE-GREEN", "b", 150, YEL)], 200, lt)
    platypus(c, W // 2 + 20, 1050, 240, lt + 2)
    u = ease(lt / max(0.8, dur * 0.55))
    bx = -220 + (W // 2 + 240) * u; by = 1050 + 60 * math.sin(lt * 3)
    R = 300 + 1500 * ease((lt - dur * 0.55) / max(0.4, dur * 0.4))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt((xx - bx) ** 2 + (yy - by) ** 2)
    U = np.clip((R - d) / 60, 0, 1).astype(np.float32)
    # beam rim (violet halo)
    rim = c.m(((60, 50, 70), (150, 80, 255)))
    if R < 1400: cv2.circle(rim, (int(bx), int(by)), int(R), 0.35, 10, cv2.LINE_AA)
    return U, False

def drawer_sc(c, lt, dur):
    tube(c, True); drawer(c, 330, 1460)
    sw = ease((lt - dur * 0.58) / 0.2)
    if sw < 1:
        c.text("FLYING SQUIRRELS", "b", 84, 140, PINK, alpha=1 - sw)
        c.text("GLOW PINK", "r", 72, 236, CREAM, alpha=1 - sw)
    if sw > 0:
        c.text("NEXT DRAWER:", "r", 64, 140, CREAM, alpha=sw, dy=int((1 - sw) * 20))
        c.text("MONOTREMES", "b", 104, 210, YEL, alpha=sw, dy=int((1 - sw) * 20))
    for i in range(3):
        a = ease((lt - 0.15 - i * 0.35) / 0.25)
        if a <= 0: continue
        y = 520 + i * 320
        squirrel(c, 400, y, 230, a)
        tag(c, 740, y + 70, f"No. {1971 + i * 13}", a)
    # handheld UV torch spot sweeping down the rows; drawer dims outside it
    u = (lt * 0.55) % 1.0
    sx, sy = 420 + 160 * math.sin(lt * 2.2), 430 + 820 * ease(u)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    spot = np.clip((280 - np.sqrt((xx - sx) ** 2 + (yy - sy) ** 2)) / 120, 0, 1)
    cv2.circle(c.m(((60, 50, 70), (150, 80, 255))), (int(sx), int(sy)), 300, 0.25, 8, cv2.LINE_AA)
    U = np.maximum(0.55 + 0.45 * spot, np.clip((420 - yy) / 160, 0, 1)).astype(np.float32)
    return U, True

def pair(c, lt, dur):
    tube(c, True); drawer(c, 330, 1460)
    headline(c, [("ALL LIT UP", "b", 140, YEL)], 140, lt)
    for i, (lab, y) in enumerate((("MALE", 640), ("FEMALE", 1080))):
        a = ease((lt - 0.1 - i * 0.5) / 0.25)
        if a <= 0: continue
        platypus(c, 470, y, 170, 0, a=a, swim=False)
        tag(c, 760, y + 140, lab, a)
    return 1.0, True

def mystery(c, lt, dur):
    tube(c, True)
    u = ease(lt / 0.25)
    c.text("WHY?", "b", int(260 * (1.3 - 0.3 * u)), 170, MAG, alpha=u)
    c.text("STILL A MYSTERY", "b", 92, 480, CREAM)
    # night river: wavy UV lines, crescent moon
    wm = c.m(WATER)
    for k in range(7):
        yy = 1170 + k * 44
        pts = [(x, yy + 12 * math.sin(x / 80 + lt * 2.4 + k * 0.9)) for x in range(60, W - 60, 10)]
        cv2.polylines(wm, [np.array(pts, np.int32)], False, 0.95 - k * 0.1, 6 - k // 2, cv2.LINE_AA)
    mo = c.m(YEL); cv2.circle(mo, (860, 720), 70, 1.0, -1, cv2.LINE_AA)
    cv2.circle(mo, (895, 700), 66, 0.0, -1, cv2.LINE_AA)
    platypus(c, W // 2 - 40 + int(30 * math.sin(lt)), 1080, 180, lt * 1.3)
    for j, (qx, qy, qs) in enumerate(((200, 780, 210), (340, 690, 140), (700, 660, 120))):
        qa = ease((lt - 0.3 - j * 0.25) / 0.2)
        if qa > 0: qmark(c, qx, qy + int(10 * math.sin(lt * 3 + j)), qs, INVISC, qa)
    return 1.0, True

def end(c, lt, dur, ca=0.5):
    on = lt >= ca
    tube(c, on)
    c.text("SOUNDS FAKE?", "b", 116, 190, CREAM)
    # sign board: FAKE in ordinary paint, TRUE in invisible UV ink on top of it
    cv2.rectangle(c.m(((44, 40, 46), (30, 12, 54))), (130, 380), (W - 130, 760), 1.0, -1)
    cv2.rectangle(c.m(CREAM), (130, 380), (W - 130, 760), 1.0, 6)
    c.text("FAKE", "b", 250, 430, FAKEP)
    c.text("TRUE", "b", 250, 430, INVIS)
    # pull-chain switch on the right
    pull = 40 * math.exp(-max(0.0, lt - ca) * 8) if on else 0
    chain = c.m(BRASS)
    for k in range(3):
        cv2.circle(chain, (W - 160, int(104 + k * 14 + pull * k / 3)), 5, 1.0, 2, cv2.LINE_AA)
    cv2.circle(chain, (W - 160, int(104 + 3 * 14 + pull + 10)), 13, 1.0, -1, cv2.LINE_AA)
    c.text("IT'S TRUE.", "b", 150, 860, INVISM)
    c.text("FOLLOW FOR MORE", "b", 84, 1060, INVISC)
    platypus(c, W // 2 + 20, 1330, 150, lt)
    if not on: return 0.0, False
    return 1.0, True

SCENES = {"hook": hook, "tease": tease, "normal": normal, "beam": beam, "drawer": drawer_sc, "pair": pair,
          "mystery": mystery, "end": end}

# ---------- narration ----------
voice, words, total = narrate(spec, lead=0.08)
LINES = spec["lines"]

def scene_img(i, lt, t):
    ln = LINES[i]; dur = ln["_se"] - ln["_s"]
    c = Canvas(); sc = ln["scene"]
    if sc["type"] == "end": U, on = end(c, lt, dur, sc.get("click_at", 0.5))
    else: U, on = SCENES[sc["type"]](c, lt, dur)
    lint(c, t)
    return c, U, on

FLICK = [0.15, 1.0, 0.05, 0.9, 0.3, 1.0]   # tube stutter on cuts (per frame)
def frame_rgb(t):
    ln = active_line(spec, t) or LINES[0]; i = LINES.index(ln)
    lt = max(0.0, t - ln["_s"])
    if t > total - 0.35:      # loop back to the opening frame through a flicker
        i, lt = 0, 0.0
        k = int((t - (total - 0.35)) * FPS)
        c, U, on = scene_img(0, 0.0, t); room, uv = c.compose(U)
        return blend(room, uv, U * FLICK[min(k, len(FLICK) - 1)])
    c, U, on = scene_img(i, lt, t)
    room, uv = c.compose(U)
    if i > 0 and on and LINES[i]["scene"]["type"] != "end":
        k = int(lt * FPS)
        if k < len(FLICK):
            U = U * FLICK[k]
    if LINES[i]["scene"]["type"] == "end":
        ca = LINES[i]["scene"].get("click_at", 0.5); k = int((lt - ca) * FPS)
        if 0 <= k < len(FLICK): U = U * FLICK[k]
    if LINES[i]["scene"]["type"] == "normal":   # tube switches OFF with a stutter
        k = int(lt * FPS); seq = [1.0, 0.2, 0.8, 0.0]
        if k < len(seq): U = seq[k]
    return blend(room, uv, U)

# ---------- captions + progress ----------
groups = caption_groups(words, 3)
CAP_Y = 1590
def caption(d, t):
    gi, g = group_at(groups, words, t)
    if g is None: return
    ws = [words[i][0] for i in g]; size = 74; f = F("r", size)
    while f.getlength(" ".join(ws)) > W - 200 and size > 40: size -= 4; f = F("r", size)
    gap = f.getlength(" ") + 6
    tw_ = sum(f.getlength(w) for w in ws) + gap * (len(ws) - 1); x = (W - tw_) / 2; y = CAP_Y
    d.rounded_rectangle([x - 38, y - 22, x + tw_ + 38, y + size + 24], radius=30, fill=(8, 4, 14, 235),
                        outline=(80, 255, 220, 255), width=5)
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2]; wl = f.getlength(w)
        if on: d.rounded_rectangle([x - 8, y - 4, x + wl + 8, y + size + 8], radius=12, fill=(255, 240, 60, 255))
        d.text((x, y - size * 0.08), w, font=f, fill=(10, 6, 20) if on else (255, 255, 255)); x += wl + gap

def frame(t, fi):
    rgb = frame_rgb(t)
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).convert("RGBA")
    O = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(O)
    caption(d, t)
    d.rectangle([30, H - 18, W - 30, H - 8], fill=(60, 30, 90, 160))
    pw = int((W - 60) * t / total)
    if pw > 1: d.rectangle([30, H - 18, 30 + pw, H - 8], fill=(255, 46, 190, 255))
    im.alpha_composite(O)
    return im.convert("RGB").tobytes()

# ---------- music: 70s lounge-funk bed ----------
n = len(voice); music = np.zeros(n, np.float32); rng = np.random.default_rng(73)
BPM = 98; BEAT = 60 / BPM
def saw_bass(f, dur):
    tt = np.arange(int(dur * SR)) / SR
    s = 2 * ((tt * f) % 1) - 1
    s = np.convolve(s, np.ones(18) / 18, mode="same")          # crude low-pass
    return (s * np.exp(-tt * 3.5) * (1 - np.exp(-tt * 200))).astype(np.float32)
def epiano(freqs, dur):
    tt = np.arange(int(dur * SR)) / SR; s = np.zeros_like(tt)
    for f in freqs:
        s += np.sin(2 * np.pi * f * tt + 0.6 * np.sin(2 * np.pi * f * 2 * tt) * np.exp(-tt * 6)) * np.exp(-tt * 1.6)
    s *= 1 + 0.25 * np.sin(2 * np.pi * 5.5 * tt)
    return (s / len(freqs)).astype(np.float32)
def hat(at, g):
    nn = int(0.05 * SR); x = rng.normal(0, 1, nn); x = x - np.convolve(x, np.ones(4) / 4, "same")
    place(music, at, (x * np.exp(-np.arange(nn) / SR * 70)).astype(np.float32), g)
def snap(at, g):
    nn = int(0.12 * SR); tt = np.arange(nn) / SR
    x = rng.normal(0, 1, nn) * np.exp(-tt * 45) + np.sin(2 * np.pi * 1800 * tt) * np.exp(-tt * 60) * 0.5
    place(music, at, x.astype(np.float32), g)
def zap(at, g=0.12):
    nn = int(0.22 * SR); tt = np.arange(nn) / SR
    buzz = np.sign(np.sin(2 * np.pi * 120 * tt)) * 0.5 + rng.normal(0, 1, nn) * 0.3
    gate = (np.sin(2 * np.pi * 28 * tt) > -0.2).astype(np.float32)
    place(music, at, (buzz * gate * np.exp(-tt * 9)).astype(np.float32), g)
CH = [[164.81, 196.0, 246.94, 293.66, 369.99], [220.0, 261.63, 329.63, 392.0, 493.88]]  # Em9, Am9
BASS = [[82.41, 0, 98.0, 110.0, 0, 123.47, 110.0, 98.0], [110.0, 0, 130.81, 146.83, 0, 164.81, 146.83, 130.81]]
k = 0; tt = 0.0
while tt < total:
    bar, st = divmod(k, 8); ch = bar % 2
    if st == 0: place(music, tt, epiano(CH[ch], BEAT * 3.8), 0.10)
    if st == 5: place(music, tt, epiano(CH[ch][1:4], BEAT * 1.4), 0.05)
    f = BASS[ch][st]
    if f: place(music, tt, saw_bass(f, BEAT * 0.48), 0.16)
    hat(tt, 0.03 if st % 2 == 0 else 0.016)
    if st in (2, 6): snap(tt, 0.05)
    tt += BEAT / 2; k += 1
hook_hit(music, 0.32); zap(0.0, 0.10)
for i, ln in enumerate(LINES):
    s0 = ln["_s"]
    if i > 0: whoosh(music, s0 - 0.04, 0.07, 0.3); zap(s0, 0.09)
    if ln["scene"]["type"] == "end":
        c0 = s0 + ln["scene"].get("click_at", 0.5)
        nn = int(0.03 * SR); place(music, c0 - 0.02, rng.normal(0, 1, nn).astype(np.float32) * np.exp(-np.arange(nn) / SR * 200), 0.25)
        zap(c0, 0.14)
        for j, fq in enumerate((659.25, 783.99, 987.77, 1318.5)): place(music, c0 + 0.12 + j * 0.07, tone(fq, 1.2, 3.0), 0.07)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.45)

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in LINES))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
