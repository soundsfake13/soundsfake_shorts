"""Day 61 — SHADOWBOX style (elephants can't jump).
A backlit, laser-cut paper shadow box at sunset:
- every element is a flat sheet of coloured card with crisp anti-aliased laser-cut edges, a fine paper-fibre
  texture, a soft drop shadow onto the sheets behind it, and a warm rim of sunset light along its top edges;
- the sky is a stack of concentric paper rings around a low sun (violet -> magenta -> coral -> gold), each ring
  casting its own shadow; far hills, the savanna plain and the front grass are persistent sheets that drift in
  parallax by depth, while each scene's content sheets rise into the box from below (back sheet first) and the
  previous scene's sheets drop out;
- details are CUT through the card (ear outline, eye, tusk, dial ticks, switch slot) so the light behind shows
  through, as in real laser-cut work;
- palette: night violet, magenta, coral, berry, plum, near-black aubergine; cream card for type, sun-gold accents;
- type: Bowlby One headlines cut from cream card (with shadows), Lexend tags and captions on cream tags;
- ending: a cream plaque with a cut slot; a plum knob slides FAKE -> TRUE and TRUE turns gold.
Music: original kalimba/marimba groove in D (inharmonic plucks), shaker, soft log-drum bass; paper slides on
cuts and elephant footfall thumps in the run scene.
Usage: python3 engine/styles/day61_shadowbox.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

CREAM = (255, 241, 216); GOLD = (255, 194, 74); PLUM = (74, 28, 60); PLUM2 = (52, 19, 44)
BERRY = (146, 54, 70); CORAL = (204, 92, 86); FRONT = (34, 13, 34); RUST = (176, 74, 62)
RIM = np.array((255, 196, 130), np.float32)
HEAD = "BowlbyOne-Regular.ttf"; LEX = "Lexend[wght].ttf"

_F = {}
def F(name, s, wght=None):
    k = (name, int(s), wght)
    if k not in _F:
        f = ImageFont.truetype(f"{FONTS}/{name}", int(s))
        if wght is not None:
            try: f.set_variation_by_axes([wght])
            except Exception: pass
        _F[k] = f
    return _F[k]

_TM = {}
def tmask(s, font, size, wght=None):
    k = (s, font, int(size), wght)
    if k in _TM: return _TM[k]
    f = F(font, size, wght); tw = f.getlength(s); asc, desc = f.getmetrics()
    im = Image.new("L", (int(tw) + 60, asc + desc + 60), 0); ImageDraw.Draw(im).text((30, 30), s, font=f, fill=255)
    m = np.asarray(im)
    ys = np.where(m.max(1) > 5)[0]; xs = np.where(m.max(0) > 5)[0]
    m = m[ys[0]: ys[-1] + 1, xs[0]: xs[-1] + 1].copy()
    _TM[k] = m; return m

def stamp(dst, m, x0, y0, mode="max"):
    h, w = m.shape; x0, y0 = int(round(x0)), int(round(y0))
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if xa >= xb or ya >= yb: return
    src = m[ya - y0: yb - y0, xa - x0: xb - x0]
    if mode == "max": np.maximum(dst[ya:yb, xa:xb], src, out=dst[ya:yb, xa:xb])
    else: dst[ya:yb, xa:xb] = np.minimum(dst[ya:yb, xa:xb], 255 - src)

def fbm(h, w, seed, oct_=5, base=4):
    r = np.random.default_rng(seed); acc = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    for o in range(oct_):
        gh = max(2, int(base * 2 ** o)); gw = max(2, int(base * 2 ** o * w / h))
        acc += amp * cv2.resize(r.normal(0, 1, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp; amp *= 0.55
    return acc / tot

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)

# ---------- paper texture ----------
def paper_tex(seed):
    r = np.random.default_rng(seed)
    n = cv2.GaussianBlur(r.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.2)
    fib = cv2.blur(r.normal(0, 1, (H, W)).astype(np.float32), (15, 3))
    low = fbm(H // 4, W // 4, seed + 7, 4, 3); low = cv2.resize(low, (W, H))
    return (1 + 0.025 * n / (n.std() + 1e-6) + 0.02 * fib / (fib.std() + 1e-6) + 0.03 * low).astype(np.float32)
TEX = [paper_tex(31), paper_tex(32), paper_tex(33)]

# ---------- drawing helpers into uint8 masks (sub-pixel, AA) ----------
S4 = 16
def P(pts): return np.round(np.asarray(pts, np.float64) * S4).astype(np.int32)
def poly(m, pts, v=255): cv2.fillPoly(m, [P(pts)], v, cv2.LINE_AA, shift=4)
def ell(m, c, ax, ang=0, v=255, a0=0, a1=360, th=-1):
    cv2.ellipse(m, (int(round(c[0] * S4)), int(round(c[1] * S4))), (max(1, int(ax[0] * S4)), max(1, int(ax[1] * S4))),
                ang, a0, a1, v, th if th < 0 else max(1, int(th)), cv2.LINE_AA, shift=4)
def circ(m, c, r, v=255, th=-1):
    cv2.circle(m, (int(round(c[0] * S4)), int(round(c[1] * S4))), max(1, int(r * S4)), v,
               th if th < 0 else max(1, int(th)), cv2.LINE_AA, shift=4)
def line(m, a, b, th, v=255):
    cv2.line(m, (int(round(a[0] * S4)), int(round(a[1] * S4))), (int(round(b[0] * S4)), int(round(b[1] * S4))),
             v, max(1, int(round(th))), cv2.LINE_AA, shift=4)
def pline(m, pts, th, v=255, closed=False):
    cv2.polylines(m, [P(pts)], closed, v, max(1, int(round(th))), cv2.LINE_AA, shift=4)
def tube(m, pts, r0, r1, v=255):
    """Thick tapered stroke (circles + quads along a path)."""
    pts = np.asarray(pts, np.float32); n = len(pts)
    rs = np.linspace(r0, r1, n)
    for i in range(n - 1):
        a, b = pts[i], pts[i + 1]; d = b - a; L = np.linalg.norm(d) + 1e-6; nr = np.array([-d[1], d[0]]) / L
        poly(m, [a + nr * rs[i], b + nr * rs[i + 1], b - nr * rs[i + 1], a - nr * rs[i]], v)
        circ(m, a, rs[i], v)
    circ(m, pts[-1], rs[-1], v)
def rrect(m, x0, y0, x1, y1, r, v=255):
    poly(m, [(x0 + r, y0), (x1 - r, y0), (x1 - r, y1), (x0 + r, y1)], v)
    poly(m, [(x0, y0 + r), (x1, y0 + r), (x1, y1 - r), (x0, y1 - r)], v)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)): circ(m, (cx, cy), r, v)
def bez(p0, p1, p2, n=24):
    u = np.linspace(0, 1, n)[:, None]; p0, p1, p2 = map(np.asarray, (p0, p1, p2))
    return (1 - u) ** 2 * p0 + 2 * (1 - u) * u * p1 + u * u * p2

def text(m, s, size, x, y, font=HEAD, anchor="c", wght=None, cut=False):
    tm = tmask(s, font, size, wght); h, w = tm.shape
    x0 = x - w / 2 if anchor == "c" else (x - w if anchor == "r" else x)
    stamp(m, tm, x0, y, "cut" if cut else "max"); return w, h

# ---------- layer builder ----------
class Box:
    def __init__(self): self.layers = []; self.g = -1
    def L(self, col, shadow=1.0, tex=0, rim=1.0, join=False):
        if not join or self.g < 0: self.g += 1
        m = np.zeros((H, W), np.uint8); self.layers.append(dict(m=m, col=col, sh=shadow, tex=tex, rim=rim, g=self.g)); return m

def shifted(m, dx, dy):
    dx, dy = int(round(dx)), int(round(dy))
    if dx == 0 and dy == 0: return m
    o = np.zeros_like(m)
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    if abs(dy) >= H or abs(dx) >= W: return o
    o[yd, xd] = m[ys, xs]; return o

def composite(img, layer, dx=0, dy=0):
    m = shifted(layer["m"], dx, dy)
    if m.max() == 0: return img
    if layer["sh"] > 0:
        q = cv2.resize(m, (W // 4, H // 4), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        q = shifted_f(q, 2, 4)
        q = cv2.GaussianBlur(q, (0, 0), 2.6)
        sh = cv2.resize(q, (W, H), interpolation=cv2.INTER_LINEAR)
        img *= (1 - 0.5 * layer["sh"] * sh)[..., None]
    a = m.astype(np.float32) / 255
    col = np.array(layer["col"], np.float32)
    sheet = col[None, None] * TEX[layer["tex"] % 3][..., None]
    if layer["rim"] > 0:
        up = shifted(m, 0, 5)  # pixel 5 px above is outside -> top edge
        rim = np.clip(a - up.astype(np.float32) / 255, 0, 1)
        rim = cv2.GaussianBlur(rim, (0, 0), 1.4) * layer["rim"]
        sheet = sheet + (RIM - sheet) * (rim * 0.55)[..., None]
        # thin dark lower edge (card thickness)
        dn = shifted(m, 0, -3)
        lo = np.clip(a - dn.astype(np.float32) / 255, 0, 1)
        sheet = sheet * (1 - 0.25 * lo)[..., None]
    img += (sheet - img) * a[..., None]
    return img

def shifted_f(q, dx, dy):
    o = np.zeros_like(q); h, w = q.shape
    o[dy:, dx:] = q[:h - dy, :w - dx]; return o

# ---------- sky (static): stacked paper rings around a low sun ----------
SUN = (700, 1080)
def make_sky():
    t = np.clip(YY / 1180, 0, 1)
    stops = [(0.0, (40, 20, 66)), (0.35, (104, 36, 92)), (0.62, (190, 70, 96)), (0.85, (238, 128, 88)), (1.0, (252, 176, 96))]
    img = np.zeros((H, W, 3), np.float32)
    for (a, ca), (b, cb) in zip(stops[:-1], stops[1:]):
        u = np.clip((t - a) / (b - a), 0, 1)[..., None]
        sel = ((t >= a) & (t <= b))[..., None]
        img = np.where(sel, np.array(ca, np.float32) * (1 - u) + np.array(cb, np.float32) * u, img)
    img *= TEX[2][..., None]
    # concentric paper rings around the sun (each a sheet with shadow + rim)
    d = np.hypot(XX - SUN[0], (YY - SUN[1]) * 1.05)
    radii = [1500, 1180, 900, 660, 460]
    cols = [(122, 40, 96), (168, 58, 98), (212, 88, 96), (240, 130, 92), (252, 172, 100)]
    for r, c in zip(radii, cols):
        m = (np.clip(r - d, 0, 1.5) / 1.5 * 255).astype(np.uint8)
        composite(img, dict(m=m, col=c, sh=0.55, tex=1, rim=0.6))
    # sun disk + glow
    sm = np.zeros((H, W), np.uint8); circ(sm, SUN, 170)
    composite(img, dict(m=sm, col=(255, 222, 140), sh=0.3, tex=0, rim=0.0))
    g = np.exp(-np.clip(d - 170, 0, None) / 220)
    img += (np.array((255, 220, 150), np.float32) * 0.18 * g[..., None])
    # stars: tiny cut pin-holes at the top
    r = np.random.default_rng(4)
    for _ in range(45):
        x, y = r.uniform(30, W - 30), r.uniform(16, 300); rr = r.uniform(1.2, 2.6)
        cv2.circle(img, (int(x), int(y)), int(rr), (255, 236, 200), -1, cv2.LINE_AA)
    return img

# ---------- silhouettes ----------
def acacia(m, x, y, s):
    tube(m, [(x, y), (x + 4 * s, y - 60 * s), (x - 6 * s, y - 120 * s)], 9 * s, 6 * s)
    for bx, by in ((-60, -150), (55, -160), (-10, -175)):
        tube(m, [(x - 6 * s, y - 115 * s), (x + bx * 0.6 * s, y + (by + 30) * s), (x + bx * s, y + by * s)], 5 * s, 3 * s)
    for cx, cy, ax, ay in ((-60, -165, 80, 22), (40, -175, 95, 24), (-5, -190, 90, 22), (95, -162, 50, 16), (-120, -158, 45, 15)):
        ell(m, (x + cx * s, y + cy * s), (ax * s, ay * s))

def hills_mask(seed, base, amp, freq, xoff=0):
    m = np.zeros((H, W), np.uint8)
    xs = np.arange(-40, W + 41, 8, dtype=np.float32)
    r = np.random.default_rng(seed); ph = r.uniform(0, 6.28, 3)
    ys = base - amp * (0.6 * np.sin((xs + xoff) * freq + ph[0]) + 0.3 * np.sin((xs + xoff) * freq * 2.3 + ph[1]) + 0.15 * np.sin((xs + xoff) * freq * 5.1 + ph[2]))
    poly(m, list(zip(xs, ys)) + [(W + 40, H + 10), (-40, H + 10)])
    return m, ys

def grass_mask(top, seed, xoff=0, blade=1.0):
    m = np.zeros((H, W), np.uint8)
    m[int(top) + 30:, :] = 255
    r = np.random.default_rng(seed)
    n = 70
    for i in range(n):
        x = (i * (W + 160) / n + r.uniform(-8, 8) - xoff) % (W + 160) - 80
        h = r.uniform(30, 80) * blade; lean = r.uniform(-25, 25)
        poly(m, [(x - 12, top + 40), (x + lean, top + 30 - h), (x + 12, top + 40)])
    return m

def elephant(m, x, y, s, legs=None, far=None, bob=0.0, trunk=0.0, ear=0.0, cut=True):
    """Side view facing right, feet on ground y. legs: list of 4 (angle, lift) near-front, near-rear (far for far)."""
    def T(px, py): return (x + px * s, y + (py + bob) * s)
    if legs is None: legs = [(0, 0)] * 2
    if far is not None:
        fm, flegs = far
        for (hx, hy), (a, h) in zip([(115, -235), (-120, -235)], flegs):
            leg(fm, T, hx, hy, a, h, s)
    for (hx, hy), (a, h) in zip([(160, -235), (-160, -235)], legs):
        leg(m, T, hx, hy, a, h, s)
    ell(m, T(0, -310), (245 * s, 148 * s))
    ell(m, T(-50, -380), (170 * s, 92 * s), -6)
    circ(m, T(230, -370), 112 * s)
    circ(m, T(205, -432), 82 * s)
    ell(m, T(120, -300), (120 * s, 120 * s))
    tw = trunk
    tube(m, [T(300, -390), T(345, -320), T(352 + 6 * tw, -230), T(338 + 14 * tw, -140), T(352 + 24 * tw, -78)], 46 * s, 19 * s)
    tube(m, [T(-238, -340), T(-258, -270), T(-268, -205)], 7 * s, 5 * s)
    ell(m, T(-268, -195), (10 * s, 18 * s))
    if cut:
        # laser-cut details: ear outline, eye, tusk, mouth line
        e = ear * 4
        ell(m, T(150, -330), (88 * s, 122 * s), -8 + e, 0, 20, 330, 6 * s)
        circ(m, T(272, -405), 9 * s, 0)
        pline(m, bez(T(282, -300), T(320, -262), T(362, -285)), 13 * s, 0)
        for k in range(4):  # trunk wrinkles
            yy = -250 + k * 40
            line(m, T(326 + 8 * tw * (k / 4), yy), T(360 + 10 * tw * (k / 4), yy + 3), 4 * s, 0)
    return m

def leg(m, T, hx, hy, a, h, s, L=240, w=40):
    hip = np.array(T(hx, hy)); Ls = (L - h) * s
    foot = hip + np.array([math.sin(a), math.cos(a)]) * Ls
    tube(m, [hip, (hip + foot) / 2, foot - np.array([0, 18 * s])], w * s * 1.12, w * s)
    ell(m, (foot[0], foot[1] - 14 * s), (w * 1.12 * s, 16 * s))
    rrect(m, foot[0] - w * 1.12 * s, foot[1] - 22 * s, foot[0] + w * 1.12 * s, foot[1], 6 * s)

def impala(m, x, y, s, pose="leap", crouch=0.0, ang=0.0):
    ca, sa = math.cos(ang), math.sin(ang)
    def T(px, py):
        return (x + (px * ca - py * sa) * s, y + (px * sa + py * ca) * s)
    ell(m, T(0, 0), (92 * s, 38 * s), math.degrees(ang))
    poly(m, [T(48, -24), T(98, -96), T(124, -92), T(86, -6)])
    ell(m, T(128, -98), (32 * s, 15 * s), math.degrees(ang) + 28)
    tube(m, [T(108, -112), T(96, -150), T(112, -186), T(100, -214)], 5 * s, 3 * s)
    tube(m, [T(118, -110), T(112, -150), T(130, -180), T(122, -210)], 5 * s, 3 * s)
    ell(m, T(100, -112), (18 * s, 7 * s), math.degrees(ang) - 30)
    tube(m, [T(-86, -10), T(-108, -24)], 6 * s, 4 * s)
    if pose == "leap":
        tube(m, [T(60, 20), T(98, 40), T(92, 78)], 8 * s, 5 * s)
        tube(m, [T(45, 24), T(80, 50), T(70, 86)], 8 * s, 5 * s)
        tube(m, [T(-60, 18), T(-120, 50), T(-172, 74)], 9 * s, 5 * s)
        tube(m, [T(-50, 24), T(-108, 62), T(-158, 92)], 9 * s, 5 * s)
    else:  # standing / crouching on springy legs (ground = local y 150)
        c = crouch
        for dx in (0, 18):
            tube(m, [T(60 - dx, 20), T(64 - dx, 80 - 20 * c), T(62 - dx, 150 - 40 * c)], 8 * s, 5 * s)
            tube(m, [T(-62 + dx, 18), T(-92 + dx - 22 * c, 70 - 10 * c), T(-70 + dx, 110 - 30 * c), T(-74 + dx, 150 - 40 * c)], 9 * s, 5 * s)

def spring(m, x, y0, y1, w, coils=6, th=12):
    ys = np.linspace(y0, y1, coils * 2 + 1)
    pts = [(x + (w if i % 2 else -w) * (0 if i in (0, coils * 2) else 1), yy) for i, yy in enumerate(ys)]
    pline(m, pts, th)
    line(m, (x - w - 10, y0), (x + w + 10, y0), th + 4); line(m, (x - w - 10, y1), (x + w + 10, y1), th + 4)

def tag(B, s, x, y, size=54, fg=PLUM, bg=CREAM, prog=1.0, pad=26, wght=600):
    """Cream card tag with text CUT into it? No: printed — text layer on a card layer."""
    if prog <= 0: return
    tm = tmask(s, LEX, size, wght); h, w = tm.shape
    k = back(min(1, prog), 2.2); dy = (1 - min(1, prog)) * 60
    card = B.L(bg, 0.9, 1)
    x0, x1 = x - w / 2 - pad, x + w / 2 + pad
    rrect(card, x0, y - pad * 0.8 + dy, x1, y + h + pad * 0.8 + dy, 14)
    txt = B.L(fg, 0.0, 0, 0.0, join=True)
    stamp(txt, tm, x - w / 2, y + dy)

# ---------- scene helpers ----------
def wstart(ln, word):
    for w in words[ln["_w0"]: ln["_w1"]]:
        if word.lower() in w[0].lower(): return w[1] - ln["_s"]
    return 0.0
def wp(ln, lt, word, d=0.35, early=0.1): return (lt - wstart(ln, word) + early) / d
def cl(u): return min(1.0, max(0.0, u))

def headline(B, s, size, y, col=CREAM, prog=1.0, x=540):
    if prog <= 0: return
    m = B.L(col, 1.0, 0)
    p = cl(prog)
    w, h = text(m, s, size, x, y)
    if p < 1:
        # pop up from the plain
        sh = shifted(m, 0, int((1 - eout(p)) * 90)); m[:] = sh

GROUND = 1400
def walk_legs(ph, amp=0.22, lift=36, duty=0.62):
    """Return (near, far) leg tuples [(front), (rear)] for gait phase ph (cycles). Lateral sequence."""
    offs = {"LH": 0.0, "LF": 0.25, "RH": 0.5, "RF": 0.75}
    res = {}
    for k, o in offs.items():
        p = (ph + o) % 1.0
        if p < duty:   # stance: sweep forward -> back
            u = p / duty; a = amp * (1 - 2 * u); h = 0
        else:          # swing
            u = (p - duty) / (1 - duty); a = amp * (-1 + 2 * ease(u)); h = lift * math.sin(math.pi * u)
        res[k] = (a, h)
    return [res["RF"], res["RH"]], [res["LF"], res["LH"]]

def foot_down(ph, duty=0.62):
    offs = {"LH": 0.0, "LF": 0.25, "RH": 0.5, "RF": 0.75}
    return {k: ((ph + o) % 1.0) < duty for k, o in offs.items()}

def ele(B, x, y, s, legs=None, far=None, bob=0, trunk=0, ear=0, col=PLUM):
    fm = B.L(PLUM2, 0.8, 1)
    m = B.L(col, 1.0, 2, join=True)
    elephant(m, x, y, s, legs or [(0.03, 0), (-0.03, 0)], (fm, far or [(-0.03, 0), (0.03, 0)]), bob, trunk, ear)
    return m

# ---------- scenes ----------
def hook(B, ln, lt, dur, t):
    # leaping impala behind, arcing over the elephant (mid-arc at frame 0)
    per = 1.7; u = ((lt + 0.85) % per) / per
    ix = -200 + u * 1480; iy = 960 - 260 * math.sin(math.pi * u)
    im = B.L(RUST, 0.8, 1)
    impala(im, ix, iy, 1.0, "leap", ang=-0.5 + u * 1.0)
    headline(B, "ELEPHANTS", 150, 130, CREAM)
    headline(B, "CAN'T JUMP.", 132, 320, GOLD)
    # elephant tries to hop: crouch + strain, feet never leave
    c = max(0, math.sin(lt * 2 * math.pi / 0.9))
    ele(B, 450, GROUND, 1.12, bob=20 * c, trunk=0.6 * math.sin(lt * 3), ear=math.sin(lt * 5))
    return B

def nohop(B, ln, lt, dur, t):
    headline(B, "NO HOP.", 140, 130, CREAM, wp(ln, lt, "hop", 0.3, 0.25))
    headline(B, "NO SKIP.", 140, 310, GOLD, wp(ln, lt, "skip", 0.3, 0.2))
    near, far = walk_legs(lt * 0.5, 0.12, 22)
    ele(B, 460, GROUND, 1.0, near, far, bob=3 * math.sin(lt * 6), trunk=math.sin(lt * 2.2), ear=math.sin(lt * 4))
    # air-time meter
    u = wp(ln, lt, "wait", 0.35, 0.15)
    tag(B, "AIR TIME: 0.0 s", 540, 540, 56, prog=cl(wp(ln, lt, "skip", 0.35, -0.3)))
    if u > 0:
        tag(B, "WAIT FOR THE RUN  >", 540, 680, 52, fg=CREAM, bg=BERRY, prog=cl(u))
    return B

def weight(B, ln, lt, dur, t):
    u = wp(ln, lt, "8,000", 0.25)
    n = int(round(8000 * eout(cl(lt / (wstart(ln, "8,000") + 0.5))) / 10) * 10)
    headline(B, f"{n:,}", 220, 110, GOLD)
    headline(B, "POUNDS", 120, 380, CREAM, cl(wp(ln, lt, "pounds", 0.3, 0.3)))
    # platform scale
    sc = B.L(BERRY, 1.0, 1)
    rrect(sc, 150, GROUND - 40, 930, GROUND + 10, 10)
    rrect(sc, 760, GROUND - 330, 830, GROUND - 30, 8)
    circ(sc, (795, GROUND - 420), 125)
    dial = B.L(CREAM, 0.7, 0, join=True)
    circ(dial, (795, GROUND - 420), 102)
    for k in range(11):
        a = math.radians(-120 + k * 24)
        p0 = (795 + 80 * math.sin(a), GROUND - 420 - 80 * math.cos(a)); p1 = (795 + 96 * math.sin(a), GROUND - 420 - 96 * math.cos(a))
        line(dial, p0, p1, 6, 0)
    nd = B.L(PLUM, 0.6, 2, 0.4, join=True)
    a = math.radians(-120 + 240 * eout(cl(u / 2.4)) + 3 * math.sin(lt * 20) * cl(u))
    tube(nd, [(795, GROUND - 420), (795 + 84 * math.sin(a), GROUND - 420 - 84 * math.cos(a))], 9, 3)
    circ(nd, (795, GROUND - 420), 16)
    sink = 10 * eout(cl(u / 1.5))
    ele(B, 380, GROUND - 40 + sink * 0.3, 0.9, bob=sink * 0.2, trunk=math.sin(lt * 2), ear=math.sin(lt * 4))
    return B

def pillars(B, ln, lt, dur, t):
    headline(B, "BONES POINT", 118, 110, CREAM)
    headline(B, "STRAIGHT DOWN", 112, 270, GOLD, cl(wp(ln, lt, "straight", 0.3, 0.3)))
    # big leg cut-away: plum leg with cream bones stacked straight
    lg = B.L(PLUM, 1.0, 2)
    x = 360
    tube(lg, [(x, 520), (x - 6, 900), (x, 1300)], 150, 128)
    rrect(lg, x - 160, GROUND - 120, x + 160, GROUND, 40)
    ell(lg, (x, 520), (190, 90))
    bn = B.L(CREAM, 0.7, 0, 0.5, join=True)
    g = lambda a, d=0.4: eout(cl((lt - a) / d))
    for k, (y0, y1, wd) in enumerate([(560, 860, 40), (900, 1180, 32), (1210, 1300, 26)]):
        p = g(0.15 + k * 0.2)
        if p > 0:
            yy1 = y0 + (y1 - y0) * p
            tube(bn, [(x, y0), (x, yy1)], wd, wd * 0.85)
            ell(bn, (x, y0), (wd * 1.5, wd * 0.9)); ell(bn, (x, yy1), (wd * 1.4, wd * 0.8))
    if g(0.8) > 0:
        for k in range(5):
            circ(bn, (x - 80 + k * 40, 1335), 18 * g(0.8))
    # column appears at "pillars"
    u = wp(ln, lt, "pillars", 0.4, 0.2)
    if u > 0:
        cm = B.L(CREAM, 1.0, 1)
        yb = GROUND; top = 640 + (1 - eout(cl(u))) * 760
        if top < yb - 60:
            rrect(cm, 640, top, 900, top + 50, 8)
            poly(cm, [(675, top + 50), (865, top + 50), (855, yb - 50), (685, yb - 50)])
            rrect(cm, 630, yb - 50, 910, yb, 8)
            for k in range(4): line(cm, (705 + k * 44, top + 80), (705 + k * 44, yb - 80), 8, 0)
    # arrows
    v = wp(ln, lt, "down", 0.35, 0.3)
    if v > 0:
        ar = B.L(GOLD, 0.8, 0)
        for k, ax in enumerate((560, 990)):
            yy = 760 + 80 * eout(cl(v - k * 0.2))
            if ax > 960: continue
            tube(ar, [(ax, 640), (ax, yy)], 14, 14)
            poly(ar, [(ax - 40, yy), (ax + 40, yy), (ax, yy + 55)])
    tag(B, "ELEPHANT LEG", 360, 1190, 40, fg=CREAM, bg=BERRY, prog=cl((lt - 0.5) / 0.35))
    if u > 0.9: tag(B, "PILLAR", 770, 1190, 40, prog=cl((u - 0.9) * 3))
    w = wp(ln, lt, "weight", 0.35)
    if w > 0: tag(B, "GREAT FOR WEIGHT", 770, 470, 46, prog=cl(w))
    return B

def springs(B, ln, lt, dur, t):
    headline(B, "NO SPRING.", 140, 120, GOLD)
    # left: impala bouncing on springy legs
    ph = (lt % 0.8) / 0.8; bounce = abs(math.sin(math.pi * ph))
    im = B.L(RUST, 0.9, 1)
    by = GROUND - 150 - 90 - 190 * bounce
    impala(im, 250, by, 1.0, "stand" if bounce < 0.35 else "leap", crouch=1 - bounce / 0.35 if bounce < 0.35 else 0)
    sp = B.L(CREAM, 0.7, 0, join=True)
    spring(sp, 250, by + 150, GROUND, 52, 5, 10)
    # right: elephant on a squashed, dead spring
    ele(B, 760, GROUND - 56, 0.62, bob=2 * math.sin(lt * 5), trunk=math.sin(lt * 2), ear=math.sin(lt * 3))
    sp2 = B.L(CREAM, 0.7, 0)
    spring(sp2, 770, GROUND - 56, GROUND, 120, 4, 9)
    a = wp(ln, lt, "ankles", 0.35); b = wp(ln, lt, "muscles", 0.35)
    tag(B, "STIFF ANKLES", 540, 400, 60, prog=cl(a))
    tag(B, "WEAK LOWER-LEG MUSCLES", 540, 520, 50, fg=CREAM, bg=BERRY, prog=cl(b))
    c = wp(ln, lt, "spring.", 0.3, 0.2)
    if c > 0:
        xm = B.L(GOLD, 0.9, 0)
        r = 70 * back(cl(c), 2)
        cy = GROUND - 28
        tube(xm, [(770 - r, cy - r), (770 + r, cy + r)], 14, 14)
        tube(xm, [(770 + r, cy - r), (770 - r, cy + r)], 14, 14)
    tag(B, "SPRINGY", 250, 640, 48, prog=1.0)
    return B

RUN_RATE = 1.45   # gait cycles per second
def run(B, ln, lt, dur, t):
    n = int(round(15 * eout(cl(lt / (wstart(ln, "15") + 0.4)))))
    headline(B, "TOP SPEED", 118, 110, CREAM)
    headline(B, f"~{n} MPH", 150, 270, GOLD)
    # scrolling acacias + dust for speed
    tr = B.L(BERRY, 0.7, 1)
    for k in range(3):
        x = (k * 520 - lt * 520) % 1560 - 260
        acacia(tr, x, 1230, 1.3)
    ph = lt * RUN_RATE
    near, far = walk_legs(ph, 0.36, 60, 0.55)
    bob = 10 * math.sin(ph * 4 * math.pi)
    ele(B, 440, GROUND, 1.0, near, far, bob=bob, trunk=0.8 * math.sin(ph * 2 * math.pi), ear=2 * math.sin(ph * 4 * math.pi))
    # glowing marks under feet that touch the ground
    fd = foot_down(ph, 0.55)
    gl = B.L(GOLD, 0.0, 0, 0.0)
    hips = {"RF": (160, near[0]), "RH": (-160, near[1]), "LF": (115, far[0]), "LH": (-120, far[1])}
    for k, (hx, (a, h)) in hips.items():
        if fd[k]:
            fx = 440 + hx * 1.0 + math.sin(a) * 240
            ell(gl, (fx, GROUND + 8), (52, 9))
    v = wp(ln, lt, "foot", 0.35, 0.3)
    if v > 0:
        tag(B, "1 FOOT ALWAYS DOWN", 540, 470, 60, fg=PLUM, bg=GOLD, prog=cl(v))
        tag(B, "AIR TIME: ZERO", 540, 600, 48, prog=cl(v - 0.6))
    return B

def end(B, ln, lt, dur, t):
    c = ln["scene"].get("click_at", 0.45)
    headline(B, "SOUNDS FAKE?", 124, 140, CREAM)
    u = ease((lt - c) / 0.35)
    headline(B, "IT'S TRUE.", 160, 320, GOLD, cl((lt - c - 0.05) / 0.3))
    pl = B.L(CREAM, 1.0, 0)
    y = 760; x0, x1 = 340, 740; r = 78
    rrect(pl, 150, 560, 930, 960, 28)
    # cut slot (light shows through)
    rrect(pl, x0 - r, y - r, x1 + r, y + r, r, 0)
    text(pl, "FAKE", 64, x0, 600, LEX, wght=700, cut=True)
    tm = B.L(GOLD, 0.0, 0, 0.0, join=True)
    if u > 0.5: text(tm, "TRUE", 64, x1, 600, LEX, wght=700)
    else: text(pl, "TRUE", 64, x1, 600, LEX, wght=700, cut=True)
    kn = B.L(PLUM if u < 0.5 else BERRY, 1.0, 2)
    kx = x0 + (x1 - x0) * u
    circ(kn, (kx, y), r - 12)
    circ(kn, (kx, y), 22, 0)
    tag(B, "FOLLOW FOR MORE", 540, 1040, 64, fg=CREAM, bg=PLUM, prog=cl((lt - c - 0.5) / 0.35))
    ele(B, 760, GROUND, 0.42, trunk=math.sin(lt * 2), ear=math.sin(lt * 3))
    return B

SCENES = {"hook": hook, "nohop": nohop, "weight": weight, "pillars": pillars, "spring": springs, "run": run, "end": end}

# ---------- narration + music ----------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32)
D4 = 293.66
def nt(semi): return D4 * 2 ** (semi / 12)
_K = {}
def kal(semi, dur=0.9):
    if semi not in _K:
        tt = np.arange(int(dur * SR)) / SR; f = nt(semi)
        s = np.sin(2 * np.pi * f * tt) * np.exp(-tt * 5) + 0.35 * np.sin(2 * np.pi * f * 5.4 * tt) * np.exp(-tt * 22) \
            + 0.12 * np.sin(2 * np.pi * f * 2.76 * tt) * np.exp(-tt * 14)
        s[:40] *= np.linspace(0, 1, 40)
        _K[semi] = s.astype(np.float32)
    return _K[semi]
def logdrum(f, dur=0.5):
    tt = np.arange(int(dur * SR)) / SR
    return (np.sin(2 * np.pi * f * tt * (1 + 0.3 * np.exp(-tt * 30))) * np.exp(-tt * 9)).astype(np.float32)
BPM = 112; BEAT = 60 / BPM
# D pentatonic phrases (semitones from D4)
PH = [[0, 4, 7, 9, 7, 4, 2, 4], [7, 9, 12, 9, 7, 4, 7, 9], [4, 7, 9, 14, 12, 9, 7, 4], [2, 4, 7, 4, 2, -3, 0, 2]]
BASS = [-12, -17, -15, -10]
nb = int(total / (4 * BEAT)) + 1
for b in range(nb):
    t0 = b * 4 * BEAT
    for i, sm in enumerate(PH[b % 4]):
        if i in (3,) and b % 2: continue
        place(music, t0 + i * BEAT / 2 + (0.012 if i % 2 else 0), kal(sm), 0.11)
    for i in (0, 1.5, 2.5):
        place(music, t0 + i * BEAT, logdrum(nt(BASS[b % 4]) / 2), 0.32)
    for i in range(8):
        nz = np.random.default_rng(b * 8 + i).normal(0, 1, int(0.07 * SR)).astype(np.float32)
        nz = nz - np.convolve(nz, np.ones(3) / 3, mode="same")
        place(music, t0 + i * BEAT / 2, nz * np.exp(-np.arange(len(nz)) / SR * 50), 0.035 if i % 2 else 0.02)
def thump(at, gain=0.25):
    tt = np.arange(int(0.35 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (45 + 30 * np.exp(-tt * 25)) * tt) * np.exp(-tt * 12)).astype(np.float32), gain)
hook_hit(music, 0.38)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]
    if i > 0: whoosh(music, s0 - 0.05, 0.13, 0.5)
    tp = ln["scene"]["type"]
    if tp == "hook":
        k = 0
        while k * 0.9 + 0.22 < ln["_se"]: thump(k * 0.9 + 0.22 + 0.45, 0.14); k += 1
    if tp == "run":
        # footfalls: each foot touches down once per cycle
        for o in (0.0, 0.25, 0.5, 0.75):
            k = 0
            while True:
                at = s0 + ((k + (1 - o) % 1.0)) / RUN_RATE
                if at > ln["_se"]: break
                thump(at, 0.2); k += 1
    if tp == "end":
        c = s0 + ln["scene"].get("click_at", 0.45)
        place(music, c, tone(1400, 0.05, 90, (1,)), 0.22)
        for j, sm in enumerate((12, 16, 19, 24)): place(music, c + 0.12 + j * 0.08, kal(sm), 0.2)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------- persistent sheets ----------
SKY = make_sky()
HILL1, _ = hills_mask(5, 1130, 60, 0.004)
HILL2, _ = hills_mask(9, 1200, 34, 0.006)
for x, s in ((120, 0.55), (900, 0.7), (520, 0.45)): acacia(HILL1, x, 1125, s)
FAR_TREES = HILL1
L_H1 = dict(m=HILL1, col=CORAL, sh=0.6, tex=1, rim=1.0)
L_H2 = dict(m=HILL2, col=BERRY, sh=0.8, tex=2, rim=1.0)
GR = grass_mask(1450, 3)
L_GR = dict(m=GR, col=FRONT, sh=1.0, tex=0, rim=0.8)
BASE = None
def backdrop(t):
    img = SKY.copy()
    dr = math.sin(t * 0.35) * 6
    composite(img, L_H1, dr * 0.5, 0)
    composite(img, L_H2, dr * 1.0, 0)
    return img

def scene_box(t, ln):
    lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]
    B = Box(); SCENES[ln["scene"]["type"]](B, ln, lt, dur, t); return B

TR = 0.5
groups = caption_groups(words, 3)
CAP_Y = 1585
def caption(img, t):
    gi, g = group_at(groups, words, t)
    if g is None: return img
    ws = [words[i][0] for i in g]; size = 74
    while sum(tmask(w, LEX, size, 700).shape[1] for w in ws) + 26 * (len(ws) - 1) > W - 200 and size > 48: size -= 4
    wl = [tmask(w, LEX, size, 700).shape[1] for w in ws]
    tw = sum(wl) + 26 * (len(ws) - 1); x = (W - tw) / 2
    card = np.zeros((H, W), np.uint8)
    rrect(card, x - 40, CAP_Y - 22, x + tw + 40, CAP_Y + 108, 22)
    composite(img, dict(m=card, col=CREAM, sh=1.0, tex=1, rim=0.5))
    hl = np.zeros((H, W), np.uint8); tx = np.zeros((H, W), np.uint8); th = np.zeros((H, W), np.uint8)
    for i, w, ww in zip(g, ws, wl):
        on = words[i][1] <= t < words[i][2]
        m = tmask(w, LEX, size, 700)
        yy = CAP_Y + (86 - m.shape[0]) / 2 + (6 if m.shape[0] < 50 else 0)
        if on:
            rrect(hl, x - 12, CAP_Y - 6, x + ww + 12, CAP_Y + 92, 14)
            stamp(th, m, x, yy)
        else:
            stamp(tx, m, x, yy)
        x += ww + 26
    composite(img, dict(m=hl, col=PLUM, sh=0.0, tex=0, rim=0.0))
    composite(img, dict(m=tx, col=PLUM, sh=0.0, tex=0, rim=0.0))
    composite(img, dict(m=th, col=GOLD, sh=0.0, tex=0, rim=0.0))
    return img

def frame(t, fi):
    lines = spec["lines"]; ln = active_line(spec, t) or lines[0]; i = lines.index(ln)
    img = backdrop(t)
    dr = math.sin(t * 0.35) * 6
    new = scene_box(t, ln)
    ph = (t - (ln["_s"] - 0.12)) / TR if i > 0 else 9
    if ph < 1.3:
        old = scene_box(t, lines[i - 1])
        nG = old.layers[-1]["g"] + 1
        for L in old.layers:
            u = ease(cl((ph - (nG - 1 - L["g"]) * 0.03) / 0.5))
            if u < 1: composite(img, L, dr * 1.4, u * 1500)
    nL = len(new.layers)
    for k, L in enumerate(new.layers):
        if ph < 1.3:
            u = eout(cl((ph - 0.3 - L["g"] * 0.05) / 0.7))
            if u <= 0: continue
            composite(img, L, dr * 1.4, (1 - u) * 1500)
        else:
            composite(img, L, dr * 1.4, 0)
    composite(img, L_GR, dr * 2.0, 0)
    if t > total - 0.3:
        a = ease((t - (total - 0.3)) / 0.3)
        h0 = backdrop(0.0)
        for L in scene_box(lines[0]["_s"], lines[0]).layers: composite(h0, L, 0, 0)
        composite(h0, L_GR, 0, 0)
        img = img * (1 - a) + h0 * a
    img = caption(img, t)
    # progress bar: cream track cut into the front sheet, gold fill
    y = H - 34; pw = int((W - 100) * t / total)
    cv2.line(img, (50, y), (W - 50, y), (78, 40, 66), 10, cv2.LINE_AA)
    if pw > 1:
        cv2.line(img, (50, y), (50 + pw, y), GOLD, 10, cv2.LINE_AA)
        cv2.circle(img, (50 + pw, y), 11, CREAM, -1, cv2.LINE_AA)
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=23); print(f"done {total:.1f}s")
