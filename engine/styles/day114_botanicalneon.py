"""Day 114 — BOTANICAL NEON style (the Venus flytrap counts touches).
A night greenhouse lit only by hand-bent neon tubes (unlike day 20's storm-neon sky, day 21's tilt-shift
greenhouse diorama and day 62's engraved seed catalogue):
- background: an unlit glass greenhouse wall at night — deep green-black gradient, slim teal mullions and transoms
  with a lit edge, faint diagonal pane reflections, static condensation beads, a slow drifting low-res fog, and a
  soil bed + terracotta-neon planter at the foot of the frame;
- everything that "lives" is a NEON TUBE: each stroke is a coloured tube with a hot near-white core, drawn into an
  emission layer that gets a two-radius bloom (quarter-res blur, upsampled); solid dark-glass fills occlude tubes
  behind them;
- hero: an original flytrap built from geometry — two lens-shaped lobes on a hinge (lime rim, magenta inner face,
  lime teeth that interlock when it shuts), three cyan trigger hairs per lobe, lime stem and winged leaves; dim
  side plants in the background;
- a 7-SEGMENT AMBER COUNTER in a dark glass box ("TOUCHES") — ghost segments stay faintly visible, live ones blaze;
- touches: cyan electric ripple rings + a flash running round the lobe rim; a neon fly (amber body, buzzing
  pale wings) lands on the hairs;
- type: Unbounded ExtraBold drawn as OUTLINE neon tubes (ring of the glyph edge + hot core + faint glass fill) in
  lime / white / magenta / amber; Share Tech Mono labels on dark glass tags;
- cuts: POWER FLICKER — the old scene's tubes die out, the new ones stutter on (0.35 s) with a relay clack + buzz;
- captions: dark glass panel with a lime neon rim, white Sora ExtraBold words, active word on a lime chip;
  progress = thin lime neon tube with a glowing tip;
- ending: neon toggle with a flytrap-head knob; pink FAKE tube flickers dead, lime TRUE lights; fades into the hook.
Music: original A-minor greenhouse bed at 92 bpm (glassy plucks, soft pad Am–F–C–G, sub pulse), faint neon hum,
rising count beeps, fly buzz, trap snap, wet gurgles for digestion.
Usage: python3 engine/styles/day114_botanicalneon.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

BG0 = (4, 12, 10); BG1 = (10, 30, 24); FRAME = (30, 74, 66)
LIME = (170, 255, 70); MAG = (255, 60, 170); CYAN = (70, 230, 255); AMBER = (255, 176, 50); WHITE = (255, 255, 255)
PALE = (215, 236, 255)
GLASS = (8, 22, 18); INK = (6, 14, 12); TERRA = (255, 120, 70)
CAP_Y = 1620; SOIL_Y = 1470

# ---------------- fonts / masks ----------------
_FC = {}
def font(k, s):
    s = int(s); key = (k, s)
    if key not in _FC:
        if k == "un":
            f = ImageFont.truetype(os.path.join(FONTS, "Unbounded-VF.ttf"), s); f.set_variation_by_axes([800])
        elif k == "so":
            f = ImageFont.truetype(os.path.join(FONTS, "Sora-VF.ttf"), s); f.set_variation_by_axes([800])
        else:
            f = ImageFont.truetype(os.path.join(FONTS, "ShareTechMono-Regular.ttf"), s)
        _FC[key] = f
    return _FC[key]

def stamp(img, m, x0, y0, col, a=1.0):
    if a <= 0.003: return
    x0 = int(round(x0)); y0 = int(round(y0)); h, w = m.shape
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    mm = m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0][..., None] * a
    reg = img[Y0:Y1, X0:X1]
    reg[:] = reg * (1 - mm) + np.array(col, np.float32) * mm

def add(img, m, x0, y0, col, a=1.0):
    if a <= 0.003: return
    x0 = int(round(x0)); y0 = int(round(y0)); h, w = m.shape
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    img[Y0:Y1, X0:X1] += m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0][..., None] * np.array(col, np.float32) * a

_TX = {}
def tmask(s, k, size, anchor="mm"):
    key = (s, k, int(size), anchor)
    if key not in _TX:
        f = font(k, size); l, t_, r, b = f.getbbox(s, anchor=anchor)
        im = Image.new("L", (r - l + 40, b - t_ + 40), 0)
        ImageDraw.Draw(im).text((-l + 20, -t_ + 20), s, font=f, fill=255, anchor=anchor)
        _TX[key] = (np.asarray(im, np.float32) / 255, l - 20, t_ - 20)
    return _TX[key]
def fit(s, k, size, maxw):
    while maxw and font(k, size).getlength(s) > maxw and size > 20: size -= 2
    return size
def text(img, s, k, size, x, y, col, a=1.0, anchor="mm", maxw=None):
    size = fit(s, k, size, maxw); m, ox, oy = tmask(s, k, size, anchor)
    stamp(img, m, x + ox, y + oy, col, a)
    return font(k, size).getlength(s)

def mix(c, d, u): return tuple(c[i] * (1 - u) + d[i] * u for i in range(3))

# ---------------- frame state: base image + emission layer ----------------
class F:
    img = None; E = None

_NT = {}
def neon_text(s, size, x, y, col, a=1.0, maxw=1000):
    """Outline-tube lettering: glyph-edge ring + hot core + faint glass fill; emission for bloom."""
    size = fit(s, "un", size, maxw); key = (s, size)
    if key not in _NT:
        m, ox, oy = tmask(s, "un", size)
        mb = (m > 0.5).astype(np.uint8)
        r = max(3, int(size * 0.045)); rc = max(1, r // 3)
        k1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rc + 1, 2 * rc + 1))
        tube = (cv2.dilate(mb, k1) - cv2.erode(mb, k1)).astype(np.float32)
        core = (cv2.dilate(mb, k2) - cv2.erode(mb, k2)).astype(np.float32)
        tube = cv2.GaussianBlur(tube, (0, 0), 1.0); core = cv2.GaussianBlur(core, (0, 0), 0.8)
        _NT[key] = (tube, core, m, ox, oy)
    tube, core, m, ox, oy = _NT[key]
    X = x + ox; Y = y + oy
    stamp(F.img, m, X, Y, col, 0.10 * a)
    stamp(F.img, tube, X, Y, col, a)
    stamp(F.img, core, X, Y, mix(col, WHITE, 0.7), a)
    gk = 0.38 if sum(col) > 640 else 0.75
    add(F.E, tube, X, Y, col, a / 255 * gk)

def seq(lt, a, d): return float(np.clip((lt - a) / max(d, 1e-6), 0, 1))
def fl_on(lt, at):
    """Neon switching on: stutter then steady. at<0 -> already on."""
    if at < 0: return 1.0
    u = lt - at
    if u <= 0: return 0.0
    if u > 0.32: return 1.0
    return [0.0, 0.7, 0.15, 0.9, 0.4, 1.0, 0.8, 1.0][min(7, int(u / 0.04))]
def headin(s, size, y, lt, at, col, maxw=1000):
    a = fl_on(lt, at)
    if a > 0: neon_text(s, size, 540, y, col, a, maxw)

# ---------------- shapes ----------------
def _bbox(P, pad):
    x0 = int(max(0, P[:, 0].min() - pad)); y0 = int(max(0, P[:, 1].min() - pad))
    x1 = int(min(W, P[:, 0].max() + pad + 1)); y1 = int(min(H, P[:, 1].max() + pad + 1))
    return x0, y0, x1, y1
def polym(pts, pad=2):
    P = np.asarray(pts, np.float32); x0, y0, x1, y1 = _bbox(P, pad)
    if x1 <= x0 or y1 <= y0: return None, 0, 0
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], 255, cv2.LINE_AA, 2)
    return m.astype(np.float32) / 255, x0, y0
def linem(pts, w, closed=False):
    P = np.asarray(pts, np.float32); x0, y0, x1, y1 = _bbox(P, w + 2)
    if x1 <= x0 or y1 <= y0: return None, 0, 0
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.polylines(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], closed, 255, max(1, int(round(w))), cv2.LINE_AA, 2)
    return m.astype(np.float32) / 255, x0, y0

def solid(pts, col, a=1.0):
    """Dark-glass fill: paints the base and occludes emission behind it."""
    m, x0, y0 = polym(pts)
    if m is None: return
    stamp(F.img, m, x0, y0, col, a); stamp(F.E, m, x0, y0, (0, 0, 0), a)
def neon(pts, col, w=8, a=1.0, closed=False, glow=1.0):
    if a <= 0.003: return
    m, x0, y0 = linem(pts, w, closed)
    if m is None: return
    stamp(F.img, m, x0, y0, col, a)
    mc, cx0, cy0 = linem(pts, max(2, w * 0.38), closed)
    stamp(F.img, mc, cx0, cy0, mix(col, WHITE, 0.72), a)
    add(F.E, m, x0, y0, col, a * glow / 255 * 1.2)
def circ(x, y, r, n=None):
    n = n or max(24, int(r * 1.2)); th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([x + r * np.cos(th), y + r * np.sin(th)], 1)
def ell(x, y, rx, ry, rot=0.0, n=40):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False); c, s = math.cos(rot), math.sin(rot)
    px, py = rx * np.cos(th), ry * np.sin(th)
    return np.stack([x + px * c - py * s, y + px * s + py * c], 1)

_RR = {}
def rr_mask(w, h, r):
    w, h, r = int(w), int(h), int(max(1, min(r, w // 2, h // 2)))
    key = (w, h, r)
    if key not in _RR:
        S = 3; im = Image.new("L", (w * S, h * S), 0)
        ImageDraw.Draw(im).rounded_rectangle([0, 0, w * S - 1, h * S - 1], radius=r * S, fill=255)
        _RR[key] = np.asarray(im.resize((w, h), Image.LANCZOS), np.float32) / 255
    return _RR[key]
def rr_pts(x0, y0, x1, y1, r, n=8):
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        for k in range(n + 1):
            th = math.radians(a0 + 90 * k / n); pts.append((cx + r * math.cos(th), cy + r * math.sin(th)))
    return pts
def glass_box(x0, y0, x1, y1, r, rim, a=1.0, w=5):
    stamp(F.img, rr_mask(x1 - x0, y1 - y0, r), x0, y0, GLASS, 0.92 * a)
    stamp(F.E, rr_mask(x1 - x0, y1 - y0, r), x0, y0, (0, 0, 0), 0.92 * a)
    neon(rr_pts(x0, y0, x1, y1, r), rim, w, a, closed=True)
def tag(s, x, y, col, size=30, a=1.0):
    if a <= 0.01: return
    tw = font("mo", size).getlength(s); w = int(tw + size * 1.3); h = int(size * 1.8)
    glass_box(int(x - w / 2), int(y - h / 2), int(x + w / 2), int(y + h / 2), h // 2, col, a, 4)
    text(F.img, s, "mo", size, x, y + 1, mix(col, WHITE, 0.55), a)

# ---------------- greenhouse background (static) ----------------
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
u_ = (yy / H)[..., None]
BG = np.array(BG0, np.float32) * (1 - u_) + np.array(BG1, np.float32) * u_
vig = 1 - 0.45 * np.clip(((xx - 540) / 700) ** 2 + ((yy - 900) / 1300) ** 2, 0, 1)
BG *= vig[..., None]
# pane reflections
refl = np.clip(1 - np.abs(((xx + yy * 0.6) % 520) - 120) / 70, 0, 1) * 6
BG += refl[..., None] * np.array([0.6, 1.4, 1.2], np.float32)
def _bar(x0, y0, x1, y1, col, lit):
    BG[y0:y1, x0:x1] = np.array(col, np.float32) * 0.55
    if lit == "v": BG[y0:y1, x0:x0 + 2] = np.array(col, np.float32) * 1.05
    else: BG[y0:y0 + 2, x0:x1] = np.array(col, np.float32) * 1.05
for x in (-6, 262, 532, 802, 1072):
    _bar(max(0, x), 0, min(W, x + 14), SOIL_Y, FRAME, "v")
for y in (140, 700, 1260):
    _bar(0, y, W, y + 12, FRAME, "h")
_rd = np.random.default_rng(114)
for _ in range(260):
    x, y, r = _rd.uniform(0, W), _rd.uniform(0, SOIL_Y - 20), _rd.uniform(1.2, 4.2)
    cv2.circle(BG, (int(x), int(y)), int(r), (14, 40, 34), -1, cv2.LINE_AA)
    cv2.circle(BG, (int(x - r * 0.3), int(y - r * 0.3)), max(1, int(r * 0.35)), (60, 110, 100), -1, cv2.LINE_AA)
# soil bed
sy = np.arange(H - SOIL_Y, dtype=np.float32)
BG[SOIL_Y:] = np.array((16, 11, 8), np.float32) * (1 - 0.5 * np.clip(sy / 300, 0, 1))[:, None, None]
nz = _rd.random((H - SOIL_Y, W)).astype(np.float32)
BG[SOIL_Y:] += (nz[..., None] > 0.985) * np.array((40, 30, 22), np.float32)
del yy, xx, u_, vig, refl, nz
_FOG = cv2.GaussianBlur(np.random.default_rng(7).random((60, 68)).astype(np.float32), (0, 0), 3)
_FOG = (_FOG - _FOG.min()) / (_FOG.max() - _FOG.min())
def fog(t):
    sh = int(t * 0.9) % 68; f_ = np.roll(_FOG, sh, axis=1)
    f_ = cv2.resize(f_, (W, H), interpolation=cv2.INTER_CUBIC)
    return f_[..., None] * np.array([5, 14, 12], np.float32)

def planter(a=1.0):
    neon([(150, SOIL_Y), (930, SOIL_Y)], TERRA, 7, 0.75 * a)
    neon([(190, SOIL_Y + 8), (240, 1880), (840, 1880), (890, SOIL_Y + 8)], TERRA, 6, 0.5 * a)

# ---------------- flytrap ----------------
def bulge(s): return np.sin(np.pi * np.clip(s, 0, 1)) ** 0.62
def lobe_geom(hx, hy, R, dirang, side):
    """side=-1 left lobe (bulges left/outward), +1 right. Returns lip(s), back(s), outward normal."""
    d = np.array([math.cos(dirang), math.sin(dirang)]); n = np.array([-d[1], d[0]]) * (-side)
    if n[0] * side < 0: n = -n
    s = np.linspace(0, 1, 34)
    lip = np.array([hx, hy]) + np.outer(s * R, d)
    back = lip + np.outer(0.4 * R * bulge(s), n)
    return s, lip, back, d, n

def trap(cx, cy, R, ang, t, rot=0.0, hl=None, glands=0.0, rim_flash=(0.0, 0.0), dim=1.0, stem=True, teeth=True):
    """Hinge at (cx, cy); mouth opens upward with full opening angle `ang` (radians). Returns hair-tip positions."""
    tips = {}
    if stem:
        st = [(cx + 18 * math.sin(k * 0.9 + 1) * (k / 10), cy + (SOIL_Y - cy) * k / 10) for k in range(11)]
        neon(st, LIME, 9, 0.85 * dim)
        for sd in (-1, 1):
            by = SOIL_Y - 30
            leaf = [(cx, by), (cx + sd * 120, by - 70), (cx + sd * 260, by - 60), (cx + sd * 300, by - 20),
                    (cx + sd * 230, by + 8), (cx + sd * 110, by + 6), (cx, by)]
            solid(leaf, GLASS, 0.9 * dim); neon(leaf, LIME, 7, 0.75 * dim, closed=True)
            neon([(cx + sd * 20, by - 4), (cx + sd * 270, by - 38)], LIME, 3, 0.45 * dim)
    for side in (-1, 1):
        da = -math.pi / 2 + rot + side * ang / 2
        s, lip, back, d, n = lobe_geom(cx, cy, R, da, side)
        body = np.concatenate([lip, back[::-1]])
        solid(body, GLASS, dim)
        inner = np.concatenate([lip, (lip + (back - lip) * 0.42)[::-1]])
        gcol = mix(MAG, AMBER, glands)
        solid(inner, mix(GLASS, gcol, 0.28 + 0.35 * glands), dim)
        if glands > 0:
            rg = np.random.default_rng(3 + side)
            for k in range(22):
                ss = rg.uniform(0.12, 0.92); ff = rg.uniform(0.15, 0.85)
                p = lip[int(ss * 33)] + (back[int(ss * 33)] - lip[int(ss * 33)]) * ff * 0.9
                pul = 0.6 + 0.4 * math.sin(t * 6 + k)
                neon(circ(p[0], p[1], 4 + 2 * pul, 10), AMBER, 4, glands * pul * dim, closed=True)
        neon(inner[34:][2:-2], gcol, 5, 0.7 * dim)
        fl = rim_flash[0] if side == -1 else rim_flash[1]
        neon(body, mix(LIME, WHITE, 0.6 * fl), 9, dim, closed=True, glow=1 + 1.5 * fl)
        if teeth:
            tdir = (-n * 0.55 + d * 0.84); tdir /= np.linalg.norm(tdir)
            for ss in np.linspace(0.16, 0.96, 9):
                b = lip[int(ss * 33)] + n * 4 + d * 0
                L = R * 0.26 * (0.55 + 0.45 * math.sin(np.pi * ss))
                e = b + tdir * L + n * L * 0.15
                neon([b, e], LIME, 4, 0.9 * dim)
        for k, ss in enumerate((0.3, 0.5, 0.7)):
            b = lip[int(ss * 33)] + n * (0.4 * R * bulge(ss) * 0.2)
            e = b - n * (R * 0.17) + d * R * 0.02
            on = hl is not None and (side, k) in hl
            neon([b, e], WHITE if on else CYAN, 5, dim, glow=2.0 if on else 1.0)
            solid(circ(e[0], e[1], 6, 12), mix(CYAN, WHITE, 0.6), dim)
            tips[(side, k)] = (float(e[0]), float(e[1]))
    return tips

def side_plants(t, a=0.38):
    for cx, cy, R, ph in ((150, 1220, 120, 0.0), (930, 1180, 130, 1.4)):
        sw = 0.06 * math.sin(t * 0.8 + ph)
        trap(cx, cy, R, 0.5 + 0.08 * math.sin(t * 1.1 + ph), t, rot=sw, dim=a, stem=False, teeth=True)
        neon([(cx, cy), (cx + 10 * math.sin(ph), (cy + SOIL_Y) / 2), (cx, SOIL_Y)], LIME, 6, a)

def fly(x, y, t, s=1.0, a=1.0, ang=0.0):
    flap = 0.65 + 0.35 * math.sin(t * 60)
    for sd in (-1, 1):
        wp = ell(x + sd * 22 * s, y - 20 * s, 26 * s, 14 * s * flap, rot=sd * (0.55 + 0.25 * flap) + ang)
        solid(wp, mix(GLASS, CYAN, 0.18), 0.6 * a); neon(wp, mix(CYAN, WHITE, 0.5), 3, 0.8 * a, closed=True)
    for k in (-1, 0, 1):
        for sd in (-1, 1):
            neon([(x + sd * 8 * s, y + k * 8 * s), (x + sd * 26 * s, y + k * 10 * s + 12 * s)], AMBER, 3, 0.8 * a)
    b = ell(x, y + 4 * s, 13 * s, 22 * s, rot=ang)
    solid(b, INK, a); neon(b, AMBER, 4, a, closed=True)
    h_ = circ(x, y - 20 * s, 10 * s, 18); solid(h_, INK, a); neon(h_, AMBER, 4, a, closed=True)
    for sd in (-1, 1): neon(circ(x + sd * 5 * s, y - 22 * s, 3.5 * s, 8), MAG, 3, a, closed=True)

def ripple(x, y, age, a=1.0):
    if age < 0 or age > 0.9: return
    for k in range(3):
        u = age - k * 0.12
        if 0 < u < 0.7:
            neon(circ(x, y, 14 + 230 * eout(u / 0.7)), CYAN, 4, a * (1 - u / 0.7) * 0.9, closed=True)

# ---------------- 7-segment counter ----------------
SEGS = {0: "abcdef", 1: "bc", 2: "abged", 3: "abgcd", 4: "fgbc", 5: "afgcd", 6: "afgedc", 7: "abc", 8: "abcdefg", 9: "abcdfg"}
def digit(dv, x, y, h, col, a=1.0, ghost=0.12):
    w = h * 0.52; g = h * 0.06; sl = 0.1
    def P(px, py): return (x + px - py * sl, y + py)
    seg = {"a": [P(-w / 2 + g, -h / 2), P(w / 2 - g, -h / 2)], "d": [P(-w / 2 + g, h / 2), P(w / 2 - g, h / 2)],
           "g": [P(-w / 2 + g, 0), P(w / 2 - g, 0)],
           "b": [P(w / 2, -h / 2 + g), P(w / 2, -g)], "c": [P(w / 2, g), P(w / 2, h / 2 - g)],
           "f": [P(-w / 2, -h / 2 + g), P(-w / 2, -g)], "e": [P(-w / 2, g), P(-w / 2, h / 2 - g)]}
    on = SEGS.get(dv, "")
    lw = max(6, h * 0.085)
    for k, pts in seg.items():
        if k in on: neon(pts, col, lw, a)
        else: neon(pts, mix(GLASS, col, 0.25), lw, ghost * a * 4, glow=0.0)
def counter(x, y, val, flash=0.0, h=150, a=1.0, label="TOUCHES"):
    bw, bh = int(h * 0.95), int(h * 1.55)
    glass_box(int(x - bw / 2), int(y - bh / 2), int(x + bw / 2), int(y + bh / 2), 26, AMBER, a, 5)
    digit(val, x, y - h * 0.08, h, mix(AMBER, WHITE, 0.5 * flash), a)
    text(F.img, label, "mo", max(20, int(h * 0.17)), x, y + bh / 2 - h * 0.17, mix(AMBER, WHITE, 0.4), a)

# ---------------- narration ----------------
LINES = spec["lines"]
voice, words, total = narrate(spec, lead=0.08)
def kw(ln, word, after=0):
    for i in range(ln["_w0"] + after, ln["_w1"]):
        if word.lower() in words[i][0].lower().strip(".,?!"): return words[i][1] - ln["_s"]
    return 0.0
def wt(ln, k): return words[min(ln["_w0"] + k, ln["_w1"] - 1)][1] - ln["_s"]
def dur(ln): return ln["_se"] - ln["_s"]
SC = {ln["scene"]["type"]: ln for ln in LINES}
def line_at(t):
    cur = LINES[0]
    for ln in LINES:
        if ln["_s"] <= t: cur = ln
    return cur

def count_at(evts, lt, base):
    v = base; fl = 0.0
    for et in evts:
        if lt >= et: v += 1; fl = max(0.0, 1 - (lt - et) / 0.35)
    return v, fl

# ---------------- scenes ----------------
TC = (540, 1180)
def s_hook(lt, t, ln):
    side_plants(t)
    trap(TC[0], TC[1], 330, 1.25 + 0.06 * math.sin(t * 2), t, rot=0.03 * math.sin(t * 1.3))
    counter(870, 820, 5, flash=0.5 + 0.5 * math.sin(t * 8) ** 2, h=130)
    headin("THIS PLANT", 128, 250, lt, -1, LIME)
    headin("CAN COUNT", 116, 410, lt, -1, PALE)
    headin("TO FIVE.", 116, 560, lt, -1, AMBER)

def s_tease(lt, t, ln):
    side_plants(t, 0.3)
    trap(TC[0], 1260, 250, 1.1, t, dim=0.45)
    steps = [0.1 + 0.22 * k for k in range(5)]
    v = 0; fl = 0.0
    for k, st in enumerate(steps):
        if lt >= st: v = k + 1; fl = max(0.0, 1 - (lt - st) / 0.2)
    counter(540, 770, v, fl, h=200)
    q = seq(lt, steps[-1] + 0.3, 0.2)
    if q > 0: neon_text("?", 150, 760, 640, MAG, q * (0.75 + 0.25 * math.sin(t * 9)))
    headin("WAIT FOR", 112, 250, lt, -1, PALE)
    headin("NUMBER FIVE", 112, 400, lt, 0.25, MAG)

def s_hairs(lt, t, ln):
    tips = trap(540, 1260, 430, 1.15, t)
    th = kw(ln, "trigger") - 0.1
    for (sd, k), (x, y) in tips.items():
        u = seq(lt, th + 0.08 * (k + 3 * (sd > 0)), 0.25)
        if u > 0:
            neon(circ(x, y, 30 + 6 * math.sin(t * 7 + k)), CYAN, 4, u * 0.9, closed=True)
    if seq(lt, th + 0.3, 0.2) > 0:
        tag("TRIGGER HAIRS", 300, 760, CYAN, 30, seq(lt, th + 0.3, 0.2))
        tag("3 PER SIDE", 790, 760, CYAN, 30, seq(lt, kw(ln, "each") - 0.1, 0.2))
    headin("3 TRIGGER HAIRS", 96, 260, lt, -1, CYAN, 960)
    headin("ON EACH SIDE", 96, 400, lt, 0.25, PALE, 960)

def fly_path(lt, t_land, tip, start):
    u = seq(lt, t_land - 0.9, 0.9)
    x = start[0] + (tip[0] - start[0]) * ease(u) + 30 * math.sin(lt * 5) * (1 - u)
    y = start[1] + (tip[1] - start[1]) * ease(u) - 120 * math.sin(np.pi * u)
    return x, y - 26 * u

def s_one(lt, t, ln):
    side_plants(t, 0.3)
    ttouch = kw(ln, "touch") + 0.05
    hl = {(1, 1)} if 0 <= lt - ttouch < 0.4 else None
    twitch = 0.04 * math.sin((lt - ttouch) * 30) * math.exp(-(lt - ttouch) * 5) if lt > ttouch else 0.0
    fr = (max(0.0, 1 - (lt - ttouch) / 0.5),) * 2 if lt > ttouch else (0.0, 0.0)
    tips = trap(540, 1240, 380, 1.15 + twitch, t, hl=hl, rim_flash=(0.0, fr[1]))
    tip = tips[(1, 1)]
    fx, fy = fly_path(lt, ttouch, tip, (1000, 640))
    fly(fx, fy, t, 1.15)
    ripple(tip[0], tip[1], lt - ttouch)
    v, f_ = count_at([ttouch], lt, 0)
    counter(150, 800, v, f_, h=150)
    tag("FALSE ALARM?", 740, 830, MAG, 32, seq(lt, kw(ln, "false") - 0.2, 0.2))
    headin("ONE TOUCH:", 112, 260, lt, -1, PALE)
    headin("NOTHING.", 130, 410, lt, max(0.1, kw(ln, "Nothing") - 0.15), MAG)

def s_snap(lt, t, ln):
    side_plants(t, 0.3)
    t2 = kw(ln, "second") + 0.1; tsn = kw(ln, "snaps") - 0.05
    close = ease(seq(lt, tsn, 0.12))
    ang = 1.15 * (1 - close) + 0.06 * close
    shake = 10 * math.sin(lt * 70) * math.exp(-(lt - tsn) * 8) if lt > tsn else 0.0
    # fly hops from the first hair to a second one; drawn before the trap so the shut lobes hide it
    tips0 = trap_tips(540, 1240, 380, 1.15)
    a0, b0 = tips0[(1, 1)], tips0[(-1, 1)]
    u = seq(lt, t2 - 0.6, 0.6)
    fx = a0[0] + (b0[0] - a0[0]) * ease(u); fy = a0[1] + (b0[1] - a0[1]) * ease(u) - 26 - 90 * math.sin(np.pi * u)
    if close < 0.85: fly(fx + shake, fy, t, 1.15)
    hl = {(-1, 1)} if 0 <= lt - t2 < 0.4 else None
    fr = max(0.0, 1 - (lt - t2) / 0.5) if lt > t2 else 0.0
    trap(540 + shake, 1240, 380, ang, t, hl=hl, rim_flash=(fr, fr))
    ripple(b0[0], b0[1], lt - t2)
    if lt > tsn:
        fa = max(0.0, 1 - (lt - tsn) / 0.25)
        F.img += fa * 40
        tag("SNAP!", 540, 760, LIME, 46, seq(lt, tsn, 0.1))
    v, f_ = count_at([t2], lt, 1)
    counter(150, 800, v, f_, h=150)
    headin("TWO TOUCHES:", 104, 260, lt, -1, PALE)
    headin("IT SHUTS!", 130, 410, lt, max(0.1, tsn - 0.1), LIME)

_TT = {}
def trap_tips(cx, cy, R, ang):
    key = (cx, cy, R, ang)
    if key not in _TT:
        tips = {}
        for side in (-1, 1):
            da = -math.pi / 2 + side * ang / 2
            s, lip, back, d, n = lobe_geom(cx, cy, R, da, side)
            for k, ss in enumerate((0.3, 0.5, 0.7)):
                b = lip[int(ss * 33)] + n * (0.4 * R * bulge(ss) * 0.2)
                e = b - n * (R * 0.17) + d * R * 0.02
                tips[(side, k)] = (float(e[0]), float(e[1]))
        _TT[key] = tips
    return _TT[key]

def s_five(lt, t, ln):
    side_plants(t, 0.3)
    ev = [kw(ln, "keeps"), kw(ln, "counting"), kw(ln, "touches")]
    tg = kw(ln, "digestive") - 0.1
    glands = ease(seq(lt, tg, 0.6))
    jig = sum(6 * math.sin((lt - e) * 40) * math.exp(-(lt - e) * 7) for e in ev if lt > e)
    fr = max([max(0.0, 1 - (lt - e) / 0.4) for e in ev if lt > e] + [0.0])
    trap(540 + jig, 1240, 380, 0.06, t, rim_flash=(fr, fr), glands=glands)
    for e in ev: ripple(540, 1040, lt - e, 0.7)
    v, f_ = count_at(ev, lt, 2)
    counter(150, 820, v, f_ if v < 5 else max(f_, 0.5 + 0.5 * math.sin(t * 10) ** 2), h=150)
    if glands > 0:
        tag("DIGESTION: ON", 760, 830, AMBER, 32, glands)
        for k in range(6):
            age = (t * 0.7 + k / 6) % 1
            neon(circ(470 + k * 28, 1000 - age * 160, 6 + 6 * age, 12), AMBER, 3, glands * (1 - age), closed=True)
    headin("AT FIVE:", 120, 260, lt, -1, AMBER)
    headin("DINNER TIME", 112, 410, lt, max(0.1, tg - 0.2), MAG)

def s_end(lt, t, ln):
    t_it = wt(ln, 2) - 0.1; u = ease(seq(lt, t_it, 0.3))
    headin("SOUNDS FAKE?", 112, 280, lt, -1, PALE)
    x0, x1, y0, y1 = 280, 800, 650, 850
    glass_box(x0, y0, x1, y1, 100, mix(MAG, LIME, u), 1.0, 7)
    kx = x0 + 100 + (x1 - x0 - 200) * u; ky = (y0 + y1) / 2
    if u > 0.02:
        stamp(F.img, rr_mask(int(kx - x0 + 70), y1 - y0 - 28, 86), x0 + 14, y0 + 14, mix(GLASS, LIME, 0.35), min(1, u * 3))
    k_ = circ(kx, ky, 72); solid(k_, GLASS); neon(k_, LIME, 7, 1.0, closed=True)
    for j in range(16):
        th = j / 16 * 2 * np.pi + t * 0.5
        neon([(kx + 72 * math.cos(th), ky + 72 * math.sin(th)), (kx + 96 * math.cos(th), ky + 96 * math.sin(th))], LIME, 4, 0.9)
    neon([(kx - 40, ky), (kx + 40, ky)], MAG, 6, 1.0)
    dead = 1 - u
    fa = dead if u < 0.5 else (0.12 + 0.08 * (math.sin(t * 37) > 0.6))
    neon_text("FAKE", 84, 300, 960, MAG if u < 0.5 else mix(GLASS, MAG, 0.45), fa)
    neon_text("TRUE", 84, 780, 960, LIME, fl_on(lt, t_it + 0.05) if u > 0 else 0.15)
    headin("IT'S TRUE.", 120, 1150, lt, t_it + 0.3, LIME)
    if seq(lt, wt(ln, 4) - 0.15, 0.2) > 0: tag("FOLLOW FOR MORE", 540, 1330, AMBER, 46, seq(lt, wt(ln, 4) - 0.15, 0.2))

SCN = {"hook": s_hook, "tease": s_tease, "hairs": s_hairs, "one": s_one, "snap": s_snap, "five": s_five, "end": s_end}

# ---------------- music ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(114)
BPM = 92; BT = 60 / BPM
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def pluck(at, m_, g=0.02, d=0.9):
    x = np.arange(int(d * SR)) / SR; f = mf(m_)
    s = (np.sin(2 * np.pi * f * x) + 0.35 * np.sin(2 * np.pi * 2 * f * x) * np.exp(-x * 9) + 0.15 * np.sin(2 * np.pi * 5.02 * f * x) * np.exp(-x * 25)) * np.exp(-x * 4.5)
    place(music, at, (s * np.minimum(1, x * 800)).astype(np.float32), g)
def pad(at, notes, d, g=0.009):
    x = np.arange(int(d * SR)) / SR; env = np.minimum(1, x / 1.0) * np.minimum(1, (d - x) / 1.0); s = np.zeros_like(x)
    for m_ in notes:
        for dt in (-0.25, 0.25): s += np.sin(2 * np.pi * mf(m_) * (1 + dt / 100) * x)
    place(music, at, (s * env).astype(np.float32), g)
def sub(at, m_, g=0.05):
    x = np.arange(int(0.5 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * mf(m_) * x) * np.exp(-x * 6) * np.minimum(1, x * 200)).astype(np.float32), g)
def beep(at, m_, g=0.04):
    x = np.arange(int(0.25 * SR)) / SR
    s = np.sign(np.sin(2 * np.pi * mf(m_) * x)) * 0.3 + np.sin(2 * np.pi * mf(m_) * x)
    place(music, at, (s * np.exp(-x * 14) * np.minimum(1, x * 400)).astype(np.float32), g)
def clack(at, g=0.08):
    x = np.arange(int(0.25 * SR)) / SR
    nzz = rngm.normal(0, 1, len(x)) * np.exp(-x * 70)
    hum = np.sign(np.sin(2 * np.pi * 120 * x)) * np.exp(-x * 10) * 0.25
    place(music, at, (nzz + hum).astype(np.float32), g)
def snap(at, g=0.25):
    x = np.arange(int(0.4 * SR)) / SR
    s = rngm.normal(0, 1, len(x)) * np.exp(-x * 60) + np.sin(2 * np.pi * (70 + 120 * np.exp(-x * 25)) * x) * np.exp(-x * 10)
    place(music, at, s.astype(np.float32), g)
def buzz(at, d, g=0.012):
    x = np.arange(int(d * SR)) / SR; f = 210 + 18 * np.sin(2 * np.pi * 7 * x)
    s = (np.cumsum(f) / SR) % 1 * 2 - 1
    s = np.convolve(s, np.ones(4) / 4, mode="same")
    env = np.minimum(1, x / 0.1) * np.minimum(1, (d - x) / 0.15) * (0.7 + 0.3 * np.sin(2 * np.pi * 3 * x))
    place(music, at, (s * env).astype(np.float32), g)
def gurgle(at, g=0.03):
    x = np.arange(int(0.18 * SR)) / SR; f = 140 + 260 * x / 0.18
    place(music, at, (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * x / 0.18)).astype(np.float32), g)
CH = [[57, 60, 64], [53, 57, 60], [48, 52, 55], [55, 59, 62]]   # Am F C G
ARP = [0, 1, 2, 1, 2, 0, 1, 2]
k_ = 0
while k_ * BT < total + BT:
    tb_ = k_ * BT; bar = (k_ // 4) % 4
    if k_ % 4 == 0: pad(tb_, CH[bar], 4 * BT + 1.0)
    sub(tb_, CH[bar][0] - 24, 0.05 if k_ % 2 == 0 else 0.03)
    for e in range(2):
        m_ = CH[bar][ARP[(k_ * 2 + e) % 8]] + 12
        pluck(tb_ + e * BT / 2, m_, 0.013 if e else 0.017)
    k_ += 1
hx = np.arange(n) / SR
music += (np.sin(2 * np.pi * 120 * hx) + 0.4 * np.sin(2 * np.pi * 240 * hx)).astype(np.float32) * 0.0025
hook_hit(music, 0.3); clack(0.0, 0.05)
for i, ln in enumerate(LINES):
    if i > 0: whoosh(music, ln["_s"], 0.07, 0.3); clack(ln["_s"] + 0.02, 0.06)
NOTE = [72, 74, 76, 79, 81]
for k in range(5): beep(SC["tease"]["_s"] + 0.1 + 0.22 * k, NOTE[k], 0.03)
o = SC["one"]; to_ = o["_s"] + kw(o, "touch") + 0.05
buzz(o["_s"] + 0.1, max(0.3, to_ - o["_s"] - 0.1), 0.012); beep(to_, NOTE[0], 0.045)
s_ = SC["snap"]; t2_ = s_["_s"] + kw(s_, "second") + 0.1
buzz(s_["_s"] + max(0.0, kw(s_, "second") - 0.5), 0.6, 0.01); beep(t2_, NOTE[1], 0.045); snap(s_["_s"] + kw(s_, "snaps") - 0.05)
fv = SC["five"]
for k, w_ in enumerate(("keeps", "counting", "touches")): beep(fv["_s"] + kw(fv, w_), NOTE[2 + k], 0.045)
tg_ = fv["_s"] + kw(fv, "digestive")
for k in range(8): gurgle(tg_ + k * 0.28 + rngm.uniform(0, 0.1), 0.025)
en = SC["end"]; te_ = en["_s"] + wt(en, 2) - 0.1
clack(te_, 0.08); pluck(te_ + 0.25, 81, 0.035, 1.2); pluck(te_ + 0.33, 84, 0.03, 1.2); pluck(te_ + 0.41, 88, 0.03, 1.4)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.42)

# ---------------- captions / progress ----------------
groups = caption_groups(words, 3)
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 68
    def width(sz): return sum(font("so", sz).getlength(w_) for w_ in ws) + 24 * (len(ws) - 1)
    while width(size) > 840 and size > 44: size -= 4
    tw = width(size); bw = int(tw + 90); bh = int(size * 1.75)
    x0 = int(540 - bw / 2); y0 = int(CAP_Y - bh / 2)
    stamp(img, rr_mask(bw + 40, bh + 40, bh // 2 + 20), x0 - 20, y0 - 20, LIME, 0.07)
    stamp(img, rr_mask(bw, bh, bh // 2), x0, y0, (6, 18, 14), 0.95)
    m, mx0, my0 = linem(rr_pts(x0, y0, x0 + bw, y0 + bh, bh // 2), 4, True)
    stamp(img, m, mx0, my0, LIME, 0.95)
    x = 540 - tw / 2
    for i, w_ in zip(g, ws):
        wl = font("so", size).getlength(w_); act = words[i][1] <= t < words[i][2]
        if act: stamp(img, rr_mask(int(wl + 24), int(size * 1.22), 14), int(x - 12), int(CAP_Y - size * 0.61), LIME)
        text(img, w_, "so", size, x, CAP_Y + 2, INK if act else WHITE, anchor="lm")
        x += wl + 24

def progress(img, t):
    pr = min(1.0, t / total); y0 = 1872
    stamp(img, rr_mask(960, 8, 4), 60, y0 - 4, (30, 60, 50))
    px = int(60 + 960 * pr)
    if px > 66:
        stamp(img, rr_mask(px - 60, 8, 4), 60, y0 - 4, LIME)
        stamp(img, rr_mask(px - 60 + 24, 24, 12), 48, y0 - 12, LIME, 0.18)
    for r_, a_ in ((22, 0.18), (13, 0.5)):
        stamp(img, rr_mask(2 * r_, 2 * r_, r_), px - r_, y0 - r_, LIME, a_)
    stamp(img, rr_mask(12, 12, 6), px - 6, y0 - 6, WHITE)

# ---------------- frame ----------------
def bloom(E):
    s = cv2.resize(E, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(s, (0, 0), 3) * 1.3 + cv2.GaussianBlur(s, (0, 0), 11) * 1.1
    return cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR) * 255

def scene_img(ln, lt, t):
    F.img = BG.copy() + fog(t); F.E = np.zeros((H, W, 3), np.float32)
    if ln["scene"]["type"] not in ("end",): planter()
    SCN[ln["scene"]["type"]](lt, t, ln)
    return F.img + bloom(F.E)

TR = 0.35
_BGF = {}
def frame_img(t, fi):
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    img = scene_img(ln, lt, t)
    if i > 0 and lt < TR:
        base = BG + fog(t); u = lt / TR
        if u < 0.35:
            prev = LINES[i - 1]
            old = scene_img(prev, prev["_se"] - prev["_s"] + lt, t)
            k = 1 - u / 0.35; k = k * (0.6 + 0.4 * (int(lt * 60) % 2))
            img = base + (old - base) * k
        else:
            k = [0.25, 0.9, 0.35, 1.0, 0.7, 1.0][min(5, int((u - 0.35) / 0.65 * 6))]
            img = base + (img - base) * k
    caption(img, t)
    progress(img, t)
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
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
