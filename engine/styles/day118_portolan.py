"""Day 118 — LODESTONE PORTOLAN style (loggerhead sea turtles read Earth's magnetic field as a map).
A hand-inked medieval PORTOLAN sea chart on aged vellum where the magnetism itself is drawn in vermilion ink
(unlike day 40's hypsometric survey chart, day 67's telegraph engraving and day 85's linen postcards):
- ground: warm vellum (multi-scale stains, fibres, burnt edges, a fold cross) covered by the portolan RHUMB-LINE
  network radiating from a wind rose (8 main winds sepia, 8 half-winds verdigris, 16 quarter-winds vermilion) and a
  twisted-rope double neatline;
- stylised Atlantic chart: land as vellum with a verdigris/ochre coastal wash band and a sepia coast line,
  spaced IM Fell lettering, an engraved 32-point two-tone WIND ROSE;
- magnetism in vermilion ink: dipole field lines around an engraved globe with marching dashes, compass needles that
  swing (damped) to the true inclination, iron-filing strokes that align to a LODESTONE;
- original hatchling loggerhead sprites: top view (heart-shaped shell with vertebral/costal/marginal scutes,
  engraved hatch shading, paddling flippers) and side view for the "turtle dance" (head up, mouth open, spinning);
- type: IM Fell English SC headlines in sepia / vermilion with an ink-bleed shadow, IM Fell roman labels;
- cuts: the COMPASS SWEEP — the new sheet is revealed by a clockwise sector around the rose with an inked edge;
- captions: vellum RIBBON banner with notched tails, Young Serif sepia words, active word on a vermilion chip;
  progress = dotted sepia track with a tiny swimming turtle;
- ending: rope-framed cartouche switch whose knob is a dark lodestone; iron filings in the track go from chaos to
  aligned as it slides FAKE -> TRUE; dissolves into the hook.
Music: original D-minor sea-chart bed in 6/8 (reed-organ chords, plucked bass, harp arpeggio), ocean swell,
ship's-bell dings on cuts, needle ticks, water plops.
Usage: python3 engine/styles/day118_portolan.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

VEL = (236, 221, 186); VEL_L = (246, 236, 208); INK = (52, 33, 20); SEPIA = (96, 64, 38)
VERM = (190, 50, 32); VERD = (40, 118, 104); OCHRE = (192, 146, 62); SEA = (150, 182, 168)
SHELL = (150, 108, 64); FLIP = (92, 66, 44); CREAM = (252, 244, 226); STONE = (46, 44, 48)
CAP_Y = 1620

# ---------------- fonts / masks ----------------
_FC = {}
FF = {"sc": "IMFeENsc28P.ttf", "rm": "IMFeENrm28P.ttf", "ys": "YoungSerif-Regular.ttf"}
def font(k, s):
    s = int(s); key = (k, s)
    if key not in _FC: _FC[key] = ImageFont.truetype(os.path.join(FONTS, FF[k]), s)
    return _FC[key]

rng0 = np.random.default_rng(118)
_tex = cv2.GaussianBlur(rng0.random((H // 2, W // 2)).astype(np.float32), (0, 0), 1.2)
_tex = cv2.resize(_tex, (W, H))
INKTEX = (0.78 + 0.22 * (_tex - _tex.min()) / (_tex.max() - _tex.min())).astype(np.float32)

def stamp(img, m, x0, y0, col, a=1.0, ink=True):
    if a <= 0.003 or m is None: return
    x0 = int(round(x0)); y0 = int(round(y0)); h, w = m.shape
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    mm = m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    if ink: mm = mm * INKTEX[Y0:Y1, X0:X1]
    mm = mm[..., None] * a
    reg = img[Y0:Y1, X0:X1]
    reg[:] = reg * (1 - mm) + np.array(col, np.float32) * mm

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
def text(img, s, k, size, x, y, col, a=1.0, anchor="mm", maxw=None, ink=True):
    size = fit(s, k, size, maxw); m, ox, oy = tmask(s, k, size, anchor)
    stamp(img, m, x + ox, y + oy, col, a, ink)
    return font(k, size).getlength(s)
def seq(lt, a, d): return float(np.clip((lt - a) / max(d, 1e-6), 0, 1))

class F:
    img = None; t = 0.0

_BL = {}
def head(s, size, y, lt, at, col=INK, a=1.0, maxw=960, x=540):
    """IM Fell SC headline: ink-bleed shadow + letters that ink in (scale settle + alpha)."""
    u = seq(lt, at, 0.28)
    if u <= 0 or a <= 0: return
    size = fit(s, "sc", size, maxw)
    key = (s, size)
    if key not in _BL:
        m, ox, oy = tmask(s, "sc", size)
        _BL[key] = (cv2.GaussianBlur(m, (0, 0), size * 0.05), m, ox, oy)
    bl, m, ox, oy = _BL[key]
    sc = 1 + 0.18 * (1 - eout(u))
    if sc != 1:
        m2 = cv2.resize(m, None, fx=sc, fy=sc); b2 = cv2.resize(bl, None, fx=sc, fy=sc)
        ox2, oy2 = ox * sc, oy * sc
    else: m2, b2, ox2, oy2 = m, bl, ox, oy
    stamp(F.img, b2, x + ox2 + 5, y + oy2 + 6, SEPIA, 0.28 * u * a)
    stamp(F.img, m2, x + ox2, y + oy2, col, u * a)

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
def fill(pts, col, a=1.0, img=None):
    m, x0, y0 = polym(pts); stamp(F.img if img is None else img, m, x0, y0, col, a); return m, x0, y0
def line(pts, col, w=3, a=1.0, closed=False, img=None):
    m, x0, y0 = linem(pts, w, closed); stamp(F.img if img is None else img, m, x0, y0, col, a)
def ell(x, y, rx, ry, a0=0.0, a1=2 * np.pi, n=64):
    th = np.linspace(a0, a1, n); return np.stack([x + rx * np.cos(th), y + ry * np.sin(th)], 1)
def dashed(P, col, w=3, a=1.0, dash=18, gap=12, off=0.0, upto=1.0):
    P = np.asarray(P, np.float32); d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    L = d[-1] * upto; s = -off % (dash + gap) - (dash + gap)
    while s < L:
        a0, a1 = max(0, s), min(L, s + dash)
        if a1 > a0:
            xs = np.interp(np.linspace(a0, a1, 6), d, P[:, 0]); ys = np.interp(np.linspace(a0, a1, 6), d, P[:, 1])
            line(np.stack([xs, ys], 1), col, w, a)
        s += dash + gap
def point_at(P, u):
    P = np.asarray(P, np.float32); d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    s = d[-1] * np.clip(u, 0, 1); x = np.interp(s, d, P[:, 0]); y = np.interp(s, d, P[:, 1])
    s2 = min(d[-1], s + 4); x2 = np.interp(s2, d, P[:, 0]); y2 = np.interp(s2, d, P[:, 1])
    return x, y, math.atan2(y2 - y, x2 - x)
def smooth(P, n=12):
    P = np.asarray(P, np.float32); out = []
    Q = np.vstack([P[0], P, P[-1]])
    for i in range(1, len(Q) - 2):
        p0, p1, p2, p3 = Q[i - 1], Q[i], Q[i + 1], Q[i + 2]
        for k in range(n):
            t = k / n
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-1]); return np.array(out)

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

def label(s, x, y, size=40, col=INK, a=1.0, box=True):
    """IM Fell roman label in a small vellum cartouche with a double hairline."""
    if a <= 0.01: return
    tw = font("rm", size).getlength(s); w = int(tw + size * 1.2); h = int(size * 1.6)
    x0, y0 = int(x - w / 2), int(y - h / 2)
    if box:
        stamp(F.img, rr_mask(w, h, 6), x0, y0, VEL_L, 0.95 * a, ink=False)
        line(rr_pts(x0, y0, x0 + w, y0 + h, 6, 3), SEPIA, 2, a, closed=True)
        line(rr_pts(x0 + 5, y0 + 5, x0 + w - 5, y0 + h - 5, 4, 3), SEPIA, 1, 0.7 * a, closed=True)
    text(F.img, s, "rm", size, x, y + size * 0.04, col, a)

# ---------------- vellum ground + rhumb lines ----------------
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
def _fbm(oct_=6, seed=1):
    r = np.random.default_rng(seed); acc = np.zeros((H, W), np.float32); amp = 1.0; tot = 0
    for o in range(oct_):
        s = 2 ** (o + 2)
        n = r.random((s * 2 + 1, s + 1)).astype(np.float32)
        acc += cv2.resize(n, (W, H), interpolation=cv2.INTER_CUBIC) * amp; tot += amp; amp *= 0.55
    return acc / tot
st = _fbm(6, 3); st = (st - st.mean()) / st.std()
BG = np.empty((H, W, 3), np.float32); BG[:] = VEL
BG -= np.clip(st, -3, 3)[..., None] * np.array([7, 8, 9], np.float32)
blot = np.clip(_fbm(4, 9) - 0.62, 0, 1) * 4
BG -= blot[..., None] * np.array([18, 24, 30], np.float32)
fib = cv2.GaussianBlur(rng0.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.8)
fib = cv2.blur(fib, (9, 1))
BG += fib[..., None] * 5
edge = np.minimum.reduce([xx, W - 1 - xx, yy, H - 1 - yy])
burn = np.clip(1 - edge / 110, 0, 1) ** 2 * (0.7 + 0.6 * _fbm(3, 5))
BG *= (1 - 0.35 * burn)[..., None]
BG -= (burn ** 2)[..., None] * np.array([10, 18, 26], np.float32)
for fx, vert in ((540, True), (1010, False)):
    d = (xx - fx) if vert else (yy - fx)
    BG += (np.exp(-(d / 2.2) ** 2) * 14 - np.exp(-((d - 6) / 7) ** 2) * 9)[..., None]
vig = 1 - 0.22 * np.clip(((xx - 540) / 760) ** 2 + ((yy - 960) / 1200) ** 2, 0, 1)
BG *= vig[..., None]

# chart projection (stylised Atlantic)
def P(lon, lat): return (40 + (lon + 100) * 8.93, 1190 - (lat + 2) * 11.6)
def PL(pts): return np.array([P(a, b) for a, b in pts], np.float32)
ROSE_C = P(-42, 30)

def _rhumbs(img, cx, cy, a=1.0):
    for k in range(32):
        th = -math.pi / 2 + k * math.pi / 16
        col, w, al = ((INK, 2, 0.32) if k % 4 == 0 else (VERD, 2, 0.30) if k % 2 == 0 else (VERM, 1, 0.30))
        p2 = (cx + 2400 * math.cos(th), cy + 2400 * math.sin(th))
        m = np.zeros((H, W), np.uint8)
        cv2.line(m, (int(cx * 4), int(cy * 4)), (int(p2[0] * 4), int(p2[1] * 4)), 255, w, cv2.LINE_AA, 2)
        stamp(img, m.astype(np.float32) / 255, 0, 0, col, al * a)
_rhumbs(BG, *ROSE_C)
for cx, cy in ((-260, 260), (1340, 1620)):
    for k in range(0, 32, 2):
        th = -math.pi / 2 + k * math.pi / 16
        m = np.zeros((H, W), np.uint8)
        cv2.line(m, (int(cx * 4), int(cy * 4)), (int((cx + 2600 * math.cos(th)) * 4), int((cy + 2600 * math.sin(th)) * 4)), 255, 1, cv2.LINE_AA, 2)
        stamp(BG, m.astype(np.float32) / 255, 0, 0, (INK, VERD)[(k // 2) % 2], 0.16)
# twisted-rope double neatline
def _neat(img):
    for ins, w in ((34, 3), (62, 2)):
        line(rr_pts(ins, ins, W - ins, H - ins, 4, 2), INK, w, 0.8, closed=True, img=img)
    per = []
    x0, y0, x1, y1 = 48, 48, W - 48, H - 48
    for s in np.arange(0, 2 * (x1 - x0 + y1 - y0), 16):
        L1, L2, L3 = x1 - x0, x1 - x0 + y1 - y0, 2 * (x1 - x0) + y1 - y0
        if s < L1: p, n = (x0 + s, y0), (0, 1)
        elif s < L2: p, n = (x1, y0 + s - L1), (-1, 0)
        elif s < L3: p, n = (x1 - (s - L2), y1), (0, -1)
        else: p, n = (x0, y1 - (s - L3)), (1, 0)
        t_ = (-n[1], n[0])
        a_ = (p[0] - 8 * n[0] - 6 * t_[0], p[1] - 8 * n[1] - 6 * t_[1]); b_ = (p[0] + 8 * n[0] + 6 * t_[0], p[1] + 8 * n[1] + 6 * t_[1])
        line([a_, b_], SEPIA, 3, 0.75, img=img)
_neat(BG)
del yy, xx, st, blot, fib, edge, burn, vig

HATCH = np.zeros((H, W), np.float32)
_hx, _hy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
HATCH = np.clip(1.6 - np.abs(((_hx + _hy) % 9) - 4.5), 0, 1).astype(np.float32)
del _hx, _hy

# ---------------- land & chart layer ----------------
NA = [(-140, 60), (-58, 60), (-56, 52), (-60, 47), (-66, 44), (-70, 42), (-70, 41.5), (-74, 40.5), (-76, 37), (-75.5, 35.2),
      (-78, 34), (-81, 31.5), (-81, 30), (-80, 27), (-80.2, 25.3), (-81, 25.2), (-82.5, 27.5), (-83, 29), (-85, 29.8),
      (-89, 30.3), (-90, 29), (-94, 29.5), (-97, 27.8), (-97.5, 24), (-97.7, 21.5), (-96, 19), (-94, 18.2), (-91, 18.7),
      (-90.5, 21), (-87, 21.5), (-87.5, 18), (-88.2, 16), (-84, 15), (-83.3, 11), (-81.5, 9), (-79.5, 9.5), (-77, 8),
      (-75, 11), (-71, 12), (-68, 10.5), (-62, 10.7), (-60, 8.5), (-55, 6), (-51, 4), (-50, 1.5), (-48, -1), (-47, -4), (-40, -5), (-35, -8), (-36, -30), (-140, -30)]
EU = [(40, 60), (40, 56), (14, 56), (8, 54.5), (4.5, 52), (1.5, 50.5), (-1.5, 48.8), (-4.5, 48.2), (-2, 47), (-1.2, 45), (-1.8, 43.4), (-8, 43.7),
      (-9.2, 43), (-8.8, 41), (-9.5, 38.7), (-8.9, 37), (-6.2, 36.5), (-5.6, 36), (-6, 35.5), (-9.8, 31), (-9.8, 29.5), (-13, 27.5),
      (-16, 24), (-17, 21), (-16.5, 19), (-17.5, 14.7), (-16.7, 12.5), (-15, 11), (-13.2, 9), (-11.5, 7), (-7.5, 4.4), (-4, 5.2),
      (0, 5.5), (2, 6.3), (5, 5), (8, 4.5), (10, 2), (14, -4), (12, -30), (40, -30)]
UK = [(-5.7, 50.1), (1.4, 51.2), (1.7, 52.8), (0, 53.6), (-1.6, 55.5), (-3, 58), (-5.5, 58.5), (-5, 55), (-3.1, 54.2), (-4.8, 52.5), (-5.2, 51.7)]
IE = [(-10, 51.6), (-6.2, 52.2), (-6, 54), (-7.5, 55.3), (-10, 54.2)]
CU = [(-85, 21.8), (-82, 23.1), (-77.5, 21.8), (-74.2, 20.2), (-77.5, 19.9), (-80, 21.6), (-84.9, 21.6)]
HI = [(-74.4, 18.4), (-72.8, 19.9), (-68.4, 19), (-68.5, 18.2), (-71.5, 17.6)]
PR = [(-67.2, 18.5), (-65.6, 18.4), (-65.7, 18), (-67.2, 18)]
LANDS = [NA, EU, UK, IE, CU, HI, PR]

def _chart():
    img = BG.copy()
    lm = np.zeros((H, W), np.uint8)
    for L in LANDS:
        cv2.fillPoly(lm, [np.round(PL(L) * 4).astype(np.int32)], 255, cv2.LINE_AA, 2)
    lm = lm.astype(np.float32) / 255
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    inner = cv2.GaussianBlur(lm - cv2.erode(lm, ker), (0, 0), 3)
    # land: slightly lighter vellum, coastal wash band (verdigris on the Americas, ochre on the Old World)
    xs = np.arange(W, dtype=np.float32)[None, :]
    wash = np.where(xs < 560, 0, 1)[..., None] * np.array(OCHRE, np.float32) + np.where(xs < 560, 1, 0)[..., None] * np.array(VERD, np.float32)
    img = img * (1 - 0.06 * lm[..., None]) + np.array(VEL_L, np.float32) * 0.06 * lm[..., None]
    a_ = (inner * 0.55)[..., None]
    img = img * (1 - a_) + wash * a_
    # sea side: two thin waterlines offset from the coast
    for d_, al in ((7, 0.35), (15, 0.18)):
        ker2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d_ + 1, 2 * d_ + 1))
        dil = cv2.dilate(lm, ker2); ring = np.clip(dil - cv2.dilate(lm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d_ - 1, 2 * d_ - 1))), 0, 1)
        stamp(img, ring, 0, 0, SEPIA, al)
    for L in LANDS: line(PL(L), INK, 3, 0.9, closed=True, img=img)
    # inland pictograms: little hills on land
    r = np.random.default_rng(7)
    for _ in range(70):
        lon, lat = r.uniform(-100, 14), r.uniform(8, 58)
        x, y = P(lon, lat)
        if 0 < x < W and 0 < y < H and lm[int(y), int(x)] > 0.99 and lm[max(0, int(y) - 30):int(y) + 30, max(0, int(x) - 30):int(x) + 30].min() > 0.99:
            line([(x - 14, y + 6), (x - 4, y - 8), (x + 2, y - 2), (x + 8, y - 10), (x + 16, y + 6)], SEPIA, 2, 0.55, img=img)
    for s, lon, lat, sz in (("OCEANVS", -46, 44, 46), ("ATLANTICVS", -40, 38.6, 46)):
        x, y = P(lon, lat); sp = " ".join(s)
        text(img, sp, "rm", sz, x, y, SEPIA, 0.55)
    ys = np.arange(H, dtype=np.float32)[:, None, None]
    fm = np.clip((ys - 560) / 70, 0, 1) * np.clip((1250 - ys) / 80, 0, 1)
    img = BG * (1 - fm) + img * fm
    return img, lm
CHART, LANDM = _chart()

# ---------------- wind rose ----------------
def rose(cx, cy, R, rot=0.0, a=1.0, img=None):
    img = F.img if img is None else img
    for rr_, w in ((1.0, 3), (0.93, 2), (0.36, 2)):
        line(ell(cx, cy, R * rr_, R * rr_, n=120), INK, w, a, closed=True, img=img)
    for k in range(64):
        th = rot + k * math.pi / 32; l0 = 0.93 if k % 2 else 0.88
        line([(cx + R * l0 * math.cos(th), cy + R * l0 * math.sin(th)), (cx + R * math.cos(th), cy + R * math.sin(th))], INK, 2, a, img=img)
    for k in range(32):
        lvl = 0 if k % 4 == 0 else 1 if k % 2 == 0 else 2
        if lvl != 2: continue
        _pt(img, cx, cy, R * 0.62, R * 0.05, rot - math.pi / 2 + k * math.pi / 16, VERM, a)
    for k in range(32):
        if k % 4 == 2: _pt(img, cx, cy, R * 0.78, R * 0.075, rot - math.pi / 2 + k * math.pi / 16, VERD, a)
    for k in range(32):
        if k % 4 == 0: _pt(img, cx, cy, R * (1.08 if k == 0 else 0.98), R * 0.12, rot - math.pi / 2 + k * math.pi / 16, INK, a)
    fill(ell(cx, cy, R * 0.07, R * 0.07, n=30), VERM, a, img=img)
    line(ell(cx, cy, R * 0.07, R * 0.07, n=30), INK, 2, a, closed=True, img=img)
    th = rot - math.pi / 2
    nx, ny = cx + R * 1.2 * math.cos(th), cy + R * 1.2 * math.sin(th)
    # fleur tip: small trefoil at north
    for dx in (-1, 0, 1):
        fill(ell(nx + dx * R * 0.06, ny + (0.02 if dx else -0.03) * R, R * 0.045, R * 0.07, n=24), VERM, a, img=img)
def _pt(img, cx, cy, L, w, th, col, a):
    c, s = math.cos(th), math.sin(th); px, py = -s, c
    tip = (cx + L * c, cy + L * s); l_ = (cx + w * px, cy + w * py); r_ = (cx - w * px, cy - w * py)
    fill([(cx, cy), l_, tip], col, a, img=img); fill([(cx, cy), r_, tip], VEL_L, a, img=img)
    line([l_, tip, r_, (cx, cy), l_], INK, 2, a, img=img); line([(cx, cy), tip], INK, 1, a, img=img)

# ---------------- turtle sprites ----------------
def _xf(pts, cx, cy, s, ang, sx=1.0):
    P_ = np.asarray(pts, np.float32) * s; P_[:, 0] *= sx
    c, s_ = math.cos(ang), math.sin(ang)
    return np.stack([cx + P_[:, 0] * c - P_[:, 1] * s_, cy + P_[:, 0] * s_ + P_[:, 1] * c], 1)
_th = np.linspace(0, 2 * np.pi, 80, endpoint=False)
_SHX = 0.38 * np.sin(_th) * (1 - 0.2 * np.clip(-np.cos(_th), 0, 1) ** 2)
_SHY = -0.44 * np.cos(_th) * np.where(np.cos(_th) > 0, 1.0, 1.12) + 0.03
SHELL_PTS = np.stack([_SHX, _SHY], 1)
def _paddle(L, w, base_w):
    u = np.linspace(0, 1, 14)
    top = np.stack([u * L, -base_w * (1 - u) - w * np.sin(np.pi * u) ** 0.8 * (1 - u * 0.6)], 1)
    bot = np.stack([u * L, base_w * (1 - u) + w * 0.5 * np.sin(np.pi * u) * (1 - u)], 1)
    return np.vstack([top, bot[::-1]])
FRONT = _paddle(0.6, 0.11, 0.07); REAR = _paddle(0.2, 0.06, 0.05)
def _limb(shape, bx, by, ang, side):
    c, s = math.cos(ang), math.sin(ang)
    pts = shape.copy(); pts[:, 1] *= side
    return np.stack([bx + pts[:, 0] * c - pts[:, 1] * s, by + pts[:, 0] * s + pts[:, 1] * c], 1)

def turtle_top(cx, cy, s, ang, ph, a=1.0):
    """Hatchling loggerhead, top view, heading = ang (radians, 0 = up). ph drives the flipper stroke."""
    sw = math.sin(ph); A = ang
    parts = []
    for side in (-1, 1):
        fa = side * (math.radians(-10) + math.radians(38) * sw) + (0 if side > 0 else math.pi)
        parts.append(_limb(FRONT, side * 0.22, -0.2, fa + side * math.radians(18), side))
        ra = side * (math.radians(40) + math.radians(14) * sw) + (0 if side > 0 else math.pi)
        parts.append(_limb(REAR, side * 0.19, 0.3, ra, -side))
    for pp in parts:
        Q = _xf(pp, cx, cy, s, A); fill(Q, FLIP, a); line(Q, INK, max(2, s * 0.007), a, closed=True)
    tail = _xf([(-0.03, 0.46), (0.03, 0.46), (0, 0.56)], cx, cy, s, A); fill(tail, FLIP, a)
    hd = _xf(ell(0, -0.55, 0.11, 0.13, n=40), cx, cy, s, A); fill(hd, (118, 86, 56), a); line(hd, INK, max(2, s * 0.007), a, closed=True)
    for ex in (-0.065, 0.065):
        e = _xf(ell(ex, -0.6, 0.022, 0.026, n=16), cx, cy, s, A); fill(e, INK, a)
    sh = _xf(SHELL_PTS, cx, cy, s, A)
    m, x0, y0 = fill(sh, SHELL, a)
    if m is not None:
        # engraved hatching on the shaded (lower-right) half
        hh, ww = m.shape; gy, gx = np.mgrid[0:hh, 0:ww].astype(np.float32)
        g = np.clip(((gx + x0 - cx) * 0.7 + (gy + y0 - cy) * 0.7) / (s * 0.3) + 0.1, 0, 1)
        stamp(F.img, m * g * HATCH[y0:y0 + hh, x0:x0 + ww], x0, y0, INK, 0.5 * a)
        stamp(F.img, m * np.clip(1 - ((gx + x0 - cx + s * 0.12) ** 2 + (gy + y0 - cy + s * 0.16) ** 2) / (s * 0.12) ** 2, 0, 1), x0, y0, (214, 176, 122), 0.5 * a)
    lw = max(2, s * 0.006)
    mar = _xf(SHELL_PTS * 0.82, cx, cy, s, A); line(mar, INK, lw, a, closed=True)
    for k in range(0, 80, 5):
        line(_xf([SHELL_PTS[k] * 0.82, SHELL_PTS[k]], cx, cy, s, A), INK, lw * 0.8, a)
    vy = [-0.3, -0.15, 0.0, 0.15, 0.29]
    for k in range(len(vy) - 1):
        y0_, y1_ = vy[k], vy[k + 1]
        hx = [(-0.07, y0_ + 0.02), (0.07, y0_ + 0.02), (0.1, (y0_ + y1_) / 2), (0.07, y1_), (-0.07, y1_), (-0.1, (y0_ + y1_) / 2)]
        line(_xf(hx, cx, cy, s, A), INK, lw, a, closed=True)
        for side in (-1, 1):
            line(_xf([(side * 0.1, (y0_ + y1_) / 2), (side * 0.29, (y0_ + y1_) / 2 + 0.01 * k)], cx, cy, s, A), INK, lw, a)
    # keel ridges of a hatchling
    line(_xf([(0, -0.31), (0, 0.29)], cx, cy, s, A), (214, 176, 122), lw * 0.8, 0.6 * a)
    line(sh, INK, max(2.5, s * 0.009), a, closed=True)

def turtle_side(cx, cy, s, tilt, sx, ph, mouth=0.0, a=1.0):
    """Side view (head toward +x before tilt). sx in [-1,1] squashes/mirrors horizontally for the spin."""
    def X(pts):
        Q = np.asarray(pts, np.float32).copy(); Q[:, 1] *= sx
        return _xf(Q, cx, cy, s, tilt)
    sw = math.sin(ph)
    fr = _limb(FRONT * [1.0, 1.0], 0.22, 0.05, math.radians(60 + 50 * sw), 1)
    rr = _limb(REAR * [1.4, 1.2], -0.3, 0.06, math.radians(120 - 25 * sw), 1)
    for pp in (rr, fr):
        Q = X(pp); fill(Q, FLIP, a); line(Q, INK, 3, a, closed=True)
    u = np.linspace(0, np.pi, 40)
    dome = np.stack([-0.46 * np.cos(u), -0.3 * np.sin(u) ** 0.85], 1)
    plast = np.stack([np.linspace(0.46, -0.46, 20), 0.07 * np.sin(np.linspace(0, np.pi, 20))], 1)
    # neck + head
    neck = X([(0.36, -0.08), (0.56, -0.12), (0.6, 0.02), (0.38, 0.06)]); fill(neck, (118, 86, 56), a)
    hx, hy = 0.66, -0.06
    mo = 0.06 * mouth
    headp = [(hx - 0.1, hy - 0.09), (hx + 0.06, hy - 0.1), (hx + 0.15, hy - 0.03), (hx + 0.16, hy - mo * 0.3), (hx + 0.02, hy + 0.01 - mo * 0.2),
             (hx + 0.15, hy + 0.03 + mo), (hx + 0.1, hy + 0.08 + mo * 0.5), (hx - 0.08, hy + 0.08)]
    Hq = X(headp); fill(Hq, (118, 86, 56), a); line(Hq, INK, 3, a, closed=True)
    if mouth > 0.1: fill(X([(hx + 0.02, hy + 0.01 - mo * 0.2), (hx + 0.15, hy - mo * 0.3), (hx + 0.15, hy + 0.03 + mo)]), (150, 60, 50), a)
    e = X(ell(hx + 0.05, hy - 0.045, 0.022, 0.022, n=14)); fill(e, INK, a)
    sh = X(np.vstack([dome, plast])); m, x0, y0 = fill(sh, SHELL, a)
    if m is not None:
        hh, ww = m.shape
        stamp(F.img, m * HATCH[y0:y0 + hh, x0:x0 + ww], x0, y0, INK, 0.25 * a)
    for k in (-0.3, -0.1, 0.1, 0.3):
        line(X([(k, 0.0), (k * 1.05, -0.27 * math.sqrt(max(0, 1 - (k / 0.46) ** 2)) - 0.02)]), INK, 2, a)
    line(X(np.stack([-0.4 * np.cos(u), -0.25 * np.sin(u) ** 0.85], 1)), INK, 2, 0.7 * a)
    line(X(np.stack([np.linspace(-0.46, 0.46, 12), np.zeros(12)], 1)), (214, 176, 122), 3, 0.8 * a)
    line(sh, INK, 4, a, closed=True)

# ---------------- narration ----------------
LINES = spec["lines"]
voice, words, total = narrate(spec, lead=0.08)
def kw(ln, word, after=0, nth=0):
    c = 0
    for i in range(ln["_w0"] + after, ln["_w1"]):
        if word.lower() in words[i][0].lower().strip(".,?!:"):
            if c == nth: return words[i][1] - ln["_s"]
            c += 1
    return 0.0
def wt(ln, k): return words[min(ln["_w0"] + k, ln["_w1"] - 1)][1] - ln["_s"]
SC = {ln["scene"]["type"]: ln for ln in LINES}
def line_at(t):
    cur = LINES[0]
    for ln in LINES:
        if ln["_s"] <= t: cur = ln
    return cur
def dur(ln): return ln["_se"] - ln["_s"]

# ---------------- magnetism helpers ----------------
def field_curves(cx, cy, R, Ls, side=1):
    out = []
    for L in Ls:
        lat0 = math.acos(min(1, math.sqrt(1 / L)))
        th = np.linspace(-lat0, lat0, 90)          # magnetic latitude along the line
        r = R * L * np.cos(th) ** 2
        out.append(np.stack([cx + side * r * np.cos(th), cy - r * np.sin(th)], 1))
    return out
def needle(x, y, L, ang, a=1.0):
    c, s = math.cos(ang), math.sin(ang); px, py = -s, c; w = L * 0.16
    tip = (x + L * c, y + L * s); tail = (x - L * c, y - L * s)
    fill([(x + w * px, y + w * py), tip, (x - w * px, y - w * py)], VERM, a)
    fill([(x + w * px, y + w * py), tail, (x - w * px, y - w * py)], INK, a)
    line([tip, (x + w * px, y + w * py), tail, (x - w * px, y - w * py), tip], INK, 2, a)
    fill(ell(x, y, w * 0.55, w * 0.55, n=16), OCHRE, a)
def damp(u, f=2.2, k=3.5): return 1 - math.exp(-k * u) * math.cos(f * 2 * math.pi * u)
def seal(x, y, r, s_, a=1.0, rot=-0.15):
    if a <= 0.01: return
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    rr_ = r * (1 + 0.06 * np.sin(th * 7) + 0.04 * np.sin(th * 3 + 1))
    fill(np.stack([x + rr_ * np.cos(th), y + rr_ * np.sin(th)], 1), (150, 30, 30), a)
    line(ell(x, y, r * 0.78, r * 0.78, n=60), (110, 18, 20), 3, a, closed=True)
    m, ox, oy = tmask(s_, "sc", int(r * 0.42))
    M = cv2.getRotationMatrix2D((m.shape[1] / 2, m.shape[0] / 2), math.degrees(-rot), 1.0)
    m = cv2.warpAffine(m, M, (m.shape[1], m.shape[0]))
    stamp(F.img, m, x - m.shape[1] / 2, y - m.shape[0] / 2, (236, 190, 170), a)

# ---------------- scenes ----------------
def s_hook(lt, t, ln):
    F.img = CHART.copy()
    # vermilion field lines sweeping across behind the turtle (flowing dashes)
    for k, L in enumerate((1.6, 2.3, 3.2)):
        for side in (-1, 1):
            for cv_ in field_curves(540, 1080, 190, [L], side):
                dashed(cv_, VERM, 4, 0.75, 22, 14, off=-t * 90 + k * 11)
    rose(540, 1080, 250, rot=0.08 * t, a=0.5)
    turtle_top(540, 1100, 560, math.radians(8 * math.sin(t * 1.3)), t * 5.5)
    head("BABY SEA TURTLES", 104, 260, lt, -1)
    head("CARRY A HIDDEN", 104, 380, lt, -1)
    head("MAGNETIC MAP", 132, 515, lt, -1, VERM)

def s_tease(lt, t, ln):
    F.img = BG.copy()
    rose(540, 980, 330, rot=-0.15 * lt, a=1.0)
    # needle spins fast then hesitates
    spin = lt * 9 * max(0.15, 1 - lt / 1.5)
    needle(540, 980, 270, spin, 1.0)
    head("WAIT TILL YOU SEE", 96, 300, lt, 0.05)
    head("HOW THEY PROVED IT", 96, 415, lt, 0.35, VERM)
    turtle_top(210 + 40 * math.sin(lt * 2), 1390, 170, math.radians(70), lt * 6, 0.95)

def s_field(lt, t, ln):
    F.img = BG.copy()
    cx, cy, R = 540, 940, 230
    # globe: vellum disc with graticule and hatch shading
    fill(ell(cx, cy, R, R, n=120), VEL_L)
    m, x0, y0 = polym(ell(cx, cy, R, R, n=120))
    gy, gx = np.mgrid[0:m.shape[0], 0:m.shape[1]].astype(np.float32)
    g = np.clip(((gx + x0 - cx) + (gy + y0 - cy)) / (R * 1.2), 0, 1)
    stamp(F.img, m * g * HATCH[y0:y0 + m.shape[0], x0:x0 + m.shape[1]], x0, y0, SEPIA, 0.45)
    for la in (-60, -30, 0, 30, 60):
        yk = cy - R * math.sin(math.radians(la)); rk = R * math.cos(math.radians(la))
        line([(cx - rk, yk), (cx + rk, yk)], SEPIA, 2 if la else 3, 0.6)
    for lo in (-60, -30, 0, 30, 60):
        line(ell(cx, cy, R * abs(math.sin(math.radians(lo))) + 0.1, R, -np.pi / 2, np.pi / 2, 40) if lo > 0 else
             ell(cx, cy, R * abs(math.sin(math.radians(lo))) + 0.1, R, np.pi / 2, 3 * np.pi / 2, 40), SEPIA, 2, 0.5)
    line(ell(cx, cy, R, R, n=120), INK, 4, 1, closed=True)
    # dipole field lines, drawn progressively with marching dashes
    grow = seq(lt, 0.0, 1.0)
    for side in (-1, 1):
        for k, cv_ in enumerate(field_curves(cx, cy, R, (1.35, 1.8, 2.5, 3.6), side)):
            if side < 0: cv_ = cv_[::-1]
            dashed(cv_, VERM, 4, 0.9, 20, 12, off=-t * 70 + k * 7, upto=grow)
    # needles along the right limb: tilt + length = strength (dipole)
    nu = seq(lt, 0.5, 1.6)
    for la in (-60, -30, 0, 30, 60):
        lr = math.radians(la)
        x = cx + (R + 70) * math.cos(lr); y = cy - (R + 70) * math.sin(lr)
        inc = math.atan(2 * math.tan(lr))
        strength = math.sqrt(1 + 3 * math.sin(lr) ** 2)
        tgt = math.atan2(-(2 * math.sin(lr) * math.cos(lr) - math.cos(lr) * math.sin(lr)), 0) if False else None
        # direction of B on the surface in screen coords (pointing along field, north-going)
        bx, by = 2 * math.sin(lr) * math.cos(lr) * 0 + math.cos(lr) * 0, 0
        ang_t = -math.pi / 2 + (math.pi / 2 - inc) if la != 0 else 0
        ang_t = math.atan2(math.sin(inc), -math.cos(inc)) + math.pi  # horizontal at equator, steep at poles
        ang = ang_t * damp(nu) + (1 - damp(nu)) * 1.2
        needle(x, y, 26 + 20 * strength, ang, min(1, nu * 3))
    label("STRENGTH", 250, 1290, 44, INK, seq(lt, 1.0, 0.3))
    label("TILT", 830, 1290, 44, INK, seq(lt, kw(ln, "tilt") - 0.1, 0.3))
    head("EVERY SPOT HAS", 92, 300, lt, 0.05)
    head("ITS OWN FIELD", 92, 410, lt, 0.2, VERM)
    ts = kw(ln, "signature") - 0.25
    if lt > ts:
        u = seq(lt, ts, 0.18); s_ = 1 + 0.6 * (1 - eout(u))
        seal(540, 1430, 95 * s_, "UNIQUE", min(1, u * 2))

TANK_C = (540, 980)
def s_tank(lt, t, ln):
    F.img = BG.copy()
    cx, cy = TANK_C; R = 300
    # copper coil frame (square, wound)
    for ins, col in ((R + 70, OCHRE), (R + 48, (160, 110, 50))):
        line([(cx - ins, cy - ins), (cx + ins, cy - ins), (cx + ins, cy + ins), (cx - ins, cy + ins)], col, 10, 1, closed=True)
    for k in range(0, 4 * 2 * (R + 60), 14):
        side_ = k // (2 * (R + 60)); s0 = k % (2 * (R + 60)) - (R + 60)
        p = [(cx + s0, cy - R - 59), (cx + R + 59, cy + s0), (cx - s0, cy + R + 59), (cx - R - 59, cy - s0)][side_]
        n_ = [(0, 1), (-1, 0), (0, -1), (1, 0)][side_]
        line([(p[0] - n_[0] * 14, p[1] - n_[1] * 14), (p[0] + n_[0] * 14, p[1] + n_[1] * 14)], INK, 1, 0.55)
    # tank water
    fill(ell(cx, cy, R, R, n=120), SEA, 0.55)
    for k in range(3):
        rr_ = (R * 0.25 + ((lt * 60 + k * 90) % 260))
        line(ell(cx, cy, rr_, rr_, n=90), VEL_L, 2, 0.5 * (1 - rr_ / (R + 10)), closed=True)
    line(ell(cx, cy, R, R, n=120), INK, 5, 1, closed=True)
    line(ell(cx, cy, R - 12, R - 12, n=120), SEPIA, 2, 0.7, closed=True)
    for k in range(36):
        th = k * math.pi / 18; l0 = R - 30 if k % 9 == 0 else R - 20
        line([(cx + l0 * math.sin(th), cy - l0 * math.cos(th)), (cx + (R - 12) * math.sin(th), cy - (R - 12) * math.cos(th))], INK, 2, 0.8)
    text(F.img, "N", "sc", 44, cx, cy - R + 50, VERM)
    # field arrows through the tank (the recreated field)
    fa = seq(lt, 0.3, 0.6)
    for k in range(-2, 3):
        x = cx + k * 110
        dashed([(x - 40, cy + 240), (x + 40, cy - 240)], VERM, 3, 0.55 * fa, 16, 12, off=-t * 60)
    # turtle tethered at the centre: swings to its heading
    tgt = math.radians(48); u = seq(lt, 0.6, 1.8)
    hd_ = math.radians(-100) * (1 - damp(u, 1.3, 3)) + tgt * damp(u, 1.3, 3)
    line([(cx, cy), (cx + 0, cy - 0)], INK, 2)
    turtle_top(cx, cy, 250, hd_, t * 6.5)
    if u > 0.3:
        al = seq(lt, 1.2, 0.3); L = 230
        tip = (cx + L * math.sin(tgt), cy - L * math.cos(tgt))
        line([(cx + 160 * math.sin(tgt), cy - 160 * math.cos(tgt)), tip], VERD, 6, al)
        c_, s_ = math.sin(tgt), -math.cos(tgt)
        fill([tip, (tip[0] - 30 * c_ + 14 * s_, tip[1] - 30 * s_ - 14 * c_), (tip[0] - 30 * c_ - 14 * s_, tip[1] - 30 * s_ + 14 * c_)], VERD, al)
    label("FIELD OF A FARAWAY SPOT", 540, 1440, 46, VERM, seq(lt, 0.4, 0.3))
    head("A FARAWAY FIELD", 100, 300, lt, 0.05)
    head("IN A TANK", 104, 420, lt, 0.2, VERM)

GYRE = PL([(-80.3, 28.5), (-78.5, 32), (-74, 35.5), (-66, 38.5), (-54, 40.5), (-40, 41), (-28, 38.5), (-20.5, 34), (-18.5, 27),
           (-21, 20), (-30, 15.5), (-44, 14.5), (-58, 16), (-67, 19.5), (-74, 23.5), (-78.5, 26.5), (-80.3, 28.5)])
GYRE_S = smooth(GYRE, 10)
TESTS = [((-79.5, 31), 75), ((-66, 21), 40), ((-25, 17), 235)]   # (lon,lat), heading in compass degrees (E=90)
def arrow(x, y, deg, L, col, a=1.0, w=6):
    th = math.radians(deg); c, s = math.sin(th), -math.cos(th)
    tip = (x + L * c, y + L * s); base = (x - L * 0.2 * c, y - L * 0.2 * s)
    line([base, tip], col, w, a)
    fill([tip, (tip[0] - 26 * c + 13 * s, tip[1] - 26 * s - 13 * c), (tip[0] - 26 * c - 13 * s, tip[1] - 26 * s + 13 * c)], col, a)
def s_route(lt, t, ln):
    F.img = CHART.copy()
    rose(*ROSE_C, 95, a=0.9)
    g = seq(lt, 0.0, dur(ln) * 0.55)
    dashed(GYRE_S, VERM, 6, 0.95, 24, 14, upto=g)
    x, y, a_ = point_at(GYRE_S, g)
    turtle_top(x, y, 95, a_ + math.pi / 2, t * 7)
    fx, fy = P(-80.5, 28.6)
    fill(ell(fx, fy, 12, 12, n=20), VERM); line(ell(fx, fy, 12, 12, n=20), INK, 2, closed=True)
    label("HATCHED HERE", fx + 20, fy + 130, 36, INK, seq(lt, 0.1, 0.3))
    for k, ((lo, la), deg) in enumerate(TESTS):
        at = 0.6 + k * 0.45; al = seq(lt, at, 0.25)
        if al <= 0: continue
        px, py = P(lo, la)
        line(ell(px, py, 34, 34, n=40), VERD, 3, al, closed=True)
        arrow(px, py, deg, 110 * eout(al), VERD, al)
    head("BORN KNOWING", 100, 250, lt, 0.05)
    head("THE WAY", 110, 365, lt, 0.2, VERM)
    label("ARROWS = SWIM DIRECTION", 540, 1400, 38, VERD, seq(lt, 1.2, 0.3))

def s_home(lt, t, ln):
    F.img = CHART.copy()
    rose(*ROSE_C, 95, a=0.9)
    dashed(GYRE_S, VERM, 4, 0.35, 24, 14)
    # adult swims home from far out
    path = smooth(PL([(-30, 45), (-45, 39), (-60, 34), (-72, 30.5), (-79.2, 28.9)]), 12)
    g = seq(lt, 0.2, dur(ln) * 0.6)
    dashed(path, INK, 5, 0.9, 20, 12, upto=g)
    x, y, a_ = point_at(path, g)
    turtle_top(x, y, 150, a_ + math.pi / 2, t * 4.5)
    # years ring
    yr = seq(lt, 0.0, 0.3)
    label("YEARS LATER", 540, 1400, 46, INK, yr)
    fx, fy = P(-80.5, 28.6)
    hu = seq(lt, dur(ln) * 0.62, 0.3)
    if hu > 0:
        for k in range(7):
            ex, ey = fx - 60 + (k % 4) * 18 + (k // 4) * 9, fy + 40 + (k // 4) * 16
            fill(ell(ex, ey, 10, 9, n=14), CREAM, hu); line(ell(ex, ey, 10, 9, n=14), INK, 2, hu, closed=True)
        rr_ = 60 + 14 * (1 - eout(hu))
        line(ell(fx - 30, fy + 48, rr_, rr_ * 0.7, n=50), VERM, 4, hu, closed=True)
        seal(fx + 60, fy + 200, 70 * (1 + 0.5 * (1 - eout(hu))), "HOME", min(1, hu * 2))
    head("BACK TO THE", 100, 250, lt, 0.05)
    head("SAME BEACH", 110, 370, lt, 0.2, VERM)

def s_dance(lt, t, ln):
    F.img = BG.copy()
    # glass tank in section: waterline + engraved glass
    x0, y0, x1, y1 = 150, 760, 930, 1430
    wl = 880 + 6 * math.sin(t * 3)
    fill([(x0, wl), (x1, wl), (x1, y1), (x0, y1)], SEA, 0.5)
    wave = np.stack([np.linspace(x0, x1, 60), wl + 6 * np.sin(np.linspace(0, 12, 60) + t * 5)], 1)
    line(wave, VERD, 3, 0.9)
    for xk in range(x0 + 40, x1, 60):
        line([(xk, y1 - 10), (xk + 20, y1 - 10)], SEPIA, 2, 0.4)
    line([(x0, y0), (x0, y1), (x1, y1), (x1, y0)], INK, 6)
    line([(x0 + 14, y0 + 20), (x0 + 14, y1 - 14)], VEL_L, 4, 0.7)
    # field lines through the tank (the "fed here" field)
    for k in range(4):
        dashed([(x0 + 60 + k * 200, y1 - 20), (x0 + 140 + k * 200, y0 + 40)], VERM, 3, 0.5, 16, 12, off=-t * 60)
    # the dance: head up, mouth open, flippers paddling, spinning
    start = max(0.0, kw(ln, "dancing") - 0.6)
    u = seq(lt, start, 0.4)
    tilt = math.radians(-10) * (1 - u) + math.radians(-78) * u
    spin = math.cos((lt - start) * 7) if lt > start else 1.0
    sx = spin if abs(spin) > 0.18 else 0.18 * (1 if spin >= 0 else -1)
    bob = 10 * math.sin(t * 6) * u
    turtle_side(540, 1040 - 80 * u + bob, 360, tilt, sx, t * (6 + 8 * u), mouth=u * (0.5 + 0.5 * math.sin(t * 9)))
    if u > 0:
        for k in range(8):
            th = k * math.pi / 4 + t
            r1, r2 = 250, 290 + 10 * math.sin(t * 8 + k)
            line([(540 + r1 * math.cos(th), 860 + r1 * math.sin(th) * 0.7), (540 + r2 * math.cos(th), 860 + r2 * math.sin(th) * 0.7)], OCHRE, 4, 0.8 * u)
        seal(790, 1300, 85, "DANCE", u)
    label("FED IN THIS FIELD", 540, 1480, 44, VERM, seq(lt, 0.3, 0.3))
    head("THEN IT", 104, 280, lt, 0.05)
    head("STARTS DANCING", 112, 400, lt, 0.2, VERM)

def s_end(lt, t, ln):
    F.img = BG.copy()
    rose(540, 1390, 150, rot=0.05 * t, a=0.45)
    head("SOUNDS FAKE?", 118, 330, lt, 0.0)
    tr = wt(ln, 2) - 0.1
    head("IT'S TRUE.", 136, 480, lt, tr, VERM)
    head("FOLLOW FOR MORE", 74, 1090, lt, wt(ln, 4) - 0.1, SEPIA)
    # rope cartouche switch
    x0, y0, x1, y1 = 150, 700, 930, 900
    stamp(F.img, rr_mask(x1 - x0, y1 - y0, 100), x0, y0, VEL_L, 0.9, ink=False)
    line(rr_pts(x0, y0, x1, y1, 100, 10), INK, 5, 1, closed=True)
    P_ = rr_pts(x0 - 12, y0 - 12, x1 + 12, y1 + 12, 112, 16)
    Pd = smooth(np.vstack([P_, P_[:1]]), 4)
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(Pd, axis=0).T))]
    for s_ in np.arange(0, d[-1], 15):
        x = np.interp(s_, d, Pd[:, 0]); y = np.interp(s_, d, Pd[:, 1])
        line([(x - 6, y - 6), (x + 6, y + 6)], SEPIA, 3, 0.8)
    u = ease(seq(lt, tr - 0.35, 0.5))
    kx = 260 + (820 - 260) * u; ky = 800
    # iron filings: chaos -> aligned around the lodestone
    r = np.random.default_rng(4)
    for k in range(150):
        fx, fy = r.uniform(x0 + 40, x1 - 40), r.uniform(y0 + 30, y1 - 30)
        dx, dy = fx - kx, fy - ky; rr_ = math.hypot(dx, dy)
        if rr_ < 88: continue
        # dipole (axis horizontal) field direction at the filing
        th_ = math.atan2(dy, dx); br = 2 * math.cos(th_); bt = math.sin(th_)
        ang_f = th_ + math.atan2(bt, br)
        ang = r.uniform(0, math.pi) * (1 - u) + ang_f * u
        L = 9
        line([(fx - L * math.cos(ang), fy - L * math.sin(ang)), (fx + L * math.cos(ang), fy + L * math.sin(ang))], INK, 2, 0.55 + 0.35 * u)
    text(F.img, "FAKE", "sc", 64, 290, 975, VERM, 1 - 0.55 * u)
    if u > 0.45: line([(200, 975), (200 + 180 * seq(u, 0.45, 0.3), 975)], INK, 5, 0.9)
    text(F.img, "TRUE", "sc", 70, 790, 975, VERD, 0.35 + 0.65 * u)
    # lodestone knob: irregular dark stone with facets
    th = np.linspace(0, 2 * np.pi, 11, endpoint=False)
    rr_ = 78 * (1 + 0.1 * np.sin(th * 3 + 1) + 0.07 * np.cos(th * 5))
    stone = np.stack([kx + rr_ * np.cos(th + 0.3 * u), ky + rr_ * np.sin(th + 0.3 * u) * 0.92], 1)
    fill(stone + [6, 8], SEPIA, 0.4)
    fill(stone, STONE)
    fill([stone[1], stone[2], stone[3], (kx, ky)], (86, 84, 90)); fill([stone[6], stone[7], (kx, ky)], (30, 28, 32))
    fill([stone[8], stone[9], (kx, ky)], (70, 68, 74))
    line(stone, INK, 4, closed=True)
    text(F.img, "N", "sc", 34, kx + 40, ky - 4, VEL_L, 0.8, ink=False)
    text(F.img, "S", "sc", 34, kx - 40, ky - 4, VERM, 0.8, ink=False)

SCN = {"hook": s_hook, "tease": s_tease, "field": s_field, "tank": s_tank, "route": s_route,
       "home": s_home, "dance": s_dance, "end": s_end}

# ---------------- music ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(118)
BPM = 104; E8 = 60 / BPM / 2       # 6/8: six eighths per bar
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def reed(at, notes, d=1.6, g=0.01):
    x = np.arange(int(d * SR)) / SR; s = np.zeros_like(x)
    for m_ in notes:
        f = mf(m_) * (1 + 0.002 * np.sin(2 * np.pi * 5 * x))
        ph = 2 * np.pi * np.cumsum(f) / SR
        s += np.sin(ph) + 0.45 * np.sin(2 * ph) + 0.25 * np.sin(3 * ph) + 0.12 * np.sin(5 * ph)
    env = np.minimum(1, x / 0.12) * np.minimum(1, (d - x) / 0.35)
    place(music, at, (s * env).astype(np.float32), g)
def pluck(at, m_, g=0.05, d=0.6, bright=0.5):
    x = np.arange(int(d * SR)) / SR; f = mf(m_)
    s = (np.sin(2 * np.pi * f * x) + bright * np.sin(4 * np.pi * f * x) * np.exp(-x * 8)) * np.exp(-x * 5) * np.minimum(1, x * 400)
    place(music, at, s.astype(np.float32), g)
def bell(at, g=0.05):
    x = np.arange(int(1.6 * SR)) / SR
    s = sum(np.sin(2 * np.pi * f * x) * np.exp(-x * dc) * w for f, dc, w in ((880, 2.2, 1), (1397, 3, 0.5), (2211, 4.5, 0.35), (2960, 6, 0.2)))
    place(music, at, (s * np.minimum(1, x * 1500)).astype(np.float32), g)
def tick(at, g=0.03):
    x = np.arange(int(0.05 * SR)) / SR
    place(music, at, (rngm.normal(0, 1, len(x)) * np.exp(-x * 160)).astype(np.float32), g)
def plop(at, g=0.04):
    x = np.arange(int(0.18 * SR)) / SR; f = 300 + 900 * x / 0.18
    place(music, at, (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * x / 0.18)).astype(np.float32), g)
CH = [[50, 57, 62, 65], [48, 55, 60, 64], [46, 53, 58, 62], [45, 52, 57, 61]]   # Dm C Bb A
ARP = [[62, 65, 69, 74, 69, 65], [60, 64, 67, 72, 67, 64], [58, 62, 65, 70, 65, 62], [57, 61, 64, 69, 64, 61]]
k_ = 0
while k_ * 6 * E8 < total + 1:
    tb = k_ * 6 * E8; bar = k_ % 4
    reed(tb, CH[bar][1:], 6 * E8 + 0.2, 0.0065)
    pluck(tb, CH[bar][0] - 12, 0.07, 0.8, 0.3); pluck(tb + 3 * E8, CH[bar][0] - 5, 0.05, 0.6, 0.3)
    for j in range(6): pluck(tb + j * E8, ARP[bar][j], 0.014, 0.5, 0.8)
    k_ += 1
sw = np.convolve(rngm.normal(0, 1, n), np.ones(40) / 40, mode="same").astype(np.float32)
tt = np.arange(n) / SR
music += sw * (0.5 + 0.5 * np.sin(2 * np.pi * tt / 5.5)) * 0.08
hook_hit(music, 0.3); bell(0.03, 0.05)
for i, ln in enumerate(LINES):
    if i > 0: whoosh(music, ln["_s"], 0.08, 0.4); bell(ln["_s"] + 0.04, 0.03)
fl = SC["field"]
for k, la in enumerate((-60, -30, 0, 30, 60)): tick(fl["_s"] + 0.55 + 0.09 * k, 0.05)
tk = SC["tank"]
for k in range(4): plop(tk["_s"] + 0.3 + 0.6 * k, 0.03)
ro = SC["route"]
for k in range(3): pluck(ro["_s"] + 0.6 + 0.45 * k, 74 + 3 * k, 0.04, 0.5, 0.9)
da = SC["dance"]; st_ = da["_s"] + max(0, kw(da, "dancing") - 0.6)
for k in range(8): pluck(st_ + k * E8, [74, 77, 81, 77, 74, 77, 81, 86][k], 0.035, 0.4, 0.9)
en = SC["end"]; te_ = en["_s"] + wt(en, 2) - 0.1
bell(te_, 0.06); pluck(te_ + 0.2, 81, 0.04); pluck(te_ + 0.32, 86, 0.04)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.42)

# ---------------- captions / progress ----------------
groups = caption_groups(words, 3)
def ribbon(x0, y0, x1, y1):
    h = y1 - y0; nt = 30
    # tails
    for side in (-1, 1):
        xa = x0 if side < 0 else x1
        tail = [(xa, y0 + 14), (xa + side * 70, y0 + 14), (xa + side * 44, (y0 + y1) / 2 + 7), (xa + side * 70, y1 + 14), (xa, y1 + 14)]
        fill(tail, (214, 196, 156), 1.0); line(tail, INK, 3, 1, closed=True)
    fill([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], VEL_L, 1.0)
    line([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], INK, 3, 1, closed=True)
    line([(x0 + 8, y0 + 8), (x1 - 8, y0 + 8)], SEPIA, 1, 0.7); line([(x0 + 8, y1 - 8), (x1 - 8, y1 - 8)], SEPIA, 1, 0.7)
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 64
    def width(sz): return sum(font("ys", sz).getlength(w_) for w_ in ws) + 22 * (len(ws) - 1)
    while width(size) > 760 and size > 44: size -= 4
    tw = width(size); bw = int(tw + 80); bh = int(size * 1.75)
    x0 = int(540 - bw / 2); y0 = int(CAP_Y - bh / 2)
    F.img = img; ribbon(x0, y0, x0 + bw, y0 + bh)
    x = 540 - tw / 2
    for i, w_ in zip(g, ws):
        wl = font("ys", size).getlength(w_); act = words[i][1] <= t < words[i][2]
        if act: stamp(img, rr_mask(int(wl + 22), int(size * 1.22), 8), int(x - 11), int(CAP_Y - size * 0.62), VERM, 1.0, ink=False)
        text(img, w_, "ys", size, x, CAP_Y + size * 0.02, CREAM if act else INK, anchor="lm", ink=False)
        x += wl + 22

def progress(img, t):
    pr = min(1.0, t / total); y0 = 1842; F.img = img
    for x in range(110, 971, 18): stamp(img, rr_mask(8, 4, 2), x, y0 - 2, SEPIA, 0.6, ink=False)
    px = int(110 + 860 * pr)
    if px > 116: stamp(img, rr_mask(px - 110, 5, 2), 110, y0 - 2, VERM, 1.0, ink=False)
    turtle_top(px, y0, 46, math.pi / 2, t * 8)

# ---------------- frame ----------------
def scene_img(ln, lt, t):
    F.t = t; F.img = BG.copy()
    SCN[ln["scene"]["type"]](lt, t, ln)
    return F.img

_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
_ANG = ((np.arctan2(_yy - 960, _xx - 540) + np.pi / 2) % (2 * np.pi)) / (2 * np.pi)
del _yy, _xx
TR = 0.42
def frame_img(t, fi):
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    img = scene_img(ln, lt, t)
    if i > 0 and lt < TR:
        u = ease(lt / TR)
        prev = LINES[i - 1]
        old = scene_img(prev, prev["_se"] - prev["_s"] + lt, t)
        m = np.clip((u - _ANG) * 60, 0, 1)
        sh = np.clip((u - _ANG) * 60 + 0.7, 0, 1) - m      # thin inked edge just ahead of the sweep
        img = old * (1 - m[..., None]) + img * m[..., None]
        img = img * (1 - 0.5 * sh[..., None]) + np.array(INK, np.float32) * 0.5 * sh[..., None]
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
