"""Day 115 — BAYOU STENCIL style (crocodiles can't stick out their tongues).
A multi-layer street-art STENCIL MURAL sprayed onto a painted concrete-block wall (unlike day 86's single-colour
stencils on shipping containers and day 89's airbrushed poster):
- the wall: cinder blocks with mortar joints, fbm mottling and fine grain multiply through every coat of paint;
- background mural: a bayou at dusk built from flat sprayed layers — teal sky bands, a cream moon, two depths of
  cypress silhouettes with flared trunks and hanging moss, a dark water band with reflection streaks, reeds;
  diagram scenes use the same mural knocked back by a dark glaze coat;
- spray paint everywhere: each layer = sharp stencil edge + soft overspray halo + speckle dots that thin out with
  distance, interior grain; new layers spray on with a ragged sweep front; heavy layers grow paint DRIPS;
- hero: an original geometric crocodile head (side view) in three stencil layers (deep green body, moss scale
  dots, lime top rim), cream teeth, yellow slit-pupil eye; the jaw opens around a pivot; inside: cream mouth,
  hot-pink tongue strapped to the floor by a zig-zag membrane lacing, dark throat with a pink PALATAL VALVE flap,
  salt-gland dots that puff out tiny salt crystals;
- type: home-cut stencil lettering (Bowlby One with a bridge gap cut through every letter) sprayed in cream / pink /
  lime over an offset dark shadow layer; Permanent Marker tags with sprayed arrows for labels;
- cuts: FRESH COAT — a wide spray band sweeps down the wall covering the old piece, the next one under it;
- captions: a sprayed cream band with ragged overspray, dark green Archivo Black words, active word on a pink chip;
  progress = lime sprayed line with a drip hanging from its head;
- ending: stencil switch whose knob is a crocodile eye, sliding FAKE -> TRUE (FAKE gets a pink X); fades into the hook.
Music: original E-minor bayou bed at 84 bpm (Karplus-Strong guitar picking, upright bass, soft pad), crickets,
frog croaks, spray hiss on reveals, can-rattle clacks on cuts.
Usage: python3 engine/styles/day115_bayoustencil.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

BASE = (22, 40, 34); DEEP = (34, 74, 48); MOSS = (78, 122, 62); LIME = (176, 206, 84); CREAM = (240, 232, 204)
PINK = (255, 92, 138); YEL = (248, 206, 62); SHAD = (10, 20, 16); INK = (16, 34, 26); MOUTH = (236, 206, 176)
CAP_Y = 1620

# ---------------- fonts / masks ----------------
_FC = {}
def font(k, s):
    s = int(s); key = (k, s)
    if key not in _FC:
        fn = {"st": "BowlbyOne-Regular.ttf", "pm": "PermanentMarker-Regular.ttf", "ab": "ArchivoBlack-Regular.ttf"}[k]
        _FC[key] = ImageFont.truetype(os.path.join(FONTS, fn), s)
    return _FC[key]

def stamp(img, m, x0, y0, col, a=1.0):
    if a <= 0.003 or m is None: return
    x0 = int(round(x0)); y0 = int(round(y0)); h, w = m.shape
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    mm = m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0][..., None] * a
    reg = img[Y0:Y1, X0:X1]
    reg[:] = reg * (1 - mm) + np.array(col, np.float32) * mm

_TX = {}
def tmask(s, k, size):
    key = (s, k, int(size))
    if key not in _TX:
        f = font(k, size); l, t_, r, b = f.getbbox(s, anchor="mm")
        im = Image.new("L", (r - l + 40, b - t_ + 40), 0)
        ImageDraw.Draw(im).text((-l + 20, -t_ + 20), s, font=f, fill=255, anchor="mm")
        _TX[key] = (np.asarray(im, np.float32) / 255, l - 20, t_ - 20)
    return _TX[key]
def fit(s, k, size, maxw):
    while maxw and font(k, size).getlength(s) > maxw and size > 20: size -= 2
    return size

_ST = {}
def stencil_mask(s, size):
    """Bowlby One with a horizontal bridge gap cut through the letters (classic stencil)."""
    key = (s, size)
    if key not in _ST:
        m, ox, oy = tmask(s, "st", size); m = m.copy()
        rows = np.where(m.sum(1) > m.sum(1).max() * 0.25)[0]
        if len(rows):
            mid = int((rows[0] + rows[-1]) * 0.5); g = max(3, int(size * 0.055))
            m[mid - g // 2: mid - g // 2 + g] = 0
        _ST[key] = (m, ox, oy)
    return _ST[key]

def mix(c, d, u): return tuple(c[i] * (1 - u) + d[i] * u for i in range(3))
def seq(lt, a, d): return float(np.clip((lt - a) / max(d, 1e-6), 0, 1))

# ---------------- noise fields ----------------
RNG = np.random.default_rng(115); PADN = 160
def fbm(h, w, octaves, seed):
    r = np.random.default_rng(seed); out = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    for o in octaves:
        g = r.random((max(2, h // o), max(2, w // o))).astype(np.float32)
        out += cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC) * amp; tot += amp; amp *= 0.55
    return out / tot
N1 = RNG.random((H + 2 * PADN, W + 2 * PADN)).astype(np.float32)          # speckle
N3 = RNG.random((H + 2 * PADN, W + 2 * PADN)).astype(np.float32)          # grain
N2 = fbm(H + 2 * PADN, W + 2 * PADN, (90, 40, 16), 7)                      # smooth, for ragged fronts
N2 = (N2 - N2.min()) / (N2.max() - N2.min())

class F:
    img = None

def spray(m, x0, y0, col, a=1.0, sweep=None, halo=1.0, img=None):
    """Sprayed stencil layer: sharp edge + overspray halo + speckle + grain. sweep=(p, bx0, bw) reveals left->right."""
    if m is None or a <= 0.003: return
    img = F.img if img is None else img
    P = 22; x0 = int(round(x0)); y0 = int(round(y0)); h, w = m.shape
    X0, Y0, X1, Y1 = max(-P, x0 - P), max(-P, y0 - P), min(W + P, x0 + w + P), min(H + P, y0 + h + P)
    if X1 <= X0 or Y1 <= Y0: return
    mp = np.zeros((Y1 - Y0, X1 - X0), np.float32)
    sx0, sy0 = X0 - (x0 - 0), Y0 - (y0 - 0)          # offset of region inside m (may be negative)
    a0x, a0y = max(0, -sx0), max(0, -sy0)
    b0x, b0y = max(0, sx0), max(0, sy0)
    cw = min(w - b0x, mp.shape[1] - a0x); ch = min(h - b0y, mp.shape[0] - a0y)
    if cw <= 0 or ch <= 0: return
    mp[a0y:a0y + ch, a0x:a0x + cw] = m[b0y:b0y + ch, b0x:b0x + cw]
    hh, ww = mp.shape
    sm = cv2.resize(mp, (max(2, ww // 4), max(2, hh // 4)), interpolation=cv2.INTER_AREA)
    hl = cv2.resize(cv2.GaussianBlur(sm, (0, 0), 2.4), (ww, hh), interpolation=cv2.INTER_LINEAR)
    ny0, nx0 = Y0 + PADN, X0 + PADN
    nz = N1[ny0:ny0 + hh, nx0:nx0 + ww]; gr = N3[ny0:ny0 + hh, nx0:nx0 + ww]
    sp = (nz > 1 - hl * 0.42).astype(np.float32)
    edge = cv2.GaussianBlur(mp, (0, 0), 0.9)
    al = np.maximum(edge * (0.86 + 0.14 * gr), np.maximum(hl * 0.17 * halo, sp * 0.6 * np.minimum(1, hl * 3) * halo))
    if sweep is not None and sweep[0] < 1:
        p, bx0, bw = sweep
        front = bx0 + p * (bw + 180) - 90
        xs = np.arange(X0, X1, dtype=np.float32)[None, :]
        rv = np.clip((front - xs + (N2[ny0:ny0 + hh, nx0:nx0 + ww] - 0.5) * 120) / 45, 0, 1)
        al = al * rv
    stamp(img, al, X0, Y0, col, a)

# ---------------- shape masks ----------------
def _bbox(P, pad):
    x0 = int(math.floor(P[:, 0].min() - pad)); y0 = int(math.floor(P[:, 1].min() - pad))
    x1 = int(math.ceil(P[:, 0].max() + pad + 1)); y1 = int(math.ceil(P[:, 1].max() + pad + 1))
    return x0, y0, x1, y1
def polym(polys, pad=2):
    if isinstance(polys, np.ndarray) and polys.ndim == 2: polys = [polys]
    polys = [np.asarray(p_, np.float32) for p_ in polys]
    allp = np.concatenate(polys); x0, y0, x1, y1 = _bbox(allp, pad)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round((p_ - [x0, y0]) * 4).astype(np.int32) for p_ in polys], 255, cv2.LINE_AA, 2)
    return m.astype(np.float32) / 255, x0, y0
def linem(pts, w, closed=False):
    P = np.asarray(pts, np.float32); x0, y0, x1, y1 = _bbox(P, w + 2)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.polylines(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], closed, 255, max(1, int(round(w))), cv2.LINE_AA, 2)
    return m.astype(np.float32) / 255, x0, y0
def circm(x, y, r):
    R = int(r) + 3; m = np.zeros((2 * R + 1, 2 * R + 1), np.uint8)
    cv2.circle(m, (int(round((r + 3 + (x - round(x))) * 4)), int(round((r + 3 + (y - round(y))) * 4))), int(r * 4), 255, -1, cv2.LINE_AA, 2)
    return m.astype(np.float32) / 255, int(round(x)) - R, int(round(y)) - R
def ell(x, y, rx, ry, rot=0.0, n=48):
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

def drips_for(m, x0, y0, n, seed, lmin=30, lmax=120):
    """Pick drip origins on the bottom edge of a mask: [(x, y, L, w)]."""
    r = np.random.default_rng(seed); h, w = m.shape
    cols = np.where(m.max(0) > 0.5)[0]
    if len(cols) == 0: return []
    out = []
    for c in r.choice(cols, size=min(n, len(cols)), replace=False):
        ys = np.where(m[:, c] > 0.5)[0]; yb = ys[-1]
        out.append((x0 + c, y0 + yb - 2, r.uniform(lmin, lmax), r.uniform(4, 8)))
    return out
def drip(x, y, L, wd, col, a=1.0):
    if L < 2: return
    m, mx, my = linem([(x, y), (x, y + L)], wd)
    stamp(F.img, m, mx, my, col, a)
    b, bx, by = circm(x, y + L, wd * 0.75)
    stamp(F.img, b, bx, by, col, a)

# ---------------- stencil text / tags ----------------
def stext(s, size, x, y, col, lt=0.0, at=-1, dur_=0.35, maxw=980, shadow=True, drips=2, seed=0, a=1.0):
    size = fit(s, "st", size, maxw); m, ox, oy = stencil_mask(s, size)
    X, Y = x + ox, y + oy
    p = 1.0 if at < 0 else seq(lt, at, dur_)
    if p <= 0: return
    sw = (p, X, m.shape[1])
    if shadow: spray(m, X + max(6, size // 16), Y + max(7, size // 13), SHAD, 0.85 * a, sw, halo=0.6)
    spray(m, X, Y, col, a, sw)
    if drips:
        age = 9.0 if at < 0 else lt - at - dur_ * 0.5
        for (dx, dy, L, wd) in drips_for(m, X, Y, drips, seed + len(s) + size):
            drip(dx, dy, L * eout(age / 1.6) * 0.8, wd * 0.8, col, a * (1.0 if age > 0 else 0))

def tag(s, x, y, col, size=54, lt=0.0, at=-1, a=1.0, maxw=900):
    """Permanent-marker tag (graffiti handstyle label)."""
    p = 1.0 if at < 0 else seq(lt, at, 0.28)
    if p <= 0: return
    size = fit(s, "pm", size, maxw); m, ox, oy = tmask(s, "pm", size)
    spray(m, x + ox + 4, y + oy + 5, SHAD, 0.7 * a, (p, x + ox, m.shape[1]), halo=0.4)
    spray(m, x + ox, y + oy, col, a, (p, x + ox, m.shape[1]), halo=0.6)

def arrow(pts, col, lt=0.0, at=-1, w=10, a=1.0):
    p = 1.0 if at < 0 else seq(lt, at, 0.3)
    if p <= 0: return
    P = np.asarray(pts, np.float32)
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; L = seg[-1] * p
    k = max(1, np.searchsorted(seg, L))
    Q = list(P[:k]) + [P[k - 1] + (P[min(k, len(P) - 1)] - P[k - 1]) * ((L - seg[k - 1]) / max(1e-6, seg[min(k, len(P) - 1)] - seg[k - 1]))]
    m, mx, my = linem(Q, w); spray(m, mx, my, col, a, halo=0.6)
    if p > 0.95:
        e = P[-1]; d = P[-1] - P[-2]; d = d / (np.hypot(*d) + 1e-6); nrm = np.array([-d[1], d[0]])
        head = [e + d * 10, e - d * 34 + nrm * 24, e - d * 34 - nrm * 24]
        mh, hx, hy = polym(np.array(head)); spray(mh, hx, hy, col, a, halo=0.6)

def xmark(x, y, r, col, lt=0.0, at=-1, w=26, a=1.0):
    for k, (p0, p1) in enumerate((((-r, -r), (r, r)), ((r, -r), (-r, r)))):
        p = 1.0 if at < 0 else seq(lt, at + 0.12 * k, 0.16)
        if p <= 0: continue
        a0 = np.array(p0, np.float32); a1 = np.array(p1, np.float32); e = a0 + (a1 - a0) * p
        m, mx, my = linem([(x + a0[0], y + a0[1]), (x + e[0], y + e[1])], w)
        spray(m, mx, my, col, a)

# ---------------- the wall + mural backdrop (static) ----------------
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
mott = fbm(H, W, (300, 120, 40, 12), 3)
mott = (mott - mott.mean()) / (mott.std() + 1e-6)
WALL = 0.9 + 0.055 * mott + (N3[PADN:PADN + H, PADN:PADN + W] - 0.5) * 0.07
BH_, BW_ = 190, 380
joint = np.zeros((H, W), np.float32)
row = (yy // BH_).astype(int)
jy = np.abs(((yy + 2) % BH_) - 2) < 3
jx = np.abs(((xx + (row % 2) * BW_ / 2 + 2) % BW_) - 2) < 3
joint[jy | jx] = 1
joint = cv2.GaussianBlur(joint, (0, 0), 1.3)
WALL = WALL * (1 - 0.22 * joint) + 0.04 * cv2.GaussianBlur(np.roll(joint, 3, 0), (0, 0), 1.5)
WALL = WALL[..., None]

def build_mural():
    img = np.zeros((H, W, 3), np.float32) + np.array(BASE, np.float32)
    F.img = img
    # sky bands (top to horizon)
    bands = [(0, (30, 58, 56)), (300, (40, 74, 68)), (600, (58, 94, 80)), (860, (86, 118, 92)), (1050, (118, 140, 100))]
    for k, (y0, col) in enumerate(bands):
        pts = [(-40, y0 + 18 * math.sin(k))] + [(x, y0 + 14 * math.sin(x / 160 + k)) for x in range(0, 1121, 60)] + [(1120, 1300), (-40, 1300)]
        m, mx, my = polym(np.array(pts)); spray(m, mx, my, col, 1.0, halo=0.8)
    # moon
    m, mx, my = circm(300, 560, 150); spray(m, mx, my, (226, 224, 188), 0.92)
    m, mx, my = circm(350, 530, 150); spray(m, mx, my, (40, 74, 68), 0.22, halo=0.3)
    r = np.random.default_rng(5)
    def cypress(x, base, hgt, wid, col, moss_col):
        trunk = [(x - wid * 0.9, base), (x - wid * 0.25, base - hgt * 0.18), (x - wid * 0.16, base - hgt * 0.8),
                 (x + wid * 0.16, base - hgt * 0.8), (x + wid * 0.25, base - hgt * 0.18), (x + wid * 0.9, base)]
        m, mx, my = polym(np.array(trunk)); spray(m, mx, my, col, 1.0)
        for j in range(4):   # canopy pads
            cx = x + r.uniform(-1.6, 1.6) * wid * 2.2; cy = base - hgt * r.uniform(0.72, 0.98)
            pad = ell(cx, cy, wid * r.uniform(2.2, 3.4), wid * r.uniform(0.55, 0.8))
            m, mx, my = polym(pad); spray(m, mx, my, col, 1.0)
            for q in range(5):   # hanging moss
                qx = cx + r.uniform(-2.2, 2.2) * wid; L = r.uniform(60, 180)
                pts = [(qx + 6 * math.sin(u * 3), cy + u * L) for u in np.linspace(0, 1, 8)]
                m, mx, my = linem(pts, r.uniform(5, 9)); spray(m, mx, my, moss_col, 0.85, halo=0.5)
    for x in (80, 330, 610, 880, 1040):
        cypress(x + r.uniform(-30, 30), 1170, r.uniform(560, 700), 34, (52, 84, 68), (70, 100, 78))
    for x in (-20, 230, 760, 1010):
        cypress(x + r.uniform(-30, 30), 1230, r.uniform(780, 950), 50, (24, 46, 38), (52, 80, 60))
    # water band + reflection streaks
    m, mx, my = polym(np.array([(-40, 1220), (1120, 1220), (1120, 1960), (-40, 1960)]))
    spray(m, mx, my, (24, 48, 46), 1.0)
    for k in range(16):
        y = 1250 + k * 42 + r.uniform(-8, 8); x0 = r.uniform(-60, 900); L = r.uniform(80, 300)
        m, mx, my = linem([(x0, y), (x0 + L, y)], r.uniform(5, 10)); spray(m, mx, my, (64, 100, 88), 0.75, halo=0.4)
    m, mx, my = linem([(140, 1262), (460, 1262)], 12); spray(m, mx, my, (200, 204, 170), 0.5, halo=0.4)
    for x in list(range(10, 260, 26)) + list(range(860, 1080, 24)):   # reeds
        h_ = r.uniform(120, 260); lean = r.uniform(-20, 20)
        m, mx, my = linem([(x, 1260 + r.uniform(0, 50)), (x + lean, 1260 - h_)], r.uniform(6, 10)); spray(m, mx, my, (18, 36, 30), 1.0, halo=0.5)
    return img
MURAL = build_mural()
DIM = MURAL * 0.42 + np.array(BASE, np.float32) * 0.35

# ---------------- the crocodile ----------------
UP_TOP = [(-840, -12), (-850, -40), (-815, -76), (-770, -98), (-728, -84), (-600, -80), (-440, -92), (-300, -110),
          (-200, -146), (-150, -200), (-95, -218), (-40, -200), (10, -176), (100, -164), (200, -150), (330, -140)]
UP_BOT = [(330, 60), (150, 40), (40, 20), (-100, 6), (-300, -4), (-500, 2), (-650, -10), (-790, -6), (-840, -12)]
UP_EDGE = UP_BOT[2:]                                   # mouth line (gape -> tip)
LO_TOP = [(40, 20), (-100, 18), (-300, 18), (-500, 18), (-700, 14), (-830, 16)]
LO_BOT = [(-838, 50), (-790, 78), (-600, 84), (-400, 96), (-200, 112), (0, 126), (150, 128), (250, 96)]
PIV = np.array([150.0, 22.0])
TONGUE = [(-620, 18), (-580, -8), (-460, -34), (-300, -46), (-150, -40), (-50, -18), (10, 18)]
SCUTES = [(-20 + 46 * k, -192 + 6.2 * k) for k in range(8)]

def rotp(P, th):
    P = np.asarray(P, np.float32) - PIV; c, s = math.cos(th), math.sin(th)
    return np.stack([P[:, 0] * c - P[:, 1] * s, P[:, 0] * s + P[:, 1] * c], 1) + PIV

def croc(cx, cy, s, op, t, lift=0.0, lace=0.0, valve=0.0, glands=0.0, blink=0.0, salt_t=None, body_a=1.0):
    """Side-view crocodile head facing left; (cx, cy) = gape corner on screen, s = scale, op = jaw angle (rad)."""
    th = -op
    def S(P): P = np.asarray(P, np.float32); return np.stack([cx + s * P[:, 0], cy + s * P[:, 1]], 1)
    lo_top = rotp(LO_TOP, th); lo_bot = rotp(LO_BOT, th)
    info = {}
    # mouth interior (between upper edge and lower jaw floor) + throat
    if op > 0.02:
        inter = np.concatenate([np.array(UP_EDGE, np.float32), lo_top[::-1]])
        m, mx, my = polym(S(inter)); spray(m, mx, my, MOUTH, body_a, halo=0.5)
        back = np.concatenate([np.array([p_ for p_ in UP_EDGE if p_[0] > -330], np.float32), lo_top[::-1][lo_top[::-1][:, 0] > -330]])
        m, mx, my = polym(S(back)); spray(m, mx, my, (196, 132, 128), 0.75 * body_a, halo=0.8)
        th_c = np.array([(6, 20 + 80 * math.sin(op) * 0.5)], np.float32)
        m, mx, my = polym(S(ell(th_c[0, 0], th_c[0, 1], 34, 40 * min(1, op * 2.4) + 4)))
        spray(m, mx, my, (70, 30, 40), body_a, halo=0.4)
        info["throat"] = S(th_c)[0]
    # throat skin + lower jaw
    gular = np.concatenate([np.array([(330, 60), (150, 40)], np.float32), rotp([(150, 120), (250, 90)], th), np.array([(330, 140)], np.float32)])
    m, mx, my = polym(S(gular)); spray(m, mx, my, DEEP, body_a)
    lo = np.concatenate([lo_top[::-1], lo_bot])
    lo_s = S(lo); m, mx, my = polym(lo_s); spray(m, mx, my, DEEP, body_a)
    belly = rotp([(-820, 46), (-600, 58), (-400, 66), (-200, 84), (0, 104), (150, 110), (150, 120), (0, 116), (-200, 96), (-400, 78), (-600, 68), (-790, 66)], th)
    m, mx, my = polym(S(belly)); spray(m, mx, my, (196, 198, 140), body_a, halo=0.5)
    # lower teeth
    for k in range(13):
        x = -800 + k * 62
        tri = rotp([(x - 12, 19), (x + 12, 19), (x, -10 - (10 if k in (3, 9) else 0))], th)
        m, mx, my = polym(S(tri)); spray(m, mx, my, CREAM, body_a, halo=0.4)
    if op > 0.02:
        # tongue (lower-jaw local, rotated with the jaw)
        tg = np.array(TONGUE, np.float32).copy()
        bump = np.exp(-((tg[:, 0] + 330) / 200) ** 2) * lift
        tg[1:-1, 1] -= bump[1:-1]
        tg_r = rotp(tg, th)
        m, mx, my = polym(S(tg_r)); spray(m, mx, my, PINK, body_a)
        hi = rotp([(-540, -14), (-420, -32 - lift * 0.6), (-260, -38 - lift * 0.8), (-140, -32)], th)
        m, mx, my = linem(S(hi), max(3, 7 * s)); spray(m, mx, my, (255, 170, 196), 0.8 * body_a, halo=0.3)
        info["tongue"] = S(rotp([(-330, -40 - lift)], th))[0]; info["lace"] = S(rotp([(-300, 4)], th))[0]
        if lace > 0.01:    # membrane lacing tongue -> floor
            xs = np.linspace(-590, -20, 26); n_ = int(len(xs) * min(1, lace))
            if n_ >= 2:
                zz = [(x, 16 if k % 2 else -16 - np.exp(-((x + 330) / 200) ** 2) * lift * 0.5) for k, x in enumerate(xs[:n_])]
                m, mx, my = linem(S(rotp(zz, th)), max(3, 6 * s)); spray(m, mx, my, CREAM, body_a, halo=0.5)
        if glands > 0.01:
            gl = [(-440 + 40 * k, -24 - (k % 2) * 10) for k in range(6)]
            pts = S(rotp(gl, th))
            for k, (gx, gy) in enumerate(pts):
                pul = 1 + 0.25 * math.sin(t * 7 + k)
                m, mx, my = circm(gx, gy, 9 * s * pul * min(1, glands * 1.5)); spray(m, mx, my, CREAM, body_a, halo=0.4)
            info["glands"] = pts
    if op > 0.02:
        if valve > 0.01:   # palatal valve flap rising from the tongue root
            fl0 = 20 + 80 * math.sin(op); fh = (fl0 - 10) * valve
            flap = [(-46, fl0 + 6), (-40, fl0 - fh * 0.85), (-10, fl0 - fh - 6), (30, fl0 - fh * 0.9),
                    (52, fl0 + 4)]
            m, mx, my = polym(S(flap)); spray(m, mx, my, (214, 70, 110), body_a)
            m, mx, my = linem(S(flap[:-1]), max(3, 6 * s)); spray(m, mx, my, CREAM, body_a, halo=0.4)
    # upper head
    up = np.array(UP_TOP + UP_BOT, np.float32); up_s = S(up)
    m, mx, my = polym(up_s); spray(m, mx, my, DEEP, body_a)
    # scale dots (moss layer, clipped to the head)
    um, ux, uy = m, mx, my
    dots = np.zeros_like(um, np.uint8)
    for gy in range(-200, 20, 40):
        for gx in range(-820, 330, 44):
            ox_ = 22 if (gy // 40) % 2 else 0
            px = cx + s * (gx + ox_) - ux; py = cy + s * gy - uy
            cv2.ellipse(dots, (int(px * 4), int(py * 4)), (int(15 * s * 4), int(11 * s * 4)), 0, 0, 360, 255, -1, cv2.LINE_AA, 2)
    er = cv2.erode((um > 0.5).astype(np.uint8), np.ones((int(9 * s) + 1, int(9 * s) + 1), np.uint8))
    dm = dots.astype(np.float32) / 255 * er
    yy_ = (np.arange(dm.shape[0])[:, None] + uy - cy) / s
    dm *= np.clip((yy_ + 10) / -60, 0, 1) ** 0.6 * 0 + np.clip(1 - (yy_ + 200) / 260, 0.25, 1)
    spray(dm, ux, uy, MOSS, body_a, halo=0.3)
    # lime top rim (upper edge highlight)
    rim = np.clip(um - np.roll(np.roll(um, int(12 * s), 0), int(-4 * s), 1), 0, 1)
    spray(rim, ux, uy, LIME, body_a, halo=0.5)
    # scutes
    for (sx_, sy_) in SCUTES:
        tri = [(sx_ - 18, sy_ + 14), (sx_, sy_ - 22), (sx_ + 18, sy_ + 14)]
        m, mx, my = polym(S(tri)); spray(m, mx, my, DEEP, body_a)
        m, mx, my = linem(S(tri[:2]), max(2, 5 * s)); spray(m, mx, my, LIME, body_a, halo=0.4)
    # upper teeth
    for k in range(13):
        x = -810 + k * 62
        y_edge = np.interp(x, [p_[0] for p_ in UP_EDGE[::-1]], [p_[1] for p_ in UP_EDGE[::-1]])
        tri = [(x - 13, y_edge - 4), (x + 13, y_edge - 4), (x, y_edge + 30 + (12 if k in (2, 8) else 0))]
        m, mx, my = polym(S(tri)); spray(m, mx, my, CREAM, body_a, halo=0.4)
    # nostril + eye
    m, mx, my = polym(S(ell(-772, -92, 16, 8, -0.3))); spray(m, mx, my, SHAD, body_a)
    m, mx, my = polym(S(ell(-100, -196, 34, 26))); spray(m, mx, my, YEL, body_a)
    m, mx, my = polym(S(ell(-100, -196, 6, 22))); spray(m, mx, my, SHAD, body_a)
    if blink > 0.01:
        lid = [(-140, -224), (-60, -224), (-60, -224 + 54 * blink), (-140, -224 + 54 * blink)]
        m, mx, my = polym(S(lid)); stamp(F.img, m * 1.0, mx, my, DEEP, body_a)
    m, mx, my = linem(S([(-138, -214), (-100, -226), (-62, -214)]), max(3, 7 * s)); spray(m, mx, my, LIME, body_a, halo=0.4)
    info["eye"] = S([(-100, -196)])[0]; info["snout"] = S([(-840, -30)])[0]
    return info

def blink_at(t, period=3.3, off=0.0):
    u = (t + off) % period
    return max(0.0, 1 - abs(u - 0.12) / 0.12) if u < 0.24 else 0.0

# ---------------- timing helpers ----------------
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

# ---------------- scenes ----------------
def s_hook(lt, t, ln):
    op = 0.27 + 0.02 * math.sin(t * 2.2)
    tug = max(0.0, math.sin(t * 5.0)) ** 2 * 26
    croc(900, 1150, 0.9, op, t, lift=tug, lace=1.0, blink=blink_at(t, 3.1, 1.0))
    stext("CROCODILES", 150, 540, 230, CREAM, seed=1)
    stext("CAN'T STICK OUT", 116, 540, 392, PINK, seed=2)
    stext("THEIR TONGUES.", 116, 540, 540, CREAM, seed=3)

def s_tease(lt, t, ln):
    # eyes + snout at the waterline, a big pink question mark
    wl = 1205
    croc(760, 1300, 0.85, 0.0, t, blink=blink_at(t, 2.4, 0.8))
    m, mx, my = polym(np.array([(-40, wl), (1120, wl), (1120, 1960), (-40, 1960)])); spray(m, mx, my, (24, 48, 46), 1.0)
    for k in range(5):
        rr = 60 + ((lt * 90 + k * 70) % 350); a = max(0, 1 - rr / 410)
        m, mx, my = polym(ell(700, wl + 6, rr, rr * 0.12)); m2, _, _ = polym(ell(700, wl + 6, rr - 9, rr * 0.12 - 4))
        if m2.shape == m.shape: pass
        mm, xx_, yy_ = linem(ell(700, wl + 6, rr, rr * 0.13, n=60), 6, closed=True); spray(mm, xx_, yy_, (90, 130, 110), a, halo=0.4)
    stext("?", 430, 540, 560, PINK, lt, 0.05, 0.3, seed=9, drips=4)
    stext("WHAT IT DOES", 96, 540, 220, CREAM, lt, kw(ln, "does") - 0.15, seed=4)
    tag("wait for it...", 540, 900, LIME, 74, lt, kw(ln, "stranger") - 0.1)

def s_membrane(lt, t, ln):
    tm = kw(ln, "membrane")
    pull = (math.sin(max(0, lt - kw(ln, "holds")) * 6.0) * 0.5 + 0.5) * 46 if lt > kw(ln, "holds") else 0
    info = croc(1000, 1000, 1.16, 0.4, t, lift=pull, lace=seq(lt, tm - 0.1, 0.6), blink=blink_at(t, 3.4))
    stext("HELD DOWN", 150, 540, 250, CREAM, lt, 0.05, seed=5)
    lx, ly = info["lace"]
    tag("membrane", 330, 1470, LIME, 76, lt, tm + 0.2)
    arrow([(330, 1420), (lx - 120, ly + 120), (lx - 20, ly + 30)], LIME, lt, tm + 0.3)
    tag("floor of mouth", 330, 560, CREAM, 64, lt, kw(ln, "floor"))
    arrow([(330, 610), (420, 900), (lx + 40, ly + 40)], CREAM, lt, kw(ln, "floor") + 0.1, w=9)

def s_nope(lt, t, ln):
    croc(860, 1330, 0.6, 0.3 + 0.05 * math.sin(t * 3), t, lift=0, lace=1.0, blink=blink_at(t, 2.8, 0.5))
    for k, (wd, y) in enumerate((("FLICK", 300), ("WAG", 600), ("POKE", 900))):
        at = kw(ln, wd.lower()) - 0.1
        stext(wd, 190, 540, y, CREAM, lt, at, seed=20 + k)
        xmark(540, y, 92, PINK, lt, at + 0.35, w=28)

def s_valve(lt, t, ln):
    tv = kw(ln, "flap")
    info = croc(820, 930, 1.35, 0.44, t, lift=0, lace=1.0, valve=seq(lt, tv, 0.5), blink=blink_at(t, 3.0))
    tx, ty = info["throat"]
    stext("THE BACK DOOR", 118, 540, 240, CREAM, lt, 0.05, seed=6)
    arrow([(60, 990), (400, 1010), (tx - 60, ty + 8)], LIME, lt, kw(ln, "back"), w=12)
    tag("palatal valve", 470, 1450, PINK, 86, lt, kw(ln, "palatal"))
    arrow([(560, 1395), (tx - 120, ty + 200), (tx - 20, ty + 70)], PINK, lt, kw(ln, "palatal") + 0.2)

def s_water(lt, t, ln):
    wl = 640
    ts = kw(ln, "seals")
    info = croc(900, 1080, 0.95, 0.42, t, lace=1.0, valve=1.0, blink=0)
    # water coat over everything below the waterline
    wave = [(-40, 1960), (-40, wl)] + [(x, wl + 12 * math.sin(x / 90 + t * 2.4)) for x in range(0, 1121, 40)] + [(1120, 1960)]
    m, mx, my = polym(np.array(wave)); spray(m, mx, my, (30, 92, 96), 0.42, halo=0.6)
    mm, x_, y_ = linem([(x, wl + 12 * math.sin(x / 90 + t * 2.4)) for x in range(-40, 1121, 30)], 9); spray(mm, x_, y_, (150, 200, 180), 0.9, halo=0.5)
    for k in range(10):   # water rushing into the mouth, stopped at the valve
        u = (lt * 0.7 + k / 10) % 1.0
        x = 60 + u * 700; y = 1060 + 40 * math.sin(k * 1.7) + 20 * math.sin(u * 9)
        if x > 760: continue
        ch = [(x - 22, y - 22), (x, y), (x - 22, y + 22)]
        m, mx, my = linem(ch, 10); spray(m, mx, my, (170, 220, 206), 0.85, halo=0.4)
    for k in range(9):    # bubbles
        u = (lt * 0.35 + k / 9) % 1.0
        bx = 120 + k * 105 + 14 * math.sin(t * 3 + k); by = 1480 - u * 800
        if by < wl + 20: continue
        mm, x_, y_ = linem(ell(bx, by, 12 + k % 3 * 4, 12 + k % 3 * 4, n=24), 5, closed=True); spray(mm, x_, y_, (190, 230, 214), 0.8, halo=0.3)
    stext("MOUTH OPEN.", 120, 540, 250, CREAM, lt, 0.05, seed=7)
    stext("THROAT SHUT.", 120, 540, 420, PINK, lt, ts, seed=8)
    if lt > kw(ln, "underwater") - 0.1: tag("no swamp gets in", 540, 1460, CREAM, 66, lt, kw(ln, "underwater") - 0.1)

SALT = [(np.random.default_rng(40 + k).uniform(0, 1), np.random.default_rng(80 + k).uniform(-1, 1)) for k in range(14)]
def s_salt(lt, t, ln):
    tg = kw(ln, "salt")
    info = croc(1000, 1000, 1.2, 0.4, t, lace=1.0, glands=seq(lt, tg - 0.1, 0.4), blink=blink_at(t, 3.2))
    stext("SALT GLANDS", 150, 540, 240, CREAM, lt, tg - 0.15, seed=10)
    stext("IN THE TONGUE", 96, 540, 390, LIME, lt, kw(ln, "tongues") - 0.1, seed=11)
    if lt > tg and "glands" in info:
        for k, (ph, dx) in enumerate(SALT):
            u = ((lt - tg) * 0.45 + ph) % 1.0
            gx, gy = info["glands"][k % len(info["glands"])]
            x = gx + dx * 70 * u - 160 * u; y = gy - 20 - u * 300; sz = 14 + (k % 3) * 5
            rot = t * 2 + k; c, s_ = math.cos(rot), math.sin(rot)
            sq = np.array([(x + sz * (c * a_ - s_ * b_), y + sz * (s_ * a_ + c * b_)) for a_, b_ in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            m, mx, my = polym(sq); spray(m, mx, my, (250, 250, 246), max(0, 1 - u ** 2), halo=0.5)
    tag("pushes out extra salt", 540, 1460, CREAM, 62, lt, kw(ln, "push") - 0.1)

def s_end(lt, t, ln):
    tc = wt(ln, 2) - 0.1
    u = ease(seq(lt, tc, 0.4))
    stext("SOUNDS FAKE?", 140, 540, 330, CREAM, lt, 0.02, seed=12)
    x0, x1, y0, y1 = 170, 910, 760, 980
    m = rr_mask(x1 - x0, y1 - y0, (y1 - y0) // 2); spray(m, x0, y0, SHAD, 0.9)
    fill_w = int((x1 - x0) * u)
    if fill_w > 30: spray(rr_mask(max(fill_w, y1 - y0), y1 - y0, (y1 - y0) // 2), x0, y0, (92, 140, 60), 1.0)
    r_ = (y1 - y0) / 2; pts = []
    for k in range(40): a_ = math.pi / 2 + math.pi * k / 39; pts.append((x0 + r_ + r_ * math.cos(a_), y0 + r_ + r_ * math.sin(a_)))
    for k in range(40): a_ = -math.pi / 2 + math.pi * k / 39; pts.append((x1 - r_ + r_ * math.cos(a_), y0 + r_ + r_ * math.sin(a_)))
    mm, mx_, my_ = linem(pts, 14, closed=True); spray(mm, mx_, my_, CREAM, 1.0)
    if u < 0.5:
        m_, ox, oy = stencil_mask("FAKE", 100); spray(m_, 640 + ox, 870 + oy, PINK, 1 - u * 1.6, halo=0.6)
    else:
        m_, ox, oy = stencil_mask("TRUE", 100); spray(m_, 440 + ox, 870 + oy, CREAM, min(1, (u - 0.5) * 3), halo=0.6)
    kx = x0 + r_ + (x1 - x0 - 2 * r_) * u; ky = y0 + r_
    m, mx, my = circm(kx, ky, r_ - 18); spray(m, mx, my, YEL, 1.0)
    m, mx, my = polym(ell(kx, ky, 14, r_ - 40)); spray(m, mx, my, SHAD, 1.0)
    mm, mx_, my_ = linem(ell(kx, ky, r_ - 18, r_ - 18, n=60), 10, closed=True); spray(mm, mx_, my_, DEEP, 1.0)
    if u < 0.5: xmark(640, 870, 60, PINK, lt, tc - 0.45, w=20)
    stext("IT'S TRUE.", 150, 540, 1170, LIME, lt, tc + 0.15, seed=13)
    tag("follow for more", 540, 1400, CREAM, 70, lt, wt(ln, 4) - 0.1)

SCN = {"hook": s_hook, "tease": s_tease, "membrane": s_membrane, "nope": s_nope, "valve": s_valve, "water": s_water,
       "salt": s_salt, "end": s_end}
BACK = {"hook": MURAL, "tease": MURAL, "water": MURAL}

# ---------------- music ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(115)
BPM = 84; BT = 60 / BPM
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def ks(at, m_, g=0.03, d=1.4, bright=0.5):
    """Karplus-Strong pluck, vectorised by delay-length blocks."""
    f = mf(m_); L = max(2, int(SR / f)); N = int(d * SR)
    buf = rngm.uniform(-1, 1, L).astype(np.float32)
    buf = buf * bright + np.convolve(buf, np.ones(3) / 3, mode="same") * (1 - bright)
    out = np.zeros(N + L, np.float32); out[:L] = buf
    k = L
    while k < N:
        prev = out[k - L:k]
        nxt = 0.5 * (prev + np.r_[prev[1:], prev[:1]]) * 0.996
        out[k:k + L] = nxt[:min(L, N + L - k)]; k += L
    s = out[:N] * np.exp(-np.arange(N) / SR * 1.2)
    place(music, at, s, g)
def bass(at, m_, g=0.08, d=0.6):
    x = np.arange(int(d * SR)) / SR; f = mf(m_)
    s = (np.sin(2 * np.pi * f * x) + 0.3 * np.sin(4 * np.pi * f * x)) * np.exp(-x * 4.5) * np.minimum(1, x * 300)
    place(music, at, s.astype(np.float32), g)
def pad(at, notes, d, g=0.006):
    x = np.arange(int(d * SR)) / SR; env = np.minimum(1, x / 1.2) * np.minimum(1, (d - x) / 1.2); s = np.zeros_like(x)
    for m_ in notes:
        for dt in (-0.3, 0.3): s += np.sin(2 * np.pi * mf(m_) * (1 + dt / 100) * x)
    place(music, at, (s * env).astype(np.float32), g)
def hiss(at, d=0.32, g=0.045):
    x = np.arange(int(d * SR)) / SR; nz = rngm.normal(0, 1, len(x))
    nz = nz - np.convolve(nz, np.ones(5) / 5, mode="same")        # high-pass: spray hiss
    env = np.minimum(1, x / 0.03) * np.minimum(1, (d - x) / 0.08)
    place(music, at, (nz * env).astype(np.float32), g)
def rattle(at, g=0.06):
    for k in range(3):
        x = np.arange(int(0.05 * SR)) / SR
        s = np.sin(2 * np.pi * (2400 + 300 * k) * x) * np.exp(-x * 120) + rngm.normal(0, 0.4, len(x)) * np.exp(-x * 200)
        place(music, at + k * 0.075, s.astype(np.float32), g)
def croak(at, g=0.035):
    d = 0.32; x = np.arange(int(d * SR)) / SR; f = 110 + 25 * np.sin(np.pi * x / d)
    s = ((np.cumsum(f) / SR) % 1 * 2 - 1) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 26 * x))) * np.sin(np.pi * x / d)
    place(music, at, np.convolve(s, np.ones(5) / 5, mode="same").astype(np.float32), g)
def pop(at, g=0.05):
    x = np.arange(int(0.08 * SR)) / SR; f = 500 + 900 * x / 0.08
    place(music, at, (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-x * 40)).astype(np.float32), g)
CH = [[52, 55, 59], [48, 52, 55], [50, 54, 57], [47, 50, 54]]   # Em C D Bm
PICK = [0, 2, 1, 2, 0, 2, 1, 2]
k_ = 0
while k_ * BT < total + BT:
    tb_ = k_ * BT; bar = (k_ // 4) % 4
    if k_ % 4 == 0: pad(tb_, CH[bar], 4 * BT + 1.2)
    if k_ % 2 == 0: bass(tb_, CH[bar][0] - 12, 0.08)
    else: bass(tb_, CH[bar][2] - 12, 0.05)
    for e in range(2):
        m_ = CH[bar][PICK[(k_ * 2 + e) % 8]] + 12
        ks(tb_ + e * BT / 2 + rngm.uniform(0, 0.012), m_, 0.05 if e == 0 else 0.035)
    k_ += 1
hx = np.arange(n) / SR   # crickets
cr = np.sin(2 * np.pi * 4300 * hx) * (np.sin(2 * np.pi * 28 * hx) > 0.3) * (np.sin(2 * np.pi * 0.9 * hx) > 0.0)
music += cr.astype(np.float32) * 0.004
for at in np.arange(2.5, total, 5.3): croak(at + rngm.uniform(0, 0.8), 0.03)
hook_hit(music, 0.32); hiss(0.0, 0.25, 0.03)
for i, ln in enumerate(LINES):
    if i > 0: whoosh(music, ln["_s"], 0.08, 0.35); rattle(ln["_s"] - 0.22, 0.045); hiss(ln["_s"] + 0.05, 0.3, 0.035)
nope = SC["nope"]
for w_ in ("flick", "wag", "poke"): hiss(nope["_s"] + kw(nope, w_) - 0.1, 0.25, 0.03); hiss(nope["_s"] + kw(nope, w_) + 0.25, 0.2, 0.04)
v = SC["valve"]; pop(v["_s"] + kw(v, "flap"), 0.06)
wa = SC["water"]
for k in range(10): pop(wa["_s"] + 0.3 + k * 0.42 + rngm.uniform(0, 0.15), 0.025)
sl = SC["salt"]
for k in range(8): pop(sl["_s"] + kw(sl, "salt") + k * 0.3, 0.03)
en = SC["end"]; te_ = en["_s"] + wt(en, 2) - 0.1
rattle(te_ - 0.2, 0.06); hiss(te_, 0.4, 0.05); ks(te_ + 0.3, 76, 0.07, 1.6); ks(te_ + 0.38, 79, 0.06, 1.6); ks(te_ + 0.46, 83, 0.06, 1.8)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.42)

# ---------------- captions / progress ----------------
groups = caption_groups(words, 3)
_CB = {}
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 70
    def width(sz): return sum(font("ab", sz).getlength(w_) for w_ in ws) + 26 * (len(ws) - 1)
    while width(size) > 840 and size > 44: size -= 4
    tw = width(size); bw = int(tw + 100); bh = int(size * 1.8)
    x0 = int(540 - bw / 2); y0 = int(CAP_Y - bh / 2)
    spray(rr_mask(bw, bh, 10), x0 + 8, y0 + 10, SHAD, 0.8, img=img, halo=0.5)
    spray(rr_mask(bw, bh, 10), x0, y0, CREAM, 0.97, img=img)
    x = 540 - tw / 2
    for i, w_ in zip(g, ws):
        wl = font("ab", size).getlength(w_); act = words[i][1] <= t < words[i][2]
        if act: spray(rr_mask(int(wl + 26), int(size * 1.25), 8), int(x - 13), int(CAP_Y - size * 0.62), PINK, 1.0, img=img, halo=0.4)
        m, ox, oy = tmask(w_, "ab", size)
        stamp(img, m, x + ox + font("ab", size).getlength(w_) / 2, CAP_Y + 2 + oy, (255, 255, 255) if act else INK)
        x += wl + 26

def progress(img, t):
    pr = min(1.0, t / total); y0 = 1872; px = int(60 + 960 * pr)
    stamp(img, rr_mask(960, 8, 4), 60, y0 - 4, (12, 24, 20), 0.8)
    if px > 64:
        stamp(img, rr_mask(px - 60, 10, 5), 60, y0 - 5, LIME)
        L = 14 + 10 * math.sin(t * 2.3) ** 2
        m, mx, my = linem([(px - 3, y0), (px - 3, y0 + L)], 6); stamp(img, m, mx, my, LIME)
        m, mx, my = circm(px - 3, y0 + L, 5); stamp(img, m, mx, my, LIME)

# ---------------- frame ----------------
def scene_img(ln, lt, t):
    typ = ln["scene"]["type"]
    F.img = BACK.get(typ, DIM).copy()
    SCN[typ](lt, t, ln)
    return F.img

TR = 0.42
def frame_img(t, fi):
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    img = scene_img(ln, lt, t)
    if i > 0 and lt < TR:
        prev = LINES[i - 1]
        old = scene_img(prev, dur(prev) + lt, t)
        u = ease(lt / TR); front = -120 + u * (H + 260)
        edge = front + (N2[PADN + 300, PADN:PADN + W] - 0.5) * 160
        ys = np.arange(H, dtype=np.float32)[:, None]
        k = np.clip((ys - edge[None, :]) / 30, 0, 1)[..., None]          # 1 = still old
        band = np.exp(-((ys - edge[None, :] + 30) / 70) ** 2)[..., None]
        img = img * (1 - k) + old * k
        img = img * (1 - 0.75 * band) + np.array(BASE, np.float32) * 0.75 * band
    caption(img, t)
    img *= WALL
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
