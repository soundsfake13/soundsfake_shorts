"""Day 69 — SALT-REEF style (in seahorses, the dads give birth).
A watercolour-and-gouache reef painted on a DARK ground, full bleed:
- ground: wet-in-wet Prussian-blue → deep-teal washes with soft blooms, salt-technique starbursts (pale crystalline
  specks where salt lifted the pigment), lifted-out light shafts from the surface that drift, cold-press tooth over all;
- reef: branching coral in opera-rose / coral washes, violet sea-fans of rigger lines, swaying sap-green sea grass;
- seahorses are painted, not drawn: a gold-ochre wash body stamped along a curled spine, pooled burnt-sienna edges,
  rose shadow along the back, sienna growth rings, translucent aqua dorsal fin that flutters, white-gouache dots and
  eye glint; the dad's brood pouch is a pale cream glaze that bulges and pulses;
- eggs are orange-gold dots with gouache glints; babies are tiny gold seahorse prints;
- type: Baloo 2 ExtraBold laid in as opaque cream gouache with dry-brush edges and an indigo wash shadow; Caveat
  Brush for painted notes;
- cuts: a wash lifted upward — the new scene rises from the bottom behind a ragged wet edge with rising bubbles;
- ending: a gouache pill switch FAKE → TRUE whose knob is an air bubble; the track floods coral behind it.
Music: original D-major pentatonic kalimba over a slow sea pad, bubble blips on cuts, a bubble burst at the birth.
Usage: python3 engine/styles/day69_saltreef.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]
S = 0.5; LW, LH = int(W * S), int(H * S)

_F = {}
def F(kind, s, wght=800):
    k = (kind, int(s), wght)
    if k not in _F:
        if kind == "n":
            f = ImageFont.truetype(f"{FONTS}/CaveatBrush-Regular.ttf", int(s))
        else:
            f = ImageFont.truetype(f"{FONTS}/Baloo2-VF.ttf", int(s))
            try: f.set_variation_by_axes([wght])
            except Exception: pass
        _F[k] = f
    return _F[k]

C = lambda *v: np.array(v, np.float32)
PRUS = C(16, 46, 72); DEEP = C(10, 28, 52); TEAL = C(30, 112, 124); AQUA = C(124, 200, 196)
CORAL = C(240, 110, 104); ROSE = C(214, 72, 112); GOLD = C(240, 176, 70); SIEN = C(168, 84, 40)
CREAM = C(252, 242, 222); VIOL = C(126, 96, 170); SAP = C(70, 140, 104); ORNG = C(246, 140, 50)

# ---------- noise ----------
def fbm(h, w, seed, octaves=4, base=64):
    r = np.random.default_rng(seed); out = np.zeros((h, w), np.float32); amp = 1.0
    for o in range(octaves):
        s = max(2, base >> o)
        n = r.normal(0, 1, (h // s + 2, w // s + 2)).astype(np.float32)
        out += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) * amp; amp *= 0.5
    return out / 1.6
NZL = fbm(LH, LW, 1, 4, 24)
NZW = fbm(LH, LW, 2, 3, 110)
GR = cv2.GaussianBlur(np.random.default_rng(3).normal(0, 1, (LH, LW)).astype(np.float32), (0, 0), 1.1); GR /= GR.std()
NZT = fbm(H, W, 4, 3, 8)                       # full-res fine noise for dry-brush type
def smooth(a, b, x): u = np.clip((x - a) / (b - a), 0, 1); return u * u * (3 - 2 * u)
def blur(m, s): return cv2.GaussianBlur(m, (0, 0), s)

def make_tooth():
    n = cv2.GaussianBlur(np.random.default_rng(7).normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.6)
    n2 = cv2.GaussianBlur(np.random.default_rng(8).normal(0, 1, (H, W)).astype(np.float32), (0, 0), 5)
    emb = cv2.filter2D(n, -1, np.array([[1, 0, 0], [0, 0, 0], [0, 0, -1]], np.float32))
    return (1.0 + 0.025 * n / n.std() + 0.025 * n2 / n2.std() + 0.022 * emb / emb.std()).astype(np.float32)
TOOTH = make_tooth()

def wash(img, m, col, dens=0.85, edge=0.35, gran=0.12, var=0.2, eb=3, edge_col=None, rag=0.16):
    """Transparent-looking wash: ragged edge, wet-in-wet density variation, pooled darker rim, granulation."""
    if m.max() <= 0.001: return img
    mb = blur(m, 1.3)
    m2 = smooth(0.3, 0.7, mb + rag * NZL * (mb > 0.02))
    rim = np.clip(m2 - blur(m2, eb), 0, 1) * 2.2
    a = np.clip(m2 * dens * (1 + var * NZW) * (1 + gran * GR), 0, 1)[..., None]
    img[:] = img * (1 - a) + col * a
    if edge > 0:
        ec = (col * 0.62) if edge_col is None else edge_col
        r = np.clip(rim * edge, 0, 1)[..., None]
        img[:] = img * (1 - r) + ec * r
    return img

def glaze(img, m, col, a=0.5):
    k = (np.clip(m, 0, 1) * a)[..., None]; img[:] = img * (1 - k) + col * k; return img

def U8(): return np.zeros((LH, LW), np.uint8)
def F32(c): return c.astype(np.float32) / 255.0
def P(x, y): return (int(round(x * S * 16)), int(round(y * S * 16)))   # full-res px -> lowres fixed-point (shift 4)
def circ(c, x, y, r, v=255): cv2.circle(c, P(x, y), max(1, int(r * S * 16)), v, -1, cv2.LINE_AA, 4)
def pline(c, pts, w, v=255): cv2.polylines(c, [np.array([P(*p) for p in pts], np.int32)], False, v, max(1, int(w * S)), cv2.LINE_AA, 4)

# ---------- ground ----------
_BG = {}
def ground(seed=0, light=1.0):
    k = (seed, light)
    if k not in _BG:
        yy = np.linspace(0, 1, LH, dtype=np.float32)[:, None, None]
        img = TEAL * (1 - yy) ** 1.3 * light + DEEP * (1 - (1 - yy) ** 1.3)
        img = img * np.ones((1, LW, 1), np.float32)
        n = fbm(LH, LW, 20 + seed, 4, 90)
        img = img * (1 + 0.16 * n[..., None])
        # backruns / blooms: pale cauliflower rings
        r = np.random.default_rng(30 + seed)
        bm = U8()
        for _ in range(7):
            x, y, rr = r.uniform(0, W), r.uniform(150, H - 300), r.uniform(80, 190)
            circ(bm, x, y, rr)
        bm = F32(bm); bm = smooth(0.3, 0.7, blur(bm, 6) + 0.3 * NZL)
        ring = np.clip(bm - blur(bm, 4), 0, 1) * 2.0
        img = img * (1 + 0.10 * blur(bm, 8)[..., None]) * (1 - 0.25 * ring[..., None])
        # salt starbursts: pale crystalline specks
        salt = np.zeros((LH, LW), np.float32)
        for _ in range(260):
            x, y = int(r.uniform(0, LW)), int(r.uniform(0, LH * 0.92))
            sz = r.uniform(1.5, 5.5)
            cv2.circle(salt, (x, y), int(sz), 1.0, -1, cv2.LINE_AA)
            for a in np.linspace(0, math.pi * 2, 7)[:-1] + r.uniform(0, 1):
                cv2.line(salt, (x, y), (int(x + math.cos(a) * sz * 2.2), int(y + math.sin(a) * sz * 2.2)), 0.5, 1, cv2.LINE_AA)
        salt = blur(salt, 1.6) * (0.6 + 0.4 * (1 - yy[..., 0]))
        img = img + (AQUA - img) * np.clip(salt * 0.55, 0, 0.6)[..., None]
        _BG[k] = img.astype(np.float32)
    return _BG[k].copy()

def make_rays():
    m = np.zeros((LH, LW * 2), np.float32); r = np.random.default_rng(5)
    for _ in range(9):
        x = r.uniform(0, LW * 2); w = r.uniform(10, 40)
        pts = np.array([[x - w, 0], [x + w, 0], [x + w + 260, LH], [x - w + 200, LH]], np.int32)
        cv2.fillPoly(m, [pts], r.uniform(0.4, 1.0))
    m = blur(m, 14)
    yy = np.linspace(0, 1, LH, dtype=np.float32)[:, None]
    return m * np.clip(1 - yy * 1.2, 0, 1) ** 1.5
RAYS = make_rays()
def rays(img, t, a=0.16):
    off = int(t * 9) % LW
    m = RAYS[:, off: off + LW]
    img[:] = img + (AQUA - img) * (m * a)[..., None]

def bubbles(img, t, n=14, seed=0, x0=0, x1=W, speed=90, rmax=9):
    r = np.random.default_rng(seed); c = U8(); hi = U8()
    for _ in range(n):
        bx, ph, rr = r.uniform(x0, x1), r.uniform(0, 1), r.uniform(3, rmax)
        y = H - ((ph * H + t * speed * (rr / 6)) % (H + 80))
        x = bx + 10 * math.sin(t * 2 + ph * 9)
        cv2.circle(c, P(x, y), int(rr * S * 16), 255, 1, cv2.LINE_AA, 4)
        circ(hi, x - rr * 0.35, y - rr * 0.35, rr * 0.28)
    glaze(img, F32(c), AQUA, 0.7); glaze(img, F32(hi), CREAM, 0.9)

# ---------- reef ----------
def branch(c, x, y, ang, ln, w, depth, r):
    if depth == 0 or w < 2: return
    x2, y2 = x + math.cos(ang) * ln, y + math.sin(ang) * ln
    for k in range(9):
        u = k / 8; circ(c, x + (x2 - x) * u, y + (y2 - y) * u, w * (1 - 0.25 * u))
    circ(c, x2, y2, w * 0.95)
    for s in (-1, 1):
        branch(c, x2, y2, ang + s * r.uniform(0.25, 0.6), ln * r.uniform(0.62, 0.8), w * 0.72, depth - 1, r)

_REEF = {}
def reef(layout):
    """Static coral/fan masks per layout: list of ('coral'|'fan'|'rock', x, y, size, seed)."""
    k = tuple(layout)
    if k not in _REEF:
        co, fa, ro = U8(), U8(), U8()
        for kind, x, y, sz, sd in layout:
            r = np.random.default_rng(sd)
            if kind == "coral":
                for a in (-0.5, 0.0, 0.45):
                    branch(co, x + a * sz * 0.3, y, -math.pi / 2 + a * 0.9, sz * 0.38, sz * 0.07, 4, r)
            elif kind == "fan":
                for j in range(22):
                    a = -math.pi / 2 + (j / 21 - 0.5) * 1.9
                    pts = [(x, y)]
                    for q in range(1, 7):
                        rr = sz * q / 6
                        pts.append((x + math.cos(a) * rr + r.normal(0, 6), y + math.sin(a) * rr * 0.9 + r.normal(0, 6)))
                    pline(fa, pts, 5)
                for q in range(2, 7):
                    arc = [(x + math.cos(-math.pi / 2 + (j / 20 - 0.5) * 1.9) * sz * q / 6.3,
                            y + math.sin(-math.pi / 2 + (j / 20 - 0.5) * 1.9) * sz * q / 6.3 * 0.9) for j in range(21)]
                    pline(fa, arc, 3)
            else:
                for q in range(5):
                    cv2.ellipse(ro, P(x + r.uniform(-0.6, 0.6) * sz, y + r.uniform(0, 0.3) * sz), (int(sz * r.uniform(0.5, 0.8) * S * 16), int(sz * r.uniform(0.3, 0.45) * S * 16)), 0, 0, 360, 255, -1, cv2.LINE_AA, 4)
        _REEF[k] = (F32(co), F32(fa), F32(ro))
    return _REEF[k]

def paint_reef(img, layout, t, grass=()):
    co, fa, ro = reef(layout)
    wash(img, ro, C(14, 36, 54), 0.8, 0.35, edge_col=TEAL * 0.6)
    wash(img, fa, VIOL, 0.75, 0.2, rag=0.05)
    g = U8()
    for gx, gy, gh in grass:
        for j in range(5):
            hh = gh * (0.7 + 0.3 * ((j * 7) % 5) / 4)
            pts = [(gx + (j - 2) * 22 + (j - 2) * 10 * q / 8 + 45 * math.sin(t * 1.4 + j * 0.8 + q * 0.45 + gx) * (q / 8) ** 1.5, gy - hh * q / 8) for q in range(9)]
            pline(g, pts, 18)
    wash(img, F32(g), SAP, 0.85, 0.3)
    wash(img, co, CORAL, 0.92, 0.5, edge_col=ROSE * 0.8)
    glaze(img, np.clip(co - shift(co, 0, 3), 0, 1), CREAM, 0.35)

def shift(m, dx, dy): return np.roll(np.roll(m, dy, 0), dx, 1)

# ---------- seahorse ----------
SPINE = [(0.00, -0.47, 0.055), (-0.045, -0.38, 0.07), (-0.03, -0.28, 0.065), (0.01, -0.17, 0.09), (0.03, -0.05, 0.12),
         (0.02, 0.07, 0.115), (-0.03, 0.17, 0.085), (-0.09, 0.25, 0.06), (-0.10, 0.33, 0.045), (-0.06, 0.40, 0.036),
         (0.01, 0.42, 0.03), (0.06, 0.38, 0.024), (0.06, 0.32, 0.019), (0.02, 0.30, 0.015), (0.00, 0.33, 0.011)]
def catmull(pts, n=10):
    pts = [pts[0]] + list(pts) + [pts[-1]]; out = []
    for i in range(1, len(pts) - 2):
        p0, p1, p2, p3 = [np.array(p, np.float32) for p in pts[i - 1: i + 3]]
        for k in range(n):
            u = k / n
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3))
    out.append(np.array(pts[-2], np.float32)); return out

def seahorse(img, cx, cy, s, t, flip=False, pouch=1.0, female=False, rot=0.0, seed=0, glow=0.0):
    fx = -1 if flip else 1
    ca, sa = math.cos(rot), math.sin(rot)
    def X(x, y):
        x *= fx; return cx + (x * ca - y * sa) * s, cy + (x * sa + y * ca) * s
    sp = [(x, y, w * (0.82 if female and 3 <= i <= 6 else 1.0)) for i, (x, y, w) in enumerate(SPINE)]
    # tail curl breathes a little
    sp = [(x + (0.012 * math.sin(t * 1.7 + seed) if i >= 9 else 0), y, w) for i, (x, y, w) in enumerate(sp)]
    pts = catmull(sp, 10)
    B, R, Fn, Po, Sh = U8(), U8(), U8(), U8(), U8()
    for p in pts:
        x, y = X(p[0], p[1]); circ(B, x, y, p[2] * s * 0.5)
    hx, hy = X(0.035, -0.40); circ(B, hx, hy, 0.072 * s)
    for k in range(12):
        u = k / 11; x, y = X(0.09 + 0.19 * u, -0.405 + 0.035 * u); circ(B, x, y, (0.024 + 0.008 * u ** 3) * s)
    for (x, y, r) in [(0.0, -0.50, 0.026), (0.02, -0.525, 0.018), (-0.015, -0.515, 0.016)]:
        circ(B, *X(x, y), r * s)
    if not female and pouch > 0:
        px, py = X(0.075, 0.03)
        cv2.ellipse(B, P(px, py), (int(0.08 * pouch * s * S * 16), int(0.115 * s * S * 16)), math.degrees(rot), 0, 360, 255, -1, cv2.LINE_AA, 4)
        cv2.ellipse(Po, P(*X(0.085, 0.035)), (int(0.065 * pouch * s * S * 16), int(0.095 * s * S * 16)), math.degrees(rot), 0, 360, 255, -1, cv2.LINE_AA, 4)
    # rings
    for i in range(4, len(pts) - 4, 5):
        p, q = pts[i - 1], pts[i + 1]; d = q[:2] - p[:2]; nrm = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-6)
        a = p[:2] + nrm * p[2] * 0.48; b = p[:2] - nrm * p[2] * 0.48
        pline(R, [X(*a), X(*b)], max(2, s * 0.006))
    # back shadow side
    for p in pts[:70]:
        x, y = X(p[0] - 0.03, p[1]); circ(Sh, x, y, p[2] * s * 0.3)
    # dorsal fin (flutters)
    fl = math.sin(t * 9 + seed) * 0.012
    base = [(-0.035, -0.17), (-0.04, 0.05)]
    arc = [(-0.045 - (0.10 + fl) * math.sin(math.pi * j / 8) ** 0.7 - 0.006 * math.sin(j * 1.7 + t * 12), -0.17 + 0.22 * j / 8) for j in range(9)]
    poly = [base[0]] + arc + [base[1]]
    cv2.fillPoly(Fn, [np.array([P(*X(*q)) for q in poly], np.int32)], 255, cv2.LINE_AA, 4)
    Bf, Ff = F32(B), F32(Fn)
    wash(img, Ff, AQUA, 0.45, 0.5, edge_col=CREAM, rag=0.06)
    fr = U8()
    for j in range(0, 9, 2): pline(fr, [X(*base[0]) if j < 4 else X(*base[1]), X(*arc[j])], 2)
    glaze(img, F32(fr), CREAM, 0.35)
    body = ROSE * 0.6 + GOLD * 0.4 if female else GOLD
    if glow > 0: glaze(img, blur(Bf, 18), C(255, 220, 150), glow)
    wash(img, Bf, body, 0.95, 0.55, edge_col=SIEN * 0.8, gran=0.07)
    wash(img, F32(Sh) * Bf, ROSE if not female else VIOL, 0.42, 0.0, rag=0.25)
    glaze(img, F32(R) * Bf, SIEN, 0.6)
    if not female and pouch > 0:
        wash(img, F32(Po), C(250, 214, 168), 0.65, 0.4, edge_col=C(230, 140, 90), rag=0.1)
    # eye + gouache dots
    ex, ey = X(0.048, -0.415); e = U8(); circ(e, ex, ey, 0.02 * s); glaze(img, F32(e), DEEP, 0.95)
    e = U8(); circ(e, ex + 0.006 * s, ey - 0.007 * s, 0.007 * s)
    r = np.random.default_rng(seed + 3)
    for p in pts[8:80:6]:
        circ(e, *X(p[0] - p[2] * 0.25 + r.normal(0, 0.006), p[1]), 0.006 * s)
    glaze(img, F32(e), CREAM, 0.95)
    return X

_BABY = {}
def baby_sprite(sz):
    if sz not in _BABY:
        c = U8(); pts = catmull(SPINE, 6); s = sz; cx, cy = 130, 140
        for p in pts: circ(c, cx + p[0] * s, cy + p[1] * s, max(2.0, p[2] * s * 0.75))
        for k in range(5): circ(c, cx + (0.09 + 0.17 * k / 4) * s, cy + (-0.405 + 0.035 * k / 4) * s, max(1.6, 0.04 * s))
        circ(c, cx + 0.035 * s, cy - 0.40 * s, 0.1 * s)
        m = blur(F32(c)[: int(280 * S), : int(280 * S)], 0.6)
        ys, xs = np.nonzero(m > 0.01); m = m[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
        _BABY[sz] = m
    return _BABY[sz]

def stamp(M, spr, x, y, flip=False):
    spr = spr[:, ::-1] if flip else spr
    h, w = spr.shape; x0, y0 = int(x * S - w / 2), int(y * S - h / 2)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(LW, x0 + w), min(LH, y0 + h)
    if xa >= xb or ya >= yb: return
    M[ya:yb, xa:xb] = np.maximum(M[ya:yb, xa:xb], spr[ya - y0: yb - y0, xa - x0: xb - x0])

def eggs(img, pts, r=13):
    e, h = U8(), U8()
    for x, y in pts: circ(e, x, y, r); circ(h, x - r * 0.3, y - r * 0.35, r * 0.3)
    wash(img, F32(e), ORNG, 0.95, 0.5, edge_col=SIEN, rag=0.05); glaze(img, F32(h), CREAM, 0.9)

# ---------- full-res gouache type ----------
_TM = {}
def tmask(s, size, kind="b", wght=800):
    k = (s, size, kind, wght)
    if k not in _TM:
        f = F(kind, size, wght); bb = f.getbbox(s); w = bb[2] + 30; h = int(size * 1.45) + 20
        im = Image.new("L", (w, h), 0); ImageDraw.Draw(im).text((15, 10), s, font=f, fill=255)
        m = np.asarray(im, np.float32) / 255
        ys = np.nonzero(m.max(1) > 0)[0]; xs = np.nonzero(m.max(0) > 0)[0]
        _TM[k] = m[max(0, ys[0] - 4): ys[-1] + 5, max(0, xs[0] - 4): xs[-1] + 5]
    return _TM[k]

def text(rgb, s, size, x, y, col=CREAM, prog=1.0, kind="b", anchor="c", maxw=980, alpha=1.0, shadow=0.7):
    m = tmask(s, size, kind)
    while m.shape[1] > maxw and size > 30: size -= 6; m = tmask(s, size, kind)
    h, w = m.shape
    x0 = int(x - w / 2) if anchor == "c" else int(x); y0 = int(y)
    if prog < 1:   # brush reveal left -> right with ragged front
        xx = np.arange(w, dtype=np.float32)[None, :]
        front = prog * (w + 60) - 30 + 22 * NZT[:h, :1]
        m = m * np.clip((front - xx) / 18, 0, 1)
    pad = 26
    xa, ya = max(0, x0 - pad), max(0, y0 - pad); xb, yb = min(W, x0 + w + pad), min(H, y0 + h + pad)
    if xa >= xb or ya >= yb: return
    big = np.zeros((yb - ya, xb - xa), np.float32)
    sx, sy = x0 - xa, y0 - ya
    cx0, cy0 = max(0, -sx), max(0, -sy)
    big[max(0, sy): sy + h, max(0, sx): sx + w] = m[cy0: (yb - ya) - sy, cx0: (xb - xa) - sx]
    reg = rgb[ya:yb, xa:xb]
    sh = shift(blur(big, 7), 6, 9) * shadow * alpha
    reg[:] = reg * (1 - sh[..., None]) + DEEP * sh[..., None]
    a = smooth(0.34, 0.6, blur(big, 0.9) + 0.05 * NZT[ya:yb, xa:xb]) * alpha
    rim = np.clip(a - blur(a, 2.2), 0, 1) * 0.55
    c = col * (1 + 0.04 * NZT[ya:yb, xa:xb][..., None])
    reg[:] = reg * (1 - a[..., None]) + c * a[..., None]
    reg[:] = reg * (1 - rim[..., None] * 0.5) + (col * 0.72) * (rim[..., None] * 0.5)

def titles(rgb, ln, lt, rows, y, gap=14, delay=0.18, speed=0.35):
    """rows: [(text, size, colour)] revealed by a brush stroke each."""
    for k, (s, size, col) in enumerate(rows):
        p = 1.0 if lt >= 99 else ease((lt - k * delay) / speed)
        if p > 0: text(rgb, s, size, W / 2, y, col, p)
        y += int(size * 1.08) + gap
    return y

def wstart(ln, k):
    w0 = ln.get("_w0", 0)
    return (words[min(w0 + k, len(words) - 1)][1] - ln["_s"]) if words else 0

# ---------- scenes: return (lowres img, list of full-res post ops) ----------
REEF_A = [("rock", 120, 1560, 220, 1), ("coral", 140, 1540, 420, 2), ("fan", 930, 1560, 330, 3), ("rock", 960, 1600, 200, 4)]
REEF_B = [("coral", 1010, 1620, 300, 5), ("fan", 150, 1560, 300, 6), ("rock", 540, 1640, 340, 7)]
REEF_C = [("fan", 110, 1600, 260, 8), ("coral", 980, 1600, 300, 9)]

def hook(ln, lt, dur, t):
    img = ground(0); rays(img, t)
    paint_reef(img, REEF_A, t, grass=[(300, 1620, 240), (760, 1640, 200)])
    bubbles(img, t, 12, 1)
    puls = 1.0 + 0.05 * math.sin(t * 5)
    X = seahorse(img, 560, 1170 + 12 * math.sin(t * 1.6), 760, t, pouch=puls, rot=0.05 * math.sin(t * 1.2), seed=1)
    # a few babies peeking out
    M = np.zeros((LH, LW), np.float32); sp = baby_sprite(104)
    px, py = X(0.16, 0.05)
    for k in range(6):
        ph = (t * 0.35 + k / 6) % 1
        stamp(M, sp, px + 40 + ph * (180 + 30 * k) , py - 30 - ph * (220 + 40 * math.sin(k * 2)) , flip=k % 2 == 0)
    wash(img, M, GOLD, 0.95, 0.4, edge_col=SIEN, rag=0.05)
    def post(rgb):
        titles(rgb, ln, 99, [("IN SEAHORSES,", 112, CREAM), ("THE DADS", 178, GOLD * 0.35 + CREAM * 0.65), ("GIVE BIRTH.", 150, CREAM)], 200)
    return img, post

def tease(ln, lt, dur, t):
    img = ground(1, 0.8); rays(img, t, 0.12)
    z = 1.0 + 0.06 * lt
    pul = 1.0 + 0.10 * max(0, math.sin(lt * 7)) ** 3
    seahorse(img, 440, 1420, 1450 * z, t, pouch=pul, rot=0.12, seed=2, glow=0.25 + 0.2 * math.sin(lt * 7))
    bubbles(img, t, 16, 2, speed=140)
    def post(rgb):
        titles(rgb, ln, lt, [("WAIT FOR", 130, CREAM), ("THE BIRTH…", 150, CORAL * 0.25 + CREAM * 0.75)], 210)
        text(rgb, "it's wild", 92, 760, 600, AQUA * 0.4 + CREAM * 0.6, ease((lt - 0.7) / 0.3), kind="n")
    return img, post

def eggsc(ln, lt, dur, t):
    img = ground(2); rays(img, t)
    paint_reef(img, REEF_B, t, grass=[(420, 1650, 180)])
    seahorse(img, 290, 1060 + 10 * math.sin(t * 1.5), 600, t, female=True, rot=0.12, seed=3)
    X = seahorse(img, 790, 1060 + 10 * math.sin(t * 1.5 + 1), 620, t, flip=True, pouch=1.0, rot=-0.12, seed=4)
    # egg stream: from her belly to his pouch, arcing
    ax, ay = 290 + 0.04 * 600, 1060 + 0.10 * 600
    bx, by = X(0.09, 0.01)
    n = int(np.clip((lt - 0.25) / 0.08, 0, 22)); pts = []
    for k in range(n):
        u = ((lt * 0.9 - k * 0.07) % 1.0)
        x = ax + (bx - ax) * u; y = ay + (by - ay) * u - math.sin(u * math.pi) * 140
        pts.append((x, y))
    eggs(img, pts, 13)
    def post(rgb):
        titles(rgb, ln, lt, [("MOM GIVES", 118, CREAM), ("DAD HER EGGS", 128, ORNG * 0.45 + CREAM * 0.55)], 220)
        text(rgb, "mom", 74, 230, 1390, CREAM, ease((lt - 0.4) / 0.3), kind="n")
        text(rgb, "dad's pouch", 74, 740, 1400, CREAM, ease((lt - 0.8) / 0.3), kind="n")
    return img, post

def pouch_view(img, t, inner_col, inner_a):
    cx, cy, r = 540, 1010, 360
    m = U8(); circ(m, cx, cy, r + 14 * math.sin(t * 2)); M = F32(m)
    wash(img, M, C(246, 206, 160), 0.55, 0.9, edge_col=C(232, 130, 92), rag=0.08)
    glaze(img, blur(M, 4) * smooth(0.5, 1, M), inner_col, inner_a)
    return cx, cy, r

def carry(ln, lt, dur, t):
    img = ground(3, 0.9); rays(img, t, 0.1)
    cx, cy, r = pouch_view(img, t, ROSE, 0.15)
    rnd = np.random.default_rng(11); grow = ease((lt - 0.4) / max(0.5, dur - 1.0))
    pos = [(cx + rr * math.cos(a), cy + rr * math.sin(a)) for a, rr in zip(rnd.uniform(0, 6.3, 34), np.sqrt(rnd.uniform(0, 1, 34)) * (r - 60))]
    if grow < 0.5:
        eggs(img, [(x + 4 * math.sin(t * 3 + i), y) for i, (x, y) in enumerate(pos)], 16 + 6 * grow)
    else:
        eggs(img, pos[::2], 18 * (1.6 - grow))
        M = np.zeros((LH, LW), np.float32); sp = baby_sprite(int(70 + 40 * (grow - 0.5)))
        for i, (x, y) in enumerate(pos[1::2]): stamp(M, sp, x, y + 4 * math.sin(t * 3 + i), flip=i % 2 == 1)
        wash(img, M, GOLD, 0.95, 0.4, edge_col=SIEN, rag=0.05)
    bubbles(img, t, 10, 3)
    week = 1 + int(3 * ease((lt - 0.3) / max(0.5, dur - 0.8)))
    def post(rgb):
        titles(rgb, ln, lt, [("HE CARRIES THEM", 108, CREAM)], 190)
        text(rgb, f"WEEK {week}", 170, W / 2, 340, GOLD * 0.4 + CREAM * 0.6)
        text(rgb, "2 to 4 weeks, depending on the species", 58, W / 2, 1430, CREAM, ease((lt - 1.0) / 0.4), kind="n")
    return img, post

def water(ln, lt, dur, t):
    img = ground(4, 0.9); rays(img, t, 0.1)
    u = ease((lt - 0.3) / max(0.6, dur - 0.6))
    cx, cy, r = pouch_view(img, t, ROSE * (1 - u) + TEAL * u, 0.55)
    w = U8()
    for k in range(5):
        yy = cy - 200 + k * 95
        pts = [(cx - r + 40 + j * 20, yy + 14 * math.sin(j * 0.5 + t * 3 + k)) for j in range(int((2 * r - 80) / 20))]
        pts = [p for p in pts if (p[0] - cx) ** 2 + (p[1] - cy) ** 2 < (r - 30) ** 2]
        if len(pts) > 1: pline(w, pts, 6)
    glaze(img, F32(w), CREAM, 0.45)
    M = np.zeros((LH, LW), np.float32); sp = baby_sprite(130)
    for i, (x, y) in enumerate([(430, 930), (620, 980), (500, 1110), (660, 1150), (400, 1080)]):
        stamp(M, sp, x + 8 * math.sin(t * 2 + i), y, flip=i % 2 == 0)
    wash(img, M, GOLD, 0.95, 0.4, edge_col=SIEN, rag=0.05)
    bubbles(img, t, 10, 4)
    # gauge
    g = U8(); cv2.rectangle(g, P(200, 1440), P(880, 1462), 255, -1, cv2.LINE_AA, 4)
    gx = U8(); cv2.rectangle(gx, P(200, 1440), P(200 + 680 * u, 1462), 255, -1, cv2.LINE_AA, 4)
    k_ = U8(); circ(k_, 200 + 680 * u, 1451, 26)
    wash(img, F32(g), CREAM, 0.4, 0.3); wash(img, F32(gx), AQUA, 0.9, 0.3); wash(img, F32(k_), CREAM, 0.95, 0.4)
    def post(rgb):
        titles(rgb, ln, lt, [("HE TUNES THE", 118, CREAM), ("POUCH WATER", 140, AQUA * 0.5 + CREAM * 0.5)], 200)
        text(rgb, "body fluid", 58, 200, 1360, CREAM, 1.0, kind="n", anchor="l")
        text(rgb, "seawater", 58, 880 - 190, 1360, CREAM, 1.0, kind="n", anchor="l")
    return img, post

def push(ln, lt, dur, t):
    img = ground(5, 0.85); rays(img, t, 0.12)
    paint_reef(img, REEF_C, t, grass=[(820, 1650, 200)])
    c = max(0, math.sin(lt * 9)) ** 4
    X = seahorse(img, 470, 1080, 820, t, pouch=1.0 + 0.16 * c, rot=0.06 - 0.08 * c, seed=6, glow=0.35 * c)
    # motion strokes around the pouch
    px, py = X(0.16, 0.03); m = U8()
    for k in range(3):
        a = -0.6 + k * 0.6; r0 = 90 + 30 * c
        pline(m, [(px + math.cos(a) * r0, py + math.sin(a) * r0), (px + math.cos(a) * (r0 + 70), py + math.sin(a) * (r0 + 70))], 10)
    glaze(img, F32(m), CREAM, 0.8 * c)
    def post(rgb):
        sz = int(150 + 18 * c)
        titles(rgb, ln, lt, [("THEN COME THE", 104, CREAM)], 200)
        text(rgb, "CONTRACTIONS", sz, W / 2 + 6 * math.sin(lt * 40) * c, 330, CORAL * 0.55 + CREAM * 0.45, ease((lt - 0.3) / 0.3))
    return img, post

def burst(ln, lt, dur, t):
    img = ground(5, 0.85); rays(img, t, 0.12)
    paint_reef(img, REEF_C, t, grass=[(820, 1650, 200)])
    c = max(0, math.sin(lt * 9)) ** 4
    X = seahorse(img, 300, 1150, 640, t, pouch=1.0 + 0.1 * c - 0.25 * ease(lt / dur), rot=0.05, seed=6)
    px, py = X(0.16, 0.03)
    rnd = np.random.default_rng(12); n = 150
    ang = rnd.uniform(-1.4, 0.9, n); spd = rnd.uniform(260, 720, n); t0 = rnd.uniform(0, 1.8, n); szs = rnd.choice([60, 76, 92], n)
    M = np.zeros((LH, LW), np.float32)
    for i in range(n):
        a = lt - 0.15 - t0[i]
        if a <= 0: continue
        d = spd[i] * (1 - math.exp(-a * 1.6)) * 1.5
        x = px + math.cos(ang[i]) * d + 20 * math.sin(t * 2 + i); y = py + math.sin(ang[i]) * d - a * 40
        if d > 70 and -40 < x < W + 40 and 690 < y < 1530: stamp(M, baby_sprite(int(szs[i])), x, y, flip=i % 3 == 0)
    wash(img, M, GOLD, 0.95, 0.35, edge_col=SIEN, rag=0.04)
    bubbles(img, t, 30, 5, x0=200, x1=900, speed=200, rmax=12)
    cnt = int(1000 * ease((lt - 0.2) / max(0.6, dur - 0.9)))
    def post(rgb):
        text(rgb, "UP TO", 110, W / 2, 190, CREAM)
        text(rgb, f"{cnt:,}", 230, W / 2, 310, GOLD * 0.4 + CREAM * 0.6)
        text(rgb, "BABIES AT ONCE!", 104, W / 2, 570, CREAM, ease((lt - 0.4) / 0.3))
    return img, post

def end(ln, lt, dur, t):
    img = ground(0); rays(img, t)
    paint_reef(img, REEF_A, t, grass=[(300, 1620, 240), (760, 1640, 200)])
    bubbles(img, t, 12, 1)
    ca = ln["scene"].get("click_at", 0.45); u = ease((lt - ca) / 0.35)
    x0, x1, y = 250, 830, 900
    tr = U8(); cv2.rectangle(tr, P(x0, y - 70), P(x1, y + 70), 255, -1, cv2.LINE_AA, 4)
    circ(tr, x0, y, 70); circ(tr, x1, y, 70)
    wash(img, F32(tr), PRUS * 0.6, 0.85, 0.6, edge_col=CREAM * 0.8)
    kx = x0 + (x1 - x0) * u
    fl = U8(); cv2.rectangle(fl, P(x0, y - 56), P(kx, y + 56), 255, -1, cv2.LINE_AA, 4); circ(fl, x0, y, 56); circ(fl, kx, y, 56)
    wash(img, F32(fl), CORAL, 0.92, 0.5, edge_col=ROSE)
    k = U8(); circ(k, kx, y, 66); kh = U8(); circ(kh, kx - 22, y - 24, 16)
    wash(img, F32(k), AQUA * 0.4 + CREAM * 0.6, 0.85, 0.8, edge_col=CREAM)
    glaze(img, F32(kh), C(255, 255, 255), 0.95)
    seahorse(img, 540, 1330, 300, t, pouch=1.0, rot=0.05 * math.sin(t * 1.5), seed=7)
    def post(rgb):
        text(rgb, "SOUNDS FAKE?", 128, W / 2, 330, CREAM)
        text(rgb, "IT'S TRUE.", 150, W / 2, 480, GOLD * 0.4 + CREAM * 0.6, ease((lt - ca - 0.1) / 0.3))
        text(rgb, "FAKE", 70, x0 - 110, y - 160, CREAM, 1.0, alpha=1 - 0.6 * u)
        text(rgb, "TRUE", 70, x1 + 110, y - 160, CREAM, 1.0, alpha=0.4 + 0.6 * u)
        text(rgb, "Follow for more.", 90, W / 2, 1030, CREAM, ease((lt - ca - 0.3) / 0.3), kind="n")
    return img, post

SCENES = {"hook": hook, "tease": tease, "eggs": eggsc, "carry": carry, "water": water, "push": push, "burst": burst, "end": end}

# ---------- narration + music ----------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32)

def kalimba(f, dur=1.6, amp=1.0):
    s = np.arange(int(dur * SR)) / SR
    sig = np.sin(2 * np.pi * f * s) + 0.25 * np.sin(2 * np.pi * f * 5.93 * s) * np.exp(-s * 18) + 0.12 * np.sin(2 * np.pi * f * 2 * s) * np.exp(-s * 5)
    return (amp * sig * np.exp(-s * 3.2) * np.clip(s / 0.003, 0, 1)).astype(np.float32)
def pad(freqs, dur):
    s = np.arange(int(dur * SR)) / SR
    sig = sum(np.sin(2 * np.pi * f * s + 0.3 * np.sin(2 * np.pi * 0.25 * s)) + 0.5 * np.sin(2 * np.pi * f * 1.004 * s) for f in freqs)
    env = np.clip(s / 1.0, 0, 1) * np.clip((dur - s) / 1.0, 0, 1)
    return (sig * env / len(freqs)).astype(np.float32)
def blip(at, gain=0.1, f0=300):
    s = np.arange(int(0.12 * SR)) / SR
    f = f0 + 1600 * s / 0.12
    place(music, at, (np.sin(np.cumsum(2 * np.pi * f / SR)) * np.exp(-s * 30) * np.clip(s / 0.005, 0, 1)).astype(np.float32), gain)

CH = [(146.83, 220.0, 293.66), (123.47, 185.0, 246.94), (98.0, 146.83, 246.94), (110.0, 164.81, 220.0)]   # D Bm G A
PENT = [587.33, 659.25, 739.99, 880.0, 987.77, 1174.66]
rng = np.random.default_rng(69); BEAT = 0.375
for k in range(int(total / 3.0) + 1):
    place(music, k * 3.0, pad(CH[k % 4], 3.8), 0.08)
    place(music, k * 3.0, kalimba(CH[k % 4][0], 2.5), 0.08)
idx = 2
for k in range(int(total / BEAT)):
    if rng.random() < 0.62:
        idx = int(np.clip(idx + rng.choice([-2, -1, 1, 2]), 0, len(PENT) - 1))
        place(music, k * BEAT, kalimba(PENT[idx], 1.4), 0.045)
hook_hit(music, 0.3); blip(0.03, 0.12)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]; st = ln["scene"]["type"]
    if i > 0: whoosh(music, s0 - 0.1, 0.08, 0.45); blip(s0 - 0.04, 0.09, 260 + 40 * i)
    if st == "eggs":
        for k in range(8): blip(s0 + 0.4 + k * 0.18, 0.035, 500 + 30 * k)
    if st == "push":
        tt = np.arange(int(0.4 * SR)) / SR
        for k in range(int((ln["_se"] - s0) * 9 / (2 * math.pi)) + 1):
            place(music, s0 + (math.pi / 2 + 2 * math.pi * k) / 9 - 0.05, (np.sin(2 * np.pi * 55 * tt) * np.exp(-tt * 9)).astype(np.float32), 0.22)
    if st == "burst":
        for k in range(40): blip(s0 + 0.15 + rng.uniform(0, 1.8), 0.04, rng.uniform(300, 900))
    if st == "end":
        c = s0 + ln["scene"].get("click_at", 0.45); blip(c, 0.16, 400)
        for j, fq in enumerate((587.33, 739.99, 880.0, 1174.66)): place(music, c + 0.25 + j * 0.08, kalimba(fq, 1.6), 0.09)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.45)

# ---------- compositing ----------
groups = caption_groups(words, 3)
CR8 = tuple(int(v) for v in CREAM); PR8 = (16, 40, 66); CO8 = (232, 92, 92)
def caption(O, t):
    gi, g = group_at(groups, words, t)
    if g is None: return
    ws = [words[i][0] for i in g]; size = 78; f = F("b", size, 800)
    while f.getlength(" ".join(ws)) > W - 220 and size > 44: size -= 4; f = F("b", size, 800)
    gap = f.getlength(" ") + 14
    tw_ = sum(f.getlength(w) for w in ws) + gap * (len(ws) - 1); x = (W - tw_) / 2; y = 1585
    d = ImageDraw.Draw(O)
    d.rounded_rectangle([x - 36 + 5, y - 16 + 9, x + tw_ + 36 + 5, y + size + 26 + 9], radius=40, fill=(6, 18, 34, 120))
    d.rounded_rectangle([x - 36, y - 16, x + tw_ + 36, y + size + 26], radius=40, fill=CR8 + (248,))
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2]; wl = f.getlength(w)
        if on: d.rounded_rectangle([x - 10, y - 4, x + wl + 10, y + size + 14], radius=22, fill=CO8 + (255,))
        d.text((x, y - size * 0.18), w, font=f, fill=CR8 if on else PR8); x += wl + gap

def scene_rgb(t, ln):
    lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]
    img, post = SCENES[ln["scene"]["type"]](ln, lt, dur, t)
    rgb = cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)
    post(rgb)
    return rgb

EDGE = fbm(1, W, 9, 3, 60)[0] * 50
def frame(t, fi):
    lines = spec["lines"]; ln = active_line(spec, t) or lines[0]; i = lines.index(ln)
    rgb = scene_rgb(t, ln)
    if i > 0:   # lifted wash: new scene rises from the bottom behind a ragged wet edge
        ph = (t - (ln["_s"] - 0.12)) / 0.42
        if ph < 1:
            old = scene_rgb(ln["_s"] - 0.12, lines[i - 1])
            yfront = H + 120 - (H + 260) * eout(ph)
            YY = np.arange(H, dtype=np.float32)[:, None]
            front = yfront + EDGE[None, :] + 30 * np.sin(np.arange(W)[None, :] / 70 + i)
            m = np.clip((YY - front) / 20, 0, 1)[..., None]
            rgb = rgb * m + old * (1 - m)
            tide = np.exp(-((YY - front - 10) / 12) ** 2)[..., None] * 0.6
            rgb = rgb * (1 - tide) + AQUA * tide
    if t > total - 0.45:
        a = ease((t - (total - 0.45)) / 0.45)
        rgb = rgb * (1 - a) + scene_rgb(lines[0]["_s"], lines[0]) * a
    rgb = rgb * TOOTH[..., None]
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).convert("RGBA")
    O = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    caption(O, t)
    d = ImageDraw.Draw(O)
    d.rounded_rectangle([30, H - 16, W - 30, H - 6], radius=5, fill=(252, 242, 222, 60))
    pw = int((W - 60) * t / total)
    if pw > 1:
        d.rounded_rectangle([30, H - 16, 30 + pw, H - 6], radius=5, fill=(240, 176, 70, 240))
        d.ellipse([30 + pw - 11, H - 22, 30 + pw + 11, H], outline=(252, 242, 222, 255), width=3, fill=(124, 200, 196, 200))
    im.alpha_composite(O)
    return im.convert("RGB").tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=26); print(f"done {total:.1f}s")
