"""Day 95 — EBRU style (Jupiter's Great Red Spot is bigger than Earth).
Turkish marbled paper (ebru) that keeps moving on the bath, as if the camera looked down into the marbling tray:
- Jupiter's cloud belts are a COMBED marbling sheet, generated procedurally like real marbling: horizontal paint
  bands in cream / ochre / tan / rust / umber, pulled into waves by a wide comb, chevroned by a fine comb, and
  twisted into little stylus curls; thin dark "veins" where the colours meet, pale pinhole speckles in the paint;
- the Great Red Spot is a stack of eccentric rust / salmon / cream paint DROPS twisted by a stylus into a spiral;
  it pushes the bands aside exactly like a marbling drop (the bands squeeze and flow around it), and its spiral
  turns; during the winds line it spins hard;
- Earth is a blue ink drop with green drops for land and a white swirl for clouds, marbled the same way;
- the history line switches to a stone-ebru sheet (taş ebru: overlapping drops with veins) in sepia;
- every title sits on a cream bookbinder's spine label (umber frame, double rule) in Abril Fatface with small caps in
  IM Fell English SC; labels settle with a soft overshoot;
- every cut is a COMB PULLED THROUGH THE BATH: the new picture starts raked into ripples that relax flat;
- captions: Abril Fatface, cream with a thick umber outline on a soft dark band, active word in marigold;
  progress bar = a rust paint line with a drop at its head;
- ending: a spine-label slide switch FAKE / TRUE whose knob is a tiny marbled Red Spot; on "It's" it slides to TRUE
  and a fresh paint drop lands under it, pushing the whole sheet outward in rings; last frames dissolve to the hook.
Music: original D-dorian plucked-harp arpeggio (96 bpm) over a soft low drone, water drips on drops, swishes on combs.
Usage: python3 engine/styles/day95_ebru.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

CREAM = (246, 236, 214); UMBER = (62, 34, 22); RUST = (176, 70, 40); MARIGOLD = (255, 190, 64)
SALMON = (222, 132, 92); TEAL = (40, 150, 120); INKBLUE = (34, 70, 140)
CAP_Y = 1622

FONTFILE = {"A": "AbrilFatface-Regular.ttf", "S": "IMFeENsc28P.ttf"}
_F = {}
def font(kind, s):
    k = (kind, int(s))
    if k not in _F: _F[k] = ImageFont.truetype(os.path.join(FONTS, FONTFILE[kind]), int(s))
    return _F[k]

LINES = spec["lines"]
voice, words, total = narrate(spec, lead=0.08)
def wt(ln, k): return words[min(ln["_w0"] + k, ln["_w1"] - 1)][1] - ln["_s"]
def kw(ln, word, after=0):
    for i in range(ln["_w0"] + after, ln["_w1"]):
        if word.lower() in words[i][0].lower(): return words[i][1] - ln["_s"]
    return 0.0
def seq(lt, a, d): return float(np.clip((lt - a) / d, 0, 1))
def click_at(ln): return wt(ln, 2) - 0.03
SC = {ln["scene"]["type"]: ln for ln in LINES}

# ---------------- marbling textures ----------------
OX, OY = 170, 160
BW, BH = W + 2 * OX, H + 2 * OY
rng = np.random.default_rng(95)

def swirl_inplace(x, y, cx, cy, R, a):
    dx, dy = x - cx, y - cy
    ang = a * np.exp(-(dx * dx + dy * dy) / (R * R))
    c, s = np.cos(ang), np.sin(ang)
    return cx + dx * c - dy * s, cy + dx * s + dy * c

def make_bands():
    Y, X = np.mgrid[0:BH, 0:BW].astype(np.float32)
    x, y = X.copy(), Y.copy()
    for _ in range(34):   # stylus curls along the belts
        cx, cy = rng.uniform(0, BW), rng.uniform(0, BH); R = rng.uniform(35, 105)
        x, y = swirl_inplace(x, y, cx, cy, R, rng.choice([-1, 1]) * rng.uniform(2.0, 4.2))
    y = y + 26 * np.sin(x / 170 + 1.3) + 9 * np.sin(x / 57 + 0.4)            # wide comb
    y = y + 7 * (np.abs(((x / 46) % 2) - 1) - 0.5)                            # fine comb chevrons
    pal = [(244, 232, 208), (232, 198, 146), (206, 150, 98), (178, 86, 48), (122, 66, 40),
           (250, 244, 230), (226, 164, 116), (196, 118, 70), (238, 216, 176)]
    seqc = [0, 1, 3, 5, 2, 4, 0, 6, 1, 8, 3, 7, 5, 2, 0, 4, 6, 8, 1, 3, 5, 7, 2, 0]
    hs, cols = [], []
    for i in range(44):
        c = seqc[i % len(seqc)]; big = c in (0, 5, 8)
        hs.append(rng.uniform(70, 170) if big else rng.uniform(22, 80)); cols.append(pal[c])
    cum = np.cumsum(hs); tot = cum[-1]
    yy = np.mod(y + 40, tot)
    idx = np.searchsorted(cum, yy).clip(0, len(hs) - 1)
    col = np.array(cols, np.float32)[idx]
    prev = np.concatenate([[0], cum])[idx]
    dist = np.minimum(yy - prev, cum[idx] - yy)
    vein = np.clip(1.7 - dist, 0, 1)[..., None] * 0.55
    col = col * (1 + 0.06 * np.sin(yy * 0.33 + 3 * np.sin(x / 40)))[..., None]
    col = col * (1 - vein) + np.array((92, 50, 30), np.float32) * vein
    sp = (rng.random((BH, BW)) < 0.004).astype(np.float32)
    sp = cv2.GaussianBlur(sp, (0, 0), 0.9) * 3
    col = col + np.clip(sp, 0, 1)[..., None] * 40
    return np.clip(col, 0, 255).astype(np.float32)

def make_stone():
    h, w = BH // 2, BW // 2
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = X.copy(), Y.copy()
    pal = [(214, 170, 110), (176, 86, 50), (238, 222, 190), (120, 70, 44), (196, 136, 84), (150, 110, 80)]
    drops = [(rng.uniform(-40, w + 40), rng.uniform(-40, h + 40), rng.uniform(22, 80), pal[i % len(pal)]) for i in range(110)]
    col = np.zeros((h, w, 3), np.float32) + np.array((228, 204, 160), np.float32)
    done = np.zeros((h, w), bool)
    for cx, cy, r, c in reversed(drops):
        dx, dy = x - cx, y - cy; d2 = dx * dx + dy * dy; d = np.sqrt(d2)
        inside = (d < r) & ~done
        rim = inside & (d > r - 1.2)
        col[inside] = c; col[rim] = (80, 46, 30); done |= inside
        k = np.sqrt(np.clip(1 - r * r / np.maximum(d2, 1e-3), 0, 1))
        upd = ~done
        x = np.where(upd, cx + dx * k, x); y = np.where(upd, cy + dy * k, y)
    col = cv2.resize(col, (BW, BH), interpolation=cv2.INTER_CUBIC)
    Y2, X2 = np.mgrid[0:BH, 0:BW].astype(np.float32)   # gentle comb through the stones
    mx = X2 + 6 * np.sin(Y2 / 33); my = Y2 + 10 * np.sin(X2 / 90)
    col = cv2.remap(col, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return np.clip(col, 0, 255)

BANDS = make_bands()
STONE = make_stone()

# Red Spot: eccentric drops (normalised coords) twisted by a stylus
SPS = 560
_v, _u = np.mgrid[0:SPS, 0:SPS].astype(np.float32)
U0 = (_u - SPS / 2) / (SPS / 2); V0 = (_v - SPS / 2) / (SPS / 2)
R0 = np.sqrt(U0 * U0 + V0 * V0)
SPOT_RINGS = [(1.00, (236, 212, 176), 0.00, 0.0), (0.93, (120, 52, 32), 0.03, 0.4), (0.84, (204, 104, 62), 0.10, 1.3),
              (0.70, (240, 206, 160), 0.16, 2.9), (0.58, (178, 70, 40), 0.14, 4.0), (0.45, (226, 140, 96), 0.18, 5.2),
              (0.33, (160, 52, 34), 0.15, 0.9), (0.22, (238, 182, 136), 0.12, 2.2), (0.11, (140, 44, 30), 0.06, 3.4)]
def spot_sprite(spin):
    a = spin + 5.5 * np.clip(1 - R0 * R0, 0, 1) ** 1.2
    c, s = np.cos(a), np.sin(a)
    u = U0 * c - V0 * s; v = U0 * s + V0 * c
    col = np.zeros((SPS, SPS, 3), np.float32) + np.array(SPOT_RINGS[0][1], np.float32)
    for r, cc, e, ph in SPOT_RINGS[1:]:
        d = np.sqrt((u - e * math.cos(ph)) ** 2 + (v - e * math.sin(ph)) ** 2)
        d = d + 0.035 * r * np.sin(3 * np.arctan2(v, u) + ph * 2)
        m = np.clip((r - d) * SPS * 0.5, 0, 1)[..., None]
        vein = np.clip(1 - np.abs(d - r) * SPS * 0.5 / 1.2, 0, 1)[..., None] * 0.45
        col = col * (1 - m) + np.array(cc, np.float32) * m
        col = col * (1 - vein) + np.array((90, 40, 26), np.float32) * vein
    col = col * (1 + 0.05 * np.sin(np.arctan2(v, u) * 14 + R0 * 30))[..., None]
    al = np.clip((1 - R0) * SPS * 0.5, 0, 1)
    return np.dstack([col, al])

def make_earth(S=520):
    v, u = np.mgrid[0:S, 0:S].astype(np.float32)
    u = (u - S / 2) / (S / 2); v = (v - S / 2) / (S / 2); r = np.sqrt(u * u + v * v)
    a = 1.4 * np.clip(1 - r * r, 0, 1) ** 1.5
    c, s = np.cos(a), np.sin(a); uu = u * c - v * s; vv = u * s + v * c
    uu = uu + 0.03 * np.sin(vv * 18)
    col = np.zeros((S, S, 3), np.float32) + np.array((28, 64, 136), np.float32)
    for rr, cc, ex, ey in [(0.9, (40, 92, 172), 0.03, 0.02), (0.72, (56, 116, 196), -0.04, 0.03), (0.5, (44, 100, 182), 0.05, -0.05)]:
        m = np.clip((rr - np.hypot(uu - ex, vv - ey)) * S * 0.5, 0, 1)[..., None]
        col = col * (1 - m) + np.array(cc, np.float32) * m
    for cx_, cy_, rr, cc in [(-0.35, -0.3, 0.32, (84, 150, 86)), (0.38, -0.12, 0.22, (120, 168, 80)),
                             (0.1, 0.42, 0.26, (92, 156, 84)), (-0.42, 0.34, 0.13, (176, 160, 96)), (0.42, 0.4, 0.1, (84, 150, 86))]:
        d = np.hypot(uu - cx_, (vv - cy_) * 1.2)
        m = np.clip((rr - d) * S * 0.5, 0, 1)[..., None]
        vein = np.clip(1 - np.abs(d - rr) * S * 0.5 / 1.2, 0, 1)[..., None] * 0.4
        col = col * (1 - m) + np.array(cc, np.float32) * m
        col = col * (1 - vein) + np.array((30, 56, 40), np.float32) * vein
    for cx_, cy_, rr in [(0.05, -0.05, 0.16), (-0.25, 0.1, 0.07), (0.3, 0.2, 0.06)]:   # clouds: white swirls
        d = np.hypot(uu - cx_, vv - cy_); th = np.arctan2(vv - cy_, uu - cx_)
        sp = np.clip(1 - np.abs(((d / rr * 3 - th / math.pi) % 2) - 1) * 4, 0, 1) * np.clip((rr * 1.9 - d) * S * 0.3, 0, 1)
        col = col * (1 - sp[..., None] * 0.85) + 248 * sp[..., None] * 0.85
    rim = np.clip(1 - np.abs(r - 0.975) * S * 0.5 / 2.5, 0, 1)[..., None]
    col = col * (1 - rim) + np.array((18, 30, 64), np.float32) * rim
    al = np.clip((1 - r) * S * 0.5, 0, 1)
    return np.dstack([col, al])
EARTH = make_earth()

# ---------------- compositing helpers ----------------
def put(img, spr, cx, cy, s=1.0, a=1.0, rot=0.0, sw=None, sh=None):
    if a <= 0.01: return
    h0, w0 = spr.shape[:2]
    w1 = int(sw if sw else w0 * s); h1 = int(sh if sh else h0 * s)
    if w1 < 2 or h1 < 2: return
    sp = cv2.resize(spr, (w1, h1), interpolation=cv2.INTER_AREA if w1 < w0 else cv2.INTER_LINEAR)
    if rot:
        M = cv2.getRotationMatrix2D((w1 / 2, h1 / 2), rot, 1.0)
        sp = cv2.warpAffine(sp, M, (w1, h1), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    x0, y0 = int(cx - w1 / 2), int(cy - h1 / 2)
    X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w1), min(H, y0 + h1)
    if X1 <= X0 or Y1 <= Y0: return
    s_ = sp[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    al = s_[..., 3:4] * a
    img[Y0:Y1, X0:X1] = img[Y0:Y1, X0:X1] * (1 - al) + s_[..., :3] * al

def shadowed(spr, off=12, blur=10, k=0.35):
    h, w = spr.shape[:2]; p = off + 2 * blur
    out = np.zeros((h + 2 * p, w + 2 * p, 4), np.float32)
    sh = cv2.GaussianBlur(np.pad(spr[..., 3], p), (0, 0), blur) * k
    sh = np.roll(np.roll(sh, off, 0), off // 2, 1)
    out[..., 3] = sh
    a = np.pad(spr[..., 3], p)[..., None]; c = np.pad(spr[..., :3], ((p, p), (p, p), (0, 0)))
    out[..., :3] = c * a + (out[..., :3]) * (1 - a)
    out[..., 3] = a[..., 0] + sh * (1 - a[..., 0])
    out[..., :3] = np.where(out[..., 3:4] > 0, c * a / np.maximum(out[..., 3:4], 1e-4), 0)
    return out

_PL = {}
def plate(lines, pad=56, maxw=960):
    """Cream bookbinder's spine label. lines: [(text, kind, size, color)]"""
    key = repr(lines)
    if key in _PL: return _PL[key]
    fit = []
    for txt, kind, size, colr in lines:
        while font(kind, size).getlength(txt) > maxw - 2 * pad and size > 30: size -= 2
        fit.append((txt, kind, size, colr))
    tw = max(font(k, s).getlength(t) for t, k, s, _ in fit)
    hs = [int(s * (1.08 if k == "A" else 1.0)) for _, k, s, _ in fit]
    Wp = int(tw + 2 * pad); Hp = int(sum(hs) + 2 * pad * 0.62 + 14 * (len(fit) - 1))
    im = Image.new("RGBA", (Wp, Hp), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, Wp - 1, Hp - 1), 18, fill=UMBER + (255,))
    d.rounded_rectangle((9, 9, Wp - 10, Hp - 10), 12, fill=CREAM + (255,))
    d.rounded_rectangle((20, 20, Wp - 21, Hp - 21), 8, outline=(120, 62, 36, 255), width=3)
    d.rounded_rectangle((27, 27, Wp - 28, Hp - 28), 6, outline=(120, 62, 36, 160), width=1)
    y = pad * 0.62
    for (txt, kind, size, colr), hh in zip(fit, hs):
        d.text((Wp / 2, y + hh / 2), txt, font=font(kind, size), fill=colr + (255,), anchor="mm"); y += hh + 14
    a = np.asarray(im).astype(np.float32)
    spr = np.dstack([a[..., :3], a[..., 3] / 255])
    # paper tooth on the label
    n = cv2.GaussianBlur(rng.normal(0, 1, spr.shape[:2]).astype(np.float32), (0, 0), 1.2)
    spr[..., :3] = np.clip(spr[..., :3] * (1 + 0.025 * n[..., None]), 0, 255)
    _PL[key] = shadowed(spr)
    return _PL[key]

def pop(img, spr, cx, cy, lt, at, rot=0.0):
    u = seq(lt, at, 0.3)
    if u <= 0: return
    put(img, spr, cx, cy, 0.82 + 0.18 * back(u), min(1, u * 2.5), rot)

def tag(txt, size=40):
    return plate([(txt, "S", size, UMBER)], pad=34)

# ---------------- background: the marbling bath ----------------
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
def bath(tex, t, drops=(), dark=1.0):
    """tex sampled through marbling drops: each drop (cx, cy, rx, ry, A) pushes paint outward and swirls it."""
    sx = XX + OX + 26 * math.sin(t * 0.23); sy = YY + OY + 14 * math.sin(t * 0.17 + 1)
    x, y = XX.copy(), YY.copy()
    for cx, cy, rx, ry, A in drops:
        dx = (x - cx) / rx; dy = (y - cy) / ry
        d2 = dx * dx + dy * dy; d = np.sqrt(d2)
        ang = A * np.exp(-np.maximum(d - 1, 0) * 2.2)
        c, s = np.cos(ang), np.sin(ang)
        dx, dy = dx * c - dy * s, dx * s + dy * c
        k = np.sqrt(np.clip(1 - 1 / np.maximum(d2, 1.0001), 0, 1))
        x = cx + dx * k * rx; y = cy + dy * k * ry
    sx = x + (sx - XX); sy = y + (sy - YY)
    img = cv2.remap(tex, sx, sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return img * dark if dark != 1.0 else img

def spin(t):
    w = SC["winds"]
    return 0.35 * t + 2.2 * float(np.clip(t - w["_s"], 0, w["_se"] - w["_s"]))

def red_spot(img, t, cx, cy, rx, ry, a=1.0):
    spr = spot_sprite(spin(t))
    put(img, spr, cx, cy, sw=2 * rx, sh=2 * ry, a=a)

def earth(img, t, cx, cy, r, a=1.0, s=1.0, ghost=False):
    put(img, EARTH, cx, cy, sw=2 * r * s, sh=2 * r * s, a=a, rot=-t * 6)
    if ghost and a > 0.05:   # 'for scale' outline: a dashed cream ring around the see-through drop
        ov = img.copy(); rr = int(r * s); ph = t * 12
        for k in range(0, 360, 12):
            cv2.ellipse(ov, (int(cx), int(cy)), (rr, rr), 0, k + ph, k + ph + 7, (252, 246, 232), 7, cv2.LINE_AA)
        img[:] = img * (1 - a) + ov * a

def bands_with_spot(t, cx, cy, rx, ry, A=None):
    A = 0.7 + 0.25 * spin(t) if A is None else A
    return bath(BANDS, t, [(cx, cy, rx * 1.01, ry * 1.01, A)])

# ---------------- scenes ----------------
def sc_hook(img, ln, lt, t, dur):
    cx, cy = 540, 1090; z = 1 + 0.05 * ease(lt / max(dur, 0.1))
    rx, ry = 395 * z, 335 * z
    img[:] = bands_with_spot(t, cx, cy, rx, ry)
    red_spot(img, t, cx, cy, rx, ry)
    earth(img, t, cx, cy, 300 * z, ghost=True)
    put(img, tag("EARTH", 38), cx, cy + 300 * z, 1.0)
    pl = plate([("There's a storm on Jupiter", "A", 68, (120, 52, 32)), ("BIGGER", "A", 168, RUST), ("THAN EARTH", "A", 128, UMBER)])
    put(img, pl, 540, 400, 1.0 + 0.03 * (1 - eout(min(1, t / 0.5))))

def sc_tease(img, ln, lt, t, dur):
    cx, cy = 540, 1080; rx, ry = 270, 230
    img[:] = bands_with_spot(t, cx, cy, rx, ry)
    red_spot(img, t, cx, cy, rx, ry)
    earth(img, t, cx, cy, 205, ghost=True)
    put(img, tag("EARTH", 34), cx, cy + 205, 1.0)
    # ghost of the old, bigger spot: dashed cream ellipse breathing
    u = seq(lt, kw(ln, "Wait") - 0.1, 0.5)
    if u > 0:
        gx, gy = int(270 + 330 * eout(u)), int(230 + 120 * eout(u))
        ov = img.copy(); ph = lt * 40
        for k in range(0, 360, 10):
            cv2.ellipse(ov, (cx, cy), (gx, gy), 0, k + ph, k + ph + 6, (250, 240, 220), 9, cv2.LINE_AA)
        img[:] = img * (1 - 0.9) + ov * 0.9
        pop(img, plate([("?", "A", 150, RUST)], pad=40), min(cx + gx * 0.62, 900), cy - gy * 0.8, lt, kw(ln, "big"), rot=-8)
    pl = plate([("WAIT TILL YOU SEE", "S", 64, (120, 52, 32)), ("HOW BIG IT WAS", "A", 112, UMBER)])
    put(img, pl, 540, 380, 1.0 + 0.04 * (1 - eout(seq(lt, 0, 0.3))))

def sc_winds(img, ln, lt, t, dur):
    cx, cy = 540, 1060; z = 1 + 0.06 * ease(lt / dur); rx, ry = 470 * z, 380 * z
    img[:] = bands_with_spot(t, cx, cy, rx, ry)
    red_spot(img, t, cx, cy, rx, ry)
    # wind streaks: cream arcs racing round the spot
    ov = img.copy()
    for j in range(7):
        k = 1.04 + 0.05 * j; ph = (t * (260 - 18 * j) + j * 53) % 360
        cv2.ellipse(ov, (cx, cy), (int(rx * k), int(ry * k)), 0, ph, ph + 50 + 8 * j, (252, 244, 226), 5 - j // 3, cv2.LINE_AA)
        cv2.ellipse(ov, (cx, cy), (int(rx * k), int(ry * k)), 0, ph + 180, ph + 214, (252, 244, 226), 4 - j // 3, cv2.LINE_AA)
    a = seq(lt, kw(ln, "winds") - 0.2, 0.4) * 0.85
    img[:] = img * (1 - a) + ov * a
    put(img, tag("THE GREAT RED SPOT", 40), cx, cy + ry + 6, 1.0)
    k_w = kw(ln, "winds"); u = seq(lt, k_w, max(0.4, kw(ln, "450") + 0.3 - k_w))
    if lt < kw(ln, "winds") - 0.25:
        pl = plate([("IT'S THE", "S", 56, (120, 52, 32)), ("GREAT RED", "A", 120, RUST), ("SPOT", "A", 120, RUST)])
        pop(img, pl, 540, 380, lt, -0.05)
    else:
        n = int(round(450 * eout(u) / 10) * 10)
        pl = plate([("WINDS OF ABOUT", "S", 56, (120, 52, 32)), (f"{n}", "A", 200, RUST), ("KM PER HOUR", "S", 64, UMBER)])
        pop(img, pl, 540, 400, lt, kw(ln, "winds") - 0.25)

def sc_age(img, ln, lt, t, dur):
    cx, cy = 540, 900; rx, ry = 215, 180
    img[:] = bath(STONE, t, [(cx, cy, rx * 1.02, ry * 1.02, 0.5 + 0.2 * spin(t))])
    red_spot(img, t, cx, cy, rx, ry)
    put(img, tag("STILL SPINNING", 36), cx, cy + ry + 10)
    pl = plate([("WATCHED FOR", "S", 60, (120, 52, 32))])
    pop(img, pl, 540, 330, lt, -0.05)
    a2 = kw(ln, "almost") - 0.15; u = eout(seq(lt, a2, 0.9))
    yrs = int(round(200 * u))
    pl2 = plate([("NEARLY", "S", 56, (120, 52, 32)), (f"{yrs} YEARS", "A", 150, RUST)])
    pop(img, pl2, 540, 1340, lt, a2, rot=-2)
    pop(img, tag("FIRST SPOTTED IN THE 1830s", 36), 540, 470, lt, 0.4)

def big_spot_rx(t):
    """Spot size for the 1879 -> today sequence (continuous across the three scenes)."""
    p, td = SC["past"], SC["today"]
    g = eout(seq(t, p["_s"] + 0.05, 0.9))
    rx, ry = 230 + 270 * g, 190 + 60 * g
    k0 = td["_s"] + kw(td, "Today")
    s = ease(seq(t, k0 + 0.2, 1.6))
    s2 = seq(t, k0 + 2.0, 6.0)
    rx = rx + (180 - rx) * s - 8 * s2; ry = ry + (166 - ry) * s - 6 * s2
    return rx, ry

ER = 163
def ruler(img, x0, x1, y, txt, a=1.0):
    if a <= 0: return
    ov = img.copy()
    cv2.line(ov, (x0, y), (x1, y), (250, 242, 224), 6, cv2.LINE_AA)
    for x in (x0, x1): cv2.line(ov, (x, y - 26), (x, y + 26), (250, 242, 224), 6, cv2.LINE_AA)
    for k in range(1, 12):
        xx = int(x0 + (x1 - x0) * k / 12); cv2.line(ov, (xx, y - 10), (xx, y + 10), (250, 242, 224), 3, cv2.LINE_AA)
    img[:] = img * (1 - a) + ov * a
    put(img, tag(txt, 44), (x0 + x1) / 2, y, a=a)

def sc_past(img, ln, lt, t, dur):
    cx, cy = 540, 1060; rx, ry = big_spot_rx(t)
    img[:] = bands_with_spot(t, cx, cy, rx, ry)
    red_spot(img, t, cx, cy, rx, ry)
    a = seq(lt, kw(ln, "39,000") - 0.3, 0.4)
    ruler(img, int(cx - rx), int(cx + rx), int(cy - ry - 70), "39,000 KM", a)
    pl = plate([("BACK IN", "S", 60, (120, 52, 32)), ("1879", "A", 200, RUST)])
    pop(img, pl, 540, 380, lt, -0.05)

def sc_three(img, ln, lt, t, dur):
    cx, cy = 540, 1060; rx, ry = big_spot_rx(t)
    img[:] = bands_with_spot(t, cx, cy, rx, ry)
    red_spot(img, t, cx, cy, rx, ry)
    ats = [kw(ln, "3") - 0.1, kw(ln, "Earths") - 0.05, kw(ln, "side") - 0.05]
    for j, at in enumerate(ats):
        u = seq(lt, at, 0.35)
        if u > 0: earth(img, t, cx + (j - 1) * 2 * ER, cy, ER, a=min(1, u * 3), s=back(u))
    ruler(img, int(cx - rx), int(cx + rx), int(cy - ry - 70), "39,000 KM", 1.0)
    pl = plate([("THAT'S", "S", 60, (120, 52, 32)), ("3 EARTHS", "A", 170, RUST)])
    pop(img, pl, 540, 380, lt, -0.05)

def sc_today(img, ln, lt, t, dur):
    cx, cy = 540, 1060; rx, ry = big_spot_rx(t)
    img[:] = bands_with_spot(t, cx, cy, rx, ry)
    red_spot(img, t, cx, cy, rx, ry)
    k0 = kw(ln, "Today"); s = ease(seq(lt, k0 + 0.1, 1.0))
    for j in (0, 2):
        dx = (j - 1) * (2 * ER + 420 * s)
        earth(img, t, cx + dx, cy, ER, a=1 - s)
    earth(img, t, cx, cy, ER, a=1 - 0.5 * s) if s < 1 else None
    if s > 0: earth(img, t, cx, cy, ER, a=s, ghost=True)
    a = 1 - seq(lt, k0, 0.3)
    ruler(img, int(cx - rx), int(cx + rx), int(cy - ry - 70), "39,000 KM", a)
    b = seq(lt, k0 + 1.2, 0.4)
    ruler(img, int(cx - rx), int(cx + rx), int(cy - ry - 70), "14,000 KM", b)
    pl = plate([("TODAY ABOUT", "S", 60, (120, 52, 32)), ("14,000 KM", "A", 150, RUST)])
    pop(img, pl, 540, 380, lt, k0 - 0.1)
    if lt < k0 - 0.1:
        pop(img, plate([("THAT'S", "S", 60, (120, 52, 32)), ("3 EARTHS", "A", 170, RUST)]), 540, 380, 1, 0)
    pop(img, plate([("STILL SHRINKING", "A", 84, (250, 240, 220))], pad=44), 540, 1360, lt, kw(ln, "shrinking") - 0.1, rot=-4)

_SW = {}
def switch_label(txt, on):
    k = (txt, on)
    if k not in _SW:
        _SW[k] = plate([(txt, "A", 96, (TEAL if txt == "TRUE" else RUST) if on else (176, 150, 120))], pad=40)
    return _SW[k]

def sc_end(img, ln, lt, t, dur):
    ca = click_at(ln); on = eout(seq(lt, ca, 0.24))
    kx = 330 + 420 * on; ky = 900
    drops = []
    g = seq(lt, ca, 1.4)
    if g > 0: drops.append((kx, ky, 40 + 260 * eout(g), 40 + 260 * eout(g), 0.4))
    img[:] = bath(BANDS, t, drops, dark=0.62)
    if g > 0:   # the fresh drop of 'true' paint, with a drop inside a drop
        R = int(40 + 260 * eout(g))
        for rr, col in ((R, (58, 128, 106)), (int(R * 0.74), (92, 160, 132)), (int(R * 0.46), (64, 136, 112))):
            cv2.circle(img, (int(kx), ky), rr, col, -1, cv2.LINE_AA)
            cv2.circle(img, (int(kx), ky), rr, (40, 30, 22), 2, cv2.LINE_AA)
    pl = plate([("SOUNDS", "A", 120, UMBER), ("FAKE?", "A", 150, RUST)])
    put(img, pl, 540, 410, 1.0 + 0.05 * (1 - eout(seq(lt, 0, 0.3))))
    # track
    tr = np.zeros((190, 620, 4), np.float32)
    trc = cv2.rectangle(np.zeros((190, 620), np.uint8), (0, 0), (619, 189), 255, -1)
    m = np.zeros((190, 620), np.uint8); cv2.rectangle(m, (95, 0), (525, 189), 255, -1)
    cv2.circle(m, (95, 95), 94, 255, -1, cv2.LINE_AA); cv2.circle(m, (525, 95), 94, 255, -1, cv2.LINE_AA)
    tr[..., :3] = UMBER; tr[..., 3] = m / 255.0
    inner = np.zeros_like(m); cv2.rectangle(inner, (95, 14), (525, 175), 255, -1)
    cv2.circle(inner, (95, 95), 80, 255, -1, cv2.LINE_AA); cv2.circle(inner, (525, 95), 80, 255, -1, cv2.LINE_AA)
    fill = np.array(RUST, np.float32) * (1 - on) + np.array(TEAL, np.float32) * on
    tr[..., :3] = np.where(inner[..., None] > 0, fill * 0.42 + 18, tr[..., :3])
    put(img, shadowed(tr), 540, ky)
    put(img, switch_label("FAKE", on < 0.5), 300, ky + 185, 0.85)
    put(img, switch_label("TRUE", on >= 0.5), 780, ky + 185, 0.85)
    # knob: a tiny marbled Red Spot that turns
    spr = spot_sprite(spin(t) + 3 * on)
    put(img, shadowed(spr, 8, 8), kx, ky, sw=190, sh=190)
    if g > 0:
        ov = img.copy()
        for j in range(3):
            rr = int(80 + 380 * eout(seq(lt, ca + j * 0.12, 1.0)))
            cv2.circle(ov, (int(kx), ky), rr, (252, 244, 226), 5, cv2.LINE_AA)
        a = (1 - g) * 0.8; img[:] = img * (1 - a) + ov * a
    pop(img, plate([("IT'S TRUE.", "A", 130, TEAL)]), 540, 1300, lt, ca + 0.05, rot=-2)
    pop(img, tag("FOLLOW FOR MORE", 48), 540, 1448, lt, kw(ln, "Follow") - 0.05)

SCN = {"hook": sc_hook, "tease": sc_tease, "winds": sc_winds, "age": sc_age, "past": sc_past,
       "three": sc_three, "today": sc_today, "end": sc_end}

# ---------------- music ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(7)
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def harp(at, m_, g=0.05, dec=3.2):
    place(music, at, tone(mf(m_), 1.6, dec, (1, 2, 3, 4), 1.0).astype(np.float32), g)
def drip(at, g=0.09):
    x = np.arange(int(0.18 * SR)) / SR
    f = 500 + 1400 * (x / 0.18) ** 0.6
    place(music, at, (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-x * 26)).astype(np.float32), g)
BPM = 96; E8 = 60 / BPM / 2
CH = [[50, 57, 62, 65, 69, 72], [48, 55, 60, 64, 67, 72], [46, 53, 58, 62, 65, 69], [48, 55, 60, 64, 67, 71]]  # Dm C Bb C
step = 0
while step * E8 < total - 0.3:
    bar = int(step // 8); ch = CH[bar % 4]; k = step % 8
    patt = [0, 2, 4, 5, 3, 4, 2, 1]
    harp(step * E8, ch[patt[k]] + 12, 0.028 if k else 0.04)
    if k == 0: harp(step * E8, ch[0] - 12, 0.06, 1.2)
    step += 1
tt = np.arange(n) / SR
music += (0.035 * (np.sin(2 * np.pi * mf(38) * tt) + 0.5 * np.sin(2 * np.pi * mf(45) * tt)) * (0.7 + 0.3 * np.sin(tt * 0.6))).astype(np.float32)
hook_hit(music, 0.3); drip(0.05, 0.08)
for i, ln in enumerate(LINES):
    s0 = ln["_s"]; typ = ln["scene"]["type"]
    if i > 0: whoosh(music, s0, 0.11, 0.38)
    if typ == "three":
        for w_ in ("3", "Earths", "side"): drip(s0 + kw(ln, w_) - 0.1, 0.1)
    if typ == "end":
        c = s0 + click_at(ln); drip(c, 0.12)
        for j, m_ in enumerate((62, 65, 69, 74, 77)): harp(c + 0.04 + j * 0.07, m_ + 12, 0.04)
    if typ in ("tease", "past", "today"): drip(s0 + 0.15, 0.06)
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
    ws = [words[i][0] for i in g]; size = 84
    def width(sz): return sum(cap_word(w_, sz)[2] for w_ in ws) + 26 * (len(ws) - 1)
    while width(size) > 960 and size > 48: size -= 4
    x = (W - width(size)) / 2
    for i, w_ in zip(g, ws):
        m, o, tw, pad = cap_word(w_, size); act = words[i][1] <= t < words[i][2]
        x0, y0 = int(x - pad), int(CAP_Y - m.shape[0] / 2)
        blendm(img, x0 + 4, y0 + 7, (0, 0, 0), cv2.GaussianBlur(o, (0, 0), 6) * 0.45)
        blendm(img, x0, y0, (40, 20, 12), o)
        blendm(img, x0, y0, MARIGOLD if act else (252, 246, 232), m)
        x += tw + 26

# ---------------- frame ----------------
VIG = np.clip(1.1 - 0.5 * (((XX - W / 2) / W) ** 2 + ((YY - H * 0.48) / H) ** 2) * 2.0, 0.62, 1.06)[..., None]
_pn = cv2.GaussianBlur(np.random.default_rng(5).normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.0)
_fib = cv2.GaussianBlur(np.random.default_rng(6).normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=9, sigmaY=0.8)
PAPER = (1 + 0.03 * _pn + 0.05 * _fib)[..., None] * VIG
CAPBAND = (1 - 0.38 * np.exp(-((YY[:, :1] - CAP_Y) / 95) ** 2))[..., None]

COMB_D = 0.4
def frame_img(t, fi):
    ln = active_line(spec, t, lead=0.0) or LINES[0]; i = LINES.index(ln)
    lt = max(0.0, t - ln["_s"]) if i else t
    dur = ln["_se"] - ln["_s"]
    img = np.zeros((H, W, 3), np.float32)
    SCN[ln["scene"]["type"]](img, ln, lt, t, dur)
    if i > 0 and lt < COMB_D:   # comb pulled through the bath
        u = lt / COMB_D; A = 90 * (1 - eout(u)) ** 1.5
        my = YY + A * np.sin(2 * np.pi * XX / 84 + i) + 0.5 * A * np.sin(YY / 37)
        mx = XX + 0.35 * A * np.sin(2 * np.pi * YY / 120)
        img = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    img *= PAPER
    img *= CAPBAND
    put(img, tag("SOUNDS FAKE · Nº 95", 30), 200, 84)
    # progress: rust paint line with a drop at its head
    y = 1868; x0, x1 = 70, W - 70; px = x0 + (x1 - x0) * t / total
    cv2.line(img, (x0, y), (x1, y), (70, 44, 30), 4, cv2.LINE_AA)
    cv2.line(img, (x0, y), (int(px), y), RUST, 8, cv2.LINE_AA)
    cv2.circle(img, (int(px), y), 12, (236, 212, 176), -1, cv2.LINE_AA)
    cv2.circle(img, (int(px), y), 7, RUST, -1, cv2.LINE_AA)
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
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
