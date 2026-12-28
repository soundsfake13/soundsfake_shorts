"""Day 109 — ANT-FARM style (ants have no lungs: they breathe through spiracles and a web of tracheal tubes).
A toy ANT FARM seen through its glass, unlike any earlier look:
- the frame is a green plastic ant-farm: side rails, a pale sky strip with green cut-out farm silhouettes (barn, silo,
  windmill, fence) standing on the sand line, sliding glass reflections over everything;
- layered sand (ochre / tan / rust / umber bands with wavy boundaries and per-pixel grain), an ant hill, and a dug
  tunnel network with compacted rims, darker depth and chambers; little side-view ants walk the tunnels;
- close-ups happen in a green toy MAGNIFYING LOUPE held over the glass (the farm behind blurs): magnified pale sand,
  a dark X-RAY view where the ant body turns translucent amber and its tracheal tubes GLOW CYAN with air drifting
  through them, and an exoskeleton macro (polygon micro-sculpture) with a breathing spiracle and its muscles;
- procedural side-view ant (gaster, petiole, mesosoma, head, elbowed antennae, mandibles, tripod walking gait);
- type: Lilita One toy-box titles (dark umber, or on green / red / navy pills), Zilla Slab Bold label chips;
- cuts: SAND POUR (the next scene pours down from the top behind a ragged grainy edge);
- captions: cream band with umber rule, Lilita One, active word cream on a plastic-green chip;
  progress: a tunnel along the bottom filling with glowing air, a tiny ant walking at its head;
- ending: the FAKE -> TRUE switch is a tunnel; an ant walks from FAKE to TRUE and the tunnel fills with glowing air.
Music: original toy-box bed in F (glockenspiel, pizzicato bass, woodblock, brushed shaker), spiracle pops, valve
clicks, breath swells, a fizzle when the air runs out.
Usage: python3 engine/styles/day109_antfarm.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

UMBER = (58, 34, 22); CREAM = (252, 244, 226); GREEN = (56, 142, 70); GREEN_L = (96, 184, 104); GREEN_D = (30, 96, 46)
RED = (214, 62, 44); CYAN = (110, 236, 255); CYAN_D = (40, 150, 190); NAVY = (22, 38, 56); AMBER = (255, 176, 92)
SKY0 = (226, 238, 230); SKY1 = (246, 240, 222)
SANDS = [(226, 190, 128), (206, 160, 98), (230, 202, 146), (184, 124, 74), (214, 172, 112), (160, 104, 64)]
TUN = (112, 76, 50); SHADOWC = (40, 24, 14)
BODY = (100, 44, 28); BODY_L = (168, 88, 56); OUTL = (40, 18, 12)
CAP_Y = 1620; SURF = 620

FONTFILE = {"L": "LilitaOne-Regular.ttf", "Z": "ZillaSlab-Bold.ttf"}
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
def line_at(t):
    cur = LINES[0]
    for ln in LINES:
        if ln["_s"] <= t: cur = ln
    return cur
def mix(c, d, u): return tuple(int(c[i] + (d[i] - c[i]) * u) for i in range(3))

# ---------------- anti-aliased drawing on float frames ----------------
def _region(img, pts, pad):
    P = np.asarray(pts, np.float32).reshape(-1, 2); h, w = img.shape[:2]
    x0 = int(max(0, P[:, 0].min() - pad)); y0 = int(max(0, P[:, 1].min() - pad))
    x1 = int(min(w, P[:, 0].max() + pad + 1)); y1 = int(min(h, P[:, 1].max() + pad + 1))
    return P, x0, y0, x1, y1
def _blend(img, x0, y0, m, col, a):
    h, w = m.shape; reg = img[y0:y0 + h, x0:x0 + w]
    mm = (m.astype(np.float32) * (a / 255.0))[..., None]
    reg[:] = reg * (1 - mm) + np.array(col, np.float32) * mm
def stroke(img, pts, col, w, a=1.0, closed=False):
    if a <= 0.01 or len(pts) < 2: return
    P, x0, y0, x1, y1 = _region(img, pts, w)
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.polylines(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], closed, 255, max(1, int(round(w))), cv2.LINE_AA, 2)
    _blend(img, x0, y0, m, col, a)
def disc(img, x, y, r, col, a=1.0):
    if a <= 0.01 or r <= 0.4: return
    _, x0, y0, x1, y1 = _region(img, [(x, y)], r + 2)
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.circle(m, (int(round((x - x0) * 4)), int(round((y - y0) * 4))), int(r * 4), 255, -1, cv2.LINE_AA, 2)
    _blend(img, x0, y0, m, col, a)
def ring(img, x, y, r, col, w, a=1.0, a0=0, a1=360):
    _, x0, y0, x1, y1 = _region(img, [(x, y)], r + w)
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.ellipse(m, (int(round((x - x0) * 4)), int(round((y - y0) * 4))), (int(r * 4), int(r * 4)), 0, a0, a1, 255, max(1, int(w)), cv2.LINE_AA, 2)
    _blend(img, x0, y0, m, col, a)
def poly(img, pts, col, a=1.0):
    if a <= 0.01: return
    P, x0, y0, x1, y1 = _region(img, pts, 2)
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], 255, cv2.LINE_AA, 2)
    _blend(img, x0, y0, m, col, a)
def ell_pts(cx, cy, rx, ry, tilt=0.0, n=48):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False); c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    x, y = rx * np.cos(a), ry * np.sin(a)
    return np.stack([cx + x * c - y * s, cy + x * s + y * c], 1)

# ---------------- sprites (text etc.) ----------------
def finish(im, w, h, shadow=True, off=(0, 10), blur=8, dark=0.35):
    a = np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32)
    rgb, al = a[..., :3], a[..., 3] / 255
    if shadow:
        ox, oy = off; sh = np.zeros_like(al); sh[oy:, :] = al[:h - oy, :]
        sh = cv2.GaussianBlur(sh, (0, 0), blur) * dark
        na = al + sh * (1 - al)
        rgb = (rgb * al[..., None] + np.array(SHADOWC, np.float32) * (sh * (1 - al))[..., None]) / np.maximum(na[..., None], 1e-3)
        al = na
    return (rgb, al)
def canvas(w, h, S=2):
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); return im, ImageDraw.Draw(im)
def put(img, spr, cx, cy, a=1.0, sc=1.0, rot=0.0):
    rgb, al = spr
    if a <= 0.01 or sc <= 0.02: return
    if sc != 1.0 or rot:
        hh, ww = al.shape
        M = cv2.getRotationMatrix2D((ww / 2, hh / 2), rot, sc)
        nw, nh = int(ww * max(sc, 1.0) * 1.08 + 20), int(hh * max(sc, 1.0) * 1.08 + 20)
        M[0, 2] += (nw - ww) / 2; M[1, 2] += (nh - hh) / 2
        rgb = cv2.warpAffine(rgb, M, (nw, nh), flags=cv2.INTER_LINEAR); al = cv2.warpAffine(al, M, (nw, nh), flags=cv2.INTER_LINEAR)
    hh, ww = al.shape; x0 = int(round(cx - ww / 2)); y0 = int(round(cy - hh / 2))
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + ww), min(H, y0 + hh)
    if X1 <= X0 or Y1 <= Y0: return
    sl = (slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0)); reg = img[Y0:Y1, X0:X1]
    aa = al[sl][..., None] * a
    reg[:] = reg * (1 - aa) + rgb[sl] * aa
_SP = {}
def text_spr(txt, size, fg, bg=None, kind="L", maxw=980, dot=None, outline=None):
    key = ("txt", txt, size, fg, bg, kind, maxw, dot, outline)
    if key in _SP: return _SP[key]
    s = size; extra = size * 0.9 if dot else 0
    while font(kind, s).getlength(txt) + extra > maxw - (2 * s * 0.5 if bg else 0) and s > 26: s -= 2
    f = font(kind, s); tw = f.getlength(txt); px = s * 0.48 if bg else 10
    dx = s * 0.85 if dot else 0
    bw = int(tw + 2 * px + dx); bh = int(s * 1.36); pad = 26; w, h = bw + 2 * pad, bh + 2 * pad
    S = 2; im, d = canvas(w, h, S)
    if bg:
        d.rounded_rectangle([(pad * S, pad * S), ((pad + bw) * S, (pad + bh) * S)], radius=int(bh * 0.5 * S), fill=bg + (255,))
        d.rounded_rectangle([((pad + bh * 0.32) * S, (pad + 6) * S), ((pad + bw - bh * 0.32) * S, (pad + bh * 0.2) * S)], radius=int(bh * 0.07 * S), fill=mix(bg, (255, 255, 255), 0.18) + (255,))
    if dot:
        rr = s * 0.27; cx_, cy_ = pad + px + rr, pad + bh / 2
        d.ellipse([((cx_ - rr) * S, (cy_ - rr) * S), ((cx_ + rr) * S, (cy_ + rr) * S)], fill=dot + (255,), outline=UMBER + (255,), width=int(3 * S))
    kwo = dict(stroke_width=int(s * 0.07 * S), stroke_fill=outline + (255,)) if outline else {}
    d.text(((pad + px + dx + tw / 2) * S, (pad + bh / 2 + s * 0.04) * S), txt, font=font(kind, s * S), fill=fg + (255,), anchor="mm", **kwo)
    _SP[key] = finish(im, w, h, shadow=True, off=(0, 8 if bg else 6), blur=6, dark=0.32 if bg else 0.22)
    return _SP[key]
def title(img, txt, size, cy, lt, at, fg=UMBER, bg=None, cx=540, maxw=990, outline=None):
    if at > -1 and lt < at: return
    u = seq(lt, at, 0.36) if at > -1 else 1.0
    put(img, text_spr(txt, size, fg, bg, "L", maxw, None, outline), cx, cy - (1 - eout(u)) * 60, a=min(1, u * 3), sc=0.86 + 0.14 * back(u, 2.2))
def chip(img, txt, x, y, lt, at, dot=None, bg=CREAM, fg=UMBER, size=44, a=1.0, sc=1.0):
    if at > -1 and lt < at: return
    u = seq(lt, at, 0.3) if at > -1 else 1.0
    put(img, text_spr(txt, size, fg, bg, "Z", 760, dot), x, y, a=min(1, u * 3) * a, sc=back(u, 2.4) * sc)
def stamp(img, txt, cx, cy, lt, at, size=70, col=RED, rot=-8):
    if lt < at: return
    key = ("stamp", txt, size, col)
    if key not in _SP:
        f = font("L", size); tw = f.getlength(txt); w, h = int(tw + 100), int(size * 1.85); S = 2; im, d = canvas(w, h, S)
        d.rounded_rectangle([(12 * S, 12 * S), ((w - 12) * S, (h - 12) * S)], radius=int(h * 0.22 * S), fill=CREAM + (240,), outline=col + (255,), width=int(9 * S))
        d.text((w / 2 * S, h / 2 * S), txt, font=font("L", size * S), fill=col + (255,), anchor="mm")
        _SP[key] = finish(im, w, h, off=(0, 8), blur=6, dark=0.3)
    u = seq(lt, at, 0.22)
    put(img, _SP[key], cx, cy, a=min(1, u * 2), sc=1 + 0.7 * (1 - eout(u)), rot=rot)

# ---------------- the ant ----------------
GASTER = (-0.31, 0.035, 0.235, 0.165, -8); PETIOLE = (-0.045, -0.005, 0.034, 0.055, 0)
MESO = (0.12, -0.035, 0.145, 0.074, -12); NECK = (0.245, -0.062, 0.045, 0.03, 0); HEAD = (0.36, -0.08, 0.108, 0.092, -15)
PARTS = [GASTER, PETIOLE, MESO, NECK, HEAD]
SPIR = [(0.075, -0.075), (0.165, -0.085), (-0.045, -0.045), (-0.15, -0.06), (-0.24, -0.09), (-0.33, -0.1), (-0.42, -0.07)]
GROUND = 0.215
def inside(x, y, shrink=0.9):
    for (cx, cy, rx, ry, tl) in PARTS:
        c, s = math.cos(math.radians(-tl)), math.sin(math.radians(-tl)); dx, dy = x - cx, y - cy
        u, v = dx * c - dy * s, dx * s + dy * c
        if (u / (rx * shrink)) ** 2 + (v / (ry * shrink)) ** 2 <= 1: return True
    return False
def _tracheae():
    rng = np.random.default_rng(109)
    trunk = np.array([(0.42, -0.07), (0.34, -0.075), (0.25, -0.06), (0.16, -0.04), (0.06, -0.025), (-0.045, -0.01),
                      (-0.12, 0.0), (-0.22, 0.02), (-0.32, 0.03), (-0.42, 0.035), (-0.5, 0.035)], np.float32)
    tubes = []   # (points, start, end) growth window
    for sx, sy in SPIR:
        d = np.linalg.norm(trunk - [sx, sy], axis=1); j = int(np.argmin(d)); tx, ty = trunk[j]
        tubes.append((np.array([(sx, sy), ((sx + tx) / 2, (sy + ty) / 2 - 0.004), (tx, ty)], np.float32), 0.0, 0.22, 0))
    tubes.append((trunk, 0.15, 0.45, 1))
    def grow(x, y, ang, length, depth, t0):
        pts = [(x, y)]; L = 0.0
        while L < length:
            ang += rng.normal(0, 0.18); x += 0.01 * math.cos(ang); y += 0.01 * math.sin(ang); L += 0.01
            if not inside(x, y, 0.88): break
            pts.append((x, y))
        if len(pts) < 3: return
        t1 = min(1.0, t0 + 0.12 + 0.08 * depth)
        tubes.append((np.array(pts, np.float32), t0, t1, 2 + depth))
        if depth < 3:
            for side in (-1, 1):
                k = int(len(pts) * rng.uniform(0.45, 0.85)); bx, by = pts[min(k, len(pts) - 1)]
                grow(bx, by, ang + side * rng.uniform(0.45, 0.9), length * 0.62, depth + 1, t0 + 0.1)
    for i in range(1, len(trunk) - 1):
        x, y = trunk[i]
        for side in (-1, 1):
            grow(float(x), float(y), side * math.pi / 2 + rng.normal(0, 0.5) + (0.3 if x < 0 else -0.3), rng.uniform(0.08, 0.15), 0, 0.4)
    # head + gaster tips
    grow(0.4, -0.07, -0.4, 0.08, 1, 0.45); grow(0.4, -0.07, 0.5, 0.07, 1, 0.45); grow(-0.45, 0.035, math.pi, 0.08, 1, 0.5)
    return tubes
TRACH = _tracheae()

class AntXf:
    def __init__(s, cx, cy, L, ang=0.0, flip=False):
        s.cx, s.cy, s.L = cx, cy, L; s.c, s.s = math.cos(math.radians(ang)), math.sin(math.radians(ang)); s.f = -1 if flip else 1
    def __call__(s, P):
        P = np.asarray(P, np.float32).reshape(-1, 2); x = P[:, 0] * s.f * s.L; y = P[:, 1] * s.L
        return np.stack([s.cx + x * s.c - y * s.s, s.cy + x * s.s + y * s.c], 1)
def legs(phase):
    out = []
    for side in (1, 0):
        for k, (hx, hy, base) in enumerate(((0.05, 0.02, -0.15), (0.12, 0.028, 0.0), (0.19, 0.018, 0.16))):
            ph = phase + math.pi * ((k + side) % 2)
            fx = hx + base + 0.05 * math.sin(ph) + (0.018 if side == 1 else 0); fy = GROUND - 0.035 * max(0.0, math.cos(ph))
            kx = (hx + fx) / 2 + (0.085 if base > 0 else -0.085 if base < 0 else 0.03); ky = hy - 0.105
            out.append((side, [(hx, hy), (kx, ky), (fx, fy)]))
    return out
def ant(img, cx, cy, L, ang=0.0, phase=0.0, flip=False, mode="solid", spir=0.0, tubes=0.0, t=0.0, glowbuf=None, a=1.0, ghost=False):
    """cx, cy = body centre; feet rest at cy + 0.215 L (when ang=0)."""
    X = AntXf(cx, cy, L, ang, flip); lw = max(2.0, L * 0.02)
    xr = mode == "xray"
    lc_far = (60, 26, 18) if not xr else mix(AMBER, (40, 30, 40), 0.55); lc = OUTL if not xr else AMBER
    if ghost: lc_far = lc = RED
    LG = legs(phase)
    for side, pts in LG:
        if side == 1: stroke(img, X(pts), lc_far, lw * 1.1, a=a * (0.5 if xr or ghost else 1))
    # antennae
    wig = 0.015 * math.sin(t * 5 + cx)
    for off, col in ((0.012, lc_far), (0.0, lc)):
        stroke(img, X([(0.41 - off, -0.15), (0.445 - off, -0.33), (0.53 - off, -0.33 + wig * 0.5), (0.615 - off, -0.29 + wig)]), col, lw * 0.85, a=a * (0.7 if xr else 1))
    if ghost:
        for p in PARTS: stroke(img, X(ell_pts(*p)), RED, lw * 0.9, a=a, closed=True)
    elif not xr:
        for p in PARTS: poly(img, X(ell_pts(p[0], p[1], p[2] + 0.012, p[3] + 0.012, p[4])), OUTL, a)
        for p in PARTS: poly(img, X(ell_pts(*p)), BODY, a)
        for p in PARTS:
            cxp, cyp, rx, ry, tl = p
            poly(img, X(ell_pts(cxp - rx * 0.18, cyp - ry * 0.42, rx * 0.55, ry * 0.28, tl)), BODY_L, a * 0.75)
        # gaster segment lines
        for k in range(3):
            xk = -0.2 - k * 0.085
            pts = [(xk + 0.01, -0.11 + abs(k - 1) * 0.0), (xk - 0.012, 0.03), (xk + 0.01, 0.17)]
            stroke(img, X(pts), (74, 32, 20), lw * 0.6, a=a * 0.8)
    else:
        for p in PARTS: poly(img, X(ell_pts(*p)), (120, 66, 44), a * 0.42)
        for p in PARTS: stroke(img, X(ell_pts(*p)), AMBER, lw * 0.75, a=a * 0.9, closed=True)
    # mandibles + eye
    if not ghost:
        poly(img, X([(0.44, -0.05), (0.535, -0.005), (0.47, 0.025), (0.45, 0.0)]), OUTL if not xr else AMBER, a * (1 if not xr else 0.7))
        e = X([(0.39, -0.105)])[0]; disc(img, e[0], e[1], L * 0.024, (18, 10, 8) if not xr else AMBER, a)
        disc(img, e[0] - L * 0.007, e[1] - L * 0.008, L * 0.008, (255, 240, 220), a * 0.9)
    for side, pts in LG:
        if side == 0:
            P = X(pts); stroke(img, P[:2], lc, lw * 1.4, a=a); stroke(img, P[1:], lc, lw * 1.1, a=a)
    # tracheae
    if tubes > 0:
        for (pts, t0, t1, rank) in TRACH:
            u = (tubes - t0) / max(1e-3, t1 - t0)
            if u <= 0: continue
            k = max(2, int(round(len(pts) * min(1.0, u))))
            P = X(pts[:k]); w = L * (0.012 if rank <= 1 else 0.008 if rank == 2 else 0.005)
            stroke(img, P, CYAN, max(1.5, w), a=a)
            if glowbuf is not None:
                cv2.polylines(glowbuf, [np.round(P).astype(np.int32)], False, 1.0, max(2, int(w * 2.4)))
            if rank <= 2 and u >= 1:
                n = 3 if rank <= 1 else 1
                for j in range(n):
                    q = (t * (0.55 if rank else 0.9) + j / n + t0 * 3.1) % 1.0
                    p = P[int(q * (len(P) - 1))]; disc(img, p[0], p[1], max(1.5, w * 0.9), (240, 255, 255), a * 0.95)
    if spir > 0:
        n = len(SPIR)
        for i, sp in enumerate(SPIR):
            u = spir * n - i
            if u <= 0: continue
            p = X([sp])[0]; r = L * 0.016 * back(min(1, u * 1.5), 2.5)
            disc(img, p[0], p[1], r * 1.6, (236, 200, 160) if not xr else CYAN_D, a)
            disc(img, p[0], p[1], r, (16, 8, 6), a)
            if u < 2.5:
                ring(img, p[0], p[1], r * (1.8 + 2.5 * min(1, u / 2.5)), CYAN, max(2, L * 0.006), a=a * (1 - min(1, u / 2.5)))
    return X

# ---------------- grounds ----------------
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
rng0 = np.random.default_rng(1090)
def surf_y(x): return SURF + 14 * np.sin(x / 95.0) + 6 * np.sin(x / 31.0 + 1) - 70 * np.exp(-((x - 700) / 85.0) ** 2)
SY = surf_y(np.arange(W, dtype=np.float32))
def _farm():
    img = np.zeros((H, W, 3), np.float32)
    g = np.clip((_yy - 0) / SURF, 0, 1)[..., None]
    img[:] = np.array(SKY0, np.float32) * (1 - g) + np.array(SKY1, np.float32) * g
    depth = _yy - SY[None, :]
    bounds = [0, 120, 270, 440, 600, 790, 960, 1140]
    lay = np.zeros((H, W), np.int32)
    for i, b in enumerate(bounds):
        wav = b + 18 * np.sin(_xx / (70 + 13 * i) + i * 1.7) + 9 * np.sin(_xx / 23.0 + i)
        lay[depth > wav] = i
    sand = np.array(SANDS, np.float32)[lay % len(SANDS)]
    grain = rng0.normal(0, 1, (H, W)).astype(np.float32)
    coarse = cv2.resize(rng0.normal(0, 1, (H // 6, W // 6)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    sand = sand * (1 + 0.06 * grain[..., None] + 0.05 * coarse[..., None])
    speck = (rng0.random((H, W)) < 0.012)[..., None]
    sand = np.where(speck, sand * 0.72, sand)
    speck2 = (rng0.random((H, W)) < 0.008)[..., None]
    sand = np.where(speck2, np.minimum(255, sand * 1.22), sand)
    issand = (depth > 0)[..., None]
    img = np.where(issand, sand, img)
    # surface lip
    lip = np.clip(1 - np.abs(depth) / 5, 0, 1)[..., None]
    img = img * (1 - lip * 0.6) + np.array((150, 102, 60), np.float32) * lip * 0.6
    # tunnels
    m = np.zeros((H, W), np.uint8)
    for P in TUNNELS: cv2.polylines(m, [np.int32(P)], False, 255, 58, cv2.LINE_AA)
    for (x, y, rx, ry) in CHAMBERS: cv2.ellipse(m, (x, y), (rx, ry), 0, 0, 360, 255, -1, cv2.LINE_AA)
    mf = m.astype(np.float32) / 255
    rim = np.clip(cv2.GaussianBlur(mf, (0, 0), 7) * 1.6 - mf, 0, 1)
    inner = cv2.GaussianBlur(mf, (0, 0), 14)
    tun = np.array(TUN, np.float32) * (0.8 + 0.25 * (1 - inner))[..., None] * (1 + 0.05 * grain[..., None])
    img = img * (1 - rim[..., None] * 0.35) + np.array((120, 78, 46), np.float32) * rim[..., None] * 0.35
    img = img * (1 - mf[..., None]) + tun * mf[..., None]
    # cut-out farm silhouettes on the sand line (generic barn, silo, windmill, fence)
    sil = np.zeros((H, W), np.uint8)
    by = int(SY[150]) + 6
    cv2.fillPoly(sil, [np.int32([(70, by), (70, by - 70), (145, by - 118), (220, by - 70), (220, by)])], 255, cv2.LINE_AA)
    cv2.rectangle(sil, (232, by - 112), (272, by), 255, -1); cv2.ellipse(sil, (252, by - 112), (20, 16), 0, 180, 360, 255, -1, cv2.LINE_AA)
    wx = 930; wy = int(SY[wx]) + 6
    cv2.fillPoly(sil, [np.int32([(wx - 22, wy), (wx - 9, wy - 128), (wx + 9, wy - 128), (wx + 22, wy)])], 255, cv2.LINE_AA)
    for k in range(4):
        a = math.radians(20 + 90 * k)
        cv2.line(sil, (wx, wy - 128), (int(wx + 70 * math.cos(a)), int(wy - 128 + 70 * math.sin(a))), 255, 12, cv2.LINE_AA)
    for fx in range(300, 520, 34):
        fy = int(SY[fx]) + 4; cv2.rectangle(sil, (fx, fy - 40), (fx + 8, fy), 255, -1)
    cv2.line(sil, (300, int(SY[400]) - 26), (528, int(SY[400]) - 26), 255, 6, cv2.LINE_AA)
    sf_ = sil.astype(np.float32)[..., None] / 255
    img = img * (1 - sf_) + np.array(GREEN, np.float32) * sf_
    door = np.zeros((H, W), np.uint8); cv2.rectangle(door, (128, by - 52), (162, by), 255, -1)
    cv2.line(door, (128, by - 52), (162, by), 255, 4); cv2.line(door, (162, by - 52), (128, by), 255, 4)
    df = door.astype(np.float32)[..., None] / 255 * 0.5
    img = img * (1 - df) + np.array(GREEN_D, np.float32) * df
    return img, mf
TUNNELS = [
    [(700, 592), (692, 700), (640, 820), (520, 900), (380, 940), (250, 1030), (205, 1150)],
    [(640, 820), (720, 950), (840, 1040), (905, 1140), (900, 1270), (800, 1385)],
    [(450, 925), (440, 1080), (500, 1210), (575, 1300), (690, 1360), (800, 1385)],
    [(205, 1150), (230, 1300), (330, 1410), (480, 1470), (600, 1480)],
]
CHAMBERS = [(200, 1170, 82, 46), (880, 1130, 92, 50), (565, 1300, 86, 44), (800, 1390, 80, 42), (380, 945, 60, 34)]
FARM, TMASK = _farm()
FARM_BLUR = cv2.GaussianBlur(FARM, (0, 0), 9) * 0.82
def frame_rails(img):
    for x0, x1 in ((0, 26), (W - 26, W)):
        img[:, x0:x1] = np.array(GREEN, np.float32)
        img[:, x0 + 6:x0 + 10] = np.array(GREEN_L, np.float32)
    img[:, 26:30] = img[:, 26:30] * 0.6; img[:, W - 30:W - 26] = img[:, W - 30:W - 26] * 0.6
    img[0:18] = np.array(GREEN, np.float32); img[12:16] = np.array(GREEN_L, np.float32)
GD = np.clip((_xx + 0.55 * _yy).astype(np.int32), 0, None); GMAX = int(GD.max()) + 1
def glass(img, t):
    lut = np.zeros(GMAX, np.float32); u = np.arange(GMAX, dtype=np.float32)
    for (spd, off, wd, a) in ((60, 0, 70, 0.07), (60, 260, 22, 0.08), (45, 1300, 120, 0.04)):
        pos = (off + t * spd) % (GMAX + 400) - 200
        lut += a * np.exp(-((u - pos) / wd) ** 2)
    g = lut[GD][..., None] * 255
    img += g * (1 - img / 255)

# loupe
LC = (540, 1060); LR = 430
_d = np.sqrt((_xx - LC[0]) ** 2 + (_yy - LC[1]) ** 2)
LMASK = np.clip(LR - _d, 0, 1)[..., None].astype(np.float32)
LVIG = (1 - 0.35 * np.clip(_d / LR, 0, 1) ** 3)[..., None].astype(np.float32)
def _lens_bgs():
    out = {}
    co = cv2.resize(rng0.normal(0, 1, (H // 14, W // 14)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    mid = cv2.resize(rng0.normal(0, 1, (H // 5, W // 5)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    fine = rng0.normal(0, 1, (H, W)).astype(np.float32)
    # magnified sand: big rounded grains
    lt_ = np.full((H, W, 3), (236, 214, 170), np.float32)
    gm = np.zeros((H, W), np.uint8); gc = np.zeros((H, W, 3), np.uint8)
    for _ in range(900):
        x, y = rng0.uniform(80, 1000), rng0.uniform(600, 1520); r = rng0.uniform(10, 34)
        col = SANDS[rng0.integers(len(SANDS))]; col = tuple(int(c * rng0.uniform(0.95, 1.08)) for c in col)
        cv2.ellipse(gc, (int(x), int(y)), (int(r), int(r * rng0.uniform(0.6, 0.95))), rng0.uniform(0, 180), 0, 360, (min(255, col[0]), min(255, col[1]), min(255, col[2])), -1, cv2.LINE_AA)
        cv2.ellipse(gm, (int(x), int(y)), (int(r), int(r * 0.8)), 0, 0, 360, 255, -1, cv2.LINE_AA)
    gmf = cv2.GaussianBlur(gm.astype(np.float32) / 255, (0, 0), 1.2)[..., None]
    lt_ = lt_ * (1 - gmf * 0.55) + gc.astype(np.float32) * gmf * 0.55
    lt_ = lt_ * (1 + 0.04 * fine[..., None] + 0.05 * co[..., None])
    out["light"] = lt_
    # x-ray: dark plum-brown with faint grains
    xr = np.full((H, W, 3), (30, 22, 28), np.float32) * (1 + 0.18 * co[..., None] + 0.08 * mid[..., None])
    xr += (gm.astype(np.float32) / 255)[..., None] * np.array((10, 8, 12), np.float32)
    out["xray"] = xr
    # exoskeleton macro: polygon micro-sculpture
    sk = np.full((H, W, 3), (104, 46, 30), np.float32) * (1 + 0.1 * co[..., None])
    pts = rng0.uniform([60, 580], [1020, 1540], (420, 2))
    sub = cv2.Subdiv2D((0, 0, W, H))
    for p in pts: sub.insert((float(p[0]), float(p[1])))
    facets, _ = sub.getVoronoiFacetList([])
    em = np.zeros((H, W), np.uint8)
    for f in facets: cv2.polylines(em, [np.int32(f)], True, 255, 3, cv2.LINE_AA)
    emf = cv2.GaussianBlur(em.astype(np.float32) / 255, (0, 0), 1.0)[..., None]
    sheen = np.clip(1 - (((_xx - 400) / 520) ** 2 + ((_yy - 820) / 360) ** 2), 0, 1)[..., None]
    sk = sk * (1 - emf * 0.45) + np.array((54, 20, 12), np.float32) * emf * 0.45
    sk = sk + sheen * 46 * (1 - emf)
    out["skin"] = sk * (1 + 0.03 * fine[..., None])
    return out
LBG = _lens_bgs()
def loupe_rim(img):
    ring(img, LC[0], LC[1], LR + 16, SHADOWC, 10, a=0.35)
    # handle
    a = math.radians(48); hx0, hy0 = LC[0] + (LR + 22) * math.cos(a), LC[1] + (LR + 22) * math.sin(a)
    hx1, hy1 = hx0 + 120 * math.cos(a), min(1500, hy0 + 120 * math.sin(a))
    stroke(img, [(hx0, hy0), (hx1, hy1)], GREEN_D, 70); stroke(img, [(hx0, hy0), (hx1, hy1)], GREEN, 56)
    stroke(img, [(hx0 - 12, hy0 + 8), (hx1 - 12, hy1 + 8)], GREEN_L, 8, a=0.8)
    ring(img, LC[0], LC[1], LR + 4, GREEN_D, 44)
    ring(img, LC[0], LC[1], LR + 4, GREEN, 32)
    ring(img, LC[0], LC[1], LR - 2, GREEN_L, 6, a=0.9, a0=190, a1=300)
    ring(img, LC[0], LC[1], LR - 60, (255, 255, 255), 16, a=0.12, a0=200, a1=250)
def lens(img, kind, draw_fn):
    L = LBG[kind].copy()
    draw_fn(L)
    L = L * LVIG
    img[:] = img * (1 - LMASK) + L * LMASK
    loupe_rim(img)

def glow_add(L, gb, strength=1.0):
    g = cv2.GaussianBlur(cv2.resize(gb, (W // 4, H // 4), interpolation=cv2.INTER_AREA), (0, 0), 3.2)
    g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    L += np.array(CYAN, np.float32) * np.clip(g * 0.9 * strength, 0, 1) * 0.85

# walking ants on tunnel paths
def path_arr(P, n=300):
    P = np.array(P, np.float32); seg = np.linalg.norm(np.diff(P, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
    s = np.linspace(0, cum[-1], n); x = np.interp(s, cum, P[:, 0]); y = np.interp(s, cum, P[:, 1])
    return np.stack([x, y], 1), cum[-1]
PATHS = [path_arr(P) for P in TUNNELS]
WALKERS = [(0, 0.05, 1), (0, 0.55, 1), (1, 0.2, 1), (1, 0.7, -1), (2, 0.35, 1), (3, 0.1, 1), (3, 0.62, -1), (2, 0.85, -1)]
def walkers(img, t, L=82, n=None):
    for (pi, off, d) in WALKERS[:n]:
        P, ln_ = PATHS[pi]; q = (off + d * t * 70 / ln_) % 1.0
        i = int(q * (len(P) - 2)); p, p2 = P[i], P[i + 1]
        dx, dy = (p2 - p) * d; ang = math.degrees(math.atan2(dy, dx))
        flip = dx < 0
        if flip: ang = ang - 180
        ant(img, p[0], p[1] - 4, L, ang=ang, phase=t * 16 + off * 9, flip=flip, t=t)

# ---------------- scenes ----------------
def s_hook(img, lt, t, ln, fi):
    img[:] = FARM_BLUR
    def dr(L):
        gb = np.zeros((H, W), np.float32)
        ant(L, 490, 1060, 660, phase=t * 3.2, mode="xray", spir=1.0, tubes=1.0, t=t, glowbuf=gb)
        glow_add(L, gb, 1.0 + 0.25 * math.sin(t * 4))
    lens(img, "xray", dr)
    title(img, "ANTS HAVE", 132, 265, lt, -1, UMBER)
    title(img, "NO LUNGS.", 120, 425, lt, -1, CREAM, RED)
    chip(img, "LUNGS: 0", 540, 1400, lt, -1, dot=RED, size=46)
def s_tease(img, lt, t, ln, fi):
    img[:] = FARM; walkers(img, t + 3)
    title(img, "SO HOW DO", 112, 265, lt, 0.0, UMBER)
    title(img, "THEY BREATHE?", 104, 420, lt, kw(ln, "breathe") - 0.25, CREAM, GREEN)
    for (x, y, ph) in ((880, 1120, 0), (200, 1160, 1.7), (565, 1290, 3.1)):
        u = seq(lt, 0.15 + ph * 0.12, 0.35)
        put(img, text_spr("?", 96, CREAM, None, "L", outline=UMBER), x, y - 10 + 8 * math.sin(lt * 4 + ph), a=u, sc=back(u, 2.4), rot=8 * math.sin(lt * 3 + ph))
    chip(img, "HINT: IT KEEPS THEM TINY", 540, 760, lt, kw(ln, "tiny") - 0.35, dot=GREEN_L, size=44)
def s_holes(img, lt, t, ln, fi):
    img[:] = FARM_BLUR; th = kw(ln, "holes") - 0.15
    sp = seq(lt, th, 1.0)
    def dr(L):
        X = ant(L, 490, 1070, 660, phase=t * 3.0, spir=sp, t=t)
        if lt > kw(ln, "sides") - 0.2:
            p = X([SPIR[4]])[0]; u = eout(seq(lt, kw(ln, "sides") - 0.2, 0.3))
            stroke(L, [(330, 790), (330 + (p[0] - 330) * u, 790 + (p[1] - 790) * u)], UMBER, 5)
    lens(img, "light", dr)
    title(img, "TINY HOLES", 124, 265, lt, 0.0, UMBER)
    title(img, "ALONG THEIR SIDES", 92, 420, lt, kw(ln, "sides") - 0.3, CREAM, GREEN)
    chip(img, "SPIRACLES", 330, 770, lt, kw(ln, "sides"), dot=(16, 8, 6), size=44)
def s_valves(img, lt, t, ln, fi):
    img[:] = FARM_BLUR; to = kw(ln, "open") - 0.1
    # open/shut cycle: shut until "open", then alternate every 0.65 s
    if lt < to: o = 0.15
    else:
        k = (lt - to) / 0.65; ph = k % 1.0; o = 0.15 + 0.85 * (ease(ph * 3) if int(k) % 2 == 0 else 1 - ease(ph * 3))
    def dr(L):
        cx, cy = 540, 1060
        # muscles (striated bands) contract when shutting
        for sgn in (-1, 1):
            x0 = cx + sgn * 205; x1 = cx + sgn * (370 - 50 * (1 - o))
            for j in range(-2, 3):
                stroke(L, [(x0, cy + j * 22), (x1, cy + j * 26)], (196, 96, 98), 18, a=0.95)
                for q in np.linspace(0.1, 0.9, 7):
                    xq = x0 + (x1 - x0) * q; stroke(L, [(xq, cy + j * 22 - 8), (xq, cy + j * 24 + 8)], (150, 60, 66), 3, a=0.8)
        disc(L, cx, cy, 205, (70, 30, 20)); disc(L, cx, cy, 190, (150, 82, 52)); ring(L, cx, cy, 190, (186, 112, 72), 10, a0=200, a1=320)
        disc(L, cx, cy, 150, (92, 40, 26))
        ry = max(6, 128 * o)
        poly(L, ell_pts(cx, cy, 132, ry), (14, 6, 4))
        # lips
        stroke(L, ell_pts(cx, cy, 134, ry + 4)[:24], (196, 120, 78), 8, a=0.9)
        stroke(L, ell_pts(cx, cy, 134, ry + 4)[24:], (60, 24, 14), 8, a=0.9)
        if o > 0.35:
            for j in range(14):
                q = (lt * 0.9 + j / 14) % 1.0; ang = j * 2.4
                r = 420 * (1 - q); x = cx + r * math.cos(ang); y = cy + r * math.sin(ang) * 0.9
                if r < 130 and abs(y - cy) > ry: continue
                disc(L, x, y, 9 * (0.4 + 0.6 * (1 - q)), CYAN, a=min(1, (o - 0.35) * 3) * min(1, q * 4))
    lens(img, "skin", dr)
    title(img, "LITTLE MUSCLES", 104, 265, lt, 0.0, UMBER)
    title(img, "OPEN & SHUT", 104, 420, lt, to - 0.2, CREAM, GREEN)
    if lt > to - 0.2:
        isopen = o > 0.6
        chip(img, "OPEN", 330, 1400, lt, to - 0.2, dot=CYAN, size=46, a=1.0 if isopen else 0.45, sc=1.08 if isopen else 0.92)
        chip(img, "SHUT", 750, 1400, lt, to - 0.2, dot=RED, size=46, a=0.45 if isopen else 1.0, sc=0.92 if isopen else 1.08)
def s_tubes(img, lt, t, ln, fi):
    img[:] = FARM_BLUR
    g = 0.12 + 0.88 * ease(seq(lt, kw(ln, "web") - 0.6, 1.7))
    def dr(L):
        gb = np.zeros((H, W), np.float32)
        ant(L, 700, 1030, 1150, phase=t * 3.2, mode="xray", spir=1.0, tubes=g, t=t, glowbuf=gb)
        glow_add(L, gb, 0.8 + 0.4 * g)
        # air drifting into the spiracles
        X = AntXf(700, 1030, 1150)
        for i, sp in enumerate(SPIR):
            p = X([sp])[0]
            for j in range(2):
                q = (lt * 0.7 + j * 0.5 + i * 0.13) % 1.0
                disc(L, p[0] + 30 * math.sin(i + j), p[1] - 120 * (1 - q), 5, CYAN, a=min(1, q * 3) * (1 - q) * 1.6)
    lens(img, "xray", dr)
    title(img, "A WEB OF", 124, 265, lt, 0.0, UMBER)
    title(img, "AIR TUBES", 116, 420, lt, kw(ln, "tubes") - 0.3, CYAN, NAVY)
    chip(img, "TO EVERY CELL", 540, 1400, lt, kw(ln, "every") - 0.2, dot=CYAN, size=46)
def s_blood(img, lt, t, ln, fi):
    img[:] = FARM_BLUR; tx = kw(ln, "doesn't") - 0.05; tc = kw(ln, "carry") - 0.2
    def dr(L):
        gb = np.zeros((H, W), np.float32)
        # blood drop (left)
        dx, dy = 340, 1010; u = back(seq(lt, 0.0, 0.4), 2.0); r = 105 * u
        if r > 2:
            poly(L, [(dx - r * 0.86, dy - r * 0.5), (dx, dy - r * 2.0), (dx + r * 0.86, dy - r * 0.5)], (200, 40, 52))
            disc(L, dx, dy, r, (200, 40, 52)); disc(L, dx - r * 0.35, dy - r * 0.35, r * 0.22, (255, 170, 170), 0.8)
            for j in range(4):
                a = j * 1.6 + lt * 1.2; disc(L, dx + r * 0.45 * math.cos(a), dy + r * 0.3 * math.sin(a) + 10, 9, CYAN, 0.9 * (1 - seq(lt, tx, 0.3)))
        v = seq(lt, tx, 0.18)
        if v > 0:
            s_ = 1 + 0.6 * (1 - eout(v)); k = 120 * s_
            for (a0, b0) in (((-1, -1), (1, 1)), ((1, -1), (-1, 1))):
                stroke(L, [(dx + a0[0] * k, dy - 50 + a0[1] * k), (dx + b0[0] * k, dy - 50 + b0[1] * k)], (255, 80, 60), 30, a=min(1, v * 3))
        # tube feeding a cluster of cells (right)
        tube = np.array([(760 + 10 * math.sin(q * 3), 690 + q * 380) for q in np.linspace(0, 1, 40)], np.float32)
        ug = ease(seq(lt, 0.2, 0.8)); k_ = max(2, int(len(tube) * ug))
        stroke(L, tube[:k_], CYAN, 22); cv2.polylines(gb, [np.int32(tube[:k_])], False, 1.0, 50)
        cells = [(700, 1150), (800, 1140), (750, 1225), (660, 1235), (845, 1230)]
        arrive = seq(lt, 1.0, 0.5)
        for i, (cx, cy) in enumerate(cells):
            pul = 1 + 0.06 * math.sin(lt * 5 + i) * arrive
            disc(L, cx, cy, 52 * pul, (240, 214, 186)); ring(L, cx, cy, 52 * pul, (140, 96, 80), 5)
            disc(L, cx + 6, cy + 4, 15, (160, 96, 110))
            if arrive > 0: cv2.circle(gb, (cx, cy), 46, 0.5 * arrive, -1)
        if ug >= 1:
            for j in range(6):
                q = (lt * 0.8 + j / 6) % 1.0; p = tube[int(q * (len(tube) - 1))]
                disc(L, p[0], p[1], 8, (240, 255, 255))
        glow_add(L, gb, 1.0)
    lens(img, "xray", dr)
    title(img, "BLOOD DOESN'T", 108, 265, lt, 0.0, UMBER)
    title(img, "CARRY THE OXYGEN", 92, 420, lt, tc, CREAM, RED)
    chip(img, "BLOOD", 340, 1330, lt, 0.3, dot=(200, 40, 52), size=42)
    chip(img, "AIR TUBES", 760, 1335, lt, 0.6, dot=CYAN, size=42)
def s_payoff(img, lt, t, ln, fi):
    img[:] = FARM; walkers(img, t + 7, n=5)
    td = kw(ln, "drift") - 0.25; tr = kw(ln, "reason") - 0.3; ts = kw(ln, "small", 1) - 0.2
    title(img, "AIR CAN ONLY", 112, 265, lt, 0.0, UMBER)
    title(img, "DRIFT SO FAR", 112, 420, lt, td, CREAM, GREEN)
    # field card
    u = eout(seq(lt, 0.0, 0.35)); x0, x1, y0, y1 = 80, 1000, 660 + (1 - u) * 900, 1460 + (1 - u) * 900
    if "card" not in _SP:
        S = 2; w, h = 920 + 40, 800 + 40; im, d = canvas(w, h, S)
        d.rounded_rectangle([(20 * S, 20 * S), ((w - 20) * S, (h - 20) * S)], radius=40 * S, fill=CREAM + (255,), outline=UMBER + (255,), width=6 * S)
        for yy in range(120, h - 40, 56): d.line([(50 * S, yy * S), ((w - 50) * S, yy * S)], fill=(222, 210, 186, 255), width=2 * S)
        _SP["card"] = finish(im, w, h, off=(0, 14), blur=10, dark=0.4)
    put(img, _SP["card"], 540, (y0 + y1) / 2)
    if u < 1: return
    # tube growing longer; air fades with distance
    Lt = 220 + 560 * ease(seq(lt, td, 1.5)); ty = 860; tx0 = 150
    stroke(img, [(tx0, ty), (tx0 + Lt, ty)], UMBER, 64); stroke(img, [(tx0, ty), (tx0 + Lt, ty)], (236, 230, 214), 50)
    xs = np.linspace(tx0, tx0 + Lt, 60)
    for i in range(len(xs) - 1):
        f = math.exp(-(xs[i] - tx0) / 260)
        stroke(img, [(xs[i], ty), (xs[i + 1] + 1, ty)], mix((236, 230, 214), CYAN, f), 40)
    for j in range(16):
        q = ((lt * 0.35 + j / 16) % 1.0); d_ = Lt * q
        f = math.exp(-d_ / 200)
        disc(img, tx0 + d_, ty + 12 * math.sin(j * 2.3 + lt * 2), 8, CYAN_D, a=f)
    disc(img, tx0 - 8, ty, 40, UMBER); disc(img, tx0 - 8, ty, 26, (16, 8, 6))
    chip(img, "AIR IN", 230, 760, lt, td, dot=CYAN, size=40)
    if Lt > 640: chip(img, "RUNS OUT", 820, 760, lt, td + 1.0, dot=RED, size=40)
    # small ant fine, giant ghost not
    if lt > tr:
        ant(img, 290, 1215, 220, phase=t * 14, t=t, a=seq(lt, tr, 0.2))
        chip(img, "TINY: ENOUGH AIR", 290, 1385, lt, tr + 0.1, dot=GREEN_L, size=34)
        ant(img, 740, 1225, 340, phase=0, t=t, ghost=True, a=seq(lt, tr + 0.3, 0.3) * 0.85)
        chip(img, "GIANT: NOT ENOUGH", 750, 1385, lt, tr + 0.4, dot=RED, size=34)
    stamp(img, "THEY STAY SMALL", 540, 1010, lt, ts, size=58, rot=-5)
def tunnel_switch(img, u, t):
    x0, x1, y = 230, 850, 860
    stroke(img, [(x0, y), (x1, y)], (130, 86, 52), 196); stroke(img, [(x0, y), (x1, y)], TUN, 170)
    stroke(img, [(x0, y + 40), (x1, y + 40)], (52, 32, 22), 70, a=0.6)
    px = x0 + (x1 - x0) * u
    if u > 0.01:
        gb = np.zeros((H, W), np.float32)
        stroke(img, [(x0, y), (px, y)], CYAN_D, 120, a=0.8); stroke(img, [(x0, y - 20), (px, y - 20)], CYAN, 40, a=0.6)
        cv2.line(gb, (x0, y), (int(px), y), 1.0, 110)
        for j in range(8):
            q = ((t * 0.6 + j / 8) % 1.0) * u; disc(img, x0 + (x1 - x0) * q, y + 30 * math.sin(j * 2.1), 8, (240, 255, 255), 0.9)
        glow_add(img, gb, 0.7)
    ant(img, px, y + 10 - 0.215 * 150 + 40, 150, phase=t * 18 if 0.02 < u < 0.98 else 0, t=t)
def s_end(img, lt, t, ln, fi):
    img[:] = FARM; walkers(img, t + 11, n=4)
    title(img, "SOUNDS FAKE?", 112, 265, lt, 0.0, UMBER)
    t_it = wt(ln, 2) - 0.1; u = ease(seq(lt, t_it, 0.7))
    chip(img, "FAKE", 230, 700, lt, 0.0, dot=RED, size=50, a=1 - 0.5 * u, sc=1 - 0.1 * u)
    chip(img, "TRUE", 850, 700, lt, 0.0, dot=CYAN, size=50, a=0.55 + 0.45 * u, sc=1 + 0.15 * math.sin(math.pi * min(1, u * 1.1)))
    tunnel_switch(img, u, t)
    title(img, "IT'S TRUE.", 118, 1110, lt, t_it + 0.3, CREAM, GREEN)
    title(img, "FOLLOW FOR MORE", 76, 1300, lt, wt(ln, 4) - 0.1, UMBER, CREAM)
SCN = {"hook": s_hook, "tease": s_tease, "holes": s_holes, "valves": s_valves, "tubes": s_tubes,
       "blood": s_blood, "payoff": s_payoff, "end": s_end}

# ---------------- music ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(109)
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def glock(at, m_, g=0.03, dur=0.9):
    x = np.arange(int(dur * SR)) / SR; f = mf(m_)
    s = np.sin(2 * np.pi * f * x) * np.exp(-x * 4.5) + 0.3 * np.sin(2 * np.pi * f * 2.76 * x) * np.exp(-x * 14) + 0.1 * np.sin(2 * np.pi * f * 5.4 * x) * np.exp(-x * 30)
    place(music, at, (s * np.minimum(1, x * 900)).astype(np.float32), g)
def pizz(at, m_, g=0.08, dur=0.45):
    x = np.arange(int(dur * SR)) / SR; f = mf(m_)
    place(music, at, ((np.sin(2 * np.pi * f * x) + 0.35 * np.sin(4 * np.pi * f * x)) * np.exp(-x * 8) * np.minimum(1, x * 300)).astype(np.float32), g)
def block(at, g=0.03, f=1400):
    x = np.arange(int(0.06 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * f * x) * np.exp(-x * 90) + 0.4 * np.sin(2 * np.pi * f * 1.6 * x) * np.exp(-x * 120)).astype(np.float32), g)
def brush(at, g=0.01, dur=0.09):
    x = np.arange(int(dur * SR)) / SR; s = rngm.normal(0, 1, len(x)); s = s - np.convolve(s, np.ones(4) / 4, mode="same")
    place(music, at, (s * np.exp(-x * 45)).astype(np.float32), g)
def pop(at, g=0.1, f0=900, f1=300):
    x = np.arange(int(0.14 * SR)) / SR; f = f1 + (f0 - f1) * np.exp(-x * 35)
    place(music, at, (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-x * 22)).astype(np.float32), g)
def breath(at, dur=1.4, g=0.05):
    x = np.arange(int(dur * SR)) / SR; s = rngm.normal(0, 1, len(x)); s = np.convolve(s, np.ones(18) / 18, mode="same")
    place(music, at, (s * np.sin(np.pi * x / dur) ** 2).astype(np.float32), g)
BPM = 100; Q = 60 / BPM
CH = [[41, 65, 69, 72], [38, 65, 69, 74], [34, 65, 70, 74], [36, 64, 67, 72]]   # F Dm Bb C
MEL = [[77, 79, 81, 84, 81, 79], [77, 74, 77, 81, 79, 77], [74, 77, 79, 82, 81, 79], [76, 79, 84, 82, 79, 76]]
bar = 0
while bar * Q * 4 < total:
    c_ = bar % 4; t0 = bar * Q * 4; ch = CH[c_]
    pizz(t0, ch[0]); pizz(t0 + Q, ch[0] + 7, 0.05); pizz(t0 + 2 * Q, ch[0] + 12, 0.06); pizz(t0 + 3 * Q, ch[0] + 7, 0.05)
    for b in (0.5, 1.5, 2.5, 3.5):
        for j, m_ in enumerate(ch[1:]): glock(t0 + b * Q + j * 0.012, m_ - 12, 0.008, 0.5)
    for s_ in range(8): brush(t0 + s_ * Q / 2, 0.012 if s_ % 2 else 0.006)
    block(t0 + Q, 0.025); block(t0 + 2.5 * Q, 0.02, 1100); block(t0 + 3 * Q, 0.025)
    for j, beat in enumerate((0, 0.5, 1.5, 2, 2.5, 3.5)): glock(t0 + beat * Q, MEL[c_][j], 0.022)
    bar += 1
hook_hit(music, 0.3); glock(0.0, 77, 0.05); glock(0.0, 84, 0.04)
for i, ln in enumerate(LINES):
    if i > 0: whoosh(music, ln["_s"], 0.11, 0.4)
def at(ln, w, d=0.0): return ln["_s"] + kw(ln, w) + d
ho = SC["holes"]
for i in range(len(SPIR)): pop(at(ho, "holes", -0.15 + i / len(SPIR)), 0.07, 1000 + i * 90, 350)
va = SC["valves"]; to = at(va, "open", -0.1)
k = 0
while to + k * 0.65 < va["_se"] - 0.1:
    block(to + k * 0.65, 0.05, 900 if k % 2 else 1300); k += 1
tu = SC["tubes"]; breath(at(tu, "air", -0.2), 1.6, 0.06); breath(at(tu, "web", 0.2), 1.6, 0.05)
for j, m_ in enumerate((72, 77, 81, 84)): glock(at(tu, "tubes", j * 0.08), m_, 0.03)
bl = SC["blood"]; pop(at(bl, "doesn't", -0.05), 0.14, 260, 70); block(at(bl, "doesn't", -0.05), 0.05, 600)
pa = SC["payoff"]
fz0 = at(pa, "drift", 0.3); x_ = np.arange(int(1.4 * SR)) / SR
place(music, fz0, (np.sin(2 * np.pi * np.cumsum(900 * np.exp(-x_ * 1.2) + 120) / SR) * 0.5 * np.exp(-x_ * 1.6)).astype(np.float32), 0.05)
pop(at(pa, "small", 0.0), 0.1, 600, 200); block(at(pa, "small", 0.0), 0.05, 800)
en = SC["end"]; tg = en["_s"] + wt(en, 2) - 0.1
for j in range(6): block(tg + j * 0.11, 0.03, 1500 + (j % 2) * 300)
breath(tg, 0.8, 0.05)
for j, m_ in enumerate((65, 69, 72, 77, 81, 84)): glock(tg + 0.7 + j * 0.07, m_, 0.04)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
_CW = {}
def cap_word(wd, size):
    k = (wd, size)
    if k not in _CW:
        f = font("L", size); tw = f.getlength(wd); pad = 12
        im = Image.new("L", (int(tw + 2 * pad), int(size * 1.5 + 2 * pad)), 0)
        ImageDraw.Draw(im).text((pad, pad + size * 0.78), wd, font=f, fill=255, anchor="lm")
        _CW[k] = (np.asarray(im).astype(np.float32) / 255, int(tw), pad)
    return _CW[k]
_BAND = {}
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 76
    def width(sz): return sum(cap_word(w_, sz)[1] for w_ in ws) + 34 * (len(ws) - 1)
    while width(size) > 860 and size > 44: size -= 4
    tw = width(size); bw = int(tw + 100); bh = int(size * 1.72)
    key = (bw, bh)
    if key not in _BAND:
        S = 2; im, d = canvas(bw + 40, bh + 40, S)
        d.rounded_rectangle([(20 * S, 20 * S), ((20 + bw) * S, (20 + bh) * S)], radius=int(bh * 0.3 * S), fill=CREAM + (255,), outline=UMBER + (255,), width=int(6 * S))
        _BAND[key] = finish(im, bw + 40, bh + 40, off=(0, 9), blur=7, dark=0.45)
    put(img, _BAND[key], W / 2, CAP_Y)
    x = (W - tw) / 2
    for i, w_ in zip(g, ws):
        m, tw_, pad = cap_word(w_, size); act = words[i][1] <= t < words[i][2]
        h, w = m.shape; xx0, yy0 = int(x - pad), int(CAP_Y - h / 2)
        if act:
            r_ = size * 0.55
            stroke(img, [(x - 12 + r_, CAP_Y), (max(x - 12 + r_, x + tw_ + 12 - r_), CAP_Y)], GREEN, 2 * r_)
        col = np.array(CREAM if act else UMBER, np.float32)
        img[yy0:yy0 + h, xx0:xx0 + w] = img[yy0:yy0 + h, xx0:xx0 + w] * (1 - m[..., None]) + col * m[..., None]
        x += tw_ + 34

# ---------------- sand-pour wipe ----------------
EDGE = (np.cumsum(rng0.normal(0, 1, W)) * 2.2).astype(np.float32); EDGE -= EDGE.mean()
EDGE += 14 * np.sin(np.arange(W) / 40.0)
TR = 0.36
def sand_wipe(old, new, u):
    ye = ease(u) * (H + 260) - 130 + EDGE
    dlt = ye[None, :] - _yy
    m = np.clip(dlt / 4, 0, 1)[..., None]
    band = np.clip(1 - np.abs(dlt - 10) / 14, 0, 1)[..., None] * (u < 0.99)
    out = old * (1 - m) + new * m
    return out * (1 - band) + np.array(SANDS[1], np.float32) * band

# ---------------- frame ----------------
def scene_img(ln, lt, t, fi):
    img = np.empty((H, W, 3), np.float32); SCN[ln["scene"]["type"]](img, lt, t, ln, fi); return img
def frame_img(t, fi):
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    img = scene_img(ln, lt, t, fi)
    if i > 0 and lt < TR:
        prev = LINES[i - 1]; old = scene_img(prev, prev["_se"] - prev["_s"] + lt, t, fi)
        img = sand_wipe(old, img, lt / TR)
    frame_rails(img); glass(img, t)
    caption(img, t)
    y = 1886; x0, x1 = 60, 1020; px = x0 + (x1 - x0) * min(1.0, t / total)
    stroke(img, [(x0, y), (x1, y)], (130, 86, 52), 24); stroke(img, [(x0, y), (x1, y)], TUN, 16)
    stroke(img, [(x0, y), (px, y)], CYAN, 10)
    ant(img, px, y - 6, 44, phase=t * 18, t=t)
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
