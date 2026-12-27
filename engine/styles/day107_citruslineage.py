"""Day 107 — CITRUS-LINEAGE style (oranges are pomelo x mandarin hybrids; grapefruit is orange x pomelo).
A bright modern family-tree INFOGRAPHIC where the fruit are the data, unlike every earlier look:
- nodes: glossy citrus cross-section WHEELS drawn per fruit (rind with oil-gland dots, white pith ring of the right
  thickness, radial segments with juice-vesicle strokes, membranes, a soft gloss), each with its own colours:
  orange, mandarin, pomelo (thick pith, pink flesh), grapefruit (ruby); a dashed "?" node for the mystery child;
- edges: rounded glass TUBES with an ink outline that FILL WITH JUICE from parent to child, bubbles riding the flow;
  the child pops in when the juice arrives;
- the orange's own segments RECOLOUR into mandarin / pomelo shares, with a stacked share bar + legend chips;
- grounds alternate warm cream infographic paper (drifting dot grid, warm glow) and deep leaf green with a giant
  slowly turning citrus-wheel watermark;
- type: Unbounded ExtraBold titles (some on leaf-green pills), Gabarito Black label chips with colour dots;
- cuts: a CITRUS-SEGMENT WIPE (pie sweep from 12 o'clock with a bright juice edge);
- captions: cream rounded band with ink rule, Gabarito, active word orange on a leaf-green chip;
  progress: a juice tube along the bottom with a little rolling orange wheel at its head;
- ending: a pill TOGGLE whose knob is an orange wheel that rolls from FAKE to TRUE, juice filling the track.
Music: original sunny marimba bed in G (marimba, pizzicato bass, shaker, claps), plops when nodes pop, juice glugs.
Usage: python3 engine/styles/day107_citruslineage.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

INK = (30, 34, 30); CREAM = (255, 246, 228); PAPER = (255, 243, 222); LEAF = (16, 64, 50); LEAF_L = (40, 104, 78)
ORANGE = (255, 140, 26); ORANGE_L = (255, 178, 70); MAND = (250, 92, 30); POM = (255, 140, 156); POM_R = (206, 214, 90)
RUBY = (226, 52, 82); SOIL = (120, 78, 48); SHADOWC = (60, 36, 18)
CAP_Y = 1620

FONTFILE = {"U": ("Unbounded-VF.ttf", 800), "G": ("Gabarito-VF.ttf", 900), "g": ("Gabarito-VF.ttf", 700)}
_F = {}
def font(kind, s):
    k = (kind, int(s))
    if k not in _F:
        fn, wg = FONTFILE[kind]; f = ImageFont.truetype(os.path.join(FONTS, fn), int(s))
        try: f.set_variation_by_axes([wg])
        except Exception: pass
        _F[k] = f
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

# ---------------- anti-aliased drawing on the float frame ----------------
def _region(pts, pad):
    P = np.asarray(pts, np.float32).reshape(-1, 2)
    x0 = int(max(0, P[:, 0].min() - pad)); y0 = int(max(0, P[:, 1].min() - pad))
    x1 = int(min(W, P[:, 0].max() + pad + 1)); y1 = int(min(H, P[:, 1].max() + pad + 1))
    return P, x0, y0, x1, y1
def _blend(img, x0, y0, m, col, a):
    h, w = m.shape; reg = img[y0:y0 + h, x0:x0 + w]
    mm = (m.astype(np.float32) * (a / 255.0))[..., None]
    reg[:] = reg * (1 - mm) + np.array(col, np.float32) * mm
def stroke(img, pts, col, w, a=1.0, closed=False):
    if a <= 0.01 or len(pts) < 2: return
    P, x0, y0, x1, y1 = _region(pts, w)
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    Q = np.round((P - [x0, y0]) * 4).astype(np.int32)
    cv2.polylines(m, [Q], closed, 255, max(1, int(round(w))), cv2.LINE_AA, 2)
    _blend(img, x0, y0, m, col, a)
def disc(img, x, y, r, col, a=1.0):
    if a <= 0.01 or r <= 0.5: return
    _, x0, y0, x1, y1 = _region([(x, y)], r + 2)
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.circle(m, (int(round((x - x0) * 4)), int(round((y - y0) * 4))), int(r * 4), 255, -1, cv2.LINE_AA, 2)
    _blend(img, x0, y0, m, col, a)
def arc(img, x, y, r, col, w, a0=0, a1=360, a=1.0):
    _, x0, y0, x1, y1 = _region([(x, y)], r + w)
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.ellipse(m, (int(round((x - x0) * 4)), int(round((y - y0) * 4))), (int(r * 4), int(r * 4)), 0, a0, a1, 255, int(w), cv2.LINE_AA, 2)
    _blend(img, x0, y0, m, col, a)
def poly(img, pts, col, a=1.0):
    P, x0, y0, x1, y1 = _region(pts, 2)
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], 255, cv2.LINE_AA, 2)
    _blend(img, x0, y0, m, col, a)

# ---------------- sprites ----------------
def finish(im, w, h, shadow=True, off=(0, 12), blur=10, dark=0.32):
    a = np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32)
    rgb, al = a[..., :3], a[..., 3] / 255
    if shadow:
        ox, oy = off; sh = np.zeros_like(al)
        sh[oy:, ox:] = al[:h - oy, :w - ox] if ox else al[:h - oy, :]
        sh = cv2.GaussianBlur(sh, (0, 0), blur) * dark
        na = al + sh * (1 - al)
        rgb = (rgb * al[..., None] + np.array(SHADOWC, np.float32) * (sh * (1 - al))[..., None]) / np.maximum(na[..., None], 1e-3)
        al = na
    return (rgb, al, w)
def canvas(w, h, S=2):
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); return im, ImageDraw.Draw(im)
def put(img, spr, cx, cy, a=1.0, sc=1.0, rot=0.0):
    rgb, al = spr[0], spr[1]
    if a <= 0.01 or sc <= 0.02: return
    if sc != 1.0 or rot:
        hh, ww = al.shape
        M = cv2.getRotationMatrix2D((ww / 2, hh / 2), rot, sc)
        nw, nh = int(ww * max(sc, 1.0) * 1.05 + 20), int(hh * max(sc, 1.0) * 1.05 + 20)
        M[0, 2] += (nw - ww) / 2; M[1, 2] += (nh - hh) / 2
        rgb = cv2.warpAffine(rgb, M, (nw, nh), flags=cv2.INTER_LINEAR); al = cv2.warpAffine(al, M, (nw, nh), flags=cv2.INTER_LINEAR)
    hh, ww = al.shape; x0 = int(round(cx - ww / 2)); y0 = int(round(cy - hh / 2))
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + ww), min(H, y0 + hh)
    if X1 <= X0 or Y1 <= Y0: return
    sl = (slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0)); reg = img[Y0:Y1, X0:X1]
    aa = al[sl][..., None] * a
    reg[:] = reg * (1 - aa) + rgb[sl] * aa
def mix(c, d, u): return tuple(int(c[i] + (d[i] - c[i]) * u) for i in range(3))

FRUIT = {
    "orange":     dict(rind=ORANGE, rind_d=(222, 100, 10), pith=(255, 238, 206), flesh=(255, 160, 36), seg=10, pith_w=0.07),
    "mandarin":   dict(rind=MAND, rind_d=(206, 60, 14), pith=(255, 228, 196), flesh=(255, 120, 36), seg=9, pith_w=0.05),
    "pomelo":     dict(rind=POM_R, rind_d=(160, 172, 58), pith=(255, 248, 230), flesh=POM, seg=12, pith_w=0.2),
    "grapefruit": dict(rind=(255, 184, 70), rind_d=(230, 132, 40), pith=(255, 240, 216), flesh=RUBY, seg=11, pith_w=0.08),
}
_SP = {}
def wheel_spr(r, kind, segcols=None):
    key = ("wheel", int(r), kind, segcols)
    if key in _SP: return _SP[key]
    F = FRUIT[kind]; S = 2; pad = 40; w = h = int(2 * r + 2 * pad)
    im, d = canvas(w, h, S); c = w / 2 * S; R = r * S
    def E(rr): return [(c - rr, c - rr), (c + rr, c + rr)]
    d.ellipse(E(R), fill=F["rind"] + (255,))
    d.ellipse(E(R), outline=F["rind_d"] + (255,), width=int(0.035 * R))
    rng = np.random.default_rng(int(r) * 7 + len(kind))
    for _ in range(int(r * 1.4)):
        a = rng.uniform(0, 2 * math.pi); rr = R * rng.uniform(0.885, 0.95); s_ = R * rng.uniform(0.007, 0.014)
        x, y = c + rr * math.cos(a), c + rr * math.sin(a)
        d.ellipse([(x - s_, y - s_), (x + s_, y + s_)], fill=mix(F["rind"], (255, 236, 160), 0.45) + (255,))
    rp = R * (1 - 0.1); d.ellipse(E(rp), fill=F["pith"] + (255,))
    rf = rp - R * F["pith_w"]
    n = F["seg"]; rot0 = rng.uniform(0, 360)
    for k in range(n):
        col = segcols[k] if segcols else F["flesh"]
        a0 = rot0 + 360 * k / n; a1 = a0 + 360 / n
        d.pieslice(E(rf), a0, a1, fill=col + (255,))
        lite = mix(col, (255, 255, 235), 0.38); dark = mix(col, (120, 20, 10), 0.12)
        for _ in range(16):
            am = math.radians(rng.uniform(a0 + 4, a1 - 4)); q = rng.uniform(0.25, 0.9)
            L = rf * rng.uniform(0.08, 0.16)
            x0, y0 = c + rf * q * math.cos(am), c + rf * q * math.sin(am)
            x1, y1 = c + (rf * q + L) * math.cos(am), c + (rf * q + L) * math.sin(am)
            d.line([(x0, y0), (x1, y1)], fill=(lite if rng.random() < 0.7 else dark) + (255,), width=int(R * 0.028))
    for k in range(n):
        a = math.radians(rot0 + 360 * k / n)
        d.line([(c, c), (c + rf * math.cos(a), c + rf * math.sin(a))], fill=F["pith"] + (255,), width=int(R * 0.03))
    d.ellipse(E(rf), outline=F["pith"] + (255,), width=int(R * 0.02))
    d.ellipse(E(R * 0.07), fill=F["pith"] + (255,))
    gl = Image.new("RGBA", im.size, (0, 0, 0, 0)); g = ImageDraw.Draw(gl)
    g.arc(E(R * 0.8), 200, 250, fill=(255, 255, 255, 120), width=int(R * 0.05))
    g.ellipse([(c - R * 0.52, c - R * 0.66), (c - R * 0.42, c - R * 0.56)], fill=(255, 255, 255, 140))
    im = Image.alpha_composite(im, gl)
    _SP[key] = finish(im, w, h, off=(0, int(8 + r * 0.04)), blur=8 + r * 0.03)
    return _SP[key]
def wheel(img, x, y, r, kind, t=0.0, sc=1.0, a=1.0, spin=6.0, segcols=None, rot=None):
    put(img, wheel_spr(int(r), kind, segcols), x, y, a=a, sc=sc, rot=(t * spin if rot is None else rot))

def text_spr(txt, size, fg, bg=None, kind="U", maxw=980, dot=None, padx=None):
    key = ("txt", txt, size, fg, bg, kind, maxw, dot)
    if key in _SP: return _SP[key]
    s = size
    extra = (size * 0.9 if dot else 0)
    while font(kind, s).getlength(txt) + extra > maxw - (2 * s * 0.45 if bg else 0) and s > 28: s -= 2
    f = font(kind, s); tw = f.getlength(txt); px = (padx if padx is not None else s * 0.42) if bg else 6
    dx = s * 0.85 if dot else 0
    bw = int(tw + 2 * px + dx); bh = int(s * 1.42); pad = 24; w, h = bw + 2 * pad, bh + 2 * pad
    S = 2; im, d = canvas(w, h, S)
    if bg: d.rounded_rectangle([(pad * S, pad * S), ((pad + bw) * S, (pad + bh) * S)], radius=int(bh * 0.5 * S), fill=bg + (255,))
    if dot:
        rr = s * 0.28; cx_, cy_ = pad + px + rr, pad + bh / 2
        d.ellipse([((cx_ - rr) * S, (cy_ - rr) * S), ((cx_ + rr) * S, (cy_ + rr) * S)], fill=dot + (255,))
    d.text(((pad + px + dx + tw / 2) * S, (pad + bh / 2 + s * 0.02) * S), txt, font=font(kind, s * S), fill=fg + (255,), anchor="mm")
    _SP[key] = finish(im, w, h, shadow=bool(bg), off=(0, 7), blur=6, dark=0.28)
    return _SP[key]
def title(img, txt, size, cy, lt, at, fg=INK, bg=None, cx=540, maxw=980):
    if at > -1 and lt < at: return
    u = seq(lt, at, 0.38) if at > -1 else 1.0
    put(img, text_spr(txt, size, fg, bg, "U", maxw), cx, cy + (1 - eout(u)) * 70, a=min(1, u * 3), sc=0.85 + 0.15 * back(u, 2.2))
def chip(img, txt, x, y, lt, at, dot=None, bg=CREAM, fg=INK, size=46):
    if at > -1 and lt < at: return
    u = seq(lt, at, 0.3) if at > -1 else 1.0
    put(img, text_spr(txt, size, fg, bg, "G", 700, dot), x, y, a=min(1, u * 3), sc=back(u, 2.4))
def stamp(img, txt, cx, cy, lt, at, size=72, col=MAND, rot=-8):
    if lt < at: return
    key = ("stamp", txt, size, col)
    if key not in _SP:
        f = font("U", size); tw = f.getlength(txt); w, h = int(tw + 90), int(size * 1.9); S = 2; im, d = canvas(w, h, S)
        d.rounded_rectangle([(10 * S, 10 * S), ((w - 10) * S, (h - 10) * S)], radius=int(h * 0.3 * S), fill=CREAM + (235,), outline=col + (255,), width=int(9 * S))
        d.text((w / 2 * S, h / 2 * S), txt, font=font("U", size * S), fill=col + (255,), anchor="mm")
        _SP[key] = finish(im, w, h, off=(0, 8), blur=6, dark=0.3)
    u = seq(lt, at, 0.22)
    put(img, _SP[key], cx, cy, a=min(1, u * 2), sc=1 + 0.7 * (1 - eout(u)), rot=rot)

# ---------------- juice tubes ----------------
def bez(p0, p1, n=80):
    my = (p0[1] + p1[1]) / 2; c1 = (p0[0], my); c2 = (p1[0], my); s = np.linspace(0, 1, n)[:, None]
    P0, C1, C2, P1 = (np.array(p, np.float32) for p in (p0, c1, c2, p1))
    return (1 - s) ** 3 * P0 + 3 * (1 - s) ** 2 * s * C1 + 3 * (1 - s) * s ** 2 * C2 + s ** 3 * P1
def tube(img, p0, p1, u, col, t, w=30, empty=(250, 236, 212), dashed=False):
    P = bez(p0, p1)
    stroke(img, P, INK, w + 10)
    stroke(img, P, empty, w)
    if u <= 0: return
    k = max(1, int((len(P) - 1) * min(1, u)))
    F = P[:k + 1]
    stroke(img, F, col, w - 6)
    stroke(img, F + np.array([-w * 0.18, -2], np.float32), mix(col, (255, 255, 240), 0.55), max(3, w * 0.16), a=0.8)
    lite = mix(col, (255, 255, 240), 0.6)
    for j in range(5):
        q = ((t * 0.9 + j / 5) % 1.0) * min(1, u)
        p = P[int(q * (len(P) - 1))]
        disc(img, p[0] + 3, p[1], w * 0.14, lite, 0.85)
def mystery(img, x, y, r, lt, dark_bg=False):
    col = CREAM if dark_bg else INK
    puls = 1 + 0.04 * math.sin(lt * 6)
    rr = r * puls
    disc(img, x, y, rr, LEAF_L if dark_bg else (246, 230, 204))
    for k in range(18):
        a0 = k * 20 + lt * 40
        arc(img, x, y, rr, col, 9, a0, a0 + 11)
    put(img, text_spr("?", int(r * 1.0), ORANGE_L if dark_bg else MAND, None, "U"), x, y + 4, sc=puls, rot=6 * math.sin(lt * 3))

# ---------------- grounds ----------------
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
GLOW = np.clip(1 - (((_xx - W / 2) / (W * 0.8)) ** 2 + ((_yy - H * 0.5) / (H * 0.55)) ** 2), 0, 1)[..., None]
VIG = (1 - 0.28 * np.clip(((_xx - W / 2) / (W * 0.85)) ** 2 + ((_yy - H * 0.5) / (H * 0.75)) ** 2, 0, 1))[..., None].astype(np.float32)
CREAM_BASE = (np.array((250, 236, 210), np.float32) * (1 - GLOW) + np.array((255, 248, 232), np.float32) * GLOW).astype(np.float32)
_g = np.zeros((H + 48, W + 48), np.uint8)
for yy in range(0, H + 48, 48):
    for xx in range(0, W + 48, 48): cv2.circle(_g, (xx * 4 + 96, yy * 4 + 96), 10, 255, -1, cv2.LINE_AA, 2)
DOTS = (_g.astype(np.float32) / 255 * 0.55)[..., None]
LEAF_BASE = (np.array((10, 44, 34), np.float32) * (1 - GLOW) + np.array((22, 76, 58), np.float32) * GLOW).astype(np.float32)
_wm = np.zeros((2400, 2400), np.uint8); c0 = 1200
cv2.circle(_wm, (c0, c0), 1150, 255, 22, cv2.LINE_AA); cv2.circle(_wm, (c0, c0), 1050, 255, 10, cv2.LINE_AA)
cv2.circle(_wm, (c0, c0), 980, 255, 6, cv2.LINE_AA); cv2.circle(_wm, (c0, c0), 90, 255, 14, cv2.LINE_AA)
for k in range(10):
    a = 2 * math.pi * k / 10
    cv2.line(_wm, (int(c0 + 100 * math.cos(a)), int(c0 + 100 * math.sin(a))), (int(c0 + 980 * math.cos(a)), int(c0 + 980 * math.sin(a))), 255, 10, cv2.LINE_AA)
WM = _wm; del _g, _wm
def ground(kind, t):
    if kind == "cream":
        o = int(t * 9) % 48
        img = CREAM_BASE * (1 - DOTS[o:o + H, o:o + W]) + np.array((228, 206, 172), np.float32) * DOTS[o:o + H, o:o + W]
        return img.astype(np.float32)
    M = cv2.getRotationMatrix2D((1200, 1200), t * 4.0, 1.0); M[0, 2] += 540 - 1200; M[1, 2] += 1100 - 1200
    m = cv2.warpAffine(WM, M, (W, H)).astype(np.float32)[..., None] / 255 * 0.09
    return LEAF_BASE * (1 - m) + np.array((120, 200, 150), np.float32) * m
SCENE_BG = {"hook": "cream", "tease": "leaf", "mix": "cream", "parents": "leaf", "genome": "cream",
            "clone": "leaf", "payoff": "cream", "end": "leaf"}

# ---------------- trees (clone scene) ----------------
def tree_spr(sz):
    key = ("tree", sz)
    if key in _SP: return _SP[key]
    S = 2; w, h = int(sz * 1.3), int(sz * 1.25); im, d = canvas(w, h, S); cx = w / 2
    d.rounded_rectangle([((cx - sz * 0.07) * S, h * 0.55 * S), ((cx + sz * 0.07) * S, (h - 6) * S)], radius=int(sz * 0.04 * S), fill=(132, 88, 52, 255))
    

    d.line([(cx * S, h * 0.72 * S), ((cx + sz * 0.2) * S, h * 0.6 * S)], fill=(132, 88, 52, 255), width=int(sz * 0.06 * S))
    rng = np.random.default_rng(3)
    blobs = [(0, -0.05, 0.36), (-0.27, 0.07, 0.25), (0.27, 0.07, 0.25), (-0.16, -0.22, 0.24), (0.17, -0.22, 0.24), (0, 0.15, 0.24)]
    for i, (bx, by, br) in enumerate(blobs):
        x, y, r = cx + bx * sz, h * 0.42 + by * sz, br * sz
        d.ellipse([((x - r) * S, (y - r) * S), ((x + r) * S, (y + r) * S)], fill=((58, 140, 84) if i % 2 else (46, 122, 72)) + (255,))
    for i, (bx, by, br) in enumerate(blobs):
        x, y, r = cx + bx * sz - br * sz * 0.25, h * 0.42 + by * sz - br * sz * 0.3, br * sz * 0.45
        d.ellipse([((x - r) * S, (y - r) * S), ((x + r) * S, (y + r) * S)], fill=(84, 168, 100, 255))
    for (fx, fy) in ((-0.3, 0.12), (0.05, 0.0), (0.3, -0.05), (-0.1, -0.25), (0.2, 0.2), (-0.05, 0.25), (0.28, -0.28), (-0.32, -0.12)):
        x, y, r = cx + fx * sz, h * 0.42 + fy * sz, sz * 0.055
        d.ellipse([((x - r) * S, (y - r) * S), ((x + r) * S, (y + r) * S)], fill=ORANGE + (255,))
        d.ellipse([((x - r * 0.5) * S, (y - r * 0.6) * S), ((x - r * 0.1) * S, (y - r * 0.2) * S)], fill=(255, 214, 150, 255))
    _SP[key] = finish(im, w, h, off=(0, 10), blur=8, dark=0.35)
    return _SP[key]
def tree(img, x, base_y, sz, g=1.0, t=0.0):
    if g <= 0.01: return
    spr = tree_spr(sz); h = spr[1].shape[0]
    sc = back(g, 1.6)
    put(img, spr, x, base_y - h * sc / 2 + 6, sc=sc, rot=1.5 * math.sin(t * 1.3 + x))

# ---------------- scenes ----------------
def s_hook(img, lt, t, ln, fi):
    title(img, "NO WILD", 124, 300, lt, -1, INK)
    title(img, "ORANGES.", 116, 470, lt, -1, ORANGE_L, LEAF)
    wheel(img, 540, 1010 + 8 * math.sin(t * 2), 300, "orange", t, spin=8)
    chip(img, "WILD ORANGE TREES: 0", 540, 1410, lt, -1, dot=MAND, bg=CREAM, size=50)
    stamp(img, "ANYWHERE.", 760, 1220, lt, kw(ln, "anywhere") - 0.05, size=66, rot=-9)
def s_tease(img, lt, t, ln, fi):
    title(img, "WAIT TILL YOU", 84, 290, lt, 0.0, CREAM)
    title(img, "MEET THEIR KID", 92, 430, lt, kw(ln, "meet") - 0.25, LEAF, ORANGE_L)
    wheel(img, 540, 740, 150, "orange", t, sc=back(seq(lt, 0.0, 0.35), 1.8))
    tube(img, (540, 900), (540, 1060), 0.55 + 0.1 * math.sin(lt * 3), ORANGE, t, empty=(36, 92, 72))
    mystery(img, 540, 1230, 170, lt, dark_bg=True)
def s_mix(img, lt, t, ln, fi):
    title(img, "A MIX OF", 108, 285, lt, 0.0, INK)
    tm = kw(ln, "mix") - 0.15; tt_ = kw(ln, "two") - 0.15
    title(img, "TWO FRUITS", 100, 430, lt, tt_, ORANGE_L, LEAF)
    up = seq(lt, tm, 0.35); um = seq(lt, tm + 0.15, 0.35)
    fill = ease(seq(lt, tt_, 1.0))
    if up > 0:
        tube(img, (330, 930), (500, 1100), fill, POM, t)
    if um > 0:
        tube(img, (760, 880), (580, 1100), fill, MAND, t)
    arrive = seq(lt, tt_ + 0.9, 0.3)
    wheel(img, 540, 1270, 170, "orange", t, sc=1 + 0.12 * math.sin(math.pi * arrive))
    if up > 0: wheel(img, 270, 800, 150, "pomelo", t, sc=back(up, 1.8), spin=-5)
    if um > 0: wheel(img, 810, 790, 105, "mandarin", t, sc=back(um, 1.8), spin=7)
    chip(img, "POMELO", 270, 615, lt, tm + 0.1, dot=POM, size=42)
    chip(img, "MANDARIN", 810, 650, lt, tm + 0.25, dot=MAND, size=42)
    chip(img, "ORANGE", 540, 1488, lt, tt_ + 1.0, dot=ORANGE, size=42)
def s_parents(img, lt, t, ln, fi):
    tg = kw(ln, "giant") - 0.2; tl = kw(ln, "little") - 0.2
    title(img, "GIANT POMELO", 86, 290, lt, max(0.0, tg), CREAM)
    title(img, "LITTLE MANDARIN", 80, 430, lt, tl, LEAF, ORANGE_L)
    up = seq(lt, 0.0, 0.4)
    wheel(img, 350, 950, 255, "pomelo", t, sc=back(up, 1.6), spin=-4)
    um = seq(lt, tl, 0.35)
    if um > 0:
        hop = abs(math.sin(lt * 4.0)) * 18 * (1 - seq(lt, tl + 1.2, 0.5))
        wheel(img, 830, 1110 - hop, 95, "mandarin", t, sc=back(um, 2.0), spin=10)
    # dimension rules under each fruit
    v = eout(seq(lt, 0.3, 0.5))
    if v > 0:
        y = 1250; x0, x1 = 350 - 255 * v, 350 + 255 * v
        stroke(img, [(x0, y), (x1, y)], CREAM, 5); stroke(img, [(x0, y - 16), (x0, y + 16)], CREAM, 5); stroke(img, [(x1, y - 16), (x1, y + 16)], CREAM, 5)
    w_ = eout(seq(lt, tl + 0.2, 0.4))
    if w_ > 0:
        y = 1250; x0, x1 = 830 - 95 * w_, 830 + 95 * w_
        stroke(img, [(x0, y), (x1, y)], CREAM, 5); stroke(img, [(x0, y - 16), (x0, y + 16)], CREAM, 5); stroke(img, [(x1, y - 16), (x1, y + 16)], CREAM, 5)
    chip(img, "POMELO", 350, 1330, lt, 0.4, dot=POM, size=44)
    chip(img, "MANDARIN", 830, 1330, lt, tl + 0.3, dot=MAND, size=44)
N_ORANGE = FRUIT["orange"]["seg"]
def s_genome(img, lt, t, ln, fi):
    tm = kw(ln, "mandarin") - 0.2; tp = kw(ln, "pomelo") - 0.2
    title(img, "MORE MANDARIN", 80, 290, lt, 0.0, INK)
    title(img, "THAN POMELO", 80, 420, lt, tp - 0.1, ORANGE_L, LEAF)
    nm = int(round(6 * seq(lt, tm, 0.7))); npm = int(round(4 * seq(lt, tp, 0.5)))
    order = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    cols = [FRUIT["orange"]["flesh"]] * N_ORANGE
    for k in range(nm): cols[order[k]] = MAND
    for k in range(npm): cols[order[6 + k]] = POM
    wheel(img, 540, 930, 300, "orange", t, segcols=tuple(cols), spin=5)
    # stacked share bar (no exact percentages: just "more mandarin")
    x0, x1, y = 160, 920, 1400; Wb = x1 - x0
    stroke(img, [(x0, y), (x1, y)], INK, 48); stroke(img, [(x0, y), (x1, y)], (250, 236, 212), 38)
    fm = 0.6 * ease(seq(lt, tm, 0.7)); fp = 0.4 * ease(seq(lt, tp, 0.5))
    if fm > 0.01: stroke(img, [(x0, y), (x0 + Wb * fm, y)], MAND, 38)
    if fp > 0.01: stroke(img, [(x0 + Wb * 0.6, y), (x0 + Wb * (0.6 + fp), y)], POM, 38)
    chip(img, "MANDARIN", 330, 1310, lt, tm + 0.2, dot=MAND, size=40)
    chip(img, "POMELO", 790, 1310, lt, tp + 0.2, dot=POM, size=40)
def s_clone(img, lt, t, ln, fi):
    ts = kw(ln, "seed") - 0.2; tc = kw(ln, "copy") - 0.2; tmo = kw(ln, "mother") - 0.2
    title(img, "PLANT A SEED,", 84, 290, lt, 0.0, CREAM)
    title(img, "GET A COPY", 96, 430, lt, tc, LEAF, ORANGE_L)
    gy = 1330
    stroke(img, [(70, gy + 22), (1010, gy + 22)], SOIL, 44); stroke(img, [(70, gy + 4), (1010, gy + 4)], (96, 150, 70), 10)
    tree(img, 290, gy, 440, 1.0, t)
    # seed falls from the mother tree into the soil on the right
    u = seq(lt, ts, 0.7)
    if 0 < u < 1:
        x = 290 + (790 - 290) * u; y = 900 - 260 * math.sin(math.pi * u) + (gy - 900) * u ** 2
        poly(img, [(x - 10, y), (x, y - 20), (x + 10, y), (x, y + 12)], (238, 222, 180))
    elif u >= 1 and lt < tc + 0.1:
        disc(img, 790, gy + 6, 12, (238, 222, 180))
    g = ease(seq(lt, max(ts + 0.75, tc - 0.6), 0.9))
    tree(img, 790, gy, 440, g, t)
    e_ = seq(lt, tc, 0.3)
    if e_ > 0:
        put(img, text_spr("=", 120, ORANGE_L, None, "U"), 540, 1000, sc=back(e_, 2.4))
    chip(img, "MOTHER TREE", 290, 1440, lt, tmo, dot=ORANGE, size=40)
    stamp(img, "CLONE!", 800, 790, lt, tc + 0.35, size=54, col=ORANGE, rot=7)
def s_payoff(img, lt, t, ln, fi):
    tb = kw(ln, "barbados") - 0.3; th = kw(ln, "hello") - 0.15; to = kw(ln, "orange") - 0.2; tpo = kw(ln, "pomelo") - 0.2
    title(img, "BARBADOS, 1700s", 76, 290, lt, 0.0, INK)
    title(img, "HELLO, GRAPEFRUIT!", 76, 420, lt, th, CREAM, RUBY)
    uo = seq(lt, max(0.0, to - 0.2), 0.35); up = seq(lt, tpo, 0.35)
    fill = ease(seq(lt, tpo + 0.3, max(0.6, th - tpo - 0.3)))
    if uo > 0: tube(img, (330, 860), (500, 1000), fill, ORANGE, t)
    if up > 0: tube(img, (760, 890), (580, 1000), fill, POM, t)
    if uo > 0: wheel(img, 280, 730, 135, "orange", t, sc=back(uo, 1.8))
    if up > 0: wheel(img, 810, 730, 155, "pomelo", t, sc=back(up, 1.8), spin=-5)
    chip(img, "ORANGE", 200, 905, lt, to + 0.1, dot=ORANGE, size=40)
    chip(img, "POMELO", 890, 935, lt, tpo + 0.1, dot=POM, size=40)
    v = seq(lt, th, 0.35)
    if v <= 0:
        mystery(img, 540, 1170, 185, lt)
    else:
        for k in range(12):
            a = 2 * math.pi * k / 12 + lt * 0.4; r0 = 215 + 30 * eout(v); r1 = r0 + 40 + 30 * math.sin(lt * 5 + k)
            stroke(img, [(540 + r0 * math.cos(a), 1170 + r0 * math.sin(a)), (540 + r1 * math.cos(a), 1170 + r1 * math.sin(a))], RUBY, 12, a=min(1, v * 2))
        wheel(img, 540, 1170, 190, "grapefruit", t, sc=back(v, 2.0))
        chip(img, "GRAPEFRUIT", 540, 1458, lt, th + 0.2, dot=RUBY, size=44)
def toggle(img, u, t):
    x0, x1, y = 250, 830, 760
    stroke(img, [(x0, y), (x1, y)], INK, 170); stroke(img, [(x0, y), (x1, y)], (36, 92, 72), 152)
    px = x0 + (x1 - x0) * u
    if u > 0.01:
        stroke(img, [(x0, y), (px, y)], ORANGE, 132)
        stroke(img, [(x0 - 20, y - 36), (px, y - 36)], ORANGE_L, 14, a=0.8)
    for j in range(5):
        q = ((t * 0.9 + j / 5) % 1.0) * u
        disc(img, x0 + (x1 - x0) * q, y + 22 * math.sin(j * 2.1), 9, (255, 220, 160), 0.8 if u > 0.05 else 0)
    roll = -(px - x0) / 66 * 180 / math.pi
    wheel(img, px, y, 66, "orange", t, rot=roll)
def s_end(img, lt, t, ln, fi):
    title(img, "SOUNDS FAKE?", 96, 300, lt, 0.0, CREAM)
    t_it = wt(ln, 2) - 0.05; u = ease(seq(lt, t_it, 0.5))
    put(img, text_spr("FAKE", 52, INK if u < 0.5 else (120, 140, 128), CREAM if u < 0.5 else (60, 100, 84), "G"), 250, 590, sc=1 - 0.1 * u)
    put(img, text_spr("TRUE", 52, LEAF if u > 0.5 else (120, 140, 128), ORANGE_L if u > 0.5 else (60, 100, 84), "G"), 830, 590, sc=1 + 0.18 * math.sin(math.pi * min(1, u * 1.2)))
    toggle(img, u, t)
    title(img, "IT'S TRUE.", 110, 1040, lt, t_it + 0.2, LEAF, ORANGE_L)
    title(img, "FOLLOW FOR MORE", 70, 1250, lt, wt(ln, 4) - 0.1, CREAM)
SCN = {"hook": s_hook, "tease": s_tease, "mix": s_mix, "parents": s_parents, "genome": s_genome,
       "clone": s_clone, "payoff": s_payoff, "end": s_end}

# ---------------- music ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(107)
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def marimba(at, m_, g=0.04, dur=0.7):
    x = np.arange(int(dur * SR)) / SR; f = mf(m_)
    s = (np.sin(2 * np.pi * f * x) * np.exp(-x * 6) + 0.35 * np.sin(2 * np.pi * f * 3.98 * x) * np.exp(-x * 22)
         + 0.12 * np.sin(2 * np.pi * f * 9.9 * x) * np.exp(-x * 60))
    place(music, at, (s * np.minimum(1, x * 800)).astype(np.float32), g)
def pizz(at, m_, g=0.08, dur=0.4):
    x = np.arange(int(dur * SR)) / SR; f = mf(m_)
    place(music, at, ((np.sin(2 * np.pi * f * x) + 0.3 * np.sin(4 * np.pi * f * x)) * np.exp(-x * 9) * np.minimum(1, x * 300)).astype(np.float32), g)
def shaker(at, g=0.012):
    x = np.arange(int(0.05 * SR)) / SR; s = rngm.normal(0, 1, len(x)); s = s - np.convolve(s, np.ones(3) / 3, mode="same")
    place(music, at, (s * np.exp(-x * 70)).astype(np.float32), g)
def clap(at, g=0.03):
    x = np.arange(int(0.12 * SR)) / SR; s = rngm.normal(0, 1, len(x))
    env = np.exp(-x * 40) + 0.6 * np.exp(-np.maximum(0, x - 0.012) * 50) * (x > 0.012)
    place(music, at, (s * env).astype(np.float32), g)
def plop(at, g=0.12, f0=700, f1=220):
    x = np.arange(int(0.18 * SR)) / SR; f = f1 + (f0 - f1) * np.exp(-x * 30)
    place(music, at, (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-x * 18)).astype(np.float32), g)
def glug(at, dur=0.9, g=0.05):
    k = 0.0
    while k < dur:
        f0 = rngm.uniform(300, 600); x = np.arange(int(0.06 * SR)) / SR
        place(music, at + k, (np.sin(2 * np.pi * np.cumsum(f0 + 900 * x) / SR) * np.exp(-x * 50)).astype(np.float32), g)
        k += rngm.uniform(0.09, 0.17)
BPM = 112; Q = 60 / BPM
CH = [[43, 59, 62, 67], [40, 59, 64, 67], [36, 60, 64, 67], [38, 57, 62, 66]]   # G Em C D
MEL = [[79, 74, 76, 79, 81, 79], [76, 74, 71, 74, 76, 79], [76, 79, 81, 84, 83, 79], [78, 74, 76, 78, 81, 78]]
bar = 0
while bar * Q * 4 < total:
    c_ = bar % 4; t0 = bar * Q * 4; ch = CH[c_]
    pizz(t0, ch[0]); pizz(t0 + Q * 1.5, ch[0] + 7, 0.05); pizz(t0 + Q * 2, ch[0] + 12, 0.06); pizz(t0 + Q * 3, ch[0] + 7, 0.05)
    for b in (0.5, 1.5, 2.5, 3.5):
        for j, m_ in enumerate(ch[1:]): marimba(t0 + b * Q + j * 0.01, m_, 0.016)
    for s_ in range(8): shaker(t0 + s_ * Q / 2, 0.016 if s_ % 2 else 0.008)
    clap(t0 + Q, 0.02); clap(t0 + 3 * Q, 0.02)
    for j, beat in enumerate((0, 0.75, 1.5, 2, 2.75, 3.5)):
        marimba(t0 + beat * Q, MEL[c_][j], 0.032)
    bar += 1
hook_hit(music, 0.3); marimba(0.0, 79, 0.06); marimba(0.0, 83, 0.05)
for i, ln in enumerate(LINES):
    if i > 0: whoosh(music, ln["_s"], 0.11, 0.38)
def at(ln, w, d=0.0): return ln["_s"] + kw(ln, w) + d
hk = SC["hook"]; plop(at(hk, "anywhere"), 0.12, 400, 120)
mx = SC["mix"]; plop(at(mx, "mix", -0.1)); plop(at(mx, "mix", 0.05), 0.1, 900, 300); glug(at(mx, "two"), 1.0); plop(at(mx, "two", 0.9), 0.12, 500, 180)
pa = SC["parents"]; plop(pa["_s"], 0.1, 400, 120); plop(at(pa, "little", -0.2), 0.12, 1200, 500)
gn = SC["genome"]
for k in range(6): marimba(at(gn, "mandarin", -0.2 + k * 0.12), 86 + (0, 2, 4, 7, 9, 12)[k], 0.035)
for k in range(4): marimba(at(gn, "pomelo", -0.2 + k * 0.12), 84 + (0, 4, 7, 12)[k], 0.035)
cl = SC["clone"]; plop(at(cl, "seed", 0.5), 0.12, 300, 90); plop(at(cl, "copy", -0.3), 0.1, 600, 900)
po = SC["payoff"]; plop(at(po, "orange", -0.3)); plop(at(po, "pomelo", -0.2), 0.1, 900, 300); glug(at(po, "pomelo", 0.3), 1.0)
h0 = at(po, "hello", -0.15); plop(h0, 0.14, 800, 250)
for j, m_ in enumerate((67, 71, 74, 79, 83)): marimba(h0 + j * 0.06, m_, 0.05)
en = SC["end"]; tg = en["_s"] + wt(en, 2) - 0.05
clap(tg, 0.05); glug(tg, 0.5, 0.04)
for j, m_ in enumerate((67, 71, 74, 79, 83, 86)): marimba(tg + 0.5 + j * 0.07, m_, 0.045)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
_CW = {}
def cap_word(wd, size):
    k = (wd, size)
    if k not in _CW:
        f = font("G", size); tw = f.getlength(wd); pad = 12
        im = Image.new("L", (int(tw + 2 * pad), int(size * 1.5 + 2 * pad)), 0)
        ImageDraw.Draw(im).text((pad, pad + size * 0.75), wd, font=f, fill=255, anchor="lm")
        _CW[k] = (np.asarray(im).astype(np.float32) / 255, int(tw), pad)
    return _CW[k]
_BAND = {}
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 72
    def width(sz): return sum(cap_word(w_, sz)[1] for w_ in ws) + 36 * (len(ws) - 1)
    while width(size) > 880 and size > 44: size -= 4
    tw = width(size); bw = int(tw + 96); bh = int(size * 1.7)
    key = (bw, bh)
    if key not in _BAND:
        S = 2; im, d = canvas(bw + 40, bh + 40, S)
        d.rounded_rectangle([(20 * S, 20 * S), ((20 + bw) * S, (20 + bh) * S)], radius=int(bh * 0.5 * S), fill=CREAM + (255,), outline=INK + (255,), width=int(5 * S))
        _BAND[key] = finish(im, bw + 40, bh + 40, off=(0, 8), blur=6, dark=0.4)
    put(img, _BAND[key], W / 2, CAP_Y)
    x = (W - tw) / 2
    for i, w_ in zip(g, ws):
        m, tw_, pad = cap_word(w_, size); act = words[i][1] <= t < words[i][2]
        h, w = m.shape; xx0, yy0 = int(x - pad), int(CAP_Y - h / 2)
        if act:
            r_ = size * 0.56
            stroke(img, [(x - 10 + r_, CAP_Y), (max(x - 10 + r_, x + tw_ + 10 - r_), CAP_Y)], LEAF, 2 * r_)
        col = np.array(ORANGE_L if act else INK, np.float32)
        img[yy0:yy0 + h, xx0:xx0 + w] = img[yy0:yy0 + h, xx0:xx0 + w] * (1 - m[..., None]) + col * m[..., None]
        x += tw_ + 36

# ---------------- citrus-segment wipe ----------------
ANG = ((np.arctan2(_xx - W / 2, -(_yy - H / 2)) / (2 * np.pi)) % 1.0).astype(np.float32)
DIST = np.sqrt((_xx - W / 2) ** 2 + (_yy - H / 2) ** 2).astype(np.float32)
del _yy, _xx
TR = 0.34
def seg_wipe(old, new, u):
    e = ease(u) * 1.02
    m = np.clip((e - ANG) * 90, 0, 1)[..., None]
    edge = np.clip(1 - np.abs(e - ANG) * DIST / 9.0, 0, 1)[..., None] * (u < 0.98)
    out = old * (1 - m) + new * m
    return out * (1 - edge) + np.array(ORANGE_L, np.float32) * edge

# ---------------- frame ----------------
def scene_img(ln, lt, t, fi):
    typ = ln["scene"]["type"]; img = ground(SCENE_BG[typ], t); SCN[typ](img, lt, t, ln, fi); return img
def frame_img(t, fi):
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    img = scene_img(ln, lt, t, fi)
    if i > 0 and lt < TR:
        prev = LINES[i - 1]; old = scene_img(prev, prev["_se"] - prev["_s"] + lt, t, fi)
        img = seg_wipe(old, img, lt / TR)
    img = img * VIG
    caption(img, t)
    # juice-tube progress bar with a rolling orange wheel
    y = 1886; x0, x1 = 60, 1020; px = x0 + (x1 - x0) * min(1.0, t / total)
    stroke(img, [(x0, y), (x1, y)], INK, 16); stroke(img, [(x0, y), (x1, y)], (250, 236, 212), 9)
    stroke(img, [(x0, y), (px, y)], ORANGE, 9)
    wheel(img, px, y, 17, "orange", t, rot=-(px - x0) / 17 * 57.3)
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
