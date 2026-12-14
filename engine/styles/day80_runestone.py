"""Day 80 — RUNESTONE style (Vikings never wore horned helmets).
A row of painted Viking-age-style runestones standing in a misty Nordic meadow, seen straight on:
- grey granite slabs (feldspar/biotite speckle, large-scale mottling, sage + orange lichen near the edges,
  rounded-edge shading from the slab's distance field, soft ground shadow, grass tufts in front of the base);
- every picture and word is an INCISED groove: the carving mask is blurred into a depth field and lit from the
  upper left (shadowed top-left wall, lit bottom-right wall), then the grooves are filled with worn mineral
  paint: red ochre, bone white and soot black, as runestones were originally painted;
- each stone is framed by a carved serpent rune-band (head lower left, tail lower right) whose runes are
  Younger Futhark staves spelling 'SOUNDS FAKE IT IS TRUE'; red paint runs along the band at the start of a scene;
- motion language: chisel-cut then brush-paint reveals (paint follows carving), slow camera push on each stone,
  and a horizontal whip-pan with motion blur to the next stone in the row on every cut;
- type: Alegreya SC Black carved capitals; caption on a dark basalt plaque, bone-white small caps with the
  active word on a red-ochre paint swatch;
- ending: a carved FAKE -> TRUE slot with a painted round shield as the knob; TRUE floods red.
Music: original D-dorian lyre plucks over a low D/A drone with a frame-drum pulse; stone knock + whoosh on cuts.
Usage: python3 engine/styles/day80_runestone.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

RED = (176, 44, 34); BONE = (238, 230, 210); SOOT = (28, 26, 26); BLUE = (64, 92, 118)
BASALT = (30, 32, 34)

_F = {}
def F(name, s):
    s = max(4, int(s)); k = (name, s)
    if k not in _F: _F[k] = ImageFont.truetype(f"{FONTS}/{name}", s)
    return _F[k]
ALG = "AlegreyaSC-Black.ttf"

def fbm(h, w, seed, oct_=5, base=4, gain=0.55):
    r = np.random.default_rng(seed); acc = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    for o in range(oct_):
        gh = max(2, int(base * 2 ** o)); gw = max(2, int(base * 2 ** o * w / h))
        acc += amp * cv2.resize(r.normal(0, 1, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp; amp *= gain
    return acc / tot

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
CX = 540; A = 492
INS = 30; BW = 54                                      # serpent band inset and width
CAP_Y0, CAP_Y1 = 1560, 1702

SCY = 1600; SB = 1500; SP = 5.0
def stone_outline(seed, n=720):
    """tall irregular granite slab: superellipse with low-frequency wobble and a slight lean (bottom hidden in grass)."""
    r = np.random.default_rng(seed); ph = r.uniform(0, 6.3, 4); am = r.uniform(0.008, 0.02, 4)
    pts = []
    for k in range(n):
        th = 2 * math.pi * k / n
        c, s_ = math.cos(th), math.sin(th)
        wob = 1 + sum(am[j] * math.sin((j + 2) * th + ph[j]) for j in range(4))
        x = CX + A * math.copysign(abs(c) ** (2 / SP), c) * wob
        y = SCY + SB * math.copysign(abs(s_) ** (2 / SP), s_) * wob
        x += (SCY - y) * 0.006 * (1 if seed % 2 else -1)
        pts.append((x, y))
    return pts

_BAND = {}
def band_path(off, seed):
    """line `off` px inside the stone edge, from the lower left, over the top, to the lower right (y < 1452)."""
    key = (off, seed)
    if key in _BAND: return _BAND[key]
    p = np.array(stone_outline(seed), np.float32)
    tg = np.roll(p, -3, 0) - np.roll(p, 3, 0); tg /= np.linalg.norm(tg, axis=1, keepdims=True) + 1e-6
    nrm = np.stack([-tg[:, 1], tg[:, 0]], 1)
    c = p.mean(0)
    if np.mean(np.sum((c - p) * nrm, 1)) < 0: nrm = -nrm
    q = p + nrm * off
    n = len(q); idx = [k for k in range(n // 2, n) if q[k, 1] < 1452]   # theta in [pi, 2pi): left -> top -> right
    q = q[idx]
    q = np.stack([np.convolve(np.pad(q[:, i], 6, mode="edge"), np.ones(13) / 13, mode="valid") for i in range(2)], 1)
    _BAND[key] = q.astype(np.float32); return _BAND[key]

_DEN = {}
def span(y, seed):
    if seed not in _DEN: _DEN[seed] = resample(band_path(INS + BW, seed), 1.5)[0]
    q = _DEN[seed]; xs = q[np.abs(q[:, 1] - y) < 2.5, 0]
    if len(xs) < 2: return 240.0, 840.0
    return float(xs.min()), float(xs.max())
def avail(y, seed, margin=22):
    a, b = span(y, seed); return b - a - 2 * margin
def midx(y, seed):
    a, b = span(y, seed); return (a + b) / 2

def resample(p, step):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    s = np.arange(0, d[-1], step)
    return np.stack([np.interp(s, d, p[:, 0]), np.interp(s, d, p[:, 1])], 1), d[-1]

# ---------- static background (sky, hills, mist, meadow) ----------
def make_bg():
    img = np.zeros((H, W, 3), np.float32)
    g = np.clip(YY / 1500, 0, 1)[..., None]
    img[:] = np.array((214, 220, 218)) * (1 - g) + np.array((168, 180, 176)) * g
    img += fbm(H, W, 3, 4, 2)[..., None] * 6
    x = np.arange(W)
    for k, (yb, col, amp, sd) in enumerate([(980, (128, 142, 146), 120, 5), (1180, (92, 108, 104), 90, 6)]):
        rr = np.random.default_rng(sd); ridge = np.zeros(W)
        for o in range(5):
            ridge += amp / (o + 1) * np.sin(x / W * math.pi * (1.3 + o * 1.7) + rr.uniform(0, 6))
        m = (YY > (yb - ridge)[None, :]).astype(np.float32)
        m = cv2.GaussianBlur(m, (0, 0), 1.2)[..., None]
        img = img * (1 - m) + np.array(col, np.float32) * m
        fog = np.exp(-np.clip(YY - (yb - ridge)[None, :], 0, None) / 140)[..., None] * 0.35
        img = img * (1 - fog * m) + np.array((206, 212, 210)) * fog * m
    # meadow
    gm = np.clip((YY - 1390) / 40, 0, 1)[..., None]
    streak = cv2.resize(np.random.default_rng(8).normal(0, 1, (240, W // 3)).astype(np.float32), (W, H)) * 0.6 \
        + fbm(H, W, 9, 5, 3) * 0.8
    grass = np.array((86, 98, 62), np.float32) * (1 + 0.16 * streak[..., None])
    grass *= (0.9 + 0.25 * np.clip((YY - 1400) / 500, 0, 1))[..., None] ** -1
    img = img * (1 - gm) + grass * gm
    return img

BG = make_bg()
NOISE_FINE = np.random.default_rng(21).random((H, W)).astype(np.float32)
WEAR = np.clip((fbm(H, W, 31, 4, 40) + 1.0) * 2.5, 0, 1) * np.clip((cv2.GaussianBlur(NOISE_FINE, (0, 0), 0.8) - 0.12) * 5, 0, 1)

def make_stone(seed):
    pts = stone_outline(seed)
    m = Image.new("L", (W, H), 0); ImageDraw.Draw(m).polygon(pts, fill=255)
    M = cv2.GaussianBlur(np.asarray(m).astype(np.float32) / 255, (0, 0), 1.0)
    M *= np.clip((1585 - YY) / 4, 0, 1)                 # base sinks into the meadow
    d = cv2.distanceTransform((M > 0.5).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    rim = np.clip(d / 70, 0, 1) ** 0.6
    hb = cv2.GaussianBlur(M, (0, 0), 26)
    gx = cv2.Sobel(hb, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(hb, cv2.CV_32F, 0, 1, ksize=3)
    lit = 1 + 9 * (gx * 0.55 + gy * 0.65)       # edge facing up-left brighter
    mott = fbm(H, W, seed, 6, 3)
    base = np.array((134, 134, 130), np.float32) * (1 + 0.10 * mott[..., None])
    r = np.random.default_rng(seed + 1)
    sp = cv2.GaussianBlur(r.random((H, W)).astype(np.float32), (0, 0), 1.3)
    dark = np.clip((0.37 - sp) * 40, 0, 1); light = np.clip((sp - 0.62) * 30, 0, 1)
    sp2 = r.random((H, W)).astype(np.float32)
    base = base * (1 - 0.45 * dark[..., None] - 0.5 * light[..., None]) + np.array((205, 196, 186)) * 0.5 * light[..., None]
    base *= (1 + 0.10 * (sp2[..., None] - 0.5))
    base *= (0.62 + 0.38 * rim)[..., None] * np.clip(lit, 0.7, 1.25)[..., None]
    # lichen near the edges
    edge = np.clip(1 - d / 160, 0, 1)
    l1 = np.clip((fbm(H, W, seed + 5, 6, 14) - 0.95 + 0.55 * edge) * 5, 0, 1) * (M > 0.5) * 0.75
    l2 = np.clip((fbm(H, W, seed + 7, 6, 18) - 1.05 + 0.4 * edge) * 8, 0, 1) * (M > 0.5) * 0.8
    lt_ = (0.75 + 0.5 * sp2)[..., None]
    base = base * (1 - 0.8 * l1[..., None]) + np.array((168, 176, 140)) * lt_ * 0.8 * l1[..., None]
    base = base * (1 - 0.85 * l2[..., None]) + np.array((200, 132, 58)) * lt_ * 0.85 * l2[..., None]
    img = BG.copy()
    # ground shadow to the lower right
    sh = cv2.GaussianBlur(np.roll(np.roll(M, 26, 1), 0, 0), (0, 0), 24) * np.clip((YY - 1380) / 80, 0, 1)
    img *= (1 - 0.45 * sh)[..., None]
    img = img * (1 - M[..., None]) + base * M[..., None]
    # grass tufts in front of the base
    tm = Image.new("L", (W, H), 0); td = ImageDraw.Draw(tm)
    for k in range(700):
        x = r.uniform(0, W); y = r.uniform(1475, 1600); hgt = r.uniform(20, 70); lean = r.normal(0, 14)
        td.line((x, y, x + lean, y - hgt), fill=int(r.uniform(140, 255)), width=int(r.uniform(2, 5)))
    tmA = np.asarray(tm).astype(np.float32)[..., None] / 255
    tcol = np.array((78, 92, 54), np.float32) * (0.8 + 0.5 * sp2[..., None])
    img = img * (1 - tmA * 0.9) + tcol * tmA * 0.9
    lum = (base.mean(2) / 134).astype(np.float32)
    return img.astype(np.float32), M, lum

# ---------- runes (Younger Futhark staves, unit box: y 0..1 top->bottom, staff at x 0) ----------
ST = [(0, 0), (0, 1)]
RUNES = {
    "f": [ST, [(0, .3), (.42, .05)], [(0, .55), (.42, .3)]],
    "u": [ST, [(0, 0), (.42, .35)], [(.42, .35), (.42, 1)]],
    "a": [ST, [(-.32, .3), (.32, .62)]],
    "r": [ST, [(0, 0), (.38, .22), (0, .46), (.38, 1)]],
    "k": [ST, [(0, .36), (.38, .06)]],
    "n": [ST, [(-.28, .36), (.28, .62)]],
    "i": [ST],
    "s": [[(0, 0), (0, .45), (.38, .55), (.38, 1)]],
    "t": [ST, [(0, 0), (-.32, .32)], [(0, 0), (.32, .32)]],
    "R": [ST, [(0, .64), (-.32, .96)], [(0, .64), (.32, .96)]],
}
RUNE_TEXT = "sunts:faki:it:is:tru:"

CUR = {"seed": 100}
def runes_on_band(P, prog, cv=1.0):
    mid, L = resample(band_path(INS + BW / 2, CUR["seed"]), 2.0)
    step = 52; j0 = 150; n = int((L - 2 * j0) / step) + 1
    seqs = (RUNE_TEXT * 6)[:n]
    def fn(d):
        for j, ch in enumerate(seqs):
            frac = j / max(1, n - 1)
            if frac > prog: break
            si = int((j0 + j * step) / 2.0)
            if si + 3 >= len(mid): break
            p = mid[si]; q = mid[si + 3]
            tx, ty = q - p; nn = math.hypot(tx, ty) + 1e-6; tx, ty = tx / nn, ty / nn
            nx, ny = ty, -tx                     # 'up' of the rune points toward the stone edge
            if ch == ":":
                for o in (-8, 8):
                    c = p + np.array((tx, ty)) * 0 + np.array((nx, ny)) * o
                    d.ellipse((c[0] - 4.5, c[1] - 4.5, c[0] + 4.5, c[1] + 4.5), fill=255)
                continue
            hgt = 36
            for sg in RUNES[ch]:
                pts = [tuple(p + np.array((nx, ny)) * (hgt * (0.5 - yy)) + np.array((tx, ty)) * (hgt * xx)) for xx, yy in sg]
                d.line(pts, fill=255, width=6, joint="curve")
    P.elem(fn, SOOT, cv=cv, pv=1.0, depth=0.9)

def serpent_band(P, prog=1.0, cv=1.0):
    """carved two-line ribbon, red paint running along it (prog), serpent head lower left, tail lower right, runes inside."""
    sd = CUR["seed"]
    outer = band_path(INS, sd); inner = band_path(INS + BW, sd)
    k = max(2, int(len(outer) * prog))
    if prog > 0:
        rib = np.concatenate([outer[:k], inner[:k][::-1]])
        P.elem(lambda d: d.polygon([tuple(p) for p in rib], fill=255), RED, cv=0.0, pv=1.0, depth=0.0)
    full = np.concatenate([outer, inner[::-1]])
    P.elem(lambda d: d.polygon([tuple(p) for p in full], fill=255), RED, cv=cv, pv=0.0, depth=0.30)
    def lines(d):
        d.line([tuple(p) for p in outer], fill=255, width=8, joint="curve")
        d.line([tuple(p) for p in inner], fill=255, width=8, joint="curve")
    P.elem(lines, SOOT, cv=cv, pv=1.0, depth=1.0)
    def end_shape(o, i, tip_dir, kind):
        a = np.array(o); b = np.array(i); m = (a + b) / 2; td = np.array(tip_dir); td /= np.linalg.norm(td)
        side = (a - b) / 2
        if kind == "head":
            poly = [a + side * 0.15, a + side * 0.05 + td * 40, m + td * 84, b - side * 0.05 + td * 40, b - side * 0.15]
            eye = m + td * 34
        else:
            poly = [a, m + td * 46 + side * 0.2, m + td * 80 - side * 1.0, m + td * 44 - side * 0.3, b]
            eye = None
        return [tuple(v) for v in poly], eye
    for idx, kind, sgn in ((0, "head", -1), (-1, "tail", 1)):
        o, i = outer[idx], inner[idx]
        nb = outer[idx + (3 if idx == 0 else -4)]
        tip = np.array(o) - np.array(nb)
        poly, eye = end_shape(o, i, tip, kind)
        P.elem(lambda d, poly=poly: d.polygon(poly, fill=255), RED, cv, 1.0 if prog >= 1 or kind == "head" else 0.0, 0.45)
        def ol(d, poly=poly, eye=eye):
            d.line(poly, fill=255, width=8, joint="curve")
            if eye is not None: d.ellipse((eye[0] - 9, eye[1] - 9, eye[0] + 9, eye[1] + 9), fill=255)
        P.elem(ol, SOOT, cv, 1.0, 1.0)
    runes_on_band(P, prog, cv)

# ---------- plate: carving depth + paint ----------
class Plate:
    def __init__(self):
        self.cut = np.zeros((H, W), np.float32)
        self.pc = np.zeros((H, W, 3), np.float32); self.pa = np.zeros((H, W), np.float32)
    def elem(self, fn, color, cv=1.0, pv=1.0, depth=1.0, wipe=("x", None), alpha=1.0):
        if cv <= 0 and pv <= 0: return
        m = Image.new("L", (W, H), 0); fn(ImageDraw.Draw(m))
        bb = m.getbbox()
        if bb is None: return
        x0, y0, x1, y1 = bb
        a = np.asarray(m.crop(bb)).astype(np.float32) / 255
        kind = wipe[0]
        def rev(v):
            if v >= 1: return np.ones_like(a)
            if v <= 0: return np.zeros_like(a)
            ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            jit = (NOISE_FINE[y0:y1, x0:x1] - 0.5) * 0.06
            if kind == "x": u = (xs - x0) / max(1, x1 - x0)
            elif kind == "y": u = 1 - (ys - y0) / max(1, y1 - y0)
            elif kind == "r":
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                u = (np.arctan2(xs - cx, -(ys - cy)) / (2 * math.pi)) % 1.0
            else: u = np.zeros_like(a)
            return np.clip((v - u - jit) * 14 + 0.5, 0, 1)
        if cv > 0:
            c = self.cut[y0:y1, x0:x1]; np.maximum(c, a * depth * rev(cv), out=c)
        if pv > 0:
            pa = a * rev(wipe[1] if wipe[1] is not None else pv) * alpha
            reg = self.pc[y0:y1, x0:x1]; ar = self.pa[y0:y1, x0:x1]
            reg[:] = reg * (1 - pa[..., None]) + np.array(color, np.float32) * pa[..., None]
            np.maximum(ar, pa, out=ar)
    def text(self, s, x, y, size, color, cv=1.0, pv=1.0, depth=0.85, wipe="x", font=ALG, anchor="mm", maxw=None):
        mw = min(maxw or 9999, avail(y, CUR["seed"]))
        if x == CX and anchor == "mm": x = midx(y, CUR["seed"])
        while F(font, size).getlength(s) > mw and size > 30: size -= 2
        f = F(font, size)
        self.elem(lambda d: d.text((x, y), s, font=f, fill=255, anchor=anchor), color, cv, pv, depth, (wipe, None))
        return size

def comp(stone, P, push=0.0):
    img0, M, lum = stone
    cut = P.cut * M
    dep = cv2.GaussianBlur(cut, (0, 0), 2.4)
    gx = cv2.Sobel(dep, cv2.CV_32F, 1, 0, ksize=3) / 8; gy = cv2.Sobel(dep, cv2.CV_32F, 0, 1, ksize=3) / 8
    sh = 1 - 0.50 * dep + 5.0 * (-0.55 * gx - 0.65 * gy)
    sh = np.clip(sh, 0.25, 1.45)
    img = img0 * sh[..., None]
    pa = P.pa * M * (0.55 + 0.45 * WEAR)
    pcol = P.pc * (0.80 + 0.22 * lum[..., None]) * np.clip(0.75 + 0.3 * sh, 0.6, 1.15)[..., None]
    img = img * (1 - pa[..., None]) + pcol * pa[..., None]
    if push > 0:
        s = 1 + push
        Mx = np.float32([[s, 0, CX * (1 - s)], [0, s, 900 * (1 - s)]])
        img = cv2.warpAffine(img, Mx, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return img

# ---------- motifs ----------
def qbez(p0, c, p1, n=24):
    t = np.linspace(0, 1, n)[:, None]; p0, c, p1 = map(np.array, (p0, c, p1))
    return [tuple(v) for v in (1 - t) ** 2 * p0 + 2 * (1 - t) * t * c + t ** 2 * p1]

def dome_pts(cx, cy, rx, ry, n=48):
    return [(cx + rx * math.cos(a), cy - ry * math.sin(a)) for a in np.linspace(math.pi, 0, n)]

def horn_pts(cx, cy, s, side):
    sx = side
    outer = qbez((cx + sx * 128 * s, cy - 8 * s), (cx + sx * 330 * s, cy - 10 * s), (cx + sx * 300 * s, cy - 300 * s))
    inner = qbez((cx + sx * 300 * s, cy - 300 * s), (cx + sx * 250 * s, cy - 120 * s), (cx + sx * 112 * s, cy - 92 * s))
    return outer + inner

def horned_helmet(P, cx, cy, s, cv=1.0, pv=1.0, horns_pv=None, lw=10, wipe="y"):
    hp = pv if horns_pv is None else horns_pv
    dome = dome_pts(cx, cy, 150 * s, 160 * s)
    brim = (cx - 162 * s, cy - 6 * s, cx + 162 * s, cy + 44 * s)
    for side in (-1, 1):
        hpnts = horn_pts(cx, cy, s, side)
        P.elem(lambda d, h=hpnts: d.polygon(h, fill=255), RED, cv, hp, 0.45, (wipe, None))
        P.elem(lambda d, h=hpnts: d.line(h + [h[0]], fill=255, width=lw, joint="curve"), SOOT, cv, 1.0, 1.0)
    P.elem(lambda d: d.polygon(dome, fill=255), BONE, cv, pv, 0.45, (wipe, None))
    P.elem(lambda d: d.rectangle(brim, fill=255), SOOT, cv, pv, 0.45, (wipe, None))
    def ol(d):
        d.line(dome + [dome[0]], fill=255, width=lw, joint="curve")
        d.rectangle(brim, outline=255, width=lw)
        for k in range(7):
            x = cx - 120 * s + k * 40 * s; d.ellipse((x - 6 * s, cy + 13 * s, x + 6 * s, cy + 25 * s), fill=255)
        d.line([(cx, cy - 160 * s), (cx, cy - 6 * s)], fill=255, width=lw)
    P.elem(ol, SOOT, cv, 1.0, 1.0)

def real_helmet(P, cx, cy, s, cv=1.0, pv=1.0, lw=11, guard_pv=None, wipe="y"):
    gp = pv if guard_pv is None else guard_pv
    dome = dome_pts(cx, cy, 150 * s, 200 * s)
    P.elem(lambda d: d.polygon(dome, fill=255), BONE, cv, pv, 0.45, (wipe, None))
    def bands(d):
        d.polygon([(cx - 14 * s, cy - 198 * s), (cx + 14 * s, cy - 198 * s), (cx + 20 * s, cy), (cx - 20 * s, cy)], fill=255)
        d.rectangle((cx - 156 * s, cy - 8 * s, cx + 156 * s, cy + 28 * s), fill=255)
        d.polygon([(cx - 10 * s, cy - 196 * s), (cx, cy - 236 * s), (cx + 10 * s, cy - 196 * s)], fill=255)
        d.polygon([(cx - 150 * s, cy - 60 * s), (cx + 150 * s, cy - 60 * s), (cx + 152 * s, cy - 36 * s), (cx - 152 * s, cy - 36 * s)], fill=255)   # small spike
    P.elem(bands, SOOT, cv, pv, 0.5, (wipe, None))
    def guard(d):
        for sx in (-1, 1):
            ex = cx + sx * 62 * s
            d.rounded_rectangle((ex - 56 * s, cy + 22 * s, ex + 56 * s, cy + 110 * s), radius=int(40 * s), outline=255, width=int(20 * s))
        d.rectangle((cx - 13 * s, cy + 22 * s, cx + 13 * s, cy + 170 * s), fill=255)
    P.elem(guard, RED, cv, gp, 0.6, (wipe, None))
    def ol(d):
        d.line(dome + [dome[0]], fill=255, width=lw, joint="curve")
        for k in range(9):
            x = cx - 136 * s + k * 34 * s
            if abs(x - cx) > 25 * s: d.ellipse((x - 6 * s, cy + 5 * s, x + 6 * s, cy + 17 * s), fill=255)
    P.elem(ol, SOOT, cv, 1.0, 1.0)

def shield(P, cx, cy, r, cv=1.0, pv=1.0, rot=0.0):
    for k in range(4):
        a0 = rot + k * 90
        P.elem(lambda d, a0=a0: d.pieslice((cx - r, cy - r, cx + r, cy + r), a0, a0 + 90, fill=255),
               RED if k % 2 == 0 else BONE, cv, pv, 0.4)
    def ol(d):
        d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=255, width=9)
        d.ellipse((cx - r * 0.28, cy - r * 0.28, cx + r * 0.28, cy + r * 0.28), fill=255)
    P.elem(ol, SOOT, cv, 1.0, 1.0)

def seq(lt, t0, dur=0.5): return float(np.clip((lt - t0) / dur, 0, 1))

# ---------- scenes ----------
HOOK_SZ = {}
def sc_hook(P, ln, lt, dur, t, static=False):
    serpent_band(P)
    sz = 0
    for i, w in enumerate(["VIKINGS", "NEVER WORE", "HORNS."]):
        HOOK_SZ[i] = P.text(w, CX, 360 + i * 140, 124, RED if i == 2 else BONE, maxw=760)
    horned_helmet(P, CX, 1130, 1.05)
    def x(d):
        d.line([(CX - 250, 790), (CX + 250, 1250)], fill=255, width=44)
        d.line([(CX + 250, 790), (CX - 250, 1250)], fill=255, width=44)
    P.elem(x, SOOT, 1.0, 1.0, 0.9)

def sc_tease(P, ln, lt, dur, t):
    serpent_band(P, prog=seq(lt, 0, 1.0))
    P.text("SO WHO GAVE", CX, 330, 116, BONE, cv=seq(lt, 0.0, 0.35), pv=seq(lt, 0.15, 0.4), maxw=740)
    P.text("THEM HORNS?", CX, 470, 116, RED, cv=seq(lt, 0.3, 0.35), pv=seq(lt, 0.45, 0.4), maxw=740)
    bob = math.sin(lt * 3.2) * 14
    for side in (-1, 1):
        hp = horn_pts(CX + side * 40, 1080 + bob * side, 1.15, side)
        P.elem(lambda d, h=hp: d.polygon(h, fill=255), RED, seq(lt, 0.5, 0.4), seq(lt, 0.7, 0.5), 0.45, ("y", None))
        P.elem(lambda d, h=hp: d.line(h + [h[0]], fill=255, width=10, joint="curve"), SOOT, seq(lt, 0.5, 0.4), 1.0, 1.0)
    P.text("?", CX, 1030, 420, BONE, cv=seq(lt, 0.9, 0.4), pv=seq(lt, 1.1, 0.5), wipe="y", depth=0.6)
    def qo(d): d.text((CX, 1030), "?", font=F(ALG, 420), fill=0, anchor="mm", stroke_width=9, stroke_fill=255)
    P.elem(qo, SOOT, seq(lt, 0.9, 0.4), 1.0, 1.0)

def sc_zero(P, ln, lt, dur, t):
    serpent_band(P, prog=seq(lt, 0, 1.0))
    P.text("HORNED HELMETS", CX, 320, 96, BONE, cv=seq(lt, 0, 0.3), pv=seq(lt, 0.1, 0.4), maxw=740)
    P.text("FROM THE VIKING AGE", CX, 430, 66, BONE, cv=seq(lt, 0.2, 0.3), pv=seq(lt, 0.3, 0.4), maxw=720)
    P.text("EVER FOUND:", CX, 520, 66, BONE, cv=seq(lt, 0.35, 0.3), pv=seq(lt, 0.45, 0.4), maxw=720)
    # big zero painted round like a brush stroke
    zb = (CX - 160, 650, CX + 160, 1150)
    P.elem(lambda d: d.ellipse(zb, outline=255, width=84), RED, seq(lt, 0.5, 0.5), 1.0, 0.7, ("r", seq(lt, 0.7, 0.9)))
    def zo(d):
        d.ellipse(zb, outline=255, width=9)
        d.ellipse((zb[0] + 84, zb[1] + 84, zb[2] - 84, zb[3] - 84), outline=255, width=9)
    P.elem(zo, SOOT, seq(lt, 0.5, 0.5), 1.0, 1.0)
    k = seq(lt, 1.6, 0.4)
    if k > 0: P.text("NOT ONE.", CX, 1300, 120, BONE, cv=k, pv=seq(lt, 1.8, 0.4), maxw=740)

def sc_found(P, ln, lt, dur, t):
    serpent_band(P, prog=seq(lt, 0, 1.0))
    P.text("THE ONLY COMPLETE", CX, 300, 74, BONE, cv=seq(lt, 0, 0.3), pv=seq(lt, 0.1, 0.4), maxw=720)
    P.text("VIKING HELMET", CX, 400, 112, BONE, cv=seq(lt, 0.15, 0.3), pv=seq(lt, 0.25, 0.4), maxw=740)
    # earth strata, helmet rises out of them
    rise = eout(seq(lt, 0.3, 1.3))
    hy = 1010 - 230 * rise
    def strata(d):
        for k in range(4):
            y = 900 + k * 34
            pts = [(x, y + 7 * math.sin(x / 47 + k * 1.7)) for x in range(180, 901, 12)]
            d.line(pts, fill=255, width=7)
    P.elem(strata, SOOT, 1.0, 1.0, 0.9)
    tmp = Plate()
    real_helmet(tmp, CX, hy, 0.95, lw=10)
    keep = (YY < 880).astype(np.float32)
    P.cut = np.maximum(P.cut, tmp.cut * keep)
    a = tmp.pa * keep
    P.pc = P.pc * (1 - a[..., None]) + tmp.pc * a[..., None]; P.pa = np.maximum(P.pa, a)
    P.text("NORWAY", CX, 1110, 92, BONE, cv=seq(lt, 1.2, 0.3), pv=seq(lt, 1.3, 0.4), maxw=740)
    P.text("1943", CX, 1265, 190, RED, cv=seq(lt, 1.5, 0.5), pv=seq(lt, 1.7, 0.6), maxw=740)
    P.text("GJERMUNDBU FARM", CX, 1395, 46, SOOT, cv=seq(lt, 2.0, 0.4), pv=1.0, maxw=600)

def sc_real(P, ln, lt, dur, t):
    serpent_band(P, prog=seq(lt, 0, 1.0))
    P.text("THE REAL THING", CX, 300, 100, BONE, cv=seq(lt, 0, 0.3), pv=seq(lt, 0.1, 0.4), maxw=740)
    real_helmet(P, CX, 800, 1.45, cv=seq(lt, 0.0, 0.6), pv=seq(lt, 0.2, 0.7), guard_pv=seq(lt, 1.3, 0.5))
    def callout(lbl, x0, y0, x1, y1, tx, ty, t0, anchor):
        k = seq(lt, t0, 0.35)
        if k <= 0: return
        P.elem(lambda d: d.line([(x0, y0), (x0 + (x1 - x0) * k, y0 + (y1 - y0) * k)], fill=255, width=8), RED, 1.0, 1.0, 0.8)
        P.elem(lambda d: d.ellipse((x0 - 13, y0 - 13, x0 + 13, y0 + 13), fill=255), RED, 1.0, 1.0, 0.8)
        P.text(lbl, tx, ty, 60, SOOT, cv=k, pv=1.0, anchor=anchor)
    callout("IRON CAP", CX - 150, 640, CX - 230, 470, CX - 330, 440, 0.6, "lm")
    callout("EYE GUARD", CX + 90, 920, CX + 230, 1080, CX + 340, 1110, 1.3, "rm")
    k = seq(lt, 2.4, 0.35)
    if k > 0:
        s = 1 + 0.6 * (1 - back(k))
        def ring(d): d.rounded_rectangle((CX - 300 * s, 1230 - 85 * s, CX + 300 * s, 1230 + 85 * s), radius=int(30 * s), outline=255, width=14)
        P.elem(ring, RED, 1.0, 1.0, 0.9)
        P.text("NO HORNS", CX, 1232, int(118 * s), RED, cv=1.0, pv=1.0, maxw=560 * s)

def sc_opera(P, ln, lt, dur, t):
    serpent_band(P, prog=seq(lt, 0, 1.0))
    P.text("AN OPERA!", CX, 300, 124, RED, cv=seq(lt, 0, 0.3), pv=seq(lt, 0.1, 0.35), maxw=740)
    ax0, ax1, ay0, ay1 = 200, 880, 420, 1150
    def arch(d):
        d.line([(ax0, ay1), (ax0, ay0 + 120)], fill=255, width=14)
        d.line([(ax1, ay1), (ax1, ay0 + 120)], fill=255, width=14)
        d.arc((ax0, ay0, ax1, ay0 + 240), 180, 360, fill=255, width=14)
        d.line([(ax0 - 20, ay1), (ax1 + 20, ay1)], fill=255, width=14)
    P.elem(arch, SOOT, 1.0, 1.0, 1.0)
    # spotlight
    sp = seq(lt, 0.9, 0.5)
    if sp > 0:
        P.elem(lambda d: d.polygon([(CX - 30, ay0 + 130), (CX + 30, ay0 + 130), (CX + 200, ay1 - 6), (CX - 200, ay1 - 6)], fill=255),
               BONE, 0.0, 1.0, 0.0, alpha=0.45 * sp)
    horned_helmet(P, CX, 1010, 0.62, cv=seq(lt, 0.5, 0.3), pv=seq(lt, 0.6, 0.4), lw=8)
    P.elem(lambda d: d.rectangle((CX - 30, 1045, CX + 30, ay1), fill=255), SOOT, seq(lt, 0.5, 0.3), 1.0, 0.6)
    # curtains open
    op = ease(seq(lt, 0.2, 1.0))
    cw = 340 - 250 * op
    for side in (-1, 1):
        xe = ax0 + 8 + cw if side < 0 else ax1 - 8 - cw
        xo = ax0 + 8 if side < 0 else ax1 - 8
        poly = [(xo, ay0 + 110), (xe, ay0 + 110), (xe + side * -10, ay1 - 140), (xe - side * 40, ay1 - 8), (xo, ay1 - 8)]
        if side > 0: poly = [(xo, ay0 + 110), (xe, ay0 + 110), (xe + 10, ay1 - 140), (xe + 40, ay1 - 8), (xo, ay1 - 8)]
        P.elem(lambda d, p=poly: d.polygon(p, fill=255), RED, 1.0, 1.0, 0.45)
        def folds(d, xo=xo, xe=xe):
            for k in range(1, 4):
                x = xo + (xe - xo) * k / 4
                d.line([(x, ay0 + 120), (x + (xe - xo) * 0.05, ay1 - 20)], fill=255, width=6)
        P.elem(folds, SOOT, 1.0, 1.0, 0.8)
    P.elem(lambda d: d.rectangle((ax0 + 8, ay0 + 96, ax1 - 8, ay0 + 130), fill=255), RED, 1.0, 1.0, 0.5)
    P.text("1876", CX, 1268, 150, RED, cv=seq(lt, 1.5, 0.4), pv=seq(lt, 1.6, 0.5), maxw=740)
    P.text("COSTUMES FOR WAGNER'S RING", CX, 1385, 44, SOOT, cv=seq(lt, 2.0, 0.4), pv=1.0, maxw=680)

def sc_end(P, ln, lt, dur, t):
    serpent_band(P)
    P.text("SOUNDS FAKE?", CX, 330, 112, BONE, maxw=740)
    ca = ln["scene"].get("click_at", 0.45)
    on = ease(seq(lt, ca, 0.3))
    x0, x1, y = 300, 780, 860
    P.elem(lambda d: d.rounded_rectangle((x0, y - 46, x1, y + 46), radius=46, fill=255), SOOT, 1.0, 1.0, 0.75)
    if on > 0:
        P.elem(lambda d: d.rounded_rectangle((x0 + 6, y - 40, x0 + 6 + (x1 - x0 - 12) * on, y + 40), radius=40, fill=255), RED, 0.0, 1.0, 0.0)
    P.text("FAKE", x0 + 70, y - 110, 72, BONE if on < 0.5 else SOOT)
    if on > 0.5:
        P.elem(lambda d: d.line([(x0 - 10, y - 104), (x0 + 150, y - 118)], fill=255, width=10), RED, 1.0, 1.0, 0.8)
    P.text("TRUE", x1 - 70, y - 110, 72, RED if on > 0.5 else BONE)
    shield(P, x0 + 70 + (x1 - x0 - 140) * on, y, 78, rot=on * 180)
    if on > 0.5:
        k = back(seq(lt, ca + 0.15, 0.4))
        P.text("IT'S TRUE.", CX, 1090, int(150 * max(0.2, k)), RED, maxw=740)
        if lt > ca + 0.4: P.text("FOLLOW FOR MORE", CX, 1290, 72, BONE, maxw=720)

SCENES = {"hook": sc_hook, "tease": sc_tease, "zero": sc_zero, "found": sc_found, "real": sc_real,
          "opera": sc_opera, "end": sc_end}

STONES = [make_stone(100 + i * 7) for i in range(len(spec["lines"]))]

# ---------- narration + music ----------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32)
D3 = 146.83
def nt(semi): return D3 * 2 ** (semi / 12)
_LC = {}
def lyre(semi, dur=1.6):
    if semi not in _LC:
        tt = np.arange(int(dur * SR)) / SR; f = nt(semi)
        sig = sum(np.sin(2 * np.pi * f * h * tt + h) / h ** 1.2 * np.exp(-tt * (2.5 + h * 1.4)) for h in (1, 2, 3, 4, 5))
        _LC[semi] = (sig * np.clip(tt / 0.003, 0, 1)).astype(np.float32)
    return _LC[semi]
tt = np.arange(n) / SR
music += (0.10 * np.sin(2 * np.pi * nt(-12) * tt) + 0.06 * np.sin(2 * np.pi * nt(-5) * tt)
          + 0.03 * np.sin(2 * np.pi * nt(0) * tt)) * (0.8 + 0.2 * np.sin(2 * np.pi * 0.23 * tt))
BPM = 88; BEAT = 60 / BPM
MEL = [0, 3, 5, 7, 5, 3, 2, 0, 3, 7, 10, 9, 7, 5, 3, 2]       # D dorian
def drum(at, g):
    x = np.arange(int(0.5 * SR)) / SR
    s = np.sin(2 * np.pi * (55 + 50 * np.exp(-x * 30)) * x) * np.exp(-x * 9)
    s += np.random.default_rng(int(at * 100)).normal(0, 1, len(x)) * np.exp(-x * 60) * 0.15
    place(music, at, s.astype(np.float32), g)
k = 0
while k * BEAT < total:
    t0 = k * BEAT
    if k % 4 == 0: drum(t0, 0.40)
    elif k % 4 == 2: drum(t0, 0.22)
    if k % 2 == 0 or k % 8 == 7: place(music, t0, lyre(MEL[(k // 1) % 16]), 0.10)
    if k % 8 == 0: place(music, t0, lyre(MEL[(k // 8) % 4 * 2] - 12, 2.4), 0.08)
    k += 1
def knock(at, gain=0.22):
    x = np.arange(int(0.25 * SR)) / SR
    s = np.sin(2 * np.pi * 180 * x) * np.exp(-x * 40) + np.random.default_rng(int(at * 37)).normal(0, 1, len(x)) * np.exp(-x * 90) * 0.3
    place(music, at, s.astype(np.float32), gain)
hook_hit(music, 0.35)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]
    if i > 0:
        whoosh(music, s0 - 0.08, 0.13, 0.4); knock(s0 + 0.12, 0.2)
    if ln["scene"]["type"] == "end":
        c = s0 + ln["scene"].get("click_at", 0.45)
        knock(c, 0.3)
        for j, sm in enumerate((12, 15, 19, 24)): place(music, c + 0.1 + j * 0.08, lyre(sm), 0.16)
write_audio(voice, music, work + "_audio.wav", music_gain=0.5, duck=0.45)

# ---------- compositing ----------
groups = caption_groups(words, 3)
def make_plaque():
    m = Image.new("L", (W, H), 0); d = ImageDraw.Draw(m)
    r = np.random.default_rng(4)
    pts = [(36 + r.normal(0, 2), CAP_Y0 + r.normal(0, 2))] + [(x, CAP_Y0 + r.normal(0, 2.5)) for x in range(80, 1010, 60)] \
        + [(1044 + r.normal(0, 2), CAP_Y0), (1046, CAP_Y1)] + [(x, CAP_Y1 + r.normal(0, 2.5)) for x in range(1000, 60, -60)] + [(34, CAP_Y1)]
    d.polygon(pts, fill=255)
    A_ = cv2.GaussianBlur(np.asarray(m).astype(np.float32) / 255, (0, 0), 1.0)
    tex = np.array(BASALT, np.float32) * (1 + 0.18 * fbm(H, W, 77, 5, 8)[..., None]) * (1 + 0.12 * (NOISE_FINE[..., None] - 0.5))
    sh = cv2.GaussianBlur(np.roll(A_, 10, 0), (0, 0), 10)
    return A_, tex, sh
PLA, PLT, PLS = make_plaque()
CF = F(ALG, 80)

def caption(img, t):
    y0, y1 = CAP_Y0 - 30, CAP_Y1 + 40
    reg = img[y0:y1]
    reg *= (1 - 0.45 * PLS[y0:y1])[..., None]
    a = PLA[y0:y1, :, None]; reg[:] = reg * (1 - a) + PLT[y0:y1] * a
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return img
    ws = [words[i][0] for i in g]; size = 80
    while sum(F(ALG, size).getlength(w) for w in ws) + 26 * (len(ws) - 1) > 900 and size > 50: size -= 4
    f = F(ALG, size); wl = [f.getlength(w) for w in ws]
    im = Image.new("L", (W, y1 - y0), 0); hi = Image.new("L", im.size, 0)
    d = ImageDraw.Draw(im); dh = ImageDraw.Draw(hi)
    x = (W - sum(wl) - 26 * (len(ws) - 1)) / 2; cy = (CAP_Y0 + CAP_Y1) / 2 - y0
    for i, w, ww in zip(g, ws, wl):
        if words[i][1] <= t < words[i][2]:
            dh.rounded_rectangle((x - 14, cy - size * 0.62, x + ww + 14, cy + size * 0.58), radius=10, fill=255)
        d.text((x, cy), w, font=f, fill=255, anchor="lm")
        x += ww + 26
    hb = np.asarray(hi).astype(np.float32)[..., None] / 255 * (0.7 + 0.3 * WEAR[y0:y1, :, None])
    reg[:] = reg * (1 - hb) + np.array(RED, np.float32) * 1.1 * hb
    ta = np.asarray(im).astype(np.float32)[..., None] / 255
    reg[:] = reg * (1 - ta) + np.array((246, 240, 226), np.float32) * ta
    return img

def scene_img(t, i):
    ln = spec["lines"][i]
    lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]
    CUR["seed"] = 100 + i * 7
    P = Plate(); SCENES[ln["scene"]["type"]](P, ln, lt, dur, t)
    push = 0.035 * min(1.0, (t - ln["_s"] + (0.0 if i else 0.0)) / max(1.0, dur)) if t > ln["_s"] else 0.0
    return comp(STONES[i], P, push)

PAN = 0.38
_cache = {}
def frame(t, fi):
    lines = spec["lines"]; ln = active_line(spec, t) or lines[0]; i = lines.index(ln)
    img = scene_img(t, i)
    if i > 0:
        ph = (t - (ln["_s"] - 0.16)) / PAN
        if ph < 1:
            old = scene_img(ln["_s"] - 0.16, i - 1)
            off = int(ease(ph) * W)
            out = np.empty_like(img)
            out[:, :W - off] = old[:, off:]; out[:, W - off:] = img[:, :off]
            k = int(4 + 90 * math.sin(math.pi * ph))
            img = cv2.blur(out, (k, 1))
    if t > total - 0.45:
        a = ease((t - (total - 0.45)) / 0.45)
        img = img * (1 - a) + scene_img(lines[0]["_s"], 0) * a
    img = caption(img, t)
    y = 1846; pw = int((W - 120) * t / total)
    cv2.line(img, (60, y), (W - 60, y), (40, 46, 34), 9)
    if pw > 1:
        cv2.line(img, (60, y), (60 + pw, y), RED, 9)
        cv2.circle(img, (60 + pw, y), 11, BONE, -1, cv2.LINE_AA)
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print("hook sizes", HOOK_SZ)
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
