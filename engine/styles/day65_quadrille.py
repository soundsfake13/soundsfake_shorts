"""Day 65 — QUADRILLE-NOTEBOOK style (Harvard is older than calculus).
A top-spiral maths exercise pad that writes itself:
- cream quadrille paper (fibre mottling, pale-blue 45 px grid, red margin rule, soft page vignette) on a dark
  walnut desk, wire spiral binding drawn over the top edge;
- every mark is fountain-pen ink: text and paths rasterised into per-colour masks (navy ink, red ink, black marker,
  graphite pencil), slightly bled and absorbed into the paper; paths are hand-wobbled and drawn on by arc length;
- a small fountain pen (navy barrel, gold band and nib, drop shadow) follows whatever is being written;
- yellow highlighter swipes (streaky, multiplied into the paper), yellow sticky notes that pop on with a curled corner,
  a red rubber-stamp date;
- maths sketches: plotted parabola with a sliding tangent (dy/dx), hatched area under a curve with an integral sign,
  a ruled timeline 1620–1750 that keeps its marks from scene to scene, a hand-drawn college hall and a closed book;
- type: Permanent Marker headlines (black / red / navy), Nanum Pen Script handwriting, Gaegu Bold captions on a
  white label strip with a highlighter on the active word;
- cuts: the page flips up over the spiral (squash + shade + cast shadow);
- ending: ink-drawn switch FAKE -> TRUE (navy knob slides, FAKE struck out in red, TRUE highlighted and ticked),
  dissolving back into the hook.
Music: original F-major 'study hall' bed (soft felt-piano chords + pizzicato bass + light shaker), pen scratches on
writing, paper flips on cuts.
Usage: python3 engine/styles/day65_quadrille.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

NAVY = (28, 46, 128); RED = (196, 36, 44); BLK = (28, 28, 32); GRAPH = (112, 112, 120)
COLS = {"n": NAVY, "r": RED, "k": BLK, "g": GRAPH}
HLC = np.array((255, 232, 80), np.float32)
PM = "PermanentMarker-Regular.ttf"; PEN = "NanumPenScript-Regular.ttf"; CAPF = "Gaegu-Bold.ttf"

_F = {}
def F(name, s):
    k = (name, int(s))
    if k not in _F: _F[k] = ImageFont.truetype(f"{FONTS}/{name}", int(s))
    return _F[k]

_TM = {}
def tmask(s, font, size):
    k = (s, font, int(size))
    if k in _TM: return _TM[k]
    f = F(font, size); tw = f.getlength(s); asc, desc = f.getmetrics()
    im = Image.new("L", (int(tw) + 80, asc + desc + 80), 0); ImageDraw.Draw(im).text((40, 40), s, font=f, fill=255)
    m = np.asarray(im)
    ys = np.where(m.max(1) > 5)[0]; xs = np.where(m.max(0) > 5)[0]
    m = m[ys[0]: ys[-1] + 1, xs[0]: xs[-1] + 1].copy()
    _TM[k] = m; return m

_TL = {}
def tline(s, font, size):
    """text mask cropped horizontally only, rows = full ascent+descent box (shared baseline)."""
    k = (s, font, int(size))
    if k in _TL: return _TL[k]
    f = F(font, size); tw = f.getlength(s); asc, desc = f.getmetrics()
    im = Image.new("L", (int(tw) + 80, asc + desc + 40), 0); ImageDraw.Draw(im).text((40, 20), s, font=f, fill=255)
    m = np.asarray(im); xs = np.where(m.max(0) > 5)[0]
    m = m[:, xs[0]: xs[-1] + 1].copy(); _TL[k] = m; return m

def fit(s, font, size, maxw):
    while tmask(s, font, size).shape[1] > maxw and size > 40: size -= 6
    return size

def fbm(h, w, seed, oct_=5, base=4):
    r = np.random.default_rng(seed); acc = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    for o in range(oct_):
        gh = max(2, int(base * 2 ** o)); gw = max(2, int(base * 2 ** o * w / h))
        acc += amp * cv2.resize(r.normal(0, 1, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp; amp *= 0.55
    return acc / tot

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
PTOP = 44          # page top (spiral sits over it)
MARGIN = 118
GRID = 45

def make_paper():
    img = np.ones((H, W, 3), np.float32) * np.array((247, 244, 234), np.float32)
    n = fbm(H, W, 11, 6, 6)
    img *= (1 + 0.025 * n)[..., None]
    fib = np.random.default_rng(4).normal(0, 1, (H, W)).astype(np.float32)
    fib = cv2.GaussianBlur(fib, (0, 0), sigmaX=3.0, sigmaY=0.6)
    img += (fib * 2.2)[..., None]
    # quadrille grid (pale blue), slightly uneven print
    gm = np.zeros((H, W), np.float32)
    for x in range(MARGIN % GRID, W, GRID): gm[:, max(0, x - 1): x + 1] = 1
    for y in range(PTOP + 70, H, GRID): gm[y - 1: y + 1, :] = 1
    gm = cv2.GaussianBlur(gm, (0, 0), 0.6) * (0.75 + 0.25 * np.clip(fbm(H, W, 12, 3, 3) + 0.5, 0, 1))
    img += (gm[..., None] * (np.array((150, 190, 230), np.float32) - img)) * 0.55
    # red margin rule
    mm = np.exp(-((XX - MARGIN) / 1.4) ** 2)
    img += (mm[..., None] * (np.array((222, 90, 100), np.float32) - img)) * 0.8
    # page vignette
    v = ((XX - W / 2) / W) ** 2 + ((YY - H * 0.5) / H) ** 2
    img *= (1 - 0.22 * v)[..., None]
    # desk above the page
    desk = fbm(H, W, 21, 4, 3); grain = 0.5 + 0.5 * np.sin(XX * 0.03 + desk * 8)
    dc = np.array((62, 40, 26), np.float32)[None, None] * (0.75 + 0.3 * grain[..., None])
    top = YY < PTOP
    img[top] = dc[top]
    sh = np.clip((YY - PTOP) / 22, 0, 1)
    img *= (0.7 + 0.3 * sh)[..., None] * (YY >= PTOP)[..., None] + top[..., None]
    # punched holes
    out = np.clip(img, 0, 255).astype(np.uint8)
    for x in range(54, W, 64):
        cv2.circle(out, (x, PTOP + 26), 11, (40, 28, 20), -1, cv2.LINE_AA)
    return out.astype(np.float32)

PAPER = make_paper()
INKN = np.clip(fbm(H, W, 31, 4, 40) * 0.5 + 0.5, 0, 1).astype(np.float32)

def spiral(img):
    for x in range(54, W, 64):
        for k, (c, w) in enumerate((((60, 60, 66), 9), ((170, 172, 180), 5), ((230, 232, 238), 2))):
            cv2.ellipse(img, (x + 6, PTOP + 4), (20, 26), -18, 200, 470 if k else 470, c, w, cv2.LINE_AA)
    return img

# ---------- sprites ----------
def make_pen():
    S = 520; im = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    cx, ty = S // 2, S // 2
    d.polygon([(cx, ty), (cx - 13, ty - 46), (cx + 13, ty - 46)], fill=(212, 170, 70, 255))
    d.line([(cx, ty - 4), (cx, ty - 34)], fill=(110, 80, 30, 255), width=2)
    d.ellipse([cx - 4, ty - 34, cx + 4, ty - 26], fill=(110, 80, 30, 255))
    d.rounded_rectangle([cx - 15, ty - 110, cx + 15, ty - 44], 8, fill=(24, 24, 30, 255))
    d.rounded_rectangle([cx - 19, ty - 250, cx + 19, ty - 108], 12, fill=(26, 44, 120, 255))
    d.rectangle([cx - 19, ty - 128, cx + 19, ty - 116], fill=(214, 176, 80, 255))
    d.rounded_rectangle([cx - 8, ty - 240, cx - 3, ty - 140], 3, fill=(90, 120, 210, 160))
    sh = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    a = np.asarray(im)[..., 3].astype(np.float32)
    a = cv2.GaussianBlur(np.roll(np.roll(a, 22, 0), 18, 1), (0, 0), 7) * 0.35
    shimg = np.zeros((S, S, 4), np.uint8); shimg[..., 3] = a.astype(np.uint8)
    base = Image.alpha_composite(Image.fromarray(shimg), im)
    base = base.rotate(-28, resample=Image.BICUBIC, center=(cx, ty))
    arr = np.asarray(base).astype(np.float32)
    return arr[..., :3], arr[..., 3:] / 255
PEN_RGB, PEN_A = make_pen()

def paste(img, rgb, a, x, y):
    """paste sprite so its centre lands at (x, y)."""
    h, w = a.shape[:2]; x0, y0 = int(x - w / 2), int(y - h / 2)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xa >= xb or ya >= yb: return
    sr = rgb[ya - y0: yb - y0, xa - x0: xb - x0]; sa = a[ya - y0: yb - y0, xa - x0: xb - x0]
    img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1 - sa) + sr * sa

def make_note(sz=250):
    M = 40; S = sz + 2 * M
    rgb = np.zeros((S, S, 3), np.float32); a = np.zeros((S, S, 1), np.float32)
    sh = np.zeros((S, S), np.float32); cv2.rectangle(sh, (M + 8, M + 12), (M + sz + 6, M + sz + 14), 1, -1)
    sh = cv2.GaussianBlur(sh, (0, 0), 9) * 0.35
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    inside = (xx >= M) & (xx < M + sz) & (yy >= M) & (yy < M + sz)
    curl = (xx - M) + (yy - M) > 2 * sz - 46
    inside &= ~curl
    g = 1 - 0.08 * (yy - M) / sz
    col = np.array((255, 226, 104), np.float32)[None, None] * g[..., None]
    col[(yy - M) < 34] *= 0.96
    rgb[:] = col; a[..., 0] = np.where(inside, 1, sh)
    rgb[~inside] = 0
    # curled corner triangle
    tri = (xx - M) + (yy - M) > 2 * sz - 46
    tri &= (xx < M + sz) & (yy < M + sz) & ((xx - M) + (yy - M) < 2 * sz - 2)
    t2 = ((xx - M) + (yy - M) > 2 * sz - 46) & (xx < M + sz - 23 + 23) & (yy < M + sz)
    corner = (xx >= M + sz - 46) & (yy >= M + sz - 46) & ((xx - (M + sz - 46)) + (yy - (M + sz - 46)) <= 46)
    corner &= ((xx - M) + (yy - M) > 2 * sz - 46)
    rgb[corner] = (226, 196, 80); a[corner] = 1
    return rgb, a
NOTE = make_note()

# ---------- ink canvas ----------
def wob(pts, salt, amp=1.6, step=14):
    pts = np.asarray(pts, np.float32)
    if len(pts) < 2: return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); L = seg.sum()
    n = max(2, int(L / step)); cum = np.concatenate([[0], np.cumsum(seg)])
    s = np.linspace(0, L, n)
    x = np.interp(s, cum, pts[:, 0]); y = np.interp(s, cum, pts[:, 1])
    r = np.random.default_rng(salt)
    ph = r.uniform(0, 6.28, 4)
    x += amp * (np.sin(s / 37 + ph[0]) + 0.5 * np.sin(s / 13 + ph[1]))
    y += amp * (np.sin(s / 41 + ph[2]) + 0.5 * np.sin(s / 11 + ph[3]))
    return np.stack([x, y], 1)

def partial(pts, u):
    pts = np.asarray(pts, np.float32)
    if u >= 1: return pts
    if u <= 0 or len(pts) < 2: return pts[:0]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); cum = np.concatenate([[0], np.cumsum(seg)])
    L = cum[-1] * u; k = int(np.searchsorted(cum, L))
    k = max(1, min(k, len(pts) - 1))
    f = (L - cum[k - 1]) / max(1e-6, seg[k - 1])
    return np.vstack([pts[:k], pts[k - 1] + (pts[k] - pts[k - 1]) * f])

def cl(u): return max(0.0, min(1.0, u))

class Ink:
    def __init__(self):
        self.m = {}; self.hl = np.zeros((H, W), np.uint8); self.notes = []; self.pen = None
    def mask(self, c):
        if c not in self.m: self.m[c] = np.zeros((H, W), np.uint8)
        return self.m[c]
    def text(self, s, size, x, y, c="n", prog=1.0, font=PEN, anchor="c", line=False):
        if prog <= 0: return None
        m = (tline if line else tmask)(s, font, size); h, w = m.shape
        x0 = int(x - w / 2) if anchor == "c" else int(x if anchor == "l" else x - w); y0 = int(y - h / 2)
        if prog < 1:
            cut = prog * (w + 30)
            ramp = np.clip((cut - np.arange(w)) / 30, 0, 1)[None]
            m = (m * ramp).astype(np.uint8)
            self.pen = (x0 + min(w, cut - 10), y0 + h * 0.8)
        xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
        if xa < xb and ya < yb:
            dst = self.mask(c)[ya:yb, xa:xb]
            np.maximum(dst, m[ya - y0: yb - y0, xa - x0: xb - x0], out=dst)
        return (x0, y0, w, h)
    def path(self, pts, c="n", width=5, prog=1.0, salt=0, wobble=1.6, closed=False):
        if prog <= 0: return
        pts = np.asarray(pts, np.float32)
        if closed: pts = np.vstack([pts, pts[:1]])
        p = partial(wob(pts, salt, wobble), prog)
        if len(p) < 2: return
        cv2.polylines(self.mask(c), [np.round(p * 4).astype(np.int32)], False, 255, int(width), cv2.LINE_AA, shift=2)
        if prog < 1: self.pen = (float(p[-1, 0]), float(p[-1, 1]))
    def hil(self, x0, x1, y, h, prog=1.0, salt=0):
        if prog <= 0: return
        xe = x0 + (x1 - x0) * cl(prog)
        pts = wob([(x0, y), (xe, y + 3)], salt, 3)
        cv2.polylines(self.hl, [np.round(pts).astype(np.int32)], False, 255, int(h), cv2.LINE_AA)
    def note(self, x, y, scale=1.0):
        self.notes.append((x, y, scale))
    def comp(self, base=None):
        img = (PAPER if base is None else base).copy()
        for (x, y, s) in self.notes:
            if s <= 0.02: continue
            rgb, a = NOTE
            if abs(s - 1) > 0.01:
                n = max(4, int(rgb.shape[0] * s))
                rgb = cv2.resize(rgb, (n, n)); a = cv2.resize(a, (n, n))[..., None]
            paste(img, rgb, a, x, y)
        if self.hl.any():
            a = cv2.GaussianBlur(self.hl, (0, 0), 1.2).astype(np.float32) / 255
            streak = 0.78 + 0.22 * np.sin(YY * 0.9 + INKN * 6)
            a = a * 0.62 * streak
            img *= (1 - a[..., None] * (1 - HLC / 255))
        for c, m in self.m.items():
            a = cv2.GaussianBlur(m, (0, 0), 0.8).astype(np.float32) / 255
            bleed = cv2.GaussianBlur(m, (0, 0), 2.5).astype(np.float32) / 255
            a = np.clip(a * (0.86 + 0.14 * INKN) + bleed * 0.10, 0, 1)
            col = np.array(COLS[c], np.float32)
            img += (col - img) * a[..., None] * 0.94
        return img

# ---------- timing ----------
def _norm(s): return s.lower().strip(".,!?…\"'")
def wstart(ln, word):
    for i in range(ln["_w0"], ln["_w1"]):
        if _norm(words[i][0]).startswith(word.lower()): return words[i][1] - ln["_s"]
    return 0.0
def wp(ln, lt, word, dur=0.4, off=0.0):
    return (lt - wstart(ln, word) - off) / dur
def wr(lt, a, d): return cl((lt - a) / d)

# ---------- reusable drawings ----------
def head(I, s, size, y, c, prog, font=PM, maxw=880):
    size = fit(s, font, size, maxw)
    return I.text(s, size, 540 + 30, y, c, prog, font=font)

def integral(I, x, y, hgt, c, prog, w=10, salt=0):
    a = np.linspace(0, 1, 40)
    xs = x + hgt * 0.18 * np.sin((a - 0.5) * np.pi) * 0.4 + hgt * 0.06 * np.where(a < 0.15, -(0.15 - a) * 6, np.where(a > 0.85, (a - 0.85) * 6, 0))
    ys = y - hgt / 2 + a * hgt
    pts = np.stack([x + (a - 0.5) * hgt * 0.16 - np.where(a < 0.12, 0, 0) , ys], 1)
    # S-curve: hook at top right, hook at bottom left
    top = [(x + hgt * 0.16, y - hgt * 0.42), (x + hgt * 0.11, y - hgt * 0.5), (x + hgt * 0.05, y - hgt * 0.46)]
    mid = [(x + hgt * 0.02, y - hgt * 0.3), (x, y), (x - hgt * 0.02, y + hgt * 0.3)]
    bot = [(x - hgt * 0.05, y + hgt * 0.46), (x - hgt * 0.11, y + hgt * 0.5), (x - hgt * 0.16, y + hgt * 0.42)]
    I.path(top + mid + bot, c, w, prog, salt, 0.8)

def hall(I, cx, cy, s, prog, salt=0, c="n"):
    """generic colonial college hall: body, gable roof, cupola, windows, door."""
    W2, Hh = 260 * s, 200 * s
    parts = []
    parts.append([(cx - W2, cy + Hh), (cx - W2, cy - Hh * 0.2), (cx + W2, cy - Hh * 0.2), (cx + W2, cy + Hh), (cx - W2, cy + Hh)])
    parts.append([(cx - W2 - 20 * s, cy - Hh * 0.2), (cx - W2 * 0.75, cy - Hh * 0.75), (cx + W2 * 0.75, cy - Hh * 0.75), (cx + W2 + 20 * s, cy - Hh * 0.2)])
    parts.append([(cx - 34 * s, cy - Hh * 0.75), (cx - 34 * s, cy - Hh * 1.1), (cx + 34 * s, cy - Hh * 1.1), (cx + 34 * s, cy - Hh * 0.75)])
    parts.append([(cx - 46 * s, cy - Hh * 1.1), (cx, cy - Hh * 1.42), (cx + 46 * s, cy - Hh * 1.1)])
    parts.append([(cx, cy - Hh * 1.42), (cx, cy - Hh * 1.62)])
    parts.append([(cx - 34 * s, cy + Hh), (cx - 34 * s, cy + Hh * 0.45), (cx + 34 * s, cy + Hh * 0.45), (cx + 34 * s, cy + Hh)])
    for row in (0, 1):
        for k in (-3, -2, -1, 1, 2, 3):
            if row == 1 and abs(k) == 1: continue
            wx = cx + k * 70 * s - 18 * s * np.sign(k); wy = cy + (0.05 + row * 0.5) * Hh
            parts.append([(wx - 16 * s, wy), (wx + 16 * s, wy), (wx + 16 * s, wy + 44 * s), (wx - 16 * s, wy + 44 * s), (wx - 16 * s, wy)])
    n = len(parts)
    for k, p in enumerate(parts):
        I.path(p, c, max(3, int(6 * s)), cl(prog * n - k), salt + k, 1.0)
    # pencil brick hatch on the facade after the outline
    if prog >= 1:
        pass

def book(I, cx, cy, s, prog, salt=0, title=True):
    w, h, d = 210 * s, 280 * s, 46 * s
    parts = [
        [(cx - w, cy - h), (cx + w, cy - h), (cx + w, cy + h), (cx - w, cy + h), (cx - w, cy - h)],
        [(cx + w, cy - h), (cx + w + d, cy - h + d * 0.7), (cx + w + d, cy + h + d * 0.7), (cx + w, cy + h)],
        [(cx - w, cy + h), (cx - w + d, cy + h + d * 0.7), (cx + w + d, cy + h + d * 0.7)],
        [(cx - w + 24 * s, cy - h), (cx - w + 24 * s, cy + h)],
        [(cx - w * 0.6, cy - h * 0.62), (cx + w * 0.75, cy - h * 0.62)],
        [(cx - w * 0.6, cy + h * 0.55), (cx + w * 0.75, cy + h * 0.55)],
    ]
    n = len(parts)
    for k, p in enumerate(parts):
        I.path(p, "n", max(3, int(7 * s)), cl(prog * (n + 1) - k), salt + k, 1.0)
    for k in range(5):
        y = cy + h + d * 0.7 * (k + 1) / 6
        I.path([(cx - w + d * (k + 1) / 6 + 6, y), (cx + w + d * (k + 1) / 6 - 6, y)], "g", 2, cl(prog * (n + 1) - n), salt + 20 + k, 0.6)
    if title:
        I.text("METHOD OF", int(56 * s / 1.0), cx + 12 * s, cy - h * 0.38, "n", cl(prog * (n + 1.6) - n) , font=PEN)
        I.text("FLUXIONS", fit("FLUXIONS", PM, int(96 * s), 2 * w - 70 * s), cx + 12 * s, cy - h * 0.1, "k", cl(prog * (n + 1.6) - n - 0.5) , font=PM)

TL_Y = 1340; TL_X0, TL_X1 = 170, 1000; Y0, Y1 = 1620, 1750
def yx(yr): return TL_X0 + (TL_X1 - TL_X0) * (yr - Y0) / (Y1 - Y0)
EV = {1636: "r", 1666: "n", 1684: "n", 1736: "r"}
def timeline(I, marks, line=1.0):
    I.path([(TL_X0 - 20, TL_Y), (TL_X1 + 20, TL_Y)], "n", 5, line, 300, 1.0)
    if line >= 1:
        I.path([(TL_X1 + 2, TL_Y - 14), (TL_X1 + 24, TL_Y), (TL_X1 + 2, TL_Y + 14)], "n", 5, 1, 301, 0.5)
    for k, yr in enumerate(range(1620, 1751, 10)):
        x = yx(yr); big = yr % 50 == 0
        I.path([(x, TL_Y - (14 if big else 8)), (x, TL_Y + (14 if big else 8))], "g", 3, cl(line * 14 - k), 310 + k, 0.3)
        if big: I.text(str(yr), 44, x, TL_Y + 46, "g", cl(line * 3 - 2), font=PEN)
    for yr, p in marks.items():
        if p <= 0: continue
        x = yx(yr); c = EV[yr]
        r = 12 * min(1, p * 2)
        cv2.circle(I.mask(c), (int(x), TL_Y), int(r), 255, -1, cv2.LINE_AA)
        I.path([(x, TL_Y - 16), (x, TL_Y - 64)], c, 4, cl(p * 2 - 0.3), 320 + yr, 0.4)
        I.text(str(yr), 66, x, TL_Y - 96, c, cl(p * 1.6 - 0.5), font=PEN)

# ---------- scenes ----------
def hook(I, ln, lt, dur, t):
    head(I, "HARVARD", 200, 330, "k", 1.0)
    I.hil(180, 960, 345, 120, 1.0, 1)
    I.text("is older than", 150, 570, 530, "n", 1.0)
    head(I, "CALCULUS", 190, 720, "r", 1.0)
    c = cl((lt - 0.7) / 0.6)
    if c > 0:
        a = np.linspace(-0.4, 2 * np.pi + 0.3, 70)
        I.path(np.stack([570 + 330 * np.cos(a) * (1 + 0.03 * a), 530 + 95 * np.sin(a)], 1), "r", 6, c, 5, 1.2)
    # doodle margin: integral, dy/dx, little graph with sliding tangent
    integral(I, 230, 1150, 260, "n", 1.0, 10, 7)
    I.text("f(x) dx", 100, 300, 1160, "n", 1.0, anchor="l")
    graph_small(I, 650, 1330, 1.0, 0.5 + 0.35 * math.sin(t * 1.6))
    I.text("dy/dx", 96, 830, 1030, "r", 1.0)
    return I

def graph_small(I, ox, oy, prog, u):
    I.path([(ox, oy), (ox + 330, oy)], "g", 3, prog, 40, 0.5)
    I.path([(ox, oy), (ox, oy - 260)], "g", 3, prog, 41, 0.5)
    xs = np.linspace(0, 300, 30); ys = oy - 240 * (xs / 300) ** 2
    I.path(np.stack([ox + xs, ys], 1), "n", 6, prog, 42, 0.4)
    x = 300 * u; y = oy - 240 * u * u; sl = -2 * 240 * u / 300
    I.path([(ox + x - 110, y - sl * 110), (ox + x + 110, y + sl * 110)], "r", 5, 1, 43, 0.3)
    cv2.circle(I.mask("r"), (int(ox + x), int(y)), 10, 255, -1, cv2.LINE_AA)

def tease(I, ln, lt, dur, t):
    head(I, "WAIT FOR THE", 130, 280, "n", wr(lt, 0, 0.45), font=PEN)
    head(I, "LAST DATE", 200, 470, "r", wr(lt, 0.3, 0.5))
    for k, (x, s) in enumerate(((235, "16??"), (540, "16??"), (845, "17??"))):
        p = cl((lt - 0.35 - k * 0.22) / 0.3)
        sc = back(p) if p < 1 else 1.0
        y = 920 + (18 if k == 1 else 0)
        I.note(x, y, sc)
        if p >= 1:
            I.text(s, 110, x - 6, y - 4, "k" if k < 2 else "r", wr(lt, 0.6 + k * 0.15, 0.25))
    v = cl((lt - 1.15) / 0.45)
    if v > 0:
        a = np.linspace(-0.5, 2 * np.pi + 0.2, 50)
        I.path(np.stack([845 + 160 * np.cos(a), 920 + 160 * np.sin(a)], 1), "r", 7, v, 50, 1.5)
        I.path([(620, 1260), (720, 1170), (760, 1100)], "r", 6, cl(v * 1.5 - 0.3), 51, 1.2)
        I.path([(730, 1110), (760, 1100), (770, 1135)], "r", 6, cl(v * 1.5 - 0.8), 52, 0.5)
        I.text("the wild one", 80, 470, 1290, "r", cl(v * 1.5 - 0.6))
    return I

def founded(I, ln, lt, dur, t):
    head(I, "FOUNDED", 130, 230, "n", wr(lt, 0, 0.4), font=PEN)
    y = wp(ln, lt, "1636", 0.5)
    head(I, "1636", 240, 420, "r", y)
    if y > 1: I.hil(330, 800, 440, 110, cl(y - 1), 60)
    hall(I, 540, 920, 1.25, cl(lt / 1.6), 70)
    timeline(I, {1636: cl(y - 0.2)}, wr(lt, 0.3, 0.8))
    return I

def newton(I, ln, lt, dur, t):
    head(I, "NEWTON", 180, 230, "n", wr(lt, 0, 0.4))
    e = wp(ln, lt, "early", 0.5, 0.0)
    I.text("in his early 20s", 100, 570, 400, "r", e)
    ox, oy = 220, 1110
    gp = wr(lt, 0.2, 0.7)
    I.path([(ox, oy), (ox + 760, oy)], "g", 4, gp, 80, 0.5)
    I.path([(ox, oy), (ox, oy - 560)], "g", 4, gp, 81, 0.5)
    I.text("x", 60, ox + 790, oy, "g", gp)
    I.text("y", 60, ox, oy - 600, "g", gp)
    cp = wr(lt, 0.6, 0.8)
    xs = np.linspace(0, 700, 50); ys = oy - 520 * (xs / 700) ** 2
    I.path(np.stack([ox + xs, ys], 1), "n", 8, cp, 82, 0.4)
    if cp >= 1:
        u = 0.25 + 0.6 * ease(cl((lt - 1.4) / max(0.5, dur - 1.8)))
        x = 700 * u; y = oy - 520 * u * u; sl = 2 * 520 * u / 700
        L = 200
        I.path([(ox + x - L, y + sl * L), (ox + x + L, y - sl * L)], "r", 6, 1, 83, 0.3)
        cv2.circle(I.mask("r"), (int(ox + x), int(y)), 13, 255, -1, cv2.LINE_AA)
        I.text("dy/dx", 96, ox + x - 150, y - 70, "r", wr(lt, 1.4, 0.4))
    m = wp(ln, lt, "1666", 0.5)
    timeline(I, {1636: 1.0, 1666: m})
    if m > 0.5:
        a = np.linspace(np.pi, 2 * np.pi, 24); cx = (yx(1636) + yx(1666)) / 2; r = (yx(1666) - yx(1636)) / 2
        I.path(np.stack([cx + r * np.cos(a), TL_Y - 130 + 40 * np.sin(a)], 1), "g", 3, cl(m - 0.5), 90, 0.5)
        I.text("+30 yrs", 54, cx, TL_Y - 200, "g", cl(m - 1.0))
    return I

def leibniz(I, ln, lt, dur, t):
    head(I, "LEIBNIZ", 180, 230, "n", wr(lt, 0, 0.4))
    p = wp(ln, lt, "published", 0.5)
    I.text("published first!", 104, 570, 400, "r", p)
    if p > 1: I.hil(250, 900, 410, 90, cl(p - 1), 100)
    ox, oy = 220, 1110
    gp = wr(lt, 0.2, 0.6)
    I.path([(ox, oy), (ox + 760, oy)], "g", 4, gp, 101, 0.5)
    I.path([(ox, oy), (ox, oy - 560)], "g", 4, gp, 102, 0.5)
    xs = np.linspace(0, 720, 60); ys = oy - 120 - 260 * np.sin(xs / 720 * np.pi) ** 1.5 - 40 * np.sin(xs / 90)
    cp = wr(lt, 0.5, 0.7)
    I.path(np.stack([ox + xs, ys], 1), "n", 8, cp, 103, 0.3)
    hp = cl((lt - 1.2) / 1.4)
    # hatched area under the curve (left to right)
    for k, hx in enumerate(range(130, 640, 26)):
        if hx / 640 > hp: break
        top = oy - 120 - 260 * np.sin(hx / 720 * np.pi) ** 1.5 - 40 * np.sin(hx / 90)
        I.path([(ox + hx, oy - 4), (ox + hx + 26, top + 10)], "n", 3, 1, 110 + k, 0.4)
    I.path([(ox + 130, oy), (ox + 130, oy - 120 - 260 * np.sin(130 / 720 * np.pi) ** 1.5 - 40 * np.sin(130 / 90))], "n", 4, cl(hp * 4), 104, 0.4)
    integral(I, 760, 560, 230, "r", wr(lt, 0.9, 0.5), 11, 105)
    I.text("f(x) dx", 90, 840, 570, "r", wr(lt, 1.3, 0.4), anchor="l")
    m = wp(ln, lt, "1684", 0.5)
    timeline(I, {1636: 1.0, 1666: 1.0, 1684: m})
    return I

def book_sc(I, ln, lt, dur, t):
    head(I, "NEWTON'S BOOK", 150, 230, "n", wr(lt, 0, 0.5))
    pp = wp(ln, lt, "printed", 0.4)
    I.text("printed in...", 100, 560, 390, "n", pp)
    book(I, 520, 850, 1.05, cl(lt / 1.5), 130)
    m = wp(ln, lt, "1736", 0.35)
    if m > 0:
        sc = back(cl(m)) if m < 1 else 1.0
        cx, cy = 790, 1010
        cv2.circle(I.mask("r"), (cx, cy), int(140 * sc), 255, 9, cv2.LINE_AA)
        cv2.circle(I.mask("r"), (cx, cy), int(122 * sc), 255, 3, cv2.LINE_AA)
        if sc > 0.6:
            I.text("1736", int(110 * min(1, sc)), cx, cy + 4, "r", 1.0, font=PM)
            I.text("PRINTED", int(40 * min(1, sc)), cx, cy - 82, "r", 1.0, font=PM)
    timeline(I, {1636: 1.0, 1666: 1.0, 1684: 1.0, 1736: cl(m - 0.3)})
    return I

def century(I, ln, lt, dur, t):
    head(I, "100 YEARS", 220, 290, "r", wr(lt, 0, 0.45))
    I.text("after Harvard was founded", 96, 570, 470, "n", wp(ln, lt, "after", 0.6))
    hall(I, 300, 900, 0.62, 1.0, 140)
    book(I, 800, 860, 0.55, 1.0, 160, title=False)
    I.text("1636", 110, 300, 1130, "r", 1.0, font=PM)
    I.text("1736", 110, 800, 1130, "r", 1.0, font=PM)
    a = wr(lt, 0.4, 0.5)
    I.path([(505, 900), (585, 870), (665, 900)], "n", 7, a, 170, 1.0)
    I.path([(636, 876), (667, 901), (628, 915)], "n", 7, cl(a * 2 - 1), 171, 0.4)
    I.text("+100", 80, 585, 800, "n", cl(a * 2 - 1))
    timeline(I, {1636: 1.0, 1666: 1.0, 1684: 1.0, 1736: 1.0})
    b = wr(lt, 0.2, 0.9)
    I.hil(yx(1636), yx(1736), TL_Y, 44, b, 180)
    # brace under the timeline? (above labels) -> drawn over the line
    x0, x1 = yx(1636), yx(1736); yb = TL_Y + 90
    br = [(x0, yb - 20), (x0 + 20, yb), ((x0 + x1) / 2 - 20, yb), ((x0 + x1) / 2, yb + 22), ((x0 + x1) / 2 + 20, yb), (x1 - 20, yb), (x1, yb - 20)]
    I.path(br, "r", 6, wr(lt, 0.6, 0.6), 181, 0.8)
    return I

def end(I, ln, lt, dur, t):
    cl_ = ln["scene"].get("click_at", 0.45)
    head(I, "SOUNDS FAKE?", 150, 260, "k", wr(lt, 0, 0.3))
    u = ease((lt - cl_) / 0.35)
    y = 820; x0, x1 = 360, 720; r = 82
    a1 = np.linspace(-np.pi / 2, np.pi / 2, 24)
    rs = np.stack([x1 + r * np.cos(a1), y + r * np.sin(a1)], 1)
    ls = np.stack([x0 - r * np.cos(a1), y - r * np.sin(a1)], 1)
    I.path(np.vstack([[(x0, y - r)], rs, ls, [(x0, y - r)]]), "n", 8, 1.0, 200, 1.0)
    if u > 0.05: I.hil(x0 - 50, x0 + (x1 - x0) * u + 20, y, 120, 1.0, 201)
    kx = x0 + (x1 - x0) * u
    cv2.circle(I.mask("n"), (int(kx), y), r - 18, 255, -1, cv2.LINE_AA)
    I.text("FAKE", 96, x0, y - 170, "k", 1.0, font=PM)
    I.text("TRUE", 96, x1, y - 170, "r" if u > 0.5 else "g", 1.0, font=PM)
    if u > 0.5:
        I.path([(x0 - 100, y - 160), (x0 + 100, y - 180)], "r", 10, cl((u - 0.5) * 3), 210, 1.0)
        I.path([(x1 + 125, y - 175), (x1 + 150, y - 140), (x1 + 205, y - 230)], "r", 10, cl((u - 0.5) * 2.5), 211, 0.8)
    head(I, "IT'S TRUE!", 190, 1100, "r", wr(lt, cl_ + 0.15, 0.35))
    I.text("follow for more", 110, 570, 1300, "n", wr(lt, cl_ + 0.55, 0.45))
    return I

SCENES = {"hook": hook, "tease": tease, "founded": founded, "newton": newton, "leibniz": leibniz,
          "book": book_sc, "century": century, "end": end}

# ---------- narration + music ----------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32)
F3 = 174.61
def nt(semi): return F3 * 2 ** (semi / 12)
def piano(f, dur=1.2, amp=1.0):
    tt = np.arange(int(dur * SR)) / SR
    s = sum(np.sin(2 * np.pi * f * h * tt + h) * a for h, a in ((1, 1), (2, 0.35), (3, 0.12), (4, 0.05)))
    att = np.clip(tt / 0.008, 0, 1)
    return (amp * s * att * np.exp(-tt * 3.2)).astype(np.float32)
def pizz(f, dur=0.35):
    tt = np.arange(int(dur * SR)) / SR
    return (np.sin(2 * np.pi * f * tt) * np.exp(-tt * 11) + 0.3 * np.sin(4 * np.pi * f * tt) * np.exp(-tt * 18)).astype(np.float32)
BPM = 100; BEAT = 60 / BPM
# F - Dm - Bb - C
CH = [(0, 4, 7), (-3, 0, 4), (-7, -3, 0), (-5, -1, 2)]
MEL = [[12, None, 16, 14, 12, None, 9, None], [9, 12, None, 16, 14, None, 12, None],
       [10, None, 14, 12, 10, None, 7, None], [11, 14, None, 19, 17, 16, 14, None]]
nbars = int(total / (4 * BEAT)) + 1
for b in range(nbars):
    t0 = b * 4 * BEAT; ch = CH[b % 4]
    for i in (0, 2):
        for s in ch: place(music, t0 + i * BEAT + 0.01 * s % 0.03, piano(nt(s), 1.4, 0.05))
    for i, sm in enumerate(MEL[b % 4]):
        if sm is None: continue
        place(music, t0 + i * BEAT / 2, piano(nt(sm), 0.9, 0.07))
    for i in range(4):
        place(music, t0 + i * BEAT, pizz(nt(ch[0] - 12 + (0, 7, 12, 7)[i]) / 2), 0.22)
    for i in range(8):
        nz = np.random.default_rng(b * 8 + i).normal(0, 1, int(0.05 * SR)).astype(np.float32)
        nz = nz - np.convolve(nz, np.ones(3) / 3, mode="same")
        place(music, t0 + i * BEAT / 2, nz * np.exp(-np.arange(len(nz)) / SR * 70), 0.018 if i % 2 else 0.03)
def scratch(at, dur=0.5, gain=0.035, seed=0):
    N = int(dur * SR); s = np.arange(N) / SR
    nz = np.random.default_rng(seed).normal(0, 1, N).astype(np.float32)
    nz = nz - np.convolve(nz, np.ones(8) / 8, mode="same")
    env = (0.55 + 0.45 * np.sin(2 * np.pi * 7 * s + seed)) * np.sin(np.pi * s / dur) ** 0.5
    place(music, at, nz * env, gain)
def flip(at, gain=0.10):
    N = int(0.3 * SR); s = np.arange(N) / SR
    nz = np.random.default_rng(int(at * 100)).normal(0, 1, N).astype(np.float32)
    nz = np.convolve(nz, np.ones(3) / 3, mode="same")
    env = np.exp(-((s - 0.12) / 0.06) ** 2) + 0.4 * np.exp(-((s - 0.2) / 0.03) ** 2)
    place(music, at - 0.1, nz * env, gain)
hook_hit(music, 0.35)
scratch(0.05, 0.4, seed=1)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]
    if i > 0:
        flip(s0 - 0.02); whoosh(music, s0 - 0.05, 0.07, 0.35)
        scratch(s0 + 0.08, 0.6, 0.03, seed=i)
    if ln["scene"]["type"] == "end":
        c = s0 + ln["scene"].get("click_at", 0.45)
        place(music, c, tone(1400, 0.05, 90, (1,)), 0.2)
        for j, sm in enumerate((12, 16, 19, 24)): place(music, c + 0.12 + j * 0.08, piano(nt(sm), 1.0, 0.16))
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------- compositing ----------
groups = caption_groups(words, 3)
CAP_Y = 1585
def caption(img, t):
    gi, g = group_at(groups, words, t)
    if g is None: return img
    ws = [words[i][0] for i in g]; size = 96; gap = 26
    while sum(tline(w, CAPF, size).shape[1] for w in ws) + gap * (len(ws) - 1) > W - 200 and size > 56: size -= 4
    wl = [tline(w, CAPF, size).shape[1] for w in ws]
    tw = sum(wl) + gap * (len(ws) - 1); x = (W - tw) / 2
    xa, xb = int(x - 44), int(x + tw + 44); y0, y1 = CAP_Y - 20, CAP_Y + 118
    sh = np.zeros((y1 - y0 + 60, xb - xa + 60), np.float32)
    cv2.rectangle(sh, (36, 40), (xb - xa + 36, y1 - y0 + 40), 1, -1)
    sh = cv2.GaussianBlur(sh, (0, 0), 8) * 0.28
    ys, xs_ = y0 - 30, xa - 30
    img[ys: ys + sh.shape[0], xs_: xs_ + sh.shape[1]] *= (1 - sh)[..., None]
    lab = np.array((252, 251, 246), np.float32)
    img[y0:y1, xa:xb] = lab
    img[y0:y0 + 3, xa:xb] = NAVY; img[y1 - 3:y1, xa:xb] = NAVY
    I = Ink()
    for i, w, ww in zip(g, ws, wl):
        on = words[i][1] <= t < words[i][2]
        m = tline(w, CAPF, size)
        if on: I.hil(x - 8, x + ww + 8, CAP_Y + 50, 84, 1.0, i)
        I.text(w, size, x, CAP_Y + 50 + m.shape[0] * 0.04, "r" if on else "k", 1.0, font=CAPF, anchor="l", line=True)
        x += ww + gap
    return I.comp(img)

def scene_img(t, ln):
    lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]
    I = Ink()
    SCENES[ln["scene"]["type"]](I, ln, lt, dur, t)
    img = I.comp()
    if I.pen is not None: paste(img, PEN_RGB, PEN_A, I.pen[0], I.pen[1])
    return img

FLIP = 0.4
def frame(t, fi):
    lines = spec["lines"]; ln = active_line(spec, t) or lines[0]; i = lines.index(ln)
    img = scene_img(t, ln)
    if i > 0:
        ph = (t - (ln["_s"] - 0.12)) / FLIP
        if 0 <= ph < 1:
            old = scene_img(ln["_s"] - 0.12, lines[i - 1])
            e = ease(ph); hh = int((H - PTOP) * (1 - e))
            if hh > 4:
                sq = cv2.resize(old[PTOP:], (W, hh), interpolation=cv2.INTER_AREA)
                shade = 1 - 0.45 * math.sin(math.pi * e) - 0.25 * e
                g = np.linspace(1.0, 0.82, hh)[:, None, None]
                img[PTOP:PTOP + hh] = sq * shade * g
                y = PTOP + hh; s = min(70, H - y)
                if s > 0: img[y:y + s] *= (1 - 0.35 * (1 - np.linspace(0, 1, s)) ** 2)[:, None, None]
    if t > total - 0.45:
        a = ease((t - (total - 0.45)) / 0.45)
        img = img * (1 - a) + scene_img(lines[0]["_s"], lines[0]) * a
    img = caption(img, t)
    # progress: ruled ink line along the bottom of the page
    y = H - 34; pw = int((W - 120) * t / total)
    cv2.line(img, (60, y), (W - 60, y), (196, 204, 214), 4, cv2.LINE_AA)
    if pw > 1:
        cv2.line(img, (60, y), (60 + pw, y), NAVY, 7, cv2.LINE_AA)
        cv2.line(img, (60 + pw, y - 14), (60 + pw, y + 14), RED, 5, cv2.LINE_AA)
    img = spiral(img)
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
