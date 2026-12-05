"""Day 62 — SEED-CATALOG style (peanuts aren't nuts).
A Victorian seed-catalogue botanical plate that engraves itself:
- aged cream laid paper (fibres, foxing, soft vignette) with a pressed copper-plate mark and a double-rule plate border;
- every specimen is a line ENGRAVING computed from its silhouette: a distance-field 'dome' gives a surface normal,
  a raking light from the upper left gives a darkness value, and that darkness becomes parallel burin lines that swell
  with shade, bend over the form and cross-hatch in the deep shadows, plus a crisp outline; extra detail lines
  (pod netting, leaf midribs, petal veins, kernel creases) are cut on top;
- then the plate is HAND-TINTED: transparent watercolour washes (leaf green, pod tan, primrose yellow, umber soil,
  kernel pink) laid slightly out of register under the lines;
- elements are 'engraved' in: outlines are cut first, the hatching follows, then the colour wash floods in;
- soil is stippled (dot density by depth) with strata, pebbles and rootlets;
- type: Holtwood One SC wood-type headlines in black and vermilion with a hatched drop shade (the Victorian
  'shaded letter'), IM Fell English italic / small caps for plate legends, Old Standard Bold captions on an ink label;
- cuts are catalogue page turns (new page slides over, curled edge, shadow on the page below);
- ending: an engraved slot switch; a peanut-pod knob slides FAKE -> TRUE, TRUE prints in vermilion.
Music: original G-major parlour waltz (music-box melody, oom-pah-pah piano), page-turn rustles on cuts.
Usage: python3 engine/styles/day62_seedcatalog.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

PAPER_C = np.array((238, 227, 200), np.float32)
INKC = np.array((40, 30, 26), np.float32)
VERM = np.array((196, 58, 38), np.float32)
WOOD = "HoltwoodOneSC-Regular.ttf"; FELL_I = "IMFeENit28P.ttf"; FELL_SC = "IMFeENsc28P.ttf"; FELL = "IMFeENrm28P.ttf"
CAPF = "OldStandard-Bold.ttf"
GREEN = (126, 160, 92); STEMC = (150, 164, 100); TAN = (214, 176, 120); YEL = (246, 206, 80)
UMBER = (206, 170, 124); PINK = (214, 140, 118); PEGC = (170, 112, 120); PEAG = (140, 176, 96); BEANC = (176, 172, 98)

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
    im = Image.new("L", (int(tw) + 60, asc + desc + 60), 0); ImageDraw.Draw(im).text((30, 30), s, font=f, fill=255)
    m = np.asarray(im)
    ys = np.where(m.max(1) > 5)[0]; xs = np.where(m.max(0) > 5)[0]
    m = (m[ys[0]: ys[-1] + 1, xs[0]: xs[-1] + 1].astype(np.float32) / 255)
    _TM[k] = m; return m

def fit(s, font, size, maxw):
    while size > 30 and tmask(s, font, size).shape[1] > maxw: size -= 4
    return size

S4 = 16
def P(pts): return np.round(np.asarray(pts, np.float64) * S4).astype(np.int32)
def poly(m, pts, v=255): cv2.fillPoly(m, [P(pts)], v, cv2.LINE_AA, shift=4)
def ell(m, c, ax, ang=0, v=255, th=-1):
    cv2.ellipse(m, (int(round(c[0] * S4)), int(round(c[1] * S4))), (max(1, int(ax[0] * S4)), max(1, int(ax[1] * S4))),
                ang, 0, 360, v, th if th < 0 else max(1, int(th)), cv2.LINE_AA, shift=4)
def circ(m, c, r, v=255, th=-1):
    cv2.circle(m, (int(round(c[0] * S4)), int(round(c[1] * S4))), max(1, int(r * S4)), v,
               th if th < 0 else max(1, int(th)), cv2.LINE_AA, shift=4)
def line(m, a, b, th, v=255):
    cv2.line(m, (int(round(a[0] * S4)), int(round(a[1] * S4))), (int(round(b[0] * S4)), int(round(b[1] * S4))),
             v, max(1, int(round(th))), cv2.LINE_AA, shift=4)
def pline(m, pts, th, v=255, closed=False):
    cv2.polylines(m, [P(pts)], closed, v, max(1, int(round(th))), cv2.LINE_AA, shift=4)
def tube(m, pts, r0, r1, v=255):
    pts = np.asarray(pts, np.float32); n = len(pts); rs = np.linspace(r0, r1, n)
    for i in range(n - 1):
        a, b = pts[i], pts[i + 1]; d = b - a; L = np.linalg.norm(d) + 1e-6; nr = np.array([-d[1], d[0]]) / L
        poly(m, [a + nr * rs[i], b + nr * rs[i + 1], b - nr * rs[i + 1], a - nr * rs[i]], v); circ(m, a, rs[i], v)
    circ(m, pts[-1], rs[-1], v)
def bez(p0, p1, p2, n=30):
    u = np.linspace(0, 1, n)[:, None]; p0, p1, p2 = map(np.asarray, (p0, p1, p2))
    return (1 - u) ** 2 * p0 + 2 * (1 - u) * u * p1 + u * u * p2
def rrect(m, x0, y0, x1, y1, r, v=255, th=-1):
    if th < 0:
        poly(m, [(x0 + r, y0), (x1 - r, y0), (x1 - r, y1), (x0 + r, y1)], v)
        poly(m, [(x0, y0 + r), (x1, y0 + r), (x1, y1 - r), (x0, y1 - r)], v)
        for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)): circ(m, (cx, cy), r, v)
    else:
        for a, b in (((x0 + r, y0), (x1 - r, y0)), ((x0 + r, y1), (x1 - r, y1)), ((x0, y0 + r), (x0, y1 - r)), ((x1, y0 + r), (x1, y1 - r))):
            line(m, a, b, th, v)
        for cx, cy, a0 in ((x0 + r, y0 + r, 180), (x1 - r, y0 + r, 270), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90)):
            cv2.ellipse(m, (int(cx * S4), int(cy * S4)), (int(r * S4), int(r * S4)), 0, a0, a0 + 90, v, int(th), cv2.LINE_AA, shift=4)

def sstep(a, b, x): u = np.clip((x - a) / (b - a), 0, 1); return u * u * (3 - 2 * u)
def cl(u): return min(1.0, max(0.0, u))

# ---------- engraving ----------
LIGHT = np.array((-0.55, -0.75, 0.62), np.float32); LIGHT /= np.linalg.norm(LIGHT)
def engrave(m8, angle=35, pitch=7.0, dome=30, base=0.0, gain=1.0, bend=0.0, cross=0.72, outline=2.4):
    h_, w_ = m8.shape; m = m8.astype(np.float32) / 255
    dist = cv2.distanceTransform((m8 > 127).astype(np.uint8), cv2.DIST_L2, 5)
    hg = np.sqrt(np.clip(dist / dome, 0, 1)); hg = cv2.GaussianBlur(hg, (0, 0), 1.5)
    gx = cv2.Sobel(hg, cv2.CV_32F, 1, 0, ksize=3) / 8 * dome * 0.7
    gy = cv2.Sobel(hg, cv2.CV_32F, 0, 1, ksize=3) / 8 * dome * 0.7
    nz = 1 / np.sqrt(gx * gx + gy * gy + 1)
    lam = np.clip((-gx * LIGHT[0] - gy * LIGHT[1] + LIGHT[2]) * nz, 0, 1)
    s = np.clip(base + gain * (1 - lam - 0.3) * 1.25, 0, 1)
    yy, xx = np.mgrid[0:h_, 0:w_].astype(np.float32)
    def lines(a, ss):
        a = math.radians(a)
        u = (xx * math.cos(a) + yy * math.sin(a)) / pitch + bend * hg
        p = 0.5 + 0.5 * np.cos(2 * np.pi * u)
        thr = 1 - 0.78 * ss
        return sstep(thr - 0.1, thr + 0.1, p)
    hat = lines(angle, s)
    s2 = np.clip((s - cross) / (1 - cross), 0, 1)
    hat = np.maximum(hat, lines(angle + 68, s2) * (s2 > 0))
    hat *= m
    k = int(2 * outline + 1)
    ero = cv2.erode(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    o = np.clip((m8.astype(np.float32) - ero) / 255, 0, 1)
    return o, hat

NOISE = {}
def noise(h_, w_, seed, sc=40):
    r = np.random.default_rng(seed)
    a = cv2.resize(r.normal(0, 1, (max(2, h_ // sc), max(2, w_ // sc))).astype(np.float32), (w_, h_), interpolation=cv2.INTER_CUBIC)
    return a / (a.std() + 1e-6)

class Spr:
    """Engraved sprite. arr channels: outline ink, hatch ink, occlusion, tint alpha, tint rgb factor (3), reveal order."""
    def __init__(self, w, h, ax, ay, seed=0):
        self.w, self.h, self.ax, self.ay = w, h, ax, ay; self.seed = seed
        self.arr = np.zeros((h, w, 8), np.float32); self.arr[..., 4:7] = 1
    def M(self): return np.zeros((self.h, self.w), np.uint8)
    def shape(self, m8, col=None, wash=0.85, **kw):
        o, hat = engrave(m8, **kw); a = m8.astype(np.float32) / 255
        A = self.arr
        A[..., 0] = A[..., 0] * (1 - a) + o; A[..., 1] = A[..., 1] * (1 - a) + hat
        A[..., 2] = np.maximum(A[..., 2], a)
        if col is not None:
            ta = cv2.GaussianBlur(a, (0, 0), 1.6)
            M = np.float32([[1, 0, 3], [0, 1, 2]]); ta = cv2.warpAffine(ta, M, (self.w, self.h))
            ta = ta * np.clip(wash + 0.12 * noise(self.h, self.w, self.seed + int(a.sum()) % 997, 30), 0, 1)
            c = np.array(col, np.float32) / 255
            A[..., 3] = np.maximum(A[..., 3] * (1 - ta), ta)
            A[..., 4:7] = A[..., 4:7] * (1 - ta[..., None]) + c * ta[..., None]
        else:
            A[..., 3] *= (1 - a)
    def detail(self, m8, v=1.0):
        A = self.arr; A[..., 0] = np.maximum(A[..., 0], m8.astype(np.float32) / 255 * v)
    def order(self, mode="up", amt=0.1, custom=None):
        yy, xx = np.mgrid[0:self.h, 0:self.w].astype(np.float32)
        if custom is not None: o = custom
        elif mode == "up": o = 1 - yy / self.h
        elif mode == "down": o = yy / self.h
        elif mode == "right": o = xx / self.w
        else: o = np.hypot(xx - self.ax, yy - self.ay); o = o / (o.max() + 1e-6)
        o = o + amt * noise(self.h, self.w, self.seed + 5, 14) * 0.5
        o = (o - o.min()) / (o.max() - o.min() + 1e-6)
        self.arr[..., 7] = o; return self

def paste(B, spr, x, y, prog=1.0, rot=0.0, sc=1.0, alpha=1.0):
    if prog <= 0 or alpha <= 0 or sc <= 0.02: return
    arr = spr.arr; ax, ay = spr.ax, spr.ay; sw, sh_ = spr.w, spr.h
    if rot != 0 or sc != 1:
        R = math.hypot(max(ax, sw - ax), max(ay, sh_ - ay)) * sc + 4
        rw = int(min(2 * R, 2 * max(ax, sw - ax) * sc * (1.25 if rot else 1.0) + 8)); rh = int(min(2 * R, 2 * max(ay, sh_ - ay) * sc * (1.25 if rot else 1.0) + 8))
        Mx = cv2.getRotationMatrix2D((ax, ay), rot, sc); Mx[0, 2] += rw / 2 - ax; Mx[1, 2] += rh / 2 - ay
        arr = np.concatenate([cv2.warpAffine(np.ascontiguousarray(arr[..., i:i + 4]), Mx, (rw, rh), flags=cv2.INTER_LINEAR,
                                             borderValue=(0, 0, 0, 0) if i == 0 else (1, 1, 1, 0)) for i in (0, 4)], axis=2)
        ax, ay, sw, sh_ = rw / 2, rh / 2, rw, rh
    x0, y0 = int(round(x - ax)), int(round(y - ay))
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + sw, W), min(y0 + sh_, H)
    if xa >= xb or ya >= yb: return
    A = arr[ya - y0: yb - y0, xa - x0: xb - x0]
    if prog >= 1:
        vo = vh = 1.0; vt = 1.0
    else:
        r = prog * 1.6; od = A[..., 7]
        vo = np.clip((r - od) / 0.08, 0, 1); vh = np.clip((r - 0.5 - od) / 0.08, 0, 1); vt = cl((prog - 0.6) / 0.4)
    occ = A[..., 2] * vo * alpha
    ink = np.maximum(A[..., 0] * vo, A[..., 1] * vh) * alpha
    sl = (slice(ya, yb), slice(xa, xb))
    B.ink[sl] = np.maximum(B.ink[sl] * (1 - occ), ink)
    B.red[sl] *= (1 - occ)
    T = B.tint[sl]; T += (1 - T) * occ[..., None]
    ta = (A[..., 3] * vt * alpha)[..., None]
    T *= 1 - ta * (1 - A[..., 4:7])

class Buf:
    def __init__(self):
        self.ink = np.zeros((H, W), np.float32); self.red = np.zeros((H, W), np.float32)
        self.tint = np.ones((H, W, 3), np.float32)

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
HD = sstep(0.55, 0.75, 0.5 + 0.5 * np.cos(2 * np.pi * (XX + YY) / 6.5)).astype(np.float32)

def put_text(B, s, font, size, cx, y, alpha=1.0, red=False, shade=0, anchor="c"):
    if alpha <= 0: return 0, 0
    tm = tmask(s, font, size); h_, w_ = tm.shape
    x0 = int(round(cx - w_ / 2 if anchor == "c" else (cx - w_ if anchor == "r" else cx))); y0 = int(round(y))
    def put(dst, m, dx, dy, mode):
        xa, ya = max(x0 + dx, 0), max(y0 + dy, 0); xb, yb = min(x0 + dx + w_, W), min(y0 + dy + h_, H)
        if xa >= xb or ya >= yb: return
        src = m[ya - y0 - dy: yb - y0 - dy, xa - x0 - dx: xb - x0 - dx] * alpha
        if mode == "max": np.maximum(dst[ya:yb, xa:xb], src, out=dst[ya:yb, xa:xb])
        elif mode == "hatch":
            dst[ya:yb, xa:xb] = np.maximum(dst[ya:yb, xa:xb], src * HD[ya:yb, xa:xb])
        else: dst[ya:yb, xa:xb] *= (1 - src)
    if shade:
        sh = np.zeros((h_ + shade, w_ + shade), np.float32)
        for k in range(1, shade + 1): np.maximum(sh[k:k + h_, k:k + w_], tm, out=sh[k:k + h_, k:k + w_])
        sh[:h_, :w_] *= (1 - tm)
        # shadow region array bigger: place manually
        hs, ws = sh.shape
        xa, ya = max(x0, 0), max(y0, 0); xb, yb = min(x0 + ws, W), min(y0 + hs, H)
        src = sh[ya - y0: yb - y0, xa - x0: xb - x0] * alpha
        B.ink[ya:yb, xa:xb] = np.maximum(B.ink[ya:yb, xa:xb], src * HD[ya:yb, xa:xb])
    if red:
        put(B.ink, tm, 0, 0, "cut"); put(B.red, tm, 0, 0, "max")
    else:
        put(B.red, tm, 0, 0, "cut"); put(B.ink, tm, 0, 0, "max")
    return w_, h_

# ---------- paper ----------
def make_paper():
    r = np.random.default_rng(62)
    n = cv2.GaussianBlur(r.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.0)
    fib = cv2.blur(r.normal(0, 1, (H, W)).astype(np.float32), (19, 2))
    low = cv2.resize(noise(H // 4, W // 4, 3, 30), (W, H))
    lum = 1 + 0.018 * n / (n.std() + 1e-6) + 0.02 * fib / (fib.std() + 1e-6) + 0.025 * low
    img = PAPER_C[None, None] * lum[..., None]
    # foxing spots
    for _ in range(26):
        cx, cy, rr = r.uniform(0, W), r.uniform(0, H), r.uniform(4, 22)
        g = np.exp(-((XX - cx) ** 2 + (YY - cy) ** 2) / (2 * rr * rr))
        img *= (1 - 0.10 * g[..., None] * np.array((0.2, 0.55, 1.0), np.float32))
    # aged vignette
    d = np.hypot((XX - W / 2) / (W * 0.62), (YY - H / 2) / (H * 0.6))
    img *= (1 - 0.16 * np.clip(d - 0.55, 0, 1) ** 1.3)[..., None] * np.array((1, 0.97, 0.9), np.float32) + \
           (1 - (1 - 0.16 * np.clip(d - 0.55, 0, 1) ** 1.3))[..., None] * 0
    # pressed plate mark (44..1036, 40..1508): inside slightly smoother/lighter, embossed edge
    x0, y0, x1, y1 = 44, 40, 1036, 1508
    inside = ((XX > x0) & (XX < x1) & (YY > y0) & (YY < y1)).astype(np.float32)
    inside = cv2.GaussianBlur(inside, (0, 0), 1.2)
    img = img * (1 + 0.025 * inside[..., None])
    edge = cv2.GaussianBlur(inside, (0, 0), 2.5)
    gx = cv2.Sobel(edge, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(edge, cv2.CV_32F, 0, 1, ksize=3)
    img *= (1 + 0.9 * (gx + gy)[..., None] * 0.5)
    return img
PAPER = make_paper()

# static plate furniture (border rules + running head)
FURN = Buf()
def make_furniture():
    m = np.zeros((H, W), np.uint8)
    rrect(m, 70, 66, 1010, 1482, 2, 255, 2); rrect(m, 80, 76, 1000, 1472, 2, 255, 6)
    for cx, cy in ((80, 76), (1000, 76), (80, 1472), (1000, 1472)):
        circ(m, (cx, cy), 13, 0); circ(m, (cx, cy), 9, 255, 2); circ(m, (cx, cy), 3, 255)
    FURN.ink = m.astype(np.float32) / 255
    put_text(FURN, "THE CURIOUS GARDEN", FELL_SC, 34, 540, 96)
    put_text(FURN, "No. 62", FELL_I, 34, 950, 96, anchor="r")
    put_text(FURN, "Pl. LXII.", FELL_I, 34, 130, 96, anchor="l")
    rl = np.zeros((H, W), np.uint8); line(rl, (300, 146), (780, 146), 2); circ(rl, (540, 146), 5)
    FURN.ink = np.maximum(FURN.ink, rl.astype(np.float32) / 255)
make_furniture()

# ---------- specimens ----------
def pod_sprite(seed=1, L=1.0):
    """Peanut pod lying horizontally: two lobes with waist, beak, net-veined shell."""
    w_, h_ = int(460 * L), int(230 * L); S = Spr(w_, h_, w_ / 2, h_ / 2, seed)
    m = S.M(); cx, cy = w_ / 2, h_ / 2
    ell(m, (cx - 85 * L, cy + 4 * L), (112 * L, 80 * L), 4); ell(m, (cx + 92 * L, cy - 4 * L), (110 * L, 76 * L), -6)
    ell(m, (cx + 5 * L, cy), (60 * L, 62 * L))
    poly(m, [(cx + 190 * L, cy - 30 * L), (cx + 218 * L, cy - 8 * L), (cx + 196 * L, cy + 22 * L)])
    S.shape(m, TAN, angle=25, pitch=6.5 * L + 1.5, dome=45 * L, bend=1.6, cross=0.75)
    # netting: longitudinal ridges following the lobes + cross ribs
    d = S.M(); inner = cv2.erode(m, np.ones((int(14 * L) | 1, int(14 * L) | 1), np.uint8))
    for k in (-2, -1, 0, 1, 2):
        pts = []
        for xx in np.linspace(cx - 190 * L, cx + 195 * L, 50):
            lob = 80 * L if xx < cx - 10 * L else 76 * L
            prof = math.sqrt(max(0.0, 1 - ((xx - (cx - 85 * L if xx < cx + 5 * L else cx + 92 * L)) / (112 * L)) ** 2))
            prof = max(prof, 0.72 if abs(xx - cx - 5 * L) < 40 * L else 0)
            pts.append((xx, cy + k * 0.34 * lob * prof + 3 * L * math.sin(xx * 0.07 + k)))
        pline(d, pts, max(1, 1.5 * L))
    rr = np.random.default_rng(seed)
    for k in (-2, -1, 0, 1):
        for xx in np.arange(cx - 180 * L + (k % 2) * 15 * L, cx + 190 * L, 30 * L):
            y1 = cy + (k * 0.34 + 0.04) * 76 * L; y2 = y1 + 0.3 * 76 * L
            line(d, (xx + rr.uniform(-5, 5) * L, y1), (xx + rr.uniform(-5, 5) * L, y2), max(1, 1.2 * L))
    d = np.minimum(d, inner)
    S.detail(d, 0.55)
    return S

def kernel_sprite(seed=3, L=1.0, half=False):
    w_, h_ = int(230 * L), int(160 * L); S = Spr(w_, h_, w_ / 2, h_ / 2, seed)
    m = S.M(); ell(m, (w_ / 2, h_ / 2), (95 * L, 58 * L), -8)
    S.shape(m, PINK, angle=-20, pitch=6 + L, dome=45 * L, bend=1.2)
    d = S.M()
    pline(d, bez((w_ / 2 - 70 * L, h_ / 2 + 4 * L), (w_ / 2, h_ / 2 - 14 * L), (w_ / 2 + 72 * L, h_ / 2 - 14 * L)), max(1, 2 * L))
    ell(d, (w_ / 2 - 74 * L, h_ / 2 + 6 * L), (10 * L, 7 * L), -8, th=max(1, 2 * L))
    S.detail(d, 0.9); return S

def pea_sprite(seed=5):
    w_, h_ = 500, 190; S = Spr(w_, h_, w_ / 2, h_ / 2, seed)
    m = S.M()
    top = bez((40, 90), (250, 40), (460, 70)); bot = bez((460, 70), (260, 175), (40, 90))
    poly(m, np.vstack([top, bot]))
    S.shape(m, PEAG, angle=15, pitch=7, dome=30, bend=0.8)
    # peas sitting in the open pod
    for i, xx in enumerate(np.linspace(110, 400, 6)):
        yy = 92 - 18 * math.sin((xx - 40) / 420 * math.pi) + 4
        pm = S.M(); circ(pm, (xx, yy), 30); S.shape(pm, (120, 170, 84), angle=40, pitch=6, dome=30, cross=0.55)
    d = S.M(); pline(d, bot[3:-3] - np.array((0, 12)), 2); S.detail(d, 0.7)
    tube(d, [(40, 90), (16, 80), (6, 60)], 4, 3); S.detail(d)
    return S

def bean_sprite(seed=7):
    w_, h_ = 560, 170; S = Spr(w_, h_, w_ / 2, h_ / 2, seed)
    m = S.M()
    top = bez((30, 100), (280, 20), (530, 60)); bot = bez((530, 60), (290, 120), (30, 100))
    poly(m, np.vstack([top, bot]))
    S.shape(m, BEANC, angle=-10, pitch=7, dome=24, bend=0.6)
    d = S.M()
    for xx in np.linspace(110, 460, 5):
        u = (xx - 30) / 500; yy = (1 - u) ** 2 * 100 + 2 * (1 - u) * u * 68 + u * u * 60
        ell(d, (xx, yy - 2), (34, 18), -8 + 18 * u, th=2)
    pline(d, bez((40, 100), (285, 64), (520, 62)), 2)
    S.detail(d, 0.8)
    return S

# ---------- peanut plant ----------
G = 1090  # ground line (plate coords)
STEMS = [((535, G), (430, 850), (300, 770)), ((540, G), (500, 800), (430, 680)), ((545, G), (560, 780), (590, 650)),
         ((548, G), (650, 840), (730, 700)), ((552, G), (720, 920), (840, 810))]
FLOWERS = [(462, G - 92, -12), (628, G - 118, 10), (515, G - 190, -4), (700, G - 62, 18), (388, G - 58, -20)]
TIPS = [(420, G + 150), (650, G + 196), (540, G + 262), (760, G + 120), (330, G + 108)]

def plant_sprite():
    S = Spr(W, 820, 0, 0, 11); oy = G + 20 - 820  # local y = plate y - oy
    def T(p): return (p[0], p[1] - oy)
    st = S.M()
    for a, b, c in STEMS: tube(st, bez(T(a), T(b), T(c), 40), 8, 4)
    S.shape(st, STEMC, angle=80, pitch=6, dome=6, cross=0.7)
    lf = S.M(); veins = S.M()
    for si, (a, b, c) in enumerate(STEMS):
        path = bez(T(a), T(b), T(c), 40)
        for k, u in enumerate((0.42, 0.68, 0.98)):
            i = int(u * 39); p = path[i]; dvec = path[min(i + 1, 39)] - path[max(i - 1, 0)]
            ang = math.atan2(dvec[1], dvec[0]) + (0.9 if (k + si) % 2 else -0.9)
            if u > 0.9: ang = math.atan2(dvec[1], dvec[0])
            dx, dy = math.cos(ang), math.sin(ang)
            pet = [p, (p[0] + dx * 46, p[1] + dy * 46), (p[0] + dx * 96, p[1] + dy * 96)]
            line(veins, pet[0], pet[2], 3)
            for j, (q, rr) in enumerate(((pet[1], 1.0), (pet[2], 1.08))):
                for sgn in (-1, 1):
                    la = ang + sgn * 0.95
                    c0 = (q[0] + math.cos(la) * 40 * rr, q[1] + math.sin(la) * 40 * rr)
                    ell(lf, c0, (42 * rr, 22 * rr), math.degrees(la))
                    line(veins, q, (q[0] + math.cos(la) * 76 * rr, q[1] + math.sin(la) * 76 * rr), 2)
    S.shape(lf, GREEN, angle=38, pitch=6.2, dome=16, bend=0.9, cross=0.6)
    S.detail(np.minimum(veins, cv2.dilate(lf, np.ones((3, 3), np.uint8))), 0.85)
    S.oy = oy
    yy = np.mgrid[0:S.h, 0:S.w][0].astype(np.float32)
    S.order(custom=1 - yy / S.h, amt=0.15)
    return S

def flower_sprite(seed):
    S = Spr(130, 130, 65, 95, seed); cx, cy = 65, 70
    m = S.M(); ell(m, (cx, cy - 6), (40, 36)); S.shape(m, YEL, angle=60, pitch=5.5, dome=14, gain=0.8)
    k = S.M(); ell(k, (cx + 4, cy + 22), (16, 12), 20); poly(k, [(cx - 6, cy + 26), (cx + 6, cy + 28), (cx + 2, cy + 50)])
    S.shape(k, (236, 190, 70), angle=-30, pitch=5, dome=8)
    d = S.M()
    for a in np.linspace(-150, -30, 7):
        r = math.radians(a); line(d, (cx, cy + 8), (cx + math.cos(r) * 30, cy + 8 + math.sin(r) * 32), 1.5)
    d = np.minimum(d, m); S.detail(d, 0.8); return S.order("center")

def peg_sprite(i):
    fx, fy, _ = FLOWERS[i]; tx, ty = TIPS[i]
    x0, y0 = min(fx, tx) - 60, fy - 10; w_, h_ = int(abs(fx - tx) + 120), int(ty - fy + 50)
    S = Spr(w_, h_, fx - x0, fy - y0, 20 + i)
    ctrl = (fx + (tx - fx) * 0.15, fy + (ty - fy) * 0.75)
    path = bez((fx - x0, fy + 20 - y0), (ctrl[0] - x0, ctrl[1] - y0), (tx - x0, ty - y0), 40)
    m = S.M(); tube(m, path, 7.5, 6); S.shape(m, PEGC, angle=0, pitch=5, dome=7, cross=0.7, outline=2.2)
    od = np.full((h_, w_), 1.0, np.float32)
    for k in range(39, -1, -1):
        seg = np.zeros((h_, w_), np.uint8); circ(seg, path[k], 14); od[seg > 0] = k / 39
    S.arr[..., 7] = od; S.tip = (tx, ty); return S

def soil_sprite():
    top, bot = G, 1372; S = Spr(W - 180, bot - top + 30, 0, 0, 31); x0 = 90
    m = S.M(); poly(m, [(0, 12), (S.w, 12), (S.w, S.h), (0, S.h)])
    A = S.arr; a = m.astype(np.float32) / 255
    A[..., 2] = 0
    r = np.random.default_rng(9)
    dots = np.zeros((S.h, S.w), np.uint8)
    n_ = 9000
    xs = r.uniform(0, S.w, n_); ys = 12 + (S.h - 12) * r.uniform(0, 1, n_) ** 0.75
    for x_, y_ in zip(xs, ys):
        circ(dots, (x_, y_), r.uniform(1.0, 2.0))
    det = S.M()
    for k in range(6):
        yb = 60 + k * 58 + r.uniform(-8, 8); pts = [(xx, yb + 6 * math.sin(xx * 0.013 + k)) for xx in np.linspace(0, S.w, 60)]
        for j in range(0, 60, 6): pline(det, pts[j: j + 4], 1.6)
    for _ in range(26):
        ex, ey = r.uniform(20, S.w - 20), r.uniform(50, S.h - 20)
        pm = np.zeros_like(det); ell(pm, (ex, ey), (r.uniform(8, 18), r.uniform(6, 12)), r.uniform(0, 180))
        dots[pm > 0] = 0; det = np.maximum(det, cv2.morphologyEx(pm, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)))
    # ground line + tufts
    line(det, (0, 12), (S.w, 12), 4)
    for _ in range(40):
        gx = r.uniform(10, S.w - 10)
        for b in range(3): line(det, (gx, 12), (gx + r.uniform(-12, 12), 12 - r.uniform(8, 20)), 1.6)
    A[..., 0] = np.maximum(dots, det).astype(np.float32) / 255 * a
    ta = a * np.clip(0.5 + 0.1 * noise(S.h, S.w, 4, 40), 0, 1) * np.clip((YY[:S.h, :S.w] - 8) / 30, 0, 1)
    A[..., 3] = ta; A[..., 4:7] = np.array(UMBER, np.float32) / 255
    S.order("down", 0.2); S.px = x0; S.py = top - 12
    return S

def frame_ring(S_w=330):
    """Inset magnifier ring: paper-white disk with double rule."""
    S = Spr(S_w + 20, S_w + 20, S_w / 2 + 10, S_w / 2 + 10, 41); c = (S_w / 2 + 10, S_w / 2 + 10)
    m = S.M(); circ(m, c, S_w / 2); S.arr[..., 2] = m / 255.0
    d = S.M(); circ(d, c, S_w / 2 - 2, 255, 5); circ(d, c, S_w / 2 - 12, 255, 2); S.detail(d)
    S.arr[..., 3] = m / 255.0 * 0.0
    return S.order("center")

POD = pod_sprite(1, 1.0); POD_S = pod_sprite(2, 0.42); KER = kernel_sprite(3, 0.9); KER_S = kernel_sprite(4, 0.55)
PEA = pea_sprite(); BEAN = bean_sprite(); PLANT = plant_sprite(); FLW = [flower_sprite(50 + i) for i in range(5)]
PEGS = [peg_sprite(i) for i in range(5)]; SOIL = soil_sprite(); RING = frame_ring()
for s_ in (POD, POD_S, KER, KER_S, PEA, BEAN): s_.order("right", 0.12)

# ---------- scenes ----------
def wstart(ln, word):
    for w in words[ln["_w0"]: ln["_w1"]]:
        if word.lower() in w[0].lower(): return w[1] - ln["_s"]
    return 0.0
def wp(ln, lt, word, d=0.4, early=0.15): return cl((lt - wstart(ln, word) + early) / d)

def head(B, lines, y0, lt, size=150, gap=26, start=0.0, step=0.12, maxw=900, instant=False):
    y = y0
    for i, item in enumerate(lines):
        s, red = item if isinstance(item, tuple) else (item, False)
        sz = fit(s, WOOD, size, maxw); h_ = tmask(s, WOOD, sz).shape[0]
        p = 1.0 if instant else eout(cl((lt - start - i * step) / 0.22))
        put_text(B, s, WOOD, sz, 540, y - (1 - p) * 26, alpha=p, red=red, shade=7)
        y += h_ + gap
    return y

def legend(B, s, lt, y=1405):
    put_text(B, s, FELL_I, 44, 540, y, alpha=cl(lt / 0.3 + 1) if lt > 0 else 1)

def label(B, s, x, y, p, size=42, red=False, anchor="c", font=FELL_I, bg=False):
    if p <= 0: return
    yy = y + (1 - eout(p)) * 12
    if bg:
        tm = tmask(s, font, size); h_, w_ = tm.shape
        m = np.zeros((H, W), np.uint8); rrect(m, x - w_ / 2 - 22, yy - 16, x + w_ / 2 + 22, yy + h_ + 18, 6)
        f = m.astype(np.float32) / 255 * cl(p * 2)
        B.ink *= 1 - f; B.red *= 1 - f; B.tint += (1 - B.tint) * f[..., None]
        r = np.zeros((H, W), np.uint8); rrect(r, x - w_ / 2 - 14, yy - 8, x + w_ / 2 + 14, yy + h_ + 10, 4, 255, 2)
        np.maximum(B.ink, r.astype(np.float32) / 255 * cl(p * 2), out=B.ink)
    put_text(B, s, font, size, x, yy, alpha=cl(p), red=red, anchor=anchor)

def dash_arrow(B, pts, p, red=True, th=4):
    m = np.zeros((H, W), np.uint8); pts = np.asarray(pts, np.float32)
    n = len(pts); k = max(2, int(n * cl(p)))
    for i in range(0, k - 1):
        if (i // 2) % 2 == 0: line(m, pts[i], pts[i + 1], th)
    if p >= 0.98:
        a, b = pts[-3], pts[-1]; d = b - a; d /= (np.linalg.norm(d) + 1e-6); nr = np.array((-d[1], d[0]))
        poly(m, [b + d * 6, b - d * 22 + nr * 12, b - d * 22 - nr * 12])
    f = m.astype(np.float32) / 255
    if red: np.maximum(B.red, f, out=B.red)
    else: np.maximum(B.ink, f, out=B.ink)

def hook(B, ln, lt, dur, t):
    head(B, ["PEANUTS", "AREN'T", ("NUTS.", True)], 190, lt, size=150, instant=True)
    rot = 3 * math.sin(t * 1.6); bob = 8 * math.sin(t * 1.3)
    paste(B, POD, 545, 930 + bob, rot=rot, sc=1.75)
    paste(B, KER, 300, 1235, rot=-14, sc=1.1); paste(B, KER, 790, 1250, rot=12, sc=1.1)
    legend(B, "Arachis hypogæa, the Ground-Nut.", 1)

def tease(B, ln, lt, dur, t):
    put_text(B, "and the way it grows is", FELL_I, 64, 540, 200, alpha=1)
    head(B, [("EVEN", False), ("FAKER.", True)], 290, lt, size=170, step=0.2)
    paste(B, SOIL, SOIL.px, SOIL.py, prog=1)
    paste_plant(B, 0.55, cl(0.4 + lt / 0.9), dx=0, dy=0)
    q = eout(cl((lt - 0.3) / 0.5))
    if q > 0:
        put_text(B, "?", WOOD, 330, 540, G + 40 + (1 - q) * 120, alpha=q, red=True, shade=9)
    legend(B, "Fig. 1. Habit of the plant.", lt)

def paste_plant(B, sc, prog, dx=0, dy=0):
    # plant sprite anchored at ground centre (545, G)
    S = PLANT; ay = G - S.oy
    S.ax, S.ay = 545, ay
    paste(B, S, 545 + dx, G + dy, prog=prog, sc=sc)

def family(B, ln, lt, dur, t):
    head(B, [("A LEGUME.", True)], 190, lt, size=130)
    label(B, "family Fabaceae ~ the Pea & Bean tribe", 540, 350, cl(lt / 0.3 + 0.5), size=46)
    rows = [(POD, 560, "peanut", "Arachis, the Pea-nut"), (PEA, 850, "peas", "Pisum, the Pea"), (BEAN, 1110, "beans", "Phaseolus, the Bean")]
    for k, (S, y, word, lab) in enumerate(rows):
        p = wp(ln, lt, word, 0.45, 0.45) if k > 0 else cl((lt - 0.05) / 0.6)
        if S is POD: paste(B, S, 470, y, prog=p, sc=0.9)
        else: paste(B, S, 450, y, prog=p, sc=1.0)
        label(B, lab, 470, y + 100 if S is not POD else y + 120, cl((p - 0.6) / 0.4), size=40)
    # vermilion brace on the right: "COUSINS"
    pb = cl((lt - wstart(ln, "peas") - 0.1) / 0.6)
    if pb > 0:
        m = np.zeros((H, W), np.uint8)
        pts = np.vstack([bez((800, 560), (860, 560), (860, 700)), bez((860, 700), (860, 860), (900, 875)),
                         bez((900, 875), (860, 890), (860, 1050)), bez((860, 1050), (860, 1210), (800, 1210))])
        k = int(len(pts) * pb); pline(m, pts[:max(2, k)], 5)
        np.maximum(B.red, m.astype(np.float32) / 255, out=B.red)
        if pb > 0.9:
            for i, ch in enumerate("KIN"):
                put_text(B, ch, WOOD, 60, 950, 800 + i * 68, red=True, alpha=cl((pb - 0.9) / 0.1))
    legend(B, "Fig. 2. Cousins of the Pod.", lt)

def plant_base(B, lt, flowers=1.0, wilt=0.0):
    paste(B, SOIL, SOIL.px, SOIL.py)
    paste_plant(B, 1.0, 1.0)

def flower(B, ln, lt, dur, t):
    put_text(B, "FIG. I.", FELL_SC, 60, 540, 186, red=True)
    head(B, ["IT BLOOMS."], 262, lt, size=120)
    paste(B, SOIL, SOIL.px, SOIL.py)
    paste_plant(B, 1.0, cl(0.25 + lt / 1.0))
    pf = lt - wstart(ln, "yellow") + 0.2
    for i, (fx, fy, r) in enumerate(FLOWERS):
        p = cl((pf - i * 0.12) / 0.45)
        if p > 0: paste(B, FLW[i], fx, fy + 25, prog=1, sc=back(p) * 1.0, rot=r)
    lab_p = wp(ln, lt, "above", 0.5)
    label(B, "above ground", 860, 1000, lab_p, size=44, red=True)
    pp = wp(ln, lt, "pollinate", 0.5, 0.2)
    if pp > 0:
        m = np.zeros((H, W), np.uint8)
        ang = np.linspace(0, 2 * math.pi * 0.85 * pp, 40)
        pts = np.stack([628 + 150 * np.cos(ang - 1.2), G - 160 + 70 * np.sin(ang - 1.2)], 1)
        pline(m, pts, 4); np.maximum(B.red, m.astype(np.float32) / 255, out=B.red)
        label(B, "self-pollinating", 790, 770, cl((pp - 0.4) / 0.4), size=44, red=True, bg=True)
    legend(B, "Fig. 3. Flowers above the ground.", lt)

def peg(B, ln, lt, dur, t):
    put_text(B, "FIG. II.", FELL_SC, 60, 540, 186, red=True)
    head(B, [("IT DIVES.", False)], 262, lt, size=120)
    paste(B, SOIL, SOIL.px, SOIL.py); paste_plant(B, 1.0, 1.0)
    w = eout(cl(lt / 0.8))
    for i, (fx, fy, r) in enumerate(FLOWERS):
        paste(B, FLW[i], fx, fy + 25 + w * 6, sc=1 - 0.55 * w, rot=r, alpha=1 - 0.6 * w)
    pg = lt - wstart(ln, "peg") + 0.3
    for i in range(5):
        p = cl((pg - i * 0.22) / 1.6)
        if p > 0: paste(B, PEGS[i], FLOWERS[i][0], FLOWERS[i][1], prog=min(1.0, p * 0.62 + 0.001) if p < 1 else 1)
    ps = wp(ln, lt, "peg", 0.4)
    label(B, "the PEG", 220, 1000, ps, size=50, red=True)
    if ps > 0: dash_arrow(B, bez((230, 1056), (250, 1110), (345, 1118), 18), ps)
    pd = wp(ln, lt, "soil", 0.5, 0.3)
    label(B, "into the soil", 800, 1250, pd, size=46, red=True, bg=True)
    legend(B, "Fig. 4. The peg goes to ground.", lt)

def pods_state(B, lt, grow):
    paste(B, SOIL, SOIL.px, SOIL.py); paste_plant(B, 1.0, 1.0)
    for i, (fx, fy, r) in enumerate(FLOWERS): paste(B, FLW[i], fx, fy + 31, sc=0.45, rot=r, alpha=0.4)
    for i in range(5): paste(B, PEGS[i], FLOWERS[i][0], FLOWERS[i][1])
    for i, (tx, ty) in enumerate(TIPS):
        g = cl((grow - i * 0.15) / 0.8)
        if g > 0: paste(B, POD_S, tx + 40 * eout(g), ty + 4, sc=0.25 + 0.75 * back(g, 1.2), rot=[8, -6, 4, -10, 12][i])

def pods(B, ln, lt, dur, t):
    put_text(B, "FIG. III.", FELL_SC, 60, 540, 186, red=True)
    head(B, [("IT SWELLS.", False)], 262, lt, size=120)
    pods_state(B, lt, (lt - wstart(ln, "swells") + 0.2) / 1.0)
    pi = wp(ln, lt, "inside", 0.5, 0.35)
    if pi > 0:
        s = back(pi, 1.3)
        dash_arrow(B, bez((690, G + 200), (800, 1000), (800, 820), 16), cl(pi * 1.4))
        paste(B, RING, 800, 640, sc=s * 0.95)
        paste(B, KER_S, 745, 625, sc=s * 1.25, rot=-20); paste(B, KER_S, 860, 650, sc=s * 1.25, rot=15)
        label(B, "the peanuts", 800, 400, cl((pi - 0.5) / 0.5), size=44, red=True, bg=True)
    pu = wp(ln, lt, "underground", 0.5, 0.4)
    label(B, "underground", 250, 1290, pu, size=46, red=True, bg=True)
    legend(B, "Fig. 5. Pods ripen beneath the soil.", lt)

def payoff(B, ln, lt, dur, t):
    head(B, ["IT BURIES ITS", ("OWN FRUIT.", True)], 200, lt, size=120, step=0.18, gap=22)
    pods_state(B, lt, 9)
    # vermilion circle around the buried pods
    p = cl((lt - wstart(ln, "fruit")) / 0.5)
    if p > 0:
        m = np.zeros((H, W), np.uint8); ang = np.linspace(-2.6, -2.6 + 2 * math.pi * 1.04 * p, 60)
        pts = np.stack([545 + 310 * np.cos(ang), G + 165 + 118 * np.sin(ang)], 1); pline(m, pts, 6)
        np.maximum(B.red, m.astype(np.float32) / 255, out=B.red)
    legend(B, "Geocarpy: fruit made in the earth.", lt)

SW_X0, SW_X1, SW_Y = 330, 750, 780
def end(B, ln, lt, dur, t):
    head(B, ["SOUNDS", "FAKE?"], 210, lt, size=150, step=0.1)
    c = ln["scene"].get("click_at", 0.45); k = eout(cl((lt - c) / 0.3))
    m = np.zeros((H, W), np.uint8)
    rrect(m, 200, SW_Y - 100, 880, SW_Y + 100, 100, 255, 5); rrect(m, 216, SW_Y - 84, 864, SW_Y + 84, 84, 255, 2)
    fill = np.zeros((H, W), np.uint8); rrect(fill, 222, SW_Y - 78, 858, SW_Y + 78, 78)
    np.maximum(B.ink, m.astype(np.float32) / 255, out=B.ink)
    np.maximum(B.ink, fill.astype(np.float32) / 255 * HD * 0.8 * (1 - k), out=B.ink)
    if k > 0:
        B.tint *= 1 - (fill.astype(np.float32) / 255 * k * 0.45)[..., None] * (1 - np.array(YEL, np.float32) / 255)
    put_text(B, "FAKE", WOOD, 64, 380, SW_Y + 160, alpha=1 - 0.6 * k)
    if k > 0.5:
        mm = np.zeros((H, W), np.uint8); line(mm, (290, SW_Y + 204), (290 + 180 * cl((k - 0.5) / 0.4), SW_Y + 180), 6)
        np.maximum(B.red, mm.astype(np.float32) / 255, out=B.red)
    put_text(B, "TRUE", WOOD, 64, 700, SW_Y + 160, alpha=0.35 + 0.65 * k, red=k > 0.5)
    kx = SW_X0 + (SW_X1 - SW_X0) * k
    paste(B, POD, kx, SW_Y, sc=0.6, rot=-6 + 12 * k)
    put_text(B, "It's true.", FELL_I, 110, 540, 1090, alpha=cl((lt - c - 0.2) / 0.3), red=True)
    put_text(B, "Follow for more.", FELL_I, 70, 540, 1240, alpha=cl((lt - c - 0.45) / 0.3))
    legend(B, "Sounds fake? It's true.", lt)

SCENES = {"hook": hook, "tease": tease, "family": family, "flower": flower, "peg": peg, "pods": pods,
          "payoff": payoff, "end": end}

# ---------- narration + music ----------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32)
G3 = 196.0
def nt(semi): return G3 * 2 ** (semi / 12)
_P = {}
def piano(semi, dur=1.2, bright=1.0):
    k = (semi, dur, bright)
    if k not in _P:
        tt = np.arange(int(dur * SR)) / SR; f = nt(semi)
        s = sum(np.sin(2 * np.pi * f * h * tt * (1 + 0.0004 * h * h)) / h ** (1.6 / bright) * np.exp(-tt * (3 + h * 1.2)) for h in range(1, 7))
        s[:60] *= np.linspace(0, 1, 60); _P[k] = s.astype(np.float32)
    return _P[k]
_B = {}
def mbox(semi):
    if semi not in _B:
        tt = np.arange(int(1.4 * SR)) / SR; f = nt(semi)
        s = np.sin(2 * np.pi * f * tt) * np.exp(-tt * 3.5) + 0.3 * np.sin(2 * np.pi * f * 4.2 * tt) * np.exp(-tt * 14)
        s[:30] *= np.linspace(0, 1, 30); _B[semi] = s.astype(np.float32)
    return _B[semi]
BPM = 150; BEAT = 60 / BPM; BAR = 3 * BEAT
CH = [(0, 4, 7), (5, 9, 12), (2, 7, 11), (0, 4, 7), (-3, 4, 9), (2, 5, 9), (2, 6, 9), (0, 4, 7)]
BASSN = [-12, -7, -10, -12, -15, -10, -10, -12]
MEL = [[24, 28, 31], [33, 31, 29], [26, 31, 35], [31, 28, 24], [28, 33, 31], [29, 26, 33], [30, 33, 36], [35, 31, 28]]
for b in range(int(total / BAR) + 1):
    t0 = b * BAR; ci = b % 8
    place(music, t0, piano(BASSN[ci], 1.0), 0.30)
    for j in (1, 2):
        for sm in CH[ci]: place(music, t0 + j * BEAT, piano(sm + 12, 0.5), 0.07)
    for j, sm in enumerate(MEL[ci]):
        place(music, t0 + j * BEAT + 0.01, mbox(sm), 0.13)
def rustle(at, gain=0.16):
    nn = int(0.5 * SR); tt = np.arange(nn) / SR
    z = np.random.default_rng(int(at * 997)).normal(0, 1, nn).astype(np.float32)
    z = z - np.convolve(z, np.ones(5) / 5, mode="same")
    env = np.sin(np.pi * np.clip(tt / 0.42, 0, 1)) ** 1.5 * (0.6 + 0.4 * np.abs(np.sin(tt * 90)))
    place(music, max(0.0, at - 0.2), z * env, gain)
hook_hit(music, 0.36)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]
    if i > 0: rustle(s0 - 0.05); whoosh(music, s0 - 0.05, 0.06, 0.4)
    if ln["scene"]["type"] == "end":
        c = s0 + ln["scene"].get("click_at", 0.45)
        place(music, c, tone(1600, 0.05, 90, (1,)), 0.22)
        for j, sm in enumerate((24, 28, 31, 36)): place(music, c + 0.12 + j * 0.08, mbox(sm), 0.24)
write_audio(voice, music, work + "_audio.wav", music_gain=0.5, duck=0.45)

# ---------- composition ----------
def scene_img(t, ln):
    lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]
    B = Buf(); B.ink[:] = FURN.ink; B.red[:] = FURN.red
    SCENES[ln["scene"]["type"]](B, ln, lt, dur, t)
    img = PAPER * B.tint
    img = img * (1 - B.red[..., None] * 0.92) + VERM * (B.red[..., None] * 0.92)
    img = img * (1 - B.ink[..., None] * 0.94) + INKC * (B.ink[..., None] * 0.94)
    # slow push-in (plate only)
    z = 1 + 0.02 * ease(cl(lt / max(dur, 0.5)))
    if z > 1.0005:
        M = np.float32([[z, 0, (1 - z) * 540], [0, z, (1 - z) * 760]])
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return img

TR = 0.42
def page_turn(old, new, u):
    xe = int(W * (1 - ease(u)))
    out = old.copy()
    if xe < W:
        out[:, xe:] = new[:, : W - xe]
        xs = np.arange(W, dtype=np.float32)
        sh = np.exp(-np.clip(xe - xs, 0, None) / 50) * (xs < xe) * 0.45
        out[:, :xe] *= (1 - sh[:xe])[None, :, None]
        cw = 46; a, b = xe, min(W, xe + cw)
        if b > a:
            g = np.linspace(1, 0, b - a, dtype=np.float32) ** 1.5
            out[:, a:b] = out[:, a:b] * (1 - 0.55 * g[None, :, None]) + np.array((250, 243, 226), np.float32) * (0.55 * g[None, :, None])
            out[:, a:a + 2] *= 0.75
    return out

groups = caption_groups(words, 3)
CAP_Y = 1572
def caption(img, t):
    gi, g = group_at(groups, words, t)
    if g is None: return img
    ws = [words[i][0] for i in g]; size = 72
    while sum(tmask(w, CAPF, size).shape[1] for w in ws) + 24 * (len(ws) - 1) > W - 220 and size > 44: size -= 4
    wl = [tmask(w, CAPF, size).shape[1] for w in ws]
    tw = sum(wl) + 24 * (len(ws) - 1); x = (W - tw) / 2
    y0, y1 = CAP_Y - 18, CAP_Y + 112
    card = np.zeros((H, W), np.uint8); rrect(card, x - 44, y0, x + tw + 44, y1, 8)
    rule = np.zeros((H, W), np.uint8); rrect(rule, x - 34, y0 + 10, x + tw + 34, y1 - 10, 4, 255, 2)
    cf = card.astype(np.float32)[..., None] / 255
    sh = cv2.GaussianBlur(np.roll(np.roll(card, 8, 0), 6, 1).astype(np.float32) / 255, (0, 0), 5)[..., None]
    img = img * (1 - 0.3 * sh)
    img = img * (1 - cf) + INKC * cf
    rf = rule.astype(np.float32)[..., None] / 255
    img = img * (1 - rf * 0.8) + np.array((214, 196, 160), np.float32) * rf * 0.8
    for i, w, ww in zip(g, ws, wl):
        on = words[i][1] <= t < words[i][2]
        m = tmask(w, CAPF, size); h_, w_ = m.shape
        yy = int(CAP_Y + (92 - h_) / 2 + (10 if h_ < 45 else 0)); xx = int(x)
        if on:
            hl = np.zeros((H, W), np.uint8); rrect(hl, x - 12, CAP_Y - 4, x + ww + 12, CAP_Y + 98, 6)
            hf = hl.astype(np.float32)[..., None] / 255
            img = img * (1 - hf) + VERM * hf
        reg = img[yy: yy + h_, xx: xx + w_]
        col = np.array((255, 246, 226), np.float32)
        reg[:] = reg * (1 - m[..., None]) + col * m[..., None]
        x += ww + 24
    return img

def frame(t, fi):
    lines = spec["lines"]; ln = active_line(spec, t) or lines[0]; i = lines.index(ln)
    img = scene_img(t, ln)
    ph = (t - (ln["_s"] - 0.12)) / TR if i > 0 else 9
    if ph < 1:
        old = scene_img(t, lines[i - 1]); img = page_turn(old, img, ph)
    if t > total - 0.3:
        a = ease((t - (total - 0.3)) / 0.3)
        img = img * (1 - a) + scene_img(lines[0]["_s"], lines[0]) * a
    img = caption(img, t)
    y = H - 40; pw = int((W - 120) * t / total)
    cv2.line(img, (60, y), (W - 60, y), (196, 182, 150), 4, cv2.LINE_AA)
    cv2.line(img, (60, y - 9), (60, y + 9), tuple(INKC.tolist()), 3); cv2.line(img, (W - 60, y - 9), (W - 60, y + 9), tuple(INKC.tolist()), 3)
    if pw > 1:
        cv2.line(img, (60, y), (60 + pw, y), tuple(VERM.tolist()), 6, cv2.LINE_AA)
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
