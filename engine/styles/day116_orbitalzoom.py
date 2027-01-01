"""Day 116 — ORBITAL ZOOM style (you can't see the Great Wall from space).
The whole video is the live feed of an EARTH-IMAGING SATELLITE CONSOLE (unlike day 17's planet weather HUD, day 40's
survey chart and day 70's radar map): one continuous, seamless powers-of-two zoom over procedural satellite imagery.
- the ground: a fictional arid mountain country generated per level from one world function (fractal value-noise
  height in metres with self-similar slopes, a ridge that carries the wall, moisture, terraced farm fields in the
  valleys), hill-shaded by a low north-west sun; 12 pre-rendered levels (300 m .. 614 km tall, 1728x3072 each) are
  blended on the fly so the camera can pull from 200 m to 400 km without a cut;
- the wall: drawn into every level with true sub-pixel coverage (about 6 m wide, sunlit top, cast-shadow side,
  watch-towers every 400 m, crenels up close) in stone that matches the land, so it physically melts into the
  terrain as the pixel size grows past its width: the video shows the fact instead of claiming it;
- high up: cloud decks, blue atmospheric haze, a faint lat/lon grid, a live scale bar and an altitude counter;
- HUD: thin white corner brackets, orange target reticle with lock ticks and a signal meter, Chakra Petch titles on
  smoked-glass plates, Share Tech Mono telemetry; comms-log card for the quote; telephoto viewfinder for the lens
  scene; a small Earth over a grey lunar horizon for the Moon payoff;
- cuts: DATA GLITCH (row-band shears + RGB split + scan flash);
- captions: smoked plate with a thin orange rule, white Chakra Petch words, active word on an orange chip;
  progress = orange timeline scrubber with tick marks;
- ending: HUD segmented toggle FAKE | TRUE, reticle slides across and locks onto TRUE; last frames dissolve into frame 0.
Music: original D-minor telemetry bed at 96 bpm (sub drone, soft plucked arpeggio, muted kick), data blips, rising
sweep on the climb, glitch zaps on cuts, lock-on chime at the end.
Usage: python3 engine/styles/day116_orbitalzoom.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]
os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

HUD = (238, 242, 238); ORA = (255, 140, 40); CYA = (120, 222, 232); PLATE = (8, 12, 16); RED = (255, 76, 60)
CAP_Y = 1620

# ================= terrain world =================
LH, LW = 3072, 1728
E0 = 300.0; NL = 12
WALL_W = 6.0

def hsh(ix, iy, seed):
    h = (ix.astype(np.int64) * 73856093) ^ (iy.astype(np.int64) * 19349663) ^ (seed * 83492791)
    h = (h * 0x5bd1e995) & 0xffffffff; h ^= h >> 15
    h = (h * 0x27d4eb2d) & 0xffffffff; h ^= h >> 13
    return ((h & 0xffffff).astype(np.float32) / 16777216.0)

def vnoise(xs, ys, lam, seed):
    """Value noise in [-0.5,0.5] on the grid xs (W,) x ys (H,) (world metres), separable interpolation."""
    u = xs / lam; v = ys / lam
    ix = np.floor(u).astype(np.int64); iy = np.floor(v).astype(np.int64)
    fx = (u - ix).astype(np.float32); fy = (v - iy).astype(np.float32)
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy)
    x0, y0 = ix.min(), iy.min()
    gx = np.arange(x0, ix.max() + 2); gy = np.arange(y0, iy.max() + 2)
    L = hsh(gx[None, :], gy[:, None], seed)                       # lattice values
    cx = ix - x0; cy = iy - y0
    A = L[:, cx] * (1 - fx)[None, :] + L[:, cx + 1] * fx[None, :]  # (ny, W)
    out = A[cy, :] * (1 - fy)[:, None] + A[cy + 1, :] * fy[:, None]
    return out - 0.5

def vnoise(xs, ys, lam, seed):
    """Rotated value noise in [-0.5,0.5]: lattice of hashes, rotated per seed, bicubic lookup via cv2.remap."""
    ang = (seed * 2.399963) % (2 * math.pi); c, s_ = math.cos(ang), math.sin(ang)
    off = hsh(np.array([seed]), np.array([1]), 5)[0] * 1000
    u = (xs[None, :] * c - ys[:, None] * s_) / lam + off
    v = (xs[None, :] * s_ + ys[:, None] * c) / lam + off
    u0, v0 = math.floor(u.min()) - 2, math.floor(v.min()) - 2
    nu, nv = int(math.ceil(u.max())) - u0 + 3, int(math.ceil(v.max())) - v0 + 3
    L = hsh(np.arange(u0, u0 + nu)[None, :], np.arange(v0, v0 + nv)[:, None], seed)
    out = cv2.remap(L, (u - u0).astype(np.float32), (v - v0).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return np.clip(out, 0, 1) - 0.5

def vnoise1(xs, lam, seed):
    u = xs / lam; ix = np.floor(u).astype(np.int64); f = u - ix; f = f * f * (3 - 2 * f)
    a = hsh(ix, np.zeros_like(ix), seed); b = hsh(ix + 1, np.zeros_like(ix), seed)
    return a * (1 - f) + b * f - 0.5

def path_y(xs, px, lmin=12):
    """Wall centreline y(x) in metres (fractal meander)."""
    y = np.zeros_like(xs)
    lam = 160000.0
    while lam >= lmin:
        w = np.clip(lam / px / 2 - 1, 0, 1)
        if w > 0: y += w * vnoise1(xs, lam, 900 + int(math.log2(lam))) * min(0.09 * lam, 9000)
        lam /= 2
    return y - PATH0

PATH0 = 0.0
_xs0 = np.array([0.0]); PATH0 = float(path_y(_xs0, 0.01)[0]); PATH0R = 0.0; PATH0R = float(path_y(_xs0, 0.01, 4000)[0] + PATH0)

OCT = [0.4 * 2 ** j for j in range(23)]

def level(k):
    E = E0 * 2 ** k; px = E / LH
    xs = (np.arange(LW) - LW / 2 + 0.5) * px; ys = (np.arange(LH) - LH / 2 + 0.5) * px
    h = np.zeros((LH, LW), np.float32)
    for j, lam in enumerate(OCT):
        w = np.clip(lam / px / 2 - 1, 0, 1)
        if w <= 0: continue
        amp = min(0.17 * lam, 2400.0)
        n = vnoise(xs, ys, lam, 11 + j)
        if 1500 <= lam <= 40000:                      # ridged octaves -> mountain crests and valley networks
            r_ = 1 - np.abs(2 * n); n = r_ * r_ - 0.36; amp *= 1.2
        h += w * amp * n
    # wall path + ridge
    py = path_y(xs, px)
    dpy = np.gradient(py, px)
    cs = 1 / np.sqrt(1 + dpy ** 2)
    d = (ys[:, None] - py[None, :]) * cs[None, :]                      # signed distance across wall (m)
    pr = path_y(xs, px, 4000) + PATH0 - PATH0R                         # smooth path for the ridge
    dr = ys[:, None] - pr[None, :]
    h += 1000 * np.exp(-(dr / 3200) ** 2) + 110 * np.exp(-(np.clip(d, -2000, 2000) / 300) ** 2) + 10 * np.exp(-(d / 30) ** 2)
    # moisture
    m = np.zeros_like(h)
    for j, lam in enumerate([800, 1600, 3200, 6400, 12800, 25600, 51200, 102400, 204800]):
        w = np.clip(lam / px / 2 - 1, 0, 1)
        if w > 0: m += w * vnoise(xs, ys, lam, 300 + j) * (0.6 if lam < 5000 else 1.0)
    # hillshade
    gy_, gx_ = np.gradient(h, px)
    nz = 1 / np.sqrt(gx_ ** 2 + gy_ ** 2 + 1)
    lx, ly, lz = -0.55, -0.55, 0.63
    sh = np.clip((-gx_ * lx - gy_ * ly + lz) * nz, 0, 1.2)
    hn = h / 2600.0
    C = lambda c: np.array(c, np.float32)
    low, mid, high, peak, green = C((128, 120, 84)), C((178, 152, 108)), C((132, 110, 90)), C((214, 208, 198)), C((86, 104, 58))
    t1 = np.clip((hn + 0.9) / 1.2, 0, 1)[..., None]; t2 = np.clip((hn - 0.3) / 0.8, 0, 1)[..., None]; t3 = np.clip((hn - 1.4) / 0.4, 0, 1)[..., None]
    col = low * (1 - t1) + mid * t1
    col = col * (1 - t2) + high * t2
    col = col * (1 - t3) + peak * t3
    geo = np.zeros_like(h)
    for j, lam in enumerate([1200, 4800, 19200, 76800]):
        w = np.clip(lam / px / 2 - 1, 0, 1)
        if w > 0: geo += w * vnoise(xs, ys, lam, 700 + j)
    gt = np.clip(geo * 2.2 + 0.5, 0, 1)[..., None]
    col = col * (1 - 0.45 * gt) + C((168, 112, 78)) * 0.45 * gt          # red-brown loess patches
    veg = np.clip((m - 0.05 - np.clip(hn + 0.2, 0, 2) * 0.5) * 2.4, 0, 0.6)[..., None]
    col = col * (1 - veg) + green * veg
    img = col * (0.30 + 0.9 * sh[..., None]) + C((16, 22, 34)) * (1 - np.clip(sh, 0, 1))[..., None] * 0.5
    # ---- the wall (sub-pixel coverage) ----
    def cov(dist, half):
        return np.clip((half + px / 2 - np.abs(dist)) / px, 0, min(1.0, 2 * half / px))
    wall_top = cov(d, WALL_W / 2)
    shadow = cov(d - (WALL_W / 2 + 2.0), 2.0)
    img = img * (1 - shadow[..., None] * 0.45)
    wcol = C((176, 164, 140))
    sideband = cov(d - WALL_W / 2 + 0.8, 0.8)
    img = img * (1 - wall_top[..., None]) + wcol * wall_top[..., None]
    img = img * (1 - sideband[..., None] * 0.35)
    # towers every 400 m along x
    tx = xs - 400 * np.round(xs / 400)
    tcov = np.clip((6 + px / 2 - np.abs(tx)) / px, 0, min(1, 12 / px))[None, :] * cov(d, 6.5)
    tsh = np.clip((6 + px / 2 - np.abs(tx - 2.5)) / px, 0, min(1, 12 / px))[None, :] * cov(d - 9, 3)
    img = img * (1 - tsh[..., None] * 0.5)
    img = img * (1 - tcov[..., None]) + C((188, 176, 150)) * tcov[..., None]
    if px < 0.6:   # crenels on the outer edge
        cr = ((np.mod(xs, 2.4) < 1.2)[None, :]) & (np.abs(d - (WALL_W / 2 - 0.35)) < 0.35)
        img[cr] = img[cr] * 0.62
        pav = (np.abs(d) < WALL_W / 2 - 0.8) & (np.mod(xs, 1.1) < 0.08)[None, :]
        img[pav] = img[pav] * 0.92
    img = cv2.GaussianBlur(img, (0, 0), 0.55)
    # clouds (separate alpha channel)
    c = np.zeros_like(h)
    if E > 8000:
        for j, lam in enumerate([1800, 3600, 7200, 14400, 28800, 57600, 115200, 230400]):
            w = np.clip(lam / px / 2 - 1, 0, 1)
            if w > 0: c += w * vnoise(xs, ys, lam, 500 + j) * (0.35 if lam < 8000 else 0.6 if lam < 30000 else 1.0)
        dist = np.sqrt(xs[None, :] ** 2 + ys[:, None] ** 2)
        c = np.clip((c - 0.22) * 2.2, 0, 1) ** 1.5 * np.clip(dist / 60000 - 0.3, 0, 1)
        c = cv2.GaussianBlur(c, (0, 0), 2.0)
    return np.clip(img, 0, 255).astype(np.uint8), (c * 255).astype(np.uint8)

CACHE = work + "_levels"
LEV = []
def load_levels():
    os.makedirs(CACHE, exist_ok=True)
    for k in range(NL):
        fi = os.path.join(CACHE, f"L{k}.npz")
        if os.path.exists(fi):
            z = np.load(fi); LEV.append((z["i"], z["c"]))
        else:
            im, c = level(k); np.savez(fi, i=im, c=c); LEV.append((im, c)); print("level", k, flush=True)

def view(Vh, haze=True):
    """Satellite view of height Vh metres, centred on the wall. Returns float32 HxWx3."""
    Vh = float(np.clip(Vh, E0 * 0.62, E0 * 2 ** (NL - 1)))
    k = int(np.clip(math.ceil(math.log2(Vh / E0) - 1e-9), 0, NL - 1))
    def warp(kk):
        E = E0 * 2 ** kk; s = (Vh / H) / (E / LH)      # level px per output px
        M = np.float32([[s, 0, LW / 2 - s * W / 2], [0, s, LH / 2 - s * H / 2]])
        im = cv2.warpAffine(LEV[kk][0], M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
        cl = cv2.warpAffine(LEV[kk][1], M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
        return im.astype(np.float32), cl.astype(np.float32) / 255
    im, cl = warp(k)
    if k + 1 < NL:
        Ek = E0 * 2 ** k; u = (Vh / Ek - 0.86) / 0.14           # blend into the next level before switching
        if u > 0:
            im2, cl2 = warp(k + 1); u = ease(u); im = im * (1 - u) + im2 * u; cl = cl * (1 - u) + cl2 * u
    if haze:
        a_c = float(np.clip(math.log10(max(Vh, 1) / 15000) / 1.2, 0, 1)) * 0.8
        if a_c > 0: im = im * (1 - cl[..., None] * a_c) + 246 * cl[..., None] * a_c
        hz = float(np.clip(math.log10(max(Vh, 1) / 5000) / 2.0, 0, 1))
        if hz > 0: im = im * (1 - 0.32 * hz) + np.array((120, 150, 190), np.float32) * 0.32 * hz
    return im

# ================= type helpers =================
_FC = {}
def font(k, s):
    s = int(s); key = (k, s)
    if key not in _FC:
        fn = {"cp": "ChakraPetch-Bold.ttf", "cs": "ChakraPetch-SemiBold.ttf", "mono": "ShareTechMono-Regular.ttf", "raj": "Rajdhani-Bold.ttf"}[k]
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
def text(img, s, k, size, x, y, col, a=1.0, maxw=0, anchor="m"):
    size = fit(s, k, size, maxw); m, ox, oy = tmask(s, k, size)
    if anchor == "l": x = x + font(k, size).getlength(s) / 2
    if anchor == "r": x = x - font(k, size).getlength(s) / 2
    stamp(img, m, x + ox, y + oy, col, a)
    return font(k, size).getlength(s)

_RR = {}
def rr_mask(w, h, r):
    w, h, r = int(max(2, w)), int(max(2, h)), int(max(1, min(r, w // 2, h // 2)))
    key = (w, h, r)
    if key not in _RR:
        S = 3; im = Image.new("L", (w * S, h * S), 0)
        ImageDraw.Draw(im).rounded_rectangle([0, 0, w * S - 1, h * S - 1], radius=r * S, fill=255)
        _RR[key] = np.asarray(im.resize((w, h), Image.LANCZOS), np.float32) / 255
    return _RR[key]
def rect(img, x0, y0, x1, y1, col, a=1.0):
    x0, y0, x1, y1 = int(max(0, x0)), int(max(0, y0)), int(min(W, x1)), int(min(H, y1))
    if x1 > x0 and y1 > y0: img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + np.array(col, np.float32) * a
def line(img, pts, col, w=3, a=1.0, closed=False):
    P = np.asarray(pts, np.float32)
    x0, y0 = int(P[:, 0].min() - w - 3), int(P[:, 1].min() - w - 3)
    x1, y1 = int(P[:, 0].max() + w + 4), int(P[:, 1].max() + w + 4)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.polylines(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], closed, 255, max(1, int(round(w))), cv2.LINE_AA, 2)
    stamp(img, m.astype(np.float32) / 255, x0, y0, col, a)
def circle(img, x, y, r, col, w=3, a=1.0, fill=False):
    R = int(r + w + 3); m = np.zeros((2 * R + 1, 2 * R + 1), np.uint8)
    cv2.circle(m, (R * 4, R * 4), int(r * 4), 255, -1 if fill else max(1, int(w)), cv2.LINE_AA, 2)
    stamp(img, m.astype(np.float32) / 255, x - R, y - R, col, a)

def plate(img, x0, y0, x1, y1, a=0.62, accent=ORA):
    rect(img, x0, y0, x1, y1, PLATE, a)
    rect(img, x0, y0, x0 + 8, y1, accent, 0.95)
def title(img, lines_, y0, lt, at=0.0, size=116, gap=1.18, cols=None, maxw=940):
    """Smoked-glass title plates, each line wipes in left->right."""
    y = y0
    for i, s in enumerate(lines_):
        sz = fit(s, "cp", size, maxw); tw = font("cp", sz).getlength(s)
        p = 1.0 if at < 0 else eout((lt - at - 0.09 * i) / 0.28)
        if p > 0:
            x0 = 540 - tw / 2 - 34; x1 = 540 + tw / 2 + 34
            plate(img, x0, y - sz * 0.62, x0 + (x1 - x0) * p, y + sz * 0.62)
            if p > 0.5:
                text(img, s, "cp", sz, 540, y, (cols or {}).get(i, HUD), min(1, (p - 0.5) * 3))
        y += sz * gap

def seq(lt, a, d): return float(np.clip((lt - a) / max(d, 1e-6), 0, 1))
def nice(v):
    e = 10 ** math.floor(math.log10(v)); f = v / e
    return (1 if f < 2 else 2 if f < 5 else 5) * e
def fmt_m(v):
    return f"{v / 1000:g} KM" if v >= 1000 else f"{v:g} M"

# ================= HUD pieces =================
def brackets(img, a=0.9):
    L = 70; m = 46
    for (x, y, dx, dy) in ((m, m + 60, 1, 1), (W - m, m + 60, -1, 1), (m, 1500, 1, -1), (W - m, 1500, -1, -1)):
        line(img, [(x, y + dy * L), (x, y), (x + dx * L, y)], HUD, 4, a)

def topbar(img, t, label="ORBITAL IMAGER"):
    text(img, label, "mono", 34, 70, 74, HUD, 0.85, anchor="l")
    if int(t * 2) % 2 == 0: circle(img, W - 190, 74, 10, RED, fill=True)
    text(img, "LIVE", "mono", 34, W - 70, 74, HUD, 0.85, anchor="r")

def alt_of(Vh): return Vh * 0.866
def alt_str(a):
    return f"{a / 1000:,.1f} KM" if a >= 1000 else f"{a:,.0f} M"

def telemetry(img, Vh, a=1.0):
    plate(img, 56, 1330, 470, 1478, 0.6 * a, ORA)
    text(img, "ALTITUDE", "raj", 32, 86, 1362, ORA, a, anchor="l")
    text(img, alt_str(alt_of(Vh)), "mono", 74, 84, 1432, HUD, a, anchor="l")
    # scale bar
    px = Vh / H; L = nice(px * 300); lpx = L / px
    x1 = W - 80; x0 = x1 - lpx; y = 1440
    plate(img, x0 - 30, 1356, x1 + 24, 1478, 0.6 * a, CYA)
    rect(img, x0, y - 5, x1, y + 5, HUD, a); rect(img, x0, y - 5, x0 + lpx / 2, y + 5, PLATE, a * 0.8)
    rect(img, x0 - 2, y - 16, x0 + 2, y + 16, HUD, a); rect(img, x1 - 2, y - 16, x1 + 2, y + 16, HUD, a)
    text(img, fmt_m(L), "mono", 40, (x0 + x1) / 2, 1394, HUD, a)

def grid(img, Vh, a=0.16):
    px = Vh / H; g = nice(px * 260); gp = g / px
    off_x = (W / 2) % gp; off_y = (H / 2) % gp
    x = off_x
    while x < W: rect(img, x - 1, 0, x + 1, H, CYA, a); x += gp
    y = off_y
    while y < H: rect(img, 0, y - 1, W, y + 1, CYA, a); y += gp

def reticle(img, x, y, s, col, t, lock=1.0, label=None, a=1.0, lost=False):
    s = s * (1 + 0.25 * (1 - lock)); L = s * 0.35
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        cx, cy = x + dx * s, y + dy * s
        line(img, [(cx, cy - dy * L), (cx, cy), (cx - dx * L, cy)], col, 5, a)
    for k in range(4):
        ang = k * math.pi / 2; r0, r1 = s * 0.18, s * 0.42
        line(img, [(x + r0 * math.cos(ang), y + r0 * math.sin(ang)), (x + r1 * math.cos(ang), y + r1 * math.sin(ang))], col, 3, a * 0.8)
    if label:
        tw = font("raj", 38).getlength(label)
        plate(img, x - s, y - s - 64, x - s + tw + 40, y - s - 12, 0.82 * a, col)
        text(img, label, "raj", 38, x - s + 22, y - s - 38, HUD, a, anchor="l")

def meter(img, x, y, v, a=1.0, label="VISIBILITY"):
    text(img, label, "raj", 32, x, y, HUD, a, anchor="l")
    for k in range(10):
        on = v * 10 > k + 0.02
        c = ORA if on else (70, 76, 80)
        if on and v < 0.25: c = RED
        rect(img, x + k * 30, y + 26, x + k * 30 + 22, y + 52, c, a * (1 if on else 0.7))

def wall_vis(Vh):
    px = Vh / H
    return float(np.clip(WALL_W / px / 3, 0, 1))   # ~1 while the wall is >= 3 screen px wide

# ================= timing =================
LINES = spec["lines"]
voice, words, total = narrate(spec, lead=0.08)
def kw(ln, word, after=0):
    for i in range(ln["_w0"] + after, ln["_w1"]):
        if word.lower() in words[i][0].lower().strip(".,?!\"'"): return words[i][1] - ln["_s"]
    return 0.0
def wt(ln, k): return words[min(ln["_w0"] + k, ln["_w1"] - 1)][1] - ln["_s"]
def dur(ln): return ln["_se"] - ln["_s"]
SC = {ln["scene"]["type"]: ln for ln in LINES}
def line_at(t):
    cur = LINES[0]
    for ln in LINES:
        if ln["_s"] <= t: cur = ln
    return cur

def lerp_log(a, b, u): return math.exp(math.log(a) + (math.log(b) - math.log(a)) * u)
V_HOOK0, V_HOOK1, V_TEASE1, V_ISS = 260.0, 1500.0, 9000.0, 462000.0

# ================= scenes =================
def s_hook(lt, t, ln):
    Vh = lerp_log(V_HOOK0, V_HOOK1, ease(lt / dur(ln)) ** 1.3)
    img = view(Vh); grid(img, Vh, 0.08)
    reticle(img, 540, 960, 150, ORA, t, 1.0, "TARGET: GREAT WALL")
    title(img, ["YOU CAN'T SEE", "THE GREAT WALL", "FROM SPACE."], 300, lt, -1, 116, cols={2: ORA})
    telemetry(img, Vh); meter(img, 90, 1250, wall_vis(Vh))
    return img

def s_tease(lt, t, ln):
    Vh = lerp_log(V_HOOK1, V_TEASE1, ease(lt / dur(ln)))
    img = view(Vh); grid(img, Vh, 0.1)
    reticle(img, 540, 960, 150 - 40 * ease(lt / dur(ln)), ORA, t, 1.0, "TRACKING")
    title(img, ["NOT WITH", "YOUR OWN EYES."], 300, lt, 0.02, 112)
    tm = kw(ln, "moon") - 0.1
    if lt > tm:
        p = eout((lt - tm) / 0.3)
        plate(img, 250, 650, 250 + 580 * p, 760, 0.7, CYA)
        if p > 0.6: text(img, "THE MOON STORY?", "cp", 70, 540, 705, CYA)
        text(img, "WAIT FOR IT", "raj", 46, 540, 800, HUD, seq(lt, kw(ln, "wait") - 0.05, 0.2))
    telemetry(img, Vh); meter(img, 90, 1250, wall_vis(Vh))
    return img

def s_climb(lt, t, ln):
    u = ease(min(1, lt / (dur(ln) * 0.82)))
    Vh = lerp_log(V_TEASE1, V_ISS, u)
    img = view(Vh); grid(img, Vh, 0.12)
    vis = wall_vis(Vh); lost = vis < 0.08
    reticle(img, 540, 960, 110 + 30 * u, RED if lost else ORA, t, 1.0 - 0.6 * u,
            "TARGET LOST" if lost else "TRACKING", a=1.0 if not lost or int(t * 4) % 2 else 0.55, lost=lost)
    title(img, ["SPACE STATION"], 300, lt, 0.02, 104)
    ta = kw(ln, "400") - 0.1
    if lt > ta:
        p = eout((lt - ta) / 0.3)
        plate(img, 540 - 330 * p, 400, 540 + 330 * p, 560, 0.7, ORA)
        text(img, "~400 KM UP", "cp", 118, 540, 480, ORA, min(1, p * 1.5))
    telemetry(img, Vh); meter(img, 90, 1250, vis)
    if lost:
        plate(img, 300, 1110, 780, 1170, 0.8, RED); text(img, "WALL < 1 PIXEL WIDE", "raj", 40, 548, 1140, HUD, 0.95)
    return img

def s_quote(lt, t, ln):
    Vh = V_ISS * (1 + 0.04 * lt)
    img = view(Vh) * 0.5 + np.array(PLATE, np.float32) * 0.5
    grid(img, Vh, 0.08)
    text(img, "COMMS LOG", "raj", 44, 100, 300, ORA, 1, anchor="l")
    text(img, "SHENZHOU 5 · OCT 2003", "mono", 44, 100, 352, HUD, 0.9, anchor="l")
    rect(img, 100, 384, 980, 388, ORA, 0.9)
    text(img, "CHINA'S FIRST ASTRONAUT:", "raj", 52, 100, 450, CYA, seq(lt, kw(ln, "first") - 0.1, 0.2), anchor="l")
    q = ["\"I DID NOT", "SEE OUR", "GREAT WALL.\""]
    tq = kw(ln, "i", after=6) - 0.3
    nchar = int(max(0, lt - tq) * 26)
    y = 600
    for s in q:
        vis = s[:max(0, nchar)]; nchar -= len(s)
        if vis:
            text(img, vis, "cp", 128, 100, y, HUD, 1, anchor="l")
            if 0 < len(vis) < len(s) and int(t * 6) % 2 == 0:
                cw = font("cp", 128).getlength(vis); rect(img, 100 + cw + 8, y - 50, 100 + cw + 34, y + 52, ORA, 1)
        y += 150
    # waveform strip
    for k in range(60):
        amp = abs(math.sin(k * 0.7 + t * 9) * math.sin(k * 0.23 + t * 3)) * 70 * (1 if lt > tq else 0.2)
        rect(img, 100 + k * 14.6, 1150 - amp, 100 + k * 14.6 + 8, 1150 + amp, CYA, 0.7)
    telemetry(img, Vh, 0.8)
    return img

def s_why(lt, t, ln):
    u = ease(min(1, lt / 0.9))
    Vh = lerp_log(V_ISS, 1400.0, u) if lt < 0.9 else 1400.0 * (1 + 0.05 * (lt - 0.9))
    img = view(Vh)
    tn = kw(ln, "narrow") - 0.1; tm = kw(ln, "materials") - 0.1
    title(img, ["LONG. BUT NARROW."], 300, lt, tn, 104)
    if lt > tn:   # width callout across the wall
        p = eout((lt - tn) / 0.35)
        line(img, [(540, 960 - 150 * p), (540, 960 - 30)], ORA, 4); line(img, [(540, 960 + 150 * p), (540, 960 + 30)], ORA, 4)
        line(img, [(500, 960 - 30), (580, 960 - 30)], ORA, 4); line(img, [(500, 960 + 30), (580, 960 + 30)], ORA, 4)
    if lt > tm:   # colour swatches: wall vs land
        p = eout((lt - tm) / 0.35)
        cw_ = img[950:970, 520:560].reshape(-1, 3).mean(0)
        land = img[850:925, 300:780].reshape(-1, 3).mean(0)
        y0 = 1090
        for i, (lab, c) in enumerate((("WALL", cw_), ("LAND", land))):
            x0 = 150 + i * 470
            plate(img, x0, y0, x0 + 310 * p, y0 + 180, 0.75, CYA)
            if p > 0.6:
                rect(img, x0 + 30, y0 + 30, x0 + 150, y0 + 150, tuple(c), 1)
                line(img, [(x0 + 30, y0 + 30), (x0 + 150, y0 + 30), (x0 + 150, y0 + 150), (x0 + 30, y0 + 150)], HUD, 2, 0.8, True)
                text(img, lab, "raj", 50, x0 + 170, y0 + 90, HUD, 1, anchor="l")
        if p > 0.8: text(img, "≈", "cp", 120, 540, y0 + 86, ORA)
        plate(img, 200, 440, 880, 540, 0.7, CYA); text(img, "IT MATCHES THE LAND", "cp", 60, 540, 490, CYA, min(1, p * 2), maxw=640)
    telemetry(img, Vh)
    return img

def s_lens(lt, t, ln):
    img = view(V_ISS) * 0.55
    zl = ease(seq(lt, 0.25, 1.4))
    Vz = lerp_log(V_ISS, 6000.0, zl)
    inner = view(Vz)
    R = 360; cx, cy = 540, 820
    yy, xx = np.ogrid[0:H, 0:W]
    m = np.clip((R - np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)) / 3, 0, 1)[..., None].astype(np.float32)
    vign = (1 - 0.6 * np.clip(np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / R, 0, 1) ** 3)[..., None]
    img = img * (1 - m) + inner * vign * m
    circle(img, cx, cy, R, HUD, 6, 0.95); circle(img, cx, cy, R + 24, HUD, 2, 0.5)
    for k in range(36):
        ang = k * math.pi / 18 + zl * 1.2; r0 = R + 30; r1 = R + (52 if k % 3 == 0 else 42)
        line(img, [(cx + r0 * math.cos(ang), cy + r0 * math.sin(ang)), (cx + r1 * math.cos(ang), cy + r1 * math.sin(ang))], HUD, 3, 0.7)
    mm = int(50 + 750 * zl)
    plate(img, 380, 1360, 700, 1450, 0.7, ORA); text(img, f"{mm} MM", "mono", 66, 540, 1405, HUD)
    title(img, ["ZOOM LENS"], 250, lt, 0.02, 104)
    tt = kw(ln, "tough") - 0.15
    if lt > tt:
        p = eout((lt - tt) / 0.3); bx = 160 * (1.6 - 0.6 * p)
        line(img, [(cx - bx, cy - 40), (cx + bx, cy - 40), (cx + bx, cy + 40), (cx - bx, cy + 40)], ORA, 4, 0.5 + 0.5 * (int(t * 5) % 2), True)
        plate(img, 540 - 380 * p, 1195, 540 + 380 * p, 1285, 0.8, ORA)
        if p > 0.5: text(img, "STILL TOUGH TO SPOT", "cp", 64, 540, 1240, HUD)
    return img

STARS = [(np.random.default_rng(900 + k).uniform(0, W), np.random.default_rng(1900 + k).uniform(0, 1250), np.random.default_rng(2900 + k).uniform(1, 3.2)) for k in range(140)]
def earth_disc(r, rot):
    S = 2 * r + 8; yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    nx = (xx - S / 2) / r; ny = (yy - S / 2) / r; rr = nx ** 2 + ny ** 2
    inside = rr < 1; nz = np.sqrt(np.clip(1 - rr, 0, 1))
    lat = np.arcsin(np.clip(-ny, -1, 1)); lon = np.arctan2(nx, nz) + rot
    X = lon * 2000.0; Y = lat * 2000.0
    xs_ = X.ravel(); ys_ = Y.ravel()
    def n2(lam, seed):
        u = xs_ / lam; v = ys_ / lam; ix = np.floor(u).astype(np.int64); iy = np.floor(v).astype(np.int64)
        fx = u - ix; fy = v - iy; fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy)
        a = hsh(ix, iy, seed); b = hsh(ix + 1, iy, seed); c = hsh(ix, iy + 1, seed); d = hsh(ix + 1, iy + 1, seed)
        return ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy - 0.5).reshape(S, S)
    land = n2(900, 1) + 0.5 * n2(450, 2) + 0.25 * n2(220, 3)
    cl = n2(500, 7) + 0.5 * n2(250, 8) + 0.3 * n2(120, 9)
    col = np.where((land > 0.08)[..., None], np.array((150, 140, 96), np.float32), np.array((30, 76, 150), np.float32))
    col = np.where((land > 0.3)[..., None], np.array((110, 118, 76), np.float32), col)
    c = np.clip((cl + 0.02) * 3.2, 0, 1)[..., None]
    col = col * (1 - c) + 245 * c
    light = np.clip(nx * -0.55 + ny * -0.35 + nz * 0.76, 0, 1)[..., None]
    col = col * (0.12 + 0.95 * light)
    rim = np.clip(1 - nz, 0, 1)[..., None] ** 3
    col = col * (1 - rim * 0.5) + np.array((120, 180, 255), np.float32) * rim * 0.5
    a = np.clip((1 - np.sqrt(rr)) * r / 1.5, 0, 1)
    return col, a

def s_moon(lt, t, ln):
    img = np.zeros((H, W, 3), np.float32) + np.array((4, 6, 12), np.float32)
    for (x, y, s) in STARS:
        tw_ = 0.55 + 0.45 * math.sin(t * 2 + x)
        circle(img, x, y, s * 0.6, (220, 228, 240), fill=True, a=tw_ * 0.8)
    er = int(120 + 18 * ease(lt / dur(ln)))
    col, a = earth_disc(er, t * 0.08)
    S = col.shape[0]; x0 = 540 - S // 2; y0 = 880 - S // 2
    reg = img[y0:y0 + S, x0:x0 + S]; reg[:] = reg * (1 - a[..., None]) + col * a[..., None]
    # lunar horizon
    yy = np.arange(H, dtype=np.float32)[:, None]; xx = np.arange(W, dtype=np.float32)[None, :]
    hor = 1330 + 0.00018 * (xx - 540) ** 2 + 10 * np.sin(xx / 70)
    gm = np.clip(yy - hor, 0, 1)
    rng = np.random.default_rng(3)
    g = 96 + 40 * np.clip((yy - 1330) / 600, 0, 1) * 0
    moon = np.zeros((H, W, 3), np.float32) + np.array((108, 106, 104), np.float32) * (0.75 + 0.35 * np.clip((hor + 80 - yy) / 80 + 0.6, 0, 1))[..., None]
    img = img * (1 - gm[..., None]) + moon * gm[..., None]
    for k in range(18):
        cx = rng.uniform(0, W); cy = rng.uniform(1400, 1900); rx = rng.uniform(20, 80)
        cv2.ellipse(img, (int(cx), int(cy)), (int(rx), int(rx * 0.28)), 0, 0, 360, (70, 69, 68), -1, cv2.LINE_AA)
        cv2.ellipse(img, (int(cx), int(cy + rx * 0.06)), (int(rx * 0.9), int(rx * 0.2)), 0, 180, 360, (140, 138, 134), 3, cv2.LINE_AA)
    reticle(img, 540, 880, er + 40, RED, t, 1.0, "SEARCHING: HUMAN-MADE OBJECTS", lost=True)
    title(img, ["FROM THE MOON?"], 280, lt, 0.02, 116)
    tn = kw(ln, "no") - 0.1
    if lt > tn:
        p = eout((lt - tn) / 0.3)
        plate(img, 90, 1150 - 70, 90 + 900 * p, 1150 + 70, 0.75, RED)
        if p > 0.5: text(img, "NONE VISIBLE. AT ALL.", "cp", 84, 540, 1150, HUD, maxw=820)
    topbar(img, t, "LUNAR SURFACE CAM")
    return img

def s_end(lt, t, ln):
    img = view(V_ISS) * 0.42 + np.array(PLATE, np.float32) * 0.45
    grid(img, V_ISS, 0.08)
    tc = wt(ln, 2) - 0.12
    u = ease(seq(lt, tc, 0.35))
    title(img, ["SOUNDS FAKE?"], 360, lt, 0.02, 128)
    x0, x1, y0, y1 = 150, 930, 760, 960
    plate(img, x0, y0, x1, y1, 0.8, CYA)
    line(img, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], HUD, 3, 0.8, True)
    rect(img, 539, y0 + 20, 541, y1 - 20, HUD, 0.5)
    fa = 1 - 0.7 * u; tr = 0.35 + 0.65 * u
    text(img, "FAKE", "cp", 100, 345, 862, RED if u < 0.5 else (120, 110, 110), fa)
    text(img, "TRUE", "cp", 100, 735, 862, CYA if u > 0.5 else (140, 150, 150), tr)
    if u > 0.5: line(img, [(250, 862), (440, 862)], RED, 8, 0.9)
    rx = 345 + 390 * u
    reticle(img, rx, 860, 120 - 20 * u, ORA if u < 0.95 else CYA, t, u, "LOCKED" if u > 0.95 else None)
    tl = tc + 0.2
    if lt > tl:
        p = eout((lt - tl) / 0.3)
        plate(img, 540 - 330 * p, 1080, 540 + 330 * p, 1230, 0.75, CYA)
        if p > 0.5: text(img, "IT'S TRUE.", "cp", 118, 540, 1155, CYA)
    tf = wt(ln, 4) - 0.1
    if lt > tf: text(img, "FOLLOW FOR MORE", "raj", 64, 540, 1330, HUD, seq(lt, tf, 0.25))
    return img

SCN = {"hook": s_hook, "tease": s_tease, "climb": s_climb, "quote": s_quote, "why": s_why, "lens": s_lens, "moon": s_moon, "end": s_end}

# ================= music =================
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(116)
BPM = 96; BT = 60 / BPM
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def pluck(at, m_, g=0.03, d=0.5):
    x = np.arange(int(d * SR)) / SR; f = mf(m_)
    s = (np.sin(2 * np.pi * f * x) + 0.35 * np.sin(4 * np.pi * f * x) + 0.15 * np.sin(6 * np.pi * f * x)) * np.exp(-x * 7) * np.minimum(1, x * 400)
    place(music, at, s.astype(np.float32), g)
def kick(at, g=0.12):
    x = np.arange(int(0.3 * SR)) / SR
    s = np.sin(2 * np.pi * np.cumsum(45 + 90 * np.exp(-x * 30)) / SR) * np.exp(-x * 9)
    place(music, at, s.astype(np.float32), g)
def blip(at, f=2200, g=0.03, d=0.06):
    x = np.arange(int(d * SR)) / SR; place(music, at, (np.sin(2 * np.pi * f * x) * np.exp(-x * 50)).astype(np.float32), g)
def zap(at, g=0.05):
    x = np.arange(int(0.18 * SR)) / SR; f = 3000 * np.exp(-x * 18) + 200
    s = np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)) * np.exp(-x * 14) * 0.5 + rngm.normal(0, 0.3, len(x)) * np.exp(-x * 30)
    place(music, at, s.astype(np.float32), g)
# drone
tt = np.arange(n) / SR
music += (np.sin(2 * np.pi * mf(38) * tt) * 0.05 + np.sin(2 * np.pi * mf(45) * tt) * 0.025 + np.sin(2 * np.pi * mf(50) * tt * 1.003) * 0.015).astype(np.float32) \
         * (0.8 + 0.2 * np.sin(2 * np.pi * 0.1 * tt)).astype(np.float32)
CH = [[62, 65, 69], [58, 62, 65], [65, 69, 72], [60, 64, 67]]   # Dm Bb F C
k_ = 0
while k_ * BT < total + BT:
    tb = k_ * BT; bar = (k_ // 4) % 4
    kick(tb, 0.10 if k_ % 2 == 0 else 0.06)
    for e in range(4):
        m_ = CH[bar][[0, 1, 2, 1][e]] + (12 if (k_ + e) % 7 == 0 else 0)
        pluck(tb + e * BT / 4, m_, 0.022 if e else 0.03)
    if k_ % 4 == 0: pluck(tb, CH[bar][0] - 24, 0.08, 1.6)
    k_ += 1
for at in np.arange(0.7, total, 1.3): blip(at + rngm.uniform(0, 0.4), rngm.choice([1800, 2200, 2600]), 0.014)
hook_hit(music, 0.34); blip(0.02, 1600, 0.05, 0.12)
for i, ln in enumerate(LINES):
    if i > 0: whoosh(music, ln["_s"], 0.09, 0.35); zap(ln["_s"] - 0.02, 0.05)
cl_ = SC["climb"]; a0 = int(cl_["_s"] * SR); L_ = int(dur(cl_) * 0.82 * SR); x = np.arange(L_) / SR
sw = np.sin(2 * np.pi * np.cumsum(200 + 1400 * (x / x[-1]) ** 2) / SR) * 0.03 * np.minimum(1, x / 0.3)
music[a0:a0 + L_] += sw[: max(0, min(L_, n - a0))].astype(np.float32)
qt = SC["quote"]
for k in range(8): blip(qt["_s"] + kw(qt, "i", after=6) + k * 0.12, 1400, 0.012, 0.03)
en = SC["end"]; te = en["_s"] + wt(en, 2) + 0.2
for k, m_ in enumerate((74, 77, 81, 86)): pluck(te + k * 0.07, m_, 0.06, 1.2)
blip(te, 2600, 0.05, 0.15)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.42)

# ================= captions / progress =================
groups = caption_groups(words, 3)
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 72
    def width(sz): return sum(font("cp", sz).getlength(w_) for w_ in ws) + 24 * (len(ws) - 1)
    while width(size) > 860 and size > 44: size -= 4
    tw = width(size); bw = int(tw + 90); bh = int(size * 1.75)
    x0 = int(540 - bw / 2); y0 = int(CAP_Y - bh / 2)
    rect(img, x0, y0, x0 + bw, y0 + bh, PLATE, 0.78); rect(img, x0, y0, x0 + bw, y0 + 5, ORA, 0.95)
    x = 540 - tw / 2
    for i, w_ in zip(g, ws):
        wl = font("cp", size).getlength(w_); act = words[i][1] <= t < words[i][2]
        if act: rect(img, x - 12, CAP_Y - size * 0.6, x + wl + 12, CAP_Y + size * 0.62, ORA, 1.0)
        m, ox, oy = tmask(w_, "cp", size)
        stamp(img, m, x + ox + wl / 2, CAP_Y + 2 + oy, PLATE if act else HUD)
        x += wl + 24

def progress(img, t):
    pr = min(1.0, t / total); y0 = 1872
    rect(img, 60, y0 - 2, 1020, y0 + 2, HUD, 0.35)
    for k in range(25): rect(img, 60 + k * 40 - 1, y0 - 9, 60 + k * 40 + 1, y0 - 3, HUD, 0.4)
    px = 60 + 960 * pr
    rect(img, 60, y0 - 4, px, y0 + 4, ORA, 1.0)
    rect(img, px - 3, y0 - 14, px + 3, y0 + 14, ORA, 1.0)

# ================= frame =================
def glitch(img, lt, seed):
    u = 1 - lt / 0.3
    r = np.random.default_rng(seed)
    out = img.copy()
    for _ in range(7):
        y0 = int(r.uniform(0, H - 80)); hh = int(r.uniform(20, 140)); dx = int(r.uniform(-90, 90) * u)
        out[y0:y0 + hh] = np.roll(out[y0:y0 + hh], dx, axis=1)
    sh = int(14 * u)
    if sh: out[..., 0] = np.roll(out[..., 0], sh, 1); out[..., 2] = np.roll(out[..., 2], -sh, 1)
    yl = int(H * (lt / 0.3)); rect(out, 0, yl - 3, W, yl + 3, HUD, 0.5 * u)
    return out

def frame_img(t, fi):
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    img = SCN[ln["scene"]["type"]](lt, t, ln)
    if ln["scene"]["type"] != "moon":
        brackets(img); topbar(img, t)
    if i > 0 and lt < 0.3: img = glitch(img, lt, fi)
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
    load_levels()
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
