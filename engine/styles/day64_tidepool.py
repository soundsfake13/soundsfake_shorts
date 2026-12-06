"""Day 64 — TIDEPOOL-MOSAIC style (starfish have no brain and no blood).
A living glass-smalti mosaic of a rock pool, seen through moving water:
- every scene is painted flat (half resolution) in a jewel sea palette, gently refracted by a ripple field, then
  laid onto a fixed field of irregular VORONOI glass tiles (~15 px, staggered jittered seeds) — each tile takes the
  colour under it, snapped toward the smalti palette, with its own tone/hue jitter;
- glass tiles: bevel lit from the upper left, a glossy specular spot per tile, dark grout;
- water caustics are evaluated per tile, so light shimmer runs across the mosaic as tiles brightening and dimming;
- the sea star is a procedural five-arm shape with cream tubercle tiles; organs/systems are laid in as tile lines
  (gold nerve ring + radial nerves with travelling pulses, turquoise water canals with flowing droplets, red eye spots,
  pink everted stomach spreading over a mussel), a lost arm drifts away and regrows;
- cuts are RIPPLE WAVES: a bright ring of tiles expands from the star's centre, re-laying the floor with the new scene;
- type: Bowlby One cream titles with a navy rim and a gold drop (like inlaid glass letters), Young Serif labels;
  captions on a navy panel, active word on a gold tile block; progress bar made of small square tiles;
- ending: a tile slider FAKE -> TRUE whose knob is a little sea star; the frame ripples back into the hook.
Music: original C-major-pentatonic kalimba/marimba bed over a soft pad, lapping-water noise, bubble plips,
glassy tile clinks on each cut.
Usage: python3 engine/styles/day64_tidepool.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]
voice, words, total = narrate(spec, lead=0.08)

def cl(u): return max(0.0, min(1.0, u))
def C(*rgb): return tuple(int(v) for v in rgb)

# ---------------------------------------------------------------- palette (smalti)
DEEP = C(9, 44, 60); TEAL = C(20, 90, 106); TEAL2 = C(28, 120, 128); TURQ = C(43, 179, 177); AQUA = C(150, 232, 222)
SAND = C(226, 196, 138); SAND2 = C(184, 150, 100); SLATE = C(46, 60, 70); SLATE2 = C(82, 96, 104)
ORANGE = C(243, 124, 36); ORANGE2 = C(252, 166, 64); RUST = C(176, 64, 24); DRUST = C(104, 36, 22)
CREAM = C(255, 238, 205); GOLD = C(250, 204, 60); RED = C(228, 34, 46); PINK = C(246, 172, 188); PINK2 = C(214, 112, 146)
GREEN = C(58, 146, 86); GREEN2 = C(28, 94, 64); MUSSEL = C(34, 40, 72); MUSSEL2 = C(76, 92, 140)
NAVY = C(14, 26, 46); WHITE = C(250, 250, 244); PURPLE = C(118, 62, 138); CORAL = C(240, 92, 84)
PAL = np.array([DEEP, TEAL, TEAL2, TURQ, AQUA, SAND, SAND2, SLATE, SLATE2, ORANGE, ORANGE2, RUST, DRUST, CREAM, GOLD,
                RED, PINK, PINK2, GREEN, GREEN2, MUSSEL, MUSSEL2, NAVY, WHITE, PURPLE, CORAL], np.float32)

# ---------------------------------------------------------------- voronoi tile field (full res)
S = 15.0
rng = np.random.default_rng(64)
GX, GY = int(W / S) + 3, int(H / S) + 3
jit = rng.uniform(-0.32, 0.32, (GY, GX, 2))
SEEDX = (np.arange(GX)[None, :] - 1 + 0.5 + jit[..., 0] + 0.5 * (np.arange(GY)[:, None] % 2)) * S
SEEDY = (np.arange(GY)[:, None] - 1 + 0.5 + jit[..., 1]) * S + 0 * SEEDX
NCELL = GX * GY
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
ci = np.floor(xx / S).astype(np.int32) + 1; cj = np.floor(yy / S).astype(np.int32) + 1
d1 = np.full((H, W), 1e9, np.float32); d2 = np.full((H, W), 1e9, np.float32); LAB = np.zeros((H, W), np.int32)
for oj in (-1, 0, 1):
    for oi in (-2, -1, 0, 1, 2):
        jj = np.clip(cj + oj, 0, GY - 1); ii = np.clip(ci + oi, 0, GX - 1)
        sx = SEEDX[jj, ii].astype(np.float32); sy = SEEDY[jj, ii].astype(np.float32)
        d = np.hypot(xx - sx, yy - sy)
        lab = jj * GX + ii
        closer = d < d1
        d2 = np.where(closer, d1, np.minimum(d2, d))
        LAB = np.where(closer, lab, LAB); d1 = np.where(closer, d, d1)
        del d
E = d2 - d1                                         # ~2x distance to the tile edge
GROUT = np.clip(1 - (E - 2.2) / 1.6, 0, 1).astype(np.float32)
hgt = np.clip((E - 2.2) / 9.0, 0, 1); hgt = hgt * hgt * (3 - 2 * hgt)
gy_, gx_ = np.gradient(hgt)
SHADE = (0.93 + 0.55 * (-gx_ - gy_) * 2.2 + 0.07 * hgt).astype(np.float32)
CX = SEEDX.ravel().astype(np.float32); CY = SEEDY.ravel().astype(np.float32)
SPEC = np.exp(-(((xx - CX[LAB]) + 0.22 * S) ** 2 + ((yy - CY[LAB]) + 0.26 * S) ** 2) / (0.17 * S) ** 2).astype(np.float32) * hgt
GROUT_COL = np.array((22, 28, 30), np.float32)
del d1, d2, ci, cj, gy_, gx_, hgt
LAB2 = LAB[::2, ::2].ravel()                         # half-res sampling labels
CNT = np.maximum(np.bincount(LAB2, minlength=NCELL), 1).astype(np.float32)
crng = np.random.default_rng(7)
TONE = (1 + crng.normal(0, 0.055, NCELL)).astype(np.float32)
HUE = crng.normal(0, 6, (NCELL, 3)).astype(np.float32)
CELL_R = crng.random(NCELL).astype(np.float32)

def tessellate(paint, mult):
    """paint: half-res uint8 RGB; mult: per-cell brightness (NCELL,). Returns full-res float RGB."""
    p = paint.reshape(-1, 3).astype(np.float32)
    col = np.stack([np.bincount(LAB2, p[:, c], NCELL) for c in range(3)], 1) / CNT[:, None]
    dd = ((col[:, None, :] - PAL[None]) ** 2).sum(2); near = PAL[dd.argmin(1)]
    snap = np.clip(1 - np.sqrt(dd.min(1)) / 90, 0, 1)[:, None] * 0.8
    col = col * (1 - snap) + near * snap
    col = (col + HUE) * (TONE * mult)[:, None]
    img = col[LAB] * SHADE[..., None]
    img += SPEC[..., None] * (60 + 70 * np.clip(mult - 1, 0, 1)[LAB][..., None])
    img = img * (1 - GROUT[..., None]) + GROUT_COL * GROUT[..., None]
    return img

# ---------------------------------------------------------------- half-res painting helpers (coords in full res)
HW, HH = W // 2, H // 2
def P(pts): return (np.asarray(pts, np.float64) * 0.5 * 16).round().astype(np.int32)
def fpoly(im, pts, col): cv2.fillPoly(im, [P(pts)], col, cv2.LINE_AA, shift=4)
def fcirc(im, c, r, col, th=-1):
    cv2.circle(im, (int(c[0] * 8), int(c[1] * 8)), max(1, int(r * 8)), col, th if th < 0 else max(1, int(th / 2)), cv2.LINE_AA, shift=4)
def fell(im, c, ax, ang, col):
    cv2.ellipse(im, (int(c[0] * 8), int(c[1] * 8)), (max(1, int(ax[0] * 8)), max(1, int(ax[1] * 8))), ang, 0, 360, col, -1, cv2.LINE_AA, shift=4)
def fline(im, pts, col, th): cv2.polylines(im, [P(pts)], False, col, max(1, int(th / 2)), cv2.LINE_AA, shift=4)

# static pool floor
def make_floor():
    im = np.zeros((HH, HW, 3), np.uint8)
    for y in range(HH):
        u = y / HH
        im[y] = np.array(DEEP) * (1 - 0.35 * math.sin(math.pi * u)) + np.array(TEAL) * 0.35 * math.sin(math.pi * u)
    r = np.random.default_rng(3)
    for _ in range(160):          # pebbles
        x, y = r.uniform(0, W), r.uniform(0, H); a = r.uniform(10, 34)
        col = [SLATE, SLATE2, TEAL2, SAND2, DEEP][r.integers(5)]
        fell(im, (x, y), (a, a * r.uniform(0.6, 1)), r.uniform(0, 180), col)
    for x, y, rr in ((-30, 300, 210), (1120, 520, 230), (-60, 1380, 260), (1130, 1500, 240), (540, 1990, 250), (900, -60, 200)):
        fell(im, (x, y), (rr, rr * 0.8), 20, SLATE)          # rocks
        fell(im, (x - rr * 0.2, y - rr * 0.2), (rr * 0.7, rr * 0.5), 20, SLATE2)
    for _ in range(14):           # little shells
        x, y = r.uniform(60, W - 60), r.uniform(80, H - 80)
        fell(im, (x, y), (16, 11), r.uniform(0, 180), SAND); fell(im, (x, y), (8, 5), 0, CREAM)
    return im
FLOOR = make_floor()
ANEM = [(80, 760, PINK2), (1000, 980, GREEN), (130, 1240, GREEN), (960, 300, PINK2), (980, 1330, PURPLE)]
def floor(t, dark=1.0):
    im = FLOOR.copy()
    for k, (x, y, col) in enumerate(ANEM):
        for j in range(9):
            a = j * 2 * math.pi / 9 + 0.15 * math.sin(t * 1.3 + k + j)
            fline(im, [(x, y), (x + math.cos(a) * 62, y + math.sin(a) * 62)], col, 16)
        fcirc(im, (x, y), 26, CREAM if col != GREEN else GREEN2)
    for k, x0 in enumerate((40, 1040, 70)):   # swaying weed
        y0 = (1880, 1880, 120)[k]; sg = -1 if k == 2 else 1
        pts = [(x0 + 50 * math.sin(i * 0.5 + t * 1.1 + k) * i / 9, y0 - sg * i * 46) for i in range(10)]
        fline(im, pts, GREEN2, 30); fline(im, pts, GREEN, 14)
    if dark != 1.0: im = (im * dark).astype(np.uint8)
    return im

# ---------------------------------------------------------------- the sea star
def star_r(phi, R, L, rin=0.34):
    k = np.round(phi * 5 / (2 * np.pi)).astype(int) % 5
    prof = (0.5 + 0.5 * np.cos(5 * phi)) ** 1.35
    return R * (rin + (1 - rin) * np.asarray(L)[k] * prof)
def star_pts(cx, cy, R, rot, t, L=(1, 1, 1, 1, 1), sc=1.0):
    th = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    r = star_r(th, R, L) * sc * (1 + 0.025 * np.sin(3 * th + t * 2.2))
    return np.stack([cx + r * np.cos(th + rot), cy + r * np.sin(th + rot)], 1)
def arm_dir(rot, k): a = rot + k * 2 * math.pi / 5; return math.cos(a), math.sin(a)
TUB = [(s, side) for s in (0.3, 0.45, 0.6, 0.74, 0.87) for side in (-1, 0, 1)]
def draw_star(im, cx, cy, R, rot, t, L=(1, 1, 1, 1, 1), body=ORANGE, rim=RUST, hi=ORANGE2, bumps=CREAM):
    fpoly(im, star_pts(cx, cy, R, rot, t, L), rim)
    fpoly(im, star_pts(cx, cy, R, rot, t, L, 0.88), body)
    fcirc(im, (cx, cy), R * 0.2, hi)
    for k in range(5):
        dx, dy = arm_dir(rot, k)
        for s, side in TUB:
            if side and s > 0.8: continue
            w = (1 - s) * R * 0.11 * side
            x = cx + dx * R * s * L[k] * 0.98 - dy * w; y = cy + dy * R * s * L[k] * 0.98 + dx * w
            fcirc(im, (x, y), R * (0.034 if side else 0.04) * (1.1 - 0.4 * s), bumps)
    for j in range(5):
        a = rot + (j + 0.5) * 2 * math.pi / 5
        fcirc(im, (cx + math.cos(a) * R * 0.14, cy + math.sin(a) * R * 0.14), R * 0.03, bumps)
    fcirc(im, (cx, cy), R * 0.045, rim)

def tip(cx, cy, R, rot, k, L=1.0, f=0.86):
    dx, dy = arm_dir(rot, k); return cx + dx * R * f * L, cy + dy * R * f * L

# ---------------------------------------------------------------- crisp type
FT = "BowlbyOne-Regular.ttf"; FC = "ArchivoBlack-Regular.ttf"; FL = "YoungSerif-Regular.ttf"
_F = {}
def font(n, s):
    k = (n, int(s))
    if k not in _F: _F[k] = ImageFont.truetype(f"{FONTS}/{n}", int(s))
    return _F[k]
_T = {}
def tsprite(s, size, fill, fname=FT, maxw=960):
    k = (s, size, fill, fname, maxw)
    if k in _T: return _T[k]
    f = font(fname, size)
    while f.getlength(s) > maxw and size > 40: size -= 4; f = font(fname, size)
    sw = max(3, int(size * 0.085)); dy = int(size * 0.075)
    tw = int(f.getlength(s)); asc, desc = f.getmetrics()
    im = Image.new("RGBA", (tw + 4 * sw + 10, asc + desc + 4 * sw + dy + 10), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    o = 2 * sw + 4
    if fname == FT:
        d.text((o, o + dy), s, font=f, fill=GOLD + (255,), stroke_width=sw, stroke_fill=GOLD + (255,))
    d.text((o, o), s, font=f, fill=fill + (255,), stroke_width=sw, stroke_fill=NAVY + (255,))
    a = np.asarray(im).astype(np.float32)
    ys = np.where(a[..., 3].max(1) > 0)[0]; xs = np.where(a[..., 3].max(0) > 0)[0]
    a = a[ys[0]: ys[-1] + 1, xs[0]: xs[-1] + 1].copy()
    _T[k] = a; return a
def blit(img, spr, cx, y, alpha=1.0, scale=1.0):
    if alpha <= 0.01: return
    h0 = spr.shape[0]
    if abs(scale - 1) > 0.01:
        spr = cv2.resize(spr, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    h, w = spr.shape[:2]; x0 = int(round(cx - w / 2)); y0 = int(round(y - (h - h0) / 2))
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if xa >= xb or ya >= yb: return
    s = spr[ya - y0: yb - y0, xa - x0: xb - x0]; a = s[..., 3:4] / 255 * alpha
    img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1 - a) + s[..., :3] * a
def title(img, s, size, y, lt, t0, fill=CREAM, cx=W / 2, fname=FT):
    u = (lt - t0) / 0.3
    if u <= 0: return
    blit(img, tsprite(s, size, fill, fname), cx, y - 30 * (1 - eout(u)), cl(u * 1.6), back(u) if u < 1 else 1.0)

# ---------------------------------------------------------------- scenes: each returns (paint, mult_fn or None, overlay fn)
STAR = (540, 1060, 400)
def base(t, dark=1.0): return floor(t, dark)
def gauss_cells(x, y, r, amp=1.0): return amp * np.exp(-((CX - x) ** 2 + (CY - y) ** 2) / (r * r))

def sc_hook(ln, lt, dur, t):
    cx, cy, R = STAR; rot = -math.pi / 2 + 0.05 * math.sin(t * 0.8)
    im = base(t); draw_star(im, cx, cy, R * (1 + 0.02 * math.sin(t * 2)), rot, t)
    def ov(img):
        title(img, "NO BRAIN.", 150, 230, lt + 1, 0)
        title(img, "NO BLOOD.", 150, 400, lt + 1, 0, CORAL)
    return im, None, ov

def sc_tease(ln, lt, dur, t):
    cx, cy, R = STAR; z = 1 + 0.12 * ease(lt / 2.0)
    im = base(t); draw_star(im, cx, cy + 40, R * z, -math.pi / 2 + 0.4 * ease(lt / 2.0), t)
    def ov(img):
        title(img, "HOW IT EATS?", 130, 240, lt, 0.05)
        title(img, "EVEN WEIRDER.", 120, 400, lt, 0.7, GOLD)
    return im, None, ov

def sc_nerves(ln, lt, dur, t):
    cx, cy, R = 540, 1070, 420; rot = -math.pi / 2
    im = base(t, 0.8)
    draw_star(im, cx, cy, R, rot, t, body=RUST, rim=DRUST, hi=RUST, bumps=SAND2)
    ring = ease(lt / 0.8); rad = ease((lt - 0.9) / 1.2)
    if ring > 0:
        th = np.linspace(-math.pi / 2, -math.pi / 2 + 2 * math.pi * ring, 80)
        fline(im, np.stack([cx + R * 0.2 * np.cos(th), cy + R * 0.2 * np.sin(th)], 1), GOLD, 26)
    if rad > 0:
        for k in range(5):
            dx, dy = arm_dir(rot, k); a = R * 0.2; b = R * (0.2 + 0.66 * rad)
            fline(im, [(cx + dx * a, cy + dy * a), (cx + dx * b, cy + dy * b)], GOLD, 20)
    fcirc(im, (cx, cy), R * 0.09, NAVY)
    mult = np.ones(NCELL, np.float32)
    if rad >= 1:
        q = ((lt - 2.1) * 0.8) % 1
        for k in range(5):
            dx, dy = arm_dir(rot, k); rr = R * (0.2 + 0.66 * q)
            mult += gauss_cells(cx + dx * rr, cy + dy * rr, 34, 0.9)
    mult += gauss_cells(cx, cy, R * 0.3, 0.25 * (0.5 + 0.5 * math.sin(lt * 6))) * (ring >= 1)
    def ov(img):
        title(img, "NO BRAIN.", 130, 220, lt, 0.05)
        title(img, "JUST A NERVE RING", 92, 380, lt, 0.6, GOLD)
        title(img, "MOUTH", 58, cy + 96, lt, 0.5, CREAM, cx, FL)
    return im, mult, ov

def sc_water(ln, lt, dur, t):
    cx, cy, R = 540, 1070, 420; rot = -math.pi / 2 + 0.15
    im = base(t, 0.8)
    draw_star(im, cx, cy, R, rot, t, body=RUST, rim=DRUST, hi=RUST, bumps=SAND2)
    g = ease(lt / 0.9)
    th = np.linspace(0, 2 * np.pi * g, 80)
    fline(im, np.stack([cx + R * 0.24 * np.cos(th), cy + R * 0.24 * np.sin(th)], 1), AQUA, 22)
    for k in range(5):
        dx, dy = arm_dir(rot, k); b = R * (0.24 + 0.6 * g)
        fline(im, [(cx + dx * R * 0.24, cy + dy * R * 0.24), (cx + dx * b, cy + dy * b)], TURQ, 18)
        for j in range(3):                       # tube-feet side branches
            s = R * (0.36 + j * 0.15)
            if s < b:
                for sd in (-1, 1):
                    fcirc(im, (cx + dx * s - dy * sd * 22, cy + dy * s + dx * sd * 22), 9, AQUA)
    ma = arm_dir(rot, 2.5); mp = (cx + ma[0] * R * 0.2, cy + ma[1] * R * 0.2)   # sieve plate between two arms
    fcirc(im, mp, 22, GOLD)
    mult = np.ones(NCELL, np.float32)
    for j in range(6):                           # seawater droplets flowing in and around
        q = (lt * 0.7 + j / 6) % 1
        if q < 0.25:
            u = q / 0.25; x = mp[0] + (ma[0] * 260) * (1 - u); y = mp[1] + (ma[1] * 260) * (1 - u)
        else:
            u = (q - 0.25) / 0.75; k = j % 5; dx, dy = arm_dir(rot, k)
            rr = R * (0.24 + 0.6 * u); x, y = cx + dx * rr, cy + dy * rr
        mult += gauss_cells(x, y, 30, 1.0)
        fcirc(im, (x, y), 18, AQUA)
    def ov(img):
        title(img, "NO BLOOD.", 130, 220, lt, 0.05, CORAL)
        title(img, "IT PUMPS SEAWATER", 92, 380, lt, 0.7, AQUA)
    return im, mult, ov

def sc_eyes(ln, lt, dur, t):
    cx, cy, R = 540, 1080, 440; rot = -math.pi / 2 + 0.1 * math.sin(t * 0.7)
    im = base(t); draw_star(im, cx, cy, R, rot, t)
    mult = np.ones(NCELL, np.float32)
    on = [ease((lt - 0.4 - k * 0.15) / 0.25) for k in range(5)]
    for k in range(5):
        if on[k] > 0:
            x, y = tip(cx, cy, R, rot, k, 1.0, 0.93)
            fcirc(im, (x, y), 24 * on[k], RED)
            mult += gauss_cells(x, y, 46, 0.55 * on[k] * (0.7 + 0.3 * math.sin(lt * 8 + k)))
    # a shadow passes over (light -> shadow)
    sh = (lt - 2.2) / 1.6
    if 0 < sh < 1:
        sx = -300 + 1700 * sh
        mult *= (1 - 0.55 * np.exp(-((CX - sx) ** 2) / 220 ** 2 - ((CY - 1000) ** 2) / 700 ** 2)).astype(np.float32)
    def ov(img):
        title(img, "AN EYE ON", 130, 220, lt, 0.05)
        title(img, "EVERY ARM", 130, 380, lt, 0.5, GOLD)
        if sh > 0: title(img, "light  /  shadow", 60, 1440, lt, 2.2, CREAM, fname=FL)
    return im, mult, ov

def sc_regrow(ln, lt, dur, t):
    cx, cy, R = 470, 1100, 390; rot = -math.pi / 2 + 0.3
    k0 = 1
    det = ease(lt / 0.8); grow = ease((lt - 1.0) / max(0.8, dur - 1.4))
    L = [1, 1, 1, 1, 1]; L[k0] = 0.42 + 0.58 * grow if lt > 0.05 else 1
    im = base(t)
    dx, dy = arm_dir(rot, k0)
    if lt > 0.05:              # the lost arm drifts away
        off = 40 + 60 * det; a = math.atan2(dy, dx) + 1.0 * det
        bx, by = cx + dx * (R * 0.4 + off) + 40 * det, cy + dy * (R * 0.4 + off) + 260 * det
        ux, uy = math.cos(a), math.sin(a); px, py = -uy, ux; Lr = R * 0.55
        pts = [(bx + px * 56, by + py * 56)] + [(bx + ux * Lr * s + px * 56 * (1 - s) ** 0.8, by + uy * Lr * s + py * 56 * (1 - s) ** 0.8) for s in np.linspace(0, 1, 12)] \
              + [(bx + ux * Lr * s - px * 56 * (1 - s) ** 0.8, by + uy * Lr * s - py * 56 * (1 - s) ** 0.8) for s in np.linspace(1, 0, 12)]
        fpoly(im, pts, RUST);
        for s in (0.25, 0.5, 0.75): fcirc(im, (bx + ux * Lr * s, by + uy * Lr * s), 12, CREAM)
    draw_star(im, cx, cy, R, rot, t, L)
    mult = np.ones(NCELL, np.float32)
    if grow > 0:
        x, y = tip(cx, cy, R, rot, k0, L[k0], 0.9)
        mult += gauss_cells(x, y, 70, 0.45 * (0.6 + 0.4 * math.sin(lt * 7)))
    def ov(img):
        title(img, "LOST AN ARM?", 124, 220, lt, 0.05)
        title(img, "GROW IT BACK.", 118, 380, lt, 1.0, GOLD)
    return im, mult, ov

def sc_eat(ln, lt, dur, t):
    cx, cy, R = 540, 960, 380; rot = -math.pi / 2
    im = base(t)
    # the mussel under the star
    mx, my = cx + 20, cy + 250
    fell(im, (mx, my), (340, 140), -12, MUSSEL); fell(im, (mx - 30, my - 25), (210, 74), -12, MUSSEL2)
    fell(im, (mx - 70, my - 40), (110, 26), -12, AQUA)
    sc = 1 - 0.1 * ease((lt - 0.4) / 0.8)          # the star hunches over it
    draw_star(im, cx, cy, R * sc, rot, t)
    g = ease((lt - 0.9) / 2.2)
    if g > 0:                                       # everted stomach spills out of the centre and spreads
        th = np.linspace(0, 2 * np.pi, 200, endpoint=False)
        sy = cy + 200 * g
        fline(im, [(cx, cy), (cx, sy)], PINK2, 90 + 40 * g)
        rr = (50 + 150 * g) * (1 + 0.16 * np.sin(6 * th + lt * 3) + 0.08 * np.sin(11 * th - lt * 2))
        fpoly(im, np.stack([cx + rr * np.cos(th), sy + rr * 0.62 * np.sin(th)], 1), PINK2)
        fpoly(im, np.stack([cx + rr * 0.8 * np.cos(th), sy + rr * 0.48 * np.sin(th)], 1), PINK)
        for j in range(6):
            a = j * math.pi / 3 + 0.3
            fline(im, [(cx, sy), (cx + math.cos(a) * rr.mean() * 0.7, sy + math.sin(a) * rr.mean() * 0.42)], PINK2, 10)
    mult = np.ones(NCELL, np.float32)
    if g > 0: mult += gauss_cells(cx, cy + 200 * g, 80 + 200 * g, 0.12 * (0.5 + 0.5 * math.sin(lt * 5)))
    def ov(img):
        title(img, "ITS STOMACH", 124, 220, lt, 0.05)
        title(img, "COMES OUT!", 140, 380, lt, 0.9, PINK)
        title(img, "digests food outside its body", 56, 1440, lt, 2.0, CREAM, fname=FL)
    return im, mult, ov

def sc_end(ln, lt, dur, t):
    ca = ln["scene"].get("click_at", 0.45); k = eout((lt - ca) / 0.4)
    im = base(t, 0.6)
    x0, x1, y = 170, 910, 960
    cv2.rectangle(im, (x0 // 2 - 12, (y - 90) // 2 - 12), (x1 // 2 + 12, (y + 90) // 2 + 12), GOLD, -1)
    cv2.rectangle(im, (x0 // 2, (y - 90) // 2), (x1 // 2, (y + 90) // 2), NAVY, -1)
    kx = x0 + 95 + (x1 - x0 - 190) * k
    if k > 0: cv2.rectangle(im, (x0 // 2 + 6, (y - 78) // 2), (int(kx) // 2, (y + 78) // 2), TURQ, -1)
    draw_star(im, kx, y, 92, -math.pi / 2 + k * 2 * math.pi / 5, t)
    mult = np.ones(NCELL, np.float32)
    if lt > ca:
        q = (lt - ca) / 0.9
        if q < 1: mult += (np.exp(-((np.hypot(CX - kx, CY - y) - q * 700) / 40) ** 2) * (1 - q) * 0.8).astype(np.float32)
    def ov(img):
        title(img, "SOUNDS FAKE?", 124, 360, lt + 0.3, 0)
        if lt > ca: title(img, "IT'S TRUE.", 150, 520, lt, ca, AQUA)
        blit(img, tsprite("FAKE", 70, CORAL), x0 + 150, y - 190, 1 - 0.7 * k)
        blit(img, tsprite("TRUE", 70, AQUA), x1 - 150, y - 190, 0.3 + 0.7 * k, 1 + 0.15 * k)
        title(img, "FOLLOW FOR MORE", 84, 1220, lt, 0.95, GOLD)
    return im, mult, ov

SCENES = dict(hook=sc_hook, tease=sc_tease, nerves=sc_nerves, water=sc_water, eyes=sc_eyes, regrow=sc_regrow, eat=sc_eat, end=sc_end)

# ---------------------------------------------------------------- music
music = np.zeros(int(SR * total) + SR, np.float32)
tt = np.arange(len(music)) / SR
def nt(semi): return 261.63 * 2 ** (semi / 12)   # C4
nrng = np.random.default_rng(11)
wn = nrng.normal(0, 1, len(music)).astype(np.float32)
wn = np.convolve(wn, np.ones(40) / 40, mode="same")
music += wn * (0.35 + 0.25 * np.sin(tt * 2 * np.pi / 5.5) ** 2) * 0.5          # lapping water
CH = [[0, 4, 7], [-3, 0, 4], [-7, -3, 0], [-5, -1, 2]]
PENT = [0, 2, 4, 7, 9, 12, 14, 16]
beat = 0.36
for b in range(int(total / (beat * 8)) + 1):
    t0 = b * beat * 8; n = int(beat * 8.4 * SR); x = np.arange(n) / SR
    env = np.sin(np.pi * np.clip(x / (beat * 8.4), 0, 1)) ** 2
    pad = sum(np.sin(2 * np.pi * nt(s - 12) * x * (1 + dt)) for s in CH[b % 4] for dt in (-0.002, 0.002))
    place(music, t0, (pad * env * 0.045).astype(np.float32))
    place(music, t0, tone(nt(CH[b % 4][0] - 24), 2.2, 1.5, (1, 2), 1).astype(np.float32), 0.12)
    for i in range(8):
        if (b * 3 + i) % 5 == 3: continue
        s = PENT[(b * 5 + i * 3) % len(PENT)]
        place(music, t0 + i * beat, tone(nt(s + 12), 0.9, 7.0, (1, 3.9, 9.2), 0.7).astype(np.float32), 0.055)
def clink(at, gain=0.09):
    for j in range(4):
        f = 2400 + nrng.random() * 1800
        place(music, at + j * 0.035 + nrng.random() * 0.02, tone(f, 0.25, 30, (1, 2.4), 1).astype(np.float32), gain * (1 - j * 0.2))
def plip(at, gain=0.05):
    x = np.arange(int(0.09 * SR)) / SR; f = 600 + nrng.random() * 700
    place(music, at, (np.sin(2 * np.pi * f * x * (1 + x * 10)) * np.exp(-x * 40)).astype(np.float32), gain)
hook_hit(music, 0.38); clink(0.02, 0.1)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]
    if i > 0: whoosh(music, s0 - 0.05, 0.1, 0.45); clink(s0 - 0.1)
    for _ in range(4): plip(s0 + nrng.random() * (ln["_se"] - s0))
    if ln["scene"]["type"] == "end":
        c = s0 + ln["scene"].get("click_at", 0.45)
        place(music, c, tone(1700, 0.05, 90, (1,)), 0.2)
        for j, s in enumerate((12, 16, 19, 24)): place(music, c + 0.08 + j * 0.08, tone(nt(s), 1.0, 3, (1, 3.9)), 0.08)
music = music[: len(voice)]
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------------------------------------------------------------- compose
BX, BY = np.meshgrid(np.arange(HW, dtype=np.float32), np.arange(HH, dtype=np.float32))
def refract(im, t):
    dx = 3.0 * np.sin(BY / 23 + t * 2.1) + 2.0 * np.sin((BX + BY) / 37 - t * 1.4)
    dy = 3.0 * np.sin(BX / 29 - t * 1.7) + 2.0 * np.sin((BX - BY) / 41 + t * 1.2)
    return cv2.remap(im, BX + dx, BY + dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
def caustic(t):
    c = (np.sin(CX / 70 + t * 1.3) + np.sin(CY / 90 - t * 1.1) + np.sin((CX + CY) / 110 + t * 0.9)
         + np.sin((CX - 1.3 * CY) / 85 - t * 1.6)) / 4
    return (np.clip(c, 0, 1) ** 2 * 0.32 - 0.04).astype(np.float32)

def scene_at(ln, t):
    lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]
    return SCENES[ln["scene"]["type"]](ln, lt, dur, t)

TR = 0.5; RC = np.hypot(CX - 540, CY - 1060)
RAD2 = np.hypot(BX * 2 - 540, BY * 2 - 1060)
def build(t):
    lines = spec["lines"]; ln = active_line(spec, t) or lines[0]; i = lines.index(ln)
    im, mult, ov = scene_at(ln, t)
    if mult is None: mult = np.ones(NCELL, np.float32)
    ovs = [ov]
    ph = (t - (ln["_s"] - 0.12)) / TR if i > 0 else 9
    if t > total - 0.35:           # loop back into the hook
        ph = (t - (total - 0.35)) / 0.35; ln2 = lines[0]
        im2, _, ov2 = scene_at(ln2, ln2["_s"] + 0.001)
        Rr = eout(ph) * 1500
        im = np.where((RAD2 < Rr)[..., None], im2, im)
        mult = mult + (np.exp(-((RC - Rr) / 36) ** 2) * 0.9).astype(np.float32)
        if ph > 0.6: ovs = [ov2]
    elif ph < 1.0:
        im0, m0, ov0 = scene_at(lines[i - 1], t)
        Rr = eout(ph) * 1500
        inside = (RAD2 < Rr)[..., None]
        im = np.where(inside, im, im0)
        if m0 is None: m0 = np.ones(NCELL, np.float32)
        mult = np.where(RC < Rr, mult, m0) + (np.exp(-((RC - Rr) / 36) ** 2) * 0.9 * (1 - ph * 0.5)).astype(np.float32)
        if ph < 0.35: ovs = [ov0]
    return im, mult, ovs

groups = caption_groups(words, 3)
CAP_Y = 1575
def caption(img, t):
    gi, g = group_at(groups, words, t)
    if g is None: return
    ws = [words[i][0] for i in g]; size = 70
    f = font(FC, size)
    while sum(f.getlength(w) for w in ws) + 30 * (len(ws) - 1) > W - 220 and size > 46: size -= 4; f = font(FC, size)
    wl = [f.getlength(w) for w in ws]; tw = sum(wl) + 30 * (len(ws) - 1); x = (W - tw) / 2
    y0, y1 = CAP_Y - 22, CAP_Y + 112; xa, xb = int(x - 42), int(x + tw + 42)
    img[y0:y1, xa:xb] = img[y0:y1, xa:xb] * 0.12 + np.array(NAVY, np.float32) * 0.88
    img[y0:y0 + 5, xa:xb] = GOLD; img[y1 - 5:y1, xa:xb] = GOLD
    for i, w, ww in zip(g, ws, wl):
        on = words[i][1] <= t < words[i][2]
        if on: img[CAP_Y - 6: CAP_Y + 96, int(x - 12): int(x + ww + 12)] = GOLD
        im = Image.new("L", (int(ww) + 20, 120), 0); ImageDraw.Draw(im).text((10, 0), w, font=f, fill=255)
        m = np.asarray(im).astype(np.float32)[..., None] / 255
        yy0 = CAP_Y + (92 - size) // 2 - int(size * 0.06)
        reg = img[yy0: yy0 + 120, int(x - 10): int(x - 10) + m.shape[1]]
        col = np.array(NAVY if on else CREAM, np.float32)
        reg[:] = reg * (1 - m[: reg.shape[0], : reg.shape[1]]) + col * m[: reg.shape[0], : reg.shape[1]]
        x += ww + 30

def frame(t, fi):
    im, mult, ovs = build(t)
    im = refract(im, t)
    img = tessellate(im, mult + caustic(t))
    for ov in ovs: ov(img)
    caption(img, t)
    # tile progress bar
    y = H - 40; n = int((W - 100) / 18); f = t / total
    for j in range(n):
        x = 50 + j * 18
        img[y: y + 12, x: x + 14] = GOLD if (j + 0.5) / n <= f else (38, 52, 60)
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","):
            Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
