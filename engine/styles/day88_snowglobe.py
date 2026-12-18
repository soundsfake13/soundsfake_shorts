"""Day 88 — SNOW GLOBE style (penguins and their pebbles).
Every scene is a tiny diorama inside one glass snow globe standing on a cosy table at night:
- warm room: navy-to-plum wall with soft gold/ice bokeh fairy lights that twinkle, dark walnut table top;
- the globe: interior painted as a miniature (twilight sky, scrolling green aurora, pale iceberg ridge, snow drift
  with blue shade), seen through a glass LENS (radial remap magnifies the centre), fresnel rim, a curved window
  highlight, a sharp specular spot, and snow that drifts down inside the glass;
- figurines: original porcelain-style cartoon penguins (gentoo: orange beak + feet, white brow patch; Adelie:
  white eye ring, dark beak) drawn 3x supersampled with glossy highlights; shaded procedural pebbles and eggs;
- turned walnut base with brass collar, brass foot band and an engraved brass plaque that carries a short label;
- titles: Fraunces Black, frosty white with a pale-blue glow, gold accents; captions on the table: Nunito Black,
  white with navy outline, active word gold; progress bar = thin gold line with a snowflake-white bead;
- cuts: the globe SHAKES (it rocks side to side), a blizzard swirls up and whites out the glass, and the next diorama
  appears as the snow settles;
- ending: frosted-glass switch above the globe; a pebble knob slides FAKE -> TRUE, the track fills icy teal, gold
  sparkles burst in the globe; dissolves back to the hook.
Music: original music-box waltz in C (glockenspiel-like inharmonic tones), soft pad, sleigh-bell shakes, glass tinks.
Usage: python3 engine/styles/day88_snowglobe.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

FROST = (246, 250, 255); GOLD = (255, 204, 104); CORAL = (255, 122, 108); ICE = (120, 220, 232)
NAVY = (14, 20, 44); BRASS = (206, 164, 84)

def _font(name, size, var=None):
    f = ImageFont.truetype(f"{FONTS}/{name}", size)
    if var:
        try: f.set_variation_by_axes(var)
        except Exception:
            try: f.set_variation_by_name("Black")
            except Exception: pass
    return f
_F = {}
def FT(s):  # titles: Fraunces Black (soft)
    s = max(8, int(s))
    if ("T", s) not in _F:
        f = ImageFont.truetype(f"{FONTS}/Fraunces-VF.ttf", s)
        try:
            axes = f.get_variation_axes(); vals = []
            for a in axes:
                nm = a.get("name", b"")
                nm = nm.decode() if isinstance(nm, bytes) else str(nm)
                if "eight" in nm: vals.append(900)
                elif "ptical" in nm: vals.append(min(144, max(a["minimum"], 144)))
                elif "oft" in nm: vals.append(100)
                elif "onk" in nm: vals.append(0)
                else: vals.append(a.get("default", a["minimum"]))
            f.set_variation_by_axes(vals)
        except Exception: pass
        _F[("T", s)] = f
    return _F[("T", s)]
def FC(s):  # captions / plaque: Nunito Black
    s = max(8, int(s))
    if ("C", s) not in _F:
        f = ImageFont.truetype(f"{FONTS}/Nunito-VF.ttf", s)
        try:
            axes = f.get_variation_axes(); f.set_variation_by_axes([900 if True else 0 for _ in axes])
        except Exception: pass
        _F[("C", s)] = f
    return _F[("C", s)]

def seq(lt, t0, d=0.5): return float(np.clip((lt - t0) / d, 0, 1))
def fbm(h, w, seed, oct_=5, base=4, gain=0.55):
    r = np.random.default_rng(seed); acc = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    for o in range(oct_):
        gh = max(2, int(base * 2 ** o)); gw = max(2, int(base * 2 ** o * w / h))
        acc += amp * cv2.resize(r.normal(0, 1, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp; amp *= gain
    a = acc / tot
    return (a - a.mean()) / (a.std() + 1e-6)

def blend(img, x0, y0, rgb, a):
    """Alpha-composite rgb (h,w,3 or color tuple) with alpha a (h,w) at x0,y0, clipped."""
    h, w = a.shape; X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(img.shape[1], x0 + w), min(img.shape[0], y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    aa = a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None]
    src = np.array(rgb, np.float32)[None, None] if isinstance(rgb, tuple) else rgb[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    reg = img[Y0:Y1, X0:X1]; reg[:] = reg * (1 - aa) + src * aa

def soft_ellipse(img, cx, cy, rx, ry, col, a, blur=0, ang=0):
    pad = int(blur * 3) + 2
    w, h = int(2 * rx + 2 * pad) + 2, int(2 * ry + 2 * pad) + 2
    m = np.zeros((h, w), np.float32)
    cv2.ellipse(m, (w // 2, h // 2), (max(1, int(rx)), max(1, int(ry))), ang, 0, 360, 1.0, -1, cv2.LINE_AA)
    if blur: m = cv2.GaussianBlur(m, (0, 0), blur)
    blend(img, int(cx - w // 2), int(cy - h // 2), col, m * a)

# ---------------- room background ----------------
def make_room(seed):
    r = np.random.default_rng(seed)
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    top, mid, low = np.array((12, 18, 42)), np.array((34, 26, 60)), np.array((58, 34, 52))
    g = np.where(y < 0.5, top + (mid - top) * (y / 0.5), mid + (low - mid) * ((y - 0.5) / 0.5))
    img = np.repeat(g, W, 1).astype(np.float32)
    img *= (1 + 0.04 * fbm(H, W, seed + 5, 4, 3))[..., None]
    rr = np.random.default_rng(88)
    for k in range(34):
        cx, cy = rr.uniform(-40, W + 40), rr.uniform(40, 1300)
        rad = rr.uniform(18, 70); warm = rr.random() < 0.72
        col = (255, 196, 110) if warm else (150, 200, 255)
        a = rr.uniform(0.08, 0.26) * (0.55 + 0.9 * r.random())
        soft_ellipse(img, cx, cy, rad, rad, col, a, blur=rad * 0.12)
        # bright rim of the bokeh disc
        m = np.zeros((int(2 * rad + 10), int(2 * rad + 10)), np.float32)
        cv2.circle(m, (int(rad + 5), int(rad + 5)), int(rad), 1.0, 2, cv2.LINE_AA)
        blend(img, int(cx - rad - 5), int(cy - rad - 5), col, cv2.GaussianBlur(m, (0, 0), 1.2) * a * 0.8)
    # table
    T0 = 1372
    yy = np.arange(H - T0, dtype=np.float32)[:, None] / (H - T0)
    wood = np.array((64, 38, 26), np.float32) * (1 - 0.45 * yy[..., None])
    grain = fbm(H - T0, W, 31, 4, 2)[..., None] * 0.05 + cv2.resize(rr.normal(0, 1, (H - T0, 12)).astype(np.float32), (W, H - T0))[..., None] * 0.035
    img[T0:] = wood * (1 + grain)
    img[T0:T0 + 4] = (150, 104, 70)
    img[T0 + 4:T0 + 30] *= np.linspace(0.75, 1, 26, dtype=np.float32)[:, None, None]
    # warm light pool on the table
    soft_ellipse(img, 540, 1440, 520, 90, (255, 190, 120), 0.10, blur=40)
    # globe shadow on the table
    soft_ellipse(img, 560, 1428, 400, 34, (8, 4, 4), 0.55, blur=18)
    return img
ROOM_A, ROOM_B = make_room(1), make_room(2)

# ---------------- globe geometry ----------------
GX, GY, R = 540, 850, 400
S2 = 2 * R
_yy, _xx = np.mgrid[0:S2, 0:S2].astype(np.float32)
_dx, _dy = _xx - R + 0.5, _yy - R + 0.5
_rr = np.sqrt(_dx ** 2 + _dy ** 2); _d = _rr / R
INSIDE = np.clip(R - _rr + 0.5, 0, 1).astype(np.float32)
_k = 0.84 + 0.16 * np.clip(_d, 0, 1) ** 2
MAPX = (R + _dx * _k).astype(np.float32); MAPY = (R + _dy * _k).astype(np.float32)
# glass overlays
RIM = (0.62 * np.clip((_d - 0.78) / 0.22, 0, 1) ** 1.6 * INSIDE).astype(np.float32)
HL = np.zeros((S2, S2), np.float32)
cv2.ellipse(HL, (R, R), (int(R * 0.86), int(R * 0.86)), 0, 200, 262, 1.0, 22, cv2.LINE_AA)
HL = cv2.GaussianBlur(HL, (0, 0), 9) * 0.55
sp = np.zeros((S2, S2), np.float32)
cv2.ellipse(sp, (int(R - 0.46 * R), int(R - 0.50 * R)), (34, 18), -42, 0, 360, 1.0, -1, cv2.LINE_AA)
HL += cv2.GaussianBlur(sp, (0, 0), 3) * 0.9
win = np.zeros((S2, S2), np.float32)
cv2.ellipse(win, (R, R), (int(R * 0.80), int(R * 0.80)), 0, 300, 340, 1.0, 40, cv2.LINE_AA)
HL += cv2.GaussianBlur(win, (0, 0), 14) * 0.16
low = np.zeros((S2, S2), np.float32)
cv2.ellipse(low, (R, R), (int(R * 0.9), int(R * 0.9)), 0, 40, 140, 1.0, 10, cv2.LINE_AA)
HL += cv2.GaussianBlur(low, (0, 0), 8) * 0.18
HL *= INSIDE
EDGE = np.zeros((S2, S2), np.float32); cv2.circle(EDGE, (R, R), R - 2, 1.0, 3, cv2.LINE_AA)
EDGE = cv2.GaussianBlur(EDGE, (0, 0), 1.0)

# interior backdrop
def make_backdrop():
    y = np.linspace(0, 1, S2, dtype=np.float32)[:, None, None]
    top, hor = np.array((22, 36, 88), np.float32), np.array((126, 156, 206), np.float32)
    img = (top + (hor - top) * np.clip(y / 0.66, 0, 1) ** 1.3).repeat(S2, 1)
    r = np.random.default_rng(7)
    for _ in range(70):  # stars
        x, yy_ = r.integers(0, S2), r.integers(20, 360)
        soft_ellipse(img, x, yy_, 1.4, 1.4, (255, 255, 255), r.uniform(0.3, 0.9), blur=0.6)
    # iceberg ridge
    m = np.zeros((S2, S2), np.float32)
    xs = np.arange(-20, S2 + 40, 40)
    pts = [(0, 600)] + [(x, 500 - 40 * abs(math.sin(x * 0.013 + 1)) - 26 * r.random()) for x in xs] + [(S2, 600)]
    cv2.fillPoly(m, [np.array(pts, np.int32)], 1.0, cv2.LINE_AA)
    ridge = np.array((196, 216, 240), np.float32) * (0.92 + 0.08 * fbm(S2, S2, 3, 3, 4))[..., None]
    blend(img, 0, 0, ridge, cv2.GaussianBlur(m, (0, 0), 1.2))
    # snow drift (ground) with blue shade
    g = np.zeros((S2, S2), np.float32)
    gp = [(x, 548 + 0.00055 * (x - 400) ** 2 + 6 * math.sin(x * 0.02)) for x in range(-10, S2 + 20, 10)]
    cv2.fillPoly(g, [np.array(gp + [(S2, S2), (0, S2)], np.int32)], 1.0, cv2.LINE_AA)
    gy = np.linspace(0, 1, S2, dtype=np.float32)[:, None, None]
    snow = np.array((244, 248, 255), np.float32) * (1 - 0.10 * gy) - np.array((40, 24, 0), np.float32) * np.clip(gy - 0.7, 0, 1)
    snow = snow.repeat(S2, 1) * (1 + 0.03 * fbm(S2, S2, 9, 4, 6))[..., None]
    blend(img, 0, 0, snow, g)
    # soft shade where the drift meets the ridge
    sh = cv2.GaussianBlur(g, (0, 0), 6) - g
    blend(img, 0, 0, (90, 120, 180), np.clip(sh, 0, 1) * 0.5)
    return img
BACKDROP = make_backdrop()
def ground_y(x): return 548 + 0.00055 * (x - 400) ** 2 + 6 * math.sin(x * 0.02)
AUR = np.zeros((360, S2 * 2), np.float32)
for k, (yb, amp, fr, a) in enumerate(((150, 60, 0.006, 0.55), (110, 40, 0.009, 0.35), (190, 50, 0.004, 0.3))):
    for x in range(S2 * 2):
        yc = yb + amp * math.sin(x * fr + k) + 18 * math.sin(x * fr * 3.1)
        AUR[max(0, int(yc - 70)):int(yc), x] += a * np.linspace(0, 1, int(yc) - max(0, int(yc - 70)))
AUR = cv2.GaussianBlur(AUR, (0, 0), 6)
AURC = np.array((90, 255, 190), np.float32)

# snow particles
_r = np.random.default_rng(5)
FL = np.stack([_r.uniform(0, S2, 170), _r.uniform(0, S2, 170), _r.uniform(30, 80, 170),
               _r.uniform(1.6, 4.2, 170), _r.uniform(0, 6.3, 170)], 1)
BZ = np.stack([_r.uniform(0, 6.3, 650), _r.uniform(40, R, 650), _r.uniform(2.5, 6.0, 650),
               _r.uniform(1.6, 4.5, 650), _r.uniform(0.6, 1.4, 650)], 1)

# ---------------- sprites ----------------
DARK = (30, 34, 46); WHITE = (246, 248, 252); ORANGE = (244, 112, 36); PINKF = (234, 150, 150)
_SP = {}
def penguin(h, facing=1, species="gentoo", flap=0.0, pebble=False):
    key = (int(h), facing, species, round(flap, 1), pebble)
    if key in _SP: return _SP[key]
    S = 3; U = h * S; cw, ch = int(1.25 * U), int(1.2 * U); ox, oy = cw / 2, ch - 0.06 * U
    im = Image.new("RGBA", (cw, ch), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    def X(x): return ox + x * U * facing
    def Y(y): return oy + y * U
    def E(x, y, rx, ry, col): d.ellipse([X(x) - rx * U, Y(y) - ry * U, X(x) + rx * U, Y(y) + ry * U], fill=col)
    def poly(pts, col): d.polygon([(X(x), Y(y)) for x, y in pts], fill=col)
    def flipper(sx, sy, ang, col):
        a = math.radians(ang); pts = []
        for k in range(24):
            th = 2 * math.pi * k / 24
            px, py = 0.045 * math.cos(th), 0.17 + 0.17 * math.sin(th)
            pts.append((sx + (px * math.cos(a) - py * math.sin(a)), sy + (px * math.sin(a) + py * math.cos(a))))
        poly(pts, col)
    feet = ORANGE if species == "gentoo" else PINKF
    E(-0.09, -0.02, 0.085, 0.035, feet); E(0.11, -0.02, 0.085, 0.035, feet)
    E(0, -0.38, 0.30, 0.37, DARK); E(0.03, -0.76, 0.20, 0.19, DARK)
    poly([(-0.2, -0.62), (0.22, -0.62), (0.2, -0.8), (-0.14, -0.8)], DARK)
    E(0.07, -0.34, 0.21, 0.30, WHITE)
    flipper(-0.25, -0.60, 12 + 30 * flap, (22, 26, 36))
    if species == "gentoo":
        E(0.07, -0.875, 0.085, 0.032, WHITE)
        E(0.11, -0.80, 0.028, 0.032, (14, 14, 20)); E(0.118, -0.812, 0.01, 0.01, WHITE)
        poly([(0.17, -0.79), (0.37, -0.75), (0.17, -0.715)], ORANGE)
    else:
        E(0.11, -0.80, 0.046, 0.048, WHITE)
        E(0.112, -0.80, 0.024, 0.028, (14, 14, 20)); E(0.12, -0.81, 0.009, 0.009, WHITE)
        poly([(0.17, -0.785), (0.33, -0.75), (0.17, -0.72)], (58, 48, 48))
    E(0.05, -0.705, 0.035, 0.018, (255, 150, 165, 150))
    if pebble:
        E(0.39, -0.745, 0.06, 0.048, (120, 124, 134)); E(0.375, -0.765, 0.02, 0.013, (220, 224, 232))
    E(-0.07, -0.88, 0.055, 0.03, (255, 255, 255, 150))
    E(-0.17, -0.50, 0.035, 0.09, (255, 255, 255, 50))
    sm = im.resize((cw // S, ch // S), Image.LANCZOS)
    a = np.asarray(sm).astype(np.float32) / 255
    _SP[key] = (a[..., :3] * 255, a[..., 3], ox / S, oy / S)
    return _SP[key]

def paste(layer, spr, x, y, rot=0.0, alpha=1.0):
    rgb, al, ax, ay = spr
    if abs(rot) > 0.01:
        M = cv2.getRotationMatrix2D((ax, ay), rot, 1.0)
        rgb = cv2.warpAffine(rgb, M, (rgb.shape[1], rgb.shape[0]))
        al = cv2.warpAffine(al, M, (al.shape[1], al.shape[0]))
    blend(layer, int(x - ax), int(y - ay), rgb, al * alpha)

def peng(layer, x, y, h, facing=1, species="gentoo", flap=0.0, pebble=False, rot=0.0, shadow=True):
    if shadow: soft_ellipse(layer, x, y + 2, 0.34 * h, 0.07 * h, (60, 80, 140), 0.35, blur=4)
    paste(layer, penguin(h, facing, species, max(0, min(1, flap)), pebble), x, y, rot)

_PB = {}
def pebble_spr(w, h, seed):
    key = (int(w), int(h), seed)
    if key in _PB: return _PB[key]
    S = 3; ww, hh = int(w * S) + 6, int(h * S) + 6
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    nx, ny = (xx - ww / 2) / (w * S / 2), (yy - hh / 2) / (h * S / 2)
    ang = np.arctan2(ny, nx)
    wob = 1 + 0.06 * np.sin(ang * 3 + seed) + 0.04 * np.sin(ang * 5 + 2 * seed)
    e = (nx ** 2 + ny ** 2) / wob ** 2
    al = np.clip((1 - e) * 12, 0, 1)
    nz = np.sqrt(np.clip(1 - e, 0, 1))
    sh = 0.42 + 0.62 * np.clip(-0.5 * nx - 0.6 * ny + 0.6 * nz, 0, 1)
    tone = np.array(r.choice([(132, 136, 146), (150, 140, 128), (112, 116, 126), (170, 166, 160), (98, 104, 118)]), np.float32)
    rgb = tone * sh[..., None] * (1 + 0.06 * r.normal(0, 1, (hh, ww)))[..., None]
    spec_ = np.exp(-(((nx + 0.35) ** 2 + (ny + 0.45) ** 2) / 0.03)) * 0.7
    rgb = rgb * (1 - spec_[..., None]) + 255 * spec_[..., None]
    rgb = cv2.resize(rgb, (ww // S, hh // S), interpolation=cv2.INTER_AREA)
    al = cv2.resize(al, (ww // S, hh // S), interpolation=cv2.INTER_AREA)
    _PB[key] = (rgb.astype(np.float32), al.astype(np.float32), ww // S / 2, hh // S / 2)
    return _PB[key]

def pebble(layer, x, y, w, seed, alpha=1.0):
    spr = pebble_spr(w, w * (0.62 + 0.12 * ((seed * 7) % 5) / 4), seed % 40)
    soft_ellipse(layer, x + 2, y + spr[0].shape[0] * 0.3, w * 0.5, w * 0.14, (50, 70, 120), 0.35 * alpha, blur=2)
    paste(layer, spr, x, y, alpha=alpha)

def nest_pts(n, cx, cy, rx, seed):
    r = np.random.default_rng(seed); pts = []
    for k in range(n):
        a = 2 * math.pi * k / n * 1.0 + r.uniform(-0.1, 0.1); ring = 1 + 0.18 * (k % 3 - 1)
        pts.append((cx + rx * ring * math.cos(a), cy + 0.32 * rx * ring * math.sin(a), r.uniform(20, 30), seed * 100 + k))
    return sorted(pts, key=lambda p: p[1])

def nest(layer, cx, cy, rx, n_show, n_total=30, seed=1):
    soft_ellipse(layer, cx, cy, rx * 1.05, rx * 0.36, (150, 170, 210), 0.45, blur=4)
    pts = nest_pts(n_total, cx, cy, rx, seed)
    order = sorted(range(n_total), key=lambda i: (i * 7919) % n_total)[:int(n_show)]
    for i, p in enumerate(pts):
        if i in order: pebble(layer, p[0], p[1], p[2], p[3])

def egg(layer, x, y, s):
    S = 3; w, h = int(0.8 * s * S), int(s * S)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = (xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)
    ny2 = ny * (1 + 0.12 * ny)
    e = nx ** 2 + ny2 ** 2; al = np.clip((1 - e) * 12, 0, 1); nz = np.sqrt(np.clip(1 - e, 0, 1))
    sh = 0.6 + 0.45 * np.clip(-0.5 * nx - 0.5 * ny + 0.7 * nz, 0, 1)
    rgb = np.array((240, 236, 222), np.float32) * sh[..., None]
    rgb = cv2.resize(rgb, (w // S, h // S), interpolation=cv2.INTER_AREA); al = cv2.resize(al, (w // S, h // S), interpolation=cv2.INTER_AREA)
    blend(layer, int(x - w / S / 2), int(y - h / S), np.minimum(rgb, 255), al)

def heart(layer, x, y, s, a=1.0, col=(255, 104, 128)):
    S = 3; n = int(s * S)
    m = np.zeros((n, n), np.float32); t_ = np.linspace(0, 2 * math.pi, 80)
    hx = 16 * np.sin(t_) ** 3; hy = -(13 * np.cos(t_) - 5 * np.cos(2 * t_) - 2 * np.cos(3 * t_) - np.cos(4 * t_))
    pts = np.stack([n / 2 + hx * n / 36, n / 2 + hy * n / 36 + n * 0.05], 1).astype(np.int32)
    cv2.fillPoly(m, [pts], 1.0, cv2.LINE_AA)
    m = cv2.resize(m, (n // S, n // S), interpolation=cv2.INTER_AREA)
    blend(layer, int(x - n / S / 2), int(y - n / S / 2), col, m * a)
    soft_ellipse(layer, x - s * 0.18, y - s * 0.12, s * 0.08, s * 0.05, (255, 230, 236), 0.8 * a, blur=1, ang=-30)

def sparkle(layer, x, y, s, a, col=(255, 230, 150)):
    m = np.zeros((int(4 * s) + 4, int(4 * s) + 4), np.float32); c = m.shape[0] // 2
    cv2.line(m, (c - int(2 * s), c), (c + int(2 * s), c), 1.0, 2, cv2.LINE_AA)
    cv2.line(m, (c, c - int(2 * s)), (c, c + int(2 * s)), 1.0, 2, cv2.LINE_AA)
    cv2.circle(m, (c, c), max(1, int(s * 0.3)), 1.0, -1, cv2.LINE_AA)
    blend(layer, int(x - c), int(y - c), col, cv2.GaussianBlur(m, (0, 0), 0.8) * a)

# ---------------- base (turned walnut + brass) ----------------
BX0, BX1 = 150, 930
def make_base():
    h = 1440 - 1150; w = BX1 - BX0
    rgb = np.zeros((h, w, 3), np.float32); al = np.zeros((h, w), np.float32)
    ys = np.arange(h); cx = w / 2
    for y in ys:
        Y = 1150 + y
        if Y < 1196: hw = 300 + (Y - 1150) * 0.4       # brass collar
        elif Y < 1400: hw = 318 + (Y - 1196) * 0.22    # wood body, flaring
        else: hw = 368
        x = np.arange(w) - cx
        al[y] = np.clip(hw - np.abs(x) + 0.5, 0, 1)
        u = np.clip(x / hw, -1, 1)
        cyl = 0.55 + 0.6 * np.clip(np.cos((u + 0.25) * 1.45), 0, 1) ** 1.2
        if Y < 1196 or Y >= 1396:
            base = np.array(BRASS, np.float32); spec_ = np.exp(-((u + 0.38) / 0.07) ** 2) * 0.8
            rgb[y] = base * cyl[:, None] * (0.85 + 0.15 * math.sin((Y - 1150) * 0.3)) + 255 * spec_[:, None] * 0.6
        else:
            base = np.array((96, 54, 32), np.float32); spec_ = np.exp(-((u + 0.35) / 0.12) ** 2) * 0.25
            rgb[y] = base * cyl[:, None] + 255 * spec_[:, None] * 0.35
    grain = fbm(h, w, 44, 4, 2) * 0.06 + cv2.resize(np.random.default_rng(4).normal(0, 1, (h, 10)).astype(np.float32), (w, h)) * 0.04
    rgb *= (1 + grain)[..., None]
    for Y in (1196, 1396):
        rgb[Y - 1150 - 2:Y - 1150 + 2] *= 0.5
    # plaque
    px0, px1, py0, py1 = 330 - BX0, 750 - BX0, 1262 - 1150, 1360 - 1150
    pm = np.zeros((h, w), np.float32)
    cv2.rectangle(pm, (px0 + 14, py0), (px1 - 14, py1), 1.0, -1); cv2.rectangle(pm, (px0, py0 + 14), (px1, py1 - 14), 1.0, -1)
    for cx_, cy_ in ((px0 + 14, py0 + 14), (px1 - 14, py0 + 14), (px0 + 14, py1 - 14), (px1 - 14, py1 - 14)):
        cv2.circle(pm, (cx_, cy_), 14, 1.0, -1, cv2.LINE_AA)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
    brass = np.array((222, 182, 98), np.float32) * (1.08 - 0.3 * np.abs(yy - (py0 + 20) / h) * 3)[..., None]
    brass = brass.repeat(w, 1) * (1 + 0.04 * cv2.resize(np.random.default_rng(9).normal(0, 1, (h, 40)).astype(np.float32), (w, h)))[..., None]
    sh = cv2.GaussianBlur(pm, (0, 0), 3)
    rgb *= (1 - 0.5 * np.clip(np.roll(np.roll(sh, 5, 0), 3, 1) - pm, 0, 1))[..., None]
    rgb = rgb * (1 - pm[..., None]) + brass * pm[..., None]
    bev = np.clip(pm - np.roll(np.roll(pm, 3, 0), 3, 1), 0, 1)
    rgb += (bev * 90)[..., None]
    for sx in (px0 + 22, px1 - 22):
        cv2.circle(rgb, (sx, (py0 + py1) // 2), 6, (120, 90, 40), -1, cv2.LINE_AA)
        cv2.circle(rgb, (sx - 1, (py0 + py1) // 2 - 1), 3, (250, 220, 150), -1, cv2.LINE_AA)
    return np.clip(rgb, 0, 255), al
BASE_RGB, BASE_AL = make_base()

def plaque(img, text, dx=0, a=1.0):
    if not text or a <= 0: return
    size = 46
    while FC(size).getlength(text) > 330 and size > 22: size -= 2
    m = tmask(text, size, FC)
    h, w = m.shape; x0, y0 = int(540 + dx - w / 2), int(1311 - h / 2)
    blend(img, x0, y0 + 2, (255, 236, 180), m * 0.55 * a)
    blend(img, x0, y0, (74, 46, 16), m * 0.95 * a)

# ---------------- text ----------------
_TM = {}
def tmask(text, size, fn=None):
    fn = fn or FT
    k = (text, size, fn.__name__)
    if k not in _TM:
        f = fn(size); bb = f.getbbox(text); pad = 30
        im = Image.new("L", (bb[2] - bb[0] + 2 * pad, bb[3] - bb[1] + 2 * pad), 0)
        ImageDraw.Draw(im).text((pad - bb[0], pad - bb[1]), text, font=f, fill=255)
        _TM[k] = np.asarray(im).astype(np.float32) / 255
    return _TM[k]

def title(img, text, cy, size, col=FROST, a=1.0, sc=1.0, maxw=980):
    while FT(size).getlength(text) > maxw and size > 40: size -= 4
    m = tmask(text, size)
    if abs(sc - 1) > 0.01:
        m = cv2.resize(m, (max(2, int(m.shape[1] * sc)), max(2, int(m.shape[0] * sc))), interpolation=cv2.INTER_LINEAR)
    h, w = m.shape; x0, y0 = int(540 - w / 2), int(cy - h / 2)
    blend(img, x0 + 4, y0 + 7, (4, 6, 18), cv2.GaussianBlur(m, (0, 0), 5) * 0.75 * a)
    blend(img, x0, y0, (120, 180, 255) if col == FROST else col, cv2.GaussianBlur(m, (0, 0), 14) * 0.35 * a)
    blend(img, x0, y0, col, m * a)
    # frosty top sheen
    sheen = m * np.clip(1.15 - np.linspace(0, 1.6, h, dtype=np.float32)[:, None], 0, 1) * 0.25
    blend(img, x0, y0, (255, 255, 255), sheen * a)

def pop_title(img, lines, lt, full=False):
    """lines: [(text, cy, size, col, t0)] popping in with a little bounce."""
    for text, cy, size, col, t0 in lines:
        u = 1.0 if full else seq(lt, t0, 0.32)
        if u <= 0: continue
        title(img, text, cy, size, col, a=min(1, u * 2.2), sc=0.72 + 0.28 * back(u))

# ---------------- scenes (draw into the interior layer L, 800x800) ----------------
def wt(ln, k):
    i = min(ln["_w0"] + k, ln["_w1"] - 1); return words[i][1] - ln["_s"]

def click_at(ln):
    """Click when 'It's' is spoken (word 2), falling back to the spec's click_at."""
    if ln["_w1"] - ln["_w0"] > 2: return max(0.3, wt(ln, 2) - 0.08)
    return ln["scene"].get("click_at", 0.45)

def walkrot(t, speed=7.0, amp=7.0): return amp * math.sin(t * speed)

def in_hook(L, ln, lt, dur, t):
    nest(L, 520, 640, 120, 26, 26, seed=3)
    bob = 6 * abs(math.sin(t * 3.2))
    peng(L, 270, 640 - bob, 230, 1, "gentoo", flap=0.5 + 0.5 * math.sin(t * 6), pebble=True, rot=-6 + 3 * math.sin(t * 3.2))
    peng(L, 560, 630, 236, -1, "gentoo", flap=0.15, rot=4 * math.sin(t * 1.7))
    for k in range(3):
        ph = ((t * 0.55 + k / 3) % 1.0)
        heart(L, 420 + 30 * math.sin(ph * 6 + k), 370 - 220 * ph, 40 + 16 * ph, a=math.sin(ph * math.pi))

def in_tease(L, ln, lt, dur, t):
    # one precious pebble on a little snow plinth, sparkling; a shifty Adelie peeks from behind a drift
    soft_ellipse(L, 400, 600, 120, 34, (226, 236, 252), 1.0, blur=1)
    s = 1 + 0.05 * math.sin(t * 4)
    paste(L, pebble_spr(int(110 * s), int(78 * s), 7), 400, 560 - 8 * math.sin(t * 2.2))
    for k in range(4):
        ph = (t * 1.3 + k * 0.25) % 1.0
        sparkle(L, 400 + 70 * math.cos(k * 1.7), 540 + 46 * math.sin(k * 2.3), 10 * math.sin(ph * math.pi), math.sin(ph * math.pi))
    peek = eout(seq(lt, wt(ln, 5) - 0.2, 0.5))
    x = 700 - 120 * peek
    peng(L, x, 650, 220, -1, "adelie", flap=0.1, rot=-14 * peek, shadow=False)
    # foreground drift hides its body
    m = np.zeros((S2, S2), np.float32)
    cv2.ellipse(m, (690, 650), (150, 110), 0, 180, 360, 1.0, -1, cv2.LINE_AA)
    cv2.rectangle(m, (540, 650), (S2, S2), 1.0, -1)
    blend(L, 0, 0, (238, 244, 255), m)

def in_nest(L, ln, lt, dur, t):
    # Adelie on its own nest at the right, gentoo carrying pebbles in from the left to a growing nest
    nest(L, 580, 610, 92, 22, 22, seed=5)
    peng(L, 590, 610, 196, -1, "adelie", flap=0.1, rot=3 * math.sin(t * 1.4))
    n = 4 + 26 * seq(lt, 0.1, dur * 0.8)
    nest(L, 240, 650, 110, n, 30, seed=6)
    ph = (lt * 0.9) % 1.0
    x = 60 + 130 * eout(min(1, ph * 1.4))
    peng(L, x, 650, 196, 1, "gentoo", flap=0.4, pebble=ph < 0.75, rot=walkrot(lt))

def in_gift(L, ln, lt, dur, t):
    tw = wt(ln, 8) - 0.1
    nest(L, 520, 650, 130, 28, 28, seed=8)
    walk = eout(seq(lt, 0.0, max(0.6, tw * 0.8)))
    x = 120 + 190 * walk
    drop_ = seq(lt, tw, 0.35)
    peng(L, x, 650, 216, 1, "gentoo", flap=0.3 + 0.3 * math.sin(t * 7) * (1 - walk), pebble=drop_ < 0.05, rot=walkrot(lt) * (1 - walk) + (-14 * math.sin(drop_ * math.pi)))
    peng(L, 560, 640, 222, -1, "gentoo", flap=0.2 + 0.6 * seq(lt, tw + 0.4, 0.3), rot=10 * math.sin(seq(lt, tw + 0.2, 0.8) * math.pi))
    if drop_ > 0:
        pebble(L, 425 + 25 * drop_, 560 + 80 * drop_ * drop_, 34, 77)
    if lt > tw + 0.3:
        for k in range(4):
            ph = ((lt - tw - 0.3) * 0.6 + k / 4) % 1.0
            heart(L, 450 + 60 * math.sin(k * 2.1) + 20 * math.sin(ph * 6), 420 - 230 * ph, 36 + 14 * ph, a=math.sin(ph * math.pi))

HEAP = []
_hr = np.random.default_rng(21)
for layer_ in range(9):
    hw = 230 - layer_ * 24; yb = 690 - layer_ * 22
    for k in range(int(hw / 26)):
        HEAP.append((400 + _hr.uniform(-hw, hw), yb + _hr.uniform(-6, 6), _hr.uniform(26, 40), 300 + len(HEAP)))

MOUND = []
_hr = np.random.default_rng(23)
for layer_ in range(8):
    hw = 250 - layer_ * 18; yb = 690 - layer_ * 22
    for k in range(int(hw / 24)):
        MOUND.append((400 + _hr.uniform(-hw, hw), yb + _hr.uniform(-5, 5), _hr.uniform(28, 40), 700 + len(MOUND)))
MTOP = 690 - 7 * 22

def heap(L, n, dy=0, pts=None):
    for x, y, w, s in (pts or HEAP)[:int(n)]: pebble(L, x, y + dy, w, s)

def in_dry(L, ln, lt, dur, t):
    heap(L, len(MOUND), -40, MOUND)
    top = MTOP - 40
    wl = 700 - 150 * eout(seq(lt, 0.2, dur * 0.7))
    # meltwater: tint everything below the waterline
    yy = np.arange(S2, dtype=np.float32)[:, None]
    wm = np.clip(yy - wl, 0, 1) * np.ones((1, S2), np.float32)
    blend(L, 0, 0, (70, 140, 210), wm * 0.55)
    ripple = np.zeros((S2, S2), np.float32)
    pts = [(x, wl + 3 * math.sin(x * 0.05 + t * 4)) for x in range(0, S2, 8)]
    cv2.polylines(ripple, [np.array(pts, np.int32)], False, 1.0, 3, cv2.LINE_AA)
    blend(L, 0, 0, (220, 240, 255), ripple * 0.8)
    peng(L, 440, top + 2, 190, -1, "gentoo", flap=0.1, rot=2 * math.sin(t * 1.5), shadow=False)
    egg(L, 352, top + 14, 52); egg(L, 396, top + 18, 50)

def in_count(L, ln, lt, dur, t):
    th = wt(ln, 8) - 0.15
    n = int(18 + (len(HEAP) - 18) * eout(seq(lt, 0.0, max(0.8, th))))
    heap(L, n, -30)
    # pebbles raining onto the heap
    for k in range(5):
        ph = (lt * 1.6 + k / 5) % 1.0
        if lt < th + 0.5: pebble(L, 260 + k * 70, 260 + 330 * ph * ph, 30, 500 + k, alpha=min(1, 4 * (1 - ph)))
    if lt > th:
        for k in range(8):
            ph = seq(lt, th, 0.7)
            a_ = 2 * math.pi * k / 8
            sparkle(L, 400 + 220 * ph * math.cos(a_), 520 + 120 * ph * math.sin(a_), 12, 1 - ph)

def in_steal(L, ln, lt, dur, t):
    A = 0.1 * dur; B = 0.42 * dur; C = 0.52 * dur; D = 0.82 * dur
    grabbed = lt > B
    nest(L, 180, 660, 100, 18, 24, seed=11)
    # neighbour's nest (one pebble goes missing)
    pts = nest_pts(26, 590, 640, 110, 12)
    soft_ellipse(L, 590, 640, 115, 40, (150, 170, 210), 0.45, blur=4)
    for i, p in enumerate(pts):
        if grabbed and i == 2: continue
        pebble(L, p[0], p[1], p[2], p[3])
    turn = lt > D + 0.1
    peng(L, 620, 630, 216, -1 if turn else 1, "gentoo", flap=0.1 + 0.8 * seq(lt, D + 0.1, 0.2), rot=3 * math.sin(t * 1.3))
    if lt < B: x = 180 + (480 - 180) * ease(seq(lt, A, B - A))
    elif lt < C: x = 480
    else: x = 480 - 300 * eout(seq(lt, C, D - C))
    facing = 1 if lt < C else -1
    tiptoe = lt < B
    peng(L, x, 660 - (10 * abs(math.sin(lt * 9)) if tiptoe else 4 * abs(math.sin(lt * 16))), 196, facing, "adelie",
         flap=0.8 if tiptoe else 0.5 + 0.5 * math.sin(lt * 20), pebble=grabbed, rot=(-8 if tiptoe else 14 * facing * -1) + walkrot(lt, 14, 4))
    if turn:
        u = back(seq(lt, D + 0.1, 0.25))
        m = tmask("!", 120)
        m = cv2.resize(m, (max(2, int(m.shape[1] * u)), max(2, int(m.shape[0] * u))))
        blend(L, int(640 - m.shape[1] / 2), int(330 - m.shape[0] / 2), CORAL, m)

def in_end(L, ln, lt, dur, t):
    ca = click_at(ln)
    nest(L, 400, 650, 160, 30, 30, seed=14)
    peng(L, 330, 640, 220, 1, "gentoo", flap=0.2, rot=-4)
    peng(L, 470, 640, 226, -1, "gentoo", flap=0.2, rot=4)
    heart(L, 400, 360 + 8 * math.sin(t * 3), 70, a=seq(lt, ca, 0.3))
    if lt > ca:
        for k in range(14):
            ph = seq(lt, ca + 0.02 * k, 0.9); a_ = 2 * math.pi * k / 14
            sparkle(L, 400 + 300 * ph * math.cos(a_), 420 + 260 * ph * math.sin(a_), 14, (1 - ph) * (ph > 0))

INTERIOR = {"hook": in_hook, "tease": in_tease, "nest": in_nest, "gift": in_gift, "dry": in_dry,
            "count": in_count, "steal": in_steal, "end": in_end}

def outside(img, ln, lt, t, full):
    typ = ln["scene"]["type"]
    if typ == "hook":
        pop_title(img, [("PENGUINS FLIRT", 190, 128, FROST, 0.0), ("WITH PEBBLES", 345, 140, GOLD, 0.1)], lt, full)
        plaque(img, "GENTOO PENGUINS")
    elif typ == "tease":
        pop_title(img, [("NOT JUST", 170, 120, FROST, 0.0), ("ROMANCE", 310, 140, FROST, 0.1)], lt)
        tw = wt(ln, 5) - 0.15
        if lt > tw:
            plaque(img, "THE SNEAKY PART", a=seq(lt, tw, 0.2))
        else:
            plaque(img, "WAIT FOR IT...")
    elif typ == "nest":
        pop_title(img, [("NESTS MADE", 180, 126, FROST, 0.0), ("OF STONES", 330, 140, GOLD, 0.1)], lt)
        plaque(img, "GENTOO · ADÉLIE")
    elif typ == "gift":
        pop_title(img, [("A STONE", 180, 130, FROST, 0.0), ("AS A GIFT", 330, 140, GOLD, 0.1)], lt)
        plaque(img, "COURTSHIP")
    elif typ == "dry":
        pop_title(img, [("EGGS STAY", 180, 136, FROST, 0.0), ("DRY", 335, 150, ICE, 0.1)], lt)
        plaque(img, "ABOVE THE MELTWATER")
    elif typ == "count":
        th = wt(ln, 8) - 0.15
        if lt < th:
            pop_title(img, [("GOOD STONES", 180, 124, FROST, 0.0), ("ARE RARE", 330, 140, GOLD, 0.1)], lt)
            plaque(img, "RARE & PRECIOUS")
        else:
            pop_title(img, [("HUNDREDS", 200, 160, GOLD, 0.0), ("IN ONE NEST", 345, 104, FROST, 0.08)], lt - th)
            plaque(img, "HUNDREDS OF STONES")
    elif typ == "steal":
        pop_title(img, [("SO THEY", 170, 120, FROST, 0.0), ("STEAL THEM", 320, 150, CORAL, 0.1)], lt)
        plaque(img, "FROM THE NEIGHBORS")
    elif typ == "end":
        ca = click_at(ln)
        if lt < ca + 0.05: pop_title(img, [("SOUNDS FAKE?", 150, 120, FROST, 0.0)], lt)
        else: pop_title(img, [("IT'S TRUE.", 150, 140, GOLD, ca + 0.05)], lt)
        switch(img, lt, ca)
        plaque(img, "FOLLOW FOR MORE" if lt > ca + 0.3 else "PENGUIN PEBBLES")

def switch(img, lt, ca):
    on = eout(seq(lt, ca, 0.28))
    cx, cy, hw, hh = 540, 330, 230, 62
    m = np.zeros((H, W), np.float32)
    cv2.rectangle(m, (cx - hw + hh, cy - hh), (cx + hw - hh, cy + hh), 1.0, -1)
    cv2.circle(m, (cx - hw + hh, cy), hh, 1.0, -1, cv2.LINE_AA); cv2.circle(m, (cx + hw - hh, cy), hh, 1.0, -1, cv2.LINE_AA)
    y0, y1 = cy - hh - 4, cy + hh + 4
    sub = m[y0:y1]
    blend(img, 0, y0, (220, 235, 255), sub * 0.22)
    if on > 0:
        f = sub.copy(); f[:, int(cx - hw + 2 * hw * on):] = 0
        blend(img, 0, y0, ICE, f * 0.85)
    ring = cv2.subtract(cv2.dilate(sub, np.ones((5, 5), np.uint8)), sub)
    blend(img, 0, y0, (240, 248, 255), ring * 0.9)
    kx = cx - hw + hh + (2 * hw - 2 * hh) * on
    soft_ellipse(img, kx + 6, cy + 30, 58, 16, (0, 0, 0), 0.5, blur=5)
    paste(img, pebble_spr(124, 92, 3), kx, cy - 2 - 10 * math.sin(on * math.pi))
    for txt, x, col, a in (("FAKE", 160, CORAL, 1 - 0.55 * on), ("TRUE", 920, ICE, 0.45 + 0.55 * on)):
        mm = tmask(txt, 76); h_, w_ = mm.shape
        blend(img, int(x - w_ / 2) + 3, int(cy - h_ / 2) + 5, (4, 6, 18), cv2.GaussianBlur(mm, (0, 0), 4) * 0.7 * a)
        blend(img, int(x - w_ / 2), int(cy - h_ / 2), col, mm * a)

# ---------------- narration + music ----------------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32); tt = np.arange(n) / SR
C4 = 261.63
def glock(at, semi, g=0.06, dur=1.6):
    f = C4 * 2 * 2 ** (semi / 12); x = np.arange(int(dur * SR)) / SR
    s = (np.sin(2 * np.pi * f * x) * np.exp(-x * 2.6) + 0.35 * np.sin(2 * np.pi * f * 2.76 * x) * np.exp(-x * 7)
         + 0.15 * np.sin(2 * np.pi * f * 5.4 * x) * np.exp(-x * 14))
    place(music, at, s.astype(np.float32), g)
def bell_shake(at, g=0.03, dur=0.18):
    x = np.arange(int(dur * SR)) / SR
    nz = np.random.default_rng(int(at * 997) % 99999).normal(0, 1, len(x)); nz = np.diff(np.concatenate([[0], nz]))
    s = nz * np.exp(-x * 22) + 0.3 * sum(np.sin(2 * np.pi * f * x) for f in (5100, 6300, 7400)) * np.exp(-x * 30)
    place(music, at, s.astype(np.float32), g)
def bass(at, semi, g=0.12):
    f = C4 / 4 * 2 ** (semi / 12); x = np.arange(int(1.2 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * f * x) * np.exp(-x * 3) + 0.3 * np.sin(4 * np.pi * f * x) * np.exp(-x * 5)).astype(np.float32), g)
def tink(at, g=0.06):
    x = np.arange(int(0.7 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * 2793 * x) * np.exp(-x * 8) + 0.5 * np.sin(2 * np.pi * 4186 * x) * np.exp(-x * 12)).astype(np.float32), g)
# pad: C - Am - F - G, slow
chords = [(0, 4, 7, 11), (-3, 0, 4, 7), (-7, -3, 0, 5), (-5, -1, 2, 7)]
BPM = 104; BEAT = 60 / BPM; BAR = 3 * BEAT
pad = np.zeros(n, np.float32)
for bi in range(int(total / BAR) + 2):
    ch = chords[(bi // 2) % 4]; a0 = int(bi * BAR * SR); a1 = min(n, int((bi + 1) * BAR * SR))
    if a0 >= n: break
    x = tt[a0:a1]
    for s_ in ch:
        f = C4 * 2 ** (s_ / 12)
        pad[a0:a1] += (np.sin(2 * np.pi * f * x) + np.sin(2 * np.pi * f * 1.004 * x)) * 0.012
pad = np.convolve(pad, np.ones(600) / 600, mode="same")
music += pad
MEL = [7, 4, 0, 4, 7, 12, 9, 7, 4, 5, 4, 2, 0, 2, 4, 7, 9, 7, 5, 4, 2, 4, 0, -1]
roots = [0, -3, -7, -5]
b = 0; t0 = 0.0
while t0 < total - 0.6:
    bar = b // 3
    if b % 3 == 0: bass(t0, roots[(bar // 2) % 4], 0.10)
    else: bell_shake(t0, 0.025)
    glock(t0, MEL[b % len(MEL)], 0.05)
    if b % 3 == 2: glock(t0 + BEAT / 2, MEL[(b + 1) % len(MEL)] + 12, 0.025)
    b += 1; t0 += BEAT
hook_hit(music, 0.32); tink(0.02, 0.07); bell_shake(0.05, 0.05, 0.4)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]; typ = ln["scene"]["type"]
    if i > 0:
        whoosh(music, s0, 0.10, 0.5); bell_shake(s0 - 0.1, 0.05, 0.5); tink(s0 + 0.05, 0.045)
    if typ == "end":
        c = s0 + click_at(ln)
        tink(c, 0.09); bell_shake(c, 0.06, 0.6)
        for j, sm in enumerate((0, 4, 7, 12, 16)): glock(c + 0.06 + j * 0.07, sm, 0.06)
write_audio(voice, music, work + "_audio.wav", music_gain=0.62, duck=0.45)

# ---------------- compositing ----------------
groups = caption_groups(words, 3)
CAP_Y = 1624
_CM = {}
def cmask(w, size):
    k = (w, size)
    if k not in _CM:
        f = FC(size); bb = f.getbbox(w); pad = 14
        im = Image.new("L", (bb[2] - bb[0] + 2 * pad, int(size * 1.3) + 2 * pad), 0)
        ImageDraw.Draw(im).text((pad - bb[0], pad + size * 0.98), w, font=f, fill=255, anchor="ls")
        m = np.asarray(im).astype(np.float32) / 255
        o = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        _CM[k] = (m, o, f.getlength(w))
    return _CM[k]
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0].upper() for i in g]; size = 90
    while sum(cmask(w, size)[2] for w in ws) + 28 * (len(ws) - 1) > 980 and size > 50: size -= 4
    wl = [cmask(w, size)[2] for w in ws]
    x = (W - sum(wl) - 28 * (len(ws) - 1)) / 2
    for i, w, ww in zip(g, ws, wl):
        m, o, _ = cmask(w, size); act = words[i][1] <= t < words[i][2]
        x0, y0 = int(x) - 14, int(CAP_Y - size * 0.66) - 14
        blend(img, x0 + 3, y0 + 6, (0, 0, 0), cv2.GaussianBlur(o, (0, 0), 4) * 0.6)
        blend(img, x0, y0, NAVY, o)
        blend(img, x0, y0, GOLD if act else FROST, m)
        x += ww + 28

def interior(t, i):
    ln = spec["lines"][i]
    lt = max(0.0, t - ln["_s"]) if i else t; dur = ln["_se"] - ln["_s"]
    L = BACKDROP.copy()
    off = int(t * 14) % S2
    au = np.roll(AUR, -off, 1)[:, :S2] * (0.75 + 0.25 * math.sin(t * 0.9))
    L[:360] = L[:360] + AURC * au[..., None] * 0.55
    INTERIOR[ln["scene"]["type"]](L, ln, lt, dur, t)
    return L

def snow(L, t, flurry):
    m = np.zeros((S2, S2), np.float32)
    for x0, y0, sp_, sz, ph in FL:
        y = (y0 + sp_ * t) % (S2 + 20) - 10; x = x0 + 14 * math.sin(t * 1.1 + ph)
        cv2.circle(m, (int(x), int(y)), max(1, int(sz * 0.6)), 1.0, -1, cv2.LINE_AA)
    if flurry > 0.02:
        for a0, r0, w_, sz, k in BZ:
            a = a0 + w_ * t * k; rr_ = r0 * (0.8 + 0.2 * math.sin(t * 5 + a0))
            cv2.circle(m, (int(R + rr_ * math.cos(a)), int(R + rr_ * 0.85 * math.sin(a))), max(1, int(sz * 0.7)), flurry, -1, cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), 0.7)
    blend(L, 0, 0, (252, 253, 255), np.clip(m, 0, 1) * 0.95)
    if flurry > 0.02:
        mist = cv2.GaussianBlur(INSIDE, (0, 0), 30) * flurry * 0.78
        blend(L, 0, 0, (232, 240, 252), mist)

SHAKE = 0.55
def frame(t, fi):
    lines = spec["lines"]; ln = active_line(spec, t, lead=0.0) or lines[0]; i = lines.index(ln)
    # shake / flurry around the nearest scene start
    dx, fl = 0.0, 0.0
    for j in range(1, len(lines)):
        u = t - lines[j]["_s"]
        if -0.3 < u < SHAKE:
            env = math.exp(-((u + 0.05) / 0.28) ** 2)
            dx = 30 * math.sin(u * 2 * math.pi * 5.5) * env
            fl = max(fl, math.exp(-(u / 0.2) ** 2))
    if t > total - 0.45:  # loop: brief flurry back to the hook
        fl = max(fl, math.sin(math.pi * min(1, (t - (total - 0.45)) / 0.45)) * 0.8)
    room = ROOM_A * (0.5 + 0.5 * math.sin(t * 1.3)) + ROOM_B * (0.5 - 0.5 * math.sin(t * 1.3))
    img = room.copy()
    L = interior(t, i)
    if t > total - 0.45 and (t - (total - 0.45)) / 0.45 > 0.5:
        L = interior(0.0, 0)
    snow(L, t, fl)
    G = cv2.remap(L, MAPX, MAPY, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    G = G * (1 - RIM[..., None]) + np.array((200, 222, 250), np.float32) * RIM[..., None]
    G = G + 255 * HL[..., None]
    gx0 = int(GX - R + dx); gy0 = GY - R
    blend(img, gx0, gy0, G, INSIDE)
    blend(img, gx0, gy0, (230, 240, 255), EDGE * 0.6)
    blend(img, BX0 + int(dx * 0.5), 1150, BASE_RGB, BASE_AL)
    # outside text (titles / switch / plaque)
    if t > total - 0.45 and (t - (total - 0.45)) / 0.45 > 0.5:
        outside(img, lines[0], 0.0, t, True)
    else:
        lt = max(0.0, t - ln["_s"]) if i else t
        outside(img, ln, lt, t, i == 0)
    caption(img, t)
    y = 1858; pw = (W - 120) * t / total
    m = np.zeros((10, W), np.float32); cv2.line(m, (60, 5), (W - 60, 5), 1.0, 3, cv2.LINE_AA)
    blend(img, 0, y - 5, (255, 255, 255), m * 0.15)
    if pw > 1:
        m[:] = 0; cv2.line(m, (60, 5), (int(60 + pw), 5), 1.0, 4, cv2.LINE_AA); blend(img, 0, y - 5, GOLD, m)
        soft_ellipse(img, 60 + pw, y, 7, 7, (255, 255, 255), 1.0, blur=1)
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
