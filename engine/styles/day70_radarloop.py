"""Day 70 — RADAR-LOOP style (lightning flashes about 45 times every second).
A TV-weather radar loop, played straight:
- dark slate map of a fictional coastline (crisp coast lines, faint lat/lon grid), slow zoom;
- precipitation as blocky radar BINS (6 px) in the classic reflectivity ramp (light green -> green -> yellow -> orange
  -> red -> magenta), animated from drifting noise inside moving storm cells;
- lightning as strike-network markers: a white flash + expanding ring, then a '+' that ages yellow -> orange -> red;
- vertical radar CROSS-SECTION of a thundercloud (altitude grid, binned reflectivity, procedural branching bolts:
  cyan in-cloud, yellow cloud-to-ground);
- satellite view: shaded globe of fictional continents with graticule, night side, flashes on the surface and an
  orbiting satellite with a scan footprint; flat world map that fills up with a year of flashes;
- HUD chrome: LIVE tag, loop clock, flash counter, strike-age legend; Barlow Condensed headlines on dark slabs
  with a yellow tab, DM Mono data;
- cuts are a data refresh: a bright scan line wipes top -> bottom with glitchy bins on the front;
- ending: the reflectivity legend bar becomes the FAKE -> TRUE switch; a strike marker is the knob.
Music: original D-minor synth weather bed (pulsing bass, pad, data ticks), thunder rolls and crackles.
Usage: python3 engine/styles/day70_radarloop.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]
B = 6; GW, GH = W // B, H // B            # radar bin grid 180 x 320

_F = {}
def F(kind, s):
    k = (kind, int(s))
    if k not in _F:
        _F[k] = ImageFont.truetype(f"{FONTS}/{'BarlowCondensed-Bold.ttf' if kind == 'b' else 'DMMono-Medium.ttf'}", int(s))
    return _F[k]

C = lambda *v: np.array(v, np.float32)
OCEAN = C(9, 17, 27); LAND = C(24, 36, 40); COAST = C(84, 112, 120); GRID = C(30, 46, 58)
WHITE = C(240, 244, 246); YEL = C(255, 214, 10); ORG = C(255, 140, 30); RED = C(232, 44, 52); CYAN = C(110, 230, 255)
MAG = C(214, 70, 210)
Y8 = (255, 214, 10); W8 = (240, 244, 246); R8 = (232, 44, 52); C8 = (110, 230, 255); D8 = (8, 14, 22)

def smooth(a, b, x): u = np.clip((x - a) / (b - a), 0, 1); return u * u * (3 - 2 * u)
def fbm(h, w, seed, octaves=4, base=32):
    r = np.random.default_rng(seed); out = np.zeros((h, w), np.float32); amp = 1.0
    for o in range(octaves):
        s = max(2, base >> o)
        n = r.normal(0, 1, (h // s + 2, w // s + 2)).astype(np.float32)
        out += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) * amp; amp *= 0.5
    return out / 1.6

# ---------- reflectivity ramp ----------
_stops = [(0.00, (0, 0, 0)), (0.20, (30, 120, 70)), (0.32, (40, 200, 90)), (0.48, (20, 150, 50)), (0.60, (240, 220, 40)),
          (0.72, (250, 150, 30)), (0.84, (230, 40, 40)), (1.00, (214, 70, 210))]
LUT = np.zeros((256, 3), np.float32)
for i in range(256):
    v = i / 255
    for (a, ca), (b, cb) in zip(_stops, _stops[1:]):
        if a <= v <= b:
            u = (v - a) / (b - a); LUT[i] = np.array(ca) * (1 - u) + np.array(cb) * u; break
def colorize(v):
    idx = np.clip(v * 255, 0, 255).astype(np.uint8)
    return LUT[idx], smooth(0.17, 0.24, v)
def up(a):   # bins -> full res, blocky
    return np.repeat(np.repeat(a, B, 0), B, 1)

# ---------- map ----------
def make_map():
    n = fbm(H // 2, W // 2, 11, 5, 160) + 0.35 * np.linspace(-1, 1, W // 2, dtype=np.float32)[None, :]
    m = cv2.resize(n, (W, H), interpolation=cv2.INTER_CUBIC) > 0.05
    m = m.astype(np.uint8)
    img = np.where(m[..., None] > 0, LAND, OCEAN).astype(np.float32)
    tex = fbm(H, W, 12, 3, 40)
    img *= (1 + 0.07 * tex[..., None])
    edge = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(np.float32)
    edge = cv2.GaussianBlur(edge, (0, 0), 0.8)
    for x in range(0, W, 135): img[:, x:x + 2] = img[:, x:x + 2] * 0.5 + GRID * 0.5
    for y in range(0, H, 135): img[y:y + 2] = img[y:y + 2] * 0.5 + GRID * 0.5
    img = img * (1 - edge[..., None]) + COAST * edge[..., None]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vig = 1 - 0.45 * (((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 2
    return (img * vig[..., None]).astype(np.float32)
MAP = make_map()
MAPG = (MAP.mean(2, keepdims=True) * C(1.0, 0.95, 0.85) * 1.15).astype(np.float32)   # archive (grey/sepia) version

N1 = fbm(GH * 2, GW * 2, 21, 4, 24); N2 = fbm(GH * 2, GW * 2, 22, 3, 12)
CELLS = [(300, 500, 230, 14, 9), (760, 760, 260, -10, 12), (420, 1130, 240, 16, -6), (860, 1300, 200, -12, -8),
         (180, 900, 170, 10, 14), (640, 300, 190, -8, 10)]
def envelope(x, y, t):
    e = 0
    for cx, cy, r, vx, vy in CELLS:
        e += np.exp(-(((x - cx - vx * t) ** 2 + (y - cy - vy * t) ** 2) / (r * r)))
    return e
GY, GX = np.mgrid[0:GH, 0:GW].astype(np.float32); GXf, GYf = GX * B + B / 2, GY * B + B / 2
def radar_field(t):
    M1 = np.float32([[1, 0, 20 + 1.6 * t], [0, 1, 30 + 1.0 * t]]); M2 = np.float32([[1, 0, 40 - 2.4 * t], [0, 1, 50 + 1.5 * t]])
    a = cv2.warpAffine(N1, M1, (GW, GH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    b = cv2.warpAffine(N2, M2, (GW, GH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    e = np.clip(envelope(GXf, GYf, t), 0, 1.2)
    return np.clip((0.62 * a + 0.38 * b) * 0.45 + e * 0.8 - 0.25, 0, 1)

def radar_map(t, grey=False, dim=1.0):
    base = (MAPG if grey else MAP).copy()
    v = radar_field(t)
    col, a = colorize(v)
    if grey: col = col.mean(2, keepdims=True) * C(1, 0.95, 0.85) * np.ones((1, 1, 3), np.float32)
    a = a * 0.82 * dim
    big = up(col); ba = up(a)[..., None]
    return base * (1 - ba) + big * ba

# ---------- strikes ----------
def make_strikes(rate, seed, t0=-3.5, t1=60):
    r = np.random.default_rng(seed); out = []; t = t0
    while t < t1:
        t += r.exponential(1 / rate)
        for _ in range(20):
            x, y = r.uniform(40, W - 40), r.uniform(120, 1500)
            if envelope(x, y, t) > 0.55: out.append((t, x, y)); break
    return np.array(out, np.float32)
STR = make_strikes(16, 1)
STR_ARCH = make_strikes(30, 2)
GLOW = None
def glow_sprite(r=60):
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    return np.exp(-(xx * xx + yy * yy) / (r * r / 5)).astype(np.float32)
GLOW = glow_sprite(70); GLOW_M = glow_sprite(36); GLOW_S = glow_sprite(20)
def add_glow(img, x, y, col, a, spr=GLOW):
    r = spr.shape[0] // 2; x, y = int(x), int(y)
    xa, ya, xb, yb = max(0, x - r), max(0, y - r), min(W, x + r + 1), min(H, y + r + 1)
    if xa >= xb or ya >= yb: return
    s = spr[ya - (y - r): yb - (y - r), xa - (x - r): xb - (x - r)] * a
    img[ya:yb, xa:xb] += s[..., None] * col
def age_col(a):
    if a < 1.0: return YEL * (1 - a) + ORG * a
    if a < 2.0: return ORG * (2 - a) + RED * (a - 1)
    return RED
def draw_strikes(img, t, strikes, grey=False, life=3.2, size=16):
    sel = strikes[(strikes[:, 0] <= t) & (strikes[:, 0] > t - life)]
    for st, x, y in sel:
        a = t - st
        if a < 0.18:
            k = 1 - a / 0.18
            add_glow(img, x, y, WHITE, 0.9 * k)
            cv2.circle(img, (int(x), int(y)), int(14 + 220 * a), tuple(float(c) for c in (WHITE * 0.8 * k)), 3, cv2.LINE_AA)
        col = WHITE if a < 0.1 else age_col(a)
        if grey: col = C(200, 196, 184)
        fade = 1 if a < life - 0.6 else (life - a) / 0.6
        c = tuple(float(v) for v in (col * fade + img[int(y), int(x)] * (1 - fade)))
        s = size
        cv2.line(img, (int(x - s), int(y)), (int(x + s), int(y)), (0, 0, 0), 9, cv2.LINE_AA)
        cv2.line(img, (int(x), int(y - s)), (int(x), int(y + s)), (0, 0, 0), 9, cv2.LINE_AA)
        cv2.line(img, (int(x - s), int(y)), (int(x + s), int(y)), c, 5, cv2.LINE_AA)
        cv2.line(img, (int(x), int(y - s)), (int(x), int(y + s)), c, 5, cv2.LINE_AA)

# ---------- bolts ----------
def bolt_path(p0, p1, seed, rough=0.22, depth=6):
    r = np.random.default_rng(seed); pts = [np.array(p0, np.float32), np.array(p1, np.float32)]
    for d in range(depth):
        new = [pts[0]]
        for a, b in zip(pts, pts[1:]):
            m = (a + b) / 2; dv = b - a; n = np.array([-dv[1], dv[0]]); L = np.linalg.norm(dv) + 1e-6
            m = m + n / L * r.normal(0, rough * L * 0.5)
            new += [m, b]
        pts = new
    return np.array(pts)
def bolt(seed, p0, p1, branches=3, rough=0.22):
    r = np.random.default_rng(seed + 1000); main = bolt_path(p0, p1, seed, rough)
    segs = [(main, 1.0)]
    for k in range(branches):
        i = int(r.uniform(0.15, 0.7) * len(main)); a = main[i]
        d = main[min(len(main) - 1, i + 8)] - a; ang = math.atan2(d[1], d[0]) + r.choice([-1, 1]) * r.uniform(0.4, 0.9)
        L = np.linalg.norm(main[-1] - main[0]) * r.uniform(0.18, 0.35)
        segs.append((bolt_path(a, a + L * np.array([math.cos(ang), math.sin(ang)]), seed + 7 * k + 3, rough, 4), 0.55))
    return segs
def draw_bolt(img, segs, col, k):
    if k <= 0.01: return
    g = np.zeros((H // 4, W // 4), np.float32); core = np.zeros((H, W), np.float32)
    for pts, w in segs:
        cv2.polylines(g, [(pts / 4).astype(np.int32)], False, 1.0 * w, max(1, int(4 * w)), cv2.LINE_AA)
        cv2.polylines(core, [pts.astype(np.int32)], False, 1.0, max(2, int(5 * w)), cv2.LINE_AA)
    g = cv2.GaussianBlur(g, (0, 0), 6) * 2.0 + cv2.GaussianBlur(g, (0, 0), 2) * 1.2
    core = cv2.GaussianBlur(core, (0, 0), 0.8)
    img += cv2.resize(g, (W, H))[..., None] * col * 0.5 * k
    c = np.clip(core * k * 1.4, 0, 1)[..., None]
    img[:] = img * (1 - c) + (WHITE * 0.75 + col * 0.25) * c

# ---------- cross-section ----------
GROUND_Y = 1360
def make_xsec():
    v = np.zeros((GH, GW), np.float32)
    x = (GXf - W / 2) / W; y = GYf
    hw = 0.15 + 0.06 * smooth(900, 1150, y) + 0.05 * np.sin(y / 70) * 0.3
    core = smooth(hw + 0.04, hw - 0.03, np.abs(x)) * smooth(GROUND_Y - 110, GROUND_Y - 250, y) * smooth(440, 560, y)
    anvil = smooth(0.47, 0.40, np.abs(x + 0.04 - 0.0002 * (y - 500))) * smooth(430, 480, y) * smooth(640, 590, y)
    shape = np.maximum(core, anvil * 0.8)
    n = fbm(GH, GW, 31, 4, 16)
    prof = 0.55 + 0.45 * np.exp(-((y - 1000) / 260) ** 2) * smooth(0.25, 0.0, np.abs(x))
    v = shape * (prof + 0.18 * n)
    return np.clip(v, 0, 1), shape
XS_V, XS_SHAPE = make_xsec()
def make_xsec_bg():
    img = np.zeros((H, W, 3), np.float32); yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    img[:] = OCEAN * (0.75 + 0.5 * yy)
    for k, y in enumerate(range(GROUND_Y, 300, -170)):
        img[y:y + 2, 120:W - 40] = img[y:y + 2, 120:W - 40] * 0.4 + GRID * 1.4 * 0.6
    g = fbm(1, W, 33, 3, 80)[0] * 18
    for x in range(W):
        gy = int(GROUND_Y + 8 + g[x]); img[gy:, x] = LAND * 1.1
        img[gy:gy + 3, x] = COAST
    return img
XS_BG = make_xsec_bg()
def xsec(t, dim=1.0):
    img = XS_BG.copy()
    v = XS_V * (1 + 0.08 * np.sin(t * 2 + GX * 0.3) * np.cos(GY * 0.2 - t))
    col, a = colorize(v); a = a * 0.85 * dim
    big = up(col); ba = up(a)[..., None]
    return img * (1 - ba) + big * ba
IC_BOLTS = [bolt(100 + i, (r0, y0), (r1, y1), 3, 0.25) for i, (r0, y0, r1, y1) in
            enumerate([(330, 820, 760, 700), (720, 1080, 380, 930), (280, 520, 820, 560), (600, 760, 430, 1150),
                       (400, 640, 700, 900), (760, 560, 360, 700)])]
CG_BOLT = bolt(200, (560, 1150), (640, GROUND_Y + 14), 3, 0.2)

# ---------- globe & world ----------
WT_H, WT_W = 360, 720
def make_world():
    n = fbm(WT_H, WT_W, 41, 5, 64)
    lat = np.linspace(1, -1, WT_H, dtype=np.float32)[:, None]
    land = (n - 0.25 * np.abs(lat) ** 3) > 0.12
    return land.astype(np.float32)
WORLD = make_world()
def globe(img, cx, cy, R, rot, t, flashes=True):
    R2 = int(R * 1.25); x0, y0 = int(cx - R2), int(cy - R2); S = 2 * R2
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    nx = (xx - R2) / R; ny = (yy - R2) / R; rr = nx * nx + ny * ny; inside = rr < 1
    nz = np.sqrt(np.clip(1 - rr, 0, 1)); tilt = 0.35
    y2 = ny * math.cos(tilt) - nz * math.sin(tilt); z2 = ny * math.sin(tilt) + nz * math.cos(tilt)
    lat = np.arcsin(np.clip(-y2, -1, 1)); lon = np.arctan2(nx, z2) + rot
    u = ((lon / (2 * math.pi)) % 1) * (WT_W - 1); v = (0.5 - lat / math.pi) * (WT_H - 1)
    land = cv2.remap(WORLD, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
    col = OCEAN * 1.6 * (1 - land[..., None]) + C(40, 66, 64) * land[..., None]
    grat = (np.abs(((lon * 180 / math.pi) % 30) - 15) > 14.2) | (np.abs(((lat * 180 / math.pi) % 30) - 15) > 14.2)
    col = np.where(grat[..., None], col * 0.6 + GRID * 1.6 * 0.4, col)
    light = np.clip(0.25 + 0.95 * (nx * -0.55 + nz * 0.75 + ny * -0.3), 0.12, 1.15)
    col = col * light[..., None]
    rim = smooth(0.82, 1.0, rr) * inside
    col = col + CYAN * 0.35 * rim[..., None]
    a = np.clip((1 - rr) * R / 1.5, 0, 1)[..., None] * inside[..., None]
    reg = img[y0:y0 + S, x0:x0 + S]
    halo = np.exp(-np.clip(np.sqrt(rr) - 1, 0, 9) * 14) * (~inside)
    reg[:] = reg * (1 - a) + col * a + CYAN[None, None] * 0.28 * halo[..., None]
    pts = []
    if flashes:
        r = np.random.default_rng(int(t * 12))
        for _ in range(9):
            for _ in range(30):
                px, py = r.uniform(-0.92, 0.92), r.uniform(-0.75, 0.88)
                if px * px + py * py < 0.85 and land[int(py * R + R2), int(px * R + R2)] > 0.5: break
            pts.append((cx + px * R, cy + py * R))
    return pts

WORLD_FLASH = None
def make_world_points(n=2600):
    r = np.random.default_rng(55); pts = []
    while len(pts) < n:
        u, v = r.uniform(0, 1), r.uniform(0.12, 0.88)
        lat = (0.5 - v) * 2
        land = WORLD[int(v * (WT_H - 1)), int(u * (WT_W - 1))]
        p = (0.9 if land > 0.5 else 0.08) * math.exp(-(lat / 0.45) ** 2)
        if r.random() < p: pts.append((u, v, r.random()))
    return pts
WPTS = make_world_points()
WM_X, WM_Y, WM_W = 50, 640, 980
WM = cv2.resize(WORLD, (WM_W, WM_W // 2), interpolation=cv2.INTER_LINEAR)
def world_map(img):
    h = WM_W // 2; reg = img[WM_Y:WM_Y + h, WM_X:WM_X + WM_W]
    col = OCEAN * 1.5 * (1 - WM[..., None]) + C(40, 66, 64) * WM[..., None]
    reg[:] = col
    for k in range(1, 12): reg[:, int(k * WM_W / 12)] = reg[:, int(k * WM_W / 12)] * 0.5 + GRID * 0.9
    for k in range(1, 6): reg[int(k * h / 6)] = reg[int(k * h / 6)] * 0.5 + GRID * 0.9
    edge = cv2.morphologyEx((WM > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(np.float32)
    reg[:] = reg * (1 - edge[..., None]) + COAST * edge[..., None]
    cv2.rectangle(img, (WM_X - 2, WM_Y - 2), (WM_X + WM_W + 1, WM_Y + h + 1), tuple(float(v) for v in COAST), 2)

# ---------- type & HUD (PIL overlay) ----------
def slab_text(d, lines, y, prog=1.0, x=None):
    """TV-weather headline: each line on a dark slab with a yellow tab, slides in from the left."""
    for i, (s, size, col) in enumerate(lines):
        f = F("b", size); w = f.getlength(s)
        while w > W - 150 and size > 50: size -= 6; f = F("b", size); w = f.getlength(s)
        u = eout((prog * 1.0 - i * 0.12) / 0.5) if prog < 1 else 1.0
        if u <= 0: y += int(size * 1.02) + 16; continue
        x0 = (W - w) / 2 if x is None else x
        x0 -= (1 - u) * 120
        pad = 22
        d.rectangle([x0 - pad, y + size * 0.08, x0 + w + pad, y + size * 1.04], fill=D8 + (int(215 * u),))
        d.rectangle([x0 - pad - 12, y + size * 0.08, x0 - pad, y + size * 1.04], fill=Y8 + (int(255 * u),))
        d.text((x0 + 3, y - size * 0.12 + 4), s, font=f, fill=(0, 0, 0, int(160 * u)))
        d.text((x0, y - size * 0.12), s, font=f, fill=tuple(int(c) for c in col) + (int(255 * u),))
        y += int(size * 1.02) + 16
    return y
def mono(d, s, x, y, size=34, col=W8, a=255, anchor="la"):
    d.text((x, y), s, font=F("m", size), fill=col + (a,), anchor=anchor)
def hud(d, t, tag="RADAR LOOP", live=True, clock=True):
    d.rectangle([40, 48, 40 + F("m", 30).getlength(tag) + 74, 96], fill=D8 + (220,))
    if live and int(t * 2) % 2 == 0: d.ellipse([54, 60, 78, 84], fill=R8 + (255,))
    elif live: d.ellipse([54, 60, 78, 84], outline=R8 + (255,), width=3)
    mono(d, tag, 92, 56, 30)
    if clock:
        s = f"T+{int(t // 60):02d}:{t % 60:05.2f}"
        w = F("m", 30).getlength(s)
        d.rectangle([W - 60 - w - 20, 48, W - 40, 96], fill=D8 + (220,))
        mono(d, s, W - 50 - w, 56, 30, Y8)
def legend(d, y=1478):
    d.rectangle([40, y - 12, W - 40, y + 46], fill=D8 + (200,))
    mono(d, "STRIKE AGE", 60, y, 28, (170, 186, 196))
    for i, (lab, col) in enumerate([("0-1s", (255, 214, 10)), ("1-2s", (255, 140, 30)), ("2-3s", (232, 44, 52))]):
        x = 290 + i * 250
        d.line([x, y + 17, x + 30, y + 17], fill=col, width=6); d.line([x + 15, y + 2, x + 15, y + 32], fill=col, width=6)
        mono(d, lab, x + 46, y, 28)

# ---------- scenes: each returns (img float, post(O, d)) ----------
def zoom(img, t, s0=1.0, s1=1.06, dur=30):
    s = s0 + (s1 - s0) * min(1, t / dur)
    M = cv2.getRotationMatrix2D((W / 2, 760), 0, s)
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def hook(ln, lt, dur, t):
    img = radar_map(t); draw_strikes(img, t, STR)
    img = zoom(img, t, 1.0, 1.05, 30)
    cnt = int(45 * (t + 0.0)) + 3
    def post(O, d):
        hud(d, t, "LIGHTNING · LIVE")
        y = slab_text(d, [("LIGHTNING FLASHES", 112, WHITE)], 210)
        f = F("b", 300); s = "45×"; w = f.getlength(s)
        d.text(((W - w) / 2 + 6, y - 50 + 8), s, font=f, fill=(0, 0, 0, 170))
        d.text(((W - w) / 2, y - 50), s, font=f, fill=Y8 + (255,))
        slab_text(d, [("EVERY SECOND", 112, WHITE)], y + 250)
        d.rectangle([W / 2 - 250, 1360, W / 2 + 250, 1440], fill=D8 + (220,))
        mono(d, f"FLASHES {cnt:06,d}", W / 2, 1376, 44, Y8, anchor="ma")
        legend(d)
    return img, post

IC_T = [(0.15, 0), (0.55, 1), (0.95, 2), (1.3, 3), (1.75, 4), (2.2, 5), (2.6, 0), (3.0, 2)]
def ic_flashes(img, lt, sched, dimc=1.0):
    for t0, bi in sched:
        a = lt - t0
        if 0 <= a < 0.45:
            k = (1 - a / 0.45) ** 1.5 * (0.7 + 0.3 * math.sin(a * 60))
            draw_bolt(img, IC_BOLTS[bi], CYAN, k * dimc)
def tease(ln, lt, dur, t):
    img = xsec(t); ic_flashes(img, lt, IC_T)
    def post(O, d):
        hud(d, t, "CROSS-SECTION", live=False)
        for i, y in enumerate(range(GROUND_Y, 300, -170)): mono(d, f"{i * 3:>2}km", 40, y - 18, 26, (120, 140, 150))
        slab_text(d, [("MOST OF IT", 112, WHITE), ("NEVER TOUCHES", 128, YEL), ("THE GROUND", 112, WHITE)], 150, ease(lt / 0.5) if lt < 0.5 else 1)
        d.rectangle([W / 2 - 150, GROUND_Y + 50, W / 2 + 150, GROUND_Y + 110], fill=D8 + (220,))
        mono(d, "GROUND HITS: 0", W / 2, GROUND_Y + 62, 34, Y8, anchor="ma")
    return img, post

def archive(ln, lt, dur, t):
    img = radar_map(t, grey=True, dim=0.8); draw_strikes(img, t, STR_ARCH, grey=True, life=1.6, size=12)
    img = img * 0.85
    yy = np.arange(H)[:, None, None]; img = img * (0.93 + 0.07 * ((yy // 3) % 2))   # scanline archive look
    def post(O, d):
        hud(d, t, "ARCHIVE · 1925", live=False, clock=False)
        slab_text(d, [("1925 GUESS", 120, C(200, 196, 184))], 210, ease(lt / 0.5) if lt < 0.5 else 1)
        u = ease((lt - 0.5) / 0.6)
        f = F("b", 330); s = "100"; w = f.getlength(s)
        d.text(((W - w) / 2 - 60, 440), s, font=f, fill=(226, 220, 204, int(255 * u)))
        mono(d, "/SEC", (W + w) / 2 - 40, 690, 64, (226, 220, 204), int(255 * u))
        if lt > 1.6:
            q = ease((lt - 1.6) / 0.3)
            d.rectangle([W / 2 - 230, 900, W / 2 + 230, 980], fill=D8 + (int(220 * q),))
            mono(d, "ESTIMATE · NO SATELLITES", W / 2, 918, 36, (226, 220, 204), int(255 * q), "ma")
    return img, post

def sat_pos(lt):
    a = -2.4 + lt * 0.9
    return 540 + 470 * math.cos(a), 930 + 150 * math.sin(a), math.sin(a)
def satellite(d, x, y):
    d.rectangle([x - 18, y - 12, x + 18, y + 12], fill=(220, 226, 230, 255))
    for s in (-1, 1):
        d.rectangle([x + s * 26, y - 9, x + s * 70, y + 9] if s > 0 else [x - 70, y - 9, x - 26, y + 9], fill=(40, 90, 160, 255), outline=(150, 190, 230, 255), width=2)
    d.ellipse([x - 5, y + 10, x + 5, y + 20], fill=Y8 + (255,))
def globe_sc(ln, lt, dur, t):
    img = np.zeros((H, W, 3), np.float32); img[:] = OCEAN * 0.7
    r = np.random.default_rng(70);
    for _ in range(160):
        x, y = int(r.uniform(0, W)), int(r.uniform(0, H)); img[y:y + 2, x:x + 2] = C(90, 110, 130)
    pts = globe(img, 540, 930, 390, 1.4 + lt * 0.25, t)
    for i, (x, y) in enumerate(pts):
        ph = (t * 12 + i * 0.37) % 1
        add_glow(img, x, y, YEL, 0.7 * (1 - ph) ** 2, GLOW_M); add_glow(img, x, y, WHITE, 0.9 * (1 - ph) ** 4, GLOW_S)
    sx, sy, front = sat_pos(lt)
    if front > -0.2:   # scan footprint
        cone = np.zeros((H // 4, W // 4), np.float32)
        tri = np.array([[sx / 4, sy / 4], [(540 + (sx - 540) * 0.6 - 60) / 4, (930 + (sy - 930) * 0.3) / 4], [(540 + (sx - 540) * 0.6 + 60) / 4, (930 + (sy - 930) * 0.3) / 4]], np.int32)
        cv2.fillPoly(cone, [tri], 1.0); cone = cv2.GaussianBlur(cone, (0, 0), 2)
        img += cv2.resize(cone, (W, H))[..., None] * YEL * 0.18
    half = lt > 1.9
    def post(O, d):
        hud(d, t, "SATELLITE · OTD / LIS", live=True, clock=False)
        slab_text(d, [("COUNTED FROM SPACE", 104, WHITE)], 170, ease(lt / 0.5) if lt < 0.5 else 1)
        satellite(d, sx, sy)
        d.rectangle([W / 2 - 330, 1350, W / 2 + 330, 1500], fill=D8 + (225,))
        if not half:
            mono(d, "COUNTING", W / 2, 1360, 34, (170, 186, 196), anchor="ma")
            mono(d, f"{int(20 + 80 * (0.5 + 0.5 * math.sin(lt * 11))):>3} /SEC ?", W / 2, 1404, 70, W8, anchor="ma")
        else:
            u = ease((lt - 1.9) / 0.35)
            mono(d, "REAL AVERAGE", W / 2, 1360, 34, (170, 186, 196), anchor="ma")
            f = F("b", 96); s1 = "100"; s2 = "44 /SEC"
            w1, w2 = f.getlength(s1), f.getlength(s2); x = W / 2 - (w1 + 24 + w2) / 2
            d.text((x, 1384), s1, font=f, fill=(140, 150, 160, 255)); d.line([x - 6, 1440, x + w1 + 6, 1420], fill=R8 + (255,), width=10)
            d.text((x + w1 + 24, 1384 - 30 * (1 - u)), s2, font=f, fill=Y8 + (int(255 * u),))
    return img, post

def year(ln, lt, dur, t):
    img = np.zeros((H, W, 3), np.float32); img[:] = OCEAN * 0.8
    world_map(img)
    u = ease((lt - 0.1) / max(0.5, dur - 0.5))
    n = int(len(WPTS) * u); h = WM_W // 2
    lay = np.zeros((h, WM_W), np.float32)
    for (px, py, ph) in WPTS[:n]:
        cv2.circle(lay, (int(px * WM_W), int(py * h)), 3, 1.0, -1, cv2.LINE_AA)
    lay = cv2.GaussianBlur(lay, (0, 0), 3) * 1.4 + lay * 0.5
    v = np.clip(lay * 0.45 + 0.2 * (lay > 0.05), 0, 1)
    col, a = colorize(v)
    reg = img[WM_Y:WM_Y + h, WM_X:WM_X + WM_W]; reg[:] = reg * (1 - a[..., None] * 0.9) + col * a[..., None] * 0.9
    k = len(WPTS[:n])
    for (px, py, ph) in WPTS[max(0, n - 14):n]:
        add_glow(img, WM_X + px * WM_W, WM_Y + py * h, WHITE, 0.8, GLOW_S)
    cnt = int(1_000_000_000 * min(1, u * 1.08))
    mon = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
    def post(O, d):
        hud(d, t, "GLOBAL FLASH MAP", live=False, clock=False)
        slab_text(d, [("ONE YEAR OF", 112, WHITE), ("LIGHTNING", 140, YEL)], 200, ease(lt / 0.5) if lt < 0.5 else 1)
        for i, m in enumerate(mon):
            x = WM_X + (i + 0.5) * WM_W / 12; on = i <= int(u * 11.99)
            mono(d, m, x, WM_Y + h + 18, 26, Y8 if on else (90, 104, 112), anchor="ma")
        d.rectangle([W / 2 - 400, 1340, W / 2 + 400, 1490], fill=D8 + (225,))
        s = f"{cnt:,}" + ("+" if u > 0.97 else "")
        mono(d, s, W / 2, 1352, 84, Y8, anchor="ma")
        mono(d, "FLASHES PER YEAR", W / 2, 1446, 32, (170, 186, 196), anchor="ma")
    return img, post

INSIDE_SEQ = [(0.25, "ic", 0), (0.95, "ic", 1), (1.65, "ic", 3), (2.35, "cg", 0)]
def inside(ln, lt, dur, t):
    img = xsec(t)
    for t0, kind, bi in INSIDE_SEQ:
        a = lt - t0
        if 0 <= a < 0.55:
            k = (1 - a / 0.55) ** 1.5 * (0.7 + 0.3 * math.sin(a * 60))
            draw_bolt(img, CG_BOLT if kind == "cg" else IC_BOLTS[bi], YEL if kind == "cg" else CYAN, k)
            if kind == "cg" and a < 0.12: img += WHITE * 0.25 * (1 - a / 0.12)
    # after the sequence, gentle repeating in-cloud flicker
    if lt > 3.2: ic_flashes(img, (lt - 3.2) % 3.4, IC_T, 0.7)
    done = sum(1 for t0, _, _ in INSIDE_SEQ if lt >= t0)
    def post(O, d):
        hud(d, t, "CROSS-SECTION", live=False)
        for i, y in enumerate(range(GROUND_Y, 300, -170)): mono(d, f"{i * 3:>2}km", 40, y - 18, 26, (120, 140, 150))
        y = slab_text(d, [("3 IN 4", 150, YEL), ("STAY IN THE CLOUD", 104, WHITE)], 140, ease(lt / 0.5) if lt < 0.5 else 1)
        # tally
        x0 = W / 2 - 2 * 130 + 15
        for i, (t0, kind, _) in enumerate(INSIDE_SEQ):
            x = x0 + i * 130; on = i < done
            col = (C8 if kind == "ic" else Y8)
            d.rectangle([x, GROUND_Y + 40, x + 100, GROUND_Y + 110], fill=(col + (255,)) if on else D8 + (200,), outline=col + (255,), width=4)
            if on: mono(d, "IN" if kind == "ic" else "GND", x + 50, GROUND_Y + 56, 34, D8, anchor="ma")
    return img, post

def end(ln, lt, dur, t):
    img = radar_map(t, dim=0.55) * 0.55; draw_strikes(img, t, STR)
    img *= 0.9
    ca = ln["scene"].get("click_at", 0.45); u = ease((lt - ca) / 0.35)
    x0, x1, y = 200, 880, 960
    # legend-bar track
    bar = np.zeros((60, x1 - x0, 3), np.float32)
    ramp = LUT[np.clip(np.linspace(0.22, 1.0, x1 - x0) * 255, 0, 255).astype(int)]
    bar[:] = ramp[None]
    bins = (np.arange(x1 - x0) // 34) % 2; bar *= (0.88 + 0.12 * bins)[None, :, None]
    img[y - 30:y + 30, x0:x1] = img[y - 30:y + 30, x0:x1] * 0.15 + bar * 0.85
    cv2.rectangle(img, (x0 - 3, y - 33), (x1 + 2, y + 32), tuple(float(v) for v in WHITE), 3)
    kx = x0 + (x1 - x0) * u
    if lt - ca > 0.3 and lt - ca < 0.55:
        a = (lt - ca - 0.3) / 0.25
        add_glow(img, kx, y, WHITE, 1.5 * (1 - a)); cv2.circle(img, (int(kx), y), int(30 + 300 * a), tuple(float(v) for v in WHITE * (1 - a)), 4, cv2.LINE_AA)
    def post(O, d):
        hud(d, t, "VERDICT", live=True, clock=False)
        slab_text(d, [("SOUNDS FAKE?", 128, WHITE)], 330)
        if lt > ca + 0.25:
            q = ease((lt - ca - 0.25) / 0.25)
            slab_text(d, [("IT'S TRUE.", 160, YEL)], 1080, q)
        mono(d, "FAKE", x0, y - 110, 54, W8, int(255 * (1 - 0.6 * u)), "ma")
        mono(d, "TRUE", x1, y - 110, 54, Y8, int(255 * (0.4 + 0.6 * u)), "ma")
        # knob = strike marker
        d.ellipse([kx - 46, y - 46, kx + 46, y + 46], fill=D8 + (255,), outline=W8 + (255,), width=5)
        col = Y8 if u > 0.5 else W8
        d.line([kx - 26, y, kx + 26, y], fill=col + (255,), width=10); d.line([kx, y - 26, kx, y + 26], fill=col + (255,), width=10)
        if lt > ca + 0.45:
            slab_text(d, [("FOLLOW FOR MORE", 84, WHITE)], 1300, ease((lt - ca - 0.45) / 0.3))
    return img, post

SCENES = {"hook": hook, "tease": tease, "archive": archive, "globe": globe_sc, "year": year, "inside": inside, "end": end}

# ---------- narration + music ----------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32)
rng = np.random.default_rng(70)

def synth(f, dur, amp=1.0, harm=6, cut=1.0, att=0.01, rel=0.2):
    s = np.arange(int(dur * SR)) / SR
    sig = sum(np.sin(2 * np.pi * f * h * s) / h * (cut ** (h - 1)) for h in range(1, harm + 1))
    env = np.clip(s / att, 0, 1) * np.clip((dur - s) / rel, 0, 1)
    return (amp * sig * env).astype(np.float32)
def padc(freqs, dur):
    s = np.arange(int(dur * SR)) / SR
    sig = sum(np.sin(2 * np.pi * f * s) + 0.6 * np.sin(2 * np.pi * f * 1.006 * s) + 0.3 * np.sin(2 * np.pi * f * 2.003 * s) for f in freqs)
    env = np.clip(s / 0.6, 0, 1) * np.clip((dur - s) / 0.6, 0, 1)
    return (sig * env / len(freqs)).astype(np.float32)
def thunder(at, gain=0.3, dur=2.2):
    nn = int(dur * SR); x = np.cumsum(rng.normal(0, 1, nn)).astype(np.float32); x -= np.convolve(x, np.ones(800) / 800, "same")
    x /= np.abs(x).max() + 1e-6; s = np.arange(nn) / SR
    env = (1 - np.exp(-s * 25)) * np.exp(-s * 1.8) * (1 + 0.5 * np.sin(s * 23) * np.sin(s * 7))
    place(music, at, x * env, gain)
def crackle(at, gain=0.08):
    nn = int(0.09 * SR); s = np.arange(nn) / SR
    place(music, at, (rng.normal(0, 1, nn) * np.exp(-s * 60)).astype(np.float32), gain)
def tick(at, gain=0.03):
    nn = int(0.02 * SR); s = np.arange(nn) / SR
    x = rng.normal(0, 1, nn); x = x - np.convolve(x, np.ones(4) / 4, "same")
    place(music, at, (x * np.exp(-s * 300)).astype(np.float32), gain)

BPM = 104; BEAT = 60 / BPM; BAR = BEAT * 4
CH = [(146.83, 174.61, 220.0), (116.54, 146.83, 174.61), (174.61, 220.0, 261.63), (130.81, 164.81, 196.0)]   # Dm Bb F C
for k in range(int(total / BAR) + 1):
    ch = CH[k % 4]
    place(music, k * BAR, padc(ch, BAR + 0.5), 0.07)
    for e in range(8):
        place(music, k * BAR + e * BEAT / 2, synth(ch[0] / 2, BEAT / 2 * 0.9, 1.0, 6, 0.7, 0.005, 0.05), 0.06 if e % 2 == 0 else 0.04)
for k in range(int(total / (BEAT / 4))):
    tick(k * BEAT / 4, 0.025 if k % 4 == 0 else 0.012)
hook_hit(music, 0.35); thunder(0.05, 0.35)
for st, x, y in STR[(STR[:, 0] > 0) & (STR[:, 0] < spec["lines"][1]["_s"])][::3]: crackle(float(st), 0.05)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]; stype = ln["scene"]["type"]
    if i > 0: whoosh(music, s0 - 0.08, 0.09, 0.4); tick(s0 - 0.02, 0.12)
    if stype in ("tease",):
        for t0, _ in IC_T: crackle(s0 + t0, 0.05)
    if stype == "inside":
        for t0, kind, _ in INSIDE_SEQ:
            crackle(s0 + t0, 0.07)
            if kind == "cg": thunder(s0 + t0, 0.4)
    if stype == "globe":
        for k in range(4): place(music, s0 + 1.9 + k * 0.07, synth([587.33, 698.46, 880.0, 1174.66][k], 0.5, 1, 3, 0.4, 0.005, 0.3), 0.05)
    if stype == "end":
        c = s0 + ln["scene"].get("click_at", 0.45); tick(c, 0.2); thunder(c + 0.3, 0.3); crackle(c + 0.3, 0.15)
        for j, fq in enumerate((293.66, 440.0, 587.33, 880.0)): place(music, c + 0.3 + j * 0.08, synth(fq, 0.9, 1, 4, 0.5, 0.005, 0.5), 0.06)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.45)

# ---------- compositing ----------
groups = caption_groups(words, 3)
def caption(d, t):
    gi, g = group_at(groups, words, t)
    if g is None: return
    ws = [words[i][0] for i in g]; size = 80; f = F("b", size)
    while f.getlength(" ".join(ws)) > W - 220 and size > 44: size -= 4; f = F("b", size)
    gap = f.getlength(" ") + 14
    tw_ = sum(f.getlength(w) for w in ws) + gap * (len(ws) - 1); x = (W - tw_) / 2; y = 1590
    d.rectangle([x - 34 + 6, y - 14 + 8, x + tw_ + 34 + 6, y + size + 18 + 8], fill=(0, 0, 0, 140))
    d.rectangle([x - 34, y - 14, x + tw_ + 34, y + size + 18], fill=D8 + (240,))
    d.rectangle([x - 34, y - 14, x - 24, y + size + 18], fill=Y8 + (255,))
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2]; wl = f.getlength(w)
        if on: d.rectangle([x - 8, y - 4, x + wl + 8, y + size + 8], fill=Y8 + (255,))
        d.text((x, y - size * 0.14), w, font=f, fill=D8 if on else W8); x += wl + gap

def scene_layers(t, ln):
    lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]
    img, post = SCENES[ln["scene"]["type"]](ln, lt, dur, t)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("RGBA")
    O = Image.new("RGBA", (W, H), (0, 0, 0, 0)); post(O, ImageDraw.Draw(O)); im.alpha_composite(O)
    return np.asarray(im.convert("RGB")).astype(np.float32)

JIT = np.random.default_rng(9).uniform(-1, 1, GW).astype(np.float32)
def frame(t, fi):
    lines = spec["lines"]; ln = active_line(spec, t) or lines[0]; i = lines.index(ln)
    rgb = scene_layers(t, ln)
    if i > 0:   # data refresh: scan line wipes top -> bottom, glitchy bins on the front
        ph = (t - (ln["_s"] - 0.12)) / 0.4
        if ph < 1:
            old = scene_layers(ln["_s"] - 0.12, lines[i - 1])
            yf = -60 + (H + 120) * eout(ph)
            front = yf + up(JIT[None, :] * 40 * np.ones((1, 1), np.float32))[0][None, :] if False else yf + np.repeat(JIT, B)[None, :] * 40
            YY = np.arange(H, dtype=np.float32)[:, None]
            m = (YY < front).astype(np.float32)[..., None]
            rgb = rgb * m + old * (1 - m)
            band = np.exp(-((YY - front) / 10) ** 2)[..., None]
            rgb = rgb + (C(160, 255, 170) * 0.9 - rgb) * band * 0.8
    if t > total - 0.45:
        a = ease((t - (total - 0.45)) / 0.45)
        rgb = rgb * (1 - a) + scene_layers(lines[0]["_s"], lines[0]) * a
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).convert("RGBA")
    O = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(O)
    caption(d, t)
    d.rectangle([30, H - 16, W - 30, H - 6], fill=(240, 244, 246, 60))
    pw = int((W - 60) * t / total)
    if pw > 1: d.rectangle([30, H - 16, 30 + pw, H - 6], fill=Y8 + (240,))
    im.alpha_composite(O)
    return im.convert("RGB").tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
