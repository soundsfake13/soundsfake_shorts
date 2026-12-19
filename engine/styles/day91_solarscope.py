"""Day 91 — SOLAR SCOPE style (over a million Earths fit inside the Sun).
The whole video is the live feed of a hydrogen-alpha solar telescope:
- the Sun is rendered per pixel on a sphere: an equirectangular chromosphere map (mottled fbm, bright network ridges,
  plage patches, dark snaking filaments) is projected onto the disk and turns slowly with the Sun's rotation, mapped
  through an H-alpha ramp (deep crimson -> red-orange -> amber -> pale gold) with limb darkening and a bright rim;
- outside the limb: a spicule fringe and wispy prominences built from polar fbm that drifts outward, plus a faint halo;
- instrument overlay: thin amber reticle, degree ring with ticks around the disk, corner readouts in IBM Plex Mono
  (H-alpha 656.3 nm, blinking TRACKING dot, exposure), sensor grain;
- Earths are tiny shaded blue globes; 'fill' scenes pour a hex-packed field of Earth dots up through the disk behind a
  glowing amber fill line; a big procedural Earth (oceans, continents, clouds, terminator, atmosphere rim) for insets;
- titles: Anton caps (cream, amber, H-alpha orange, Earth blue) that 'expose' in with a short flash + rise;
- cuts: a hexagonal camera aperture closes and reopens (with a filter-wheel clunk);
- captions: Anton caps, cream with black outline, active word amber; amber progress line with a little sun head;
- ending: instrument slider whose knob is a tiny Sun: FAKE -> TRUE, track fills with H-alpha light; dissolves to hook.
Music: original slow A-minor solar drone (detuned additive pad, sine bass pulse), sparkle blips on counters.
Usage: python3 engine/styles/day91_solarscope.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

CREAM = (255, 242, 224); AMBER = (255, 184, 76); HA = (255, 98, 30); CRIMSON = (150, 24, 10)
BLUE = (96, 178, 255); INK = (4, 3, 3); DIM = (150, 120, 100)
CAP_Y = 1612

# ---------------- fonts / text ----------------
_F = {}
def font(kind, s):
    s = max(8, int(s)); k = (kind, s)
    if k not in _F:
        _F[k] = ImageFont.truetype(f"{FONTS}/" + ("Anton-Regular.ttf" if kind == "T" else "IBMPlexMono-Medium.ttf"), s)
    return _F[k]

_TM = {}
def tmask(txt, size, kind="T", track=0):
    k = (txt, size, kind, track)
    if k not in _TM:
        f = font(kind, size); pad = int(size * 0.3)
        widths = [f.getlength(c) for c in txt]
        tw = int(sum(widths) + track * max(0, len(txt) - 1))
        im = Image.new("L", (tw + 2 * pad, int(size * 1.45) + 2 * pad), 0); d = ImageDraw.Draw(im)
        x = pad
        for c, cw in zip(txt, widths):
            d.text((x, pad + size * 1.05), c, font=f, fill=255, anchor="ls"); x += cw + track
        _TM[k] = (np.asarray(im).astype(np.float32) / 255, pad, tw)
    return _TM[k]

def seq(lt, t0, d=0.5): return float(np.clip((lt - t0) / d, 0, 1))
def pin(lt, t0, d=0.35): return seq(lt, t0, d)

def blend(img, x0, y0, rgb, a):
    h, w = a.shape; X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(img.shape[1], x0 + w), min(img.shape[0], y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    aa = a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None]
    src = np.array(rgb, np.float32)[None, None] if isinstance(rgb, tuple) else rgb[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    reg = img[Y0:Y1, X0:X1]; reg[:] = reg * (1 - aa) + src * aa

def add(img, x0, y0, rgb, a):
    h, w = a.shape; X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(img.shape[1], x0 + w), min(img.shape[0], y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    img[Y0:Y1, X0:X1] += np.array(rgb, np.float32)[None, None] * a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None]

def title(img, segs, cx, cy, size, p=1.0, kind="T", maxw=960, glow=0.35, track=None, a=1.0):
    """segs: str or [(text, color)]. Exposure-in: rise + flash. cy = cap-height centre."""
    if p <= 0: return
    if isinstance(segs, str): segs = [(segs, CREAM)]
    if track is None: track = size * 0.02 if kind == "T" else size * 0.06
    gap = size * 0.24
    while True:
        ms = [tmask(s, size, kind, track) for s, _ in segs]
        tot = sum(m[2] for m in ms) + gap * (len(ms) - 1)
        if tot <= maxw or size < 30: break
        size = int(size * 0.95); track = track * 0.95; gap = size * 0.24
    x = cx - tot / 2; e = eout(p); dy = (1 - e) * 26; al = min(1.0, p * 1.6) * a
    flash = max(0.0, 1 - p * 2.2)
    for (s, col), (m, pad, tw) in zip(segs, ms):
        x0 = int(x - pad); y0 = int(cy - size * 1.05 + size * 0.37 - pad + dy)
        o = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        blend(img, x0 + 3, y0 + 6, INK, cv2.GaussianBlur(o, (0, 0), 6) * 0.85 * al)
        if glow > 0: add(img, x0, y0, col, cv2.GaussianBlur(m, (0, 0), size * 0.12) * glow * al)
        c = tuple(cc + (255 - cc) * flash for cc in col)
        blend(img, x0, y0, c, m * al)
        x += tw + gap

# ---------------- noise ----------------
def fbm(h, w, seed, oct_=5, base=4, gain=0.55):
    r = np.random.default_rng(seed); acc = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    for o in range(oct_):
        gh = max(2, int(base * 2 ** o)); gw = max(2, int(base * 2 ** o * w / h))
        acc += amp * cv2.resize(r.normal(0, 1, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp; amp *= gain
    a = acc / tot
    return (a - a.mean()) / (a.std() + 1e-6)

# ---------------- the Sun: chromosphere map ----------------
MS = 560                      # map pixels per radian
MH, MW = int(math.pi * MS), int((math.pi + 1.6) * MS)
def build_map():
    r = np.random.default_rng(91)
    coarse = fbm(MH, MW, 1, 4, 3)
    mott = fbm(MH, MW, 2, 3, 70, 0.6)
    n1 = fbm(MH, MW, 3, 3, 26, 0.5)
    net = np.exp(-(n1 / 0.22) ** 2)
    plage = np.clip((fbm(MH, MW, 4, 4, 4) - 0.9) * 1.2, 0, 1)
    plage = cv2.GaussianBlur(plage, (0, 0), 6)
    fil = np.zeros((MH, MW), np.float32)
    for k in range(9):
        x, y = r.uniform(0.1, 0.9) * MW, r.uniform(0.25, 0.75) * MH; ang = r.uniform(0, math.pi)
        pts = []
        for s in range(40):
            ang += r.normal(0, 0.18); x += math.cos(ang) * 9; y += math.sin(ang) * 5
            pts.append((int(x), int(y)))
        cv2.polylines(fil, [np.array(pts, np.int32)], False, 1.0, int(r.uniform(5, 11)), cv2.LINE_AA)
    fil = cv2.GaussianBlur(fil, (0, 0), 3.5) * (0.7 + 0.3 * np.clip(mott + 1, 0, 2) / 2)
    v = 0.52 + 0.09 * coarse + 0.07 * mott + 0.15 * net + 0.32 * plage - 0.42 * fil
    stops = [(0.0, (60, 4, 2)), (0.3, (150, 24, 8)), (0.5, (226, 70, 18)), (0.68, (255, 132, 40)),
             (0.85, (255, 196, 100)), (1.0, (255, 236, 180))]
    xs = [s[0] for s in stops]
    rgb = np.stack([np.interp(v, xs, [s[1][c] for s in stops]) for c in range(3)], -1).astype(np.float32)
    return rgb
SUNMAP = build_map()

# prominence polar noise (angle x radius)
PA, PR = 1440, 220
def _strands():
    r = np.random.default_rng(7); acc = np.zeros((PA, PR * 3), np.float32); amp = 1.0
    for o in range(4):
        ga, gr = 60 * 2 ** o, 6 * 2 ** o
        acc += amp * cv2.resize(r.normal(0, 1, (ga, gr)).astype(np.float32), (PR * 3, PA), interpolation=cv2.INTER_CUBIC); amp *= 0.55
    return (acc - acc.mean()) / acc.std()
PNOISE = np.clip(_strands(), -3, 3)
PPROM = [(-1.57, 0.10, 1.0), (0.55, 0.07, 0.75), (2.45, 0.09, 0.85), (-2.6, 0.05, 0.55), (1.3, 0.04, 0.5)]

_GEO = {}
def geo(R):
    """per-radius geometry: disk lon/lat, limb weight, alpha; annulus polar coords."""
    R = int(R)
    if R in _GEO: return _GEO[R]
    E = 230; S = 2 * (R + E)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    dx = (xx - S / 2 + 0.5) / R; dy = (yy - S / 2 + 0.5) / R
    rr = np.sqrt(dx * dx + dy * dy)
    alpha = np.clip((1 - rr) * R + 0.5, 0, 1)
    rc = np.clip(rr, 0, 0.99999)
    lat = np.arcsin(np.clip(dy, -0.99999, 0.99999))
    cl = np.cos(lat)
    lon = np.arcsin(np.clip(dx / np.maximum(cl, 1e-4), -1, 1))
    mu = np.sqrt(np.clip(1 - rc * rc, 0, 1))
    limb = (0.5 + 0.5 * mu ** 0.55)[..., None]
    rim = np.exp(-((1 - rc) * R / 7) ** 2)[..., None] * (rr < 1)[..., None]
    mapy = ((lat + math.pi / 2) * MS).astype(np.float32)
    mapx0 = ((lon + math.pi / 2) * MS).astype(np.float32)
    th = np.arctan2(dy, dx)
    d = (rr - 1) * R                         # px outside the limb
    _GEO[R] = dict(S=S, alpha=alpha, limb=limb, rim=rim, mapx0=mapx0, mapy=mapy, th=th, d=d, rr=rr)
    return _GEO[R]

def sun_layer(R, t, prom=1.0, rot=0.035):
    """returns (rgb premultiplied-ish, alpha_disk, glow_add) arrays of size S x S."""
    g = geo(R)
    off = (t * rot) * MS
    disk = cv2.remap(SUNMAP, g["mapx0"] + off, g["mapy"], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    disk = disk * g["limb"] + np.array((255, 170, 90), np.float32) * 0.35 * g["rim"]
    # outside: spicules, prominences, halo
    th, d = g["th"], g["d"]
    ai = ((th + math.pi) / (2 * math.pi) * PA).astype(np.int32) % PA
    rpx = np.clip(d, 0, PR - 1)
    ri = (rpx + (t * 22) % PR).astype(np.int32) + 0
    nz = PNOISE[ai, ri % (PR * 3)]
    spic_len = 9 + 7 * PNOISE[ai, 5]
    spic = np.clip(1 - d / np.maximum(spic_len, 2), 0, 1) * (d > -1) * (0.75 + 0.25 * np.sin(t * 7 + ai * 0.05))
    pr = np.zeros_like(d)
    for a0, wdt, st in PPROM:
        da = np.angle(np.exp(1j * (th - a0)))
        h = (0.12 + 0.22 * st) * R
        ang_w = np.exp(-(da / (wdt * (1 + 0.5 * np.clip(d, 0, None) / h))) ** 2)
        rad = np.clip(d / 6, 0, 1) * np.exp(-np.clip(d, 0, None) / h)
        pr += st * ang_w * rad * np.clip(0.2 + 0.75 * nz, 0, 1.8) ** 1.5
    pr *= prom * (0.9 + 0.1 * math.sin(t * 3.1))
    halo = np.exp(-np.clip(d, 0, None) / (0.1 * R)) * (d > 0) * 0.12
    glow = (spic * 0.9)[..., None] * np.array((255, 110, 36), np.float32) + \
        (pr * 1.5)[..., None] * np.array((255, 120, 40), np.float32) + (np.clip(pr - 0.6, 0, 1) * 0.8)[..., None] * np.array((255, 200, 120), np.float32) + \
        halo[..., None] * np.array((255, 90, 30), np.float32)
    glow *= (1 - g["alpha"])[..., None]
    return disk, g["alpha"], glow

def draw_sun(img, cx, cy, R, t, prom=1.0, dim=1.0):
    disk, a, glow = sun_layer(R, t, prom)
    S = geo(R)["S"]; x0, y0 = int(cx - S / 2), int(cy - S / 2)
    blend(img, x0, y0, disk * dim, a)
    h, w = a.shape; X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w), min(H, y0 + h)
    if X1 > X0 and Y1 > Y0:
        img[Y0:Y1, X0:X1] += glow[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] * dim

# ---------------- Earths ----------------
_ES = {}
def earth(r, seed=5):
    """big procedural Earth sprite: (rgb, alpha) of size 2r+8."""
    k = (r, seed)
    if k in _ES: return _ES[k]
    S = 2 * r + 8; yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    dx = (xx - S / 2) / r; dy = (yy - S / 2) / r; rr = np.sqrt(dx * dx + dy * dy)
    a = np.clip((1 - rr) * r + 0.5, 0, 1)
    z = np.sqrt(np.clip(1 - rr * rr, 0, 1))
    big = fbm(256, 512, seed, 5, 3)
    lat = np.arcsin(np.clip(dy, -1, 1)); lon = np.arcsin(np.clip(dx / np.maximum(np.cos(lat), 1e-3), -1, 1)) + 0.6
    mx = ((lon / (2 * math.pi)) % 1 * 511).astype(np.float32); my = ((lat / math.pi + 0.5) * 255).astype(np.float32)
    land = cv2.remap(big, mx, my, cv2.INTER_LINEAR)
    cl = cv2.remap(fbm(256, 512, seed + 1, 5, 6), mx, my, cv2.INTER_LINEAR)
    L = np.clip((land - 0.35) * 4, 0, 1)[..., None]
    ocean = np.array((22, 84, 190), np.float32) * (0.75 + 0.25 * z[..., None])
    gr = np.array((70, 150, 70), np.float32) * (1 - np.clip(land - 1.1, 0, 1)[..., None]) + \
        np.array((190, 160, 100), np.float32) * np.clip(land - 1.1, 0, 1)[..., None]
    col = ocean * (1 - L) + gr * L
    C = np.clip((cl - 0.5) * 1.8, 0, 1)[..., None] * 0.85
    col = col * (1 - C) + 245 * C
    lit = np.clip(0.25 + 0.95 * (-0.45 * dx - 0.5 * dy + 0.74 * z), 0.06, 1.15)[..., None]
    col = col * lit
    rim = np.exp(-((1 - rr) * r / (r * 0.08 + 1)) ** 2)[..., None] * (rr < 1)[..., None]
    col = col + np.array((120, 190, 255), np.float32) * 0.6 * rim
    sp = np.exp(-(((dx + 0.38) ** 2 + (dy + 0.42) ** 2) / 0.02))[..., None]
    col = col + 255 * 0.25 * sp
    _ES[k] = (np.clip(col, 0, 255).astype(np.float32), a.astype(np.float32))
    return _ES[k]

def paste(img, spr, cx, cy, al=1.0):
    rgb, a = spr; h, w = a.shape
    blend(img, int(cx - w / 2), int(cy - h / 2), rgb, a * al)

def dot_tile(sp=12, rd=5.0):
    """hex-packed Earth-dot pattern unit: returns (rgb, alpha) tile of (2*rowh, sp)"""
    rowh = sp * 0.866; T = 4
    th, tw = int(round(2 * rowh * T)), sp * T
    m = np.zeros((th, tw), np.float32); hi = np.zeros((th, tw), np.float32); gr = np.zeros((th, tw), np.float32)
    for (cx, cy) in ((tw / 2, rowh * T / 2), (0, rowh * T * 1.5), (tw, rowh * T * 1.5)):
        cv2.circle(m, (int(cx), int(cy)), int(rd * T), 1.0, -1, cv2.LINE_AA)
        cv2.circle(hi, (int(cx - rd * T * 0.35), int(cy - rd * T * 0.35)), int(rd * T * 0.38), 1.0, -1, cv2.LINE_AA)
        cv2.ellipse(gr, (int(cx + rd * T * 0.2), int(cy + rd * T * 0.15)), (int(rd * T * 0.45), int(rd * T * 0.3)), 30, 0, 360, 1.0, -1, cv2.LINE_AA)
    hi = cv2.GaussianBlur(hi, (0, 0), T); m2 = m
    sz = (sp, int(round(2 * rowh)))
    m = cv2.resize(m2, sz, interpolation=cv2.INTER_AREA); hi = cv2.resize(hi * m2, sz, interpolation=cv2.INTER_AREA)
    gr = cv2.resize(gr * m2, sz, interpolation=cv2.INTER_AREA)
    return m, hi, gr

_DF = {}
def dot_field(R):
    if R in _DF: return _DF[R]
    m, hi, gr = dot_tile()
    S = geo(R)["S"]
    reps = (S // m.shape[0] + 2, S // m.shape[1] + 2)
    M = np.tile(m, reps)[:S, :S]; HI = np.tile(hi, reps)[:S, :S]; GR = np.tile(gr, reps)[:S, :S]
    var = fbm(S, S, 11, 3, 10)
    base = np.array((70, 160, 255), np.float32) * (0.95 + 0.08 * var)[..., None]
    col = base * (1 - 0.6 * GR[..., None]) + np.array((90, 190, 110), np.float32) * 0.6 * GR[..., None]
    col = col + 255 * 0.7 * HI[..., None]
    _DF[R] = (np.clip(col, 0, 255), M)
    return _DF[R]

def draw_fill(img, cx, cy, R, frac, t):
    """Earth dots fill the disk from the bottom up to `frac` of its height."""
    if frac <= 0: return
    col, M = dot_field(R); g = geo(R); S = g["S"]
    yl = S / 2 + R - 2 * R * frac
    xs = np.arange(S, dtype=np.float32)
    wave = yl + 7 * np.sin(xs / 40 + t * 3) + 4 * np.sin(xs / 17 - t * 5)
    yy = np.arange(S, dtype=np.float32)[:, None]
    under = np.clip((yy - wave[None, :]) / 2 + 0.5, 0, 1)
    a = M * under * np.clip(g["alpha"] * 1.0, 0, 1) * (g["rr"] < 0.985)
    x0, y0 = int(cx - S / 2), int(cy - S / 2)
    # darken the sun a touch under the dots so they read
    blend(img, x0, y0, (6, 14, 40), under * g["alpha"] * 0.8)
    blend(img, x0, y0, col, a)
    if frac < 0.999:
        line = np.exp(-((yy - wave[None, :]) / 3.0) ** 2) * g["alpha"]
        add(img, x0, y0, AMBER, line * 0.9)

# ---------------- instrument overlay ----------------
def reticle(img, cx, cy, R, t, a=1.0):
    m = np.zeros((H, W), np.float32)
    for k in range(0, 360, 5):
        ang = math.radians(k + t * 1.5); L = 26 if k % 30 == 0 else 11
        r0 = R + 34
        p0 = (int(cx + r0 * math.cos(ang)), int(cy + r0 * math.sin(ang)))
        p1 = (int(cx + (r0 + L) * math.cos(ang)), int(cy + (r0 + L) * math.sin(ang)))
        cv2.line(m, p0, p1, 1.0, 2, cv2.LINE_AA)
    cv2.circle(m, (int(cx), int(cy)), int(R + 34), 0.6, 1, cv2.LINE_AA)
    for sgn in (-1, 1):
        cv2.line(m, (int(cx + sgn * (R + 70)), int(cy)), (int(cx + sgn * (R + 140)), int(cy)), 1.0, 2, cv2.LINE_AA)
    m[1500:] = 0
    blend(img, 0, 0, AMBER, m * 0.55 * a)

def hud(img, t):
    title(img, "H-ALPHA 656.3 nm", 235, 78, 30, 1.0, kind="M", maxw=400, glow=0.0, track=2)
    title(img, "TRACKING", 880, 78, 30, 1.0, kind="M", maxw=400, glow=0.0, track=2)
    if int(t * 2) % 2 == 0:
        soft(img, 765, 78, 9, (255, 60, 40), 1.0)
    title(img, "EXP 1/250 s", 165, 1790, 26, 1.0, kind="M", maxw=400, glow=0.0, track=2)
    title(img, f"T+{t:05.2f}", 915, 1790, 26, 1.0, kind="M", maxw=400, glow=0.0, track=2)
    # corner brackets
    m = np.zeros((H, W), np.float32)
    for (x, y, sx, sy) in ((40, 40, 1, 1), (W - 40, 40, -1, 1), (40, 1840, 1, -1), (W - 40, 1840, -1, -1)):
        cv2.line(m, (x, y), (x + sx * 60, y), 1.0, 2, cv2.LINE_AA); cv2.line(m, (x, y), (x, y + sy * 60), 1.0, 2, cv2.LINE_AA)
    blend(img, 0, 0, AMBER, m * 0.6)

def soft(img, cx, cy, r, col, a, blur=0):
    pad = int(r + blur * 3 + 3); m = np.zeros((2 * pad, 2 * pad), np.float32)
    cv2.circle(m, (pad, pad), max(1, int(r)), 1.0, -1, cv2.LINE_AA)
    if blur: m = cv2.GaussianBlur(m, (0, 0), blur)
    blend(img, int(cx - pad), int(cy - pad), col, m * a)

def line(img, p0, p1, col, th=2, a=1.0):
    m = np.zeros((H, W), np.float32); cv2.line(m, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), 1.0, th, cv2.LINE_AA)
    blend(img, 0, 0, col, m * a)

# ---------------- scenes ----------------
def wt(ln, k):
    k = min(k, ln["_w1"] - ln["_w0"] - 1); return words[ln["_w0"] + k][1] - ln["_s"]

def fmt(n): return f"{int(n):,}"

def sc_hook(img, ln, lt, t):
    cx, cy, R = 540, 1075, 425
    reticle(img, cx, cy, R, t, 0.8); draw_sun(img, cx, cy, R, t)
    draw_fill(img, cx, cy, R, 0.46 + 0.5 * eout(seq(lt, 0.0, 2.6)), t)
    title(img, "OVER A MILLION", 540, 215, 132, 1.0)
    title(img, [("EARTHS", BLUE), ("FIT INSIDE", CREAM)], 540, 365, 132, 1.0)
    title(img, [("THE", CREAM), ("SUN", HA)], 540, 515, 132, 1.0)

def sc_tease(img, ln, lt, t):
    z = eout(seq(lt, 0.0, 1.2))
    R = 1040; cx, cy = 540, 880 + R + int(90 * (1 - z))
    draw_sun(img, cx, cy, R, t, prom=1.6)
    # lock box on the main prominence
    k = eout(seq(lt, 0.25, 0.4)); bx, by = 540, cy - R - 110; s = 210 - 70 * k
    m = np.zeros((H, W), np.float32)
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = int(bx + sx * s), int(by + sy * s * 0.7)
            cv2.line(m, (x, y), (x - sx * 40, y), 1.0, 3, cv2.LINE_AA); cv2.line(m, (x, y), (x, y - sy * 40), 1.0, 3, cv2.LINE_AA)
    blend(img, 0, 0, AMBER, m * k)
    title(img, "THAT'S NOT EVEN", 540, 240, 128, pin(lt, 0.0))
    title(img, [("THE", CREAM), ("WEIRD", HA), ("PART", CREAM)], 540, 390, 150, pin(lt, wt(ln, 4) - 0.1))
    if lt > 0.9 and int(lt * 3) % 2 == 0:
        title(img, "WAIT FOR IT ...", 540, 545, 44, 1.0, kind="M", glow=0.2, track=6)

def sc_across(img, ln, lt, t):
    cx, cy, R = 540, 1100, 400
    reticle(img, cx, cy, R, t, 0.5); draw_sun(img, cx, cy, R, t)
    title(img, "ACROSS ITS FACE", 540, 220, 112, pin(lt, 0.0))
    k0 = wt(ln, 1) - 0.1; k1 = wt(ln, 10) + 0.1
    u = ease(seq(lt, k0, max(0.6, k1 - k0)))
    n = int(round(109 * u))
    title(img, fmt(n), 540, 410, 210, 1.0 if lt > k0 else 0.0, glow=0.5, maxw=900) if lt > k0 else None
    if lt > k0: title(img, [("EARTHS", BLUE)], 540, 560, 60, pin(lt, k0), glow=0.2)
    d = 2 * R / 109
    m = np.zeros((40, W), np.float32); hi = np.zeros((40, W), np.float32)
    for i in range(n):
        x = cx - R + d * (i + 0.5)
        cv2.circle(m, (int(x * 4), 80), int(d * 0.46 * 4), 1.0, -1, cv2.LINE_AA, 2)
        cv2.circle(hi, (int((x - d * 0.15) * 4), 74), int(d * 0.16 * 4), 1.0, -1, cv2.LINE_AA, 2)
    blend(img, 0, cy - 20, (0, 0, 0), cv2.GaussianBlur(m, (0, 0), 2) * 0.6)
    blend(img, 0, cy - 20, BLUE, m); blend(img, 0, cy - 20, (235, 245, 255), hi * 0.8)
    if n > 0:  # dimension line
        y = cy - 34; xe = cx - R + d * n
        line(img, (cx - R + 2, y), (xe, y), CREAM, 2, 0.9)
        line(img, (cx - R + 2, y - 10), (cx - R + 2, y + 10), CREAM, 2, 0.9); line(img, (xe, y - 10), (xe, y + 10), CREAM, 2, 0.9)
    # magnifier inset on the first Earth
    if lt > k0 + 0.3:
        p = eout(seq(lt, k0 + 0.3, 0.4)); ix, iy, ir = 300, 1395, 92
        line(img, (cx - R + d / 2, cy + 6), (ix + 40, iy - ir + 10), AMBER, 2, p)
        soft(img, ix, iy, ir + 6, AMBER, p); soft(img, ix, iy, ir + 2, (8, 6, 6), p)
        paste(img, earth(int(ir - 6)), ix, iy, p)
        title(img, "1 EARTH", ix + 215, iy + 10, 40, p, kind="M", glow=0.0, track=4, maxw=300)

def sc_fill(img, ln, lt, t, dur):
    cx, cy, R = 540, 1100, 400
    reticle(img, cx, cy, R, t, 0.5); draw_sun(img, cx, cy, R, t)
    k0 = wt(ln, 1)
    u = ease(seq(lt, k0, max(1.0, dur - k0 - 0.5)))
    draw_fill(img, cx, cy, R, u, t)
    title(img, "TO FILL IT", 540, 220, 112, pin(lt, 0.0))
    v = 1_300_000 * u
    title(img, fmt(round(v, -3) if u < 1 else 1_300_000), 540, 410, 190, pin(lt, k0 - 0.1), glow=0.5)
    ks = wt(ln, 9) - 0.1
    if lt > ks: title(img, "*SQUISHED TOGETHER, NO GAPS", 540, 555, 38, pin(lt, ks), kind="M", glow=0.0, track=3)

def sc_mass(img, ln, lt, t):
    cx, cy, R = 540, 1120, 280
    draw_sun(img, cx, cy, R, t)
    k0 = wt(ln, 2) - 0.15
    u = eout(seq(lt, k0, 1.5)); pct = 99.8 * u
    rr = R + 90
    m = np.zeros((H, W), np.float32)
    cv2.ellipse(m, (cx, cy), (rr, rr), -90, 0, 360, 1.0, 3, cv2.LINE_AA)
    blend(img, 0, 0, DIM, m * 0.5)
    if u > 0:
        m[:] = 0; cv2.ellipse(m, (cx, cy), (rr, rr), -90, 0, 360 * pct / 100, 1.0, 26, cv2.LINE_AA)
        add(img, 0, 0, HA, cv2.GaussianBlur(m, (0, 0), 10) * 0.5); blend(img, 0, 0, AMBER, m)
    if u >= 0.999:
        p = eout(seq(lt, k0 + 1.5, 0.4))
        m[:] = 0; cv2.ellipse(m, (cx, cy), (rr, rr), -90, 359.28, 360, 1.0, 26, cv2.LINE_AA); blend(img, 0, 0, BLUE, m * p)
        line(img, (cx + 8, cy - rr - 14), (cx + 120, cy - rr - 44), BLUE, 2, p)
        title(img, "0.2% EVERYTHING ELSE", cx + 310, cy - rr - 60, 28, p, kind="M", glow=0.0, track=1, maxw=420)
    title(img, "THE SUN HOLDS", 540, 215, 112, pin(lt, 0.0))
    title(img, f"{pct:.1f}%", 540, 400, 210, pin(lt, k0), glow=0.5)
    title(img, "OF THE SOLAR SYSTEM'S MASS", 540, 548, 44, pin(lt, wt(ln, 6) - 0.1), kind="M", glow=0.0, track=3)

def bar(img, y, frac, col, label, val, p):
    x0, x1 = 120, 960; h = 54
    m = np.zeros((h + 8, W), np.float32); cv2.rectangle(m, (x0, 4), (x1, 4 + h), 1.0, 2, cv2.LINE_AA)
    blend(img, 0, y - 4, AMBER, m * 0.7 * p)
    if frac > 0:
        m[:] = 0; cv2.rectangle(m, (x0 + 6, 10), (int(x0 + 6 + (x1 - x0 - 12) * frac), h - 2), 1.0, -1)
        add(img, 0, y - 4, col, cv2.GaussianBlur(m, (0, 0), 8) * 0.35 * p); blend(img, 0, y - 4, col, m * p)
    title(img, label, x0 + 90, y - 34, 32, p, kind="M", glow=0.0, track=4, maxw=300)
    title(img, val, x1 - 160, y - 46, 64, p, glow=0.2, maxw=340)

def sc_weird(img, ln, lt, t):
    draw_sun(img, 540, 760, 190, t)
    title(img, [("HERE'S THE", CREAM), ("WEIRD", HA), ("PART", CREAM)], 540, 230, 112, pin(lt, 0.0))
    u1 = eout(seq(lt, 0.3, 0.8))
    bar(img, 1140, u1, AMBER, "VOLUME", fmt(1_300_000 * u1) + "×", pin(lt, 0.2))
    k = wt(ln, 7) - 0.1
    u2 = eout(seq(lt, k, 1.2))
    if lt > k - 0.1:
        bar(img, 1330, 0.256 * u2, HA, "MASS", fmt(round(333_000 * u2, -3) if u2 < 1 else 333_000) + "×", pin(lt, k - 0.1))
    title(img, "EARTH = 1", 540, 1450, 30, pin(lt, 0.6), kind="M", glow=0.0, track=4)

def sc_dense(img, ln, lt, t):
    kd = wt(ln, 7) - 0.15
    tilt = 11 * back(seq(lt, kd, 0.7), 1.2)
    px, py, L = 540, 900, 270
    a = math.radians(tilt)
    ends = [(px - L * math.cos(a), py - L * math.sin(a)), (px + L * math.cos(a), py + L * math.sin(a))]
    # pivot + beam
    tri = np.zeros((H, W), np.float32)
    cv2.fillPoly(tri, [np.array([(px, py), (px - 44, py + 520), (px + 44, py + 520)], np.int32)], 1.0, cv2.LINE_AA)
    blend(img, 0, 0, (40, 22, 14), tri * 0.9)
    line(img, (px, py), (px, py + 520), AMBER, 2, 0.5)
    line(img, ends[0], ends[1], AMBER, 6, 1.0); soft(img, px, py, 12, AMBER, 1.0)
    rs = 130
    for i, (ex, ey) in enumerate(ends):
        sy = ey + 140 + rs
        line(img, (ex, ey), (ex - 60, sy - rs + 20), AMBER, 2, 0.7); line(img, (ex, ey), (ex + 60, sy - rs + 20), AMBER, 2, 0.7)
        if i == 0:
            draw_sun(img, ex, sy, rs, t, prom=0.4)
            title(img, "SUN · 1.4 g/cm³", ex, sy + rs + 70, 32, pin(lt, 0.3), kind="M", glow=0.0, track=2, maxw=420)
        else:
            paste(img, earth(rs), ex, sy)
            title(img, "EARTH · 5.5 g/cm³", ex, sy + rs + 70, 32, pin(lt, 0.3), kind="M", glow=0.0, track=2, maxw=420)
    title(img, "SAME SIZE, ON AVERAGE:", 540, 215, 70, pin(lt, 0.0))
    title(img, [("EARTH IS", CREAM), ("≈4×", BLUE)], 540, 380, 170, pin(lt, wt(ln, 2) - 0.1), glow=0.4)
    title(img, "DENSER", 540, 560, 130, pin(lt, kd), glow=0.4)

def click_at(ln):
    return wt(ln, 2) - 0.02

def sc_end(img, ln, lt, t):
    ca = click_at(ln); on = eout(seq(lt, ca, 0.35))
    cx, cy, R = 540, 1160, 360
    draw_sun(img, cx, cy, R, t, dim=0.5); draw_fill(img, cx, cy, R, 1.0, t)
    img *= 0.62
    title(img, "SOUNDS FAKE?", 540, 220, 130, pin(lt, 0.0))
    title(img, [("IT'S", CREAM), ("TRUE.", HA)], 540, 370, 130, pin(lt, ca - 0.05))
    x0, x1, y, hh = 230, 850, 600, 46
    m = np.zeros((2 * hh + 40, W), np.float32)
    cv2.rectangle(m, (x0, 20), (x1, 20 + 2 * hh), 1.0, -1); cv2.circle(m, (x0, 20 + hh), hh, 1.0, -1, cv2.LINE_AA); cv2.circle(m, (x1, 20 + hh), hh, 1.0, -1, cv2.LINE_AA)
    ring = cv2.subtract(cv2.dilate(m, np.ones((5, 5), np.uint8)), m)
    blend(img, 0, y - hh - 20, (10, 6, 5), m * 0.95)
    kx = x0 + (x1 - x0) * on
    if on > 0:
        f = m.copy(); f[:, int(kx):] = 0
        add(img, 0, y - hh - 20, HA, cv2.GaussianBlur(f, (0, 0), 14) * 0.6); blend(img, 0, y - hh - 20, HA, f * 0.9)
    blend(img, 0, y - hh - 20, AMBER, ring)
    draw_sun(img, kx, y, 40, t, prom=0.7)
    title(img, "FAKE", 160, y - 105, 60, 1.0, a=1 - 0.6 * on, glow=0.0)
    title(img, "TRUE", 920, y - 105, 60, 1.0, a=0.4 + 0.6 * on, glow=0.3 * on)
    if lt > ca + 0.3: title(img, "FOLLOW FOR MORE", 540, 755, 52, pin(lt, ca + 0.3), kind="M", glow=0.2, track=8)

# ---------------- narration + music ----------------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32); tt = np.arange(n) / SR
A2 = 110.0
def pad_chord(t0, t1, semis, g=0.03):
    i0, i1 = int(t0 * SR), min(n, int(t1 * SR))
    if i1 <= i0: return
    x = np.arange(i1 - i0) / SR; s = np.zeros_like(x)
    for sm in semis:
        f = A2 * 2 * 2 ** (sm / 12)
        for det in (-0.6, 0.6):
            for h in (1, 2, 3):
                s += np.sin(2 * np.pi * (f + det) * h * x + h) / h ** 1.6
    env = np.minimum(1, x / 0.6) * np.minimum(1, (x[-1] - x + 1e-3) / 0.6)
    music[i0:i1] += (s * env * g / len(semis)).astype(np.float32)
def bass(at, semi, g=0.12):
    f = A2 / 2 * 2 ** (semi / 12); x = np.arange(int(0.45 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * f * x) * np.exp(-x * 6) * np.minimum(1, x / 0.01)).astype(np.float32), g)
def blip(at, semi, g=0.04):
    f = 880 * 2 ** (semi / 12); x = np.arange(int(0.25 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * f * x) * np.exp(-x * 18)).astype(np.float32), g)
def clunk(at, g=0.2):
    x = np.arange(int(0.25 * SR)) / SR
    s = np.sin(2 * np.pi * (90 + 120 * np.exp(-x * 40)) * x) * np.exp(-x * 22)
    s += np.random.default_rng(int(at * 100)).normal(0, 1, len(x)) * np.exp(-x * 90) * 0.3
    place(music, at, s.astype(np.float32), g)
PROG = [[0, 3, 7], [-4, 0, 3], [3, 7, 10], [-2, 2, 5]]   # Am F C G
BPM = 84; BEAT = 60 / BPM; BAR = 4 * BEAT
for bi in range(int(total / BAR) + 1):
    ch = PROG[bi % 4]; t0 = bi * BAR
    pad_chord(t0, t0 + BAR + 0.3, ch + [ch[0] + 12], 0.05)
    for k in range(8):
        if t0 + k * BEAT / 2 < total - 0.2: bass(t0 + k * BEAT / 2, ch[0] if ch[0] <= 0 else ch[0] - 12, 0.10 if k % 2 == 0 else 0.05)
    for k, sm in enumerate([ch[0] + 12, ch[2] + 12, ch[1] + 24, ch[2] + 12]):
        if t0 + k * BEAT < total - 0.3: blip(t0 + k * BEAT + BEAT / 2, sm - 12, 0.018)
hook_hit(music, 0.36)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]; typ = ln["scene"]["type"]
    if i > 0: whoosh(music, s0, 0.1, 0.4); clunk(s0 - 0.08, 0.16)
    if typ == "across":
        k0 = s0 + wt(ln, 1) - 0.1; k1 = s0 + wt(ln, 10) + 0.1
        for j in range(0, 109, 6): blip(k0 + (k1 - k0) * (j / 109), (j // 6) % 12, 0.03)
    if typ in ("fill", "mass", "weird"):
        for j in range(10): blip(s0 + wt(ln, 1) + j * 0.12, j, 0.025)
    if typ == "dense": clunk(s0 + wt(ln, 7) - 0.1, 0.25)
    if typ == "end":
        c = s0 + click_at(ln); clunk(c, 0.3)
        for j, sm in enumerate((0, 3, 7, 12, 15, 19, 24)): blip(c + j * 0.05, sm - 12, 0.05)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.45)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0].upper() for i in g]; size = 94
    def width(sz): return sum(tmask(w, sz, "T", 2)[2] for w in ws) + 24 * (len(ws) - 1)
    while width(size) > 960 and size > 50: size -= 4
    x = (W - width(size)) / 2
    for i, w in zip(g, ws):
        m, pad, tw = tmask(w, size, "T", 2); act = words[i][1] <= t < words[i][2]
        x0, y0 = int(x - pad), int(CAP_Y - size * 1.05 + size * 0.37 - pad)
        o = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        blend(img, x0 + 3, y0 + 6, (0, 0, 0), cv2.GaussianBlur(o, (0, 0), 5) * 0.8)
        blend(img, x0, y0, INK, o)
        blend(img, x0, y0, AMBER if act else CREAM, m)
        x += tw + 24

# ---------------- frame ----------------
rng = np.random.default_rng(3)
GRAIN = [rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32) for _ in range(4)]
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = np.clip(1.15 - 0.55 * (((XX - W / 2) / W) ** 2 + ((YY - H * 0.5) / H) ** 2) * 2.2, 0.5, 1.1)[..., None]
BG = np.zeros((H, W, 3), np.float32) + np.array((10, 6, 6), np.float32)
SCN = {"hook": sc_hook, "tease": sc_tease, "across": sc_across, "mass": sc_mass, "weird": sc_weird,
       "dense": sc_dense, "end": sc_end}

def iris(img, k):
    """hexagonal aperture: k=0 open, 1 closed"""
    if k <= 0.001: return
    r = 1300 * (1 - k); ang0 = 0.5 * k
    pts = np.array([(540 + r * math.cos(ang0 + j * math.pi / 3), 960 + r * math.sin(ang0 + j * math.pi / 3)) for j in range(6)], np.int32)
    m = np.ones((H, W), np.float32); cv2.fillPoly(m, [pts], 0.0, cv2.LINE_AA)
    e = np.zeros((H, W), np.float32); cv2.polylines(e, [pts], True, 1.0, 4, cv2.LINE_AA)
    blend(img, 0, 0, (2, 1, 1), m); blend(img, 0, 0, AMBER, e * 0.8)

def frame_img(t, fi):
    lines = spec["lines"]; ln = active_line(spec, t, lead=0.0) or lines[0]; i = lines.index(ln)
    lt = max(0.0, t - ln["_s"]) if i else t
    dur = ln["_se"] - ln["_s"]
    img = BG.copy()
    typ = ln["scene"]["type"]
    if typ == "fill": sc_fill(img, ln, lt, t, dur)
    else: SCN[typ](img, ln, lt, t)
    img *= VIG
    k = 0.0
    if i > 0: k = max(k, 1 - eout(seq(lt, 0.0, 0.24)))
    if i + 1 < len(lines): k = max(k, seq(t, lines[i + 1]["_s"] - 0.12, 0.12))
    iris(img, k)
    hud(img, t)
    caption(img, t)
    y = 1880; pw = (W - 160) * t / total
    m = np.zeros((10, W), np.float32); cv2.line(m, (80, 5), (W - 80, 5), 1.0, 2, cv2.LINE_AA)
    blend(img, 0, y - 5, AMBER, m * 0.2)
    if pw > 1:
        m[:] = 0; cv2.line(m, (80, 5), (int(80 + pw), 5), 1.0, 4, cv2.LINE_AA); blend(img, 0, y - 5, AMBER, m)
        soft(img, 80 + pw, y, 9, HA, 1.0, blur=2); soft(img, 80 + pw, y, 5, (255, 230, 170), 1.0)
    g = cv2.resize(GRAIN[fi % 4], (W, H), interpolation=cv2.INTER_NEAREST)
    img += g[..., None] * 4.0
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
