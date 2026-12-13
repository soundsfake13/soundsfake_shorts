"""Day 79 — GLACIER-RELIEF style (Mount Everest is still growing).
A round museum relief model of a Himalayan massif on a slow turntable, rendered per pixel every frame:
- procedural heightfield (pyramidal main peak + neighbours, ridged-noise arêtes, a river gorge to the east);
- true oblique projection with occlusion (per-column suffix-min of projected rows + searchsorted), heights and
  shading interpolated between rows so faces stay smooth; fixed lamp at top-left while the model turns;
- STEPPED hypsometric tints from steel blue through ice blue to snow white (layered look), slope-aware snow,
  anti-aliased draped contour lines (index line every 5th), glowing river ribbon;
- the model's rim is a cutaway: rock strata bands on the cylinder wall, soft contact shadow on the navy plinth;
- overlays: signal-orange GPS pins with pulsing ground rings, satellite pings, survey labels in Martian Mono,
  Big Shoulders Display Black headlines, ice-white caption plate with an orange active word;
- cuts: the turntable whips round (yaw spin + zoom move) while the old headline slides off;
- ending: FAKE -> TRUE survey slider whose knob is a summit triangle, track fills orange; dissolves into the hook.
Music: airy D-dorian pad + glassy pentatonic plucks, low drone; whoosh + soft rumble on cuts.
Usage: python3 engine/styles/day79_glacierrelief.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

NAVY = np.array((12, 22, 38), np.float32); NAVY2 = (22, 38, 62)
ORANGE = (255, 112, 52); ICE = (232, 244, 252); SNOW = (250, 253, 255); MIST = (150, 182, 210)
RIVER = np.array((70, 200, 255), np.float32)

_F = {}
def F(name, s, var=None):
    s = max(6, int(s)); k = (name, s, var)
    if k not in _F:
        f = ImageFont.truetype(f"{FONTS}/{name}", s)
        if var: f.set_variation_by_name(var)
        _F[k] = f
    return _F[k]
BIG = "BigShouldersDisplay-VF.ttf"; MONO = "MartianMono-VF.ttf"
def FB(s): return F(BIG, s, "Black")
def FM(s, v="Medium"): return F(MONO, s, v)

# ---------------- heightfield ----------------
def fbm(h, w, seed, oct_=6, base=3, gain=0.55):
    r = np.random.default_rng(seed); acc = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    for o in range(oct_):
        g = max(2, int(base * 2 ** o))
        acc += amp * cv2.resize(r.normal(0, 1, (g, g)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp; amp *= gain
    return acc / tot

N = 512
gy, gx = np.mgrid[0:N, 0:N].astype(np.float32)
WX = gx / (N - 1) * 2 - 1; WY = gy / (N - 1) * 2 - 1      # world x (east), y (south = +)
def make_hf():
    n1 = fbm(N, N, 11, 4, 2); n2 = fbm(N, N, 12, 4, 2)
    X = WX + 0.10 * n1; Y = WY + 0.10 * n2                       # domain warp: no perfect cones
    ry = -0.04 + 0.10 * np.sin(X * 2.2) + 0.04 * np.sin(X * 5.1)
    along = fbm(N, N, 13, 4, 2)
    ridge = np.exp(-((Y - ry) / 0.24) ** 2) * (0.48 + 0.16 * along) * np.clip(1.25 - np.abs(X) * 0.9, 0, 1)
    peaks = [(0.0, -0.05, 1.0, 0.34), (0.17, 0.05, 0.80, 0.18), (-0.17, 0.04, 0.74, 0.18), (0.36, -0.10, 0.70, 0.20),
             (-0.44, -0.08, 0.64, 0.22), (-0.70, 0.02, 0.50, 0.20)]
    m = ridge.copy()
    for i, (px, py, a, r) in enumerate(peaks):
        ax_, ay_ = (X - px), (Y - py)
        ca, sa = math.cos(0.5 + i), math.sin(0.5 + i)
        qx, qy = ax_ * ca - ay_ * sa, ax_ * sa + ay_ * ca
        d = (np.abs(qx) ** 1.35 + np.abs(qy) ** 1.35) ** (1 / 1.35)        # faceted, pyramid-like
        m = np.maximum(m, a * np.clip(1 - d / r, 0, 1) ** 1.05)
    rid = np.clip(1 - np.abs(fbm(N, N, 3, 7, 3, 0.55)) * 2.4, 0, 1) ** 2
    rid2 = np.clip(1 - np.abs(fbm(N, N, 4, 6, 6, 0.5)) * 2.0, 0, 1) ** 2
    det = fbm(N, N, 5, 7, 8, 0.5)
    env = np.clip(m / 0.6, 0, 1)
    hills = np.clip(fbm(N, N, 21, 5, 3, 0.5) * 0.5 + 0.5, 0, 1) * 0.16
    h = 0.05 + hills + m * (0.62 + 0.34 * rid + 0.10 * rid2) + 0.08 * rid * (0.25 + env) + 0.02 * det
    h = cv2.GaussianBlur(h.astype(np.float32), (0, 0), 0.7)
    h = np.clip(h, 0, None) ** 1.25
    d0 = np.sqrt(WX ** 2 + (WY + 0.05) ** 2)
    h += 0.14 * np.clip(1 - d0 / 0.16, 0, 1) ** 1.2      # make sure the main summit wins
    return h
RX = 0.56 + 0.07 * np.sin(WY * 3.1 + 0.6) + 0.03 * np.sin(WY * 7.3)
DXR = WX - RX
GORGE = np.exp(-(DXR / 0.085) ** 2).astype(np.float32)
RLINE = np.exp(-(DXR / 0.016) ** 2).astype(np.float32)
UPL = np.exp(-((WX - 0.1) ** 2 + (WY + 0.02) ** 2) / (2 * 0.32 ** 2)).astype(np.float32)
HF0 = make_hf() - 0.16 * GORGE
HF0 = (HF0 - HF0.min()); HF0 /= HF0.max()
HF0 = HF0.astype(np.float32)
SUM_IJ = np.unravel_index(np.argmax(HF0), HF0.shape)
SUMMIT = (float(WX[SUM_IJ]), float(WY[SUM_IJ]))
FLATRID = np.clip(0.15 + 0.85 * np.clip(1 - np.abs(WY + 0.02) / 0.5, 0, 1), 0, 1).astype(np.float32)

# ---------------- renderer ----------------
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
R = 440; C = W
HMAX = 0.78; THICK = 0.22
LIGHT = np.array((-0.62, 0.30, 0.72)); LIGHT /= np.linalg.norm(LIGHT)
# stepped hypsometric ramp
RAMP = np.array([(34, 74, 122), (44, 96, 148), (60, 120, 172), (88, 146, 194), (122, 172, 214),
                 (160, 198, 230), (196, 222, 242), (226, 240, 250), (246, 251, 255), (255, 255, 255)], np.float32)
STRATA = np.array([(92, 104, 122), (124, 128, 136), (82, 88, 104), (140, 136, 128), (98, 108, 128), (70, 76, 92)], np.float32)

def bg_img():
    g = np.zeros((H, W, 3), np.float32)
    v = (YY / H)[..., None]
    g[:] = NAVY * (1 - v) + np.array(NAVY2, np.float32) * v
    d = np.sqrt(((XX - 540) / 900) ** 2 + ((YY - 900) / 1300) ** 2)
    g *= (1.15 - 0.5 * d ** 2)[..., None].clip(0.5, 1.2)
    # faint survey graticule
    lines = np.zeros((H, W), np.float32)
    for x in range(30, W, 90): lines[:, x:x + 1] = 1
    for y in range(30, H, 90): lines[y:y + 1, :] = 1
    g += lines[..., None] * np.array((14, 22, 34), np.float32)
    g += np.random.default_rng(2).normal(0, 1.6, (H, W, 1)).astype(np.float32)
    return g
BG = bg_img()

def sample(field, yaw, U, V):
    ca, sa = math.cos(yaw), math.sin(yaw)
    wx = U * ca - V * sa; wy = U * sa + V * ca
    mx = ((wx + 1) * 0.5 * (N - 1)).astype(np.float32); my = ((wy + 1) * 0.5 * (N - 1)).astype(np.float32)
    return cv2.remap(field, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

def project(cam, x, y, h):
    """world (x, y, h in 0..1 units) -> screen."""
    ca, sa = math.cos(-cam["yaw"]), math.sin(-cam["yaw"])
    u = x * ca - y * sa; v = x * sa + y * ca
    k = cam["scale"] * math.sin(cam["tilt"]); hs = cam["scale"] * math.cos(cam["tilt"]) * HMAX * cam["gain"]
    return cam["cx"] + u * cam["scale"], cam["cy"] + v * k - h * hs

def render_terrain(cam, hf, river_amt=0.0, glow=None):
    sc, tilt, gain, yaw = cam["scale"], cam["tilt"], cam["gain"], cam["yaw"]
    cx, cy = cam["cx"], cam["cy"]
    k = sc * math.sin(tilt); hs = sc * math.cos(tilt) * HMAX * gain
    u = (np.arange(C, dtype=np.float32) - cx) / sc
    v = np.linspace(-1, 1, R, dtype=np.float32)
    U, V = np.meshgrid(u, v)
    inside = (U ** 2 + V ** 2) <= 1.0
    h = sample(hf, yaw, U, V)
    # shading (view-space gradient)
    du = 1.0 / sc; dv = 2.0 / (R - 1)
    hz = h * HMAX * gain
    gxv = np.gradient(hz, axis=1) / du; gyv = np.gradient(hz, axis=0) / dv
    nz = 1 / np.sqrt(gxv ** 2 + gyv ** 2 + 1)
    shade = (-gxv * LIGHT[0] - gyv * LIGHT[1] + LIGHT[2]) * nz
    slope = np.sqrt(gxv ** 2 + gyv ** 2) / max(gain, 0.15)
    riv = sample(RLINE, yaw, U, V) * river_amt if river_amt > 0 else None
    gl = sample(glow, yaw, U, V) if glow is not None else None
    ys = cy + V * k - h * hs
    ys = np.where(inside, ys, 1e4).astype(np.float32)
    S = np.minimum.accumulate(ys[::-1], axis=0)[::-1]
    # rows of the screen that can hold terrain
    valid_cols = inside.any(0)
    top = int(max(0, np.floor(S[0].min()) - 2))
    rfront = np.where(valid_cols, R - 1 - np.argmax(inside[::-1], axis=0), 0)
    yfront = ys[rfront, np.arange(C)]
    vfront = V[rfront, np.arange(C)]
    wallbot = np.where(valid_cols, cy + vfront * k + THICK * sc * math.cos(tilt) * 0.55, -1)
    bot = int(min(H, np.ceil(wallbot.max()) + 2))
    if bot <= top: return None
    sy = np.arange(top, bot, dtype=np.float32)
    BIGO = 1e5
    Sc = np.where(S > 5e3, 5e3, S)
    offs = np.arange(C, dtype=np.float64) * BIGO
    flat = (Sc.T.astype(np.float64) + offs[:, None]).ravel()
    q = (sy[:, None].astype(np.float64) + offs[None, :])
    cnt = np.searchsorted(flat, q.ravel(), side="right").reshape(q.shape) - (np.arange(C) * R)[None, :]
    r = cnt - 1
    cols = np.broadcast_to(np.arange(C)[None, :], r.shape)
    rr = np.clip(r, 0, R - 1); rr1 = np.clip(r + 1, 0, R - 1)
    y0v = ys[rr, cols]; y1v = np.where(r + 1 < R, ys[rr1, cols], 1e4)
    surf = (r >= 0) & (y1v < 5e3) & valid_cols[None, :]
    t = np.clip((sy[:, None] - y0v) / np.maximum(y1v - y0v, 1e-3), 0, 1)
    def L(a): return a[rr, cols] * (1 - t) + a[rr1, cols] * t
    hp = L(h); sp = L(shade); slp = L(slope)
    # ---- colour ----
    q10 = np.clip(hp, 0, 0.999) ** 0.75 * 10
    band = q10.astype(np.int32); fr = q10 - band
    col = RAMP[band] * (1 - 0.18 * np.clip((fr - 0.85) / 0.15, 0, 1))[..., None] + \
        RAMP[np.minimum(band + 1, 9)] * (0.18 * np.clip((fr - 0.85) / 0.15, 0, 1))[..., None]
    snow = np.clip((hp - 0.56) / 0.10, 0, 1) * (1 - 0.7 * np.clip((slp - 3.0) / 2.0, 0, 1))
    rock = np.array((96, 112, 136), np.float32)
    steep = np.clip((slp - 2.2) / 2.0, 0, 1)[..., None] * (hp > 0.35)[..., None]
    col = col * (1 - steep * 0.55) + rock * steep * 0.55
    col = col * (1 - snow[..., None]) + np.array(SNOW, np.float32) * snow[..., None]
    lit = 0.42 + 0.72 * np.clip(sp, 0, 1.2)
    lit = np.where(snow > 0.5, 0.62 + 0.45 * np.clip(sp, 0, 1.2), lit)
    col = col * lit[..., None]
    # contours (anti-aliased)
    iv = 0.05
    dh = np.abs(np.gradient(hp, axis=0)) + np.abs(np.gradient(hp, axis=1)) + 1e-4
    dist = np.abs(((hp / iv + 0.5) % 1) - 0.5) * iv / dh
    idx = (np.round(hp / iv).astype(np.int32) % 5 == 0)
    a = np.clip(1.15 - dist / np.where(idx, 1.3, 0.75), 0, 1) * np.where(idx, 0.55, 0.28)
    lc = np.where((hp > 0.62)[..., None], np.array((120, 160, 205), np.float32), np.array((16, 34, 62), np.float32))
    col = col * (1 - a[..., None]) + lc * a[..., None]
    if riv is not None:
        rv = np.clip(L(riv), 0, 1)[..., None]
        col = col * (1 - rv * 0.9) + RIVER * rv * 0.9 + rv * 40
    if gl is not None:
        gv = np.clip(L(gl), 0, 1)[..., None]
        col = col + gv * np.array(ORANGE, np.float32) * 0.55
    # ---- wall (cutaway strata) ----
    wall = (~surf) & (r >= 0) & valid_cols[None, :] & (sy[:, None] <= wallbot[None, :]) & (sy[:, None] >= yfront[None, :] - 0.5)
    depth = (sy[:, None] - yfront[None, :]) / max(1.0, sc * 0.03)
    sb = (np.floor(depth + 0.6 * np.sin(np.arange(C)[None, :] / 37.0)).astype(np.int32)) % len(STRATA)
    ucol = np.clip((np.arange(C) - cx) / sc, -1, 1)[None, :]
    wl = (0.95 - 0.45 * (ucol + 1) / 2 + 0.15 * np.sqrt(np.clip(1 - ucol ** 2, 0, 1)))
    wcol = STRATA[sb] * wl[..., None] * (1 - 0.35 * np.clip((sy[:, None] - yfront[None, :]) / max(1, wallbot.max() - yfront.min()), 0, 1))[..., None]
    rimline = np.clip(1 - np.abs(sy[:, None] - yfront[None, :]) / 2.0, 0, 1)[..., None]
    wcol = wcol * (1 - rimline) + np.array((210, 228, 245), np.float32) * rimline
    m = surf[..., None].astype(np.float32); mw = wall[..., None].astype(np.float32)
    out = BG[top:bot].copy()
    # contact shadow on the plinth
    out = out * (1 - mw) * (1 - m) + out * 0  # placeholder keeps shape
    out = BG[top:bot].copy()
    out = out * (1 - m) + col * m
    out = out * (1 - mw) + wcol * mw
    # AA vertical edges (cheap): blend with a small blur where coverage changes
    cov = np.clip(m + mw, 0, 1)
    edge = cv2.GaussianBlur(cov[..., 0], (0, 0), 0.8)
    soft = cv2.GaussianBlur(out, (0, 0), 0.7)
    e = (np.abs(edge - cov[..., 0]) > 0.02)[..., None]
    out = np.where(e, soft, out)
    return top, bot, out, cov[..., 0]

def terrain_frame(cam, hf, river_amt=0.0, glow=None):
    img = BG.copy()
    # contact shadow ellipse
    k = cam["scale"] * math.sin(cam["tilt"])
    sh = np.zeros((H // 4, W // 4), np.float32)
    ex, ey = cam["cx"] / 4, (cam["cy"] + THICK * cam["scale"] * math.cos(cam["tilt"]) * 0.55 + 18) / 4
    cv2.ellipse(sh, (int(ex), int(ey)), (int(cam["scale"] * 1.04 / 4), int(k * 1.08 / 4)), 0, 0, 360, 1.0, -1)
    sh = cv2.resize(cv2.GaussianBlur(sh, (0, 0), 9), (W, H))
    img *= (1 - 0.6 * sh)[..., None]
    res = render_terrain(cam, hf, river_amt, glow)
    if res is not None:
        top, bot, out, cov = res
        img[top:bot] = img[top:bot] * (1 - cov[..., None]) + out * cov[..., None]
    return img

# ---------------- overlay helpers ----------------
class OV:
    def __init__(self):
        self.im = Image.new("RGBA", (W, H), (0, 0, 0, 0)); self.d = ImageDraw.Draw(self.im)
    def text(self, s, cx, y, font, fill=ICE, shadow=True, anchor="mt", stroke=0, sfill=None):
        if shadow:
            self.d.text((cx + 4, y + 6), s, font=font, fill=(4, 10, 20, 170), anchor=anchor)
        self.d.text((cx, y), s, font=font, fill=fill, anchor=anchor, stroke_width=stroke, stroke_fill=sfill)
    def fit(self, s, size, maxw, fn=FB):
        while fn(size).getlength(s) > maxw and size > 40: size -= 4
        return fn(size)

def headline(o, lines, y=150, size=150, accent=None, k=1.0):
    """big stacked headline; accent = index of the orange line. k = slide-in factor."""
    yy = y
    for i, s in enumerate(lines):
        f = o.fit(s, size, 960)
        dy = (1 - eout(k)) * -60
        a = int(255 * min(1, k * 1.5))
        o.text(s, 540, yy + dy, f, fill=(ORANGE if accent == i else SNOW) + (a,))
        yy += int(f.size * 0.98)
    return yy

def tag(o, x, y, s, size=30, fill=ORANGE, tc=(255, 255, 255), anchor="l"):
    f = FM(size, "Bold"); tw = f.getlength(s)
    x0 = x if anchor == "l" else (x - tw - 28 if anchor == "r" else x - tw / 2 - 14)
    o.d.rounded_rectangle((x0, y - size * 0.8, x0 + tw + 28, y + size * 0.8), radius=8, fill=fill)
    o.d.text((x0 + 14, y), s, font=f, fill=tc, anchor="lm")

def pin(o, x, y, k=1.0, t=0.0, label=None, rings=True, cam=None):
    if k <= 0: return
    if rings:
        tilt_r = math.sin(cam["tilt"]) if cam else 0.55
        for j in range(3):
            ph = ((t * 0.9 + j / 3) % 1.0)
            rx = 30 + 120 * ph; a = int(200 * (1 - ph) * k)
            o.d.ellipse((x - rx, y - rx * tilt_r, x + rx, y + rx * tilt_r), outline=ORANGE + (a,), width=4)
    hgt = 110 * back(min(1, k))
    o.d.line((x, y, x, y - hgt), fill=(255, 255, 255, 235), width=5)
    r = 20 * back(min(1, k))
    o.d.ellipse((x - r - 5, y - hgt - r - 5, x + r + 5, y - hgt + r + 5), fill=(255, 255, 255, 255))
    o.d.ellipse((x - r, y - hgt - r, x + r, y - hgt + r), fill=ORANGE + (255,))
    o.d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=ORANGE + (255,))
    if label and k > 0.6: tag(o, x + 34, y - hgt, label, 30)

def arrow(o, x0, y0, x1, y1, w=34, fill=ORANGE + (255,)):
    ang = math.atan2(y1 - y0, x1 - x0); L = math.hypot(x1 - x0, y1 - y0)
    if L < 4: return
    dx, dy = math.cos(ang), math.sin(ang); nx, ny = -dy, dx
    hl = min(L, w * 2.2)
    bx, by = x1 - dx * hl, y1 - dy * hl
    pts = [(x0 + nx * w / 2, y0 + ny * w / 2), (bx + nx * w / 2, by + ny * w / 2), (bx + nx * w * 1.25, by + ny * w * 1.25),
           (x1, y1), (bx - nx * w * 1.25, by - ny * w * 1.25), (bx - nx * w / 2, by - ny * w / 2), (x0 - nx * w / 2, y0 - ny * w / 2)]
    o.d.polygon([(p[0] + 5, p[1] + 7) for p in pts], fill=(4, 10, 20, 150))
    o.d.polygon(pts, fill=fill)

# ---------------- scenes: each returns (cam, hf, river_amt, glow) and draws overlays ----------------
BASECAM = dict(yaw=0.35, scale=520, tilt=0.98, gain=1.0, cx=540, cy=1060)
def cam_(**kw): c = dict(BASECAM); c.update(kw); return c

def sc_hook(o, ln, lt, dur, t):
    cam = cam_(yaw=0.35 + 0.05 * lt, scale=525 + 8 * lt, cy=1050)
    headline(o, ["EVEREST IS", "STILL GROWING"], y=150, size=168, accent=1)
    sx, sy = project(cam, SUMMIT[0], SUMMIT[1], 1.0)
    pin(o, sx, sy, 1.0, t, cam=cam)
    up = 0.5 + 0.5 * math.sin(lt * 5)
    arrow(o, sx + 70, sy - 40, sx + 70, sy - 150 - 12 * up, 26)
    tag(o, sx + 110, sy - 120, "8,849 m", 32, fill=(255, 255, 255), tc=NAVY2)
    return cam, HF0, 0.0, None

def sc_tease(o, ln, lt, dur, t):
    cam = cam_(yaw=1.25 + 0.06 * lt, scale=560 + 20 * ease(lt / dur), cy=1120, cx=470)
    headline(o, ["THE STRANGEST", "PUSH?"], y=150, size=150, accent=1, k=min(1, lt / 0.3))
    # point at the river
    pts = []
    for yy in np.linspace(-0.85, 0.85, 7):
        xx = 0.56 + 0.07 * math.sin(yy * 3.1 + 0.6) + 0.03 * math.sin(yy * 7.3)
        pts.append(project(cam, xx, yy, 0.12))
    mx, my = pts[3]
    k = back(min(1, max(0, (lt - 0.35) / 0.4)))
    if k > 0:
        r = 56 * k
        o.d.ellipse((mx - r - 6, my - 220 - r - 6, mx + r + 6, my - 220 + r + 6), fill=(255, 255, 255, 255))
        o.d.ellipse((mx - r, my - 220 - r, mx + r, my - 220 + r), fill=ORANGE + (255,))
        o.text("?", mx, my - 220, FB(int(90 * k)), fill=(255, 255, 255, 255), anchor="mm", shadow=False)
        o.d.line((mx, my - 160, mx, my - 10), fill=(255, 255, 255, 220), width=4)
        tag(o, mx, my - 320, "A RIVER", 34, anchor="c")
    return cam, HF0, min(1, lt / 0.5), None

def sc_plates(o, ln, lt, dur, t):
    g = 0.25 + 0.55 * ease(lt / max(dur, 0.1))
    cam = cam_(yaw=0.0, scale=430, cy=1040, tilt=1.02, gain=g)
    headline(o, ["INDIA PUSHES", "NORTH"], y=140, size=160, accent=1, k=min(1, lt / 0.3))
    # plate arrows on the plinth in front of the model
    push = (lt * 70) % 60
    by = 1460
    for i, x in enumerate((300, 540, 780)):
        arrow(o, x, by + 40 - push * 0.3, x, by - 140 - push * 0.3, 44)
    tag(o, 540, 1500, "INDIAN PLATE  →  N", 30, fill=(255, 255, 255), tc=NAVY2, anchor="c")
    sx, sy = project(cam, 0, -0.9, 0.2)
    tag(o, sx, sy - 120, "ASIA", 34, fill=NAVY2, tc=(255, 255, 255), anchor="c")
    return cam, HF0 * FLATRID ** 0.5, 0.0, None

def sc_fold(o, ln, lt, dur, t):
    g = 0.8 + 0.35 * ease(lt / max(dur, 0.1))
    cam = cam_(yaw=-0.5 + 0.08 * lt, scale=470, cy=1080, tilt=0.95, gain=g)
    headline(o, ["FOLDED UP", "LIKE A RUG"], y=140, size=160, accent=0, k=min(1, lt / 0.3))
    # squeeze arrows from both sides
    sq = 20 * math.sin(lt * 6)
    arrow(o, 40 + sq, 1060, 190 + sq, 1060, 40)
    arrow(o, 1040 - sq, 1060, 890 - sq, 1060, 40)
    return cam, HF0, 0.0, None

def sc_gps(o, ln, lt, dur, t):
    cam = cam_(yaw=0.9 + 0.05 * lt, scale=900 + 60 * ease(lt / dur), cy=1250, tilt=0.9,
               cx=540 - 0.0)
    # keep summit centred
    sx, sy = project(cam, SUMMIT[0], SUMMIT[1], 1.0)
    cam["cx"] += 540 - sx; cam["cy"] += 1040 - sy
    sx, sy = project(cam, SUMMIT[0], SUMMIT[1], 1.0)
    # satellites
    for i, (ax, ay) in enumerate(((150, 660), (930, 640))):
        k = min(1, max(0, (lt - 0.1 * i) / 0.3))
        if k <= 0: continue
        o.d.rectangle((ax - 52, ay - 14, ax - 18, ay + 14), fill=MIST + (255,), outline=(255, 255, 255, 255), width=3)
        o.d.rectangle((ax + 18, ay - 14, ax + 52, ay + 14), fill=MIST + (255,), outline=(255, 255, 255, 255), width=3)
        o.d.line((ax - 18, ay, ax + 18, ay), fill=(255, 255, 255, 255), width=4)
        o.d.ellipse((ax - 16, ay - 16, ax + 16, ay + 16), fill=(255, 255, 255, 255))
        pr = 26 + 40 * ((lt * 1.2 + i * 0.5) % 1)
        o.d.arc((ax - pr, ay - pr, ax + pr, ay + pr), 30, 150, fill=ORANGE + (int(255 * (1 - (pr - 26) / 40)),), width=4)
        ph = (lt * 1.4 + i * 0.33) % 1
        n = 14
        for j in range(n):
            u0, u1 = j / n, (j + 0.5) / n
            if abs(u0 - ph) < 0.25 or True:
                a = int(200 * k * (0.35 + 0.65 * (1 - min(1, abs(u0 - ph) * 3))))
                o.d.line((ax + (sx - ax) * u0, ay + (sy - 130 - ay) * u0, ax + (sx - ax) * u1, ay + (sy - 130 - ay) * u1),
                         fill=(255, 255, 255, a), width=3)
    pin(o, sx, sy, min(1, lt / 0.3), t, cam=cam)
    k = min(1, max(0, (lt - 0.6) / 1.4))
    mm = 2.0 * ease(k)
    headline(o, ["GPS:"], y=150, size=120, k=min(1, lt / 0.3))
    o.text(f"+{mm:.1f} mm", 540, 270, FB(210), fill=ORANGE + (255,))
    o.text("EVERY YEAR", 540, 490, FM(44, "Bold"), fill=ICE + (255,))
    # tick gauge beside the pin
    gx0 = sx + 150
    for j in range(11):
        yy = sy - 40 - j * 18
        o.d.line((gx0, yy, gx0 + (34 if j % 5 == 0 else 20), yy), fill=(255, 255, 255, 220), width=3)
    lvl = sy - 40 - 180 * ease(k)
    o.d.polygon([(gx0 - 6, lvl), (gx0 - 30, lvl - 14), (gx0 - 30, lvl + 14)], fill=ORANGE + (255,))
    return cam, HF0, 0.0, None

def sc_river(o, ln, lt, dur, t):
    k = ease(min(1, max(0, (lt - 0.6) / (dur - 1.2))))
    cam = cam_(yaw=1.0 + 0.10 * lt, scale=520, cy=1110, cx=470, tilt=0.98)
    hf = HF0 - 0.14 * k * GORGE + 0.07 * k * UPL
    headline(o, ["THE RIVER", "CARVED IT"], y=140, size=160, accent=1, k=min(1, lt / 0.3))
    if k > 0.35:
        headline(o, ["THE LAND SPRANG UP"], y=480, size=86, accent=0, k=min(1, (k - 0.35) / 0.2))
    # rock chips leaving + up arrows over the massif
    sx, sy = project(cam, SUMMIT[0], SUMMIT[1], 1.0 + 0.07 * k)
    if k > 0.3:
        for i, dx in enumerate((-120, 0, 120)):
            bob = 10 * math.sin(lt * 6 + i)
            arrow(o, sx + dx, sy - 90 + bob, sx + dx, sy - 200 + bob, 26)
    rx, ry = project(cam, 0.6, 0.35, 0.05)
    tag(o, rx + 20, ry + 30, "ARUN RIVER", 30, fill=(70, 200, 255), tc=NAVY2)
    glow = (GORGE * 0.6 * (0.5 + 0.5 * math.sin(lt * 5))).astype(np.float32)
    return cam, hf, 1.0, glow

def sc_total(o, ln, lt, dur, t):
    k = ease(min(1, max(0, (lt - 0.3) / 1.6)))
    cam = cam_(yaw=1.8 + 0.06 * lt, scale=500, cy=1130, tilt=0.98)
    hf = HF0 - 0.14 * GORGE + 0.07 * UPL
    lo, hi = int(round(15 * k)), int(round(50 * k))
    o.text(f"+{lo}–{hi} m", 540, 140, FB(220), fill=ORANGE + (255,))
    o.text("EXTRA HEIGHT", 540, 380, FB(110), fill=SNOW + (255,))
    k2 = min(1, max(0, (lt - 1.2) / 0.4))
    if k2 > 0: o.text("in ~89,000 years", 540, 510, FM(46, "Bold"), fill=ICE + (int(255 * k2),))
    # ghost of the old summit level
    sx, sy = project(cam, SUMMIT[0], SUMMIT[1], 1.07)
    ox, oy = project(cam, SUMMIT[0], SUMMIT[1], 1.0)
    yb, yn = oy + 70, sy - 40 - 60 * k
    for x in range(int(sx) - 260, int(sx) + 200, 26):
        o.d.line((x, yb, x + 13, yb), fill=(255, 255, 255, 230), width=4)
    o.d.line((sx - 260, yn, sx + 200, yn), fill=ORANGE + (255,), width=6)
    tag(o, sx + 215, yb, "BEFORE", 26, fill=(255, 255, 255), tc=NAVY2)
    tag(o, sx + 215, yn, "NOW", 26)
    arrow(o, sx - 300, yb, sx - 300, yn + 4, 24)
    return cam, hf, 1.0, None

def sc_end(o, ln, lt, dur, t):
    ca = ln["scene"].get("click_at", 0.45)
    cam = cam_(yaw=0.35 - 0.6 * (1 - ease(min(1, lt / 1.5))), scale=450, cy=1160)
    on = ease(min(1, max(0, (lt - ca) / 0.3)))
    o.text("SOUNDS FAKE?", 540, 130, FB(150), fill=SNOW + (255,))
    x0, x1, y = 340, 740, 410
    o.d.rounded_rectangle((x0, y - 58, x1, y + 58), radius=58, fill=(40, 62, 92, 255), outline=(200, 222, 240, 255), width=5)
    if on > 0:
        o.d.rounded_rectangle((x0 + 8, y - 50, x0 + 8 + (x1 - x0 - 16) * on, y + 50), radius=50, fill=ORANGE + (255,))
    f = FB(84)
    o.text("FAKE", x0 - 30, y, f, fill=(SNOW if on < 0.5 else (140, 160, 185)) + (255,), anchor="rm")
    if on > 0.5:
        o.d.line((x0 - 40 - f.getlength("FAKE"), y + 2, x0 - 24, y - 2), fill=ORANGE + (255,), width=8)
    o.text("TRUE", x1 + 30, y, f, fill=(ORANGE if on > 0.5 else (140, 160, 185)) + (255,), anchor="lm")
    kx = x0 + 62 + (x1 - x0 - 124) * on
    tri = [(kx, y - 46), (kx + 50, y + 38), (kx - 50, y + 38)]
    o.d.polygon([(p[0] + 4, p[1] + 6) for p in tri], fill=(4, 10, 20, 160))
    o.d.polygon(tri, fill=(255, 255, 255, 255))
    o.d.polygon([(kx, y - 46), (kx + 18, y - 14), (kx + 6, y - 8), (kx - 4, y - 18), (kx - 18, y - 14)], fill=(120, 170, 215, 255))
    if on > 0.5:
        k = back(min(1, (lt - ca - 0.15) / 0.4))
        o.text("IT'S TRUE.", 540, 500, FB(int(140 * max(0.2, k))), fill=ORANGE + (255,))
        if lt > ca + 0.4: o.text("Follow for more", 540, 650, FM(52, "Bold"), fill=ICE + (255,))
    return cam, HF0, 0.0, None

SCENES = {"hook": sc_hook, "tease": sc_tease, "plates": sc_plates, "fold": sc_fold, "gps": sc_gps,
          "river": sc_river, "total": sc_total, "end": sc_end}

# ---------------- narration + music ----------------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32)
D3 = 146.83
def nt(semi): return D3 * 2 ** (semi / 12)
tt = np.arange(n) / SR
# pad: D dorian chords, slow crossfade
CH = [(0, 7, 15, 19), (-2, 5, 14, 17), (3, 10, 15, 22), (-5, 7, 12, 17)]   # Dm9-ish, C, F, Am
bar = 60 / 84 * 4
for b in range(int(total / bar) + 2):
    t0 = b * bar; ch = CH[b % 4]
    seg = int(bar * 1.3 * SR); ts = np.arange(seg) / SR
    env = np.clip(ts / 0.8, 0, 1) * np.clip((bar * 1.3 - ts) / 0.8, 0, 1)
    sig = sum(np.sin(2 * np.pi * nt(c) * ts + 0.3 * np.sin(2 * np.pi * 0.2 * ts)) + 0.3 * np.sin(2 * np.pi * nt(c) * 2.003 * ts) for c in ch)
    place(music, t0, (sig * env).astype(np.float32), 0.035)
    place(music, t0, tone(nt(ch[0] - 12), bar, 0.6, (1, 2)), 0.10)
# glassy plucks (pentatonic)
PENT = [12, 15, 17, 19, 22, 24, 27, 29]
rng = np.random.default_rng(79)
step = 60 / 84 / 2
k_ = 0
while k_ * step < total:
    if k_ % 2 == 0 or rng.random() < 0.35:
        s = PENT[(k_ * 3 + (k_ // 8)) % len(PENT)]
        place(music, k_ * step, tone(nt(s + 12), 0.9, 5.5, (1, 2.01, 3.98)), 0.05)
    k_ += 1
def rumble(at, gain=0.12):
    m = int(0.7 * SR); x = np.arange(m) / SR
    nz = np.convolve(np.random.default_rng(int(at * 77)).normal(0, 1, m), np.ones(80) / 80, mode="same")
    place(music, at - 0.1, (nz * 6 * np.exp(-x * 4) * np.clip(x / 0.05, 0, 1)).astype(np.float32), gain)
hook_hit(music, 0.35)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]
    if i > 0:
        whoosh(music, s0 - 0.05, 0.11, 0.45); rumble(s0, 0.10)
    if ln["scene"]["type"] == "gps":
        for j in range(6): place(music, s0 + 0.3 + j * 0.55, tone(1760, 0.18, 22, (1,)), 0.05)
    if ln["scene"]["type"] == "end":
        c = s0 + ln["scene"].get("click_at", 0.45)
        place(music, c, tone(1400, 0.05, 90, (1,)), 0.25)
        for j, sm in enumerate((12, 19, 24, 31)): place(music, c + 0.12 + j * 0.08, tone(nt(sm + 12), 0.8, 4, (1, 2)), 0.12)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------------- compositing ----------------
groups = caption_groups(words, 3)
CAP_Y0, CAP_Y1 = 1556, 1696
def caption(img, t):
    gi, g = group_at(groups, words, t)
    if g is None: return img
    ws = [words[i][0] for i in g]; size = 88
    f = FB(size)
    while sum(f.getlength(w) for w in ws) + 26 * (len(ws) - 1) > 900 and size > 52: size -= 4; f = FB(size)
    wl = [f.getlength(w) for w in ws]; tw = sum(wl) + 26 * (len(ws) - 1)
    im = Image.new("RGBA", (W, CAP_Y1 - CAP_Y0 + 20), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    pw = tw + 80; x0 = (W - pw) / 2
    d.rounded_rectangle((x0 + 6, 18, x0 + pw + 6, CAP_Y1 - CAP_Y0 + 8), radius=22, fill=(4, 10, 20, 150))
    d.rounded_rectangle((x0, 10, x0 + pw, CAP_Y1 - CAP_Y0), radius=22, fill=ICE + (250,))
    x = x0 + 40; yc = (CAP_Y1 - CAP_Y0 + 10) / 2
    for i, w, ww in zip(g, ws, wl):
        on = words[i][1] <= t < words[i][2]
        if on:
            d.rounded_rectangle((x - 10, yc - size * 0.52, x + ww + 10, yc + size * 0.52), radius=12, fill=ORANGE + (255,))
        d.text((x, yc), w, font=f, fill=(255, 255, 255) if on else (14, 26, 46), anchor="lm")
        x += ww + 26
    a = np.asarray(im).astype(np.float32); al = a[..., 3:] / 255
    reg = img[CAP_Y0 - 10:CAP_Y1 + 10]
    reg[:] = reg * (1 - al) + a[..., :3] * al
    return img

def lerp_cam(a, b, u):
    return {k: a[k] + (b[k] - a[k]) * u for k in a}

def scene_parts(t, ln):
    lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]
    o = OV(); cam, hf, ra, gl = SCENES[ln["scene"]["type"]](o, ln, lt, dur, t)
    return o, cam, hf, ra, gl

CUT = 0.5
def frame(t, fi):
    lines = spec["lines"]; ln = active_line(spec, t) or lines[0]; i = lines.index(ln)
    o, cam, hf, ra, gl = scene_parts(t, ln)
    ov = o.im
    if i > 0:
        ph = (t - (ln["_s"] - 0.12)) / CUT
        if ph < 1:
            oo, pc, _, _, _ = scene_parts(ln["_s"] - 0.12, lines[i - 1])
            u = ease(ph)
            c2 = lerp_cam(pc, cam, u); c2["yaw"] = pc["yaw"] + (cam["yaw"] - pc["yaw"]) * u + 1.2 * math.sin(math.pi * u) * 0.5
            cam = c2
            # old overlay slides up & fades; new one comes in (already handles its own slide)
            oa = np.asarray(oo.im).copy(); shift = int(-160 * u)
            oa = np.roll(oa, shift, axis=0); oa[..., 3] = (oa[..., 3] * (1 - u)).astype(np.uint8)
            na = np.asarray(ov).copy(); na[..., 3] = (na[..., 3] * u).astype(np.uint8)
            ov = Image.alpha_composite(Image.fromarray(oa), Image.fromarray(na))
    img = terrain_frame(cam, hf, ra, gl)
    a = np.asarray(ov).astype(np.float32); al = a[..., 3:] / 255
    img = img * (1 - al) + a[..., :3] * al
    if t > total - 0.45:
        q = ease((t - (total - 0.45)) / 0.45)
        o0, c0, h0, r0, g0 = scene_parts(lines[0]["_s"], lines[0])
        im0 = terrain_frame(c0, h0, r0, g0); a0 = np.asarray(o0.im).astype(np.float32); al0 = a0[..., 3:] / 255
        im0 = im0 * (1 - al0) + a0[..., :3] * al0
        img = img * (1 - q) + im0 * q
    img = caption(img, t)
    y = 1862; pw = int((W - 120) * t / total)
    cv2.line(img, (60, y), (W - 60, y), (34, 52, 78), 8)
    if pw > 1:
        cv2.line(img, (60, y), (60 + pw, y), ORANGE, 8)
        cv2.circle(img, (60 + pw, y), 10, SNOW, -1, cv2.LINE_AA)
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        import time
        for tt_ in sys.argv[3].split(","):
            t0 = time.time()
            Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
            print(tt_, f"{time.time() - t0:.2f}s")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
