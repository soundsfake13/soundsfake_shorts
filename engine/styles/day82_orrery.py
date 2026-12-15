"""Day 82 — BRASS ORRERY style (a full spin of Earth isn't 24 hours).
A Victorian brass orrery seen from straight above, on midnight-blue velvet:
- polished spun brass everywhere, lit per frame: every gear/rim/plate has a height map whose screen-space gradient
  is lit from the upper left, plus a fixed conic 'spun metal' sheen and lathe rings, so highlights stay put while
  the gears turn; soft drop shadows give every part depth;
- interlocking background gears turn continuously; an ivory enamel degree ring (1 deg / 5 deg / 30 deg ticks) around
  a brass sun with rays; engraved dashed orbit; Earth is a cloisonne-enamel globe (blue/green/ochre enamel with
  brass wire outlines, polar ice) on a brass arm, lit half-day / half-night from the sun, with a brass pointer
  (red enamel tip) marking 'your noon spot';
- explanation scenes: a 24-hour ivory enamel dial with a blued-steel hand and knurled bezel, a jeweller's loupe
  that magnifies the last minutes before 24:00 / one degree of the ring, gold and red enamel wedges;
- type: DM Serif Display (ivory, and gold with a vertical metal gradient) + IM Fell English SC engraved labels;
- motion language: everything ticks and turns; scene changes are a brass iris that opens from the sun;
- ending: an engraved brass FAKE -> TRUE slot; a small gear knob rolls along a rack from FAKE to TRUE.
Music: original music-box melody (E major pentatonic, inharmonic bell partials) over clock tick-tock and a low pad;
ratchet clicks + whoosh on every iris.
Usage: python3 engine/styles/day82_orrery.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

NAVY = (10, 16, 34); IVORY = (244, 236, 214); GOLD = (240, 196, 96); RED = (200, 52, 40); INK = (46, 34, 22)
ENAMEL = (16, 26, 54); STEEL = (36, 62, 150)
DMS = "DMSerifDisplay-Regular.ttf"; FELL = "IMFeENsc28P.ttf"
_F = {}
def F(name, s):
    s = max(4, int(s)); k = (name, s)
    if k not in _F: _F[k] = ImageFont.truetype(f"{FONTS}/{name}", s)
    return _F[k]

def fbm(h, w, seed, oct_=5, base=4, gain=0.55):
    r = np.random.default_rng(seed); acc = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    for o in range(oct_):
        gh = max(2, int(base * 2 ** o)); gw = max(2, int(base * 2 ** o * w / h))
        acc += amp * cv2.resize(r.normal(0, 1, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp; amp *= gain
    return acc / tot

# ---------------- brass shading ----------------
RX = [0, 0.22, 0.45, 0.68, 0.86, 1.0]
RC = np.array([(40, 26, 10), (104, 68, 24), (172, 124, 50), (222, 178, 92), (250, 224, 156), (255, 250, 230)], np.float32)
def ramp(s):
    return np.stack([np.interp(s, RX, RC[:, k]) for k in range(3)], -1).astype(np.float32)
L3 = np.array([-0.5, -0.66, 0.56], np.float32); L3 /= np.linalg.norm(L3)
def brass(height, con, extra=0.0, k=2.6):
    gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3)
    nx, ny = -gx * k, -gy * k; inv = 1 / np.sqrt(nx * nx + ny * ny + 1)
    lam = (nx * L3[0] + ny * L3[1] + L3[2]) * inv
    s = 0.02 + 0.62 * lam + 0.30 * con + extra
    s = s + 0.3 * np.clip((lam - 0.86) / 0.12, 0, 1)
    return ramp(np.clip(s, 0, 1))
def conic(h, w, cx, cy, ph=0.9):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    th = np.arctan2(yy - cy, xx - cx); rr = np.hypot(xx - cx, yy - cy)
    return (0.5 + 0.5 * np.cos(2 * (th + ph))).astype(np.float32), rr

def over(img, x0, y0, col, a):
    h, w = a.shape; X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    aa = a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None]
    c = col[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] if isinstance(col, np.ndarray) and col.ndim == 3 else np.array(col, np.float32)
    reg = img[Y0:Y1, X0:X1]; reg[:] = reg * (1 - aa) + c * aa
def darken(img, x0, y0, a, s):
    h, w = a.shape; X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    img[Y0:Y1, X0:X1] *= (1 - s * a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None])
def P(pts): return np.round(np.array(pts, np.float64) * 16).astype(np.int32)
def paint(img, color, draw, a=1.0, blur=0):
    m = np.zeros((H, W), np.uint8); draw(m)
    x, y, w, h = cv2.boundingRect(m)
    if w == 0: return
    pad = int(blur * 3); x0, y0 = max(0, x - pad), max(0, y - pad); x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    aa = m[y0:y1, x0:x1].astype(np.float32) / 255
    if blur: aa = cv2.GaussianBlur(aa, (0, 0), blur)
    aa = aa[..., None] * a
    reg = img[y0:y1, x0:x1]; reg[:] = reg * (1 - aa) + np.array(color, np.float32) * aa

# ---------------- gears ----------------
class Gear:
    def __init__(s, R, n, spokes=5):
        S = int(2 * R + 24); s.S = S; s.R = R; ss = 3; big = S * ss; c = big / 2
        td = max(8, R * 0.085); Ri = R - td
        pts = []
        N = n * 24
        for k in range(N):
            a = 2 * math.pi * k / N; ph = (k % 24) / 24
            f = float(np.clip((0.5 - abs(ph - 0.5) - 0.08) / 0.14, 0, 1)); f = f * f * (3 - 2 * f)
            r = (Ri + td * f) * ss; pts.append((c + r * math.cos(a), c + r * math.sin(a)))
        m = Image.new("L", (big, big), 0); d = ImageDraw.Draw(m); d.polygon(pts, fill=255)
        rim = Ri - max(12, R * 0.15); hub = max(16, R * 0.22); spw = max(9, R * 0.09)
        if spokes and rim - hub > 20:
            for j in range(spokes):
                a0 = 2 * math.pi * j / spokes; a1 = 2 * math.pi * (j + 1) / spokes
                go = spw / 2 / rim + 0.02; gi = spw / 2 / hub + 0.05
                poly = [(c + rim * ss * math.cos(u), c + rim * ss * math.sin(u)) for u in np.linspace(a0 + go, a1 - go, 40)]
                poly += [(c + hub * ss * math.cos(u), c + hub * ss * math.sin(u)) for u in np.linspace(a1 - gi, a0 + gi, 20)]
                d.polygon(poly, fill=0)
        ax = max(4, R * 0.06) * ss; d.ellipse((c - ax, c - ax, c + ax, c + ax), fill=0)
        al = cv2.resize(np.asarray(m, np.float32) / 255, (S, S), interpolation=cv2.INTER_AREA)
        al = np.clip((cv2.GaussianBlur(al, (0, 0), 1.2) - 0.5) * 2.2 + 0.5, 0, 1)
        h = cv2.GaussianBlur(al, (0, 0), max(1.6, R * 0.02))
        s.con, rr = conic(S, S, S / 2, S / 2)
        h = h + 0.45 * cv2.GaussianBlur(np.clip((hub * 0.8 - rr) / 2, 0, 1), (0, 0), 2) * al
        h = h - 0.3 * np.exp(-((rr - (Ri - 5)) / 1.4) ** 2) * al
        s.alpha, s.h = al.astype(np.float32), h.astype(np.float32)
        s.lathe = (0.05 * np.sin(rr * 1.9)).astype(np.float32)
    def draw(s, img, cx, cy, ang, dim=1.0):
        S = s.S; M = cv2.getRotationMatrix2D((S / 2, S / 2), ang, 1)
        a = cv2.warpAffine(s.alpha, M, (S, S)); h = cv2.warpAffine(s.h, M, (S, S))
        col = brass(h, s.con, s.lathe) * dim
        x0, y0 = int(cx - S / 2), int(cy - S / 2)
        darken(img, x0 + 10, y0 + 16, cv2.GaussianBlur(a, (0, 0), 9), 0.6)
        over(img, x0, y0, col, a)

# ---------------- layout ----------------
SX, SY = 540, 1060                 # sun / orrery centre
RIN, ROUT = 372, 420               # ivory degree ring
RO = 280                           # orbit radius
ER = 66                            # earth radius
DX, DY, DR = 540, 1010, 330        # 24-hour dial

def make_bg():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    v = np.clip(1 - np.hypot((xx - 540) / 900, (yy - 1000) / 1250), 0, 1)
    nz = fbm(H, W, 3, 5, 6)
    img = np.array(NAVY, np.float32) * (0.45 + 0.75 * v[..., None]) * (1 + 0.10 * nz[..., None])
    grain = np.random.default_rng(5).normal(0, 1, (H, W)).astype(np.float32)
    img *= (1 + 0.035 * cv2.GaussianBlur(grain, (0, 0), 0.7))[..., None]
    r = np.random.default_rng(9)
    for _ in range(140):
        x, y = r.uniform(0, W), r.uniform(0, H); b = r.uniform(0.15, 0.6)
        cv2.circle(img, (int(x), int(y)), 1, tuple(float(c * b) for c in (255, 236, 200)), -1)
    m = np.zeros((H, W), np.uint8)
    for rad in (520, 600, 760):
        cv2.circle(m, (SX * 16, SY * 16), rad * 16, 255, 2, cv2.LINE_AA, 4)
    for k in range(12):
        a = k * math.pi / 6
        cv2.line(m, (int(SX + 470 * math.cos(a)), int(SY + 470 * math.sin(a))), (int(SX + 900 * math.cos(a)), int(SY + 900 * math.sin(a))), 255, 1, cv2.LINE_AA)
    img += (m.astype(np.float32) / 255 * 0.10)[..., None] * np.array(GOLD, np.float32)
    return img
BG = make_bg()

def make_orrery():
    col = np.zeros((H, W, 3), np.float32); al = np.zeros((H, W), np.float32)
    y0, y1, x0, x1 = SY - 470, SY + 470, SX - 470, SX + 470
    con, rr = conic(y1 - y0, x1 - x0, SX - x0, SY - y0)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32); th = np.arctan2(yy - SY, xx - SX)
    def band(a, b): return np.clip(np.minimum(rr - a, b - rr) + 0.5, 0, 1)
    rims = np.maximum(band(ROUT, ROUT + 16), band(RIN - 12, RIN))
    h = cv2.GaussianBlur(rims, (0, 0), 2.2)
    bc = brass(h, con, 0.04 * np.sin(rr * 1.9))
    face = band(RIN, ROUT)
    fc = np.array(IVORY, np.float32) * (1 + 0.05 * fbm(y1 - y0, x1 - x0, 11, 4, 6)[..., None])
    sh = cv2.GaussianBlur(rims, (0, 0), 4)
    fc *= (1 - 0.25 * sh * face)[..., None]
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for dgr in range(360):
        L = 22 if dgr % 30 == 0 else (13 if dgr % 5 == 0 else 7)
        a = math.radians(dgr); c_, s_ = math.cos(a), -math.sin(a)
        p0 = (SX - x0 + (ROUT - 1) * c_, SY - y0 + (ROUT - 1) * s_); p1 = (SX - x0 + (ROUT - 1 - L) * c_, SY - y0 + (ROUT - 1 - L) * s_)
        cv2.line(m, tuple(P(p0)), tuple(P(p1)), 255, 2 if dgr % 5 == 0 else 1, cv2.LINE_AA, 4)
    pim = Image.fromarray(m); d = ImageDraw.Draw(pim)
    for dgr in range(0, 360, 30):
        a = math.radians(dgr)
        d.text((SX - x0 + (RIN + 13) * math.cos(a), SY - y0 - (RIN + 13) * math.sin(a)), str(dgr), font=F(FELL, 20), fill=255, anchor="mm")
    m = np.asarray(pim).astype(np.float32) / 255
    fc = fc * (1 - m[..., None]) + np.array(INK, np.float32) * m[..., None]
    c = bc * rims[..., None] + fc * face[..., None]
    a = np.maximum(rims, face)
    # dashed orbit + inner engraved circle
    om = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for k in range(72):
        cv2.ellipse(om, (int((SX - x0) * 16), int((SY - y0) * 16)), (RO * 16, RO * 16), 0, k * 5, k * 5 + 3, 255, 2, cv2.LINE_AA, 4)
    cv2.circle(om, ((SX - x0) * 16, (SY - y0) * 16), 150 * 16, 160, 1, cv2.LINE_AA, 4)
    om = om.astype(np.float32) / 255 * 0.75
    c = c * (1 - om[..., None]) + np.array(GOLD, np.float32) * om[..., None]; a = np.maximum(a, om)
    # sun: rays + sphere
    rm = Image.new("L", ((x1 - x0) * 2, (y1 - y0) * 2), 0); d = ImageDraw.Draw(rm); cx2, cy2 = (SX - x0) * 2, (SY - y0) * 2
    for k in range(16):
        a0 = k * math.pi / 8; L = 128 if k % 2 == 0 else 104
        d.polygon([(cx2 + 2 * L * math.cos(a0), cy2 + 2 * L * math.sin(a0)),
                   (cx2 + 2 * 66 * math.cos(a0 + 0.15), cy2 + 2 * 66 * math.sin(a0 + 0.15)),
                   (cx2 + 2 * 66 * math.cos(a0 - 0.15), cy2 + 2 * 66 * math.sin(a0 - 0.15))], fill=255)
    rays = cv2.resize(np.asarray(rm, np.float32) / 255, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
    rh = cv2.GaussianBlur(rays, (0, 0), 3)
    rc = brass(rh, con, 0.1)
    c = c * (1 - rays[..., None]) + rc * rays[..., None]; a = np.maximum(a, rays)
    sph = np.clip(72 - rr + 0.5, 0, 1)
    hx, hy = (xx - SX) / 72, (yy - SY) / 72
    z = np.sqrt(np.clip(1 - hx * hx - hy * hy, 0, 1))
    lam = np.clip(hx * L3[0] + hy * L3[1] + z * L3[2], 0, 1)
    sc = ramp(np.clip(0.25 + 0.6 * lam + 0.35 * np.clip((lam - 0.9) / 0.1, 0, 1) + 0.12 * fbm(y1 - y0, x1 - x0, 21, 3, 10), 0, 1))
    sc = sc * np.array((1.05, 0.98, 0.82), np.float32)
    dshadow = cv2.GaussianBlur(sph, (0, 0), 8)
    c *= (1 - 0.5 * np.roll(np.roll(dshadow, 8, 0), 6, 1))[..., None]
    c = c * (1 - sph[..., None]) + sc * sph[..., None]; a = np.maximum(a, sph)
    col[y0:y1, x0:x1] = c; al[y0:y1, x0:x1] = a
    shadow = cv2.GaussianBlur(np.roll(np.roll(np.maximum(rims, face), 16, 0), 10, 1), (0, 0), 12)
    sh_full = np.zeros((H, W), np.float32); sh_full[y0:y1, x0:x1] = shadow
    return col, al, sh_full
ORC, ORA, ORS = make_orrery()

def make_dial():
    col = np.zeros((H, W, 3), np.float32); al = np.zeros((H, W), np.float32)
    R2 = DR + 34; y0, y1, x0, x1 = DY - R2 - 4, DY + R2 + 4, DX - R2 - 4, DX + R2 + 4
    con, rr = conic(y1 - y0, x1 - x0, DX - x0, DY - y0)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32); th = np.arctan2(yy - DY, xx - DX)
    bez = np.clip(np.minimum(rr - DR, R2 - rr) + 0.5, 0, 1)
    knurl = (np.clip(rr - (R2 - 12), 0, 1) * (0.5 + 0.5 * np.sign(np.sin(th * 120)))).astype(np.float32)
    h = cv2.GaussianBlur(bez, (0, 0), 3) + 0.25 * cv2.GaussianBlur(knurl * bez, (0, 0), 0.8)
    bc = brass(h, con, 0.04 * np.sin(rr * 1.9))
    face = np.clip(DR - rr + 0.5, 0, 1)
    fc = np.array(IVORY, np.float32) * (1.02 - 0.10 * (rr / DR) ** 2)[..., None] * (1 + 0.04 * fbm(y1 - y0, x1 - x0, 13, 4, 6)[..., None])
    fc *= (1 - 0.3 * cv2.GaussianBlur(bez, (0, 0), 5) * face)[..., None]
    m = np.zeros((y1 - y0, x1 - x0), np.uint8); cx, cy = DX - x0, DY - y0
    for rad in (DR - 14, DR - 40):
        cv2.circle(m, (cx * 16, cy * 16), rad * 16, 255, 2, cv2.LINE_AA, 4)
    for k in range(288):
        a = -math.pi / 2 + k * 2 * math.pi / 288; hour = k % 12 == 0; q = k % 3 == 0
        r0 = DR - 14; r1 = DR - (40 if hour else (30 if q else 22))
        cv2.line(m, tuple(P((cx + r0 * math.cos(a), cy + r0 * math.sin(a)))), tuple(P((cx + r1 * math.cos(a), cy + r1 * math.sin(a)))),
                 255, 4 if hour else (2 if q else 1), cv2.LINE_AA, 4)
    pim = Image.fromarray(m); d = ImageDraw.Draw(pim)
    for hr in range(24):
        a = -math.pi / 2 + hr * 2 * math.pi / 24
        d.text((cx + (DR - 72) * math.cos(a), cy + (DR - 72) * math.sin(a)), str(hr if hr else 24), font=F(DMS, 40 if hr % 6 == 0 else 32), fill=255, anchor="mm")
    m = np.asarray(pim).astype(np.float32) / 255
    fc = fc * (1 - m[..., None]) + np.array(INK, np.float32) * m[..., None]
    c = bc * bez[..., None] + fc * face[..., None]; a = np.maximum(bez, face)
    col[y0:y1, x0:x1] = c; al[y0:y1, x0:x1] = a
    sh = np.zeros((H, W), np.float32); sh[y0:y1, x0:x1] = cv2.GaussianBlur(np.roll(np.roll(a, 18, 0), 10, 1), (0, 0), 14)
    return col, al, sh
DLC, DLA, DLS = make_dial()

def make_plaque(w, h, rad=34, frame=14, seed=1):
    ss = 3; m = Image.new("L", (w * ss, h * ss), 0); d = ImageDraw.Draw(m)
    d.rounded_rectangle((0, 0, w * ss - 1, h * ss - 1), radius=rad * ss, fill=255)
    mi = Image.new("L", (w * ss, h * ss), 0); di = ImageDraw.Draw(mi)
    di.rounded_rectangle((frame * ss, frame * ss, (w - frame) * ss - 1, (h - frame) * ss - 1), radius=max(4, rad - frame) * ss, fill=255)
    a = cv2.resize(np.asarray(m, np.float32) / 255, (w, h), interpolation=cv2.INTER_AREA)
    ai = cv2.resize(np.asarray(mi, np.float32) / 255, (w, h), interpolation=cv2.INTER_AREA)
    fr = np.clip(a - ai, 0, 1)
    hgt = cv2.GaussianBlur(fr, (0, 0), 2.5)
    con, rr = conic(h, w, w / 2, h / 2)
    bc = brass(hgt, con * 0.8)
    ec = np.array(ENAMEL, np.float32) * (1 + 0.12 * fbm(h, w, seed, 4, 3)[..., None])
    ec *= (1 - 0.6 * cv2.GaussianBlur(fr, (0, 0), 6))[..., None]
    ec += np.array((60, 80, 130), np.float32) * np.clip(1 - np.abs(np.mgrid[0:h, 0:w][0] / h - 0.18) * 6, 0, 1)[..., None] * 0.08
    col = bc * fr[..., None] + ec * ai[..., None]
    return col.astype(np.float32), a.astype(np.float32)

def make_loupe(R=165):
    S = 2 * R + 40; c = S / 2
    con, rr = conic(S, S, c, c)
    ring = np.clip(np.minimum(rr - R, R + 18 - rr) + 0.5, 0, 1)
    h = cv2.GaussianBlur(ring, (0, 0), 2.5)
    col = brass(h, con, 0.04 * np.sin(rr * 2.2))
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    glare = np.clip(1 - np.abs(np.hypot(xx - c + 30, yy - c + 30) - R * 0.78) / 14, 0, 1) * (np.arctan2(yy - c, xx - c) < -1.2) * (np.arctan2(yy - c, xx - c) > -2.6)
    inside = np.clip(R - rr + 0.5, 0, 1)
    return col, ring, inside, cv2.GaussianBlur(glare.astype(np.float32), (0, 0), 3), S
LPC, LPA, LPI, LPG, LPS = make_loupe()

def loupe(img, cx, cy, content, a=1.0, target=None):
    """content(local) draws into a float32 (S,S,3) ivory-filled image; brass bezel + glass glare on top."""
    S = LPS; x0, y0 = int(cx - S / 2), int(cy - S / 2)
    if target is not None:
        tx, ty = target
        for side in (-1, 1):
            paint(img, GOLD, lambda m, side=side: cv2.line(m, tuple(P((cx + side * 150, cy + 70))), tuple(P((tx, ty))), 255, 2, cv2.LINE_AA, 4), 0.6 * a)
        paint(img, GOLD, lambda m: cv2.circle(m, tuple(P((tx, ty))), 18 * 16, 255, 3, cv2.LINE_AA, 4), a)
    loc = np.empty((S, S, 3), np.float32); loc[:] = IVORY
    yy = np.arange(S, dtype=np.float32)[:, None]; loc *= (1.03 - 0.08 * (yy / S))[..., None]
    content(loc)
    darken(img, x0 + 10, y0 + 16, cv2.GaussianBlur(np.maximum(LPA, LPI), (0, 0), 10), 0.55 * a)
    over(img, x0, y0, loc, LPI * a)
    darken(img, x0, y0, cv2.GaussianBlur(LPI * (1 - np.clip((165 - 8 - np.hypot(*(np.mgrid[0:S, 0:S] - S / 2))) / 10, 0, 1)), (0, 0), 3), 0.25 * a)
    over(img, x0, y0, np.full((S, S, 3), 255, np.float32), LPG * 0.22 * a)
    over(img, x0, y0, LPC, LPA * a)

# ---------------- text ----------------
def text_layer(parts, size, font=DMS):
    f = F(font, size); sp = f.getlength(" ")
    ws = [f.getlength(t) for t, _ in parts]; tw = sum(ws) + sp * (len(parts) - 1)
    pad = 24; w = int(tw + 2 * pad); h = int(size * 1.5 + 2 * pad)
    masks = {}
    x = pad
    for (t, kind), ww in zip(parts, ws):
        if kind not in masks: masks[kind] = Image.new("L", (w, h), 0)
        ImageDraw.Draw(masks[kind]).text((x, h / 2), t, font=f, fill=255, anchor="lm"); x += ww + sp
    return {k: np.asarray(v).astype(np.float32) / 255 for k, v in masks.items()}, w, h, tw
_TL = {}
def put(img, parts, cx, cy, size, font=DMS, a=1.0, maxw=980, shadow=0.75):
    parts = tuple((t, k) for t, k in parts)
    f = F(font, size); tw = sum(f.getlength(t) for t, _ in parts) + f.getlength(" ") * (len(parts) - 1)
    while tw > maxw and size > 30:
        size -= 2; f = F(font, size); tw = sum(f.getlength(t) for t, _ in parts) + f.getlength(" ") * (len(parts) - 1)
    key = (parts, size, font)
    if key not in _TL:
        masks, w, h, _ = text_layer(parts, size, font)
        allm = sum(masks.values())
        sh = cv2.GaussianBlur(allm, (0, 0), max(3, size * 0.06))
        ol = cv2.GaussianBlur(cv2.dilate(allm, np.ones((3, 3), np.uint8)), (0, 0), 1.2)
        cols = []
        for kind, m in masks.items():
            if kind == "gold":
                yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
                g = ramp(np.clip(0.92 - 0.5 * np.abs(yy - 0.42) * 2.2 + 0.0 * m, 0, 1)) * np.ones((1, w, 1), np.float32)
                cols.append((g, m))
            else:
                c = {"ivory": IVORY, "red": RED, "ink": INK, "steel": STEEL}[kind]
                cols.append((np.array(c, np.float32), m))
        _TL[key] = (sh, ol, cols, w, h)
    sh, ol, cols, w, h = _TL[key]
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    darken(img, x0 + 4, y0 + int(size * 0.07), sh, shadow * a)
    darken(img, x0, y0, ol, 0.55 * a)
    for c, m in cols: over(img, x0, y0, c if isinstance(c, np.ndarray) and c.ndim == 3 else c, m * a)
    return size

# ---------------- earth ----------------
def make_earth():
    S = 2 * ER + 4; c = S / 2
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32); rr = np.hypot(xx - c, yy - c)
    disc = np.clip(ER - rr + 0.5, 0, 1)
    n1 = fbm(S, S, 41, 5, 3); n2 = fbm(S, S, 43, 4, 4)
    land = (n1 > 0.18).astype(np.float32) * (rr < ER - 2)
    land = cv2.GaussianBlur(land, (0, 0), 0.8)
    ice = np.clip((ER * 0.24 - rr) / 3, 0, 1)
    ocean = np.array((30, 82, 170), np.float32) * (1 + 0.15 * n2[..., None])
    lc = np.where((n2 > 0.1)[..., None], np.array((200, 160, 84), np.float32), np.array((78, 150, 86), np.float32))
    col = ocean * (1 - land[..., None]) + lc * land[..., None]
    col = col * (1 - ice[..., None]) + np.array((242, 246, 250), np.float32) * ice[..., None]
    edge = np.clip(cv2.morphologyEx((land > 0.5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((2, 2), np.uint8)).astype(np.float32), 0, 1)
    edge = np.maximum(edge, np.clip(1 - np.abs(rr - ER * 0.24) / 1.0, 0, 1))
    col = col * (1 - 0.85 * edge[..., None]) + np.array((236, 196, 110), np.float32) * 0.85 * edge[..., None]
    return col.astype(np.float32), disc.astype(np.float32), S
ETC, ETA, ES = make_earth()
_ey, _ex = (np.mgrid[0:ES, 0:ES].astype(np.float32) - ES / 2) / ER
_ez = np.sqrt(np.clip(1 - _ex ** 2 - _ey ** 2, 0, 1))

def epos(psi): return SX + RO * math.cos(psi), SY - RO * math.sin(psi)
def earth(img, psi, phi, a=1.0):
    ex, ey = epos(psi)
    ux, uy = (SX - ex) / RO, (SY - ey) / RO
    M = cv2.getRotationMatrix2D((ES / 2, ES / 2), math.degrees(phi), 1)
    col = cv2.warpAffine(ETC, M, (ES, ES), borderMode=cv2.BORDER_REPLICATE)
    lam = (_ex * ux + _ey * uy) * 0.9 + 0.12 * _ez
    day = np.clip((lam + 0.08) / 0.3, 0, 1)
    shade = (0.16 + 0.95 * day * (0.55 + 0.45 * _ez)) * (0.75 + 0.25 * _ez)
    col = col * shade[..., None]
    rim = np.clip(1 - np.abs(np.hypot(_ex, _ey) - 0.97) / 0.08, 0, 1) * (0.3 + 0.7 * day)
    col += np.array((90, 150, 255), np.float32) * 0.35 * rim[..., None]
    x0, y0 = int(round(ex - ES / 2)), int(round(ey - ES / 2))
    darken(img, x0 + 8, y0 + 12, cv2.GaussianBlur(ETA, (0, 0), 7), 0.6 * a)
    over(img, x0, y0, col, ETA * a)
    paint(img, (120, 80, 28), lambda m: cv2.circle(m, tuple(P((ex, ey))), (ER + 5) * 16, 255, 5, cv2.LINE_AA, 4), a)
    paint(img, (246, 214, 140), lambda m: cv2.ellipse(m, tuple(P((ex, ey))), ((ER + 4) * 16, (ER + 4) * 16), 0, 190, 290, 255, 2, cv2.LINE_AA, 4), a)
    return ex, ey

def needle(img, ex, ey, phi, a=1.0, L=ER + 50):
    dx, dy = math.cos(phi), -math.sin(phi); px, py = -dy, dx
    tail = (ex - dx * 16, ey - dy * 16); tip = (ex + dx * L, ey + dy * L)
    body = [(tail[0] + px * 5, tail[1] + py * 5), (ex + dx * (L - 24) + px * 4, ey + dy * (L - 24) + py * 4),
            (ex + dx * (L - 24) - px * 4, ey + dy * (L - 24) - py * 4), (tail[0] - px * 5, tail[1] - py * 5)]
    head = [tip, (ex + dx * (L - 30) + px * 12, ey + dy * (L - 30) + py * 12), (ex + dx * (L - 30) - px * 12, ey + dy * (L - 30) - py * 12)]
    paint(img, (0, 0, 0), lambda m: cv2.fillPoly(m, [P([(x + 5, y + 8) for x, y in body + head])], 255, cv2.LINE_AA, 4), 0.45 * a, blur=3)
    paint(img, (150, 104, 36), lambda m: cv2.fillPoly(m, [P(body)], 255, cv2.LINE_AA, 4), a)
    paint(img, (250, 222, 150), lambda m: cv2.line(m, tuple(P((ex + px * 1.5, ey + py * 1.5))), tuple(P((ex + dx * (L - 26) + px * 1.5, ey + dy * (L - 26) + py * 1.5))), 255, 2, cv2.LINE_AA, 4), a)
    paint(img, RED, lambda m: cv2.fillPoly(m, [P(head)], 255, cv2.LINE_AA, 4), a)
    paint(img, (255, 140, 120), lambda m: cv2.line(m, tuple(P(head[0])), tuple(P(head[1])), 255, 2, cv2.LINE_AA, 4), 0.6 * a)
    paint(img, (190, 140, 60), lambda m: cv2.circle(m, tuple(P((ex, ey))), 9 * 16, 255, -1, cv2.LINE_AA, 4), a)
    paint(img, (255, 238, 190), lambda m: cv2.circle(m, tuple(P((ex - 2.5, ey - 2.5))), 3 * 16, 255, -1, cv2.LINE_AA, 4), a)

def arm(img, ex, ey, a=1.0):
    dx, dy = ex - SX, ey - SY; L = math.hypot(dx, dy); px, py = -dy / L * 3, dx / L * 3
    paint(img, (0, 0, 0), lambda m: cv2.line(m, tuple(P((SX + 8, SY + 12))), tuple(P((ex + 8, ey + 12))), 255, 18, cv2.LINE_AA, 4), 0.45 * a, blur=5)
    paint(img, (96, 62, 22), lambda m: cv2.line(m, tuple(P((SX, SY))), tuple(P((ex, ey))), 255, 18, cv2.LINE_AA, 4), a)
    paint(img, (200, 150, 66), lambda m: cv2.line(m, tuple(P((SX, SY))), tuple(P((ex, ey))), 255, 12, cv2.LINE_AA, 4), a)
    paint(img, (252, 228, 160), lambda m: cv2.line(m, tuple(P((SX - px, SY - py))), tuple(P((ex - px, ey - py))), 255, 3, cv2.LINE_AA, 4), a)

GEARS = [(Gear(235, 36, 6), 70, 1470, 1), (Gear(150, 24, 5), 985, 1350, -1), (Gear(84, 14, 4), 0, 0, 1),
         (Gear(125, 20, 5), 1010, 640, 1), (Gear(175, 28, 6), 40, 700, -1)]
g2 = GEARS[1]; ang = math.radians(118); dd = 150 + 84 - 10
GEARS[2] = (GEARS[2][0], int(985 + dd * math.cos(ang)), int(1350 + dd * math.sin(ang)), 1)
def gears(img, t, speed=1.0, dim=0.72):
    for g, x, y, sgn in GEARS:
        g.draw(img, x, y, sgn * t * speed * 2400 / g.R, dim)

def sun_glow(img, t, a=1.0):
    k = 0.30 + 0.06 * math.sin(t * 2.2)
    y0, y1, x0, x1 = SY - 300, SY + 300, SX - 300, SX + 300
    img[y0:y1, x0:x1] += GLOW[..., None] * np.array((255, 180, 80), np.float32) * k * a
_gy, _gx = np.mgrid[-300:300, -300:300].astype(np.float32)
GLOW = np.exp(-(np.hypot(_gx, _gy) / 120) ** 2).astype(np.float32)

def pivot(img):
    paint(img, (0, 0, 0), lambda m: cv2.circle(m, tuple(P((SX + 5, SY + 8))), 20 * 16, 255, -1, cv2.LINE_AA, 4), 0.4, blur=4)
    paint(img, (150, 104, 36), lambda m: cv2.circle(m, tuple(P((SX, SY))), 20 * 16, 255, -1, cv2.LINE_AA, 4))
    paint(img, (236, 196, 112), lambda m: cv2.circle(m, tuple(P((SX, SY))), 15 * 16, 255, -1, cv2.LINE_AA, 4))
    paint(img, (96, 62, 22), lambda m: cv2.line(m, tuple(P((SX - 11, SY + 4))), tuple(P((SX + 11, SY - 4))), 255, 4, cv2.LINE_AA, 4))

def orrery(img, t, psi, phi, speed=1.0, earth_a=1.0, show_needle=True):
    gears(img, t, speed)
    darken(img, 0, 0, ORS, 0.55)
    over(img, 0, 0, ORC, ORA)
    ex, ey = epos(psi)
    arm(img, ex, ey)
    sun_glow(img, t); pivot(img)
    ex, ey = earth(img, psi, phi, earth_a)
    if show_needle: needle(img, ex, ey, phi, earth_a)
    return ex, ey

def wedge(img, cx, cy, r, a0, a1, color, a=0.5, rim=True):
    s0, s1 = -math.degrees(a0), -math.degrees(a1)
    lo, hi = min(s0, s1), max(s0, s1)
    if hi - lo < 0.2: return
    paint(img, color, lambda m: cv2.ellipse(m, tuple(P((cx, cy))), (int(r * 16), int(r * 16)), 0, lo, hi, 255, -1, cv2.LINE_AA, 4), a)
    if rim: paint(img, color, lambda m: cv2.ellipse(m, tuple(P((cx, cy))), (int(r * 16), int(r * 16)), 0, lo, hi, 255, 3, cv2.LINE_AA, 4), min(1, a * 2))

def dashed(img, p0, p1, color, a=0.8, dash=16, gap=10, th=3):
    L = math.hypot(p1[0] - p0[0], p1[1] - p0[1]); dx, dy = (p1[0] - p0[0]) / L, (p1[1] - p0[1]) / L
    def dr(m):
        s = 0.0
        while s < L:
            e = min(L, s + dash)
            cv2.line(m, tuple(P((p0[0] + dx * s, p0[1] + dy * s))), tuple(P((p0[0] + dx * e, p0[1] + dy * e))), 255, th, cv2.LINE_AA, 4)
            s += dash + gap
    paint(img, color, dr, a)

def seq(lt, t0, d=0.5): return float(np.clip((lt - t0) / d, 0, 1))

# ---------------- scenes ----------------
PSI_HOOK = 1.95
def spin(t): return t * 2 * math.pi / 2.2

def sc_hook(img, ln, lt, dur, t):
    sc = ln["scene"]
    orrery(img, t, PSI_HOOK + 0.03 * t, spin(t))
    ys = [200, 345, 500]; gold = set(sc.get("gold", []))
    for i, (s, y) in enumerate(zip(sc["lines"], ys)):
        put(img, [(s, "gold" if i in gold else "ivory")], 540, y, sc.get("size", 136) + (14 if i in gold else 0))
    u = seq(lt, 0.9, 0.3)
    if u > 0:
        f = F(DMS, sc.get("size", 136) + 14); w = f.getlength(sc["lines"][2]); x0 = 540 - w / 2 - 10
        paint(img, RED, lambda m: cv2.line(m, tuple(P((x0 + 10, ys[2] + 66))), tuple(P((x0 + 10 + w * ease(u), ys[2] + 60))), 255, 10, cv2.LINE_AA, 4), 0.95)

def sc_tease(img, ln, lt, dur, t):
    orrery(img, t, PSI_HOOK + 0.03 * t, spin(t) * 1.6, speed=2.2)
    img *= 0.42
    cx, cy = 540, 820
    over(img, cx - PLW // 2, cy - PLH // 2, PLC, PLA)
    u = back(seq(lt, 0.0, 0.35))
    put(img, [("Where do", "ivory")], cx, cy - 150, 110)
    put(img, [("4 minutes", "gold")], cx, cy, int(150 * (0.6 + 0.4 * u)))
    put(img, [("go?", "ivory")], cx, cy + 150, 110)
    tick = (int(lt * 2) % 2)
    put(img, [("WAIT FOR IT", "gold" if tick else "ivory")], cx, cy + 330, 46, FELL, a=seq(lt, dur * 0.55, 0.2))

def dial_base(img, t):
    gears(img, t, 1.0)
    darken(img, 0, 0, DLS, 0.6)
    over(img, 0, 0, DLC, DLA)
def hand(img, T, color=STEEL, a=1.0, L=DR - 30):
    ang = -math.pi / 2 + T / 24 * 2 * math.pi; dx, dy = math.cos(ang), math.sin(ang); px, py = -dy, dx
    tip = (DX + dx * L, DY + dy * L); tail = (DX - dx * 50, DY - dy * 50)
    poly = [tip, (DX + dx * L * 0.62 + px * 13, DY + dy * L * 0.62 + py * 13), (DX + px * 7, DY + py * 7), (tail[0] + px * 4, tail[1] + py * 4),
            (tail[0] - px * 4, tail[1] - py * 4), (DX - px * 7, DY - py * 7), (DX + dx * L * 0.62 - px * 13, DY + dy * L * 0.62 - py * 13)]
    paint(img, (0, 0, 0), lambda m: cv2.fillPoly(m, [P([(x + 6, y + 10) for x, y in poly])], 255, cv2.LINE_AA, 4), 0.45 * a, blur=4)
    paint(img, color, lambda m: cv2.fillPoly(m, [P(poly)], 255, cv2.LINE_AA, 4), a)
    hl = tuple(min(255, c * 1.9 + 40) for c in color)
    paint(img, hl, lambda m: cv2.line(m, tuple(P((DX + px * 2, DY + py * 2))), tuple(P((DX + dx * L * 0.9 + px * 1, DY + dy * L * 0.9 + py * 1))), 255, 2, cv2.LINE_AA, 4), 0.7 * a)
def cap(img):
    paint(img, (150, 104, 36), lambda m: cv2.circle(m, tuple(P((DX, DY))), 22 * 16, 255, -1, cv2.LINE_AA, 4))
    paint(img, (250, 226, 160), lambda m: cv2.circle(m, tuple(P((DX - 5, DY - 6))), 8 * 16, 255, -1, cv2.LINE_AA, 4), blur=2)
def sweep(img, T0, T1, color, a=0.35):
    wedge(img, DX, DY, DR - 16, -(-math.pi / 2 + T0 / 24 * 2 * math.pi), -(-math.pi / 2 + T1 / 24 * 2 * math.pi), color, a, rim=False)
def fmt(T):
    s = int(round(T * 3600)); return f"{s // 3600}h {(s // 60) % 60:02d}m {s % 60:02d}s"
def counter(img, T, gold=False, a=1.0):
    over(img, 540 - CTW // 2, DY + 150 - CTH // 2, CTC, CTA * a)
    put(img, [(fmt(T), "gold" if gold else "ivory")], 540, DY + 150, 54, shadow=0.4, a=a)
SID = 23 + 56 / 60 + 4 / 3600
PPM = 26
def loupe_time(T, extra=None):
    def content(loc):
        S = LPS; x24 = S / 2 + 60; ytop = 70
        m = np.zeros((S, S), np.uint8)
        for k in range(-12, 6):
            x = x24 + k * PPM; L = 80 if k == 0 else (54 if k % 5 == 0 else 30)
            cv2.line(m, tuple(P((x, ytop))), tuple(P((x, ytop + L))), 255, 4 if k % 5 == 0 else 2, cv2.LINE_AA, 4)
        cv2.line(m, tuple(P((0, ytop))), tuple(P((S, ytop))), 255, 2, cv2.LINE_AA, 4)
        a = m.astype(np.float32)[..., None] / 255; loc[:] = loc * (1 - a) + np.array(INK, np.float32) * a
        pim = Image.new("L", (S, S), 0); d = ImageDraw.Draw(pim)
        d.text((x24, ytop + 112), "24:00", font=F(DMS, 34), fill=255, anchor="mm")
        d.text((x24 - 5 * PPM, ytop + 84), "23:55", font=F(DMS, 24), fill=180, anchor="mm")
        tm = np.asarray(pim).astype(np.float32)[..., None] / 255; loc[:] = loc * (1 - tm) + np.array(INK, np.float32) * tm
        if T is not None:
            xm = x24 + (T - 24) * 60 * PPM
            if extra is not None and extra > 0:
                xe = xm + extra * 4 * PPM
                cv2.rectangle(loc, (int(xm), ytop + 150), (int(xe), ytop + 172), GOLD, -1)
            elif T > 23.8:
                cv2.rectangle(loc, (int(xm), ytop + 150), (int(x24), ytop + 172), RED, -1)
            if -10 < xm < S + 10:
                pts = [(xm, ytop + 6), (xm + 9, ytop + 40), (xm + 5, S), (xm - 5, S), (xm - 9, ytop + 40)]
                hm = np.zeros((S, S), np.uint8); cv2.fillPoly(hm, [P(pts)], 255, cv2.LINE_AA, 4)
                ha = hm.astype(np.float32)[..., None] / 255
                loc[:] = loc * (1 - ha) + np.array(STEEL, np.float32) * ha
    return content

def sc_stars(img, ln, lt, dur, t):
    dial_base(img, t)
    u = ease(seq(lt, 0.25, dur * 0.62))
    T = SID * u
    sweep(img, 0, T, GOLD, 0.22)
    put(img, [("measured by the stars", "ink")], 540, DY - 125, 34, FELL, shadow=0.0, maxw=520)
    star = [(540 + (26 if k % 2 == 0 else 11) * math.cos(-math.pi / 2 + k * math.pi / 5), DY - 175 + (26 if k % 2 == 0 else 11) * math.sin(-math.pi / 2 + k * math.pi / 5)) for k in range(10)]
    paint(img, (200, 150, 60), lambda m: cv2.fillPoly(m, [P(star)], 255, cv2.LINE_AA, 4))
    hand(img, T); cap(img)
    counter(img, T)
    la = seq(lt, dur * 0.35, 0.3)
    if la > 0:
        loupe(img, 540, 400, loupe_time(T if T > 23.5 else None), a=la, target=(DX, DY - DR + 30))
        if u >= 1:
            put(img, [("4 min short", "red")], 540, 603, 44, DMS, shadow=0.5, maxw=400)

def sc_move(img, ln, lt, dur, t):
    u = ease(seq(lt, 0.2, dur * 0.8))
    p0, p1 = 2.35, 3.35; psi = p0 + (p1 - p0) * u
    gears(img, t, 1.0); darken(img, 0, 0, ORS, 0.55); over(img, 0, 0, ORC, ORA)
    if u > 0.01:
        def trail(m):
            cv2.ellipse(m, tuple(P((SX, SY))), (RO * 16, RO * 16), 0, -math.degrees(psi) + 2, -math.degrees(p0), 255, 8, cv2.LINE_AA, 4)
        paint(img, GOLD, trail, 0.85)
    ex, ey = epos(psi); arm(img, ex, ey); sun_glow(img, t); pivot(img)
    earth(img, psi, spin(t)); needle(img, ex, ey, spin(t))
    if u > 0.05:
        tg = psi + math.pi / 2; dx, dy = math.cos(tg), -math.sin(tg)
        b = (ex + dx * 96, ey + dy * 96); tip = (ex + dx * 140, ey + dy * 140); px, py = -dy, dx
        paint(img, GOLD, lambda m: cv2.fillPoly(m, [P([tip, (b[0] + px * 16, b[1] + py * 16), (b[0] - px * 16, b[1] - py * 16)])], 255, cv2.LINE_AA, 4))
    h = ln["scene"].get("head", ["It's also", "orbiting."])
    put(img, [(h[0], "ivory")], 540, 215, 104); put(img, [(h[1], "gold")], 540, 345, 118)
    put(img, [("orbit step exaggerated · not to scale", "ivory")], 540, 570, 26, FELL, a=0.75, shadow=0.3)

PSI_DEG = 3.4
def sc_degree(img, ln, lt, dur, t):
    orrery(img, t, PSI_DEG, spin(t))
    a = PSI_DEG
    u = seq(lt, 0.15, 0.4)
    wedge(img, SX, SY, ROUT, a, a + math.radians(1) * 1.0, GOLD, 0.9)
    rx, ry = SX + (ROUT - 8) * math.cos(a), SY - (ROUT - 8) * math.sin(a)
    def content(loc):
        S = LPS; m = np.zeros((S, S), np.uint8); PPD = 120; xc = S / 2; y0 = 80
        span = (seq(lt, 0.5, 0.5))
        x0p, x1p = xc - PPD / 2, xc + PPD / 2
        if span > 0:
            cv2.rectangle(loc, (int(x0p), y0), (int(x0p + PPD * ease(span)), y0 + 70), (250, 214, 120), -1)
        for k in range(-3, 4):
            for sub in range(10):
                x = xc - PPD / 2 + (k + sub / 10) * PPD
                L = 70 if sub == 0 else (40 if sub == 5 else 22)
                cv2.line(m, tuple(P((x, y0))), tuple(P((x, y0 + L))), 255, 4 if sub == 0 else 1, cv2.LINE_AA, 4)
        cv2.line(m, tuple(P((0, y0))), tuple(P((S, y0))), 255, 2, cv2.LINE_AA, 4)
        al = m.astype(np.float32)[..., None] / 255; loc[:] = loc * (1 - al) + np.array(INK, np.float32) * al
        pim = Image.new("L", (S, S), 0); d = ImageDraw.Draw(pim)
        d.text((xc, y0 + 135), "1°", font=F(DMS, 92), fill=255, anchor="mm")
        d.text((xc, y0 + 215), "ONE DAY", font=F(FELL, 34), fill=255, anchor="mm")
        tm = np.asarray(pim).astype(np.float32)[..., None] / 255 * span
        loc[:] = loc * (1 - tm) + np.array((150, 40, 30), np.float32) * tm
    loupe(img, 540, 360, content, a=u, target=(rx, ry))
    put(img, [("360° ÷ 365 days", "gold")], 540, 585, 46, a=seq(lt, 0.9, 0.3), maxw=700)

PSI0, PSI1 = 3.49, 4.1
def sc_catch(img, ln, lt, dur, t):
    ua = ease(seq(lt, 0.25, dur * 0.42))
    ub = seq(lt, dur * 0.5, 0.25)
    uc = ease(seq(lt, dur * 0.64, dur * 0.22))
    psi = PSI0 + (PSI1 - PSI0) * ua
    phi0 = PSI0 + math.pi
    phi = phi0 + 2 * math.pi * ua + (PSI1 - PSI0) * uc
    gears(img, t, 1.0); darken(img, 0, 0, ORS, 0.55); over(img, 0, 0, ORC, ORA)
    gx, gy = epos(PSI0)
    dashed(img, (gx, gy), (SX, SY), GOLD, 0.5)
    sun_glow(img, t)
    earth(img, PSI0, phi0, a=0.35); needle(img, gx, gy, phi0, a=0.35)
    ex, ey = epos(psi); arm(img, ex, ey); pivot(img)
    if ub > 0:
        wedge(img, ex, ey, 150, phi0, psi + math.pi, RED, 0.5 * ub * (1 - uc))
    if uc > 0:
        wedge(img, ex, ey, 150, phi0, phi0 + (PSI1 - PSI0) * uc, GOLD, 0.7)
    earth(img, psi, phi)
    if ua >= 1:
        dx, dy = math.cos(phi0), -math.sin(phi0)
        dashed(img, (ex, ey), (ex + dx * 330, ey + dy * 330), IVORY, 0.55 * (1 - uc), dash=10, gap=10, th=2)
    if ub > 0:
        dashed(img, (ex, ey), (SX, SY), RED, 0.8 * ub)
    needle(img, ex, ey, phi)
    if uc > 0.3:
        mid = phi0 + (PSI1 - PSI0) / 2
        put(img, [("+4 min", "gold")], ex + 225, ey + 30, 66, a=seq(uc, 0.3, 0.3), maxw=300)
    if uc <= 0:
        put(img, [("One full spin…", "ivory")], 540, 250, 100, a=1.0)
        if ub > 0: put(img, [("Sun not overhead yet", "red")], 540, 380, 60, a=ub)
    else:
        put(img, [("…plus a bit more", "gold")], 540, 250, 100, a=uc ** 0.5)
    put(img, [("orbit step exaggerated · not to scale", "ivory")], 540, 570, 26, FELL, a=0.75, shadow=0.3)

def sc_payoff(img, ln, lt, dur, t):
    dial_base(img, t)
    u = ease(seq(lt, 0.4, dur * 0.4))
    sweep(img, 0, SID, (200, 160, 80), 0.2)
    sweep(img, SID - 0.02, SID + (24 - SID) * u, GOLD, 0.8)
    put(img, [("one spin + a little extra", "ink")], 540, DY + 82, 34, FELL, shadow=0.0, maxw=560)
    hand(img, SID, STEEL)
    hand(img, SID + (24 - SID) * u, (184, 132, 48), a=seq(lt, 0.3, 0.2))
    cap(img)
    counter(img, SID + (24 - SID) * u, gold=u >= 1)
    loupe(img, 540, 400, loupe_time(SID, extra=u), target=(DX, DY - DR + 30))
    if u > 0.5:
        put(img, [("+4 min", "gold")], 540, 603, 48, DMS, shadow=0.5, maxw=400)
    put(img, [("= 24 hours", "gold")], 540, DY + DR + 90, 78, a=seq(lt, dur * 0.55, 0.3))

def sc_end(img, ln, lt, dur, t):
    orrery(img, t, PSI_HOOK + 0.03 * t, spin(t), speed=1.4)
    img *= 0.38
    click = ln["scene"].get("click_at", 0.45); u = ease(seq(lt, click, 0.35)); on = lt >= click + 0.2
    cx, cy = 540, 960
    over(img, cx - ENW // 2, cy - ENH // 2, ENC, ENA)
    x0, x1 = cx - 250, cx + 250
    paint(img, (6, 8, 16), lambda m: cv2.rectangle(m, tuple(P((x0 - 10, cy + 100))), tuple(P((x1 + 10, cy + 128))), 255, -1, cv2.LINE_AA, 4), 0.9)
    for k in range(int((x1 - x0) / 18) + 1):
        xx = x0 + k * 18
        paint(img, (190, 140, 60), lambda m, xx=xx: cv2.line(m, tuple(P((xx, cy + 102))), tuple(P((xx, cy + 112))), 255, 6, cv2.LINE_AA, 4))
    fc = RED if not on else (120, 90, 80)
    put(img, [("FAKE", "red" if not on else "ivory")], cx - 200, cy - 95, 92, a=1.0 if not on else 0.35)
    put(img, [("TRUE", "gold" if on else "ivory")], cx + 200, cy - 95, 92, a=1.0 if on else 0.35)
    kx = x0 + 30 + (x1 - x0 - 60) * u
    KNOB.draw(img, kx, cy + 58, -u * 300)
    if on:
        g = seq(lt, click + 0.2, 0.3)
        img[cy - 260:cy + 260, 300:1080] += (GLOWE[..., None] * np.array((255, 190, 90), np.float32) * 0.35 * g)
    put(img, [("Sounds fake?", "ivory")], 540, 470, 124)
    put(img, [("It's true.", "gold")], 540, 640, int(140 * (0.7 + 0.3 * back(seq(lt, click + 0.15, 0.3))) ), a=seq(lt, click + 0.1, 0.15))
    put(img, [("Follow for more", "ivory")], 540, 1290, 76, a=seq(lt, click + 0.5, 0.3))
_g2y, _g2x = np.mgrid[-260:260, -480:300].astype(np.float32)
GLOWE = np.exp(-((_g2x - 0 + 20) ** 2 / 200 ** 2 + _g2y ** 2 / 140 ** 2)).astype(np.float32)

PLW, PLH = 900, 600; PLC, PLA = make_plaque(PLW, PLH, 44, 18, 2)
CTW, CTH = 420, 96; CTC, CTA = make_plaque(CTW, CTH, 22, 8, 3)
ENW, ENH = 860, 420; ENC, ENA = make_plaque(ENW, ENH, 40, 18, 4)
KNOB = Gear(62, 12, 0)
CPW, CPH = 1000, 156; CPC, CPA = make_plaque(CPW, CPH, 30, 12, 5)

SCENES = {"hook": sc_hook, "tease": sc_tease, "stars": sc_stars, "move": sc_move, "degree": sc_degree,
          "catch": sc_catch, "payoff": sc_payoff, "end": sc_end}

# ---------------- narration + music ----------------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32); tt = np.arange(n) / SR
E4 = 329.63
def nt(semi): return E4 * 2 ** (semi / 12)
_BC = {}
def bell(semi, dur=1.4):
    if semi not in _BC:
        x = np.arange(int(dur * SR)) / SR; f = nt(semi)
        s = (np.sin(2 * np.pi * f * x) * np.exp(-x * 3.0) + 0.45 * np.sin(2 * np.pi * f * 2.76 * x) * np.exp(-x * 6)
             + 0.2 * np.sin(2 * np.pi * f * 5.4 * x) * np.exp(-x * 11))
        _BC[semi] = (s * np.clip(x / 0.002, 0, 1)).astype(np.float32)
    return _BC[semi]
music += (0.06 * np.sin(2 * np.pi * nt(-24) * tt) + 0.04 * np.sin(2 * np.pi * nt(-17) * tt)) * (0.8 + 0.2 * np.sin(2 * np.pi * 0.2 * tt))
BEAT = 60 / 100
MEL = [12, 16, 19, 21, 19, 16, 14, 12, 9, 12, 14, 16, 19, 16, 14, 7]
def click(at, f, g):
    x = np.arange(int(0.06 * SR)) / SR
    s = np.sin(2 * np.pi * f * x) * np.exp(-x * 160) + np.random.default_rng(int(at * 999)).normal(0, 1, len(x)) * np.exp(-x * 300) * 0.4
    place(music, at, s.astype(np.float32), g)
k = 0
while k * BEAT / 2 < total:
    t0 = k * BEAT / 2
    click(t0, 3200 if k % 2 == 0 else 2300, 0.10)
    if k % 2 == 0:
        j = k // 2
        if j % 2 == 0 or j % 8 == 7: place(music, t0, bell(MEL[(j // 1) % 16]), 0.09)
        if j % 8 == 0: place(music, t0, bell(MEL[(j // 8) % 4 * 3 % 16] - 12, 2.2), 0.08)
    k += 1
def ratchet(at, g=0.14):
    for q in range(6): click(at + q * 0.028, 1800 + q * 120, g)
hook_hit(music, 0.35)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]
    if i > 0:
        whoosh(music, s0 - 0.08, 0.12, 0.38); ratchet(s0 - 0.12)
    if ln["scene"]["type"] == "end":
        c = s0 + ln["scene"].get("click_at", 0.45)
        ratchet(c, 0.2)
        for j, sm in enumerate((12, 16, 19, 24)): place(music, c + 0.12 + j * 0.08, bell(sm), 0.15)
write_audio(voice, music, work + "_audio.wav", music_gain=0.5, duck=0.45)

# ---------------- compositing ----------------
groups = caption_groups(words, 3)
CAP_Y = 1622
def caption(img, t):
    over(img, 40, CAP_Y - CPH // 2, CPC, CPA)
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return img
    ws = [words[i][0] for i in g]; size = 76
    while sum(F(DMS, size).getlength(w) for w in ws) + 24 * (len(ws) - 1) > 900 and size > 48: size -= 4
    f = F(DMS, size); wl = [f.getlength(w) for w in ws]
    x = (W - sum(wl) - 24 * (len(ws) - 1)) / 2
    for i, w, ww in zip(g, ws, wl):
        act = words[i][1] <= t < words[i][2]
        put(img, [(w, "gold" if act else "ivory")], x + ww / 2, CAP_Y - 4, size, shadow=0.5, maxw=2000)
        if act:
            paint(img, GOLD, lambda m: cv2.line(m, tuple(P((x, CAP_Y + size * 0.42))), tuple(P((x + ww, CAP_Y + size * 0.42))), 255, 4, cv2.LINE_AA, 4))
        x += ww + 24
    return img

def scene_img(t, i):
    ln = spec["lines"][i]
    lt = max(0.0, t - ln["_s"]) if i else t; dur = ln["_se"] - ln["_s"]
    img = BG.copy()
    SCENES[ln["scene"]["type"]](img, ln, lt, dur, t)
    return img

IRIS = 0.34
def frame(t, fi):
    lines = spec["lines"]; ln = active_line(spec, t) or lines[0]; i = lines.index(ln)
    img = scene_img(t, i)
    if i > 0:
        ph = (t - (ln["_s"] - 0.12)) / IRIS
        if ph < 1:
            old = scene_img(ln["_s"] - 0.12, i - 1)
            r = 1250 * ease(ph)
            yy = np.arange(H, dtype=np.float32)[:, None]; xx = np.arange(W, dtype=np.float32)[None, :]
            d = np.hypot(xx - SX, yy - SY)
            m = np.clip(r - d, 0, 1)[..., None]
            img = old * (1 - m) + img * m
            if r > 8:
                paint(img, (0, 0, 0), lambda mm: cv2.circle(mm, tuple(P((SX, SY))), int(r * 16), 255, 30, cv2.LINE_AA, 4), 0.5, blur=8)
                paint(img, (120, 80, 28), lambda mm: cv2.circle(mm, tuple(P((SX, SY))), int(r * 16), 255, 20, cv2.LINE_AA, 4))
                paint(img, (232, 186, 96), lambda mm: cv2.circle(mm, tuple(P((SX, SY))), int((r - 3) * 16), 255, 10, cv2.LINE_AA, 4))
                paint(img, (255, 240, 200), lambda mm: cv2.circle(mm, tuple(P((SX, SY))), int((r - 5) * 16), 255, 2, cv2.LINE_AA, 4))
    if t > total - 0.45:
        a = ease((t - (total - 0.45)) / 0.45)
        img = img * (1 - a) + scene_img(0.0, 0) * a
    img = caption(img, t)
    y = 1850; pw = (W - 120) * t / total
    paint(img, (60, 44, 20), lambda m: cv2.line(m, tuple(P((60, y))), tuple(P((W - 60, y))), 255, 8, cv2.LINE_AA, 4))
    if pw > 1:
        paint(img, GOLD, lambda m: cv2.line(m, tuple(P((60, y))), tuple(P((60 + pw, y))), 255, 8, cv2.LINE_AA, 4))
        paint(img, IVORY, lambda m: cv2.circle(m, tuple(P((60 + pw, y))), 11 * 16, 255, -1, cv2.LINE_AA, 4))
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=22); print(f"done {total:.1f}s")
