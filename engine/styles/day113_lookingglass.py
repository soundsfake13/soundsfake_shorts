"""Day 113 — LOOKING-GLASS REEF style (a cleaner fish passes the mirror test).
The frame itself is a mirror experiment (unlike day 41's dew macro, day 64's tidepool mosaic, day 69's salt-reef
watercolour and day 99's frosted glass):
- a sunlit shallow reef: aqua -> deep-teal water gradient, live CAUSTIC light net (sum-of-sines, computed per frame
  at quarter res), swaying god-ray beams, rising bubbles, pale sand floor, flat coral silhouettes (coral pink, plum,
  sunny yellow);
- a full-height silvered MIRROR PANE covers the right half: whatever lives on the left half (fish, coral, rulers,
  callouts, sand puffs) is reflected into it live, cooled to silver, with drifting diagonal glass sheens, a bevelled
  chrome edge on the mirror line and a faint green glass edge; text written in the world reads backwards in it;
- the hero is a flat, original bluestreak-cleaner-wrasse sprite (blue back, pale belly, black stripe widening to the
  tail, wagging body) built from polygons;
- type: Fraunces Black (soft axis) headlines in white / sunny yellow / coral, each with a floor REFLECTION (flipped,
  fading copy under it); DM Mono labels on glass chips;
- scenes: split mirror hook (fish nose to nose with itself), fogged mirror with a finger-wiped "WAIT FOR IT", ruler
  "about a finger long", the brown throat mark with callouts, throat scraping with sand puffs, curtain-covered mirror
  + clear-mark control, two framed photos (stranger attacked, own face ignored), ending;
- cuts: GLASS SWEEP — a slanted chrome sheen band sweeps across and the next scene is revealed behind it, with a
  glass "ting";
- captions: deep-navy glass pill with a silver hairline, white Gabarito words, active word on a yellow chip;
  progress = thin silver track with an aqua->coral fill and a bubble tip;
- ending: a glass toggle whose knob is a round hand mirror; FAKE (shown backwards, as a reflection) -> TRUE, track
  floods aqua; the whole switch is reflected on the floor; last frames dissolve back into the hook.
Music: original D-major-pentatonic "reef" bed at 100 bpm (soft pad D–Bm–G–A, marimba-like plucks), bubble pops,
glass tings on cuts, scratchy sand scrapes, soft thumps for the attack.
Usage: python3 engine/styles/day113_lookingglass.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

AQUA_T = (64, 205, 214); AQUA_B = (6, 62, 104); NAVY = (10, 28, 58); WHITE = (255, 255, 255)
YELLOW = (255, 212, 64); CORAL = (255, 112, 100); PLUM = (150, 70, 140); SAND = (238, 220, 178); SAND_D = (214, 190, 140)
SILVER = (214, 224, 232); FISH_B = (64, 132, 228); FISH_L = (150, 205, 255); BELLY = (246, 246, 236); INK = (14, 16, 24)
BROWN = (126, 70, 34); GREEN = (60, 200, 120)
CAP_Y = 1620; MX = 540; PANE_Y0, PANE_Y1 = 600, 1470; SAND_Y = 1395

# ---------------- fonts / text ----------------
_FC = {}
def font(k, s):
    s = int(s); key = (k, s)
    if key not in _FC:
        if k == "fr":
            f = ImageFont.truetype(os.path.join(FONTS, "Fraunces-VF.ttf"), s); f.set_variation_by_axes([144, 900, 100, 0])
        elif k == "gb":
            f = ImageFont.truetype(os.path.join(FONTS, "Gabarito-VF.ttf"), s); f.set_variation_by_axes([800])
        elif k == "br":
            f = ImageFont.truetype(os.path.join(FONTS, "CaveatBrush-Regular.ttf"), s)
        else:
            f = ImageFont.truetype(os.path.join(FONTS, "DMMono-Medium.ttf"), s)
        _FC[key] = f
    return _FC[key]

def stamp(img, m, x0, y0, col, a=1.0):
    if a <= 0.003: return
    x0 = int(round(x0)); y0 = int(round(y0)); h, w = m.shape
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    mm = m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0][..., None] * a
    reg = img[Y0:Y1, X0:X1]
    reg[:] = reg * (1 - mm) + np.array(col, np.float32) * mm

_TX = {}
def tmask(s, k, size, anchor):
    key = (s, k, int(size), anchor)
    if key not in _TX:
        f = font(k, size); l, t_, r, b = f.getbbox(s, anchor=anchor)
        im = Image.new("L", (r - l + 8, b - t_ + 8), 0)
        ImageDraw.Draw(im).text((-l + 4, -t_ + 4), s, font=f, fill=255, anchor=anchor)
        _TX[key] = (np.asarray(im, np.float32) / 255, l - 4, t_ - 4)
    return _TX[key]
def fit(s, k, size, maxw):
    while maxw and font(k, size).getlength(s) > maxw and size > 20: size -= 2
    return size
def text(img, s, k, size, x, y, col, a=1.0, anchor="mm", maxw=None, flip=False):
    size = fit(s, k, size, maxw); m, ox, oy = tmask(s, k, size, anchor)
    if flip:
        m = m[:, ::-1]; ox = -(ox + m.shape[1])
    stamp(img, m, x + ox, y + oy, col, a)
    return font(k, size).getlength(s)

_DS = {}
def head(img, s, size, y, col, a=1.0, maxw=1000, refl=True):
    """Fraunces headline with a soft navy shadow and a flipped, fading floor reflection."""
    size = fit(s, "fr", size, maxw); m, ox, oy = tmask(s, "fr", size, "mm")
    key = (s, size)
    if key not in _DS:
        p = 24; sh = np.zeros((m.shape[0] + 2 * p, m.shape[1] + 2 * p), np.float32); sh[p:-p, p:-p] = m
        sh = cv2.GaussianBlur(sh, (0, 0), 9)
        fl = m[::-1].copy(); g = np.linspace(0.5, 0.0, fl.shape[0], dtype=np.float32) ** 1.4; fl *= g[:, None]
        _DS[key] = (sh, p, fl)
    sh, p, fl = _DS[key]
    stamp(img, sh, 540 + ox - p, y + oy - p + 8, NAVY, 0.55 * a)
    if refl: stamp(img, fl, 540 + ox, y + oy + m.shape[0] - 18, col, 0.55 * a)
    stamp(img, m, 540 + ox, y + oy, col, a)

def seq(lt, a, d): return float(np.clip((lt - a) / max(d, 1e-6), 0, 1))
def headin(img, s, size, y, lt, at, col, maxw=1000, refl=True):
    u = 1.0 if at < 0 else seq(lt, at, 0.3)
    if u <= 0: return
    head(img, s, size, y + (1 - eout(u)) * 40, col, a=u, maxw=maxw, refl=refl)

# ---------------- shapes ----------------
_RR = {}
def rr_mask(w, h, r):
    w, h, r = int(w), int(h), int(max(1, min(r, w // 2, h // 2)))
    key = (w, h, r)
    if key not in _RR:
        S = 3; im = Image.new("L", (w * S, h * S), 0)
        ImageDraw.Draw(im).rounded_rectangle([0, 0, w * S - 1, h * S - 1], radius=r * S, fill=255)
        _RR[key] = np.asarray(im.resize((w, h), Image.LANCZOS), np.float32) / 255
    return _RR[key]
def rrect(img, x0, y0, x1, y1, r, col, a=1.0):
    stamp(img, rr_mask(x1 - x0, y1 - y0, r), x0, y0, col, a)
_RG = {}
def rring(img, x0, y0, x1, y1, r, bw, col, a=1.0):
    w, h = int(x1 - x0), int(y1 - y0); key = (w, h, int(r), bw)
    if key not in _RG:
        m = rr_mask(w, h, r).copy(); m[bw:h - bw, bw:w - bw] -= rr_mask(w - 2 * bw, h - 2 * bw, r - bw)
        _RG[key] = np.clip(m, 0, 1)
    stamp(img, _RG[key], x0, y0, col, a)
_SH = {}
def shadow(img, x0, y0, x1, y1, r, a=0.25, blur=16, dy=10):
    w, h = int(x1 - x0), int(y1 - y0); key = (w, h, int(r), blur)
    if key not in _SH:
        p = blur * 3; m = np.zeros((h + 2 * p, w + 2 * p), np.float32); m[p:p + h, p:p + w] = rr_mask(w, h, r)
        _SH[key] = (cv2.GaussianBlur(m, (0, 0), blur), p)
    m, p = _SH[key]; stamp(img, m, x0 - p, y0 - p + dy, NAVY, a)

def poly(img, pts, col, a=1.0):
    P = np.asarray(pts, np.float32)
    x0 = int(max(0, P[:, 0].min() - 2)); y0 = int(max(0, P[:, 1].min() - 2))
    x1 = int(min(W, P[:, 0].max() + 3)); y1 = int(min(H, P[:, 1].max() + 3))
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], 255, cv2.LINE_AA, 2)
    stamp(img, m.astype(np.float32) / 255, x0, y0, col, a)
def line(img, pts, col, w, a=1.0):
    P = np.asarray(pts, np.float32)
    x0 = int(max(0, P[:, 0].min() - w - 2)); y0 = int(max(0, P[:, 1].min() - w - 2))
    x1 = int(min(W, P[:, 0].max() + w + 3)); y1 = int(min(H, P[:, 1].max() + w + 3))
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.polylines(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], False, 255, max(1, int(round(w))), cv2.LINE_AA, 2)
    stamp(img, m.astype(np.float32) / 255, x0, y0, col, a)
def circle(img, x, y, r, col, a=1.0):
    th = np.linspace(0, 2 * np.pi, max(24, int(r * 1.5)), endpoint=False)
    poly(img, np.stack([x + r * np.cos(th), y + r * np.sin(th)], 1), col, a)
def ring(img, x, y, r, col, w, a=1.0, a0=0.0, a1=2 * np.pi, dash=False):
    if dash:
        n = max(8, int(r / 9))
        for k in range(n):
            b0 = a0 + (a1 - a0) * k / n; b1 = b0 + (a1 - a0) / n * 0.55
            th = np.linspace(b0, b1, 6); line(img, np.stack([x + r * np.cos(th), y + r * np.sin(th)], 1), col, w, a)
        return
    th = np.linspace(a0, a1, max(24, int(r * abs(a1 - a0) / 6)))
    line(img, np.stack([x + r * np.cos(th), y + r * np.sin(th)], 1), col, w, a)

def chip(img, s, x, y, bg, fg, size=30, a=1.0, k="mm", flip=False):
    tw = font(k, size).getlength(s); w = int(tw + size * 1.4); h = int(size * 1.9)
    rrect(img, int(x - w / 2), int(y - h / 2), int(x - w / 2) + w, int(y - h / 2) + h, h // 2, bg, a)
    text(img, s, k, size, x, y, fg, a, flip=flip)

# ---------------- reef world ----------------
_GR = {}
def grad(h, c0, c1):
    key = (h, c0, c1)
    if key not in _GR:
        u = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        _GR[key] = np.array(c0, np.float32) * (1 - u) + np.array(c1, np.float32) * u
    return _GR[key]
BG = np.broadcast_to(grad(H, AQUA_T, AQUA_B), (H, W, 3)).copy()
# god rays (static masks, swayed by shifting)
_rays = np.zeros((H, W), np.float32)
yy_, xx_ = np.mgrid[0:H, 0:W].astype(np.float32)
for cx_, wd_ in ((180, 70), (470, 110), (760, 60), (960, 90)):
    d_ = np.abs((xx_ - cx_) - (yy_ * 0.28))
    _rays += np.clip(1 - d_ / wd_, 0, 1) ** 2 * np.clip(1 - yy_ / 1500, 0, 1)
_rays = cv2.GaussianBlur(_rays, (0, 0), 18)
del yy_, xx_
# sand floor with ripples
_sand = np.zeros((H - SAND_Y, W, 3), np.float32)
sy_, sx_ = np.mgrid[0:H - SAND_Y, 0:W].astype(np.float32)
rip = 0.5 + 0.5 * np.sin(sx_ * 0.045 + 6 * np.sin(sy_ * 0.02) + sy_ * 0.08)
_sand[:] = np.array(SAND, np.float32) * (0.9 + 0.1 * rip[..., None])
_sand *= (0.82 + 0.18 * np.clip(sy_ / 80, 0, 1))[..., None]
_sand = _sand * 0.85 + np.array(SAND_D, np.float32) * 0.15
_sedge = (1 - 0.5 * np.clip(1 - sy_ / 6, 0, 1))[..., None]
_sand *= _sedge
del sy_, sx_

_QY, _QX = np.mgrid[0:H // 4, 0:W // 4].astype(np.float32) * 4
def caustics(t):
    a = np.sin(_QX * 0.021 + t * 1.3 + np.sin(_QY * 0.017 + t * 0.7) * 2.0)
    b = np.sin(_QY * 0.024 - t * 1.1 + np.sin(_QX * 0.019 - t * 0.9) * 2.0)
    c = np.sin((_QX + _QY) * 0.015 + t * 0.8)
    v = np.abs(a + b + c * 0.6)
    m = np.clip(1 - v / 0.55, 0, 1) ** 2
    return cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR)

def coral(img, t):
    # flat coral silhouettes on the left half (they reflect into the mirror)
    sw = 6 * math.sin(t * 1.3)
    for bx, hgt, col, ph in ((60, 300, PLUM, 0.0), (150, 220, CORAL, 1.2), (420, 170, YELLOW, 2.0), (300, 120, PLUM, 2.7)):
        base = SAND_Y + 12
        for k, (dx, ang) in enumerate(((-1, -0.35), (0, 0.0), (1, 0.35))):
            L = hgt * (0.8 if k != 1 else 1.0)
            tipx = bx + math.sin(ang) * L + sw * (0.6 + 0.4 * math.sin(ph + k)); tipy = base - math.cos(ang) * L
            pts = [(bx - 16 + dx * 10, base), (bx + dx * 8 + (tipx - bx) * 0.5 - 12, (base + tipy) / 2), (tipx - 10, tipy + 10),
                   (tipx, tipy - 6), (tipx + 10, tipy + 10), (bx + dx * 8 + (tipx - bx) * 0.5 + 12, (base + tipy) / 2), (bx + 16 + dx * 10, base)]
            poly(img, pts, col)
            circle(img, tipx, tipy, 15, col)
    # sea grass blades
    for k in range(7):
        x = 230 + k * 14; L = 90 + 30 * math.sin(k * 2.1)
        pts = [(x + 8 * math.sin(t * 2 + k + s_ * 2) * s_, SAND_Y + 10 - L * s_) for s_ in np.linspace(0, 1, 8)]
        line(img, pts, (40, 150, 110), 6)

def bubbles(img, t, x0=0, x1=W, n=16, seed=3):
    rb = np.random.default_rng(seed)
    for i in range(n):
        bx = rb.uniform(x0 + 20, x1 - 20); sp = rb.uniform(50, 140); ph = rb.uniform(0, 2000); r = rb.uniform(4, 11)
        by = H - ((t * sp + ph) % 2100)
        if 120 < by < SAND_Y:
            ring(img, bx + 8 * math.sin(t * 2 + ph), by, r, WHITE, 2.5, 0.5)
            circle(img, bx + 8 * math.sin(t * 2 + ph) - r * 0.35, by - r * 0.35, r * 0.22, WHITE, 0.6)

def world(t, cor=True):
    img = BG.copy()
    sway = 30 * math.sin(t * 0.5)
    M = np.float32([[1, 0, sway], [0, 1, 0]])
    rays = cv2.warpAffine(_rays, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
    img += rays[..., None] * 45
    cm = caustics(t)
    img[:SAND_Y] += cm[:SAND_Y, :, None] * np.array([40, 55, 55], np.float32) * np.linspace(1.0, 0.35, SAND_Y, dtype=np.float32)[:, None, None]
    img[SAND_Y:] = _sand + cm[SAND_Y:, :, None] * 60
    if cor: coral(img, t)
    bubbles(img, t, 0, MX, 8, 5)
    return img

# ---------------- mirror ----------------
_PH = PANE_Y1 - PANE_Y0
_sheen = np.zeros((_PH, W - MX), np.float32)
py_, px_ = np.mgrid[0:_PH, 0:W - MX].astype(np.float32)
def sheen_mask(t):
    d = (px_ + py_ * 0.55)
    off = (t * 90) % 900
    m = np.clip(1 - np.abs(d - off - 150) / 60, 0, 1) * 0.55 + np.clip(1 - np.abs(d - off - 270) / 18, 0, 1) * 0.45
    m += np.clip(1 - np.abs(d - off - 1050) / 60, 0, 1) * 0.55
    return m
_edge_shade = (0.94 + 0.06 * np.clip(px_ / 300, 0, 1))[..., None]
def mirror(img, t, fog=None, curtain=0.0):
    """Right half of the pane = horizontally flipped left half, silvered."""
    src = img[PANE_Y0:PANE_Y1, MX - (W - MX):MX][:, ::-1]
    m = src * np.array([0.86, 0.93, 1.0], np.float32) * _edge_shade + np.array([18, 22, 28], np.float32)
    m = m + sheen_mask(t)[..., None] * 70
    if fog is not None: m = m * (1 - fog[..., None] * 0.82) + np.array([226, 236, 240], np.float32) * fog[..., None] * 0.82
    img[PANE_Y0:PANE_Y1, MX:] = m
    if curtain > 0:
        cw = int((W - MX) * curtain)
        if cw > 2:
            xs = np.arange(cw, dtype=np.float32)
            fold = 0.78 + 0.22 * np.sin(xs * 0.11 + 1.5) ** 2
            col = np.array((92, 60, 120), np.float32) * fold[None, :, None]
            img[PANE_Y0:PANE_Y1, W - cw:W] = col
            img[PANE_Y0:PANE_Y1, W - cw:W - cw + 6] *= 0.6
            rrect(img, W - cw - 8, PANE_Y0 - 12, W, PANE_Y0 + 14, 6, (230, 190, 90))
    # frame: top / bottom silver rails + bevelled mirror line
    for y0 in (PANE_Y0 - 10, PANE_Y1 - 6):
        img[y0:y0 + 16, MX - 8:] = np.array(SILVER, np.float32) * np.linspace(1.08, 0.7, 16, dtype=np.float32)[:, None, None]
    bev = np.array([0.55, 0.8, 1.15, 1.25, 1.05, 0.85, 0.7, 0.62, 0.7, 0.9, 1.1, 0.9, 0.6, 0.45], np.float32)
    img[PANE_Y0 - 10:PANE_Y1 + 10, MX - 8:MX + 6] = np.array(SILVER, np.float32) * bev[None, :, None]
    img[PANE_Y0:PANE_Y1, MX + 6:MX + 9] = img[PANE_Y0:PANE_Y1, MX + 6:MX + 9] * 0.6 + np.array((120, 210, 180), np.float32) * 0.4

# ---------------- wrasse sprite ----------------
def fish(img, x, y, L, t, ang=0.0, face=1, mark=None, wag=1.0, tint=None, stripe_col=INK, alpha=1.0):
    """Original flat bluestreak-cleaner-wrasse. (x, y) = body centre; face=+1 looks right."""
    us = np.linspace(0, 1, 40)                         # 0 = tail end of body, 1 = snout
    hh = 0.135 * L * np.clip(np.sin(np.pi * (0.06 + 0.9 * us)) ** 0.75, 0.05, 1) * (1 - 0.25 * us ** 6)
    bx = (us - 0.5) * L
    wv = wag * 0.05 * L * (1 - us) ** 2 * np.sin(t * 9 - us * 3)
    c_ = np.cos(ang); s_ = np.sin(ang)
    def T(px, py):
        px = np.asarray(px, np.float32) * face; py = np.asarray(py, np.float32)
        return np.stack([x + px * c_ - py * s_ * face, y + px * s_ * face + py * c_], -1)
    top = T(bx, -hh + wv); bot = T(bx, hh + wv); mid = T(bx, wv * 1.0 + 0.01 * L)
    back_col = tint or FISH_B
    # tail fin
    tw = wv[0]; tx = bx[0]
    flick = 0.06 * L * math.sin(t * 9 + 0.4) * wag
    tail = T([tx + 0.02 * L, tx - 0.17 * L, tx - 0.13 * L, tx - 0.17 * L, tx + 0.02 * L],
             [tw - 0.05 * L, tw - 0.12 * L + flick, tw + flick, tw + 0.12 * L + flick, tw + 0.05 * L])
    poly(img, tail, stripe_col, alpha)
    poly(img, T([tx - 0.15 * L, tx - 0.12 * L, tx - 0.03 * L], [tw - 0.1 * L + flick, tw + flick, tw - 0.03 * L]), back_col, alpha)
    # dorsal / anal fins
    k0, k1 = 8, 33
    dor = np.concatenate([top[k0:k1], T(bx[k1:k0:-1], -hh[k1:k0:-1] - 0.035 * L + wv[k1:k0:-1])])
    poly(img, dor, stripe_col, alpha)
    an = np.concatenate([bot[6:20], T(bx[20:6:-1], hh[20:6:-1] + 0.03 * L + wv[20:6:-1])])
    poly(img, an, back_col, alpha * 0.9)
    # body halves
    poly(img, np.concatenate([top, mid[::-1]]), back_col, alpha)
    poly(img, np.concatenate([mid, bot[::-1]]), BELLY, alpha)
    poly(img, np.concatenate([top[10:], T(bx[39:9:-1], -hh[39:9:-1] * 0.55 + wv[39:9:-1])]), FISH_L, alpha * 0.5)
    # black stripe widening to the tail
    sw = 0.008 * L + 0.034 * L * (1 - us) ** 1.6
    st = T(bx, wv - sw + 0.005 * L); sb = T(bx, wv + sw + 0.005 * L)
    poly(img, np.concatenate([st, sb[::-1]]), stripe_col, alpha)
    # pectoral fin
    pf = 0.66; px0 = (pf - 0.5) * L; pw = wv[int(pf * 39)]
    flap = 0.5 + 0.5 * math.sin(t * 7)
    poly(img, T([px0, px0 - 0.12 * L, px0 - 0.1 * L], [pw + 0.03 * L, pw + 0.05 * L + 0.03 * L * flap, pw + 0.085 * L]), FISH_L, alpha * 0.85)
    # eye
    ex = 0.41 * L; ey = wv[-6] - 0.012 * L
    E = T([ex], [ey])[0]
    circle(img, E[0], E[1], 0.034 * L, WHITE, alpha); circle(img, E[0], E[1], 0.022 * L, INK, alpha)
    circle(img, E[0] - 0.008 * L, E[1] - 0.009 * L, 0.007 * L, WHITE, alpha)
    # mouth
    line(img, T([0.48 * L, 0.455 * L], [wv[-1] + 0.02 * L, wv[-1] + 0.03 * L]), INK, max(2, L * 0.008), alpha)
    pos = T([0.31 * L], [wv[-12] + 0.07 * L])[0]
    if mark == "brown": circle(img, pos[0], pos[1], 0.03 * L, BROWN, alpha)
    elif mark == "clear": ring(img, pos[0], pos[1], 0.032 * L, WHITE, 3, 0.8 * alpha)
    return pos

# ---------------- narration ----------------
LINES = spec["lines"]
voice, words, total = narrate(spec, lead=0.08)
def kw(ln, word, after=0):
    for i in range(ln["_w0"] + after, ln["_w1"]):
        if word.lower() in words[i][0].lower(): return words[i][1] - ln["_s"]
    return 0.0
def wt(ln, k): return words[min(ln["_w0"] + k, ln["_w1"] - 1)][1] - ln["_s"]
def dur(ln): return ln["_se"] - ln["_s"]
SC = {ln["scene"]["type"]: ln for ln in LINES}
def line_at(t):
    cur = LINES[0]
    for ln in LINES:
        if ln["_s"] <= t: cur = ln
    return cur

def labels(img, a=1.0):
    chip(img, "REAL FISH", 270, PANE_Y0 + 50, (8, 40, 70), WHITE, 26, a * 0.85)
    chip(img, "REFLECTION", 810, PANE_Y0 + 50, (235, 242, 248), NAVY, 26, a * 0.85)

# ---------------- scenes (each returns after drawing on the world; mirror applied inside) ----------------
def s_hook(img, lt, t, ln):
    bob = 10 * math.sin(t * 2.2)
    fish(img, 330 + 8 * math.sin(t * 1.4), 1050 + bob, 400, t, ang=0.03 * math.sin(t * 1.7))
    mirror(img, t)
    labels(img)
    headin(img, "THIS FISH", 150, 215, lt, -1, YELLOW)
    headin(img, "RECOGNIZED ITSELF", 108, 375, lt, -1, WHITE)
    headin(img, "IN A MIRROR.", 108, 495, lt, -1, WHITE, refl=False)

_FOG = {}
def fog_mask(lt, t_write):
    base = np.full((_PH, W - MX), 1.0, np.float32)
    n = np.random.default_rng(4).random((_PH // 8 + 1, (W - MX) // 8 + 1)).astype(np.float32)
    n = cv2.resize(cv2.GaussianBlur(n, (0, 0), 2), (W - MX, _PH))[:_PH, :W - MX]
    base *= 0.75 + 0.25 * n
    # finger-wiped words, revealed left->right
    for i, (s, y) in enumerate((("WAIT", 300), ("FOR IT", 460))):
        u = seq(lt, t_write + i * 0.45, 0.5)
        if u <= 0: continue
        key = s
        if key not in _FOG:
            m, ox, oy = tmask(s, "br", fit(s, "br", 170, 440), "mm"); _FOG[key] = (cv2.GaussianBlur(m, (0, 0), 1.6), ox, oy)
        m, ox, oy = _FOG[key]; h, w = m.shape
        x0 = int(270 + ox); y0 = int(y + oy)
        rv = np.clip((np.arange(w) - u * w * 1.1) / -30 + 0, 0, 1)[None, :]
        reg = base[y0:y0 + h, x0:x0 + w]; mm = m[:reg.shape[0], :reg.shape[1]] * rv[:, :reg.shape[1]]
        reg[:] = reg * (1 - mm * 0.95)
        # drips under the wiped strokes
        if u >= 1:
            dl = min(1, (lt - t_write - i * 0.45 - 0.5) / 1.5)
            for dx in (0.18, 0.47, 0.81):
                xx = int(x0 + dx * w); y1 = int(y0 + h * 0.85); y2 = int(y1 + 70 * dl)
                base[y1:y2, xx - 3:xx + 3] *= 0.15
    return base

def s_tease(img, lt, t, ln):
    fish(img, 300 + 12 * math.sin(t * 1.4), 1080 + 10 * math.sin(t * 2.2), 340, t, ang=-0.05)
    fg = fog_mask(lt, 0.15)
    mirror(img, t, fog=fg)
    headin(img, "WHAT IT DID NEXT", 104, 300, lt, -1, WHITE, refl=False)
    headin(img, "IS EVEN WEIRDER", 104, 430, lt, 0.35, CORAL)

def ruler(img, x0, x1, y, lt, at):
    u = ease(seq(lt, at, 0.5))
    if u <= 0: return
    xe = x0 + (x1 - x0) * u
    rrect(img, x0 - 6, y - 26, int(xe + 6), y + 26, 8, (250, 240, 200))
    rring(img, x0 - 6, y - 26, int(xe + 6), y + 26, 8, 3, NAVY)
    for k in range(int((xe - x0) / 22) + 1):
        xx = x0 + k * 22; line(img, [(xx, y - 26), (xx, y - (6 if k % 5 else -6))], NAVY, 3)

def s_meet(img, lt, t, ln):
    sx = 330 - 260 * (1 - eout(seq(lt, 0, 0.8)))
    fish(img, sx, 1010 + 8 * math.sin(t * 2.4), 420, t, wag=1.3)
    ruler(img, 120, 540, 1170, lt, 0.5)
    if seq(lt, 0.9, 0.3) > 0:
        chip(img, "ABOUT A FINGER LONG", 300, 1245, (8, 40, 70), WHITE, 26, seq(lt, 0.9, 0.3))
    mirror(img, t)
    labels(img)
    headin(img, "BLUESTREAK", 128, 265, lt, -1, YELLOW)
    headin(img, "CLEANER WRASSE", 110, 410, lt, 0.2, WHITE)

def s_mark(img, lt, t, ln):
    pos = fish(img, 250, 1030 + 6 * math.sin(t * 2.0), 560, t, mark="brown", wag=0.6)
    mirror(img, t)
    # callout on the reflection's throat (mirror image position)
    rx = 2 * MX - pos[0]; ry = pos[1]
    u = seq(lt, kw(ln, "throat") - 0.2, 0.4)
    if u > 0:
        r = 46 + 6 * math.sin(t * 6)
        ring(img, rx, ry, r * (0.6 + 0.4 * eout(u)), YELLOW, 6, u, dash=True)
        line(img, [(rx + 30, ry + 40), (rx + 90, ry + 180)], YELLOW, 5, u)
        chip(img, "BROWN MARK", min(900, rx + 120), ry + 220, YELLOW, NAVY, 30, u)
    v = seq(lt, kw(ln, "only") - 0.2, 0.4)
    if v > 0:
        ring(img, pos[0], pos[1], 46, WHITE, 4, 0.6 * v, dash=True)
        chip(img, "CAN'T SEE IT", 250, 1290, (8, 40, 70), WHITE, 28, v)
        chip(img, "SEES IT HERE", 810, 1290, (235, 242, 248), NAVY, 28, v)
    headin(img, "A BROWN MARK", 120, 280, lt, -1, WHITE)
    headin(img, "ON ITS THROAT", 120, 420, lt, 0.25, YELLOW)

_PUFF = np.random.default_rng(9).random((40, 4))
def s_scrape(img, lt, t, ln):
    tilt = seq(lt, kw(ln, "scraped") - 0.6, 0.5)
    ang = 0.55 * ease(tilt)
    rub = math.sin(t * 9) * 46 * ease(tilt)
    fx = 290 + rub; fy = 1090 + 160 * ease(tilt)
    # sand puffs where the throat touches
    if tilt > 0.6:
        for k in range(18):
            r_ = _PUFF[k]; age = (t * 1.4 + r_[0]) % 1
            px = 420 + (r_[1] - 0.5) * 140 + age * 60 * (r_[2] - 0.5)
            py = SAND_Y - 10 - age * 110 * (0.5 + r_[3])
            circle(img, px, py, 10 + 22 * age, SAND, 0.55 * (1 - age))
    fish(img, fx, fy, 380, t, ang=ang, mark="brown" if lt < dur(ln) - 0.9 else None, wag=1.5)
    mirror(img, t)
    labels(img, 1 - tilt)
    headin(img, "THEN IT SCRAPED", 110, 280, lt, -1, WHITE)
    headin(img, "IT OFF!", 150, 425, lt, 0.3, CORAL)

def no_chip(img, s, y, u):
    if u <= 0: return
    chip(img, s + "      ", 540, y, WHITE, NAVY, 34, u, k="gb")
    tw = font("gb", 34).getlength(s + "      ")
    cx = 540 + tw / 2 - 18; r = 22
    circle(img, cx, y, r, CORAL, u)
    line(img, [(cx - 9, y - 9), (cx + 9, y + 9)], WHITE, 5, u); line(img, [(cx - 9, y + 9), (cx + 9, y - 9)], WHITE, 5, u)

def s_control(img, lt, t, ln):
    tc = kw(ln, "or"); tn = kw(ln, "bother")
    fish(img, 300 + 10 * math.sin(t * 1.3), 1060 + 8 * math.sin(t * 2), 380, t, mark="clear" if lt < tc else None)
    mirror(img, t, curtain=ease(seq(lt, tc + 0.1, 0.6)))
    no_chip(img, "CLEAR MARK", 760, seq(lt, 0.2, 0.3))
    no_chip(img, "NO MIRROR", 1330, seq(lt, tc + 0.3, 0.3))
    headin(img, "NO SCRAPING.", 124, 280, lt, -1, WHITE)
    headin(img, "NOT BOTHERED.", 100, 420, lt, max(0.2, tn - 0.4), YELLOW)

def photo(img, x0, y0, w, h, t, stranger, a=1.0, shake=0.0):
    x0 = int(x0 + shake)
    shadow(img, x0, y0, x0 + w, y0 + h, 10, a=0.35, blur=12)
    rrect(img, x0, y0, x0 + w, y0 + h, 10, SILVER, a)
    rring(img, x0, y0, x0 + w, y0 + h, 10, 4, (150, 160, 175), a)
    ix0, iy0, ix1, iy1 = x0 + 22, y0 + 22, x0 + w - 22, y0 + h - 70
    tmp = img.copy()
    tmp[iy0:iy1, ix0:ix1] = grad(iy1 - iy0, (90, 200, 220), (20, 90, 130))
    # portrait close-up: mostly the head fills the window
    if stranger:
        fish(tmp, (ix0 + ix1) / 2 + 0.28 * 460, (iy0 + iy1) / 2 + 10, 460, 0.0, face=-1, wag=0, tint=(60, 160, 150), stripe_col=(30, 30, 40))
    else:
        fish(tmp, (ix0 + ix1) / 2 - 0.28 * 460, (iy0 + iy1) / 2 + 10, 460, 0.0, face=1, wag=0)
    img[iy0:iy1, ix0:ix1] = tmp[iy0:iy1, ix0:ix1]
    rring(img, ix0 - 3, iy0 - 3, ix1 + 3, iy1 + 3, 4, 3, (150, 160, 175), a)
    text(img, "STRANGER" if stranger else "ITS OWN FACE", "gb", 34, x0 + w / 2, y0 + h - 36, NAVY, a)

def s_photos(img, lt, t, ln):
    ta = kw(ln, "attacked"); tn = kw(ln, "not")
    # the photos clip the fish drawn inside them: draw onto a copy and paste only the photo windows
    lunge = max(0.0, math.sin((lt - ta) * 7)) if lt > ta else 0.0
    shk = 10 * math.sin(t * 40) * (lunge > 0.7)
    photo(img, 70, 640, 440, 420, t, True, shake=shk)
    photo(img, 570, 640, 440, 420, t, False)
    # the live fish below, lunging at the stranger
    fx = 520 - 160 * lunge; fy = 1240 - 70 * lunge
    fish(img, fx, fy, 300, t, face=-1 if lt < tn + 0.2 else 1, ang=0.35 * lunge, wag=1.4)
    if lt > ta:
        u = seq(lt, ta, 0.25)
        # jagged burst
        cx, cy = 300, 1150; n = 12
        th = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
        rr = np.where(np.arange(2 * n) % 2 == 0, 120, 70) * (0.7 + 0.3 * eout(u))
        poly(img, np.stack([cx + rr * np.cos(th + 0.2), cy + rr * np.sin(th + 0.2)], 1), CORAL, u)
        text(img, "ATTACK!", "gb", 42, cx, cy, WHITE, u)
    if lt > tn:
        v = seq(lt, tn, 0.3); cx, cy = 790, 1150
        circle(img, cx, cy, 64 * (0.7 + 0.3 * eout(v)), GREEN, v)
        line(img, [(cx - 28, cy + 2), (cx - 8, cy + 24), (cx + 30, cy - 22)], WHITE, 10, v)
        chip(img, "LEFT ALONE", cx, cy + 115, WHITE, NAVY, 28, v, k="gb")
    headin(img, "IT KNOWS", 140, 260, lt, -1, YELLOW)
    headin(img, "ITS OWN FACE", 124, 405, lt, 0.25, WHITE)

def s_end(img, lt, t, ln):
    t_it = wt(ln, 2) - 0.1; u = ease(seq(lt, t_it, 0.55))
    headin(img, "SOUNDS FAKE?", 128, 300, lt, -1, WHITE)
    x0, x1, y0, y1 = 250, 830, 700, 900
    def switch(dst, oy, a):
        shadow(dst, x0, y0 + oy, x1, y1 + oy, 100, a=0.3 * a)
        rrect(dst, x0, y0 + oy, x1, y1 + oy, 100, (210, 230, 238), a)
        kx = x0 + 100 + (x1 - x0 - 200) * u
        if u > 0.01:
            rrect(dst, x0 + 8, y0 + oy + 8, int(kx + 20), y1 + oy - 8, 92, (60, 200, 210), a * min(1, u * 3))
        rring(dst, x0, y0 + oy, x1, y1 + oy, 100, 5, NAVY, a)
        ky = (y0 + y1) / 2 + oy
        circle(dst, kx, ky, 86, (150, 120, 70), a); circle(dst, kx, ky, 74, SILVER, a)
        th = np.linspace(0, 2 * np.pi, 40)
        poly(dst, np.stack([kx - 20 + 34 * np.cos(th) * 0.5, ky - 26 + 22 * np.sin(th) * 0.5], 1), WHITE, 0.7 * a)
        line(dst, [(kx + 10, ky + 40), (kx + 44, ky + 6)], WHITE, 5, 0.5 * a)
        text(dst, "FAKE", "fr", 80, 380, y1 + oy + 70, (200, 215, 225), a=(1 - 0.6 * u) * a, flip=True)
        text(dst, "TRUE", "fr", 80, 700, y1 + oy + 70, YELLOW if u > 0.5 else (170, 200, 215), a=a)
    switch(img, 0, 1.0)
    # floor reflection of the switch
    band = img[y0 - 6:y1 + 6][::-1].copy()
    hgt = band.shape[0]; ry0 = y1 + 130
    fade = np.linspace(0.35, 0.0, hgt, dtype=np.float32)[:, None, None]
    img[ry0:ry0 + hgt] = img[ry0:ry0 + hgt] * (1 - fade) + band * fade
    headin(img, "IT'S TRUE.", 128, 1300, lt, t_it + 0.3, YELLOW, refl=False)
    chip(img, "FOLLOW FOR MORE", 540, 1440, NAVY, WHITE, 36, a=seq(lt, wt(ln, 4) - 0.15, 0.25), k="gb")

SCN = {"hook": s_hook, "tease": s_tease, "meet": s_meet, "mark": s_mark, "scrape": s_scrape,
       "control": s_control, "photos": s_photos, "end": s_end}

# ---------------- music ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(113)
BPM = 100; BT = 60 / BPM
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def marimba(at, m_, g=0.02, dur_=0.7):
    x = np.arange(int(dur_ * SR)) / SR; f = mf(m_)
    s = (np.sin(2 * np.pi * f * x) + 0.25 * np.sin(2 * np.pi * f * 3.9 * x) * np.exp(-x * 30)) * np.exp(-x * 6)
    place(music, at, (s * np.minimum(1, x * 900)).astype(np.float32), g)
def pad(at, notes, d, g=0.011):
    x = np.arange(int(d * SR)) / SR; env = np.minimum(1, x / 0.9) * np.minimum(1, (d - x) / 0.9); s = np.zeros_like(x)
    for m_ in notes:
        f = mf(m_)
        for dt in (-0.2, 0.2): s += np.sin(2 * np.pi * f * (1 + dt / 100) * x)
    place(music, at, (s * env).astype(np.float32), g)
def ting(at, g=0.03):
    x = np.arange(int(1.2 * SR)) / SR
    s = sum(np.sin(2 * np.pi * 2093 * r * x) * np.exp(-x * (3 + 2 * i)) / (1 + i) for i, r in enumerate((1, 2.76, 5.4)))
    place(music, at, s.astype(np.float32), g)
def pop(at, g=0.02, f0=500):
    x = np.arange(int(0.08 * SR)) / SR; f = f0 + 900 * x / 0.08
    place(music, at, (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * x / 0.08)).astype(np.float32), g)
def scrape(at, d, g=0.03):
    m_ = int(d * SR); nz = rngm.normal(0, 1, m_); x = np.arange(m_) / SR
    env = (0.5 + 0.5 * np.sin(2 * np.pi * 4.3 * x)) ** 2 * np.minimum(1, x / 0.1) * np.minimum(1, (d - x) / 0.2)
    place(music, at, (nz * env).astype(np.float32), g)
def thump(at, g=0.12, f0=60):
    x = np.arange(int(0.3 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (f0 + 50 * np.exp(-x * 30)) * x) * np.exp(-x * 12)).astype(np.float32), g)
CH = [[50, 54, 57, 62], [47, 54, 59, 62], [43, 50, 55, 59], [45, 52, 57, 61]]   # D Bm G A
PENT = [62, 64, 66, 69, 71, 74, 76, 78]
k_ = 0
while k_ * BT < total + BT:
    tb_ = k_ * BT; bar = (k_ // 4) % 4
    if k_ % 4 == 0: pad(tb_, CH[bar], 4 * BT + 0.9); marimba(tb_, CH[bar][0] - 12, 0.03, 1.0)
    for e in range(2):
        idx = (k_ * 3 + e * 5 + bar) % len(PENT)
        if (k_ + e) % 3 != 2: marimba(tb_ + e * BT / 2, PENT[idx], 0.012 if e else 0.016)
    k_ += 1
hook_hit(music, 0.3); ting(0.02, 0.025)
for i, ln in enumerate(LINES):
    if i > 0: whoosh(music, ln["_s"], 0.1, 0.4); ting(ln["_s"] + 0.05, 0.022)
for k in range(int(total * 1.6)): pop(rngm.uniform(0, total - 0.3), 0.006, rngm.uniform(400, 900))
sc_ = SC["scrape"]; ts_ = sc_["_s"] + kw(sc_, "scraped") - 0.1
scrape(ts_, max(0.5, dur(sc_) - (ts_ - sc_["_s"]) - 0.3), 0.035)
ph_ = SC["photos"]; ta_ = ph_["_s"] + kw(ph_, "attacked")
for k in range(3): thump(ta_ + k * 0.9, 0.1)
en = SC["end"]; tg = en["_s"] + wt(en, 2) - 0.1
ting(tg, 0.04); marimba(tg + 0.3, 74, 0.035, 1.0); marimba(tg + 0.38, 78, 0.03, 1.0); marimba(tg + 0.46, 81, 0.03, 1.2)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.42)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 70
    def width(sz): return sum(font("gb", sz).getlength(w_) for w_ in ws) + 26 * (len(ws) - 1)
    while width(size) > 840 and size > 44: size -= 4
    tw = width(size); bw = int(tw + 90); bh = int(size * 1.75)
    x0 = int(540 - bw / 2); y0 = int(CAP_Y - bh / 2)
    shadow(img, x0, y0, x0 + bw, y0 + bh, bh // 2, a=0.35, blur=12, dy=6)
    rrect(img, x0, y0, x0 + bw, y0 + bh, bh // 2, (200, 214, 226))
    rrect(img, x0 + 3, y0 + 3, x0 + bw - 3, y0 + bh - 3, bh // 2 - 3, NAVY, 0.94)
    rrect(img, x0 + 18, y0 + 8, x0 + bw - 18, y0 + bh // 2 - 4, bh // 4, WHITE, 0.06)
    x = 540 - tw / 2
    for i, w_ in zip(g, ws):
        wl = font("gb", size).getlength(w_); act = words[i][1] <= t < words[i][2]
        if act: rrect(img, int(x - 12), int(CAP_Y - size * 0.62), int(x + wl + 12), int(CAP_Y + size * 0.62), 14, YELLOW)
        text(img, w_, "gb", size, x, CAP_Y + 2, NAVY if act else WHITE, anchor="lm")
        x += wl + 26

# ---------------- glass-sweep cut ----------------
TR = 0.45
_XX = np.arange(W, dtype=np.float32)[None, :]; _YY = np.arange(H, dtype=np.float32)[:, None]
def sweep(old, new, u):
    pos = -500 + (W + 1100) * ease(u)
    d = (_XX + _YY * 0.45) - pos            # < 0 -> new scene revealed
    m = np.clip(0.5 - d, 0, 1)[..., None]
    out = old * (1 - m) + new * m
    band = np.clip(1 - np.abs(d - 40) / 70, 0, 1) ** 1.5
    thin = np.clip(1 - np.abs(d - 130) / 10, 0, 1)
    out = out * (1 - band[..., None] * 0.75) + np.array([235, 245, 250], np.float32) * band[..., None] * 0.75
    out += thin[..., None] * 60
    return out

# ---------------- frame ----------------
def scene_img(ln, lt, t):
    img = world(t, cor=ln["scene"]["type"] != "end"); SCN[ln["scene"]["type"]](img, lt, t, ln); return img
def frame_img(t, fi):
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    img = scene_img(ln, lt, t)
    if i > 0 and lt < TR:
        prev = LINES[i - 1]
        old = scene_img(prev, prev["_se"] - prev["_s"] + lt, t)
        img = sweep(old, img, lt / TR)
    caption(img, t)
    pr = min(1.0, t / total); y0 = 1868
    rrect(img, 60, y0, 1020, y0 + 12, 6, (190, 210, 222))
    px = int(60 + 960 * pr)
    if px > 72:
        sub = img[y0:y0 + 12, 60:px]
        g = np.linspace(0, 1, px - 60, dtype=np.float32)[None, :, None]
        fillc = np.array((60, 205, 214), np.float32) * (1 - g) + np.array(CORAL, np.float32) * g
        mk = rr_mask(px - 60, 12, 6)[..., None]; sub[:] = sub * (1 - mk) + fillc * mk
    circle(img, px, y0 + 6, 14, WHITE); ring(img, px, y0 + 6, 14, NAVY, 3)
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
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
