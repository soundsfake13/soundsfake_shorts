"""Day 117 — COSMIC SPEAKEASY style (Sagittarius B2, the alcohol cloud).
An art-deco cocktail-bar menu where every glass is filled with live NEBULA GAS (unlike day 13's glowing space type,
day 20's storm-neon, day 71's sushi menu and day 114's neon tubes):
- background: deep aubergine velvet with a faint gold deco SUNBURST fan, twinkling star dust and a gold double-line
  menu border with stepped deco corners that frames every scene;
- the signature: glassware (coupe, highball, tumbler) whose liquid is a procedural nebula — domain-warped spectral
  noise (tileable FFT fields) coloured magenta -> teal with cream hot spots, slowly swirling, with rising
  ball-and-stick molecule "bubbles"; glass drawn as cream hairlines with a gold rim and a specular streak;
- full-frame spiral galaxy made of the same gas (polar arm function x noise), rotating, with a gold target ring;
- glossy 3D ball-and-stick ETHYL FORMATE model (shaded sphere sprites, gold bonds) built atom by atom, slowly turning;
- original glossy raspberry (shaded drupelet cluster + calyx) and an amber rum tumbler with ice;
- type: Limelight in GOLD FOIL (vertical foil gradient, moving sheen, soft drop shadow) for headlines, Josefin Sans
  Bold for menu lines and tags (gold hairline pills);
- cuts: the STIR — old scene is twisted away by a swirl warp, the new one unswirls into place, with a glass clink;
- captions: aubergine glass pill with gold hairline, cream Josefin words, active word on a gold chip;
  progress = thin gold line with a raspberry bead;
- ending: deco pill switch whose knob is a raspberry; magenta FAKE dims, gold TRUE lights; dissolves into the hook.
Music: original lounge-jazz bed at 96 bpm (electric-piano comping Dm9-G13-Cmaj9-A7, walking upright bass, brushes),
glass clinks on cuts, bubble pops, atom plinks, pour hiss, stamp thud.
Usage: python3 engine/styles/day117_speakeasy.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

AUB0 = (24, 11, 38); AUB1 = (7, 4, 16)
GOLD = (236, 196, 112); GOLD_D = (150, 98, 38); GOLD_L = (255, 240, 196)
CREAM = (250, 238, 214); MAG = (255, 66, 160); TEAL = (54, 222, 214); RASP = (214, 28, 78)
RED = (232, 44, 52); AMBER = (230, 140, 40); INK = (20, 10, 30); WHITE = (255, 255, 255)
CAP_Y = 1620

# ---------------- fonts / masks ----------------
_FC = {}
def font(k, s):
    s = int(s); key = (k, s)
    if key not in _FC:
        if k == "ll": f = ImageFont.truetype(os.path.join(FONTS, "Limelight-Regular.ttf"), s)
        elif k == "js":
            f = ImageFont.truetype(os.path.join(FONTS, "JosefinSans-VF.ttf"), s); f.set_variation_by_axes([700])
        else:
            f = ImageFont.truetype(os.path.join(FONTS, "JosefinSans-VF.ttf"), s); f.set_variation_by_axes([400])
        _FC[key] = f
    return _FC[key]

def stamp(img, m, x0, y0, col, a=1.0):
    if a <= 0.003 or m is None: return
    x0 = int(round(x0)); y0 = int(round(y0)); h, w = m.shape
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    mm = m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0][..., None] * a
    reg = img[Y0:Y1, X0:X1]
    if isinstance(col, np.ndarray) and col.ndim == 3:
        cc = col[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    else:
        cc = np.array(col, np.float32)
    reg[:] = reg * (1 - mm) + cc * mm

def add(img, m, x0, y0, col, a=1.0):
    if a <= 0.003 or m is None: return
    x0 = int(round(x0)); y0 = int(round(y0)); h, w = m.shape
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    mm = m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0][..., None]
    if isinstance(col, np.ndarray) and col.ndim == 3:
        img[Y0:Y1, X0:X1] += mm * col[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] * a
    else:
        img[Y0:Y1, X0:X1] += mm * np.array(col, np.float32) * a

_TX = {}
def tmask(s, k, size, anchor="mm"):
    key = (s, k, int(size), anchor)
    if key not in _TX:
        f = font(k, size); l, t_, r, b = f.getbbox(s, anchor=anchor)
        im = Image.new("L", (r - l + 40, b - t_ + 40), 0)
        ImageDraw.Draw(im).text((-l + 20, -t_ + 20), s, font=f, fill=255, anchor=anchor)
        _TX[key] = (np.asarray(im, np.float32) / 255, l - 20, t_ - 20)
    return _TX[key]
def fit(s, k, size, maxw):
    while maxw and font(k, size).getlength(s) > maxw and size > 20: size -= 2
    return size
def text(img, s, k, size, x, y, col, a=1.0, anchor="mm", maxw=None):
    size = fit(s, k, size, maxw); m, ox, oy = tmask(s, k, size, anchor)
    stamp(img, m, x + ox, y + oy, col, a)
    return font(k, size).getlength(s)
def mix(c, d, u): return tuple(c[i] * (1 - u) + d[i] * u for i in range(3))
def seq(lt, a, d): return float(np.clip((lt - a) / max(d, 1e-6), 0, 1))

class F:
    img = None; E = None; t = 0.0

# ---------------- gold foil type ----------------
_GT = {}
def gold_text(s, size, x, y, a=1.0, maxw=960, reveal=1.0, tint=None):
    """Limelight in gold foil: foil gradient + moving sheen + soft shadow. reveal = top-down pour wipe."""
    if a <= 0.003: return
    size = fit(s, "ll", size, maxw); key = (s, size, tint)
    if key not in _GT:
        m, ox, oy = tmask(s, "ll", size)
        h, w = m.shape; v = np.linspace(0, 1, h, dtype=np.float32)[:, None]
        c0 = np.array(GOLD_L if tint is None else mix(tint, WHITE, 0.55), np.float32)
        c1 = np.array(GOLD if tint is None else tint, np.float32)
        c2 = np.array(GOLD_D if tint is None else mix(tint, INK, 0.5), np.float32)
        lo = np.clip((v - 0.2) / 0.35, 0, 1)[..., None]; hi = np.clip((v - 0.58) / 0.42, 0, 1)[..., None]
        col = c0 * (1 - lo) + c1 * lo
        col = col * (1 - hi) + c2 * hi
        band = np.exp(-((v - 0.56) / 0.025) ** 2)[..., None] * 60
        col = np.broadcast_to(col + band, (h, w, 3)).copy()
        sh = cv2.GaussianBlur(m, (0, 0), size * 0.05)
        edge = np.clip(m - cv2.erode(m, np.ones((3, 3), np.uint8)), 0, 1)
        _GT[key] = (m, sh, edge, col, ox, oy)
    m, sh, edge, col, ox, oy = _GT[key]
    h, w = m.shape
    if reveal < 1:
        cut = int(h * reveal); mk = m.copy(); mk[cut:] = 0; shk = sh.copy(); shk[cut:] = 0
    else:
        mk, shk = m, sh
    X = x + ox; Y = y + oy
    stamp(F.img, shk, X + size * 0.04, Y + size * 0.07, (4, 2, 8), 0.85 * a)
    xs = np.arange(w, dtype=np.float32)[None, :]; ys = np.arange(h, dtype=np.float32)[:, None]
    pos = ((F.t * 420) % (w + h + 900)) - 300
    sheen = np.exp(-(((xs + ys * 0.6) - pos) / 60) ** 2)[..., None] * 90
    stamp(F.img, mk, X, Y, col + sheen, a)
    add(F.E, mk, X, Y, (GOLD if tint is None else tint), 0.10 * a / 255)

def headin(s, size, y, lt, at, a=1.0, maxw=960, tint=None, x=540):
    if at < 0: gold_text(s, size, x, y, a, maxw, tint=tint); return
    u = seq(lt, at, 0.32)
    if u <= 0: return
    gold_text(s, size, x, y - 30 * (1 - eout(u)), a * min(1, u * 2.5), maxw, reveal=eout(u), tint=tint)

# ---------------- shapes ----------------
def _bbox(P, pad):
    x0 = int(max(0, P[:, 0].min() - pad)); y0 = int(max(0, P[:, 1].min() - pad))
    x1 = int(min(W, P[:, 0].max() + pad + 1)); y1 = int(min(H, P[:, 1].max() + pad + 1))
    return x0, y0, x1, y1
def polym(pts, pad=2):
    P = np.asarray(pts, np.float32); x0, y0, x1, y1 = _bbox(P, pad)
    if x1 <= x0 or y1 <= y0: return None, 0, 0
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], 255, cv2.LINE_AA, 2)
    return m.astype(np.float32) / 255, x0, y0
def linem(pts, w, closed=False):
    P = np.asarray(pts, np.float32); x0, y0, x1, y1 = _bbox(P, w + 2)
    if x1 <= x0 or y1 <= y0: return None, 0, 0
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.polylines(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], closed, 255, max(1, int(round(w))), cv2.LINE_AA, 2)
    return m.astype(np.float32) / 255, x0, y0
def fill(pts, col, a=1.0):
    m, x0, y0 = polym(pts); stamp(F.img, m, x0, y0, col, a); return m, x0, y0
def line(pts, col, w=3, a=1.0, closed=False, glow=0.0):
    m, x0, y0 = linem(pts, w, closed); stamp(F.img, m, x0, y0, col, a)
    if glow: add(F.E, m, x0, y0, col, a * glow / 255)
def ell(x, y, rx, ry, a0=0.0, a1=2 * np.pi, n=64):
    th = np.linspace(a0, a1, n); return np.stack([x + rx * np.cos(th), y + ry * np.sin(th)], 1)

_RR = {}
def rr_mask(w, h, r):
    w, h, r = int(w), int(h), int(max(1, min(r, w // 2, h // 2)))
    key = (w, h, r)
    if key not in _RR:
        S = 3; im = Image.new("L", (w * S, h * S), 0)
        ImageDraw.Draw(im).rounded_rectangle([0, 0, w * S - 1, h * S - 1], radius=r * S, fill=255)
        _RR[key] = np.asarray(im.resize((w, h), Image.LANCZOS), np.float32) / 255
    return _RR[key]
def rr_pts(x0, y0, x1, y1, r, n=8):
    pts = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        for k in range(n + 1):
            th = math.radians(a0 + 90 * k / n); pts.append((cx + r * math.cos(th), cy + r * math.sin(th)))
    return pts
def tag(s, x, y, col=GOLD, size=32, a=1.0, txt=CREAM):
    if a <= 0.01: return
    tw = font("js", size).getlength(s); w = int(tw + size * 1.5); h = int(size * 1.85)
    x0, y0 = int(x - w / 2), int(y - h / 2)
    stamp(F.img, rr_mask(w, h, h // 2), x0, y0, (16, 8, 26), 0.9 * a)
    line(rr_pts(x0, y0, x0 + w, y0 + h, h // 2), col, 3, a, closed=True)
    text(F.img, s, "js", size, x, y + size * 0.08, txt, a)

# ---------------- background ----------------
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
u_ = (yy / H)[..., None]
BG = np.array(AUB0, np.float32) * (1 - u_) + np.array(AUB1, np.float32) * u_
ang = np.arctan2(yy - 1180, xx - 540); rad = np.hypot(xx - 540, yy - 1180)
fan = (np.cos(ang * 36) > 0.86).astype(np.float32) * np.clip(1 - rad / 1500, 0, 1) * (rad > 160)
BG += fan[..., None] * np.array([22, 14, 8], np.float32) * 0.55
vel = cv2.GaussianBlur(np.random.default_rng(117).random((H // 8, W // 8)).astype(np.float32), (0, 0), 2)
BG += cv2.resize(vel, (W, H))[..., None] * np.array([10, 4, 14], np.float32)
vig = 1 - 0.5 * np.clip(((xx - 540) / 760) ** 2 + ((yy - 960) / 1250) ** 2, 0, 1)
BG *= vig[..., None]
del yy, xx, u_, ang, rad, fan, vig
# deco border with stepped corners
def _border():
    im = np.zeros((H, W), np.float32)
    for ins, wdt in ((30, 3), (44, 2)):
        s = 46
        pts = [(ins + s, ins), (W - ins - s, ins), (W - ins - s, ins + s * 0.45), (W - ins - s * 0.45, ins + s * 0.45),
               (W - ins - s * 0.45, ins + s), (W - ins, ins + s), (W - ins, H - ins - s), (W - ins - s * 0.45, H - ins - s),
               (W - ins - s * 0.45, H - ins - s * 0.45), (W - ins - s, H - ins - s * 0.45), (W - ins - s, H - ins),
               (ins + s, H - ins), (ins + s, H - ins - s * 0.45), (ins + s * 0.45, H - ins - s * 0.45),
               (ins + s * 0.45, H - ins - s), (ins, H - ins - s), (ins, ins + s), (ins + s * 0.45, ins + s),
               (ins + s * 0.45, ins + s * 0.45), (ins + s, ins + s * 0.45)]
        m = np.zeros((H, W), np.uint8)
        cv2.polylines(m, [np.round(np.array(pts) * 4).astype(np.int32)], True, 255, wdt, cv2.LINE_AA, 2)
        im = np.maximum(im, m.astype(np.float32) / 255)
    return im
BORDER = _border()
BG = BG * (1 - BORDER[..., None] * 0.8) + BORDER[..., None] * np.array(GOLD, np.float32) * 0.8
_rs = np.random.default_rng(5)
STARS = [(_rs.uniform(60, W - 60), _rs.uniform(60, H - 60), _rs.uniform(0.6, 2.2), _rs.uniform(0, 6.28)) for _ in range(110)]
def stars(a=1.0):
    for x, y, r, ph in STARS:
        tw = 0.45 + 0.55 * max(0, math.sin(F.t * 1.6 + ph))
        cv2.circle(F.img, (int(x), int(y)), max(1, int(r)), tuple(float(c * tw * 0.8 * a) for c in CREAM), -1, cv2.LINE_AA)

# ---------------- nebula gas ----------------
def _spec_noise(n, beta, seed):
    rg = np.random.default_rng(seed)
    fx = np.fft.fftfreq(n)[:, None]; fy = np.fft.fftfreq(n)[None, :]
    f = np.sqrt(fx ** 2 + fy ** 2); f[0, 0] = 1
    amp = f ** (-beta); amp[0, 0] = 0
    ph = rg.uniform(0, 2 * np.pi, (n, n))
    z = np.real(np.fft.ifft2(amp * np.exp(1j * ph))).astype(np.float32)
    return (z - z.mean()) / z.std()
NA = _spec_noise(512, 1.55, 1); NB = _spec_noise(512, 2.0, 2); NC = _spec_noise(512, 2.2, 3)
NS = 512
def nebula(w, h, t, scale=1.0, seed=0.0, bright=1.0, hue=None):
    """Swirling gas at w x h (low res). Returns float RGB 0..255."""
    gy, gx = np.mgrid[0:h, 0:w].astype(np.float32)
    k = 512 / max(w, h) * 0.9 * scale
    u = gx * k + seed * 97 + t * 6.0; v = gy * k + seed * 53 - t * 3.0
    wb = cv2.remap(NB, u % NS, v % NS, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    wc = cv2.remap(NC, (u + 40 + t * 2) % NS, (v + 90) % NS, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    d = cv2.remap(NA, (u + wb * 38) % NS, (v + wc * 38) % NS, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    dens = np.clip(0.42 + d * 0.24, 0, 1) ** 1.6
    hmix = np.clip(0.5 + wc * 0.55, 0, 1)[..., None] if hue is None else hue
    base = np.array(MAG, np.float32) * (1 - hmix) + np.array(TEAL, np.float32) * hmix
    deep = np.array((40, 14, 70), np.float32)
    col = deep * 0.7 + base * (dens[..., None] * 1.25) + np.array(CREAM, np.float32) * (dens[..., None] ** 4) * 0.55
    return np.clip(col * bright, 0, 255)
def neb_sprinkle(img, a=1.0, seed=3, n=60):
    h, w = img.shape[:2]; rg = np.random.default_rng(seed)
    for _ in range(n):
        x, y = rg.uniform(0, w), rg.uniform(0, h); tw = 0.5 + 0.5 * math.sin(F.t * 2.5 + x)
        xi, yi = int(x), int(y)
        img[yi, xi] = np.minimum(255, img[yi, xi] + 160 * tw * a)

def gas_in(mask, x0, y0, seed=0.0, bright=1.0, level_y=None, scale=1.0, glow=0.35):
    """Fill a mask region with nebula gas (computed at 1/3 res)."""
    if mask is None: return
    h, w = mask.shape
    g = nebula(max(8, w // 3), max(8, h // 3), F.t, scale, seed, bright)
    neb_sprinkle(g, 1.0, int(seed * 10) + 3, max(10, w * h // 9000))
    g = cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)
    m = mask
    if level_y is not None:
        m = mask.copy(); cut = int(level_y - y0)
        if cut > 0: m[:min(h, cut)] = 0
    stamp(F.img, m, x0, y0, g, 1.0)
    add(F.E, m, x0, y0, g, glow / 255)

# ---------------- molecule bubbles ----------------
def mini_mol(x, y, s, a, rot):
    c, sn = math.cos(rot), math.sin(rot)
    pts = [(x + s * (dx * c - dy * sn), y + s * (dx * sn + dy * c)) for dx, dy in ((-1.1, 0.4), (0, -0.2), (1.1, 0.4))]
    line(pts, GOLD_L, max(2, s * 0.25), a * 0.8)
    for i, (px, py) in enumerate(pts):
        sphere(px, py, s * (0.5 if i == 1 else 0.38), CREAM if i == 1 else TEAL, a)
    add(F.E, rr_mask(int(s * 3), int(s * 3), int(s * 1.5)), x - s * 1.5, y - s * 1.5, TEAL, 0.25 * a / 255)

def bubbles(xc, ytop, ybot, halfw_fn, n=9, seed=1, speed=0.22, s=9):
    rg = np.random.default_rng(seed)
    for k in range(n):
        ph = rg.uniform(0, 1); sp = speed * rg.uniform(0.7, 1.3); xo = rg.uniform(-0.75, 0.75)
        age = (F.t * sp + ph) % 1
        y = ybot - (ybot - ytop) * age
        hw = halfw_fn(y)
        if hw <= s * 2: continue
        x = xc + xo * (hw - s * 2) + 10 * math.sin(F.t * 2 + k)
        a = min(1, age * 5) * min(1, (1 - age) * 5)
        mini_mol(x, y, s * rg.uniform(0.8, 1.3), a * 0.9, F.t * 1.5 + k)

# ---------------- glassware ----------------
def coupe(cx, ry0, w, seed=0.0, bright=1.0, tint=None, gas=True):
    """Coupe glass: rim at y=ry0, width w."""
    rx = w / 2; ry = w * 0.075; d = w * 0.34
    bowl = ell(cx, ry0, rx, d, 0, np.pi, 80)
    bowl = np.concatenate([bowl, [(cx - rx, ry0), (cx + rx, ry0)]])
    # stem + foot
    yb = ry0 + d; ys1 = yb + w * 0.36
    stem = [(cx - 14, yb - 6), (cx + 14, yb - 6), (cx + 9, ys1), (cx - 9, ys1)]
    fill(stem, mix(INK, CREAM, 0.22), 0.9); line([(cx - 5, yb + 6), (cx - 4, ys1 - 6)], CREAM, 3, 0.6)
    foot = ell(cx, ys1 + 6, w * 0.27, w * 0.045)
    fill(foot, mix(INK, CREAM, 0.18), 0.9); line(foot, CREAM, 3, 0.7, closed=True)
    line(ell(cx, ys1 + 4, w * 0.24, w * 0.03, 0.15 * np.pi, 0.85 * np.pi, 24), WHITE, 2, 0.5)
    # liquid
    sy = ry0 + ry * 0.9
    if gas:
        inner = ell(cx, ry0, rx * 0.965, d * 0.955, 0, np.pi, 80)
        inner = np.concatenate([inner, [(cx - rx * 0.965, ry0), (cx + rx * 0.965, ry0)]])
        m, x0, y0 = polym(inner)
        gas_in(m, x0, y0, seed, bright, level_y=sy)
        srf = ell(cx, sy, rx * 0.93 * math.sqrt(max(0.0, 1 - ((sy - ry0) / d) ** 2)), ry * 0.75)
        ms, sx0, sy0 = polym(srf)
        g2 = nebula(max(8, ms.shape[1] // 3), max(8, ms.shape[0] // 3), F.t * 1.3, 1.4, seed + 5, bright * 1.35)
        g2 = cv2.resize(g2, (ms.shape[1], ms.shape[0]))
        stamp(F.img, ms, sx0, sy0, g2, 0.95); add(F.E, ms, sx0, sy0, g2, 0.3 / 255)
        line(srf, CREAM, 2, 0.55)
        def hw(y):
            q = (y - ry0) / d
            return 0 if q <= 0 or q >= 1 else rx * 0.9 * math.sqrt(1 - q * q)
        bubbles(cx, sy + 30, ry0 + d * 0.85, hw, n=10, seed=int(seed * 7) + 2, s=w / 85)
    # glass body
    fill(bowl, WHITE, 0.05)
    line(ell(cx, ry0, rx, d, 0, np.pi, 80), CREAM, 4, 0.85)
    line(ell(cx, ry0, rx * 0.9, d * 0.86, 0.62 * np.pi, 0.9 * np.pi, 30), WHITE, 7, 0.55)
    line(ell(cx, ry0, rx * 0.86, d * 0.8, 0.12 * np.pi, 0.2 * np.pi, 12), WHITE, 4, 0.35)
    line(ell(cx, ry0, rx, ry), GOLD, 6, 1.0, closed=True, glow=0.25)
    line(ell(cx, ry0, rx, ry, 1.1 * np.pi, 1.6 * np.pi, 24), GOLD_L, 3, 0.9)

def highball(cx, y0, y1, w, level, seed=0.0, bright=1.0):
    x0, x1 = cx - w / 2, cx + w / 2
    body = rr_pts(x0, y0, x1, y1, 26)
    m, mx, my = polym(rr_pts(x0 + 10, y0, x1 - 10, y1 - 34, 18))
    ly = y1 - 34 - (y1 - 34 - y0 - 30) * level
    if level > 0.01:
        gas_in(m, mx, my, seed, bright, level_y=ly)
        wob = [(x, ly + 5 * math.sin(x * 0.03 + F.t * 4)) for x in np.linspace(x0 + 12, x1 - 12, 30)]
        line(wob, CREAM, 3, 0.7)
        bubbles(cx, ly + 30, y1 - 60, lambda y: (w / 2 - 20) if y > ly + 10 else 0, n=8, seed=int(seed * 5) + 9, s=10)
    fill(body, WHITE, 0.05)
    fill(rr_pts(x0 + 10, y1 - 34, x1 - 10, y1 - 6, 12), WHITE, 0.10)
    line(body, CREAM, 4, 0.85, closed=True)
    line([(x0 + 26, y0 + 40), (x0 + 26, y1 - 60)], WHITE, 8, 0.45)
    line([(x1 - 24, y0 + 80), (x1 - 24, y0 + 200)], WHITE, 4, 0.3)
    line([(x0 + 2, y0), (x1 - 2, y0)], GOLD, 6, 1.0, glow=0.25)
    # measuring marks
    for k in range(1, 5):
        yk = y1 - 34 - (y1 - 34 - y0 - 30) * k / 5
        line([(x1 - 46, yk), (x1 - 14, yk)], GOLD, 3, 0.8)

# ---------------- shaded spheres ----------------
_SP = {}
def sphere(x, y, r, col, a=1.0, glow=0.0):
    r = max(2, int(r)); key = (r, col)
    if key not in _SP:
        s = 2 * r + 4; gy, gx = np.mgrid[0:s, 0:s].astype(np.float32) - (r + 2)
        d = np.sqrt(gx ** 2 + gy ** 2) / r
        m = np.clip((1 - d) * r * 0.9 + 0.5, 0, 1)
        nz = np.sqrt(np.clip(1 - d ** 2, 0, 1))
        L = np.clip((-gx * 0.45 - gy * 0.6) / r + nz * 0.65, 0, 1)[..., None]
        base = np.array(col, np.float32)
        c = base * (0.28 + 0.9 * L) + np.array(WHITE, np.float32) * np.exp(-(((gx + r * 0.35) ** 2 + (gy + r * 0.4) ** 2) / (r * 0.18) ** 2))[..., None] * 0.9
        rim = np.clip((d - 0.78) / 0.22, 0, 1)[..., None] * (d <= 1)[..., None]
        c = c * (1 - rim * 0.5) + np.array(GOLD, np.float32) * rim * 0.35
        _SP[key] = (m, np.clip(c, 0, 255))
    m, c = _SP[key]
    stamp(F.img, m, x - r - 2, y - r - 2, c, a)
    if glow: add(F.E, m, x - r - 2, y - r - 2, col, glow * a / 255)

# ---------------- raspberry ----------------
def raspberry(cx, cy, R, a=1.0, rot=0.0):
    prof = lambda yv: math.sqrt(max(0.0, 1 - yv * yv)) * (1 + 0.18 * (-yv))
    body = [(cx + R * 0.74 * prof(yv) * sx, cy + R * yv) for sx, rng_ in ((1, np.linspace(-0.98, 0.98, 30)), (-1, np.linspace(0.98, -0.98, 30))) for yv in rng_]
    fill(body, mix(RASP, INK, 0.55), a)
    drs = []
    for ring in range(8):
        yv = -0.82 + ring * 0.235
        wv = prof(yv); n = 10
        for k in range(n):
            th = (k + 0.5 * (ring % 2)) / n * 2 * np.pi + rot
            z = math.cos(th)
            drs.append((cx + R * 0.66 * wv * math.sin(th), cy + R * yv * 0.98, z, R * 0.2 * (0.7 + 0.3 * wv)))
    drs.sort(key=lambda p: p[2])
    for x, y, z, r in drs:
        if z < -0.1: continue
        sphere(x, y, r * (0.85 + 0.15 * z), mix(RASP, INK, 0.35 * (1 - z)), a)
    # calyx
    for k in range(5):
        th = -np.pi / 2 + (k - 2) * 0.55
        tip = (cx + R * 0.75 * math.cos(th) * 1.2, cy - R * 0.95 + R * 0.5 * math.sin(th) * 0.5 - R * 0.05)
        leaf = [(cx - R * 0.1, cy - R * 0.9), tip, (cx + R * 0.1, cy - R * 0.9)]
        fill(leaf, (70, 150, 70), a); line(leaf, (140, 210, 110), 2, a * 0.8, closed=True)
    line([(cx, cy - R * 0.95), (cx + R * 0.08, cy - R * 1.3)], (90, 160, 80), max(3, R * 0.07), a)

def tumbler(cx, y0, w, h, a=1.0):
    x0, x1, y1 = cx - w / 2, cx + w / 2, y0 + h
    ly = y0 + h * 0.38
    liq = rr_pts(x0 + 10, ly, x1 - 10, y1 - 30, 14)
    m, mx, my = polym(liq)
    gy = np.linspace(0, 1, m.shape[0], dtype=np.float32)[:, None, None]
    col = np.array((255, 190, 90), np.float32) * (1 - gy) + np.array((150, 60, 20), np.float32) * gy
    col = np.broadcast_to(col, (m.shape[0], m.shape[1], 3))
    stamp(F.img, m, mx, my, col, 0.92 * a); add(F.E, m, mx, my, AMBER, 0.12 * a / 255)
    for k, (ix, iy, s_) in enumerate(((cx - 40, ly - 30, 70), (cx + 38, ly - 14, 60))):
        rot = 0.25 * math.sin(F.t * 1.2 + k)
        c, sn = math.cos(rot), math.sin(rot)
        pts = [(ix + (px * c - py * sn) * s_ / 2, iy + (px * sn + py * c) * s_ / 2) for px, py in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        fill(pts, WHITE, 0.22 * a); line(pts, WHITE, 3, 0.7 * a, closed=True)
    body = rr_pts(x0, y0, x1, y1, 20)
    fill(body, WHITE, 0.05 * a); line(body, CREAM, 4, 0.85 * a, closed=True)
    fill(rr_pts(x0 + 10, y1 - 30, x1 - 10, y1 - 6, 10), WHITE, 0.12 * a)
    line([(x0 + 22, y0 + 30), (x0 + 22, y1 - 50)], WHITE, 7, 0.45 * a)
    line([(x0 + 2, y0), (x1 - 2, y0)], GOLD, 5, a)

# ---------------- ethyl formate model ----------------
#   H3C - CH2 - O - CH = O
ATOMS = [("C", (-2.9, 0.35, 0)), ("C", (-1.7, -0.35, 0)), ("O", (-0.5, 0.35, 0)), ("C", (0.7, -0.35, 0)), ("O", (1.9, 0.35, 0)),
         ("H", (-3.5, -0.2, 0.75)), ("H", (-3.5, -0.2, -0.75)), ("H", (-2.9, 1.4, 0)),
         ("H", (-1.7, -1.0, 0.8)), ("H", (-1.7, -1.0, -0.8)), ("H", (0.7, -1.4, 0))]
BONDS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (0, 6), (0, 7), (1, 8), (1, 9), (3, 10)]
ACOL = {"C": (128, 118, 160), "O": RASP, "H": (236, 232, 244)}
AR = {"C": 44, "O": 46, "H": 27}
ORDER = [0, 1, 2, 3, 4, 7, 5, 6, 8, 9, 10]
def molecule(cx, cy, sc, rotY, built, a=1.0, shrink=1.0):
    c, s = math.cos(rotY), math.sin(rotY)
    P = []
    for el, (x, y, z) in ATOMS:
        x2 = x * c + z * s; z2 = -x * s + z * c
        y2 = y * math.cos(0.25) - z2 * math.sin(0.25); z3 = y * math.sin(0.25) + z2 * math.cos(0.25)
        pr = 1 / (1 - z3 * 0.08)
        P.append((cx + x2 * sc * pr * shrink, cy + y2 * sc * pr * shrink, z3, pr))
    vis = {ORDER[k]: min(1.0, max(0.0, built - k)) for k in range(len(ORDER))}
    for i, j in BONDS:
        va = min(vis[i], vis[j])
        if va <= 0: continue
        pa, pb = P[i], P[j]
        line([(pa[0], pa[1]), (pb[0], pb[1])], GOLD, 12 * shrink, a * va, glow=0.3)
        line([(pa[0], pa[1]), (pb[0], pb[1])], GOLD_L, 4 * shrink, a * va * 0.8)
        if (i, j) == (3, 4):
            ox, oy = (pb[1] - pa[1]), -(pb[0] - pa[0]); L = math.hypot(ox, oy) + 1e-6
            off = 17 * shrink
            line([(pa[0] + ox / L * off, pa[1] + oy / L * off), (pb[0] + ox / L * off, pb[1] + oy / L * off)], GOLD, 9 * shrink, a * va, glow=0.3)
    for i in sorted(range(len(ATOMS)), key=lambda k: P[k][2]):
        v = vis[i]
        if v <= 0: continue
        el = ATOMS[i][0]; x, y, z, pr = P[i]
        sphere(x, y, AR[el] * sc / 95 * pr * shrink * back(v), ACOL[el], a, glow=0.5 if el == "O" else 0.2)
    return P

# ---------------- galaxy ----------------
def _galaxy(n=900):
    gy, gx = np.mgrid[0:n, 0:n].astype(np.float32) / n * 2 - 1
    r = np.sqrt(gx ** 2 + gy ** 2) + 1e-4; th = np.arctan2(gy, gx)
    arms = (0.5 + 0.5 * np.cos(2 * (th - 2.4 * np.log(r)))) ** 2.6
    nz = cv2.resize(NA[:256, :256], (n, n)); nz2 = cv2.resize(NB[:256, :256], (n, n))
    dens = np.exp(-r / 0.38) * (0.06 + 0.94 * arms) * np.clip(0.7 + 0.45 * nz, 0, 2)
    dens += np.exp(-(r / 0.07) ** 2) * 1.0 + np.exp(-(r / 0.18) ** 2) * 0.25
    dens *= np.clip(1.1 - r, 0, 1); dens = dens / (1 + 0.6 * dens)
    hue = np.clip(0.5 + nz2 * 0.45 + (r - 0.45) * 1.2, 0, 1)[..., None]
    base = np.array(MAG, np.float32) * (1 - hue) + np.array(TEAL, np.float32) * hue
    core = np.exp(-(r / 0.16) ** 2)[..., None]
    base = base * (1 - core) + np.array(GOLD_L, np.float32) * core
    col = base * np.clip(dens, 0, 1.6)[..., None] * 1.05 + np.array(WHITE, np.float32) * np.clip(dens - 1.0, 0, 1)[..., None] * 0.8
    dust = np.clip(-nz2 - 0.2, 0, 1)[..., None] * (arms[..., None] < 0.3) * (r[..., None] < 0.8)
    col *= 1 - dust * 0.5
    img = np.clip(col * 1.15, 0, 255).astype(np.float32)
    rg = np.random.default_rng(9)
    for _ in range(1400):
        x, y = rg.integers(0, n, 2); b = rg.uniform(80, 255)
        img[y, x] = np.maximum(img[y, x], (b, b, b * 0.95))
    return img
GAL = _galaxy()
def galaxy(rot, zoom, cx=540, cy=900, tilt=0.62):
    n = GAL.shape[0]; S = 1000 * zoom / n
    c, s = math.cos(rot), math.sin(rot)
    # map galaxy coords (centered) -> screen with tilt (y squash)
    M = np.array([[S * c, -S * s, 0], [S * s * tilt, S * c * tilt, 0]], np.float32)
    M[0, 2] = cx - (M[0, 0] * n / 2 + M[0, 1] * n / 2); M[1, 2] = cy - (M[1, 0] * n / 2 + M[1, 1] * n / 2)
    Ms = M / 2; Ms[:, 2] = M[:, 2] / 2
    g = cv2.warpAffine(GAL, Ms, (W // 2, H // 2), flags=cv2.INTER_LINEAR, borderValue=0)
    g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
    F.img += g; F.E += g * (0.08 / 255)
    return M

# ---------------- narration ----------------
LINES = spec["lines"]
voice, words, total = narrate(spec, lead=0.08)
def kw(ln, word, after=0, nth=0):
    c = 0
    for i in range(ln["_w0"] + after, ln["_w1"]):
        if word.lower() in words[i][0].lower().strip(".,?!:"):
            if c == nth: return words[i][1] - ln["_s"]
            c += 1
    return 0.0
def wt(ln, k): return words[min(ln["_w0"] + k, ln["_w1"] - 1)][1] - ln["_s"]
SC = {ln["scene"]["type"]: ln for ln in LINES}
def line_at(t):
    cur = LINES[0]
    for ln in LINES:
        if ln["_s"] <= t: cur = ln
    return cur

# ---------------- scenes ----------------
def s_hook(lt, t, ln):
    coupe(540, 860, 800, seed=0.0)
    headin("THERE'S A CLOUD", 112, 250, lt, -1)
    headin("IN SPACE", 112, 390, lt, -1)
    headin("FULL OF ALCOHOL.", 112, 530, lt, -1, tint=MAG)

def menu_card(x0, y0, x1, y1, a=1.0):
    stamp(F.img, rr_mask(x1 - x0, y1 - y0, 18), x0, y0, (14, 7, 24), 0.93 * a)
    line(rr_pts(x0, y0, x1, y1, 18), GOLD, 4, a, closed=True)
    line(rr_pts(x0 + 14, y0 + 14, x1 - 14, y1 - 14, 10), GOLD, 2, 0.7 * a, closed=True)
    for sx in (-1, 1):
        cx = (x0 + x1) / 2
        line([(cx + sx * 40, y0 + 112), (cx + sx * 220, y0 + 112)], GOLD, 2, a)
        fill([(cx + sx * 230, y0 + 104), (cx + sx * 238, y0 + 112), (cx + sx * 230, y0 + 120), (cx + sx * 222, y0 + 112)], GOLD, a)

def s_tease(lt, t, ln):
    x0, y0, x1, y1 = 130, 700, 950, 1380
    menu_card(x0, y0, x1, y1)
    text(F.img, "TONIGHT'S COCKTAIL", "ll", 52, 540, y0 + 66, GOLD)
    items = ["GAS", "DUST", "ALCOHOL"]
    for k, it in enumerate(items):
        u = seq(lt, 0.05 + 0.32 * k, 0.2); y = y0 + 210 + k * 120
        if u <= 0: continue
        text(F.img, it, "js", 50, x0 + 80, y, CREAM, u, anchor="lm")
        dots = [(x, y + 14) for x in np.arange(x0 + 110 + font("js", 50).getlength(it), x1 - 150, 18)]
        for (dx, dy) in dots: cv2.circle(F.img, (int(dx), int(dy)), 2, tuple(float(c * u) + 0 for c in GOLD), -1, cv2.LINE_AA)
        chk = [(x1 - 120, y), (x1 - 104, y + 18), (x1 - 76, y - 20)]
        line(chk, TEAL, 7, u * min(1, seq(lt, 0.15 + 0.32 * k, 0.15) * 1.0), glow=0.6)
    u = seq(lt, 1.05, 0.2); y = y0 + 210 + 3 * 120
    if u > 0:
        pul = 0.6 + 0.4 * math.sin(t * 7)
        m = np.zeros((90, 520), np.float32)
        tm, ox, oy = tmask("? ? ? ? ? ?", "js", 56)
        stamp(F.img, rr_mask(640, 100, 50), 220, y - 50, MAG, 0.25 * u * pul)
        line(rr_pts(220, y - 50, 860, y + 50, 50), MAG, 3, u, closed=True, glow=0.8)
        text(F.img, "SECRET  INGREDIENT ?", "js", 46, 540, y + 4, mix(MAG, WHITE, 0.5), u)
        add(F.E, rr_mask(640, 100, 50), 220, y - 50, MAG, 0.2 * u * pul / 255)
    headin("WAIT FOR THE", 108, 280, lt, -1)
    headin("LAST INGREDIENT", 108, 420, lt, 0.2, tint=MAG)

def s_where(lt, t, ln):
    tz = kw(ln, "near") - 0.3
    z = 1.6 + 1.0 * ease(seq(lt, tz, 1.6))
    galaxy(t * 0.08, z, 540, 1020 + 0 * z)
    mx, my = 540 + 42 * z, 1020 - 10 * z
    u = seq(lt, 0.3, 0.4)
    r = 60 + 30 * (1 - eout(u))
    line(ell(mx, my, r, r, n=60), GOLD, 4, u, closed=True, glow=0.5)
    for k in range(4):
        th = k * np.pi / 2 + t * 0.6
        line([(mx + (r + 8) * math.cos(th), my + (r + 8) * math.sin(th)), (mx + (r + 30) * math.cos(th), my + (r + 30) * math.sin(th))], GOLD, 4, u)
    line([(mx + r * 0.7, my - r * 0.7), (mx + 150, my - 190), (mx + 250, my - 190)], GOLD, 3, u)
    tag("SGR B2", min(900, mx + 250 + 20), my - 190, GOLD, 34, u)
    tag("GIANT CLOUD", 540, 1330, TEAL, 34, seq(lt, kw(ln, "giant") - 0.1, 0.25))
    tag("NEAR THE CENTER OF OUR GALAXY", 540, 1430, GOLD, 34, seq(lt, kw(ln, "center") - 0.2, 0.25))
    headin("SAGITTARIUS", 112, 270, lt, -1)
    headin("B2", 150, 430, lt, max(0.05, kw(ln, "B") - 0.15), tint=TEAL)

def s_amount(lt, t, ln):
    tb = [kw(ln, "billions", nth=k) for k in range(3)]
    lv = 0.22 + sum(0.24 * ease(seq(lt, tb[k] - 0.05, 0.4)) for k in range(3))
    highball(540, 800, 1480, 400, lv, seed=4.0)
    tag("THE KIND IN DRINKS", 540, 735, GOLD, 32, seq(lt, kw(ln, "kind") - 0.1, 0.25))
    tag("LITERS", 870, 1400, GOLD, 40, seq(lt, kw(ln, "liters") - 0.15, 0.2))
    fo = 1 - seq(lt, tb[0] - 0.3, 0.15)
    if fo > 0:
        headin("ON TAP:", 112, 270, lt, -1, a=fo)
        headin("ETHYL ALCOHOL", 112, 420, lt, 0.1, a=fo, tint=TEAL)
    else:
        headin("BILLIONS", 116, 250, lt, tb[0] - 0.15)
        headin("\u00d7 BILLIONS", 116, 390, lt, tb[1] - 0.15, tint=TEAL)
        headin("\u00d7 BILLIONS", 116, 530, lt, tb[2] - 0.15, tint=MAG)

def s_molecule(lt, t, ln):
    t0 = kw(ln, "ethyl") - 1.4
    built = max(0.0, (lt - max(0.15, t0)) / 0.14) if lt > 0 else 0.0
    molecule(540, 1060, 118, t * 0.7, min(11.0, built + 0.0))
    u = seq(lt, kw(ln, "ethyl") - 0.1, 0.3)
    tag("ETHYL FORMATE", 540, 1400, MAG, 44, u, txt=CREAM)
    tag("FOUND WITH A 30 M RADIO TELESCOPE", 540, 760, GOLD, 28, seq(lt, kw(ln, "astronomers") - 0.1, 0.3))
    headin("FOUND", 112, 270, lt, -1)
    headin("IN 2009", 130, 420, lt, 0.1, tint=TEAL)

def s_raspberry(lt, t, ln):
    tr = kw(ln, "smells") - 0.2
    ur = seq(lt, tr, 0.35)
    bx = 540 - 190 * ease(ur)
    bob = 10 * math.sin(t * 2.2)
    raspberry(bx, 1090 + bob, 250 - 40 * ease(ur), 1.0, rot=t * 0.25)
    if ur > 0:
        tumbler(800, 980 + 60 * (1 - eout(ur)), 300, 330, a=ur)
        for k in range(3):
            ph = (t * 0.5 + k / 3) % 1
            xs_ = [800 - 40 + k * 40 + 18 * math.sin(yv * 0.03 + t * 2 + k) for yv in np.linspace(0, 160, 14)]
            pts = [(x, 950 - ph * 80 - i * 12) for i, x in enumerate(xs_)]
            line(pts, CREAM, 4, ur * 0.5 * (1 - ph), glow=0.2)
    molecule(bx + 250, 760, 40, t * 1.2, 11.0, a=1.0 - ur * 0.6)
    line([(bx + 170, 800), (bx + 110, 860)], GOLD, 3, 1 - ur)
    tag("RASPBERRY FLAVOR", bx if ur < 0.5 else 330, 1430, RASP, 34, seq(lt, kw(ln, "raspberries") - 0.2, 0.25))
    tag("SMELLS LIKE RUM", 800, 1430, AMBER, 34, seq(lt, tr + 0.1, 0.25))
    headin("RASPBERRY", 116, 270, lt, -1, tint=RASP)
    headin("+ RUM", 130, 420, lt, tr, tint=AMBER)

def s_warning(lt, t, ln):
    coupe(540, 900, 640, seed=1.0, bright=0.75)
    ts = kw(ln, "cyanide") - 0.25
    u = seq(lt, ts, 0.18)
    if u > 0:
        sc = 1.6 - 0.6 * eout(u)
        w_, h_ = int(700 * sc), int(210 * sc)
        cx, cy = 540, 1250
        im = np.zeros((h_ + 40, w_ + 40), np.float32)
        m1 = np.zeros_like(im, dtype=np.uint8)
        cv2.rectangle(m1, (20, 20), (20 + w_, 20 + h_), 255, max(3, int(10 * sc)), cv2.LINE_AA)
        cv2.rectangle(m1, (20 + int(18 * sc), 20 + int(18 * sc)), (20 + w_ - int(18 * sc), 20 + h_ - int(18 * sc)), 255, max(2, int(4 * sc)), cv2.LINE_AA)
        pim = Image.fromarray(m1); dr = ImageDraw.Draw(pim)
        f1 = font("js", int(64 * sc)); dr.text((20 + w_ / 2, 20 + h_ * 0.4), "NOT ON THE MENU", font=f1, fill=255, anchor="mm")
        f2 = font("js", int(34 * sc)); dr.text((20 + w_ / 2, 20 + h_ * 0.75), "CONTAINS A CYANIDE COMPOUND", font=f2, fill=255, anchor="mm")
        m = np.asarray(pim, np.float32) / 255
        rot = cv2.getRotationMatrix2D(((w_ + 40) / 2, (h_ + 40) / 2), 9, 1.0)
        big = int(max(w_, h_) + 120)
        rot[0, 2] += (big - w_ - 40) / 2; rot[1, 2] += (big - h_ - 40) / 2
        m = cv2.warpAffine(m, rot, (big, big))
        grit = (np.random.default_rng(4).random(m.shape) > 0.12).astype(np.float32)
        stamp(F.img, m * grit, cx - big / 2, cy - big / 2, RED, 0.95 * min(1, u * 2))
        add(F.E, m, cx - big / 2, cy - big / 2, RED, 0.15 * u / 255)
        if lt - ts < 0.2: F.img += (1 - (lt - ts) / 0.2) * 22
    headin("DON'T", 120, 270, lt, -1)
    headin("ORDER ONE.", 120, 420, lt, 0.15, tint=RED)

def s_end(lt, t, ln):
    t_it = wt(ln, 2) - 0.1; u = ease(seq(lt, t_it, 0.35))
    headin("SOUNDS FAKE?", 112, 290, lt, -1)
    x0, x1, y0, y1 = 250, 830, 640, 840
    stamp(F.img, rr_mask(x1 - x0, y1 - y0, 100), x0, y0, (14, 7, 24), 0.95)
    if u > 0.02:
        kx_ = x0 + 100 + (x1 - x0 - 200) * u
        fm = rr_mask(int(kx_ - x0 + 70), y1 - y0 - 30, 85)
        g = nebula(max(8, fm.shape[1] // 3), max(8, fm.shape[0] // 3), t, 1.0, 7.0, 1.0)
        g = cv2.resize(g, (fm.shape[1], fm.shape[0])) * 1.1
        stamp(F.img, fm, x0 + 15, y0 + 15, g, min(1, u * 3) * 0.9)
    line(rr_pts(x0, y0, x1, y1, 100), mix(MAG, GOLD, u), 6, 1.0, closed=True, glow=0.5)
    line(rr_pts(x0 - 14, y0 - 14, x1 + 14, y1 + 14, 114), GOLD, 2, 0.7, closed=True)
    kx = x0 + 100 + (x1 - x0 - 200) * u; ky = (y0 + y1) / 2
    raspberry(kx, ky + 12, 68, 1.0, rot=t * 0.4)
    fa = (1 - u) if u < 0.5 else 0.22
    gold_text("FAKE", 86, 300, 960, fa, tint=MAG)
    gold_text("TRUE", 86, 780, 960, 0.25 + 0.75 * u)
    if u > 0.5:
        line([(680, 1012), (880, 1012)], GOLD, 4, (u - 0.5) * 2, glow=0.5)
    headin("IT'S TRUE.", 130, 1170, lt, t_it + 0.3)
    tag("FOLLOW FOR MORE", 540, 1350, GOLD, 46, seq(lt, wt(ln, 4) - 0.15, 0.25))

SCN = {"hook": s_hook, "tease": s_tease, "where": s_where, "amount": s_amount, "molecule": s_molecule,
       "raspberry": s_raspberry, "warning": s_warning, "end": s_end}

# ---------------- music ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(117)
BPM = 96; BT = 60 / BPM
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def epiano(at, notes, d=1.1, g=0.012):
    x = np.arange(int(d * SR)) / SR; s = np.zeros_like(x)
    for m_ in notes:
        f = mf(m_)
        s += (np.sin(2 * np.pi * f * x) + 0.25 * np.sin(2 * np.pi * 2 * f * x) * np.exp(-x * 3)
              + 0.2 * np.sin(2 * np.pi * 7.1 * f * x) * np.exp(-x * 18)) * np.exp(-x * 2.2)
    s *= (1 + 0.12 * np.sin(2 * np.pi * 5 * x)) * np.minimum(1, x * 300)
    place(music, at, s.astype(np.float32), g)
def bass(at, m_, g=0.06, d=0.6):
    x = np.arange(int(d * SR)) / SR; f = mf(m_)
    s = (np.sin(2 * np.pi * f * x) + 0.35 * np.sin(2 * np.pi * 2 * f * x) * np.exp(-x * 6)) * np.exp(-x * 4) * np.minimum(1, x * 250)
    place(music, at, s.astype(np.float32), g)
def brush(at, g=0.012, d=0.22):
    x = np.arange(int(d * SR)) / SR
    nz = rngm.normal(0, 1, len(x)); nz = nz - np.convolve(nz, np.ones(3) / 3, mode="same")
    place(music, at, (nz * np.sin(np.pi * x / d) ** 1.5).astype(np.float32), g)
def clink(at, g=0.05):
    x = np.arange(int(0.9 * SR)) / SR
    s = sum(np.sin(2 * np.pi * f * x) * np.exp(-x * dcy) * w for f, dcy, w in ((2093, 5, 1), (3351, 7, 0.6), (5230, 10, 0.4), (6890, 14, 0.25)))
    place(music, at, (s * np.minimum(1, x * 2000)).astype(np.float32), g)
def pop(at, g=0.02):
    x = np.arange(int(0.06 * SR)) / SR; f = 500 + 1500 * x / 0.06
    place(music, at, (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * x / 0.06)).astype(np.float32), g)
def plink(at, m_, g=0.03):
    x = np.arange(int(0.4 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * mf(m_) * x) * np.exp(-x * 9) * np.minimum(1, x * 900)).astype(np.float32), g)
def thud(at, g=0.25):
    x = np.arange(int(0.5 * SR)) / SR
    s = np.sin(2 * np.pi * (50 + 80 * np.exp(-x * 25)) * x) * np.exp(-x * 8) + rngm.normal(0, 1, len(x)) * np.exp(-x * 50) * 0.5
    place(music, at, s.astype(np.float32), g)
def pour(at, d, g=0.02):
    x = np.arange(int(d * SR)) / SR
    nz = np.convolve(rngm.normal(0, 1, len(x)), np.ones(8) / 8, mode="same")
    place(music, at, (nz * np.minimum(1, x / 0.2) * np.minimum(1, (d - x) / 0.3)).astype(np.float32), g)
CH = [[50, 53, 57, 60, 64], [43, 53, 57, 59, 64], [48, 52, 55, 59, 62], [45, 49, 55, 58, 61]]   # Dm9 G13 Cmaj9 A7(b9)
WALK = [[38, 41, 45, 44], [43, 47, 50, 49], [36, 40, 43, 44], [45, 44, 43, 39]]
k_ = 0
while k_ * BT < total + BT:
    tb_ = k_ * BT; bar = (k_ // 4) % 4; b = k_ % 4
    bass(tb_, WALK[bar][b], 0.07 if b % 2 == 0 else 0.055)
    brush(tb_, 0.010 if b % 2 == 0 else 0.016)
    brush(tb_ + BT * 0.66, 0.006)
    if b in (1, 3): epiano(tb_ + BT * 0.5 * (b == 3), CH[bar][1:], 1.0, 0.0085)
    if b == 0: epiano(tb_, CH[bar][1:], 1.6, 0.006)
    k_ += 1
hook_hit(music, 0.3); clink(0.02, 0.05)
for i, ln in enumerate(LINES):
    if i > 0: whoosh(music, ln["_s"], 0.07, 0.35); clink(ln["_s"] + 0.05, 0.035)
for k in range(12): pop(rngm.uniform(0.3, total - 1), 0.012)
te = SC["tease"]
for k in range(3): plink(te["_s"] + 0.05 + 0.32 * k, 74 + 3 * k, 0.03)
am = SC["amount"]
for k in range(3): pour(am["_s"] + kw(am, "billions", nth=k) - 0.05, 0.5, 0.02)
mo = SC["molecule"]; t0 = max(0.15, kw(mo, "ethyl") - 1.4)
for k in range(11): plink(mo["_s"] + t0 + k * 0.14, [62, 65, 69, 72, 74, 77, 79, 81, 84, 86, 89][k], 0.02)
wa = SC["warning"]; thud(wa["_s"] + kw(wa, "cyanide") - 0.25, 0.28)
en = SC["end"]; te_ = en["_s"] + wt(en, 2) - 0.1
clink(te_, 0.06); plink(te_ + 0.25, 81, 0.035); plink(te_ + 0.35, 84, 0.03); plink(te_ + 0.45, 88, 0.03)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.42)

# ---------------- captions / progress ----------------
groups = caption_groups(words, 3)
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 66
    def width(sz): return sum(font("js", sz).getlength(w_) for w_ in ws) + 24 * (len(ws) - 1)
    while width(size) > 840 and size > 44: size -= 4
    tw = width(size); bw = int(tw + 96); bh = int(size * 1.8)
    x0 = int(540 - bw / 2); y0 = int(CAP_Y - bh / 2)
    stamp(img, rr_mask(bw, bh, bh // 2), x0, y0, (18, 8, 30), 0.94)
    m, mx0, my0 = linem(rr_pts(x0, y0, x0 + bw, y0 + bh, bh // 2), 3, True)
    stamp(img, m, mx0, my0, GOLD, 0.95)
    x = 540 - tw / 2
    for i, w_ in zip(g, ws):
        wl = font("js", size).getlength(w_); act = words[i][1] <= t < words[i][2]
        if act: stamp(img, rr_mask(int(wl + 24), int(size * 1.2), 14), int(x - 12), int(CAP_Y - size * 0.6), GOLD)
        text(img, w_, "js", size, x, CAP_Y + size * 0.07, INK if act else CREAM, anchor="lm")
        x += wl + 24

def progress(img, t):
    pr = min(1.0, t / total); y0 = 1846
    stamp(img, rr_mask(900, 6, 3), 90, y0 - 3, (60, 40, 50))
    px = int(90 + 900 * pr)
    if px > 96: stamp(img, rr_mask(px - 90, 6, 3), 90, y0 - 3, GOLD)
    F.img = img; sphere(px, y0, 11, RASP)

# ---------------- frame ----------------
def bloom(E):
    s = cv2.resize(E, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(s, (0, 0), 3) * 1.2 + cv2.GaussianBlur(s, (0, 0), 12) * 1.0
    return cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR) * 255

def scene_img(ln, lt, t):
    F.t = t; F.img = BG.copy(); F.E = np.zeros((H, W, 3), np.float32)
    stars(0.8)
    SCN[ln["scene"]["type"]](lt, t, ln)
    return F.img + bloom(F.E)

_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
_R = np.hypot(_xx - 540, _yy - 1000); _TH = np.arctan2(_yy - 1000, _xx - 540)
_FALL = np.clip(1 - _R / 1300, 0, 1) ** 2
del _yy, _xx
def swirl(img, A):
    th = _TH + A * _FALL
    mx = (540 + _R * np.cos(th)).astype(np.float32); my = (1000 + _R * np.sin(th)).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

TR = 0.38
def frame_img(t, fi):
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    img = scene_img(ln, lt, t)
    if i > 0 and lt < TR:
        u = lt / TR
        if u < 0.45:
            prev = LINES[i - 1]
            old = scene_img(prev, prev["_se"] - prev["_s"] + lt, t)
            k = u / 0.45
            img = swirl(old, 2.6 * ease(k)) * (1 - 0.5 * k) + BG * 0.5 * k
        else:
            k = (u - 0.45) / 0.55
            img = swirl(img, -2.6 * (1 - ease(k))) * (0.5 + 0.5 * k) + BG * 0.5 * (1 - k)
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
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
