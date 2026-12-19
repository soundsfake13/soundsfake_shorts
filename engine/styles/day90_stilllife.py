"""Day 90 — DUTCH STILL LIFE style (carrots used to be purple).
Every scene is a Dutch Golden-Age kitchen still life that paints and relights itself:
- a dark umber backdrop with diagonal brush-stroke texture and a warm window light from the upper left
  (chiaroscuro), a grey-brown stone ledge with a lit chamfer and a dark veined front face;
- glossy carrots built per pixel (cylindrical shading, specular streak, warm bounce light, root rings, mottling,
  feathery tops drawn as branching fronds), earthenware jug / copper pot / stoneware bowl turned on a lathe profile,
  a pewter plate, a fly; every static layer and every sprite goes through an oil-paint filter;
- the whole canvas sits under canvas weave, craquelure, an amber varnish tint and a vignette, inside a carved gilt
  frame with a bead moulding;
- titles: Cormorant Garamond Bold in lead white with a warm gradient and impasto edge light, painted in with a ragged
  brush wipe; accents in lilac (purple), saffron (yellow) and carrot orange; labels in Cormorant SC;
- captions on the ledge's front face: cream caps with a dark outline, active word carrot orange; gilt progress line;
- cuts: the light goes out and the next painting is revealed by the window light spreading across it (iris from the
  light source), with a slow push-in on each painting;
- ending: gilt slot switch with a carrot knob that slides FAKE -> TRUE, the track fills purple -> orange and the purple
  bunch below turns orange; dissolves back to the hook.
Music: original harpsichord-like continuo in D minor (additive plucked tones), bowed bass drone, D-major flourish.
Usage: python3 engine/styles/day90_stilllife.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

LEAD = (244, 232, 204); GOLD = (236, 188, 92); LILAC = (214, 156, 240); SAFFRON = (250, 206, 80)
ORANGE = (255, 136, 32); INK = (20, 13, 8)
FR = 34                      # gilt frame width
LEDGE_B, LEDGE_F = 1150, 1292  # back edge / front edge of the ledge top

# ---------------- fonts ----------------
_F = {}
def FT(s):
    s = max(8, int(s))
    if ("T", s) not in _F:
        f = ImageFont.truetype(f"{FONTS}/CormorantGaramond-VF.ttf", s)
        try: f.set_variation_by_axes([700])
        except Exception: pass
        _F[("T", s)] = f
    return _F[("T", s)]
def FS(s):
    s = max(8, int(s))
    if ("S", s) not in _F: _F[("S", s)] = ImageFont.truetype(f"{FONTS}/CormorantSC-Bold.ttf", s)
    return _F[("S", s)]
def FI(s):
    s = max(8, int(s))
    if ("I", s) not in _F:
        f = ImageFont.truetype(f"{FONTS}/CormorantGaramond-Italic-VF.ttf", s)
        try: f.set_variation_by_axes([700])
        except Exception: pass
        _F[("I", s)] = f
    return _F[("I", s)]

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

def oil(rgb, size=4, a=None):
    if a is not None:  # fill outside the alpha with nearby colour so the filter doesn't paint a dark fringe
        for sg in (3, 9, 27):
            num = cv2.GaussianBlur(rgb * a[..., None], (0, 0), sg); den = cv2.GaussianBlur(a, (0, 0), sg)[..., None]
            fill = num / np.maximum(den, 1e-4)
            rgb = rgb * a[..., None] + fill * (1 - a[..., None]) * (den > 1e-3); a = np.clip(den[..., 0] * 4, 0, 1)
    u8 = np.clip(rgb, 0, 255).astype(np.uint8)
    try: return cv2.xphoto.oilPainting(u8, size, 1).astype(np.float32)
    except Exception: return rgb

# ---------------- sprites ----------------
KINDS = {  # base, shadow, specular
    "purple": ((96, 30, 92), (22, 6, 26), (226, 190, 230)),
    "yellow": ((236, 186, 62), (120, 66, 14), (255, 246, 210)),
    "pale":   ((236, 222, 172), (132, 110, 70), (255, 252, 236)),
    "orange": ((244, 120, 24), (118, 36, 4), (255, 226, 180)),
}
class Spr:
    def __init__(s, rgb, a, ax, ay): s.rgb, s.a, s.ax, s.ay = rgb, a, ax, ay

_SC = {}
def carrot(L, wd, kind, seed, bend=0.05, tops=1.0):
    key = (L, wd, kind, seed, bend, tops)
    if key in _SC: return _SC[key]
    S = 2; r = np.random.default_rng(seed)
    TL = int(L * 0.55 * tops); pad = 16
    Wd = (TL + L + 2 * pad) * S; Hh = int(wd + 2 * pad + 2 * abs(bend) * L + 0.75 * TL) * S
    y0 = Hh / 2; x0 = (pad + TL) * S
    X = np.arange(Wd, dtype=np.float32)[None]; Y = np.arange(Hh, dtype=np.float32)[:, None]
    s = (X - x0) / (L * S)
    yc = y0 + bend * L * S * np.sin(np.pi * np.clip(s, 0, 1))
    rr = wd * S / 2 * np.clip(s / 0.06, 0, 1) ** 0.45 * np.clip(1 - s, 0, 1) ** 0.62 * (1 - 0.22 * s) + 1e-3
    u = (Y - yc) / rr
    inb = ((s >= 0) & (s <= 1)).astype(np.float32)
    alpha = np.clip((1 - np.abs(u)) * rr / (1.2 * S), 0, 1) * inb
    nz = np.sqrt(np.clip(1 - u * u, 0, 1))
    base, dark, spc = [np.array(c, np.float32) for c in KINDS[kind]]
    d = np.clip(0.18 + 0.82 * (-0.58 * u + 0.81 * nz), 0, 1) ** 1.15
    col = dark + (base - dark) * d[..., None]
    mott = cv2.resize(r.normal(0, 1, (Hh // 24 + 2, Wd // 24 + 2)).astype(np.float32), (Wd, Hh), interpolation=cv2.INTER_CUBIC)
    col *= (1 + 0.07 * mott)[..., None]
    # root rings
    sl = (X - x0)
    ring = np.zeros((Hh, Wd), np.float32)
    for k in range(int(L / 20)):
        xk = r.uniform(0.08, 0.95) * L * S; wdt = r.uniform(1.0, 2.2) * S
        ring = np.maximum(ring, np.exp(-((sl - xk - 5 * S * u * u) / wdt) ** 2) * r.uniform(0.4, 1.0))
    col *= (1 - 0.42 * ring * (1 - 0.5 * np.abs(u)))[..., None]
    # specular streak + warm bounce at the lower edge
    sv = cv2.resize(r.uniform(0.5, 1.0, (1, Wd // 30 + 2)).astype(np.float32), (Wd, 1), interpolation=cv2.INTER_CUBIC)
    spec = np.exp(-((u + 0.5) / 0.15) ** 2) * sv * np.clip(s / 0.1, 0, 1) * np.clip((0.92 - s) / 0.2, 0, 1) * (1 - ring * 0.8)
    col = col * (1 - 0.6 * spec[..., None]) + spc * 0.6 * spec[..., None]
    col += base * 0.22 * np.exp(-((u - 0.86) / 0.12) ** 2)[..., None]
    # crown tint
    cr = np.clip(1 - s / 0.05, 0, 1)[..., None] * inb[..., None]
    col = col * (1 - 0.55 * cr) + np.array((84, 92, 40), np.float32) * 0.55 * cr
    rgb = np.zeros((Hh, Wd, 3), np.float32); A = np.zeros((Hh, Wd), np.float32)
    if tops > 0:
        tm = [np.zeros((Hh, Wd), np.uint8) for _ in range(3)]
        cy0 = int(y0)
        for k in range(4):
            ang = math.pi + r.uniform(-0.45, 0.45) + (k - 1.5) * 0.1
            ln_ = TL * S * r.uniform(0.6, 1.0)
            droop = r.uniform(-0.25, 0.25) * ln_
            pts = []
            for j in range(26):
                q = j / 25
                px = x0 + 4 * S + math.cos(ang) * ln_ * q
                py = cy0 + math.sin(ang) * ln_ * q + droop * q * q
                pts.append((px, py))
            pts = np.array(pts)
            for m_, th in ((0, 5), (1, 3), (2, 1)):
                cv2.polylines(tm[m_], [(pts + (0, -S if m_ == 2 else 0)).astype(np.int32)], False, 255, th * S // 2 + 1, cv2.LINE_AA)
            # leaflets
            for j in range(6, 25, 3):
                q = j / 25; px, py = pts[j]
                dx, dy = pts[min(25, j + 1)] - pts[j - 1]; nrm = math.hypot(dx, dy) + 1e-6; dx, dy = dx / nrm, dy / nrm
                lf = (1.15 - q) * TL * S * 0.16 * r.uniform(0.7, 1.2)
                for side in (-1, 1):
                    a_ = side * r.uniform(0.6, 0.95)
                    ex = px + (dx * math.cos(a_) - dy * math.sin(a_)) * lf
                    ey = py + (dx * math.sin(a_) + dy * math.cos(a_)) * lf
                    for m_, th in ((0, 3), (1, 2)):
                        cv2.line(tm[m_], (int(px), int(py)), (int(ex), int(ey)), 255, th * S // 2 + 1, cv2.LINE_AA)
                    for kk in range(3):  # little lobes
                        qq = 0.35 + kk * 0.25
                        lx, ly = px + (ex - px) * qq, py + (ey - py) * qq
                        cv2.circle(tm[1], (int(lx), int(ly)), max(2, int(lf * 0.07)), 255, -1, cv2.LINE_AA)
        m0, m1, m2 = [t_.astype(np.float32) / 255 for t_ in tm]
        g = np.zeros((Hh, Wd, 3), np.float32)
        g[:] = (18, 30, 12); g = g * (1 - m1[..., None]) + np.array((48, 72, 30), np.float32) * m1[..., None]
        g = g * (1 - m2[..., None] * 0.8) + np.array((104, 128, 60), np.float32) * m2[..., None] * 0.8
        rgb, A = g, np.maximum(m0, m1)
    rgb = rgb * (1 - alpha[..., None]) + col * alpha[..., None]; A = np.maximum(A, alpha)
    A = cv2.resize(A, (Wd // S, Hh // S), interpolation=cv2.INTER_AREA)
    rgb = oil(cv2.resize(rgb, (Wd // S, Hh // S), interpolation=cv2.INTER_AREA), 3, A)
    sp = Spr(rgb, A, x0 / S, y0 / S); _SC[key] = sp
    return sp

def lathe(prof, Rmax, Ht, base, dark, gloss=0.6, handle=False, mouth=True, seed=0):
    S = 2; pad = 14
    hx = int(Rmax * 0.55) if handle else 0
    Wd = (2 * Rmax + 2 * pad + hx) * S; Hh = (Ht + 2 * pad) * S
    cx = (pad + Rmax) * S
    ys = np.array([p[0] for p in prof]) * Ht * S + pad * S; rs = np.array([p[1] for p in prof]) * Rmax * S
    X = np.arange(Wd, dtype=np.float32)[None]; Y = np.arange(Hh, dtype=np.float32)
    rY = np.interp(Y, ys, rs, left=0, right=0).astype(np.float32)
    inside = rY > 0
    rY = cv2.GaussianBlur(rY[:, None], (1, 0), sigmaX=0.1, sigmaY=Ht * S * 0.05)[:, 0] * inside
    rY = rY[:, None] + 1e-3
    u = (X - cx) / rY
    alpha = np.clip((1 - np.abs(u)) * rY / (1.2 * S), 0, 1) * (rY > 1)
    nz = np.sqrt(np.clip(1 - u * u, 0, 1))
    base_, dark_ = np.array(base, np.float32), np.array(dark, np.float32)
    d = np.clip(0.15 + 0.85 * (-0.55 * u + 0.83 * nz), 0, 1) ** 1.2
    col = dark_ + (base_ - dark_) * d[..., None]
    r = np.random.default_rng(seed)
    nv = cv2.resize(r.uniform(0.6, 1.0, (Hh // 40 + 2, 1)).astype(np.float32), (1, Hh), interpolation=cv2.INTER_CUBIC)
    spec = np.exp(-((u + 0.46) / 0.085) ** 2) * nv * gloss
    col = col + 255 * spec[..., None] * 0.85
    col += base_ * 0.18 * np.exp(-((u - 0.84) / 0.1) ** 2)[..., None]
    rgb = col * alpha[..., None]; A = alpha.copy()
    if handle:
        hm = np.zeros((Hh, Wd), np.uint8)
        ycen = int(pad * S + Ht * S * 0.42)
        cv2.ellipse(hm, (int(cx + Rmax * S * 0.78), ycen), (int(Rmax * S * 0.5), int(Ht * S * 0.24)), 0, -80, 80, 255, int(Rmax * 0.16 * S), cv2.LINE_AA)
        hmf = hm.astype(np.float32) / 255 * (1 - alpha)
        hd = cv2.GaussianBlur(hmf, (0, 0), Rmax * 0.04 * S)
        hsh = np.clip(0.35 + 0.9 * (hd - np.roll(hd, 4 * S, 0)) * 6 + 0.4 * hd, 0.15, 1.2)
        hc = (dark_ + (base_ - dark_) * hsh[..., None]) * hmf[..., None]
        rgb = rgb + hc; A = np.maximum(A, hmf)
    if mouth:
        r0 = float(np.interp(pad * S + 1, ys, rs)); ry = r0 * 0.2
        m = np.zeros((Hh, Wd), np.uint8); mo = np.zeros((Hh, Wd), np.uint8)
        cv2.ellipse(m, (int(cx), int(pad * S + 2)), (int(r0 * 0.9), int(ry * 0.9)), 0, 0, 360, 255, -1, cv2.LINE_AA)
        cv2.ellipse(mo, (int(cx), int(pad * S + 2)), (int(r0), int(ry)), 0, 0, 360, 255, -1, cv2.LINE_AA)
        mf, mof = m.astype(np.float32) / 255, mo.astype(np.float32) / 255
        rim = np.clip(mof - mf, 0, 1)
        rgb = rgb * (1 - mof[..., None]) + (base_ * 1.25 + 30) * rim[..., None] + (base_ * 0.2 + 4) * mf[..., None]
        A = np.maximum(A, mof)
    A = cv2.resize(A, (Wd // S, Hh // S), interpolation=cv2.INTER_AREA)
    rgb = oil(cv2.resize(np.clip(rgb, 0, 255), (Wd // S, Hh // S), interpolation=cv2.INTER_AREA), 3, A)
    return Spr(rgb, A, (pad + Rmax), Ht + pad)   # anchor = bottom centre

def plate(rx, ry):
    S = 2; pad = 10; Wd, Hh = (2 * rx + 2 * pad) * S, (2 * ry + 2 * pad) * S
    X = (np.arange(Wd, dtype=np.float32)[None] - Wd / 2) / (rx * S); Y = (np.arange(Hh, dtype=np.float32)[:, None] - Hh / 2) / (ry * S)
    rr = np.sqrt(X * X + Y * Y)
    a = np.clip((1 - rr) * rx * S / 2.0, 0, 1)
    v = 92 + 60 * np.exp(-((rr - 0.92) / 0.05) ** 2) - 30 * np.exp(-((rr - 0.62) / 0.05) ** 2) + 40 * (-X * 0.5 - Y * 0.3)
    v += 70 * np.exp(-((X + 0.3 + Y * 0.4) / 0.12) ** 2) * (rr < 0.6)
    rgb = np.stack([v * 1.0, v * 1.0, v * 0.93], -1)
    a = cv2.resize(a, (Wd // S, Hh // S), interpolation=cv2.INTER_AREA)
    rgb = oil(cv2.resize(np.clip(rgb, 0, 255), (Wd // S, Hh // S), interpolation=cv2.INTER_AREA), 3, a)
    return Spr(rgb, a, Wd / 2 / S, Hh / 2 / S)

def paste(img, sp, px, py, ang=0.0, sc=1.0, alpha=1.0, shadow=0.55, sdx=16, sdy=12, sblur=9, rgb=None):
    """Place sprite so its anchor lands on (px,py), rotated by ang degrees (ccw) around the anchor."""
    src = sp.rgb if rgb is None else rgb
    h, w = sp.a.shape
    M = cv2.getRotationMatrix2D((sp.ax, sp.ay), ang, sc)
    M[0, 2] += px - sp.ax; M[1, 2] += py - sp.ay
    c = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float32) @ M.T
    x0, y0 = int(math.floor(c[:, 0].min())) - 2, int(math.floor(c[:, 1].min())) - 2
    x1, y1 = int(math.ceil(c[:, 0].max())) + 2, int(math.ceil(c[:, 1].max())) + 2
    M2 = M.copy(); M2[0, 2] -= x0; M2[1, 2] -= y0
    ow, oh = x1 - x0, y1 - y0
    if ow <= 0 or oh <= 0: return
    a = cv2.warpAffine(sp.a, M2, (ow, oh), flags=cv2.INTER_LINEAR)
    c3 = cv2.warpAffine(src, M2, (ow, oh), flags=cv2.INTER_LINEAR)
    if shadow > 0:
        blend(img, x0 + sdx, y0 + sdy, INK, cv2.GaussianBlur(a, (0, 0), sblur) * shadow * alpha)
    blend(img, x0, y0, c3, a * alpha)

def stand(img, sp, px, by, alpha=1.0):
    """Standing vessel: contact + cast shadow to the lower right, then the sprite (anchor bottom centre)."""
    w = sp.a.shape[1]
    soft_ellipse(img, px + w * 0.28, by + 4, w * 0.55, 22, INK, 0.55 * alpha, blur=14)
    soft_ellipse(img, px, by, w * 0.4, 9, INK, 0.7 * alpha, blur=4)
    paste(img, sp, px, by, shadow=0, alpha=alpha)

def fly(img, x, y, ang=0, s=1.0):
    soft_ellipse(img, x + 4, y + 6, 13 * s, 5 * s, INK, 0.35, blur=3)
    for side in (-1, 1):
        soft_ellipse(img, x + side * 7 * s, y - 6 * s, 11 * s, 5 * s, (200, 196, 180), 0.35, blur=1, ang=ang + side * 30)
    soft_ellipse(img, x, y, 10 * s, 6 * s, (22, 20, 16), 0.95, blur=1, ang=ang)
    soft_ellipse(img, x - 8 * s, y - 1, 5 * s, 5 * s, (60, 20, 14), 0.9, blur=1)

def ribbon(img, x, y, t):
    """Orange silk bow tied around a bunch at (x,y)."""
    S = 2; w, h = 420, 340; m = {k: np.zeros((h * S, w * S), np.uint8) for k in ("body", "dark", "hl")}
    cx, cy = w * S // 2, h * S // 2 - 40
    for side in (-1, 1):  # loops
        c = (cx + side * 70 * S, cy - 10 * S)
        cv2.ellipse(m["body"], c, (78 * S, 46 * S), side * 18, 0, 360, 255, -1, cv2.LINE_AA)
        cv2.ellipse(m["dark"], c, (40 * S, 18 * S), side * 18, 0, 360, 255, -1, cv2.LINE_AA)
        cv2.ellipse(m["hl"], (c[0], c[1] - 18 * S), (52 * S, 12 * S), side * 18, 200, 340, 255, 5 * S, cv2.LINE_AA)
        sw = 10 * math.sin(t * 2.2 + side)  # tails sway
        pts = np.array([(cx + side * 14 * S, cy + 10 * S), (cx + side * (60 + sw) * S, cy + 150 * S),
                        (cx + side * (40 + sw) * S, cy + 170 * S), (cx + side * (24 + sw) * S, cy + 150 * S),
                        (cx - side * 6 * S, cy + 16 * S)], np.int32)
        cv2.fillPoly(m["body"], [pts], 255, cv2.LINE_AA)
        cv2.line(m["hl"], (cx + side * 10 * S, cy + 30 * S), (cx + side * int(38 + sw) * S, cy + 140 * S), 255, 3 * S, cv2.LINE_AA)
    cv2.ellipse(m["body"], (cx, cy), (26 * S, 30 * S), 0, 0, 360, 255, -1, cv2.LINE_AA)
    cv2.ellipse(m["hl"], (cx - 6 * S, cy - 8 * S), (10 * S, 12 * S), 0, 0, 360, 255, -1, cv2.LINE_AA)
    f = {k: cv2.resize(v.astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_AREA) for k, v in m.items()}
    blend(img, x - w // 2 + 12, y - h // 2 + 14, INK, cv2.GaussianBlur(f["body"], (0, 0), 6) * 0.5)
    blend(img, x - w // 2, y - h // 2, (226, 104, 18), f["body"])
    blend(img, x - w // 2, y - h // 2, (120, 40, 6), f["dark"] * f["body"] * 0.85)
    blend(img, x - w // 2, y - h // 2, (255, 214, 150), f["hl"] * 0.75)

# ---------------- canvas: backdrop, ledge, post, frame ----------------
def make_backdrop():
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    g = np.clip(Y / 1150, 0, 1)[..., None]
    img = np.array((18, 13, 9), np.float32) * (1 - g) + np.array((44, 31, 20), np.float32) * g
    d = np.sqrt(((X - 360) / 760) ** 2 + ((Y - 860) / 820) ** 2)
    img += np.array((86, 60, 32), np.float32) * np.exp(-d * d * 2.2)[..., None]
    # diagonal brush strokes
    rr = np.random.default_rng(3)
    q = rr.normal(0, 1, (H // 4, W // 4)).astype(np.float32)
    k = np.zeros((31, 31), np.float32); cv2.line(k, (0, 30), (30, 0), 1.0, 1); k /= k.sum()
    q = cv2.filter2D(q, -1, k); q = cv2.resize(q, (W, H), interpolation=cv2.INTER_CUBIC); q /= q.std() + 1e-6
    img *= (1 + 0.07 * q + 0.05 * fbm(H // 4, W // 4, 9, 5, 3).repeat(4, 0).repeat(4, 1))[..., None]
    # ledge top
    top = (Y >= LEDGE_B) & (Y < LEDGE_F)
    gx = np.clip(1 - X / 1300, 0.35, 1)
    st = fbm(H // 2, W // 2, 21, 5, 6).repeat(2, 0).repeat(2, 1)
    topc = np.array((132, 112, 86), np.float32)[None, None] * (gx * (0.88 + 0.08 * st))[..., None]
    topc *= (0.78 + 0.22 * np.clip((Y - LEDGE_B) / (LEDGE_F - LEDGE_B), 0, 1))[..., None]
    img = np.where(top[..., None], topc, img)
    # chamfer + front face
    ch = (Y >= LEDGE_F) & (Y < LEDGE_F + 12)
    img = np.where(ch[..., None], np.array((184, 160, 124), np.float32) * (gx * 0.95)[..., None], img)
    fr = Y >= LEDGE_F + 12
    vein = np.abs(fbm(H // 2, W // 2, 33, 5, 4)).repeat(2, 0).repeat(2, 1)
    fc = np.array((72, 61, 50), np.float32)[None, None] * (gx * (0.9 + 0.1 * st))[..., None]
    fc *= (1 - 0.35 * np.clip((Y - LEDGE_F) / 600, 0, 1))[..., None]
    fc *= (1 - 0.25 * np.exp(-vein * vein * 30))[..., None]
    img = np.where(fr[..., None], fc, img)
    # wall/ledge contact shadow + under-chamfer shadow
    img *= (1 - 0.45 * np.exp(-((Y - LEDGE_B) / 7) ** 2))[..., None]
    img *= (1 - 0.35 * np.exp(-np.clip(Y - LEDGE_F - 12, 0, None) / 16) * (Y > LEDGE_F + 12))[..., None]
    return oil(img, 5)

def make_post():
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    rr = np.random.default_rng(5)
    weave = np.sin(X * 2 * np.pi / 4.6) * np.sin(Y * 2 * np.pi / 4.6)
    tex = 1 + 0.028 * weave + 0.03 * cv2.GaussianBlur(rr.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.8)
    sub = cv2.Subdiv2D((0, 0, W + 200, H + 200))
    for _ in range(900): sub.insert((float(rr.uniform(1, W + 199)), float(rr.uniform(1, H + 199))))
    facets, _c = sub.getVoronoiFacetList([])
    em = np.zeros((H + 200, W + 200), np.uint8)
    for fct in facets:
        cv2.polylines(em, [np.array(fct, np.int32)], True, 255, 1, cv2.LINE_AA)
    em = em[100:H + 100, 100:W + 100].astype(np.float32) / 255
    dx = cv2.resize(rr.normal(0, 1, (H // 40, W // 40)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * 6
    dy = cv2.resize(rr.normal(0, 1, (H // 40, W // 40)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * 6
    em = cv2.remap(em, X + dx, Y + dy, cv2.INTER_LINEAR)
    vis = np.clip(0.5 + 0.8 * fbm(H // 4, W // 4, 43, 4, 3).repeat(4, 0).repeat(4, 1), 0, 1)
    crack = 1 - 0.16 * np.clip(em, 0, 1) * vis
    d = np.sqrt(((X - 500) / 760) ** 2 + ((Y - 900) / 1150) ** 2)
    vig = 1 - 0.42 * np.clip(d, 0, 1.3) ** 2
    post = (tex * crack * vig)[..., None] * np.array((1.0, 0.955, 0.85), np.float32)[None, None]
    return post.astype(np.float32)

def make_frame():
    rgb = np.zeros((H, W, 3), np.float32); a = np.zeros((H, W), np.float32)
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    dist = np.minimum(np.minimum(X, W - 1 - X), np.minimum(Y, H - 1 - Y))
    band = dist < FR
    p = np.clip(dist / FR, 0, 1)
    prof = 0.55 + 0.45 * np.sin(p * np.pi * 1.5 + 0.3)         # moulding profile
    lit = np.where(Y < H - X * H / W, np.where(X < Y * W / H, 1.05, 1.12), np.where(X < Y * W / H, 0.86, 0.78))
    g = np.array((222, 176, 84), np.float32) * (prof * lit)[..., None]
    beads = (np.abs(p - 0.74) < 0.13) * (0.7 + 0.3 * np.cos((X + Y) * 2 * np.pi / 14))
    g = g * (1 + 0.25 * beads[..., None])
    g *= (1 + 0.08 * fbm(H // 4, W // 4, 77, 4, 20).repeat(4, 0).repeat(4, 1))[..., None]
    rgb[band] = g[band]; a[band] = 1.0
    edge = (np.abs(dist - FR) < 1.5)
    rgb[edge] = (40, 26, 10); a[edge] = 1.0
    sh = np.clip(1 - (dist - FR) / 22, 0, 1) * (dist >= FR)
    rgb = np.where(band[..., None] | edge[..., None], rgb, np.array(INK, np.float32))
    a = np.maximum(a, sh * 0.55)
    return rgb, a

BACK = make_backdrop(); POST = make_post(); FRGB, FA = make_frame()
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
DLIGHT = np.sqrt((XX - 360) ** 2 + (YY - 820) ** 2)

# ---------------- props ----------------
JUG = lathe([(0, .5), (.05, .46), (.12, .44), (.26, .62), (.5, .98), (.75, .94), (.92, .7), (1, .64)], 160, 470,
            (128, 66, 30), (30, 14, 6), gloss=0.7, handle=True, seed=1)
POT = lathe([(0, .9), (.05, .86), (.2, .9), (.55, 1.0), (.85, .9), (1, .72)], 170, 330,
            (190, 98, 50), (46, 18, 8), gloss=0.9, handle=False, seed=2)
BOWL = lathe([(0, 1.0), (.1, .97), (.45, .88), (.8, .6), (1, .45)], 200, 190,
             (120, 136, 148), (24, 30, 38), gloss=0.6, seed=3)
PLATE = plate(250, 48)

def place_set(img, items, w_morph=None):
    """items: list of (L, wd, kind, seed, bend, tops, x, y, ang, [kind2]) -> paste; w_morph blends kind -> kind2."""
    for it in items:
        L, wd, kind, sd, bend, tops, x, y, ang = it[:9]
        sp = carrot(L, wd, kind, sd, bend, tops)
        rgb = None
        if len(it) > 9 and w_morph is not None:
            wv = w_morph(it) if callable(w_morph) else w_morph
            if wv > 0:
                sp2 = carrot(L, wd, it[9], sd, bend, tops); rgb = sp.rgb * (1 - wv) + sp2.rgb * wv
        paste(img, sp, x, y, ang, rgb=rgb)

def fan(kind, n, cx, cy, seed, L=600, wd=84, spread=6.5, ang0=-5.0, tops=1.0, kinds=None, kind2=None):
    r = np.random.default_rng(seed); out = []
    for k in range(n):
        kk = kinds[k] if kinds else kind
        Lk = int(L * r.uniform(0.86, 1.05)); wk = int(wd * r.uniform(0.85, 1.08))
        a = ang0 + (k - (n - 1) / 2) * spread + r.uniform(-1.5, 1.5)
        it = (Lk, wk, kk, seed * 31 + k, float(r.choice([-0.05, 0.04, 0.06])), tops,
              cx + r.uniform(-12, 12), cy + (k - (n - 1) / 2) * 10, a)
        out.append(it + ((kind2,) if kind2 else ()))
    return out

HOOK_SET = fan("purple", 6, 330, 1222, 7, L=580, wd=106, spread=6, kind2="orange")
TEASE_SET = [(620, 112, "orange", 501, 0.05, 1.0, 330, 1226, 2.0)]
ORIG_P = fan("purple", 3, 250, 1212, 11, L=520, wd=98, spread=8, ang0=-3)
ORIG_Y = fan("yellow", 3, 290, 1250, 12, L=500, wd=94, spread=8, ang0=6)
EU_SET = fan(None, 3, 120, 1236, 21, L=380, wd=78, spread=9, ang0=-4, tops=0.8, kinds=["purple", "yellow", "purple"])
CN_SET = fan(None, 3, 640, 1244, 22, L=360, wd=76, spread=9, ang0=8, tops=0.8, kinds=["yellow", "purple", "yellow"])
PAINT_SET = fan(None, 6, 300, 1228, 31, L=560, wd=98, spread=6, ang0=-3, kinds=["pale", "purple", "pale", "purple", "pale", "purple"])
OR_SET = [(560 + 10 * k, 94, "yellow", 600 + k, 0.04, 0.9, 210 + 26 * k, 1168 + 25 * k, -4.0 + 1.2 * k, "orange") for k in range(5)]
TW_SET = fan("orange", 5, 360, 1222, 41, L=600, wd=104, spread=7)

def build(typ, morph=0.0):
    L = BACK.copy()
    if typ == "hook":
        stand(L, JUG, 200, 1196)
        paste(L, PLATE, 700, 1206, shadow=0.35)
        place_set(L, HOOK_SET, morph)
        fly(L, 820, 1196, ang=-12)
    elif typ == "tease":
        place_set(L, TEASE_SET)
    elif typ == "origin":
        stand(L, JUG, 840, 1200)
    elif typ == "spread":
        stand(L, POT, 540, 1210)
    elif typ == "paint":
        stand(L, BOWL, 800, 1204)
        place_set(L, PAINT_SET)
    elif typ == "orange":
        paste(L, PLATE, 760, 1200, shadow=0.35)
    elif typ == "twist":
        paste(L, PLATE, 760, 1204, shadow=0.35)
        place_set(L, TW_SET)
        ribbon(L, 360, 1222, 0.0)
    return L

print("building paintings…", flush=True)
STATIC = {k: build(k) for k in ("hook", "tease", "origin", "spread", "paint", "orange", "twist")}
HOOK_ORANGE = build("hook", 1.0)

# ---------------- titles ----------------
_TM = {}
def tmask(text, size, kind="T"):
    k = (text, size, kind)
    if k not in _TM:
        f = {"T": FT, "S": FS, "I": FI}[kind](size); bb = f.getbbox(text, features=['lnum']); pad = 20
        im = Image.new("L", (bb[2] - bb[0] + 2 * pad, bb[3] - bb[1] + 2 * pad), 0)
        ImageDraw.Draw(im).text((pad - bb[0], pad - bb[1]), text, font=f, fill=255, features=['lnum'])
        m = np.asarray(im).astype(np.float32) / 255
        rr = np.random.default_rng(len(text) * 7 + size)
        rown = cv2.resize(rr.normal(0, 1, (max(2, m.shape[0] // 10), 1)).astype(np.float32), (1, m.shape[0]), interpolation=cv2.INTER_CUBIC)
        _TM[k] = (m, rown)
    return _TM[k]

def title(img, text, cx, cy, size, col=LEAD, p=1.0, kind="T", maxw=940, a=1.0):
    """Painted title: brush-wipe reveal (p 0..1), warm gradient fill, impasto edge light, dark cast shadow."""
    while size > 30:
        m, rown = tmask(text, size, kind)
        if m.shape[1] - 40 <= maxw: break
        size -= 6
    m, rown = tmask(text, size, kind)
    h, w = m.shape
    if p < 1:
        xs = np.arange(w, dtype=np.float32)[None]
        edge = p * (w + 120) - 60 + rown * 26
        m = m * np.clip((edge - xs) / 34, 0, 1)
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    blend(img, x0 + 5, y0 + 8, INK, cv2.GaussianBlur(m, (0, 0), 7) * 0.85 * a)
    gy = np.linspace(1.08, 0.86, h, dtype=np.float32)[:, None, None]
    fill = np.clip(np.array(col, np.float32)[None, None] * gy, 0, 255)
    fill = np.broadcast_to(fill, (h, w, 3)).copy()
    blend(img, x0, y0, fill, m * a)
    hl = np.clip(m - np.roll(m, 3, 0), 0, 1)
    blend(img, x0, y0, (255, 250, 236), hl * 0.45 * a)

def wt(ln, k):
    k = min(k, ln["_w1"] - ln["_w0"] - 1)
    return words[ln["_w0"] + k][1] - ln["_s"]

def pin(lt, t0, d=0.32):
    return 1.0 if t0 <= -1 else seq(lt, t0, d)

# ---------------- scenes (dynamic part) ----------------
def drop(img, it, lt, t0, h=520):
    if lt < t0: return
    u = seq(lt, t0, 0.42)
    dy = -(1 - eout(u)) * h - 26 * math.sin(math.pi * seq(lt, t0 + 0.42, 0.22)) * (u >= 1)
    L, wd, kind, sd, bend, tops, x, y, ang = it[:9]
    paste(img, carrot(L, wd, kind, sd, bend, tops), x, y + dy, ang + (1 - u) * 14, shadow=0.55 * (0.4 + 0.6 * u), sdy=int(12 - dy * 0.15))

def sc_hook(img, ln, lt, dur, full):
    title(img, "CARROTS", 540, 270, 176, LEAD, 1 if full else pin(lt, 0.0))
    title(img, "USED TO BE", 540, 410, 104, LEAD, 1 if full else pin(lt, 0.15))
    title(img, "PURPLE.", 540, 565, 200, LILAC, 1 if full else pin(lt, 0.3))

def sc_tease(img, ln, lt, dur, full):
    title(img, "WHO MADE", 540, 280, 140, LEAD, pin(lt, 0.0))
    title(img, "THEM", 540, 410, 120, LEAD, pin(lt, 0.12))
    title(img, "ORANGE?", 540, 570, 190, ORANGE, pin(lt, wt(ln, 3) - 0.1))
    if lt > wt(ln, 4) - 0.1:
        title(img, "wait for the twist", 540, 730, 72, GOLD, pin(lt, wt(ln, 4) - 0.1), kind="I")

def sc_origin(img, ln, lt, dur, full):
    kp, ky = wt(ln, 10), wt(ln, 12)
    a1 = 1 - seq(lt, kp - 0.25, 0.2)
    if a1 > 0:
        title(img, "THE FIRST", 540, 300, 130, LEAD, pin(lt, 0.0), a=a1)
        title(img, "FARMED CARROTS", 540, 440, 112, LEAD, pin(lt, 0.2), a=a1)
    if lt > kp - 0.1:
        title(img, "PURPLE", 540, 320, 196, LILAC, pin(lt, kp - 0.1))
    if lt > ky - 0.1:
        title(img, "& YELLOW", 540, 490, 150, SAFFRON, pin(lt, ky - 0.1))
    if lt > wt(ln, 6) - 0.1:
        title(img, "FROM AROUND AFGHANISTAN", 540, 630, 54, GOLD, pin(lt, wt(ln, 6) - 0.1, 0.5), kind="S")
    for j, it in enumerate(ORIG_P): drop(img, it, lt, wt(ln, 3) - 0.1 + j * 0.25)
    for j, it in enumerate(ORIG_Y): drop(img, it, lt, ky - 0.15 + j * 0.1)

def sc_spread(img, ln, lt, dur, full):
    u = eout(seq(lt, 0.0, 1.0))
    yr = int(1000 + 300 * u)
    title(img, "AD", 540, 210, 70, GOLD, 1.0, kind="S")
    title(img, f"{yr}s" if u >= 1 else f"{yr}", 540, 380, 220, GOLD, pin(lt, 0.0, 0.25))
    ke, kc = wt(ln, 9), wt(ln, 11)
    if lt > ke - 0.1: title(img, "EUROPE", 300, 590, 92, LEAD, pin(lt, ke - 0.1), kind="S")
    if lt > kc - 0.1: title(img, "CHINA", 790, 590, 92, LEAD, pin(lt, kc - 0.1), kind="S")
    for it, k0, sgn in ((EU_SET, ke, -1), (CN_SET, kc, 1)):
        if lt < k0 - 0.2: continue
        dx = sgn * (1 - eout(seq(lt, k0 - 0.2, 0.4))) * 700
        for x in it:
            L, wd, kind, sd, bend, tops, xx, yy, ang = x
            paste(img, carrot(L, wd, kind, sd, bend, tops), xx + dx, yy, ang)

def sc_paint(img, ln, lt, dur, full):
    title(img, "STILL IN", 540, 290, 120, LEAD, pin(lt, 0.0))
    title(img, "OLD PAINTINGS", 540, 420, 128, LEAD, pin(lt, 0.15))
    title(img, "DUTCH MARKET SCENES", 540, 545, 54, GOLD, pin(lt, wt(ln, 1), 0.5), kind="S")
    kp, ky = wt(ln, 7), wt(ln, 9)
    if lt > kp - 0.1: title(img, "PURPLE", 330, 700, 96, LILAC, pin(lt, kp - 0.1), kind="S")
    if lt > ky - 0.1: title(img, "PALE YELLOW", 750, 700, 86, (246, 230, 170), pin(lt, ky - 0.1), kind="S")
    fx = 640 + 60 * lt; fly(img, fx, 1180 + 6 * math.sin(lt * 9), ang=-8, s=0.9)

def sc_orange(img, ln, lt, dur, full):
    title(img, "1600s", 540, 360, 236, GOLD, pin(lt, 0.0, 0.25))
    if lt > wt(ln, 4) - 0.1: title(img, "THE NETHERLANDS", 540, 560, 74, LEAD, pin(lt, wt(ln, 4) - 0.1, 0.45), kind="S")
    k0 = wt(ln, 6)
    def w(it): return eout(seq(lt, k0 + (it[3] - 600) * 0.16, 0.35))
    place_set(img, OR_SET, w)
    gl = sum(math.sin(math.pi * seq(lt, k0 + k * 0.16, 0.35)) for k in range(5)) / 2.5
    if gl > 0.01: soft_ellipse(img, 480, 1220, 420, 90, (255, 150, 40), 0.16 * min(1, gl), blur=40)
    if lt > wt(ln, 8) - 0.1: title(img, "ORANGE", 540, 720, 128, ORANGE, pin(lt, wt(ln, 8) - 0.1))

def sc_twist(img, ln, lt, dur, full):
    ribbon(img, 360, 1222, lt)
    kp = wt(ln, 8)
    title(img, "ORANGE WAS", 540, 280, 118, ORANGE, pin(lt, 0.0))
    title(img, "THE DUTCH ROYAL", 540, 410, 104, LEAD, pin(lt, wt(ln, 3) - 0.1))
    title(img, "FAMILY'S COLOR", 540, 530, 104, LEAD, pin(lt, wt(ln, 5) - 0.1))
    if lt > kp - 0.1:
        title(img, "probably just a", 540, 660, 70, GOLD, pin(lt, kp - 0.1), kind="I")
        title(img, "COINCIDENCE", 540, 770, 118, LEAD, pin(lt, wt(ln, 10) - 0.1))

def click_at(ln):
    return wt(ln, 2) - 0.02 if "_w0" in ln else ln["scene"].get("click_at", 0.45)

def switch(img, lt, ca):
    on = eout(seq(lt, ca, 0.3))
    cx, cy, hw, hh = 540, 470, 300, 62
    m = np.zeros((2 * hh + 40, 2 * hw + 40), np.float32); ox, oy = cx - hw - 20, cy - hh - 20
    cv2.rectangle(m, (20 + hh, 20), (20 + 2 * hw - hh, 20 + 2 * hh), 1.0, -1)
    cv2.circle(m, (20 + hh, 20 + hh), hh, 1.0, -1, cv2.LINE_AA); cv2.circle(m, (20 + 2 * hw - hh, 20 + hh), hh, 1.0, -1, cv2.LINE_AA)
    ring = cv2.subtract(cv2.dilate(m, np.ones((15, 15), np.uint8)), m)
    blend(img, ox + 6, oy + 10, INK, cv2.GaussianBlur(cv2.dilate(m, np.ones((15, 15), np.uint8)), (0, 0), 8) * 0.8)
    blend(img, ox, oy, (16, 10, 8), m * 0.92)
    # fill purple -> orange up to the knob
    kx = cx - hw + hh + (2 * hw - 2 * hh) * on
    if on > 0:
        f = m.copy(); f[:, int(kx - ox):] = 0
        g = np.linspace(0, 1, m.shape[1], dtype=np.float32)[None, :, None]
        colf = np.array((118, 40, 124), np.float32) * (1 - g) + np.array((244, 120, 24), np.float32) * g
        blend(img, ox, oy, np.broadcast_to(colf, m.shape + (3,)).copy(), f * 0.95)
    gy = np.linspace(1.15, 0.7, m.shape[0], dtype=np.float32)[:, None, None]
    blend(img, ox, oy, np.broadcast_to(np.array(GOLD, np.float32) * gy, m.shape + (3,)).copy(), ring)
    sp = carrot(230, 76, "purple", 901, 0.03, 0.5); sp2 = carrot(230, 76, "orange", 901, 0.03, 0.5)
    paste(img, sp, kx - 140, cy - 8 * math.sin(on * math.pi), 0, rgb=sp.rgb * (1 - on) + sp2.rgb * on, shadow=0.7)
    title(img, "FAKE", 230, 330, 110, LILAC, 1.0, a=1 - 0.55 * on)
    title(img, "TRUE", 850, 330, 110, ORANGE, 1.0, a=0.45 + 0.55 * on)

# ---------------- narration + music ----------------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32); tt = np.arange(n) / SR
D3 = 146.83
def hpsi(at, semi, g=0.05, dur=1.3, base=D3 * 2):
    f = base * 2 ** (semi / 12); x = np.arange(int(dur * SR)) / SR
    s = np.zeros_like(x)
    for h in range(1, 11):
        s += np.sin(2 * np.pi * f * h * (1 + 0.0004 * h * h) * x) * np.exp(-x * (2.2 + 1.4 * h)) / h ** 0.75
    s[:60] *= np.linspace(0, 1, 60)
    place(music, at, s.astype(np.float32), g)
def gamba(a0, a1, semi, g=0.05):
    i0, i1 = int(a0 * SR), min(n, int(a1 * SR))
    if i1 <= i0: return
    x = np.arange(i1 - i0) / SR; f = D3 / 2 * 2 ** (semi / 12)
    s = sum(np.sin(2 * np.pi * f * h * x + 0.3 * np.sin(2 * np.pi * 5 * x)) / h for h in range(1, 6))
    env = np.minimum(1, x / 0.15) * np.minimum(1, (x[-1] - x + 1e-3) / 0.2)
    music[i0:i1] += (s * env * g).astype(np.float32)
def thud(at, g=0.25):
    x = np.arange(int(0.5 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (52 + 40 * np.exp(-x * 25)) * x) * np.exp(-x * 9)).astype(np.float32), g)
# D minor: Dm Gm C F Bb Gm A Dm (semitones from D)
PROG = [(0, [0, 3, 7]), (5, [5, 8, 12]), (-2, [-2, 2, 5]), (3, [3, 7, 10]), (-4, [-4, 0, 3]), (5, [5, 8, 12]), (7, [7, 11, 14]), (0, [0, 3, 7])]
BPM = 96; BEAT = 60 / BPM; BAR = 4 * BEAT
for bi in range(int(total / BAR) + 1):
    root, ch = PROG[bi % len(PROG)]; t0 = bi * BAR
    gamba(t0, t0 + BAR, root if root <= 3 else root - 12, 0.035)
    pat = [ch[0], ch[1], ch[2], ch[0] + 12, ch[2], ch[1], ch[2], ch[0] + 12]
    for k, sm in enumerate(pat):
        if t0 + k * BEAT / 2 < total - 0.3: hpsi(t0 + k * BEAT / 2, sm, 0.04 if k % 2 else 0.055)
hook_hit(music, 0.34); hpsi(0.0, 0, 0.09); hpsi(0.0, 7, 0.06); hpsi(0.0, 12, 0.05)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]
    if i > 0:
        whoosh(music, s0, 0.09, 0.45); thud(s0, 0.16); hpsi(s0, 12, 0.05); hpsi(s0 + 0.04, 19, 0.035)
    if ln["scene"]["type"] == "end":
        c = s0 + click_at(ln); thud(c, 0.3)
        for j, sm in enumerate((0, 4, 7, 12, 16, 19, 24)): hpsi(c + j * 0.06, sm, 0.06)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.45)

SCN = {"hook": sc_hook, "tease": sc_tease, "origin": sc_origin, "spread": sc_spread, "paint": sc_paint,
       "orange": sc_orange, "twist": sc_twist}

# ---------------- captions ----------------
groups = caption_groups(words, 3)
CAP_Y = 1610
_CM = {}
def cmask(w, size):
    k = (w, size)
    if k not in _CM:
        f = FT(size); bb = f.getbbox(w, features=['lnum']); pad = 14
        im = Image.new("L", (bb[2] - bb[0] + 2 * pad, int(size * 1.25) + 2 * pad), 0)
        ImageDraw.Draw(im).text((pad - bb[0], pad + size * 0.95), w, font=f, fill=255, anchor="ls", features=['lnum'])
        m = np.asarray(im).astype(np.float32) / 255
        o = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        _CM[k] = (m, o, f.getlength(w, features=['lnum']))
    return _CM[k]
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0].upper() for i in g]; size = 92
    while sum(cmask(w, size)[2] for w in ws) + 26 * (len(ws) - 1) > 960 and size > 50: size -= 4
    wl = [cmask(w, size)[2] for w in ws]
    x = (W - sum(wl) - 26 * (len(ws) - 1)) / 2
    for i, w, ww in zip(g, ws, wl):
        m, o, _ = cmask(w, size); act = words[i][1] <= t < words[i][2]
        x0, y0 = int(x) - 14, int(CAP_Y - size * 0.62) - 14
        blend(img, x0 + 4, y0 + 7, (0, 0, 0), cv2.GaussianBlur(o, (0, 0), 5) * 0.7)
        blend(img, x0, y0, INK, o)
        blend(img, x0, y0, ORANGE if act else LEAD, m)
        x += ww + 26

# ---------------- frame ----------------
def painting(t, i, lt, full=False):
    ln = spec["lines"][i]; typ = ln["scene"]["type"]; dur = ln["_se"] - ln["_s"]
    if typ == "end":
        ca = click_at(ln); w = eout(seq(lt, ca, 0.45))
        img = STATIC["hook"] * (1 - w) + HOOK_ORANGE * w if w > 0 else STATIC["hook"].copy()
    else:
        img = STATIC[typ].copy()
    zoom = 1 + 0.035 * min(1.0, lt / max(dur, 0.1))
    if typ == "tease":
        rad = 720 - 260 * eout(seq(lt, 0.2, 1.2))
        d = np.sqrt((XX - 640) ** 2 + ((YY - 1150) * 1.3) ** 2)
        img *= (0.22 + 0.78 * np.clip(1 - (d - rad) / 260, 0, 1))[..., None]
    if zoom > 1.001:
        M = cv2.getRotationMatrix2D((420, 1000), 0, zoom)
        img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if typ == "end":
        ca = click_at(ln); switch(img, lt, ca)
        if lt > ca + 0.35: title(img, "FOLLOW FOR MORE", 600, 640, 68, GOLD, pin(lt, ca + 0.35, 0.4), kind="S")
    else:
        SCN[typ](img, ln, lt, dur, full)
    return img

_HOOK0 = {}
def frame_img(t):
    lines = spec["lines"]; ln = active_line(spec, t, lead=0.0) or lines[0]; i = lines.index(ln)
    lt = max(0.0, t - ln["_s"]) if i else t
    img = painting(t, i, lt, full=(i == 0))
    # light iris on cuts
    if i > 0:
        rr = eout(seq(lt, 0.0, 0.4)) * 2400
        if rr < 2399: img *= np.clip((rr - DLIGHT) / 300 + 0.04, 0.04, 1)[..., None]
    if i + 1 < len(lines):
        k = seq(t, lines[i + 1]["_s"] - 0.14, 0.14)
        if k > 0: img *= (1 - 0.75 * k)
    img = img * POST
    caption(img, t)
    y = H - FR - 26; pw = (W - 2 * FR - 80) * t / total
    m = np.zeros((10, W), np.float32); cv2.line(m, (FR + 40, 5), (W - FR - 40, 5), 1.0, 2, cv2.LINE_AA)
    blend(img, 0, y - 5, (255, 236, 190), m * 0.18)
    if pw > 1:
        m[:] = 0; cv2.line(m, (FR + 40, 5), (int(FR + 40 + pw), 5), 1.0, 4, cv2.LINE_AA); blend(img, 0, y - 5, GOLD, m)
        soft_ellipse(img, FR + 40 + pw, y, 7, 7, (255, 244, 214), 1.0, blur=1)
    blend(img, 0, 0, FRGB, FA)
    return img

def frame(t, fi):
    img = frame_img(t)
    if t > total - 0.4:
        if "h" not in _HOOK0: _HOOK0["h"] = frame_img(0.0)
        a = ease((t - (total - 0.4)) / 0.4); img = img * (1 - a) + _HOOK0["h"] * a
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
