"""Day 67 — TELEGRAPH ENGRAVING style (the fax machine is older than the telephone).
A Victorian electro-chemical printing telegraph: the picture is a cream sheet held between brass rollers in a
mahogany cabinet, and every scene is a LINE ENGRAVING (tone -> horizontal engraved lines that swell with darkness,
cross-hatching in the deepest shadows, lines bending around cylinders) in Prussian-blue ink with oxblood rubber stamps.
Scene cuts are printed line by line by a brass stylus carriage sweeping down the sheet (fresh rows darken as they
"develop"); captions run on cream ticker tape. Music: clockwork tick-tock, music-box melody, telegraph clatter.
Usage: python3 engine/styles/day67_telegraph.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]
_fc = {}
def _f(name, s):
    k = (name, int(s))
    if k not in _fc: _fc[k] = ImageFont.truetype(f"{FONTS}/{name}", max(8, int(s)))
    return _fc[k]
ABRIL = lambda s: _f("AbrilFatface-Regular.ttf", s)
FELL = lambda s: _f("IMFeENit28P.ttf", s)
CIN = lambda s: _f("Cinzel[wght].ttf", s)
TAPE = lambda s: _f("CourierPrime-Bold.ttf", s)

INK = np.array([20, 32, 66], np.float32); PAPER = np.array([238, 228, 204], np.float32)
RED = np.array([164, 36, 30], np.float32)
PX0, PY0, PW, PH = 60, 150, 960, 1320
rng = np.random.default_rng(67)

# ---------- static textures ----------
def _lowfreq(h, w, cell, amp, seed):
    r = np.random.default_rng(seed); s = r.normal(128, 50, (max(2, h // cell), max(2, w // cell))).clip(0, 255).astype(np.uint8)
    return (np.asarray(Image.fromarray(s).resize((w, h), Image.BICUBIC), np.float32) - 128) / 128 * amp
PTEX = (_lowfreq(PH, PW, 40, 7, 1) + rng.normal(0, 3.5, (PH, PW)))[..., None]
yy, xx = np.mgrid[0:PH, 0:PW].astype(np.float32)
_vig = (((xx - PW / 2) / (PW / 2)) ** 2 + ((yy - PH / 2) / (PH / 2)) ** 2)
PVIG = (1 - 0.09 * np.clip(_vig - 0.5, 0, 1))[..., None]
WOB = 1.2 * np.sin(xx / 41.0 + yy / 97.0) + 0.6 * np.sin(xx / 13.0 + 1.3)
INKNOISE = 0.86 + 0.14 * np.clip(_lowfreq(PH, PW, 6, 1, 2) * 0.5 + 0.5, 0, 1)

def brass_grad(h, w, vertical=True, dark=(92, 62, 22), lite=(236, 196, 116)):
    u = np.linspace(0, 1, h if vertical else w)
    prof = 0.35 + 0.65 * np.sin(np.pi * np.clip(u * 1.1 - 0.05, 0, 1)) ** 0.7
    prof = prof + 0.25 * np.exp(-((u - 0.28) / 0.07) ** 2)
    col = np.array(dark, np.float32)[None] + (np.array(lite, np.float32) - np.array(dark, np.float32))[None] * np.clip(prof, 0, 1.2)[:, None]
    col = col.clip(0, 255)
    return np.repeat(col[:, None, :], w, 1) if vertical else np.repeat(col[None, :, :], h, 0)

def build_bg():
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    lf = _lowfreq(H, W, 90, 1, 5)
    grain = np.sin(X * 0.045 + lf * 5 + np.sin(Y * 0.004) * 3) * 0.5 + 0.5
    fine = _lowfreq(H, W, 3, 1, 6)
    base = np.array([62, 28, 18], np.float32); hi = np.array([104, 52, 30], np.float32)
    img = base + (hi - base) * (grain[..., None] ** 2 * 0.8 + 0.1 * fine[..., None])
    img *= (1 - 0.35 * np.clip((((X - W / 2) / W) ** 2 + ((Y - H / 2) / H) ** 2) * 2.2, 0, 1))[..., None]
    img = img.clip(0, 255)
    # recessed bed under the paper
    img[PY0 - 26:PY0 + PH + 26, PX0 - 26:PX0 + PW + 26] *= 0.45
    # brass bezel strips left/right
    for x0 in (PX0 - 44, PX0 + PW + 18):
        img[PY0 - 40:PY0 + PH + 40, x0:x0 + 26] = brass_grad(PH + 80, 26, vertical=False)
    # brass nameplate bottom
    py0, py1, px0, px1 = 1755, 1855, 150, W - 150
    img[py0:py1, px0:px1] = brass_grad(py1 - py0, px1 - px0) * 0.92
    im = Image.fromarray(img.astype(np.uint8)); d = ImageDraw.Draw(im)
    d.rectangle([px0, py0, px1 - 1, py1 - 1], outline=(70, 46, 16), width=3)
    d.rectangle([px0 + 10, py0 + 10, px1 - 11, py1 - 11], outline=(120, 86, 34), width=2)
    for sx in (px0 + 26, px1 - 26):
        d.ellipse([sx - 11, (py0 + py1) / 2 - 11, sx + 11, (py0 + py1) / 2 + 11], fill=(150, 112, 48), outline=(70, 46, 16), width=2)
        d.line([(sx - 8, (py0 + py1) / 2 - 3), (sx + 8, (py0 + py1) / 2 + 3)], fill=(70, 46, 16), width=3)
    d.text((W / 2, py0 + 36), "S.F. ELECTRIC PRINTING TELEGRAPH", font=CIN(34), fill=(64, 40, 12), anchor="mm")
    d.text((W / 2, py0 + 72), "No. 67  ·  SOUNDS FAKE & CO.", font=CIN(24), fill=(84, 56, 20), anchor="mm")
    # progress groove
    d.rounded_rectangle([40, H - 26, W - 40, H - 12], 7, fill=(30, 14, 8))
    return np.asarray(im, np.float32)
BG = build_bg()

def build_rollers():
    """RGBA overlay: top and bottom brass rollers that the sheet runs between, with their shadows."""
    ov = np.zeros((H, W, 4), np.float32)
    for (y0, h) in ((PY0 - 52, 64), (PY0 + PH - 12, 64)):
        x0, x1 = 14, W - 14
        ov[y0:y0 + h, x0:x1, :3] = brass_grad(h, x1 - x0, dark=(70, 44, 14), lite=(240, 204, 128))
        ov[y0:y0 + h, x0:x1, 3] = 1
        # end caps
        for cx in (x0, x1 - 22):
            ov[y0 - 6:y0 + h + 6, cx:cx + 22, :3] = brass_grad(h + 12, 22, vertical=False, dark=(60, 38, 12), lite=(200, 160, 90))
            ov[y0 - 6:y0 + h + 6, cx:cx + 22, 3] = 1
        # soft shadow on the paper
        sy = y0 + h if y0 < PY0 else y0 - 18
        for k in range(18):
            yy_ = sy + k if y0 < PY0 else sy + k
            a = (1 - k / 18) * 0.35 if y0 < PY0 else (k / 18) * 0.35
            ov[yy_, PX0:PX0 + PW, 3] = np.maximum(ov[yy_, PX0:PX0 + PW, 3], a)
    return ov
ROLL = build_rollers()
ROLL_A = ROLL[..., 3:4]; ROLL_RGB = ROLL[..., :3]

# ---------- engraving layer ----------
class Layer:
    def __init__(self):
        self.tone = np.zeros((PH, PW), np.float32); self.bend = np.zeros((PH, PW), np.float32)
        self.ink = Image.new("L", (PW, PH)); self.red = Image.new("L", (PW, PH)); self.erase = Image.new("L", (PW, PH))
        self.flat = Image.new("L", (PW, PH))
        self.di, self.dr, self.de, self.df = (ImageDraw.Draw(x) for x in (self.ink, self.red, self.erase, self.flat))

def tshape(L, kind, geo, base, gx=0.0, gy=0.0, sph=0.0, cyl=0.0, bend=0.0, r=0):
    """Shade a shape into the tone field. kind: ell / rect / rrect / poly. gx, gy: linear light gradient;
    sph: darker toward the rim (sphere); cyl: darker toward the left/right edges (cylinder); bend: engraved lines arc."""
    if kind == "poly":
        xs = [p[0] for p in geo]; ys = [p[1] for p in geo]; box = [min(xs), min(ys), max(xs), max(ys)]
    else: box = list(geo)
    x0, y0, x1, y1 = int(math.floor(box[0])), int(math.floor(box[1])), int(math.ceil(box[2])) + 1, int(math.ceil(box[3])) + 1
    bw, bh = x1 - x0, y1 - y0
    if bw < 2 or bh < 2: return
    m = Image.new("L", (bw * 2, bh * 2)); d = ImageDraw.Draw(m)
    sh = lambda p: ((p[0] - x0) * 2, (p[1] - y0) * 2)
    if kind == "ell": d.ellipse([sh(box[:2]), sh(box[2:])], fill=255)
    elif kind == "rect": d.rectangle([sh(box[:2]), sh(box[2:])], fill=255)
    elif kind == "rrect": d.rounded_rectangle([sh(box[:2]), sh(box[2:])], r * 2, fill=255)
    else: d.polygon([sh(p) for p in geo], fill=255)
    m = np.asarray(m.resize((bw, bh), Image.BILINEAR), np.float32) / 255
    nx = np.linspace(-1, 1, bw, dtype=np.float32)[None, :]; ny = np.linspace(-1, 1, bh, dtype=np.float32)[:, None]
    val = base + gx * nx + gy * ny + sph * (nx ** 2 + ny ** 2) + cyl * nx ** 2
    val = np.clip(val, 0, 1) * np.ones_like(m)
    cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(PW, x1), min(PH, y1)
    if cx1 <= cx0 or cy1 <= cy0: return
    sl = (slice(cy0 - y0, cy1 - y0), slice(cx0 - x0, cx1 - x0)); mm = m[sl]
    T = L.tone[cy0:cy1, cx0:cx1]; T[:] = T * (1 - mm) + val[sl] * mm
    B = L.bend[cy0:cy1, cx0:cx1]
    if bend: B[:] = B * (1 - mm) + (bend * np.sqrt(np.clip(1 - nx ** 2, 0, 1)) * np.ones_like(m))[sl] * mm
    else: B[:] = B * (1 - mm)

def engrave(L):
    T = np.maximum(L.tone, np.asarray(L.flat, np.float32) / 255)
    P = 8.0
    ph = (yy + WOB + L.bend) % P
    dist = np.abs(ph - P / 2)
    half = np.clip(T, 0, 1) ** 0.9 * P * 0.52
    cov = np.clip(half - dist + 0.6, 0, 1) * (T > 0.03)
    T2 = np.clip((T - 0.58) / 0.42, 0, 1)                                    # cross-hatch in deep shadow
    dist2 = np.abs((xx + 0.8 * np.sin(yy / 23.0)) % 9.0 - 4.5)
    cov = np.maximum(cov, np.clip(T2 * 9 * 0.36 - dist2 + 0.6, 0, 1) * (T2 > 0.02))
    return cov

def compose(L):
    cov = engrave(L)
    cov = np.maximum(cov, np.asarray(L.ink, np.float32) / 255) * (1 - np.asarray(L.erase, np.float32) / 255)
    cov = (cov * INKNOISE)[..., None]
    red = (np.asarray(L.red, np.float32) / 255 * 0.92)[..., None]
    pap = (PAPER + PTEX) * PVIG
    out = pap * (1 - cov) + INK * cov
    out = out * (1 - red) + (RED + PTEX * 0.6) * red
    return out

# ---------- drawing helpers ----------
def fit(d, s, font, size, maxw):
    while d.textlength(s, font=font(size)) > maxw and size > 20: size -= 2
    return font(size)
def title(L, s, y, size, maxw=900, shadow=True, red=False):
    f = fit(L.di, s, ABRIL, size, maxw)
    if shadow: L.df.text((PW / 2 + 7, y + 7), s, font=f, fill=150, anchor="mm")   # hatched drop shadow
    (L.dr if red else L.di).text((PW / 2, y), s, font=f, fill=255, anchor="mm")
    if red: L.de.text((PW / 2, y), s, font=f, fill=0, anchor="mm")
    return f
def label(L, s, xy, size, anchor="mm", font=FELL, layer="ink"):
    getattr(L, {"ink": "di", "red": "dr"}[layer]).text(xy, s, font=font(size), fill=255, anchor=anchor)
def rule(L, y, x0=60, x1=None, double=True):
    x1 = PW - 60 if x1 is None else x1
    L.di.line([(x0, y), (x1, y)], fill=255, width=3)
    if double: L.di.line([(x0, y + 8), (x1, y + 8)], fill=255, width=1)
    cx = (x0 + x1) / 2; L.di.polygon([(cx - 14, y + 4), (cx, y - 8), (cx + 14, y + 4), (cx, y + 16)], fill=255)

def stamp(L, s, cx, cy, size, ang, u, sub=None, knock=False):
    """oxblood rubber stamp that slams in (u: 0..1 progress), with rough uneven inking"""
    if u <= 0: return
    sc = 1 + 0.9 * (1 - eout(min(1, u / 0.35)))
    f = ABRIL(size * sc); tw = L.dr.textlength(s, font=f)
    w, h = int(tw + 70 * sc), int(size * sc * 1.25 + (size * 0.45 * sc if sub else 0) + 30)
    im = Image.new("L", (w, h)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([5, 5, w - 6, h - 6], 14, outline=255, width=max(4, int(9 * sc)))
    d.rounded_rectangle([18, 18, w - 19, h - 19], 8, outline=255, width=max(2, int(3 * sc)))
    d.text((w / 2, (h - (size * 0.45 * sc if sub else 0)) / 2 + 4), s, font=f, fill=255, anchor="mm")
    if sub: d.text((w / 2, h - size * 0.42 * sc), sub, font=CIN(size * 0.3 * sc), fill=255, anchor="mm")
    a = np.asarray(im, np.float32) * (0.75 + 0.25 * np.clip(np.random.default_rng(len(s)).normal(0.7, 0.35, (h, w)), 0, 1))
    im = Image.fromarray(a.clip(0, 255).astype(np.uint8)).rotate(ang, resample=Image.BICUBIC, expand=True)
    if knock:
        k = Image.new("L", (w, h)); ImageDraw.Draw(k).rounded_rectangle([2, 2, w - 3, h - 3], 16, fill=255)
        k = k.rotate(ang, resample=Image.BICUBIC, expand=True); bx, by = int(cx - k.width / 2), int(cy - k.height / 2)
        L.erase.paste(Image.fromarray(np.maximum(np.asarray(L.erase.crop((bx, by, bx + k.width, by + k.height))), np.asarray(k))), (bx, by))
    L.red.paste(Image.fromarray(np.maximum(np.asarray(L.red.crop((int(cx - im.width / 2), int(cy - im.height / 2), int(cx - im.width / 2) + im.width, int(cy - im.height / 2) + im.height))), np.asarray(im))), (int(cx - im.width / 2), int(cy - im.height / 2)))

def fax_machine(L, cx, by, s, ang, printed=0.0):
    """Bain-style pendulum printing telegraph: wooden base, brass columns, clock dial, swinging pendulum."""
    top = by - 520 * s
    tshape(L, "rect", (cx - 200 * s, by - 95 * s, cx + 200 * s, by), 0.42, gx=0.12, gy=0.15)
    tshape(L, "poly", [(cx - 200 * s, by - 95 * s), (cx + 200 * s, by - 95 * s), (cx + 175 * s, by - 125 * s), (cx - 175 * s, by - 125 * s)], 0.12, gx=0.06)
    L.di.rectangle([cx - 200 * s, by - 95 * s, cx + 200 * s, by], outline=255, width=max(2, int(4 * s)))
    L.di.polygon([(cx - 200 * s, by - 95 * s), (cx + 200 * s, by - 95 * s), (cx + 175 * s, by - 125 * s), (cx - 175 * s, by - 125 * s)], outline=255, width=max(2, int(3 * s)))
    for k in range(3): L.di.line([(cx - 170 * s, by - (65 - k * 22) * s), (cx + 170 * s, by - (65 - k * 22) * s)], fill=255, width=1)
    # sheet on the platform, printing rows
    sx0, sx1, sy0, sy1 = cx - 110 * s, cx + 110 * s, by - 123 * s, by - 100 * s
    L.de.polygon([(sx0 + 6 * s, sy1), (sx1 - 6 * s, sy1), (sx1, sy0), (sx0, sy0)], fill=255)
    L.di.polygon([(sx0 + 6 * s, sy1), (sx1 - 6 * s, sy1), (sx1, sy0), (sx0, sy0)], outline=255, width=2)
    for k in range(int(printed * 5)):
        yk = sy0 + (k + 0.6) * (sy1 - sy0) / 5.4; L.di.line([(sx0 + 14 * s, yk), (sx0 + 14 * s + (sx1 - sx0 - 28 * s) * (0.5 + 0.5 * math.sin(k * 2.1) ** 2), yk)], fill=255, width=max(1, int(2 * s)))
    for side in (-1, 1):
        x = cx + side * 155 * s
        tshape(L, "rect", (x - 14 * s, top, x + 14 * s, by - 110 * s), 0.18, cyl=0.55, bend=3)
        L.di.rectangle([x - 14 * s, top, x + 14 * s, by - 110 * s], outline=255, width=max(2, int(3 * s)))
        tshape(L, "ell", (x - 26 * s, by - 128 * s, x + 26 * s, by - 104 * s), 0.3, sph=0.4)
        L.di.ellipse([x - 26 * s, by - 128 * s, x + 26 * s, by - 104 * s], outline=255, width=2)
    tshape(L, "rrect", (cx - 185 * s, top - 22 * s, cx + 185 * s, top + 16 * s), 0.25, gy=0.3, r=int(8 * s))
    L.di.rounded_rectangle([cx - 185 * s, top - 22 * s, cx + 185 * s, top + 16 * s], int(8 * s), outline=255, width=max(2, int(3 * s)))
    # clock dial on top
    R = 70 * s; dcy = top - 22 * s - R + 8 * s
    tshape(L, "ell", (cx - R - 10 * s, dcy - R - 10 * s, cx + R + 10 * s, dcy + R + 10 * s), 0.35, sph=0.35, gx=0.1, gy=0.1)
    tshape(L, "ell", (cx - R, dcy - R, cx + R, dcy + R), 0.0)
    L.di.ellipse([cx - R - 10 * s, dcy - R - 10 * s, cx + R + 10 * s, dcy + R + 10 * s], outline=255, width=max(2, int(3 * s)))
    L.di.ellipse([cx - R, dcy - R, cx + R, dcy + R], outline=255, width=max(1, int(2 * s)))
    for k in range(12):
        a = k * math.pi / 6; r0 = R * (0.78 if k % 3 == 0 else 0.86)
        L.di.line([(cx + r0 * math.sin(a), dcy - r0 * math.cos(a)), (cx + R * 0.94 * math.sin(a), dcy - R * 0.94 * math.cos(a))], fill=255, width=max(1, int((4 if k % 3 == 0 else 2) * s)))
    ha = ang * 0.0 + T_NOW * 0.5; ma = T_NOW * 6.0
    L.di.line([(cx, dcy), (cx + R * 0.45 * math.sin(ha), dcy - R * 0.45 * math.cos(ha))], fill=255, width=max(2, int(5 * s)))
    L.di.line([(cx, dcy), (cx + R * 0.72 * math.sin(ma), dcy - R * 0.72 * math.cos(ma))], fill=255, width=max(1, int(3 * s)))
    # pendulum
    px, py = cx, top + 16 * s; ln = 300 * s
    bx, by_ = px + ln * math.sin(ang), py + ln * math.cos(ang)
    L.di.line([(px, py), (bx, by_)], fill=255, width=max(2, int(6 * s)))
    rb = 34 * s
    tshape(L, "ell", (bx - rb, by_ - rb, bx + rb, by_ + rb), 0.22, gx=0.28, gy=0.28, sph=0.38, bend=5)
    L.di.ellipse([bx - rb, by_ - rb, bx + rb, by_ + rb], outline=255, width=max(2, int(3 * s)))
    L.de.ellipse([bx - rb * 0.55, by_ - rb * 0.6, bx - rb * 0.15, by_ - rb * 0.25], fill=255)
    L.di.ellipse([px - 8 * s, py - 8 * s, px + 8 * s, py + 8 * s], fill=255)
    return bx, by_

def phone(L, cx, by, s):
    """generic antique candlestick telephone"""
    tshape(L, "ell", (cx - 120 * s, by - 60 * s, cx + 120 * s, by), 0.38, gy=0.25, sph=0.25)
    tshape(L, "ell", (cx - 100 * s, by - 72 * s, cx + 100 * s, by - 28 * s), 0.1, gx=0.08)
    L.di.ellipse([cx - 120 * s, by - 60 * s, cx + 120 * s, by], outline=255, width=max(2, int(3 * s)))
    L.di.ellipse([cx - 100 * s, by - 72 * s, cx + 100 * s, by - 28 * s], outline=255, width=max(2, int(3 * s)))
    top = by - 430 * s
    tshape(L, "rect", (cx - 20 * s, top, cx + 20 * s, by - 50 * s), 0.2, cyl=0.6, bend=3)
    L.di.rectangle([cx - 20 * s, top, cx + 20 * s, by - 50 * s], outline=255, width=max(2, int(3 * s)))
    # mouthpiece
    tshape(L, "rect", (cx - 14 * s, top - 40 * s, cx + 14 * s, top), 0.3, cyl=0.5)
    tshape(L, "poly", [(cx - 18 * s, top - 40 * s), (cx + 18 * s, top - 40 * s), (cx + 62 * s, top - 110 * s), (cx - 62 * s, top - 110 * s)], 0.25, cyl=0.55, bend=4)
    L.di.polygon([(cx - 18 * s, top - 40 * s), (cx + 18 * s, top - 40 * s), (cx + 62 * s, top - 110 * s), (cx - 62 * s, top - 110 * s)], outline=255, width=max(2, int(3 * s)))
    tshape(L, "ell", (cx - 62 * s, top - 126 * s, cx + 62 * s, top - 94 * s), 0.85)
    L.di.ellipse([cx - 62 * s, top - 126 * s, cx + 62 * s, top - 94 * s], outline=255, width=max(2, int(3 * s)))
    # hook + receiver
    hy = top + 40 * s
    L.di.line([(cx + 20 * s, hy), (cx + 78 * s, hy - 16 * s)], fill=255, width=max(3, int(8 * s)))
    rx = cx + 96 * s
    tshape(L, "rrect", (rx - 18 * s, hy - 30 * s, rx + 18 * s, hy + 170 * s), 0.22, cyl=0.6, bend=3, r=int(10 * s))
    L.di.rounded_rectangle([rx - 18 * s, hy - 30 * s, rx + 18 * s, hy + 170 * s], int(10 * s), outline=255, width=max(2, int(3 * s)))
    tshape(L, "poly", [(rx - 18 * s, hy - 30 * s), (rx + 18 * s, hy - 30 * s), (rx + 40 * s, hy - 80 * s), (rx - 40 * s, hy - 80 * s)], 0.3, cyl=0.5)
    L.di.polygon([(rx - 18 * s, hy - 30 * s), (rx + 18 * s, hy - 30 * s), (rx + 40 * s, hy - 80 * s), (rx - 40 * s, hy - 80 * s)], outline=255, width=max(2, int(3 * s)))
    pts = [(rx + 6 * s + 30 * s * math.sin(k / 6) * (k / 40), hy + 170 * s + k * (by - 40 * s - hy - 170 * s) / 40 + 14 * s * math.sin(k / 3)) for k in range(41)]
    L.di.line(pts, fill=255, width=max(2, int(4 * s)), joint="curve")

def gear(L, cx, cy, R, teeth, rot, base=0.32):
    pts = []
    for k in range(teeth * 4):
        a = rot + k * 2 * math.pi / (teeth * 4); r = R if (k % 4) in (1, 2) else R * 0.86
        pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    tshape(L, "poly", pts, base, gx=0.15, gy=0.15)
    L.di.polygon(pts, outline=255, width=3)
    tshape(L, "ell", (cx - R * 0.66, cy - R * 0.66, cx + R * 0.66, cy + R * 0.66), 0.06)
    L.di.ellipse([cx - R * 0.66, cy - R * 0.66, cx + R * 0.66, cy + R * 0.66], outline=255, width=2)
    for k in range(5):
        a = rot + k * 2 * math.pi / 5
        L.di.line([(cx, cy), (cx + R * 0.68 * math.cos(a), cy + R * 0.68 * math.sin(a))], fill=255, width=max(4, int(R * 0.09)))
    tshape(L, "ell", (cx - R * 0.16, cy - R * 0.16, cx + R * 0.16, cy + R * 0.16), 0.5, sph=0.3)
    L.di.ellipse([cx - R * 0.16, cy - R * 0.16, cx + R * 0.16, cy + R * 0.16], outline=255, width=3)

def pole(L, x, by, h):
    tshape(L, "rect", (x - 8, by - h, x + 8, by), 0.5, cyl=0.4)
    L.di.line([(x - 50, by - h + 26), (x + 50, by - h + 26)], fill=255, width=6)
    for ix in (-40, 0, 40): L.di.ellipse([x + ix - 6, by - h + 10, x + ix + 6, by - h + 24], fill=255)
    return by - h + 18

def town(L, cx, by, w, seed):
    r = random.Random(seed); x = cx - w / 2
    while x < cx + w / 2:
        bw = r.uniform(40, 80); bh = r.uniform(70, 160)
        tshape(L, "rect", (x, by - bh, x + bw, by), 0.45 + r.uniform(-0.1, 0.1), gx=0.12)
        if r.random() < 0.6: tshape(L, "poly", [(x - 4, by - bh), (x + bw + 4, by - bh), (x + bw / 2, by - bh - r.uniform(30, 60))], 0.62, gx=0.1)
        elif r.random() < 0.5:
            tshape(L, "rect", (x + bw * 0.3, by - bh - 70, x + bw * 0.7, by - bh), 0.5); tshape(L, "ell", (x + bw * 0.2, by - bh - 100, x + bw * 0.8, by - bh - 50), 0.55, sph=0.3)
        for wy in range(int(by - bh + 18), int(by - 20), 34):
            for wx in range(int(x + 10), int(x + bw - 16), 22): L.de.rectangle([wx, wy, wx + 8, wy + 14], fill=255)
        L.di.rectangle([x, by - bh, x + bw, by], outline=255, width=2)
        x += bw + r.uniform(2, 10)

# ---------- scenes (all in sheet coordinates 0..PW, 0..PH) ----------
T_NOW = 0.0
def S_hook(sc, lt, dur):
    L = Layer()
    title(L, "THE FAX MACHINE", 120, 118); title(L, "IS OLDER THAN", 255, 118); title(L, "THE TELEPHONE", 390, 118)
    rule(L, 480)
    ang = 0.32 * math.sin(T_NOW * 2 * math.pi / 1.6)
    fax_machine(L, 270, 1130, 0.78, ang, printed=(T_NOW * 1.2) % 1.0)
    phone(L, 720, 1130, 1.08)
    if lt < 1.1: label(L, "1843", (270, 1200), 96, font=ABRIL)
    else: stamp(L, "1843", 270, 1186, 84, 7, (lt - 1.1) / 0.5, knock=True)
    label(L, "1876", (720, 1200), 96, font=ABRIL)
    label(L, "the printing telegraph", (270, 1282), 38); label(L, "the telephone", (720, 1282), 38)
    return L

def S_gap(sc, lt, dur):
    L = Layer()
    title(L, "NOT BY A YEAR.", 110, 104)
    x0, x1, y = 90, PW - 90, 700; yr0, yr1 = 1838, 1882
    X = lambda yr: x0 + (yr - yr0) / (yr1 - yr0) * (x1 - x0)
    tshape(L, "rect", (x0 - 20, y - 18, x1 + 20, y + 18), 0.3, gy=0.35, bend=2)
    L.di.rectangle([x0 - 20, y - 18, x1 + 20, y + 18], outline=255, width=3)
    for yr in range(1840, 1881):
        big = yr % 10 == 0; mid = yr % 5 == 0
        L.di.line([(X(yr), y + 18), (X(yr), y + (64 if big else 44 if mid else 32))], fill=255, width=4 if big else 2)
        if big: label(L, str(yr), (X(yr), y + 100), 44)
    u = ease((lt - 0.15) / 1.05); cur = 1843 + (1876 - 1843) * u
    # hatched span between the years
    tshape(L, "rect", (X(1843), y - 150, X(cur), y - 40), 0.38, gy=0.2)
    L.di.rectangle([X(1843), y - 150, X(cur), y - 40], outline=255, width=3)
    for yr, lab in ((1843, "FAX"), ):
        L.di.line([(X(yr), y - 260), (X(yr), y - 20)], fill=255, width=5)
        label(L, "1843", (X(yr), y - 300), 64, font=ABRIL); label(L, "the fax", (X(yr), y - 238), 40, anchor="lm")
    L.di.line([(X(cur), y - 260), (X(cur), y - 20)], fill=255, width=5)
    L.di.polygon([(X(cur) - 16, y - 20), (X(cur) + 16, y - 20), (X(cur), y + 4)], fill=255)
    label(L, str(int(round(cur))), (X(cur), y - 300), 64, font=ABRIL)
    n = int(round(cur - 1843))
    f = ABRIL(250); L.df.text((PW / 2 + 10, 1040 + 10), f"+{n}", font=f, fill=140, anchor="mm"); L.di.text((PW / 2, 1040), f"+{n}", font=f, fill=255, anchor="mm")
    label(L, "YEARS", (PW / 2, 1210), 70, font=ABRIL)
    if lt > 2.4: stamp(L, "33 YEARS", PW / 2 + 170, 300, 70, -8, (lt - 2.4) / 0.5)
    return L

def S_patent(sc, lt, dur):
    L = Layer()
    gear(L, 760, 1120, 230, 18, T_NOW * 0.35, 0.3); gear(L, 470, 1240, 120, 11, -T_NOW * 0.35 * 18 / 11 + 0.15, 0.36)
    dx0, dy0, dx1, dy1 = 110, 90, PW - 110, 980
    tshape(L, "rect", (dx0 + 16, dy0 + 16, dx1 + 16, dy1 + 16), 0.55)
    tshape(L, "rect", (dx0, dy0, dx1, dy1), 0.0)
    for k, w in ((0, 5), (14, 2)): L.di.rectangle([dx0 + 18 + k, dy0 + 18 + k, dx1 - 18 - k, dy1 - 18 - k], outline=255, width=w)
    for (cx, cy) in ((dx0 + 46, dy0 + 46), (dx1 - 46, dy0 + 46), (dx0 + 46, dy1 - 46), (dx1 - 46, dy1 - 46)):
        L.di.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], outline=255, width=3); L.di.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=255)
    label(L, "LETTERS PATENT", (PW / 2, dy0 + 120), 78, font=ABRIL)
    rule(L, dy0 + 180, dx0 + 90, dx1 - 90)
    label(L, "granted to", (PW / 2, dy0 + 250), 44)
    label(L, "ALEXANDER BAIN", (PW / 2, dy0 + 330), 64, font=ABRIL)
    label(L, "Clockmaker, of Scotland", (PW / 2, dy0 + 400), 44)
    label(L, "for an", (PW / 2, dy0 + 480), 40)
    label(L, "ELECTRIC PRINTING", (PW / 2, dy0 + 550), 58, font=ABRIL)
    label(L, "TELEGRAPH", (PW / 2, dy0 + 620), 58, font=ABRIL)
    r = random.Random(3)
    for k in range(3):
        yk = dy0 + 700 + k * 40; x = dx0 + 80
        while x < dx1 - 120:
            w = r.uniform(30, 90); L.di.line([(x, yk), (x + w, yk)], fill=180, width=4); x += w + 14
    label(L, "Anno Domini", (dx0 + 120, dy1 - 90), 40, anchor="lm")
    stamp(L, "1843", dx1 - 170, dy1 - 110, 100, 9, (lt - 0.9) / 0.5, knock=True)
    return L

def S_line(sc, lt, dur):
    L = Layer()
    title(L, "PARIS TO LYON", 110, 100)
    label(L, "a public fax line, France", (PW / 2, 205), 50)
    gy = 900
    tshape(L, "poly", [(0, gy - 30), (220, gy - 80), (480, gy - 40), (760, gy - 90), (PW, gy - 50), (PW, PH), (0, PH)], 0.16, gy=0.2)
    tshape(L, "poly", [(0, gy + 120), (300, gy + 70), (640, gy + 130), (PW, gy + 80), (PW, PH), (0, PH)], 0.3, gy=0.25)
    town(L, 130, gy - 40, 210, 1); town(L, PW - 130, gy - 60, 210, 2)
    label(L, "PARIS", (130, gy + 40), 56, font=ABRIL); label(L, "LYON", (PW - 130, gy + 20), 56, font=ABRIL)
    xs = [270, 420, 560, 700]
    tops = [pole(L, x, gy - 40 - 18 * math.sin(x / 120), 300) for x in xs]
    pts_all = [(200, gy - 260)] + list(zip(xs, tops)) + [(PW - 200, gy - 280)]
    wire = []
    for (a, b) in zip(pts_all[:-1], pts_all[1:]):
        for k in range(21):
            u = k / 20; wire.append((a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u + 28 * math.sin(math.pi * u)))
    L.di.line(wire, fill=255, width=3)
    # a little sheet travelling along the wire
    u = ((lt - 0.3) / 2.2) % 1.0 if lt > 0.3 else 0
    i = min(len(wire) - 1, int(u * (len(wire) - 1))); wx, wy = wire[i]
    tshape(L, "rect", (wx - 34, wy - 100, wx + 34, wy - 14), 0.0)
    L.di.rectangle([wx - 34, wy - 100, wx + 34, wy - 14], outline=255, width=3)
    for k in range(4): L.di.line([(wx - 22, wy - 84 + k * 16), (wx + 22 - (k % 2) * 14, wy - 84 + k * 16)], fill=255, width=3)
    for k in range(3):
        j = (i - 6 - k * 5)
        if j > 0: L.di.ellipse([wire[j][0] - 6, wire[j][1] - 6, wire[j][0] + 6, wire[j][1] + 6], fill=255)
    stamp(L, "1860s", PW / 2, 1110, 110, -6, (lt - 1.2) / 0.5, sub="PUBLIC SERVICE", knock=True)
    return L

def S_phone(sc, lt, dur):
    L = Layer()
    title(L, "THE TELEPHONE?", 110, 110)
    phone(L, PW / 2 - 20, 1230, 1.7)
    stamp(L, "1876", PW / 2 - 230, 760, 130, -10, (lt - 0.8) / 0.5)
    if lt > 1.6: label(L, "33 years after the fax", (PW / 2, 220), 52)
    return L

def S_pend(sc, lt, dur):
    L = Layer()
    title(L, "IT RAN ON CLOCKS.", 105, 104)
    ang = 0.34 * math.sin(T_NOW * 2 * math.pi / 1.4)
    label(L, "SENDER", (240, 245), 44, font=ABRIL); label(L, "RECEIVER", (PW - 240, 245), 44, font=ABRIL)
    b1 = fax_machine(L, 240, 900, 0.82, ang); b2 = fax_machine(L, PW - 240, 900, 0.82, ang)
    # wire between the clocks with pulses
    wy = 330; L.di.line([(240, wy), (PW - 240, wy)], fill=255, width=4)
    for k in range(5):
        x = 240 + ((T_NOW * 260 + k * 96) % (PW - 480)); L.di.ellipse([x - 7, wy - 7, x + 7, wy + 7], fill=255)
    label(L, "in perfect time", (PW / 2, wy + 40), 40)
    # message: a star, raised on the sender's plate, printed line by line at the receiver
    rows = min(1.0, max(0.0, (lt - 0.4) / max(1.0, dur - 1.6)))
    for (cx, full) in ((240, True), (PW - 240, False)):
        x0, y0, sz = cx - 140, 955, 280
        tshape(L, "rect", (x0, y0, x0 + sz, y0 + sz), 0.0)
        L.di.rectangle([x0, y0, x0 + sz, y0 + sz], outline=255, width=4)
        m = Image.new("L", (sz, sz)); d = ImageDraw.Draw(m)
        pts = [(sz / 2 + (120 if k % 2 == 0 else 50) * math.sin(k * math.pi / 5), sz / 2 + 10 - (120 if k % 2 == 0 else 50) * math.cos(k * math.pi / 5)) for k in range(10)]
        d.polygon(pts, fill=255)
        a = np.asarray(m, np.float32)
        band = (np.arange(sz) % 12 < 8)[:, None]
        if full:
            a = a * (np.arange(sz)[None, :] % 12 < 7)               # metal pins on the sender's drum
        else:
            nrow = int(rows * sz); a = a * band; a[nrow:] = 0
            if nrow < sz:
                sy_ = y0 + nrow; L.di.line([(x0 - 12, sy_), (x0 + sz + 12, sy_)], fill=255, width=3)
        cur = np.asarray(L.ink.crop((x0, y0, x0 + sz, y0 + sz)), np.float32)
        L.ink.paste(Image.fromarray(np.maximum(cur, a).astype(np.uint8)), (x0, y0))
    label(L, "metal pins", (240, 1270), 40); label(L, "chemical paper", (PW - 240, 1270), 40)
    return L

def S_end(sc, lt, dur):
    L = Layer()
    click = sc.get("click_at", 0.45); on = ease((lt - click) / 0.18)
    title(L, "SOUNDS FAKE?", 130, 120)
    cx, cy = PW / 2, 600
    tshape(L, "rrect", (cx - 330, cy - 60, cx + 330, cy + 220), 0.36, gx=0.1, gy=0.2, r=26)
    L.di.rounded_rectangle([cx - 330, cy - 60, cx + 330, cy + 220], 26, outline=255, width=4)
    for sx in (cx - 300, cx + 300):
        for sy in (cy - 30, cy + 190):
            L.de.ellipse([sx - 11, sy - 11, sx + 11, sy + 11], fill=255); L.di.ellipse([sx - 11, sy - 11, sx + 11, sy + 11], outline=255, width=2)
    for side, word in ((-1, "FAKE"), (1, "TRUE")):
        x = cx + side * 190
        tshape(L, "rect", (x - 36, cy - 10, x + 36, cy + 120), 0.12, cyl=0.6, bend=3)
        L.di.rectangle([x - 36, cy - 10, x + 36, cy + 120], outline=255, width=3)
        lit = (side < 0 and on < 0.5) or (side > 0 and on >= 0.5)
        if side > 0 and lit:
            stamp(L, word, x, cy + 300, 76, -6, (lt - click) / 0.35)
        else:
            label(L, word, (x, cy + 300), 76, font=ABRIL)
            if side < 0 and on >= 0.5: L.di.line([(x - 110, cy + 300), (x + 110, cy + 300)], fill=255, width=10)
    # knife-switch lever
    a = math.radians(-38 + 76 * on); px, py = cx, cy + 150; ln = 330
    ex, ey = px + ln * math.sin(a), py - ln * math.cos(a)
    nx_, ny_ = math.cos(a), math.sin(a)
    poly = [(px - 18 * nx_, py - 18 * ny_), (px + 18 * nx_, py + 18 * ny_), (ex + 18 * nx_, ey + 18 * ny_), (ex - 18 * nx_, ey - 18 * ny_)]
    tshape(L, "poly", poly, 0.15, cyl=0.5); L.di.polygon(poly, outline=255, width=3)
    tshape(L, "rrect", (ex - 30, ey - 70, ex + 30, ey + 6), 0.62, gx=0.15, r=14); L.di.rounded_rectangle([ex - 30, ey - 70, ex + 30, ey + 6], 14, outline=255, width=3)
    tshape(L, "ell", (px - 34, py - 34, px + 34, py + 34), 0.3, sph=0.4); L.di.ellipse([px - 34, py - 34, px + 34, py + 34], outline=255, width=3)
    if 0 < lt - click < 0.35:                                         # spark at the TRUE contact
        sx, sy = cx + 190, cy - 10; r = random.Random(int(lt * 60))
        for k in range(9):
            aa = r.uniform(-math.pi, 0); rr = r.uniform(30, 110)
            L.dr.line([(sx, sy), (sx + rr * math.cos(aa), sy + rr * math.sin(aa))], fill=255, width=5)
    if on >= 0.5: label(L, "IT'S TRUE.", (PW / 2, 1080), 120, font=ABRIL, layer="red")
    if lt > click + 0.6: label(L, "Follow for more", (PW / 2, 1210), 56)
    return L

SCENES = dict(hook=S_hook, gap=S_gap, patent=S_patent, line=S_line, phone=S_phone, pendulums=S_pend, end=S_end)

# ---------- audio ----------
voice, words, total = narrate(spec, lead=0.08, default_gap=0.2, tail=0.7)
n = len(voice); music = np.zeros(n, np.float32)
tt = np.arange(n) / SR
def click_snd(f=3000, dur=0.03, seed=0):
    t = np.arange(int(dur * SR)) / SR; nz = np.random.default_rng(seed).normal(0, 1, len(t))
    return (np.sin(2 * np.pi * f * t) * 0.6 + nz * 0.4) * np.exp(-t * 180)
for k in range(int(total / 0.5) + 1):                                     # clockwork tick-tock
    place(music, k * 0.5, click_snd(2600 if k % 2 == 0 else 1900, seed=k), 0.10)
box = [587.33, 739.99, 880.0, 1174.66, 987.77, 880.0, 739.99, 659.25, 587.33, 659.25, 739.99, 880.0, 739.99, 659.25, 587.33, 493.88]
for k in range(int(total / 0.25)):                                         # music box (D major)
    if k % 2 == 0 or k % 8 == 5:
        place(music, k * 0.25, tone(box[(k // 2) % 16] * (1 if k % 8 != 5 else 2), 1.2, decay=5.0, harm=(1, 3, 5.4)), 0.05)
for k in range(int(total / 2.0) + 1):                                      # low cello drone
    place(music, k * 2.0, tone((73.42, 98.0, 82.41, 110.0)[k % 4], 2.6, decay=0.8, harm=(1, 2, 3, 4)), 0.045)
hook_hit(music, 0.32)
starts = scene_starts(spec)
for s_ in starts:
    whoosh(music, s_, 0.05)
    for j in range(10): place(music, s_ - 0.05 + j * 0.05, click_snd(1500 + 300 * (j % 3), 0.02, seed=j + int(s_ * 10)), 0.16)   # telegraph clatter
def thump(at, g=0.3):
    t = np.arange(int(0.25 * SR)) / SR; place(music, at, np.sin(2 * np.pi * (70 + 50 * np.exp(-t * 30)) * t) * np.exp(-t * 18), g)
L_ = spec["lines"]
stamp_times = [L_[0]["_s"] + 1.1, L_[1]["_s"] + 2.4, L_[2]["_s"] + 0.9, L_[3]["_s"] + 1.2, L_[4]["_s"] + 0.8]
for st in stamp_times: thump(st - 0.12, 0.35)
ck = L_[-1]["_s"] - 0.12 + L_[-1]["scene"].get("click_at", 0.45)
thump(ck, 0.3); place(music, ck, np.random.default_rng(9).normal(0, 1, int(0.25 * SR)) * np.exp(-np.arange(int(0.25 * SR)) / SR * 22), 0.12)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.35)

# ---------- captions on ticker tape ----------
groups = caption_groups(words, 3)
TY0, TY1 = 1572, 1692
def tape(img, t):
    d = ImageDraw.Draw(img)
    d.rectangle([0, TY0 + 8, W, TY1 + 8], fill=(26, 12, 6))                           # shadow
    d.rectangle([0, TY0, W, TY1], fill=(242, 232, 206))
    d.line([(0, TY0 + 4), (W, TY0 + 4)], fill=(206, 190, 160), width=2); d.line([(0, TY1 - 4), (W, TY1 - 4)], fill=(206, 190, 160), width=2)
    off = (t * 90) % 26
    for x in np.arange(-off, W, 26): d.ellipse([x - 4, TY0 + 9, x + 4, TY0 + 17], fill=(120, 96, 70))
    gi, g = group_at(groups, words, t)
    if g is None: return
    ws = [words[i][0].upper() for i in g]; size = 66
    while d.textlength(" ".join(ws), font=TAPE(size)) > W - 80 and size > 34: size -= 2
    f = TAPE(size); tw = d.textlength(" ".join(ws), font=f); x = (W - tw) / 2; y = (TY0 + TY1) / 2 + 6
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2]
        col = (164, 36, 30) if on else (20, 32, 66)
        d.text((x, y), w, font=f, fill=col, anchor="lm")
        if on: d.rectangle([x, y + size * 0.42, x + d.textlength(w, font=f), y + size * 0.42 + 6], fill=col)
        x += d.textlength(w + " ", font=f)

# ---------- frame assembly ----------
TRANS = 0.55
_cache = {}
def scene_rgb(idx, lt):
    ln = spec["lines"][idx]; dur = ln["_se"] - ln["_s"]
    return compose(SCENES[ln["scene"]["type"]](ln["scene"], lt, dur))
def final_rgb(idx):
    if idx not in _cache:
        ln = spec["lines"][idx]; _cache[idx] = scene_rgb(idx, ln["_se"] - ln["_s"] + 0.12)
    return _cache[idx]

def frame(t, fi):
    global T_NOW
    T_NOW = t
    lines = spec["lines"]
    idx = 0
    for i, ln in enumerate(lines):
        if ln["_s"] - 0.12 <= t: idx = i
    ln = lines[idx]; lt = max(0.0, t - ln["_s"] + 0.12); dur = ln["_se"] - ln["_s"]
    sheet = scene_rgb(idx, lt); scan = None
    if idx > 0 and lt < TRANS:                                           # stylus prints the new scene line by line
        p = ease(lt / TRANS); scan = int(p * PH)
        old = final_rgb(idx - 1)
        sheet = np.concatenate([sheet[:scan], old[scan:]], 0)
    elif idx == len(lines) - 1 and t > total - 0.5:                         # loop: print the hook back in
        p = ease((t - (total - 0.5)) / 0.5); scan = int(p * PH)
        T_NOW = 0.0; hook = scene_rgb(0, 0.0); T_NOW = t
        sheet = np.concatenate([hook[:scan], sheet[scan:]], 0)
    if scan is not None and scan > 0:                                        # fresh rows still developing
        a0 = max(0, scan - 70); ramp = np.linspace(0.45, 0, scan - a0)[:, None, None]
        sheet[a0:scan] = sheet[a0:scan] * (1 - ramp) + (PAPER * 1.0) * ramp
    img = BG.copy()
    img[PY0:PY0 + PH, PX0:PX0 + PW] = sheet
    img = img * (1 - ROLL_A) + ROLL_RGB * ROLL_A
    if scan is not None and 0 < scan < PH:                                   # brass stylus carriage
        y = PY0 + scan
        img[y - 7:y + 7, PX0 - 40:PX0 + PW + 40] = brass_grad(14, PW + 80)
        cxs = PX0 + (0.5 + 0.5 * math.sin(t * 38)) * PW
        cx0 = int(max(PX0 - 10, cxs - 34)); cx1 = int(min(PX0 + PW + 10, cxs + 34))
        img[y - 22:y + 18, cx0:cx1] = brass_grad(40, cx1 - cx0, dark=(60, 40, 12), lite=(250, 214, 140))
        Y, X = np.mgrid[y - 60:y + 60, cx0 - 60:cx1 + 60].astype(np.float32)
        g = np.exp(-(((X - cxs) ** 2 + (Y - (y + 20)) ** 2) / 500.0))[..., None]
        sl = img[y - 60:y + 60, cx0 - 60:cx1 + 60]; sl[:] = sl + g[:sl.shape[0], :sl.shape[1]] * np.array([120, 170, 255], np.float32)
    im = Image.fromarray(img.clip(0, 255).astype(np.uint8))
    tape(im, t)
    d = ImageDraw.Draw(im)
    pw = int((W - 84) * min(1, t / total))
    if pw > 0: d.rounded_rectangle([42, H - 24, 42 + pw, H - 14], 5, fill=(226, 184, 98))
    return im.tobytes()

if __name__ == "__main__":
    print(f"total {total:.2f}s; starts", [round(l['_s'], 2) for l in spec['lines']])
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), 0)).save(f"{work}_f{tt_}.png")
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=22); print(f"done {total:.1f}s")
