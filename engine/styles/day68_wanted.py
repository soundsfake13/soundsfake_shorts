"""Day 68 — WANTED-POSTER WOODTYPE style (horses can't throw up).
Frontier letterpress handbills tacked to a weathered barn-plank wall: every scene is a fresh poster on aged
parchment (stains, foxing, fold creases, burnt edges) printed in black + barn-red with letterpress texture
(ink starvation, speckle, red plate slightly out of register) and a sepia wash for shading. Woodtype headlines
(Rye, Sancreek), Alfa Slab One subheads, IM Fell italic legends; a woodcut horse silhouette built from metaballs with
carved cream highlight lines; engraved anatomy figures with hatch shading (esophagus, the valve as a riveted red ring
with a padlock, the stomach that swells); swinging saloon doors as the one-way valve; pressure gauge; nose-tube fix.
Cuts: the next poster is SLAPPED onto the wall over the last one (drops in from the camera with a tilt, dust puff).
Captions: a cream handbill strip nailed across the wall. Ending: wooden slider track with a horseshoe knob, FAKE → TRUE.
Music: A-minor Karplus-Strong guitar (Andalusian progression), clip-clop wood blocks, low harmonica-ish drone.
Usage: python3 engine/styles/day68_wanted.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageChops
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]
_fc = {}
def _f(name, s):
    k = (name, int(s))
    if k not in _fc: _fc[k] = ImageFont.truetype(f"{FONTS}/{name}", max(8, int(s)))
    return _fc[k]
RYE = lambda s: _f("Rye-Regular.ttf", s)
SAN = lambda s: _f("Sancreek-Regular.ttf", s)
SLAB = lambda s: _f("AlfaSlabOne-Regular.ttf", s)
FELL = lambda s: _f("IMFeENit28P.ttf", s)
def DJ(s):
    k = ("dj", int(s))
    if k not in _fc:
        for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf"):
            if os.path.exists(p): _fc[k] = ImageFont.truetype(p, int(s)); break
        else: _fc[k] = SLAB(s)
    return _fc[k]

INK = np.array([30, 22, 18], np.float32); RED = np.array([170, 38, 26], np.float32)
TAN = np.array([150, 104, 60], np.float32); PAPER = np.array([236, 219, 182], np.float32)
PX0, PY0, PW, PH = 70, 112, 940, 1380
rng = np.random.default_rng(68)

def _lowfreq(h, w, cell, amp, seed):
    r = np.random.default_rng(seed); s = r.normal(128, 50, (max(2, h // cell), max(2, w // cell))).clip(0, 255).astype(np.uint8)
    return (np.asarray(Image.fromarray(s).resize((w, h), Image.BICUBIC), np.float32) - 128) / 128 * amp

# ---------- poster paper ----------
def build_paper():
    yy, xx = np.mgrid[0:PH, 0:PW].astype(np.float32)
    p = PAPER[None, None] * np.ones((PH, PW, 1), np.float32)
    p += (_lowfreq(PH, PW, 120, 10, 1) + _lowfreq(PH, PW, 30, 4, 2) + rng.normal(0, 2.5, (PH, PW)))[..., None]
    st = np.clip(_lowfreq(PH, PW, 160, 1, 3), 0, 1) ** 2                        # water stains (warm, darker rims)
    p -= (st * 26)[..., None] * np.array([0.7, 0.95, 1.3])[None, None]
    # burnt / aged edges
    e = np.minimum.reduce([xx, yy, PW - 1 - xx, PH - 1 - yy]) + _lowfreq(PH, PW, 25, 14, 4)
    edge = np.clip(1 - e / 70, 0, 1) ** 1.6
    p = p * (1 - 0.42 * edge[..., None]) + np.array([120, 70, 30], np.float32) * 0.0
    p -= (edge * 30)[..., None] * np.array([0.6, 0.9, 1.4])[None, None]
    # fold creases
    for fy in (PH / 3, 2 * PH / 3):
        d = np.abs(yy - fy - 4 * np.sin(xx / 90)); p -= (np.exp(-(d / 2.2) ** 2) * 22)[..., None]; p += (np.exp(-((d - 4) / 3) ** 2) * 8)[..., None]
    d = np.abs(xx - PW / 2 - 3 * np.sin(yy / 120)); p -= (np.exp(-(d / 2.0) ** 2) * 16)[..., None]; p += (np.exp(-((d - 4) / 3) ** 2) * 6)[..., None]
    # foxing
    for _ in range(40):
        cx, cy, r = rng.uniform(0, PW), rng.uniform(0, PH), rng.uniform(2, 9)
        p -= (np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (r * r))) * rng.uniform(12, 30))[..., None] * np.array([0.6, 0.9, 1.3])[None, None]
    # alpha with torn edge
    a = np.clip((e + 2) / 3, 0, 1)
    nick = _lowfreq(PH, PW, 8, 6, 9); a = np.clip((np.minimum.reduce([xx, yy, PW - 1 - xx, PH - 1 - yy]) - 3 + nick) / 2, 0, 1)
    return p.clip(0, 255), a
PAPER_RGB, PAPER_A = build_paper()
_r = np.random.default_rng(11)
ROUGH = np.asarray(Image.fromarray((_r.normal(128, 40, (PH, PW))).clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)), np.float32) / 255 - 0.5
STARVE = np.clip(0.78 + 0.32 * (_lowfreq(PH, PW, 14, 1, 12) * 0.5 + 0.5) + _r.normal(0, 0.05, (PH, PW)), 0, 1)
HOLES = (np.asarray(Image.fromarray(_r.normal(128, 50, (PH, PW)).clip(0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8)), np.float32) > 168).astype(np.float32)
STARVE = STARVE * (1 - 0.65 * HOLES)
_yy, _xx = np.mgrid[0:PH, 0:PW].astype(np.float32)
HATCH = ((((_xx + _yy) % 11) < 3.4).astype(np.float32))
HATCH2 = np.maximum(HATCH, (((_xx - _yy) % 11) < 3.0).astype(np.float32))

class Layer:
    def __init__(s):
        s.k, s.h, s.r, s.t, s.x = (Image.new("L", (PW, PH), 0) for _ in range(5))
        s.dk, s.dh, s.dr, s.dt, s.dx = (ImageDraw.Draw(i) for i in (s.k, s.h, s.r, s.t, s.x))

def compose(L):
    k = np.asarray(L.k, np.float32) / 255; h = np.asarray(L.h, np.float32) / 255
    r = np.asarray(L.r, np.float32) / 255; t = np.asarray(L.t, np.float32) / 255
    x = np.asarray(L.x, np.float32) / 255                                   # cross-hatch (darker shade)
    ink = np.maximum(k, np.maximum(h * HATCH, x * HATCH2))
    ink = np.clip(ink * 1.25 + ROUGH * 0.5 - 0.15, 0, 1) * STARVE
    r = np.roll(np.roll(r, 3, 0), 2, 1)                                     # red plate out of register
    r = np.clip(r * 1.25 + ROUGH * 0.4 - 0.12, 0, 1) * np.clip(STARVE + 0.08, 0, 1)
    img = PAPER_RGB * (1 - 0.42 * t[..., None]) + TAN * 0.42 * t[..., None] * 1.0
    img = img * (1 - 0.92 * r[..., None]) + RED * 0.92 * r[..., None] * (img / 236)
    img = img * (1 - ink[..., None]) + INK * ink[..., None]
    return img

# ---------- type helpers ----------
def text(L, s, cx, cy, font, size, layer="k", u=1.0, maxw=860, anchor="mm", slam=True):
    d = L.dk
    while d.textlength(s, font=font(size)) > maxw and size > 20: size -= 4
    if u <= 0: return size
    e = back(min(1, u * 1.0)) if slam else 1
    sz = size * (1 + 0.6 * (1 - min(1, u / 0.6) ** 0.5)) if slam else size
    sz = max(10, sz)
    dd = getattr(L, "d" + layer)
    dd.text((cx, cy), s, font=font(sz), fill=int(255 * min(1, u * 3)), anchor=anchor)
    return size

def rules(L, y, x0=50, x1=None, layer="k", double=True):
    x1 = x1 or PW - 50; dd = getattr(L, "d" + layer)
    dd.rectangle([x0, y, x1, y + 6], fill=255)
    if double: dd.rectangle([x0, y + 13, x1, y + 15], fill=255)

def star(d, cx, cy, r, fill=255):
    pts = [(cx + (r if i % 2 == 0 else r * 0.42) * math.sin(i * math.pi / 5), cy - (r if i % 2 == 0 else r * 0.42) * math.cos(i * math.pi / 5)) for i in range(10)]
    d.polygon(pts, fill=fill)

def border(L):
    L.dk.rectangle([22, 22, PW - 23, PH - 23], outline=255, width=7)
    L.dk.rectangle([36, 36, PW - 37, PH - 37], outline=255, width=2)
    for cx, cy in ((36, 36), (PW - 37, 36), (36, PH - 37), (PW - 37, PH - 37)):
        L.dk.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=255); L.dk.ellipse([cx - 6, cy - 6, cx + 6, cy + 6], fill=0)

def stamp(L, s, cx, cy, size, ang, u, font=SAN):
    """Rubber stamp in red: slams in (scale 1.5->1), rotated, boxed."""
    if u <= 0: return
    e = min(1, u / 0.25); sc = 1 + 0.5 * (1 - e) ** 2
    f = font(int(size * sc)); tmp = Image.new("L", (PW, PH), 0); d = ImageDraw.Draw(tmp)
    tw = d.textlength(s, font=f); hh = size * sc * 0.75
    d.text((cx, cy), s, font=f, fill=255, anchor="mm")
    pad = 26 * sc
    d.rectangle([cx - tw / 2 - pad, cy - hh / 2 - pad - 6, cx + tw / 2 + pad, cy + hh / 2 + pad], outline=255, width=int(9 * sc))
    tmp = tmp.rotate(ang, center=(cx, cy), resample=Image.BICUBIC)
    L.r.paste(255, (0, 0), tmp)

# ---------- horse (metaball silhouette, faces left) ----------
def _cap(d, pts, w0, w1, fill=255):
    n = len(pts) - 1; segs = []
    tot = sum(math.dist(pts[i], pts[i + 1]) for i in range(n)); acc = 0
    for i in range(n):
        a, b = pts[i], pts[i + 1]; L_ = math.dist(a, b); steps = max(2, int(L_ / 4))
        for k in range(steps + 1):
            u = k / steps; x = a[0] + (b[0] - a[0]) * u; y = a[1] + (b[1] - a[1]) * u
            w = w0 + (w1 - w0) * (acc + L_ * u) / tot
            d.ellipse([x - w / 2, y - w / 2, x + w / 2, y + w / 2], fill=fill)
        acc += L_

def build_horse():
    S = 2; im = Image.new("L", (1000 * S, 800 * S), 0); d = ImageDraw.Draw(im)
    P = lambda pts: [(x * S, y * S) for x, y in pts]
    d.ellipse([300 * S, 272 * S, 770 * S, 478 * S], fill=255)
    d.ellipse([235 * S, 262 * S, 435 * S, 455 * S], fill=255)
    d.ellipse([592 * S, 228 * S, 818 * S, 450 * S], fill=255)
    d.ellipse([612 * S, 300 * S, 790 * S, 520 * S], fill=255)
    d.polygon(P([(450, 292), (262, 112), (192, 205), (292, 425)]), fill=255)
    d.polygon(P([(268, 112), (222, 96), (176, 142), (104, 268), (96, 298), (118, 322), (160, 318), (206, 262), (236, 222)]), fill=255)
    d.ellipse([170 * S, 170 * S, 262 * S, 262 * S], fill=255)
    for a, b, w0, w1 in [([(318, 420), (312, 600), (318, 738)], None, 56, 30), ([(392, 432), (406, 600), (400, 738)], None, 56, 30),
                         ([(660, 440), (700, 572), (676, 738)], None, 60, 30), ([(728, 430), (770, 568), (752, 738)], None, 62, 30)]:
        _cap(d, P(a), w0 * S, w1 * S)
    blur = im.filter(ImageFilter.GaussianBlur(9 * S))
    sil = blur.point(lambda v: max(0, min(255, (v - 112) * 14)))
    d = ImageDraw.Draw(sil)
    for x in (318, 400, 676, 752):                                          # hooves
        d.polygon(P([(x - 20, 716), (x + 20, 716), (x + 26, 752), (x - 26, 752)]), fill=255)
    d.polygon(P([(228, 112), (238, 50), (262, 108)]), fill=255)             # ears
    d.polygon(P([(250, 116), (270, 58), (282, 124)]), fill=255)
    r = random.Random(3)                                                    # mane
    for k in range(16):
        u = k / 15; bx = 262 + (450 - 262) * u; by = 108 + (292 - 108) * u
        d.polygon(P([(bx - 14, by + 6), (bx + 16 + r.uniform(0, 14), by - 16 - r.uniform(0, 10)), (bx + 18, by + 14)]), fill=255)
    sil = sil.resize((1000, 800), Image.LANCZOS)
    cut = Image.new("L", (1000, 800), 0); c = ImageDraw.Draw(cut)
    c.ellipse([188, 152, 212, 172], fill=255)                               # eye
    c.ellipse([112, 280, 126, 294], fill=255)                               # nostril
    c.line([(100, 306), (140, 308)], fill=255, width=4)                     # mouth
    c.arc([300, 300, 440, 470], 200, 300, fill=255, width=5)                # shoulder
    c.arc([600, 260, 760, 470], 210, 330, fill=255, width=5)                # haunch
    c.arc([420, 300, 640, 440], 60, 120, fill=255, width=4)                 # belly line
    c.line([(214, 232), (190, 270)], fill=255, width=4)                     # cheek
    for k in range(5): c.line([(290 + k * 30, 170 + k * 26), (300 + k * 30, 196 + k * 26)], fill=255, width=3)   # mane strands
    for x in (318, 400, 676, 752): c.line([(x - 22, 716), (x + 22, 716)], fill=255, width=4)
    cut = Image.fromarray((np.asarray(cut, np.float32) * (np.asarray(sil, np.float32) > 250)).astype(np.uint8))
    return sil, cut
HORSE, HORSE_CUT = build_horse()
_hc = {}
def horse(L, ox, oy, s, lt, layer="k", tail=True, cut=True, breathe=True):
    key = round(s, 3)
    if key not in _hc:
        sz = (int(1000 * s), int(800 * s))
        _hc[key] = (HORSE.resize(sz, Image.LANCZOS), HORSE_CUT.resize(sz, Image.LANCZOS))
    sil, ct = _hc[key]
    by = oy + (2.5 * math.sin(lt * 3.2) if breathe else 0)
    getattr(L, layer).paste(255, (int(ox), int(by)), sil)
    if tail:                                                               # swishing tail
        sw = 18 * math.sin(lt * 2.6) + 8 * math.sin(lt * 5.3)
        pts = [(800, 300), (838, 345), (860 + sw * 0.4, 440), (850 + sw, 560), (838 + sw * 1.4, 640)]
        _cap(getattr(L, "d" + layer), [(ox + x * s, by + y * s) for x, y in pts], 46 * s, 14 * s)
        for j in (-1, 1):
            q = [(838, 345), (866 + sw * 0.4 + 10 * j, 460), (858 + sw + 16 * j, 600), (850 + sw * 1.5 + 20 * j, 668)]
            _cap(getattr(L, "d" + layer), [(ox + x * s, by + y * s) for x, y in q], 16 * s, 5 * s)
    if cut: getattr(L, layer).paste(0, (int(ox), int(by)), ct)

# ---------- anatomy ----------
def stomach_pts(cx, cy, s, sw=0.0):
    C = [(-150, 40, 92), (-80, 92, 112), (20, 112, 122), (120, 70, 116), (170, -20, 100), (150, -105, 82), (90, -140, 62)]
    return [(cx + x * s * (1 + sw * 0.5), cy + y * s * (1 + sw * 0.5), r * s * (1 + sw)) for x, y, r in C]

def stomach_mask(cx, cy, s, sw=0.0, wob=0.0):
    im = Image.new("L", (PW, PH), 0); d = ImageDraw.Draw(im)
    for i, (x, y, r) in enumerate(stomach_pts(cx, cy, s, sw)):
        r = r * (1 + wob * math.sin(i * 1.7 + T_NOW * 9))
        d.ellipse([x - r, y - r, x + r, y + r], fill=255)
    return im.filter(ImageFilter.GaussianBlur(14 * s)).point(lambda v: max(0, min(255, (v - 118) * 12)))

def outline_of(mask, w=7):
    big = mask.filter(ImageFilter.MaxFilter(w | 1)); return ImageChops.subtract(big, mask)

def esophagus(L, x, y0, y1, w, layer="k"):
    dd = getattr(L, "d" + layer)
    dd.rectangle([x - w / 2 - 7, y0, x - w / 2, y1], fill=255); dd.rectangle([x + w / 2, y0, x + w / 2 + 7, y1], fill=255)
    L.dt.rectangle([x - w / 2, y0, x + w / 2, y1], fill=150)
    for yy in range(int(y0) + 10, int(y1), 26): L.dk.arc([x - w / 2, yy - 6, x + w / 2, yy + 6], 0, 180, fill=200, width=2)

def valve(L, x, y, w, lock=1.0, red=True):
    dd = L.dr if red else L.dk
    dd.rounded_rectangle([x - w / 2 - 22, y - 24, x + w / 2 + 22, y + 24], 12, fill=255)
    L.dx.rounded_rectangle([x - w / 2 - 22, y - 24, x + w / 2 + 22, y + 24], 12, fill=0)
    for k in range(5):
        rx = x - w / 2 - 8 + k * (w + 16) / 4
        L.dk.ellipse([rx - 6, y - 6, rx + 6, y + 6], fill=255)
    if lock > 0:                                                          # padlock hanging off the ring
        e = back(min(1, lock)); ly = y + 40 + 26 * (1 - e); lx = x + w / 2 + 70
        L.dk.arc([lx - 30, ly - 60, lx + 30, ly + 4], 180, 360, fill=255, width=12)
        L.dk.rounded_rectangle([lx - 44, ly - 18, lx + 44, ly + 58], 10, fill=255)
        L.dk.ellipse([lx - 9, ly + 6, lx + 9, ly + 24], fill=0); L.dk.rectangle([lx - 4, ly + 18, lx + 4, ly + 40], fill=0)

def gauge(L, cx, cy, R, v, label="PRESSURE"):
    L.dk.ellipse([cx - R - 10, cy - R - 10, cx + R + 10, cy + R + 10], fill=255)
    L.dk.ellipse([cx - R, cy - R, cx + R, cy + R], fill=0)
    L.dr.pieslice([cx - R + 14, cy - R + 14, cx + R - 14, cy + R - 14], -40, 40 - 0, fill=255)
    L.dr.ellipse([cx - R + 36, cy - R + 36, cx + R - 36, cy + R - 36], fill=0)
    L.dk.pieslice([cx - R + 14, cy - R + 14, cx + R - 14, cy + R - 14], -40, 40, fill=0) if False else None
    for k in range(11):
        a = math.radians(-220 + 26 * k); r0 = R - 16; r1 = R - (34 if k % 5 == 0 else 26)
        L.dk.line([(cx + r0 * math.cos(a), cy + r0 * math.sin(a)), (cx + r1 * math.cos(a), cy + r1 * math.sin(a))], fill=255, width=5)
    a = math.radians(-220 + 260 * max(0, min(1.04, v)))
    L.dk.line([(cx, cy), (cx + (R - 30) * math.cos(a), cy + (R - 30) * math.sin(a))], fill=255, width=9)
    L.dk.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=255)
    L.dk.text((cx, cy + R * 0.5), label, font=SLAB(int(R * 0.17)), fill=255, anchor="mm")

T_NOW = 0.0

# ---------- scenes (poster coordinates 940x1380) ----------
def S_hook(sc, lt, dur):
    L = Layer(); border(L)
    for x in (150, PW - 150): star(L.dr, x, 112, 26)
    text(L, "A TRUE FACT OF NATURE", PW / 2, 112, SLAB, 36, slam=False)
    rules(L, 150)
    text(L, "HORSES", PW / 2, 290, RYE, 210, slam=False)
    text(L, "CAN'T", PW / 2, 488, SAN, 230, layer="r", slam=False)
    text(L, "THROW UP.", PW / 2, 676, RYE, 150, slam=False)
    rules(L, 770)
    L.dt.ellipse([90, 800, PW - 90, 1250], fill=120)
    L.dk.ellipse([90, 800, PW - 90, 1250], outline=255, width=6)
    horse(L, 205, 812, 0.56, lt + 0.3)
    L.dk.rectangle([210, 1230, PW - 210, 1236], fill=255)
    text(L, "Not even once in its whole life.", PW / 2, 1300, FELL, 50, slam=False) if False else None
    text(L, "— a matter of anatomy —", PW / 2, 1300, FELL, 48, slam=False)
    return L

def S_tease(sc, lt, dur):
    L = Layer(); border(L)
    text(L, "NOT", PW / 2, 200, SLAB, 110, u=lt / 0.25 + 1)
    text(L, "WON'T.", PW / 2, 380, RYE, 210, u=(lt) / 0.3 + 0.3)
    if lt > 0.55:
        e = ease((lt - 0.55) / 0.2); L.dr.polygon([(90, 370), (90 + (PW - 180) * e, 340), (90 + (PW - 180) * e, 372), (90, 402)], fill=255)
    text(L, "CAN'T.", PW / 2, 620, SAN, 250, layer="r", u=(lt - 0.75) / 0.3)
    rules(L, 770)
    u = (lt - 1.35) / 0.3
    if u > 0:
        text(L, "THE SCARY PART", PW / 2, 900, RYE, 96, u=u)
        text(L, "COMES AT THE END", PW / 2, 1010, SLAB, 70, u=(lt - 1.6) / 0.3)
        bob = 14 * math.sin(lt * 7)
        if lt > 1.9: L.dk.text((PW / 2, 1185 + bob), "☟", font=DJ(190), fill=255, anchor="mm")
    return L

def S_valve(sc, lt, dur):
    L = Layer(); border(L)
    text(L, "THE VALVE", PW / 2, 150, RYE, 150, layer="r", slam=False if lt > 0.5 else True, u=lt / 0.3 + 0.2)
    text(L, "Fig. 1 — where food enters the stomach", PW / 2, 260, FELL, 44, slam=False)
    rules(L, 300, double=False)
    cx, cy = PW / 2 + 10, 900
    m = stomach_mask(cx, cy, 1.15)
    L.h.paste(255, (0, 0), m); L.k.paste(255, (0, 0), outline_of(m, 9))
    L.t.paste(130, (0, 0), m)
    ex = cx - 40; eg = ease(lt / 0.6)
    esophagus(L, ex, 340, 340 + (760 - 340) * eg, 70)
    if lt > 0.25:                                                          # food bolus sliding down
        for k in range(3):
            yb = 340 + ((lt * 260 + k * 150) % 430)
            if yb < 750: L.dk.ellipse([ex - 22, yb - 16, ex + 22, yb + 16], fill=255)
    lk = (lt - 1.3) / 0.35
    vu = ease((lt - 0.6) / 0.3)
    if vu > 0: valve(L, ex, 760, 70 * vu + 10, lock=lk)
    if lt > 0.9:
        u = ease((lt - 0.9) / 0.3)
        L.dk.line([(ex - 70, 760), (ex - 70 - 140 * u, 640)], fill=255, width=5)
        text(L, "SUPER", 170, 580, SLAB, 62, layer="r", u=(lt - 1.0) / 0.3)
        text(L, "STRONG", 170, 640, SLAB, 62, layer="r", u=(lt - 1.15) / 0.3)
    text(L, "STOMACH", cx + 40, 980, SLAB, 64, layer="k", u=(lt - 0.5) / 0.3) if False else None
    if lt > 0.5:
        L.dk.rounded_rectangle([cx - 150, 1180, cx + 170, 1250], 8, fill=255)
        L.dk.text((cx + 10, 1215), "STOMACH", font=SLAB(52), fill=0, anchor="mm")
    return L

def doors(L, cx, cy, ang):
    """Swinging batwing saloon doors seen front-on; ang 0 = closed, 1 = fully swung."""
    for side in (-1, 1):
        wv = 190 * max(0.12, math.cos(ang * 1.35))
        x0 = cx + side * 8; x1 = x0 + side * wv
        xa, xb = min(x0, x1), max(x0, x1)
        top = cy - 150; bot = cy + 150
        pts = [(x0, top + 30), (x1, top - (10 if side < 0 else 10) + 20 * (1 - wv / 190)), (x1, bot), (x0, bot)]
        L.dk.polygon(pts, fill=255)
        inner = [(x0 + side * 18, top + 52), (x1 - side * 18 * wv / 190, top + 40), (x1 - side * 18 * wv / 190, bot - 22), (x0 + side * 18, bot - 22)]
        L.dk.polygon(inner, fill=0); L.dh.polygon(inner, fill=255)
        for k in range(1, 4):                                              # slats
            yy = top + 40 + k * 62
            L.dk.line([(x0 + side * 18, yy), (x1 - side * 18 * wv / 190, yy)], fill=255, width=6)

def S_doors(sc, lt, dur):
    L = Layer(); border(L)
    text(L, "ONE WAY ONLY", PW / 2, 150, RYE, 120, u=lt / 0.3 + 0.2)
    rules(L, 230, double=False)
    cx, cy = PW / 2, 760
    L.dk.rectangle([cx - 300, 420, cx + 300, 470], fill=255)                # sign board
    L.dk.text((cx, 445), "STOMACH", font=RYE(50), fill=0, anchor="mm")
    L.dk.rectangle([cx - 270, 480, cx - 250, 1000], fill=255); L.dk.rectangle([cx + 250, 480, cx + 270, 1000], fill=255)
    L.dt.rectangle([cx - 250, 480, cx + 250, 1000], fill=170)
    L.dk.rectangle([cx - 300, 1000, cx + 300, 1016], fill=255)
    half = 1.15
    if lt < half:                                                          # oats tumble in, doors swing
        ph = (lt * 2.6) % 1.0; ang = max(0, math.sin(ph * math.pi)) * 0.9
        doors(L, cx, cy, ang)
        for k in range(5):
            u = ((lt * 1.6 + k * 0.2) % 1.0)
            x = cx - 30 + 60 * math.sin(k * 2.1); y = 300 + u * 520
            if y < 620: L.dk.ellipse([x - 16, y - 9, x + 16, y + 9], fill=255)
        text(L, "IN ✓", 160, 330, SLAB, 70, layer="k", slam=False) if False else None
        L.dk.text((cx - 360, 330), "IN", font=SLAB(84), fill=255, anchor="lm")
        L.dk.polygon([(cx - 330, 360), (cx - 270, 360), (cx - 300, 400)], fill=255) if False else None
        _arrow(L.dk, cx - 200, 290, cx - 70, 380)
    else:
        doors(L, cx, cy, 0)
        bump = math.sin(min(1, (lt - half) / 0.35) * math.pi) * 0.25
        for k in range(3):
            y = 900 - 120 * abs(math.sin((lt - half) * 5 + k))
            L.dk.ellipse([cx - 80 + k * 80 - 14, y - 9, cx - 80 + k * 80 + 14, y + 9], fill=255)
        u = (lt - half - 0.25) / 0.3
        if u > 0:                                                          # plank nailed across
            e = back(min(1, u)); yy = 770 - 60 * (1 - e)
            plank = Image.new("L", (PW, PH), 0); dp = ImageDraw.Draw(plank)
            dp.rectangle([cx - 330, yy - 52, cx + 330, yy + 52], fill=255)
            plank = plank.rotate(-7, center=(cx, yy), resample=Image.BICUBIC)
            for ch in (L.k, L.h, L.t): ch.paste(0, (0, 0), plank)
            L.r.paste(255, (0, 0), plank)
            tx = Image.new("L", (PW, PH), 0); dt = ImageDraw.Draw(tx)
            dt.text((cx, yy + 4), "NO WAY OUT", font=RYE(78), fill=255, anchor="mm")
            for nx in (cx - 300, cx + 300): dt.ellipse([nx - 10, yy - 10, nx + 10, yy + 10], fill=255)
            tx = tx.rotate(-7, center=(cx, yy), resample=Image.BICUBIC)
            L.r.paste(0, (0, 0), tx)
        L.dk.text((cx - 360, 330), "OUT", font=SLAB(84), fill=255, anchor="lm")
        L.dr.line([(cx - 375, 300), (cx - 175, 360)], fill=255, width=14); L.dr.line([(cx - 375, 360), (cx - 175, 300)], fill=255, width=14)
    text(L, "Lets food in. Almost never out.", PW / 2, 1150, FELL, 54, slam=False)
    return L

def _arrow(d, x0, y0, x1, y1, w=10):
    d.line([(x0, y0), (x1, y1)], fill=255, width=w)
    a = math.atan2(y1 - y0, x1 - x0)
    d.polygon([(x1 + 22 * math.cos(a), y1 + 22 * math.sin(a)), (x1 + 22 * math.cos(a + 2.4), y1 + 22 * math.sin(a + 2.4)), (x1 + 22 * math.cos(a - 2.4), y1 + 22 * math.sin(a - 2.4))], fill=255)

def fluid(L, m, level_y, wob):
    f = Image.new("L", (PW, PH), 0); d = ImageDraw.Draw(f)
    pts = [(x, level_y + 8 * math.sin(x / 40 + T_NOW * 6) * wob) for x in range(0, PW + 20, 20)]
    d.polygon(pts + [(PW, PH), (0, PH)], fill=255)
    f = ImageChops.multiply(f, m)
    L.x.paste(255, (0, 0), f)

def S_swell(sc, lt, dur):
    L = Layer(); border(L)
    text(L, "BACKED UP", PW / 2, 150, RYE, 140, layer="r", u=lt / 0.3 + 0.2)
    rules(L, 240, double=False)
    cx, cy = PW / 2 - 40, 860
    sw = 0.32 * ease(lt / max(0.5, dur - 0.3))
    m = stomach_mask(cx, cy, 0.95, sw, wob=0.02 + sw * 0.05)
    L.t.paste(110, (0, 0), m); L.k.paste(255, (0, 0), outline_of(m, 9))
    lvl = 1060 - 330 * ease(lt / max(0.5, dur - 0.2)) - 140 * sw
    fluid(L, m, lvl, 1.0)
    ex = cx - 33; esophagus(L, ex, 310, 860 - 160 * (1 + sw * 0.5) - 40, 62)
    vy = 860 - 160 * (1 + sw * 0.5) - 40
    valve(L, ex, vy, 62, lock=1.0)
    for k in range(3):                                                     # pressure pushes up, bounces off the valve
        u = (lt * 2.2 + k / 3) % 1
        y = vy + 150 - 110 * math.sin(u * math.pi)
        _arrow(L.dr, ex - 70 + k * 70, y + 60, ex - 70 + k * 70, y, 8)
    gauge(L, PW - 190, 420, 120, 0.2 + 0.55 * ease(lt / max(0.5, dur)))
    return L

def S_burst(sc, lt, dur):
    L = Layer(); border(L)
    shake = 4 * math.sin(lt * 60) if lt > 0.4 else 0
    text(L, "DANGER", PW / 2 + shake, 170, SAN, 220, layer="r", u=lt / 0.25 + 0.2)
    rules(L, 290, double=False)
    cx, cy = PW / 2 - 30 + shake, 870
    m = stomach_mask(cx, cy, 0.95, 0.36 + 0.04 * math.sin(lt * 20), wob=0.04)
    L.t.paste(110, (0, 0), m); L.k.paste(255, (0, 0), outline_of(m, 11))
    fluid(L, m, 700, 1.6)
    ex = cx - 33; vy = 860 - 160 * 1.18 - 40
    esophagus(L, ex, 340, vy, 62); valve(L, ex, vy, 62, lock=1.0)
    g = ease((lt - 0.35) / 1.2)                                            # cracks spread
    r = random.Random(5)
    for k in range(5):
        a0 = r.uniform(0, 2 * math.pi); x, y = cx + 120 * math.cos(a0), cy + 60 + 110 * math.sin(a0)
        pts = [(x, y)]
        for j in range(6):
            a0 += r.uniform(-0.8, 0.8); x += 34 * math.cos(a0); y += 34 * math.sin(a0); pts.append((x, y))
        n = int(len(pts) * g)
        if n >= 2: L.dk.line(pts[:n], fill=255, width=6, joint="curve")
    gauge(L, PW - 180, 440, 115, 1.0 + 0.03 * math.sin(lt * 40))
    stamp(L, "BURST RISK", PW / 2, 1240, 92, 8, (lt - 1.1) / 0.6)
    return L

def S_tube(sc, lt, dur):
    L = Layer(); border(L)
    text(L, "THE VET'S FIX", PW / 2, 140, RYE, 118, u=lt / 0.3 + 0.2)
    rules(L, 220, double=False)
    ox, oy, s = 70, 360, 0.84
    horse(L, ox, oy, s, lt + 2.0, breathe=False)
    sx, sy = ox + 540 * s, oy + 360 * s                                    # stomach window in the body
    win = Image.new("L", (PW, PH), 0); ImageDraw.Draw(win).ellipse([sx - 120, sy - 72, sx + 120, sy + 72], fill=255)
    L.k.paste(0, (0, 0), win); L.dk.ellipse([sx - 120, sy - 72, sx + 120, sy + 72], outline=255, width=6)
    L.t.paste(90, (0, 0), win)
    drain = ease((lt - 1.3) / 1.4)
    fl = Image.new("L", (PW, PH), 0); ImageDraw.Draw(fl).rectangle([0, sy - 40 + 100 * drain, PW, PH], fill=255)
    L.x.paste(255, (0, 0), ImageChops.multiply(fl, win))
    path = [(ox - 40 * s, oy + 420 * s), (ox + 30 * s, oy + 330 * s), (ox + 118 * s, oy + 287 * s), (ox + 180 * s, oy + 255 * s),
            (ox + 225 * s, oy + 285 * s), (ox + 280 * s, oy + 360 * s), (ox + 360 * s, oy + 380 * s), (sx - 60, sy)]
    seg = []                                                               # resample to even steps
    for i in range(len(path) - 1):
        a, b = path[i], path[i + 1]; n = max(2, int(math.dist(a, b) / 6))
        seg += [(a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n) for k in range(n)]
    n = int(len(seg) * ease(lt / 1.3))
    if n > 2:
        L.dk.line(seg[:n], fill=0, width=30, joint="curve"); L.dx.line(seg[:n], fill=0, width=30)
        L.dr.line(seg[:n], fill=255, width=16, joint="curve")
        L.dk.line(seg[:n], fill=0, width=0) if False else None
    if lt > 0.6:
        u = (lt - 0.6) / 0.3
        L.dk.line([(ox - 30 * s, oy + 440 * s), (250, 1060)], fill=255, width=4) if u > 0 else None
        text(L, "TUBE THROUGH", 310, 1100, SLAB, 56, layer="r", u=u)
        text(L, "THE NOSE", 310, 1162, SLAB, 56, layer="r", u=u - 0.3)
    if drain > 0:                                                          # drips into a bucket
        bx, by = PW - 190, 1200
        L.dk.polygon([(bx - 90, by - 70), (bx + 90, by - 70), (bx + 70, by + 70), (bx - 70, by + 70)], fill=255)
        L.dk.arc([bx - 90, by - 150, bx + 90, by - 20], 200, 340, fill=255, width=6)
        L.dk.rectangle([bx - 78, by - 56, bx + 78, by - 46], fill=0)
        text(L, "DRAINED", bx, by + 112, SLAB, 46, u=(lt - 2.2) / 0.3)
    return L

def horseshoe(d, cx, cy, R, fill=255):
    d.arc([cx - R, cy - R, cx + R, cy + R], -230 + 90, 50 + 90, fill=fill, width=int(R * 0.42))
    for k in range(6):
        a = math.radians(140 + k * 52) if k < 3 else math.radians(140 + (k + 1) * 52)
    for a in (150, 185, 220, 320, 355, 30):
        ar = math.radians(a + 90 - 90)
        x = cx + R * 0.79 * math.cos(math.radians(a)); y = cy + R * 0.79 * math.sin(math.radians(a))

def S_end(sc, lt, dur):
    L = Layer(); border(L)
    text(L, "SOUNDS FAKE?", PW / 2, 210, RYE, 130, slam=False)
    rules(L, 320)
    click = sc.get("click_at", 0.45); on = ease((lt - click) / 0.25)
    cx, cy = PW / 2, 620
    L.dk.rounded_rectangle([cx - 340, cy - 70, cx + 340, cy + 70], 20, fill=255)
    L.dk.rounded_rectangle([cx - 324, cy - 54, cx + 324, cy + 54], 14, fill=0)
    L.dh.rounded_rectangle([cx - 324, cy - 54, cx + 324, cy + 54], 14, fill=255)
    for k in range(-2, 3): L.dk.line([(cx + k * 130, cy - 54), (cx + k * 130, cy + 54)], fill=255, width=3)
    kx = cx - 250 + 500 * on
    # horseshoe knob (opening down), red
    R = 78
    L.dk.ellipse([kx - R - 8, cy - R - 8, kx + R + 8, cy + R + 8], fill=0)
    L.dr.arc([kx - R, cy - R, kx + R, cy + R], 130 + 90 - 90 - 220 + 220 + 140, 40 + 360, fill=255, width=34) if False else None
    L.dr.arc([kx - R, cy - R, kx + R, cy + R], 140, 400, fill=255, width=34)
    L.dr.rectangle([kx - R * 0.98, cy + R * 0.4, kx - R * 0.98 + 30, cy + R * 0.78], fill=255) if False else None
    for a in (165, 205, 245, 295, 335, 375):
        x = kx + (R - 17) * math.cos(math.radians(a)); y = cy + (R - 17) * math.sin(math.radians(a))
        L.dr.ellipse([x - 5, y - 5, x + 5, y + 5], fill=0)
    fy = 820
    if on < 0.5:
        text(L, "FAKE", cx - 220, fy, RYE, 110, slam=False); text(L, "TRUE", cx + 220, fy, RYE, 110, slam=False)
    else:
        text(L, "FAKE", cx - 220, fy, RYE, 110, slam=False)
        L.dr.line([(cx - 350, fy), (cx - 90, fy)], fill=255, width=14)
        stamp(L, "TRUE", cx + 220, fy, 110, -6, (lt - click) / 0.4)
    if on >= 0.5: text(L, "IT'S TRUE.", PW / 2, 1040, SAN, 170, layer="r", u=(lt - click - 0.1) / 0.3)
    if lt > click + 0.5: text(L, "FOLLOW FOR MORE", PW / 2, 1210, SLAB, 70, u=(lt - click - 0.5) / 0.3)
    for x in (150, PW - 150): star(L.dk, x, 1210, 22)
    return L

SCENES = dict(hook=S_hook, tease=S_tease, valve=S_valve, doors=S_doors, swell=S_swell, burst=S_burst, tube=S_tube, end=S_end)

# ---------- wall ----------
def build_wall():
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    pw_ = 154; idx = (X // pw_).astype(int); lx = X - idx * pw_
    tone_ = np.array([0.0, 0.08, -0.06, 0.04, -0.03, 0.07, -0.08, 0.02])[idx % 8]
    lf = _lowfreq(H, W, 60, 1, 21)
    grain = np.sin(Y * 0.02 + lx * 0.3 + lf * 4 + idx * 3.0 + np.sin(Y * 0.003 + idx) * 6) * 0.5 + 0.5
    fine = _lowfreq(H, W, 3, 1, 22) * 0.5 + 0.5
    base = np.array([118, 92, 66], np.float32); hi = np.array([168, 138, 104], np.float32)
    v = np.clip(0.35 + tone_ + 0.35 * grain ** 3 + 0.18 * fine, 0, 1)
    img = base * (0.55 + 0.45 * v[..., None]) + (hi - base) * (v[..., None] - 0.5) * 0.6
    gap = np.exp(-((np.minimum(lx, pw_ - lx)) / 3.0) ** 2); img *= (1 - 0.75 * gap)[..., None]
    img *= (1 - 0.12 * np.exp(-((np.minimum(lx, pw_ - lx) - 7) / 5.0) ** 2))[..., None]
    for _ in range(9):                                                     # knots
        kx, ky = rng.uniform(0, W), rng.uniform(0, H); r = rng.uniform(8, 16)
        d = np.sqrt(((X - kx) / r) ** 2 + ((Y - ky) / (r * 1.6)) ** 2); img *= (1 - 0.45 * np.exp(-d ** 2) - 0.1 * (np.abs(np.sin(d * 4)) * np.exp(-d / 3)))[..., None]
    light = 1.08 - 0.38 * np.clip(((X - 260) / W) ** 2 + ((Y - 300) / H) ** 2 * 1.4, 0, 1)
    img *= light[..., None]
    return img.clip(0, 255)
WALL = build_wall()
_wim = Image.fromarray(WALL.astype(np.uint8)); _wd = ImageDraw.Draw(_wim)
# burnt wooden sign at the bottom
SX0, SY0, SX1, SY1 = 150, 1740, W - 150, 1858
_wd.rectangle([SX0 + 6, SY0 + 8, SX1 + 6, SY1 + 8], fill=(40, 28, 20))
_wd.rectangle([SX0, SY0, SX1, SY1], fill=(150, 108, 66)); _wd.rectangle([SX0, SY0, SX1, SY1], outline=(70, 46, 28), width=4)
_wd.text((W / 2, SY0 + 46), "SOUNDS FAKE", font=RYE(50), fill=(52, 30, 18), anchor="mm")
_wd.text((W / 2, SY0 + 92), "FRONTIER FACTS  ·  No. 68", font=SLAB(24), fill=(70, 42, 24), anchor="mm")
for sx in (SX0 + 22, SX1 - 22): _wd.ellipse([sx - 8, (SY0 + SY1) / 2 - 8, sx + 8, (SY0 + SY1) / 2 + 8], fill=(60, 56, 54))
_wd.rounded_rectangle([40, H - 26, W - 40, H - 12], 7, fill=(36, 24, 16))
WALL = np.asarray(_wim, np.float32)
# poster drop shadow (static)
_sh = Image.new("L", (W, H), 0); ImageDraw.Draw(_sh).rectangle([PX0 + 8, PY0 + 14, PX0 + PW + 8, PY0 + PH + 14], fill=150)
SHADOW = np.asarray(_sh.filter(ImageFilter.GaussianBlur(14)), np.float32)[..., None] / 255

def nails(d, x0, y0, x1, y1):
    for nx, ny in ((x0 + 24, y0 + 22), (x1 - 24, y0 + 22), (x0 + 24, y1 - 22), (x1 - 24, y1 - 22)):
        d.ellipse([nx - 11, ny - 11, nx + 13, ny + 13], fill=(40, 30, 24))
        d.ellipse([nx - 10, ny - 10, nx + 10, ny + 10], fill=(96, 90, 86)); d.ellipse([nx - 6, ny - 7, nx + 2, ny - 1], fill=(160, 154, 146))

# ---------- audio ----------
voice, words, total = narrate(spec, lead=0.08, default_gap=0.2, tail=0.7)
n = len(voice); music = np.zeros(n, np.float32)
def pluck(f, dur=1.6, bright=0.5, seed=0):
    N = int(SR / f); r = np.random.default_rng(seed); buf = r.uniform(-1, 1, N).astype(np.float32)
    out = np.zeros(int(dur * SR), np.float32); i = 0
    for k in range(len(out)):
        out[k] = buf[i]; nxt = (i + 1) % N
        buf[i] = 0.996 * (bright * buf[i] + (1 - bright) * buf[nxt]) if True else 0
        i = nxt
    return out
_pc = {}
def P(f, seed=0):
    k = (round(f, 2), seed % 3)
    if k not in _pc: _pc[k] = pluck(f, 1.6, 0.5, seed)
    return _pc[k]
BEAT = 60 / 92
chords = [[110.0, 164.81, 220.0, 261.63], [98.0, 146.83, 196.0, 246.94], [87.31, 130.81, 174.61, 220.0], [82.41, 123.47, 164.81, 207.65]]
for bar in range(int(total / (4 * BEAT)) + 1):
    ch = chords[bar % 4]
    for e in range(8):
        tt_ = bar * 4 * BEAT + e * BEAT / 2
        f = ch[0] if e % 4 == 0 else ch[1 + (e % 3)]
        place(music, tt_, P(f, e), 0.16 if e % 4 == 0 else 0.1)
    place(music, bar * 4 * BEAT, tone(ch[0] / 2, 4 * BEAT, decay=0.9, harm=(1, 2, 3, 4, 5)), 0.05)     # drone
def block(f, seed):
    t = np.arange(int(0.06 * SR)) / SR
    return (np.sin(2 * np.pi * f * t) + 0.3 * np.random.default_rng(seed).normal(0, 1, len(t))) * np.exp(-t * 90)
for k in range(int(total / BEAT) + 1):                                     # clip-clop
    place(music, k * BEAT, block(820, k), 0.1); place(music, k * BEAT + BEAT * 0.3, block(620, k + 99), 0.07)
hook_hit(music, 0.34)
def slap(at, g=0.3):
    t = np.arange(int(0.3 * SR)) / SR; nz = np.random.default_rng(int(at * 100)).normal(0, 1, len(t))
    nz = np.convolve(nz, np.ones(8) / 8, mode="same")
    place(music, at, nz * np.exp(-t * 28) * 1.4 + np.sin(2 * np.pi * (70 + 60 * np.exp(-t * 30)) * t) * np.exp(-t * 16), g)
TRANS = 0.32
for s_ in scene_starts(spec):
    whoosh(music, s_ - 0.12, 0.06); slap(s_ - 0.12 + TRANS * 0.9, 0.3)
    for j in range(2): place(music, s_ + 0.3 + j * 0.13, block(1500, j), 0.12)           # nail taps
L_ = spec["lines"]
for st in (L_[3]["_s"] + 1.15 + 0.25, L_[5]["_s"] + 1.1, L_[-1]["_s"] - 0.12 + 0.45):
    t = np.arange(int(0.25 * SR)) / SR; place(music, st, np.sin(2 * np.pi * (60 + 50 * np.exp(-t * 30)) * t) * np.exp(-t * 18), 0.35)
write_audio(voice, music, work + "_audio.wav", music_gain=0.5, duck=0.4)

# ---------- captions: handbill strip nailed across the wall ----------
groups = caption_groups(words, 4)
TY0, TY1 = 1560, 1696
_strip = Image.new("L", (W, TY1 - TY0), 0); _sd = ImageDraw.Draw(_strip)
_r2 = random.Random(4)
_sd.polygon([(14 + _r2.uniform(-6, 6), 0)] + [(W - 14 + _r2.uniform(-8, 8), y) for y in range(0, TY1 - TY0 + 1, 17)] +
            [(14 + _r2.uniform(-8, 8), y) for y in range(TY1 - TY0, -1, -17)], fill=255)
STRIP_A = np.asarray(_strip, np.float32)[..., None] / 255
STRIP_RGB = (PAPER[None, None] + _lowfreq(TY1 - TY0, W, 40, 8, 31)[..., None] + np.random.default_rng(3).normal(0, 2.5, (TY1 - TY0, W, 1))).clip(0, 255)
def caption(im, t):
    d = ImageDraw.Draw(im)
    gi, g = group_at(groups, words, t)
    if g is None: return
    ws = [words[i][0].upper() for i in g]; size = 70
    while d.textlength(" ".join(ws), font=SLAB(size)) > W - 140 and size > 34: size -= 2
    f = SLAB(size); tw = d.textlength(" ".join(ws), font=f); x = (W - tw) / 2; y = (TY0 + TY1) / 2 + 2
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2]
        col = (170, 38, 26) if on else (30, 22, 18)
        d.text((x, y), w, font=f, fill=col, anchor="lm")
        if on: d.rectangle([x, y + size * 0.48, x + d.textlength(w, font=f), y + size * 0.48 + 7], fill=col)
        x += d.textlength(w + " ", font=f)

# ---------- frame assembly ----------
_cache = {}
def scene_rgb(idx, lt):
    ln = spec["lines"][idx]; dur = ln["_se"] - ln["_s"]
    return compose(SCENES[ln["scene"]["type"]](ln["scene"], lt, dur))
def final_rgb(idx):
    if idx not in _cache:
        ln = spec["lines"][idx]; _cache[idx] = scene_rgb(idx, ln["_se"] - ln["_s"] + 0.12)
    return _cache[idx]

def put_poster(img, rgb, p=1.0, ang=0.0, seed=0):
    """Composite a poster onto the wall; p<1 = still dropping in (bigger, higher, tilted, softer shadow)."""
    if p >= 1 and ang == 0:
        sh = SHADOW
        img[:] = img * (1 - 0.55 * sh)
        a = PAPER_A[..., None]; sl = img[PY0:PY0 + PH, PX0:PX0 + PW]; sl[:] = sl * (1 - a) + rgb * a
        return
    e = eout(p); sc = 1 + 0.14 * (1 - e); rot = ang + 4.5 * (1 - e) * (1 if seed % 2 else -1)
    rgba = np.concatenate([rgb, PAPER_A[..., None] * 255], 2).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(rgba, "RGBA")
    nw, nh = int(PW * sc), int(PH * sc)
    im = im.resize((nw, nh), Image.BILINEAR).rotate(rot, resample=Image.BILINEAR, expand=True)
    cx = PX0 + PW / 2; cy = PY0 + PH / 2 - 90 * (1 - e)
    x0 = int(cx - im.width / 2); y0 = int(cy - im.height / 2)
    off = 8 + 40 * (1 - e)                                                # shadow grows while lifted
    sh = Image.new("L", (W, H), 0); sh.paste(im.split()[3], (x0 + int(off * 0.6), y0 + int(off)))
    sh = np.asarray(sh.filter(ImageFilter.GaussianBlur(10 + 20 * (1 - e))), np.float32)[..., None] / 255
    img[:] = img * (1 - (0.55 - 0.2 * (1 - e)) * sh)
    base = Image.fromarray(img.clip(0, 255).astype(np.uint8)); base.paste(im, (x0, y0), im)
    img[:] = np.asarray(base, np.float32)

def frame(t, fi):
    global T_NOW
    T_NOW = t
    lines = spec["lines"]; idx = 0
    for i, ln in enumerate(lines):
        if ln["_s"] - 0.12 <= t: idx = i
    ln = lines[idx]; lt = max(0.0, t - ln["_s"] + 0.12)
    img = WALL.copy()
    if idx > 0 and lt < TRANS:
        put_poster(img, final_rgb(idx - 1))
        put_poster(img, scene_rgb(idx, lt), p=lt / TRANS, seed=idx)
        pp = lt / TRANS
    elif idx == len(lines) - 1 and t > total - 0.42:                       # loop: slap the hook poster back on
        put_poster(img, scene_rgb(idx, lt))
        T_NOW = 0.0; hk = scene_rgb(0, 0.0); T_NOW = t
        put_poster(img, hk, p=(t - (total - 0.42)) / 0.42, seed=1)
    else:
        put_poster(img, scene_rgb(idx, lt))
    im = Image.fromarray(img.clip(0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    nails(d, PX0, PY0, PX0 + PW, PY0 + PH) if (idx == 0 or lt >= TRANS) else None
    # dust puff right after a slap
    if idx > 0 and TRANS <= lt < TRANS + 0.5:
        u = (lt - TRANS) / 0.5; r = random.Random(idx)
        for k in range(22):
            side = -1 if k % 2 else 1
            x = (PX0 if side < 0 else PX0 + PW) + side * (10 + 120 * u * r.uniform(0.4, 1)); y = PY0 + r.uniform(0.05, 1) * PH
            rr = 6 + 14 * u; a = int(90 * (1 - u))
            d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=(200, 180, 150)) if a > 40 else None
    # caption strip
    arr = np.asarray(im, np.float32).copy()
    sl = arr[TY0:TY1]; sl[:] = sl * (1 - STRIP_A * 0.55) * 1.0
    arr[TY0 + 6:TY1 + 6] = arr[TY0 + 6:TY1 + 6] * (1 - 0.35 * STRIP_A)
    sl = arr[TY0:TY1]; sl[:] = sl * (1 - STRIP_A) + STRIP_RGB * STRIP_A
    # floating dust motes in the sunlight
    im = Image.fromarray(arr.clip(0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    for k in range(18):
        r = random.Random(k); x = (r.uniform(0, W) + t * r.uniform(8, 22)) % W; y = (r.uniform(0, 1500) + 20 * math.sin(t * 0.7 + k)) % 1500
        a = 0.5 + 0.5 * math.sin(t * 2 + k); s = r.uniform(1.5, 3.2)
        if a > 0.3: d.ellipse([x - s, y - s, x + s, y + s], fill=(250, 236, 200))
    nails(d, 0, TY0, W, TY1)
    caption(im, t)
    pw = int((W - 84) * min(1, t / total))
    if pw > 0: d.rounded_rectangle([42, H - 24, 42 + pw, H - 14], 5, fill=(196, 64, 36))
    return im.tobytes()

if __name__ == "__main__":
    print(f"total {total:.2f}s; starts", [round(l['_s'], 2) for l in spec['lines']])
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), 0)).save(f"{work}_f{tt_}.png")
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
