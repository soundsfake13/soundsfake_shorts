"""LONG-FORM (16:9, 1920x1080) — 'Sounds Fake: Deep Dive' ep13: THE ANCIENT WORLD.
Look: lamplit dark stone, carved gold inscriptional type (Cinzel) with a soft glow, terracotta + lapis accents,
clay tablets with pressed cuneiform wedges, drifting dust motes in the lamplight. Based on engine/long/space_deep_dive.py
(via the ep05 history engine structure).
Usage: python3 engine/long/ep13_ancient.py spec.json out.mp4 [t1,t2,... preview]
"""
import json, math, os, random, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import core
from core import narrate, write_audio, caption_groups, group_at, ease, eout, back, tone, place, hook_hit, whoosh, SR

W, H, FPS = 1920, 1080, 30
spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]
rng = np.random.default_rng(13); random.seed(13)
FD = os.environ.get("FONT_DIR", "/usr/share/fonts/opentype/inter/").rstrip("/") + "/"
ED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fonts") + "/"
try:
    from fontTools.ttLib import TTFont
    CINZEL_CM = set(TTFont(ED + "Cinzel[wght].ttf").getBestCmap())
except Exception:
    CINZEL_CM = set(range(32, 127))
_fc = {}
def F(s, w="Black"):
    k = (int(s), w)
    if k not in _fc:
        if w in ("cinzel", "cinzelB"):
            f = ImageFont.truetype(ED + "Cinzel[wght].ttf", int(s))
            try: f.set_variation_by_name("Black" if w == "cinzelB" else "Bold")
            except Exception: pass
            _fc[k] = f
        else: _fc[k] = ImageFont.truetype(f"{FD}InterDisplay-{w}.otf", int(s))
    return _fc[k]
def fit_font(s, w):
    if w.startswith("cinzel") and any(ord(c) not in CINZEL_CM for c in s): return "Black"
    return w

BG = (26, 20, 16)
STONE, CREAM, GOLD, GOLD_D, TERRA, LAPIS, CLAY, CLAY_D, SAND, DIM = (58, 46, 36), (244, 232, 204), (232, 180, 84), (150, 104, 40), (214, 96, 56), (58, 100, 178), (184, 140, 98), (120, 86, 56), (214, 186, 130), (150, 130, 104)

# ---------------- background: lamplit stone (static) + per-frame drifting dust ----------------
def lowf(h, w, cell, seed):
    r = np.random.default_rng(seed); s = r.random((h // cell + 2, w // cell + 2)).astype(np.float32)
    return np.asarray(Image.fromarray((s * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)).astype(np.float32) / 255
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
lamp = np.clip(1 - (((xx - W * 0.5) / (W * 0.75)) ** 2 + ((yy - H * 0.38) / (H * 0.85)) ** 2), 0, 1) ** 1.4
S = np.array(BG, np.float32) * (0.55 + 0.75 * lamp[..., None])
S += (lowf(H, W, 160, 3) - 0.5)[..., None] * np.array([18, 14, 10], np.float32)
S += (lowf(H, W, 24, 4) - 0.5)[..., None] * 8
S += rng.normal(0, 2.2, (H, W, 1)).astype(np.float32)
BG_IMG = Image.fromarray(np.clip(S, 0, 255).astype(np.uint8))
MOTES = [(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(4, 16), rng.uniform(1.2, 3.2), rng.uniform(0, 6.28)) for _ in range(46)]

def stone(t):
    img = BG_IMG.copy(); d = ImageDraw.Draw(img)
    for (x0, y0, sp, r, ph) in MOTES:
        x = (x0 + 9 * math.sin(t * 0.3 + ph)) % W; y = (y0 - sp * t) % H
        b = 0.5 + 0.5 * math.sin(t * 1.3 + ph); c = tuple(int(BG[i] + (GOLD[i] - BG[i]) * (0.25 + 0.35 * b)) for i in range(3))
        d.ellipse([x - r, y - r, x + r, y + r], fill=c)
    return img

def halo(img, cx, cy, r, col, strength=160):
    x0, y0 = int(max(0, cx - 2 * r)), int(max(0, cy - 2 * r)); x1, y1 = int(min(W, cx + 2 * r)), int(min(H, cy + 2 * r))
    if x1 <= x0 or y1 <= y0: return
    g = Image.new("L", (x1 - x0, y1 - y0), 0); ImageDraw.Draw(g).ellipse([cx - r - x0, cy - r - y0, cx + r - x0, cy + r - y0], fill=strength)
    img.paste(Image.new("RGB", g.size, col), (x0, y0), g.filter(ImageFilter.GaussianBlur(r * 0.5)))

# ---------------- type ----------------
def mix(c, b, u): return tuple(int(c[i] * u + b[i] * (1 - u)) for i in range(3))
def text(img, s, size, x, y, col=CREAM, w="cinzel", anchor="mm", u=1.0, maxw=W - 220, glow=False, bg=BG):
    if u <= 0: return
    w = fit_font(s, w); d = ImageDraw.Draw(img)
    while d.textlength(s, font=F(size, w)) > maxw and size > 24: size -= 4
    f = F(size, w); y = y + (1 - min(1, u)) * 24; uu = min(1.0, u)
    if glow and uu > 0.05:
        bb = [int(v) for v in d.textbbox((x, y), s, font=f, anchor=anchor)]; pad = int(size * 0.6)
        m = Image.new("L", (bb[2] - bb[0] + 2 * pad, bb[3] - bb[1] + 2 * pad), 0)
        ImageDraw.Draw(m).text((x - bb[0] + pad, y - bb[1] + pad), s, font=f, fill=int(150 * uu), anchor=anchor)
        m = m.filter(ImageFilter.GaussianBlur(size * 0.16))
        img.paste(Image.new("RGB", m.size, col), (bb[0] - pad, bb[1] - pad), m); d = ImageDraw.Draw(img)
    d.text((x, y), s, font=f, fill=mix(col, bg, uu), anchor=anchor)

def pill(img, s, size, x, y, fill=TERRA, ink=CREAM, u=1.0):
    if u <= 0: return
    d = ImageDraw.Draw(img); f = F(size, "Bold"); tw = d.textlength(s, font=f); y = y + (1 - min(1, u)) * 16
    d.rounded_rectangle([x - tw / 2 - 30, y - size * 0.78, x + tw / 2 + 30, y + size * 0.78], int(size * 0.3), fill=mix(fill, BG, min(1, u)))
    d.text((x, y), s, font=f, fill=mix(ink, BG, min(1, u)), anchor="mm")

def grule(d, x0, x1, y, col=GOLD):
    d.line([(x0, y), (x1, y)], fill=col, width=3); m = (x0 + x1) / 2
    d.polygon([(m - 14, y), (m, y - 14), (m + 14, y), (m, y + 14)], fill=col)
    for xe in (x0, x1): d.ellipse([xe - 5, y - 5, xe + 5, y + 5], fill=col)

def fmtyear(y):
    if y < 0: return f"{-y:,} BC" if -y >= 10000 else f"{-y} BC"
    return f"AD {y}" if y < 1000 else str(y)

def roman(n): return ["", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"][n]

# ---------------- stamp ----------------
_st = {}
def stamp_img(s, size=150, col=TERRA, rot=-7):
    k = (s, size, rot)
    if k not in _st:
        f = F(size, "Black"); tw = int(ImageDraw.Draw(Image.new("L", (1, 1))).textlength(s, font=f))
        w_, h_ = tw + 120, int(size * 1.7)
        m = Image.new("L", (w_, h_), 0); dd = ImageDraw.Draw(m)
        dd.rounded_rectangle([8, 8, w_ - 8, h_ - 8], 18, outline=255, width=12)
        dd.text((w_ / 2, h_ / 2 + 4), s, font=f, fill=255, anchor="mm")
        nz = np.random.default_rng(len(s)).random((h_, w_))
        a = np.asarray(m).astype(np.float32) * (0.6 + 0.4 * (nz > 0.2))
        m = Image.fromarray(a.astype(np.uint8)).rotate(rot, expand=True, resample=Image.BICUBIC)
        rgba = Image.new("RGBA", m.size, col + (0,)); rgba.putalpha(m.point(lambda v: int(v * 0.95)))
        _st[k] = rgba
    return _st[k]

def put_stamp(img, s, x, y, lt, at=0.3, size=150, col=TERRA, rot=-7):
    if lt < at: return
    p = min(1.0, (lt - at) / 0.22); sc = 1.0 + 0.7 * (1 - p) ** 2
    sp = stamp_img(s, size, col, rot)
    if sc != 1.0: sp = sp.resize((int(sp.width * sc), int(sp.height * sc)), Image.BILINEAR)
    if p < 1: a = sp.getchannel("A").point(lambda v: int(v * p)); sp = sp.copy(); sp.putalpha(a)
    img.paste(sp, (int(x - sp.width / 2), int(y - sp.height / 2)), sp)

# ---------------- drawings ----------------
def wedge(d, x, y, s, col, kind):
    """one cuneiform impression: 0 horizontal, 1 vertical, 2 diagonal (Winkelhaken)."""
    if kind == 0:
        d.polygon([(x, y - 7 * s), (x + 10 * s, y), (x, y + 7 * s)], fill=col); d.line([(x + 8 * s, y), (x + 34 * s, y)], fill=col, width=max(2, int(3 * s)))
    elif kind == 1:
        d.polygon([(x - 7 * s, y), (x, y + 10 * s), (x + 7 * s, y)], fill=col); d.line([(x, y + 8 * s), (x, y + 32 * s)], fill=col, width=max(2, int(3 * s)))
    else:
        d.polygon([(x, y), (x + 14 * s, y - 9 * s), (x + 9 * s, y + 9 * s)], fill=col)

def clay_tablet(img, cx, cy, tw, th, prog=1.0, seed=1, rows=None, s=1.0, col=CLAY, song=False):
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([cx - tw / 2 + 12, cy - th / 2 + 16, cx + tw / 2 + 12, cy + th / 2 + 16], int(tw * 0.12), fill=(14, 10, 8))
    d.rounded_rectangle([cx - tw / 2, cy - th / 2, cx + tw / 2, cy + th / 2], int(tw * 0.12), fill=col)
    d.rounded_rectangle([cx - tw / 2 + 10, cy - th / 2 + 10, cx + tw / 2 - 10, cy + th / 2 - 10], int(tw * 0.1), outline=mix(col, (255, 240, 210), 0.75), width=3)
    r = random.Random(seed); rows = rows or int((th - 80) / (48 * s)); ink = CLAY_D
    total = 0; marks = []
    for i in range(rows):
        y = cy - th / 2 + 60 * s + i * 48 * s
        if song and i == rows // 2: d.line([(cx - tw / 2 + 40, y - 18 * s), (cx + tw / 2 - 40, y - 18 * s)], fill=ink, width=4); d.line([(cx - tw / 2 + 40, y - 10 * s), (cx + tw / 2 - 40, y - 10 * s)], fill=ink, width=4)
        else: d.line([(cx - tw / 2 + 40, y + 22 * s), (cx + tw / 2 - 40, y + 22 * s)], fill=mix(ink, col, 0.35), width=2)
        x = cx - tw / 2 + 50 * s
        while x < cx + tw / 2 - 80 * s:
            k = r.choice((0, 0, 1, 2, 2)); marks.append((x, y, k)); x += r.uniform(22, 46) * s
    nshow = int(len(marks) * prog)
    for (x, y, k) in marks[:nshow]: wedge(d, x, y, s, ink, k)

def tpillar(d, x, base, h, w=None, col=(196, 176, 140), dark=(150, 128, 96), carve=None, glow=None):
    """a T-shaped stone pillar, front view."""
    w = w or h * 0.26
    d.polygon([(x - w / 2, base), (x - w / 2 * 0.92, base - h * 0.78), (x + w / 2 * 0.92, base - h * 0.78), (x + w / 2, base)], fill=col)
    d.polygon([(x - w * 1.25, base - h * 0.78), (x - w * 1.18, base - h), (x + w * 1.18, base - h), (x + w * 1.25, base - h * 0.78)], fill=col)
    d.line([(x - w * 1.25, base - h * 0.78), (x + w * 1.25, base - h * 0.78)], fill=dark, width=max(2, int(h / 120)))
    d.polygon([(x + w / 2 * 0.6, base), (x + w / 2 * 0.55, base - h * 0.78), (x + w / 2 * 0.92, base - h * 0.78), (x + w / 2, base)], fill=dark)
    if carve:
        s = w / 150
        for kind, fy in carve: animal(d, x - w * 0.05, base - h * fy, s, kind, dark)

def animal(d, x, y, s, kind, col):
    if kind == "fox":
        d.polygon([(x - 50 * s, y), (x + 30 * s, y - 8 * s), (x + 40 * s, y - 26 * s), (x + 48 * s, y - 10 * s), (x + 58 * s, y - 28 * s), (x + 60 * s, y - 4 * s), (x + 44 * s, y + 14 * s), (x - 40 * s, y + 16 * s)], fill=col)
        d.polygon([(x - 50 * s, y), (x - 90 * s, y + 20 * s), (x - 40 * s, y + 14 * s)], fill=col)
        for lx in (-34, -14, 18, 36): d.line([(x + lx * s, y + 12 * s), (x + lx * s, y + 46 * s)], fill=col, width=max(2, int(6 * s)))
    elif kind == "boar":
        d.ellipse([x - 54 * s, y - 26 * s, x + 40 * s, y + 24 * s], fill=col)
        d.polygon([(x + 30 * s, y - 18 * s), (x + 70 * s, y + 4 * s), (x + 30 * s, y + 18 * s)], fill=col)
        for k in range(6): d.line([(x - 40 * s + k * 14 * s, y - 24 * s), (x - 36 * s + k * 14 * s, y - 38 * s)], fill=col, width=max(2, int(4 * s)))
        for lx in (-36, -14, 12, 28): d.line([(x + lx * s, y + 16 * s), (x + lx * s, y + 44 * s)], fill=col, width=max(2, int(7 * s)))
    elif kind == "snake":
        pts = [(x - 60 * s + k * 8 * s, y + 14 * s * math.sin(k * 0.7)) for k in range(16)]
        d.line(pts, fill=col, width=max(2, int(8 * s)), joint="curve"); d.ellipse([pts[-1][0] - 8 * s, pts[-1][1] - 7 * s, pts[-1][0] + 10 * s, pts[-1][1] + 7 * s], fill=col)
    else:   # scorpion
        d.ellipse([x - 30 * s, y - 12 * s, x + 20 * s, y + 12 * s], fill=col)
        pts = [(x - 30 * s, y), (x - 50 * s, y - 14 * s), (x - 52 * s, y - 34 * s), (x - 38 * s, y - 44 * s)]
        d.line(pts, fill=col, width=max(2, int(6 * s)), joint="curve")
        for k in (-1, 1):
            d.line([(x + 18 * s, y + 4 * k * s), (x + 40 * s, y + 18 * k * s), (x + 50 * s, y + 8 * k * s)], fill=col, width=max(2, int(5 * s)))
            for j in range(3): d.line([(x - 18 * s + j * 12 * s, y), (x - 24 * s + j * 12 * s, y + 22 * k * s)], fill=col, width=max(1, int(3 * s)))

def person(d, x, base, h, col):
    """generic standing figure silhouette (no likeness), for scale."""
    hr = h * 0.075
    d.ellipse([x - hr, base - h, x + hr, base - h + 2 * hr], fill=col)
    d.rounded_rectangle([x - h * 0.11, base - h + 2.2 * hr, x + h * 0.11, base - h * 0.45], int(h * 0.05), fill=col)
    d.rectangle([x - h * 0.09, base - h * 0.47, x - h * 0.015, base], fill=col); d.rectangle([x + h * 0.015, base - h * 0.47, x + h * 0.09, base], fill=col)
    d.rectangle([x - h * 0.16, base - h + 2.4 * hr, x - h * 0.115, base - h * 0.5], fill=col); d.rectangle([x + h * 0.115, base - h + 2.4 * hr, x + h * 0.16, base - h * 0.5], fill=col)

def pyramid(d, cx, base, w, col=(226, 214, 186), dark=(176, 156, 120), u=1.0):
    h = w * 0.62 * u
    d.polygon([(cx - w / 2, base), (cx, base - h), (cx + w / 2, base)], fill=col)
    d.polygon([(cx, base - h), (cx + w / 2, base), (cx + w * 0.12, base)], fill=dark)

# ---------------- beats ----------------
def b_cold(sc, lt, dur, t):
    img = stone(t); size = sc.get("size", 120); d = ImageDraw.Draw(img)
    grule(d, W / 2 - 520 * ease(lt / 0.5), W / 2 + 520 * ease(lt / 0.5), 250)
    for i, s in enumerate(sc["lines"]):
        text(img, s, size, W / 2, 400 + i * size * 1.25, GOLD if i == 1 else CREAM, w="cinzelB", glow=i == 1, u=1.0 if i == 0 else ease((lt - 0.4) / 0.4))
    if "sub" in sc: pill(img, sc["sub"], 40, W / 2, 760, u=ease((lt - 0.8) / 0.4))
    return img

def b_chapter(sc, lt, dur, t):
    img = stone(t); d = ImageDraw.Draw(img); u = back(lt / 0.45)
    w_ = 640 * ease(lt / 0.5); grule(d, W / 2 - w_, W / 2 + w_, 215); grule(d, W / 2 - w_, W / 2 + w_, 830)
    text(img, f"CHAPTER {sc['ch']} OF 10", 38, W / 2, 285, DIM, w="Bold", u=ease(lt / 0.3))
    sz = int(260 * (0.85 + 0.15 * min(1, u)))
    text(img, roman(sc["ch"]), sz, W / 2, 465, GOLD, w="cinzelB", glow=True, u=min(1, u))
    text(img, sc["title"], 84, W / 2, 665, CREAM, w="cinzelB", u=ease((lt - 0.3) / 0.4))
    if "sub" in sc: text(img, sc["sub"], 42, W / 2, 760, TERRA, w="SemiBold", u=ease((lt - 0.6) / 0.4))
    return img

def b_text(sc, lt, dur, t):
    img = stone(t); size = sc.get("size", 100)
    for i, s in enumerate(sc["lines"]):
        acc = str(i) in sc.get("accent", {})
        text(img, s, size, W / 2, sc.get("y", 420) + i * size * 1.3, GOLD if acc else CREAM, w="cinzelB", glow=acc, u=ease((lt - i * 0.35) / 0.4))
    d = ImageDraw.Draw(img); w_ = 300 * ease((lt - 0.4) / 0.5)
    yb = sc.get("y", 420) + len(sc["lines"]) * size * 1.3 - size * 0.15
    if w_ > 2: grule(d, W / 2 - w_, W / 2 + w_, yb, TERRA)
    return img

def b_counter(sc, lt, dur, t):
    img = stone(t)
    v = sc["from"] + (sc["to"] - sc["from"]) * eout((lt - 0.2) / max(0.6, sc.get("secs", 2.0)))
    text(img, sc.get("prefix", "") + f"{int(round(v)):,}" + sc.get("suffix", ""), sc.get("size", 230), W / 2, 400, GOLD, w="cinzelB", glow=True, u=ease(lt / 0.3))
    text(img, sc["label"], 64, W / 2, 610, CREAM, w="cinzelB", u=ease((lt - 0.3) / 0.4))
    if "note" in sc: text(img, sc["note"], 40, W / 2, 700, TERRA, w="SemiBold", u=ease((lt - 0.9) / 0.4))
    return img

def b_quote(sc, lt, dur, t):
    img = stone(t); d = ImageDraw.Draw(img)
    clay_tablet(img, W / 2, 470, 1500, 620, prog=0.0, seed=4, rows=1)
    d = ImageDraw.Draw(img)
    d.text((250, 140), "“", font=F(300, "cinzelB"), fill=CLAY_D)
    for i, s in enumerate(sc["lines"]):
        text(img, s, 84, W / 2, 330 + i * 120, (54, 34, 20) if i != 2 else (150, 46, 24), w="cinzelB", u=ease((lt - 0.2 - i * 0.45) / 0.5), bg=CLAY, maxw=1300)
    text(img, sc.get("by", ""), 34, W / 2, 840, DIM, w="SemiBold", u=ease((lt - 1.6) / 0.4))
    return img

def b_stamp(sc, lt, dur, t):
    img = stone(t); n = len(sc["lines"]); size = 80
    for i, s in enumerate(sc["lines"]): text(img, s, size, W / 2, 250 + i * size * 1.35, CREAM, w="cinzelB", u=ease((lt - i * 0.25) / 0.35))
    put_stamp(img, sc["stamp"], W / 2, 320 + n * size * 1.35 + 150, lt, at=0.5 + n * 0.25, size=150)
    return img

def b_timeline(sc, lt, dur, t):
    img = stone(t); d = ImageDraw.Draw(img); y0, x0, x1 = 560, 160, 1760; a, b = sc["span"]
    X = lambda yr: x0 + (yr - a) / (b - a) * (x1 - x0)
    p = eout(lt / 0.8); d.line([(x0, y0), (x0 + (x1 - x0) * p, y0)], fill=GOLD, width=6)
    if p > 0.95: d.polygon([(x1, y0 - 16), (x1 + 30, y0), (x1, y0 + 16)], fill=GOLD)
    step = 1000 if b - a <= 6000 else 2000
    for yr in range(int(math.ceil(a / step) * step), b + 1, step):
        x = X(yr)
        if x > x0 + (x1 - x0) * p: break
        d.line([(x, y0 - 12), (x, y0 + 12)], fill=GOLD_D, width=3); d.text((x, y0 + 40), fmtyear(yr) if yr != 0 else "0", font=F(26, "SemiBold"), fill=DIM, anchor="mm")
    n = len(sc["points"])
    for i, (yr, lab) in enumerate(sc["points"]):
        u = ease((lt - 0.5 - i * min(0.9, (dur - 1.5) / max(1, n))) / 0.35)
        if u <= 0: continue
        x = X(yr); up = i % 2 == 0; col = TERRA if i else GOLD
        d.line([(x, y0), (x, y0 + (-170 if up else 170) * u)], fill=col, width=4); d.ellipse([x - 16, y0 - 16, x + 16, y0 + 16], fill=col)
        ty = y0 - 260 if up else y0 + 240; x = min(max(x, 300), W - 330)
        text(img, lab, 54, x, ty, CREAM, w="cinzelB", u=u, maxw=520); text(img, fmtyear(yr) if lab != "TODAY" else "", 44, x, ty + 64, col, w="Bold", u=u)
        d = ImageDraw.Draw(img)
    return img

# --- tablets (complaint letter, rules, song) ---
def b_tablet(sc, lt, dur, t):
    img = stone(t); m = sc.get("mode")
    if m == "pile":
        for k, (dx, dy, rot) in enumerate(((-300, 40, -8), (-40, -10, 5), (230, 60, -3))):
            u = ease((lt - 0.2 - k * 0.45) / 0.35)
            if u <= 0: continue
            tab = Image.new("RGBA", (520, 640), (0, 0, 0, 0)); ti = Image.new("RGB", (520, 640), BG)
            clay_tablet(ti, 260, 320, 440, 560, prog=1.0, seed=10 + k, s=0.8, col=mix(CLAY, (120, 90, 70), 0.85 + 0.15 * k))
            mask = Image.new("L", (520, 640), 0); ImageDraw.Draw(mask).rounded_rectangle([40 - 2, 40 - 2, 480 + 14, 600 + 18], 54, fill=255)
            ti = ti.rotate(rot, resample=Image.BICUBIC, fillcolor=BG); mask = mask.rotate(rot, resample=Image.BICUBIC)
            img.paste(ti, (int(620 + dx - 260), int(520 + dy - 320 - (1 - u) * 120)), mask)
        put_stamp(img, "COMPLAINT", 620, 300, lt, at=1.7, size=70, rot=-9)
        for i, s in enumerate(sc.get("lines", [])): text(img, s, 70, 1460, 450 + i * 100, GOLD if i == 0 else CREAM, w="cinzelB", glow=i == 0, u=ease((lt - 0.3 - i * 0.4) / 0.4), maxw=760)
        return img
    prog = ease((lt - 0.1) / max(1.0, min(3.0, dur * 0.5)))
    if m == "song":
        clay_tablet(img, 600, 540, 700, 760, prog=prog, seed=7, song=True, col=(170, 140, 108))
    else:
        clay_tablet(img, 600, 540, 680, 800, prog=prog, seed=3 if m == "letter" else 5)
    # stylus pressing at the current wedge position
    for i, s in enumerate(sc.get("lines", [])):
        text(img, s, 72 if i == 0 else 64, 1420, 420 + i * 110, GOLD if i == 0 else CREAM, w="cinzelB", glow=i == 0, u=ease((lt - 0.3 - i * 0.4) / 0.4), maxw=820)
    return img

# --- Royal Game of Ur board ---
UR_CELLS = [(r, c) for r in (0, 2) for c in (0, 1, 2, 3, 6, 7)] + [(1, c) for c in range(8)]
UR_ROS = {(0, 0), (2, 0), (1, 3), (0, 6), (2, 6)}
UR_PATH = [(0, 3), (0, 2), (0, 1), (0, 0)] + [(1, c) for c in range(8)] + [(0, 7), (0, 6)]
def ur_board(img, ox, oy, cs, lt, t, pieces=False):
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([ox - 30, oy - 30, ox + 8 * cs + 30, oy + 3 * cs + 30], 26, fill=(14, 10, 8))
    for (r, c) in UR_CELLS:
        x, y = ox + c * cs, oy + r * cs
        d.rectangle([x + 4, y + 4, x + cs - 4, y + cs - 4], fill=(36, 60, 118)); d.rectangle([x + 12, y + 12, x + cs - 12, y + cs - 12], fill=(232, 222, 196))
        cx, cy = x + cs / 2, y + cs / 2
        if (r, c) in UR_ROS:
            for k in range(8):
                a = k * math.pi / 4; px, py = cx + cs * 0.22 * math.cos(a), cy + cs * 0.22 * math.sin(a)
                d.ellipse([px - cs * 0.12, py - cs * 0.12, px + cs * 0.12, py + cs * 0.12], fill=TERRA)
            d.ellipse([cx - cs * 0.13, cy - cs * 0.13, cx + cs * 0.13, cy + cs * 0.13], fill=(36, 60, 118))
        elif (r + c) % 3 == 0:
            for dx in (-1, 1):
                for dy in (-1, 1): d.ellipse([cx + dx * cs * 0.18 - 9, cy + dy * cs * 0.18 - 9, cx + dx * cs * 0.18 + 9, cy + dy * cs * 0.18 + 9], fill=(36, 60, 118))
            d.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], fill=TERRA)
        elif (r + c) % 3 == 1:
            d.rectangle([cx - cs * 0.24, cy - cs * 0.24, cx + cs * 0.24, cy + cs * 0.24], outline=(36, 60, 118), width=6); d.ellipse([cx - 10, cy - 10, cx + 10, cy + 10], fill=(36, 60, 118))
        else:
            for k in range(4): d.ellipse([cx - cs * 0.3 + k * cs * 0.2 - 7, cy - 7, cx - cs * 0.3 + k * cs * 0.2 + 7, cy + 7], fill=TERRA)
    if pieces:
        L = len(UR_PATH)
        for side, (col, ph) in enumerate(((CREAM, 0.0), ((20, 16, 14), 0.45))):
            for k in range(2):
                f = ((lt * 2.2 + k * 5.5 + ph * L) % L); i0 = int(f); fr = f - i0; fr = ease(min(1, fr * 1.6))
                r0, c0 = UR_PATH[i0]; r1, c1 = UR_PATH[min(L - 1, i0 + 1)]
                if side: r0, r1 = 2 - r0, 2 - r1
                x = ox + (c0 + (c1 - c0) * fr + 0.5) * cs; y = oy + (r0 + (r1 - r0) * fr + 0.5) * cs - 30 * math.sin(math.pi * fr)
                d.ellipse([x - cs * 0.3 + 6, y - cs * 0.3 + 10, x + cs * 0.3 + 6, y + cs * 0.3 + 10], fill=(10, 8, 6))
                d.ellipse([x - cs * 0.3, y - cs * 0.3, x + cs * 0.3, y + cs * 0.3], fill=col, outline=GOLD, width=4)
                for q in range(5):
                    a = q * 2 * math.pi / 5; d.ellipse([x + cs * 0.15 * math.cos(a) - 5, y + cs * 0.15 * math.sin(a) - 5, x + cs * 0.15 * math.cos(a) + 5, y + cs * 0.15 * math.sin(a) + 5], fill=TERRA)

def b_board(sc, lt, dur, t):
    img = stone(t); m = sc.get("mode"); cs = 170; ox = (W - 8 * cs) / 2; oy = 330 + (1 - eout(lt / 0.8)) * 400
    ur_board(img, ox, oy, cs, lt, t, pieces=(m == "play"))
    text(img, "THE ROYAL GAME OF UR", 76, W / 2, 160, GOLD, w="cinzelB", glow=True, u=ease(lt / 0.3))
    pill(img, sc.get("label", ""), 40, W / 2, 920, u=ease((lt - 0.6) / 0.4))
    return img

# --- lyre and music ---
def lyre(d, cx, base, s, t, lt, vib=1.0):
    wood, wood_d = (150, 98, 52), (96, 60, 30)
    d.rounded_rectangle([cx - 170 * s, base - 150 * s, cx + 170 * s, base], int(40 * s), fill=wood)            # sound box
    d.rounded_rectangle([cx - 150 * s, base - 130 * s, cx + 150 * s, base - 20 * s], int(30 * s), outline=wood_d, width=int(5 * s))
    d.line([(cx - 150 * s, base - 140 * s), (cx - 210 * s, base - 520 * s)], fill=wood, width=int(34 * s))      # arms
    d.line([(cx + 150 * s, base - 140 * s), (cx + 210 * s, base - 520 * s)], fill=wood, width=int(34 * s))
    d.line([(cx - 250 * s, base - 520 * s), (cx + 250 * s, base - 520 * s)], fill=wood_d, width=int(28 * s))  # yoke
    n = 9
    for k in range(n):
        x = cx - 120 * s + k * 240 * s / (n - 1); top = base - 505 * s; bot = base - 110 * s
        a = vib * 6 * s * math.sin(t * 40 + k) * math.exp(-((lt * 3 + k * 0.7) % 2.4) * 2.0)
        d.line([(x, top), (x + a, (top + bot) / 2), (x, bot)], fill=(236, 220, 180), width=max(2, int(3 * s)))
    d.rectangle([cx - 140 * s, base - 120 * s, cx + 140 * s, base - 100 * s], fill=wood_d)

def note(d, x, y, s, col):
    d.ellipse([x - 18 * s, y - 13 * s, x + 18 * s, y + 13 * s], fill=col); d.line([(x + 16 * s, y), (x + 16 * s, y - 80 * s)], fill=col, width=max(2, int(5 * s)))
    d.line([(x + 16 * s, y - 80 * s), (x + 44 * s, y - 60 * s)], fill=col, width=max(2, int(5 * s)))

def b_lyre(sc, lt, dur, t):
    img = stone(t); halo(img, 620, 560, 360, (110, 70, 30), 90); d = ImageDraw.Draw(img); m = sc.get("mode")
    lyre(d, 620, 900, 1.0, t, lt)
    r = random.Random(11)
    for k in range(10):
        sp = r.uniform(70, 120); ph = r.uniform(0, 8); y = 820 - ((lt * sp + ph * 90) % 720); x = 620 + r.uniform(-320, 320) + 30 * math.sin(lt + k)
        fade = min(1, (820 - y) / 120) * min(1, (y - 100) / 160)
        if fade > 0: note(d, x, y, 0.9, mix(GOLD, BG, max(0, fade)))
    if m == "notes":
        text(img, "HURRIAN HYMN", 78, 1420, 400, GOLD, w="cinzelB", glow=True, u=ease(lt / 0.3), maxw=820)
        text(img, "No. 6", 78, 1420, 500, CREAM, w="cinzelB", u=ease((lt - 0.3) / 0.3))
        pill(img, sc.get("label", ""), 36, 1420, 640, u=ease((lt - 0.8) / 0.4))
    else:
        text(img, "IT WAS", 70, 1420, 400, CREAM, w="cinzelB", u=ease(lt / 0.3))
        text(img, "MUSIC", 150, 1420, 520, GOLD, w="cinzelB", glow=True, u=ease((lt - 0.3) / 0.3))
        pill(img, sc.get("label", ""), 36, 1420, 680, u=ease((lt - 0.8) / 0.4))
    return img

# --- √2 tablet ---
def b_sqrt(sc, lt, dur, t):
    img = stone(t); m = sc.get("mode")
    if m == "compare":
        d = ImageDraw.Draw(img)
        a_, b_ = "1.41421296", "1.41421356"
        text(img, "THE TABLET", 50, 520, 330, DIM, w="Bold", u=ease(lt / 0.3)); text(img, "THE TRUE VALUE", 50, 520, 610, DIM, w="Bold", u=ease((lt - 1.2) / 0.3))
        f = F(150, "Black"); cw = 100
        XPOS = [960 - 4.1 * cw + (0 if i == 0 else (0.75 * cw if i == 1 else 0.5 * cw + (i - 1) * cw)) for i in range(10)]
        for row, (s, at) in enumerate(((a_, 0.2), (b_, 1.4))):
            for i, ch in enumerate(s):
                u = ease((lt - at - i * 0.1) / 0.2)
                if u <= 0: continue
                diff = a_[i] != b_[i]; col = (TERRA if diff else GOLD) if lt > 3.0 else (CREAM if row == 0 else GOLD)
                d.text((XPOS[i], 450 + row * 280), ch, font=f, fill=mix(col, BG, u), anchor="mm")
        if lt > 3.2:
            x0 = XPOS[7] - 54; x1 = XPOS[8] + 50
            d.rounded_rectangle([x0, 350, x1, 840], 30, outline=TERRA, width=5)
            text(img, "THE ONLY DIFFERENCE", 40, (x0 + x1) / 2, 890, TERRA, w="Bold", u=ease((lt - 3.2) / 0.4))
        return img
    cx, cy, R = 640, 560, 360
    d = ImageDraw.Draw(img)
    d.ellipse([cx - R + 14, cy - R + 20, cx + R + 14, cy + R + 20], fill=(12, 9, 7)); d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=CLAY)
    d.ellipse([cx - R + 16, cy - R + 16, cx + R - 16, cy + R - 16], outline=mix(CLAY, (255, 240, 210), 0.75), width=3)
    sq = 230; a = math.radians(-12)
    P = [(cx + sq * math.cos(a + k * math.pi / 2 + math.pi / 4) * 1.414 / 1.414, cy + sq * math.sin(a + k * math.pi / 2 + math.pi / 4)) for k in range(4)]
    P = [(cx + sq * math.cos(a + k * math.pi / 2 + math.pi / 4), cy + sq * math.sin(a + k * math.pi / 2 + math.pi / 4)) for k in range(4)]
    dp = 1.0 if m == "tablet" else ease((lt - 0.2) / 1.6)
    segs = [(P[k], P[(k + 1) % 4]) for k in range(4)] + [(P[0], P[2]), (P[1], P[3])]
    for i, (p0, p1) in enumerate(segs):
        u = min(1, max(0, dp * 6 - i))
        if u > 0: d.line([p0, (p0[0] + (p1[0] - p0[0]) * u, p0[1] + (p1[1] - p0[1]) * u)], fill=CLAY_D, width=7)
    if dp > 0.95:
        mx, my = (P[0][0] + P[1][0]) / 2, (P[0][1] + P[1][1]) / 2
        r = random.Random(2); x = cx - 150
        for k in range(9): wedge(d, x + k * 30, cy - 34 + 8 * math.sin(k), 0.8, (90, 60, 36), r.choice((0, 1, 2)))
        for k in range(3): wedge(d, mx - 40 + k * 26, my - 50, 0.7, (90, 60, 36), 1)
    if m == "draw" and lt > 2.0:
        u = ease((lt - 2.0) / 0.4); d.line([P[0], P[2]], fill=mix(GOLD, CLAY_D, u), width=9)
    text(img, "√2", 160, 1420, 420, GOLD, w="cinzelB", glow=True, u=ease((lt - 0.3) / 0.4) if m == "draw" else 0)
    if m == "tablet":
        text(img, "≈ 3,700", 120, 1420, 400, GOLD, w="cinzelB", glow=True, u=ease(lt / 0.4)); text(img, "YEARS OLD", 64, 1420, 510, CREAM, w="cinzelB", u=ease((lt - 0.3) / 0.4))
        text(img, "PALM-SIZED · PROBABLY A STUDENT'S", 34, 1420, 600, DIM, w="Bold", u=ease((lt - 0.8) / 0.4))
    pill(img, sc.get("label", ""), 36, 1420, 720, u=ease((lt - 0.5) / 0.4))
    return img

# --- roads ---
def road_net(seed=21):
    r = random.Random(seed); segs = []; cx, cy = 960, 560
    def grow(x, y, a, depth, gen):
        L = r.uniform(70, 140)
        nx, ny = x + L * math.cos(a), y + L * math.sin(a)
        if not (80 < nx < W - 80 and 160 < ny < 960): return
        segs.append((x, y, nx, ny, gen))
        if depth <= 0: return
        grow(nx, ny, a + r.uniform(-0.35, 0.35), depth - 1, gen + 1)
        if r.random() < 0.45: grow(nx, ny, a + r.choice((-1, 1)) * r.uniform(0.6, 1.2), depth - 2, gen + 1)
    for k in range(13): grow(cx, cy, k * 2 * math.pi / 13 + 0.2, 8, 0)
    return segs
ROADS = road_net()
MAXG = max(s[4] for s in ROADS)
def b_roads(sc, lt, dur, t):
    img = stone(t); d = ImageDraw.Draw(img); m = sc.get("mode")
    if m == "earth":
        cx, cy, R = 700, 560, 300
        halo(img, cx, cy, R * 1.05, (40, 70, 120), 120); d = ImageDraw.Draw(img)
        d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=(40, 78, 140))
        for (px, py, pr) in ((-80, -90, 110), (90, 60, 90), (-30, 140, 60), (140, -140, 50)): d.ellipse([cx + px - pr, cy + py - pr * 0.8, cx + px + pr, cy + py + pr * 0.8], fill=(96, 130, 80))
        n = min(7, int(lt / max(0.35, (dur - 1.2) / 7)) + 1)
        for k in range(n):
            tilt = -0.9 + k * 0.3; rx, ry = R * 1.08 + k * 6, R * 0.32
            pts = []
            for q in range(73):
                a = q / 72 * 2 * math.pi; x, y = rx * math.cos(a), ry * math.sin(a)
                pts.append((cx + x * math.cos(tilt) - y * math.sin(tilt), cy + x * math.sin(tilt) + y * math.cos(tilt)))
            d.line(pts, fill=GOLD if k == n - 1 else GOLD_D, width=7 if k == n - 1 else 4)
        text(img, f"× {n}", 220, 1480, 460, GOLD, w="cinzelB", glow=True)
        text(img, "AROUND THE EARTH", 60, 1480, 640, CREAM, w="cinzelB")
        return img
    # map: sea + land + growing roads
    g = eout((lt - 0.1) / max(1.5, dur - 1.0)) * (MAXG + 1)
    for (x0, y0, x1, y1, gen) in ROADS:
        u = min(1, max(0, g - gen))
        if u > 0: d.line([(x0, y0), (x0 + (x1 - x0) * u, y0 + (y1 - y0) * u)], fill=GOLD if gen < 2 else GOLD_D, width=5 if gen < 2 else 3)
    for (x0, y0, x1, y1, gen) in ROADS:
        if min(1, max(0, g - gen)) >= 1 and gen % 3 == 2: d.ellipse([x1 - 6, y1 - 6, x1 + 6, y1 + 6], fill=CREAM)
    d.ellipse([946, 546, 974, 574], fill=TERRA, outline=CREAM, width=3); d.text((990, 530), "ROME", font=F(34, "Black"), fill=CREAM)
    text(img, "ALL ROADS...", 70, W / 2, 130, CREAM, w="cinzelB", u=ease(lt / 0.3))
    pill(img, sc.get("label", ""), 36, W / 2, 920, u=ease((lt - 0.6) / 0.4))
    return img

# --- concrete ---
CONC = None
def conc_block(w_, h_, seed=5, clasts=True):
    r = np.random.default_rng(seed)
    a = np.full((h_, w_, 3), 132, np.float32) + r.normal(0, 7, (h_, w_, 1)) + (np.asarray(Image.fromarray((r.random((h_ // 18 + 2, w_ // 18 + 2)) * 255).astype(np.uint8)).resize((w_, h_), Image.BICUBIC)).astype(np.float32)[..., None] - 128) * 0.12
    im = Image.fromarray(np.clip(a * np.array([1.0, 0.96, 0.9]), 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im); rr = random.Random(seed)
    for _ in range(70):
        x, y, s = rr.uniform(0, w_), rr.uniform(0, h_), rr.uniform(8, 26); c = rr.choice(((96, 86, 76), (150, 120, 96), (110, 100, 92)))
        d.polygon([(x + s * math.cos(k * 1.2 + rr.random()), y + s * math.sin(k * 1.2 + rr.random())) for k in range(6)], fill=c)
    cl = []
    if clasts:
        for _ in range(16):
            x, y, s = rr.uniform(30, w_ - 30), rr.uniform(30, h_ - 30), rr.uniform(9, 17); cl.append((x, y, s))
            d.ellipse([x - s, y - s * 0.8, x + s, y + s * 0.8], fill=(240, 238, 230))
    return im, cl
BLOCK, CLASTS = conc_block(760, 560, 5)
BLOCK2, _ = conc_block(560, 460, 9, clasts=False)
BLOCK1S, CL1S = conc_block(560, 460, 6)
CRACK = [(380 + 30 * math.sin(k * 1.7) + (k % 2) * 24 - 12, k * 560 / 14) for k in range(15)]

def b_concrete(sc, lt, dur, t):
    img = stone(t); d = ImageDraw.Draw(img); m = sc.get("mode")
    if m == "dome":
        cx, base = W / 2, 880; R = 290
        halo(img, cx, base - 250, 420, (110, 76, 36), 80); d = ImageDraw.Draw(img)
        u = eout(lt / 1.0); col, dark = (200, 186, 160), (140, 126, 104)
        d.rectangle([cx - R - 20, base - 300, cx + R + 20, base], fill=col)
        d.pieslice([cx - R, base - 300 - R * u, cx + R, base - 300 + R * u], 180, 360, fill=col)
        for k in range(1, 5):
            rr = R * k / 5
            d.arc([cx - rr, base - 300 - rr * u, cx + rr, base - 300 + rr * u], 180, 360, fill=dark, width=3)
        d.ellipse([cx - 40, base - 300 - R * u - 10, cx + 40, base - 300 - R * u + 14], fill=(250, 230, 170))      # oculus
        d.polygon([(cx - 330, base - 300), (cx, base - 420), (cx + 330, base - 300)], fill=(186, 170, 140))            # portico pediment
        d.rectangle([cx - 330, base - 300, cx + 330, base - 270], fill=dark)
        for k in range(8): x = cx - 300 + k * 600 / 7; d.rectangle([x - 18, base - 270, x + 18, base - 20], fill=(222, 210, 186))
        d.rectangle([cx - 360, base - 20, cx + 360, base], fill=dark)
        text(img, "1,900 YEARS LATER:", 50, W / 2, 140, CREAM, w="cinzelB", u=ease((lt - 0.3) / 0.4))
        text(img, "STILL THE LARGEST UNREINFORCED CONCRETE DOME", 44, W / 2, 210, GOLD, w="Black", u=ease((lt - 0.8) / 0.4))
        pill(img, sc.get("label", ""), 34, W / 2, 940, u=ease((lt - 1.2) / 0.4))
        return img
    if m == "heal":
        days = int(14 * ease((lt - 0.8) / max(1.5, dur - 2.5)))
        for side, (blk, ox, lab, heals) in enumerate(((BLOCK1S, 260, "WITH HOT-MIXED LIME", True), (BLOCK2, 1100, "WITHOUT", False))):
            img.paste(blk, (ox, 300)); d = ImageDraw.Draw(img)
            pts = [(ox + 280 + 24 * math.sin(k * 1.9) + (k % 2) * 18 - 9, 300 + k * 460 / 12) for k in range(13)]
            hp = days / 14 if heals else 0
            d.line(pts, fill=mix((236, 236, 228), (16, 14, 12), hp), width=int(12 - 6 * hp))
            flowing = (not heals) or hp < 0.95
            if flowing:
                for q in range(6):
                    f = (lt * 0.9 + q / 6) % 1; i = int(f * 12); x = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * (f * 12 - i); y = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * (f * 12 - i)
                    d.ellipse([x - 9, y - 12, x + 9, y + 12], fill=(90, 150, 230))
                for q in range(4):
                    y = 770 + ((lt * 260 + q * 40) % 120); d.ellipse([ox + 272, y - 9, ox + 288, y + 9], fill=(90, 150, 230))
            text(img, lab, 40, ox + 280, 250, GOLD if heals else DIM, w="Black", u=1)
            res = ("HEALED ✓" if hp >= 0.95 else "HEALING...") if heals else "STILL LEAKING"
            text(img, res, 44, ox + 280, 860, (130, 210, 130) if (heals and hp >= 0.95) else (TERRA if not heals else CREAM), w="Black", u=ease((lt - 0.6) / 0.4))
        text(img, f"DAY {days}", 72, W / 2, 140, GOLD, w="cinzelB", glow=True, u=ease(lt / 0.3))
        return img
    ox, oy = 180, 280
    img.paste(BLOCK, (ox, oy)); d = ImageDraw.Draw(img)
    if m == "clasts":
        for i, (x, y, s) in enumerate(CLASTS):
            u = ease((lt - 0.6 - i * 0.12) / 0.3)
            if u > 0: d.ellipse([ox + x - s - 12 * u, oy + y - s - 12 * u, ox + x + s + 12 * u, oy + y + s + 12 * u], outline=GOLD, width=4)
        text(img, "LIME CLASTS", 76, 1440, 430, GOLD, w="cinzelB", glow=True, u=ease((lt - 0.3) / 0.4), maxw=780)
        text(img, "millimeter-sized white lumps", 40, 1440, 520, CREAM, w="SemiBold", u=ease((lt - 0.6) / 0.4))
        put_stamp(img, "A MISTAKE?", 1440, 680, lt, at=1.6, size=80, rot=-6)
        return img
    # crack mode: crack opens, water seeps, white mineral grows in
    op = ease((lt - 0.2) / 0.6); fill_u = ease((lt - 2.0) / max(1.5, dur - 3.0))
    pts = [(ox + x, oy + y) for x, y in CRACK]
    d.line(pts, fill=(16, 14, 12), width=int(4 + 12 * op))
    if lt > 0.9 and fill_u < 1:
        for q in range(8):
            f = (lt * 0.6 + q / 8) % 1; i = int(f * 14); x = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * (f * 14 - i); y = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * (f * 14 - i)
            d.ellipse([x - 8, y - 10, x + 8, y + 10], fill=(90, 150, 230))
    if fill_u > 0:
        n = int(14 * fill_u)
        d.line(pts[:n + 1], fill=(240, 238, 228), width=int(4 + 12 * op)); halo(img, pts[min(n, 14)][0], pts[min(n, 14)][1], 40, (255, 250, 220), 140)
    for (x, y, s) in CLASTS: pass
    text(img, "SELF-REPAIR", 76, 1440, 380, GOLD, w="cinzelB", glow=True, u=ease((lt - 0.3) / 0.4), maxw=780)
    for i, s_ in enumerate(("1  A CRACK FORMS", "2  WATER SEEPS IN", "3  LIME DISSOLVES", "4  NEW MINERAL FILLS IT")):
        on = lt > (0.2, 0.9, 2.0, 2.6)[i]
        text(img, s_, 44, 1120, 500 + i * 80, CREAM if on else (90, 76, 62), w="Black", anchor="lm", maxw=760)
    pill(img, sc.get("label", ""), 34, 1440, 900, u=ease((lt - 0.8) / 0.4))
    return img

# --- Lycurgus-style cage cup (generic Roman glass beaker, not a copy of the artwork) ---
def cup_mask(cx, top, w_, h_):
    m = Image.new("L", (W, H), 0); d = ImageDraw.Draw(m)
    pts = [(cx - w_ / 2, top)] + [(cx - w_ / 2 + w_ * 0.08 * (k / 20) ** 2, top + h_ * k / 20) for k in range(21)]
    pts += [(cx + w_ / 2 - w_ * 0.08 * (k / 20) ** 2, top + h_ * k / 20) for k in range(20, -1, -1)]
    d.polygon(pts, fill=255); d.ellipse([cx - w_ / 2 + w_ * 0.08 - 10, top + h_ - 40, cx + w_ / 2 - w_ * 0.08 + 10, top + h_ + 40], fill=255)
    return m
CUPM = cup_mask(620, 230, 520, 600)
CUP_LAT = []
for row in range(4):
    for k in range(5):
        CUP_LAT.append((620 - 200 + k * 100 + (50 if row % 2 else 0), 300 + row * 130))
def draw_cup(img, mix_back, t):
    green, red = (96, 168, 108), (214, 44, 36)
    col = mix(red, green, mix_back)
    if mix_back > 0.05: halo(img, 620, 530, 360, (240, 60, 40), int(170 * mix_back))
    body = Image.new("RGB", (W, H), col); img.paste(body, (0, 0), CUPM)
    d = ImageDraw.Draw(img)
    lat = mix(mix((255, 120, 90), red, 0.5), mix((200, 240, 200), green, 0.4), mix_back)
    for (x, y) in CUP_LAT:
        if x < 420 or x > 820: continue
        d.ellipse([x - 38, y - 38, x + 38, y + 38], outline=lat, width=8)
    d.line([(400, 232), (840, 232)], fill=mix((255, 200, 180), (230, 250, 230), mix_back), width=10)
    hl = mix((255, 160, 120), (230, 255, 235), mix_back)
    d.line([(450, 260), (470, 760)], fill=hl, width=6)
    if mix_back > 0.05: img.paste(Image.fromarray(np.clip(np.asarray(img).astype(np.int16), 0, 255).astype(np.uint8)), (0, 0))

def b_cup(sc, lt, dur, t):
    img = stone(t); m = sc.get("mode"); d = ImageDraw.Draw(img)
    if m == "nano":
        cx, cy, R = 620, 540, 340
        d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=(150, 40, 36)); d.ellipse([cx - R, cy - R, cx + R, cy + R], outline=GOLD, width=10)
        r = random.Random(4)
        for k in range(150):
            a, rr = r.uniform(0, 6.283), R * math.sqrt(r.random()) * 0.94; x, y = cx + rr * math.cos(a), cy + rr * math.sin(a)
            u = ease((lt - 0.2 - k * 0.006) / 0.3)
            if u <= 0: continue
            s = r.uniform(5, 13) * u; c = (250, 206, 90) if r.random() < 0.6 else (220, 224, 230)
            d.ellipse([x - s, y - s, x + s, y + s], fill=c)
        d.line([(cx - 200, cy + R + 50), (cx - 100, cy + R + 50)], fill=CREAM, width=6); d.text((cx - 80, cy + R + 50), "≈ 50 nm", font=F(36, "Bold"), fill=CREAM, anchor="lm")
        text(img, "1 / 1,000", 120, 1440, 400, GOLD, w="cinzelB", glow=True, u=ease((lt - 1.2) / 0.4))
        text(img, "OF A GRAIN OF SALT", 52, 1440, 510, CREAM, w="cinzelB", u=ease((lt - 1.5) / 0.4))
        text(img, "(OR SMALLER)", 36, 1440, 575, DIM, w="Bold", u=ease((lt - 1.8) / 0.4))
        pill(img, sc.get("label", ""), 34, 1440, 720, u=ease((lt - 0.4) / 0.4))
        return img
    if m == "front":
        mb = 0.0
        lx, ly = 1180, 330
        for k in range(6): d.line([(lx - 40, ly + 20), (870, 320 + k * 80)], fill=(110, 96, 70), width=3)
        d.ellipse([lx - 40, ly - 40, lx + 40, ly + 40], fill=(250, 230, 160)); halo(img, lx, ly, 70, (255, 230, 160), 160)
        draw_cup(img, mb, t)
        text(img, "JADE GREEN", 100, 1500, 560, (120, 200, 130), w="cinzelB", glow=True, u=ease((lt - 0.6) / 0.4), maxw=700)
    else:
        mb = ease((lt - 0.3) / 0.8)
        draw_cup(img, mb, t)
        if mb > 0.05:
            halo(img, 620, 520, 60, (255, 240, 200), int(200 * mb))
        text(img, "BLOOD RED", 110, 1500, 560, (236, 70, 52), w="cinzelB", glow=True, u=ease((lt - 0.6) / 0.4), maxw=700)
    pill(img, sc.get("label", ""), 40, 1500, 420, u=ease((lt - 0.2) / 0.4))
    text(img, "ROMAN GLASS · c. 4TH CENTURY AD", 30, 620, 912, DIM, w="Bold")
    return img

# --- boats, papyrus, pyramid ---
def papyrus(img, x0, y0, w_, h_, prog, seed=3):
    d = ImageDraw.Draw(img); ww = w_ * prog
    d.rectangle([x0, y0, x0 + ww, y0 + h_], fill=(218, 196, 146))
    for k in range(0, int(ww), 26): d.line([(x0 + k, y0), (x0 + k, y0 + h_)], fill=(204, 180, 128), width=2)
    for k in range(0, h_, 30): d.line([(x0, y0 + k), (x0 + ww, y0 + k)], fill=(208, 186, 136), width=1)
    r = random.Random(seed)
    for row in range(int((h_ - 60) / 54)):
        x = x0 + 40; y = y0 + 50 + row * 54
        while x < x0 + ww - 60:
            seg = r.uniform(14, 40); pts = [(x, y + r.uniform(-12, 12))]
            for q in range(3): pts.append((pts[-1][0] + seg / 3, y + r.uniform(-16, 16)))
            d.line(pts, fill=(160, 40, 30) if row == 0 else (40, 30, 24), width=5); x += seg + r.uniform(10, 26)
    d.ellipse([x0 + ww - 30, y0 - 10, x0 + ww + 30, y0 + h_ + 10], fill=(196, 170, 118))

def boat(d, x, y, s, t):
    d.polygon([(x - 170 * s, y - 20 * s), (x + 170 * s, y - 20 * s), (x + 130 * s, y + 30 * s), (x - 130 * s, y + 30 * s)], fill=(120, 76, 40))
    d.line([(x - 180 * s, y - 40 * s), (x - 165 * s, y - 20 * s)], fill=(120, 76, 40), width=int(10 * s)); d.line([(x + 180 * s, y - 40 * s), (x + 165 * s, y - 20 * s)], fill=(120, 76, 40), width=int(10 * s))
    for k in range(3): d.rectangle([x - 110 * s + k * 80 * s, y - 70 * s, x - 50 * s + k * 80 * s, y - 20 * s], fill=(236, 232, 218), outline=(190, 184, 168))
    d.line([(x + 120 * s, y - 20 * s), (x + 120 * s, y - 180 * s)], fill=(90, 60, 30), width=int(6 * s))
    d.polygon([(x + 120 * s, y - 170 * s), (x + 120 * s, y - 70 * s), (x + 30 * s, y - 80 * s)], fill=(232, 220, 190))
    for k in range(4):
        ox = x - 120 * s + k * 70 * s; a = math.sin(t * 3 + k) * 0.4
        d.line([(ox, y - 10 * s), (ox - 40 * s * math.cos(a), y + 50 * s)], fill=(90, 60, 30), width=max(2, int(4 * s)))

def b_boat(sc, lt, dur, t):
    img = stone(t); m = sc.get("mode"); d = ImageDraw.Draw(img)
    if m == "found":
        papyrus(img, 240, 330, 1440, 440, eout((lt - 0.2) / 1.6))
        text(img, "THE OLDEST INSCRIBED PAPYRI", 66, W / 2, 190, GOLD, w="cinzelB", glow=True, u=ease((lt - 0.4) / 0.4))
        pill(img, sc.get("label", ""), 36, W / 2, 880, u=ease((lt - 0.8) / 0.4))
        return img
    if m == "pyramid":
        d.rectangle([0, 820, W, H], fill=(150, 120, 80))
        halo(img, 1500, 250, 120, (255, 220, 150), 170); d = ImageDraw.Draw(img); d.ellipse([1450, 200, 1550, 300], fill=(255, 236, 180))
        pyramid(d, 700, 820, 900, u=1.0)
        sh = ease((lt - 0.6) / 1.2); x = 250 + 900 * sh
        if 0 < sh < 1: d.line([(x - 120, 820 - (x - 250) * 1.24 + 120 * 0), (x - 60, 820)], fill=(255, 250, 235), width=0)
        halo(img, 700 - 120 + 240 * sh, 820 - 558 * 0.5, 90, (255, 252, 235), int(110 * math.sin(math.pi * sh)))
        text(img, "AKHET-KHUFU", 96, 1460, 460, GOLD, w="cinzelB", glow=True, u=ease((lt - 0.3) / 0.4), maxw=760)
        text(img, "“HORIZON OF KHUFU”", 46, 1460, 560, CREAM, w="cinzelB", u=ease((lt - 0.7) / 0.4))
        pill(img, sc.get("label", ""), 32, 1460, 680, u=ease((lt - 1.2) / 0.4))
        return img
    # sail: river map + boat
    d.rectangle([0, 600, W, 820], fill=(30, 56, 100))
    for k in range(16):
        x = (k * 140 - lt * 60) % (W + 140) - 70; d.line([(x, 660 + (k % 3) * 50), (x + 70, 660 + (k % 3) * 50)], fill=(70, 110, 170), width=3)
    d.rectangle([0, 820, W, H], fill=(150, 120, 80)); d.rectangle([0, 520, W, 600], fill=(118, 128, 70))
    for k in range(40): x = (k * 53) % W; d.line([(x, 600), (x + 8, 540 - (k % 4) * 10)], fill=(80, 100, 50), width=4)
    pyramid(d, 1700, 520, 260, u=1.0); d.text((1700, 560), "GIZA", font=F(36, "Black"), fill=CREAM, anchor="mm")
    d.polygon([(40, 520), (120, 420), (240, 440), (320, 520)], fill=(200, 196, 180)); d.text((180, 560), "TURA", font=F(36, "Black"), fill=CREAM, anchor="mm")
    trip = (lt / max(3.0, dur)) * 2.0; f = trip % 1; go = int(trip) % 2 == 0
    bx = 320 + (1560 - 320) * (ease(f) if go else 1 - ease(f))
    boat(d, bx, 700 + 6 * math.sin(t * 2), 0.9, t)
    text(img, "MERER'S CREW", 72, W / 2, 170, GOLD, w="cinzelB", glow=True, u=ease(lt / 0.3))
    text(img, "≈ 40 MEN · MONTHS OF ROUND TRIPS", 40, W / 2, 255, CREAM, w="Bold", u=ease((lt - 0.4) / 0.4))
    pill(img, sc.get("label", ""), 34, W / 2, 360, u=ease((lt - 0.8) / 0.4))
    return img

# --- Göbekli Tepe ---
PILLARS = [(-760, 0.42, None), (-470, 0.55, None), (470, 0.55, None), (760, 0.42, None), (-200, 0.72, [("fox", 0.5)]), (200, 0.72, [("boar", 0.48)])]
def gobekli_scene(img, t, cx=W / 2, base=900, sc_=1.0, night=True):
    d = ImageDraw.Draw(img)
    d.ellipse([cx - 1000 * sc_, base - 90 * sc_, cx + 1000 * sc_, base + 140 * sc_], fill=(48, 38, 30))
    d.ellipse([cx - 820 * sc_, base - 60 * sc_, cx + 820 * sc_, base + 90 * sc_], outline=(80, 64, 48), width=int(16 * sc_))
    for (dx, s, carve) in sorted(PILLARS, key=lambda p: p[1]):
        b = base - (1 - s) * 140 * sc_; h = 640 * s * sc_
        col = mix((206, 186, 150), (60, 48, 38), 0.55 + 0.45 * s); dark = mix(col, (20, 16, 12), 0.35)
        tpillar(d, cx + dx * sc_, b, h, col=col, dark=dark, carve=carve)
    # the two central pillars, tallest, with carvings
    tpillar(d, cx - 150 * sc_, base + 30 * sc_, 690 * sc_, col=(214, 194, 156), dark=(150, 128, 96), carve=[("fox", 0.45), ("snake", 0.2)])
    tpillar(d, cx + 150 * sc_, base + 30 * sc_, 660 * sc_, col=(206, 186, 150), dark=(146, 124, 92), carve=[("boar", 0.42), ("scorpion", 0.2)])

def b_gobekli(sc, lt, dur, t):
    img = stone(t); m = sc.get("mode")
    if m == "pillar":
        d = ImageDraw.Draw(img); base = 950; ppm = 150
        halo(img, 640, 560, 360, (110, 76, 36), 90); d = ImageDraw.Draw(img)
        hh = 5.0 * ppm * eout((lt - 0.1) / 0.9)
        tpillar(d, 640, base, hh, w=hh * 0.24, col=(214, 194, 156), dark=(150, 128, 96), carve=[("fox", 0.55), ("boar", 0.33), ("snake", 0.14)] if hh > 300 else None)
        person(d, 1010, base, 1.75 * ppm, (110, 96, 80)); d.text((1010, base + 28), "1.75 m", font=F(28, "Bold"), fill=DIM, anchor="mm")
        rx = 330; d.line([(rx, base), (rx, base - hh)], fill=GOLD, width=5)
        for k in range(6):
            if k * ppm <= hh: d.line([(rx - 16, base - k * ppm), (rx + 16, base - k * ppm)], fill=GOLD, width=4); d.text((rx - 30, base - k * ppm), f"{k} m", font=F(26, "Bold"), fill=GOLD, anchor="rm")
        text(img, sc.get("label", ""), 110, 1480, 340, GOLD, w="cinzelB", glow=True, u=ease((lt - 0.6) / 0.4), maxw=760)
        text(img, "MANY TONS EACH", 56, 1480, 450, CREAM, w="cinzelB", u=ease((lt - 1.0) / 0.4))
        for i, s in enumerate(("FOXES", "WILD BOARS", "SNAKES", "SCORPIONS")):
            text(img, s, 46, 1480, 560 + i * 66, TERRA, w="Black", u=ease((lt - 1.6 - i * 0.5) / 0.3))
        return img
    if m == "hook": gobekli_scene(img, t, base=1010, sc_=0.82)
    else: gobekli_scene(img, t)
    if m == "hook":
        d = ImageDraw.Draw(img)
        sh = Image.new("L", (W, H), 0); ImageDraw.Draw(sh).rectangle([0, 0, W, 330], fill=170); img.paste(Image.new("RGB", (W, H), (10, 8, 6)), (0, 0), sh.filter(ImageFilter.GaussianBlur(60)))
        for i, s in enumerate(sc["lines"]):
            text(img, s, 140 if i == 0 else 96, W / 2, 140 + i * 140, GOLD if i == 0 else CREAM, w="cinzelB", glow=i == 0, u=1.0 if i == 0 else ease((lt - 0.2) / 0.3))
        put_stamp(img, "≈ 11,500 YEARS OLD", W / 2, 385, lt, at=0.6, size=50, rot=-3)
    else:
        sh = Image.new("L", (W, H), 0); ImageDraw.Draw(sh).rectangle([0, 0, W, 260], fill=150); img.paste(Image.new("RGB", (W, H), (10, 8, 6)), (0, 0), sh.filter(ImageFilter.GaussianBlur(50)))
        text(img, "GÖBEKLI TEPE", 110, W / 2, 140, GOLD, w="cinzelB", glow=True, u=ease(lt / 0.4))
        pill(img, sc.get("label", ""), 36, W / 2, 245, u=ease((lt - 0.5) / 0.4))
    return img

def b_nolist(sc, lt, dur, t):
    img = stone(t); d = ImageDraw.Draw(img)
    text(img, sc.get("title", ""), 70, W / 2, 180, GOLD, w="cinzelB", glow=True, u=ease(lt / 0.3))
    n = len(sc["items"])
    for i, s in enumerate(sc["items"]):
        u = ease((lt - 0.6 - i * (dur - 1.4) / n) / 0.3)
        if u <= 0: continue
        y = 330 + i * 120; text(img, s, 72, W / 2, y, CREAM, w="cinzelB", u=u)
        if u > 0.7:
            tw = d.textlength(s, font=F(72, "cinzelB")); p = ease((u - 0.7) / 0.3)
            d.line([(W / 2 - tw / 2 - 30, y), (W / 2 - tw / 2 - 30 + (tw + 60) * p, y)], fill=TERRA, width=9)
    return img

# --- Herculaneum scrolls ---
def charred(d, x, y, s, rot=0.0, seed=1):
    r = random.Random(seed)
    pts = []
    for k in range(24):
        a = k / 24 * 2 * math.pi; rr = (1 + 0.12 * r.uniform(-1, 1)); px, py = 150 * s * math.cos(a) * rr, 60 * s * math.sin(a) * rr
        pts.append((x + px * math.cos(rot) - py * math.sin(rot), y + px * math.sin(rot) + py * math.cos(rot)))
    d.polygon(pts, fill=(30, 25, 22), outline=(110, 80, 56))
    for k in range(5):
        q = r.uniform(-120, 120) * s; d.line([(x + q * math.cos(rot) - 40 * s * math.sin(rot), y + q * math.sin(rot) + 40 * s * math.cos(rot)), (x + (q + r.uniform(-20, 20) * s) * math.cos(rot) + 40 * s * math.sin(rot), y + q * math.sin(rot) - 40 * s * math.cos(rot))], fill=(56, 48, 42), width=max(2, int(3 * s)))
    ex = x + 150 * s * math.cos(rot); ey = y + 150 * s * math.sin(rot)
    for k in range(5): d.ellipse([ex - (60 - k * 11) * s * 0.5, ey - (60 - k * 11) * s, ex + (60 - k * 11) * s * 0.5, ey + (60 - k * 11) * s], outline=(64, 54, 46), width=max(2, int(3 * s)))

GREEK = "ΠΟΡΦΥΡΑΣ"
def b_scroll(sc, lt, dur, t):
    img = stone(t); m = sc.get("mode"); d = ImageDraw.Draw(img)
    if m == "eruption":
        d.polygon([(200, 900), (760, 420), (900, 420), (1500, 900)], fill=(44, 34, 30))
        r = random.Random(5); u = eout(lt / 2.0)
        for k in range(26):
            a = r.uniform(-0.5, 0.5); h = 420 - 380 * u * r.uniform(0.4, 1.0); x = 830 + a * 600 * u; s = r.uniform(50, 120) * (0.4 + u)
            d.ellipse([x - s, h - s, x + s, h + s], fill=mix((90, 80, 74), (40, 34, 30), r.random()))
        halo(img, 830, 430, 90, (255, 120, 40), 200); d = ImageDraw.Draw(img)
        for k in range(6): d.line([(830 + (k - 2.5) * 30, 430), (830 + (k - 2.5) * 70, 560 + k * 40)], fill=(240, 110, 40), width=8)
        d.rectangle([0, 900, W, H], fill=(30, 24, 20))
        for k in range(9): d.rectangle([1500 + k * 46, 860 - (k % 3) * 30, 1536 + k * 46, 900], fill=(70, 58, 48))
        text(img, "VESUVIUS", 100, 1640, 260, CREAM, w="cinzelB", u=ease((lt - 0.3) / 0.4), maxw=500)
        pill(img, sc.get("label", ""), 36, 1640, 380, u=ease((lt - 0.7) / 0.4))
        return img
    if m in ("charred", "tease"):
        halo(img, W / 2, 620, 420, (120, 60, 24), 80); d = ImageDraw.Draw(img)
        for k, (x, y, s, rot) in enumerate(((620, 640, 1.3, 0.1), (1140, 700, 1.1, -0.15), (900, 500, 0.9, 0.3), (1400, 520, 0.8, -0.4), (420, 460, 0.7, 0.5))):
            if m == "charred" and lt < 0.2 + k * 0.25: continue
            charred(d, x, y, s, rot, seed=k + 1)
        if m == "tease":
            for i, s in enumerate(sc["lines"]): text(img, s, 92, W / 2, 180 + i * 120, CREAM if i == 0 else GOLD, w="cinzelB", glow=i == 1, u=ease((lt - i * 0.4) / 0.4))
        else:
            r = random.Random(int(lt * 6))
            if lt > 2.2:
                for k in range(14): x, y = 620 + r.uniform(-200, 200), 700 + r.uniform(0, 160) + (lt - 2.2) * 80; d.ellipse([x - 8, y - 6, x + 8, y + 6], fill=(40, 34, 30))
            text(img, "SCROLLS → CHARCOAL", 80, W / 2, 170, CREAM, w="cinzelB", u=ease(lt / 0.4))
            pill(img, sc.get("label", ""), 36, W / 2, 270, u=ease((lt - 0.5) / 0.4))
        return img
    if m == "scan":
        charred(d, 520, 560, 1.4, 0.0, seed=2)
        bx = 520 - 230 + 460 * ((lt * 0.5) % 1); halo(img, bx, 560, 60, (90, 170, 255), 140); d = ImageDraw.Draw(img)
        d.line([(bx, 380), (bx, 740)], fill=(150, 210, 255), width=5)
        sx0, sx1 = 1000, 1780; pr = ease((lt - 0.3) / max(1.2, min(3.0, dur * 0.5)))
        d.rectangle([sx0, 340, sx0 + (sx1 - sx0) * pr, 780], fill=(48, 40, 34))
        r = random.Random(8)
        for row in range(7):
            x = sx0 + 30
            while x < sx0 + (sx1 - sx0) * pr - 40:
                a = ease((lt - 1.5) / 2.0) * 0.8 * r.uniform(0.5, 1)
                d.text((x, 380 + row * 58), r.choice("ΑΒΓΔΕΗΘΙΚΛΜΝΟΠΡΣΤΥΦΧΩ"), font=F(40, "Bold"), fill=mix((236, 200, 120), (48, 40, 34), a))
                x += 36
        text(img, "VIRTUAL UNWRAPPING", 64, W / 2, 180, GOLD, w="cinzelB", glow=True, u=ease(lt / 0.3))
        pill(img, sc.get("label", ""), 34, W / 2, 900, u=ease((lt - 0.6) / 0.4))
        return img
    if m == "word":
        d.rectangle([260, 300, 1660, 700], fill=(40, 34, 30))
        for k in range(0, 1400, 30): d.line([(260 + k, 300), (260 + k, 700)], fill=(46, 40, 36), width=2)
        n = len(GREEK); f = F(170, "Black"); tw = d.textlength(GREEK, font=f); x = W / 2 - tw / 2
        for i, ch in enumerate(GREEK):
            u = ease((lt - 0.4 - i * 0.18) / 0.35)
            cw = d.textlength(ch, font=f)
            if u > 0:
                halo(img, x + cw / 2, 500, 70, (255, 200, 120), int(90 * u)); d = ImageDraw.Draw(img)
                d.text((x, 500), ch, font=f, fill=mix((250, 220, 150), (40, 34, 30), u), anchor="lm")
            x += cw
        text(img, "PURPLE", 120, W / 2, 830, (186, 110, 230), w="cinzelB", glow=True, u=ease((lt - 2.6) / 0.4))
        text(img, "THE FIRST WORD · 2023", 40, W / 2, 210, DIM, w="Bold", u=ease(lt / 0.3))
        return img
    # reveal: a column of readable-looking text glowing out of the dark
    d.rectangle([380, 420, 1540, 900], fill=(40, 34, 30)); r = random.Random(3)
    for col in range(3):
        for row in range(9):
            u = ease((lt - 0.2 - (col * 9 + row) * 0.05) / 0.3)
            if u <= 0: continue
            s = "".join(r.choice("ΑΒΓΔΕΗΙΚΛΜΝΟΠΡΣΤΥΦΩ") for _ in range(11))
            d.text((430 + col * 370, 445 + row * 50), s, font=F(32, "Bold"), fill=mix((236, 200, 120), (40, 34, 30), u * 0.85))
    for i, s in enumerate(sc["lines"]): text(img, s, 100, W / 2, 180 + i * 120, GOLD if i == 1 else CREAM, w="cinzelB", glow=i == 1, u=ease((lt - 1.0 - i * 0.5) / 0.4))
    return img

def b_recap(sc, lt, dur, t):
    img = stone(t); d = ImageDraw.Draw(img)
    text(img, sc.get("title", "QUICK RECAP"), 92, W / 2, 160, GOLD, w="cinzelB", glow=True, u=1)
    st = sc.get("start", 0); n = len(sc["items"])
    for i, s in enumerate(sc["items"]):
        u = ease((lt - 0.3 - i * (dur - 1.0) / n) / 0.3); y = 330 + i * 120
        if u <= 0: continue
        text(img, roman(st + i + 1), 60, 560, y, GOLD, w="cinzelB", anchor="rm", u=u)
        text(img, s, 62, 620, y, CREAM, w="cinzelB", anchor="lm", u=u, maxw=1150)
    return img

def b_outro(sc, lt, dur, t):
    img = stone(t); d = ImageDraw.Draw(img)
    text(img, sc.get("q", "WHICH ONE SOUNDED THE MOST FAKE?"), 76, W / 2, 300, CREAM, w="cinzelB")
    click = sc.get("click_at", 1.6); on = ease((lt - click) / 0.25); cx, cy, w_, h_ = W / 2, 560, 300, 130
    d.rounded_rectangle([cx - w_ / 2, cy - h_ / 2, cx + w_ / 2, cy + h_ / 2], h_ // 2, fill=GOLD if on > 0.5 else (90, 76, 62), outline=CREAM, width=6)
    kx = cx - w_ / 2 + h_ / 2 + (w_ - h_) * on; d.ellipse([kx - h_ / 2 + 16, cy - h_ / 2 + 16, kx + h_ / 2 - 16, cy + h_ / 2 - 16], fill=CREAM)
    text(img, "FAKE", 64, cx - w_ / 2 - 130, cy, CREAM if on < 0.5 else (90, 76, 62), w="cinzelB"); text(img, "TRUE", 64, cx + w_ / 2 + 130, cy, GOLD if on >= 0.5 else (90, 76, 62), w="cinzelB", glow=on >= 0.5)
    pill(img, "SUBSCRIBE · NEW DEEP DIVE EVERY TUE & FRI", 42, W / 2, 780, u=ease((lt - click - 0.4) / 0.4))
    return img

BEATS = dict(cold=b_cold, chapter=b_chapter, text=b_text, counter=b_counter, quote=b_quote, stamp=b_stamp, timeline=b_timeline,
             tablet=b_tablet, board=b_board, lyre=b_lyre, sqrt=b_sqrt, roads=b_roads, concrete=b_concrete, cup=b_cup, boat=b_boat,
             gobekli=b_gobekli, nolist=b_nolist, scroll=b_scroll, recap=b_recap, outro=b_outro)

# ---------------- narration & score (drone + plucked lyre in D dorian) ----------------
voice, words, total = narrate(spec, lead=0.08, default_gap=0.42, tail=1.5)
n = len(voice); tt = np.arange(n) / SR; music = np.zeros(n, np.float32)
pads = [[73.42, 110.0, 146.83, 220.0], [65.41, 98.0, 130.81, 196.0], [73.42, 110.0, 146.83, 174.61], [58.27, 87.31, 116.54, 174.61]]
seg = 6.0
for i in range(int(total / seg) + 1):
    a, b = int(i * seg * SR), min(int((i + 1.4) * seg * SR), n)
    if a >= n: break
    lt = tt[a:b] - i * seg; env = np.clip(lt / 2.5, 0, 1) * np.clip((seg * 1.4 - lt) / 2.5, 0, 1)
    for f in pads[i % 4]: music[a:b] += (np.sin(2 * np.pi * f * lt) + 0.3 * np.sin(2 * np.pi * f * 1.003 * lt)) * env * 0.024
beat = np.zeros(n, np.float32)
scale = [293.66, 329.63, 349.23, 392.0, 440.0, 493.88, 523.25, 587.33]
rr = random.Random(3); idx = 4
for k in range(int(total / 0.75)):
    if rr.random() < 0.3: continue
    idx = max(0, min(7, idx + rr.choice((-2, -1, -1, 1, 1, 2)))); place(beat, k * 0.75, tone(scale[idx], 1.2, decay=4.5, harm=(1, 2, 3, 4)), 0.011)
music += beat
hook_hit(music, 0.35)
for ln in spec["lines"]:
    if ln["scene"]["type"] == "chapter": place(music, ln["_s"], tone(55, 1.4, decay=2.6, harm=(1, 2)), 0.25); whoosh(music, ln["_s"], 0.16)
    if ln["scene"]["type"] == "stamp": place(music, ln["_s"] + 0.5 + 0.25 * len(ln["scene"]["lines"]), tone(70, 0.4, decay=14, harm=(1, 2, 3)), 0.35)
for ln in spec["lines"][1:]: whoosh(music, ln["_s"], 0.05)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.35)

cur_ch = 0
for ln in spec["lines"]:
    if ln["scene"]["type"] == "chapter": cur_ch = ln["scene"]["ch"]
    ln["_ch"] = cur_ch
NCH = max(ln["_ch"] for ln in spec["lines"])
def _ts(x): x = int(x); return f"{x // 60}:{x % 60:02d}"
_chap = ["0:00 Intro"] + [f"{_ts(ln['_s'])} {ln['scene']['ch']}. {' '.join(w.capitalize() for w in ln['scene']['title'].split())}" for ln in spec["lines"] if ln["scene"]["type"] == "chapter"]
_rc = [ln["_s"] for ln in spec["lines"] if ln["scene"]["type"] == "recap"]
if _rc: _chap.append(f"{_ts(_rc[0])} Recap")
open(work + "_chapters.txt", "w").write("\n".join(_chap) + "\n")
json.dump([[ln["_s"], ln["_se"], ln["scene"]["type"], ln["scene"].get("mode", "")] for ln in spec["lines"]], open(work + "_starts.json", "w"))

groups = caption_groups(words, 6)
def caption(img, t):
    gi, g = group_at(groups, words, t)
    if g is None: return
    d = ImageDraw.Draw(img); ws = [words[i][0] for i in g]; size = 46
    while d.textlength(" ".join(ws), font=F(size, "Bold")) > W - 400 and size > 30: size -= 2
    f = F(size, "Bold"); tw = d.textlength(" ".join(ws), font=f); x = (W - tw) / 2; y = 975
    d.rounded_rectangle([x - 28, y - 14, x + tw + 28, y + size + 18], 14, fill=(12, 9, 7))
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2] + 0.05
        d.text((x, y), w, font=f, fill=GOLD if on else CREAM); x += d.textlength(w + " ", font=f)

def frame(t):
    ln = core.active_line(spec, t, lead=0.05) or spec["lines"][0]
    lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]; sc = ln["scene"]
    if t < 0.05: lt = 1.5                                                                       # frame 0 = full hook
    img = BEATS[sc["type"]](sc, lt, dur, t)
    d = ImageDraw.Draw(img)
    if ln["_ch"]: d.text((W - 60, 50), f"{roman(ln['_ch'])}  ·  {ln['_ch']:02d} / {NCH:02d}", font=F(34, "Bold"), fill=GOLD, anchor="ra")
    d.rounded_rectangle([44, 40, 330, 92], 10, fill=TERRA); d.text((62, 48), "SOUNDS FAKE  ?!", font=F(30, "Black"), fill=CREAM)
    caption(img, t)
    d.rectangle([0, H - 6, int(W * t / total), H], fill=GOLD)
    return img.tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","):
            Image.frombytes("RGB", (W, H), frame(float(tt_))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s")
    else:
        if os.environ.get("PART"):
            i_, n_ = map(int, os.environ["PART"].split("/")); N = int(total * FPS); a_, b_ = N * i_ // n_, N * (i_ + 1) // n_
            ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", f"{work}_part{i_}.mp4"], stdin=subprocess.PIPE)
            for fi in range(a_, b_): ff.stdin.write(frame(fi / FPS))
            ff.stdin.close(); ff.wait(); print("part done", i_); sys.exit(0)
        tmp = out_path[:-4] + ".part.mp4"
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                               "-i", "-", "-i", work + "_audio.wav", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
                               "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", tmp], stdin=subprocess.PIPE)
        for fi in range(int(total * FPS)): ff.stdin.write(frame(fi / FPS))
        ff.stdin.close()
        if ff.wait() == 0: os.replace(tmp, out_path); print(f"done {total:.1f}s")
        else: raise SystemExit("ffmpeg failed")
