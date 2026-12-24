"""LONG-FORM (16:9, 1920x1080) — 'Sounds Fake: Deep Dive' ep14: INSECTS THAT SOUND FAKE.
Look: a naturalist's macro lens at dusk — deep forest-green backdrop with soft drifting bokeh (pollen / firefly glow),
leaf-green + amber accents, clean glowing Inter type, crisp anti-aliased insect drawings (ants, midge, mayfly, cicada,
monarch, locust, planthopper with meshing gears, caterpillar -> moth). Icy variant for the Antarctic chapter.
Based on engine/long/space_deep_dive.py (via the ep13 engine structure).
Usage: python3 engine/long/ep14_insects.py spec.json out.mp4 [t1,t2,... preview]
"""
import json, math, os, random, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import core
from core import narrate, write_audio, caption_groups, group_at, ease, eout, back, tone, place, hook_hit, whoosh, SR

W, H, FPS = 1920, 1080, 30
spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]
rng = np.random.default_rng(14); random.seed(14)
FD = os.environ.get("FONT_DIR", "/usr/share/fonts/opentype/inter/").rstrip("/") + "/"
_fc = {}
def F(s, w="Black"):
    k = (int(s), w)
    if k not in _fc: _fc[k] = ImageFont.truetype(f"{FD}InterDisplay-{w}.otf", int(s))
    return _fc[k]

BG = (10, 22, 16)
CREAM, AMBER, LEAF, MOSS, DIM, RED, ICE, SOIL, ORANGE = (238, 244, 226), (255, 188, 64), (132, 214, 96), (60, 110, 60), (140, 168, 140), (236, 86, 60), (150, 215, 255), (92, 62, 40), (245, 130, 30)
INK = (12, 16, 12)

# ---------------- backgrounds ----------------
def lowf(h, w, cell, seed):
    r = np.random.default_rng(seed); s = r.random((h // cell + 2, w // cell + 2)).astype(np.float32)
    return np.asarray(Image.fromarray((s * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)).astype(np.float32) / 255
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
vig = np.clip(1 - (((xx - W * 0.5) / (W * 0.8)) ** 2 + ((yy - H * 0.42) / (H * 0.9)) ** 2), 0, 1) ** 1.3
def mkbg(base, tint, seed):
    S = np.array(base, np.float32) * (0.45 + 0.95 * vig[..., None])
    S += (lowf(H, W, 220, seed) - 0.5)[..., None] * np.array(tint, np.float32)
    S += (lowf(H, W, 40, seed + 1) - 0.5)[..., None] * 6
    S += np.random.default_rng(seed).normal(0, 1.8, (H, W, 1)).astype(np.float32)
    return Image.fromarray(np.clip(S, 0, 255).astype(np.uint8))
BG_IMG = mkbg(BG, (16, 30, 10), 3)
ICE_BG = mkbg((14, 24, 36), (10, 20, 34), 5)

def soft_dot(r, col, a=200):
    s = int(r * 4); m = Image.new("L", (s, s), 0); ImageDraw.Draw(m).ellipse([s / 2 - r, s / 2 - r, s / 2 + r, s / 2 + r], fill=a)
    m = m.filter(ImageFilter.GaussianBlur(r * 0.45)); sp = Image.new("RGBA", (s, s), col + (0,)); sp.putalpha(m); return sp
BOKEH = [(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(6, 26), rng.uniform(0.3, 1.0), rng.uniform(0, 6.28), int(rng.integers(0, 3))) for _ in range(34)]
BK_SPR = {}
def bokeh_spr(r, kind):
    k = (int(r), kind)
    if k not in BK_SPR: BK_SPR[k] = soft_dot(int(r), [(150, 210, 90), (255, 200, 90), (110, 170, 120)][kind], 70)
    return BK_SPR[k]
FLAKES = [(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(2, 5), rng.uniform(20, 60), rng.uniform(0, 6.28)) for _ in range(120)]

def bg(t, ice=False):
    img = (ICE_BG if ice else BG_IMG).copy()
    if ice:
        d = ImageDraw.Draw(img)
        for (x0, y0, r, sp, ph) in FLAKES:
            x = (x0 + 30 * math.sin(t * 0.5 + ph)) % W; y = (y0 + sp * t) % H; c = int(150 + 60 * r / 5)
            d.ellipse([x - r, y - r, x + r, y + r], fill=(c, c + 10, min(255, c + 30)))
        return img
    for (x0, y0, r, sp, ph, kind) in BOKEH:
        x = (x0 + 14 * math.sin(t * 0.25 * sp + ph)) % W; y = (y0 - 10 * sp * t) % H
        s = bokeh_spr(r * (0.8 + 0.2 * math.sin(t + ph)), kind); img.paste(s, (int(x - s.width / 2), int(y - s.height / 2)), s)
    return img

_halo = {}
def halo(img, cx, cy, r, col, strength=160):
    k = (int(r), col, strength)
    if k not in _halo:
        s = int(r * 4); m = Image.new("L", (s, s), 0); ImageDraw.Draw(m).ellipse([s / 2 - r, s / 2 - r, s / 2 + r, s / 2 + r], fill=strength)
        _halo[k] = (Image.new("RGB", (s, s), col), m.filter(ImageFilter.GaussianBlur(r * 0.5)))
    c, m = _halo[k]; img.paste(c, (int(cx - c.width / 2), int(cy - c.height / 2)), m)

# ---------------- type ----------------
def mix(c, b, u): return tuple(int(c[i] * u + b[i] * (1 - u)) for i in range(3))
_glow = {}
def text(img, s, size, x, y, col=CREAM, w="Black", anchor="mm", u=1.0, maxw=W - 220, glow=False, shadow=True):
    if u <= 0: return
    d = ImageDraw.Draw(img)
    while d.textlength(s, font=F(size, w)) > maxw and size > 24: size -= 4
    f = F(size, w); y = y + (1 - min(1, u)) * 24; uu = min(1.0, u)
    if glow:
        k = (s, size, w, col, anchor)
        if k not in _glow:
            bb = [int(v) for v in d.textbbox((0, 0), s, font=f, anchor=anchor)]; pad = int(size * 0.7)
            m = Image.new("L", (bb[2] - bb[0] + 2 * pad, bb[3] - bb[1] + 2 * pad), 0)
            ImageDraw.Draw(m).text((-bb[0] + pad, -bb[1] + pad), s, font=f, fill=150, anchor=anchor)
            _glow[k] = (Image.new("RGB", m.size, col), m.filter(ImageFilter.GaussianBlur(size * 0.18)), bb[0] - pad, bb[1] - pad)
        c, m, ox, oy = _glow[k]
        mm = m if uu >= 1 else m.point(lambda v: int(v * uu))
        img.paste(c, (int(x + ox), int(y + oy)), mm); d = ImageDraw.Draw(img)
    if shadow: d.text((x + 3, y + 4), s, font=f, fill=mix((0, 0, 0), BG, uu), anchor=anchor)
    d.text((x, y), s, font=f, fill=mix(col, BG, uu), anchor=anchor)

def pill(img, s, size, x, y, fill=AMBER, ink=INK, u=1.0):
    if u <= 0: return
    d = ImageDraw.Draw(img); f = F(size, "Bold"); tw = d.textlength(s, font=f); y = y + (1 - min(1, u)) * 16
    d.rounded_rectangle([x - tw / 2 - 30, y - size * 0.78, x + tw / 2 + 30, y + size * 0.78], int(size * 0.78), fill=mix(fill, BG, min(1, u)))
    d.text((x, y), s, font=f, fill=mix(ink, BG, min(1, u)), anchor="mm")

def fmtnum(v, sc):
    k = sc.get("fmt", "int")
    if k == "f1": return f"{v:,.1f}"
    if sc.get("plain"): return str(int(round(v)))
    return f"{int(round(v)):,}"

# ---------------- anti-aliased sprite helper ----------------
SS = 3
_spr = {}
def sprite(key, w_, h_, draw_fn):
    """draw_fn(d, s) draws into a (w_*SS, h_*SS) RGBA canvas with scale s=SS; result is downsampled & cached."""
    if key not in _spr:
        im = Image.new("RGBA", (w_ * SS, h_ * SS), (0, 0, 0, 0)); draw_fn(ImageDraw.Draw(im), SS)
        _spr[key] = im.resize((w_, h_), Image.LANCZOS)
        if len(_spr) > 3000: _spr.clear()
    return _spr[key]
def put(img, sp, cx, cy, rot=0.0, alpha=1.0):
    if rot: sp = sp.rotate(rot, resample=Image.BICUBIC, expand=True)
    if alpha < 1: sp = sp.copy(); sp.putalpha(sp.getchannel("A").point(lambda v: int(v * alpha)))
    img.paste(sp, (int(cx - sp.width / 2), int(cy - sp.height / 2)), sp)

def E(d, cx, cy, rx, ry, fill, s): d.ellipse([(cx - rx) * s, (cy - ry) * s, (cx + rx) * s, (cy + ry) * s], fill=fill)
def Ln(d, pts, fill, wd, s): d.line([(x * s, y * s) for x, y in pts], fill=fill, width=max(1, int(wd * s)), joint="curve")
def Pg(d, pts, fill, s): d.polygon([(x * s, y * s) for x, y in pts], fill=fill)

# --- ant (top view, facing right), size ~ L px long ---
def ant(L, ph=0, col=(150, 84, 50), hi=(206, 138, 90)):
    ph = int(ph) % 4; key = ("ant", int(L), ph, col)
    def dr(d, s):
        k = L / 100.0; cx, cy = 60 * k, 45 * k
        sw = [-1, 1, -1, 1][ph] * 10
        for j, (bx, ang) in enumerate(((cx - 2 * k, 50), (cx + 4 * k, 90), (cx + 10 * k, 125))):
            for side in (-1, 1):
                a = math.radians(ang + (sw if (j + (side > 0)) % 2 == 0 else -sw))
                kx, ky = bx + 18 * k * math.cos(a) * (-1), cy + side * 16 * k * math.sin(a)
                fx, fy = kx + (-12 if j == 0 else 10 if j == 2 else 0) * k, ky + side * 16 * k
                Ln(d, [(bx, cy), (kx, ky), (fx, fy)], col, 2.4 * k, s)
        E(d, cx - 28 * k, cy, 22 * k, 16 * k, col, s); E(d, cx - 32 * k, cy - 5 * k, 9 * k, 5 * k, hi, s)     # gaster
        E(d, cx - 6 * k, cy, 5 * k, 4 * k, col, s)                                                            # petiole
        E(d, cx + 8 * k, cy, 13 * k, 7.5 * k, col, s)                                                         # thorax
        E(d, cx + 30 * k, cy, 11 * k, 10 * k, col, s); E(d, cx + 32 * k, cy - 4 * k, 4 * k, 3 * k, hi, s)     # head
        for side in (-1, 1):
            Ln(d, [(cx + 36 * k, cy + side * 5 * k), (cx + 46 * k, cy + side * 18 * k), (cx + 60 * k, cy + side * 16 * k)], col, 2 * k, s)
            Ln(d, [(cx + 40 * k, cy + side * 3 * k), (cx + 46 * k, cy + side * 1 * k)], col, 2.6 * k, s)
    return sprite(key, int(L * 1.25), int(L * 0.95), dr)

def midge(L, col=(36, 34, 40)):
    def dr(d, s):
        k = L / 100.0; cx, cy = 62 * k, 50 * k
        for j, bx in enumerate((cx - 4 * k, cx + 2 * k, cx + 8 * k)):
            for side in (-1, 1):
                Ln(d, [(bx, cy), (bx + (j - 1) * 14 * k, cy + side * 22 * k), (bx + (j - 1) * 26 * k, cy + side * 44 * k)], col, 2 * k, s)
        E(d, cx - 22 * k, cy, 22 * k, 8 * k, col, s)
        for i in range(5): Ln(d, [(cx - 38 * k + i * 8 * k, cy - 7 * k), (cx - 38 * k + i * 8 * k, cy + 7 * k)], (70, 66, 76), 1.2 * k, s)
        E(d, cx + 6 * k, cy, 11 * k, 9 * k, col, s); E(d, cx + 22 * k, cy, 7 * k, 7 * k, col, s)
        for side in (-1, 1): Ln(d, [(cx + 26 * k, cy + side * 3 * k), (cx + 42 * k, cy + side * 14 * k)], col, 1.6 * k, s)
    return sprite(("midge", int(L), col), int(L * 1.2), int(L), dr)

def mayfly(L, flap=0):
    def dr(d, s):
        k = L / 100.0; cx, cy = 70 * k, 70 * k
        Pg(d, [(cx - 6 * k, cy - 4 * k), (cx - 30 * k, cy - (58 - flap) * k), (cx - 4 * k, cy - (52 - flap) * k), (cx + 10 * k, cy - 4 * k)], (220, 232, 210, 170), s)
        for i in range(4): Ln(d, [(cx, cy - 4 * k), (cx - 24 * k + i * 7 * k, cy - (52 - flap) * k)], (120, 130, 110, 200), 0.8 * k, s)
        Ln(d, [(cx + 14 * k, cy), (cx - 10 * k, cy + 2 * k), (cx - 40 * k, cy - 4 * k), (cx - 58 * k, cy - 14 * k)], (190, 160, 100), 5 * k, s)
        for i, dy in enumerate((-22, -14, -6)): Ln(d, [(cx - 58 * k, cy - 14 * k), (cx - 110 * k, cy + dy * k - 10 * k)], (190, 160, 100), 1.0 * k, s)
        E(d, cx + 14 * k, cy, 9 * k, 6 * k, (170, 140, 86), s); E(d, cx + 24 * k, cy - 1 * k, 5 * k, 5 * k, (60, 50, 40), s)
        for j in (0, 1, 2): Ln(d, [(cx + 10 * k + j * 3 * k, cy + 4 * k), (cx + (2 + j * 10) * k, cy + 22 * k)], (150, 120, 80), 1.2 * k, s)
    return sprite(("mayfly", int(L), int(flap)), int(L * 1.5), int(L * 1.1), dr)

def locust(L, flap=0, col=(130, 100, 50)):
    def dr(d, s):
        k = L / 100.0; cx, cy = 50 * k, 30 * k
        if flap: Pg(d, [(cx - 10 * k, cy - 4 * k), (cx - 30 * k, cy - 26 * k), (cx + 14 * k, cy - 6 * k)], (200, 180, 140, 180), s)
        E(d, cx, cy, 34 * k, 8 * k, col, s); E(d, cx + 34 * k, cy - 2 * k, 8 * k, 8 * k, col, s)
        Ln(d, [(cx - 4 * k, cy + 4 * k), (cx - 26 * k, cy - 12 * k), (cx - 36 * k, cy + 14 * k)], col, 3 * k, s)
        Ln(d, [(cx + 10 * k, cy + 6 * k), (cx + 14 * k, cy + 16 * k)], col, 1.5 * k, s); Ln(d, [(cx + 20 * k, cy + 6 * k), (cx + 26 * k, cy + 16 * k)], col, 1.5 * k, s)
        Ln(d, [(cx + 40 * k, cy - 6 * k), (cx + 56 * k, cy - 18 * k)], col, 1.2 * k, s)
    return sprite(("loc", int(L), int(flap), col), int(L), int(L * 0.6), dr)

def cicada(L):
    def dr(d, s):
        k = L / 100.0; cx = 50 * k
        for side in (-1, 1):
            Pg(d, [(cx, 40 * k), (cx + side * 48 * k, 70 * k), (cx + side * 40 * k, 128 * k), (cx + side * 8 * k, 140 * k)], (200, 230, 220, 120), s)
            for i in range(4): Ln(d, [(cx + side * 4 * k, 46 * k), (cx + side * (14 + i * 9) * k, 132 * k - i * 14 * k)], (60, 80, 70, 200), 1 * k, s)
        E(d, cx, 74 * k, 17 * k, 34 * k, (30, 30, 26), s); E(d, cx, 40 * k, 22 * k, 14 * k, (40, 38, 32), s)
        for side in (-1, 1): E(d, cx + side * 22 * k, 34 * k, 8 * k, 8 * k, (220, 50, 30), s); E(d, cx + side * 20 * k, 32 * k, 2.5 * k, 2.5 * k, (255, 170, 150), s)
        Ln(d, [(cx - 14 * k, 56 * k), (cx + 14 * k, 56 * k)], (200, 140, 60), 2.5 * k, s)
    return sprite(("cic", int(L)), int(L), int(L * 1.45), dr)

def butterfly(L, flap=1.0, col=ORANGE):
    """top view monarch; flap in 0.15..1 (wing width scale)."""
    fq = round(flap * 12) / 12
    def dr(d, s):
        k = L / 100.0; cx, cy = 60 * k, 50 * k; f = fq
        for side in (-1, 1):
            fw = [(cx, cy - 4 * k), (cx + side * 54 * f * k, cy - 46 * k), (cx + side * 58 * f * k, cy - 8 * k), (cx + side * 6 * f * k, cy + 2 * k)]
            hw = [(cx, cy + 2 * k), (cx + side * 44 * f * k, cy + 10 * k), (cx + side * 30 * f * k, cy + 42 * k), (cx + side * 4 * f * k, cy + 18 * k)]
            Pg(d, fw, (20, 14, 10), s); Pg(d, hw, (20, 14, 10), s)
            sh = lambda pts, a: [(cx + (x - cx) * a, cy + (y - cy) * a + (1 - a) * 2 * k) for x, y in pts]
            Pg(d, sh(fw, 0.8), col, s); Pg(d, sh(hw, 0.78), col, s)
            for (x, y) in fw[1:3] + hw[1:3]:
                Ln(d, [(cx, cy), (cx + (x - cx) * 0.8, cy + (y - cy) * 0.8)], (30, 18, 10), 1.6 * k, s)
            if f > 0.4:
                for i in range(3): E(d, cx + side * (48 - i * 6) * f * k, cy - (38 - i * 12) * k, 1.8 * k, 1.8 * k, (250, 250, 240), s)
        E(d, cx, cy + 4 * k, 3.5 * k, 22 * k, (22, 16, 12), s); E(d, cx, cy - 18 * k, 4 * k, 4 * k, (22, 16, 12), s)
        for side in (-1, 1): Ln(d, [(cx, cy - 20 * k), (cx + side * 12 * k, cy - 38 * k)], (22, 16, 12), 1.2 * k, s)
    return sprite(("bfly", int(L), fq, col), int(L * 1.2), int(L), dr)

def caterpillar(L, ph=0.0):
    pq = round((ph % 1) * 8) / 8
    def dr(d, s):
        k = L / 100.0; n = 11
        for i in range(n):
            x = 12 * k + i * 8.5 * k; y = 30 * k - 6 * k * max(0, math.sin((i / n + pq) * 2 * math.pi)) ** 2
            E(d, x, y, 7.5 * k, 8.5 * k, (110, 190, 80), s); E(d, x - 1 * k, y + 2 * k, 6 * k, 5 * k, (90, 165, 66), s)
            if 1 <= i <= 8: Ln(d, [(x - 4 * k, y + 4 * k), (x + 3 * k, y - 5 * k)], (235, 245, 225), 1.4 * k, s)
            if i < n - 1: E(d, x, y + 8 * k, 1.6 * k, 2.2 * k, (50, 90, 40), s)
        hx = 12 * k + (n - 1) * 8.5 * k
        E(d, hx + 3 * k, 29 * k, 7 * k, 7 * k, (70, 140, 60), s)
        Ln(d, [(16 * k, 24 * k), (6 * k, 12 * k)], (200, 80, 60), 2 * k, s)                       # tail horn (left)
    return sprite(("cat", int(L), pq), int(L * 1.08), int(L * 0.45), dr)

def moth(L, flap=1.0):
    fq = round(flap * 10) / 10
    def dr(d, s):
        k = L / 100.0; cx, cy = 60 * k, 42 * k; f = fq
        for side in (-1, 1):
            Pg(d, [(cx, cy - 6 * k), (cx + side * 58 * f * k, cy - 2 * k), (cx + side * 50 * f * k, cy + 10 * k), (cx + side * 6 * k, cy + 10 * k)], (128, 116, 98), s)
            Pg(d, [(cx, cy + 6 * k), (cx + side * 26 * f * k, cy + 14 * k), (cx + side * 20 * f * k, cy + 22 * k), (cx + side * 4 * k, cy + 16 * k)], (110, 86, 70), s)
            for i in range(3): Ln(d, [(cx + side * (14 + i * 12) * f * k, cy - 3 * k), (cx + side * (10 + i * 12) * f * k, cy + 8 * k)], (80, 72, 60), 1.4 * k, s)
        E(d, cx, cy + 10 * k, 5 * k, 22 * k, (96, 84, 70), s)
        for i in range(4): Ln(d, [(cx - 4 * k, cy + 12 * k + i * 5 * k), (cx + 4 * k, cy + 12 * k + i * 5 * k)], (230, 200, 120), 1.3 * k, s)
        E(d, cx, cy - 10 * k, 5 * k, 5 * k, (96, 84, 70), s)
        for side in (-1, 1): Ln(d, [(cx, cy - 12 * k), (cx + side * 10 * k, cy - 26 * k)], (96, 84, 70), 1.2 * k, s)
    return sprite(("moth", int(L), fq), int(L * 1.2), int(L * 0.85), dr)

def pupa(L, glow=False):
    def dr(d, s):
        k = L / 100.0
        Pg(d, [(50 * k, 6 * k), (68 * k, 30 * k), (72 * k, 70 * k), (60 * k, 112 * k), (50 * k, 122 * k), (40 * k, 112 * k), (28 * k, 70 * k), (32 * k, 30 * k)], (122, 78, 42), s)
        for i in range(6): Ln(d, [(36 * k + i * 1.2 * k, (62 + i * 9) * k), (64 * k - i * 1.2 * k, (62 + i * 9) * k)], (90, 56, 30), 1.6 * k, s)
        Pg(d, [(44 * k, 20 * k), (58 * k, 26 * k), (62 * k, 56 * k), (48 * k, 50 * k)], (160, 108, 62), s)
    return sprite(("pupa", int(L)), int(L), int(L * 1.3), dr)

def hopper(L):
    """Issus nymph-like planthopper, side view, facing right."""
    def dr(d, s):
        k = L / 100.0
        Pg(d, [(12 * k, 52 * k), (26 * k, 22 * k), (58 * k, 12 * k), (86 * k, 26 * k), (96 * k, 46 * k), (88 * k, 60 * k), (30 * k, 64 * k)], (150, 160, 90), s)
        Pg(d, [(30 * k, 30 * k), (58 * k, 20 * k), (80 * k, 30 * k), (60 * k, 40 * k)], (176, 186, 110), s)
        E(d, 86 * k, 40 * k, 7 * k, 7 * k, (60, 40, 30), s); E(d, 88 * k, 38 * k, 2 * k, 2 * k, (230, 220, 200), s)
        Ln(d, [(44 * k, 60 * k), (30 * k, 76 * k), (52 * k, 92 * k), (18 * k, 94 * k)], (120, 130, 70), 4 * k, s)   # hind leg (folded)
        E(d, 42 * k, 62 * k, 6 * k, 6 * k, AMBER, s)                                                              # gear spot
        for x in (66, 78): Ln(d, [(x * k, 60 * k), (x * k + 4 * k, 78 * k), (x * k + 10 * k, 82 * k)], (120, 130, 70), 2.4 * k, s)
    return sprite(("hop", int(L)), int(L), int(L), dr)

def bird_icon(L, col):
    def dr(d, s):
        k = L / 100.0
        E(d, 50 * k, 55 * k, 30 * k, 18 * k, col, s); E(d, 80 * k, 40 * k, 12 * k, 12 * k, col, s)
        Pg(d, [(90 * k, 38 * k), (102 * k, 42 * k), (90 * k, 46 * k)], (230, 170, 60), s)
        Pg(d, [(30 * k, 50 * k), (6 * k, 36 * k), (20 * k, 62 * k)], col, s); Pg(d, [(44 * k, 50 * k), (60 * k, 20 * k), (64 * k, 52 * k)], mix(col, (255, 255, 255), 0.8), s)
        for x in (44, 56): Ln(d, [(x * k, 70 * k), (x * k, 86 * k)], (230, 170, 60), 2.2 * k, s)
    return sprite(("bird", int(L), col), int(L * 1.05), int(L * 0.9), dr)
def mammal_icon(L, col):
    def dr(d, s):
        k = L / 100.0
        E(d, 46 * k, 50 * k, 32 * k, 17 * k, col, s); E(d, 82 * k, 36 * k, 12 * k, 10 * k, col, s)
        Pg(d, [(78 * k, 28 * k), (82 * k, 14 * k), (86 * k, 28 * k)], col, s); Pg(d, [(70 * k, 40 * k), (82 * k, 34 * k), (74 * k, 54 * k)], col, s)
        for x in (24, 36, 58, 68): Ln(d, [(x * k, 58 * k), (x * k, 86 * k)], col, 5 * k, s)
        Ln(d, [(16 * k, 46 * k), (6 * k, 60 * k)], col, 3 * k, s)
    return sprite(("mam", int(L), col), int(L), int(L * 0.95), dr)

# --- gears ---
def gear_pts(cx, cy, R, n, rot, depth=0.16):
    pts = []
    for i in range(n):
        a0 = rot + i * 2 * math.pi / n
        for (da, rr) in ((-0.30, 1 - depth), (-0.16, 1 + depth * 0.7), (0.16, 1 + depth * 0.7), (0.30, 1 - depth)):
            a = a0 + da * 2 * math.pi / n; pts.append((cx + R * rr * math.cos(a), cy + R * rr * math.sin(a)))
    return pts
def gear(R, n, rot, col=AMBER, dark=(150, 96, 24)):
    q = round((rot % (2 * math.pi / n)) / (2 * math.pi / n) * 24) / 24 * (2 * math.pi / n)
    def dr(d, s):
        c = R * 1.25
        Pg(d, gear_pts(c, c, R, n, q), col, s)
        E(d, c, c, R * 0.62, R * 0.62, dark, s); E(d, c, c, R * 0.5, R * 0.5, mix(col, (255, 255, 255), 0.85), s)
        for i in range(5):
            a = q + i * 2 * math.pi / 5; E(d, c + R * 0.3 * math.cos(a), c + R * 0.3 * math.sin(a), R * 0.08, R * 0.08, dark, s)
        E(d, c, c, R * 0.12, R * 0.12, dark, s)
    return sprite(("gear", int(R), n, round(q, 4), col), int(R * 2.5), int(R * 2.5), dr)
def gear_pair(img, cx, cy, R, n, t, speed=0.8, col=AMBER, u=1.0):
    rot = t * speed; gap = R * 1.96
    put(img, gear(R, n, rot, col), cx - gap / 2, cy, alpha=u)
    put(img, gear(R, n, -rot, col), cx + gap / 2, cy, alpha=u)

# ---------------- generic beats ----------------
def b_cold(sc, lt, dur, t):
    img = bg(t); size = sc.get("size", 124)
    for i, s in enumerate(sc["lines"]):
        text(img, s, size, W / 2, 380 + i * size * 1.2, AMBER if i == 1 else CREAM, glow=i == 1, u=1.0 if i == 0 else ease((lt - 0.4) / 0.4))
    for k in range(5):
        x = (lt * 160 + k * 120) % (W + 200) - 100; put(img, ant(70, int(lt * 10) + k), x, 880)
    if "sub" in sc: pill(img, sc["sub"], 40, W / 2, 740, u=ease((lt - 0.8) / 0.4))
    return img

def b_chapter(sc, lt, dur, t):
    img = bg(t); u = back(lt / 0.45); d = ImageDraw.Draw(img)
    sz = int(300 * (0.85 + 0.15 * min(1, u)))
    halo(img, W / 2, 420, 220, (60, 110, 40), 90)
    text(img, f"{sc['ch']:02d}", sz, W / 2, 410, AMBER, glow=True, u=min(1, u))
    text(img, sc["title"], 86, W / 2, 640, CREAM, u=ease((lt - 0.3) / 0.4))
    if "sub" in sc: text(img, sc["sub"], 42, W / 2, 732, LEAF, w="SemiBold", u=ease((lt - 0.6) / 0.4))
    p = eout(lt / 0.8); d = ImageDraw.Draw(img); d.line([(W / 2 - 560 * p, 812), (W / 2 + 560 * p, 812)], fill=MOSS, width=3)
    put(img, ant(56, int(lt * 12)), W / 2 - 560 + 1120 * ((lt * 0.22) % 1), 790)
    return img

def b_text(sc, lt, dur, t):
    img = bg(t); size = sc.get("size", 100)
    for i, s in enumerate(sc["lines"]):
        acc = str(i) in sc.get("accent", {})
        text(img, s, size, W / 2, sc.get("y", 420) + i * size * 1.3, AMBER if acc else CREAM, glow=acc, u=ease((lt - i * 0.35) / 0.4))
    return img

def b_counter(sc, lt, dur, t):
    img = bg(t)
    v = sc["from"] + (sc["to"] - sc["from"]) * eout((lt - 0.2) / max(0.6, sc.get("secs", 2.0)))
    s = sc.get("prefix", "") + fmtnum(v, sc) + sc.get("suffix", "")
    text(img, s, sc.get("size", 210), W / 2, 420, AMBER, glow=lt > 0.2 + sc.get("secs", 2.0), u=ease(lt / 0.3), maxw=W - 160)
    text(img, sc["label"], 62, W / 2, 620, CREAM, u=ease((lt - 0.3) / 0.4))
    if "note" in sc: text(img, sc["note"], 40, W / 2, 705, LEAF, w="SemiBold", u=ease((lt - 0.9) / 0.4))
    return img

_st = {}
def stamp_img(s, size=150, col=RED, rot=-7):
    k = (s, size, rot)
    if k not in _st:
        f = F(size, "Black"); tw = int(ImageDraw.Draw(Image.new("L", (1, 1))).textlength(s, font=f))
        w_, h_ = tw + 120, int(size * 1.7)
        m = Image.new("L", (w_, h_), 0); dd = ImageDraw.Draw(m)
        dd.rounded_rectangle([8, 8, w_ - 8, h_ - 8], 18, outline=255, width=12); dd.text((w_ / 2, h_ / 2 + 4), s, font=f, fill=255, anchor="mm")
        nz = np.random.default_rng(len(s)).random((h_, w_))
        a = np.asarray(m).astype(np.float32) * (0.6 + 0.4 * (nz > 0.2))
        m = Image.fromarray(a.astype(np.uint8)).rotate(rot, expand=True, resample=Image.BICUBIC)
        rgba = Image.new("RGBA", m.size, col + (0,)); rgba.putalpha(m.point(lambda v: int(v * 0.95))); _st[k] = rgba
    return _st[k]
def put_stamp(img, s, x, y, lt, at=0.3, size=150):
    if lt < at: return
    p = min(1.0, (lt - at) / 0.22); scl = 1.0 + 0.7 * (1 - p) ** 2; sp = stamp_img(s, size)
    if scl != 1.0: sp = sp.resize((int(sp.width * scl), int(sp.height * scl)), Image.BILINEAR)
    put(img, sp, x, y, alpha=p)

def b_stamp(sc, lt, dur, t):
    img = bg(t)
    for i, s in enumerate(sc["lines"]): text(img, s, 76, W / 2, 230 + i * 100, CREAM, u=ease((lt - i * 0.25) / 0.35))
    for k in range(7):
        put(img, locust(150, 0, (110, 96, 80)), 330 + k * 210, 470 + 20 * (k % 2), alpha=0.35 + 0.65 * (1 - ease((lt - 0.8) / 1.2)))
    put_stamp(img, sc["stamp"], W / 2, 500, lt, at=0.9, size=170)
    return img

def b_recap(sc, lt, dur, t):
    img = bg(t)
    text(img, sc.get("title", "QUICK RECAP"), 90, W / 2, 160, AMBER, glow=True)
    st = sc.get("start", 0); n = len(sc["items"])
    for i, s in enumerate(sc["items"]):
        u = ease((lt - 0.3 - i * (dur - 1.0) / n) / 0.3); y = 330 + i * 120
        if u <= 0: continue
        text(img, f"{st + i + 1:02d}", 60, 520, y, AMBER, anchor="rm", u=u)
        text(img, s, 60, 580, y, CREAM, anchor="lm", u=u, maxw=1180)
    return img

def b_outro(sc, lt, dur, t):
    img = bg(t); d = ImageDraw.Draw(img)
    text(img, sc.get("q", "WHICH ONE SOUNDED THE MOST FAKE?"), 74, W / 2, 300, CREAM)
    click = sc.get("click_at", 1.6); on = ease((lt - click) / 0.25); cx, cy, w_, h_ = W / 2, 560, 300, 130
    d.rounded_rectangle([cx - w_ / 2, cy - h_ / 2, cx + w_ / 2, cy + h_ / 2], h_ // 2, fill=AMBER if on > 0.5 else (40, 64, 44), outline=CREAM, width=6)
    kx = cx - w_ / 2 + h_ / 2 + (w_ - h_) * on; d.ellipse([kx - h_ / 2 + 16, cy - h_ / 2 + 16, kx + h_ / 2 - 16, cy + h_ / 2 - 16], fill=CREAM)
    text(img, "FAKE", 64, cx - w_ / 2 - 130, cy, CREAM if on < 0.5 else (70, 96, 74)); text(img, "TRUE", 64, cx + w_ / 2 + 130, cy, AMBER if on >= 0.5 else (70, 96, 74), glow=on >= 0.5)
    pill(img, "SUBSCRIBE · NEW DEEP DIVE EVERY TUE & FRI", 42, W / 2, 780, fill=RED, ink=CREAM, u=ease((lt - click - 0.4) / 0.4))
    return img

# ---------------- 1. midge ----------------
def snow_ground(img, y=820):
    d = ImageDraw.Draw(img)
    d.polygon([(0, y + 20 * math.sin(0))] + [(x, y + 16 * math.sin(x / 180)) for x in range(0, W + 40, 40)] + [(W, H), (0, H)], fill=(196, 214, 232))
    d.polygon([(x, y + 16 * math.sin(x / 180) + 40) for x in range(0, W + 40, 40)] + [(W, H), (0, H)], fill=(170, 192, 214))
def b_midge(sc, lt, dur, t):
    img = bg(t, ice=True); m = sc.get("mode")
    if m == "size":
        snow_ground(img); halo(img, 700, 500, 260, (90, 140, 200), 70)
        put(img, midge(520), 700, 520 + 6 * math.sin(t * 3))
        d = ImageDraw.Draw(img); x0, x1, y = 420, 1000, 860; p = eout((lt - 0.4) / 0.8)
        d.line([(x0, y), (x0 + (x1 - x0) * p, y)], fill=INK, width=5)
        for i in range(7):
            x = x0 + i * (x1 - x0) / 6
            if x <= x0 + (x1 - x0) * p + 1: d.line([(x, y - 20), (x, y + 20)], fill=INK, width=4); d.text((x, y + 44), f"{i}", font=F(30, "Bold"), fill=INK, anchor="mm")
        d.text((x1 + 30, y), "mm", font=F(30, "Bold"), fill=INK, anchor="lm")
        u = ease((lt - 1.2) / 0.5)
        if u > 0:
            d.ellipse([1300, 470, 1300 + 580 * 0.98, 470 + 160], fill=mix((240, 236, 220), (14, 24, 36), u))
            text(img, "A GRAIN OF RICE", 40, 1585, 690, CREAM, w="Bold", u=u); text(img, "(same scale)", 32, 1585, 740, ICE, w="SemiBold", u=u)
        pill(img, "2–6 mm LONG", 46, 700, 200, fill=ICE, u=ease((lt - 0.2) / 0.4))
    elif m == "wings":
        snow_ground(img); put(img, midge(460), 620, 540 + 5 * math.sin(t * 3))
        for i, s in enumerate(sc["lines"]): text(img, s, 110, 1380, 420 + i * 150, ICE if i == 0 else CREAM, glow=i == 0, u=ease((lt - 0.3 - i * 0.5) / 0.4))
    elif m == "frozen":
        d = ImageDraw.Draw(img); x0, y0, x1, y1 = 260, 260, 980, 820
        d.rounded_rectangle([x0, y0, x1, y1], 40, fill=(70, 110, 140)); d.rounded_rectangle([x0 + 18, y0 + 18, x1 - 18, y1 - 18], 30, fill=(96, 146, 180))
        for k in range(8): d.line([(x0 + 60 + k * 90, y0 + 40), (x0 + 20 + k * 90, y1 - 40)], fill=(130, 180, 210), width=3)
        def larva(d2, s):
            for i in range(10): E(d2, 30 + i * 22, 40 + 8 * math.sin(i * 0.7), 14, 13, (70, 40, 50), s)
            E(d2, 250, 40 + 8 * math.sin(7), 11, 11, (40, 24, 28), s)
        put(img, sprite(("larva",), 280, 90, larva), (x0 + x1) / 2, (y0 + y1) / 2, alpha=0.85)
        halo(img, x0 + 160, y0 + 120, 60, (220, 240, 255), 120)
        for i, s in enumerate(sc["lines"]): text(img, s, 104 if i == 0 else 70, 1440, 440 + i * 140, ICE if i == 0 else CREAM, glow=i == 0, u=ease((lt - 0.3 - i * 0.5) / 0.4))
        pill(img, "LARVA · ~2 YEARS IN SOIL & MOSS", 36, 1440, 720, fill=ICE, u=ease((lt - 1.2) / 0.4))
    else:  # thermo
        d = ImageDraw.Draw(img); cx, top, bot = 560, 220, 760; p = eout((lt - 0.2) / 1.6)
        d.rounded_rectangle([cx - 44, top, cx + 44, bot], 44, fill=(40, 56, 74)); d.ellipse([cx - 80, bot - 40, cx + 80, bot + 120], fill=(40, 56, 74))
        lvl = top + 60 + (bot - top - 60) * (0.15 + 0.75 * p)
        d.rounded_rectangle([cx - 22, lvl, cx + 22, bot + 10], 22, fill=ICE); d.ellipse([cx - 58, bot - 18, cx + 58, bot + 98], fill=ICE)
        for k in range(9): y = top + 60 + k * (bot - top - 60) / 8; d.line([(cx + 52, y), (cx + 78, y)], fill=DIM, width=3)
        text(img, f"{int(round(20 - 35 * p))} °C", 110, cx, 120, ICE, glow=p > 0.97)
        x0 = 1100; ww = 520; y0 = 360; q = eout((lt - 1.0) / 1.4)
        d.rounded_rectangle([x0, y0, x0 + ww, y0 + 300], 30, outline=CREAM, width=6)
        hh = 288 * (1 - 0.7 * q); d.rounded_rectangle([x0 + 6, y0 + 294 - hh, x0 + ww - 6, y0 + 294], 26, fill=(70, 150, 230))
        text(img, f"−{int(70 * q)}%", 110, x0 + ww / 2, y0 - 90, CREAM, glow=q > 0.97)
        text(img, "BODY WATER LOST", 44, x0 + ww / 2, y0 + 370, CREAM, w="Bold", u=ease((lt - 1.0) / 0.4))
        text(img, "AND STILL ALIVE", 40, x0 + ww / 2, y0 + 430, ICE, w="SemiBold", u=ease((lt - 2.2) / 0.4))
    return img

# ---------------- 2. mayfly ----------------
def b_mayfly(sc, lt, dur, t):
    m = sc.get("mode")
    if m == "water":
        img = bg(t); d = ImageDraw.Draw(img)
        for y in range(0, H, 6): d.rectangle([0, y, W, y + 6], fill=mix((20, 70, 100), (6, 22, 36), y / H))
        d.polygon([(x, 900 + 18 * math.sin(x / 120)) for x in range(0, W + 40, 40)] + [(W, H), (0, H)], fill=(120, 100, 70))
        def nymph(d2, s):
            for i in range(9): E(d2, 40 + i * 16, 40, 11 - i * 0.5, 9 - i * 0.4, (120, 100, 60), s)
            E(d2, 30, 40, 13, 12, (100, 84, 50), s)
            for i in range(6): E(d2, 60 + i * 15, 26, 6, 4, (180, 200, 170, 200), s)
            for dy in (-6, 0, 6): Ln(d2, [(176, 40), (230, 40 + dy * 3)], (150, 130, 90), 2, s)
            for x in (40, 56, 72):
                for side in (-1, 1): Ln(d2, [(x, 40), (x - 10, 40 + side * 26)], (100, 84, 50), 3, s)
        x = 400 + 900 * eout(lt / max(2, dur)); put(img, sprite(("nymph",), 240, 80, nymph).transpose(Image.FLIP_LEFT_RIGHT).resize((720, 240), Image.LANCZOS), x, 830)
        for k in range(14):
            bx = (k * 150 + 60) % W; by = (H - (t * 80 + k * 97) % H); d.ellipse([bx - 8, by - 8, bx + 8, by + 8], outline=(170, 220, 240), width=3)
        text(img, "UNDERWATER", 110, W / 2, 260, CREAM, glow=False, u=ease(lt / 0.4))
        pill(img, "ABOUT A YEAR · SOMETIMES LONGER", 42, W / 2, 400, fill=ICE, u=ease((lt - 0.6) / 0.4))
        return img
    img = bg(t)
    if m == "fly":
        put(img, mayfly(560, 6 * math.sin(t * 9)), W / 2 - 60, 470 + 14 * math.sin(t * 1.6))
        for i, s in enumerate(sc.get("lines", [])): pill(img, s, 46, W / 2, 860, fill=AMBER, u=ease((lt - 1.4) / 0.4))
        pill(img, "ADULT LIFE: ~1–2 DAYS (MOST SPECIES)", 40, W / 2, 150, fill=LEAF, u=ease((lt - 0.3) / 0.4))
    elif m == "bar":
        d = ImageDraw.Draw(img); x0, x1 = 160, 1760; p = eout((lt - 0.2) / 1.3)
        text(img, "LIFE AS A NYMPH", 52, x0, 300, ICE, w="Bold", anchor="lm", u=ease(lt / 0.3))
        d.rounded_rectangle([x0, 340, x0 + (x1 - x0) * p, 440], 24, fill=(70, 150, 210))
        if p > 0.5: text(img, "≈ 1 YEAR", 56, x0 + (x1 - x0) * p - 30, 390, INK, anchor="rm", shadow=False)
        q = ease((lt - 1.6) / 0.4)
        text(img, "LIFE AS AN ADULT (FEMALE)", 52, x0, 600, AMBER, w="Bold", anchor="lm", u=q)
        if q > 0:
            d = ImageDraw.Draw(img); d.rectangle([x0, 640, x0 + 4, 740], fill=AMBER)
            d.line([(x0 + 4, 690), (x0 + 200, 690)], fill=AMBER, width=3)
            text(img, "< 5 MINUTES", 110, x0 + 240, 690, AMBER, anchor="lm", glow=True, u=ease((lt - 2.0) / 0.4))
    else:  # clock
        cx, cy, R = 640, 520, 260; d = ImageDraw.Draw(img); p = min(1, lt / max(1.0, dur - 0.6))
        d.ellipse([cx - R - 14, cy - R - 14, cx + R + 14, cy + R + 14], fill=(30, 46, 34)); d.rectangle([cx - 30, cy - R - 60, cx + 30, cy - R - 16], fill=(30, 46, 34))
        d.pieslice([cx - R, cy - R, cx + R, cy + R], -90 + 360 * p, 270, fill=AMBER)
        sec = int(300 * (1 - p)); text(img, f"{sec // 60}:{sec % 60:02d}", 100, cx, cy, INK if p < 0.6 else CREAM, shadow=False)
        put(img, mayfly(320, 6 * math.sin(t * 9)), 1380, 440 + 10 * math.sin(t * 2))
        text(img, "FIND A MATE. BREED.", 64, 1380, 720, CREAM, u=ease((lt - 0.5) / 0.4))
        text(img, "≈ THE LENGTH OF ONE SONG", 46, 1380, 800, LEAF, w="Bold", u=ease((lt - 2.0) / 0.4))
    return img

# ---------------- 3. ants ----------------
TRAILS = [(rng.uniform(0, 1), rng.uniform(140, 900), rng.uniform(40, 90), rng.uniform(0.002, 0.006), rng.choice([-1, 1])) for _ in range(9)]
def b_ants(sc, lt, dur, t):
    img = bg(t)
    for (off, y0, amp, fq, dirn) in TRAILS:
        for k in range(14):
            x = ((off * W + k * 150 + dirn * t * 120) % (W + 300)) - 150
            y = y0 + amp * math.sin(x * fq * 2 + off * 6); ang = math.degrees(math.atan(amp * fq * 2 * math.cos(x * fq * 2 + off * 6)))
            sp = ant(72, int(t * 12) + k)
            if dirn < 0: sp = sp.transpose(Image.FLIP_LEFT_RIGHT)
            put(img, sp, x, y, rot=-ang * dirn, alpha=0.9)
    d = ImageDraw.Draw(img)
    for i, s in enumerate(sc.get("lines", [])):
        d.rounded_rectangle([W / 2 - 600, 440, W / 2 + 600, 640], 40, fill=(8, 16, 10)); text(img, s, 120, W / 2, 540, AMBER, glow=True, u=ease((lt - 0.2) / 0.4))
    return img

def b_scale(sc, lt, dur, t):
    img = bg(t); d = ImageDraw.Draw(img); cx, cy = W / 2, 360
    tilt = 9 * eout((lt - 1.2) / 1.2); a = math.radians(tilt); L = 600
    lx, ly = cx - L * math.cos(a), cy + L * math.sin(a); rx, ry = cx + L * math.cos(a), cy - L * math.sin(a)
    d.polygon([(cx - 70, 900), (cx + 70, 900), (cx + 14, cy), (cx - 14, cy)], fill=(70, 90, 70)); d.rectangle([cx - 200, 900, cx + 200, 930], fill=(70, 90, 70))
    d.line([(lx, ly), (rx, ry)], fill=AMBER, width=14); d.ellipse([cx - 24, cy - 24, cx + 24, cy + 24], fill=AMBER)
    for (px, py) in ((lx, ly), (rx, ry)):
        d.line([(px, py), (px - 170, py + 220)], fill=DIM, width=3); d.line([(px, py), (px + 170, py + 220)], fill=DIM, width=3)
        d.chord([px - 210, py + 140, px + 210, py + 300], 0, 180, fill=(60, 80, 62))
    u = ease((lt - 0.2) / 0.5)
    if u > 0:
        r = random.Random(3)
        for k in range(26): put(img, ant(54, k), lx - 150 + r.uniform(0, 300), ly + 200 - r.uniform(0, 70) * (k / 26) * 1.5, rot=r.uniform(-40, 40), alpha=u)
        put(img, bird_icon(150, (110, 140, 190)), rx - 90, ry + 160, alpha=ease((lt - 0.5) / 0.5)); put(img, mammal_icon(150, (170, 120, 80)), rx + 90, ry + 160, alpha=ease((lt - 0.7) / 0.5))
    text(img, "ALL ANTS", 56, lx, ly + 380, AMBER, u=u); text(img, "ALL WILD BIRDS + WILD MAMMALS", 44, rx, ry + 380, CREAM, w="Bold", u=ease((lt - 0.6) / 0.4), maxw=720)
    pill(img, "THE ANTS WEIGH MORE", 44, W / 2, 150, u=ease((lt - 2.2) / 0.4))
    return img

# ---------------- 4. cicadas ----------------
def soil(img, y0=430):
    d = ImageDraw.Draw(img)
    for i, col in enumerate(((84, 58, 38), (72, 50, 32), (62, 42, 28), (52, 36, 24))): d.rectangle([0, y0 + i * 160, W, y0 + (i + 1) * 160], fill=col)
    r = random.Random(5)
    for k in range(220): x, y = r.uniform(0, W), r.uniform(y0 + 10, H); s = r.uniform(2, 6); d.ellipse([x - s, y - s, x + s, y + s], fill=(104, 76, 52))
    d.rectangle([0, y0 - 10, W, y0 + 4], fill=(70, 120, 50))
    for k in range(120): x = k * 16 + r.uniform(0, 10); d.line([(x, y0), (x + r.uniform(-8, 8), y0 - r.uniform(14, 40))], fill=(90, 150, 60), width=3)
def b_cicada(sc, lt, dur, t):
    img = bg(t); m = sc.get("mode")
    if m == "loud":
        halo(img, 640, 540, 260, (120, 90, 40), 90); put(img, cicada(380), 640, 540)
        d = ImageDraw.Draw(img)
        for k in range(5):
            ph = (t * 0.9 + k / 5) % 1; r = 240 + ph * 520; c = mix(AMBER, BG, (1 - ph) * 0.9)
            d.arc([640 - r, 540 - r, 640 + r, 540 + r], -40, 40, fill=c, width=8); d.arc([640 - r, 540 - r, 640 + r, 540 + r], 140, 220, fill=c, width=8)
        text(img, sc.get("label", "~110 dB"), 190, 1440, 460, AMBER, glow=True, u=back(lt / 0.4)); text(img, "≈ A MOTORCYCLE", 56, 1440, 620, CREAM, u=ease((lt - 0.8) / 0.4))
        return img
    soil(img); d = ImageDraw.Draw(img)
    for (x0, y0) in ((300, 430), (380, 430)):
        pts = [(x0, y0)]; r = random.Random(x0)
        for k in range(10): pts.append((pts[-1][0] + r.uniform(-60, 60), pts[-1][1] + 60))
        d.line(pts, fill=(130, 96, 60), width=10, joint="curve")
    if m == "ground":
        yrs = 1 + int(16 * min(1, lt / max(1.2, dur - 0.8)))
        d.ellipse([800, 660, 1120, 880], fill=(40, 28, 18))
        def nymph(d2, s):
            E(d2, 60, 50, 34, 22, (170, 120, 70), s); E(d2, 104, 50, 16, 16, (150, 104, 60), s)
            for i in range(5): Ln(d2, [(34 + i * 10, 32), (34 + i * 10, 68)], (130, 90, 50), 2, s)
            for side in (-1, 1):
                Ln(d2, [(100, 50 + side * 12), (122, 50 + side * 30), (138, 50 + side * 26)], (150, 104, 60), 5, s)
                for x in (70, 52): Ln(d2, [(x, 50 + side * 18), (x - 10, 50 + side * 38)], (150, 104, 60), 3, s)
            E(d2, 110, 44, 4, 4, (230, 210, 190), s); E(d2, 110, 56, 4, 4, (230, 210, 190), s)
        put(img, sprite(("cnymph",), 150, 100, nymph).resize((300, 200), Image.LANCZOS), 960, 770, rot=6 * math.sin(t))
        text(img, f"YEAR {yrs}", 120, W / 2, 230, AMBER, glow=yrs == 17); text(img, "13 OR 17 YEARS UNDERGROUND", 44, W / 2, 340, CREAM, w="Bold")
    else:  # emerge
        r = random.Random(11); p = lt / max(1.0, dur)
        for k in range(42):
            x = r.uniform(60, W - 60); delay = r.uniform(0, 0.8); q = ease((p - delay * 0.8) / 0.25)
            d.ellipse([x - 16, 424, x + 16, 440], fill=(30, 20, 12))
            if q > 0: put(img, cicada(70), x, 420 - 120 * q - r.uniform(0, 300) * q, rot=r.uniform(-20, 20))
        pill(img, sc.get("label", ""), 48, W / 2, 760, u=ease((lt - 1.2) / 0.4))
    return img

def b_primes(sc, lt, dur, t):
    img = bg(t); m = sc.get("mode"); d = ImageDraw.Draw(img)
    if m == "show":
        for j, (n_, x) in enumerate(((13, 620), (17, 1300))):
            u = back((lt - 0.3 - j * 0.5) / 0.4); text(img, str(n_), 300, x, 430, AMBER, glow=u >= 1, u=min(1, u))
            pill(img, "PRIME", 46, x, 640, fill=LEAF, u=ease((lt - 0.8 - j * 0.5) / 0.4))
        text(img, "divisible only by 1 and itself", 46, W / 2, 800, CREAM, w="SemiBold", u=ease((lt - 1.8) / 0.4))
        return img
    if m == "predator":
        x0, x1, N = 300, 1800, 70; X = lambda y: x0 + y / N * (x1 - x0); p = eout(lt / 1.2)
        rows = [("CICADA · 17 YEARS", 17, AMBER, 330), ("PREDATOR · 4 YEARS", 4, RED, 560)]
        for (lab, per, col, y) in rows:
            text(img, lab, 34, x0 - 30, y - 70, col, w="Bold", anchor="lm", u=ease(lt / 0.3))
            d.line([(x0, y), (x0 + (x1 - x0) * p, y)], fill=(60, 80, 62), width=4)
            for yr in range(per, N + 1, per):
                if X(yr) <= x0 + (x1 - x0) * p: d.ellipse([X(yr) - 12, y - 12, X(yr) + 12, y + 12], fill=col)
        for yr in range(0, N + 1, 10): d.text((X(yr), 650), f"{yr}", font=F(26, "SemiBold"), fill=DIM, anchor="mm")
        q = ease((lt - 1.6) / 0.4)
        if q > 0: d.line([(X(68), 300), (X(68), 590)], fill=CREAM, width=4); pill(img, "THEY MEET ONLY EVERY 68 YEARS", 44, W / 2, 800, u=q)
        return img
    # sync 13 vs 17 between 1803 and 2024
    a, b = 1803, 2024; x0, x1 = 200, 1720; X = lambda y: x0 + (y - a) / (b - a) * (x1 - x0); p = eout(lt / 1.6)
    for (lab, per, col, y) in (("17-YEAR BROOD", 17, AMBER, 360), ("13-YEAR BROOD", 13, LEAF, 600)):
        text(img, lab, 36, x0, y - 70, col, w="Bold", anchor="lm", u=ease(lt / 0.3))
        d.line([(x0, y), (x0 + (x1 - x0) * p, y)], fill=(60, 80, 62), width=4)
        for yr in range(a, b + 1, per):
            if X(yr) <= x0 + (x1 - x0) * p + 1: r = 16 if yr in (a, b) else 9; d.ellipse([X(yr) - r, y - r, X(yr) + r, y + r], fill=col)
    for yr in (a, b): d.text((X(yr), 700), str(yr), font=F(40, "Bold"), fill=CREAM, anchor="mm")
    q = ease((lt - 1.8) / 0.4)
    if q > 0:
        for yr in (a, b): d.line([(X(yr), 320), (X(yr), 640)], fill=CREAM, width=3)
        pill(img, "BOTH TOGETHER: 2024 · ILLINOIS", 44, W / 2, 840, u=q)
    return img

# ---------------- 5. monarchs ----------------
def path_pt(u):  # stylised route: top-left (north) to bottom-right (Mexico)
    return (260 + 1300 * u + 120 * math.sin(u * 3.0), 250 + 560 * u ** 1.1 - 60 * math.sin(u * 3.14))
def flap(t, sp=7): return 0.25 + 0.75 * abs(math.cos(t * sp))
def b_monarch(sc, lt, dur, t):
    img = bg(t); m = sc.get("mode"); d = ImageDraw.Draw(img)
    if m in ("fly", "home"):
        p = eout(lt / max(1.5, dur - 0.4)); u = p if m == "fly" else 1 - p
        pts = [path_pt(k / 80) for k in range(81)]
        for k in range(0, 80, 2): d.line([pts[k], pts[k + 1]], fill=(90, 120, 90), width=5)
        text(img, "NORTHERN U.S. & CANADA", 38, 300, 185, CREAM, w="Bold", u=ease(lt / 0.3))
        d.ellipse([path_pt(1)[0] - 20, path_pt(1)[1] - 20, path_pt(1)[0] + 20, path_pt(1)[1] + 20], fill=AMBER)
        text(img, "MEXICO", 54, path_pt(1)[0], path_pt(1)[1] + 70, AMBER, u=ease(lt / 0.3))
        x, y = path_pt(u); put(img, butterfly(150, flap(t)), x, y)
        if m == "fly":
            mi = 3000 * p; text(img, f"{int(mi):,} MI", 120, 1450, 330, AMBER, glow=p > 0.97); text(img, f"≈ {int(mi * 1.6):,} KM", 52, 1450, 440, CREAM, w="Bold")
        else:
            halo(img, 1650, 210, 90, (255, 200, 90), 200); d = ImageDraw.Draw(img); d.ellipse([1610, 170, 1690, 250], fill=(255, 220, 120))
            text(img, "NO MAP. NO GUIDE.", 78, 1100, 560, CREAM, u=ease((lt - 0.4) / 0.4)); pill(img, "SUN COMPASS + MAGNETIC SENSE", 40, 1100, 680, u=ease((lt - 1.4) / 0.4))
    elif m == "trees":
        r = random.Random(2)
        for k, (tx, th) in enumerate(((330, 700), (720, 820), (1150, 760), (1560, 700))):
            base = 980
            for j in range(6):
                w_ = 300 - j * 40; y = base - 120 - j * (th / 7)
                d.polygon([(tx - w_ / 2, y), (tx, y - th / 5), (tx + w_ / 2, y)], fill=(24, 60, 40))
            d.rectangle([tx - 16, base - 120, tx + 16, base], fill=(60, 40, 26))
            for n in range(70):
                j = r.randint(0, 5); w_ = 300 - j * 40; y = base - 120 - j * (th / 7) - r.uniform(0, th / 6)
                x = tx + r.uniform(-w_ / 2, w_ / 2) * (1 - (base - 120 - j * (th / 7) - y) / (th / 5))
                put(img, butterfly(34, 0.3 + 0.7 * abs(math.cos(t * 2 + n))), x, y)
        pill(img, "A FEW MOUNTAINS IN CENTRAL MEXICO", 44, W / 2, 130, u=ease((lt - 0.3) / 0.4))
    else:  # relay
        labs = [("MIGRANT", "flies north"), ("CHILD", "~5–7 WEEKS"), ("GRANDCHILD", "~5–7 WEEKS"), ("GREAT-GRANDCHILD", "~5–7 WEEKS")]
        for i, (a_, b_) in enumerate(labs):
            u = ease((lt - 0.3 - i * (dur - 1.2) / 4) / 0.4); x = 280 + i * 455
            if u <= 0: continue
            put(img, butterfly(170 if i == 0 else 130, flap(t + i), ORANGE), x, 470 - 20 * (1 - u), alpha=u)
            text(img, a_, 40, x, 640, AMBER if i == 0 else CREAM, u=u, maxw=420); text(img, b_, 34, x, 700, LEAF, w="SemiBold", u=u)
            if i < 3: d = ImageDraw.Draw(img); d.line([(x + 120, 470), (x + 330, 470)], fill=DIM, width=4); d.polygon([(x + 330, 458), (x + 352, 470), (x + 330, 482)], fill=DIM)
        text(img, "THE SUMMER RELAY", 80, W / 2, 200, CREAM, u=ease(lt / 0.4))
    return img

# ---------------- 6. locusts ----------------
SWARM = [(rng.uniform(-0.1, 1.1), rng.uniform(0, 1), rng.uniform(0.6, 1.4), rng.uniform(0, 6.28)) for _ in range(260)]
def prairie(img, y=820):
    d = ImageDraw.Draw(img); d.rectangle([0, y, W, H], fill=(120, 110, 50))
    for k in range(240): x = k * 8; d.line([(x, y), (x + 4, y - 10 - 8 * math.sin(k))], fill=(150, 140, 70), width=2)
def b_locust(sc, lt, dur, t):
    img = bg(t); m = sc.get("mode"); d = ImageDraw.Draw(img)
    if m == "swarm":
        prairie(img); dens = ease(lt / 1.5)
        for i, (x0, y0, s, ph) in enumerate(SWARM):
            if i / len(SWARM) > dens: break
            x = ((x0 * W + t * 140 * s) % (W + 200)) - 100; y = 120 + y0 * 640 + 20 * math.sin(t * 2 + ph)
            put(img, locust(int(30 + 30 * s), int(t * 12 + ph) % 2, (90, 76, 50)), x, y)
        for s in sc.get("lines", []): pill(img, s, 46, W / 2, 900, u=ease((lt - 0.3) / 0.4))
    elif m == "dims":
        x0, y0, Wd, Hd = 160, 480, 1600, 100; p = eout((lt - 0.2) / 1.6)
        d.rectangle([x0, y0, x0 + Wd * p, y0 + Hd], fill=(70, 62, 44)); d.rectangle([x0, y0, x0 + Wd * p, y0 + Hd], outline=AMBER, width=4)
        r = random.Random(1)
        for k in range(int(220 * p)): x = x0 + r.uniform(0, Wd * p); y = y0 + r.uniform(6, Hd - 6); d.ellipse([x - 3, y - 2, x + 3, y + 2], fill=(30, 24, 16))
        text(img, "1,800 MILES LONG", 70, W / 2, 400, AMBER, glow=p > 0.97, u=ease((lt - 0.3) / 0.4)); text(img, "110 MILES WIDE", 60, W / 2, 680, CREAM, u=ease((lt - 1.4) / 0.4))
    elif m == "area":
        s_sw, s_ca = 560, 560 * math.sqrt(163_000 / 198_000); p = back((lt - 0.2) / 0.5); q = back((lt - 0.9) / 0.5)
        for (cx, sz, col, lab, u) in ((620, s_sw, (110, 96, 60), "THE SWARM", p), (1320, s_ca, (60, 100, 150), "CALIFORNIA", q)):
            if u <= 0: continue
            ss = sz * min(1.05, u); d.rectangle([cx - ss / 2, 560 - ss / 2, cx + ss / 2, 560 + ss / 2], fill=col, outline=CREAM, width=4)
            text(img, lab, 54, cx, 560 + sz / 2 + 60, CREAM, u=min(1, u))
        pill(img, "≈ 198,000 SQUARE MILES", 48, W / 2, 150, u=ease((lt - 0.3) / 0.4))
        text(img, "(areas to scale)", 34, W / 2, 225, DIM, w="SemiBold", u=ease((lt - 1.4) / 0.4))
    else:  # farm
        d.rectangle([0, 560, W, H], fill=(84, 60, 40)); d.rectangle([0, 530, W, 560], fill=(80, 130, 60))
        river = [(x, 600 + 40 * math.sin(x / 260)) for x in range(0, W + 20, 20)]
        p = eout((lt - 0.3) / 1.8); r = random.Random(4)
        for k in range(40):
            ex, ey = r.uniform(60, W - 60), r.uniform(680, 960); gone = ex < p * W
            d.ellipse([ex - 18, ey - 9, ex + 18, ey + 9], fill=(150, 110, 60) if not gone else (84, 60, 40))
        for k in range(30):
            y = 650 + k * 14
            if p > 0: d.line([(0, y), (p * W, y)], fill=(70, 50, 34), width=5)
        d.line(river, fill=(70, 130, 190), width=26)
        text(img, "RIVER VALLEYS = EGG BEDS", 64, W / 2, 230, CREAM, u=ease(lt / 0.4)); pill(img, "PLOWED UP BY SETTLERS", 44, W / 2, 360, fill=RED, ink=CREAM, u=ease((lt - 1.2) / 0.4))
    return img

# ---------------- 7. megacolony ----------------
def b_mega(sc, lt, dur, t):
    img = bg(t); m = sc.get("mode"); d = ImageDraw.Draw(img)
    if m == "ship":
        for y in range(700, H, 4): d.rectangle([0, y, W, y + 4], fill=mix((30, 80, 120), (10, 30, 50), (y - 700) / 380))
        x = 300 + 1000 * eout(lt / max(2, dur)); bob = 6 * math.sin(t * 2)
        d.polygon([(x - 300, 640 + bob), (x + 300, 640 + bob), (x + 240, 730 + bob), (x - 260, 730 + bob)], fill=(60, 64, 76))
        for k in range(5): d.rectangle([x - 240 + k * 90, 570 + bob, x - 170 + k * 90, 640 + bob], fill=[(200, 90, 60), (70, 130, 190), (210, 170, 60)][k % 3])
        for k in range(6): put(img, ant(40, int(t * 12) + k), x - 220 + k * 80, 556 + bob)
        for k in range(30): wx = (k * 70 + t * 60) % W; d.arc([wx - 30, 740, wx + 30, 770], 200, 340, fill=(120, 170, 210), width=3)
        text(img, "SOUTH AMERICA → THE WORLD", 74, W / 2, 230, CREAM, u=ease(lt / 0.4)); pill(img, "HITCHHIKING WITH PEOPLE", 42, W / 2, 340, u=ease((lt - 1.0) / 0.4))
    elif m == "coast":
        for j, (lab, km, y, at) in enumerate((("EUROPE", 6000, 380, 0.2), ("CALIFORNIA", 900, 680, 2.6))):
            p = eout((lt - at) / 1.6); w_ = 1180 * km / 6000 * p
            if lt < at: continue
            text(img, lab, 50, 210, y - 80, CREAM, anchor="lm", u=ease((lt - at) / 0.3))
            d.rounded_rectangle([210, y - 30, 210 + max(60, w_), y + 30], 30, fill=AMBER if j == 0 else LEAF)
            text(img, f"~{int(km * p):,} km", 54, 210 + max(60, w_) + 30, y, CREAM, anchor="lm")
            put(img, ant(64, int(t * 12)), 210 + max(60, w_) - 34, y)
    elif m == "fight":
        j = 8 * math.sin(t * 30)
        put(img, ant(380, int(t * 16)), 640 + j, 540); put(img, ant(380, int(t * 16) + 1, (70, 66, 80), (130, 126, 144)).transpose(Image.FLIP_LEFT_RIGHT), 1280 - j, 540)
        put_stamp(img, "!!", W / 2, 300, lt, at=0.3, size=110); pill(img, "RIVAL COLONIES ATTACK", 46, W / 2, 860, fill=RED, ink=CREAM, u=ease((lt - 0.6) / 0.4))
    else:  # meet / friends
        p = eout(lt / 1.4) if m == "meet" else 1.0
        spots = [("EUROPE", (W / 2 - 520 + 260 * p, 470), 0), ("JAPAN", (W / 2 + 520 - 260 * p, 470), 1), ("CALIFORNIA", (W / 2, 900 - 230 * p), 2)]
        for (lab, (x, y), k) in spots:
            sp = ant(260, int(t * 12) + k)
            if k == 1: sp = sp.transpose(Image.FLIP_LEFT_RIGHT)
            put(img, sp, x, y, rot=90 if k == 2 else 0)
            text(img, lab, 40, x, y + (140 if k != 2 else 190), AMBER, w="Bold")
        if m == "friends":
            halo(img, W / 2, 470, 120, (255, 200, 90), 140)
            pill(img, "NO FIGHT. OLD FRIENDS.", 48, W / 2, 180, fill=LEAF, u=ease((lt - 0.3) / 0.4))
        else: text(img, "2009 TEST", 64, W / 2, 180, CREAM, u=ease(lt / 0.4))
    return img

# ---------------- 8. termites ----------------
MOUNDS = []
for gy in range(-4, 20):
    for gx in range(-4, 30): MOUNDS.append((gx * 84 + (gy % 2) * 42 + rng.uniform(-14, 14), gy * 72 + rng.uniform(-14, 14), rng.uniform(12, 17)))
SHRUBS = [(rng.uniform(-200, W + 200), rng.uniform(-200, H + 200), rng.uniform(4, 10)) for _ in range(500)]
TERR = mkbg((96, 98, 58), (40, 34, 16), 9)
def b_termite(sc, lt, dur, t):
    m = sc.get("mode")
    if m == "aerial":
        img = TERR.copy(); d = ImageDraw.Draw(img); z = 1.6 - 0.6 * eout(lt / max(2, dur))
        for (x, y, r) in SHRUBS:
            X, Y = W / 2 + (x - W / 2) * z, H / 2 + (y - H / 2) * z; R_ = r * z
            if -20 < X < W + 20 and -20 < Y < H + 20: d.ellipse([X - R_, Y - R_, X + R_, Y + R_], fill=(62, 86, 44))
        for (x, y, r) in MOUNDS:
            X, Y = W / 2 + (x - W / 2) * z, H / 2 + (y - H / 2) * z; R = r * z
            if -40 < X < W + 40 and -40 < Y < H + 40:
                d.ellipse([X - R + 5, Y - R + 6, X + R + 5, Y + R + 6], fill=(60, 60, 34)); d.ellipse([X - R, Y - R, X + R, Y + R], fill=(176, 160, 110))
                d.ellipse([X - R * 0.5, Y - R * 0.6, X + R * 0.2, Y - R * 0.1], fill=(196, 182, 132))
        pill(img, "NORTHEAST BRAZIL · SATELLITE VIEW", 42, W / 2, 150, fill=(20, 30, 20), ink=CREAM)
        return img
    img = bg(t); d = ImageDraw.Draw(img)
    if m == "side":
        G = 740; d.rectangle([0, G, W, H], fill=(84, 60, 40)); d.rectangle([0, G - 8, W, G + 2], fill=(90, 120, 60))
        p = eout((lt - 0.2) / 1.0); cx, w_, h_ = 900, 900, 250 * 1.0
        d.chord([cx - w_ / 2, G - 2 * h_ * p, cx + w_ / 2, G + 2 * h_ * p], 180, 360, fill=(170, 130, 80))
        if p > 0.15: d.chord([cx - w_ / 2 + 60, G - 2 * h_ * p + 50, cx + w_ / 2 - 200, G + 2 * h_ * p], 200, 300, fill=(190, 150, 96))
        q = ease((lt - 1.0) / 0.4)
        if q > 0:
            d.line([(cx - w_ / 2, 790), (cx + w_ / 2, 790)], fill=CREAM, width=4); text(img, "9 m ACROSS", 52, cx, 850, CREAM, u=q)
            d.line([(cx + w_ / 2 + 80, G), (cx + w_ / 2 + 80, G - h_)], fill=AMBER, width=4); text(img, "2.5 m TALL", 52, cx + w_ / 2 + 110, G - h_ / 2, AMBER, anchor="lm", u=q)
    elif m == "tunnels":
        d.rectangle([0, 520, W, H], fill=(84, 60, 40)); d.rectangle([0, 512, W, 522], fill=(90, 120, 60))
        for cx in (400, 960, 1520): d.chord([cx - 200, 420, cx + 200, 620], 180, 360, fill=(170, 130, 80))
        r = random.Random(8); p = eout(lt / max(1.5, dur - 0.5)); segs = []
        for root in (400, 960, 1520):
            stack = [(root, 525, 90, 0)]
            while stack:
                x, y, a, g = stack.pop()
                if g > 6: continue
                L = r.uniform(60, 110); nx, ny = x + L * math.cos(math.radians(a)), y + L * math.sin(math.radians(a)) * 0.8
                if ny > H - 20: ny = H - 20
                segs.append((x, y, nx, ny, g)); stack += [(nx, ny, a + r.uniform(-60, 60), g + 1) for _ in range(2 if g < 3 else 1)]
        for (x, y, nx, ny, g) in segs:
            if g / 7 < p: d.line([(x, y), (nx, ny)], fill=(40, 26, 16), width=max(3, 12 - g))
        for k in range(10):
            ph = (t * 0.5 + k / 10) % 1; x = [400, 960, 1520][k % 3] + (k - 5) * 8
            d.ellipse([x - 7, 900 - 400 * ph - 7, x + 7, 900 - 400 * ph + 7], fill=(190, 150, 96))
        text(img, "NOT NESTS: DUG-OUT SOIL", 70, W / 2, 230, CREAM, u=ease(lt / 0.4))
    else:  # pyramids
        n = int(4000 * eout((lt - 0.2) / max(1.5, dur - 1.2))); cols, sz = 125, 12.8; x0, y0 = W / 2 - cols * sz / 2, 360
        for i in range(n):
            x = x0 + (i % cols) * sz; y = y0 + (i // cols) * sz
            d.polygon([(x, y + sz - 3), (x + sz / 2 - 1, y + 2), (x + sz - 2, y + sz - 3)], fill=AMBER)
        text(img, f"{n:,}", 120, W / 2, 150, AMBER, glow=n >= 4000); text(img, "GREAT PYRAMIDS' WORTH OF SOIL  ·  > 10 km³", 44, W / 2, 250, CREAM, w="Bold")
    return img

# ---------------- 9. gears ----------------
def b_gears(sc, lt, dur, t):
    img = bg(t); m = sc.get("mode")
    if m == "hook":
        halo(img, 1420, 520, 360, (120, 80, 20), 110)
        gear_pair(img, 1420, 520, 200, 11, t)
        for i, s in enumerate(sc["lines"]): text(img, s, 120, 520, 360 + i * 150, AMBER if i == 1 else CREAM, glow=i == 1, u=1.0 if i == 0 else ease((lt - 0.3) / 0.4), maxw=820)
        put(img, hopper(230), 520, 720)
        return img
    if m == "insect":
        d = ImageDraw.Draw(img); d.polygon([(200, 860), (900, 700), (1700, 760), (1800, 900), (300, 960)], fill=(50, 110, 50)); d.line([(300, 900), (1700, 800)], fill=(80, 150, 70), width=6)
        put(img, hopper(520), 960, 600 - 8 * abs(math.sin(t * 1.5)))
        pill(img, "ISSUS · A YOUNG PLANTHOPPER", 44, W / 2, 150, u=ease((lt - 0.3) / 0.4))
        return img
    if m == "zoom":
        put(img, hopper(360), 470, 560); d = ImageDraw.Draw(img); u = ease((lt - 0.4) / 0.6)
        d.line([(470 - 20, 600), (1150, 300)], fill=mix(CREAM, BG, u), width=3); d.line([(470 - 20, 620), (1150, 820)], fill=mix(CREAM, BG, u), width=3)
        d.ellipse([1080, 220, 1720, 860], fill=(16, 30, 20), outline=mix(CREAM, BG, u), width=8)
        if u > 0: gear_pair(img, 1400, 540, 120, 11, t, u=u)
        pill(img, "UNIVERSITY OF CAMBRIDGE · 2013", 40, W / 2, 120, u=ease((lt - 0.2) / 0.4))
        return img
    if m == "spin":
        halo(img, W / 2, 500, 360, (120, 80, 20), 100); gear_pair(img, W / 2, 500, 210, 11, t, speed=1.4)
        for s in sc.get("lines", []): pill(img, s, 48, W / 2, 860, u=ease((lt - 0.4) / 0.4))
        return img
    # vanish
    a = 1 - ease((lt - 1.4) / 1.2); gear_pair(img, W / 2, 470, 190, 11, t, u=max(0.0, a))
    if a < 0.6: put(img, hopper(300), W / 2, 470, alpha=1 - a)
    pill(img, "TAKE-OFF ≈ 4 m/s", 44, W / 2, 140, fill=LEAF, u=ease(lt / 0.4))
    for s in sc.get("lines", []): text(img, s, 84, W / 2, 820, AMBER, glow=True, u=ease((lt - 1.8) / 0.4))
    return img

# ---------------- 10. metamorphosis ----------------
def ymaze(img, lt, who, pct=None, dur=4.0):
    d = ImageDraw.Draw(img); cx, base = 760, 930
    for (ax, col) in ((-1, (120, 70, 150)), (1, (60, 100, 70))):
        d.line([(cx, 620), (cx + ax * 380, 230)], fill=(36, 54, 40), width=150); d.line([(cx, 620), (cx + ax * 380, 230)], fill=col, width=120)
    d.line([(cx, base), (cx, 600)], fill=(36, 54, 40), width=150); d.line([(cx, base), (cx, 600)], fill=(60, 100, 70), width=120)
    for k in range(8):
        ph = (lt * 0.4 + k / 8) % 1; x = cx - 380 + 80 + math.sin(k) * 40; y = 260 + ph * 140
        halo(img, x, y, 26, (180, 120, 220), int(140 * (1 - ph)))
    text(img, "THE SMELL + SHOCK", 40, cx - 380, 150, (210, 160, 240), w="Bold"); text(img, "FRESH AIR", 40, cx + 380, 150, LEAF, w="Bold")
    p = eout((lt - 0.4) / 1.6)
    if p < 0.5: x, y = cx, base - 40 - (base - 640) * p * 2
    else: q = (p - 0.5) * 2; x, y = cx + 300 * q, 640 - 330 * q
    if who == "cat": put(img, caterpillar(150, lt * 0.8), x, y, rot=90 if p < 0.5 else 50)
    else: put(img, moth(130, flap(lt, 5)), x, y)
    if pct:
        v = int(pct * eout((lt - 1.0) / 1.2)); text(img, f"{v}%", 220, 1460, 450, AMBER, glow=v >= pct)
        text(img, "OF ADULT MOTHS", 52, 1460, 620, CREAM); text(img, "STILL AVOIDED THE SMELL", 44, 1460, 690, LEAF, w="Bold")
    else:
        text(img, "LEARNED:", 60, 1460, 420, CREAM, u=ease((lt - 1.0) / 0.4)); text(img, "AVOID THAT SMELL", 64, 1460, 510, AMBER, glow=True, u=ease((lt - 1.4) / 0.4))
def b_meta(sc, lt, dur, t):
    img = bg(t); m = sc.get("mode")
    if m == "tease":
        put(img, caterpillar(380, t * 0.6), 470, 640); put(img, moth(420, flap(t, 3)), 1450, 600)
        x = 700 + 520 * ((lt * 0.45) % 1); halo(img, x, 640, 50, (255, 210, 100), 220); d = ImageDraw.Draw(img); d.ellipse([x - 14, 626, x + 14, 654], fill=(255, 240, 190))
        for i, s in enumerate(sc["lines"]): text(img, s, 100, W / 2, 210 + i * 120, AMBER if i == 1 else CREAM, glow=i == 1, u=ease((lt - i * 0.4) / 0.4))
    elif m == "soup":
        halo(img, W / 2, 520, 240, (120, 80, 40), 110); put(img, pupa(420), W / 2, 520)
        d = ImageDraw.Draw(img); r = random.Random(2)
        for k in range(46):
            a = r.uniform(0, 6.28) + t * r.uniform(0.6, 1.4); rr = r.uniform(10, 90)
            x, y = W / 2 + rr * 0.55 * math.cos(a), 540 + rr * 1.5 * math.sin(a); s = r.uniform(4, 9)
            d.ellipse([x - s, y - s, x + s, y + s], fill=[(140, 200, 90), (230, 180, 80), (190, 140, 70)][k % 3])
        pill(img, "BROKEN DOWN · REBUILT", 46, W / 2, 900, u=ease((lt - 0.6) / 0.4))
    elif m == "cat":
        d = ImageDraw.Draw(img); d.polygon([(200, 760), (1000, 640), (1760, 700), (1700, 860), (300, 880)], fill=(50, 110, 50))
        put(img, caterpillar(620, t * 0.7), 900 + 40 * math.sin(t * 0.5), 620)
        pill(img, "TOBACCO HORNWORM", 46, W / 2, 900, fill=LEAF, u=ease((lt - 0.5) / 0.4))
        for s in sc.get("lines", []): text(img, s, 50, W / 2, 180, CREAM, w="Bold", u=ease(lt / 0.4))
    elif m == "maze":
        ymaze(img, lt, sc.get("who", "cat"), sc.get("pct"), dur)
    elif m == "change":
        d = ImageDraw.Draw(img)
        for i, (fn, x) in enumerate(((lambda: caterpillar(320, t * 0.7), 380), (lambda: pupa(240), W / 2), (lambda: moth(340, flap(t, 4)), 1540))):
            u = ease((lt - 0.2 - i * 0.8) / 0.4)
            if u > 0: put(img, fn(), x, 520, alpha=u)
            if i < 2 and u > 0.5: d = ImageDraw.Draw(img); d.line([(x + 210, 520), (x + 360, 520)], fill=DIM, width=5); d.polygon([(x + 360, 506), (x + 384, 520), (x + 360, 534)], fill=DIM)
        for i, s in enumerate(("CATERPILLAR", "PUPA", "MOTH")): text(img, s, 46, [380, W / 2, 1540][i], 760, AMBER if i == 2 else CREAM, u=ease((lt - 0.4 - i * 0.8) / 0.4))
    else:  # reveal
        put(img, moth(700, flap(t, 2)), W / 2, 420)
        halo(img, W / 2, 330, 60, (255, 210, 100), 230); d = ImageDraw.Draw(img); d.ellipse([W / 2 - 12, 318, W / 2 + 12, 342], fill=(255, 245, 200))
        for i, s in enumerate(sc["lines"]): text(img, s, 96, W / 2, 760 + i * 110, AMBER if i == 1 else CREAM, glow=i == 1, u=ease((lt - 0.4 - i * 0.4) / 0.4))
    return img

BEATS = dict(cold=b_cold, chapter=b_chapter, text=b_text, counter=b_counter, stamp=b_stamp, recap=b_recap, outro=b_outro,
             midge=b_midge, mayfly=b_mayfly, ants=b_ants, scale=b_scale, cicada=b_cicada, primes=b_primes, monarch=b_monarch,
             locust=b_locust, mega=b_mega, termite=b_termite, gears=b_gears, meta=b_meta)

# ---------------- narration & score (warm pads + soft marimba-like plucks in G major) ----------------
voice, words, total = narrate(spec, lead=0.08, default_gap=0.42, tail=1.5)
n = len(voice); tt = np.arange(n) / SR; music = np.zeros(n, np.float32)
pads = [[98.0, 146.83, 196.0, 246.94], [87.31, 130.81, 174.61, 220.0], [82.41, 123.47, 164.81, 196.0], [73.42, 110.0, 146.83, 185.0]]
seg = 6.0
for i in range(int(total / seg) + 1):
    a, b = int(i * seg * SR), min(int((i + 1.4) * seg * SR), n)
    if a >= n: break
    lt = tt[a:b] - i * seg; env = np.clip(lt / 2.5, 0, 1) * np.clip((seg * 1.4 - lt) / 2.5, 0, 1)
    for f in pads[i % 4]: music[a:b] += (np.sin(2 * np.pi * f * lt) + 0.3 * np.sin(2 * np.pi * f * 1.003 * lt)) * env * 0.024
scale = [392.0, 440.0, 493.88, 587.33, 659.25, 783.99, 880.0]
rr = random.Random(5); idx = 3
for k in range(int(total / 0.5)):
    if rr.random() < 0.45: continue
    idx = max(0, min(6, idx + rr.choice((-2, -1, 1, 2)))); place(music, k * 0.5, tone(scale[idx], 0.8, decay=7, harm=(1, 4)), 0.010)
hook_hit(music, 0.35)
for ln in spec["lines"]:
    if ln["scene"]["type"] == "chapter": place(music, ln["_s"], tone(55, 1.4, decay=2.6, harm=(1, 2)), 0.25); whoosh(music, ln["_s"], 0.16)
    if ln["scene"]["type"] == "stamp": place(music, ln["_s"] + 0.9, tone(70, 0.4, decay=14, harm=(1, 2, 3)), 0.35)
for ln in spec["lines"][1:]: whoosh(music, ln["_s"], 0.05)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.35)

cur_ch = 0
for ln in spec["lines"]:
    if ln["scene"]["type"] == "chapter": cur_ch = ln["scene"]["ch"]
    ln["_ch"] = cur_ch
NCH = max(ln["_ch"] for ln in spec["lines"])
def _ts(x): x = int(x); return f"{x // 60}:{x % 60:02d}"
def _tc(s): return " ".join(w if any(c.isdigit() for c in w) else w.capitalize() for w in s.split())
_chap = ["0:00 Intro"] + [f"{_ts(ln['_s'])} {ln['scene']['ch']}. {_tc(ln['scene']['title'])}" for ln in spec["lines"] if ln["scene"]["type"] == "chapter"]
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
    d.rounded_rectangle([x - 28, y - 14, x + tw + 28, y + size + 18], 24, fill=(6, 12, 8))
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2] + 0.05
        d.text((x, y), w, font=f, fill=AMBER if on else CREAM); x += d.textlength(w + " ", font=f)

def frame(t):
    ln = core.active_line(spec, t, lead=0.05) or spec["lines"][0]
    lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]; sc = ln["scene"]
    if t < 0.05: lt = 1.5                                                                       # frame 0 = full hook
    img = BEATS[sc["type"]](sc, lt, dur, t)
    d = ImageDraw.Draw(img)
    if ln["_ch"]: d.text((W - 60, 50), f"{ln['_ch']:02d} / {NCH:02d}", font=F(34, "Bold"), fill=AMBER, anchor="ra")
    d.rounded_rectangle([44, 40, 330, 92], 24, fill=(6, 12, 8)); d.text((62, 48), "SOUNDS FAKE  ?!", font=F(30, "Black"), fill=CREAM)
    caption(img, t)
    d.rectangle([0, H - 6, int(W * t / total), H], fill=AMBER)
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
