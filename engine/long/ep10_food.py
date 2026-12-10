"""LONG-FORM (16:9, 1920x1080) — 'Sounds Fake: Deep Dive' ep10: FOOD FACTS.
Look: "bistro chalkboard" — dark slate-green board with chalk smudges and drifting chalk dust, chalk-white line drawings
with soft pastel fills (tomato red, mustard, basil green, rhubarb pink), handwritten chalk notes, numbers on a plate.
Beats: microwave grape plasma, rhubarb shed (dark / growing / candlelight), crocus + saffron flower field, chili with
mouse & bird, vanilla orchid + tool, almond blossom, bee truck, beehives, bee swarm, avocado + ghost giant sloth,
cacao pod, Aztec price menu, counterfeit bean, desert cemetery, ancient cheese + DNA, fireplace crumbs, flatbread,
years-ago timeline, Rhubarb Triangle map.
Based on engine/long/ep08_accidents.py.
Usage: python3 engine/long/ep10_food.py spec.json out.mp4 [t1,t2,... preview]
"""
import json, math, os, random, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import core

# guard: never let an animated shape pass an inverted box to PIL (happens at the very first frame of a beat)
def _safe(fn):
    def g(self, xy, *a, **k):
        try:
            if len(xy) == 4 and not isinstance(xy[0], (tuple, list)):
                x0, y0, x1, y1 = xy; xy = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
            elif len(xy) == 2 and isinstance(xy[0], (tuple, list)):
                (x0, y0), (x1, y1) = xy; xy = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
        except Exception: pass
        return fn(self, xy, *a, **k)
    return g
for _n in ("ellipse", "rectangle", "rounded_rectangle", "pieslice", "chord", "arc"):
    setattr(ImageDraw.ImageDraw, _n, _safe(getattr(ImageDraw.ImageDraw, _n)))
from core import narrate, write_audio, caption_groups, group_at, ease, eout, back, tone, place, hook_hit, whoosh, SR

W, H, FPS = 1920, 1080, 30
spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]
rng = np.random.default_rng(10); random.seed(10)
FD = os.environ.get("FONT_DIR", "/usr/share/fonts/opentype/inter/").rstrip("/") + "/"
HERE = os.path.dirname(os.path.abspath(__file__))
HAND = os.path.join(os.path.dirname(HERE), "fonts", "Kalam-Bold.ttf")
_fc = {}
def F(s, w="Black"):
    k = (int(s), w)
    if k not in _fc: _fc[k] = ImageFont.truetype(HAND if w == "Hand" else f"{FD}InterDisplay-{w}.otf", int(s))
    return _fc[k]
AMBER, CYAN, WHITE, DIM, RED, GREEN = (255, 200, 86), (255, 160, 196), (240, 238, 226), (140, 160, 150), (255, 108, 88), (150, 224, 140)
LINE = (236, 232, 218); INKD = (14, 24, 21); PURPLE = (176, 120, 230)
COL = dict(gold=AMBER, cyan=CYAN, white=WHITE, dim=(170, 186, 176), red=RED, green=GREEN, pink=CYAN)
def lerpc(a, b, u): return tuple(int(a[i] + (b[i] - a[i]) * u) for i in range(3))

# ---------------- background: chalkboard + smudges + drifting chalk dust ----------------
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
vig = np.exp(-(((xx - W / 2) / (W * 0.62)) ** 2 + ((yy - H * 0.45) / (H * 0.72)) ** 2))
BG = np.zeros((H, W, 3), np.float32) + np.array([16, 26, 23], np.float32) + vig[..., None] * np.array([16, 26, 22], np.float32)
def _noise(scale, seed):
    r_ = np.random.default_rng(seed).random((H // scale + 1, W // scale + 1)).astype(np.float32)
    return np.asarray(Image.fromarray((r_ * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)).astype(np.float32) / 255
BG += (_noise(90, 3)[..., None] - 0.5) * 22          # big chalk-eraser smudges
BG += (_noise(3, 4)[..., None] - 0.5) * 9            # fine board grain
sm = Image.new("L", (W, H), 0); _s = ImageDraw.Draw(sm)
for k in range(7):                                    # faint erased arcs
    cx_, cy_, r_ = rng.uniform(0, W), rng.uniform(0, H), rng.uniform(200, 500)
    _s.arc([cx_ - r_, cy_ - r_ * 0.6, cx_ + r_, cy_ + r_ * 0.6], rng.uniform(0, 360), rng.uniform(0, 360) + 120, fill=26, width=int(rng.uniform(40, 90)))
BG += np.asarray(sm.filter(ImageFilter.GaussianBlur(30))).astype(np.float32)[..., None] * 0.5
BG_IMG = Image.fromarray(np.clip(BG, 0, 255).astype(np.uint8))
DUST = [(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(1.2, 3.2), rng.uniform(0, 6.3), rng.uniform(4, 14)) for _ in range(90)]
DOODLES = [(rng.uniform(80, W - 80), rng.uniform(80, H - 80), int(rng.integers(0, 4)), rng.uniform(0, 6.3)) for _ in range(9)]
def space(t, grid=True):
    img = BG_IMG.copy(); d = ImageDraw.Draw(img)
    if grid:
        for (x, y, kind, ph) in DOODLES:   # very faint chalk doodles (leaf, dot cluster, star, swirl)
            px = (x + t * 3) % W; c = (40, 56, 50)
            if kind == 0: d.ellipse([px - 26, y - 12, px + 26, y + 12], outline=c, width=2); d.line([(px - 26, y), (px + 26, y)], fill=c, width=2)
            elif kind == 1:
                for j in range(5): d.ellipse([px + 14 * math.cos(j * 1.3) - 3, y + 14 * math.sin(j * 1.3) - 3, px + 14 * math.cos(j * 1.3) + 3, y + 14 * math.sin(j * 1.3) + 3], fill=c)
            elif kind == 2:
                for j in range(4): a = j * math.pi / 4 + ph; d.line([(px - 18 * math.cos(a), y - 18 * math.sin(a)), (px + 18 * math.cos(a), y + 18 * math.sin(a))], fill=c, width=2)
            else: d.arc([px - 22, y - 22, px + 22, y + 22], 0, 280, fill=c, width=2)
    for (x, y, r, ph, sp) in DUST:
        px = (x + math.sin(t * 0.3 + ph) * 30) % W; py = (y - t * sp) % H; a = int(40 + 30 * math.sin(t * 0.8 + ph))
        d.ellipse([px - r, py - r, px + r, py + r], fill=(30 + a, 40 + a, 36 + a))
    return img

def bloom(img, k=0.5):
    a = np.asarray(img).astype(np.float32)
    s = Image.fromarray(np.clip((a - 150) * 1.5, 0, 255).astype(np.uint8)).resize((W // 4, H // 4), Image.BILINEAR)
    b = np.asarray(s.filter(ImageFilter.GaussianBlur(8)).resize((W, H), Image.BILINEAR)).astype(np.float32)
    return Image.fromarray(np.clip(a + b * k, 0, 255).astype(np.uint8))

def halo(img, cx, cy, r, col, strength=160):
    g = Image.new("L", (W, H), 0); ImageDraw.Draw(g).ellipse([cx - r, cy - r, cx + r, cy + r], fill=int(strength))
    img.paste(Image.new("RGB", (W, H), col), (0, 0), g.filter(ImageFilter.GaussianBlur(r * 0.5)))

def halo_rgba(c, cx, cy, r, col, strength=120):
    g = Image.new("L", c.size, 0); ImageDraw.Draw(g).ellipse([cx - r, cy - r, cx + r, cy + r], fill=int(strength))
    layer = Image.new("RGBA", c.size, col + (0,)); layer.putalpha(g.filter(ImageFilter.GaussianBlur(r * 0.5)))
    c.alpha_composite(layer)

def paste(img, spr, cx, cy): img.paste(spr, (int(cx - spr.width / 2), int(cy - spr.height / 2)), spr)

# ---------------- type ----------------
def text(img, s, size, x, y, col=WHITE, w="Black", anchor="mm", u=1.0, maxw=W - 200, shadow=True):
    if u <= 0: return
    d = ImageDraw.Draw(img)
    while d.textlength(s, font=F(size, w)) > maxw and size > 24: size -= 4
    f = F(size, w); y = y + (1 - u) * 26
    col = tuple(int(c * u + 20 * (1 - u)) for c in col)
    if shadow: d.text((x + 3, y + 4), s, font=f, fill=(6, 12, 10), anchor=anchor)
    d.text((x, y), s, font=f, fill=col, anchor=anchor)

def pill(img, s, size, x, y, fill=AMBER, ink=INKD, u=1.0, w="Bold"):
    if u <= 0: return
    d = ImageDraw.Draw(img); f = F(size, w); tw = d.textlength(s, font=f); y = y + (1 - u) * 16
    d.rounded_rectangle([x - tw / 2 - 26, y - size * 0.72, x + tw / 2 + 26, y + size * 0.72], int(size * 0.72), fill=fill)
    d.text((x, y), s, font=f, fill=ink, anchor="mm")

def note(img, s, x, y, u, col=AMBER):
    """Handwritten chalk note with an underline that draws on."""
    if u <= 0: return
    d = ImageDraw.Draw(img); c = tuple(int(v * u + 20 * (1 - u)) for v in col)
    if s.startswith("→ "):
        s = s[2:]; d.line([(x, y + 4), (x + 34, y + 4)], fill=c, width=5); d.polygon([(x + 44, y + 4), (x + 28, y - 8), (x + 28, y + 16)], fill=c); x += 62
    f = F(54, "Hand"); tw = d.textlength(s, font=f)
    while tw > 760: f = F(f.size - 4, "Hand"); tw = d.textlength(s, font=f)
    d.text((x, y), s, font=f, fill=c, anchor="lm")
    d.line([(x, y + 36), (x + tw * eout(u), y + 36)], fill=c, width=4)

def fmtnum(v, kind):
    if kind == "int": return f"{int(round(v)):,}"
    return str(v)

def star(d, x, y, s, col):
    d.polygon([(x, y - s), (x + s * 0.3, y - s * 0.3), (x + s, y), (x + s * 0.3, y + s * 0.3), (x, y + s), (x - s * 0.3, y + s * 0.3), (x - s, y), (x - s * 0.3, y - s * 0.3)], fill=col)

# ---------------- reusable little drawings ----------------
def bee(d, x, y, s=1.0, t=0.0):
    fl = abs(math.sin(t * 40)) * 0.6 + 0.4
    d.ellipse([x - 18 * s, y - 26 * s * fl, x + 2 * s, y - 4 * s], fill=(230, 240, 255, 190)); d.ellipse([x - 4 * s, y - 28 * s * fl, x + 16 * s, y - 4 * s], fill=(230, 240, 255, 170))
    d.ellipse([x - 22 * s, y - 13 * s, x + 22 * s, y + 13 * s], fill=(255, 205, 60, 255))
    for k in (-8, 4): d.rectangle([x + k * s, y - 12 * s, x + (k + 6) * s, y + 12 * s], fill=(30, 26, 20, 255))
    d.ellipse([x + 14 * s, y - 9 * s, x + 30 * s, y + 7 * s], fill=(30, 26, 20, 255))

def bird(d, x, y, s, col=(196, 150, 104, 255), flip=False, flap=0.0, peck=0.0):
    k = -1 if flip else 1; hy = y - 34 * s + peck * 26 * s
    d.ellipse([x - 44 * s, y - 26 * s, x + 44 * s, y + 26 * s], fill=col)
    d.polygon([(x - k * 36 * s, y - 4 * s), (x - k * 84 * s, y - 24 * s), (x - k * 80 * s, y + 4 * s)], fill=col)
    d.ellipse([x + k * 30 * s - 22 * s, hy - 20 * s, x + k * 30 * s + 22 * s, hy + 20 * s], fill=col)
    d.polygon([(x + k * 48 * s, hy - 6 * s), (x + k * 72 * s, hy + 2 * s), (x + k * 48 * s, hy + 8 * s)], fill=AMBER + (255,))
    d.polygon([(x - k * 10 * s, y - 8 * s), (x - k * 46 * s, y - 14 * s - 50 * s * flap), (x + k * 16 * s, y - 6 * s)], fill=(150, 108, 74, 255))
    d.ellipse([x + k * 34 * s - 5 * s, hy - 8 * s, x + k * 34 * s + 5 * s, hy + 2 * s], fill=(20, 20, 24, 255))
    for j in (-10, 10): d.line([(x + j * s, y + 22 * s), (x + j * s, y + 46 * s)], fill=(220, 170, 90, 255), width=max(2, int(5 * s)))

def mouse(d, x, y, s, flip=False, col=(170, 170, 176, 255)):
    k = -1 if flip else 1
    d.line([(x - k * 60 * s, y + 10 * s), (x - k * 110 * s, y - 10 * s), (x - k * 140 * s, y + 20 * s)], fill=(220, 160, 170, 255), width=int(6 * s), joint="curve")
    d.ellipse([x - 66 * s, y - 34 * s, x + 50 * s, y + 34 * s], fill=col)
    d.ellipse([x + k * 30 * s - 32 * s, y - 34 * s, x + k * 30 * s + 32 * s, y + 18 * s], fill=col)
    d.ellipse([x + k * 20 * s - 22 * s, y - 70 * s, x + k * 20 * s + 14 * s, y - 32 * s], fill=col); d.ellipse([x + k * 20 * s - 14 * s, y - 62 * s, x + k * 20 * s + 6 * s, y - 40 * s], fill=(240, 170, 180, 255))
    d.ellipse([x + k * 58 * s - 6 * s, y - 2 * s, x + k * 58 * s + 6 * s, y + 10 * s], fill=(240, 140, 150, 255))
    d.ellipse([x + k * 38 * s - 5 * s, y - 16 * s, x + k * 38 * s + 5 * s, y - 6 * s], fill=(20, 20, 24, 255))

def chili(d, cx, cy, s=1.0, rot=0.0):
    pts = []
    for i in range(34):
        u = i / 33; x = cx + (-150 + 300 * u) * s; y = cy + (60 * math.sin(u * 2.6 - 0.4)) * s; r = (44 * (1 - u) ** 0.7 + 4) * s
        d.ellipse([x - r, y - r, x + r, y + r], fill=(226, 52, 40, 255))
        if 0.08 < u < 0.7: d.ellipse([x - r * 0.5, y - r * 0.9, x + r * 0.2, y - r * 0.55], fill=(255, 140, 120, 255))
    d.rounded_rectangle([cx - 200 * s, cy - 30 * s, cx - 150 * s, cy + 10 * s], int(12 * s), fill=(90, 170, 70, 255))
    d.line([(cx - 190 * s, cy - 14 * s), (cx - 230 * s, cy - 60 * s)], fill=(90, 170, 70, 255), width=int(12 * s))

def sprout(d, x, y, s, u=1.0):
    if u <= 0: return
    h = 70 * s * u; d.line([(x, y), (x, y - h)], fill=(130, 210, 110, 255), width=int(6 * s))
    d.ellipse([x - 34 * s * u, y - h - 14 * s * u, x, y - h + 6 * s * u], fill=(130, 210, 110, 255)); d.ellipse([x, y - h - 18 * s * u, x + 34 * s * u, y - h + 2 * s * u], fill=(150, 225, 125, 255))

def grape(d, x, y, r, col=(150, 200, 90), cut=False, glow=0.0):
    d.ellipse([x - r, y - r, x + r, y + r], fill=col + (255,), outline=LINE + (255,), width=4)
    d.ellipse([x - r * 0.75, y - r * 0.8, x + r * 0.55, y + r * 0.6], fill=lerpc(col, (255, 255, 255), 0.18) + (255,))
    d.arc([x - r * 0.6, y - r * 0.7, x + r * 0.1, y - r * 0.05], 190, 260, fill=(255, 255, 255, 230), width=max(3, int(r * 0.08)))

def crocus(d, x, y, s, threads=1.0, lift=0.0):
    d.line([(x, y + 40 * s), (x, y + 150 * s)], fill=(110, 190, 90, 255), width=int(10 * s))
    d.polygon([(x, y + 150 * s), (x - 40 * s, y + 60 * s), (x - 6 * s, y + 120 * s)], fill=(110, 190, 90, 255))
    for k in range(6):
        a = math.radians(-90 + (k - 2.5) * 24); px, py = x + 70 * s * math.cos(a), y + 70 * s * math.sin(a) + 30 * s
        pts = [(x + 12 * s * math.cos(a + 1.6), y + 30 * s), (px + 40 * s * math.cos(a + 1.3), py + 30 * s * math.sin(a + 1.3)), (x + 100 * s * math.cos(a), y + 100 * s * math.sin(a) + 30 * s), (px + 40 * s * math.cos(a - 1.3), py + 30 * s * math.sin(a - 1.3)), (x + 12 * s * math.cos(a - 1.6), y + 30 * s)]
        d.polygon(pts, fill=(168 - k * 4, 110, 226, 255) if k % 2 else (192, 140, 240, 255))
    for k in range(3):
        a = math.radians(-90 + (k - 1) * 22); ly = -lift * (40 + 14 * k) * s
        if threads > 0: d.line([(x, y + 20 * s + ly), (x + 80 * s * math.cos(a), y + 20 * s + 80 * s * math.sin(a) + ly)], fill=(236, 50, 36, 255), width=int(8 * s))

def blossom(d, x, y, s):
    for k in range(5):
        a = k * 2 * math.pi / 5 - math.pi / 2; d.ellipse([x + 16 * s * math.cos(a) - 13 * s, y + 16 * s * math.sin(a) - 13 * s, x + 16 * s * math.cos(a) + 13 * s, y + 16 * s * math.sin(a) + 13 * s], fill=(255, 226, 236, 255))
    d.ellipse([x - 7 * s, y - 7 * s, x + 7 * s, y + 7 * s], fill=(236, 110, 140, 255))

def hivebox(d, x, y, w=200, h=70, n=3):
    for k in range(n):
        yy_ = y - k * h; d.rectangle([x - w / 2, yy_ - h, x + w / 2, yy_], fill=(220, 196, 140, 255) if k % 2 else (236, 214, 160, 255), outline=(110, 80, 40, 255), width=4)
        d.rectangle([x - w / 2 + 14, yy_ - h + 12, x - w / 2 + 40, yy_ - 12], fill=(200, 170, 110, 255))
    d.rectangle([x - w / 2 - 10, y - n * h - 16, x + w / 2 + 10, y - n * h], fill=(150, 150, 160, 255), outline=(80, 80, 90, 255), width=3)
    d.rectangle([x - 30, y - 12, x + 30, y - 2], fill=(40, 30, 20, 255))

def avocado(d, cx, cy, s):
    pts = lambda r: [(cx + r * 0.78 * math.sin(a) * (1 - 0.25 * math.cos(a)), cy - r * math.cos(a) * 1.0 + r * 0.08) for a in np.linspace(0, 2 * math.pi, 90)]
    d.polygon(pts(260 * s), fill=(40, 90, 40, 255)); d.polygon(pts(236 * s), fill=(200, 226, 120, 255)); d.polygon(pts(200 * s), fill=(226, 238, 150, 255))
    r = 92 * s; d.ellipse([cx - r, cy + 40 * s - r, cx + r, cy + 40 * s + r], fill=(136, 82, 44, 255)); d.ellipse([cx - r * 0.6, cy + 40 * s - r * 0.7, cx + r * 0.1, cy + 40 * s - r * 0.1], fill=(176, 112, 64, 255))

def sloth(d, x, base, s, col):
    """Upright giant ground sloth silhouette (simple, friendly, pear-shaped)."""
    d.ellipse([x - 150 * s, base - 260 * s, x + 150 * s, base], fill=col)                      # hips/belly
    d.ellipse([x - 110 * s, base - 430 * s, x + 110 * s, base - 170 * s], fill=col)           # chest
    d.ellipse([x - 40 * s, base - 500 * s, x + 70 * s, base - 400 * s], fill=col)             # head
    d.ellipse([x + 40 * s, base - 462 * s, x + 120 * s, base - 412 * s], fill=col)            # long snout
    d.ellipse([x - 20 * s, base - 506 * s, x + 6 * s, base - 476 * s], fill=col)              # ear
    for k in (-1, 1):
        d.line([(x + k * 90 * s, base - 380 * s), (x + k * 170 * s, base - 270 * s), (x + k * 190 * s, base - 200 * s)], fill=col, width=int(54 * s), joint="curve")
        for j in range(3): d.line([(x + k * (180 + j * 10) * s, base - 200 * s), (x + k * (196 + j * 12) * s, base - 140 * s)], fill=col, width=int(10 * s))
        d.ellipse([x + k * 60 * s - 60 * s, base - 50 * s, x + k * 60 * s + 60 * s, base + 10 * s], fill=col)
    d.polygon([(x - 120 * s, base - 60 * s), (x - 290 * s, base + 4 * s), (x - 110 * s, base - 4 * s)], fill=col)

def cacao_pod(d, cx, cy, s, open_=0.0):
    col = (236, 150, 50, 255); dk = (190, 100, 30, 255)
    d.ellipse([cx - 220 * s, cy - 110 * s, cx + 220 * s, cy + 110 * s], fill=col)
    for k in range(-3, 4): d.arc([cx - 220 * s, cy - (110 - abs(k) * 22) * s, cx + 220 * s, cy + (110 - abs(k) * 22) * s], 200 if k < 0 else 20, 340 if k < 0 else 160, fill=dk, width=4) if k else d.line([(cx - 210 * s, cy), (cx + 210 * s, cy)], fill=dk, width=4)
    if open_ > 0:
        d.ellipse([cx - 180 * s, cy - 70 * s, cx + 180 * s, cy + 70 * s], fill=(250, 240, 220, 255))
        for i in range(6):
            for j in range(2):
                bx, by = cx - 140 * s + i * 56 * s, cy - 24 * s + j * 48 * s; r = 26 * s * open_
                d.ellipse([bx - r, by - r * 0.7, bx + r, by + r * 0.7], fill=(110, 60, 40, 255))

def cbean(d, x, y, s, col=(118, 66, 42, 255)):
    d.ellipse([x - 60 * s, y - 38 * s, x + 60 * s, y + 38 * s], fill=col); d.arc([x - 40 * s, y - 20 * s, x + 40 * s, y + 20 * s], 200, 340, fill=(160, 100, 70, 255), width=max(2, int(5 * s)))
    d.line([(x - 50 * s, y), (x + 50 * s, y)], fill=(80, 40, 26, 255), width=max(2, int(3 * s)))

def flatbread(d, cx, cy, s):
    d.ellipse([cx - 250 * s, cy - 150 * s, cx + 250 * s, cy + 150 * s], fill=(214, 168, 100, 255), outline=LINE + (255,), width=5)
    d.ellipse([cx - 220 * s, cy - 125 * s, cx + 220 * s, cy + 125 * s], fill=(230, 190, 120, 255))
    rr = random.Random(3)
    for k in range(26):
        x, y = cx + rr.uniform(-190, 190) * s, cy + rr.uniform(-100, 100) * s
        if ((x - cx) / (200 * s)) ** 2 + ((y - cy) / (110 * s)) ** 2 < 1:
            r = rr.uniform(8, 20) * s; d.ellipse([x - r, y - r * 0.7, x + r, y + r * 0.7], fill=(150, 96, 50, 255) if k % 3 else (110, 66, 36, 255))

def wheat(d, x, y, s, col=(236, 200, 110, 255), kind=0):
    d.line([(x, y), (x, y - 260 * s)], fill=col, width=int(6 * s))
    for k in range(7):
        yy_ = y - 150 * s - k * 18 * s
        if kind == 2:   # oat: dangling spikelets
            for j in (-1, 1): d.ellipse([x + j * 26 * s - 10 * s, yy_ - 2 * s, x + j * 26 * s + 10 * s, yy_ + 24 * s], fill=col)
        else:
            for j in (-1, 1): d.ellipse([x + j * 12 * s - 10 * s, yy_ - 14 * s, x + j * 12 * s + 10 * s, yy_ + 10 * s], fill=col)
            if kind == 1: d.line([(x + 12 * s, yy_), (x + 40 * s, yy_ - 60 * s)], fill=col, width=2)   # barley awns

# ---------------- icon drawings (on an RGBA canvas 820x680, centre 410,340) ----------------
CW, CH = 820, 680
GRAIN = (np.random.default_rng(5).random((CH, CW)) * 0.28 + 0.72).astype(np.float32)   # chalk texture
def ico(name, mode, lt, t):
    c = Image.new("RGBA", (CW, CH), (0, 0, 0, 0)); d = ImageDraw.Draw(c); L = LINE + (255,); A = AMBER + (255,); wd = 6
    if name == "shed":
        d.polygon([(80, 250), (410, 70), (740, 250)], fill=(120, 60, 50, 255), outline=L)
        d.line([(80, 250), (410, 70), (740, 250)], fill=L, width=wd)
        d.rectangle([110, 250, 710, 620], fill=(70, 46, 40, 255), outline=L, width=wd)
        d.rectangle([150, 300, 670, 620], fill=(10, 12, 12, 255))
        lit = 1.0 if mode in ("grow", "candle") else 0.25
        if mode == "candle":
            fl = 1 + 0.08 * math.sin(t * 13) + 0.05 * math.sin(t * 29)
            halo_rgba(c, 590, 470, 190 * fl, (255, 170, 70), 120); d = ImageDraw.Draw(c)
        g = eout(lt / 3.2) if mode == "grow" else 1.0
        for k in range(8):
            x = 190 + k * 58; hgt = (110 + 30 * ((k * 37) % 3)) * (0.45 + 0.55 * g) if mode == "grow" else 150 + 30 * ((k * 37) % 3)
            sway = math.sin(t * 1.5 + k) * 4; col = lerpc((40, 20, 30), (236, 90, 120), lit)
            d.line([(x, 620), (x + sway, 620 - hgt)], fill=col + (255,), width=14)
            lc = lerpc((30, 30, 20), (226, 214, 110), lit); d.ellipse([x + sway - 26, 620 - hgt - 30, x + sway + 26, 620 - hgt + 6], fill=lc + (255,))
        if mode == "candle":
            d.rectangle([576, 500, 604, 600], fill=(250, 240, 220, 255)); fl = 1 + 0.15 * math.sin(t * 17)
            d.ellipse([580, 470 - 20 * fl, 600, 500], fill=(255, 210, 90, 255)); d.ellipse([585, 482, 595, 498], fill=(255, 250, 220, 255))
        if mode == "dark":
            d.text((410, 360), "?", font=F(120, "Black"), fill=(70, 80, 76, 255), anchor="mm")
        if mode == "grow":
            d.line([(700 - 30, 620), (700 - 30, 300)], fill=A, width=5)
            for k in range(9): d.line([(660 - 10, 620 - k * 40), (670, 620 - k * 40)], fill=A, width=3)
            d.polygon([(670, 290), (656, 318), (684, 318)], fill=A)
    elif name == "rhubarb":
        d.rectangle([60, 560, 760, 640], fill=(70, 50, 36, 255))
        for k in range(5):
            x = 150 + k * 130; hgt = 330 + 40 * ((k * 7) % 3); sway = math.sin(t * 1.2 + k) * 6
            d.line([(x, 600), (x + sway, 600 - hgt)], fill=(232, 86, 118, 255), width=30)
            d.line([(x - 6, 600), (x - 6 + sway, 600 - hgt)], fill=(255, 150, 170, 255), width=6)
            d.ellipse([x + sway - 70, 600 - hgt - 70, x + sway + 70, 600 - hgt + 20], fill=(222, 212, 104, 255))
            d.ellipse([x - 22, 580, x + 22, 610], fill=(200, 70, 90, 255))
            p = ((lt * 0.9 + k * 0.37) % 1.4)
            if p < 0.4:   # pop burst at the bud
                u = p / 0.4; r = 30 + 60 * u; a = int(255 * (1 - u))
                for j in range(8):
                    an = j * math.pi / 4; d.line([(x + r * 0.5 * math.cos(an), 560 + r * 0.5 * math.sin(an)), (x + r * math.cos(an), 560 + r * math.sin(an))], fill=AMBER + (a,), width=5)
    elif name == "crocus":
        lift = ease((lt - 0.6) / 1.4) if mode == "pick" else 0.0
        crocus(d, 410, 260, 2.0, lift=lift)
        if mode == "pick":
            for k in range(3):   # fingertips pinching
                pass
            d.text((640, 120 - 80 * lift), "×3", font=F(90, "Black"), fill=(236, 50, 36, int(255 * lift)), anchor="mm")
    elif name == "chili":
        if mode in ("", "mouse", "bird"):
            chili(d, 470 if mode else 410, 360, 1.25 if mode else 1.5)
            for k in range(3):   # heat squiggles
                x = 300 + k * 110 + (60 if mode else 0); p = (t * 0.8 + k * 0.33) % 1
                pts = [(x + 14 * math.sin(j * 0.9 + t * 5), 220 - j * 12 - p * 40) for j in range(8)]
                d.line(pts, fill=(255, 140, 80, int(220 * (1 - p))), width=6)
        if mode == "mouse":
            mouse(d, 170, 520, 1.3)
            for k in range(3): d.line([(250 + k * 22, 400 - k * 18), (262 + k * 22, 360 - k * 18)], fill=(130, 200, 255, 255), width=6)
            d.text((120, 380), "!!", font=F(90, "Black"), fill=RED + (255,), anchor="mm")
        if mode == "bird":
            bird(d, 190, 470, 1.6, peck=max(0, math.sin(t * 3)) * 0.6)
            nx, ny_ = 170, 300 + 8 * math.sin(t * 3); d.ellipse([nx - 18, ny_ - 12, nx + 10, ny_ + 12], fill=GREEN + (255,)); d.line([(nx + 8, ny_), (nx + 8, ny_ - 70)], fill=GREEN + (255,), width=6); d.line([(nx + 8, ny_ - 70), (nx + 34, ny_ - 50)], fill=GREEN + (255,), width=6)
        if mode == "both":
            d.line([(410, 60), (410, 640)], fill=(80, 100, 90, 255), width=4)
            mouse(d, 200, 300, 1.2)
            for k in range(4):
                x = 140 + k * 50; d.ellipse([x - 12, 470, x + 12, 486], fill=(236, 220, 160, 255)); d.line([(x - 8, 466), (x + 8, 490)], fill=(60, 40, 30, 255), width=4)
            u = ease((lt - 1.0) / 0.4); d.line([(130, 540), (300, 620)], fill=RED + (int(255 * u),), width=14); d.line([(300, 540), (130, 620)], fill=RED + (int(255 * u),), width=14)
            bird(d, 610, 280, 1.3, flap=0.3 * max(0, math.sin(t * 6)))
            for k in range(3):
                x = 560 + k * 60; d.ellipse([x - 12, 474, x + 12, 490], fill=(236, 220, 160, 255))
                sprout(d, x, 600, 0.9, ease((lt - 1.6 - k * 0.3) / 0.6))
            d.line([(520, 600), (760, 600)], fill=(120, 90, 60, 255), width=6)
            d.text((620, 90), "✓", font=F(90, "Black"), fill=GREEN + (int(255 * ease((lt - 2.0) / 0.4)),), anchor="mm") if False else None
        if mode == "shrub":
            for (x, y, r) in ((300, 330, 140), (470, 300, 160), (600, 360, 120), (380, 400, 130), (540, 420, 120)): d.ellipse([x - r, y - r * 0.8, x + r, y + r * 0.8], fill=(70, 140, 70, 255))
            d.line([(60, 560), (760, 560)], fill=(120, 90, 60, 255), width=6)
            bird(d, 660, 130, 1.0, flap=abs(math.sin(t * 8)))
            for k in range(4):
                x = 300 + k * 80; sprout(d, x, 560, 1.0, ease((lt - 0.5 - k * 0.35) / 0.6))
    elif name == "grape":
        if mode == "":
            d.rounded_rectangle([60, 120, 760, 580], 30, fill=(210, 214, 220, 255), outline=L, width=wd)
            d.rounded_rectangle([100, 160, 560, 540], 20, fill=(30, 36, 34, 255), outline=(120, 130, 130, 255), width=4)
            for k in range(4): d.ellipse([620, 190 + k * 60, 690, 230 + k * 60], fill=(150, 156, 166, 255))
            d.ellipse([200, 430, 460, 490], outline=(100, 110, 110, 255), width=4)
            grape(d, 300, 400, 48); grape(d, 362, 400, 48)
            d.text((330, 260), "?", font=F(120, "Black"), fill=AMBER + (int(255 * (0.6 + 0.4 * math.sin(t * 4))),), anchor="mm")
        elif mode == "waves":
            grape(d, 410, 360, 180)
            for k in range(6):
                p = ((lt * 0.6 + k / 6) % 1)
                if p < 0.5: r = 560 - p * 2 * 360; d.ellipse([410 - r, 360 - r, 410 + r, 360 + r], outline=AMBER + (int(200 * p * 2),), width=5)
            a0 = t * 140
            for k in range(3): d.arc([410 - 120 + k * 20, 360 - 120 + k * 20, 410 + 120 - k * 20, 360 + 120 - k * 20], a0 + k * 60, a0 + k * 60 + 200, fill=(255, 230, 140, 230), width=6)
        elif mode == "two":
            grape(d, 230, 260, 100); grape(d, 430, 260, 100)
            for x in (230, 430):
                d.ellipse([x - 100 + 20, 490 - 80, x + 100 - 20, 490 + 80], fill=(120, 190, 255, 150), outline=L, width=4)
            d.ellipse([310, 440, 350, 540], fill=(0, 0, 0, 0))
            for (x, y) in ((330, 260), (330, 490)):
                halo_rgba(c, x, y, 70, (255, 160, 230), int(150 + 80 * math.sin(t * 9))); d = ImageDraw.Draw(c)
                d.ellipse([x - 14, y - 14, x + 14, y + 14], fill=(255, 240, 255, 255))
            d.text((570, 260), "grapes", font=F(54, "Hand"), fill=GREEN + (255,), anchor="lm"); d.text((570, 490), "water gel", font=F(54, "Hand"), fill=(140, 200, 255, 255), anchor="lm")
        elif mode == "hotspot":
            for (x, flip) in ((290, 1), (530, -1)):
                d.pieslice([x - 140, 220, x + 140, 500], 90 if flip > 0 else 270, 270 if flip > 0 else 90, fill=(150, 200, 90, 255), outline=L, width=4)
                d.pieslice([x - 110, 250, x + 110, 470], 90 if flip > 0 else 270, 270 if flip > 0 else 90, fill=(196, 230, 140, 255))
            d.line([(290, 360), (530, 360)], fill=(110, 160, 60, 255), width=10)
            g = ease((lt - 0.5) / 1.4)
            halo_rgba(c, 410, 360, 60 + 110 * g, (255, 170, 230), int(80 + 170 * g)); d = ImageDraw.Draw(c)
            r = 6 + 22 * g; d.ellipse([410 - r, 360 - r, 410 + r, 360 + r], fill=(255, 248, 255, 255))
    elif name == "orchid":
        d.line([(60, 640), (200, 420), (330, 330), (470, 240), (760, 60)], fill=(80, 150, 70, 255), width=16, joint="curve")
        for (x, y, a) in ((150, 520, 30), (280, 360, -40), (560, 180, 20)):
            e = Image.new("RGBA", (180, 80), (0, 0, 0, 0)); ImageDraw.Draw(e).ellipse([0, 0, 180, 80], fill=(100, 180, 80, 255)); e = e.rotate(a, expand=True)
            c.alpha_composite(e, (int(x - e.width / 2), int(y - e.height / 2))); d = ImageDraw.Draw(c)
        wilt = ease((lt - 0.8) / 1.5) if mode == "bee" else 0.0
        fx, fy = 430, 330 + 160 * wilt
        for k in range(5):
            a = math.radians(-90 + k * 72 + 40 * wilt); px, py = fx + 120 * math.cos(a), fy + 120 * math.sin(a) + 40 * wilt
            e = Image.new("RGBA", (220, 70), (0, 0, 0, 0)); ImageDraw.Draw(e).ellipse([0, 0, 220, 70], fill=(236, 230, 150, int(255 * (1 - wilt * 0.6))))
            e = e.rotate(-math.degrees(a), expand=True); c.alpha_composite(e, (int((fx + px) / 2 - e.width / 2), int((fy + py) / 2 - e.height / 2))); d = ImageDraw.Draw(c)
        d.ellipse([fx - 56, fy - 56, fx + 56, fy + 56], fill=(250, 244, 190, 255)); d.ellipse([fx - 30, fy - 30, fx + 30, fy + 30], fill=(240, 200, 80, 255))
        if mode == "bee":
            bx, by = 640, 140; bee(d, bx, by, 2.4, t)
            d.ellipse([bx - 110, by - 110, bx + 110, by + 110], outline=RED + (255,), width=12); d.line([(bx - 78, by + 78), (bx + 78, by - 78)], fill=RED + (255,), width=12)
        if mode == "stick":
            u = ease((lt - 0.4) / 1.0); sx = fx + 260 - 200 * u; sy = fy - 200 + 170 * u
            d.line([(sx, sy), (sx + 240, sy - 220)], fill=(170, 120, 70, 255), width=12)
            fa = math.radians(-30 * ease((lt - 1.3) / 0.6)); d.polygon([(fx - 26, fy - 10), (fx + 26 * math.cos(fa) + 26, fy - 10 + 26 * math.sin(fa) * 2), (fx + 20, fy + 6)], fill=(250, 240, 210, 255))
            for k in range(6):
                pu = ease((lt - 1.8 - k * 0.08) / 0.6); d.ellipse([fx - 8 + 20 * math.cos(k) * (1 - pu), fy + 8 - 30 * (1 - pu), fx + 8 + 20 * math.cos(k) * (1 - pu), fy + 24 - 30 * (1 - pu)], fill=AMBER + (255,))
    elif name == "pods":
        for k in range(7):
            x0 = 180 + k * 34; pts = [(x0 + (k - 3) * 6 * (j / 19 - 0.5) * 2 + 6 * math.sin(j * 0.25), 110 + j * 25) for j in range(20)]
            d.line(pts, fill=(60, 36, 24, 255), width=24, joint="curve"); d.line([(p[0] - 5, p[1]) for p in pts], fill=(120, 76, 48, 255), width=4)
        d.rounded_rectangle([160, 350, 440, 382], 10, fill=(226, 70, 60, 255)); d.polygon([(300, 380), (270, 450), (300, 430), (330, 450)], fill=(226, 70, 60, 255))
        for k in range(5):
            a = math.radians(-90 + k * 72); x, y = 600 + 70 * math.cos(a), 300 + 70 * math.sin(a)
            d.ellipse([x - 50, y - 26, x + 50, y + 26], fill=(236, 230, 150, 255))
        d.ellipse([570, 270, 630, 330], fill=(240, 200, 80, 255))
    elif name == "blossom":
        d.line([(40, 600), (260, 440), (420, 380), (600, 250), (780, 200)], fill=(110, 70, 50, 255), width=22, joint="curve")
        d.line([(260, 440), (300, 260), (360, 140)], fill=(110, 70, 50, 255), width=12, joint="curve"); d.line([(600, 250), (620, 110)], fill=(110, 70, 50, 255), width=10)
        for (x, y) in ((240, 420), (300, 270), (360, 150), (420, 360), (500, 300), (600, 230), (620, 120), (700, 210), (760, 190), (330, 200), (180, 470), (540, 280)): blossom(d, x, y, 1.7)
        for k in range(3):
            a = t * (1.2 + k * 0.3) + k * 2; bee(d, 420 + 220 * math.cos(a), 330 + 120 * math.sin(a * 1.3), 1.3, t + k)
    elif name == "hive":
        hivebox(d, 230, 600); hivebox(d, 470, 600)
        d.rectangle([590, 330, 790, 530], outline=A, width=5); d.text((690, 430), "1 ACRE", font=F(40, "Black"), fill=A, anchor="mm")
        for k in range(8):
            a = t * (1.0 + k * 0.17) + k; bee(d, 350 + 300 * math.cos(a), 220 + 120 * math.sin(a * 1.4), 0.9, t + k)
    elif name == "avocado":
        if mode == "ghost":
            g = ease(lt / 1.0); col = (220, 230, 225, int(70 * g))
            sloth(d, 560, 650, 1.15, col)
            avocado(d, 220, 420, 0.75)
        elif mode == "tree":
            d.line([(560, 640), (560, 380)], fill=(110, 70, 50, 255), width=30)
            for (x, y, r) in ((560, 260, 170), (440, 330, 120), (680, 330, 120)): d.ellipse([x - r, y - r * 0.8, x + r, y + r * 0.8], fill=(70, 140, 70, 255))
            for (x, y) in ((480, 330), (620, 280), (560, 380), (680, 360)): d.ellipse([x - 16, y - 24, x + 16, y + 24], fill=(40, 90, 40, 255))
            avocado(d, 200, 420, 0.65)
            u = (t * 1.5) % 1; d.polygon([(560 + 28 * math.sin(a) ** 3, 70 - 26 * (13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a)) / 16) for a in np.linspace(0, 6.28, 60)], fill=RED + (255,))
        else:
            avocado(d, 410, 330, 1.15)
            u = ease((lt - 0.8) / 0.5)
            if u > 0:
                for k in (-1, 1):   # measuring callouts on the seed
                    d.line([(410 + k * 110, 375), (410 + k * 180, 375)], fill=AMBER + (int(255 * u),), width=6)
                    d.polygon([(410 + k * 112, 375), (410 + k * 134, 362), (410 + k * 134, 388)], fill=AMBER + (int(255 * u),))
    elif name == "cacao":
        cacao_pod(d, 400, 230, 1.4, open_=ease((lt - 0.3) / 0.8))
        for k in range(5):
            u = ease((lt - 0.8 - k * 0.18) / 0.4); x = 140 + k * 135
            if u > 0: cbean(d, x, 560 - 40 * (1 - u), 0.9)
    elif name == "bean":
        cbean(d, 260, 230, 2.4)
        # fake bean split open full of sand (right)
        u = ease((lt - 0.4) / 0.8); dx = 40 * u
        d.chord([470 - dx, 110, 730 - dx, 350], 90, 270, fill=(118, 66, 42, 255)); d.chord([470 + dx, 110, 730 + dx, 350], 270, 90, fill=(118, 66, 42, 255))
        if u > 0.1:
            d.ellipse([520, 150, 680, 310], fill=(214, 186, 130, 255))
            rr = random.Random(7)
            for k in range(120): x, y = rr.uniform(530, 670), rr.uniform(160, 300); d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(170, 140, 90, 255))
            for k in range(10):
                p = (lt * 0.7 + k * 0.1) % 1; d.ellipse([600 + (k - 5) * 8 - 4, 320 + p * 260 - 4, 600 + (k - 5) * 8 + 4, 320 + p * 260 + 4], fill=(214, 186, 130, int(255 * (1 - p))))
        cbean(d, 180, 540, 1.4, col=(150, 140, 130, 255)); cbean(d, 380, 540, 1.4, col=(236, 222, 180, 255))
        d.text((180, 620), "clay", font=F(44, "Hand"), fill=L, anchor="mm"); d.text((380, 620), "wax", font=F(44, "Hand"), fill=L, anchor="mm")
        d.text((610, 600), "FAKE", font=F(70, "Black"), fill=RED + (int(255 * u),), anchor="mm")
    elif name == "desert":
        d.ellipse([560, 60, 720, 220], fill=(255, 214, 110, 255)); halo_rgba(c, 640, 140, 120, (255, 200, 100), 90); d = ImageDraw.Draw(c)
        for k, col in enumerate(((214, 170, 110), (226, 186, 124), (238, 204, 142))):
            pts = [(x, 380 + k * 90 + 40 * math.sin(x / 140 + k * 2)) for x in range(0, CW + 10, 10)] + [(CW, CH), (0, CH)]
            d.polygon(pts, fill=col + (255,))
        for k in range(9):   # weathered wooden posts on the dune
            x = 240 + k * 34 + (k % 3) * 8; hgt = 110 + (k * 37) % 60; base = 400 + 30 * math.sin(x / 140)
            d.rounded_rectangle([x - 8, base - hgt, x + 8, base + 10], 6, fill=(110, 80, 56, 255))
        fm = Image.new("L", (CW, CH), 0); ImageDraw.Draw(fm).ellipse([30, 20, CW - 30, CH + 160], fill=255); fm = fm.filter(ImageFilter.GaussianBlur(40))
        c.putalpha(Image.fromarray((np.asarray(c.getchannel("A")).astype(np.float32) * np.asarray(fm) / 255).astype(np.uint8)))
    elif name == "cheese":
        if mode == "lumps":
            d.ellipse([150, 380, 670, 600], fill=(60, 50, 40, 200))
            rr = random.Random(11)
            for k in range(7):
                u = ease((lt - 0.2 - k * 0.15) / 0.4); x, y = 230 + k * 62 + rr.uniform(-10, 10), 470 + rr.uniform(-30, 30); r = (30 + rr.uniform(0, 20)) * u
                if r > 1: d.polygon([(x + r * math.cos(a) * (0.8 + 0.3 * math.sin(a * 3 + k)), y + r * 0.8 * math.sin(a) * (0.8 + 0.3 * math.cos(a * 2 + k))) for a in np.linspace(0, 6.28, 20)], fill=(244, 238, 214, 255))
            d.text((410, 220), "?", font=F(160, "Black"), fill=AMBER + (int(255 * (0.7 + 0.3 * math.sin(t * 3))),), anchor="mm")
        else:
            d.polygon([(90, 520), (460, 300), (460, 600), (90, 640)], fill=(240, 220, 130, 255), outline=L)
            d.polygon([(90, 520), (460, 300), (520, 330), (150, 545)], fill=(255, 236, 160, 255))
            for (x, y, r) in ((220, 560, 26), (350, 500, 34), (400, 580, 18), (300, 600, 14)): d.ellipse([x - r, y - r, x + r, y + r], fill=(200, 176, 90, 255))
            for j in range(24):   # DNA helix (right), slowly turning
                y = 80 + j * 22; ph = j * 0.5 + t * 2.4; x1, x2 = 650 + 70 * math.sin(ph), 650 - 70 * math.sin(ph)
                if j % 2 == 0: d.line([(x1, y), (x2, y)], fill=(200, 210, 205, 200), width=5)
                d.ellipse([x1 - 9, y - 9, x1 + 9, y + 9], fill=CYAN + (255,)); d.ellipse([x2 - 9, y - 9, x2 + 9, y + 9], fill=GREEN + (255,))
    elif name == "fire":
        d.ellipse([110, 380, 710, 620], fill=(54, 50, 46, 255))
        for k in range(14):
            a = k * 2 * math.pi / 14; x, y = 410 + 300 * math.cos(a), 500 + 120 * math.sin(a)
            d.ellipse([x - 44, y - 30, x + 44, y + 30], fill=(140 + (k * 23) % 50, 136 + (k * 13) % 40, 126, 255), outline=(60, 56, 50, 255), width=3)
        rr = random.Random(4)
        for k in range(50):
            x, y = 410 + rr.uniform(-220, 220), 500 + rr.uniform(-70, 70); r = rr.uniform(4, 10); gl = 0.5 + 0.5 * math.sin(t * 3 + k)
            d.ellipse([x - r, y - r, x + r, y + r], fill=lerpc((60, 40, 30), (255, 120, 50), gl * (k % 3 == 0)) + (255,))
        if mode == "crumbs":
            u = ease((lt - 0.3) / 0.8); mx, my = 470 - 40 * (1 - u), 330
            d.ellipse([mx - 160, my - 160, mx + 160, my + 160], fill=(230, 220, 200, 255), outline=L, width=12)
            rr = random.Random(8)
            for k in range(12): x, y = mx + rr.uniform(-110, 110), my + rr.uniform(-110, 110); r = rr.uniform(10, 22); d.ellipse([x - r, y - r * 0.7, x + r, y + r * 0.7], fill=(40, 28, 20, 255))
            d.line([(mx + 113, my + 113), (mx + 220, my + 220)], fill=L, width=26)
        else:
            for k in range(3):   # faint smoke
                p = (t * 0.3 + k / 3) % 1; y = 400 - p * 300; x = 410 + math.sin(p * 6 + k) * 40
                d.ellipse([x - 40 - 40 * p, y - 30, x + 40 + 40 * p, y + 30], fill=(200, 200, 200, int(60 * (1 - p))))
    elif name == "bread":
        flatbread(d, 410, 360, 1.3 if mode != "grains" else 0.95)
        if mode == "tease":
            u = ease((lt - 0.3) / 0.5); d.rounded_rectangle([470, 70, 790, 170], 20, fill=AMBER + (int(255 * u),)); d.text((630, 120), "14,400 YRS", font=F(50, "Black"), fill=INKD + (int(255 * u),), anchor="mm")
        if mode == "grains":
            for k, (x, kind) in enumerate(((90, 0), (170, 1), (650, 2), (730, 0))): wheat(d, x, 640, 1.0, kind=kind)
            u = ease((lt - 1.5) / 0.6)
            if u > 0:
                for (x, y) in ((330, 600), (480, 610)): d.ellipse([x - 50 * u, y - 26 * u, x + 50 * u, y + 26 * u], fill=(170, 130, 90, 255))
    # chalk texture: break up the alpha a little
    a = np.asarray(c.getchannel("A")).astype(np.float32) * GRAIN
    c.putalpha(Image.fromarray(a.astype(np.uint8)))
    return c

def reveal(layer, u):
    """Chalk draw-on: a soft left-to-right wipe."""
    if u >= 1: return layer
    m = Image.new("L", layer.size, 0); x = int(layer.width * u * 1.15)
    ImageDraw.Draw(m).rectangle([0, 0, x, layer.height], fill=255)
    m = m.filter(ImageFilter.GaussianBlur(30)); a = layer.getchannel("A")
    layer = layer.copy(); layer.putalpha(Image.fromarray((np.asarray(a).astype(np.float32) * np.asarray(m) / 255).astype(np.uint8))); return layer

# ---------------- beats: generic ----------------
def b_cold(sc, lt, dur, t):
    img = space(t)
    for i, s in enumerate(sc["lines"]):
        text(img, s, sc.get("size", 120), W / 2, 330 + i * sc.get("size", 120) * 1.15, AMBER if i == 1 else WHITE, u=1.0 if i == 0 else ease((lt - i * 0.5) / 0.4))
    if "sub" in sc: pill(img, sc["sub"], 40, W / 2, 640, fill=CYAN, u=ease((lt - 0.8) / 0.4))
    return img

def b_chapter(sc, lt, dur, t):
    img = space(t); u = back(lt / 0.45); d = ImageDraw.Draw(img); cx, cy, R = W / 2, 320, 170
    # the number sits on a plate, with fork and knife
    s = min(1, u); ro = R * s
    d.ellipse([cx - ro - 20, cy - ro - 20 + 8, cx + ro + 20, cy + ro + 20 + 8], fill=(8, 14, 12))
    d.ellipse([cx - ro - 20, cy - ro - 20, cx + ro + 20, cy + ro + 20], fill=(236, 234, 224), outline=LINE, width=4)
    d.ellipse([cx - ro + 14, cy - ro + 14, cx + ro - 14, cy + ro - 14], fill=(250, 248, 240), outline=(210, 206, 194), width=4)
    fx = cx - R - 90; kx = cx + R + 90; a_ = ease(lt / 0.5)
    if a_ > 0:
        d.rounded_rectangle([fx - 9, cy - 40, fx + 9, cy + 170], 9, fill=LINE)
        for j in range(4): d.rounded_rectangle([fx - 30 + j * 18, cy - 150, fx - 22 + j * 18, cy - 40], 4, fill=LINE)
        d.rounded_rectangle([fx - 30, cy - 60, fx + 30, cy - 30], 12, fill=LINE)
        d.rounded_rectangle([kx - 9, cy - 10, kx + 9, cy + 170], 9, fill=LINE); d.chord([kx - 28, cy - 160, kx + 28, cy + 40], 180, 360, fill=LINE); d.rectangle([kx - 2, cy - 60, kx + 28, cy - 10], fill=LINE)
    if s > 0.3: d.text((cx, cy), f"{sc['ch']:02d}", font=F(150 * s, "Black"), fill=(200, 70, 50), anchor="mm")
    text(img, sc["title"], 84, W / 2, 610, WHITE, u=ease((lt - 0.3) / 0.4))
    if "sub" in sc: note(img, sc["sub"], W / 2 - ImageDraw.Draw(img).textlength(sc["sub"], font=F(54, "Hand")) / 2, 705, ease((lt - 0.6) / 0.4), CYAN)
    return img

def b_text(sc, lt, dur, t):
    img = space(t)
    for i, s in enumerate(sc["lines"]):
        y = sc.get("y", 420) + i * sc.get("size", 96) * 1.2
        text(img, s, sc.get("size", 96), W / 2, y, AMBER if str(i) in sc.get("accent", {}) else WHITE, u=ease((lt - i * 0.35) / 0.4))
    return img

def b_counter(sc, lt, dur, t):
    img = space(t)
    v = sc["from"] + (sc["to"] - sc["from"]) * eout((lt - 0.2) / max(0.6, sc.get("secs", 2.0)))
    text(img, sc.get("prefix", "") + fmtnum(v, sc.get("fmt", "int")) + sc.get("suffix", ""), sc.get("size", 210), W / 2, 380, AMBER, u=ease(lt / 0.3))
    text(img, sc["label"], 62, W / 2, 560, WHITE, w="Bold", u=ease((lt - 0.3) / 0.4))
    if "note" in sc: text(img, sc["note"], 40, W / 2, 640, CYAN, w="SemiBold", u=ease((lt - 0.9) / 0.4))
    return img

def b_stamp(sc, lt, dur, t):
    img = space(t); n = len(sc["lines"]); size = 96 if n > 1 else 110
    for i, s in enumerate(sc["lines"]): text(img, s, size, W / 2, 230 + i * size * 1.25, WHITE if i == 0 else AMBER, u=ease((lt - i * 0.25) / 0.35))
    at = 0.5 + n * 0.25; u = (lt - at) / 0.22; sc_col = {"red": RED, "green": GREEN}.get(sc.get("col"), AMBER)
    if u > 0:
        s = 1 + 1.4 * (1 - eout(u)); a = min(1, u * 2)
        st = Image.new("RGBA", (1100, 300), (0, 0, 0, 0)); sd = ImageDraw.Draw(st)
        txt = sc.get("stamp", "TRUE"); fs = 170
        while sd.textlength(txt, font=F(fs, "Black")) > 960: fs -= 6
        tw = sd.textlength(txt, font=F(fs, "Black")); bw = max(560, tw + 100)
        sd.rounded_rectangle([550 - bw / 2, 40, 550 + bw / 2, 260], 30, outline=sc_col + (int(255 * a),), width=16)
        sd.text((550, 150), txt, font=F(fs, "Black"), fill=sc_col + (int(255 * a),), anchor="mm")
        st = st.rotate(-6, expand=True, resample=Image.BICUBIC); st = st.resize((int(st.width * s * 0.62), int(st.height * s * 0.62)), Image.BICUBIC)
        paste(img, st, W / 2, 270 + n * size * 1.25 + 130)
    return img

def b_recap(sc, lt, dur, t):
    img = space(t); d = ImageDraw.Draw(img)
    text(img, "QUICK RECAP", 92, W / 2, 150, AMBER, u=1)
    n = len(sc["items"])
    for i, s in enumerate(sc["items"]):
        u = ease((lt - 0.3 - i * (dur - 1.0) / n) / 0.3); y = 310 + i * 130
        if u <= 0: continue
        d.rounded_rectangle([420, y - 32, 484, y + 32], 12, outline=CYAN, width=5)
        if u > 0.6: d.line([(432, y), (450, y + 20), (496, y - 36)], fill=GREEN, width=10)
        text(img, s, 60, 530, y, WHITE, anchor="lm", u=u, maxw=1250)
    return img

def b_outro(sc, lt, dur, t):
    img = space(t); d = ImageDraw.Draw(img)
    text(img, sc.get("q", "Which one sounded the MOST fake?"), 74, W / 2, 240, WHITE)
    click = sc.get("click_at", 1.6); on = ease((lt - click) / 0.25); cx, cy, w_, h_ = W / 2, 440, 300, 130
    d.rounded_rectangle([cx - w_ / 2, cy - h_ / 2, cx + w_ / 2, cy + h_ / 2], h_ // 2, fill=AMBER if on > 0.5 else (50, 70, 62), outline=WHITE, width=6)
    kx = cx - w_ / 2 + h_ / 2 + (w_ - h_) * on; d.ellipse([kx - h_ / 2 + 16, cy - h_ / 2 + 16, kx + h_ / 2 - 16, cy + h_ / 2 - 16], fill=WHITE)
    text(img, "FAKE", 60, cx - w_ / 2 - 110, cy, WHITE if on < 0.5 else DIM); text(img, "TRUE", 60, cx + w_ / 2 + 110, cy, AMBER if on >= 0.5 else DIM)
    pill(img, "SUBSCRIBE · NEW DEEP DIVE EVERY TUE & FRI", 40, W / 2, 640, fill=RED, ink=WHITE, u=ease((lt - click - 0.4) / 0.4))
    return img

# ---------------- beats: food ----------------
def b_sketch(sc, lt, dur, t):
    img = space(t); lines = sc.get("lines", []); notes = sc.get("notes", [])
    layer = reveal(ico(sc["icon"], sc.get("mode", ""), lt, t), eout(lt / 0.9))
    ix = 600 if lines or notes else W / 2
    paste(img, layer, ix, 560)
    if lines:
        tx0 = 1060; y0 = 380 - (len(lines) - 1) * 60 - (40 if notes else 0)
        for i, s in enumerate(lines):
            text(img, s, 96 if len(lines) > 1 else 110, tx0, y0 + i * 118, AMBER if i == len(lines) - 1 and len(lines) > 1 else WHITE, anchor="lm", u=ease((lt - 0.15 - i * 0.3) / 0.4), maxw=800)
        ny = y0 + len(lines) * 118 + 20
    else:
        tx0, ny = 1060, 380 - (len(notes) - 1) * 45
    for k, s in enumerate(notes):
        note(img, "→ " + s, tx0, ny + k * 90, ease((lt - 0.8 - k * 0.6) / 0.5), CYAN if k % 2 else AMBER)
    return img

def microwave(img, cx, cy, s, lt, t, big=False):
    d = ImageDraw.Draw(img)
    w_, h_ = 900 * s, 540 * s; x0, y0 = cx - w_ / 2, cy - h_ / 2
    d.rounded_rectangle([x0 + 10, y0 + 16, x0 + w_ + 10, y0 + h_ + 16], int(40 * s), fill=(6, 10, 9))
    d.rounded_rectangle([x0, y0, x0 + w_, y0 + h_], int(40 * s), fill=(206, 210, 214), outline=LINE, width=6)
    wx0, wy0, wx1, wy1 = x0 + 50 * s, y0 + 50 * s, x0 + w_ - 230 * s, y0 + h_ - 50 * s
    d.rounded_rectangle([wx0, wy0, wx1, wy1], int(24 * s), fill=(24, 22, 30), outline=(120, 126, 130), width=5)
    for k in range(5): d.ellipse([x0 + w_ - 160 * s, y0 + (80 + k * 70) * s, x0 + w_ - 80 * s, y0 + (120 + k * 70) * s], fill=(150, 156, 166))
    d.rounded_rectangle([x0 + w_ - 170 * s, y0 + 440 * s, x0 + w_ - 70 * s, y0 + 490 * s], int(10 * s), fill=(40, 46, 44)); d.text((x0 + w_ - 120 * s, y0 + 465 * s), "0:03", font=F(30 * s, "Bold"), fill=GREEN, anchor="mm")
    gx, gy = (wx0 + wx1) / 2, wy1 - 120 * s
    halo(img, gx, gy - 80 * s, 260 * s, (120, 60, 160), 120)          # violet glow fills the window
    fl = 1 + 0.12 * math.sin(t * 23) + 0.08 * math.sin(t * 37)
    pr = (95 if big else 70) * s * fl; py = gy - pr * 1.0
    halo(img, gx, py, pr * 2.6, (255, 120, 220), 170)
    d = ImageDraw.Draw(img)
    d.ellipse([gx - 220 * s, gy + 50 * s, gx + 220 * s, gy + 100 * s], outline=(90, 96, 100), width=4)   # turntable
    r = 62 * s
    for x in (gx - r - 4, gx + r + 4):
        d.ellipse([x - r, gy - r, x + r, gy + r], fill=(120, 180, 70), outline=(220, 240, 200), width=3)
        d.ellipse([x - r * 0.62, gy - r * 0.62, x + r * 0.62, gy + r * 0.62], fill=(196, 230, 140))
    halo(img, gx, py, pr * 1.4, (230, 180, 255), 220)
    d = ImageDraw.Draw(img)
    rr = random.Random(int(t * 15))
    for k in range(7):   # little filaments
        a = rr.uniform(0, 6.28); L_ = pr * rr.uniform(0.9, 1.6)
        d.line([(gx, py), (gx + L_ * math.cos(a), py + L_ * math.sin(a))], fill=(255, 220, 255), width=3)
    d.ellipse([gx - pr * 0.55, py - pr * 0.55, gx + pr * 0.55, py + pr * 0.55], fill=(255, 246, 255))
    return img

def b_hook(sc, lt, dur, t):
    img = space(t)
    big = sc.get("mode") == "big"
    microwave(img, W / 2, 670, 0.92 if not big else 1.0, lt, t, big)
    for i, s in enumerate(sc["lines"]):
        text(img, s, 100, W / 2, 120 + i * 112, AMBER if i == 1 else WHITE, u=1.0 if (i == 0 or lt >= 2.9) else ease((lt - i * 0.3) / 0.35), maxw=1380)
    return img

def b_triangle(sc, lt, dur, t):
    img = space(t); d = ImageDraw.Draw(img)
    text(img, "THE RHUBARB TRIANGLE", 92, W / 2, 140, WHITE, u=ease(lt / 0.4))
    note(img, "Yorkshire, England", W / 2 - 210, 240, ease((lt - 0.4) / 0.5), CYAN)
    pts = [(720, 470), (1160, 420), (1080, 860)]; names = ["BRADFORD", "LEEDS", "WAKEFIELD"]
    u = ease((lt - 0.6) / 1.4)
    for k in range(3):
        a, b = pts[k], pts[(k + 1) % 3]; p = max(0, min(1, u * 3 - k))
        if p > 0: d.line([a, (a[0] + (b[0] - a[0]) * p, a[1] + (b[1] - a[1]) * p)], fill=CYAN, width=8)
    tri = Image.new("L", (W, H), 0); ImageDraw.Draw(tri).polygon(pts, fill=int(60 * u)); img.paste(Image.new("RGB", (W, H), (236, 90, 120)), (0, 0), tri); d = ImageDraw.Draw(img)
    for k, ((x, y), nm) in enumerate(zip(pts, names)):
        v = ease((lt - 0.3 - k * 0.3) / 0.4)
        if v <= 0: continue
        d.ellipse([x - 18, y - 18, x + 18, y + 18], fill=WHITE, outline=INKD, width=4)
        text(img, nm, 50, x + (-40 if k == 0 else 40), y + (-50 if k < 2 else 60), WHITE, w="Bold", anchor="rm" if k == 0 else "lm", u=v)
    for k in range(4):   # little stalks inside
        v = ease((lt - 1.8 - k * 0.15) / 0.4); x = 920 + k * 50; y = 640
        if v > 0: d.line([(x, y), (x, y - 90 * v)], fill=(236, 90, 120), width=12); d.ellipse([x - 22, y - 90 * v - 24, x + 22, y - 90 * v + 8], fill=(222, 212, 104))
    return img

def b_field(sc, lt, dur, t):
    img = space(t); layer = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(layer)
    for k in range(160):
        i, j = k % 16, k // 16; u = ease((lt - 0.2 - k * 0.012) / 0.3)
        if u <= 0: continue
        x, y = 120 + i * 56 + (28 if j % 2 else 0), 300 + j * 62
        s = 0.27 * u; crocus(d, x, y, s)
    img.paste(layer, (0, 0), layer)
    text(img, "150–170", 170, 1440, 400, AMBER, u=ease((lt - 0.4) / 0.4))
    text(img, "FLOWERS", 70, 1440, 530, WHITE, u=ease((lt - 0.7) / 0.4))
    v = ease((lt - 2.2) / 0.5)
    if v > 0:
        pill(img, "= JUST 1 GRAM", 54, 1440, 680, fill=CYAN, u=v)
        d = ImageDraw.Draw(img); rr = random.Random(2)
        for k in range(24):
            x, y = 1440 + rr.uniform(-60, 60), 820 + rr.uniform(-12, 12); a = rr.uniform(0, 3.14)
            d.line([(x - 18 * math.cos(a), y - 8 * math.sin(a)), (x + 18 * math.cos(a), y + 8 * math.sin(a))], fill=(236, 50, 36), width=4)
    return img

def b_truck(sc, lt, dur, t):
    img = space(t); d = ImageDraw.Draw(img)
    text(img, "EVERY FEBRUARY", 96, W / 2, 130, WHITE, u=ease(lt / 0.35)); text(img, "→ CALIFORNIA ALMONDS", 96, W / 2, 245, AMBER, u=ease((lt - 0.3) / 0.35))
    ry = 800
    d.rectangle([0, ry, W, ry + 120], fill=(44, 50, 48));
    off = (t * 600) % 160
    for k in range(-1, 14): d.rectangle([k * 160 - off, ry + 54, k * 160 - off + 80, ry + 66], fill=(230, 220, 160))
    for k in range(-1, 8):   # roadside blossoms scrolling
        x = (k * 300 - t * 200) % (W + 300) - 150
        d.line([(x, ry), (x, ry - 120)], fill=(110, 70, 50), width=12)
        for j in range(6): blossom(d, x + 50 * math.cos(j), ry - 140 + 30 * math.sin(j * 1.7), 1.2)
    tx = -500 + min(1, lt / 4.0) * 1300 + 40 * math.sin(t * 2)
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); ld = ImageDraw.Draw(lay)
    ld.rectangle([tx - 420, ry - 260, tx + 120, ry - 40], fill=(90, 110, 140, 255), outline=LINE + (255,), width=5)
    for i in range(4):
        for j in range(2): hivebox(ld, tx - 350 + i * 130, ry - 50 - j * 0, w=110, h=50, n=3) if j == 0 else None
    ld.rounded_rectangle([tx + 130, ry - 210, tx + 330, ry - 40], 26, fill=(230, 90, 70, 255), outline=LINE + (255,), width=5)
    ld.rounded_rectangle([tx + 210, ry - 190, tx + 310, ry - 120], 12, fill=(160, 210, 240, 255))
    for x in (tx - 340, tx - 180, tx + 230):
        ld.ellipse([x - 44, ry - 84, x + 44, ry + 4], fill=(20, 20, 24, 255)); ld.ellipse([x - 18, ry - 58, x + 18, ry - 22], fill=(170, 170, 180, 255))
    for k in range(6):
        a = t * (2 + k * 0.3) + k; bee(ld, tx - 150 + 260 * math.cos(a), ry - 330 + 60 * math.sin(a * 1.5), 1.0, t + k)
    img.paste(lay, (0, 0), lay)
    pill(img, "SOME DRIVE 1,000+ MILES", 46, W / 2, 400, fill=CYAN, u=ease((lt - 2.0) / 0.4))
    return img

def b_bees(sc, lt, dur, t):
    img = space(t); lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    rr = random.Random(6)
    for k in range(40):   # orchard rows
        x, y = rr.uniform(60, W - 60), rr.uniform(620, 960); blossom(d, x, y, 1.4)
    n = int(40 + 220 * ease(lt / 2.5))
    for k in range(n):
        a = rr.uniform(0, 6.28); r0 = rr.uniform(80, 700); sp = rr.uniform(0.3, 0.9)
        x = W / 2 + r0 * math.cos(a + t * sp) * 1.3; y = 560 + r0 * 0.45 * math.sin(a + t * sp * 1.3)
        bee(d, x, y, rr.uniform(0.35, 0.7), t + k)
    img.paste(lay, (0, 0), lay)
    text(img, "BILLIONS OF BEES", 110, W / 2, 150, WHITE, u=ease(lt / 0.4))
    text(img, "ONE BLOOM · A FEW WEEKS", 76, W / 2, 270, AMBER, u=ease((lt - 0.5) / 0.4))
    return img

def b_menu(sc, lt, dur, t):
    img = space(t); d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = 360, 120, 1560, 900
    d.rectangle([x0 - 26, y0 - 26, x1 + 26, y1 + 26], fill=(120, 80, 50)); d.rectangle([x0 - 26, y0 - 26, x1 + 26, y1 + 26], outline=(80, 50, 30), width=6)
    d.rectangle([x0, y0, x1, y1], fill=(22, 34, 30))
    text(img, "AZTEC MARKET", 84, W / 2, y0 + 100, WHITE, u=1, shadow=False)
    note(img, "prices in cacao beans", W / 2 - 230, y0 + 190, ease(lt / 0.5), CYAN)
    for i, (item, price) in enumerate(sc["items"]):
        u = ease((lt - 0.4 - i * 1.4) / 0.4); y = y0 + 380 + i * 190
        if u <= 0: continue
        text(img, item, 76, x0 + 90, y, WHITE, anchor="lm", u=u, shadow=False)
        text(img, price, 76, x1 - 90, y, AMBER, anchor="rm", u=u, shadow=False)
        d = ImageDraw.Draw(img); f = F(76, "Black")
        a = x0 + 110 + d.textlength(item, font=f); b = x1 - 110 - d.textlength(price, font=f)
        for x in range(int(a), int(b), 26): d.ellipse([x - 4, y + 20, x + 4, y + 28], fill=(150, 170, 160))
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); ld = ImageDraw.Draw(lay)
    for k in range(5): cbean(ld, x0 + 140 + k * 230, y1 - 70, 0.55)
    img.paste(lay, (0, 0), lay)
    return img

def b_timeline(sc, lt, dur, t):
    img = space(t); d = ImageDraw.Draw(img)
    x0, x1, ay = 200, 1720, 620
    X = lambda ya: x0 + (x1 - x0) * (15000 - ya) / 15000
    text(img, "YEARS AGO", 54, W / 2, 140, DIM, w="Bold", u=1)
    d.line([(x0 - 40, ay), (x1 + 50, ay)], fill=(150, 170, 160), width=6)
    d.polygon([(x1 + 80, ay), (x1 + 46, ay - 18), (x1 + 46, ay + 18)], fill=(150, 170, 160))
    for v in range(15000, -1, -2500):
        x = X(v); d.line([(x, ay - 12), (x, ay + 12)], fill=(150, 170, 160), width=3)
        d.text((x, ay + 36), f"{v:,}" if v else "TODAY", font=F(28, "SemiBold"), fill=(160, 180, 170), anchor="mm")
    ev = [(14400, "BREAD", AMBER), (10000, "FARMING BEGINS", GREEN), (3600, "OLDEST CHEESE", CYAN)]
    for i, (v, lab, col) in enumerate(ev):
        u = ease((lt - 0.3 - i * 0.9) / 0.45)
        if u <= 0: continue
        x = X(v); p = (t + i * 0.3) % 1; rr = 14 + 40 * p
        d.ellipse([x - rr, ay - rr, x + rr, ay + rr], outline=lerpc(col, INKD, p), width=4)
        halo(img, x, ay, 30, col, 230); d = ImageDraw.Draw(img); d.ellipse([x - 13, ay - 13, x + 13, ay + 13], fill=WHITE)
        ly = ay - 150 - (120 if i == 1 else 0)
        d.line([(x, ay - 20), (x, ly + 34)], fill=col, width=3)
        pill(img, lab, 42, max(260, min(W - 260, x)), ly, fill=col, ink=INKD, u=u)
        text(img, f"~{v:,}" if i == 1 else f"{v:,}", 40, max(260, min(W - 260, x)), ly - 64, col, w="Bold", u=u)
    u = ease((lt - 2.2) / 0.6)
    if u > 0:
        xa, xb = X(14400), X(10000); by = ay + 130; xm = xa + (xb - xa) * eout(u)
        d.line([(xa, by), (xm, by)], fill=AMBER, width=6); d.line([(xa, by - 22), (xa, by + 22)], fill=AMBER, width=6)
        if u > 0.95: d.line([(xb, by - 22), (xb, by + 22)], fill=AMBER, width=6)
        text(img, "4,000+ YEARS", 58, (xa + xb) / 2, by + 66, AMBER, u=ease((u - 0.6) / 0.4))
    return img

BEATS = dict(cold=b_cold, chapter=b_chapter, text=b_text, counter=b_counter, stamp=b_stamp, recap=b_recap, outro=b_outro,
             sketch=b_sketch, hook=b_hook, triangle=b_triangle, field=b_field, truck=b_truck, bees=b_bees, menu=b_menu, timeline=b_timeline)
NOBLOOM = ()

# ---------------- narration & score (warm café pads + soft plucks) ----------------
voice, words, total = narrate(spec, lead=0.08, default_gap=0.42, tail=1.5)
n = len(voice); tt = np.arange(n) / SR; music = np.zeros(n, np.float32)
pads = [[146.83, 220.0, 293.66, 369.99], [123.47, 185.0, 246.94, 293.66], [130.81, 196.0, 261.63, 329.63], [110.0, 164.81, 220.0, 277.18]]
seg = 6.0
for i in range(int(total / seg) + 1):
    a, b = int(i * seg * SR), min(int((i + 1.4) * seg * SR), n)
    if a >= n: break
    lt = tt[a:b] - i * seg; env = np.clip(lt / 2.5, 0, 1) * np.clip((seg * 1.4 - lt) / 2.5, 0, 1)
    for f in pads[i % 4]: music[a:b] += (np.sin(2 * np.pi * f * lt) + 0.3 * np.sin(2 * np.pi * f * 1.004 * lt)) * env * 0.026
scale = [587.33, 659.25, 739.99, 880.0, 987.77, 1174.66]
for k in range(int(total * 1.0)):
    if k % 2 == 0: place(music, k * 0.5 * 2 + 0.25, tone(random.choice(scale), 0.8, decay=7, harm=(1, 2)), 0.017)
hook_hit(music, 0.35)
for ln in spec["lines"]:
    if ln["scene"]["type"] == "chapter": place(music, ln["_s"], tone(73.4, 1.2, decay=3, harm=(1, 2)), 0.25); whoosh(music, ln["_s"], 0.18)
    if ln["scene"]["type"] == "stamp": place(music, ln["_s"] + 0.5 + 0.25 * len(ln["scene"]["lines"]), tone(70, 0.4, decay=14, harm=(1, 2, 3)), 0.35)
for ln in spec["lines"][1:]: whoosh(music, ln["_s"], 0.06)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.35)

cur_ch = 0
for ln in spec["lines"]:
    if ln["scene"]["type"] == "chapter": cur_ch = ln["scene"]["ch"]
    ln["_ch"] = cur_ch
NCH = max(ln["_ch"] for ln in spec["lines"])
def _ts(x): x = int(x); return f"{x // 60}:{x % 60:02d}"
_chap = ["0:00 Intro"] + [f"{_ts(ln['_s'])} {ln['scene']['ch']}. {' '.join(w_.capitalize() for w_ in ln['scene']['title'].split())}" for ln in spec["lines"] if ln["scene"]["type"] == "chapter"]
_rc = [ln["_s"] for ln in spec["lines"] if ln["scene"]["type"] == "recap"]
if _rc: _chap.append(f"{_ts(_rc[0])} Recap")
open(work + "_chapters.txt", "w").write("\n".join(_chap) + "\n")

groups = caption_groups(words, 6)
def caption(img, t):
    gi, g = group_at(groups, words, t)
    if g is None: return
    d = ImageDraw.Draw(img); ws = [words[i][0] for i in g]; size = 46
    while d.textlength(" ".join(ws), font=F(size, "Bold")) > W - 400 and size > 30: size -= 2
    f = F(size, "Bold"); tw = d.textlength(" ".join(ws), font=f); x = (W - tw) / 2; y = 975
    d.rounded_rectangle([x - 28, y - 14, x + tw + 28, y + size + 18], 24, fill=INKD)
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2] + 0.05
        d.text((x, y), w, font=f, fill=AMBER if on else WHITE); x += d.textlength(w + " ", font=f)

def frame(t):
    ln = core.active_line(spec, t, lead=0.05) or spec["lines"][0]
    lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]; sc = ln["scene"]
    if t < 0.05: lt = 3.0                                                                       # frame 0 = full hook
    img = BEATS[sc["type"]](sc, lt, dur, t)
    if sc["type"] not in NOBLOOM: img = bloom(img, 0.3)
    d = ImageDraw.Draw(img)
    if ln["_ch"]: d.text((W - 60, 50), f"{ln['_ch']:02d} / {NCH:02d}", font=F(34, "Bold"), fill=AMBER, anchor="ra")
    d.rounded_rectangle([44, 40, 330, 92], 22, fill=INKD); d.text((62, 48), "SOUNDS FAKE  ?!", font=F(30, "Black"), fill=(230, 236, 230))
    caption(img, t)
    d.rectangle([0, H - 6, int(W * t / total), H], fill=AMBER)
    return img.tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        if sys.argv[3] == "smoke":
            for ln in spec["lines"]:
                for o in (0.0, 0.03, 0.1, 0.25, 0.5, 1.0, 2.0, 3.5):
                    if ln["_s"] + o < total: frame(ln["_s"] + o)
            for k in range(0, int(total), 3): frame(k + 0.5)
            print("smoke ok"); sys.exit(0)
        ts = [ln["_s"] + min(2.6, (ln["_se"] - ln["_s"]) * 0.7) for ln in spec["lines"]] if sys.argv[3] == "all" else [float(x) for x in sys.argv[3].split(",")]
        for tt_ in ts:
            Image.frombytes("RGB", (W, H), frame(float(tt_))).save(f"{work}_f{tt_:.1f}.png")
        print(f"total {total:.1f}s")
        for ln in spec["lines"]: print(f"{ln['_s']:7.1f} {ln['scene']['type']:10s} {ln['scene'].get('icon', '')} {ln['scene'].get('mode', '')}")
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
