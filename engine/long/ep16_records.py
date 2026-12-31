"""LONG-FORM (16:9, 1920x1080) — 'Sounds Fake: Deep Dive' ep16: ANIMAL RECORDS THAT SOUND FAKE.
Look: a night-time "record book" — deep navy-teal sky with slow gold dust, gold medal chapter cards (ribbon + ring),
clean glowing Inter type, crisp anti-aliased silhouettes (mite, crocodile, vulture & airliner, wood frog, Arctic tern,
godwit, beaked & bowhead whales, ocean quahog, common swift). Deep-sea variant for the whale / clam chapters,
icy variant for the frozen frog.
Based on engine/long/space_deep_dive.py (via the ep14 engine structure).
Usage: python3 engine/long/ep16_records.py spec.json out.mp4 [t1,t2,... preview]
       PART=i/n python3 ... spec.json out.mp4   (renders video-only part i of n, for parallel renders)
"""
import json, math, os, random, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import core
from core import narrate, write_audio, caption_groups, group_at, ease, eout, back, tone, place, hook_hit, whoosh, SR

W, H, FPS = 1920, 1080, 30
spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]
rng = np.random.default_rng(16); random.seed(16)
FD = os.environ.get("FONT_DIR", "/usr/share/fonts/opentype/inter/").rstrip("/") + "/"
_fc = {}
def F(s, w="Black"):
    k = (int(s), w)
    if k not in _fc: _fc[k] = ImageFont.truetype(f"{FD}InterDisplay-{w}.otf", int(s))
    return _fc[k]

BG = (10, 18, 30)
CREAM, GOLD, TEAL, CORAL, ICE, DIM, NAVY2 = (240, 242, 232), (255, 196, 72), (96, 214, 206), (240, 104, 80), (160, 220, 255), (130, 150, 172), (24, 40, 62)
INK = (10, 14, 22)

# ---------------- backgrounds ----------------
def lowf(h, w, cell, seed):
    r = np.random.default_rng(seed); s = r.random((h // cell + 2, w // cell + 2)).astype(np.float32)
    return np.asarray(Image.fromarray((s * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)).astype(np.float32) / 255
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
vig = np.clip(1 - (((xx - W * 0.5) / (W * 0.8)) ** 2 + ((yy - H * 0.42) / (H * 0.9)) ** 2), 0, 1) ** 1.3
def mkbg(base, tint, seed, grad=None):
    S = np.array(base, np.float32) * (0.45 + 0.95 * vig[..., None])
    if grad is not None: S = S * (1 - yy[..., None] / H * grad[0]) + yy[..., None] / H * np.array(grad[1], np.float32)
    S += (lowf(H, W, 220, seed) - 0.5)[..., None] * np.array(tint, np.float32)
    S += (lowf(H, W, 40, seed + 1) - 0.5)[..., None] * 5
    S += np.random.default_rng(seed).normal(0, 1.6, (H, W, 1)).astype(np.float32)
    return Image.fromarray(np.clip(S, 0, 255).astype(np.uint8))
SKY_BG = mkbg(BG, (10, 24, 34), 3)
SEA_BG = mkbg((8, 30, 48), (6, 22, 34), 5, grad=(0.85, (0, 2, 6)))
ICE_BG = mkbg((16, 28, 42), (12, 24, 36), 7)

def soft_dot(r, col, a=200):
    s = int(r * 4); m = Image.new("L", (s, s), 0); ImageDraw.Draw(m).ellipse([s / 2 - r, s / 2 - r, s / 2 + r, s / 2 + r], fill=a)
    m = m.filter(ImageFilter.GaussianBlur(r * 0.45)); sp = Image.new("RGBA", (s, s), col + (0,)); sp.putalpha(m); return sp
DUST = [(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(5, 20), rng.uniform(0.3, 1.0), rng.uniform(0, 6.28), int(rng.integers(0, 3))) for _ in range(30)]
STARS = [(rng.uniform(0, W), rng.uniform(0, H * 0.8), rng.uniform(0.8, 2.2), rng.uniform(0, 6.28)) for _ in range(140)]
_ds = {}
def dust_spr(r, kind):
    k = (int(r), kind)
    if k not in _ds: _ds[k] = soft_dot(int(r), [(255, 200, 90), (96, 200, 200), (200, 210, 255)][kind], 60)
    return _ds[k]
SNOW = [(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(2, 5), rng.uniform(20, 60), rng.uniform(0, 6.28)) for _ in range(110)]
MOTES = [(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(1.5, 4), rng.uniform(4, 14), rng.uniform(0, 6.28)) for _ in range(90)]

def bg(t, kind="sky"):
    if kind == "sea":
        img = SEA_BG.copy(); d = ImageDraw.Draw(img)
        for (x0, y0, r, sp, ph) in MOTES:
            x = (x0 + 20 * math.sin(t * 0.3 + ph)) % W; y = (y0 - sp * t) % H; c = int(70 + 30 * r)
            d.ellipse([x - r, y - r, x + r, y + r], fill=(c // 2, c, c + 20))
        return img
    if kind == "ice":
        img = ICE_BG.copy(); d = ImageDraw.Draw(img)
        for (x0, y0, r, sp, ph) in SNOW:
            x = (x0 + 30 * math.sin(t * 0.5 + ph)) % W; y = (y0 + sp * t) % H; c = int(150 + 60 * r / 5)
            d.ellipse([x - r, y - r, x + r, y + r], fill=(c, c + 10, min(255, c + 30)))
        return img
    img = SKY_BG.copy(); d = ImageDraw.Draw(img)
    for (x, y, r, ph) in STARS:
        c = int(90 + 60 * (0.5 + 0.5 * math.sin(t * 1.3 + ph))); d.ellipse([x - r, y - r, x + r, y + r], fill=(c, c, min(255, c + 30)))
    for (x0, y0, r, sp, ph, kind_) in DUST:
        x = (x0 + 14 * math.sin(t * 0.25 * sp + ph)) % W; y = (y0 - 9 * sp * t) % H
        s = dust_spr(r * (0.8 + 0.2 * math.sin(t + ph)), kind_); img.paste(s, (int(x - s.width / 2), int(y - s.height / 2)), s)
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
            if len(_glow) > 400: _glow.clear()
        c, m, ox, oy = _glow.get(k, (None, None, 0, 0))
        if c is not None:
            mm = m if uu >= 1 else m.point(lambda v: int(v * uu))
            img.paste(c, (int(x + ox), int(y + oy)), mm); d = ImageDraw.Draw(img)
    if shadow: d.text((x + 3, y + 4), s, font=f, fill=mix((0, 0, 0), BG, uu), anchor=anchor)
    d.text((x, y), s, font=f, fill=mix(col, BG, uu), anchor=anchor)

def pill(img, s, size, x, y, fill=GOLD, ink=INK, u=1.0):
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
    if key not in _spr:
        im = Image.new("RGBA", (w_ * SS, h_ * SS), (0, 0, 0, 0)); draw_fn(ImageDraw.Draw(im), SS)
        _spr[key] = im.resize((w_, h_), Image.LANCZOS)
        if len(_spr) > 2500: _spr.clear()
    return _spr[key]
def put(img, sp, cx, cy, rot=0.0, alpha=1.0):
    if rot: sp = sp.rotate(rot, resample=Image.BICUBIC, expand=True)
    if alpha < 1: sp = sp.copy(); sp.putalpha(sp.getchannel("A").point(lambda v: int(v * max(0, alpha))))
    img.paste(sp, (int(cx - sp.width / 2), int(cy - sp.height / 2)), sp)

def E(d, cx, cy, rx, ry, fill, s): d.ellipse([(cx - rx) * s, (cy - ry) * s, (cx + rx) * s, (cy + ry) * s], fill=fill)
def Ln(d, pts, fill, wd, s): d.line([(x * s, y * s) for x, y in pts], fill=fill, width=max(1, int(wd * s)), joint="curve")
def Pg(d, pts, fill, s): d.polygon([(x * s, y * s) for x, y in pts], fill=fill)
def bez(p0, p1, p2, n=14): return [((1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * p1[0] + u * u * p2[0], (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * p1[1] + u * u * p2[1]) for u in (i / n for i in range(n + 1))]

# ---------------- creatures ----------------
def mite(L, ph=0):
    ph = int(ph) % 4
    def dr(d, s):
        k = L / 100.0; cx, cy = 60 * k, 60 * k; sw = [-1, 1, -1, 1][ph] * 12
        for j, ang in enumerate((-60, -20, 20, 60)):
            for side in (-1, 1):
                a = math.radians(ang + (sw if (j + (side > 0)) % 2 else -sw))
                kx, ky = cx + 30 * k * math.sin(a), cy + side * 30 * k * math.cos(a)
                fx, fy = cx + 52 * k * math.sin(a * 1.2), cy + side * 50 * k * math.cos(a * 0.9)
                Ln(d, [(cx, cy), (kx, ky), (fx, fy)], (200, 40, 36), 4.2 * k, s)
        E(d, cx, cy, 30 * k, 26 * k, (214, 44, 38), s); E(d, cx - 6 * k, cy - 8 * k, 12 * k, 8 * k, (250, 120, 100), s)
        E(d, cx + 30 * k, cy, 8 * k, 8 * k, (190, 36, 32), s)
        for side in (-1, 1): Ln(d, [(cx + 34 * k, cy + side * 4 * k), (cx + 48 * k, cy + side * 12 * k)], (200, 40, 36), 3 * k, s)
    return sprite(("mite", int(L), ph), int(L * 1.2), int(L * 1.2), dr)

def croc(L, open_=0.0):
    oq = round(open_ * 12) / 12
    def dr(d, s):
        k = L / 100.0; hx, hy = 40 * k, 40 * k; ang = math.radians(28 * oq)
        rot = lambda x, y: (hx + (x - hx) * math.cos(ang) - (y - hy) * math.sin(ang), hy + (x - hx) * math.sin(ang) + (y - hy) * math.cos(ang))
        low = [(hx - 30 * k, hy), (hx + 120 * k, hy + 6 * k), (hx + 126 * k, hy + 14 * k), (hx + 110 * k, hy + 22 * k), (hx - 10 * k, hy + 30 * k), (hx - 34 * k, hy + 20 * k)]
        teeth_l = [(hx + (14 + i * 12) * k, hy + 6 * k) for i in range(9)]
        Pg(d, [rot(*p) for p in low], (78, 104, 58), s)
        Pg(d, [rot(*p) for p in [(hx - 20 * k, hy + 18 * k), (hx + 106 * k, hy + 16 * k), (hx + 100 * k, hy + 22 * k), (hx - 10 * k, hy + 28 * k)]], (196, 190, 140), s)
        for (x, y) in teeth_l: Pg(d, [rot(x - 4 * k, y), rot(x + 4 * k, y), rot(x, y - 9 * k)], (250, 246, 230), s)
        if oq > 0.05: Pg(d, [rot(hx - 24 * k, hy + 2 * k), rot(hx + 110 * k, hy + 6 * k), (hx + 110 * k, hy - 2 * k), (hx - 24 * k, hy - 2 * k)], (170, 70, 70), s)
        up = [(hx - 40 * k, hy - 26 * k), (hx - 6 * k, hy - 34 * k), (hx + 30 * k, hy - 26 * k), (hx + 118 * k, hy - 14 * k), (hx + 130 * k, hy - 6 * k), (hx + 124 * k, hy + 2 * k), (hx - 30 * k, hy + 2 * k), (hx - 44 * k, hy - 8 * k)]
        Pg(d, up, (88, 118, 64), s)
        for i in range(10): x = hx + (6 + i * 11.5) * k; Pg(d, [(x - 4 * k, hy + 1 * k), (x + 4 * k, hy + 1 * k), (x, hy + 11 * k)], (250, 246, 230), s)
        E(d, hx - 4 * k, hy - 34 * k, 12 * k, 9 * k, (100, 132, 72), s); E(d, hx - 2 * k, hy - 35 * k, 6 * k, 5 * k, (240, 200, 60), s); E(d, hx - 1 * k, hy - 35 * k, 1.8 * k, 4.6 * k, (20, 20, 10), s)
        E(d, hx + 122 * k, hy - 12 * k, 5 * k, 4 * k, (70, 96, 50), s)
        for i in range(6): E(d, hx + (20 + i * 15) * k, hy - 22 * k + i * 1.6 * k, 3.5 * k, 2.5 * k, (70, 96, 50), s)
    return sprite(("croc", int(L), oq), int(L * 1.75), int(L * 1.1), dr)

def plane(L):
    def dr(d, s):
        k = L / 100.0
        Pg(d, [(4 * k, 26 * k), (16 * k, 18 * k), (150 * k, 18 * k), (168 * k, 24 * k), (150 * k, 32 * k), (16 * k, 32 * k)], (214, 222, 232), s)
        Pg(d, [(4 * k, 26 * k), (2 * k, 2 * k), (14 * k, 2 * k), (34 * k, 20 * k)], (190, 200, 214), s)
        Pg(d, [(70 * k, 28 * k), (104 * k, 28 * k), (64 * k, 56 * k), (52 * k, 56 * k)], (170, 182, 200), s)
        E(d, 80 * k, 40 * k, 12 * k, 5 * k, (120, 132, 150), s)
        for i in range(12): E(d, (40 + i * 9) * k, 23 * k, 2 * k, 2 * k, (60, 80, 110), s)
        Pg(d, [(150 * k, 20 * k), (162 * k, 22 * k), (156 * k, 25 * k), (148 * k, 25 * k)], (60, 80, 110), s)
    return sprite(("plane", int(L)), int(L * 1.72), int(L * 0.6), dr)

def soar(L, kind="vulture", flap=0.0):
    """bird seen from below, wings spread. kind: vulture (broad, fingered) / swift (sickle)."""
    fq = round(flap * 8) / 8
    def dr(d, s):
        k = L / 100.0; cx, cy = 100 * k, 50 * k; lift = 14 * fq * k
        if kind == "vulture":
            col, pale = (70, 54, 40), (190, 170, 140)
            for side in (-1, 1):
                wing = [(cx, cy - 10 * k), (cx + side * 40 * k, cy - 16 * k - lift * 0.5), (cx + side * 80 * k, cy - 14 * k - lift)]
                for f_ in range(6):
                    fx = cx + side * (82 + f_ * 3) * k; fy = cy - 14 * k - lift + f_ * 6 * k
                    wing += [(fx + side * 12 * k, fy + 1 * k), (fx + side * 2 * k, fy + 5 * k)]
                wing += [(cx + side * 60 * k, cy + 18 * k - lift * 0.3), (cx + side * 20 * k, cy + 16 * k), (cx, cy + 12 * k)]
                Pg(d, wing, col, s)
                Pg(d, [(cx + side * 10 * k, cy - 6 * k), (cx + side * 70 * k, cy - 10 * k - lift * 0.9), (cx + side * 62 * k, cy - 2 * k - lift * 0.6), (cx + side * 12 * k, cy + 2 * k)], pale, s)
            E(d, cx, cy + 4 * k, 10 * k, 22 * k, col, s)
            Pg(d, [(cx - 12 * k, cy + 22 * k), (cx + 12 * k, cy + 22 * k), (cx + 9 * k, cy + 38 * k), (cx - 9 * k, cy + 38 * k)], col, s)
            E(d, cx, cy - 22 * k, 5 * k, 7 * k, (200, 180, 160), s); Ln(d, [(cx, cy - 18 * k), (cx, cy - 6 * k)], (200, 180, 160), 5 * k, s)
            E(d, cx, cy - 6 * k, 10 * k, 5 * k, (230, 220, 200), s)
        else:
            col = (34, 30, 30)
            for side in (-1, 1):
                pts = bez((cx, cy - 4 * k), (cx + side * 50 * k, cy - 22 * k - lift), (cx + side * 96 * k, cy + 18 * k - lift * 0.4))
                pts += bez((cx + side * 96 * k, cy + 18 * k - lift * 0.4), (cx + side * 50 * k, cy - 4 * k - lift * 0.6), (cx, cy + 8 * k))
                Pg(d, pts, col, s)
            E(d, cx, cy + 4 * k, 7 * k, 16 * k, col, s); E(d, cx, cy - 10 * k, 6 * k, 6 * k, col, s)
            Pg(d, [(cx - 7 * k, cy + 16 * k), (cx + 7 * k, cy + 16 * k), (cx + 9 * k, cy + 34 * k), (cx, cy + 24 * k), (cx - 9 * k, cy + 34 * k)], col, s)
            E(d, cx, cy - 8 * k, 3 * k, 2 * k, (200, 196, 186), s)
    return sprite(("soar", kind, int(L), fq), int(L * 2), int(L * 1.0), dr)

def bird(L, kind="tern", flap=0.0):
    """side view facing right. kind: tern / godwit."""
    fq = round(flap * 8) / 8
    def dr(d, s):
        k = L / 100.0; cx, cy = 60 * k, 52 * k
        if kind == "tern": body, wingc, cap, bill = (236, 240, 244), (196, 206, 216), (20, 20, 24), (226, 54, 40)
        else: body, wingc, cap, bill = (190, 150, 104), (140, 106, 70), (150, 114, 76), (200, 120, 110)
        tip = (cx - 30 * k, cy - 46 * k * fq) if fq >= 0 else (cx - 30 * k, cy - 46 * k * fq)
        # far wing (darker)
        Pg(d, [(cx + 6 * k, cy - 2 * k), (cx - 14 * k, cy - 2 * k), (tip[0] + 10 * k, tip[1] * 0.85 + cy * 0.15 - 4 * k)], mix(wingc, (0, 0, 0), 0.7), s)
        if kind == "tern":
            Pg(d, [(cx - 30 * k, cy), (cx - 64 * k, cy - 8 * k), (cx - 40 * k, cy + 2 * k), (cx - 66 * k, cy + 6 * k), (cx - 30 * k, cy + 6 * k)], body, s)
        else:
            Pg(d, [(cx - 30 * k, cy - 2 * k), (cx - 50 * k, cy), (cx - 30 * k, cy + 7 * k)], (120, 90, 60), s)
            for i in range(3): Ln(d, [(cx - 34 * k, cy + 1 * k + i * 2 * k), (cx - 48 * k, cy + 1 * k + i * 2 * k)], (240, 230, 210), 1 * k, s)
        E(d, cx, cy, 34 * k, 10 * k, body, s); E(d, cx + 34 * k, cy - 6 * k, 10 * k, 9 * k, body, s)
        if kind == "tern":
            Pg(d, [(cx + 24 * k, cy - 10 * k), (cx + 36 * k, cy - 16 * k), (cx + 44 * k, cy - 8 * k), (cx + 30 * k, cy - 6 * k)], cap, s)
            Pg(d, [(cx + 42 * k, cy - 8 * k), (cx + 62 * k, cy - 4 * k), (cx + 42 * k, cy - 2 * k)], bill, s)
        else:
            Ln(d, [(cx + 42 * k, cy - 6 * k), (cx + 66 * k, cy - 6 * k), (cx + 82 * k, cy - 12 * k)], bill, 3 * k, s)
            Ln(d, [(cx + 66 * k, cy - 6 * k), (cx + 82 * k, cy - 12 * k)], (40, 30, 30), 2 * k, s)
            Ln(d, [(cx - 6 * k, cy + 8 * k), (cx - 30 * k, cy + 14 * k)], (60, 60, 60), 2 * k, s)
        E(d, cx + 36 * k, cy - 8 * k, 2.2 * k, 2.2 * k, (10, 10, 10), s)
        Pg(d, [(cx + 10 * k, cy - 4 * k), (cx - 18 * k, cy - 4 * k), tip], wingc, s)
        Ln(d, [(cx + 10 * k, cy - 4 * k), tip], mix(wingc, (255, 255, 255), 0.6), 1.2 * k, s)
    return sprite(("bird", kind, int(L), fq), int(L * 1.5), int(L * 1.1), dr)

def wflap(t, sp=6): return math.sin(t * sp)

def frog(L, frost=0.0):
    fq = round(frost * 10) / 10
    def dr(d, s):
        k = L / 100.0
        body, dark, belly = (170, 120, 74), (70, 46, 30), (224, 210, 170)
        if fq > 0:
            body = mix((200, 228, 250), body, fq * 0.8); dark = mix((120, 160, 200), dark, fq * 0.8); belly = mix((230, 244, 255), belly, fq * 0.8)
        Pg(d, [(20 * k, 80 * k), (8 * k, 92 * k), (40 * k, 96 * k), (56 * k, 86 * k)], dark, s)                     # back foot
        E(d, 52 * k, 62 * k, 40 * k, 26 * k, body, s); E(d, 34 * k, 66 * k, 22 * k, 22 * k, body, s)              # body + thigh
        Ln(d, [(28 * k, 72 * k), (22 * k, 84 * k), (44 * k, 90 * k)], dark, 3 * k, s)
        E(d, 86 * k, 50 * k, 18 * k, 15 * k, body, s); E(d, 60 * k, 78 * k, 26 * k, 10 * k, belly, s)
        Pg(d, [(76 * k, 46 * k), (96 * k, 42 * k), (102 * k, 52 * k), (78 * k, 56 * k)], dark, s)                 # eye mask
        E(d, 84 * k, 40 * k, 7 * k, 7 * k, (40, 30, 20), s); E(d, 86 * k, 38 * k, 2.4 * k, 2.4 * k, (250, 240, 220), s)
        Ln(d, [(74 * k, 70 * k), (80 * k, 88 * k), (92 * k, 92 * k)], body, 6 * k, s)                             # front leg
        for i in range(4): E(d, (40 + i * 12) * k, (48 - (i % 2) * 4) * k, 3 * k, 2 * k, dark, s)
        if fq > 0.3:
            for (x, y, r) in ((40, 50, 5), (66, 44, 4), (90, 56, 3), (28, 64, 4), (58, 70, 3)):
                Ln(d, [(x * k - r * k, y * k), (x * k + r * k, y * k)], (255, 255, 255), 1.2 * k, s); Ln(d, [(x * k, y * k - r * k), (x * k, y * k + r * k)], (255, 255, 255), 1.2 * k, s)
    return sprite(("frog", int(L), fq), int(L * 1.1), int(L), dr)

def heart(L, col=CORAL):
    def dr(d, s):
        k = L / 100.0
        E(d, 30 * k, 34 * k, 24 * k, 24 * k, col, s); E(d, 70 * k, 34 * k, 24 * k, 24 * k, col, s)
        Pg(d, [(8 * k, 42 * k), (92 * k, 42 * k), (50 * k, 92 * k)], col, s)
        E(d, 28 * k, 28 * k, 8 * k, 6 * k, mix((255, 255, 255), col, 0.5), s)
    return sprite(("heart", int(L), col), int(L), int(L), dr)

def whale(L, kind="beaked"):
    def dr(d, s):
        k = L / 100.0
        if kind == "beaked":
            col, belly = (110, 120, 128), (170, 176, 178)
            top = bez((6 * k, 30 * k), (30 * k, 14 * k), (90 * k, 18 * k)) + bez((90 * k, 18 * k), (140 * k, 22 * k), (176 * k, 30 * k))
            bot = bez((176 * k, 34 * k), (120 * k, 52 * k), (40 * k, 44 * k)) + bez((40 * k, 44 * k), (14 * k, 40 * k), (6 * k, 34 * k))
            Pg(d, top + bot, col, s)
            Pg(d, [(176 * k, 30 * k), (192 * k, 31 * k), (176 * k, 35 * k)], belly, s)
            Pg(d, [(60 * k, 19 * k), (52 * k, 6 * k), (74 * k, 18 * k)], col, s)
            Pg(d, [(8 * k, 30 * k), (-2 * k + 6 * k, 18 * k), (16 * k, 30 * k), (2 * k, 44 * k)], col, s)
            Pg(d, [(120 * k, 40 * k), (108 * k, 54 * k), (128 * k, 42 * k)], mix(col, (0, 0, 0), 0.8), s)
            E(d, 162 * k, 30 * k, 2 * k, 2 * k, (20, 20, 20), s)
            for i in range(5): Ln(d, [((40 + i * 22) * k, (26 + i % 2 * 6) * k), ((52 + i * 22) * k, (24 + i % 2 * 6) * k)], (200, 206, 210), 1 * k, s)
        else:  # bowhead: huge arched head, no dorsal fin
            col, chin = (52, 60, 74), (224, 226, 222)
            top = bez((4 * k, 40 * k), (40 * k, 26 * k), (96 * k, 22 * k)) + bez((96 * k, 22 * k), (130 * k, 6 * k), (186 * k, 40 * k))
            bot = bez((186 * k, 46 * k), (160 * k, 74 * k), (110 * k, 66 * k)) + bez((110 * k, 66 * k), (40 * k, 62 * k), (4 * k, 44 * k))
            Pg(d, top + bot, col, s)
            Pg(d, bez((116 * k, 40 * k), (150 * k, 22 * k), (184 * k, 44 * k)) + [(184 * k, 46 * k), (120 * k, 44 * k)], mix(col, (0, 0, 0), 0.6), s)  # mouth line
            Pg(d, bez((150 * k, 62 * k), (172 * k, 56 * k), (184 * k, 46 * k)) + [(160 * k, 66 * k)], chin, s)
            Pg(d, [(6 * k, 40 * k), (-2 * k + 4 * k, 24 * k), (18 * k, 40 * k), (2 * k, 58 * k)], col, s)
            Pg(d, [(110 * k, 58 * k), (92 * k, 76 * k), (120 * k, 62 * k)], mix(col, (0, 0, 0), 0.7), s)
            E(d, 128 * k, 46 * k, 2.5 * k, 2.5 * k, (210, 210, 200), s)
    return sprite(("whale", kind, int(L)), int(L * 1.95), int(L * (0.6 if kind == "beaked" else 0.8)), dr)

def harpoon(L):
    def dr(d, s):
        k = L / 100.0
        Pg(d, [(4 * k, 12 * k), (70 * k, 12 * k), (70 * k, 28 * k), (4 * k, 28 * k)], (120, 110, 96), s)
        Pg(d, [(70 * k, 8 * k), (96 * k, 20 * k), (70 * k, 32 * k)], (150, 140, 120), s)
        for i in range(4): Ln(d, [((12 + i * 14) * k, 12 * k), ((12 + i * 14) * k, 28 * k)], (90, 80, 70), 1.4 * k, s)
        Pg(d, [(4 * k, 12 * k), (10 * k, 6 * k), (14 * k, 14 * k), (6 * k, 20 * k), (12 * k, 28 * k), (4 * k, 34 * k)], (100, 90, 78), s)
        E(d, 40 * k, 16 * k, 14 * k, 2 * k, (190, 180, 160), s)
    return sprite(("harp", int(L)), int(L), int(L * 0.4), dr)

def clam(L, rings=0):
    rq = int(rings)
    def dr(d, s):
        k = L / 100.0; cx, cy = 50 * k, 82 * k
        d.chord([(cx - 46 * k) * s, (cy - 72 * k) * s, (cx + 46 * k) * s, (cy + 14 * k) * s], 180, 360, fill=(84, 58, 40))
        Pg(d, [(cx - 46 * k, cy - 29 * k), (cx + 46 * k, cy - 29 * k), (cx + 40 * k, cy - 10 * k), (cx - 40 * k, cy - 10 * k)], (84, 58, 40), s)
        E(d, cx - 8 * k, cy - 74 * k, 10 * k, 6 * k, (120, 90, 60), s)
        for i in range(rq):
            u = 1 - i / max(rq, 1) * 0.88
            d.arc([(cx - 46 * k * u) * s, (cy - 72 * k * u - 12 * k * (1 - u)) * s, (cx + 46 * k * u) * s, (cy + 14 * k * u - 12 * k * (1 - u)) * s],
                  190, 350, fill=(140, 104, 70) if i % 5 else (190, 150, 100), width=max(1, int(1.2 * k * s)))
    return sprite(("clam", int(L), rq), int(L), int(L), dr)

def mountain(img, x0, x1, ybase, ytop, col=(60, 76, 100)):
    d = ImageDraw.Draw(img); mx = (x0 + x1) / 2
    d.polygon([(x0, ybase), (mx - 60, ytop + 60), (mx, ytop), (mx + 90, ytop + 110), (x1, ybase)], fill=col)
    d.polygon([(mx - 60, ytop + 60), (mx, ytop), (mx + 90, ytop + 110), (mx + 40, ytop + 80), (mx, ytop + 110), (mx - 30, ytop + 70)], fill=(226, 234, 244))

# ---------------- generic beats ----------------
def b_cold(sc, lt, dur, t):
    img = bg(t); size = sc.get("size", 124)
    for i, s in enumerate(sc["lines"]):
        text(img, s, size, W / 2, 360 + i * size * 1.2, GOLD if i == 1 else CREAM, glow=i == 1, u=1.0 if i == 0 else ease((lt - 0.4) / 0.4))
    for k_ in range(4):
        x = (lt * 220 + k_ * 480) % (W + 300) - 150; put(img, bird(120, "tern", wflap(t + k_, 7)), x, 860 + 30 * math.sin(t + k_))
    if "sub" in sc: pill(img, sc["sub"], 40, W / 2, 700, u=ease((lt - 0.8) / 0.4))
    return img

def medal(img, cx, cy, R, u):
    d = ImageDraw.Draw(img)
    for side in (-1, 1):
        d.polygon([(cx + side * R * 0.2, cy + R * 0.6), (cx + side * R * 0.62, cy + R * 1.18), (cx + side * R * 0.42, cy + R * 1.1), (cx + side * R * 0.3, cy + R * 1.3), (cx - side * R * 0.12, cy + R * 0.7)],
                  fill=mix(CORAL if side < 0 else TEAL, BG, u))
    halo(img, cx, cy, R * 1.1, (120, 90, 20), 90); d = ImageDraw.Draw(img)
    d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=mix((40, 34, 20), BG, u), outline=mix(GOLD, BG, u), width=14)
    d.ellipse([cx - R + 26, cy - R + 26, cx + R - 26, cy + R - 26], outline=mix((150, 110, 40), BG, u), width=3)

def b_chapter(sc, lt, dur, t):
    img = bg(t); u = back(lt / 0.45); uu = min(1, max(0, u))
    medal(img, W / 2, 350, 190 * (0.85 + 0.15 * uu), uu)
    text(img, f"{sc['ch']:02d}", int(190 * (0.85 + 0.15 * uu)), W / 2, 342, GOLD, glow=True, u=uu)
    text(img, sc["title"], 86, W / 2, 700, CREAM, u=ease((lt - 0.3) / 0.4))
    if "sub" in sc: text(img, sc["sub"], 42, W / 2, 782, TEAL, w="SemiBold", u=ease((lt - 0.6) / 0.4))
    p = eout(lt / 0.8); d = ImageDraw.Draw(img); d.line([(W / 2 - 560 * p, 850), (W / 2 + 560 * p, 850)], fill=NAVY2, width=3)
    return img

def b_text(sc, lt, dur, t):
    img = bg(t); size = sc.get("size", 100)
    for i, s in enumerate(sc["lines"]):
        acc = str(i) in sc.get("accent", {})
        text(img, s, size, W / 2, sc.get("y", 420) + i * size * 1.3, GOLD if acc else CREAM, glow=acc, u=ease((lt - i * 0.35) / 0.4))
    return img

def b_counter(sc, lt, dur, t):
    img = bg(t)
    v = sc["from"] + (sc["to"] - sc["from"]) * eout((lt - 0.2) / max(0.6, sc.get("secs", 2.0)))
    s = sc.get("prefix", "") + fmtnum(v, sc) + sc.get("suffix", "")
    text(img, s, sc.get("size", 210), W / 2, 420, GOLD, glow=lt > 0.2 + sc.get("secs", 2.0), u=ease(lt / 0.3), maxw=W - 160)
    text(img, sc["label"], 62, W / 2, 620, CREAM, u=ease((lt - 0.3) / 0.4))
    if "note" in sc: text(img, sc["note"], 40, W / 2, 705, TEAL, w="SemiBold", u=ease((lt - 0.9) / 0.4))
    return img

def b_recap(sc, lt, dur, t):
    img = bg(t)
    text(img, sc.get("title", "QUICK RECAP"), 90, W / 2, 160, GOLD, glow=True)
    st = sc.get("start", 0); n = len(sc["items"])
    for i, s in enumerate(sc["items"]):
        u = ease((lt - 0.3 - i * (dur - 1.0) / n) / 0.3); y = 330 + i * 120
        if u <= 0: continue
        text(img, f"{st + i + 1:02d}", 60, 520, y, GOLD, anchor="rm", u=u)
        text(img, s, 60, 580, y, CREAM, anchor="lm", u=u, maxw=1180)
    return img

def b_outro(sc, lt, dur, t):
    img = bg(t); d = ImageDraw.Draw(img)
    text(img, sc.get("q", "WHICH ONE SOUNDED THE MOST FAKE?"), 74, W / 2, 300, CREAM)
    click = sc.get("click_at", 1.6); on = ease((lt - click) / 0.25); cx, cy, w_, h_ = W / 2, 560, 300, 130
    d.rounded_rectangle([cx - w_ / 2, cy - h_ / 2, cx + w_ / 2, cy + h_ / 2], h_ // 2, fill=GOLD if on > 0.5 else NAVY2, outline=CREAM, width=6)
    kx = cx - w_ / 2 + h_ / 2 + (w_ - h_) * on; d.ellipse([kx - h_ / 2 + 16, cy - h_ / 2 + 16, kx + h_ / 2 - 16, cy + h_ / 2 - 16], fill=CREAM)
    text(img, "FAKE", 64, cx - w_ / 2 - 130, cy, CREAM if on < 0.5 else (70, 86, 104)); text(img, "TRUE", 64, cx + w_ / 2 + 130, cy, GOLD if on >= 0.5 else (70, 86, 104), glow=on >= 0.5)
    pill(img, "SUBSCRIBE · NEW DEEP DIVE EVERY TUE & FRI", 42, W / 2, 780, fill=CORAL, ink=CREAM, u=ease((lt - click - 0.4) / 0.4))
    return img

# ---------------- 1. mite ----------------
def concrete(img, y=760):
    d = ImageDraw.Draw(img); d.rectangle([0, y, W, H], fill=(96, 98, 104)); r = random.Random(3)
    for k_ in range(500): x, yy_ = r.uniform(0, W), r.uniform(y + 4, H); s = r.uniform(1, 4); c = r.randint(80, 130); d.ellipse([x - s, yy_ - s, x + s, yy_ + s], fill=(c, c, c + 6))
    d.rectangle([0, y - 4, W, y + 2], fill=(130, 132, 138))
def b_mite(sc, lt, dur, t):
    img = bg(t); m = sc.get("mode"); d = ImageDraw.Draw(img)
    if m == "intro":
        concrete(img)
        halo(img, 700, 520, 260, (120, 40, 30), 90)
        put(img, mite(380, int(t * 14)), 700 + 20 * math.sin(t * 2), 520)
        u = ease((lt - 0.8) / 0.5)
        if u > 0:
            def seed_(d2, s): E(d2, 60, 30, 56, 26, (236, 222, 186), s); E(d2, 46, 22, 20, 8, (250, 244, 226), s)
            put(img, sprite(("sesame",), 120, 60, seed_).resize((330, 165), Image.LANCZOS), 1420, 520, rot=12, alpha=u)
            text(img, "A SESAME SEED", 44, 1420, 660, CREAM, w="Bold", u=u); text(img, "(about the same size)", 32, 1420, 712, DIM, w="SemiBold", u=u)
        pill(img, "PARATARSOTOMUS MACROPALPIS", 42, W / 2, 170, fill=CORAL, ink=CREAM, u=ease((lt - 0.2) / 0.4))
        return img
    # bars: body lengths per second
    rows = [("FASTEST HUMANS", 6, DIM), ("TIGER BEETLE (OLD RECORD)", 122, TEAL), ("THIS MITE", 322, CORAL)]
    text(img, "BODY LENGTHS PER SECOND", 56, W / 2, 170, CREAM, u=ease(lt / 0.4))
    x0, x1 = 160, 1560
    for i, (lab, v, col) in enumerate(rows):
        at = 0.4 + i * 1.6; p = eout((lt - at) / 1.2); y = 340 + i * 220
        if lt < at: continue
        text(img, lab, 40, x0, y - 62, col if i == 2 else CREAM, w="Bold", anchor="lm", u=ease((lt - at) / 0.3))
        wv = max(14, (x1 - x0) * v / 322 * p); d = ImageDraw.Draw(img)
        d.rounded_rectangle([x0, y - 30, x0 + wv, y + 30], 30, fill=col)
        text(img, f"{int(round(v * p))}", 70, x0 + wv + 30, y, col, anchor="lm", glow=i == 2 and p > 0.97)
        if i == 2: put(img, mite(90, int(t * 16)), x0 + wv - 40, y, rot=-90)
    return img

# ---------------- 2. crocodile ----------------
def b_croc(sc, lt, dur, t):
    img = bg(t); m = sc.get("mode"); d = ImageDraw.Draw(img)
    if m in ("jaws", "snap"):
        if m == "jaws": op = 0.5 + 0.5 * math.sin(lt * 1.2)
        else: op = 1.0 if lt < 0.6 else max(0.0, 1 - (lt - 0.6) / 0.12)
        d.rectangle([0, 760, W, H], fill=(18, 44, 52))
        for k_ in range(26): wx = (k_ * 80 + t * 30) % W; d.arc([wx - 40, 750, wx + 40, 780], 200, 340, fill=(60, 110, 120), width=3)
        shake = 10 * math.sin(lt * 60) * max(0, 1 - (lt - 0.72) / 0.4) if (m == "snap" and lt > 0.72) else 0
        put(img, croc(520, op), W / 2 - 40 + shake, 560)
        for s in sc.get("lines", []): pill(img, s, 48, W / 2, 170, fill=GOLD, u=ease((lt - 0.3) / 0.4))
        if m == "snap" and lt > 0.72: halo(img, W / 2 + 300, 540, 90, (255, 220, 140), int(200 * max(0, 1 - (lt - 0.72) / 0.5)))
        return img
    rows = [("YOUR BACK TEETH", 890, DIM), ("LION · HYENA · TIGER", 4450, TEAL), ("SALTWATER CROCODILE", 16460, GOLD)]
    text(img, "BITE FORCE (NEWTONS)", 56, W / 2, 170, CREAM, u=ease(lt / 0.4))
    x0, x1 = 160, 1500
    for i, (lab, v, col) in enumerate(rows):
        at = 0.3 + i * 1.4; p = eout((lt - at) / 1.1); y = 340 + i * 220
        if lt < at: continue
        text(img, lab, 40, x0, y - 62, CREAM, w="Bold", anchor="lm", u=ease((lt - at) / 0.3))
        wv = max(14, (x1 - x0) * v / 16460 * p); d = ImageDraw.Draw(img); d.rounded_rectangle([x0, y - 30, x0 + wv, y + 30], 30, fill=col)
        text(img, f"{int(round(v * p)):,}", 64, x0 + wv + 30, y, col, anchor="lm")
    if lt > 4.4: pill(img, "≈ 18× YOUR BITE  ·  ≈ 4× A LION", 44, W / 2, 940 - 40, fill=GOLD, u=ease((lt - 4.4) / 0.4))
    return img

# ---------------- 3. vulture ----------------
def alt_axis(img, x, ybase, ytop, maxm, marks, u=1.0):
    d = ImageDraw.Draw(img); d.line([(x, ybase), (x, ytop)], fill=mix(DIM, BG, u), width=4)
    for mv in marks:
        y = ybase - (ybase - ytop) * mv / maxm; d.line([(x - 14, y), (x + 14, y)], fill=mix(DIM, BG, u), width=3)
        d.text((x - 26, y), f"{mv // 1000} km", font=F(28, "SemiBold"), fill=mix(DIM, BG, u), anchor="rm")
def b_vulture(sc, lt, dur, t):
    m = sc.get("mode"); img = bg(t); d = ImageDraw.Draw(img)
    if m == "plane":
        for k_ in range(6):
            cx_ = (k_ * 420 - t * 40) % (W + 600) - 300; d.ellipse([cx_ - 160, 820 + k_ % 2 * 40, cx_ + 160, 900 + k_ % 2 * 40], fill=(30, 44, 64))
        put(img, plane(520), W / 2 + 20 * math.sin(t * 0.6), 500 + 8 * math.sin(t))
        p = eout((lt - 0.4) / 1.6); text(img, f"{int(11300 * p):,} m", 120, W / 2, 230, GOLD, glow=p > 0.97, u=ease(lt / 0.3))
        pill(img, "29 NOV 1973 · OVER ABIDJAN, IVORY COAST", 40, W / 2, 900 - 60, u=ease((lt - 0.8) / 0.4))
        return img
    if m == "hit":
        jit = 6 * math.sin(lt * 50) * max(0, 1 - (lt - 0.6) / 0.6) if lt > 0.6 else 0
        put(img, plane(620), W / 2 + jit, 520)
        if lt > 0.55:
            q = min(1, (lt - 0.55) / 0.4); halo(img, W / 2 - 60, 540, 70, (255, 200, 120), int(220 * (1 - q * 0.6)))
            r = random.Random(4)
            for k_ in range(14):
                a = r.uniform(0, 6.28); rr = 40 + 260 * q * r.uniform(0.5, 1)
                x, y = W / 2 - 60 + rr * math.cos(a), 540 + rr * math.sin(a) * 0.6 + 120 * q * q
                put(img, sprite(("feather",), 40, 14, lambda d2, s: E(d2, 20, 7, 18, 5, (150, 120, 90), s)), x, y, rot=math.degrees(a) + lt * 200, alpha=1 - q * 0.5)
        pill(img, "ENGINE SHUT DOWN · PLANE LANDED SAFELY", 42, W / 2, 860, fill=TEAL, u=ease((lt - 1.6) / 0.4))
        return img
    if m == "bird":
        halo(img, W / 2, 470, 300, (90, 70, 40), 80)
        put(img, soar(900, "vulture", 0.25 * math.sin(t * 0.8)), W / 2, 460 + 10 * math.sin(t * 0.7))
        for s in sc.get("lines", []): text(img, s, 96, W / 2, 820, GOLD, glow=True, u=ease((lt - 0.6) / 0.4))
        return img
    # scale
    base, top, maxm = 960, 160, 12000; Y = lambda mm: base - (base - top) * mm / maxm
    alt_axis(img, 170, base, top, maxm, [0, 3000, 6000, 9000, 12000], u=ease(lt / 0.3))
    mountain(img, 280, 1220, base, Y(8849))
    text(img, "EVEREST · 8,849 m", 38, 750, Y(8849) - 50, CREAM, w="Bold", u=ease((lt - 0.3) / 0.4))
    p = eout((lt - 0.6) / 1.8); vy = Y(11300 * p) if p > 0 else base
    d = ImageDraw.Draw(img); d.line([(260, Y(11300)), (1820, Y(11300))], fill=mix(GOLD, BG, ease((lt - 2.2) / 0.4)), width=3)
    put(img, soar(240, "vulture", 0.2 * math.sin(t)), 1340, vy)
    put(img, plane(180), 1720, Y(10600) + 6 * math.sin(t), alpha=ease((lt - 2.4) / 0.5))
    text(img, "11,300 m", 64, 1340, Y(11300) - 80, GOLD, glow=True, u=ease((lt - 2.2) / 0.4))
    pill(img, "+ ~2.5 km ABOVE THE SUMMIT", 40, 1400, 760, fill=GOLD, u=ease((lt - 3.0) / 0.4))
    return img

# ---------------- 4. wood frog ----------------
def b_frog(sc, lt, dur, t):
    m = sc.get("mode")
    if m == "intro":
        img = bg(t, "ice"); d = ImageDraw.Draw(img)
        d.polygon([(0, 800)] + [(x, 800 + 14 * math.sin(x / 150)) for x in range(0, W + 40, 40)] + [(W, H), (0, H)], fill=(110, 84, 58))
        r = random.Random(6)
        for k_ in range(60): x = r.uniform(0, W); y = r.uniform(790, 900); d.ellipse([x - 30, y - 10, x + 30, y + 10], fill=[(150, 90, 40), (180, 120, 50), (120, 70, 36)][k_ % 3])
        put(img, frog(460), W / 2, 640)
        pill(img, "THE WOOD FROG · ALASKA", 44, W / 2, 170, fill=ICE, u=ease((lt - 0.3) / 0.4))
        return img
    if m == "freeze":
        img = bg(t, "ice"); p = eout((lt - 0.2) / 2.0)
        halo(img, 720, 540, 300, (80, 130, 190), int(60 + 80 * p))
        put(img, frog(560, p), 720, 540)
        text(img, f"{int(60 * p)}%", 200, 1450, 450, ICE, glow=p > 0.97); text(img, "OF ITS BODY", 56, 1450, 600, CREAM); text(img, "FROZEN SOLID", 56, 1450, 670, ICE, w="Bold")
        return img
    if m == "heart":
        img = bg(t, "ice"); d = ImageDraw.Draw(img)
        put(img, frog(380, 1.0), 520, 560)
        beat = 1.0 + (0.12 * max(0, math.sin(lt * 8)) if lt < 1.4 else 0); stop = ease((lt - 1.4) / 0.4)
        hc = mix((120, 150, 180), CORAL, stop); put(img, heart(int(240 * beat), hc), 1180, 440)
        x0, x1, y = 1460, 1840, 440
        pts = []
        for i in range(120):
            x = x0 + (x1 - x0) * i / 119; ph = (i / 119 * 3 + lt * 1.5) % 1
            spike = (math.exp(-((ph - 0.5) / 0.03) ** 2) * 90) if (lt < 1.4 or x < x0 + (x1 - x0) * (1 - stop)) else 0
            pts.append((x, y - spike))
        d.line(pts, fill=mix(CORAL, ICE, stop), width=5)
        text(img, "NO HEARTBEAT", 66, 1300, 700, CREAM, u=ease((lt - 1.5) / 0.4)); text(img, "NO BREATHING", 66, 1300, 790, ICE, u=ease((lt - 2.0) / 0.4))
        return img
    if m == "thermo":
        img = bg(t, "ice"); d = ImageDraw.Draw(img); cx, top, bot = 520, 220, 760; p = eout((lt - 0.2) / 1.6)
        d.rounded_rectangle([cx - 44, top, cx + 44, bot], 44, fill=(40, 56, 74)); d.ellipse([cx - 80, bot - 40, cx + 80, bot + 120], fill=(40, 56, 74))
        lvl = top + 60 + (bot - top - 60) * (0.15 + 0.75 * p)
        d.rounded_rectangle([cx - 22, lvl, cx + 22, bot + 10], 22, fill=ICE); d.ellipse([cx - 58, bot - 18, cx + 58, bot + 98], fill=ICE)
        for k_ in range(9): y = top + 60 + k_ * (bot - top - 60) / 8; d.line([(cx + 52, y), (cx + 78, y)], fill=DIM, width=3)
        text(img, f"{int(round(10 - 28 * p))} °C", 110, cx, 120, ICE, glow=p > 0.97)
        q = eout((lt - 1.4) / 1.8); days = int(218 * q)
        text(img, f"{days}", 200, 1320, 420, CREAM, glow=q > 0.97, u=ease((lt - 1.4) / 0.3)); text(img, "DAYS FROZEN", 60, 1320, 570, ICE, u=ease((lt - 1.4) / 0.3))
        text(img, "≈ 7 MONTHS · AND IT SURVIVES", 44, 1320, 660, CREAM, w="Bold", u=ease((lt - 3.0) / 0.4))
        return img
    # thaw
    p = ease((lt - 3.0) / 1.4)
    img = bg(t, "ice") if p < 0.5 else bg(t)
    d = ImageDraw.Draw(img)
    if p > 0: d.rectangle([0, 820, W, H], fill=mix((70, 120, 60), (110, 84, 58), p))
    hop = 0 if lt < 4.6 else 140 * abs(math.sin((lt - 4.6) * 3))
    put(img, frog(420, 1 - p), 600 + max(0, lt - 4.6) * 160, 640 - hop)
    r = random.Random(9)
    for k_ in range(24):
        x, y = 1180 + r.uniform(0, 520), 300 + r.uniform(0, 360); s = 10 + r.uniform(0, 8)
        d.ellipse([x - s, y - s, x + s, y + s], fill=mix((255, 220, 120), BG, ease((lt - 0.4 - k_ * 0.06) / 0.3)))
    text(img, "GLUCOSE", 80, 1440, 220, GOLD, glow=True, u=ease((lt - 0.3) / 0.4)); text(img, "= NATURAL ANTIFREEZE", 48, 1440, 720, CREAM, w="Bold", u=ease((lt - 1.0) / 0.4))
    if p > 0: pill(img, "SPRING: THAW · HOP AWAY", 44, W / 2, 940 - 40, fill=TEAL, u=p)
    return img

# ---------------- 5. Arctic tern ----------------
def b_tern(sc, lt, dur, t):
    m = sc.get("mode"); img = bg(t); d = ImageDraw.Draw(img)
    if m == "route":
        d.chord([W / 2 - 900, -260, W / 2 + 900, 260], 0, 180, fill=(210, 228, 244)); d.chord([W / 2 - 900, H - 240, W / 2 + 900, H + 280], 180, 360, fill=(220, 234, 248))
        text(img, "ARCTIC", 50, W / 2, 80, INK, shadow=False); text(img, "ANTARCTICA", 50, W / 2, H - 70, INK, shadow=False)
        path = lambda u: (W / 2 - 300 * math.sin(u * math.pi * 2) + 120 * math.sin(u * 7), 210 + (H - 420) * (0.5 - 0.5 * math.cos(u * 2 * math.pi)))
        cyc = (lt / max(3.0, dur - 0.3)); cyc = min(cyc, 0.999)
        pts = [path(i / 120) for i in range(121)]
        for i in range(0, 120, 2):
            if i / 120 <= cyc: d.line([pts[i], pts[i + 1]], fill=GOLD, width=5)
        x, y = path(cyc); x2, y2 = path(min(1, cyc + 0.01)); ang = math.degrees(math.atan2(-(y2 - y), x2 - x))
        sp = bird(160, "tern", wflap(t, 8)); flip = x2 < x
        if flip: sp = sp.transpose(Image.FLIP_LEFT_RIGHT); ang = ang - 180
        put(img, sp, x, y, rot=ang * 0.5)
        lab = "NORTHERN SUMMER" if cyc < 0.25 or cyc > 0.75 else "SOUTHERN SUMMER"
        pill(img, lab, 40, 1540, 540, fill=TEAL)
        return img
    if m == "weigh":
        cx, cy = W / 2, 640; tilt = 0
        d.polygon([(cx - 60, 900), (cx + 60, 900), (cx + 14, cy), (cx - 14, cy)], fill=(50, 66, 90)); d.rectangle([cx - 200, 900, cx + 200, 926], fill=(50, 66, 90))
        d.line([(cx - 520, cy), (cx + 520, cy)], fill=GOLD, width=12); d.ellipse([cx - 22, cy - 22, cx + 22, cy + 22], fill=GOLD)
        for px in (cx - 520, cx + 520): d.chord([px - 200, cy - 40, px + 200, cy + 90], 0, 180, fill=(40, 56, 80))
        u = ease((lt - 0.2) / 0.4); put(img, bird(300, "tern", 0.6), cx - 520, cy - 110, alpha=u)
        q = ease((lt - 1.2) / 0.4)
        if q > 0:
            d = ImageDraw.Draw(img); bx = cx + 520; d.rounded_rectangle([bx - 130, cy - 110, bx + 130, cy - 10], 16, fill=mix((246, 220, 120), BG, q))
            d.rectangle([bx - 130, cy - 70, bx + 130, cy - 56], fill=mix((240, 240, 230), BG, q)); text(img, "BUTTER", 34, bx, cy - 92, INK, w="Black", u=q, shadow=False)
        text(img, "≈ 113 g", 130, W / 2, 230, GOLD, glow=True, u=ease((lt - 0.4) / 0.4)); text(img, "ABOUT ONE STICK OF BUTTER", 46, W / 2, 340, CREAM, w="Bold", u=ease((lt - 1.4) / 0.4))
        return img
    # moon
    ex, ey, mx, my = 340, 560, 1600, 560
    halo(img, ex, ey, 120, (40, 90, 160), 120); d = ImageDraw.Draw(img)
    d.ellipse([ex - 110, ey - 110, ex + 110, ey + 110], fill=(40, 100, 170)); d.chord([ex - 110, ey - 110, ex + 110, ey + 110], 200, 320, fill=(70, 150, 90))
    d.ellipse([mx - 60, my - 60, mx + 60, my + 60], fill=(196, 196, 190)); d.ellipse([mx - 20, my - 30, mx + 4, my - 6], fill=(160, 160, 156))
    text(img, "EARTH", 36, ex, ey + 160, CREAM, w="Bold"); text(img, "MOON", 36, mx, my + 110, CREAM, w="Bold")
    p = min(3.0, 3.0 * eout((lt - 0.4) / max(2.5, dur - 1.6)))
    for k_ in range(3):
        q = max(0.0, min(1.0, p - k_))
        if q <= 0: continue
        off = (k_ - 1) * 70; pts = []
        for i in range(int(100 * q) + 1):
            u = i / 100; a = u * 2 * math.pi
            pts.append(((ex + mx) / 2 - (mx - ex) / 2 * math.cos(a), ey - (140 + off) * math.sin(a)))
        if len(pts) > 1: d.line(pts, fill=[GOLD, TEAL, CORAL][k_], width=5)
    trips = int(p + 1e-6)
    text(img, "2.4 MILLION km", 100, W / 2, 160, GOLD, glow=True, u=ease((lt - 0.2) / 0.4))
    text(img, f"TRIPS TO THE MOON AND BACK: {trips}", 46, W / 2, 900, CREAM, w="Bold", u=ease((lt - 0.6) / 0.4))
    return img

# ---------------- 6. godwit ----------------
AK, TAS = (560, 190), (520, 800)
ISL = [("KIRIBATI", (1180, 470)), ("VANUATU", (1010, 650)), ("NEW CALEDONIA", (840, 700))]
def gpath(u):
    a = (AK[0], AK[1]); c = (1700, 470); b = (TAS[0], TAS[1])
    return ((1 - u) ** 2 * a[0] + 2 * (1 - u) * u * c[0] + u * u * b[0], (1 - u) ** 2 * a[1] + 2 * (1 - u) * u * c[1] + u * u * b[1])
def pacific(img):
    d = ImageDraw.Draw(img)
    d.polygon([(0, 0), (720, 0), (700, 120), (560, 230), (420, 250), (300, 200), (0, 230)], fill=(44, 66, 58))      # Alaska (schematic)
    d.polygon([(0, 540), (300, 520), (420, 600), (400, 700), (260, 740), (0, 720)], fill=(96, 78, 52))              # Australia (schematic)
    d.polygon([(470, 780), (570, 770), (580, 850), (500, 870)], fill=(96, 78, 52))                                   # Tasmania
    for (lab, (x, y)) in ISL: d.ellipse([x - 10, y - 10, x + 10, y + 10], fill=(110, 140, 100)); d.text((x + 20, y), lab, font=F(28, "SemiBold"), fill=DIM, anchor="lm")
    d.text((560, 270), "ALASKA", font=F(36, "Bold"), fill=CREAM, anchor="mm"); d.text((690, 860), "TASMANIA", font=F(36, "Bold"), fill=CREAM, anchor="mm")
    d.text((1500, 820), "PACIFIC OCEAN", font=F(40, "Bold"), fill=(60, 90, 120), anchor="mm")
def b_godwit(sc, lt, dur, t):
    m = sc.get("mode"); img = bg(t); d = ImageDraw.Draw(img)
    if m == "takeoff":
        d.rectangle([0, 820, W, H], fill=(56, 80, 60))
        for k_ in range(140): x = k_ * 14; d.line([(x, 820), (x + 4, 800 - 16 * abs(math.sin(k_)))], fill=(80, 110, 70), width=3)
        p = eout((lt - 0.8) / 2.4); x = 520 + 900 * p; y = 760 - 440 * p
        put(img, bird(300, "godwit", wflap(t, 7) if lt > 0.8 else -0.3), x, y, rot=18 * min(1, p * 4))
        pill(img, "13 OCT 2022 · SOUTHWEST ALASKA", 42, W / 2, 160, u=ease((lt - 0.2) / 0.4)); text(img, "BAR-TAILED GODWIT", 56, W / 2, 260, CREAM, u=ease((lt - 0.6) / 0.4))
        return img
    if m not in ("young", "weight"): pacific(img); d = ImageDraw.Draw(img)
    if m in ("map", "islands"):
        p = eout(lt / max(2.0, dur - 0.4)) if m == "map" else 0.55 + 0.4 * eout(lt / max(2.0, dur - 0.4))
        pts = [gpath(i / 120) for i in range(121)]
        for i in range(0, 120, 2):
            if i / 120 <= p: d.line([pts[i], pts[i + 1]], fill=GOLD, width=6)
        x, y = gpath(p); x2, y2 = gpath(min(1, p + 0.01)); ang = math.degrees(math.atan2(-(y2 - y), x2 - x))
        sp = bird(130, "godwit", wflap(t, 8)); a2 = ang
        if x2 < x: sp = sp.transpose(Image.FLIP_LEFT_RIGHT); a2 = ang - 180
        put(img, sp, x, y, rot=a2 * 0.6)
        day = min(11, int(11 * p + 0.0001)) if m == "map" else min(11, int(11 * p))
        d.rounded_rectangle([1460, 140, 1820, 330], 24, fill=(14, 26, 42), outline=GOLD, width=4)
        text(img, f"DAY {max(1, day)}", 80, 1640, 210, GOLD); text(img, "NO LANDING", 34, 1640, 288, CREAM, w="Bold")
        if m == "islands":
            for (lab, (ix, iy)) in ISL[1:]: halo(img, ix, iy, 40, (160, 220, 140), int(100 + 60 * math.sin(t * 4)))
            pill(img, "FOOD BELOW · KEPT GOING", 40, 1640, 400, fill=TEAL, u=ease((lt - 0.6) / 0.4))
        return img
    if m == "young":
        halo(img, W / 2, 520, 280, (90, 70, 40), 80); put(img, bird(560, "godwit", wflap(t, 3) * 0.6), W / 2, 520)
        for s in sc.get("lines", []): pill(img, s, 52, W / 2, 870, fill=GOLD, u=ease((lt - 0.8) / 0.4))
        return img
    # weight
    x0, y0 = 560, 300; ww, hh = 800, 440; p = eout((lt - 0.4) / 2.0)
    d.rounded_rectangle([x0 - 20, y0 - 20, x0 + ww + 20, y0 + hh + 20], 30, fill=(10, 18, 30))
    d.rounded_rectangle([x0, y0, x0 + ww, y0 + hh], 24, outline=CREAM, width=6)
    d.rounded_rectangle([x0 + 8, y0 + 8, x0 + 8 + (ww - 16) * (1 - 0.5 * p), y0 + hh - 8], 20, fill=CORAL)
    text(img, f"−{int(50 * p)}%", 150, x0 + ww / 2, y0 + hh / 2, CREAM, glow=p > 0.97)
    text(img, "BODY WEIGHT BURNED (EXPERTS' ESTIMATE)", 44, x0 + ww / 2, y0 + hh + 80, CREAM, w="Bold", u=ease((lt - 0.6) / 0.4))
    return img

# ---------------- 7. beaked whale ----------------
def b_beaked(sc, lt, dur, t):
    m = sc.get("mode"); img = bg(t, "sea"); d = ImageDraw.Draw(img)
    if m == "dive":
        p = eout((lt - 0.3) / max(2.5, dur - 1.0)); depth = 2992 * p
        for i, mv in enumerate((0, 500, 1000, 1500, 2000, 2500, 3000)):
            y = 160 + (mv - depth + 1500) * 0.42
            if 100 < y < H - 60: d.line([(1500, y), (1560, y)], fill=DIM, width=3); d.text((1580, y), f"{mv:,} m", font=F(30, "SemiBold"), fill=DIM, anchor="lm")
        put(img, whale(440, "beaked"), 780, 600 + 10 * math.sin(t), rot=-32)
        text(img, f"{int(depth):,} m", 130, 760, 170, GOLD, glow=p > 0.98); text(img, "DEEP", 44, 760, 270, CREAM, w="Bold")
        pill(img, "CUVIER'S BEAKED WHALE", 40, 760, 900, fill=TEAL, u=ease((lt - 0.6) / 0.4))
        return img
    if m == "dark":
        img = Image.blend(img, Image.new("RGB", (W, H), (2, 4, 8)), 0.7); d = ImageDraw.Draw(img)
        halo(img, 700, 540, 260, (20, 60, 90), 70)
        put(img, whale(560, "beaked"), 700, 540 + 8 * math.sin(t))
        text(img, "NO SUNLIGHT", 80, 1440, 400, CREAM, u=ease((lt - 0.3) / 0.4))
        text(img, "≈ 300×", 150, 1440, 560, GOLD, glow=True, u=ease((lt - 1.8) / 0.4)); text(img, "THE PRESSURE AT THE SURFACE", 40, 1440, 680, ICE, w="Bold", u=ease((lt - 2.2) / 0.4))
        return img
    # clock
    cx, cy, R = 620, 520, 270; p = min(1.0, eout((lt - 0.2) / max(2.5, dur - 1.0)))
    mins = 137.5 + (222 - 137.5) * ease((lt - 4.0) / 2.2) if lt > 4.0 else 137.5 * p
    d.ellipse([cx - R - 14, cy - R - 14, cx + R + 14, cy + R + 14], fill=(14, 30, 46))
    full = int(mins // 60); frac = (mins % 60) / 60
    d.pieslice([cx - R, cy - R, cx + R, cy + R], -90, -90 + 360 * frac, fill=GOLD)
    for k_ in range(12): a = math.radians(k_ * 30 - 90); d.line([(cx + (R - 30) * math.cos(a), cy + (R - 30) * math.sin(a)), (cx + R * math.cos(a), cy + R * math.sin(a))], fill=CREAM, width=4)
    hh_, mm_ = int(mins // 60), int(mins % 60)
    d.ellipse([cx - 120, cy - 120, cx + 120, cy + 120], fill=(14, 30, 46)); text(img, f"{hh_}:{mm_:02d}", 96, cx, cy, CREAM)
    for j in range(3): d.ellipse([cx - 120 + j * 120 - 22, cy + R + 50, cx - 120 + j * 120 + 22, cy + R + 94], fill=GOLD if j < full else (40, 60, 80))
    text(img, "HOURS", 30, cx, cy + R + 130, DIM, w="Bold")
    lab = "OLD RECORD (2014)" if lt < 4.0 else "NEW RECORD (2020)"
    text(img, lab, 50, 1380, 360, TEAL if lt < 4.0 else GOLD, w="Bold")
    text(img, f"{int(mins)} MIN", 150, 1380, 500, GOLD if lt >= 4.0 else CREAM, glow=lt > 6.2)
    put(img, whale(300, "beaked"), 1380, 720 + 6 * math.sin(t))
    return img

# ---------------- 8. bowhead ----------------
def b_bowhead(sc, lt, dur, t):
    m = sc.get("mode"); img = bg(t, "sea"); d = ImageDraw.Draw(img)
    if m == "hook":
        halo(img, 1420, 560, 340, (30, 80, 120), 110)
        put(img, whale(480, "bowhead"), 1420, 580 + 8 * math.sin(t * 0.8))
        halo(img, 1440, 520, 60, (255, 190, 90), 220); put(img, harpoon(120), 1440, 520, rot=20)
        for i, s in enumerate(sc["lines"]): text(img, s, 104, 520, 380 + i * 140, GOLD if i == 1 else CREAM, glow=i == 1, u=1.0 if i == 0 else ease((lt - 0.3) / 0.4), maxw=900)
        pill(img, "ALASKA · 2007", 40, 520, 680, fill=TEAL, u=ease((lt - 0.6) / 0.4))
        return img
    if m == "swim":
        x = 300 + 1300 * ((lt * 0.07) % 1)
        put(img, whale(720, "bowhead"), x if x < W else x - W, 560 + 8 * math.sin(t))
        pill(img, "BOWHEAD WHALE · MAY 2007", 44, W / 2, 170, u=ease((lt - 0.3) / 0.4))
        return img
    if m == "fragment":
        halo(img, 680, 520, 300, (120, 90, 40), 90)
        put(img, harpoon(620), 680, 520, rot=6 * math.sin(t * 0.5))
        text(img, "PROBABLY MADE IN", 46, 1460, 380, CREAM, w="Bold", u=ease((lt - 0.4) / 0.4))
        text(img, "NEW BEDFORD", 90, 1460, 470, GOLD, glow=True, u=ease((lt - 0.8) / 0.4)); text(img, "MASSACHUSETTS", 46, 1460, 560, CREAM, w="Bold", u=ease((lt - 0.8) / 0.4))
        pill(img, "USED AROUND THE 1890s", 44, 1460, 700, fill=TEAL, u=ease((lt - 2.4) / 0.4))
        return img
    if m == "timeline":
        a, b = 1870, 2010; x0, x1 = 200, 1720; X = lambda y: x0 + (y - a) / (b - a) * (x1 - x0); y = 520; p = eout((lt - 0.2) / 2.2)
        d.line([(x0, y), (x0 + (x1 - x0) * p, y)], fill=CREAM, width=6)
        for yr in range(1870, 2011, 20): d.line([(X(yr), y - 12), (X(yr), y + 12)], fill=DIM, width=3); d.text((X(yr), y + 50), str(yr), font=F(30, "SemiBold"), fill=DIM, anchor="mm")
        for (yr, lab, col, up) in ((1880, "BORN ≈ 1877–1892", TEAL, True), (1890, "HARPOONED ≈ 1890", GOLD, False), (2007, "FOUND · 2007", CORAL, True)):
            if X(yr) <= x0 + (x1 - x0) * p + 2:
                d.ellipse([X(yr) - 16, y - 16, X(yr) + 16, y + 16], fill=col); text(img, lab, 38, X(yr), y - 80 if up else y + 120, col, w="Bold")
        q = ease((lt - 2.6) / 0.4)
        if q > 0:
            d.rounded_rectangle([X(1890), y - 220, X(2007), y - 180], 20, fill=mix((40, 60, 80), BG, q)); text(img, "CARRYING IT FOR 100+ YEARS", 34, (X(1890) + X(2007)) / 2, y - 200, CREAM, w="Bold", u=q, shadow=False)
        pill(img, "ESTIMATED AGE: 115–130 YEARS", 48, W / 2, 860, u=ease((lt - 3.4) / 0.4))
        return img
    # crown
    halo(img, W / 2, 560, 360, (30, 70, 100), 90); put(img, whale(760, "bowhead"), W / 2, 600 + 8 * math.sin(t))
    text(img, "THE LONGEST-LIVING MAMMAL", 80, W / 2, 230, GOLD, glow=True, u=ease((lt - 0.2) / 0.4)); text(img, "(scientists think)", 40, W / 2, 320, DIM, w="SemiBold", u=ease((lt - 0.8) / 0.4))
    return img

# ---------------- 9. Ming ----------------
def seabed(img, y=820):
    d = ImageDraw.Draw(img); d.polygon([(x, y + 14 * math.sin(x / 200)) for x in range(0, W + 40, 40)] + [(W, H), (0, H)], fill=(60, 66, 60))
    r = random.Random(2)
    for k_ in range(160): x, yy_ = r.uniform(0, W), r.uniform(y + 20, H); s = r.uniform(2, 6); d.ellipse([x - s, yy_ - s, x + s, yy_ + s], fill=(80, 86, 78))
def b_clam(sc, lt, dur, t):
    m = sc.get("mode"); img = bg(t, "sea"); d = ImageDraw.Draw(img)
    if m == "seabed":
        seabed(img); r = random.Random(5)
        for k_ in range(18): put(img, clam(90 + r.randint(0, 30), 6), 120 + k_ * 100 + r.uniform(-20, 20), 830 + r.uniform(0, 80), rot=r.uniform(-15, 15))
        put(img, clam(380, 30), W / 2, 520)
        pill(img, "OCEAN QUAHOG · OFF NORTH ICELAND · 2006", 42, W / 2, 160, fill=TEAL, u=ease((lt - 0.3) / 0.4))
        return img
    if m == "rings":
        n = int(40 * eout((lt - 0.4) / max(2.0, dur - 3.0)))
        halo(img, 660, 520, 300, (90, 70, 40), 80); put(img, clam(560, n), 660, 520)
        text(img, "1 BAND = 1 YEAR", 80, 1440, 420, GOLD, glow=True, u=ease((lt - 0.4) / 0.4))
        text(img, "LIKE TREE RINGS", 50, 1440, 520, CREAM, w="Bold", u=ease((lt - 1.0) / 0.4))
        if lt > dur - 3.4: text(img, "FIRST COUNT: ≈ 405", 50, 1440, 660, TEAL, w="Bold", u=ease((lt - (dur - 3.4)) / 0.4))
        return img
    if m == "timeline":
        a, b = 1490, 2010; x0, x1 = 160, 1760; X = lambda y: x0 + (y - a) / (b - a) * (x1 - x0); y = 560; p = eout((lt - 0.2) / 2.0)
        d.line([(x0, y), (x0 + (x1 - x0) * p, y)], fill=CREAM, width=6)
        for yr in range(1500, 2011, 100): d.line([(X(yr), y - 12), (X(yr), y + 12)], fill=DIM, width=3); d.text((X(yr), y + 50), str(yr), font=F(30, "SemiBold"), fill=DIM, anchor="mm")
        put(img, clam(110, 10), X(1499), y - 120)
        text(img, "MING IS BORN ≈ 1499", 36, X(1499) - 30, y - 230, GOLD, w="Bold", anchor="lm")
        q = ease((lt - 1.4) / 0.4)
        if q > 0:
            d = ImageDraw.Draw(img); d.ellipse([X(1564) - 14, y - 14, X(1564) + 14, y + 14], fill=mix(TEAL, BG, q)); text(img, "SHAKESPEARE BORN · 1564", 34, X(1564) + 30, y + 120, TEAL, w="Bold", u=q, anchor="lm")
        q2 = ease((lt - 2.8) / 0.4)
        if q2 > 0:
            d = ImageDraw.Draw(img); d.rounded_rectangle([X(1590), y - 40, X(1613), y + 40], 12, fill=mix(CORAL, BG, q2)); text(img, "HIS PLAYS: CLAM ≈ 100 YRS OLD", 34, X(1600) + 40, y - 120, CORAL, w="Bold", u=q2, anchor="lm")
        q3 = ease((lt - 1.0) / 0.4)
        if q3 > 0: d = ImageDraw.Draw(img); d.ellipse([X(2006) - 14, y - 14, X(2006) + 14, y + 14], fill=mix(GOLD, BG, q3)); text(img, "2006", 34, X(2006), y - 60, GOLD, w="Bold", u=q3)
        return img
    # ming
    halo(img, W / 2, 470, 300, (120, 90, 40), 100); put(img, clam(480, 40), W / 2, 450)
    for s in sc.get("lines", []): text(img, s, 120, W / 2, 790, GOLD, glow=True, u=ease((lt - 0.4) / 0.4))
    pill(img, "507 YEARS OLD", 44, W / 2, 920, fill=TEAL, u=ease((lt - 1.2) / 0.4))
    return img

# ---------------- 10. swift ----------------
def b_swift(sc, lt, dur, t):
    m = sc.get("mode"); img = bg(t); d = ImageDraw.Draw(img)
    if m in ("tease", "reveal"):
        halo(img, 1360 if m == "tease" else W / 2, 430, 300, (60, 80, 120), 90)
        x = 1360 if m == "tease" else W / 2
        put(img, soar(520, "swift", 0.4 * math.sin(t * 3)), x + 30 * math.sin(t * 0.6), 420 + 30 * math.sin(t * 0.9))
        if m == "tease":
            for i, s in enumerate(sc["lines"]): text(img, s, 92, 560, 760 + i * 120, GOLD if i == 1 else CREAM, glow=i == 1, u=ease((lt - i * 0.4) / 0.4), maxw=980)
        else:
            for i, s in enumerate(sc["lines"]): text(img, s, 104, W / 2, 790 + i * 120, GOLD if i == 1 else CREAM, glow=i == 1, u=ease((lt - 0.3 - i * 0.5) / 0.4))
        return img
    if m == "fly":
        for k_ in range(5):
            ph = k_ * 1.3; x = (lt * 260 + k_ * 420) % (W + 400) - 200; y = 300 + 120 * math.sin(t * 0.7 + ph) + k_ * 70
            put(img, soar(220 + k_ * 20, "swift", 0.5 * math.sin(t * 6 + ph)), x, y, rot=10 * math.sin(t + ph))
        pill(img, "THE COMMON SWIFT", 48, W / 2, 150, u=ease((lt - 0.2) / 0.4))
        text(img, "EUROPE  →  AFRICA  →  EUROPE", 70, W / 2, 900, CREAM, u=ease((lt - 1.4) / 0.4))
        return img
    if m == "logger":
        halo(img, 700, 520, 300, (60, 80, 120), 80); put(img, soar(700, "swift", 0.2 * math.sin(t * 3)), 700, 500)
        u = ease((lt - 0.8) / 0.4); d = ImageDraw.Draw(img)
        if u > 0:
            d.rounded_rectangle([680, 470, 722, 500], 6, fill=mix(GOLD, BG, u)); d.line([(701, 500), (701, 540)], fill=mix(GOLD, BG, u), width=3)
            d.line([(722, 485), (1100, 360)], fill=mix(CREAM, BG, u), width=3)
            d.rounded_rectangle([1100, 260, 1720, 460], 24, fill=mix((14, 26, 42), BG, u), outline=mix(GOLD, BG, u), width=4)
            text(img, "TINY DATA LOGGER", 50, 1410, 330, GOLD, u=u); text(img, "LUND UNIVERSITY · SWEDEN", 34, 1410, 400, CREAM, w="Bold", u=u)
        return img
    if m == "calendar":
        months = ["AUG", "SEP", "OCT", "NOV", "DEC", "JAN", "FEB", "MAR", "APR", "MAY"]
        p = (lt - 0.4) / max(2.5, dur - 2.2); n = max(0, min(10, int(10 * p + 0.0001) + (1 if p > 0 else 0)))
        for i, mo in enumerate(months):
            x = 260 + (i % 5) * 350; y = 330 + (i // 5) * 280; on = i < n
            d.rounded_rectangle([x - 150, y - 110, x + 150, y + 110], 26, fill=(26, 70, 110) if on else (20, 32, 48), outline=GOLD if on else NAVY2, width=4)
            d.text((x, y - 60), "MONTH", font=F(26, "Bold"), fill=CREAM if on else DIM, anchor="mm"); d.text((x, y), f"{i + 1}", font=F(80, "Black"), fill=GOLD if on else DIM, anchor="mm")
            if on: put(img, soar(90, "swift", 0.4 * math.sin(t * 6 + i)), x, y + 70)
        text(img, "IN THE AIR", 60, W / 2, 140, CREAM)
        if n >= 10: pill(img, "SOME NEVER LANDED ONCE", 46, W / 2, 940 - 30, fill=CORAL, ink=CREAM, u=ease((lt - 0.4 - max(2.5, dur - 2.2)) / 0.4))
        return img
    # sleep
    for k_ in range(12):
        r_ = random.Random(k_); x = (r_.uniform(0, W) + t * 30) % W; y = r_.uniform(500, 900); d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(200, 200, 160))
    sx, sy = 760 + 200 * math.sin(t * 0.3), 420 + 20 * math.sin(t * 0.8)
    put(img, soar(560, "swift", 0.0), sx, sy)
    for k_ in range(3):
        ph = (lt * 0.5 + k_ / 3) % 1; text(img, "z", int(50 + 30 * k_), sx + 260 + 60 * k_ + 30 * ph, sy - 150 - 80 * ph, ICE, u=1 - ph, w="Black")
    text(img, "EATS IN THE AIR", 64, 1460, 680, CREAM, u=ease((lt - 0.3) / 0.4))
    text(img, "MAY NAP WHILE GLIDING", 54, 1460, 780, ICE, w="Bold", u=ease((lt - 2.4) / 0.4)); text(img, "(scientists think)", 34, 1460, 850, DIM, w="SemiBold", u=ease((lt - 2.8) / 0.4))
    return img

BEATS = dict(cold=b_cold, chapter=b_chapter, text=b_text, counter=b_counter, recap=b_recap, outro=b_outro,
             mite=b_mite, croc=b_croc, vulture=b_vulture, frog=b_frog, tern=b_tern, godwit=b_godwit, beaked=b_beaked,
             bowhead=b_bowhead, clam=b_clam, swift=b_swift)

# ---------------- narration & score (airy pads + soft bell plucks in D major) ----------------
voice, words, total = narrate(spec, lead=0.08, default_gap=0.42, tail=1.5)
n = len(voice); tt = np.arange(n) / SR; music = np.zeros(n, np.float32)
pads = [[73.42, 110.0, 146.83, 185.0], [61.74, 92.5, 123.47, 185.0], [65.41, 98.0, 130.81, 164.81], [55.0, 82.41, 110.0, 138.59]]
seg = 6.0
for i in range(int(total / seg) + 1):
    a, b = int(i * seg * SR), min(int((i + 1.4) * seg * SR), n)
    if a >= n: break
    lt = tt[a:b] - i * seg; env = np.clip(lt / 2.5, 0, 1) * np.clip((seg * 1.4 - lt) / 2.5, 0, 1)
    for f in pads[i % 4]: music[a:b] += (np.sin(2 * np.pi * f * lt) + 0.3 * np.sin(2 * np.pi * f * 1.003 * lt)) * env * 0.024
scale = [293.66, 329.63, 369.99, 440.0, 493.88, 587.33, 659.25]
rr = random.Random(16); idx = 3
for k in range(int(total / 0.5)):
    if rr.random() < 0.5: continue
    idx = max(0, min(6, idx + rr.choice((-2, -1, 1, 2)))); place(music, k * 0.5, tone(scale[idx], 0.9, decay=6, harm=(1, 3)), 0.009)
hook_hit(music, 0.35)
for ln in spec["lines"]:
    if ln["scene"]["type"] == "chapter": place(music, ln["_s"], tone(55, 1.4, decay=2.6, harm=(1, 2)), 0.25); whoosh(music, ln["_s"], 0.16)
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
    d.rounded_rectangle([x - 28, y - 14, x + tw + 28, y + size + 18], 24, fill=(6, 10, 18))
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2] + 0.05
        d.text((x, y), w, font=f, fill=GOLD if on else CREAM); x += d.textlength(w + " ", font=f)

def frame(t):
    ln = core.active_line(spec, t, lead=0.05) or spec["lines"][0]
    lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]; sc = ln["scene"]
    if t < 0.05: lt = 1.5                                                                       # frame 0 = full hook
    img = BEATS[sc["type"]](sc, lt, dur, t)
    d = ImageDraw.Draw(img)
    if ln["_ch"]: d.text((W - 60, 50), f"{ln['_ch']:02d} / {NCH:02d}", font=F(34, "Bold"), fill=GOLD, anchor="ra")
    d.rounded_rectangle([44, 40, 330, 92], 24, fill=(6, 10, 18)); d.text((62, 48), "SOUNDS FAKE  ?!", font=F(30, "Black"), fill=CREAM)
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
