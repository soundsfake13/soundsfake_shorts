"""LONG-FORM (16:9, 1920x1080) — 'Sounds Fake: Deep Dive' ep09: EARTH'S MOST EXTREME WEATHER.
Look: "storm sky" — slate-blue drifting cloud decks with light rain, electric-yellow + ice-cyan accents,
lightning flickers on chapter cards, real-coastline globe (Natural Earth land mask) for locations.
Based on engine/long/space_deep_dive.py (via ep06_earth.py).
Usage: python3 engine/long/ep09_weather.py spec.json out.mp4 [t1,t2,... preview]
"""
import json, math, os, random, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import core
from core import narrate, write_audio, caption_groups, group_at, ease, eout, back, tone, place, hook_hit, whoosh, SR

W, H, FPS = 1920, 1080, 30
spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]
rng = np.random.default_rng(6); random.seed(6)
FD = os.environ.get("FONT_DIR", "/usr/share/fonts/opentype/inter/").rstrip("/") + "/"
_fc = {}
def F(s, w="Black"):
    k = (int(s), w)
    if k not in _fc: _fc[k] = ImageFont.truetype(f"{FD}InterDisplay-{w}.otf", int(s))
    return _fc[k]
GOLD, TEAL, WHITE, DIM, RED, BLUE = (255, 200, 90), (90, 225, 200), (240, 246, 255), (140, 160, 185), (255, 110, 80), (80, 150, 255)
SAND, GREEN, INKD = (214, 178, 112), (96, 170, 84), (8, 14, 26)
HERE = os.path.dirname(os.path.abspath(__file__))
def lowf(h, w, cell, seed):
    r = np.random.default_rng(seed); s = r.random((h // cell + 2, w // cell + 2)).astype(np.float32)
    return np.asarray(Image.fromarray((s * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)).astype(np.float32) / 255
# ---------------- Earth texture (equirectangular) ----------------
LAND = np.asarray(Image.open(os.path.join(HERE, "assets", "land_2048.png")).convert("L")).astype(np.float32) / 255   # 1024 x 2048
TH, TW = LAND.shape; LAND[int(TH * 168 / 180):] = 1.0                                                     # solid Antarctica at the pole
_wu = (0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(TW) + 0.5) / TW))[None, :].astype(np.float32)
def seamless(a): return a * _wu + np.roll(a, TW // 2, axis=1) * (1 - _wu)                # no seam at the date line
_lat = (90 - (np.arange(TH) + 0.5) / TH * 180)[:, None] * np.ones((1, TW), np.float32)
_lon = ((np.arange(TW) + 0.5) / TW * 360 - 180)[None, :] * np.ones((TH, 1), np.float32)
nz1 = seamless(np.asarray(Image.fromarray((np.random.default_rng(3).random((TH // 16, TW // 16)) * 255).astype(np.uint8)).resize((TW, TH), Image.BICUBIC)).astype(np.float32) / 255)
nz2 = seamless(np.asarray(Image.fromarray((np.random.default_rng(4).random((TH // 4, TW // 4)) * 255).astype(np.uint8)).resize((TW, TH), Image.BICUBIC)).astype(np.float32) / 255)
coast = np.asarray(Image.fromarray((LAND * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(10))).astype(np.float32) / 255
alat = np.abs(_lat)
ocean = np.array([10, 34, 82], np.float32) * (1 - coast[..., None] * 0.0) + np.array([14, 62, 120], np.float32) * coast[..., None] * 1.2
ocean = ocean + (nz2[..., None] - 0.5) * 8
def _sig(x): return 1 / (1 + np.exp(-x))
dry = np.exp(-((alat - 24) / 8) ** 2) * (0.35 + 0.45 * nz1) * np.where(_lat < 0, 0.7, 1.0)
dry += np.exp(-((_lat - 23) / 8) ** 2) * _sig((_lon + 17) / 3) * _sig((58 - _lon) / 3)            # Sahara + Arabia
dry += np.exp(-((_lat + 25) / 7) ** 2) * _sig((_lon - 118) / 3) * _sig((146 - _lon) / 3) * 0.8   # Australian interior
dry = np.clip(dry * (0.8 + 0.4 * nz1), 0, 1)
landc = np.array([62, 112, 56], np.float32) * (1 - dry[..., None]) + np.array(SAND, np.float32) * dry[..., None]
landc = landc * (0.85 + 0.3 * nz2[..., None])
cold = np.clip((alat - 55) / 12, 0, 1); landc = landc * (1 - cold[..., None] * 0.55) + np.array([120, 120, 110], np.float32) * cold[..., None] * 0.55
ice = ((_lat < -62) | ((_lat > 60) & (_lon > -72) & (_lon < -12)) | (_lat > 78)).astype(np.float32)
landc = landc * (1 - ice[..., None]) + np.array([236, 242, 248], np.float32) * ice[..., None]
TEX = np.clip(ocean * (1 - LAND[..., None]) + landc * LAND[..., None], 0, 255).astype(np.float32)
GOLDTEX = np.clip(np.array([205, 150, 45], np.float32) + (nz2[..., None] - 0.5) * 60 + LAND[..., None] * np.array([40, 30, 10], np.float32), 0, 255)
cl = seamless(lowf(TH, TW, 48, 9) * 0.65 + lowf(TH, TW, 20, 10) * 0.35)
cl = np.asarray(Image.fromarray((cl * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))).astype(np.float32) / 255
CLOUD = (np.clip((cl - 0.6) * 2.6, 0, 0.6) * (0.6 + 0.4 * np.clip(alat / 40, 0, 1)) * np.clip((80 - alat) / 15, 0, 1)).astype(np.float32)

_gg = {}
def _grid(r):
    if r not in _gg:
        R = int(r) + 3
        X, Y = np.meshgrid(np.arange(-R, R, dtype=np.float32) + 0.5, np.arange(-R, R, dtype=np.float32) + 0.5)
        x, y = X / r, -Y / r; rho2 = x * x + y * y
        z = np.sqrt(np.clip(1 - rho2, 0, 1)); alpha = np.clip((1 - np.sqrt(rho2)) * r, 0, 1)
        _gg[r] = (x, y, z, alpha, R)
    return _gg[r]

def globe(r, lat0, lon0, light=(-0.55, 0.35, 0.76), clouds=0.0, night=False, tex=None, lights=None):
    """Orthographic globe as RGBA. lat0/lon0 = centre of view (deg). Real coastlines."""
    x, y, z, alpha, R = _grid(r)
    p0, l0 = math.radians(lat0), math.radians(lon0)
    lat = np.arcsin(np.clip(z * math.sin(p0) + y * math.cos(p0), -1, 1))
    lon = l0 + np.arctan2(x, z * math.cos(p0) - y * math.sin(p0))
    u = (((np.degrees(lon) + 180) / 360 * TW).astype(np.int32)) % TW
    v = np.clip(((90 - np.degrees(lat)) / 180 * TH).astype(np.int32), 0, TH - 1)
    col = (TEX if tex is None else tex)[v, u]
    if clouds >= 0:
        uc = (u + int(clouds * 12)) % TW; c = CLOUD[v, uc][..., None]
        col = col * (1 - c) + 235 * c
    L = np.array(light, np.float32); L /= np.linalg.norm(L)
    lam = np.clip(x * L[0] + y * L[1] + z * L[2], 0, 1)
    shade = (0.05 + 1.0 * lam ** 0.8) if not night else (0.035 + 0.9 * lam ** 1.2)
    rgb = col * shade[..., None]
    rim = (1 - z) ** 3
    rgb = rgb + np.array([70, 150, 255], np.float32) * (rim * (0.35 + 0.65 * lam))[..., None] * 0.9
    out = np.dstack([np.clip(rgb, 0, 255), alpha * 255]).astype(np.uint8)
    return Image.fromarray(out, "RGBA")

def proj(r, lat0, lon0, lat, lon):
    p0, l0, p, l = map(math.radians, (lat0, lon0, lat, lon))
    x = math.cos(p) * math.sin(l - l0); y = math.cos(p0) * math.sin(p) - math.sin(p0) * math.cos(p) * math.cos(l - l0)
    z = math.sin(p0) * math.sin(p) + math.cos(p0) * math.cos(p) * math.cos(l - l0)
    return r * x, -r * y, z

ICE, BOLT, FIRE, SLATE = (130, 215, 255), (255, 222, 90), (255, 130, 40), (34, 44, 64)

# ---------------- background: storm sky (drifting cloud decks + light rain) ----------------
def lowf(h, w, cell, seed):   # float (mode "F") upscale: no 8-bit banding
    r = np.random.default_rng(seed); s = r.random((h // cell + 2, w // cell + 2)).astype(np.float32)
    return np.clip(np.asarray(Image.fromarray(s, "F").resize((w, h), Image.BICUBIC)), 0, 1).astype(np.float32)
def _wrap(a):   # make a (H, 2W) field seamless horizontally
    w = a.shape[1]; k = np.linspace(0, 1, w, dtype=np.float32)[None, :]
    return a * (1 - k) + np.roll(a, w // 2, axis=1) * k
_yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
SKY = np.array([10, 15, 28], np.float32) * (1 - _yy) + np.array([22, 30, 48], np.float32) * _yy
_c1 = lowf(H, 2 * W, 260, 21) * 0.6 + lowf(H, 2 * W, 90, 22) * 0.4
_c2 = lowf(H, 2 * W, 180, 23) * 0.6 + lowf(H, 2 * W, 60, 24) * 0.4
_vert = np.clip(1.15 - _yy[..., 0] * 1.3, 0, 1)
CL1 = (np.clip((_wrap(_c1) - 0.45) * 2.2, 0, 1) * _vert)[..., None] * np.array([46, 58, 82], np.float32)
CL2 = (np.clip((_wrap(_c2) - 0.5) * 2.4, 0, 1) * _vert * 0.8)[..., None] * np.array([30, 40, 62], np.float32)
RAIN = [(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(0.5, 1.0)) for _ in range(170)]
def space(t, drift=1.0, rain=True):
    s1 = int(t * 14 * drift) % W; s2 = int(t * 30 * drift) % W
    a = SKY + CL2[:, s2:s2 + W] + CL1[:, s1:s1 + W]
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    if rain:
        d = ImageDraw.Draw(img)
        for (x, y, dep) in RAIN:
            py = (y + t * 900 * dep) % (H + 60) - 30; px = (x - t * 160 * dep) % W
            c = int(60 + 50 * dep); d.line([(px, py), (px - 8 * dep, py + 34 * dep)], fill=(c, c + 10, c + 30), width=1 if dep < 0.8 else 2)
    return img

def bloom(img, k=0.5):
    a = np.asarray(img).astype(np.float32)
    s = Image.fromarray(np.clip((a - 150) * 1.5, 0, 255).astype(np.uint8)).resize((W // 4, H // 4), Image.BILINEAR)
    b = np.asarray(s.filter(ImageFilter.GaussianBlur(8)).resize((W, H), Image.BILINEAR)).astype(np.float32)
    return Image.fromarray(np.clip(a + b * k, 0, 255).astype(np.uint8))

def halo(img, cx, cy, r, col, strength=160):
    g = Image.new("L", (W, H), 0); ImageDraw.Draw(g).ellipse([cx - r, cy - r, cx + r, cy + r], fill=int(strength))
    img.paste(Image.new("RGB", (W, H), col), (0, 0), g.filter(ImageFilter.GaussianBlur(r * 0.5)))

_gr = {}
def horizon(img, t):
    """Dark rolling hills at the bottom with a faint cold rim light (cached)."""
    if "g" not in _gr:
        m = Image.new("L", (W, H), 0); md = ImageDraw.Draw(m)
        pts = [(x, 880 + 40 * math.sin(x * 0.004 + 1) + 22 * math.sin(x * 0.011)) for x in range(0, W + 20, 20)]
        md.polygon(pts + [(W, H), (0, H)], fill=255)
        rim = Image.new("L", (W, H), 0); ImageDraw.Draw(rim).line(pts, fill=200, width=4)
        _gr["g"] = (m, rim.filter(ImageFilter.GaussianBlur(3)))
    m, rim = _gr["g"]
    img.paste(Image.new("RGB", (W, H), (60, 110, 170)), (0, 0), rim)
    img.paste(Image.new("RGB", (W, H), (8, 11, 20)), (0, 0), m)

# ---------------- generic drawing helpers ----------------
def jag(x0, y0, x1, y1, seed, rough=0.22, depth=6):
    r = random.Random(seed); pts = [(x0, y0), (x1, y1)]
    for k in range(depth):
        new = [pts[0]]
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            L_ = math.hypot(bx - ax, by - ay); nx, ny = -(by - ay) / (L_ + 1e-6), (bx - ax) / (L_ + 1e-6); o = r.uniform(-1, 1) * L_ * rough
            new += [((ax + bx) / 2 + nx * o, (ay + by) / 2 + ny * o), (bx, by)]
        pts = new
    return pts
def draw_bolt(img, pts, u=1.0, width=6, col=(200, 225, 255), glow=True):
    n = max(2, int(len(pts) * u)); p = pts[:n]
    if glow:
        g = Image.new("L", (W, H), 0); ImageDraw.Draw(g).line(p, fill=255, width=width * 6, joint="curve")
        img.paste(Image.new("RGB", (W, H), (120, 160, 255)), (0, 0), g.filter(ImageFilter.GaussianBlur(width * 3)))
    d = ImageDraw.Draw(img); d.line(p, fill=col, width=width, joint="curve"); d.line(p, fill=WHITE, width=max(1, width // 2), joint="curve")
    return p[-1]

_spr = {}
def cloud_sprite(w, tint=(236, 240, 248), under=(150, 162, 186), seed=5):
    k = (w, tint, under, seed)
    if k not in _spr:
        bw, bh = 600, 330; f = w / bw; h = int(bh * f)
        m = Image.new("L", (w, h), 0); md = ImageDraw.Draw(m)
        for (x, y, rr) in [(150, 210, 95), (260, 160, 125), (380, 175, 110), (470, 220, 85), (330, 230, 100), (210, 235, 90), (120, 245, 60), (520, 250, 55)]:
            md.ellipse([(x - rr) * f, (y - rr) * f, (x + rr) * f, (y + rr) * f], fill=255)
        md.rectangle([110 * f, 240 * f, 540 * f, 300 * f], fill=255)
        m = m.filter(ImageFilter.GaussianBlur(max(1.5, 2.5 * f)))
        yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        col = np.array(tint, np.float32) * (1 - yy ** 2) + np.array(under, np.float32) * yy ** 2
        col = np.repeat(col, w, axis=1)
        _spr[k] = Image.fromarray(np.dstack([np.clip(col, 0, 255), np.asarray(m)]).astype(np.uint8), "RGBA")
    return _spr[k]

def elephant(d, x, y, s=1.0, col=(150, 160, 178)):
    d.ellipse([x - 26 * s, y - 18 * s, x + 18 * s, y + 10 * s], fill=col)                      # body
    d.ellipse([x + 8 * s, y - 24 * s, x + 32 * s, y - 2 * s], fill=col)                         # head
    d.ellipse([x + 2 * s, y - 22 * s, x + 16 * s, y + 2 * s], fill=tuple(c - 25 for c in col))  # ear
    d.line([(x + 28 * s, y - 8 * s), (x + 34 * s, y + 6 * s), (x + 30 * s, y + 14 * s)], fill=col, width=max(2, int(5 * s)))
    for lx in (-20, -8, 4, 12): d.rectangle([x + lx * s, y + 2 * s, x + (lx + 6) * s, y + 20 * s], fill=col)

def hailstone(r, seed=3):
    k = ("hail", r, seed)
    if k not in _spr:
        S = 2 * r + 20; im = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im); c = S / 2; rr = random.Random(seed)
        bumps = [rr.uniform(-1, 1) for _ in range(9)]
        def shape(f):
            return [(c + f * r * (1 + 0.06 * sum(b * math.sin((j + 2) * a + j) for j, b in enumerate(bumps[:4])) + 0.03 * math.sin(7 * a + bumps[5])) * math.cos(a),
                     c + f * r * (1 + 0.06 * sum(b * math.sin((j + 2) * a + j) for j, b in enumerate(bumps[:4])) + 0.03 * math.sin(7 * a + bumps[5])) * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 120)]
        for f, col in ((1.0, (150, 182, 210, 255)), (0.84, (178, 204, 226, 255)), (0.66, (138, 170, 200, 255)), (0.47, (184, 208, 228, 255)), (0.28, (150, 180, 208, 255))):
            d.polygon(shape(f), fill=col)
        for _ in range(26):
            a = rr.uniform(0, 6.28); q = rr.uniform(0.1, 0.85) * r; x, y = c + q * math.cos(a), c + q * math.sin(a); s = rr.uniform(2, 5)
            d.ellipse([x - s, y - s, x + s, y + s], fill=(225, 238, 250, 170))
        hl = Image.new("L", (S, S), 0); ImageDraw.Draw(hl).ellipse([c - r * 0.6, c - r * 0.75, c - r * 0.05, c - r * 0.3], fill=150)
        im.paste(Image.new("RGBA", (S, S), (255, 255, 255, 255)), (0, 0), hl.filter(ImageFilter.GaussianBlur(r * 0.08)))
        _spr[k] = im
    return _spr[k]

def paste(img, spr, cx, cy):
    img.paste(spr, (int(cx - spr.width / 2), int(cy - spr.height / 2)), spr)

def thermo_draw(img, cx, top, bot, tmin, tmax, val, col=ICE):
    d = ImageDraw.Draw(img); w = 46
    d.rounded_rectangle([cx - w, top - 20, cx + w, bot + 40], w, fill=(26, 34, 52), outline=(120, 140, 170), width=5)
    d.ellipse([cx - 80, bot - 10, cx + 80, bot + 150], fill=(26, 34, 52), outline=(120, 140, 170), width=5)
    y = bot - (val - tmin) / (tmax - tmin) * (bot - top)
    d.rounded_rectangle([cx - 24, y, cx + 24, bot + 60], 24, fill=col); d.ellipse([cx - 60, bot + 10, cx + 60, bot + 130], fill=col)
    for v in range(int(tmin), int(tmax) + 1, 20):
        yy = bot - (v - tmin) / (tmax - tmin) * (bot - top); d.line([(cx - 90, yy), (cx - 58, yy)], fill=DIM, width=3)
        d.text((cx - 104, yy), f"{v}°", font=F(30, "SemiBold"), fill=DIM, anchor="rm")
    return y

# ---------------- type ----------------
def text(img, s, size, x, y, col=WHITE, w="Black", anchor="mm", u=1.0, maxw=W - 200, shadow=True):
    if u <= 0: return
    d = ImageDraw.Draw(img)
    while d.textlength(s, font=F(size, w)) > maxw and size > 24: size -= 4
    f = F(size, w); y = y + (1 - u) * 26
    col = tuple(int(c * u + 5 * (1 - u)) for c in col)
    if shadow: d.text((x + 3, y + 4), s, font=f, fill=(0, 0, 0), anchor=anchor)
    d.text((x, y), s, font=f, fill=col, anchor=anchor)

def pill(img, s, size, x, y, fill=GOLD, ink=(14, 16, 30), u=1.0):
    if u <= 0: return
    d = ImageDraw.Draw(img); f = F(size, "Bold"); tw = d.textlength(s, font=f); y = y + (1 - u) * 16
    d.rounded_rectangle([x - tw / 2 - 26, y - size * 0.72, x + tw / 2 + 26, y + size * 0.72], int(size * 0.72), fill=fill)
    d.text((x, y), s, font=f, fill=ink, anchor="mm")

def fmtnum(v, kind):
    if kind == "int": return f"{int(round(v)):,}"
    if kind == "f1": return f"{v:,.1f}"
    if kind == "f2": return f"{v:,.2f}"
    return str(v)

def marker(img, x, y, t, col=GOLD, label=None, lsize=40):
    p = (t * 1.2) % 1; d = ImageDraw.Draw(img)
    rr = 14 + 46 * p; c = tuple(int(cc * (1 - p)) for cc in col)
    d.ellipse([x - rr, y - rr, x + rr, y + rr], outline=c, width=4)
    halo(img, x, y, 26, col, 230); d = ImageDraw.Draw(img); d.ellipse([x - 10, y - 10, x + 10, y + 10], fill=WHITE)
    if label: pill(img, label, lsize, x, y - 80)

# ---------------- beats ----------------
def b_cold(sc, lt, dur, t):
    img = space(t); horizon(img, t)
    for i, s in enumerate(sc["lines"]):
        text(img, s, sc.get("size", 120), W / 2, 300 + i * sc.get("size", 120) * 1.15, GOLD if i == 1 else WHITE, u=1.0 if i == 0 else ease((lt - i * 0.5) / 0.4))
    if "sub" in sc: pill(img, sc["sub"], 40, W / 2, 610, fill=ICE, u=ease((lt - 0.8) / 0.4))
    return img

def b_chapter(sc, lt, dur, t):
    img = space(t); horizon(img, t)
    if 0.05 < lt < 0.35:     # a quick lightning flicker behind the number
        draw_bolt(img, jag(1500, -20, 1380, 700, sc["ch"] * 7, 0.18), 1.0, 5)
    u = back(lt / 0.45)
    text(img, f"{sc['ch']:02d}", 300, W / 2, 330, GOLD, u=min(1, u))
    text(img, sc["title"], 84, W / 2, 560, WHITE, u=ease((lt - 0.3) / 0.4))
    if "sub" in sc: text(img, sc["sub"], 40, W / 2, 650, ICE, w="SemiBold", u=ease((lt - 0.6) / 0.4))
    return img

def b_text(sc, lt, dur, t):
    img = space(t)
    for i, s in enumerate(sc["lines"]):
        y = sc.get("y", 420) + i * sc.get("size", 96) * 1.2
        text(img, s, sc.get("size", 96), W / 2, y, GOLD if str(i) in sc.get("accent", {}) else WHITE, u=ease((lt - i * 0.35) / 0.4))
    return img

def b_counter(sc, lt, dur, t):
    img = space(t); horizon(img, t)
    v = sc["from"] + (sc["to"] - sc["from"]) * eout((lt - 0.2) / max(0.6, sc.get("secs", 2.0)))
    text(img, sc.get("prefix", "") + fmtnum(v, sc.get("fmt", "int")) + sc.get("suffix", ""), sc.get("size", 210), W / 2, 300, GOLD, u=ease(lt / 0.3))
    text(img, sc["label"], 58, W / 2, 470, WHITE, w="Bold", u=ease((lt - 0.3) / 0.4))
    if "note" in sc: text(img, sc["note"], 38, W / 2, 545, ICE, w="SemiBold", u=ease((lt - 0.9) / 0.4))
    return img

def b_compare(sc, lt, dur, t):
    img = space(t); d = ImageDraw.Draw(img); mx = max(sc["lv"], sc["rv"]); L = 880
    for i, (lab, val, tx, col) in enumerate(((sc["left"], sc["lv"], sc["lt"], ICE), (sc["right"], sc["rv"], sc["rt"], GOLD))):
        y = 400 + i * 260; w = L * val / mx * eout((lt - 0.2 - i * 0.6) / 1.0)
        text(img, " ".join(lab), 48, 560, y, WHITE, w="Bold", anchor="rm", u=ease((lt - i * 0.6) / 0.3), maxw=480)
        d = ImageDraw.Draw(img)
        if w > 4: d.rounded_rectangle([600, y - 50, 600 + w, y + 50], 26, fill=col)
        if w > 4: text(img, tx, 50, 600 + w + 30, y, col, anchor="lm", u=ease((lt - 0.8 - i * 0.6) / 0.3))
    return img

def b_stamp(sc, lt, dur, t):
    img = space(t); horizon(img, t); n = len(sc["lines"]); size = 92 if n > 1 else 84
    for i, s in enumerate(sc["lines"]): text(img, s, size, W / 2, 170 + i * size * 1.25, WHITE if i == 0 else GOLD, u=ease((lt - i * 0.25) / 0.35))
    at = 0.5 + n * 0.25; u = (lt - at) / 0.22
    if u > 0:
        s = 1 + 1.4 * (1 - eout(u)); a = min(1, u * 2); word = sc.get("stamp", "TRUE"); fs = 170 if len(word) <= 6 else 120
        st = Image.new("RGBA", (900, 300), (0, 0, 0, 0)); sd = ImageDraw.Draw(st)
        tw = sd.textlength(word, font=F(fs, "Black")); bx0, bx1 = 450 - tw / 2 - 50, 450 + tw / 2 + 50
        sd.rounded_rectangle([bx0, 40, bx1, 260], 30, outline=(90, 235, 150, int(255 * a)), width=16)
        sd.text((450, 150), word, font=F(fs, "Black"), fill=(90, 235, 150, int(255 * a)), anchor="mm")
        st = st.rotate(-8, expand=True, resample=Image.BICUBIC); st = st.resize((int(st.width * s * 0.62), int(st.height * s * 0.62)), Image.BICUBIC)
        paste(img, st, W / 2, 190 + n * size * 1.25 + 100)
    return img

def b_globe(sc, lt, dur, t):
    img = space(t, rain=False); m = sc.get("mode", "plain")
    lat0, lon0 = sc.get("lat", 10), sc.get("lon", 0)
    if m == "fly":
        a = ease((lt - 0.2) / 2.2); f = sc["from"]; lat0 = f[0] + (lat0 - f[0]) * a; lon0 = f[1] + (lon0 - f[1]) * a
    if m == "spinS": lon0 = lon0 + (lt - dur) * 6
    cx, cy, r = W / 2, 600, 420
    halo(img, cx, cy, r * 1.08, (40, 110, 230), 120)
    paste(img, globe(r, lat0, lon0, clouds=t), cx, cy)
    if "mark" in sc:
        x, y, z = proj(r, lat0, lon0, *sc["mark"])
        if z > 0: marker(img, cx + x, cy + y, t, label=sc.get("marklabel") if (m != "fly" or lt > 2.2) else None)
    if m == "spinS": pill(img, "JULY = MIDWINTER IN ANTARCTICA", 40, W / 2, 110, fill=ICE, u=ease((lt - 0.4) / 0.4))
    return img

def b_cloud(sc, lt, dur, t):
    img = space(t, rain=(sc["mode"] == "rain")); m = sc["mode"]; bob = 12 * math.sin(t * 1.3)
    if m == "float":
        paste(img, cloud_sprite(900), W / 2, 520 + bob)
        text(img, "LIGHTER THAN AIR?", 96, W / 2, 190, WHITE, u=ease((lt - 0.3) / 0.4))
    elif m == "cube":
        cx, cy, s = 760, 560, 330; dx, dy = 150, -110; u = ease((lt - 0.3) / 0.8); d = ImageDraw.Draw(img)
        paste(img, cloud_sprite(560), cx + dx / 2, cy + dy / 2 + 20 + bob)
        d = ImageDraw.Draw(img); col = tuple(int(c * u + 20 * (1 - u)) for c in ICE)
        P = [(cx - s / 2, cy + s / 2), (cx + s / 2, cy + s / 2), (cx + s / 2, cy - s / 2), (cx - s / 2, cy - s / 2)]
        Q = [(x + dx, y + dy) for x, y in P]
        for a_, b_ in zip(P, P[1:] + P[:1]): d.line([a_, b_], fill=col, width=4)
        for a_, b_ in zip(Q, Q[1:] + Q[:1]): d.line([a_, b_], fill=col, width=4)
        for a_, b_ in zip(P, Q): d.line([a_, b_], fill=col, width=4)
        text(img, "1 KM", 40, cx, cy + s / 2 + 40, ICE, w="Bold", u=u); text(img, "1 KM", 40, cx - s / 2 - 70, cy, ICE, w="Bold", u=u)
        text(img, "1 KM", 40, cx + s / 2 + dx / 2 + 70, cy + s / 2 + dy / 2 + 10, ICE, w="Bold", u=u)
        text(img, "ONE PUFFY CLOUD", 70, 1480, 440, WHITE, u=ease((lt - 0.6) / 0.4), maxw=700)
        pill(img, "≈ 1 BILLION M³ OF AIR", 40, 1480, 540, fill=ICE, u=ease((lt - 1.0) / 0.4))
    elif m == "elephants":
        paste(img, cloud_sprite(560), 440, 470 + bob); d = ImageDraw.Draw(img)
        text(img, "=", 140, 800, 470, GOLD)
        n = int(100 * eout((lt - 0.2) / max(1.0, dur - 0.6)))
        for k in range(n):
            i, j = k % 10, k // 10; elephant(d, 960 + i * 82, 190 + j * 62, 1.2)
        text(img, f"≈ {n} ELEPHANTS", 54, 1330, 860, GOLD, w="Black")
        text(img, "(≈ 5 tonnes each)", 30, 1330, 920, DIM, w="SemiBold")
    else:   # rain: the cloud lets go
        paste(img, cloud_sprite(1000, (200, 206, 220), (96, 106, 130)), W / 2, 330 + bob); d = ImageDraw.Draw(img); r = random.Random(4)
        for k in range(90):
            x = r.uniform(560, 1360); y = (r.uniform(0, 600) + t * 700) % 600 + 450
            d.line([(x, y), (x - 3, y + 26)], fill=ICE, width=3)
        text(img, "IT WAS ALWAYS UP THERE", 76, W / 2, 900, WHITE, u=ease((lt - 0.3) / 0.4))
    return img

def b_hail(sc, lt, dur, t):
    img = space(t); m = sc["mode"]; d = ImageDraw.Draw(img)
    if m == "ruler":
        pxcm = 32; r = 10 * pxcm; cx, cy = 720, 430
        y0 = (1 - eout((lt - 0.1) / 0.6)) * -700
        paste(img, hailstone(r), cx, cy + y0)
        u = eout((lt - 0.7) / 1.0); d = ImageDraw.Draw(img); ry = cy + r + 40
        d.rectangle([cx - r, ry, cx - r + 2 * r * u, ry + 50], fill=(240, 214, 120))
        for k in range(0, 21):
            x = cx - r + k * pxcm
            if x <= cx - r + 2 * r * u: d.line([(x, ry), (x, ry + (30 if k % 5 == 0 else 16))], fill=(60, 50, 30), width=3)
            if k % 5 == 0 and x <= cx - r + 2 * r * u + 1: d.text((x + (8 if k == 0 else -8 if k == 20 else 0), ry + 38), f"{k}", font=F(22, "Bold"), fill=(60, 50, 30), anchor="lm" if k == 0 else "rm" if k == 20 else "mm")
        text(img, "20 CM", 140, 1520, 420, GOLD, u=ease((lt - 1.2) / 0.4)); text(img, "8 INCHES ACROSS", 52, 1520, 530, WHITE, w="Bold", u=ease((lt - 1.5) / 0.4))
        pill(img, "VIVIAN, SOUTH DAKOTA · 2010", 34, 1520, 630, fill=ICE, u=ease((lt - 1.8) / 0.4))
    elif m == "weight":
        bx = 1220; tilt = 0.0
        paste(img, hailstone(170), 640, 500)
        # 1-liter bottle
        bc = (120, 190, 255); d = ImageDraw.Draw(img); top, bot, w = 300, 760, 110
        d.rounded_rectangle([bx - w, top + 90, bx + w, bot], 40, outline=(200, 225, 250), width=6)
        d.rectangle([bx - 36, top, bx + 36, top + 90], outline=(200, 225, 250), width=6); d.rectangle([bx - 44, top - 30, bx + 44, top], fill=(70, 130, 220))
        fill = ease((lt - 0.3) / 0.9)
        if fill > 0.06: d.rounded_rectangle([bx - w + 10, bot - (bot - top - 120) * fill, bx + w - 10, bot - 10], 30, fill=bc)
        text(img, "880 g", 90, 640, 790, GOLD, u=ease((lt - 0.2) / 0.4)); text(img, "1 LITER = 1,000 g", 50, bx, 830, WHITE, w="Bold", u=ease((lt - 0.8) / 0.4))
        text(img, "≈", 120, 930, 500, WHITE, u=ease((lt - 1.2) / 0.4))
    else:   # melt
        paste(img, hailstone(280), 760, 440); d = ImageDraw.Draw(img)
        for k in range(6):
            ph = (lt * 0.6 + k / 6) % 1; x = 560 + k * 80; y = 700 + ph * 150
            d.ellipse([x - 10, y - 14, x + 10, y + 14], fill=(150, 205, 250))
        d.ellipse([480, 850, 1040, 900], fill=(60, 110, 170))
        text(img, "ALREADY MELTING", 80, 1500, 440, WHITE, u=ease((lt - 0.2) / 0.4), maxw=760); pill(img, "BEFORE IT WAS MEASURED", 40, 1500, 540, fill=ICE, u=ease((lt - 0.6) / 0.4))
    return img

def b_snow(sc, lt, dur, t):
    img = space(t, rain=False); d = ImageDraw.Draw(img); base = 960; pxm = 22
    bx0, bx1 = 700, 1060; fl = 3.0 * pxm      # 8 floors, ~3 m each
    d.rectangle([bx0, base - 8 * fl, bx1, base], fill=(48, 58, 80))
    for f in range(8):
        for k in range(5):
            x = bx0 + 26 + k * 66; y = base - (f + 1) * fl + 18; d.rectangle([x, y, x + 36, y + 30], fill=(250, 210, 120) if (f * 5 + k) % 3 else (60, 70, 94))
    px = 560; ph = 1.75 * pxm; c = (200, 215, 235); d.ellipse([px - 6, base - ph, px + 6, base - ph + 12], fill=c); d.rectangle([px - 7, base - ph + 13, px + 7, base], fill=c)
    u = eout((lt - 0.2) / max(1.5, dur - 1.0)); sh = 29 * pxm * u
    snow = Image.new("RGBA", (W, H), (0, 0, 0, 0)); sd = ImageDraw.Draw(snow)
    pts = [(x, base - sh + 8 * math.sin(x * 0.01 + 1)) for x in range(300, 1460, 20)]
    sd.polygon(pts + [(1460, base), (300, base)], fill=(196, 214, 238, 120)); img.paste(snow, (0, 0), snow)
    d = ImageDraw.Draw(img); d.line(pts, fill=(235, 244, 255), width=5)
    d.rectangle([bx0, base - 8 * fl, bx1, base], outline=(150, 170, 200), width=4)
    text(img, "8 STORIES", 34, (bx0 + bx1) / 2, base - 8 * fl - 30, WHITE, w="Bold", u=1 - ease((sh - 8 * fl + 40) / 40))
    text(img, "YOU", 28, px, base - ph - 26, WHITE, w="Bold")
    d = ImageDraw.Draw(img); d.rectangle([0, base, W, H], fill=(14, 18, 30))
    r = random.Random(7)
    for k in range(120):
        x = (r.uniform(0, W) + 20 * math.sin(t + k)) % W; y = (r.uniform(0, H) + t * 80 * r.uniform(0.6, 1.2)) % base
        s_ = r.uniform(2, 4); d.ellipse([x - s_, y - s_, x + s_, y + s_], fill=(220, 230, 245))
    text(img, f"{29 * u:.0f} M", 120, 1680, 420, GOLD); text(img, "OF SNOW", 50, 1680, 520, WHITE, w="Bold", maxw=420); text(img, "IN ONE WINTER", 40, 1680, 580, WHITE, w="Bold", maxw=420)
    text(img, "(if it never melted", 28, 1680, 650, DIM, w="SemiBold", maxw=420); text(img, "or packed down)", 28, 1680, 690, DIM, w="SemiBold", maxw=420)
    return img

def b_rain(sc, lt, dur, t):
    img = space(t); d = ImageDraw.Draw(img); base = 960; pxm = 420
    u = eout((lt - 0.2) / max(1.5, dur - 0.6)); lvl = 1.825 * pxm * u
    hx, hh = 760, 1.75 * pxm; c = (200, 215, 235)
    d.ellipse([hx - 32, base - hh, hx + 32, base - hh + 64], fill=c); d.rounded_rectangle([hx - 48, base - hh + 72, hx + 48, base - hh * 0.45], 26, fill=c)
    d.rectangle([hx - 40, base - hh * 0.47, hx - 8, base], fill=c); d.rectangle([hx + 8, base - hh * 0.47, hx + 40, base], fill=c)
    water = Image.new("RGBA", (W, H), (0, 0, 0, 0)); wd = ImageDraw.Draw(water)
    pts = [(x, base - lvl + 6 * math.sin(x * 0.02 + t * 3)) for x in range(400, 1520, 10)]
    wd.polygon(pts + [(1520, base), (400, base)], fill=(60, 140, 230, 150)); img.paste(water, (0, 0), water)
    d = ImageDraw.Draw(img); d.line(pts, fill=(160, 210, 255), width=4)
    d.line([(400, 80), (400, base)], fill=(120, 140, 170), width=6); d.line([(1520, 80), (1520, base)], fill=(120, 140, 170), width=6); d.line([(400, base), (1520, base)], fill=(120, 140, 170), width=6)
    for k in range(0, 3):
        y = base - k * pxm; d.line([(1520, y), (1550, y)], fill=DIM, width=3); d.text((1565, y), f"{k} m", font=F(30, "SemiBold"), fill=DIM, anchor="lm")
    text(img, f"{1.825 * u:.2f} M", 90, 1720, 300, GOLD, maxw=380); text(img, "IN 24 HOURS", 40, 1720, 380, WHITE, w="Bold", maxw=380)
    text(img, "≈ 1.75 m", 34, hx, base - hh - 40, WHITE, w="Bold")
    return img

def b_thermo(sc, lt, dur, t):
    img = space(t); m = sc["mode"]; cx, top, bot = 520, 150, 820; tmin, tmax = -100, 20
    targets = dict(vostok=-89.2, dryice=-89.2, sat=-98.0)
    start = dict(vostok=20, dryice=-89.2, sat=-89.2)[m]
    v = start + (targets[m] - start) * eout((lt - 0.2) / 2.0)
    thermo_draw(img, cx, top, bot, tmin, tmax, v)
    marks = [(-18, "HOME FREEZER", DIM, "vostok"), (-78.5, "DRY ICE", WHITE, "dryice"), (-89.2, "VOSTOK STATION, 1983", GOLD, "vostok"), (-98, "SATELLITES: SNOW SURFACE", ICE, "sat")]
    order = ["vostok", "dryice", "sat"]; d = ImageDraw.Draw(img)
    for val, lab, col, when in marks:
        if order.index(when) > order.index(m): continue
        y = bot - (val - tmin) / (tmax - tmin) * (bot - top); fresh = when == m
        uu = ease((lt - (1.2 if fresh else 0)) / 0.4) if fresh else 1
        if uu <= 0: continue
        d.line([(cx + 56, y), (cx + 140, y)], fill=col, width=4)
        text(img, f"{val:g} °C  {lab}".replace("-", "−"), 38 if not fresh else 42, cx + 160, y + {-78.5: -16, -89.2: 6, -98: 26}.get(val, 0), col, w="Bold", anchor="lm", u=uu, maxw=1200)
    text(img, f"{v:.1f} °C".replace("-", "−"), 150, 1350, 260, GOLD if m != "sat" else ICE)
    return img

SP_T = [(0, -20.0), (2, 7.2), (90, 12.2), (117, -20.0)]     # minutes after 7:30, °C
def b_spike(sc, lt, dur, t):
    img = space(t, rain=False); m = sc["mode"]; d = ImageDraw.Draw(img)
    x0, x1, y0, y1 = 220, 1100 if m == "hook" else 1500, 860, 200
    def X(mn): return x0 + (x1 - x0) * mn / 130
    def Y(c): return y0 - (c + 25) / 40 * (y0 - y1)
    for c in (-20, -10, 0, 10):
        d.line([(x0, Y(c)), (x1, Y(c))], fill=(40, 52, 76) if c else (90, 110, 140), width=2)
        d.text((x0 - 20, Y(c)), f"{c}°".replace("-", "−"), font=F(30, "SemiBold"), fill=DIM, anchor="rm")
    for mn, lab in ((0, "7:30"), (30, "8:00"), (60, "8:30"), (90, "9:00"), (120, "9:30")):
        d.text((X(mn), y0 + 34), lab, font=F(30, "SemiBold"), fill=DIM, anchor="mm")
    n = {"hook": 4, "s1": 1, "s2": 2, "s3": 4}[m]
    if m == "hook": seg_u = 1.0
    else: seg_u = eout((lt - 0.3) / (0.6 if m == "s2" else max(1.5, dur * 0.7)))
    pts = [(X(a), Y(b)) for a, b in SP_T]
    if m == "s3":
        prev = pts[:2]; nxt = pts[1:]; segs = len(nxt) - 1; q = seg_u * segs; k = int(min(q, segs - 1e-6)); f = q - k
        line = prev + [pts[2 + j] for j in range(k)] + [(nxt[k][0] + (nxt[k + 1][0] - nxt[k][0]) * f, nxt[k][1] + (nxt[k + 1][1] - nxt[k][1]) * f)]
        line = line[:1] + line[1:]
    elif m == "s2": line = [pts[0], (pts[0][0] + (pts[1][0] - pts[0][0]) * seg_u, pts[0][1] + (pts[1][1] - pts[0][1]) * seg_u)]
    elif m == "s1": line = [pts[0]]
    else: line = pts
    if len(line) > 1:
        g = Image.new("L", (W, H), 0); ImageDraw.Draw(g).line(line, fill=255, width=26, joint="curve")
        img.paste(Image.new("RGB", (W, H), (255, 140, 60)), (0, 0), g.filter(ImageFilter.GaussianBlur(12)))
        d = ImageDraw.Draw(img); d.line(line, fill=(255, 190, 90), width=8, joint="curve")
    hx, hy = line[-1]; halo(img, hx, hy, 24, (255, 220, 160), 230); d = ImageDraw.Draw(img); d.ellipse([hx - 11, hy - 11, hx + 11, hy + 11], fill=WHITE)
    if m == "hook":
        text(img, sc["lines"][0], 190, 1500, 400, GOLD, u=1); text(img, sc["lines"][1], 84, 1500, 560, WHITE, u=1, maxw=760)
        pill(img, "TRUE STORY · 1943", 38, 1500, 680, fill=ICE)
        pill(img, "← 2 MIN", 36, X(2) + 110, Y(-7), fill=GOLD)
    else:
        lab = {"s1": "−20 °C", "s2": "+7 °C", "s3": None}[m]
        if lab: pill(img, lab, 44, hx + (110 if m == "s1" else 120), hy - 50, fill=ICE if m == "s1" else GOLD, u=ease((lt - 0.4) / 0.3))
        if m == "s2" and seg_u > 0.95: text(img, "+27 °C IN 2 MINUTES", 70, 1000, 140, GOLD, u=ease((lt - 1.0) / 0.4))
        if m == "s3" and seg_u > 0.99: text(img, "−32 °C IN 27 MINUTES", 70, 1000, 140, ICE, u=ease((lt - dur * 0.7) / 0.4))
    return img

_MAP = {}
def us_map():
    if "m" not in _MAP:
        lon_a, lon_b, lat_a, lat_b = -108, -84, 44, 26
        j0, j1 = int((lon_a + 180) / 360 * TW), int((lon_b + 180) / 360 * TW); i0, i1 = int((90 - lat_a) / 180 * TH), int((90 - lat_b) / 180 * TH)
        tex = TEX[i0:i1, j0:j1].astype(np.uint8); w = 1300; h = int(w * (lat_a - lat_b) / ((lon_b - lon_a) * math.cos(math.radians(35))))
        im = Image.fromarray(tex).resize((w, h), Image.BICUBIC).filter(ImageFilter.GaussianBlur(2))
        im = Image.fromarray((np.asarray(im).astype(np.float32) * 0.55).astype(np.uint8))
        _MAP["m"] = (im, lon_a, lon_b, lat_a, lat_b)
    return _MAP["m"]
def b_bolt(sc, lt, dur, t):
    m = sc["mode"]; img = space(t)
    if m == "sun":
        sx, sy = 520, 520; halo(img, sx, sy, 260, (255, 150, 50), 220); d = ImageDraw.Draw(img)
        d.ellipse([sx - 190, sy - 190, sx + 190, sy + 190], fill=(255, 170, 60)); d.ellipse([sx - 150, sy - 150, sx + 150, sy + 150], fill=(255, 205, 110))
        text(img, "SURFACE OF THE SUN", 40, sx, sy + 270, WHITE, w="Bold")
        if lt > 0.4: draw_bolt(img, jag(1350, 60, 1300, 760, 11, 0.2), eout((lt - 0.4) / 0.3), 8)
        text(img, "<", 140, 930, 500, GOLD, u=ease((lt - 1.0) / 0.3))
        text(img, "AIR AROUND LIGHTNING", 40, 1330, 830, GOLD, w="Bold", u=ease((lt - 0.9) / 0.4))
    elif m == "side":
        paste(img, cloud_sprite(1900, (110, 120, 145), (60, 68, 90), 9), W / 2, 260)
        k = int(lt * 1.6)
        pts = jag(-40, 420, W + 40, 380, 30 + k, 0.12, 7)
        draw_bolt(img, pts, eout((lt % 0.625) / 0.25), 6)
        r = random.Random(30 + k)
        for j in range(4):
            i = r.randint(10, len(pts) - 10); x, y = pts[i]; draw_bolt(img, jag(x, y, x + r.uniform(-200, 200), y + r.uniform(120, 260), j + k * 5, 0.3, 5), eout((lt % 0.625) / 0.25), 3, glow=False)
        text(img, "MEGAFLASH", 130, W / 2, 720, GOLD, u=ease((lt - 0.8) / 0.4)); text(img, "lightning that runs sideways", 44, W / 2, 810, WHITE, w="SemiBold", u=ease((lt - 1.1) / 0.4))
    else:   # map: zoomed real-coastline globe over the central US
        RZ, la0, lo0 = 1600, 36.0, -96.0
        if "z" not in _MAP:
            g = globe(RZ, la0, lo0, light=(0.0, 0.35, 0.94), clouds=-1)
            _MAP["z"] = g.crop((g.width // 2 - W // 2, g.height // 2 - H // 2 - 40, g.width // 2 + W // 2, g.height // 2 + H // 2 - 40))
            dm = Image.new("RGBA", (W, H), (0, 0, 0, 90)); _MAP["z"] = Image.alpha_composite(_MAP["z"], dm) if False else _MAP["z"]
        img.paste(_MAP["z"], (0, 0), _MAP["z"])
        dk = Image.new("L", (W, H), 70); img.paste(Image.new("RGB", (W, H), (6, 10, 20)), (0, 0), dk)
        def P(lat, lon):
            x, y, z = proj(RZ, la0, lo0, lat, lon); return W / 2 + x, H / 2 + y + 40
        a_, b_ = P(31.3, -94.6), P(39.1, -94.6)
        pts = jag(a_[0], a_[1], b_[0], b_[1], 77, 0.16, 6)
        draw_bolt(img, pts, eout((lt - 0.4) / 2.2), 7)
        marker(img, *a_, t, col=GOLD); marker(img, *b_, t, col=GOLD)
        pill(img, "EASTERN TEXAS", 34, a_[0] + 220, a_[1], fill=GOLD); pill(img, "NEAR KANSAS CITY", 34, b_[0] + 250, b_[1], fill=GOLD)
        pill(img, "22 OCTOBER 2017", 36, 260, 150, fill=ICE)
        mx, my = (a_[0] + b_[0]) / 2, (a_[1] + b_[1]) / 2; pill(img, "829 KM", 40, mx - 150, my, fill=WHITE, u=ease((lt - 2.4) / 0.4))
        text(img, "(path simplified)", 30, W - 60, 900, DIM, w="SemiBold", anchor="rm")
    return img

def flames(img, t, y0=900, h=120, x0=0, x1=W):
    fl = Image.new("L", (W, H), 0); fd = ImageDraw.Draw(fl)
    pts = [(x, y0 - h * (0.5 + 0.5 * math.sin(x * 0.013 + t * 5) * math.sin(x * 0.031 - t * 3.3)) ** 2) for x in range(x0, x1 + 10, 10)]
    fd.polygon(pts + [(x1, H), (x0, H)], fill=255)
    img.paste(Image.new("RGB", (W, H), (255, 110, 30)), (0, 0), fl.filter(ImageFilter.GaussianBlur(10)))
    inner = Image.new("L", (W, H), 0); ImageDraw.Draw(inner).polygon([(x, y0 - (y0 - y) * 0.5 + 20) for x, y in pts] + [(x1, H), (x0, H)], fill=255)
    img.paste(Image.new("RGB", (W, H), (255, 210, 90)), (0, 0), inner.filter(ImageFilter.GaussianBlur(8)))
    d = ImageDraw.Draw(img); d.rectangle([x0, y0 + 40, x1, H], fill=(20, 10, 8))
def b_fire(sc, lt, dur, t):
    m = sc["mode"]; img = space(t, rain=False)
    a = np.asarray(img).astype(np.float32); a[..., 0] *= 1.25; a[..., 2] *= 0.7; img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    halo(img, W / 2, 1000, 700, (200, 70, 20), 160)
    if m in ("cloud", "vortex"):
        g = eout((lt - 0.2) / 2.5) if m == "cloud" else 1.0
        # smoke column
        sm = Image.new("L", (W, H), 0); sd = ImageDraw.Draw(sm)
        for k in range(14):
            y = 860 - k * 50 * (0.4 + 0.6 * g); rr = 90 + k * 14; x = W / 2 + 30 * math.sin(k * 0.8 + t)
            sd.ellipse([x - rr, y - rr * 0.7, x + rr, y + rr * 0.7], fill=150)
        img.paste(Image.new("RGB", (W, H), (70, 60, 62)), (0, 0), sm.filter(ImageFilter.GaussianBlur(18)))
        cw = int(600 + 900 * g); paste(img, cloud_sprite(cw, (150, 140, 138), (120, 64, 40), 12), W / 2, 330 - 60 * g)
        if m == "cloud":
            pill(img, "PYROCUMULONIMBUS", 50, W / 2, 110, fill=GOLD, u=ease((lt - 1.4) / 0.4)); text(img, "a storm cloud made by a fire", 40, W / 2, 190, WHITE, w="SemiBold", u=ease((lt - 1.8) / 0.4))
    if m == "vortex":
        bx0, bx1, by0, by1 = int(W / 2 - 320), int(W / 2 + 320), 300, 900
        yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32); q = (880 - yy) / 560
        wq = 50 + 230 * np.clip(q, 0, 1) ** 1.5 + 8 * np.sin(q * 9 + t * 3)
        xr = (xx - W / 2 - 25 * np.sin(q * 4 + t * 1.5)) / wq
        inside = np.clip((1 - np.abs(xr)) * 12, 0, 1) * np.clip(q * 20, 0, 1) * np.clip((1.02 - q) * 10, 0, 1)
        u = np.arcsin(np.clip(xr, -1, 1))
        stripe = 0.5 + 0.5 * np.sin(4 * u - q * 14 + t * 9)
        shade = 0.55 + 0.45 * np.cos(u)
        hot = np.clip(1 - q * 0.9, 0, 1)
        col = (np.array([150, 40, 20], np.float32) * (1 - stripe[..., None]) + np.array([255, 170, 60], np.float32) * stripe[..., None])
        col = col * shade[..., None] * (0.55 + 0.45 * hot[..., None]) + np.array([255, 230, 150], np.float32) * (hot * stripe * 0.35)[..., None]
        a = (inside * (0.35 + 0.65 * hot)) * 255
        spr = Image.fromarray(np.dstack([np.clip(col, 0, 255), np.clip(a, 0, 255)]).astype(np.uint8), "RGBA")
        g = Image.new("L", (W, H), 0); ImageDraw.Draw(g).polygon([(W / 2 - 80, 880), (W / 2 + 80, 880), (W / 2 + 300, 320), (W / 2 - 300, 320)], fill=110)
        img.paste(Image.new("RGB", (W, H), (255, 120, 40)), (0, 0), g.filter(ImageFilter.GaussianBlur(50)))
        img.paste(spr, (bx0, by0), spr)
        pill(img, "CARR FIRE · CALIFORNIA · 2018", 38, W / 2, 120, fill=GOLD)
    flames(img, t)
    if m == "glow": text(img, "FIRE WEATHER", 130, W / 2, 400, GOLD, u=ease((lt - 0.2) / 0.4)); text(img, "big fires can make their own storms", 46, W / 2, 510, WHITE, w="SemiBold", u=ease((lt - 0.6) / 0.4))
    return img

def b_wind(sc, lt, dur, t):
    img = space(t, drift=6); m = sc["mode"]; d = ImageDraw.Draw(img); r = random.Random(2)
    for k in range(40):   # wind streaks
        y = r.uniform(80, 1000); L_ = r.uniform(120, 360); x = (r.uniform(0, W + 400) + t * 2400 * r.uniform(0.7, 1.2)) % (W + 400) - 400
        d.line([(x, y), (x + L_, y - L_ * 0.05)], fill=(70, 90, 120), width=3)
    cx, cy, R = 700, 640, 380; vmax = 450
    d.arc([cx - R, cy - R, cx + R, cy + R], 180, 360, fill=(50, 62, 88), width=34)
    target = 408 if m == "gauge" else 408; v = target * eout((lt - 0.2) / 1.6)
    d.arc([cx - R, cy - R, cx + R, cy + R], 180, 180 + 180 * v / vmax, fill=GOLD, width=34)
    if m == "ef5":
        a0 = 180 + 180 * 322 / vmax; d.arc([cx - R, cy - R, cx + R, cy + R], a0, a0 + 1.5, fill=RED, width=60)
        ax = cx + (R + 60) * math.cos(math.radians(a0)); ay = cy + (R + 60) * math.sin(math.radians(a0))
        pill(img, "EF5 STARTS ≈ 322", 32, ax - 40, ay - 30, fill=RED, ink=WHITE, u=ease((lt - 0.6) / 0.4))
    for k in range(0, vmax + 1, 50):
        a = math.radians(180 + 180 * k / vmax); d.line([(cx + (R - 40) * math.cos(a), cy + (R - 40) * math.sin(a)), (cx + (R - 70) * math.cos(a), cy + (R - 70) * math.sin(a))], fill=DIM, width=4)
        if k % 100 == 0: d.text((cx + (R - 110) * math.cos(a), cy + (R - 110) * math.sin(a)), str(k), font=F(30, "SemiBold"), fill=DIM, anchor="mm")
    a = math.radians(180 + 180 * v / vmax); d.line([(cx, cy), (cx + (R - 60) * math.cos(a), cy + (R - 60) * math.sin(a))], fill=WHITE, width=10); d.ellipse([cx - 26, cy - 26, cx + 26, cy + 26], fill=WHITE)
    text(img, f"{int(v)}", 170, cx, cy + 120, GOLD); text(img, "KM/H", 48, cx, cy + 230, WHITE, w="Bold")
    if m == "gauge":
        text(img, "ONE GUST", 90, 1460, 400, WHITE, u=ease((lt - 0.4) / 0.4)); pill(img, "≈ 253 MPH", 44, 1460, 510, fill=ICE, u=ease((lt - 0.8) / 0.4))
    else:
        text(img, "FASTER THAN", 80, 1460, 380, WHITE, u=ease((lt - 0.4) / 0.4)); text(img, "THE EF5 CUTOFF", 80, 1460, 480, GOLD, u=ease((lt - 0.7) / 0.4), maxw=720)
    return img

_HUR = {}
def hurricane_sprite(R):
    if R not in _HUR:
        S = 2 * R; yy, xx = np.mgrid[0:S, 0:S].astype(np.float32); x, y = (xx - R) / R, (yy - R) / R
        r = np.sqrt(x * x + y * y) + 1e-6; th = np.arctan2(y, x)
        nz = lowf(S, S, max(8, R // 14), 31) * 0.5 + lowf(S, S, max(4, R // 40), 32) * 0.5
        arms = 0.5 + 0.5 * np.cos(2 * (th + 4.2 * np.log(r + 0.05)))
        dens = np.clip(arms * 0.75 + nz * 0.55 - 0.25, 0, 1) * np.clip((1 - r) * 3, 0, 1)
        dens = np.maximum(dens, np.clip(1 - np.abs(r - 0.16) * 10, 0, 1) * 0.95)     # eyewall
        dens = dens * np.clip((r - 0.07) * 30, 0, 1)                                    # eye
        col = 255 * (0.75 + 0.25 * nz)
        a = np.clip(dens * 1.3, 0, 1) * 255
        _HUR[R] = Image.fromarray(np.dstack([col, col, np.clip(col * 1.03, 0, 255), a]).astype(np.uint8), "RGBA").filter(ImageFilter.GaussianBlur(1.6))
    return _HUR[R]
_OC = {}
def ocean_bg():
    if "o" not in _OC:
        a = np.array([8, 24, 56], np.float32) + (lowf(H, W, 160, 40) * 18)[..., None] * np.array([0.3, 0.8, 1.4], np.float32)
        _OC["o"] = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return _OC["o"].copy()
def plant(d, x, y, s=1.0, col=(150, 165, 190)):
    d.rectangle([x - 16 * s, y - 14 * s, x + 16 * s, y + 10 * s], fill=col)
    d.polygon([(x - 16 * s, y - 14 * s), (x - 8 * s, y - 22 * s), (x, y - 14 * s), (x + 8 * s, y - 22 * s), (x + 16 * s, y - 14 * s)], fill=col)
    d.rectangle([x + 6 * s, y - 34 * s, x + 12 * s, y - 14 * s], fill=col)
def b_hurricane(sc, lt, dur, t):
    m = sc["mode"]; img = ocean_bg()
    big = m in ("spin", "rain", "rain2"); R = 430 if big else 330
    cx, cy = (W / 2, 540) if big else (500, 540)
    spr = hurricane_sprite(R).rotate(t * 9, resample=Image.BILINEAR)
    halo(img, cx, cy, R * 0.9, (120, 150, 190), 90); paste(img, spr, cx, cy)
    if m == "tease":
        for i, s in enumerate(sc["lines"]): text(img, s, 84, 1380, 420 + i * 110, GOLD if i == 1 else WHITE, u=ease((lt - i * 0.3) / 0.35), maxw=860)
        pill(img, "STAY TO THE END", 36, 1380, 640, fill=ICE, u=ease((lt - 0.8) / 0.4))
    elif m == "spin":
        pill(img, "A GIANT HEAT ENGINE", 50, W / 2, 80, fill=GOLD, u=ease((lt - 0.3) / 0.4))
    elif m in ("rain", "rain2"):
        d = ImageDraw.Draw(img); r = random.Random(5)
        for k in range(36):   # heat 'sparks' rising out of the rain bands
            a = r.uniform(0, 6.28); q = r.uniform(0.2, 0.9) * R; ph = (lt * 0.7 + k / 36) % 1
            x, y = cx + q * math.cos(a + t * 0.16), cy + q * math.sin(a + t * 0.16) - ph * 60
            s = 7 * (1 - ph); d.ellipse([x - s, y - s, x + s, y + s], fill=(255, int(160 + 60 * ph), 80))
        pill(img, "WATER VAPOR → RAIN = HEAT" if m == "rain" else "≈ 600 TRILLION WATTS · NONSTOP", 46, W / 2, 80, fill=GOLD, u=ease((lt - 0.3) / 0.4))
    else:   # plants
        d = ImageDraw.Draw(img); n = int(200 * eout((lt - 0.3) / max(1.5, dur - 1.0)))
        for k in range(n):
            i, j = k % 20, k // 20; plant(d, 960 + i * 44, 160 + j * 56, 0.9)
        text(img, f"≈ {n}×", 110, 1380, 820, GOLD); text(img, "THE WORLD'S POWER-PLANT CAPACITY", 34, 1380, 895, WHITE, w="Bold", maxw=880)
        text(img, "(NOAA estimate)", 26, 1380, 935, DIM, w="SemiBold")
    return img

def b_recap(sc, lt, dur, t):
    img = space(t); d = ImageDraw.Draw(img)
    text(img, "QUICK RECAP", 92, W / 2, 150, GOLD, u=1)
    n = len(sc["items"])
    for i, s in enumerate(sc["items"]):
        u = ease((lt - 0.3 - i * (dur - 1.0) / n) / 0.3); y = 300 + i * 120
        if u <= 0: continue
        d.rounded_rectangle([520, y - 32, 584, y + 32], 12, outline=ICE, width=5)
        if u > 0.6: d.line([(532, y), (550, y + 20), (596, y - 36)], fill=(90, 235, 150), width=10)
        text(img, s, 62, 630, y, WHITE, anchor="lm", u=u, maxw=1150)
    return img

def b_outro(sc, lt, dur, t):
    img = space(t); horizon(img, t); d = ImageDraw.Draw(img)
    text(img, sc.get("q", "Which one sounded the MOST fake?"), 74, W / 2, 220, WHITE)
    click = sc.get("click_at", 1.6); on = ease((lt - click) / 0.25); cx, cy, w_, h_ = W / 2, 420, 300, 130
    d.rounded_rectangle([cx - w_ / 2, cy - h_ / 2, cx + w_ / 2, cy + h_ / 2], h_ // 2, fill=GOLD if on > 0.5 else (50, 56, 90), outline=WHITE, width=6)
    kx = cx - w_ / 2 + h_ / 2 + (w_ - h_) * on; d.ellipse([kx - h_ / 2 + 16, cy - h_ / 2 + 16, kx + h_ / 2 - 16, cy + h_ / 2 - 16], fill=WHITE)
    text(img, "FAKE", 60, cx - w_ / 2 - 110, cy, WHITE if on < 0.5 else DIM); text(img, "TRUE", 60, cx + w_ / 2 + 110, cy, GOLD if on >= 0.5 else DIM)
    pill(img, "SUBSCRIBE · NEW DEEP DIVE EVERY TUE & FRI", 40, W / 2, 610, fill=RED, ink=WHITE, u=ease((lt - click - 0.4) / 0.4))
    return img

BEATS = dict(cold=b_cold, chapter=b_chapter, text=b_text, counter=b_counter, compare=b_compare, stamp=b_stamp, globe=b_globe,
             cloud=b_cloud, hail=b_hail, snow=b_snow, rain=b_rain, thermo=b_thermo, spike=b_spike, bolt=b_bolt, fire=b_fire,
             wind=b_wind, hurricane=b_hurricane, recap=b_recap, outro=b_outro)
NOBLOOM = ("hail", "snow")

# ---------------- narration & score ----------------
voice, words, total = narrate(spec, lead=0.08, default_gap=0.42, tail=1.5)
n = len(voice); tt = np.arange(n) / SR; music = np.zeros(n, np.float32)
pads = [[110.0, 164.81, 220.0, 277.18], [98.0, 146.83, 196.0, 246.94], [87.31, 130.81, 174.61, 220.0], [82.41, 123.47, 164.81, 207.65]]
seg = 6.0
for i in range(int(total / seg) + 1):
    a, b = int(i * seg * SR), min(int((i + 1.4) * seg * SR), n)
    if a >= n: break
    lt = tt[a:b] - i * seg; env = np.clip(lt / 2.5, 0, 1) * np.clip((seg * 1.4 - lt) / 2.5, 0, 1)
    for f in pads[i % 4]: music[a:b] += (np.sin(2 * np.pi * f * lt) + 0.3 * np.sin(2 * np.pi * f * 1.004 * lt)) * env * 0.03
music += 0.02 * np.sin(2 * np.pi * 41.2 * tt) * (0.6 + 0.4 * np.sin(2 * np.pi * tt / 11))
for k in range(int(total * 0.6)):
    place(music, random.uniform(0, total), tone(random.choice([659.25, 880, 987.77, 1318.5]), 2.4, decay=1.6, harm=(1, 2)), 0.010)
hook_hit(music, 0.35)
for ln in spec["lines"]:
    if ln["scene"]["type"] == "chapter": place(music, ln["_s"], tone(55, 1.2, decay=3, harm=(1, 2)), 0.25); whoosh(music, ln["_s"], 0.18)
    if ln["scene"]["type"] == "stamp": place(music, ln["_s"] + 0.5 + 0.25 * len(ln["scene"]["lines"]), tone(70, 0.4, decay=14, harm=(1, 2, 3)), 0.35)
for ln in spec["lines"][1:]: whoosh(music, ln["_s"], 0.06)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.35)

cur_ch = 0
for ln in spec["lines"]:
    if ln["scene"]["type"] == "chapter": cur_ch = ln["scene"]["ch"]
    ln["_ch"] = cur_ch
NCH = max(ln["_ch"] for ln in spec["lines"])
def _ts(x): x = int(x); return f"{x // 60}:{x % 60:02d}"
_chap = ["0:00 Intro"] + [f"{_ts(ln['_s'])} {ln['scene']['ch']}. {ln['scene']['title'].title()}" for ln in spec["lines"] if ln["scene"]["type"] == "chapter"]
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
        d.text((x, y), w, font=f, fill=GOLD if on else WHITE); x += d.textlength(w + " ", font=f)

def frame(t):
    ln = core.active_line(spec, t, lead=0.05) or spec["lines"][0]
    lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]; sc = ln["scene"]
    if t < 0.05: lt = 1.5                                                                       # frame 0 = full hook
    img = BEATS[sc["type"]](sc, lt, dur, t)
    if sc["type"] not in NOBLOOM: img = bloom(img, 0.45)
    d = ImageDraw.Draw(img)
    if ln["_ch"]: d.text((W - 60, 50), f"{ln['_ch']:02d} / {NCH:02d}", font=F(34, "Bold"), fill=GOLD, anchor="ra")
    d.rounded_rectangle([44, 40, 330, 92], 22, fill=INKD); d.text((62, 48), "SOUNDS FAKE  ?!", font=F(30, "Black"), fill=(220, 225, 240))
    caption(img, t)
    d.rectangle([0, H - 6, int(W * t / total), H], fill=GOLD)
    return img.tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","):
            Image.frombytes("RGB", (W, H), frame(float(tt_))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s")
        for ln in spec["lines"]: print(f"{ln['_s']:7.1f} {ln['scene']['type']:10s} {ln['scene'].get('mode', '')}")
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
