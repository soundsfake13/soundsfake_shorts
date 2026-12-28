"""LONG-FORM (16:9, 1920x1080) — 'Sounds Fake: Deep Dive' ep15: PHYSICS THAT SOUNDS FAKE.
Look: a physics lab at night — deep navy blueprint grid with drifting particles, glowing cyan + gold accents,
clean Inter type, crisp diagram-style visuals (phase diagram, vacuum jar, superfluid cup, laser-spun dumbbell,
solar sail, Sun, energy barrier, neutrino streaks, slow-light race, temperature ladder, atom -> sugar cube).
Warm variant for Sun/heat chapters, icy variant for the cold ones.
Based on engine/long/space_deep_dive.py (via the ep14 engine structure).
Usage: python3 engine/long/ep15_physics.py spec.json out.mp4 [t1,t2,... preview]
"""
import json, math, os, random, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import core
from core import narrate, write_audio, caption_groups, group_at, ease, eout, back, tone, place, hook_hit, whoosh, SR

W, H, FPS = 1920, 1080, 30
spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]
rng = np.random.default_rng(15); random.seed(15)
FD = os.environ.get("FONT_DIR", "/usr/share/fonts/opentype/inter/").rstrip("/") + "/"
_fc = {}
def F(s, w="Black"):
    k = (int(s), w)
    if k not in _fc: _fc[k] = ImageFont.truetype(f"{FD}InterDisplay-{w}.otf", int(s))
    return _fc[k]

BG = (8, 12, 28)
CREAM, AMBER, LEAF, MOSS, DIM, RED, ICE, GOLD, VIOLET = (236, 242, 255), (80, 214, 255), (255, 196, 80), (40, 60, 110), (130, 146, 186), (240, 84, 70), (170, 225, 255), (255, 196, 80), (168, 130, 255)
INK = (8, 12, 24)
LEAD = (120, 128, 146)

# ---------------- backgrounds ----------------
def lowf(h, w, cell, seed):
    r = np.random.default_rng(seed); s = r.random((h // cell + 2, w // cell + 2)).astype(np.float32)
    return np.asarray(Image.fromarray((s * 255).astype(np.uint8)).resize((w, h), Image.BICUBIC)).astype(np.float32) / 255
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
vig = np.clip(1 - (((xx - W * 0.5) / (W * 0.8)) ** 2 + ((yy - H * 0.42) / (H * 0.9)) ** 2), 0, 1) ** 1.3
grid = (((xx % 80) < 1.5) | ((yy % 80) < 1.5)).astype(np.float32)
def mkbg(base, tint, seed, gcol):
    S = np.array(base, np.float32) * (0.45 + 0.95 * vig[..., None])
    S += (lowf(H, W, 220, seed) - 0.5)[..., None] * np.array(tint, np.float32)
    S += grid[..., None] * np.array(gcol, np.float32) * (0.3 + 0.7 * vig[..., None])
    S += np.random.default_rng(seed).normal(0, 1.8, (H, W, 1)).astype(np.float32)
    return Image.fromarray(np.clip(S, 0, 255).astype(np.uint8))
BGS = {"lab": mkbg(BG, (10, 16, 44), 3, (14, 22, 44)), "warm": mkbg((26, 12, 10), (40, 16, 6), 4, (36, 18, 12)),
       "ice": mkbg((8, 20, 34), (8, 24, 40), 5, (14, 34, 52))}

def soft_dot(r, col, a=200):
    s = int(r * 4); m = Image.new("L", (s, s), 0); ImageDraw.Draw(m).ellipse([s / 2 - r, s / 2 - r, s / 2 + r, s / 2 + r], fill=a)
    m = m.filter(ImageFilter.GaussianBlur(r * 0.45)); sp = Image.new("RGBA", (s, s), col + (0,)); sp.putalpha(m); return sp
DUST = [(rng.uniform(0, W), rng.uniform(0, H), rng.uniform(3, 12), rng.uniform(0.3, 1.0), rng.uniform(0, 6.28), int(rng.integers(0, 3))) for _ in range(30)]
DSPR = {}
def dust_spr(r, kind):
    k = (int(r), kind)
    if k not in DSPR: DSPR[k] = soft_dot(int(r), [(80, 200, 255), (255, 200, 90), (160, 130, 255)][kind], 90)
    return DSPR[k]

def bg(t, kind="lab"):
    img = BGS[kind].copy()
    for (x0, y0, r, sp, ph, k) in DUST:
        x = (x0 + 20 * sp * t) % W; y = (y0 + 12 * math.sin(t * 0.4 * sp + ph)) % H
        s = dust_spr(r, k if kind == "lab" else (1 if kind == "warm" else 0)); img.paste(s, (int(x - s.width / 2), int(y - s.height / 2)), s)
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


def arrow(d, x0, y0, x1, y1, col, w=5, hl=22):
    d.line([(x0, y0), (x1, y1)], fill=col, width=w); a = math.atan2(y1 - y0, x1 - x0)
    d.polygon([(x1, y1), (x1 - hl * math.cos(a - 0.45), y1 - hl * math.sin(a - 0.45)), (x1 - hl * math.cos(a + 0.45), y1 - hl * math.sin(a + 0.45))], fill=col)

# ---------------- shared drawings ----------------
_sun = {}
def sun(img, cx, cy, R, t=0.0):
    halo(img, cx, cy, R * 1.7, (255, 140, 40), 120); halo(img, cx, cy, R * 1.2, (255, 190, 80), 170)
    k = int(R)
    if k not in _sun:
        def dr(d, s):
            c = R * 1.1
            for i in range(14):
                u = i / 13; r = R * (1 - 0.5 * u); E(d, c, c, r, r, mix((255, 246, 200), (255, 150, 40), u ** 0.7), s)
        _sun[k] = sprite(("sun", k), int(R * 2.2), int(R * 2.2), dr)
    put(img, _sun[k], cx, cy)

def earth(R):
    def dr(d, s):
        c = R * 1.05; E(d, c, c, R, R, (40, 110, 200), s)
        for (ox, oy, rx, ry) in ((-0.35, -0.2, 0.32, 0.22), (0.25, 0.15, 0.3, 0.35), (-0.1, 0.5, 0.2, 0.12), (0.4, -0.45, 0.18, 0.1)):
            E(d, c + ox * R, c + oy * R, rx * R, ry * R, (70, 160, 90), s)
        E(d, c - 0.3 * R, c - 0.35 * R, 0.25 * R, 0.18 * R, (120, 180, 240), s)
    return sprite(("earth", int(R)), int(R * 2.1), int(R * 2.1), dr)

def person(h, col=(60, 80, 130)):
    """generic silhouette (not any real person)."""
    def dr(d, s):
        k = h / 100.0; cx = 30 * k
        E(d, cx, 11 * k, 9 * k, 10.5 * k, col, s)
        d.rounded_rectangle([(cx - 17 * k) * s, 24 * k * s, (cx + 17 * k) * s, 62 * k * s], int(9 * k * s), fill=col)
        d.rounded_rectangle([(cx - 12 * k) * s, 55 * k * s, (cx - 1.5 * k) * s, 100 * k * s], int(5 * k * s), fill=col)
        d.rounded_rectangle([(cx + 1.5 * k) * s, 55 * k * s, (cx + 12 * k) * s, 100 * k * s], int(5 * k * s), fill=col)
        for side in (-1, 1): d.rounded_rectangle([(cx + side * 17 * k - 5 * k) * s, 26 * k * s, (cx + side * 17 * k + 5 * k) * s, 62 * k * s], int(5 * k * s), fill=col)
    return sprite(("person", int(h), col), int(h * 0.62), int(h * 1.02), dr)

def cube(L, glow=1.0):
    """isometric sugar cube."""
    def dr(d, s):
        k = L / 100.0; cx, cy = 60 * k, 60 * k; a = 42 * k; b = 24 * k
        top = [(cx, cy - 2 * b), (cx + a, cy - b), (cx, cy), (cx - a, cy - b)]
        left = [(cx - a, cy - b), (cx, cy), (cx, cy + 2 * b + 4 * k), (cx - a, cy + b + 4 * k)]
        right = [(cx, cy), (cx + a, cy - b), (cx + a, cy + b + 4 * k), (cx, cy + 2 * b + 4 * k)]
        Pg(d, top, (252, 252, 255), s); Pg(d, left, (214, 222, 240), s); Pg(d, right, (184, 194, 220), s)
        r = random.Random(4)
        for _ in range(40):
            f = r.choice((top, left, right)); u, v = r.random(), r.random()
            x = f[0][0] + (f[1][0] - f[0][0]) * u + (f[3][0] - f[0][0]) * v; y = f[0][1] + (f[1][1] - f[0][1]) * u + (f[3][1] - f[0][1]) * v
            E(d, x, y, 1.6 * k, 1.6 * k, (255, 255, 255) if f is not top else (225, 230, 245), s)
    return sprite(("cube", int(L)), int(L * 1.2), int(L * 1.25), dr)

STREAKS = [(rng.uniform(0, 1), rng.uniform(-60, H + 60), rng.uniform(900, 1600), rng.uniform(40, 120), rng.uniform(-0.08, 0.08)) for _ in range(70)]
def streaks(img, t, x0=0, x1=W, ymin=0, ymax=H, n=70, col=AMBER, alpha=1.0):
    d = ImageDraw.Draw(img); span = x1 - x0 + 300
    for i, (ph, y, sp, ln, sl) in enumerate(STREAKS[:n]):
        x = x0 - 150 + (ph * span + sp * t) % span; yy_ = ymin + (y % (ymax - ymin)) + sl * (x - x0)
        c1 = mix(col, BG, 0.35 * alpha); c2 = mix(col, BG, alpha)
        d.line([(x - ln, yy_ - sl * ln), (x, yy_)], fill=c1, width=6); d.line([(x - ln * 0.6, yy_ - sl * ln * 0.6), (x, yy_)], fill=c2, width=3)
        d.ellipse([x - 4, yy_ - 4, x + 4, yy_ + 4], fill=mix((255, 255, 255), BG, alpha))

# ---------------- generic beats ----------------
def b_cold(sc, lt, dur, t):
    img = bg(t); size = sc.get("size", 124)
    streaks(img, t, n=24, alpha=0.5)
    for i, s in enumerate(sc["lines"]):
        text(img, s, size, W / 2, 380 + i * size * 1.2, AMBER if i == 1 else CREAM, glow=i == 1, u=1.0 if i == 0 else ease((lt - 0.4) / 0.4))
    if "sub" in sc: pill(img, sc["sub"], 40, W / 2, 740, fill=GOLD, u=ease((lt - 0.8) / 0.4))
    return img

def b_chapter(sc, lt, dur, t):
    img = bg(t); u = back(lt / 0.45); d = ImageDraw.Draw(img)
    sz = int(300 * (0.85 + 0.15 * min(1, u)))
    halo(img, W / 2, 420, 220, (30, 70, 130), 100)
    text(img, f"{sc['ch']:02d}", sz, W / 2, 410, AMBER, glow=True, u=min(1, u))
    text(img, sc["title"], 82, W / 2, 640, CREAM, u=ease((lt - 0.3) / 0.4))
    if "sub" in sc: text(img, sc["sub"], 42, W / 2, 732, GOLD, w="SemiBold", u=ease((lt - 0.6) / 0.4))
    p = eout(lt / 0.8); d = ImageDraw.Draw(img); d.line([(W / 2 - 560 * p, 812), (W / 2 + 560 * p, 812)], fill=MOSS, width=3)
    x = W / 2 - 560 + 1120 * ((lt * 0.3) % 1); halo(img, x, 812, 18, AMBER, 200); d.ellipse([x - 6, 806, x + 6, 818], fill=(255, 255, 255))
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
    if "note" in sc: text(img, sc["note"], 40, W / 2, 705, GOLD, w="SemiBold", u=ease((lt - 0.9) / 0.4))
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
    img = bg(t, "warm")
    for i, s in enumerate(sc["lines"]): text(img, s, 76, W / 2, 230 + i * 100, CREAM, u=ease((lt - i * 0.25) / 0.35))
    dim = 1 - 0.75 * ease((lt - 0.8) / 0.8)
    halo(img, W / 2, 560, 230 * dim + 20, (255, 150, 40), int(150 * dim)); sun(img, W / 2, 560, 150 * (0.4 + 0.6 * dim))
    put_stamp(img, sc["stamp"], W / 2, 560, lt, at=0.9, size=150)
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
    d.rounded_rectangle([cx - w_ / 2, cy - h_ / 2, cx + w_ / 2, cy + h_ / 2], h_ // 2, fill=AMBER if on > 0.5 else (34, 46, 80), outline=CREAM, width=6)
    kx = cx - w_ / 2 + h_ / 2 + (w_ - h_) * on; d.ellipse([kx - h_ / 2 + 16, cy - h_ / 2 + 16, kx + h_ / 2 - 16, cy + h_ / 2 - 16], fill=CREAM)
    text(img, "FAKE", 64, cx - w_ / 2 - 130, cy, CREAM if on < 0.5 else (64, 76, 110)); text(img, "TRUE", 64, cx + w_ / 2 + 130, cy, AMBER if on >= 0.5 else (64, 76, 110), glow=on >= 0.5)
    pill(img, "SUBSCRIBE · NEW DEEP DIVE EVERY TUE & FRI", 42, W / 2, 780, fill=RED, ink=CREAM, u=ease((lt - click - 0.4) / 0.4))
    return img

# ---------------- 7 / hook: neutrinos ----------------
def b_neutrino(sc, lt, dur, t):
    m = sc.get("mode")
    if m == "hook":
        img = bg(t); halo(img, W / 2, 660, 280, (40, 110, 200), 130)
        put(img, person(480), W / 2, 665)
        streaks(img, t, ymin=120, ymax=960)
        d = ImageDraw.Draw(img); d.rounded_rectangle([W / 2 - 720, 130, W / 2 + 720, 380], 40, fill=(6, 9, 22))
        text(img, sc["lines"][0], 104, W / 2, 200, CREAM, u=1.0)
        text(img, sc["lines"][1], 104, W / 2, 316, AMBER, glow=True, u=ease((lt - 0.25) / 0.35))
        pill(img, "EVERY SECOND", 44, W / 2 + 420, 660, fill=GOLD, u=ease((lt - 0.8) / 0.4))
        return img
    if m == "sun":
        img = bg(t); sun(img, 200, 540, 190)
        streaks(img, t, x0=300, ymin=200, ymax=880)
        put(img, earth(90), 1640, 540)
        pill(img, "NEUTRINOS", 48, 1000, 170, u=ease((lt - 0.3) / 0.4))
        text(img, "made in the Sun's core", 40, 1000, 250, ICE, w="SemiBold", u=ease((lt - 0.7) / 0.4))
        return img
    if m == "earth":
        img = bg(t); put(img, earth(300), 620, 540)
        streaks(img, t, ymin=180, ymax=900)
        d = ImageDraw.Draw(img); bx, by, s = 1420, 430, 170; u = ease((lt - 0.5) / 0.4)
        if u > 0:
            d.rounded_rectangle([bx - s / 2 - 30, by - s / 2 - 30, bx + s / 2 + 30, by + s / 2 + 30], 20, fill=(6, 9, 22))
            d.rectangle([bx - s / 2, by - s / 2, bx + s / 2, by + s / 2], outline=AMBER, width=5)
            text(img, "1 cm²", 50, bx, by, CREAM, u=u)
        v = 60 * eout((lt - 0.8) / 1.2)
        text(img, f"{int(v)} BILLION", 92, 1420, 650, AMBER, glow=v > 59, u=ease((lt - 0.8) / 0.3))
        text(img, "EVERY SECOND", 44, 1420, 740, CREAM, w="Bold", u=ease((lt - 1.0) / 0.3))
        pill(img, "STRAIGHT THROUGH THE PLANET", 38, 620, 150, fill=GOLD, u=ease((lt - 2.5) / 0.4))
        return img
    if m == "lead":
        img = bg(t); d = ImageDraw.Draw(img); y0, y1 = 420, 660
        for i in range(10):
            x = 260 + i * 160; d.rectangle([x, y0, x + 156, y1], fill=mix(LEAD, BG, 0.75 + 0.05 * (i % 2)))
        d.rectangle([260, y0, 1860, y0 + 10], fill=(160, 168, 186))
        p = (lt * 0.35) % 1; x = 120 + 1800 * p; halo(img, x, 540, 40, AMBER, 200); d = ImageDraw.Draw(img)
        d.line([(x - 120, 540), (x, 540)], fill=AMBER, width=4); d.ellipse([x - 8, 532, x + 8, 548], fill=(255, 255, 255))
        text(img, "A LIGHT-YEAR OF SOLID LEAD", 70, W / 2, 300, CREAM, u=ease(lt / 0.4))
        text(img, "≈ 9.5 TRILLION KM", 44, W / 2, 750, DIM, w="Bold", u=ease((lt - 0.6) / 0.4))
        pill(img, "PROBABLY NO HIT", 46, W / 2, 850, fill=AMBER, u=ease((lt - 2.2) / 0.4))
        return img
    # body
    img = bg(t); put(img, person(560), 640, 560); streaks(img, t, x0=0, x1=980, ymin=200, ymax=880, n=40, alpha=0.8)
    text(img, "IN A WHOLE LIFETIME:", 64, 1380, 420, CREAM, u=ease((lt - 0.3) / 0.4))
    text(img, "MAYBE ONE HIT", 110, 1380, 540, AMBER, glow=True, u=ease((lt - 0.9) / 0.4), maxw=900)
    text(img, "(or none at all)", 44, 1380, 640, DIM, w="SemiBold", u=ease((lt - 1.6) / 0.4))
    return img

# ---------------- 10 / tease: atoms & the sugar cube ----------------
def atom_icon(img, cx, cy, R, t, nuc=14):
    d = ImageDraw.Draw(img)
    for k in range(3):
        a = math.radians(k * 60 + 10)
        pts = []
        for j in range(73):
            th = j * 2 * math.pi / 72; x, y = R * math.cos(th), R * 0.36 * math.sin(th)
            pts.append((cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a)))
        d.line(pts, fill=(60, 110, 180), width=3)
        th = t * (2.2 + k * 0.4) + k * 2; x, y = R * math.cos(th), R * 0.36 * math.sin(th)
        ex, ey = cx + x * math.cos(a) - y * math.sin(a), cy + x * math.sin(a) + y * math.cos(a)
        halo(img, ex, ey, 18, AMBER, 200); d = ImageDraw.Draw(img); d.ellipse([ex - 8, ey - 8, ex + 8, ey + 8], fill=(220, 250, 255))
    halo(img, cx, cy, nuc * 2.4, GOLD, 200); d = ImageDraw.Draw(img); d.ellipse([cx - nuc, cy - nuc, cx + nuc, cy + nuc], fill=(255, 220, 140))

CROWD = [(rng.uniform(80, W - 80), rng.uniform(170, 900), int(rng.integers(0, 4))) for _ in range(520)]
CROWD_COLS = [(90, 120, 190), (120, 150, 210), (80, 100, 160), (150, 170, 220)]
def crowd(img, p, cx, cy):
    d = ImageDraw.Draw(img)
    for (x, y, c) in CROWD:
        X = x + (cx - x) * p; Y = y + (cy - y) * p; s = 9 * (1 - 0.8 * p)
        col = CROWD_COLS[c]
        d.ellipse([X - s, Y - 2.2 * s, X + s, Y - 0.2 * s], fill=col); d.rounded_rectangle([X - 1.3 * s, Y, X + 1.3 * s, Y + 2.4 * s], int(s * 0.8), fill=col)

def b_atom(sc, lt, dur, t):
    m = sc.get("mode")
    if m == "tease":
        img = bg(t); halo(img, W / 2, 640, 260, (80, 120, 200), 120)
        p = ease((lt - 0.3) / 1.6)
        if p < 1: crowd(img, p, W / 2, 640)
        put(img, cube(260 * (0.6 + 0.4 * p)), W / 2, 650)
        text(img, sc["lines"][0], 104, W / 2, 190, CREAM, u=ease(lt / 0.3))
        text(img, sc["lines"][1], 104, W / 2, 310, AMBER, glow=True, u=ease((lt - 0.4) / 0.35))
        return img
    if m == "atom":
        img = bg(t); atom_icon(img, 660, 540, 330, t)
        text(img, "ATOMS ARE", 90, 1420, 440, CREAM, u=ease((lt - 0.4) / 0.4))
        text(img, "ALMOST EMPTY", 100, 1420, 560, AMBER, glow=True, u=ease((lt - 1.0) / 0.4), maxw=820)
        return img
    if m == "stadium":
        img = bg(t); d = ImageDraw.Draw(img); cx, cy = 640, 560
        for i, (rx, ry, col) in enumerate(((560, 350, (36, 48, 84)), (505, 305, (46, 60, 100)), (450, 262, (36, 48, 84)), (380, 212, (30, 90, 60)))):
            d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=col)
        d.rounded_rectangle([cx - 235, cy - 135, cx + 235, cy + 135], 40, outline=(70, 140, 90), width=3)
        for k in range(6):
            a = t * 0.6 + k * 1.05; ex, ey = cx + 478 * math.cos(a), cy + 283 * math.sin(a)
            halo(img, ex, ey, 14, AMBER, 220); d = ImageDraw.Draw(img); d.ellipse([ex - 5, ey - 5, ex + 5, ey + 5], fill=(230, 250, 255))
        u = ease((lt - 1.0) / 0.4)
        if u > 0:
            halo(img, cx, cy, 34, GOLD, int(220 * u)); d = ImageDraw.Draw(img); d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=(255, 230, 150))
            arrow(d, cx + 220, cy - 120, cx + 24, cy - 12, GOLD, 4)
            text(img, "NUCLEUS = A PEA", 40, cx + 230, cy - 150, GOLD, w="Bold", anchor="lm", u=u)
        text(img, "IF AN ATOM", 64, 1620, 380, CREAM, u=ease(lt / 0.4), maxw=560)
        text(img, "WERE A STADIUM", 64, 1620, 460, CREAM, u=ease((lt - 0.2) / 0.4), maxw=560)
        text(img, "electrons:", 40, 1620, 620, ICE, w="SemiBold", u=ease((lt - 3.0) / 0.4))
        text(img, "OUT IN THE STANDS", 48, 1620, 680, AMBER, u=ease((lt - 3.2) / 0.4), maxw=560)
        return img
    if m == "crowd":
        img = bg(t); p = 0.25 * ease((lt - 1.8) / 2.5)
        crowd(img, p, W / 2, 560)
        d = ImageDraw.Draw(img); d.rounded_rectangle([W / 2 - 520, 440, W / 2 + 520, 680], 40, fill=(6, 9, 22))
        text(img, "8+ BILLION PEOPLE", 96, W / 2, 520, CREAM, u=ease(lt / 0.4))
        text(img, "SQUEEZE OUT THE EMPTY SPACE", 48, W / 2, 615, AMBER, w="Bold", u=ease((lt - 1.4) / 0.4))
        return img
    if m == "spoon":
        img = bg(t); d = ImageDraw.Draw(img); cx, cy = 620, 560
        d.rounded_rectangle([cx + 80, cy - 18, cx + 560, cy + 18], 18, fill=(170, 180, 200))
        d.ellipse([cx - 170, cy - 110, cx + 130, cy + 110], fill=(190, 200, 220)); d.ellipse([cx - 150, cy - 90, cx + 110, cy + 90], fill=(120, 130, 156))
        halo(img, cx - 20, cy, 120, GOLD, 200); d = ImageDraw.Draw(img); d.ellipse([cx - 120, cy - 64, cx + 80, cy + 64], fill=(255, 224, 150))
        v = eout((lt - 0.4) / 1.4)
        text(img, f"≈ {v:.1f} BILLION".replace(".0", "") if v < 0.99 else "≈ 1 BILLION", 110, 1420, 470, AMBER, glow=v > 0.98, maxw=880)
        text(img, "TONNES", 80, 1420, 590, CREAM)
        text(img, "one teaspoon of packed nuclei", 40, 1420, 680, ICE, w="SemiBold", u=ease((lt - 0.8) / 0.4))
        return img
    if m == "cube":
        img = bg(t); p = eout(lt / 1.6); halo(img, W / 2, 600, 260 * p + 10, (80, 120, 200), int(140 * p))
        if p < 1: crowd(img, 0.25 + 0.75 * p, W / 2, 600)
        if p > 0.6: put(img, cube(300), W / 2, 610, alpha=min(1, (p - 0.6) / 0.3))
        text(img, "ALL OF HUMANITY", 90, W / 2, 200, CREAM, u=ease((lt - 0.8) / 0.4))
        pill(img, "≈ THE SIZE OF A SUGAR CUBE", 46, W / 2, 870, fill=AMBER, u=ease((lt - 1.4) / 0.4))
        return img
    # heavy
    img = bg(t); d = ImageDraw.Draw(img); cx = 600
    d.rectangle([cx - 300, 760, cx + 300, 790], fill=(70, 80, 110)); d.polygon([(cx - 60, 790), (cx + 60, 790), (cx + 30, 880), (cx - 30, 880)], fill=(60, 70, 100))
    for k in range(5): a = -0.4 + k * 0.2; d.line([(cx + 40 * math.sin(a), 760), (cx + 200 * math.sin(a), 960)], fill=(40, 48, 70), width=4)
    put(img, cube(320), cx, 640)
    text(img, "≈ 500 MILLION", 110, 1360, 460, AMBER, glow=True, u=ease((lt - 0.3) / 0.4), maxw=980)
    text(img, "TONNES", 80, 1360, 580, CREAM, u=ease((lt - 0.5) / 0.4))
    text(img, "in one tiny cube", 44, 1360, 670, ICE, w="SemiBold", u=ease((lt - 1.4) / 0.4))
    return img

# ---------------- 1. triple point ----------------
PX0, PX1, PY0, PY1 = 300, 1340, 200, 860     # plot box
TPX, TPY = 640, 640                         # triple point on screen
def fus_pt(u): return (TPX - 40 * u, TPY - (TPY - PY0 - 10) * u)
def vap_pt(u): return (TPX + (PX1 - 60 - TPX) * u, TPY - (TPY - PY0 - 120) * u ** 1.6)
def sub_pt(u): return (TPX - (TPX - PX0 - 10) * u, TPY + (PY1 - 20 - TPY) * u ** 0.8)
def phase(img, lt, labels=True):
    d = ImageDraw.Draw(img)
    vap = [vap_pt(i / 40) for i in range(41)]; fus = [fus_pt(i / 20) for i in range(21)]; sub = [sub_pt(i / 30) for i in range(31)]
    d.rectangle([PX0, PY0, PX1, PY1], fill=(28, 34, 60))
    d.polygon([(PX0, PY0)] + fus[::-1] + sub + [(PX0, PY1)], fill=(36, 70, 110))
    d.polygon(fus + [(PX1, PY0)] + [(PX1, vap[-1][1])] + vap[::-1], fill=(24, 60, 130))
    for ln in (vap, fus, sub): d.line(ln, fill=CREAM, width=5)
    d.line([(PX0, PY0 - 20), (PX0, PY1), (PX1 + 20, PY1)], fill=DIM, width=4)
    text(img, "TEMPERATURE →", 34, (PX0 + PX1) / 2, PY1 + 44, DIM, w="Bold", shadow=False)
    vert_label(img, "PRESSURE →", PX0 - 40, (PY0 + PY1) / 2)
    if labels:
        text(img, "ICE", 60, 430, 380, ICE); text(img, "WATER", 60, 980, 330, AMBER); text(img, "VAPOR", 60, 1060, 760, DIM)
def vert_label(img, s, x, y):
    f = F(34, "Bold"); tw = int(ImageDraw.Draw(img).textlength(s, font=f)) + 10
    m = Image.new("L", (tw, 50), 0); ImageDraw.Draw(m).text((5, 4), s, font=f, fill=255); m = m.rotate(90, expand=True)
    img.paste(Image.new("RGB", m.size, DIM), (int(x - m.width / 2), int(y - m.height / 2)), m)
def b_triple(sc, lt, dur, t):
    img = bg(t); m = sc.get("mode"); phase(img, lt); d = ImageDraw.Draw(img)
    if m == "curve":
        u = 0.95 - 0.8 * ease((lt - 0.4) / 2.2); x, y = vap_pt(u)
        halo(img, x, y, 30, GOLD, 220); d = ImageDraw.Draw(img); d.ellipse([x - 12, y - 12, x + 12, y + 12], fill=(255, 240, 200))
        text(img, "LOWER PRESSURE", 54, 1640, 420, CREAM, maxw=520); text(img, "= LOWER", 54, 1640, 500, CREAM, maxw=520)
        text(img, "BOILING POINT", 54, 1640, 580, GOLD, maxw=520, glow=True)
    elif m == "zoom":
        p = ease((lt - 0.3) / 1.4); x, y = vap_pt(0.15 * (1 - p)); halo(img, x, y, 30, GOLD, 220); d = ImageDraw.Draw(img); d.ellipse([x - 12, y - 12, x + 12, y + 12], fill=(255, 240, 200))
        u = ease((lt - 1.6) / 0.4)
        if u > 0:
            d.line([(TPX, TPY), (TPX, PY1)], fill=GOLD, width=3); d.line([(PX0, TPY), (TPX, TPY)], fill=GOLD, width=3)
            text(img, "0.01 °C", 40, TPX, PY1 - 30, GOLD, w="Bold", u=u)
        text(img, "≈ 0.6% OF", 52, 1640, 440, CREAM, u=ease((lt - 1.0) / 0.4), maxw=520); text(img, "AIR PRESSURE", 52, 1640, 510, CREAM, u=ease((lt - 1.0) / 0.4), maxw=520)
        text(img, "0.01 °C", 70, 1640, 640, GOLD, glow=True, u=ease((lt - 2.2) / 0.4))
    else:
        r = 30 + 6 * math.sin(t * 5); halo(img, TPX, TPY, 70, GOLD, 240); d = ImageDraw.Draw(img); d.ellipse([TPX - 16, TPY - 16, TPX + 16, TPY + 16], fill=(255, 250, 220))
        pill(img, "TRIPLE POINT", 44, TPX, TPY + 80, fill=GOLD, u=ease((lt - 0.3) / 0.4))
        for i, (s, col) in enumerate((("ICE", ICE), ("+ WATER", AMBER), ("+ VAPOR", CREAM))):
            text(img, s, 80, 1640, 400 + i * 110, col, u=ease((lt - 0.8 - i * 0.4) / 0.4), glow=i == 1)
        text(img, "ALL AT ONCE", 50, 1640, 760, GOLD, w="Bold", u=ease((lt - 2.4) / 0.4))
    return img

def b_flask(sc, lt, dur, t):
    m = sc.get("mode"); img = bg(t, "ice" if m == "freeze" else "lab"); d = ImageDraw.Draw(img)
    cx, base = 680, 820
    d.rectangle([cx - 380, base, cx + 380, base + 40], fill=(60, 70, 96))
    d.chord([cx - 300, base - 640, cx + 300, base + 40], 180, 360, outline=(150, 190, 230), width=6)
    d.line([(cx - 300, base - 300), (cx - 300, base)], fill=(150, 190, 230), width=6); d.line([(cx + 300, base - 300), (cx + 300, base)], fill=(150, 190, 230), width=6)
    d.rectangle([cx + 360, base - 40, cx + 460, base + 20], fill=(70, 80, 110)); d.line([(cx + 380, base + 10), (cx + 380, base - 10)], fill=DIM, width=4)
    fz = ease((lt - 0.8) / 2.2) if m == "freeze" else 0.0
    wc = mix((200, 235, 255), (60, 140, 230), fz)
    d.rounded_rectangle([cx - 200, base - 120, cx + 200, base], 20, outline=(200, 210, 230), width=5)
    d.rectangle([cx - 192, base - 90, cx + 192, base - 6], fill=wc)
    if m == "boil" or fz < 0.6:
        r = random.Random(int(t * 12))
        for k in range(26 if m == "boil" else int(26 * (1 - fz / 0.6))):
            x = cx - 170 + ((k * 53 + t * 30) % 340); y = base - 10 - ((k * 37 + t * 140) % 80); s = 4 + (k % 4) * 2
            d.ellipse([x - s, y - s, x + s, y + s], outline=(230, 245, 255), width=2)
    if fz > 0:
        for k in range(9): d.line([(cx - 180 + k * 44, base - 88), (cx - 150 + k * 40, base - 10)], fill=mix((240, 250, 255), wc, fz), width=2)
    # air molecules being pumped out
    if m == "boil":
        r = random.Random(7)
        for k in range(int(24 * (1 - ease(lt / 2.0)))):
            x = cx - 260 + r.uniform(0, 520); y = base - 160 - r.uniform(0, 300); d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=DIM)
        text(img, "PUMP THE AIR OUT", 56, 1500, 380, CREAM, u=ease(lt / 0.4), maxw=700)
        text(img, "IT BOILS…", 110, 1500, 520, AMBER, glow=True, u=ease((lt - 1.4) / 0.4), maxw=700)
        text(img, "at room temperature", 44, 1500, 620, ICE, w="SemiBold", u=ease((lt - 2.0) / 0.4))
    else:
        temp = 20 - 20 * ease((lt - 0.2) / 2.6)
        text(img, f"{temp:+.0f} °C".replace("+0", "0").replace("-0", "0"), 110, 1500, 380, ICE if temp < 1 else CREAM, glow=temp < 1)
        text(img, "…THEN IT FREEZES", 84, 1500, 540, AMBER, glow=True, u=ease((lt - 2.2) / 0.4), maxw=760)
    return img

# ---------------- 2. superfluid helium ----------------
def cup(d, cx, top, bot, w2):
    d.line([(cx - w2, top), (cx - w2 + 20, bot), (cx + w2 - 20, bot), (cx + w2, top)], fill=(190, 210, 240), width=8, joint="curve")
HE = (120, 220, 255)
def b_helium(sc, lt, dur, t):
    m = sc.get("mode"); img = bg(t, "ice"); d = ImageDraw.Draw(img)
    if m == "cool":
        cx, top, bot = 560, 200, 760; p = eout((lt - 0.2) / 2.4)
        d.rounded_rectangle([cx - 44, top, cx + 44, bot], 44, fill=(30, 46, 70)); d.ellipse([cx - 80, bot - 40, cx + 80, bot + 120], fill=(30, 46, 70))
        lvl = top + 60 + (bot - top - 60) * (0.1 + 0.85 * p)
        d.rounded_rectangle([cx - 22, lvl, cx + 22, bot + 10], 22, fill=HE); d.ellipse([cx - 58, bot - 18, cx + 58, bot + 98], fill=HE)
        k = 300 - (300 - 2.2) * p
        text(img, f"{k:.1f} K" if k < 10 else f"{k:.0f} K", 150, 1340, 430, HE, glow=p > 0.98)
        text(img, "ABOVE ABSOLUTE ZERO", 50, 1340, 560, CREAM, w="Bold", u=ease((lt - 0.6) / 0.4))
        pill(img, "≈ −271 °C", 50, 1340, 680, fill=HE, u=ease((lt - 2.6) / 0.4))
        return img
    cx, top, bot, w2 = 760, 380, 760, 260
    lvl = 0.0
    if m == "drip": lvl = 0.35 * ease(lt / max(1.0, dur))
    ly = top + 120 + (bot - top - 120) * lvl
    halo(img, cx, (ly + bot) / 2, 260, (40, 120, 180), 90); d = ImageDraw.Draw(img)
    d.polygon([(cx - w2 + 20 * (ly - top) / (bot - top), ly), (cx + w2 - 20 * (ly - top) / (bot - top), ly), (cx + w2 - 20, bot), (cx - w2 + 20, bot)], fill=(60, 170, 230))
    for k in range(6):
        x = cx - 200 + ((k * 80 + t * 90) % 400); d.line([(x, ly + 4), (x + 40, ly + 4)], fill=(170, 235, 255), width=3)
    cup(d, cx, top, bot, w2)
    if m == "flow":
        text(img, "SUPERFLUID", 100, 1560, 420, HE, glow=True, u=ease(lt / 0.4), maxw=640)
        text(img, "ALMOST ZERO FRICTION", 44, 1560, 530, CREAM, w="Bold", u=ease((lt - 0.6) / 0.4), maxw=640)
        r = random.Random(3)
        for k in range(10):
            a = t * 1.5 + k * 0.6; x = cx + 200 * math.cos(a); y = ly + 120 + 50 * math.sin(a) * 0.5
            if ly < y < bot - 10: d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(220, 250, 255))
        return img
    if m in ("creep", "drip"):
        # film path: up the inside wall, over the rim, down the outside
        path = [(cx - w2 + 20 * (ly - top) / (bot - top) + 6, ly)] + [(cx - w2 + 6, top + 4), (cx - w2 - 6, top - 6), (cx - w2 - 14, top + 4), (cx - w2 + 8, bot + 8), (cx - w2 + 40, bot + 14)]
        segl = [math.dist(path[i], path[i + 1]) for i in range(len(path) - 1)]; tot = sum(segl)
        p = ease((lt - 0.3) / 2.6) if m == "creep" else 1.0; rem = tot * p; pts = [path[0]]
        for i, sl in enumerate(segl):
            if rem <= 0: break
            f = min(1, rem / sl); a, b = path[i], path[i + 1]; pts.append((a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)); rem -= sl
        for side in (1, -1):
            P = [(cx + (x - cx) * side, y) for x, y in pts]
            d.line(P, fill=(70, 200, 255), width=12); d.line(P, fill=(200, 245, 255), width=4)
            if p < 1: halo(img, P[-1][0], P[-1][1], 20, HE, 230); d = ImageDraw.Draw(img)
        if m == "drip":
            for side in (1, -1):
                for k in range(3):
                    ph = (t * 0.9 + k / 3) % 1; x = cx + side * (w2 - 40); y = bot + 20 + ph * 160
                    d.ellipse([x - 9, y - 12, x + 9, y + 12], fill=(120, 220, 255))
            d.ellipse([cx - w2 - 40, bot + 180, cx + w2 + 40, bot + 210], fill=(50, 140, 200))
            text(img, "IT EMPTIES", 90, 1570, 420, CREAM, u=ease(lt / 0.4), maxw=620)
            text(img, "ITS OWN CUP", 90, 1570, 520, HE, glow=True, u=ease((lt - 0.4) / 0.4), maxw=620)
        else:
            text(img, "IT CLIMBS", 100, 1570, 420, HE, glow=True, u=ease(lt / 0.4), maxw=620)
            text(img, "THE WALLS", 100, 1570, 530, CREAM, u=ease((lt - 0.4) / 0.4), maxw=620)
            text(img, "a film only nanometers thick", 38, 1570, 630, ICE, w="SemiBold", u=ease((lt - 1.4) / 0.4))
        return img
    # fountain
    tx = cx; d.rounded_rectangle([tx - 30, ly - 200, tx + 30, ly + 140], 14, outline=(190, 210, 240), width=6)
    halo(img, tx, ly + 110, 60, (255, 120, 60), 200); d = ImageDraw.Draw(img)
    for k in range(40):
        ph = (t * 1.3 + k / 40) % 1; h = 230 * math.sin(math.pi * ph); x = tx + (k % 7 - 3) * 18 * ph
        y = ly - 200 - h; d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=(150, 230, 255))
    text(img, "A FOUNTAIN", 96, 1570, 440, HE, glow=True, u=ease(lt / 0.4), maxw=620)
    text(img, "from gentle heat", 44, 1570, 540, CREAM, w="SemiBold", u=ease((lt - 0.6) / 0.4))
    return img

# ---------------- 3. spin ----------------
def disc(img, cx, cy, R, rot, col=(190, 200, 220)):
    d = ImageDraw.Draw(img); d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=(60, 70, 96), outline=col, width=6)
    for k in range(6):
        a = rot + k * math.pi / 3
        for j in range(4):
            aa = a - j * 0.08; d.line([(cx, cy), (cx + R * 0.9 * math.cos(aa), cy + R * 0.9 * math.sin(aa))], fill=mix(col, (60, 70, 96), 1 - j * 0.25), width=6)
    d.ellipse([cx - 18, cy - 18, cx + 18, cy + 18], fill=col)
def dumbbell(img, cx, cy, R, ang, alpha=1.0):
    d = ImageDraw.Draw(img); dx, dy = R * math.cos(ang), R * math.sin(ang)
    c = mix((230, 240, 255), BG, alpha)
    d.line([(cx - dx * 0.6, cy - dy * 0.6), (cx + dx * 0.6, cy + dy * 0.6)], fill=c, width=int(R * 0.22))
    for s in (-1, 1): d.ellipse([cx + s * dx - R * 0.42, cy + s * dy - R * 0.42, cx + s * dx + R * 0.42, cy + s * dy + R * 0.42], fill=c)
def chamber(img, t, cx=760, cy=540):
    d = ImageDraw.Draw(img); d.ellipse([cx - 340, cy - 340, cx + 340, cy + 340], outline=(90, 120, 170), width=8)
    d.ellipse([cx - 326, cy - 326, cx + 326, cy + 326], fill=(10, 16, 34))
    for k in range(5):
        w_ = 70 - k * 12; col = mix((120, 255, 140), (10, 16, 34), 0.25 + 0.15 * k)
        d.polygon([(cx - w_, cy + 326), (cx + w_, cy + 326), (cx + 8, cy), (cx - 8, cy)], fill=col)
    halo(img, cx, cy, 90, (120, 255, 160), 150)
def b_spin(sc, lt, dur, t):
    m = sc.get("mode"); img = bg(t)
    if m == "drill":
        disc(img, 700, 540, 260, t * 9)
        v = 500000 * eout((lt - 0.4) / 1.6)
        text(img, f"{int(v):,}", 130, 1430, 470, AMBER, glow=v > 499000, maxw=760)
        text(img, "RPM", 70, 1430, 590, CREAM)
        text(img, "a dentist's drill (top speed)", 40, 1430, 680, GOLD, w="SemiBold", u=ease((lt - 0.8) / 0.4))
        return img
    if m in ("float", "spin"):
        chamber(img, t); cy = 540 + 10 * math.sin(t * 2)
        if m == "float":
            dumbbell(img, 760, cy, 70, 0.3)
            text(img, "A GLASS DUMBBELL", 70, 1530, 420, CREAM, maxw=700, u=ease(lt / 0.4))
            text(img, "a few hundred", 46, 1530, 520, GOLD, w="SemiBold", u=ease((lt - 0.8) / 0.4)); text(img, "nanometers across", 46, 1530, 580, GOLD, w="SemiBold", u=ease((lt - 0.8) / 0.4))
            pill(img, "FLOATING ON LASER LIGHT", 40, 1530, 720, fill=(120, 255, 160), u=ease((lt - 2.0) / 0.4))
        else:
            sp = 4 + 30 * ease(lt / 1.4)
            for j in range(6): dumbbell(img, 760, cy, 70, t * sp - j * 0.22, alpha=1 - j * 0.16)
            d = ImageDraw.Draw(img)
            for j in range(3): d.arc([760 - 120 - j * 20, cy - 120 - j * 20, 760 + 120 + j * 20, cy + 120 + j * 20], (t * 400 + j * 120) % 360, (t * 400 + j * 120 + 70) % 360, fill=AMBER, width=4)
            text(img, "SPUN BY LIGHT", 90, 1530, 470, AMBER, glow=True, maxw=700, u=ease(lt / 0.4))
        return img
    # compare
    d = ImageDraw.Draw(img); disc(img, 360, 360, 110, t * 9); chamber_r = 0
    dumbbell(img, 360, 720, 60, t * 40); dumbbell(img, 360, 720, 60, t * 40 - 0.3, 0.5)
    text(img, "DENTIST'S DRILL", 50, 560, 320, CREAM, anchor="lm"); text(img, "≈ 500,000 RPM", 60, 560, 395, DIM, anchor="lm")
    text(img, "LASER-SPUN DUMBBELL", 50, 560, 680, CREAM, anchor="lm", u=ease((lt - 0.4) / 0.4)); text(img, "300,000,000,000 RPM", 72, 560, 760, AMBER, anchor="lm", glow=True, u=ease((lt - 0.6) / 0.4))
    pill(img, "≈ 600,000× FASTER", 54, 1500, 540, fill=GOLD, u=ease((lt - 1.4) / 0.4))
    return img

# ---------------- 4. solar sail ----------------
def sailcraft(L, glint=0.0):
    def dr(d, s):
        k = L / 100.0; c = 60 * k
        sq = [(c, c - 50 * k), (c + 50 * k, c), (c, c + 50 * k), (c - 50 * k, c)]
        Pg(d, sq, (170, 178, 196), s)
        for i in range(4):
            a, b = sq[i], sq[(i + 1) % 4]; Pg(d, [(c, c), a, ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)], (205, 212, 228) if i % 2 == 0 else (150, 158, 180), s)
        for (x, y) in sq: Ln(d, [(c, c), (x, y)], (110, 118, 140), 1.2 * k, s)
        for i in range(4):
            a, b = sq[i], sq[(i + 1) % 4]; m_ = ((a[0] * 0.7 + b[0] * 0.3), (a[1] * 0.7 + b[1] * 0.3)); E(d, m_[0], m_[1], 3 * k, 3 * k, (60, 80, 140), s)
        E(d, c, c, 9 * k, 9 * k, (230, 200, 120), s); E(d, c, c, 5 * k, 5 * k, (140, 110, 60), s)
    return sprite(("sail", int(L)), int(L * 1.2), int(L * 1.2), dr)
PHOT = [(rng.uniform(0, 1), rng.uniform(150, 930)) for _ in range(40)]
def photons(img, t, x0, x1, ymin=150, ymax=930, speed=500):
    d = ImageDraw.Draw(img)
    for (ph, y) in PHOT:
        if not (ymin <= y <= ymax): continue
        x = x0 + (ph * (x1 - x0) + speed * t) % (x1 - x0)
        d.line([(x - 40, y), (x, y)], fill=(255, 220, 120), width=3); d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=(255, 245, 200))
def b_sail(sc, lt, dur, t):
    m = sc.get("mode")
    if m == "push":
        img = bg(t); sun(img, 120, 540, 160)
        sx = 1180 + 60 * ease((lt - 0.8) / 3.0); photons(img, t, 300, sx)
        d = ImageDraw.Draw(img); d.rounded_rectangle([sx, 260, sx + 18, 820], 9, fill=(200, 210, 230))
        arrow(d, sx + 60, 540, sx + 260, 540, GOLD, 8, 34)
        text(img, "PUSH", 60, sx + 160, 470, GOLD, u=ease((lt - 1.0) / 0.4))
        text(img, "LIGHT CARRIES MOMENTUM", 56, W / 2, 160, CREAM, u=ease(lt / 0.4))
        return img
    img = bg(t)
    if m == "ikaros":
        sun(img, 120, 540, 150); photons(img, t, 300, 820)
        put(img, sailcraft(560), 1040, 540, rot=8 * math.sin(t * 0.3))
        text(img, "14 m", 60, 1040, 170, CREAM, u=ease((lt - 0.8) / 0.4)); d = ImageDraw.Draw(img)
        pill(img, "THINNER THAN A HUMAN HAIR", 40, 1040, 900, fill=GOLD, u=ease((lt - 2.4) / 0.4))
        text(img, "IKAROS", 70, 1640, 480, AMBER, glow=True, u=ease((lt - 0.3) / 0.4)); text(img, "2010", 50, 1640, 560, DIM, w="Bold", u=ease((lt - 0.5) / 0.4))
        return img
    if m == "force":
        d = ImageDraw.Draw(img); cx, cy = 640, 600
        d.rounded_rectangle([cx - 300, cy - 40, cx + 300, cy + 160], 30, fill=(60, 70, 96)); d.rounded_rectangle([cx - 340, cy - 70, cx + 340, cy - 40], 14, fill=(150, 160, 186))
        d.rounded_rectangle([cx - 180, cy + 10, cx + 180, cy + 120], 14, fill=(20, 40, 30))
        v = 0.1 * eout((lt - 0.4) / 1.0); text(img, f"{v:.1f} g" if v > 0.049 else "0.0 g", 76, cx, cy + 66, (120, 255, 160), shadow=False)
        d.ellipse([cx - 6, cy - 84, cx + 6, cy - 72], fill=(240, 240, 250))
        text(img, "THE FORCE OF SUNLIGHT", 52, cx, 300, CREAM, u=ease(lt / 0.4))
        text(img, "BARELY", 110, 1480, 480, AMBER, glow=True, u=ease((lt - 2.0) / 0.4)); text(img, "ANYTHING", 110, 1480, 600, AMBER, glow=True, u=ease((lt - 2.3) / 0.4))
        return img
    if m == "cruise":
        d = ImageDraw.Draw(img); p = (lt / max(1, dur)); x = 300 + 1200 * p ** 1.6
        for k in range(16): xx_ = x - 40 - k * 30; d.ellipse([xx_ - 3, 538 - 3, xx_ + 3, 538 + 3], fill=mix(GOLD, BG, 1 - k / 16))
        put(img, sailcraft(180), x, 540, rot=20)
        for (px, py, r, c) in ((260, 760, 30, (180, 120, 90)), (1500, 300, 50, (210, 170, 110)), (1700, 820, 24, (160, 190, 230))): d.ellipse([px - r, py - r, px + r, py + r], fill=c)
        v = int(10 + 290 * p ** 1.6)
        text(img, "THE PUSH NEVER STOPS", 64, W / 2, 170, CREAM, u=ease(lt / 0.4))
        pill(img, "FIRST SOLAR SAIL BETWEEN THE PLANETS", 40, W / 2, 900, fill=GOLD, u=ease((lt - 2.5) / 0.4))
        return img
    # orbit
    put(img, earth(150), 760, 540); d = ImageDraw.Draw(img)
    g = ease((lt - 0.6) / 3.0)
    d.ellipse([760 - 330, 540 - 200, 760 + 330, 540 + 200], outline=(70, 90, 130), width=3)
    rx, ry = 330 + 70 * g, 200 + 30 * g; d.ellipse([760 - rx, 540 - ry, 760 + rx, 540 + ry], outline=AMBER, width=4)
    a = t * 1.2; put(img, sailcraft(70), 760 + rx * math.cos(a), 540 + ry * math.sin(a))
    text(img, "LIGHTSAIL 2", 64, 1560, 400, AMBER, glow=True, u=ease(lt / 0.4)); text(img, "2019", 44, 1560, 470, DIM, w="Bold", u=ease(lt / 0.4))
    text(img, "+≈ 2 km", 100, 1560, 600, CREAM, u=ease((lt - 1.8) / 0.4)); text(img, "in 4 days, by sunlight", 40, 1560, 690, GOLD, w="SemiBold", u=ease((lt - 2.2) / 0.4))
    return img

# ---------------- 5. sun mass ----------------
def b_sun(sc, lt, dur, t):
    m = sc.get("mode"); img = bg(t, "warm")
    if m == "fuse":
        sun(img, 560, 540, 330); d = ImageDraw.Draw(img); cx, cy = 560, 540
        d.ellipse([cx - 110, cy - 110, cx + 110, cy + 110], outline=(255, 255, 230), width=3)
        r = random.Random(2)
        for k in range(14):
            a = r.uniform(0, 6.28) + t * 0.5; rr = r.uniform(10, 90); x, y = cx + rr * math.cos(a), cy + rr * math.sin(a)
            d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=(255, 255, 255) if k % 3 else (255, 200, 60))
        text(img, "600 MILLION", 100, 1440, 430, CREAM, u=ease((lt - 0.4) / 0.4), maxw=820)
        text(img, "TONNES OF HYDROGEN", 52, 1440, 530, GOLD, w="Bold", u=ease((lt - 0.7) / 0.4))
        pill(img, "FUSED EVERY SECOND", 44, 1440, 640, fill=GOLD, u=ease((lt - 1.4) / 0.4))
        return img
    if m == "emc":
        d = ImageDraw.Draw(img); cx, cy = 620, 520; tilt = math.radians(-6 * ease((lt - 0.8) / 1.0))
        L = 380; lx, ly = cx - L * math.cos(tilt), cy - L * math.sin(tilt); rx, ry = cx + L * math.cos(tilt), cy + L * math.sin(tilt)
        d.polygon([(cx - 50, 860), (cx + 50, 860), (cx + 10, cy), (cx - 10, cy)], fill=(90, 70, 60)); d.line([(lx, ly), (rx, ry)], fill=GOLD, width=12)
        for (px, py, lab, n) in ((lx, ly, "4 HYDROGEN", 4), (rx, ry, "1 HELIUM", 1)):
            d.rectangle([px - 140, py + 120, px + 140, py + 130], fill=(150, 120, 90)); d.line([(px, py), (px - 130, py + 120)], fill=DIM, width=3); d.line([(px, py), (px + 130, py + 120)], fill=DIM, width=3)
            for k in range(n): bx = px - (n - 1) * 34 + k * 68; d.ellipse([bx - 28, py + 60, bx + 28, py + 116], fill=(255, 255, 255) if n == 4 else (255, 200, 60))
            text(img, lab, 38, px, py + 180, CREAM, w="Bold")
        text(img, "≈ 0.7% LIGHTER", 46, rx, ry - 70, GOLD, w="Bold", u=ease((lt - 1.6) / 0.4))
        text(img, "E = mc²", 150, 1520, 520, AMBER, glow=True, u=ease((lt - 2.4) / 0.4))
        text(img, "missing mass → energy", 42, 1520, 640, CREAM, w="SemiBold", u=ease((lt - 2.8) / 0.4))
        return img
    # rays
    sun(img, 260, 540, 220); photons(img, t, 500, 1500, 300, 780, 700)
    put(img, earth(120), 1620, 540)
    text(img, "MASS → LIGHT", 90, 1000, 180, GOLD, glow=True, u=ease((lt - 0.8) / 0.4))
    text(img, "the sunshine on your face", 44, 1000, 900, CREAM, w="SemiBold", u=ease((lt - 1.4) / 0.4))
    return img

# ---------------- 6. tunnelling ----------------
def hill(x): return 520 * math.exp(-((x - 960) / 150) ** 2)
GROUND = 800
def barrier(img):
    d = ImageDraw.Draw(img); pts = [(x, GROUND - hill(x)) for x in range(200, 1721, 10)]
    d.polygon(pts + [(1720, GROUND + 10), (200, GROUND + 10)], fill=(50, 40, 90)); d.line(pts, fill=VIOLET, width=6)
    d.line([(200, GROUND), (1720, GROUND)], fill=DIM, width=3)
def proton(img, x, y, r=36):
    halo(img, x, y, r * 1.6, RED, 160); d = ImageDraw.Draw(img); d.ellipse([x - r, y - r, x + r, y + r], fill=(235, 90, 80))
    d.text((x, y - 2), "+", font=F(int(r * 1.4), "Black"), fill=(255, 235, 230), anchor="mm")
def b_tunnel(sc, lt, dur, t):
    m = sc.get("mode"); img = bg(t, "warm")
    if m == "repel":
        p = (lt % 3.0) / 3.0; gap = 520 - 360 * math.sin(math.pi * min(1, p * 1.0)) if p < 1 else 520
        proton(img, W / 2 - gap / 2, 540, 60); proton(img, W / 2 + gap / 2, 540, 60); d = ImageDraw.Draw(img)
        if gap < 300:
            arrow(d, W / 2 - gap / 2 - 80, 540, W / 2 - gap / 2 - 200, 540, CREAM, 6, 26); arrow(d, W / 2 + gap / 2 + 80, 540, W / 2 + gap / 2 + 200, 540, CREAM, 6, 26)
        text(img, "LIKE CHARGES PUSH APART", 64, W / 2, 220, CREAM, u=ease(lt / 0.4))
        return img
    barrier(img)
    if m == "bounce":
        p = (lt % 3.2) / 3.2; xpk = 760 + 120 * math.sin(math.pi * p); x = 300 + (xpk - 300) * math.sin(math.pi * p) ** 0.5
        x = 300 + 470 * math.sin(math.pi * p)
        proton(img, x, GROUND - hill(x) - 38, 34)
        text(img, "15,000,000 °C", 64, 1440, 200, GOLD, u=ease(lt / 0.4)); text(img, "STILL NOT ENOUGH", 64, 1440, 290, CREAM, u=ease((lt - 1.4) / 0.4))
        return img
    if m == "tunnel":
        d = ImageDraw.Draw(img); p = ease((lt - 0.3) / max(2.0, dur - 1.0))
        c = 300 + 700 * p; amp_in = 70 * (1 - 0.7 * ease((p - 0.75) / 0.25))
        pts = []
        for x in range(200, 860, 4):
            env = math.exp(-((x - min(c, 760)) / 120) ** 2); pts.append((x, 520 - amp_in * env * math.sin(x / 18 - t * 8)))
        d.line(pts, fill=AMBER, width=5)
        if p > 0.7:
            a2 = 26 * ease((p - 0.7) / 0.3); cx2 = 1160 + 300 * ease((p - 0.7) / 0.3)
            pts2 = [(x, 520 - a2 * math.exp(-((x - cx2) / 120) ** 2) * math.sin(x / 18 - t * 8)) for x in range(1100, 1720, 4)]
            d.line(pts2, fill=AMBER, width=5); halo(img, cx2, 520, 60, AMBER, int(120 * ease((p - 0.7) / 0.3)))
        text(img, "QUANTUM TUNNELLING", 80, W / 2, 170, AMBER, glow=True, u=ease((lt - 2.0) / 0.4))
        return img
    # odds
    img = bg(t, "warm"); d = ImageDraw.Draw(img)
    text(img, "1 IN 10", 170, 900, 430, AMBER, glow=True, u=ease(lt / 0.4))
    text(img, "28", 90, 1215, 350, AMBER, u=ease(lt / 0.4), shadow=False)
    text(img, "ten thousand trillion trillion", 46, W / 2, 590, CREAM, w="SemiBold", u=ease((lt - 0.5) / 0.4))
    text(img, "COLLISIONS SUCCEEDS", 56, W / 2, 680, GOLD, w="Bold", u=ease((lt - 0.8) / 0.4))
    pill(img, "BUT THE SUN HAS SO MANY PROTONS", 40, W / 2, 820, fill=GOLD, u=ease((lt - 2.6) / 0.4))
    return img

# ---------------- 8. slow light ----------------
def bike(L):
    def dr(d, s):
        k = L / 100.0; r = 22 * k; a, b = (28 * k, 70 * k), (100 * k, 70 * k)
        for (x, y) in (a, b): d.ellipse([(x - r) * s, (y - r) * s, (x + r) * s, (y + r) * s], outline=CREAM, width=int(4 * k * s))
        seat, crank, bar = (56 * k, 34 * k), (62 * k, 70 * k), (92 * k, 30 * k)
        Ln(d, [a, seat, crank, a], AMBER, 4 * k, s); Ln(d, [seat, bar, crank], AMBER, 4 * k, s); Ln(d, [bar, b], AMBER, 4 * k, s)
        Ln(d, [(50 * k, 28 * k), (64 * k, 28 * k)], CREAM, 5 * k, s); Ln(d, [(88 * k, 24 * k), (100 * k, 22 * k)], CREAM, 4 * k, s)
    return sprite(("bike", int(L)), int(L * 1.3), int(L), dr)
def atom_cloud(img, cx, cy, t, R=230, col=(120, 180, 255)):
    halo(img, cx, cy, R, (40, 80, 170), 150); d = ImageDraw.Draw(img); r = random.Random(9)
    for k in range(160):
        a = r.uniform(0, 6.28); rr = R * 0.75 * math.sqrt(r.random()); x = cx + rr * math.cos(a) + 3 * math.sin(t * 3 + k); y = cy + rr * 0.6 * math.sin(a) + 3 * math.cos(t * 2 + k)
        d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=col)
def b_slow(sc, lt, dur, t):
    m = sc.get("mode"); img = bg(t)
    if m == "fast":
        put(img, earth(220), 640, 540); d = ImageDraw.Draw(img)
        laps = min(7.5, 7.5 * ease((lt - 0.4) / 2.2)); a0 = -math.pi / 2; a1 = a0 + laps * 2 * math.pi
        for j in range(18):
            a = a1 - j * 0.06; d.ellipse([640 + 290 * math.cos(a) - 7, 540 + 290 * math.sin(a) - 7, 640 + 290 * math.cos(a) + 7, 540 + 290 * math.sin(a) + 7], fill=mix(GOLD, BG, 1 - j / 18))
        text(img, f"{laps:.1f}×", 140, 1420, 440, GOLD, glow=laps > 7.4); text(img, "AROUND EARTH", 56, 1420, 560, CREAM, w="Bold")
        text(img, "in one second", 44, 1420, 640, ICE, w="SemiBold")
        return img
    if m == "cloud":
        atom_cloud(img, 1100, 540, t); d = ImageDraw.Draw(img)
        p = ease(lt / 1.0); d.line([(80, 540), (80 + 800 * p, 540)], fill=(255, 90, 90), width=10); halo(img, 80 + 800 * p, 540, 30, (255, 90, 90), 200)
        text(img, "SODIUM ATOMS", 64, 1100, 200, CREAM, u=ease((lt - 0.4) / 0.4))
        pill(img, "BILLIONTHS OF A DEGREE ABOVE ABSOLUTE ZERO", 36, 1100, 880, fill=ICE, u=ease((lt - 1.6) / 0.4))
        return img
    if m == "race":
        d = ImageDraw.Draw(img); d.line([(100, 720), (1820, 720)], fill=DIM, width=4)
        for k in range(20): x = (k * 100 - t * 300) % 1820 + 50; d.line([(x, 740), (x + 40, 740)], fill=MOSS, width=4)
        x = 300 + 120 * math.sin(t * 0.8)
        put(img, bike(260), x + 520, 600)
        lx = x + 720
        for j in range(12): d = ImageDraw.Draw(img); d.ellipse([lx - j * 26 - 9, 470 - 9, lx - j * 26 + 9, 470 + 9], fill=mix(GOLD, BG, 1 - j / 12))
        halo(img, lx, 470, 50, GOLD, 220); text(img, "LIGHT", 40, lx, 400, GOLD, w="Bold")
        text(img, "17 m/s", 140, 1480, 260, AMBER, glow=True, u=ease(lt / 0.4)); text(img, "≈ 61 km/h", 60, 1480, 380, CREAM, u=ease((lt - 0.6) / 0.4))
        return img
    # stop
    atom_cloud(img, W / 2, 540, t, 280); d = ImageDraw.Draw(img)
    ph = lt / max(1.0, dur)
    if ph < 0.35: x = 200 + (W / 2 - 200) * ease(ph / 0.35)
    elif ph < 0.75: x = W / 2
    else: x = W / 2 + (W - W / 2 + 100) * ease((ph - 0.75) / 0.25)
    halo(img, x, 540, 70 + (10 * math.sin(t * 8) if 0.35 <= ph < 0.75 else 0), GOLD, 230); d = ImageDraw.Draw(img); d.ellipse([x - 16, 524, x + 16, 556], fill=(255, 250, 220))
    if 0.35 <= ph < 0.75: pill(img, "STOPPED", 56, W / 2, 220, fill=GOLD)
    elif ph >= 0.75: pill(img, "AND RELEASED", 56, W / 2, 220, fill=AMBER)
    text(img, "2001", 50, W / 2, 880, DIM, w="Bold")
    return img

# ---------------- 9. temperatures ----------------
LAD = [(-10.42, "38 TRILLIONTHS OF A DEGREE", "lab record, 2021", AMBER), (0.43, "≈ 3 K", "deep space", ICE), (2.47, "≈ 20 °C", "a nice day", CREAM),
       (7.18, "15 MILLION °C", "the Sun's core", GOLD), (12.7, "5 TRILLION °C", "lead collisions, 2012", RED)]
def ladder(img, lt, hi=None, show=5):
    d = ImageDraw.Draw(img); x = 560; YS = [870, 690, 520, 340, 170]
    d.rounded_rectangle([x - 22, 140, x + 22, 900], 22, fill=(30, 40, 70))
    for i in range(14): yy_ = 160 + i * 720 / 13; d.line([(x - 40, yy_), (x - 26, yy_)], fill=DIM, width=2)
    for i, (lg, a, b, col) in enumerate(LAD[:show]):
        y = YS[i]; on = hi is None or hi == i; c = col if on else mix(col, BG, 0.35)
        d.ellipse([x - 16, y - 16, x + 16, y + 16], fill=c)
        if on: halo(img, x, y, 40, col, 200); d = ImageDraw.Draw(img)
        text(img, a, 50 if on else 40, x + 70, y - 14, c, anchor="lm", w="Black", maxw=1250); text(img, b, 32, x + 72, y + 30, DIM if not on else CREAM, anchor="lm", w="SemiBold")
    text(img, "HOT ↑", 36, x - 60, 150, RED, anchor="rm", w="Bold"); text(img, "COLD ↓", 36, x - 60, 930, ICE, anchor="rm", w="Bold")
def b_temps(sc, lt, dur, t):
    m = sc.get("mode")
    if m == "sun": img = bg(t, "warm"); ladder(img, lt, 3, 4); return img
    if m == "smash":
        img = bg(t, "warm"); d = ImageDraw.Draw(img); p = (lt % 2.4) / 2.4; gap = 760 * (1 - p)
        r = random.Random(1); pts = [(r.uniform(-50, 50), r.uniform(-60, 60)) for _ in range(30)]
        if p < 0.85:
            for s in (-1, 1):
                cx = W / 2 + s * gap / 2
                for (ox, oy) in pts: d.ellipse([cx + ox * 0.6 - 16, 540 + oy - 16, cx + ox * 0.6 + 16, 540 + oy + 16], fill=(170, 176, 196) if (ox > 0) ^ (s > 0) else (120, 128, 150))
        else:
            f = (p - 0.85) / 0.15; halo(img, W / 2, 540, 120 + 300 * f, (255, 200, 120), int(255 * (1 - f) + 60)); d = ImageDraw.Draw(img)
        text(img, "LEAD NUCLEI", 70, W / 2, 200, CREAM, u=ease(lt / 0.4)); text(img, "at nearly the speed of light", 42, W / 2, 870, GOLD, w="SemiBold", u=ease((lt - 0.6) / 0.4))
        return img
    if m == "hot":
        img = bg(t, "warm"); halo(img, 560, 540, 300, (255, 120, 40), 200); halo(img, 560, 540, 170, (255, 220, 160), 240)
        v = 5 * eout((lt - 0.2) / 1.4)
        text(img, f"{v:.1f}".rstrip("0").rstrip(".") + " TRILLION °C" if v < 4.99 else "5 TRILLION °C", 96, 1340, 420, CREAM, glow=v > 4.9, maxw=1000)
        text(img, "> 300,000×", 120, 1340, 580, RED, glow=True, u=ease((lt - 2.2) / 0.4)); text(img, "hotter than the Sun's core", 44, 1340, 680, GOLD, w="SemiBold", u=ease((lt - 2.5) / 0.4))
        return img
    if m == "space": img = bg(t, "ice"); ladder(img, lt, 1, 4); return img
    if m == "cold":
        img = bg(t, "ice"); d = ImageDraw.Draw(img); tx = 440
        d.rectangle([tx - 70, 120, tx + 70, 940], fill=(30, 46, 70)); d.rectangle([tx - 54, 136, tx + 54, 924], fill=(12, 22, 40))
        d.polygon([(tx - 90, 120), (tx, 70), (tx + 90, 120)], fill=(50, 70, 100))
        y = 180 + 700 * ((lt * 0.28) % 1) ** 2; atom_cloud(img, tx, y, t, 46, (170, 230, 255))
        text(img, "DROP TOWER", 40, tx + 100, 860, DIM, w="Bold", anchor="lm")
        text(img, "38", 220, 1280, 360, AMBER, glow=True, u=ease((lt - 1.6) / 0.4))
        text(img, "TRILLIONTHS", 84, 1280, 520, CREAM, u=ease((lt - 1.9) / 0.4)); text(img, "OF A DEGREE", 64, 1280, 610, CREAM, u=ease((lt - 2.1) / 0.4))
        text(img, "above absolute zero", 44, 1280, 700, ICE, w="SemiBold", u=ease((lt - 2.4) / 0.4))
        return img
    img = bg(t, "ice"); ladder(img, lt, 0, 5)
    pill(img, "TENS OF BILLIONS × COLDER THAN SPACE", 38, 1300, 520, fill=AMBER, u=ease((lt - 0.6) / 0.4))
    return img

BEATS = dict(cold=b_cold, chapter=b_chapter, text=b_text, counter=b_counter, stamp=b_stamp, recap=b_recap, outro=b_outro,
             neutrino=b_neutrino, atom=b_atom, triple=b_triple, flask=b_flask, helium=b_helium, spin=b_spin, sail=b_sail,
             sun=b_sun, tunnel=b_tunnel, slow=b_slow, temps=b_temps)

# ---------------- narration & score (cool pads + glassy plucks in A minor) ----------------
voice, words, total = narrate(spec, lead=0.08, default_gap=0.42, tail=1.5)
n = len(voice); tt = np.arange(n) / SR; music = np.zeros(n, np.float32)
pads = [[110.0, 164.81, 220.0, 261.63], [87.31, 130.81, 174.61, 220.0], [98.0, 146.83, 196.0, 246.94], [82.41, 123.47, 164.81, 207.65]]
seg = 6.0
for i in range(int(total / seg) + 1):
    a, b = int(i * seg * SR), min(int((i + 1.4) * seg * SR), n)
    if a >= n: break
    lt = tt[a:b] - i * seg; env = np.clip(lt / 2.5, 0, 1) * np.clip((seg * 1.4 - lt) / 2.5, 0, 1)
    for f in pads[i % 4]: music[a:b] += (np.sin(2 * np.pi * f * lt) + 0.3 * np.sin(2 * np.pi * f * 1.003 * lt)) * env * 0.024
scale = [440.0, 523.25, 587.33, 659.25, 783.99, 880.0, 1046.5]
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
    d.rounded_rectangle([x - 28, y - 14, x + tw + 28, y + size + 18], 24, fill=(6, 9, 22))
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
    d.rounded_rectangle([44, 40, 330, 92], 24, fill=(6, 9, 22)); d.text((62, 48), "SOUNDS FAKE  ?!", font=F(30, "Black"), fill=CREAM)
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
