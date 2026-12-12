"""Day 76 — LEAF-COLLAGE style (forgetful squirrels plant forests).
An autumn nature scrapbook brought to life in stop-motion:
- warm kraft-paper board (mottled tone + paper fibres), scanned-print grain and vignette over the whole frame;
- procedural PRESSED LEAVES (maple / oak / beech outlines, two-colour mottled pigment, darkened dried edges,
  lighter veins, thin flat shadows) in rust, mustard, scarlet, olive and forest green;
- cut-paper characters with white sticker borders: a rust-orange squirrel built from layered card shapes
  (scalloped curled tail that sways), acorn stickers, a cut-paper oak made of stacked pressed leaves, a sun disc;
- torn cream paper scraps for titles (Young Serif) with washi-tape strips; handwritten pencil notes (Kalam);
- stop-motion motion language: everything jitters on 12 fps, scraps slap down (scale + shadow settle);
- cuts are SCRAPBOOK PAGE TURNS (the next page slides in from the right with a soft edge shadow);
- ending: a twig switch whose acorn knob ROLLS from FAKE to TRUE while the framing leaves turn from green to autumn.
Music: original plucked-ukulele progression (C–Am–F–G), soft bass, shaker, sticker pops, leaf-rustle cuts.
Usage: python3 engine/styles/day76_leafcollage.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys, zlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

_F = {}
def F(kind, s):
    k = (kind, int(s))
    if k not in _F:
        name = {"h": "YoungSerif-Regular.ttf", "k": "Kalam-Bold.ttf"}[kind]
        _F[k] = ImageFont.truetype(f"{FONTS}/{name}", int(s))
    return _F[k]

KRAFT, CREAM, INK = (194, 158, 116), (245, 236, 214), (44, 29, 19)
RUST, MUST, SCAR = (176, 66, 34), (222, 160, 44), (160, 36, 28)
FOREST, OLIVE, BARK, SOIL = (50, 92, 56), (122, 132, 58), (104, 70, 44), (88, 58, 38)
GREENS = [(FOREST, (104, 140, 62)), (OLIVE, (150, 160, 70)), ((70, 112, 60), (130, 150, 64))]
AUTUMN = [(RUST, MUST), (SCAR, (214, 92, 40)), (MUST, (236, 200, 96)), (OLIVE, MUST), ((150, 54, 30), (200, 120, 40))]

def R(seed): return np.random.default_rng(seed)
def crc(s): return zlib.crc32(str(s).encode())

def lowfreq(h, w, seed, cells=6):
    a = (R(seed).random((cells, cells)) * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(a).resize((w, h), Image.BICUBIC), np.float32) / 255

# ---------- board + grain ----------
def make_kraft():
    r = R(76)
    n = 0.6 * lowfreq(H, W, 1, 5) + 0.4 * lowfreq(H, W, 2, 23)
    base = np.array(KRAFT, np.float32) * (0.9 + 0.16 * n[..., None])
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).convert("RGBA")
    lay = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    for _ in range(3000):
        x, y = r.random() * W, r.random() * H; a = r.random() * math.pi; l = 6 + r.random() * 26
        c = (90, 58, 28, int(16 + r.random() * 30)) if r.random() < 0.6 else (244, 224, 184, int(18 + r.random() * 30))
        d.line([(x, y), (x + l * math.cos(a), y + l * math.sin(a))], fill=c, width=1)
    im.alpha_composite(lay)
    return im.convert("RGB")
BOARD = make_kraft()
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
GRAIN = ((1 - 0.2 * (((_xx - W / 2) / (W * 0.78)) ** 2 + ((_yy - H / 2) / (H * 0.72)) ** 2))
         * (1 + 0.022 * R(5).normal(0, 1, (H, W)).astype(np.float32)))[..., None]
del _yy, _xx

# ---------- sprite helpers ----------
def with_shadow(spr, off=(6, 8), blur=6, op=0.38, pad=24):
    w, h = spr.size; c = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    sh = Image.new("L", c.size, 0); sh.paste(spr.getchannel("A"), (pad + off[0], pad + off[1]))
    sh = sh.filter(ImageFilter.GaussianBlur(blur)).point(lambda v: int(v * op))
    shadow = Image.new("RGBA", c.size, (40, 24, 10, 0)); shadow.putalpha(sh)
    c.alpha_composite(shadow); c.alpha_composite(spr, (pad, pad)); return c

def sticker(im, border):
    """white cut-out border around an RGBA sprite."""
    a = im.getchannel("A").filter(ImageFilter.MaxFilter(border | 1))
    base = Image.new("RGBA", im.size, (250, 246, 236, 0)); base.putalpha(a)
    base.alpha_composite(im); return base

def put(fr, spr, cx, cy, rot=0.0, scale=1.0, flip=False):
    if flip: spr = spr.transpose(Image.FLIP_LEFT_RIGHT)
    if abs(scale - 1) > 1e-3: spr = spr.resize((max(1, int(spr.width * scale)), max(1, int(spr.height * scale))), Image.BILINEAR)
    if abs(rot) > 0.05: spr = spr.rotate(rot, Image.BICUBIC, expand=True)
    fr.paste(spr, (int(cx - spr.width / 2), int(cy - spr.height / 2)), spr)

def jit(key, lt, amp=2.0, fps=12):
    r = R(crc(key) * 977 + int(lt * fps))
    return r.uniform(-amp, amp), r.uniform(-amp, amp), r.uniform(-0.5, 0.5) * amp / 2

def torn_rect(w, h, seed, amp=5, step=13):
    r = R(seed); pts = []
    for x in np.arange(0, w, step): pts.append((x, r.uniform(0, amp)))
    for y in np.arange(0, h, step): pts.append((w - r.uniform(0, amp), y))
    for x in np.arange(w, 0, -step): pts.append((x, h - r.uniform(0, amp)))
    for y in np.arange(h, 0, -step): pts.append((r.uniform(0, amp), y))
    return pts

_C = {}
def cached(key, fn):
    if key not in _C: _C[key] = fn()
    return _C[key]

def tape(w, col, rot, seed):
    def mk():
        h = 46; im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        zz = [(0, 0)] + [(w, 0)] + [(w - (6 if i % 2 else 0), i * 6) for i in range(h // 6 + 1)] + [(0 + (6 if i % 2 else 0), h - i * 6) for i in range(h // 6 + 1)]
        d.polygon([(0, 0), (w, 0)] + [(w - (7 if i % 2 else 0), i * h / 8) for i in range(9)] + [(w, h), (0, h)]
                  + [((7 if i % 2 else 0), h - i * h / 8) for i in range(9)], fill=col + (175,))
        for x in range(-h, w, 22): d.line([(x, h), (x + h, 0)], fill=(255, 255, 255, 60), width=7)
        return im.rotate(rot, Image.BICUBIC, expand=True)
    return cached(("tape", w, col, rot, seed), mk)

def scrap(text, size, fg=INK, bg=CREAM, font="h", rot=0.0, seed=0, padx=30, pady=18):
    def mk():
        f = F(font, size); bb = f.getbbox(text); tw = f.getlength(text); th = bb[3] - bb[1]
        w, h = int(tw + 2 * padx), int(th + 2 * pady); m = 8
        im = Image.new("RGBA", (w + 2 * m, h + 2 * m), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        d.polygon([(x + m, y + m) for x, y in torn_rect(w, h, seed + crc(text) % 999)], fill=bg + (255,))
        tex = lowfreq(im.height, im.width, crc(text) % 997, 7)
        arr = np.asarray(im, np.float32); arr[..., :3] *= (0.93 + 0.09 * tex)[..., None]
        im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA"); d = ImageDraw.Draw(im)
        d.text((m + padx, m + pady - bb[1]), text, font=f, fill=fg)
        return with_shadow(im.rotate(rot, Image.BICUBIC, expand=True), (5, 8), 5, 0.42)
    return cached(("scrap", text, size, fg, bg, font, rot, seed), mk)

ROTS = [-2.2, 1.6, -1.3, 2.0, -1.8]
TAPES = [(120, 170, 160), (226, 170, 150), (200, 186, 120), (160, 150, 200)]
def scraps(fr, rows, y, lt=None, stag=0.13, gap=6, key="s"):
    """rows: (text, size, fg, bg). Stacked, centred, slapped down one after another when lt is given."""
    for i, row in enumerate(rows):
        text, size, fg, bg = row
        spr = scrap(text, size, fg, bg, rot=ROTS[i % 5], seed=i)
        while spr.width > W - 70 and size > 40:
            size -= 6; spr = scrap(text, size, fg, bg, rot=ROTS[i % 5], seed=i)
        hh = spr.height - 64; sc = 1.0
        if lt is not None:
            u = (lt - i * stag) / 0.2
            if u <= 0: y += hh + gap; continue
            sc = 1 + 0.22 * (1 - eout(u))
        dx, dy, dr = jit(key + text, lt or 0.0, 1.6)
        put(fr, spr, W / 2 + dx, y + hh / 2 + dy, dr, sc)
        if i == 0:
            tp = tape(150, TAPES[crc(text) % 4], 8 * (1 if i % 2 else -1), i)
            put(fr, tp, W / 2 + dx - spr.width * 0.44 * (1 if crc(text) % 2 else -1), y - 8 + dy)
        y += hh + gap
    return y

def note(d, s, x, y, size=52, fill=INK, anchor="mm", rot=0):
    d.text((x, y), s, font=F("k", size), fill=fill, anchor=anchor)

# ---------- pressed leaves ----------
def leaf_shape(kind, n=180):
    if kind == "maple":
        lobes = [(-math.pi / 2, 1.0), (-math.pi / 2 - 1.05, 0.86), (-math.pi / 2 + 1.05, 0.86),
                 (-math.pi / 2 - 2.1, 0.58), (-math.pi / 2 + 2.1, 0.58)]
        pts = []
        for i in range(n):
            th = -math.pi + 2 * math.pi * i / n; r = 0.16
            for a, am in lobes:
                dth = math.atan2(math.sin(th - a), math.cos(th - a))
                r = max(r, 0.16 + 0.34 * am * math.exp(-(dth / 0.24) ** 2))
            if r > 0.24: r += 0.022 * math.sin(th * 30)
            pts.append((r * math.cos(th), r * math.sin(th) + 0.06))
        veins = [((0, 0.06), (0.5 * am * math.cos(a) * 0.95, 0.06 + 0.5 * am * math.sin(a) * 0.95)) for a, am in lobes]
        return pts, veins, (0, 0.06)
    side = []
    for i in range(n // 2 + 1):
        s = i / (n // 2)
        if kind == "oak": w = 0.25 * math.sin(math.pi * min(1, s * 1.04)) ** 0.7 * (0.7 + 0.3 * math.cos(2 * math.pi * 4.5 * s))
        else: w = 0.21 * math.sin(math.pi * s) ** 0.8 * (1 + 0.05 * math.sin(80 * s))
        side.append((w, -0.48 + 0.92 * s))
    pts = side + [(-x, y) for x, y in reversed(side)]
    veins = [((0, -0.45), (0, 0.44))]
    for s in np.linspace(0.18, 0.82, 6):
        y = -0.48 + 0.92 * s; wx = dict((round(p[1], 3), p[0]) for p in side)
        w = max(p[0] for p in side if abs(p[1] - y) < 0.03) * 0.85
        for sg in (-1, 1): veins.append(((0, y + 0.03), (sg * w, y - 0.05)))
    return pts, veins, (0, 0.44)

def leaf(kind, cols, L, rot=0, seed=0):
    L = int(L); rot = int(rot)
    def mk():
        S = 2; N = int(L * 1.3 * S) // 2 * 2; sc = L * S
        P = lambda x, y: (N / 2 + x * sc, N / 2 + y * sc)
        pts, veins, base = leaf_shape(kind)
        m = Image.new("L", (N, N), 0); d = ImageDraw.Draw(m)
        d.polygon([P(x, y) for x, y in pts], fill=255)
        d.line([P(*base), P(base[0] + 0.03, base[1] + 0.17)], fill=255, width=max(3, int(sc * 0.024)))
        ma = np.asarray(m, np.float32) / 255
        tt = np.clip(lowfreq(N, N, seed, 4) * 0.7 + lowfreq(N, N, seed + 7, 13) * 0.3, 0, 1)[..., None]
        col = np.array(cols[0], np.float32) * (1 - tt) + np.array(cols[1], np.float32) * tt
        bl = np.asarray(m.filter(ImageFilter.GaussianBlur(sc * 0.045)), np.float32) / 255
        col *= (1 - 0.5 * np.clip(1 - bl, 0, 1) * ma)[..., None]
        v = Image.new("L", (N, N), 0); dv = ImageDraw.Draw(v)
        for a, b in veins: dv.line([P(*a), P(*b)], fill=255, width=max(2, int(sc * (0.012 if a[0] == 0 and b[0] == 0 else 0.008))))
        va = np.asarray(v.filter(ImageFilter.GaussianBlur(1.2)), np.float32) / 255
        col = col + (255 - col) * 0.3 * va[..., None]
        rgba = np.dstack([np.clip(col, 0, 255), ma * 247]).astype(np.uint8)
        im = Image.fromarray(rgba, "RGBA").resize((N // S, N // S), Image.LANCZOS)
        return with_shadow(im.rotate(rot, Image.BICUBIC, expand=True), (4, 6), 4, 0.32, pad=14)
    return cached(("leaf", kind, cols, L, rot, seed), mk)

# ---------- cut-paper acorn & squirrel ----------
def acorn_img(L, border=True):
    def mk():
        S = 3; N = int(L * 1.3 * S); u = L * S
        im = Image.new("RGBA", (N, N), (0, 0, 0, 0)); d = ImageDraw.Draw(im); cx = N / 2
        d.polygon([(cx - 0.12 * u, N * 0.62 + 0.3 * u), (cx + 0.12 * u, N * 0.62 + 0.3 * u), (cx, N * 0.62 + 0.45 * u)], fill=(150, 98, 50))
        d.ellipse([cx - 0.3 * u, N * 0.6 - 0.32 * u, cx + 0.3 * u, N * 0.6 + 0.36 * u], fill=(198, 140, 72))
        d.ellipse([cx - 0.2 * u, N * 0.6 - 0.18 * u, cx - 0.05 * u, N * 0.6 + 0.2 * u], fill=(226, 180, 112))
        d.rectangle([cx - 0.04 * u, N * 0.2 - 0.12 * u, cx + 0.04 * u, N * 0.25], fill=(90, 56, 30))
        d.chord([cx - 0.38 * u, N * 0.38 - 0.2 * u, cx + 0.38 * u, N * 0.38 + 0.26 * u], 180, 360, fill=(108, 70, 40))
        d.rectangle([cx - 0.38 * u, N * 0.38 + 0.02 * u, cx + 0.38 * u, N * 0.38 + 0.07 * u], fill=(108, 70, 40))
        for i in range(-3, 4):
            for j in range(3):
                x = cx + i * 0.095 * u + (0.047 * u if j % 2 else 0); y = N * 0.38 - 0.13 * u + j * 0.075 * u
                if abs(x - cx) < 0.34 * u - j * 0.02 * u: d.ellipse([x - 0.022 * u, y - 0.018 * u, x + 0.022 * u, y + 0.018 * u], fill=(80, 50, 28))
        if border: im = sticker(im, int(0.07 * u))
        im = im.resize((N // S, N // S), Image.LANCZOS)
        return with_shadow(im, (4, 6), 4, 0.4, pad=14)
    return cached(("acorn", int(L), border), mk)

def catmull(pts, n=80):
    P = [pts[0]] + pts + [pts[-1]]; out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for k in range(n // (len(P) - 3)):
            t = k / (n // (len(P) - 3))
            out.append(tuple(0.5 * ((2 * p1[j]) + (-p0[j] + p2[j]) * t + (2 * p0[j] - 5 * p1[j] + 4 * p2[j] - p3[j]) * t * t
                                    + (-p0[j] + 3 * p1[j] - 3 * p2[j] + p3[j]) * t ** 3) for j in range(2)))
    out.append(pts[-1]); return out

def squirrel(L, ta=0, carry=True):
    ta = int(ta)
    def mk():
        S = L * 2 / 600; N = int(620 * S)
        im = Image.new("RGBA", (N, N), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        P = lambda x, y: (x * S + 10 * S, y * S + 10 * S)
        def E(cx, cy, rx, ry, fill, ol=0):
            a, b = P(cx - rx - ol, cy - ry - ol), P(cx + rx + ol, cy + ry + ol); d.ellipse([a, b], fill=fill)
        TAIL, BODY, DARK, BELLY, LITE = (204, 108, 56), (176, 76, 40), (118, 46, 24), (242, 216, 172), (228, 146, 86)
        ctrl = [(250, 480), (150, 445), (92, 330), (104, 205), (172, 118), (262, 104), (300, 168)]
        a = math.radians(ta); bx, by = ctrl[0]
        ctrl = [(bx + (x - bx) * math.cos(a) - (y - by) * math.sin(a), by + (x - bx) * math.sin(a) + (y - by) * math.cos(a)) for x, y in ctrl]
        path = catmull(ctrl, 72)
        rad = [34 + 52 * math.sin(math.pi * min(1, (k / len(path)) * 1.15)) + 12 for k in range(len(path))]
        for (x, y), r in zip(path, rad): E(x, y, r, r, DARK, 5)
        for (x, y), r in zip(path, rad): E(x, y, r, r, TAIL)
        for (x, y), r in zip(path[6:-4], rad[6:-4]): E(x + 8, y + 4, r * 0.42, r * 0.42, LITE)
        for spec_ in [(300, 470, 85, 66), (335, 405, 98, 128)]:
            E(*spec_, DARK, 5); E(*spec_, BODY)
        E(388, 425, 46, 86, BELLY)
        E(395, 545, 78, 24, DARK, 5); E(395, 545, 78, 24, BODY)
        d.polygon([P(352, 200), P(370, 118), P(410, 186)], fill=DARK)
        d.polygon([P(358, 196), P(372, 130), P(402, 186)], fill=BODY)
        d.polygon([P(368, 186), P(374, 146), P(392, 184)], fill=LITE)
        E(398, 252, 72, 70, DARK, 5); E(398, 252, 72, 70, BODY)
        E(458, 275, 50, 38, DARK, 4); E(458, 275, 50, 38, BODY)
        E(440, 298, 30, 18, BELLY)
        E(426, 242, 12, 12, INK); E(430, 238, 4, 4, (255, 255, 255))
        E(505, 265, 9, 8, INK)
        if carry:
            ac = acorn_img(int(95 * S / 2 * 2), border=False).resize((int(150 * S), int(150 * S)), Image.LANCZOS)
            im.alpha_composite(ac, (int(P(455, 378)[0] - ac.width / 2), int(P(455, 378)[1] - ac.height / 2)))
            E(432, 372, 20, 15, DARK, 3); E(432, 372, 20, 15, BODY)
            E(478, 368, 18, 14, DARK, 3); E(478, 368, 18, 14, BODY)
        im = sticker(im, max(5, int(11 * S)))
        im = im.resize((N // 2, N // 2), Image.LANCZOS)
        return with_shadow(im, (7, 10), 7, 0.42)
    return cached(("sq", int(L), ta, carry), mk)

def squirrel_at(fr, x, y, L, lt, key="sq", flip=False, carry=True, hop=0.0):
    ta = [0, 4, 8, 4][int(lt * 6) % 4]
    dx, dy, dr = jit(key, lt, 1.5)
    put(fr, squirrel(L, ta, carry), x + dx, y + dy - hop, dr, flip=flip)

# ---------- plants ----------
def sapling(fr, x, yb, g, seed=0, maxh=520):
    """g 0..1 growth. Stem = tapered brown card strip; pressed leaves pop on as it rises."""
    if g <= 0: return
    d = ImageDraw.Draw(fr); h = maxh * g; r = R(seed)
    bend = r.uniform(-30, 30)
    pts_l, pts_r = [], []
    for k in range(13):
        u = k / 12; yy = yb - h * u; xx = x + bend * math.sin(u * math.pi * 0.8) * g
        w = (4 + 12 * g) * (1 - 0.75 * u) + 2
        pts_l.append((xx - w / 2, yy)); pts_r.append((xx + w / 2, yy))
    d.polygon([(p[0] + 5, p[1] + 6) for p in pts_l + pts_r[::-1]], fill=(120, 92, 62))
    d.polygon(pts_l + pts_r[::-1], fill=BARK)
    for j, fu in enumerate([0.3, 0.45, 0.6, 0.72, 0.84, 0.95, 1.0]):
        if g < 0.15 + fu * 0.55: continue
        pop = eout((g - (0.15 + fu * 0.55)) / 0.12)
        u = fu; yy = yb - h * u; xx = x + bend * math.sin(u * math.pi * 0.8) * g
        side = -1 if j % 2 else 1
        if j == 6: side = 0
        Ls = (40 + 90 * g) * (0.75 + 0.25 * (1 - u)) * pop
        if Ls < 8: continue
        rot = -side * 55 + (0 if side else r.uniform(-10, 10))
        spr = leaf("oval" if seed % 2 else "oak", GREENS[(seed + j) % 3], max(10, int(Ls / 6) * 6), int(rot / 5) * 5, seed + j)
        put(fr, spr, xx + side * Ls * 0.45, yy - Ls * (0.25 if side else 0.45))

def oak_tree(Wd=560):
    def mk():
        Hh = int(Wd * 1.65); im = Image.new("RGBA", (Wd, Hh), (0, 0, 0, 0)); d = ImageDraw.Draw(im); r = R(9)
        cx = Wd / 2
        trunk = [(cx - 55, Hh), (cx - 36, Hh * 0.55), (cx - 120, Hh * 0.38), (cx - 96, Hh * 0.36), (cx - 20, Hh * 0.48),
                 (cx + 8, Hh * 0.33), (cx + 28, Hh * 0.33), (cx + 26, Hh * 0.47), (cx + 110, Hh * 0.37), (cx + 128, Hh * 0.39),
                 (cx + 40, Hh * 0.56), (cx + 60, Hh)]
        d.polygon([(x + 6, y + 8) for x, y in trunk], fill=(70, 46, 28)); d.polygon(trunk, fill=BARK)
        for i in range(14):
            y0 = Hh * (0.6 + 0.4 * r.random()); x0 = cx - 30 + 60 * r.random()
            d.line([(x0, y0), (x0 + r.uniform(-6, 6), y0 - 40 - 40 * r.random())], fill=(76, 50, 30), width=3)
        for i in range(7):   # cut-paper canopy masses
            a = i / 7 * 2 * math.pi; rx, ry = Wd * 0.2, Wd * 0.17
            x, y = cx + math.cos(a) * Wd * 0.24, Hh * 0.28 + math.sin(a) * Wd * 0.16
            d.ellipse([x - rx - 5, y - ry - 5, x + rx + 5, y + ry + 5], fill=(34, 64, 40))
        for i in range(7):
            a = i / 7 * 2 * math.pi; rx, ry = Wd * 0.2, Wd * 0.17
            x, y = cx + math.cos(a) * Wd * 0.24, Hh * 0.28 + math.sin(a) * Wd * 0.16
            d.ellipse([x - rx, y - ry, x + rx, y + ry], fill=(52, 90, 54))
        d.ellipse([cx - Wd * 0.26, Hh * 0.28 - Wd * 0.2, cx + Wd * 0.26, Hh * 0.28 + Wd * 0.2], fill=(52, 90, 54))
        for i in range(58):
            a = r.random() * 2 * math.pi; rr = math.sqrt(r.random())
            x, y = cx + math.cos(a) * Wd * 0.4 * rr, Hh * 0.28 + math.sin(a) * Wd * 0.32 * rr
            cols = GREENS[i % 3] if i % 7 else (OLIVE, MUST)
            spr = leaf("oak", cols, int(70 + 30 * r.random()), int(r.uniform(-180, 180)), 100 + i)
            im.alpha_composite(spr, (int(x - spr.width / 2), int(y - spr.height / 2)))
        return with_shadow(im, (8, 10), 8, 0.4)
    return cached(("oak", Wd), mk)

def sun_img(r=110):
    def mk():
        N = int(r * 3.2); im = Image.new("RGBA", (N, N), (0, 0, 0, 0)); d = ImageDraw.Draw(im); c = N / 2
        for k in range(12):
            a = k * math.pi / 6; a1, a2 = a - 0.13, a + 0.13
            d.polygon([(c + math.cos(a1) * r * 1.1, c + math.sin(a1) * r * 1.1), (c + math.cos(a) * r * 1.5, c + math.sin(a) * r * 1.5),
                       (c + math.cos(a2) * r * 1.1, c + math.sin(a2) * r * 1.1)], fill=(232, 150, 40))
        d.ellipse([c - r, c - r, c + r, c + r], fill=(240, 186, 60)); d.ellipse([c - r * 0.75, c - r * 0.8, c + r * 0.55, c + r * 0.5], fill=(246, 204, 96))
        return with_shadow(sticker(im, 13), (5, 7), 5, 0.35)
    return cached(("sun", r), mk)

def soil(y0, h, seed=3):
    def mk():
        im = Image.new("RGBA", (W + 40, h + 30), (0, 0, 0, 0)); d = ImageDraw.Draw(im); r = R(seed)
        d.polygon([(x, y + 10) for x, y in torn_rect(W + 40, h + 20, seed, 14, 22)], fill=SOIL + (255,))
        for k, yy in enumerate((h * 0.42, h * 0.7)):
            d.polygon([(x, yy + y * 0.4 + 10) for x, y in torn_rect(W + 40, h * 0.6, seed + k + 1, 10, 26)], fill=(78 - 8 * k, 51 - 6 * k, 33 - 4 * k, 255))
        for _ in range(60):
            x, y = r.random() * W, 40 + r.random() * h; s = 4 + 8 * r.random()
            d.ellipse([x - s, y - s * 0.7, x + s, y + s * 0.7], fill=(122, 92, 64, 255))
        for _ in range(26):   # cut-paper grass tufts on the top edge
            x = r.random() * (W + 40); hh = 30 + 30 * r.random()
            d.polygon([(x - 14, 20), (x - 4, 20 - hh), (x + 2, 20), (x + 8, 20 - hh * 0.8), (x + 16, 20)], fill=(84, 124, 60, 255))
        return with_shadow(im, (0, -6), 6, 0.35)
    return cached(("soil", h, seed), mk)

# ---------- map sheet ----------
MAP_BOX = (70, 300, W - 70, 1450)
PATH = catmull([(190, 1330), (330, 1180), (560, 1250), (820, 1130), (760, 920), (480, 960), (260, 840), (330, 620), (620, 700), (860, 560), (700, 420)], 220)
XS = [PATH[int(i)] for i in np.linspace(14, len(PATH) - 6, 10)]
TREES = [(150, 1050), (420, 1390), (930, 1300), (930, 820), (150, 520), (560, 560), (940, 400), (380, 410), (650, 1050), (220, 1210)]
def map_sheet():
    def mk():
        x0, y0, x1, y1 = MAP_BOX; w, h = x1 - x0, y1 - y0
        im = Image.new("RGBA", (w + 20, h + 20), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        d.polygon([(x + 10, y + 10) for x, y in torn_rect(w, h, 61, 9, 18)], fill=CREAM + (255,))
        arr = np.asarray(im, np.float32); arr[..., :3] *= (0.92 + 0.1 * lowfreq(im.height, im.width, 62, 6))[..., None]
        im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA"); d = ImageDraw.Draw(im)
        for tx, ty in TREES:   # pencil tree doodles
            X, Y = tx - x0 + 10, ty - y0 + 10
            d.line([(X, Y - 6), (X, Y + 36)], fill=(96, 74, 56), width=6)
            for cx_, cy_, rr in ((X - 16, Y - 14, 20), (X + 16, Y - 14, 20), (X, Y - 34, 24)):
                d.ellipse([cx_ - rr, cy_ - rr, cx_ + rr, cy_ + rr], fill=(196, 208, 160), outline=(70, 96, 64), width=4)
        d.text((w - 30, 40), "N", font=F("k", 56), fill=(96, 74, 56), anchor="mm")
        d.line([(w - 30, 70), (w - 30, 150)], fill=(96, 74, 56), width=4); d.polygon([(w - 42, 82), (w - 30, 60), (w - 18, 82)], fill=(96, 74, 56))
        return with_shadow(im, (8, 10), 8, 0.4)
    return cached("map", mk)

def draw_map(fr, lt, key):
    x0, y0 = MAP_BOX[0], MAP_BOX[1]; dx, dy, dr = jit(key + "map", lt, 1.0)
    spr = map_sheet(); fr.paste(spr, (int(x0 - 34 + dx), int(y0 - 34 + dy)), spr)
    put(fr, tape(170, TAPES[0], -14, 1), x0 + 40 + dx, y0 + 10 + dy)
    put(fr, tape(170, TAPES[1], 12, 2), MAP_BOX[2] - 40 + dx, y0 + 10 + dy)
    return dx, dy

def x_mark(d, x, y, s=26, col=RUST, w=9):
    d.line([(x - s, y - s), (x + s, y + s)], fill=col, width=w); d.line([(x - s, y + s), (x + s, y - s)], fill=col, width=w)

def dashed(d, pts, upto, col=(96, 74, 56)):
    n = int(upto)
    for i in range(0, max(0, n - 1), 4): d.line([pts[i], pts[min(i + 2, n - 1)]], fill=col, width=6)

# ---------- scenes ----------
FALL = [("maple", 0), ("oak", 1), ("maple", 2), ("oval", 3)]
def falling_leaves(fr, t, n=3, key=0):
    for i in range(n):
        per = 5.5 + i; ph = ((t + i * 1.9 + key) % per) / per
        x = 140 + ((i * 337 + key * 91) % 800) + 70 * math.sin(ph * 2 * math.pi * 1.5)
        y = -120 + ph * (H + 240); rot = int(40 * math.sin(ph * 9 + i)) // 5 * 5
        kind, s = FALL[(i + key) % 4]
        put(fr, leaf(kind, AUTUMN[(i + key) % 5], 120, rot, 300 + i + key), x, y)

def scatter_border(fr, t, seed, n=9, cols=None, avoid_mid=True):
    r = R(seed)
    for i in range(n):
        side = i % 2; x = (60 + r.random() * 160) if side == 0 else (W - 60 - r.random() * 160)
        y = 120 + (i / n) * 1380 + r.uniform(-40, 40)
        kind = ["maple", "oak", "oval"][i % 3]
        c = cols[i % len(cols)] if cols else AUTUMN[(i + seed) % 5]
        dx, dy, dr = jit(f"b{seed}{i}", t, 1.2)
        put(fr, leaf(kind, c, 150 + 40 * r.random(), int(r.uniform(-60, 60)) // 5 * 5, seed * 10 + i), x + dx, y + dy)

def sc_hook(fr, lt, dur, t):
    scatter_border(fr, t, 1, 10)
    for i, x in enumerate((150, 330, 760, 940)):
        sapling(fr, x, 1500, 0.55 + 0.25 * ((i * 0.37) % 1) + 0.04 * math.sin(t * 2 + i), seed=i, maxh=360)
    squirrel_at(fr, W / 2 + 10, 1150, 620, t, "hk")
    falling_leaves(fr, t, 3, 0)
    scraps(fr, [("THIS SQUIRREL", 116, INK, CREAM), ("IS SECRETLY", 116, INK, CREAM),
                ("PLANTING", 128, INK, CREAM), ("A FOREST", 150, CREAM, RUST)], 90, key="hk")

def sc_tease(fr, lt, dur, t):
    scatter_border(fr, t, 2, 9)
    squirrel_at(fr, W / 2 - 40, 1050, 640, lt, "ts")
    d = ImageDraw.Draw(fr)
    for i in range(3):
        u = eout((lt - 0.3 - i * 0.25) / 0.3)
        if u > 0:
            x, y = 760 + i * 70, 760 - i * 90 + 6 * math.sin(lt * 5 + i)
            d.text((x, y), "?", font=F("k", int((90 + i * 30) * u)), fill=INK, anchor="mm")
    scraps(fr, [("AND IT HAS", 110, INK, CREAM), ("NO IDEA", 170, CREAM, RUST)], 110, lt, key="ts")
    if lt > 0.9:
        put(fr, scrap("stay for the twist...", 60, INK, (236, 214, 120), "k", -3, 4), W / 2, 1440)

def sc_count(fr, lt, dur, t):
    scraps(fr, [("EVERY FALL, ONE SQUIRREL", 72, INK, CREAM)], 70, lt, key="ct")
    # counter card
    d = ImageDraw.Draw(fr)
    card = cached("ctcard", lambda: with_shadow(Image.fromarray(np.dstack([np.full((300, 860, 3), CREAM, np.uint8), np.full((300, 860), 255, np.uint8)]), "RGBA").rotate(1.2, Image.BICUBIC, expand=True)))
    put(fr, card, W / 2, 420)
    put(fr, tape(160, TAPES[2], -10, 3), W / 2 - 330, 290); put(fr, tape(160, TAPES[3], 9, 4), W / 2 + 330, 290)
    u = ease((lt - 0.2) / max(0.5, dur * 0.7)); val = int(round(3000 * u / 100) * 100)
    d.text((W / 2, 335), "up to", font=F("k", 60), fill=(110, 80, 56), anchor="mm")
    d.text((W / 2, 455), f"{val:,}", font=F("h", 180), fill=RUST, anchor="mm")
    d.text((W / 2 + 330, 520), "nuts", font=F("k", 56), fill=INK, anchor="mm")
    # acorn grid: 30 stickers, each = 100
    for k in range(30):
        if val < (k + 1) * 100 - 1: break
        i, j = k % 6, k // 6
        x = 165 + i * 150; y = 690 + j * 150
        pop = eout(min(1.0, (lt - 0.2 - k * (max(0.5, dur * 0.7) / 30)) / 0.15)) if lt < dur else 1
        dx, dy, dr = jit(f"ac{k}", lt, 1.5)
        put(fr, acorn_img(118), x + dx, y + dy, dr * 4 + (k % 3 - 1) * 8, 0.6 + 0.4 * max(0.0, pop))
    note(d, "each = 100", 880, 1450, 50, INK)

def sc_scatter(fr, lt, dur, t):
    dx, dy = draw_map(fr, lt, "sc")
    d = ImageDraw.Draw(fr)
    u = min(1.0, lt / max(0.6, dur - 0.4)); idx = u * (len(PATH) - 1)
    dashed(d, [(x + dx, y + dy) for x, y in PATH], idx)
    for k, (x, y) in enumerate(XS):
        pi = PATH.index((x, y))
        if pi <= idx:
            s = 24 + 10 * (1 - eout((idx - pi) / 8))
            x_mark(d, x + dx, y + dy, s)
    p = PATH[int(idx)]; q = PATH[min(len(PATH) - 1, int(idx) + 3)]
    hop = abs(math.sin(lt * 9)) * 40
    squirrel_at(fr, p[0] + dx, p[1] + dy - 70, 230, lt, "scq", flip=q[0] < p[0], hop=hop)
    scraps(fr, [("ONE AT A TIME", 104, CREAM, RUST)], 90, lt, key="sc")
    note(d, "my nuts!", 300 + dx, 1400 + dy, 50, (96, 74, 56))

FOUND = [0, 1, 3, 4, 6, 7, 9]
def sc_forget(fr, lt, dur, t):
    dx, dy = draw_map(fr, lt + 10, "sc")
    d = ImageDraw.Draw(fr)
    dashed(d, [(x + dx, y + dy) for x, y in PATH], len(PATH))
    half = dur * 0.5
    for k, (x, y) in enumerate(XS):
        x, y = x + dx, y + dy
        if k in FOUND:
            j = FOUND.index(k); u = (lt - 0.2 - j * (half - 0.3) / 7) / 0.2
            if u > 0:
                x_mark(d, x, y, 22, (170, 140, 110), 6)
                r = 42; d.ellipse([x - r, y - r, x + r, y + r], outline=FOREST, width=8)
                d.line([(x - 18, y), (x - 4, y + 16), (x + 22, y - 18)], fill=FOREST, width=9)
            else: x_mark(d, x, y)
        else:
            x_mark(d, x, y)
            if lt > half:
                u = eout((lt - half - 0.15 * (k % 3)) / 0.3); r = 50 + 8 * math.sin(lt * 6 + k)
                if u > 0:
                    d.ellipse([x - r, y - r, x + r, y + r], outline=RUST, width=int(4 + 5 * u))
                    d.text((x + 64, y - 40), "?", font=F("k", 80), fill=RUST, anchor="mm")
    rows = [("IT REMEMBERS LOTS", 92, INK, CREAM)] + ([("BUT NOT ALL", 120, CREAM, RUST)] if lt > half else [])
    scraps(fr, rows, 90, lt if lt <= half else None, key="fg")
    if lt > half:
        put(fr, scrap("BUT NOT ALL", 120, CREAM, RUST, rot=ROTS[1], seed=1), W / 2, 285, 0, 1 + 0.22 * (1 - eout((lt - half) / 0.2)))
    if lt > half + 0.5:
        x, y = XS[5][0] + dx, XS[5][1] + dy
        put(fr, scrap("forgotten!", 54, CREAM, RUST, "k", -4, 9), x + 70, y + 105)

def sc_sprout(fr, lt, dur, t):
    falling_leaves(fr, t, 2, 3)
    s = soil(0, 560); fr.paste(s, (-44, 1000 - 30), s)
    d = ImageDraw.Draw(fr)
    spots = [(250, 0.0), (560, 0.25), (850, 0.5)]
    for i, (x, dl) in enumerate(spots):
        g = ease((lt - 0.3 - dl) / max(0.8, dur - 1.2))
        put(fr, acorn_img(90), x, 1250, -30 + i * 25)
        if g > 0:   # roots in white pencil
            for k in range(3):
                a = math.pi / 2 + (k - 1) * 0.6; L = 150 * g
                pts = [(x + math.cos(a) * L * u + 12 * math.sin(u * 6 + k), 1280 + math.sin(a) * L * u) for u in np.linspace(0, 1, 8)]
                d.line(pts, fill=(236, 220, 190), width=4)
            d.line([(x, 1225), (x, 1030)], fill=BARK, width=int(6 + 6 * g))
            sapling(fr, x, 1030, g, seed=10 + i, maxh=560)
    scraps(fr, [("COME SPRING…", 110, INK, CREAM)], 80, lt, key="sp")

def sc_spread(fr, lt, dur, t):
    put(fr, sun_img(100), 900, 330, (t * 8) % 360)
    s = soil(0, 420, 5); fr.paste(s, (-44, 1130 - 30), s)
    # shade pool under the parent oak
    arr = np.asarray(fr, np.float32)
    shade = cached("shade", lambda: (lambda m: np.asarray(m.filter(ImageFilter.GaussianBlur(40)), np.float32)[..., None] / 255)(
        (lambda im: (ImageDraw.Draw(im).ellipse([-120, 1060, 700, 1340], fill=255), im)[1])(Image.new("L", (W, H), 0))))
    fr.paste(Image.fromarray(np.clip(arr * (1 - 0.42 * shade), 0, 255).astype(np.uint8)))
    oak = oak_tree(600); put(fr, oak, 300, 1150 - oak.height / 2 + 30)
    d = ImageDraw.Draw(fr)
    note(d, "too shady", 300, 1250, 54, CREAM)
    u = ease((lt - 0.3) / max(0.8, dur * 0.55))
    x = 360 + (800 - 360) * u
    hop = abs(math.sin(lt * 8)) * 60 if 0 < u < 1 else 0
    # dotted arc
    for k in range(0, int(30 * u)):
        a = k / 30; px = 380 + 440 * a; py = 1060 - 260 * math.sin(math.pi * a)
        d.ellipse([px - 6, py - 6, px + 6, py + 6], fill=(250, 240, 220))
    g = ease((lt - 0.3 - dur * 0.55) / max(0.6, dur * 0.4))
    sapling(fr, 880, 1160, g, seed=21, maxh=430)
    if u < 1: squirrel_at(fr, x, 1050 - hop, 260, lt, "spq")
    else: squirrel_at(fr, 720, 1050, 260, lt, "spq", carry=False)
    if g > 0.3: note(d, "sun = a chance", 820, 640, 58, INK)
    scraps(fr, [("OUT OF THE SHADE", 92, CREAM, FOREST)], 80, lt, key="sd")

def mix(c1, c2, k): return tuple(int(a + (b - a) * k) for a, b in zip(c1, c2))

def sc_end(fr, lt, dur, t, ca=0.45):
    on = lt >= ca; k = eout((lt - ca) / 0.35) if on else 0.0
    kq = round(k * 5) / 5
    cols = [(mix(g[0], a[0], kq), mix(g[1], a[1], kq)) for g, a in zip(GREENS * 2, AUTUMN)]
    scatter_border(fr, t, 8, 10, cols)
    scraps(fr, [("SOUNDS FAKE?", 130, INK, CREAM)], 300, key="en")
    d = ImageDraw.Draw(fr)
    # twig track
    x0, x1, yc = 190, W - 190, 850
    d.rounded_rectangle([x0 - 30 + 6, yc - 34 + 8, x1 + 30 + 6, yc + 34 + 8], radius=34, fill=(70, 46, 28))
    d.rounded_rectangle([x0 - 30, yc - 34, x1 + 30, yc + 34], radius=34, fill=BARK)
    for i in range(9):
        xx = x0 + i * (x1 - x0) / 8; d.line([(xx, yc - 20), (xx + 30, yc - 14)], fill=(78, 52, 32), width=4)
    put(fr, leaf("oval", GREENS[0] if not on else AUTUMN[2], 110, -40, 801), x1 + 20, yc - 70)
    # acorn knob rolls FAKE -> TRUE
    kx = x0 + (x1 - x0) * k; rot = -math.degrees((kx - x0) / 95)
    put(fr, acorn_img(190), kx, yc - 10, rot)
    fake = scrap("FAKE", 70, INK if not on else (150, 130, 110), CREAM, rot=-3, seed=5)
    true = scrap("TRUE", 70, CREAM if on else (150, 130, 110), RUST if on else (214, 200, 176), rot=3, seed=6)
    put(fr, fake, x0 + 30, yc + 140); put(fr, true, x1 - 30, yc + 140, 0, 1 + 0.15 * (1 - k) * on)
    if on:
        scraps(fr, [("IT'S TRUE.", 150, CREAM, RUST), ("FOLLOW FOR MORE", 92, INK, CREAM)], 1080, lt - ca - 0.1, stag=0.15, key="en2")

SCENES = {"hook": sc_hook, "tease": sc_tease, "count": sc_count, "scatter": sc_scatter, "forget": sc_forget,
          "sprout": sc_sprout, "spread": sc_spread}

# ---------- narration + timeline ----------
voice, words, total = narrate(spec, lead=0.08)
LINES = spec["lines"]

def scene_arr(i, lt, t):
    ln = LINES[i]; dur = ln["_se"] - ln["_s"]; sc = ln["scene"]
    fr = BOARD.copy()
    if sc["type"] == "end": sc_end(fr, lt, dur, t, sc.get("click_at", 0.45))
    else: SCENES[sc["type"]](fr, lt, dur, t)
    return np.asarray(fr, np.float32)

EDGE = np.linspace(1, 0, 60, dtype=np.float32) ** 2
def page_turn(old, new, u):
    """next page slides in from the right over the old one, casting a soft edge shadow."""
    x = int(W * (1 - u))
    out = old.copy()
    if x < W:
        out[:, x:] = new[:, : W - x]
        a, b = max(0, x - 60), x
        if b > a: out[:, a:b] *= (1 - 0.45 * EDGE[60 - (b - a):][::-1])[None, :, None]
    return out

TURN = 0.26
def frame_arr(t):
    ln = active_line(spec, t) or LINES[0]; i = LINES.index(ln)
    lt = max(0.0, t - ln["_s"])
    if t > total - 0.3:
        return page_turn(scene_arr(i, lt, t), scene_arr(0, 0.0, 0.0), eout((t - (total - 0.3)) / 0.3))
    cur = scene_arr(i, lt, t)
    if i > 0 and lt < TURN:
        p = LINES[i - 1]; old = scene_arr(i - 1, p["_se"] - p["_s"], t)
        return page_turn(old, cur, eout(lt / TURN))
    return cur

# ---------- captions + progress ----------
groups = caption_groups(words, 3)
CAP_Y = 1585
def caption(d, t):
    gi, g = group_at(groups, words, t)
    if g is None: return
    ws = [words[i][0] for i in g]; size = 68; f = F("h", size)
    while f.getlength(" ".join(ws)) > W - 220 and size > 40: size -= 4; f = F("h", size)
    gap = f.getlength(" ") + 4
    tw_ = sum(f.getlength(w) for w in ws) + gap * (len(ws) - 1); x = (W - tw_) / 2; y = CAP_Y
    bw, bh = tw_ + 76, size + 54; bx, by = x - 38, y - 22
    pts = [(bx + px, by + py) for px, py in torn_rect(bw, bh, 500 + gi, 6, 14)]
    d.polygon([(px + 6, py + 9) for px, py in pts], fill=(112, 84, 56))
    d.polygon(pts, fill=CREAM)
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2]; wl = f.getlength(w)
        if on: d.rounded_rectangle([x - 8, y + size * 0.18, x + wl + 8, y + size * 1.1], radius=10, fill=MUST)
        d.text((x, y), w, font=f, fill=INK); x += wl + gap

def frame(t, fi):
    arr = frame_arr(t) * GRAIN
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    caption(d, t)
    d.rectangle([30, H - 22, W - 30, H - 10], fill=(92, 64, 40))
    pw = int((W - 60) * t / total)
    if pw > 1: d.rectangle([30, H - 22, 30 + pw, H - 10], fill=RUST)
    return im.tobytes()

# ---------- music: plucked ukulele ----------
n = len(voice); music = np.zeros(n, np.float32); rng = np.random.default_rng(76)
def pluck(f, dur=1.1, g=1.0):
    tt = np.arange(int(dur * SR)) / SR
    s = sum(np.sin(2 * np.pi * f * h * tt) * (0.9 ** h) / h * np.exp(-tt * (3 + h * 1.6)) for h in range(1, 6))
    return s * (1 - np.exp(-tt * 600)) * g
CH = [(261.63, 329.63, 392.0, 523.25), (220.0, 261.63, 329.63, 440.0), (174.61, 220.0, 261.63, 349.23), (196.0, 246.94, 293.66, 392.0)]
step = 0.3; tt = 0.0; k = 0
while tt < total:
    ch = CH[(k // 8) % 4]; pat = [0, 2, 1, 3, 2, 1, 3, 2]
    place(music, tt, pluck(ch[pat[k % 8]]), 0.11)
    if k % 8 == 0: place(music, tt, tone(ch[0] / 2, 1.8, 2.2, (1, 2)), 0.16)
    if k % 2 == 1:
        nn = int(0.06 * SR); sh = np.diff(rng.normal(0, 1, nn + 1)) * np.exp(-np.arange(nn) / SR * 60)
        place(music, tt, sh, 0.035)
    tt += step; k += 1
def pop(at, g=0.12):
    tt_ = np.arange(int(0.12 * SR)) / SR
    place(music, at, np.sin(2 * np.pi * (500 + 900 * tt_ / 0.12) * tt_) * np.exp(-tt_ * 30), g)
hook_hit(music, 0.3)
for i, ln in enumerate(LINES):
    s0 = ln["_s"]; typ = ln["scene"]["type"]; du = ln["_se"] - s0
    if i > 0: whoosh(music, s0, 0.1, 0.32)
    if typ in ("tease", "count", "scatter", "forget", "sprout", "spread"): pop(s0 + 0.05, 0.1)
    if typ == "count":
        for j in range(0, 30, 3): pop(s0 + 0.2 + j * max(0.5, du * 0.7) / 30, 0.05)
    if typ == "forget": pop(s0 + du * 0.5, 0.12)
    if typ == "end":
        c0 = s0 + ln["scene"].get("click_at", 0.45)
        nn = int(0.03 * SR); place(music, c0 - 0.02, rng.normal(0, 1, nn) * np.exp(-np.arange(nn) / SR * 200), 0.2)
        for j, fq in enumerate((523.25, 659.25, 783.99, 1046.5)): place(music, c0 + 0.08 + j * 0.07, pluck(fq, 1.4), 0.16)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in LINES))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
