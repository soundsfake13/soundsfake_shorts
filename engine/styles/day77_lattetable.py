"""Day 77 — LATTE-TABLE style (cats can't taste sweet).
A cosy cat-cafe table seen from directly above:
- warm walnut table (vertical planks, stretched grain, dark seams) under a soft window light from the upper left;
- a big teal-glazed cup on its saucer fills the middle of the frame; inside it every picture is LATTE ART —
  white microfoam poured onto caramel crema (radial crema shading, darker rim ring, speckle), foam masks blurred
  so the edges go tan like real milk, and fine details 'etched' back through the foam in crema (eyes, whiskers,
  stripes, DNA rungs); new art POURS in from a point, old art is STIRRED away (swirl warp) with a spoon clink;
  the liquid drifts gently all the time;
- menu cards on the table hold the titles: cream card stock, thin double espresso rule, DM Serif Display in espresso
  with raspberry / caramel accent words, Pacifico script notes, Caveat hand notes; cards pop down with a soft shadow;
- table props: sugar cubes, paw prints that walk across the table, raspberry rubber stamps, a little cupcake;
- captions on a cafe RECEIPT strip (zig-zag edges) with a caramel pill on the active word;
- ending: a menu-card slider whose paw-print knob slides FAKE -> TRUE while the cup pours a paw print,
  then the foam is stirred back into the hook's cat face for the loop.
Music: original 92 bpm swung cafe jazz (FM electric piano maj7/min7 comps, walking bass, brushed snare),
spoon clinks on cuts, pour hiss.
Usage: python3 engine/styles/day77_lattetable.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

_F = {}
def F(kind, s):
    k = (kind, int(s))
    if k not in _F:
        name = {"h": "DMSerifDisplay-Regular.ttf", "s": "Pacifico-Regular.ttf", "k": "Caveat.ttf",
                "c": "Baloo2-VF.ttf"}[kind]
        f = ImageFont.truetype(f"{FONTS}/{name}", int(s))
        if kind == "c": f.set_variation_by_axes([800])
        if kind == "k": f.set_variation_by_axes([700])
        _F[k] = f
    return _F[k]

ESP, CARA, CREAM, RASP, TEAL = (52, 32, 22), (184, 116, 56), (247, 239, 222), (186, 52, 70), (72, 138, 136)
FOAM = np.array((251, 245, 233), np.float32)

def R(seed): return np.random.default_rng(seed)
def lowfreq(h, w, seed, cy=6, cx=6):
    a = (R(seed).random((cy, cx)) * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(a).resize((w, h), Image.BICUBIC), np.float32) / 255

CX, CY, RO, RC = 540, 840, 420, 372      # cup centre, rim outer radius, liquid radius
S = 2 * RC

# ---------- static table + saucer + cup ----------
def make_table():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    pw = 216; plank = (xx // pw).astype(int)
    tone = np.array([0.95, 1.06, 0.9, 1.02, 0.97, 1.08], np.float32)[plank % 6]
    grain = lowfreq(H, W, 3, 6, 90) * 0.6 + lowfreq(H, W, 4, 3, 300) * 0.4   # vertical streaks
    base = np.array((112, 70, 42), np.float32) * (tone * (0.82 + 0.3 * grain))[..., None]
    seam = np.abs(((xx + 1) % pw) - 1) < 2.5
    base[seam] *= 0.45
    light = 1.12 - 0.42 * np.sqrt(((xx - 120) / W) ** 2 + ((yy - 200) / H) ** 2)
    base *= light[..., None]
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).convert("RGBA")
    # saucer + cup with soft shadows
    sh = Image.new("L", (W, H), 0); d = ImageDraw.Draw(sh)
    d.ellipse([CX - 505 + 30, CY - 505 + 40, CX + 505 + 30, CY + 505 + 40], fill=120)
    sh = sh.filter(ImageFilter.GaussianBlur(28))
    im.paste(Image.new("RGBA", (W, H), (30, 16, 8, 255)), (0, 0), sh.point(lambda v: int(v * 0.8)))
    sau = np.zeros((H, W, 3), np.float32)
    r = np.sqrt((xx - CX) ** 2 + (yy - CY) ** 2) / 505
    lit = 1.0 - 0.18 * ((xx - CX + 200) / 900) - 0.12 * ((yy - CY + 200) / 900)
    tealc = np.array(TEAL, np.float32)
    sau[:] = tealc * lit[..., None]
    well = np.clip((r - 0.86) / 0.02, 0, 1) * np.clip((0.93 - r) / 0.02, 0, 1)
    sau *= (1 + 0.12 * well)[..., None]
    rimhi = np.exp(-((r - 0.975) / 0.012) ** 2)
    sau += 60 * rimhi[..., None] * np.clip(-(xx - CX + yy - CY) / 500, 0, 1)[..., None]
    a = np.clip((1 - r) * 505 / 1.5, 0, 1)
    arr = np.asarray(im, np.float32)[..., :3]
    arr = arr * (1 - a[..., None]) + sau * a[..., None]
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    # cup shadow on saucer
    sh = Image.new("L", (W, H), 0); d = ImageDraw.Draw(sh)
    d.ellipse([CX - RO + 22, CY - RO + 30, CX + RO + 22, CY + RO + 30], fill=150)
    d.rounded_rectangle([CX + RO - 40 + 22, CY - 60 + 30, CX + RO + 110 + 22, CY + 60 + 30], radius=50, fill=150)
    sh = sh.filter(ImageFilter.GaussianBlur(18))
    im.paste(Image.new("RGBA", (W, H), (20, 40, 40, 255)), (0, 0), sh.point(lambda v: int(v * 0.6)))
    # handle
    hd = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(hd)
    d.rounded_rectangle([CX + RO - 40, CY - 58, CX + RO + 108, CY + 58], radius=56, fill=TEAL + (255,))
    d.rounded_rectangle([CX + RO + 10, CY - 22, CX + RO + 80, CY + 22], radius=22, fill=(52, 104, 104, 255))
    d.rounded_rectangle([CX + RO - 20, CY - 50, CX + RO + 96, CY - 34], radius=8, fill=(130, 190, 186, 160))
    im.alpha_composite(hd)
    arr = np.asarray(im, np.float32)[..., :3].copy()
    # cup body: teal outer ring + white glazed lip, lit from upper left
    rr = np.sqrt((xx - CX) ** 2 + (yy - CY) ** 2)
    ang = (-(xx - CX) - (yy - CY)) / np.maximum(rr, 1)
    cup = np.zeros_like(arr)
    outer = np.clip((RO - rr) / 1.5, 0, 1)
    tealband = np.array(TEAL, np.float32) * (1 + 0.16 * ang)[..., None]
    lip = np.array((246, 242, 234), np.float32) * (0.93 + 0.07 * ang)[..., None]
    t_lip = np.clip((RO - 30 - rr) / 1.5, 0, 1)
    cup = tealband * (1 - t_lip[..., None]) + lip * t_lip[..., None]
    hi = np.exp(-((rr - (RO - 8)) / 3.5) ** 2) * np.clip(ang, 0, 1)
    cup += 70 * hi[..., None]
    inner_sh = np.exp(-((rr - (RC + 2)) / 6) ** 2) * 0.35
    cup *= (1 - inner_sh)[..., None]
    arr = arr * (1 - outer[..., None]) + cup * outer[..., None]
    return np.clip(arr, 0, 255)
TABLE = make_table()

_yy, _xx = np.mgrid[0:S, 0:S].astype(np.float32)
_rr = np.sqrt((_xx - RC) ** 2 + (_yy - RC) ** 2); _th = np.arctan2(_yy - RC, _xx - RC)
DISK = np.clip(RC - _rr, 0, 1)[..., None]
def make_crema():
    r = _rr / RC
    c0, c1, c2 = np.array((176, 110, 56), np.float32), np.array((132, 76, 36), np.float32), np.array((86, 46, 22), np.float32)
    col = c0 * (1 - r[..., None] ** 2) + c1 * r[..., None] ** 2
    ring = np.clip((r - 0.86) / 0.14, 0, 1)[..., None]
    col = col * (1 - ring) + c2 * ring
    n = lowfreq(S, S, 7, 8, 8) * 0.5 + lowfreq(S, S, 8, 30, 30) * 0.5
    col *= (0.9 + 0.2 * n)[..., None]
    sp = R(9).random((S, S)) < 0.004
    col[sp] = col[sp] * 0.6 + np.array((230, 190, 140)) * 0.4
    return col
CREMA = make_crema()
FOAMTEX = (0.95 + 0.05 * lowfreq(S, S, 11, 40, 40))[..., None] * FOAM
GLOSS = (np.exp(-(((_xx - RC * 0.55) / 120) ** 2 + ((_yy - RC * 0.45) / 60) ** 2)) * 26)[..., None]
WALL = (1 - 0.32 * np.clip((_rr / RC - 0.9) / 0.1, 0, 1) ** 1.5)[..., None]

def swirl(img, amt):
    if abs(amt) < 1e-3: return img
    f = np.clip(1 - _rr / RC, 0, 1) ** 1.6
    th = _th - amt * f
    mx = (RC + _rr * np.cos(th)).astype(np.float32); my = (RC + _rr * np.sin(th)).astype(np.float32)
    return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def drift(img, t):
    M = cv2.getRotationMatrix2D((RC, RC), 1.6 * math.sin(t * 0.6), 1.0)
    M[0, 2] += 3 * math.sin(t * 0.9); M[1, 2] += 3 * math.cos(t * 0.7)
    return cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def liquid(m):
    """foam mask (S,S) 0..1 -> RGB liquid."""
    m = m[..., None]
    edge = 4 * m * (1 - m)
    col = CREMA * (1 - m) + FOAMTEX * m
    col = col * (1 - 0.16 * edge) + np.array((200, 150, 100), np.float32) * 0.0
    return col

# ---------- foam drawing helpers (mask space S x S, centre RC,RC) ----------
SS = 2  # supersample for crisp etching
def canvas(): im = Image.new("L", (S * SS, S * SS), 0); return im, ImageDraw.Draw(im)
def P(x, y): return ((RC + x) * SS, (RC + y) * SS)
def ell(d, x, y, rx, ry, v=255): d.ellipse([(RC + x - rx) * SS, (RC + y - ry) * SS, (RC + x + rx) * SS, (RC + y + ry) * SS], fill=v)
def poly(d, pts, v=255): d.polygon([P(x, y) for x, y in pts], fill=v)
def line(d, pts, w, v=0): d.line([P(x, y) for x, y in pts], fill=v, width=int(w * SS), joint="curve")
def finish(im, blur=2.2):
    im = im.resize((S, S), Image.LANCZOS).filter(ImageFilter.GaussianBlur(blur))
    return np.asarray(im, np.float32) / 255

def cat_face(d, x=0, y=0, s=1.0, kind="cat"):
    def q(px, py): return (x + px * s, y + py * s)
    # ears
    poly(d, [q(-175, -60), q(-150, -230), q(-50, -140)]); poly(d, [q(175, -60), q(150, -230), q(50, -140)])
    ell(d, x, y + 10 * s, 205 * s, 175 * s)
    poly(d, [q(-120, -150), q(-160, -45), q(-20, -120)], 255); poly(d, [q(120, -150), q(160, -45), q(20, -120)], 255)
    # inner ears (etched)
    line(d, [q(-140, -90), q(-138, -175), q(-85, -128)], 7 * s); line(d, [q(140, -90), q(138, -175), q(85, -128)], 7 * s)
    # eyes
    for sx in (-1, 1):
        ell(d, x + sx * 72 * s, y - 10 * s, 32 * s, 38 * s, 0)
        ell(d, x + sx * 72 * s + 6 * s, y - 20 * s, 9 * s, 11 * s, 255)
    poly(d, [q(-22, 48), q(22, 48), q(0, 72)], 0)
    line(d, [q(0, 72), q(0, 90)], 6 * s)
    line(d, [q(-38, 96), q(-20, 108), q(0, 92), q(20, 108), q(38, 96)], 6 * s)
    for sx in (-1, 1):
        for k, dy in enumerate((60, 82, 104)):
            line(d, [q(sx * 70, dy), q(sx * 150, dy - 18 + k * 14), q(sx * 205, dy - 30 + k * 24)], 4.5 * s)
    if kind == "tiger":
        for sx in (-1, 1):
            for k in range(3):
                yy = -40 + k * 34
                line(d, [q(sx * 205, yy), q(sx * 160, yy + 8), q(sx * 130, yy + 2)], 9 * s)
        for k, ww in enumerate((40, 30, 22)):
            line(d, [q(-ww, -150 + k * 26), q(0, -138 + k * 26), q(ww, -150 + k * 26)], 9 * s)
    if kind == "cheetah":
        rng = R(31)
        for _ in range(26):
            a = rng.random() * 2 * math.pi; rr = 120 + rng.random() * 70
            px, py = math.cos(a) * rr, math.sin(a) * rr * 0.8 - 10
            if py < 40 and abs(px) < 210: ell(d, x + px * s, y + py * s, 9 * s, 9 * s, 0)
        for sx in (-1, 1): line(d, [q(sx * 82, 20), q(sx * 70, 60), q(sx * 52, 80)], 8 * s)

def heart(d, x, y, s, v=255, half=None):
    pts = []
    for k in range(80):
        a = math.pi * 2 * k / 80
        hx = 16 * math.sin(a) ** 3; hy = -(13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a))
        if half == "L" and hx > 0.01: hx = 0
        if half == "R" and hx < -0.01: hx = 0
        pts.append((x + hx * s, y + hy * s))
    poly(d, pts, v)

def paw(d, x, y, s, v=255):
    ell(d, x, y + 22 * s, 46 * s, 38 * s, v)
    for px, py, r in ((-50, -26, 17), (-18, -52, 18), (18, -52, 18), (50, -26, 17)):
        ell(d, x + px * s, y + py * s, r * s, r * 1.2 * s, v)

def ring_edge(d):
    """classic poured-latte rim ring"""
    return None

_ART = {}
def art(key, fn):
    if key not in _ART:
        im, d = canvas(); fn(d); _ART[key] = finish(im)
    return _ART[key]

def pour(m, lt, px=0, py=0, speed=900):
    rr = np.sqrt((_xx - RC - px) ** 2 + (_yy - RC - py) ** 2)
    rad = speed * eout(lt / 0.75) + 10
    return m * np.clip((rad - rr) / 50, 0, 1)

# ---------- overlay helpers (RGBA W x H) ----------
def card(lines, w=None, pad=(46, 26), bg=CREAM, rule=True):
    """lines: list of (text, font kind, size, color). Returns RGBA card image."""
    ms = []
    for tx, k, sz, col in lines:
        f = F(k, sz); bb = f.getbbox(tx); ms.append((tx, f, bb, col))
    tw = max(bb[2] - bb[0] for _, _, bb, _ in ms); hs = [bb[3] - bb[1] for _, _, bb, _ in ms]
    gap = 22
    cw = int(w or tw + 2 * pad[0]); ch = int(sum(hs) + gap * (len(ms) - 1) + 2 * pad[1] + 20)
    im = Image.new("RGBA", (cw + 40, ch + 40), (0, 0, 0, 0))
    sh = Image.new("L", im.size, 0); ImageDraw.Draw(sh).rounded_rectangle([24, 30, cw + 24, ch + 30], radius=18, fill=150)
    sh = sh.filter(ImageFilter.GaussianBlur(10))
    im.paste(Image.new("RGBA", im.size, (24, 12, 6, 255)), (0, 0), sh)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([14, 14, cw + 14, ch + 14], radius=18, fill=bg + (255,))
    if rule:
        d.rounded_rectangle([26, 26, cw + 2, ch + 2], radius=12, outline=ESP + (255,), width=3)
        d.rounded_rectangle([33, 33, cw - 5, ch - 5], radius=9, outline=ESP + (110,), width=1)
    y = 14 + pad[1] + 10
    for (tx, f, bb, col), h in zip(ms, hs):
        tw_ = bb[2] - bb[0]
        d.text((14 + (cw - tw_) / 2 - bb[0], y - bb[1]), tx, font=f, fill=col + (255,))
        y += h + gap
    return im

_CARD = {}
def ccard(key, *a, **k):
    if key not in _CARD: _CARD[key] = card(*a, **k)
    return _CARD[key]

def put(ov, im, cx, cy, u=1.0, rot=0.0, sc=1.0):
    """paste centred with pop: u in 0..1 drives scale-back + alpha."""
    if u <= 0: return
    s = sc * (0.6 + 0.4 * back(min(1, u)))
    img = im
    if abs(s - 1) > 1e-3: img = img.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.BICUBIC)
    if rot: img = img.rotate(rot, Image.BICUBIC, expand=True)
    if u < 1:
        a = np.asarray(img).copy(); a[..., 3] = (a[..., 3] * min(1, u * 2.5)).astype(np.uint8); img = Image.fromarray(a)
    ov.alpha_composite(img, (int(cx - img.width / 2), int(cy - img.height / 2)))

def pu(lt, at, d=0.3): return max(0.0, min(1.0, (lt - at) / d))

def stamp(text, size=64, col=RASP, rot=-8):
    f = F("h", size); bb = f.getbbox(text); w, h = bb[2] - bb[0] + 50, bb[3] - bb[1] + 34
    im = Image.new("RGBA", (w + 10, h + 10), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([5, 5, w + 5, h + 5], radius=10, outline=col + (255,), width=6)
    d.text((5 + 25 - bb[0], 5 + 17 - bb[1]), text, font=f, fill=col + (255,))
    a = np.asarray(im).copy()
    hole = R(len(text) + size).random(a.shape[:2]) < 0.12
    a[..., 3] = np.where(hole, a[..., 3] // 3, a[..., 3])
    return Image.fromarray(a).rotate(rot, Image.BICUBIC, expand=True)

def sugar_cube(s=70, rot=0):
    im = Image.new("RGBA", (s * 2, s * 2), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([s * 0.5 + 8, s * 0.5 + 12, s * 1.5 + 8, s * 1.5 + 12], radius=8, fill=(30, 15, 8, 110))
    d.rounded_rectangle([s * 0.5, s * 0.5, s * 1.5, s * 1.5], radius=8, fill=(250, 250, 246, 255))
    rng = R(s + rot)
    for _ in range(40):
        x, y = s * 0.5 + rng.random() * s, s * 0.5 + rng.random() * s
        d.point((x, y), fill=(205, 200, 190, 255))
    d.line([(s * 0.5 + 6, s * 0.5 + 4), (s * 1.5 - 6, s * 0.5 + 4)], fill=(255, 255, 255, 255), width=3)
    d.line([(s * 0.5 + 4, s * 1.5 - 3), (s * 1.5 - 4, s * 1.5 - 3)], fill=(196, 190, 178, 255), width=4)
    return im.rotate(rot, Image.BICUBIC, expand=True)

def paw_print(s=1.0, col=(70, 42, 26, 150)):
    im = Image.new("RGBA", (int(130 * s), int(130 * s)), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    c = 65 * s
    d.ellipse([c - 30 * s, c - 2 * s, c + 30 * s, c + 44 * s], fill=col)
    for px, py, r in ((-34, -18, 12), (-12, -38, 13), (12, -38, 13), (34, -18, 12)):
        d.ellipse([c + (px - r) * s, c + (py - r * 1.2) * s, c + (px + r) * s, c + (py + r * 1.2) * s], fill=col)
    return im

def xmark(size=90, col=RASP):
    im = Image.new("RGBA", (size + 20, size + 20), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.line([(10, 10), (size + 10, size + 10)], fill=col + (255,), width=14)
    d.line([(size + 10, 10), (10, size + 10)], fill=col + (255,), width=14)
    return im

def cupcake():
    im = Image.new("RGBA", (220, 220), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.ellipse([28, 34, 202, 208], fill=(30, 15, 8, 90))
    d.ellipse([20, 20, 190, 190], fill=(214, 168, 112, 255))     # paper cup rim (top view)
    for k in range(16):
        a = 2 * math.pi * k / 16
        d.line([(105 + 60 * math.cos(a), 105 + 60 * math.sin(a)), (105 + 85 * math.cos(a), 105 + 85 * math.sin(a))], fill=(180, 130, 80, 255), width=3)
    for r_, c_ in ((62, (246, 196, 206)), (44, (250, 214, 222)), (24, (253, 232, 236))):
        d.ellipse([105 - r_, 105 - r_, 105 + r_, 105 + r_], fill=c_ + (255,))
    d.ellipse([92, 92, 118, 118], fill=RASP + (255,))
    return im

# ---------- scenes: each returns (foam mask, overlay drawer) ----------
TOP = 235   # title card centre y
LOW = 1385  # props row centre y

def sc_hook(lt, dur, ov):
    m = art("cat", lambda d: (ring_edge(d), cat_face(d, 0, 20, 1.0)))
    c = ccard("hook", [("CATS CAN'T", "h", 128, ESP), ("TASTE SWEET.", "h", 128, RASP)], w=960)
    put(ov, c, CX, TOP, 1.0, 0, 1 + 0.05 * (1 - eout(lt / 0.35)))
    for i, (x, y, r) in enumerate(((120, 1360, -12), (215, 1430, 9), (150, 1495, 24))):
        put(ov, sugar_cube(64, r), x, y, 1.0)
    word_at = 1.15
    put(ov, stamp("AT ALL.", 76, RASP, 7), 830, 1420, pu(lt, word_at, 0.22))
    return m

def sc_tease(lt, dur, ov):
    def fn(d):
        ring_edge(d)
        f = ImageFont.truetype(f"{FONTS}/DMSerifDisplay-Regular.ttf", 520 * SS)
        d.text(P(0, 30), "?", font=f, fill=255, anchor="mm")
    m = pour(art("q", fn), lt)
    put(ov, ccard("tease", [("THE REASON", "h", 104, ESP), ("is even stranger…", "s", 82, CARA)], w=940), CX, TOP, pu(lt, 0.0, 0.3), -1.5)
    for k in range(6):
        put(ov, paw_print(1.0, (40, 24, 14, 150)), 80 + k * 185, 1460 - 70 * (k % 2), pu(lt, 0.25 + k * 0.22, 0.12), -70)
    return m

def sc_test(lt, dur, ov):
    def fn(d):
        ring_edge(d)
        # sugar cube  =  water drop
        x0, y0 = -265, -95
        d.rounded_rectangle([P(x0, y0)[0], P(x0, y0)[1], P(x0 + 170, y0 + 170)[0], P(x0 + 170, y0 + 170)[1]], radius=22 * SS, fill=255)
        line(d, [(x0 + 30, y0 + 30), (x0 + 140, y0 + 30)], 6, 0)
        line(d, [(-40, -22), (40, -22)], 22, 255); line(d, [(-40, 38), (40, 38)], 22, 255)
        poly(d, [(185, -150), (115, 0), (255, 0)]); ell(d, 185, 25, 74, 72)
        ell(d, 160, 20, 14, 26, 0)
    m = pour(art("bowls", fn), lt)
    put(ov, ccard("test", [("SUGAR WATER", "h", 92, ESP), ("= PLAIN WATER", "h", 92, CARA)], w=940), CX, TOP, pu(lt, 0.0), 1.2)
    put(ov, ccard("t1", [("sugar", "s", 54, ESP)], pad=(30, 8), rule=False), 260, 1360, pu(lt, 0.3, 0.2), -4)
    put(ov, ccard("t2", [("water", "s", 54, ESP)], pad=(30, 8), rule=False), 820, 1360, pu(lt, 0.45, 0.2), 4)
    put(ov, stamp("NO PREFERENCE", 70, RASP, -5), CX, 1470, pu(lt, dur * 0.55, 0.2))
    return m

def sc_parts(lt, dur, ov):
    k = eout(min(1, max(0, (lt - 0.5) / 1.1)))
    off = 120 * (1 - k)
    im, d = canvas(); ring_edge(d)
    heart(d, -off - 4 * k, 10, 14, half="L"); heart(d, off + 4 * k, 10, 14, half="R")
    if k > 0.98: line(d, [(0, -150), (0, 190)], 0.1, 255)
    m = finish(im, 2.2)
    m = pour(m, lt)
    put(ov, ccard("parts", [("SWEET SENSOR", "h", 96, ESP), ("= 2 PARTS", "h", 96, CARA)], w=940), CX, TOP, pu(lt, 0.0), -1)
    put(ov, ccard("p1", [("PART 1", "h", 58, ESP), ("T1R2", "k", 74, RASP)], pad=(38, 12)), 270, LOW, pu(lt, 0.35, 0.22), -5)
    put(ov, ccard("p2", [("PART 2", "h", 58, ESP), ("T1R3", "k", 74, TEAL)], pad=(38, 12)), 810, LOW, pu(lt, 0.6, 0.22), 5)
    if k > 0.98: put(ov, ccard("plus", [("+", "h", 80, ESP)], pad=(22, 0), rule=False), CX, LOW, pu(lt, 1.6, 0.2))
    return m

def sc_gene(lt, dur, ov):
    gap = 18 + 62 * eout(min(1, max(0, (lt - 0.6) / 0.8)))
    im, d = canvas(); ring_edge(d)
    for strand in (0, 1):
        pts = []
        for x in range(-330, 331, 6):
            if abs(x) < gap:
                if pts: line(d, pts, 22, 255); pts = []
                continue
            yv = 85 * math.sin(x / 46 + strand * math.pi)
            if abs(x) < 300: pts.append((x, yv))
        if pts: line(d, pts, 22, 255)
    for x in range(-290, 291, 24):
        if abs(x) < gap + 8: continue
        y1, y2 = 85 * math.sin(x / 46), 85 * math.sin(x / 46 + math.pi)
        line(d, [(x, y1), (x, y2)], 9, 200)
    # dashed outline of what's missing
    for x in range(-int(gap) + 6, int(gap) - 6, 22):
        line(d, [(x, -120), (x + 10, -120)], 6, 255); line(d, [(x, 120), (x + 10, 120)], 6, 255)
    m = pour(finish(im, 2.0), lt, -300, 0, 1100)
    put(ov, ccard("gene", [("ONE PART'S GENE", "h", 90, ESP), ("IS BROKEN", "h", 112, RASP)], w=960), CX, TOP, pu(lt, 0.0), 1.4)
    put(ov, ccard("g1", [("T1R2 gene", "k", 66, ESP)], pad=(34, 6), rule=False), 290, LOW - 20, pu(lt, 0.3, 0.22), -4)
    put(ov, stamp("BROKEN", 72, RASP, -9), 300, LOW + 90, pu(lt, 1.0, 0.2))
    put(ov, ccard("g2", [("247 letters", "h", 64, RASP), ("of code: gone", "k", 58, ESP)], pad=(30, 8)), 780, LOW + 20, pu(lt, dur * 0.5, 0.25), 4)
    return m

def sc_bigcats(lt, dur, ov):
    def fn(d):
        ring_edge(d)
        cat_face(d, -168, 30, 0.72, "tiger"); cat_face(d, 168, 30, 0.72, "cheetah")
    m = pour(art("big", fn), lt)
    put(ov, ccard("big", [("SAME BROKEN", "h", 104, ESP), ("GENE", "h", 120, RASP)], w=940), CX, TOP, pu(lt, 0.0), -1.2)
    put(ov, ccard("b1", [("tiger", "s", 60, ESP)], pad=(34, 6), rule=False), 330, LOW, pu(lt, 0.25, 0.2), -5)
    put(ov, ccard("b2", [("cheetah", "s", 60, ESP)], pad=(34, 6), rule=False), 760, LOW, pu(lt, 0.7, 0.2), 5)
    return m

def sc_meat(lt, dur, ov):
    def fn(d):
        ring_edge(d)
        ell(d, -20, 20, 200, 110)
        poly(d, [(150, 20), (290, -100), (290, 140)])
        ell(d, -130, -5, 20, 20, 0)
        line(d, [(-70, -70), (-40, 0), (-70, 80)], 9)
        for k in range(4): line(d, [(-10 + k * 45, -60), (10 + k * 45, 0), (-10 + k * 45, 60)], 6)
    m = pour(art("fish", fn), lt)
    put(ov, ccard("meat", [("MEAT EATERS", "h", 104, ESP), ("no sweet tooth", "s", 86, CARA)], w=940), CX, TOP, pu(lt, 0.0), 1.2)
    put(ov, cupcake(), 820, LOW + 10, pu(lt, 0.4, 0.25), 0, 1.35)
    put(ov, xmark(150), 820, LOW + 10, pu(lt, dur * 0.6, 0.18))
    put(ov, ccard("m1", [("scientists think", "k", 60, ESP)], pad=(30, 6), rule=False), 300, LOW + 10, pu(lt, 0.2, 0.22), -4)
    return m

def sc_end(lt, dur, ov, ca):
    def fn(d):
        ring_edge(d); heart(d, 0, 10, 15); paw(d, 0, 20, 1.6, 0)
    m = pour(art("pawheart", fn), lt)
    k = eout(min(1, max(0, (lt - ca) / 0.3))); on = lt >= ca
    if on: put(ov, ccard("e2", [("IT'S TRUE.", "h", 132, RASP), ("follow for more", "s", 70, CARA)], w=960), CX, TOP, pu(lt, ca, 0.25))
    else: put(ov, ccard("e1", [("SOUNDS FAKE?", "h", 120, ESP)], w=960), CX, TOP, pu(lt, 0.0, 0.25))
    # slider card
    if "sw" not in _CARD:
        b = Image.new("RGBA", (940, 270), (0, 0, 0, 0))
        sh = Image.new("L", b.size, 0); ImageDraw.Draw(sh).rounded_rectangle([24, 30, 924, 254], radius=22, fill=150)
        b.paste(Image.new("RGBA", b.size, (24, 12, 6, 255)), (0, 0), sh.filter(ImageFilter.GaussianBlur(10)))
        db = ImageDraw.Draw(b)
        db.rounded_rectangle([14, 14, 914, 238], radius=22, fill=CREAM + (255,))
        db.rounded_rectangle([26, 26, 902, 226], radius=14, outline=ESP + (255,), width=3)
        _CARD["sw"] = b
    sw = _CARD["sw"].copy(); d = ImageDraw.Draw(sw)
    w_, h_ = sw.size; x0, x1, yc = 170, w_ - 190, 92
    d.rounded_rectangle([x0 - 50, yc - 44, x1 + 50, yc + 44], radius=44, fill=(222, 210, 190, 255))
    fx = x0 + (x1 - x0) * k
    if k > 0: d.rounded_rectangle([x0 - 50, yc - 44, fx + 44, yc + 44], radius=44, fill=CARA + (255,))
    d.ellipse([fx - 52, yc - 52, fx + 52, yc + 52], fill=ESP + (255,))
    pp = paw_print(0.62, CREAM + (255,)); sw.alpha_composite(pp, (int(fx - pp.width / 2), int(yc - pp.height / 2)))
    fl = F("c", 48)
    d.text((x0 - 50, yc + 56), "FAKE", font=fl, fill=(ESP if not on else (170, 150, 130)) + (255,))
    d.text((x1 + 50 - fl.getlength("TRUE"), yc + 56), "TRUE", font=fl, fill=(RASP if on else (170, 150, 130)) + (255,))
    if on: d.line([(x0 - 54, yc + 88), (x0 - 46 + fl.getlength("FAKE"), yc + 88)], fill=RASP + (255,), width=6)
    put(ov, sw, CX, LOW, pu(lt, 0.0, 0.25))
    return m

SCENES = {"hook": sc_hook, "tease": sc_tease, "test": sc_test, "parts": sc_parts, "gene": sc_gene,
          "bigcats": sc_bigcats, "meat": sc_meat}

# ---------- timeline ----------
voice, words, total = narrate(spec, lead=0.08)
LINES = spec["lines"]

def scene(i, lt, t):
    ln = LINES[i]; dur = ln["_se"] - ln["_s"]; sc = ln["scene"]
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    if sc["type"] == "end": m = sc_end(lt, dur, ov, sc.get("click_at", 0.5))
    else: m = SCENES[sc["type"]](lt, dur, ov)
    return m, ov

STIR = 0.5
def frame_parts(t):
    ln = active_line(spec, t) or LINES[0]; i = LINES.index(ln)
    lt = max(0.0, t - ln["_s"])
    if t > total - 0.45:   # stir back into the hook for the loop
        u = (t - (total - 0.45)) / 0.45
        m_old, ov_old = scene(i, lt, t)
        m_new, ov_new = scene(0, 0.0, 0.0)
        old = swirl(liquid(m_old), 4.5 * ease(u)); new = swirl(liquid(m_new), -3.0 * (1 - ease(u)))
        col = old * (1 - ease(u)) + new * ease(u)
        ov = Image.blend(ov_old, ov_new, ease(u))
        return col, ov
    m, ov = scene(i, lt, t)
    col = liquid(m)
    if i > 0 and lt < STIR:
        p = LINES[i - 1]; m_old, ov_old = scene(i - 1, p["_se"] - p["_s"], t)
        u = lt / STIR
        old = swirl(liquid(m_old), 4.5 * ease(u))
        col = old * (1 - ease(u)) + col * ease(u)
        if u < 0.5:
            a = np.asarray(ov_old).copy(); a[..., 3] = (a[..., 3] * (1 - u / 0.5)).astype(np.uint8)
            ov_old = Image.fromarray(a); ov_old.alpha_composite(ov); ov = ov_old
    return col, ov

# ---------- captions + progress ----------
groups = caption_groups(words, 3)
CAP_Y = 1590
def caption(d, t):
    gi, g = group_at(groups, words, t)
    if g is None: return
    ws = [words[i][0] for i in g]; size = 70; f = F("c", size)
    while f.getlength(" ".join(ws)) > W - 240 and size > 44: size -= 4; f = F("c", size)
    gap = f.getlength(" ") + 6
    tw_ = sum(f.getlength(w) for w in ws) + gap * (len(ws) - 1); x = (W - tw_) / 2; y = CAP_Y
    bx0, bx1, by0, by1 = x - 50, x + tw_ + 50, y - 26, y + size + 30
    def zig(y0, sgn):
        pts = []; n = int((bx1 - bx0) / 18)
        for j in range(n + 1): pts.append((bx0 + j * (bx1 - bx0) / n, y0 + sgn * (8 if j % 2 else 0)))
        return pts
    top = zig(by0, -1); bot = zig(by1, 1)[::-1]
    d.polygon([(px + 6, py + 9) for px, py in top + bot], fill=(36, 20, 12))
    d.polygon(top + bot, fill=(253, 251, 245))
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2]; wl = f.getlength(w)
        if on:
            d.rounded_rectangle([x - 10, y + size * 0.12, x + wl + 10, y + size * 1.12], radius=16, fill=CARA)
            d.text((x, y), w, font=f, fill=(255, 255, 255))
        else: d.text((x, y), w, font=f, fill=ESP)
        x += wl + gap

def frame(t, fi):
    col, ov = frame_parts(t)
    col = drift(np.ascontiguousarray(col, np.float32), t)
    col = (col * WALL + GLOSS)
    arr = TABLE.copy()
    sl = arr[CY - RC: CY + RC, CX - RC: CX + RC]
    arr[CY - RC: CY + RC, CX - RC: CX + RC] = sl * (1 - DISK) + col * DISK
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")
    im.alpha_composite(ov)
    im = im.convert("RGB"); d = ImageDraw.Draw(im)
    caption(d, t)
    d.rounded_rectangle([40, H - 26, W - 40, H - 14], radius=6, fill=(46, 28, 18))
    pw = int((W - 80) * t / total)
    if pw > 12: d.rounded_rectangle([40, H - 26, 40 + pw, H - 14], radius=6, fill=CARA)
    return im.tobytes()

# ---------- music: swung cafe jazz ----------
n = len(voice); music = np.zeros(n, np.float32); rng = np.random.default_rng(77)
def ep(f, dur=1.2, g=1.0):
    tt = np.arange(int(dur * SR)) / SR
    mod = np.sin(2 * np.pi * f * 1.0 * tt) * 1.2 * np.exp(-tt * 5)
    s = np.sin(2 * np.pi * f * tt + mod) * np.exp(-tt * 2.2) * (1 - np.exp(-tt * 300))
    return s * g
def bassn(f, dur=0.6):
    tt = np.arange(int(dur * SR)) / SR
    return (np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(4 * np.pi * f * tt)) * np.exp(-tt * 4) * (1 - np.exp(-tt * 200))
# Fmaj7 Dm7 Gm7 C7 (two beats each bar of 4 at 92 bpm)
CH = [((174.61, 220.0, 261.63, 329.63), (87.31, 110.0, 130.81, 110.0)),
      ((146.83, 174.61, 220.0, 261.63), (73.42, 87.31, 110.0, 87.31)),
      ((196.0, 233.08, 293.66, 349.23), (98.0, 116.54, 146.83, 116.54)),
      ((130.81, 164.81, 233.08, 293.66), (65.41, 82.41, 98.0, 110.0))]
beat = 60 / 92; tt = 0.0; bar = 0
while tt < total:
    chord, bl = CH[bar % 4]
    for j, fq in enumerate(chord): place(music, tt + 0.01 * j, ep(fq, 1.6), 0.07)
    place(music, tt + beat * 2.66, sum(ep(fq, 0.6) for fq in chord) / 2, 0.06)
    for b in range(4):
        place(music, tt + b * beat, bassn(bl[b]), 0.22)
        nn = int(0.12 * SR); br = rng.normal(0, 1, nn) * np.exp(-np.arange(nn) / SR * 30)
        br = np.convolve(br, [1, -0.9], "same")
        place(music, tt + b * beat, br, 0.025); place(music, tt + b * beat + beat * 0.66, br * 0.6, 0.02)
    tt += beat * 4; bar += 1
def clink(at, g=0.1):
    t_ = np.arange(int(0.5 * SR)) / SR
    s = (np.sin(2 * np.pi * 2650 * t_) + 0.6 * np.sin(2 * np.pi * 4130 * t_) + 0.3 * np.sin(2 * np.pi * 6020 * t_)) * np.exp(-t_ * 14)
    place(music, at, s, g)
def hiss(at, dur=0.6, g=0.04):
    nn = int(dur * SR); s = rng.normal(0, 1, nn); s = np.convolve(s, [1, -1], "same")
    place(music, at, s * np.sin(np.pi * np.arange(nn) / nn) ** 2, g)
hook_hit(music, 0.3)
clink(0.02, 0.08)
for i, ln in enumerate(LINES):
    s0 = ln["_s"]; typ = ln["scene"]["type"]; du = ln["_se"] - s0
    if i > 0: whoosh(music, s0 + 0.1, 0.08, 0.4); clink(s0, 0.09); hiss(s0 + 0.05)
    if typ == "end":
        c0 = s0 + ln["scene"].get("click_at", 0.5)
        nn = int(0.03 * SR); place(music, c0 - 0.02, rng.normal(0, 1, nn) * np.exp(-np.arange(nn) / SR * 200), 0.2)
        for j, fq in enumerate((523.25, 659.25, 783.99, 1046.5)): place(music, c0 + 0.08 + j * 0.07, ep(fq, 1.4), 0.12)
clink(total - 0.45, 0.08)
write_audio(voice, music, work + "_audio.wav", music_gain=0.5, duck=0.45)

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in LINES))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=22); print(f"done {total:.1f}s")
