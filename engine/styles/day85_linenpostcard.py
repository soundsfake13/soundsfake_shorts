"""Day 85 — LINEN POSTCARD style (Lake Hillier is naturally pink).
A pile of mid-century 'linen' picture postcards dealt one by one onto a teal desk:
- every card front is an AIRBRUSHED painting printed on textured linen stock: procedural top-down aerial of an island
  (fbm coastline, distance-field shallows, broken surf line, sand rim, mottled scrub, granite patches, a pink lake
  with lighter edges and a white salt crust) cropped and zoomed per scene, plus a painted side-view shoreline for the
  glass scene; a woven 'linen' emboss (fine warp/weft noise + weave) is multiplied over the whole card, colours pushed
  saturated, white deckle-free border with rounded corners and a soft desk shadow;
- card backs: cream stock, letterpress POST CARD header, divider + address lines, perforated stamps, circular
  postmarks with wavy cancel lines and red rubber stamps that SLAM in (scale + tilt + thud), Kalam handwriting that
  writes itself left to right;
- big 'large-letter' block type (Bowlby One) with a white outline, deep plum extrusion and a glossy pink gradient;
  Pacifico script titles; Old Standard letterpress for small caps;
- motion language: each new line deals a new card in from the right (slides + settles with a tilt) on top of the
  last; inside cards the 'camera' drifts over the painting, stamps slam, pins drop, a plane flies the route;
- captions: white airmail label with red/blue chevron border, navy type, active word on a pink pill; the progress
  bar is an airmail stripe;
- ending: a postage slider FAKE -> TRUE whose knob is a postmark disc; track floods pink; dissolves back to the hook.
Music: original breezy D-major 'ukulele' strum (Karplus-Strong) + soft bass + shaker; paper swish + slap on each deal,
stamp thuds.
Usage: python3 engine/styles/day85_linenpostcard.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

BOWL = "BowlbyOne-Regular.ttf"; SCRIPT = "Pacifico-Regular.ttf"; HAND = "Kalam-Bold.ttf"
LP = "OldStandard-Bold.ttf"; LPI = "OldStandard-Italic.ttf"
NAVY = (28, 38, 84); CREAM = (246, 238, 220); PINK = (240, 92, 152); HOT = (226, 54, 128)
RED = (206, 44, 52); BLUE = (34, 74, 160); PLUM = (96, 24, 70); WHITE = (255, 255, 255)
_F = {}
def F(name, s):
    s = max(4, int(s)); k = (name, s)
    if k not in _F: _F[k] = ImageFont.truetype(f"{FONTS}/{name}", s)
    return _F[k]

CW, CH = 940, 1300          # card size
CX, CY = 540, 790           # card centre on screen
BORDER = 26

# ---------------- noise / textures ----------------
def fbm(h, w, seed, scales=((6, 1.0), (12, 0.5), (24, 0.25), (48, 0.13), (96, 0.07))):
    rng = np.random.default_rng(seed); acc = np.zeros((h, w), np.float32); tot = 0
    for s, a in scales:
        g = rng.normal(0, 1, (s + 1, s + 1)).astype(np.float32)
        acc += a * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC); tot += a
    return acc / tot

def linen(h, w, seed=4):
    rng = np.random.default_rng(seed)
    nx = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigmaX=9, sigmaY=0.6)
    ny = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigmaX=0.6, sigmaY=9)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    weave = np.sin(xx * 2 * np.pi / 3.3) * np.sin(yy * 2 * np.pi / 3.3)
    t = nx / (nx.std() + 1e-6) * 0.5 + ny / (ny.std() + 1e-6) * 0.5 + 0.35 * weave
    return (t / np.abs(t).max()).astype(np.float32)

LIN = linen(CH, CW)
LIN3 = LIN[..., None]
_yy, _xx = np.mgrid[0:CH, 0:CW].astype(np.float32)

# ---------------- RGBA helpers ----------------
def to_rgba(im): return np.asarray(im, np.float32) / 255.0

def paste(dst, rgba, cx, cy, a=1.0, scale=1.0, rot=0.0):
    """alpha-composite float RGBA (0..1) centred at (cx,cy) onto float RGB dst (0..255)."""
    if a <= 0.003: return
    if scale != 1.0 or rot != 0.0:
        h, w = rgba.shape[:2]; d = int(math.hypot(w, h) * max(scale, 1.0)) + 4
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rot, scale); M[0, 2] += d / 2 - w / 2; M[1, 2] += d / 2 - h / 2
        rgba = cv2.warpAffine(rgba, M, (d, d), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    h, w = rgba.shape[:2]; x0 = int(round(cx - w / 2)); y0 = int(round(cy - h / 2))
    H_, W_ = dst.shape[:2]
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W_, x0 + w), min(H_, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    s = rgba[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    al = s[..., 3:4] * a
    dst[Y0:Y1, X0:X1] = dst[Y0:Y1, X0:X1] * (1 - al) + s[..., :3] * 255 * al

_TC = {}
def text_rgba(s, font, size, fill, stroke=0, stroke_fill=None, shadow=None, track=0):
    key = (s, font, size, fill, stroke, stroke_fill, shadow, track)
    if key in _TC: return _TC[key]
    f = F(font, size)
    wtot = f.getlength(s) + track * max(0, len(s) - 1)
    pad = stroke + 24 + (abs(shadow[0]) + abs(shadow[1]) if shadow else 0)
    asc, desc = f.getmetrics()
    im = Image.new("RGBA", (int(wtot + 2 * pad), int(asc + desc + 2 * pad)), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    def draw_at(ox, oy, col, sw, sf):
        x = pad + ox
        if track == 0:
            d.text((x, pad + oy), s, font=f, fill=col, stroke_width=sw, stroke_fill=sf)
        else:
            for ch in s:
                d.text((x, pad + oy), ch, font=f, fill=col, stroke_width=sw, stroke_fill=sf); x += f.getlength(ch) + track
    if shadow:
        sh = Image.new("RGBA", im.size, (0, 0, 0, 0)); d0 = d; d = ImageDraw.Draw(sh)
        draw_at(shadow[0], shadow[1], shadow[2], stroke, shadow[2])
        im = Image.alpha_composite(im, sh); d = ImageDraw.Draw(im)
    draw_at(0, 0, fill, stroke, stroke_fill)
    r = to_rgba(im); _TC[key] = r; return r

def block_text(s, size, top=(255, 176, 214), bot=(232, 58, 138), ext=PLUM, outline=WHITE):
    key = ("block", s, size, top, bot, ext)
    if key in _TC: return _TC[key]
    f = F(BOWL, size); bb = f.getbbox(s)
    depth = max(6, int(size * 0.085)); ow = max(5, size // 20); pad = 30 + depth + ow
    w = bb[2] - bb[0] + 2 * pad; h = bb[3] - bb[1] + 2 * pad
    m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).text((pad - bb[0], pad - bb[1]), s, font=f, fill=255)
    M = np.asarray(m, np.float32) / 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ow + 1, 2 * ow + 1))
    O = cv2.dilate(M, k)
    E = np.zeros_like(O)
    for i in range(1, depth + 1):
        Mi = np.float32([[1, 0, i * 0.75], [0, 1, i]])
        E = np.maximum(E, cv2.warpAffine(O, Mi, (w, h)))
    Sh = cv2.GaussianBlur(cv2.warpAffine(np.maximum(E, O), np.float32([[1, 0, 6], [0, 1, 10]]), (w, h)), (0, 0), 7)
    out = np.zeros((h, w, 4), np.float32)
    def lay(col, al):
        c = np.array(col, np.float32) / 255 if not isinstance(col, np.ndarray) else col
        a3 = al[..., None]
        out[..., :3] = out[..., :3] * (1 - a3) + c * a3
        out[..., 3] = out[..., 3] * (1 - al) + al
    lay((20, 10, 30), Sh * 0.45)
    yy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    extc = np.array(ext, np.float32) / 255 * (1.0 - 0.35 * yy) * np.ones((1, w, 1), np.float32)
    lay(extc, E)
    lay(outline, O)
    g = (np.clip((np.linspace(0, 1, h) - pad / h) / max(1e-3, 1 - 2 * pad / h), 0, 1)).astype(np.float32)[:, None, None]
    fillc = (np.array(top, np.float32) * (1 - g) + np.array(bot, np.float32) * g) / 255 * np.ones((1, w, 1), np.float32)
    lay(fillc, M)
    # glossy band in the upper third of the letters
    gl = np.clip(1 - np.abs(g[..., 0] - 0.22) / 0.12, 0, 1) * M * 0.35
    lay((1, 1, 1), gl * np.ones((1, w), np.float32))
    _TC[key] = out; return out

def grunge(h, w, seed):
    n = fbm(h, w, seed, ((10, 1), (40, 0.6), (120, 0.5)))
    return np.clip(0.75 + n * 1.6, 0, 1).astype(np.float32)

def rubber(lines, size, col=RED, rot_pad=0):
    key = ("rub", tuple(lines), size, col)
    if key in _TC: return _TC[key]
    f = F(BOWL, size); lh = int(size * 1.12)
    tw = max(f.getlength(s) for s in lines); w = int(tw + size * 1.2); h = int(lh * len(lines) + size * 0.9)
    im = Image.new("RGBA", (w + 20, h + 20), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    c = col + (255,)
    d.rounded_rectangle((10, 10, w + 10, h + 10), radius=size // 3, outline=c, width=max(5, size // 9))
    d.rounded_rectangle((10 + size // 5, 10 + size // 5, w + 10 - size // 5, h + 10 - size // 5), radius=size // 5, outline=c, width=max(2, size // 22))
    for i, s in enumerate(lines):
        d.text(((w + 20) / 2, 10 + size * 0.45 + lh * i + lh / 2), s, font=f, fill=c, anchor="mm")
    r = to_rgba(im); r[..., 3] *= grunge(r.shape[0], r.shape[1], len(lines[0]) + size)
    _TC[key] = r; return r

def postmark(lines=("MIDDLE IS.", "17 DEC", "W.A."), r=100, col=NAVY, waves=True):
    key = ("pm", lines, r, col, waves)
    if key in _TC: return _TC[key]
    w = int(2 * r + (380 if waves else 0) + 30); h = 2 * r + 30
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im); c = col + (255,)
    cx, cy = r + 15, r + 15
    d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=c, width=7)
    d.ellipse((cx - r + 16, cy - r + 16, cx + r - 16, cy + r - 16), outline=c, width=3)
    fs = int(r * 0.3)
    for i, s in enumerate(lines):
        d.text((cx, cy + (i - 1) * fs * 1.15), s, font=F(LP, fs), fill=c, anchor="mm")
    if waves:
        for k in range(5):
            y0 = cy - 64 + k * 32
            pts = [(cx + r + 14 + x, y0 + 9 * math.sin(x / 30.0)) for x in range(0, 370, 4)]
            d.line(pts, fill=c, width=6)
    out = to_rgba(im); out[..., 3] *= grunge(h, w, r + 7) * 0.92
    _TC[key] = out; return out

def stamp(art, label, sub="AIR MAIL"):
    """perforated postage stamp around an RGB float art (h,w,3, 0..255)."""
    key = ("stamp", id(art), label)
    if key in _TC: return _TC[key]
    h, w = art.shape[:2]; m = 20; th = 64
    Wt, Ht = w + 2 * m, h + 2 * m + th
    out = np.zeros((Ht + 16, Wt + 16, 4), np.float32)
    body = np.ones((Ht, Wt, 3), np.float32) * np.array([252, 250, 244], np.float32) / 255
    body[m:m + h, m:m + w] = art / 255
    im = Image.fromarray((body * 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    d.text((Wt / 2, m + h + th * 0.36), label, font=F(LP, 30), fill=NAVY, anchor="mm")
    d.text((Wt / 2, m + h + th * 0.80), sub, font=F(LP, 18), fill=RED, anchor="mm")
    body = np.asarray(im, np.float32) / 255
    a = np.ones((Ht, Wt), np.float32)
    pr, step = 7, 22
    for x in np.arange(step / 2, Wt, step):
        cv2.circle(a, (int(x), 0), pr, 0, -1, cv2.LINE_AA); cv2.circle(a, (int(x), Ht - 1), pr, 0, -1, cv2.LINE_AA)
    for y in np.arange(step / 2, Ht, step):
        cv2.circle(a, (0, int(y)), pr, 0, -1, cv2.LINE_AA); cv2.circle(a, (Wt - 1, int(y)), pr, 0, -1, cv2.LINE_AA)
    sh = cv2.GaussianBlur(np.pad(a, 8), (0, 0), 4)
    out[..., 3] = np.roll(np.roll(sh, 4, 0), 3, 1) * 0.35
    o = out[8:8 + Ht, 8:8 + Wt]
    a3 = a[..., None]
    o[..., :3] = o[..., :3] * (1 - a3) + body * a3
    o[..., 3] = o[..., 3] * (1 - a) + a
    _TC[key] = out; return out

# ---------------- the aerial painting ----------------
WS = 1600
def make_world():
    yy, xx = np.mgrid[0:WS, 0:WS].astype(np.float32)
    n1 = fbm(WS, WS, 3); n2 = fbm(WS, WS, 5, ((5, 1), (10, 0.5), (20, 0.25)))
    f = 1 - ((xx - 820) / 560) ** 2 - ((yy - 930) / 430) ** 2 + 0.5 * n1
    island = (f > 0).astype(np.uint8)
    lf = 1 - ((xx - 760) / 255) ** 2 - ((yy - 565) / 128) ** 2 + 0.22 * n2 + 0.12 * np.sin((xx - 760) / 70)
    lake = (lf > 0).astype(np.uint8)
    island = np.maximum(island, cv2.dilate(lake, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (95, 95))))
    # keep the main island + a few islets
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(island)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    island = (lab == big).astype(np.uint8)
    for (ix, iy, rr, sd) in ((230, 300, 55, 11), (1390, 420, 80, 12), (1330, 1430, 60, 13), (180, 1240, 95, 14), (1480, 980, 40, 15)):
        g = 1 - ((xx - ix) / rr) ** 2 - ((yy - iy) / (rr * 0.75)) ** 2 + 0.6 * fbm(WS, WS, sd, ((8, 1), (16, 0.5)))
        island = np.maximum(island, (g > 0).astype(np.uint8))
    lake = lake * island
    dout = cv2.distanceTransform(1 - island, cv2.DIST_L2, 5)
    din = cv2.distanceTransform(island, cv2.DIST_L2, 5)
    dl = cv2.distanceTransform(lake, cv2.DIST_L2, 5)
    deep = np.array([18, 62, 140], np.float32); mid = np.array([24, 112, 178], np.float32); shal = np.array([60, 190, 205], np.float32)
    s1 = np.exp(-dout / 70)[..., None]; s2 = np.exp(-dout / 22)[..., None]
    sea = deep * (1 - s1) + mid * s1
    sea = sea * (1 - s2) + shal * s2
    n3 = fbm(WS, WS, 21, ((30, 1), (60, 0.6), (120, 0.4)))
    sea *= (1 + 0.05 * np.sin(xx / 9 + yy / 23 + 4 * n3))[..., None]
    surf = ((dout > 1) & (dout < 9)).astype(np.float32) * np.clip(0.6 + 1.5 * n3, 0, 1)
    surf = cv2.GaussianBlur(surf, (0, 0), 1.5)
    img = sea * (1 - surf[..., None]) + np.array([250, 252, 250], np.float32) * surf[..., None]
    n4 = fbm(WS, WS, 31, ((20, 1), (50, 0.7), (130, 0.5), (260, 0.3)))
    dark = np.array([36, 86, 50], np.float32); midg = np.array([80, 132, 64], np.float32); olive = np.array([138, 150, 84], np.float32)
    u = np.clip(0.5 + n4 * 1.4, 0, 1)[..., None]
    veg = dark * (1 - u) + midg * u
    gran = 0.8 * np.clip((fbm(WS, WS, 41, ((10, 1), (25, 0.5))) - 0.38) * 6, 0, 1)[..., None] * np.clip((din - 40) / 30, 0, 1)[..., None]
    veg = veg * (1 - gran) + np.array([168, 166, 158], np.float32) * gran
    oli = np.clip((n4 - 0.15) * 4, 0, 1)[..., None] * 0.5
    veg = veg * (1 - oli) + olive * oli
    sand = np.clip(1 - (din - 6) / 10, 0, 1)[..., None]
    land = veg * (1 - sand) + np.array([236, 220, 178], np.float32) * sand
    # salt crust rim around the lake
    rim = (cv2.dilate(lake, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) - lake).astype(np.float32)
    rim = cv2.GaussianBlur(rim, (0, 0), 1.6)[..., None]
    land = land * (1 - rim) + np.array([250, 246, 240], np.float32) * rim
    lk = np.clip(dl / 70, 0, 1)[..., None]
    lakec = np.array([252, 170, 204], np.float32) * (1 - lk) + np.array([238, 86, 150], np.float32) * lk
    lakec *= (1 + 0.04 * n3)[..., None]
    isl = cv2.GaussianBlur(island.astype(np.float32), (0, 0), 1.2)[..., None]
    lkm = cv2.GaussianBlur(lake.astype(np.float32), (0, 0), 1.2)[..., None]
    img = img * (1 - isl) + land * isl
    img = img * (1 - lkm) + lakec * lkm
    img = cv2.GaussianBlur(img, (0, 0), 1.1)
    img *= (1.1 - 0.2 * (xx + yy) / (2 * WS))[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)

WORLD = make_world()
LAKE_C = (760, 565)

def aerial(w, h, cxw, cyw, z):
    M = np.float32([[z, 0, w / 2 - z * cxw], [0, z, h / 2 - z * cyw]])
    return cv2.warpAffine(WORLD, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(18, 62, 140)).astype(np.float32)

def make_shore():
    """painted side view: sky, far ocean, dunes, salt edge, pink lake."""
    h, w = CH - 2 * BORDER, CW - 2 * BORDER
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = yy / h
    vv = np.clip(v / 0.56, 0, 1)[..., None]
    sky = np.array([84, 160, 226], np.float32) * (1 - vv) + np.array([214, 234, 246], np.float32) * vv
    img = sky.copy()
    # clouds
    cl = np.clip(fbm(h, w, 61, ((4, 1), (8, 0.6), (16, 0.3))) * 2.2 - 0.25, 0, 1) * np.clip(1 - np.abs(v - 0.3) / 0.16, 0, 1)
    cl = cv2.GaussianBlur(cl, (0, 0), 6)[..., None]
    img = img * (1 - cl * 0.85) + np.array([255, 255, 255], np.float32) * cl * 0.85
    hz = 0.56 * h
    sea = (yy > hz).astype(np.float32)[..., None]
    img = img * (1 - sea) + (np.array([22, 84, 168], np.float32) + 18 * np.sin(xx / 13 + yy)[..., None] * (yy > hz)[..., None]) * sea
    dn = fbm(1, w, 71, ((6, 1), (14, 0.4), (40, 0.2)))[0]
    dtop = 0.605 * h - 46 * np.clip(dn * 1.3 + 0.5, 0, 1.4)
    dune = (yy > dtop[None, :]).astype(np.float32)
    dn2 = fbm(h, w, 72, ((30, 1), (80, 0.5)))
    dunec = np.array([52, 104, 56], np.float32) * (1 - np.clip(dn2 + 0.5, 0, 1)[..., None]) + np.array([96, 140, 70], np.float32) * np.clip(dn2 + 0.5, 0, 1)[..., None]
    dunec *= (1.15 - 0.3 * np.clip((yy - dtop[None, :]) / 40, 0, 1))[..., None]
    dune = cv2.GaussianBlur(dune, (0, 0), 1.2)[..., None]
    img = img * (1 - dune) + dunec * dune
    sy = 0.68 * h + 8 * np.sin(xx[0] / 120)
    sandm = cv2.GaussianBlur((yy > sy[None, :]).astype(np.float32), (0, 0), 1.2)[..., None]
    img = img * (1 - sandm) + np.array([246, 240, 230], np.float32) * sandm
    ly = sy + 22
    lm = cv2.GaussianBlur((yy > ly[None, :]).astype(np.float32), (0, 0), 1.5)[..., None]
    q = np.clip((yy - ly[None, :]) / (h - ly[None, :]), 0, 1)[..., None]
    lakec = np.array([250, 168, 202], np.float32) * (1 - q) + np.array([232, 72, 142], np.float32) * q
    rip = np.clip(np.sin(yy * 0.35 * (1 + 2 * q[..., 0]) + 3 * fbm(h, w, 73, ((20, 1),))) - 0.75, 0, 1) * 0.25
    lakec = lakec + rip[..., None] * 255 * (1 - q) * 0.6
    img = img * (1 - lm) + lakec * lm
    img = cv2.GaussianBlur(img, (0, 0), 0.9)
    return np.clip(img, 0, 255).astype(np.float32)

SHORE = make_shore()

# ---------------- card building ----------------
def card_front(photo):
    c = np.ones((CH, CW, 3), np.float32) * 250
    c[BORDER:CH - BORDER, BORDER:CW - BORDER] = photo
    return c

def card_back():
    c = np.ones((CH, CW, 3), np.float32) * np.array(CREAM, np.float32)
    paste(c, text_rgba("POST CARD", LP, 58, NAVY, track=14), CW / 2, 92)
    return c

BACK = card_back()

def finish(c, front=True):
    k = 0.10 if front else 0.05
    c = c * (1 + k * LIN3)
    if front:  # linen prints: a touch more saturated + soft printed vignette
        g = c.mean(axis=2, keepdims=True); c = g + (c - g) * 1.12
    return c

def hand(c, s, x, y, size, p=1.0, col=NAVY):
    """handwriting revealed left to right (p in 0..1); x = left edge."""
    r = text_rgba(s, HAND, size, col)
    if p < 1:
        r = r.copy(); w = r.shape[1]; cut = 24 + p * (w - 48)
        ramp = np.clip((cut - np.arange(w)) / 14, 0, 1).astype(np.float32)
        r[..., 3] *= ramp[None, :]
    paste(c, r, x + r.shape[1] / 2 - 24, y)

def slam(lt, t0, d=0.22):
    """(alpha, scale, rot-extra) for a stamp landing at t0."""
    if lt < t0: return 0.0, 1.0, 0.0
    u = min(1.0, (lt - t0) / d)
    return min(1.0, u * 2.5), 1.0 + 0.45 * (1 - eout(u)), 6 * (1 - eout(u))

def seq(lt, t0, d=0.4): return float(np.clip((lt - t0) / d, 0, 1))

def word_lt(ln, key, default):
    for w in words[ln["_w0"]:ln["_w1"]]:
        if key.lower() in w[0].lower(): return w[1] - ln["_s"]
    return default

# ---------------- scenes (draw a card, return content) ----------------
def sc_hook(ln, lt, dur):
    z = 1.05 + 0.06 * ease(lt / max(dur, 1))
    ph = aerial(CW - 2 * BORDER, CH - 2 * BORDER, LAKE_C[0] + 10, LAKE_C[1] - 330 + 20 * ease(lt / 3), z)
    c = finish(card_front(ph))
    paste(c, text_rgba("There's a lake", SCRIPT, 112, WHITE, 7, NAVY, (5, 8, (10, 20, 50, 170))), CW / 2, 170)
    paste(c, text_rgba("that's naturally", SCRIPT, 112, WHITE, 7, NAVY, (5, 8, (10, 20, 50, 170))), CW / 2, 318)
    sh = 0.0
    paste(c, block_text("BUBBLEGUM", 118), CW / 2, 476)
    paste(c, block_text("PINK.", 210), CW / 2, 668)
    # glossy sweep across the block letters
    return c

def sc_tease(ln, lt, dur):
    c = BACK.copy()
    # address side
    for i in range(4):
        y = 930 + i * 90
        c[y:y + 3, 430:CW - 70] = np.array([150, 140, 170], np.float32)
    c[830:CH - 90, 380:383] = np.array([150, 140, 170], np.float32)
    hand(c, "To: You", 450, 890, 64, 1.0)
    hand(c, "(yes, you)", 450, 980, 54, 1.0, (90, 96, 140))
    st = stamp(ST_LAKE, "LAKE HILLIER")
    paste(c, st, CW - 170, 300, rot=-3)
    a, s, r = slam(lt, 0.05)
    paste(c, postmark(), CW - 60, 330, a, s, 8 + r)
    t1 = word_lt(ln, "dye", 0.3); t2 = word_lt(ln, "filter", 0.9)
    hand(c, "No dye.", 70, 260, 118, seq(lt, t1 - 0.25, 0.45), NAVY)
    hand(c, "No filter.", 70, 420, 118, seq(lt, t2 - 0.25, 0.55), NAVY)
    t3 = word_lt(ln, "strangest", dur * 0.45)
    a, s, r = slam(lt, t3)
    paste(c, rubber(["THE STRANGEST", "PART COMES LAST"], 62), CW / 2, 680, a * 0.95, s, 5 + r)
    return finish(c, False)

def make_map():
    h, w = CH - 2 * BORDER, CW - 2 * BORDER
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sea = np.array([170, 214, 228], np.float32) * (1 - yy[..., None] / h * 0.6) + np.array([92, 160, 206], np.float32) * (yy[..., None] / h * 0.6)
    img = sea.copy()
    # graticule
    for gx in range(60, w, 170): img[:, gx:gx + 2] *= 0.9
    for gy in range(80, h, 170): img[gy:gy + 2, :] *= 0.9
    cn = fbm(1, w, 81, ((8, 1), (20, 0.5), (50, 0.25)))[0]
    coast = 330 + 50 * cn + 30 * np.sin(xx[0] / 160)
    land = cv2.GaussianBlur((yy < coast[None, :]).astype(np.float32), (0, 0), 1.0)[..., None]
    lc = np.array([226, 210, 160], np.float32) * (1 - np.clip((coast[None, :] - yy) / 300, 0, 1)[..., None] * 0.25)
    img = img * (1 - land) + lc * land
    # coastal water lines (waterlining)
    d = cv2.distanceTransform((yy >= coast[None, :]).astype(np.uint8), cv2.DIST_L2, 5)
    for k in (10, 22, 36):
        img *= (1 - 0.18 * np.exp(-((d - k) / 1.4) ** 2))[..., None]
    rng = np.random.default_rng(8)
    isl = np.zeros((h, w), np.uint8)
    for _ in range(30):
        x = rng.uniform(40, w - 40); y = rng.uniform(coast.mean() + 90, h * 0.74)
        r = rng.uniform(6, 20)
        cv2.ellipse(isl, (int(x), int(y)), (int(r), int(r * rng.uniform(0.5, 0.9))), rng.uniform(0, 180), 0, 360, 1, -1, cv2.LINE_AA)
    MI = (int(w * 0.66), int(h * 0.50))
    cv2.ellipse(isl, MI, (62, 40), -15, 0, 360, 1, -1, cv2.LINE_AA)
    di = cv2.distanceTransform(1 - isl, cv2.DIST_L2, 5)
    for k in (6, 14):
        img *= (1 - 0.2 * np.exp(-((di - k) / 1.2) ** 2))[..., None]
    im = cv2.GaussianBlur(isl.astype(np.float32), (0, 0), 0.8)[..., None]
    img = img * (1 - im) + np.array([206, 196, 140], np.float32) * im
    cv2.ellipse(img, (MI[0] - 6, MI[1] - 14), (20, 11), -15, 0, 360, PINK, -1, cv2.LINE_AA)
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)); dr = ImageDraw.Draw(pil)
    dr.text((w / 2, int(coast.mean()) - 70), "W E S T E R N   A U S T R A L I A", font=F(LP, 34), fill=(110, 84, 50), anchor="mm")
    dr.text((w / 2, h * 0.84), "Southern Ocean", font=F(LPI, 64), fill=(40, 80, 130), anchor="mm")
    dr.text((MI[0] - 20, MI[1] + 92), "Recherche Archipelago", font=F(LPI, 34), fill=(40, 70, 110), anchor="mm")
    E = (int(w * 0.16), int(coast[int(w * 0.16)]) - 6)
    dr.ellipse((E[0] - 10, E[1] - 10, E[0] + 10, E[1] + 10), fill=NAVY)
    dr.text((E[0] + 4, E[1] - 40), "Esperance", font=F(LPI, 38), fill=NAVY, anchor="mm")
    # compass rose
    cx, cy, R = 130, int(h * 0.74), 62
    for ang, rr, col in ((0, R, RED), (90, R * 0.7, NAVY), (180, R * 0.7, NAVY), (270, R * 0.7, NAVY)):
        a = math.radians(ang)
        tip = (cx + rr * math.sin(a), cy - rr * math.cos(a))
        l = (cx + 14 * math.sin(a - math.pi / 2), cy - 14 * math.cos(a - math.pi / 2))
        r_ = (cx + 14 * math.sin(a + math.pi / 2), cy - 14 * math.cos(a + math.pi / 2))
        dr.polygon([tip, l, (cx, cy), r_], fill=col)
    dr.text((cx, cy - R - 26), "N", font=F(LP, 34), fill=RED, anchor="mm")
    return np.asarray(pil, np.float32), E, MI

MAP, ESP, MID = make_map()

def plane_rgba(size=70, col=NAVY):
    key = ("plane", size, col)
    if key in _TC: return _TC[key]
    s = size; im = Image.new("RGBA", (2 * s, 2 * s), (0, 0, 0, 0)); d = ImageDraw.Draw(im); c = col + (255,)
    cx = s
    d.ellipse((cx - s * 0.12, s * 0.15, cx + s * 0.12, s * 1.85), fill=c)           # fuselage (nose up)
    d.polygon([(cx - s * 0.95, s * 1.0), (cx + s * 0.95, s * 1.0), (cx + s * 0.12, s * 0.72), (cx - s * 0.12, s * 0.72)], fill=c)
    d.polygon([(cx - s * 0.4, s * 1.78), (cx + s * 0.4, s * 1.78), (cx + s * 0.08, s * 1.55), (cx - s * 0.08, s * 1.55)], fill=c)
    r = to_rgba(im); _TC[key] = r; return r

def pin_rgba(s=56):
    key = ("pin", s)
    if key in _TC: return _TC[key]
    im = Image.new("RGBA", (s * 2, int(s * 3.0)), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.ellipse((s * 0.2, s * 0.1, s * 1.8, s * 1.7), fill=RED + (255,))
    d.polygon([(s * 0.38, s * 1.3), (s * 1.62, s * 1.3), (s, s * 2.5)], fill=RED + (255,))
    d.ellipse((s * 0.62, s * 0.52, s * 1.38, s * 1.28), fill=(255, 255, 255, 255))
    r = to_rgba(im); _TC[key] = r; return r

def bez(p0, p1, p2, u):
    return ((1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * p1[0] + u * u * p2[0], (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * p1[1] + u * u * p2[1])

def sc_map(ln, lt, dur):
    ph = MAP.copy()
    p0 = (ESP[0], ESP[1] + 10); p2 = (MID[0] - 6, MID[1] - 14); p1 = ((p0[0] + p2[0]) / 2 - 40, p0[1] + 330)
    u = ease(seq(lt, 0.15, 1.5))
    pts = [bez(p0, p1, p2, v) for v in np.linspace(0, u, max(2, int(60 * u)))]
    for i in range(0, len(pts) - 1, 2):
        cv2.line(ph, (int(pts[i][0]), int(pts[i][1])), (int(pts[i + 1][0]), int(pts[i + 1][1])), RED, 5, cv2.LINE_AA)
    if 0 < u < 1:
        a2 = bez(p0, p1, p2, min(1, u + 0.02)); ang = math.degrees(math.atan2(a2[0] - pts[-1][0], -(a2[1] - pts[-1][1])))
        paste(ph, plane_rgba(46), pts[-1][0], pts[-1][1], 1.0, 1.0, -ang)
    tp = word_lt(ln, "Middle", 1.4)
    if lt > tp:
        v = seq(lt, tp, 0.35); bounce = -260 * (1 - eout(v)) + (18 * math.sin(v * 9) * (1 - v) if v < 1 else 0)
        paste(ph, pin_rgba(), p2[0], p2[1] - 70 + bounce, min(1, v * 3))
    c = finish(card_front(ph))
    paste(c, block_text("LAKE HILLIER", 104), CW / 2, 175)
    tw = word_lt(ln, "Western", dur * 0.6)
    if lt > tp + 0.1:
        a, s, r = slam(lt, tp + 0.15)
        paste(c, rubber(["MIDDLE ISLAND"], 44, BLUE), BORDER + p2[0] - 40, BORDER + p2[1] + 250, a * 0.92, s, -5 + r)
    return c

def sc_aerial(ln, lt, dur):
    k = ease(lt / max(dur, 1))
    z = 1.25 + 0.45 * k
    ph = aerial(CW - 2 * BORDER, CH - 2 * BORDER, LAKE_C[0] + 10, LAKE_C[1] - 60 + 40 * k, z)
    # plane shadow sweeping over
    pv = seq(lt, 0.2, 2.4)
    if 0 < pv < 1:
        pl = plane_rgba(90, (0, 0, 0)).copy(); pl[..., 3] *= 0.32
        pl = cv2.GaussianBlur(pl, (0, 0), 2.5)
        paste(ph, pl, -120 + pv * 1150, 1050 - pv * 700, 1.0, 1.0, -55)
    c = finish(card_front(ph))
    ta = word_lt(ln, "beside", dur * 0.4); tb = word_lt(ln, "blue", dur * 0.7)
    a, s, r = slam(lt, max(0.25, ta - 0.6))
    paste(c, tag_rgba("PINK LAKE", PINK), CW / 2 - 120, 850, a, s, -4 + r)
    a, s, r = slam(lt, tb - 0.15)
    paste(c, tag_rgba("DEEP BLUE OCEAN", BLUE), CW / 2 + 60, 250, a, s, 3 + r)
    paste(c, text_rgba("From the air!", SCRIPT, 96, WHITE, 6, NAVY, (4, 7, (10, 20, 50, 170))), CW / 2, CH - 150)
    return c

def tag_rgba(s, col, size=62):
    key = ("tag", s, col, size)
    if key in _TC: return _TC[key]
    f = F(BOWL, size); tw = f.getlength(s); w = int(tw + size * 1.0); h = int(size * 1.6)
    im = Image.new("RGBA", (w + 30, h + 30), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((19, 21, w + 19, h + 21), radius=h // 2, fill=(10, 20, 40, 110))
    d.rounded_rectangle((12, 12, w + 12, h + 12), radius=h // 2, fill=WHITE + (255,))
    d.rounded_rectangle((20, 20, w + 4, h + 4), radius=h // 2 - 8, fill=col + (255,))
    d.text((12 + w / 2, 12 + h / 2 + 2), s, font=f, fill=WHITE, anchor="mm")
    r = to_rgba(im); _TC[key] = r; return r

ST_LAKE = aerial(240, 240, LAKE_C[0], LAKE_C[1] + 40, 0.5)
ST_LAKE = np.clip(ST_LAKE * (1 + 0.06 * LIN3[:240, :240]), 0, 255)
def make_ocean_art():
    a = np.zeros((240, 240, 3), np.float32); yy, xx = np.mgrid[0:240, 0:240].astype(np.float32)
    a[:] = np.array([230, 242, 250], np.float32)
    for k in range(5):
        y0 = 70 + k * 36
        m = (yy > y0 + 14 * np.sin(xx / 22 + k)).astype(np.float32)
        a = a * (1 - m[..., None] * 0.55) + np.array([30, 100, 180], np.float32) * m[..., None] * 0.55
    cv2.circle(a, (180, 50), 26, (250, 200, 80), -1, cv2.LINE_AA)
    return a
ST_OCEAN = make_ocean_art()
def make_carrot_art():
    a = np.ones((240, 240, 3), np.float32) * np.array([250, 236, 214], np.float32)
    pts = np.array([[70, 70], [150, 50], [190, 200]], np.int32)
    body = np.array([[92, 64], [160, 96], [196, 206]], np.float64)
    poly = []
    for u in np.linspace(0, 1, 40):
        poly.append((92 + (190 - 92) * u + 0 * u, 70 + (205 - 70) * u))
    tri = np.array([[78, 92], [152, 52], [200, 214]], np.int32)
    cv2.fillPoly(a, [tri], (238, 118, 34), cv2.LINE_AA)
    for k in range(4):
        x0 = 110 + k * 18; y0 = 82 + k * 30
        cv2.line(a, (x0, y0), (x0 + 22, y0 - 8), (200, 84, 20), 4, cv2.LINE_AA)
    for dx, dy in ((-40, -40), (-10, -54), (-52, -12)):
        cv2.ellipse(a, (110 + dx // 2, 70 + dy // 2), (34, 11), math.degrees(math.atan2(dy, dx)), 0, 360, (60, 150, 70), -1, cv2.LINE_AA)
    return a
ST_CARROT = make_carrot_art()

def salt_pile(c, cx, base, rows, n_show, s=30):
    """stack of small salt cubes, drawn row by row (front view)."""
    k = 0
    for r in range(rows):
        cnt = rows - r
        for j in range(cnt):
            if k >= n_show: return
            x = cx + (j - (cnt - 1) / 2) * s * 1.02; y = base - r * s * 0.92 - s / 2
            x0, y0 = int(x - s / 2), int(y - s / 2)
            cv2.rectangle(c, (x0, y0), (x0 + s, y0 + s), (250, 250, 252), -1, cv2.LINE_AA)
            cv2.rectangle(c, (x0 + s - 8, y0 + 2), (x0 + s, y0 + s), (200, 204, 214), -1)
            cv2.rectangle(c, (x0, y0), (x0 + s, y0 + 6), (255, 255, 255), -1)
            cv2.rectangle(c, (x0, y0), (x0 + s, y0 + s), (150, 156, 176), 2, cv2.LINE_AA)
            k += 1

def sc_salt(ln, lt, dur):
    c = BACK.copy()
    paste(c, text_rgba("about as salty as", SCRIPT, 92, NAVY), CW / 2, 230)
    a, s, r = slam(lt, word_lt(ln, "Dead", 1.2) - 0.1, 0.25)
    paste(c, block_text("THE DEAD SEA", 98, (186, 220, 255), (40, 100, 200), NAVY), CW / 2, 390, a, s, r * 0.3)
    paste(c, stamp(ST_OCEAN, "OCEAN", "SEAWATER"), 250, 640, rot=4)
    paste(c, stamp(ST_LAKE, "LAKE HILLIER"), CW - 250, 640, rot=-3)
    base = 1150
    n1 = int(seq(lt, 0.3, 0.5) * 3); n2 = int(seq(lt, 0.5, max(0.6, dur - 1.0)) * 28)
    salt_pile(c, 250, base, 2, n1, 46)
    salt_pile(c, CW - 250, base, 7, n2, 46)
    c[base:base + 4, 90:CW - 90] = np.array([120, 110, 140], np.float32)
    hand(c, "salt", 200, base + 60, 56, 1.0, (90, 96, 140))
    hand(c, "salt!!", CW - 330, base + 60, 56, 1.0, HOT)
    return finish(c, False)

LOUPE_R = 300
def cells_view(lt, R):
    d = 2 * R; v = np.ones((d, d, 3), np.float32) * np.array([252, 222, 232], np.float32)
    rng = np.random.default_rng(5)
    for i in range(7):  # algae: oval orange-red cells with two flagella
        x = rng.uniform(0.15, 0.85) * d + 30 * math.sin(lt * 0.9 + i); y = rng.uniform(0.15, 0.85) * d + 24 * math.cos(lt * 0.7 + i * 2)
        ang = rng.uniform(0, 180) + 20 * lt; L_ = rng.uniform(46, 64)
        a = math.radians(ang)
        for side in (-1, 1):
            pts = []
            for u in np.linspace(0, 1, 14):
                bx = x + math.cos(a) * (L_ + 60 * u); by = y + math.sin(a) * (L_ + 60 * u)
                off = side * (14 + 26 * u) + 10 * math.sin(u * 6 + lt * 8 + i)
                pts.append((bx - math.sin(a) * off, by + math.cos(a) * off))
            cv2.polylines(v, [np.array(pts, np.int32)], False, (190, 90, 110), 3, cv2.LINE_AA)
        cv2.ellipse(v, (int(x), int(y)), (int(L_), int(L_ * 0.66)), ang, 0, 360, (226, 96, 56), -1, cv2.LINE_AA)
        cv2.ellipse(v, (int(x - 6), int(y - 8)), (int(L_ * 0.6), int(L_ * 0.36)), ang, 0, 360, (246, 150, 80), -1, cv2.LINE_AA)
        cv2.circle(v, (int(x + 8), int(y + 6)), int(L_ * 0.22), (178, 60, 50), -1, cv2.LINE_AA)
        cv2.ellipse(v, (int(x), int(y)), (int(L_), int(L_ * 0.66)), ang, 0, 360, (150, 40, 50), 3, cv2.LINE_AA)
    for i in range(26):  # microbes: small rods + squares
        x = rng.uniform(0.05, 0.95) * d + 14 * math.sin(lt * 1.6 + i); y = rng.uniform(0.05, 0.95) * d + 12 * math.cos(lt * 1.3 + i)
        ang = rng.uniform(0, 180) + 30 * lt * (1 if i % 2 else -1)
        if i % 3:
            cv2.ellipse(v, (int(x), int(y)), (18, 7), ang, 0, 360, (214, 40, 96), -1, cv2.LINE_AA)
        else:
            box = cv2.boxPoints(((x, y), (22, 22), ang)).astype(np.int32)
            cv2.fillPoly(v, [box], (200, 50, 120), cv2.LINE_AA)
    return v

def sc_microbes(ln, lt, dur):
    ph = aerial(CW - 2 * BORDER, CH - 2 * BORDER, LAKE_C[0], LAKE_C[1], 3.2 + 0.2 * lt / max(dur, 1))
    c = finish(card_front(ph))
    cx, cy, R = CW / 2, 520, LOUPE_R
    gr = seq(lt, 0.0, 0.35)
    Rr = int(R * (0.55 + 0.45 * eout(gr))) if gr < 1 else R
    v = cells_view(lt, Rr)
    yy, xx = np.mgrid[0:2 * Rr, 0:2 * Rr].astype(np.float32)
    dd = np.hypot(xx - Rr, yy - Rr)
    m = np.clip(Rr - 2 - dd, 0, 1)
    v *= (1 - 0.25 * (dd / Rr) ** 3)[..., None]
    rg = np.zeros((2 * Rr, 2 * Rr, 4), np.float32); rg[..., :3] = v / 255; rg[..., 3] = m
    # handle
    hx, hy = cx + Rr * 0.72, cy + Rr * 0.72
    cv2.line(c, (int(hx), int(hy)), (int(hx + 170), int(hy + 170)), (60, 36, 24), 52, cv2.LINE_AA)
    cv2.line(c, (int(hx), int(hy)), (int(hx + 170), int(hy + 170)), (120, 72, 40), 34, cv2.LINE_AA)
    cv2.circle(c, (int(cx + 10), int(cy + 14)), Rr + 34, (30, 20, 30), -1, cv2.LINE_AA)
    c[:] = c  # shadow ring
    paste(c, rg, cx, cy)
    cv2.circle(c, (int(cx), int(cy)), Rr + 14, (190, 150, 60), 26, cv2.LINE_AA)
    cv2.circle(c, (int(cx), int(cy)), Rr + 22, (240, 210, 120), 6, cv2.LINE_AA)
    cv2.circle(c, (int(cx), int(cy)), Rr + 2, (120, 84, 30), 5, cv2.LINE_AA)
    cv2.ellipse(c, (int(cx - Rr * 0.4), int(cy - Rr * 0.45)), (int(Rr * 0.28), int(Rr * 0.12)), -40, 0, 360, (255, 255, 255), -1, cv2.LINE_AA) if False else None
    paste(c, tag_rgba("ALGAE", (226, 96, 56), 50), cx - 220, cy - Rr - 40, *slam(lt, word_lt(ln, "algae", 0.8) - 0.1)[:2])
    paste(c, tag_rgba("MICROBES", HOT, 50), cx + 200, cy + Rr + 20, *slam(lt, word_lt(ln, "microbes", 1.3) - 0.1)[:2])
    tc = word_lt(ln, "carrots", dur * 0.75)
    a, s, r = slam(lt, word_lt(ln, "pigment", tc - 0.8) - 0.1)
    paste(c, stamp(ST_CARROT, "SAME PIGMENT", "AS CARROTS"), 210, 1040, a, s, 6 + r)
    a2, s2, r2 = slam(lt, tc - 0.15)
    paste(c, rubber(["BETA-CAROTENE"], 46), 600, 1110, a2 * 0.92, s2, -6 + r2)
    return c

def glass_layer(c, cx, base, level, wob):
    """airbrushed drinking glass with pink water; level 0..1."""
    hgt, tw, bw = 400, 300, 226
    top = base - hgt
    def xl(y): return cx - (bw / 2 + (tw - bw) / 2 * (base - y) / hgt)
    def xr(y): return cx + (bw / 2 + (tw - bw) / 2 * (base - y) / hgt)
    body = np.array([[xl(top), top], [xr(top), top], [xr(base), base], [xl(base), base]], np.float64)
    m = np.zeros(c.shape[:2], np.uint8); cv2.fillPoly(m, [np.round(body * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    mf = m.astype(np.float32)[..., None] / 255
    c[:] = c * (1 - mf * 0.18) + np.array([235, 245, 250], np.float32) * mf * 0.18
    ly = base - 22 - level * (hgt - 70)
    if level > 0:
        liq = np.zeros_like(m)
        pts = [(xl(ly) + 8, ly)] + [(x, ly + 6 * math.sin(x / 26 + wob)) for x in np.linspace(xl(ly) + 8, xr(ly) - 8, 30)] + [(xr(ly) - 8, ly), (xr(base - 22) - 8, base - 22), (xl(base - 22) + 8, base - 22)]
        cv2.fillPoly(liq, [np.round(np.array(pts) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        lf = liq.astype(np.float32)[..., None] / 255
        yy = np.arange(c.shape[0], dtype=np.float32)[:, None, None]
        q = np.clip((yy - ly) / max(1, base - ly), 0, 1)
        col = np.array([252, 150, 192], np.float32) * (1 - q) + np.array([226, 58, 132], np.float32) * q
        c[:] = c * (1 - lf * 0.92) + col * lf * 0.92
        cv2.ellipse(c, (int(cx), int(ly)), (int((xr(ly) - xl(ly)) / 2 - 8), 14), 0, 0, 360, (255, 196, 222), 4, cv2.LINE_AA)
    # rims, base, highlights
    for col_, th_ in (((40, 50, 90), 9), ((250, 252, 255), 4)):
        cv2.line(c, (int(xl(top)), int(top)), (int(xl(base)), int(base)), col_, th_, cv2.LINE_AA)
        cv2.line(c, (int(xr(top)), int(top)), (int(xr(base)), int(base)), col_, th_, cv2.LINE_AA)
        cv2.ellipse(c, (int(cx), int(top)), (int(tw / 2), 22), 0, 0, 360, col_, th_, cv2.LINE_AA)
        cv2.ellipse(c, (int(cx), int(base - 10)), (int(bw / 2), 16), 0, 0, 180, col_, th_, cv2.LINE_AA)
    cv2.line(c, (int(xl(top)), int(top)), (int(xl(base)), int(base)), (250, 252, 255), 4, cv2.LINE_AA)
    cv2.line(c, (int(xr(top)), int(top)), (int(xr(base)), int(base)), (210, 230, 240), 4, cv2.LINE_AA)
    cv2.ellipse(c, (int(cx), int(base - 10)), (int(bw / 2), 16), 0, 0, 360, (240, 248, 252), 10, cv2.LINE_AA)
    hl = np.zeros(c.shape[:2], np.float32)
    cv2.line(hl, (int(xl(top) + 40), int(top + 40)), (int(xl(base) + 34), int(base - 40)), 1.0, 18, cv2.LINE_AA)
    hl = cv2.GaussianBlur(hl, (0, 0), 5)[..., None]
    c[:] = c * (1 - hl * 0.6) + 255 * hl * 0.6

def sc_glass(ln, lt, dur):
    ph = SHORE.copy()
    ts = word_lt(ln, "Scoop", dur * 0.35)
    rise = eout(seq(lt, ts - 0.1, 0.7))
    base = 860 + 900 * (1 - rise)
    if lt > ts - 0.1:
        glass_layer(ph, (CW - 2 * BORDER) / 2, base, 0.78, lt * 3)
        if rise < 1 or lt < ts + 1.4:  # drips
            for k in range(4):
                u = ((lt - ts) * 1.4 + k * 0.25) % 1
                x = (CW - 2 * BORDER) / 2 - 120 + k * 80; y = base + 10 + u * 160
                cv2.circle(ph, (int(x), int(y)), 9, (244, 110, 164), -1, cv2.LINE_AA)
    c = finish(card_front(ph))
    a0 = 1 - seq(lt, ts - 0.4, 0.18)
    paste(c, text_rgba("The strangest part?", SCRIPT, 100, WHITE, 7, NAVY, (4, 7, (10, 20, 50, 170))), CW / 2, 160, max(a0, 0))
    if lt > ts - 0.2:
        paste(c, text_rgba("Scoop it up...", SCRIPT, 100, WHITE, 7, NAVY, (4, 7, (10, 20, 50, 170))), CW / 2, 160, seq(lt, ts - 0.2, 0.18))
    tp = word_lt(ln, "pink", dur * 0.8)
    a, s, r = slam(lt, word_lt(ln, "still", tp - 0.2) - 0.05)
    paste(c, block_text("STILL PINK!", 128), CW / 2, 335, a, s, -4 + r * 0.5)
    return c

def knob_rgba(R=86):
    key = ("knob", R)
    if key in _TC: return _TC[key]
    d = 2 * R + 40; im = Image.new("RGBA", (d, d), (0, 0, 0, 0)); dr = ImageDraw.Draw(im)
    cx = cy = d / 2
    dr.ellipse((cx - R + 6, cy - R + 10, cx + R + 6, cy + R + 10), fill=(10, 20, 40, 90))
    dr.ellipse((cx - R, cy - R, cx + R, cy + R), fill=CREAM + (255,), outline=NAVY + (255,), width=7)
    dr.ellipse((cx - R + 15, cy - R + 15, cx + R - 15, cy + R - 15), outline=NAVY + (255,), width=3)
    r = to_rgba(im)
    art = ST_LAKE[60:180, 60:180]
    yy, xx = np.mgrid[0:120, 0:120]
    mm = (np.hypot(xx - 60, yy - 60) < R - 24).astype(np.float32)
    o = int(cy - 60)
    r[o:o + 120, o:o + 120, :3] = r[o:o + 120, o:o + 120, :3] * (1 - mm[..., None]) + art / 255 * mm[..., None]
    _TC[key] = r; return r

def sc_end(ln, lt, dur):
    c = BACK.copy()
    ca = ln["scene"].get("click_at", 0.45)
    hand(c, "Sounds fake?", 110, 280, 120, seq(lt, 0.0, 0.4))
    tx0, tx1, ty = 160, CW - 160, 560
    u = eout(seq(lt, ca - 0.1, 0.3))
    kx = tx0 + 20 + (tx1 - tx0 - 40) * u
    trk = np.zeros(c.shape[:2], np.uint8)
    cv2.rectangle(trk, (tx0, ty - 70), (tx1, ty + 70), 255, -1)
    c[ty - 70:ty + 70, tx0 - 70:tx1 + 70] = c[ty - 70:ty + 70, tx0 - 70:tx1 + 70]
    pil = Image.new("RGBA", (CW, CH), (0, 0, 0, 0)); d = ImageDraw.Draw(pil)
    d.rounded_rectangle((tx0 - 80, ty - 80, tx1 + 80, ty + 80), radius=80, fill=(236, 226, 206, 255), outline=NAVY + (255,), width=6)
    if u > 0:
        d.rounded_rectangle((tx0 - 70, ty - 70, kx + 70, ty + 70), radius=70, fill=PINK + (255,))
    for x in range(tx0 - 60, tx1 + 70, 28):
        d.ellipse((x - 5, ty - 92, x + 5, ty - 82), fill=CREAM + (255,)) if False else None
    if u < 0.5: d.text(((tx0 + tx1) / 2 + 70, ty + 4), "FAKE", font=F(BOWL, 84), fill=RED + (int(255 * (1 - 2 * u)),), anchor="mm")
    else: d.text(((tx0 + tx1) / 2 - 70, ty + 4), "TRUE", font=F(BOWL, 84), fill=WHITE + (int(255 * (2 * u - 1)),), anchor="mm")
    paste(c, to_rgba(pil), CW / 2, CH / 2)
    paste(c, knob_rgba(), kx, ty, 1.0, 1.0, -200 * u)
    a, s, r = slam(lt, ca + 0.15)
    paste(c, block_text("IT'S TRUE.", 150), CW / 2, 820, a, s, -3 + r * 0.4)
    hand(c, "Follow for more", 180, 1040, 84, seq(lt, ca + 0.5, 0.5), HOT)
    a, s, r = slam(lt, ca + 0.2)
    paste(c, postmark(("SOUNDS", "FAKE?", "TRUE!"), 120, RED, waves=False), CW - 200, 1130, a * 0.9, s, -12 + r)
    return finish(c, False)

SCENES = {"hook": sc_hook, "tease": sc_tease, "map": sc_map, "aerial": sc_aerial, "salt": sc_salt,
          "microbes": sc_microbes, "glass": sc_glass, "end": sc_end}

# ---------------- narration + music ----------------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32); tt = np.arange(n) / SR
BPM = 100; BEAT = 60 / BPM
def ks(f, dur=1.2, bright=0.5, seed=0):
    N = int(SR / f); rng = np.random.default_rng(seed)
    buf = rng.uniform(-1, 1, N).astype(np.float32); out = np.zeros(int(dur * SR), np.float32)
    for i in range(len(out)):
        out[i] = buf[i % N]
        buf[i % N] = 0.996 * (bright * buf[i % N] + (1 - bright) * buf[(i + 1) % N]) if True else 0
    return out
_KC = {}
def pluck(f, dur=1.0):
    k = round(f, 1)
    if k not in _KC:
        N = int(SR / f); rng = np.random.default_rng(int(f)); n_ = int(dur * SR)
        buf = rng.uniform(-1, 1, N).astype(np.float32)
        reps = n_ // N + 1; out = np.zeros(reps * N, np.float32)
        for r in range(reps):
            out[r * N:(r + 1) * N] = buf
            buf = 0.994 * 0.5 * (buf + np.roll(buf, -1))
        _KC[k] = out[:n_] * np.clip(np.arange(n_) / 60, 0, 1)
    return _KC[k]
def hz(m): return 440 * 2 ** ((m - 69) / 12)
CH_ = [[62, 66, 69, 74], [59, 62, 66, 71], [55, 62, 67, 71], [57, 61, 64, 69]]   # D Bm G A
BASS = [38, 35, 31, 33]
pattern = [(0, 1, 0.12), (1, 1, 0.07), (1.5, -1, 0.06), (2.5, -1, 0.06), (3, 1, 0.08), (3.5, -1, 0.06)]
bar = 0
while bar * 4 * BEAT < total + 1:
    ch = CH_[bar % 4]; t0 = bar * 4 * BEAT
    for (b, dirn, g) in pattern:
        notes = ch if dirn > 0 else ch[::-1]
        for j, m in enumerate(notes):
            place(music, t0 + b * BEAT + j * 0.014, pluck(hz(m), 0.9), g)
    for b in (0, 2):
        x = np.arange(int(0.5 * SR)) / SR
        place(music, t0 + b * BEAT, (np.sin(2 * np.pi * hz(BASS[bar % 4]) * x) * np.exp(-x * 5)).astype(np.float32), 0.22)
    for b in np.arange(0, 4, 0.5):
        x = np.arange(int(0.06 * SR)) / SR
        sh = np.random.default_rng(int(t0 * 10 + b * 7)).normal(0, 1, len(x)) * np.exp(-x * 60)
        place(music, t0 + b * BEAT, np.convolve(sh, [1, -1], "same").astype(np.float32), 0.05 if b % 1 else 0.03)
    bar += 1
def thud(at, g=0.3):
    x = np.arange(int(0.25 * SR)) / SR
    s = np.sin(2 * np.pi * (70 + 80 * np.exp(-x * 30)) * x) * np.exp(-x * 18)
    s += np.random.default_rng(int(at * 100)).normal(0, 1, len(x)) * np.exp(-x * 90) * 0.5
    place(music, at, s.astype(np.float32), g)
def slap(at, g=0.18):
    x = np.arange(int(0.12 * SR)) / SR
    s = np.random.default_rng(int(at * 77)).normal(0, 1, len(x)) * np.exp(-x * 45)
    s = np.convolve(s, np.ones(4) / 4, "same")
    place(music, at, s.astype(np.float32), g)
hook_hit(music, 0.32)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]; ty = ln["scene"]["type"]
    if i > 0:
        whoosh(music, s0 - 0.02, 0.12, 0.35); slap(s0 + 0.2)
    rel = []
    if ty == "tease": rel = [0.05, word_lt(ln, "strangest", 1.5)]
    if ty == "map": rel = [word_lt(ln, "Middle", 1.4) + 0.3]
    if ty == "aerial": rel = [max(0.25, word_lt(ln, "beside", 1) - 0.6), word_lt(ln, "blue", 2) - 0.15]
    if ty == "salt": rel = [word_lt(ln, "Dead", 1.2) - 0.1]
    if ty == "microbes": rel = [word_lt(ln, "algae", .8) - .1, word_lt(ln, "microbes", 1.3) - .1, word_lt(ln, "pigment", 2.5) - 0.1, word_lt(ln, "carrots", 3) - 0.15]
    if ty == "glass": rel = [word_lt(ln, "still", 3) - 0.05]
    if ty == "end":
        ca = ln["scene"].get("click_at", 0.45); rel = [ca + 0.15, ca + 0.2]
        for j, m in enumerate((74, 78, 81, 86)): place(music, s0 + ca + 0.1 + j * 0.07, pluck(hz(m), 1.0), 0.2)
    for r in rel: thud(s0 + r + 0.05)
write_audio(voice, music, work + "_audio.wav", music_gain=0.5, duck=0.45)

# ---------------- compositing ----------------
def make_bg():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    v = np.clip(np.hypot((xx - 540) / 900, (yy - 820) / 1300), 0, 1)
    bg = np.array([30, 96, 112], np.float32) * (1 - v[..., None]) + np.array([10, 38, 52], np.float32) * v[..., None]
    lin = linen(H, W, 9)
    return bg * (1 + 0.07 * lin[..., None])
BG = make_bg()

_ca = np.zeros((CH, CW), np.float32); cv2.rectangle(_ca, (0, 0), (CW - 1, CH - 1), 1, -1)
_cm = np.zeros((CH, CW), np.uint8); cv2.rectangle(_cm, (14, 14), (CW - 15, CH - 15), 255, -1)
CARD_A = cv2.GaussianBlur(np.pad(np.ones((CH - 28, CW - 28), np.float32), 14), (0, 0), 0.8)
_r = 16
for (cx_, cy_) in ((_r, _r), (CW - _r - 1, _r), (_r, CH - _r - 1), (CW - _r - 1, CH - _r - 1)):
    pass
def round_alpha():
    a = np.zeros((CH, CW), np.uint8)
    cv2.rectangle(a, (_r, 0), (CW - _r - 1, CH - 1), 255, -1); cv2.rectangle(a, (0, _r), (CW - 1, CH - _r - 1), 255, -1)
    for (x, y) in ((_r, _r), (CW - _r - 1, _r), (_r, CH - _r - 1), (CW - _r - 1, CH - _r - 1)):
        cv2.circle(a, (x, y), _r, 255, -1, cv2.LINE_AA)
    return a.astype(np.float32) / 255
CARD_A = round_alpha()

def put_card(img, content, ang, dx, dy, shadow=True):
    M = cv2.getRotationMatrix2D((CW / 2, CH / 2), ang, 1.0)
    M[0, 2] += CX + dx - CW / 2; M[1, 2] += CY + dy - CH / 2
    a = cv2.warpAffine(CARD_A, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
    if shadow:
        sm = cv2.resize(a, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        sm = cv2.GaussianBlur(sm, (0, 0), 6)
        sh = cv2.resize(sm, (W, H))
        sh = np.roll(np.roll(sh, 26, 0), 12, 1)
        img *= (1 - 0.55 * sh[..., None])
    col = cv2.warpAffine(content, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    img[:] = img * (1 - a[..., None]) + col * a[..., None]

ANG = {"hook": -1.2, "tease": 1.4, "map": -1.6, "aerial": 1.0, "salt": -1.3, "microbes": 1.5, "glass": -1.0, "end": 1.2}
def scene_content(t, i):
    ln = spec["lines"][i]
    lt = max(0.0, t - ln["_s"]) if i else t; dur = ln["_se"] - ln["_s"]
    return SCENES[ln["scene"]["type"]](ln, lt, dur)

DEAL = 0.4
groups = caption_groups(words, 3)
CAP_Y = 1626
def make_label():
    w, h = 1000, 168
    im = Image.new("RGBA", (w + 40, h + 40), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle((26, 30, w + 26, h + 30), radius=22, fill=(0, 10, 20, 120))
    d.rounded_rectangle((20, 20, w + 20, h + 20), radius=22, fill=(255, 255, 255, 255))
    r = to_rgba(im)
    # airmail chevron border
    yy, xx = np.mgrid[0:h + 40, 0:w + 40].astype(np.float32)
    inner = np.zeros((h + 40, w + 40), np.uint8); cv2.rectangle(inner, (36, 36), (w + 4, h + 4), 1, -1)
    band = (r[..., 3] > 0.99) & (inner == 0)
    ph = ((xx + yy) // 22) % 4
    colr = np.where((ph == 0)[..., None], np.array(RED, np.float32) / 255, np.where((ph == 2)[..., None], np.array(BLUE, np.float32) / 255, np.array([1, 1, 1], np.float32)))
    r[band, :3] = colr[band]
    return r
LABEL = make_label()

def caption(img, t):
    paste(img, LABEL, W / 2, CAP_Y)
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 66; gap = 26
    while sum(F(BOWL, size).getlength(w) for w in ws) + gap * (len(ws) - 1) > 860 and size > 40: size -= 4
    f = F(BOWL, size); wl = [f.getlength(w) for w in ws]
    x = (W - sum(wl) - gap * (len(ws) - 1)) / 2
    pil = Image.new("RGBA", (W, 200), (0, 0, 0, 0)); d = ImageDraw.Draw(pil)
    for i, w, ww in zip(g, ws, wl):
        act = words[i][1] <= t < words[i][2]
        if act:
            d.rounded_rectangle((x - 14, 100 - size * 0.62, x + ww + 14, 100 + size * 0.62), radius=int(size * 0.4), fill=PINK + (255,))
        d.text((x, 100), w, font=f, fill=(WHITE if act else NAVY) + (255,), anchor="lm")
        x += ww + gap
    paste(img, to_rgba(pil), W / 2, CAP_Y + 2)

def progress(img, t):
    y = 1852; x0, x1 = 60, W - 60; pw = (x1 - x0) * t / total
    img[y - 6:y + 6, x0:x1] = img[y - 6:y + 6, x0:x1] * 0.4 + np.array([250, 245, 230], np.float32) * 0.15
    if pw > 2:
        xs = np.arange(x0, int(x0 + pw)); yy = np.arange(y - 6, y + 6)
        ph = ((xs[None, :] - yy[:, None] * 1 + int(t * 60)) // 18) % 3
        cols = np.array([RED, WHITE, BLUE], np.float32)[ph]
        img[y - 6:y + 6, x0:int(x0 + pw)] = cols

def frame(t, fi):
    lines = spec["lines"]; ln = active_line(spec, t) or lines[0]; i = lines.index(ln)
    img = BG.copy()
    ty = ln["scene"]["type"]
    ph = (t - (ln["_s"] - 0.12)) / DEAL if i > 0 else 1.0
    if i > 0 and ph < 1:
        pty = lines[i - 1]["scene"]["type"]
        put_card(img, scene_content(ln["_s"] - 0.12, i - 1), ANG[pty], 0, 0)
        e = eout(ph)
        put_card(img, scene_content(t, i), ANG[ty] + 9 * (1 - e), 1150 * (1 - e), -60 * (1 - e))
    else:
        if i > 0:  # corner of the previous card peeking under the pile
            pass
        put_card(img, scene_content(t, i), ANG[ty], 0, 0)
    if t > total - 0.45:
        a = ease((t - (total - 0.45)) / 0.45)
        hk = BG.copy(); put_card(hk, scene_content(0.0, 0), ANG["hook"], 0, 0)
        img = img * (1 - a) + hk * a
    caption(img, t)
    progress(img, t)
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
