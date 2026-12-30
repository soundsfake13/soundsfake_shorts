"""Day 112 — NURSERY-MOBILE style (koalas sleep up to 22 hours a day).
A bedtime nursery seen from the cot, unlike day 59's moonlit woodcut, day 88's snow globe and day 105's moon roost:
- dusk-indigo -> plum ceiling gradient with a warm night-light glow, faint polka-dot wallpaper and scattered
  GLOW-IN-THE-DARK star stickers (pale lime with a soft halo, a few twinkling);
- a curved pale-wood CRIB-MOBILE dowel across the top; every scene element HANGS from it on thin strings and
  swings like a pendulum (small, phase-shifted angles; cards, text and icons rotate with their string);
- flat pastel cut-outs with a plush look (each shape = darker base + lighter body offset up-left), butter yellow,
  rose pink, mint, lavender, sage;
- an original plush koala (big round ears with pink felt, bean nose, closed sleepy eyes, blush, breathing belly)
  with drifting 'z' letters; a 24-hour MOON CLOCK whose hand sweeps and fills a lavender sleep arc to 22 h;
  eucalyptus leaves dropping into a hanging bowl; swinging tags TOUGH / LOW ENERGY / TOXIC; a charging
  'energy saver' battery; a Y-shaped tree fork under a big soft moon;
- type: Fredoka (rounded, bold) for titles + captions, Quicksand Bold for small labels;
- cuts: the old scene is PULLED UP behind the dowel on its strings while the next one drops down and bounces;
- captions: cream pill with indigo words, active word on a rose chip; progress = thin cream thread with a crescent;
- ending: a hanging cloud sign with a FAKE -> TRUE toggle whose knob is a little moon; the track fills mint and the
  star stickers flare; dissolves back into the hook frame.
Music: original F-major music-box lullaby in 3/4 (inharmonic bell tines, soft pad), chimes on cuts, soft hook thump.
Usage: python3 engine/styles/day112_nurserymobile.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

INK = (34, 30, 74); CREAM = (252, 243, 224); BUTTER = (255, 214, 120); BUTTER_D = (226, 172, 80)
ROSE = (240, 150, 178); ROSE_D = (204, 106, 140); MINT = (150, 222, 196); MINT_D = (98, 180, 156)
LAV = (178, 160, 236); LAV_D = (132, 112, 200); SAGE = (156, 196, 164); SAGE_D = (104, 150, 120)
WOOD = (226, 186, 138); WOOD_D = (176, 132, 92); GLOW = (222, 255, 196)
KO = (176, 176, 200); KO_D = (128, 126, 156); KO_L = (226, 224, 238); NOSE = (52, 46, 70)
CAP_Y = 1620; BAR_Y = 150

# ---------------- layers (premultiplied rgb + alpha) ----------------
class Layer:
    def __init__(self, rgb=None, a=None):
        self.rgb = np.zeros((H, W, 3), np.float32) if rgb is None else rgb
        self.a = np.zeros((H, W), np.float32) if a is None else a

def stamp(L, m, x0, y0, col, a=1.0):
    if a <= 0.003: return
    x0 = int(round(x0)); y0 = int(round(y0)); h, w = m.shape
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    mm = m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] * a
    reg = L.rgb[Y0:Y1, X0:X1]
    reg[:] = reg * (1 - mm[..., None]) + np.array(col, np.float32) * mm[..., None]
    ra = L.a[Y0:Y1, X0:X1]; ra[:] = ra * (1 - mm) + mm

# ---------------- fonts / text ----------------
_FC = {}
def font(k, s):
    s = int(s); key = (k, s)
    if key not in _FC:
        if k == "fr":
            f = ImageFont.truetype(os.path.join(FONTS, "Fredoka.ttf"), s); f.set_variation_by_axes([650, 100])
        else:
            f = ImageFont.truetype(os.path.join(FONTS, "Quicksand.ttf"), s); f.set_variation_by_axes([700])
        _FC[key] = f
    return _FC[key]
_TX = {}
def tmask(s, k, size, anchor="mm"):
    key = (s, k, int(size), anchor)
    if key not in _TX:
        f = font(k, size); l, t_, r, b = f.getbbox(s, anchor=anchor)
        im = Image.new("L", (r - l + 8, b - t_ + 8), 0)
        ImageDraw.Draw(im).text((-l + 4, -t_ + 4), s, font=f, fill=255, anchor=anchor)
        _TX[key] = (np.asarray(im, np.float32) / 255, l - 4, t_ - 4)
    return _TX[key]
def fit(s, k, size, maxw):
    while maxw and font(k, size).getlength(s) > maxw and size > 20: size -= 2
    return size
def text(L, s, k, size, x, y, col, a=1.0, anchor="mm", maxw=None, rot=0.0, glow=0.0, shadow=True):
    size = fit(s, k, size, maxw); m, ox, oy = tmask(s, k, size, anchor)
    if abs(rot) > 0.002:
        h, w = m.shape; cx, cy = -ox, -oy        # anchor point inside mask
        D = int(math.hypot(w, h)) + 8
        M = cv2.getRotationMatrix2D((cx, cy), -math.degrees(rot), 1.0)
        M[0, 2] += D / 2 - cx; M[1, 2] += D / 2 - cy
        m = cv2.warpAffine(m, M, (D, D), flags=cv2.INTER_LINEAR); ox, oy = -D / 2, -D / 2
    if glow > 0:
        key = ("g", s, k, size, round(rot, 3))
        if key not in _TX:
            p = 30; g = np.zeros((m.shape[0] + 2 * p, m.shape[1] + 2 * p), np.float32); g[p:-p, p:-p] = m
            _TX[key] = cv2.GaussianBlur(g, (0, 0), 14)
        stamp(L, np.clip(_TX[key] * 1.6, 0, 1), x + ox - 30, y + oy - 30, BUTTER, a * glow)
    if shadow: stamp(L, m, x + ox + 5, y + oy + 7, (18, 14, 44), a * 0.45)
    stamp(L, m, x + ox, y + oy, col, a)
    return font(k, size).getlength(s)

def seq(lt, a, d): return float(np.clip((lt - a) / max(d, 1e-6), 0, 1))
def title(L, s, size, y, lt, at, col, x=540, maxw=960, glow=0.0):
    u = 1.0 if at < 0 else seq(lt, at, 0.35)
    if u <= 0: return
    yy = y - (1 - back(u, 2.2)) * 60
    text(L, s, "fr", size * (0.7 + 0.3 * back(u)), x, yy, col, a=min(1, u * 1.6), maxw=maxw, glow=glow)

# ---------------- shapes ----------------
def _bbox(P, pad):
    x0 = int(max(0, P[:, 0].min() - pad)); y0 = int(max(0, P[:, 1].min() - pad))
    x1 = int(min(W, P[:, 0].max() + pad + 1)); y1 = int(min(H, P[:, 1].max() + pad + 1))
    return x0, y0, x1, y1
def poly(L, pts, col, a=1.0):
    P = np.asarray(pts, np.float32); x0, y0, x1, y1 = _bbox(P, 2)
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], 255, cv2.LINE_AA, 2)
    stamp(L, m.astype(np.float32) / 255, x0, y0, col, a)
def line(L, pts, col, w, a=1.0):
    P = np.asarray(pts, np.float32); x0, y0, x1, y1 = _bbox(P, w + 2)
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.polylines(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], False, 255, max(1, int(round(w))), cv2.LINE_AA, 2)
    stamp(L, m.astype(np.float32) / 255, x0, y0, col, a)
def ell_pts(x, y, rx, ry, rot=0.0, n=None):
    n = n or max(28, int((rx + ry) * 0.9))
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    px, py = rx * np.cos(th), ry * np.sin(th); c, s = math.cos(rot), math.sin(rot)
    return np.stack([x + px * c - py * s, y + px * s + py * c], 1)
def ell(L, x, y, rx, ry, col, a=1.0, rot=0.0): poly(L, ell_pts(x, y, rx, ry, rot), col, a)
def circle(L, x, y, r, col, a=1.0): ell(L, x, y, r, r, col, a)
def plush(L, x, y, rx, ry, col, dcol, a=1.0, rot=0.0):
    """soft-toy shape: darker base, lighter body nudged up-left"""
    ell(L, x, y, rx, ry, dcol, a, rot)
    ell(L, x - rx * 0.06, y - ry * 0.08, rx * 0.93, ry * 0.9, col, a, rot)
def arc(L, x, y, r, a0, a1, col, w, a=1.0):
    th = np.linspace(a0, a1, max(8, int(r * abs(a1 - a0) / 5)))
    line(L, np.stack([x + r * np.cos(th), y + r * np.sin(th)], 1), col, w, a)
def star_pts(x, y, r, rot=0.0, inner=0.48):
    th = np.arange(10) * np.pi / 5 - np.pi / 2 + rot
    rr = np.where(np.arange(10) % 2 == 0, r, r * inner)
    return np.stack([x + rr * np.cos(th), y + rr * np.sin(th)], 1)
def rrect_pts(cx, cy, w, h, r, rot=0.0, ox=0.0, oy=0.0):
    """rounded rect centred at (cx,cy) rotated by rot around (cx+ox, cy+oy)"""
    pts = []
    for (qx, qy, a0) in ((w / 2 - r, -h / 2 + r, -np.pi / 2), (w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, np.pi / 2), (-w / 2 + r, -h / 2 + r, np.pi)):
        for th in np.linspace(a0, a0 + np.pi / 2, 8): pts.append((qx + r * math.cos(th), qy + r * math.sin(th)))
    P = np.array(pts); c, s = math.cos(rot), math.sin(rot)
    P = P - [ox, oy]; P = np.stack([P[:, 0] * c - P[:, 1] * s, P[:, 0] * s + P[:, 1] * c], 1) + [ox, oy]
    return P + [cx, cy]
def rot_pts(P, cx, cy, rot):
    P = np.asarray(P, np.float32) - [cx, cy]; c, s = math.cos(rot), math.sin(rot)
    return np.stack([P[:, 0] * c - P[:, 1] * s, P[:, 0] * s + P[:, 1] * c], 1) + [cx, cy]
def crescent(L, x, y, r, col, bgcol, a=1.0, rot=-0.5):
    circle(L, x, y, r, col, a)
    circle(L, x + r * 0.45 * math.cos(rot), y + r * 0.45 * math.sin(rot), r * 0.82, bgcol, a)

# ---------------- strings / swing ----------------
STR = []
def swing(t, ph, A=0.05, w=1.7): return A * math.sin(w * t + ph)
def hang(px, length, th):
    """pivot on the dowel at x=px; returns the hanging point (end of string) and records the string."""
    hx, hy = px + length * math.sin(th), BAR_Y + length * math.cos(th)
    STR.append((px, hx, hy)); return hx, hy
def drop(lt, at, d=0.55):
    """string length factor for an element dropping in on its string (1 = rest)"""
    if at < 0: return 1.0
    u = seq(lt, at, d); return back(u, 2.4) if u > 0 else None

# ---------------- background ----------------
def make_bg():
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    c0, c1, c2 = np.array((22, 22, 60), np.float32), np.array((50, 40, 100), np.float32), np.array((92, 64, 124), np.float32)
    g = np.where(y < 0.55, c0 + (c1 - c0) * (y / 0.55), c1 + (c2 - c1) * ((y - 0.55) / 0.45))
    img = np.repeat(np.repeat(g, W, 1), 1, 0).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    glow = np.exp(-(((xx - 540) / 620) ** 2 + ((yy - 1050) / 760) ** 2))[..., None]
    img = img + glow * np.array((60, 44, 70), np.float32) * 0.55
    L = Layer(img, np.ones((H, W), np.float32))
    for j in range(0, H, 120):                       # faint polka wallpaper
        for i in range(0, W + 120, 120):
            circle(L, i + (60 if (j // 120) % 2 else 0), j + 40, 9, (255, 255, 255), 0.035)
    rng = np.random.default_rng(112); st = []
    while len(st) < 34:
        x, yv = rng.uniform(30, 1050), rng.uniform(190, 1880)
        if 1500 < yv < 1760: continue
        if any((x - a) ** 2 + (yv - b) ** 2 < 120 ** 2 for a, b, _, _ in st): continue
        st.append((x, yv, rng.uniform(9, 24), rng.uniform(0, 1.2)))
    halo = Layer()
    for x, yv, r, ro in st: poly(halo, star_pts(x, yv, r * 1.8, ro), GLOW, 1.0)
    hb = cv2.GaussianBlur(halo.a, (0, 0), 14)
    L.rgb[:] = L.rgb + hb[..., None] * np.array(GLOW, np.float32) * 0.22
    for x, yv, r, ro in st: poly(L, star_pts(x, yv, r, ro), GLOW, 0.5)
    return L.rgb, st
BG, STARS = make_bg()

def dowel(L, t):
    line(L, [(540, 0), (540, 104)], (240, 230, 220), 3, 0.8)
    circle(L, 540, 112, 14, WOOD_D); circle(L, 540, 112, 8, (60, 46, 90))
    xs = np.linspace(80, 1000, 60); ys = BAR_Y + 26 * ((xs - 540) / 460) ** 2 - 12
    line(L, np.stack([xs, ys + 4], 1), (20, 16, 44), 20, 0.35)
    line(L, np.stack([xs, ys], 1), WOOD_D, 20)
    line(L, np.stack([xs, ys - 4], 1), WOOD, 10)
    for xe in (80, 1000):
        ye = BAR_Y + 26 * ((xe - 540) / 460) ** 2 - 12
        circle(L, xe, ye, 17, WOOD_D); circle(L, xe - 3, ye - 3, 12, BUTTER)
def bar_y(x): return BAR_Y + 26 * ((np.clip(x, 80, 1000) - 540) / 460) ** 2 - 12

# ---------------- props ----------------
def koala(L, x, y, s, t, branch=True, eyes_open=0.0):
    br = 1 + 0.025 * math.sin(t * 2.2)
    # ears
    for sx in (-1, 1):
        plush(L, x + sx * 118 * s, y - 120 * s, 70 * s, 66 * s, KO, KO_D)
        ell(L, x + sx * 114 * s, y - 116 * s, 40 * s, 38 * s, ROSE, 0.85)
        ell(L, x + sx * 116 * s, y - 112 * s, 26 * s, 24 * s, KO_L, 0.55)
    # body
    plush(L, x, y + 140 * s, 132 * s, 104 * s * br, KO, KO_D)
    ell(L, x, y + 160 * s, 82 * s, 72 * s * br, KO_L, 0.9)
    if branch:
        P = np.array([(-300, 196), (300, 182), (300, 226), (-300, 240)], np.float32) * s + [x, y]
        poly(L, P + [0, 8 * s], (30, 22, 52), 0.35)
        poly(L, P, WOOD_D)
        poly(L, np.array([(-300, 196), (300, 182), (300, 198), (-300, 210)], np.float32) * s + [x, y], WOOD)
        ell(L, x + 230 * s, y + 166 * s, 30 * s, 16 * s, SAGE_D, rot=-0.5)
        ell(L, x + 262 * s, y + 160 * s, 34 * s, 14 * s, SAGE, rot=-0.2)
    # arms over the branch
    for sx in (-1, 1):
        plush(L, x + sx * 92 * s, y + 200 * s, 46 * s, 34 * s, KO, KO_D, rot=sx * 0.3)
        for k in (-1, 0, 1): circle(L, x + sx * 92 * s + k * 16 * s, y + 224 * s, 7 * s, KO_D)
    # head
    plush(L, x, y - 20 * s, 150 * s, 122 * s, KO, KO_D)
    ell(L, x, y + 10 * s, 96 * s, 70 * s, KO_L, 0.35)
    for sx in (-1, 1):
        ell(L, x + sx * 92 * s, y + 18 * s, 22 * s, 13 * s, ROSE, 0.7)
        ex = x + sx * 60 * s; ey = y - 26 * s
        if eyes_open > 0.5: circle(L, ex, ey, 11 * s, NOSE)
        else: arc(L, ex, ey - 6 * s, 20 * s, 0.35, np.pi - 0.35, NOSE, 6 * s)
    ell(L, x, y + 8 * s, 34 * s, 46 * s, NOSE)
    ell(L, x - 10 * s, y - 14 * s, 9 * s, 13 * s, (110, 104, 140), 0.8)
    arc(L, x, y + 52 * s, 14 * s, 0.4, np.pi - 0.4, NOSE, 4 * s)

def zzz(L, x, y, t, s=1.0, a=1.0):
    for k in range(3):
        ph = (t * 0.55 + k / 3) % 1.0
        al = math.sin(np.pi * ph) * a
        text(L, "z", "fr", (40 + 34 * ph) * s, x + 40 * ph * s + 18 * math.sin(t * 2 + k), y - 200 * ph * s, CREAM,
             a=al, rot=-0.25 + 0.2 * math.sin(t + k), shadow=False)

def leaf(L, x, y, s, rot, col=SAGE, dcol=SAGE_D, a=1.0):
    u = np.linspace(0, 1, 18)
    top = np.stack([u * 150 - 75, -np.sin(np.pi * u ** 0.8) * 26], 1)
    bot = np.stack([u[::-1] * 150 - 75, np.sin(np.pi * u[::-1] ** 0.8) * 22], 1)
    P = np.concatenate([top, bot]) * s
    poly(L, rot_pts(P + [x, y + 4 * s], x, y + 4 * s, rot), dcol, a)
    poly(L, rot_pts(P + [x, y], x, y, rot), col, a)
    line(L, rot_pts(np.array([(-70, 0), (72, -2)]) * s + [x, y], x, y, rot), dcol, max(2, 4 * s), a)

def tag(L, px, length, th, w, h, col, dcol, label, size=64, icon=None):
    """swinging card hanging from the dowel at px"""
    hx, hy = hang(px, length, th)
    cy = hy + h / 2
    P = rrect_pts(hx, cy, w, h, 34, th, 0, -h / 2)
    poly(L, P + [8, 12], (18, 14, 44), 0.35)
    poly(L, rrect_pts(hx, cy, w, h, 34, th, 0, -h / 2), dcol)
    poly(L, rrect_pts(hx - 4, cy - 6, w - 10, h - 14, 30, th, 4, -h / 2 + 6), col)
    circle(L, hx, hy + 22, 11, INK, 0.7)
    c, s = math.cos(th), math.sin(th)
    def at(dx, dy): return hx + dx * c - (dy) * s, hy + dx * s + dy * c
    if icon:
        ix, iy = at(0, h * 0.42); icon(L, ix, iy, th)
        tx, ty = at(0, h * 0.78)
    else:
        tx, ty = at(0, h * 0.55)
    text(L, label, "fr", size, tx, ty, INK, rot=th, maxw=w - 50, shadow=False)

def battery(L, x, y, w, h, lvl, col, th=0.0, a=1.0):
    P = rrect_pts(x, y, w, h, 22, th)
    poly(L, P, INK, a); poly(L, rrect_pts(x, y, w - 20, h - 20, 14, th), (230, 224, 240), a)
    poly(L, rot_pts(np.array([(w / 2, -h * 0.2), (w / 2 + 22, -h * 0.2), (w / 2 + 22, h * 0.2), (w / 2, h * 0.2)]) + [x, y], x, y, th), INK, a)
    if lvl > 0.01:
        fw = (w - 40) * lvl
        poly(L, rot_pts(rrect_pts(0, 0, fw, h - 40, 10) + [-(w - 40) / 2 + fw / 2, 0] + [x, y], x, y, th), col, a)

# ---------------- narration ----------------
LINES = spec["lines"]
voice, words, total = narrate(spec, lead=0.08)
def kw(ln, word, after=0):
    for i in range(ln["_w0"] + after, ln["_w1"]):
        if word.lower() in words[i][0].lower(): return words[i][1] - ln["_s"]
    return 0.0
def wt(ln, k): return words[min(ln["_w0"] + k, ln["_w1"] - 1)][1] - ln["_s"]
def dur(ln): return ln["_se"] - ln["_s"]
SC = {ln["scene"]["type"]: ln for ln in LINES}
def line_at(t):
    cur = LINES[0]
    for ln in LINES:
        if ln["_s"] <= t: cur = ln
    return cur

# ---------------- scenes ----------------
def s_hook(L, lt, t, ln):
    title(L, "KOALAS SLEEP", 112, 300, lt, -1, CREAM)
    title(L, "22 HOURS", 200, 470, lt, -1, BUTTER, glow=0.55)
    title(L, "A DAY", 112, 630, lt, -1, CREAM)
    th = swing(t, 0.4, 0.035, 1.3)
    hl, hy = hang(200, 1250 - bar_y(200), th * 0.3); hr, hy2 = hang(880, 1240 - bar_y(880), th * 0.3)
    koala(L, 540 + (hl - 200 + hr - 880) / 2, 1020, 1.25, t)
    zzz(L, 760, 880, t, 1.3)

def s_tease(L, lt, t, ln):
    title(L, "THE REASON?", 120, 330, lt, 0.05, CREAM)
    title(L, "IT'S ON THE MENU", 84, 470, lt, kw(ln, "dinner") - 0.15, BUTTER, glow=0.4)
    f = drop(lt, 0.15)
    if f is None: return
    th = swing(t, 1.0, 0.06, 1.8)
    hx, hy = hang(540, 560 * f, th)
    flip = math.cos(lt * 2.4)                       # leaf slowly turns on its string
    cy = hy + 330
    P = []
    u = np.linspace(0, 1, 24)
    P = np.concatenate([np.stack([np.sin(np.pi * u ** 0.85) * 190, u * 640 - 300], 1),
                        np.stack([-np.sin(np.pi * u[::-1] ** 0.85) * 190, u[::-1] * 640 - 300], 1)])
    P[:, 0] *= max(0.08, abs(flip))
    poly(L, rot_pts(P + [hx + 10, cy + 14], hx, hy, th), (18, 14, 44), 0.3)
    poly(L, rot_pts(P + [hx, cy], hx, hy, th), SAGE_D if flip < 0 else SAGE)
    line(L, rot_pts(np.array([(0, -300), (0, 330)]) + [hx, cy], hx, hy, th), SAGE_D if flip > 0 else SAGE, 8)
    if abs(flip) > 0.3:
        qx, qy = rot_pts(np.array([[0, 10]]) + [hx, cy], hx, hy, th)[0]
        circle(L, qx, qy, 120 * abs(flip), CREAM)
        text(L, "?", "fr", 190, qx, qy + 6, INK, rot=th, shadow=False)

def s_clock(L, lt, t, ln):
    title(L, "24-HOUR MOON CLOCK", 70, 290, lt, -1, CREAM)
    f = drop(lt, -1)
    th = swing(t, 2.0, 0.02, 1.4)
    hx, hy = hang(540, 400, th)
    cx, cy, R = hx, hy + 400, 360
    circle(L, cx + 10, cy + 16, R + 18, (18, 14, 44), 0.35)
    circle(L, cx, cy, R + 18, BUTTER_D); circle(L, cx - 4, cy - 6, R + 8, BUTTER); circle(L, cx, cy, R - 6, CREAM)
    a_sweep = 22 / 24 * ease(seq(lt, 0.2, 1.6))
    top = -np.pi / 2
    if a_sweep > 0.002: arc(L, cx, cy, R - 70, top, top + 2 * np.pi * a_sweep, LAV, 76)
    aw = seq(lt, kw(ln, "2") - 0.1, 0.5)
    if aw > 0:
        a0 = top + 2 * np.pi * 22 / 24
        arc(L, cx, cy, R - 70, a0, a0 + 2 * np.pi * 2 / 24 * ease(aw), ROSE, 76)
    for h_ in range(24):
        a_ = top + 2 * np.pi * h_ / 24; r0 = R - 22 if h_ % 6 else R - 40
        line(L, [(cx + r0 * math.cos(a_), cy + r0 * math.sin(a_)), (cx + (R - 8) * math.cos(a_), cy + (R - 8) * math.sin(a_))], INK, 6 if h_ % 6 == 0 else 3)
    for h_, lab in ((0, "0"), (6, "6"), (12, "12"), (18, "18")):
        a_ = top + 2 * np.pi * h_ / 24
        text(L, lab, "qs", 40, cx + (R - 150) * math.cos(a_), cy + (R - 150) * math.sin(a_), INK, shadow=False)
    ha = top + 2 * np.pi * (a_sweep + (2 / 24) * ease(aw))
    hx2, hy2 = cx + (R - 120) * math.cos(ha), cy + (R - 120) * math.sin(ha)
    line(L, [(cx, cy), (hx2, hy2)], INK, 14)
    crescent(L, hx2, hy2, 30, BUTTER, CREAM, rot=ha + np.pi)
    circle(L, cx, cy, 22, INK); circle(L, cx, cy, 9, BUTTER)
    hrs = int(round(a_sweep * 24))
    if aw > 0.05:
        text(L, "2 HOURS AWAKE", "fr", 72, cx, cy + R + 110, ROSE, a=min(1, aw * 2))
    else:
        text(L, f"{hrs} h ASLEEP", "fr", 72, cx, cy + R + 110, LAV, a=1.0)

def s_leaves(L, lt, t, ln):
    title(L, "EUCALYPTUS ONLY", 104, 300, lt, 0.05, SAGE, glow=0.25)
    tp = kw(ln, "pound")
    th = swing(t, 0.3, 0.03, 1.5)
    # hanging bowl on three strings
    bx, by = 540 + 400 * math.sin(th), 1080
    for px in (300, 540, 780):
        STR.append((px, bx + (px - 540) * 0.95, by - 20))
    n_drop = 14; span = max(1.2, tp - 0.4)
    for k in range(n_drop):
        a0 = 0.35 + span * k / n_drop; u = seq(lt, a0, 0.45)
        if u <= 0: continue
        rng = np.random.default_rng(k)
        tx_, ty_ = bx + rng.uniform(-170, 170), by - 40 - (k // 5) * 30 + rng.uniform(-10, 10)
        x0, y0 = 540 + rng.uniform(-300, 300), 470
        y_ = y0 + (ty_ - y0) * ease(u) ** 1.6; x_ = x0 + (tx_ - x0) * ease(u) + 30 * math.sin(u * 7 + k) * (1 - u)
        leaf(L, x_, y_, 1.05, rng.uniform(-0.6, 0.6) + (1 - u) * 3 * math.sin(k))
    # bowl
    P = [(bx - 280, by - 20), (bx + 280, by - 20)] + [(bx + 280 * math.cos(a), by - 20 + 190 * math.sin(a)) for a in np.linspace(0, np.pi, 30)]
    poly(L, np.array(P) + [10, 14], (18, 14, 44), 0.35)
    poly(L, P, ROSE_D)
    poly(L, [(bx - 268, by - 20)] + [(bx + 262 * math.cos(a) - 6, by - 26 + 172 * math.sin(a)) for a in np.linspace(np.pi, 0, 30)][::-1] + [(bx + 268, by - 20)], ROSE)
    line(L, [(bx - 290, by - 20), (bx + 290, by - 20)], CREAM, 14)
    # weight readout
    w8 = ease(seq(lt, 0.4, max(0.5, tp)))
    text(L, "ABOUT", "qs", 44, bx, by + 225, CREAM)
    text(L, f"{w8:.1f} lb", "fr", 130, bx, by + 320, BUTTER, glow=0.3)
    text(L, "OF LEAVES A DAY", "qs", 44, bx, by + 415, CREAM, a=seq(lt, tp, 0.3))

def warn_icon(L, x, y, th):
    P = rot_pts(np.array([(0, -54), (60, 48), (-60, 48)]) + [x, y], x, y, th); poly(L, P, INK)
    P2 = rot_pts(np.array([(0, -34), (42, 36), (-42, 36)]) + [x, y], x, y, th); poly(L, P2, BUTTER)
    text(L, "!", "fr", 64, *rot_pts(np.array([[0, 8]]) + [x, y], x, y, th)[0], INK, rot=th, shadow=False)
def batt_icon(L, x, y, th):
    battery(L, x, y, 150, 74, 0.15, ROSE_D, th)
def fiber_icon(L, x, y, th): leaf(L, x, y, 0.85, th - 0.2, SAGE, SAGE_D)

def s_tough(L, lt, t, ln):
    title(L, "BUT THOSE LEAVES…", 92, 290, lt, 0.05, CREAM)
    items = [("TOUGH", 190, 560, MINT, MINT_D, fiber_icon, kw(ln, "tough")),
             ("LOW ENERGY", 540, 870, BUTTER, BUTTER_D, batt_icon, kw(ln, "low")),
             ("TOXIC", 890, 560, ROSE, ROSE_D, warn_icon, kw(ln, "toxic"))]
    for i, (lab, px, length, c, d, ic, at) in enumerate(items):
        f = drop(lt, at - 0.2)
        if f is None: continue
        th = swing(t, i * 2.1, 0.05, 1.9) + (1 - min(1, seq(lt, at - 0.2, 1.0))) * 0.25 * math.sin(lt * 9)
        tag(L, px, length * f - 60, th, 300 if i != 1 else 380, 280, c, d, lab, 62, ic)
    if lt > kw(ln, "most") - 0.1:
        text(L, "…for most animals", "qs", 50, 540, 1480, CREAM, a=seq(lt, kw(ln, "most") - 0.1, 0.3))

def s_battery(L, lt, t, ln):
    title(L, "ENERGY SAVER", 116, 300, lt, 0.05, MINT, glow=0.25)
    title(L, "MODE: ON", 84, 430, lt, kw(ln, "save") - 0.1, CREAM)
    th = swing(t, 0.8, 0.03, 1.6)
    hx, hy = hang(540, 400, th)
    lvl = 0.12 + 0.88 * ease(seq(lt, kw(ln, "sleeping") - 0.6, 1.4))
    battery(L, hx, hy + 90, 360, 160, lvl, MINT if lvl > 0.4 else ROSE, th)
    bx, by = rot_pts(np.array([[0, 90]]) + [hx, hy], hx, hy, th)[0]
    if lvl > 0.13:
        P = np.array([(10, -50), (-26, 8), (2, 8), (-10, 52), (28, -10), (0, -10)], np.float32)
        poly(L, rot_pts(P + [bx, by], bx, by, th), INK, 0.85)
    koala(L, 540, 1060, 1.0, t)
    zzz(L, 700, 950, t, 1.1)

def s_fork(L, lt, t, ln):
    title(L, "WEDGE IN.", 120, 300, lt, 0.05, CREAM)
    title(L, "DOZE OFF.", 120, 440, lt, kw(ln, "doze") - 0.1, BUTTER, glow=0.4)
    # big soft moon behind
    m = Layer(); circle(m, 760, 820, 230, BUTTER); circle(m, 860, 760, 200, (0, 0, 0))
    mm = np.clip(m.a - (m.rgb.sum(2) < 5) * m.a, 0, 1)
    gl = cv2.GaussianBlur(mm[::4, ::4], (0, 0), 10); gl = cv2.resize(gl, (W, H))
    stamp(L, np.clip(gl * 1.2, 0, 1), 0, 0, BUTTER, 0.35)
    crescent(L, 760, 820, 230, BUTTER, (0, 0, 0), a=1.0, rot=-0.55)
    # punch the crescent's 'bite' back to transparent
    sub = Layer(); circle(sub, 760 + 230 * 0.45 * math.cos(-0.55), 820 + 230 * 0.45 * math.sin(-0.55), 230 * 0.82, (0, 0, 0))
    L.rgb *= (1 - sub.a[..., None] * (L.a[..., None] > 0)); L.a *= (1 - sub.a)
    # tree fork
    gy = 1500
    trunk = [(440, gy + 60), (640, gy + 60), (600, 1300), (700, 1060), (860, 900), (900, 940), (740, 1110), (650, 1300),
             (560, 1300), (440, 1060), (330, 900), (290, 950), (420, 1120), (500, 1300)]
    trunk = [(440, gy + 60), (640, gy + 60), (610, 1290), (760, 1100), (900, 960), (950, 1000), (800, 1170), (640, 1340),
             (580, 1340), (430, 1170), (210, 980), (250, 940), (450, 1100), (510, 1290)]
    poly(L, np.array(trunk) + [10, 14], (18, 14, 44), 0.35)
    poly(L, trunk, WOOD_D)
    poly(L, [(470, gy + 60), (560, gy + 60), (560, 1340), (450, 1170), (240, 975), (255, 960), (470, 1130), (530, 1300)], WOOD)
    for (lx, ly, r_) in ((230, 940, -0.4), (300, 900, 0.3), (925, 965, 0.5), (860, 930, -0.3), (960, 1010, 0.9)):
        leaf(L, lx, ly, 0.8, r_ + 0.1 * math.sin(t * 1.5 + lx))
    koala(L, 590, 1070, 0.95, t, branch=False)
    zzz(L, 760, 930, t, 1.0)

def s_end(L, lt, t, ln):
    tg = wt(ln, 2) - 0.15
    title(L, "SOUNDS FAKE?", 118, 330, lt, 0.0, CREAM)
    on = ease(seq(lt, tg, 0.45))
    title(L, "IT'S TRUE.", 150, 500, lt, tg + 0.2, BUTTER, glow=0.6)
    th = swing(t, 0.2, 0.025, 1.6)
    hx, hy = hang(540, 620, th)
    cx, cy = hx, hy + 260
    blobs = [(-230, 40, 140), (-90, -40, 170), (90, -50, 160), (230, 30, 140), (0, 70, 170), (-150, 90, 120), (150, 90, 120)]
    for dx, dy, r in blobs: circle(L, cx + dx + 10, cy + dy + 14, r, (18, 14, 44), 0.3)
    for dx, dy, r in blobs: circle(L, cx + dx, cy + dy, r, (226, 216, 236))
    for dx, dy, r in blobs: circle(L, cx + dx - 6, cy + dy - 8, r - 8, CREAM)
    tw, th_ = 420, 140; ty = cy + 40
    poly(L, rrect_pts(cx, ty, tw, th_, 70, th), INK)
    if on > 0: poly(L, rrect_pts(cx - tw / 2 + 10 + (tw - 20) * on / 2, ty, (tw - 20) * on, th_ - 20, 60, th), MINT)
    kx = cx - tw / 2 + 70 + (tw - 140) * on
    circle(L, kx, ty, 58, BUTTER_D); circle(L, kx - 3, ty - 4, 52, BUTTER)
    crescent(L, kx, ty, 34, INK, BUTTER, 0.5, rot=-0.6)
    text(L, "FAKE", "fr", 58, cx - 150, cy - 100, ROSE_D if on < 0.5 else (200, 190, 210), shadow=False)
    text(L, "TRUE", "fr", 58, cx + 150, cy - 100, MINT_D if on >= 0.5 else (200, 190, 210), shadow=False)
    text(L, "Follow for more.", "qs", 58, 540, 1450, CREAM, a=seq(lt, wt(ln, 4) - 0.1, 0.3))

SCN = {"hook": s_hook, "tease": s_tease, "clock": s_clock, "leaves": s_leaves, "tough": s_tough,
       "battery": s_battery, "fork": s_fork, "end": s_end}

# ---------------- music ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(112)
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def tine(at, m_, g=0.03, d=1.6):
    x = np.arange(int(d * SR)) / SR; f = mf(m_)
    s = (np.sin(2 * np.pi * f * x) * np.exp(-x * 2.6) + 0.45 * np.sin(2 * np.pi * f * 2.76 * x) * np.exp(-x * 7)
         + 0.18 * np.sin(2 * np.pi * f * 5.4 * x) * np.exp(-x * 14))
    place(music, at, (s * np.minimum(1, x * 900)).astype(np.float32), g)
def pad(at, notes, d, g=0.01):
    x = np.arange(int(d * SR)) / SR; env = np.minimum(1, x / 0.9) * np.minimum(1, (d - x) / 0.9); s = np.zeros_like(x)
    for m_ in notes:
        f = mf(m_)
        for dt in (-0.2, 0.2): s += np.sin(2 * np.pi * f * (1 + dt / 100) * x) + 0.2 * np.sin(4 * np.pi * f * x)
    place(music, at, (s * env).astype(np.float32), g)
BEAT = 60 / 96.0
# original waltz melody in F (MIDI), one note per beat, 0 = rest
MEL = [72, 69, 72, 74, 72, 69, 70, 67, 0, 65, 69, 72, 77, 76, 74, 72, 0, 0,
       74, 70, 74, 76, 72, 69, 72, 70, 67, 65, 0, 0]
CH = [[53, 57, 60], [53, 57, 60], [46, 50, 53], [48, 52, 55], [53, 57, 60], [50, 53, 57], [46, 50, 53], [48, 52, 55]]
k_ = 0
while k_ * BEAT < total + 1:
    tb = k_ * BEAT; bar = (k_ // 3) % len(CH); ch = CH[bar]
    if k_ % 3 == 0: pad(tb, ch, 3 * BEAT + 0.9); tine(tb, ch[0] - 12 + 12, 0.014, 2.0)
    else: tine(tb, ch[k_ % 3] + 12, 0.009, 1.2)
    mn = MEL[k_ % len(MEL)]
    if mn: tine(tb + 0.01, mn + 12, 0.022, 1.8)
    k_ += 1
hook_hit(music, 0.22)
for i, ln in enumerate(LINES):
    if i > 0:
        whoosh(music, ln["_s"], 0.07, 0.5)
        for j, m_ in enumerate((84, 88, 91)): tine(ln["_s"] + 0.15 + j * 0.06, m_, 0.016, 1.2)
le = SC["leaves"]; tp = kw(le, "pound"); span = max(1.2, tp - 0.4)
for k in range(14): tine(le["_s"] + 0.35 + span * k / 14 + 0.4, 79 + (k % 5) * 2, 0.008, 0.5)
to = SC["tough"]
for w_ in ("tough", "low", "toxic"): tine(to["_s"] + kw(to, w_) + 0.1, 67, 0.02, 0.9)
en = SC["end"]; tg = en["_s"] + wt(en, 2) - 0.15
for j, m_ in enumerate((77, 81, 84, 89)): tine(tg + 0.1 + j * 0.09, m_, 0.028, 1.6)
write_audio(voice, music, work + "_audio.wav", music_gain=0.7, duck=0.45)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
def caption(L, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 72
    def width(sz): return sum(font("fr", sz).getlength(w_) for w_ in ws) + 24 * (len(ws) - 1)
    while width(size) > 840 and size > 44: size -= 4
    tw = width(size); bw = int(tw + 96); bh = int(size * 1.75)
    x0 = 540 - bw / 2; y0 = CAP_Y - bh / 2
    poly(L, rrect_pts(540 + 6, CAP_Y + 10, bw, bh, bh / 2), (14, 10, 36), 0.45)
    poly(L, rrect_pts(540, CAP_Y, bw, bh, bh / 2), CREAM)
    x = 540 - tw / 2
    for i, w_ in zip(g, ws):
        wl = font("fr", size).getlength(w_); act = words[i][1] <= t < words[i][2]
        if act: poly(L, rrect_pts(x + wl / 2, CAP_Y, wl + 26, size * 1.2, 22), ROSE_D)
        text(L, w_, "fr", size, x, CAP_Y, CREAM if act else INK, anchor="lm", shadow=False)
        x += wl + 24

# ---------------- frame ----------------
TR = 0.6
_RAMP = np.clip((np.arange(200, dtype=np.float32) - 140) / 60, 0, 1)[:, None] * np.ones((1, W), np.float32)
def scene_layer(ln, lt, t):
    global STR
    STR = []; L = Layer(); SCN[ln["scene"]["type"]](L, lt, t, ln); return L, STR
def comp_layer(img, L, strs, dy):
    dy = int(round(dy))
    for (px, hx, hy) in strs:
        yb = hy + dy; yt = bar_y(px)
        if yb > yt + 2:
            line(Layer(img, np.ones((H, W), np.float32)), [(px, yt), (hx, yb)], (238, 230, 236), 2.5, 0.75)
    rgb, a = L.rgb, L.a
    if dy:
        r2 = np.zeros_like(rgb); a2 = np.zeros_like(a)
        if dy < 0: r2[:H + dy] = rgb[-dy:]; a2[:H + dy] = a[-dy:]
        else: r2[dy:] = rgb[:H - dy]; a2[dy:] = a[:H - dy]
        rgb, a = r2, a2
    rgb = rgb.copy() if not dy else rgb; a = a.copy() if not dy else a
    rgb[:200] *= _RAMP[..., None]; a[:200] *= _RAMP
    return img * (1 - a[..., None]) + rgb

def twinkle(img, t, boost=0.0):
    L = Layer(img, np.ones((H, W), np.float32))
    for k, (x, y, r, ro) in enumerate(STARS):
        v = 0.5 + 0.5 * math.sin(t * (1.2 + (k % 5) * 0.35) + k * 1.7)
        if k % 3 == 0 or boost > 0: poly(L, star_pts(x, y, r, ro), GLOW, 0.4 * v * (k % 3 == 0) + 0.6 * boost)
    return img

def frame_img(t, fi):
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    img = BG.copy()
    en = SC["end"]; boost = ease(seq(t - en["_s"], wt(en, 2) - 0.15, 0.5)) if ln is en else 0.0
    img = twinkle(img, t, boost)
    L, strs = scene_layer(ln, lt, t)
    if i > 0 and lt < TR:
        prev = LINES[i - 1]; u = lt / TR
        if u < 0.6:
            Lo, so = scene_layer(prev, dur(prev) + lt, t)
            img = comp_layer(img, Lo, so, -1800 * ease(u / 0.6) ** 1.6)
        v = seq(u, 0.25, 0.75)
        img = comp_layer(img, L, strs, -1700 * (1 - back(v, 1.6)))
    else:
        img = comp_layer(img, L, strs, 0)
    O = Layer(img, np.ones((H, W), np.float32))
    dowel(O, t)
    caption(O, t)
    pr = min(1.0, t / total); y0 = 1872
    line(O, [(60, y0), (1020, y0)], (120, 100, 160), 6)
    px = 60 + 960 * pr
    if px > 64: line(O, [(60, y0), (px, y0)], CREAM, 6)
    circle(O, px, y0, 15, BUTTER_D); circle(O, px - 2, y0 - 2, 11, BUTTER)
    return img

_HOOK0 = {}
def frame(t, fi):
    img = frame_img(t, fi)
    if t > total - 0.4:
        if "h" not in _HOOK0: _HOOK0["h"] = frame_img(0.0, 0)
        a = ease((t - (total - 0.4)) / 0.4); img = img * (1 - a) + _HOOK0["h"] * a
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=22); print(f"done {total:.1f}s")
