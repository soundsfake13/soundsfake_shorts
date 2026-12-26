"""Day 104 — OVER-UNDER SCOPE style (archerfish shoot insects off leaves with a water jet).
A half-submerged 'over-under' split shot of a mangrove river, watched through a naturalist's spotting scope:
- stage: top = golden late-afternoon mangrove (dark leaf canopy, hazy distant treeline, a branch with a hanging leaf,
  arched prop roots); a bright meniscus waterline at y=1010; bottom = jade underwater world with drifting light shafts,
  suspended specks, the same roots continuing down, a silty floor;
- the scope: a round magnifying window (the image inside is really zoomed around the target), dimmed surround,
  signal-orange reticle with mil ticks, a lock ring that snaps in, and a DM Mono HUD (range, elevation, status);
  between scenes the scope glides to its next target with a short refocus blur;
- creatures: a side-view archerfish sprite (flat back, deep silver belly, black back bands, rear dorsal/anal fins),
  a small beetle; the jet is a bright aqua stream along a ballistic arc with spray;
- refraction diagram: real ray (lime) bending at the surface vs the straight-line 'where it looks' ray (red) and a
  red ghost bug; the reticle slides from the ghost to the real bug;
- slow-motion panel: metaball water drops released ever faster so the tail catches the tip right at the target;
- type: Anton (tall condensed titles, cream + orange), DM Mono for HUD; captions Anton on a deep-teal pill with
  orange corner brackets, active word orange;
- ending: the scope locks on a red FAKE tag hanging from the leaf, a jet knocks it off and a lime TRUE tag swings in;
  last 0.4 s dissolves into the hook frame for a seamless loop.
Music: original light marimba bed in G (100 bpm), shaker, water plinks; squirt on the shot, splash on the fall.
Usage: python3 engine/styles/day104_overunder.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

CREAM = (247, 240, 222); ORANGE = (255, 128, 44); LIME = (178, 242, 92); RED = (242, 72, 62)
AQUA = (200, 244, 255); DEEP = (6, 26, 30); INK = (8, 14, 14)
CAP_Y = 1615; WL = 1010

FONTFILE = {"A": "Anton-Regular.ttf", "M": "DMMono-Medium.ttf"}
_F = {}
def font(kind, s):
    k = (kind, int(s))
    if k not in _F: _F[k] = ImageFont.truetype(os.path.join(FONTS, FONTFILE[kind]), int(s))
    return _F[k]

LINES = spec["lines"]
voice, words, total = narrate(spec, lead=0.08)
def kw(ln, word, after=0):
    for i in range(ln["_w0"] + after, ln["_w1"]):
        if word.lower() in words[i][0].lower(): return words[i][1] - ln["_s"]
    return 0.0
def wt(ln, k): return words[min(ln["_w0"] + k, ln["_w1"] - 1)][1] - ln["_s"]
def seq(lt, a, d): return float(np.clip((lt - a) / d, 0, 1))
SC = {ln["scene"]["type"]: ln for ln in LINES}
def line_at(t):
    cur = LINES[0]
    for ln in LINES:
        if ln["_s"] <= t: cur = ln
    return cur
def dur(ln): return ln["_se"] - ln["_s"]

# ---------------- stage ----------------
rng0 = np.random.default_rng(104)
_gy, _gx = np.mgrid[0:H, 0:W].astype(np.float32)
yy = _gy[:, :1] / H
def lerpc(a, b, u): return np.array(a, np.float32) * (1 - u) + np.array(b, np.float32) * u
BG = np.zeros((H, W, 3), np.float32)
# sky (above water)
u = np.clip(_gy[:WL, :1] / WL, 0, 1)[..., None]
BG[:WL] = lerpc((236, 186, 112), (206, 206, 166), u) * np.ones((1, W, 1), np.float32)
BG[:WL] += (np.exp(-((_gx[:WL] - 860) ** 2 + (_gy[:WL] - 640) ** 2) / (2 * 230 ** 2)) * 46)[..., None] * np.array((1, 0.86, 0.6), np.float32)
# distant hazy treeline
_tx = np.arange(W)
_ty = 830 + 26 * np.sin(_tx / 90 + 1) + 16 * np.sin(_tx / 31) + 9 * np.sin(_tx / 13 + 2)
m = ((np.arange(WL)[:, None] > _ty[None, :])).astype(np.float32)
m = cv2.GaussianBlur(m, (0, 0), 2.0)[..., None]
BG[:WL] = BG[:WL] * (1 - m * 0.75) + np.array((116, 128, 92), np.float32) * m * 0.75
_ty2 = 905 + 18 * np.sin(_tx / 60 + 3) + 10 * np.sin(_tx / 21)
m = ((np.arange(WL)[:, None] > _ty2[None, :])).astype(np.float32)
m = cv2.GaussianBlur(m, (0, 0), 1.4)[..., None]
BG[:WL] = BG[:WL] * (1 - m * 0.85) + np.array((72, 86, 58), np.float32) * m * 0.85
# underwater
u = np.clip((_gy[WL:, :1] - WL) / (H - WL), 0, 1)[..., None]
BG[WL:] = lerpc((44, 118, 104), (5, 30, 34), u ** 0.8) * np.ones((1, W, 1), np.float32)
# silty floor
_fy = 1770 + 22 * np.sin(_tx / 120) + 10 * np.sin(_tx / 37 + 1)
m = (np.arange(H)[:, None] > _fy[None, :]).astype(np.float32); m = cv2.GaussianBlur(m, (0, 0), 6)[..., None]
BG = BG * (1 - m * 0.7) + np.array((30, 40, 30), np.float32) * m * 0.7

def supers(draw_fn, S=3):
    im = Image.new("L", (W * S, H * S), 0); draw_fn(ImageDraw.Draw(im), S)
    return np.asarray(im.resize((W, H), Image.LANCZOS)).astype(np.float32) / 255

# prop roots (arched, both sides), above and below the surface
def roots(d, S):
    r = np.random.default_rng(7)
    for side in (0, 1):
        for k in range(6):
            x0 = (r.uniform(-60, 170) if side == 0 else r.uniform(910, 1140))
            top = r.uniform(560, 860); spread = r.uniform(120, 260) * (1 if side == 0 else -1)
            wdt = r.uniform(9, 17); pts = []
            for j in range(30):
                s = j / 29; x = x0 + spread * s + 30 * math.sin(s * 3 + k); y = top + (1720 - top) * (s ** 0.85)
                pts.append((x, y))
            for j in range(len(pts) - 1):
                w_ = wdt * (0.7 + 0.5 * j / 29)
                d.line([(pts[j][0] * S, pts[j][1] * S), (pts[j + 1][0] * S, pts[j + 1][1] * S)], fill=255, width=int(w_ * S))
ROOT = supers(roots)[..., None]
RCOL = np.zeros((H, 1, 3), np.float32); RCOL[:WL] = (58, 46, 34); RCOL[WL:] = (14, 48, 44)
BG = BG * (1 - ROOT * 0.92) + RCOL * ROOT * 0.92
# canopy: dark leaf clusters from the top
def canopy(d, S):
    r = np.random.default_rng(11)
    for _ in range(520):
        y = abs(r.normal(0, 210)); x = r.uniform(-60, W + 60)
        if y > 560: continue
        L = r.uniform(30, 70) * (1.2 - y / 900); a = r.uniform(0, math.pi)
        dx, dy = math.cos(a) * L, math.sin(a) * L * 0.5 + L * 0.35
        w_ = L * 0.32
        pts = [(x - dx, y - dy), (x + dy * 0.3 - w_ * 0.3, y + dx * 0.1 - w_), (x + dx, y + dy), (x - dy * 0.3 + w_ * 0.3, y - dx * 0.1 + w_)]
        d.polygon([(p[0] * S, p[1] * S) for p in pts], fill=255)
    for _ in range(14):
        x = r.uniform(0, W); d.line([(x * S, 0), ((x + r.uniform(-90, 90)) * S, r.uniform(180, 420) * S)], fill=255, width=int(r.uniform(6, 12) * S))
CAN = supers(canopy)[..., None]
CANCOL = lerpc((18, 34, 20), (40, 62, 30), np.clip(_gy[:, :1, None] / 560, 0, 1))
BG = BG * (1 - CAN * 0.95) + CANCOL * CAN * 0.95
# the branch that holds the leaf (from the right edge)
BUGX, BUGY = 660, 772
def branch(d, S):
    pts = [(W + 30, 600), (960, 640), (840, 690), (760, 725), (700, 742)]
    for j in range(len(pts) - 1):
        d.line([(pts[j][0] * S, pts[j][1] * S), (pts[j + 1][0] * S, pts[j + 1][1] * S)], fill=255, width=int((16 - j * 3) * S))
    for (x, y, a) in ((900, 655, -0.9), (1010, 625, -1.4), (820, 700, 1.9)):
        L = 70; dx, dy = math.cos(a) * L, math.sin(a) * L
        d.polygon([(x * S, y * S), ((x + dx * 0.5 - dy * 0.25) * S, (y + dy * 0.5 + dx * 0.25) * S), ((x + dx) * S, (y + dy) * S), ((x + dx * 0.5 + dy * 0.25) * S, (y + dy * 0.5 - dx * 0.25) * S)], fill=255)
BR = supers(branch)[..., None]
BG = BG * (1 - BR) + np.array((44, 52, 30), np.float32) * BR
GRAIN = (cv2.GaussianBlur(rng0.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.8) * 2.6)[..., None]
VIG = (1 - 0.38 * np.clip(((_gx - W / 2) / (W * 0.78)) ** 2 + ((_gy - H * 0.5) / (H * 0.72)) ** 2, 0, 1))[..., None]
# light shafts underwater (moving)
SH = np.zeros((H - WL, W * 2), np.float32)
r = np.random.default_rng(5)
for _ in range(16):
    x = r.uniform(0, W * 2); w_ = r.uniform(20, 90)
    pts = np.array([[x, 0], [x + w_, 0], [x + w_ + 260, H - WL], [x + 260 - w_ * 0.3, H - WL]], np.int32)
    cv2.fillPoly(SH, [pts], r.uniform(0.3, 1.0))
SH = cv2.GaussianBlur(SH, (0, 0), 14) * np.exp(-np.arange(H - WL) / 380.0)[:, None]
SPECK = r.uniform(0, 1, (160, 4))
_wx = np.arange(W, dtype=np.float32)

# hanging leaf (dynamic, bobs a little)
def leaf_sway(t): return 4 * math.sin(t * 1.7), 2.5 * math.sin(t * 1.7 + 0.8)
_LEAF = None
def leaf_sprite():
    global _LEAF
    if _LEAF is None:
        S = 4; w, h = 260, 120; im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        pts = []
        for j in range(41):
            s = j / 40; x = 20 + 220 * s; th = 34 * math.sin(math.pi * s) ** 0.8
            pts.append((x, 60 - th * 0.55))
        for j in range(40, -1, -1):
            s = j / 40; x = 20 + 220 * s; th = 34 * math.sin(math.pi * s) ** 0.8
            pts.append((x, 60 + th * 0.9 + 10 * s))
        d.polygon([(x * S, y * S) for x, y in pts], fill=(62, 104, 42, 255))
        d.line([(20 * S, 60 * S), (240 * S, 66 * S)], fill=(120, 160, 70, 255), width=3 * S)
        for k in range(1, 7):
            x = 20 + 220 * k / 7; d.line([(x * S, 61 * S), ((x + 22) * S, (61 + 20) * S)], fill=(98, 140, 58, 255), width=2 * S)
        a = np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32)
        _LEAF = (a[..., :3], a[..., 3:] / 255)
    return _LEAF
def blit(img, rgb, al, x0, y0, a=1.0):
    h, w = al.shape[:2]; x0, y0 = int(round(x0)), int(round(y0))
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    sl = (slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0)); aa = al[sl] * a
    img[Y0:Y1, X0:X1] = img[Y0:Y1, X0:X1] * (1 - aa) + rgb[sl] * aa

# beetle sprite (side view)
_BUG = {}
def bug_sprite(col=(30, 26, 22), ghost=False):
    k = (col, ghost)
    if k not in _BUG:
        S = 4; w, h = 90, 60; im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        c = col + (255,)
        for lx in (30, 44, 58):
            d.line([(lx * S, 36 * S), ((lx - 8) * S, 52 * S)], fill=c, width=3 * S)
            d.line([((lx - 8) * S, 52 * S), ((lx - 14) * S, 54 * S)], fill=c, width=3 * S)
        d.ellipse([18 * S, 16 * S, 70 * S, 42 * S], fill=c)
        d.ellipse([62 * S, 22 * S, 80 * S, 38 * S], fill=c)
        d.line([(76 * S, 24 * S), (88 * S, 12 * S)], fill=c, width=2 * S)
        if not ghost:
            d.ellipse([24 * S, 18 * S, 46 * S, 26 * S], fill=(170, 190, 150, 200))
            d.ellipse([10 * S, 10 * S, 52 * S, 24 * S], fill=(220, 235, 240, 90))
        a = np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32)
        _BUG[k] = (a[..., :3], a[..., 3:] / 255)
    return _BUG[k]
def draw_bug(img, x, y, rot=0.0, a=1.0, col=(30, 26, 22), ghost=False):
    rgb, al = bug_sprite(col, ghost)
    if rot:
        h, w = al.shape[:2]; M = cv2.getRotationMatrix2D((w / 2, h / 2), rot, 1.0)
        rgb = cv2.warpAffine(rgb, M, (w, h)); al = cv2.warpAffine(al, M, (w, h))[..., None]
    blit(img, rgb, al, x - 45, y - 46, a)

# archerfish sprite (side view, facing right, mouth at right tip)
FL = 300
_FISH = None
def fish_base():
    global _FISH
    if _FISH is None:
        S = 4; w, h = 360, 200; im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        cx, cy = 180, 92
        def P(x, y): return (x * S, y * S)
        top = [(330, 96), (300, 74), (240, 62), (160, 60), (90, 66), (60, 80)]
        bot = [(60, 106), (100, 128), (170, 142), (240, 134), (300, 114), (330, 100)]
        # tail
        d.polygon([P(66, 88), P(18, 52), P(30, 92), P(18, 132), P(66, 98)], fill=(196, 170, 70, 255))
        # dorsal + anal fins (rear)
        d.polygon([P(150, 62), P(110, 30), P(82, 40), P(78, 70)], fill=(40, 36, 30, 255))
        d.polygon([P(150, 140), P(108, 166), P(82, 156), P(78, 112)], fill=(196, 170, 70, 255))
        d.polygon([P(x, y) for x, y in top + bot], fill=(214, 220, 214, 255))
        # back shading
        d.polygon([P(x, y) for x, y in top] + [P(60, 90), P(330, 98)], fill=(172, 182, 168, 255))
        # bands
        for bx, bw, bl in ((262, 18, 34), (214, 22, 42), (164, 22, 46), (116, 20, 40), (80, 14, 28)):
            yt = 62 if bx > 100 else 68
            d.polygon([P(bx - bw / 2, yt), P(bx + bw / 2, yt), P(bx + bw / 2 - 6, yt + bl), P(bx - bw / 2 - 2, yt + bl - 6)], fill=(26, 26, 24, 255))
        # belly sheen, eye, mouth line, pectoral fin
        d.ellipse([P(140, 104)[0], P(140, 104)[1], P(270, 136)[0], P(270, 136)[1]], fill=(240, 242, 232, 255))
        d.ellipse([P(282, 72)[0], P(282, 72)[1], P(310, 100)[0], P(310, 100)[1]], fill=(236, 226, 160, 255))
        d.ellipse([P(289, 79)[0], P(289, 79)[1], P(304, 94)[0], P(304, 94)[1]], fill=(10, 10, 10, 255))
        d.ellipse([P(292, 81)[0], P(292, 81)[1], P(297, 86)[0], P(297, 86)[1]], fill=(255, 255, 255, 255))
        d.line([P(318, 98), P(332, 96)], fill=(60, 60, 56, 255), width=2 * S)
        d.polygon([P(250, 108), P(222, 98), P(214, 120)], fill=(210, 196, 120, 230))
        a = np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32)
        _FISH = (a[..., :3], a[..., 3] / 255)
    return _FISH
FISH_MOUTH = (332 - 180, 97 - 100)   # mouth offset from sprite centre (180,100)
FISH_EYE = (296 - 180, 86 - 100)
_FR = {}
def fish_rot(ang):
    k = int(round(ang))
    if k not in _FR:
        rgb, al = fish_base(); h, w = al.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), k, 1.0)
        _FR[k] = (cv2.warpAffine(rgb, M, (w, h)), cv2.warpAffine(al, M, (w, h))[..., None])
    return _FR[k]
def rot_off(off, ang):
    a = math.radians(-ang); return (off[0] * math.cos(a) - off[1] * math.sin(a), off[0] * math.sin(a) + off[1] * math.cos(a))
def fish_mouth(fx, fy, ang): o = rot_off(FISH_MOUTH, ang); return fx + o[0], fy + o[1]
def fish_eye(fx, fy, ang): o = rot_off(FISH_EYE, ang); return fx + o[0], fy + o[1]
def draw_fish(img, fx, fy, ang, t):
    rgb, al = fish_rot(ang + 1.2 * math.sin(t * 3.0))
    h, w = al.shape[:2]
    # tint under water: slightly green
    blit(img, rgb * np.array((0.86, 0.98, 0.94), np.float32), al, fx - w / 2, fy - h / 2)

# ---------------- glow, text ----------------
_G = {}
def gk(r_):
    r_ = max(1, int(r_))
    if r_ not in _G:
        R = r_ * 4; y, x = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
        _G[r_] = np.exp(-(x * x + y * y) / (2 * r_ * r_))
    return _G[r_]
def glow(img, x, y, r_, col, g=1.0):
    if g <= 0.01: return
    k = gk(r_); R = k.shape[0] // 2; x0, y0 = int(x) - R, int(y) - R
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + k.shape[1]), min(H, y0 + k.shape[0])
    if X1 <= X0 or Y1 <= Y0: return
    img[Y0:Y1, X0:X1] += k[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None] * np.array(col, np.float32) * g

_SP = {}
def txt_spr(txt, kind, size, col, maxw=980):
    key = (txt, kind, size, col, maxw)
    if key not in _SP:
        s = size
        while font(kind, s).getlength(txt) > maxw and s > 20: s -= 2
        pad = 22; f2 = font(kind, 2 * s)
        tw = int(font(kind, s).getlength(txt)) + 2 * pad; th = int(s * 1.45) + 2 * pad
        im = Image.new("L", (2 * tw, 2 * th), 0)
        ImageDraw.Draw(im).text((tw, th), txt, font=f2, fill=255, anchor="mm")
        a = np.asarray(im.resize((tw, th), Image.LANCZOS)).astype(np.float32) / 255
        rgb = np.ones((th, tw, 3), np.float32) * np.array(col, np.float32)
        sh = cv2.GaussianBlur(a, (0, 0), 6)
        _SP[key] = (rgb, a, sh, tw - 2 * pad)
        if len(_SP) > 3000: _SP.clear()
    return _SP[key]
def put(img, spr, cx, cy, a=1.0, sc=1.0, shadow=0.75):
    rgb, al, sh, _ = spr
    if a <= 0.01: return
    if sc != 1.0:
        hh, ww = al.shape; nw, nh = max(2, int(ww * sc)), max(2, int(hh * sc))
        rgb = cv2.resize(rgb, (nw, nh)); al = cv2.resize(al, (nw, nh)); sh = cv2.resize(sh, (nw, nh))
    hh, ww = al.shape; x0 = int(round(cx - ww / 2)); y0 = int(round(cy - hh / 2))
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + ww), min(H, y0 + hh)
    if X1 <= X0 or Y1 <= Y0: return
    sl = (slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0)); reg = img[Y0:Y1, X0:X1]
    if shadow:
        s2 = np.roll(np.roll(sh, 5, 0), 4, 1)
        reg *= (1 - s2[sl][..., None] * shadow * a)
    aa = al[sl][..., None] * a
    reg[:] = reg * (1 - aa) + rgb[sl] * aa
def title(img, txt, size, cx, cy, lt, at, col=CREAM, d=0.22, maxw=980):
    """Title snaps in: drops from above with a slight overshoot. at <= -1: fully drawn from frame 0."""
    if at > -1 and lt < at: return
    u = 1.0 if at <= -1 else seq(lt, at, d)
    sc = 1.0 + 0.25 * (1 - back(u, 2.2)) if u < 1 else 1.0
    put(img, txt_spr(txt, "A", size, col, maxw), cx, cy - 30 * (1 - eout(u)), a=min(1, u * 2.5), sc=sc)
def tag(img, txt, cx, cy, col, lt, at, size=34, a_=1.0):
    """HUD tag: dark chip with corner brackets in the given colour."""
    u = seq(lt, at, 0.18)
    if u <= 0: return
    sp = txt_spr(txt, "M", size, col, 960); tw = sp[3]
    w = tw + 50; h = int(size * 1.75); x0, y0 = int(cx - w / 2), int(cy - h / 2)
    a = min(1, u * 2) * a_
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    img[Y0:Y1, X0:X1] = img[Y0:Y1, X0:X1] * (1 - 0.8 * a) + np.array(DEEP, np.float32) * 0.8 * a
    k = int(16 * eout(u)); c = tuple(float(v) * a for v in col)
    for (px, py, sx, sy) in ((x0, y0, 1, 1), (x0 + w - 1, y0, -1, 1), (x0, y0 + h - 1, 1, -1), (x0 + w - 1, y0 + h - 1, -1, -1)):
        cv2.line(img, (px, py), (px + sx * k, py), c, 3, cv2.LINE_AA); cv2.line(img, (px, py), (px, py + sy * k), c, 3, cv2.LINE_AA)
    put(img, sp, cx, cy, a=a, shadow=0)

def aaline(img, p, q, col, th=3, a=1.0):
    c = tuple(float(v) for v in col)
    if a >= 0.99:
        cv2.line(img, (int(p[0] * 4), int(p[1] * 4)), (int(q[0] * 4), int(q[1] * 4)), c, th, cv2.LINE_AA, 2); return
    ov = img.copy(); cv2.line(ov, (int(p[0] * 4), int(p[1] * 4)), (int(q[0] * 4), int(q[1] * 4)), c, th, cv2.LINE_AA, 2)
    img[:] = img * (1 - a) + ov * a
def dashed(img, p, q, col, th=3, on=18, off=12, a=1.0):
    L = math.hypot(q[0] - p[0], q[1] - p[1]); n = int(L / (on + off)) + 1
    for i in range(n):
        s0 = i * (on + off) / L; s1 = min(1, (i * (on + off) + on) / L)
        if s0 >= 1: break
        aaline(img, (p[0] + (q[0] - p[0]) * s0, p[1] + (q[1] - p[1]) * s0), (p[0] + (q[0] - p[0]) * s1, p[1] + (q[1] - p[1]) * s1), col, th, a)

# ---------------- jet ----------------
def arc_pt(M, B, s, hgt):
    return (M[0] + (B[0] - M[0]) * s, M[1] + (B[1] - M[1]) * s - hgt * 4 * s * (1 - s))
def jet(img, M, B, tip, tail=0.0, hgt=110, fi=0):
    """Water jet along the arc from s=tail to s=tip (0..1)."""
    if tip <= tail: return
    n = 40; pts = [arc_pt(M, B, tail + (tip - tail) * k / n, hgt) for k in range(n + 1)]
    lay = np.zeros((H, W), np.float32)
    for k in range(n):
        s = k / n; th = int((3 + 7 * s) * 4)
        cv2.line(lay, (int(pts[k][0] * 4), int(pts[k][1] * 4)), (int(pts[k + 1][0] * 4), int(pts[k + 1][1] * 4)), 1.0, th, cv2.LINE_AA, 2)
    cv2.circle(lay, (int(pts[-1][0] * 4), int(pts[-1][1] * 4)), 13 * 4, 1.0, -1, cv2.LINE_AA, 2)
    r = np.random.default_rng(fi)
    for _ in range(14):
        s = r.uniform(0.3, 1.0); p = pts[int(s * n)]
        cv2.circle(lay, (int((p[0] + r.normal(0, 9)) * 4), int((p[1] + r.normal(0, 9)) * 4)), int(r.uniform(1.5, 4) * 4), 0.8, -1, cv2.LINE_AA, 2)
    g = cv2.GaussianBlur(lay, (0, 0), 9)
    img += g[..., None] * np.array(AQUA, np.float32) * 0.45
    img[:] = img * (1 - lay[..., None] * 0.95) + np.array(AQUA, np.float32) * lay[..., None] * 0.95
    core = cv2.erode(lay, np.ones((3, 3), np.uint8)); img += core[..., None] * 40
    p = pts[-1]; cv2.circle(img, (int((p[0] - 4) * 4), int((p[1] - 4) * 4)), 4 * 4, (255, 255, 255), -1, cv2.LINE_AA, 2)

def splash(img, x, y, age, big=1.0):
    if age < 0 or age > 1.4: return
    for k in range(3):
        a_ = age - k * 0.16
        if a_ < 0: continue
        rr = 20 + 260 * a_ * big; al = max(0, 1 - a_ / 1.1) * 0.8
        cv2.ellipse(img, (int(x * 4), int(y * 4)), (int(rr * 4), int(rr * 0.18 * 4)), 0, 0, 360, tuple(c_ * al + 0.0 for c_ in AQUA), 3 * 4 // 4 + 2, cv2.LINE_AA, 2)
    r = np.random.default_rng(int(x))
    for _ in range(16):
        vx, vy = r.normal(0, 160) * big, -r.uniform(200, 520) * big
        px, py = x + vx * age, y + vy * age + 900 * age * age
        if py < y + 4:
            cv2.circle(img, (int(px * 4), int(py * 4)), int(r.uniform(3, 7) * 4), AQUA, -1, cv2.LINE_AA, 2)

# ---------------- world ----------------
FISH0 = (180, 1100, 28)       # x, y, angle (deg, ccw) — snout breaks the surface
def world(t, st):
    img = BG.copy()
    # moving shafts + specks underwater
    off = int((t * 22) % W)
    sh = SH[:, off:off + W]
    img[WL:] += sh[..., None] * np.array((60, 90, 70), np.float32) * (0.75 + 0.25 * math.sin(t * 0.9))
    for k in range(len(SPECK)):
        sx = (SPECK[k, 0] * W + t * 10 * (SPECK[k, 2] - 0.5)) % W
        sy = WL + 20 + ((SPECK[k, 1] * (H - WL - 40) - t * 8 * SPECK[k, 3]) % (H - WL - 40))
        b = 40 + 80 * SPECK[k, 3]
        cv2.circle(img, (int(sx * 4), int(sy * 4)), int((1 + 2 * SPECK[k, 2]) * 4), (b * 0.8, b, b * 0.9), -1, cv2.LINE_AA, 2)
    # leaf + bug
    lx, ly = leaf_sway(t)
    lrgb, lal = leaf_sprite(); blit(img, lrgb, lal, 660 - 225 + lx, 742 - 56 + ly)
    if st.get("tag"): st["tag"](img, lx, ly)
    if st.get("bug", True):
        bx, by, br = st.get("bugpos", (BUGX + lx, BUGY + ly, 0))
        draw_bug(img, bx, by, br)
    # fish
    fx, fy, fa = st.get("fish", FISH0)
    draw_fish(img, fx, fy, fa, t)
    # surface: meniscus band, ripple shimmer, darker underside
    wy = WL + 3 * np.sin(_wx / 38 + t * 2.2) + 2 * np.sin(_wx / 13 - t * 3.1)
    for x in range(0, W, 2):
        y0 = int(wy[x])
        img[y0 - 2:y0 + 1, x:x + 2] = img[y0 - 2:y0 + 1, x:x + 2] * 0.3 + np.array((245, 250, 236), np.float32) * 0.7
        img[y0 + 1:y0 + 10, x:x + 2] = img[y0 + 1:y0 + 10, x:x + 2] * 0.75 + np.array((120, 200, 186), np.float32) * 0.25
    if st.get("jet"):
        jet(img, *st["jet"], fi=st.get("fi", 0))
    if st.get("splash"): splash(img, *st["splash"])
    return img

# ---------------- scope ----------------
def scope(img, cx, cy, r_, z, a, t, lock=1.0, rng_txt=None):
    if a <= 0.01: return img
    out = img.copy()
    # magnified window
    if z > 1.01:
        R = int(r_) + 4
        x0, y0 = int(cx - R), int(cy - R)
        sw = int(2 * R / z); sx0, sy0 = int(cx - sw / 2), int(cy - sw / 2)
        pad = np.pad(img, ((300, 300), (300, 300), (0, 0)), mode="edge")
        crop = pad[sy0 + 300:sy0 + 300 + sw, sx0 + 300:sx0 + 300 + sw]
        zoom = cv2.resize(crop, (2 * R, 2 * R), interpolation=cv2.INTER_LINEAR)
        X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + 2 * R), min(H, y0 + 2 * R)
        dist = np.hypot(_gx[Y0:Y1, X0:X1] - cx, _gy[Y0:Y1, X0:X1] - cy)
        m = np.clip((r_ - dist) / 2.0, 0, 1)[..., None] * a
        out[Y0:Y1, X0:X1] = out[Y0:Y1, X0:X1] * (1 - m) + zoom[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] * m
    dist = np.hypot(_gx - cx, _gy - cy)
    outside = np.clip((dist - r_) / 3.0, 0, 1)
    rim = np.exp(-((dist - r_) / 10.0) ** 2)
    inner = np.clip(1 - (r_ - dist) / 60.0, 0, 1) * (dist < r_)
    out *= (1 - (outside * 0.3 + inner * 0.22) * a)[..., None]
    out -= (rim * 60 * a)[..., None]
    img = img * (1 - a) + out * a if a < 1 else out
    # reticle
    c = tuple(v * a for v in ORANGE); c2 = tuple(v * a for v in CREAM)
    def L(p, q, col=c, th=3): cv2.line(img, (int(p[0] * 4), int(p[1] * 4)), (int(q[0] * 4), int(q[1] * 4)), col, th, cv2.LINE_AA, 2)
    gap = 26
    L((cx - r_ + 8, cy), (cx - gap, cy)); L((cx + gap, cy), (cx + r_ - 8, cy))
    L((cx, cy - r_ + 8), (cx, cy - gap)); L((cx, cy + gap), (cx, cy + r_ - 8))
    for k in range(1, 6):
        d_ = k * r_ / 6; s_ = 10 if k % 2 == 0 else 6
        for sgn in (-1, 1):
            L((cx + sgn * d_, cy - s_), (cx + sgn * d_, cy + s_)); L((cx - s_, cy + sgn * d_), (cx + s_, cy + sgn * d_))
    for sgn in (-1, 1):   # heavy posts
        L((cx + sgn * (r_ - 6), cy), (cx + sgn * (r_ * 0.72), cy), c, 9); L((cx, cy + r_ - 6), (cx, cy + r_ * 0.72), c, 9)
    cv2.circle(img, (int(cx * 4), int(cy * 4)), int(r_ * 4), c2, 4, cv2.LINE_AA, 2)
    if lock > 0:
        rr = gap + 10 + 50 * (1 - eout(lock))
        for q in range(4):
            a0 = q * 90 + 20 + 40 * (1 - lock)
            cv2.ellipse(img, (int(cx * 4), int(cy * 4)), (int(rr * 4), int(rr * 4)), 0, a0, a0 + 50, c, 3 * 4 // 2, cv2.LINE_AA, 2)
    return img

# ---------------- HUD ----------------
def hud(img, t, status, rng_v=None, col=ORANGE):
    img[40:128] = img[40:128] * 0.45 + np.array(DEEP, np.float32) * 0.45
    cv2.line(img, (40 * 4, 128 * 4), (1040 * 4, 128 * 4), tuple(v * 0.8 for v in col), 4, cv2.LINE_AA, 2)
    put(img, txt_spr("FIELD SCOPE  ·  MANGROVE RIVER", "M", 28, CREAM), 330, 70, shadow=0)
    tc = f"T+{int(t // 60):02d}:{t % 60:05.2f}"
    put(img, txt_spr(tc, "M", 28, CREAM), 900, 70, shadow=0)
    put(img, txt_spr(status, "M", 26, col), 330, 104, shadow=0)
    if rng_v is not None: put(img, txt_spr(f"RNG {rng_v:4.2f} M", "M", 26, col), 900, 104, shadow=0)
    # side elevation ladder
    for k in range(-6, 7):
        y = int(1000 + k * 34 + (t * 18) % 34); x = 40
        cv2.line(img, (x * 4, y * 4), ((x + (18 if k % 2 == 0 else 10)) * 4, y * 4), tuple(v * 0.7 for v in CREAM), 4, cv2.LINE_AA, 2)

# ---------------- scenes: state + overlay ----------------
BUG0 = (BUGX, BUGY)
MOUTH0 = fish_mouth(*FISH0)
SCOPE_HOOK = (BUGX, BUGY + 8, 238, 1.7, 1.0)
def lerp_scope(a, b, u): return tuple(a[i] * (1 - u) + b[i] * u for i in range(5))
HOOK_JET = 0.86

def st_hook(lt, ln, t):
    tip = min(1.0, HOOK_JET + 0.14 * seq(lt, 0.0, 0.9)) if lt < 1.0 else 1.0
    hit = lt > 0.9
    s = {"scope": SCOPE_HOOK, "jet": (MOUTH0, BUG0, tip, max(0, tip - 0.75)) if lt < 1.25 else None}
    if hit:
        a = lt - 0.9; s["bugpos"] = (BUGX + 40 * a, BUGY + 200 * a * a + 60 * a, 160 * a)
        s["splash"] = None
    return s
def ov_hook(img, lt, ln, fi):
    title(img, "THIS FISH SNIPES", 128, 540, 250, lt, -1, CREAM)
    title(img, "BUGS WITH WATER", 140, 540, 400, lt, -1, ORANGE)

def st_tease(lt, ln, t):
    w = 10 * math.sin(lt * 7) * (1 - seq(lt, 0.8, 0.6))
    return {"scope": (BUGX + w, BUGY + 8 + w * 0.5, 238, 1.7, 1.0)}
def ov_tease(img, lt, ln, fi):
    title(img, "IT BEATS A TRICK", 120, 540, 250, lt, 0.0, CREAM)
    title(img, "THAT FOOLS YOUR EYES", 120, 540, 390, lt, kw(ln, "fools") - 0.1, ORANGE)
    u = seq(lt, kw(ln, "eyes") - 0.1, 0.25)
    if u > 0:   # double-image wobble = foreshadows the refraction trick
        draw_bug(img, BUGX + 30 + 8 * math.sin(lt * 9), BUGY - 46, 0, 0.55 * u, RED, ghost=True)
        tag(img, "IMAGE ≠ TARGET?", 540, 1160, RED, lt, kw(ln, "eyes"))

SCOPE_SPOT0 = (880, 470, 238, 1.7, 1.0)
def st_spot(lt, ln, t):
    tl = kw(ln, "leaf") - 0.3
    u = ease(seq(lt, 0.15, max(0.4, tl - 0.15)))
    sc = lerp_scope(SCOPE_SPOT0, SCOPE_HOOK, u)
    sc = (sc[0] + 6 * math.sin(lt * 3), sc[1] + 4 * math.cos(lt * 2.4)) + sc[2:]
    return {"scope": sc, "lock": seq(lt, tl + 0.2, 0.25)}
def ov_spot(img, lt, ln, fi):
    tl = kw(ln, "leaf") - 0.3
    title(img, "TARGET ON A LEAF", 116, 540, 260, lt, tl + 0.2, CREAM)
    tag(img, "SCANNING...", 540, 1180, CREAM, lt, 0.1, a_=1 - seq(lt, tl + 0.1, 0.1))
    tag(img, "TARGET ACQUIRED", 540, 1180, LIME, lt, tl + 0.2)
    tag(img, "SHOOTER: ARCHERFISH", 540, 1290, ORANGE, lt, kw(ln, "archerfish"))

SCOPE_WIDE = (520, 860, 440, 1.0, 1.0)
def st_shot(lt, ln, t):
    ts = kw(ln, "spits") - 0.1
    u = ease(seq(lt, 0.0, 0.5))
    sc = lerp_scope(SCOPE_HOOK, SCOPE_WIDE, u)
    tip = eout(seq(lt, ts, 0.55))
    s = {"scope": sc, "lock": 1.0, "jet": (MOUTH0, BUG0, tip, max(0.0, tip - 0.8) * (tip < 1)) if lt > ts else None}
    if tip >= 1:
        s["jet"] = (MOUTH0, BUG0, 1.0, 0.0)
    return s
def ov_shot(img, lt, ln, fi):
    ts = kw(ln, "spits") - 0.1
    title(img, "UP TO ~2 METERS", 130, 540, 260, lt, kw(ln, "two") - 0.1, ORANGE)
    u = eout(seq(lt, ts, 0.55)); k = 0
    # trajectory ticks along the arc
    for s_ in np.linspace(0.1, 0.9, 9):
        if s_ > u: break
        p = arc_pt(MOUTH0, BUG0, s_, 110); k += 1
        cv2.circle(img, (int(p[0] * 4), int((p[1] - 34) * 4)), 4 * 4, ORANGE, -1, cv2.LINE_AA, 2)
    if lt > ts: tag(img, "FIRE", 380, 930, ORANGE, lt, ts)

def st_fall(lt, ln, t):
    a = max(0.0, lt - 0.05)
    by = BUGY + 60 * a + 700 * a * a; bx = BUGX + 30 * a
    land = by >= WL
    ta = (math.sqrt(60 ** 2 + 4 * 700 * (WL - BUGY)) - 60) / 1400 + 0.05
    s = {"scope": lerp_scope(SCOPE_WIDE, (BUGX + 30, 960, 300, 1.35, 1.0), ease(seq(lt, 0.0, 0.6))), "lock": 1.0}
    if not land: s["bugpos"] = (bx, by, 260 * a)
    else: s["bug"] = False; s["splash"] = (BUGX + 30 * ta, WL, lt - ta, 0.8)
    g = ease(seq(lt, ta + 0.1, 0.5))
    s["fish"] = (FISH0[0] + (BUGX + 30 * ta - 150 - FISH0[0]) * g, FISH0[1] - 10 * g, FISH0[2] * (1 - g) + 12 * g)
    s["_ta"] = ta
    return s
def ov_fall(img, lt, ln, fi):
    title(img, "KNOCKED OFF!", 140, 540, 260, lt, kw(ln, "knocked") - 0.1, CREAM)
    title(img, "DINNER.", 150, 540, 410, lt, kw(ln, "dinner") - 0.05, ORANGE)
    tag(img, "HIT", 540, 1260, LIME, lt, 0.05)

def refr(E, B, n=1.333):
    """Point P on the surface where the ray from bug B (air) reaches eye E (water)."""
    lo, hi = min(E[0], B[0]), max(E[0], B[0])
    for _ in range(50):
        px = (lo + hi) / 2
        sa = (B[0] - px) / math.hypot(B[0] - px, WL - B[1]); sw = (px - E[0]) / math.hypot(px - E[0], E[1] - WL)
        if sa - n * sw > 0: lo = px
        else: hi = px
    return (lo + hi) / 2, WL
FISHB = (330, 1210, 40)
def st_bend(lt, ln, t):
    return {"scope": (BUGX, BUGY, 120, 1.0, 0.0), "fish": FISHB}
def ov_bend(img, lt, ln, fi):
    E = fish_eye(*FISHB); P = refr(E, BUG0)
    d = (P[0] - E[0], P[1] - E[1]); L0 = math.hypot(*d); Lb = math.hypot(BUG0[0] - P[0], BUG0[1] - P[1])
    G = (P[0] + d[0] / L0 * Lb * 1.0, P[1] + d[1] / L0 * Lb * 1.0)
    t1 = kw(ln, "bends") - 0.1; t2 = kw(ln, "looks") - 0.25; t3 = kw(ln, "aims") - 0.15
    title(img, "WATER BENDS LIGHT", 120, 540, 250, lt, 0.0, CREAM)
    u = eout(seq(lt, t1, 0.5))
    if u > 0:
        Q1 = (BUG0[0] + (P[0] - BUG0[0]) * min(1, u * 2), BUG0[1] + (P[1] - BUG0[1]) * min(1, u * 2))
        aaline(img, BUG0, Q1, LIME, 5)
        if u > 0.5:
            v = (u - 0.5) * 2; aaline(img, P, (P[0] + (E[0] - P[0]) * v, P[1] + (E[1] - P[1]) * v), LIME, 5)
        cv2.circle(img, (int(P[0] * 4), int(P[1] * 4)), 8 * 4, CREAM, -1, cv2.LINE_AA, 2)
    g = seq(lt, t2 - 0.4, 0.5)
    if g > 0:
        dashed(img, P, (P[0] + (G[0] - P[0]) * g, P[1] + (G[1] - P[1]) * g), RED, 4)
        draw_bug(img, G[0], G[1], 0, 0.7 * g, RED, ghost=True)
        tag(img, "WHERE IT LOOKS", G[0] - 20, G[1] - 80, RED, lt, t2 - 0.1, size=28)
    tag(img, "WHERE IT IS", BUG0[0] + 200, BUG0[1] + 120, LIME, lt, t2 + 0.2, size=28)
    # reticle slides from ghost to real
    if lt > t3 - 0.6:
        m_ = ease(seq(lt, t3, 0.6)); cx = G[0] + (BUG0[0] - G[0]) * m_; cy = G[1] + (BUG0[1] - G[1]) * m_
        img[:] = scope(img, cx, cy, 90, 1.0, min(1, seq(lt, t3 - 0.6, 0.3)), lt, lock=seq(lt, t3 + 0.6, 0.25))
        if m_ >= 1: tag(img, "AIM CORRECTED", 540, 1440, LIME, lt, t3 + 0.6)
    title(img, "IT AIMS FOR THE REAL ONE", 104, 540, 380, lt, t3 - 0.1, ORANGE)

# slow-motion drops: released faster and faster so they all arrive together at the target
SM_C = (540, 760); SM_R = 380
def st_blob(lt, ln, t):
    return {"scope": (SM_C[0], SM_C[1], SM_R, 1.0, 1.0), "lock": 0.0}
def ov_blob(img, lt, ln, fi):
    cx, cy = SM_C
    dist = np.hypot(_gx[cy - SM_R:cy + SM_R, cx - SM_R:cx + SM_R] - cx, _gy[cy - SM_R:cy + SM_R, cx - SM_R:cx + SM_R] - cy)
    m = np.clip((SM_R - 4 - dist) / 2, 0, 1)[..., None]
    reg = img[cy - SM_R:cy + SM_R, cx - SM_R:cx + SM_R]
    reg[:] = reg * (1 - m * 0.86) + np.array((8, 34, 38), np.float32) * m * 0.86
    for k in range(-6, 7):   # slow-mo grid
        x = cx + k * 56
        cv2.line(img, (x * 4, (cy - 250) * 4), (x * 4, (cy + 250) * 4), (30, 70, 70), 4, cv2.LINE_AA, 2)
    put(img, txt_spr("SLOW MOTION", "M", 28, CREAM), cx, cy - 300, shadow=0)
    # drops
    X0, X1, Y = cx - 300, cx + 250, cy + 40
    T0 = 0.35; Ttot = max(2.0, kw(ln, "hits") - T0 + 0.05)
    p = (lt - T0) / Ttot
    field = np.zeros((2 * SM_R, 2 * SM_R), np.float32)
    N = 12; merged = p >= 1.0
    for i in range(N):
        ti = i / N * 0.55          # release time (fraction)
        if p < ti: continue
        s = min(1.0, (p - ti) / (1.0 - ti)) ** 1.0
        x = X0 + (X1 - X0) * s; y = Y - 50 * math.sin(math.pi * s) * 0.4
        rr = 9 + 3 * (i % 3 == 0) + 3 * s
        gx0, gy0 = int(x - cx + SM_R), int(y - cy + SM_R)
        cv2.circle(field, (gx0 * 4, gy0 * 4), int(rr * 4), 1.0, -1, cv2.LINE_AA, 2)
    if p > 0:
        field = cv2.GaussianBlur(field, (0, 0), 5)
        blob = np.clip((field - 0.3) * 8, 0, 1)[..., None] * m
        reg = img[cy - SM_R:cy + SM_R, cx - SM_R:cx + SM_R]
        reg[:] = reg * (1 - blob) + np.array(AQUA, np.float32) * blob
        reg += cv2.GaussianBlur(blob[..., 0], (0, 0), 8)[..., None] * np.array(AQUA, np.float32) * 0.3
        if p < 0.9:
            tipx = X0 + (X1 - X0) * min(1, p); tail_s = max(0, (p - 0.55) / 0.45) if p > 0.55 else 0
            tag(img, "TIP", tipx, Y - 90, CREAM, lt, T0, size=26)
            tag(img, "TAIL: FASTER", X0 + (X1 - X0) * tail_s + 60, Y + 110, ORANGE, lt, T0 + 0.4, size=26)
    # target
    draw_bug(img, X1 + 70, Y - 10, 0 if not merged else 40 * min(1, (p - 1) * 6))
    if merged:
        tag(img, "ALL AT ONCE!", cx, cy + 250, LIME, lt, T0 + Ttot)
        splash(img, X1 + 40, Y, (p - 1) * Ttot, 0.4)
    title(img, "THE BACK CATCHES", 116, 540, 250, lt, 0.0, CREAM)
    title(img, "UP WITH THE FRONT", 116, 540, 1260, lt, kw(ln, "front") - 0.1, ORANGE)

def end_tag(lt, ln):
    def f(img, lx, ly):
        t_hit = wt(ln, 2) - 0.25
        u = seq(lt, t_hit, 0.5)
        # FAKE tag hangs from the leaf, gets knocked down
        fx, fy = BUGX + lx, BUGY + 70 + ly
        if u < 1:
            put(img, txt_spr("FAKE", "A", 96, RED), fx + 60 * u, fy + 900 * u * u, a=1 - u, sc=1 - 0.2 * u)
        g = seq(lt, t_hit + 0.1, 0.35)
        if g > 0:
            sw = 14 * math.sin(lt * 6) * (1 - g) * 2
            put(img, txt_spr("TRUE", "A", 110, LIME), fx + sw, fy - 10 * (1 - back(g)), a=min(1, g * 2), sc=0.7 + 0.3 * back(g))
    return f
def st_end(lt, ln, t):
    t_hit = wt(ln, 2) - 0.25
    tip = eout(seq(lt, t_hit - 0.35, 0.35))
    s = {"scope": lerp_scope((BUGX, BUGY + 70, 260, 1.5, 1.0), SCOPE_HOOK, ease(seq(lt, dur(ln) - 0.9, 0.5))), "lock": 1.0,
         "bug": False, "tag": end_tag(lt, ln)}
    if 0 < tip and lt < t_hit + 0.3: s["jet"] = (MOUTH0, (BUGX, BUGY + 70), tip, max(0, tip - 0.7))
    return s
def ov_end(img, lt, ln, fi):
    title(img, "SOUNDS FAKE?", 140, 540, 250, lt, 0.0, CREAM)
    title(img, "IT'S TRUE.", 150, 540, 400, lt, wt(ln, 2) - 0.05, LIME)
    title(img, "FOLLOW FOR MORE", 84, 540, 1250, lt, wt(ln, 4) - 0.1, CREAM)

SCN = {"hook": (st_hook, ov_hook, "LOCKED  ·  WIND 0.4"), "tease": (st_tease, ov_tease, "LOCKED  ·  CHECK IMAGE"),
       "spot": (st_spot, ov_spot, "SEARCHING CANOPY"), "shot": (st_shot, ov_shot, "TRAJECTORY  ·  ARC"),
       "fall": (st_fall, ov_fall, "IMPACT CONFIRMED"), "bend": (st_bend, ov_bend, "REFRACTION  ·  n = 1.33"),
       "blob": (st_blob, ov_blob, "JET PROFILE"), "end": (st_end, ov_end, "VERIFIED")}

# ---------------- music ----------------
n_ = int(total * SR); music = np.zeros(n_, np.float32); rngm = np.random.default_rng(104)
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def marimba(at, m_, g=0.04, d=0.9):
    x = np.arange(int(d * SR)) / SR; f = mf(m_)
    s = (np.sin(2 * np.pi * f * x) * np.exp(-x * 6) + 0.25 * np.sin(2 * np.pi * f * 3.9 * x) * np.exp(-x * 22) + 0.1 * np.sin(2 * np.pi * f * 9.2 * x) * np.exp(-x * 50))
    place(music, at, (s * np.minimum(1, x * 900)).astype(np.float32), g)
def bass(at, m_, g=0.05, d=0.5):
    x = np.arange(int(d * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * mf(m_) * x) * np.exp(-x * 5) * np.minimum(1, x * 300)).astype(np.float32), g)
def shaker(at, g=0.012):
    x = np.arange(int(0.06 * SR)) / SR; nz = rngm.normal(0, 1, len(x))
    nz = nz - np.convolve(nz, np.ones(4) / 4, mode="same")
    place(music, at, (nz * np.exp(-x * 60)).astype(np.float32), g)
def plink(at, f=1800, g=0.04):
    x = np.arange(int(0.18 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (f + 1400 * x / 0.18) * x) * np.exp(-x * 30)).astype(np.float32), g)
def squirt(at, g=0.18, d=0.45):
    x = np.arange(int(d * SR)) / SR; nz = rngm.normal(0, 1, len(x))
    nz = np.convolve(nz, np.ones(3) / 3, mode="same")
    env = np.minimum(1, x / 0.02) * np.exp(-x * 7)
    place(music, at, (nz * env * 0.6 + np.sin(2 * np.pi * (500 + 900 * x / d) * x) * env * 0.3).astype(np.float32), g)
def splashs(at, g=0.25):
    x = np.arange(int(0.7 * SR)) / SR; nz = rngm.normal(0, 1, len(x))
    nz = np.convolve(nz, np.ones(5) / 5, mode="same")
    place(music, at, (nz * np.exp(-x * 6) * np.minimum(1, x * 200)).astype(np.float32), g)
    for k in range(5): plink(at + 0.1 + k * 0.07, 1500 + 300 * k, 0.03)
BPM = 100; Q = 60 / BPM
PROG = [(43, [67, 71, 74, 79]), (40, [64, 67, 71, 76]), (36, [64, 67, 72, 76]), (38, [62, 66, 69, 74])]   # G Em C D
b = 0
while b * Q * 4 < total:
    root, ch = PROG[b % 4]; t0 = b * Q * 4
    bass(t0, root, 0.06); bass(t0 + Q * 2.5, root + 7, 0.04)
    pat = [0, 2, 1, 3, 2, 1, 3, 2]
    for j in range(8):
        tj = t0 + j * Q / 2
        if tj < total - 0.3: marimba(tj + (0.02 if j % 2 else 0), ch[pat[j]] + (12 if j == 5 else 0), 0.03 if j % 2 == 0 else 0.022)
    for j in range(16):
        tj = t0 + j * Q / 4
        if tj < total - 0.2: shaker(tj, 0.014 if j % 4 == 2 else 0.007)
    b += 1
hook_hit(music, 0.3)
splashs(0.92, 0.12)
for i, ln in enumerate(LINES):
    if i > 0: whoosh(music, ln["_s"], 0.08, 0.3); plink(ln["_s"], 2400, 0.025)
sh_ = SC["shot"]; squirt(sh_["_s"] + kw(sh_, "spits") - 0.1)
fa_ = SC["fall"]; ta_ = st_fall(5.0, fa_, 0)["_ta"]; splashs(fa_["_s"] + ta_)
bl = SC["blob"]; Tt = max(2.0, kw(bl, "hits") - 0.35 + 0.05)
for i in range(12): plink(bl["_s"] + 0.35 + i / 12 * 0.55 * Tt, 1200 + 90 * i, 0.02)
splashs(bl["_s"] + 0.35 + Tt, 0.18)
bd = SC["bend"]; marimba(bd["_s"] + kw(bd, "aims") + 0.6, 79, 0.05); marimba(bd["_s"] + kw(bd, "aims") + 0.66, 83, 0.05)
en = SC["end"]; th_ = en["_s"] + wt(en, 2) - 0.25
squirt(th_ - 0.35, 0.14); splashs(th_, 0.12)
for j, m_ in enumerate((67, 71, 74, 79, 83)): marimba(th_ + 0.1 + j * 0.06, m_, 0.05)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
_CW = {}
def cap_word(wd, size):
    k = (wd, size)
    if k not in _CW:
        f = font("A", size); tw = f.getlength(wd); pad = 12
        im = Image.new("L", (int(tw + 2 * pad), int(size * 1.5 + 2 * pad)), 0)
        ImageDraw.Draw(im).text((pad, pad + size * 0.75), wd, font=f, fill=255, anchor="lm")
        _CW[k] = (np.asarray(im).astype(np.float32) / 255, int(tw), pad)
    return _CW[k]
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 84
    def width(sz): return sum(cap_word(w_, sz)[1] for w_ in ws) + 22 * (len(ws) - 1)
    while width(size) > 880 and size > 50: size -= 4
    tw = width(size)
    x0, x1 = int((W - tw) / 2 - 40), int((W + tw) / 2 + 40); y0, y1 = int(CAP_Y - size * 0.8), int(CAP_Y + size * 0.8)
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * 0.15 + np.array(DEEP, np.float32) * 0.8
    for (px, py, sx, sy) in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
        cv2.line(img, (px, py), (px + sx * 24, py), ORANGE, 4); cv2.line(img, (px, py), (px, py + sy * 24), ORANGE, 4)
    x = (W - tw) / 2
    for i, w_ in zip(g, ws):
        m, tw_, pad = cap_word(w_, size); act = words[i][1] <= t < words[i][2]
        h, w = m.shape; xx0, yy0 = int(x - pad), int(CAP_Y - h / 2)
        col = np.array(ORANGE if act else CREAM, np.float32)
        img[yy0:yy0 + h, xx0:xx0 + w] = img[yy0:yy0 + h, xx0:xx0 + w] * (1 - m[..., None]) + col * m[..., None]
        x += tw_ + 22

# ---------------- frame ----------------
TR = 0.32
def state_at(ln, lt, t, fi):
    st = SCN[ln["scene"]["type"]][0](lt, ln, t); st["fi"] = fi; return st
def frame_img(t, fi):
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    st = state_at(ln, lt, t, fi)
    sc = st["scope"]
    if i > 0 and lt < TR:   # scope glides from the previous scene's last position
        prev = LINES[i - 1]; pst = state_at(prev, dur(prev), t, fi)
        sc = lerp_scope(pst["scope"], sc, ease(lt / TR))
    img = world(t, st)
    img = scope(img, *sc, t, lock=st.get("lock", 1.0))
    img[:600] *= (1 - 0.32 * np.clip(1 - _gy[:600, :1, None] / 600, 0, 1))   # keep titles readable
    SCN[ln["scene"]["type"]][1](img, lt, ln, fi)
    if i > 0 and lt < TR:   # refocus pulse
        k = math.sin(math.pi * lt / TR)
        sm = cv2.resize(cv2.resize(img, (W // 6, H // 6), interpolation=cv2.INTER_AREA), (W, H), interpolation=cv2.INTER_LINEAR)
        img = img * (1 - 0.7 * k) + sm * 0.7 * k
    rv = None
    if ln["scene"]["type"] == "shot":
        ts = kw(ln, "spits") - 0.1; rv = 2.0 * eout(seq(lt, ts, 0.55))
    hud(img, t, SCN[ln["scene"]["type"]][2], rv)
    caption(img, t)
    img = img * VIG + GRAIN
    x1 = int(60 + 960 * min(1.0, t / total))
    img[1884:1890, 60:1020] = img[1884:1890, 60:1020] * 0.5 + 30
    if x1 > 60:
        img[1884:1890, 60:x1] = np.array(ORANGE, np.float32) * 0.95
        glow(img, x1, 1887, 6, AQUA, 0.9)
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
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
