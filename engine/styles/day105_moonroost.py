"""Day 105 — MOON-ROOST style (vampire bats share dinner with hungry friends).
Gothic-cute storybook night, unlike every earlier look:
- stage: plum-to-violet night sky with twinkling four-point sparkles, a huge pale moon (soft craters, halo) behind the
  roost, slow lavender clouds drifting across it, a castle silhouette (pointed turrets, crenellations, warm flickering
  arched windows) on dark rolling hills;
- characters: plush cartoon vampire bats drawn as flat shapes with a thick ink-plum outline — round body, big shiny eyes,
  pink blush, tiny white fangs, scalloped wings; a HANGING pose (upside down from a twisted branch, wings wrapped like a
  cape, face kept upright) whose body grows plump when fed, and a FLYING pose with flapping wings; moods happy / sad;
- the shared meal is shown family-safe as a glossy pink HEART DROP that arcs from one bat's mouth to the other's,
  with heart meters (three little hearts) that fill or drain;
- type: Fredoka Bold sticker titles (thick plum outline, deep purple drop shadow, springy pop-in) + Cinzel Decorative
  chapter headings "~ The Hungry Nights ~" like a storybook;
- cuts: a BAT-SWARM WIPE — a scalloped dark band full of flapping bat silhouettes sweeps across the frame;
- captions: cream pill, plum text, active word white on a pink pill; progress: lavender line with a pink heart head;
- ending: a gothic arched-window plaque whose slider knob is a little bat face, track fills pink with hearts FAKE -> TRUE,
  then the frame dissolves back into the hook.
Music: original spooky-cute waltz in A minor (celesta/music-box plucks, pizzicato bass, soft organ pad), bat squeaks,
heart pops, a chime when the heart lands.
Usage: python3 engine/styles/day105_moonroost.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

CREAM = (255, 243, 214); PINK = (255, 98, 160); PINK2 = (255, 160, 200); LAV = (201, 167, 255)
PLUM = (30, 14, 50); INKC = (22, 9, 36); VIOLET = (92, 46, 140); GOLD = (255, 206, 110); GREY = (150, 132, 175)
BATC = (66, 44, 96); BELLY = (112, 84, 150); EARIN = (240, 130, 175)
CAP_Y = 1618

FONTFILE = {"F": "Fredoka.ttf", "C": "CinzelDecorative-Bold.ttf"}
_F = {}
def font(kind, s, wgt=700):
    k = (kind, int(s), wgt)
    if k not in _F:
        f = ImageFont.truetype(os.path.join(FONTS, FONTFILE[kind]), int(s))
        if kind == "F": f.set_variation_by_axes([wgt, 100])
        _F[k] = f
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

# ---------------- stage: sky, moon, castle ----------------
rng0 = np.random.default_rng(105)
_yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
SKY = (np.array((20, 8, 38), np.float32) * (1 - _yy) + np.array((74, 34, 112), np.float32) * _yy ** 1.3) * np.ones((1, W, 1), np.float32)
_gy, _gx = np.mgrid[0:H, 0:W].astype(np.float32)
MX, MY, MR = 540, 1130, 330
_d = np.sqrt((_gx - MX) ** 2 + (_gy - MY) ** 2)
SKY += (np.exp(-np.maximum(_d - MR, 0) / 170) * 60)[..., None] * np.array((0.85, 0.7, 1.0), np.float32)
moon_a = np.clip(MR - _d + 1, 0, 1)
# moon surface: cream with soft shading + craters
_n = cv2.GaussianBlur(rng0.normal(0, 1, (H // 8, W // 8)).astype(np.float32), (0, 0), 2.5)
_n = cv2.resize(_n, (W, H)) * 30
shade = 1 - 0.12 * np.clip(((_gx - MX + 120) ** 2 + (_gy - MY + 120) ** 2) / (MR * 1.6) ** 2, 0, 1)
moon_rgb = (np.array((255, 246, 222), np.float32) * shade[..., None]) + _n[..., None] * np.array((0.3, 0.3, 0.4), np.float32)
for (cx_, cy_, cr_) in ((430, 980, 60), (640, 1060, 38), (520, 1250, 75), (700, 1240, 30), (380, 1150, 28), (610, 900, 24)):
    dd = np.sqrt((_gx - cx_) ** 2 + (_gy - cy_) ** 2)
    crater = np.clip((cr_ - dd) / 6, 0, 1) * 0.08
    moon_rgb *= (1 - crater[..., None] * np.array((0.6, 0.7, 0.4), np.float32))
SKY = SKY * (1 - moon_a[..., None]) + moon_rgb * moon_a[..., None]
del _d, _n, moon_rgb, shade
STARS = [(rng0.uniform(20, W - 20), rng0.uniform(60, 1050), rng0.uniform(1.5, 4.5), rng0.uniform(0, 6.28), rng0.uniform(1, 3)) for _ in range(70)]
STARS = [s for s in STARS if math.hypot(s[0] - MX, s[1] - MY) > MR + 40]
VIG = (1 - 0.4 * np.clip(((_gx - W / 2) / (W * 0.8)) ** 2 + ((_gy - H * 0.5) / (H * 0.68)) ** 2, 0, 1))[..., None]
del _gy, _gx

def castle_layer():
    S = 2; im = Image.new("L", (W * S, H * S), 0); d = ImageDraw.Draw(im); wins = []
    def tower(x, y, w, roof_h, win=True):
        d.rectangle([(x - w / 2) * S, y * S, (x + w / 2) * S, H * S], fill=255)
        d.polygon([((x - w / 2 - 14) * S, y * S), ((x + w / 2 + 14) * S, y * S), (x * S, (y - roof_h) * S)], fill=255)
        d.line([(x * S, (y - roof_h) * S), (x * S, (y - roof_h - 30) * S)], fill=255, width=4 * S)
        d.polygon([(x * S, (y - roof_h - 30) * S), ((x + 26) * S, (y - roof_h - 22) * S), (x * S, (y - roof_h - 14) * S)], fill=255)
        if win:
            for k in range(2):
                wy = y + 40 + k * 70
                if wy < 1530: wins.append((x, wy, 14, 22))
    # main wall with crenellations
    d.rectangle([300 * S, 1480 * S, 790 * S, H * S], fill=255)
    for k in range(13):
        d.rectangle([(300 + k * 38) * S, 1462 * S, (300 + k * 38 + 22) * S, 1480 * S], fill=255)
    tower(240, 1430, 100, 110); tower(850, 1415, 110, 125); tower(545, 1380, 140, 150); tower(415, 1450, 76, 85, False); tower(680, 1445, 76, 90, False)
    wins += [(470, 1515, 12, 20), (620, 1515, 12, 20)]
    a = np.asarray(im.resize((W, H), Image.LANCZOS)).astype(np.float32) / 255
    # hills in front
    im2 = Image.new("L", (W * S, H * S), 0); d2 = ImageDraw.Draw(im2)
    pts = [(x * S, (1555 + 30 * math.sin(x / 170 + 0.6) + 26 * math.sin(x / 63)) * S) for x in range(0, W + 10, 10)]
    d2.polygon(pts + [(W * S, H * S), (0, H * S)], fill=255)
    b = np.asarray(im2.resize((W, H), Image.LANCZOS)).astype(np.float32) / 255
    return a, b, wins
CAS, HILL, WINS = castle_layer()
SKY = SKY * (1 - CAS[..., None]) + np.array((40, 18, 64), np.float32) * CAS[..., None]
for (x, y, w, h) in WINS:
    cv2.ellipse(SKY, (int(x * 4), int((y - h / 2) * 4)), (int(w / 2 * 4), int(w / 2 * 4)), 0, 180, 360, GOLD, -1, cv2.LINE_AA, 2)
    cv2.rectangle(SKY, (int((x - w / 2) * 4), int((y - h / 2) * 4)), (int((x + w / 2) * 4), int((y + h / 2) * 4)), GOLD, -1, cv2.LINE_AA, 2)
SKY = SKY * (1 - HILL[..., None]) + np.array((24, 10, 40), np.float32) * HILL[..., None]
del CAS, HILL

def cloud_spr(w, h, seed):
    r = np.random.default_rng(seed); S = 2; im = Image.new("L", (w * S, h * S), 0); d = ImageDraw.Draw(im)
    d.rounded_rectangle([0.05 * w * S, 0.5 * h * S, 0.95 * w * S, 0.95 * h * S], radius=int(0.22 * h * S), fill=255)
    for k in range(4):
        cx = (0.2 + 0.2 * k) * w; rr = h * r.uniform(0.25, 0.42)
        d.ellipse([(cx - rr) * S, (0.62 * h - rr) * S, (cx + rr) * S, (0.62 * h + rr) * S], fill=255)
    return np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32) / 255
CLOUDS = [(cloud_spr(380, 130, 1), 760, 22, 0.0), (cloud_spr(300, 110, 2), 1080, -16, 500.0), (cloud_spr(260, 90, 3), 600, 12, 300.0)]

def stage(t):
    img = SKY.copy()
    for (sx, sy, r, ph, sp) in STARS:
        b = 0.35 + 0.65 * max(0.0, math.sin(t * sp + ph)) ** 3
        c = tuple(v * b for v in (255, 240, 255))
        L = r * (2.2 + 1.5 * b)
        cv2.line(img, (int((sx - L) * 4), int(sy * 4)), (int((sx + L) * 4), int(sy * 4)), c, 2, cv2.LINE_AA, 2)
        cv2.line(img, (int(sx * 4), int((sy - L) * 4)), (int(sx * 4), int((sy + L) * 4)), c, 2, cv2.LINE_AA, 2)
        cv2.circle(img, (int(sx * 4), int(sy * 4)), int(r * 0.8 * 4), c, -1, cv2.LINE_AA, 2)
    for (cl, y, sp, off) in CLOUDS:
        hh, ww = cl.shape; x = ((off + t * sp) % (W + ww)) - ww
        x0 = int(x); X0, X1 = max(0, x0), min(W, x0 + ww)
        if X1 > X0:
            a = cl[:, X0 - x0:X1 - x0, None] * 0.5
            reg = img[y:y + hh, X0:X1]; reg[:] = reg * (1 - a) + np.array((196, 170, 236), np.float32) * a
    for k, (x, y, w, h) in enumerate(WINS):
        f = 0.6 + 0.4 * math.sin(t * (3 + k) + k * 1.7) * math.sin(t * 7.3 + k)
        glow(img, x, y, 18, (255, 190, 90), 0.25 * f)
    return img

# ---------------- glow, text ----------------
_G = {}
def gk(r):
    r = max(1, int(r))
    if r not in _G:
        R = r * 4; y, x = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
        _G[r] = np.exp(-(x * x + y * y) / (2 * r * r))
    return _G[r]
def glow(img, x, y, r, col, g=1.0):
    if g <= 0.01: return
    k = gk(r); R = k.shape[0] // 2; x0, y0 = int(x) - R, int(y) - R
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + k.shape[1]), min(H, y0 + k.shape[0])
    if X1 <= X0 or Y1 <= Y0: return
    img[Y0:Y1, X0:X1] += k[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None] * np.array(col, np.float32) * g

_SP = {}
def txt_spr(txt, kind, size, col, maxw=980, stroke=None, shadow=True):
    """Sticker text: fill col, thick ink outline, offset purple drop shadow. Returns (rgb, alpha, width)."""
    key = (txt, kind, size, col, maxw, stroke, shadow)
    if key not in _SP:
        s = size
        while font(kind, s).getlength(txt) > maxw and s > 20: s -= 2
        sw = stroke if stroke is not None else max(2, int(s * 0.085))
        f2 = font(kind, 2 * s); pad = sw * 2 + 24
        tw = int(font(kind, s).getlength(txt)) + 2 * pad; th = int(s * 1.35) + 2 * pad + 12
        fill = Image.new("L", (2 * tw, 2 * th), 0); ImageDraw.Draw(fill).text((tw, th), txt, font=f2, fill=255, anchor="mm")
        full = Image.new("L", (2 * tw, 2 * th), 0); ImageDraw.Draw(full).text((tw, th), txt, font=f2, fill=255, anchor="mm", stroke_width=2 * sw, stroke_fill=255)
        fa = np.asarray(fill.resize((tw, th), Image.LANCZOS)).astype(np.float32) / 255
        oa = np.asarray(full.resize((tw, th), Image.LANCZOS)).astype(np.float32) / 255
        rgb = np.ones((th, tw, 3), np.float32) * np.array(INKC, np.float32)
        rgb = rgb * (1 - fa[..., None]) + np.array(col, np.float32) * fa[..., None]
        # glossy highlight on upper half of the letters
        yy = np.linspace(0, 1, th, dtype=np.float32)[:, None]
        hl = np.clip((0.5 - yy) * 2.2, 0, 1) * 0.22
        rgb = rgb + fa[..., None] * hl[..., None] * (255 - np.array(col, np.float32))
        al = oa
        if shadow:
            o = max(4, int(s * 0.07))
            sh = np.zeros_like(oa); sh[o:, :] = oa[:-o, :]
            sh = cv2.GaussianBlur(sh, (0, 0), 1.2)
            rgb = rgb * oa[..., None] + np.array((58, 20, 92), np.float32) * (sh * (1 - oa))[..., None]
            al = np.maximum(oa, sh)
            rgb = rgb / np.maximum(al[..., None], 1e-3)
        _SP[key] = (rgb, al, tw - 2 * pad)
        if len(_SP) > 3000: _SP.clear()
    return _SP[key]
def put(img, spr, cx, cy, a=1.0, sc=1.0, rot=0.0):
    rgb, al, _ = spr
    if a <= 0.01 or sc <= 0.02: return
    if sc != 1.0 or rot:
        hh, ww = al.shape
        M = cv2.getRotationMatrix2D((ww / 2, hh / 2), rot, sc)
        nw, nh = int(ww * max(sc, 1.0) + 40), int(hh * max(sc, 1.0) + 40)
        M[0, 2] += (nw - ww) / 2; M[1, 2] += (nh - hh) / 2
        rgb = cv2.warpAffine(rgb, M, (nw, nh)); al = cv2.warpAffine(al, M, (nw, nh))
    hh, ww = al.shape; x0 = int(round(cx - ww / 2)); y0 = int(round(cy - hh / 2))
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + ww), min(H, y0 + hh)
    if X1 <= X0 or Y1 <= Y0: return
    sl = (slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0)); reg = img[Y0:Y1, X0:X1]
    aa = al[sl][..., None] * a
    reg[:] = reg * (1 - aa) + rgb[sl] * aa
def title(img, txt, size, cx, cy, lt, at, col=CREAM, maxw=980, wob=True):
    """Springy pop-in title; at <= -1 means fully drawn from frame 0."""
    if at > -1 and lt < at: return
    u = seq(lt, at, 0.38) if at > -1 else 1.0
    sc = back(u, 2.2) if u < 1 else 1.0
    rot = (1 - u) * -6 + (0.8 * math.sin(lt * 2.2 + cy) if wob else 0)
    put(img, txt_spr(txt, "F", size, col, maxw), cx, cy + 3 * math.sin(lt * 2 + cx * 0.01), a=min(1, u * 3), sc=sc, rot=rot)
def chapter(img, txt, lt, first=False):
    a = 1.0 if first else seq(lt, 0.0, 0.3)
    sp = txt_spr(txt, "C", 44, LAV, 900, stroke=3, shadow=False); w = sp[2]
    put(img, sp, 540, 205, a=a)
    for side in (-1, 1):
        x0 = 540 + side * (w / 2 + 30); x1 = x0 + side * 90 * eout(a)
        cv2.line(img, (int(x0 * 4), 205 * 4), (int(x1 * 4), 205 * 4), LAV, 3, cv2.LINE_AA, 2)
        cv2.circle(img, (int(x1 * 4), 205 * 4), 6 * 4, PINK, -1, cv2.LINE_AA, 2)
CHAP = {"hook": "~ A Night at the Roost ~", "tease": "~ A Little Secret ~", "nightly": "~ Dinner Time ~",
        "starve": "~ The Hungry Nights ~", "share": "~ Sharing ~", "friends": "~ The Roost ~",
        "payoff": "~ The Sweet Part ~", "end": "~ The End? ~"}

def plaque(img, txt, cx, cy, col, lt, at, size=40, tcol=INKC):
    u = seq(lt, at, 0.3)
    if u <= 0: return
    sp = txt_spr(txt, "F", size, tcol, 900, stroke=0, shadow=False); w = sp[2] + 50; h = int(size * 1.5)
    sc = back(u, 2.0)
    S = 2; im = Image.new("RGBA", ((w + 12) * S, (h + 16) * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([3 * S, 9 * S, (w + 3) * S, (h + 9) * S], radius=h * S // 2, fill=(58, 20, 92, 255))
    d.rounded_rectangle([3 * S, 3 * S, (w + 3) * S, (h + 3) * S], radius=h * S // 2, fill=col + (255,), outline=INKC + (255,), width=4 * S)
    im = np.asarray(im.resize((w + 12, h + 16), Image.LANCZOS)).astype(np.float32)
    spr = (im[..., :3], im[..., 3] / 255, w)
    put(img, spr, cx, cy, a=min(1, u * 3), sc=sc)
    put(img, sp, cx, cy - 3, a=min(1, u * 3), sc=sc)

# ---------------- characters ----------------
def heart_pts(cx, cy, s, n=48):
    tt = np.linspace(0, 2 * np.pi, n)
    hx = 16 * np.sin(tt) ** 3; hy = -(13 * np.cos(tt) - 5 * np.cos(2 * tt) - 2 * np.cos(3 * tt) - np.cos(4 * tt))
    return [(cx + x * s, cy + y * s) for x, y in zip(hx, hy)]
_HS = {}
def heart_spr(R, col=PINK, empty=False):
    key = (R, col, empty)
    if key not in _HS:
        S = 4; sz = int(R * 2.6); im = Image.new("RGBA", (sz * S, sz * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        c = sz * S / 2; s = R * S / 16
        if empty:
            d.polygon(heart_pts(c, c, s), fill=(70, 40, 100, 255), outline=INKC + (255,))
            d.line(heart_pts(c, c, s) + [heart_pts(c, c, s)[0]], fill=INKC + (255,), width=int(R * S * 0.16))
        else:
            d.polygon(heart_pts(c, c, s), fill=col + (255,))
            d.line(heart_pts(c, c, s) + [heart_pts(c, c, s)[0]], fill=INKC + (255,), width=int(R * S * 0.16))
            d.ellipse([c - 9 * s, c - 9 * s, c - 3 * s, c - 4 * s], fill=(255, 235, 245, 255))
        a = np.asarray(im.resize((sz, sz), Image.LANCZOS)).astype(np.float32)
        _HS[key] = (a[..., :3], a[..., 3] / 255, sz)
    return _HS[key]
def heart(img, x, y, R, a=1.0, sc=1.0, col=PINK, empty=False, glw=True):
    if glw and not empty: glow(img, x, y, R * 1.2, PINK, 0.35 * a)
    put(img, heart_spr(int(R), col, empty), x, y, a=a, sc=sc)
def meter(img, x, y, n_full, lt=0.0, R=24, flash=False):
    """Three little hearts in a lavender pill. n_full may be fractional (last heart scales)."""
    w, h = 3 * R * 2.4 + 20, R * 2.6
    x0, y0 = int(x - w / 2), int(y - h / 2)
    cv2.rectangle(img, (x0 + 4, y0 + 8), (int(x0 + w) + 4, int(y0 + h) + 8), (58, 20, 92), -1, cv2.LINE_AA)
    reg = img[y0:int(y0 + h), x0:int(x0 + w)]; reg[:] = reg * 0.15 + np.array((236, 222, 255), np.float32) * 0.85
    cv2.rectangle(img, (x0, y0), (int(x0 + w), int(y0 + h)), INKC, 3, cv2.LINE_AA)
    for k in range(3):
        hx = x - R * 2.4 + k * R * 2.4
        heart(img, hx, y, R * 0.8, empty=True, glw=False)
        f = float(np.clip(n_full - k, 0, 1))
        if f > 0.02:
            if flash and n_full < 1.2: f *= 0.6 + 0.4 * math.sin(lt * 14)
            heart(img, hx, y, R * 0.8, sc=max(0.05, f), glw=False)

_BS = {}
def bat_spr(L, pose, flap, mood, belly):
    """pose 'hang' (upside down, wings wrapped, face upright) or 'fly'. flap in [-1,1], belly in [0,1]."""
    key = (L, pose, round(flap * 6) / 6, mood, round(belly * 8) / 8)
    if key in _BS: return _BS[key]
    flap, belly = key[2], key[4]
    S = 3; w = int(L * 2.3) if pose == "fly" else int(L * 1.3); h = int(L * 1.5)
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    cx, cy = w * S / 2, h * S / 2; u = L * S / 100.0; ow = max(2, int(3.2 * u))
    O = INKC + (255,); B = BATC + (255,); BL = BELLY + (255,); WG = (52, 32, 78, 255)
    def P(x, y): return (cx + x * u, cy + y * u)
    def face(fy, fx=0.0, big=1.0):
        # eyes
        for side in (-1, 1):
            ex = fx + side * 12
            if mood == "sad":
                d.ellipse([*P(ex - 8.5, fy - 9), *P(ex + 8.5, fy + 9)], fill=(255, 255, 255, 255))
                d.ellipse([*P(ex - 4.5, fy - 1), *P(ex + 4.5, fy + 8)], fill=O)
                d.pieslice([*P(ex - 9.5, fy - 10), *P(ex + 9.5, fy + 10)], 180, 360, fill=(84, 60, 116, 255))
                d.ellipse([*P(ex - 8.5, fy - 9), *P(ex + 8.5, fy + 9)], outline=O, width=int(ow * 0.6))
                d.line([P(ex - 9, fy), P(ex + 9, fy)], fill=O, width=int(ow * 0.7))
                if side > 0:
                    d.polygon([P(ex + 14, fy - 14), P(ex + 10, fy - 6), P(ex + 18, fy - 6)], fill=(170, 220, 255, 255))
                    d.ellipse([*P(ex + 10, fy - 9), *P(ex + 18, fy - 1)], fill=(170, 220, 255, 255), outline=O, width=max(1, int(ow * 0.4)))
            else:
                d.ellipse([*P(ex - 9 * big, fy - 11 * big), *P(ex + 9 * big, fy + 9 * big)], fill=(255, 255, 255, 255), outline=O, width=int(ow * 0.6))
                d.ellipse([*P(ex - 5.5, fy - 6), *P(ex + 5.5, fy + 7)], fill=O)
                d.ellipse([*P(ex - 4, fy - 5), *P(ex - 0.5, fy - 1)], fill=(255, 255, 255, 255))
            d.ellipse([*P(ex + side * 6 - 6, fy + 10), *P(ex + side * 6 + 6, fy + 16)], fill=(255, 140, 185, 200))
        # mouth + fangs
        if mood == "sad":
            d.arc([*P(fx - 7, fy + 18), *P(fx + 7, fy + 28)], 200, 340, fill=O, width=int(ow * 0.7))
        else:
            d.arc([*P(fx - 8, fy + 10), *P(fx + 8, fy + 22)], 20, 160, fill=O, width=int(ow * 0.7))
            for side in (-1, 1):
                d.polygon([P(fx + side * 5 - 2.4, fy + 20), P(fx + side * 5 + 2.4, fy + 20), P(fx + side * 5, fy + 26)], fill=(255, 255, 255, 255), outline=O)
    def ear(x0, y0, x1, y1, x2, y2):
        d.polygon([P(x0, y0), P(x1, y1), P(x2, y2)], fill=B, outline=O, width=ow)
        mx, my = (x0 + x1 + x2) / 3, (y0 + y1 + y2) / 3
        d.polygon([P(x0 + (mx - x0) * 0.4, y0 + (my - y0) * 0.4), P(x1 + (mx - x1) * 0.35, y1 + (my - y1) * 0.35), P(x2 + (mx - x2) * 0.4, y2 + (my - y2) * 0.4)], fill=EARIN + (255,))
    if pose == "fly":
        for side in (-1, 1):
            tip = (side * 100, -18 - 46 * flap); mid = (side * 58, -36 - 34 * flap)
            top = [P(side * 16, -10), P(*mid), P(*tip)]
            bot = []
            anchors = [tip, (side * 72, 10 - 20 * flap), (side * 46, 18 - 8 * flap), (side * 18, 20)]
            for a0, a1 in zip(anchors[:-1], anchors[1:]):
                for q in np.linspace(0, 1, 8)[1:]:
                    x = a0[0] + (a1[0] - a0[0]) * q; y = a0[1] + (a1[1] - a0[1]) * q - 12 * math.sin(math.pi * q)
                    bot.append(P(x, y))
            d.polygon(top + bot, fill=WG, outline=O)
            d.line(top + bot + [top[0]], fill=O, width=ow)
            for a_ in anchors[1:3]: d.line([P(side * 16, -6), P(*a_)], fill=(90, 66, 126, 255), width=int(ow * 0.6))
        ear(-20, -24, -28, -56, -6, -30); ear(20, -24, 28, -56, 6, -30)
        d.ellipse([*P(-26, -34), *P(26, 32)], fill=B, outline=O, width=ow)
        d.ellipse([*P(-15, 4), *P(15, 28)], fill=BL)
        face(-6)
    else:
        bw = 26 + 9 * belly
        # feet gripping the branch (top)
        for side in (-1, 1):
            d.line([P(side * 8, -50), P(side * 8, -62)], fill=O, width=int(ow * 1.1))
            d.arc([*P(side * 8 - 6, -70), *P(side * 8 + 6, -58)], 180, 360, fill=O, width=int(ow * 0.9))
        # body (upside down: belly up top, head at bottom)
        d.ellipse([*P(-bw, -54), *P(bw, 30)], fill=B, outline=O, width=ow)
        d.ellipse([*P(-bw * 0.62, -46), *P(bw * 0.62, 6)], fill=BL)
        # wrapped wings (cape): rounded outer edge, scalloped inner edge
        for side in (-1, 1):
            outer = []
            for a in np.linspace(-1.75, 1.15, 22):
                outer.append(P(side * (bw + 10) * math.cos(a) * (1 if a > -1.4 else 0.9), -14 + 48 * math.sin(a)))
            bottom = ((outer[-1][0] - cx) / u, (outer[-1][1] - cy) / u)
            anchors = [bottom, (side * bw * 0.45, 26), (side * bw * 0.28, 4), (side * bw * 0.3, -22), (side * bw * 0.25, -50)]
            inner = []
            for a0, a1 in zip(anchors[:-1], anchors[1:]):
                for q in np.linspace(0, 1, 7)[1:]:
                    x = a0[0] + (a1[0] - a0[0]) * q - side * 5 * math.sin(math.pi * q); y = a0[1] + (a1[1] - a0[1]) * q
                    inner.append(P(x, y))
            poly = outer + inner
            d.polygon(poly, fill=WG)
            d.line(poly + [poly[0]], fill=O, width=ow, joint="curve")
            for a in (-0.6, 0.3):
                d.line([P(side * bw * 0.4, -30), P(side * (bw + 6) * math.cos(a), -14 + 46 * math.sin(a))], fill=(84, 60, 116, 255), width=int(ow * 0.6))
        # head (bottom) with ears pointing down
        ear(-18, 46, -26, 78, -4, 52); ear(18, 46, 26, 78, 4, 52)
        d.ellipse([*P(-28, 4), *P(28, 58)], fill=B, outline=O, width=ow)
        face(24)
    a = np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32)
    _BS[key] = (a[..., :3], a[..., 3] / 255, w)
    if len(_BS) > 600: _BS.clear()
    return _BS[key]
def bat(img, x, y, L, pose="hang", flap=0.0, mood="happy", belly=0.5, a=1.0, sc=1.0, rot=0.0, flip=False):
    rgb, al, w = bat_spr(int(L), pose, flap, mood, belly)
    if flip: rgb, al = rgb[:, ::-1], al[:, ::-1]
    put(img, (rgb, al, w), x, y, a=a, sc=sc, rot=rot)
def hang_y(y_branch, L): return y_branch + L * 0.66
def mouth(x, y_branch, L): return (x, hang_y(y_branch, L) + L * 0.4)

_BR = {}
def branch(img, y, x0=-40, x1=W + 40, seed=1):
    key = (y, x0, x1, seed)
    if key not in _BR:
        r = np.random.default_rng(seed); S = 2; hh = 160
        im = Image.new("RGBA", (W * S, hh * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        xs = np.linspace(x0, x1, 60); ys = 80 + 10 * np.sin(xs / 90 + seed) + 5 * np.sin(xs / 31)
        wid = np.linspace(26, 12, 60)
        for k in range(59):
            d.line([(xs[k] * S, ys[k] * S), (xs[k + 1] * S, ys[k + 1] * S)], fill=INKC + (255,), width=int((wid[k] + 8) * S))
        for k in range(59):
            d.line([(xs[k] * S, ys[k] * S), (xs[k + 1] * S, ys[k + 1] * S)], fill=(58, 30, 46, 255), width=int(wid[k] * S))
        for k in range(59):
            d.line([(xs[k] * S, (ys[k] - wid[k] * 0.25) * S), (xs[k + 1] * S, (ys[k + 1] - wid[k] * 0.25) * S)], fill=(92, 56, 72, 255), width=int(wid[k] * 0.25 * S))
        for k in range(5):
            bx = r.uniform(x0 + 120, x1 - 120); i = int(np.argmin(abs(xs - bx))); by = ys[i]
            pts = [(bx + 30 * q, by - 46 * q) for q in np.linspace(0, 1, 6)]
            d.line([(p[0] * S, p[1] * S) for p in pts], fill=INKC + (255,), width=12 * S)
            d.line([(pts[3][0] * S, pts[3][1] * S), ((pts[3][0] - 22) * S, (pts[3][1] - 26) * S)], fill=INKC + (255,), width=8 * S)
        a = np.asarray(im.resize((W, hh), Image.LANCZOS)).astype(np.float32)
        _BR[key] = (a[..., :3], a[..., 3] / 255, 80)
    rgb, al, off = _BR[key]
    y0 = int(y - off); reg = img[y0:y0 + al.shape[0]]
    reg[:] = reg * (1 - al[..., None]) + rgb * al[..., None]
BY = 870   # branch line

def arc_heart(img, p0, p1, u, R=34, lift=170):
    if u <= 0 or u >= 1: return
    e = ease(u); x = p0[0] + (p1[0] - p0[0]) * e; y = p0[1] + (p1[1] - p0[1]) * e - lift * math.sin(math.pi * e)
    for k in range(1, 6):
        v = max(0, e - k * 0.04); xx = p0[0] + (p1[0] - p0[0]) * v; yy = p0[1] + (p1[1] - p0[1]) * v - lift * math.sin(math.pi * v)
        cv2.circle(img, (int(xx * 4), int(yy * 4)), int((7 - k) * 4), PINK2, -1, cv2.LINE_AA, 2)
    heart(img, x, y, R, sc=min(1.0, 0.6 + 0.8 * u))
def pop_hearts(img, x, y, age, n=6, spd=160):
    if age <= 0 or age > 0.9: return
    for k in range(n):
        ang = -math.pi / 2 + (k - (n - 1) / 2) * 0.45
        r = 30 + spd * eout(age / 0.9)
        heart(img, x + r * math.cos(ang), y + r * math.sin(ang) - 40 * age, 12, a=1 - age / 0.9, glw=False)

# ---------------- scenes ----------------
def s_hook(img, lt, t, ln, fi):
    chapter(img, CHAP["hook"], lt, first=True)
    title(img, "VAMPIRE BATS", 138, 540, 380, lt, -1, CREAM)
    title(img, "SHARE DINNER", 138, 540, 530, lt, -1, PINK)
    title(img, "WITH FRIENDS", 118, 540, 670, lt, -1, LAV)
    branch(img, BY)
    L = 230; xa, xb = 330, 760
    cyc = 2.0; ph = (t % cyc) / cyc
    fed_b = 0.3 + 0.7 * (ph > 0.6)
    bat(img, xa, hang_y(BY, L), L, "hang", belly=1.0, rot=2 * math.sin(t * 1.6))
    bat(img, xb, hang_y(BY, L), L, "hang", belly=0.15, mood="happy" if ph > 0.6 else "sad", rot=-2 * math.sin(t * 1.6 + 1))
    pa = mouth(xa, BY, L); pb = mouth(xb, BY, L)
    arc_heart(img, (pa[0] + 30, pa[1]), (pb[0] - 30, pb[1]), seq(ph, 0.0, 0.6) if t > 0 else 0.45, R=40)
    if t == 0: arc_heart(img, (pa[0] + 30, pa[1]), (pb[0] - 30, pb[1]), 0.5, R=44)
    pop_hearts(img, pb[0], pb[1] - 60, (ph - 0.6) * cyc)
def s_tease(img, lt, t, ln, fi):
    chapter(img, CHAP["tease"], lt)
    title(img, "THE REASON WHY", 116, 540, 400, lt, 0.0, CREAM)
    title(img, "IS EVEN SWEETER", 116, 540, 550, lt, kw(ln, "even") - 0.1, PINK)
    pu = 1 + 0.07 * max(0, math.sin(lt * 6)) ** 4
    heart(img, 540, 1060, 150, sc=pu * back(seq(lt, 0.0, 0.4)))
    put(img, txt_spr("?", "F", 190, CREAM), 540, 1050, sc=pu * back(seq(lt, 0.1, 0.4)))
    for k in range(3):
        ang = lt * 1.6 + k * 2.09
        x = 540 + 330 * math.cos(ang); y = 1060 + 120 * math.sin(ang)
        bat(img, x, y, 120, "fly", flap=math.sin(t * 14 + k), flip=math.sin(ang) < 0)
def night_token(img, x, y, r, a=1.0, sc=1.0, crossed=0.0, drop=True):
    if a <= 0.01: return
    S = 3; sz = int(r * 2.4); im = Image.new("RGBA", (sz * S, sz * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im); c = sz * S / 2; R = r * S
    d.ellipse([c - R, c - R + 6 * S, c + R, c + R + 6 * S], fill=(58, 20, 92, 255))
    d.ellipse([c - R, c - R, c + R, c + R], fill=(52, 30, 90, 255), outline=INKC + (255,), width=4 * S)
    d.ellipse([c - R * 0.55, c - R * 0.6, c + R * 0.35, c + R * 0.3], fill=CREAM + (255,))
    d.ellipse([c - R * 0.3, c - R * 0.75, c + R * 0.55, c + R * 0.15], fill=(52, 30, 90, 255))
    if drop:
        dx, dy = c + R * 0.35, c + R * 0.38
        d.polygon([(dx, dy - R * 0.36), (dx - R * 0.18, dy), (dx + R * 0.18, dy)], fill=PINK + (255,))
        d.ellipse([dx - R * 0.18, dy - R * 0.12, dx + R * 0.18, dy + R * 0.22], fill=PINK + (255,))
    arr = np.asarray(im.resize((sz, sz), Image.LANCZOS)).astype(np.float32)
    put(img, (arr[..., :3], arr[..., 3] / 255, sz), x, y, a=a, sc=sc)
    if crossed > 0:
        L = r * 0.9 * eout(crossed)
        for sgn in (-1, 1):
            cv2.line(img, (int((x - r * 0.9) * 4), int((y - sgn * r * 0.9) * 4)), (int((x - r * 0.9 + 2 * L) * 4), int((y - sgn * (r * 0.9 - 2 * L)) * 4)), INKC, 22 * 4 // 4, cv2.LINE_AA, 2)
            cv2.line(img, (int((x - r * 0.9) * 4), int((y - sgn * r * 0.9) * 4)), (int((x - r * 0.9 + 2 * L) * 4), int((y - sgn * (r * 0.9 - 2 * L)) * 4)), PINK, 12, cv2.LINE_AA, 2)
def s_nightly(img, lt, t, ln, fi):
    chapter(img, CHAP["nightly"], lt)
    title(img, "DINNER TIME", 130, 540, 400, lt, 0.0, CREAM)
    title(img, "NEARLY EVERY NIGHT", 84, 540, 535, lt, kw(ln, "nearly") - 0.1, PINK)
    for k in range(7):
        at = 0.25 + k * 0.16; u = seq(lt, at, 0.3)
        night_token(img, 120 + k * 140, 700, 52, a=min(1, u * 3), sc=back(u, 2.0))
    u = seq(lt, 0.1, 2.6)
    x = -120 + (W + 240) * u; y = 1100 - 160 * math.sin(math.pi * u)
    bat(img, x, y, 230, "fly", flap=math.sin(t * 13), rot=-6 * math.cos(math.pi * u))
    meter(img, 540, 1440, 1 + 2 * seq(lt, kw(ln, "blood"), 0.6), lt, R=30)
def s_starve(img, lt, t, ln, fi):
    chapter(img, CHAP["starve"], lt)
    title(img, "MISS 2-3 NIGHTS...", 112, 540, 400, lt, 0.0, CREAM)
    title(img, "IT CAN STARVE", 116, 540, 540, lt, kw(ln, "starve") - 0.15, PINK)
    x0 = 540 - 170
    for k in range(3):
        at = kw(ln, "misses") + k * 0.35
        night_token(img, x0 + k * 170, 700, 62, crossed=seq(lt, at + 0.1, 0.22), drop=False)
    branch(img, BY + 120, seed=2)
    L = 240; drain = 3 - 3 * seq(lt, kw(ln, "misses"), 1.6)
    bat(img, 540, hang_y(BY + 120, L), L, "hang", belly=0.0, mood="sad", rot=1.5 * math.sin(t * 1.2))
    meter(img, 540, 1450, drain, lt, R=30, flash=True)
def s_share(img, lt, t, ln, fi):
    chapter(img, CHAP["share"], lt)
    tb = kw(ln, "brings") - 0.15
    if lt < tb: title(img, "HOME HUNGRY?", 124, 540, 420, lt, 0.0, CREAM)
    else: title(img, "HAVE SOME OF MINE!", 104, 540, 420, lt, tb, PINK)
    branch(img, BY)
    L = 220; xa, xb = 300, 780
    u = seq(lt, tb + 0.2, 1.0)
    landed = u >= 1
    bat(img, xa, hang_y(BY, L), L, "hang", belly=1.0 - 0.4 * u, rot=2 * math.sin(t * 1.4))
    bat(img, xb, hang_y(BY, L), L, "hang", belly=0.1 + 0.5 * landed * seq(lt, tb + 1.2, 0.5), mood="happy" if landed else "sad", rot=-2 * math.sin(t * 1.4 + 1))
    pa = mouth(xa, BY, L); pb = mouth(xb, BY, L)
    arc_heart(img, (pa[0] + 40, pa[1]), (pb[0] - 40, pb[1]), u, R=42, lift=220)
    if landed: pop_hearts(img, pb[0], pb[1] - 50, lt - tb - 1.2)
    plaque(img, "WELL-FED", xa, 1350, PINK2, lt, kw(ln, "well") - 0.1, size=50)
    plaque(img, "HUNGRY" if not landed else "FED!", xb, 1350, LAV if not landed else PINK2, lt, kw(ln, "roost") - 0.1 if not landed else tb + 1.2, size=50)
    meter(img, xa, 1460, 3 - u, lt, R=18)
    meter(img, xb, 1460, 0.0 + 1.0 * landed, lt, R=18)
def s_friends(img, lt, t, ln, fi):
    chapter(img, CHAP["friends"], lt)
    title(img, "NOT ONLY FAMILY", 112, 540, 400, lt, 0.0, CREAM)
    title(img, "FRIENDS TOO!", 124, 540, 545, lt, kw(ln, "friends") - 0.15, PINK)
    branch(img, BY + 40, seed=3)
    L = 150; xs = [130, 325, 540, 755, 950]
    for k, x in enumerate(xs):
        bat(img, x, hang_y(BY + 40, L), L, "hang", belly=0.5 + 0.3 * math.sin(k * 2.1), rot=2 * math.sin(t * 1.5 + k))
    tf = kw(ln, "with") - 0.1
    for k, x in enumerate(xs):
        fam = k < 2
        plaque(img, "FAMILY" if fam else "FRIEND", x, 1290, PINK2 if fam else LAV, lt, 0.2 + 0.1 * k if fam else kw(ln, "unrelated") - 0.1 + 0.12 * (k - 2), size=36)
    pairs = [(0, 1, 0.3), (1, 3, tf + 0.1), (3, 4, tf + 0.6), (2, 0, tf + 0.9)]
    for (i, j, at) in pairs:
        pi_ = mouth(xs[i], BY + 40, L); pj = mouth(xs[j], BY + 40, L)
        arc_heart(img, pi_, pj, seq(lt, at, 0.8), R=26, lift=120)
        if lt > at + 0.8: pop_hearts(img, pj[0], pj[1] - 40, lt - at - 0.8, n=4, spd=90)
def loop_arrows(img, cx, cy, rx, ry, u, ph):
    for half in (0, 1):
        a0 = math.pi * half + 0.25; a1 = a0 + (math.pi - 0.5) * u
        pts = [(cx + rx * math.cos(a), cy + ry * math.sin(a)) for a in np.linspace(a0, a1, 40)]
        P = (np.array(pts) * 4).astype(np.int32)
        cv2.polylines(img, [P], False, INKC, 14 * 4 // 4 + 4, cv2.LINE_AA, 2)
        cv2.polylines(img, [P], False, LAV, 8, cv2.LINE_AA, 2)
        if u > 0.2:
            e = pts[-1]; p = pts[-4]; ang = math.atan2(e[1] - p[1], e[0] - p[0])
            tri = [(e[0] + 26 * math.cos(ang), e[1] + 26 * math.sin(ang)), (e[0] + 18 * math.cos(ang + 2.2), e[1] + 18 * math.sin(ang + 2.2)), (e[0] + 18 * math.cos(ang - 2.2), e[1] + 18 * math.sin(ang - 2.2))]
            cv2.fillPoly(img, [(np.array(tri) * 4).astype(np.int32)], LAV, cv2.LINE_AA, 2)
            cv2.polylines(img, [(np.array(tri) * 4).astype(np.int32)], True, INKC, 4, cv2.LINE_AA, 2)
def s_payoff(img, lt, t, ln, fi):
    chapter(img, CHAP["payoff"], lt)
    title(img, "THE SWEET PART", 120, 540, 400, lt, 0.0, CREAM)
    title(img, "FRIENDS SHARE BACK", 100, 540, 545, lt, kw(ln, "share") - 0.15, PINK)
    branch(img, BY + 60, seed=4)
    L = 210; xa, xb = 300, 780
    bat(img, xa, hang_y(BY + 60, L), L, "hang", belly=0.7, rot=2 * math.sin(t * 1.4))
    bat(img, xb, hang_y(BY + 60, L), L, "hang", belly=0.7, rot=-2 * math.sin(t * 1.4 + 1))
    cy = hang_y(BY + 60, L) + 40
    u = seq(lt, kw(ln, "share") - 0.2, 0.6)
    loop_arrows(img, 540, cy, 150, 120, u, lt)
    if u > 0.3:
        ang = (lt - kw(ln, "share")) * 3.0
        heart(img, 540 + 150 * math.cos(ang), cy + 120 * math.sin(ang), 30)
    p1 = seq(lt, kw(ln, "once") - 0.1, 0.3)
    plaque(img, "YOU SHARED", xa, 1370, LAV, lt, kw(ln, "share") - 0.1, size=44)
    plaque(img, "I SHARE BACK", xb, 1370, PINK2, lt, kw(ln, "once") - 0.1, size=44)
    if p1 >= 1: pop_hearts(img, 540, cy - 140, lt - kw(ln, "once") - 0.2, n=7)
def s_end(img, lt, t, ln, fi):
    chapter(img, CHAP["end"], lt)
    title(img, "SOUNDS FAKE?", 130, 540, 410, lt, 0.0, CREAM)
    t_it = wt(ln, 2) - 0.05; u = ease(seq(lt, t_it, 0.4))
    # gothic arched window plaque
    S = 2; pw, ph_ = 820, 300; px0, py0 = 540 - pw // 2, 620
    key = "plaque"
    if key not in _BR:
        im = Image.new("RGBA", ((pw + 20) * S, (ph_ + 120) * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        for off, col in ((12, (58, 20, 92, 255)), (0, (46, 22, 74, 255))):
            d.rounded_rectangle([10 * S, (100 + off) * S, (pw + 10) * S, (ph_ + 100 + off) * S], radius=40 * S, fill=col, outline=INKC + (255,), width=6 * S)
            d.pieslice([(pw / 2 + 10 - 110) * S, (off) * S, (pw / 2 + 10 + 110) * S, (220 + off) * S], 180, 360, fill=col, outline=INKC + (255,), width=6 * S)
        d.rectangle([(pw / 2 + 10 - 104) * S, 100 * S, (pw / 2 + 10 + 104) * S, 112 * S], fill=(46, 22, 74, 255))
        d.ellipse([(pw / 2 + 10 - 30) * S, 40 * S, (pw / 2 + 10 + 30) * S, 100 * S], fill=GOLD + (255,), outline=INKC + (255,), width=4 * S)
        a = np.asarray(im.resize((pw + 20, ph_ + 120), Image.LANCZOS)).astype(np.float32)
        _BR[key] = (a[..., :3], a[..., 3] / 255, pw)
    put(img, _BR[key], 540, py0 + (ph_ + 120) / 2 - 100)
    glow(img, 540, py0 - 30, 40, GOLD, 0.3)
    tx0, tx1, ty, th = 180, 900, py0 + 200, 130
    cv2.rectangle(img, (tx0, ty - th // 2), (tx1, ty + th // 2), (20, 8, 34), -1, cv2.LINE_AA)
    kx = tx0 + th / 2 + (tx1 - tx0 - th) * u
    if kx - tx0 > 10:
        reg = img[ty - th // 2 + 8:ty + th // 2 - 8, tx0 + 8:int(kx)]
        reg[:] = reg * 0.2 + np.array(PINK, np.float32) * 0.8
        for k in range(int((kx - tx0) / 80)):
            heart(img, tx0 + 50 + k * 80, ty, 14, col=PINK2, glw=False)
    cv2.rectangle(img, (tx0, ty - th // 2), (tx1, ty + th // 2), INKC, 6, cv2.LINE_AA)
    put(img, txt_spr("FAKE", "F", 72, GREY if u > 0.5 else CREAM), 300, py0 + 90, a=1 - 0.5 * u)
    put(img, txt_spr("TRUE", "F", 72, PINK if u > 0.5 else GREY), 780, py0 + 90, a=0.45 + 0.55 * u, sc=1 + 0.15 * math.sin(math.pi * u))
    bat(img, kx, ty + 6, 120, "fly", flap=math.sin(t * 12) * (0.3 + 0.7 * (0 < u < 1)), mood="happy" if u > 0.5 else "sad")
    if u >= 1: pop_hearts(img, kx, ty - 50, lt - t_it - 0.4, n=7)
    title(img, "IT'S TRUE.", 140, 540, 1130, lt, t_it + 0.15, PINK)
    title(img, "FOLLOW FOR MORE", 84, 540, 1290, lt, wt(ln, 4) - 0.1, LAV)
SCN = {"hook": s_hook, "tease": s_tease, "nightly": s_nightly, "starve": s_starve, "share": s_share,
       "friends": s_friends, "payoff": s_payoff, "end": s_end}

# ---------------- music ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(105)
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def celesta(at, m_, g=0.04, dur=1.2):
    x = np.arange(int(dur * SR)) / SR; f = mf(m_)
    s = (np.sin(2 * np.pi * f * x) + 0.35 * np.sin(2 * np.pi * f * 4.0 * x) * np.exp(-x * 9) + 0.2 * np.sin(2 * np.pi * f * 2 * x)) * np.exp(-x * 3.5)
    place(music, at, (s * np.minimum(1, x * 400)).astype(np.float32), g)
def pizz(at, m_, g=0.06):
    x = np.arange(int(0.5 * SR)) / SR; f = mf(m_)
    s = (np.sin(2 * np.pi * f * x) + 0.3 * np.sin(4 * np.pi * f * x)) * np.exp(-x * 9)
    place(music, at, (s * np.minimum(1, x * 300)).astype(np.float32), g)
def organ(at, ms, dur, g=0.012):
    x = np.arange(int(dur * SR)) / SR
    s = sum(np.sin(2 * np.pi * mf(m_) * x) + 0.5 * np.sin(4 * np.pi * mf(m_) * x) + 0.25 * np.sin(6 * np.pi * mf(m_) * x) for m_ in ms)
    s *= 1 + 0.08 * np.sin(2 * np.pi * 5.5 * x)
    env = np.minimum(1, x / 0.3) * np.minimum(1, (dur - x) / 0.4)
    place(music, at, (s * env).astype(np.float32), g)
def squeak(at, g=0.03):
    x = np.arange(int(0.09 * SR)) / SR
    f = 3800 + 1800 * np.sin(np.pi * x / 0.09)
    place(music, at, (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * x / 0.09)).astype(np.float32), g)
def popsnd(at, g=0.08):
    x = np.arange(int(0.12 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (500 + 900 * x / 0.12) * x) * np.exp(-x * 30)).astype(np.float32), g)
BPM = 132; Q = 60 / BPM
CH = [[45, 52, 57, 60], [41, 48, 53, 57], [43, 50, 55, 59], [40, 47, 52, 56]]   # Am F G E
MEL = [[69, 72, 76], [69, 72, 77], [71, 74, 79], [68, 71, 76]]
bar = 0
while bar * Q * 3 < total:
    c_ = bar % 4; t0 = bar * Q * 3
    organ(t0, CH[c_][1:], Q * 3 + 0.2, 0.008)
    pizz(t0, CH[c_][0], 0.07); pizz(t0 + Q, CH[c_][1] + 12, 0.035); pizz(t0 + 2 * Q, CH[c_][2], 0.035)
    m = MEL[c_]
    for j, mm in enumerate((m[0], m[1], m[2]) if bar % 2 == 0 else (m[2], m[1], m[0] + 12)):
        celesta(t0 + j * Q, mm + 12, 0.028 if j == 0 else 0.02)
    bar += 1
tt = 0.5
while tt < total - 0.5:
    squeak(tt, 0.012 + 0.01 * rngm.random()); tt += rngm.uniform(1.2, 2.6)
hook_hit(music, 0.3)
for i, ln in enumerate(LINES):
    if i > 0:
        whoosh(music, ln["_s"], 0.1, 0.4)
        for k in range(3): squeak(ln["_s"] - 0.15 + k * 0.06, 0.02)
c = 0.0
while c < LINES[1]["_s"]:
    popsnd(c + 1.2, 0.06); c += 2.0
sh = SC["share"]; tb = sh["_s"] + kw(sh, "brings") - 0.15
popsnd(tb + 0.2, 0.08); celesta(tb + 1.2, 81, 0.06); celesta(tb + 1.28, 88, 0.05)
st = SC["starve"]
for k in range(3): popsnd(st["_s"] + kw(st, "misses") + 0.1 + k * 0.35, 0.05)
en = SC["end"]; c0 = en["_s"] + wt(en, 2)
for j, m_ in enumerate((69, 72, 76, 81, 84)): celesta(c0 + j * 0.06, m_, 0.05)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
_CW = {}
def cap_word(wd, size):
    k = (wd, size)
    if k not in _CW:
        f = font("F", size, 700); tw = f.getlength(wd); pad = 12
        im = Image.new("L", (int(tw + 2 * pad), int(size * 1.4 + 2 * pad)), 0)
        ImageDraw.Draw(im).text((pad, pad + size * 0.72), wd, font=f, fill=255, anchor="lm")
        _CW[k] = (np.asarray(im).astype(np.float32) / 255, int(tw), pad)
    return _CW[k]
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 78
    def width(sz): return sum(cap_word(w_, sz)[1] for w_ in ws) + 28 * (len(ws) - 1)
    while width(size) > 860 and size > 46: size -= 4
    tw = width(size)
    x0, x1 = int((W - tw) / 2 - 44), int((W + tw) / 2 + 44); y0, y1 = int(CAP_Y - size * 0.8), int(CAP_Y + size * 0.8)
    r = (y1 - y0) // 2
    cv2.rectangle(img, (x0 + r, y0 + 8), (x1 - r, y1 + 8), (58, 20, 92), -1)
    cv2.circle(img, (x0 + r, (y0 + y1) // 2 + 8), r, (58, 20, 92), -1, cv2.LINE_AA); cv2.circle(img, (x1 - r, (y0 + y1) // 2 + 8), r, (58, 20, 92), -1, cv2.LINE_AA)
    cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), CREAM, -1)
    cv2.circle(img, (x0 + r, (y0 + y1) // 2), r, CREAM, -1, cv2.LINE_AA); cv2.circle(img, (x1 - r, (y0 + y1) // 2), r, CREAM, -1, cv2.LINE_AA)
    cv2.ellipse(img, (x0 + r, (y0 + y1) // 2), (r, r), 0, 90, 270, INKC, 4, cv2.LINE_AA); cv2.ellipse(img, (x1 - r, (y0 + y1) // 2), (r, r), 0, -90, 90, INKC, 4, cv2.LINE_AA)
    cv2.line(img, (x0 + r, y0), (x1 - r, y0), INKC, 4, cv2.LINE_AA); cv2.line(img, (x0 + r, y1), (x1 - r, y1), INKC, 4, cv2.LINE_AA)
    x = (W - tw) / 2
    for i, w_ in zip(g, ws):
        m, tw_, pad = cap_word(w_, size); act = words[i][1] <= t < words[i][2]
        h, w = m.shape; xx0, yy0 = int(x - pad), int(CAP_Y - h / 2)
        if act:
            cv2.rectangle(img, (int(x - 12), int(CAP_Y - size * 0.58)), (int(x + tw_ + 12), int(CAP_Y + size * 0.58)), PINK, -1, cv2.LINE_AA)
        col = np.array((255, 255, 255) if act else INKC, np.float32)
        img[yy0:yy0 + h, xx0:xx0 + w] = img[yy0:yy0 + h, xx0:xx0 + w] * (1 - m[..., None]) + col * m[..., None]
        x += tw_ + 28

# ---------------- bat-swarm wipe ----------------
SWARM = [(rng0.uniform(-180, 180), rng0.uniform(200, 1800), rng0.uniform(50, 95), rng0.uniform(0, 6.28)) for _ in range(26)]
_XX = np.arange(W, dtype=np.float32)[None, :]; _YY = np.arange(H, dtype=np.float32)[:, None]
_SCAL = 34 * np.abs(np.sin(_YY / 70.0))
TR = 0.36
def swarm_wipe(old, new, u, t):
    X = -260 + (W + 520) * ease(u)
    edge_new = X - 150 - _SCAL; edge_old = X + 150 + _SCAL
    m_new = np.clip(edge_new - _XX, 0, 1)[..., None]
    m_old = np.clip(_XX - edge_old, 0, 1)[..., None]
    band = 1 - m_new - m_old
    img = new * m_new + old * m_old + band * np.array((26, 10, 44), np.float32)
    for (dx, y, L, ph) in SWARM:
        bat(img, X + dx, y + 20 * math.sin(t * 8 + ph), L, "fly", flap=math.sin(t * 22 + ph), a=1.0)
    return img

# ---------------- frame ----------------
def scene_img(ln, lt, t, fi):
    img = stage(t); SCN[ln["scene"]["type"]](img, lt, t, ln, fi); return img
def frame_img(t, fi):
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    img = scene_img(ln, lt, t, fi)
    if i > 0 and lt < TR:
        prev = LINES[i - 1]; old = scene_img(prev, prev["_se"] - prev["_s"] + lt, t, fi)
        img = swarm_wipe(old, img, lt / TR, t)
    caption(img, t)
    img = img * VIG
    x1 = int(60 + 960 * min(1.0, t / total))
    img[1880:1888, 60:1020] = img[1880:1888, 60:1020] * 0.5 + np.array((60, 30, 90), np.float32) * 0.5
    if x1 > 60:
        img[1880:1888, 60:x1] = np.array(LAV, np.float32)
        heart(img, x1, 1884, 12, glw=False)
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
