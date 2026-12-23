"""Day 98 — SURVEY-METER style (bananas are slightly radioactive).
The whole frame is the front panel of a 1950s-style handheld radiation survey meter (fictional "SF-98"):
- safety-yellow enamel case: mottled paint, orange-peel grain, a pressed groove around the face, chipped edges,
  slotted screws; black stencil name plate with a trefoil; a neon COUNT lamp that flashes on every click;
- a big analog meter window (black bezel, glass glare, inner shadow) holding a printed cream DIAL CARD;
  each scene is a new dial card: arc scale with its own labels and a red zone, printed titles (Oswald Bold,
  ink black + signal red) that stamp in, and printed instrument-manual pictures drawn with ink outlines and
  flat fills (banana, element tile, dot grid of atoms, truck through a radiation portal, 10x10 banana grid,
  person pictogram, rubber stamps);
- cuts ROLL the dial card like a drum (old card up, new card in from below, vertical motion blur) while the
  bakelite RANGE knob clicks to a new position;
- the needle is a damped spring driven by the scene's reading plus a kick on every Geiger click (the same
  click times drive the audio clicks and the lamp);
- captions: Barlow Condensed on a black label plate, active word in safety yellow; progress = red fill in an
  engraved slot; ending = the dial card is printed FAKE ... TRUE and the needle swings across on "It's";
  last 0.4 s dissolves into the hook card for the loop.
Music: original "atomic-age classroom film" bed: plucked walking bass in C minor (116 bpm), soft vibraphone
chords, brushed hats, Poisson Geiger clicks, two-tone port alarm in the truck scene, knob clunks on cuts.
Usage: python3 engine/styles/day98_surveymeter.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys, random
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

YEL = (236, 184, 38); INK = (26, 24, 22); CREAM = (243, 235, 214); RED = (204, 46, 34); GRN = (60, 150, 84)
BAN = (250, 214, 66); BAND = (224, 176, 44); BROWN = (110, 74, 40); GREY = (150, 146, 138); SAFE = (255, 206, 48)
CAP_Y = 1610
# dial card geometry (global coords)
CX0, CY0, CX1, CY1 = 86, 236, 994, 1424
CW, CH = CX1 - CX0, CY1 - CY0
PVX, PVY, R = 540, 1352, 540
AMAX = 45.0

FONTFILE = {"O": "Oswald-VF.ttf", "B": "BarlowCondensed-Bold.ttf", "S": "SairaStencilOne-Regular.ttf",
            "M": "MartianMono-VF.ttf"}
_F = {}
def font(kind, s):
    k = (kind, int(s))
    if k not in _F:
        f = ImageFont.truetype(os.path.join(FONTS, FONTFILE[kind]), int(s))
        if kind == "O": f.set_variation_by_axes([700])
        if kind == "M": f.set_variation_by_axes([600, 112])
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

def fbm(seed, h, w, scales, amps):
    rr = np.random.default_rng(seed); acc = np.zeros((h, w), np.float32)
    for s, a in zip(scales, amps):
        g = rr.random((max(2, h // s + 2), max(2, w // s + 2))).astype(np.float32)
        acc += a * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
    acc -= acc.min(); return acc / max(1e-6, acc.max())

# ---------------- sprites (2x supersampled PIL drawings) ----------------
_SP = {}
def sprite(key, w, h, fn):
    if key not in _SP:
        im = Image.new("RGBA", (2 * w, 2 * h), (0, 0, 0, 0)); fn(ImageDraw.Draw(im), 2.0, im)
        im = im.resize((w, h), Image.LANCZOS); a = np.asarray(im).astype(np.float32) / 255
        _SP[key] = (a[..., :3] * 255, a[..., 3])
    return _SP[key]

INKTEX = None
def put(dst, spr, cx, cy, sc=1.0, a=1.0, rot=0.0, ox=0, oy=0, ink=True):
    """Blend sprite centred at global (cx, cy) into dst whose top-left is global (ox, oy)."""
    rgb, al = spr
    if a <= 0.003: return
    if sc != 1.0 or rot != 0.0:
        h, w = al.shape; d = int(math.hypot(w, h) * sc) + 4
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rot, sc); M[0, 2] += d / 2 - w / 2; M[1, 2] += d / 2 - h / 2
        rgb = cv2.warpAffine(rgb, M, (d, d), flags=cv2.INTER_LINEAR); al = cv2.warpAffine(al, M, (d, d), flags=cv2.INTER_LINEAR)
    h, w = al.shape; x0 = int(round(cx - w / 2 - ox)); y0 = int(round(cy - h / 2 - oy))
    Hd, Wd = dst.shape[:2]
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(Wd, x0 + w), min(Hd, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    aa = al[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] * a
    if ink and INKTEX is not None: aa = aa * INKTEX[Y0:Y1, X0:X1]
    aa = aa[..., None]
    dst[Y0:Y1, X0:X1] = dst[Y0:Y1, X0:X1] * (1 - aa) + rgb[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] * aa

def txt_spr(txt, kind, size, col, maxw=860):
    key = ("T", txt, kind, size, col, maxw)
    if key not in _SP:
        s = size
        while font(kind, s).getlength(txt) > maxw and s > 20: s -= 2
        f = font(kind, s); tw = int(f.getlength(txt)) + 20; th = int(s * 1.45) + 10
        def fn(d, k, im):
            d.text((k * tw / 2, k * th / 2), txt, font=font(kind, int(s * k)), fill=col + (255,), anchor="mm")
        sprite(key, tw, th, fn)
    return _SP[key]

def title(card, txt, size, cx, cy, lt, at, col=INK, kind="O", maxw=860, dur=0.16):
    u = seq(lt, at, dur)
    if u <= 0: return
    put(card, txt_spr(txt, kind, size, col, maxw), cx, cy, sc=1.28 - 0.28 * eout(u), a=min(1.0, u * 1.6), ox=CX0, oy=CY0)

def stamp_spr(txt, size, col=RED, rot=-8):
    key = ("ST", txt, size, col)
    if key not in _SP:
        f = font("S", size); tw = int(f.getlength(txt)); w, h = tw + 90, int(size * 1.5) + 60
        def fn(d, k, im):
            d.rounded_rectangle([k * 14, k * 14, k * (w - 14), k * (h - 14)], radius=int(10 * k), outline=col + (255,), width=int(9 * k))
            d.rounded_rectangle([k * 28, k * 28, k * (w - 28), k * (h - 28)], radius=int(6 * k), outline=col + (255,), width=int(3 * k))
            d.text((k * w / 2, k * h / 2), txt, font=font("S", int(size * k)), fill=col + (255,), anchor="mm")
        rgb, al = sprite(key + ("raw",), w, h, fn)
        wear = fbm(hash(txt) % 999, h, w, [18, 6, 2], [1, 0.6, 0.5])
        al = al * np.clip(0.62 + wear * 0.8, 0, 1)
        _SP[key] = (rgb, al)
    return _SP[key]

def stamp(card, txt, size, cx, cy, lt, at, rot=-8, col=RED):
    u = seq(lt, at, 0.12)
    if u <= 0: return
    put(card, stamp_spr(txt, size, col), cx, cy, sc=1.7 - 0.7 * eout(u), a=0.92 * min(1, u * 1.4), rot=rot, ox=CX0, oy=CY0, ink=False)

# ---------------- pictures ----------------
def draw_banana(d, k, w, h, ol=6):
    R1 = w * 0.5
    C = (w / 2, h * 0.9 - R1)
    span = math.asin(min(0.98, (w * 0.43) / R1))
    th = h * 0.40
    outer, inner, mid = [], [], []
    N = 48
    for i in range(N + 1):
        u = -1 + 2 * i / N; a = u * span
        t_ = th * (1 - u * u) ** 0.55 + 3
        sx, cy_ = math.sin(a), math.cos(a)
        outer.append((k * (C[0] + R1 * sx), k * (C[1] + R1 * cy_)))
        inner.append((k * (C[0] + (R1 - t_) * sx), k * (C[1] + (R1 - t_) * cy_)))
        mid.append((k * (C[0] + (R1 - t_ * 0.45) * sx), k * (C[1] + (R1 - t_ * 0.45) * cy_)))
    d.polygon(outer + inner[::-1], fill=BAN + (255,))
    d.polygon(outer + mid[::-1], fill=BAND + (255,))
    d.line(mid[6:-6], fill=(255, 236, 140, 255), width=int(4 * k))
    d.line(outer + inner[::-1] + [outer[0]], fill=INK + (255,), width=int(ol * k), joint="curve")
    # stem (left end) and dark tip (right end)
    a = -span; sx, cy_ = math.sin(a), math.cos(a)
    bx, by = C[0] + (R1 - 6) * sx, C[1] + (R1 - 6) * cy_
    d.line([(k * bx, k * by), (k * (bx - w * 0.07), k * (by - h * 0.16))], fill=BROWN + (255,), width=int(h * 0.09 * k))
    d.line([(k * bx, k * by), (k * (bx - w * 0.07), k * (by - h * 0.16))], fill=INK + (255,), width=int(2 * k))
    a = span; tx, ty = C[0] + (R1 - 4) * math.sin(a), C[1] + (R1 - 4) * math.cos(a)
    d.ellipse([k * (tx - 9), k * (ty - 9), k * (tx + 9), k * (ty + 9)], fill=INK + (255,))

def banana_spr(w, h, ol=6):
    return sprite(("banana", w, h, ol), w, h, lambda d, k, im: draw_banana(d, k, w, h, ol))

def tile_spr():
    w = h = 270
    def fn(d, k, im):
        d.rounded_rectangle([k * 8, k * 8, k * (w - 8), k * (h - 8)], radius=int(16 * k), fill=(255, 250, 236, 255), outline=INK + (255,), width=int(8 * k))
        d.text((k * 30, k * 26), "19", font=font("M", int(34 * k)), fill=INK + (255,), anchor="lt")
        d.text((k * (w - 30), k * 26), "39.10", font=font("M", int(22 * k)), fill=INK + (255,), anchor="rt")
        d.text((k * w / 2, k * 136), "K", font=font("O", int(150 * k)), fill=INK + (255,), anchor="mm")
        d.text((k * w / 2, k * 226), "POTASSIUM", font=font("B", int(38 * k)), fill=INK + (255,), anchor="mm")
    return sprite("tile", w, h, fn)

def truck_spr():
    w, h = 600, 280
    def fn(d, k, im):
        K = lambda *p: [v * k for v in p]
        d.rounded_rectangle(K(10, 20, 410, 222), radius=int(10 * k), fill=(248, 242, 224, 255), outline=INK + (255,), width=int(7 * k))
        for x in range(40, 400, 46): d.line(K(x, 34, x, 208), fill=(200, 192, 172, 255), width=int(3 * k))
        d.text(K(210, 92), "BANANAS", font=font("S", int(62 * k)), fill=INK + (255,), anchor="mm")
        draw_sub = Image.new("RGBA", (int(150 * k), int(80 * k)), (0, 0, 0, 0)); draw_banana(ImageDraw.Draw(draw_sub), k, 150, 80, 5)
        im.alpha_composite(draw_sub, (int(135 * k), int(128 * k)))
        d.polygon(K(420, 70, 520, 70, 585, 140, 590, 222, 420, 222), fill=RED + (255,), outline=INK + (255,))
        d.line(K(420, 70, 520, 70, 585, 140, 590, 222, 420, 222, 420, 70), fill=INK + (255,), width=int(7 * k), joint="curve")
        d.polygon(K(445, 88, 512, 88, 560, 140, 445, 140), fill=(190, 220, 228, 255), outline=INK + (255,))
        d.line(K(445, 88, 512, 88, 560, 140, 445, 140, 445, 88), fill=INK + (255,), width=int(5 * k))
        d.rectangle(K(10, 214, 592, 232), fill=INK + (255,))
        for x in (90, 300, 500):
            d.ellipse(K(x - 44, 196, x + 44, 280 - 4), fill=INK + (255,))
            d.ellipse(K(x - 18, 220, x + 18, 256), fill=GREY + (255,))
    return sprite("truck", w, h, fn)

def gate_spr():
    w, h = 420, 420
    def fn(d, k, im):
        K = lambda *p: [v * k for v in p]
        for x in (30, 330):
            d.rounded_rectangle(K(x, 70, x + 60, 412), radius=int(8 * k), fill=(212, 208, 198, 255), outline=INK + (255,), width=int(7 * k))
            for y in range(110, 400, 40): d.line(K(x + 14, y, x + 46, y), fill=INK + (255,), width=int(3 * k))
        d.rounded_rectangle(K(18, 40, 402, 104), radius=int(8 * k), fill=YEL + (255,), outline=INK + (255,), width=int(7 * k))
        d.text(K(210, 72), "RADIATION PORTAL", font=font("B", int(38 * k)), fill=INK + (255,), anchor="mm")
        d.pieslice(K(176, 0, 244, 68), 180, 360, fill=(120, 30, 24, 255), outline=INK + (255,), width=int(5 * k))
        d.rectangle(K(170, 32, 250, 44), fill=INK + (255,))
    return sprite("gate", w, h, fn)

def person_spr(w=330, h=430):
    def fn(d, k, im):
        K = lambda *p: [v * k for v in p]
        cx = w / 2
        d.ellipse(K(cx - 62, 8, cx + 62, 132), fill=(255, 250, 236, 255), outline=INK + (255,), width=int(8 * k))
        d.rounded_rectangle(K(cx - 100, 150, cx + 100, 330), radius=int(60 * k), fill=(255, 250, 236, 255), outline=INK + (255,), width=int(8 * k))
        for sgn in (-1, 1):
            d.rounded_rectangle(K(cx + sgn * 112 - 26, 166, cx + sgn * 112 + 26, 320), radius=int(26 * k), fill=(255, 250, 236, 255), outline=INK + (255,), width=int(8 * k))
            d.rounded_rectangle(K(cx + sgn * 44 - 32, 300, cx + sgn * 44 + 32, 424), radius=int(28 * k), fill=(255, 250, 236, 255), outline=INK + (255,), width=int(8 * k))
        d.rounded_rectangle(K(cx - 92, 158, cx + 92, 322), radius=int(54 * k), fill=(255, 250, 236, 255))
        d.text(K(cx, 236), "K", font=font("O", int(70 * k)), fill=RED + (255,), anchor="mm")
    return sprite(("person", w, h), w, h, fn)

def qbox_spr():
    w, h = 330, 340
    def fn(d, k, im):
        K = lambda *p: [v * k for v in p]
        for i in range(0, 4):
            pass
        x0, y0, x1, y1 = 12, 12, w - 12, h - 12
        dash = 26
        for x in range(x0, x1, dash * 2):
            d.line(K(x, y0, min(x + dash, x1), y0), fill=INK + (255,), width=int(7 * k)); d.line(K(x, y1, min(x + dash, x1), y1), fill=INK + (255,), width=int(7 * k))
        for y in range(y0, y1, dash * 2):
            d.line(K(x0, y, x0, min(y + dash, y1)), fill=INK + (255,), width=int(7 * k)); d.line(K(x1, y, x1, min(y + dash, y1)), fill=INK + (255,), width=int(7 * k))
        d.text(K(w / 2, h / 2 + 6), "?", font=font("O", int(250 * k)), fill=INK + (255,), anchor="mm")
    return sprite("qbox", w, h, fn)

def trefoil(d, cx, cy, r, col, bg, k=1.0):
    d.ellipse([k * (cx - r), k * (cy - r), k * (cx + r), k * (cy + r)], fill=bg + (255,))
    for i in range(3):
        a0 = -90 + 120 * i - 30
        d.pieslice([k * (cx - r * 0.86), k * (cy - r * 0.86), k * (cx + r * 0.86), k * (cy + r * 0.86)], a0, a0 + 60, fill=col + (255,))
    d.ellipse([k * (cx - r * 0.3), k * (cy - r * 0.3), k * (cx + r * 0.3), k * (cy + r * 0.3)], fill=bg + (255,))
    d.ellipse([k * (cx - r * 0.18), k * (cy - r * 0.18), k * (cx + r * 0.18), k * (cy + r * 0.18)], fill=col + (255,))

# ---------------- static case ----------------
def make_case():
    Y, X = np.mgrid[0:H, 0:W].astype(np.float32)
    mott = fbm(1, H, W, [500, 160, 50], [1, 0.5, 0.25]); peel = fbm(2, H, W, [6, 3], [1, 0.6])
    col = np.array(YEL, np.float32) * (0.92 + 0.10 * mott[..., None] + 0.05 * (peel[..., None] - 0.5))
    # light from the top-left, darker toward the edges
    lg = np.clip(1.06 - 0.10 * (X / W) - 0.12 * (Y / H), 0.85, 1.1)
    ed = np.minimum(np.minimum(X, W - 1 - X), np.minimum(Y, H - 1 - Y))
    col *= (lg * (0.80 + 0.20 * np.clip(ed / 40, 0, 1)))[..., None]
    img = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(img)
    # pressed groove around the face
    d.rounded_rectangle([22, 22, W - 22, H - 22], radius=40, outline=(150, 108, 20), width=3)
    d.rounded_rectangle([25, 25, W - 19, H - 19], radius=40, outline=(255, 226, 120), width=2)
    # chips on the edges (dark metal showing)
    rr = random.Random(98)
    for _ in range(26):
        side = rr.randint(0, 3); p = rr.uniform(0.05, 0.95); s = rr.uniform(3, 9)
        x, y = [(p * W, rr.uniform(4, 16)), (p * W, H - rr.uniform(4, 16)), (rr.uniform(4, 16), p * H), (W - rr.uniform(4, 16), p * H)][side]
        pts = [(x + s * math.cos(a) * rr.uniform(0.5, 1.3), y + s * math.sin(a) * rr.uniform(0.5, 1.3)) for a in np.linspace(0, 2 * math.pi, 7)[:-1]]
        d.polygon(pts, fill=(70, 62, 52))
    # screws
    for sx, sy in ((48, 48), (W - 48, 48), (48, H - 52), (W - 48, H - 52)):
        d.ellipse([sx - 15, sy - 15, sx + 15, sy + 15], fill=(120, 116, 108), outline=(60, 56, 50), width=2)
        d.ellipse([sx - 12, sy - 12, sx + 10, sy + 10], fill=(176, 172, 162))
        a = rr.uniform(0, math.pi)
        d.line([(sx - 11 * math.cos(a), sy - 11 * math.sin(a)), (sx + 11 * math.cos(a), sy + 11 * math.sin(a))], fill=(60, 56, 50), width=4)
    # name plate
    d.rounded_rectangle([70, 70, 852, 190], radius=14, fill=(24, 22, 20))
    d.rounded_rectangle([80, 80, 842, 180], radius=10, outline=(200, 160, 40), width=2)
    pl = Image.new("RGBA", (200, 200), (0, 0, 0, 0)); trefoil(ImageDraw.Draw(pl), 100, 100, 90, (24, 22, 20), YEL, 1.0)
    img.paste(pl.resize((76, 76), Image.LANCZOS), (98, 92), pl.resize((76, 76), Image.LANCZOS))
    d.text((196, 118), "RADIATION SURVEY METER", font=font("S", 46), fill=CREAM, anchor="lm")
    d.text((198, 160), "MODEL SF-98  ·  SOUNDS FAKE LABS", font=font("M", 20), fill=SAFE, anchor="lm")
    # count lamp bezel + label
    d.ellipse([890, 80, 1000, 190], fill=(64, 62, 58)); d.ellipse([896, 86, 994, 184], fill=(150, 146, 136))
    d.ellipse([904, 94, 986, 176], fill=(40, 38, 36))
    d.text((945, 205), "COUNT", font=font("B", 24), fill=INK, anchor="mm")
    # meter window bezel with soft drop shadow
    sh = Image.new("L", (W, H), 0); ImageDraw.Draw(sh).rounded_rectangle([64, 220, 1016, 1452], radius=46, fill=255)
    sh = cv2.GaussianBlur(np.asarray(sh).astype(np.float32) / 255, (0, 0), 14)
    base = np.asarray(img).astype(np.float32)
    shs = np.roll(np.roll(sh, 10, 0), 6, 1)[..., None] * 0.4
    base = base * (1 - shs)
    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(img)
    d.rounded_rectangle([64, 214, 1016, 1446], radius=46, fill=(30, 28, 26))
    d.rounded_rectangle([70, 220, 1010, 1440], radius=42, outline=(80, 76, 70), width=3)
    # caption label plate
    d.rounded_rectangle([46, 1490, 1034, 1728], radius=24, fill=(24, 22, 20))
    d.rounded_rectangle([54, 1498, 1026, 1720], radius=18, outline=(70, 66, 60), width=2)
    for sx, sy in ((74, 1518), (1006, 1518), (74, 1700), (1006, 1700)):
        d.ellipse([sx - 7, sy - 7, sx + 7, sy + 7], fill=(110, 106, 98))
    # bottom row: range knob ring labels, speaker grille, audio knob
    for i, lab in enumerate(("×1", "×10", "×100")):
        a = math.radians(-60 + 60 * i)
        d.text((180 + 74 * math.sin(a) * 1.25, 1814 - 74 * math.cos(a)), lab, font=font("B", 24), fill=INK, anchor="mm")
    d.text((180, 1876), "RANGE", font=font("B", 22), fill=INK, anchor="mm")
    for gy in range(1762, 1858, 22):
        for gx in range(360, 730, 22):
            d.ellipse([gx - 7, gy - 7, gx + 7, gy + 7], fill=(150, 108, 20)); d.ellipse([gx - 6, gy - 6, gx + 5, gy + 5], fill=(30, 26, 22))
    d.text((900, 1872), "AUDIO", font=font("B", 22), fill=INK, anchor="mm")
    d.ellipse([846, 1752, 954, 1860], fill=(34, 32, 30)); d.ellipse([856, 1762, 944, 1850], fill=(52, 50, 46))
    d.line([(900, 1764), (900, 1790)], fill=CREAM, width=5)
    # progress slot
    d.rounded_rectangle([64, 1890, 1016, 1904], radius=7, fill=(40, 36, 30))
    return np.asarray(img).astype(np.float32)

CASE = make_case()
paper = fbm(3, CH, CW, [300, 90, 20, 4], [1, 0.4, 0.2, 0.15])
fib = fbm(4, CH, CW, [3, 1], [1, 0.4])
YY, XX = np.mgrid[0:CH, 0:CW].astype(np.float32)
cvig = 1 - 0.10 * (((XX - CW / 2) / CW) ** 2 + ((YY - CH * 0.45) / CH) ** 2) * 2.4
PAPER = (np.array(CREAM, np.float32) * (0.95 + 0.05 * paper[..., None] + 0.03 * (fib[..., None] - 0.5))) * cvig[..., None]
INKTEX = np.ones((H, W), np.float32)
INKTEX[CY0:CY1, CX0:CX1] = 0.86 + 0.14 * fbm(5, CH, CW, [8, 3, 1], [1, 0.6, 0.5])
cmask = Image.new("L", (W, H), 0); ImageDraw.Draw(cmask).rounded_rectangle([CX0, CY0, CX1, CY1], radius=26, fill=255)
CMASK = (np.asarray(cmask).astype(np.float32) / 255)[CY0:CY1, CX0:CX1][..., None]
# glass: inner shadow + diagonal glare
inner = cv2.GaussianBlur(1 - CMASK[..., 0], (0, 0), 16)
GL_SH = np.clip(inner * 1.6, 0, 0.6)[..., None]
gx = (XX + YY * 0.55) / (CW + CH * 0.55)
GLARE = (0.10 * np.exp(-((gx - 0.18) / 0.06) ** 2) + 0.05 * np.exp(-((gx - 0.30) / 0.025) ** 2))
GLARE = (GLARE * (1 - 0.6 * YY / CH))[..., None]

def ang(v): return math.radians(-AMAX + 2 * AMAX * v)
def apt(v, r): a = ang(v); return (PVX + r * math.sin(a) - CX0, PVY - r * math.cos(a) - CY0)

def scale_layer(key, labels, unit, zone="red"):
    if key in _SP: return _SP[key]
    im = Image.new("RGBA", (2 * CW, 2 * CH), (0, 0, 0, 0)); d = ImageDraw.Draw(im); k = 2
    box = [k * (PVX - CX0 - R), k * (PVY - CY0 - R), k * (PVX - CX0 + R), k * (PVY - CY0 + R)]
    a0, a1 = -90 - AMAX, -90 + AMAX
    def band(v0, v1, col, r0, r1):
        b = [k * (PVX - CX0 - r1), k * (PVY - CY0 - r1), k * (PVX - CX0 + r1), k * (PVY - CY0 + r1)]
        d.arc(b, a0 + 2 * AMAX * v0, a0 + 2 * AMAX * v1, fill=col + (255,), width=int(k * (r1 - r0)))
    if zone == "red": band(0.78, 1.0, RED, R + 2, R + 20)
    elif zone == "end":
        band(0.0, 0.24, GREY, R + 2, R + 20); band(0.76, 1.0, GRN, R + 2, R + 20)
    d.arc(box, a0, a1, fill=INK + (255,), width=int(k * 5))
    n = 50
    for i in range(n + 1):
        v = i / n; L = 34 if i % 10 == 0 else (22 if i % 5 == 0 else 13)
        x0, y0 = apt(v, R); x1, y1 = apt(v, R - L)
        d.line([(k * x0, k * y0), (k * x1, k * y1)], fill=INK + (255,), width=int(k * (5 if i % 10 == 0 else 3)))
    for i, lab in enumerate(labels):
        v = i / (len(labels) - 1); x, y = apt(v, R - 78) if zone == "end" else apt(v, R + 44)
        fk = "O" if zone == "end" else "M"; fs = 46 if zone == "end" else 30
        col = (GREY if (zone == "end" and i == 0) else GRN if (zone == "end" and i == len(labels) - 1) else INK)
        d.text((k * x, k * y), lab, font=font(fk, int(fs * k)), fill=col + (255,), anchor="mm")
    d.text((k * 70, k * (CH - 44)), unit, font=font("M", int(22 * k)), fill=INK + (255,), anchor="lm")
    d.text((k * (CW - 70), k * (CH - 44)), "SF-98", font=font("M", int(22 * k)), fill=INK + (255,), anchor="rm")
    im = im.resize((CW, CH), Image.LANCZOS); a = np.asarray(im).astype(np.float32) / 255
    _SP[key] = (a[..., :3] * 255, a[..., 3]); return _SP[key]

def blank(key, labels, unit, zone="red"):
    card = PAPER.copy(); rgb, al = scale_layer(key, labels, unit, zone)
    aa = (al * INKTEX[CY0:CY1, CX0:CX1])[..., None]
    return card * (1 - aa) + rgb * aa

def rings(card, cx, cy, r0, n, t, col=INK, gap=34, span=(200, 340), w=6, speed=1.6):
    """Printed radiation 'waves': arcs travelling outward, fading."""
    for i in range(n):
        ph = (t * speed + i / n) % 1.0; r = r0 + gap * n * ph; a = (1 - ph) * min(1, ph * 6)
        if a <= 0.02: continue
        ov = card.copy()
        for s0, s1 in (span, (span[0] - 180, span[1] - 180)):
            cv2.ellipse(ov, (int(cx - CX0), int(cy - CY0)), (int(r), int(r)), 0, s0, s1, col, w, cv2.LINE_AA)
        card[:] = card * (1 - a) + ov * a

# ---------------- scenes (return card arrays) ----------------
def c_hook(ln, lt, t):
    card = blank("s_hook", ["0", "1", "2", "3", "4", "5"], "COUNTS")
    rings(card, 500, 1090, 230, 3, t, gap=40, span=(-35, 35), w=7)
    rings(card, 500, 1090, 230, 3, t + 0.17, gap=40, span=(145, 215), w=7)
    put(card, banana_spr(470, 260, 7), 500, 1085, rot=4 + 2 * math.sin(t * 2.2), ox=CX0, oy=CY0)
    title(card, "BANANAS ARE", 112, 540, 335, 1, 0)
    title(card, "RADIOACTIVE.", 150, 540, 480, 1, 0, col=RED)
    stamp(card, "SERIOUSLY", 50, 540, 650, lt, kw(ln, "Seriously") - 0.03, rot=-5)
    return card

def c_tease(ln, lt, t):
    card = blank("s_tease", ["0", "1", "2", "3", "4", "5"], "COUNTS")
    title(card, "SOMETHING ELSE", 100, 540, 320, lt, 0.0)
    title(card, "IS EVEN MORE", 100, 540, 435, lt, kw(ln, "even") - 0.05)
    title(card, "RADIOACTIVE", 124, 540, 562, lt, kw(ln, "radioactive") - 0.08, col=RED)
    u = eout(seq(lt, 0.05, 0.3))
    put(card, qbox_spr(), 540, 1090 + 30 * (1 - u), a=u, rot=2 * math.sin(t * 3), ox=CX0, oy=CY0)
    stamp(card, "WAIT FOR IT", 44, 560, 1110, lt, kw(ln, "radioactive") + 0.2, rot=-10)
    return card

DOTS = [(x, y) for y in range(9) for x in range(33)]
def c_k40(ln, lt, t):
    card = blank("s_k40", ["0", "1", "2", "3", "4", "5"], "COUNTS")
    title(card, "FULL OF POTASSIUM", 96, 540, 318, lt, 0.0)
    a40 = kw(ln, "potassium-40") - 0.05
    tiny = kw(ln, "tiny") - 0.1
    u = seq(lt, tiny, 0.5)
    if u > 0:
        n = int(len(DOTS) * u)
        for i, (x, y) in enumerate(DOTS[:n]):
            cv2.circle(card, (int(176 + x * 22 - CX0), int(440 + y * 22 - CY0)), 6, (120, 114, 104), -1, cv2.LINE_AA)
    if lt > a40:
        p = (lt - a40); hx, hy = int(176 + 21 * 22 - CX0), int(440 + 5 * 22 - CY0)
        ov = card.copy(); rr_ = int(10 + 26 * (p * 1.4 % 1.0)); cv2.circle(ov, (hx, hy), rr_, RED, 4, cv2.LINE_AA)
        card[:] = card * (1 - (1 - (p * 1.4 % 1.0)) * 0.9) + ov * ((1 - (p * 1.4 % 1.0)) * 0.9)
        cv2.circle(card, (hx, hy), 10, RED, -1, cv2.LINE_AA)
        title(card, "0.012% IS K-40", 92, 540, 688, lt, a40, col=RED)
    u = eout(seq(lt, 0.0, 0.28))
    put(card, tile_spr(), 540, 1100 + 40 * (1 - u), a=u, rot=-3, ox=CX0, oy=CY0)
    return card

def c_truck(ln, lt, t):
    card = blank("s_truck", ["0", "10", "20", "30", "40", "50"], "COUNTS")
    title(card, "A TRUCKLOAD", 116, 540, 330, lt, 0.0)
    al_t = kw(ln, "alarms") - 0.1
    title(card, "SETS OFF ALARMS", 104, 540, 460, lt, kw(ln, "set") - 0.05, col=RED)
    gy = 1290
    cv2.line(card, (40, gy - CY0), (CW - 40, gy - CY0), INK, 5, cv2.LINE_AA)
    put(card, gate_spr(), 650, gy - 164, sc=0.8, ox=CX0, oy=CY0)
    on = lt > al_t and int((lt - al_t) * 6) % 2 == 0
    if lt > al_t:
        bx, by = 650, gy - 164 - 168 + 27
        if on:
            ov = card.copy(); cv2.ellipse(ov, (bx - CX0, by - CY0), (34, 34), 0, 180, 360, (255, 70, 50), -1, cv2.LINE_AA)
            for k_ in range(7):
                a = math.radians(-180 + 30 * k_ + 0.0); cv2.line(ov, (int(bx - CX0 + 50 * math.cos(a)), int(by - CY0 + 50 * math.sin(a))), (int(bx - CX0 + 90 * math.cos(a)), int(by - CY0 + 90 * math.sin(a))), RED, 7, cv2.LINE_AA)
            card[:] = ov
        stamp(card, "ALARM!", 60, 650, 640, lt, al_t, rot=6)
    x = -260 + 780 * eout(seq(lt, 0.0, 1.5))
    put(card, truck_spr(), x, gy - 118 + 2 * math.sin(t * 20), sc=0.82, ox=CX0, oy=CY0)
    # front post in front of the truck (depth)
    gr, ga = gate_spr(); put(card, (gr[:, 330 - 4:394], ga[:, 330 - 4:394]), 650 + 0.8 * (360 - 210), gy - 164, sc=0.8, ox=CX0, oy=CY0)
    return card

def c_dose(ln, lt, t):
    card = blank("s_dose", ["0", ".1", ".2", ".3", ".4", ".5"], "µSv")
    title(card, "ONE BANANA =", 104, 540, 325, lt, 0.0)
    title(card, "0.1 µSv", 210, 540, 548, lt, kw(ln, "about") - 0.05, col=RED)
    u = eout(seq(lt, 0.05, 0.3))
    put(card, banana_spr(380, 210, 6), 560, 1150 + 30 * (1 - u), a=u, rot=-6, ox=CX0, oy=CY0)
    stamp(card, "HARMLESS", 66, 600, 960, lt, kw(ln, "harmless") - 0.03, col=GRN, rot=-9)
    return card

def c_day(ln, lt, t):
    card = blank("s_day", ["0", "20", "40", "60", "80", "100"], "BANANAS")
    title(card, "100 BANANAS", 120, 540, 330, lt, 0.0)
    title(card, "= 1 NORMAL DAY", 96, 540, 455, lt, kw(ln, "normal") - 0.1, col=RED)
    a0, a1 = 0.1, max(0.6, kw(ln, "normal") + 0.2)
    u = seq(lt, a0, a1 - a0); n = int(round(100 * u))
    cnt = txt_spr(f"{n:03d} / 100", "M", 58, INK); put(card, cnt, 540, 610, ox=CX0, oy=CY0)
    bs = banana_spr(46, 28, 3)
    for i in range(n):
        r_, c_ = divmod(i, 10)
        pu = min(1.0, (u * 100 - i) / 3.0)
        put(card, bs, 312 + c_ * 51, 958 + r_ * 33, sc=0.6 + 0.4 * back(pu), ox=CX0, oy=CY0, ink=False)
    return card

def c_you(ln, lt, t):
    card = blank("s_you", ["0", "1", "2", "3", "4", "5"], "COUNTS ×10")
    title(card, "WHAT'S MORE", 96, 540, 308, lt, 0.0)
    title(card, "RADIOACTIVE?", 96, 540, 400, lt, kw(ln, "radioactive") - 0.1)
    yu = kw(ln, "You!") - 0.05
    if lt > yu:
        rings(card, 540, 1080, 190, 4, t, gap=34, span=(-60, 60), w=6, speed=1.2)
        rings(card, 540, 1080, 190, 4, t + 0.12, gap=34, span=(120, 240), w=6, speed=1.2)
    title(card, "YOU.", 220, 540, 580, lt, yu, col=RED, dur=0.12)
    title(card, "HUNDREDS OF TIMES A BANANA", 46, 540, 722, lt, kw(ln, "hundreds") - 0.05)
    u = eout(seq(lt, yu, 0.25)) if lt > 0 else 0
    put(card, person_spr(), 540, 1095 + 40 * (1 - u), sc=0.92, a=u, ox=CX0, oy=CY0)
    return card

def c_end(ln, lt, t):
    card = blank("s_end", ["FAKE", "", "", "", "", "TRUE"], "", zone="end")
    title(card, "SOUNDS", 112, 540, 330, 1, 0)
    title(card, "FAKE?", 170, 540, 492, lt, -0.1, col=RED, dur=0.1)
    ca = wt(ln, 2) - 0.03
    title(card, "IT'S TRUE.", 112, 540, 1010,  lt, ca + 0.05, col=GRN)
    title(card, "FOLLOW FOR MORE", 54, 540, 1125, lt, kw(ln, "Follow") - 0.05)
    return card

SCN = {"hook": c_hook, "tease": c_tease, "k40": c_k40, "truck": c_truck, "dose": c_dose, "day": c_day,
       "you": c_you, "end": c_end}

# ---------------- needle: target + Geiger clicks + damped spring ----------------
def line_at(t):
    cur = LINES[0]
    for ln in LINES:
        if ln["_s"] <= t: cur = ln
    return cur

def target(t):
    ln = line_at(t); typ = ln["scene"]["type"]; lt = t - ln["_s"] if ln is not LINES[0] else t
    if typ == "hook": return 0.72 + 0.04 * math.sin(t * 5)
    if typ == "tease": return 0.38
    if typ == "k40": return 0.5
    if typ == "truck": return 0.3 + 0.62 * ease(seq(lt, kw(ln, "set") - 0.3, 0.9))
    if typ == "dose": return 0.2
    if typ == "day":
        a1 = max(0.6, kw(ln, "normal") + 0.2); return 0.05 + 0.75 * seq(lt, 0.1, a1 - 0.1)
    if typ == "you": return 0.3 if lt < kw(ln, "You!") - 0.05 else 1.03
    if typ == "end": return 0.0 if lt < wt(ln, 2) - 0.03 else 1.0
    return 0.3

def rate(t):
    ln = line_at(t); typ = ln["scene"]["type"]; lt = t - ln["_s"]
    v = target(t)
    base = {"hook": 9, "tease": 3, "k40": 5, "truck": 4, "dose": 2, "day": 3, "you": 4, "end": 4}[typ]
    return base + 42 * max(0.0, v - 0.55) / 0.45

rngc = np.random.default_rng(980)
CLICKS = []; tc = 0.0
while tc < total:
    tc += rngc.exponential(1.0 / max(0.5, rate(tc)))
    CLICKS.append(tc)
CLICKS = np.array(CLICKS[:-1])

DT = 1 / 240.0; NS = int(total / DT) + 2
VAL = np.zeros(NS, np.float32)
v, vel = target(0.0), 0.0; ci = 0
for i in range(NS):
    tt_ = i * DT
    while ci < len(CLICKS) and CLICKS[ci] <= tt_:
        vel += 0.55 * (1 if rngc.random() < 0.7 else -0.6); ci += 1
    acc = 90 * (target(tt_) - v) - 13 * vel
    vel += acc * DT; v += vel * DT
    if v > 1.04: v, vel = 1.04, -abs(vel) * 0.3
    if v < -0.02: v, vel = -0.02, abs(vel) * 0.3
    VAL[i] = v
def needle_val(t): return float(VAL[min(NS - 1, int(t / DT))])
def lamp(t):
    j = np.searchsorted(CLICKS, t) - 1
    return 0.0 if j < 0 else float(np.exp(-(t - CLICKS[j]) * 40))

# range knob position per scene
KPOS = {"hook": 1, "tease": 0, "k40": 1, "truck": 2, "dose": 0, "day": 1, "you": 2, "end": 1}
def knob_angle(t):
    ln = line_at(t); i = LINES.index(ln); p1 = KPOS[ln["scene"]["type"]]
    if i == 0: return -60 + 60 * p1
    p0 = KPOS[LINES[i - 1]["scene"]["type"]]; u = back(seq(t - ln["_s"], 0, 0.16))
    return -60 + 60 * (p0 + (p1 - p0) * u)

# ---------------- music ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(98)
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def pluckb(at, m_, g=0.1):
    x = np.arange(int(0.5 * SR)) / SR; f = mf(m_)
    s = (np.sin(2 * np.pi * f * x) + 0.35 * np.sin(4 * np.pi * f * x) + 0.12 * np.sin(6 * np.pi * f * x)) * np.exp(-x * 9)
    place(music, at, s.astype(np.float32), g)
def vib(at, ms, g=0.03):
    x = np.arange(int(1.2 * SR)) / SR
    s = sum(np.sin(2 * np.pi * mf(m_) * x) * (1 + 0.25 * np.sin(2 * np.pi * 5.5 * x)) for m_ in ms) * np.exp(-x * 3.2)
    s += sum(0.2 * np.sin(2 * np.pi * mf(m_) * 4 * x) * np.exp(-x * 14) for m_ in ms)
    place(music, at, s.astype(np.float32), g)
def brush(at, g=0.02):
    x = np.arange(int(0.12 * SR)) / SR
    nz = rngm.normal(0, 1, len(x)); nz = nz - np.convolve(nz, np.ones(3) / 3, mode="same")
    place(music, at, (nz * np.exp(-x * 30)).astype(np.float32), g)
def gclick(at, g=0.11):
    x = np.arange(int(0.012 * SR)) / SR
    s = rngm.normal(0, 1, len(x)) * np.exp(-x * 900) + 0.6 * np.sin(2 * np.pi * 3100 * x) * np.exp(-x * 500)
    place(music, at, s.astype(np.float32), g)
def clunk(at, g=0.25):
    x = np.arange(int(0.09 * SR)) / SR
    s = np.sin(2 * np.pi * (180 + 200 * np.exp(-x * 80)) * x) * np.exp(-x * 45) + rngm.normal(0, 0.5, len(x)) * np.exp(-x * 200)
    place(music, at, s.astype(np.float32), g)
BPM = 116; Q = 60 / BPM
BASS = [36, 39, 43, 44, 43, 39, 41, 42,  36, 39, 43, 46, 44, 43, 39, 38]
CH_ = [[60, 63, 67, 70], [56, 60, 63, 67], [53, 56, 60, 63], [55, 59, 62, 65]]
b = 0
while b * Q < total - 0.2:
    pluckb(b * Q, BASS[b % 16], 0.12 if b % 2 == 0 else 0.09)
    if b % 2 == 1: vib(b * Q, CH_[(b // 4) % 4], 0.022)
    brush(b * Q + Q / 2, 0.015); brush(b * Q + Q * 0.83, 0.008)
    b += 1
for c in CLICKS: gclick(float(c), 0.10)
tr = SC["truck"]; a_al = tr["_s"] + kw(tr, "alarms") - 0.1
k_ = 0
while a_al + k_ * 0.34 < tr["_se"]:
    x = np.arange(int(0.16 * SR)) / SR; f = 880 if k_ % 2 == 0 else 660
    s = np.sign(np.sin(2 * np.pi * f * x)) * 0.5 * np.minimum(1, x * 200) * np.minimum(1, (0.16 - x) * 200)
    place(music, a_al + k_ * 0.34, s.astype(np.float32), 0.035); k_ += 1
hook_hit(music, 0.3)
for i, ln in enumerate(LINES):
    s0 = ln["_s"]
    if i > 0: whoosh(music, s0, 0.10, 0.3); clunk(s0, 0.22)
    if ln["scene"]["type"] == "end":
        c = s0 + wt(ln, 2)
        for j, m_ in enumerate((72, 75, 79, 84)): vib(c + j * 0.07, [m_], 0.05)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
_CW = {}
def cap_word(wd, size):
    k = (wd, size)
    if k not in _CW:
        f = font("B", size); tw = f.getlength(wd); pad = 10
        im = Image.new("L", (int(tw + 2 * pad), int(size * 1.4 + 2 * pad)), 0)
        ImageDraw.Draw(im).text((pad, pad + size * 0.7), wd, font=f, fill=255, anchor="lm")
        _CW[k] = (np.asarray(im).astype(np.float32) / 255, int(tw), pad)
    return _CW[k]
def blendm(img, x0, y0, col, a):
    h, w = a.shape; X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    aa = a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None]
    img[Y0:Y1, X0:X1] = img[Y0:Y1, X0:X1] * (1 - aa) + np.array(col, np.float32) * aa
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 92
    def width(sz): return sum(cap_word(w_, sz)[1] for w_ in ws) + 24 * (len(ws) - 1)
    while width(size) > 920 and size > 50: size -= 4
    x = (W - width(size)) / 2
    for i, w_ in zip(g, ws):
        m, tw, pad = cap_word(w_, size); act = words[i][1] <= t < words[i][2]
        blendm(img, int(x - pad), int(CAP_Y - m.shape[0] / 2), SAFE if act else CREAM, m)
        x += tw + 24

# ---------------- frame ----------------
ROLL = 0.28
def card_at(ln, lt, t): return SCN[ln["scene"]["type"]](ln, lt, t)
def frame_img(t, fi):
    ln = line_at(t); i = LINES.index(ln)
    lt = t - ln["_s"] if i else t
    card = card_at(ln, lt, t)
    if i > 0 and lt < ROLL:
        prev = LINES[i - 1]; old = card_at(prev, prev["_se"] - prev["_s"], t)
        u = ease(lt / ROLL); off = int(CH * u)
        both = np.concatenate([old, card], 0)[off:off + CH]
        k = int(3 + 60 * math.sin(math.pi * u))
        card = cv2.blur(both, (1, k)) if k > 2 else both
        # drum shading: darker near the moving seam
        sy = CH - off; sh = 1 - 0.35 * np.exp(-((YY[:, :1] - sy) / 90) ** 2) * math.sin(math.pi * u)
        card = card * sh[..., None]
    # needle (with soft shadow) over the card
    v = needle_val(t); a = ang(v)
    px, py = PVX - CX0, PVY - CY0
    tip = (px + (R + 24) * math.sin(a), py - (R + 24) * math.cos(a)); tail = (px - 70 * math.sin(a), py + 70 * math.cos(a))
    shl = np.zeros((CH, CW), np.float32)
    cv2.line(shl, (int(tail[0] + 12), int(tail[1] + 14)), (int(tip[0] + 12), int(tip[1] + 14)), 1.0, 7, cv2.LINE_AA)
    shl = cv2.GaussianBlur(shl, (0, 0), 5)[..., None] * 0.35
    card = card * (1 - shl)
    cv2.line(card, (int(tail[0]), int(tail[1])), (int(tip[0]), int(tip[1])), INK, 6, cv2.LINE_AA)
    mid = (px + (R - 110) * math.sin(a), py - (R - 110) * math.cos(a))
    cv2.line(card, (int(mid[0]), int(mid[1])), (int(tip[0]), int(tip[1])), RED, 6, cv2.LINE_AA)
    cv2.circle(card, (int(px), int(py)), 44, (40, 38, 36), -1, cv2.LINE_AA)
    cv2.circle(card, (int(px), int(py)), 44, (90, 86, 80), 3, cv2.LINE_AA)
    cv2.circle(card, (int(px - 12), int(py - 12)), 12, (110, 106, 98), -1, cv2.LINE_AA)
    # glass
    card = card * (1 - GL_SH) + 255 * GLARE
    img = CASE.copy()
    reg = img[CY0:CY1, CX0:CX1]
    img[CY0:CY1, CX0:CX1] = reg * (1 - CMASK) + card * CMASK
    # count lamp
    L = lamp(t)
    cx_, cy_ = 945, 135
    lampc = np.array((90, 30, 22), np.float32) * (1 - L) + np.array((255, 150, 70), np.float32) * L
    cv2.circle(img, (cx_, cy_), 36, lampc.tolist(), -1, cv2.LINE_AA)
    cv2.circle(img, (cx_ - 11, cy_ - 12), 9, (255, 220, 200) if L > 0.3 else (150, 80, 70), -1, cv2.LINE_AA)
    if L > 0.02:
        y0, y1, x0, x1 = cy_ - 110, cy_ + 110, cx_ - 110, cx_ + 110
        img[y0:y1, x0:x1] += HALO * L
    # range knob
    ka = math.radians(knob_angle(t)); kx, ky = 180, 1814
    cv2.circle(img, (kx + 4, ky + 6), 46, (120, 90, 20), -1, cv2.LINE_AA)
    cv2.circle(img, (kx, ky), 46, (30, 28, 26), -1, cv2.LINE_AA)
    for j in range(16):
        aj = 2 * math.pi * j / 16
        cv2.circle(img, (int(kx + 44 * math.cos(aj)), int(ky + 44 * math.sin(aj))), 5, (50, 48, 44), -1, cv2.LINE_AA)
    cv2.circle(img, (kx, ky), 34, (48, 46, 42), -1, cv2.LINE_AA)
    cv2.line(img, (int(kx + 10 * math.sin(ka)), int(ky - 10 * math.cos(ka))), (int(kx + 40 * math.sin(ka)), int(ky - 40 * math.cos(ka))), CREAM, 6, cv2.LINE_AA)
    # progress
    pxp = 66 + (1014 - 66) * min(1.0, t / total)
    cv2.rectangle(img, (68, 1893), (int(pxp), 1901), RED, -1, cv2.LINE_AA)
    caption(img, t)
    return img

_hy, _hx = np.mgrid[-110:110, -110:110].astype(np.float32)
HALO = (np.exp(-(_hx ** 2 + _hy ** 2) / (2 * 42 ** 2)) * 120)[..., None] * np.array([1.0, 0.55, 0.25], np.float32)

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
