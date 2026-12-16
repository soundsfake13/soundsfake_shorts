"""Day 84 — CARD ROOM style (a shuffled deck is almost surely an order never seen before).
A private card room under a low pendant lamp, seen from the player's seat:
- deep emerald baize filling the frame: fibre noise + directional nap + soft mottling, a warm lamp hot-spot that falls
  off to dark corners, and a faded gold-leaf arc printed on the felt ('SHUFFLE · DEAL · MAKE HISTORY');
- the table edge is the caption bar: a padded oxblood leather bolster (cylindrical shading, specular band, leather grain,
  cream top stitching, brass nail heads) over a walnut apron that carries a gold progress bar;
- real-looking cards: ivory stock with paper tooth, rounded corners, procedural suits (hearts/diamonds/spades/clubs drawn
  from circles + polygons, lower pips flipped like real cards), standard pip layouts, original framed-monogram court
  cards, navy lattice backs with a gold frame; every card is a 2x sprite warped per frame with a lift-dependent shadow;
- clay chips (side view with edge inserts) stacked to compare powers of ten; one chip = x10;
- type: Playfair Display Black (gold-foil gradient or cream, felt-dark shadow) + Cinzel spaced labels; exponents are
  set as real superscripts;
- motion: fans breathe, cards deal, riffle and fly; scene cuts are a giant card back sliding across the screen;
- ending: FAKE card vs face-down card, a clay chip slides along a gold slot; the card flips to TRUE.
Music: original swing lounge bed in F (walking bass, brushes + ride, soft electric-piano comping), riffle on cuts,
card snaps, chip clacks, a stamp thud.
Usage: python3 engine/styles/day84_cardroom.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

FELT = (16, 92, 62); CREAM = (246, 238, 216); GOLD = (236, 190, 92); RED = (200, 34, 46); INK = (22, 22, 28)
NAVY = (22, 34, 86); OX = (112, 22, 30)
PF = "PlayfairDisplay.ttf"; CZ = "Cinzel[wght].ttf"; LN = ["lnum"]
_F = {}
def F(name, s, var="Black"):
    s = max(4, int(s)); k = (name, s, var)
    if k not in _F:
        f = ImageFont.truetype(f"{FONTS}/{name}", s)
        try: f.set_variation_by_name(var)
        except Exception: pass
        _F[k] = f
    return _F[k]

def fbm(h, w, seed, oct_=5, base=4, gain=0.55):
    r = np.random.default_rng(seed); acc = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    for o in range(oct_):
        gh = max(2, int(base * 2 ** o)); gw = max(2, int(base * 2 ** o * w / h))
        acc += amp * cv2.resize(r.normal(0, 1, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp; amp *= gain
    return acc / tot

def over(img, x0, y0, col, a):
    h, w = a.shape; X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    aa = a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None]
    c = col[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] if isinstance(col, np.ndarray) and col.ndim == 3 else np.array(col, np.float32)
    reg = img[Y0:Y1, X0:X1]; reg[:] = reg * (1 - aa) + c * aa
def darken(img, x0, y0, a, s):
    h, w = a.shape; X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    img[Y0:Y1, X0:X1] *= (1 - s * a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None])
def P(pts): return np.round(np.array(pts, np.float64) * 16).astype(np.int32)
def paint(img, color, draw, a=1.0, blur=0):
    m = np.zeros((H, W), np.uint8); draw(m)
    x, y, w, h = cv2.boundingRect(m)
    if w == 0: return
    pad = int(blur * 3); x0, y0 = max(0, x - pad), max(0, y - pad); x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    aa = m[y0:y1, x0:x1].astype(np.float32) / 255
    if blur: aa = cv2.GaussianBlur(aa, (0, 0), blur)
    aa = aa[..., None] * a
    reg = img[y0:y1, x0:x1]; reg[:] = reg * (1 - aa) + np.array(color, np.float32) * aa
def seq(lt, t0, d=0.5): return float(np.clip((lt - t0) / d, 0, 1))

# ---------------- gold foil ----------------
RX = [0, 0.25, 0.5, 0.72, 0.88, 1.0]
RC = np.array([(70, 44, 12), (138, 92, 30), (204, 154, 64), (240, 200, 110), (255, 232, 168), (255, 250, 226)], np.float32)
def ramp(s): return np.stack([np.interp(s, RX, RC[:, k]) for k in range(3)], -1).astype(np.float32)

# ---------------- table background ----------------
RAIL0, RAIL1 = 1512, 1736
def make_bg():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    lamp = np.clip(1 - np.hypot((xx - 540) / 1050, (yy - 700) / 1150), 0, 1) ** 1.3
    mott = fbm(H, W, 3, 5, 5)
    rg = np.random.default_rng(7)
    fib = cv2.GaussianBlur(rg.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.6)
    nap = cv2.filter2D(rg.normal(0, 1, (H, W)).astype(np.float32), -1, np.ones((1, 9), np.float32) / 9)
    nap = cv2.warpAffine(nap, cv2.getRotationMatrix2D((540, 960), 25, 1), (W, H), borderMode=cv2.BORDER_REFLECT)
    shade = 0.32 + 0.95 * lamp + 0.06 * mott + 0.05 * fib + 0.05 * nap
    img = np.array(FELT, np.float32) * shade[..., None]
    img += np.array((40, 30, 10), np.float32) * (lamp ** 3)[..., None] * 0.6  # warm lamp
    # printed gold arc on the felt
    m = Image.new("L", (W, H), 0); d = ImageDraw.Draw(m)
    cx, cy, R = 540, 2160, 860
    for rr in (R, R - 14, R - 120, R - 132):
        d.arc((cx - rr, cy - rr, cx + rr, cy + rr), 236, 304, fill=255, width=3)
    txt = "SHUFFLE  ·  DEAL  ·  MAKE HISTORY"; f = F(CZ, 40, "Bold")
    tot = sum(f.getlength(ch) + 6 for ch in txt); a = -math.pi / 2 - (tot / 2) / (R - 66)
    for ch in txt:
        wch = f.getlength(ch) + 6; am = a + (wch / 2) / (R - 66)
        tile = Image.new("L", (80, 80), 0); ImageDraw.Draw(tile).text((40, 40), ch, font=f, fill=255, anchor="mm")
        tile = tile.rotate(-math.degrees(am + math.pi / 2), resample=Image.BICUBIC)
        px, py = cx + (R - 66) * math.cos(am), cy + (R - 66) * math.sin(am)
        m.paste(255, (int(px - 40), int(py - 40)), tile)
        a += wch / (R - 66)
    mm = np.asarray(m).astype(np.float32) / 255 * (0.75 + 0.25 * fib.clip(-1, 1))
    img = img * (1 - 0.22 * mm[..., None]) + np.array(GOLD, np.float32) * 0.22 * mm[..., None] * (0.5 + lamp[..., None])
    # shadow of the rail on the felt
    img *= (1 - 0.55 * np.clip((yy - (RAIL0 - 70)) / 70, 0, 1) ** 2)[..., None]
    # leather rail
    v = np.clip((yy - RAIL0) / (RAIL1 - RAIL0), 0, 1); prof = np.sin(np.pi * v)
    grain = fbm(H, W, 11, 3, 40) * 0.5 + cv2.GaussianBlur(rg.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.2) * 0.6
    lc = np.array(OX, np.float32) * (0.35 + 0.8 * prof + 0.05 * grain)[..., None]
    spec_ = np.exp(-((v - 0.28) / 0.07) ** 2) * (0.6 + 0.4 * np.clip(1 - np.abs(xx - 540) / 700, 0, 1))
    lc += np.array((255, 200, 180), np.float32) * 0.22 * spec_[..., None]
    rail = ((yy >= RAIL0) & (yy < RAIL1)).astype(np.float32)
    rail = cv2.GaussianBlur(rail, (0, 0), 1.0)
    # walnut apron
    wg = fbm(H, W, 21, 4, 3); streak = cv2.resize(rg.normal(0, 1, (H // 4, 12)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    wood = np.array((70, 40, 22), np.float32) * (0.55 + 0.18 * wg + 0.12 * np.sin(yy * 0.35 + streak * 3 + xx * 0.004))[..., None]
    wood *= (1 - 0.5 * np.clip(1 - (yy - RAIL1) / 40, 0, 1))[..., None]
    woodm = (yy >= RAIL1).astype(np.float32)
    img = img * (1 - rail[..., None]) + lc * rail[..., None]
    img = img * (1 - woodm[..., None]) + wood * woodm[..., None]
    bg = img.astype(np.float32)
    # stitching + nail heads
    for x in range(20, W, 26):
        paint(bg, (226, 200, 170), lambda m, x=x: cv2.line(m, tuple(P((x, RAIL0 + 20))), tuple(P((x + 14, RAIL0 + 20))), 255, 2, cv2.LINE_AA, 4), 0.55)
    for x in range(30, W, 60):
        paint(bg, (0, 0, 0), lambda m, x=x: cv2.circle(m, tuple(P((x + 1, RAIL1 - 10))), 8 * 16, 255, -1, cv2.LINE_AA, 4), 0.5, blur=2)
        paint(bg, (170, 124, 50), lambda m, x=x: cv2.circle(m, tuple(P((x, RAIL1 - 12))), 7 * 16, 255, -1, cv2.LINE_AA, 4))
        paint(bg, (255, 236, 170), lambda m, x=x: cv2.circle(m, tuple(P((x - 2, RAIL1 - 14))), 40, 255, -1, cv2.LINE_AA, 4), 0.9)
    return bg
BG = make_bg()

# ---------------- text with superscripts ----------------
def pieces(segs, size, font, var):
    out = []
    for si, (t, kind) in enumerate(segs):
        if si: out.append((" ", kind, size, 0))
        for tok in re.split(r"(\^[^\s]+)", t):
            if not tok: continue
            if tok.startswith("^"): out.append((tok[1:], kind, int(size * 0.58), int(size * 0.44)))
            else: out.append((tok, kind, size, 0))
    ws = [F(font, s, var).getlength(t, features=LN) + (4 if r else 0) for t, k, s, r in out]
    return out, ws
_TL = {}
def put(img, segs, cx, cy, size, font=PF, a=1.0, maxw=980, shadow=0.8, var="Black", ol=0.6):
    segs = tuple((t, k) for t, k in segs)
    out, ws = pieces(segs, size, font, var)
    while sum(ws) > maxw and size > 24:
        size -= 2; out, ws = pieces(segs, size, font, var)
    key = (segs, size, font, var)
    if key not in _TL:
        pad = 26; w = int(sum(ws) + 2 * pad); h = int(size * 1.7 + 2 * pad); base = pad + size * 1.12
        masks = {}; x = pad
        for (t, kind, s, r), ww in zip(out, ws):
            if kind not in masks: masks[kind] = Image.new("L", (w, h), 0)
            ImageDraw.Draw(masks[kind]).text((x + (2 if r else 0), base - r), t, font=F(font, s, var), fill=255, anchor="ls", features=LN); x += ww
        masks = {k: np.asarray(v).astype(np.float32) / 255 for k, v in masks.items()}
        allm = sum(masks.values())
        sh = cv2.GaussianBlur(allm, (0, 0), max(3, size * 0.07))
        olm = cv2.GaussianBlur(cv2.dilate(allm, np.ones((3, 3), np.uint8)), (0, 0), 1.3)
        cols = []
        for kind, m in masks.items():
            if kind == "gold":
                yy = np.linspace(0, 1, h, dtype=np.float32)[:, None]
                top = (base - size * 0.78) / h; bot = base / h
                u = np.clip((yy - top) / max(1e-3, bot - top), 0, 1)
                s_ = 0.95 - 0.55 * u + 0.25 * np.exp(-((u - 0.55) / 0.08) ** 2)
                g = ramp(np.clip(s_, 0, 1)) * np.ones((1, w, 1), np.float32)
                cols.append((g, m))
            else:
                cols.append((np.array({"cream": CREAM, "red": RED, "ink": INK, "navy": NAVY}[kind], np.float32), m))
        _TL[key] = (sh, olm, cols, w, h, base)
    sh, olm, cols, w, h, base = _TL[key]
    x0, y0 = int(cx - w / 2), int(cy - (base - size * 0.36))
    darken(img, x0 + 5, y0 + int(size * 0.08), sh, shadow * a)
    darken(img, x0, y0, olm, ol * a)
    for c, m in cols: over(img, x0, y0, c, m * a)
    return size
def text_w(segs, size, font=PF, var="Black"):
    return sum(pieces(tuple(segs), size, font, var)[1])

# ---------------- cards ----------------
SS = 2; CW, CH = 200, 280; SW, SH = CW * SS, CH * SS
def suit(d, s, cx, cy, sz, fill=255, flip=False):
    k = -1 if flip else 1
    def Y(dy): return cy + k * dy * sz
    if s == "H":
        r = 0.27 * sz
        for dx in (-0.25, 0.25): d.ellipse((cx + dx * sz - r, Y(-0.14) - r, cx + dx * sz + r, Y(-0.14) + r), fill=fill)
        d.polygon([(cx - 0.515 * sz, Y(-0.06)), (cx + 0.515 * sz, Y(-0.06)), (cx, Y(0.5))], fill=fill)
    elif s == "D":
        d.polygon([(cx, Y(-0.52)), (cx + 0.38 * sz, Y(0)), (cx, Y(0.52)), (cx - 0.38 * sz, Y(0))], fill=fill)
    elif s == "S":
        r = 0.26 * sz
        for dx in (-0.24, 0.24): d.ellipse((cx + dx * sz - r, Y(0.08) - r, cx + dx * sz + r, Y(0.08) + r), fill=fill)
        d.polygon([(cx - 0.495 * sz, Y(0.0)), (cx + 0.495 * sz, Y(0.0)), (cx, Y(-0.52))], fill=fill)
        d.polygon([(cx, Y(0.05)), (cx - 0.2 * sz, Y(0.52)), (cx + 0.2 * sz, Y(0.52))], fill=fill)
    else:
        r = 0.21 * sz
        for dx, dy in ((0, -0.25), (-0.25, 0.07), (0.25, 0.07)):
            d.ellipse((cx + dx * sz - r, Y(dy) - r, cx + dx * sz + r, Y(dy) + r), fill=fill)
        d.polygon([(cx, Y(-0.05)), (cx - 0.2 * sz, Y(0.52)), (cx + 0.2 * sz, Y(0.52))], fill=fill)
        d.rectangle((cx - 0.06 * sz, min(Y(-0.1), Y(0.1)), cx + 0.06 * sz, max(Y(-0.1), Y(0.1))), fill=fill)
L_, M_, R_ = 0.31, 0.5, 0.69
PIPS = {2: [(M_, .2), (M_, .8)], 3: [(M_, .2), (M_, .5), (M_, .8)], 4: [(L_, .2), (R_, .2), (L_, .8), (R_, .8)]}
PIPS[5] = PIPS[4] + [(M_, .5)]
PIPS[6] = [(L_, .2), (R_, .2), (L_, .5), (R_, .5), (L_, .8), (R_, .8)]
PIPS[7] = PIPS[6] + [(M_, .35)]
PIPS[8] = PIPS[7] + [(M_, .65)]
PIPS[9] = [(x, y) for x in (L_, R_) for y in (.2, .4, .6, .8)] + [(M_, .5)]
PIPS[10] = [(x, y) for x in (L_, R_) for y in (.2, .4, .6, .8)] + [(M_, .3), (M_, .7)]
RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]

def stock():
    m = Image.new("L", (SW, SH), 0); ImageDraw.Draw(m).rounded_rectangle((1, 1, SW - 2, SH - 2), radius=18 * SS, fill=255)
    a = cv2.GaussianBlur(np.asarray(m).astype(np.float32) / 255, (0, 0), 0.8)
    yy, xx = np.mgrid[0:SH, 0:SW].astype(np.float32)
    col = np.array((252, 249, 240), np.float32) * (1 - 0.05 * (yy / SH))[..., None]
    col *= (1 + 0.018 * fbm(SH, SW, 5, 4, 8))[..., None]
    edge = np.clip(1 - np.abs(cv2.GaussianBlur(a, (0, 0), 2.0) - 0.55) / 0.18, 0, 1)
    col *= (1 - 0.18 * edge)[..., None]
    return col, a
STOCK_C, STOCK_A = stock()

def finish(col, a, ink_layers):
    for color, m in ink_layers:
        mm = np.asarray(m).astype(np.float32)[..., None] / 255
        col = col * (1 - mm) + np.array(color, np.float32) * mm
    return np.dstack([np.clip(col, 0, 255), a * 255]).astype(np.uint8)

def make_face(rank, s):
    color = RED if s in "HD" else INK
    m = Image.new("L", (SW, SH), 0); d = ImageDraw.Draw(m)
    gm = Image.new("L", (SW, SH), 0); gd = ImageDraw.Draw(gm)
    # corner indices
    idx = Image.new("L", (70 * SS, 110 * SS), 0); di = ImageDraw.Draw(idx)
    di.text((35 * SS, 34 * SS), rank, font=F(PF, (34 if rank == "10" else 40) * SS, "Bold"), fill=255, anchor="mm", features=LN)
    suit(di, s, 35 * SS, 78 * SS, 26 * SS)
    m.paste(255, (4 * SS, 6 * SS), idx); m.paste(255, (SW - 74 * SS, SH - 116 * SS), idx.rotate(180))
    if rank == "A":
        suit(d, s, SW / 2, SH / 2, (110 if s == "S" else 84) * SS)
    elif rank in ("J", "Q", "K"):
        x0, y0, x1, y1 = 44 * SS, 40 * SS, SW - 44 * SS, SH - 40 * SS
        gd.rectangle((x0, y0, x1, y1), outline=255, width=3 * SS); gd.rectangle((x0 + 7 * SS, y0 + 7 * SS, x1 - 7 * SS, y1 - 7 * SS), outline=255, width=1 * SS)
        for k in range(-30, 40):
            xx = x0 + k * 9 * SS
            gd.line((xx, y1 - 9 * SS, xx + (y1 - y0) * 0.5, y0 + 9 * SS), fill=70, width=1)
        gm2 = Image.new("L", (SW, SH), 0); ImageDraw.Draw(gm2).rectangle((x0 + 9 * SS, y0 + 9 * SS, x1 - 9 * SS, y1 - 9 * SS), fill=255)
        gm = Image.fromarray(np.where(np.asarray(gm2) > 0, np.asarray(gm), np.asarray(gm) * (np.asarray(gm) > 100)).astype(np.uint8))
        d.text((SW / 2, SH / 2 - 14 * SS), rank, font=F(PF, 120 * SS), fill=255, anchor="mm", features=LN)
        suit(d, s, SW / 2, SH / 2 + 66 * SS, 34 * SS)
        suit(d, s, SW / 2, y0 + 30 * SS, 20 * SS); suit(d, s, SW / 2, y1 - 30 * SS, 20 * SS, flip=True)
    else:
        n = int(rank)
        for px, py in PIPS[n]:
            suit(d, s, (px * CW) * SS, (40 + py * (CH - 80)) * SS, 40 * SS, flip=py > 0.55)
    return finish(STOCK_C.copy(), STOCK_A, [((200, 160, 70), gm), (color, m)])

def make_back():
    yy, xx = np.mgrid[0:SH, 0:SW].astype(np.float32)
    col = STOCK_C.copy()
    inner = np.zeros((SH, SW), np.float32); mm = Image.new("L", (SW, SH), 0)
    ImageDraw.Draw(mm).rounded_rectangle((12 * SS, 12 * SS, SW - 12 * SS, SH - 12 * SS), radius=10 * SS, fill=255)
    inner = np.asarray(mm).astype(np.float32) / 255
    lat = np.minimum(np.abs(((xx + yy) % (16 * SS)) - 8 * SS), np.abs(((xx - yy) % (16 * SS)) - 8 * SS))
    latm = np.clip(1.6 * SS - lat, 0, 1) * 0.0 + np.clip((lat - (5.5 * SS)) / SS, 0, 1)
    nav = np.array(NAVY, np.float32) * (1 + 0.06 * fbm(SH, SW, 9, 3, 6))[..., None]
    pat = nav * (1 - 0.75 * latm[..., None]) + np.array((236, 230, 214), np.float32) * 0.75 * latm[..., None]
    col = col * (1 - inner[..., None]) + pat * inner[..., None]
    gl = Image.new("L", (SW, SH), 0); g = ImageDraw.Draw(gl)
    g.rounded_rectangle((20 * SS, 20 * SS, SW - 20 * SS, SH - 20 * SS), radius=8 * SS, outline=255, width=3 * SS)
    cx, cy = SW / 2, SH / 2
    g.ellipse((cx - 44 * SS, cy - 44 * SS, cx + 44 * SS, cy + 44 * SS), fill=255)
    nm = Image.new("L", (SW, SH), 0); n = ImageDraw.Draw(nm)
    n.ellipse((cx - 38 * SS, cy - 38 * SS, cx + 38 * SS, cy + 38 * SS), fill=255)
    for k, s in enumerate("SHDC"):
        a = k * math.pi / 2 - math.pi / 2
        suit(g, s, cx + 20 * SS * math.cos(a), cy + 20 * SS * math.sin(a), 15 * SS, fill=0)
    goldm = np.asarray(gl).astype(np.float32) / 255
    navm = np.asarray(nm).astype(np.float32) / 255 * (1 - goldm)
    col = col * (1 - navm[..., None]) + np.array(NAVY, np.float32) * navm[..., None]
    gc = ramp(np.clip(0.75 - 0.4 * (yy / SH) + 0.1 * np.sin(xx * 0.05), 0, 1))
    col = col * (1 - goldm[..., None]) + gc * goldm[..., None]
    return np.dstack([np.clip(col, 0, 255), STOCK_A * 255]).astype(np.uint8)

def make_word(word, kind):
    m = Image.new("L", (SW, SH), 0); d = ImageDraw.Draw(m)
    gm = Image.new("L", (SW, SH), 0); g = ImageDraw.Draw(gm)
    g.rounded_rectangle((16 * SS, 16 * SS, SW - 16 * SS, SH - 16 * SS), radius=8 * SS, outline=255, width=2 * SS)
    d.text((SW / 2, SH / 2), word, font=F(PF, 62 * SS), fill=255, anchor="mm")
    s = "D" if kind == "red" else "S"
    suit(d, s, 34 * SS, 40 * SS, 26 * SS); suit(d, s, SW - 34 * SS, SH - 40 * SS, 26 * SS, flip=True)
    return finish(STOCK_C.copy(), STOCK_A, [((196, 150, 60), gm), (RED if kind == "red" else INK, m)])

DECK = [(r, s) for s in "SHDC" for r in RANKS]
TEX = {}; MIP = {}
def tex(c):
    if c not in TEX:
        TEX[c] = make_back() if c == "back" else (make_word(*c[1:]) if c[0] == "word" else make_face(*c))
    return TEX[c]

def card(img, c, cx, cy, ang=0.0, s=1.0, flip=1.0, a=1.0, lift=0.0, shadow=0.55):
    """Draw card c centred at (cx,cy), rotated ang degrees, scale s; flip in [-1,1] squashes x (negative shows back)."""
    src = tex("back") if flip < 0 else tex(c)
    lev = 1
    while s / lev < 0.55 and lev < 4: lev *= 2
    if lev > 1:
        key = (c if flip >= 0 else "back", lev)
        if key not in MIP: MIP[key] = cv2.resize(src, (SW // lev, SH // lev), interpolation=cv2.INTER_AREA)
        src = MIP[key]
    SSL = SS / lev
    fx = max(abs(flip), 0.02)
    th = math.radians(ang); ca, sa = math.cos(th), math.sin(th)
    sx, sy = s / SSL * fx, s / SSL
    A = np.array([[ca * sx, -sa * sy], [sa * sx, ca * sy]])
    hw, hh = CW * s * fx / 2, CH * s / 2
    ex = abs(ca) * hw + abs(sa) * hh; ey = abs(sa) * hw + abs(ca) * hh
    pad = 30 + lift * 2
    x0, y0 = int(cx - ex - pad), int(cy - ey - pad); x1, y1 = int(cx + ex + pad), int(cy + ey + pad)
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if X1 <= X0 or Y1 <= Y0: return
    t = np.array([cx - X0, cy - Y0]) - A @ np.array([src.shape[1] / 2, src.shape[0] / 2])
    M = np.hstack([A, t[:, None]])
    out = cv2.warpAffine(src, M, (X1 - X0, Y1 - Y0), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0)).astype(np.float32)
    al = out[..., 3] / 255 * a
    if shadow > 0:
        sb = 3 + lift * 0.5
        sh = cv2.GaussianBlur(al, (0, 0), sb)
        ox, oy = int(4 + lift * 0.3), int(7 + lift * 0.5)
        sh = np.roll(np.roll(sh, oy, 0), ox, 1)
        img[Y0:Y1, X0:X1] *= (1 - shadow * sh)[..., None]
    reg = img[Y0:Y1, X0:X1]
    reg[:] = reg * (1 - al[..., None]) + out[..., :3] * al[..., None]

# ---------------- chips ----------------
CHW, CHT = 190, 13
def make_chip(base, stripe=(244, 240, 228)):
    S = 3; w, h = CHW + 12, 60; big = np.zeros((h * S, w * S, 4), np.float32)
    rx, ry = CHW / 2 * S, 22 * S; cx = w * S / 2; ytop = 14 * S + ry * 0 + ry; ybot = ytop + CHT * S
    m = Image.new("L", (w * S, h * S), 0); d = ImageDraw.Draw(m)
    d.ellipse((cx - rx, ybot - ry, cx + rx, ybot + ry), fill=255); d.rectangle((cx - rx, ytop, cx + rx, ybot), fill=255)
    side = np.asarray(m).astype(np.float32) / 255
    t = Image.new("L", (w * S, h * S), 0); ImageDraw.Draw(t).ellipse((cx - rx, ytop - ry, cx + rx, ytop + ry), fill=255)
    top = np.asarray(t).astype(np.float32) / 255
    xx = np.arange(w * S, dtype=np.float32)[None, :]
    u = np.clip((xx - cx) / rx, -1, 1); ang = np.arcsin(u)
    stripes = (np.cos(ang * 6) > 0.55).astype(np.float32)
    shade = (0.55 + 0.45 * np.cos(ang * 0.9 + 0.35))
    sc = np.array(base, np.float32) * shade[..., None] * np.ones((h * S, 1, 1), np.float32)
    sc = sc * (1 - stripes[..., None]) + np.array(stripe, np.float32) * shade[..., None] * stripes[..., None]
    yy = np.arange(h * S, dtype=np.float32)[:, None]
    tc = np.array(base, np.float32) * 1.12 * np.ones((h * S, w * S, 1), np.float32)
    rr = np.hypot((xx - cx) / rx, (yy - ytop) / ry)
    ring = ((rr > 0.62) & (rr < 0.7)).astype(np.float32); ins = ((rr > 0.8) & (np.cos(np.arctan2((yy - ytop) / ry, (xx - cx) / rx) * 6) > 0.55)).astype(np.float32)
    tc = tc * (1 - ring[..., None] * 0.7) + np.array(stripe, np.float32) * ring[..., None] * 0.7
    tc = tc * (1 - ins[..., None]) + np.array(stripe, np.float32) * ins[..., None]
    tc *= (1 + 0.12 * np.clip(1 - rr, 0, 1))[..., None]
    col = sc * (side * (1 - top))[..., None] + tc * top[..., None]
    a = np.maximum(side, top)
    col = cv2.resize(col, (w, h), interpolation=cv2.INTER_AREA); a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
    # dark seam line at the bottom of each chip
    return col.astype(np.float32), a.astype(np.float32)
CHIP_B = make_chip((40, 86, 170)); CHIP_R = make_chip((178, 30, 40)); CHIP_K = make_chip((28, 28, 34), (236, 190, 92))
def chip_stack(img, cx, ybase, n, chip, drop=None):
    col, a = chip; w, h = a.shape[1], a.shape[0]
    darken(img, int(cx - w / 2 + 8), int(ybase - h + 30), cv2.GaussianBlur(a, (0, 0), 6), 0.5)
    for i in range(n):
        y = ybase - i * CHT
        if drop is not None and i == n - 1: y -= drop
        over(img, int(cx - w / 2), int(y - h + 24), col, a)

def knob(img, cx, cy, r=52, spin=0.0, a=1.0):
    paint(img, (0, 0, 0), lambda m: cv2.circle(m, tuple(P((cx + 6, cy + 10))), int(r * 16), 255, -1, cv2.LINE_AA, 4), 0.5 * a, blur=6)
    paint(img, (178, 30, 40), lambda m: cv2.circle(m, tuple(P((cx, cy))), int(r * 16), 255, -1, cv2.LINE_AA, 4), a)
    for k in range(6):
        an = spin + k * math.pi / 3
        pts = [(cx + r * 0.78 * math.cos(an - 0.18), cy + r * 0.78 * math.sin(an - 0.18)), (cx + r * 0.99 * math.cos(an - 0.15), cy + r * 0.99 * math.sin(an - 0.15)),
               (cx + r * 0.99 * math.cos(an + 0.15), cy + r * 0.99 * math.sin(an + 0.15)), (cx + r * 0.78 * math.cos(an + 0.18), cy + r * 0.78 * math.sin(an + 0.18))]
        paint(img, CREAM, lambda m, pts=pts: cv2.fillPoly(m, [P(pts)], 255, cv2.LINE_AA, 4), a)
    paint(img, CREAM, lambda m: cv2.circle(m, tuple(P((cx, cy))), int(r * 0.62 * 16), 255, 3, cv2.LINE_AA, 4), a)
    paint(img, GOLD, lambda m: cv2.circle(m, tuple(P((cx, cy))), int(r * 0.4 * 16), 255, -1, cv2.LINE_AA, 4), a)
    paint(img, (255, 244, 210), lambda m: cv2.ellipse(m, tuple(P((cx, cy))), (int(r * 0.92 * 16), int(r * 0.92 * 16)), 0, 200, 260, 255, 3, cv2.LINE_AA, 4), 0.6 * a)

# ---------------- scenes ----------------
RNG = np.random.default_rng(84)
HOOK_CARDS = [("9", "C"), ("3", "D"), ("Q", "H"), ("7", "S"), ("A", "S"), ("K", "H"), ("10", "D"), ("J", "C"), ("2", "H")]
def fan(img, t, s=1.38, cy=1060, R=380, spread=1.0, lift_mid=True):
    n = len(HOOK_CARDS); sp = (8.6 + 0.7 * math.sin(t * 1.8)) * spread
    px, py = 540, cy + R
    for i, c in enumerate(HOOK_CARDS):
        a = (i - (n - 1) / 2) * sp
        r = R + (14 * (0.5 + 0.5 * math.sin(t * 2.4)) if (lift_mid and i == n // 2) else 0)
        x = px + r * math.sin(math.radians(a)); y = py - r * math.cos(math.radians(a))
        card(img, c, x, y, a, s, lift=6 if i == n // 2 else 2)

def sc_hook(img, ln, lt, dur, t):
    fan(img, t)
    sc = ln["scene"]; gold = set(sc.get("gold", [])); size = sc.get("size", 118)
    ys = [160, 296, 432, 600]
    for i, (s, y) in enumerate(zip(sc["lines"], ys)):
        put(img, [(s, "gold" if i in gold else "cream")], 540, y, size + (40 if i in gold else 0))

def sc_tease(img, ln, lt, dur, t):
    L = (300, 1120, -9); R_ = (780, 1120, 9); C = (540, 1180)
    rate = 13.0; nfly = int(lt * rate) + 1
    nl = max(0, 14 - nfly // 2); nr = max(0, 14 - (nfly + 1) // 2)
    for k in range(min(nl, 8)): card(img, "back", L[0] - k * 0.8, L[1] - k * 2.2, L[2], 1.05, shadow=0.35 if k else 0.55)
    for k in range(min(nr, 8)): card(img, "back", R_[0] + k * 0.8, R_[1] - k * 2.2, R_[2], 1.05, shadow=0.35 if k else 0.55)
    landed = []; flying = []
    for k in range(nfly):
        t0 = k / rate; u = (lt - t0) / 0.24
        if u >= 1: landed.append(k)
        elif u >= 0: flying.append((k, u))
    for j, k in enumerate(landed[-8:]):
        rr = np.random.default_rng(k).uniform(-6, 6)
        card(img, "back", C[0] + rr * 0.6, C[1] - (len(landed[-8:]) - j) * 0 - j * 2.0, rr, 1.05, shadow=0.3)
    for k, u in flying:
        src = L if k % 2 == 0 else R_; e = ease(u)
        x = src[0] + (C[0] - src[0]) * e; y = src[1] + (C[1] - src[1]) * e - 160 * math.sin(math.pi * u)
        card(img, "back", x, y, src[2] * (1 - e) + np.random.default_rng(k).uniform(-6, 6) * e, 1.05 * (1 + 0.08 * math.sin(math.pi * u)), lift=20 * math.sin(math.pi * u))
    pop = back(seq(lt, 0.15, 0.3))
    put(img, [("The reason?", "cream")], 540, 210, 110)
    put(img, [("ONE", "gold")], 540, 390, int(170 * (0.6 + 0.4 * pop)), a=seq(lt, 0.15, 0.1))
    put(img, [("ridiculous number.", "gold")], 540, 560, 100, a=seq(lt, 0.45, 0.2))

def fact_str(k):
    v = math.factorial(k)
    if k <= 10: return f"{v:,}"
    e = len(str(v)) - 1; m = v / 10 ** e
    return f"{m:.2f} × 10^{e}"
GX0, GDX = 72, 78; GY = [470, 595, 720, 845]; GS = 0.37
PERM = list(RNG.permutation(52))
def sc_deal(img, ln, lt, dur, t):
    T1 = dur * 0.72; per = T1 / 52
    deck_n = 52
    k_landed = 0
    put(img, [("52 cards", "gold")], 540, 170, 140)
    for i in range(52):
        t0 = 0.05 + i * per; u = (lt - t0) / 0.22
        r, c = divmod(i, 13); tx, ty = GX0 + c * GDX, GY[r]
        if u < 0: continue
        cd = DECK[PERM[i]]
        if u >= 1:
            k_landed += 1; card(img, cd, tx, ty, 0, GS, shadow=0.45)
        else:
            e = eout(u); sx, sy = 1180, 1000
            x = sx + (tx - sx) * e; y = sy + (ty - sy) * e
            card(img, cd, x, y, (1 - e) * 40, GS * (1.6 - 0.6 * e), flip=-1 + 2 * e if e < 0.5 else (2 * e - 1), lift=30 * (1 - e))
    left = 52 - sum(1 for i in range(52) if lt >= 0.05 + i * per)
    for k in range(min(6, left)): card(img, "back", 1040 + k * 0.6, 1000 - k * 2.4, -12, 0.9, shadow=0.4 if k == 0 else 0.25)
    k = max(1, k_landed)
    put(img, [(fact_str(k), "gold")], 470 if left else 540, 1080, 104, maxw=760 if left else 960)
    put(img, [(f"POSSIBLE ORDERS OF {k} CARD{'S' if k > 1 else ''}", "cream")], 470 if left else 540, 1195, 34, CZ, var="Bold", shadow=0.6)

DIG = str(math.factorial(52))
def sc_digits(img, ln, lt, dur, t):
    pop = back(seq(lt, 0.0, 0.3))
    put(img, [("8 × 10^67", "gold")], 540, 215, int(176 * (0.75 + 0.25 * pop)))
    put(img, [("WAYS TO ORDER ONE DECK", "cream")], 540, 345, 38, CZ, var="Bold", shadow=0.6)
    T1 = dur * 0.5; n = int(np.clip((lt - 0.35) / T1, 0, 1) * 68 + 0.0001)
    cols = 12; cw = 80; x0 = 540 - cols * cw / 2 + cw / 2
    for i in range(n):
        r, c = divmod(i, cols)
        age = lt - (0.35 + T1 * i / 68)
        sc_ = 1 + 0.5 * (1 - eout(np.clip(age / 0.15, 0, 1)))
        put(img, [(DIG[i], "gold" if i == 0 else "cream")], x0 + c * cw, 500 + r * 112, int(76 * sc_), shadow=0.6, ol=0.4)
    put(img, [(f"{n} DIGITS", "gold")], 540, 1060, 64, CZ, var="Black", shadow=0.6)

def sc_chips(img, ln, lt, dur, t):
    put(img, [("More than all", "cream")], 540, 165, 104)
    put(img, [("the atoms in Earth", "gold")], 540, 300, 96)
    base = 1440; per = min(0.034, (dur * 0.7) / 67)
    def n_at(N):
        x = (lt - 0.2) / per; return int(np.clip(x, 0, N))
    nl, nr = n_at(50), n_at(67)
    def dropf(N, n): return 0 if n >= N or n == 0 else 40 * (1 - ((lt - 0.2) / per - (n - 1)))
    chip_stack(img, 300, base, max(nl, 0), CHIP_B, dropf(50, nl) if nl < 50 else None)
    chip_stack(img, 780, base, max(nr, 0), CHIP_R, dropf(67, nr) if nr < 67 else None)
    lt_top = base - max(nl, 1) * CHT; rt_top = base - max(nr, 1) * CHT
    put(img, [(f"10^{max(nl, 1)}", "cream")], 300, lt_top - 115, 76, shadow=0.7)
    put(img, [("ATOMS IN EARTH", "cream")], 300, lt_top - 50, 30, CZ, var="Bold", shadow=0.7)
    put(img, [(f"10^{max(nr, 1)}", "gold")], 780, rt_top - 115, 76, shadow=0.7)
    put(img, [("DECK ORDERS", "gold")], 780, rt_top - 50, 30, CZ, var="Bold", shadow=0.7)
    put(img, [("ONE CHIP = ×10", "cream")], 540, 1478, 26, CZ, var="Bold", shadow=0.7, a=0.9)
    if nr >= 67:
        u = seq(lt, 0.2 + 67 * per + 0.1, 0.3)
        y0, y1 = base - 50 * CHT - 14, base - 67 * CHT - 14
        paint(img, GOLD, lambda m: cv2.line(m, tuple(P((900, y0))), tuple(P((900, y0 + (y1 - y0) * ease(u)))), 255, 5, cv2.LINE_AA, 4))
        for yy in (y0, y1):
            paint(img, GOLD, lambda m, yy=yy: cv2.line(m, tuple(P((885, yy))), tuple(P((915, yy))), 255, 5, cv2.LINE_AA, 4), ease(u))
        put(img, [("+17", "gold")], 980, (y0 + y1) / 2, 60, a=u, maxw=200)
        put(img, [("ZEROS", "gold")], 980, (y0 + y1) / 2 + 52, 26, CZ, var="Bold", a=u, maxw=200)

def sc_universe(img, ln, lt, dur, t):
    put(img, [("1 shuffle a second", "cream")], 540, 165, 96)
    put(img, [("since the universe began", "gold")], 540, 285, 70)
    ph = lt * 2 * math.pi * 1.6
    card(img, ("A", "S"), 540, 600, 4 * math.sin(lt * 3), 1.2, flip=math.cos(ph), lift=18)
    u = ease(seq(lt, 0.2, dur * 0.5))
    yrs = 14 * u
    put(img, [(f"≈ {yrs:4.1f} BILLION YEARS", "cream")], 540, 905, 48, CZ, var="Black", shadow=0.7)
    e = int(round(17 * u))
    put(img, [(f"≈ 4 × 10^{e} shuffles", "gold")], 540, 1010, 84, shadow=0.7)
    ua = seq(lt, dur * 0.5, 0.3)
    x0, x1, y = 90, 990, 1180
    paint(img, (0, 0, 0), lambda m: cv2.rectangle(m, tuple(P((x0, y - 18))), tuple(P((x1, y + 18))), 255, -1, cv2.LINE_AA, 4), 0.45 * ua)
    paint(img, GOLD, lambda m: cv2.rectangle(m, tuple(P((x0, y - 18))), tuple(P((x1, y + 18))), 255, 3, cv2.LINE_AA, 4), ua)
    paint(img, RED, lambda m: cv2.line(m, tuple(P((x0 + 4, y))), tuple(P((x0 + 6, y))), 255, 26, cv2.LINE_AA, 4), ua)
    put(img, [("ALL 8 × 10^67 ORDERS", "cream")], 540, 1110, 30, CZ, var="Bold", a=ua, shadow=0.6)
    ub = seq(lt, dur * 0.62, 0.3)
    put(img, [("done: 0.000…0005%", "gold")], 540, 1305, 78, a=ub, shadow=0.7)
    put(img, [("(48 ZEROS AFTER THE POINT)", "cream")], 540, 1398, 28, CZ, var="Bold", a=ub, shadow=0.7)

SPREAD = list(np.random.default_rng(1984).permutation(52))
def sc_payoff(img, ln, lt, dur, t):
    put(img, [("After 7 riffles…", "cream")], 540, 165, 96)
    for k in range(7):
        u = seq(lt, 0.1 + k * 0.1, 0.15)
        if u > 0: knob(img, 540 + (k - 3) * 112, 320 - 30 * (1 - eout(u)), 40, spin=k * 0.4, a=u)
    T0 = 0.9; per = 0.022
    for i in range(52):
        u = seq(lt, T0 + i * per, 0.12)
        if u <= 0: break
        row, j = divmod(i, 26)
        x = 150 + j * 31.2; v = (x - 540) / 390
        y = 640 + row * 300 + 50 * v * v - 26 * (1 - eout(u))
        card(img, DECK[SPREAD[i]], x, y, v * 7, 0.92, shadow=0.35)
    us = seq(lt, T0 + 52 * per + 0.25, 0.22)
    if us > 0:
        sc_ = 1 + 0.6 * (1 - eout(us)); a = us
        cx, cy = 540, 1290; w, h = 900 * sc_, 240 * sc_
        paint(img, (0, 0, 0), lambda m: cv2.rectangle(m, tuple(P((cx - w / 2 + 10, cy - h / 2 + 16))), tuple(P((cx + w / 2 + 10, cy + h / 2 + 16))), 255, -1, cv2.LINE_AA, 4), 0.5 * a, blur=10)
        paint(img, (16, 44, 30), lambda m: cv2.rectangle(m, tuple(P((cx - w / 2, cy - h / 2))), tuple(P((cx + w / 2, cy + h / 2))), 255, -1, cv2.LINE_AA, 4), 0.92 * a)
        paint(img, GOLD, lambda m: cv2.rectangle(m, tuple(P((cx - w / 2 + 12, cy - h / 2 + 12))), tuple(P((cx + w / 2 - 12, cy + h / 2 - 12))), 255, 4, cv2.LINE_AA, 4), a)
        paint(img, GOLD, lambda m: cv2.rectangle(m, tuple(P((cx - w / 2 + 22, cy - h / 2 + 22))), tuple(P((cx + w / 2 - 22, cy + h / 2 - 22))), 255, 1, cv2.LINE_AA, 4), a)
        put(img, [("BRAND NEW", "gold")], cx, cy - 34 * sc_, int(104 * sc_), a=a, maxw=2000)
        put(img, [("IN ALL OF HISTORY", "cream")], cx, cy + 66 * sc_, int(40 * sc_), CZ, var="Black", a=a, maxw=2000)

def sc_end(img, ln, lt, dur, t):
    fan(img, t, s=1.1, cy=1250, R=330)
    img *= 0.3
    click = ln["scene"].get("click_at", 0.45); u = ease(seq(lt, click, 0.35)); on = lt >= click + 0.2
    put(img, [("Sounds fake?", "cream")], 540, 300, 124)
    put(img, [("It's true.", "gold")], 540, 470, int(140 * (0.7 + 0.3 * back(seq(lt, click + 0.15, 0.3)))), a=seq(lt, click + 0.1, 0.15))
    fu = seq(lt, click + 0.2, 0.3)
    card(img, ("word", "FAKE", "red"), 300, 830, -5, 1.15, a=1.0 if not on else 0.55, lift=4)
    flip = -1 + 2 * ease(fu)
    card(img, ("word", "TRUE", "ink"), 780, 830 - 30 * math.sin(math.pi * fu), 5, 1.15 * (1 + 0.08 * math.sin(math.pi * fu)), flip=flip, lift=4 + 30 * math.sin(math.pi * fu))
    x0, x1, y = 290, 790, 1105
    paint(img, (0, 0, 0), lambda m: cv2.rectangle(m, tuple(P((x0 - 40, y - 26))), tuple(P((x1 + 40, y + 26))), 255, -1, cv2.LINE_AA, 4), 0.6)
    paint(img, GOLD, lambda m: cv2.rectangle(m, tuple(P((x0 - 40, y - 26))), tuple(P((x1 + 40, y + 26))), 255, 4, cv2.LINE_AA, 4))
    if u > 0:
        paint(img, GOLD, lambda m: cv2.line(m, tuple(P((x0, y))), tuple(P((x0 + (x1 - x0) * u, y))), 255, 12, cv2.LINE_AA, 4), 0.7)
    knob(img, x0 + (x1 - x0) * u, y, 54, spin=u * 4)
    if on:
        g = seq(lt, click + 0.2, 0.3)
        img[560:1100, 380:1080] += GLOWE[..., None] * np.array((255, 200, 110), np.float32) * 0.3 * g
    put(img, [("Follow for more", "cream")], 540, 1300, 80, a=seq(lt, click + 0.5, 0.3))
_g2y, _g2x = np.mgrid[-270:270, -400:300].astype(np.float32)
GLOWE = np.exp(-(_g2y ** 2 / 200 ** 2 + _g2x ** 2 / 190 ** 2)).astype(np.float32)

SCENES = {"hook": sc_hook, "tease": sc_tease, "deal": sc_deal, "digits": sc_digits, "chips": sc_chips,
          "universe": sc_universe, "payoff": sc_payoff, "end": sc_end}

# ---------------- narration + music ----------------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32); tt = np.arange(n) / SR
BPM = 116; BEAT = 60 / BPM; SW8 = 0.64
F2 = 87.31
def hz(semi, base=F2): return base * 2 ** (semi / 12)
def pluck(f, dur, decay=5.0):
    x = np.arange(int(dur * SR)) / SR
    s = np.sin(2 * np.pi * f * x) + 0.35 * np.sin(4 * np.pi * f * x) + 0.12 * np.sin(6 * np.pi * f * x)
    return (s * np.exp(-x * decay) * np.clip(x / 0.004, 0, 1)).astype(np.float32)
def epiano(fs, dur):
    x = np.arange(int(dur * SR)) / SR
    s = sum(np.sin(2 * np.pi * f * x) + 0.25 * np.sin(2 * np.pi * f * 2 * x) * np.exp(-x * 6) for f in fs)
    return (s * np.exp(-x * 2.2) * (1 + 0.25 * np.sin(2 * np.pi * 5 * x)) * np.clip(x / 0.006, 0, 1) / len(fs)).astype(np.float32)
def ride(at, g):
    x = np.arange(int(0.5 * SR)) / SR
    s = sum(np.sin(2 * np.pi * f * x) for f in (3150, 4420, 5310, 6980)) * np.exp(-x * 9) / 4
    s += np.random.default_rng(int(at * 997)).normal(0, 1, len(x)) * np.exp(-x * 30) * 0.3
    place(music, at, s.astype(np.float32), g)
def brush(at, g):
    x = np.arange(int(0.22 * SR)) / SR
    nz = np.convolve(np.random.default_rng(int(at * 991)).normal(0, 1, len(x)), np.ones(4) / 4, mode="same")
    place(music, at, (nz * np.sin(np.pi * x / 0.22) ** 2).astype(np.float32), g)
# ii-V-I-VI in F: Gm7 C7 Fmaj7 D7  (semitones above F2)
CHORDS = [([2, 5, 9, 12], [2, 5, 9, 7]), ([7, 11, 14, 17], [7, 11, 14, 9]), ([0, 4, 7, 11], [0, 4, 7, 9]), ([9, 13, 16, 19], [9, 6, 4, 1])]
bar = 0; t0 = 0.0
while t0 < total:
    chord, walk = CHORDS[bar % 4]
    for b in range(4):
        tb = t0 + b * BEAT
        place(music, tb, pluck(hz(walk[b] - 12 + 12), BEAT * 1.1), 0.30)
        ride(tb, 0.035)
        if b % 2 == 1:
            ride(tb + BEAT * SW8, 0.025); brush(tb, 0.05)
    place(music, t0 + BEAT * (1 + SW8), epiano([hz(c + 12) for c in chord], BEAT * 2), 0.10)
    place(music, t0 + BEAT * 3, epiano([hz(c + 12) for c in chord], BEAT * 1.4), 0.07)
    bar += 1; t0 += 4 * BEAT
def tick(at, f, g, dec=200):
    x = np.arange(int(0.05 * SR)) / SR
    s = np.sin(2 * np.pi * f * x) * np.exp(-x * dec) + np.random.default_rng(int(at * 977)).normal(0, 1, len(x)) * np.exp(-x * 400) * 0.7
    place(music, at, s.astype(np.float32), g)
def riffle(at, dur=0.36, g=0.09):
    k = 0; t_ = at
    while t_ < at + dur:
        tick(t_, 2400 + 300 * math.sin(k), g); k += 1; t_ += 0.016 + 0.006 * math.sin(k * 1.7)
def clack(at, g=0.12):
    tick(at, 1500, g, 120); tick(at + 0.018, 2100, g * 0.6, 160)
hook_hit(music, 0.35)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]; typ = ln["scene"]["type"]; dur = ln["_se"] - s0
    if i > 0:
        whoosh(music, s0 - 0.08, 0.1, 0.36); riffle(s0 - 0.3)
    if typ == "tease":
        for k in range(int(dur * 13)): tick(s0 + k / 13 + 0.22, 2600, 0.06)
    if typ == "deal":
        per = dur * 0.72 / 52
        for k in range(52): tick(s0 + 0.05 + k * per + 0.2, 1900 + 200 * (k % 3), 0.05)
    if typ == "digits":
        T1 = dur * 0.5
        for k in range(68): tick(s0 + 0.35 + T1 * k / 68, 3200, 0.035, 300)
    if typ == "chips":
        per = min(0.034, (dur * 0.7) / 67)
        for k in range(0, 67, 2): clack(s0 + 0.2 + (k + 1) * per, 0.07)
    if typ == "payoff":
        for k in range(7): clack(s0 + 0.1 + k * 0.1, 0.12)
        riffle(s0 + 0.9, 52 * 0.022, 0.06)
        x = np.arange(int(0.5 * SR)) / SR
        place(music, s0 + 0.9 + 52 * 0.022 + 0.25, (np.sin(2 * np.pi * (50 + 40 * np.exp(-x * 25)) * x) * np.exp(-x * 7)).astype(np.float32), 0.45)
    if typ == "end":
        c = s0 + ln["scene"].get("click_at", 0.45)
        clack(c, 0.2); riffle(c + 0.2, 0.15, 0.08)
        for j, sm in enumerate((12, 16, 19, 24)): place(music, c + 0.15 + j * 0.08, pluck(hz(sm + 24), 0.8, 4), 0.12)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------------- compositing ----------------
groups = caption_groups(words, 3)
CAP_Y = 1626
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return img
    ws = [words[i][0] for i in g]; size = 78
    def wl_(sz): return [text_w([(w, "cream")], sz) for w in ws]
    while sum(wl_(size)) + 22 * (len(ws) - 1) > 960 and size > 46: size -= 4
    wl = wl_(size)
    x = (W - sum(wl) - 22 * (len(ws) - 1)) / 2
    for i, w, ww in zip(g, ws, wl):
        act = words[i][1] <= t < words[i][2]
        put(img, [(w, "gold" if act else "cream")], x + ww / 2, CAP_Y, size, shadow=0.9, maxw=2000, ol=0.7)
        if act:
            paint(img, GOLD, lambda m: cv2.line(m, tuple(P((x + 6, CAP_Y + size * 0.5))), tuple(P((x + ww - 6, CAP_Y + size * 0.5))), 255, 4, cv2.LINE_AA, 4))
        x += ww + 22
    return img

def scene_img(t, i):
    ln = spec["lines"][i]
    lt = max(0.0, t - ln["_s"]) if i else t; dur = ln["_se"] - ln["_s"]
    img = BG.copy()
    SCENES[ln["scene"]["type"]](img, ln, lt, dur, t)
    return img

WIPE = 0.42; CWW, CWH = 1250, 2400; WANG = math.radians(10)
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
def wipe(old, new, ph):
    cx = W + CWW * 0.5 + 300 - (W + CWW + 600) * ease(ph); cy = 960
    ca, sa = math.cos(WANG), math.sin(WANG)
    u = (_xx - cx) * ca + (_yy - cy) * sa; v = -(_xx - cx) * sa + (_yy - cy) * ca
    inside = np.clip(np.minimum(CWW / 2 - np.abs(u), CWH / 2 - np.abs(v)) + 0.5, 0, 1)
    newm = np.clip(u - CWW / 2 + 0.5, 0, 1)
    img = old * (1 - newm[..., None]) + new * newm[..., None]
    sh = np.clip(1 - (u - CWW / 2) / 70, 0, 1) * newm
    img *= (1 - 0.55 * sh)[..., None]
    d = np.minimum(CWW / 2 - np.abs(u), CWH / 2 - np.abs(v))
    lat = np.minimum(np.abs(((u + v) % 64) - 32), np.abs(((u - v) % 64) - 32))
    latm = np.clip((lat - 22) / 4, 0, 1)
    pat = np.array(NAVY, np.float32) * (1 - 0.75 * latm[..., None]) + np.array((236, 230, 214), np.float32) * 0.75 * latm[..., None]
    border = (d < 44).astype(np.float32)
    goldl = ((d > 58) & (d < 70)).astype(np.float32)
    col = pat * (1 - border[..., None]) + np.array((250, 246, 236), np.float32) * border[..., None]
    col = col * (1 - goldl[..., None]) + np.array(GOLD, np.float32) * goldl[..., None]
    return img * (1 - inside[..., None]) + col * inside[..., None]

def frame(t, fi):
    lines = spec["lines"]; ln = active_line(spec, t) or lines[0]; i = lines.index(ln)
    img = scene_img(t, i)
    if i > 0:
        ph = (t - (ln["_s"] - 0.2)) / WIPE
        if ph < 1:
            old = scene_img(ln["_s"] - 0.2, i - 1)
            img = wipe(old, img, max(0.0, ph))
    if t > total - 0.45:
        a = ease((t - (total - 0.45)) / 0.45)
        img = img * (1 - a) + scene_img(0.0, 0) * a
    img = caption(img, t)
    y = 1850; pw = (W - 120) * t / total
    paint(img, (30, 16, 8), lambda m: cv2.line(m, tuple(P((60, y))), tuple(P((W - 60, y))), 255, 8, cv2.LINE_AA, 4))
    if pw > 1:
        paint(img, GOLD, lambda m: cv2.line(m, tuple(P((60, y))), tuple(P((60 + pw, y))), 255, 8, cv2.LINE_AA, 4))
        paint(img, CREAM, lambda m: cv2.circle(m, tuple(P((60 + pw, y))), 10 * 16, 255, -1, cv2.LINE_AA, 4))
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=22); print(f"done {total:.1f}s")
