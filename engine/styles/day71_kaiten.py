"""Day 71 — KAITEN-COUNTER style (most 'wasabi' is really horseradish).
A conveyor-belt sushi bar seen from the stool:
- dark cedar wall with warm overhead light; a hanging tear-off MENU PAD of washi paper (fibres, mottling, deckle
  shadow) in a black-lacquer frame with a vermilion inner rule, hung from brass rings;
- everything on the menu is SUMI INK + VERMILION + a few food colours painted onto the washi: text masks get a soft
  ink bleed and a fibre-textured fill so they sit IN the paper (Dela Gothic One headlines, Shippori Mincho for the
  small Japanese/Latin labels: 本日のおすすめ, 山葵, 時価);
- scene cuts tear the old menu page upward (it lifts and squeezes to the top bar, shadow underneath);
- below the menu a stainless conveyor runs right -> left the whole video: crescent belt links, rails with a
  highlight, ceramic plates with coloured rims; each plate carries the dish of the scene that was on when it
  entered (nigiri, maki, wasabi dab, horseradish root, mustard, dye drop, rhizome, golden 'market price' plate);
- hinoki counter at the bottom holds the captions on a washi strip (sumi text, vermilion active word);
- ending: a wooden menu FUDA tag on a string flips over from FAKE (wood, ink) to TRUE (vermilion lacquer).
Music: original koto-like plucked yo-scale bed (Karplus-Strong), soft taiko on cuts, shaker ticks.
Usage: python3 engine/styles/day71_kaiten.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

_F = {}
def F(kind, s):
    k = (kind, int(s))
    if k not in _F:
        name = {"d": "DelaGothicOne-Regular.ttf", "m": "ShipporiMinchoB1-ExtraBold.ttf"}[kind]
        _F[k] = ImageFont.truetype(f"{FONTS}/{name}", int(s))
    return _F[k]

C = lambda *v: np.array(v, np.float32)
INK = (28, 24, 24); RED = (206, 52, 36); WASABI = (122, 170, 58); DKG = (62, 104, 44); LEAF = (88, 140, 52)
TAN = (214, 186, 140); MUST = (232, 178, 38); WATER = (70, 124, 168); GREY = (150, 148, 140); GOLD = (196, 150, 52)
WOOD = (176, 128, 80); DULL = (138, 140, 92)
WASHI_C = C(241, 233, 214)

def smooth(a, b, x): u = np.clip((x - a) / (b - a), 0, 1); return u * u * (3 - 2 * u)
def fbm(h, w, seed, octaves=4, base=32):
    r = np.random.default_rng(seed); out = np.zeros((h, w), np.float32); amp = 1.0
    for o in range(octaves):
        s = max(2, base >> o)
        n = r.normal(0, 1, (h // s + 2, w // s + 2)).astype(np.float32)
        out += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) * amp; amp *= 0.5
    return out / 1.6

# ---------- static set ----------
BX, BY, BW, BH = 70, 118, 940, 1000          # menu paper (inside frame)
BELT_Y0, BELT_Y1 = 1178, 1478                 # conveyor block
COUNTER_Y = 1490

def make_wall():
    img = np.zeros((H, W, 3), np.float32)
    g = fbm(H // 8, W, 3, 4, 40); g = cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC)
    xx = np.arange(W, dtype=np.float32)[None, :]
    grain = np.sin(xx * 0.09 + g * 6) * 0.5 + 0.5
    base = C(58, 38, 28)
    img[:] = base * (0.8 + 0.22 * grain[..., None] + 0.08 * g[..., None])
    for x in range(0, W, 180): img[:, x:x + 3] *= 0.55
    yy, xx2 = np.mgrid[0:H, 0:W].astype(np.float32)
    light = 0.55 + 0.6 * np.exp(-(((xx2 - W / 2) / 700) ** 2 + ((yy - 300) / 1100) ** 2))
    img *= light[..., None]
    # counter (hinoki)
    cg = fbm(H - COUNTER_Y, W // 4, 5, 4, 30); cg = cv2.resize(cg, (W, H - COUNTER_Y), interpolation=cv2.INTER_CUBIC)
    yy3 = np.arange(H - COUNTER_Y, dtype=np.float32)[:, None]
    gr = np.sin(yy3 * 0.35 + cg * 5) * 0.5 + 0.5
    ctr = C(222, 190, 146) * (0.86 + 0.1 * gr[..., None] + 0.05 * cg[..., None])
    ctr *= (1 - 0.25 * (yy3 / (H - COUNTER_Y)))[..., None]
    img[COUNTER_Y:] = ctr
    img[COUNTER_Y:COUNTER_Y + 4] = C(246, 226, 190)
    # chopsticks on a rest + soy dish (static props on the counter, below the caption strip)
    sh = np.zeros((H, W), np.float32)
    cv2.line(sh, (110, 1832), (760, 1772), 1.0, 22, cv2.LINE_AA); cv2.ellipse(sh, (880, 1812), (110, 40), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    sh = cv2.GaussianBlur(sh, (0, 0), 9); img *= (1 - 0.35 * sh)[..., None]
    for dy, w0 in ((0, 13), (22, 13)):
        cv2.line(img, (100, 1806 + dy), (740, 1752 + dy), (120, 30, 26), w0, cv2.LINE_AA)
        cv2.line(img, (100, 1802 + dy), (740, 1749 + dy), (170, 60, 50), 3, cv2.LINE_AA)
        cv2.line(img, (100, 1806 + dy), (250, 1793 + dy), (30, 20, 20), w0, cv2.LINE_AA)
    cv2.ellipse(img, (600, 1790), (34, 16), 0, 0, 360, (230, 228, 220), -1, cv2.LINE_AA)
    cv2.ellipse(img, (870, 1796), (110, 40), 0, 0, 360, (238, 236, 230), -1, cv2.LINE_AA)
    cv2.ellipse(img, (870, 1796), (110, 40), 0, 0, 360, (46, 86, 170), 6, cv2.LINE_AA)
    cv2.ellipse(img, (870, 1800), (78, 26), 0, 0, 360, (62, 30, 18), -1, cv2.LINE_AA)
    cv2.ellipse(img, (845, 1792), (26, 7), 0, 0, 360, (120, 80, 60), -1, cv2.LINE_AA)
    # menu frame: black lacquer + vermilion inner rule
    fr = 24
    cv2.rectangle(img, (BX - fr - 6, BY - fr + 4), (BX + BW + fr + 6, BY + BH + fr + 14), (0, 0, 0), -1)
    img[BY - fr - 4 + 18:BY + BH + fr + 18, BX - fr + 10:BX + BW + fr + 10] *= 0.5   # drop shadow
    cv2.rectangle(img, (BX - fr, BY - fr), (BX + BW + fr, BY + BH + fr), (22, 16, 16), -1)
    cv2.rectangle(img, (BX - fr + 3, BY - fr + 3), (BX + BW + fr - 3, BY - fr + 7), (70, 60, 58), -1)  # lacquer sheen
    cv2.rectangle(img, (BX - 7, BY - 7), (BX + BW + 6, BY + BH + 6), RED, 4)
    for x in (BX + 150, BX + BW - 150):     # brass rings + cords
        cv2.line(img, (x, 0), (x, BY - fr), (120, 96, 60), 4, cv2.LINE_AA)
        cv2.circle(img, (x, BY - fr - 18), 16, (200, 160, 80), 5, cv2.LINE_AA)
        cv2.circle(img, (x - 3, BY - fr - 22), 5, (250, 220, 150), -1, cv2.LINE_AA)
    return img
WALL = make_wall()

def make_washi():
    n1 = fbm(BH, BW, 7, 5, 120); n2 = fbm(BH, BW, 8, 3, 10)
    img = np.ones((BH, BW, 3), np.float32) * WASHI_C
    img *= (1 + 0.035 * n1[..., None] + 0.015 * n2[..., None])
    r = np.random.default_rng(9)
    fib = np.zeros((BH, BW), np.float32)
    for _ in range(900):   # kozo fibres
        x, y = r.uniform(0, BW), r.uniform(0, BH); a = r.uniform(0, math.pi); L = r.uniform(12, 70)
        pts = []
        for k in range(6):
            u = k / 5; a2 = a + math.sin(u * 3 + x) * 0.4
            pts.append((x + math.cos(a2) * L * u, y + math.sin(a2) * L * u))
        cv2.polylines(fib, [np.array(pts, np.int32)], False, r.choice([-1.0, 1.0]) * r.uniform(0.3, 1.0), 1, cv2.LINE_AA)
    img += cv2.GaussianBlur(fib, (0, 0), 0.6)[..., None] * C(10, 9, 8)
    yy, xx = np.mgrid[0:BH, 0:BW].astype(np.float32)
    vig = 1 - 0.12 * ((((xx - BW / 2) / BW) ** 2 + ((yy - BH / 2) / BH) ** 2) * 3)
    img *= vig[..., None]
    return img
WASHI = make_washi()
PAINT_TEX = (1 - 0.18 * np.clip(fbm(BH, BW, 12, 3, 6), -1, 1) * 0.5 - 0.1 * np.clip(fbm(BH, BW, 13, 2, 40), -1, 1)).astype(np.float32)

# ---------- menu page painter ----------
class Page:
    """Colour-keyed masks; shapes via cv2 (np) and text via PIL, composited as ink on washi."""
    def __init__(self):
        self.np = {}; self.pil = {}
    def m(self, col):
        if col not in self.np: self.np[col] = np.zeros((BH, BW), np.float32)
        return self.np[col]
    def d(self, col):
        self.m(col)
        if col not in self.pil: self.pil[col] = Image.new("L", (BW, BH), 0)
        return ImageDraw.Draw(self.pil[col])
    def text(self, s, kind, size, y, col=INK, x=None, maxw=BW - 90, anchor="center", alpha=1.0, dy=0):
        f = F(kind, size)
        while f.getlength(s) > maxw and size > 30: size -= 4; f = F(kind, size)
        w = f.getlength(s)
        x0 = (BW - w) / 2 if x is None else (x - w / 2 if anchor == "center" else x)
        self.d(col).text((x0, y + dy), s, font=f, fill=int(255 * alpha))
        return y + size, w
    def render(self):
        img = WASHI.copy()
        for col, a in self.np.items():
            if col in self.pil: a = np.maximum(a, np.asarray(self.pil[col], np.float32) / 255)
            if a.max() <= 0: continue
            c = C(*col)
            bleed = cv2.GaussianBlur(a, (0, 0), 2.2) * 0.22
            img = img * (1 - bleed[..., None]) + c * 0.85 * bleed[..., None]
            al = np.clip(a, 0, 1)[..., None]
            img = img * (1 - al) + (c * PAINT_TEX[..., None]) * al
        return img

def header(p, jp, en, y=34):
    f = F("m", 40); wj = f.getlength(jp)
    p.d(RED).text(((BW - wj) / 2, y), jp, font=f, fill=255)
    p.text(en, "m", 30, y + 58, INK)
    m = p.m(INK)
    cv2.line(m, (90, y + 112), (BW - 90, y + 112), 1.0, 3, cv2.LINE_AA)
    cv2.line(m, (90, y + 120), (BW - 90, y + 120), 0.6, 1, cv2.LINE_AA)
    return y + 150

def hanko(p, cx, cy, s, chars, rot=-8, alpha=1.0):
    """vermilion seal with white (cut-out) characters, slightly irregular edge."""
    lay = Image.new("L", (s * 2, s * 2), 0); d = ImageDraw.Draw(lay)
    d.rounded_rectangle([s // 2, s // 2, s // 2 + s, s // 2 + s], radius=s // 8, fill=255)
    f = F("m", int(s * 0.42)); n = len(chars)
    for i, ch in enumerate(chars):
        w = f.getlength(ch)
        d.text((s - w / 2, s // 2 + s * 0.06 + i * s * 0.44), ch, font=f, fill=0)
    lay = lay.rotate(rot, resample=Image.BICUBIC)
    a = np.asarray(lay, np.float32) / 255
    rr = np.random.default_rng(s); a *= np.clip(1 - 0.35 * (rr.random(a.shape) > 0.93), 0, 1)
    a = cv2.GaussianBlur(a, (0, 0), 0.7) * alpha
    m = p.m(RED); x0, y0 = int(cx - s), int(cy - s)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(BW, x0 + 2 * s), min(BH, y0 + 2 * s)
    m[ya:yb, xa:xb] = np.maximum(m[ya:yb, xa:xb], a[ya - y0:yb - y0, xa - x0:xb - x0])

def stamp_box(p, cx, cy, s, size, col=RED, rot=-10, alpha=1.0, scale=1.0):
    """rectangular ink stamp with outline text (e.g. NOT WASABI)."""
    f = F("d", int(size * scale)); w = f.getlength(s); h = size * scale
    lay = Image.new("L", (int(w + 120 * scale), int(h + 110 * scale)), 0); d = ImageDraw.Draw(lay)
    pad = 26 * scale
    d.rectangle([pad, pad, lay.width - pad, lay.height - pad], outline=255, width=int(9 * scale))
    d.text(((lay.width - w) / 2, (lay.height - h) / 2 - h * 0.12), s, font=f, fill=255)
    lay = lay.rotate(rot, resample=Image.BICUBIC, expand=True)
    a = np.asarray(lay, np.float32) / 255
    rr = np.random.default_rng(3); a *= np.clip(1 - 0.5 * (rr.random(a.shape) > 0.9), 0, 1) * alpha
    m = p.m(col); x0, y0 = int(cx - lay.width / 2), int(cy - lay.height / 2)
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(BW, x0 + lay.width), min(BH, y0 + lay.height)
    m[ya:yb, xa:xb] = np.maximum(m[ya:yb, xa:xb], a[ya - y0:yb - y0, xa - x0:xb - x0])

def mound(m, cx, cy, r, a=1.0):
    pts = []
    for k in range(40):
        u = k / 39 * math.pi
        rr_ = r * (1 + 0.06 * math.sin(u * 7))
        pts.append((cx + math.cos(u) * rr_ * 1.25, cy - math.sin(u) * rr_ * (0.8 + 0.25 * math.sin(u * 2.5))))
    cv2.fillPoly(m, [np.array(pts, np.int32)], a, cv2.LINE_AA)
    cv2.ellipse(m, (int(cx), int(cy)), (int(r * 1.25), int(r * 0.25)), 0, 0, 180, a, -1, cv2.LINE_AA)

def rhizome(p, cx, cy, h, w, ang=0.0, a=1.0, leaves=True, sc=1.0):
    """knobbly wasabi stem: stacked bumps with leaf-scar rings, stalks + heart leaves on top."""
    ca, sa = math.cos(ang), math.sin(ang)
    def P(x, y): return (int(cx + x * ca - y * sa), int(cy + x * sa + y * ca))
    g = p.m(WASABI); dk = p.m(DKG)
    n = 9
    for k in range(n):
        y = -h / 2 + h * k / (n - 1); ww = w * (0.72 + 0.28 * math.sin(k * 1.3) * 0.5 + 0.2 * k / n)
        cv2.ellipse(g, P(0, y), (int(ww / 2), int(h / n * 0.9)), math.degrees(ang), 0, 360, a, -1, cv2.LINE_AA)
    for k in range(1, n - 1):
        y = -h / 2 + h * k / (n - 1) + h / n * 0.5; ww = w * (0.8 + 0.2 * k / n)
        cv2.ellipse(dk, P(0, y), (int(ww / 2 * 0.95), int(6 * sc)), math.degrees(ang), 10, 170, a * 0.9, max(1, int(3 * sc)), cv2.LINE_AA)
        for j in (-0.3, 0.15):
            cv2.circle(dk, P(ww * j, y + 4 * sc), max(1, int(3 * sc)), a, -1, cv2.LINE_AA)
    if leaves:
        lf = p.m(LEAF)
        for j, (dx, L) in enumerate([(-1.5, 0.85), (-0.45, 1.2), (0.55, 1.1), (1.55, 0.8)]):
            top = P(dx * w * 0.9 * L, -h / 2 - h * 0.6 * L)
            cv2.line(lf, P(dx * w * 0.15, -h / 2 + 4), top, a, max(2, int(7 * sc)), cv2.LINE_AA)
            lx, ly = top; r = int(w * 0.30 * L)
            cv2.circle(lf, (lx - r // 2, ly - r // 3), r // 1, a, -1, cv2.LINE_AA)
            cv2.circle(lf, (lx + r // 2, ly - r // 3), r // 1, a, -1, cv2.LINE_AA)
            tri = np.array([(lx - int(r * 1.45), ly - r // 6), (lx + int(r * 1.45), ly - r // 6), (lx, ly + int(r * 1.3))], np.int32)
            cv2.fillPoly(lf, [tri], a, cv2.LINE_AA)
            cv2.line(dk, (lx, ly + int(r * 0.9)), (lx, ly - r), a * 0.8, max(1, int(3 * sc)), cv2.LINE_AA)

def root(m, cx, cy, L, wd, ang, a=1.0):
    ca, sa = math.cos(ang), math.sin(ang); pts = []
    for k in range(20):
        u = k / 19; r = wd / 2 * (1 - u) ** 0.8 + 2
        pts.append((cx + ca * L * u - sa * r, cy + sa * L * u + ca * r))
    for k in range(19, -1, -1):
        u = k / 19; r = wd / 2 * (1 - u) ** 0.8 + 2
        pts.append((cx + ca * L * u + sa * r, cy + sa * L * u - ca * r))
    cv2.fillPoly(m, [np.array(pts, np.int32)], a, cv2.LINE_AA)

def drop(m, cx, cy, r, a=1.0):
    cv2.circle(m, (int(cx), int(cy)), int(r), a, -1, cv2.LINE_AA)
    tri = np.array([(cx - r * 0.86, cy - r * 0.5), (cx + r * 0.86, cy - r * 0.5), (cx, cy - r * 2.0)], np.int32)
    cv2.fillPoly(m, [tri], a, cv2.LINE_AA)

def jar(p, cx, cy, s, a=1.0):
    m = p.m(MUST); ink = p.m(INK)
    cv2.rectangle(m, (int(cx - s * 0.5), int(cy - s * 0.6)), (int(cx + s * 0.5), int(cy + s * 0.6)), a, -1)
    cv2.rectangle(ink, (int(cx - s * 0.56), int(cy - s * 0.85)), (int(cx + s * 0.56), int(cy - s * 0.6)), a, -1)
    cv2.rectangle(ink, (int(cx - s * 0.5), int(cy - s * 0.6)), (int(cx + s * 0.5), int(cy + s * 0.6)), a, 4, cv2.LINE_AA)

# ---------- scenes (paint the menu page; return list of conveyor dishes) ----------
def title_lines(p, lines, y, lt, gap=8, stag=0.0):
    for i, (s, size, col) in enumerate(lines):
        a = 1.0 if stag == 0 else ease((lt - i * stag) / 0.22)
        y2, _ = p.text(s, "d", size, y, col, alpha=a, dy=int((1 - a) * -30))
        y = y2 + gap
    return y

def hook(p, lt, dur):
    y = header(p, "本日のおすすめ", "TODAY'S SPECIAL")
    y = title_lines(p, [("THE WASABI", 126, INK), ("YOU'VE EATEN", 126, INK), ("PROBABLY", 96, INK),
                        ("WASN'T WASABI", 138, RED)], y + 20, lt, 14)
    # dish on the menu: plate + wasabi dab with a question stamp
    pl = p.m(INK); cy = 870
    cv2.ellipse(pl, (BW // 2 - 90, cy + 20), (190, 56), 0, 0, 360, 1.0, 5, cv2.LINE_AA)
    cv2.ellipse(pl, (BW // 2 - 90, cy + 20), (150, 40), 0, 0, 360, 0.5, 2, cv2.LINE_AA)
    mound(p.m(WASABI), BW // 2 - 90, cy + 22, 64)
    cv2.line(p.m(DKG), (BW // 2 - 150, cy - 8), (BW // 2 - 40, cy - 30), 0.7, 4, cv2.LINE_AA)
    hanko(p, BW // 2 + 230, cy - 10, 150, "山葵", rot=-8)
    p.text("…really?", "m", 58, cy - 190, RED, x=BW // 2 - 90)
    return ["wasabi", "nigiri", "wasabi", "maki"]

def tease(p, lt, dur):
    y = header(p, "ご注意", "A WARNING FROM THE CHEF")
    y = title_lines(p, [("THE REAL ONE", 120, INK), ("HAS A", 110, INK), ("DEADLINE", 176, RED)], y + 20, lt, 12, 0.12)
    # hourglass (ink), sand green, falling
    cx, cy, hh, ww = BW // 2, 840, 130, 92
    ink = p.m(INK)
    cv2.line(ink, (cx - ww - 20, cy - hh), (cx + ww + 20, cy - hh), 1.0, 12, cv2.LINE_AA)
    cv2.line(ink, (cx - ww - 20, cy + hh), (cx + ww + 20, cy + hh), 1.0, 12, cv2.LINE_AA)
    glass = np.array([(cx - ww, cy - hh + 6), (cx + ww, cy - hh + 6), (cx + 10, cy), (cx + ww, cy + hh - 6), (cx - ww, cy + hh - 6), (cx - 10, cy)], np.int32)
    cv2.polylines(ink, [glass], True, 1.0, 5, cv2.LINE_AA)
    u = min(1.0, lt / max(1.0, dur)); g = p.m(WASABI)
    top = cy - 14 - (hh - 30) * (1 - u) * 0.9
    tri = np.array([(cx - (cy - top) * ww / hh * 0.92, top), (cx + (cy - top) * ww / hh * 0.92, top), (cx, cy - 8)], np.int32)
    if cy - top > 12: cv2.fillPoly(g, [tri], 1.0, cv2.LINE_AA)
    bh = (hh - 30) * (0.15 + 0.75 * u)
    cv2.fillPoly(g, [np.array([(cx - ww + 14, cy + hh - 10), (cx + ww - 14, cy + hh - 10), (cx, cy + hh - 10 - bh)], np.int32)], 1.0, cv2.LINE_AA)
    cv2.line(g, (cx, cy), (cx, int(cy + hh - 10 - bh)), 1.0, 4, cv2.LINE_AA)
    return ["maki", "wasabi", "nigiri"]

def recipe(p, lt, dur):
    y = header(p, "原材料", "WHAT'S IN THE GREEN PASTE?")
    rows = [("HORSERADISH", "horse"), ("MUSTARD", "mustard"), ("GREEN DYE", "dye")]
    step = max(0.55, (dur - 1.2) / 3.2)
    y0 = y + 40
    for i, (s, kind) in enumerate(rows):
        a = ease((lt - 0.15 - i * step) / 0.25)
        if a <= 0: continue
        yy = y0 + i * 190; dx = int((1 - a) * 60)
        if kind == "horse":
            root(p.m(TAN), 120 + dx, yy + 70, 170, 58, -0.25, a)
            for j in range(4): cv2.line(p.m((150, 116, 76)), (150 + j * 32 + dx, yy + 50 - j * 8), (158 + j * 32 + dx, yy + 88 - j * 8), 0.8 * a, 3, cv2.LINE_AA)
            for j in (-0.5, 0.0, 0.5): cv2.line(p.m(LEAF), (122 + dx, yy + 70), (int(122 + dx - 50 * math.cos(j + 1.2)), int(yy + 70 - 60 * math.sin(j + 1.2))), a, 6, cv2.LINE_AA)
        if kind == "mustard": jar(p, 190 + dx, yy + 70, 80, a)
        if kind == "dye": drop(p.m((60, 170, 70)), 190 + dx, yy + 95, 46, a)
        p.text(s, "d", 92, yy + 18, INK, x=330 + dx, anchor="left", alpha=a, maxw=BW - 360)
    if lt > 0.15 + 3 * step:
        u = (lt - 0.15 - 3 * step) / 0.22
        sc = 1 + 0.6 * max(0.0, 1 - u)
        stamp_box(p, BW // 2, 850, "NOT WASABI", 60, RED, -6, min(1.0, u * 2), sc)
    return ["horse", "mustard", "dye", "wasabi"]

def plant(p, lt, dur):
    y = header(p, "本わさび", "REAL WASABI · EUTREMA JAPONICUM")
    title_lines(p, [("A KNOBBLY STEM", 104, INK)], y + 10, lt)
    # running water bands
    wm = p.m(WATER)
    for k in range(6):
        yy = 800 + k * 34
        pts = [(x, yy + 10 * math.sin(x / 70 + lt * 3.2 + k)) for x in range(40, BW - 40, 8)]
        cv2.polylines(wm, [np.array(pts, np.int32)], False, 0.9 - k * 0.1, 7 - k // 2, cv2.LINE_AA)
    rhizome(p, BW // 2, 690, 260, 120, 0.0, 1.0, True, 1.0)
    # shade: little parasol-like line
    a = ease((lt - 0.6) / 0.3)
    p.text("SHADE", "m", 46, 330, INK, x=170, alpha=a)
    cv2.arrowedLine(p.m(INK), (170, 395), (300, 470), a, 4, cv2.LINE_AA, tipLength=0.15)
    b = ease((lt - 1.4) / 0.3)
    p.text("COLD, CLEAN", "m", 38, 600, RED, x=BW - 180, alpha=b)
    p.text("RUNNING WATER", "m", 38, 646, RED, x=BW - 180, alpha=b)
    cv2.arrowedLine(p.m(RED), (BW - 180, 704), (BW - 250, 800), b, 4, cv2.LINE_AA, tipLength=0.15)
    return ["rhizome", "nigiri", "rhizome"]

def years(p, lt, dur):
    y = header(p, "時価", "MARKET PRICE")
    u = ease(lt / 0.25)
    p.text("2+", "d", int(280 * (1.25 - 0.25 * u)), y - 10, RED, alpha=u)
    p.text("YEARS TO GROW", "d", 104, y + 300, INK)
    # growth timeline: two seasons ticking, rhizome grows
    m = p.m(INK); x0, x1, ty = 140, BW - 140, 735
    cv2.line(m, (x0, ty), (x1, ty), 1.0, 5, cv2.LINE_AA)
    g = min(1.0, max(0.0, (lt - 0.3) / max(0.8, dur - 0.8)))
    for k, lab in enumerate(["PLANT", "YEAR 1", "YEAR 2"]):
        x = int(x0 + (x1 - x0) * k / 2)
        on = g >= k / 2 - 0.01
        cv2.circle(p.m(RED if on else INK), (x, ty), 16, 1.0, -1 if on else 4, cv2.LINE_AA)
        p.text(lab, "m", 36, ty + 34, INK, x=x)
    cv2.line(p.m(RED), (x0, ty), (int(x0 + (x1 - x0) * g), ty), 1.0, 9, cv2.LINE_AA)
    rhizome(p, int(x0 + (x1 - x0) * g), ty - 30 - 25 * g, 30 + 40 * g, 22 + 18 * g, 0, 1.0, False, 0.5)
    if lt > dur * 0.55:
        q = ease((lt - dur * 0.55) / 0.25)
        stamp_box(p, BW // 2, 900, "RARE · PRICEY", 56, RED, 4, q, 1 + 0.4 * (1 - q))
    return ["gold", "rhizome", "gold"]

def grate(p, lt, dur):
    y = header(p, "鮫皮おろし", "SHARKSKIN GRATER")
    title_lines(p, [("GRATED FRESH", 120, INK), ("ON SHARKSKIN", 120, RED)], y + 10, lt, 10, 0.12)
    # wooden paddle with grey sharkskin face
    cx, cy = BW // 2, 760
    wd = p.m(WOOD)
    cv2.rectangle(wd, (cx - 230, cy - 190), (cx + 230, cy + 190), 1.0, -1)
    cv2.rectangle(wd, (cx - 40, cy + 190), (cx + 40, cy + 240), 1.0, -1)
    sk = p.m(GREY); cv2.rectangle(sk, (cx - 200, cy - 160), (cx + 200, cy + 160), 1.0, -1)
    dots = p.m((112, 110, 104))
    for yy in range(cy - 150, cy + 160, 14):
        for xx in range(cx - 192 + (7 if (yy // 14) % 2 else 0), cx + 196, 14):
            cv2.circle(dots, (xx, yy), 3, 1.0, -1, cv2.LINE_AA)
    # paste pile grows at the bottom of the face, rhizome circles over it
    g = min(1.0, lt / max(1.0, dur))
    mound(p.m(WASABI), cx - 40, cy + 120, 30 + 46 * g)
    ang = lt * 7.5
    rx, ry = cx + 60 + 50 * math.cos(ang), cy - 20 + 34 * math.sin(ang)
    rhizome(p, rx, ry - 40, 200, 86, 0.35, 1.0, False, 0.8)
    return ["wasabi", "nigiri", "maki"]

def fade(p, lt, dur):
    y = header(p, "賞味期限", "BEST BEFORE")
    title_lines(p, [("THE KICK FADES IN", 92, INK)], y + 4, lt)
    p.text("~15 MIN", "d", 200, y + 110, RED)
    u = min(1.0, max(0.0, (lt - 0.3) / max(1.0, dur - 0.6)))
    cx, cy, R = BW // 2, 790, 150
    ink = p.m(INK)
    cv2.circle(ink, (cx, cy), R + 22, 0.35, 3, cv2.LINE_AA)
    for k in range(12):
        a = k / 12 * 2 * math.pi
        cv2.line(ink, (int(cx + math.sin(a) * (R + 12)), int(cy - math.cos(a) * (R + 12))),
                 (int(cx + math.sin(a) * (R + 32)), int(cy - math.cos(a) * (R + 32))), 1.0, 4 if k % 3 == 0 else 2, cv2.LINE_AA)
    cv2.ellipse(p.m(RED), (cx, cy), (R + 22, R + 22), -90, 0, 360 * u, 1.0, 12, cv2.LINE_AA)
    col = tuple(int(WASABI[i] * (1 - u) + DULL[i] * u) for i in range(3))
    cv2.ellipse(ink, (cx, cy + 50), (110, 30), 0, 0, 360, 1.0, 4, cv2.LINE_AA)
    mound(p.m(col), cx, cy + 50, 70 - 6 * u)
    mins = 15 * (1 - u); p.text(f"{int(mins):02d}:{int((mins % 1) * 60):02d}", "m", 42, cy - 128, INK)
    # fading 'kick' wiggles over the mound
    kick = 1 - u
    for j in (-1, 0, 1):
        pts = [(cx + j * 50 + 8 * math.sin(k * 0.9 + lt * 8) * kick, cy - 20 - k * 7) for k in range(8)]
        cv2.polylines(p.m(RED), [np.array(pts, np.int32)], False, kick, 4, cv2.LINE_AA)
    return ["wasabi", "nigiri", "wasabi"]

def end(p, lt, dur, ln=None):
    ca = 0.45
    y = header(p, "本当", "THE VERDICT")
    p.text("SOUNDS FAKE?", "d", 116, y + 10, INK)
    u = ease((lt - ca) / 0.4)
    # fuda tag on a string, flips around its vertical axis
    cx, cy, tw, th = BW // 2, 600, 560, 190
    ink = p.m(INK)
    cv2.line(ink, (cx, y + 150), (cx, cy - th // 2), 1.0, 3, cv2.LINE_AA)
    cv2.circle(ink, (cx, y + 146), 9, 1.0, -1, cv2.LINE_AA)
    sx = abs(math.cos(math.pi * u)); front = u < 0.5
    hw = max(4, int(tw / 2 * sx))
    col = WOOD if front else RED
    m = p.m(col)
    cv2.rectangle(m, (cx - hw, cy - th // 2), (cx + hw, cy + th // 2), 1.0, -1)
    ink2 = p.m((20, 16, 16))
    cv2.rectangle(ink2, (cx - hw, cy - th // 2), (cx + hw, cy + th // 2), 1.0, 5)
    cv2.circle(ink2, (cx, cy - th // 2 + 22), 8, 1.0, -1, cv2.LINE_AA)
    if sx > 0.15:
        s = "FAKE" if front else "TRUE"
        f = F("d", 130); w = f.getlength(s)
        lay = Image.new("L", (int(w) + 20, 170), 0); ImageDraw.Draw(lay).text((10, -10), s, font=f, fill=255)
        lay = lay.resize((max(2, int(lay.width * sx)), lay.height), Image.BICUBIC)
        a = np.asarray(lay, np.float32) / 255
        x0, y0 = cx - lay.width // 2, cy - 72
        tgt = p.m((20, 16, 16) if front else (250, 240, 226))
        tgt[y0:y0 + lay.height, x0:x0 + lay.width] = np.maximum(tgt[y0:y0 + lay.height, x0:x0 + lay.width], a)
    if lt > ca + 0.3:
        q = ease((lt - ca - 0.3) / 0.25)
        p.text("IT'S TRUE.", "d", 150, 730, RED, alpha=q, dy=int((1 - q) * 30))
    if lt > ca + 0.6:
        q = ease((lt - ca - 0.6) / 0.25)
        p.text("FOLLOW FOR MORE", "d", 78, 900, INK, alpha=q)
    return ["wasabi", "nigiri", "maki"]

SCENES = {"hook": hook, "tease": tease, "recipe": recipe, "plant": plant, "years": years, "grate": grate,
          "fade": fade, "end": end}

# ---------- narration ----------
voice, words, total = narrate(spec, lead=0.08)
LINES = spec["lines"]

_page_cache = {}
def page_img(i, lt):
    ln = LINES[i]; dur = ln["_se"] - ln["_s"]
    key = (i, round(lt * FPS))
    if key in _page_cache: return _page_cache[key]
    p = Page(); dishes = SCENES[ln["scene"]["type"]](p, lt, dur)
    img = p.render(); res = (img, dishes)
    if len(_page_cache) > 8: _page_cache.clear()
    _page_cache[key] = res
    return res

def dishes_at(t):
    ln = active_line(spec, t) or LINES[0]; i = LINES.index(ln)
    return page_img(i, 0.0)[1] if False else _DISH[i]
_DISH = [SCENES[ln["scene"]["type"]](Page(), 0.0, 1.0) for ln in LINES]

# ---------- conveyor ----------
V, SP = 230.0, 300.0
RIM = [(46, 86, 170), (200, 48, 40), (40, 40, 40), (60, 140, 90)]
PLATE_Y = 1338
def belt(img, t):
    y0, y1 = BELT_Y0, BELT_Y1
    # rails
    for ya, yb in ((y0, y0 + 30), (y1 - 26, y1)):
        g = np.linspace(0, 1, yb - ya, dtype=np.float32)[:, None, None]
        img[ya:yb] = C(120, 124, 128) * (0.65 + 0.6 * np.exp(-((g - 0.3) / 0.18) ** 2))
    img[y0 + 30:y0 + 36] = C(30, 30, 32)
    # belt
    img[y0 + 36:y1 - 26] = C(70, 72, 74)
    off = (V * t) % 64
    for k in range(-1, W // 64 + 2):
        x = int(k * 64 - off)
        cv2.ellipse(img, (x, (y0 + y1) // 2), (40, (y1 - y0) // 2 - 36), 0, -80, 80, (46, 47, 50), 4, cv2.LINE_AA)
        cv2.ellipse(img, (x + 3, (y0 + y1) // 2), (40, (y1 - y0) // 2 - 36), 0, -80, 80, (98, 100, 104), 2, cv2.LINE_AA)
    img[y0 + 36:y0 + 50] *= 0.7
    # plates
    first = int(math.floor((V * t - W - 200) / SP)) - 1
    for k in range(first, first + 8):
        x = W + 200 + k * SP - V * t
        if x < -200 or x > W + 200: continue
        t_enter = (W + 200 + k * SP - (W + 160)) / V
        d = dishes_at(max(0.0, t_enter))
        kind = d[k % len(d)]
        plate(img, x, PLATE_Y, kind, RIM[k % 4] if kind != "gold" else GOLD)

def plate(img, x, y, kind, rim):
    x = int(x)
    sh = np.zeros((100, 300), np.float32); cv2.ellipse(sh, (150, 50), (130, 42), 0, 0, 360, 1.0, -1); sh = cv2.GaussianBlur(sh, (0, 0), 8)
    xa, xb = max(0, x - 150), min(W, x + 150)
    if xb > xa:
        reg = img[y - 30:y + 70, xa:xb]; reg *= (1 - 0.45 * sh[:, xa - (x - 150):xb - (x - 150)])[..., None]
    cv2.ellipse(img, (x, y), (128, 52), 0, 0, 360, (236, 234, 228), -1, cv2.LINE_AA)
    cv2.ellipse(img, (x, y), (128, 52), 0, 0, 360, rim, 12, cv2.LINE_AA)
    cv2.ellipse(img, (x, y + 4), (84, 30), 0, 0, 360, (214, 212, 206), 2, cv2.LINE_AA)
    dish(img, x, y - 6, kind)

def blob(img, pts, col, edge=None):
    pts = np.array(pts, np.int32); cv2.fillPoly(img, [pts], col, cv2.LINE_AA)
    if edge: cv2.polylines(img, [pts], True, edge, 2, cv2.LINE_AA)

def dish(img, x, y, kind):
    if kind == "nigiri":
        cv2.ellipse(img, (x, y), (70, 26), 0, 0, 360, (246, 244, 238), -1, cv2.LINE_AA)
        cv2.ellipse(img, (x, y - 14), (74, 24), -4, 0, 360, (240, 120, 70), -1, cv2.LINE_AA)
        for k in range(-2, 3): cv2.line(img, (x + k * 22 - 10, y - 32), (x + k * 22 + 6, y + 2), (250, 190, 160), 4, cv2.LINE_AA)
    elif kind == "maki":
        for dx in (-40, 40):
            cv2.ellipse(img, (x + dx, y), (36, 20), 0, 0, 180, (24, 34, 28), -1, cv2.LINE_AA)
            cv2.rectangle(img, (x + dx - 36, y - 26), (x + dx + 36, y), (24, 34, 28), -1)
            cv2.ellipse(img, (x + dx, y - 26), (36, 16), 0, 0, 360, (246, 244, 238), -1, cv2.LINE_AA)
            cv2.ellipse(img, (x + dx, y - 26), (36, 16), 0, 0, 360, (24, 34, 28), 4, cv2.LINE_AA)
            cv2.ellipse(img, (x + dx, y - 26), (12, 6), 0, 0, 360, (210, 60, 50), -1, cv2.LINE_AA)
    elif kind == "wasabi":
        m = np.zeros((120, 200), np.float32); mound(m, 100, 90, 40); m = cv2.GaussianBlur(m, (0, 0), 0.8)
        sh = np.linspace(1.15, 0.8, 200, dtype=np.float32)[None, :, None]
        xa, xb = max(0, x - 100), min(W, x + 100)
        if xb > xa:
            mm = m[:, xa - (x - 100):xb - (x - 100)][..., None]; ss = sh[:, xa - (x - 100):xb - (x - 100)]
            reg = img[y - 80:y + 40, xa:xb]
            reg[:] = reg * (1 - mm) + C(*WASABI) * ss * mm
    elif kind == "horse":
        m = np.zeros((H, 1), np.float32)
        pts = []
        for k in range(16):
            u = k / 15; r = 24 * (1 - u) ** 0.8 + 3; pts.append((x - 80 + 160 * u, y - 10 - r + 6 * u))
        for k in range(15, -1, -1):
            u = k / 15; r = 24 * (1 - u) ** 0.8 + 3; pts.append((x - 80 + 160 * u, y - 10 + r + 6 * u))
        blob(img, pts, TAN, (150, 120, 80))
        for k in range(4): cv2.line(img, (x - 60 + k * 30, y - 24), (x - 52 + k * 30, y + 4), (170, 140, 100), 2, cv2.LINE_AA)
    elif kind == "mustard":
        cv2.ellipse(img, (x, y - 4), (56, 22), 0, 0, 360, (210, 150, 30), -1, cv2.LINE_AA)
        cv2.ellipse(img, (x - 6, y - 12), (40, 16), 0, 0, 360, MUST, -1, cv2.LINE_AA)
        cv2.circle(img, (x - 18, y - 18), 6, (250, 220, 120), -1, cv2.LINE_AA)
    elif kind == "dye":
        cv2.circle(img, (x, y - 14), 30, (60, 170, 70), -1, cv2.LINE_AA)
        cv2.fillPoly(img, [np.array([(x - 26, y - 30), (x + 26, y - 30), (x, y - 86)], np.int32)], (60, 170, 70), cv2.LINE_AA)
        cv2.circle(img, (x - 10, y - 24), 7, (170, 230, 170), -1, cv2.LINE_AA)
    elif kind in ("rhizome", "gold"):
        for k in range(6):
            cv2.ellipse(img, (x - 70 + k * 28, y - 16), (22, 26 - k), 0, 0, 360, WASABI if k % 2 else (108, 156, 50), -1, cv2.LINE_AA)
        for k in range(1, 6): cv2.line(img, (x - 70 + k * 28 - 14, y - 34), (x - 70 + k * 28 - 14, y + 2), DKG, 3, cv2.LINE_AA)
        for j, a in enumerate((-0.5, -0.2, 0.2)):
            cv2.line(img, (x + 80, y - 16), (int(x + 80 + 70 * math.cos(a - 0.6)), int(y - 16 + 70 * math.sin(a - 0.6))), LEAF, 6, cv2.LINE_AA)

# ---------- compositing ----------
groups = caption_groups(words, 3)
def caption(d, t):
    gi, g = group_at(groups, words, t)
    if g is None: return
    ws = [words[i][0] for i in g]; size = 76; f = F("d", size)
    while f.getlength(" ".join(ws)) > W - 200 and size > 40: size -= 4; f = F("d", size)
    gap = f.getlength(" ") + 10
    tw_ = sum(f.getlength(w) for w in ws) + gap * (len(ws) - 1); x = (W - tw_) / 2; y = 1588
    d.rectangle([x - 40 + 6, y - 20 + 8, x + tw_ + 40 + 6, y + size + 26 + 8], fill=(60, 36, 20, 110))
    d.rectangle([x - 40, y - 20, x + tw_ + 40, y + size + 26], fill=(244, 236, 218, 255))
    d.rectangle([x - 40, y - 20, x + tw_ + 40, y - 12], fill=RED + (255,))
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2]; wl = f.getlength(w)
        if on: d.rectangle([x - 8, y - 2, x + wl + 8, y + size + 12], fill=RED + (255,))
        d.text((x, y - size * 0.12), w, font=f, fill=(255, 250, 240) if on else INK); x += wl + gap

def menu_at(t):
    ln = active_line(spec, t) or LINES[0]; i = LINES.index(ln)
    lt = max(0.0, t - ln["_s"]); img, _ = page_img(i, lt)
    if t > total - 0.4:   # loop: tear off to the opening page
        cur = img; img, _ = page_img(0, 0.0); i = -1
        ph = (t - (total - 0.4)) / 0.36
        h = int(BH * (1 - eout(min(1.0, ph)))); img = img.copy()
        sh = np.exp(-np.arange(60, dtype=np.float32) / 18)[:, None, None]
        yb = min(BH, h + 60); img[h:yb] *= (1 - 0.35 * sh[:yb - h])
        if h > 2: img[:h] = cv2.resize(cur, (BW, h), interpolation=cv2.INTER_AREA) * np.linspace(1.0, 0.82, h, dtype=np.float32)[:, None, None]
        return img
    if i > 0:
        ph = (t - (ln["_s"] - 0.1)) / 0.36
        if ph < 1:   # tear-off: old page lifts and squeezes to the top
            old, _ = page_img(i - 1, LINES[i - 1]["_se"] - LINES[i - 1]["_s"] - 0.1)
            h = int(BH * (1 - eout(ph)))
            img = img.copy()
            sh = np.exp(-np.arange(60, dtype=np.float32) / 18)[:, None, None]
            yb = min(BH, h + 60); img[h:yb] *= (1 - 0.35 * sh[:yb - h])
            if h > 2:
                sq = cv2.resize(old, (BW, h), interpolation=cv2.INTER_AREA)
                curl = np.linspace(1.0, 0.82, h, dtype=np.float32)[:, None, None]
                img[:h] = sq * curl
    return img

def scene_rgb(t):
    img = WALL.copy()
    img[BY:BY + BH, BX:BX + BW] = menu_at(t)
    belt(img, t)
    return img

def frame(t, fi):
    rgb = scene_rgb(t)
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).convert("RGBA")
    O = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(O)
    caption(d, t)
    d.rectangle([30, H - 18, W - 30, H - 8], fill=(40, 26, 18, 140))
    pw = int((W - 60) * t / total)
    if pw > 1: d.rectangle([30, H - 18, 30 + pw, H - 8], fill=RED + (255,))
    im.alpha_composite(O)
    return im.convert("RGB").tobytes()

# ---------- music: koto plucks (Karplus-Strong), taiko, shaker ----------
n = len(voice); music = np.zeros(n, np.float32); rng = np.random.default_rng(71)
def pluck(f, dur=1.6, bright=0.5):
    N = int(SR / f); L = int(dur * SR); y = np.zeros(L + N + 1, np.float32)
    y[:N] = rng.uniform(-1, 1, N) * (1 - bright) + np.sign(rng.uniform(-1, 1, N)) * bright
    y[N] = 0.5 * y[0]; pos = N + 1
    while pos < L + N:
        e = min(pos + N, L + N); s = slice(pos, e)
        y[s] = 0.996 * 0.5 * (y[pos - N:e - N] + y[pos - N - 1:e - N - 1])
        pos = e
    return y[N:N + L] * np.exp(-np.arange(L) / SR * 1.2)
def taiko(at, gain=0.35):
    t_ = np.arange(int(0.7 * SR)) / SR
    s = np.sin(2 * np.pi * (70 + 50 * np.exp(-t_ * 18)) * t_) * np.exp(-t_ * 5.5)
    s += rng.normal(0, 1, len(t_)) * np.exp(-t_ * 60) * 0.25
    place(music, at, s.astype(np.float32), gain)
def shaker(at, gain=0.02):
    nn = int(0.06 * SR); s = np.arange(nn) / SR; x = rng.normal(0, 1, nn); x = x - np.convolve(x, np.ones(3) / 3, "same")
    place(music, at, (x * np.sin(np.pi * s / 0.06)).astype(np.float32), gain)
YO = [293.66, 329.63, 392.0, 440.0, 493.88, 587.33, 659.25, 783.99]   # D yo pentatonic
BPM = 96; BEAT = 60 / BPM
pat = [0, 2, 3, 5, 4, 3, 2, 1, 0, 2, 3, 6, 5, 3, 4, 2]
bass = [146.83, 146.83, 196.0, 220.0]
k = 0; tt = 0.0
while tt < total:
    if k % 2 == 0 or k % 16 in (3, 11): place(music, tt, pluck(YO[pat[k % 16]], 1.4, 0.4), 0.10)
    if k % 8 == 0: place(music, tt, pluck(bass[(k // 8) % 4], 2.4, 0.2), 0.12)
    shaker(tt + BEAT / 4, 0.012); shaker(tt, 0.02 if k % 2 == 0 else 0.01)
    tt += BEAT / 2; k += 1
hook_hit(music, 0.3); taiko(0.0, 0.45)
for i, ln in enumerate(LINES):
    s0 = ln["_s"]
    if i > 0: whoosh(music, s0 - 0.04, 0.08, 0.32); taiko(s0 - 0.02, 0.28)
    if ln["scene"]["type"] == "recipe": taiko(s0 + 0.15 + 3 * max(0.55, (ln["_se"] - s0 - 1.2) / 3.2), 0.4)
    if ln["scene"]["type"] == "end":
        c = s0 + ln["scene"].get("click_at", 0.45); taiko(c, 0.4); taiko(c + 0.18, 0.3)
        for j, fq in enumerate((587.33, 659.25, 783.99, 880.0, 1174.66)): place(music, c + 0.25 + j * 0.07, pluck(fq, 1.5, 0.5), 0.09)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.45)

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in LINES))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=22); print(f"done {total:.1f}s")
