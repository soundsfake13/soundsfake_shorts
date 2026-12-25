"""Day 103 — SIGNAL-MEADOW style (firefly femmes fatales: Photuris fakes a love signal to eat other fireflies).
A summer night meadow watched through a field SIGNAL DECODER, unlike every earlier look:
- stage: deep teal night sky with a hazy moon glow and sparse stars, a soft treeline, three layers of grass blades
  (back / mid / near-black front) that sway with a per-pixel wind remap; ambient fireflies drift and blink;
- device chrome: a matte black decoder panel at the top (lime hairline frame, corner ticks, blinking REC dot,
  running night timecode) with two live MORSE RIBBONS — row M (male, lime) and row F (reply, amber) — that scroll
  left past a playhead; every flash in the meadow is written to the ribbon as a dot or dash; a status line under it
  reports what the decoder "understands" (LISTENING... / REPLY MATCH / SIGNAL LOST / ID: FEMME FATALE);
- creatures: a top-view firefly sprite (pale pronotum with dark spot, dark elytra with pale margins, antennae,
  legs, a lantern that glows additively in sync with the F ribbon), small males as glowing dots;
- type: Big Shoulders Display Black (tall, condensed night signage) for titles that DECODE — letters scramble
  through morse-ish glyphs and lock in left to right; Share Tech Mono for every decoder readout;
- palette: night teal, firefly lime, signal amber, warning red, moon cream;
- cuts: signal glitch (horizontal band shear + lime scanline flash) while the scenes cross;
- captions: Big Shoulders on a black pill with a lime hairline, active word lime; progress: lime line with a
  glowing firefly head;
- ending: a decoder rocker switch FAKE -> TRUE, both words written in morse under the track, knob = a lantern that
  turns from red to lime; then the frame dissolves back into the hook.
Music: original warm night bed in D (soft pad, slow plucked arpeggio), crickets, a blip for every flash,
low pulse in the date scene, snap stinger on "eats".
Usage: python3 engine/styles/day103_signalmeadow.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

CREAM = (246, 240, 222); MUTED = (150, 170, 166); LIME = (206, 255, 84); AMBER = (255, 178, 52)
RED = (255, 66, 78); TEAL = (8, 22, 28); INK = (4, 9, 11)
CAP_Y = 1615

FONTFILE = {"B": "BigShouldersDisplay-VF.ttf", "M": "ShareTechMono-Regular.ttf"}
_F = {}
def font(kind, s, wgt=900):
    k = (kind, int(s), wgt)
    if k not in _F:
        f = ImageFont.truetype(os.path.join(FONTS, FONTFILE[kind]), int(s))
        if kind == "B": f.set_variation_by_axes([wgt])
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
def gl(typ, word, after=0): ln = SC[typ]; return ln["_s"] + kw(ln, word, after)

T_EAT = gl("date", "eats")

# ---------------- flash schedule (drives sprites, ribbon, blips) ----------------
EV = [("F", 0.0, 0.5)]
c = 0.9
while c < total - 0.5:
    if c + 0.5 < T_EAT - 0.1:
        EV += [("M", c, 0.16), ("M", c + 0.5, 0.16)]
    EV.append(("F", c + 1.15, 0.24))
    c += 2.3
def lum(row, t):
    v = 0.0
    for r, a, d in EV:
        if r != row or t < a - 0.05 or t > a + d + 0.4: continue
        if t < a: x = (t - a + 0.05) / 0.05
        elif t < a + d: x = 1.0
        else: x = math.exp(-(t - a - d) / 0.12)
        v = max(v, x)
    return v

# ---------------- stage: sky, treeline, grass ----------------
rng0 = np.random.default_rng(103)
_yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
SKY = (np.array((5, 11, 20), np.float32) * (1 - _yy) + np.array((14, 40, 44), np.float32) * _yy) * np.ones((1, W, 1), np.float32)
_gy, _gx = np.mgrid[0:H, 0:W].astype(np.float32)
SKY += (np.exp(-((_gx - 830) ** 2 + (_gy - 470) ** 2) / (2 * 260 ** 2)) * 26)[..., None] * np.array((1.0, 1.0, 0.85), np.float32)
SKY += (np.exp(-((_gx - 830) ** 2 + (_gy - 470) ** 2) / (2 * 38 ** 2)) * 60)[..., None] * np.array((1.0, 0.98, 0.86), np.float32)
for _ in range(90):
    sx, sy = rng0.uniform(0, W), rng0.uniform(0, 1100); b = rng0.uniform(40, 150) * (1 - sy / 1300)
    cv2.circle(SKY, (int(sx * 4), int(sy * 4)), int(rng0.uniform(2, 5)), (b, b, b * 0.95), -1, cv2.LINE_AA, 2)
GRAIN = (cv2.GaussianBlur(rng0.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.8) * 3.0)[..., None]
VIG = (1 - 0.45 * np.clip(((_gx - W / 2) / (W * 0.75)) ** 2 + ((_gy - H * 0.5) / (H * 0.7)) ** 2, 0, 1))[..., None]
del _gy, _gx

GY0 = 1080  # grass region top
GH = H - GY0
def grass_layer(seed, n, col, ymin, ymax, wid, tall_edges=False):
    r = np.random.default_rng(seed); S = 2
    im = Image.new("L", (W * S, GH * S), 0); d = ImageDraw.Draw(im)
    for _ in range(n):
        bx = r.uniform(-40, W + 40)
        top = r.uniform(ymin, ymax)
        if tall_edges:
            edge = min(bx, W - bx) / (W / 2)
            top = top + (1 - (1 - edge) ** 2) * 160 if edge < 0.6 else top + 220 * edge
        h = H - top; lean = r.uniform(-0.35, 0.35) * h; w0 = r.uniform(*wid)
        pts_l, pts_r = [], []
        for k in range(13):
            u = k / 12; x = bx + lean * u * u; y = H - h * u
            ww = w0 * (1 - u) ** 0.9
            pts_l.append(((x - ww) * S, (y - GY0) * S)); pts_r.append(((x + ww) * S, (y - GY0) * S))
        d.polygon(pts_l + pts_r[::-1], fill=255)
    a = np.asarray(im.resize((W, GH), Image.LANCZOS)).astype(np.float32) / 255
    return a, np.array(col, np.float32)
TREE = np.zeros((GH, W), np.float32)
_tx = np.arange(W)
_ty = 1175 + 30 * np.sin(_tx / 140 + 1) + 18 * np.sin(_tx / 47) + 10 * np.sin(_tx / 17 + 2)
TREE = (np.arange(GY0, H)[:, None] > _ty[None, :]).astype(np.float32)
TREE = cv2.GaussianBlur(TREE, (0, 0), 1.2)
LAY = [grass_layer(1, 260, (11, 30, 30), 1190, 1330, (5, 9)),
       grass_layer(2, 170, (7, 19, 20), 1240, 1440, (8, 14)),
       grass_layer(3, 110, (2, 6, 7), 1330, 1560, (12, 22), tall_edges=True)]
_ry, _rx = np.mgrid[0:GH, 0:W].astype(np.float32)
_hfac = np.clip((H - (_ry + GY0)) / 700, 0, 1) ** 2

def stage(t):
    img = SKY.copy()
    reg = img[GY0:]
    reg *= (1 - TREE[..., None] * 0.92); reg += TREE[..., None] * np.array((6, 15, 17), np.float32) * 0.92
    dx = (np.sin(t * 1.1 + _rx * 0.006) * 9 + np.sin(t * 2.3 + _rx * 0.017 + 1.3) * 3) * _hfac
    for li, (a, col) in enumerate(LAY):
        amp = (0.5, 0.8, 1.1)[li]
        aa = cv2.remap(a, _rx - dx * amp, _ry, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[..., None]
        reg[:] = reg * (1 - aa) + col * aa
    return img

# ---------------- glow, text ----------------
_G = {}
def gk(r):
    r = max(1, int(r))
    if r not in _G:
        R = r * 4; y, x = np.mgrid[-R:R + 1, -R:R + 1].astype(np.float32)
        _G[r] = np.exp(-(x * x + y * y) / (2 * r * r)) + 0.5 * np.exp(-(x * x + y * y) / (2 * (r * 0.35) ** 2))
    return _G[r]
def glow(img, x, y, r, col, g=1.0):
    if g <= 0.01: return
    k = gk(r); R = k.shape[0] // 2; x0, y0 = int(x) - R, int(y) - R
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + k.shape[1]), min(H, y0 + k.shape[0])
    if X1 <= X0 or Y1 <= Y0: return
    img[Y0:Y1, X0:X1] += k[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None] * np.array(col, np.float32) * g

_SP = {}
def txt_spr(txt, kind, size, col, wgt=900, maxw=960, glw=0):
    key = (txt, kind, size, col, wgt, maxw, glw)
    if key not in _SP:
        s = size
        while font(kind, s, wgt).getlength(txt) > maxw and s > 20: s -= 2
        pad = 20 + glw * 2; f = font(kind, s, wgt)
        tw = int(f.getlength(txt)) + 2 * pad; th = int(s * 1.3) + 2 * pad
        im = Image.new("L", (2 * tw, 2 * th), 0)
        ImageDraw.Draw(im).text((tw, th), txt, font=font(kind, 2 * s, wgt), fill=255, anchor="mm")
        a = np.asarray(im.resize((tw, th), Image.LANCZOS)).astype(np.float32) / 255
        rgb = np.ones((th, tw, 3), np.float32) * np.array(col, np.float32)
        g = cv2.GaussianBlur(a, (0, 0), glw) if glw else None
        sh = cv2.GaussianBlur(a, (0, 0), 7)
        _SP[key] = (rgb, a, g, sh, tw - 2 * pad)
        if len(_SP) > 4000: _SP.clear()
    return _SP[key]
def put(img, spr, cx, cy, a=1.0, sc=1.0, shadow=0.6):
    rgb, al, g, sh, _ = spr
    if a <= 0.01: return
    if sc != 1.0:
        hh, ww = al.shape; nw, nh = max(2, int(ww * sc)), max(2, int(hh * sc))
        rgb = cv2.resize(rgb, (nw, nh)); al = cv2.resize(al, (nw, nh)); sh = cv2.resize(sh, (nw, nh))
        g = cv2.resize(g, (nw, nh)) if g is not None else None
    hh, ww = al.shape; x0 = int(round(cx - ww / 2)); y0 = int(round(cy - hh / 2))
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + ww), min(H, y0 + hh)
    if X1 <= X0 or Y1 <= Y0: return
    sl = (slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0)); reg = img[Y0:Y1, X0:X1]
    if shadow: reg *= (1 - sh[sl][..., None] * shadow * a)
    if g is not None: reg += rgb[sl] * g[sl][..., None] * 0.7 * a
    aa = al[sl][..., None] * a
    reg[:] = reg * (1 - aa) + rgb[sl] * aa

GLY = "-.-..-.-=:+/"
def scramble(txt, u, seed):
    n = len(txt); k = int(round(u * n)); r = np.random.default_rng(seed)
    return "".join(ch if (i < k or ch == " ") else GLY[r.integers(len(GLY))] for i, ch in enumerate(txt))
def dtitle(img, txt, size, cx, cy, lt, at, col=CREAM, dur=0.4, glw=0, maxw=960, fi=0, kind="B"):
    """Decoding title: letters scramble then lock left to right. at <= -1 means fully drawn from frame 0."""
    u = seq(lt, at, dur) if at > -1 else 1.0
    if lt < at: return
    s = scramble(txt, u, fi // 2 + hash(txt) % 997) if u < 1 else txt
    full = txt_spr(txt, kind, size, col, 900, maxw, glw)
    fs = font(kind, size, 900); size2 = size
    while fs.getlength(txt) > maxw and size2 > 20: size2 -= 2; fs = font(kind, size2, 900)
    sp = txt_spr(s, kind, size2, col, 900, 4000, glw)
    put(img, sp, cx, cy, a=min(1, 0.4 + u * 1.5))

def chip(img, txt, cx, cy, col, lt, at, size=36, a_=1.0):
    u = seq(lt, at, 0.2)
    if u <= 0: return
    sp = txt_spr(txt, "M", size, col, 400, 960); tw = sp[4]
    w = tw + 56; h = int(size * 1.7); x0, y0 = int(cx - w / 2), int(cy - h / 2)
    a = min(1, u * 2) * a_
    img[y0:y0 + h, x0:x0 + w] = img[y0:y0 + h, x0:x0 + w] * (1 - 0.78 * a) + np.array(INK, np.float32) * 0.78 * a
    cv2.rectangle(img, (x0, y0), (x0 + w - 1, y0 + h - 1), tuple(float(v) * a for v in col), 2, cv2.LINE_AA)
    k = int(14 * eout(u))
    for (px, py, sx, sy) in ((x0, y0, 1, 1), (x0 + w - 1, y0, -1, 1), (x0, y0 + h - 1, 1, -1), (x0 + w - 1, y0 + h - 1, -1, -1)):
        cv2.line(img, (px, py), (px + sx * k, py), col, 4); cv2.line(img, (px, py), (px, py + sy * k), col, 4)
    put(img, sp, cx, cy, a=a, shadow=0)

# ---------------- firefly sprite (top view, head up) ----------------
_FF = {}
def firefly_spr(L):
    """RGBA-ish sprite of length L px; returns rgb, alpha, lantern centre offset (from sprite centre)."""
    if L in _FF: return _FF[L]
    S = 4; w, h = int(L * 0.9), int(L * 1.25); im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    cx = w * S / 2; u = L * S / 100.0; top = h * S * 0.14
    lc = (70, 60, 52, 255)
    # legs
    for side in (-1, 1):
        for j, (ay, ex, ey) in enumerate(((36, 30, 26), (46, 34, 50), (56, 30, 74))):
            d.line([(cx + side * 9 * u, top + ay * u), (cx + side * ex * u, top + ey * u), (cx + side * (ex + 6) * u, top + (ey + 8) * u)], fill=lc, width=int(2.4 * u))
    # antennae
    for side in (-1, 1):
        pts = [(cx + side * (4 + 10 * s_ ** 1.2) * u, top + (6 - 14 * s_) * u) for s_ in np.linspace(0, 1, 12)]
        d.line(pts, fill=lc, width=int(2.0 * u))
    # lantern abdomen (under elytra tips)
    d.ellipse([cx - 11 * u, top + 74 * u, cx + 11 * u, top + 100 * u], fill=(228, 236, 150, 255))
    d.ellipse([cx - 8 * u, top + 80 * u, cx + 8 * u, top + 98 * u], fill=(250, 255, 190, 255))
    # elytra
    for side in (-1, 1):
        box = [cx + (0 if side > 0 else -17) * u, top + 22 * u, cx + (17 if side > 0 else 0) * u, top + 90 * u]
        d.rounded_rectangle(box, radius=int(9 * u), fill=(148, 128, 86, 255))
        inner = [box[0] + 2.4 * u, box[1] + 1.5 * u, box[2] - 2.4 * u, box[3] - 3 * u]
        d.rounded_rectangle(inner, radius=int(8 * u), fill=(46, 38, 34, 255))
        d.line([(cx + side * 9 * u, top + 30 * u), (cx + side * 9 * u, top + 80 * u)], fill=(66, 56, 48, 255), width=int(1.2 * u))
    d.line([(cx, top + 24 * u), (cx, top + 88 * u)], fill=(20, 16, 14, 255), width=int(1.6 * u))
    # head + pronotum shield
    d.ellipse([cx - 6 * u, top + 4 * u, cx + 6 * u, top + 15 * u], fill=(30, 26, 24, 255))
    d.chord([cx - 17 * u, top + 6 * u, cx + 17 * u, top + 40 * u], 180, 360, fill=(212, 178, 110, 255))
    d.rectangle([cx - 17 * u, top + 22 * u, cx + 17 * u, top + 25 * u], fill=(212, 178, 110, 255))
    d.ellipse([cx - 5 * u, top + 9 * u, cx + 5 * u, top + 22 * u], fill=(70, 34, 34, 255))
    d.chord([cx - 17 * u, top + 6 * u, cx + 17 * u, top + 40 * u], 200, 340, outline=(232, 120, 96, 255), width=int(1.6 * u))
    im = im.resize((w, h), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32)
    _FF[L] = (a[..., :3].copy(), a[..., 3] / 255, (0, (top / S + 88 * L / 100.0) - h / 2))
    return _FF[L]
def firefly(img, x, y, L, lantern, ang=0.0, a=1.0, col=LIME):
    rgb, al, (lx, ly) = firefly_spr(int(L))
    if ang:
        hh, ww = al.shape; M = cv2.getRotationMatrix2D((ww / 2, hh / 2), ang, 1.0)
        rgb = cv2.warpAffine(rgb, M, (ww, hh)); al = cv2.warpAffine(al, M, (ww, hh))
        ca, sa = math.cos(math.radians(-ang)), math.sin(math.radians(-ang)); lx, ly = lx * ca - ly * sa, lx * sa + ly * ca
    hh, ww = al.shape; x0, y0 = int(x - ww / 2), int(y - hh / 2)
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + ww), min(H, y0 + hh)
    sl = (slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0))
    # soft contact shadow + moonlit rim
    aa = al[sl][..., None] * a
    reg = img[Y0:Y1, X0:X1]
    reg[:] = reg * (1 - aa) + rgb[sl] * aa
    glow(img, x + lx, y + ly + L * 0.05, L * 0.12, col, 0.5 + 1.1 * lantern)
    glow(img, x + lx, y + ly + L * 0.05, L * 0.5, col, 0.06 + 0.22 * lantern)

def dotfly(img, x, y, r, lv, col=LIME):
    glow(img, x, y, r * 2.6, col, 0.12 + 0.5 * lv)
    glow(img, x, y, r, col, 0.2 + 1.2 * lv)
    cv2.circle(img, (int(x * 4), int(y * 4)), int(r * 0.9 * 4), (40, 36, 30), -1, cv2.LINE_AA, 2)
    cv2.circle(img, (int(x * 4), int((y + r * 0.6) * 4)), int(r * 0.6 * 4), tuple(min(255, c_ * (0.35 + 0.65 * lv) + 60) for c_ in col), -1, cv2.LINE_AA, 2)

AMB = [(rng0.uniform(60, 1020), rng0.uniform(980, 1480), rng0.uniform(0, 6.28), rng0.uniform(0.3, 0.8), rng0.uniform(2.6, 5)) for _ in range(16)]
def ambient(img, t, g=1.0):
    for (x, y, ph, sp, r) in AMB:
        xx = x + 40 * math.sin(t * sp * 0.6 + ph); yy = y + 22 * math.sin(t * sp + ph * 2)
        b = max(0.0, math.sin(t * sp * 2.1 + ph * 3)) ** 6
        glow(img, xx, yy, r * 2.4, (190, 240, 90), (0.05 + 0.35 * b) * g)
        glow(img, xx, yy, r * 0.7, (230, 255, 140), (0.15 + 0.9 * b) * g)

def rings(img, x, y, age, col, n=3, r0=30, spd=260, g=1.0):
    for k in range(n):
        a_ = age - k * 0.12
        if a_ <= 0 or a_ > 0.8: continue
        r = r0 + spd * a_; al = (1 - a_ / 0.8) * g
        cv2.circle(img, (int(x * 4), int(y * 4)), int(r * 4), tuple(c_ * al for c_ in col), 3, cv2.LINE_AA, 2)
def last_on(row, t):
    best = None
    for r, a, d in EV:
        if r == row and a <= t: best = a
    return best

# ---------------- decoder panel ----------------
PX0, PY0, PX1, PY1 = 50, 78, 1030, 344
RIB_X0, RIB_X1, PLAY = 170, 990, 860; PPS = 170
STATUS = {"hook": "LISTENING...", "tease": "DECODING INTENT...", "code": "PATTERN: MALE .. -> REPLY .",
          "crack": "REPLY MATCH  //  SOURCE: PHOTURIS", "date": "CONTACT...", "steal": "CHEM ACQUIRED: DEFENSE",
          "name": "ID: FEMME FATALE", "end": "STATUS: TRUE"}
def panel(img, t, ln, fi):
    reg = img[PY0:PY1, PX0:PX1]; reg *= 0.18; reg += np.array(INK, np.float32) * 0.6
    cv2.rectangle(img, (PX0, PY0), (PX1 - 1, PY1 - 1), (66, 92, 40), 2, cv2.LINE_AA)
    for (px, py, sx, sy) in ((PX0, PY0, 1, 1), (PX1 - 1, PY0, -1, 1), (PX0, PY1 - 1, 1, -1), (PX1 - 1, PY1 - 1, -1, -1)):
        cv2.line(img, (px, py), (px + sx * 34, py), LIME, 4); cv2.line(img, (px, py), (px, py + sy * 34), LIME, 4)
    on = (t % 1.0) < 0.6
    if on: glow(img, 92, 118, 7, RED, 1.2)
    put(img, txt_spr("REC", "M", 30, RED if on else (120, 50, 50), 400), 132, 118, shadow=0)
    put(img, txt_spr("SIGNAL DECODER  //  MEADOW 03", "M", 30, MUTED, 400), 420, 118, shadow=0)
    ss = int(t * 30) % 30; s_ = int(t) + 3
    put(img, txt_spr(f"21:47:{s_:02d}:{ss:02d}", "M", 30, CREAM, 400), 890, 118, shadow=0)
    # ribbons
    eaten = t >= T_EAT
    for row, yy, col, lab in (("M", 190, LIME, "M"), ("F", 252, AMBER, "F")):
        img[yy - 1:yy + 1, RIB_X0:RIB_X1] = img[yy - 1:yy + 1, RIB_X0:RIB_X1] * 0.5 + np.array((40, 60, 50), np.float32) * 0.5
        put(img, txt_spr(lab, "M", 34, col, 400), 112, yy, shadow=0)
        for r, a, d in EV:
            if r != row or a > t: continue
            xa = PLAY - (t - a) * PPS; xb = PLAY - (t - min(a + d, t)) * PPS
            if xb < RIB_X0: continue
            xa = max(xa, RIB_X0); xb = max(xb, xa + 6)
            lv = lum(row, t) if a + d + 0.4 > t else 0
            cv2.rectangle(img, (int(xa * 4), int((yy - 13) * 4)), (int(xb * 4), int((yy + 13) * 4)), col, -1, cv2.LINE_AA, 2)
            if lv > 0: glow(img, (xa + xb) / 2, yy, 14, col, 0.6 * lv)
        if row == "M" and eaten:
            xe = PLAY - (t - T_EAT) * PPS
            if xe > RIB_X0:
                cv2.line(img, (int(max(xe, RIB_X0)), yy), (PLAY, yy), RED, 3, cv2.LINE_AA)
                cv2.line(img, (int(xe), yy - 22), (int(xe), yy + 22), RED, 3, cv2.LINE_AA)
    cv2.line(img, (PLAY, 160), (PLAY, 282), (230, 240, 220), 2, cv2.LINE_AA)
    cv2.circle(img, (PLAY, 160), 5, CREAM, -1, cv2.LINE_AA)
    for k in range(9):
        x = PLAY - k * PPS * 0.5
        if x > RIB_X0: cv2.line(img, (int(x), 280), (int(x), 288 if k % 2 == 0 else 284), (90, 110, 100), 2)
    st = STATUS[ln["scene"]["type"]]; col = LIME
    if ln["scene"]["type"] == "date" and eaten: st, col = "SIGNAL LOST", RED
    lt = t - ln["_s"]
    k = len(st) if ln is LINES[0] else int(min(len(st), max(0, lt) * 40))
    shown = st[:k] + ("_" if (fi // 8) % 2 == 0 else " ")
    sp = txt_spr(shown, "M", 32, col, 400, 4000)
    put(img, sp, 90 + sp[4] / 2, 318, shadow=0)

# ---------------- scenes ----------------
BIG = (540, 1185)
def s_hook(img, lt, t, ln, fi):
    ambient(img, t)
    lv = lum("F", t)
    firefly(img, BIG[0], BIG[1] + 6 * math.sin(t * 1.4), 330, lv, ang=4 * math.sin(t * 0.7), col=AMBER)
    la = last_on("F", t)
    if la is not None: rings(img, BIG[0], BIG[1] + 175, t - la, AMBER, g=0.8)
    dtitle(img, "THIS FIREFLY", 140, 540, 480, lt, -1, CREAM, fi=fi)
    a_ = txt_spr("FLASHES A", "B", 140, CREAM)[4]; b_ = txt_spr("FAKE", "B", 140, RED, 900, 960, 14)[4]; gap = 34
    x0 = 540 - (a_ + gap + b_) / 2
    put(img, txt_spr("FLASHES A", "B", 140, CREAM), x0 + a_ / 2, 625)
    fk = 1.0 + 0.04 * math.sin(t * 7)
    put(img, txt_spr("FAKE", "B", 140, RED, 900, 960, 14), x0 + a_ + gap + b_ / 2, 625, sc=fk)
    dtitle(img, "LOVE SIGNAL", 140, 540, 770, lt, -1, AMBER, glw=8, fi=fi)
def s_tease(img, lt, t, ln, fi):
    ambient(img, t)
    firefly(img, BIG[0], BIG[1] + 60 + 6 * math.sin(t * 1.4), 260, lum("F", t), ang=4 * math.sin(t * 0.7), col=AMBER)
    dtitle(img, "WHAT SHE WANTS", 140, 540, 500, lt, 0.0, CREAM, fi=fi)
    # intent box
    x0, y0, x1, y1 = 150, 610, 930, 860
    a = seq(lt, 0.15, 0.2)
    if a > 0:
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - 0.8 * a) + np.array(INK, np.float32) * 0.8 * a
        cv2.rectangle(img, (x0, y0), (x1, y1), RED, 3, cv2.LINE_AA)
        put(img, txt_spr("INTENT:", "M", 40, MUTED, 400), 260, 660, a=a, shadow=0)
        r = np.random.default_rng(fi // 3)
        s = "".join(GLY[r.integers(len(GLY))] for _ in range(9))
        put(img, txt_spr(s, "B", 120, RED, 900, 4000, 10), 540, 760, a=a)
        bl = (fi // 6) % 2 == 0
        tri = np.array([[860, 640], [884, 682], [836, 682]], np.int32)
        if bl: cv2.fillPoly(img, [tri], RED, cv2.LINE_AA); put(img, txt_spr("!", "B", 34, INK, 900), 860, 668, shadow=0)
    dtitle(img, "...IS EVEN WORSE", 110, 540, 960, lt, kw(ln, "even") - 0.1, RED, glw=10, fi=fi)
MALE_P = (300, 640); FEM_P = (760, 1235)
def s_code(img, lt, t, ln, fi):
    ambient(img, t, 0.6)
    dtitle(img, "THE LOVE CODE", 140, 540, 460, lt, 0.0, LIME, glw=8, fi=fi)
    mx, my = MALE_P[0] + 30 * math.sin(t * 1.3), MALE_P[1] + 18 * math.sin(t * 2.1)
    lm = lum("M", t); dotfly(img, mx, my, 11, lm, LIME)
    la = last_on("M", t)
    if la is not None: rings(img, mx, my, t - la, LIME, n=2, r0=18, spd=180)
    chip(img, "MALE  . .", mx, my + 95, LIME, lt, 0.1)
    lf = lum("F", t)
    firefly(img, FEM_P[0], FEM_P[1], 150, lf, ang=-20, col=AMBER)
    lb = last_on("F", t)
    if lb is not None: rings(img, FEM_P[0] + 30, FEM_P[1] + 80, t - lb, AMBER, n=2, r0=18, spd=200)
    chip(img, "FEMALE  .", FEM_P[0], FEM_P[1] - 150, AMBER, lt, kw(ln, "female") - 0.05)
    u = seq(lt, kw(ln, "timed") - 0.1, 0.5)
    if u > 0:
        # dotted path male -> female labelled TIMED REPLY
        p0, p1 = np.array((mx, my + 30)), np.array((FEM_P[0] - 40, FEM_P[1] - 200))
        for k in range(int(18 * u)):
            q = p0 + (p1 - p0) * (k / 18); q[0] += 60 * math.sin(math.pi * k / 18)
            cv2.circle(img, (int(q[0] * 4), int(q[1] * 4)), 4 * 4, (CREAM if k % 3 else AMBER), -1, cv2.LINE_AA, 2)
        chip(img, "TIMED REPLY", 560, 860, CREAM, lt, kw(ln, "timed"))
def wave(img, x0, y0, x1, y1, pulses, col, u, lab, lt, at):
    a = seq(lt, at, 0.25)
    if a <= 0: return
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - 0.8 * a) + np.array(INK, np.float32) * 0.8 * a
    cv2.rectangle(img, (x0, y0), (x1, y1), tuple(c_ * 0.6 for c_ in col), 2, cv2.LINE_AA)
    put(img, txt_spr(lab, "M", 30, col, 400), x0 + 20 + txt_spr(lab, "M", 30, col, 400)[4] / 2, y0 + 30, a=a, shadow=0)
    base = y1 - 30; top = y0 + 62; xs = np.linspace(x0 + 20, x1 - 20, 300); xe = x0 + 20 + (x1 - x0 - 40) * u
    ys = np.full_like(xs, base)
    for (pa, pb) in pulses:
        m = (xs >= x0 + 20 + (x1 - x0 - 40) * pa) & (xs <= x0 + 20 + (x1 - x0 - 40) * pb); ys[m] = top
    pts = np.stack([xs, ys], 1); pts = pts[xs <= xe]
    if len(pts) > 1:
        # square edges
        P = [pts[0]]
        for p in pts[1:]:
            if p[1] != P[-1][1]: P.append(np.array((p[0], P[-1][1])))
            P.append(p)
        P = (np.array(P) * 4).astype(np.int32)
        cv2.polylines(img, [P], False, col, 5, cv2.LINE_AA, 2)
        glow(img, pts[-1][0], pts[-1][1], 10, col, 1.0)
def s_crack(img, lt, t, ln, fi):
    ambient(img, t, 0.6)
    dtitle(img, "CODE CRACKED", 140, 540, 460, lt, 0.0, RED, glw=10, fi=fi)
    puls = [(0.42, 0.58)]
    u1 = seq(lt, 0.15, 1.0); u2 = seq(lt, kw(ln, "copies") - 0.2, 0.55)
    wave(img, 110, 560, 970, 720, puls, AMBER, u1, "REAL FEMALE REPLY", lt, 0.1)
    wave(img, 110, 750, 970, 910, puls, RED, u2, "PHOTURIS COPY", lt, kw(ln, "copies") - 0.2)
    if u2 >= 1:
        a = seq(lt, kw(ln, "copies") + 0.38, 0.15); s = 1 + 0.6 * (1 - eout(a))
        put(img, txt_spr("MATCH", "B", 110, LIME, 900, 960, 10), 540, 990, a=a, sc=s)
    a = seq(lt, kw(ln, "Photuris") - 0.15, 0.4)
    firefly(img, BIG[0], BIG[1] + 90 + 120 * (1 - eout(a)), 280, lum("F", t), ang=3 * math.sin(t), a=a, col=AMBER)
    if a > 0: chip(img, "PHOTURIS", BIG[0] + 270, BIG[1] + 10, RED, lt, kw(ln, "Photuris"))
def heart(img, x, y, s, col, a):
    tt = np.linspace(0, 2 * np.pi, 60)
    hx = 16 * np.sin(tt) ** 3; hy = -(13 * np.cos(tt) - 5 * np.cos(2 * tt) - 2 * np.cos(3 * tt) - np.cos(4 * tt))
    P = (np.stack([x + hx * s, y + hy * s], 1) * 4).astype(np.int32)
    cv2.polylines(img, [P], True, tuple(c_ * a for c_ in col), 4, cv2.LINE_AA, 2)
def s_date(img, lt, t, ln, fi):
    ambient(img, t, 0.5)
    te = T_EAT - ln["_s"]
    fx, fy = BIG[0], BIG[1] + 70
    if lt < te:
        dtitle(img, "A DATE?", 150, 540, 460, lt, 0.0, AMBER, glw=8, fi=fi)
        u = ease(seq(lt, 0.05, te - 0.05))
        p0, p1, pc = np.array((150., 520.)), np.array((fx, fy - 120.)), np.array((980., 620.))
        q = (1 - u) ** 2 * p0 + 2 * u * (1 - u) * pc + u * u * p1
        for k in range(14):
            v = u * k / 14; qq = (1 - v) ** 2 * p0 + 2 * v * (1 - v) * pc + v * v * p1
            cv2.circle(img, (int(qq[0] * 4), int(qq[1] * 4)), 12, (110, 140, 90), -1, cv2.LINE_AA, 2)
        lv = 0.5 + 0.5 * max(0, math.sin(lt * 9)) ** 4
        dotfly(img, q[0], q[1], 11, lv, LIME)
        heart(img, q[0] + 40, q[1] - 46, 1.6 + 0.2 * math.sin(lt * 8), LIME, 0.9)
        firefly(img, fx, fy, 280, lum("F", t) * 0.6 + 0.4, ang=2 * math.sin(t), col=AMBER)
    else:
        e = lt - te
        firefly(img, fx, fy, 280, max(0.3, 1 - e), ang=2 * math.sin(t), col=AMBER)
        if e < 0.25:
            img *= 1 + 0.6 * (1 - e / 0.25)
            img[..., 0] += 70 * (1 - e / 0.25)
        rings(img, fx, fy - 120, e, RED, n=3, r0=40, spd=500)
        dtitle(img, "SHE EATS HIM", 150, 540, 460, lt, te, RED, dur=0.2, glw=14, fi=fi)
        chip(img, "SIGNAL LOST", 540, 640, RED, lt, te + 0.2, size=44)
def hexa(img, x, y, r, col, a, rot=0.0):
    P = np.array([[x + r * math.cos(rot + k * math.pi / 3), y + r * math.sin(rot + k * math.pi / 3)] for k in range(6)])
    cv2.polylines(img, [(P * 4).astype(np.int32)], True, tuple(c_ * a for c_ in col), 4, cv2.LINE_AA, 2)
def s_steal(img, lt, t, ln, fi):
    ambient(img, t, 0.6)
    dtitle(img, "STOLEN DEFENSES", 140, 540, 460, lt, 0.0, LIME, glw=8, fi=fi)
    fx, fy = BIG[0], BIG[1] - 40
    firefly(img, fx, fy, 300, lum("F", t), ang=2 * math.sin(t), col=AMBER)
    chip(img, "DEFENSE CHEMICALS", 540, 600, LIME, lt, kw(ln, "defensive") - 0.05)
    for k in range(7):
        st = kw(ln, "steals") + k * 0.12; u = seq(lt, st, 1.1)
        if u <= 0 or u >= 1: continue
        ang = k * 0.9 + 0.5; R = 480 * (1 - eout(u)) + 20
        x = fx + R * math.cos(ang + u * 2); y = fy + R * math.sin(ang + u * 2) * 0.8
        hexa(img, x, y, 22, LIME, 1 - u * 0.5, rot=u * 3)
        glow(img, x, y, 10, LIME, 0.4)
    a = seq(lt, kw(ln, "predators") - 0.2, 0.3)
    if a > 0:
        R = 250 + 8 * math.sin(lt * 6)
        for k in range(12):
            ang = k * math.pi / 6 + lt * 0.4
            hexa(img, fx + R * math.cos(ang), fy + R * math.sin(ang), 36, LIME, a * 0.8, rot=ang)
        for k in range(6):
            ang = k * math.pi / 3 + 0.5
            r0, r1 = R + 70, R + 70 + 70 * eout(seq(lt, kw(ln, "avoid") - 0.1, 0.3))
            p0 = (int((fx + r0 * math.cos(ang)) * 4), int((fy + r0 * math.sin(ang)) * 4))
            p1 = (int((fx + r1 * math.cos(ang)) * 4), int((fy + r1 * math.sin(ang)) * 4))
            if r1 > r0 + 5: cv2.arrowedLine(img, p0, p1, RED, 6 * 4 // 4, cv2.LINE_AA, 2, 0.35)
        chip(img, "PREDATORS: AVOID", 540, 735, RED, lt, kw(ln, "avoid") - 0.05, size=40)
MORSE = {"A": ".-", "E": ".", "F": "..-.", "K": "-.-", "L": ".-..", "M": "--", "T": "-", "R": ".-.", "U": "..-"}
def morse_row(img, word, cx, cy, u, col, unit=16):
    seqs = [MORSE[c_] for c_ in word]
    lens = []
    for s in seqs: lens.append(sum(unit * (3 if ch == "-" else 1) for ch in s) + unit * (len(s) - 1))
    tot = sum(lens) + unit * 3 * (len(seqs) - 1); x = cx - tot / 2
    n = sum(len(s) for s in seqs); i = 0
    for s, L in zip(seqs, lens):
        for ch in s:
            w_ = unit * (3 if ch == "-" else 1); on = i < u * n
            cc = col if on else (50, 60, 56)
            cv2.rectangle(img, (int(x * 4), int((cy - unit / 2) * 4)), (int((x + w_) * 4), int((cy + unit / 2) * 4)), cc, -1, cv2.LINE_AA, 2)
            if on: glow(img, x + w_ / 2, cy, unit * 0.7, col, 0.35)
            x += w_ + unit; i += 1
        x += unit * 2
def s_name(img, lt, t, ln, fi):
    ambient(img, t, 0.7)
    dtitle(img, "SCIENTISTS CALL HER", 76, 540, 450, lt, 0.0, CREAM, fi=fi, kind="M")
    at = kw(ln, "femme") - 0.15
    u1 = seq(lt, at, 0.5); u2 = seq(lt, at + 0.35, 0.6)
    morse_row(img, "FEMME", 540, 580, u1, RED, 14)
    dtitle(img, "FEMME", 200, 540, 700, lt, at + 0.1, RED, glw=16, dur=0.45, fi=fi)
    morse_row(img, "FATALE", 540, 840, u2, RED, 14)
    dtitle(img, "FATALE", 200, 540, 960, lt, at + 0.45, RED, glw=16, dur=0.45, fi=fi)
    firefly(img, BIG[0], BIG[1] + 110, 230, lum("F", t), ang=2 * math.sin(t), col=AMBER)
def s_end(img, lt, t, ln, fi):
    ambient(img, t)
    dtitle(img, "SOUNDS FAKE?", 140, 540, 470, lt, 0.0, CREAM, fi=fi)
    t_it = wt(ln, 2) - 0.05; u = ease(seq(lt, t_it, 0.35))
    tx0, tx1, ty, th = 200, 880, 720, 150
    reg = img[ty - th // 2:ty + th // 2, tx0:tx1]; reg *= 0.2; reg += np.array(INK, np.float32) * 0.6
    kx = tx0 + th / 2 + (tx1 - tx0 - th) * u
    fillc = np.array(LIME, np.float32) * 0.35
    xs = int(kx - tx0)
    if xs > 0: img[ty - th // 2 + 10:ty + th // 2 - 10, tx0 + 10:tx0 + max(10, xs)] = img[ty - th // 2 + 10:ty + th // 2 - 10, tx0 + 10:tx0 + max(10, xs)] * 0.5 + fillc
    cv2.rectangle(img, (tx0, ty - th // 2), (tx1, ty + th // 2), LIME, 3, cv2.LINE_AA)
    for (px, py, sx, sy) in ((tx0, ty - th // 2, 1, 1), (tx1, ty - th // 2, -1, 1), (tx0, ty + th // 2, 1, -1), (tx1, ty + th // 2, -1, -1)):
        cv2.line(img, (px, py), (px + sx * 26, py), CREAM, 5); cv2.line(img, (px, py), (px, py + sy * 26), CREAM, 5)
    put(img, txt_spr("FAKE", "B", 80, RED, 900), 290, 595, a=1 - 0.65 * u)
    put(img, txt_spr("TRUE", "B", 80, LIME, 900, 960, 8), 790, 595, a=0.35 + 0.65 * u)
    morse_row(img, "FAKE", 300, 840, 1 - u * 0.7, RED, 11)
    morse_row(img, "TRUE", 780, 840, min(1, u * 1.2), LIME, 11)
    kc = tuple(RED[i] * (1 - u) + LIME[i] * u for i in range(3))
    glow(img, kx, ty, 58, kc, 0.6 + 0.5 * u)
    cv2.circle(img, (int(kx * 4), int(ty * 4)), 52 * 4, tuple(c_ * 0.9 for c_ in kc), -1, cv2.LINE_AA, 2)
    cv2.circle(img, (int(kx * 4), int(ty * 4)), 26 * 4, (255, 255, 230), -1, cv2.LINE_AA, 2)
    if u >= 1: rings(img, kx, ty, lt - t_it - 0.35, LIME, n=3, r0=60, spd=300)
    dtitle(img, "IT'S TRUE.", 150, 540, 1000, lt, t_it + 0.15, LIME, glw=12, dur=0.3, fi=fi)
    dtitle(img, "FOLLOW FOR MORE", 70, 540, 1110, lt, wt(ln, 4) - 0.1, CREAM, dur=0.3, fi=fi, kind="M")
SCN = {"hook": s_hook, "tease": s_tease, "code": s_code, "crack": s_crack, "date": s_date, "steal": s_steal, "name": s_name, "end": s_end}

# ---------------- music ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(103)
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def pluck(at, m_, g=0.04, dur=1.4):
    x = np.arange(int(dur * SR)) / SR; f = mf(m_)
    s = (np.sin(2 * np.pi * f * x) + 0.4 * np.sin(4 * np.pi * f * x) * np.exp(-x * 4) + 0.15 * np.sin(6 * np.pi * f * x) * np.exp(-x * 7)) * np.exp(-x * 3.2)
    place(music, at, (s * np.minimum(1, x * 300)).astype(np.float32), g)
def pad(at, ms, dur, g=0.02):
    x = np.arange(int(dur * SR)) / SR
    s = sum(np.sin(2 * np.pi * mf(m_) * x) + 0.6 * np.sin(2 * np.pi * mf(m_) * 1.004 * x) + 0.25 * np.sin(4 * np.pi * mf(m_) * x) for m_ in ms)
    env = np.minimum(1, x / 0.8) * np.minimum(1, (dur - x) / 0.8)
    place(music, at, (s * env).astype(np.float32), g)
def blip(at, f, g=0.05, d=0.12):
    x = np.arange(int(d * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * f * x) * np.exp(-x * 18) * np.minimum(1, x * 600)).astype(np.float32), g)
def chirp(at, g=0.012):
    for k in range(3):
        x = np.arange(int(0.025 * SR)) / SR
        place(music, at + k * 0.045, (np.sin(2 * np.pi * 4600 * x) * np.sin(np.pi * x / 0.025)).astype(np.float32), g)
def thump(at, g=0.1):
    x = np.arange(int(0.3 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (46 + 40 * np.exp(-x * 25)) * x) * np.exp(-x * 11)).astype(np.float32), g)
BPM = 84; Q = 60 / BPM
CH = [[50, 57, 62, 65], [46, 53, 58, 62], [48, 55, 60, 64], [45, 52, 57, 61]]   # Dm Bb C A
AR = [[62, 65, 69, 74], [58, 62, 65, 70], [60, 64, 67, 72], [57, 61, 64, 69]]
b = 0
while b * Q * 4 < total:
    c_ = b % 4; pad(b * Q * 4, CH[c_], Q * 4 + 0.8, 0.010)
    for j in range(8):
        tj = b * Q * 4 + j * Q / 2
        if tj < total - 0.3: pluck(tj, AR[c_][(j * 5) % 4] + (12 if j in (3, 7) else 0), 0.022 if j % 2 == 0 else 0.015)
    b += 1
tt = 0.3
while tt < total - 0.5:
    chirp(tt, 0.010 + 0.006 * rngm.random()); tt += rngm.uniform(0.35, 0.9)
for r, a, d in EV:
    blip(a, 1320 if r == "M" else 990, 0.05 if r == "M" else 0.06, 0.1 + d * 0.5)
hook_hit(music, 0.32)
dt = SC["date"]; tt = dt["_s"]
while tt < T_EAT - 0.1: thump(tt, 0.09); thump(tt + 0.22, 0.05); tt += 0.62
x = np.arange(int(0.4 * SR)) / SR
place(music, T_EAT, (rngm.normal(0, 1, len(x)) * np.exp(-x * 40) * 0.6 + np.sin(2 * np.pi * (60 + 120 * np.exp(-x * 30)) * x) * np.exp(-x * 7)).astype(np.float32), 0.3)
for i, ln in enumerate(LINES):
    if i > 0: whoosh(music, ln["_s"], 0.08, 0.3); blip(ln["_s"], 2200, 0.03, 0.06)
nm = SC["name"]; at = nm["_s"] + kw(nm, "femme") - 0.15
for k in range(10): blip(at + k * 0.09, 880 if k % 3 else 660, 0.04, 0.07)
en = SC["end"]; c0 = en["_s"] + wt(en, 2)
for j, m_ in enumerate((62, 66, 69, 74, 78)): pluck(c0 + j * 0.06, m_, 0.05)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
_CW = {}
def cap_word(wd, size):
    k = (wd, size)
    if k not in _CW:
        f = font("B", size, 800); tw = f.getlength(wd); pad = 12
        im = Image.new("L", (int(tw + 2 * pad), int(size * 1.4 + 2 * pad)), 0)
        ImageDraw.Draw(im).text((pad, pad + size * 0.7), wd, font=f, fill=255, anchor="lm")
        _CW[k] = (np.asarray(im).astype(np.float32) / 255, int(tw), pad)
    return _CW[k]
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 88
    def width(sz): return sum(cap_word(w_, sz)[1] for w_ in ws) + 24 * (len(ws) - 1)
    while width(size) > 880 and size > 50: size -= 4
    tw = width(size)
    x0, x1 = int((W - tw) / 2 - 40), int((W + tw) / 2 + 40); y0, y1 = int(CAP_Y - size * 0.78), int(CAP_Y + size * 0.78)
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * 0.18 + np.array(INK, np.float32) * 0.7
    cv2.rectangle(img, (x0, y0), (x1, y1), (90, 130, 50), 2, cv2.LINE_AA)
    x = (W - tw) / 2
    for i, w_ in zip(g, ws):
        m, tw_, pad = cap_word(w_, size); act = words[i][1] <= t < words[i][2]
        h, w = m.shape; xx0, yy0 = int(x - pad), int(CAP_Y - h / 2)
        col = np.array(LIME if act else CREAM, np.float32)
        img[yy0:yy0 + h, xx0:xx0 + w] = img[yy0:yy0 + h, xx0:xx0 + w] * (1 - m[..., None]) + col * m[..., None]
        x += tw_ + 24

# ---------------- frame ----------------
TR = 0.24
def scene_img(ln, lt, t, base, fi):
    img = base.copy(); SCN[ln["scene"]["type"]](img, lt, t, ln, fi); return img
def frame_img(t, fi):
    base = stage(t)
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    img = scene_img(ln, lt, t, base, fi)
    if i > 0 and lt < TR:
        prev = LINES[i - 1]; old = scene_img(prev, prev["_se"] - prev["_s"] + lt, t, base, fi)
        u = ease(lt / TR); img = old * (1 - u) + img * u
        k = math.sin(math.pi * u); r = np.random.default_rng(fi)
        for _ in range(6):
            y0 = int(r.uniform(380, 1500)); hh = int(r.uniform(12, 60)); sh = int(r.uniform(-60, 60) * k)
            img[y0:y0 + hh] = np.roll(img[y0:y0 + hh], sh, axis=1)
        ys = int(380 + 1120 * u); img[ys:ys + 3] = img[ys:ys + 3] * 0.3 + np.array(LIME, np.float32) * 0.7
    panel(img, t, ln, fi)
    caption(img, t)
    img = img * VIG + GRAIN
    # progress bar
    x1 = int(60 + 960 * min(1.0, t / total))
    img[1884:1890, 60:1020] = img[1884:1890, 60:1020] * 0.5 + 30
    if x1 > 60:
        img[1884:1890, 60:x1] = np.array(LIME, np.float32) * 0.85
        glow(img, x1, 1887, 6, LIME, 0.9)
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
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]) + f"; eat@{T_EAT:.1f}")
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=26); print(f"done {total:.1f}s")
