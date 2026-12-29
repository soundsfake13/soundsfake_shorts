"""Day 110 — PHOTOPHORE-DOTS style (some sharks glow in the dark: kitefin + lanternsharks, counter-illumination).
Everything that matters is made of LIVING LIGHT POINTS on abyss black, like the photophores on a shark's belly —
unlike day 3's translucent jellyfish glow and day 63's sonar scope:
- pitch-black water with a faint blue down-welling haze at the top and slow marine snow with parallax;
- PHOTOPHORE TYPE: every headline is a hex grid of soft glowing dots sampled from Lexend ExtraBold letters; dots
  ignite in a ragged sweep and keep twinkling on their own phases, with a dark halo so they read over anything;
- procedural side-view kitefin silhouette (blunt snout, two small spineless dorsal fins, no anal fin, heterocercal
  tail) as a near-black body with a cold rim of light on its back, a tapetum eye glint, and blue-green photophore
  dots packed on the belly and dorsal fin that ignite tail-to-head; the tail beats through a per-column remap;
- the payoff is seen FROM BELOW: bright light falling from above with slow god-rays, the ventral silhouette is a
  dark shadow, then its photophores ignite and the body takes on the colour of the light behind it — it vanishes;
- DM Mono field labels that type on with a glowing bullet; dotted ruler, glowing gold vertebrae on "backbone";
- cuts: DIVE (old scene rises and fades into the dark, the next rises from below);
- captions: Lexend ExtraBold white on a dark glass pill, active word dark on a photophore-green chip;
  progress: a row of dots lighting up along the bottom;
- ending: a capsule switch outlined in dots whose knob is a glowing photophore; FAKE dims, TRUE ignites.
Music: original D-minor abyss bed (sub drone, slow pad, celesta motes with echo, soft heartbeat pulse),
ignition shimmers, a low swell for the shadow, a bright shimmer when it vanishes.
Usage: python3 engine/styles/day110_photophore.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

PHOT = (90, 255, 210); PHOT_B = (80, 190, 255); ICE = (205, 236, 255); GOLD = (255, 210, 120); WHITE = (240, 248, 255)
DIMT = (150, 196, 222); BACK = (17, 30, 48); BELLY = (5, 8, 14); RIMC = (90, 160, 220); RED = (255, 110, 120)
CAP_Y = 1620

_FC = {}
def lexend(s, wt=800):
    k = ("lx", int(s), wt)
    if k not in _FC:
        f = ImageFont.truetype(os.path.join(FONTS, "Lexend[wght].ttf"), int(s)); f.set_variation_by_axes([wt]); _FC[k] = f
    return _FC[k]
def mono(s):
    k = ("dm", int(s))
    if k not in _FC: _FC[k] = ImageFont.truetype(os.path.join(FONTS, "DMMono-Medium.ttf"), int(s))
    return _FC[k]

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
def mix(c, d, u): return tuple(c[i] + (d[i] - c[i]) * u for i in range(3))

# ---------------- region helpers ----------------
def region(cx, cy, h, w):
    x0 = int(round(cx - w / 2)); y0 = int(round(cy - h / 2))
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return None
    return (slice(Y0, Y1), slice(X0, X1)), (slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0))
def aa_line(img, pts, col, w, a=1.0):
    P = np.asarray(pts, np.float32); x0 = int(max(0, P[:, 0].min() - w - 2)); y0 = int(max(0, P[:, 1].min() - w - 2))
    x1 = int(min(W, P[:, 0].max() + w + 3)); y1 = int(min(H, P[:, 1].max() + w + 3))
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.polylines(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], False, 255, max(1, int(round(w))), cv2.LINE_AA, 2)
    mm = (m.astype(np.float32) / 255 * a)[..., None]; reg = img[y0:y1, x0:x1]
    reg[:] = reg * (1 - mm) + np.array(col, np.float32) * mm
def glow_dot(Lyr, x, y, r, col, a=1.0):
    """soft gaussian light point added to the light layer."""
    if a <= 0.01: return
    k = _gk(r); R = k.shape[0] // 2
    sl = region(int(x), int(y), 2 * R + 1, 2 * R + 1)
    if sl is None: return
    (a_, b_) = sl; Lyr[a_] += k[b_][..., None] * np.array(col, np.float32) * a
_GK = {}
def _gk(r):
    key = round(r * 4) / 4
    if key not in _GK:
        R = int(key * 3 + 2); yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
        _GK[key] = np.exp(-(xx ** 2 + yy ** 2) / (2 * (key * 0.7) ** 2)).astype(np.float32)
    return _GK[key]

# ---------------- water ----------------
_yy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
_xx = np.linspace(-1, 1, W, dtype=np.float32)[None, :]
haze = np.exp(-((_yy / 0.42) ** 2)) * (1 - 0.35 * _xx ** 2)
BG = (np.array([1, 3, 8], np.float32) + haze[..., None] * np.array([10, 30, 52], np.float32)).astype(np.float32)
BG += (np.random.default_rng(1).normal(0, 0.9, (H, W, 1))).astype(np.float32)   # dither against banding
# looking UP into the light (payoff)
_d = np.sqrt(((np.arange(W)[None, :] - 540) / 1.0) ** 2 + ((np.arange(H)[:, None] + 380) * 1.0) ** 2).astype(np.float32)
_up = np.exp(-_d / 820.0)
BGUP = (np.array([2, 6, 14], np.float32) + (_up ** 1.15)[..., None] * np.array([70, 170, 215], np.float32)).astype(np.float32)
_ang = np.arctan2(np.arange(H)[:, None] + 380.0, np.arange(W)[None, :] - 540.0).astype(np.float32)
_ang_q = cv2.resize(_ang, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
_up_q = cv2.resize(_up, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
def god_rays(t, amt):
    r = (0.5 + 0.5 * np.sin(_ang_q * 37 + t * 0.5)) * (0.5 + 0.5 * np.sin(_ang_q * 15 - t * 0.33 + 1.0))
    r = cv2.resize((r ** 2 * _up_q).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    return r[..., None] * np.array([40, 95, 120], np.float32) * amt

rng0 = np.random.default_rng(110)
NS = 230
SN_X = rng0.uniform(0, W, NS); SN_Y = rng0.uniform(0, H, NS); SN_Z = rng0.uniform(0.25, 1.0, NS)
SN_P = rng0.uniform(0, 6.28, NS)
def snow(img, t, bright=1.0):
    for i in range(NS):
        z = SN_Z[i]
        x = (SN_X[i] - t * 14 * z + 18 * math.sin(t * 0.4 + SN_P[i])) % W
        y = (SN_Y[i] + t * 22 * z) % H
        r = 0.6 + 1.6 * z
        k = _gk(r); R = k.shape[0] // 2
        sl = region(int(x), int(y), 2 * R + 1, 2 * R + 1)
        if sl is None: continue
        a_, b_ = sl
        img[a_] += k[b_][..., None] * (np.array([70, 100, 120], np.float32) * (0.25 + 0.6 * z) * bright)

def bloom(img, Lyr, k=1.0):
    s = cv2.resize(Lyr, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    b = cv2.GaussianBlur(s, (0, 0), 2.5) * 0.9 + cv2.GaussianBlur(s, (0, 0), 10) * 1.3
    img += Lyr + cv2.resize(b, (W, H), interpolation=cv2.INTER_LINEAR) * k

# ---------------- photophore type ----------------
_DT = {}
def dot_title(txt, size, maxw=1000):
    key = (txt, size, maxw)
    if key in _DT: return _DT[key]
    s = size
    while lexend(s).getlength(txt) > maxw and s > 40: s -= 2
    f = lexend(s); tw = int(f.getlength(txt)); pad = int(s * 0.45); w, h = tw + 2 * pad, int(s * 1.35) + 2 * pad
    im = Image.new("L", (w * 2, h * 2), 0)
    ImageDraw.Draw(im).text((w, h), txt, font=lexend(s * 2), fill=255, anchor="mm")
    m = np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32) / 255
    p = max(5.0, s * 0.058); r = p * 0.47
    rng = np.random.default_rng(abs(hash(txt)) % 10000)
    core = np.zeros((h * 4, w * 4), np.uint8); ign = np.zeros((h, w), np.float32); ph = np.zeros((h, w), np.float32)
    j = 0; y = pad * 0.3
    ignim = np.zeros((h * 4, w * 4), np.uint8); phim = np.zeros((h * 4, w * 4), np.uint8)
    while y < h:
        x = (j % 2) * p / 2
        while x < w:
            xi, yi = int(x), int(y)
            if m[min(yi, h - 1), min(xi, w - 1)] > 0.45:
                c = (int(x * 16), int(y * 16)); rr = int(r * 16)
                cv2.circle(core, c, rr, 255, -1, cv2.LINE_AA, 2)
                gv = int(np.clip(0.62 * x / w + 0.38 * rng.random(), 0, 1) * 250) + 1
                cv2.circle(ignim, c, rr + 6, gv, -1, cv2.LINE_8, 2)
                cv2.circle(phim, c, rr + 6, int(rng.random() * 254) + 1, -1, cv2.LINE_8, 2)
            x += p
        y += p * 0.866; j += 1
    core = cv2.resize(core, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    core = cv2.GaussianBlur(core, (0, 0), 0.6)
    ign = cv2.resize(ignim, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 255
    ph = cv2.resize(phim, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 255 * 6.283
    halo = np.clip(cv2.GaussianBlur(m, (0, 0), s * 0.16) * 1.8, 0, 1)
    _DT[key] = dict(core=core, ign=ign, ph=ph, fill=m, halo=halo, h=h, w=w)
    return _DT[key]
def put_dots(img, Lyr, spr, cx, cy, p, t, col, a=1.0, dim=1.0):
    sl = region(cx, cy, spr["h"], spr["w"])
    if sl is None or a <= 0.01: return
    A, B = sl
    on = np.clip((p * 1.3 - spr["ign"][B]) / 0.18, 0, 1)
    tw = 0.8 + 0.2 * np.sin(t * 3.1 + spr["ph"][B])
    v = spr["core"][B] * on * tw * (a * dim)
    img[A] *= (1 - spr["halo"][B] * 0.62 * a * min(1.0, p * 2.5))[..., None]
    img[A] += (spr["fill"][B] * min(1.0, p * 1.3) * 0.13 * a * dim)[..., None] * np.array(col, np.float32)
    Lyr[A] += v[..., None] * np.array(col, np.float32)
    img[A] += (v ** 3)[..., None] * 120
def title(img, Lyr, txt, size, cy, lt, at, col=ICE, dur=0.45, cx=540, t=0.0, a=1.0, dim=1.0, maxw=1000):
    if at > -1 and lt < at: return
    p = 1.0 if at <= -1 else seq(lt, at, dur)
    put_dots(img, Lyr, dot_title(txt, size, maxw), cx, cy, p, t, col, a, dim)

# ---------------- mono labels ----------------
_ML = {}
def mono_spr(txt, size, col, bullet):
    key = (txt, size, col, bullet)
    if key in _ML: return _ML[key]
    f = mono(size); tw = int(f.getlength(txt)); bx = int(size * 1.0) if bullet else 0
    w, h = tw + bx + 24, int(size * 1.7); S = 2
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.text(((12 + bx) * S, h / 2 * S), txt, font=mono(size * S), fill=tuple(int(c) for c in col) + (255,), anchor="lm")
    a = np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32)
    _ML[key] = (a[..., :3], a[..., 3] / 255, bx, tw)
    return _ML[key]
def label(img, Lyr, txt, x, y, lt, at, col=DIMT, bullet=PHOT, size=36, center=True, t=0.0, a=1.0):
    if lt < at: return
    rgb, al, bx, tw = mono_spr(txt, size, col, bullet)
    u = seq(lt, at, 0.03 * len(txt) + 0.1)
    h, w = al.shape; cut = int(12 + bx + tw * u) + 2
    cx = x if center else x + w / 2
    sl = region(cx, y, h, w)
    if sl is None: return
    A, B = sl
    al2 = al.copy(); al2[:, min(cut, w):] = 0
    mm = (al2[B] * a)[..., None]
    img[A] = img[A] * (1 - mm * 0.0) * (1 - mm) + rgb[B] * mm
    if bullet:
        bx0 = cx - w / 2 + 12 + bx * 0.38
        glow_dot(Lyr, bx0, y, size * 0.16, bullet, a * (0.8 + 0.2 * math.sin(t * 4)))
        glow_dot(Lyr, bx0, y, size * 0.4, bullet, 0.25 * a)

# ---------------- the shark ----------------
_SIDE0 = [(0.5, 0.025), (0.49, -0.01), (0.46, -0.045), (0.40, -0.07), (0.30, -0.088), (0.18, -0.098), (0.08, -0.098),
          (0.04, -0.1), (0.0, -0.135), (-0.035, -0.158), (-0.05, -0.16), (-0.045, -0.13), (-0.05, -0.093), (-0.12, -0.078),
          (-0.16, -0.07), (-0.2, -0.1), (-0.235, -0.125), (-0.25, -0.126), (-0.245, -0.1), (-0.255, -0.062),
          (-0.31, -0.042), (-0.35, -0.04), (-0.40, -0.06), (-0.46, -0.088), (-0.51, -0.11), (-0.525, -0.105),
          (-0.505, -0.07), (-0.49, -0.035), (-0.5, -0.01), (-0.48, 0.005), (-0.45, 0.03), (-0.425, 0.06), (-0.41, 0.058),
          (-0.39, 0.03), (-0.36, 0.022), (-0.3, 0.03), (-0.22, 0.05), (-0.17, 0.06), (-0.2, 0.085), (-0.21, 0.095),
          (-0.17, 0.088), (-0.12, 0.075), (-0.02, 0.088), (0.08, 0.092), (0.13, 0.095), (0.07, 0.15), (0.04, 0.17),
          (0.055, 0.175), (0.12, 0.14), (0.18, 0.098), (0.28, 0.092), (0.38, 0.078), (0.45, 0.062), (0.49, 0.045)]
def chaikin(P, it=2):
    P = np.asarray(P, np.float32)
    for _ in range(it):
        Q = np.roll(P, -1, 0); P = np.stack([0.75 * P + 0.25 * Q, 0.25 * P + 0.75 * Q], 1).reshape(-1, 2)
    return P
SIDE = chaikin(_SIDE0)
_half = [(0.5, 0.0), (0.485, 0.03), (0.44, 0.06), (0.36, 0.085), (0.24, 0.098), (0.2, 0.098), (0.055, 0.275),
         (0.03, 0.285), (0.035, 0.255), (0.08, 0.1), (0.0, 0.092), (-0.1, 0.075), (-0.12, 0.072), (-0.205, 0.125),
         (-0.215, 0.115), (-0.195, 0.06), (-0.26, 0.045), (-0.33, 0.026), (-0.42, 0.016), (-0.525, 0.012)]
VENTRAL = chaikin(_half + [(x, -y) for (x, y) in reversed(_half)])
_SH = {}
def shark_spr(L, view="side", ys=1.0, seed=1):
    key = (int(L), view, ys, seed)
    if key in _SH: return _SH[key]
    P = np.array(SIDE if view == "side" else VENTRAL, np.float32); P[:, 1] *= ys
    pad = 24; x0, x1 = -0.53, 0.52; y0, y1 = P[:, 1].min() - 0.01, P[:, 1].max() + 0.01
    w = int((x1 - x0) * L) + 2 * pad; h = int((y1 - y0) * L) + 2 * pad
    def to_px(Q): return np.stack([(Q[:, 0] - x0) * L + pad, (Q[:, 1] - y0) * L + pad], 1)
    m = np.zeros((h * 2, w * 2), np.uint8)
    cv2.fillPoly(m, [np.round(to_px(P) * 2 * 8).astype(np.int32)], 255, cv2.LINE_AA, 3)
    al = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    sh = np.zeros_like(al); sh[5:] = al[:-5]
    rim = cv2.GaussianBlur(np.clip(al - sh, 0, 1), (0, 0), 1.4)
    # vertical position map (0 top .. 1 bottom of body at that column)
    filled = al > 0.5; anyc = filled.any(0)
    top = np.where(anyc, filled.argmax(0), 0); bot = np.where(anyc, h - 1 - filled[::-1].argmax(0), 1)
    vv = np.clip((np.arange(h)[:, None] - top[None, :]) / np.maximum(1, bot - top)[None, :], 0, 1).astype(np.float32)
    if view == "ventral": vv = np.full_like(vv, 0.85)
    rng = np.random.default_rng(seed + int(L))
    pp = max(4.2, L * 0.0092)
    phot = np.zeros((h * 4, w * 4), np.uint8); ign = np.zeros((h, w), np.float32); ph = np.zeros((h, w), np.float32)
    ignim = np.zeros((h, w), np.uint8); phim = np.zeros((h, w), np.uint8)
    pts = []
    ycs = np.arange(pad, h - pad, pp * 0.87)
    for j, yc in enumerate(ycs):
        for xc in np.arange(pad + (j % 2) * pp / 2, w - pad, pp):
            x = xc + rng.normal(0, pp * 0.12); y = yc + rng.normal(0, pp * 0.12)
            xi, yi = int(x), int(y)
            if not (0 <= xi < w and 0 <= yi < h) or al[yi, xi] < 0.95: continue
            nx = (x - pad) / L + x0; ny = (y - pad) / L + y0
            if view == "side":
                v = vv[yi, xi]; dorsal = ny < -0.104 * ys and (-0.06 < nx < 0.04 or -0.26 < nx < -0.17)
                pr = np.clip((v - 0.48) / 0.3, 0, 1) if not dorsal else 0.75
                if nx > 0.4: pr *= 0.35
                if rng.random() > pr: continue
                inten = 0.5 + 0.5 * pr * rng.random()
            else:
                if rng.random() > 0.82: continue
                inten = 0.55 + 0.45 * rng.random()
            pts.append((x, y, inten, nx))
    for (x, y, inten, nx) in pts:
        c = (int(x * 16), int(y * 16)); rr = int(pp * 0.3 * 16)
        cv2.circle(phot, c, rr, int(255 * inten), -1, cv2.LINE_AA, 2)
        gi = np.clip(0.55 * (0.5 - nx) / 1.05 + 0.45 * rng.random(), 0, 1)
        cv2.circle(ignim, (int(x), int(y)), int(pp * 0.5) + 1, int(gi * 250) + 1, -1)
        cv2.circle(phim, (int(x), int(y)), int(pp * 0.5) + 1, int(rng.random() * 254) + 1, -1)
    phot = cv2.GaussianBlur(cv2.resize(phot, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, (0, 0), 0.5)
    ign = ignim.astype(np.float32) / 255; ph = phim.astype(np.float32) / 255 * 6.283
    C = np.dstack([al, rim, vv, phot, ign, ph]).astype(np.float32)
    eye = to_px(np.array([[0.405, -0.022 * ys]], np.float32))[0] if view == "side" else None
    xs = np.arange(w, dtype=np.float32); tail = np.clip(((x1 - (xs - pad) / L) - 0.32) / 0.75, 0, 1) ** 1.6   # 0 at head .. 1 at tail
    _SH[key] = dict(C=C, h=h, w=w, eye=eye, tail=tail, L=L, pad=pad, x0=x0, y0=y0)
    return _SH[key]
_GRID = {}
def shark(img, Lyr, spr, cx, cy, t, glow=1.0, body=1.0, rim=1.0, wave=1.0, erase=0.0, bgref=None, flip=False, a=1.0,
          eye=1.0, pcol=PHOT):
    h, w = spr["h"], spr["w"]
    if (h, w) not in _GRID:
        _GRID[(h, w)] = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    X, Y = _GRID[(h, w)]
    A_ = spr["L"] * 0.028 * wave
    off = (A_ * np.sin(t * 5.2 - spr["tail"] * 5.0) * spr["tail"]).astype(np.float32)
    C = cv2.remap(spr["C"], X, Y - off[None, :], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if flip: C = C[:, ::-1]
    sl = region(cx, cy, h, w)
    if sl is None: return
    A, B = sl; C = C[B]
    al = C[..., 0] * a; v = C[..., 2][..., None]
    col = np.array(BACK, np.float32) * (1 - v) + np.array(BELLY, np.float32) * v
    if erase > 0 and bgref is not None:
        col = col * (1 - erase) + bgref[A] * (0.93 * erase)
    reg = img[A]
    reg[:] = reg * (1 - (al * body)[..., None]) + col * (al * body)[..., None]
    reg += (C[..., 1] * al * rim)[..., None] * np.array(RIMC, np.float32) * 0.55
    on = np.clip((glow * 1.3 - C[..., 4]) / 0.22, 0, 1) * (C[..., 4] > 0)
    e = C[..., 3] * on * (0.78 + 0.22 * np.sin(t * 2.3 + C[..., 5])) * a
    if erase > 0 and bgref is not None:
        Lyr[A] += e[..., None] * (bgref[A] * (0.5 - 0.3 * erase) + np.array(pcol, np.float32) * (0.25 - 0.15 * erase))
    else:
        Lyr[A] += e[..., None] * np.array(pcol, np.float32)
    if spr["eye"] is not None and eye > 0:
        ex, ey = spr["eye"]
        if flip: ex = w - ex
        gx = cx - w / 2 + ex; gy = cy - h / 2 + ey
        glow_dot(Lyr, gx, gy, spr["L"] * 0.006, (120, 255, 200), 0.9 * eye * a)
        glow_dot(Lyr, gx, gy, spr["L"] * 0.016, (60, 200, 170), 0.25 * eye * a)

# ---------------- scenes ----------------
def s_hook(img, Lyr, lt, t, ln):
    img[:] = BG; snow(img, t)
    spr = shark_spr(1000)
    shark(img, Lyr, spr, 560 + 10 * math.sin(t * 0.7), 1090 + 14 * math.sin(t * 1.1), t, glow=1.0)
    title(img, Lyr, "SOME SHARKS", 128, 330, lt, -9, ICE, t=t)
    title(img, Lyr, "GLOW IN THE DARK", 118, 480, lt, -9, PHOT, t=t)
    label(img, Lyr, "REAL ANIMALS · NOT A CARTOON TRICK", 540, 1400, lt, 0.5, t=t, size=32)
def s_tease(img, Lyr, lt, t, ln):
    img[:] = BG * 0.75; snow(img, t, 0.8)
    spr = shark_spr(860)
    x = -380 + lt * 300; tw_ = kw(ln, "weirdest")
    shark(img, Lyr, spr, x, 1080, t, glow=1.0, body=1.0, rim=seq(lt, tw_ - 0.2, 0.6), eye=1.0)
    title(img, Lyr, "WHY THEY GLOW", 120, 330, lt, 0.0, ICE, t=t)
    title(img, Lyr, "IS THE WEIRD PART", 104, 470, lt, kw(ln, "is") - 0.1, PHOT, t=t)
    label(img, Lyr, "WAIT FOR THE LAST PART", 540, 1390, lt, tw_, bullet=GOLD, t=t, size=34)
def s_found(img, Lyr, lt, t, ln):
    img[:] = BG; snow(img, t)
    t3 = kw(ln, "3")
    title(img, Lyr, "3 SHARKS THAT", 112, 290, lt, 0.0, ICE, t=t)
    title(img, Lyr, "MAKE THEIR OWN LIGHT", 92, 420, lt, kw(ln, "make") - 0.1, PHOT, t=t)
    label(img, Lyr, "OFF NEW ZEALAND · CHATHAM RISE", 540, 545, lt, 0.0, t=t, size=34)
    rows = [(720, 640, 1.0, "KITEFIN SHARK", 300, 900), (1035, 300, 0.85, "BLACKBELLY LANTERNSHARK", 270, 1150),
            (1300, 270, 0.82, "SOUTHERN LANTERNSHARK", 255, 1405)]
    for k, (y, L, ys, name, sx, ly) in enumerate(rows):
        at = 0.15 if k == 0 else t3 + k * 0.35
        if lt < at - 0.05: continue
        u = seq(lt, at, 0.5)
        spr = shark_spr(L, ys=ys, seed=k + 3)
        xx = 540 if k == 0 else sx
        shark(img, Lyr, spr, xx + 6 * math.sin(t + k) + (1 - eout(u)) * -120, y, t + k, glow=u, a=min(1, u * 2),
              pcol=PHOT if k == 0 else PHOT_B)
        if k == 0: label(img, Lyr, name, 540, ly, lt, at + 0.2, t=t, size=34)
        else: label(img, Lyr, name, sx + L * 0.55 + 20, y, lt, at + 0.2, bullet=PHOT_B, center=False, t=t, size=30)
RUL0, RUL1, RUL_Y = 80, 1000, 1240
def s_size(img, Lyr, lt, t, ln):
    img[:] = BG; snow(img, t)
    tk = kw(ln, "kitefin"); tn = kw(ln, "nearly"); tb = kw(ln, "backbone"); tg = kw(ln, "biggest")
    title(img, Lyr, "NEARLY 6 FEET", 124, 320, lt, tn - 0.1, ICE, t=t)
    title(img, Lyr, "LONG", 112, 455, lt, tn + 0.15, PHOT, t=t)
    # ruler of dots
    ru = seq(lt, 0.0, 0.8)
    n = 61
    for i in range(n):
        if i / (n - 1) > ru: break
        x = RUL0 + (RUL1 - RUL0) * i / (n - 1); big = i % 10 == 0
        glow_dot(Lyr, x, RUL_Y, 3.2 if big else 1.8, ICE if big else DIMT, 0.9 if big else 0.6)
        if big:
            for k in range(1, 4): glow_dot(Lyr, x, RUL_Y + 16 * k, 2.2, ICE, 0.6)
            label(img, Lyr, f"{i // 10} FT", x, RUL_Y + 95, lt, 0.1 + i / 80, col=DIMT, bullet=None, size=28, t=t)
    # shark slides along the ruler: total length ~0.96 of 6 ft
    L = (RUL1 - RUL0) * 0.955 / 1.035
    spr = shark_spr(L, seed=7)
    u = eout(seq(lt, 0.0, 1.2))
    cx = RUL0 + 0.53 * L + 24 - (1 - u) * 700
    shark(img, Lyr, spr, cx, 1060, t, glow=1.0)
    # backbone: gold vertebrae along the body
    if lt > tb - 0.15:
        vb = seq(lt, tb - 0.15, 0.7)
        nV = 34
        for i in range(nV):
            q = i / (nV - 1)
            if q > vb: break
            nx = 0.36 - q * 0.8; ny = -0.012 - 0.03 * max(0, -nx - 0.2) * 1.4
            x = cx - spr["w"] / 2 + (nx - spr["x0"]) * L + spr["pad"]; y = 1060 - spr["h"] / 2 + (ny - spr["y0"]) * L + spr["pad"]
            glow_dot(Lyr, x, y, 3.6 - 1.6 * q, GOLD, 1.0)
    label(img, Lyr, "UP TO ~1.8 M", 540, 1430, lt, tn + 0.5, bullet=PHOT, t=t, size=34)
    label(img, Lyr, "BIGGEST KNOWN GLOWING VERTEBRATE", 540, 640, lt, tg - 0.05, col=GOLD, bullet=GOLD, t=t, size=32)
# skin close-up: denticles + photocytes
def _skin():
    rng = np.random.default_rng(5); w, h = W + 400, H
    sk = np.zeros((h, w), np.float32); spots = []
    p = 46
    for j, y in enumerate(np.arange(-20, h + 40, p * 0.8)):
        for x in np.arange(-20 + (j % 2) * p / 2, w + 40, p):
            xx, yy = x + rng.normal(0, 4), y + rng.normal(0, 4); s = p * 0.42 * rng.uniform(0.85, 1.1)
            pts = np.array([(xx + s, yy), (xx - s * 0.7, yy - s * 0.75), (xx - s * 0.45, yy), (xx - s * 0.7, yy + s * 0.75)], np.float32)
            cv2.fillPoly(sk, [np.round(pts * 4).astype(np.int32)], 1.0, cv2.LINE_AA, 2)
            for q in range(3): cv2.line(sk, (int((xx - s * 0.5) * 4), int((yy + (q - 1) * s * 0.3) * 4)),
                                         (int((xx + s * 0.6) * 4), int((yy + (q - 1) * s * 0.12) * 4)), 0.55, 4, cv2.LINE_AA, 2)
            if rng.random() < 0.45:
                spots.append((xx - s * 0.95 + rng.normal(0, 3), yy + rng.normal(0, p * 0.25), rng.uniform(3.2, 5.4), rng.random(), rng.random() * 6.28))
    sk = cv2.GaussianBlur(sk, (0, 0), 1.2)
    sh = np.zeros_like(sk); sh[4:, 3:] = sk[:-4, :-3]
    col = (np.array(BELLY, np.float32) * 1.2 + sk[..., None] * np.array([10, 18, 28], np.float32)
           + np.clip(sk - sh, 0, 1)[..., None] * np.array([18, 34, 48], np.float32))
    return col.astype(np.float32), spots
SKIN, SPOTS = _skin()
def s_belly(img, Lyr, lt, t, ln):
    ox = int(60 + lt * 40)
    img[:] = SKIN[:, ox:ox + W]
    ts = kw(ln, "cells") - 0.3
    for (x, y, r, g, ph) in SPOTS:
        xx = x - ox
        if not (-20 < xx < W + 20): continue
        on = seq(lt, ts + (xx / W) * 0.8 + g * 0.5, 0.35)
        if on <= 0: continue
        tw = 0.75 + 0.25 * math.sin(t * 2.4 + ph)
        glow_dot(Lyr, xx, y, r, PHOT, on * tw)
        glow_dot(Lyr, xx, y, r * 2.6, PHOT_B, 0.18 * on * tw)
    img *= np.clip(1.15 - 0.6 * np.abs(_xx), 0, 1)[..., None]
    title(img, Lyr, "SOFT BLUE-GREEN", 112, 330, lt, kw(ln, "soft") - 0.1, PHOT, t=t)
    title(img, Lyr, "LIGHT CELLS", 112, 330, lt, 0.0, ICE, t=t, a=1 - seq(lt, kw(ln, "soft") - 0.15, 0.12))
    label(img, Lyr, "CLOSE-UP · BELLY SKIN", 540, 460, lt, 0.1, t=t, size=34)
def s_payoff(img, Lyr, lt, t, ln):
    tl = kw(ln, "light"); tsh = kw(ln, "shadow"); te = kw(ln, "erases"); tdark = kw(ln, "dark"); to = kw(ln, "outline")
    lu = seq(lt, tl - 0.3, 0.9)
    base = BG * (1 - lu) + BGUP * lu
    img[:] = base + god_rays(t, lu)
    snow(img, t, 0.6 + 0.8 * lu)
    title(img, Lyr, "WHY?", 170, 330, lt, 0.0, GOLD, t=t, a=1 - seq(lt, tl - 0.5, 0.3))
    label(img, Lyr, "LIGHT FALLS FROM ABOVE", 540, 300, lt, tl - 0.1, col=ICE, bullet=GOLD, t=t, size=34,
          a=1 - seq(lt, tdark - 0.3, 0.3))
    for k in range(3):   # dotted down-arrows
        if lt < tl: break
        a_ = lu * (0.5 + 0.5 * math.sin(t * 4 - k)) * (1 - seq(lt, tdark - 0.3, 0.3))
        for j in range(5):
            for s_ in (-1, 1):
                glow_dot(Lyr, 300 + k * 240 + s_ * j * 14, 380 + ((t * 60) % 40) + j * 14, 2.6, ICE, a_)
    # the shark seen from below
    if lt > tdark - 0.4:
        u = eout(seq(lt, tdark - 0.4, 1.2))
        spr = shark_spr(860, view="ventral", seed=11)
        cx = 540 + (1 - u) * 900 + 30 * math.sin(t * 0.6); cy = 900 + 10 * math.sin(t * 0.9)
        er = ease(seq(lt, te, 1.4))
        shark(img, Lyr, spr, cx, cy, t, glow=seq(lt, te - 0.1, 1.2), erase=er, bgref=base, wave=0.8, rim=0.0)
        # reticle of a hunter below
        if lt > tsh - 0.3:
            ru = seq(lt, tsh - 0.3, 0.4)
            search = er > 0.5
            rx = cx + (math.sin(t * 2.3) * 160 if search else 0) * er; ry = cy + (math.cos(t * 1.7) * 110 if search else 0) * er
            R = 300 - 60 * ru; col = RED if not search else ICE
            for i in range(44):
                ang = i / 44 * 2 * math.pi + t * 0.4
                if i % 4 == 3: continue
                glow_dot(Lyr, rx + R * math.cos(ang), ry + R * 0.62 * math.sin(ang), 2.4, col, 0.9 * ru)
            for s_ in (-1, 1):
                aa_line(img, [(rx + s_ * (R + 10), ry), (rx + s_ * (R + 60), ry)], col, 3, 0.8 * ru)
            label(img, Lyr, "SHADOW SPOTTED" if not search else "NO OUTLINE FOUND", 540, 1300, lt, tsh - 0.1 if not search else te + 0.7,
                  col=RED if not search else ICE, bullet=RED if not search else PHOT, t=t, size=36)
        title(img, Lyr, "DARK BELLY = SHADOW", 96, 330, lt, tsh - 0.25, ICE, t=t, a=1 - seq(lt, te - 0.1, 0.3))
        title(img, Lyr, "THEY HIDE", 132, 290, lt, te + 0.1, ICE, t=t)
        title(img, Lyr, "BY SHINING", 132, 440, lt, te + 0.45, PHOT, t=t)
    label(img, Lyr, "VIEW FROM BELOW", 540, 1440, lt, tdark, col=DIMT, bullet=ICE, t=t, size=30, a=seq(lt, tdark, 0.3))
def s_end(img, Lyr, lt, t, ln):
    img[:] = BG; snow(img, t)
    t_it = wt(ln, 2) - 0.1; u = ease(seq(lt, t_it, 0.6))
    title(img, Lyr, "SOUNDS FAKE?", 128, 330, lt, 0.0, ICE, t=t, dur=0.35)
    # dotted capsule track
    x0, x1, y, r = 300, 780, 800, 95
    path = []
    for i in range(40): path.append((x0 + (x1 - x0) * i / 40, y - r))
    for i in range(24): a_ = -math.pi / 2 + math.pi * i / 24; path.append((x1 + r * math.cos(a_), y + r * math.sin(a_)))
    for i in range(40): path.append((x1 - (x1 - x0) * i / 40, y + r))
    for i in range(24): a_ = math.pi / 2 + math.pi * i / 24; path.append((x0 + r * math.cos(a_), y + r * math.sin(a_)))
    kx = x0 + (x1 - x0) * u
    for (px, py) in path:
        lit = px <= kx
        glow_dot(Lyr, px, py, 3.0, PHOT if (lit and u > 0.02) else DIMT, 0.95 if (lit and u > 0.02) else 0.45)
    for i in range(int(60 * u)):
        q = i / 60; glow_dot(Lyr, x0 + (kx - x0) * q + 0 * q, y + 30 * math.sin(i * 1.7 + t * 2), 2.0, PHOT, 0.5)
    glow_dot(Lyr, kx, y, 26, PHOT, 1.0); glow_dot(Lyr, kx, y, 70, PHOT_B, 0.35); glow_dot(Lyr, kx, y, 11, WHITE, 1.0)
    title(img, Lyr, "FAKE", 96, 1000, lt, -9, RED, cx=300, t=t, dim=1 - 0.75 * u)
    title(img, Lyr, "TRUE", 96, 1000, lt, t_it + 0.25, PHOT, cx=780, t=t)
    title(img, Lyr, "IT'S TRUE.", 120, 1190, lt, t_it + 0.35, ICE, t=t)
    label(img, Lyr, "FOLLOW FOR MORE", 540, 1370, lt, wt(ln, 4) - 0.1, col=ICE, bullet=PHOT, t=t, size=42)
SCN = {"hook": s_hook, "tease": s_tease, "found": s_found, "size": s_size, "belly": s_belly, "payoff": s_payoff, "end": s_end}

# ---------------- music ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(110)
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def bell(at, m_, g=0.03, dur=1.6):
    x = np.arange(int(dur * SR)) / SR; f = mf(m_)
    s = np.sin(2 * np.pi * f * x) * np.exp(-x * 2.6) + 0.25 * np.sin(2 * np.pi * f * 4.0 * x) * np.exp(-x * 9) + 0.08 * np.sin(2 * np.pi * f * 6.7 * x) * np.exp(-x * 20)
    s = (s * np.minimum(1, x * 600)).astype(np.float32)
    place(music, at, s, g); place(music, at + 0.42, s, g * 0.35); place(music, at + 0.84, s, g * 0.14)
def pad(at, notes, dur, g=0.02):
    x = np.arange(int(dur * SR)) / SR; env = np.minimum(1, x / 1.2) * np.minimum(1, (dur - x) / 1.2)
    s = np.zeros_like(x)
    for m_ in notes:
        f = mf(m_)
        for dt in (-0.12, 0.12): s += np.sin(2 * np.pi * f * (1 + dt / 100) * x) + 0.2 * np.sin(4 * np.pi * f * x)
    place(music, at, (s * env).astype(np.float32), g)
def thump(at, g=0.12):
    x = np.arange(int(0.35 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (48 + 30 * np.exp(-x * 25)) * x) * np.exp(-x * 11)).astype(np.float32), g)
def shimmer(at, base=74, g=0.025, step=0.05, k=7):
    sc = [0, 3, 5, 7, 10, 12, 15, 17, 19, 22]
    for j in range(k): bell(at + j * step, base + sc[j % len(sc)], g, 1.0)
def swell(at, dur=1.6, g=0.06, f=55):
    x = np.arange(int(dur * SR)) / SR; env = np.sin(np.pi * x / dur) ** 2
    place(music, at, ((np.sin(2 * np.pi * f * x) + 0.4 * np.sin(2 * np.pi * f * 1.5 * x)) * env).astype(np.float32), g)
xx_ = np.arange(n) / SR
music += (0.03 * np.sin(2 * np.pi * 36.71 * xx_) * (0.75 + 0.25 * np.sin(2 * np.pi * 0.12 * xx_))).astype(np.float32)
CH = [[50, 53, 57, 62], [46, 50, 53, 58], [41, 48, 53, 57], [48, 52, 55, 60]]   # Dm Bb F C
PENT = [62, 65, 67, 69, 72, 74, 77, 79, 81]
BAR = 3.2; b = 0
while b * BAR < total:
    t0 = b * BAR; pad(t0, CH[b % 4], BAR + 1.2, 0.012)
    thump(t0, 0.1); thump(t0 + 0.32, 0.06); thump(t0 + BAR / 2, 0.07)
    for k in range(4):
        if rngm.random() < 0.8: bell(t0 + k * BAR / 4 + rngm.uniform(0, 0.1), int(rngm.choice(PENT)) + 12, 0.012)
    b += 1
hook_hit(music, 0.32); shimmer(0.0, 74, 0.03, 0.03, 6)
for i, ln in enumerate(LINES):
    if i > 0: whoosh(music, ln["_s"], 0.1, 0.45)
def at(ln, w, d=0.0): return ln["_s"] + kw(ln, w) + d
fo = SC["found"]
for k in range(3): bell(at(fo, "3", k * 0.35), 74 + k * 5, 0.035)
sz = SC["size"]; shimmer(at(sz, "backbone", -0.15), 69, 0.02, 0.06, 6)
be = SC["belly"]; shimmer(at(be, "belly", -0.4), 77, 0.022, 0.08, 8)
pa = SC["payoff"]; swell(at(pa, "shadow", -0.4), 2.0, 0.07, 46)
shimmer(at(pa, "erases", 0.0), 74, 0.03, 0.07, 10); bell(at(pa, "outline", 0), 86, 0.03)
en = SC["end"]; tg = en["_s"] + wt(en, 2) - 0.1
thump(tg, 0.12); shimmer(tg + 0.3, 74, 0.03, 0.05, 7)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.42)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
_CW = {}
def cap_word(wd, size):
    k = (wd, size)
    if k not in _CW:
        f = lexend(size, 800); tw = f.getlength(wd); pad = 12
        im = Image.new("L", (int(tw + 2 * pad), int(size * 1.6 + 2 * pad)), 0)
        ImageDraw.Draw(im).text((pad, pad + size * 0.8), wd, font=f, fill=255, anchor="lm")
        _CW[k] = (np.asarray(im).astype(np.float32) / 255, int(tw), pad)
    return _CW[k]
_BAND = {}
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 72
    def width(sz): return sum(cap_word(w_, sz)[1] for w_ in ws) + 30 * (len(ws) - 1)
    while width(size) > 860 and size > 44: size -= 4
    tw = width(size); bw = int(tw + 96); bh = int(size * 1.72)
    key = (bw, bh)
    if key not in _BAND:
        S = 2; im = Image.new("RGBA", ((bw + 8) * S, (bh + 8) * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
        d.rounded_rectangle([(4 * S, 4 * S), ((4 + bw) * S, (4 + bh) * S)], radius=int(bh * 0.5 * S), fill=(3, 9, 18, 215),
                            outline=(90, 200, 220, 150), width=int(2 * S))
        a = np.asarray(im.resize((bw + 8, bh + 8), Image.LANCZOS)).astype(np.float32)
        _BAND[key] = (a[..., :3], a[..., 3] / 255)
    rgb, al = _BAND[key]; sl = region(W / 2, CAP_Y, al.shape[0], al.shape[1])
    A, B = sl; img[A] = img[A] * (1 - al[B][..., None]) + rgb[B] * al[B][..., None]
    x = (W - tw) / 2
    for i, w_ in zip(g, ws):
        m, tw_, pad = cap_word(w_, size); act = words[i][1] <= t < words[i][2]
        h, w = m.shape; xx0, yy0 = int(x - pad), int(CAP_Y - h / 2)
        if act:
            r_ = size * 0.56
            aa_line(img, [(x - 10 + r_, CAP_Y), (max(x - 10 + r_ + 1, x + tw_ + 10 - r_), CAP_Y)], PHOT, 2 * r_)
        col = np.array((4, 20, 24) if act else WHITE, np.float32)
        img[yy0:yy0 + h, xx0:xx0 + w] = img[yy0:yy0 + h, xx0:xx0 + w] * (1 - m[..., None]) + col * m[..., None]
        x += tw_ + 30

# ---------------- dive cut ----------------
TR = 0.38
def dive(old, new, u):
    e = ease(u); out = np.zeros_like(new); d1 = int(e * 260); d2 = int((1 - e) * 260)
    if d1 < H: out[:H - d1] += old[d1:] * (1 - e) ** 1.6
    if d2 < H: out[d2:] += new[:H - d2] * e ** 0.7
    return out

# ---------------- frame ----------------
def scene_img(ln, lt, t):
    img = np.empty((H, W, 3), np.float32); Lyr = np.zeros((H, W, 3), np.float32)
    SCN[ln["scene"]["type"]](img, Lyr, lt, t, ln); bloom(img, Lyr); return img
def frame_img(t, fi):
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    img = scene_img(ln, lt, t)
    if i > 0 and lt < TR:
        prev = LINES[i - 1]; old = scene_img(prev, prev["_se"] - prev["_s"] + lt, t)
        img = dive(old, img, lt / TR)
    caption(img, t)
    # progress: dots along the bottom
    y = 1884; n_ = 48; pr = min(1.0, t / total)
    for k in range(n_):
        x = 60 + 960 * k / (n_ - 1); q = k / (n_ - 1)
        lit = q <= pr
        cv2.circle(img, (int(x), y), 4 if lit else 3, tuple(float(c) for c in (PHOT if lit else (40, 70, 90))), -1, cv2.LINE_AA)
    hx = 60 + 960 * pr
    cv2.circle(img, (int(hx), y), 7, (230, 255, 245), -1, cv2.LINE_AA)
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
