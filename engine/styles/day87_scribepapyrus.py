"""Day 87 — SCRIBE'S PAPYRUS style (ancient Egypt's grain pregnancy test).
The whole frame is a sheet of papyrus and everything is painted on it by a scribe:
- procedural papyrus: horizontal strip layer (strip tones, dark seams, long fibre streaks) over a faint vertical
  layer, low-frequency mottling, a few dark flecks and browned edges; every pigment is multiplied by the fibre
  luminance so the sheet shows through the paint;
- two inks as real scribes used them: carbon BLACK for text and outlines, RED OCHRE for 'rubrics' (headings);
  flat mineral pigments for fills: Egyptian blue, malachite green, yellow ochre, linen white;
- text and shapes are 'inked in' with a ragged left-to-right wipe and a slight ink bleed; shapes get a uniform black
  outline grown from their own mask (dilate minus shape), like tomb-painting line work;
- props: linen grain bags tied with red cord with blue bands, sprouting malachite blades that grow and sway;
  rows of hieratic-like squiggles (original, not real script) writing themselves; falling blue drops;
- a painted block-frieze border on top, and an Egyptian-blue register band holding the captions (cream words,
  gold active word); the progress bar is a red-ochre reed-pen line with a black nib dot;
- scene cuts: the next sheet UNROLLS from the left behind a shaded papyrus roll;
- ending: a cartouche-shaped toggle whose blue faience bead slides from FAKE to TRUE and fills the cartouche green.
Music: original plucked-harp arpeggios in a D Hijaz scale over a D/A drone, frame drum (doum/tak), sistrum rattles.
Usage: python3 engine/styles/day87_scribepapyrus.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

BLACK = (34, 26, 20); RED = (176, 48, 30); BLUE = (34, 92, 158); GREEN = (52, 134, 92); OCHRE = (210, 150, 48)
LINEN = (242, 234, 212); GOLD = (246, 196, 70); CREAM = (250, 242, 220); DGREEN = (24, 78, 50)
AL = "AlegreyaSC-Black.ttf"
_F = {}
def F(s):
    s = max(6, int(s))
    if s not in _F: _F[s] = ImageFont.truetype(f"{FONTS}/{AL}", s)
    return _F[s]

def fbm(h, w, seed, oct_=5, base=4, gain=0.55):
    r = np.random.default_rng(seed); acc = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    for o in range(oct_):
        gh = max(2, int(base * 2 ** o)); gw = max(2, int(base * 2 ** o * w / h))
        acc += amp * cv2.resize(r.normal(0, 1, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp; amp *= gain
    a = acc / tot
    return (a - a.mean()) / (a.std() + 1e-6)

def seq(lt, t0, d=0.5): return float(np.clip((lt - t0) / d, 0, 1))

# ---------------- papyrus sheet ----------------
def make_papyrus(seed=87):
    r = np.random.default_rng(seed)
    # horizontal strips
    tone = np.ones(H, np.float32); y = 0; seams = []
    while y < H:
        h = int(r.integers(38, 74)); tone[y:y + h] = r.uniform(0.94, 1.05); seams.append(y); y += h
    tone = cv2.GaussianBlur(tone[:, None].repeat(3, 1), (0, 0), 2)[:, 1]
    seam = np.zeros(H, np.float32)
    for s in seams: seam[max(0, s - 2):s + 2] = 1
    seam = cv2.GaussianBlur(seam[:, None].repeat(3, 1), (0, 0), 1.5)[:, 1]
    fh = cv2.resize(r.normal(0, 1, (H, W // 70)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    fh2 = cv2.resize(r.normal(0, 1, (H, W // 14)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    # vertical (under) layer
    vt = np.ones(W, np.float32); x = 0
    while x < W:
        w = int(r.integers(40, 80)); vt[x:x + w] = r.uniform(0.97, 1.03); x += w
    fv = cv2.resize(r.normal(0, 1, (H // 60, W)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    mot = fbm(H, W, seed, 5, 3)
    lum = tone[:, None] * vt[None, :] * (1 + 0.045 * fh + 0.03 * fh2 + 0.018 * fv + 0.035 * mot) * (1 - 0.10 * seam[:, None])
    # flecks
    fl = np.zeros((H, W), np.float32)
    for _ in range(140):
        cx, cy = int(r.integers(0, W)), int(r.integers(0, H)); L = int(r.integers(4, 26))
        cv2.line(fl, (cx, cy), (cx + L, cy + int(r.integers(-1, 2))), float(r.uniform(0.3, 0.9)), 1, cv2.LINE_AA)
    lum *= 1 - 0.25 * cv2.GaussianBlur(fl, (0, 0), 0.7)
    # browned edges
    yy = np.linspace(-1, 1, H, dtype=np.float32)[:, None]; xx = np.linspace(-1, 1, W, dtype=np.float32)[None, :]
    edge = np.clip(np.maximum(np.abs(xx) ** 8, np.abs(yy) ** 14) * 1.2 + 0.08 * mot, 0, 1)
    base = np.array((226, 198, 142), np.float32)
    brown = np.array((168, 124, 70), np.float32)
    img = (base[None, None] * (1 - edge[..., None] * 0.6) + brown * edge[..., None] * 0.6) * lum[..., None]
    return img.astype(np.float32), (lum / lum.mean()).astype(np.float32), np.clip(0.5 + 0.25 * (fh + fh2), 0, 1).astype(np.float32)
PAP, LUM, FIB = make_papyrus()
JAG = np.random.default_rng(3).normal(0, 1, 4000).astype(np.float32)
JAG = np.convolve(JAG, np.ones(9) / 9, mode="same") * 3

def ink(img, m, x0, y0, color, a=1.0, reveal=1.0, bleed=0.16):
    """Paint mask m (float 0..1) at (x0,y0): fibre texture through the pigment, ragged wipe reveal, ink bleed."""
    if a <= 0 or reveal <= 0: return
    h, w = m.shape
    X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    mm = m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    if reveal < 1:
        xs = np.arange(X0 - x0, X1 - x0, dtype=np.float32)[None, :]
        jag = JAG[(np.arange(Y0, Y1) % 4000)][:, None] * 14
        mm = mm * np.clip((reveal * (w + 90) - xs + jag) / 36, 0, 1)
    al = np.clip(mm * (0.86 + 0.14 * FIB[Y0:Y1, X0:X1]), 0, 1) * a
    c = np.array(color, np.float32)[None, None] * LUM[Y0:Y1, X0:X1, None]
    reg = img[Y0:Y1, X0:X1]
    if bleed:
        hal = cv2.GaussianBlur(mm, (0, 0), 2.2) * bleed * a
        reg *= (1 - 0.5 * hal)[..., None]
    reg[:] = reg * (1 - al[..., None]) + c * al[..., None]

def crop(m8):
    x, y, w, h = cv2.boundingRect(m8)
    if w == 0: return None, 0, 0
    return m8[y:y + h, x:x + w].astype(np.float32) / 255, x, y

def inkfull(img, m8, color, a=1.0, reveal=1.0, bleed=0.16):
    m, x, y = crop(m8)
    if m is not None: ink(img, m, x, y, color, a, reveal, bleed)

def outline_of(m8, th):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * th + 1, 2 * th + 1))
    return cv2.subtract(cv2.dilate(m8, k), m8)

_TM = {}
def tmask(text, size, maxw=960):
    while F(size).getlength(text) > maxw and size > 30: size -= 4
    k = (text, size)
    if k not in _TM:
        f = F(size); bb = f.getbbox(text); pad = 14
        im = Image.new("L", (bb[2] - bb[0] + 2 * pad, bb[3] - bb[1] + 2 * pad), 0)
        ImageDraw.Draw(im).text((pad - bb[0], pad - bb[1]), text, font=f, fill=255)
        _TM[k] = np.asarray(im).astype(np.float32) / 255
    return _TM[k]

def T(img, text, cx, cy, size, color, a=1.0, reveal=1.0, maxw=960):
    m = tmask(text, size, maxw); h, w = m.shape
    ink(img, m, int(cx - w / 2), int(cy - h / 2), color, a, reveal)

def P(pts): return np.round(np.array(pts, np.float64) * 16).astype(np.int32)

# ---------------- frame furniture: frieze, register band ----------------
BAND0, BAND1 = 1556, 1712
def make_base():
    img = PAP.copy()
    def blocks(y0, y1, bw, seed):
        cols = [BLUE, RED, GREEN, OCHRE]
        m8 = np.zeros((H, W), np.uint8)
        for k, x in enumerate(range(-6, W, bw)):
            mm = np.zeros((H, W), np.uint8)
            cv2.rectangle(mm, (x + 4, y0 + 4), (x + bw - 4, y1 - 4), 255, -1)
            inkfull(img, mm, cols[k % 4], 0.92, bleed=0)
        for yy in (y0, y1):
            m8[:] = 0; cv2.line(m8, (0, yy), (W, yy), 255, 4, cv2.LINE_AA); inkfull(img, m8, BLACK, 0.95, bleed=0)
    blocks(26, 70, 44, 1)
    # register band for captions
    m8 = np.zeros((H, W), np.uint8); cv2.rectangle(m8, (0, BAND0), (W, BAND1), 255, -1)
    inkfull(img, m8, BLUE, 0.96, bleed=0)
    img[BAND0:BAND1] *= (0.82 + 0.05 * fbm(BAND1 - BAND0, W, 9, 3, 4))[..., None]
    blocks(BAND0 - 30, BAND0, 30, 2)
    for yy, col, th in ((BAND1 + 3, BLACK, 5), (BAND1 + 13, RED, 4)):
        m8[:] = 0; cv2.line(m8, (0, yy), (W, yy), 255, th, cv2.LINE_AA); inkfull(img, m8, col, 0.95, bleed=0)
    return img
BASE = make_base()

# ---------------- props ----------------
def blades_mask(cx, top, s, grow, t, n=6, seed=0):
    m8 = np.zeros((H, W), np.uint8)
    r = np.random.default_rng(seed)
    for j in range(n):
        bx = cx + (j - (n - 1) / 2) / max(1, n - 1) * 0.26 * s
        ang0 = (j - (n - 1) / 2) / max(1, n - 1) * 0.9 + r.uniform(-0.1, 0.1)
        L = s * r.uniform(0.55, 0.85) * grow
        if L < 4: continue
        sway = 0.06 * math.sin(t * 2.1 + j * 1.7)
        pts_l, pts_r = [], []
        N = 14
        for k in range(N + 1):
            u = k / N
            a = ang0 * (0.35 + 0.9 * u) + sway * u
            x = bx + L * (math.sin(ang0 * 0.6) * u + 0.35 * math.sin(a) * u * u)
            y = top - L * u * (1 - 0.15 * abs(ang0) * u)
            wdt = 0.034 * s * (1 - u) ** 0.8 + 1.2
            nx, ny = math.cos(a), math.sin(a) * 0.3
            pts_l.append((x - wdt * nx, y - wdt * ny)); pts_r.append((x + wdt * nx, y + wdt * ny))
        cv2.fillPoly(m8, [P(pts_l + pts_r[::-1])], 255, cv2.LINE_AA, 4)
    return m8

def bag(img, cx, cb, s, grow=0.0, t=0.0, a=1.0, seed=0, grains=True, hmax=1.0):
    cx, cb = int(cx), int(cb)
    m8 = np.zeros((H, W), np.uint8)
    rs = [(0.15, -0.70), (0.27, -0.645), (0.365, -0.54), (0.415, -0.39), (0.435, -0.22), (0.42, -0.08),
          (0.37, -0.015), (0.22, 0.0), (0.0, 0.006)]
    body = [(cx + x * s, cb + y * s) for x, y in rs] + [(cx - x * s, cb + y * s) for x, y in rs[::-1]]
    cv2.fillPoly(m8, [P(body)], 255, cv2.LINE_AA, 4)
    cv2.fillPoly(m8, [P([(cx - 0.15 * s, cb - 0.70 * s), (cx + 0.15 * s, cb - 0.70 * s), (cx + 0.24 * s, cb - 1.0 * s), (cx - 0.24 * s, cb - 1.0 * s)])], 255, cv2.LINE_AA, 4)
    th = max(3, int(s * 0.017))
    inkfull(img, m8, LINEN, a, bleed=0)
    # blue bands, clipped to bag
    for y0, y1 in ((0.50, 0.44), (0.34, 0.29)):
        bb = np.zeros((H, W), np.uint8); cv2.rectangle(bb, (int(cx - s), int(cb - y0 * s)), (int(cx + s), int(cb - y1 * s)), 255, -1)
        inkfull(img, cv2.bitwise_and(bb, m8), BLUE, a, bleed=0)
    # folds
    fm = np.zeros((H, W), np.uint8)
    for dx0, dx1, L in ((-0.08, -0.16, 0.16), (0.0, 0.0, 0.11), (0.08, 0.16, 0.16)):
        cv2.line(fm, (int(cx + dx0 * s), int(cb - 0.70 * s)), (int(cx + dx1 * s), int(cb - (0.70 - L) * s)), 255, max(2, th // 2), cv2.LINE_AA)
    inkfull(img, cv2.bitwise_and(fm, m8), BLACK, a * 0.7, bleed=0)
    # grains heaped at the mouth
    if grains:
        gm = np.zeros((H, W), np.uint8)
        for k in range(7):
            gx = cx + (k - 3) * 0.062 * s; gy = cb - 1.0 * s - (0.03 if k % 2 else 0.0) * s
            cv2.ellipse(gm, (int(gx), int(gy)), (max(2, int(0.035 * s)), max(2, int(0.022 * s))), 20 * (k % 3 - 1), 0, 360, 255, -1, cv2.LINE_AA)
        inkfull(img, gm, OCHRE, a, bleed=0)
        inkfull(img, outline_of(gm, max(1, th // 2)), BLACK, a * 0.85, bleed=0)
    inkfull(img, outline_of(m8, th), BLACK, a)
    # red cord tie
    tm = np.zeros((H, W), np.uint8)
    cv2.rectangle(tm, (int(cx - 0.19 * s), int(cb - 0.80 * s)), (int(cx + 0.19 * s), int(cb - 0.73 * s)), 255, -1)
    cv2.ellipse(tm, (int(cx + 0.24 * s), int(cb - 0.74 * s)), (int(0.06 * s), int(0.03 * s)), 40, 0, 360, 255, max(2, th), cv2.LINE_AA)
    inkfull(img, tm, RED, a, bleed=0)
    inkfull(img, outline_of(tm, max(1, th // 2)), BLACK, a * 0.9, bleed=0)
    if grow > 0.01:
        bm = blades_mask(cx, cb - 1.0 * s, s, grow * hmax, t, seed=seed)
        inkfull(img, bm, GREEN, a, bleed=0)
        inkfull(img, outline_of(bm, max(2, th // 2)), DGREEN, a)

def drop(img, cx, cy, S, a=1.0):
    m8 = np.zeros((H, W), np.uint8)
    cv2.circle(m8, (int(cx), int(cy + 0.14 * S)), int(0.30 * S), 255, -1, cv2.LINE_AA)
    cv2.fillPoly(m8, [P([(cx, cy - 0.46 * S), (cx - 0.27 * S, cy + 0.06 * S), (cx + 0.27 * S, cy + 0.06 * S)])], 255, cv2.LINE_AA, 4)
    inkfull(img, m8, BLUE, a, bleed=0)
    inkfull(img, outline_of(m8, 3), BLACK, a, bleed=0)
    hm = np.zeros((H, W), np.uint8); cv2.ellipse(hm, (int(cx - 0.1 * S), int(cy + 0.14 * S)), (max(2, int(0.05 * S)), max(2, int(0.11 * S))), 20, 0, 360, 255, -1, cv2.LINE_AA)
    inkfull(img, hm, CREAM, a * 0.8, bleed=0)

def cross(img, cx, cy, S, a=1.0, reveal=1.0):
    m8 = np.zeros((H, W), np.uint8)
    cv2.line(m8, (int(cx - S), int(cy - S)), (int(cx + S), int(cy + S)), 255, max(8, int(S * 0.2)), cv2.LINE_AA)
    cv2.line(m8, (int(cx + S), int(cy - S)), (int(cx - S), int(cy + S)), 255, max(8, int(S * 0.2)), cv2.LINE_AA)
    inkfull(img, m8, RED, a, reveal)

def hieratic_rows(y0, y1, step, seed=11):
    """Original squiggle 'script' rows (not real hieratic), each returned as (mask, x0, y0)."""
    r = np.random.default_rng(seed); rows = []
    for k, yc in enumerate(range(y0, y1, step)):
        m8 = np.zeros((step + 40, W), np.uint8); cy = 20 + step // 2
        x = 150
        while x < 930:
            g = r.integers(0, 6); th = int(r.integers(5, 8)); hh = int(r.integers(18, 30))
            if g == 0: cv2.line(m8, (x, cy - hh), (x + 4, cy + hh), 255, th, cv2.LINE_AA); x += 22
            elif g == 1: cv2.ellipse(m8, (x + 14, cy), (14, hh), 0, 200, 470, 255, th, cv2.LINE_AA); x += 36
            elif g == 2:
                cv2.circle(m8, (x + 6, cy - 12), th, 255, -1, cv2.LINE_AA); cv2.circle(m8, (x + 6, cy + 12), th, 255, -1, cv2.LINE_AA); x += 22
            elif g == 3: cv2.line(m8, (x, cy + 6), (x + 40, cy - 6), 255, th, cv2.LINE_AA); x += 50
            elif g == 4:
                pts = [(x + i * 6, cy + 16 * math.sin(i * 1.3)) for i in range(8)]
                cv2.polylines(m8, [P(pts)], False, 255, th, cv2.LINE_AA, 4); x += 56
            else:
                cv2.line(m8, (x, cy - hh), (x, cy + hh), 255, th, cv2.LINE_AA)
                cv2.line(m8, (x, cy - hh), (x + 20, cy - hh + 10), 255, th, cv2.LINE_AA); x += 34
            x += int(r.integers(6, 18))
        rows.append((m8.astype(np.float32) / 255, 0, yc - step // 2 - 20))
    return rows
ROWS = hieratic_rows(600, 1240, 74)

# ---------------- scenes ----------------
def wt(ln, k):
    i = min(ln["_w0"] + k, ln["_w1"] - 1); return words[i][1] - ln["_s"]

def sc_hook(img, ln, lt, dur, t):
    T(img, "ANCIENT EGYPT", 540, 190, 136, BLACK)
    T(img, "HAD A", 540, 318, 84, BLACK)
    T(img, "PREGNANCY", 540, 455, 168, RED)
    T(img, "TEST", 540, 618, 168, RED)
    bag(img, 290, 1418, 380, 1.0, t, seed=1, hmax=0.82)
    bag(img, 790, 1418, 380, 1.0, t + 1.3, seed=2, hmax=0.82)
    T(img, "WHEAT", 290, 1488, 58, BLACK); T(img, "BARLEY", 790, 1488, 58, BLACK)

def sc_scroll(img, ln, lt, dur, t):
    n = int(3500 * eout(seq(lt, 0.0, 1.1)) / 50) * 50
    T(img, f"{n:,}", 540, 250, 250, RED)
    T(img, "YEARS OLD", 540, 430, 100, BLACK, reveal=seq(lt, 0.3, 0.4))
    tw = wt(ln, 5) - 0.1
    for k, (m, x0, y0) in enumerate(ROWS):
        p = seq(lt, 0.2 + k * 0.28, 0.5)
        ink(img, m, x0, y0, RED if k == 0 else BLACK, 0.9 * (1 - 0.6 * seq(lt, tw, 0.3)), p, bleed=0.1)
    if lt > tw:
        p = seq(lt, tw, 0.35)
        s = 1 + 0.04 * math.sin((lt - tw) * 6)
        T(img, "DID IT", 540, 1300, int(120 * s), RED, reveal=p)
        T(img, "WORK?", 540, 1440, int(150 * s), RED, reveal=seq(lt, tw + 0.15, 0.35))

def sc_bags(img, ln, lt, dur, t):
    T(img, "TWO BAGS", 540, 230, 150, BLACK, reveal=seq(lt, 0.0, 0.3))
    T(img, "OF GRAIN", 540, 390, 120, RED, reveal=seq(lt, 0.15, 0.3))
    tw, tb = wt(ln, 10) - 0.15, wt(ln, 12) - 0.15
    for k, (cx, ts, lab) in enumerate(((300, tw, "WHEAT"), (780, tb, "BARLEY"))):
        pop = back(seq(lt, 0.05 + 0.15 * k, 0.35))
        if pop <= 0: continue
        s = 380 * (0.6 + 0.4 * pop)
        bag(img, cx, 1400, s, 0, t, seed=k + 1)
        if lt > ts: T(img, lab, cx, 1480, 70, RED, reveal=seq(lt, ts, 0.3))
    tp = wt(ln, 3) - 0.15
    for k in range(6):
        t0 = tp + k * 0.22
        if t0 < lt < t0 + 0.6:
            q = (lt - t0) / 0.6
            cx = 300 if k % 2 == 0 else 780
            drop(img, cx + (k % 3 - 1) * 30, 560 + 400 * q * q, 70, 1.0 - max(0, q - 0.8) * 5)

def sc_sprout(img, ln, lt, dur, t):
    T(img, "READING THE SEEDS", 540, 200, 96, BLACK, reveal=seq(lt, 0.0, 0.35))
    tn = wt(ln, 7) - 0.1
    g = eout(seq(lt, 0.25, 1.4))
    T(img, "SPROUTS", 300, 400, 84, GREEN, reveal=seq(lt, 0.2, 0.3))
    bag(img, 300, 1290, 360, g, t, seed=3)
    if lt > wt(ln, 4) - 0.1:
        T(img, "PREGNANT", 300, 1400, 92, GREEN, reveal=seq(lt, wt(ln, 4) - 0.1, 0.3), maxw=470)
    if lt > tn:
        p = seq(lt, tn, 0.3)
        T(img, "NOTHING", 780, 400, 84, RED, reveal=p)
        bag(img, 780, 1290, 360, 0, t, a=p, seed=4)
        T(img, "NOT", 780, 1380, 70, RED, reveal=seq(lt, tn + 0.5, 0.3))
        T(img, "PREGNANT", 780, 1460, 70, RED, reveal=seq(lt, tn + 0.6, 0.3), maxw=470)

def sc_lab(img, ln, lt, dur, t):
    s = 1 + 0.35 * (1 - eout(seq(lt, 0, 0.25)))
    T(img, "1963", 540, 230, int(220 * s), RED)
    T(img, "SCIENTISTS TRIED IT", 540, 400, 80, BLACK, reveal=seq(lt, wt(ln, 3) - 0.1, 0.35))
    t7 = wt(ln, 7) - 0.2
    for k in range(10):
        row, col = divmod(k, 5)
        cx = 140 + col * 200; cb = 820 + row * 330
        pop = seq(lt, 0.25 + k * 0.06, 0.3)
        if pop <= 0: continue
        gk = eout(seq(lt, t7 + k * 0.12, 0.5)) if k in (0, 1, 2, 4, 5, 7, 8) else 0
        bag(img, cx, cb, 160 * back(pop), gk, t + k, seed=10 + k, grains=False)
        if k in (3, 6, 9) and lt > t7 + 1.0:
            cross(img, cx, cb - 200, 30, 1.0, seq(lt, t7 + 1.0 + 0.1 * k / 3, 0.25))
    if lt > t7:
        n = int(round(70 * eout(seq(lt, t7, 0.9))))
        T(img, f"ABOUT {n}%", 540, 1320, 150, GREEN)
        T(img, "OF PREGNANCIES CAUGHT", 540, 1462, 62, BLACK, reveal=seq(lt, t7 + 0.4, 0.4))

def sc_reason(img, ln, lt, dur, t):
    th = wt(ln, 8) - 0.15
    f = seq(lt, th, 0.35)
    if f < 1:
        A = img.copy()
        for k, (cx, lab) in enumerate(((300, "MEN"), (780, "NOT PREGNANT"))):
            pop = back(seq(lt, 0.1 + 0.3 * k, 0.3))
            if pop <= 0: continue
            bag(A, cx, 860, 330 * pop, 0, t, seed=20 + k)
            T(A, lab, cx, 950, 66, BLACK, maxw=460)
        tn = wt(ln, 6) - 0.1
        if lt > tn:
            cross(A, 300, 380, 80, 1.0, seq(lt, tn, 0.25)); cross(A, 780, 380, 80, 1.0, seq(lt, tn + 0.1, 0.25))
            T(A, "NOTHING", 540, 1160, 150, RED, reveal=seq(lt, tn, 0.3))
            T(A, "SPROUTED", 540, 1320, 120, RED, reveal=seq(lt, tn + 0.15, 0.3))
    if f > 0:
        B = img.copy()
        T(B, "PREGNANCY", 540, 230, 140, GREEN)
        T(B, "HORMONES", 540, 390, 150, GREEN)
        T(B, "MAY HELP SEEDS GROW", 540, 540, 76, BLACK, reveal=seq(lt, th + 0.4, 0.4))
        bag(B, 540, 1480, 480, eout(seq(lt, th + 0.2, 1.3)), t, seed=30)
    if f <= 0: img[:] = A
    elif f >= 1: img[:] = B
    else: img[:] = A * (1 - f) + B * f

def sc_end(img, ln, lt, dur, t):
    ca = ln["scene"].get("click_at", 0.45)
    T(img, "SOUNDS FAKE?", 540, 240, 130, RED, reveal=seq(lt, 0.0, 0.25))
    on = eout(seq(lt, ca, 0.25))
    cx, cy, hw, hh = 520, 800, 330, 120
    cm = np.zeros((H, W), np.uint8)
    cv2.rectangle(cm, (cx - hw + hh, cy - hh), (cx + hw - hh, cy + hh), 255, -1)
    cv2.circle(cm, (cx - hw + hh, cy), hh, 255, -1, cv2.LINE_AA); cv2.circle(cm, (cx + hw - hh, cy), hh, 255, -1, cv2.LINE_AA)
    inkfull(img, cm, LINEN, 1.0, bleed=0)
    if on > 0:
        gm = cm.copy(); gm[:, int(cx - hw + 2 * hw * on):] = 0
        inkfull(img, gm, GREEN, 0.95, bleed=0)
    inkfull(img, outline_of(cm, 12), BLACK, 1.0)
    # the cartouche's tie-bar at the right end
    bm = np.zeros((H, W), np.uint8)
    cv2.rectangle(bm, (cx + hw + 22, cy - hh - 10), (cx + hw + 44, cy + hh + 10), 255, -1)
    inkfull(img, bm, BLACK, 1.0)
    kx = cx - hw + hh + (2 * hw - 2 * hh) * on
    km = np.zeros((H, W), np.uint8); cv2.circle(km, (int(kx), cy), hh - 26, 255, -1, cv2.LINE_AA)
    sh = np.zeros((H, W), np.uint8); cv2.circle(sh, (int(kx) + 8, cy + 12), hh - 26, 255, -1, cv2.LINE_AA)
    inkfull(img, sh, (60, 40, 20), 0.35, bleed=0)
    inkfull(img, km, BLUE, 1.0, bleed=0)
    hl = np.zeros((H, W), np.uint8); cv2.ellipse(hl, (int(kx) - 26, cy - 30), (26, 16), -30, 0, 360, 255, -1, cv2.LINE_AA)
    inkfull(img, hl, (190, 220, 245), 0.8, bleed=0)
    inkfull(img, outline_of(km, 6), BLACK, 1.0, bleed=0)
    T(img, "FAKE", 300, 1030, 100, RED, a=1 - 0.6 * on)
    T(img, "TRUE", 760, 1030, 100, GREEN, a=0.4 + 0.6 * on)
    if lt > ca:
        T(img, "IT'S TRUE.", 540, 430, 150, BLACK, reveal=seq(lt, ca + 0.05, 0.3))
        T(img, "FOLLOW FOR MORE", 540, 1300, 84, RED, reveal=seq(lt, ca + 0.35, 0.3))

SCENES = {"hook": sc_hook, "scroll": sc_scroll, "bags": sc_bags, "sprout": sc_sprout, "lab": sc_lab,
          "reason": sc_reason, "end": sc_end}

# ---------------- narration + music ----------------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32); tt = np.arange(n) / SR
D = 73.42
music += ((np.sin(2 * np.pi * D * tt) + 0.6 * np.sin(2 * np.pi * D * 1.5 * tt) + 0.3 * np.sin(2 * np.pi * D * 2.002 * tt))
          * (0.08 + 0.02 * np.sin(2 * np.pi * 0.15 * tt))).astype(np.float32)
HIJAZ = [0, 1, 4, 5, 7, 8, 10, 12, 13, 16]
def harp(at, semi, g=0.07):
    f = D * 4 * 2 ** (semi / 12)
    place(music, at, tone(f, 1.4, 3.2, (1, 2, 3, 4)).astype(np.float32), g)
def doum(at, g=0.3):
    x = np.arange(int(0.4 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (70 + 50 * np.exp(-x * 25)) * x) * np.exp(-x * 8)).astype(np.float32), g)
def tak(at, g=0.08):
    x = np.arange(int(0.08 * SR)) / SR
    s = np.random.default_rng(int(at * 991) % 99999).normal(0, 1, len(x)) * np.exp(-x * 90) + np.sin(2 * np.pi * 900 * x) * np.exp(-x * 60)
    place(music, at, s.astype(np.float32), g)
def sistrum(at, g=0.05, dur=0.5):
    r = np.random.default_rng(int(at * 333) % 99999)
    for k in range(int(dur * 30)):
        x = np.arange(int(0.03 * SR)) / SR
        s = sum(np.sin(2 * np.pi * f * x) for f in (5200, 6900, 8300)) * np.exp(-x * 160)
        place(music, at + k / 30 + r.uniform(0, 0.01), s.astype(np.float32), g * (1 - k / (dur * 30)))
BPM = 100; BEAT = 60 / BPM
b = 0; t0 = 0.0
rr = np.random.default_rng(87)
pattern = [0, 4, 7, 5, 4, 1, 0, 4, 8, 7, 5, 4]
while t0 < total - 0.8:
    if b % 4 in (0, 2): doum(t0, 0.26)
    if b % 4 in (1, 3): tak(t0, 0.07)
    tak(t0 + BEAT / 2, 0.035)
    harp(t0, HIJAZ[pattern[b % len(pattern)] % len(HIJAZ)], 0.055)
    if b % 2 == 0: harp(t0 + BEAT / 2, HIJAZ[(pattern[b % len(pattern)] + 2) % len(HIJAZ)], 0.035)
    b += 1; t0 += BEAT
hook_hit(music, 0.38); sistrum(0.02, 0.05, 0.6)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]; typ = ln["scene"]["type"]
    if i > 0:
        whoosh(music, s0 - 0.02, 0.10, 0.45); sistrum(s0 + 0.15, 0.03, 0.35)
    if typ == "lab": doum(s0 + 0.02, 0.35)
    if typ == "end":
        c = s0 + ln["scene"].get("click_at", 0.45)
        doum(c, 0.35); tak(c, 0.15); sistrum(c + 0.03, 0.05, 0.6)
        for j, sm in enumerate((0, 4, 7, 12)): harp(c + 0.1 + j * 0.08, sm, 0.07)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.45)

# ---------------- compositing ----------------
groups = caption_groups(words, 3)
CAP_Y = 1636
_CM = {}
def cmask(w, size):
    k = (w, size)
    if k not in _CM:
        f = F(size); bb = f.getbbox(w); pad = 10
        im = Image.new("L", (bb[2] - bb[0] + 2 * pad, int(size * 1.25) + 2 * pad), 0)
        ImageDraw.Draw(im).text((pad - bb[0], pad + size * 0.95), w, font=f, fill=255, anchor="ls")
        _CM[k] = (np.asarray(im).astype(np.float32) / 255, f.getlength(w))
    return _CM[k]
def over(img, x0, y0, col, a):
    h, w = a.shape; X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    aa = a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None]
    reg = img[Y0:Y1, X0:X1]; reg[:] = reg * (1 - aa) + np.array(col, np.float32) * aa
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return img
    ws = [words[i][0].upper() for i in g]; size = 88
    while sum(cmask(w, size)[1] for w in ws) + 26 * (len(ws) - 1) > 980 and size > 50: size -= 4
    wl = [cmask(w, size)[1] for w in ws]
    x = (W - sum(wl) - 26 * (len(ws) - 1)) / 2
    for i, w, ww in zip(g, ws, wl):
        m, _ = cmask(w, size); act = words[i][1] <= t < words[i][2]
        x0, y0 = int(x) - 10, int(CAP_Y - size * 0.62) - 10
        sh = cv2.GaussianBlur(m, (0, 0), 2.5)
        h_, w_ = sh.shape; X1, Y1 = min(W, x0 + 4 + w_), min(H, y0 + 5 + h_)
        img[y0 + 5:Y1, x0 + 4:X1] *= (1 - 0.7 * sh[:Y1 - y0 - 5, :X1 - x0 - 4])[..., None]
        over(img, x0, y0, GOLD if act else CREAM, m)
        x += ww + 26
    return img

def scene_img(t, i):
    ln = spec["lines"][i]
    lt = max(0.0, t - ln["_s"]) if i else t; dur = ln["_se"] - ln["_s"]
    img = BASE.copy()
    SCENES[ln["scene"]["type"]](img, ln, lt, dur, t)
    return img

# papyrus roll: a vertical cylinder of sheet, shaded
RW = 74
_u = np.linspace(0, 1, RW, dtype=np.float32)
ROLLSH = (0.45 + 0.75 * np.clip(np.sin(np.pi * _u), 0, 1) ** 0.7 + 0.25 * np.exp(-((_u - 0.35) / 0.08) ** 2)).astype(np.float32)
ROLLTEX = cv2.resize(PAP[:, 300:300 + RW // 2], (RW, H))
UNROLL = 0.45
def unroll(old, new, ph):
    p = ease(ph); edge = int(-RW + (W + RW) * p)
    img = old.copy()
    if edge > 0: img[:, :edge] = new[:, :edge]
    # shadow cast on the old sheet right of the roll
    s0 = max(0, edge + RW); s1 = min(W, edge + RW + 40)
    if s1 > s0:
        g = np.linspace(0.55, 1.0, 40, dtype=np.float32)[s0 - (edge + RW):s1 - (edge + RW)]
        img[:, s0:s1] *= g[None, :, None]
    a0, a1 = max(0, edge), min(W, edge + RW)
    if a1 > a0:
        k0 = a0 - edge
        img[:, a0:a1] = ROLLTEX[:, k0:k0 + (a1 - a0)] * ROLLSH[None, k0:k0 + (a1 - a0), None] * 0.95
    return img

def frame(t, fi):
    lines = spec["lines"]; ln = active_line(spec, t) or lines[0]; i = lines.index(ln)
    img = scene_img(t, i)
    if i > 0:
        ph = (t - (ln["_s"] - 0.2)) / UNROLL
        if ph < 1:
            img = unroll(scene_img(ln["_s"] - 0.2, i - 1), img, max(0.0, ph))
    if t > total - 0.45:
        a = ease((t - (total - 0.45)) / 0.45)
        img = img * (1 - a) + scene_img(0.0, 0) * a
    img = caption(img, t)
    y = 1846; pw = (W - 120) * t / total
    m8 = np.zeros((H, W), np.uint8); cv2.line(m8, (60, y), (W - 60, y), 255, 4, cv2.LINE_AA)
    inkfull(img, m8, (150, 110, 60), 0.5, bleed=0)
    if pw > 1:
        m8[:] = 0; cv2.line(m8, (60, y), (int(60 + pw), y), 255, 11, cv2.LINE_AA)
        inkfull(img, m8, RED, 1.0, bleed=0)
        m8[:] = 0; cv2.circle(m8, (int(60 + pw), y), 10, 255, -1, cv2.LINE_AA)
        inkfull(img, m8, BLACK, 1.0, bleed=0)
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
