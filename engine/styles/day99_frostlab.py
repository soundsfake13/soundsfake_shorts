"""Day 99 — FROST-LAB style (water can boil and freeze at the same time: the triple point).
A clean science infographic built from FROSTED GLASS ("glassmorphism"), unlike every earlier look:
- backdrop: deep midnight-to-teal gradient with four big soft colour blobs (ice cyan, water blue, vapour coral,
  violet) that drift slowly; rendered at 1/4 res so it stays silky;
- every card is a frosted-glass panel: the backdrop seen through it is heavily blurred and lightened, with a faint
  frost grain, a soft drop shadow, a bright hairline rim and a top sheen;
- content is crisp vector infographic work on the glass: a glass beaker (rim, highlight stripe, liquid gradient,
  faceted ice slab, rising bubbles, coral vapour wisps), an animated PHASE DIAGRAM (curves draw themselves, tinted
  SOLID / LIQUID / GAS regions, a glowing state dot that travels: room -> pumped down -> along the boiling curve
  -> the golden triple point, with a zoom), a vacuum bell jar with a hose and escaping air molecules, a
  triple-point cell (ice mantle around a well) and big glowing mono read-outs;
- type: Sora ExtraBold titles (white, cyan/coral/gold accent words) that rise in; JetBrains Mono for numbers;
  frosted "chips" with a coloured dot for labels;
- cuts: frost dissolve (old scene blurs away, new one sharpens in); diagram scenes keep the same card and only
  swap the title;
- captions: Sora ExtraBold on a frosted pill, active word gold; progress: ice -> water -> vapour gradient line;
- ending: frosted toggle FAKE -> TRUE whose knob is the golden triple-point dot; track floods with the three phase
  colours; dissolves back into the hook.
Music: original crystalline lab bed in E major (glass-bell arpeggios, soft pad, light pulse), bubble bloops,
ice crackles, glass tinks on cuts.
Usage: python3 engine/styles/day99_frostlab.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

WHITE = (246, 249, 255); MUTED = (178, 192, 220); ICE = (124, 226, 255); WATER = (70, 132, 255)
VAP = (255, 132, 104); GOLD = (255, 212, 96); VIOLET = (150, 100, 255); DEEP = (12, 16, 38)
CAP_Y = 1612

FONTFILE = {"S": "Sora-VF.ttf", "M": "JetBrainsMono-VF.ttf"}
_F = {}
def font(kind, s, wgt=800):
    k = (kind, int(s), wgt)
    if k not in _F:
        f = ImageFont.truetype(os.path.join(FONTS, FONTFILE[kind]), int(s)); f.set_variation_by_axes([wgt]); _F[k] = f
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

# ---------------- backdrop ----------------
LW, LH = 270, 480
_ly, _lx = np.mgrid[0:LH, 0:LW].astype(np.float32)
GRAD = (np.array(DEEP, np.float32)[None, None] * (1 - _ly[..., None] / LH) +
        np.array((10, 46, 66), np.float32)[None, None] * (_ly[..., None] / LH))
rng0 = np.random.default_rng(99)
FROSTN = (cv2.GaussianBlur(rng0.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.2) * 5.0)[..., None]

def backdrop(t):
    img = GRAD.copy()
    blobs = [(ICE, 0.22, 0.30, 95, 0.0), (WATER, 0.78, 0.48, 120, 1.7), (VAP, 0.30, 0.78, 105, 3.1), (VIOLET, 0.80, 0.12, 85, 4.4)]
    for col, bx, by, r, ph in blobs:
        cx = LW * (bx + 0.07 * math.sin(t * 0.35 + ph)); cy = LH * (by + 0.05 * math.cos(t * 0.28 + ph * 1.3))
        g = np.exp(-((_lx - cx) ** 2 + (_ly - cy) ** 2) / (2 * r * r))[..., None]
        img = img + (np.array(col, np.float32) - img) * g * 0.55
    sharp = cv2.resize(img, (W, H), interpolation=cv2.INTER_CUBIC)
    fro = cv2.resize(cv2.GaussianBlur(img, (0, 0), 14), (W, H), interpolation=cv2.INTER_LINEAR)
    fro = fro * 0.78 + 255 * 0.12 + FROSTN
    return sharp, fro

# ---------------- masks & glass panels ----------------
_M = {}
def rrmask(w, h, r):
    k = ("rr", w, h, r)
    if k not in _M:
        im = Image.new("L", (2 * w, 2 * h), 0)
        ImageDraw.Draw(im).rounded_rectangle([0, 0, 2 * w - 1, 2 * h - 1], radius=2 * r, fill=255)
        _M[k] = np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32) / 255
    return _M[k]
def rrring(w, h, r, th=2):
    k = ("ring", w, h, r, th)
    if k not in _M:
        im = Image.new("L", (2 * w, 2 * h), 0)
        ImageDraw.Draw(im).rounded_rectangle([1, 1, 2 * w - 2, 2 * h - 2], radius=2 * r, outline=255, width=2 * th)
        a = np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32) / 255
        yy = np.linspace(1.0, 0.35, h)[:, None]; _M[k] = a * yy
    return _M[k]

def glass(img, fro, x0, y0, x1, y1, r=44, a=1.0, tint=0.0, tcol=WHITE):
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1); w, h = x1 - x0, y1 - y0
    if a <= 0.01 or w < 4 or h < 4: return
    m = rrmask(w, h, min(r, h // 2, w // 2))
    # shadow
    k = ("sh", w, h, r)
    if k not in _M:
        pad = 60; s = np.zeros((h + 2 * pad, w + 2 * pad), np.float32); s[pad:pad + h, pad:pad + w] = m
        _M[k] = cv2.GaussianBlur(s, (0, 0), 22) * 0.45
    s = _M[k]; pad = 60; sy0, sx0 = y0 - pad + 18, x0 - pad
    Y0, X0, Y1, X1 = max(0, sy0), max(0, sx0), min(H, sy0 + s.shape[0]), min(W, sx0 + s.shape[1])
    img[Y0:Y1, X0:X1] *= (1 - s[Y0 - sy0:Y1 - sy0, X0 - sx0:X1 - sx0, None] * a)
    Y0, X0, Y1, X1 = max(0, y0), max(0, x0), min(H, y1), min(W, x1)
    mm = m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None] * a
    f = fro[Y0:Y1, X0:X1]
    sheen = np.linspace(14, 0, h, dtype=np.float32)[Y0 - y0:Y1 - y0, None, None]
    f = f + sheen
    if tint > 0: f = f * (1 - tint) + np.array(tcol, np.float32) * tint
    img[Y0:Y1, X0:X1] = img[Y0:Y1, X0:X1] * (1 - mm) + f * mm
    rg = rrring(w, h, min(r, h // 2, w // 2))[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None] * a * 0.55
    img[Y0:Y1, X0:X1] = img[Y0:Y1, X0:X1] * (1 - rg) + 255 * rg

# ---------------- text sprites ----------------
_SP = {}
def txt_spr(txt, kind, size, col, wgt=800, maxw=940, glow=0):
    key = (txt, kind, size, col, wgt, maxw, glow)
    if key not in _SP:
        s = size
        while font(kind, s, wgt).getlength(txt) > maxw and s > 20: s -= 2
        f = font(kind, s, wgt); pad = 20 + glow * 2
        tw = int(f.getlength(txt)) + 2 * pad; th = int(s * 1.35) + 2 * pad
        im = Image.new("L", (2 * tw, 2 * th), 0)
        ImageDraw.Draw(im).text((tw, th), txt, font=font(kind, 2 * s, wgt), fill=255, anchor="mm")
        a = np.asarray(im.resize((tw, th), Image.LANCZOS)).astype(np.float32) / 255
        rgb = np.ones((th, tw, 3), np.float32) * np.array(col, np.float32)
        g = cv2.GaussianBlur(a, (0, 0), glow) * 0.9 if glow else None
        sh = cv2.GaussianBlur(a, (0, 0), 6)
        _SP[key] = (rgb, a, g, sh, tw)
    return _SP[key]

def put(img, spr, cx, cy, a=1.0, sc=1.0, shadow=0.35):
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
    if g is not None: reg += rgb[sl] * g[sl][..., None] * 0.55 * a
    aa = al[sl][..., None] * a
    reg[:] = reg * (1 - aa) + rgb[sl] * aa

def title(img, txt, size, cx, cy, lt, at, col=WHITE, kind="S", wgt=800, maxw=940, glow=0, dur=0.3):
    u = seq(lt, at, dur)
    if u <= 0: return
    put(img, txt_spr(txt, kind, size, col, wgt, maxw, glow), cx, cy + 34 * (1 - eout(u)), a=min(1, u * 1.8), sc=0.94 + 0.06 * eout(u))

def rich(img, parts, size, cx, cy, lt, at, dur=0.3, gap=None):
    """One line of words with different colours: parts = [(text, col), ...]."""
    u = seq(lt, at, dur)
    if u <= 0: return
    sps = [txt_spr(p, "S", size, c) for p, c in parts]; gap = size * 0.28 if gap is None else gap
    ws = [s[4] - 40 for s in sps]; tot = sum(ws) + gap * (len(ws) - 1); x = cx - tot / 2
    for s, w_ in zip(sps, ws):
        put(img, s, x + w_ / 2, cy + 34 * (1 - eout(u)), a=min(1, u * 1.8), sc=0.94 + 0.06 * eout(u)); x += w_ + gap

def chip(img, fro, txt, cx, cy, col, lt, at, size=38, dot=True, a_=1.0):
    u = seq(lt, at, 0.25)
    if u <= 0: return
    sp = txt_spr(txt, "S", size, WHITE, 700); tw = sp[4] - 40
    w = int(tw + (78 if dot else 50)); h = int(size * 1.75); s = 0.85 + 0.15 * back(u)
    w2, h2 = int(w * s), int(h * s)
    glass(img, fro, cx - w2 / 2, cy - h2 / 2, cx + w2 / 2, cy + h2 / 2, r=h2 // 2, a=min(1, u * 2) * a_, tint=0.10, tcol=col)
    if dot:
        cv2.circle(img, (int(cx - w2 / 2 + 34 * s), int(cy)), int(11 * s), col, -1, cv2.LINE_AA)
        put(img, sp, cx + 14 * s, cy, a=min(1, u * 2) * a_, sc=s, shadow=0)
    else:
        put(img, sp, cx, cy, a=min(1, u * 2) * a_, sc=s, shadow=0)

def blend_layer(img, x0, y0, x1, y1, fn, alpha=1.0, mask=None):
    x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(x1)), min(H, int(y1))
    reg = img[y0:y1, x0:x1]; ov = reg.copy(); fn(ov, x0, y0)
    a = alpha if mask is None else mask[..., None] * alpha
    reg[:] = reg * (1 - a) + ov * a

def glowdot(img, x, y, r, col, g=1.0):
    R = int(r * 5); x0, y0 = int(x) - R, int(y) - R
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + 2 * R), min(H, y0 + 2 * R)
    if X1 <= X0 or Y1 <= Y0: return
    yy, xx = np.mgrid[Y0:Y1, X0:X1].astype(np.float32)
    d2 = (xx - x) ** 2 + (yy - y) ** 2
    img[Y0:Y1, X0:X1] += (np.exp(-d2 / (2 * (r * 1.8) ** 2)) * 0.9 * g)[..., None] * np.array(col, np.float32)
    cv2.circle(img, (int(x * 4), int(y * 4)), int(r * 4), col, -1, cv2.LINE_AA, 2)
    cv2.circle(img, (int(x * 4), int(y * 4)), int(r * 0.45 * 4), WHITE, -1, cv2.LINE_AA, 2)

def rings(img, x, y, ph0, n, r0, dr, a):
    R = int(r0 + dr + 8); x0, y0 = int(x) - R, int(y) - R
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + 2 * R), min(H, y0 + 2 * R)
    lay = np.zeros((Y1 - Y0, X1 - X0, 3), np.float32)
    for k_ in range(n):
        ph = (ph0 + k_ / n) % 1.0
        cv2.circle(lay, (int((x - X0) * 4), int((y - Y0) * 4)), int((r0 + dr * ph) * 4), tuple(c * (1 - ph) * a for c in GOLD), 14, cv2.LINE_AA, 2)
    img[Y0:Y1, X0:X1] += lay

# ---------------- beaker ----------------
def beaker(img, cx, cy, bw, bh, t, boil=1.0, freeze=0.3, steam=1.0, level=0.2, seed=1, rad=70):
    x0, y0 = int(cx - bw / 2), int(cy - bh / 2); x1, y1 = x0 + bw, y0 + bh
    k = ("bk", bw, bh, rad)
    if k not in _M:
        im = Image.new("L", (2 * bw, 2 * bh), 0); d = ImageDraw.Draw(im)
        d.rounded_rectangle([0, 0, 2 * bw - 1, 2 * bh - 1], radius=2 * rad, fill=255); d.rectangle([0, 0, 2 * bw - 1, 2 * rad], fill=255)
        _M[k] = np.asarray(im.resize((bw, bh), Image.LANCZOS)).astype(np.float32) / 255
    m = _M[k]
    yl = int(bh * level)
    ice_th = int((bh - yl) * 0.82 * freeze) + (10 if freeze > 0 else 0)
    # glass back tint
    reg = img[y0:y1, x0:x1]; reg += (m * 14)[..., None]
    # liquid
    yy = np.arange(bh, dtype=np.float32)[:, None]
    lq = ((yy >= yl).astype(np.float32) * m)
    gcol = (np.array((96, 170, 255), np.float32) * (1 - (yy - yl) / bh)[..., None] + np.array((36, 70, 190), np.float32) * ((yy - yl) / bh)[..., None])
    reg[:] = reg * (1 - lq[..., None] * 0.62) + gcol * lq[..., None] * 0.62
    # bubbles (inside liquid, below the ice)
    rb = np.random.default_rng(seed); nb = int(34 * boil)
    def bub(ov, ox, oy):
        for i in range(34):
            if i >= nb: break
            bx = rb.uniform(30, bw - 30); sp = rb.uniform(160, 340); ph = rb.uniform(0, 10); r = rb.uniform(5, 15)
            span = (bh - 30) - (yl + ice_th + 12)
            if span < 20: continue
            yb = (bh - 30) - ((t * sp + ph * 97) % span)
            xb = bx + 7 * math.sin(t * 6 + ph)
            rr = r * (0.6 + 0.4 * (1 - (yb - yl) / bh))
            cv2.circle(ov, (int(xb * 4), int(yb * 4)), int(rr * 4), (235, 248, 255), 3, cv2.LINE_AA, 2)
            cv2.circle(ov, (int((xb - rr * 0.35) * 4), int((yb - rr * 0.35) * 4)), int(max(1, rr * 0.22) * 4), WHITE, -1, cv2.LINE_AA, 2)
    if nb: blend_layer(img, x0, y0, x1, y1, bub, 0.85, lq * (yy >= yl + ice_th).astype(np.float32))
    # ice slab with jagged underside + facets
    if freeze > 0:
        ri = np.random.default_rng(seed + 7); n = 14
        xs = np.linspace(0, bw, n); jag = ri.uniform(-0.35, 0.35, n) * max(14, ice_th * 0.5)
        top = yl - 8
        poly = [(0, top)] + [(xs[i], yl + ice_th + jag[i]) for i in range(n)] + [(bw, top)]
        def ice(ov, ox, oy):
            pts = np.array([[int(px * 4), int(py * 4)] for px, py in poly], np.int32)
            cv2.fillPoly(ov, [pts], (176, 236, 255), cv2.LINE_AA, 2)
            for i in range(1, n - 1, 2):
                p = (int(xs[i] * 4), int((yl + ice_th + jag[i]) * 4)); q = (int((xs[i] + bw / n * 1.4) * 4), int(top * 4))
                cv2.line(ov, p, q, (230, 250, 255), 6, cv2.LINE_AA, 2)
            cv2.line(ov, (0, int(top * 4)), (bw * 4, int(top * 4)), WHITE, 12, cv2.LINE_AA, 2)
        blend_layer(img, x0, y0, x1, y1, ice, 0.88, m)
    else:
        cv2.line(img, (x0 + 4, y0 + yl), (x1 - 4, y0 + yl), (190, 225, 255), 3, cv2.LINE_AA)
    # glass outline + highlight
    reg = img[y0:y1, x0:x1]
    hl = np.zeros((bh, bw), np.float32); cv2.rectangle(hl, (22, 30), (40, bh - rad), 1.0, -1); hl = cv2.GaussianBlur(hl, (0, 0), 4) * m
    reg += hl[..., None] * 60
    pts = [(x0, y0 - 6)] + [(x0 + rad - rad * math.cos(math.radians(a)), y1 - rad + rad * math.sin(math.radians(a))) for a in range(0, 91, 6)]
    pts += [(x1 - rad + rad * math.cos(math.radians(a)), y1 - rad + rad * math.sin(math.radians(a))) for a in range(90, -1, -6)] + [(x1, y0 - 6)]
    arr = np.array([[int(px * 4), int(py * 4)] for px, py in pts], np.int32)
    cv2.polylines(img, [arr], False, WHITE, 20, cv2.LINE_AA, 2)
    cv2.line(img, (int((x0 - 18) * 4), int((y0 - 10) * 4)), (int(x0 * 4), int((y0 - 6) * 4)), WHITE, 20, cv2.LINE_AA, 2)
    cv2.line(img, (int(x1 * 4), int((y0 - 6) * 4)), (int((x1 + 18) * 4), int((y0 - 10) * 4)), WHITE, 20, cv2.LINE_AA, 2)
    # steam wisps
    if steam > 0:
        def st(ov, ox, oy):
            for j in range(4):
                bx = cx - bw * 0.3 + j * bw * 0.2; ph = j * 1.7
                pts = []
                for k_ in range(26):
                    v = k_ / 25; yv = y0 + yl * 0.4 - v * 230 - ((t * 60 + j * 40) % 50)
                    pts.append((int((bx + 22 * math.sin(v * 7 + t * 3 + ph) * v - ox) * 4), int((yv - oy) * 4)))
                cv2.polylines(ov, [np.array(pts, np.int32)], False, (255, 196, 178), 18, cv2.LINE_AA, 2)
        sy0 = y0 - 300; blend_layer(img, x0 - 40, sy0, x1 + 40, y0 + yl, st, 0.42 * steam,
                                    np.clip((np.arange(y0 + yl - sy0)[:, None] - 20) / 260.0, 0, 1) * np.ones((1, bw + 80)))

# ---------------- phase diagram ----------------
PX0, PX1, PY0, PY1 = 196, 950, 648, 1328
def bez(p0, p1, p2, n=40):
    return [((1 - s) ** 2 * p0[0] + 2 * (1 - s) * s * p1[0] + s * s * p2[0], (1 - s) ** 2 * p0[1] + 2 * (1 - s) * s * p1[1] + s * s * p2[1]) for s in np.linspace(0, 1, n)]
TPn = (0.37, 0.64); CPn = (0.90, 0.17)
SUB = bez((0.0, 0.995), (0.24, 0.93), TPn)
MELT = bez(TPn, (0.345, 0.30), (0.315, 0.0))
VAPC = bez(TPn, (0.68, 0.56), CPn)
ROOM = (0.62, 0.30)

def tr_(p, z, foc):
    sx = PX0 + p[0] * (PX1 - PX0); sy = PY0 + p[1] * (PY1 - PY0)
    fx = PX0 + foc[0] * (PX1 - PX0); fy = PY0 + foc[1] * (PY1 - PY0)
    return (fx + (sx - fx) * z, fy + (sy - fy) * z)

def dot_path(t):
    """Normalized position of the state dot (global time)."""
    mp, pu, tp = SC["map"], SC["pump"], SC["triple"]
    p = ROOM
    # pump: straight down at room temperature until just past the boiling curve
    yb = None
    for (u_, v_) in VAPC:
        if u_ >= ROOM[0]: yb = v_; break
    a = pu["_s"] + 0.2; b = pu["_s"] + kw(pu, "normal") + 0.2
    u = ease((t - a) / max(0.3, b - a)) if t > a else 0
    p = (ROOM[0], ROOM[1] + (yb + 0.05 - ROOM[1]) * u)
    # triple: slide along the curve down to the triple point
    a2 = tp["_s"] + 0.05; b2 = tp["_s"] + kw(tp, "°C") + 0.1
    if t > a2:
        s = ease((t - a2) / max(0.3, b2 - a2))
        # path: from the pumped point, onto the curve, then along it to TP
        idx = [i for i, (u_, v_) in enumerate(VAPC) if u_ <= ROOM[0]]
        path = [p] + [VAPC[i] for i in reversed(idx)]
        L = [0.0]
        for i in range(1, len(path)): L.append(L[-1] + math.dist(path[i], path[i - 1]))
        target = s * L[-1]
        for i in range(1, len(path)):
            if L[i] >= target:
                f = (target - L[i - 1]) / max(1e-6, L[i] - L[i - 1])
                p = (path[i - 1][0] + (path[i][0] - path[i - 1][0]) * f, path[i - 1][1] + (path[i][1] - path[i - 1][1]) * f); break
        else: p = path[-1]
    return p

def zoom_at(t):
    tp = SC["triple"]
    if t < tp["_s"]: return 1.0
    a = tp["_s"] + kw(tp, "°C") + 0.1
    return 1.0 + 0.75 * ease((t - a) / 0.8) * (1 - ease((t - tp["_se"] + 0.25) / 0.3) if t > tp["_se"] - 0.25 else 1)

def diagram(img, fro, t, lt_map):
    glass(img, fro, 70, 560, 1010, 1450, r=48, tint=0.04)
    z = zoom_at(t); foc = TPn
    T = lambda p: tr_(p, z, foc)
    draw_u = seq(lt_map, 0.0, 1.1)
    # regions
    def regions(ov, ox, oy):
        def P(pl): return np.array([[int((x - ox) * 4), int((y - oy) * 4)] for x, y in (T(p) for p in pl)], np.int32)
        solid = [(0, 0)] + list(reversed(MELT)) + list(reversed(SUB)) + [(0, 1)]
        liquid = list(MELT) + [(1, 0), (1, 0.12)] + list(reversed(VAPC))
        gas = list(SUB) + list(VAPC) + [(1, 0.12), (1, 1), (0, 1)]
        cv2.fillPoly(ov, [P(solid)], ICE, cv2.LINE_AA, 2); cv2.fillPoly(ov, [P(liquid)], WATER, cv2.LINE_AA, 2)
        cv2.fillPoly(ov, [P(gas)], VAP, cv2.LINE_AA, 2)
    blend_layer(img, PX0, PY0, PX1, PY1, regions, 0.30 * seq(lt_map, 0.2, 0.6))
    # curves (clipped to the plot)
    def curves(ov, ox, oy):
        for cv_ in (SUB, MELT, VAPC):
            n = max(2, int(len(cv_) * draw_u))
            pts = np.array([[int((x - ox) * 4), int((y - oy) * 4)] for x, y in (T(p) for p in cv_[:n])], np.int32)
            cv2.polylines(ov, [pts], False, WHITE, 24, cv2.LINE_AA, 2)
    blend_layer(img, PX0, PY0, PX1, PY1, curves, 0.95)
    # axes
    cv2.line(img, (PX0, PY1), (PX1 + 10, PY1), MUTED, 3, cv2.LINE_AA); cv2.line(img, (PX0, PY1), (PX0, PY0 - 10), MUTED, 3, cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([[PX1 + 24, PY1], [PX1 + 6, PY1 - 10], [PX1 + 6, PY1 + 10]], np.int32)], MUTED, cv2.LINE_AA)
    cv2.fillPoly(img, [np.array([[PX0, PY0 - 24], [PX0 - 10, PY0 - 6], [PX0 + 10, PY0 - 6]], np.int32)], MUTED, cv2.LINE_AA)
    put(img, txt_spr("TEMPERATURE", "M", 30, MUTED, 600), (PX0 + PX1) / 2, PY1 + 52, shadow=0)
    sp = txt_spr("PRESSURE", "M", 30, MUTED, 600); rgb, al, g, sh, tw = sp
    rot = (np.rot90(rgb).copy(), np.rot90(al).copy(), None, np.rot90(sh).copy(), tw)
    put(img, rot, PX0 - 58, (PY0 + PY1) / 2, shadow=0)
    # region labels
    la = seq(lt_map, 0.5, 0.4)
    if la > 0:
        for txt, p, col in (("SOLID", (0.14, 0.38), ICE), ("LIQUID", (0.56, 0.07), (150, 190, 255)), ("GAS", (0.70, 0.80), VAP)):
            x, y = T(p)
            if PX0 + 60 < x < PX1 - 60 and PY0 + 30 < y < PY1 - 30:
                put(img, txt_spr(txt, "S", 44, col, 800), x, y, a=la, shadow=0.5)
    # triple point marker
    tx, ty = T(TPn); tpa = seq(t - SC["triple"]["_s"], kw(SC["triple"], "°C"), 0.3) if t > SC["triple"]["_s"] else 0
    if tpa > 0:
        rings(img, tx, ty, t * 0.9, 3, 20, 90, tpa)
        glowdot(img, tx, ty, 18, GOLD, tpa)
    # state dot
    if t >= SC["map"]["_s"] + kw(SC["map"], "temperature") - 0.1:
        dp = dot_path(t); x, y = T(dp)
        glowdot(img, x, y, 15, WHITE, 0.8)

# ---------------- scenes ----------------
def s_hook(img, fro, lt, t, ln):
    rich(img, [("Boil", VAP), ("AND", WHITE), ("freeze", ICE)], 112, 540, 238, lt, -1)
    title(img, "at the same time.", 84, 540, 372, lt, -1)
    glass(img, fro, 60, 500, 1020, 1450, r=48, tint=0.04)
    beaker(img, 540, 1080, 380, 540, t, boil=1.0, freeze=0.28, steam=1.0, seed=3)
    cv2.line(img, (300, 1290), (420, 1230), WHITE, 3, cv2.LINE_AA); cv2.circle(img, (420, 1230), 7, WHITE, -1, cv2.LINE_AA)
    cv2.line(img, (800, 655), (690, 900), WHITE, 3, cv2.LINE_AA); cv2.circle(img, (690, 900), 7, WHITE, -1, cv2.LINE_AA)
    chip(img, fro, "BOILING", 215, 1320, VAP, lt, -1)
    chip(img, fro, "FREEZING", 830, 630, ICE, lt, -1)

def s_tease(img, fro, lt, t, ln):
    title(img, "Not even hot.", 120, 540, 300, lt, 0.0)
    glass(img, fro, 60, 500, 1020, 1450, r=48, tint=0.04)
    u = ease(seq(lt, 0.15, 0.9)); val = 100 - (100 - 0.01) * u
    put(img, txt_spr("WATER TEMPERATURE", "M", 34, MUTED, 600), 540, 640, shadow=0)
    put(img, txt_spr(f"{val:6.2f}°C".strip(), "M", 176, ICE if u > 0.6 else VAP, 800, glow=14), 540, 800)
    # thermometer bar
    x0, x1, y = 150, 930, 1010
    cv2.line(img, (x0, y), (x1, y), (90, 104, 140), 18, cv2.LINE_AA)
    xm = x0 + (x1 - x0) * (val / 100)
    g = np.linspace(0, 1, max(2, int(xm - x0)))[:, None] * np.array(VAP, np.float32) + (1 - np.linspace(0, 1, max(2, int(xm - x0)))[:, None]) * np.array(ICE, np.float32)
    img[y - 9:y + 9, x0:x0 + g.shape[0]] = g[None]
    cv2.circle(img, (int(xm), y), 22, WHITE, -1, cv2.LINE_AA)
    for v_, lab in ((0, "0°"), (100, "100°")):
        put(img, txt_spr(lab, "M", 30, MUTED, 600), x0 + (x1 - x0) * v_ / 100, y + 54, shadow=0)
    put(img, txt_spr("(ice-cold)", "S", 40, MUTED, 500), 540, 1140, a=seq(lt, 1.0, 0.3), shadow=0)
    chip(img, fro, "WAIT FOR THE END", 540, 1300, GOLD, lt, kw(ln, "Wait") - 0.05, size=40)

def s_map(img, fro, lt, t, ln):
    title(img, "It's a map.", 120, 540, 250, lt, 0.0)
    rich(img, [("temperature", VAP), ("×", WHITE), ("pressure", ICE)], 64, 540, 400, lt, kw(ln, "temperature") - 0.1)
    diagram(img, fro, t, lt)
    if t >= ln["_s"] + kw(ln, "temperature") - 0.1:
        x, y = tr_(ROOM, 1, TPn)
        chip(img, fro, "ROOM TEMP · 1 ATM", x + 20, y + 72, WHITE, lt, kw(ln, "temperature"), size=30)

def s_pump(img, fro, lt, t, ln):
    title(img, "Pump the air out.", 108, 540, 250, lt, 0.0)
    u = ease(seq(lt, 0.2, kw(ln, "normal")))
    pa = 101325 * (1 - u) + 611.657 * u
    txt = f"{pa:,.0f} Pa".replace(",", " ")
    put(img, txt_spr(txt, "M", 74, ICE, 800, glow=10), 540, 400)
    diagram(img, fro, t, 9.0)
    x, y = tr_(dot_path(t), 1, TPn)
    chip(img, fro, "0.6% of normal air pressure", 540, 486, ICE, lt, kw(ln, "0.6%"), size=34)
    if t > ln["_s"] + kw(ln, "normal") + 0.1:
        chip(img, fro, "IT BOILS!", x, y + 80, VAP, lt, kw(ln, "normal") + 0.15, size=36)

def s_triple(img, fro, lt, t, ln):
    title(img, "The triple point.", 108, 540, 250, lt, 0.0, col=GOLD)
    put(img, txt_spr("0.01 °C  ·  611.657 Pa", "M", 52, WHITE, 700), 540, 400, a=seq(lt, kw(ln, "°C"), 0.3))
    diagram(img, fro, t, 9.0)
    tx, ty = tr_(TPn, zoom_at(t), TPn)
    for word, txt, col, dx, dy in (("ice", "ICE", ICE, -210, -150), ("water", "WATER", (150, 190, 255), 210, -150), ("vapor", "VAPOR", VAP, 160, 160)):
        a = kw(ln, word)
        u = eout(seq(lt, a - 0.05, 0.35))
        if u > 0:
            cx, cy = tx + dx * u, ty + dy * u
            cv2.line(img, (int(tx), int(ty)), (int(cx), int(cy)), WHITE, 2, cv2.LINE_AA)
            chip(img, fro, txt, cx, cy, col, lt, a - 0.05, size=40)

def s_jar(img, fro, lt, t, ln):
    title(img, "Boiling itself to ice.", 96, 540, 250, lt, 0.0)
    glass(img, fro, 60, 470, 1020, 1450, r=48, tint=0.04)
    fz = ease(seq(lt, kw(ln, "cools") - 0.3, 1.1))
    # bell jar dome
    cx, base = 520, 1300
    dome = []
    for a in range(0, 181, 6):
        r_ = math.radians(a); dome.append((cx - 300 * math.cos(r_), 820 - 230 * math.sin(r_)))
    pts = [(cx - 300, base)] + dome + [(cx + 300, base)]
    arr = np.array([[int(x * 4), int(y * 4)] for x, y in pts], np.int32)
    def fill(ov, ox, oy):
        cv2.fillPoly(ov, [np.array([[int((x - ox) * 4), int((y - oy) * 4)] for x, y in pts], np.int32)], (200, 225, 255), cv2.LINE_AA, 2)
    blend_layer(img, cx - 310, 580, cx + 310, base + 2, fill, 0.07)
    cv2.polylines(img, [arr], False, WHITE, 16, cv2.LINE_AA, 2)
    cv2.circle(img, (cx * 4, 568 * 4), 16 * 4, WHITE, 10, cv2.LINE_AA, 2)
    hl = np.array([[int((cx - 250 + 40 * math.sin(v)) * 4), int((1150 - 420 * v) * 4)] for v in np.linspace(0, 1, 20)], np.int32)
    blend_layer(img, cx - 260, 700, cx - 180, 1160, lambda ov, ox, oy: cv2.polylines(ov, [hl - np.array([ox * 4, oy * 4], np.int32)], False, WHITE, 40, cv2.LINE_AA, 2), 0.25)
    # base plate and hose
    cv2.rectangle(img, (cx - 360, base), (cx + 360, base + 28), (200, 212, 236), -1, cv2.LINE_AA)
    cv2.rectangle(img, (cx - 360, base + 28), (cx + 360, base + 38), (120, 132, 160), -1, cv2.LINE_AA)
    hose = np.array([[int(x * 4), int(y * 4)] for x, y in [(cx + 200, base + 38), (cx + 200, base + 80), (cx + 300, base + 90), (990, base + 90)]], np.int32)
    cv2.polylines(img, [hose], False, (150, 164, 196), 56, cv2.LINE_AA, 2)
    put(img, txt_spr("PUMP →", "M", 30, MUTED, 600), 900, base + 130, shadow=0)
    # escaping air molecules
    rm = np.random.default_rng(5)
    for i in range(22):
        px, py, sp = rm.uniform(cx - 260, cx + 260), rm.uniform(640, 1240), rm.uniform(0.6, 1.4)
        k_ = ((t * 0.25 * sp + i / 22) % 1.0)
        x = px + (cx + 200 - px) * k_; y = py + (base - py) * k_
        if k_ < 0.95: cv2.circle(img, (int(x), int(y)), 6, MUTED, -1, cv2.LINE_AA)
    beaker(img, cx, 1140, 300, 300, t, boil=1.0 - 0.55 * fz, freeze=0.05 + 0.9 * fz, steam=0.6 * (1 - fz), level=0.22, seed=9, rad=50)
    temp = 22 - 22 * ease(seq(lt, 0.2, kw(ln, "ice") - 0.2))
    chip(img, fro, f"{temp:4.1f} °C".strip(), 850, 640, ICE if fz > 0.5 else VAP, lt, 0.1, size=40)
    chip(img, fro, "STILL BUBBLING", 830, 1060, VAP, lt, kw(ln, "ice") - 0.1, size=30)

def s_kelvin(img, fro, lt, t, ln):
    title(img, "It defined the kelvin.", 96, 540, 250, lt, 0.0)
    glass(img, fro, 60, 470, 1020, 1450, r=48, tint=0.04)
    put(img, txt_spr("273.16 K", "M", 150, GOLD, 800, glow=16), 540, 610, a=seq(lt, 0.1, 0.3))
    put(img, txt_spr("= the triple point of water", "S", 40, MUTED, 600), 540, 715, a=seq(lt, 0.3, 0.3), shadow=0)
    # triple-point cell
    cx, top, bot, cw = 400, 800, 1390, 210
    x0, x1 = cx - cw // 2, cx + cw // 2
    m = rrmask(cw, bot - top, 60)
    reg = img[top:bot, x0:x1]
    yy = np.arange(bot - top)[:, None].astype(np.float32)
    lq = (yy > 70).astype(np.float32) * m
    reg[:] = reg * (1 - lq[..., None] * 0.55) + np.array((50, 100, 230), np.float32) * lq[..., None] * 0.55
    # ice mantle around the central well
    def mantle(ov, ox, oy):
        pts = []
        for v in np.linspace(0, 1, 30): pts.append((cx - 62 - 10 * math.sin(v * 9 + 1) - ox, top + 90 + v * 420 - oy))
        for v in np.linspace(1, 0, 30): pts.append((cx + 62 + 10 * math.sin(v * 8) - ox, top + 90 + v * 420 - oy))
        cv2.fillPoly(ov, [np.array([[int(x * 4), int(y * 4)] for x, y in pts], np.int32)], (196, 240, 255), cv2.LINE_AA, 2)
    blend_layer(img, x0, top, x1, bot, mantle, 0.85)
    cv2.rectangle(img, (cx - 26, top - 30), (cx + 26, top + 470), (40, 60, 120), -1, cv2.LINE_AA)
    cv2.rectangle(img, (cx - 26, top - 30), (cx + 26, top + 470), WHITE, 3, cv2.LINE_AA)
    pts = [(x0, top)] + [(x0 + 60 - 60 * math.cos(math.radians(a)), bot - 60 + 60 * math.sin(math.radians(a))) for a in range(0, 91, 6)]
    pts += [(x1 - 60 + 60 * math.cos(math.radians(a)), bot - 60 + 60 * math.sin(math.radians(a))) for a in range(90, -1, -6)] + [(x1, top)]
    cv2.polylines(img, [np.array([[int(x * 4), int(y * 4)] for x, y in pts], np.int32)], False, WHITE, 18, cv2.LINE_AA, 2)
    cv2.line(img, (x0 * 4, top * 4), ((cx - 26) * 4, top * 4), WHITE, 18, cv2.LINE_AA, 2)
    cv2.line(img, ((cx + 26) * 4, top * 4), (x1 * 4, top * 4), WHITE, 18, cv2.LINE_AA, 2)
    # labels
    for txt, y, col in (("VAPOR", 835, VAP), ("ICE", 1050, ICE), ("WATER", 1300, (150, 190, 255))):
        cv2.line(img, (x1 - 20, y), (x1 + 60, y), WHITE, 2, cv2.LINE_AA)
        put(img, txt_spr(txt, "M", 34, col, 700), x1 + 60 + txt_spr(txt, "M", 34, col, 700)[4] / 2 - 10, y, shadow=0)
    # stamp chip
    u = seq(lt, kw(ln, "until") - 0.05, 0.25)
    if u > 0:
        chip(img, fro, "UNTIL 2019", 760, 1280, GOLD, lt, kw(ln, "until") - 0.05, size=50)

def s_end(img, fro, lt, t, ln):
    t_its = wt(ln, 2) - 0.03
    title(img, "Sounds fake?", 120, 540, 260, lt, 0.0)
    title(img, "It's true.", 120, 540, 400, lt, t_its, col=GOLD)
    glass(img, fro, 120, 720, 960, 1240, r=60, tint=0.04)
    u = ease(seq(lt, t_its, 0.35))
    tx0, tx1, ty = 250, 830, 980
    th = 150
    tr = rrmask(tx1 - tx0, th, th // 2)
    reg = img[ty - th // 2:ty + th // 2, tx0:tx1]
    base = np.array((34, 40, 70), np.float32)
    xs = np.linspace(0, 1, tx1 - tx0)[None, :, None]
    grad = np.where(xs < 0.5, np.array(ICE, np.float32) * (1 - xs * 2) + np.array(WATER, np.float32) * xs * 2,
                    np.array(WATER, np.float32) * (2 - xs * 2) + np.array(VAP, np.float32) * (xs * 2 - 1))
    kx = tx0 + th / 2 + (tx1 - tx0 - th) * u
    fillm = (np.arange(tx1 - tx0)[None, :] < (kx - tx0)).astype(np.float32)
    col = base * (1 - fillm[..., None]) + grad * fillm[..., None]
    reg[:] = reg * (1 - tr[..., None]) + col * tr[..., None]
    img[ty - th // 2:ty + th // 2, tx0:tx1] += rrring(tx1 - tx0, th, th // 2, 3)[..., None] * 140
    put(img, txt_spr("FAKE", "S", 52, WHITE, 800), tx0 + 150 + 300 * 0, ty - 150, a=1 - 0.6 * u)
    put(img, txt_spr("TRUE", "S", 52, GOLD, 800), tx1 - 150, ty - 150, a=0.4 + 0.6 * u)
    glowdot(img, kx, ty, 52, GOLD, 0.7 + 0.5 * u)
    if u > 0.9:
        rings(img, kx, ty, (lt - t_its) * 1.2, 2, 60, 120, 1.0)
    title(img, "Follow for more.", 60, 540, 1160, lt, wt(ln, 4) - 0.05, col=MUTED)
SCN = {"hook": s_hook, "tease": s_tease, "map": s_map, "pump": s_pump, "triple": s_triple, "jar": s_jar, "kelvin": s_kelvin, "end": s_end}
DIAG = {"map", "pump", "triple"}

# ---------------- music ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(99)
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def bell(at, m_, g=0.05, dur=1.6):
    x = np.arange(int(dur * SR)) / SR; f = mf(m_)
    s = np.sin(2 * np.pi * f * x) * np.exp(-x * 2.4) + 0.35 * np.sin(2 * np.pi * f * 2.76 * x) * np.exp(-x * 6) + 0.15 * np.sin(2 * np.pi * f * 5.4 * x) * np.exp(-x * 11)
    place(music, at, (s * np.minimum(1, x * 400)).astype(np.float32), g)
def pad(at, ms, dur, g=0.02):
    x = np.arange(int(dur * SR)) / SR
    s = sum(np.sin(2 * np.pi * mf(m_) * x + 0.3 * np.sin(2 * np.pi * 0.3 * x)) + 0.5 * np.sin(2 * np.pi * mf(m_) * 1.003 * x) for m_ in ms)
    env = np.minimum(1, x / 0.5) * np.minimum(1, (dur - x) / 0.6)
    place(music, at, (s * env).astype(np.float32), g)
def bloop(at, g=0.05):
    x = np.arange(int(0.09 * SR)) / SR; f = 300 + 900 * x / 0.09 + rngm.uniform(-80, 80)
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * x / 0.09)
    place(music, at, s.astype(np.float32), g)
def crackle(at, g=0.05):
    x = np.arange(int(0.03 * SR)) / SR
    s = rngm.normal(0, 1, len(x)) * np.exp(-x * 300); s = s - np.convolve(s, np.ones(4) / 4, mode="same")
    place(music, at, s.astype(np.float32), g)
def tink(at, g=0.08):
    for f, d in ((2637, 7), (3951, 10), (5274, 14)):
        x = np.arange(int(0.5 * SR)) / SR; place(music, at, (np.sin(2 * np.pi * f * x) * np.exp(-x * d)).astype(np.float32), g / 2)
def kick(at, g=0.12):
    x = np.arange(int(0.25 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (48 + 70 * np.exp(-x * 30)) * x) * np.exp(-x * 14)).astype(np.float32), g)
BPM = 100; Q = 60 / BPM
CHORDS = [[52, 59, 64, 68], [49, 56, 61, 64], [45, 52, 57, 61], [47, 54, 59, 63]]  # E  C#m  A  B
ARP = [[64, 68, 71, 76], [61, 64, 68, 73], [57, 61, 64, 69], [59, 63, 66, 71]]
b = 0
while b * Q * 4 < total:
    c = b % 4; pad(b * Q * 4, CHORDS[c], Q * 4 + 0.5, 0.012)
    for j in range(8):
        tj = b * Q * 4 + j * Q / 2
        if tj < total - 0.3: bell(tj, ARP[c][(j * 3) % 4] + (12 if j == 7 else 0), 0.028 if j % 2 == 0 else 0.02)
    for j in range(4):
        if b * Q * 4 + j * Q < total: kick(b * Q * 4 + j * Q, 0.06 if j % 2 == 0 else 0.035)
    b += 1
hook_hit(music, 0.3)
# bubbles in boiling scenes
for typ in ("hook", "jar"):
    ln = SC[typ]; a = 0.0 if typ == "hook" else ln["_s"]; e = ln["_se"]
    tt = a
    while tt < e:
        bloop(tt, 0.035 if typ == "hook" else 0.03); tt += rngm.exponential(0.11)
pu = SC["pump"]; tt = pu["_s"] + kw(pu, "normal") + 0.15
while tt < pu["_se"]: bloop(tt, 0.03); tt += rngm.exponential(0.12)
jr = SC["jar"]; tt = jr["_s"] + kw(jr, "cools") - 0.2
while tt < jr["_se"]: crackle(tt, 0.06); tt += rngm.exponential(0.05)
for i, ln in enumerate(LINES):
    if i > 0: whoosh(music, ln["_s"], 0.08, 0.3); tink(ln["_s"], 0.07)
tpl = SC["triple"]
for j, m_ in enumerate((76, 80, 83, 88)): bell(tpl["_s"] + kw(tpl, "°C") + 0.1 + j * 0.08, m_, 0.05)
en = SC["end"]; c0 = en["_s"] + wt(en, 2)
for j, m_ in enumerate((64, 68, 71, 76, 80)): bell(c0 + j * 0.06, m_, 0.06)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
_CW = {}
def cap_word(wd, size):
    k = (wd, size)
    if k not in _CW:
        f = font("S", size, 800); tw = f.getlength(wd); pad = 12
        im = Image.new("L", (int(tw + 2 * pad), int(size * 1.5 + 2 * pad)), 0)
        ImageDraw.Draw(im).text((pad, pad + size * 0.75), wd, font=f, fill=255, anchor="lm")
        _CW[k] = (np.asarray(im).astype(np.float32) / 255, int(tw), pad)
    return _CW[k]
def caption(img, fro, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 80
    def width(sz): return sum(cap_word(w_, sz)[1] for w_ in ws) + 22 * (len(ws) - 1)
    while width(size) > 900 and size > 48: size -= 4
    tw = width(size)
    glass(img, fro, (W - tw) / 2 - 44, CAP_Y - size * 0.85, (W + tw) / 2 + 44, CAP_Y + size * 0.85, r=int(size * 0.85), tint=0.5, tcol=(14, 16, 34))
    x = (W - tw) / 2
    for i, w_ in zip(g, ws):
        m, tw_, pad = cap_word(w_, size); act = words[i][1] <= t < words[i][2]
        h, w = m.shape; x0, y0 = int(x - pad), int(CAP_Y - h / 2)
        col = np.array(GOLD if act else WHITE, np.float32)
        img[y0:y0 + h, x0:x0 + w] = img[y0:y0 + h, x0:x0 + w] * (1 - m[..., None]) + col * m[..., None]
        x += tw_ + 22

# ---------------- frame ----------------
TR = 0.34
def scene_img(ln, lt, t, sharp, fro):
    img = sharp.copy(); SCN[ln["scene"]["type"]](img, fro, lt, t, ln); return img
def soft(img, s):
    sm = cv2.resize(img, (LW, LH), interpolation=cv2.INTER_AREA); sm = cv2.GaussianBlur(sm, (0, 0), s)
    return cv2.resize(sm, (W, H), interpolation=cv2.INTER_LINEAR)
def frame_img(t, fi):
    sharp, fro = backdrop(t)
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    img = scene_img(ln, lt, t, sharp, fro)
    if i > 0 and lt < TR:
        prev = LINES[i - 1]; old = scene_img(prev, prev["_se"] - prev["_s"] + lt, t, sharp, fro)
        u = ease(lt / TR)
        if prev["scene"]["type"] in DIAG and ln["scene"]["type"] in DIAG:
            img = old * (1 - u) + img * u
        else:
            k = math.sin(math.pi * u)
            ob = old * (1 - min(1, u * 1.6)) + soft(old, 6) * min(1, u * 1.6)
            nb = img * u + soft(img, 6) * (1 - u)
            img = ob * (1 - u) + nb * u + 18 * k
    caption(img, fro, t)
    # progress bar
    x1 = int(60 + 960 * min(1.0, t / total))
    img[1884:1892, 60:1020] = img[1884:1892, 60:1020] * 0.6 + 40
    if x1 > 60:
        xs = np.linspace(0, 1, x1 - 60)[:, None]
        g = np.where(xs < 0.5, np.array(ICE) * (1 - xs * 2) + np.array(WATER) * xs * 2, np.array(WATER) * (2 - xs * 2) + np.array(VAP) * (xs * 2 - 1))
        img[1884:1892, 60:x1] = g[None]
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
