"""Day 102 — LIVE VIEW style (Catatumbo: the lake struck by lightning almost every night).
The whole frame is the rear screen of a mirrorless camera shooting a LONG-EXPOSURE NIGHT PHOTO of Lake Maracaibo,
deliberately unlike day 20's neon-tube storm and day 92's abstract light painting: a photographic scene, not a drawing.
- Sky: violet long-exposure night (ink → violet → magenta haze over the horizon), a procedural storm-cloud bank
  (fbm density, ragged base) and a distant Andes ridge. Every flash lights the clouds from inside/below with a
  horizontal falloff around the strike (precomputed 'lit' layer, mixed per frame).
- Lightning: midpoint-displacement bolts with side branches + intra-cloud crawlers; cool white core, violet glow
  (quarter-res blur). LONG EXPOSURE: each bolt leaves a faint residue in the frame, so the picture builds up.
- Lake: the sky (with bolts, stilt huts and the ship) is mirrored into the water every frame through a rippling
  remap (ripples grow toward the camera), streak texture, blue tint, glints.
- Stilt huts on the water with warm window lights; an original sailing sloop silhouette.
- Camera UI on top: M / shutter / F / ISO readouts, battery, flash counter with bolt glyph, BULB timer with
  blinking red dot, focus brackets; DM Mono for the UI.
- Titles: Bricolage Grotesque ExtraBold (white) + Instrument Serif Italic accents in electric yellow, with a dark
  soft halo for contrast over flashes; they 'develop' in (fade + rise + brightness overshoot).
- Cuts: focal-plane shutter — a black curtain runs down over the old frame, the second curtain runs down revealing
  the next exposure; double shutter click; image number ticks up.
- Captions: Bricolage ExtraBold on a dark violet pill, active word yellow. Progress: thin exposure bar, yellow.
- Ending: camera menu toggle FAKE | TRUE, a bolt hits the knob which slides to TRUE and floods the track yellow.
Music: original A-minor night pad (Am F C G) + soft marimba-like plucks, distant thunder rolls, cracks, shutter clicks.
Usage: python3 engine/styles/day102_liveview.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

HZ = 1090                                   # horizon row
WHITE = np.array((246, 242, 255), np.float32)
YEL = np.array((255, 226, 84), np.float32)
INKV = np.array((18, 10, 38), np.float32)
COOL = np.array((120, 210, 255), np.float32)
WARM = np.array((255, 158, 72), np.float32)
REDD = np.array((255, 60, 60), np.float32)
GLOW = np.array((170, 130, 255), np.float32)

_F = {}
def font(kind, s, wgt=800):
    k = (kind, int(s), wgt)
    if k not in _F:
        if kind == "B":
            f = ImageFont.truetype(f"{FONTS}/BricolageGrotesque-VF.ttf", int(s)); f.set_variation_by_axes([96, wgt, 100])
        elif kind == "I": f = ImageFont.truetype(f"{FONTS}/InstrumentSerif-Italic.ttf", int(s))
        else: f = ImageFont.truetype(f"{FONTS}/DMMono-Medium.ttf", int(s))
        _F[k] = f
    return _F[k]

LINES = spec["lines"]
voice, words, total = narrate(spec, lead=0.08)
SC = {ln["scene"]["type"]: ln for ln in LINES}
def wt(ln, k): return words[min(ln["_w0"] + k, ln["_w1"] - 1)][1] - ln["_s"]
def kw(ln, word):
    for i in range(ln["_w0"], ln["_w1"]):
        if words[i][0].lower().strip(".,?!").startswith(word.lower()): return words[i][1] - ln["_s"]
    return 0.0
def seq(lt, a, d): return float(np.clip((lt - a) / d, 0, 1))
def line_at(t):
    cur = LINES[0]
    for ln in LINES:
        if ln["_s"] <= t: cur = ln
    return cur

# ---------------- noise helpers ----------------
def fbm(seed, scales, amps, size):
    rr = np.random.default_rng(seed); acc = np.zeros((size[1], size[0]), np.float32)
    for s, a in zip(scales, amps):
        g = rr.random((max(2, size[1] // s + 2), max(2, size[0] // s + 2))).astype(np.float32)
        acc += a * cv2.resize(g, size, interpolation=cv2.INTER_CUBIC)
    acc -= acc.min(); return acc / max(1e-6, acc.max())
def ridge1d(seed, n, scales, amps):
    rr = np.random.default_rng(seed); acc = np.zeros(n, np.float32)
    for s, a in zip(scales, amps):
        g = rr.random(n // s + 3).astype(np.float32)
        acc += a * np.interp(np.arange(n) / s, np.arange(len(g)), g)
    return acc

yy, xx = np.mgrid[0:HZ, 0:W].astype(np.float32)

# ---------------- backgrounds ----------------
def huts(seed, x0, x1, scale=1.0):
    """list of (x, w, h, roof, windows) stilt huts standing on the water line"""
    rnd = random.Random(seed); out = []; x = x0
    while x < x1:
        w = rnd.uniform(46, 80) * scale; h = rnd.uniform(26, 40) * scale
        out.append((x, w, h, rnd.uniform(14, 22) * scale, rnd.random() < 0.7, rnd.uniform(0, 6)))
        x += w + rnd.uniform(14, 60) * scale
    return out

def draw_huts(img, lit, hl, base, stilt=16):
    for (x, w, h, rf, win, ph) in hl:
        x, w = int(x), int(w); top = int(base - stilt - h)
        col = (14, 9, 26)
        for k in range(4):
            sx = int(x + 4 + (w - 8) * k / 3); cv2.line(img, (sx, base - stilt), (sx, base), col, 3)
        cv2.rectangle(img, (x, top), (x + w, base - stilt), col, -1)
        cv2.fillPoly(img, [np.array([(x - 6, top), (x + w // 2, top - int(rf)), (x + w + 6, top)], np.int32)], col)
        cv2.line(img, (x - 10, base - stilt), (x + w + 10, base - stilt), col, 3)
        if lit is not None:
            for L in (lit,):
                cv2.rectangle(L, (x - 8, top - int(rf) - 2), (x + w + 8, base), (0, 0, 0), -1)
        if win:
            wx = int(x + w * 0.3); wy = int(top + h * 0.3)
            cv2.rectangle(img, (wx, wy), (wx + 9, wy + 11), (255, 190, 90), -1)

def make_bg(kind):
    """returns BASE (HZ,W,3) and LIT (HZ,W,3) additive flash layer for the sky part"""
    v = yy / HZ
    top = np.array((10, 6, 28), np.float32); mid = np.array((52, 26, 96), np.float32); low = np.array((150, 72, 150), np.float32)
    a = np.clip(v / 0.62, 0, 1)[..., None]; b = np.clip((v - 0.62) / 0.38, 0, 1)[..., None] ** 1.6
    base = top * (1 - a) + mid * a; base = base * (1 - b) + low * b
    base += (fbm(3, [260, 80], [1, 0.4], (W, HZ)) - 0.5)[..., None] * 8
    # cloud bank
    seed = {"why": 21, "lighthouse": 31, "end": 41}.get(kind, 11)
    d1 = fbm(seed, [380, 180, 80, 34], [1, 0.7, 0.4, 0.2], (W, HZ))
    d1 = cv2.GaussianBlur(d1, (0, 0), 6) * 0.85 + 0.15 * cv2.GaussianBlur(fbm(seed + 5, [22, 9], [1, 0.6], (W, HZ)), (0, 0), 2.5)
    y0, y1 = (170, 900) if kind != "lighthouse" else (260, 860)
    edge = ridge1d(seed + 1, W, [160, 60, 20], [90, 40, 14])
    bottom = y1 - 120 + edge
    band = np.clip((yy - y0) / 160, 0, 1) * np.clip((bottom[None, :] - yy) / 90, 0, 1)
    D = np.clip((d1 - 0.30) * 2.4, 0, 1) * band
    if kind == "lighthouse":                                 # storm only far right, clear sky left
        D *= np.clip((xx - 380) / 300, 0, 1)
    under = np.clip(np.gradient(d1, axis=0) * -70 + 0.5, 0, 1)
    ccol = np.stack([34 + 40 * d1, 22 + 26 * d1, 62 + 56 * d1], -1)
    # faint magenta rim from horizon glow on cloud underside
    ccol += (np.clip((yy - (bottom[None, :] - 140)) / 140, 0, 1) * 30)[..., None] * np.array((1.0, 0.4, 0.9), np.float32)
    base = base * (1 - D[..., None]) + ccol * D[..., None]
    lit = (D * (0.35 + 0.65 * under))[..., None] * np.array((205, 185, 255), np.float32)
    lit += (np.clip(v - 0.3, 0, 1) * 0.5)[..., None] * np.array((110, 70, 150), np.float32)
    if kind == "lighthouse":                                 # some stars in the clear part
        rr = np.random.default_rng(5)
        for _ in range(140):
            x, y = int(rr.uniform(0, 520)), int(rr.uniform(60, 820))
            if D[y, x] < 0.1:
                s = rr.uniform(0.3, 1); cv2.circle(base, (x, y), 1 if s < 0.8 else 2, (200 * s + 40, 190 * s + 40, 255 * s), -1, cv2.LINE_AA)
    # mountains
    if kind == "why":
        prof = HZ - 30 - np.maximum(0, 380 * (1 - np.abs(np.arange(W) - W / 2) / 420)) * 0
        xs = np.arange(W, dtype=np.float32)
        side = np.maximum(np.clip(1 - xs / 430, 0, 1), np.clip((xs - 650) / 430, 0, 1)) ** 1.3
        prof = HZ - 26 - 330 * side - ridge1d(7, W, [90, 30, 9], [40, 18, 6]) * (0.3 + side)
    else:
        prof = HZ - 22 - ridge1d(8, W, [220, 80, 25, 8], [55, 28, 10, 4])
    mask = yy >= prof[None, :]
    mcol = np.array((24, 16, 46), np.float32)
    haze = np.clip((yy - prof[None, :]) / 300, 0, 1)[..., None]
    base[mask] = (mcol * (1 - 0.3 * haze) + np.array((40, 24, 70), np.float32) * 0.3 * haze)[mask]
    rim = (np.abs(yy - prof[None, :]) < 3).astype(np.float32)
    lit = lit * (1 - mask[..., None] * 0.75) + rim[..., None] * np.array((120, 100, 200), np.float32)
    base = np.ascontiguousarray(base.astype(np.float32)); lit = np.ascontiguousarray(lit.astype(np.float32))
    if kind in ("hook", "tease", "nights", "count", "end"):
        draw_huts(base, lit, huts({"hook": 1, "tease": 1, "nights": 2, "count": 3, "end": 4}[kind], 60, 470), HZ + 4)
    return base, lit

BG = {}
def bg(kind):
    k = kind if kind in ("why", "lighthouse") else ("end" if kind == "end" else "std" if kind not in ("hook", "tease") else "hook")
    key = {"std": "nights"}.get(k, k)
    if key not in BG: BG[key] = make_bg(key)
    return BG[key]

# ---------------- lightning ----------------
_BOLTS = {}
def gen_bolt(seed, x0, y0, x1, y1, rough=0.24, depth=7, branches=5):
    key = (seed, x0, y0, x1, y1, branches)
    if key in _BOLTS: return _BOLTS[key]
    rnd = random.Random(seed)
    def mid(pts, rough, depth):
        for _ in range(depth):
            nxt = [pts[0]]
            for (ax, ay), (bx, by) in zip(pts, pts[1:]):
                L = math.hypot(bx - ax, by - ay); nx_, ny_ = -(by - ay) / max(L, 1e-6), (bx - ax) / max(L, 1e-6)
                o = rnd.gauss(0, 1) * rough * L * 0.5
                nxt += [((ax + bx) / 2 + nx_ * o, (ay + by) / 2 + ny_ * o), (bx, by)]
            pts = nxt
        return pts
    main = mid([(x0, y0), (x1, y1)], rough, depth)
    br = []
    horiz = abs(x1 - x0) > abs(y1 - y0)
    for k in range(branches):
        i = rnd.randint(len(main) // 10, int(len(main) * 0.75)); bx, by = main[i]
        if horiz: ang = math.radians(rnd.uniform(-160, -20) if rnd.random() < 0.5 else rnd.uniform(20, 160))
        else: ang = math.radians(90 + rnd.choice([-1, 1]) * rnd.uniform(25, 65))
        L = rnd.uniform(90, 260)
        br.append((i, mid([(bx, by), (bx + L * math.cos(ang), by + L * math.sin(ang))], 0.3, 5)))
    _BOLTS[key] = (main, br); return _BOLTS[key]

def strike_env(u):
    """(progress, intensity) for a strike u seconds after its start; leaves a long-exposure residue"""
    if u < 0: return 0.0, 0.0
    if u < 0.09: return u / 0.09, 0.75
    v = u - 0.09
    fl = [1.0, 0.4, 1.0, 0.55, 0.95, 0.7][min(5, int(v / 0.045))] if v < 0.27 else 1.0
    return 1.0, max(0.2, fl * max(0.0, 1 - max(0, v - 0.27) / 0.7))

# per scene strikes: (at [scene-relative s or ('w', word)], seed, x0, y0, x1, y1, branches, gain)
def strikes_for(ln):
    k = ln["scene"]["type"]
    if k == "hook":
        return [(-0.35, 11, 600, 640, 520, HZ, 6, 1.0), (1.05, 12, 820, 700, 880, HZ, 4, 0.9),
                (1.75, 13, 180, 560, 760, 640, 5, 0.7)]
    if k == "tease":
        return [(0.05, 21, 380, 660, 330, HZ, 5, 1.0), (kw(ln, "clever") - 0.05, 22, 900, 600, 300, 700, 5, 0.75),
                (kw(ln, "use") + 0.1, 23, 700, 690, 760, HZ, 4, 0.9)]
    if k == "nights":
        return [(0.05, 31, 760, 660, 820, HZ, 4, 0.9), (kw(ln, "storms") - 0.1, 32, 150, 600, 700, 660, 4, 0.6),
                (kw(ln, "nights") - 0.1, 33, 300, 680, 260, HZ, 4, 0.8)]
    if k == "count":
        return [(0.05, 41, 640, 650, 700, HZ, 5, 0.95), (kw(ln, "flashes") - 0.1, 42, 260, 640, 980, 720, 5, 0.6)]
    if k == "why":
        a = kw(ln, "slams") - 0.05
        return [(a, 51, 540, 600, 560, HZ, 7, 1.0), (a + 0.6, 52, 300, 640, 820, 600, 5, 0.7)]
    if k == "lighthouse":
        out = []
        for j in range(12):
            out.append((0.1 + j * 0.62, 60 + j, int(780 + 90 * math.sin(j * 2.1)), 600, int(800 + 80 * math.sin(j * 1.3)), HZ, 3, 0.75))
        return out
    if k == "end":
        a = wt(ln, 2) - 0.12
        return [(a, 71, 760, 300, 770, 640, 3, 1.0)]
    return []

def all_strike_times():
    out = []
    for ln in LINES:
        for s in strikes_for(ln): out.append(ln["_s"] + s[0])
    return sorted(out)

def bolts_layers(ln, lt):
    """core (HZ,W) and glow (HZ,W) float layers + flash (intensity, x) for this scene at lt"""
    core = np.zeros((HZ, W), np.uint8); gl = np.zeros((HZ // 4, W // 4), np.uint8)
    flash, fx = 0.0, W / 2
    for (at, seed, x0, y0, x1, y1, nb, gain) in strikes_for(ln):
        p, it = strike_env(lt - at)
        if it <= 0: continue
        it *= gain
        main, br = gen_bolt(seed, x0, y0, x1, y1, branches=nb)
        n = max(2, int(len(main) * p))
        pts = (np.array(main[:n]) * 4).astype(np.int32).reshape(-1, 1, 2)
        c = int(255 * min(1, it)); w = 4 if it > 0.5 else 3
        cv2.polylines(core, [pts], False, c, w, cv2.LINE_AA, shift=2)
        cv2.polylines(gl, [(pts // 4)], False, int(255 * min(1, it)), 3, cv2.LINE_AA, shift=2)
        for i, bp in br:
            if i < n:
                m = max(2, int(len(bp) * min(1, (n - i) / (len(main) * 0.3))))
                bpp = (np.array(bp[:m]) * 4).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(core, [bpp], False, int(c * 0.8), 2, cv2.LINE_AA, shift=2)
                cv2.polylines(gl, [(bpp // 4)], False, int(200 * min(1, it)), 2, cv2.LINE_AA, shift=2)
        f = (it - 0.2) / 0.8 if it > 0.2 else 0.0
        f = max(0.0, f) * (1 if p >= 1 else 0.45)
        if f > flash: flash, fx = f, (x0 + x1) / 2
    g = cv2.GaussianBlur(gl.astype(np.float32) / 255, (0, 0), 5) * 1.6 + cv2.GaussianBlur(gl.astype(np.float32) / 255, (0, 0), 1.5)
    g = cv2.resize(g, (W, HZ), interpolation=cv2.INTER_LINEAR)
    return core.astype(np.float32) / 255, g, flash, fx

# ---------------- lake (reflection) ----------------
LY = np.arange(HZ, H, dtype=np.float32); LD = (LY - HZ) / (H - HZ)
SRC_Y = (2 * HZ - LY - 1)
STREAK = cv2.resize(fbm(9, [40, 12], [1, 0.5], (40, H - HZ)), (W, H - HZ), interpolation=cv2.INTER_CUBIC)
STREAK = 0.72 + 0.4 * STREAK
LXX = np.tile(np.arange(W, dtype=np.float32), (H - HZ, 1))
TINT = np.stack([0.50 - 0.18 * LD, 0.52 - 0.18 * LD, 0.72 - 0.2 * LD], -1)[:, None, :].astype(np.float32)
def lake(sky, t):
    amp = (1.5 + 14 * LD ** 1.3)[:, None]
    ph = (LY * (0.45 - 0.25 * LD))[:, None]
    mx = LXX + amp * np.sin(ph + t * 2.2 + LXX * 0.004) * 0.9
    my = np.clip(SRC_Y[:, None] + (1 + 4 * LD[:, None]) * np.sin(ph * 0.7 + t * 1.7 + LXX * 0.011), 0, HZ - 1)
    my = np.broadcast_to(my, mx.shape).astype(np.float32)
    r = cv2.remap(sky, mx.astype(np.float32), my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    r = r * TINT * STREAK[..., None] + np.array((4, 6, 16), np.float32)
    return r

GRAIN = [np.random.default_rng(i).normal(0, 4.5, (H, W)).astype(np.float32) for i in range(3)]

# ---------------- text sprites ----------------
_TS = {}
def tspr(txt, kind, size, wgt=800):
    k = (txt, kind, int(size), wgt)
    if k not in _TS:
        f = font(kind, size, wgt); bb = f.getbbox(txt); pad = int(size * 0.35)
        im = Image.new("L", (bb[2] - bb[0] + 2 * pad, bb[3] - bb[1] + 2 * pad), 0)
        ImageDraw.Draw(im).text((pad - bb[0], pad - bb[1]), txt, font=f, fill=255)
        m = np.asarray(im, np.float32) / 255
        halo = cv2.GaussianBlur(cv2.dilate(m, np.ones((5, 5), np.uint8), iterations=max(1, int(size / 40))), (0, 0), size * 0.12)
        _TS[k] = (m, np.clip(halo * 1.3, 0, 1))
    return _TS[k]
def fit(txt, kind, size, maxw=960, wgt=800):
    while font(kind, size, wgt).getlength(txt) > maxw and size > 30: size -= 4
    return size
def blit(img, m, x, y, col, a):
    h, w = m.shape; x, y = int(x), int(y)
    x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
    if x1 <= x0 or y1 <= y0 or a <= 0: return
    mm = m[y0 - y:y1 - y, x0 - x:x1 - x][..., None] * a
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - mm) + np.asarray(col, np.float32) * mm
def text(img, txt, kind, size, cx, cy, col=WHITE, a=1.0, wgt=800, halo=0.75, scale=1.0, anchor="c"):
    if a <= 0.01: return
    m, hl = tspr(txt, kind, size, wgt)
    if abs(scale - 1) > 0.01:
        sz = (max(1, int(m.shape[1] * scale)), max(1, int(m.shape[0] * scale)))
        m = cv2.resize(m, sz); hl = cv2.resize(hl, sz)
    x = cx - m.shape[1] / 2 if anchor == "c" else (cx if anchor == "l" else cx - m.shape[1])
    y = cy - m.shape[0] / 2
    if halo > 0: blit(img, hl, x, y, INKV, a * halo)
    blit(img, m, x, y, col, a)
def develop(lt, at, d=0.3):
    u = (lt - at) / d
    return float(np.clip(u, 0, 1))
def title(img, txt, kind, size, cy, lt, at, col=WHITE, maxw=960):
    u = develop(lt, at)
    if u <= 0: return
    s = fit(txt, kind, size, maxw)
    c = np.asarray(col, np.float32); boost = max(0.0, 1 - abs(u - 0.7) / 0.3) * 0.0
    over = (1 - u) * 0.6
    cc = np.clip(c + (255 - c) * over, 0, 255)
    text(img, txt, kind, s, W / 2, cy + 26 * (1 - eout(u)), cc, eout(u))

def rrect(img, x0, y0, x1, y1, r, col, a=1.0, fill=True, th=3):
    x0, y0, x1, y1, r = int(x0), int(y0), int(x1), int(y1), int(r)
    m = np.zeros((y1 - y0 + 8, x1 - x0 + 8), np.uint8)
    cv2.rectangle(m, (4 + r, 4), (4 + x1 - x0 - r, 4 + y1 - y0), 255, -1 if fill else th)
    if fill:
        cv2.rectangle(m, (4, 4 + r), (4 + x1 - x0, 4 + y1 - y0 - r), 255, -1)
        for cx_, cy_ in ((4 + r, 4 + r), (4 + x1 - x0 - r, 4 + r), (4 + r, 4 + y1 - y0 - r), (4 + x1 - x0 - r, 4 + y1 - y0 - r)):
            cv2.circle(m, (cx_, cy_), r, 255, -1, cv2.LINE_AA)
    else:
        m[:] = 0
        pts = []
        for (cx_, cy_, a0) in ((x1 - x0 - r, r, -90), (x1 - x0 - r, y1 - y0 - r, 0), (r, y1 - y0 - r, 90), (r, r, 180)):
            for k in range(12):
                ang = math.radians(a0 + 90 * k / 11); pts.append((4 + cx_ + r * math.cos(ang), 4 + cy_ + r * math.sin(ang)))
        cv2.polylines(m, [np.array(pts, np.int32)], True, 255, th, cv2.LINE_AA)
    blit(img, m.astype(np.float32) / 255, x0 - 4, y0 - 4, col, a)

def bolt_glyph(img, cx, cy, s, col, a=1.0, fill=True):
    pts = [(0.15, -1), (-0.45, 0.12), (0.02, 0.12), (-0.2, 1), (0.5, -0.22), (0.02, -0.22), (0.38, -1)]
    p = np.array([(cx + x * s, cy + y * s) for x, y in pts], np.float32)
    m = np.zeros((H, W), np.uint8)
    x0, y0 = int(p[:, 0].min()) - 4, int(p[:, 1].min()) - 4; x1, y1 = int(p[:, 0].max()) + 4, int(p[:, 1].max()) + 4
    sub = np.zeros((y1 - y0, x1 - x0), np.uint8)
    q = ((p - (x0, y0)) * 4).astype(np.int32)
    if fill: cv2.fillPoly(sub, [q], 255, cv2.LINE_AA, shift=2)
    else: cv2.polylines(sub, [q], True, 255, 3, cv2.LINE_AA, shift=2)
    blit(img, sub.astype(np.float32) / 255, x0, y0, col, a)

def arrow(img, pts, col, a, frac=1.0, th=7, dash_off=0.0):
    """dashed animated arrow along a polyline (marching dashes + head)"""
    if a <= 0 or frac <= 0: return
    P_ = np.array(pts, np.float32); seglen = np.hypot(*np.diff(P_, axis=0).T); L = seglen.sum() * frac
    cum = np.concatenate([[0], np.cumsum(seglen)])
    def at(s):
        i = min(len(seglen) - 1, int(np.searchsorted(cum, s) - 1)); i = max(0, i)
        u = (s - cum[i]) / max(1e-6, seglen[i]); return P_[i] + (P_[i + 1] - P_[i]) * u
    m = np.zeros((H, W), np.uint8); s = -(dash_off % 44)
    while s < L - 30:
        a0, a1 = max(0, s), min(L - 30, s + 26)
        if a1 > a0:
            p0, p1 = at(a0), at(a1); cv2.line(m, tuple(map(int, p0)), tuple(map(int, p1)), 255, th, cv2.LINE_AA)
        s += 44
    tip = at(L); back_ = at(max(0, L - 34)); d = tip - back_; d /= max(1e-6, np.hypot(*d)); n_ = np.array((-d[1], d[0]))
    tri = np.array([tip + d * 8, back_ + n_ * 20, back_ - n_ * 20], np.int32)
    cv2.fillPoly(m, [tri], 255, cv2.LINE_AA)
    mf_ = m.astype(np.float32) / 255
    blit(img, cv2.GaussianBlur(mf_, (0, 0), 6), 0, 0, col, a * 0.6)
    blit(img, mf_, 0, 0, col, a)

def chip(img, txt, cx, cy, a, size=34, col=WHITE, bgc=INKV, dot=None):
    if a <= 0.01: return
    f = font("M", size); tw = f.getlength(txt); extra = 36 if dot is not None else 0
    x0, x1 = cx - tw / 2 - 24 - extra / 2, cx + tw / 2 + 24 + extra / 2
    rrect(img, x0, cy - size * 0.95, x1, cy + size * 0.95, int(size * 0.9), bgc, a * 0.78)
    rrect(img, x0, cy - size * 0.95, x1, cy + size * 0.95, int(size * 0.9), col, a * 0.5, fill=False, th=2)
    if dot is not None:
        cv2.circle(img, (int(x0 + 34), int(cy)), 10, tuple(float(v) for v in dot), -1, cv2.LINE_AA)
    text(img, txt, "M", size, cx + extra / 2, cy, col, a, halo=0)

# ---------------- world props (drawn into the sky before reflection) ----------------
def sloop(img, x, base, s=1.0, rock=0.0):
    col = (10, 6, 20)
    hull = np.array([(-90, 0), (100, 0), (75, 26), (-70, 26)], np.float32) * s
    rot = np.array([[math.cos(rock), -math.sin(rock)], [math.sin(rock), math.cos(rock)]], np.float32)
    def tr(P): return ((P @ rot.T) + (x, base - 18 * s)).astype(np.int32)
    cv2.fillPoly(img, [tr(hull)], col, cv2.LINE_AA)
    mast = np.array([(0, 0), (4, 0), (4, -190), (0, -190)], np.float32) * s
    cv2.fillPoly(img, [tr(mast)], col, cv2.LINE_AA)
    main = np.array([(8, -8), (8, -180), (88, -10)], np.float32) * s
    jib = np.array([(-6, -10), (-6, -160), (-80, -10)], np.float32) * s
    cv2.fillPoly(img, [tr(main)], col, cv2.LINE_AA); cv2.fillPoly(img, [tr(jib)], col, cv2.LINE_AA)
    lamp = tr(np.array([[2, -194]], np.float32) * s)[0]
    cv2.circle(img, tuple(int(v) for v in lamp), 4, (255, 200, 110), -1, cv2.LINE_AA)

def satellite(img, cx, cy, a):
    m = np.zeros((H, W), np.uint8)
    cv2.rectangle(m, (int(cx - 16), int(cy - 12)), (int(cx + 16), int(cy + 12)), 255, -1)
    for sgn in (-1, 1):
        x0 = int(cx + sgn * 24); x1 = int(cx + sgn * 84)
        cv2.rectangle(m, (min(x0, x1), int(cy - 9)), (max(x0, x1), int(cy + 9)), 160, -1)
        cv2.line(m, (int(cx + sgn * 16), int(cy)), (x0, int(cy)), 255, 3)
        for k in range(1, 4):
            xx_ = int(x0 + (x1 - x0) * k / 4); cv2.line(m, (xx_, int(cy - 9)), (xx_, int(cy + 9)), 60, 2)
    cv2.circle(m, (int(cx), int(cy + 20)), 7, 255, -1, cv2.LINE_AA)
    blit(img, m.astype(np.float32) / 255, 0, 0, WHITE, a)

# ---------------- scenes: sky props (pre-reflection) and overlays ----------------
def props_sky(kind, sky, lt, t, ln):
    if kind == "lighthouse":
        x = 150 + 22 * lt
        sloop(sky, x, HZ + 10, 1.0, 0.025 * math.sin(t * 2.0))

def flash_pulse(ln, lt):
    v = 0.0
    for s in strikes_for(ln):
        u = lt - s[0]
        if 0 <= u < 0.5: v = max(v, 1 - u / 0.5)
    return v

def ov_hook(img, lt, t, ln):
    title(img, "THIS LAKE GETS STRUCK", "B", 104, 250, lt, -1)
    title(img, "almost every night", "I", 150, 395, lt, -1, YEL)

def ov_tease(img, lt, t, ln):
    title(img, "…and sailors found", "B", 96, 250, lt, 0.0)
    title(img, "a clever use for it", "I", 140, 385, lt, kw(ln, "clever") - 0.1, YEL)
    chip(img, "WAIT FOR IT", W / 2, 1300, seq(lt, kw(ln, "use") + 0.3, 0.2), 36, YEL)

STORMY = None
def ov_nights(img, lt, t, ln):
    global STORMY
    chip(img, "LAKE MARACAIBO · VENEZUELA", W / 2, 170, seq(lt, 0.0, 0.25), 34, WHITE, dot=REDD)
    if STORMY is None:
        rr = np.random.default_rng(102); STORMY = np.zeros(365, bool); STORMY[rr.choice(365, 297, replace=False)] = True
    a = seq(lt, kw(ln, "has") - 0.2, 0.3)
    if a <= 0: return
    cols, rows, sp = 19, 20, 38
    gx0, gy0 = W / 2 - (cols - 1) * sp / 2, 560
    rrect(img, gx0 - 50, gy0 - 50, gx0 + (cols - 1) * sp + 50, gy0 + (rows - 1) * sp + 50, 28, INKV, 0.66 * a)
    prog = seq(lt, kw(ln, "storms") - 0.1, max(0.6, kw(ln, "nights") + 0.2 - kw(ln, "storms")))
    n = int(365 * prog); lit_n = int(STORMY[:n].sum())
    m_dim = np.zeros((H, W), np.uint8); m_lit = np.zeros((H, W), np.uint8)
    for i in range(365):
        r_, c_ = divmod(i, cols); x, y = int(gx0 + c_ * sp), int(gy0 + r_ * sp)
        if i < n and STORMY[i]: cv2.circle(m_lit, (x, y), 12, 255, -1, cv2.LINE_AA)
        else: cv2.circle(m_dim, (x, y), 5, 255, -1, cv2.LINE_AA)
    blit(img, m_dim.astype(np.float32) / 255, 0, 0, (120, 100, 170), a)
    ml = m_lit.astype(np.float32) / 255
    blit(img, cv2.GaussianBlur(ml, (0, 0), 7), 0, 0, YEL, a * 0.55)
    blit(img, ml, 0, 0, YEL, a)
    # counter
    text(img, f"{lit_n}", "B", 170, W / 2, 330, YEL, a)
    text(img, "STORM NIGHTS A YEAR", "M", 38, W / 2, 445, WHITE, a)
    text(img, "NASA average · 297 of 365", "M", 28, W / 2, gy0 + rows * sp + 60, (200, 190, 230), seq(lt, kw(ln, "nights"), 0.3), halo=0.5)

QUAD = [(330, 1240), (750, 1240), (860, 1420), (220, 1420)]
POPS = [(random.Random(i).random(), random.Random(i + 500).random(), random.Random(i + 900).random()) for i in range(80)]
def ov_count(img, lt, t, ln):
    # satellite crossing
    sx = -120 + (W + 240) * seq(lt, 0, 6.0)
    m = np.zeros((H, W), np.uint8)
    for k in range(0, W, 30): cv2.line(m, (k, int(150 + 0.00006 * (k - 540) ** 2)), (k + 14, int(150 + 0.00006 * (k + 14 - 540) ** 2)), 255, 2, cv2.LINE_AA)
    blit(img, m.astype(np.float32) / 255, 0, 0, WHITE, 0.35)
    satellite(img, sx, 150 + 0.00006 * (sx - 540) ** 2, 1.0)
    chip(img, "NASA SATELLITE · 16 YEARS OF DATA", W / 2, 245, seq(lt, kw(ln, "satellite") - 0.1, 0.2), 30)
    a = seq(lt, kw(ln, "counted") - 0.2, 0.3)
    if a > 0:
        ca, cb = kw(ln, "counted"), kw(ln, "per") + 0.2
        u = ease(seq(lt, ca, cb - ca)); v = int(round(230 * u))
        text(img, f"{v}", "B", 210, W / 2, 420, YEL, a)
        text(img, "FLASHES · PER KM² · PER YEAR", "M", 36, W / 2, 555, WHITE, a)
        # the square on the water
        q = np.array(QUAD, np.int32)
        m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [q], 255, cv2.LINE_AA)
        blit(img, m.astype(np.float32) / 255, 0, 0, YEL, 0.12 * a)
        m[:] = 0; cv2.polylines(m, [q], True, 255, 4, cv2.LINE_AA)
        blit(img, cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 5), 0, 0, YEL, 0.7 * a)
        blit(img, m.astype(np.float32) / 255, 0, 0, YEL, a)
        text(img, "1 km²", "M", 36, 540, 1465, YEL, a, halo=0.6)
        # pops of light inside the square
        npop = int(len(POPS) * u)
        mp = np.zeros((H, W), np.float32)
        for i in range(npop):
            pu, pv, pt = POPS[i]
            t0 = ca + (cb - ca) * (i / len(POPS)) ; age = lt - t0
            if age < 0 or age > 0.6: continue
            yv = 1240 + 180 * pv; half = 210 + (yv - 1240) / 180 * 110
            x = 540 - half + 2 * half * pu
            r = 4 + 40 * age; aa = 1 - age / 0.6
            cv2.circle(mp, (int(x), int(yv)), int(r), aa, 2, cv2.LINE_AA)
            cv2.circle(mp, (int(x), int(yv)), 5, aa, -1, cv2.LINE_AA)
        blit(img, np.clip(mp, 0, 1), 0, 0, WHITE, a)
    chip(img, "EARTH'S LIGHTNING CAPITAL", W / 2, 680, seq(lt, kw(ln, "every") - 0.1, 0.25), 34, YEL)

def ov_why(img, lt, t, ln):
    title(img, "WHY?", "B", 170, 215, lt, 0.0)
    ca = kw(ln, "cool") - 0.1; wa = kw(ln, "warm") - 0.1; sa = kw(ln, "slams")
    u1 = eout(seq(lt, ca, 1.0)); u2 = eout(seq(lt, wa, 0.9))
    mo = 0.0 if lt < sa else 1.0
    for sgn in (-1, 1):
        pts = [(540 + sgn * 500, 620), (540 + sgn * 400, 700), (540 + sgn * 300, 860), (540 + sgn * 150, 950), (540 + sgn * 40, 900)]
        arrow(img, pts, COOL, seq(lt, ca, 0.2), u1, 9, t * 60)
    chip(img, "COOL ANDES AIR", W / 2, 540, seq(lt, ca, 0.25), 34, COOL)
    for dx in (-120, 0, 120):
        pts = [(540 + dx + 20 * math.sin(k * 0.9 + dx), 1400 - k * 70) for k in range(8)]
        arrow(img, pts, WARM, seq(lt, wa, 0.2), u2, 9, t * 60)
    chip(img, "WARM, WET LAKE AIR", W / 2, 1470, seq(lt, wa, 0.25), 34, WARM)
    if lt >= sa:
        k = seq(lt, sa, 0.5)
        m = np.zeros((H, W), np.float32)
        cv2.circle(m, (540, 860), int(40 + 260 * k), 1.0, 6, cv2.LINE_AA)
        blit(img, cv2.GaussianBlur(m, (0, 0), 6), 0, 0, WHITE, (1 - k) * 0.9)
        title(img, "STORM!", "B", 110, 385, lt, sa - 0.05, YEL)

def ov_lighthouse(img, lt, t, ln):
    title(img, "A NATURAL", "B", 120, 250, lt, kw(ln, "natural") - 0.25)
    title(img, "lighthouse", "I", 190, 400, lt, kw(ln, "lighthouse") - 0.15, YEL)
    title(img, "FLASHING FOR HOURS", "B", 64, 250, lt, 0.05) if lt < kw(ln, "natural") - 0.3 else None
    # beacon rays from the storm
    p = flash_pulse(ln, lt); a = seq(lt, kw(ln, "sailors") - 0.2, 0.4)
    if a > 0 and p > 0:
        m = np.zeros((H // 4, W // 4), np.float32)
        cx, cy = 800 // 4, 960 // 4
        for k in range(9):
            ang = math.radians(150 + k * 7.5)
            cv2.line(m, (cx, cy), (int(cx + 400 * math.cos(ang)), int(cy + 400 * math.sin(ang) * 0.35)), 1.0, 2, cv2.LINE_AA)
        m = cv2.resize(cv2.GaussianBlur(m, (0, 0), 3), (W, H))
        img += m[..., None] * np.array((120, 100, 200), np.float32) * p * a

def ov_end(img, lt, t, ln):
    c0 = wt(ln, 2) - 0.02
    text(img, "SOUNDS FAKE?", "B", 116, W / 2, 330, WHITE, seq(lt, -0.2, 0.25))
    x0, x1, cy, r = 360, 720, 760, 80
    k = eout(seq(lt, c0, 0.32))
    rrect(img, x0, cy - r, x1, cy + r, r, INKV, 0.82)
    if k > 0:
        rrect(img, x0, cy - r, x0 + 2 * r + (x1 - x0 - 2 * r) * k, cy + r, r, YEL, 0.92 * k + 0.08)
    rrect(img, x0, cy - r, x1, cy + r, r, WHITE, 0.8, fill=False, th=4)
    text(img, "FAKE", "B", 66, 205, cy, (150, 140, 180) if k > 0.5 else WHITE, 1.0 - 0.55 * k)
    text(img, "TRUE", "B", 66, 875, cy, YEL if k > 0.5 else (150, 140, 180), 1.0)
    kx = x0 + r + (x1 - x0 - 2 * r) * k
    m = np.zeros((H, W), np.float32); cv2.circle(m, (int(kx), cy), r - 14, 1.0, -1, cv2.LINE_AA)
    blit(img, cv2.GaussianBlur(m, (0, 0), 10), 0, 12, INKV, 0.5)
    blit(img, m, 0, 0, WHITE, 1.0)
    bolt_glyph(img, kx, cy, 44, YEL if k > 0.5 else INKV, 1.0)
    text(img, "IT'S TRUE.", "I", 170, W / 2, 1020, YEL, seq(lt, c0 + 0.05, 0.2))
    chip(img, "FOLLOW FOR MORE", W / 2, 1220, seq(lt, wt(ln, 4) - 0.1, 0.2), 40, WHITE)

OV = {"hook": ov_hook, "tease": ov_tease, "nights": ov_nights, "count": ov_count, "why": ov_why,
      "lighthouse": ov_lighthouse, "end": ov_end}

# ---------------- HUD ----------------
STRIKE_T = all_strike_times()
def hud(img, t, ln, lt):
    i = LINES.index(ln)
    a = 0.92
    # top bar
    rrect(img, 0, 0, W, 104, 0, (0, 0, 0), 0.38)
    rrect(img, 40, 30, 98, 78, 8, WHITE, a, fill=False, th=3)
    text(img, "M", "M", 34, 69, 54, WHITE, a, halo=0)
    text(img, "BULB   F4.0   ISO 800", "M", 34, 130, 54, WHITE, a, halo=0, anchor="l")
    n = sum(1 for s in STRIKE_T if s <= t)
    bolt_glyph(img, 818, 54, 22, YEL, a)
    text(img, f"{n:04d}", "M", 34, 846, 54, YEL, a, halo=0, anchor="l")
    rrect(img, 966, 38, 1030, 70, 6, WHITE, a, fill=False, th=3); img[46:63, 1030:1036] = WHITE
    img[45:64, 973:1012] = WHITE * 0.9 + img[45:64, 973:1012] * 0.1
    # focus brackets
    m = np.zeros((H, W), np.uint8); L_ = 54
    for (x, y, dx, dy) in ((60, 150, 1, 1), (1020, 150, -1, 1), (60, 1480, 1, -1), (1020, 1480, -1, -1)):
        cv2.line(m, (x, y), (x + dx * L_, y), 255, 3); cv2.line(m, (x, y), (x, y + dy * L_), 255, 3)
    blit(img, m.astype(np.float32) / 255, 0, 0, WHITE, 0.55)
    # bottom: BULB timer and image number
    blink = (t * 2) % 1 < 0.6
    if blink: cv2.circle(img, (78, 1790), 11, tuple(float(v) for v in REDD), -1, cv2.LINE_AA)
    text(img, f"{int(lt // 60):02d}:{int(lt % 60):02d}", "M", 32, 102, 1790, WHITE, a, halo=0.4, anchor="l")
    text(img, f"IMG_{4100 + i:04d}", "M", 32, 1020, 1790, WHITE, a, halo=0.4, anchor="r")
    # progress
    y = 1846; img[y:y + 6, 60:1020] = img[y:y + 6, 60:1020] * 0.5 + WHITE * 0.5 * 0.5
    x1 = int(60 + 960 * min(1.0, t / total))
    if x1 > 60:
        img[y:y + 6, 60:x1] = YEL
        cv2.circle(img, (x1, y + 3), 8, tuple(float(v) for v in YEL), -1, cv2.LINE_AA)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
CAP_Y = 1625
_CW = {}
def cap_word(wd, size):
    k = (wd, size)
    if k not in _CW:
        f = font("B", size, 800); tw = f.getlength(wd); pad = 14
        im = Image.new("L", (int(tw + 2 * pad), int(size * 1.5 + 2 * pad)), 0)
        ImageDraw.Draw(im).text((pad, pad + size * 0.75), wd, font=f, fill=255, anchor="lm")
        _CW[k] = (np.asarray(im).astype(np.float32) / 255, int(tw), pad)
    return _CW[k]
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0].upper() for i in g]; size = 88; gap = 24
    def width(sz): return sum(cap_word(w_, sz)[1] for w_ in ws) + gap * (len(ws) - 1)
    while width(size) > 900 and size > 50: size -= 4
    tw = width(size)
    rrect(img, (W - tw) / 2 - 38, CAP_Y - size * 0.78, (W + tw) / 2 + 38, CAP_Y + size * 0.78, int(size * 0.5), INKV, 0.8)
    x = (W - tw) / 2
    for i, w_ in zip(g, ws):
        m, tw_, pad = cap_word(w_, size); act = words[i][1] <= t < words[i][2]
        blit(img, m, x - pad, CAP_Y - m.shape[0] / 2 + 2, YEL if act else WHITE, 1.0)
        x += tw_ + gap

# ---------------- frame ----------------
def photo(ln, lt, t):
    kind = ln["scene"]["type"]
    base, lit = bg(kind)
    core, gl, flash, fx = bolts_layers(ln, lt)
    wx = (0.3 + 0.7 * np.exp(-((np.arange(W, dtype=np.float32) - fx) / 430) ** 2))[None, :, None]
    sky = base + lit * (flash * wx)
    sky += gl[..., None] * GLOW * 0.9
    sky = sky * (1 - core[..., None]) + core[..., None] * WHITE
    props_sky(kind, sky, lt, t, ln)
    img = np.empty((H, W, 3), np.float32)
    img[:HZ] = sky
    img[HZ:] = lake(sky, t)
    # slow push-in per exposure
    dur_ = ln["_se"] - ln["_s"]; z = 1.0 + 0.04 * min(1.0, max(0.0, lt) / max(1.0, dur_))
    if z > 1.001:
        M = cv2.getRotationMatrix2D((W / 2, 900), 0, z); img = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
    return img, flash

def scene_img(ln, lt, t):
    img, flash = photo(ln, lt, t)
    OV[ln["scene"]["type"]](img, lt, t, ln)
    return img

TR = 0.24
def frame_img(t, fi):
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    img = scene_img(ln, lt, t)
    if i > 0 and lt < TR:
        u = lt / TR
        if u < 0.5:                                         # first curtain runs down over the old frame
            prev = LINES[i - 1]; old = scene_img(prev, prev["_se"] - prev["_s"] + lt, t)
            yb = int(H * eout(u / 0.5)); img = old; img[:yb] = img[:yb] * 0.02
            if yb < H: img[max(0, yb - 3):yb + 3] = (60, 55, 70)
        else:                                               # second curtain runs down revealing the new one
            yb = int(H * eout((u - 0.5) / 0.5)); img[yb:] = img[yb:] * 0.02
            if yb < H: img[yb:min(H, yb + 4)] = (60, 55, 70)
    img += GRAIN[fi % 3][..., None]
    caption(img, t)
    hud(img, t, ln, lt)
    return img

_HOOK0 = {}
def frame(t, fi):
    img = frame_img(t, fi)
    if t > total - 0.4:
        if "h" not in _HOOK0: _HOOK0["h"] = frame_img(0.0, 0)
        a = ease((t - (total - 0.4)) / 0.4); img = img * (1 - a) + _HOOK0["h"] * a
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

# ---------------- audio ----------------
N = int(total * SR) + SR
music = np.zeros(N, np.float32)
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def pad(at, notes, d, g=0.03):
    x = np.arange(int(d * SR)) / SR
    s = sum(np.sin(2 * np.pi * mf(m_) * x * (1 + det)) for m_ in notes for det in (-0.003, 0.003))
    env = np.minimum(1, x / 0.6) * np.minimum(1, (d - x) / 0.8)
    place(music, at, (s * env).astype(np.float32), g)
def pluck(at, m_, g=0.04, d=0.6):
    x = np.arange(int(d * SR)) / SR; f = mf(m_)
    s = (np.sin(2 * np.pi * f * x) + 0.35 * np.sin(2 * np.pi * f * 4 * x) * np.exp(-x * 30)) * np.exp(-x * 6)
    place(music, at, (s * np.minimum(1, x * 400)).astype(np.float32), g)
def thunder(at, g=0.18, d=2.2):
    n = int(d * SR); rr = np.random.default_rng(int(at * 997)); x = np.arange(n) / SR
    nz = rr.normal(0, 1, n)
    for k in (60, 60, 40): nz = np.convolve(nz, np.ones(k) / k, mode="same")
    env = np.minimum(1, x / 0.25) * np.exp(-x * 1.6) * (0.7 + 0.3 * np.sin(x * 9 + rr.uniform(0, 6)))
    place(music, at, (nz / max(1e-6, np.abs(nz).max()) * env).astype(np.float32), g)
def crack(at, g=0.08):
    n = int(0.25 * SR); x = np.arange(n) / SR; rr = np.random.default_rng(int(at * 991))
    nz = rr.normal(0, 1, n); nz = nz - np.convolve(nz, np.ones(4) / 4, mode="same")
    place(music, at, (nz * np.exp(-x * 25)).astype(np.float32), g)
def click(at, g=0.12):
    n = int(0.03 * SR); x = np.arange(n) / SR; rr = np.random.default_rng(int(at * 1000) + 7)
    place(music, at, (rr.normal(0, 1, n) * np.exp(-x * 300) + np.sin(2 * np.pi * 1800 * x) * np.exp(-x * 200)).astype(np.float32), g)
def tick(at, g=0.025):
    x = np.arange(int(0.03 * SR)) / SR; place(music, at, (np.sin(2 * np.pi * 2400 * x) * np.exp(-x * 160)).astype(np.float32), g)

beat = 60 / 88; bar = beat * 4
chords = [(57, 60, 64), (53, 57, 60), (48, 55, 60, 64), (55, 59, 62)]
arp = [[69, 72, 76, 72], [65, 69, 72, 69], [67, 72, 76, 72], [67, 71, 74, 71]]
k = 0; tt_ = 0.0
while tt_ < total:
    c = k % 4
    pad(tt_, chords[c], bar * 1.05, 0.022)
    place(music, tt_, (np.sin(2 * np.pi * mf(chords[c][0] - 12) * np.arange(int(bar * SR)) / SR) * np.exp(-np.arange(int(bar * SR)) / SR * 1.2)).astype(np.float32), 0.05)
    for j in range(8):
        pluck(tt_ + j * beat / 2, arp[c][j % 4] + (12 if j in (3, 7) else 0), 0.022 if j % 2 else 0.032)
    k += 1; tt_ += bar
hook_hit(music, 0.3)
for ln in LINES:
    for s in strikes_for(ln):
        at = ln["_s"] + s[0]
        if at < 0: at = 0.0
        crack(at, 0.06 * s[7]); thunder(at + 0.35, 0.16 * s[7])
for i, ln in enumerate(LINES):
    if i > 0: click(ln["_s"], 0.1); click(ln["_s"] + TR * 0.5, 0.08); whoosh(music, ln["_s"], 0.05, 0.25)
co = SC["count"]
for j in range(24): tick(co["_s"] + kw(co, "counted") + j * (kw(co, "per") + 0.2 - kw(co, "counted")) / 24)
ni = SC["nights"]
for j in range(20): tick(ni["_s"] + kw(ni, "storms") + j * 0.09, 0.018)
en = SC["end"]; c0 = en["_s"] + wt(en, 2)
for j, m_ in enumerate((69, 72, 76, 81)): pluck(c0 + j * 0.07, m_, 0.06, 0.9)
music = music[:int(total * SR)]
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.45)

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
