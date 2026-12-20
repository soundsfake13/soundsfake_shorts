"""Day 92 — LIGHT TRAIL style (the sunlight on your face is 8 minutes old).
The whole video is a long-exposure light-painting photograph that keeps exposing:
- background: near-black night with faint circular star trails around an off-screen pole that slowly turn;
- every luminous element is drawn into an additive LIGHT layer and bloomed (two-radius glow at 1/4 res), so
  overlaps burn to white like a real long exposure;
- the Sun is a spinning steel-wool orb: dozens of turning elliptical spark arcs, a hot rim and sparks flung out
  on falling arcs; Earth is a light-wand wireframe globe (turning longitudes, latitude rings) in cyan;
- the photon is a white-hot head with a gold -> cyan comet trail sampled along a path (stateless, so any frame
  renders on its own);
- titles are written by a light pen: Righteous letters reveal left to right behind a glowing pen head, then glow;
  numbers and readouts in Chakra Petch / DM Mono like a camera's bulb-exposure display;
- cuts: a slanted streak of light wipes across and reveals the next exposure;
- captions: Righteous caps, white with black outline, active word gold; progress bar is a light trail with a
  photon head;
- ending: a light-painted toggle; the photon pen sweeps FAKE -> TRUE and leaves a gold trail; dissolves to the hook.
Music: original D-minor night arpeggio (plucked sines), soft pad, clock ticks, zaps on cuts.
Usage: python3 engine/styles/day92_lighttrail.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

WHITE = (255, 250, 240); GOLD = (255, 186, 64); ORANGE = (255, 110, 30); CYAN = (60, 200, 255)
MAGENTA = (255, 70, 170); INK = (0, 0, 0); GREY = (140, 140, 160)
CAP_Y = 1612

# ---------------- fonts / text ----------------
FONTFILE = {"T": "Righteous.ttf", "D": "ChakraPetch-Bold.ttf", "M": "DMMono-Medium.ttf"}
_F = {}
def font(kind, s):
    s = max(8, int(s)); k = (kind, s)
    if k not in _F: _F[k] = ImageFont.truetype(f"{FONTS}/{FONTFILE[kind]}", s)
    return _F[k]

_TM = {}
def tmask(txt, size, kind="T", track=0):
    k = (txt, size, kind, track)
    if k not in _TM:
        f = font(kind, size); pad = int(size * 0.3)
        widths = [f.getlength(c) for c in txt]
        tw = int(sum(widths) + track * max(0, len(txt) - 1))
        im = Image.new("L", (tw + 2 * pad, int(size * 1.45) + 2 * pad), 0); d = ImageDraw.Draw(im)
        x = pad
        for c, cw in zip(txt, widths):
            d.text((x, pad + size * 1.05), c, font=f, fill=255, anchor="ls"); x += cw + track
        m = np.asarray(im).astype(np.float32) / 255
        _TM[k] = (m, pad, tw, cv2.erode(m, np.ones((3, 3), np.uint8)))
    return _TM[k]

def seq(lt, t0, d=0.5): return float(np.clip((lt - t0) / d, 0, 1))
def pin(lt, t0, d=0.45): return seq(lt, t0, d)

def blend(img, x0, y0, rgb, a):
    h, w = a.shape; X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(img.shape[1], x0 + w), min(img.shape[0], y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    aa = a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None]
    src = np.array(rgb, np.float32)[None, None] if isinstance(rgb, tuple) else rgb[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    reg = img[Y0:Y1, X0:X1]; reg[:] = reg * (1 - aa) + src * aa

def add(img, x0, y0, rgb, a):
    h, w = a.shape; X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(img.shape[1], x0 + w), min(img.shape[0], y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    img[Y0:Y1, X0:X1] += np.array(rgb, np.float32)[None, None] * a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None]

def sc(col, k): return tuple(float(c) * k for c in col)
def mix(a, b, u): return tuple(x + (y - x) * u for x, y in zip(a, b))

def dot(L, x, y, r, col, a=1.0):
    cv2.circle(L, (int(round(x * 4)), int(round(y * 4))), max(1, int(r * 4)), sc(col, a), -1, cv2.LINE_AA, 2)

def text(img, L, segs, cx, cy, size, p=1.0, kind="T", maxw=980, track=None, a=1.0, glow=1.0):
    """segs: str or [(text, color)]. Light-pen reveal: p 0..1 writes left->right; cy = cap-height centre."""
    if p <= 0 or a <= 0: return
    if isinstance(segs, str): segs = [(segs, WHITE)]
    if track is None: track = size * 0.03 if kind == "T" else size * 0.08
    gap = size * 0.28
    while True:
        ms = [tmask(s, size, kind, track) for s, _ in segs]
        tot = sum(m[2] for m in ms) + gap * (len(ms) - 1)
        if tot <= maxw or size < 24: break
        size = int(size * 0.95); track *= 0.95; gap = size * 0.28
    xs = cx - tot / 2; xr = xs - 20 + (tot + 40) * eout(p)
    x = xs
    for (s, col), (m, pad, tw, core) in zip(segs, ms):
        x0 = int(x - pad); y0 = int(cy - size * 1.05 + size * 0.37 - pad)
        X = np.arange(m.shape[1], dtype=np.float32) + x0
        rv = np.clip((xr - X) / 14, 0, 1)[None, :] if p < 1 else 1.0
        mm = m * rv * a; cc = core * rv * a
        o = cv2.dilate(mm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        blend(img, x0, y0, INK, cv2.GaussianBlur(o, (0, 0), 7) * 0.85)
        add(L, x0, y0, sc(col, 0.95 * glow), mm)
        add(L, x0, y0, sc(WHITE, 0.30 if col == WHITE else 0.12), cc)
        x += tw + gap
    if p < 1:   # pen head + short streak
        for k in range(10):
            dot(L, xr - k * 9, cy, 9 - k * 0.7, mix(WHITE, GOLD, k / 10), 1 - k / 10)

# ---------------- light primitives ----------------
def lline(L, p0, p1, col, th=2, a=1.0):
    cv2.line(L, (int(p0[0] * 4), int(p0[1] * 4)), (int(p1[0] * 4), int(p1[1] * 4)), sc(col, a), max(1, int(th)), cv2.LINE_AA, 2)

def trail(L, pts, tail=CYAN, head=GOLD, th=6, a=1.0, hot=True):
    """pts ordered tail -> head; brightness and thickness ramp up toward the head."""
    n = len(pts)
    if n < 2: return
    for i in range(n - 1):
        u = (i + 1) / (n - 1)
        col = mix(tail, head, u ** 1.4)
        lline(L, pts[i], pts[i + 1], col, max(1, th * (0.25 + 0.75 * u)), a * (0.08 + 0.92 * u ** 1.6))
    if hot:
        hx, hy = pts[-1]
        dot(L, hx, hy, th * 1.5, head, a); dot(L, hx, hy, th * 0.9, WHITE, a)

def bez(p0, p1, p2, s):
    return ((1 - s) ** 2 * p0[0] + 2 * (1 - s) * s * p1[0] + s * s * p2[0],
            (1 - s) ** 2 * p0[1] + 2 * (1 - s) * s * p1[1] + s * s * p2[1])

def photon(L, path, s, length=0.3, n=40, **kw):
    """path(s) -> (x, y); head at s, tail at s-length (clipped at 0)."""
    s0 = max(0.0, s - length)
    if s <= 0: return
    trail(L, [path(s0 + (s - s0) * k / (n - 1)) for k in range(n)], **kw)

# steel-wool sun
_SR = np.random.default_rng(92)
ARCS = [(_SR.uniform(0, 1), _SR.uniform(0.15, 1.0), _SR.uniform(0, 180), _SR.uniform(-1, 1), _SR.uniform(0, 360),
         _SR.uniform(40, 130), _SR.uniform(0.45, 1.0)) for _ in range(80)]
SPARKS = [(_SR.uniform(0, 2 * math.pi), _SR.uniform(0.7, 1.4), _SR.uniform(0, 1), _SR.uniform(0.6, 1.2)) for _ in range(60)]
_DG = {}
def disk_glow(R):
    if R not in _DG:
        S = 2 * R + 40; yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
        rr = np.sqrt((xx - S / 2) ** 2 + (yy - S / 2) ** 2) / R
        _DG[R] = np.clip(1 - rr, 0, 1) ** 0.6
    return _DG[R]

def sun(L, cx, cy, R, t, a=1.0, sparks=1.0, spin=1.0):
    R = int(R)
    g = disk_glow(R); S = g.shape[0]
    add(L, int(cx - S / 2), int(cy - S / 2), sc(ORANGE, 0.42 * a), g)
    add(L, int(cx - S / 2), int(cy - S / 2), sc(GOLD, 0.25 * a), g ** 3)
    for (u, ratio, ang, spd, st, ln, br) in ARCS:
        rk = R * (0.25 + 0.75 * math.sqrt(u))
        ax = (int(rk * 4), int(rk * ratio * 4))
        a0 = st + t * spd * 220 * spin
        col = mix(ORANGE, GOLD, br) if br < 0.9 else mix(GOLD, WHITE, 0.5)
        cv2.ellipse(L, (int(cx * 4), int(cy * 4)), ax, ang + t * spd * 25 * spin, a0, a0 + ln, sc(col, br * a * 0.85),
                    2 if R < 150 else 3, cv2.LINE_AA, 2)
    cv2.circle(L, (int(cx * 4), int(cy * 4)), R * 4, sc(GOLD, 0.9 * a), 3, cv2.LINE_AA, 2)
    if sparks > 0:
        for (ang, per, ph, spd) in SPARKS:
            u = (t / per + ph) % 1.0
            def pos(v):
                r = R * (1 + 0.95 * spd * v)
                return (cx + r * math.cos(ang), cy + r * math.sin(ang) + R * 0.5 * v * v)
            pts = [pos(max(0, u - 0.14 + 0.14 * k / 5)) for k in range(6)]
            trail(L, pts, tail=ORANGE, head=mix(GOLD, WHITE, 0.4), th=2 if R < 150 else 3,
                  a=a * sparks * (1 - u) ** 1.2, hot=False)

def earth(L, cx, cy, R, t, a=1.0):
    R = int(R); g = disk_glow(R); S = g.shape[0]
    add(L, int(cx - S / 2), int(cy - S / 2), sc((20, 80, 200), 0.55 * a), g ** 0.5)
    c = (int(cx * 4), int(cy * 4)); th = 2 if R < 80 else 3
    cv2.circle(L, c, R * 4, sc(CYAN, a), th + 1, cv2.LINE_AA, 2)
    for k in range(6):
        ph = t * 0.9 + k * math.pi / 6
        w = abs(math.cos(ph)); front = math.sin(ph) > 0
        cv2.ellipse(L, c, (max(1, int(R * w * 4)), R * 4), 0, 0, 360, sc(CYAN, a * (0.75 if front else 0.25)), th, cv2.LINE_AA, 2)
    for lat in (-0.6, -0.3, 0.0, 0.3, 0.6):
        rr = R * math.cos(math.asin(lat)); yy = cy + R * lat
        cv2.ellipse(L, (int(cx * 4), int(yy * 4)), (int(rr * 4), max(1, int(rr * 0.22 * 4))), 0, 0, 180,
                    sc((90, 255, 190), a * 0.7), th, cv2.LINE_AA, 2)

def bloom(L):
    s = cv2.resize(L, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    b = cv2.GaussianBlur(s, (0, 0), 2.5) * 0.9 + cv2.GaussianBlur(s, (0, 0), 11) * 0.75
    return cv2.resize(b, (W, H), interpolation=cv2.INTER_LINEAR)

# ---------------- scenes ----------------
def wt(ln, k):
    k = min(k, ln["_w1"] - ln["_w0"] - 1); return words[ln["_w0"] + k][1] - ln["_s"]

def fmt(n): return f"{int(n):,}"

def hook_path():
    p0, p1, p2 = (330, 1010), (700, 760), (830, 1300)
    return lambda s: bez(p0, p1, p2, s)

def sc_hook(img, L, ln, lt, t, dur):
    sun(L, 300, 1040, 215, t)
    earth(L, 840, 1330, 118, t)
    path = hook_path()
    for k, off in enumerate((0.62, 0.12)):
        s = ((t / 1.5) + off) % 1.3
        photon(L, path, min(s, 1.0), length=0.6, n=50, th=10 if k == 0 else 6, a=1.0 if s <= 1.0 else max(0, 1 - (s - 1) * 4))
    text(img, L, "THE SUNLIGHT ON", 540, 215, 112, 1.0)
    text(img, L, "YOUR FACE IS", 540, 352, 112, 1.0)
    text(img, L, [("8 MINUTES", GOLD), ("OLD", WHITE)], 540, 520, 150, 1.0)

def sc_tease(img, L, ln, lt, t, dur):
    cx, cy, R = 540, 1080, 330
    sun(L, cx, cy, R, t, spin=1.6)
    for k in range(7):
        ang = -math.pi / 2 + (k - 3) * 0.42
        s = eout(seq(lt, 0.05 + k * 0.08, 0.9))
        path = lambda v, a_=ang: (cx + math.cos(a_) * (R + 1400 * v), cy + math.sin(a_) * (R + 1400 * v))
        photon(L, path, s, length=0.25, th=5, tail=GOLD, head=WHITE, a=1 - 0.6 * s)
    text(img, L, "BUT THAT'S THE", 540, 230, 112, pin(lt, 0.0))
    text(img, L, [("FAST", CYAN), ("PART", WHITE)], 540, 395, 170, pin(lt, wt(ln, 3) - 0.15))
    if lt > 0.9 and int(lt * 3) % 2 == 0:
        text(img, L, "WAIT FOR THE SLOW PART", 540, 545, 40, 1.0, kind="M", glow=0.8)

def sc_speed(img, L, ln, lt, t, dur):
    r = np.random.default_rng(5)
    for k in range(16):
        y = 640 + k * 52 + r.uniform(-14, 14); per = r.uniform(0.5, 0.9); ph = r.uniform(0, 1)
        s = ((lt + ph * per) / per) % 1.0
        col = (CYAN, GOLD, MAGENTA)[k % 3]
        path = lambda v, y_=y: (-300 + 1700 * v, y_)
        photon(L, path, s, length=0.4, n=14, th=3 + (k % 3), tail=sc(col, 0.5), head=col, a=0.85)
    text(img, L, "LIGHT IS THE", 540, 215, 112, pin(lt, 0.0))
    text(img, L, [("FASTEST", GOLD), ("THING", WHITE)], 540, 360, 130, pin(lt, wt(ln, 3) - 0.1))
    k0 = wt(ln, 7) - 0.15
    if lt > k0:
        u = eout(seq(lt, k0, 0.9))
        text(img, L, fmt(round(300000 * u, -3)), 540, 1040, 210, 1.0, kind="D")
        text(img, L, "KILOMETERS EVERY SECOND", 540, 1210, 46, pin(lt, k0 + 0.2), kind="M")

def sc_distance(img, L, ln, lt, t, dur):
    sx, ex, y = 150, 945, 1080
    sun(L, sx, y, 100, t, sparks=0.6)
    earth(L, ex, y, 52, t)
    text(img, L, "THE SUN IS", 540, 215, 112, pin(lt, 0.0))
    k0 = wt(ln, 4) - 0.15
    u = ease(seq(lt, k0, 1.3))
    if lt > k0:
        x0, x1 = sx + 120, ex - 70; xe = x0 + (x1 - x0) * u
        lline(L, (x0, y - 190), (xe, y - 190), GOLD, 3, 0.9)
        for k in range(0, 16):
            xt = x0 + (x1 - x0) * k / 15
            if xt <= xe: lline(L, (xt, y - 190 - (16 if k % 5 == 0 else 8)), (xt, y - 190 + (16 if k % 5 == 0 else 8)), GOLD, 2, 0.8)
        dot(L, xe, y - 190, 10, WHITE)
        photon(L, lambda v: (x0 + (x1 - x0) * v, y), u, length=0.5, th=6)
        text(img, L, fmt(round(150_000_000 * u, -5)), 540, 420, 140, 1.0, kind="D")
        text(img, L, "KILOMETERS AWAY", 540, 560, 56, pin(lt, k0 + 0.3), kind="M")
    if lt > k0 + 1.4:
        text(img, L, [("≈ 93 MILLION MILES", GREY)], 540, 1300, 40, pin(lt, k0 + 1.4), kind="M")

def stopwatch(img, L, cx, cy, R, frac_sec, total_sec, a=1.0):
    c = (int(cx * 4), int(cy * 4))
    cv2.circle(L, c, R * 4, sc(CYAN, 0.8 * a), 4, cv2.LINE_AA, 2)
    for k in range(60):
        ang = math.radians(k * 6 - 90); L1 = 34 if k % 5 == 0 else 14
        lline(L, (cx + (R - 18) * math.cos(ang), cy + (R - 18) * math.sin(ang)),
              (cx + (R - 18 - L1) * math.cos(ang), cy + (R - 18 - L1) * math.sin(ang)), CYAN, 3 if k % 5 == 0 else 2, 0.7 * a)
    lline(L, (cx - 24, cy - R - 10), (cx + 24, cy - R - 10), CYAN, 8, a); lline(L, (cx, cy - R - 10), (cx, cy - R), CYAN, 6, a)
    # second hand with an arc trail (long exposure of the sweep)
    sec = total_sec % 60; ang = math.radians(sec * 6 - 90)
    arc0 = sec * 6 - 90 - min(160, total_sec * 6)
    cv2.ellipse(L, c, ((R - 70) * 4, (R - 70) * 4), 0, arc0, sec * 6 - 90, sc(GOLD, 0.35 * a), 10 * 4 // 4, cv2.LINE_AA, 2)
    lline(L, (cx, cy), (cx + (R - 40) * math.cos(ang), cy + (R - 40) * math.sin(ang)), GOLD, 5, a)
    dot(L, cx, cy, 10, WHITE, a)

def sc_race(img, L, ln, lt, t, dur):
    text(img, L, "SO EACH RAY TAKES", 540, 215, 106, pin(lt, 0.0))
    k0 = wt(ln, 5) - 0.25; k1 = wt(ln, 9) + 0.3
    u = ease(seq(lt, k0, max(0.8, k1 - k0)))
    tot = 500 * u
    cx, cy, R = 540, 900, 300
    stopwatch(img, L, cx, cy, R, u, tot)
    m, s_ = int(tot // 60), int(tot % 60)
    text(img, L, [(f"{m}:{s_:02d}", WHITE if u < 1 else GOLD)], cx, cy + 130, 120, 1.0, kind="D")
    if lt > k0: text(img, L, "MIN   SEC", cx, cy + 215, 30, 1.0, kind="M")
    y = 1380; sx, ex = 110, 980
    sun(L, sx, y, 52, t, sparks=0.4); earth(L, ex, y, 32, t)
    lline(L, (sx + 70, y), (ex - 45, y), GREY, 1, 0.35)
    photon(L, lambda v: (sx + 60 + (ex - sx - 100) * v, y), u, length=0.35, th=6)
    if u >= 1:
        p = eout(seq(lt, k1, 0.3)); cv2.circle(L, (int(ex * 4), int(y * 4)), int((32 + 40 * p) * 4), sc(WHITE, 1 - p), 4, cv2.LINE_AA, 2)

# random walk out of the core
def _walk():
    r = np.random.default_rng(17); pts = [(0.0, 0.0)]; x = y = 0.0
    while math.hypot(x, y) < 1.0 and len(pts) < 1400:
        a = r.uniform(0, 2 * math.pi); st = 0.045
        x += st * math.cos(a) + 0.0016 * x / (math.hypot(x, y) + 1e-3); y += st * math.sin(a) + 0.0016 * y / (math.hypot(x, y) + 1e-3)
        pts.append((x, y))
    return pts
WALK = _walk()

def sc_core(img, L, ln, lt, t, dur):
    cx, cy, R = 540, 1060, 420
    c = (int(cx * 4), int(cy * 4))
    g = disk_glow(R); S = g.shape[0]
    add(L, int(cx - S / 2), int(cy - S / 2), sc(ORANGE, 0.22), g)
    cv2.circle(L, c, R * 4, sc(GOLD, 0.9), 4, cv2.LINE_AA, 2)
    for k in range(48):       # dashed boundary of the radiative zone
        a0 = k * 7.5 + t * 6
        cv2.ellipse(L, c, (int(R * 0.7 * 4), int(R * 0.7 * 4)), 0, a0, a0 + 4, sc(ORANGE, 0.6), 3, cv2.LINE_AA, 2)
    g2 = disk_glow(int(R * 0.22))
    add(L, int(cx - g2.shape[0] / 2), int(cy - g2.shape[0] / 2), sc(WHITE, 0.6), g2)
    add(L, int(cx - g2.shape[0] / 2), int(cy - g2.shape[0] / 2), sc(GOLD, 0.6), g2 ** 0.5)
    text(img, L, "CORE", cx, cy + 135, 30, pin(lt, 0.3), kind="M")
    text(img, L, "SURFACE", cx + 250, cy - R - 30, 30, pin(lt, 0.3), kind="M")
    k0 = wt(ln, 5) - 0.2
    u = seq(lt, k0, max(1.0, dur - k0 - 0.4)) ** 0.9
    n = int(len(WALK) * u)
    if n > 1:
        pts = [(cx + x * R, cy + y * R) for x, y in WALK[:n]]
        P = np.array([(int(px * 4), int(py * 4)) for px, py in pts], np.int32)
        cv2.polylines(L, [P], False, sc(GOLD, 0.32), 3, cv2.LINE_AA, 2)
        trail(L, pts[-60:], tail=ORANGE, head=WHITE, th=6)
    if u >= 1:
        p = eout(seq(lt, k0 + (dur - k0 - 0.4), 0.4)); x, y = pts[-1]
        photon(L, lambda v: (x + (x - cx) * 3 * v, y + (y - cy) * 3 * v), p, length=0.4, th=6)
    text(img, L, [("HERE'S THE", WHITE), ("SLOW", MAGENTA), ("PART", WHITE)], 540, 215, 96, pin(lt, 0.0))
    k1 = wt(ln, 7) - 0.15
    text(img, L, [("TENS OF THOUSANDS", GOLD)], 540, 370, 104, pin(lt, k1))
    text(img, L, "OF YEARS TO ESCAPE", 540, 500, 72, pin(lt, wt(ln, 11) - 0.1))

def tri(L, cx, base, w, h, p, col, th=4, a=1.0):
    pts = [(cx - w / 2, base), (cx, base - h), (cx + w / 2, base), (cx - w / 2, base)]
    segl = [math.dist(pts[i], pts[i + 1]) for i in range(3)]; tot = sum(segl); d = tot * p
    for i in range(3):
        if d <= 0: break
        f = min(1.0, d / segl[i]); q = (pts[i][0] + (pts[i + 1][0] - pts[i][0]) * f, pts[i][1] + (pts[i + 1][1] - pts[i][1]) * f)
        lline(L, pts[i], q, col, th, a); d -= segl[i]
        if f < 1: dot(L, q[0], q[1], 8, WHITE, a)
    # courses of stone, faint
    if p >= 1:
        for k in range(1, 7):
            yy = base - h * k / 7; hw = w / 2 * (1 - k / 7)
            lline(L, (cx - hw, yy), (cx + hw, yy), col, 2, a * 0.28)

def sc_pyramids(img, L, ln, lt, t, dur):
    sun(L, 820, 840, 110, t, sparks=0.7)
    base = 1420
    lline(L, (60, base), (1020, base), GOLD, 2, 0.4 * eout(seq(lt, 0.0, 0.5)))
    tri(L, 360, base, 520, 330, ease(seq(lt, 0.1, 0.9)), GOLD)
    tri(L, 700, base, 380, 240, ease(seq(lt, 0.45, 0.8)), GOLD, a=0.85)
    tri(L, 930, base, 220, 140, ease(seq(lt, 0.75, 0.6)), GOLD, a=0.7)
    for k, off in enumerate((0.0, 0.5)):
        s = ((lt / 1.4) + off) % 1.2
        path = lambda v: bez((780, 900), (560, 900), (360, base - 335), v)
        photon(L, path, min(s, 1.0), length=0.5, th=5, a=1.0 if s <= 1 else max(0, 1 - (s - 1) * 5))
    text(img, L, [("SO THE", WHITE), ("WARMTH", GOLD)], 540, 215, 112, pin(lt, 0.0))
    text(img, L, "ON YOUR FACE IS", 540, 350, 96, pin(lt, wt(ln, 3) - 0.1))
    text(img, L, [("OLDER THAN", WHITE), ("THE PYRAMIDS", GOLD)], 540, 500, 86, pin(lt, wt(ln, 7) - 0.1))

def click_at(ln): return wt(ln, 2) - 0.02

def sc_end(img, L, ln, lt, t, dur):
    ca = click_at(ln); on = eout(seq(lt, ca, 0.4))
    sun(L, 270, 1150, 170, t, a=0.55, sparks=0.5); earth(L, 850, 1330, 90, t, a=0.55)
    text(img, L, "SOUNDS FAKE?", 540, 220, 128, pin(lt, 0.0))
    text(img, L, [("IT'S", WHITE), ("TRUE.", GOLD)], 540, 375, 140, pin(lt, ca - 0.1, 0.35))
    x0, x1, y, hh = 250, 830, 640, 50
    m = np.zeros((2 * hh + 40, W), np.float32)
    cv2.rectangle(m, (x0, 20), (x1, 20 + 2 * hh), 1.0, -1); cv2.circle(m, (x0, 20 + hh), hh, 1.0, -1, cv2.LINE_AA); cv2.circle(m, (x1, 20 + hh), hh, 1.0, -1, cv2.LINE_AA)
    blend(img, 0, y - hh - 20, (4, 4, 8), m * 0.9)
    ring = cv2.subtract(cv2.dilate(m, np.ones((5, 5), np.uint8)), m)
    add(L, 0, y - hh - 20, sc(CYAN, 0.8 * (1 - on) + 0.2), ring); add(L, 0, y - hh - 20, sc(GOLD, 0.8 * on), ring)
    kx = x0 + (x1 - x0) * on
    if on > 0:
        f = cv2.erode(m, np.ones((9, 9), np.uint8)); f[:, int(kx):] = 0
        add(L, 0, y - hh - 20, sc(GOLD, 0.55), f)
        photon(L, lambda v: (x0 + (x1 - x0) * v, y), on, length=1.0, n=30, th=12, tail=ORANGE, head=GOLD)
    else:
        dot(L, x0, y, 30, CYAN); dot(L, x0, y, 16, WHITE)
    text(img, L, "FAKE", 150, y - 125, 60, 1.0, a=1 - 0.65 * on)
    text(img, L, [("TRUE", GOLD)], 930, y - 125, 60, 1.0, a=0.35 + 0.65 * on)
    if lt > ca + 0.3: text(img, L, "FOLLOW FOR MORE", 540, 810, 52, pin(lt, ca + 0.3), kind="M")

# ---------------- narration + music ----------------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32)
D3 = 146.83
def pluck(at, semi, g=0.03, dec=7.0):
    f = D3 * 2 ** (semi / 12); x = np.arange(int(0.6 * SR)) / SR
    s = (np.sin(2 * np.pi * f * x) + 0.35 * np.sin(4 * np.pi * f * x) + 0.12 * np.sin(6 * np.pi * f * x)) * np.exp(-x * dec)
    place(music, at, (s * np.minimum(1, x / 0.004)).astype(np.float32), g)
def pad(t0, t1, semis, g=0.03):
    i0, i1 = int(t0 * SR), min(n, int(t1 * SR))
    if i1 <= i0: return
    x = np.arange(i1 - i0) / SR; s = np.zeros_like(x)
    for sm in semis:
        f = D3 * 2 ** (sm / 12)
        for det in (-0.7, 0.7): s += np.sin(2 * np.pi * (f + det) * x) + 0.3 * np.sin(4 * np.pi * (f + det) * x)
    env = np.minimum(1, x / 0.8) * np.minimum(1, (x[-1] - x + 1e-3) / 0.8)
    music[i0:i1] += (s * env * g / len(semis)).astype(np.float32)
def tick(at, g=0.05, f=3200):
    x = np.arange(int(0.03 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * f * x) * np.exp(-x * 220)).astype(np.float32), g)
def zap(at, g=0.07):
    x = np.arange(int(0.3 * SR)) / SR; ph = 2 * np.pi * np.cumsum(2200 * np.exp(-x * 9) + 120) / SR
    place(music, max(0, at - 0.05), (np.sin(ph) * np.exp(-x * 10)).astype(np.float32), g)
def bassn(at, semi, g=0.1):
    f = D3 / 2 * 2 ** (semi / 12); x = np.arange(int(0.5 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * f * x) * np.exp(-x * 5) * np.minimum(1, x / 0.01)).astype(np.float32), g)
PROG = [[0, 3, 7], [-4, 0, 3], [3, 7, 10], [-2, 2, 5]]   # Dm Bb F C
BPM = 100; BEAT = 60 / BPM; BAR = 4 * BEAT
for bi in range(int(total / BAR) + 1):
    ch = PROG[bi % 4]; t0 = bi * BAR
    pad(t0, t0 + BAR + 0.4, [c + 12 for c in ch], 0.045)
    bassn(t0, ch[0] if ch[0] <= 0 else ch[0] - 12, 0.1); bassn(t0 + 2 * BEAT, ch[0] if ch[0] <= 0 else ch[0] - 12, 0.07)
    arp = [ch[0] + 12, ch[1] + 12, ch[2] + 12, ch[0] + 24, ch[2] + 12, ch[1] + 12, ch[0] + 24, ch[1] + 24]
    for k in range(16):
        at = t0 + k * BEAT / 4
        if at < total - 0.3: pluck(at, arp[k % 8], 0.022 if k % 4 else 0.032)
    for k in range(4):
        if t0 + k * BEAT < total - 0.3: tick(t0 + k * BEAT, 0.025)
hook_hit(music, 0.36); zap(0.02, 0.08)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]; typ = ln["scene"]["type"]
    if i > 0: whoosh(music, s0, 0.1, 0.35); zap(s0, 0.06)
    if typ == "race":
        k0 = s0 + wt(ln, 5) - 0.25; k1 = s0 + wt(ln, 9) + 0.3
        tt_ = k0
        while tt_ < k1: tick(tt_, 0.06, 2600); tt_ += 0.09
        pluck(k1, 24, 0.08, 4.0); pluck(k1 + 0.08, 31, 0.06, 4.0)
    if typ == "end":
        c = s0 + click_at(ln); zap(c, 0.12)
        for j, sm in enumerate((0, 3, 7, 12, 15, 19, 24)): pluck(c + j * 0.05, sm + 12, 0.05, 6.0)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.45)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0].upper() for i in g]; size = 88
    def width(sz): return sum(tmask(w, sz, "T", 2)[2] for w in ws) + 26 * (len(ws) - 1)
    while width(size) > 960 and size > 50: size -= 4
    x = (W - width(size)) / 2
    for i, w in zip(g, ws):
        m, pad_, tw, _ = tmask(w, size, "T", 2); act = words[i][1] <= t < words[i][2]
        x0, y0 = int(x - pad_), int(CAP_Y - size * 1.05 + size * 0.37 - pad_)
        o = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        blend(img, x0 + 3, y0 + 6, (0, 0, 0), cv2.GaussianBlur(o, (0, 0), 6) * 0.85)
        blend(img, x0, y0, INK, o)
        blend(img, x0, y0, GOLD if act else WHITE, m)
        x += tw + 26

# ---------------- background: star trails ----------------
def star_canvas():
    S = 2600; c = np.zeros((S, S, 3), np.float32); r = np.random.default_rng(4)
    pole = (S / 2, S / 2)
    for k in range(650):
        rad = r.uniform(80, S * 0.7); a0 = r.uniform(0, 360); ln = r.uniform(10, 26)
        b = r.uniform(14, 55) * (1 if r.uniform() > 0.06 else 2.2)
        col = mix((150, 180, 255), (255, 220, 170), r.uniform())
        cv2.ellipse(c, (int(pole[0] * 4), int(pole[1] * 4)), (int(rad * 4), int(rad * 4)), 0, a0, a0 + ln, sc(col, b / 255),
                    2, cv2.LINE_AA, 2)
    return c
STARS = star_canvas()
POLE = (1150, -260)
def background(t):
    S = STARS.shape[0]
    M = cv2.getRotationMatrix2D((S / 2, S / 2), -t * 0.35, 1.0)
    M[0, 2] += POLE[0] - S / 2; M[1, 2] += POLE[1] - S / 2
    bg = cv2.warpAffine(STARS, M, (W, H), flags=cv2.INTER_LINEAR)
    return bg

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = np.clip(1.15 - 0.6 * (((XX - W / 2) / W) ** 2 + ((YY - H * 0.5) / H) ** 2) * 2.2, 0.45, 1.1)[..., None]
SLANT = XX - (YY - 960) * 0.12
BASE = np.zeros((H, W, 3), np.float32) + np.array((5, 5, 10), np.float32)
SCN = {"hook": sc_hook, "tease": sc_tease, "speed": sc_speed, "distance": sc_distance, "race": sc_race,
       "core": sc_core, "pyramids": sc_pyramids, "end": sc_end}
rng = np.random.default_rng(3)
GRAIN = [rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32) for _ in range(4)]

def hud(img, L, t):
    text(img, L, [("BULB  f/8  ISO 100", GREY)], 250, 80, 26, 1.0, kind="M", glow=0.5, maxw=440)
    text(img, L, [(f"EXP {t:05.1f}s", GREY)], 880, 80, 26, 1.0, kind="M", glow=0.5, maxw=300)
    if int(t * 2) % 2 == 0: dot(L, 735, 80, 7, (255, 40, 40))

def frame_img(t, fi):
    lines = spec["lines"]; ln = active_line(spec, t, lead=0.0) or lines[0]; i = lines.index(ln)
    lt = max(0.0, t - ln["_s"]) if i else t
    dur = ln["_se"] - ln["_s"]
    img = BASE + background(t) * 1.6
    L = np.zeros((H, W, 3), np.float32)
    SCN[ln["scene"]["type"]](img, L, ln, lt, t, dur)
    img = img + L + bloom(L)
    img *= VIG
    if i > 0 and lt < 0.3:      # light-streak wipe reveals the new exposure
        bx = -250 + 1600 * eout(lt / 0.3)
        keep = np.clip((bx - SLANT) / 30, 0, 1)[..., None]
        img *= keep
        band = np.exp(-((SLANT - bx) / 10) ** 2)[..., None] * np.array(WHITE, np.float32) + \
            np.exp(-((SLANT - bx) / 60) ** 2)[..., None] * np.array(GOLD, np.float32) * 0.5
        img += band
    L2 = np.zeros((H, W, 3), np.float32)
    hud(img, L2, t)
    # progress: light trail with a photon head
    y = 1880; px = 80 + (W - 160) * t / total
    lline(L2, (80, y), (W - 80, y), GREY, 1, 0.3)
    if px > 82: trail(L2, [(80 + (px - 80) * k / 19, y) for k in range(20)], tail=ORANGE, head=GOLD, th=4)
    img = img + L2 + bloom(L2) * 0.6
    caption(img, t)
    g = cv2.resize(GRAIN[fi % 4], (W, H), interpolation=cv2.INTER_NEAREST)
    img += g[..., None] * 2.5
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
