"""Day 111 — FLOW-MONITOR style (your heart pumps about 7,500 litres a day).
A clean, day-mode medical-device UI (think infusion pump / bedside monitor in a bright clinic), unlike day 44's
liquid-gold, day 50's x-ray scan and day 78's anatomy chart:
- cool off-white clinical background with a faint millimetre grid; white device cards with soft shadows and
  hairline borders; a persistent navy monitor header (pulsing heart, HR 72 bpm, live mini ECG sweep);
- real-looking FLUID: glass tanks with graduations, a sloshing two-wave surface with a lighter meniscus band,
  rising bubbles, a glass gloss stripe — and every heartbeat kicks the surface and squirts a jet from the inlet pipe;
- scenes: hook tank already near 7,500 L at frame 0; LCD counter spinning "?,???,???,???" (opens the loop);
  6-litre tank racing a one-minute ring timer; big navy ECG monitor with a beat counter rolling to 100,000;
  6×6 grid of barrels filling one after another; side-section Olympic pool filling blue while month chips light up
  to DAY 333; payoff: the LCD locks digit by digit into 2,500,000,000 with a pulsing heart and ring pulses;
- type: Space Grotesk Bold headlines (navy + signal red), Martian Mono readouts;
- cuts: FLUID WIPE — red liquid floods up over the old scene and drains down to reveal the next;
- captions: white pill with navy hairline, active word white on a red chip; progress = red fill bar with a tiny heart;
- ending: a device toggle whose knob carries a heart; the track floods red as it slides FAKE -> TRUE, then the
  flat ECG line under it starts beating; last frames dissolve back into the hook.
Music: original C-major "clinic pop" bed (soft pad C–Am–F–G, plucked arpeggio) locked to a 72 bpm lub-dub heartbeat,
quiet monitor beeps, bloops for fills, pour hiss, gurgle-whoosh on cuts, digit ticks.
Usage: python3 engine/styles/day111_flowmonitor.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

NAVY = (20, 33, 61); RED = (226, 36, 58); RED_T = (242, 70, 88); RED_B = (150, 16, 38); MINT = (24, 205, 172)
GREY = (120, 136, 160); LIGHT = (226, 233, 241); WHITE = (255, 255, 255); GLASS = (234, 240, 247)
BLUE_T = (110, 200, 245); BLUE_B = (28, 112, 196); SCREEN = (15, 25, 47); PALE = (150, 170, 200)
CAP_Y = 1620
BEAT = 60 / 72.0

# ---------------- fonts / text ----------------
_FC = {}
def font(k, s):
    s = int(s); key = (k, s)
    if key not in _FC:
        if k == "sg":
            f = ImageFont.truetype(os.path.join(FONTS, "SpaceGrotesk-VF.ttf"), s); f.set_variation_by_axes([700])
        else:
            f = ImageFont.truetype(os.path.join(FONTS, "MartianMono-VF.ttf"), s); f.set_variation_by_axes([720, 100])
        _FC[key] = f
    return _FC[key]

def stamp(img, m, x0, y0, col, a=1.0):
    if a <= 0.003: return
    x0 = int(round(x0)); y0 = int(round(y0)); h, w = m.shape
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    mm = m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0][..., None] * a
    reg = img[Y0:Y1, X0:X1]
    reg[:] = reg * (1 - mm) + np.array(col, np.float32) * mm

_TX = {}
def tmask(s, k, size, anchor):
    key = (s, k, int(size), anchor)
    if key not in _TX:
        f = font(k, size); l, t_, r, b = f.getbbox(s, anchor=anchor)
        im = Image.new("L", (r - l + 8, b - t_ + 8), 0)
        ImageDraw.Draw(im).text((-l + 4, -t_ + 4), s, font=f, fill=255, anchor=anchor)
        _TX[key] = (np.asarray(im, np.float32) / 255, l - 4, t_ - 4)
    return _TX[key]
def fit(s, k, size, maxw):
    while maxw and font(k, size).getlength(s) > maxw and size > 20: size -= 2
    return size
def text(img, s, k, size, x, y, col, a=1.0, anchor="mm", maxw=None):
    size = fit(s, k, size, maxw); m, ox, oy = tmask(s, k, size, anchor)
    stamp(img, m, x + ox, y + oy, col, a)
    return font(k, size).getlength(s)

def seq(lt, a, d): return float(np.clip((lt - a) / max(d, 1e-6), 0, 1))
def title(img, s, size, y, lt, at, col, x=540, maxw=980):
    u = 1.0 if at < 0 else seq(lt, at, 0.3)
    if u <= 0: return
    text(img, s, "sg", size, x, y + (1 - eout(u)) * 46, col, a=u, maxw=maxw)

# ---------------- shapes ----------------
_RR = {}
def rr_mask(w, h, r):
    w, h, r = int(w), int(h), int(max(1, min(r, w // 2, h // 2)))
    key = (w, h, r)
    if key not in _RR:
        S = 3; im = Image.new("L", (w * S, h * S), 0)
        ImageDraw.Draw(im).rounded_rectangle([0, 0, w * S - 1, h * S - 1], radius=r * S, fill=255)
        _RR[key] = np.asarray(im.resize((w, h), Image.LANCZOS), np.float32) / 255
    return _RR[key]
def rrect(img, x0, y0, x1, y1, r, col, a=1.0):
    stamp(img, rr_mask(x1 - x0, y1 - y0, r), x0, y0, col, a)
_RG = {}
def rring(img, x0, y0, x1, y1, r, bw, col, a=1.0):
    w, h = int(x1 - x0), int(y1 - y0); key = (w, h, int(r), bw)
    if key not in _RG:
        m = rr_mask(w, h, r).copy(); m[bw:h - bw, bw:w - bw] -= rr_mask(w - 2 * bw, h - 2 * bw, r - bw)
        _RG[key] = np.clip(m, 0, 1)
    stamp(img, _RG[key], x0, y0, col, a)
_SH = {}
def shadow(img, x0, y0, x1, y1, r, a=0.16, blur=20, dy=12):
    w, h = int(x1 - x0), int(y1 - y0); key = (w, h, int(r), blur)
    if key not in _SH:
        p = blur * 3; m = np.zeros((h + 2 * p, w + 2 * p), np.float32); m[p:p + h, p:p + w] = rr_mask(w, h, r)
        _SH[key] = (cv2.GaussianBlur(m, (0, 0), blur), p)
    m, p = _SH[key]; stamp(img, m, x0 - p, y0 - p + dy, NAVY, a)
def card(img, x0, y0, x1, y1, r=36):
    shadow(img, x0, y0, x1, y1, r); rrect(img, x0, y0, x1, y1, r, (214, 222, 233)); rrect(img, x0 + 2, y0 + 2, x1 - 2, y1 - 2, r - 2, WHITE)

def poly(img, pts, col, a=1.0):
    P = np.asarray(pts, np.float32)
    x0 = int(max(0, P[:, 0].min() - 2)); y0 = int(max(0, P[:, 1].min() - 2))
    x1 = int(min(W, P[:, 0].max() + 3)); y1 = int(min(H, P[:, 1].max() + 3))
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], 255, cv2.LINE_AA, 2)
    stamp(img, m.astype(np.float32) / 255, x0, y0, col, a)
def line(img, pts, col, w, a=1.0):
    P = np.asarray(pts, np.float32)
    x0 = int(max(0, P[:, 0].min() - w - 2)); y0 = int(max(0, P[:, 1].min() - w - 2))
    x1 = int(min(W, P[:, 0].max() + w + 3)); y1 = int(min(H, P[:, 1].max() + w + 3))
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.polylines(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], False, 255, max(1, int(round(w))), cv2.LINE_AA, 2)
    stamp(img, m.astype(np.float32) / 255, x0, y0, col, a)
def circle(img, x, y, r, col, a=1.0):
    th = np.linspace(0, 2 * np.pi, max(24, int(r * 1.5)), endpoint=False)
    poly(img, np.stack([x + r * np.cos(th), y + r * np.sin(th)], 1), col, a)
def ring(img, x, y, r, col, w, a=1.0, a0=0.0, a1=2 * np.pi):
    th = np.linspace(a0, a1, max(24, int(r * abs(a1 - a0) / 6)))
    line(img, np.stack([x + r * np.cos(th), y + r * np.sin(th)], 1), col, w, a)

_HT = np.linspace(0, 2 * np.pi, 90, endpoint=False)
HX = 16 * np.sin(_HT) ** 3; HY = -(13 * np.cos(_HT) - 5 * np.cos(2 * _HT) - 2 * np.cos(3 * _HT) - np.cos(4 * _HT))
def heart(img, x, y, s, col=RED, a=1.0, gloss=True):
    poly(img, np.stack([x + HX * s / 32, y + HY * s / 32 + s * 0.06], 1), col, a)
    if gloss and s > 30:
        th = np.linspace(0, 2 * np.pi, 30)
        poly(img, np.stack([x - s * 0.2 + s * 0.09 * np.cos(th), y - s * 0.12 + s * 0.06 * np.sin(th)], 1), WHITE, 0.45 * a)

# ---------------- heartbeat ----------------
def kick(t):
    d = (t - 0.18) % BEAT
    return math.exp(-d * 7) + 0.5 * (math.exp(-(d - 0.28) * 9) if d > 0.28 else 0)
def ecg_v(tt):
    p = (tt % BEAT) / BEAT
    g = lambda c, s, a: a * np.exp(-((p - c) / s) ** 2)
    return g(0.08, 0.03, 0.12) + g(0.19, 0.012, -0.12) + g(0.216, 0.011, 1.0) + g(0.24, 0.012, -0.28) + g(0.46, 0.05, 0.28)
def ecg(img, x0, x1, yc, amp, t, col, speed=300, w=4, glow=True, a=1.0, flat_until=None):
    width = x1 - x0; xs = x0 + (t * speed) % width
    X = np.arange(x0, x1, 3, dtype=np.float32)
    back_ = np.where(X <= xs, xs - X, xs - X + width)
    tt = t - back_ / speed
    v = ecg_v(tt)
    if flat_until is not None: v = np.where(tt < flat_until, 0.0, v)
    Y = yc - amp * v
    for seg in (X <= xs - 4, X >= xs + 34):
        idx = np.where(seg)[0]
        if len(idx) < 2: continue
        P = np.stack([X[idx], Y[idx]], 1)
        if glow: line(img, P, col, w * 3.2, 0.18 * a)
        line(img, P, col, w, a)
    i = int(np.argmin(np.abs(X - xs)))
    circle(img, xs, Y[min(i, len(Y) - 1)], w * 1.6, WHITE if glow else col, a)

# ---------------- background / header ----------------
BG = np.empty((H, W, 3), np.float32); BG[:] = (243, 246, 250)
for x in range(0, W, 40): BG[:, x] = (231, 237, 244) if x % 200 else (222, 230, 239)
for y in range(0, H, 40): BG[y, :] = (231, 237, 244) if y % 200 else (222, 230, 239)
_yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
BG = BG * (1 - 0.03 * _yy)
def header(img, t):
    img[:140] = SCREEN; img[138:140] = (40, 60, 95)
    k = kick(t); heart(img, 66, 70, 54 * (1 + 0.14 * k), RED)
    text(img, "FLOW MONITOR · CH 1", "mm", 22, 112, 50, PALE, anchor="lm")
    text(img, "HR 72 bpm", "mm", 34, 112, 96, WHITE, anchor="lm")
    ecg(img, 600, 1036, 82, 46, t, MINT, speed=260, w=3)

# ---------------- fluid & tanks ----------------
_GR = {}
def grad(h, c0, c1):
    key = (h, c0, c1)
    if key not in _GR:
        u = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        _GR[key] = np.array(c0, np.float32) * (1 - u) + np.array(c1, np.float32) * u
    return _GR[key]
def fluid(img, x0, y0, x1, y1, level, t, r=24, c0=RED_T, c1=RED_B, amp=1.0, seed=0.0, kk=0.0, nb=14, a=1.0):
    x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1); w, h = x1 - x0, y1 - y0
    if level <= 0.001: return None
    xs = np.arange(w, dtype=np.float32)
    surf = h * (1 - level) + amp * (6 * np.sin(xs * 0.017 - t * 2.6 + seed) + 3.5 * np.sin(xs * 0.043 + t * 3.7 + seed * 2)) \
        + kk * 11 * np.sin(xs * 0.028 - t * 8 + seed)
    yy = np.arange(h, dtype=np.float32)[:, None]
    d = yy - surf[None, :]
    m = np.clip(d + 0.5, 0, 1) * rr_mask(w, h, r) * a
    col = np.broadcast_to(grad(h, c0, c1), (h, w, 3)).copy()
    band = np.clip(1 - np.abs(d - 5) / 6, 0, 1)[..., None]
    col = col * (1 - 0.55 * band) + 255 * 0.55 * band
    reg = img[y0:y1, x0:x1]; mm = m[..., None]
    reg[:] = reg * (1 - mm) + col * mm
    # bubbles
    rb = np.random.default_rng(int(seed * 100) + 7)
    for i in range(nb):
        bx = rb.uniform(20, w - 20); sp = rb.uniform(40, 110); ph = rb.uniform(0, 500); br = rb.uniform(2.5, 7)
        by = h - 12 - ((t * sp + ph) % max(1, h))
        sx = int(min(w - 1, max(0, bx)))
        if by > surf[sx] + 12 and by < h - 8:
            bxx = bx + 5 * math.sin(t * 3 + ph)
            ring(img, x0 + bxx, y0 + by, br, WHITE, 2, 0.55 * a)
    return surf
def tank(img, x0, y0, x1, y1, level, t, kk=0.0, ticks=None, c0=RED_T, c1=RED_B, seed=0.0, r=30, pipe=True, jet=True):
    shadow(img, x0, y0, x1, y1, r, a=0.12, blur=14, dy=8)
    rrect(img, x0, y0, x1, y1, r, GLASS)
    surf = fluid(img, x0, y0, x1, y1, level, t, r=r, c0=c0, c1=c1, seed=seed, kk=kk)
    cx = (x0 + x1) / 2
    if pipe:
        rrect(img, cx - 22, y0 - 70, cx + 22, y0 + 44, 10, (190, 202, 218)); rring(img, int(cx - 22), y0 - 70, int(cx + 22), y0 + 44, 10, 3, NAVY)
        if jet and kk > 0.15 and surf is not None:
            sy = y0 + surf[int(cx - x0)]
            wj = 9 + 9 * kk
            rrect(img, int(cx - wj), y0 + 40, int(cx + wj), int(max(y0 + 50, sy + 6)), int(wj), c0, min(1, kk * 1.4))
            for j in range(3):
                circle(img, cx + (j - 1) * 26 * kk, sy - 10 - 14 * kk * (1 - abs(j - 1) * 0.4), 6 * kk, c0, min(1, kk * 1.4))
    rrect(img, x0 + 18, y0 + 34, x0 + 34, y1 - 34, 8, WHITE, 0.5)
    rrect(img, x0 + 42, y0 + 60, x0 + 48, y1 - 120, 3, WHITE, 0.35)
    rring(img, x0, y0, x1, y1, r, 5, NAVY)
    if ticks:
        for frac, lab in ticks:
            y = y1 - 14 - frac * (y1 - y0 - 28)
            line(img, [(x1 - 30, y), (x1 - 6, y)], NAVY, 3, 0.7)
            if lab: text(img, lab, "mm", 24, x1 + 16, y, GREY, anchor="lm")

def chip(img, s, x, y, bg, fg, size=30, a=1.0, k="mm"):
    tw = font(k, size).getlength(s); w = int(tw + size * 1.4); h = int(size * 1.9)
    rrect(img, int(x - w / 2), int(y - h / 2), int(x - w / 2) + w, int(y - h / 2) + h, h // 2, bg, a)
    text(img, s, k, size, x, y, fg, a)
def status(img, s, x, y, t, a=1.0):
    chip(img, "   " + s, x, y, (226, 248, 242), (10, 120, 100), 24, a)
    tw = font("mm", 24).getlength("   " + s)
    circle(img, x - tw / 2 + 12, y, 7, MINT, a * (0.5 + 0.5 * (math.sin(t * 6) > 0)))

# ---------------- narration ----------------
LINES = spec["lines"]
voice, words, total = narrate(spec, lead=0.08)
def kw(ln, word, after=0):
    for i in range(ln["_w0"] + after, ln["_w1"]):
        if word.lower() in words[i][0].lower(): return words[i][1] - ln["_s"]
    return 0.0
def wt(ln, k): return words[min(ln["_w0"] + k, ln["_w1"] - 1)][1] - ln["_s"]
def dur(ln): return ln["_se"] - ln["_s"]
SC = {ln["scene"]["type"]: ln for ln in LINES}
def line_at(t):
    cur = LINES[0]
    for ln in LINES:
        if ln["_s"] <= t: cur = ln
    return cur
def fmt(n): return f"{int(round(n)):,}"

# ---------------- LCD counter ----------------
FINAL = "2,500,000,000"
def lcd(img, lt, t, lock_t0=None, lock_dt=0.09, label="LIFETIME TOTAL", y0=640, y1=1110):
    rrect(img, 120, y0, 960, y1, 28, SCREEN)
    for yy in range(y0 + 12, y1 - 12, 6): img[yy, 140:940] *= 0.93
    text(img, label, "mm", 28, 540, y0 + 62, MINT)
    size = fit(FINAL, "mm", 96, 790); cw = font("mm", size).getlength("0")
    xs0 = 540 - font("mm", size).getlength(FINAL) / 2; yc = (y0 + y1) / 2 + 10
    rnd = np.random.default_rng(int(t * 16))
    for i, ch in enumerate(FINAL):
        x = xs0 + font("mm", size).getlength(FINAL[:i]) + cw / 2
        if ch == ",":
            text(img, ",", "mm", size, x, yc, (90, 110, 140)); continue
        locked = lock_t0 is not None and lt >= lock_t0 + i * lock_dt
        if locked:
            fl = seq(lt, lock_t0 + i * lock_dt, 0.25)
            text(img, ch, "mm", size, x, yc, (255, 90, 105))
            if fl < 1: rrect(img, int(x - cw * 0.6), int(yc - size * 0.75), int(x + cw * 0.6), int(yc + size * 0.75), 10, WHITE, 0.5 * (1 - fl))
        else:
            d = str(rnd.integers(0, 10)); d2 = str(rnd.integers(0, 10))
            off = (t * 40 + i * 13) % 1
            text(img, d, "mm", size, x, yc - 30 * off, (200, 60, 80), 0.75)
            text(img, d2, "mm", size, x, yc + 70 - 30 * off, (200, 60, 80), 0.12)
            text(img, "?", "mm", size, x, yc, (255, 255, 255), 0.18)
    rrect(img, 120, int(yc - 92), 960, int(yc - 70), 0, SCREEN, 0.0)

# ---------------- scenes ----------------
def s_hook(img, lt, t, ln):
    title(img, "YOUR HEART PUMPS", 104, 255, lt, -1, NAVY)
    title(img, "7,500 LITRES", 176, 410, lt, -1, RED, maxw=1000)
    title(img, "EVERY DAY", 104, 562, lt, -1, NAVY)
    card(img, 80, 680, 1000, 1480)
    lv = 7500 / 8000
    tank(img, 140, 790, 560, 1420, lv, t, kick(t), ticks=[(0, "0"), (0.25, "2k"), (0.5, "4k"), (0.75, "6k"), (1.0, "8k")], seed=0.4)
    text(img, "VOLUME / 24 h", "mm", 26, 650, 800, GREY, anchor="lm")
    text(img, "7,500", "mm", 88, 648, 890, RED, anchor="lm", maxw=320)
    text(img, "LITRES", "mm", 30, 650, 970, NAVY, anchor="lm")
    line(img, [(650, 1030), (950, 1030)], LIGHT, 3)
    heart(img, 800, 1150, 120 * (1 + 0.12 * kick(t)))
    text(img, "PUMP: HEART", "mm", 24, 800, 1260, GREY)
    status(img, "RUNNING", 800, 1340, t)

def s_tease(img, lt, t, ln):
    title(img, "THAT'S NOT EVEN", 96, 270, lt, 0.0, NAVY)
    title(img, "THE BIGGEST NUMBER", 104, 410, lt, kw(ln, "biggest") - 0.15, RED)
    card(img, 80, 580, 1000, 1220)
    lcd(img, lt, t, None, label="LIFETIME TOTAL", y0=620, y1=1180)
    if int(t * 3) % 2 == 0: text(img, "CALCULATING…", "mm", 26, 540, 1120, PALE)
    chip(img, "WAIT FOR IT", 540, 1350, NAVY, WHITE, 34, a=seq(lt, 0.4, 0.3))

def s_minute(img, lt, t, ln):
    D = dur(ln); p = ease(seq(lt, 0.15, D - 0.5))
    title(img, "EVERY MINUTE", 104, 262, lt, 0.0, NAVY)
    title(img, "≈ 6 LITRES", 160, 412, lt, kw(ln, "almost") - 0.1, RED)
    card(img, 80, 600, 1000, 1480)
    tank(img, 150, 720, 520, 1420, 5.7 / 6 * p, t, kick(t) * (p < 0.99), ticks=[(i / 6, f"{i} L") for i in range(7)], seed=1.3)
    cx, cy, R = 790, 900, 140
    ring(img, cx, cy, R, LIGHT, 22)
    if p > 0.003: ring(img, cx, cy, R, RED, 22, 1.0, -np.pi / 2, -np.pi / 2 + 2 * np.pi * p)
    text(img, f"00:{int(60 * p):02d}" if p < 1 else "01:00", "mm", 46, cx, cy, NAVY)
    text(img, "TIMER", "mm", 22, cx, cy + 52, GREY)
    text(img, "OUTPUT", "mm", 26, cx, 1130, GREY)
    text(img, f"{5.7 * p:.1f} L", "mm", 68, cx, 1210, RED)
    text(img, "PER MINUTE", "mm", 26, cx, 1285, NAVY)
    status(img, "FILLING" if p < 1 else "1 MIN DONE", cx, 1380, t)

def s_beats(img, lt, t, ln):
    D = dur(ln); p = eout(seq(lt, 0.2, D * 0.82))
    title(img, "100,000 BEATS", 140, 290, lt, kw(ln, "beats") - 0.4, RED)
    title(img, "EVERY DAY", 100, 440, lt, kw(ln, "day") - 0.15, NAVY)
    card(img, 80, 560, 1000, 1480)
    rrect(img, 120, 600, 960, 1100, 26, SCREEN)
    for x in range(140, 940, 50): img[620:1080, x] = img[620:1080, x] * 0.8 + np.array((30, 60, 70)) * 0.2
    for y in range(620, 1080, 50): img[y, 140:940] = img[y, 140:940] * 0.8 + np.array((30, 60, 70)) * 0.2
    heart(img, 175, 655, 44 * (1 + 0.15 * kick(t)))
    text(img, "HR 72", "mm", 28, 210, 655, WHITE, anchor="lm")
    text(img, "LEAD II", "mm", 22, 920, 655, PALE, anchor="rm")
    ecg(img, 150, 930, 900, 210, t, MINT, speed=420, w=5)
    text(img, fmt(100000 * p), "mm", 112, 540, 1250, RED, maxw=820)
    text(img, "BEATS / 24 h", "mm", 30, 540, 1360, GREY)
    line(img, [(300, 1410), (780, 1410)], LIGHT, 3)

def s_barrels(img, lt, t, ln):
    D = dur(ln)
    title(img, "≈ 2,000 GALLONS", 110, 262, lt, 0.0, NAVY)
    title(img, "OVER 30 BARRELS", 128, 410, lt, kw(ln, "over") - 0.15, RED)
    card(img, 80, 540, 1000, 1480)
    T0 = 0.2; span = D - 0.9
    for k in range(36):
        i, j = k % 6, k // 6
        cx, cy = 165 + i * 150, 628 + j * 140
        x0, y0, x1, y1 = cx - 52, cy - 62, cx + 52, cy + 62
        f = ease(seq(lt, T0 + span * k / 36, 0.35))
        rrect(img, x0, y0, x1, y1, 20, GLASS)
        if f > 0: fluid(img, x0, y0, x1, y1, f * 0.9, t, r=20, amp=0.35, seed=k * 0.7, nb=2)
        for fy in (0.3, 0.7): line(img, [(x0 + 4, y0 + fy * 124), (x1 - 4, y0 + fy * 124)], NAVY, 3, 0.55)
        rring(img, x0, y0, x1, y1, 20, 4, NAVY)
        if 0 < f < 1:
            line(img, [(cx, y0 - 10), (cx, y0 + 10)], RED_T, 8)
    n = sum(1 for k in range(36) if lt >= T0 + span * k / 36 + 0.2)
    chip(img, f"BARRELS FILLED: {n}", 540, 1432, RED, WHITE, 30, a=seq(lt, T0, 0.2))

def s_pool(img, lt, t, ln):
    D = dur(ln); p = ease(seq(lt, 0.2, D - 0.6)); day = int(round(333 * p))
    title(img, "IN UNDER A YEAR", 98, 258, lt, 0.0, NAVY)
    title(img, "AN OLYMPIC POOL", 124, 400, lt, kw(ln, "Olympic") - 0.2, RED)
    card(img, 80, 520, 1000, 1480)
    MON = "JFMAMJJASOND"
    for i, ch in enumerate(MON):
        x0 = 128 + i * 70; lit = p * 333 >= i * 30.4 + 5
        rrect(img, x0, 580, x0 + 58, 640, 14, RED if lit else LIGHT)
        text(img, ch, "mm", 26, x0 + 29, 610, WHITE if lit else GREY)
    text(img, f"DAY {day}", "mm", 58, 540, 720, NAVY)
    # pool section
    px0, px1, py0, py1 = 130, 950, 860, 1250
    rrect(img, px0 - 20, py0 - 26, px1 + 20, py0 - 8, 6, (200, 210, 224))
    rrect(img, px0, py0, px1, py1, 22, (214, 236, 247))
    for x in range(px0 + 40, px1, 40): img[py0 + 6:py1 - 6, x] *= 0.94
    for y in range(py0 + 40, py1, 40): img[y, px0 + 6:px1 - 6] *= 0.94
    surf = fluid(img, px0, py0, px1, py1, 0.92 * p, t, r=22, c0=BLUE_T, c1=BLUE_B, amp=0.7, seed=2.0, nb=10, a=0.9)
    if surf is not None and p > 0.15:
        for x in range(px0 + 30, px1 - 20, 34):
            circle(img, x, py0 + surf[x - px0] + 4, 6, RED if (x // 34) % 2 else WHITE)
    for x in (px0 + 205, px0 + 410, px0 + 615): line(img, [(x, py1 - 40), (x, py1 - 10)], NAVY, 6, 0.35)
    rring(img, px0, py0, px1, py1, 22, 5, NAVY)
    # inlet: pipe from the heart
    heart(img, 165, 790, 64 * (1 + 0.12 * kick(t)))
    rrect(img, 200, 782, 330, 802, 10, (190, 202, 218)); rrect(img, 310, 782, 330, py0 + 30, 10, (190, 202, 218))
    if p < 1 and surf is not None:
        rrect(img, 312, py0 + 26, 328, int(py0 + surf[190] + 6), 8, BLUE_T)
    vol = min(7500 * 333 * p, 2500000)
    text(img, f"{fmt(vol)} L", "mm", 62, 540, 1330, BLUE_B, maxw=760)
    text(img, "OLYMPIC POOL ≈ 2.5 MILLION L", "mm", 24, 540, 1410, GREY)
    if p >= 0.999: chip(img, "FULL", 880, 720, RED, WHITE, 34)

def s_lifetime(img, lt, t, ln):
    tb = kw(ln, "billion")
    title(img, "IN A LIFETIME", 110, 262, lt, 0.0, NAVY)
    title(img, "2.5 BILLION BEATS", 112, 408, lt, tb - 0.1, RED)
    card(img, 80, 540, 1000, 1480)
    lcd(img, lt, t, lock_t0=max(0.4, tb - 1.15), lock_dt=0.1, label="LIFETIME BEATS", y0=580, y1=1060)
    k = kick(t)
    for j in range(3):
        u = ((t - 0.18) % BEAT) / BEAT + j / 3 - (1 if j else 0)
        u = (((t - 0.18) / BEAT + j / 3) % 1)
        ring(img, 540, 1270, 80 + 150 * u, RED, 5, 0.35 * (1 - u))
    heart(img, 540, 1270, 170 * (1 + 0.12 * k))
    chip(img, "MORE THAN", 540, 1105, RED, WHITE, 28, a=seq(lt, tb + 0.2, 0.25))

def s_end(img, lt, t, ln):
    t_it = wt(ln, 2) - 0.1; u = ease(seq(lt, t_it, 0.55))
    title(img, "SOUNDS FAKE?", 124, 330, lt, 0.0, NAVY)
    x0, x1, y0, y1 = 270, 810, 680, 880
    shadow(img, x0, y0, x1, y1, 100, a=0.12)
    rrect(img, x0, y0, x1, y1, 100, LIGHT)
    kx = x0 + 100 + (x1 - x0 - 200) * u
    w, h = x1 - x0, y1 - y0
    yy = np.arange(h, dtype=np.float32)[:, None]; xx = np.arange(w, dtype=np.float32)[None, :]
    edge = (kx - x0) + 10 * np.sin(yy * 0.05 + t * 7) * (0.3 + u)
    m = np.clip(edge - xx + 0.5, 0, 1) * rr_mask(w, h, 100) * min(1, u * 4)
    col = np.broadcast_to(grad(h, RED_T, RED_B), (h, w, 3))
    reg = img[y0:y1, x0:x1]; reg[:] = reg * (1 - m[..., None]) + col * m[..., None]
    rring(img, x0, y0, x1, y1, 100, 5, NAVY)
    shadow(img, int(kx - 82), y0 + 18, int(kx + 82), y1 - 18, 82, a=0.25, blur=10, dy=6)
    circle(img, kx, (y0 + y1) / 2, 82, WHITE); ring(img, kx, (y0 + y1) / 2, 82, NAVY, 4)
    heart(img, kx, (y0 + y1) / 2, 96 * (1 + (0.12 * kick(t) if u > 0.9 else 0)), RED if u > 0.5 else GREY)
    text(img, "FAKE", "sg", 84, 370, 960, GREY, a=1 - 0.65 * u)
    text(img, "TRUE", "sg", 84, 710, 960, RED if u > 0.5 else (200, 208, 220))
    title(img, "IT'S TRUE.", 124, 1130, lt, t_it + 0.3, NAVY)
    ecg(img, 170, 910, 1300, 90, t, RED, speed=380, w=5, glow=False, flat_until=ln["_s"] + t_it + 0.3)
    chip(img, "FOLLOW FOR MORE", 540, 1435, NAVY, WHITE, 38, a=seq(lt, wt(ln, 4) - 0.15, 0.25))

SCN = {"hook": s_hook, "tease": s_tease, "minute": s_minute, "beats": s_beats, "barrels": s_barrels,
       "pool": s_pool, "lifetime": s_lifetime, "end": s_end}

# ---------------- music ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(111)
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def pluck(at, m_, g=0.02, dur_=0.6):
    x = np.arange(int(dur_ * SR)) / SR; f = mf(m_)
    s = (np.sin(2 * np.pi * f * x) + 0.35 * np.sin(4 * np.pi * f * x) + 0.12 * np.sin(6 * np.pi * f * x)) * np.exp(-x * 7)
    place(music, at, (s * np.minimum(1, x * 800)).astype(np.float32), g)
def pad(at, notes, d, g=0.012):
    x = np.arange(int(d * SR)) / SR; env = np.minimum(1, x / 0.8) * np.minimum(1, (d - x) / 0.8); s = np.zeros_like(x)
    for m_ in notes:
        f = mf(m_)
        for dt in (-0.15, 0.15): s += np.sin(2 * np.pi * f * (1 + dt / 100) * x)
    place(music, at, (s * env).astype(np.float32), g)
def thump(at, g=0.12, f0=52):
    x = np.arange(int(0.3 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (f0 + 40 * np.exp(-x * 30)) * x) * np.exp(-x * 13)).astype(np.float32), g)
def beep(at, g=0.012):
    x = np.arange(int(0.08 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * 988 * x) * np.minimum(1, (0.08 - x) * 200) * np.minimum(1, x * 400)).astype(np.float32), g)
def bloop(at, g=0.03, f0=700, f1=220):
    x = np.arange(int(0.14 * SR)) / SR; f = f0 + (f1 - f0) * x / 0.14
    place(music, at, (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * x / 0.14)).astype(np.float32), g)
def hiss(at, d, g=0.02):
    m_ = int(d * SR); nz = rngm.normal(0, 1, m_); nz = np.convolve(nz, np.ones(10) / 10, "same")
    x = np.arange(m_) / SR; env = np.minimum(1, x / 0.3) * np.minimum(1, (d - x) / 0.3)
    place(music, at, (nz * env).astype(np.float32), g)
def tick(at, g=0.03):
    x = np.arange(int(0.03 * SR)) / SR
    place(music, at, (rngm.normal(0, 1, len(x)) * np.exp(-x * 200) + np.sin(2 * np.pi * 2400 * x) * np.exp(-x * 120)).astype(np.float32), g)
CH = [[48, 52, 55, 60], [45, 52, 57, 60], [41, 48, 53, 57], [43, 50, 55, 59]]   # C Am F G
k_ = 0
while k_ * BEAT < total + BEAT:
    tb_ = k_ * BEAT; bar = (k_ // 4) % 4
    if k_ % 4 == 0: pad(tb_, CH[bar], 4 * BEAT + 0.8)
    thump(tb_ + 0.18, 0.13); thump(tb_ + 0.46, 0.07, 64); beep(tb_ + 0.18)
    ch = CH[bar]
    for e in range(2):
        pluck(tb_ + e * BEAT / 2, ch[(k_ * 2 + e) % 4] + 24 if e else ch[(k_ * 2 + e) % 4] + 12, 0.011)
    k_ += 1
hook_hit(music, 0.32)
for i, ln in enumerate(LINES):
    if i > 0: whoosh(music, ln["_s"], 0.12, 0.45); bloop(ln["_s"] + 0.05, 0.03, 300, 120)
mi = SC["minute"]; hiss(mi["_s"] + 0.15, dur(mi) - 0.5, 0.018)
ba = SC["barrels"]; span = dur(ba) - 0.9
for k in range(36): bloop(ba["_s"] + 0.2 + span * k / 36 + 0.1, 0.014, 500 + 10 * k, 260 + 6 * k)
po = SC["pool"]; hiss(po["_s"] + 0.2, dur(po) - 0.6, 0.016)
te = SC["tease"]
for k in range(int(dur(te) / 0.07)): tick(te["_s"] + k * 0.07, 0.008)
li = SC["lifetime"]; tl0 = max(0.4, kw(li, "billion") - 1.15)
for i, ch in enumerate(FINAL):
    if ch != ",": tick(li["_s"] + tl0 + i * 0.1, 0.04)
pluck(li["_s"] + kw(li, "billion"), 72, 0.04, 1.2); pluck(li["_s"] + kw(li, "billion") + 0.08, 79, 0.03, 1.2)
en = SC["end"]; tg = en["_s"] + wt(en, 2) - 0.1
bloop(tg, 0.04, 400, 900); pluck(tg + 0.3, 72, 0.035, 1.0); pluck(tg + 0.38, 76, 0.03, 1.0); pluck(tg + 0.46, 79, 0.03, 1.2)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.42)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 70
    def width(sz): return sum(font("sg", sz).getlength(w_) for w_ in ws) + 26 * (len(ws) - 1)
    while width(size) > 840 and size > 44: size -= 4
    tw = width(size); bw = int(tw + 90); bh = int(size * 1.7)
    x0 = int(540 - bw / 2); y0 = int(CAP_Y - bh / 2)
    shadow(img, x0, y0, x0 + bw, y0 + bh, bh // 2, a=0.18, blur=12, dy=6)
    rrect(img, x0, y0, x0 + bw, y0 + bh, bh // 2, NAVY); rrect(img, x0 + 3, y0 + 3, x0 + bw - 3, y0 + bh - 3, bh // 2 - 3, WHITE)
    x = 540 - tw / 2
    for i, w_ in zip(g, ws):
        wl = font("sg", size).getlength(w_); act = words[i][1] <= t < words[i][2]
        if act: rrect(img, int(x - 12), int(CAP_Y - size * 0.62), int(x + wl + 12), int(CAP_Y + size * 0.62), 14, RED)
        text(img, w_, "sg", size, x, CAP_Y, WHITE if act else NAVY, anchor="lm")
        x += wl + 26

# ---------------- fluid wipe ----------------
TR = 0.5
_WG = grad(H, RED_T, RED_B)
def wipe(old, new, u, t):
    e = u * 2 if u < 0.5 else (u - 0.5) * 2
    lvl = H * (1 - ease(e)) if u < 0.5 else H * ease(e)
    base = old if u < 0.5 else new
    xs = np.arange(W, dtype=np.float32)
    surf = lvl + 26 * np.sin(xs * 0.012 + t * 9) + 12 * np.sin(xs * 0.031 - t * 6)
    yy = np.arange(H, dtype=np.float32)[:, None]
    d = yy - surf[None, :]
    m = np.clip(d + 0.5, 0, 1)[..., None]
    band = np.clip(1 - np.abs(d - 8) / 9, 0, 1)[..., None]
    col = _WG * (1 - 0.5 * band) + 255 * 0.5 * band
    return base * (1 - m) + col * m

# ---------------- frame ----------------
def scene_img(ln, lt, t):
    img = BG.copy(); SCN[ln["scene"]["type"]](img, lt, t, ln); return img
def frame_img(t, fi):
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    img = scene_img(ln, lt, t)
    if i > 0 and lt < TR:
        prev = LINES[i - 1]
        old = scene_img(prev, prev["_se"] - prev["_s"] + lt, t) if lt < TR / 2 else None
        img = wipe(old if old is not None else img, img, lt / TR, t)
    header(img, t)
    caption(img, t)
    pr = min(1.0, t / total); y0 = 1866
    rrect(img, 60, y0, 1020, y0 + 16, 8, (218, 226, 236))
    px = int(60 + 960 * pr)
    if px > 76: rrect(img, 60, y0, px, y0 + 16, 8, RED)
    heart(img, px, y0 + 8, 34 * (1 + 0.15 * kick(t)), RED, gloss=False)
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
        render(total, frame, work + "_audio.wav", out_path, crf=22); print(f"done {total:.1f}s")
