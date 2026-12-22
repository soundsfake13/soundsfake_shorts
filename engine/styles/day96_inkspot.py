"""Day 96 — INK-SPOT SFX style (the pistol shrimp's snap is louder than a gunshot).
A modern indie graphic-novel page printed with black ink and only three spot colours: electric AQUA (water),
SIGNAL RED (the snapper claw and the sound effects) and LEMON (light). Unlike day 22's cream 1960s newsprint with
Ben-Day dots, this page is jet black: the panels are slanted shards of cool white paper with jittery BRUSH borders
(re-inked at 12 fps) and an aqua plate printed out of register behind each border. All shading is LINE HATCHING and
cross-hatching (no dots). The hero is an original cartoon snapping shrimp drawn from inked shapes: white hatched body,
segmented tail, whip antennae, and one oversized red snapper claw whose top finger really cocks open and slams shut.
Sound effects are Anton capitals with a deep aqua block extrusion and fat ink outline (SNAP! CLAK! FWOOSH! BANG!),
narration boxes are hand-lettered Permanent Marker on white cards. Motion: focus lines and speed lines re-drawn at
12 fps, shock rings, screen shake on the bang, an ink-brush SWIPE across the page on every cut. Ending: an inked
toggle with a red claw knob flips FAKE -> TRUE over a lemon starburst, then the hook page dissolves back in.
Music: original surf-noir cue in E minor (twangy plucked lead with vibrato, walking bass, brushed kit), plus snap
cracks, a deep bang, sonar pings and a crackle bed.
Usage: python3 engine/styles/day96_inkspot.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]
_F = {}
def F(size, kind="sfx"):
    k = (kind, int(size))
    if k not in _F:
        _F[k] = ImageFont.truetype(f"{FONTS}/{'Anton-Regular.ttf' if kind == 'sfx' else 'PermanentMarker-Regular.ttf'}", int(size))
    return _F[k]

INK = (14, 15, 20)
PAGEC = (20, 22, 28)
PAPER = (242, 243, 238)
AQUA = (40, 198, 210)
AQUA_L = (150, 232, 236)
AQUA_D = (14, 104, 122)
RED = (236, 46, 54)
RED_D = (150, 20, 30)
LEMON = (255, 226, 46)
WHITE = (255, 255, 255)

# ---------- drawing helpers ----------
def P(pts): return (np.array(pts, np.float32).reshape(-1, 1, 2) * 8).astype(np.int32)
def fill(a, pts, col):
    if len(pts) >= 3: cv2.fillPoly(a, [P(pts)], col, cv2.LINE_AA, shift=3)
def line(a, pts, col, w=3, closed=False):
    if len(pts) >= 2: cv2.polylines(a, [P(pts)], closed, col, max(1, int(round(w))), cv2.LINE_AA, shift=3)
def ell(cx, cy, rx, ry, n=48, rot=0.0, a0=0.0, a1=2 * math.pi):
    c, s = math.cos(rot), math.sin(rot); out = []
    full = a1 - a0 >= 2 * math.pi - 1e-6
    for k in range(n):
        th = a0 + (a1 - a0) * k / (n if full else n - 1)
        x, y = rx * math.cos(th), ry * math.sin(th)
        out.append((cx + x * c - y * s, cy + x * s + y * c))
    return out
def mix(c1, c2, u): u = max(0.0, min(1.0, u)); return tuple(int(c1[i] * (1 - u) + c2[i] * u) for i in range(3))
def shape(a, pts, col, lw=6):
    fill(a, pts, col); line(a, pts, INK, lw, True)

# line-hatch screens (two angles) for shading
SP = 12.0
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
HA = ((_xx * math.cos(0.785) + _yy * math.sin(0.785)) % SP).astype(np.float32)
HB = ((_xx * math.cos(-0.785) + _yy * math.sin(-0.785)) % SP).astype(np.float32)
HH = (_yy % 9.0).astype(np.float32)
def hatch(a, x0, y0, dens, mask=None, col=INK, cross=False, field=None):
    """Draw hatch lines on a[y0:y0+h, x0:x0+w] (a already sliced) with width from dens (0..1)."""
    h, w = a.shape[:2]
    fA = (field if field is not None else HA)[y0:y0 + h, x0:x0 + w]
    wd = np.clip(dens, 0, 1) * SP * 0.55
    al = np.clip(wd / 2 - np.abs(fA - SP / 2) + 0.6, 0, 1)
    if cross:
        wd2 = np.clip(np.asarray(dens) - 0.45, 0, 1) * SP * 0.9
        al = np.maximum(al, np.clip(wd2 / 2 - np.abs(HB[y0:y0 + h, x0:x0 + w] - SP / 2) + 0.6, 0, 1))
    if mask is not None: al = al * mask
    al = al[..., None]
    a[:] = (a * (1 - al) + np.array(col, np.float32) * al).astype(np.uint8)
def hatch_poly(a, pts, dens_fn, col=INK, cross=False):
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    x0, y0 = max(0, int(min(xs)) - 2), max(0, int(min(ys)) - 2); x1, y1 = min(W, int(max(xs)) + 3), min(H, int(max(ys)) + 3)
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [P([(x - x0, y - y0) for x, y in pts])], 255, cv2.LINE_AA, shift=3)
    yy, xx = _yy[y0:y1, x0:x1], _xx[y0:y1, x0:x1]
    hatch(a[y0:y1, x0:x1], x0, y0, dens_fn(xx, yy), m.astype(np.float32) / 255, col, cross)

def glow(a, cx, cy, r, col, k=1.0):
    x0, y0, x1, y1 = max(0, int(cx - r)), max(0, int(cy - r)), min(W, int(cx + r)), min(H, int(cy + r))
    if x1 <= x0 or y1 <= y0: return
    d = np.sqrt((_xx[y0:y1, x0:x1] - cx) ** 2 + (_yy[y0:y1, x0:x1] - cy) ** 2) / r
    g = (np.clip(1 - d, 0, 1) ** 2 * k)[..., None]
    reg = a[y0:y1, x0:x1].astype(np.float32)
    a[y0:y1, x0:x1] = np.clip(reg + (np.array(col, np.float32) - reg * 0.2) * g, 0, 255).astype(np.uint8)

def boil(t, fps=12): return int(t * fps)
def jag(pts, seed, amp=3.0, step=26):
    """Resample a closed polygon and jitter it perpendicular (brush-inked edge)."""
    rng = np.random.default_rng(seed); out = []
    n = len(pts)
    for i in range(n):
        (x0, y0), (x1, y1) = pts[i], pts[(i + 1) % n]
        L = math.hypot(x1 - x0, y1 - y0); k = max(1, int(L / step))
        nx, ny = -(y1 - y0) / (L + 1e-6), (x1 - x0) / (L + 1e-6)
        for j in range(k):
            u = j / k; o = rng.normal(0, amp)
            out.append((x0 + (x1 - x0) * u + nx * o, y0 + (y1 - y0) * u + ny * o))
    return out

def burst(a, cx, cy, r, col, n=13, rot=0.0, lw=7, jg=0.62, seed=0):
    rng = np.random.default_rng(seed); pts = []
    for k in range(2 * n):
        rr = r * (1.0 if k % 2 == 0 else jg) * (1 + 0.14 * (rng.random() - 0.5))
        th = rot + math.pi * k / n
        pts.append((cx + rr * math.cos(th), cy + rr * math.sin(th) * 0.86))
    fill(a, [(x + 12, y + 12) for x, y in pts], AQUA_D); shape(a, pts, col, lw)

def focus_lines(a, cx, cy, r0, t, n=70, col=INK, seed=0, r1=1500):
    rng = np.random.default_rng(seed * 1000 + boil(t))
    for k in range(n):
        th = 2 * math.pi * (k + rng.random() * 0.6) / n; wd = 0.006 + 0.016 * rng.random()
        rr = r0 * (1 + 0.35 * rng.random())
        fill(a, [(cx + rr * math.cos(th), cy + rr * math.sin(th)),
                 (cx + r1 * math.cos(th - wd), cy + r1 * math.sin(th - wd)),
                 (cx + r1 * math.cos(th + wd), cy + r1 * math.sin(th + wd))], col)

def speed_lines(a, x0, x1, y0, y1, t, n=26, col=INK, seed=0):
    rng = np.random.default_rng(seed * 1000 + boil(t))
    for k in range(n):
        y = y0 + (y1 - y0) * rng.random(); xa = x0 + (x1 - x0) * rng.random() * 0.6; L = 120 + 360 * rng.random()
        line(a, [(xa, y), (min(x1, xa + L), y)], col, 2 + 4 * rng.random())

def ring(a, cx, cy, r, col, w):
    if r > 2 and w >= 1: line(a, ell(cx, cy, r, r * 0.92, 72), col, w, True)

def bubble(a, x, y, r, wob=0.0, t=0.0):
    pts = [(x + r * (1 + wob * math.sin(3 * th + t * 9)) * math.cos(th), y + r * (1 + wob * math.cos(2 * th + t * 7)) * math.sin(th))
           for th in np.linspace(0, 2 * math.pi, 64, endpoint=False)]
    fill(a, pts, AQUA_L)
    hatch_poly(a, pts, lambda xx, yy: np.clip(((xx - x) * 0.6 + (yy - y)) / r, 0, 1) * 0.5, AQUA_D)
    line(a, pts, INK, max(2, r * 0.07), True)
    if r > 10: line(a, ell(x - r * 0.15, y - r * 0.15, r * 0.6, r * 0.6, 14, 0, 3.5, 4.7), WHITE, max(2, r * 0.08))

# ---------- the water inside a panel ----------
def water(a, x0, y0, x1, y1, t, dark=0.0, seed=1):
    a[y0:y1, x0:x1] = mix(AQUA, AQUA_D, dark * 0.7)
    sub = a[y0:y1, x0:x1]
    dens = np.clip((_yy[y0:y1, x0:x1] - y0) / max(1, y1 - y0), 0, 1) * 0.55 + dark * 0.4
    hatch(sub, x0, y0, dens, None, AQUA_D if dark < 0.5 else INK)
    rng = np.random.default_rng(seed)
    for k in range(7):
        yb = y0 + (y1 - y0) * (k + 0.5) / 7 + rng.normal(0, 18); ph = rng.random() * 6
        pts = [(x, yb + 9 * math.sin(x / 70 + ph + t * 1.6)) for x in range(x0, x1 + 40, 40)]
        xs = int(x0 + (x1 - x0) * rng.random() * 0.5)
        line(a, [p for p in pts if xs <= p[0] <= xs + 260 + 200 * rng.random()], AQUA_L, 4)
    for k in range(9):
        bx = x0 + (x1 - x0) * rng.random(); by = y1 - ((t * (40 + 50 * rng.random()) + rng.random() * (y1 - y0)) % (y1 - y0))
        r = 5 + 9 * rng.random(); line(a, ell(bx + 8 * math.sin(t * 2 + k), by, r, r, 16), AQUA_L, 3, True)

# ---------- the shrimp (side view, facing right) ----------
def shrimp(a, x, y, s, t, open_=0.0, flip=False, wig=1.0):
    sg = -1 if flip else 1
    def T(pts): return [(x + sg * u * s, y + v * s) for u, v in pts]
    lw = max(3, 6 * s)
    # antennae (behind)
    for k, (ln_, up) in enumerate(((520, -170), (430, -90))):
        pts = []
        for j in range(24):
            u = j / 23
            pts.append((140 + ln_ * u, -40 + up * u * (1.2 - u * 0.6) + 14 * math.sin(t * 3 + u * 5 + k) * u * wig))
        line(a, T(pts), INK, max(2, 3.5 * s))
    # walking legs
    for k in range(5):
        ux = -10 + 30 * k; sw = 10 * math.sin(t * 8 + k) * wig
        line(a, T([(ux, 40), (ux + 10 + sw, 95), (ux - 4 + sw, 130)]), INK, max(2, 4 * s))
    # swimmerets under abdomen
    for k in range(4):
        ux = -200 + 42 * k; sw = 8 * math.sin(t * 10 + k * 1.3) * wig
        line(a, T([(ux, 34), (ux - 8 + sw, 74)]), INK, max(2, 3.5 * s))
    # tail fan
    for k, ang in enumerate((-0.55, 0.0, 0.55)):
        c, sn = math.cos(math.pi + ang), math.sin(math.pi + ang)
        base = (-262, -2)
        pts = [(base[0] + (70 * c * u - 22 * sn * math.sin(math.pi * u)), base[1] + (70 * sn * u + 22 * c * math.sin(math.pi * u))) for u in np.linspace(0, 1, 12)]
        pts += [(base[0] + (70 * c * u + 22 * sn * math.sin(math.pi * u)), base[1] + (70 * sn * u - 22 * c * math.sin(math.pi * u))) for u in np.linspace(1, 0, 12)]
        tp = T(pts); shape(a, tp, PAPER, lw); hatch_poly(a, tp, lambda xx, yy: 0.35 + 0 * xx)
    # abdomen segments (tail to head)
    segs = [(-262, -240), (-240, -196), (-196, -150), (-150, -102), (-102, -52), (-52, -6)]
    for k, (u0, u1) in enumerate(segs):
        hgt0 = 30 + 9 * k; hgt1 = 36 + 9 * k; c0 = -10 - 4 * k; c1 = -12 - 4 * k
        top = [(u0 + (u1 + 8 - u0) * q, c0 + (c1 - c0) * q - (hgt0 + (hgt1 - hgt0) * q) - 9 * math.sin(math.pi * q)) for q in np.linspace(0, 1, 9)]
        bot = [(u0 + (u1 + 10 - u0) * q, c0 + (c1 - c0) * q + (hgt0 + (hgt1 - hgt0) * q) * 0.85 + 5 * math.sin(math.pi * q)) for q in np.linspace(1, 0, 9)]
        pts = top + bot
        tp = T(pts); shape(a, tp, PAPER, lw)
        hatch_poly(a, tp, lambda xx, yy, yc=y + c1 * s: np.clip((yy - yc) / (hgt1 * s) * 0.8 + 0.2, 0, 0.85))
    # small claw (far side)
    line(a, T([(110, 40), (170, 70), (230, 62)]), INK, max(3, 9 * s))
    line(a, T([(110, 40), (170, 70), (230, 62)]), PAPER, max(2, 5 * s))
    shape(a, T(ell(250, 60, 30, 13, 20)), PAPER, max(2, 4 * s))
    # carapace + rostrum
    car = ell(52, -18, 98, 66, 40, 0, math.pi * 0.5, math.pi * 1.5) + [(70, -86), (128, -70), (186, -38), (150, -22), (150, 30), (60, 48)]
    tc = T(car); shape(a, tc, PAPER, lw)
    hatch_poly(a, tc, lambda xx, yy, yc=y - 10 * s: np.clip((yy - yc) / (60 * s), 0, 1) * 0.7, INK, True)
    line(a, T([(-30, -60), (0, -30), (-10, 20)]), INK, max(2, 3 * s))
    # big snapper claw: arm, then the red claw
    line(a, T([(120, 20), (180, 6), (212, -6)]), INK, max(4, 26 * s))
    line(a, T([(120, 20), (180, 6), (212, -6)]), PAPER, max(3, 17 * s))
    pro = ell(305, -12, 112, 58, 40, -0.08)
    pro = [p for p in pro]
    tp = T(pro); shape(a, tp, RED, lw * 1.1)
    hatch_poly(a, tp, lambda xx, yy, yc=y - 12 * s: np.clip((yy - yc) / (58 * s) * 0.9 + 0.15, 0, 1) * 0.75, RED_D)
    line(a, T(ell(300, -22, 80, 30, 18, -0.08, 3.6, 5.2)), WHITE, max(2, 6 * s))
    # fixed finger (pollex)
    fx = [(395, -10), (452, -4), (470, 6), (440, 22), (390, 28)]
    shape(a, T(fx), RED, lw)
    # moving finger (dactyl), hinged at the top back of the claw
    hx, hy = 250, -52; ang = -open_ * 1.0
    ca, sa = math.cos(ang), math.sin(ang)
    dpts = [(0, -6), (60, -22), (150, -24), (212, -10), (226, 6), (190, 8), (120, 10), (40, 16), (0, 18)]
    dt = [(hx + u * ca - v * sa, hy + u * sa + v * ca) for u, v in dpts]
    tdt = T(dt); shape(a, tdt, RED, lw)
    hatch_poly(a, tdt, lambda xx, yy: 0.25 + 0 * xx, RED_D)
    # eye
    ex, ey = T([(118, -58)])[0]
    fill(a, ell(ex, ey, 17 * s, 17 * s, 20), INK); fill(a, ell(ex - 5 * s * sg, ey - 6 * s, 5 * s, 5 * s, 10), WHITE)
    tip = T([(470, 6)])[0]; mid = T([(305, -12)])[0]
    return dict(tip=tip, mid=mid)

# ---------- a small generic fish for the stun scene ----------
def fish(a, x, y, s, t, dizzy=0.0, rot=0.0):
    c, sn = math.cos(rot), math.sin(rot)
    def T(pts): return [(x + (u * c - v * sn) * s, y + (u * sn + v * c) * s) for u, v in pts]
    tail = [(-110, 0), (-170, -60), (-160, 0), (-170, 60)]
    shape(a, T(tail), LEMON, 6)
    body = ell(0, 0, 125, 72, 40)
    tb = T(body); shape(a, tb, LEMON, 7)
    hatch_poly(a, tb, lambda xx, yy: np.clip((yy - y) / (70 * s), 0, 1) * 0.6, INK)
    for k in range(3): line(a, T([(-60 + 38 * k, -62 + 6 * k), (-50 + 38 * k, 60 - 6 * k)]), AQUA_D, 9)
    shape(a, T([(-10, -66), (30, -110), (60, -62)]), LEMON, 6)
    ex, ey = T([(70, -14)])[0]
    fill(a, ell(ex, ey, 26 * s, 26 * s, 24), WHITE); line(a, ell(ex, ey, 26 * s, 26 * s, 24), INK, 5, True)
    if dizzy > 0.5:
        sp_ = [(ex + 20 * s * u * math.cos(u * 14 + t * 10), ey + 20 * s * u * math.sin(u * 14 + t * 10)) for u in np.linspace(0, 1, 30)]
        line(a, sp_, INK, 4)
    else:
        fill(a, ell(ex + 6, ey, 11 * s, 11 * s, 14), INK)
    line(a, T([(112, 18), (96, 26)]), INK, 5)

def star(a, cx, cy, r, col=LEMON, rot=0.0):
    pts = [(cx + (r if k % 2 == 0 else r * 0.42) * math.cos(rot + math.pi * k / 5 - math.pi / 2),
            cy + (r if k % 2 == 0 else r * 0.42) * math.sin(rot + math.pi * k / 5 - math.pi / 2)) for k in range(10)]
    shape(a, pts, col, 5)

# ---------- panels ----------
def panel(a, quad, draw, t, slide=1.0, side=1, seed=0, fromy=False):
    """Draw content (global coords) inside a slanted quad, slid in from the side, with a brush border."""
    off = int((1 - slide) * 1250 * side)
    dx, dy = (0, off) if fromy else (off, 0)
    xs = [p[0] for p in quad]; ys = [p[1] for p in quad]
    bx0, by0, bx1, by1 = int(min(xs)) - 4, int(min(ys)) - 4, int(max(xs)) + 5, int(max(ys)) + 5
    bx0, by0, bx1, by1 = max(0, bx0), max(0, by0), min(W, bx1), min(H, by1)
    sub = np.zeros_like(a); sub[by0:by1, bx0:bx1] = PAPER
    draw(sub)
    crop = sub[by0:by1, bx0:bx1]
    m = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
    cv2.fillPoly(m, [P([(px - bx0, py - by0) for px, py in quad])], 255, cv2.LINE_AA, shift=3)
    X0, Y0 = bx0 + dx, by0 + dy
    sx0, sy0, sx1, sy1 = max(0, X0), max(0, Y0), min(W, X0 + crop.shape[1]), min(H, Y0 + crop.shape[0])
    if sx1 <= sx0 or sy1 <= sy0: return
    cs = crop[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0]; ms = (m[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0].astype(np.float32) / 255)[..., None]
    q = [(px + dx, py + dy) for px, py in quad]
    jb = jag(q, seed * 100 + boil(t), 2.2)
    line(a, [(px + 10, py + 10) for px, py in jag(q, seed * 100 + 7, 2.0)], AQUA, 9, True)  # off-register aqua plate
    reg = a[sy0:sy1, sx0:sx1]
    a[sy0:sy1, sx0:sx1] = (reg * (1 - ms) + cs * ms).astype(np.uint8)
    line(a, jb, INK, 11, True)
    line(a, jag(q, seed * 100 + boil(t) + 50, 3.0), INK, 5, True)

def slide_u(lt, at=0.0, d=0.3): return back(max(0.0, min(1.0, (lt - at) / d)), 1.3)
def fade(lt, at, d=0.25): return ease((lt - at) / d)
def popv(lt, at, d=0.3): return back(max(0.0, min(1.0, (lt - at) / d)), 2.2)

# ---------- text (PIL, after the drawing) ----------
TXT = []; BOX = []
_TC = {}
def _timg(s, kind, size, fill_, stroke, depth, rot):
    key = (s, kind, size, fill_, stroke, depth, rot)
    if key in _TC: return _TC[key]
    f = F(size, kind); bb = f.getbbox(s, stroke_width=stroke)
    pad = stroke + depth + 20
    im = Image.new("RGBA", (bb[2] - bb[0] + 2 * pad, bb[3] - bb[1] + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(im); ox, oy = pad - bb[0] - depth // 2, pad - bb[1] - depth // 2
    for k in range(depth, 0, -2):
        d.text((ox + k * 0.8, oy + k), s, font=f, fill=AQUA_D + (255,), stroke_width=stroke, stroke_fill=INK + (255,))
    d.text((ox, oy), s, font=f, fill=fill_ + (255,), stroke_width=stroke, stroke_fill=INK + (255,))
    if rot: im = im.rotate(rot, resample=Image.BICUBIC, expand=True)
    _TC[key] = im; return im
def text(s, size, cx, cy, col=WHITE, al=1.0, stroke=7, kind="sfx", pop=1.0, rot=0, depth=14):
    if al > 0.01 and pop > 0.02: TXT.append((s, int(size), cx, cy, col, al, stroke, kind, pop, rot, depth))
def fit(s, size, maxw=W - 110, kind="sfx"):
    while F(size, kind).getlength(s) > maxw and size > 30: size -= 4
    return size
def nbox(s, x, y, size=44, col=PAPER, al=1.0, anchor="tl", fg=INK):
    if al > 0.01: BOX.append((s, x, y, size, col, al, anchor, fg))
def draw_texts(img):
    for s, x, y, size, col, al, anchor, fg in BOX:
        f = F(size, "mk"); tw = f.getlength(s); bw, bh = tw + 44, size * 1.35 + 22
        if anchor == "br": x, y = x - bw, y - bh
        if anchor == "c": x, y = x - bw / 2, y - bh / 2
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0)); d = ImageDraw.Draw(ov)
        d.polygon([(x + 10, y + 10), (x + bw + 10, y + 6), (x + bw + 12, y + bh + 10), (x + 8, y + bh + 12)], fill=AQUA + (255,))
        d.polygon([(x, y), (x + bw, y - 4), (x + bw + 2, y + bh), (x - 2, y + bh + 2)], fill=col + (255,), outline=INK + (255,), width=5)
        d.text((x + 22, y + 8), s, font=f, fill=fg + (255,))
        if al < 0.99: ov.putalpha(ov.getchannel("A").point(lambda v: int(v * al)))
        img.alpha_composite(ov)
    for s, size, cx, cy, col, al, stroke, kind, pop, rot, depth in TXT:
        im = _timg(s, kind, size, col, stroke, depth, rot)
        if abs(pop - 1) > 0.01: im = im.resize((max(1, int(im.width * pop)), max(1, int(im.height * pop))), Image.BICUBIC)
        if al < 0.99:
            im = im.copy(); im.putalpha(im.getchannel("A").point(lambda v: int(v * al)))
        img.alpha_composite(im, (int(cx - im.width / 2), int(cy - im.height / 2)))
    TXT.clear(); BOX.clear()

def wt_(ln, i): return words[min(ln["_w0"] + i, ln["_w1"] - 1)][1] - ln["_s"]

# ---------- snap cycle helper ----------
def snap_state(t, period=1.35, phase=0.0):
    age = (t + phase) % period
    op = ease((age - 0.3) / 0.75) if age < period - 0.06 else 1.0 - (age - (period - 0.06)) / 0.06
    return max(0.0, min(1.0, op)), age

# ---------- scenes ----------
def S_hook(a, sc, ln, lt, dur, t, first=True):
    hl = [("THIS TINY SHRIMP", 128, 150, WHITE), ("SNAPS LOUDER", 172, 305, AQUA), ("THAN A GUNSHOT!", 150, 462, RED)]
    for k, (s, size, yy, col) in enumerate(hl):
        p = 1.0 if first else popv(lt, 0.04 + 0.1 * k)
        text(s, fit(s, size), W / 2, yy, col, 1.0, 8, pop=p, rot=(-2 if k % 2 == 0 else 2))
    op, age = snap_state(t)
    quad = [(48, 585), (1032, 556), (1032, 1492), (48, 1470)]
    def d(sub):
        water(sub, 40, 545, 1040, 1500, t, 0.1, 3)
        if age < 0.5: focus_lines(sub, 880, 980, 300, t, 64, INK, 3)
        sh = shrimp(sub, 385, 1110, 0.88, t, op)
        tx, ty = sh["tip"]
        if age < 0.6:
            u = age / 0.6
            for k in range(3): ring(sub, tx + 40, ty, 30 + 520 * u + 70 * k, WHITE, max(1, 9 * (1 - u)))
            fill(sub, [(tx, ty - 10), (tx + 420 * eout(u * 2), ty - 4), (tx + 420 * eout(u * 2), ty + 4), (tx, ty + 10)], WHITE)
            if age < 0.08: glow(sub, tx + 20, ty, 160, WHITE, 1.2)
    panel(a, quad, d, t, 1.0, 1, 1)
    sp = 1.0 if age < 0.03 else back(min(1.0, age / 0.18), 2.4)
    if age < 0.75:
        x, y = 770, 760
        burst(a, x, y, 175 * sp, LEMON, 13, age * 0.6, 7, 0.6, seed=boil(t))
        text("SNAP!", 150, x, y, RED, 1.0 if age < 0.6 else 1 - (age - 0.6) / 0.15, 8, pop=sp, rot=-9, depth=16)

def S_tease(a, sc, ln, lt, dur, t):
    op = 0.5 + 0.5 * math.sin(lt * 4)
    q1 = [(56, 96), (1024, 120), (1024, 760), (56, 730)]
    def d1(sub):
        water(sub, 50, 90, 1030, 770, t, 0.2, 5)
        shrimp(sub, -110, 470, 2.1, t, op * 0.8, wig=0.4)
    panel(a, q1, d1, t, slide_u(lt, 0.0), 1, 2)
    xu = fade(lt, 0.25, 0.2)
    if xu > 0:
        cx, cy = 600, 420; r = 190 * xu
        for sgn in (1, -1):
            line(a, [(cx - r, cy - r * sgn), (cx + r, cy + r * sgn)], INK, 46)
            line(a, [(cx - r, cy - r * sgn), (cx + r, cy + r * sgn)], RED, 30)
    nbox("THE BANG ISN'T THE CLAW...", 90, 640, 46, PAPER, fade(lt, 0.2, 0.2))
    q2 = [(56, 800), (1024, 780), (1024, 1490), (56, 1490)]
    wa = wt_(ln, 6)
    def d2(sub):
        sub[770:1500, 40:1040] = PAGEC
        hatch(sub[770:1500, 40:1040], 40, 770, 0.18, None, (34, 38, 48), field=HB)
        k = fade(lt, wa - 0.2, 0.5)
        fl = 0.6 + 0.4 * math.sin(t * 23) * math.sin(t * 7)
        glow(sub, 540, 1130, 60 + 260 * k * fl, LEMON, 0.9)
        glow(sub, 540, 1130, 20 + 60 * k, WHITE, 1.0)
    panel(a, q2, d2, t, slide_u(lt, 0.25), -1, 3)
    text("?!", 190, 880, 900, LEMON, 1.0, 9, pop=popv(lt, 0.45), rot=10)
    text("WAIT FOR THE FLASH...", 84, W / 2, 1390, LEMON, fade(lt, wa, 0.2), 0, "mk", pop=popv(lt, wa), depth=0)

def S_jet(a, sc, ln, lt, dur, t):
    a1, a2 = wt_(ln, 2) - 0.15, wt_(ln, 8) - 0.15
    q1 = [(60, 82), (1020, 100), (1020, 520), (60, 506)]
    def d1(sub):
        water(sub, 50, 70, 1030, 530, t, 0.0, 7)
        shrimp(sub, 330, 330, 0.72, t, min(1.0, 0.3 + lt * 2))
    panel(a, q1, d1, t, slide_u(lt, 0.0), 1, 4)
    nbox("COCKED...", 640, 130, 44, PAPER, fade(lt, 0.15))
    q2 = [(60, 548), (1020, 562), (1020, 1000), (60, 990)]
    def d2(sub):
        water(sub, 50, 540, 1030, 1010, t, 0.25, 8)
        speed_lines(sub, 60, 1020, 560, 990, t, 22, INK, 2)
        shrimp(sub, 330, 800, 0.72, t, 0.0 if lt > a1 + 0.05 else 1.0)
    if lt > a1: panel(a, q2, d2, t, slide_u(lt, a1, 0.22), -1, 5)
    if lt > a1 + 0.05:
        burst(a, 830, 700, 120 * popv(lt, a1 + 0.05), LEMON, 11, 0.3, 6, 0.6, seed=4)
        text("CLAK!", 120, 830, 700, RED, 1.0, 7, pop=popv(lt, a1 + 0.05), rot=7)
    q3 = [(60, 1032), (1020, 1040), (1020, 1488), (60, 1478)]
    def d3(sub):
        water(sub, 50, 1020, 1030, 1500, t, 0.1, 9)
        sh = shrimp(sub, 210, 1280, 0.55, t, 0.0)
        tx, ty = sh["tip"]; u = eout((lt - a2) / 0.5)
        xe = tx + (1020 - tx) * u
        fill(sub, [(tx, ty - 8), (xe, ty - 46 * u), (xe, ty + 46 * u), (tx, ty + 8)], WHITE)
        line(sub, [(tx, ty - 8), (xe, ty - 46 * u)], INK, 5); line(sub, [(tx, ty + 8), (xe, ty + 46 * u)], INK, 5)
        rng = np.random.default_rng(boil(t))
        for k in range(10):
            yy = ty + (rng.random() - 0.5) * 70 * u; xa = tx + (xe - tx) * rng.random()
            line(sub, [(xa, yy), (min(xe, xa + 120), yy)], AQUA, 4)
    if lt > a2: panel(a, q3, d3, t, slide_u(lt, a2, 0.22), 1, 6)
    if lt > a2 + 0.1:
        text("FWOOSH!", 118, 720, 1150, WHITE, 1.0, 7, pop=popv(lt, a2 + 0.1), rot=-6)
        nbox("WATER JET", 600, 1380, 42, PAPER, fade(lt, a2 + 0.3))

def S_bubble(a, sc, ln, lt, dur, t):
    ab = wt_(ln, 9) - 0.1
    quad = [(52, 110), (1028, 92), (1028, 1488), (52, 1478)]
    bx, by = 690, 860
    r = 30 + 170 * eout((lt - ab * 0.5) / max(0.3, dur - ab * 0.5))
    def d(sub):
        water(sub, 40, 80, 1040, 1500, t, 0.45, 10)
        sh = shrimp(sub, 160, 900, 0.62, t, 0.0)
        tx, ty = sh["tip"]
        fill(sub, [(tx, ty - 8), (bx - r * 0.6, by - 30), (bx - r * 0.6, by + 30), (tx, ty + 8)], WHITE)
        rng = np.random.default_rng(boil(t))
        for k in range(8):
            yy = ty + (rng.random() - 0.5) * 50; xa = tx + (bx - tx) * rng.random()
            line(sub, [(xa, yy), (min(bx, xa + 90), yy)], AQUA, 4)
        for k in range(3):
            rr = r + 40 + 40 * k + 18 * math.sin(t * 6 + k)
            pts = ell(bx, by, rr, rr, 40)
            for j in range(0, 40, 2): line(sub, [pts[j], pts[(j + 1) % 40]], WHITE, 4)
        bubble(sub, bx, by, r, 0.05, t)
    panel(a, quad, d, t, slide_u(lt, 0.0), 1, 7)
    nbox("SO FAST THE WATER RIPS APART...", 90, 170, 44, PAPER, fade(lt, 0.15))
    if lt > ab:
        text("A BUBBLE!", 130, 690, 1260, WHITE, 1.0, 8, pop=popv(lt, ab), rot=-4)

def S_bang(a, sc, ln, lt, dur, t):
    tb = wt_(ln, 3) - 0.08; tc = wt_(ln, 6) - 0.05; tu = wt_(ln, 8) - 0.05
    quad = [(40, 96), (1040, 112), (1040, 1492), (40, 1480)]
    cx, cy = 540, 700
    def d(sub):
        water(sub, 30, 90, 1050, 1500, t, 0.6 if lt < tb else 0.35, 11)
        if lt < tb:
            r = 200 * (1 - ease(lt / max(0.2, tb)) ** 2) + 6
            bubble(sub, cx, cy, r, 0.08 * (lt / max(0.2, tb)), t)
            for k in range(14):
                th = 2 * math.pi * k / 14; r1, r2 = r + 120, r + 40
                line(sub, [(cx + r1 * math.cos(th), cy + r1 * math.sin(th)), (cx + r2 * math.cos(th), cy + r2 * math.sin(th))], WHITE, 5)
        else:
            u = lt - tb
            focus_lines(sub, cx, cy, 260, t, 80, INK, 11)
            for k in range(4): ring(sub, cx, cy, 40 + 900 * eout(u / 1.4) * (1 - 0.18 * k), WHITE, max(1, 14 * (1 - u / 1.4)))
            if u < 0.12: sub[90:1500, 30:1050] = np.clip(sub[90:1500, 30:1050].astype(np.int16) + 140, 0, 255).astype(np.uint8)
    panel(a, quad, d, t, slide_u(lt, 0.0), -1, 8)
    if lt < tb: nbox("COLLAPSING...", 90, 160, 46, PAPER, fade(lt, 0.1))
    if lt >= tb:
        pb = popv(lt, tb, 0.25)
        burst(a, cx, cy, 330 * pb, LEMON, 15, 0.2 + lt * 0.3, 8, 0.58, seed=boil(t) % 3)
        text("BANG!", 250, cx, cy, RED, 1.0, 10, pop=pb, rot=-6, depth=22)
    if lt > tc - 0.5:
        u = ease((lt - (tc - 0.5)) / 0.5); v = int(round(210 * u))
        text(f"{v} dB", 190, W / 2, 1180, WHITE, 1.0, 9, pop=popv(lt, tc - 0.5), rot=2)
    if lt > tu: nbox("...UNDERWATER!", W / 2, 1385, 48, LEMON, fade(lt, tu, 0.15), "c")

def S_stun(a, sc, ln, lt, dur, t):
    quad = [(56, 110), (1024, 128), (1024, 1484), (56, 1470)]
    hit = 0.45
    def d(sub):
        water(sub, 40, 90, 1040, 1500, t, 0.15, 12)
        shrimp(sub, 150, 1180, 0.5, t, 0.0)
        for k in range(3):
            u = (lt * 0.9 + k * 0.33) % 1.0
            ring(sub, 420, 1180, 80 + 1100 * u, WHITE, max(1, 12 * (1 - u)))
        dz = 1.0 if lt > hit else 0.0
        wob = math.sin(lt * 6) * 0.25 * dz + (0.35 if lt > hit else 0)
        fish(sub, 640, 700, 1.25, t, dz, wob)
        if lt > hit:
            for k in range(4):
                th = t * 4 + k * math.pi / 2
                star(sub, 640 + 210 * math.cos(th), 520 + 55 * math.sin(th), 30, LEMON, t * 3)
    panel(a, quad, d, t, slide_u(lt, 0.0), 1, 9)
    if lt > hit:
        text("WHUMP!", 140, 380, 300, WHITE, 1.0, 8, pop=popv(lt, hit), rot=-8)
    nbox("SMALL PREY: STUNNED!", W / 2, 1060, 50, PAPER, fade(lt, wt_(ln, 4)), "c")

def S_flash(a, sc, ln, lt, dur, t):
    af = wt_(ln, 5) - 0.1; asun = wt_(ln, 8) - 0.1
    text("FLASH!", 150, W / 2, 150, LEMON, 1.0 if lt > af else 0.0, 8, pop=popv(lt, af), rot=-3)
    qL = [(48, 270), (590, 270), (470, 1330), (48, 1330)]
    def dL(sub):
        sub[260:1340, 40:600] = PAGEC
        hatch(sub[260:1340, 40:600], 40, 260, 0.16, None, (34, 38, 48), field=HB)
        cx, cy = 300, 760
        if lt < af:
            bubble(sub, cx, cy, 120 * (1 - ease(lt / max(0.2, af))) + 8, 0.05, t)
        else:
            u = lt - af; fl = 0.85 + 0.15 * math.sin(t * 31)
            for k in range(16):
                th = 2 * math.pi * k / 16 + u * 0.4; L = 280 * eout(u / 0.4) * (0.7 + 0.3 * (k % 2))
                fill(sub, [(cx, cy), (cx + L * math.cos(th - 0.05), cy + L * math.sin(th - 0.05)), (cx + L * math.cos(th + 0.05), cy + L * math.sin(th + 0.05))], LEMON)
            glow(sub, cx, cy, 330 * fl, LEMON, 1.0); glow(sub, cx, cy, 90, WHITE, 1.5)
    panel(a, qL, dL, t, slide_u(lt, 0.0), -1, 10)
    qR = [(630, 270), (1032, 270), (1032, 1330), (510, 1330)]
    def dR(sub):
        sub[260:1340, 500:1040] = PAGEC
        hatch(sub[260:1340, 500:1040], 500, 260, 0.16, None, (34, 38, 48), field=HB)
        cx, cy, r = 800, 800, 210
        glow(sub, cx, cy, r * 1.7, (255, 150, 40), 0.8)
        pts = ell(cx, cy, r, r, 60)
        fill(sub, pts, LEMON)
        hatch_poly(sub, pts, lambda xx, yy: np.clip(np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r, 0, 1) ** 2 * 0.8, (240, 120, 30), True)
        for k in range(7):
            th = k * 0.9 + t * 0.4
            fill(sub, ell(cx + r * 0.55 * math.cos(th), cy + r * 0.5 * math.sin(th * 1.3), 18, 12, 12, th), (230, 110, 30))
        line(sub, pts, INK, 6, True)
    if lt > asun: panel(a, qR, dR, t, slide_u(lt, asun, 0.25), 1, 11)
    if lt > af + 0.1: nbox("BUBBLE", 80, 300, 40, PAPER, fade(lt, af + 0.1))
    if lt > asun:
        nbox("SUN'S SURFACE", 990, 1300, 40, PAPER, fade(lt, asun + 0.15), "br")
        text("≈", 170, 520, 780, WHITE, 1.0, 8, pop=popv(lt, asun + 0.2), depth=10)
        nbox("ALMOST AS HOT!", W / 2, 1430, 54, LEMON, fade(lt, asun + 0.35), "c")

def S_sonar(a, sc, ln, lt, dur, t):
    quad = [(52, 100), (1028, 84), (1028, 1484), (52, 1476)]
    cx, cy, R = 540, 780, 400
    def d(sub):
        sub[70:1500, 40:1040] = PAGEC
        hatch(sub[70:1500, 40:1040], 40, 70, 0.16, None, (34, 38, 48), field=HB)
        pts = ell(cx, cy, R, R, 80)
        fill(sub, pts, AQUA_D)
        hatch_poly(sub, pts, lambda xx, yy: np.clip(np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / R, 0, 1) * 0.7, INK)
        for k in (0.33, 0.66): line(sub, ell(cx, cy, R * k, R * k, 60), AQUA, 3, True)
        line(sub, [(cx - R, cy), (cx + R, cy)], AQUA, 3); line(sub, [(cx, cy - R), (cx, cy + R)], AQUA, 3)
        th = t * 2.4
        for j in range(14):
            a0 = th - j * 0.05
            fill(sub, [(cx, cy), (cx + R * math.cos(a0), cy + R * math.sin(a0)), (cx + R * math.cos(a0 - 0.05), cy + R * math.sin(a0 - 0.05))], mix(AQUA_L, AQUA_D, j / 14))
        rng = np.random.default_rng(boil(t, 15))
        n = int(25 + 90 * min(1.0, lt / 1.5))
        for k in range(n):
            rr = R * math.sqrt(rng.random()) * 0.97; aa = rng.random() * 2 * math.pi
            px, py = cx + rr * math.cos(aa), cy + rr * math.sin(aa); s_ = 3 + 6 * rng.random()
            fill(sub, ell(px, py, s_, s_, 10), LEMON if rng.random() < 0.3 else WHITE)
        line(sub, pts, INK, 12, True); line(sub, ell(cx, cy, R + 16, R + 16, 80), AQUA, 5, True)
    panel(a, quad, d, t, slide_u(lt, 0.0), -1, 12)
    nbox("NAVY SONAR, WORLD WAR 2", 90, 140, 44, PAPER, fade(lt, 0.1))
    for k, (s, x, y, rot, at) in enumerate((("CRACKLE!", 300, 1280, -8, 0.3), ("POP!", 860, 300, 9, 0.6),
                                             ("SNAP!", 830, 1290, 6, 0.9), ("CRACKLE!", 250, 330, -5, 1.2))):
        if lt > at:
            text(s, 92, x, y + 6 * math.sin(t * 20 + k), WHITE if k % 2 == 0 else LEMON, 1.0, 6, pop=popv(lt, at, 0.2), rot=rot, depth=10)

def toggle(a, on, y=640, x0=170, x1=910, hh=170):
    r = hh / 2
    trk = ell(x0 + r, y, r, r, 30, 0, math.pi / 2, 1.5 * math.pi) + ell(x1 - r, y, r, r, 30, 0, -math.pi / 2, math.pi / 2)
    fill(a, [(x + 12, y_ + 14) for x, y_ in trk], AQUA); fill(a, trk, PAPER)
    kx = x0 + r + (x1 - x0 - hh) * on
    if on > 0:
        ri = r - 14
        g = ell(x0 + r, y, ri, ri, 30, 0, math.pi / 2, 1.5 * math.pi) + [(kx, y - ri), (kx, y + ri)]
        fill(a, g, AQUA); hatch_poly(a, g, lambda xx, yy: 0.35 + 0 * xx, AQUA_D)
    line(a, jag(trk, 5, 1.5, 20), INK, 10, True)
    kn = ell(kx, y, r - 6, r - 6, 40)
    fill(a, [(x + 8, y_ + 10) for x, y_ in kn], INK); fill(a, kn, RED)
    hatch_poly(a, kn, lambda xx, yy: np.clip((yy - y + 20) / r, 0, 1) * 0.7, RED_D)
    # claw icon on the knob
    rot = -0.4 + on * 0.8
    c, s = math.cos(rot), math.sin(rot)
    def R_(pts): return [(kx + u * c - v * s, y + u * s + v * c) for u, v in pts]
    shape(a, R_(ell(-8, 8, 40, 22, 24)), WHITE, 5)
    shape(a, R_([(-30, -10), (10, -30), (46, -22), (44, -12), (8, -14), (-26, 0)]), WHITE, 5)
    line(a, kn, INK, 9, True)

def S_end(a, sc, ln, lt, dur, t):
    click = sc.get("click_at", 0.55); on = ease((lt - click) / 0.3)
    text("SOUNDS FAKE?", 160, W / 2, 230, WHITE, 1.0, 8, pop=popv(lt, 0.0, 0.25), rot=-2)
    pb = popv(lt, click + 0.2)
    if lt > click + 0.15:
        focus_lines(a, W / 2, 900, 360, t, 60, (40, 44, 56), 21)
        burst(a, W / 2, 920, 340 * pb, LEMON, 16, 0.2, 8, 0.6, seed=boil(t) % 2)
    toggle(a, on)
    text("FAKE", 80, W / 2 + 80, 640, RED, 1 - on, 0, depth=0)
    text("TRUE", 80, W / 2 - 80, 640, WHITE, ease((on - 0.5) / 0.4), 6, depth=6)
    text("IT'S TRUE!", 200, W / 2, 920, RED, fade(lt, click + 0.2, 0.12), 10, pop=pb, rot=-4, depth=18)
    if lt > click + 0.5:
        text("Follow for more.", 76, W / 2, 1220, WHITE, fade(lt, click + 0.5), 0, "mk", depth=0)
    op, age = snap_state(t, 1.1)
    quad = [(70, 1290), (1010, 1300), (1010, 1490), (70, 1484)]
    def d(sub):
        water(sub, 60, 1280, 1020, 1500, t, 0.1, 13)
        shrimp(sub, 330, 1420, 0.4, t, op)
    panel(a, quad, d, t, slide_u(lt, click + 0.4), 1, 13)

SCENES = dict(hook=S_hook, tease=S_tease, jet=S_jet, bubble=S_bubble, bang=S_bang, stun=S_stun, flash=S_flash, sonar=S_sonar, end=S_end)

# ---------- audio ----------
voice, words, total = narrate(spec, lead=0.08, default_gap=0.2, tail=0.6)
n = len(voice); music = np.zeros(n, np.float32)
rng = np.random.default_rng(96)
NOTE = {n_: 261.63 * 2 ** (k / 12) for k, n_ in enumerate("C C# D D# E F F# G G# A A# B".split())}
def nf(nm, o=0): return NOTE[nm] * 2 ** o
def pluck(f, dur=0.5, gain=0.06, vib=0.0, bright=4):
    s = np.arange(int(dur * SR)) / SR
    ph = 2 * np.pi * np.cumsum(f * (1 + vib * np.sin(2 * np.pi * 6 * s) * np.minimum(1, s / 0.15))) / SR
    sig = sum(np.sin(ph * h) / h ** 1.1 * np.exp(-s * (3 + h * bright * 0.6)) for h in range(1, 6))
    return (sig * np.minimum(1, s / 0.004) * gain).astype(np.float32)
def noise(dur, decay, seed=0):
    s = np.arange(int(dur * SR)) / SR
    return (np.random.default_rng(seed).normal(0, 1, len(s)) * np.exp(-s * decay)).astype(np.float32)
def kick(at, g=0.22):
    s = np.arange(int(0.3 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (45 + 80 * np.exp(-s * 30)) * s) * np.exp(-s * 12)).astype(np.float32), g)
def snare(at, g=0.05): place(music, at, np.convolve(noise(0.18, 22, int(at * 100)), np.ones(3) / 3, "same"), g)
def hat(at, g=0.02): place(music, at, np.diff(noise(0.05, 90, int(at * 300)), prepend=0), g)
def crack(at, g=0.35):
    c = noise(0.12, 60, int(at * 77)); c = np.diff(c, prepend=0) * 0.7 + c * 0.3
    place(music, at, c, g)
def boom(at, g=0.5):
    s = np.arange(int(1.2 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (30 + 70 * np.exp(-s * 8)) * s) * np.exp(-s * 3.5)).astype(np.float32), g)
    crack(at, g * 0.8)
def ping(at, g=0.08):
    s = np.arange(int(1.0 * SR)) / SR
    sig = np.sin(2 * np.pi * 1250 * s) * np.exp(-s * 5)
    place(music, at, sig.astype(np.float32), g); place(music, at + 0.32, sig.astype(np.float32), g * 0.35)
def shimmer(at, g=0.06, dur=0.8):
    s = np.arange(int(dur * SR)) / SR; f = 600 + 2400 * s / dur
    place(music, at, (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * s / dur)).astype(np.float32), g)
def crackle(at, dur, g=0.05, rate=60):
    r = np.random.default_rng(int(at * 10))
    for k in range(int(dur * rate)): place(music, at + r.random() * dur, np.diff(noise(0.01, 400, k), prepend=0), g * (0.4 + r.random()))
BEAT = 60 / 132
BASSL = ["E", "G", "A", "B", "E", "D", "B", "A"]
LEAD = [("E", 1, 0), ("G", 1, 1.5), ("A", 1, 2), ("B", 1, 3), ("D", 2, 4.5), ("B", 1, 5), ("A", 1, 6), ("G", 1, 7)]
for b in range(int(total / (BEAT * 8)) + 1):
    t0 = b * BEAT * 8
    for k in range(8):
        place(music, t0 + k * BEAT, pluck(nf(BASSL[k], -2), 0.45, 0.09, 0, 2))
        if k % 2 == 0: kick(t0 + k * BEAT, 0.16)
        else: snare(t0 + k * BEAT, 0.045)
        hat(t0 + k * BEAT + BEAT / 2, 0.018); hat(t0 + k * BEAT, 0.01)
    if b % 2 == 0:
        for nm, o, pos in LEAD: place(music, t0 + pos * BEAT, pluck(nf(nm, o - 1), 0.7, 0.04, 0.012, 1))
    else:
        for nm, o, pos in LEAD[::2]: place(music, t0 + pos * BEAT, pluck(nf(nm, o - 1), 0.9, 0.035, 0.015, 1))
hook_hit(music, 0.3); crack(0.0, 0.4)
for i, ln in enumerate(spec["lines"]):
    st = ln["scene"]["type"]; s0 = ln["_s"]; dur = ln["_se"] - s0
    if i > 0: whoosh(music, s0, 0.12)
    if st == "hook":
        k = 1.35
        while k < dur: crack(k, 0.25); k += 1.35
    if st == "jet":
        crack(s0 + wt_(ln, 2) - 0.1, 0.3); whoosh(music, s0 + wt_(ln, 8), 0.2, 0.6)
    if st == "bubble": shimmer(s0 + wt_(ln, 9) - 0.3, 0.04, 0.6)
    if st == "bang": boom(s0 + wt_(ln, 3) - 0.08, 0.55)
    if st == "stun": boom(s0 + 0.45, 0.2)
    if st == "flash": shimmer(s0 + wt_(ln, 5) - 0.2, 0.07, 1.0)
    if st == "sonar":
        crackle(s0, dur, 0.06, 90)
        for k in range(int(dur / 1.3) + 1): ping(s0 + 0.1 + k * 1.3, 0.07)
    if st == "end":
        c = s0 + ln["scene"].get("click_at", 0.55); crack(c, 0.35)
        for j, nm in enumerate(("E", "G", "B", "E")): place(music, c + 0.18 + j * 0.07, pluck(nf(nm, 0 + (j == 3)), 0.8, 0.07, 0.01, 1))
write_audio(voice, music, work + "_audio.wav", music_gain=0.5, duck=0.45)

# ---------- page, captions + compositing ----------
PAGE = np.empty((H, W, 3), np.uint8); PAGE[:] = PAGEC
hatch(PAGE, 0, 0, 0.12, None, (30, 33, 42), field=HB)
PTEX = (1 + np.random.default_rng(5).normal(0, 0.025, (H, W, 1))).astype(np.float32)
PTEX = cv2.GaussianBlur(PTEX, (3, 3), 0)[..., None] if PTEX.ndim == 3 and PTEX.shape[2] == 1 else PTEX

groups = caption_groups(words, 3)
def caption(img, t):
    gi, g = group_at(groups, words, t)
    if g is None: return
    ws = [words[i][0].upper() for i in g]; size = 74
    f = F(size)
    while f.getlength(" ".join(ws)) > W - 240 and size > 40: size -= 4; f = F(size)
    tw_ = f.getlength(" ".join(ws)); x = (W - tw_) / 2; y = 1572
    d = ImageDraw.Draw(img)
    bx0, by0, bx1, by1 = x - 40, y - 16, x + tw_ + 40, y + size * 1.32 + 14
    d.polygon([(bx0 + 10, by0 + 12), (bx1 + 10, by0 + 8), (bx1 + 12, by1 + 12), (bx0 + 8, by1 + 14)], fill=AQUA)
    d.polygon([(bx0, by0), (bx1, by0 - 4), (bx1 + 2, by1), (bx0 - 2, by1 + 2)], fill=PAPER, outline=INK, width=6)
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2]; wl = f.getlength(w)
        if on: d.rectangle([x - 8, y - 4, x + wl + 8, y + size * 1.28], fill=INK)
        d.text((x, y), w, font=f, fill=(WHITE if on else INK)); x += f.getlength(w + " ")

def scene_img(st, ln, lt, dur, t):
    a = PAGE.copy()
    SCENES[st](a, ln["scene"], ln, lt, dur, t)
    a = np.clip(a.astype(np.float32) * PTEX, 0, 255).astype(np.uint8)
    img = Image.fromarray(a).convert("RGBA")
    draw_texts(img)
    return img

def swipe(arr, lt):
    """Ink-brush swipe across the page at a cut (first 0.3 s of a scene)."""
    u = lt / 0.3
    if u >= 1: return
    xc = -500 + (W + 1000) * eout(u); wd = 420
    poly = [(xc - wd, -50), (xc + wd * 0.3, -50), (xc + wd * 0.3 - 600, H + 50), (xc - wd - 600, H + 50)]
    fill(arr, [(x + 30, y) for x, y in poly], AQUA)
    fill(arr, jag(poly, 9, 8, 40), INK)

HOOK = spec["lines"][0]
def frame(t, fi):
    ln = active_line(spec, t) or spec["lines"][0]; lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]
    st = ln["scene"]["type"]
    img = scene_img(st, ln, lt, dur, t)
    if st == "end":
        lp = ease((lt - (dur - 0.45)) / 0.4)
        if lp > 0: img = Image.blend(img, scene_img("hook", HOOK, 0.0, 2.0, t), lp)
    arr = np.array(img.convert("RGB"))
    if st == "bang":
        u = lt - (wt_(ln, 3) - 0.08)
        if 0 <= u < 0.4:
            k = int(26 * (1 - u / 0.4)); arr = np.roll(arr, (k if fi % 2 else -k, -k if fi % 3 else k), (1, 0))
    if ln is not spec["lines"][0] and st != "end": swipe(arr, lt)
    img = Image.fromarray(arr)
    caption(img, t)
    d = ImageDraw.Draw(img)
    d.rectangle([0, H - 14, W, H], fill=INK); d.rectangle([0, H - 14, int(W * t / total), H], fill=RED)
    d.rectangle([int(W * t / total) - 6, H - 14, int(W * t / total), H], fill=LEMON)
    return img.tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), 0)).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
