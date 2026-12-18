"""Day 89 — DECO ATHLETICS style (tug of war was an Olympic sport, 1900–1920).
A 1920s airbrushed sports poster that moves, in the manner of Cassandre-era travel/sport lithographs:
- cream poster stock with fine stipple grain; every shape is a flat silhouette filled with a SPRAYED (airbrush) linear
  gradient and a soft sprayed cast shadow; skies are airbrushed bands (ultramarine -> ochre glow at the horizon), the
  ground is an ochre plane with deco perspective lines converging to a vanishing point;
- original faceless geometric athletes (torso trapezoid, round head, thick limbs) lean back and heave on a twisted rope
  whose red centre ribbon creeps; a heavy lace-up boot with studs, a bare footprint, airbrushed medals on ribbons,
  rope-knot timeline of the Games, a dimension line for the six-foot pull, red rubber 'PROTEST' / 'WITHDREW' stamps;
- navy deco frame with a gold inline and stepped corners; Jost Black headlines filled with a sprayed gradient, wide-
  tracked Jost Medium labels, Cinzel on the medals;
- the poster stands on a navy plinth that carries the captions (cream Jost Bold, active word gold with a red bar) and a
  gold progress line;
- cuts: a diagonal SPEED-STRIPE wipe (red / gold / navy bands) sweeps across from the lower left;
- ending: rope-pull switch — a rope in a gold-rimmed track is yanked so the red ribbon passes from FAKE to TRUE.
Music: original 1920s brass-band march in B-flat (tuba oom-pah, brass chord stabs, snare + bass drum, bugle fanfare).
Usage: python3 engine/styles/day89_decoathletics.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

CREAM = (242, 230, 204); NAVY = (22, 30, 58); ULTRA = (40, 66, 140); GOLD = (220, 170, 70); OCHRE = (214, 150, 74)
RED = (196, 52, 38); BRICK = (160, 58, 40); TEAL = (36, 104, 108); TAN = (204, 168, 112); INK = (26, 24, 30)
JO = "Jost-VF.ttf"; CZ = "Cinzel[wght].ttf"
POSTER = 1530
_F = {}
def F(name, s, var="Black"):
    s = max(6, int(s)); k = (name, s, var)
    if k not in _F:
        f = ImageFont.truetype(f"{FONTS}/{name}", s)
        try: f.set_variation_by_name(var)
        except Exception: pass
        _F[k] = f
    return _F[k]

def fbm(h, w, seed, oct_=4, base=4, gain=0.55):
    r = np.random.default_rng(seed); acc = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    for o in range(oct_):
        gh = max(2, int(base * 2 ** o)); gw = max(2, int(base * 2 ** o * w / h))
        acc += amp * cv2.resize(r.normal(0, 1, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp; amp *= gain
    a = acc / tot
    return (a - a.mean()) / (a.std() + 1e-6)

def seq(lt, t0, d=0.5): return float(np.clip((lt - t0) / d, 0, 1))
def P(pts): return np.round(np.array(pts, np.float64) * 16).astype(np.int32)
def lerp(a, b, u): return tuple(a[i] + (b[i] - a[i]) * u for i in range(3))

# static paper stipple (multiplied onto the poster area at the end)
_rg = np.random.default_rng(89)
GRAIN = (1.0 + 0.035 * cv2.GaussianBlur(_rg.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.7)
         + 0.025 * fbm(H, W, 3, 4, 6)).astype(np.float32)[..., None]

# ---------------- airbrush primitives ----------------
def airfill(img, m, c0, c1, ang=90.0, a=1.0, x0=0, y0=0):
    """Fill mask m (placed at x0,y0) with a sprayed linear gradient c0 -> c1 along direction `ang` (deg, 90 = down)."""
    h, w = m.shape
    X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0 or a <= 0: return
    mm = m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    ys, xs = np.nonzero(mm > 0.01)
    if len(ys) == 0: return
    by0, by1, bx0, bx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    mm = mm[by0:by1, bx0:bx1]
    yy, xx = np.mgrid[by0:by1, bx0:bx1].astype(np.float32)
    ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    u = xx * ca + yy * sa
    u = (u - u.min()) / max(1e-3, u.max() - u.min())
    u = np.clip(u + 0.04 * NOISE[Y0 + by0:Y0 + by1, X0 + bx0:X0 + bx1], 0, 1)
    col = np.array(c0, np.float32) + (np.array(c1, np.float32) - np.array(c0, np.float32)) * u[..., None]
    al = (mm * a)[..., None]
    reg = img[Y0 + by0:Y0 + by1, X0 + bx0:X0 + bx1]; reg[:] = reg * (1 - al) + col * al
NOISE = fbm(H, W, 11, 3, 30)

def spray_shadow(img, m, x0, y0, dx, dy, blur, s, a=1.0):
    h, w = m.shape; pad = int(blur * 3)
    mm = np.pad(m, pad); mm = cv2.GaussianBlur(mm, (0, 0), blur)
    gx, gy = x0 - pad + dx, y0 - pad + dy
    X0, Y0 = max(0, gx), max(0, gy); X1, Y1 = min(W, gx + w + 2 * pad), min(H, gy + h + 2 * pad)
    if X1 <= X0 or Y1 <= Y0: return
    img[Y0:Y1, X0:X1] *= (1 - s * a * mm[Y0 - gy:Y1 - gy, X0 - gx:X1 - gx])[..., None]

def fullmask(draw):
    m = np.zeros((H, W), np.uint8); draw(m); return m.astype(np.float32) / 255

def glow(img, cx, cy, r, col, s):
    yy, xx = np.ogrid[0:H, 0:W]
    g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * r * r))).astype(np.float32)
    img += g[..., None] * np.array(col, np.float32) * s

# ---------------- type ----------------
_TM = {}
def tmask(text, size, font=JO, var="Black", track=0, maxw=960):
    def width(sz):
        f = F(font, sz, var); return sum(f.getlength(c) for c in text) + track * sz * (len(text) - 1)
    while width(size) > maxw and size > 24: size -= 3
    k = (text, size, font, var, track)
    if k not in _TM:
        f = F(font, size, var); asc, desc = f.getmetrics(); pad = 16
        wd = int(width(size)) + 2 * pad; ht = asc + desc + 2 * pad
        im = Image.new("L", (wd, ht), 0); d = ImageDraw.Draw(im); x = pad
        for c in text:
            d.text((x, pad), c, font=f, fill=255); x += f.getlength(c) + track * size
        a = np.asarray(im).astype(np.float32) / 255
        ys = np.nonzero(a.max(1) > 0.02)[0]
        a = a[max(0, ys.min() - 6): ys.max() + 7] if len(ys) else a
        _TM[k] = a
    return _TM[k]

def gtext(img, text, cx, cy, size, c0, c1, a=1.0, sc=1.0, font=JO, var="Black", track=0.0, maxw=960, shadow=0.55, sh=(10, 14)):
    m = tmask(text, size, font, var, track, maxw)
    if sc != 1.0: m = cv2.resize(m, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
    h, w = m.shape; x0, y0 = int(cx - w / 2), int(cy - h / 2)
    if shadow: spray_shadow(img, m, x0, y0, sh[0], sh[1], 7, shadow, a)
    airfill(img, m, c0, c1, 90, a, x0, y0)

def label(img, text, cx, cy, size, col, a=1.0, track=0.28, var="Medium", maxw=960):
    m = tmask(text, size, JO, var, track, maxw); h, w = m.shape
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w), min(H, y0 + h)
    al = m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None] * a
    reg = img[Y0:Y1, X0:X1]; reg[:] = reg * (1 - al) + np.array(col, np.float32) * al

# ---------------- backgrounds ----------------
def sky_bg(top, mid, low, horizon, ground0, ground1, vp=(540, None), glowc=None, glowxy=(540, None), seed=0):
    img = np.zeros((H, W, 3), np.float32)
    y = np.arange(H, dtype=np.float32)[:, None]
    u1 = np.clip(y / max(1, horizon * 0.55), 0, 1); u2 = np.clip((y - horizon * 0.55) / (horizon * 0.45), 0, 1)
    col = np.where((y < horizon * 0.55)[..., None], np.array(top, np.float32) + (np.array(mid, np.float32) - np.array(top, np.float32)) * u1[..., None],
                   np.array(mid, np.float32) + (np.array(low, np.float32) - np.array(mid, np.float32)) * u2[..., None])
    img[:] = col.reshape(H, 1, 3)
    img *= (1 + 0.025 * fbm(H, W, seed + 1, 4, 3))[..., None]
    if glowc is not None:
        gx, gy = glowxy; glow(img, gx, gy if gy is not None else horizon, 420, glowc, 0.5)
    # ground plane
    g = np.arange(H - horizon, dtype=np.float32)[:, None] / max(1, POSTER - horizon)
    img[horizon:] = (np.array(ground0, np.float32) + (np.array(ground1, np.float32) - np.array(ground0, np.float32)) * np.clip(g, 0, 1)[..., None]).reshape(-1, 1, 3)
    vx = vp[0]; vy = horizon
    ln = np.zeros((H, W), np.uint8)
    for k in range(-10, 11):
        cv2.line(ln, tuple(P((vx, vy))), tuple(P((vx + k * 260, POSTER + 200))), 255, 3, cv2.LINE_AA, 4)
    for j in range(1, 8):
        yy = horizon + (POSTER - horizon) * (j / 8) ** 1.8
        cv2.line(ln, (0, int(yy)), (W, int(yy)), 255, 2, cv2.LINE_AA)
    lm = ln.astype(np.float32)[horizon:, :, None] / 255 * 0.22
    img[horizon:] = img[horizon:] * (1 - lm) + np.array(ground1, np.float32) * 0.55 * lm
    img[horizon - 2:horizon + 2] = np.array(ground1, np.float32) * 0.8
    return img

def flat_bg(c0, c1, seed=0, ang_glow=None):
    img = np.zeros((H, W, 3), np.float32)
    y = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    img[:] = np.array(c0, np.float32) + (np.array(c1, np.float32) - np.array(c0, np.float32)) * y
    img *= (1 + 0.03 * fbm(H, W, seed + 5, 4, 3))[..., None]
    return img

def speed_lines(img, y0, y1, col, a=0.25, n=9, off=0.0):
    """Parallel deco speed lines (thin -> thick) across the poster, drifting with `off`."""
    m = np.zeros((H, W), np.uint8)
    for k in range(n):
        y = y0 + (y1 - y0) * k / max(1, n - 1)
        th = 2 + k
        x = int((off * (60 + 10 * k)) % 200) - 200
        cv2.line(m, (x, int(y)), (W + 200, int(y)), 255, th, cv2.LINE_AA)
    mm = m.astype(np.float32)[..., None] / 255 * a
    img[:] = img * (1 - mm) + np.array(col, np.float32) * mm

BGS = {}
def bg(name):
    if name not in BGS:
        if name == "hook":
            BGS[name] = sky_bg((24, 36, 92), (54, 88, 170), (236, 184, 108), 1060, (214, 150, 74), (150, 86, 40), glowc=(255, 210, 140), glowxy=(540, 1060), seed=1)
        elif name == "navy":
            BGS[name] = flat_bg((20, 28, 60), (44, 62, 120), 2)
        elif name == "teal":
            BGS[name] = sky_bg((20, 70, 78), (40, 118, 120), (220, 196, 140), 1120, (230, 200, 150), (176, 124, 70), glowc=(255, 236, 190), glowxy=(540, 1120), seed=3)
        elif name == "cream":
            BGS[name] = flat_bg((246, 236, 212), (226, 206, 168), 4)
        elif name == "ochre":
            BGS[name] = sky_bg((150, 60, 38), (206, 112, 58), (246, 206, 140), 1180, (228, 176, 104), (160, 92, 46), glowc=(255, 230, 170), glowxy=(540, 1180), seed=5)
        elif name == "brick":
            BGS[name] = flat_bg((132, 42, 32), (196, 86, 50), 6)
        elif name == "end":
            BGS[name] = sky_bg((18, 26, 56), (40, 64, 138), (222, 170, 96), 1250, (200, 140, 70), (130, 74, 36), glowc=(255, 200, 120), glowxy=(540, 1250), seed=7)
    return BGS[name]

def frame_border(img):
    """Navy margin, gold inline, stepped deco corners."""
    m = 26
    img[:m] = NAVY; img[:, :m] = NAVY; img[:, W - m:] = NAVY; img[POSTER - m:POSTER] = NAVY
    g = np.zeros((H, W), np.uint8)
    cv2.rectangle(g, (m + 12, m + 12), (W - m - 13, POSTER - m - 13), 255, 3, cv2.LINE_AA)
    for (cx, cy, sx, sy) in ((m, m, 1, 1), (W - m, m, -1, 1), (m, POSTER - m, 1, -1), (W - m, POSTER - m, -1, -1)):
        for k, s in enumerate((70, 48, 26)):
            pts = np.array([[cx, cy + sy * s], [cx + sx * s, cy + sy * s], [cx + sx * s, cy]], np.int32)
            cv2.polylines(g, [pts], False, 255, 3, cv2.LINE_AA)
        cv2.rectangle(g, (min(cx, cx + sx * 14), min(cy, cy + sy * 14)), (max(cx, cx + sx * 14), max(cy, cy + sy * 14)), 255, -1)
    gm = g.astype(np.float32)[..., None] / 255
    img[:] = img * (1 - gm) + np.array(GOLD, np.float32) * gm

# ---------------- athletes + rope ----------------
def rope_y(x, xl, xr, yl, yr, sag):
    u = (x - xl) / max(1, xr - xl)
    return yl + (yr - yl) * u + sag * 4 * u * (1 - u)

def athlete(m, fx, fy, h, side, lean, phase, rope):
    """Faceless geometric puller drawn into mask m. side=-1 pulls to the left (leans left), +1 to the right."""
    s = side
    a = math.radians(lean + 3 * math.sin(phase))
    hip = (fx - s * 0.02 * h, fy - 0.42 * h)
    ff = (fx + -s * 0.30 * h, fy)        # front (braced) foot toward the rope centre
    knee = (fx + s * 0.06 * h, fy - 0.21 * h); bf = (fx + s * 0.02 * h, fy)
    sh = (hip[0] + s * math.sin(a) * 0.36 * h, hip[1] - math.cos(a) * 0.36 * h)
    hd = (sh[0] + s * math.sin(a) * 0.14 * h - s * 0.02 * h, sh[1] - math.cos(a) * 0.14 * h)
    hx = sh[0] - s * 0.34 * h; hy = rope(hx)
    th = max(2, int(0.085 * h))
    cv2.line(m, tuple(P(hip)), tuple(P(ff)), 255, th, cv2.LINE_AA, 4)
    cv2.line(m, tuple(P(hip)), tuple(P(knee)), 255, th, cv2.LINE_AA, 4)
    cv2.line(m, tuple(P(knee)), tuple(P(bf)), 255, th, cv2.LINE_AA, 4)
    # torso trapezoid
    nx, ny = math.cos(a), s * math.sin(a)
    w0, w1 = 0.06 * h, 0.095 * h
    poly = [(hip[0] - nx * w0, hip[1] - ny * w0), (hip[0] + nx * w0, hip[1] + ny * w0),
            (sh[0] + nx * w1, sh[1] + ny * w1), (sh[0] - nx * w1, sh[1] - ny * w1)]
    cv2.fillPoly(m, [P(poly)], 255, cv2.LINE_AA, 4)
    cv2.circle(m, tuple(P(sh)), int(w1 * 16), 255, -1, cv2.LINE_AA, 4)
    cv2.circle(m, tuple(P(hd)), int(0.07 * h * 16), 255, -1, cv2.LINE_AA, 4)
    cv2.line(m, tuple(P(sh)), tuple(P((hx, hy))), 255, max(2, int(0.06 * h)), cv2.LINE_AA, 4)
    # feet wedges
    for f in (ff, bf):
        cv2.line(m, tuple(P(f)), tuple(P((f[0] - s * 0.07 * h, f[1]))), 255, max(2, int(0.05 * h)), cv2.LINE_AA, 4)
    return (hx, hy)

def team(img, xs, fy, h, side, lean, t, rope, c0, c1, shadow=True):
    if shadow:
        sm = np.zeros((H, W), np.uint8)
        for x in xs: cv2.ellipse(sm, (int(x), int(fy + 4)), (int(0.32 * h), int(0.045 * h)), 0, 0, 360, 255, -1, cv2.LINE_AA)
        smf = cv2.GaussianBlur(sm.astype(np.float32) / 255, (0, 0), 0.03 * h + 2)
        img *= (1 - 0.45 * smf)[..., None]
    if len(xs) <= 2:
        m = np.zeros((H, W), np.uint8)
        for k, x in enumerate(xs): athlete(m, x, fy, h, side, lean, t * 5.5 + k * 0.7, rope)
        airfill(img, m.astype(np.float32) / 255, c0, c1, 90 + side * 25); return
    # a chorus line: draw back to front, alternating light/dark so overlapping figures stay readable
    for k in range(len(xs) - 1, -1, -1):
        m = np.zeros((H, W), np.uint8); athlete(m, xs[k], fy, h, side, lean, t * 5.5 + k * 0.7, rope)
        mf = m.astype(np.float32) / 255
        spray_shadow(img, mf, 0, 0, side * 6, 4, 4, 0.35)
        a0 = c0 if k % 2 == 0 else lerp(c0, (255, 240, 210), 0.22)
        airfill(img, mf, a0, c1, 90 + side * 25)

def rope_draw(img, xl, xr, rope, th, a=1.0, col=TAN):
    xs = np.arange(int(xl), int(xr) + 1, 6, dtype=np.float64)
    pts = np.stack([xs, [rope(x) for x in xs]], 1)
    m = np.zeros((H, W), np.uint8)
    cv2.polylines(m, [P(pts)], False, 255, th, cv2.LINE_AA, 4)
    mf = m.astype(np.float32) / 255
    spray_shadow(img, mf, 0, 0, 4, 10, 5, 0.35, a)
    airfill(img, mf, (240, 214, 160), (150, 110, 62), 90, a)
    # twist marks
    tw = np.zeros((H, W), np.uint8); step = max(8, int(th * 0.9))
    for x in np.arange(xl, xr, step):
        y = rope(x); d = th * 0.42
        cv2.line(tw, tuple(P((x - d * 0.5, y - d))), tuple(P((x + d * 0.5, y + d))), 255, max(1, th // 6), cv2.LINE_AA, 4)
    twm = (tw.astype(np.float32) / 255 * mf)[..., None] * 0.45 * a
    img[:] = img * (1 - twm) + np.array((90, 62, 34), np.float32) * twm

def ribbon(img, x, y, s=1.0, ph=0.0, col=RED):
    m = fullmask(lambda mm: cv2.fillPoly(mm, [P([(x - 16 * s, y), (x + 16 * s, y), (x + 4 * s + 6 * math.sin(ph) * s, y + 90 * s), (x - 4 * s + 6 * math.sin(ph) * s, y + 70 * s)])], 255, cv2.LINE_AA, 4))
    spray_shadow(img, m, 0, 0, 5, 8, 4, 0.35)
    airfill(img, m, (232, 80, 56), (150, 30, 24), 90)

# ---------------- props (sprites) ----------------
def blit(img, rgb, al, cx, cy, s=1.0, ang=0.0, a=1.0, shadow=0.5, sh_off=(14, 18), blur=10):
    h, w = al.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, s)
    M[0, 2] += cx - w / 2; M[1, 2] += cy - h / 2
    A = cv2.warpAffine(al, M, (W, H), flags=cv2.INTER_LINEAR)
    ys, xs = np.where(A > 0.01)
    if len(ys) == 0: return
    y0, y1, x0, x1 = max(0, ys.min() - 50), min(H, ys.max() + 70), max(0, xs.min() - 50), min(W, xs.max() + 70)
    if shadow:
        shm = cv2.GaussianBlur(A[y0:y1, x0:x1], (0, 0), blur)
        shm = np.roll(np.roll(shm, sh_off[1], 0), sh_off[0], 1)
        img[y0:y1, x0:x1] *= (1 - shadow * a * shm)[..., None]
    C = cv2.warpAffine(rgb, M, (W, H), flags=cv2.INTER_LINEAR)
    aa = A[y0:y1, x0:x1, None] * a
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - aa) + C[y0:y1, x0:x1] * aa

def sprite_fill(S, draw, c0, c1, ang=90):
    m = np.zeros((S[1], S[0]), np.uint8); draw(m); mf = m.astype(np.float32) / 255
    yy, xx = np.mgrid[0:S[1], 0:S[0]].astype(np.float32)
    ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
    u = xx * ca + yy * sa; ys, xs = np.nonzero(mf > 0.01)
    lo, hi = (xs * ca + ys * sa).min(), (xs * ca + ys * sa).max()
    u = np.clip((u - lo) / max(1, hi - lo), 0, 1)
    rgb = np.array(c0, np.float32) + (np.array(c1, np.float32) - np.array(c0, np.float32)) * u[..., None]
    return rgb, mf

def make_boot():
    S = (640, 640)
    pts = [(250, 40), (420, 40), (430, 330), (470, 360), (585, 395), (612, 440), (610, 500), (120, 500), (118, 430),
           (150, 330), (240, 300)]
    rgb, al = sprite_fill(S, lambda m: cv2.fillPoly(m, [P(pts)], 255, cv2.LINE_AA, 4), (150, 92, 52), (62, 34, 20), 70)
    # sole + heel
    sole = np.zeros((S[1], S[0]), np.uint8)
    cv2.fillPoly(sole, [P([(110, 492), (618, 492), (612, 540), (330, 540), (300, 520), (230, 520), (230, 560), (110, 560)])], 255, cv2.LINE_AA, 4)
    sm = sole.astype(np.float32) / 255
    rgb = rgb * (1 - sm[..., None]) + np.array((30, 26, 28), np.float32) * sm[..., None]
    al = np.maximum(al, sm)
    # studs / hobnails under the sole
    st = np.zeros((S[1], S[0]), np.uint8)
    for x in list(range(140, 220, 36)) + list(range(350, 600, 42)):
        yb = 560 if x < 230 else 540
        cv2.fillPoly(st, [P([(x - 9, yb), (x + 9, yb), (x + 5, yb + 22), (x - 5, yb + 22)])], 255, cv2.LINE_AA, 4)
    stm = st.astype(np.float32) / 255
    rgb = rgb * (1 - stm[..., None]) + np.array((170, 170, 176), np.float32) * stm[..., None]
    al = np.maximum(al, stm)
    # welt line, cuff, lace hooks + laces, highlight streak
    cv2.line(rgb, (125, 488), (610, 488), (210, 170, 110), 4, cv2.LINE_AA)
    cv2.rectangle(rgb, (250, 40), (420, 78), (52, 28, 16), -1, cv2.LINE_AA)
    for k in range(7):
        y = 100 + k * 34; x = 412 + int(k * 2.5)
        cv2.circle(rgb, (x, y), 8, (232, 186, 86), -1, cv2.LINE_AA)
        if k < 6: cv2.line(rgb, (x, y), (x + 4, y + 34), (236, 224, 196), 5, cv2.LINE_AA)
    hl = np.zeros((S[1], S[0]), np.uint8)
    cv2.line(hl, (290, 90), (300, 300), 255, 26, cv2.LINE_AA); cv2.line(hl, (300, 360), (520, 410), 255, 18, cv2.LINE_AA)
    hlm = cv2.GaussianBlur(hl.astype(np.float32) / 255, (0, 0), 9)[..., None] * 0.35
    rgb = rgb * (1 - hlm) + np.array((255, 220, 170), np.float32) * hlm
    return rgb, al
BOOT = make_boot()

def make_foot():
    S = (360, 620)
    def d(m):
        cv2.ellipse(m, (180, 360), (110, 200), 0, 0, 360, 255, -1, cv2.LINE_AA)
        cv2.ellipse(m, (175, 520), (95, 90), 0, 0, 360, 255, -1, cv2.LINE_AA)
        cv2.ellipse(m, (60, 330), (55, 110), 0, 0, 360, 0, -1, cv2.LINE_AA)  # arch
        for (x, y, r) in ((110, 120, 44), (178, 98, 33), (232, 108, 28), (276, 132, 24), (308, 170, 20)):
            cv2.circle(m, (x, y), r, 255, -1, cv2.LINE_AA)
    return sprite_fill(S, d, (244, 222, 186), (196, 146, 98), 100)
FOOT = make_foot()

def make_medal(c0, c1, txt):
    S = (420, 640)
    rgb = np.zeros((S[1], S[0], 3), np.float32); al = np.zeros((S[1], S[0]), np.float32)
    # ribbon V (navy with cream centre stripe)
    for (pts, col) in (([(90, 0), (200, 0), (230, 330), (150, 330)], NAVY), ([(330, 0), (220, 0), (190, 330), (270, 330)], NAVY),
                       ([(128, 0), (160, 0), (196, 300), (176, 300)], CREAM), ([(292, 0), (260, 0), (224, 300), (244, 300)], CREAM)):
        r_, a_ = sprite_fill(S, lambda m: cv2.fillPoly(m, [P(pts)], 255, cv2.LINE_AA, 4), col, tuple(c * 0.7 for c in col), 90)
        rgb = rgb * (1 - a_[..., None]) + r_ * a_[..., None]; al = np.maximum(al, a_)
    r_, a_ = sprite_fill(S, lambda m: cv2.circle(m, (210, 440), 180, 255, -1, cv2.LINE_AA), c0, c1, 60)
    rgb = rgb * (1 - a_[..., None]) + r_ * a_[..., None]; al = np.maximum(al, a_)
    r2, a2 = sprite_fill(S, lambda m: cv2.circle(m, (210, 440), 146, 255, -1, cv2.LINE_AA), c1, c0, 60)
    rgb = rgb * (1 - a2[..., None]) + r2 * a2[..., None]
    # laurel ticks around the inner ring
    for k in range(26):
        ang = math.radians(110 + k * (320 / 26))
        if 250 < math.degrees(ang) % 360 < 290: continue
        x, y = 210 + 160 * math.cos(ang), 440 + 160 * math.sin(ang)
        cv2.ellipse(rgb, (int(x), int(y)), (13, 6), math.degrees(ang) + 60, 0, 360, tuple(c * 0.62 for c in c1), -1, cv2.LINE_AA)
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    d.text((212, 404), txt, font=F(CZ, 64, "Black"), fill=tuple(int(c * 0.55) for c in c1), anchor="mm")
    d.text((210, 400), txt, font=F(CZ, 64, "Black"), fill=tuple(int(min(255, c * 1.12)) for c in c0), anchor="mm")
    d.text((210, 486), "1908", font=F(CZ, 54, "Bold"), fill=tuple(int(c * 0.5) for c in c1), anchor="mm")
    rgb = np.asarray(im).astype(np.float32)
    hl = np.zeros((S[1], S[0]), np.float32); cv2.ellipse(hl, (150, 370), (70, 34), -40, 0, 360, 1.0, -1, cv2.LINE_AA)
    hl = cv2.GaussianBlur(hl, (0, 0), 14)[..., None] * 0.5
    rgb = rgb * (1 - hl) + 255 * hl
    return rgb, al
MEDALS = [make_medal((250, 214, 120), (176, 120, 36), "I"), make_medal((236, 238, 242), (140, 146, 158), "II"),
          make_medal((224, 150, 96), (130, 70, 36), "III")]

_ST = {}
def stamp(text, size=110, col=RED):
    k = (text, size)
    if k not in _ST:
        f = F(JO, size, "Black"); tw = int(sum(f.getlength(c) for c in text) + 0.12 * size * (len(text) - 1))
        w, h = tw + 120, int(size * 1.0) + 100
        im = Image.new("L", (w, h), 0); d = ImageDraw.Draw(im)
        d.rectangle((10, 10, w - 11, h - 11), outline=255, width=12)
        d.rectangle((28, 28, w - 29, h - 29), outline=255, width=4)
        x = 60
        for c in text:
            d.text((x, h / 2), c, font=f, fill=255, anchor="lm"); x += f.getlength(c) + 0.12 * size
        a = np.asarray(im).astype(np.float32) / 255
        wear = np.clip(1.6 + 0.9 * fbm(h, w, len(text), 4, 10), 0, 1)
        a = a * (0.55 + 0.45 * wear)
        rgb = np.zeros((h, w, 3), np.float32); rgb[:] = col
        _ST[k] = (rgb, a)
    return _ST[k]

def slam(img, spr, cx, cy, lt, t0, ang=-8, s0=1.0):
    if lt < t0: return
    p = seq(lt, t0, 0.18); s = s0 * (1 + 0.8 * (1 - eout(p)))
    blit(img, spr[0], spr[1], cx, cy, s, ang, min(1, p * 2), 0.25, (6, 8), 4)

# ---------------- scenes ----------------
def wt(ln, k):
    i = min(ln["_w0"] + k, ln["_w1"] - 1); return words[i][1] - ln["_s"]

def tug(img, t, cx, ground, h, n, spread, drift, lean=32, rope_lift=0.52, c_l=(ULTRA, NAVY), c_r=(RED, BRICK), xl=60, xr=1020):
    """Two teams + rope. drift moves the rope (and ribbon) along x."""
    ry = ground - rope_lift * h
    rope = lambda x: rope_y(x, xl, xr, ry, ry, 10 + 4 * math.sin(t * 7))
    gap = 0.36 * h + 24
    left = [cx - gap - k * spread + drift for k in range(n)]
    right = [cx + gap + k * spread + drift for k in range(n)]
    rope_draw(img, xl, xr, rope, max(8, int(h * 0.055)))
    team(img, left, ground, h, -1, lean, t, rope, c_l[0], c_l[1])
    team(img, right, ground, h, 1, lean, t + 0.3, rope, c_r[0], c_r[1])
    ribbon(img, cx + drift, rope(cx + drift) + 4, h / 420, t * 6)

def sc_hook(img, ln, lt, dur, t):
    img[:] = bg("hook")
    speed_lines(img, 640, 860, CREAM, 0.12, 8, t)
    drift = 30 * math.sin(t * 2.2) - 10 * t
    tug(img, t, 540, 1330, 360, 2, 225, drift, 34)
    gtext(img, "TUG OF WAR", 540, 250, 190, (255, 240, 210), (236, 176, 92), shadow=0.6)
    label(img, "WAS AN", 540, 400, 64, CREAM, track=0.5)
    gtext(img, "OLYMPIC SPORT", 540, 510, 130, (255, 214, 120), (214, 120, 50), shadow=0.6)
    label(img, "1900  ·  1904  ·  1908  ·  1912  ·  1920", 540, 640, 40, (240, 224, 190), 0.9, 0.12)

def sc_tease(img, ln, lt, dur, t):
    img[:] = bg("navy")
    speed_lines(img, 980, 1240, GOLD, 0.35, 9, t)
    s = 0.95 + 0.05 * eout(seq(lt, 0, 0.3))
    bob = 10 * math.sin(lt * 4)
    blit(img, BOOT[0], BOOT[1], 520, 980 + bob, s * 1.15, 4 * math.sin(lt * 2), 1.0, 0.6, (18, 30), 14)
    gtext(img, "THE FIGHT", 540, 230, 150, (255, 240, 210), (236, 176, 92))
    gtext(img, "OVER BOOTS", 540, 390, 150, (255, 214, 120), (214, 120, 50))
    t2 = wt(ln, 5) - 0.1
    if lt > t2:
        p = eout(seq(lt, t2, 0.3)); sc = 1 + 0.06 * math.sin((lt - t2) * 7)
        gtext(img, "?", 880, 760, int(260 * sc), (232, 80, 56), (150, 30, 24), a=p)
        label(img, "WAIT FOR IT", 540, 1420, 50, CREAM, p)

def sc_years(img, ln, lt, dur, t):
    img[:] = bg("teal")
    speed_lines(img, 560, 700, CREAM, 0.14, 7, t)
    gtext(img, "1900 — 1920", 540, 230, 150, (255, 244, 220), (232, 184, 104))
    label(img, "PART OF THE OLYMPIC GAMES", 540, 370, 46, CREAM, track=0.22)
    # rope timeline with knots
    ry = 860
    rope = lambda x: rope_y(x, 50, 1030, ry, ry, 18 + 4 * math.sin(t * 3))
    rope_draw(img, 50, 1030, rope, 40)
    years = ["1900", "1904", "1908", "1912", "1920"]
    T = max(0.6, wt(ln, 3) - 0.1)
    for k, yv in enumerate(years):
        t0 = 0.1 + k * (T / 5)
        if lt < t0: continue
        p = seq(lt, t0, 0.25); x = 130 + k * 205; y = rope(x)
        r = 38 * back(p)
        km = fullmask(lambda m: cv2.circle(m, tuple(P((x, y))), int(r * 16), 255, -1, cv2.LINE_AA, 4))
        spray_shadow(img, km, 0, 0, 5, 9, 5, 0.4)
        airfill(img, km, (250, 228, 180), (150, 104, 56), 70)
        # tag hanging below
        ty = y + 150 + 10 * math.sin(lt * 3 + k)
        cv2.line(img, (int(x), int(y + r)), (int(x), int(ty - 40)), (60, 50, 40), 3, cv2.LINE_AA)
        tg = fullmask(lambda m: cv2.rectangle(m, (int(x - 88), int(ty - 42)), (int(x + 88), int(ty + 42)), 255, -1, cv2.LINE_AA))
        spray_shadow(img, tg, 0, 0, 6, 10, 6, 0.4, p)
        airfill(img, tg, (246, 236, 210), (220, 198, 158), 90, p)
        label(img, yv, x, ty, 56, NAVY if k != 2 else RED, p, 0.02, "Black")
    t3 = wt(ln, 8) - 0.1
    if lt > t3:
        p = seq(lt, t3, 0.3)
        tg = fullmask(lambda m: cv2.rectangle(m, (150, 1190), (930, 1360), 255, -1, cv2.LINE_AA))
        spray_shadow(img, tg, 0, 0, 8, 12, 8, 0.45, p)
        airfill(img, tg, (36, 48, 96), NAVY, 90, p)
        label(img, "TRACK  &  FIELD", 540, 1275, 92, GOLD, p, 0.06, "Black")

def sc_rules(img, ln, lt, dur, t):
    img[:] = bg("ochre")
    gtext(img, "8 VS 8", 540, 230, 200, (255, 246, 226), (246, 206, 140), shadow=0.6)
    # six-foot marks on the ground
    gy = 1300; mx0, mx1 = 430, 650
    t2 = wt(ln, 4) - 0.1
    pull = eout(seq(lt, t2 + 0.2, 1.4)) if lt > t2 else 0.0
    drift = -0.0 + (mx1 - mx0) * pull * -1 + 6 * math.sin(t * 9) * (1 - pull)
    for x, col in ((mx0, CREAM), (mx1, CREAM)):
        m = fullmask(lambda mm: cv2.line(mm, (x, 1150), (x, 1330), 255, 6, cv2.LINE_AA))
        airfill(img, m, col, col, 90, 0.85)
    if lt > t2:
        p = seq(lt, t2, 0.3)
        m = fullmask(lambda mm: (cv2.line(mm, (mx0, 1405), (mx1, 1405), 255, 5, cv2.LINE_AA),
                                 cv2.fillPoly(mm, [P([(mx0, 1405), (mx0 + 26, 1390), (mx0 + 26, 1420)])], 255, cv2.LINE_AA, 4),
                                 cv2.fillPoly(mm, [P([(mx1, 1405), (mx1 - 26, 1390), (mx1 - 26, 1420)])], 255, cv2.LINE_AA, 4)))
        airfill(img, m, NAVY, NAVY, 90, p)
        gtext(img, "6 FEET", 540, 1460 - 10, 64, NAVY, NAVY, a=p, shadow=0)
        label(img, "FIRST TO PULL", 540, 470, 56, NAVY, p, 0.2)
        label(img, "THE OTHER SIDE 6 FEET WINS", 540, 540, 46, NAVY, p, 0.12)
    else:
        label(img, "EIGHT PULLERS A SIDE", 540, 470, 52, NAVY, 1.0, 0.2)
    cx = (mx1 + 0)  # ribbon starts on the right mark and is dragged to the left mark
    tug(img, t, mx1, 1330, 380, 8, 38, drift, 30, xl=40, xr=1040, c_l=(ULTRA, NAVY), c_r=(RED, BRICK))

def sc_medals(img, ln, lt, dur, t):
    img[:] = bg("navy")
    speed_lines(img, 380, 520, GOLD, 0.22, 7, t)
    gtext(img, "1908", 540, 200, 170, (255, 236, 180), (220, 150, 60))
    label(img, "LONDON  ·  A CLEAN SWEEP", 540, 330, 44, CREAM, track=0.18)
    # stepped podium
    steps = [(370, 710, 1180), (60, 370, 1260), (710, 1020, 1320)]  # gold centre, silver left, bronze right
    for (x0, x1, y0), col in zip(steps, ((236, 184, 96), (196, 200, 210), (210, 140, 92))):
        m = fullmask(lambda mm: cv2.rectangle(mm, (x0, y0), (x1, POSTER - 40), 255, -1))
        airfill(img, m, col, tuple(c * 0.55 for c in col), 90)
        cv2.line(img, (x0, y0), (x1, y0), (255, 248, 230), 4, cv2.LINE_AA)
    names = ["CITY OF LONDON", "LIVERPOOL", "METROPOLITAN"]
    pos = [(540, 830), (215, 910), (865, 970)]
    order = [0, 1, 2]
    for k in order:
        word_i = [5, 6, 8][k]
        t0 = wt(ln, word_i) - 0.15 if k else min(0.25, wt(ln, word_i) - 0.15)
        if lt < t0: continue
        p = seq(lt, t0, 0.35)
        x, y = pos[k]; yy = y - 500 * (1 - eout(p)) + 18 * math.sin(lt * 2 + k) * 0.3
        sw = 6 * math.sin(lt * 2.5 + k) * eout(p)
        blit(img, MEDALS[k][0], MEDALS[k][1], x, yy, 0.62, sw, 1.0, 0.5, (10, 16), 8)
        py = [1180, 1260, 1320][k]
        label(img, names[k], x, py + 60, 34 if k != 2 else 32, NAVY, min(1, p * 2), 0.06, "Black", 290)
        label(img, "POLICE", x, py + 108, 40, NAVY, min(1, p * 2), 0.3, "Medium", 290)
    if lt > wt(ln, 3) - 0.1:
        p = seq(lt, wt(ln, 3) - 0.1, 0.3)
        label(img, "ALL THREE: BRITISH POLICE TEAMS", 540, 420, 40, GOLD, p, 0.1, "Bold")

def sc_boots(img, ln, lt, dur, t):
    img[:] = bg("cream")
    speed_lines(img, 1150, 1400, (200, 160, 110), 0.35, 9, t)
    gtext(img, "ILLEGAL", 540, 210, 170, (60, 80, 150), NAVY, shadow=0.35)
    gtext(img, "BOOTS?", 540, 380, 170, (60, 80, 150), NAVY, shadow=0.35)
    label(img, "1908  ·  USA  vs  LIVERPOOL POLICE", 540, 510, 40, BRICK, 1.0, 0.1, "Bold")
    p = eout(seq(lt, 0, 0.35)); stomp = seq(lt, 0, 0.35)
    shake = 8 * math.exp(-(lt - 0.35) * 10) * math.sin(lt * 70) if lt > 0.35 else 0
    blit(img, BOOT[0], BOOT[1], 540 + shake, 1000 - 260 * (1 - p), 1.25, -6 * (1 - p), 1.0, 0.55, (20, 34), 14)
    # dust puffs on landing
    if 0.3 < lt < 1.2:
        q = (lt - 0.3) / 0.9
        for s_ in (-1, 1):
            m = fullmask(lambda mm: cv2.circle(mm, (int(540 + s_ * (260 + 160 * q)), int(1340 - 30 * q)), int(30 + 50 * q), 255, -1, cv2.LINE_AA))
            airfill(img, m, (226, 206, 170), (200, 170, 130), 90, 0.6 * (1 - q))
    t2 = wt(ln, 3) - 0.1
    slam(img, stamp("PROTEST!"), 560, 690, lt, t2, -9)

def sc_barefoot(img, ln, lt, dur, t):
    img[:] = bg("brick")
    speed_lines(img, 470, 620, (240, 200, 150), 0.18, 7, t)
    gtext(img, "REMATCH", 540, 200, 150, (255, 240, 210), (240, 190, 120))
    gtext(img, "IN BARE FEET?", 540, 350, 120, (255, 220, 150), (232, 160, 80))
    p = eout(seq(lt, 0.0, 0.35))
    blit(img, BOOT[0], BOOT[1], 290, 960, 0.75, 0, 1.0, 0.5, (14, 22), 10)
    if lt > 0.25:
        q = seq(lt, 0.25, 0.25)
        m = fullmask(lambda mm: (cv2.line(mm, (120, 790), (460, 1130), 255, 28, cv2.LINE_AA), cv2.line(mm, (460, 790), (120, 1130), 255, 28, cv2.LINE_AA)))
        spray_shadow(img, m, 0, 0, 5, 8, 5, 0.4, q)
        airfill(img, m, (250, 236, 210), (220, 200, 170), 90, q)
    for k, (x, y, ang, t0) in enumerate(((700, 1050, -14, 0.35), (880, 830, 12, 0.6))):
        if lt < t0: continue
        q = eout(seq(lt, t0, 0.2))
        blit(img, FOOT[0], FOOT[1], x, y, 0.62 * (1 + 0.3 * (1 - q)), ang, q, 0.45, (10, 16), 8)
    t2 = wt(ln, 6) - 0.1
    if lt > t2:
        slam(img, stamp("USA WITHDREW", 90, NAVY), 540, 1340, lt, t2, -6)

def sc_end(img, ln, lt, dur, t):
    img[:] = bg("end")
    ca = ln["scene"].get("click_at", 0.45)
    on = eout(seq(lt, ca, 0.3))
    gtext(img, "SOUNDS FAKE?", 540, 230, 130, (255, 240, 210), (236, 176, 92), a=1.0)
    # gold-rimmed track plaque
    m = fullmask(lambda mm: cv2.rectangle(mm, (70, 700), (1010, 1030), 255, -1, cv2.LINE_AA))
    spray_shadow(img, m, 0, 0, 10, 16, 10, 0.5)
    airfill(img, m, (34, 46, 92), NAVY, 90)
    cv2.rectangle(img, (84, 714), (996, 1016), GOLD, 4, cv2.LINE_AA)
    for x in (330, 750):
        cv2.line(img, (x, 740), (x, 990), (120, 110, 90), 4, cv2.LINE_AA)
    label(img, "FAKE", 210, 780, 64, lerp((236, 90, 70), (110, 100, 100), on), 1.0, 0.1, "Black")
    label(img, "TRUE", 880, 780, 64, lerp((120, 120, 120), (250, 210, 110), on), 1.0, 0.1, "Black")
    ry = 900
    rope = lambda x: rope_y(x, 70, 1010, ry, ry, 6 * (1 - on) + 3 * math.sin(lt * 20) * (1 - on))
    rope_draw(img, 30, 1050, rope, 34)
    rx = 210 + (880 - 210) * on
    ribbon(img, rx, ry + 8, 1.1, lt * 5)
    if lt > ca:
        q = seq(lt, ca + 0.05, 0.3)
        glow(img, 880, 900, 120, (255, 200, 100), 0.35 * q)
        gtext(img, "IT'S TRUE.", 540, 470, 150, (255, 226, 140), (220, 140, 50), a=q, sc=1 + 0.2 * (1 - eout(q)))
        label(img, "FOLLOW FOR MORE", 540, 600, 62, CREAM, seq(lt, ca + 0.35, 0.3), 0.25, "Bold")

SCENES = {"hook": sc_hook, "tease": sc_tease, "years": sc_years, "rules": sc_rules, "medals": sc_medals,
          "boots": sc_boots, "barefoot": sc_barefoot, "end": sc_end}

# ---------------- narration + music ----------------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32)
BPM = 116; BEAT = 60 / BPM
def hz(m): return 440.0 * 2 ** ((m - 69) / 12)
def brass(f, dur, g):
    x = np.arange(int(dur * SR)) / SR
    env = np.minimum(1, x / 0.018) * np.exp(-x * 5.5)
    vib = 1 + 0.004 * np.sin(2 * np.pi * 5.5 * x)
    s = sum(np.sin(2 * np.pi * f * h * x * vib) / h ** 1.1 * (1 if h < 4 else 0.6) for h in range(1, 8))
    return (s * env * g).astype(np.float32)
def tuba(f, dur, g):
    x = np.arange(int(dur * SR)) / SR
    env = np.minimum(1, x / 0.03) * np.exp(-x * 6)
    return ((np.sin(2 * np.pi * f * x) + 0.4 * np.sin(4 * np.pi * f * x) + 0.15 * np.sin(6 * np.pi * f * x)) * env * g).astype(np.float32)
def snare(at, g=0.12):
    x = np.arange(int(0.22 * SR)) / SR
    nz = np.random.default_rng(int(at * 1000) % 99999).normal(0, 1, len(x))
    place(music, at, ((nz * 0.8 + np.sin(2 * np.pi * 190 * x)) * np.exp(-x * 22)).astype(np.float32), g)
def bdrum(at, g=0.3):
    x = np.arange(int(0.4 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (50 + 60 * np.exp(-x * 25)) * x) * np.exp(-x * 8)).astype(np.float32), g)
def crash(at, g=0.08):
    x = np.arange(int(1.6 * SR)) / SR
    nz = np.random.default_rng(int(at * 77) % 9999).normal(0, 1, len(x))
    nz = nz - np.convolve(nz, np.ones(4) / 4, mode="same")
    place(music, at, (nz * np.exp(-x * 2.6)).astype(np.float32), g)
# Bb major march: Bb - Eb - F - Bb  (roots in MIDI)
CH = [(46, (58, 62, 65)), (51, (58, 63, 67)), (53, (57, 60, 65)), (46, (58, 62, 65))]
b = 0; t0 = 0.0
while t0 < total - 0.8:
    bar = (b // 4) % 4; beat = b % 4; root, ch = CH[bar]
    place(music, t0, tuba(hz(root if beat % 2 == 0 else root + 7), BEAT * 0.8, 0.22))
    for m_ in ch: place(music, t0 + BEAT / 2, brass(hz(m_), BEAT * 0.4, 0.035))
    if beat in (0, 2): bdrum(t0, 0.2)
    if beat in (1, 3): snare(t0, 0.07)
    if beat == 3: snare(t0 + BEAT * 0.75, 0.04)
    b += 1; t0 += BEAT
# bugle fanfare at the hook
for k, m_ in enumerate((70, 74, 77, 82)):
    place(music, 0.02 + k * 0.11, brass(hz(m_), 0.35 if k < 3 else 0.8, 0.09))
hook_hit(music, 0.4); crash(0.0, 0.07)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]; typ = ln["scene"]["type"]
    if i > 0:
        whoosh(music, s0 - 0.1, 0.13, 0.4)
        for r in range(5): snare(s0 - 0.3 + r * 0.05, 0.03 + 0.008 * r)
        bdrum(s0 + 0.08, 0.3)
    if typ == "boots":
        bdrum(s0 + 0.35, 0.45)
    if typ == "end":
        c = s0 + ln["scene"].get("click_at", 0.45)
        bdrum(c, 0.45); crash(c, 0.08)
        for k, m_ in enumerate((70, 74, 77, 82)): place(music, c + 0.05 + k * 0.09, brass(hz(m_), 0.3 if k < 3 else 1.0, 0.08))
# stamp thuds
def stamp_at(ln, k): return ln["_s"] + (words[min(ln["_w0"] + k, ln["_w1"] - 1)][1] - ln["_s"]) - 0.1 + 0.15
for ln in spec["lines"]:
    if ln["scene"]["type"] == "boots": bdrum(stamp_at(ln, 3), 0.4); snare(stamp_at(ln, 3), 0.1)
    if ln["scene"]["type"] == "barefoot": bdrum(stamp_at(ln, 6), 0.4); snare(stamp_at(ln, 6), 0.1)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------------- compositing ----------------
groups = caption_groups(words, 3)
CAP_Y = 1640
_CM = {}
def cmask(w, size):
    k = (w, size)
    if k not in _CM:
        f = F(JO, size, "Bold"); bb = f.getbbox(w); pad = 10
        im = Image.new("L", (bb[2] - bb[0] + 2 * pad, size + 2 * pad), 0)
        ImageDraw.Draw(im).text((pad - bb[0], pad + size * 0.86), w, font=f, fill=255, anchor="ls")
        _CM[k] = (np.asarray(im).astype(np.float32) / 255, f.getlength(w))
    return _CM[k]

BASE = None
def base_plinth():
    b_ = np.zeros((H - POSTER, W, 3), np.float32)
    y = np.linspace(0, 1, H - POSTER, dtype=np.float32)[:, None, None]
    b_[:] = np.array((26, 34, 66), np.float32) * (1 - 0.35 * y)
    b_ *= (1 + 0.03 * fbm(H - POSTER, W, 21, 3, 4))[..., None]
    for yy, th in ((14, 3), (24, 1)):
        b_[yy:yy + th] = GOLD
    for yy, th in ((H - POSTER - 40, 1), (H - POSTER - 32, 3)):
        b_[yy:yy + th] = np.array(GOLD, np.float32) * 0.7
    return b_

def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return img
    ws = [words[i][0] for i in g]; size = 88
    while sum(cmask(w, size)[1] for w in ws) + 24 * (len(ws) - 1) > 960 and size > 50: size -= 4
    wl = [cmask(w, size)[1] for w in ws]
    x = (W - sum(wl) - 24 * (len(ws) - 1)) / 2
    for i, w, ww in zip(g, ws, wl):
        m, _ = cmask(w, size); act = words[i][1] <= t < words[i][2]
        x0, y0 = int(x) - 10, int(CAP_Y - size * 0.55) - 10
        h_, w_ = m.shape
        if act:
            img[int(CAP_Y + size * 0.5):int(CAP_Y + size * 0.5) + 8, int(x):int(x + ww)] = RED
        sh = cv2.GaussianBlur(m, (0, 0), 3)
        reg = img[y0 + 5:y0 + 5 + h_, x0 + 4:x0 + 4 + w_]; reg *= (1 - 0.7 * sh[:reg.shape[0], :reg.shape[1], None])
        reg = img[y0:y0 + h_, x0:x0 + w_]; al = m[:reg.shape[0], :reg.shape[1], None]
        reg[:] = reg * (1 - al) + np.array(GOLD if act else CREAM, np.float32) * al
        x += ww + 24
    return img

def scene_img(t, i):
    ln = spec["lines"][i]
    lt = max(0.0, t - ln["_s"]) if i else t; dur = ln["_se"] - ln["_s"]
    img = np.zeros((H, W, 3), np.float32)
    SCENES[ln["scene"]["type"]](img, ln, lt, dur, t)
    frame_border(img)
    return img

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
UD = ((XX / W) * 0.55 + (1 - YY / H) * 0.45)  # diagonal from lower-left (0) to upper-right (1)
WIPE = 0.42
def wipe(old, new, ph):
    p = -0.25 + 1.5 * ease(ph)
    img = old.copy()
    sel = UD < p - 0.16
    img[sel] = new[sel]
    for k, (col, w0) in enumerate(((NAVY, 0.16), (GOLD, 0.11), (RED, 0.06))):
        band = (UD >= p - w0) & (UD < p - w0 + 0.05)
        img[band] = col
    return img

def frame(t, fi):
    global BASE
    lines = spec["lines"]; ln = active_line(spec, t) or lines[0]; i = lines.index(ln)
    img = scene_img(t, i)
    if i > 0:
        ph = (t - (ln["_s"] - 0.2)) / WIPE
        if ph < 1: img = wipe(scene_img(ln["_s"] - 0.2, i - 1), img, max(0.0, ph))
    if t > total - 0.45:
        a = ease((t - (total - 0.45)) / 0.45)
        img = img * (1 - a) + scene_img(0.0, 0) * a
    img[:POSTER] *= GRAIN[:POSTER]
    if BASE is None: BASE = base_plinth()
    img[POSTER:] = BASE
    img = caption(img, t)
    y = 1858; pw = (W - 160) * t / total
    cv2.line(img, (80, y), (W - 80, y), (60, 70, 100), 6, cv2.LINE_AA)
    if pw > 1:
        cv2.line(img, (80, y), (int(80 + pw), y), GOLD, 6, cv2.LINE_AA)
        cv2.circle(img, (int(80 + pw), y), 9, (255, 240, 200), -1, cv2.LINE_AA)
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
