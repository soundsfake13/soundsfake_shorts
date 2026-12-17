"""Day 86 — STENCIL CARGO style (pistachios can self-heat and catch fire).
Everything is painted on, bolted to, or stacked inside a steel shipping container on the quay:
- every scene is a different container side filling the frame: trapezoidal corrugations (lit flats, shaded slopes),
  paint mottling, rust streaks bleeding from the top rail, scratches, grime towards the bottom, dark corner posts;
- all type and icons are SPRAY STENCILS (Saira Stencil One): the paint follows the corrugation shading, is worn
  through in spots (noise erosion), carries a soft overspray halo, and sprays on with a left-to-right reveal;
- props: a riveted brushed-aluminium cargo data plate, burlap sacks breathing in a dark hold, a bolted dial gauge whose
  needle climbs from COOL to HOT while the wall warms, an original 'SELF-HEATING' diamond placard slapped on with
  heat shimmer, smoke and embers; flat three-layer stencil flames;
- the container's bottom side rail is the caption bar (hazard stripe on top, white Oswald words, active word in
  safety yellow); the progress bar is a yellow road line painted on the asphalt quay;
- scene cuts: the crane swaps containers — the next one slides in with horizontal motion blur and lands with a shake;
- ending: a yellow steel lever on a riveted plate swings from FAKE to TRUE.
Music: original industrial pulse in D (sub drone, metallic ticks, kick), crane clangs, spray-can hisses, fire crackle.
Usage: python3 engine/styles/day86_stencilcargo.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

WHITE = (236, 230, 214); YEL = (244, 192, 34); RED = (204, 44, 32); BLK = (24, 24, 26); PIST = (150, 192, 72)
SHELL = (232, 214, 172); RUST = (118, 58, 30)
ST = "SairaStencilOne-Regular.ttf"; OS = "Oswald-VF.ttf"
_F = {}
def F(name, s, var="Bold"):
    s = max(6, int(s)); k = (name, s, var)
    if k not in _F:
        f = ImageFont.truetype(f"{FONTS}/{name}", s)
        try: f.set_variation_by_name(var)
        except Exception: pass
        _F[k] = f
    return _F[k]

def fbm(h, w, seed, oct_=5, base=4, gain=0.55):
    r = np.random.default_rng(seed); acc = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    for o in range(oct_):
        gh = max(2, int(base * 2 ** o)); gw = max(2, int(base * 2 ** o * w / h))
        acc += amp * cv2.resize(r.normal(0, 1, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp; amp *= gain
    a = acc / tot
    return (a - a.mean()) / (a.std() + 1e-6)

def seq(lt, t0, d=0.5): return float(np.clip((lt - t0) / d, 0, 1))
def P(pts): return np.round(np.array(pts, np.float64) * 16).astype(np.int32)

def over(img, x0, y0, col, a):
    h, w = a.shape; X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    aa = a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None]
    c = col[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] if isinstance(col, np.ndarray) and col.ndim == 3 else np.array(col, np.float32)
    reg = img[Y0:Y1, X0:X1]; reg[:] = reg * (1 - aa) + c * aa
def darken(img, x0, y0, a, s):
    h, w = a.shape; X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    img[Y0:Y1, X0:X1] *= (1 - s * a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None])
def paint(img, color, draw, a=1.0, blur=0):
    m = np.zeros((H, W), np.uint8); draw(m)
    x, y, w, h = cv2.boundingRect(m)
    if w == 0: return
    pad = int(blur * 3); x0, y0 = max(0, x - pad), max(0, y - pad); x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    aa = m[y0:y1, x0:x1].astype(np.float32) / 255
    if blur: aa = cv2.GaussianBlur(aa, (0, 0), blur)
    aa = aa[..., None] * a
    reg = img[y0:y1, x0:x1]; reg[:] = reg * (1 - aa) + np.array(color, np.float32) * aa

# ---------------- container wall ----------------
RAIL0, RAIL1 = 1500, 1745
PER = 104
def corrugation():
    x = np.arange(W) % PER
    s = np.where(x < 40, 1.0, np.where(x < 52, 0.80 - 0.1 * (x - 40) / 12, np.where(x < 92, 0.90, 1.10)))
    s = cv2.GaussianBlur(s.astype(np.float32)[None, :].repeat(3, 0), (0, 0), 1.6)[1]
    return s
SX = corrugation()
WEARN = fbm(H, W, 86, oct_=4, base=60)
WEAR = np.clip(2.4 + 1.0 * WEARN, 0, 1).astype(np.float32)
MOT = fbm(H, W, 7, oct_=5, base=5)
SHADE = (SX[None, :] * (0.95 + 0.05 * MOT)).astype(np.float32)

def make_wall(col, seed, interior=False):
    r = np.random.default_rng(seed)
    base = np.array(col, np.float32)
    img = base * (0.93 + 0.07 * fbm(H, W, seed, 5, 6))[..., None] * SHADE[..., None]
    # rust streaks from the top rail
    for _ in range(26):
        x = int(r.integers(40, W - 40)); y0 = int(r.choice([70, 70, 70, r.integers(200, 1300)]))
        L = int(r.integers(120, 700)); w = int(r.integers(3, 14))
        m = np.zeros((H, W), np.float32)
        yy = np.arange(y0, min(H, y0 + L))
        for k, yv in enumerate(yy):
            m[yv, max(0, x - w // 2): x + w // 2 + 1] = math.exp(-3 * k / L)
        m = cv2.GaussianBlur(m, (0, 0), 3)
        img = img * (1 - 0.45 * m[..., None]) + np.array(RUST, np.float32) * 0.45 * m[..., None]
    # scratches
    sc = np.zeros((H, W), np.uint8)
    for _ in range(60):
        x, y = r.integers(40, W - 40), r.integers(80, RAIL0 - 20); a = r.uniform(-0.5, 0.5); L = r.integers(20, 120)
        cv2.line(sc, (int(x), int(y)), (int(x + L * math.cos(a)), int(y + L * math.sin(a))), 255, 1, cv2.LINE_AA)
    scm = sc.astype(np.float32)[..., None] / 255
    img = img * (1 - 0.35 * scm) + np.array((190, 180, 160), np.float32) * 0.35 * scm
    # grime to the bottom, top rail, corner posts
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
    img *= 1 - 0.28 * np.clip((yy - 0.55) / 0.25, 0, 1) * (0.7 + 0.3 * MOT[..., None])
    rail = base * 0.62
    img[:72] = rail * (0.9 + 0.08 * fbm(72, W, seed + 3, 3, 3)[..., None])
    img[62:72] *= 0.55; img[8:14] *= 1.25
    for x0, x1 in ((0, 38), (W - 38, W)):
        img[:, x0:x1] = rail * 0.75 * (0.92 + 0.08 * MOT[:, x0:x1, None])
        img[:, (x1 - 6 if x0 == 0 else x0):(x1 if x0 == 0 else x0 + 6)] *= 0.5
    # bottom side rail = caption bar, with hazard stripe
    rr = np.array((34, 34, 36), np.float32) * (0.9 + 0.1 * fbm(RAIL1 - RAIL0, W, seed + 9, 4, 8)[..., None])
    img[RAIL0:RAIL1] = rr
    xs, ys = np.meshgrid(np.arange(W), np.arange(RAIL0, RAIL0 + 30))
    hz = (((xs + ys) // 40) % 2 == 0)
    img[RAIL0:RAIL0 + 30] = np.where(hz[..., None], np.array(YEL, np.float32), np.array(BLK, np.float32)) * (0.88 + 0.12 * WEAR[RAIL0:RAIL0 + 30, :, None])
    img[RAIL0 + 30:RAIL0 + 36] *= 0.4
    img[RAIL0 + 36:RAIL0 + 40] *= 1.5
    for bx in range(70, W, 190):
        cv2.circle(img, (bx, RAIL1 - 26), 9, (70, 70, 72), -1, cv2.LINE_AA)
        cv2.circle(img, (bx - 2, RAIL1 - 28), 4, (110, 110, 112), -1, cv2.LINE_AA)
    # asphalt quay
    q = np.array((44, 44, 46), np.float32) * (0.85 + 0.15 * fbm(H - RAIL1, W, seed + 11, 3, 40)[..., None])
    img[RAIL1:] = q; img[RAIL1:RAIL1 + 14] *= 0.45
    return img

BGS = {}
def bg(name):
    if name not in BGS:
        cols = {"rust": (168, 72, 40), "teal": (34, 92, 98), "mustard": (196, 148, 46), "blue": (64, 84, 104),
                "oxide": (120, 36, 30), "green": (46, 84, 58)}
        BGS[name] = make_wall(cols[name], sum(map(ord, name)))
    return BGS[name]

# ---------------- stencil spray paint ----------------
_TM = {}
def tmask(text, size, font=ST, maxw=960):
    while F(font, size).getlength(text) > maxw and size > 30: size -= 4
    k = (text, size, font)
    if k not in _TM:
        f = F(font, size); bb = f.getbbox(text); pad = 18
        w, h = bb[2] - bb[0] + 2 * pad, bb[3] - bb[1] + 2 * pad
        im = Image.new("L", (w, h), 0); ImageDraw.Draw(im).text((pad - bb[0], pad - bb[1]), text, font=f, fill=255)
        _TM[k] = np.asarray(im).astype(np.float32) / 255
    return _TM[k]

def spray(img, m, x0, y0, color, a=1.0, reveal=1.0, shade=True, over_=0.25):
    """Stencil paint: wear, overspray halo, corrugation shading, left-to-right spray reveal."""
    h, w = m.shape
    X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0 or a <= 0 or reveal <= 0: return
    mm = m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    if reveal < 1:
        xs = np.arange(X0 - x0, X1 - x0, dtype=np.float32)
        mm = mm * np.clip((reveal * (w + 60) - xs) / 50, 0, 1)[None, :]
    halo = cv2.GaussianBlur(mm, (0, 0), 5) * over_
    al = np.clip(mm * WEAR[Y0:Y1, X0:X1] + halo, 0, 1)[..., None] * a
    c = np.array(color, np.float32)
    if shade: c = c * SHADE[Y0:Y1, X0:X1, None]
    reg = img[Y0:Y1, X0:X1]; reg[:] = reg * (1 - al) + c * al

def stext(img, text, cx, cy, size, color, a=1.0, reveal=1.0, font=ST, maxw=960, shade=True):
    m = tmask(text, size, font, maxw); h, w = m.shape
    spray(img, m, int(cx - w / 2), int(cy - h / 2), color, a, reveal, shade)

# ---------------- stencil icons (flat masks with stencil bridges) ----------------
def bridges(m, ang, gap, step):
    h, w = m.shape; b = np.zeros_like(m)
    c, s = math.cos(ang), math.sin(ang)
    yy, xx = np.mgrid[0:h, 0:w]
    u = xx * c + yy * s
    b = (np.abs((u % step) - step / 2) < gap / 2).astype(np.float32)
    return m * (1 - b)

def pistachio(S=420):
    """Returns (shell, shell-shade, kernel) masks at S x S: a split shell with the green kernel showing."""
    c = S // 2
    sh = np.zeros((S, S), np.uint8); kn = np.zeros((S, S), np.uint8); sd = np.zeros((S, S), np.uint8)
    ecx, ecy, rx, ry = c, int(S * 0.58), int(S * 0.30), int(S * 0.38)
    cv2.ellipse(sh, (ecx, ecy), (rx, ry), -12, 0, 360, 255, -1, cv2.LINE_AA)
    v = np.array([[c - S * 0.24, 0], [c + S * 0.20, 0], [c + S * 0.03, S * 0.56]], np.int32)
    cv2.fillPoly(sh, [v], 0, cv2.LINE_AA)
    cv2.ellipse(kn, (int(c - S * 0.01), int(S * 0.34)), (int(S * 0.17), int(S * 0.27)), -10, 0, 360, 255, -1, cv2.LINE_AA)
    gap = cv2.dilate(sh, np.ones((17, 17), np.uint8))
    kn = cv2.bitwise_and(kn, cv2.bitwise_not(gap))
    # shading crescent on the right half of the shell
    cv2.ellipse(sd, (ecx - int(S * 0.07), ecy - int(S * 0.03)), (rx, ry), -12, 0, 360, 255, -1, cv2.LINE_AA)
    sdm = (sh.astype(np.float32) / 255) * (1 - sd.astype(np.float32) / 255)
    shm = sh.astype(np.float32) / 255 - sdm
    knm = kn.astype(np.float32) / 255
    # skin blush on the kernel
    bl = np.zeros((S, S), np.uint8); cv2.ellipse(bl, (int(c - S * 0.07), int(S * 0.16)), (int(S * 0.07), int(S * 0.05)), 20, 0, 360, 255, -1, cv2.LINE_AA)
    blm = (bl.astype(np.float32) / 255) * knm
    return shm, sdm, knm, blm * 0
PSH, PSD, PKN, PBL = pistachio(420)

def flame_masks(S, t, seed=0):
    """Three nested flat flames (outer red, orange, yellow core), sway with time."""
    out = []
    for li, (sc, wf) in enumerate(((1.0, 1.0), (0.74, 0.78), (0.48, 0.55))):
        m = np.zeros((S, S), np.uint8)
        pts_l, pts_r = [], []
        N = 30
        hgt = S * 0.92 * sc * (1 + 0.06 * math.sin(t * 9.1 + li + seed))
        for k in range(N + 1):
            s = k / N
            hw = S * 0.30 * wf * math.sin(math.pi * min(1, s * 1.15) ** 0.6) * (1 - s) ** 0.55 + 1
            sway = S * 0.07 * s ** 2 * math.sin(t * 6.3 + s * 3 + seed) + S * 0.03 * s ** 3 * math.sin(t * 13 + li)
            y = S * 0.98 - hgt * s; x = S / 2 + sway
            pts_l.append((x - hw, y)); pts_r.append((x + hw, y))
        poly = np.array(pts_l + pts_r[::-1], np.float64)
        cv2.fillPoly(m, [np.round(poly * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
        out.append(m.astype(np.float32) / 255)
    return out

def flame(img, cx, cyb, S, t, a=1.0, seed=0, shade=False, glow=True):
    ms = flame_masks(S, t, seed); x0, y0 = int(cx - S / 2), int(cyb - S * 0.98)
    if glow:
        pd = int(S * 0.4); gm = np.pad(ms[0], pd)
        g = cv2.GaussianBlur(gm, (0, 0), S * 0.12); gx, gy = x0 - pd, y0 - pd; S2 = S + 2 * pd
        X0, Y0 = max(0, gx), max(0, gy); X1, Y1 = min(W, gx + S2), min(H, gy + S2)
        if X1 > X0 and Y1 > Y0:
            img[Y0:Y1, X0:X1] += g[Y0 - gy:Y1 - gy, X0 - gx:X1 - gx, None] * np.array((150, 70, 10), np.float32) * a
    for m, col in zip(ms, ((214, 52, 28), (244, 132, 30), (255, 220, 70))):
        spray(img, m, x0, y0, col, a, 1.0, shade, over_=0.12)

def droplet(S=200):
    m = np.zeros((S, S), np.uint8); c = S // 2
    cv2.circle(m, (c, int(S * 0.64)), int(S * 0.30), 255, -1, cv2.LINE_AA)
    cv2.fillPoly(m, [np.array([[c, int(S * 0.04)], [int(c - S * 0.27), int(S * 0.56)], [int(c + S * 0.27), int(S * 0.56)]], np.int32)], 255, cv2.LINE_AA)
    cv2.ellipse(m, (int(c - S * 0.1), int(S * 0.66)), (int(S * 0.06), int(S * 0.12)), 20, 0, 360, 0, -1, cv2.LINE_AA)
    return m.astype(np.float32) / 255
DROP = droplet(200)

def cross(S=220, th=34):
    m = np.zeros((S, S), np.uint8)
    cv2.line(m, (20, 20), (S - 20, S - 20), 255, th, cv2.LINE_AA); cv2.line(m, (S - 20, 20), (20, S - 20), 255, th, cv2.LINE_AA)
    return bridges(m.astype(np.float32) / 255, 0.0, 10, S)
XM = cross()

def match_icon(S=300):
    m = np.zeros((S, S), np.uint8)
    cv2.line(m, (int(S * 0.25), int(S * 0.85)), (int(S * 0.62), int(S * 0.32)), 255, 22, cv2.LINE_AA)
    cv2.ellipse(m, (int(S * 0.68), int(S * 0.24)), (30, 40), 35, 0, 360, 255, -1, cv2.LINE_AA)
    return bridges(m.astype(np.float32) / 255, 1.0, 9, 70)
def spark_icon(S=300):
    m = np.zeros((S, S), np.uint8); c = S // 2
    pts = []
    for k in range(16):
        r = S * (0.46 if k % 2 == 0 else 0.16); a = k * math.pi / 8
        pts.append((c + r * math.cos(a), c + r * math.sin(a)))
    cv2.fillPoly(m, [np.round(np.array(pts) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    return m.astype(np.float32) / 255
MATCH = match_icon(); SPARK = spark_icon()

def nut(img, cx, cy, a=1.0):
    x0, y0 = cx - 210, cy - 210
    spray(img, PSH, x0, y0, SHELL, a, 1.0, True, 0.15)
    spray(img, PSD, x0, y0, (196, 170, 120), a, 1.0, True, 0.0)
    spray(img, PKN, x0, y0, PIST, a, 1.0, True, 0.15)
    spray(img, PBL, x0, y0, (150, 70, 90), a, 1.0, True, 0.0)

# ---------------- props ----------------
def blit(img, rgb, al, cx, cy, s=1.0, ang=0.0, a=1.0, shadow=0.5, sh_off=(14, 18)):
    h, w = al.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, s)
    M[0, 2] += cx - w / 2; M[1, 2] += cy - h / 2
    A = cv2.warpAffine(al, M, (W, H), flags=cv2.INTER_LINEAR)
    ys, xs = np.where(A > 0.01)
    if len(ys) == 0: return
    y0, y1, x0, x1 = max(0, ys.min() - 40), min(H, ys.max() + 60), max(0, xs.min() - 40), min(W, xs.max() + 60)
    if shadow:
        sh = cv2.GaussianBlur(A[y0:y1, x0:x1], (0, 0), 10)
        sh = np.roll(np.roll(sh, sh_off[1], 0), sh_off[0], 1)
        img[y0:y1, x0:x1] *= (1 - shadow * a * sh)[..., None]
    C = cv2.warpAffine(rgb, M, (W, H), flags=cv2.INTER_LINEAR)
    aa = A[y0:y1, x0:x1, None] * a
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - aa) + C[y0:y1, x0:x1] * aa

def brushed(h, w, seed, col=(196, 198, 200)):
    r = np.random.default_rng(seed)
    n = cv2.resize(r.normal(0, 1, (h, max(2, w // 40))).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    g = np.linspace(1.08, 0.88, h, dtype=np.float32)[:, None]
    return np.array(col, np.float32) * (g + 0.035 * n)[..., None]

def rivet(rgb, x, y, r=13):
    cv2.circle(rgb, (x + 2, y + 3), r, (90, 90, 92), -1, cv2.LINE_AA)
    cv2.circle(rgb, (x, y), r, (176, 178, 180), -1, cv2.LINE_AA)
    cv2.circle(rgb, (x - 4, y - 4), r // 3, (238, 238, 240), -1, cv2.LINE_AA)

def make_plate():
    w, h = 820, 470
    rgb = brushed(h, w, 3)
    al = np.zeros((h, w), np.uint8); cv2.rectangle(al, (0, 0), (w - 1, h - 1), 255, -1)
    cv2.rectangle(rgb, (14, 14), (w - 15, h - 15), (60, 62, 66), 3, cv2.LINE_AA)
    for x, y in ((40, 40), (w - 40, 40), (40, h - 40), (w - 40, h - 40)): rivet(rgb, x, y)
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    d.text((w // 2, 74), "CARGO DATA", font=F(OS, 46, "Bold"), fill=(34, 34, 38), anchor="mm")
    d.line((60, 110, w - 60, 110), fill=(34, 34, 38), width=3)
    rows = [("CARGO", "PISTACHIO NUTS"), ("PACKING", "JUTE BAGS"), ("FAT CONTENT", "45 – 55 %")]
    for k, (a_, b_) in enumerate(rows):
        y = 170 + k * 92
        d.text((70, y), a_, font=F(OS, 40, "Medium"), fill=(70, 72, 78), anchor="lm")
        d.text((w - 70, y), b_, font=F(OS, 50, "Bold"), fill=(200, 40, 30) if k == 2 else (26, 26, 30), anchor="rm")
        if k < 2: d.line((60, y + 46, w - 60, y + 46), fill=(140, 142, 146), width=2)
    return np.asarray(im).astype(np.float32), al.astype(np.float32) / 255
PLATE = make_plate()

def make_sack(seed):
    w, h = 300, 220; r = np.random.default_rng(seed)
    al = np.zeros((h, w), np.uint8)
    cv2.ellipse(al, (w // 2, h // 2), (w // 2 - 8, h // 2 - 10), 0, 0, 360, 255, -1, cv2.LINE_AA)
    cv2.rectangle(al, (22, 30), (w - 22, h - 30), 255, -1)
    al = cv2.GaussianBlur(al, (0, 0), 2)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    weave = 0.9 + 0.06 * np.sin(xx * 1.1) * np.sin(yy * 1.1) + 0.04 * r.normal(0, 1, (h, w))
    dome = 1.15 - 0.55 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h * 0.42) / (h / 2)) ** 2)
    rgb = np.array((150, 116, 72), np.float32) * (weave * np.clip(dome, 0.45, 1.15))[..., None]
    m = tmask("PISTACHIO", 40, ST, 240); mh, mw = m.shape
    y0, x0 = h // 2 - mh // 2, w // 2 - mw // 2
    rgb[y0:y0 + mh, x0:x0 + mw] = rgb[y0:y0 + mh, x0:x0 + mw] * (1 - 0.8 * m[..., None]) + np.array((40, 30, 22), np.float32) * 0.8 * m[..., None]
    return rgb, al.astype(np.float32) / 255
SACKS = [make_sack(s) for s in range(3)]

def make_interior():
    img = np.zeros((H, W, 3), np.float32)
    yy = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    xx = np.linspace(-1, 1, W, dtype=np.float32)[None, :]
    lum = np.clip(1.0 - 0.7 * xx ** 2 - 0.4 * (yy - 0.5) ** 2, 0.15, 1)
    img[:] = np.array((52, 46, 40), np.float32) * lum[..., None]
    # vertical ribs of the back wall
    rib = (0.85 + 0.15 * np.cos(np.arange(W) * 2 * math.pi / 70)).astype(np.float32)
    img *= rib[None, :, None]
    # plank floor below y 1260
    fl = np.arange(H) >= 1260
    planks = (0.8 + 0.2 * (np.arange(W) % 120 > 4)).astype(np.float32)
    img[fl] = np.array((86, 62, 40), np.float32) * planks[None, :, None] * (0.9 + 0.1 * fbm(int(fl.sum()), W, 2, 3, 10)[..., None])
    return img

def make_gauge(R=300):
    S = 2 * R + 40; c = S // 2
    rgb = np.zeros((S, S, 3), np.float32); al = np.zeros((S, S), np.uint8)
    cv2.circle(al, (c, c), R + 10, 255, -1, cv2.LINE_AA)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    ang = np.arctan2(yy - c, xx - c)
    bez = 0.75 + 0.35 * np.cos(ang + 2.3)
    rgb[:] = np.array((180, 182, 186), np.float32) * bez[..., None]
    face = np.zeros((S, S), np.uint8); cv2.circle(face, (c, c), R - 26, 255, -1, cv2.LINE_AA)
    fm = face.astype(np.float32)[..., None] / 255
    rgb = rgb * (1 - fm) + np.array((240, 236, 226), np.float32) * fm
    # zones from -225deg to 45deg (sweep 270)
    for a0, a1, col in ((135, 255, (90, 170, 70)), (255, 330, (240, 190, 40)), (330, 405, (210, 50, 30))):
        cv2.ellipse(rgb, (c, c), (R - 70, R - 70), 0, a0, a1, col, 34, cv2.LINE_AA)
    for k in range(28):
        a = math.radians(135 + 270 * k / 27); r0 = R - 110 if k % 3 == 0 else R - 96
        cv2.line(rgb, (int(c + r0 * math.cos(a)), int(c + r0 * math.sin(a))), (int(c + (R - 88) * math.cos(a)), int(c + (R - 88) * math.sin(a))), (30, 30, 34), 6 if k % 3 == 0 else 3, cv2.LINE_AA)
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    for lab, a in (("COOL", 160), ("WARM", 270), ("HOT", 380)):
        aa = math.radians(a); d.text((c + (R - 170) * math.cos(aa), c + (R - 170) * math.sin(aa)), lab, font=F(OS, 44, "Bold"), fill=(30, 30, 34), anchor="mm")
    d.text((c, c + R * 0.52), "CARGO TEMP", font=F(OS, 36, "Medium"), fill=(90, 90, 96), anchor="mm")
    rgb = np.asarray(im).astype(np.float32)
    for k in range(4):
        a = math.radians(45 + 90 * k); rivet(rgb, int(c + (R - 6) * math.cos(a)), int(c + (R - 6) * math.sin(a)), 10)
    return rgb, al.astype(np.float32) / 255
GAUGE = make_gauge()

def make_placard(S=560):
    s2 = S; c = s2 // 2
    al = np.zeros((s2, s2), np.uint8)
    d0 = c - 6
    dia = np.array([[c, c - d0], [c + d0, c], [c, c + d0], [c - d0, c]], np.int32)
    cv2.fillPoly(al, [dia], 255, cv2.LINE_AA)
    rgb = np.zeros((s2, s2, 3), np.float32)
    rgb[:] = (246, 244, 238); rgb[c:] = (206, 40, 34)
    d1 = d0 - 26
    cv2.polylines(rgb, [np.array([[c, c - d1], [c + d1, c], [c, c + d1], [c - d1, c]], np.int32)], True, (20, 20, 22), 6, cv2.LINE_AA)
    pts = [(0.20, 0.97), (0.10, 0.78), (0.14, 0.56), (0.25, 0.36), (0.30, 0.56), (0.37, 0.38), (0.42, 0.18),
           (0.52, 0.0), (0.57, 0.24), (0.63, 0.44), (0.71, 0.28), (0.80, 0.10), (0.85, 0.40), (0.91, 0.64),
           (0.86, 0.84), (0.78, 0.97)]
    fm8 = np.zeros((220, 220), np.uint8)
    cv2.fillPoly(fm8, [np.round(np.array(pts) * 220 * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    fm = (cv2.GaussianBlur(fm8.astype(np.float32), (0, 0), 5) > 140).astype(np.float32)
    fm = cv2.GaussianBlur(fm, (0, 0), 0.8)
    x0, y0 = c - 110, c - 230
    rgb[y0:y0 + 220, x0:x0 + 220] = rgb[y0:y0 + 220, x0:x0 + 220] * (1 - fm[..., None]) + np.array((20, 20, 22), np.float32) * fm[..., None]
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)); dd = ImageDraw.Draw(im)
    dd.text((c, c + 70), "SELF-", font=F(OS, 58, "Bold"), fill=(250, 248, 240), anchor="mm")
    dd.text((c, c + 135), "HEATING", font=F(OS, 58, "Bold"), fill=(250, 248, 240), anchor="mm")
    rgb = np.asarray(im).astype(np.float32)
    # slight print wear
    rgb *= (0.98 + 0.02 * fbm(s2, s2, 5, 3, 6))[..., None]
    return rgb, al.astype(np.float32) / 255
PLAC = make_placard()

def make_switch():
    w, h = 860, 380
    rgb = brushed(h, w, 9, (150, 152, 156)); al = np.ones((h, w), np.float32)
    al[:8] = al[-8:] = 0.0; al[:, :8] = al[:, -8:] = 0.0
    cv2.rectangle(rgb, (24, 24), (w - 25, h - 25), (60, 62, 66), 4, cv2.LINE_AA)
    for x, y in ((50, 50), (w - 50, 50), (50, h - 50), (w - 50, h - 50)): rivet(rgb, x, y)
    cv2.ellipse(rgb, (w // 2, h - 70), (300, 300), 0, 200, 340, (40, 40, 44), 22, cv2.LINE_AA)
    return rgb, al
SWITCH = make_switch()

# ---------------- scenes ----------------
def wt(ln, k):
    i = min(ln["_w0"] + k, ln["_w1"] - 1); return words[i][1] - ln["_s"]

def sc_hook(img, ln, lt, dur, t):
    img[:] = bg("rust")
    stext(img, "PISTACHIOS", 540, 250, 150, WHITE)
    stext(img, "CAN SET THEMSELVES", 540, 420, 100, WHITE)
    stext(img, "ON FIRE", 540, 640, 230, YEL)
    cx, cy = 540, 1170
    nut(img, cx, cy + 60, 1.0)
    flame(img, cx - 6, cy - 120, 400, t + 0.4, 1.0, 1)

def sc_tease(img, ln, lt, dur, t):
    img[:] = bg("teal")
    for k, (ic, x, lab) in enumerate(((MATCH, 290, "NO MATCH"), (SPARK, 790, "NO SPARK"))):
        t0 = wt(ln, 2 * k) - 0.05
        if lt < t0: continue
        p = seq(lt, t0, 0.22)
        spray(img, ic, x - 150, 260, WHITE, 1.0, p)
        stext(img, lab, x, 640, 84, WHITE, reveal=p)
        if lt > wt(ln, 2 * k + 1):
            q = seq(lt, wt(ln, 2 * k + 1), 0.15)
            spray(img, XM, x - 110, 300, RED, 1.0, q)
    t2 = wt(ln, 4) - 0.1
    if lt > t2:
        p = seq(lt, t2, 0.4)
        stext(img, "WHAT STARTS IT?", 540, 900, 120, YEL, reveal=p)
        if lt > t2 + 0.5:
            s = 1 + 0.06 * math.sin((lt - t2) * 8)
            stext(img, "?", 540, 1210, int(330 * s), YEL)

def sc_plate(img, ln, lt, dur, t):
    img[:] = bg("mustard")
    s = 1.0 + 0.25 * (1 - eout(seq(lt, 0.0, 0.3)))
    blit(img, PLATE[0], PLATE[1], 540, 470, s, -1.5 * (1 - seq(lt, 0, 0.3)), 1.0, 0.55)
    t1 = wt(ln, 4) - 0.1
    p = seq(lt, t1, 0.35)
    if p > 0:
        stext(img, "ABOUT", 540, 800, 70, BLK, reveal=p)
        stext(img, "HALF FAT", 540, 930, 190, BLK, reveal=p)
    if lt > t1 + 0.3:
        y0, x0, wbar = 1140, 120, 840
        paint(img, BLK, lambda m: cv2.rectangle(m, (x0, y0), (x0 + wbar, y0 + 120), 255, 8, cv2.LINE_AA))
        f = 0.55 * eout(seq(lt, t1 + 0.3, 1.2))
        paint(img, (34, 34, 36), lambda m: cv2.rectangle(m, (x0 + 16, y0 + 16), (x0 + 16 + int((wbar - 32) * f), y0 + 104), 255, -1, cv2.LINE_AA))
        for k in range(0, 101, 25):
            xx = x0 + int(wbar * k / 100)
            stext(img, f"{k}%", xx, y0 + 190, 48, BLK, maxw=200)
        band = seq(lt, t1 + 1.4, 0.3)
        if band > 0:
            a0, a1 = x0 + int(wbar * 0.45), x0 + int(wbar * 0.55)
            paint(img, RED, lambda m: cv2.rectangle(m, (a0, y0 - 30), (a1, y0 + 150), 255, 8, cv2.LINE_AA), a=band)

INTER = None
def sc_hold(img, ln, lt, dur, t):
    global INTER
    if INTER is None: INTER = make_interior()
    img[:] = INTER
    img[RAIL0:] = bg("blue")[RAIL0:]
    # door frame edges (open doors)
    img[:, :70] *= 0.35; img[:, W - 70:] *= 0.35; img[:90] *= 0.4
    k = 0
    for row in range(3):
        for col in range(3):
            cx = 230 + col * 310 + (row % 2) * 10; cy = 1350 - row * 175
            br = 1 + 0.035 * math.sin(lt * 3.2 + k * 1.3)
            rgb, al = SACKS[k % 3]
            blit(img, rgb, al, cx, cy, br, 0, 1.0, 0.6, (6, 16))
            k += 1
    # breath puffs
    for j in range(7):
        ph = (lt * 0.5 + j / 7) % 1
        x = 160 + j * 125 + 20 * math.sin(lt + j); y = 930 - 260 * ph
        a = math.sin(math.pi * ph) * 0.22
        paint(img, (210, 205, 195), lambda m: cv2.circle(m, (int(x), int(y)), int(20 + 40 * ph), 255, -1, cv2.LINE_AA), a=a, blur=12)
    p1 = seq(lt, 0.0, 0.35)
    stext(img, "BY THE TON", 540, 220, 130, WHITE, reveal=p1, shade=False)
    t2 = wt(ln, 6) - 0.1
    if lt > t2: stext(img, "STILL ALIVE", 540, 420, 150, YEL, reveal=seq(lt, t2, 0.35), shade=False)
    t3 = wt(ln, 10) - 0.1
    if lt > t3: stext(img, "AND BREATHING", 540, 590, 96, WHITE, reveal=seq(lt, t3, 0.35), shade=False)

def sc_gauge(img, ln, lt, dur, t):
    base = bg("blue")
    heat = eout(seq(lt, wt(ln, 3), dur - wt(ln, 3)))
    img[:] = base
    img[:RAIL0] = img[:RAIL0] * (1 - 0.35 * heat) + np.array((200, 80, 30), np.float32) * SHADE[:RAIL0, :, None] * 0.35 * heat
    # droplet falls
    t1 = wt(ln, 2) - 0.2
    if lt > t1:
        q = seq(lt, t1, 0.35)
        dy = int(-200 + 340 * eout(q))
        spray(img, DROP, 140 - 100, 230 + dy - 100, (150, 210, 240), 1.0, 1.0)
        stext(img, "JUST A LITTLE", 640, 200, 84, WHITE, reveal=q, maxw=640)
        stext(img, "MOISTURE", 640, 310, 120, (150, 210, 240), reveal=seq(lt, t1 + 0.2, 0.3), maxw=700)
    jitter = 0.015 * math.sin(lt * 31) * heat
    ang = 135 + 270 * (0.08 + 0.86 * heat + jitter)
    rgb, al = GAUGE; R = 300; cx, cy = 540, 860
    blit(img, rgb, al, cx, cy, 1.0, 0, 1.0, 0.6)
    a = math.radians(ang)
    tip = (cx + (R - 80) * math.cos(a), cy + (R - 80) * math.sin(a)); tail = (cx - 50 * math.cos(a), cy - 50 * math.sin(a))
    paint(img, (0, 0, 0), lambda m: cv2.line(m, tuple(P((tail[0] + 6, tail[1] + 8))), tuple(P((tip[0] + 6, tip[1] + 8))), 255, 14, cv2.LINE_AA, 4), a=0.35, blur=4)
    paint(img, (196, 40, 28), lambda m: cv2.line(m, tuple(P(tail)), tuple(P(tip)), 255, 12, cv2.LINE_AA, 4))
    paint(img, (40, 40, 44), lambda m: cv2.circle(m, tuple(P((cx, cy))), 30 * 16, 255, -1, cv2.LINE_AA, 4))
    t4 = wt(ln, 6) - 0.1
    if lt > t4:
        stext(img, "FAT BREAKS DOWN", 540, 1260, 90, WHITE, reveal=seq(lt, t4, 0.3))
    t5 = wt(ln, 11) - 0.1
    if lt > t5:
        stext(img, "CARGO HEATS ITSELF", 540, 1390, 80, YEL, reveal=seq(lt, t5, 0.3))

SMOKE = fbm(H + 800, W, 31, 4, 3)
def sc_placard(img, ln, lt, dur, t):
    img[:] = bg("oxide")
    glow = np.linspace(0, 1, RAIL0, dtype=np.float32)[:, None] ** 2.2
    fl = 0.8 + 0.2 * math.sin(lt * 17) * math.sin(lt * 7.3)
    img[:RAIL0] += (glow * fl)[..., None] * np.array((150, 70, 10), np.float32) * 0.8
    # smoke drifting up
    off = int((lt * 140) % 800)
    sm = np.clip(SMOKE[800 - off:800 - off + RAIL0] * 0.5 + 0.1, 0, 1) * np.linspace(0.7, 0.1, RAIL0, dtype=np.float32)[:, None]
    img[:RAIL0] = img[:RAIL0] * (1 - 0.35 * sm[..., None]) + 30 * 0.35 * sm[..., None]
    # flames along the bottom
    for k in range(6):
        flame(img, 100 + k * 176, RAIL0 - 4, 300 + 60 * (k % 2), lt + k * 0.7, 0.95, k + 10)
    p = seq(lt, 0.0, 0.25)
    s = 1.0 + 0.4 * (1 - eout(p)); ang = 6 * (1 - eout(p))
    blit(img, PLAC[0], PLAC[1], 540, 560, s, ang, 1.0, 0.6, (16, 22))
    t2 = wt(ln, 3) - 0.1
    if lt > t2:
        stext(img, "HOT ENOUGH", 540, 990, 130, YEL, reveal=seq(lt, t2, 0.3))
        stext(img, "TO IGNITE", 540, 1130, 150, YEL, reveal=seq(lt, t2 + 0.25, 0.3))
    t3 = wt(ln, 10) - 0.1
    if lt > t3:
        stext(img, "SHIPPED AS A FIRE RISK", 540, 1290, 76, WHITE, reveal=seq(lt, t3, 0.35))
    # embers
    r = np.random.default_rng(3)
    for j in range(40):
        ph = (lt * r.uniform(0.25, 0.5) + r.random()) % 1
        x = r.uniform(60, W - 60) + 40 * math.sin(lt * 2 + j); y = RAIL0 - 40 - ph * 1100
        paint(img, (255, 190, 80), lambda m: cv2.circle(m, (int(x), int(y)), int(r.uniform(3, 7)), 255, -1, cv2.LINE_AA), a=(1 - ph) * 0.9)

def sc_end(img, ln, lt, dur, t):
    img[:] = bg("green")
    ca = ln["scene"].get("click_at", 0.45)
    stext(img, "SOUNDS FAKE?", 540, 250, 130, WHITE, reveal=seq(lt, 0.0, 0.25))
    blit(img, SWITCH[0], SWITCH[1], 540, 820, 1.0, 0, 1.0, 0.55)
    on = eout(seq(lt, ca, 0.22))
    stext(img, "FAKE", 290, 1090, 100, (226, 60, 44), a=1 - 0.65 * on)
    stext(img, "TRUE", 790, 1090, 100, PIST, a=0.35 + 0.65 * on)
    # lever: pivot at plate bottom centre, swings -50deg -> +50deg
    a = math.radians(-90 + (-50 + 100 * on))
    px, py = 540, 820 + 120
    tip = (px + 260 * math.cos(a), py + 260 * math.sin(a))
    paint(img, (0, 0, 0), lambda m: cv2.line(m, tuple(P((px + 10, py + 14))), tuple(P((tip[0] + 10, tip[1] + 14))), 255, 34, cv2.LINE_AA, 4), a=0.4, blur=6)
    paint(img, YEL, lambda m: cv2.line(m, tuple(P((px, py))), tuple(P(tip)), 255, 30, cv2.LINE_AA, 4))
    paint(img, BLK, lambda m: cv2.circle(m, tuple(P(tip)), 40 * 16, 255, -1, cv2.LINE_AA, 4))
    paint(img, (80, 80, 84), lambda m: cv2.circle(m, tuple(P((tip[0] - 10, tip[1] - 10))), 12 * 16, 255, -1, cv2.LINE_AA, 4))
    paint(img, (50, 50, 54), lambda m: cv2.circle(m, tuple(P((px, py))), 44 * 16, 255, -1, cv2.LINE_AA, 4))
    if lt > ca:
        stext(img, "IT'S TRUE.", 540, 450, 150, YEL, reveal=seq(lt, ca + 0.05, 0.3))
        stext(img, "FOLLOW FOR MORE", 540, 1320, 84, WHITE, reveal=seq(lt, ca + 0.35, 0.3))

SCENES = {"hook": sc_hook, "tease": sc_tease, "plate": sc_plate, "hold": sc_hold, "gauge": sc_gauge,
          "placard": sc_placard, "end": sc_end}

# ---------------- narration + music ----------------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32); tt = np.arange(n) / SR
BPM = 112; BEAT = 60 / BPM
D1 = 36.71
drone = (np.sin(2 * np.pi * D1 * tt) + 0.5 * np.sin(2 * np.pi * D1 * 2 * tt + 0.3 * np.sin(2 * np.pi * 0.2 * tt))
         + 0.25 * np.sin(2 * np.pi * D1 * 3.01 * tt)) * 0.10
music += drone.astype(np.float32)
def tick(at, f, g, dec=200):
    x = np.arange(int(0.06 * SR)) / SR
    s = np.sin(2 * np.pi * f * x) * np.exp(-x * dec) + np.random.default_rng(int(at * 977) % 100000).normal(0, 1, len(x)) * np.exp(-x * 400) * 0.6
    place(music, at, s.astype(np.float32), g)
def kick(at, g=0.35):
    x = np.arange(int(0.35 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (45 + 70 * np.exp(-x * 30)) * x) * np.exp(-x * 9)).astype(np.float32), g)
def clang(at, g=0.16, f=170):
    x = np.arange(int(1.2 * SR)) / SR
    s = sum(np.sin(2 * np.pi * f * r * x) * np.exp(-x * d) / (k + 1) for k, (r, d) in enumerate(((1, 3), (2.76, 4), (5.4, 6), (8.93, 9), (13.3, 12))))
    s += np.random.default_rng(int(at * 100)).normal(0, 1, len(x)) * np.exp(-x * 60) * 0.5
    place(music, at, s.astype(np.float32), g)
def hiss(at, dur=0.3, g=0.05):
    x = np.arange(int(dur * SR)) / SR
    nz = np.random.default_rng(int(at * 1000)).normal(0, 1, len(x))
    nz = nz - np.convolve(nz, np.ones(5) / 5, mode="same")
    place(music, at, (nz * np.sin(np.pi * x / dur) ** 0.5).astype(np.float32), g)
b = 0; t0 = 0.0
while t0 < total - 1.0:
    heat = min(1.0, t0 / total)
    kick(t0, 0.22 + 0.12 * heat)
    for s in range(4): tick(t0 + s * BEAT / 4, 3400 + 400 * (s % 2), 0.025 + 0.02 * (s == 2))
    if b % 2 == 1: tick(t0 + BEAT / 2, 900, 0.06, 80)
    b += 1; t0 += BEAT
hook_hit(music, 0.4); clang(0.0, 0.14)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]; typ = ln["scene"]["type"]; dur = ln["_se"] - s0
    if i > 0:
        whoosh(music, s0 - 0.1, 0.12, 0.4); clang(s0 + 0.18, 0.12, 150 + 20 * (i % 3))
    for k in range(ln["_w1"] - ln["_w0"]):
        if k in (0, 3, 6, 10) and typ not in ("hook",): hiss(words[ln["_w0"] + k][1] - 0.05, 0.25, 0.035)
    if typ == "placard":
        r = np.random.default_rng(5)
        for k in range(int(dur * 25)): tick(s0 + r.uniform(0, dur), r.uniform(1500, 4000), 0.03, 300)
        x = np.arange(int(0.5 * SR)) / SR
        place(music, s0, (np.sin(2 * np.pi * (60 + 40 * np.exp(-x * 25)) * x) * np.exp(-x * 7)).astype(np.float32), 0.4)
    if typ == "end":
        c = s0 + ln["scene"].get("click_at", 0.45)
        kick(c, 0.4); tick(c, 1200, 0.2, 60); clang(c + 0.02, 0.1, 220)
        for j, sm in enumerate((0, 4, 7, 12)): place(music, c + 0.12 + j * 0.07, tone(D1 * 8 * 2 ** (sm / 12), 0.9, 3.5), 0.06)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.45)

# ---------------- compositing ----------------
groups = caption_groups(words, 3)
CAP_Y = 1632
_CM = {}
def cmask(w, size):
    k = (w, size)
    if k not in _CM:
        f = F(OS, size, "Bold"); bb = f.getbbox(w); pad = 10
        im = Image.new("L", (bb[2] - bb[0] + 2 * pad, size + 2 * pad), 0)
        ImageDraw.Draw(im).text((pad - bb[0], pad + size * 0.86), w, font=f, fill=255, anchor="ls")
        _CM[k] = (np.asarray(im).astype(np.float32) / 255, F(OS, size, "Bold").getlength(w))
    return _CM[k]
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return img
    ws = [words[i][0].upper() for i in g]; size = 92
    while sum(cmask(w, size)[1] for w in ws) + 26 * (len(ws) - 1) > 960 and size > 50: size -= 4
    wl = [cmask(w, size)[1] for w in ws]
    x = (W - sum(wl) - 26 * (len(ws) - 1)) / 2
    for i, w, ww in zip(g, ws, wl):
        m, _ = cmask(w, size); act = words[i][1] <= t < words[i][2]
        x0, y0 = int(x) - 10, int(CAP_Y - size * 0.55) - 10
        darken(img, x0 + 4, y0 + 5, cv2.GaussianBlur(m, (0, 0), 3), 0.8)
        over(img, x0, y0, YEL if act else (246, 244, 238), m)
        x += ww + 26
    return img

def scene_img(t, i):
    ln = spec["lines"][i]
    lt = max(0.0, t - ln["_s"]) if i else t; dur = ln["_se"] - ln["_s"]
    img = np.zeros((H, W, 3), np.float32)
    SCENES[ln["scene"]["type"]](img, ln, lt, dur, t)
    return img

SLIDE = 0.40; GAP = 36
def slide(old, new, ph):
    p = ease(ph); d = int((W + GAP) * p)
    img = np.empty_like(new); img[:] = (18, 18, 20)
    if d < W: img[:, :W - d] = old[:, d:]
    xs = W + GAP - d
    if xs < W: img[:, max(0, xs):] = new[:, :W - max(0, xs)]
    k = int(70 * math.sin(math.pi * ph)) + 1
    if k > 2: img = cv2.blur(img, (k, 1))
    return img

def frame(t, fi):
    lines = spec["lines"]; ln = active_line(spec, t) or lines[0]; i = lines.index(ln)
    img = scene_img(t, i)
    if i > 0:
        ph = (t - (ln["_s"] - 0.2)) / SLIDE
        if ph < 1:
            img = slide(scene_img(ln["_s"] - 0.2, i - 1), img, max(0.0, ph))
        else:
            st = t - (ln["_s"] - 0.2 + SLIDE)
            if st < 0.3:
                dy = 14 * math.exp(-st * 12) * math.cos(st * 60)
                img = cv2.warpAffine(img, np.float32([[1, 0, 0], [0, 1, dy]]), (W, H), borderMode=cv2.BORDER_REPLICATE)
    if t > total - 0.45:
        a = ease((t - (total - 0.45)) / 0.45)
        img = img * (1 - a) + scene_img(0.0, 0) * a
    img = caption(img, t)
    y = 1846; pw = (W - 120) * t / total
    paint(img, (70, 70, 72), lambda m: cv2.line(m, tuple(P((60, y))), tuple(P((W - 60, y))), 255, 10, cv2.LINE_AA, 4))
    if pw > 1:
        paint(img, YEL, lambda m: cv2.line(m, tuple(P((60, y))), tuple(P((60 + pw, y))), 255, 10, cv2.LINE_AA, 4))
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
