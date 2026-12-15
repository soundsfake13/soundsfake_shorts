"""Day 83 — RHEINBERG PLANKTON style (half your oxygen comes from the ocean).
A drop of seawater under a microscope lit with RHEINBERG illumination (a two-colour filter in the condenser): the
empty field takes the colour of the central stop (deep blue, teal, violet, wine) while everything that bends light
glows in the colour of the outer ring (gold, amber, lime, ice-cyan). The whole frame IS the field:
- every specimen is a procedural intensity sprite: filled body -> edge magnitude of the blurred body gives the bright
  refractive rim, plus fine silica detail (radial striae, areolae rings, honeycomb, transverse striae + raphe,
  chloroplast blobs), a faint body glow and a pre-baked bloom halo; sprites are tinted by the current filter colour
  and added (light, not paint), so one drawing works in every palette;
- specimens: centric diatom disc (Arachnoidiscus-like), pennate boat diatom, triangular Triceratium-like diatom,
  chain diatom, three-horned dinoflagellate, oxygen bubbles (bright rim + specular dot), and Prochlorococcus
  specks (tiny glowing dots);
- hook = a Victorian 'arranged diatom slide' rosette slowly turning while O2 bubbles rise;
- field: bright condenser hot-spot + dark vignette + defocused ghost specimens and drifting motes;
- type: Fraunces (opsz 144, Black, soft) in white and filter-gold with a dark halo; EB Garamond Italic (semibold) for
  slide-label annotations;
- motion language: every cut turns the Rheinberg filter wheel — a clock-sweep wipe from the field centre with a
  glowing edge, and the field changes colour pair;
- ending: a glowing slot with FAKE (red/cyan filter) -> TRUE (blue/gold filter); the knob is a centric diatom that
  rolls across, and the whole field flips filter on the click.
Music: original A-lydian glass-harp arpeggio over a soft drifting pad, bubble blips; whoosh + 'bloop' on each wheel turn.
Usage: python3 engine/styles/day83_rheinberg.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

WHITE = (250, 248, 240); GOLDT = (255, 204, 92); INK = (4, 6, 16)
FR = "Fraunces-VF.ttf"; ITL = "EBGaramond-Italic[wght].ttf"
_F = {}
def F(name, s):
    s = max(4, int(s)); k = (name, s)
    if k not in _F:
        f = ImageFont.truetype(f"{FONTS}/{name}", s)
        if name == FR:
            try: f.set_variation_by_axes([144, 900, 60, 0])
            except Exception: pass
        if name == ITL:
            try: f.set_variation_by_axes([620])
            except Exception: pass
        _F[k] = f
    return _F[k]

# palettes: (field centre, field edge, light colour)
PAL = {
    "blue":   ((22, 64, 138), (3, 10, 34), (255, 196, 92)),
    "teal":   ((10, 86, 98), (2, 18, 26), (255, 174, 80)),
    "violet": ((58, 26, 108), (10, 4, 28), (206, 255, 120)),
    "wine":   ((104, 16, 40), (20, 2, 10), (130, 232, 255)),
}
SCENE_PAL = {"hook": "blue", "tease": "violet", "half": "blue", "sun": "teal", "small": "wine", "payoff": "blue",
             "end": "wine"}

# ---------------- helpers ----------------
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
def addl(img, x0, y0, I, col, a=1.0):
    """additive light: img += I * col * a"""
    h, w = I.shape; X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0 or a <= 0: return
    img[Y0:Y1, X0:X1] += I[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None] * (np.array(col, np.float32) * a)
def paint(img, color, draw, a=1.0, blur=0):
    m = np.zeros((H, W), np.uint8); draw(m)
    x, y, w, h = cv2.boundingRect(m)
    if w == 0: return
    pad = int(blur * 3); x0, y0 = max(0, x - pad), max(0, y - pad); x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    aa = m[y0:y1, x0:x1].astype(np.float32) / 255
    if blur: aa = cv2.GaussianBlur(aa, (0, 0), blur)
    aa = aa[..., None] * a
    reg = img[y0:y1, x0:x1]; reg[:] = reg * (1 - aa) + np.array(color, np.float32) * aa
def glow_line(img, p0, p1, col, a=1.0, th=3):
    m = np.zeros((H, W), np.uint8)
    cv2.line(m, tuple(P(p0)), tuple(P(p1)), 255, th, cv2.LINE_AA, 4)
    x, y, w, h = cv2.boundingRect(m)
    if w == 0: return
    x0, y0, x1, y1 = max(0, x - 18), max(0, y - 18), min(W, x + w + 18), min(H, y + h + 18)
    I = m[y0:y1, x0:x1].astype(np.float32) / 255
    I = I + cv2.GaussianBlur(I, (0, 0), 6) * 0.9
    addl(img, x0, y0, I, col, a)
def seq(lt, t0, d=0.5): return float(np.clip((lt - t0) / d, 0, 1))

# ---------------- specimen sprites (intensity maps) ----------------
SS = 2  # supersample
class Spr:
    def __init__(self, body, detail, rim=1.0, fill=0.13, det=0.75, halo=0.55):
        # body/detail are uint8 masks at SS scale
        b = cv2.resize(body.astype(np.float32) / 255, None, fx=1 / SS, fy=1 / SS, interpolation=cv2.INTER_AREA)
        d = cv2.resize(detail.astype(np.float32) / 255, None, fx=1 / SS, fy=1 / SS, interpolation=cv2.INTER_AREA)
        bb = cv2.GaussianBlur(b, (0, 0), 1.6)
        gx = cv2.Sobel(bb, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(bb, cv2.CV_32F, 0, 1, ksize=3)
        g = np.sqrt(gx * gx + gy * gy); g = g / max(1e-6, g.max())
        I = rim * g + fill * b + det * d * b
        I = I + halo * cv2.GaussianBlur(I, (0, 0), 7) + 0.25 * halo * cv2.GaussianBlur(I, (0, 0), 20)
        self.I = I.astype(np.float32); self.h, self.w = I.shape
    def draw(self, img, cx, cy, col, ang=0.0, sc=1.0, a=1.0):
        if a <= 0.01: return
        if abs(ang) < 1e-3 and abs(sc - 1) < 1e-3:
            addl(img, int(round(cx - self.w / 2)), int(round(cy - self.h / 2)), self.I, col, a); return
        D = int(math.hypot(self.w, self.h) * sc) + 4
        M = cv2.getRotationMatrix2D((self.w / 2, self.h / 2), math.degrees(ang), sc)
        M[0, 2] += D / 2 - self.w / 2; M[1, 2] += D / 2 - self.h / 2
        I = cv2.warpAffine(self.I, M, (D, D), flags=cv2.INTER_LINEAR)
        addl(img, int(round(cx - D / 2)), int(round(cy - D / 2)), I, col, a)

def canvas(w, h): return np.zeros((int(h * SS), int(w * SS)), np.uint8), np.zeros((int(h * SS), int(w * SS)), np.uint8)
def Q(v): return int(round(v * SS * 16))
def QP(pts): return np.round(np.array(pts, np.float64) * SS * 16).astype(np.int32)

def centric(R, seed=0, rays=48):
    S = 2 * R + 40; c = S / 2; body, det = canvas(S, S)
    cv2.circle(body, (Q(c), Q(c)), Q(R), 255, -1, cv2.LINE_AA, 4)
    cv2.circle(det, (Q(c), Q(c)), Q(R * 0.93), 255, max(1, int(R * 0.02 * SS)), cv2.LINE_AA, 4)
    cv2.circle(det, (Q(c), Q(c)), Q(R * 0.26), 255, max(1, int(R * 0.015 * SS)), cv2.LINE_AA, 4)
    for k in range(rays):
        a = 2 * math.pi * k / rays
        r0 = R * (0.26 if k % 2 == 0 else 0.45)
        cv2.line(det, (Q(c + r0 * math.cos(a)), Q(c + r0 * math.sin(a))), (Q(c + R * 0.93 * math.cos(a)), Q(c + R * 0.93 * math.sin(a))),
                 255, max(1, int(R * 0.012 * SS)), cv2.LINE_AA, 4)
    for ring, n in ((0.6, rays), (0.78, rays)):
        for k in range(n):
            a = 2 * math.pi * (k + 0.5) / n
            cv2.circle(det, (Q(c + R * ring * math.cos(a)), Q(c + R * ring * math.sin(a))), Q(max(1.0, R * 0.022)), 255, -1, cv2.LINE_AA, 4)
    for k in range(7):
        a = 2 * math.pi * k / 7
        cv2.circle(det, (Q(c + R * 0.13 * math.cos(a)), Q(c + R * 0.13 * math.sin(a))), Q(max(1.0, R * 0.04)), 255, -1, cv2.LINE_AA, 4)
    return Spr(body, det)

def pennate(L, Wd):
    S = int(L + 40); c = S / 2; body, det = canvas(S, S)
    xs = np.linspace(-L / 2, L / 2, 80)
    hw = Wd / 2 * np.clip(1 - (2 * xs / L) ** 2, 0, 1) ** 0.6
    pts = [(c + x, c - y) for x, y in zip(xs, hw)] + [(c + x, c + y) for x, y in zip(xs[::-1], hw[::-1])]
    cv2.fillPoly(body, [QP(pts)], 255, cv2.LINE_AA, 4)
    n = int(L / 9)
    for k in range(1, n):
        x = -L / 2 + L * k / n; h = Wd / 2 * max(0, 1 - (2 * x / L) ** 2) ** 0.6 * 0.86
        if abs(x) < L * 0.05: continue
        cv2.line(det, (Q(c + x), Q(c - h)), (Q(c + x), Q(c - Wd * 0.07)), 255, max(1, SS), cv2.LINE_AA, 4)
        cv2.line(det, (Q(c + x), Q(c + Wd * 0.07)), (Q(c + x), Q(c + h)), 255, max(1, SS), cv2.LINE_AA, 4)
    cv2.line(det, (Q(c - L * 0.44), Q(c)), (Q(c - L * 0.04), Q(c)), 255, 2 * SS, cv2.LINE_AA, 4)
    cv2.line(det, (Q(c + L * 0.04), Q(c)), (Q(c + L * 0.44), Q(c)), 255, 2 * SS, cv2.LINE_AA, 4)
    for x in (-L * 0.45, 0, L * 0.45):
        cv2.circle(det, (Q(c + x), Q(c)), Q(Wd * 0.06), 255, -1, cv2.LINE_AA, 4)
    return Spr(body, det)

def triceratium(R):
    S = int(2 * R + 40); c = S / 2; body, det = canvas(S, S)
    cs = [(c + R * math.cos(-math.pi / 2 + k * 2 * math.pi / 3), c + 0.1 * R + R * math.sin(-math.pi / 2 + k * 2 * math.pi / 3)) for k in range(3)]
    pts = []
    for k in range(3):
        a, b = np.array(cs[k]), np.array(cs[(k + 1) % 3]); m = (a + b) / 2; ctr = np.array((c, c + 0.1 * R))
        for u in np.linspace(0, 1, 24):
            p = a * (1 - u) + b * u; bow = math.sin(math.pi * u) * R * 0.12
            d = (p - ctr); d /= np.linalg.norm(d) + 1e-6
            pts.append(p + d * bow - (a - ctr) / (np.linalg.norm(a - ctr) + 1e-6) * R * 0.12 * (1 - abs(2 * u - 1)) ** 8)
    cv2.fillPoly(body, [QP(pts)], 255, cv2.LINE_AA, 4)
    for k in range(3): cv2.circle(body, (Q(cs[k][0]), Q(cs[k][1])), Q(R * 0.14), 255, -1, cv2.LINE_AA, 4)
    step = R * 0.13
    for iy in range(-12, 13):
        for ix in range(-12, 13):
            x = c + ix * step + (iy % 2) * step / 2; y = c + 0.1 * R + iy * step * 0.866
            cv2.circle(det, (Q(x), Q(y)), Q(step * 0.3), 255, max(1, SS), cv2.LINE_AA, 4)
    return Spr(body, det, det=0.55)

def chain(n, w, h):
    S = int(n * w + 60); c = S / 2; body, det = canvas(S, S)
    x0 = c - n * w / 2
    for k in range(n):
        xa = x0 + k * w + 4; xb = x0 + (k + 1) * w - 4
        cv2.rectangle(body, (Q(xa), Q(c - h / 2)), (Q(xb), Q(c + h / 2)), 255, -1, cv2.LINE_AA, 4)
        for j in range(3):
            cv2.circle(det, (Q(xa + (xb - xa) * (0.25 + 0.25 * j)), Q(c + (j - 1) * h * 0.18)), Q(h * 0.12), 255, -1, cv2.LINE_AA, 4)
        if k < n - 1:
            cv2.line(body, (Q(xb), Q(c - h * 0.15)), (Q(xb + 8), Q(c - h * 0.15)), 255, 2 * SS, cv2.LINE_AA, 4)
            cv2.line(body, (Q(xb), Q(c + h * 0.15)), (Q(xb + 8), Q(c + h * 0.15)), 255, 2 * SS, cv2.LINE_AA, 4)
        for sgn in (-1, 1):
            cv2.line(det, (Q(xa + (xb - xa) * 0.5), Q(c + sgn * h / 2)), (Q(xa + (xb - xa) * 0.5 + sgn * 10), Q(c + sgn * (h / 2 + h * 0.9))), 255, SS, cv2.LINE_AA, 4)
    return Spr(body, det)

def ceratium(s):
    S = int(s * 3.2); c = S / 2; body, det = canvas(S, S)
    cv2.ellipse(body, (Q(c), Q(c)), (Q(s * 0.38), Q(s * 0.46)), 0, 0, 360, 255, -1, cv2.LINE_AA, 4)
    for (dx, dy, th) in ((0, -1.45, 0.11), (-0.55, 1.2, 0.08), (0.42, 1.05, 0.08)):
        p0 = np.array((c, c)); p1 = p0 + np.array((dx, dy)) * s
        for u in np.linspace(0, 1, 18):
            p = p0 * (1 - u) + p1 * u + np.array((math.sin(u * 2.5) * dx * s * 0.08, 0))
            cv2.circle(body, (Q(p[0]), Q(p[1])), Q(max(1.2, s * th * (1 - 0.8 * u))), 255, -1, cv2.LINE_AA, 4)
    cv2.ellipse(det, (Q(c), Q(c + s * 0.05)), (Q(s * 0.38), Q(s * 0.08)), 0, 0, 360, 255, SS, cv2.LINE_AA, 4)
    r = np.random.default_rng(3)
    for _ in range(14):
        cv2.circle(det, (Q(c + r.uniform(-0.25, 0.25) * s), Q(c + r.uniform(-0.3, 0.3) * s)), Q(s * 0.05), 255, -1, cv2.LINE_AA, 4)
    return Spr(body, det)

def bubble(r):
    S = int(2 * r + 40); c = S / 2; body, det = canvas(S, S)
    cv2.circle(body, (Q(c), Q(c)), Q(r), 255, -1, cv2.LINE_AA, 4)
    cv2.circle(det, (Q(c - r * 0.38), Q(c - r * 0.38)), Q(max(1.2, r * 0.16)), 255, -1, cv2.LINE_AA, 4)
    return Spr(body, det, rim=1.35, fill=0.05, det=1.2, halo=0.4)

def speck(r):
    S = int(2 * r + 24); c = S / 2; body, det = canvas(S, S)
    cv2.ellipse(body, (Q(c), Q(c)), (Q(r * 1.15), Q(r)), 20, 0, 360, 255, -1, cv2.LINE_AA, 4)
    return Spr(body, body, rim=0.6, fill=0.9, det=0.0, halo=0.9)

CEN_BIG = centric(150, rays=56); CEN_MED = centric(70, rays=40); CEN_SM = centric(38, rays=28)
PEN = pennate(190, 44); PEN_SM = pennate(120, 30); PEN_BIG = pennate(620, 130)
TRI = triceratium(70); CHAIN = chain(5, 46, 40); CERA = ceratium(70)
BUB = {r: bubble(r) for r in (7, 11, 16, 24)}
BUB_BIG = bubble(88)
SPK = speck(4.5); SPK_BIG = speck(14)
KNOB = centric(56, rays=32)

# ---------------- field ----------------
def make_field(name, seed=1):
    c0, c1, _ = PAL[name]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.hypot((xx - 540) / 900, (yy - 900) / 1150)
    t = np.clip(d, 0, 1) ** 1.6
    img = np.array(c0, np.float32) * (1 - t[..., None]) + np.array(c1, np.float32) * t[..., None]
    img *= (1 + 0.22 * np.exp(-((xx - 540) ** 2 + (yy - 860) ** 2) / (2 * 360 ** 2)))[..., None]
    r = np.random.default_rng(seed)
    ghost = np.zeros((H // 4, W // 4), np.float32)
    for _ in range(14):
        cx, cy, rr = r.uniform(0, W / 4), r.uniform(0, H / 4), r.uniform(8, 40)
        cv2.circle(ghost, (int(cx), int(cy)), int(rr), 1.0, max(1, int(rr * 0.12)), cv2.LINE_AA)
    ghost = cv2.GaussianBlur(ghost, (0, 0), 3.5)
    ghost = cv2.resize(ghost, (W, H), interpolation=cv2.INTER_CUBIC)
    img += ghost[..., None] * np.array(PAL[name][2], np.float32) * 0.28
    n = r.normal(0, 1, (H // 2, W // 2)).astype(np.float32)
    n = cv2.resize(cv2.GaussianBlur(n, (0, 0), 1.0), (W, H))
    img *= (1 + 0.025 * n[..., None])
    return img.astype(np.float32)
FIELD = {k: make_field(k, i + 1) for i, k in enumerate(PAL)}

R0 = np.random.default_rng(7)
MOTES = [(R0.uniform(0, W), R0.uniform(0, H), R0.uniform(0.2, 1.0), R0.uniform(0, 6.28)) for _ in range(46)]
def motes(img, t, col, a=0.55):
    for (x, y, s, ph) in MOTES:
        X = (x + 14 * math.sin(t * 0.7 * s + ph) + t * 9 * s) % W
        Y = (y - t * 22 * s + 6 * math.cos(t * 1.3 + ph)) % H
        SPK.draw(img, X, Y, col, a=a * s)

def bubbles_rise(img, t, col, x0, x1, ybot, ytop, n=10, seed=0, a=1.0, speed=1.0):
    r = np.random.default_rng(seed)
    for k in range(n):
        x = r.uniform(x0, x1); per = r.uniform(2.2, 3.6) / speed; ph = r.uniform(0, 1); rr = [7, 11, 16, 24][r.integers(0, 4)]
        u = ((t / per) + ph) % 1.0
        y = ybot - (ybot - ytop) * u
        X = x + 10 * math.sin(u * 9 + k)
        fa = min(1.0, u / 0.12) * min(1.0, (1 - u) / 0.15)
        BUB[rr].draw(img, X, y, col, a=a * fa)

# ---------------- type ----------------
_TL = {}
def text_layer(s, size, font):
    f = F(font, size); w = int(f.getlength(s) + 60); h = int(size * 1.55 + 40)
    m = Image.new("L", (w, h), 0); ImageDraw.Draw(m).text((w / 2, h / 2), s, font=f, fill=255, anchor="mm")
    return np.asarray(m).astype(np.float32) / 255
def put(img, s, cx, cy, size, col=WHITE, font=FR, a=1.0, maxw=980, halo=0.8, glow=None):
    f = F(font, size)
    while f.getlength(s) > maxw and size > 30: size -= 2; f = F(font, size)
    key = (s, size, font)
    if key not in _TL:
        m = text_layer(s, size, font)
        sh = cv2.GaussianBlur(cv2.dilate(m, np.ones((5, 5), np.uint8)), (0, 0), max(4, size * 0.09))
        gl = cv2.GaussianBlur(m, (0, 0), max(3, size * 0.07))
        _TL[key] = (m, np.clip(sh * 1.6, 0, 1), gl)
    m, sh, gl = _TL[key]; h, w = m.shape
    x0, y0 = int(cx - w / 2), int(cy - h / 2)
    darken(img, x0, y0 + int(size * 0.04), sh, halo * a)
    if glow is not None: addl(img, x0, y0, gl, glow, 0.5 * a)
    over(img, x0, y0, col, m * a)
    return size

# ---------------- scenes ----------------
def L(name): return PAL[name][2]

def rosette(img, t, col, cx=540, cy=1090, sc=0.76, a=1.0, ang0=0.0):
    ang = ang0 + 0.10 * t
    def pos(r, th): return cx + sc * r * math.cos(th + ang), cy + sc * r * math.sin(th + ang)
    for k in range(16):
        th = 2 * math.pi * (k + 0.5) / 16
        x, y = pos(450, th)
        if k % 2 == 0: CEN_SM.draw(img, x, y, col, ang=-ang * 2, sc=sc, a=a * 0.9)
        else: TRI.draw(img, x, y, col, ang=-math.degrees(0) - (th + ang) - math.pi / 2, sc=sc * 0.5, a=a * 0.85)
    for k in range(8):
        th = 2 * math.pi * k / 8
        x, y = pos(285, th); PEN.draw(img, x, y, col, ang=-(th + ang), sc=sc, a=a)
    CEN_BIG.draw(img, cx, cy, col, ang=ang * 0.6, sc=sc, a=a)

def sc_hook(img, ln, lt, dur, t, pal):
    col = L(pal)
    motes(img, t, col)
    rosette(img, t, col)
    bubbles_rise(img, t, (235, 245, 255), 250, 830, 1180, 560, n=12, seed=2, a=0.85)
    sc = ln["scene"]; ys = [170, 318, 466, 624]; gold = set(sc.get("gold", []))
    for i, (s, y) in enumerate(zip(sc["lines"], ys)):
        g = i in gold
        put(img, s, 540, y, sc.get("size", 124) + (22 if g else 0), GOLDT if g else WHITE, glow=col if g else None)

def sc_tease(img, ln, lt, dur, t, pal):
    col = L(pal)
    z = 1.0 + 2.2 * ease(lt / max(0.5, dur))
    motes(img, t, col, 0.4)
    rosette(img, t, col, cx=540, cy=1090 + 140 * (z - 1), sc=0.76 * z, a=max(0.0, 1 - 0.55 * (z - 1)))
    r = np.random.default_rng(11)
    for k in range(60):
        x, y = r.uniform(120, 960), r.uniform(700, 1450)
        SPK.draw(img, x + 8 * math.sin(t * 2 + k), y + 6 * math.cos(t * 1.7 + k), col, a=seq(lt, 0.4 + k * 0.012, 0.3) * 1.2)
    put(img, "Wait till you see", 540, 330, 104)
    u = back(seq(lt, 0.15, 0.4))
    put(img, "the smallest", 540, 480, int(128 * (0.6 + 0.4 * u)), GOLDT, glow=col)
    put(img, "helper.", 540, 625, 104, a=seq(lt, 0.3, 0.3))

HALF_PTS = []
_r = np.random.default_rng(5)
for _it in range(20000):
    if len(HALF_PTS) >= 16: break
    x, y = _r.uniform(-300, 0), _r.uniform(-300, 300)
    if math.hypot(x, y) < 270 and x < -50 and all(math.hypot(x - q[0], y - q[1]) > 78 for q in HALF_PTS): HALF_PTS.append((x, y, _r.integers(0, 4), _r.uniform(0, 6.28)))
def sc_half(img, ln, lt, dur, t, pal):
    col = L(pal); cx, cy, R = 540, 1010, 330
    motes(img, t, col, 0.4)
    u = ease(seq(lt, 0.3, 1.4))
    # dish ring
    m = np.zeros((H, W), np.uint8)
    cv2.circle(m, tuple(P((cx, cy))), R * 16, 255, 5, cv2.LINE_AA, 4)
    x0, y0 = cx - R - 40, cy - R - 40
    I = m[y0:y0 + 2 * R + 80, x0:x0 + 2 * R + 80].astype(np.float32) / 255
    addl(img, x0, y0, I + 0.8 * cv2.GaussianBlur(I, (0, 0), 8), col, 0.9)
    # filled half (left), sweeping from the top counter-clockwise
    fm = np.zeros((H, W), np.uint8)
    cv2.ellipse(fm, tuple(P((cx, cy))), (R * 16 - 80, R * 16 - 80), -90, 0, -180 * u, 255, -1, cv2.LINE_AA, 4)
    I = fm[y0:y0 + 2 * R + 80, x0:x0 + 2 * R + 80].astype(np.float32) / 255
    addl(img, x0, y0, I, col, 0.13)
    glow_line(img, (cx, cy - R), (cx, cy + R), col, 0.9, 3)
    for (x, y, kind, ph) in HALF_PTS:
        th = math.atan2(-(x), -y)  # angle from top, counter-clockwise positive to the left
        th = math.degrees(math.atan2(-x, -y)) % 360
        if th > 180 * u + 1: continue
        X, Y = cx + x + 6 * math.sin(t * 1.3 + ph), cy + y + 6 * math.cos(t * 1.1 + ph)
        spr = [CEN_SM, PEN_SM, CERA, TRI][kind]
        spr.draw(img, X, Y, col, ang=ph + 0.3 * t, sc=[0.75, 0.5, 0.42, 0.36][kind], a=0.95)
    # dashed right half label
    put(img, "plankton", cx - R / 2, cy + R + 64, 64, col, ITL, a=seq(lt, 0.8, 0.3), halo=0.6)
    put(img, "everything else", cx + R / 2, cy + R + 64, 52, (200, 210, 230), ITL, a=seq(lt, 1.1, 0.3), halo=0.6)
    put(img, "About HALF", 540, 300, 140, GOLDT, glow=col)
    put(img, "of Earth's oxygen", 540, 470, 96)

def sc_sun(img, ln, lt, dur, t, pal):
    col = L(pal)
    # light shafts
    yy = np.arange(H, dtype=np.float32)[:, None]; xx = np.arange(W, dtype=np.float32)[None, :]
    s = xx + 0.32 * yy
    sh = (0.5 + 0.5 * np.sin(s / 95 + t * 0.8)) ** 6 * 0.6 + (0.5 + 0.5 * np.sin(s / 41 - t * 0.5 + 1)) ** 8 * 0.35
    sh = sh * np.clip(1.15 - yy / 1500, 0, 1) * seq(lt, 0.0, 0.6)
    img += sh[..., None] * np.array((255, 236, 180), np.float32) * 0.22
    motes(img, t, col, 0.4)
    items = [(PEN, 300, 860, 0.5), (CHAIN, 760, 820, -0.25), (CEN_MED, 520, 1130, 0.0), (CERA, 820, 1240, 0.35), (PEN_SM, 260, 1300, -0.8), (TRI, 700, 1050, 0.2)]
    for k, (spr, x, y, a0) in enumerate(items):
        X = x + 18 * math.sin(t * 0.6 + k); Y = y + 12 * math.cos(t * 0.8 + k * 2)
        spr.draw(img, X, Y, col, ang=a0 + 0.05 * math.sin(t + k), sc=0.9 if spr is not TRI else 0.7, a=seq(lt, 0.1 * k, 0.3))
        bubbles_rise(img, t, (235, 245, 255), X - 30, X + 30, Y - 30, Y - 330, n=3, seed=20 + k, a=0.9 * seq(lt, 0.4 + 0.1 * k, 0.3), speed=1.4)
    put(img, "Like plants,", 540, 250, 112)
    put(img, "they run on", 540, 390, 112)
    put(img, "sunlight", 540, 540, 140, GOLDT, glow=col)
    put(img, "sunlight + water + CO₂  →  food + O₂", 540, 1440, 60, WHITE, ITL, a=seq(lt, 0.8, 0.4), halo=0.85)

R1 = np.random.default_rng(31)
SPECKS = [(R1.uniform(80, 1000), R1.uniform(640, 1500), R1.uniform(0, 6.28)) for _ in range(150)]
def sc_small(img, ln, lt, dur, t, pal):
    col = L(pal)
    z = 1.0 + 0.08 * lt
    PEN_BIG.draw(img, 120, 1150, col, ang=0.95, sc=z, a=0.8)
    for (x, y, ph) in SPECKS:
        X = x + 9 * math.sin(t * 1.9 + ph) + 5 * math.sin(t * 4.1 + 2 * ph); Y = y + 9 * math.cos(t * 1.6 + ph)
        if X < 330 and Y > 900: continue
        if 280 < X < 1000 and 1170 < Y < 1360: continue
        SPK.draw(img, X, Y, col, a=0.9)
    # callout on one speck
    cx, cy = 700, 980
    SPK_BIG.draw(img, cx, cy, col, a=1.3)
    u = ease(seq(lt, 0.4, 0.4))
    m = np.zeros((H, W), np.uint8); cv2.circle(m, tuple(P((cx, cy))), int(46 * 16), 255, 3, cv2.LINE_AA, 4)
    I = m[cy - 70:cy + 70, cx - 70:cx + 70].astype(np.float32) / 255
    addl(img, cx - 70, cy - 70, I, WHITE, u)
    glow_line(img, (cx + 33, cy + 33), (cx + 33 + 80 * u, cy + 33 + 120 * u), WHITE, 0.8 * u, 2)
    put(img, "Prochlorococcus", 640, 1230, 84, col, ITL, a=seq(lt, 0.7, 0.3), glow=col)
    put(img, "about 0.6 µm wide", 640, 1318, 52, WHITE, ITL, a=seq(lt, 0.9, 0.3))
    # scale bar
    put(img, "a diatom, for scale", 260, 1470, 44, (220, 225, 240), ITL, a=seq(lt, 1.3, 0.3))
    put(img, "Smallest of all:", 540, 290, 104)
    put(img, "a bacterium", 540, 450, 138, GOLDT, glow=col)

def sc_payoff(img, ln, lt, dur, t, pal):
    col = L(pal)
    motes(img, t, col, 0.35)
    xs = [140, 340, 540, 740, 940]; cy = 1060
    for k, x in enumerate(xs):
        y = cy + 14 * math.sin(t * 1.6 + k * 1.1)
        BUB_BIG.draw(img, x, y, (230, 240, 255), a=0.75 * seq(lt, 0.05 * k, 0.25))
        if k == 2:
            g = ease(seq(lt, 0.5, 0.8))
            r = np.random.default_rng(4)
            for j in range(34):
                rr = 62 * math.sqrt(r.uniform(0, 1)); th = r.uniform(0, 6.28) + 0.5 * t
                SPK.draw(img, x + rr * math.cos(th), y + rr * math.sin(th), col, a=1.4 * g)
            addl(img, x - 120, int(y) - 120, GLOWB, col, 0.6 * g)
    put(img, "one breath", 540, cy + 175, 66, col, ITL, a=seq(lt, 1.0, 0.3), halo=0.7)
    put(img, "in five", 540, cy + 245, 66, col, ITL, a=seq(lt, 1.1, 0.3), halo=0.7)
    put(img, "Up to", 540, 270, 110)
    u = back(seq(lt, 0.2, 0.4))
    put(img, "1 in 5", 540, 440, int(170 * (0.6 + 0.4 * u)), GOLDT, glow=col)
    put(img, "breaths, by some estimates", 540, 610, 60, WHITE, ITL, a=seq(lt, 0.6, 0.3))
_gy, _gx = np.mgrid[-120:120, -120:120].astype(np.float32)
GLOWB = np.exp(-(_gx ** 2 + _gy ** 2) / (2 * 60 ** 2)).astype(np.float32)

def sc_end(img, ln, lt, dur, t, pal):
    click = ln["scene"].get("click_at", 0.45); u = ease(seq(lt, click, 0.35)); on = lt >= click + 0.15
    if on:
        f = ease(seq(lt, click + 0.15, 0.25))
        img[:] = FIELD["wine"] * (1 - f) + FIELD["blue"] * f
    col = L("blue") if on else L("wine")
    motes(img, t, col, 0.35)
    img *= 0.85
    cx, cy = 540, 1000; x0, x1 = cx - 300, cx + 300
    m = np.zeros((H, W), np.uint8)
    cv2.rectangle(m, tuple(P((x0, cy - 58))), tuple(P((x1, cy + 58))), 255, -1, cv2.LINE_AA, 4)
    m = cv2.GaussianBlur(m, (0, 0), 2)
    slot = m[cy - 100:cy + 100, x0 - 60:x1 + 60].astype(np.float32) / 255
    k = np.ones((3, 3), np.uint8)
    rim = np.clip(slot - cv2.erode(slot, k, iterations=3), 0, 1)
    darken(img, x0 - 60, cy - 100, slot, 0.55)
    addl(img, x0 - 60, cy - 100, rim + 0.7 * cv2.GaussianBlur(rim, (0, 0), 7), col, 1.0)
    kx = x0 + 60 + (x1 - x0 - 120) * u
    KNOB.draw(img, kx, cy, col, ang=-u * 5.5, a=1.2)
    put(img, "FAKE", cx - 190, cy - 150, 96, (255, 120, 120) if not on else (150, 150, 170), a=1.0 if not on else 0.45)
    put(img, "TRUE", cx + 190, cy - 150, 96, GOLDT if on else (150, 150, 170), a=1.0 if on else 0.45, glow=col if on else None)
    put(img, "Sounds fake?", 540, 380, 124)
    put(img, "It's true.", 540, 560, int(140 * (0.7 + 0.3 * back(seq(lt, click + 0.15, 0.3)))), GOLDT, a=seq(lt, click + 0.1, 0.15), glow=col)
    put(img, "Follow for more", 540, 1260, 80, a=seq(lt, click + 0.5, 0.3))

SCENES = {"hook": sc_hook, "tease": sc_tease, "half": sc_half, "sun": sc_sun, "small": sc_small, "payoff": sc_payoff,
          "end": sc_end}

# ---------------- narration + music ----------------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32); tt = np.arange(n) / SR
A3 = 220.0
def nt(semi): return A3 * 2 ** (semi / 12)
_GC = {}
def glass(semi, dur=1.8):
    if semi not in _GC:
        x = np.arange(int(dur * SR)) / SR; f = nt(semi)
        s = (np.sin(2 * np.pi * f * x) * np.exp(-x * 2.2) + 0.35 * np.sin(2 * np.pi * f * 2.0 * x) * np.exp(-x * 4)
             + 0.12 * np.sin(2 * np.pi * f * 3.01 * x) * np.exp(-x * 7))
        s *= np.clip(x / 0.012, 0, 1)
        _GC[semi] = s.astype(np.float32)
    return _GC[semi]
# pad: A lydian (A C# D# E G#)
for semi, g in ((-12, 0.05), (-5, 0.035), (4, 0.025), (11, 0.018)):
    music += g * np.sin(2 * np.pi * nt(semi) * tt + 0.6 * np.sin(2 * np.pi * 0.11 * tt + semi)) * (0.75 + 0.25 * np.sin(2 * np.pi * 0.07 * tt + semi))
BEAT = 60 / 84
ARP = [0, 7, 11, 16, 18, 16, 11, 7, 4, 11, 14, 18, 23, 18, 14, 11]
k = 0
while k * BEAT / 2 < total:
    place(music, k * BEAT / 2, glass(ARP[k % 16] + (12 if (k // 16) % 2 else 0) * 0), 0.07 if k % 4 else 0.1)
    if k % 8 == 0: place(music, k * BEAT / 2, glass(ARP[(k // 8) % 4 * 4] - 12, 3.0), 0.08)
    k += 1
def blip(at, f0=420, f1=1300, g=0.06):
    x = np.arange(int(0.09 * SR)) / SR
    f = f0 + (f1 - f0) * (x / 0.09) ** 0.6
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * x / 0.09) ** 2
    place(music, at, s.astype(np.float32), g)
rb = np.random.default_rng(9); bt = 0.3
while bt < total - 1:
    blip(bt, rb.uniform(300, 600), rb.uniform(900, 1700), rb.uniform(0.025, 0.05)); bt += rb.uniform(0.5, 1.4)
hook_hit(music, 0.32)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]
    if i > 0:
        whoosh(music, s0 - 0.08, 0.11, 0.4); blip(s0 - 0.12, 260, 760, 0.12)
    if ln["scene"]["type"] == "end":
        c = s0 + ln["scene"].get("click_at", 0.45)
        blip(c, 500, 1800, 0.16)
        for j, sm in enumerate((12, 16, 19, 24)): place(music, c + 0.12 + j * 0.08, glass(sm), 0.16)
write_audio(voice, music, work + "_audio.wav", music_gain=0.5, duck=0.45)

# ---------------- compositing ----------------
groups = caption_groups(words, 3)
CAP_Y = 1622
_cm = np.zeros((220, 1040), np.uint8)
cv2.rectangle(_cm, (60 * 16 // 16, 40), (980, 180), 255, -1, cv2.LINE_AA)
CAPM = cv2.GaussianBlur(_cm.astype(np.float32) / 255, (0, 0), 14)
def caption(img, t, col):
    darken(img, 20, CAP_Y - 110, CAPM, 0.72)
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return img
    ws = [words[i][0] for i in g]; size = 78
    while sum(F(FR, size).getlength(w) for w in ws) + 24 * (len(ws) - 1) > 900 and size > 46: size -= 4
    f = F(FR, size); wl = [f.getlength(w) for w in ws]
    x = (W - sum(wl) - 24 * (len(ws) - 1)) / 2
    for i, w, ww in zip(g, ws, wl):
        act = words[i][1] <= t < words[i][2]
        put(img, w, x + ww / 2, CAP_Y - 4, size, GOLDT if act else WHITE, halo=0.6, maxw=2000)
        if act: glow_line(img, (x, CAP_Y + size * 0.48), (x + ww, CAP_Y + size * 0.48), col, 0.9, 4)
        x += ww + 24
    return img

def scene_img(t, i):
    ln = spec["lines"][i]
    lt = max(0.0, t - ln["_s"]) if i else t; dur = ln["_se"] - ln["_s"]
    pal = SCENE_PAL[ln["scene"]["type"]]
    img = FIELD[pal].copy()
    SCENES[ln["scene"]["type"]](img, ln, lt, dur, t, pal)
    return img

WHEEL = 0.36
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
ANG = (np.arctan2(_xx - 540, -(_yy - 960)) % (2 * np.pi)) / (2 * np.pi)  # 0 at top, clockwise
def frame(t, fi):
    lines = spec["lines"]; ln = active_line(spec, t) or lines[0]; i = lines.index(ln)
    img = scene_img(t, i)
    pal = SCENE_PAL[ln["scene"]["type"]]
    if i > 0:
        ph = (t - (ln["_s"] - 0.12)) / WHEEL
        if ph < 1:
            old = scene_img(ln["_s"] - 0.12, i - 1)
            e = ease(ph)
            m = np.clip((e - ANG) * 60, 0, 1)[..., None]
            img = old * (1 - m) + img * m
            edge = np.exp(-((ANG - e) * 2 * np.pi * np.hypot(_xx - 540, _yy - 960) / 14) ** 2) * (ANG < e + 0.02)
            img += edge[..., None] * np.array(L(pal), np.float32) * 0.7
    if t > total - 0.45:
        a = ease((t - (total - 0.45)) / 0.45)
        img = img * (1 - a) + scene_img(0.0, 0) * a
    col = L("blue") if ln["scene"]["type"] == "end" and t - ln["_s"] > ln["scene"].get("click_at", 0.45) else L(pal)
    img = caption(img, t, col)
    y = 1850; pw = (W - 120) * t / total
    paint(img, (8, 10, 24), lambda m: cv2.line(m, tuple(P((60, y))), tuple(P((W - 60, y))), 255, 8, cv2.LINE_AA, 4), 0.8)
    if pw > 1:
        paint(img, GOLDT, lambda m: cv2.line(m, tuple(P((60, y))), tuple(P((60 + pw, y))), 255, 8, cv2.LINE_AA, 4))
        BUB[11].draw(img, 60 + pw, y, (255, 255, 255), a=1.0)
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=22); print(f"done {total:.1f}s")
