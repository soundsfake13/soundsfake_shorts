"""Day 78 — ANATOMY-CHART style (giraffes have 7 neck bones, like you).
A vintage pull-down school wall chart of comparative anatomy, hanging on a slate classroom wall:
- linen-backed chart paper (aged cream, fibre mottling, foxing, browned edges, fold creases of the linen panels)
  between a varnished top roller with a hanging cord and a bottom weight rod;
- everything is printed like an old lithograph: flat spot colours (umber key line, vermilion, ochre, slate blue,
  rust giraffe patches on cream) multiplied into the paper with a slight colour mis-registration, outlines derived
  from the shapes as an umber key plate;
- anatomy: side-view vertebrae (body, neural spine, condyles) drawn as cut-away 'windows' inside a giraffe
  silhouette (Voronoi patch coat) and inside a generic human profile bust; numbered vermilion callouts with leader lines;
  a boxwood ruler with mm ticks; a ring of seven vertebrae around a giant Roman 'VII';
- type: Oswald Bold condensed caps headlines, Old Standard labels, IM Fell italic Latin;
- cuts: the next chart unrolls from the top roller over the old one (roller with cast shadow, ratchet clicks);
- caption strip: printed umber legend band with ivory type, active word ochre + underline;
- ending: a printed FAKE -> TRUE slide switch with a vertebra-shaped knob; TRUE floods vermilion; dissolves into the hook.
Music: original F-major music-box waltz (bell tones) with pizzicato bass; ratchet + whoosh on cuts.
Usage: python3 engine/styles/day78_anatomychart.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

INK = np.array((52, 36, 26), np.float32)
VERM = (204, 72, 50); OCHRE = (222, 168, 74); SLATE = (150, 176, 190); RUST = (178, 96, 50)
CREAM = (240, 218, 166); BONE = (252, 242, 218); BONESH = (232, 206, 160); WIN = (247, 234, 204)
IVORY = (242, 232, 208)

_F = {}
def F(name, s):
    s = max(4, int(s)); k = (name, s)
    if k not in _F:
        f = ImageFont.truetype(f"{FONTS}/{name}", int(s))
        if name.startswith("Oswald"): f.set_variation_by_name("Bold")
        _F[k] = f
    return _F[k]
OSW = "Oswald-VF.ttf"; OLD = "OldStandard-Bold.ttf"; OLDR = "OldStandard-Regular.ttf"; FELL = "IMFeENit28P.ttf"

# ---------- static wall + chart paper ----------
def fbm(h, w, seed, oct_=5, base=4):
    r = np.random.default_rng(seed); acc = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    for o in range(oct_):
        gh = max(2, int(base * 2 ** o)); gw = max(2, int(base * 2 ** o * w / h))
        acc += amp * cv2.resize(r.normal(0, 1, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp; amp *= 0.55
    return acc / tot

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
PX0, PX1, PY0, PY1 = 40, 1040, 104, 1772      # paper
FX0, FX1, FY0, FY1 = 66, 1014, 132, 1748      # printed frame (plates are clipped to this)
CAP_Y0, CAP_Y1 = 1566, 1700

def make_paper():
    img = np.zeros((H, W, 3), np.float32)
    # slate classroom wall
    n = fbm(H, W, 11, 6, 3)
    img[:] = np.array((50, 58, 60), np.float32)
    img *= (1 + 0.08 * n)[..., None]
    img += np.random.default_rng(12).normal(0, 2.5, (H, W, 1)).astype(np.float32)
    # chart shadow on the wall
    sh = np.zeros((H, W), np.float32); sh[PY0 + 14:PY1 + 30, PX0 + 16:PX1 + 18] = 1
    sh = cv2.GaussianBlur(sh, (0, 0), 16)
    img *= (1 - 0.45 * sh)[..., None]
    # paper
    pw, ph = PX1 - PX0, PY1 - PY0
    pn = fbm(ph, pw, 3, 6, 4); fib = fbm(ph, pw, 4, 3, 40)
    pap = np.ones((ph, pw, 3), np.float32) * np.array((238, 227, 199), np.float32)
    pap *= (1 + 0.035 * pn + 0.015 * fib)[..., None]
    # linen panels: fold creases + slightly different tone per panel
    r = np.random.default_rng(7)
    xs = [0, 250, 500, 750, pw]; ys = [0, 278, 556, 834, 1112, 1390, ph]
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            pap[ys[j]:ys[j + 1], xs[i]:xs[i + 1]] *= 1 + r.uniform(-0.018, 0.018)
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    for x in xs[1:-1]:
        d = xx - x; pap *= (1 - 0.10 * np.exp(-(d / 1.6) ** 2) + 0.04 * np.exp(-((d - 4) / 3) ** 2))[..., None]
    for y in ys[1:-1]:
        d = yy - y; pap *= (1 - 0.10 * np.exp(-(d / 1.6) ** 2) + 0.04 * np.exp(-((d - 4) / 3) ** 2))[..., None]
    # foxing
    for _ in range(26):
        cx, cy, rr = r.uniform(0, pw), r.uniform(0, ph), r.uniform(4, 22)
        m = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rr * rr))
        pap -= (m * r.uniform(8, 20))[..., None] * np.array((0.6, 1.0, 1.6))
    # browned edges
    e = np.minimum(np.minimum(xx, pw - xx), np.minimum(yy, ph - yy))
    pap *= (1 - 0.22 * np.exp(-e / 26) - 0.07 * np.clip(fbm(ph, pw, 9, 4, 6) * np.exp(-e / 90), 0, 1))[..., None] \
        * np.array((1.0, 0.97, 0.9))
    img[PY0:PY1, PX0:PX1] = pap
    # rollers
    def rod(y0, y1, x0, x1, base):
        t = np.linspace(0, 1, y1 - y0)[:, None]
        shade = 0.55 + 0.75 * np.sin(np.pi * t) ** 0.7 - 0.35 * t
        g = np.ones((y1 - y0, x1 - x0, 3), np.float32) * np.array(base, np.float32) * shade[..., None]
        g *= (1 + 0.06 * fbm(y1 - y0, x1 - x0, y0, 3, 2))[..., None]
        img[y0:y1, x0:x1] = g
    rod(80, 114, 22, 1058, (128, 80, 44))
    rod(1764, 1800, 26, 1054, (128, 80, 44))
    for x in (22, 1046):  # brass end caps
        img[80:114, x:x + 12] = np.array((196, 160, 84), np.float32) * (0.7 + 0.5 * np.sin(np.linspace(0, np.pi, 34)))[:, None, None]
    for x in (26, 1042):
        img[1764:1800, x:x + 12] = np.array((196, 160, 84), np.float32) * (0.7 + 0.5 * np.sin(np.linspace(0, np.pi, 36)))[:, None, None]
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(im)
    # cord + hook
    d.line([(80, 92), (540, 24), (1000, 92)], fill=(196, 178, 140), width=4)
    d.ellipse((530, 12, 550, 32), outline=(150, 150, 150), width=5)
    # printed frame + running head (umber)
    ink = Image.new("L", (W, H), 0); di = ImageDraw.Draw(ink)
    di.rectangle((FX0 - 12, FY0 - 12, FX1 + 12, FY1 + 12), outline=255, width=5)
    di.rectangle((FX0 - 2, FY0 - 2, FX1 + 2, FY1 + 2), outline=255, width=2)
    di.text((FX0 + 18, FY0 + 14), "TAB. LXXVIII.", font=F(OLD, 30), fill=255)
    s = "ANATOMIA COMPARATA"; f = F(OLDR, 30)
    tracked(di, s, FX1 - 18 - track_w(s, f, 4), FY0 + 14, f, 4, 255)
    di.line((FX0 + 18, FY0 + 58, FX1 - 18, FY0 + 58), fill=255, width=2)
    a = np.asarray(ink).astype(np.float32)[..., None] / 255 * 0.9
    out = np.asarray(im).astype(np.float32)
    return out * (1 - a) + INK * a

def track_w(s, f, tr): return sum(f.getlength(c) for c in s) + tr * (len(s) - 1)
def tracked(d, s, x, y, f, tr, fill):
    for c in s:
        d.text((x, y), c, font=f, fill=fill); x += f.getlength(c) + tr

GR = (0.86 + 0.14 * np.clip(fbm(H, W, 21, 2, 200) * 0.5 + 0.5, 0, 1)).astype(np.float32)

# ---------- giraffe coat (Voronoi patches in giraffe-local units) ----------
GU = 12  # px per unit in the local patch texture
GX0, GY1 = -40, 115   # local origin of texture: u=(x-GX0)*GU, v=(GY1-y)*GU
def make_coat():
    w, h = 100 * GU, 125 * GU
    r = np.random.default_rng(5); src = np.full((h, w), 255, np.uint8)
    sp = 5.2 * GU
    pts = []
    for j in range(int(h / sp) + 2):
        for i in range(int(w / sp) + 2):
            x = int((i + r.uniform(0.15, 0.85) + 0.5 * (j % 2)) * sp); y = int((j + r.uniform(0.15, 0.85)) * sp * 0.92)
            if 0 <= x < w and 0 <= y < h: src[y, x] = 0; pts.append((x, y))
    _, lab = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    e = np.zeros((h, w), np.uint8)
    e[:, 1:] |= (lab[:, 1:] != lab[:, :-1]).astype(np.uint8); e[1:, :] |= (lab[1:, :] != lab[:-1, :]).astype(np.uint8)
    e = cv2.dilate(e, np.ones((int(GU * 0.9), int(GU * 0.9)), np.uint8))
    e = cv2.GaussianBlur(e.astype(np.float32), (0, 0), 1.6) > 0.5
    tone = r.uniform(0.88, 1.08, lab.max() + 1).astype(np.float32)
    col = np.array(RUST, np.float32)[None, None] * tone[lab][..., None]
    col = np.where(e[..., None], np.array(CREAM, np.float32), col)
    return np.clip(col, 0, 255).astype(np.uint8)
COAT = make_coat()

# ---------- plate (one frame's printing) ----------
class Plate:
    def __init__(self):
        self.fill = Image.new("RGB", (W, H), (255, 255, 255)); self.fd = ImageDraw.Draw(self.fill)
        self.ink = Image.new("L", (W, H), 0); self.idr = ImageDraw.Draw(self.ink)
    def shape(self, drawfn, color, ow=5, pattern=None):
        m = Image.new("L", (W, H), 0); drawfn(ImageDraw.Draw(m))
        self.fill.paste(pattern if pattern is not None else color, mask=m)
        if ow:
            a = np.asarray(m)
            g = cv2.morphologyEx(a, cv2.MORPH_GRADIENT, np.ones((ow, ow), np.uint8))
            self.ink.paste(255, mask=Image.fromarray(g))
        return m
    def text(self, s, cx, y, font, size, layer="ink", color=255, track=0, maxw=900, anchor="c"):
        while track_w(s, F(font, size), track) > maxw and size > 30: size -= 2
        f = F(font, size); tw = track_w(s, f, track)
        x = cx - tw / 2 if anchor == "c" else cx
        d = self.idr if layer == "ink" else self.fd
        if track: tracked(d, s, x, y, f, track, color)
        else: d.text((x, y), s, font=f, fill=color)
        return size

def comp(P):
    img = PAPER.copy()
    sl = (slice(FY0, CAP_Y0 - 12), slice(FX0, FX1))
    fa = np.asarray(P.fill).astype(np.float32) / 255
    fa = np.roll(fa, (2, 3), (0, 1))     # mis-registration of the colour plate
    eff = 1 - (1 - fa[sl]) * GR[sl][..., None]
    reg = img[sl] * eff
    ia = np.asarray(P.ink).astype(np.float32)[sl] / 255
    ia = cv2.GaussianBlur(ia, (0, 0), 0.6)[..., None] * (0.82 + 0.18 * GR[sl][..., None])
    img[sl] = reg * (1 - ia) + INK * ia
    return img

# ---------- drawing pieces ----------
def vert_parts(c, ang, L, T):
    """Side-view vertebra polygons in screen space. ang = axis direction (radians, screen), dorsal = left of axis."""
    dx, dy = math.cos(ang), math.sin(ang); ox, oy = dy, -dx  # dorsal
    def P_(u, w): return (c[0] + u * dx + w * ox, c[1] + u * dy + w * oy)
    body = []
    rr = T * 0.38
    for k in range(10):  # rounded rectangle body
        a = -math.pi / 2 + k * math.pi / 2 / 9; body.append(P_(L / 2 - rr + rr * math.cos(a), -T / 2 + rr + rr * (math.sin(a) + 1) - rr))
    body = [P_(L / 2 - rr, -T / 2), P_(L / 2, -T / 2 + rr), P_(L / 2, T / 2 - rr), P_(L / 2 - rr, T / 2),
            P_(-L / 2 + rr, T / 2), P_(-L / 2, T / 2 - rr), P_(-L / 2, -T / 2 + rr), P_(-L / 2 + rr, -T / 2)]
    spine = [P_(-L * 0.30, T * 0.40), P_(L * 0.22, T * 0.40), P_(L * 0.06, T * 1.12), P_(-L * 0.10, T * 1.18)]
    trans = [P_(L * 0.05, -T * 0.3), P_(L * 0.32, -T * 0.3), P_(L * 0.24, -T * 0.82), P_(L * 0.10, -T * 0.78)]
    cond = (P_(L / 2 + T * 0.1, T * 0.05), T * 0.26)
    return body, spine, trans, cond, P_

def vertebrae(P, specs, ow=5):
    """specs: list of (center, ang, L, T). Draw as one bone plate with outline + shading + details."""
    def dr(d):
        for c, a, L, T in specs:
            b, s, tr, (cc, cr), _ = vert_parts(c, a, L, T)
            d.polygon(s, fill=255); d.polygon(tr, fill=255); d.polygon(b, fill=255)
            d.ellipse((cc[0] - cr, cc[1] - cr, cc[0] + cr, cc[1] + cr), fill=255)
    P.shape(dr, BONE, ow)
    for c, a, L, T in specs:
        _, _, _, _, P_ = vert_parts(c, a, L, T)
        # ventral shading band + body groove
        P.fd.polygon([P_(-L / 2 + T * 0.3, -T * 0.5), P_(L / 2 - T * 0.3, -T * 0.5), P_(L / 2 - T * 0.3, -T * 0.18), P_(-L / 2 + T * 0.3, -T * 0.18)], fill=BONESH)
        P.idr.line([P_(-L / 2 + T * 0.35, T * 0.15), P_(L / 2 - T * 0.35, T * 0.15)], fill=255, width=2)
        P.idr.line([P_(-L * 0.3, T * 0.4), P_(L * 0.22, T * 0.4)], fill=255, width=2)

def callout(P, x, y, n, k, r=27, label=None):
    if k <= 0: return
    rr = r * back(min(1, k / 0.6))
    P.fd.ellipse((x - rr, y - rr, x + rr, y + rr), fill=VERM)
    P.idr.ellipse((x - rr - 3, y - rr - 3, x + rr + 3, y + rr + 3), outline=255, width=3)
    if k > 0.25:
        s = str(n); f = F(OLD, int(rr * 1.25))
        P.fd.text((x - f.getlength(s) / 2, y - rr * 0.82), s, font=f, fill=(255, 255, 255))
    if label and k > 0.4:
        P.idr.text((x + r + 14, y - 22), label, font=F(OLD, 38), fill=255)

def leader(P, a, b, k=1):
    if k <= 0: return
    bx, by = a[0] + (b[0] - a[0]) * min(1, k), a[1] + (b[1] - a[1]) * min(1, k)
    P.idr.line([a, (bx, by)], fill=255, width=3)
    P.idr.ellipse((a[0] - 6, a[1] - 6, a[0] + 6, a[1] + 6), fill=255)

# giraffe in local units (x right, y up; ground y=0), facing right
G_BODY = [(-24, 50), (-21, 58), (-8, 60), (8, 64), (17, 62), (22, 54), (19, 43), (5, 40.5), (-13, 40.5), (-22, 43)]
G_HEAD = [(31, 94), (32.5, 99), (37.5, 101.2), (44, 98.5), (48.6, 95.6), (48.4, 93.6), (44, 92.6), (38, 92.2), (34.5, 90.5)]
G_N0, G_N1 = (15.5, 59.5), (34.2, 94.5)
G_LEGS = [(-19, 43), (-13.5, 42), (12.5, 43), (17.5, 44)]
def gpt(ox, oy, s, p): return (ox + p[0] * s, oy - p[1] * s)
def neck_geom():
    dx, dy = G_N1[0] - G_N0[0], G_N1[1] - G_N0[1]; L = math.hypot(dx, dy); d = (dx / L, dy / L)
    fr = (d[1], -d[0]); return d, fr, L
def giraffe(P, ox, oy, s, window=True, nums=0.0, show_vert=True, cr=27, coff=10.5):
    d, fr, L = neck_geom()
    def G(p): return gpt(ox, oy, s, p)
    def dr(dd):
        dd.polygon([G(p) for p in G_BODY], fill=255)
        for i, (lx, ly) in enumerate(G_LEGS):
            w0, w1 = 2.3, 1.25
            dd.polygon([G((lx - w0, ly)), G((lx + w0, ly)), G((lx + w1 + 0.3 * (i % 2), 0.8)), G((lx - w1 + 0.3 * (i % 2), 0.8))], fill=255)
            kx, ky = G((lx + 0.15, 22)); kr = 1.9 * s
            dd.ellipse((kx - kr, ky - kr, kx + kr, ky + kr), fill=255)
        n0a = (G_N0[0] - fr[0] * 6.5, G_N0[1] - fr[1] * 6.5 + 1); n0b = (G_N0[0] + fr[0] * 6.0 + 1, G_N0[1] + fr[1] * 6.0 - 4)
        n1a = (G_N1[0] - fr[0] * 2.8, G_N1[1] - fr[1] * 2.8); n1b = (G_N1[0] + fr[0] * 2.8, G_N1[1] + fr[1] * 2.8)
        dd.polygon([G(n0a), G(n1a), G(n1b), G(n0b)], fill=255)
        dd.polygon([G(p) for p in G_HEAD], fill=255)
        dd.polygon([G((31.6, 98.4)), G((27.6, 100.6)), G((28.4, 101.6)), G((32.6, 99.8))], fill=255)  # ear
        for oxx in (0, 1.4):  # ossicones
            dd.line([G((33.4 + oxx, 100.4)), G((32.6 + oxx, 104.2))], fill=255, width=max(2, int(1.0 * s)))
            kx, ky = G((32.6 + oxx, 104.4)); kr = 0.85 * s; dd.ellipse((kx - kr, ky - kr, kx + kr, ky + kr), fill=255)
        dd.line([G((-23.5, 52)), G((-27, 34))], fill=255, width=max(2, int(0.6 * s)))
    M = np.array([[s / GU, 0, ox + GX0 * s], [0, s / GU, oy - GY1 * s]], np.float32)
    coat = cv2.warpAffine(COAT, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=CREAM)
    P.shape(dr, None, 5, pattern=Image.fromarray(coat))
    # hooves, tail tuft, eye, mane
    for i, (lx, ly) in enumerate(G_LEGS):
        x0, y0 = G((lx - 1.5 + 0.3 * (i % 2), 2.4)); x1, y1 = G((lx + 1.5 + 0.3 * (i % 2), 0.4))
        P.fd.rectangle((x0, y0, x1, y1), fill=(92, 62, 40))
    tx, ty = G((-27, 33)); P.fd.ellipse((tx - 0.9 * s, ty - 2.2 * s, tx + 0.9 * s, ty + 1.5 * s), fill=(70, 46, 30))
    ex, ey = G((38.6, 97.2)); P.idr.ellipse((ex - 0.55 * s, ey - 0.55 * s, ex + 0.55 * s, ey + 0.55 * s), fill=255)
    P.idr.line([G((G_N0[0] - fr[0] * 6.2, G_N0[1] - fr[1] * 6.2 + 1.5)), G((G_N1[0] - fr[0] * 2.6, G_N1[1] - fr[1] * 2.6 + 0.5))], fill=255, width=max(3, int(0.45 * s)))
    if not show_vert: return []
    cents = []
    for i in range(7):
        u = (i + 0.5) / 7
        cents.append((G_N0[0] + d[0] * (2.0 + u * (L - 3.2)), G_N0[1] + d[1] * (2.0 + u * (L - 3.2))))
    seg = (L - 3.2) / 7
    if window:
        def wd(dd):
            a0 = (G_N0[0] + d[0] * 1.0, G_N0[1] + d[1] * 1.0); a1 = (G_N1[0] - d[0] * 0.6, G_N1[1] - d[1] * 0.6)
            w0, w1 = 4.0, 2.0
            dd.polygon([G((a0[0] - fr[0] * w0, a0[1] - fr[1] * w0)), G((a1[0] - fr[0] * w1, a1[1] - fr[1] * w1)),
                        G((a1[0] + fr[0] * w1, a1[1] + fr[1] * w1)), G((a0[0] + fr[0] * w0, a0[1] + fr[1] * w0))], fill=255)
        P.shape(wd, WIN, 3)
    ang = math.atan2(-d[1], d[0])
    specs = []
    for i, c in enumerate(cents):
        T = (2.7 - 1.0 * i / 6) * s
        specs.append((G(c), ang, seg * 0.8 * s, T))
    vertebrae(P, specs, 4)
    out = []
    for i, c in enumerate(cents):
        k = nums * 7 - i
        a = G(c); off = coff + i * 0.4
        b = G((c[0] + fr[0] * off, c[1] + fr[1] * off))
        if k > 0:
            leader(P, a, b, min(1, k * 2.5))
            callout(P, b[0], b[1], i + 1, k - 0.25, cr)
        out.append((a, b))
    return out

# generic human, full figure (small)
def human_small(P, ox, oy, s):
    def H_(p): return (ox + p[0] * s, oy - p[1] * s)
    def dr(d):
        hx, hy = H_((0, 92)); d.ellipse((hx - 6.5 * s, hy - 7.5 * s, hx + 6.5 * s, hy + 7.5 * s), fill=255)
        d.polygon([H_((-2.8, 86)), H_((2.8, 86)), H_((3, 79)), H_((-3, 79))], fill=255)
        d.polygon([H_((-11, 80)), H_((11, 80)), H_((12.5, 76)), H_((9.5, 50)), H_((-9.5, 50)), H_((-12.5, 76))], fill=255)
        for sg in (-1, 1):
            d.polygon([H_((sg * 11, 80)), H_((sg * 14.5, 76)), H_((sg * 16, 46)), H_((sg * 12.5, 46)), H_((sg * 11.5, 70))], fill=255)
            d.polygon([H_((sg * 0.6, 52)), H_((sg * 9.5, 52)), H_((sg * 8, 1)), H_((sg * 3, 1))], fill=255)
    P.shape(dr, SLATE, 4)

# ---------- scenes ----------
def seq(lt, t0, step, i): return max(0.0, (lt - t0 - step * i) / 0.35)

def sc_hook(P, ln, lt, dur, t, hook_static=False):
    lt = lt + 1.6  # opening frame is already fully printed
    s = 8.4 + 0.25 * min(1, (lt - 1.6) / 3)
    P.text("SAME NECK", 540, 196, OSW, 150)
    P.text("BONES AS YOU", 540, 360, OSW, 150, layer="fill", color=VERM)
    P.text("Vertebrae cervicales  ·  Giraffa  &  Homo", 540, 562, FELL, 40)
    ox, oy = 600, 1508
    P.idr.line((FX0 + 30, oy + 2, FX1 - 30, oy + 2), fill=255, width=3)
    for x in range(FX0 + 40, FX1 - 30, 22): P.idr.line((x, oy + 4, x - 14, oy + 18), fill=255, width=2)
    giraffe(P, ox, oy, s, nums=1.0, cr=17, coff=8.5)
    hs = 3.0 * s / 8.4
    human_small(P, 205, oy, hs)
    hx, hy = 205 + 0 * hs, oy - 82.5 * hs
    leader(P, (hx + 3 * hs, hy), (hx + 70, hy - 120))
    callout(P, hx + 70, hy - 120, 7, 1.0)
    P.text("Fig. 1", 300, oy - 60, FELL, 36)

def sc_tease(P, ln, lt, dur, t):
    z = 15.5 + 1.2 * ease(lt / max(dur, 0.1))
    cx, cy = 540, 1060
    nc = (24.8, 77)
    ox, oy = cx - nc[0] * z, cy + nc[1] * z
    giraffe(P, ox, oy, z, window=True, nums=0.0)
    d, fr, L = neck_geom()
    # dimension bracket along the back of the neck
    k = ease(lt / 0.7)
    off = -9.5
    a = (G_N0[0] + d[0] * 2 + fr[0] * off, G_N0[1] + d[1] * 2 + fr[1] * off)
    b = (a[0] + d[0] * (L - 3) * k, a[1] + d[1] * (L - 3) * k)
    A, B = gpt(ox, oy, z, a), gpt(ox, oy, z, b)
    P.idr.line([A, B], fill=255, width=4)
    for p in (A, B) if k > 0.98 else (A,):
        P.idr.line([(p[0] + fr[0] * 22, p[1] - fr[1] * 22), (p[0] - fr[0] * 22, p[1] + fr[1] * 22)], fill=255, width=4)
    if k > 0.6:
        mx, my = (A[0] + B[0]) / 2 - 70, (A[1] + B[1]) / 2 - 40
        pk = back(min(1, (lt - 0.45) / 0.4)); r = 64 * pk
        P.fd.ellipse((mx - r, my - r, mx + r, my + r), fill=VERM)
        if pk > 0.3: P.fd.text((mx - F(OSW, int(90 * pk)).getlength("?") / 2, my - 66 * pk), "?", font=F(OSW, int(90 * pk)), fill=(255, 255, 255))
    P.fd.rectangle((FX0 + 40, 180, FX1 - 40, 520), fill=(255, 255, 255))
    P.text("HOW BIG", 540, 196, OSW, 150)
    P.text("ARE THEY?", 540, 392, OSW, 96, layer="fill", color=VERM) if lt > 0.25 else None

def sc_human(P, ln, lt, dur, t):
    def dr(d):
        d.ellipse((370, 380, 670, 690), fill=255)
        d.polygon([(600, 420), (660, 470), (676, 530), (706, 585), (680, 600), (686, 628), (676, 652), (668, 690),
                   (620, 720), (560, 715)], fill=255)
        d.polygon([(400, 600), (590, 700), (600, 905), (420, 905)], fill=255)
        d.polygon([(110, 1540), (130, 1150), (160, 1060), (220, 990), (300, 945), (420, 900), (600, 900), (720, 935), (820, 990), (880, 1060), (915, 1150), (950, 1540)], fill=255)
    P.shape(dr, SLATE, 5)
    P.idr.ellipse((636, 520, 652, 536), fill=255)  # eye
    P.idr.arc((380, 560, 450, 640), 100, 250, fill=255, width=3)  # ear hint
    def wd(d): d.polygon([(420, 610), (560, 650), (580, 960), (430, 960)], fill=255)
    P.shape(wd, WIN, 3)
    p0, p1, p2 = (468, 640), (528, 790), (488, 946)
    specs, cs = [], []
    for i in range(7):
        u = (i + 0.5) / 7
        c = ((1 - u) ** 2 * p0[0] + 2 * u * (1 - u) * p1[0] + u * u * p2[0], (1 - u) ** 2 * p0[1] + 2 * u * (1 - u) * p1[1] + u * u * p2[1])
        tg = (2 * (1 - u) * (p1[0] - p0[0]) + 2 * u * (p2[0] - p1[0]), 2 * (1 - u) * (p1[1] - p0[1]) + 2 * u * (p2[1] - p1[1]))
        ang = math.atan2(-tg[1], -tg[0])  # axis pointing up the neck -> dorsal side = back (left)
        specs.append((c, ang, 38, 52)); cs.append(c)
    vertebrae(P, specs, 4)
    n = 0
    for i, c in enumerate(cs):
        k = seq(lt, 0.15, 0.15, i)
        if k > 0:
            n = i + 1
            b = (790, 640 + i * 62)
            leader(P, (c[0] + 18, c[1]), (b[0] - 30, b[1]), min(1, k * 2))
            callout(P, b[0], b[1], i + 1, k, 25, label=f"C{i + 1}")
    P.text(f"YOU: {n}", 540, 186, OSW, 150)
    P.text("Homo sapiens  ·  Fig. 2", 540, 1490, FELL, 40)

def sc_giraffe(P, ln, lt, dur, t):
    z = 14.6 + 0.9 * ease(lt / max(dur, 0.1))
    nc = (25.5, 78)
    ox, oy = 480 - nc[0] * z, 960 + nc[1] * z
    nums = min(1.0, max(0.0, (lt - 0.15) / 1.9))
    giraffe(P, ox, oy, z, nums=nums)
    n = min(7, int(nums * 7 + 0.75)) if nums > 0 else 0
    P.fd.rectangle((FX0 + 40, 176, FX1 - 40, 460), fill=(255, 255, 255))
    P.text("GIRAFFE:", 400, 186, OSW, 150)
    P.text(str(n), 800, 186, OSW, 150, layer="fill", color=VERM)
    P.text("Giraffa camelopardalis  ·  Fig. 3", 540, 400, FELL, 40)

def sc_mammals(P, ln, lt, dur, t):
    P.text("NEARLY ALL", 540, 190, OSW, 132)
    P.text("MAMMALS", 540, 336, OSW, 132, layer="fill", color=VERM)
    cx, cy, R = 540, 1010, 340
    rot = lt * 0.18
    specs = []
    for i in range(7):
        k = seq(lt, 0.1, 0.17, i)
        if k <= 0: continue
        a = rot + i * 2 * math.pi / 7 - math.pi / 2
        c = (cx + R * math.cos(a), cy + R * math.sin(a))
        sc = back(min(1, k))
        specs.append((c, a + math.pi / 2, 150 * sc, 76 * sc))
    if specs: vertebrae(P, specs, 4)
    P.idr.ellipse((cx - R - 90, cy - R - 90, cx + R + 90, cy + R + 90), outline=255, width=3)
    P.idr.ellipse((cx - R - 102, cy - R - 102, cx + R + 102, cy + R + 102), outline=255, width=2)
    k = back(min(1, max(0, (lt - 0.9) / 0.5)))
    if k > 0:
        f = F(OLD, int(250 * k)); s = "VII"
        P.fd.text((cx - f.getlength(s) / 2 + 6, cy - 170 * k + 6), s, font=f, fill=OCHRE)
        P.idr.text((cx - f.getlength(s) / 2, cy - 170 * k), s, font=f, fill=255)
    P.text("Classis Mammalia  ·  vertebrae cervicales", 540, 1478, FELL, 38)

def sc_ruler(P, ln, lt, dur, t):
    pxcm = 30; x0 = 90; y0 = 1080
    k = ease(min(1, max(0, (lt - 0.3) / 1.6)))
    cm = 25 * k
    P.text("ABOUT", 540, 180, OSW, 110)
    P.text(f"{cm:.0f} CM", 540, 300, OSW, 170, layer="fill", color=VERM)
    # ruler
    def rd(d): d.rectangle((x0 - 20, y0, x0 + 30 * pxcm + 20, y0 + 110), fill=255)
    P.shape(rd, (236, 204, 140), 5)
    for mm in range(0, 301):
        x = x0 + mm * pxcm / 10; h = 46 if mm % 10 == 0 else (30 if mm % 5 == 0 else 18)
        P.idr.line((x, y0, x, y0 + h), fill=255, width=3 if mm % 10 == 0 else 2)
        if mm % 50 == 0:
            s = str(mm // 10); f = F(OLD, 34); P.idr.text((x - f.getlength(s) / 2, y0 + 52), s, font=f, fill=255)
    P.idr.text((x0 + 30 * pxcm - 50, y0 + 60), "cm", font=F(FELL, 32), fill=255)
    # giraffe vertebra, 25 cm, slides in
    sl = 1 - eout(min(1, lt / 0.45))
    L = 25 * pxcm; cxv = x0 + L / 2 + sl * 900
    vertebrae(P, [((cxv, 900), 0.0, L, 118)], 5)
    P.text("one giraffe neck bone", cxv, 680, FELL, 44)
    # dimension line growing
    ax, bx, yd = x0, x0 + cm * pxcm, 1050
    if cm > 0.2:
        P.idr.line((ax, yd, bx, yd), fill=255, width=4)
        P.fd.line((ax, yd - 6, bx, yd - 6), fill=VERM, width=6)
        for x in (ax, bx): P.idr.line((x, yd - 18, x, yd + 18), fill=255, width=4)
    # yours
    if lt > 1.2:
        kk = back(min(1, (lt - 1.2) / 0.4))
        vertebrae(P, [((x0 + 45, 1330), 0.0, 60 * kk, 34 * kk)], 3)
        leader(P, (x0 + 80, 1330), (x0 + 200, 1330), min(1, (lt - 1.3) / 0.3))
        if lt > 1.5: P.idr.text((x0 + 214, 1302), "yours", font=F(FELL, 48), fill=255)

def sc_stretch(P, ln, lt, dur, t):
    k = ease(min(1, max(0, (lt - 0.35) / 1.6)))
    P.text("SAME 7,", 540, 186, OSW, 140)
    P.text("STRETCHED", 540, 340, OSW, 140, layer="fill", color=VERM)
    L = 50 + 70 * k; T = 66 - 20 * k; gap = 10 + 6 * k
    tilt = math.radians(90 - 26 * k)  # axis angle from horizontal
    base = (430 - 60 * k, 1470)
    dx, dy = math.cos(tilt), -math.sin(tilt)
    tot = 7 * (L + gap)
    start = (base[0] - dx * 0, base[1])
    # lift column so it stays centred
    shift = (1470 - 560 - tot * math.sin(tilt)) / 2
    specs, cs = [], []
    for i in range(7):
        u = (i + 0.5) * (L + gap)
        c = (start[0] + dx * u, start[1] + dy * u - max(0, shift))
        specs.append((c, math.atan2(dy, dx), L, T)); cs.append(c)
    vertebrae(P, specs, 4)
    for i, c in enumerate(cs):
        b = (c[0] + 150 + 40 * k, c[1] + 10)
        leader(P, (c[0] + 30, c[1]), (b[0] - 28, b[1]))
        callout(P, b[0], b[1], i + 1, 1.0, 24)
    P.text("Fig. 4  —  the same column, elongated", 540, 1486, FELL, 36)

def sc_end(P, ln, lt, dur, t):
    ca = ln["scene"].get("click_at", 0.45)
    P.text("SOUNDS FAKE?", 540, 300, OSW, 130)
    on = ease(min(1, max(0, (lt - ca) / 0.3)))
    x0, x1, y = 350, 730, 860
    def td(d): d.rounded_rectangle((x0, y - 62, x1, y + 62), radius=62, fill=255)
    P.shape(td, (236, 214, 170), 6)
    if on > 0:
        P.fd.rounded_rectangle((x0 + 8, y - 54, x0 + 8 + (x1 - x0 - 16) * on, y + 54), radius=54, fill=VERM)
    f = F(OSW, 74)
    P.idr.text((x0 - 40 - f.getlength("FAKE"), y - 60), "FAKE", font=f, fill=255)
    if on > 0.5:
        P.idr.line((x0 - 50 - f.getlength("FAKE"), y + 4, x0 - 30, y - 4), fill=255, width=7)
        P.fd.text((x1 + 40, y - 60), "TRUE", font=f, fill=VERM)
    else:
        P.idr.text((x1 + 40, y - 60), "TRUE", font=f, fill=255)
    kx = x0 + 70 + (x1 - x0 - 140) * on
    vertebrae(P, [((kx, y + 8), 0.0, 104, 58)], 5)
    if on > 0.5:
        k = back(min(1, (lt - ca - 0.15) / 0.4))
        P.text("IT'S TRUE.", 540, 1010, OSW, int(150 * max(0.2, k)), layer="fill", color=VERM)
        if lt > ca + 0.4: P.text("Follow for more", 540, 1240, FELL, 76)

SCENES = {"hook": sc_hook, "tease": sc_tease, "human": sc_human, "giraffe": sc_giraffe, "mammals": sc_mammals,
          "ruler": sc_ruler, "stretch": sc_stretch, "end": sc_end}

PAPER = make_paper()

# ---------- narration + music ----------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32)
F4 = 349.23
def nt(semi): return F4 * 2 ** (semi / 12)
_BC = {}
def bell(semi, dur=1.2):
    if semi not in _BC:
        tt = np.arange(int(dur * SR)) / SR; f = nt(semi)
        _BC[semi] = (np.sin(2 * np.pi * f * tt) + 0.35 * np.sin(2 * np.pi * f * 2.0 * tt) * np.exp(-tt * 6)
                     + 0.18 * np.sin(2 * np.pi * f * 3.01 * tt) * np.exp(-tt * 9)).astype(np.float32) * np.exp(-tt * 3.2) * np.clip(tt / 0.004, 0, 1)
    return _BC[semi]
BPM = 138; BEAT = 60 / BPM
CH = [(0, 4, 7), (-3, 0, 4), (-7, -3, 0), (-5, -1, 2)]  # F Dm Bb C
MEL = [[12, 16, 19, 16, 14, 12], [9, 12, 16, 14, 12, 9], [5, 9, 12, 14, 12, 9], [7, 11, 14, 17, 16, 14]]
nbars = int(total / (3 * BEAT)) + 2
for b in range(nbars):
    t0 = b * 3 * BEAT; ch = CH[(b // 2) % 4]; mel = MEL[(b // 2) % 4]
    half = mel[:3] if b % 2 == 0 else mel[3:]
    for i, sm in enumerate(half): place(music, t0 + i * BEAT, bell(sm), 0.13)
    place(music, t0, tone(nt(ch[0] - 24), 0.45, 8, (1, 2)), 0.30)
    for i in (1, 2):
        for c in ch[1:]: place(music, t0 + i * BEAT, tone(nt(c - 12), 0.25, 12, (1, 2)), 0.06)
def ratchet(at, dur=0.4, gain=0.08):
    k = 0; r = np.random.default_rng(int(at * 100))
    while k * 0.035 < dur:
        cl = r.normal(0, 1, int(0.012 * SR)).astype(np.float32) * np.exp(-np.arange(int(0.012 * SR)) / SR * 500)
        place(music, at + k * 0.035, cl, gain * (1 - 0.5 * k * 0.035 / dur)); k += 1
hook_hit(music, 0.35)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]
    if i > 0:
        whoosh(music, s0 - 0.05, 0.10, 0.4); ratchet(s0 - 0.12, 0.38, 0.07)
    if ln["scene"]["type"] == "end":
        c = s0 + ln["scene"].get("click_at", 0.45)
        place(music, c, tone(1400, 0.05, 90, (1,)), 0.25)
        for j, sm in enumerate((12, 16, 19, 24)): place(music, c + 0.12 + j * 0.08, bell(sm), 0.2)
write_audio(voice, music, work + "_audio.wav", music_gain=0.5, duck=0.45)

# ---------- compositing ----------
groups = caption_groups(words, 3)
_TC = {}
def caption(img, t):
    gi, g = group_at(groups, words, t)
    y0, y1 = CAP_Y0, CAP_Y1
    band = img[y0:y1, FX0:FX1]
    band[:] = band * 0.12 + np.array((60, 41, 29), np.float32) * 0.88 * GR[y0:y1, FX0:FX1][..., None] ** 0.5
    im = Image.new("L", (FX1 - FX0, y1 - y0), 0); hi = Image.new("L", im.size, 0)
    d = ImageDraw.Draw(im); dh = ImageDraw.Draw(hi)
    d.rectangle((10, 8, im.size[0] - 11, im.size[1] - 9), outline=150, width=2)
    if g is not None:
        ws = [words[i][0] for i in g]; size = 84
        while sum(F(OLD, size).getlength(w) for w in ws) + 28 * (len(ws) - 1) > im.size[0] - 90 and size > 50: size -= 4
        f = F(OLD, size); wl = [f.getlength(w) for w in ws]
        x = (im.size[0] - sum(wl) - 28 * (len(ws) - 1)) / 2; yy = (im.size[1] - size * 1.18) / 2
        for i, w, ww in zip(g, ws, wl):
            on = words[i][1] <= t < words[i][2]
            (dh if on else d).text((x, yy), w, font=f, fill=255)
            if on: dh.rectangle((x, yy + size * 1.12, x + ww, yy + size * 1.12 + 6), fill=255)
            x += ww + 28
    a = np.asarray(im).astype(np.float32)[..., None] / 255; b = np.asarray(hi).astype(np.float32)[..., None] / 255
    reg = img[y0:y1, FX0:FX1]
    reg[:] = reg * (1 - a) + np.array(IVORY, np.float32) * a
    reg[:] = reg * (1 - b) + np.array((250, 198, 82), np.float32) * b
    return img

def scene_img(t, ln):
    lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]
    P = Plate(); SCENES[ln["scene"]["type"]](P, ln, lt, dur, t)
    return comp(P)

ROLL = 0.42
def frame(t, fi):
    lines = spec["lines"]; ln = active_line(spec, t) or lines[0]; i = lines.index(ln)
    img = scene_img(t, ln)
    if i > 0:
        ph = (t - (ln["_s"] - 0.12)) / ROLL
        if ph < 1:
            old = scene_img(ln["_s"] - 0.12, lines[i - 1])
            e = int(FY0 + ease(ph) * (FY1 - FY0 + 40))
            out = old.copy()
            ee = min(e, FY1)
            out[FY0:ee, FX0:FX1] = img[FY0:ee, FX0:FX1]
            # cast shadow of the roller onto the old chart
            if e < FY1:
                sh = np.exp(-np.clip(YY[e:FY1, FX0:FX1] - e, 0, None) / 40)[..., None]
                out[e:FY1, FX0:FX1] *= (1 - 0.4 * sh)
            # roller (paper roll) at the edge
            ry0, ry1 = max(FY0 - 10, e - 18), min(FY1 + 20, e + 22)
            if ry1 > ry0:
                tt = np.linspace(0, 1, ry1 - ry0)[:, None, None]
                roll = np.array((236, 224, 196), np.float32) * (0.62 + 0.5 * np.sin(np.pi * tt) ** 0.6 - 0.25 * tt)
                out[ry0:ry1, FX0 - 14:FX1 + 14] = roll
            img = out
    if t > total - 0.45:
        a = ease((t - (total - 0.45)) / 0.45)
        img = img * (1 - a) + scene_img(lines[0]["_s"], lines[0]) * a
    img = caption(img, t)
    # progress bar on the wall under the bottom rod
    y = 1858; pw = int((W - 120) * t / total)
    cv2.line(img, (60, y), (W - 60, y), (34, 40, 42), 8)
    if pw > 1:
        cv2.line(img, (60, y), (60 + pw, y), OCHRE, 8)
        cv2.circle(img, (60 + pw, y), 10, IVORY, -1, cv2.LINE_AA)
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
