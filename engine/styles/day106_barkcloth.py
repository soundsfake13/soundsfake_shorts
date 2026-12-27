"""Day 106 — BARKCLOTH style (cashews grow on the outside of a fruit).
A 1950s tropical BARKCLOTH furnishing fabric that moves, unlike every earlier look:
- ground: a real repeating textile print (540 px half-drop repeat) of banana leaves with slit blades, little hibiscus
  rosettes, mini cashew-apple motifs and seed dots, printed in flat inks, muted toward the cloth colour and drifting
  slowly like a bolt of cloth; three colourways (jungle green, cream, mango yellow) for alternating scenes; a nubby
  plain-weave thread texture + slub noise over the whole frame so everything reads as printed on cloth;
- heroes: screen-printed flat-ink props with a thick ink key line printed slightly out of register (fill, a lighter
  highlight ink and a deep shadow ink, then the outline offset by a few px): cashew apple with the kidney nut hanging
  under it, cut-open nut showing the seed, oily shell with amber drops, juice glass, mango, poison-ivy three-leaf sprig;
- type: Dela Gothic One titles on PINKED FABRIC SWATCHES (zigzag pinking-shear edges, soft shadow) that are tossed in
  and settle at a slight angle; Pacifico script on cream HANG TAGS tied with a dashed thread to what they label;
- cuts: a new length of fabric is PULLED across from the right with a pinked leading edge and a fold shadow;
- captions: cream pinked band, ink Archivo Black, active word cream on a coral chip; progress: a coral running stitch
  with a needle head;
- ending: a ZIPPER — the brass slider (with a little cashew charm) zips the tape closed from FAKE to TRUE, TRUE lights
  coral; then the frame dissolves back into the hook.
Music: original sunny calypso bed in F (steel-pan-like plucks, ukulele strums, shaker, soft bass), fabric swishes on
cuts, shell crack, sizzle + steam hiss, zipper zip.
Usage: python3 engine/styles/day106_barkcloth.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

INK = (24, 34, 30); CREAM = (248, 238, 212); JUNGLE = (22, 78, 62); LEAF = (64, 150, 92); LIME = (176, 204, 84)
CORAL = (236, 84, 54); CORAL_D = (176, 44, 36); CORAL_L = (252, 140, 96); MANGO = (252, 188, 52); MANGO_D = (226, 140, 30)
SHELL = (136, 132, 88); SHELL_L = (176, 172, 122); SHELL_D = (92, 88, 58); KERNEL = (240, 220, 176); KERNEL_D = (214, 182, 128)
OIL = (214, 150, 36); SHADOWC = (12, 28, 22)
CAP_Y = 1618

FONTFILE = {"D": "DelaGothicOne-Regular.ttf", "P": "Pacifico-Regular.ttf", "A": "ArchivoBlack-Regular.ttf"}
_F = {}
def font(kind, s):
    k = (kind, int(s))
    if k not in _F: _F[k] = ImageFont.truetype(os.path.join(FONTS, FONTFILE[kind]), int(s))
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

# ---------------- sprite helpers ----------------
def finish(im, w, h, shadow=True, off=(7, 10), blur=5, dark=0.42):
    a = np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32)
    rgb, al = a[..., :3], a[..., 3] / 255
    if shadow:
        ox, oy = off; sh = np.zeros_like(al); sh[oy:, ox:] = al[:-oy, :-ox]
        sh = cv2.GaussianBlur(sh, (0, 0), blur) * dark
        na = al + sh * (1 - al)
        rgb = (rgb * al[..., None] + np.array(SHADOWC, np.float32) * (sh * (1 - al))[..., None]) / np.maximum(na[..., None], 1e-3)
        al = na
    return (rgb, al, w)
def canvas(w, h, S=3):
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); return im, ImageDraw.Draw(im)
def put(img, spr, cx, cy, a=1.0, sc=1.0, rot=0.0):
    rgb, al, _ = spr
    if a <= 0.01 or sc <= 0.02: return
    if sc != 1.0 or rot:
        hh, ww = al.shape
        M = cv2.getRotationMatrix2D((ww / 2, hh / 2), rot, sc)
        nw, nh = int(ww * max(sc, 1.0) * 1.15 + 40), int(hh * max(sc, 1.0) * 1.15 + 40)
        M[0, 2] += (nw - ww) / 2; M[1, 2] += (nh - hh) / 2
        rgb = cv2.warpAffine(rgb, M, (nw, nh)); al = cv2.warpAffine(al, M, (nw, nh))
    hh, ww = al.shape; x0 = int(round(cx - ww / 2)); y0 = int(round(cy - hh / 2))
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + ww), min(H, y0 + hh)
    if X1 <= X0 or Y1 <= Y0: return
    sl = (slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0)); reg = img[Y0:Y1, X0:X1]
    aa = al[sl][..., None] * a
    reg[:] = reg * (1 - aa) + rgb[sl] * aa

def crescent_pts(cx, cy, R, a0, a1, w0, taper=0.3, n=40):
    """Fat kidney/crescent band along a circular arc (angles in radians, image coords) with round caps."""
    ss = np.linspace(0, 1, n); aa = a0 + (a1 - a0) * ss
    ww = w0 * (1 - taper + taper * np.sin(np.pi * ss))
    outer = [(cx + (R + w) * math.cos(a), cy + (R + w) * math.sin(a)) for a, w in zip(aa, ww)]
    inner = [(cx + (R - w) * math.cos(a), cy + (R - w) * math.sin(a)) for a, w in zip(aa, ww)]
    sgn = 1 if a1 > a0 else -1
    endcap = []; e = (cx + R * math.cos(aa[-1]), cy + R * math.sin(aa[-1]))
    for p in np.linspace(0, math.pi, 12):
        nx, ny = math.cos(aa[-1]), math.sin(aa[-1]); tx, ty = -sgn * math.sin(aa[-1]), sgn * math.cos(aa[-1])
        endcap.append((e[0] + ww[-1] * (nx * math.cos(p) + tx * math.sin(p)), e[1] + ww[-1] * (ny * math.cos(p) + ty * math.sin(p))))
    startcap = []; s0 = (cx + R * math.cos(aa[0]), cy + R * math.sin(aa[0]))
    for p in np.linspace(0, math.pi, 12):
        nx, ny = -math.cos(aa[0]), -math.sin(aa[0]); tx, ty = sgn * math.sin(aa[0]), -sgn * math.cos(aa[0])
        startcap.append((s0[0] + ww[0] * (nx * math.cos(p) + tx * math.sin(p)), s0[1] + ww[0] * (ny * math.cos(p) + ty * math.sin(p))))
    return outer + endcap + inner[::-1] + startcap
def S_(pts, S): return [(x * S, y * S) for x, y in pts]
def shift(pts, dx, dy): return [(x + dx, y + dy) for x, y in pts]
def key_line(d, pts, S, ow=7, off=(3, 2)):
    """Ink key line printed slightly out of register."""
    P = S_(shift(pts, *off), S); d.line(P + [P[0]], fill=INK + (255,), width=int(ow * S), joint="curve")

# ---------------- props ----------------
def apple_pts(cx, top, L):
    ys = np.linspace(0, 1, 30); left = []; right = []
    def hw(y): return L * (0.15 + 0.21 * ease(y) + 0.035 * math.sin(math.pi * y))
    for y in ys:
        left.append((cx - hw(y), top + y * L)); right.append((cx + hw(y), top + y * L))
    wb = hw(1.0); ry = 0.16 * L; bot = []
    for a in np.linspace(math.pi, 0, 24): bot.append((cx + wb * math.cos(a), top + L + ry * math.sin(a)))
    return left + bot + right[::-1], wb, top + L + ry
NUT_GEOM = (0.25, 0.135, math.radians(40), math.radians(165))   # R, w0, a0, a1 (fractions of L)
def nut_geom(cx, yb, L, side=1):
    R, w0, a0, a1 = NUT_GEOM
    R *= L; w0 *= L
    ccx = cx + side * 0.04 * L; ccy = yb + 0.07 * L - R + w0
    if side < 0: a0, a1 = math.pi - a1, math.pi - a0
    return ccx, ccy, R, w0, a0, a1
def draw_nut(d, S, ccx, ccy, R, w0, a0, a1, cut=False, oil=False, kernel_only=False):
    outer = crescent_pts(ccx, ccy, R, a0, a1, w0)
    if kernel_only:
        k = crescent_pts(ccx, ccy, R, a0 + 0.05, a1 - 0.05, w0 * 0.78)
        d.polygon(S_(k, S), fill=KERNEL + (255,))
        d.polygon(S_(crescent_pts(ccx, ccy, R + w0 * 0.25, a0 + 0.3, a1 - 0.3, w0 * 0.22), S), fill=KERNEL_D + (255,))
        d.polygon(S_(crescent_pts(ccx, ccy, R - w0 * 0.35, a0 + 0.35, a1 - 0.5, w0 * 0.14), S), fill=(255, 244, 214, 255))
        key_line(d, k, S, ow=6); return
    d.polygon(S_(outer, S), fill=SHELL + (255,))
    d.polygon(S_(crescent_pts(ccx, ccy, R + w0 * 0.35, a0 + 0.25, a1 - 0.25, w0 * 0.3), S), fill=SHELL_D + (255,))
    d.polygon(S_(crescent_pts(ccx, ccy, R - w0 * 0.45, a0 + 0.3, a1 - 0.45, w0 * 0.16), S), fill=SHELL_L + (255,))
    if cut:
        d.polygon(S_(crescent_pts(ccx, ccy, R, a0 + 0.06, a1 - 0.06, w0 * 0.7), S), fill=(OIL if oil else (96, 66, 36)) + (255,))
        if oil:
            for k in range(7):
                a = a0 + 0.15 + (a1 - a0 - 0.3) * k / 6; r_ = R + w0 * (0.5 if k % 2 else -0.5) * 0.9
                x, y = ccx + r_ * math.cos(a), ccy + r_ * math.sin(a); rr = w0 * 0.09
                d.ellipse(S_([(x - rr, y - rr), (x + rr, y + rr)], S), fill=(255, 214, 110, 255))
        k = crescent_pts(ccx, ccy, R, a0 + 0.14, a1 - 0.14, w0 * 0.46)
        d.polygon(S_(k, S), fill=KERNEL + (255,))
        d.polygon(S_(crescent_pts(ccx, ccy, R - w0 * 0.18, a0 + 0.35, a1 - 0.5, w0 * 0.1), S), fill=(255, 246, 220, 255))
        key_line(d, k, S, ow=4, off=(2, 1))
    key_line(d, outer, S, ow=7)
def draw_apple(d, S, cx, top, L, col=CORAL):
    pts, wb, yb = apple_pts(cx, top, L)
    d.polygon(S_(pts, S), fill=col + (255,))
    # shadow ink down the right side, highlight ink on the left
    sh = [(cx + (x - cx) * 0.55 + (x - cx) * 0.45 * (1 if x > cx else -0.2), y) for x, y in pts]
    shp = [p for p in pts if p[0] >= cx] ; inner = [(cx + (x - cx) * 0.45, y) for x, y in shp][::-1]
    d.polygon(S_(shp + inner, S), fill=CORAL_D + (255,) if col == CORAL else MANGO_D + (255,))
    hl = [(cx - L * 0.2 + L * 0.05 * math.sin(a), top + L * 0.25 + L * 0.5 * (a / math.pi)) for a in np.linspace(0, math.pi, 12)]
    hl2 = [(cx - L * 0.12 - L * 0.06 * math.sin(a), top + L * 0.25 + L * 0.5 * (a / math.pi)) for a in np.linspace(math.pi, 0, 12)]
    d.polygon(S_(hl + hl2, S), fill=(CORAL_L if col == CORAL else (255, 222, 120)) + (255,))
    d.ellipse(S_([(cx - L * 0.2, top + L * 0.12), (cx - L * 0.12, top + L * 0.2)], S), fill=(255, 236, 214, 255))
    key_line(d, pts, S, ow=8)
    # stem cap + stalk
    cap = [(cx - L * 0.13, top + L * 0.02), (cx, top - L * 0.05), (cx + L * 0.13, top + L * 0.02), (cx + L * 0.05, top + L * 0.07), (cx - L * 0.05, top + L * 0.07)]
    d.polygon(S_(cap, S), fill=LEAF + (255,)); key_line(d, cap, S, ow=5)
    d.line(S_([(cx, top - L * 0.04), (cx + L * 0.02, top - L * 0.2)], S), fill=INK + (255,), width=int(9 * S))
    return wb, yb

_SP = {}
def cashew_spr(L, side=1, nut=True, col=CORAL):
    key = ("cashew", L, side, nut, col)
    if key not in _SP:
        w, h = int(L * 0.95), int(L * 1.75); im, d = canvas(w, h); S = 3
        cx, top = w / 2, L * 0.25
        _, yb = apple_pts(cx, top, L)[1:]
        if nut:
            g = nut_geom(cx, yb, L, side); draw_nut(d, S, *g)
        draw_apple(d, S, cx, top, L, col)
        _SP[key] = finish(im, w, h)
    return _SP[key]
def cashew(img, x, y_top, L, side=1, rot=0.0, a=1.0, sc=1.0, nut=True, col=CORAL):
    """y_top = apple top (stem cap). Rotation pivots around the sprite centre, close enough for gentle sways."""
    spr = cashew_spr(int(L), side, nut, col); h = spr[1].shape[0]
    put(img, spr, x, y_top - L * 0.25 + h / 2, a=a, sc=sc, rot=rot)
def nut_spr(R, kind="whole", half=None):
    key = ("nut", R, kind, half)
    if key not in _SP:
        L = R / NUT_GEOM[0]; w, h = int(R * 3.0), int(R * 2.0); im, d = canvas(w, h); S = 3
        _, w0, a0, a1 = NUT_GEOM; w0 *= L
        ccx, ccy = w / 2, h * 0.08
        if half == "L": a1 = (a0 + a1) / 2 - 0.02
        if half == "R": a0 = (a0 + a1) / 2 + 0.02
        if kind == "kernel": draw_nut(d, S, ccx, ccy, R, w0, a0, a1, kernel_only=True)
        else: draw_nut(d, S, ccx, ccy, R, w0, a0, a1, cut=(kind != "whole"), oil=(kind == "oil"))
        _SP[key] = finish(im, w, h)
    return _SP[key]

def leaflet(cx, cy, L, wid, ang, n=24):
    pts = []
    for s in np.linspace(0, 1, n):
        hw = wid * math.sin(math.pi * s) ** 0.75 * (1 - 0.25 * s)
        pts.append((s * L, -hw))
    for s in np.linspace(1, 0, n):
        hw = wid * math.sin(math.pi * s) ** 0.75 * (1 - 0.25 * s)
        pts.append((s * L, hw))
    ca, sa = math.cos(ang), math.sin(ang)
    return [(cx + x * ca - y * sa, cy + x * sa + y * ca) for x, y in pts]
def ivy_spr(L):
    key = ("ivy", L)
    if key not in _SP:
        w = h = int(L * 2.6); im, d = canvas(w, h); S = 3; cx, cy = w / 2, h * 0.62
        d.line(S_([(cx, cy), (cx - L * 0.1, cy + L * 0.75)], S), fill=(52, 96, 40, 255), width=int(12 * S))
        for ang, ln_, col in ((-math.pi / 2, 1.05, LEAF), (-math.pi / 2 - 1.25, 0.82, (48, 128, 74)), (-math.pi / 2 + 1.25, 0.82, (48, 128, 74))):
            pts = leaflet(cx, cy, L * ln_, L * 0.3, ang)
            d.polygon(S_(pts, S), fill=col + (255,))
            d.line(S_([(cx, cy), (cx + L * ln_ * 0.85 * math.cos(ang), cy + L * ln_ * 0.85 * math.sin(ang))], S), fill=LIME + (255,), width=int(5 * S))
            key_line(d, pts, S, ow=6)
        _SP[key] = finish(im, w, h)
    return _SP[key]
def mango_spr(L):
    key = ("mango", L)
    if key not in _SP:
        w, h = int(L * 1.7), int(L * 1.6); im, d = canvas(w, h); S = 3; cx, cy = w / 2, h / 2 + L * 0.05
        pts = []
        for a in np.linspace(0, 2 * math.pi, 60):
            r = L * (0.5 + 0.06 * math.cos(2 * a) + 0.05 * math.sin(a))
            x = cx + r * 1.12 * math.cos(a); y = cy + r * 0.86 * math.sin(a)
            if a > 5.3 or a < 0.2: x += L * 0.08 * math.cos((a - 0.1) * 3)
            pts.append((x, y))
        rot = math.radians(-25); pts = [(cx + (x - cx) * math.cos(rot) - (y - cy) * math.sin(rot), cy + (x - cx) * math.sin(rot) + (y - cy) * math.cos(rot)) for x, y in pts]
        d.polygon(S_(pts, S), fill=MANGO + (255,))
        blush = [p for p in pts if p[1] < cy - L * 0.05]
        d.polygon(S_(blush + [(cx, cy - L * 0.05)], S), fill=CORAL_L + (255,))
        d.ellipse(S_([(cx - L * 0.4, cy - L * 0.05), (cx - L * 0.22, cy + L * 0.2)], S), fill=(255, 230, 140, 255))
        key_line(d, pts, S, ow=7)
        lf = leaflet(cx + L * 0.25, cy - L * 0.42, L * 0.6, L * 0.14, math.radians(-30))
        d.polygon(S_(lf, S), fill=LEAF + (255,)); key_line(d, lf, S, ow=5)
        d.line(S_([(cx + L * 0.2, cy - L * 0.36), (cx + L * 0.28, cy - L * 0.6)], S), fill=INK + (255,), width=int(8 * S))
        _SP[key] = finish(im, w, h)
    return _SP[key]
def glass_spr(level, H_=360):
    key = ("glass", round(level * 30))
    if key not in _SP:
        level = round(level * 30) / 30
        w, h = int(H_ * 0.95), int(H_ * 1.45); im, d = canvas(w, h); S = 3
        cx, top, bot = w / 2, h * 0.24, h * 0.24 + H_
        tw, bw = H_ * 0.34, H_ * 0.26
        glass = [(cx - tw, top), (cx + tw, top), (cx + bw, bot), (cx - bw, bot)]
        d.polygon(S_(glass, S), fill=(236, 244, 232, 255))
        if level > 0:
            ly = bot - (bot - top - 20) * level
            f = (ly - top) / (bot - top); lw = tw + (bw - tw) * f
            juice = [(cx - lw + 6, ly), (cx + lw - 6, ly), (cx + bw - 6, bot - 6), (cx - bw + 6, bot - 6)]
            d.polygon(S_(juice, S), fill=MANGO + (255,))
            d.polygon(S_([(cx - lw + 6, ly), (cx + lw - 6, ly), (cx + lw - 8, ly + 16), (cx - lw + 8, ly + 16)], S), fill=(255, 222, 120, 255))
        d.polygon(S_([(cx - tw + 26, top + 20), (cx - tw + 52, top + 20), (cx - bw + 40, bot - 30), (cx - bw + 22, bot - 30)], S), fill=(255, 255, 255, 200))
        # straw with coral stripes
        sx0, sy0, sx1, sy1 = cx + tw * 0.2, bot - 40, cx + tw * 0.95, top - H_ * 0.28
        for k in range(10):
            u0, u1 = k / 10, (k + 1) / 10
            d.line(S_([(sx0 + (sx1 - sx0) * u0, sy0 + (sy1 - sy0) * u0), (sx0 + (sx1 - sx0) * u1, sy0 + (sy1 - sy0) * u1)], S), fill=(CORAL if k % 2 else CREAM) + (255,), width=int(18 * S))
        key_line(d, glass, S, ow=7)
        _SP[key] = finish(im, w, h)
    return _SP[key]

# ---------------- fabric swatches, tags, stamps ----------------
def pinked(x0, y0, x1, y1, tooth=13):
    pts = []
    n = max(2, int((x1 - x0) / tooth)); m = max(2, int((y1 - y0) / tooth))
    for i in range(n + 1): pts.append((x0 + (x1 - x0) * i / n, y0 + (tooth * 0.45 if i % 2 else 0)))
    for j in range(1, m + 1): pts.append((x1 - (tooth * 0.45 if j % 2 else 0), y0 + (y1 - y0) * j / m))
    for i in range(n - 1, -1, -1): pts.append((x0 + (x1 - x0) * i / n, y1 - (tooth * 0.45 if i % 2 else 0)))
    for j in range(m - 1, 0, -1): pts.append((x0 + (tooth * 0.45 if j % 2 else 0), y0 + (y1 - y0) * j / m))
    return pts
def swatch_spr(txt, size, bg, fg, maxw=960, kind="D"):
    key = ("sw", txt, size, bg, fg, maxw, kind)
    if key not in _SP:
        s = size
        while font(kind, s).getlength(txt) > maxw - 90 and s > 30: s -= 2
        f = font(kind, s); tw = f.getlength(txt)
        bw, bh = int(tw + 90), int(s * 1.42); pad = 26; w, h = bw + 2 * pad, bh + 2 * pad
        im, d = canvas(w, h); S = 3
        pts = pinked(pad, pad, pad + bw, pad + bh)
        d.polygon(S_(pts, S), fill=bg + (255,))
        # stitched hem line inside the swatch
        for k in range(0, int(bw - 40), 22):
            for yy in (pad + 13, pad + bh - 13):
                d.line(S_([(pad + 20 + k, yy), (pad + 32 + k, yy)], S), fill=tuple(int(c * 0.78) for c in bg) + (255,), width=int(3 * S))
        f3 = font(kind, s * S)
        d.text(((pad + bw / 2 + 3) * S, (pad + bh / 2 + 3) * S), txt, font=f3, fill=tuple(int(c * 0.7) for c in bg) + (255,), anchor="mm")
        d.text(((pad + bw / 2) * S, (pad + bh / 2) * S), txt, font=f3, fill=fg + (255,), anchor="mm")
        _SP[key] = finish(im, w, h, off=(6, 9), blur=4, dark=0.45)
    return _SP[key]
def title(img, txt, size, cx, cy, lt, at, bg=CREAM, fg=INK, maxw=960, rest=None):
    """Fabric swatch tossed in from above; at <= -1 means fully settled from frame 0."""
    if at > -1 and lt < at: return
    u = seq(lt, at, 0.42) if at > -1 else 1.0
    r0 = rest if rest is not None else (2.2 if (hash(txt) % 2) else -2.2)
    e = back(u, 1.6) if u < 1 else 1.0
    rot = r0 + (1 - u) * 9 * (1 if r0 < 0 else -1) + 0.5 * math.sin(lt * 1.7 + cy * 0.01)
    put(img, swatch_spr(txt, size, bg, fg, maxw), cx, cy - (1 - e) * 120, a=min(1, u * 4), rot=rot)
def tag_spr(txt, size=46, col=CREAM):
    key = ("tag", txt, size, col)
    if key not in _SP:
        f = font("P", size); tw = f.getlength(txt); bw, bh = int(tw + 110), int(size * 1.75); pad = 22
        w, h = bw + 2 * pad, bh + 2 * pad; im, d = canvas(w, h); S = 3
        x0, y0, x1, y1 = pad, pad, pad + bw, pad + bh; c = bh * 0.32
        pts = [(x0 + c * 1.4, y0), (x1, y0), (x1, y1), (x0 + c * 1.4, y1), (x0, y1 - c), (x0, y0 + c)]
        d.polygon(S_(pts, S), fill=col + (255,)); key_line(d, pts, S, ow=5, off=(2, 2))
        hx, hy, hr = x0 + c * 0.9, (y0 + y1) / 2, 9
        d.ellipse(S_([(hx - hr, hy - hr), (hx + hr, hy + hr)], S), fill=(0, 0, 0, 0), outline=INK + (255,), width=int(4 * S))
        d.text(((x0 + c * 1.6 + tw / 2 + 20) * S, (hy + size * 0.06) * S), txt, font=font("P", size * S), fill=INK + (255,), anchor="mm")
        _SP[key] = finish(im, w, h, off=(5, 7), blur=3, dark=0.4)
        _SP[key] = _SP[key] + (pad + c * 0.9,)
    return _SP[key]
def tag(img, txt, x, y, tx, ty, lt, at, size=46, col=CREAM):
    """Hang tag centred at (x, y), tied with a dashed thread to the target (tx, ty)."""
    if lt < at: return
    u = seq(lt, at, 0.35); spr = tag_spr(txt, size, col); w = spr[1].shape[1]
    hx = x - w / 2 + spr[3]; hy = y
    # thread: dashed curve from tag hole to target
    n = 26; pts = []
    for k in range(n + 1):
        q = k / n * eout(u); px = hx + (tx - hx) * q; py = hy + (ty - hy) * q + 40 * math.sin(math.pi * q)
        pts.append((px, py))
    for k in range(0, n, 2):
        if k + 1 < len(pts):
            cv2.line(img, (int(pts[k][0] * 4), int(pts[k][1] * 4)), (int(pts[k + 1][0] * 4), int(pts[k + 1][1] * 4)), INK, 4 * 4 // 4 + 2, cv2.LINE_AA, 2)
    if u > 0.9: cv2.circle(img, (int(tx * 4), int(ty * 4)), 9 * 4, INK, -1, cv2.LINE_AA, 2)
    put(img, spr[:3], x, y, a=min(1, u * 3), sc=back(u, 2.0), rot=3 * math.sin(lt * 2.1 + x * 0.01) * (1 - 0.6 * u))
def stamp(img, txt, cx, cy, lt, at, size=70, col=CORAL, rot=-8):
    if lt < at: return
    key = ("stamp", txt, size, col)
    if key not in _SP:
        f = font("D", size); tw = f.getlength(txt); w, h = int(tw + 90), int(size * 1.9); im, d = canvas(w, h); S = 3
        d.rounded_rectangle(S_([(10, 10), (w - 10, h - 10)], S), radius=14 * S, outline=col + (255,), width=int(9 * S))
        d.text((w / 2 * S, h / 2 * S), txt, font=font("D", size * S), fill=col + (255,), anchor="mm")
        rgb, al, _ = finish(im, w, h, shadow=False)
        r = np.random.default_rng(len(txt)); grit = cv2.GaussianBlur(r.random(al.shape).astype(np.float32), (0, 0), 1.2)
        al = al * np.clip(0.55 + 1.2 * grit, 0, 1)
        _SP[key] = (rgb, al, w)
    u = seq(lt, at, 0.22)
    put(img, _SP[key], cx, cy, a=min(1, u * 2) * 0.95, sc=1 + 0.8 * (1 - eout(u)), rot=rot)

# ---------------- the fabric ground (repeat tile) ----------------
T = 540
def banana_leaf(d, S, x, y, L, ang, col, ground, slits=7):
    ca, sa = math.cos(ang), math.sin(ang)
    def R(px, py): return (x + px * ca - py * sa, y + px * sa + py * ca)
    pts_up, pts_dn = [], []
    for s in np.linspace(0, 1, 30):
        hw = L * 0.2 * math.sin(math.pi * s ** 0.8) ** 0.9; bend = L * 0.08 * math.sin(math.pi * s)
        pts_up.append(R(s * L, -hw + bend)); pts_dn.append(R(s * L, hw + bend))
    d.polygon(S_(pts_up + pts_dn[::-1], S), fill=col + (255,))
    rib = [R(s * L, L * 0.08 * math.sin(math.pi * s)) for s in np.linspace(0, 1, 20)]
    d.line(S_(rib, S), fill=ground + (255,), width=int(5 * S))
    for k in range(slits):
        s = 0.18 + 0.72 * k / max(1, slits - 1); side = -1 if k % 2 else 1
        hw = L * 0.2 * math.sin(math.pi * s ** 0.8) ** 0.9; bend = L * 0.08 * math.sin(math.pi * s)
        d.line(S_([R(s * L + L * 0.04, side * (hw + 4) + bend), R(s * L - L * 0.03, side * hw * 0.3 + bend)], S), fill=ground + (255,), width=int(6 * S))
def rosette(d, S, x, y, r, col, eye):
    for k in range(5):
        a = k * 2 * math.pi / 5 - math.pi / 2
        px, py = x + r * 0.62 * math.cos(a), y + r * 0.62 * math.sin(a)
        d.ellipse(S_([(px - r * 0.5, py - r * 0.5), (px + r * 0.5, py + r * 0.5)], S), fill=col + (255,))
    d.ellipse(S_([(x - r * 0.26, y - r * 0.26), (x + r * 0.26, y + r * 0.26)], S), fill=eye + (255,))
def mini_cashew(d, S, x, y, L, col_a, col_n, rot):
    pts, wb, yb = apple_pts(0, 0, L)
    g = nut_geom(0, yb, L, 1); nut = crescent_pts(*g)
    ca, sa = math.cos(rot), math.sin(rot)
    def tr(P): return [(x + px * ca - py * sa, y + px * sa + py * ca) for px, py in P]
    d.polygon(S_(tr(nut), S), fill=col_n + (255,)); d.polygon(S_(tr(pts), S), fill=col_a + (255,))
def make_tile(ground, cols, seed):
    S = 2; im = Image.new("RGBA", (T * S, T * S), ground + (255,)); d = ImageDraw.Draw(im)
    r = np.random.default_rng(seed)
    items = []
    # half-drop layout of leaves
    for (x, y, L, ang) in ((60, 120, 300, -0.5), (330, 40, 260, 0.9), (300, 360, 320, -2.4), (40, 420, 240, 2.2), (470, 250, 220, 3.6)):
        items.append(("leaf", x, y, L, ang))
    for (x, y) in ((200, 250), (450, 470), (130, 30)): items.append(("rose", x, y, 36, 0))
    for (x, y, rot) in ((240, 120, 0.3), (60, 300, -0.4), (400, 160, 0.1), (520, 400, -0.2)): items.append(("cash", x, y, 70, rot))
    for k in range(34): items.append(("dot", r.uniform(0, T), r.uniform(0, T), r.uniform(4, 8), 0))
    for dx in (-T, 0, T):
        for dy in (-T, 0, T):
            for (kind, x, y, L, ang) in items:
                X, Y = x + dx, y + dy
                if kind == "leaf": banana_leaf(d, S, X, Y, L, ang, cols[0] if L > 250 else cols[1], ground)
                elif kind == "rose": rosette(d, S, X, Y, L, cols[2], cols[3])
                elif kind == "cash": mini_cashew(d, S, X, Y, L, cols[2], cols[3], ang)
                elif kind == "dot": d.ellipse(S_([(X - L, Y - L), (X + L, Y + L)], S), fill=cols[3] + (255,))
    a = np.asarray(im.resize((T, T), Image.LANCZOS))[..., :3].astype(np.float32)
    return a
COLORWAYS = {
    "jungle": ((22, 78, 62), [(40, 112, 80), (58, 132, 90), (178, 92, 64), (206, 196, 162)], 0.52),
    "cream": ((242, 230, 200), [(150, 190, 132), (176, 204, 150), (238, 162, 126), (232, 196, 120)], 0.6),
    "mango": ((246, 184, 66), [(214, 146, 52), (226, 160, 60), (236, 120, 60), (250, 222, 150)], 0.62),
}
BG = {}
for name, (gr, cols, mix) in COLORWAYS.items():
    tile = make_tile(gr, cols, 106)
    tile = np.array(gr, np.float32) * (1 - mix) + tile * mix
    BG[name] = np.tile(tile, (H // T + 2, W // T + 2, 1))
# nubby plain weave + slubs (multiplier), applied over the printed scene
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
_weave = 0.5 + 0.5 * np.sin(_xx * 2 * np.pi / 6) * np.sin(_yy * 2 * np.pi / 6)
_r = np.random.default_rng(7)
_slub_h = cv2.resize(cv2.GaussianBlur(_r.normal(0, 1, (H // 6, 40)).astype(np.float32), (0, 0), 8, sigmaY=0.6), (W, H))
_slub_v = cv2.resize(cv2.GaussianBlur(_r.normal(0, 1, (40, W // 6)).astype(np.float32), (0, 0), 0.6, sigmaY=8), (W, H))
WEAVE = (0.965 + 0.05 * _weave + 0.035 * _slub_h + 0.03 * _slub_v)
VIG = 1 - 0.32 * np.clip(((_xx - W / 2) / (W * 0.85)) ** 2 + ((_yy - H * 0.48) / (H * 0.7)) ** 2, 0, 1)
WV = (WEAVE * VIG)[..., None].astype(np.float32)
del _yy, _xx, _weave, _slub_h, _slub_v
SCENE_BG = {"hook": "jungle", "tease": "cream", "apple": "mango", "nut": "jungle", "shell": "cream",
            "family": "mango", "payoff": "jungle", "end": "cream"}
def ground(name, t):
    big = BG[name]; ox = int(t * 16) % T; oy = int(t * 10) % T
    return big[oy:oy + H, ox:ox + W].copy()

# ---------------- effects ----------------
def squiggle(img, cx, cy, r, lt, col=CORAL, n=3):
    for k in range(n):
        a = -math.pi / 2 + (k - (n - 1) / 2) * 0.7
        pts = []
        for q in np.linspace(0, 1, 14):
            rr = r + 60 * q; ph = lt * 9 + k
            px = cx + rr * math.cos(a) + 10 * math.sin(q * 12 + ph) * -math.sin(a)
            py = cy + rr * math.sin(a) + 10 * math.sin(q * 12 + ph) * math.cos(a)
            pts.append((px, py))
        P = (np.array(pts) * 4).astype(np.int32)
        cv2.polylines(img, [P], False, INK, 13, cv2.LINE_AA, 2); cv2.polylines(img, [P], False, col, 7 * 4 // 4 + 1, cv2.LINE_AA, 2)
def heat_waves(img, cx, cy, lt, a=1.0, col=CORAL):
    if a <= 0: return
    for k in range(4):
        x0 = cx + (-330, -250, 250, 330)[k]; pts = []
        for q in np.linspace(0, 1, 20):
            y = cy - q * 220 * a; x = x0 + 16 * math.sin(q * 9 - lt * 8 + k)
            pts.append((x, y))
        P = (np.array(pts) * 4).astype(np.int32)
        cv2.polylines(img, [P], False, INK, 15, cv2.LINE_AA, 2); cv2.polylines(img, [P], False, col, 8, cv2.LINE_AA, 2)
def steam(img, cx, cy, lt, a=1.0):
    if a <= 0: return
    for k in range(9):
        ph = (lt * 0.6 + k / 9) % 1.0
        x = cx + (k - 4) * 36 + 30 * math.sin(ph * 6 + k); y = cy - ph * 320; r = 22 + 40 * ph
        al = a * (1 - ph) * 0.75
        reg_y0, reg_y1 = int(y - r), int(y + r); reg_x0, reg_x1 = int(x - r), int(x + r)
        if reg_y0 < 0 or reg_x0 < 0 or reg_x1 > W: continue
        yy, xx = np.mgrid[reg_y0:reg_y1, reg_x0:reg_x1]
        m = np.clip((r - np.sqrt((xx - x) ** 2 + (yy - y) ** 2)) / 6, 0, 1)[..., None] * al
        img[reg_y0:reg_y1, reg_x0:reg_x1] = img[reg_y0:reg_y1, reg_x0:reg_x1] * (1 - m) + np.array((252, 248, 236), np.float32) * m
def drops(img, x, y, lt, at, col=MANGO, n=5):
    if lt < at: return
    for k in range(n):
        age = (lt - at - k * 0.18) % 1.0
        if lt - at < k * 0.18: continue
        px = x + (k - n / 2) * 26; py = y + 260 * age ** 2
        cv2.circle(img, (int(px * 4), int(py * 4)), 13 * 4, INK, -1, cv2.LINE_AA, 2)
        cv2.circle(img, (int(px * 4), int(py * 4)), 9 * 4, col, -1, cv2.LINE_AA, 2)

# ---------------- scenes ----------------
def sway(t, k=0): return 3.0 * math.sin(t * 1.5 + k)
def s_hook(img, lt, t, ln, fi):
    title(img, "CASHEWS GROW", 112, 540, 300, lt, -1, CREAM, INK, rest=-2.0)
    title(img, "OUTSIDE A FRUIT", 112, 540, 470, lt, -1, CORAL, CREAM, rest=1.8)
    L = 480; x = 540; top = 700
    cashew(img, x, top, L, rot=sway(t))
    _, yb = apple_pts(x, top, L)[1:]
    tag(img, "the cashew!", 815, 1420, 600, yb + L * 0.14, lt if t > 0 else 10, -1, size=46)
def s_tease(img, lt, t, ln, fi):
    title(img, "NEVER IN", 118, 540, 320, lt, 0.0, JUNGLE, MANGO, rest=-2.0)
    title(img, "THEIR SHELL?", 118, 540, 495, lt, kw(ln, "shell") - 0.5, CORAL, CREAM, rest=2.0)
    pu = 1 + 0.05 * math.sin(lt * 5)
    put(img, nut_spr(300), 540, 1010 + 10 * math.sin(lt * 2), sc=pu * back(seq(lt, 0.05, 0.4)), rot=4 * math.sin(lt * 1.8))
    for k in range(3):
        ang = lt * 1.4 + k * 2.09; x = 540 + 390 * math.cos(ang); y = 1050 + 170 * math.sin(ang)
        put(img, swatch_spr("?", 80, MANGO if k % 2 else CREAM, INK), x, y, rot=10 * math.sin(lt * 3 + k), sc=back(seq(lt, 0.2 + 0.15 * k, 0.4)))
    stamp(img, "NEVER!", 540, 1380, lt, kw(ln, "never") - 0.05, size=88, rot=-6)
def s_apple(img, lt, t, ln, fi):
    title(img, "CASHEW APPLE", 116, 540, 320, lt, 0.0, JUNGLE, CREAM, rest=-1.8)
    tj = kw(ln, "eat") - 0.1
    title(img, "EAT IT, JUICE IT", 92, 540, 480, lt, tj, CORAL, CREAM, rest=2.4)
    L = 420; x = 330 + 30 * (1 - eout(seq(lt, 0, 0.5))); top = 760
    cashew(img, x, top, L, nut=True, rot=sway(t), a=min(1, lt * 5))
    tju = kw(ln, "juice") - 0.2
    lvl = 0.12 + 0.82 * ease(seq(lt, tj + 0.2, max(0.5, tju + 0.6 - tj)))
    put(img, glass_spr(lvl), 790, 1080, sc=back(seq(lt, 0.15, 0.4)))
    drops(img, 790, 760, lt, tj + 0.15, n=4)
    tag(img, "eaten fresh, or juiced", 540, 1440, 790, 1300, lt, tju - 0.3, size=40)
def s_nut(img, lt, t, ln, fi):
    tr = kw(ln, "real") - 0.15; ts = kw(ln, "seed") - 0.2
    title(img, "THE REAL FRUIT", 112, 540, 320, lt, 0.0, MANGO, INK, rest=-2.0)
    title(img, "CASHEW = SEED", 104, 540, 480, lt, ts, CORAL, CREAM, rest=2.0)
    L = 380; x = 300; top = 760
    cashew(img, x, top, L, rot=sway(t))
    _, yb = apple_pts(x, top, L)[1:]
    tag(img, "fake fruit", 300, 640, x - 70, top + L * 0.45, lt, 0.4, size=38)
    # highlight ring around the nut
    u = seq(lt, tr, 0.4)
    if u > 0:
        cx_, cy_ = x + 10, yb + L * 0.14
        cv2.ellipse(img, (int(cx_ * 4), int(cy_ * 4)), (int(150 * 4), int(90 * 4)), -8, -90, -90 + 360 * eout(u), INK, 14 * 4 // 4 + 6, cv2.LINE_AA, 2)
        cv2.ellipse(img, (int(cx_ * 4), int(cy_ * 4)), (int(150 * 4), int(90 * 4)), -8, -90, -90 + 360 * eout(u), MANGO, 10, cv2.LINE_AA, 2)
        tag(img, "real fruit", 330, 1460, cx_ - 20, cy_ + 80, lt, tr + 0.2, size=38, col=MANGO)
    # cut-open nut on the right
    v = seq(lt, ts - 0.3, 0.45)
    if v > 0:
        put(img, nut_spr(220, "cut"), 770, 1040, sc=back(v, 1.8), rot=-6)
        tag(img, "the seed", 790, 1330, 770, 1080, lt, ts + 0.2, size=40, col=CORAL_L)
def s_shell(img, lt, t, ln, fi):
    title(img, "THE SHELL?", 120, 540, 320, lt, 0.0, JUNGLE, CREAM, rest=-2.0)
    to = kw(ln, "oil") - 0.2
    title(img, "ITCHY OIL", 120, 540, 485, lt, to, CORAL, CREAM, rest=2.2)
    put(img, nut_spr(250, "oil"), 400, 980 + 6 * math.sin(lt * 2), rot=-4, sc=back(seq(lt, 0.05, 0.4)))
    drops(img, 400, 1080, lt, to + 0.1, col=OIL, n=5)
    tp = kw(ln, "poison") - 0.2
    v = seq(lt, tp, 0.45)
    if v > 0:
        put(img, ivy_spr(150), 830, 980, sc=back(v, 1.8), rot=5 * math.sin(lt * 1.6))
        squiggle(img, 830, 820, 110, lt, CORAL)
        tag(img, "kin of poison ivy", 560, 1390, 820, 1130, lt, tp + 0.3, size=40)
    if lt > to + 0.3: squiggle(img, 400, 860, 90, lt, MANGO)
def s_family(img, lt, t, ln, fi):
    title(img, "SAME FAMILY", 124, 540, 320, lt, 0.0, JUNGLE, MANGO, rest=-2.0)
    tm = kw(ln, "mangoes") - 0.2; tp = kw(ln, "poison") - 0.2
    # family tree drawn as embroidery thread
    root = (540, 600); kids = [(220, 1020, 0.15), (540, 1060, tp), (860, 1020, tm)]
    put(img, tag_spr("the cashew family", 44, CREAM)[:3], 540, 560, sc=back(seq(lt, 0.1, 0.4)))
    def stitch_path(pts, u):
        pts = np.array(pts, np.float32); seg = np.sqrt(((pts[1:] - pts[:-1]) ** 2).sum(1)); Ltot = seg.sum() * eout(u)
        acc = 0.0; dense = []
        for k in range(len(seg)):
            for q in np.arange(0, seg[k], 4):
                if acc + q > Ltot: break
                dense.append(pts[k] + (pts[k + 1] - pts[k]) * q / seg[k])
            acc += seg[k]
        for k in range(0, len(dense) - 4, 7):
            p0, p1 = dense[k], dense[min(k + 4, len(dense) - 1)]
            cv2.line(img, (int(p0[0] * 4), int(p0[1] * 4)), (int(p1[0] * 4), int(p1[1] * 4)), INK, 16, cv2.LINE_AA, 2)
            cv2.line(img, (int(p0[0] * 4), int(p0[1] * 4)), (int(p1[0] * 4), int(p1[1] * 4)), CREAM, 8, cv2.LINE_AA, 2)
    for (kx, ky, at) in kids:
        u = seq(lt, at, 0.4)
        if u <= 0: continue
        stitch_path([(540, 610), (540, 680), (kx, 680), (kx, 770)], u)
    u = seq(lt, 0.15, 0.4)
    if u > 0:
        cashew(img, 220, 830, 250, sc=back(u, 1.8), rot=sway(t))
        put(img, swatch_spr("CASHEW", 46, CREAM, INK, maxw=320), 200, 1300, sc=back(u, 1.8), rot=-3)
    u = seq(lt, tp, 0.4)
    if u > 0:
        put(img, ivy_spr(130), 540, 1050, sc=back(u, 1.8), rot=sway(t, 1))
        put(img, swatch_spr("POISON IVY", 46, LEAF, CREAM, maxw=400), 540, 1390, sc=back(u, 1.8), rot=2)
    u = seq(lt, tm, 0.4)
    if u > 0:
        put(img, mango_spr(200), 850, 1070, sc=back(u, 1.8), rot=sway(t, 2))
        put(img, swatch_spr("MANGO", 46, CORAL, CREAM, maxw=320), 870, 1300, sc=back(u, 1.8), rot=-2)
def s_payoff(img, lt, t, ln, fi):
    title(img, "NEVER SOLD", 116, 540, 310, lt, 0.0, CREAM, INK, rest=-2.0)
    title(img, "IN THE SHELL", 116, 540, 470, lt, kw(ln, "shell") - 0.4, CORAL, CREAM, rest=2.0)
    tsh = kw(ln, "shelled") - 0.15; tr = kw(ln, "roasted") - 0.2; tst = kw(ln, "steamed") - 0.2
    u = ease(seq(lt, tsh, 0.6))
    cx, cy = 540, 980
    put(img, nut_spr(240, "whole", "L"), cx - 30 - 250 * u, cy + 140 * u, rot=-6 - 35 * u, a=1 - 0.1 * u)
    put(img, nut_spr(240, "whole", "R"), cx + 30 + 250 * u, cy + 140 * u, rot=-6 + 35 * u, a=1 - 0.1 * u)
    if u > 0.05:
        k = ease(seq(lt, tsh + 0.15, 0.5))
        put(img, nut_spr(240, "kernel"), cx, cy - 150 * k + 6 * math.sin(lt * 3), rot=-6, sc=0.9 + 0.15 * k)
    heat_waves(img, cx, cy + 120, lt, ease(seq(lt, tr, 0.4)))
    steam(img, cx, cy - 160, lt, ease(seq(lt, tst, 0.4)))
    tag(img, "roasted", 290, 1450, cx - 280, cy + 90, lt, tr + 0.1, size=52, col=CORAL_L)
    tag(img, "or steamed", 790, 1450, cx + 150, cy - 220, lt, tst + 0.1, size=52)
def zipper(img, x0, x1, y, u, t):
    px = x0 + (x1 - x0) * u
    for side in (-1, 1):
        pts = []
        for x in np.linspace(x0 - 40, x1 + 40, 60):
            gap = 0 if x < px else min(70, (x - px) * 0.22)
            pts.append((x, y + side * (gap + 26)))
        up = [(x, yy + side * 24) for x, yy in pts]
        poly = pts + up[::-1]
        P = (np.array(poly) * 4).astype(np.int32)
        cv2.fillPoly(img, [P], JUNGLE, cv2.LINE_AA, 2); cv2.polylines(img, [P], True, INK, 16, cv2.LINE_AA, 2)
    for k, x in enumerate(np.arange(x0, x1 + 1, 18)):
        side = -1 if k % 2 else 1
        gap = 0 if x < px else min(70, (x - px) * 0.22)
        ty = y + side * (gap + 8)
        col = CORAL if x < px else MANGO
        cv2.rectangle(img, (int((x - 8) * 4), int((ty - 11) * 4)), (int((x + 8) * 4), int((ty + 11) * 4)), INK, -1, cv2.LINE_AA, 2)
        cv2.rectangle(img, (int((x - 5) * 4), int((ty - 8) * 4)), (int((x + 5) * 4), int((ty + 8) * 4)), col, -1, cv2.LINE_AA, 2)
    # slider + pull tab with a cashew charm
    body = [(px - 46, y - 48), (px + 30, y - 34), (px + 30, y + 34), (px - 46, y + 48)]
    P = (np.array(body) * 4).astype(np.int32)
    cv2.fillPoly(img, [P], MANGO, cv2.LINE_AA, 2); cv2.polylines(img, [P], True, INK, 20, cv2.LINE_AA, 2)
    sw = 6 * math.sin(t * 5)
    tab = [(px - 22, y + 30), (px + 6, y + 30), (px + 16 + sw, y + 140), (px - 32 + sw, y + 140)]
    P = (np.array(tab) * 4).astype(np.int32)
    cv2.fillPoly(img, [P], MANGO_D, cv2.LINE_AA, 2); cv2.polylines(img, [P], True, INK, 18, cv2.LINE_AA, 2)
    cashew(img, px - 8 + sw, y + 150, 80, rot=-sw)
def s_end(img, lt, t, ln, fi):
    title(img, "SOUNDS FAKE?", 120, 540, 320, lt, 0.0, JUNGLE, CREAM, rest=-2.0)
    t_it = wt(ln, 2) - 0.05; u = ease(seq(lt, t_it, 0.45))
    y = 740
    put(img, swatch_spr("FAKE", 70, CREAM if u < 0.5 else (214, 206, 182), INK if u < 0.5 else (150, 146, 130)), 250, 600, rot=-3, a=1 - 0.4 * u)
    put(img, swatch_spr("TRUE", 70, CORAL if u > 0.5 else (214, 206, 182), CREAM if u > 0.5 else (150, 146, 130)), 830, 600, rot=3, sc=1 + 0.15 * math.sin(math.pi * u))
    zipper(img, 170, 910, y, 0.02 + 0.96 * u, t)
    title(img, "IT'S TRUE.", 130, 540, 1070, lt, t_it + 0.15, CORAL, CREAM, rest=-1.5)
    title(img, "FOLLOW FOR MORE", 86, 540, 1300, lt, wt(ln, 4) - 0.1, MANGO, INK, rest=1.8)
SCN = {"hook": s_hook, "tease": s_tease, "apple": s_apple, "nut": s_nut, "shell": s_shell,
       "family": s_family, "payoff": s_payoff, "end": s_end}

# ---------------- music ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(106)
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def pan(at, m_, g=0.04, dur=1.0):
    x = np.arange(int(dur * SR)) / SR; f = mf(m_)
    s = (np.sin(2 * np.pi * f * x) + 0.5 * np.sin(2 * np.pi * f * 2.01 * x) * np.exp(-x * 5) + 0.3 * np.sin(2 * np.pi * f * 3.0 * x) * np.exp(-x * 8)
         + 0.15 * np.sin(2 * np.pi * f * 4.2 * x) * np.exp(-x * 14)) * np.exp(-x * 3.2)
    place(music, at, (s * np.minimum(1, x * 500)).astype(np.float32), g)
def pluck(at, m_, g=0.03, dur=0.6):
    f = mf(m_); N = int(SR / f); buf = rngm.uniform(-1, 1, N).astype(np.float32); out = np.zeros(int(dur * SR), np.float32)
    for i in range(len(out)):
        out[i] = buf[i % N]; buf[i % N] = 0.5 * (buf[i % N] + buf[(i + 1) % N]) * 0.996
    place(music, at, out, g)
_PL = {}
def strum(at, ms, g=0.022):
    for j, m_ in enumerate(ms):
        k = m_
        if k not in _PL:
            f = mf(k); N = int(SR / f); r = np.random.default_rng(k); buf = r.uniform(-1, 1, N).astype(np.float32); out = np.zeros(int(0.5 * SR), np.float32)
            for i in range(len(out)):
                out[i] = buf[i % N]; buf[i % N] = 0.5 * (buf[i % N] + buf[(i + 1) % N]) * 0.995
            _PL[k] = out
        place(music, at + j * 0.012, _PL[k], g)
def shaker(at, g=0.012):
    x = np.arange(int(0.06 * SR)) / SR
    s = rngm.normal(0, 1, len(x)); s = s - np.convolve(s, np.ones(3) / 3, mode="same")
    place(music, at, (s * np.exp(-x * 60)).astype(np.float32), g)
def bass(at, m_, g=0.07, dur=0.45):
    x = np.arange(int(dur * SR)) / SR; f = mf(m_)
    place(music, at, (np.sin(2 * np.pi * f * x) * np.exp(-x * 4) * np.minimum(1, x * 200)).astype(np.float32), g)
def crack(at, g=0.12):
    x = np.arange(int(0.12 * SR)) / SR
    place(music, at, (rngm.normal(0, 1, len(x)) * np.exp(-x * 50) + np.sin(2 * np.pi * 900 * x) * np.exp(-x * 40)).astype(np.float32), g)
def hiss(at, dur, g=0.02, bright=True):
    x = np.arange(int(dur * SR)) / SR; s = rngm.normal(0, 1, len(x))
    if bright: s = s - np.convolve(s, np.ones(5) / 5, mode="same")
    env = np.minimum(1, x / 0.2) * np.minimum(1, (dur - x) / 0.3)
    if not bright: env = env * (0.6 + 0.4 * (rngm.random(len(x)) > 0.995))
    place(music, at, (s * env).astype(np.float32), g)
def zip_snd(at, dur=0.45, g=0.05):
    k = 0
    while k * 0.012 < dur:
        x = np.arange(int(0.008 * SR)) / SR
        place(music, at + k * 0.012, (rngm.normal(0, 1, len(x)) * np.exp(-x * 400)).astype(np.float32), g); k += 1
BPM = 108; Q = 60 / BPM
CH = [[53, 57, 60, 65], [50, 57, 62, 65], [46, 53, 58, 62], [48, 55, 60, 64]]   # F Dm Bb C
MEL = [[77, 76, 72, 69], [74, 72, 69, 72], [70, 74, 77, 74], [72, 76, 79, 76]]
bar = 0
while bar * Q * 4 < total:
    c_ = bar % 4; t0 = bar * Q * 4; ch = CH[c_]
    bass(t0, ch[0] - 12); bass(t0 + Q * 1.5, ch[0] - 12, 0.05); bass(t0 + Q * 2, ch[1] - 12, 0.06); bass(t0 + Q * 3.5, ch[0] - 12, 0.04)
    for b in (0.5, 1.5, 2.5, 3.5): strum(t0 + b * Q, ch[1:] + [ch[1] + 12])
    for s_ in range(8): shaker(t0 + s_ * Q / 2, 0.016 if s_ % 2 else 0.009)
    m = MEL[c_]
    for j, beat in enumerate((0, 1, 1.5, 3) if bar % 2 == 0 else (0, 0.5, 2, 2.5)):
        pan(t0 + beat * Q, m[j], 0.03)
    bar += 1
hook_hit(music, 0.3)
pan(0.0, 77, 0.05); pan(0.0, 81, 0.04)
for i, ln in enumerate(LINES):
    if i > 0: whoosh(music, ln["_s"], 0.12, 0.4)
pa = SC["payoff"]
crack(pa["_s"] + kw(pa, "shelled") - 0.1)
hiss(pa["_s"] + kw(pa, "roasted") - 0.2, 2.0, 0.012, bright=False)
hiss(pa["_s"] + kw(pa, "steamed") - 0.2, 1.6, 0.018)
ap = SC["apple"]; pan(ap["_s"] + kw(ap, "juice"), 84, 0.04); pan(ap["_s"] + kw(ap, "juice") + 0.08, 88, 0.035)
en = SC["end"]; zip_snd(en["_s"] + wt(en, 2) - 0.05, 0.45, 0.06)
c0 = en["_s"] + wt(en, 2) + 0.4
for j, m_ in enumerate((65, 69, 72, 77, 81)): pan(c0 + j * 0.07, m_, 0.045)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
_CW = {}
def cap_word(wd, size):
    k = (wd, size)
    if k not in _CW:
        f = font("A", size); tw = f.getlength(wd); pad = 12
        im = Image.new("L", (int(tw + 2 * pad), int(size * 1.5 + 2 * pad)), 0)
        ImageDraw.Draw(im).text((pad, pad + size * 0.75), wd, font=f, fill=255, anchor="lm")
        _CW[k] = (np.asarray(im).astype(np.float32) / 255, int(tw), pad)
    return _CW[k]
_BAND = {}
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 70
    def width(sz): return sum(cap_word(w_, sz)[1] for w_ in ws) + 26 * (len(ws) - 1)
    while width(size) > 860 and size > 44: size -= 4
    tw = width(size)
    bw = int(tw + 100); bh = int(size * 1.75)
    key = (bw, bh)
    if key not in _BAND:
        im, d = canvas(bw + 40, bh + 40); S = 3
        d.polygon(S_(pinked(20, 20, 20 + bw, 20 + bh, 12), S), fill=CREAM + (255,))
        _BAND[key] = finish(im, bw + 40, bh + 40, off=(5, 8), blur=3, dark=0.5)
    put(img, _BAND[key], W / 2, CAP_Y)
    x = (W - tw) / 2
    for i, w_ in zip(g, ws):
        m, tw_, pad = cap_word(w_, size); act = words[i][1] <= t < words[i][2]
        h, w = m.shape; xx0, yy0 = int(x - pad), int(CAP_Y - h / 2)
        if act:
            cv2.rectangle(img, (int(x - 12), int(CAP_Y - size * 0.62)), (int(x + tw_ + 12), int(CAP_Y + size * 0.62)), CORAL, -1, cv2.LINE_AA)
        col = np.array(CREAM if act else INK, np.float32)
        img[yy0:yy0 + h, xx0:xx0 + w] = img[yy0:yy0 + h, xx0:xx0 + w] * (1 - m[..., None]) + col * m[..., None]
        x += tw_ + 26

# ---------------- fabric-pull cut ----------------
_XX = np.arange(W, dtype=np.float32)[None, :]; _YY = np.arange(H, dtype=np.float32)[:, None]
_ZZ = 14 * np.abs(((_YY / 14.0) % 2) - 1)    # pinked edge
TR = 0.38
def fabric_pull(old, new, u):
    X = W * (1 - ease(u)) - 30
    edge = X + _ZZ
    m_new = np.clip(_XX - edge, 0, 1)[..., None]
    shadow = np.clip(1 - (edge - _XX) / 60, 0, 1)[..., None] * (1 - m_new) * 0.5
    fold = np.clip(1 - (_XX - edge) / 40, 0, 1)[..., None] * m_new * 0.25
    return old * (1 - m_new) * (1 - shadow) + new * m_new * (1 - fold)

# ---------------- frame ----------------
def scene_img(ln, lt, t, fi):
    typ = ln["scene"]["type"]
    img = ground(SCENE_BG[typ], t); SCN[typ](img, lt, t, ln, fi); return img
def frame_img(t, fi):
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    img = scene_img(ln, lt, t, fi)
    if i > 0 and lt < TR:
        prev = LINES[i - 1]; old = scene_img(prev, prev["_se"] - prev["_s"] + lt, t, fi)
        img = fabric_pull(old, img, lt / TR)
    img = img * WV
    caption(img, t)
    # running-stitch progress
    x1 = int(60 + 960 * min(1.0, t / total))
    for x in range(60, 1020, 28):
        col = CORAL if x < x1 else (120, 120, 110)
        cv2.line(img, (x * 4, 1884 * 4), ((x + 16) * 4, 1884 * 4), INK, 9 * 4 // 4 + 4, cv2.LINE_AA, 2)
        cv2.line(img, (x * 4, 1884 * 4), ((x + 16) * 4, 1884 * 4), col, 6, cv2.LINE_AA, 2)
    cv2.line(img, (x1 * 4, 1884 * 4), ((x1 + 30) * 4, 1878 * 4), (220, 224, 226), 8, cv2.LINE_AA, 2)
    cv2.circle(img, ((x1 + 26) * 4, 1879 * 4), 3 * 4, INK, 4, cv2.LINE_AA, 2)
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
        render(total, frame, work + "_audio.wav", out_path, crf=26); print(f"done {total:.1f}s")
