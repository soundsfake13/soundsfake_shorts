"""Day 94 — ATOMIC SILKSCREEN style (Olympus Mons, the tallest volcano we know, is on Mars).
A 1950s atomic-age sci-fi movie poster, screen-printed and brought to life:
- flat opaque inks only (midnight navy, Mars rust, deep rust, atomic tangerine, sunny yellow, mint, cream), every
  gradient made of Ben-Day HALFTONE dots on a fixed screen angle (sky: rust dots, then tangerine dots toward the
  horizon; shading on the volcano and on the Earth mountains is dot density);
- every shape gets a navy KEY outline printed slightly out of register (offset a few px), the whole sheet is
  multiplied by a cream paper grain and faint ink mottling, inside a cream poster border;
- Googie motifs: four-point sparkle stars that twinkle, atomic orbit ellipses with electrons, starbursts;
- props: an original finned retro rocket (cream body, rust nose and fins, mint band, porthole, flickering flame,
  puffy smoke trail), an original bubble-helmet spaceman (dark visor, no face) with a walk cycle, the shield volcano as a
  profile that grows, squashes to its true proportions, and a map view with contour rings and a simplified
  Arizona outline at the same scale, Everest-like peaks stacked as a wobbly tower, a road-grade sign;
- titles: Bowlby One, sheared italic like 50s sci-fi titles, yellow->tangerine fill with speed stripes in the lower
  half, thick navy outline and a rust block shadow; they ZOOM in from the distance with an overshoot; labels in
  Oswald Bold; captions Bowlby One caps on a navy tagline band (cream, active word yellow);
- cuts: ATOMIC IRIS — the new scene opens in a growing circle ringed with yellow and mint bands;
- progress: a dotted orbit line along the bottom with a tiny rocket at its head;
- ending: rocket-dashboard rotary knob whose boomerang pointer swings FAKE -> TRUE, orbit rings spin, starburst;
  dissolves back to the hook.
Music: original space-age exotica in F (walking bass, bongos, glockenspiel pings, vibrato organ pad), laser pews on cuts.
Usage: python3 engine/styles/day94_atomicsilkscreen.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

NAVY = (28, 27, 60); RUST = (196, 74, 46); DRUST = (128, 42, 38); TANG = (244, 140, 44); YEL = (247, 209, 80)
MINT = (98, 198, 180); CREAM = (243, 232, 206); SLATE = (84, 96, 150); PLUM = (82, 48, 92)
CAP_Y = 1620

def seq(lt, t0, d=0.5): return float(np.clip((lt - t0) / d, 0, 1))
def mix(a, b, u): return tuple(x + (y - x) * u for x, y in zip(a, b))

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)

# ---------------- halftone screen ----------------
def _screen(cell, ang):
    a = math.radians(ang); u = (XX * math.cos(a) + YY * math.sin(a)) / cell; v = (-XX * math.sin(a) + YY * math.cos(a)) / cell
    return np.sqrt((u - np.floor(u) - 0.5) ** 2 + (v - np.floor(v) - 0.5) ** 2) * cell
SCR = {"a": (_screen(13, 22), 13), "b": (_screen(11, 67), 11), "c": (_screen(9, 45), 9)}
def ht(val, s="a"):
    D, cell = SCR[s]
    return np.clip(cell * 0.74 * np.sqrt(np.clip(val, 0, 1)) - D + 0.5, 0, 1)
def htc(val, x0, y0, s="a"):
    """halftone for a crop whose top-left is (x0, y0) (val is crop-shaped)."""
    D, cell = SCR[s]; h, w = val.shape
    Dc = D[y0:y0 + h, x0:x0 + w]
    if Dc.shape != val.shape: return np.zeros_like(val)
    return np.clip(cell * 0.74 * np.sqrt(np.clip(val, 0, 1)) - Dc + 0.5, 0, 1)

# ---------------- ink helpers ----------------
def paint(img, m, col, a=1.0):
    m = m[..., None] * a if m.ndim == 2 else m
    img *= (1 - m); img += np.array(col, np.float32) * m

def shift(m, dx, dy):
    o = np.zeros_like(m); h, w = m.shape
    o[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)] = m[max(0, -dy):h - max(0, dy), max(0, -dx):w - max(0, dx)]
    return o

_K = {}
def kern(n):
    if n not in _K: _K[n] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))
    return _K[n]

def key(img, m, kw=7, off=(4, 3), a=1.0):
    """navy key outline around mask m, printed a little out of register."""
    ring = np.clip(cv2.dilate(m, kern(kw)) - cv2.erode(m, kern(3)), 0, 1)
    paint(img, shift(ring, *off), NAVY, a)

def pmask(pts, closed=True):
    m = np.zeros((H, W), np.uint8)
    p = np.round(np.array(pts, np.float64) * 4).astype(np.int32)
    cv2.fillPoly(m, [p], 255, cv2.LINE_AA, 2)
    return m.astype(np.float32) / 255

def cmask(cx, cy, r, ry=None):
    m = np.zeros((H, W), np.uint8)
    cv2.ellipse(m, (int(cx * 4), int(cy * 4)), (int(r * 4), int((ry or r) * 4)), 0, 0, 360, 255, -1, cv2.LINE_AA, 2)
    return m.astype(np.float32) / 255

def ink(img, m, col, kw=7, keyed=True, a=1.0):
    paint(img, m, col, a)
    if keyed: key(img, m, kw, a=a)

def sparkle(img, cx, cy, r, col=CREAM, a=1.0):
    if r < 1.5: return
    pts = []
    for k in range(8):
        ang = k * math.pi / 4; rr = r if k % 2 == 0 else r * 0.22
        pts.append((cx + rr * math.cos(ang), cy + rr * math.sin(ang)))
    x0, y0 = int(cx - r - 3), int(cy - r - 3); s = int(2 * r + 7)
    m = np.zeros((s, s), np.uint8)
    p = np.round((np.array(pts) - (x0, y0)) * 4).astype(np.int32)
    cv2.fillPoly(m, [p], 255, cv2.LINE_AA, 2)
    blend(img, x0, y0, col, m.astype(np.float32) / 255 * a)

def blend(img, x0, y0, rgb, a):
    h, w = a.shape; X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    aa = a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None]
    src = np.array(rgb, np.float32)[None, None] if isinstance(rgb, tuple) else rgb[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    reg = img[Y0:Y1, X0:X1]; reg[:] = reg * (1 - aa) + src * aa

def put(img, spr, cx, cy, s=1.0, ang=0.0, a=1.0):
    """spr: float32 RGBA (alpha 0..1). Places sprite centre at (cx, cy), scaled and rotated (deg, ccw)."""
    if a <= 0 or s <= 0.01: return
    h, w = spr.shape[:2]
    if abs(s - 1) < 1e-3 and abs(ang) < 1e-3:
        out = spr; bw, bh = w, h
    else:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, s)
        c = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float64) @ M.T
        bw, bh = int(c[:, 0].max() - c[:, 0].min()) + 2, int(c[:, 1].max() - c[:, 1].min()) + 2
        M[0, 2] += bw / 2 - w / 2; M[1, 2] += bh / 2 - h / 2
        out = cv2.warpAffine(spr, M, (bw, bh), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
    blend(img, int(cx - bw / 2), int(cy - bh / 2), out[..., :3], out[..., 3] * a)

# ---------------- type ----------------
FONTFILE = {"T": "BowlbyOne-Regular.ttf", "L": "Oswald-VF.ttf"}
_F = {}
def font(kind, s):
    s = max(8, int(s)); k = (kind, s)
    if k not in _F:
        f = ImageFont.truetype(f"{FONTS}/{FONTFILE[kind]}", s)
        if kind == "L": f.set_variation_by_axes([700])
        _F[k] = f
    return _F[k]

def gmask(txt, size, kind="T", track=0.0):
    f = font(kind, size); pad = int(size * 0.35) + 12
    widths = [f.getlength(c) for c in txt]; tw = int(sum(widths) + track * max(0, len(txt) - 1))
    im = Image.new("L", (tw + 2 * pad, int(size * 1.4) + 2 * pad), 0); d = ImageDraw.Draw(im); x = pad
    for c, cw in zip(txt, widths):
        d.text((x, pad + size * 1.02), c, font=f, fill=255, anchor="ls"); x += cw + track
    return np.asarray(im).astype(np.float32) / 255

_TS = {}
def title_sprite(txt, size, fill="stripe", shadow=RUST, shear=0.17):
    k = (txt, size, fill, shadow)
    if k in _TS: return _TS[k]
    m = gmask(txt, size, "T", size * 0.02)
    h, w = m.shape; ex = int(shear * h) + 4
    M = np.float32([[1, -shear, shear * h * 0.5 + ex / 2], [0, 1, 0]])
    m = cv2.warpAffine(m, M, (w + ex, h))
    ow = max(5, int(size * 0.075)) | 1
    out = cv2.dilate(m, kern(ow * 2 + 1)); out = cv2.GaussianBlur(out, (3, 3), 0)
    sd = shift(out, int(size * 0.07), int(size * 0.09))
    hh, ww = m.shape
    rgba = np.zeros((hh, ww, 4), np.float32)
    def lay(mask, col):
        cc = np.array(col, np.float32) if isinstance(col, tuple) else col
        rgba[..., :3] = rgba[..., :3] * (1 - mask[..., None]) + cc * mask[..., None]
        rgba[..., 3] = rgba[..., 3] + mask * (1 - rgba[..., 3])
    lay(sd, shadow); lay(out, NAVY)
    ys = np.where(m.max(1) > 0.5)[0]; y0, y1 = (ys[0], ys[-1]) if len(ys) else (0, hh)
    u = np.clip((np.arange(hh) - y0) / max(1, y1 - y0), 0, 1)[:, None, None]
    if fill == "stripe":
        col = np.array(YEL, np.float32) * (1 - u) + np.array(TANG, np.float32) * u
        rows = np.arange(hh)[:, None, None]
        gap = (u > 0.5) & (((rows - y0) // max(3, size // 22)) % 2 == 0)
        col = np.where(gap, np.array(RUST, np.float32), col)
        col = np.broadcast_to(col, (hh, ww, 3))
        lay(m, col)
    else:
        lay(m, fill)
        hl = np.clip(m - shift(m, 0, max(2, size // 30)), 0, 1) * 0.0
    rgba[..., 3] = np.clip(rgba[..., 3], 0, 1)
    _TS[k] = rgba
    return rgba

def title(img, txt, cx, cy, size, p=1.0, fill="stripe", maxw=980, shadow=RUST, a=1.0):
    """cy = visual centre. p 0..1: zooms in from the distance with an overshoot."""
    if p <= 0: return
    spr = title_sprite(txt, size, fill, shadow)
    s = 1.0
    if spr.shape[1] > maxw + 120: s = (maxw + 120) / spr.shape[1]
    s *= (0.15 + 0.85 * back(p, 2.2)) if p < 1 else 1.0
    put(img, spr, cx, cy, s, 0.0, a * min(1.0, p * 3))

_LS = {}
def label(img, txt, cx, cy, size, col=CREAM, plate=None, a=1.0, track=None):
    k = (txt, size, col, plate)
    if k not in _LS:
        m = gmask(txt, size, "L", size * 0.12 if track is None else track)
        ys = np.where(m.max(1) > 0.3)[0]; xs = np.where(m.max(0) > 0.3)[0]
        m = m[max(0, ys[0] - 10):ys[-1] + 11, max(0, xs[0] - 16):xs[-1] + 17]
        hh, ww = m.shape; rgba = np.zeros((hh, ww, 4), np.float32)
        if plate:
            rgba[..., :3] = plate; rgba[..., 3] = 1.0
            rgba[..., :3] = rgba[..., :3] * (1 - m[..., None]) + np.array(col, np.float32) * m[..., None]
        else:
            o = cv2.dilate(m, kern(7))
            rgba[..., :3] = np.array(NAVY, np.float32); rgba[..., 3] = o
            rgba[..., :3] = rgba[..., :3] * (1 - m[..., None]) + np.array(col, np.float32) * m[..., None]
        _LS[k] = rgba
    put(img, _LS[k], cx, cy, 1.0, 0.0, a)

# ---------------- sprites (PIL, 2x supersampled) ----------------
def _fin(im):
    a = np.asarray(im.resize((im.width // 2, im.height // 2), Image.LANCZOS)).astype(np.float32)
    a[..., 3] /= 255
    return a

def rocket_sprite(flame):
    S = 2; w, h = 150 * S, 470 * S; im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    cx = w / 2; L = 300 * S; top = 20 * S; R = 38 * S; ow = 5 * S
    def half(y):
        u = (y - top) / L
        if u < 0.42: return R * math.sin(math.pi / 2 * u / 0.42) ** 0.75
        if u < 0.85: return R
        return R * (1 - (u - 0.85) * 1.1)
    ys = np.linspace(top, top + L, 60)
    body = [(cx + half(y), y) for y in ys] + [(cx - half(y), y) for y in ys[::-1]]
    # flame
    fl = top + L - 4 * S; fh = (70 + 40 * flame) * S
    for col, k in ((TANG, 1.0), (YEL, 0.68), (CREAM, 0.38)):
        fw = 26 * S * k + 4 * S
        d.polygon([(cx - fw, fl), (cx + fw, fl), (cx + fw * 0.45, fl + fh * k * 0.55), (cx, fl + fh * k),
                   (cx - fw * 0.45, fl + fh * k * 0.55)], fill=col + (255,), outline=NAVY + (255,) if k == 1.0 else None,
                  width=ow if k == 1.0 else 0)
    # side fins
    fy0 = top + L * 0.62
    for sg in (-1, 1):
        d.polygon([(cx + sg * R * 0.9, fy0), (cx + sg * (R + 40 * S), top + L * 0.95), (cx + sg * (R + 40 * S), top + L * 1.08),
                   (cx + sg * R * 0.75, top + L * 0.97)], fill=RUST + (255,), outline=NAVY + (255,), width=ow)
    d.polygon(body, fill=CREAM + (255,), outline=NAVY + (255,), width=ow)
    # nose cone
    ny = top + L * 0.24
    nose = [(cx + half(y), y) for y in np.linspace(top, ny, 20)] + [(cx - half(y), y) for y in np.linspace(ny, top, 20)]
    d.polygon(nose, fill=RUST + (255,), outline=NAVY + (255,), width=ow)
    # mint band
    by = top + L * 0.66
    d.rectangle([cx - R + 3 * S, by, cx + R - 3 * S, by + 18 * S], fill=MINT + (255,))
    d.line([(cx - R + 3 * S, by), (cx + R - 3 * S, by)], fill=NAVY + (255,), width=3 * S)
    d.line([(cx - R + 3 * S, by + 18 * S), (cx + R - 3 * S, by + 18 * S)], fill=NAVY + (255,), width=3 * S)
    # body shade (right side) as halftone-ish dots
    for yy in range(int(top + L * 0.3), int(top + L * 0.9), 9 * S):
        for xx in range(int(cx + R * 0.35), int(cx + R - 4 * S), 9 * S):
            rr = 2.2 * S * (xx - cx) / R
            d.ellipse([xx - rr, yy - rr, xx + rr, yy + rr], fill=(200, 180, 160, 255))
    # porthole
    py = top + L * 0.43; pr = 17 * S
    d.ellipse([cx - pr, py - pr, cx + pr, py + pr], fill=NAVY + (255,))
    d.ellipse([cx - pr + 5 * S, py - pr + 5 * S, cx + pr - 5 * S, py + pr - 5 * S], fill=MINT + (255,))
    d.ellipse([cx - 6 * S, py - 9 * S, cx + 1 * S, py - 2 * S], fill=CREAM + (255,))
    # centre fin
    d.polygon([(cx - 6 * S, top + L * 0.8), (cx + 6 * S, top + L * 0.8), (cx + 6 * S, top + L * 1.08), (cx - 6 * S, top + L * 1.08)],
              fill=RUST + (255,), outline=NAVY + (255,), width=ow - 2 * S)
    return _fin(im)
ROCKET = [rocket_sprite(f) for f in (0.0, 0.5, 1.0)]
ROCK_CY = 0.40   # fraction of sprite height where the body centre sits (for placement)

def spaceman_sprite(phase):
    """phase: leg swing -1..1."""
    S = 2; w, h = 220 * S, 330 * S; im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    cx = w / 2; ow = 5 * S; NV = NAVY + (255,)
    hip = 215 * S
    def limb(p0, p1, col, th):
        d.line([p0, p1], fill=NV, width=th + 2 * ow); d.line([p0, p1], fill=col + (255,), width=th)
        for p in (p0, p1):
            d.ellipse([p[0] - th / 2, p[1] - th / 2, p[0] + th / 2, p[1] + th / 2], fill=col + (255,))
    # backpack
    d.rounded_rectangle([cx - 62 * S, 120 * S, cx - 20 * S, 215 * S], 12 * S, fill=TANG + (255,), outline=NV, width=ow)
    # legs
    for sg, ph in ((-1, phase), (1, -phase)):
        hx = cx + sg * 18 * S
        fx = hx + ph * 30 * S; fy = hip + 82 * S - abs(ph) * 6 * S
        limb((hx, hip), (fx, fy), CREAM, 30 * S)
        d.rounded_rectangle([fx - 22 * S + 8 * S, fy - 10 * S, fx + 22 * S + 8 * S, fy + 16 * S], 9 * S, fill=RUST + (255,), outline=NV, width=ow)
    # body
    d.rounded_rectangle([cx - 46 * S, 118 * S, cx + 46 * S, 232 * S], 30 * S, fill=CREAM + (255,), outline=NV, width=ow)
    d.rounded_rectangle([cx - 26 * S, 146 * S, cx + 26 * S, 186 * S], 7 * S, fill=MINT + (255,), outline=NV, width=4 * S)
    for k, col in enumerate((YEL, TANG, RUST)):
        x = cx - 14 * S + k * 14 * S; d.ellipse([x - 5 * S, 160 * S, x + 5 * S, 170 * S], fill=col + (255,))
    d.rectangle([cx - 46 * S, 200 * S, cx + 46 * S, 212 * S], fill=SLATE + (255,))
    # arms
    for sg, ph in ((-1, -phase), (1, phase)):
        sx = cx + sg * 40 * S
        limb((sx, 140 * S), (sx + sg * 18 * S + ph * 22 * S, 205 * S), CREAM, 26 * S)
        d.ellipse([sx + sg * 18 * S + ph * 22 * S - 15 * S, 196 * S, sx + sg * 18 * S + ph * 22 * S + 15 * S, 224 * S],
                  fill=MINT + (255,), outline=NV, width=4 * S)
    # helmet
    hy = 78 * S; hr = 58 * S
    d.line([(cx + 30 * S, hy - 40 * S), (cx + 46 * S, hy - 82 * S)], fill=NV, width=5 * S)
    d.ellipse([cx + 36 * S, hy - 94 * S, cx + 56 * S, hy - 74 * S], fill=YEL + (255,), outline=NV, width=4 * S)
    d.rounded_rectangle([cx - 40 * S, hy + 34 * S, cx + 40 * S, hy + 52 * S], 8 * S, fill=SLATE + (255,), outline=NV, width=ow)
    d.ellipse([cx - hr, hy - hr, cx + hr, hy + hr], fill=(190, 225, 222, 255), outline=NV, width=ow)
    d.ellipse([cx - hr + 14 * S, hy - hr + 18 * S, cx + hr - 14 * S, hy + hr - 12 * S], fill=NV)          # dark visor
    d.arc([cx - hr + 22 * S, hy - hr + 24 * S, cx + hr - 22 * S, hy + hr - 20 * S], 200, 250, fill=MINT + (255,), width=6 * S)
    d.ellipse([cx + 14 * S, hy - 30 * S, cx + 26 * S, hy - 18 * S], fill=CREAM + (255,))
    return _fin(im)
SPACEMAN = [spaceman_sprite(math.sin(k / 6 * 2 * math.pi)) for k in range(6)]
SPACEMAN_STAND = spaceman_sprite(0.0)

def everest_sprite(part="full"):
    """generic Earth peak (slate rock, cream snow), 300 x 354 px; part 'top' = upper half only."""
    S = 2; w, h = 320 * S, 372 * S; im = Image.new("RGBA", (w, h), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    ow = 5 * S; x0, y0, bw, bh = 10 * S, 9 * S, 300 * S, 354 * S
    U = [(0, 1), (0.16, 0.66), (0.27, 0.71), (0.43, 0.14), (0.5, 0), (0.57, 0.18), (0.66, 0.38), (0.75, 0.33), (1, 1)]
    if part == "top":
        # keep y <= 0.5 : intersect polygon with half-plane
        pts = []
        for (ax, ay), (bx, by) in zip(U, U[1:] + U[:1]):
            ina, inb = ay <= 0.5, by <= 0.5
            if ina: pts.append((ax, ay))
            if ina != inb:
                tt = (0.5 - ay) / (by - ay); pts.append((ax + (bx - ax) * tt, 0.5))
        U = pts
    P = [(x0 + u * bw, y0 + v * bh) for u, v in U]
    d.polygon(P, fill=SLATE + (255,))
    # shade: right faces darker via dots
    sh = Image.new("L", (w, h), 0); ds = ImageDraw.Draw(sh)
    for yy in range(0, h, 10 * S):
        for xx in range(0, w, 10 * S):
            u = (xx - x0) / bw; r = 3.2 * S * np.clip((u - 0.5) * 2.2, 0, 1)
            if r > 0.4: ds.ellipse([xx - r, yy - r, xx + r, yy + r], fill=255)
    mask = Image.new("L", (w, h), 0); ImageDraw.Draw(mask).polygon(P, fill=255)
    from PIL import ImageChops
    im.paste(Image.new("RGBA", (w, h), NAVY + (255,)), (0, 0), ImageChops.multiply(sh, mask))
    # snow cap
    snow = [(0.36, 0.30), (0.43, 0.14), (0.5, 0), (0.57, 0.18), (0.63, 0.31), (0.58, 0.27), (0.53, 0.35), (0.48, 0.26), (0.42, 0.34)]
    snowm = Image.new("L", (w, h), 0); ImageDraw.Draw(snowm).polygon([(x0 + u * bw, y0 + v * bh) for u, v in snow], fill=255)
    im.paste(Image.new("RGBA", (w, h), CREAM + (255,)), (0, 0), ImageChops.multiply(snowm, mask))
    d = ImageDraw.Draw(im); d.line(P + [P[0]], fill=NAVY + (255,), width=ow, joint="curve")
    a = _fin(im)
    if part == "top":
        ys = np.where(a[..., 3].max(1) > 0.01)[0]; a = a[: ys[-1] + 2]
    return a
EV_FULL = everest_sprite("full"); EV_TOP = everest_sprite("top")

# ---------------- backgrounds ----------------
rng0 = np.random.default_rng(94)
def sky(horizon=1400):
    img = np.zeros((H, W, 3), np.float32) + np.array(NAVY, np.float32)
    v1 = np.clip((YY - 260) / (horizon - 260), 0, 1) ** 1.3
    paint(img, ht(v1 * 0.85, "b"), PLUM)
    v2 = np.clip((YY - (horizon - 520)) / 520, 0, 1) ** 1.2
    paint(img, ht(v2 * 0.9, "a"), RUST)
    v3 = np.clip((YY - (horizon - 200)) / 200, 0, 1) ** 1.5
    paint(img, ht(v3 * 0.8, "c"), TANG)
    return img
STARS = [(rng0.uniform(60, 1020), rng0.uniform(120, 1000), rng0.uniform(5, 15), rng0.uniform(0, 6.28), rng0.uniform(1.5, 3.5))
         for _ in range(34)]
def stars(img, t, ymax=1000, a=1.0):
    for x, y, r, ph, sp in STARS:
        if y > ymax: continue
        k = 0.55 + 0.45 * math.sin(t * sp + ph)
        sparkle(img, x, y, r * k, YEL if r > 12 else CREAM, a)

GROUND_TEX = np.zeros((H, W, 3), np.float32) + np.array(RUST, np.float32)
_gn = cv2.GaussianBlur(rng0.normal(0, 1, (H // 8, W // 8)).astype(np.float32), (0, 0), 3)
_gn = cv2.resize(_gn, (W, H)); _gn = (_gn - _gn.min()) / (_gn.max() - _gn.min())
paint(GROUND_TEX, ht(0.12 + 0.35 * _gn, "c"), DRUST)

SKY = sky(1400); SKY_LOW = sky(1300)

def ground(img, y, curve=0.0, tilt=0.0, scroll=0.0):
    """flat Mars ground from y down (optionally a planet curve and a tilt); craters scroll for walking."""
    yb = y - curve * (1 - ((XX - W / 2) / (W / 2)) ** 2) + tilt * (XX - W / 2)
    m = np.clip(YY - yb + 0.5, 0, 1)
    img *= (1 - m[..., None]); img += GROUND_TEX * m[..., None]
    key(img, m, 7)
    return yb

# ---------------- volcano profile ----------------
def shape_u(u):
    au = np.abs(u)
    h = 0.16 + 0.84 * (1 - au ** 1.35)
    h = np.where(au > 0.92, h * np.clip((1 - au) / 0.08, 0, 1), h)
    h = h - 0.05 * np.clip(1 - (u / 0.07) ** 2, 0, 1)
    return np.clip(h, 0, 1)

def volcano(img, cx, gy, halfw, height, flows=True, shade=True, a=1.0):
    us = np.linspace(-1, 1, 161)
    hs = shape_u(us)
    pts = [(cx + u * halfw, gy - hh * height) for u, hh in zip(us, hs)] + [(cx + halfw, gy + 30), (cx - halfw, gy + 30)]
    m = pmask(pts)
    img *= (1 - m[..., None] * a); img += GROUND_TEX * m[..., None] * a
    if shade:
        v = np.clip((XX - cx) / halfw, 0, 1) * 0.85 + 0.12
        paint(img, ht(v, "a") * m, DRUST, a)
        # lit left flank: tangerine dots
        vl = np.clip((cx - XX) / halfw, 0, 1) * np.clip((gy - YY) / max(1, height), 0, 1) * 0.6
        paint(img, ht(vl, "b") * m, TANG, a)
    if flows and height > 80:
        for k, (du, wig) in enumerate(((-0.35, 0.03), (-0.6, -0.02), (0.25, 0.025), (0.5, -0.03), (-0.15, 0.02))):
            ps = []
            for s in np.linspace(0.08, 0.92, 24):
                u = np.sign(du) * (0.07 + s * abs(du) * 1.0) + wig * math.sin(s * 9 + k)
                ps.append((cx + u * halfw, gy - float(shape_u(np.array([u]))[0]) * height + 6))
            p = np.round(np.array(ps) * 4).astype(np.int32)
            cv2.polylines(img, [p], False, (DRUST if du > 0 else TANG), 4, cv2.LINE_AA, 2)
    # caldera rim
    if height > 60:
        cy = gy - height * 0.95
        cm = cmask(cx, cy + 2, halfw * 0.065, max(3, height * 0.035))
        paint(img, cm, NAVY, a)
    key(img, m, 7, a=a)
    return m

# ---------------- scenes ----------------
def wt(ln, k):
    k = min(k, ln["_w1"] - ln["_w0"] - 1); return words[ln["_w0"] + k][1] - ln["_s"]

def bez(p0, p1, p2, s):
    return ((1 - s) ** 2 * p0[0] + 2 * (1 - s) * s * p1[0] + s * s * p2[0],
            (1 - s) ** 2 * p0[1] + 2 * (1 - s) * s * p1[1] + s * s * p2[1])

def rocket(img, path, s, scale=0.8, t=0.0, smoke=True, trail_len=0.35):
    x, y = path(s); x2, y2 = path(min(1.0, s + 0.01)); x1, y1 = path(max(0.0, s - 0.01))
    ang = math.degrees(math.atan2(-(y2 - y1), x2 - x1)) - 90
    if smoke:
        for k in range(14):
            ss = s - 0.03 - k * trail_len / 14
            if ss < 0: break
            px, py = path(ss); r = (10 + k * 3.2) * scale * 1.2
            wob = 6 * math.sin(k * 1.7 + t * 3)
            m = np.zeros((int(2 * r + 20), int(2 * r + 20)), np.float32)
            cv2.circle(m, (int(r + 10), int(r + 10)), int(r), 1.0, -1, cv2.LINE_AA)
            o = np.clip(cv2.dilate(m, kern(7)) - m, 0, 1)
            al = 1 - k / 15
            blend(img, int(px - r - 10 + 3), int(py + wob - r - 10 + 3), NAVY, o * al)
            blend(img, int(px - r - 10), int(py + wob - r - 10), CREAM, m * al)
    spr = ROCKET[int(t * 18) % 3]
    # place so that the body centre is at (x, y)
    put(img, spr, x, y, scale, ang)

def iris_rings(img, cx, cy, r):
    for rr, col, th in ((r, YEL, 26), (r + 26, MINT, 18), (r + 44, NAVY, 8)):
        cv2.circle(img, (int(cx * 4), int(cy * 4)), int(rr * 4), col, th, cv2.LINE_AA, 2)

def sc_hook(img, ln, lt, t, dur):
    img[:] = SKY
    stars(img, t, 820)
    # Phobos
    pm = pmask([(130 + 40 * math.cos(a) * (1 + 0.12 * math.sin(3 * a)), 700 + 30 * math.sin(a)) for a in np.linspace(0, 6.28, 40)])
    ink(img, pm, MINT); paint(img, ht(np.clip((XX - 120) / 55, 0, 1) * 0.7, "c") * pm, SLATE)
    ground(img, 1420)
    volcano(img, 540, 1430, 820, 560 + 10 * math.sin(t * 1.3))
    path = lambda s: bez((-160, 1180), (540, 520), (1260, 1020), s)
    rocket(img, path, 0.30 + lt * 0.24, 0.62, t)
    title(img, "THE TALLEST", 540, 250, 118, 1.0, fill=CREAM)
    title(img, "VOLCANO", 540, 425, 196, 1.0)
    title(img, "IS ON MARS!", 540, 610, 132, 1.0, fill=MINT)

def sc_tease(img, ln, lt, t, dur):
    img[:] = SKY
    stars(img, t, 1000)
    yb = ground(img, 1330, tilt=-0.03)
    bob = 4 * math.sin(t * 5)
    put(img, SPACEMAN_STAND, 540, 1180 + bob, 1.25)
    for k, (x, y, s, d) in enumerate(((330, 930, 120, 0.25), (760, 880, 150, 0.6), (850, 1110, 90, 0.95), (250, 1150, 80, 1.3))):
        p = seq(lt, d, 0.35)
        if p > 0:
            spr = title_sprite("?", s, "stripe")
            put(img, spr, x, y + 6 * math.sin(t * 4 + k), (0.2 + 0.8 * back(p, 2.5)), 12 * math.sin(t * 2 + k))
    title(img, "WITHOUT EVEN", 540, 300, 120, seq(lt, 0.05, 0.35), fill=CREAM)
    title(img, "NOTICING?!", 540, 480, 170, seq(lt, 0.3, 0.35))

GY = 1420; KM = 38.0   # 22 km -> 836 px
def ruler(img, x, gy, top_km, cur_km, a=1.0):
    cv2.line(img, (int(x * 4), int(gy * 4)), (int(x * 4), int((gy - top_km * KM) * 4)), CREAM, 5, cv2.LINE_AA, 2)
    for k in range(0, int(top_km) + 1, 2):
        y = gy - k * KM; ln_ = 26 if k % 4 == 0 else 14
        cv2.line(img, (int(x * 4), int(y * 4)), (int((x - ln_) * 4), int(y * 4)), CREAM, 4, cv2.LINE_AA, 2)
        if k % 4 == 0 and k > 0: label(img, f"{k}", x - 58, y, 30, CREAM)
    if cur_km > 0:
        y = gy - cur_km * KM
        cv2.line(img, (int((x - 200) * 4), int(y * 4)), (int((x + 10) * 4), int(y * 4)), YEL, 6, cv2.LINE_AA, 2)

def sc_height(img, ln, lt, t, dur):
    img[:] = SKY
    stars(img, t, 560)
    ground(img, GY)
    r0, r1 = wt(ln, 4) - 0.3, wt(ln, 9) + 0.1
    g = eout(seq(lt, r0, max(0.5, r1 - r0)))
    km = 22 * g
    volcano(img, 420, GY + 10, 380, max(10, km * KM))
    ruler(img, 930, GY, 22, km)
    if g > 0:
        rk = lambda s: (1000, GY - 60 - s * (22 * KM - 30))
        rocket(img, rk, max(0.001, g), 0.42, t, trail_len=0.4)
    title(img, "OLYMPUS MONS", 540, 230, 118, seq(lt, max(0, wt(ln, 2) - 0.25), 0.35))
    if g > 0.02:
        title(img, f"{int(round(km))} KM", 540, 400, 150, min(1.0, g * 4) if g < 0.999 else 1.0, fill=CREAM)
    label(img, "HEIGHT", 930, GY + 60, 34, YEL)

def sc_everest(img, ln, lt, t, dur):
    img[:] = SKY
    stars(img, t, 480)
    ground(img, GY)
    volcano(img, 280, GY + 10, 260, 22 * KM, flows=False)
    label(img, "OLYMPUS MONS", 280, GY + 70, 34, CREAM)
    label(img, "EVEREST x 2.5", 790, GY + 70, 34, CREAM)
    evh = 8.85 * KM; drops = [0.0, 0.5, 1.0]
    base_y = GY
    for k, d0 in enumerate(drops):
        p = seq(lt, d0, 0.32)
        if p <= 0: continue
        spr = EV_FULL if k < 2 else EV_TOP
        sh, sw = spr.shape[:2]
        sc_ = evh / 354.0
        bottom = base_y - k * evh * 0.98
        cy = bottom - (sh / 2 - 9) * sc_ if k < 2 else bottom - evh * 0.98 * 0 - (sh / 2 - 9) * sc_ + 0
        if k == 2: cy = bottom - (sh - 9 * 2) / 2 * sc_ + 0
        fall = (1 - eout(p)) * -500
        land = seq(lt, d0 + 0.32, 0.5); wob = (1 - land) * 4 * math.sin(land * 18) if p >= 1 else 0
        put(img, spr, 790 + (k - 1) * 6, cy + fall, sc_, wob + (k - 1) * 1.2)
    if lt > 1.4:
        y = GY - 22 * KM
        for x in range(420, 650, 26):
            cv2.line(img, (x * 4, int(y * 4)), ((x + 14) * 4, int(y * 4)), YEL, 5, cv2.LINE_AA, 2)
    title(img, "2.5 EVERESTS", 540, 250, 124, seq(lt, max(0, wt(ln, 2) - 0.2), 0.35))

# simplified Arizona outline (x east, y south, 0..1 of 540 x 645 km)
AZ = [(0.02, 0.0), (1.0, 0.0), (1.0, 1.0), (0.42, 1.0), (0.03, 0.84), (0.06, 0.74), (0.0, 0.62), (0.05, 0.5),
      (0.03, 0.38), (-0.03, 0.27), (-0.01, 0.2), (0.02, 0.17)]
PXKM = 0.95
def sc_width(img, ln, lt, t, dur):
    img[:] = GROUND_TEX
    cx, cy = 540, 960; R = 300 * PXKM
    stars(img, t, 0)
    p = eout(seq(lt, 0.0, 0.8))
    # contour rings (outer escarpment first)
    for k in range(7, -1, -1):
        r = R * (k + 1) / 8 * (0.6 + 0.4 * p)
        u = k / 7
        m = cmask(cx, cy, r, r * 0.97)
        col = mix(YEL, RUST, u ** 0.8)
        paint(img, m, col)
        cv2.ellipse(img, (cx * 4, cy * 4), (int(r * 4), int(r * 0.97 * 4)), 0, 0, 360, NAVY, 5 if k == 7 else 3, cv2.LINE_AA, 2)
    sh = ht(np.clip((XX - cx) / R, 0, 1) * 0.6, "a") * cmask(cx, cy, R * (0.6 + 0.4 * p))
    paint(img, sh, DRUST, 0.5)
    for (dx, dy, rr) in ((0, 0, 30), (-18, 12, 22), (20, -10, 20), (6, 22, 16)):
        m = cmask(cx + dx, cy + dy, rr * (0.6 + 0.4 * p)); ink(img, m, NAVY if rr == 30 else PLUM, 5)
    label(img, "MAP VIEW / FROM ORBIT", 540, 420, 30, YEL, plate=NAVY)
    # dimension line
    dp = eout(seq(lt, wt(ln, 4) - 0.3, 0.45))
    if dp > 0:
        y = int(cy + R + 70); x0, x1 = cx - R * dp, cx + R * dp
        cv2.line(img, (int(x0 * 4), y * 4), (int(x1 * 4), y * 4), CREAM, 7, cv2.LINE_AA, 2)
        for xx, sg in ((x0, 1), (x1, -1)):
            cv2.fillPoly(img, [np.int32(np.array([(xx, y), (xx + sg * 26, y - 14), (xx + sg * 26, y + 14)]) * 4)], CREAM, cv2.LINE_AA, 2)
            cv2.line(img, (int(xx * 4), int((y - 40) * 4)), (int(xx * 4), int((y + 20) * 4)), CREAM, 4, cv2.LINE_AA, 2)
        label(img, "600 KM", cx, y + 52, 46, NAVY, plate=YEL, a=min(1, dp * 2))
    title(img, "600 KM WIDE", 540, 260, 132, seq(lt, max(0, wt(ln, 4) - 0.2), 0.35))
    # Arizona at the same scale
    ap = seq(lt, wt(ln, 9) - 0.35, 0.55)
    if ap > 0:
        aw, ah = 540 * PXKM, 645 * PXKM
        ox = cx - aw / 2 + (1 - eout(ap)) * 900; oy = cy - ah / 2
        pts = [(ox + u * aw, oy + v * ah) for u, v in AZ]
        m = pmask(pts)
        paint(img, ht(np.full((H, W), 0.3, np.float32), "b") * m, MINT, 0.85)
        ring = np.clip(cv2.dilate(m, kern(9)) - m, 0, 1)
        dash = ((((XX + YY) // 26) % 2) == 0).astype(np.float32)
        paint(img, ring * dash, CREAM)
        label(img, "ARIZONA", ox + aw * 0.55, oy + ah * 0.18, 44, NAVY, plate=CREAM)
        label(img, "SAME SCALE", ox + aw * 0.55, oy + ah * 0.18 + 52, 26, CREAM, plate=NAVY)

def grade_sign(img, cx, cy, s, p, t):
    if p <= 0: return
    sc_ = 0.2 + 0.8 * back(p, 2.0)
    r = 190 * sc_
    pts = [(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)]
    m = pmask(pts)
    paint(img, shift(m, 10, 12), NAVY, 0.6)
    ink(img, m, YEL, 9)
    inner = pmask([(cx, cy - r * 0.86), (cx + r * 0.86, cy), (cx, cy + r * 0.86), (cx - r * 0.86, cy)])
    ring = np.clip(inner - cv2.erode(inner, kern(7)), 0, 1); paint(img, ring, NAVY)
    if sc_ > 0.6:
        wedge = pmask([(cx - r * 0.5, cy + r * 0.28), (cx + r * 0.5, cy + r * 0.28), (cx + r * 0.5, cy + r * 0.1)])
        paint(img, wedge, NAVY)
        label(img, "5%", cx, cy - r * 0.15, int(70 * sc_), NAVY, plate=YEL)

def sc_slope(img, ln, lt, t, dur):
    img[:] = SKY_LOW
    stars(img, t, 900)
    gy = 1300
    ground(img, gy)
    sq = ease(seq(lt, 0.25, 1.1))
    halfw = 470 + 30 * sq
    true_h = 2 * halfw * 22 / 600
    hgt = 700 * (1 - sq) + true_h * sq
    volcano(img, 540, gy + 6, halfw, hgt, flows=sq < 0.5)
    if sq > 0.9:
        label(img, "REAL PROPORTIONS", 540, gy + 70, 36, YEL, plate=NAVY, a=seq(lt, 1.3, 0.3))
        cv2.line(img, (int((540 - halfw) * 4), (gy + 30) * 4), (int((540 + halfw) * 4), (gy + 30) * 4), CREAM, 4, cv2.LINE_AA, 2)
    title(img, "SO GENTLE", 540, 260, 150, seq(lt, max(0, wt(ln, 4) - 0.3), 0.35))
    grade_sign(img, 540, 760, 1.0, seq(lt, wt(ln, 6) - 0.2, 0.4), t)
    if lt > wt(ln, 9) - 0.15:
        title(img, "ONLY 5%", 540, 1110, 120, seq(lt, wt(ln, 9) - 0.15, 0.3), fill=CREAM)

def burst(img, cx, cy, r, n, col, ang=0.0, a=1.0):
    pts = []
    for k in range(2 * n):
        rr = r if k % 2 == 0 else r * 0.72
        th = ang + k * math.pi / n
        pts.append((cx + rr * math.cos(th), cy + rr * math.sin(th)))
    m = pmask(pts)
    paint(img, shift(m, 10, 12), NAVY, 0.55 * a)
    ink(img, m, col, 9, a=a)

def sc_plain(img, ln, lt, t, dur):
    img[:] = SKY
    stars(img, t, 1000)
    # very gently tilted ground with a planet curve, craters scroll past
    yb = ground(img, 1300, curve=40, tilt=-0.035)
    sp = 140
    for k in range(7):
        x = ((k * 230 - lt * sp) % 1610) - 260
        y = 1300 - 40 * (1 - ((x - W / 2) / (W / 2)) ** 2) - 0.035 * (x - W / 2) + 70 + (k % 3) * 70
        m = cmask(x, y, 46 + (k % 3) * 14, 12 + (k % 3) * 4)
        paint(img, m, DRUST)
        cv2.ellipse(img, (int(x * 4), int((y - 3) * 4)), (int((46 + (k % 3) * 14) * 4), int((12 + (k % 3) * 4) * 4)), 0, 180, 360, NAVY, 4, cv2.LINE_AA, 2)
    fx = 540; fy = 1300 - 40 + 0.0
    put(img, SPACEMAN[int(lt * 10) % 6], fx, fy - 178 + 4 * abs(math.sin(lt * 15.7)), 1.25, 2.0)
    title(img, "WHERE'S THE", 540, 290, 120, seq(lt, 0.05, 0.35), fill=CREAM)
    title(img, "MOUNTAIN?", 540, 470, 176, seq(lt, 0.3, 0.35))
    bp = seq(lt, wt(ln, 5) - 0.2, 0.35)
    if bp > 0:
        s = 0.2 + 0.8 * back(bp, 2.2)
        burst(img, 540, 765, 175 * s, 14, YEL, ang=t * 0.6)
        if s > 0.5:
            title(img, "YOU'RE", 540, 728, 74, 1.0, fill=CREAM, maxw=300)
            title(img, "ON IT!", 540, 808, 80, 1.0, maxw=300)

def click_at(ln): return wt(ln, 2) - 0.02

def sc_end(img, ln, lt, t, dur):
    img[:] = SKY
    stars(img, t, 1500)
    ca = click_at(ln); on = eout(seq(lt, ca, 0.35))
    cx, cy = 540, 960
    # dashboard panel
    pm = np.zeros((H, W), np.uint8)
    cv2.rectangle(pm, (90 * 4, 690 * 4), (990 * 4, 1330 * 4), 255, -1, cv2.LINE_AA, 2)
    pm = cv2.GaussianBlur(pm, (0, 0), 0.8).astype(np.float32) / 255
    paint(img, shift(pm, 12, 14), NAVY, 0.7)
    ink(img, pm, CREAM, 9)
    paint(img, ht(np.clip((YY - 700) / 640, 0, 1) * 0.35, "c") * pm, TANG, 0.6)
    for (rx, ry) in ((125, 725), (955, 725), (125, 1295), (955, 1295)):
        ink(img, cmask(rx, ry, 11), SLATE, 5)
    # orbit rings
    for k, tilt in enumerate((20, 80, 140)):
        cv2.ellipse(img, (cx * 4, cy * 4), (250 * 4, 80 * 4), tilt + t * 20, 0, 360, NAVY, 6, cv2.LINE_AA, 2)
        a = t * 3 + k * 2.1; th = math.radians(tilt + t * 20)
        ex, ey = 250 * math.cos(a), 80 * math.sin(a)
        ink(img, cmask(cx + ex * math.cos(th) - ey * math.sin(th), cy + ex * math.sin(th) + ey * math.cos(th), 13), RUST, 5)
    if on > 0:
        burst(img, cx, cy, 200 + 40 * on, 16, YEL, ang=t * 0.5, a=on)
    # knob
    ink(img, cmask(cx, cy, 130), MINT, 9)
    paint(img, ht(np.clip((XX - cx + YY - cy) / 260 + 0.3, 0, 1) * 0.6, "a") * cmask(cx, cy, 130), SLATE)
    ink(img, cmask(cx, cy, 70), CREAM, 7)
    ang = math.radians(-145 + 110 * on)   # pointer: up-left (FAKE) -> up-right (TRUE)
    tip = (cx + 190 * math.cos(ang), cy + 190 * math.sin(ang))
    pa = ang + math.pi / 2
    bm = pmask([(cx + 40 * math.cos(pa), cy + 40 * math.sin(pa)), tip, (cx - 40 * math.cos(pa), cy - 40 * math.sin(pa)),
                (cx - 30 * math.cos(ang), cy - 30 * math.sin(ang))])
    ink(img, bm, TANG, 7)
    ink(img, cmask(cx, cy, 24), RUST, 5)
    label(img, "FAKE", 250, 780, 60, CREAM if on < 0.5 else (170, 160, 150), plate=RUST if on < 0.5 else NAVY)
    label(img, "TRUE", 830, 780, 60, NAVY if on >= 0.5 else (90, 120, 110), plate=YEL if on >= 0.5 else CREAM)
    title(img, "SOUNDS FAKE?", 540, 290, 124, seq(lt, 0.0, 0.3) if lt > 0.02 else 1.0, fill=CREAM)
    title(img, "IT'S TRUE.", 540, 480, 170, seq(lt, ca - 0.1, 0.32))
    if lt > ca + 0.3:
        label(img, "FOLLOW FOR MORE", 540, 1420, 54, NAVY, plate=YEL, a=seq(lt, ca + 0.3, 0.3))

SCN = {"hook": sc_hook, "tease": sc_tease, "height": sc_height, "everest": sc_everest, "width": sc_width,
       "slope": sc_slope, "plain": sc_plain, "end": sc_end}

# ---------------- narration + music ----------------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32)
F2 = 87.31
def bass(at, semi, g=0.12, d=0.35):
    f = F2 * 2 ** (semi / 12); x = np.arange(int(d * SR)) / SR
    s = (np.sin(2 * np.pi * f * x) + 0.4 * np.sin(4 * np.pi * f * x)) * np.exp(-x * 7) * np.minimum(1, x / 0.006)
    place(music, at, s.astype(np.float32), g)
def glock(at, semi, g=0.05):
    f = F2 * 8 * 2 ** (semi / 12); x = np.arange(int(0.9 * SR)) / SR
    s = (np.sin(2 * np.pi * f * x) + 0.4 * np.sin(2 * np.pi * f * 2.76 * x) * np.exp(-x * 9) + 0.2 * np.sin(2 * np.pi * f * 5.4 * x) * np.exp(-x * 16)) * np.exp(-x * 4.5)
    place(music, at, s.astype(np.float32), g)
def bongo(at, hi=True, g=0.08):
    f = 420 if hi else 300; x = np.arange(int(0.18 * SR)) / SR
    s = np.sin(2 * np.pi * f * (1 + 0.3 * np.exp(-x * 40)) * x) * np.exp(-x * 26)
    s += np.random.default_rng(int(at * 997)).normal(0, 1, len(x)) * np.exp(-x * 90) * 0.15
    place(music, at, s.astype(np.float32), g)
def organ(t0, t1, semis, g=0.03):
    i0, i1 = int(t0 * SR), min(n, int(t1 * SR))
    if i1 <= i0: return
    x = np.arange(i1 - i0) / SR; s = np.zeros_like(x)
    vib = 1 + 0.006 * np.sin(2 * np.pi * 6 * x)
    for sm in semis:
        f = F2 * 4 * 2 ** (sm / 12)
        ph = 2 * np.pi * np.cumsum(f * vib) / SR
        s += np.sin(ph) + 0.25 * np.sin(2 * ph) + 0.1 * np.sin(3 * ph)
    env = np.minimum(1, x / 0.15) * np.minimum(1, (x[-1] - x + 1e-3) / 0.2)
    music[i0:i1] += (s * env * g / len(semis)).astype(np.float32)
def pew(at, g=0.06):
    x = np.arange(int(0.25 * SR)) / SR; ph = 2 * np.pi * np.cumsum(1800 * np.exp(-x * 12) + 200) / SR
    place(music, max(0, at - 0.04), (np.sign(np.sin(ph)) * 0.5 * np.exp(-x * 12)).astype(np.float32), g)
def thud(at, g=0.25):
    x = np.arange(int(0.4 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (55 + 50 * np.exp(-x * 25)) * x) * np.exp(-x * 9)).astype(np.float32), g)
def tick(at, g=0.04, f=2400):
    x = np.arange(int(0.03 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * f * x) * np.exp(-x * 200)).astype(np.float32), g)

PROG = [([0, 4, 7, 9], [0, 4, 7, 9]), ([-3, 0, 4, 7], [-3, 0, 2, 4]), ([2, 5, 9, 12], [2, 5, 7, 9]), ([-5, -1, 2, 5], [7, 5, 4, 2])]  # F6 Dm7 Gm7 C7
BPM = 116; BEAT = 60 / BPM; BAR = 4 * BEAT
MEL = [12, None, 16, 19, None, 21, 19, None]
for bi in range(int(total / BAR) + 1):
    ch, walk = PROG[bi % 4]; t0 = bi * BAR
    organ(t0, t0 + BAR, [c + 12 for c in ch[:3]], 0.03)
    for k in range(4):
        at = t0 + k * BEAT
        if at < total - 0.3:
            bass(at, walk[k] - 12 if walk[k] > 2 else walk[k], 0.13)
            bongo(at + BEAT * 0.5, True, 0.05); bongo(at + BEAT * 0.83, False, 0.04)
    for k, m_ in enumerate(MEL):
        at = t0 + k * BEAT / 2 + (0.06 if k % 2 else 0)
        if m_ is not None and at < total - 0.4:
            glock(at, m_ + (ch[0] if bi % 4 != 1 else -3) * 0 + (0 if bi % 2 == 0 else -2), 0.03)
hook_hit(music, 0.38); pew(0.03, 0.07)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]; typ = ln["scene"]["type"]
    if i > 0: whoosh(music, s0, 0.1, 0.3); pew(s0, 0.05)
    if typ == "height":
        r0, r1 = wt(ln, 4) - 0.3, wt(ln, 9) + 0.1; tt_ = s0 + r0
        while tt_ < s0 + r1: tick(tt_, 0.04, 2000 + 2000 * (tt_ - s0 - r0) / (r1 - r0)); tt_ += 0.07
        glock(s0 + r1, 24, 0.06)
    if typ == "everest":
        for d0 in (0.0, 0.5, 1.0): thud(s0 + d0 + 0.3, 0.3)
    if typ == "width": thud(s0 + wt(ln, 9) + 0.2, 0.2)
    if typ == "plain": glock(s0 + wt(ln, 5), 24, 0.06); glock(s0 + wt(ln, 5) + 0.1, 28, 0.05)
    if typ == "end":
        c = s0 + click_at(ln); tick(c, 0.14, 900); thud(c, 0.15)
        for j, sm in enumerate((0, 4, 7, 12, 16, 19, 24)): glock(c + j * 0.05, sm, 0.045)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.45)

# ---------------- captions / chrome ----------------
groups = caption_groups(words, 3)
_CW = {}
def cap_word(w, size, act):
    k = (w, size, act)
    if k not in _CW:
        m = gmask(w, size, "T", 1)
        ys = np.where(m.max(1) > 0.1)[0]; xs = np.where(m.max(0) > 0.1)[0]
        m = m[ys[0] - 10:ys[-1] + 11, xs[0] - 10:xs[-1] + 11]
        o = cv2.dilate(m, kern(9)); sd = shift(o, 4, 5)
        rgba = np.zeros(m.shape + (4,), np.float32)
        rgba[..., :3] = np.array(RUST if act else NAVY, np.float32)[None, None] * sd[..., None]
        rgba[..., 3] = sd
        rgba[..., :3] = rgba[..., :3] * (1 - o[..., None]) + np.array(NAVY, np.float32) * o[..., None]; rgba[..., 3] = np.maximum(rgba[..., 3], o)
        rgba[..., :3] = rgba[..., :3] * (1 - m[..., None]) + np.array(YEL if act else CREAM, np.float32) * m[..., None]
        _CW[k] = rgba
    return _CW[k]

BAND = np.zeros((H, W), np.uint8)
cv2.rectangle(BAND, (44 * 4, 1552 * 4), (1036 * 4, 1690 * 4), 255, -1, cv2.LINE_AA, 2)
BAND = BAND.astype(np.float32) / 255
BAND_RING = np.clip(cv2.erode(BAND, kern(9)) - cv2.erode(BAND, kern(15)), 0, 1)

def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    paint(img, shift(BAND, 8, 9), NAVY, 0.5)
    paint(img, BAND, NAVY, 0.94); paint(img, BAND_RING, TANG, 0.9)
    if g is None: return
    ws = [words[i][0].upper() for i in g]; size = 70
    def width(sz): return sum(cap_word(w, sz, False).shape[1] - 20 for w in ws) + 24 * (len(ws) - 1)
    while width(size) > 930 and size > 44: size -= 4
    x = (W - width(size)) / 2
    for i, w in zip(g, ws):
        act = words[i][1] <= t < words[i][2]
        spr = cap_word(w, size, act); sw = spr.shape[1] - 20
        put(img, spr, x + sw / 2, CAP_Y + (-4 if act else 0), 1.0)
        x += sw + 24

def progress(img, t):
    y = 1862; x0, x1 = 80, W - 80; px = x0 + (x1 - x0) * min(1, t / total)
    for x in range(x0, x1 + 1, 22):
        on = x <= px
        cv2.circle(img, (x * 4, y * 4), (6 if on else 4) * 4, YEL if on else CREAM, -1, cv2.LINE_AA, 2)
    spr = ROCKET[int(t * 18) % 3]
    put(img, spr, px + 18, y, 0.2, 90)

# poster border + paper
BORDER = np.ones((H, W), np.float32)
BORDER[22:H - 22, 22:W - 22] = 0
INNER = np.zeros((H, W), np.float32); cv2.rectangle(INNER, (22, 22), (W - 23, H - 23), 1.0, 4)
_pn = np.random.default_rng(7).normal(0, 1, (H, W)).astype(np.float32)
_mo = cv2.resize(cv2.GaussianBlur(np.random.default_rng(8).normal(0, 1, (H // 16, W // 16)).astype(np.float32), (0, 0), 2), (W, H))
PAPER = (1 + 0.025 * _pn + 0.03 * _mo / (np.abs(_mo).max() + 1e-6))[..., None].astype(np.float32)

_PREV = {}
def scene_img(i, lt, t):
    ln = spec["lines"][i]; dur = ln["_se"] - ln["_s"]
    img = np.empty((H, W, 3), np.float32)
    SCN[ln["scene"]["type"]](img, ln, lt, t, dur)
    return img

IRIS = 0.34
def frame_img(t, fi):
    lines = spec["lines"]; ln = active_line(spec, t, lead=0.0) or lines[0]; i = lines.index(ln)
    lt = max(0.0, t - ln["_s"]) if i else t
    img = scene_img(i, lt, t)
    if i > 0 and lt < IRIS:
        if i not in _PREV:
            pl = lines[i - 1]; _PREV.clear(); _PREV[i] = scene_img(i - 1, pl["_se"] - pl["_s"] - 0.01, ln["_s"] - 0.01)
        cx, cy = 540, 900; r = 1250 * eout(lt / IRIS)
        m = cmask(cx, cy, max(1, r))[..., None]
        img = _PREV[i] * (1 - m) + img * m
        iris_rings(img, cx, cy, r)
    caption(img, t)
    progress(img, t)
    paint(img, BORDER, CREAM); paint(img, INNER, NAVY)
    img *= PAPER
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
