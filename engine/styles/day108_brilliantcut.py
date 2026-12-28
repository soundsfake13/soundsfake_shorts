"""Day 108 — BRILLIANT-CUT style (scientists squeezed peanut butter into diamond to mimic Earth's mantle).
A jeweller's vault at night, unlike every earlier look:
- grounds: deep midnight VELVET (fine nap noise, a soft display spotlight that breathes) alternating with polished
  black ONYX full of faint low-poly facet reflections;
- hero: a procedurally drawn ROUND BRILLIANT diamond (top view: table, 8 stars, 8 kites, 16 upper-girdle facets) whose
  facets flash as it turns, some throwing SPECTRAL FIRE (rainbow), with four-point glints and an ice halo; a side-view
  brilliant is used for the diamond-anvil press (two stones culet to culet);
- type: Cinzel Black with a METALLIC gradient fill (platinum ice for diamond words, warm gold for peanut words),
  Jost Bold labels on dark velvet pills with platinum rims;
- cuts: a FACET-SHATTER wipe (low-poly triangles flip to the next scene in a sweep with bright edges);
- extra props: glass peanut-butter jar (plain label), carbon element plate, pressure gauge with rolling counter,
  steel millimetre ruler, Earth cross-section;
- captions: velvet pill with platinum rim, white Jost, active word on a gold chip; progress: a platinum hairline with
  a tiny brilliant at its head;
- ending: a velvet slider whose knob is a brilliant that glides FAKE -> TRUE, the track filling with spectral fire.
Music: original crystalline bed in E minor (celesta/glass bells, soft pad, sub pulse), pressure riser, chimes, crack.
Usage: python3 engine/styles/day108_brilliantcut.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys, colorsys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

NAVY = (12, 16, 38); NAVY_S = (44, 58, 110); ONYX = (8, 9, 13); ICE = (214, 232, 255); WHITE = (250, 252, 255)
STEEL = (52, 64, 96); STEEL_D = (24, 30, 52); GOLD = (232, 188, 108); GOLD_D = (168, 112, 48); PB = (178, 112, 50)
PB_L = (222, 160, 88); PLAT = (176, 186, 206); ROSE = (236, 92, 110); CAP_Y = 1620

FONTFILE = {"C": ("Cinzel[wght].ttf", 900), "J": ("Jost-VF.ttf", 700), "j": ("Jost-VF.ttf", 500)}
_F = {}
def font(kind, s):
    k = (kind, int(s))
    if k not in _F:
        fn, wg = FONTFILE[kind]; f = ImageFont.truetype(os.path.join(FONTS, fn), int(s))
        try: f.set_variation_by_axes([wg])
        except Exception: pass
        _F[k] = f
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

# ---------------- anti-aliased drawing on the float frame ----------------
def _region(pts, pad):
    P = np.asarray(pts, np.float32).reshape(-1, 2)
    x0 = int(max(0, P[:, 0].min() - pad)); y0 = int(max(0, P[:, 1].min() - pad))
    x1 = int(min(W, P[:, 0].max() + pad + 1)); y1 = int(min(H, P[:, 1].max() + pad + 1))
    return P, x0, y0, x1, y1
def _blend(img, x0, y0, m, col, a):
    h, w = m.shape; reg = img[y0:y0 + h, x0:x0 + w]
    mm = (m.astype(np.float32) * (a / 255.0))[..., None]
    reg[:] = reg * (1 - mm) + np.array(col, np.float32) * mm
def stroke(img, pts, col, w, a=1.0, closed=False):
    if a <= 0.01 or len(pts) < 2: return
    P, x0, y0, x1, y1 = _region(pts, w)
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    Q = np.round((P - [x0, y0]) * 4).astype(np.int32)
    cv2.polylines(m, [Q], closed, 255, max(1, int(round(w))), cv2.LINE_AA, 2)
    _blend(img, x0, y0, m, col, a)
def disc(img, x, y, r, col, a=1.0):
    if a <= 0.01 or r <= 0.5: return
    _, x0, y0, x1, y1 = _region([(x, y)], r + 2)
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.circle(m, (int(round((x - x0) * 4)), int(round((y - y0) * 4))), int(r * 4), 255, -1, cv2.LINE_AA, 2)
    _blend(img, x0, y0, m, col, a)
def ring(img, x, y, r, col, w, a=1.0, a0=0, a1=360):
    _, x0, y0, x1, y1 = _region([(x, y)], r + w)
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.ellipse(m, (int(round((x - x0) * 4)), int(round((y - y0) * 4))), (int(r * 4), int(r * 4)), 0, a0, a1, 255, max(1, int(w)), cv2.LINE_AA, 2)
    _blend(img, x0, y0, m, col, a)
def poly(img, pts, col, a=1.0):
    if a <= 0.01: return
    P, x0, y0, x1, y1 = _region(pts, 2)
    if x1 <= x0 or y1 <= y0: return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], 255, cv2.LINE_AA, 2)
    _blend(img, x0, y0, m, col, a)
def mix(c, d, u): return tuple(c[i] + (d[i] - c[i]) * u for i in range(3))
def hue(h, s=0.75, v=1.0): return tuple(255 * c for c in colorsys.hsv_to_rgb(h % 1.0, s, v))

# ---------------- sprites ----------------
def finish(im, w, h, shadow=True, off=(0, 10), blur=10, dark=0.5, shc=(0, 0, 6)):
    a = np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32)
    rgb, al = a[..., :3], a[..., 3] / 255
    if shadow:
        ox, oy = off; sh = np.zeros_like(al)
        sh[oy:, ox:] = al[:h - oy, :w - ox] if ox else al[:h - oy, :]
        sh = cv2.GaussianBlur(sh, (0, 0), blur) * dark
        na = al + sh * (1 - al)
        rgb = (rgb * al[..., None] + np.array(shc, np.float32) * (sh * (1 - al))[..., None]) / np.maximum(na[..., None], 1e-3)
        al = na
    return (rgb, al)
def canvas(w, h, S=2):
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0)); return im, ImageDraw.Draw(im)
def put(img, spr, cx, cy, a=1.0, sc=1.0, rot=0.0):
    rgb, al = spr[0], spr[1]
    if a <= 0.01 or sc <= 0.02: return
    if sc != 1.0 or rot:
        hh, ww = al.shape
        M = cv2.getRotationMatrix2D((ww / 2, hh / 2), rot, sc)
        nw, nh = int(ww * max(sc, 1.0) * 1.05 + 20), int(hh * max(sc, 1.0) * 1.05 + 20)
        M[0, 2] += (nw - ww) / 2; M[1, 2] += (nh - hh) / 2
        rgb = cv2.warpAffine(rgb, M, (nw, nh), flags=cv2.INTER_LINEAR); al = cv2.warpAffine(al, M, (nw, nh), flags=cv2.INTER_LINEAR)
    hh, ww = al.shape; x0 = int(round(cx - ww / 2)); y0 = int(round(cy - hh / 2))
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + ww), min(H, y0 + hh)
    if X1 <= X0 or Y1 <= Y0: return
    sl = (slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0)); reg = img[Y0:Y1, X0:X1]
    aa = al[sl][..., None] * a
    reg[:] = reg * (1 - aa) + rgb[sl] * aa
def add_light(img, spr_a, cx, cy, col, a=1.0, sc=1.0):
    """Additive light sprite (float alpha map)."""
    if a <= 0.01: return
    m = spr_a
    if sc != 1.0: m = cv2.resize(m, None, fx=sc, fy=sc, interpolation=cv2.INTER_LINEAR)
    hh, ww = m.shape; x0 = int(round(cx - ww / 2)); y0 = int(round(cy - hh / 2))
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + ww), min(H, y0 + hh)
    if X1 <= X0 or Y1 <= Y0: return
    img[Y0:Y1, X0:X1] += m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0][..., None] * np.array(col, np.float32) * a

_SP = {}
def glint_spr(r):
    key = ("glint", r)
    if key not in _SP:
        n = int(r * 2 + 1); y, x = np.mgrid[0:n, 0:n].astype(np.float32) - r
        d = np.sqrt(x * x + y * y) / r
        star = np.exp(-np.abs(x) / (r * 0.035)) * np.exp(-np.abs(y) / (r * 0.5)) + np.exp(-np.abs(y) / (r * 0.035)) * np.exp(-np.abs(x) / (r * 0.5))
        core = np.exp(-d * d * 30)
        _SP[key] = np.clip(star * 0.9 + core, 0, 1.5) * np.clip(1 - d, 0, 1)
    return _SP[key]
def halo_spr(r):
    key = ("halo", r)
    if key not in _SP:
        n = int(r * 2 + 1); y, x = np.mgrid[0:n, 0:n].astype(np.float32) - r
        _SP[key] = np.exp(-(x * x + y * y) / (2 * (r * 0.42) ** 2))
    return _SP[key]
def glint(img, x, y, r, a=1.0, col=WHITE):
    add_light(img, glint_spr(int(r)), x, y, col, a)

def metal_spr(txt, size, kind="ice", maxw=1000, font_kind="C"):
    key = ("metal", txt, size, kind, maxw, font_kind)
    if key in _SP: return _SP[key]
    s = size
    while font(font_kind, s).getlength(txt) > maxw and s > 30: s -= 2
    f = font(font_kind, s * 2); tw = f.getlength(txt) / 2
    w, h = int(tw + 60), int(s * 1.6); S = 2
    m = Image.new("L", (w * S, h * S), 0); ImageDraw.Draw(m).text((w * S / 2, h * S / 2 + s * 0.06 * S), txt, font=f, fill=255, anchor="mm")
    m = np.asarray(m.resize((w, h), Image.LANCZOS)).astype(np.float32) / 255
    yy = np.linspace(0, 1, h)[:, None] * np.ones((1, w)); xx = np.ones((h, 1)) * np.linspace(0, 1, w)[None, :]
    if kind == "gold": c0, c1, c2 = np.array((255, 244, 214)), np.array(GOLD), np.array(GOLD_D)
    else: c0, c1, c2 = np.array((255, 255, 255)), np.array(ICE), np.array((120, 150, 200))
    u = np.clip((yy - 0.28) / 0.5, 0, 1)[..., None]
    rgb = np.where(u < 0.5, c0 + (c1 - c0) * (u * 2), c1 + (c2 - c1) * ((u - 0.5) * 2))
    band = np.exp(-((yy - 0.55 + 0.25 * (xx - 0.5)) / 0.04) ** 2)[..., None]   # bright reflected horizon
    rgb = rgb + band * 70
    # dark rim + drop shadow
    rim = cv2.dilate(m, np.ones((5, 5), np.uint8)); sh = cv2.GaussianBlur(rim, (0, 0), 9) * 0.75
    sh = np.roll(sh, 8, axis=0)
    al = np.maximum(np.maximum(rim, sh), m)
    out = np.array((6, 8, 20), np.float32) * np.ones((h, w, 3)) * (1 - m[..., None]) + rgb * m[..., None]
    _SP[key] = (np.clip(out, 0, 255).astype(np.float32), al.astype(np.float32))
    return _SP[key]
def metal(img, txt, size, cy, lt, at, kind="ice", cx=540, maxw=1000, fk="C"):
    if at > -1 and lt < at: return
    u = seq(lt, at, 0.42) if at > -1 else 1.0
    put(img, metal_spr(txt, size, kind, maxw, fk), cx, cy + (1 - eout(u)) * 50, a=min(1, u * 3), sc=1.12 - 0.12 * eout(u))
def pill_spr(txt, size, fg=WHITE, bg=(14, 18, 40), rim=PLAT, maxw=960, kind="J"):
    key = ("pill", txt, size, fg, bg, rim, maxw, kind)
    if key in _SP: return _SP[key]
    s = size
    while font(kind, s).getlength(txt) > maxw - s and s > 26: s -= 2
    tw = font(kind, s).getlength(txt); bw = int(tw + s * 1.1); bh = int(s * 1.5); pad = 20; w, h = bw + 2 * pad, bh + 2 * pad
    S = 2; im, d = canvas(w, h, S)
    d.rounded_rectangle([(pad * S, pad * S), ((pad + bw) * S, (pad + bh) * S)], radius=int(bh * 0.5 * S), fill=bg + (240,), outline=rim + (255,), width=int(3 * S))
    d.text(((pad + bw / 2) * S, (pad + bh / 2) * S), txt, font=font(kind, s * S), fill=fg + (255,), anchor="mm")
    _SP[key] = finish(im, w, h, off=(0, 6), blur=6, dark=0.5)
    return _SP[key]
def pill(img, txt, x, y, lt, at, size=48, **k):
    if at > -1 and lt < at: return
    u = seq(lt, at, 0.3) if at > -1 else 1.0
    put(img, pill_spr(txt, size, **k), x, y, a=min(1, u * 3), sc=back(u, 2.2))

# ---------------- the brilliant (top view) ----------------
def facet_col(seed, th, phase, base=1.0):
    v = 0.5 + 0.5 * math.sin(th * 3.0 + phase * 2.2 + seed * 6.283)
    v2 = 0.5 + 0.5 * math.sin(th * 5.0 - phase * 1.3 + seed * 11.0)
    b = 0.55 * v + 0.45 * v2
    col = mix((14, 18, 36), ICE, b ** 1.7)
    if int(seed * 97) % 4 == 0:   # spectral fire
        col = mix(col, hue(th / 6.283 + phase * 0.15 + seed, 0.6, 1.0), 0.5 * b * b)
    fl = max(0.0, b - 0.78) / 0.22
    col = mix(col, WHITE, fl)
    return tuple(c * base for c in col), fl
def brilliant(img, cx, cy, R, rot=0.0, phase=0.0, a=1.0, glints=True, halo=True):
    if R < 2 or a <= 0.01: return
    if halo: add_light(img, halo_spr(int(R * 1.5)), cx, cy, (60, 90, 150), 0.55 * a)
    T, S_, G = 0.53, 0.78, 1.0
    def P(r, ang): return (cx + R * r * math.cos(ang + rot), cy + R * r * math.sin(ang + rot))
    tab = [P(T, math.pi * 2 * k / 8) for k in range(8)]
    star = [P(S_ * 0.98, math.pi * 2 * (k + 0.5) / 8) for k in range(8)]
    gird = [P(G, math.pi * 2 * k / 16) for k in range(16)]
    disc(img, cx, cy, R * 1.01, (10, 12, 26), a)
    facets = []
    for k in range(8):   # kites: table vertex, star k-1, girdle main, star k
        facets.append(([tab[k], star[k - 1], gird[2 * k], star[k]], 0.1 + k * 0.071, math.pi * 2 * k / 8))
    for k in range(8):   # star facets
        facets.append(([tab[k], tab[(k + 1) % 8], star[k]], 0.37 + k * 0.053, math.pi * 2 * (k + 0.5) / 8))
    for k in range(8):   # upper-girdle halves
        facets.append(([star[k], gird[2 * k], gird[2 * k + 1]], 0.61 + k * 0.037, math.pi * 2 * (k + 0.25) / 8))
        facets.append(([star[k], gird[2 * k + 1], gird[(2 * k + 2) % 16]], 0.83 + k * 0.029, math.pi * 2 * (k + 0.75) / 8))
    flashes = []
    for pts, seed, th in facets:
        col, fl = facet_col(seed, th + rot, phase)
        poly(img, pts, col, a)
        if fl > 0.4: flashes.append((pts, fl))
    # table with pavilion reflection
    tc, _ = facet_col(0.5, rot, phase * 0.7, 0.95); tc = mix(tc, (150, 175, 220), 0.35); poly(img, tab, tc, a)
    inner = [P(T * 0.62, math.pi * 2 * (k + 0.5) / 8 + phase * 0.05) for k in range(8)]
    poly(img, inner, mix(tc, (40, 52, 90), 0.4), a * 0.8)
    for k in range(8):
        stroke(img, [(cx, cy), inner[k]], (150, 175, 220), 1.6, a * 0.35)
    for k in range(8):
        stroke(img, [inner[k], tab[k]], (170, 195, 235), 1.6, a * 0.3)
    lw = max(1.2, R / 140)
    for pts, _, _ in facets: stroke(img, pts, (235, 244, 255), lw, a * 0.55, closed=True)
    stroke(img, tab, (240, 248, 255), lw * 1.3, a * 0.8, closed=True)
    ring(img, cx, cy, R, (200, 215, 240), max(2, R / 70), a * 0.9)
    if glints:
        for pts, fl in flashes[:3]:
            x = sum(p[0] for p in pts) / len(pts); y = sum(p[1] for p in pts) / len(pts)
            glint(img, x, y, R * 0.45, a * min(1, fl) * 0.8)
        gp = P(0.82, -2.2 + 0.4 * math.sin(phase))
        glint(img, gp[0], gp[1], R * 0.6, a * (0.5 + 0.5 * math.sin(phase * 3.1)) ** 2)

# ---------------- the brilliant (side view, for the press) ----------------
def brilliant_side(img, cx, cy, R, phase=0.0, flip=False, a=1.0, crack=0.0):
    sgn = -1 if flip else 1
    angs = np.linspace(-math.pi / 2, math.pi / 2, 9)
    gx = [cx + R * math.sin(q) for q in angs]; tx = [cx + 0.56 * R * math.sin(q) for q in angs]
    ty = cy - sgn * 0.34 * R; cu = cy + sgn * 0.9 * R; cw = 0.05 * R
    for j in range(8):    # crown
        pts = [(tx[j], ty), (tx[j + 1], ty), (gx[j + 1], cy), (gx[j], cy)]
        col, _ = facet_col(0.13 + j * 0.091, j * 0.7, phase); poly(img, pts, col, a)
        stroke(img, pts, (230, 240, 255), 1.6, a * 0.5, closed=True)
    for j in range(8):    # pavilion
        q0 = cx + (gx[j] - cx) * 0.06; q1 = cx + (gx[j + 1] - cx) * 0.06
        pts = [(gx[j], cy), (gx[j + 1], cy), (q1, cu), (q0, cu)]
        col, _ = facet_col(0.57 + j * 0.067, -j * 0.9, phase * 1.1, 0.85); poly(img, pts, col, a)
        stroke(img, pts, (230, 240, 255), 1.6, a * 0.5, closed=True)
    stroke(img, [(tx[0], ty), (tx[-1], ty)], WHITE, 3, a * 0.9)
    stroke(img, [(gx[0] - 2, cy), (gx[-1] + 2, cy)], (220, 232, 255), 5, a)
    if crack > 0:
        rng = np.random.default_rng(7 if flip else 3)
        for k in range(4):
            x, y = cx + rng.uniform(-0.1, 0.1) * R, cu - sgn * 4; pts = [(x, y)]
            ang = -math.pi / 2 * sgn + rng.uniform(-0.9, 0.9)
            for s_ in range(6):
                ang += rng.uniform(-0.5, 0.5); L = R * 0.12 * crack
                x += L * math.cos(ang); y += L * math.sin(ang); pts.append((x, y))
            stroke(img, pts, WHITE, 3, a * min(1, crack * 2))
    glint(img, cx - 0.35 * R, ty + sgn * 0.12 * R, R * 0.5, a * (0.5 + 0.5 * math.sin(phase * 2.7)) ** 3)
def press_plate(img, cx, y, w=520, h=56, top=True):
    y0, y1 = (y - h, y) if top else (y, y + h)
    poly(img, [(cx - w / 2, y0), (cx + w / 2, y0), (cx + w / 2, y1), (cx - w / 2, y1)], (40, 46, 64))
    stroke(img, [(cx - w / 2, y0 + 3), (cx + w / 2, y0 + 3)], (120, 132, 160), 3)
    stroke(img, [(cx - w / 2, y1 - 2), (cx + w / 2, y1 - 2)], (14, 16, 26), 4)
    for bx in (cx - w / 2 + 34, cx + w / 2 - 34):
        disc(img, bx, (y0 + y1) / 2, 13, (150, 160, 184)); disc(img, bx - 3, (y0 + y1) / 2 - 3, 5, (220, 228, 240))
    poly(img, [(cx - w / 2 - 40, y0 if top else y1), (cx - w / 2, y0 if top else y1), (cx - w / 2, -50 if top else H + 50), (cx - w / 2 - 40, -50 if top else H + 50)], (28, 32, 48))
def anvils(img, gap, t, blob=1.0, squash=0.0, crack=0.0, gem=0.0, R=230, cyc=1045, shake=0.0):
    dx = shake * math.sin(t * 90); dy = shake * math.cos(t * 77)
    cxx = 540 + dx; cy0 = cyc + dy
    cyT = cy0 - gap / 2 - 0.9 * R; cyB = cy0 + gap / 2 + 0.9 * R
    press_plate(img, cxx, cyT - 0.34 * R, top=True); press_plate(img, cxx, cyB + 0.34 * R, top=False)
    stroke(img, [(cxx - 320, cyT - 0.34 * R - 56), (cxx - 320, cyB + 0.34 * R + 56)], (28, 32, 48), 40)
    if blob > 0.01:
        rw = (0.12 * R + squash * 0.22 * R); rh = max(6, gap / 2 * 0.95)
        poly(img, [(cxx + rw * math.cos(q) * (1 + 0.05 * math.sin(q * 5 + t * 3)), cy0 + rh * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 40)], PB, blob)
        poly(img, [(cxx - rw * 0.3 + rw * 0.35 * math.cos(q), cy0 - rh * 0.3 + rh * 0.25 * math.sin(q)) for q in np.linspace(0, 2 * math.pi, 24)], PB_L, blob * 0.8)
    if gem > 0.01:
        brilliant(img, cxx, cy0, 28 * gem, rot=t * 0.8, phase=t * 3, glints=False, halo=False)
        glint(img, cxx, cy0, 130 * gem, gem)
    brilliant_side(img, cxx, cyT, R, phase=t * 1.1, crack=crack)
    brilliant_side(img, cxx, cyB, R, phase=t * 1.1 + 2, flip=True, crack=crack * 0.7)

# ---------------- props ----------------
def jar_spr():
    if "jar" in _SP: return _SP["jar"]
    w, h, S = 300, 400, 2; im, d = canvas(w, h, S)
    def R_(a, b, c, e): return [(a * S, b * S), (c * S, e * S)]
    d.rounded_rectangle(R_(40, 70, 260, 385), radius=46 * S, fill=(190, 214, 236, 90), outline=(230, 240, 255, 230), width=4 * S)
    d.rounded_rectangle(R_(50, 112, 250, 375), radius=38 * S, fill=PB + (255,))
    for k in range(5):
        d.arc(R_(70 + k * 6, 100 + k * 4, 230 - k * 6, 150 + k * 4), 200, 340, fill=PB_L + (255,), width=6 * S)
    d.rounded_rectangle(R_(54, 190, 246, 318), radius=10 * S, fill=(248, 238, 214, 255), outline=GOLD_D + (255,), width=3 * S)
    d.text((150 * S, 232 * S), "PEANUT", font=font("C", 30 * S), fill=(90, 52, 20, 255), anchor="mm")
    d.text((150 * S, 280 * S), "BUTTER", font=font("C", 30 * S), fill=(90, 52, 20, 255), anchor="mm")
    d.rounded_rectangle(R_(48, 22, 252, 80), radius=12 * S, fill=GOLD + (255,), outline=GOLD_D + (255,), width=3 * S)
    for x in range(62, 245, 14): d.line([(x * S, 28 * S), (x * S, 74 * S)], fill=GOLD_D + (255,), width=3 * S)
    d.rounded_rectangle(R_(66, 92, 86, 360), radius=10 * S, fill=(255, 255, 255, 110))
    _SP["jar"] = finish(im, w, h, off=(0, 14), blur=12, dark=0.6)
    return _SP["jar"]
def element_spr():
    if "elem" in _SP: return _SP["elem"]
    w = h = 400; S = 2; im, d = canvas(w, h, S)
    d.rounded_rectangle([(20 * S, 20 * S), (380 * S, 380 * S)], radius=34 * S, fill=(16, 20, 44, 255), outline=PLAT + (255,), width=6 * S)
    d.rounded_rectangle([(36 * S, 36 * S), (364 * S, 364 * S)], radius=24 * S, outline=(90, 100, 130, 255), width=2 * S)
    d.text((66 * S, 82 * S), "6", font=font("J", 52 * S), fill=GOLD + (255,), anchor="lm")
    d.text((200 * S, 205 * S), "C", font=font("C", 210 * S), fill=WHITE + (255,), anchor="mm")
    d.text((200 * S, 330 * S), "CARBON", font=font("J", 42 * S), fill=ICE + (255,), anchor="mm")
    _SP["elem"] = finish(im, w, h, off=(0, 12), blur=12, dark=0.6)
    return _SP["elem"]
def carbon_atom(img, x, y, r, a, t):
    disc(img, x, y, r, (40, 44, 60), a); ring(img, x, y, r, PLAT, 3, a)
    disc(img, x - r * 0.3, y - r * 0.3, r * 0.3, (120, 130, 160), a)
    ring(img, x, y, r * 1.9, (140, 160, 210), 2, a * 0.6, a0=(t * 200) % 360, a1=(t * 200) % 360 + 120)

def gauge(img, cx, cy, R, u, t):
    disc(img, cx, cy + 14, R + 30, (0, 0, 6), 0.5)
    disc(img, cx, cy, R + 26, (150, 160, 184)); ring(img, cx, cy, R + 26, (220, 228, 244), 4); ring(img, cx, cy, R + 8, (70, 78, 100), 6)
    disc(img, cx, cy, R, (14, 18, 40))
    a0, a1 = 135, 405
    ring(img, cx, cy, R - 40, (60, 70, 100), 22, 1.0, a0, a1)
    if u > 0.005:
        steps = 40
        for k in range(steps):
            q0 = a0 + (a1 - a0) * u * k / steps; q1 = a0 + (a1 - a0) * u * (k + 1) / steps + 0.5
            ring(img, cx, cy, R - 40, mix((110, 170, 255), WHITE, k / steps), 22, 1.0, q0, q1)
    for k in range(41):
        q = math.radians(a0 + (a1 - a0) * k / 40); L = 30 if k % 10 == 0 else 14
        stroke(img, [(cx + (R - 70) * math.cos(q), cy + (R - 70) * math.sin(q)), (cx + (R - 70 - L) * math.cos(q), cy + (R - 70 - L) * math.sin(q))], PLAT, 4 if k % 10 == 0 else 2)
    for k, lab in enumerate(("0", "250K", "500K", "750K", "1M")):
        q = math.radians(a0 + (a1 - a0) * k / 4)
        put(img, label_spr(lab, 34), cx + (R - 135) * math.cos(q), cy + (R - 135) * math.sin(q))
    qn = math.radians(a0 + (a1 - a0) * min(1.0, u) + (1.2 * math.sin(t * 40) if u > 0.97 else 0))
    tip = (cx + (R - 60) * math.cos(qn), cy + (R - 60) * math.sin(qn)); tail = (cx - 50 * math.cos(qn), cy - 50 * math.sin(qn))
    stroke(img, [tail, tip], (6, 6, 12), 14, 0.5); stroke(img, [tail, tip], ROSE, 9)
    disc(img, cx, cy, 30, (190, 198, 216)); disc(img, cx - 6, cy - 6, 10, WHITE)
def label_spr(txt, size, col=ICE, kind="J"):
    key = ("lab", txt, size, col, kind)
    if key not in _SP:
        f = font(kind, size * 2); tw = f.getlength(txt) / 2; w, h = int(tw + 24), int(size * 1.6); S = 2
        im, d = canvas(w, h, S); d.text((w * S / 2, h * S / 2), txt, font=f, fill=col + (255,), anchor="mm")
        _SP[key] = finish(im, w, h, off=(0, 4), blur=4, dark=0.6)
    return _SP[key]

def ruler(img, x0, y, mm, n, t):
    poly(img, [(-20, y), (W + 20, y), (W + 20, y + 150), (-20, y + 150)], (150, 158, 176))
    stroke(img, [(-20, y + 4), (W + 20, y + 4)], (226, 232, 244), 6)
    stroke(img, [(-20, y + 148), (W + 20, y + 148)], (60, 66, 86), 5)
    for k in range(-int(x0 / mm * 10) - 2, n * 10 + 1):
        x = x0 + k * mm / 10
        if x < -10 or x > W + 10: continue
        L = 64 if k % 10 == 0 else (40 if k % 5 == 0 else 24)
        stroke(img, [(x, y), (x, y + L)], (22, 26, 40), 4 if k % 10 == 0 else 2)
        if k % 10 == 0 and k >= 0: put(img, label_spr(str(k // 10), 40, (22, 26, 40)), x, y + 100)

def earth(img, cx, cy, R, t):
    disc(img, cx, cy, R + 14, (40, 110, 200)); ring(img, cx, cy, R + 14, (120, 190, 255), 4)
    disc(img, cx, cy, R, (120, 80, 50))
    n = 30
    for k in range(n):   # mantle gradient
        u = k / n; r = R * (0.97 - 0.42 * u)
        disc(img, cx, cy, r, mix((170, 60, 40), (250, 140, 50), u))
    disc(img, cx, cy, R * 0.55, (255, 186, 70)); disc(img, cx, cy, R * 0.25, (255, 240, 190))
    ring(img, cx, cy, R * 0.79, (255, 220, 170), 3, 0.55)
    for k in range(10):   # slow convection swirls
        q = k * 0.628 + t * 0.15; r = R * (0.7 + 0.08 * math.sin(k * 1.7))
        ring(img, cx + r * math.cos(q) * 0.0, cy, r, (255, 200, 140), 2, 0.18, math.degrees(q), math.degrees(q) + 30)

# ---------------- grounds ----------------
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
rng0 = np.random.default_rng(108)
NAP = cv2.GaussianBlur(rng0.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 1.2)
NAP = (NAP / NAP.std() * 0.5)[..., None]
streak = cv2.GaussianBlur(rng0.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=1, sigmaY=14)
NAP = NAP + (streak / streak.std() * 0.35)[..., None]
SPOT = np.exp(-(((_xx - 540) / 560) ** 2 + ((_yy - 1000) / 760) ** 2))[..., None].astype(np.float32)
VEL_BASE = (np.array(NAVY, np.float32) * (1 + NAP * 0.25) + np.array(NAVY_S, np.float32) * SPOT * (1 + NAP * 0.4) * 0.85).astype(np.float32)
# low-poly facets (onyx ground + shatter wipe)
pts = []
for gy in range(-1, H // 150 + 2):
    for gx in range(-1, W // 150 + 2):
        pts.append((min(W - 1, max(0, gx * 150 + rng0.uniform(-55, 55))), min(H - 1, max(0, gy * 150 + rng0.uniform(-55, 55)))))
sub = cv2.Subdiv2D((0, 0, W, H))
for p in pts: sub.insert((float(p[0]), float(p[1])))
TRI_ID = np.zeros((H, W), np.int32); EDGE = np.zeros((H, W), np.uint8); tris = []
for tv in sub.getTriangleList():
    P_ = tv.reshape(3, 2)
    if (P_ < -1).any() or (P_[:, 0] > W + 1).any() or (P_[:, 1] > H + 1).any(): continue
    tris.append(P_)
    cv2.fillPoly(TRI_ID, [np.round(P_).astype(np.int32)], len(tris))
    cv2.polylines(EDGE, [np.round(P_).astype(np.int32)], True, 255, 2, cv2.LINE_AA)
nt = len(tris) + 1
shade = rng0.uniform(0, 1, nt).astype(np.float32)
cent = np.array([[0, 0]] + [P_.mean(0) for P_ in tris], np.float32)
thr = ((cent[:, 0] / W) * 0.35 + (cent[:, 1] / H) * 0.65) * 0.75 + rng0.uniform(0, 0.25, nt)
thr = thr.astype(np.float32); thr[0] = 0.5
THR = thr[TRI_ID]; EDGEF = (EDGE.astype(np.float32) / 255)[..., None]
ONYX_BASE = (np.array(ONYX, np.float32) + (shade[TRI_ID][..., None] ** 2) * np.array((26, 30, 46), np.float32)
             + EDGEF * np.array((16, 20, 34), np.float32) + SPOT * np.array((22, 26, 44), np.float32)).astype(np.float32)
VIG = (1 - 0.35 * np.clip(((_xx - W / 2) / (W * 0.8)) ** 2 + ((_yy - H * 0.5) / (H * 0.7)) ** 2, 0, 1))[..., None].astype(np.float32)
del _yy, _xx, streak
def ground(kind, t):
    if kind == "velvet":
        return VEL_BASE + np.array(NAVY_S, np.float32) * SPOT * (0.12 * math.sin(t * 1.3))
    sweep = (t * 0.25) % 1.0   # a slow highlight travels through the onyx facets
    hl = np.clip(1 - np.abs(shade - sweep) * 8, 0, 1)[TRI_ID][..., None] * 0.5
    return ONYX_BASE + hl * np.array((30, 36, 60), np.float32)
SCENE_BG = {"hook": "velvet", "tease": "onyx", "carbon": "velvet", "squeeze": "onyx", "pressure": "velvet",
            "result": "onyx", "slow": "velvet", "payoff": "onyx", "end": "velvet"}

# ---------------- scenes ----------------
def sparkle_field(img, t, n=14, seed=1, y0=150, y1=1450, a=1.0):
    r = np.random.default_rng(seed)
    for k in range(n):
        x, y, ph, sp = r.uniform(60, 1020), r.uniform(y0, y1), r.uniform(0, 6.28), r.uniform(1.2, 2.6)
        v = max(0, math.sin(t * sp + ph)) ** 6
        if v > 0.05: glint(img, x, y, 40 + 30 * r.random(), v * a * 0.8, mix(ICE, WHITE, r.random()))
def s_hook(img, lt, t, ln, fi):
    sparkle_field(img, t, 10, 3)
    brilliant(img, 560, 1040, 300, rot=t * 0.35, phase=t * 1.6)
    # peanut butter "feeding" the diamond: a trail of glints from the jar
    for k in range(6):
        q = ((t * 0.7 + k / 6) % 1.0); x = 210 + (520 - 210) * q; y = 1340 - 260 * math.sin(q * math.pi * 0.9) - 120 * q
        disc(img, x, y, 9 * (1 - q) + 3, mix(PB_L, ICE, q), 0.9 * (1 - q * 0.6))
    put(img, jar_spr(), 200, 1330, sc=0.72, rot=8)
    metal(img, "PEANUT BUTTER", 112, 215, lt, -1, "gold", maxw=1040)
    put(img, label_spr("BECOMES", 50, PLAT), 540, 322)
    metal(img, "DIAMONDS", 168, 440, lt, -1, "ice")
def s_tease(img, lt, t, ln, fi):
    sparkle_field(img, t, 14, 5)
    brilliant(img, 540, 1130, 190, rot=t * 0.9, phase=t * 2.4)
    put(img, metal_spr("WHY?", 280, "ice"), 540, 560, sc=1.0 + 0.04 * math.sin(lt * 6) + 0.15 * (1 - eout(seq(lt, 0, 0.35))))
    pill(img, "EVEN STRANGER", 540, 790, lt, kw(ln, "stranger") - 0.1, 50, fg=GOLD)
def s_carbon(img, lt, t, ln, fi):
    u = seq(lt, 0, 0.5); ka = kw(ln, "carbon")
    put(img, jar_spr(), 300, 1060, sc=0.95 * back(u, 1.6), rot=-4 + 2 * math.sin(t * 2))
    put(img, element_spr(), 770, 1010, a=seq(lt, 0.15, 0.2), sc=back(seq(lt, 0.15, 0.45), 2.0) * (1 + 0.08 * math.sin(math.pi * seq(lt, ka - 0.1, 0.4))))
    for k in range(7):
        q = ((lt * 0.6 + k / 7) % 1.0)
        if lt < 0.3: continue
        x = 330 + (700 - 330) * q; y = 880 - 180 * math.sin(q * math.pi) + 40 * math.sin(k * 2 + lt * 3)
        carbon_atom(img, x, y, 18, (1 - abs(q - 0.5) * 2) ** 0.5, t + k)
    metal(img, "PACKED WITH CARBON", 92, 330, lt, 0.0, "ice", maxw=1000)
    pill(img, "LIKE EVERY LIVING THING", 540, 1400, lt, kw(ln, "living") - 0.15, 48, fg=GOLD)
def s_squeeze(img, lt, t, ln, fi):
    ks = kw(ln, "squeezed"); u = ease(seq(lt, ks - 0.1, 0.9))
    gap = 300 - 250 * u
    anvils(img, gap, t, blob=1.0, squash=u)
    pill(img, "A GEOLOGIST IN GERMANY", 540, 260, lt, 0.05, 48)
    metal(img, "SQUEEZED", 130, 420, lt, ks - 0.15, "ice")
    if lt > kw(ln, "two") - 0.1:
        v = seq(lt, kw(ln, "two") - 0.1, 0.3)
        for side in (-1, 1):
            put(img, label_spr("DIAMOND", 38, ICE), 540 + side * 330, 1045 + side * 0, a=v)
            stroke(img, [(540 + side * 250, 1045 - 200), (540 + side * 160, 1045 - 270)], ICE, 3, v * 0.6) if side < 0 else None
def s_pressure(img, lt, t, ln, fi):
    km = kw(ln, "1,000,000"); u = eout(seq(lt, 0.1, km + 0.5))
    shake = 3 * seq(lt, km, 0.3)
    gauge(img, 540 + shake * math.sin(t * 80), 860, 330, u, t)
    val = int(round(1_000_000 * u, -3))
    metal(img, f"{val:,}×", 132, 1330, lt, -1, "ice", maxw=1000, fk="C")
    pill(img, "THE AIR WE BREATHE", 540, 1470, lt, kw(ln, "air") - 0.15, 42, fg=PLAT)
    metal(img, "OVER", 90, 330 - 130, lt, -1, "gold")
    for k in range(6):   # pressure chevrons closing in
        q = ((lt * 1.6 + k / 6) % 1.0); a = math.sin(q * math.pi) * 0.7
        for side in (-1, 1):
            x = 540 + side * (500 - 110 * q)
            stroke(img, [(x + side * 30, 820), (x, 860), (x + side * 30, 900)], ICE, 6, a)
def s_result(img, lt, t, ln, fi):
    kh = kw(ln, "hydrogen"); kwr = kw(ln, "wrecked")
    g = ease(seq(lt, 0.15, 0.5))
    boom = seq(lt, kwr - 0.1, 0.5)
    gap = 50 + 220 * eout(boom)
    sh = 10 * max(0, 1 - abs(lt - kwr) * 2.5)
    anvils(img, gap, t, blob=1 - g, squash=1.0, gem=g * (1 - 0.0 * boom), crack=seq(lt, kwr - 0.1, 0.25), shake=sh)
    if lt < 0.6: add_light(img, halo_spr(500), 540, 1045, (255, 255, 255), 1.4 * math.sin(min(1, lt / 0.6) * math.pi))
    metal(img, "IT WORKED!", 128, 260, lt, 0.0, "ice")
    if lt > kh - 0.1:
        for k in range(10):
            r = np.random.default_rng(k); q = ((lt - kh) * r.uniform(0.6, 1.0) + r.uniform(0, 0.5))
            if q < 0 or q > 1.2: continue
            x = 540 + r.uniform(-1, 1) * 380 * min(1, q * 2); y = 1045 - 520 * q * r.uniform(0.6, 1.0)
            rr = 26 + 14 * r.random()
            ring(img, x, y, rr, ICE, 4, max(0, 1 - q)); put(img, label_spr("H", 30, WHITE), x, y + 2, a=max(0, 1 - q))
    if lt > kwr - 0.1:
        st = seq(lt, kwr - 0.1, 0.22)
        put(img, pill_spr("WRECKED!", 76, fg=WHITE, bg=(150, 30, 50), rim=(255, 180, 190), kind="C"), 540, 1420, a=min(1, st * 2), sc=1 + 0.6 * (1 - eout(st)), rot=-6)
def s_slow(img, lt, t, ln, fi):
    mm = 100; x0 = 240
    ruler(img, x0, 1230, mm, 9, t)
    g = ease(seq(lt, 0.0, 2.4))
    R = 150 * (0.15 + 0.85 * g)
    brilliant(img, x0 + R, 1060, R, rot=t * 0.4, phase=t * 1.7)
    if g > 0.9:
        a = seq(lt, 2.2, 0.3)
        stroke(img, [(x0, 1205), (x0 + 300, 1205)], GOLD, 4, a)
        for xx in (x0, x0 + 300): stroke(img, [(xx, 1190), (xx, 1220)], GOLD, 4, a)
    put(img, label_spr("3 mm", 46, GOLD), x0 + 150, 860, a=seq(lt, kw(ln, "3") - 0.1, 0.3))
    kwk = kw(ln, "weeks")
    days = 1 + int(20 * eout(seq(lt, 0.2, max(0.5, kwk))))
    put(img, pill_spr(f"DAY {days}", 56, fg=ICE), 780, 560)
    if lt < kwk - 0.2: metal(img, "3 MM WIDE", 140, 330, lt, 0.0, "ice")
    else: metal(img, "WEEKS", 190, 330, lt, kwk - 0.2, "gold")
    put(img, label_spr("growing slowly...", 40, PLAT, "j"), 780, 660, a=0.8)
def s_payoff(img, lt, t, ln, fi):
    kc = kw(ln, "copying"); v = ease(seq(lt, kc - 0.3, 0.6))
    if v < 1:   # jewelry, crossed out
        a = 1 - v
        put(img, metal_spr("JEWELRY", 150, "gold"), 540, 700, a=a)
        brilliant(img, 540, 1050, 160, rot=t, phase=t * 2, a=a)
        s = seq(lt, kw(ln, "jewelry") + 0.1, 0.3)
        if s > 0: stroke(img, [(200, 720), (200 + 680 * s, 680)], ROSE, 16, a)
        put(img, label_spr("NOT", 70, ROSE, "J"), 540, 520, a=a * seq(lt, 0, 0.2))
    if v > 0:
        R = 400; cy = 1060
        earth(img, 540, cy + (1 - v) * 300, R * (0.8 + 0.2 * v), t)
        gx, gy = 540 + R * 0.66 * math.cos(-0.9), cy + R * 0.66 * math.sin(-0.9)
        if v > 0.8:
            for k in range(5):
                q = ((lt * 1.2 + k / 5) % 1.0); rr = 150 * (1 - q) + 20
                ring(img, gx, gy, rr, ICE, 4, math.sin(q * math.pi) * 0.7)
            brilliant(img, gx, gy, 36, rot=t, phase=t * 3, glints=False, halo=False)
            glint(img, gx, gy, 150, 0.6 + 0.4 * math.sin(t * 5))
        metal(img, "DEEP INSIDE EARTH", 98, 330, lt, kw(ln, "deep") - 0.15, "ice", maxw=1000)
        pill(img, "THE MANTLE", 540, 500, lt, kc, 48, fg=GOLD)
def slider(img, u, t):
    x0, x1, y = 260, 820, 780
    stroke(img, [(x0, y), (x1, y)], (200, 212, 236), 176); stroke(img, [(x0, y), (x1, y)], (12, 14, 32), 164)
    px = x0 + (x1 - x0) * u
    if u > 0.01:
        n = 24
        for k in range(n):
            a_ = x0 + (px - x0) * k / n; b_ = x0 + (px - x0) * (k + 1) / n + 1
            stroke(img, [(a_, y), (b_, y)], hue(0.55 + 0.5 * k / n + t * 0.1, 0.55, 1.0), 130, 0.9)
    brilliant(img, px, y, 78, rot=-(px - x0) / 78 + t * 0.3, phase=t * 2.5)
def s_end(img, lt, t, ln, fi):
    sparkle_field(img, t, 10, 9)
    metal(img, "SOUNDS FAKE?", 104, 320, lt, 0.0, "ice")
    t_it = wt(ln, 2) - 0.05; u = ease(seq(lt, t_it, 0.5))
    put(img, pill_spr("FAKE", 50, fg=WHITE if u < 0.5 else (90, 96, 120), bg=(14, 18, 40), rim=PLAT if u < 0.5 else (60, 66, 90)), 260, 600, sc=1 - 0.1 * u)
    put(img, pill_spr("TRUE", 50, fg=(20, 16, 30) if u > 0.5 else (90, 96, 120), bg=GOLD if u > 0.5 else (14, 18, 40), rim=(255, 236, 190) if u > 0.5 else (60, 66, 90)), 820, 600, sc=1 + 0.18 * math.sin(math.pi * min(1, u * 1.2)))
    slider(img, u, t)
    metal(img, "IT'S TRUE.", 124, 1050, lt, t_it + 0.2, "gold")
    put(img, label_spr("FOLLOW FOR MORE", 64, WHITE, "J"), 540, 1260, a=seq(lt, wt(ln, 4) - 0.1, 0.3))
SCN = {"hook": s_hook, "tease": s_tease, "carbon": s_carbon, "squeeze": s_squeeze, "pressure": s_pressure,
       "result": s_result, "slow": s_slow, "payoff": s_payoff, "end": s_end}

# ---------------- music: crystalline bed in E minor ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(108)
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def bell(at, m_, g=0.03, dur=1.6):
    x = np.arange(int(dur * SR)) / SR; f = mf(m_)
    s = (np.sin(2 * np.pi * f * x) * np.exp(-x * 2.5) + 0.4 * np.sin(2 * np.pi * f * 2.76 * x) * np.exp(-x * 6)
         + 0.2 * np.sin(2 * np.pi * f * 5.4 * x) * np.exp(-x * 14))
    place(music, at, (s * np.minimum(1, x * 600)).astype(np.float32), g)
def pad(at, ms, dur, g=0.012):
    x = np.arange(int(dur * SR)) / SR; env = np.minimum(1, x / 0.6) * np.minimum(1, (dur - x) / 0.6)
    s = sum(np.sin(2 * np.pi * mf(m_) * x * d) for m_ in ms for d in (0.998, 1.002))
    place(music, at, (s * env).astype(np.float32), g)
def sub(at, m_, g=0.12):
    x = np.arange(int(0.5 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * mf(m_) * x) * np.exp(-x * 6) * np.minimum(1, x * 200)).astype(np.float32), g)
def tick(at, g=0.01):
    x = np.arange(int(0.04 * SR)) / SR; s = rngm.normal(0, 1, len(x)); s = s - np.convolve(s, np.ones(4) / 4, mode="same")
    place(music, at, (s * np.exp(-x * 120)).astype(np.float32), g)
def chime(at, g=0.04):
    for j, m_ in enumerate((88, 91, 95, 100)): bell(at + j * 0.05, m_, g)
def crack(at, g=0.25):
    x = np.arange(int(0.5 * SR)) / SR; s = rngm.normal(0, 1, len(x))
    place(music, at, (s * (np.exp(-x * 30) + 0.3 * np.exp(-x * 6))).astype(np.float32), g)
    place(music, at, (np.sin(2 * np.pi * (50 + 80 * np.exp(-x * 15)) * x) * np.exp(-x * 5)).astype(np.float32), g * 1.2)
def riser(at, dur, g=0.05):
    x = np.arange(int(dur * SR)) / SR; f = 60 + 500 * (x / dur) ** 2
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * (x / dur) + 0.3 * rngm.normal(0, 1, len(x)) * (x / dur) ** 2 * 0.3
    place(music, at, s.astype(np.float32), g)
def bubble(at, g=0.06):
    x = np.arange(int(0.12 * SR)) / SR; f = 400 + 1600 * x / 0.12
    place(music, at, (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-x * 30)).astype(np.float32), g)
BPM = 96; Q = 60 / BPM
CH = [[40, 64, 67, 71], [36, 64, 67, 72], [43, 62, 67, 71], [38, 62, 66, 69]]     # Em C G D
ARP = [[76, 79, 83, 88, 83, 79, 76, 83], [76, 79, 84, 88, 84, 79, 76, 84], [74, 79, 83, 86, 83, 79, 74, 83], [74, 78, 81, 86, 81, 78, 74, 81]]
bar = 0
while bar * Q * 4 < total:
    c_ = bar % 4; t0 = bar * Q * 4; ch = CH[c_]
    pad(t0, ch[1:], Q * 4 + 0.6); sub(t0, ch[0]); sub(t0 + Q * 2.5, ch[0], 0.07)
    for j in range(8):
        bell(t0 + j * Q / 2, ARP[c_][j], 0.018 if j % 2 else 0.024)
        tick(t0 + j * Q / 2 + Q / 4, 0.006)
    bar += 1
hook_hit(music, 0.32); chime(0.0, 0.05)
for i, ln in enumerate(LINES):
    if i > 0: whoosh(music, ln["_s"], 0.1, 0.35); bell(ln["_s"], 95, 0.02)
def at(ln, w, d=0.0): return ln["_s"] + kw(ln, w) + d
ca = SC["carbon"]; bell(at(ca, "carbon"), 83, 0.05); bell(at(ca, "living"), 88, 0.04)
sq = SC["squeeze"]; riser(at(sq, "squeezed", -0.1), 1.0, 0.04); sub(at(sq, "squeezed", 0.8), 28, 0.2)
pr = SC["pressure"]; riser(pr["_s"], kw(pr, "1,000,000") + 0.5, 0.05); crack(at(pr, "1,000,000", 0.45), 0.08)
rs = SC["result"]; chime(rs["_s"] + 0.15, 0.06)
for k in range(8): bubble(at(rs, "hydrogen", k * 0.11), 0.05)
crack(at(rs, "wrecked", -0.1), 0.28)
sl = SC["slow"]
for k in range(10): tick(sl["_s"] + 0.2 + k * 0.22, 0.03)
bell(at(sl, "weeks", -0.1), 76, 0.06); bell(at(sl, "weeks", 0.0), 83, 0.05)
po = SC["payoff"]; sub(at(po, "copying", -0.2), 28, 0.25); chime(at(po, "deep"), 0.04)
en = SC["end"]; tg = en["_s"] + wt(en, 2) - 0.05
for j, m_ in enumerate((76, 79, 83, 88, 91, 95)): bell(tg + j * 0.07, m_, 0.045)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
_CW = {}
def cap_word(wd, size):
    k = (wd, size)
    if k not in _CW:
        f = font("J", size); tw = f.getlength(wd); pad_ = 12
        im = Image.new("L", (int(tw + 2 * pad_), int(size * 1.5 + 2 * pad_)), 0)
        ImageDraw.Draw(im).text((pad_, pad_ + size * 0.75), wd, font=f, fill=255, anchor="lm")
        _CW[k] = (np.asarray(im).astype(np.float32) / 255, int(tw), pad_)
    return _CW[k]
_BAND = {}
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 70
    def width(sz): return sum(cap_word(w_, sz)[1] for w_ in ws) + 32 * (len(ws) - 1)
    while width(size) > 880 and size > 44: size -= 4
    tw = width(size); bw = int(tw + 100); bh = int(size * 1.75)
    key = (bw, bh)
    if key not in _BAND:
        S = 2; im, d = canvas(bw + 40, bh + 40, S)
        d.rounded_rectangle([(20 * S, 20 * S), ((20 + bw) * S, (20 + bh) * S)], radius=int(bh * 0.5 * S), fill=(10, 12, 30, 238), outline=PLAT + (255,), width=int(3 * S))
        _BAND[key] = finish(im, bw + 40, bh + 40, off=(0, 8), blur=8, dark=0.6)
    put(img, _BAND[key], W / 2, CAP_Y)
    x = (W - tw) / 2
    for i, w_ in zip(g, ws):
        m, tw_, pad_ = cap_word(w_, size); act = words[i][1] <= t < words[i][2]
        h, w = m.shape; xx0, yy0 = int(x - pad_), int(CAP_Y - h / 2)
        if act:
            r_ = size * 0.56
            stroke(img, [(x - 10 + r_, CAP_Y), (max(x - 10 + r_, x + tw_ + 10 - r_), CAP_Y)], GOLD, 2 * r_)
        col = np.array((18, 14, 28) if act else WHITE, np.float32)
        img[yy0:yy0 + h, xx0:xx0 + w] = img[yy0:yy0 + h, xx0:xx0 + w] * (1 - m[..., None]) + col * m[..., None]
        x += tw_ + 32

# ---------------- facet-shatter wipe ----------------
TR = 0.32
def shatter(old, new, u):
    e = ease(u) * 1.15
    m = np.clip((e - THR) * 25, 0, 1)[..., None]
    edge = EDGEF * np.clip(1 - np.abs(e - THR[..., None]) * 9, 0, 1) * (u < 0.98)
    return old * (1 - m) + new * m + edge * np.array((200, 225, 255), np.float32)

# ---------------- frame ----------------
def bloom(img):
    sm = cv2.resize(img, (W // 6, H // 6), interpolation=cv2.INTER_AREA)
    br = np.clip(sm - 185, 0, None) * 1.4
    br = cv2.GaussianBlur(br, (0, 0), 5)
    return img + cv2.resize(br, (W, H), interpolation=cv2.INTER_LINEAR)
def scene_img(ln, lt, t, fi):
    typ = ln["scene"]["type"]; img = ground(SCENE_BG[typ], t).copy(); SCN[typ](img, lt, t, ln, fi); return img
def frame_img(t, fi):
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    img = scene_img(ln, lt, t, fi)
    if i > 0 and lt < TR:
        prev = LINES[i - 1]; old = scene_img(prev, prev["_se"] - prev["_s"] + lt, t, fi)
        img = shatter(old, img, lt / TR)
    img = bloom(np.clip(img, 0, 255)) * VIG
    caption(img, t)
    y = 1886; x0, x1 = 60, 1020; px = x0 + (x1 - x0) * min(1.0, t / total)
    stroke(img, [(x0, y), (x1, y)], (70, 78, 104), 6); stroke(img, [(x0, y), (px, y)], ICE, 6)
    brilliant(img, px, y, 18, rot=t, phase=t * 3, glints=False, halo=False)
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
