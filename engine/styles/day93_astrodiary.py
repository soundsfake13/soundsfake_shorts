"""Day 93 — ASTRONAUT DIARY style (space smells like seared steak).
A crew member's scrapbook flight log, pinned to the padded wall of a space-station module:
- background: cream Nomex fabric wall (woven texture, quilted pillow panels with stitched seams, grey velcro
  squares, a blue-grey handrail and a cable loop), lit from above; the camera floats (slow drift) and every cut is a
  WHIP-PAN across the wall (cumulative, stateless) with motion blur;
- everything floats in zero-g: polaroids, sticky notes, label-maker tags, index cards and a stray pencil bob and
  tilt on their own slow sine paths and drift in with a gentle spin instead of slamming;
- polaroids: white frame, glossy photo, handwritten marker caption, a scrap of silver tape on top; photos are flat
  illustrated scenes (space with an Earth limb, a seared steak, a helmet with a gold visor, a glove, a wrench,
  glowing hot metal, a welding spark burst);
- titles are written in marker on torn strips of silver duct tape (accent strips: orange gaffer tape) that unroll
  left to right; small labels are embossed black/red label-maker tape (Space Mono);
- smell is drawn as animated wavy marker squiggles rising off things;
- payoff diagram on a graph-paper index card: oxygen atoms drift in and stick to a glove; O + O2 -> O3;
- captions: Permanent Marker caps in navy with a white outline, active word on an orange highlighter swipe;
  progress bar = orange stitching running along a dashed seam;
- ending: a cockpit-panel guarded toggle switch (label-maker FAKE / TRUE, lamp red -> green) flips on "It's";
  last frames dissolve back to the hook.
Music: original lo-fi electric-piano bed (Fmaj7 Em7 Dm7 Cmaj7, 84 bpm, soft kick/snap) over a station fan hum;
velcro rips on cuts, polaroid shutter clicks, toggle clack.
Usage: python3 engine/styles/day93_astrodiary.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

NAVY = (24, 34, 66); ORANGE = (242, 106, 46); RED = (210, 52, 40); WHITE = (252, 251, 246)
SILVER = (196, 199, 204); YELLOW = (255, 226, 105); GREEN = (70, 205, 110); INK = (26, 28, 38)
HILITE = (255, 168, 60); SKY = (110, 170, 235)
CAP_Y = 1620

FONTFILE = {"M": "PermanentMarker-Regular.ttf", "H": "Kalam-Bold.ttf", "L": "SpaceMono-Bold.ttf"}
_F = {}
def font(kind, s):
    s = max(8, int(s)); k = (kind, s)
    if k not in _F: _F[k] = ImageFont.truetype(f"{FONTS}/{FONTFILE[kind]}", s)
    return _F[k]

def seq(lt, t0, d=0.5): return float(np.clip((lt - t0) / d, 0, 1))
def mix(a, b, u): return tuple(x + (y - x) * u for x, y in zip(a, b))

# ---------------- sprite system (RGBA float, drawn at 2x then downsampled) ----------------
SS = 2
def pil(w, h, col=(0, 0, 0, 0)): return Image.new("RGBA", (int(w * SS), int(h * SS)), col)

class Sprite:
    def __init__(self, im, pad=40, shadow=(12, 20), blur=12, sh_a=0.32):
        a = np.asarray(im).astype(np.float32) / 255
        w, h = im.size[0] // SS, im.size[1] // SS
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
        P = np.zeros((h + 2 * pad, w + 2 * pad, 4), np.float32); P[pad:pad + h, pad:pad + w] = a
        self.rgba = P; self.pad = pad; self.w, self.h = w, h
        s = np.zeros((h + 2 * pad, w + 2 * pad), np.float32); s[pad:pad + h, pad:pad + w] = a[..., 3]
        self.sh = cv2.GaussianBlur(s, (0, 0), blur) * sh_a; self.off = shadow

def from_arr(rgba, **kw):
    """rgba float array (already 1x) -> Sprite."""
    im = Image.fromarray((np.clip(rgba, 0, 1) * 255).astype(np.uint8), "RGBA")
    im = im.resize((im.size[0] * SS, im.size[1] * SS))
    return Sprite(im, **kw)

CAMX = [0.0]   # horizontal camera offset applied to every placed element (whip-pan cuts)

def put(img, sp, cx, cy, ang=0.0, scale=1.0, alpha=1.0, reveal=1.0, shadow=True, lift=1.0):
    if alpha <= 0.01 or scale <= 0.01: return
    cx += CAMX[0]
    rgba = sp.rgba; Hh, Ww = rgba.shape[:2]
    if reveal < 1:
        rgba = rgba.copy(); X = np.arange(Ww, dtype=np.float32) - sp.pad
        rgba[..., 3] *= np.clip((reveal * sp.w - X) / 10, 0, 1)[None, :]
    M = cv2.getRotationMatrix2D((Ww / 2, Hh / 2), ang, scale)
    M[0, 2] += cx - Ww / 2; M[1, 2] += cy - Hh / 2
    r = math.hypot(Ww, Hh) * scale / 2 + 4
    x0, y0 = int(max(0, cx - r)), int(max(0, cy - r)); x1, y1 = int(min(W, cx + r)), int(min(H, cy + r))
    if x1 <= x0 or y1 <= y0: return
    M2 = M.copy(); M2[0, 2] -= x0; M2[1, 2] -= y0
    if shadow:
        sh = sp.sh if reveal >= 1 else cv2.GaussianBlur(rgba[..., 3], (0, 0), 12) * 0.32
        Ms = M2.copy(); Ms[0, 2] += sp.off[0] * lift; Ms[1, 2] += sp.off[1] * lift
        s = cv2.warpAffine(sh, Ms, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR) * alpha
        img[y0:y1, x0:x1] *= (1 - s)[..., None]
    o = cv2.warpAffine(rgba, M2, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
    a = o[..., 3:4] * alpha
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + o[..., :3] * 255 * a

def bob(t, seed, amp=1.0):
    r = np.random.default_rng(seed); p = r.uniform(0, 6.28, 3); f = r.uniform(0.55, 0.95, 3)
    return (7 * amp * math.sin(f[0] * t + p[0]), 11 * amp * math.sin(f[1] * t + p[1]), 1.6 * amp * math.sin(f[2] * t + p[2]))

def float_in(img, sp, x, y, ang, lt, t0, t, seed, frm=(0, 160), spin=10, scale=1.0, d=0.6, amp=1.0):
    """zero-g drift into place, then a slow bob."""
    u = eout(seq(lt, t0, d))
    if u <= 0: return
    bx, by, ba = bob(t, seed, amp)
    put(img, sp, x + bx + frm[0] * (1 - u), y + by + frm[1] * (1 - u), ang + ba + spin * (1 - u),
        scale * (0.9 + 0.1 * u), min(1.0, u * 2.5), lift=1 + 1.2 * (1 - u))

# ---------------- textures ----------------
_RN = np.random.default_rng(93)
def noise(h, w, s=1.0, seed=0):
    r = np.random.default_rng(seed); n = r.normal(0, 1, (h, w)).astype(np.float32)
    return cv2.GaussianBlur(n, (0, 0), s) if s > 0 else n

# ---------------- tape strips (titles) ----------------
def tape_sprite(txt, size, kind="silver", maxw=960):
    f = font("M", size)
    while f.getlength(txt) > maxw - 90 and size > 30: size -= 4; f = font("M", size)
    tw = f.getlength(txt); w = int(tw + 90); h = int(size * 1.42)
    base = {"silver": SILVER, "orange": ORANGE, "white": (240, 236, 226)}[kind]
    hh, ww = h * SS, w * SS
    yy = np.linspace(0, 1, hh)[:, None]
    col = np.array(base, np.float32)[None, None] * (0.92 + 0.12 * np.sin(yy * math.pi) [..., None] if False else 1)
    arr = np.zeros((hh, ww, 4), np.float32)
    shade = (0.9 + 0.14 * np.exp(-((yy - 0.32) / 0.12) ** 2) - 0.06 * yy)
    weave = 0.035 * np.sin(np.arange(ww)[None, :] * 0.9) * np.sin(np.arange(hh)[:, None] * 0.9) + noise(hh, ww, 0.8, len(txt)) * 0.03
    arr[..., :3] = np.clip(np.array(base, np.float32)[None, None] / 255 * (shade + weave)[..., None], 0, 1)
    # torn ends: zigzag alpha
    m = Image.new("L", (ww, hh), 0); d = ImageDraw.Draw(m)
    r = np.random.default_rng(len(txt) * 7 + size)
    zl = [(r.uniform(0, 14) * SS, y) for y in np.linspace(0, hh, 9)]
    zr = [(ww - r.uniform(0, 14) * SS, y) for y in np.linspace(hh, 0, 9)]
    d.polygon(zl + zr, fill=255)
    arr[..., 3] = np.asarray(m).astype(np.float32) / 255 * (0.97 if kind == "silver" else 1.0)
    im = Image.fromarray((arr * 255).astype(np.uint8), "RGBA"); d = ImageDraw.Draw(im)
    tc = INK if kind != "orange" else (24, 18, 16)
    d.text((ww / 2, hh / 2 + size * 0.06 * SS), txt, font=font("M", size * SS), fill=tc + (245,), anchor="mm")
    return Sprite(im, pad=30, shadow=(5, 9), blur=6, sh_a=0.35)

_TS = {}
def tape(img, txt, x, y, size, lt, t0, t, kind="silver", ang=None, d=0.35, maxw=960):
    k = (txt, size, kind, maxw)
    if k not in _TS: _TS[k] = tape_sprite(txt, size, kind, maxw)
    sp = _TS[k]
    if ang is None: ang = (hash(txt) % 5 - 2) * 0.8
    u = seq(lt, t0, d)
    if u <= 0: return
    bx, by, ba = bob(t, hash(txt) % 1000, 0.5)
    put(img, sp, x + bx, y + by, ang + ba * 0.5, 1.0, 1.0, reveal=eout(u))

# ---------------- label-maker tags ----------------
def dymo_sprite(txt, size=34, kind="black"):
    f = font("L", size * SS); trk = size * 0.12 * SS
    tw = sum(f.getlength(c) for c in txt) + trk * (len(txt) - 1)
    w, h = int(tw / SS + 44), int(size * 1.6)
    im = pil(w, h); d = ImageDraw.Draw(im)
    bg = {"black": (22, 22, 26), "red": (196, 38, 34), "blue": (30, 70, 160)}[kind]
    d.rounded_rectangle([0, 0, w * SS - 1, h * SS - 1], radius=8 * SS, fill=bg + (255,))
    d.line([(6 * SS, 4 * SS), (w * SS - 6 * SS, 4 * SS)], fill=(255, 255, 255, 40), width=2 * SS)
    x = 22 * SS
    for c in txt:
        d.text((x + SS, h * SS / 2 + SS), c, font=f, fill=(0, 0, 0, 120), anchor="lm")
        d.text((x, h * SS / 2), c, font=f, fill=(246, 246, 240, 255), anchor="lm")
        x += f.getlength(c) + trk
    return Sprite(im, pad=24, shadow=(4, 7), blur=5, sh_a=0.35)

_DY = {}
def dymo(txt, size=34, kind="black"):
    k = (txt, size, kind)
    if k not in _DY: _DY[k] = dymo_sprite(txt, size, kind)
    return _DY[k]

# ---------------- photo illustrations (numpy RGB at 2x photo resolution) ----------------
def grad(h, w, top, bot):
    yy = np.linspace(0, 1, h)[:, None, None]
    return (np.array(top, np.float32) * (1 - yy) + np.array(bot, np.float32) * yy) * np.ones((1, w, 1), np.float32)

def radial(h, w, cx, cy, r):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / r

def paste_rgba(dst, im, x, y):
    """dst: float RGB array (0..255); im: PIL RGBA."""
    a = np.asarray(im).astype(np.float32) / 255; h, w = a.shape[:2]
    X0, Y0 = max(0, x), max(0, y); X1, Y1 = min(dst.shape[1], x + w), min(dst.shape[0], y + h)
    if X1 <= X0 or Y1 <= Y0: return
    s = a[Y0 - y:Y1 - y, X0 - x:X1 - x]
    dst[Y0:Y1, X0:X1] = dst[Y0:Y1, X0:X1] * (1 - s[..., 3:]) + s[..., :3] * 255 * s[..., 3:]

def space_bg(h, w, limb=True, seed=1):
    a = grad(h, w, (6, 8, 26), (14, 22, 58))
    r = np.random.default_rng(seed)
    for _ in range(int(w * h / 2600)):
        x, y = r.integers(0, w), r.integers(0, h); b = r.uniform(120, 255); s = r.choice([1, 1, 2, 3])
        cv2.circle(a, (int(x), int(y)), int(s), (b, b, min(255, b + 20)), -1, cv2.LINE_AA)
    if limb:
        R = w * 1.6; cx, cy = w * 0.5, h + R - h * 0.24
        d = radial(h, w, cx, cy, R)
        earth = np.clip(1 - d, 0, 1) > 0
        sea = grad(h, w, (40, 110, 200), (14, 50, 130))
        a = np.where(earth[..., None], sea, a)
        atm = np.exp(-((d - 1.0) / 0.006) ** 2)[..., None]
        a = a + atm * np.array((120, 200, 255), np.float32) * 0.9
        # a few cloud streaks
        cl = (noise(h, w, 6, seed + 3) > 0.25) & earth
        a = np.where(cl[..., None], a * 0.5 + 255 * 0.5, a)
    return a

def steak_im(w, h, seed=3):
    im = pil(w, h); d = ImageDraw.Draw(im)
    r = np.random.default_rng(seed); cx, cy = w * SS / 2, h * SS / 2
    pts = []
    for k in range(28):
        a = k / 28 * 2 * math.pi
        rr = 1 + 0.08 * math.sin(3 * a + 1) + 0.05 * math.sin(5 * a) + r.uniform(-0.02, 0.02)
        pts.append((cx + math.cos(a) * w * SS * 0.46 * rr, cy + math.sin(a) * h * SS * 0.42 * rr))
    d.polygon(pts, fill=(236, 214, 186, 255))      # fat rim
    inner = [(cx + (x - cx) * 0.9, cy + (y - cy) * 0.88 - 4 * SS) for x, y in pts]
    d.polygon(inner, fill=(128, 56, 36, 255))
    hi = [(cx + (x - cx) * 0.7 - 10 * SS, cy + (y - cy) * 0.6 - 16 * SS) for x, y in pts]
    d.polygon(hi, fill=(152, 74, 46, 255))
    m = Image.new("L", im.size, 0); ImageDraw.Draw(m).polygon(inner, fill=255)
    g = Image.new("RGBA", im.size, (0, 0, 0, 0)); gd = ImageDraw.Draw(g)
    for k in range(-2, 3):
        x0 = cx + k * w * SS * 0.18
        gd.line([(x0 - w * SS * 0.3, cy + h * SS * 0.45), (x0 + w * SS * 0.3, cy - h * SS * 0.45)], fill=(52, 22, 14, 235), width=int(w * SS * 0.045))
    im.paste(g, (0, 0), Image.composite(g, Image.new("RGBA", im.size), m).split()[3])
    return im

def helmet_im(s):
    im = pil(s, s); d = ImageDraw.Draw(im); S = s * SS
    d.ellipse([S * 0.08, S * 0.08, S * 0.92, S * 0.92], fill=(238, 238, 234, 255))
    d.ellipse([S * 0.1, S * 0.12, S * 0.86, S * 0.86], fill=(250, 250, 248, 255))
    d.ellipse([S * 0.2, S * 0.24, S * 0.8, S * 0.72], fill=(120, 120, 126, 255))
    d.ellipse([S * 0.22, S * 0.26, S * 0.78, S * 0.7], fill=(222, 156, 40, 255))
    d.ellipse([S * 0.27, S * 0.3, S * 0.62, S * 0.5], fill=(255, 214, 120, 255))
    d.ellipse([S * 0.32, S * 0.33, S * 0.46, S * 0.4], fill=(255, 250, 230, 255))
    d.rectangle([S * 0.02, S * 0.4, S * 0.12, S * 0.52], fill=(190, 190, 196, 255))
    d.rectangle([S * 0.88, S * 0.4, S * 0.98, S * 0.52], fill=(190, 190, 196, 255))
    d.rounded_rectangle([S * 0.25, S * 0.84, S * 0.75, S * 0.96], radius=S * 0.03, fill=(150, 154, 162, 255))
    return im

def glove_im(s):
    im = pil(s, s); d = ImageDraw.Draw(im); S = s * SS; c = (246, 246, 242, 255); o = (150, 152, 160, 255)
    for (x, top, wdt) in ((0.28, 0.12, 0.11), (0.41, 0.06, 0.12), (0.55, 0.08, 0.12), (0.68, 0.16, 0.11)):
        d.rounded_rectangle([S * x - 2 * SS, S * top - 2 * SS, S * (x + wdt) + 2 * SS, S * 0.6], radius=S * wdt / 2, fill=o)
        d.rounded_rectangle([S * x, S * top, S * (x + wdt), S * 0.6], radius=S * wdt / 2, fill=c)
    d.polygon([(S * 0.24, S * 0.55), (S * 0.08, S * 0.36), (S * 0.15, S * 0.3), (S * 0.32, S * 0.46)], fill=c)
    d.ellipse([S * 0.22, S * 0.38, S * 0.82, S * 0.8], fill=c)
    d.rounded_rectangle([S * 0.26, S * 0.72, S * 0.78, S * 0.98], radius=S * 0.04, fill=(70, 110, 190, 255))
    d.rectangle([S * 0.26, S * 0.78, S * 0.78, S * 0.82], fill=(220, 220, 225, 255))
    d.arc([S * 0.3, S * 0.45, S * 0.75, S * 0.75], 200, 330, fill=(190, 190, 196, 255), width=3 * SS)
    return im

def wrench_im(s):
    im = pil(s, s); d = ImageDraw.Draw(im); S = s * SS; c = (176, 182, 192, 255)
    d.rounded_rectangle([S * 0.44, S * 0.3, S * 0.56, S * 0.95], radius=S * 0.05, fill=c)
    d.ellipse([S * 0.28, S * 0.06, S * 0.72, S * 0.46], fill=c)
    d.rectangle([S * 0.43, S * 0.0, S * 0.57, S * 0.22], fill=(0, 0, 0, 0))
    d.line([(S * 0.485, S * 0.45), (S * 0.485, S * 0.9)], fill=(230, 234, 240, 255), width=3 * SS)
    return im.rotate(-35, resample=Image.BICUBIC)

def photo(kind, w, h):
    """returns float RGB array (h*SS, w*SS) for the polaroid's photo window."""
    hh, ww = h * SS, w * SS
    if kind in ("steak", "space", "helmet", "glove", "tools"):
        a = space_bg(hh, ww, limb=True, seed={"steak": 1, "space": 2, "helmet": 4, "glove": 5, "tools": 6}[kind])
        if kind == "steak":
            st = steak_im(int(w * 0.66), int(h * 0.5)).rotate(12, resample=Image.BICUBIC, expand=True)
            paste_rgba(a, st, int(ww * 0.5 - st.size[0] / 2), int(hh * 0.4 - st.size[1] / 2))
        elif kind == "helmet":
            s = helmet_im(int(w * 0.62)); paste_rgba(a, s, int(ww * 0.5 - s.size[0] / 2), int(hh * 0.4 - s.size[1] / 2))
        elif kind == "glove":
            s = glove_im(int(w * 0.62)); paste_rgba(a, s, int(ww * 0.5 - s.size[0] / 2), int(hh * 0.38 - s.size[1] / 2))
        elif kind == "tools":
            s = wrench_im(int(w * 0.7)); paste_rgba(a, s, int(ww * 0.5 - s.size[0] / 2), int(hh * 0.4 - s.size[1] / 2))
        return a
    if kind == "metal":
        a = grad(hh, ww, (34, 26, 26), (58, 40, 34))
        g = np.exp(-((radial(hh, ww, ww / 2, hh * 0.5, ww * 0.42) * 1.0) ** 2) * 2.2)[..., None]
        a += g * np.array((150, 50, 10), np.float32)
        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
        bar = (np.abs(yy - hh * 0.5) < hh * 0.11) & (np.abs(xx - ww * 0.5) < ww * 0.4)
        hot = np.clip(np.clip(1 - np.abs(xx - ww * 0.5) / (ww * 0.4), 0, 1) ** 0.8 * (1 - np.abs(yy - hh * 0.5) / (hh * 0.11) * 0.5), 0, 1)
        col = np.stack([255 * np.ones_like(hot), 80 + 175 * hot ** 1.5, 20 + 200 * hot ** 4], -1)
        a = np.where(bar[..., None], col, a)
        a += cv2.GaussianBlur(bar.astype(np.float32), (0, 0), ww * 0.04)[..., None] * np.array((140, 60, 0), np.float32)
        return a
    if kind == "weld":
        a = grad(hh, ww, (16, 18, 30), (30, 30, 44))
        cx, cy = ww * 0.5, hh * 0.56
        g = np.exp(-radial(hh, ww, cx, cy, ww * 0.18) ** 2)[..., None]
        a += g * np.array((140, 190, 255), np.float32) + np.exp(-radial(hh, ww, cx, cy, ww * 0.05) ** 2)[..., None] * 255
        r = np.random.default_rng(8)
        for _ in range(70):
            ang = r.uniform(math.pi * 1.05, math.pi * 1.95); L = r.uniform(0.15, 0.48) * ww; s0 = r.uniform(0.05, 0.3)
            p0 = (cx + math.cos(ang) * L * s0, cy + math.sin(ang) * L * s0)
            p1 = (cx + math.cos(ang) * L, cy + math.sin(ang) * L + r.uniform(0, 0.25) * L)
            cv2.line(a, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])), (255, r.uniform(170, 240), 80), max(1, int(r.uniform(2, 5))), cv2.LINE_AA)
        cv2.rectangle(a, (int(ww * 0.1), int(cy + hh * 0.04)), (int(ww * 0.9), int(hh * 0.95)), (70, 72, 80), -1)
        cv2.line(a, (int(ww * 0.1), int(cy + hh * 0.04)), (int(ww * 0.9), int(cy + hh * 0.04)), (255, 160, 60), 6, cv2.LINE_AA)
        return a
    raise KeyError(kind)

def polaroid(kind, pw, ph, cap=None, tape_ang=4):
    b, bot = 24, (104 if cap else 70)
    w, h = pw + 2 * b, ph + b + bot
    fr = np.ones((h * SS, w * SS, 3), np.float32) * np.array((246, 244, 236), np.float32)
    fr += noise(h * SS, w * SS, 1.0, pw)[..., None] * 3
    ph_arr = photo(kind, pw, ph)
    yy = np.linspace(0, 1, ph * SS)[:, None]; xx = np.linspace(0, 1, pw * SS)[None, :]
    sheen = np.clip(1 - np.abs((xx + yy * 0.8) - 0.55) / 0.18, 0, 1) * 0.10
    ph_arr = ph_arr * (1 - sheen[..., None]) + 255 * sheen[..., None]
    fr[b * SS:(b + ph) * SS, b * SS:(b + pw) * SS] = np.clip(ph_arr, 0, 255)
    im = Image.fromarray(fr.astype(np.uint8)).convert("RGBA"); d = ImageDraw.Draw(im)
    d.rectangle([b * SS, b * SS, (b + pw) * SS, (b + ph) * SS], outline=(200, 198, 190, 255), width=SS)
    if cap:
        f = font("M", 50 * SS)
        while f.getlength(cap) > (w - 40) * SS: f = font("M", f.size // SS * SS - 4 * SS)
        d.text((w * SS / 2, (b + ph + bot * 0.52) * SS), cap, font=f, fill=NAVY + (255,), anchor="mm")
    # scrap of silver tape at the top
    tp = Image.new("RGBA", (int(w * 0.34 * SS), int(44 * SS)), (205, 208, 212, 215))
    tp = tp.rotate(tape_ang, resample=Image.BICUBIC, expand=True)
    full = Image.new("RGBA", (w * SS, (h + 26) * SS), (0, 0, 0, 0)); full.paste(im, (0, 26 * SS))
    full.alpha_composite(tp, (int(w * SS / 2 - tp.size[0] / 2), 4 * SS))
    return Sprite(full, pad=40, shadow=(14, 22), blur=14, sh_a=0.34)

def sticky(lines, s=330, col=YELLOW, size=60, ink=NAVY):
    im = pil(s, s); d = ImageDraw.Draw(im); S = s * SS
    a = grad(S, S, tuple(min(255, c + 12) for c in col), tuple(c * 0.92 for c in col))
    base = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGBA")
    m = Image.new("L", (S, S), 0); ImageDraw.Draw(m).polygon([(0, 0), (S, 0), (S, S * 0.86), (S * 0.86, S), (0, S)], fill=255)
    im.paste(base, (0, 0), m); d = ImageDraw.Draw(im)
    d.polygon([(S, S * 0.86), (S * 0.86, S), (S * 0.88, S * 0.88)], fill=tuple(int(c * 0.75) for c in col) + (255,))
    y = S / 2 - (len(lines) - 1) * size * 0.62 * SS
    for ln in lines:
        d.text((S / 2, y), ln, font=font("M", size * SS), fill=ink + (255,), anchor="mm"); y += size * 1.24 * SS
    return Sprite(im, pad=30, shadow=(10, 18), blur=12, sh_a=0.3)

def index_card(w, h, grid=True):
    im = pil(w, h, (250, 249, 242, 255)); d = ImageDraw.Draw(im)
    if grid:
        for x in range(0, w * SS, 34 * SS): d.line([(x, 0), (x, h * SS)], fill=(170, 200, 230, 150), width=SS)
        for y in range(0, h * SS, 34 * SS): d.line([(0, y), (w * SS, y)], fill=(170, 200, 230, 150), width=SS)
    d.line([(0, 70 * SS), (w * SS, 70 * SS)], fill=(230, 90, 90, 200), width=2 * SS)
    return im

def pencil_sprite():
    im = pil(420, 44); d = ImageDraw.Draw(im); S = SS
    d.rectangle([60 * S, 4 * S, 360 * S, 40 * S], fill=(250, 196, 40, 255))
    d.rectangle([60 * S, 4 * S, 360 * S, 14 * S], fill=(255, 220, 110, 255))
    d.rectangle([60 * S, 30 * S, 360 * S, 40 * S], fill=(222, 160, 20, 255))
    d.rectangle([360 * S, 4 * S, 384 * S, 40 * S], fill=(180, 184, 190, 255))
    d.rounded_rectangle([382 * S, 4 * S, 416 * S, 40 * S], radius=8 * S, fill=(240, 140, 150, 255))
    d.polygon([(60 * S, 4 * S), (60 * S, 40 * S), (4 * S, 22 * S)], fill=(236, 206, 160, 255))
    d.polygon([(22 * S, 15 * S), (22 * S, 29 * S), (4 * S, 22 * S)], fill=(40, 40, 46, 255))
    return Sprite(im, pad=30, shadow=(10, 18), blur=10, sh_a=0.3)

# ---------------- marker drawing in screen space ----------------
def smell(img, x, y, t, col=NAVY, n=3, h=150, spread=60, a=1.0, th=6, seed=0):
    """wavy smell squiggles rising from (x, y); animated."""
    if a <= 0: return
    x += CAMX[0]
    ov = img.copy()
    for k in range(n):
        xo = x + (k - (n - 1) / 2) * spread
        ph = t * 2.2 + k * 1.7 + seed
        pts = []
        for j in range(26):
            v = j / 25
            pts.append((xo + math.sin(v * 9 + ph) * 18 * (0.4 + v), y - v * h - 10 * math.sin(t * 1.3 + k)))
        P = np.array([(int(px * 4), int(py * 4)) for px, py in pts], np.int32)
        cv2.polylines(ov, [P], False, col, th, cv2.LINE_AA, 2)
    img[:] = img * (1 - a) + ov * a

def mline(img, p0, p1, col, th=6, a=1.0):
    ov = img.copy()
    cv2.line(ov, (int((p0[0] + CAMX[0]) * 4), int(p0[1] * 4)), (int((p1[0] + CAMX[0]) * 4), int(p1[1] * 4)), col, th, cv2.LINE_AA, 2)
    img[:] = img * (1 - a) + ov * a

def hand(img, txt, x, y, size, col=NAVY, a=1.0, kind="H", ang=0):
    if a <= 0: return
    f = font(kind, size * SS); tw = f.getlength(txt)
    im = Image.new("RGBA", (int(tw + 40 * SS), int(size * 1.8 * SS)), (0, 0, 0, 0))
    ImageDraw.Draw(im).text((20 * SS, size * 0.9 * SS), txt, font=f, fill=col + (255,), anchor="lm")
    if ang: im = im.rotate(ang, resample=Image.BICUBIC, expand=True)
    sp = Sprite(im, pad=4, shadow=(0, 0), blur=1, sh_a=0)
    put(img, sp, x, y, 0, 1.0, a, shadow=False)

# ---------------- background: padded module wall ----------------
BGW, BGH = W + 2300, H + 260
def build_wall():
    h, w = BGH, BGW
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.array((226, 220, 205), np.float32)
    weave = (np.sin(xx * 1.6) * np.sin(yy * 1.6)) * 2.5 + noise(h, w, 0.7, 11) * 3 + noise(h, w, 18, 12) * 5
    pw_, ph_ = 470, 560
    u = (xx % pw_) / pw_; v = ((yy + 140) % ph_) / ph_
    pillow = np.sin(u * math.pi) ** 0.5 * np.sin(v * math.pi) ** 0.5
    light = 1 - 0.10 * yy / h
    img = base[None, None] * (0.86 + 0.16 * pillow)[..., None] * light[..., None] + weave[..., None]
    # seams with stitching
    seam_x = np.abs(((xx + pw_ / 2) % pw_) - pw_ / 2) < 1.6
    seam_y = np.abs((((yy + 140) + ph_ / 2) % ph_) - ph_ / 2) < 1.6
    img[seam_x | seam_y] *= 0.78
    st_x = (np.abs(((xx + pw_ / 2) % pw_) - pw_ / 2 - 9) < 1.3) & (((yy // 9) % 2) == 0)
    st_y = (np.abs((((yy + 140) + ph_ / 2) % ph_) - ph_ / 2 - 9) < 1.3) & (((xx // 9) % 2) == 0)
    img[st_x | st_y] *= 0.86
    r = np.random.default_rng(5)
    for _ in range(16):        # velcro squares (loop side: fuzzy grey, rounded, slight relief)
        x, y = int(r.uniform(40, w - 160)), int(r.uniform(260, h - 300)); s = int(r.uniform(44, 70))
        m = np.zeros((s, s), np.float32); cv2.rectangle(m, (4, 4), (s - 5, s - 5), 1.0, -1); m = cv2.GaussianBlur(m, (0, 0), 1.5)
        patch = (158 + noise(s, s, 0.5, x) * 16)[..., None] * np.array((0.98, 1.0, 1.03), np.float32)
        reg = img[y:y + s, x:x + s]; reg[:] = reg * (1 - m[..., None]) + patch * m[..., None]
    # handrails (blue-grey bars with brackets)
    for x in range(300, w, 1150):
        y0 = 120 + (x // 1150 % 2) * 900
        cv2.rectangle(img, (x, y0 + 8), (x + 34, y0 + 708), (110, 116, 126), -1)
        cv2.rectangle(img, (x - 8, y0), (x + 26, y0 + 700), (86, 116, 160), -1)
        cv2.rectangle(img, (x - 8, y0), (x + 2, y0 + 700), (126, 156, 198), -1)
        for yb in (y0 + 40, y0 + 660):
            cv2.rectangle(img, (x - 22, yb - 18), (x + 40, yb + 18), (170, 172, 178), -1)
    # cable loops
    for x0 in []:
        pts = np.array([(x0 + k * 14, 1500 + 120 * math.sin(k / 18 * math.pi)) for k in range(60)], np.int32)
        cv2.polylines(img, [pts + 6], False, (150, 144, 130), 12, cv2.LINE_AA)
        cv2.polylines(img, [pts], False, (40, 44, 52), 12, cv2.LINE_AA)
    vig = np.clip(1.08 - 0.5 * (((yy % H) - H / 2) / H) ** 2, 0.8, 1.1)
    return np.clip(img, 0, 255).astype(np.float32)
WALL = build_wall()

# ---------------- narration ----------------
voice, words, total = narrate(spec, lead=0.08)
LINES = spec["lines"]
CUTS = [ln["_s"] for ln in LINES[1:]]
PAN = 260; PAN_D = 0.32

def wt(ln, k):
    k = min(k, ln["_w1"] - ln["_w0"] - 1); return words[ln["_w0"] + k][1] - ln["_s"]

def kw(ln, word, after=0):
    """time (line-local) of the first caption word containing `word` (after index `after`)."""
    for i in range(ln["_w0"] + after, ln["_w1"]):
        if word.lower() in words[i][0].lower(): return words[i][1] - ln["_s"]
    return 0.0

def cam_pan(t):
    return sum(PAN * eout(np.clip((t - c + 0.02) / PAN_D, 0, 1)) for c in CUTS)

# ---------------- sprites ----------------
PENCIL = pencil_sprite()
P_STEAK_BIG = polaroid("steak", 560, 520, "seared steak?!", tape_ang=-5)
P_SPACE = polaroid("space", 520, 480, "outside = vacuum", tape_ang=6)
P_HELMET = polaroid("helmet", 270, 260, "helmet", 3)
P_GLOVE = polaroid("glove", 270, 260, "suit", -4)
P_TOOLS = polaroid("tools", 270, 260, "tools", 5)
P_STEAK = polaroid("steak", 280, 260, "seared steak", -3)
P_METAL = polaroid("metal", 280, 260, "hot metal", 4)
P_WELD = polaroid("weld", 280, 260, "welding fumes", -2)
NOTE_NOAIR = sticky(["NO AIR", "TO SNIFF!"], 270, YELLOW, 50)
NOTE_TRAIN = sticky(["FOR", "TRAINING"], 300, (150, 225, 255), 56)
NOTE_HOW = sticky(["HOW DO", "THEY KNOW?"], 280, (255, 170, 190), 46)

def airlock_card():
    w, h = 760, 640
    im = index_card(w, h); d = ImageDraw.Draw(im); S = SS
    d.text((30 * S, 38 * S), "AIRLOCK — REPRESS", font=font("L", 30 * S), fill=NAVY + (255,), anchor="lm")
    cx, cy, R = 280 * S, 360 * S, 200 * S
    d.ellipse([cx - R - 18 * S, cy - R - 18 * S, cx + R + 18 * S, cy + R + 18 * S], fill=(150, 156, 166, 255))
    d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=(205, 210, 218, 255), outline=(90, 96, 108, 255), width=4 * S)
    for k in range(12):
        a = k / 12 * 2 * math.pi; bx, by = cx + math.cos(a) * (R + 9 * S), cy + math.sin(a) * (R + 9 * S)
        d.ellipse([bx - 6 * S, by - 6 * S, bx + 6 * S, by + 6 * S], fill=(80, 84, 94, 255))
    d.ellipse([cx - 70 * S, cy - 70 * S, cx + 70 * S, cy + 70 * S], outline=(70, 74, 86, 255), width=14 * S)
    for k in range(4):
        a = k / 4 * 2 * math.pi + 0.4
        d.line([(cx, cy), (cx + math.cos(a) * 70 * S, cy + math.sin(a) * 70 * S)], fill=(70, 74, 86, 255), width=10 * S)
    d.ellipse([cx - 120 * S, cy - 150 * S, cx - 40 * S, cy - 110 * S], fill=(140, 190, 235, 255))
    # gauge face
    gx, gy, gr = 610 * S, 300 * S, 110 * S
    d.ellipse([gx - gr - 8 * S, gy - gr - 8 * S, gx + gr + 8 * S, gy + gr + 8 * S], fill=(60, 64, 74, 255))
    d.ellipse([gx - gr, gy - gr, gx + gr, gy + gr], fill=(252, 250, 244, 255))
    for k in range(11):
        a = math.radians(225 - k * 27)
        L = 22 if k % 5 == 0 else 12
        d.line([(gx + math.cos(a) * (gr - 6 * S), gy - math.sin(a) * (gr - 6 * S)),
                (gx + math.cos(a) * (gr - L * S), gy - math.sin(a) * (gr - L * S))], fill=NAVY + (255,), width=3 * S)
    d.arc([gx - gr + 14 * S, gy - gr + 14 * S, gx + gr - 14 * S, gy + gr - 14 * S], -45 - 27 * 2, -45, fill=(70, 190, 100, 255), width=8 * S)
    d.text((gx - 64 * S, gy + 70 * S), "0", font=font("L", 26 * S), fill=NAVY + (255,), anchor="mm")
    d.text((gx + 52 * S, gy + 70 * S), "1 atm", font=font("L", 22 * S), fill=NAVY + (255,), anchor="mm")
    d.text((gx, gy + gr + 44 * S), "PRESSURE", font=font("L", 24 * S), fill=NAVY + (255,), anchor="mm")
    return Sprite(im, pad=40, shadow=(14, 22), blur=14, sh_a=0.32), (610, 300, 110)
AIRLOCK, GAUGE = airlock_card()

def ox_card():
    w, h = 820, 700
    im = index_card(w, h); d = ImageDraw.Draw(im); S = SS
    d.text((30 * S, 38 * S), "BEST GUESS:", font=font("L", 30 * S), fill=NAVY + (255,), anchor="lm")
    g = glove_im(400)
    gd = np.asarray(g).astype(np.float32)
    # line-art glove: outline only, pencil grey
    a = gd[..., 3]; edge = cv2.morphologyEx((a > 128).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((7, 7), np.uint8))
    line = np.zeros_like(gd); line[..., :3] = (60, 70, 100); line[..., 3] = edge * 255
    li = Image.fromarray(line.astype(np.uint8), "RGBA")
    im.alpha_composite(li, (int(30 * S), int(140 * S)))
    return Sprite(im, pad=40, shadow=(14, 22), blur=14, sh_a=0.32)
OXCARD = ox_card()

def vial_sprite():
    w, h = 300, 560
    im = pil(w, h); d = ImageDraw.Draw(im); S = SS
    d.rounded_rectangle([60 * S, 120 * S, 240 * S, 540 * S], radius=70 * S, fill=(200, 230, 250, 150), outline=(120, 150, 180, 255), width=5 * S)
    d.rounded_rectangle([72 * S, 300 * S, 228 * S, 528 * S], radius=60 * S, fill=(150, 120, 220, 170))
    d.rounded_rectangle([86 * S, 140 * S, 112 * S, 480 * S], radius=12 * S, fill=(255, 255, 255, 140))
    d.rounded_rectangle([90 * S, 40 * S, 210 * S, 140 * S], radius=14 * S, fill=(176, 126, 80, 255))
    for y in range(52, 140, 18): d.line([(96 * S, y * S), (204 * S, y * S)], fill=(150, 104, 64, 255), width=2 * S)
    d.rectangle([66 * S, 330 * S, 234 * S, 450 * S], fill=(250, 248, 240, 255), outline=(180, 176, 166, 255), width=2 * S)
    d.text((150 * S, 372 * S), "SPACE", font=font("M", 44 * S), fill=NAVY + (255,), anchor="mm")
    d.text((150 * S, 420 * S), "smell #1", font=font("H", 32 * S), fill=RED + (255,), anchor="mm")
    return Sprite(im, pad=40, shadow=(14, 22), blur=14, sh_a=0.3)
VIAL = vial_sprite()

# ---------------- scenes ----------------
def sc_hook(img, ln, lt, t, dur):
    put(img, PENCIL, 880 + 20 * math.sin(t * 0.7), 1440 + 14 * math.sin(t * 0.9), -28 + 8 * math.sin(t * 0.5), 0.9)
    bx, by, ba = bob(t, 1)
    put(img, P_STEAK_BIG, 540 + bx, 1060 + by, -4 + ba)
    smell(img, 540 + bx, 905 + by, t, (250, 250, 250), n=3, h=130, spread=80, a=0.85, th=7)
    tape(img, "ASTRONAUTS SAY", 500, 230, 88, lt, -1, t)
    tape(img, "SPACE SMELLS LIKE", 540, 372, 112, lt, -1, t)
    tape(img, "SEARED STEAK", 560, 530, 140, lt, -1, t, kind="orange", ang=-2.5)
    bx, by, ba = bob(t, 9, 0.6)
    put(img, dymo("FLIGHT LOG · DAY 93", 30, "red"), 300 + bx, 1430 + by, 6 + ba)

def sc_tease(img, ln, lt, t, dur):
    float_in(img, P_SPACE, 540, 960, 3, lt, 0.0, t, 2, frm=(60, 120))
    k = kw(ln, "sniff")
    if lt > k:
        u = eout(seq(lt, k, 0.4))
        cx, cy = 540 + CAMX[0], 900
        ov = img.copy()
        cv2.ellipse(ov, (int(cx * 4), int(cy * 4)), (int(150 * 4), int(150 * 4)), -90, 0, 360 * u, RED, 14, cv2.LINE_AA, 2)
        img[:] = ov
        if u >= 1:
            mline(img, (cx - CAMX[0] - 105, cy - 105), (cx - CAMX[0] + 105, cy + 105), RED, 14)
    float_in(img, NOTE_NOAIR, 850, 1370, 9, lt, 0.3, t, 3, frm=(200, 60), spin=20)
    tape(img, "BUT NO ONE CAN", 520, 250, 100, lt, 0.0, t)
    tape(img, "SNIFF SPACE", 560, 400, 140, lt, k - 0.1, t, kind="orange")
    kq = kw(ln, "how")
    float_in(img, NOTE_HOW, 240, 1380, -8, lt, kq, t, 4, frm=(-200, 60), spin=-20)

def sc_suits(img, ln, lt, t, dur):
    tape(img, "AFTER A SPACEWALK", 540, 230, 100, lt, 0.0, t)
    tape(img, "THE SMELL CLINGS TO", 540, 375, 92, lt, kw(ln, "smell") - 0.1, t, kind="orange")
    bx, by, ba = bob(t, 25, 0.6)
    put(img, dymo("EVA COMPLETE", 34, "blue"), 760 + bx, 640 + by, 4 + ba, alpha=eout(seq(lt, 0.15, 0.4)))
    items = [(P_GLOVE, 230, 880, -6, "clings"), (P_HELMET, 800, 960, 5, "helmets"), (P_TOOLS, 420, 1330, 3, "tools")]
    for i, (sp, x, y, a, w_) in enumerate(items):
        k = kw(ln, w_) - 0.15
        float_in(img, sp, x, y, a, lt, k, t, 20 + i, frm=(0, 200), spin=14)
        if lt > k + 0.4:
            bx, by, _ = bob(t, 20 + i)
            smell(img, x + bx, y + by - 230, t, NAVY, n=2, h=90, spread=60, a=min(1, (lt - k - 0.4) * 3), th=5, seed=i)
    put(img, PENCIL, 860 + 14 * math.sin(t * 0.6), 1430 + 10 * math.sin(t * 0.8), 160 + 6 * math.sin(t * 0.4), 0.85)

def sc_airlock(img, ln, lt, t, dur):
    tape(img, "WHEN THE AIRLOCK", 540, 230, 100, lt, 0.0, t)
    tape(img, "FILLS WITH AIR", 540, 380, 124, lt, kw(ln, "fills") - 0.1, t, kind="orange")
    bx, by, ba = bob(t, 30)
    x, y = 540 + bx, 1050 + by
    float_in(img, AIRLOCK, 540, 1050, -2, lt, 0.0, t, 30, frm=(0, 120), spin=6)
    # gauge needle (screen space, approx: card nearly upright)
    k0 = kw(ln, "fills"); k1 = kw(ln, "again") + 0.3
    u = ease(seq(lt, k0, max(0.5, k1 - k0)))
    gx, gy, gr = GAUGE
    ang = -2 + ba
    ca, sa = math.cos(math.radians(-ang)), math.sin(math.radians(-ang))
    lx, ly = gx - 760 / 2, gy - 640 / 2
    px, py = x + lx * ca - ly * sa, y + lx * sa + ly * ca
    if lt > 0.25:
        na = math.radians(225 - 270 * u * 0.95)
        mline(img, (px, py), (px + math.cos(na) * (gr - 24), py - math.sin(na) * (gr - 24)), RED, 7)
        ov = img.copy(); cv2.circle(ov, (int((px + CAMX[0]) * 4), int(py * 4)), 40, NAVY, -1, cv2.LINE_AA, 2); img[:] = ov
    kw_ = kw(ln, "whiff") - 0.2
    if lt > kw_:
        p = eout(seq(lt, kw_, 0.4))
        smell(img, x - 260, y - 60, t, NAVY, n=3, h=200 * p, spread=70, a=p, th=7)
        hand(img, "whiff!", x + 120, y + 410, 90, RED, p, kind="M", ang=6)

def sc_compare(img, ln, lt, t, dur):
    tape(img, "THEY COMPARE IT TO", 540, 230, 96, lt, 0.0, t)
    items = [(P_STEAK, 250, 760, -5, "steak"), (P_METAL, 820, 980, 4, "metal"), (P_WELD, 380, 1300, 2, "welding")]
    for i, (sp, x, y, a, w_) in enumerate(items):
        k = kw(ln, w_) - 0.25
        float_in(img, sp, x, y, a, lt, k, t, 40 + i, frm=(-180 if i % 2 == 0 else 180, 60), spin=-12 if i % 2 == 0 else 12)
    k = kw(ln, "welding")
    if lt > k + 0.6:
        bx, by, _ = bob(t, 42)
        put(img, dymo("ALL REPORTED", 30, "black"), 820 + bx * 0.5, 1420 + by * 0.5, -4)

OX_ATOMS = [(0.2, -0.3), (0.45, -0.38), (0.62, -0.2), (0.33, 0.05), (0.7, 0.1), (0.15, 0.2)]
def sc_oxygen(img, ln, lt, t, dur):
    tape(img, "THE BEST GUESS?", 540, 230, 104, lt, 0.0, t)
    k1 = kw(ln, "oxygen") - 0.15
    tape(img, "LONE OXYGEN ATOMS", 540, 380, 104, lt, k1, t, kind="orange")
    bx, by, ba = bob(t, 50, 0.6)
    cx, cy = 540 + bx, 1060 + by
    put(img, OXCARD, cx, cy, -1 + ba)
    # glove line-art sits at card-left; atoms drift in and stick around it
    gx, gy = cx - 410 + 30 + 200, cy - 350 + 140 + 200
    for i, (ax, ay) in enumerate(OX_ATOMS):
        ts = k1 + 0.15 * i
        u = eout(seq(lt, ts, 0.7))
        if u <= 0: continue
        sx, sy = gx + (ax - 0.4) * 400, gy + ay * 400
        fx, fy = sx - 260 + 520 * (i % 2), sy - 300
        x = fx + (sx - fx) * u; y = fy + (sy - fy) * u
        ov = img.copy()
        cv2.circle(ov, (int((x + CAMX[0]) * 4), int(y * 4)), 26 * 4, RED, -1, cv2.LINE_AA, 2)
        cv2.circle(ov, (int((x + CAMX[0] - 7) * 4), int((y - 8) * 4)), 8 * 4, (255, 170, 150), -1, cv2.LINE_AA, 2)
        img[:] = img * (1 - min(1, u * 3)) + ov * min(1, u * 3)
        hand(img, "O", x + 1, y + 2, 30, WHITE, min(1, u * 3), kind="L")
    k2 = kw(ln, "reacting") - 0.1
    if lt > k2:
        p = eout(seq(lt, k2, 0.4))
        hand(img, "O + O2", cx + 240, cy - 120, 66, NAVY, p, kind="H")
        mline(img, (cx + 200, cy - 40), (cx + 200, cy + 50), NAVY, 7, p)
        mline(img, (cx + 180, cy + 25), (cx + 200, cy + 50), NAVY, 7, p); mline(img, (cx + 220, cy + 25), (cx + 200, cy + 50), NAVY, 7, p)
        hand(img, "O3 = ozone tang", cx + 200, cy + 120, 56, RED, p, kind="H")
        smell(img, cx + 200, cy + 250, t, NAVY, n=2, h=80, spread=60, a=p, th=5)
        put(img, dymo("STATION AIR", 28, "blue"), cx + 210, cy - 230, 3, alpha=p)

def sc_chemist(img, ln, lt, t, dur):
    tape(img, "NASA EVEN HIRED", 540, 230, 100, lt, 0.0, t)
    tape(img, "A CHEMIST", 540, 385, 140, lt, kw(ln, "chemist") - 0.15, t, kind="orange")
    k = kw(ln, "recreate") - 0.2
    float_in(img, VIAL, 420, 1080, -8, lt, 0.1, t, 60, frm=(0, 220), spin=-16)
    bx, by, _ = bob(t, 60)
    if lt > k:
        p = eout(seq(lt, k, 0.5))
        smell(img, 420 + bx + 20, 760 + by, t, (120, 80, 200), n=3, h=170 * p, spread=50, a=p, th=7)
        hand(img, "recreated on Earth", 520, 1430, 54, NAVY, p, kind="H", ang=3)
    float_in(img, NOTE_TRAIN, 800, 1000, 8, lt, kw(ln, "training") - 0.25, t, 61, frm=(220, 0), spin=18)

def click_at(ln): return wt(ln, 2) - 0.03

def sc_end(img, ln, lt, t, dur):
    ca = click_at(ln); on = eout(seq(lt, ca, 0.22))
    tape(img, "SOUNDS FAKE?", 540, 250, 130, lt, 0.0, t)
    tape(img, "IT'S TRUE.", 540, 420, 150, lt, ca - 0.08, t, kind="orange", d=0.25)
    # panel
    bx, by, ba = bob(t, 70, 0.5)
    x, y = 540 + bx + CAMX[0], 1000 + by
    w, h = 720, 440
    x0, y0 = int(x - w / 2), int(y - h / 2)
    ov = img.copy()
    cv2.rectangle(img, (x0 + 14, y0 + 24), (x0 + w + 14, y0 + h + 24), (0, 0, 0), -1)
    img[:] = ov * 0.7 + img * 0.3
    panel = grad(h, w, (196, 200, 206), (150, 156, 164)) + noise(h, w, 0.6, 7)[..., None] * 0 + \
        (np.sin(np.arange(w)[None, :] * 0.7) * 2)[..., None]
    X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w), min(H, y0 + h)
    if X1 > X0:
        img[Y0:Y1, X0:X1] = panel[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    for sx, sy in ((26, 26), (w - 26, 26), (26, h - 26), (w - 26, h - 26)):
        cv2.circle(img, (x0 + sx, y0 + sy), 12, (110, 114, 122), -1, cv2.LINE_AA)
        cv2.line(img, (x0 + sx - 7, y0 + sy - 7), (x0 + sx + 7, y0 + sy + 7), (60, 62, 70), 3, cv2.LINE_AA)
    put(img, dymo("FAKE", 44, "black"), x - CAMX[0] - 210, y - 110, 0, alpha=1.0)
    put(img, dymo("TRUE", 44, "red" if on < 0.5 else "black"), x - CAMX[0] + 210, y - 110, 0, alpha=1.0)
    # guard rails
    for gx_ in (-70, 70):
        cv2.rectangle(img, (int(x + gx_ - 10), int(y - 40)), (int(x + gx_ + 10), int(y + 120)), (90, 94, 104), -1)
    # base nut
    cv2.circle(img, (int(x), int(y + 60)), 52, (70, 74, 82), -1, cv2.LINE_AA)
    cv2.circle(img, (int(x), int(y + 60)), 38, (170, 174, 182), -1, cv2.LINE_AA)
    ang = math.radians(-40 + 80 * on)
    tx, ty = x + math.sin(ang) * 190, y + 60 - math.cos(ang) * 190
    ov = img.copy()
    cv2.line(ov, (int(x * 4), int((y + 60) * 4)), (int(tx * 4), int(ty * 4)), (40, 42, 48), 34, cv2.LINE_AA, 2)
    cv2.line(ov, (int(x * 4), int((y + 60) * 4)), (int(tx * 4), int(ty * 4)), (205, 208, 214), 24, cv2.LINE_AA, 2)
    cv2.circle(ov, (int(tx * 4), int(ty * 4)), 26 * 4, (40, 42, 48), -1, cv2.LINE_AA, 2)
    cv2.circle(ov, (int(tx * 4), int(ty * 4)), 22 * 4, (232, 234, 238), -1, cv2.LINE_AA, 2)
    cv2.circle(ov, (int((tx - 7) * 4), int((ty - 7) * 4)), 7 * 4, (255, 255, 255), -1, cv2.LINE_AA, 2)
    img[:] = ov
    lamp = mix(RED, GREEN, on); ly = y + 170
    cv2.circle(img, (int(x), int(ly)), 30, (50, 52, 60), -1, cv2.LINE_AA)
    cv2.circle(img, (int(x), int(ly)), 22, lamp, -1, cv2.LINE_AA)
    g = np.exp(-radial(160, 160, 80, 80, 45) ** 2)[..., None] * np.array(lamp, np.float32) * 0.6
    gy0, gx0 = int(ly - 80), int(x - 80)
    if 0 <= gx0 and gx0 + 160 <= W: img[gy0:gy0 + 160, gx0:gx0 + 160] += g
    cv2.circle(img, (int(x - 7), int(ly - 7)), 6, (255, 255, 255), -1, cv2.LINE_AA)
    if lt > ca + 0.3:
        bx2, by2, _ = bob(t, 71)
        put(img, dymo("FOLLOW FOR MORE", 40, "red"), 540 + bx2, 1400 + by2, -2, alpha=eout(seq(lt, ca + 0.3, 0.3)))
    put(img, PENCIL, 300 + 14 * math.sin(t * 0.6), 1460, -20 + 6 * math.sin(t * 0.4), 0.85)

SCN = {"hook": sc_hook, "tease": sc_tease, "suits": sc_suits, "airlock": sc_airlock, "compare": sc_compare,
       "oxygen": sc_oxygen, "chemist": sc_chemist, "end": sc_end}

# ---------------- music ----------------
n = len(voice); music = np.zeros(n, np.float32)
rngm = np.random.default_rng(1)
def ep(at, midi, dur=1.6, g=0.03):
    f = 440 * 2 ** ((midi - 69) / 12); x = np.arange(int(dur * SR)) / SR
    s = (np.sin(2 * np.pi * f * x + 0.6 * np.sin(2 * np.pi * f * 2 * x) * np.exp(-x * 6)) +
         0.18 * np.sin(2 * np.pi * f * 3 * x) * np.exp(-x * 5)) * np.exp(-x * 2.2) * (1 + 0.15 * np.sin(2 * np.pi * 5 * x))
    place(music, at, (s * np.minimum(1, x / 0.005)).astype(np.float32), g)
def kick(at, g=0.12):
    x = np.arange(int(0.35 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (48 + 70 * np.exp(-x * 30)) * x) * np.exp(-x * 9)).astype(np.float32), g)
def snap(at, g=0.05):
    x = np.arange(int(0.18 * SR)) / SR; nz = rngm.normal(0, 1, len(x))
    nz = nz - np.convolve(nz, np.ones(8) / 8, mode="same")
    place(music, at, (nz * np.exp(-x * 30)).astype(np.float32), g)
def velcro(at, g=0.16, dur=0.38):
    m = int(dur * SR); x = np.arange(m) / SR
    nz = rngm.normal(0, 1, m); nz = nz - np.convolve(nz, np.ones(4) / 4, mode="same")
    crack = np.zeros(m)
    for c in rngm.uniform(0, dur, 90): i = int(c * SR); crack[i:i + 60] += rngm.uniform(0.4, 1.0)
    env = np.minimum(1, x / 0.03) * np.minimum(1, (dur - x) / 0.08)
    place(music, max(0, at - 0.06), (nz * (0.3 + crack) * env).astype(np.float32), g)
def shutter(at, g=0.12):
    x = np.arange(int(0.25 * SR)) / SR
    clk = rngm.normal(0, 1, len(x)) * (np.exp(-x * 200) + 0.6 * np.exp(-np.maximum(0, x - 0.06) * 160) * (x > 0.06))
    whr = np.sin(2 * np.pi * (900 + 400 * x) * x) * 0.15 * (x > 0.08) * np.exp(-np.maximum(0, x - 0.08) * 14)
    place(music, max(0, at), (clk + whr).astype(np.float32), g)
CH = [[53, 57, 60, 64], [52, 55, 59, 62], [50, 53, 57, 60], [48, 52, 55, 59]]   # Fmaj7 Em7 Dm7 Cmaj7
BPM = 84; BEAT = 60 / BPM; BAR = 4 * BEAT
for bi in range(int(total / BAR) + 1):
    t0 = bi * BAR; ch = CH[bi % 4]
    for j, m_ in enumerate(ch): ep(t0 + j * 0.018, m_ + 12, 2.6, 0.022)
    ep(t0 + 2.5 * BEAT, ch[2] + 12, 1.2, 0.014); ep(t0 + 3 * BEAT, ch[3] + 12, 1.0, 0.014)
    ep(t0, ch[0] - 12, 1.6, 0.05); ep(t0 + 2 * BEAT, ch[0] - 12, 1.2, 0.035)
    for k in range(4):
        tt = t0 + k * BEAT
        if tt < total - 0.4:
            if k in (0, 2): kick(tt, 0.11)
            else: snap(tt, 0.045)
# station fan hum
hum = np.convolve(rngm.normal(0, 1, n), np.ones(40) / 40, mode="same") * 0.6 + 0.2 * np.sin(2 * np.pi * 118 * np.arange(n) / SR)
music += (hum * 0.05).astype(np.float32)
hook_hit(music, 0.3); shutter(0.02, 0.1)
for i, ln in enumerate(LINES):
    s0 = ln["_s"]; typ = ln["scene"]["type"]
    if i > 0: velcro(s0, 0.15); whoosh(music, s0, 0.06, 0.3)
    if typ == "suits":
        for w_ in ("clings", "helmets", "tools"): shutter(s0 + kw(ln, w_) - 0.15, 0.1)
    if typ == "compare":
        for w_ in ("steak", "metal", "welding"): shutter(s0 + kw(ln, w_) - 0.25, 0.1)
    if typ == "airlock":
        k0 = s0 + kw(ln, "fills"); x = np.arange(int(1.2 * SR)) / SR
        hiss = rngm.normal(0, 1, len(x)); hiss = hiss - np.convolve(hiss, np.ones(3) / 3, mode="same")
        place(music, k0, (hiss * np.minimum(1, x / 0.2) * np.minimum(1, (1.2 - x) / 0.3)).astype(np.float32), 0.07)
    if typ == "oxygen":
        k1 = s0 + kw(ln, "oxygen") - 0.15
        for j in range(6): ep(k1 + 0.15 * j + 0.5, 84 + (0, 2, 4, 7, 9, 12)[j], 0.6, 0.03)
    if typ == "end":
        c = s0 + click_at(ln); kick(c, 0.16); snap(c, 0.12)
        for j, m_ in enumerate((60, 64, 67, 72, 76)): ep(c + 0.05 + j * 0.06, m_ + 12, 1.0, 0.035)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
_CW = {}
def cap_word(wd, size):
    k = (wd, size)
    if k not in _CW:
        f = font("M", size * SS); tw = f.getlength(wd); pad = 16 * SS
        im = Image.new("L", (int(tw + 2 * pad), int(size * 1.5 * SS + 2 * pad)), 0)
        ImageDraw.Draw(im).text((pad, pad + size * 0.75 * SS), wd, font=f, fill=255, anchor="lm")
        m = np.asarray(im.resize((im.size[0] // SS, im.size[1] // SS), Image.LANCZOS)).astype(np.float32) / 255
        o = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        _CW[k] = (m, o, int(tw / SS), 16)
    return _CW[k]

def blendm(img, x0, y0, col, a):
    h, w = a.shape; X0, Y0 = max(0, x0), max(0, y0); X1, Y1 = min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    aa = a[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None]
    img[Y0:Y1, X0:X1] = img[Y0:Y1, X0:X1] * (1 - aa) + np.array(col, np.float32) * aa

def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0].upper() for i in g]; size = 82
    def width(sz): return sum(cap_word(w_, sz)[2] for w_ in ws) + 28 * (len(ws) - 1)
    while width(size) > 940 and size > 46: size -= 4
    x = (W - width(size)) / 2
    for i, w_ in zip(g, ws):
        m, o, tw, pad = cap_word(w_, size); act = words[i][1] <= t < words[i][2]
        x0, y0 = int(x - pad), int(CAP_Y - m.shape[0] / 2)
        if act:
            hl = np.zeros_like(m); hh_ = m.shape[0]
            pts = np.array([(pad - 10, int(hh_ * 0.22)), (pad + tw + 12, int(hh_ * 0.18)), (pad + tw + 8, int(hh_ * 0.86)), (pad - 14, int(hh_ * 0.9))], np.int32)
            cv2.fillPoly(hl, [pts], 1.0, cv2.LINE_AA)
            blendm(img, x0, y0, HILITE, hl * 0.92)
        blendm(img, x0 + 3, y0 + 6, (0, 0, 0), cv2.GaussianBlur(o, (0, 0), 5) * 0.35)
        blendm(img, x0, y0, WHITE, o)
        blendm(img, x0, y0, NAVY, m)
        x += tw + 28

# ---------------- frame ----------------
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = np.clip(1.12 - 0.55 * (((XX - W / 2) / W) ** 2 + ((YY - H * 0.48) / H) ** 2) * 2.0, 0.6, 1.08)[..., None]
rng = np.random.default_rng(3)
GRAIN = [rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32) for _ in range(4)]

def background(t, pan):
    ox = 80 + pan + 30 * math.sin(t * 0.21); oy = 130 + 40 * math.sin(t * 0.17)
    M = np.float32([[1, 0, -ox], [0, 1, -oy]])
    return cv2.warpAffine(WALL, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

def frame_img(t, fi):
    ln = active_line(spec, t, lead=0.0) or LINES[0]; i = LINES.index(ln)
    lt = max(0.0, t - ln["_s"]) if i else t
    dur = ln["_se"] - ln["_s"]
    pan = cam_pan(t)
    img = background(t, pan)
    # foreground follows the pan: new scene slides in from the right during the cut
    CAMX[0] = PAN * 3.2 * (1 - eout(np.clip(lt / PAN_D, 0, 1))) if i > 0 else 0.0
    SCN[ln["scene"]["type"]](img, ln, lt, t, dur)
    CAMX[0] = 0.0
    if i > 0 and lt < PAN_D:
        k = int(1 + 60 * math.sin(math.pi * lt / PAN_D))
        if k > 2: img = cv2.blur(img, (k, 1))
    img *= VIG
    # top label + mission clock
    put(img, dymo("SOUNDS FAKE · EXP 93", 26, "black"), 250, 80, 0, shadow=True)
    hand(img, f"MET 00:{int(t) // 60:02d}:{int(t) % 60:02d}", 880, 80, 32, NAVY, 0.75, kind="L")
    # progress: orange stitching along a dashed seam
    y = 1872; x0, x1 = 70, W - 70; px = x0 + (x1 - x0) * t / total
    for xx in range(x0, x1, 22):
        cv2.line(img, (xx, y), (xx + 12, y), (150, 140, 120), 3, cv2.LINE_AA)
        if xx + 12 <= px: cv2.line(img, (xx, y), (xx + 14, y), ORANGE, 7, cv2.LINE_AA)
    cv2.circle(img, (int(px), y), 9, NAVY, -1, cv2.LINE_AA)
    caption(img, t)
    g = cv2.resize(GRAIN[fi % 4], (W, H), interpolation=cv2.INTER_NEAREST)
    img += g[..., None] * 2.2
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
