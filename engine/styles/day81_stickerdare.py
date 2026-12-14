"""Day 81 — STICKER-DARE style (you can't hum with your mouth closed and your nose pinched).
A bright 'dare app' built from a vinyl sticker pack:
- every element is a glossy DIE-CUT VINYL STICKER: content drawn 2x supersampled, a white die-cut border grown from
  its alpha (dilation, so letters merge into one blob), a thin grey cut edge, a diagonal gloss streak, and a soft
  navy drop shadow whose offset follows the sticker's 'lift' (stickers slap down: scale 1.35 -> 1 with overshoot,
  shadow shrinking as they land, a tiny rotation wobble);
- candy flat palette (sky, lilac, mint, lemon, bubblegum) with a drifting halftone dot grid; navy ink outlines;
- app chrome: a 'DARE #81' header pill and a pulsing REC chip, a HUM-O-METER card whose 15 rounded bars bounce while
  the hum is on and collapse to dots when the hum dies, status chips (MOUTH: SHUT / NOSE: OPEN) with drawn ticks/crosses;
- mascot: an original round lemon face sticker (dot eyes, blush, button nose) that hums, strains and puffs its cheeks;
  a magenta clothespin sticker clamps its nose; air puffs leave the nostrils; vocal cords drawn top-down as a
  stylised V that buzzes while air flows through it;
- type: Bricolage Grotesque 96pt ExtraBold for sticker words, Space Mono Bold for UI labels;
- transitions: circular reveal from the caption card with a white sticker-edge ring; pop + whoosh on cuts;
- ending: an app toggle switch sticker; the mascot is the knob, sliding FAKE -> TRUE, track turns mint.
Music: original 112 bpm C-major-pentatonic marimba bed with kick/clap/shaker, sticker pops, and a synth hum that
chokes when the nose is pinched.
Usage: python3 engine/styles/day81_stickerdare.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

NAVY = (32, 28, 78); WHITE = (255, 255, 255); MAG = (240, 46, 122); RED = (236, 58, 58)
SKY = (122, 192, 255); LILAC = (186, 164, 255); MINT = (96, 222, 170); LEMON = (255, 222, 92)
PINK = (255, 128, 178); ORANGE = (255, 150, 80); CREAM = (255, 248, 232)
DEEPMINT = (30, 170, 120)

_F = {}
BRI = "BricolageGrotesque-VF.ttf"; MONO = "SpaceMono-Bold.ttf"
def F(name, s):
    s = max(4, int(s)); k = (name, s)
    if k not in _F:
        f = ImageFont.truetype(f"{FONTS}/{name}", s)
        if name == BRI: f.set_variation_by_name("96pt ExtraBold")
        _F[k] = f
    return _F[k]

# ---------------- sticker machinery ----------------
SS = 2
class Pen:
    def __init__(s, im, ox, oy): s.d = ImageDraw.Draw(im); s.ox = ox; s.oy = oy
    def p(s, x, y): return ((x + s.ox) * SS, (y + s.oy) * SS)
    def box(s, x0, y0, x1, y1): a = s.p(x0, y0); b = s.p(x1, y1); return (a[0], a[1], b[0], b[1])
    def ell(s, cx, cy, rx, ry, fill=None, outline=None, width=0):
        s.d.ellipse(s.box(cx - rx, cy - ry, cx + rx, cy + ry), fill=fill, outline=outline, width=int(width * SS))
    def rr(s, x0, y0, x1, y1, r, fill=None, outline=None, width=0):
        s.d.rounded_rectangle(s.box(x0, y0, x1, y1), radius=int(r * SS), fill=fill, outline=outline, width=int(width * SS))
    def poly(s, pts, fill=None, outline=None, width=0):
        q = [s.p(x, y) for x, y in pts]
        if fill is not None: s.d.polygon(q, fill=fill)
        if outline is not None and width: s.line(pts + [pts[0]], outline, width)
    def line(s, pts, fill, width):
        q = [s.p(x, y) for x, y in pts]; w = int(width * SS)
        s.d.line(q, fill=fill, width=w, joint="curve")
        for x, y in (q[0], q[-1]): s.d.ellipse((x - w / 2, y - w / 2, x + w / 2, y + w / 2), fill=fill)
    def text(s, x, y, t, font, size, fill, anchor="mm", stroke=0, sfill=None):
        s.d.text(s.p(x, y), t, font=F(font, size * SS), fill=fill, anchor=anchor,
                 stroke_width=int(stroke * SS), stroke_fill=sfill)

def _gloss(w, h, seed=0):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    c = (w + 0.55 * h) * (0.28 + 0.1 * (seed % 3))
    d = np.abs(xx + 0.55 * yy - c)
    band = np.clip(1 - d / (0.06 * (w + h) + 6), 0, 1) ** 1.5
    d2 = np.abs(xx + 0.55 * yy - c - 0.11 * (w + h))
    band += 0.5 * np.clip(1 - d2 / (0.018 * (w + h) + 3), 0, 1)
    return band

def make_sticker(fn, w, h, border=16, gloss=0.2, seed=0, plain=False):
    """fn(pen) draws in a w x h box. Returns an RGBA PIL image (with white die-cut border unless plain)."""
    pad = border + 8
    W2, H2 = int(w + 2 * pad), int(h + 2 * pad)
    big = Image.new("RGBA", (W2 * SS, H2 * SS), (0, 0, 0, 0))
    fn(Pen(big, pad, pad))
    im = big.resize((W2, H2), Image.LANCZOS)
    if plain: return im
    a = np.asarray(im)[..., 3]
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * border + 1, 2 * border + 1))
    outer = cv2.dilate((a > 40).astype(np.uint8) * 255, k)
    outer = cv2.morphologyEx(outer, cv2.MORPH_CLOSE, k)
    outer = cv2.GaussianBlur(outer.astype(np.float32), (0, 0), 1.1) / 255.0
    outer = np.clip((outer - 0.5) * 2.2 + 0.5, 0, 1)
    er = cv2.erode(outer, np.ones((5, 5), np.uint8))
    ring = np.clip(outer - er, 0, 1)[..., None]
    base = np.ones((H2, W2, 3), np.float32) * 255 * (1 - ring * 0.2) + np.array((180, 180, 205), np.float32) * ring * 0.2
    c = np.asarray(im).astype(np.float32)
    ca = c[..., 3:4] / 255
    rgb = base * (1 - ca) + c[..., :3] * ca
    g = _gloss(W2, H2, seed)[..., None] * gloss
    rgb = rgb * (1 - g) + 255 * g
    out = np.dstack([np.clip(rgb, 0, 255), outer * 255]).astype(np.uint8)
    return Image.fromarray(out, "RGBA")

_SC = {}
def cached(key, fn, *a, **k):
    if key not in _SC: _SC[key] = make_sticker(fn, *a, **k)
    return _SC[key]

def put(canvas, st, cx, cy, s=1.0, rot=0.0, lift=1.0, alpha=1.0, shadow=True):
    if s <= 0.02 or alpha <= 0.01: return
    im = st
    if abs(s - 1) > 1e-3:
        im = im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.BILINEAR)
    if abs(rot) > 0.05: im = im.rotate(rot, Image.BICUBIC, expand=True)
    x = int(round(cx - im.width / 2)); y = int(round(cy - im.height / 2))
    A_ = np.asarray(im.getchannel("A")).astype(np.float32)
    if alpha < 1: A_ = A_ * alpha
    if shadow:
        sh = cv2.GaussianBlur(A_, (0, 0), 4 + 6 * lift) * (0.30 + 0.06 * lift)
        m = Image.fromarray(np.clip(sh, 0, 255).astype(np.uint8), "L")
        canvas.paste(NAVY, (x + int(4 + 8 * lift), y + int(7 + 14 * lift), x + int(4 + 8 * lift) + im.width,
                            y + int(7 + 14 * lift) + im.height), m)
    canvas.paste(im.convert("RGB"), (x, y), Image.fromarray(A_.astype(np.uint8), "L"))

def slap(lt, t0, dur=0.38):
    """sticker slap: returns (scale, lift, rot_wobble, alpha) at local time lt for a slap starting at t0."""
    if lt < t0: return 0.0, 1.0, 0.0, 0.0
    u = (lt - t0) / dur
    if u >= 1: return 1.0, 0.0, 0.0, 1.0
    s = 1.35 - 0.35 * back(u, 2.2) if u > 0 else 1.35
    return s, 1 - eout(u), 6 * math.sin(u * 9) * (1 - u), min(1.0, u * 5)

# ---------------- background ----------------
def make_bg(col):
    yy, xx = np.mgrid[0:H + 40, 0:W].astype(np.float32)
    base = np.array(col, np.float32)
    r = np.hypot(xx - W / 2, yy - H * 0.42) / 1300
    img = base * (1.06 - 0.16 * r[..., None] ** 1.6)
    gx = (xx % 40) - 20; gy = (yy % 40) - 20
    dot = np.clip(5.5 - np.hypot(gx, gy), 0, 1)[..., None]
    img = img * (1 - 0.09 * dot)
    return np.clip(img, 0, 255).astype(np.uint8)
_BG = {}
def bg(col, t):
    if col not in _BG: _BG[col] = make_bg(col)
    off = int((t * 22) % 40)
    return Image.fromarray(_BG[col][40 - off: 40 - off + H])

# ---------------- elements ----------------
def text_sticker(text, size, fill, stroke=7, sfill=NAVY, font=BRI, border=18, seed=0):
    f = F(font, size); w = f.getlength(text) + 2 * stroke + 8; h = size * 1.12 + 2 * stroke
    def fn(p): p.text(w / 2, h / 2, text, font, size, fill, stroke=stroke, sfill=sfill)
    return cached(("txt", text, size, fill, stroke, sfill, font, border), fn, w, h, border=border, seed=seed)

def pill(text, size, fill, ink=WHITE, font=BRI, padx=34, pady=16, icon=None, seed=1, border=14):
    f = F(font, size); tw = f.getlength(text); iw = size * 1.15 if icon else 0
    w = tw + 2 * padx + iw; h = size * 1.1 + 2 * pady
    def fn(p):
        p.rr(0, 0, w, h, h / 2, fill=fill, outline=NAVY, width=6)
        x0 = padx
        if icon:
            cx, cy, r = x0 + size * 0.45, h / 2, size * 0.45
            if icon == "x":
                p.ell(cx, cy, r, r, fill=RED, outline=NAVY, width=4)
                k = r * 0.45; p.line([(cx - k, cy - k), (cx + k, cy + k)], WHITE, 7); p.line([(cx - k, cy + k), (cx + k, cy - k)], WHITE, 7)
            elif icon == "ok":
                p.ell(cx, cy, r, r, fill=DEEPMINT, outline=NAVY, width=4)
                p.line([(cx - r * 0.45, cy + r * 0.02), (cx - r * 0.1, cy + r * 0.36), (cx + r * 0.5, cy - r * 0.38)], WHITE, 7)
            x0 += iw
        p.text(x0 + tw / 2, h / 2 + size * 0.02, text, font, size, ink)
    return cached(("pill", text, size, fill, ink, font, icon), fn, w, h, border=border, seed=seed)

def face_sticker(mouth="smile", eyes="dot", puff=0.0, blush=1.0, r=230):
    """original round mascot face. mouth: smile / hum / strain / open; eyes: dot / squeeze / wide."""
    key = ("face", mouth, eyes, round(puff, 2), r)
    if key in _SC: return _SC[key]
    w = h = 2 * r + 40
    def fn(p):
        cx, cy = w / 2, h / 2
        rx = r * (1 + 0.06 * puff)
        p.ell(cx, cy, rx, r, fill=LEMON, outline=NAVY, width=9)
        p.ell(cx + rx * 0.22, cy + r * 0.28, rx * 0.62, r * 0.5, fill=(255, 205, 70))
        p.ell(cx, cy, rx - 4.5, r - 4.5, outline=NAVY, width=0)
        p.ell(cx - rx * 0.3, cy - r * 0.42, rx * 0.2, r * 0.1, fill=(255, 240, 170))
        # cheeks
        cr = r * (0.16 + 0.12 * puff)
        for sx in (-1, 1):
            p.ell(cx + sx * rx * (0.56 + 0.05 * puff), cy + r * 0.2, cr * 1.15, cr * 0.85, fill=PINK)
        # eyes
        ey = cy - r * 0.2
        for sx in (-1, 1):
            ex = cx + sx * r * 0.38
            if eyes == "squeeze":
                k = r * 0.1
                p.line([(ex - sx * k, ey - k), (ex + sx * k, ey), (ex - sx * k, ey + k)], NAVY, 12)
            else:
                er = r * (0.085 if eyes == "dot" else 0.11)
                p.ell(ex, ey, er, er * 1.15, fill=NAVY)
                p.ell(ex - er * 0.35, ey - er * 0.4, er * 0.32, er * 0.32, fill=WHITE)
        # nose (button)
        ny = cy + r * 0.08
        p.ell(cx, ny, r * 0.15, r * 0.12, fill=ORANGE, outline=NAVY, width=7)
        p.ell(cx - r * 0.045, ny + r * 0.03, r * 0.025, r * 0.025, fill=NAVY)
        p.ell(cx + r * 0.045, ny + r * 0.03, r * 0.025, r * 0.025, fill=NAVY)
        my = cy + r * 0.42
        if mouth == "smile":
            pts = [(cx - r * 0.2 + r * 0.4 * k / 20, my + r * 0.09 * math.sin(math.pi * k / 20)) for k in range(21)]
            p.line(pts, NAVY, 10)
        elif mouth == "hum":
            pts = [(cx - r * 0.2 + r * 0.4 * k / 30, my + r * 0.035 * math.sin(k / 30 * 4 * math.pi)) for k in range(31)]
            p.line(pts, NAVY, 10)
        elif mouth == "strain":
            pts = [(cx - r * 0.2 + r * 0.4 * k / 8, my + (r * 0.035 if k % 2 else -r * 0.035)) for k in range(9)]
            p.line(pts, NAVY, 9)
        else:
            p.ell(cx, my, r * 0.13, r * 0.11, fill=NAVY)
    _SC[key] = make_sticker(fn, w, h, border=18, seed=2); return _SC[key]

def pin_sticker(opening=0.0):
    """magenta clothespin, vertical, jaws at the bottom; opening 0 = clamped."""
    key = ("pin", round(opening, 2))
    if key in _SC: return _SC[key]
    w, h = 170, 250
    def fn(p):
        cx = w / 2; o = 18 * opening
        for sx in (-1, 1):
            top_in = cx + sx * (6 + 10 * opening); top_out = cx + sx * (46 + 10 * opening)
            mid_in = cx + sx * 8; mid_out = cx + sx * 50
            bot_in = cx + sx * (36 + o); bot_out = cx + sx * (70 + o)
            pts = [(top_in, 6), (top_out, 6), (mid_out, 120), (bot_out, h - 8), (bot_in, h - 8), (mid_in + sx * 4, 150), (mid_in, 120)]
            p.poly(pts, fill=MAG, outline=NAVY, width=7)
            p.line([(cx + sx * 26, 26), (cx + sx * 30, 96)], (255, 150, 195), 7)
        p.rr(cx - 50, 104, cx + 50, 146, 18, fill=(210, 214, 230), outline=NAVY, width=6)
        for k in range(4): p.line([(cx - 40 + k * 26, 111), (cx - 28 + k * 26, 139)], NAVY, 4)
    _SC[key] = make_sticker(fn, w, h, border=14, seed=1); return _SC[key]

def note_sticker(kind=0):
    def fn(p):
        if kind == 0:
            p.ell(30, 110, 30, 22, fill=NAVY); p.line([(56, 108), (56, 14)], NAVY, 10); p.line([(56, 14), (90, 36), (84, 60)], NAVY, 10)
        else:
            p.ell(26, 112, 26, 20, fill=NAVY); p.ell(96, 98, 26, 20, fill=NAVY)
            p.line([(48, 110), (48, 22)], NAVY, 10); p.line([(118, 96), (118, 8)], NAVY, 10); p.line([(48, 22), (118, 8)], NAVY, 16)
    return cached(("note", kind), fn, 130 if kind else 100, 140, border=12, seed=kind)

def meter_sticker(level, t, dead=False, w=780, h=330):
    n = 15
    def fn(p):
        p.rr(0, 0, w, h, 44, fill=NAVY)
        p.text(40, 46, "HUM-O-METER", MONO, 30, (200, 196, 255), anchor="lm")
        on = level > 0.05
        p.ell(w - 150, 46, 11, 11, fill=(RED if on else (90, 86, 140)))
        p.text(w - 128, 46, "LIVE" if on else "OFF", MONO, 30, WHITE if on else (130, 126, 180), anchor="lm")
        bw, gap = 32, 15; x0 = (w - (n * bw + (n - 1) * gap)) / 2; base = h - 52
        for i in range(n):
            u = i / (n - 1)
            col = tuple(int(a + (b - a) * u) for a, b in zip(MINT, LEMON)) if u < 0.5 else \
                  tuple(int(a + (b - a) * (u - 0.5) * 2) for a, b in zip(LEMON, MAG))
            env = 0.55 + 0.45 * math.sin(math.pi * (0.15 + 0.7 * u))
            wob = 0.5 + 0.5 * math.sin(t * (9 + i * 1.7) + i * 1.3) * math.sin(t * 4.3 + i * 0.7)
            bh = 14 + level * 190 * env * (0.35 + 0.65 * wob)
            x = x0 + i * (bw + gap)
            p.rr(x, base - bh, x + bw, base, bw / 2, fill=col if level > 0.02 else (90, 86, 140))
        if dead:
            p.line([(x0 - 10, base - 7), (w - x0 + 10, base - 7)], RED, 6)
    return make_sticker(fn, w, h, border=16, seed=3)

def cords_sticker(t, buzz=1.0, w=560, h=620):
    def fn(p):
        cx, cy = w / 2, h / 2
        p.ell(cx, cy, w / 2 - 6, h / 2 - 6, fill=(255, 160, 170), outline=NAVY, width=8)
        p.ell(cx, cy + 10, w / 2 - 60, h / 2 - 70, fill=(196, 70, 110))
        p.ell(cx, cy + 20, w / 2 - 130, h / 2 - 120, fill=(110, 30, 70))
        g = 8 + buzz * (14 + 12 * math.sin(t * 2 * math.pi * 7.0))
        for sx in (-1, 1):
            ang = math.radians(-9 * sx); ccx = cx + sx * (g + 62); ccy = cy + 20
            pts = []
            for k in range(48):
                th = 2 * math.pi * k / 48
                x, y = 62 * math.cos(th), 215 * math.sin(th)
                pts.append((ccx + x * math.cos(ang) - y * math.sin(ang), ccy + x * math.sin(ang) + y * math.cos(ang)))
            p.poly(pts, fill=CREAM, outline=NAVY, width=7)
            p.line([(ccx - sx * 22 + sx * 0, ccy - 150), (ccx - sx * 22 - sx * 6, ccy + 150)], (238, 200, 196), 7)
    return make_sticker(fn, w, h, border=16, seed=0)

def arrow_up(p, x, y0, y1, col, wdt=22):
    p.line([(x, y0), (x, y1 + 30)], col, wdt)
    p.poly([(x - 34, y1 + 40), (x + 34, y1 + 40), (x, y1 - 10)], fill=col)

def puff(canvas, x, y, r, a):
    if a <= 0.02 or r < 2: return
    s = cached(("puff",), lambda p: (p.ell(60, 60, 54, 54, fill=(214, 255, 238), outline=NAVY, width=6),
                                     p.ell(42, 44, 14, 10, fill=WHITE)), 120, 120, border=8, seed=0)
    put(canvas, s, x, y, s=r / 60, lift=0.2, alpha=a)

# ---------------- scenes ----------------
def wt(ln, key, default=0.0):
    """local start time of the first word in this line that starts with `key` (case-insensitive)."""
    for w, a, b, si in words[ln["_w0"]:ln["_w1"]]:
        if w.lower().strip(".,!?'\"").startswith(key): return a - ln["_s"]
    return default

def bob(t, a=8, f=1.3, ph=0.0): return a * math.sin(t * f * 2 * math.pi + ph)

HOOK_SZ = 116
def sc_hook(c, ln, lt, dur, t, static=False):
    s1 = text_sticker("CLOSE MOUTH", HOOK_SZ, LEMON, seed=1)
    s2 = text_sticker("PINCH NOSE", HOOK_SZ, PINK, seed=2)
    s3 = text_sticker("NOW HUM!", 176, MAG, stroke=9, seed=0)
    hum_t = wt(ln, "hum", 1.8)
    k = 0.0 if static else max(0.0, 1 - abs(lt - hum_t - 0.15) / 0.35)
    for i, (s, y, rot) in enumerate(((s1, 250, -3), (s2, 420, 2.5), (s3, 625, -2))):
        num = cached(("num", i), lambda p, i=i: (p.ell(48, 48, 46, 46, fill=NAVY), p.text(48, 50, str(i + 1), BRI, 58, WHITE)), 96, 96, border=10)
        sc = 1 + (0.08 * k if i == 2 else 0)
        put(c, s, 560 + (0 if i < 2 else 0), y + bob(t, 3, 0.7, i), s=sc, rot=rot + (0 if static else bob(t, 0.8, 0.5, i)), lift=0.15)
        if i < 2: put(c, num, 560 - s.width / 2 - 20, y - 50, rot=-8, lift=0.1)
    puffv = 0.0 if static else min(1.0, max(0.0, (lt - hum_t) / 0.6)) * 0.8
    f = face_sticker("strain" if puffv > 0.2 else "smile", "squeeze" if puffv > 0.4 else "dot", round(puffv * 5) / 5)
    fy = 1110 + bob(t, 8, 0.8)
    put(c, f, 540, fy, rot=bob(t, 1.5, 0.6), lift=0.3)
    put(c, pin_sticker(0.0), 540, fy - 88, rot=bob(t, 1.5, 0.6), lift=0.5)
    if puffv > 0.3:
        sx, lft, rw, al = slap(lt, hum_t + 0.25, 0.3)
        put(c, text_sticker("?!", 130, LEMON, seed=3), 830, fy - 220, s=sx, rot=12 + rw, lift=lft, alpha=al)

def sc_try(c, ln, lt, dur, t):
    press = 0.15
    u = (lt - press) / 0.25
    bs = 1 - 0.12 * math.sin(math.pi * min(1, max(0, u)))
    btn = cached(("trybtn",), lambda p: (p.ell(190, 190, 186, 186, fill=MAG, outline=NAVY, width=9),
                                          p.ell(190, 190, 150, 150, outline=(255, 120, 170), width=8),
                                          p.text(190, 166, "TRY", BRI, 120, WHITE), p.text(190, 262, "IT NOW", MONO, 40, WHITE)),
                 380, 380, border=18, seed=1)
    put(c, btn, 540, 470, s=bs * (1 + 0.03 * math.sin(lt * 6)), lift=0.5 * (1 - min(1, max(0, u)) * 0.6))
    choke = wt(ln, "can't", 1.3) + 0.25
    lvl = min(1.0, max(0.0, (lt - press - 0.1) / 0.3)) * (1 - min(1.0, max(0.0, (lt - choke) / 0.35)))
    sx, lft, rw, al = slap(lt, 0.2, 0.35)
    put(c, meter_sticker(lvl, t, dead=lt > choke + 0.35), 540, 1010, s=sx, rot=rw, lift=lft, alpha=al)
    sx, lft, rw, al = slap(lt, choke + 0.3)
    put(c, pill("HUM STOPPED", 64, RED, icon="x", seed=2), 540, 1290, s=sx, rot=-4 + rw, lift=lft, alpha=al)
    sw = wt(ln, "sneaky", dur - 0.8)
    sx, lft, rw, al = slap(lt, sw - 0.1)
    put(c, text_sticker("WHY?", 150, LEMON, seed=4), 830, 760, s=sx, rot=10 + rw, lift=lft, alpha=al)

def sc_cords(c, ln, lt, dur, t):
    sx, lft, rw, al = slap(lt, 0.05)
    put(c, pill("VOCAL CORDS", 84, NAVY, seed=1), 540, 250, s=sx, rot=-2 + rw, lift=lft, alpha=al)
    air_t = wt(ln, "air", 0.6)
    buzz_t = wt(ln, "buzz", dur - 0.9)
    flow = min(1.0, max(0.0, (lt - air_t) / 0.4))
    buzz = min(1.0, max(0.0, (lt - air_t - 0.2) / 0.5))
    sx, lft, rw, al = slap(lt, 0.0, 0.3)
    put(c, cords_sticker(t, buzz), 540, 820, s=sx * (1 + 0.01 * buzz * math.sin(t * 44)), rot=rw, lift=lft, alpha=al)
    # air arrows rising through the gap
    if flow > 0:
        arr = cached(("arrow",), lambda p: arrow_up(p, 60, 230, 30, MINT, 26) or p.poly([(26, 70), (94, 70), (60, 20)], fill=MINT), 120, 260, border=12)
        for k in range(3):
            ph = ((lt * 1.1 + k / 3) % 1.0)
            y = 1260 - ph * 520
            put(c, arr, 540 + (k - 1) * 18, y, s=0.75, alpha=flow * min(1, (1 - ph) * 3, ph * 4), lift=0.2)
        sx, lft, rw, al = slap(lt, air_t + 0.05)
        put(c, pill("AIR", 70, DEEPMINT, seed=2), 260, 1290, s=sx, rot=-6 + rw, lift=lft, alpha=al)
    sx, lft, rw, al = slap(lt, buzz_t - 0.05, 0.3)
    jit = 4 * math.sin(t * 60) if lt > buzz_t else 0
    put(c, text_sticker("BZZZ!", 140, LEMON, seed=5), 820 + jit, 1260 + jit * 0.5, s=sx, rot=8 + rw + jit * 0.4, lift=lft, alpha=al)

def nostrils_xy(fx, fy, r=230): return [(fx - r * 0.045, fy + r * 0.08 + r * 0.06), (fx + r * 0.045, fy + r * 0.08 + r * 0.06)]

def air_puffs(c, fx, fy, lt, a, rate=2.2, spread=1.0):
    for sx in (-1, 1):
        for k in range(4):
            ph = (lt * rate * 0.5 + k / 4) % 1.0
            x = fx + sx * (20 + 230 * ph * spread); y = fy + 40 + 260 * ph
            puff(c, x, y, 16 + 30 * ph, a * min(1, (1 - ph) * 2.5, ph * 6))

def sc_nose(c, ln, lt, dur, t):
    fx, fy = 540, 720 + bob(t, 6, 0.8)
    put(c, face_sticker("hum", "dot", 0.0), fx, fy, rot=bob(t, 1.5, 0.6), lift=0.3)
    nose_t = wt(ln, "nose", dur - 1.2)
    flow = min(1.0, max(0.0, (lt - nose_t + 0.6) / 0.4))
    air_puffs(c, fx, fy, lt, flow)
    for i, (x, y, kind) in enumerate(((250, 440, 0), (840, 420, 1))):
        put(c, note_sticker(kind), x, y + bob(t, 14, 1.1, i * 2), rot=bob(t, 8, 0.9, i), lift=0.4)
    shut_t = wt(ln, "shut", 1.0)
    sx, lft, rw, al = slap(lt, shut_t - 0.05)
    put(c, pill("MOUTH: SHUT", 62, WHITE, NAVY, font=MONO, icon="x", seed=1), 540, 1170, s=sx, rot=-3 + rw, lift=lft, alpha=al)
    sx, lft, rw, al = slap(lt, nose_t - 0.05)
    put(c, pill("NOSE: OPEN", 62, WHITE, NAVY, font=MONO, icon="ok", seed=2), 540, 1330, s=sx, rot=2.5 + rw, lift=lft, alpha=al)

def sc_block(c, ln, lt, dur, t):
    fx, fy = 540, 700
    clamp = 0.25
    u = min(1.0, max(0.0, (lt - clamp) / 0.3))
    trapped_t = wt(ln, "trapped", 1.4)
    puffv = min(1.0, max(0.0, (lt - clamp - 0.2) / 0.8)) * 0.9
    shake = 5 * math.sin(t * 50) * puffv if lt < dur - 0.6 else 0
    f = face_sticker("strain" if puffv > 0.15 else "hum", "squeeze" if puffv > 0.45 else "dot", round(puffv * 5) / 5)
    put(c, f, fx + shake, fy, rot=bob(t, 1.0, 0.6), lift=0.3)
    py = fy - 88 - (1 - back(u, 2.0)) * 520
    put(c, pin_sticker(1 - u), fx + shake, py, rot=-6 * (1 - u), lift=0.5 + 0.8 * (1 - u))
    # puffs pushed back inside: tiny puffs bouncing near the nose then fading
    if lt < clamp + 0.5: air_puffs(c, fx, fy, lt, 1 - min(1, max(0, (lt - clamp) / 0.2)))
    lvl = 1 - min(1.0, max(0.0, (lt - clamp - 0.15) / 0.4))
    put(c, meter_sticker(lvl, t, dead=lvl < 0.05), 540, 1170, s=0.82, rot=1.5, lift=0.2)
    sx, lft, rw, al = slap(lt, trapped_t - 0.05)
    put(c, pill("TRAPPED!", 70, NAVY, seed=3), 820, 380, s=sx, rot=9 + rw, lift=lft, alpha=al)
    no_t = None
    for w, a, b, si in words[ln["_w0"]:ln["_w1"]]:
        if w.lower().startswith("hum"): no_t = a - ln["_s"]
    no_t = no_t if no_t is not None else dur - 0.8
    sx, lft, rw, al = slap(lt, no_t - 0.25, 0.32)
    put(c, text_sticker("NO HUM", 168, RED, stroke=9, seed=6), 540, 1370, s=sx, rot=-7 + rw, lift=lft, alpha=al)

def sc_back(c, ln, lt, dur, t):
    fx, fy = 540, 720 + bob(t, 6, 0.8)
    put(c, face_sticker("hum", "dot", 0.0), fx, fy, rot=bob(t, 1.5, 0.6), lift=0.3)
    u = min(1.0, lt / 0.55)
    if u < 1:
        put(c, pin_sticker(min(1, u * 3)), fx + 600 * u ** 1.4, fy - 88 - 700 * u + 500 * u * u, rot=-260 * u, lift=0.6 + u)
    flow = min(1.0, max(0.0, (lt - 0.25) / 0.3))
    air_puffs(c, fx, fy, lt, flow)
    for i, (x, y, kind) in enumerate(((250, 440, 1), (850, 450, 0))):
        sx, lft, rw, al = slap(lt, 0.3 + 0.15 * i, 0.3)
        put(c, note_sticker(kind), x, y + bob(t, 14, 1.1, i * 2), s=sx, rot=bob(t, 8, 0.9, i) + rw, lift=lft + 0.3, alpha=al)
    lvl = min(1.0, max(0.0, (lt - 0.3) / 0.35))
    put(c, meter_sticker(lvl, t), 540, 1170, s=0.82, rot=-1.5, lift=0.2)
    bt = wt(ln, "back", dur - 1.0)
    sx, lft, rw, al = slap(lt, bt - 0.2)
    put(c, text_sticker("IT'S BACK!", 132, MINT, seed=7), 540, 1380, s=sx, rot=-4 + rw, lift=lft, alpha=al)

def sc_end(c, ln, lt, dur, t):
    ca = ln["scene"].get("click_at", 0.5)
    put(c, text_sticker("SOUNDS FAKE?", 128, LEMON, seed=1), 540, 330, rot=-3 + bob(t, 0.8, 0.5), lift=0.2)
    on = ease((lt - ca) / 0.28)
    tw, th = 780, 250
    track = tuple(int(a + (b - a) * on) for a, b in zip((255, 190, 190), MINT))
    def tfn(p, on=on, track=track):
        p.rr(0, 0, tw, th, th / 2, fill=track, outline=NAVY, width=9)
        p.text(tw - 150, th / 2 + 4, "FAKE", BRI, 74, tuple(int(a + (b - a) * on) for a, b in zip(RED, (120, 200, 170))))
        p.text(150, th / 2 + 4, "TRUE", BRI, 74, tuple(int(a + (b - a) * on) for a, b in zip((235, 160, 160), NAVY)))
    sw = make_sticker(tfn, tw, th, border=18, seed=2)
    put(c, sw, 540, 760, lift=0.25)
    kx = 540 - tw / 2 + th / 2 + (tw - th) * on     # knob covers TRUE (left) until the click, then slides over FAKE
    put(c, face_sticker("smile" if on > 0.5 else "strain", "dot", 0.0, r=105), kx, 760, rot=-360 * on, lift=0.5 + 0.6 * math.sin(math.pi * on))
    if lt > ca + 0.1:
        sx, lft, rw, al = slap(lt, ca + 0.12, 0.32)
        put(c, text_sticker("IT'S TRUE.", 150, MINT, stroke=9, seed=3), 540, 1080, s=sx, rot=-3 + rw, lift=lft, alpha=al)
    if lt > ca + 0.35:
        sx, lft, rw, al = slap(lt, ca + 0.38, 0.32)
        put(c, pill("FOLLOW FOR MORE", 70, MAG, seed=4), 540, 1300, s=sx * (1 + 0.03 * math.sin(lt * 7)), rot=2 + rw, lift=lft, alpha=al)

SCENES = {"hook": sc_hook, "try": sc_try, "cords": sc_cords, "nose": sc_nose, "block": sc_block,
          "back": sc_back, "end": sc_end}
BGS = {"hook": SKY, "try": LILAC, "cords": MINT, "nose": LEMON, "block": PINK, "back": SKY, "end": LILAC}

# ---------- narration + music ----------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32)
tt = np.arange(n) / SR
C4 = 261.63
PENT = [0, 2, 4, 7, 9, 12, 14, 16]
def nt(semi): return C4 * 2 ** (semi / 12)
_MC = {}
def marimba(semi, dur=0.7):
    if semi not in _MC:
        x = np.arange(int(dur * SR)) / SR; f = nt(semi)
        s = np.sin(2 * np.pi * f * x) * np.exp(-x * 7) + 0.35 * np.sin(2 * np.pi * f * 4 * x) * np.exp(-x * 26)
        s += 0.15 * np.sin(2 * np.pi * f * 10 * x) * np.exp(-x * 60)
        _MC[semi] = (s * np.clip(x / 0.002, 0, 1)).astype(np.float32)
    return _MC[semi]
def kick(at, g):
    x = np.arange(int(0.35 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (50 + 90 * np.exp(-x * 35)) * x) * np.exp(-x * 11)).astype(np.float32), g)
def clap(at, g):
    x = np.arange(int(0.2 * SR)) / SR; r = np.random.default_rng(int(at * 1000))
    nz = r.normal(0, 1, len(x)); nz = nz - np.convolve(nz, np.ones(4) / 4, mode="same")
    env = np.exp(-x * 30) * (1 + 0.6 * (np.sin(x * 2 * np.pi * 90) > 0) * (x < 0.03))
    place(music, at, (nz * env).astype(np.float32), g)
def shaker(at, g):
    x = np.arange(int(0.08 * SR)) / SR; r = np.random.default_rng(int(at * 997))
    nz = r.normal(0, 1, len(x)); nz = nz - np.convolve(nz, np.ones(3) / 3, mode="same")
    place(music, at, (nz * np.exp(-x * 70)).astype(np.float32), g)
def pop(at, g=0.22, f0=1100):
    x = np.arange(int(0.12 * SR)) / SR
    s = np.sin(2 * np.pi * np.cumsum(f0 * np.exp(-x * 18) + 300) / SR) * np.exp(-x * 40)
    place(music, at, s.astype(np.float32), g)
BPM = 112; BEAT = 60 / BPM
MEL = [4, 7, 9, 7, 12, 9, 7, 4, 2, 4, 7, 4, 0, 2, 4, 2]
CH = [[0, 4, 7], [-3, 0, 4], [-7, -3, 0], [-5, -1, 2]]   # C Am F G
k = 0
while k * BEAT / 2 < total:
    t0 = k * BEAT / 2
    if k % 4 == 0: kick(t0, 0.34)
    if k % 8 == 4: clap(t0, 0.10)
    shaker(t0, 0.035 if k % 2 else 0.02)
    if k % 2 == 0 or k % 8 == 5: place(music, t0, marimba(MEL[k % 16]), 0.07)
    if k % 8 == 0:
        for s_ in CH[(k // 8) % 4]: place(music, t0, marimba(s_ - 12, 1.2), 0.05)
    k += 1

def hum_tone(a, b, f=130.0, gain=0.05, choke=False):
    i0, i1 = int(a * SR), min(n, int(b * SR))
    if i1 <= i0: return
    x = np.arange(i1 - i0) / SR; L = (i1 - i0) / SR
    ff = f * np.ones_like(x) * (1 - (0.25 * np.clip((x - (L - 0.3)) / 0.3, 0, 1) if choke else 0))
    ph = np.cumsum(2 * np.pi * ff / SR)
    s = sum(np.sin(h * ph) / h ** 1.3 for h in range(1, 9))
    s = np.convolve(s, np.ones(5) / 5, mode="same")
    env = np.clip(x / 0.08, 0, 1) * np.clip((L - x) / (0.12 if choke else 0.2), 0, 1)
    music[i0:i1] += (s * env * gain).astype(np.float32)

hook_hit(music, 0.35)
L = spec["lines"]
for i, ln in enumerate(L):
    s0 = ln["_s"]; ty = ln["scene"]["type"]
    if i > 0: whoosh(music, s0 - 0.04, 0.12, 0.35); pop(s0 + 0.05, 0.16, 900)
    if ty == "hook":
        ht = s0 + wt(ln, "hum", 1.8); hum_tone(ht + 0.1, ht + 0.75, choke=True)
    if ty == "try":
        ch = s0 + wt(ln, "can't", 1.3) + 0.25
        pop(s0 + 0.15, 0.25, 700); hum_tone(s0 + 0.35, ch + 0.35, choke=True)
        pop(ch + 0.3, 0.2); pop(s0 + wt(ln, "sneaky") - 0.1, 0.2, 1300)
    if ty == "cords":
        pop(s0 + wt(ln, "air") + 0.05, 0.16); pop(s0 + wt(ln, "buzz") - 0.05, 0.2, 1400)
        hum_tone(s0 + wt(ln, "air") + 0.2, ln["_se"], gain=0.035)
    if ty == "nose":
        hum_tone(s0, ln["_se"], gain=0.035)
        pop(s0 + wt(ln, "shut") - 0.05, 0.18); pop(s0 + wt(ln, "nose") - 0.05, 0.18, 1300)
    if ty == "block":
        pop(s0 + 0.5, 0.3, 600); hum_tone(s0, s0 + 0.75, gain=0.04, choke=True)
        pop(s0 + wt(ln, "trapped") - 0.05, 0.18)
        hw = [a for w, a, b, si in words[ln["_w0"]:ln["_w1"]] if w.lower().startswith("hum")]
        pop((hw[-1] if hw else ln["_se"] - 0.8) - 0.25, 0.3, 500)
    if ty == "back":
        pop(s0 + 0.05, 0.2, 1500); hum_tone(s0 + 0.3, ln["_se"], gain=0.04)
        pop(s0 + wt(ln, "back") - 0.2, 0.22, 1300)
    if ty == "end":
        c_ = s0 + ln["scene"].get("click_at", 0.5)
        pop(c_, 0.3, 800)
        for j, sm in enumerate((12, 16, 19, 24)): place(music, c_ + 0.1 + j * 0.07, marimba(sm), 0.14)
write_audio(voice, music, work + "_audio.wav", music_gain=0.5, duck=0.45)

# ---------- compositing ----------
groups = caption_groups(words, 3)
CAP_Y0, CAP_Y1 = 1552, 1704
CARD = make_sticker(lambda p: p.rr(0, 0, 1000, CAP_Y1 - CAP_Y0, 46, fill=WHITE, outline=NAVY, width=7), 1000, CAP_Y1 - CAP_Y0, border=0, plain=True)
def caption(c, t):
    put(c, CARD, 540, (CAP_Y0 + CAP_Y1) / 2, lift=0.15)
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    d = ImageDraw.Draw(c)
    ws = [words[i][0] for i in g]; size = 78
    while sum(F(BRI, size).getlength(w) for w in ws) + 30 * (len(ws) - 1) > 880 and size > 48: size -= 4
    f = F(BRI, size); wl = [f.getlength(w) for w in ws]
    x = (W - sum(wl) - 30 * (len(ws) - 1)) / 2; cy = (CAP_Y0 + CAP_Y1) / 2
    for i, w, ww in zip(g, ws, wl):
        act = words[i][1] <= t < words[i][2]
        if act:
            d.rounded_rectangle((x - 16, cy - size * 0.62, x + ww + 16, cy + size * 0.6), radius=int(size * 0.3), fill=MAG)
        d.text((x, cy), w, font=f, fill=WHITE if act else NAVY, anchor="lm")
        x += ww + 30

def chrome(c, t):
    hp = pill("DARE #81", 34, WHITE, NAVY, font=MONO, padx=24, pady=10, border=0, seed=0)
    put(c, hp, 60 + hp.width / 2, 100, lift=0.05)
    rp = pill("  REC", 34, WHITE, NAVY, font=MONO, padx=24, pady=10, border=0, icon=None, seed=0)
    rx = W - 60 - rp.width / 2 - 30
    put(c, rp, rx + 26, 100, lift=0.05)
    d = ImageDraw.Draw(c); a = 0.5 + 0.5 * math.sin(t * 6)
    col = tuple(int(255 * (1 - a) + v * a) for v in RED)
    x0 = rx + 26 - rp.width / 2 + 26; d.ellipse((x0, 87, x0 + 26, 113), fill=col)

def scene_img(t, i, static=False):
    ln = spec["lines"][i]; ty = ln["scene"]["type"]
    lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]
    c = bg(BGS[ty], t)
    if ty == "hook": SCENES[ty](c, ln, lt, dur, t, static=static)
    else: SCENES[ty](c, ln, lt, dur, t)
    return c

TR = 0.32
_hook0 = None
def frame(t, fi):
    global _hook0
    lines = spec["lines"]; ln = active_line(spec, t) or lines[0]; i = lines.index(ln)
    img = scene_img(t, i, static=(i == 0 and t < 0.05))
    if i > 0:
        ph = (t - (ln["_s"] - 0.12)) / TR
        if ph < 1:
            old = np.asarray(scene_img(ln["_s"] - 0.12, i - 1)).astype(np.float32)
            new = np.asarray(img).astype(np.float32)
            R = ease(ph) * 2100
            d = np.hypot(XX - 540, YY - 1628)
            m = np.clip(R - d, 0, 1)[..., None]
            ring = (np.clip(R - d + 16, 0, 1)[..., None] - m) if R > 1 else 0 * m
            out = old * (1 - m) + new * m
            out = out * (1 - ring) + 255 * ring
            img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    if t > total - 0.45:
        if _hook0 is None: _hook0 = np.asarray(scene_img(lines[0]["_s"], 0, static=True)).astype(np.float32)
        a = ease((t - (total - 0.45)) / 0.45)
        img = Image.fromarray(np.clip(np.asarray(img).astype(np.float32) * (1 - a) + _hook0 * a, 0, 255).astype(np.uint8))
    chrome(img, t)
    caption(img, t)
    d = ImageDraw.Draw(img)
    y = 1846; pw = int((W - 120) * t / total)
    d.rounded_rectangle((60, y - 7, W - 60, y + 7), radius=7, fill=WHITE, outline=NAVY, width=3)
    if pw > 8: d.rounded_rectangle((60, y - 7, 60 + pw, y + 7), radius=7, fill=MAG, outline=NAVY, width=3)
    d.ellipse((60 + pw - 13, y - 13, 60 + pw + 13, y + 13), fill=LEMON, outline=NAVY, width=4)
    return img.tobytes()

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print("hook size", HOOK_SZ)
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=22); print(f"done {total:.1f}s")
