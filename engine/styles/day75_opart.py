"""Day 75 — OP-ART style (zebra stripes keep biting flies away).
A 1960s op-art gallery print brought to life:
- pure black / white stripe FIELDS computed per pixel from a phase function and anti-aliased by its own gradient
  (warping zebra flank, pulsing concentric rings, diagonal moiré), so the stripes swim and breathe;
- one accent only: signal yellow (flies, highlights, the TRUE side of the switch); greys for gallery walls;
- constructivist geometric horses built from flat polygons, their coats filled with black, white or live stripes,
  heads left bare;
- flies are tiny yellow-bodied sprites with flapping wings and dotted flight paths; impacts get a black/yellow burst;
- typography: Archivo Black on white gallery plates with hard offset shadows; Space Mono for data labels;
- scene cuts are VENETIAN-BLIND stripe wipes (the new scene slides in through alternating stripes);
- ending: an op-art pill switch whose track fills with swirling stripes as the ringed knob flips FAKE -> TRUE.
Music: original phasing marimba (two identical patterns drifting apart, Reich-style), soft kick, fly buzz,
wood-block bonk.
Usage: python3 engine/styles/day75_opart.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

_F = {}
def F(kind, s):
    k = (kind, int(s))
    if k not in _F:
        name = {"b": "ArchivoBlack-Regular.ttf", "m": "SpaceMono-Bold.ttf"}[kind]
        _F[k] = ImageFont.truetype(f"{FONTS}/{name}", int(s))
    return _F[k]

BLACK, WHITE, YEL, GREY = (12, 12, 12), (246, 244, 238), (255, 212, 0), (206, 204, 198)
YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)

def stripes(phase):
    """0..1 anti-aliased stripes from a phase field (sin>0 -> white)."""
    s = np.sin(phase)
    gy, gx = np.gradient(phase)
    g = np.abs(gx) + np.abs(gy) + 1e-3
    return np.clip(0.5 + 0.5 * s / (g * 0.9), 0, 1)

def to_rgb(v, c0=BLACK, c1=WHITE):
    c0 = np.array(c0, np.float32); c1 = np.array(c1, np.float32)
    return c0 + (c1 - c0) * v[..., None]

def flat(col):
    return np.broadcast_to(np.array(col, np.float32), (H, W, 3)).copy()

def zebra_field(t, k=2 * math.pi / 96, amp=70, x0=0.0):
    ph = k * (XX - x0 + amp * np.sin(YY / 260 + t * 1.3) + 0.45 * amp * np.sin(YY / 97 - t * 2.1 + XX / 400))
    return stripes(ph)

def rings_field(t, cx=W / 2, cy=H * 0.55, k=2 * math.pi / 70):
    r = np.sqrt((XX - cx) ** 2 + (YY - cy) ** 2)
    a = np.arctan2(YY - cy, XX - cx)
    return stripes(k * (r + 26 * np.sin(4 * a + t * 1.6)) - t * 5.0)

def diag_field(t, k=2 * math.pi / 60, speed=90):
    return stripes(k * (XX + YY * 0.8 - t * speed + 30 * np.sin(YY / 300 + t)))

def pin_field(t):   # gallery wall: grey with fine horizontal pinstripes that ripple slightly
    v = 0.5 + 0.5 * np.sin(2 * math.pi * (YY + 6 * np.sin(XX / 180 + t * 1.2)) / 22)
    return to_rgb(v * 0.10, GREY, (176, 174, 168))

# ---------- vector helpers (PIL) ----------
class Frame:
    def __init__(self, base):
        self.a = base.astype(np.float32)
    def fill_mask(self, mask, pat):
        m = mask[..., None]
        self.a = self.a * (1 - m) + pat * m
    def pil(self):
        self.im = Image.fromarray(np.clip(self.a, 0, 255).astype(np.uint8)).convert("RGBA")
        self.d = ImageDraw.Draw(self.im)
        return self.d

def poly_mask(polys, rr=None):
    m = Image.new("L", (W, H), 0); d = ImageDraw.Draw(m)
    for p in polys: d.polygon(p, fill=255)
    if rr:
        for box, r in rr: d.rounded_rectangle(box, radius=r, fill=255)
    return np.asarray(m, np.float32) / 255

def plate(d, s, y, size, style="w", cx=W / 2, dx=0, maxw=W - 140, pad=26, shadow=12):
    f = F("b", size)
    while f.getlength(s) > maxw - 2 * pad and size > 40: size -= 4; f = F("b", size)
    w = f.getlength(s); x = cx - w / 2 + dx
    bg, fg = {"w": (WHITE, BLACK), "k": (BLACK, WHITE), "y": (YEL, BLACK)}[style]
    box = [x - pad, y, x + w + pad, y + size * 1.12 + 10]
    d.rectangle([box[0] + shadow, box[1] + shadow, box[2] + shadow, box[3] + shadow], fill=BLACK if style != "k" else YEL)
    d.rectangle(box, fill=bg, outline=BLACK, width=5)
    d.text((x, y + size * 0.02), s, font=f, fill=fg)
    return box[3] + shadow

def plates(d, rows, y, lt=None, gap=18, stag=0.1):
    for i, (s, size, style) in enumerate(rows):
        dx = 0
        if lt is not None:
            u = eout((lt - i * stag) / 0.28)
            if u <= 0: continue
            dx = (1 - u) * (W + 200) * (-1 if i % 2 else 1)
        y = plate(d, s, y, size, style, dx=dx) + gap
    return y

def label(d, s, x, y, size=40, fill=BLACK, anchor="mm", bg=None):
    f = F("m", size)
    if bg:
        w = f.getlength(s); bx = x - w / 2 if anchor[0] == "m" else x
        d.rectangle([bx - 14, y - size * 0.7, bx + w + 14, y + size * 0.7], fill=bg)
    d.text((x, y), s, font=f, fill=fill, anchor=anchor)

def fly(d, x, y, ang=0.0, s=1.0, ph=0.0, landed=False):
    """yellow-bodied fly with flapping wings; ang = heading (radians)."""
    ca, sa = math.cos(ang), math.sin(ang)
    def P(u, v): return (x + (u * ca - v * sa) * s, y + (u * sa + v * ca) * s)
    flap = 1.0 if landed else (0.55 + 0.45 * abs(math.sin(ph * 40)))
    for side in (-1, 1):   # wings
        pts = [P(-4, 0), P(-22, side * 30 * flap), P(-6, side * 34 * flap), P(6, side * 8)]
        d.polygon(pts, fill=(255, 255, 255, 210), outline=BLACK, width=3)
    body = [P(u, v) for u, v in ((22, 0), (14, 9), (-18, 8), (-26, 0), (-18, -8), (14, -9))]
    d.polygon(body, fill=YEL, outline=BLACK, width=4)
    hx, hy = P(22, 0); r = 9 * s
    d.ellipse([hx - r, hy - r, hx + r, hy + r], fill=BLACK)

def burst(d, x, y, u, r0=30, r1=110):
    if not (0 <= u <= 1): return
    r = r0 + (r1 - r0) * eout(u); w = max(2, int(12 * (1 - u)))
    for k in range(10):
        a = k * math.pi / 5 + 0.3
        d.line([(x + math.cos(a) * r * 0.55, y + math.sin(a) * r * 0.55), (x + math.cos(a) * r, y + math.sin(a) * r)],
               fill=BLACK if k % 2 else YEL, width=w)

def trail(d, pts, col=BLACK):
    for i in range(0, len(pts) - 1, 2):
        d.line([pts[i], pts[i + 1]], fill=col, width=4)

# ---------- geometric horse ----------
def horse_parts(cx, cy, s):
    def P(pts): return [(cx + u * s, cy + v * s) for u, v in pts]
    coat = [P([(-0.36, -0.17), (-0.50, -0.56), (-0.33, -0.64), (-0.16, -0.18)])]
    body_rr = [((cx - 0.46 * s, cy - 0.22 * s, cx + 0.46 * s, cy + 0.22 * s), int(0.16 * s))]
    head = P([(-0.50, -0.56), (-0.80, -0.36), (-0.82, -0.27), (-0.71, -0.23), (-0.40, -0.44), (-0.33, -0.64)])
    ear = P([(-0.44, -0.60), (-0.41, -0.74), (-0.35, -0.62)])
    legs = [P([(x, 0.12), (x + 0.085, 0.12), (x + 0.085, 0.64), (x, 0.64)]) for x in (-0.38, -0.25, 0.20, 0.33)]
    tail = P([(0.44, -0.14), (0.62, 0.30), (0.53, 0.34), (0.42, 0.02)])
    mane = P([(-0.33, -0.64), (-0.17, -0.20), (-0.12, -0.22), (-0.27, -0.66)])
    return coat, body_rr, head, ear, legs, tail, mane

def horse(fr, cx, cy, s, coat_pat, head_pat=None):
    """coat_pat: 'black' | 'white' | HxWx3 pattern array. Head bare (white) unless head_pat given."""
    coat, body_rr, head, ear, legs, tail, mane = horse_parts(cx, cy, s)
    lm = poly_mask(legs + [tail]); fr.fill_mask(lm, flat(BLACK))
    cm = poly_mask(coat, body_rr)
    pat = flat(BLACK) if isinstance(coat_pat, str) and coat_pat == "black" else \
          flat(WHITE) if isinstance(coat_pat, str) else coat_pat
    fr.fill_mask(cm, pat)
    hm = poly_mask([head, ear]); fr.fill_mask(hm, head_pat if head_pat is not None else flat(WHITE))
    return (coat, body_rr, head, ear, legs, tail, mane)

def horse_lines(d, parts, s):
    coat, body_rr, head, ear, legs, tail, mane = parts
    w = max(4, int(s * 0.014))
    d.polygon(mane, fill=BLACK)
    for p in coat + [head, ear]: d.polygon(p, outline=BLACK, width=w)
    for box, r in body_rr: d.rounded_rectangle(box, radius=r, outline=BLACK, width=w)
    hx, hy = head[2]; ex, ey = head[0]
    d.ellipse([ex - 0.12 * s - 7, ey + 0.08 * s - 7, ex - 0.12 * s + 7, ey + 0.08 * s + 7], fill=BLACK)

# ---------- scenes ----------
def sc_hook(lt, dur, t):
    fr = Frame(to_rgb(zebra_field(t)))
    d = fr.pil()
    plates(d, [("ZEBRA STRIPES", 124, "w"), ("KEEP FLIES", 150, "w"), ("AWAY", 230, "y")], 150)
    # flies dive at the stripes and ricochet off
    for i in range(5):
        per = 1.5; ph = (lt + i * 0.31) % per / per
        bx, by = 180 + i * 170, 980 + (i % 3) * 150
        if ph < 0.5:
            u = ph / 0.5; x = bx - 260 + 260 * u; y = by - 240 + 240 * u * u; ang = math.atan2(240 * 2 * u, 260)
        else:
            u = (ph - 0.5) / 0.5; x = bx + 300 * u; y = by - 380 * u + 200 * u * u; ang = math.atan2(-380 + 400 * u, 300)
        if 0.5 <= ph < 0.62: burst(d, bx, by, (ph - 0.5) / 0.12, 20, 80)
        fly(d, x, y, ang, 1.5, lt + i)
    return fr

def sc_tease(lt, dur, t):
    fr = Frame(to_rgb(rings_field(t + 3)))
    d = fr.pil()
    plates(d, [("HOW?", 260, "y"), ("IT WORKS", 130, "w"), ("IS EVEN", 130, "w"), ("STRANGER", 150, "w")], 170, lt)
    # one fly spiralling into the rings
    a = lt * 3.2; r = 360 - 70 * lt
    fly(d, W / 2 + r * math.cos(a), 1180 + r * 0.55 * math.sin(a), a + math.pi / 2, 1.6, lt)
    label(d, "WAIT FOR IT", W / 2, 1450, 52, BLACK, bg=YEL)
    return fr

def orbit_flies(d, cx, cy, rx, ry, n, lt, seed, touch=True):
    for i in range(n):
        a = lt * (2.2 + 0.3 * i) + i * 2 * math.pi / n + seed
        wob = 1 + 0.18 * math.sin(lt * 4 + i)
        x, y = cx + rx * wob * math.cos(a), cy + ry * wob * math.sin(a)
        fly(d, x, y, a + math.pi / 2, 1.15, lt + i)

def sc_circle(lt, dur, t):
    fr = Frame(pin_field(t))
    zs = to_rgb(zebra_field(t * 0.5, 2 * math.pi / 46, 14, 0))
    p1 = horse(fr, 600, 590, 420, "white", None)
    p2 = horse(fr, 600, 1180, 420, zs, zs)
    d = fr.pil()
    horse_lines(d, p1, 420); horse_lines(d, p2, 420)
    plates(d, [("2019 STUDY · UK HORSE FARM", 64, "k")], 70, lt)
    label(d, "HORSE", 870, 360, 46, BLACK, bg=WHITE); label(d, "ZEBRA", 870, 950, 46, BLACK, bg=YEL)
    orbit_flies(d, 560, 560, 330, 200, 4, lt, 0.0)
    orbit_flies(d, 560, 1150, 330, 200, 4, lt, 1.0)
    return fr

def sc_bars(lt, dur, t):
    fr = Frame(to_rgb(diag_field(t, 2 * math.pi / 120, 40) * 0.14, WHITE, GREY))
    u = eout((lt - 0.2) / 0.9)
    hb, zb = 900 * u, 900 * 0.22 * eout((lt - 0.5) / 0.6)
    base = 1390
    zs = to_rgb(zebra_field(t, 2 * math.pi / 50, 10))
    fr.fill_mask(poly_mask([[(170, base - hb), (480, base - hb), (480, base), (170, base)]]), flat(BLACK))
    fr.fill_mask(poly_mask([[(600, base - zb), (910, base - zb), (910, base), (600, base)]]), zs)
    d = fr.pil()
    plates(d, [("FLY LANDINGS", 108, "w")], 90, lt)
    d.rectangle([600, base - zb, 910, base], outline=BLACK, width=6)
    d.line([(120, base), (W - 120, base)], fill=BLACK, width=8)
    label(d, "HORSES", 325, base + 50, 46); label(d, "ZEBRAS", 755, base + 50, 46)
    if lt > 1.0:
        a = eout((lt - 1.0) / 0.3)
        plate(d, "< 1/4", base - zb - 230, int(150 * (0.6 + 0.4 * a)), "y", cx=755)
    for i in range(3):   # flies parked on top of the horse bar
        if hb > 100: fly(d, 230 + i * 90, base - hb - 22, -math.pi / 2, 1.0, 0, landed=True)
    return fr

LAND = {"black": [(0.1, -0.12, 0.05), (0.25, 0.08, -0.06), (0.45, -0.3, 0.02), (0.65, 0.2, 0.1), (0.85, 0.0, -0.1), (1.05, -0.18, -0.12), (1.25, 0.3, 0.02)],
        "white": [(0.2, 0.0, 0.0), (0.35, -0.25, -0.08), (0.55, 0.22, 0.06), (0.8, 0.1, -0.12), (1.0, -0.1, 0.1), (1.2, 0.32, -0.02)],
        "stripes": [(0.9, 0.05, 0.0)]}

def landing_fly(d, tx, ty, t0, lt, i):
    """fly swoops in and lands at (tx,ty) at time t0 (arrives over 0.45 s)."""
    u = (lt - (t0 - 0.45)) / 0.45
    if u < 0: return
    if u >= 1: fly(d, tx, ty, -math.pi / 2 + 0.4 * math.sin(i), 0.9, 0, landed=True); return
    sx, sy = tx + (300 if i % 2 else -300), ty - 260
    e = eout(u); x = sx + (tx - sx) * e; y = sy + (ty - sy) * e - 60 * math.sin(math.pi * u)
    fly(d, x, y, math.atan2(ty - sy, tx - sx), 0.9, lt + i)

def sc_coats(lt, dur, t):
    fr = Frame(pin_field(t))
    zs = to_rgb(zebra_field(t * 0.4, 2 * math.pi / 36, 8))
    rows = [("black", 530), ("white", 920), ("stripes", 1310)]
    parts = []
    for kind, y in rows:
        a = eout((lt - 0.12 * len(parts)) / 0.3)
        parts.append(horse(fr, 620 + (1 - a) * 700, y, 290, zs if kind == "stripes" else kind))
    d = fr.pil()
    for p, (kind, y) in zip(parts, rows): horse_lines(d, p, 290)
    plates(d, [("COAT TEST", 120, "w")], 90, lt)
    for j, (kind, y) in enumerate(rows):
        label(d, kind.upper(), 110, y - 150, 42, BLACK, anchor="lm", bg=YEL if kind == "stripes" else WHITE)
        for i, (t0, ox, oy) in enumerate(LAND[kind]):
            landing_fly(d, 620 + ox * 290 * 1.3, y + oy * 290, t0 * 1.6 + 0.4, lt, i + j)
    return fr

def sc_heads(lt, dur, t):
    fr = Frame(pin_field(t))
    zs = to_rgb(zebra_field(t * 0.4, 2 * math.pi / 54, 12))
    s = 720; cx, cy = 660, 1010
    p = horse(fr, cx, cy, s, zs)
    d = fr.pil(); horse_lines(d, p, s)
    plates(d, [("STRIPES: SKIPPED", 92, "y"), ("HEADS: BITTEN", 92, "w")], 70, lt, stag=0.5)
    # head targets (bare head) and body bouncers
    heads = [(-0.62, -0.38), (-0.70, -0.31), (-0.52, -0.47), (-0.60, -0.30), (-0.45, -0.52)]
    for i, (u, v) in enumerate(heads):
        landing_fly(d, cx + u * s, cy + v * s, 0.7 + i * 0.6, lt, i)
    for i in range(3):   # bouncers off the striped coat
        per = 1.7; ph = ((lt + i * 0.55) % per) / per
        tx, ty = cx + (-0.05 + 0.25 * i) * s, cy - 0.2 * s
        if ph < 0.5:
            u = ph / 0.5; x = tx + 200 - 200 * u; y = ty - 300 + 300 * u; ang = math.atan2(300, -200)
        else:
            u = (ph - 0.5) / 0.5; x = tx + 120 * u; y = ty - 330 * u; ang = math.atan2(-330, 120)
        if 0.5 <= ph < 0.64: burst(d, tx, ty, (ph - 0.5) / 0.14, 16, 70)
        fly(d, x, y, ang, 1.0, lt + i)
    return fr

def sc_bump(lt, dur, t):
    fr = Frame(flat(WHITE))
    # lane panels
    fr.fill_mask(poly_mask([[(60, 420), (W - 60, 420), (W - 60, 860), (60, 860)]]), flat(GREY))
    fr.fill_mask(poly_mask([[(60, 980), (W - 60, 980), (W - 60, 1420), (60, 1420)]]), flat(GREY))
    fr.fill_mask(poly_mask([[(860, 420), (1020, 420), (1020, 860), (860, 860)]]), flat(BLACK))
    fr.fill_mask(poly_mask([[(860, 980), (1020, 980), (1020, 1420), (860, 1420)]]), to_rgb(zebra_field(t, 2 * math.pi / 44, 16)))
    d = fr.pil()
    for y0 in (420, 980): d.rectangle([60, y0, W - 60, y0 + 440], outline=BLACK, width=6)
    plates(d, [("NO BRAKES", 150, "y")], 120, lt)
    T = max(2.0, dur - 0.6)
    # lane 1: plain target — fly decelerates and lands
    u = min(1.0, lt / (T * 0.8)); x1 = 140 + (855 - 140 - 40) * eout(u)
    v1 = 0 if u >= 1 else 3 * (1 - u) ** 2
    trail(d, [(x, 640) for x in np.linspace(140, x1, 16)])
    fly(d, x1, 640, 0, 1.4, lt, landed=u >= 1)
    label(d, f"SPEED {int(99 * v1 / 3):02d}", 110, 470, 38, BLACK, anchor="lm")
    label(d, "SLOWS · LANDS" if u >= 1 else "PLAIN", 110, 810, 40, BLACK, anchor="lm", bg=WHITE)
    # lane 2: stripes — full speed, bonk, bounce off
    hit = T * 0.72; y2 = 1200
    if lt < hit:
        x2 = 140 + (815 - 140) * lt / hit; ang = 0; sp = 99
    else:
        k = lt - hit; x2 = 815 - 380 * eout(k / 0.9); y2 = 1200 - 160 * math.sin(min(1, k / 0.9) * math.pi) ; ang = math.pi + k * 9; sp = 99
    trail(d, [(x, 1200) for x in np.linspace(140, min(x2, 815), 16)])
    burst(d, 845, 1200, (lt - hit) / 0.3, 30, 150)
    fly(d, x2, y2, ang, 1.4, lt)
    if lt >= hit and lt < hit + 1.6:
        plate(d, "BONK!", 1290, 80, "w", cx=600, dx=0, shadow=8)
    label(d, f"SPEED {sp:02d}", 110, 1030, 38, BLACK, anchor="lm")
    label(d, "STRIPES", 110, 1370, 40, BLACK, anchor="lm", bg=YEL)
    return fr

def sc_end(lt, dur, t, ca=0.45):
    on = lt >= ca; k = eout((lt - ca) / 0.25) if on else 0.0
    fr = Frame(to_rgb(rings_field(t, W / 2, 820, 2 * math.pi / (80 + 40 * k)) * (0.18 + 0.82 * k), BLACK, WHITE)
               if on else to_rgb(rings_field(t, W / 2, 820) * 0.18, BLACK, WHITE))
    # pill switch track
    x0, x1, y0, y1 = 140, W - 140, 700, 940
    track = poly_mask([], [((x0, y0, x1, y1), 120)])
    fr.fill_mask(track, to_rgb(diag_field(t, 2 * math.pi / 50, 160)) if on else flat((40, 40, 40)))
    d = fr.pil()
    d.rounded_rectangle([x0, y0, x1, y1], radius=120, outline=WHITE if not on else YEL, width=10)
    plates(d, [("SOUNDS FAKE?", 120, "w")], 380)
    kx = x0 + 120 + (x1 - x0 - 240) * k; ky = (y0 + y1) / 2
    for r, c in ((112, BLACK), (96, WHITE), (78, BLACK), (60, YEL if on else WHITE), (42, BLACK), (24, WHITE)):
        d.ellipse([kx - r, ky - r, kx + r, ky + r], fill=c)
    label(d, "FAKE", x0 + 40, y1 + 70, 60, WHITE if not on else (120, 120, 120), anchor="lm", bg=BLACK)
    label(d, "TRUE", x1 - 40 - F("m", 60).getlength("TRUE"), y1 + 70, 60, YEL if on else (120, 120, 120), anchor="lm", bg=BLACK)
    if on:
        a = eout((lt - ca - 0.1) / 0.3)
        if a > 0: plates(d, [("IT'S TRUE.", 150, "y"), ("FOLLOW FOR MORE", 84, "w")], 1110, lt - ca - 0.1, stag=0.15)
    return fr

SCENES = {"hook": sc_hook, "tease": sc_tease, "circle": sc_circle, "bars": sc_bars, "coats": sc_coats,
          "heads": sc_heads, "bump": sc_bump}

# ---------- narration + timeline ----------
voice, words, total = narrate(spec, lead=0.08)
LINES = spec["lines"]

def scene_arr(i, lt, t):
    ln = LINES[i]; dur = ln["_se"] - ln["_s"]; sc = ln["scene"]
    fr = sc_end(lt, dur, t, sc.get("click_at", 0.45)) if sc["type"] == "end" else SCENES[sc["type"]](lt, dur, t)
    return np.asarray(fr.im.convert("RGB"), np.float32)

def venetian(old, new, u, band=72):
    """new scene slides in through alternating stripes."""
    ph = ((XX + YY * 0.35) / band) % 1.0
    odd = (((XX + YY * 0.35) // band) % 2).astype(np.float32)
    m = np.where(odd > 0, ph < u * 1.15, (1 - ph) < u * 1.15).astype(np.float32)
    return old * (1 - m[..., None]) + new * m[..., None]

WIPE = 0.24
def frame_arr(t):
    ln = active_line(spec, t) or LINES[0]; i = LINES.index(ln)
    lt = max(0.0, t - ln["_s"])
    if t > total - 0.32:       # loop: wipe back into the opening frame
        u = (t - (total - 0.32)) / 0.32
        return venetian(scene_arr(i, lt, t), scene_arr(0, 0.0, 0.0), eout(u))
    cur = scene_arr(i, lt, t)
    if i > 0 and lt < WIPE:
        p = LINES[i - 1]; old = scene_arr(i - 1, p["_se"] - p["_s"], t)
        return venetian(old, cur, eout(lt / WIPE))
    return cur

# ---------- captions + progress ----------
groups = caption_groups(words, 3)
CAP_Y = 1580
def caption(d, t):
    gi, g = group_at(groups, words, t)
    if g is None: return
    ws = [words[i][0] for i in g]; size = 70; f = F("b", size)
    while f.getlength(" ".join(ws)) > W - 220 and size > 40: size -= 4; f = F("b", size)
    gap = f.getlength(" ") + 6
    tw_ = sum(f.getlength(w) for w in ws) + gap * (len(ws) - 1); x = (W - tw_) / 2; y = CAP_Y
    box = [x - 36, y - 22, x + tw_ + 36, y + size + 28]
    d.rectangle([box[0] + 10, box[1] + 10, box[2] + 10, box[3] + 10], fill=BLACK)
    d.rectangle(box, fill=WHITE, outline=BLACK, width=6)
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2]; wl = f.getlength(w)
        if on: d.rectangle([x - 8, y - 6, x + wl + 8, y + size + 12], fill=YEL)
        d.text((x, y - size * 0.02), w, font=f, fill=BLACK); x += wl + gap

def frame(t, fi):
    im = Image.fromarray(np.clip(frame_arr(t), 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    caption(d, t)
    d.rectangle([30, H - 20, W - 30, H - 8], fill=BLACK)
    pw = int((W - 60) * t / total)
    if pw > 1: d.rectangle([30, H - 20, 30 + pw, H - 8], fill=YEL)
    return im.tobytes()

# ---------- music: phasing marimba ----------
n = len(voice); music = np.zeros(n, np.float32); rng = np.random.default_rng(75)
def marimba(f, dur=0.5):
    tt = np.arange(int(dur * SR)) / SR
    return (np.sin(2 * np.pi * f * tt) + 0.35 * np.sin(2 * np.pi * f * 4 * tt) * np.exp(-tt * 30)) * np.exp(-tt * 9) * (1 - np.exp(-tt * 900))
PAT = [392.0, 493.88, 587.33, 493.88, 659.25, 587.33, 493.88, 440.0, 392.0, 587.33, 493.88, 440.0]  # G-major cell
for voice_i, step in ((0, 0.150), (1, 0.1485)):   # second voice slowly drifts ahead
    tt = 0.0; k = 0
    while tt < total:
        f = PAT[k % len(PAT)] * (1 if voice_i == 0 else 0.5)
        place(music, tt, marimba(f), 0.07 if voice_i == 0 else 0.06)
        tt += step; k += 1
def kick(at, g=0.25):
    tt = np.arange(int(0.25 * SR)) / SR
    place(music, at, np.sin(2 * np.pi * (45 + 70 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 14), g)
tt = 0.0
while tt < total: kick(tt, 0.18); tt += 0.6
def buzz(at, dur=0.6, g=0.04):
    tt = np.arange(int(dur * SR)) / SR; f = 210 + 25 * np.sin(2 * np.pi * 7 * tt)
    s = 2 * ((np.cumsum(f) / SR) % 1) - 1
    place(music, at, s * np.sin(np.pi * tt / dur) ** 2, g)
def bonk(at, g=0.22):
    tt = np.arange(int(0.5 * SR)) / SR
    wood = np.sin(2 * np.pi * 820 * tt) * np.exp(-tt * 40)
    boing = np.sin(2 * np.pi * (300 * np.exp(-tt * 3)) * tt) * np.exp(-tt * 5) * 0.6
    place(music, at, wood + boing, g)
hook_hit(music, 0.32); buzz(0.0, 1.2, 0.035)
for i, ln in enumerate(LINES):
    s0 = ln["_s"]; typ = ln["scene"]["type"]
    if i > 0: whoosh(music, s0, 0.08, 0.3)
    if typ in ("circle", "tease", "coats"): buzz(s0 + 0.3, 1.0, 0.03)
    if typ == "bump":
        T = max(2.0, (ln["_se"] - s0) - 0.6); bonk(s0 + T * 0.72)
    if typ == "end":
        c0 = s0 + ln["scene"].get("click_at", 0.45)
        nn = int(0.03 * SR); place(music, c0 - 0.02, rng.normal(0, 1, nn) * np.exp(-np.arange(nn) / SR * 200), 0.25)
        for j, fq in enumerate((783.99, 987.77, 1174.66, 1567.98)): place(music, c0 + 0.1 + j * 0.06, marimba(fq, 0.8), 0.12)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.45)

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in LINES))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=26); print(f"done {total:.1f}s")
