"""LONG-FORM (16:9, 1920x1080) — 'Sounds Fake: Deep Dive' ep11: THE HUMAN BRAIN.
Neuro-hologram look: deep indigo background with a faint drifting neuron web and travelling sparks,
a glowing wireframe brain (side + top views), glowing type, chapter cards '01 / 10', lower-third captions.
Based on engine/long/space_deep_dive.py (via ep02_body.py).
Usage: python3 engine/long/ep11_brain.py spec.json out.mp4 [t1,t2,... preview]
"""
import json, math, os, random, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import core
from core import narrate, write_audio, caption_groups, group_at, ease, eout, back, tone, place, hook_hit, whoosh, SR

W, H, FPS = 1920, 1080, 30
spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]
rng = np.random.default_rng(11); random.seed(11)
FD = os.environ.get("FONT_DIR", "/usr/share/fonts/opentype/inter/").rstrip("/") + "/"
_fc = {}
def F(s, w="Black"):
    k = (int(s), w)
    if k not in _fc: _fc[k] = ImageFont.truetype(f"{FD}InterDisplay-{w}.otf", int(s))
    return _fc[k]
GOLD, CYAN, WHITE, DIM, PINK, VIOLET, GREEN, RED = (255, 204, 96), (96, 222, 255), (240, 242, 255), (140, 140, 180), (255, 112, 190), (160, 124, 255), (110, 230, 140), (255, 90, 90)
INK = (10, 8, 26)

# ---------------- background: indigo gradient + faint neuron web ----------------
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
vig = np.clip(1 - (((xx - W / 2) / (W * 0.75)) ** 2 + ((yy - H / 2) / (H * 0.85)) ** 2), 0, 1) ** 0.8
BG = np.array([5, 4, 14], np.float32) + vig[..., None] * np.array([24, 14, 52], np.float32)
BG_IMG = Image.fromarray(np.clip(BG, 0, 255).astype(np.uint8))
DARK_IMG = Image.fromarray(np.clip(BG * 0.4, 0, 255).astype(np.uint8))
_web = Image.new("RGB", (W, H), (0, 0, 0)); _wd = ImageDraw.Draw(_web)
WEBN = [(float(rng.uniform(-50, W + 50)), float(rng.uniform(-50, H + 50))) for _ in range(90)]
WEBE = [(i, j) for i in range(len(WEBN)) for j in range(i + 1, len(WEBN)) if math.dist(WEBN[i], WEBN[j]) < 230]
for i, j in WEBE: _wd.line([WEBN[i], WEBN[j]], fill=(26, 22, 60), width=2)
for x, y in WEBN: _wd.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(48, 40, 100))
WEB = np.asarray(_web.filter(ImageFilter.GaussianBlur(1.2))).astype(np.float32)
BGW_IMG = Image.fromarray(np.clip(BG + WEB * vig[..., None] * 0.9, 0, 255).astype(np.uint8))

def lab(t, web=True, dark=False):
    if dark: return DARK_IMG.copy()
    img = (BGW_IMG if web else BG_IMG).copy()
    if web:
        d = ImageDraw.Draw(img)
        for k, (i, j) in enumerate(WEBE):
            if k % 6: continue
            p = (t * 0.35 + k * 0.173) % 1
            x = WEBN[i][0] + (WEBN[j][0] - WEBN[i][0]) * p; y = WEBN[i][1] + (WEBN[j][1] - WEBN[i][1]) * p
            d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=(90, 80, 170))
    return img

def bloom(img, k=0.5):
    a = np.asarray(img).astype(np.float32)
    s = Image.fromarray(np.clip((a - 140) * 1.5, 0, 255).astype(np.uint8)).resize((W // 4, H // 4), Image.BILINEAR)
    b = np.asarray(s.filter(ImageFilter.GaussianBlur(8)).resize((W, H), Image.BILINEAR)).astype(np.float32)
    return Image.fromarray(np.clip(a + b * k, 0, 255).astype(np.uint8))

def halo(img, cx, cy, r, col, strength=160):
    g = Image.new("L", (W, H), 0); ImageDraw.Draw(g).ellipse([cx - r, cy - r, cx + r, cy + r], fill=int(max(0, min(255, strength))))
    img.paste(Image.new("RGB", (W, H), col), (0, 0), g.filter(ImageFilter.GaussianBlur(r * 0.5)))

def paste(img, spr, cx, cy, alpha=1.0):
    if alpha <= 0: return
    if alpha < 1:
        spr = spr.copy(); a = spr.getchannel("A").point(lambda v: int(v * alpha)); spr.putalpha(a)
    img.paste(spr, (int(cx - spr.width / 2), int(cy - spr.height / 2)), spr)

# ---------------- type ----------------
def text(img, s, size, x, y, col=WHITE, w="Black", anchor="mm", u=1.0, maxw=W - 200, shadow=True):
    if u <= 0: return
    d = ImageDraw.Draw(img)
    while d.textlength(s, font=F(size, w)) > maxw and size > 24: size -= 4
    f = F(size, w); y = y + (1 - u) * 26
    col = tuple(int(c * u + 5 * (1 - u)) for c in col)
    if shadow: d.text((x + 3, y + 4), s, font=f, fill=(0, 0, 0), anchor=anchor)
    d.text((x, y), s, font=f, fill=col, anchor=anchor)

def pill(img, s, size, x, y, fill=GOLD, ink=INK, u=1.0):
    if u <= 0: return
    d = ImageDraw.Draw(img); f = F(size, "Bold"); tw = d.textlength(s, font=f); y = y + (1 - u) * 16
    d.rounded_rectangle([x - tw / 2 - 26, y - size * 0.72, x + tw / 2 + 26, y + size * 0.72], int(size * 0.72), fill=fill)
    d.text((x, y), s, font=f, fill=ink, anchor="mm")

def fmtnum(v, kind):
    if kind == "int": return f"{int(round(v)):,}"
    if kind == "f1": return f"{v:,.1f}"
    return str(v)

# ---------------- the brain sprites ----------------
def _sulci(d, box, rs, col, width, n=34, seed=1):
    r = random.Random(seed); x0, y0, x1, y1 = box
    for _ in range(n):
        x, y = r.uniform(x0, x1), r.uniform(y0, y1); a = r.uniform(0, 6.283); pts = [(x, y)]
        for _ in range(r.randint(5, 10)):
            a += r.uniform(-1.3, 1.3); x += 22 * rs * math.cos(a); y += 22 * rs * math.sin(a); pts.append((x, y))
        d.line(pts, fill=col, width=width, joint="curve")

def folds(Wd, Hd, S, seed, freq=1/150.0, thick=0.30):
    r = np.random.default_rng(seed); y, x = np.mgrid[0:Hd, 0:Wd].astype(np.float32) / S
    wx = x + 25 * np.sin(y / 70 + 1.3) + 18 * np.sin(x / 45 + y / 90); wy = y + 25 * np.sin(x / 65 + 0.4) + 14 * np.cos(y / 40)
    f = np.zeros_like(x)
    for _ in range(4):
        a = r.uniform(0, np.pi); k = r.uniform(0.7, 1.3) * freq
        f += np.sin((wx * np.cos(a) + wy * np.sin(a)) * k * 2 * np.pi + r.uniform(0, 6.3))
    v = np.abs(np.sin(f * 2.0))
    return Image.fromarray((np.clip((thick - v) / thick, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(max(0.8, 1.2 * S)))

def make_side(scale=1.0, fill=(46, 28, 92), line=(255, 120, 200), cer=(96, 222, 255)):
    """Side view (facing left). Returns RGBA sprite plus a dict of anchor points (in sprite coords)."""
    S = scale; Wd, Hd = int(820 * S), int(660 * S)
    m = Image.new("L", (Wd, Hd), 0); md = ImageDraw.Draw(m)
    md.ellipse([60 * S, 40 * S, 740 * S, 470 * S], fill=255)                   # cerebrum
    md.ellipse([150 * S, 270 * S, 620 * S, 520 * S], fill=255)                 # temporal lobe
    cm = Image.new("L", (Wd, Hd), 0); cd = ImageDraw.Draw(cm)
    cd.ellipse([480 * S, 380 * S, 720 * S, 545 * S], fill=255)                 # cerebellum
    sm = Image.new("L", (Wd, Hd), 0); sd = ImageDraw.Draw(sm)
    sd.polygon([(440 * S, 440 * S), (530 * S, 430 * S), (520 * S, 640 * S), (470 * S, 640 * S)], fill=255)  # brainstem
    spr = Image.new("RGBA", (Wd, Hd), (0, 0, 0, 0))
    spr.paste(Image.new("RGBA", (Wd, Hd), tuple(int(c * 0.8) for c in fill) + (255,)), (0, 0), sm)
    spr.paste(Image.new("RGBA", (Wd, Hd), line + (140,)), (0, 0), sm.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(3)))
    spr.paste(Image.new("RGBA", (Wd, Hd), (30, 60, 90, 255)), (0, 0), cm)
    lay = Image.new("RGBA", (Wd, Hd), (0, 0, 0, 0)); ld = ImageDraw.Draw(lay)
    for k in range(9): ld.arc([480 * S + k * 4 * S, 380 * S + k * 9 * S, 720 * S - k * 4 * S, 545 * S + k * 3 * S], 200, 340, fill=cer + (200,), width=max(2, int(4 * S)))
    spr.paste(lay, (0, 0), Image.composite(lay.getchannel("A"), Image.new("L", (Wd, Hd), 0), cm))
    spr.paste(Image.new("RGBA", (Wd, Hd), fill + (255,)), (0, 0), m)
    lay = Image.new("RGBA", (Wd, Hd), (0, 0, 0, 0)); ld = ImageDraw.Draw(lay)
    lay.paste(Image.new("RGBA", (Wd, Hd), line + (190,)), (0, 0), folds(Wd, Hd, S, 4))
    ld.line([(230 * S, 330 * S), (320 * S, 300 * S), (420 * S, 290 * S), (520 * S, 250 * S)], fill=line + (255,), width=max(3, int(6 * S)), joint="curve")   # lateral fissure
    spr.paste(lay, (0, 0), Image.composite(lay.getchannel("A"), Image.new("L", (Wd, Hd), 0), m))
    edge = m.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(5))
    spr.paste(Image.new("RGBA", (Wd, Hd), line + (255,)), (0, 0), edge)
    glow = Image.new("RGBA", (Wd + 80, Hd + 80), (0, 0, 0, 0))
    gm = Image.new("L", (Wd + 80, Hd + 80), 0); gm.paste(m, (40, 40)); gm = gm.filter(ImageFilter.GaussianBlur(26 * S)).point(lambda v: int(v * 0.5))
    glow.paste(Image.new("RGBA", glow.size, line + (255,)), (0, 0), gm)
    glow.alpha_composite(spr, (40, 40))
    return glow

def make_half(side, scale=1.0, fill=(46, 28, 92), line=(255, 120, 200), seed=7):
    """Top view hemisphere ('L' or 'R'); sprite is the hemisphere only, with glow."""
    S = scale; Wd, Hd = int(300 * S), int(560 * S)
    m = Image.new("L", (Wd, Hd), 0); md = ImageDraw.Draw(m)
    md.ellipse([10 * S, 10 * S, 560 * S, 550 * S], fill=255); md.rectangle([280 * S, 0, Wd, Hd], fill=0)
    m = m.filter(ImageFilter.GaussianBlur(14 * S)).point(lambda v: 255 if v > 128 else 0)
    spr = Image.new("RGBA", (Wd, Hd), (0, 0, 0, 0)); spr.paste(Image.new("RGBA", (Wd, Hd), fill + (255,)), (0, 0), m)
    lay = Image.new("RGBA", (Wd, Hd), (0, 0, 0, 0)); ld = ImageDraw.Draw(lay)
    lay.paste(Image.new("RGBA", (Wd, Hd), line + (190,)), (0, 0), folds(Wd, Hd, S, seed))
    spr.paste(lay, (0, 0), Image.composite(lay.getchannel("A"), Image.new("L", (Wd, Hd), 0), m))
    edge = m.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(5))
    spr.paste(Image.new("RGBA", (Wd, Hd), line + (255,)), (0, 0), edge)
    if side == "R": spr = spr.transpose(Image.FLIP_LEFT_RIGHT)
    glow = Image.new("RGBA", (Wd + 80, Hd + 80), (0, 0, 0, 0))
    gm = Image.new("L", (Wd + 80, Hd + 80), 0); gm.paste(m if side == "L" else m.transpose(Image.FLIP_LEFT_RIGHT), (40, 40))
    gm = gm.filter(ImageFilter.GaussianBlur(22 * S)).point(lambda v: int(v * 0.5))
    glow.paste(Image.new("RGBA", glow.size, line + (255,)), (0, 0), gm); glow.alpha_composite(spr, (40, 40))
    return glow

SIDE = make_side(0.95)
SIDE_S = make_side(0.62)
SIDE_C = make_side(0.95, line=(96, 222, 255), cer=(255, 120, 200))
HL, HR = make_half("L", 1.0, seed=7), make_half("R", 1.0, seed=8)
HL_C, HR_C = make_half("L", 1.0, line=(96, 222, 255), seed=7), make_half("R", 1.0, line=(255, 204, 96), seed=8)
HL_B = make_half("L", 1.0, line=(255, 204, 96), seed=7)

def top_brain(img, cx, cy, left=HL, right=HR, gap=30, ra=1.0, la=1.0):
    paste(img, left, cx - gap / 2 - left.width / 2 + 40, cy, la)
    paste(img, right, cx + gap / 2 + right.width / 2 - 40, cy, ra)

# ---------------- generic beats ----------------
def b_cold(sc, lt, dur, t):
    img = lab(t); halo(img, W / 2, H / 2, 300, (60, 40, 140), 80)
    for i, s in enumerate(sc["lines"]):
        text(img, s, sc.get("size", 120), W / 2, 380 + i * sc.get("size", 120) * 1.15, GOLD if str(i) in sc.get("accent", {}) else WHITE, u=1.0 if i == 0 else ease((lt - i * 0.5) / 0.4))
    if "sub" in sc: pill(img, sc["sub"], 40, W / 2, 760, fill=CYAN, u=ease((lt - 0.8) / 0.4))
    return img

def b_chapter(sc, lt, dur, t):
    img = lab(t); halo(img, W / 2, 430, 260, (70, 40, 150), 90)
    u = back(lt / 0.45)
    text(img, f"{sc['ch']:02d}", 330, W / 2, 420, GOLD, u=min(1, u))
    text(img, sc["title"], 84, W / 2, 660, WHITE, u=ease((lt - 0.3) / 0.4))
    if "sub" in sc: text(img, sc["sub"], 40, W / 2, 750, CYAN, w="SemiBold", u=ease((lt - 0.6) / 0.4))
    return img

def b_text(sc, lt, dur, t):
    img = lab(t)
    for i, s in enumerate(sc["lines"]):
        text(img, s, sc.get("size", 96), sc.get("x", W / 2), sc.get("y", 420) + i * sc.get("size", 96) * 1.2, GOLD if str(i) in sc.get("accent", {}) else WHITE,
             anchor=sc.get("anchor", "mm"), u=ease((lt - i * 0.35) / 0.4), maxw=sc.get("maxw", W - 200))
    return img

def b_counter(sc, lt, dur, t):
    img = lab(t); halo(img, W / 2, 450, 280, (60, 40, 140), 70)
    v = sc["from"] + (sc["to"] - sc["from"]) * eout((lt - 0.2) / max(0.6, sc.get("secs", 2.0)))
    text(img, sc.get("prefix", "") + fmtnum(v, sc.get("fmt", "int")) + sc.get("suffix", ""), sc.get("size", 210), W / 2, 430, GOLD, u=ease(lt / 0.3))
    text(img, sc["label"], 56, W / 2, 620, WHITE, w="Bold", u=ease((lt - 0.3) / 0.4))
    if sc.get("note"): pill(img, sc["note"], 36, W / 2, 730, fill=CYAN, u=ease((lt - 0.8) / 0.4))
    return img

def stamp_at(img, txt, cx, cy, u, col=GREEN, rot=-6):
    if u <= 0: return
    s = 1 + 1.4 * (1 - eout(u)); a = min(1, u * 2)
    st = Image.new("RGBA", (1100, 300), (0, 0, 0, 0)); sd = ImageDraw.Draw(st); fs = 170
    while sd.textlength(txt, font=F(fs, "Black")) > 960: fs -= 6
    tw = sd.textlength(txt, font=F(fs, "Black")); bw = max(560, tw + 100)
    sd.rounded_rectangle([550 - bw / 2, 40, 550 + bw / 2, 260], 30, outline=col + (int(255 * a),), width=16)
    sd.text((550, 150), txt, font=F(fs, "Black"), fill=col + (int(255 * a),), anchor="mm")
    st = st.rotate(rot, expand=True, resample=Image.BICUBIC); st = st.resize((int(st.width * s * 0.62), int(st.height * s * 0.62)), Image.BICUBIC)
    paste(img, st, cx, cy)

def b_stamp(sc, lt, dur, t):
    img = lab(t); n = len(sc["lines"]); size = 104
    for i, s in enumerate(sc["lines"]): text(img, s, size, W / 2, 250 + i * size * 1.25, WHITE if i == 0 else GOLD, u=ease((lt - i * 0.25) / 0.35))
    stamp_at(img, sc.get("stamp", "TRUE"), W / 2, 270 + n * size * 1.25 + 140, (lt - 0.5 - n * 0.25) / 0.22)
    return img

def b_recap(sc, lt, dur, t):
    img = lab(t); d = ImageDraw.Draw(img)
    text(img, "QUICK RECAP", 92, W / 2, 150, GOLD, u=1)
    n = len(sc["items"])
    for i, s in enumerate(sc["items"]):
        u = ease((lt - 0.3 - i * (dur - 1.0) / n) / 0.3); y = 310 + i * 130
        if u <= 0: continue
        d.rounded_rectangle([420, y - 32, 484, y + 32], 12, outline=CYAN, width=5)
        if u > 0.6: d.line([(432, y), (450, y + 20), (496, y - 36)], fill=GREEN, width=10)
        text(img, s, 60, 530, y, WHITE, anchor="lm", u=u, maxw=1250)
    return img

def b_outro(sc, lt, dur, t):
    img = lab(t); d = ImageDraw.Draw(img)
    text(img, sc.get("q", "Which one sounded the MOST fake?"), 74, W / 2, 240, WHITE)
    click = sc.get("click_at", 1.6); on = ease((lt - click) / 0.25); cx, cy, w_, h_ = W / 2, 440, 300, 130
    d.rounded_rectangle([cx - w_ / 2, cy - h_ / 2, cx + w_ / 2, cy + h_ / 2], h_ // 2, fill=GOLD if on > 0.5 else (50, 40, 90), outline=WHITE, width=6)
    kx = cx - w_ / 2 + h_ / 2 + (w_ - h_) * on; d.ellipse([kx - h_ / 2 + 16, cy - h_ / 2 + 16, kx + h_ / 2 - 16, cy + h_ / 2 - 16], fill=WHITE)
    text(img, "FAKE", 60, cx - w_ / 2 - 110, cy, WHITE if on < 0.5 else DIM); text(img, "TRUE", 60, cx + w_ / 2 + 110, cy, GOLD if on >= 0.5 else DIM)
    pill(img, "SUBSCRIBE · NEW DEEP DIVE EVERY TUE & FRI", 40, W / 2, 640, fill=PINK, ink=WHITE, u=ease((lt - click - 0.4) / 0.4))
    return img

# ---------------- 5 / hook: the brain that feels no pain ----------------
def probe(d, x, y, ang=-35, L=360, col=(210, 215, 230)):
    a = math.radians(ang); x2, y2 = x + L * math.cos(a), y + L * math.sin(a)
    d.line([(x, y), (x2, y2)], fill=col, width=12); d.ellipse([x - 9, y - 9, x + 9, y + 9], fill=GOLD)
    d.line([(x2, y2), (x2 + 60 * math.cos(a), y2 + 60 * math.sin(a))], fill=(90, 100, 130), width=26)

def spark(img, x, y, t, col=GOLD, r=70):
    fl = 0.7 + 0.3 * math.sin(t * 17) * math.sin(t * 5.3); halo(img, x, y, r, col, 230 * fl)
    d = ImageDraw.Draw(img)
    for k in range(6):
        a = k / 6 * 6.283 + t * 3; d.line([(x, y), (x + 40 * fl * math.cos(a), y + 40 * fl * math.sin(a))], fill=(255, 245, 210), width=3)

def b_brain(sc, lt, dur, t):
    mode = sc.get("mode"); img = lab(t)
    bx, by = 600, 520; bob = 6 * math.sin(t * 1.4)
    if mode == "hook":
        halo(img, bx, by, 330, (120, 50, 150), 110); paste(img, SIDE, bx, by + bob)
        d = ImageDraw.Draw(img); px, py = bx - 120, by - 150 + bob
        probe(d, px, py, -40); spark(img, px, py, t)
        for i, s in enumerate(sc["lines"]): text(img, s, 118 if i == 0 else 132, 1420, 400 + i * 150, GOLD if i == 1 else WHITE, maxw=880, u=1.0)
        pill(img, "SURGEONS OPERATE WHILE YOU'RE AWAKE", 34, 1420, 660, fill=CYAN, u=ease((lt - 0.6) / 0.4))
    elif mode == "nopain":
        paste(img, SIDE, bx, by + bob); d = ImageDraw.Draw(img)
        r = random.Random(3)
        for k in range(14):                                                   # "pain sensor" icons: empty
            x, y = bx + r.uniform(-260, 260), by + r.uniform(-170, 140)
            u = ease((lt - 0.3 - k * 0.08) / 0.3)
            if u > 0: d.ellipse([x - 16, y - 16, x + 16, y + 16], outline=DIM, width=3); d.line([(x - 10, y + 10), (x + 10, y - 10)], fill=RED, width=4)
        text(img, "0", 260, 1440, 380, GOLD); text(img, "PAIN RECEPTORS", 70, 1440, 540, WHITE)
        pill(img, "IN THE BRAIN TISSUE ITSELF", 36, 1440, 650, fill=CYAN, u=ease((lt - 1.0) / 0.4))
    elif mode == "meninges":
        u = ease((lt - 0.3) / 0.8); paste(img, SIDE, bx, by + bob)
        d = ImageDraw.Draw(img)
        if u > 0:
            ring = Image.new("L", (W, H), 0); rd = ImageDraw.Draw(ring)
            rd.ellipse([bx - 400, by - 300 + bob, bx + 380, by + 260 + bob], outline=255, width=14)
            img.paste(Image.new("RGB", (W, H), GOLD), (0, 0), ring.filter(ImageFilter.GaussianBlur(4)).point(lambda v: int(v * u)))
            fl = 0.6 + 0.4 * math.sin(t * 8)
            for k in range(8):
                a = k / 8 * 6.283 + 0.3; x, y = bx - 10 + 390 * math.cos(a), by - 20 + bob + 280 * math.sin(a)
                halo(img, x, y, 34, RED, 200 * fl * u)
        text(img, "HEADACHES COME FROM", 54, 1440, 360, WHITE); text(img, "AROUND THE BRAIN", 84, 1440, 450, GOLD, maxw=820)
        pill(img, "MEMBRANES · VESSELS · NERVES", 34, 1440, 580, fill=CYAN, u=ease((lt - 0.9) / 0.4))
    elif mode == "awake":
        steps = [("SCALP NUMBED", 0.2), ("ASLEEP WHILE THE SKULL IS OPENED", 0.33), ("WOKEN UP", 0.62)]
        k = 0
        for i, (_, f) in enumerate(steps):
            if lt >= f * dur: k = i
        paste(img, SIDE_S, 520, 520 + bob, 1.0)
        d = ImageDraw.Draw(img)
        if k < 2:
            for j in range(3): text(img, "z", 70 - j * 12, 780 + j * 50, 300 - j * 60 + 8 * math.sin(t * 2 + j), VIOLET, u=1)
        else:
            d.ellipse([740, 210, 1000, 330], fill=WHITE); d.polygon([(780, 315), (760, 380), (830, 325)], fill=WHITE)
            d.text((870, 270), "I'm awake!", font=F(40, "Black"), fill=INK, anchor="mm")
        for i, (s, f) in enumerate(steps):
            y = 360 + i * 130; on = i <= k
            d.rounded_rectangle([1130, y - 34, 1198, y + 34], 14, outline=CYAN if on else DIM, width=5)
            if i < k or (i == k and lt > f * dur + 0.6): d.line([(1142, y), (1160, y + 20), (1206, y - 36)], fill=GREEN, width=10)
            text(img, s, 46, 1230, y, WHITE if on else DIM, anchor="lm", maxw=640, w="Bold")
    elif mode == "map":
        paste(img, SIDE, bx, by + bob); d = ImageDraw.Draw(img)
        pts = [(bx - 200, by - 60), (bx - 90, by + 10), (bx + 40, by - 120), (bx - 230, by + 70), (bx + 120, by - 20)]
        k = int(lt / 1.1) % len(pts); px, py = pts[k]; py += bob
        for j in range(k): d.ellipse([pts[j][0] - 22, pts[j][1] + bob - 22, pts[j][0] + 22, pts[j][1] + bob + 22], fill=GREEN if j % 2 == 0 else RED)
        probe(d, px, py, -40, L=300); spark(img, px, py, t, r=50)
        d = ImageDraw.Draw(img)
        words = ["“seven, eight…”", "“a house”", "“a dog”", "“nine, ten…”"]
        d.rounded_rectangle([1180, 290, 1720, 440], 60, fill=WHITE); d.polygon([(1230, 430), (1200, 500), (1290, 438)], fill=WHITE)
        d.text((1450, 365), words[k % 4], font=F(54, "Black"), fill=INK, anchor="mm")
        text(img, "MAPPING THE BRAIN", 62, 1450, 600, GOLD, maxw=760)
        text(img, "while the patient talks", 40, 1450, 680, WHITE, w="SemiBold")
    return img

# ---------------- 1: blind spot ----------------
def eye_diagram(img, cx, cy, R, t, show_disc=True, rays=True):
    d = ImageDraw.Draw(img)
    d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=(28, 22, 60), outline=(210, 210, 240), width=6)
    d.arc([cx - R + 14, cy - R + 14, cx + R - 14, cy + R - 14], -120, 120, fill=CYAN, width=16)        # retina
    d.ellipse([cx - R - 30, cy - 70, cx - R + 50, cy + 70], fill=(150, 200, 255), outline=WHITE, width=3)  # lens
    nx, ny = cx + R * math.cos(math.radians(18)), cy + R * math.sin(math.radians(18))
    d.polygon([(nx - 6, ny - 34), (nx + 260, ny - 18), (nx + 260, ny + 50), (nx - 6, ny + 30)], fill=(200, 170, 90))   # optic nerve
    text(img, "OPTIC NERVE", 30, nx + 200, ny + 90, (220, 200, 140), w="Bold", shadow=False)
    if rays:
        for k, ty in enumerate((-0.6, -0.2, 0.3)):
            a = math.radians(ty * 60) if ty != 0.3 else math.radians(18); tx, tyy = cx + (R - 14) * math.cos(a), cy + (R - 14) * math.sin(a)
            p = (t * 0.8 + k * 0.33) % 1; sx = cx - R - 300
            d.line([(sx, cy + ty * 40), (cx - R, cy + ty * 20), (tx, tyy)], fill=(255, 240, 160), width=3)
            x = sx + (tx - sx) * p; y = cy + ty * 40 + (tyy - cy - ty * 40) * p; d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=GOLD)
    if show_disc:
        fl = 0.6 + 0.4 * math.sin(t * 5); halo(img, nx - 8, ny, 46, RED, 220 * fl)
        d = ImageDraw.Draw(img); d.ellipse([nx - 26, ny - 26, nx + 10, ny + 26], fill=(20, 10, 20), outline=RED, width=5)
    return nx, ny

def b_eye(sc, lt, dur, t):
    mode = sc.get("mode"); img = lab(t)
    if mode == "hole":
        d = ImageDraw.Draw(img); r = random.Random(6)
        for k in range(46):                                                    # a 'scene' made of colored blobs with a hole
            x, y = r.uniform(140, 1060), r.uniform(200, 860); c = r.choice([CYAN, PINK, GOLD, VIOLET, GREEN])
            d.ellipse([x - 40, y - 40, x + 40, y + 40], fill=tuple(int(v * 0.55) for v in c))
        u = ease((lt - 0.6) / 0.8); hx, hy = 760, 520
        if u > 0:
            hole = Image.new("L", (W, H), 0); ImageDraw.Draw(hole).ellipse([hx - 140 * u, hy - 140 * u, hx + 140 * u, hy + 140 * u], fill=255)
            img.paste(Image.new("RGB", (W, H), (2, 2, 6)), (0, 0), hole.filter(ImageFilter.GaussianBlur(10)))
            d = ImageDraw.Draw(img); d.ellipse([hx - 140 * u, hy - 140 * u, hx + 140 * u, hy + 140 * u], outline=RED, width=5)
        text(img, "A HOLE", 130, 1480, 400, GOLD); text(img, "IN EACH EYE", 70, 1480, 530, WHITE)
        pill(img, "RIGHT NOW", 40, 1480, 650, fill=PINK, ink=WHITE, u=ease((lt - 1.0) / 0.4))
    elif mode == "disc":
        eye_diagram(img, 720, 520, 260, t)
        text(img, "NO LIGHT", 90, 1500, 380, GOLD); text(img, "SENSORS HERE", 70, 1500, 480, WHITE)
        pill(img, "WHERE THE NERVE EXITS", 36, 1500, 590, fill=CYAN, u=ease((lt - 0.8) / 0.4))
    elif mode == "moons":
        d = ImageDraw.Draw(img); n = int(9 * eout((lt - 0.2) / 2.0) + 0.999) if lt > 0.2 else 0
        for k in range(9):
            if k >= n: break
            x = 260 + k * 175; y = 470
            halo(img, x, y, 70, (200, 200, 170), 90); d = ImageDraw.Draw(img)
            d.ellipse([x - 72, y - 72, x + 72, y + 72], fill=(232, 228, 210)); d.ellipse([x - 30, y - 34, x - 4, y - 8], fill=(200, 196, 180)); d.ellipse([x + 16, y + 10, x + 44, y + 38], fill=(205, 200, 184))
        text(img, f"{n}", 160, W / 2, 230, GOLD, u=1 if n else 0)
        text(img, "FULL MOONS WIDE", 64, W / 2, 680, WHITE); pill(img, "YOUR BLIND SPOT", 40, W / 2, 790, fill=PINK, ink=WHITE, u=ease((lt - 1.4) / 0.4))
    elif mode == "fill":
        d = ImageDraw.Draw(img)
        for k in range(14): d.line([(140, 200 + k * 50), (1080, 200 + k * 50)], fill=(60, 50, 120) if k % 2 else (90, 70, 170), width=26)
        u = ease((lt - 1.0) / 1.6); hx, hy = 610, 530
        hole = Image.new("L", (W, H), 0); ImageDraw.Draw(hole).ellipse([hx - 130, hy - 130, hx + 130, hy + 130], fill=int(255 * (1 - u)))
        img.paste(Image.new("RGB", (W, H), (2, 2, 6)), (0, 0), hole.filter(ImageFilter.GaussianBlur(6)))
        d = ImageDraw.Draw(img); d.ellipse([hx - 130, hy - 130, hx + 130, hy + 130], outline=GOLD if u > 0.05 else RED, width=4)
        text(img, "YOUR BRAIN", 84, 1480, 400, WHITE); text(img, "PAINTS IT IN", 96, 1480, 510, GOLD)
        pill(img, "+ THE OTHER EYE COVERS IT", 34, 1480, 630, fill=CYAN, u=ease((lt - 1.2) / 0.4))
    else:   # demo
        img = lab(t, web=False); d = ImageDraw.Draw(img)
        cxp, dxp, y = 520, 1400, 470
        d.line([(cxp - 50, y), (cxp + 50, y)], fill=WHITE, width=14); d.line([(cxp, y - 50), (cxp, y + 50)], fill=WHITE, width=14)
        d.ellipse([dxp - 48, y - 48, dxp + 48, y + 48], fill=GOLD)
        text(img, "CLOSE YOUR LEFT EYE · STARE AT THE +", 46, W / 2, 180, WHITE, w="Bold", u=ease(lt / 0.4))
        text(img, "move closer or farther… the dot vanishes", 40, W / 2, 760, CYAN, w="SemiBold", u=ease((lt - 1.5) / 0.4))
    return img

# ---------------- 2: stopped clock ----------------
def clock(img, cx, cy, R, sec, frozen=False):
    d = ImageDraw.Draw(img)
    d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=(20, 16, 44), outline=WHITE, width=8)
    for k in range(60):
        a = k / 60 * 6.283; L = 30 if k % 5 == 0 else 12
        d.line([(cx + (R - 12 - L) * math.sin(a), cy - (R - 12 - L) * math.cos(a)), (cx + (R - 12) * math.sin(a), cy - (R - 12) * math.cos(a))], fill=WHITE if k % 5 == 0 else DIM, width=5 if k % 5 == 0 else 3)
    d.line([(cx, cy), (cx + R * 0.45 * math.sin(2.1), cy - R * 0.45 * math.cos(2.1))], fill=WHITE, width=14)
    d.line([(cx, cy), (cx + R * 0.65 * math.sin(5.2), cy - R * 0.65 * math.cos(5.2))], fill=WHITE, width=10)
    a = sec / 60 * 6.283; d.line([(cx, cy), (cx + (R - 30) * math.sin(a), cy - (R - 30) * math.cos(a))], fill=RED if frozen else GOLD, width=6)
    d.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=GOLD)

def b_clock(sc, lt, dur, t):
    mode = sc.get("mode"); img = lab(t)
    if mode == "freeze2":
        clock(img, 640, 520, 300, 12 + int(lt)); text(img, "YOUR BRAIN", 80, 1440, 420, WHITE); text(img, "COVERING ITS TRACKS", 80, 1440, 520, GOLD, maxw=820)
    elif mode == "freeze":
        first = 1.0 + 1.6; sec = 12 + (0 if lt < first else 1 + int(lt - first))   # first tick held much longer (exaggerated)
        fr = lt < first and lt > 0.4
        clock(img, 640, 520, 300, sec, frozen=fr)
        if fr: text(img, "…frozen?", 60, 640, 885, RED, w="Black")
        text(img, "THE FIRST TICK", 80, 1440, 420, WHITE); text(img, "LASTS LONGER", 90, 1440, 520, GOLD)
        pill(img, "SHOWN EXAGGERATED", 32, 1440, 630, fill=(60, 50, 110), ink=WHITE, u=ease((lt - 1.0) / 0.4))
    elif mode == "saccade":
        d = ImageDraw.Draw(img); A, B = (420, 520), (1500, 520)
        cyc = 2.6; p = (lt % cyc) / cyc; moving = 0.45 < p < 0.62
        clock(img, B[0], B[1], 170, 12)
        d = ImageDraw.Draw(img); d.rounded_rectangle([A[0] - 140, A[1] - 110, A[0] + 140, A[1] + 110], 20, outline=CYAN, width=5)
        text(img, "LOOK", 50, A[0], A[1], CYAN)
        k = 0 if p < 0.45 else (1 if p >= 0.62 else (p - 0.45) / 0.17)
        gx = A[0] + (B[0] - A[0]) * ease(k); gy = A[1]
        if moving:
            blur = Image.new("RGB", (W, H), (0, 0, 0))
            for j in range(10): ImageDraw.Draw(blur).line([(400, 360 + j * 34), (1600, 360 + j * 34)], fill=(70, 60, 130), width=18)
            img = Image.blend(img, blur.filter(ImageFilter.GaussianBlur(14)), 0.6); d = ImageDraw.Draw(img)
            d.rounded_rectangle([660, 440, 1260, 600], 30, fill=(4, 4, 10), outline=RED, width=5)
            d.text((960, 520), "BLUR HIDDEN", font=F(58, "Black"), fill=RED, anchor="mm")
        d.ellipse([gx - 26, gy - 26, gx + 26, gy + 26], outline=GOLD, width=6); d.ellipse([gx - 8, gy - 8, gx + 8, gy + 8], fill=GOLD)
        text(img, "EYE JUMP", 54, W / 2, 230, WHITE, u=1); text(img, "your eyes do this all day", 38, W / 2, 300, DIM, w="SemiBold")
    else:   # backfill timeline
        d = ImageDraw.Draw(img); y = 520; x0, x1 = 260, 1660
        d.line([(x0, y), (x1, y)], fill=DIM, width=6)
        jA, jB = 700, 900
        d.rounded_rectangle([x0, y - 50, jA, y + 50], 16, fill=(40, 60, 110)); text(img, "LOOKING", 36, (x0 + jA) / 2, y, WHITE, w="Bold", shadow=False)
        d.rounded_rectangle([jB, y - 50, x1, y + 50], 16, fill=(110, 80, 30)); text(img, "THE CLOCK", 36, (jB + x1) / 2, y, WHITE, w="Bold", shadow=False)
        u = ease((lt - 1.0) / 1.2)
        d.rounded_rectangle([jA, y - 50, jA + (jB - jA) * 1.0, y + 50], 16, outline=RED, width=4)
        if u > 0: d.rounded_rectangle([jB - (jB - jA) * u, y - 50, jB, y + 50], 16, fill=GOLD)
        text(img, "EYE JUMP" if u < 0.5 else "FILLED IN", 34, (jA + jB) / 2, y - 100, RED if u < 0.5 else GOLD, w="Bold")
        if u > 0:
            ax = jB - (jB - jA) * u; d.polygon([(ax - 30, y + 90), (ax + 10, y + 70), (ax + 10, y + 110)], fill=GOLD)
            d.line([(ax + 10, y + 90), (jB, y + 90)], fill=GOLD, width=6)
        text(img, "BACKDATED", 90, W / 2, 250, GOLD); text(img, "your brain rewrites the last moment", 42, W / 2, 330, WHITE, w="SemiBold")
    return img

# ---------------- 3: tickle ----------------
def feather(d, x, y, ang, L=260, col=(240, 235, 255)):
    a = math.radians(ang); ex, ey = x + L * math.cos(a), y + L * math.sin(a)
    d.line([(x, y), (ex, ey)], fill=col, width=6)
    for k in range(1, 14):
        f = k / 14; px, py = x + (ex - x) * f, y + (ey - y) * f; w = 60 * math.sin(f * math.pi) + 8
        for s in (-1, 1):
            b = a + s * 1.0; d.line([(px, py), (px + w * math.cos(b) * 0.9, py + w * math.sin(b) * 0.9 - 6)], fill=col, width=4)

def wave(d, x0, x1, y, amp, t, col, ph=0, width=6):
    pts = [(x, y + amp * math.sin(x / 40 + t * 6 + ph)) for x in range(int(x0), int(x1), 6)]
    d.line(pts, fill=col, width=width)

def b_tickle(sc, lt, dur, t):
    mode = sc.get("mode"); img = lab(t); d = ImageDraw.Draw(img)
    if mode == "try2":
        hand(d, 560, 520, 1.0, (205, 170, 150)); wig = 20 * math.sin(t * 9); feather(d, 760 + wig, 640, -110 + wig * 0.5, L=300)
        text(img, "SOMEONE ELSE", 96, 1400, 420, GOLD, maxw=820); text(img, "has to do the tickling", 44, 1400, 520, WHITE, w="SemiBold")
    elif mode == "try":
        wig = 20 * math.sin(t * 9); feather(d, 520 + wig, 620, -60 + wig * 0.5, L=340)
        d.ellipse([700, 280, 960, 540], outline=WHITE, width=8); d.line([(780, 470), (880, 470)], fill=WHITE, width=8)
        d.ellipse([770, 370, 800, 400], fill=WHITE); d.ellipse([860, 370, 890, 400], fill=WHITE)
        text(img, "NOTHING.", 120, 1440, 440, GOLD); text(img, "you can't tickle yourself", 44, 1440, 550, WHITE, w="SemiBold")
    elif mode in ("predict", "cancel"):
        paste(img, SIDE_C, 520, 420 + 5 * math.sin(t * 1.4)); d = ImageDraw.Draw(img)
        halo(img, 700, 545, 80, CYAN, 220 * (0.7 + 0.3 * math.sin(t * 6))); d = ImageDraw.Draw(img)
        text(img, "CEREBELLUM", 40, 760, 790, CYAN, w="Bold")
        x0, x1 = 1000, 1780
        text(img, "YOUR MOVE", 36, x0, 260, WHITE, anchor="lm", w="Bold"); wave(d, x0, x1, 330, 40, t, PINK)
        text(img, "PREDICTION", 36, x0, 440, CYAN, anchor="lm", w="Bold"); wave(d, x0, x1, 510, 40 * ease((lt - 0.4) / 0.8), t, CYAN, ph=math.pi)
        if mode == "cancel":
            u = ease((lt - 0.6) / 1.2)
            text(img, "WHAT YOU FEEL", 36, x0, 620, GOLD, anchor="lm", w="Bold"); wave(d, x0, x1, 690, 40 * (1 - u), t, GOLD)
            if u > 0.5: pill(img, "CANCELLED", 40, 1390, 800, fill=RED, ink=WHITE, u=ease((lt - 1.4) / 0.3))
    else:   # delay
        u = ease((lt - 0.6) / max(2.0, dur - 2.0))
        x0, x1, y = 300, 1100, 640
        d.line([(x0, y), (x1, y)], fill=DIM, width=10); kx = x0 + (x1 - x0) * u
        d.line([(x0, y), (kx, y)], fill=CYAN, width=10); d.ellipse([kx - 26, y - 26, kx + 26, y + 26], fill=WHITE)
        text(img, "DELAY", 50, (x0 + x1) / 2, y - 90, CYAN); text(img, "none", 32, x0, y + 60, DIM, w="Bold"); text(img, "longer", 32, x1, y + 60, DIM, w="Bold")
        mx, my0, my1 = 1500, 780, 280; lvl = 0.08 + 0.92 * u
        d.rounded_rectangle([mx - 70, my1, mx + 70, my0], 30, outline=WHITE, width=5)
        d.rounded_rectangle([mx - 58, my0 - 12 - (my0 - my1 - 24) * lvl, mx + 58, my0 - 12], 24, fill=PINK)
        text(img, "TICKLISH", 46, mx, my0 + 60, PINK)
        wig = 12 * math.sin(t * 9) * u; feather(d, 470 + wig, 470, -30 + wig, L=280)
    return img

# ---------------- 4: rubber hand ----------------
def hand(d, cx, cy, s, col, outline=None):
    d.rounded_rectangle([cx - 70 * s, cy - 40 * s, cx + 70 * s, cy + 110 * s], int(40 * s), fill=col, outline=outline, width=4 if outline else 0)
    for k, (dx, L) in enumerate(((-52, 120), (-18, 150), (18, 140), (52, 110))):
        d.rounded_rectangle([cx + dx * s - 15 * s, cy - 40 * s - L * s, cx + dx * s + 15 * s, cy - 10 * s], int(15 * s), fill=col, outline=outline, width=4 if outline else 0)
    d.line([(cx - 70 * s, cy + 50 * s), (cx - 125 * s, cy - 20 * s)], fill=col, width=int(32 * s))
    d.ellipse([cx - 141 * s, cy - 36 * s, cx - 109 * s, cy - 4 * s], fill=col)
    d.rounded_rectangle([cx - 60 * s, cy + 100 * s, cx + 60 * s, cy + 260 * s], int(20 * s), fill=col)

def brush(d, x, y, col=GOLD):
    d.rounded_rectangle([x - 12, y - 180, x + 12, y - 40], 8, fill=(150, 100, 60)); d.rectangle([x - 16, y - 50, x + 16, y - 20], fill=(190, 190, 200))
    for k in range(-14, 16, 4): d.line([(x + k * 0.9, y - 20), (x + k, y + 20)], fill=col, width=3)

def b_hand(sc, lt, dur, t):
    mode = sc.get("mode"); img = lab(t); d = ImageDraw.Draw(img)
    d.rectangle([0, 760, W, H], fill=(22, 18, 44))
    RX, FX, HY = 520, 1200, 520
    hand(d, RX, HY, 1.15, (205, 170, 150)); hand(d, FX, HY, 1.15, (235, 160, 175) if mode != "adopt" else (240, 175, 185), outline=(255, 120, 190))
    d.rounded_rectangle([830, 160, 880, 820], 10, fill=(70, 60, 120), outline=(130, 120, 200), width=4)    # screen
    text(img, "YOUR REAL HAND", 34, RX, 870, WHITE, w="Bold"); text(img, "(hidden from you)", 28, RX, 915, DIM, w="SemiBold")
    text(img, "RUBBER HAND", 34, FX, 870, PINK, w="Bold"); text(img, "(what you see)", 28, FX, 915, DIM, w="SemiBold")
    eyx, eyy = 1600, 250                                                    # viewer's eye looking at the rubber hand
    d.ellipse([eyx - 60, eyy - 34, eyx + 60, eyy + 34], fill=WHITE); d.ellipse([eyx - 60, eyy - 24, eyx - 16, eyy + 20], fill=INK)
    d.line([(eyx - 70, eyy + 20), (FX + 60, HY - 120)], fill=(120, 110, 200), width=3)
    if mode == "setup":
        pill(img, "A SCREEN HIDES YOUR HAND", 40, 960, 110, fill=CYAN, u=ease((lt - 0.4) / 0.4))
    elif mode in ("brush", "adopt"):
        by = HY - 40 + 60 * math.sin(t * 4)
        brush(d, RX + 20, by); brush(d, FX + 20, by)
        if mode == "brush": pill(img, "SAME STROKES · SAME MOMENT", 40, 960, 110, fill=GOLD, u=ease((lt - 0.3) / 0.4))
        else:
            u = ease((lt - 0.8) / 1.2); halo(img, FX, HY, 260, PINK, 140 * u); d = ImageDraw.Draw(img); brush(d, FX + 20, by)
            text(img, "“THAT'S MY HAND”", 64, 960, 110, GOLD, u=u)
    else:   # threat
        hit = lt > 1.0; hx = FX + 40; hy = HY - 300 + (220 * ease((lt - 0.6) / 0.4) if lt > 0.6 else 0)
        d.rounded_rectangle([hx - 14, hy - 200, hx + 14, hy], 8, fill=(150, 100, 60)); d.rounded_rectangle([hx - 80, hy - 40, hx + 80, hy + 20], 10, fill=(170, 175, 190))
        mx, my = 1620, 640                                                 # sweat meter
        d.rounded_rectangle([mx - 150, my - 120, mx + 150, my + 120], 20, fill=(10, 8, 26), outline=CYAN, width=4)
        pts = []
        for k in range(60):
            x = mx - 130 + k * 260 / 60; spike = 1 if hit and k > 30 else 0
            y = my + 40 - spike * 90 * math.exp(-((k - 38) / 6) ** 2) - 6 * math.sin(k * 0.8 + t * 4)
            pts.append((x, y))
        d.line(pts, fill=GOLD, width=4)
        text(img, "SKIN SWEAT", 28, mx, my - 90, CYAN, w="Bold")
        if hit:
            for k in range(3): d.ellipse([RX - 80 + k * 70, HY - 200 + ((t * 120 + k * 40) % 80), RX - 62 + k * 70, HY - 176 + ((t * 120 + k * 40) % 80)], fill=(140, 200, 255))
            text(img, "FLINCH!", 80, 960, 110, RED)
    return img

# ---------------- 6: sleep wash ----------------
CELLG = [(c, r) for r in range(5) for c in range(9)]
def b_sleep(sc, lt, dur, t):
    mode = sc.get("mode"); img = lab(t, web=False); d = ImageDraw.Draw(img)
    gap = {"night": 0.0, "gaps": ease((lt - 0.6) / 1.8), "flush": 1.0, "twice": 1.0}.get(mode, 0)
    ox, oy = 110, 200; pitch = 132
    sp = 12 + 44 * gap; sz = pitch - sp
    if mode == "night":
        halo(img, 1580, 260, 120, (200, 200, 255), 120); d = ImageDraw.Draw(img)
        d.ellipse([1500, 180, 1660, 340], fill=(235, 235, 255)); d.ellipse([1540, 160, 1700, 320], fill=(14, 10, 34))
        for j in range(3): text(img, "z", 80 - j * 16, 1420 - j * 60, 420 + j * 70 + 8 * math.sin(t * 2 + j), VIOLET)
    for c, r in CELLG:
        x = ox + c * pitch + pitch / 2; y = oy + r * pitch + pitch / 2
        if mode == "night" and x > 1250: continue
        if mode != "night" and x > 1300: continue
        rr = sz / 2; wob = 3 * math.sin(t * 2 + c + r)
        d.rounded_rectangle([x - rr + wob, y - rr, x + rr + wob, y + rr], int(rr * 0.6), fill=(70, 40, 120), outline=PINK, width=4)
        d.ellipse([x - rr * 0.3, y - rr * 0.3, x + rr * 0.3, y + rr * 0.3], fill=(150, 80, 180))
    if mode in ("flush", "twice"):
        for k in range(160):
            lane = k % 4; yl = oy + (lane + 1) * pitch
            speed = 300 if mode == "flush" else 600
            x = (k * 61 + t * speed) % 1190 + ox
            d.ellipse([x - 6, yl - 6, x + 6, yl + 6], fill=CYAN)
        for k in range(24):
            lane = k % 4; yl = oy + (lane + 1) * pitch
            x = (k * 140 + t * (180 if mode == "flush" else 360)) % 1190 + ox
            d.ellipse([x - 10, yl - 10, x + 10, yl + 10], fill=GOLD)
    if mode == "night":
        text(img, "WHILE YOU SLEEP", 60, 1500, 640, WHITE); pill(img, "THE CLEANING SHIFT STARTS", 34, 1500, 740, fill=CYAN)
    elif mode == "gaps":
        d.rounded_rectangle([1340, 360, 1800, 680], 30, fill=(8, 6, 20)); text(img, f"+{int(60 * gap)}%", 150, 1570, 480, GOLD)
        text(img, "SPACE BETWEEN CELLS", 34, 1570, 600, WHITE, w="Bold"); pill(img, "MICE · SCIENCE, 2013", 28, 1570, 780, fill=(60, 50, 110), ink=WHITE)
    elif mode == "flush":
        d.rounded_rectangle([1340, 380, 1800, 660], 30, fill=(8, 6, 20)); text(img, "FLUID", 70, 1570, 450, CYAN); text(img, "FLUSHES WASTE", 46, 1570, 540, WHITE)
        d.ellipse([1430, 600, 1450, 620], fill=GOLD); text(img, "= waste protein", 28, 1590, 610, GOLD, w="Bold")
    else:
        d.rounded_rectangle([1340, 360, 1800, 680], 30, fill=(8, 6, 20)); text(img, "2×", 170, 1570, 480, GOLD)
        text(img, "FASTER CLEARING", 40, 1570, 610, WHITE, w="Bold")
    return img

# ---------------- 7: taxi ----------------
_r = random.Random(21)
STREETS = []
GX = [130 + k * 88 + _r.uniform(-16, 16) for k in range(12)]; GY = [190 + k * 85 + _r.uniform(-14, 14) for k in range(9)]
for i, y in enumerate(GY):
    for j in range(len(GX) - 1):
        if _r.random() < 0.85: STREETS.append(((GX[j], y + (j % 3) * 3), (GX[j + 1], y + ((j + 1) % 3) * 3)))
for j, x in enumerate(GX):
    for i in range(len(GY) - 1):
        if _r.random() < 0.8: STREETS.append(((x, GY[i]), (x, GY[i + 1])))
STREETS.append(((GX[0], GY[7]), (GX[6], GY[1])))
ROUTE = [(GX[1], GY[8]), (GX[1], GY[6]), (GX[4], GY[6]), (GX[4], GY[3]), (GX[8], GY[3]), (GX[8], GY[1]), (GX[10], GY[1])]
def b_taxi(sc, lt, dur, t):
    mode = sc.get("mode"); img = lab(t, web=False); d = ImageDraw.Draw(img)
    if mode in ("map", "count"):
        d.rounded_rectangle([80, 150, 1150, 900], 30, fill=(14, 12, 34))
        for a, b in STREETS: d.line([a, b], fill=(78, 68, 140), width=6)
        u = eout((lt - 0.3) / max(1.5, dur - 1.0)); n = len(ROUTE) - 1; seg = u * n
        pts = ROUTE[:int(seg) + 1]
        if int(seg) < n:
            a, b = ROUTE[int(seg)], ROUTE[int(seg) + 1]; f = seg - int(seg); pts = pts + [(a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)]
        if len(pts) > 1: d.line(pts, fill=GOLD, width=10, joint="curve")
        x, y = pts[-1]; d.rounded_rectangle([x - 30, y - 18, x + 30, y + 18], 8, fill=(20, 20, 24), outline=GOLD, width=3)
        if mode == "map":
            text(img, "THE KNOWLEDGE", 92, 1540, 420, GOLD, maxw=640); text(img, "London's taxi test", 44, 1540, 520, WHITE, w="SemiBold")
            pill(img, "NO MAP · NO GPS", 38, 1540, 630, fill=CYAN, u=ease((lt - 0.8) / 0.4))
        else:
            v = 25000 * eout((lt - 0.2) / 2.0)
            text(img, f"{int(v):,}", 170, 1540, 380, GOLD, maxw=640); text(img, "STREETS", 70, 1540, 510, WHITE)
            pill(img, "3–4 YEARS · ~HALF PASS", 38, 1540, 630, fill=CYAN, u=ease((lt - 2.2) / 0.4))
    else:
        bx, by = 620, 520; img = lab(t, web=True); paste(img, SIDE_C, bx, by)
        g = 1.0 if mode == "scan" else 1.0 + 0.5 * ease((lt - 0.6) / 1.6)
        hx, hy = bx + 40, by + 70
        halo(img, hx, hy, 70 * g, GOLD, 230 if mode != "scan" else 140); d = ImageDraw.Draw(img)
        d.ellipse([hx - 60 * g, hy - 24 * g, hx + 60 * g, hy + 24 * g], fill=GOLD if mode != "scan" else (150, 120, 60))
        if mode == "scan":
            sy = by - 260 + (t * 300) % 560; d.line([(bx - 420, sy), (bx + 420, sy)], fill=CYAN, width=4)
            v = 79 * eout((lt - 0.2) / 1.4); text(img, f"{int(round(v))}", 190, 1500, 400, GOLD); text(img, "TRAINEES SCANNED", 54, 1500, 530, WHITE)
            pill(img, "BEFORE  →  AFTER", 38, 1500, 640, fill=CYAN, u=ease((lt - 1.0) / 0.4))
        else:
            d.line([(hx - 60, hy + 10), (300, 820)], fill=GOLD, width=3); text(img, "HIPPOCAMPUS", 40, 300, 860, GOLD, w="Bold")
            text(img, "IT GREW", 120, 1500, 420, GOLD); text(img, "memory & navigation", 44, 1500, 530, WHITE, w="SemiBold")
            pill(img, "IN THE ONES WHO PASSED", 36, 1500, 640, fill=CYAN, u=ease((lt - 1.0) / 0.4))
    return img

# ---------------- 8: one cubic millimeter ----------------
def cube(d, cx, cy, s, col=CYAN, fill=(40, 60, 110)):
    o = s * 0.45
    f = [(cx - s / 2, cy - s / 2 + o / 2), (cx + s / 2, cy - s / 2 + o / 2), (cx + s / 2, cy + s / 2 + o / 2), (cx - s / 2, cy + s / 2 + o / 2)]
    tp = [(cx - s / 2, cy - s / 2 + o / 2), (cx - s / 2 + o, cy - s / 2 - o / 2), (cx + s / 2 + o, cy - s / 2 - o / 2), (cx + s / 2, cy - s / 2 + o / 2)]
    rs = [(cx + s / 2, cy - s / 2 + o / 2), (cx + s / 2 + o, cy - s / 2 - o / 2), (cx + s / 2 + o, cy + s / 2 - o / 2), (cx + s / 2, cy + s / 2 + o / 2)]
    d.polygon(f, fill=fill, outline=col); d.polygon(tp, fill=tuple(min(255, c + 30) for c in fill), outline=col); d.polygon(rs, fill=tuple(max(0, c - 15) for c in fill), outline=col)
    for poly in (f, tp, rs): d.line(poly + [poly[0]], fill=col, width=4)

NETP = [(math.sqrt(random.Random(k * 5).random()) * math.cos(random.Random(k * 5 + 1).uniform(0, 6.283)), math.sqrt(random.Random(k * 5).random()) * math.sin(random.Random(k * 5 + 1).uniform(0, 6.283))) for k in range(120)]
def b_cube(sc, lt, dur, t):
    mode = sc.get("mode"); img = lab(t); d = ImageDraw.Draw(img)
    if mode == "rice":
        rx, ry = 640, 540
        halo(img, rx, ry, 260, (120, 110, 80), 60); d = ImageDraw.Draw(img)
        d.ellipse([rx - 330, ry - 150, rx + 330, ry + 150], fill=(205, 196, 168), outline=(255, 255, 240), width=4); d.ellipse([rx - 300, ry - 130, rx + 290, ry + 120], fill=(226, 219, 194))
        d.ellipse([rx - 250, ry - 110, rx + 60, ry - 40], fill=(250, 248, 235))
        u = back((lt - 0.8) / 0.6); cube(d, rx + 520, ry + 20, 200 * max(0, min(1.1, u)))
        text(img, "RICE GRAIN", 34, rx, ry + 200, DIM, w="Bold")
        if u > 0.3: text(img, "1 mm³ OF BRAIN", 40, rx + 560, ry + 230, CYAN, w="Bold")
        text(img, "HALF A GRAIN OF RICE", 66, W / 2, 180, GOLD, u=ease((lt - 1.4) / 0.4))
    elif mode == "slices":
        n = 26; u = ease((lt - 0.3) / 2.0)
        for k in range(n):
            off = (k - n / 2) * (8 + 34 * u); x, y = 700 + off * 1.2, 540 - off * 0.35
            d.polygon([(x - 160, y + 40), (x - 60, y - 40), (x + 160, y - 40), (x + 60, y + 40)], fill=(40 + k * 3, 50 + k * 2, 110 + k * 3), outline=CYAN)
        v = 5000 * eout((lt - 0.2) / 2.0)
        text(img, f"{int(v):,}+", 150, 1500, 400, GOLD); text(img, "SLICES", 70, 1500, 520, WHITE)
        pill(img, "EACH ~30 NANOMETERS THICK", 34, 1500, 630, fill=CYAN, u=ease((lt - 1.4) / 0.4))
    elif mode == "count":
        cx, cy, R = 560, 540, 360; vis = int(120 * eout((lt - 0.2) / 1.5))
        pts = [(cx + R * x, cy + R * y * 0.85) for x, y in NETP[:max(2, vis)]]
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                if math.dist(pts[i], pts[j]) < 120: d.line([pts[i], pts[j]], fill=(110, 80, 190), width=2)
        for k, (x, y) in enumerate(pts):
            d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=PINK if k % 3 else CYAN)
        for k in range(30):
            i = (k * 7 + int(t * 3)) % len(pts); x, y = pts[i]; halo(img, x, y, 18, GOLD, 200)
        u1 = eout((lt - 0.3) / 1.6); u2 = eout((lt - 2.2) / 2.0)
        text(img, f"{int(57000 * u1):,}", 120, 1460, 330, CYAN); text(img, "CELLS", 50, 1460, 420, WHITE)
        text(img, f"{int(150 * u2)} MILLION", 110, 1460, 600, GOLD, u=1 if lt > 2.2 else 0, maxw=760); text(img, "SYNAPSES", 50, 1460, 690, WHITE, u=1 if lt > 2.2 else 0)
    elif mode == "data":
        u = eout((lt - 0.2) / 2.2)
        for k in range(20):
            for j in range(10):
                if k * 10 + j < 200 * u:
                    x, y = 180 + k * 52, 260 + j * 56; d.rounded_rectangle([x, y, x + 42, y + 44], 6, fill=(50, 40, 100), outline=CYAN, width=2)
        text(img, f"{1.4 * u:.1f} PB", 170, 1520, 400, GOLD); text(img, "OF IMAGES", 60, 1520, 530, WHITE)
        pill(img, "= 1.4 MILLION GIGABYTES", 38, 1520, 640, fill=CYAN, u=ease((lt - 1.6) / 0.4))
    else:   # whole
        paste(img, SIDE, 780, 520); d = ImageDraw.Draw(img)
        fl = 0.6 + 0.4 * math.sin(t * 6); halo(img, 700, 440, 20, GOLD, 255 * fl); d = ImageDraw.Draw(img); cube(d, 700, 440, 16, GOLD, (120, 90, 30))
        d.line([(712, 430), (1240, 300)], fill=GOLD, width=3); text(img, "THIS SPECK = 1.4 PB", 52, 1500, 290, GOLD, maxw=700)
        text(img, "NOW PICTURE", 60, 1500, 560, WHITE); text(img, "THE WHOLE THING", 70, 1500, 650, PINK, maxw=760)
    return img

# ---------------- 9: split brain ----------------
def callosum(img, cx, cy, cut=0.0, glow=1.0):
    d = ImageDraw.Draw(img)
    for k in range(9):
        y = cy - 90 + k * 22
        if cut > 0:
            g = 26 * cut
            d.line([(cx - 60, y), (cx - g, y)], fill=CYAN, width=6); d.line([(cx + g, y), (cx + 60, y)], fill=CYAN, width=6)
        else:
            d.line([(cx - 60, y), (cx + 60, y)], fill=CYAN, width=6)
    if cut <= 0: halo(img, cx, cy, 70, CYAN, 120 * glow)

def b_split(sc, lt, dur, t):
    mode = sc.get("mode"); img = lab(t); cx, cy = 640, 520
    if mode == "bridge":
        top_brain(img, cx, cy, gap=110); callosum(img, cx, cy, 0, 0.7 + 0.3 * math.sin(t * 4))
        for k in range(6):
            p = (t * 0.8 + k / 6) % 1; y = cy - 80 + k * 30; x = cx - 60 + 120 * p if k % 2 else cx + 60 - 120 * p
            ImageDraw.Draw(img).ellipse([x - 7, y - 7, x + 7, y + 7], fill=GOLD)
        text(img, "CORPUS CALLOSUM", 70, 1440, 400, CYAN, maxw=820); text(img, "the bridge between halves", 42, 1440, 500, WHITE, w="SemiBold")
        text(img, "LEFT", 40, cx - 230, cy + 330, DIM, w="Bold"); text(img, "RIGHT", 40, cx + 230, cy + 330, DIM, w="Bold")
    elif mode == "cut":
        u = ease((lt - 0.8) / 0.6)
        top_brain(img, cx, cy, gap=110 + 40 * u); callosum(img, cx, cy, max(0.001, u) if lt > 0.8 else 0)
        if u > 0: d = ImageDraw.Draw(img); d.line([(cx, cy - 140), (cx, cy + 140)], fill=RED, width=5)
        text(img, "BRIDGE CUT", 100, 1440, 380, GOLD); text(img, "a last resort for severe epilepsy", 38, 1440, 480, WHITE, w="SemiBold", maxw=820)
        pill(img, "EVERYDAY LIFE: SEEMS NORMAL", 36, 1440, 600, fill=CYAN, u=ease((lt - 2.0) / 0.4))
    elif mode in ("flash", "hand", "two"):
        bx, by = 1300, 560
        top_brain(img, bx, by, left=HL_C, right=HR_C, gap=170); d = ImageDraw.Draw(img)
        d.line([(bx, by - 150), (bx, by + 150)], fill=RED, width=4)
        text(img, "LEFT · SPEECH", 32, bx - 230, by + 330, CYAN, w="Bold"); text(img, "RIGHT", 32, bx + 230, by + 330, GOLD, w="Bold")
        if mode == "flash":
            sx, sy = 420, 420; d.rounded_rectangle([sx - 300, sy - 170, sx + 300, sy + 170], 20, fill=(14, 12, 34), outline=WHITE, width=5)
            d.ellipse([sx - 10, sy - 10, sx + 10, sy + 10], fill=WHITE)
            if 0.6 < (lt % 3.0) < 1.4: d.text((sx - 160, sy), "KEY", font=F(80, "Black"), fill=GOLD, anchor="mm")
            d.line([(sx + 300, sy), (bx + 200, by - 200)], fill=GOLD, width=4)
            if lt > 2.0:
                d.rounded_rectangle([140, 680, 700, 820], 60, fill=WHITE); d.polygon([(600, 690), (760, 640), (650, 700)], fill=WHITE)
                d.text((420, 750), "“I didn't see a word.”", font=F(42, "Black"), fill=INK, anchor="mm")
        elif mode == "hand":
            for k, lab_ in enumerate(("KEY", "CUP", "BALL")):
                x = 220 + k * 220; y = 820
                d.rounded_rectangle([x - 85, y - 60, x + 85, y + 60], 16, fill=(30, 26, 60), outline=GOLD if k == 0 else DIM, width=4)
                d.text((x, y), lab_, font=F(42, "Black"), fill=GOLD if k == 0 else DIM, anchor="mm")
            u = ease((lt - 0.6) / 1.4); hx = 600 - 380 * u; hy = 560 + 150 * u
            hand(d, hx, hy, 0.8, (205, 170, 150))
            text(img, "LEFT HAND", 46, 420, 300, GOLD); text(img, "picks the key", 40, 420, 370, WHITE, w="SemiBold")
        else:
            text(img, "TWO MINDS?", 110, 480, 400, GOLD, maxw=760)
            text(img, "“its own perceptions,", 40, 480, 520, WHITE, w="SemiBold", maxw=760)
            text(img, "learning and memory”", 40, 480, 575, WHITE, w="SemiBold", maxw=760)
            pill(img, "NOBEL PRIZE · 1981", 36, 480, 690, fill=CYAN, u=ease((lt - 1.0) / 0.4))
    return img

# ---------------- 10 / tease: half a brain ----------------
def b_half(sc, lt, dur, t):
    mode = sc.get("mode"); img = lab(t); cx, cy = 600, 520
    if mode == "tease":
        top_brain(img, cx, cy, left=HL_B, gap=60, ra=0.12 + 0.05 * math.sin(t * 3))
        d = ImageDraw.Draw(img)
        for k in range(14):
            y = cy - 270 + k * 40; d.line([(cx + 40, y), (cx + 60, y + 20)], fill=DIM, width=3)
        for i, s in enumerate(sc["lines"]): text(img, s, 112 if i == 0 else 96, 1400, 400 + i * 140, WHITE if i == 0 else GOLD, maxw=900, u=ease((lt - i * 0.4) / 0.4))
    elif mode == "remove":
        u = ease((lt - 1.2) / 2.0)
        top_brain(img, cx, cy, gap=60 + 200 * u, ra=1 - 0.88 * u)
        text(img, "SURGEONS REMOVE", 64, 1450, 380, WHITE); text(img, "HALF THE BRAIN", 90, 1450, 480, GOLD, maxw=820)
        pill(img, "A LAST RESORT FOR SEVERE EPILEPSY", 32, 1450, 600, fill=CYAN, u=ease((lt - 1.6) / 0.4))
    elif mode == "scan":
        top_brain(img, cx, cy, left=HL_C, gap=60, ra=0.1); d = ImageDraw.Draw(img)
        sy = cy - 300 + (t * 320) % 600; d.line([(cx - 330, sy), (cx + 330, sy)], fill=CYAN, width=4)
        text(img, "6", 230, 1450, 380, GOLD); text(img, "ADULTS SCANNED", 64, 1450, 530, WHITE)
        pill(img, "SURGERY AS CHILDREN · CALTECH 2019", 32, 1450, 640, fill=CYAN, u=ease((lt - 0.8) / 0.4))
    elif mode == "fine":
        top_brain(img, cx, cy, left=HL_C, gap=60, ra=0.1); d = ImageDraw.Draw(img)
        for i, s in enumerate(("INTACT LANGUAGE", "RELATIVELY NORMAL THINKING", "HIGH-FUNCTIONING ADULTS")):
            u = ease((lt - 0.3 - i * 0.9) / 0.35); y = 360 + i * 130
            if u <= 0: continue
            d.rounded_rectangle([1060, y - 32, 1124, y + 32], 12, outline=CYAN, width=5)
            if u > 0.6: d.line([(1072, y), (1090, y + 20), (1136, y - 36)], fill=GREEN, width=10)
            text(img, s, 50, 1160, y, WHITE, anchor="lm", u=u, maxw=700)
    else:   # networks / networks2
        top_brain(img, cx, cy, left=HL_C, gap=60, ra=0.1); d = ImageDraw.Draw(img)
        nodes = [(cx - 185 + 60 * math.cos(k * 1.3), cy + 170 * math.sin(k * 0.9)) for k in range(9)]
        s = 2 + 8 * ease((lt - 0.8) / 2.0) if mode == "networks" else 10 + 2 * math.sin(t * 3)
        if mode == "networks2":
            for x, y in nodes: halo(img, x, y, 40, GOLD, 120)
            d = ImageDraw.Draw(img)
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)): d.line([nodes[i], nodes[j]], fill=GOLD, width=int(s))
        for x, y in nodes: d.ellipse([x - 14, y - 14, x + 14, y + 14], fill=WHITE)
        if mode == "networks":
            text(img, "EVEN STRONGER", 90, 1450, 400, GOLD, maxw=820); text(img, "links between networks", 46, 1450, 500, WHITE, w="SemiBold")
            pill(img, "VS. TYPICAL BRAINS", 36, 1450, 610, fill=CYAN, u=ease((lt - 1.2) / 0.4))
        else:
            text(img, "THE BRAIN", 80, 1450, 400, WHITE); text(img, "REORGANIZES ITSELF", 80, 1450, 500, GOLD, maxw=820)
    return img

BEATS = dict(cold=b_cold, chapter=b_chapter, text=b_text, counter=b_counter, stamp=b_stamp, recap=b_recap, outro=b_outro,
             brain=b_brain, eye=b_eye, clock=b_clock, tickle=b_tickle, hand=b_hand, sleep=b_sleep, taxi=b_taxi, cube=b_cube, split=b_split, half=b_half)
NOBLOOM = ()

# ---------------- narration & score ----------------
voice, words, total = narrate(spec, lead=0.08, default_gap=0.42, tail=1.5)
n = len(voice); tt = np.arange(n) / SR; music = np.zeros(n, np.float32)
pads = [[110.0, 164.81, 220.0, 261.63], [87.31, 130.81, 174.61, 220.0], [98.0, 146.83, 196.0, 246.94], [82.41, 123.47, 164.81, 207.65]]
seg = 6.0
for i in range(int(total / seg) + 1):
    a, b = int(i * seg * SR), min(int((i + 1.4) * seg * SR), n)
    if a >= n: break
    lt = tt[a:b] - i * seg; env = np.clip(lt / 2.5, 0, 1) * np.clip((seg * 1.4 - lt) / 2.5, 0, 1)
    for f in pads[i % 4]: music[a:b] += (np.sin(2 * np.pi * f * lt) + 0.3 * np.sin(2 * np.pi * f * 1.004 * lt)) * env * 0.028
for k in range(int(total * 0.9)):                                                   # 'neuron spark' plinks
    place(music, random.uniform(0, total), tone(random.choice([880, 1046.5, 1318.5, 1760]), 1.2, decay=4.0, harm=(1, 3)), 0.007)
pulse = np.zeros(n, np.float32)
for k in range(int(total / 2.0)): place(pulse, k * 2.0, tone(49, 0.4, decay=9, harm=(1,)), 0.04)
music += pulse
hook_hit(music, 0.35)
for ln in spec["lines"]:
    if ln["scene"]["type"] == "chapter": place(music, ln["_s"], tone(55, 1.2, decay=3, harm=(1, 2)), 0.25); whoosh(music, ln["_s"], 0.18)
for ln in spec["lines"][1:]: whoosh(music, ln["_s"], 0.06)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.35)

cur_ch = 0
for ln in spec["lines"]:
    if ln["scene"]["type"] == "chapter": cur_ch = ln["scene"]["ch"]
    ln["_ch"] = cur_ch
NCH = max(ln["_ch"] for ln in spec["lines"])
def _ts(x): x = int(x); return f"{x // 60}:{x % 60:02d}"
_chap = ["0:00 Intro"] + [f"{_ts(ln['_s'])} {ln['scene']['ch']}. {ln['scene']['title'].title()}" for ln in spec["lines"] if ln["scene"]["type"] == "chapter"]
_rc = [ln["_s"] for ln in spec["lines"] if ln["scene"]["type"] == "recap"]
if _rc: _chap.append(f"{_ts(_rc[0])} Recap")
open(work + "_chapters.txt", "w").write("\n".join(_chap) + "\n")

groups = caption_groups(words, 6)
def caption(img, t):
    gi, g = group_at(groups, words, t)
    if g is None: return
    d = ImageDraw.Draw(img); ws = [words[i][0] for i in g]; size = 46
    while d.textlength(" ".join(ws), font=F(size, "Bold")) > W - 400 and size > 30: size -= 2
    f = F(size, "Bold"); tw = d.textlength(" ".join(ws), font=f); x = (W - tw) / 2; y = 975
    d.rounded_rectangle([x - 28, y - 14, x + tw + 28, y + size + 18], 24, fill=(8, 6, 20))
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2] + 0.05
        d.text((x, y), w, font=f, fill=GOLD if on else WHITE); x += d.textlength(w + " ", font=f)

def frame(t):
    ln = core.active_line(spec, t, lead=0.05) or spec["lines"][0]
    lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]; sc = ln["scene"]
    img = BEATS[sc["type"]](sc, lt, dur, t)
    if sc["type"] not in NOBLOOM: img = bloom(img, 0.4)
    d = ImageDraw.Draw(img)
    if ln["_ch"]: d.text((W - 60, 50), f"{ln['_ch']:02d} / {NCH:02d}", font=F(34, "Bold"), fill=GOLD, anchor="ra")
    d.rounded_rectangle([44, 40, 330, 92], 22, fill=(8, 6, 20)); d.text((62, 48), "SOUNDS FAKE  ?!", font=F(30, "Black"), fill=(230, 230, 250))
    caption(img, t)
    d.rectangle([0, H - 6, int(W * t / total), H], fill=GOLD)
    return img.tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        arg = sys.argv[3]
        if arg.startswith("lines"):
            ts = [ln["_s"] + 1.2 for ln in spec["lines"]]
        else:
            ts = [float(x) for x in arg.split(",")]
        for tt_ in ts:
            Image.frombytes("RGB", (W, H), frame(tt_)).save(f"{work}_f{tt_:.1f}.png")
        print(f"total {total:.1f}s")
    else:
        tmp = out_path[:-4] + ".part.mp4"
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                               "-i", "-", "-i", work + "_audio.wav", "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p",
                               "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", tmp], stdin=subprocess.PIPE)
        for fi in range(int(total * FPS)): ff.stdin.write(frame(fi / FPS))
        ff.stdin.close()
        if ff.wait() == 0: os.replace(tmp, out_path); print(f"done {total:.1f}s")
        else: raise SystemExit("ffmpeg failed")
