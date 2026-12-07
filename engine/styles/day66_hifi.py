"""Day 66 — HIFI-CONSOLE style (rats laugh when tickled).
A 1970s hi-fi / studio console that monitors a rat's ultrasonic giggles:
- the whole frame is a brushed-aluminium faceplate (horizontal brushing, soft top light) between walnut cheeks,
  Phillips screws, an engraved model plate with an amber pilot lamp, and a row of chunky knurled knobs
  (TICKLE · GIGGLE · JOY · VOLUME) under the caption display;
- the picture lives in a recessed, back-lit amber meter window (warm radial glow, printed fine scale, glass glare);
  in the payoff it turns cold and harsh under a spotlight;
- instruments: big VU meter with a damped needle, LED ladder meters (green / amber / red segments), a receiver
  tuning dial 0–60 kHz with a 'human ears' band and a sliding red pointer, a reel-to-reel deck with spinning
  reels, tape path, REC lamp, rolling counter and a scrolling chirp strip; ending = a chunky slide fader FAKE -> TRUE;
- the rat is a flat, outlined sticker character pre-rendered at 2x in poses (calm, happy/laughing, run A/B, scared),
  the tickling hand likewise (two finger-wiggle frames); chirp arcs ripple from the rat's mouth;
- type: Fraunces at opsz 144 / Black / SOFT 100 (soft 70s display face) for headlines with an amber offset shadow,
  DM Mono for engraved panel labels; captions on a black-glass display strip, cream words, amber active word with
  an LED underline; progress = an amber LED segment bar;
- cuts: the panel band pushes sideways like switching input (old slides out left, new slides in, slight blur).
Music: original 96 bpm E-minor soul/funk bed (electric-piano stabs, plucked bass, kick/snare/hats) with little
high 'chirp' trills (the giggle, pitched down) on laugh scenes and a tape-stop on the payoff.
Usage: python3 engine/styles/day66_hifi.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

CHAR = (34, 30, 30); AMB = (255, 172, 44); AMBD = (196, 108, 20); CREAM = (250, 240, 218)
RED = (226, 58, 40); GRN = (92, 214, 108); PINK = (240, 160, 160); FUR = (206, 196, 186)
FR = "Fraunces-VF.ttf"; MONO = "DMMono-Medium.ttf"

def cl(x): return max(0.0, min(1.0, x))

_F = {}
def F(name, s):
    k = (name, int(s))
    if k not in _F:
        f = ImageFont.truetype(f"{FONTS}/{name}", int(s))
        if name == FR: f.set_variation_by_axes([144, 900, 100, 1])
        _F[k] = f
    return _F[k]

_TM = {}
def tmask(s, font, size):
    k = (s, font, int(size))
    if k in _TM: return _TM[k]
    f = F(font, size); tw = f.getlength(s); asc, desc = f.getmetrics()
    im = Image.new("L", (int(tw) + 80, asc + desc + 80), 0); ImageDraw.Draw(im).text((40, 40), s, font=f, fill=255)
    m = np.asarray(im); ys = np.where(m.max(1) > 5)[0]; xs = np.where(m.max(0) > 5)[0]
    m = (m[ys[0]: ys[-1] + 1, xs[0]: xs[-1] + 1].astype(np.float32) / 255); _TM[k] = m; return m

_TL = {}
def tline(s, font, size):
    k = (s, font, int(size))
    if k in _TL: return _TL[k]
    f = F(font, size); tw = f.getlength(s); asc, desc = f.getmetrics()
    im = Image.new("L", (int(tw) + 80, asc + desc + 40), 0); ImageDraw.Draw(im).text((40, 20), s, font=f, fill=255)
    m = np.asarray(im); xs = np.where(m.max(0) > 5)[0]
    m = m[:, xs[0]: xs[-1] + 1].astype(np.float32) / 255; _TL[k] = m; return m

def fit(s, font, size, maxw):
    while tmask(s, font, size).shape[1] > maxw and size > 40: size -= 4
    return size

def put(img, m, cx, cy, col, a=1.0, anchor="c"):
    if a <= 0: return
    h, w = m.shape; x0 = int(round(cx - (w / 2 if anchor == "c" else 0))); y0 = int(round(cy - h / 2))
    H_, W_ = img.shape[:2]
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W_, x0 + w), min(H_, y0 + h)
    if xa >= xb or ya >= yb: return
    mm = m[ya - y0: yb - y0, xa - x0: xb - x0][..., None] * a
    img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1 - mm) + np.array(col, np.float32) * mm

def text(img, s, size, cx, cy, col, a=1.0, font=FR, anchor="c", shadow=None, sc=1.0):
    m = tmask(s, font, size)
    if sc != 1.0: m = cv2.resize(m, (max(1, int(m.shape[1] * sc)), max(1, int(m.shape[0] * sc))), interpolation=cv2.INTER_LINEAR)
    if shadow is not None: put(img, m, cx + 7 * sc, cy + 8 * sc, shadow, a, anchor)
    put(img, m, cx, cy, col, a, anchor)

def slam(img, s, size, cx, cy, lt, t0, col=CHAR, shadow=AMB, maxw=940):
    size = fit(s, FR, size, maxw)
    u = (lt - t0) / 0.28
    if u <= 0: return
    sc = 1.0 + 0.4 * (1 - back(u, 2.2)) if u < 1 else 1.0
    text(img, s, size, cx, cy, col, cl(u * 2.5), shadow=shadow, sc=sc)

def blend(img, m, col, a=1.0):
    mm = np.clip(m, 0, 1)[..., None] * a
    img[:] = img * (1 - mm) + np.array(col, np.float32) * mm

def fbm(h, w, seed, oct_=5, base=4):
    r = np.random.default_rng(seed); acc = np.zeros((h, w), np.float32); amp = 1.0; tot = 0
    for o in range(oct_):
        gh = max(2, int(base * 2 ** o)); gw = max(2, int(base * 2 ** o * w / h))
        acc += amp * cv2.resize(r.normal(0, 1, (gh, gw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp; amp *= 0.55
    return acc / tot

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)
CHEEK = 50
WX0, WX1, WY0, WY1 = 84, 996, 640, 1440
FW, FH = WX1 - WX0, WY1 - WY0
BAND0, BAND1 = 128, 1500          # panel band that pushes on cuts
CAP_Y0, CAP_Y1 = 1532, 1702

def screw(img, x, y, r=13, ang=0.6):
    cv2.circle(img, (x + 2, y + 3), r + 2, (110, 110, 112), -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), r, (176, 178, 182), -1, cv2.LINE_AA)
    cv2.circle(img, (x - 3, y - 3), r - 5, (214, 216, 220), -1, cv2.LINE_AA)
    for a in (ang, ang + math.pi / 2):
        dx, dy = math.cos(a) * (r - 3), math.sin(a) * (r - 3)
        cv2.line(img, (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy)), (70, 70, 74), 3, cv2.LINE_AA)

def knob(img, x, y, r, ang, label):
    cv2.circle(img, (x + 5, y + 9), r + 6, (95, 95, 98), -1, cv2.LINE_AA)
    cv2.circle(img, (x, y), r + 6, (52, 48, 48), -1, cv2.LINE_AA)
    for k in range(36):
        a = k * math.pi * 2 / 36
        cv2.line(img, (int(x + math.cos(a) * (r - 2)), int(y + math.sin(a) * (r - 2))),
                 (int(x + math.cos(a) * (r + 5)), int(y + math.sin(a) * (r + 5))), (78, 74, 74), 2, cv2.LINE_AA)
    cv2.circle(img, (x, y), r - 8, (186, 188, 192), -1, cv2.LINE_AA)
    cv2.circle(img, (x - 6, y - 7), r - 20, (222, 224, 228), -1, cv2.LINE_AA)
    cv2.line(img, (x, y), (int(x + math.cos(ang) * (r - 12)), int(y + math.sin(ang) * (r - 12))), AMBD, 5, cv2.LINE_AA)
    for k in range(11):
        a = math.radians(135 + k * 27)
        cv2.line(img, (int(x + math.cos(a) * (r + 14)), int(y + math.sin(a) * (r + 14))),
                 (int(x + math.cos(a) * (r + 22)), int(y + math.sin(a) * (r + 22))), (60, 58, 58), 2, cv2.LINE_AA)
    text(img, label, 24, x, y + r + 44, (58, 56, 56), font=MONO)

def make_bg():
    rng = np.random.default_rng(3)
    img = np.ones((H, W, 3), np.float32) * 196
    br = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), sigmaX=60, sigmaY=0.6)
    br = br / br.std()
    img += (br * 7)[..., None]
    img += (fbm(H, W, 5, 3, 2) * 10)[..., None]
    img *= (1.06 - 0.12 * (YY / H))[..., None]                       # soft top light
    img *= np.array((1.0, 1.0, 1.02), np.float32)
    # walnut cheeks
    g = fbm(H, CHEEK, 9, 4, 6)
    for side, xs in ((0, slice(0, CHEEK)), (1, slice(W - CHEEK, W))):
        gx = np.sin(YY[:, xs] * 0.045 + fbm(H, CHEEK, 11 + side, 3, 3) * 6 + XX[:, xs] * 0.02)
        wood = np.array((92, 54, 30), np.float32) * (0.8 + 0.14 * gx[..., None] + 0.12 * g[..., None])
        edge = XX[:, xs] - (0 if side == 0 else W - CHEEK)
        shade = 1 - 0.35 * (np.abs(edge - CHEEK / 2) / (CHEEK / 2)) ** 3
        img[:, xs] = wood * shade[..., None]
    # inner shadow of the faceplate against the cheeks
    for x0, d in ((CHEEK, 1), (W - CHEEK, -1)):
        for k in range(14):
            x = x0 + d * k - (1 if d < 0 else 0)
            img[:, x] *= 0.72 + 0.28 * k / 14
    img = np.clip(img, 0, 255)
    # engraved model plate
    cv2.rectangle(img, (CHEEK + 40, 40), (W - CHEEK - 40, 104), (60, 58, 60), 2, cv2.LINE_AA)
    text(img, "MODEL SF-66  ·  ULTRASONIC TICKLE MONITOR", 26, W / 2 + 10, 73, (70, 66, 66), font=MONO)
    for (x, y) in ((CHEEK + 26, 24), (W - CHEEK - 26, 24), (CHEEK + 26, H - 24), (W - CHEEK - 26, H - 24)):
        screw(img, x, y)
    # lower console: knobs
    for i, lab in enumerate(("TICKLE", "GIGGLE", "JOY", "VOLUME")):
        knob(img, 190 + i * 233, 1770, 52, math.radians(150 + 70 * i + 40), lab)
    return img

BG = make_bg()

# ---------- window face ----------
FY, FX = np.mgrid[0:FH, 0:FW].astype(np.float32)
def make_face(cold=False):
    r = np.sqrt(((FX - FW / 2) / FW) ** 2 + ((FY - FH * 0.42) / FH) ** 2)
    if not cold:
        c0, c1 = np.array((255, 222, 150), np.float32), np.array((214, 130, 48), np.float32)
    else:
        c0, c1 = np.array((248, 250, 252), np.float32), np.array((150, 166, 186), np.float32)
    k = np.clip(r / 0.75, 0, 1) ** 1.3
    f = c0 * (1 - k[..., None]) + c1 * k[..., None]
    f += (fbm(FH, FW, 41, 4, 5) * 6)[..., None]
    # faint printed fine grid
    gm = np.zeros((FH, FW), np.float32)
    for x in range(20, FW, 40): gm[:, x] = 1
    for y in range(20, FH, 40): gm[y, :] = 1
    f -= (gm * (10 if not cold else 8))[..., None]
    return f
FACE_W, FACE_C = make_face(False), make_face(True)
RR = 34
WMASK = np.zeros((FH, FW), np.float32)
cv2.rectangle(WMASK, (RR, 0), (FW - RR, FH), 1, -1); cv2.rectangle(WMASK, (0, RR), (FW, FH - RR), 1, -1)
for (x, y) in ((RR, RR), (FW - RR, RR), (RR, FH - RR), (FW - RR, FH - RR)): cv2.circle(WMASK, (x, y), RR, 1, -1, cv2.LINE_AA)
GLARE = np.clip(1 - np.abs((FX * 0.55 + FY) - FH * 0.28) / 90, 0, 1) ** 2 * 0.10 + \
        np.clip(1 - np.abs((FX * 0.55 + FY) - FH * 0.42) / 25, 0, 1) ** 2 * 0.06
INSH = np.clip(1 - cv2.GaussianBlur(cv2.erode(WMASK, np.ones((3, 3)), iterations=6), (0, 0), 14) * 1.0, 0, 1)

def window_frame(img):
    """bezel around the window (drawn on the panel)."""
    sh = np.zeros((H, W), np.float32)
    cv2.rectangle(sh, (WX0 - 18, WY0 - 12), (WX1 + 22, WY1 + 30), 1, -1)
    # (cheap) shadow only in a band
    y0, y1 = WY0 - 60, WY1 + 80
    s = cv2.GaussianBlur(sh[y0:y1], (0, 0), 14) * 0.35
    img[y0:y1] *= (1 - s)[..., None]
    cv2.rectangle(img, (WX0 - 22, WY0 - 22), (WX1 + 22, WY1 + 22), (40, 36, 36), -1, cv2.LINE_AA)
    cv2.rectangle(img, (WX0 - 22, WY0 - 22), (WX1 + 22, WY0 - 18), (110, 106, 106), -1)
    cv2.rectangle(img, (WX0 - 22, WY1 + 18), (WX1 + 22, WY1 + 22), (16, 14, 14), -1)

def face_in(img, F_):
    F_ = F_ * (1 - 0.35 * INSH[..., None]) + GLARE[..., None] * 255
    sub = img[WY0:WY1, WX0:WX1]
    sub[:] = sub * (1 - WMASK[..., None]) + F_ * WMASK[..., None]

# ---------- sprites ----------
def rat_sprite(pose):
    S = 2; Wd, Hd = 760, 560
    im = Image.new("RGBA", (Wd * S, Hd * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    O = (34, 30, 30, 255); OW = 7 * S
    def E(cx, cy, rx, ry, col, out=True):
        bb = [(cx - rx) * S, (cy - ry) * S, (cx + rx) * S, (cy + ry) * S]
        if out: d.ellipse([bb[0] - OW, bb[1] - OW, bb[2] + OW, bb[3] + OW], fill=O)
        d.ellipse(bb, fill=col)
    fur = FUR + (255,); furd = (180, 168, 158, 255); belly = (232, 224, 212, 255); pk = PINK + (255,)
    sq = 0.92 if pose == "scared" else 1.0
    by = 330
    # tail (outline pass then fill pass)
    tail = []
    for i in range(40):
        u = i / 39
        x = 150 - 120 * u + 30 * math.sin(u * 3.2); y = by + 40 - 150 * u * u + (60 * u if pose == "scared" else 0)
        tail.append((x, y, 16 * (1 - u) + 5))
    for x, y, r in tail: d.ellipse([(x - r) * S - OW, (y - r) * S - OW, (x + r) * S + OW, (y + r) * S + OW], fill=O)
    for x, y, r in tail: d.ellipse([(x - r) * S, (y - r) * S, (x + r) * S, (y + r) * S], fill=pk)
    # feet
    if pose in ("runA", "runB"):
        ph = 1 if pose == "runA" else -1
        feet = [(220 - 40 * ph, 448), (400 + 40 * ph, 448)]
    elif pose == "happy":
        feet = [(225, 446), (395, 446)]
    else:
        feet = [(230, 448), (390, 448)]
    for fx, fy in feet: E(fx, fy, 36, 15, pk)
    # back ear
    E(490, 168 if pose != "scared" else 200, 50, 50, furd)
    # body
    E(300, by + 20 * (1 - sq), 172, 122 * sq, fur)
    E(330, by + 52, 118, 58 * sq, belly, out=False)
    # head + snout
    hy = 268 if pose != "scared" else 300
    E(470, hy, 118, 100, fur)
    E(565, hy + 25, 82, 58, fur)
    # front paws
    if pose == "happy":
        E(505, by + 108, 26, 15, pk)
    elif pose == "scared":
        E(520, hy + 118, 26, 16, pk)
    else:
        E(520, by + 112, 26, 15, pk)
    # front ear
    ey = 165 if pose != "scared" else 205
    E(425, ey, 64, 64, fur); E(425, ey + 4, 40, 40, pk, out=False)
    # nose
    E(640, hy + 18, 16, 14, (226, 104, 120, 255), out=False)
    # eye
    ex, eyy = 532, hy - 14
    if pose == "happy":
        d.arc([(ex - 22) * S, (eyy - 8) * S, (ex + 22) * S, (eyy + 30) * S], 200, 340, fill=O, width=8 * S)
    elif pose == "scared":
        E(ex, eyy, 24, 26, (255, 255, 255, 255), out=False)
        d.ellipse([(ex - 24) * S, (eyy - 26) * S, (ex + 24) * S, (eyy + 26) * S], outline=O, width=4 * S)
        E(ex + 4, eyy + 2, 8, 9, O, out=False)
    else:
        E(ex, eyy, 15, 17, O, out=False); E(ex + 5, eyy - 6, 5, 5, (255, 255, 255, 255), out=False)
    # mouth
    mx, my = 590, hy + 50
    if pose == "happy":
        d.chord([(mx - 34) * S, (my - 24) * S, (mx + 34) * S, (my + 30) * S], 0, 180, fill=(120, 30, 40, 255), outline=O, width=4 * S)
        d.chord([(mx - 18) * S, (my + 6) * S, (mx + 18) * S, (my + 28) * S], 180, 360, fill=(240, 110, 120, 255))
    elif pose == "scared":
        d.arc([(mx - 18) * S, (my - 2) * S, (mx + 18) * S, (my + 20) * S], 200, 340, fill=O, width=4 * S)
    else:
        d.arc([(mx - 22) * S, (my - 22) * S, (mx + 22) * S, (my + 8) * S], 30, 150, fill=O, width=4 * S)
    # blush
    if pose != "scared":
        bl = Image.new("RGBA", im.size, (0, 0, 0, 0)); ImageDraw.Draw(bl).ellipse([(500) * S, (hy + 20) * S, (540) * S, (hy + 46) * S], fill=(240, 120, 130, 120))
        im = Image.alpha_composite(im, bl); d = ImageDraw.Draw(im)
    # whiskers
    for k in (-1, 0, 1):
        d.line([(612 * S, (hy + 30) * S), ((700) * S, (hy + 18 + 22 * k) * S)], fill=O, width=3 * S)
    if pose == "scared":    # sweat drops
        for (x, y) in ((380, 150), (610, 170)):
            d.polygon([(x * S, (y - 26) * S), ((x - 12) * S, y * S), ((x + 12) * S, y * S)], fill=(120, 180, 240, 255))
            d.ellipse([(x - 12) * S, (y - 12) * S, (x + 12) * S, (y + 12) * S], fill=(120, 180, 240, 255))
    im = im.resize((Wd, Hd), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32)
    return a[..., :3], a[..., 3] / 255

def hand_sprite(var):
    S = 2; Wd, Hd = 620, 360
    im = Image.new("RGBA", (Wd * S, Hd * S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    O = (34, 30, 30, 255); OW = 7 * S; sk = (244, 200, 166, 255)
    def cap(x0, y0, x1, y1, r, col, out=True):
        n = 18
        for p in range(2):
            if p == 0 and not out: continue
            rr = r + (OW / S if p == 0 else 0)
            for i in range(n + 1):
                u = i / n; x = x0 + (x1 - x0) * u; y = y0 + (y1 - y0) * u
                d.ellipse([(x - rr) * S, (y - rr) * S, (x + rr) * S, (y + rr) * S], fill=O if p == 0 else col)
    # sleeve cuff (lab coat)
    d.rounded_rectangle([430 * S - OW, 90 * S - OW, 640 * S + OW, 290 * S + OW], 30 * S, fill=O)
    d.rounded_rectangle([430 * S, 90 * S, 640 * S, 290 * S], 30 * S, fill=(246, 246, 244, 255))
    d.line([(470 * S, 100 * S), (470 * S, 280 * S)], fill=(200, 200, 204, 255), width=4 * S)
    # fingers (outline first)
    offs = [(0, 0), (0, 0), (0, 0), (0, 0)]
    if var == 1: offs = [(-10, 14), (8, -12), (-8, 12), (6, -10)]
    fy = [128, 168, 208, 244]; fl = [190, 210, 200, 170]
    fingers = [(420, fy[i], 420 - fl[i] + offs[i][0], fy[i] + 24 + offs[i][1], 24) for i in range(4)]
    for f in fingers: cap(*f, sk, True)
    d.rounded_rectangle([300 * S - OW, 110 * S - OW, 450 * S + OW, 270 * S + OW], 50 * S, fill=O)
    cap(330, 120, 280, 70 + (8 if var else 0), 24, sk, True)         # thumb up
    for f in fingers: cap(*f, sk, False)
    d.rounded_rectangle([300 * S, 110 * S, 450 * S, 270 * S], 50 * S, fill=sk)
    cap(330, 120, 280, 70 + (8 if var else 0), 24, sk, False)
    im = im.resize((Wd, Hd), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32)
    return a[..., :3], a[..., 3] / 255

RATS = {p: rat_sprite(p) for p in ("calm", "happy", "runA", "runB", "scared")}
HANDS = [hand_sprite(0), hand_sprite(1)]

def blit(img, spr, cx, cy, sc=1.0, ang=0.0, alpha=1.0, flip=False, shadow=True):
    rgb, a = spr
    if flip: rgb, a = rgb[:, ::-1], a[:, ::-1]
    h, w = a.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
    ow, oh = int(w * sc * 1.25) + 4, int(h * sc * 1.25) + 4
    M[0, 2] += ow / 2 - w / 2; M[1, 2] += oh / 2 - h / 2
    r2 = cv2.warpAffine(np.ascontiguousarray(rgb), M, (ow, oh), flags=cv2.INTER_LINEAR)
    a2 = cv2.warpAffine(np.ascontiguousarray(a), M, (ow, oh), flags=cv2.INTER_LINEAR) * alpha
    x0, y0 = int(cx - ow / 2), int(cy - oh / 2)
    H_, W_ = img.shape[:2]
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W_, x0 + ow), min(H_, y0 + oh)
    if xa >= xb or ya >= yb: return
    sa = a2[ya - y0: yb - y0, xa - x0: xb - x0][..., None]; sr = r2[ya - y0: yb - y0, xa - x0: xb - x0]
    if shadow:
        s = cv2.GaussianBlur(a2, (0, 0), 10) * 0.28
        s = np.roll(np.roll(s, 12, 0), 10, 1)[ya - y0: yb - y0, xa - x0: xb - x0][..., None]
        img[ya:yb, xa:xb] *= (1 - s)
    img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1 - sa) + sr * sa

def floor_shadow(Fc, x, y, rx, ry, a=0.25):
    m = np.zeros(Fc.shape[:2], np.float32)
    cv2.ellipse(m, (int(x), int(y)), (int(rx), int(ry)), 0, 0, 360, 1, -1, cv2.LINE_AA)
    y0, y1 = max(0, int(y - ry - 30)), min(Fc.shape[0], int(y + ry + 30))
    m[y0:y1] = cv2.GaussianBlur(m[y0:y1], (0, 0), 10)
    Fc[y0:y1] *= (1 - a * m[y0:y1])[..., None]

# ---------- instruments ----------
def ladder(Fc, x, yb, level, n=12, seg=(54, 20), gap=8, horiz=False):
    """LED ladder: dark housing, n segments (green/amber/red), lit up to level 0..1."""
    w, h = seg
    L = n * (h + gap) + gap
    if not horiz:
        cv2.rectangle(Fc, (x - w // 2 - 12, yb - L - 6), (x + w // 2 + 12, yb + 6), (28, 24, 24), -1, cv2.LINE_AA)
    lit = int(round(level * n))
    for i in range(n):
        col = GRN if i < n * 0.6 else (AMB if i < n - 2 else RED)
        on = i < lit
        c = col if on else tuple(int(v * 0.22 + 20) for v in col)
        y1 = yb - gap - i * (h + gap); y0 = y1 - h
        cv2.rectangle(Fc, (x - w // 2, y0), (x + w // 2, y1), c, -1, cv2.LINE_AA)
        if on:
            cv2.rectangle(Fc, (x - w // 2 + 4, y0 + 3), (x + w // 2 - 4, y0 + 7), tuple(min(255, v + 60) for v in col), -1)

def vu(Fc, cx, cy, R, val, label="VU", face=True):
    """VU meter: cream face, arc scale, red zone, needle (val 0..1)."""
    if face:
        cv2.rectangle(Fc, (cx - R - 40, cy - R - 60), (cx + R + 40, cy + 70), (30, 26, 26), -1, cv2.LINE_AA)
        cv2.rectangle(Fc, (cx - R - 28, cy - R - 48), (cx + R + 28, cy + 58), (252, 236, 196), -1, cv2.LINE_AA)
    a0, a1 = math.radians(-140), math.radians(-40)
    for k in range(21):
        u = k / 20; a = a0 + (a1 - a0) * u
        r1 = R * (0.84 if k % 5 else 0.78)
        col = RED if u > 0.72 else CHAR
        cv2.line(Fc, (int(cx + math.cos(a) * r1), int(cy + math.sin(a) * r1)), (int(cx + math.cos(a) * R * 0.92), int(cy + math.sin(a) * R * 0.92)), col, 4 if k % 5 == 0 else 2, cv2.LINE_AA)
    cv2.ellipse(Fc, (cx, cy), (int(R * 0.92), int(R * 0.92)), 0, -140, -68, CHAR, 3, cv2.LINE_AA)
    cv2.ellipse(Fc, (cx, cy), (int(R * 0.92), int(R * 0.92)), 0, -68, -40, RED, 9, cv2.LINE_AA)
    for u, s in ((0.0, "-20"), (0.35, "-7"), (0.55, "-3"), (0.72, "0"), (1.0, "+3")):
        a = a0 + (a1 - a0) * u
        text(Fc, s, max(18, int(R * 0.12)), cx + math.cos(a) * R * 1.06, cy + math.sin(a) * R * 1.06, RED if u >= 0.72 else CHAR, font=MONO)
    text(Fc, label, int(R * 0.15), cx + R * 0.06, cy - R * 0.6, CHAR, font=FR)
    a = a0 + (a1 - a0) * cl(val)
    tip = (cx + math.cos(a) * R * 0.95, cy + math.sin(a) * R * 0.95)
    cv2.line(Fc, (cx + 6, cy + 8), (int(tip[0] + 6), int(tip[1] + 8)), (150, 130, 100), 5, cv2.LINE_AA)
    cv2.line(Fc, (cx, cy), (int(tip[0]), int(tip[1])), (20, 18, 18), 5, cv2.LINE_AA)
    cv2.ellipse(Fc, (cx, cy + 10), (int(R * 0.22), int(R * 0.16)), 0, 180, 360, (30, 26, 26), -1, cv2.LINE_AA)

def lamp(Fc, x, y, r, col, on):
    if on > 0:
        g = np.zeros(Fc.shape[:2], np.float32)
        y0, y1 = max(0, y - 5 * r), min(Fc.shape[0], y + 5 * r); x0, x1 = max(0, x - 5 * r), min(Fc.shape[1], x + 5 * r)
        cv2.circle(g, (x, y), r * 2, 1, -1, cv2.LINE_AA)
        g[y0:y1, x0:x1] = cv2.GaussianBlur(g[y0:y1, x0:x1], (0, 0), r * 1.2)
        Fc[y0:y1, x0:x1] = Fc[y0:y1, x0:x1] + (g[y0:y1, x0:x1, None] * np.array(col, np.float32) * 0.6 * on)
        np.clip(Fc, 0, 255, out=Fc)
    cv2.circle(Fc, (x, y), r + 5, (40, 36, 36), -1, cv2.LINE_AA)
    c = tuple(int(v * (0.3 + 0.7 * on)) for v in col)
    cv2.circle(Fc, (x, y), r, c, -1, cv2.LINE_AA)
    cv2.circle(Fc, (x - r // 3, y - r // 3), max(2, r // 3), tuple(min(255, int(v * 0.5 + 128 * on + 40)) for v in col), -1, cv2.LINE_AA)

def chirps(Fc, x, y, t, n=3, col=CHAR, spread=50, a=1.0, period=0.6):
    m = np.zeros(Fc.shape[:2], np.float32)
    for k in range(n):
        u = ((t / period) + k / n) % 1.0
        r = int(30 + 170 * u)
        cv2.ellipse(m, (int(x), int(y)), (r, r), 0, -spread, spread, 1.0 - u, 8, cv2.LINE_AA)
    blend(Fc, m, col, a)

def wave(Fc, x0, x1, yc, amp, t, col, th=5, freq=0.09, chirp=True):
    xs = np.arange(x0, x1, 3)
    env = np.ones_like(xs, dtype=np.float32)
    if chirp:
        ph = (xs * 0.012 - t * 3.0)
        env = np.clip(np.sin(ph) * 1.6, 0, 1) ** 1.5
    ys = yc + amp * env * np.sin(xs * freq - t * 18)
    pts = np.stack([xs, ys], 1).astype(np.int32)
    cv2.polylines(Fc, [pts], False, col, th, cv2.LINE_AA)

# ---------- scenes (draw on full img; F = window face) ----------
def lvl(t, base, var, seed=0):
    return cl(base + var * (0.5 * math.sin(t * 13 + seed) + 0.3 * math.sin(t * 29 + seed * 2) + 0.2 * math.sin(t * 7.3 + seed)))

def tickle_rat(Fc, lt, t, cx=440, cy=470, sc=1.0):
    wig = int(t * 10) % 2
    bob = 8 * abs(math.sin(t * 14))
    floor_shadow(Fc, cx - 10, cy + 150 * sc, 230 * sc, 26 * sc)
    blit(Fc, RATS["happy"], cx, cy - bob, sc, ang=4 * math.sin(t * 14))
    hx = cx + 250 * sc + 14 * math.sin(t * 20); hy = cy + 70 * sc + 10 * math.cos(t * 17)
    blit(Fc, HANDS[wig], hx + 160, hy, sc * 0.95, ang=8)
    chirps(Fc, cx + 230 * sc, cy - 110 * sc, t, 3, CHAR, 40, 0.85)

def hook(img, ln, lt, dur, t):
    slam(img, "RATS LAUGH", 168, W / 2, 240, lt, -1)
    slam(img, "WHEN YOU", 124, W / 2, 400, lt, -1, col=CHAR)
    slam(img, "TICKLE THEM.", 124, W / 2, 540, lt, -1, col=RED, shadow=CHAR)
    Fc = FACE_W.copy()
    ladder(Fc, 66, 770, lvl(t, 0.75, 0.35, 1), n=10)
    cv2.rectangle(Fc, (40, 36), (FW - 40, 210), (24, 20, 20), -1, cv2.LINE_AA)
    for y in (80, 123, 166): cv2.line(Fc, (50, y), (FW - 50, y), (60, 50, 40), 1)
    wave(Fc, 60, FW - 60, 136, 44, t, AMB, 4, 0.16)
    text(Fc, "GIGGLE  50 kHz", 26, 170, 58, AMB, font=MONO)
    lamp(Fc, FW - 90, 60, 11, RED, 0.6 + 0.4 * (int(t * 4) % 2))
    tickle_rat(Fc, lt, t, 470, 500, 0.88)
    return Fc

def tease(img, ln, lt, dur, t):
    slam(img, "BUT YOU'LL", 130, W / 2, 250, lt, 0.0)
    slam(img, "NEVER HEAR IT.", 130, W / 2, 400, lt, 0.25, col=RED, shadow=CHAR)
    text(img, "…and the last part is stranger", 40, W / 2, 545, (60, 56, 56), cl((lt - 1.4) / 0.3), font=MONO)
    Fc = FACE_W.copy()
    v = 0.02 + 0.015 * math.sin(t * 9)
    vu(Fc, FW // 2, 430, 300, v, "HUMAN EARS")
    on = 1.0 if int(lt * 3) % 2 == 0 else 0.25
    lamp(Fc, FW // 2 - 120, 610, 20, RED, on)
    text(Fc, "NO SIGNAL", 46, FW // 2 + 60, 612, RED if on > 0.5 else (120, 60, 40), font=MONO)
    blit(Fc, RATS["happy"], 160, 690, 0.36, ang=5 * math.sin(t * 14))
    chirps(Fc, 240, 660, t, 3, CHAR, 35, 0.6, 0.5)
    return Fc

def kx(k): return 90 + (FW - 180) * k / 60.0

def freq(img, ln, lt, dur, t):
    slam(img, "50 kHz", 220, W / 2, 330, lt, 0.0, col=CHAR, shadow=AMB)
    text(img, "WAY TOO HIGH FOR YOU", 46, W / 2, 545, (60, 56, 56), cl((lt - 1.2) / 0.3), font=MONO)
    Fc = FACE_W.copy()
    # receiver dial glass
    y0, y1 = 150, 470
    cv2.rectangle(Fc, (40, y0), (FW - 40, y1), (24, 20, 20), -1, cv2.LINE_AA)
    band = np.zeros(Fc.shape[:2], np.float32); cv2.rectangle(band, (int(kx(0)), y0 + 20), (int(kx(20)), y1 - 20), 1, -1)
    blend(Fc, band, (80, 120, 150), 0.55 * cl(lt / 0.4))
    for k in range(0, 61, 2):
        x = int(kx(k)); big = k % 10 == 0
        cv2.line(Fc, (x, y1 - 30), (x, y1 - 30 - (50 if big else 24)), AMB, 4 if big else 2, cv2.LINE_AA)
        if big: text(Fc, str(k), 40, x, y1 - 120, AMB, font=MONO)
    text(Fc, "kHz", 30, FW - 90, y0 + 40, AMB, font=MONO)
    text(Fc, "HUMAN EARS", 30, (kx(0) + kx(20)) / 2, y0 + 50, (200, 228, 250), cl(lt / 0.4), font=MONO)
    text(Fc, "ULTRASONIC", 30, (kx(26) + kx(56)) / 2, y0 + 50, AMB, cl((lt - 0.8) / 0.3), font=MONO)
    p = 6 + 44 * back(cl((lt - 0.2) / 1.1), 1.2)
    x = int(kx(p))
    g = np.zeros(Fc.shape[:2], np.float32); cv2.line(g, (x, y0 + 8), (x, y1 - 8), 1, 14)
    g[y0:y1] = cv2.GaussianBlur(g[y0:y1], (0, 0), 8)
    Fc[:] = np.clip(Fc + g[..., None] * np.array((255, 90, 60), np.float32) * 0.8, 0, 255)
    cv2.line(Fc, (x, y0 + 8), (x, y1 - 8), RED, 6, cv2.LINE_AA)
    # rat on the pointer + giggle trace
    blit(Fc, RATS["happy"], x - 60, 640, 0.5, ang=4 * math.sin(t * 14))
    chirps(Fc, x + 70, 600, t, 3, CHAR, 35, 0.7, 0.5)
    # tuning knob
    knob(Fc, 130, 640, 56, t * 1.2 + p * 0.2, "TUNE")
    return Fc

def reel(Fc, x, y, R, ang, pack):
    cv2.circle(Fc, (x + 8, y + 10), R + 4, (120, 80, 40), -1, cv2.LINE_AA)
    cv2.circle(Fc, (x, y), int(R * pack), (70, 44, 30), -1, cv2.LINE_AA)
    for k in range(int(R * pack), int(R * 0.35), -6):
        cv2.circle(Fc, (x, y), k, (86, 56, 36), 1, cv2.LINE_AA)
    cv2.circle(Fc, (x, y), R, (176, 178, 182), 5, cv2.LINE_AA)
    for k in range(3):
        a = ang + k * 2 * math.pi / 3
        pts = []
        for s in np.linspace(-0.45, 0.45, 10): pts.append((x + math.cos(a + s) * R * 0.92, y + math.sin(a + s) * R * 0.92))
        for s in np.linspace(0.3, -0.3, 6): pts.append((x + math.cos(a + s) * R * 0.38, y + math.sin(a + s) * R * 0.38))
        spoke = np.array(pts, np.int32)
        # aluminium flange with three windows
    m = np.zeros(Fc.shape[:2], np.float32)
    cv2.circle(m, (x, y), R, 1, -1, cv2.LINE_AA)
    for k in range(3):
        a = ang + k * 2 * math.pi / 3
        pts = [(x + math.cos(a + s) * R * 0.86, y + math.sin(a + s) * R * 0.86) for s in np.linspace(-0.5, 0.5, 12)]
        pts += [(x + math.cos(a + s) * R * 0.36, y + math.sin(a + s) * R * 0.36) for s in np.linspace(0.42, -0.42, 8)]
        cv2.fillPoly(m, [np.array(pts, np.int32)], 0, cv2.LINE_AA)
    cv2.circle(m, (x, y), int(R * 0.12), 0, -1, cv2.LINE_AA)
    blend(Fc, m, (196, 198, 202), 0.9)
    cv2.circle(Fc, (x, y), int(R * 0.12), (40, 36, 36), -1, cv2.LINE_AA)
    for k in range(3):
        a = ang + k * 2 * math.pi / 3 + math.pi / 3
        cv2.line(Fc, (int(x + math.cos(a) * R * 0.14), int(y + math.sin(a) * R * 0.14)), (int(x + math.cos(a) * R * 0.3), int(y + math.sin(a) * R * 0.3)), (150, 152, 156), 6, cv2.LINE_AA)

def record(img, ln, lt, dur, t):
    slam(img, "BERLIN LAB", 150, W / 2, 260, lt, 0.0)
    slam(img, "RECORDING…", 120, W / 2, 420, lt, 0.3, col=RED, shadow=CHAR)
    text(img, "SCIENCE  ·  2016", 40, W / 2, 550, (60, 56, 56), cl((lt - 0.8) / 0.3), font=MONO)
    Fc = FACE_W.copy()
    cv2.rectangle(Fc, (40, 40), (FW - 40, 520), (52, 48, 48), -1, cv2.LINE_AA)
    cv2.rectangle(Fc, (52, 52), (FW - 52, 508), (172, 174, 178), -1, cv2.LINE_AA)
    rot = t * 4.0
    reel(Fc, 250, 250, 170, -rot, 0.78); reel(Fc, FW - 250, 250, 170, -rot * 1.2, 0.6)
    # tape path to the head block
    hx0, hx1, hy = FW // 2 - 90, FW // 2 + 90, 460
    cv2.line(Fc, (250 - 120, 250 + 70), (hx0, hy), (60, 38, 26), 5, cv2.LINE_AA)
    cv2.line(Fc, (FW - 250 + 110, 250 + 60), (hx1, hy), (60, 38, 26), 5, cv2.LINE_AA)
    cv2.line(Fc, (hx0, hy), (hx1, hy), (60, 38, 26), 5, cv2.LINE_AA)
    cv2.rectangle(Fc, (hx0 + 30, hy - 10), (hx1 - 30, hy + 36), (90, 90, 96), -1, cv2.LINE_AA)
    cv2.rectangle(Fc, (hx0 + 50, hy - 4), (hx1 - 50, hy + 20), (210, 212, 216), -1, cv2.LINE_AA)
    lamp(Fc, 120, 96, 18, RED, 1.0 if int(lt * 2.5) % 2 == 0 else 0.3)
    text(Fc, "REC", 38, 190, 98, RED, font=MONO, anchor="l")
    cnt = "%04d" % (int(lt * 37) + 66)
    cv2.rectangle(Fc, (FW - 230, 76), (FW - 90, 122), (24, 20, 20), -1)
    text(Fc, cnt, 38, FW - 160, 99, AMB, font=MONO)
    # scrolling chirp strip
    cv2.rectangle(Fc, (40, 560), (FW - 40, 760), (24, 20, 20), -1, cv2.LINE_AA)
    for y in (600, 660, 720): cv2.line(Fc, (50, y), (FW - 50, y), (60, 50, 40), 1)
    wave(Fc, 60, FW - 60, 676, 56, t, AMB, 4, 0.16)
    text(Fc, "GIGGLE  50 kHz", 26, 160, 584, AMB, font=MONO)
    return Fc

def chase(img, ln, lt, dur, t):
    slam(img, "THEY CHASED", 140, W / 2, 260, lt, 0.0)
    slam(img, "THE HAND", 140, W / 2, 410, lt, 0.2)
    slam(img, "FOR MORE!", 96, W / 2, 545, lt, 1.0, col=RED, shadow=CHAR)
    Fc = FACE_W.copy()
    fl = 640
    cv2.rectangle(Fc, (0, fl), (FW, FH), (196, 120, 50), -1)
    for k in range(-2, 20):
        x = int(k * 80 - (t * 260) % 80)
        cv2.line(Fc, (x, fl), (x - 60, FH), (176, 104, 40), 3, cv2.LINE_AA)
    cv2.line(Fc, (0, fl), (FW, fl), CHAR, 5, cv2.LINE_AA)
    # cage bars (back wall)
    for x in range(30, FW, 70): cv2.line(Fc, (x, 0), (x, fl), (200, 140, 70), 4, cv2.LINE_AA)
    cv2.line(Fc, (0, 40), (FW, 40), (200, 140, 70), 6, cv2.LINE_AA)
    ph = lt / max(1.0, dur)
    hx = FW / 2 + 170 * math.sin(lt * 1.9)
    dx = math.cos(lt * 1.9)
    hy = 380 + 40 * math.sin(lt * 5)
    rx = hx - 250 * (1 if dx > 0 else -1)
    run = RATS["runA" if int(t * 12) % 2 else "runB"]
    floor_shadow(Fc, rx, fl + 8, 150, 20)
    blit(Fc, run, rx, fl - 120 - 14 * abs(math.sin(t * 18)), 0.62, flip=dx < 0)
    blit(Fc, HANDS[int(t * 10) % 2], hx + (60 if dx > 0 else -60), hy, 0.7, ang=-10 if dx > 0 else 10, flip=dx < 0)
    # speed lines
    for k in range(3):
        y = int(fl - 160 + k * 40); x = int(rx - (190 if dx > 0 else -190))
        cv2.line(Fc, (x, y), (x - (70 if dx > 0 else -70), y), CHAR, 5, cv2.LINE_AA)
    # speech bubble
    a = cl((lt - 0.9) / 0.2)
    if a > 0:
        bx, by = int(min(FW - 150, max(150, rx + (60 if dx > 0 else -60)))), fl - 340
        cv2.ellipse(Fc, (bx, by), (130, 60), 0, 0, 360, CHAR, -1, cv2.LINE_AA)
        cv2.ellipse(Fc, (bx, by), (122, 52), 0, 0, 360, (252, 246, 232), -1, cv2.LINE_AA)
        text(Fc, "MORE!", 52, bx, by + 2, RED, a)
    return Fc

def jump(img, ln, lt, dur, t):
    slam(img, "JOY JUMPS!", 170, W / 2, 300, lt, 0.0, col=RED, shadow=CHAR)
    text(img, "FREUDENSPRÜNGE", 46, W / 2, 500, (60, 56, 56), cl((lt - 0.6) / 0.3), font=MONO)
    Fc = FACE_W.copy()
    fl = 700
    P = 0.95
    k = int(lt / P); u = (lt % P) / P
    hgt = 4 * u * (1 - u)
    y = fl - 150 - 380 * hgt
    ang = -360 * ease(cl((u - 0.15) / 0.7)) if k % 2 == 0 else 20 * math.sin(u * math.pi * 2)
    x = FW / 2 + 150 * math.sin(k * 2.1)
    squash = 1.0
    floor_shadow(Fc, x, fl + 10, 200 * (1 - 0.5 * hgt), 24 * (1 - 0.5 * hgt), 0.3)
    blit(Fc, RATS["happy"], x, y, 0.7, ang=ang)
    if u < 0.18 or u > 0.92:          # landing puffs
        v = (u + 0.08) % 1.0 / 0.26
        for s in (-1, 1):
            cv2.circle(Fc, (int(x + s * (120 + 80 * v)), fl - 10), int(26 * (1 - v) + 4), (250, 236, 210), -1, cv2.LINE_AA)
    cv2.line(Fc, (40, fl + 40), (FW - 40, fl + 40), CHAR, 5, cv2.LINE_AA)
    ladder(Fc, 70, 640, lvl(t, 0.9, 0.2, 2)); ladder(Fc, FW - 70, 640, lvl(t, 0.9, 0.2, 5))
    # jump counter
    cv2.rectangle(Fc, (FW // 2 - 170, 30), (FW // 2 + 170, 110), (24, 20, 20), -1, cv2.LINE_AA)
    text(Fc, "JUMPS  %02d" % (k + 1), 44, FW // 2, 70, AMB, font=MONO)
    return Fc

def scared(img, ln, lt, dur, t):
    slam(img, "BRIGHT LIGHT?", 140, W / 2, 260, lt, 0.0)
    slam(img, "NO LAUGHS.", 150, W / 2, 425, lt, 0.9, col=RED, shadow=CHAR)
    text(img, "SCARED RATS BARELY GIGGLE", 40, W / 2, 560, (60, 56, 56), cl((lt - 1.6) / 0.3), font=MONO)
    k = ease(cl(lt / 0.35))
    Fc = FACE_W * (1 - k) + FACE_C * k
    # spotlight cone from the top
    m = np.zeros(Fc.shape[:2], np.float32)
    cv2.fillPoly(m, [np.array([(FW // 2 - 60, -10), (FW // 2 + 60, -10), (FW // 2 + 360, 760), (FW // 2 - 360, 760)], np.int32)], 1, cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), 20)
    Fc = np.clip(Fc + m[..., None] * 70 * k, 0, 255)
    cv2.ellipse(Fc, (FW // 2, 0), (70, 28), 0, 0, 180, (60, 60, 66), -1, cv2.LINE_AA)
    floor_shadow(Fc, FW // 2, 740, 180, 22, 0.45)
    sh = 5 * math.sin(t * 60) * k
    blit(Fc, RATS["scared"], FW // 2 + sh, 610, 0.55)
    # VU dropping to nothing
    v = 0.85 * (1 - ease(cl((lt - 0.2) / 0.8))) + 0.02
    vu(Fc, FW - 190, 230, 120, v, "LAUGH")
    ladder(Fc, 70, 760, 0.0 if lt > 0.6 else 0.8)
    return Fc

def end(img, ln, lt, dur, t):
    c = ln["scene"].get("click_at", 0.45)
    slam(img, "SOUNDS FAKE?", 140, W / 2, 300, lt, 0.0)
    Fc = FACE_W.copy()
    u = ease(cl((lt - c) / 0.3))
    x0, x1, y = 190, FW - 190, 330
    cv2.rectangle(Fc, (x0 - 40, y - 26), (x1 + 40, y + 26), (30, 26, 26), -1, cv2.LINE_AA)
    cv2.rectangle(Fc, (x0 - 30, y - 6), (x1 + 30, y + 6), (8, 6, 6), -1, cv2.LINE_AA)
    for k in range(11):
        xx = int(x0 + (x1 - x0) * k / 10)
        cv2.line(Fc, (xx, y + 60), (xx, y + 80 if k % 5 else y + 96), CHAR, 3, cv2.LINE_AA)
    text(Fc, "FAKE", 84, x0, y - 160, CHAR)
    text(Fc, "TRUE", 84, x1, y - 160, RED if u > 0.5 else (150, 110, 70))
    if u > 0.5:
        cv2.line(Fc, (x0 - 110, y - 150), (x0 + 110, y - 170), RED, 10, cv2.LINE_AA)
    lamp(Fc, x1 + 10, y + 160, 22, AMB, u)
    lamp(Fc, x0 - 10, y + 160, 22, RED, 1 - u)
    kx_ = int(x0 + (x1 - x0) * u)
    cv2.rectangle(Fc, (kx_ - 60 + 8, y - 90 + 12), (kx_ + 60 + 8, y + 90 + 12), (120, 70, 30), -1, cv2.LINE_AA)
    cv2.rectangle(Fc, (kx_ - 60, y - 90), (kx_ + 60, y + 90), (40, 36, 36), -1, cv2.LINE_AA)
    cv2.rectangle(Fc, (kx_ - 50, y - 80), (kx_ + 50, y + 80), (200, 202, 206), -1, cv2.LINE_AA)
    for k in range(-3, 4): cv2.line(Fc, (kx_ - 40, y + k * 18), (kx_ + 40, y + k * 18), (120, 122, 128), 3, cv2.LINE_AA)
    cv2.line(Fc, (kx_ - 48, y), (kx_ + 48, y), AMBD, 6, cv2.LINE_AA)
    a = cl((lt - c - 0.15) / 0.25)
    if a > 0:
        text(Fc, "IT'S TRUE!", fit("IT'S TRUE!", FR, 150, FW - 80), FW // 2, 610, RED, a, shadow=CHAR, sc=1 + 0.3 * (1 - back(a, 2)))
    b = cl((lt - c - 0.55) / 0.3)
    text(img, "FOLLOW FOR MORE", 64, W / 2, 490, RED, b, font=FR, shadow=CHAR)
    return Fc

SCENES = {"hook": hook, "tease": tease, "freq": freq, "record": record, "chase": chase, "jump": jump,
          "scared": scared, "end": end}

# ---------- narration + music ----------
voice, words, total = narrate(spec, lead=0.08)
n = len(voice); music = np.zeros(n, np.float32)
E2 = 82.41
def nt(semi, base=E2): return base * 2 ** (semi / 12)
def rhodes(f, dur=0.9, amp=1.0):
    tt = np.arange(int(dur * SR)) / SR
    mod = np.sin(2 * np.pi * f * tt) * 1.2 * np.exp(-tt * 9)
    s = np.sin(2 * np.pi * f * tt + mod) + 0.25 * np.sin(2 * np.pi * 2 * f * tt) * np.exp(-tt * 6)
    trem = 1 + 0.15 * np.sin(2 * np.pi * 5 * tt)
    return (amp * s * trem * np.clip(tt / 0.004, 0, 1) * np.exp(-tt * 2.6)).astype(np.float32)
def bass(f, dur=0.3):
    tt = np.arange(int(dur * SR)) / SR
    s = np.sin(2 * np.pi * f * tt) + 0.35 * np.sin(4 * np.pi * f * tt) + 0.15 * np.sin(6 * np.pi * f * tt)
    return (s * np.exp(-tt * 7) * np.clip(tt / 0.003, 0, 1)).astype(np.float32)
def kick():
    tt = np.arange(int(0.3 * SR)) / SR
    return (np.sin(2 * np.pi * (45 + 90 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 12)).astype(np.float32)
def snare(seed):
    tt = np.arange(int(0.2 * SR)) / SR
    nz = np.random.default_rng(seed).normal(0, 1, len(tt))
    return ((0.6 * nz + 0.5 * np.sin(2 * np.pi * 190 * tt)) * np.exp(-tt * 22)).astype(np.float32)
def hat(seed, op=False):
    tt = np.arange(int((0.12 if op else 0.04) * SR)) / SR
    nz = np.random.default_rng(seed).normal(0, 1, len(tt)); nz = nz - np.convolve(nz, np.ones(4) / 4, mode="same")
    return (nz * np.exp(-tt * (25 if op else 90))).astype(np.float32)
def chirp_trill(at, n_=5, gain=0.05, seed=0):
    r = np.random.default_rng(seed)
    for i in range(n_):
        d_ = 0.045; tt = np.arange(int(d_ * SR)) / SR
        f0 = 2600 + r.uniform(-200, 300); f1 = f0 + 900
        ph = 2 * np.pi * (f0 * tt + (f1 - f0) * tt * tt / (2 * d_))
        place(music, at + i * 0.075, (np.sin(ph) * np.sin(np.pi * tt / d_) ** 2).astype(np.float32), gain)
BPM = 96; BEAT = 60 / BPM
CH = [(-0 + 12, 15, 19, 22, 26), (5 + 12, 9 + 12, 12 + 12, 15 + 12, 19 + 12), (12, 15, 19, 22, 26), (3 + 12, 7 + 12, 10 + 12, 14 + 12, 17 + 12)]
BASS = [[0, None, 0, 12, None, 10, 7, None], [5, None, 5, 17, None, 15, 12, 10], [0, None, 0, 12, None, 10, 7, 5], [3, None, 3, 15, None, 10, 8, 7]]
nbars = int(total / (4 * BEAT)) + 1
for b in range(nbars):
    t0 = b * 4 * BEAT; ch = CH[b % 4]
    for pos in (0.5, 1.75, 2.5):
        for s in ch[1:]: place(music, t0 + pos * BEAT, rhodes(nt(s), 0.7, 0.03))
    for i, s in enumerate(BASS[b % 4]):
        if s is not None: place(music, t0 + i * BEAT / 2, bass(nt(s)), 0.16)
    for i in range(4):
        if i in (0, 2): place(music, t0 + i * BEAT, kick(), 0.32)
        if i in (1, 3): place(music, t0 + i * BEAT, snare(b * 4 + i), 0.09)
    place(music, t0 + 2.75 * BEAT, kick(), 0.2)
    for i in range(8): place(music, t0 + i * BEAT / 2, hat(b * 8 + i, i == 7), 0.035 if i % 2 else 0.05)
hook_hit(music, 0.35)
chirp_trill(0.05, 6, 0.05, 1)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]; ty = ln["scene"]["type"]
    if i > 0:
        whoosh(music, s0 - 0.04, 0.10, 0.32)
        place(music, s0 - 0.02, tone(1800, 0.04, 120, (1,)), 0.08)     # switch click
    if ty in ("hook", "freq", "chase", "jump"): chirp_trill(s0 + 0.5, 6, 0.04, i)
    if ty == "jump":
        for k in range(4): chirp_trill(s0 + 0.2 + k * 0.95, 4, 0.035, 10 + k)
    if ty == "scared":          # tape-stop dive
        d_ = 0.5; tt = np.arange(int(d_ * SR)) / SR
        f = 220 * np.exp(-tt * 3.0); ph = 2 * np.pi * np.cumsum(f) / SR
        place(music, s0 + 0.1, (np.sin(ph) * (1 - tt / d_)).astype(np.float32), 0.12)
    if ty == "end":
        c = s0 + ln["scene"].get("click_at", 0.45)
        place(music, c, tone(1600, 0.05, 90, (1,)), 0.2)
        for j, sm in enumerate((24, 27, 31, 36)): place(music, c + 0.1 + j * 0.08, rhodes(nt(sm), 1.0, 0.09))
        chirp_trill(c + 0.4, 6, 0.05, 99)
# hush the band under the scared scene, a little
sc = [ln for ln in spec["lines"] if ln["scene"]["type"] == "scared"]
if sc:
    a, b = int(sc[0]["_s"] * SR), int(sc[0]["_se"] * SR)
    music[a:b] *= 0.45
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------- compositing ----------
groups = caption_groups(words, 3)
CAPC = (CAP_Y0 + CAP_Y1) // 2
def caption_strip(img, t):
    cv2.rectangle(img, (CHEEK + 30, CAP_Y0 - 14), (W - CHEEK - 30, CAP_Y1 + 14), (60, 56, 56), -1, cv2.LINE_AA)
    cv2.rectangle(img, (CHEEK + 40, CAP_Y0 - 4), (W - CHEEK - 40, CAP_Y1 + 4), (18, 14, 14), -1, cv2.LINE_AA)
    sub = img[CAP_Y0 - 4: CAP_Y1 + 4, CHEEK + 40: W - CHEEK - 40]
    sub += np.linspace(14, 0, sub.shape[0])[:, None, None]
    gi, g = group_at(groups, words, t)
    if g is None: return
    ws = [words[i][0] for i in g]; size = 88; gap = 26
    while sum(tline(w, FR, size).shape[1] for w in ws) + gap * (len(ws) - 1) > W - 2 * CHEEK - 140 and size > 52: size -= 4
    wl = [tline(w, FR, size).shape[1] for w in ws]
    tw = sum(wl) + gap * (len(ws) - 1); x = (W - tw) / 2
    for i, w, ww in zip(g, ws, wl):
        on = words[i][1] <= t < words[i][2]
        m = tline(w, FR, size)
        if on:
            gl = cv2.GaussianBlur(np.pad(m, 24), (0, 0), 10)
            put(img, np.clip(gl * 1.6, 0, 1), x - 24, CAPC - 8, AMBD, 0.7, anchor="l")
            cv2.rectangle(img, (int(x), CAP_Y1 - 22), (int(x + ww), CAP_Y1 - 14), AMB, -1)
        put(img, m, x, CAPC - 8, AMB if on else CREAM, 1.0, anchor="l")
        x += ww + gap

def scene_img(t, ln):
    lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]
    img = BG.copy()
    window_frame(img)
    Fc = SCENES[ln["scene"]["type"]](img, ln, lt, dur, t)
    face_in(img, Fc)
    return img

PUSH = 0.32
def frame(t, fi):
    lines = spec["lines"]; ln = active_line(spec, t) or lines[0]; i = lines.index(ln)
    img = scene_img(t, ln)
    if i > 0:
        ph = (t - (ln["_s"] - 0.12)) / PUSH
        if 0 <= ph < 1:
            old = scene_img(ln["_s"] - 0.12, lines[i - 1])
            e = ease(ph); off = int(W * e)
            band = np.empty_like(img[BAND0:BAND1])
            band[:, :W - off] = old[BAND0:BAND1, off:]
            band[:, W - off:] = img[BAND0:BAND1, :off]
            k = int(1 + 40 * math.sin(math.pi * e))
            band = cv2.blur(band, (k, 1))
            img[BAND0:BAND1, CHEEK:W - CHEEK] = band[:, CHEEK:W - CHEEK]
    if t > total - 0.45:
        a = ease((t - (total - 0.45)) / 0.45)
        img = img * (1 - a) + scene_img(lines[0]["_s"], lines[0]) * a
    caption_strip(img, t)
    # progress: amber LED segment bar
    y = H - 36; nseg = 40; x0, x1 = CHEEK + 60, W - CHEEK - 60
    sw = (x1 - x0) / nseg; lit = t / total * nseg
    for k in range(nseg):
        on = k < lit
        cv2.rectangle(img, (int(x0 + k * sw + 2), y), (int(x0 + (k + 1) * sw - 3), y + 10), AMB if on else (90, 70, 50), -1)
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=22); print(f"done {total:.1f}s")
