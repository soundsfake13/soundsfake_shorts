"""Day 100 — CATHEDRAL-GLASS style (medieval animal trials).
A gothic lancet window of backlit stained glass in a dark stone church, telling the story like a medieval
narrative window (deliberately unlike day 7's illuminated manuscript and day 18's woven tapestry):
- the window is a real ID map of glass pieces: a Voronoi field of sapphire "ground" shards, a segmented ruby/gold
  border, narrative medallions with pearl rims, figures (pig, dock, rat, slug, weevil, bell, scales, book, town)
  built from separate pieces; every boundary becomes a LEAD CAME automatically (dilated edges with a bevel
  highlight), so new pictures are leaded for free;
- glass shading: streaky/seedy antique-glass texture, per-piece tint jitter, a moving backlight (sun + drifting
  clouds behind the window), grisaille "paint" (dark brown vitreous paint for eyes, nostrils, wood grain,
  inscriptions on pale banderoles) that blocks light;
- motion language: the window LIGHTS UP AS THE STORY IS TOLD - pieces sit dark until their word is spoken, then
  ignite with a flash; every cut darkens the window and the next one ignites pane by pane in a random cascade;
  slow push-in per scene, glints on the glass;
- big words are cut in glass (Alegreya SC Black letters with lead outlines); small words are painted on pearl
  banderoles (IM Fell English SC);
- the room: dark ashlar wall lit by the window, a voussoir moulding, a stone sill, god-rays and a pool of coloured
  light on the stone floor where the captions sit (Alegreya SC cream with dark outline, active word gold);
- progress = gold thread; ending = glass slider: a pearl-and-gold roundel knob slides from TRUE onto FAKE, FAKE
  goes dark, TRUE ignites; dissolves back into the hook.
Music: original D-dorian organ drone + plucked psaltery (Karplus-Strong) + frame drum, church-bell tolls on cuts,
glass chimes on every ignition, a wooden knock on GUILTY.
Usage: python3 engine/styles/day100_cathedralglass.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

BLUE = (34, 72, 186); BLUE2 = (26, 50, 140); RUBY = (206, 34, 46); RED = (240, 56, 38); GOLD = (250, 192, 52)
AMBER = (214, 126, 34); EMER = (36, 146, 84); PEARL = (238, 232, 206); VIOL = (176, 92, 232); PINK = (244, 156, 160)
PINK2 = (214, 104, 124); SNOUT = (252, 196, 196); BROWN = (156, 92, 40); WOOD = (182, 116, 52); OLIVE = (118, 150, 52)
OLIVE2 = (78, 112, 44); RATC = (150, 124, 110); SLUGC = (232, 166, 52); GREEN = (70, 160, 60); GREY = (176, 170, 168)
CREAM = (252, 242, 214); CAPGOLD = (255, 198, 60)
CAP_Y = 1640

_F = {}
def font(kind, s):
    k = (kind, int(s))
    if k not in _F:
        _F[k] = ImageFont.truetype(os.path.join(FONTS, {"A": "AlegreyaSC-Black.ttf", "F": "IMFeENsc28P.ttf"}[kind]), int(s))
    return _F[k]

LINES = spec["lines"]
voice, words, total = narrate(spec, lead=0.08)
def kw(ln, word, after=0):
    for i in range(ln["_w0"] + after, ln["_w1"]):
        if word.lower() in words[i][0].lower(): return words[i][1] - ln["_s"]
    return 0.0
SC = {ln["scene"]["type"]: ln for ln in LINES}
def line_at(t):
    cur = LINES[0]
    for ln in LINES:
        if ln["_s"] <= t: cur = ln
    return cur
def dur(typ): ln = SC[typ]; return ln["_se"] - ln["_s"]

# ---------------- window geometry (pointed lancet arch) ----------------
X0, X1, SPR, YB, BOR = 90, 990, 560, 1440, 44
RA = (900 * 900 / 4 + 520 * 520) / 900          # radius for a 520 px tall pointed head over a 900 px span
CL, CR = X0 + RA, X1 - RA
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
def arch_mask(inset=0.0):
    r = RA - inset
    low = (xx >= X0 + inset) & (xx <= X1 - inset) & (yy >= SPR) & (yy <= YB - inset)
    head = (yy < SPR) & ((xx - CL) ** 2 + (yy - SPR) ** 2 <= r * r) & ((xx - CR) ** 2 + (yy - SPR) ** 2 <= r * r)
    return low | head
ARCH = arch_mask(0); INNER = arch_mask(BOR); RING = ARCH & ~INNER
def avail(y):
    if y >= SPR: return X1 - X0 - 2 * BOR - 40
    r = RA - BOR; d = r * r - (SPR - y) ** 2
    return max(0.0, 2 * math.sqrt(max(d, 0)) + (CR - CL) - 50)

def ring_path(inset, step):
    pts = []; r = RA - inset
    for y in np.arange(YB - inset, SPR, -step): pts.append((X0 + inset, y))
    a0 = math.pi; a1 = math.atan2(-(math.sqrt(r * r - (540 - CL) ** 2)), 540 - CL) + 2 * math.pi
    n = int(abs(a1 - a0) * r / step)
    for a in np.linspace(a0, a1, max(n, 2)): pts.append((CL + r * math.cos(a), SPR + r * math.sin(a)))
    for p in reversed(pts[:]): pts.append((W - p[0], p[1]))
    for x in np.arange(X0 + inset, X1 - inset, step): pts.append((x, YB - inset))
    return np.array(pts, np.float32)
_rp = ring_path(BOR / 2, 62)
RING_LAB = np.full((H, W), -1, np.int32)
_ry, _rx = np.nonzero(RING); RING_LAB[_ry, _rx] = cKDTree(_rp).query(np.c_[_rx, _ry])[1]
_rng0 = np.random.default_rng(100)
_gx = np.arange(X0, X1 + 1, 128.0); _gy = np.arange(30, YB + 1, 128.0)
_gp = np.array([(x + _rng0.uniform(-48, 48), y + _rng0.uniform(-48, 48)) for y in _gy for x in _gx], np.float32)
BG_LAB = np.full((H, W), -1, np.int32)
_iy, _ix = np.nonzero(INNER); BG_LAB[_iy, _ix] = cKDTree(_gp).query(np.c_[_ix, _iy])[1]

# antique-glass texture: horizontal streaks, mottling, seed bubbles
_n = lambda s: _rng0.normal(0, 1, (H, W)).astype(np.float32)
_st = cv2.GaussianBlur(_n(0), (0, 0), sigmaX=30, sigmaY=1.6); _st /= _st.std() + 1e-6
_mo = cv2.GaussianBlur(_n(0), (0, 0), 22); _mo /= _mo.std() + 1e-6
_fi = cv2.GaussianBlur(_n(0), (0, 0), 1.0); _fi /= _fi.std() + 1e-6
TEX = 1 + 0.045 * _st + 0.12 * _mo + 0.025 * _fi
_seed = np.zeros((H, W), np.float32)
for _ in range(2600):
    x, y = _rng0.integers(0, W), _rng0.integers(0, H); cv2.circle(_seed, (int(x), int(y)), int(_rng0.integers(1, 4)), 1.0, -1)
TEX = (TEX + 0.22 * cv2.GaussianBlur(_seed, (0, 0), 0.8)).astype(np.float32)

# ---------------- design builder ----------------
class Win:
    def __init__(s, seed, ground=BLUE, border=(RUBY, GOLD)):
        s.rng = np.random.default_rng(seed)
        s.idm = np.zeros((H, W), np.int32)
        s.cols = [(0, 0, 0)]; s.on = [-9.0]; s.off = [1e9]; s.grp = {}
        s.paint = Image.new("L", (W, H), 0); s.pd = ImageDraw.Draw(s.paint)
        s.labmap(RING_LAB, RING, lambda k: border[k % len(border)], -9)
        s.labmap(BG_LAB, INNER, lambda k: ground, -9)
    def new(s, col, on=-9.0, g=None):
        j = s.rng.uniform(0.9, 1.08); c = tuple(float(np.clip(v * j + s.rng.normal(0, 6), 0, 255)) for v in col)
        s.cols.append(c); s.on.append(on); s.off.append(1e9); i = len(s.cols) - 1
        if g: s.grp.setdefault(g, []).append(i)
        return i
    def labmap(s, lab, m, colf, on, g=None):
        ks = np.unique(lab[m]); base = len(s.cols)
        lut = np.zeros(lab.max() + 2, np.int32)
        for k in ks: lut[k] = s.new(colf(int(k)), on, g)
        s.idm[m] = lut[lab[m]]
    def mask(s, m, col, on=-9.0, g=None, clip=True):
        if clip: m = m & INNER
        i = s.new(col, on, g); s.idm[m] = i; return i
    def shape(s, fn, col, on=-9.0, g=None):
        im = Image.new("L", (W, H), 0); fn(ImageDraw.Draw(im)); return s.mask(np.asarray(im) > 127, col, on, g)
    def ell(s, box, col, on=-9.0, g=None):
        x0, y0, x1, y1 = box; return s.shape(lambda d: d.ellipse((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), fill=255), col, on, g)
    def poly(s, pts, col, on=-9.0, g=None): return s.shape(lambda d: d.polygon([tuple(p) for p in pts], fill=255), col, on, g)
    def rect(s, box, col, on=-9.0, g=None):
        x0, y0, x1, y1 = box; return s.shape(lambda d: d.rectangle((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), fill=255), col, on, g)
    def circ(s, cx, cy, r, col, on=-9.0, g=None): return s.ell((cx - r, cy - r, cx + r, cy + r), col, on, g)
    def ground(s, m, col, on=-9.0, g=None, cell=120, seed=0):
        ys, xs = np.nonzero(m & INNER)
        if len(xs) == 0: return
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        pts = np.array([(x + s.rng.uniform(-cell * .38, cell * .38), y + s.rng.uniform(-cell * .38, cell * .38))
                        for y in np.arange(y0, y1 + cell, cell) for x in np.arange(x0, x1 + cell, cell)], np.float32)
        lab = np.full((H, W), -1, np.int32); lab[ys, xs] = cKDTree(pts).query(np.c_[xs, ys])[1]
        s.labmap(lab, m & INNER, lambda k: col, on, g)
    def medallion(s, cx, cy, r, col, on=-9.0, g=None, rim=PEARL, rimw=26, seg=30):
        d2 = (xx - cx) ** 2 + (yy - cy) ** 2
        rm = (d2 <= r * r) & (d2 > (r - rimw) ** 2) & INNER
        ang = ((np.arctan2(yy - cy, xx - cx) + math.pi) / (2 * math.pi) * seg).astype(np.int32) % seg
        s.labmap(ang, rm, lambda k: rim, on, g)
        gm = (d2 <= (r - rimw) ** 2)
        s.ground(gm, col, on, g, cell=130)
    def text(s, txt, size, cx, cy, col, on=-9.0, g=None, kind="A", fit=True, stagger=0.05):
        txt = txt.replace(" ", "  ")
        if fit:
            while font(kind, size).getlength(txt) > avail(cy - size * 0.36) and size > 40: size -= 4
        im = Image.new("L", (W, H), 0); ImageDraw.Draw(im).text((cx, cy), txt, font=font(kind, size), fill=255, anchor="mm")
        m = (np.asarray(im) > 127).astype(np.uint8)
        nlab, lab = cv2.connectedComponents(m, connectivity=8)
        xs_ = [(np.nonzero(lab == k)[1].mean(), k) for k in range(1, nlab)]
        order = {k: i for i, (_, k) in enumerate(sorted(xs_))}
        for k in range(1, nlab): s.mask(lab == k, col, on + order[k] * stagger if on > -5 else on, g)
        return size
    def ptext(s, txt, size, cx, cy, a=235, kind="F"):
        s.pd.text((cx, cy), txt, font=font(kind, size), fill=a, anchor="mm")
    def banner(s, cx, cy, w, h, txt, size, on=-9.0, g=None):
        x0, x1, y0, y1 = cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2
        t = h * 0.75
        s.poly([(x0 - t, y0 + h * .25), (x0 + 6, y0 + h * .25), (x0 + 6, y1 + h * .25), (x0 - t, y1 + h * .25), (x0 - t * .55, (y0 + y1) / 2 + h * .25)], (214, 206, 176), on, g)
        s.poly([(x1 + t, y0 + h * .25), (x1 - 6, y0 + h * .25), (x1 - 6, y1 + h * .25), (x1 + t, y1 + h * .25), (x1 + t * .55, (y0 + y1) / 2 + h * .25)], (214, 206, 176), on, g)
        s.rect((x0, y0, x1, y1), PEARL, on, g)
        while font("F", size).getlength(txt) > w - 30 and size > 20: size -= 2
        s.ptext(txt, size, cx, cy + 2)
        s.pd.line((x0 + 14, y0 + 9, x1 - 14, y0 + 9), fill=110, width=2); s.pd.line((x0 + 14, y1 - 9, x1 - 14, y1 - 9), fill=110, width=2)
    def finish(s):
        s.colsf = np.array(s.cols, np.float32); s.onv = np.array(s.on, np.float32); s.offv = np.array(s.off, np.float32)
        r2 = np.random.default_rng(len(s.cols) // 50 * 0 + 4242)
        s.bri = r2.uniform(0.86, 1.1, len(s.cols)).astype(np.float32); s.stag = r2.uniform(0, 1, len(s.cols)).astype(np.float32)
        s.stag[0] = 0
        idm = s.idm
        e = np.zeros((H, W), np.uint8)
        dx = idm[:, 1:] != idm[:, :-1]; dy = idm[1:, :] != idm[:-1, :]
        e[:, 1:][dx] = 1; e[:, :-1][dx] = 1; e[1:, :][dy] = 1; e[:-1, :][dy] = 1
        e &= cv2.dilate(ARCH.astype(np.uint8), np.ones((9, 9), np.uint8))
        lead = cv2.dilate(e, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(np.float32)
        lead = cv2.GaussianBlur(lead, (0, 0), 0.9)
        h = cv2.GaussianBlur(lead, (0, 0), 2.2)
        gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3)
        hl = np.clip((gx + gy) * 1.6, 0, 1)
        s.la = lead[..., None]; s.leadterm = ((24 + 78 * hl) * lead)[..., None]
        p = cv2.GaussianBlur(np.asarray(s.paint).astype(np.float32) / 255, (0, 0), 0.8)
        s.pk = (1 - 0.9 * p).astype(np.float32)
        s.cand = np.c_[np.nonzero((idm > 0) & INNER)][:: 97]
        return s

# ---------------- sprites (pieces + grisaille paint) ----------------
def pig(w, cx, cy, s, f=1, on=-9.0, g=None, legs=True):
    X = lambda dx: cx + dx * s * f; Y = lambda dy: cy + dy * s
    if legs:
        for lx in (-85, -48, 30, 66):
            w.rect((X(lx), Y(30), X(lx + 28), Y(128)), PINK2, on, g)
    w.ell((X(-122), Y(-78), X(102), Y(78)), PINK, on, g)
    w.circ(X(122), Y(-34), 64 * s, PINK, on, g)
    w.poly([(X(92), Y(-84)), (X(132), Y(-104)), (X(176), Y(-80)), (X(170), Y(-56)), (X(128), Y(-62))], PINK2, on, g)
    w.ell((X(150), Y(-58), X(206), Y(10)), SNOUT, on, g)
    pd = w.pd
    pd.ellipse((X(142) - 8 * s, Y(-58) - 8 * s, X(142) + 8 * s, Y(-58) + 8 * s), fill=235)
    for ny in (-34, -12):
        pd.ellipse((X(184) - 6 * s, Y(ny) - 7 * s, X(184) + 6 * s, Y(ny) + 7 * s), fill=220)
    pd.arc((min(X(120), X(160)), Y(-10), max(X(120), X(160)), Y(20)), 20, 160, fill=200, width=int(4 * s))
    pd.line([(X(-118), Y(-20)), (X(-150), Y(-40)), (X(-140), Y(-66)), (X(-120), Y(-56)), (X(-138), Y(-36))], fill=225, width=int(6 * s), joint="curve")
    for k in range(5):
        a = -0.2 + k * 0.12
        pd.arc((X(-110) if f > 0 else X(90), Y(-60), X(90) if f > 0 else X(-110), Y(72)), 30 + k * 8, 150 - k * 8, fill=70, width=int(3 * s))

def dock(w, cx, top, wd, ht, on=-9.0, g=None):
    n = 4; pw = wd / n
    for k in range(n):
        w.rect((cx - wd / 2 + k * pw, top + 30, cx - wd / 2 + (k + 1) * pw, top + ht), WOOD if k % 2 else BROWN, on, g)
        for j in range(4):
            x = cx - wd / 2 + k * pw + pw * (0.2 + 0.2 * j)
            w.pd.line((x, top + 50, x + 6 * math.sin(j + k), top + ht - 20), fill=90, width=2)
    w.rect((cx - wd / 2 - 24, top, cx + wd / 2 + 24, top + 34), AMBER, on, g)

def rat(w, cx, cy, s, f=1, on=-9.0, g=None):
    X = lambda dx: cx + dx * s * f; Y = lambda dy: cy + dy * s
    pd = w.pd
    w.ell((X(-100), Y(-52), X(60), Y(54)), RATC, on, g)
    w.poly([(X(30), Y(-48)), (X(118), Y(-6)), (X(132), Y(10)), (X(30), Y(46))], (172, 148, 132), on, g)
    w.circ(X(50), Y(-48), 24 * s, PINK, on, g)
    for fx in (-70, 20): w.ell((X(fx), Y(42), X(fx + 30), Y(64)), PINK2, on, g)
    pd.line([(X(-100), Y(20)), (X(-150), Y(40)), (X(-190), Y(10)), (X(-215), Y(-30))], fill=215, width=int(9 * s), joint="curve")
    pd.ellipse((X(88) - 7 * s, Y(-12) - 7 * s, X(88) + 7 * s, Y(-12) + 7 * s), fill=240)
    for k in (-1, 0, 1): pd.line([(X(124), Y(6)), (X(168), Y(6 + k * 16))], fill=170, width=2)
    for k in range(4): pd.arc((min(X(-90), X(40)), Y(-40), max(X(-90), X(40)), Y(60)), 40 + k * 10, 140 - k * 10, fill=60, width=3)

def weevil(w, cx, cy, s, f=1, on=-9.0, g=None):
    X = lambda dx: cx + dx * s * f; Y = lambda dy: cy + dy * s
    pd = w.pd
    for lx, ang in ((-50, -20), (0, 0), (40, 20)):
        pd.line([(X(lx), Y(30)), (X(lx - 20 + ang), Y(70)), (X(lx - 34 + ang * 1.5), Y(96))], fill=235, width=int(9 * s), joint="curve")
    w.ell((X(-88), Y(-58), X(52), Y(58)), OLIVE, on, g)
    w.ell((X(36), Y(-38), X(96), Y(38)), OLIVE2, on, g)
    w.circ(X(104), Y(-6), 22 * s, OLIVE2, on, g)
    w.poly([(X(114), Y(-20)), (X(196), Y(18)), (X(190), Y(34)), (X(110), Y(10))], (96, 120, 46), on, g)
    pd.line([(X(150), Y(4)), (X(150), Y(-40)), (X(178), Y(-62))], fill=235, width=int(5 * s), joint="curve")
    pd.ellipse((X(104) - 6 * s, Y(-12) - 6 * s, X(104) + 6 * s, Y(-12) + 6 * s), fill=240)
    pd.line((X(-80), Y(0), X(46), Y(0)), fill=170, width=int(3 * s))
    for k in range(-2, 3):
        pd.arc((min(X(-80), X(44)), Y(-50 + abs(k) * 6), max(X(-80), X(44)), Y(50 - abs(k) * 6)), 200, 340, fill=60, width=2) if k else None

def slug(w, cx, cy, s, f=1, on=-9.0, g=None):
    X = lambda dx: cx + dx * s * f; Y = lambda dy: cy + dy * s
    def body(d):
        d.ellipse((min(X(-140), X(100)), Y(-26), max(X(-140), X(100)), Y(42)), fill=255)
        d.ellipse((min(X(50), X(140)), Y(-46), max(X(50), X(140)), Y(36)), fill=255)
        d.polygon([(X(-140), Y(26)), (X(-190), Y(36)), (X(-120), Y(42))], fill=255)
    w.shape(body, SLUGC, on, g)
    w.ell((X(-30), Y(-38), X(80), Y(18)), (196, 122, 36), on, g)
    pd = w.pd
    for ex, ey in ((120, -96), (98, -88)):
        pd.line((X(ex - 14), Y(-36), X(ex), Y(ey)), fill=230, width=int(7 * s))
        pd.ellipse((X(ex) - 9 * s, Y(ey) - 9 * s, X(ex) + 9 * s, Y(ey) + 9 * s), fill=240)
    for k in range(14):
        rx, ry = w.rng.uniform(-120, 60), w.rng.uniform(-10, 30)
        pd.ellipse((X(rx) - 4, Y(ry) - 4, X(rx) + 4, Y(ry) + 4), fill=120)
    pd.line((X(-180), Y(40), X(100), Y(40)), fill=90, width=3)

def bell(w, cx, cy, s, on=-9.0, g=None):
    X = lambda dx: cx + dx * s; Y = lambda dy: cy + dy * s
    pts = [(-40, -96), (40, -96), (56, -60), (62, 0), (78, 46), (104, 78), (-104, 78), (-78, 46), (-62, 0), (-56, -60)]
    w.circ(X(0), Y(100), 22 * s, (120, 70, 30), on, g)
    w.poly([(X(a), Y(b)) for a, b in pts], GOLD, on, g)
    w.rect((X(-110), Y(70), X(110), Y(96)), AMBER, on, g)
    w.pd.arc((X(-26), Y(-140), X(26), Y(-90)), 180, 360, fill=230, width=int(10 * s))
    for k in range(3): w.pd.line((X(-58 + k * 6), Y(-20 + k * 30), X(58 - k * 6), Y(-20 + k * 30)), fill=90, width=3)
    w.pd.line((X(-30), Y(-80), X(-44), Y(50)), fill=50, width=6)

def scales(w, cx, cy, s, tilt=0.0, on=-9.0, g=None):
    X = lambda dx: cx + dx * s; Y = lambda dy: cy + dy * s
    w.rect((X(-11), Y(-170), X(11), Y(150)), GOLD, on, g)
    w.poly([(X(-90), Y(190)), (X(90), Y(190)), (X(40), Y(146)), (X(-40), Y(146))], AMBER, on, g)
    c, sn = math.cos(tilt), math.sin(tilt); L = 230
    ends = []
    for sg in (-1, 1):
        ends.append((X(sg * L * c), Y(-150 + sg * L * sn)))
    bx = [(X(-L * c - 8 * sn), Y(-150 - L * sn + 8 * c)), (X(L * c - 8 * sn), Y(-150 + L * sn + 8 * c)),
          (X(L * c + 8 * sn), Y(-150 + L * sn - 8 * c)), (X(-L * c + 8 * sn), Y(-150 - L * sn - 8 * c))]
    w.poly(bx, GOLD, on, g)
    w.circ(X(0), Y(-178), 24 * s, RUBY, on, g)
    pans = []
    for ex, ey in ends:
        py = ey + 170 * s
        w.shape(lambda d, ex=ex, py=py: d.chord((ex - 95 * s, py - 60 * s, ex + 95 * s, py + 50 * s), 0, 180, fill=255), AMBER, on, g)
        for dx in (-80, 0, 80): w.pd.line((ex, ey, ex + dx * s, py - 4 * s), fill=225, width=int(4 * s))
        pans.append((ex, py))
    return pans

def book(w, cx, cy, s, on=-9.0, g=None):
    X = lambda dx: cx + dx * s; Y = lambda dy: cy + dy * s
    w.poly([(X(-130), Y(-50)), (X(-4), Y(-30)), (X(-4), Y(60)), (X(-130), Y(40))], PEARL, on, g)
    w.poly([(X(130), Y(-50)), (X(4), Y(-30)), (X(4), Y(60)), (X(130), Y(40))], (228, 220, 190), on, g)
    w.poly([(X(-142), Y(46)), (X(0), Y(70)), (X(142), Y(46)), (X(142), Y(60)), (X(0), Y(84)), (X(-142), Y(60))], RUBY, on, g)
    for k in range(5):
        w.pd.line((X(-115), Y(-30 + k * 14), X(-20), Y(-16 + k * 14)), fill=150, width=3)
        w.pd.line((X(115), Y(-30 + k * 14), X(20), Y(-16 + k * 14)), fill=150, width=3)

def town(w, on=-9.0, g=None, cy=980):
    for x, wd, ht, rf in ((250, 90, 230, RUBY), (360, 120, 160, BLUE), (500, 100, 300, RUBY), (640, 130, 180, BLUE), (790, 96, 250, RUBY)):
        w.rect((x - wd / 2, cy - ht, x + wd / 2, cy + 60), GREY, on, g)
        w.poly([(x - wd / 2 - 10, cy - ht), (x + wd / 2 + 10, cy - ht), (x, cy - ht - wd * 0.9)], rf, on, g)
        for k in range(2):
            w.pd.rectangle((x - 12, cy - ht + 40 + k * 70, x + 12, cy - ht + 80 + k * 70), fill=200)
        for k in range(6): w.pd.line((x - wd / 2, cy - ht + 30 + k * 40, x + wd / 2, cy - ht + 30 + k * 40), fill=70, width=2)

# ---------------- scenes ----------------
def L(typ, word, after=0, d=0.0): return kw(SC[typ], word, after) + d
MED = (540, 1010, 350)

def b_hook():
    w = Win(1)
    for k, (dx, dy) in enumerate(((0, -34), (34, 0), (0, 34), (-34, 0))): w.circ(540 + dx, 200 + dy, 30, RUBY)
    w.circ(540, 200, 22, GOLD)
    w.text("ANIMALS", 140, 540, 352, GOLD); w.text("ON  TRIAL", 140, 540, 500, PEARL)
    cx, cy, r = MED; w.medallion(cx, cy, r, RUBY)
    pig(w, 470, 960, 1.15, 1, legs=False)
    dock(w, 540, 1030, 440, 290)
    return w.finish()

def b_tease():
    w = Win(2)
    w.text("REAL JUDGES", 130, 540, 352, GOLD, L("tease", "judges", d=-0.15))
    w.text("REAL VERDICTS", 130, 540, 500, PEARL, L("tease", "verdicts", d=-0.15))
    cx, cy, r = MED; w.medallion(cx, cy, r, EMER)
    pans = scales(w, 540, 1000, 1.0, tilt=0.12)
    bt = L("tease", "bugs", d=-0.1)
    weevil(w, pans[1][0] - 10, pans[1][1] - 62, 0.5, -1, bt)
    w.text("?", 150, pans[0][0], pans[0][1] - 80, RED, bt, fit=False)
    return w.finish()

def b_falaise():
    w = Win(3)
    w.text("1386", 190, 540, 380, GOLD, L("falaise", "1386", d=-0.1), stagger=0.08)
    on_f = L("falaise", "Falaise", d=-0.1)
    w.banner(540, 540, 500, 74, "FALAISE · FRANCE", 46, on_f)
    cx, cy, r = MED; w.medallion(cx, cy, r, (60, 120, 200))
    town(w, on_f, cy=1000)
    hill = (((xx - 540) / 420) ** 2 + ((yy - 1420) / 380) ** 2 <= 1)
    w.ground(hill, GREEN, on_f, cell=110)
    pig(w, 520, 1170, 0.95, 1, L("falaise", "pig", d=-0.1))
    return w.finish()

def b_guilty():
    w = Win(4, ground=BLUE2)
    w.banner(540, 236, 330, 70, "FOUND", 50, L("guilty", "found", d=-0.1))
    w.text("GUILTY", 170, 540, 420, RED, L("guilty", "guilty", d=-0.12), stagger=0.04)
    cx, cy, r = MED; w.medallion(cx, cy, r, RUBY, rim=GOLD)
    pig(w, 600, 960, 1.15, -1, -9, legs=False)
    dock(w, 540, 1030, 440, 290)
    w.banner(540, 1300, 400, 64, "SENTENCED TO DEATH", 40, L("guilty", "sentenced", d=-0.1))
    return w.finish()

CASES_ON = []
def b_cases():
    w = Win(5)
    w.text("200", 210, 540, 370, GOLD, L("cases", "200", d=-0.12), stagger=0.08)
    w.banner(540, 548, 420, 70, "CASES LIKE IT", 44, L("cases", "cases", d=-0.08))
    k = 0
    for row in range(4):
        for col in range(4):
            x, y = 240 + col * 200, 760 + row * 182; on = 0.12 + k * 0.085
            w.medallion(x, y, 84, (RUBY, EMER, (60, 120, 200), VIOL)[(row + col) % 4], on, rimw=14, seg=12)
            kind = (row * 4 + col) % 4
            if kind == 0: pig(w, x - 22, y + 4, 0.3, 1, on, legs=True)
            elif kind == 1: rat(w, x + 8, y, 0.36, 1, on)
            elif kind == 2: weevil(w, x - 10, y - 2, 0.38, 1, on)
            else: slug(w, x + 4, y + 8, 0.4, 1, on)
            CASES_ON.append(on); k += 1
    return w.finish()

def b_pests():
    w = Win(6)
    w.text("PESTS", 150, 540, 352, GOLD, L("pests", "pests", d=-0.12))
    w.text("ON  TRIAL", 120, 540, 500, PEARL, L("pests", "trial", d=-0.12))
    for (x, y, nm, fn, col) in ((290, 850, "slugs", slug, EMER), (790, 850, "rats", rat, RUBY), (540, 1190, "weevils", weevil, (60, 120, 200))):
        on = L("pests", nm, d=-0.12)
        w.medallion(x, y, 165, col, on, rimw=18, seg=18)
        fn(w, x + (10 if nm != "rats" else 30), y - 10, 0.78 if nm != "rats" else 0.72, 1, on)
        w.banner(x, y + 140, 220, 56, nm.upper(), 38, on)
    return w.finish()

def b_lawyer():
    w = Win(7)
    w.text("A LAWYER", 140, 540, 352, GOLD, L("lawyer", "lawyer", d=-0.12))
    w.text("CURSED!", 140, 540, 500, VIOL, L("lawyer", "cursed", d=-0.12))
    cx, cy, r = MED; w.medallion(cx, cy, r, EMER)
    weevil(w, 400, 960, 1.05, 1, -9)
    book(w, 430, 1190, 1.0, L("lawyer", "lawyer", d=-0.12))
    bell(w, 760, 930, 0.95, L("lawyer", "cursed", d=-0.12))
    return w.finish()

END_SW = None
def b_end(p):
    w = Win(8)
    w.text("SOUNDS FAKE?", 130, 540, 380, PEARL, 0.0)
    sw = END_SW
    on_t = sw + 0.05
    y0, y1, xa, xb = 900, 1110, 150, 930
    w.shape(lambda d: d.rounded_rectangle((xa, y0, xb, y1), radius=105, fill=255), (40, 30, 70))
    w.shape(lambda d: d.rounded_rectangle((xa + 22, y0 + 22, xb - 22, y1 - 22), radius=84, fill=255), RUBY if p < 0.5 else EMER)
    fk = len(w.cols); w.text("FAKE", 104, 345, 1006, PEARL, -9, fit=False); fk1 = len(w.cols)
    w.text("TRUE", 104, 735, 1006, GOLD, on_t, fit=False)
    for i in range(fk, fk1): w.off[i] = sw
    w.banner(540, 1290, 520, 76, "FOLLOW FOR MORE", 46, L("end", "follow", d=-0.1))
    kx = 735 + (345 - 735) * p
    w.shape(lambda d: d.rounded_rectangle((kx - 178, 918, kx + 178, 1092), radius=87, fill=255), GOLD)
    w.shape(lambda d: d.rounded_rectangle((kx - 150, 944, kx + 150, 1066), radius=61, fill=255), PEARL)
    for k in range(5): w.pd.line((kx - 70 + k * 35, 966, kx - 70 + k * 35, 1044), fill=120, width=4)
    return w.finish()

BUILD = {"hook": b_hook, "tease": b_tease, "falaise": b_falaise, "guilty": b_guilty, "cases": b_cases,
         "pests": b_pests, "lawyer": b_lawyer}
_D = {}
def design(typ, lt):
    if typ == "end":
        sw = END_SW; p = round(min(1.0, back(min(1, max(0, (lt - sw) / 0.38)), 1.2)) * 20) / 20 if lt > sw else 0.0
        key = ("end", p)
        if key not in _D: _D[key] = b_end(p)
        return _D[key]
    if typ not in _D: _D[typ] = BUILD[typ]()
    return _D[typ]
END_SW = kw(SC["end"], "It's")

# ---------------- room: stone wall, moulding, sill, floor ----------------
def build_room():
    r = np.random.default_rng(7)
    img = np.zeros((H, W, 3), np.float32)
    nz = cv2.GaussianBlur(r.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 2.5) * 7 + cv2.GaussianBlur(r.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 18) * 9
    y = 0; row = 0
    while y < 1500:
        h = 92; x = -r.uniform(0, 200)
        while x < W:
            bw = r.uniform(160, 270); c = np.array((86, 76, 70), np.float32) * r.uniform(0.8, 1.12)
            img[int(y):int(y + h), max(0, int(x)):int(x + bw)] = c
            img[int(y):int(y + h), max(0, int(x)):min(W, int(x + 5))] = 34
            x += bw
        img[int(y):int(y + 5), :] = 34
        y += h; row += 1
    # floor
    fy = np.arange(1500, H)
    img[1500:] = np.array((58, 50, 48), np.float32)
    for k in range(9):
        yk = int(1500 + 420 * (k / 9) ** 1.6); img[yk:yk + 3] = 30
    for k in range(-8, 9):
        p0 = (540 + k * 70, 1500); p1 = (540 + k * 260, H)
        cv2.line(img, p0, p1, (30, 28, 28), 3)
    img += nz[..., None]
    # moulding around the arch (voussoirs)
    out = arch_mask(-46) & ~ARCH
    mp = ring_path(-23, 74); lab = np.full((H, W), -1, np.int32)
    oy, ox = np.nonzero(out); lab[oy, ox] = cKDTree(mp).query(np.c_[ox, oy])[1]
    cols = r.uniform(0.85, 1.1, len(mp))
    img[out] = (np.array((150, 136, 120), np.float32)[None] * cols[lab[out]][:, None]) + nz[out][:, None]
    jo = np.zeros((H, W), np.uint8); d1 = lab[:, 1:] != lab[:, :-1]; d2 = lab[1:, :] != lab[:-1, :]
    jo[:, 1:][d1 & out[:, 1:] & out[:, :-1]] = 1; jo[1:, :][d2 & out[1:, :] & out[:-1, :]] = 1
    jo = cv2.dilate(jo, np.ones((3, 3), np.uint8)).astype(bool); img[jo] *= 0.45
    # sill
    img[1440:1468, 40:1040] = np.array((168, 152, 134)) + nz[1440:1468, 40:1040, None]
    img[1468:1500, 30:1050] = np.array((96, 84, 76)) + nz[1468:1500, 30:1050, None]
    img[1466:1470, 30:1050] = 40
    # window spill lighting + vignette
    dist = cv2.distanceTransform((~ARCH).astype(np.uint8), cv2.DIST_L2, 5)
    lit = 0.30 + 0.95 * np.exp(-dist / 230)
    lit[1500:] = (0.5 + 0.5 * np.exp(-(np.arange(H - 1500) / 300.0)))[:, None] * 0.75
    img *= lit[..., None]
    img *= np.array((1.04, 0.98, 0.92), np.float32)
    return img
ROOM = build_room()
ARCH3 = ARCH[..., None]
VIG = (1 - 0.42 * np.clip(((xx - 540) / 760) ** 2 + ((yy - 860) / 1250) ** 2, 0, 1) ** 1.4)[..., None].astype(np.float32)

LW, LH = 270, 480
_cl = cv2.GaussianBlur(np.random.default_rng(3).normal(0, 1, (LH, LW * 3)).astype(np.float32), (0, 0), 26)
_cl /= _cl.std()
_ly, _lx = np.mgrid[0:LH, 0:LW].astype(np.float32)
def backlight(t):
    sx, sy = (540 + 160 * math.sin(t * 0.21)) / 4, (430 + 60 * math.cos(t * 0.17)) / 4
    b = 0.66 + 0.55 * np.exp(-((_lx - sx) ** 2 + (_ly - sy) ** 2) / (2 * 110 ** 2))
    off = int(t * 9) % (LW * 2)
    b = b * (1 + 0.10 * _cl[:, off:off + LW])
    return cv2.resize(b.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)

def levels(d, lt, entering):
    on = d.onv; tt = lt - on
    lit = np.where(tt >= 0, 1.0 + 0.55 * np.exp(-np.maximum(tt, 0) * 7), 0.17)
    lit = np.where(lt >= d.offv, 0.15, lit)
    if entering:
        e = np.clip((lt - d.stag * 0.34) / 0.12, 0, 1)
        e = e * e * (3 - 2 * e)
        flash = np.exp(-np.maximum(lt - d.stag * 0.34 - 0.12, 0) * 8) * (e > 0.99) * 0.5
        lit = 0.07 + (lit - 0.07) * e + flash * (tt >= 0)
    return (lit * d.bri).astype(np.float32)

def window(typ, lt, B, entering, dim=1.0):
    d = design(typ, lt)
    f = levels(d, lt, entering) * dim
    lum = f[d.idm] * TEX * B * d.pk
    rgb = d.colsf[d.idm] * lum[..., None]
    rgb = np.where(ARCH3, rgb, ROOM)
    rgb = rgb * (1 - d.la) + d.leadterm
    return rgb, d

STAR = np.zeros((61, 61), np.float32)
_sy, _sx = np.mgrid[-30:31, -30:31].astype(np.float32)
STAR = (np.exp(-np.abs(_sx) / 1.6) * np.exp(-np.abs(_sy) / 12) + np.exp(-np.abs(_sy) / 1.6) * np.exp(-np.abs(_sx) / 12)
        + 2.0 * np.exp(-(_sx ** 2 + _sy ** 2) / 8)).astype(np.float32)

def glints(img, d, typ, lt):
    rng = np.random.default_rng(hash(typ) % 1000)
    for k in range(14):
        tk = k * 0.55 + rng.uniform(0, 0.4); y, x = d.cand[rng.integers(0, len(d.cand))]
        a = math.sin(math.pi * (lt - tk) / 0.5) if 0 <= lt - tk < 0.5 else 0
        if a <= 0 or not (30 < x < W - 31 and 30 < y < H - 31): continue
        img[y - 30:y + 31, x - 30:x + 31] += (STAR * 150 * a)[..., None] * np.array((1, 0.95, 0.8), np.float32)

MOTES = np.random.default_rng(11).uniform(0, 1, (60, 4)).astype(np.float32)
def post(img, t):
    sm = cv2.resize(img, (LW, LH), interpolation=cv2.INTER_AREA)
    br = np.clip(sm - 150, 0, None)
    img += cv2.resize(cv2.GaussianBlur(br, (0, 0), 5), (W, H)) * 0.55
    # god rays: smear window light down-right toward the floor
    win = sm * ARCH_LO
    acc = np.zeros_like(win)
    for k in range(1, 12):
        M = np.float32([[1, 0, k * 1.2], [0, 1, k * 9]])
        acc += cv2.warpAffine(win, M, (LW, LH)) * (1 - k / 13)
    acc = cv2.GaussianBlur(acc, (0, 0), 3) / 8
    ramp = np.clip((_ly - 300) / 80, 0, 1)[..., None]
    img += cv2.resize(acc * ramp, (W, H)) * 0.42
    # coloured light pool on the floor (window reflected + squashed)
    wl = sm[10:360][::-1]
    pool = cv2.GaussianBlur(cv2.resize(wl, (LW, 105)), (0, 0), 4)
    pool = cv2.resize(pool, (W, 420)) * np.linspace(0.75, 0.25, 420)[:, None, None]
    img[1500:] += pool * 0.55
    # dust motes in the light
    for mx, my, sp, ph in MOTES:
        x = int((mx * W + 18 * math.sin(t * 0.6 + ph * 9)) % W); y = int((my * 1500 + 700 - t * 14 * (0.5 + sp)) % 1500 + 300)
        if 3 <= x < W - 3 and 3 <= y < H - 3:
            img[y - 2:y + 3, x - 2:x + 3] += 26 * (0.4 + sp)
    return img
ARCH_LO = cv2.resize(ARCH.astype(np.float32), (LW, LH), interpolation=cv2.INTER_AREA)[..., None]

# ---------------- audio ----------------
music = np.zeros(int(total * SR) + SR, np.float32)
rngm = np.random.default_rng(5)
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def organ(at, ms, dur_, g=0.02):
    x = np.arange(int(dur_ * SR)) / SR
    s = sum(sum(np.sin(2 * np.pi * mf(m_) * h * x * (1 + 0.0008 * h)) / h for h in (1, 2, 3, 4, 6)) for m_ in ms)
    s *= 1 + 0.05 * np.sin(2 * np.pi * 5.2 * x)
    env = np.minimum(1, x / 0.35) * np.minimum(1, (dur_ - x) / 0.5)
    place(music, at, (s * env).astype(np.float32), g)
def pluck(at, m_, g=0.05, dur_=1.2):
    f = mf(m_); n = int(SR / f); N = int(dur_ * SR)
    buf = rngm.uniform(-1, 1, n).astype(np.float32); out = np.zeros(N, np.float32)
    for i in range(0, N, n):
        seg = buf.copy(); out[i:i + n] = seg[: min(n, N - i)]
        buf = 0.497 * (buf + np.roll(buf, 1))
    place(music, at, out, g)
def drum(at, g=0.1, f0=70):
    x = np.arange(int(0.4 * SR)) / SR
    s = np.sin(2 * np.pi * (f0 + 50 * np.exp(-x * 25)) * x) * np.exp(-x * 9) + rngm.normal(0, 1, len(x)) * np.exp(-x * 60) * 0.2
    place(music, at, s.astype(np.float32), g)
def churchbell(at, g=0.05, f=146.8):
    x = np.arange(int(2.8 * SR)) / SR
    s = sum(a * np.sin(2 * np.pi * f * p * x) * np.exp(-x * dcy) for p, a, dcy in ((0.5, 0.6, 0.9), (1, 1, 1.3), (1.19, 0.6, 1.8), (1.5, 0.4, 2.2), (2, 0.5, 2.6), (2.52, 0.3, 3.4), (3.0, 0.2, 4)))
    place(music, at, (s * np.minimum(1, x * 300)).astype(np.float32), g)
def chime(at, g=0.05, m_=86):
    x = np.arange(int(0.8 * SR)) / SR; f = mf(m_)
    s = np.sin(2 * np.pi * f * x) * np.exp(-x * 5) + 0.4 * np.sin(2 * np.pi * f * 2.76 * x) * np.exp(-x * 9)
    place(music, at, s.astype(np.float32), g)
def knock(at, g=0.25):
    x = np.arange(int(0.12 * SR)) / SR
    s = (np.sin(2 * np.pi * 820 * x) * 0.6 + rngm.normal(0, 1, len(x)) * 0.5) * np.exp(-x * 60)
    place(music, at, s.astype(np.float32), g)
BPM = 84; Q = 60 / BPM
CH = [[50, 57, 62], [48, 55, 60], [55, 59, 62], [45, 57, 60]]   # Dm  C  G  Am (D dorian)
SCALE = [62, 64, 65, 67, 69, 71, 72, 74]
b = 0; mi = 3
while b * Q * 4 < total:
    organ(b * Q * 4, CH[b % 4], Q * 4 + 0.4, 0.007)
    for j in range(8):
        tj = b * Q * 4 + j * Q / 2
        if tj < total - 0.5 and (j % 2 == 0 or rngm.uniform() < 0.55):
            mi = int(np.clip(mi + rngm.choice([-2, -1, 1, 2]), 0, 7)); pluck(tj, SCALE[mi], 0.05 if j % 2 == 0 else 0.035)
    for j in range(4):
        tj = b * Q * 4 + j * Q
        if tj < total: drum(tj, 0.1 if j in (0, 2) else 0.04, 64 if j in (0, 2) else 110)
    b += 1
hook_hit(music, 0.3); churchbell(0.0, 0.05)
for i, ln in enumerate(LINES):
    if i > 0: whoosh(music, ln["_s"], 0.06, 0.3); churchbell(ln["_s"], 0.035, 146.8 if i % 2 else 130.8)
for typ, ws in (("tease", ("judges", "verdicts", "bugs")), ("falaise", ("1386", "Falaise", "pig")), ("guilty", ("found", "guilty", "sentenced")),
                ("cases", ("200", "cases")), ("pests", ("pests", "slugs", "rats", "weevils")), ("lawyer", ("lawyer", "cursed")), ("end", ("follow",))):
    for k, wd in enumerate(ws): chime(SC[typ]["_s"] + kw(SC[typ], wd) - 0.1, 0.05, (86, 88, 91, 93)[k % 4])
g0 = SC["guilty"]["_s"] + kw(SC["guilty"], "guilty") - 0.1; knock(g0, 0.3); knock(g0 + 0.16, 0.24)
for on in []: pass
c0 = SC["end"]["_s"] + END_SW
for j, m_ in enumerate((74, 78, 81, 86, 90)): chime(c0 + j * 0.06, 0.06, m_)
write_audio(voice, music[: len(voice)], work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
_CS = {}
def cap_sprite(gi, act):
    k = (gi, act)
    if k not in _CS:
        g = groups[gi]; ws = [words[i][0] for i in g]; size = 78
        f = font("A", size)
        while sum(f.getlength(w_) for w_ in ws) + 24 * (len(ws) - 1) > 940 and size > 46:
            size -= 4; f = font("A", size)
        tw = sum(f.getlength(w_) for w_ in ws) + 24 * (len(ws) - 1)
        im = Image.new("RGBA", (int(tw + 60), int(size * 1.9)), (0, 0, 0, 0)); dr = ImageDraw.Draw(im)
        x = 30
        for j, (i, w_) in enumerate(zip(g, ws)):
            col = CAPGOLD if i == act else CREAM
            dr.text((x, im.height / 2), w_, font=f, fill=col + (255,), anchor="lm", stroke_width=7, stroke_fill=(22, 14, 12, 255))
            x += f.getlength(w_) + 24
        a = np.asarray(im).astype(np.float32)
        sh = cv2.GaussianBlur(a[..., 3], (0, 0), 7) / 255 * 0.7
        _CS[k] = (a[..., :3], a[..., 3:] / 255, sh[..., None])
    return _CS[k]
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    act = next((i for i in g if words[i][1] <= t < words[i][2]), -1)
    rgb, a, sh = cap_sprite(gi, act)
    h, w = a.shape[:2]; x0, y0 = int(W / 2 - w / 2), int(CAP_Y - h / 2)
    reg = img[y0:y0 + h, x0:x0 + w]
    reg *= (1 - sh); reg[:] = reg * (1 - a) + rgb * a

# ---------------- frame ----------------
TR = 0.16
def zoom(img, z):
    if z <= 1.0005: return img
    cw, ch = W / z, H / z; x0, y0 = (W - cw) / 2, (H - ch) / 2 * 0.8
    M = np.float32([[z, 0, -x0 * z], [0, z, -y0 * z]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR)
def frame_img(t, fi):
    B = backlight(t)
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t; typ = ln["scene"]["type"]
    img, d = window(typ, lt, B, entering=i > 0)
    if i > 0 and lt < TR:
        prev = LINES[i - 1]; plt = prev["_se"] - prev["_s"] + lt
        old, _ = window(prev["scene"]["type"], plt, B, entering=False, dim=max(0.1, 1 - lt / TR))
        a = ease(lt / TR); img = old * (1 - a) + img * a
    glints(img, d, typ, lt)
    img = post(img, t)
    img *= VIG
    z = 1 + 0.035 * min(1, lt / max(0.5, ln["_se"] - ln["_s"]))
    img = zoom(img, z)
    caption(img, t)
    x1 = int(60 + 960 * min(1.0, t / total))
    img[1880:1888, 60:1020] = img[1880:1888, 60:1020] * 0.4 + 18
    if x1 > 60:
        img[1880:1888, 60:x1] = np.array(GOLD, np.float32)
        img[1877:1891, max(60, x1 - 6):x1 + 2] = np.array((255, 240, 200), np.float32)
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
