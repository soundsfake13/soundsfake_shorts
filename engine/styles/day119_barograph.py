"""Day 119 — BAROGRAPH DRUM style (the sound of Krakatoa, 1883: heard 4,800 km away, pressure wave recorded worldwide).
The whole screen is the chart paper of a Victorian recording BAROGRAPH wrapped round its clockwork drum
(unlike day 98's survey meter, day 101's test stand and day 111's flow monitor):
- ground: cream chart paper with green-teal printed ruling (fine/medium pressure lines, CURVED hour lines that follow
  the pen arm's arc, printed day names along the top) that scrolls left all the time like the turning drum, a
  cylinder shade at the left/right edges, and a mahogany case top and bottom with brass strips and screws;
- every recording is drawn in the classic VIOLET barograph ink by a brass pen arm with a nib: the hook trace goes
  OFF SCALE (clipped flat top with a red note), aftershock ringing, seven pressure pulses on the worldwide record;
- engraved pictures in violet line work: volcano island with hatched cone, ash column and red shock rings; a
  steamship on a 64 km range ring; a flat RANGE CHART with 1,000-5,000 km rings and the sound front racing to
  Rodrigues; an engraved terrestrial globe (hatched night side, brass-tinted land, graticule) with the red pressure
  ring sweeping round to the far side and back;
- type: Old Standard Bold titles (violet / signal red) with a paper halo, Old Standard Italic quote, Courier Prime
  printed labels, rotated red rubber STAMPS for dates and facts;
- cuts: the DRUM ROLL — the chart slides sideways with horizontal motion blur like a fast-turning drum;
- captions: printed chart-label card with violet border and brass hairline, Old Standard words, active word on a
  violet chip; progress = brass groove in the case with a violet ink line and a nib;
- ending: mahogany instrument plate with engraved FAKE / TRUE and a brass toggle lever that flips; TRUE inks red,
  a red IT'S TRUE stamp slams, dissolve back into the hook.
Music: original D-minor clockwork bed (tick-tock escapement, bowed low drone, plucked arpeggio), timpani hits on
cuts, the eruption boom, muffled distant 'guns', seven soft pressure thuds, switch clack.
Usage: python3 engine/styles/day119_barograph.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

PAPER = (239, 233, 212); PAPER_L = (249, 245, 231); GRID = (96, 158, 140); VIO = (78, 38, 126)
VIO_D = (44, 22, 74); RED = (196, 44, 36); BRASS = (190, 146, 66); BRASS_L = (232, 196, 118)
WOOD = (62, 34, 22); WOOD_D = (36, 19, 12); LAND = (222, 200, 150); INKD = (38, 24, 46)
CAP_Y = 1620; V = 60.0          # drum paper speed px/s
TOPB, BOTB = 92, 1768

# ---------------- fonts / masks ----------------
_FC = {}
FF = {"ob": "OldStandard-Bold.ttf", "oi": "OldStandard-Italic.ttf", "or": "OldStandard-Regular.ttf",
      "cm": "CourierPrime-Bold.ttf"}
def font(k, s):
    s = int(s); key = (k, s)
    if key not in _FC: _FC[key] = ImageFont.truetype(os.path.join(FONTS, FF[k]), s)
    return _FC[key]

rng0 = np.random.default_rng(119)
_tex = cv2.GaussianBlur(rng0.random((H // 2, W // 2)).astype(np.float32), (0, 0), 1.0)
_tex = cv2.resize(_tex, (W, H))
INKTEX = (0.8 + 0.2 * (_tex - _tex.min()) / (_tex.max() - _tex.min())).astype(np.float32)

def stamp(img, m, x0, y0, col, a=1.0, ink=True):
    if a <= 0.003 or m is None: return
    x0 = int(round(x0)); y0 = int(round(y0)); h, w = m.shape
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    mm = m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0]
    if ink: mm = mm * INKTEX[Y0:Y1, X0:X1]
    mm = mm[..., None] * a
    reg = img[Y0:Y1, X0:X1]
    reg[:] = reg * (1 - mm) + np.array(col, np.float32) * mm

_TX = {}
def tmask(s, k, size, anchor="mm"):
    key = (s, k, int(size), anchor)
    if key not in _TX:
        f = font(k, size); l, t_, r, b = f.getbbox(s, anchor=anchor)
        im = Image.new("L", (r - l + 40, b - t_ + 40), 0)
        ImageDraw.Draw(im).text((-l + 20, -t_ + 20), s, font=f, fill=255, anchor=anchor)
        _TX[key] = (np.asarray(im, np.float32) / 255, l - 20, t_ - 20)
    return _TX[key]
def fit(s, k, size, maxw):
    while maxw and font(k, size).getlength(s) > maxw and size > 20: size -= 2
    return size
def text(img, s, k, size, x, y, col, a=1.0, anchor="mm", maxw=None, ink=True):
    size = fit(s, k, size, maxw); m, ox, oy = tmask(s, k, size, anchor)
    stamp(img, m, x + ox, y + oy, col, a, ink)
    return font(k, size).getlength(s)
def seq(lt, a, d): return float(np.clip((lt - a) / max(d, 1e-6), 0, 1))

class F:
    img = None; t = 0.0

_HL = {}
def title(s, size, x, y, col, lt=9.0, at=0.0, k="ob", maxw=980, a=1.0, halo=True):
    """Headline that slams in (scale 1.3 -> 1 + alpha) with a paper halo so it reads over ruling and rings."""
    u = seq(lt, at, 0.22)
    if u <= 0 or a <= 0: return
    size = fit(s, k, size, maxw); key = (s, k, size)
    if key not in _HL:
        m, ox, oy = tmask(s, k, size)
        hm = cv2.dilate(m, np.ones((15, 15), np.uint8)); hm = cv2.GaussianBlur(hm, (0, 0), 4)
        _HL[key] = (m, hm, ox, oy)
    m, hm, ox, oy = _HL[key]
    sc = 1 + 0.3 * (1 - eout(u))
    if sc != 1:
        m = cv2.resize(m, None, fx=sc, fy=sc); hm = cv2.resize(hm, None, fx=sc, fy=sc)
        cxm, cym = -ox, -oy
        ox, oy = -cxm * sc, -cym * sc
    if halo: stamp(F.img, np.clip(hm * 1.3, 0, 1), x + ox, y + oy, PAPER_L, 0.9 * u * a, ink=False)
    stamp(F.img, m, x + ox, y + oy, col, u * a)

def _bbox(P, pad):
    x0 = int(max(0, P[:, 0].min() - pad)); y0 = int(max(0, P[:, 1].min() - pad))
    x1 = int(min(W, P[:, 0].max() + pad + 1)); y1 = int(min(H, P[:, 1].max() + pad + 1))
    return x0, y0, x1, y1
def polym(pts, pad=2):
    P = np.asarray(pts, np.float32); x0, y0, x1, y1 = _bbox(P, pad)
    if x1 <= x0 or y1 <= y0: return None, 0, 0
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], 255, cv2.LINE_AA, 2)
    return m.astype(np.float32) / 255, x0, y0
def linem(pts, w, closed=False):
    P = np.asarray(pts, np.float32); x0, y0, x1, y1 = _bbox(P, w + 2)
    if x1 <= x0 or y1 <= y0: return None, 0, 0
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.polylines(m, [np.round((P - [x0, y0]) * 4).astype(np.int32)], closed, 255, max(1, int(round(w))), cv2.LINE_AA, 2)
    return m.astype(np.float32) / 255, x0, y0
def fill(pts, col, a=1.0, img=None, ink=True):
    m, x0, y0 = polym(pts); stamp(F.img if img is None else img, m, x0, y0, col, a, ink)
def line(pts, col, w=3, a=1.0, closed=False, img=None, ink=True):
    if len(pts) < 2: return
    m, x0, y0 = linem(pts, w, closed); stamp(F.img if img is None else img, m, x0, y0, col, a, ink)
def ell(x, y, rx, ry, a0=0.0, a1=2 * np.pi, n=64):
    th = np.linspace(a0, a1, n); return np.stack([x + rx * np.cos(th), y + ry * np.sin(th)], 1)
def dashed(P, col, w=3, a=1.0, dash=18, gap=12, off=0.0):
    P = np.asarray(P, np.float32)
    if len(P) < 2: return
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    L = d[-1]; s = -off % (dash + gap) - (dash + gap)
    while s < L:
        a0, a1 = max(0, s), min(L, s + dash)
        if a1 > a0:
            xs = np.interp(np.linspace(a0, a1, 5), d, P[:, 0]); ys = np.interp(np.linspace(a0, a1, 5), d, P[:, 1])
            line(np.stack([xs, ys], 1), col, w, a)
        s += dash + gap
_RR = {}
def rr_mask(w, h, r):
    key = (int(w), int(h), int(r))
    if key not in _RR:
        m = np.zeros((max(1, int(h)), max(1, int(w))), np.uint8)
        cv2.rectangle(m, (int(r), 0), (int(w) - int(r) - 1, int(h) - 1), 255, -1)
        cv2.rectangle(m, (0, int(r)), (int(w) - 1, int(h) - int(r) - 1), 255, -1)
        for cx, cy in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)):
            cv2.circle(m, (int(cx), int(cy)), int(r), 255, -1, cv2.LINE_AA)
        _RR[key] = m.astype(np.float32) / 255
    return _RR[key]

_ST = {}
def rstamp(s, size, x, y, col, lt, at, rot=-6, a=1.0, k="cm"):
    """Rubber stamp: bordered box + text, rotated, slams from 1.6x with ink texture."""
    u = seq(lt, at, 0.16)
    if u <= 0: return
    key = (s, size, rot, k)
    if key not in _ST:
        f = font(k, size); tw = f.getlength(s); bw, bh = int(tw + size * 1.2), int(size * 1.9)
        pad = 40; im = np.zeros((bh + 2 * pad, bw + 2 * pad), np.float32)
        cv2.rectangle(im, (pad, pad), (pad + bw, pad + bh), 1.0, max(4, size // 9), cv2.LINE_AA)
        cv2.rectangle(im, (pad + 9, pad + 9), (pad + bw - 9, pad + bh - 9), 1.0, 2, cv2.LINE_AA)
        m, ox, oy = tmask(s, k, size)
        cx, cy = pad + bw // 2, pad + bh // 2
        y0_, x0_ = int(cy + oy), int(cx + ox)
        im[y0_:y0_ + m.shape[0], x0_:x0_ + m.shape[1]] = np.maximum(im[y0_:y0_ + m.shape[0], x0_:x0_ + m.shape[1]], m)
        M = cv2.getRotationMatrix2D((im.shape[1] / 2, im.shape[0] / 2), rot, 1.0)
        im = cv2.warpAffine(im, M, (im.shape[1], im.shape[0]))
        grit = cv2.resize(np.random.default_rng(len(s)).random((im.shape[0] // 3 + 1, im.shape[1] // 3 + 1)).astype(np.float32), (im.shape[1], im.shape[0]))
        _ST[key] = im * np.clip(0.55 + grit * 0.7, 0, 1)
    m = _ST[key]; sc = 1 + 0.6 * (1 - eout(u))
    if sc != 1: m = cv2.resize(m, None, fx=sc, fy=sc)
    stamp(F.img, m, x - m.shape[1] / 2, y - m.shape[0] / 2, col, a * min(1, u * 1.5), ink=False)

# ---------------- narration / timing ----------------
LINES = spec["lines"]
voice, words, total = narrate(spec, lead=0.08)
def kw(ln, word, nth=0):
    c = 0
    for i in range(ln["_w0"], ln["_w1"]):
        if word.lower() in words[i][0].lower().strip(".,?!:"):
            if c == nth: return words[i][1] - ln["_s"]
            c += 1
    return 0.0
def wt(ln, k): return words[min(ln["_w0"] + k, ln["_w1"] - 1)][1] - ln["_s"]
SC = {ln["scene"]["type"]: ln for ln in LINES}
def line_at(t):
    cur = LINES[0]
    for ln in LINES:
        if ln["_s"] <= t: cur = ln
    return cur
def dur(ln): return ln["_se"] - ln["_s"]

# ---------------- chart paper (wide tile that scrolls) ----------------
PW = W + int(V * (total + 2)) + 8
def _paper():
    r = np.random.default_rng(7)
    low = cv2.resize(r.random((8, PW // 120 + 2)).astype(np.float32), (PW, H), interpolation=cv2.INTER_CUBIC)
    mid = cv2.resize(r.random((60, PW // 18 + 2)).astype(np.float32), (PW, H), interpolation=cv2.INTER_CUBIC)
    fib = cv2.GaussianBlur(r.random((H, PW)).astype(np.float32), (0, 0), 0.8)
    img = np.empty((H, PW, 3), np.float32); img[:] = PAPER
    img += ((low - 0.5) * 10 + (mid - 0.5) * 5 + (fib - 0.5) * 7)[..., None]
    g = np.zeros((H, PW), np.uint8)
    for y in range(TOPB + 60, BOTB, 24):
        cv2.line(g, (0, y), (PW, y), 110 if (y - TOPB - 60) % 120 else 200, 2 if (y - TOPB - 60) % 120 else 3, cv2.LINE_AA)
    # curved hour lines (the pen arm's arc)
    yy = np.arange(TOPB + 60, BOTB, 6, dtype=np.float32); Rr = 1500.0
    bend = Rr - np.sqrt(Rr ** 2 - (yy - 930) ** 2)
    for k, x in enumerate(range(0, PW, 50)):
        pts = np.stack([x + bend, yy], 1)
        cv2.polylines(g, [np.round(pts * 4).astype(np.int32)], False, 200 if k % 3 == 0 else 90, 3 if k % 3 == 0 else 2, cv2.LINE_AA, 2)
    gm = g.astype(np.float32) / 255 * 0.5
    img = img * (1 - gm[..., None]) + np.array(GRID, np.float32) * gm[..., None]
    pil = Image.new("L", (PW, 60), 0); d = ImageDraw.Draw(pil)
    days = ["SUNDAY", "MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY"]
    for k, x in enumerate(range(0, PW, 450)):
        d.text((x + 225, 30), days[k % 7], font=font("cm", 26), fill=255, anchor="mm")
        d.text((x + 10, 30), "|", font=font("cm", 26), fill=255, anchor="mm")
    tm = np.asarray(pil, np.float32) / 255 * 0.75
    reg = img[TOPB + 6:TOPB + 66]
    reg[:] = reg * (1 - tm[..., None]) + np.array(GRID, np.float32) * tm[..., None]
    return img
PAPERW = _paper()

def _case():
    """Mahogany case bands (top + bottom) with grain, brass strips and screws; returns (rgb, alpha)."""
    r = np.random.default_rng(3)
    grain = cv2.resize(r.random((H // 40, 12)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
    streak = cv2.GaussianBlur(r.random((H, W)).astype(np.float32), (0, 0), sigmaX=40, sigmaY=1.2)
    rgb = np.empty((H, W, 3), np.float32); rgb[:] = WOOD
    rgb *= (0.78 + 0.35 * grain[..., None] + 0.5 * (streak[..., None] - 0.5))
    al = np.zeros((H, W), np.float32); al[:TOPB] = 1; al[BOTB:] = 1
    for y0, y1 in ((TOPB - 10, TOPB), (BOTB, BOTB + 10)):
        rgb[y0:y1] = BRASS; rgb[y0 + 2:y0 + 4] = BRASS_L
    for y in (TOPB // 2 - 4, BOTB + 44):
        for x in (46, W - 46):
            cv2.circle(rgb, (x, y), 15, BRASS, -1, cv2.LINE_AA); cv2.circle(rgb, (x - 3, y - 3), 6, BRASS_L, -1, cv2.LINE_AA)
            cv2.line(rgb, (x - 11, y + 4), (x + 11, y - 4), WOOD_D, 3, cv2.LINE_AA)
    # engraved brass name plate in the top band
    cv2.rectangle(rgb, (340, 20), (740, 70), BRASS, -1, cv2.LINE_AA); cv2.rectangle(rgb, (346, 26), (734, 64), WOOD_D, 2, cv2.LINE_AA)
    pil = Image.fromarray(np.zeros((H, W), np.uint8)); ImageDraw.Draw(pil).text((540, 46), "RECORDING BAROGRAPH", font=font("cm", 25), fill=255, anchor="mm")
    tm = np.asarray(pil, np.float32)[..., None] / 255
    rgb = rgb * (1 - tm) + np.array(WOOD_D, np.float32) * tm
    # drop shadows of the case on the paper
    sh = np.zeros((H, W), np.float32); sh[TOPB:TOPB + 26] = np.linspace(0.35, 0, 26)[:, None]; sh[BOTB - 20:BOTB] = np.linspace(0, 0.3, 20)[:, None]
    return rgb, al, sh
CASE, CASE_A, CASE_SH = _case()
_xs = np.arange(W, dtype=np.float32)
DRUM = (1 - 0.2 * (np.abs(_xs - 540) / 540) ** 2.6 + 0.03 * np.exp(-((_xs - 380) / 120) ** 2))[None, :, None].astype(np.float32)

def paper_bg(t):
    off = int(V * t); return PAPERW[:, off:off + W].copy()

# ---------------- pen + traces ----------------
def nib(x, y, a=1.0, pivot=None):
    if pivot is None: pivot = (x + 380, y * 0.35 + 930 * 0.65)
    px, py = pivot
    dx, dy = x - px, y - py; L = math.hypot(dx, dy); ux, uy = dx / L, dy / L; nx, ny = -uy, ux
    arm = [(px + nx * 9, py + ny * 9), (x + 30 * -ux + nx * 4, y + 30 * -uy + ny * 4), (x + 30 * -ux - nx * 4, y + 30 * -uy - ny * 4), (px - nx * 9, py - ny * 9)]
    fill([(p[0] + 6, p[1] + 9) for p in arm], (120, 100, 70), 0.25 * a, ink=False)
    fill(arm, BRASS, a, ink=False); line(arm, WOOD_D, 2, a, closed=True, ink=False)
    line([(px + nx * 4, py + ny * 4), (x + 30 * -ux, y + 30 * -uy)], BRASS_L, 2, a, ink=False)
    # pen: wedge reservoir + nib
    bx, by = x - 34 * ux, y - 34 * uy
    wedge = [(bx + nx * 16, by + ny * 16), (x, y), (bx - nx * 16, by - ny * 16), (bx - 10 * ux, by - 10 * uy)]
    fill(wedge, VIO_D, a, ink=False); line(wedge, WOOD_D, 2, a, closed=True, ink=False)
    fill(ell(x, y, 5, 5, n=12), VIO, a, ink=False)

def wig(s): return 5 * np.sin(s * 0.047) + 3.2 * np.sin(s * 0.131 + 1) + 2.0 * np.sin(s * 0.33 + 2) + 1.2 * np.sin(s * 0.9)
S_SPIKE = 520.0          # paper coordinate of the eruption spike (at t=0 it sits at x=520)
def sig_hook(s):
    d = s - S_SPIKE
    main = -520 * np.exp(-(d / 34) ** 2)
    ring = np.where(d > 0, 240 * np.exp(-d / 210) * np.sin(d / 15), 0)
    pre = np.where(d < 0, 18 * np.exp(d / 60) * np.sin(d / 7), 0)
    return wig(s) + main + ring + pre
HOOK_CLIP = 300
PEN_X = 790
def trace(t, cy, sig, x0=60, clip=HOOK_CLIP, col=VIO, w=4, pen=True):
    xs = np.arange(x0, PEN_X + 1, 2, dtype=np.float32)
    ys = np.clip(sig(xs + V * t), -clip, clip) + cy
    line(np.stack([xs, ys], 1), col, w, 1.0)
    # off-scale flats get a second red pass
    off = np.abs(ys - cy) >= clip - 0.5
    if off.any():
        idx = np.where(off)[0]
        line(np.stack([xs[idx], ys[idx] - 7 * np.sign(ys[idx] - cy)], 1), RED, 3, 0.9)
        xm = float(xs[idx].mean())
        if 80 < xm < 980: text(F.img, "OFF SCALE", "cm", 30, xm, cy - clip - 28, RED, 0.95)
    if pen:
        yp = float(np.clip(sig(np.array([PEN_X + V * t], np.float32))[0], -clip, clip) + cy)
        nib(PEN_X, yp, pivot=(PEN_X + 420, cy))

# ---------------- engraved pieces ----------------
HATCH = None
def hatch_mask(h, w, spacing=9, ang=1):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    v = ((xx + ang * yy) % spacing) / spacing
    return np.clip(1.6 - np.abs(v - 0.5) * 7, 0, 1)

def volcano(cx, cy, s, erupt, lt):
    # sea lines
    for k in range(7):
        y = cy + 40 + k * 26; xs = np.linspace(80, 1000, 90)
        ys = y + 5 * np.sin(xs / 38 + k * 1.7 + lt * 2.2)
        a = 0.8 - k * 0.08
        line(np.stack([xs, ys], 1), VIO, 3 if k < 2 else 2, a)
    cone = [(cx - 330 * s, cy + 40), (cx - 90 * s, cy - 250 * s), (cx - 40 * s, cy - 235 * s), (cx + 20 * s, cy - 262 * s),
            (cx + 90 * s, cy - 240 * s), (cx + 340 * s, cy + 40)]
    fill(cone, PAPER_L, 1.0, ink=False)
    m, x0, y0 = polym(cone)
    if m is not None:
        hm = hatch_mask(*m.shape, 11, 1)
        xx = np.arange(m.shape[1])[None, :] + x0
        shade = np.clip((xx - cx) / (300 * s), 0, 1) * 0.9 + 0.12
        stamp(F.img, m * hm * shade, x0, y0, VIO, 0.85)
    line(cone, VIO_D, 5, 1.0)
    for k in range(-3, 4):   # ridges
        line([(cx + k * 30 * s, cy - 240 * s), (cx + k * 95 * s, cy + 30)], VIO, 2, 0.55)
    if erupt > 0:
        e = eout(erupt)
        rr = np.random.default_rng(5)
        for k in range(22):
            ang = -math.pi / 2 + rr.uniform(-0.9, 0.9) * (0.4 + 0.6 * e)
            dist = (60 + 300 * rr.random()) * e
            pr = (40 + 52 * rr.random()) * (0.4 + 0.6 * e)
            px = cx + math.cos(ang) * dist * 0.75; py = cy - 250 * s + math.sin(ang) * dist
            P = ell(px, py, pr, pr * 0.86, n=40)
            fill(P, PAPER_L, 1.0, ink=False); line(P, VIO_D, 4, 1.0)
            line(ell(px - pr * 0.2, py + pr * 0.2, pr * 0.62, pr * 0.5, 2.2, 3.6, 16), VIO, 2, 0.8)
        for k in range(4):
            u = (erupt * 1.6 - k * 0.22)
            if 0 < u < 1:
                r = 80 + 760 * eout(u)
                line(ell(cx, cy - 240 * s, r, r * 0.55, n=90), RED, 7 * (1 - u) + 2, 0.9 * (1 - u))

def ship(cx, cy, s=1.0, a=1.0, rock=0.0):
    c, sn = math.cos(rock), math.sin(rock)
    def T(pts): return [(cx + (x * c - y * sn) * s, cy + (x * sn + y * c) * s) for x, y in pts]
    hull = T([(-120, -10), (130, -10), (105, 34), (-100, 34)])
    fill(hull, VIO_D, a); line(hull, INKD, 3, a, closed=True)
    line(T([(-112, 6), (120, 6)]), PAPER_L, 2, 0.7 * a)
    cab = T([(-40, -10), (40, -10), (40, -34), (-40, -34)]); fill(cab, PAPER_L, a, ink=False); line(cab, VIO_D, 3, a, closed=True)
    fun = T([(-10, -34), (14, -34), (18, -80), (-6, -80)]); fill(fun, RED, a); line(fun, VIO_D, 3, a, closed=True)
    for mx in (-80, 80):
        line(T([(mx, -10), (mx, -120)]), VIO_D, 4, a)
        line(T([(mx, -120), (mx + 50 * (1 if mx < 0 else -1) * 0, -120)]), VIO_D, 3, a)
    line(T([(-80, -118), (80, -118)]), VIO, 2, 0.6 * a)
    line(T([(-120, -10), (-80, -118), (-80, -118)]), VIO, 2, 0.6 * a)
    line(T([(130, -10), (80, -118)]), VIO, 2, 0.6 * a)
    for k in range(3):
        P = ell(*T([(10 - 30 * k, -100 - 24 * k)])[0], 16 + 6 * k, 12 + 4 * k, n=24)
        line(P, VIO, 2, 0.5 * a)

# ---------------- globe ----------------
D2R = math.pi / 180
def xyz(lat, lon):
    lat = np.asarray(lat, np.float64) * D2R; lon = np.asarray(lon, np.float64) * D2R
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
def proj(P, cx, cy, R, lon0, lat0, clamp=False):
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    l0, a0 = lon0 * D2R, lat0 * D2R
    x1 = x * math.cos(l0) + y * math.sin(l0); y1 = -x * math.sin(l0) + y * math.cos(l0); z1 = z
    x2 = x1 * math.cos(a0) + z1 * math.sin(a0); z2 = -x1 * math.sin(a0) + z1 * math.cos(a0)
    if clamp:
        nrm = np.sqrt(y1 ** 2 + z2 ** 2) + 1e-9; back = x2 < 0
        y1 = np.where(back, y1 / nrm, y1); z2 = np.where(back, z2 / nrm, z2)
    return np.stack([cx + R * y1, cy - R * z2], -1), x2
LANDS = {
    "africa": [(-17, 21), (-10, 30), (-5, 36), (10, 37), (20, 32), (32, 31), (35, 28), (43, 12), (51, 11), (40, -3), (40, -15), (35, -25), (27, -34), (18, -34), (12, -17), (13, -5), (9, 4), (-8, 5), (-17, 14)],
    "madag": [(44, -25), (47, -25), (50, -15), (49, -12), (44, -17)],
    "arabia": [(35, 28), (43, 13), (52, 17), (59, 22), (56, 26), (50, 30), (38, 31)],
    "asia": [(28, 41), (40, 40), (48, 38), (57, 26), (62, 25), (68, 24), (72, 21), (77, 8), (80, 13), (80, 16), (87, 22), (92, 22), (98, 16), (100, 13), (103, 1), (104, 10), (109, 12), (108, 21), (122, 30), (122, 40), (135, 43), (142, 55), (160, 62), (180, 68), (120, 75), (60, 72), (40, 67), (30, 60), (26, 50)],
    "sumatra": [(95, 5), (98, 4), (106, -5.8), (104.5, -6), (100, -2), (95, 3)],
    "java": [(105.6, -6.7), (106, -6), (111, -6.5), (114, -7.5), (114, -8.6), (106, -7.5)],
    "borneo": [(109, 1), (111, -3), (116, -4), (119, 1), (117, 7), (113, 3)],
    "austr": [(114, -22), (114, -34), (118, -35), (123, -33), (131, -31), (138, -35), (141, -38), (146, -39), (150, -37), (153, -28), (153, -25), (145, -15), (142, -11), (141, -17), (136, -12), (131, -11), (127, -14), (122, -18)],
}
def _dense(poly, n=6):
    out = []
    for (a, b), (c, d) in zip(poly, poly[1:] + poly[:1]):
        for k in range(n): out.append((a + (c - a) * k / n, b + (d - b) * k / n))
    return out
LANDS = {k: np.array(_dense(v)) for k, v in LANDS.items()}
KRA = (-6.1, 105.4); ROD = (-19.7, 63.4)
def _globe_base(R):
    S = 2 * R + 8; yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    nx, ny = (xx - S / 2) / R, (yy - S / 2) / R; rr = nx ** 2 + ny ** 2
    disk = np.clip((1 - np.sqrt(rr)) * R * 0.9, 0, 1)
    nz = np.sqrt(np.clip(1 - rr, 0, 1))
    lit = np.clip(-0.55 * nx - 0.45 * ny + 0.7 * nz, 0, 1)
    dark = np.clip(0.62 - lit, 0, 1) / 0.62
    h1 = hatch_mask(S, S, 8, 1); h2 = hatch_mask(S, S, 8, -1)
    hm = h1 * np.clip(dark * 1.6, 0, 1) + h2 * np.clip(dark * 2.2 - 1.1, 0, 1)
    return disk, np.clip(hm, 0, 1) * disk
GR = 330; GLOBE_DISK, GLOBE_HATCH = _globe_base(GR)

def runs(P, depth, front=True):
    """Split a projected polyline into runs of front (depth>0) or back points."""
    ok = depth > 0 if front else depth <= 0
    out, cur = [], []
    for p, o in zip(P, ok):
        if o: cur.append(p)
        elif cur: out.append(np.array(cur)); cur = []
    if cur: out.append(np.array(cur))
    return [r for r in out if len(r) > 1]

def globe(cx, cy, lon0, lat0, theta=None, a=1.0):
    S = GLOBE_DISK.shape[0]; x0, y0 = cx - S / 2, cy - S / 2
    stamp(F.img, cv2.GaussianBlur(GLOBE_DISK, (0, 0), 10), x0 + 14, y0 + 20, (120, 100, 70), 0.35 * a, ink=False)
    stamp(F.img, GLOBE_DISK, x0, y0, PAPER_L, a, ink=False)
    for name, pts in LANDS.items():
        P, dep = proj(xyz(pts[:, 1], pts[:, 0]), cx, cy, GR, lon0, lat0, clamp=True)
        if (dep > 0).sum() < 3: continue
        fill(P, LAND, 0.95 * a, ink=False); line(P, VIO, 3, a, closed=True)
    stamp(F.img, GLOBE_HATCH, x0, y0, VIO, 0.55 * a)
    for lon in range(0, 360, 30):
        P, dep = proj(xyz(np.linspace(-85, 85, 60), np.full(60, lon)), cx, cy, GR, lon0, lat0)
        for r in runs(P, dep): line(r, VIO, 2, 0.35 * a)
    for lat in (-60, -30, 0, 30, 60):
        P, dep = proj(xyz(np.full(120, lat), np.linspace(0, 360, 120)), cx, cy, GR, lon0, lat0)
        for r in runs(P, dep): line(r, VIO, 3 if lat == 0 else 2, (0.6 if lat == 0 else 0.35) * a)
    line(ell(cx, cy, GR, GR, n=160), VIO_D, 5, a)
    line(ell(cx, cy, GR + 12, GR + 12, n=160), BRASS, 6, a, ink=False)
    # brass meridian ring stub + stand
    K = xyz(*KRA)
    if theta is not None and theta > 0.01:
        U = np.cross(K, [0, 0, 1.0]); U /= np.linalg.norm(U); Vv = np.cross(K, U)
        ph = np.linspace(0, 2 * np.pi, 220)
        ring = math.cos(theta) * K[None] + math.sin(theta) * (np.cos(ph)[:, None] * U + np.sin(ph)[:, None] * Vv)
        P, dep = proj(ring, cx, cy, GR, lon0, lat0)
        for r in runs(P, dep, False): dashed(r, RED, 3, 0.45 * a, 12, 10)
        for r in runs(P, dep, True):
            line(r, RED, 16, 0.18 * a, ink=False); line(r, RED, 7, a)
    P, dep = proj(K[None], cx, cy, GR, lon0, lat0)
    if dep[0] > 0:
        kx, ky = P[0]
        fill(ell(kx, ky, 13, 13, n=20), RED, a); line(ell(kx, ky, 13, 13, n=20), PAPER_L, 3, a, ink=False)

# ---------------- scenes ----------------
TRACE_Y = 1150
def s_hook(lt, t, ln):
    title("THIS SOUND", 128, 540, 300, VIO_D, lt, -1)
    title("WAS HEARD", 128, 540, 440, VIO_D, lt, -1)
    title("4,800 KM AWAY", 150, 540, 610, RED, lt, -1)
    trace(t, TRACE_Y, sig_hook)
    rstamp("KRAKATOA 1883", 40, 250, 1420, RED, lt, wt(ln, 3), rot=7)

def sig_tease(s):
    return sig_hook(s) + 0.0
def s_tease(lt, t, ln):
    title("THAT'S NOT", 120, 540, 300, VIO_D, lt, 0.05)
    title("THE STRANGEST", 120, 540, 440, VIO_D, lt, wt(ln, 3))
    title("PART", 150, 540, 600, RED, lt, kw(ln, "strangest"))
    # question mark drawn by ink, bobbing
    qa = seq(lt, kw(ln, "part"), 0.25)
    if qa > 0: title("?", 220, 880, 560 + 8 * math.sin(lt * 5), RED, 9, 0, a=qa)
    trace(t, TRACE_Y, sig_tease)

def e_time(ln): return kw(ln, "volcano") + 0.15
def s_krakatoa(lt, t, ln):
    e_at = e_time(ln)
    er = seq(lt, e_at, 1.6)
    volcano(540, 1130, 1.0, er, lt)
    rstamp("27 AUG 1883", 64, 540, 310, RED, lt, 0.08, rot=-5)
    title("KRAKATOA", 150, 540, 470, VIO_D, lt, kw(ln, "krakatoa") - 0.1)
    text(F.img, "INDONESIA · SUNDA STRAIT", "cm", 30, 540, 1400, VIO, seq(lt, kw(ln, "volcano"), 0.3))

def range_rings(cx, cy, scale, kms, lt, a=1.0, lab_ang=2.3):
    for km in kms:
        r = km * scale
        line(ell(cx, cy, r, r, n=200), VIO, 3, 0.7 * a)
        lx, ly = cx + r * math.cos(lab_ang), cy + r * math.sin(lab_ang)
        if 60 < lx < 1020 and 140 < ly < 1500:
            lab = f"{km:,} km"
            fw = font("cm", 28).getlength(lab)
            stamp(F.img, rr_mask(fw + 24, 40, 8), lx - fw / 2 - 12, ly - 20, PAPER_L, 0.95 * a, ink=False)
            text(F.img, lab, "cm", 28, lx, ly, VIO, a)

def s_ship(lt, t, ln):
    kx, ky, sx, sy = 190, 980, 830, 980
    title("64 KM", 190, 540, 320, RED, lt, 0.02)
    title("FROM THE BLAST", 70, 540, 470, VIO_D, lt, wt(ln, 1))
    # scale bar between blast and ship
    line([(kx, 1120), (sx, 1120)], VIO_D, 4); line([(kx, 1100), (kx, 1140)], VIO_D, 4); line([(sx, 1100), (sx, 1140)], VIO_D, 4)
    for k in range(1, 8): line([(kx + (sx - kx) * k / 8, 1110), (kx + (sx - kx) * k / 8, 1130)], VIO_D, 3)
    text(F.img, "0", "cm", 30, kx, 1168, VIO); text(F.img, "64 km", "cm", 30, sx, 1168, VIO)
    # blast dot with rings racing to the ship
    fill(ell(kx, ky, 18, 18, n=24), RED); line(ell(kx, ky, 30, 30, n=30), RED, 3, 0.8)
    text(F.img, "KRAKATOA", "cm", 30, kx, ky + 62, VIO_D)
    hit = kw(ln, "eardrums") - 0.15
    D = sx - kx
    for k in range(3):
        u = (lt - 0.1 - k * 0.35) / max(0.4, hit - 0.1)
        if u > 0:
            r = D * min(1.25, u)
            al = max(0, 1 - max(0, u - 1) * 4)
            if al > 0:
                arc = ell(kx, ky, r, r, -0.55, 0.55, 60)
                line(arc, RED, 10 - 3 * k, al * (0.9 - 0.2 * k))
    shake = 0.0
    if lt > hit: shake = math.exp(-(lt - hit) * 2.5) * math.sin((lt - hit) * 28) * 0.14
    ship(sx, ky + 10, 1.05, 1.0, shake)
    if lt > hit:
        u = seq(lt, hit, 0.3)
        for k in range(8):
            ang = -math.pi / 2 + (k - 3.5) * 0.32
            r0, r1 = 150, 150 + 60 * eout(u)
            line([(sx + math.cos(ang) * r0, ky - 40 + math.sin(ang) * r0 * 0.7), (sx + math.cos(ang) * r1, ky - 40 + math.sin(ang) * r1 * 0.7)], RED, 5, u)
    rstamp("OVER HALF THE CREW", 44, 540, 1330, RED, lt, kw(ln, "half") - 0.1, rot=-4)
    rstamp("EARDRUMS BURST", 38, 700, 1440, VIO_D, lt, kw(ln, "crew"), rot=3)

ISL_K = (900, 260); ISL_R = (250, 1010)
ISL_D = math.hypot(ISL_R[0] - ISL_K[0], ISL_R[1] - ISL_K[1]); ISL_S = ISL_D / 4800
def s_island(lt, t, ln):
    kx, ky = ISL_K; rx, ry = ISL_R
    range_rings(kx, ky, ISL_S, [1000, 2000, 3000, 4000, 5000], lt, lab_ang=math.atan2(ry - ky, rx - kx) + 0.33)
    line([(kx, ky), (rx, ry)], VIO, 2, 0.6)
    # sound front
    arr = max(1.0, kw(ln, "away") - 0.1)
    u = seq(lt, 0.15, arr - 0.15)
    r = ISL_D * eout(u) if u < 1 else ISL_D + (lt - arr) * 60
    fa = 1.0 if u < 1 else max(0.25, 1 - (lt - arr) * 0.5)
    circ = ell(kx, ky, r, r, n=240)
    line(circ, RED, 22, 0.15 * fa, ink=False); line(circ, RED, 7, fa)
    fill(ell(kx, ky, 16, 16, n=24), RED); text(F.img, "KRAKATOA", "cm", 30, kx - 20, ky + 48, VIO_D)
    text(F.img, "ship · 64 km", "cm", 24, kx - 20, ky - 40, VIO, 0.9)
    line(ell(kx, ky, 64 * ISL_S + 6, 64 * ISL_S + 6, n=20), VIO_D, 2, 0.9)
    # island
    reached = lt >= arr
    pulse = 1 + (0.35 * math.exp(-(lt - arr) * 3) * abs(math.sin((lt - arr) * 9)) if reached else 0)
    isl = ell(rx, ry, 26 * pulse, 16 * pulse, n=30)
    fill(isl, LAND, 1.0, ink=False); line(isl, VIO_D, 4, 1.0)
    text(F.img, "RODRIGUES", "cm", 34, rx + 10, ry + 56, VIO_D)
    title("4,800 KM", 124, 350, 270, RED, lt, wt(ln, 2), maxw=600)
    title("AWAY", 90, 350, 390, VIO_D, lt, kw(ln, "away") - 0.2)
    # quote card
    qa = seq(lt, kw(ln, "thought") - 0.1, 0.3)
    if qa > 0:
        y = 1330 + 30 * (1 - eout(qa))
        stamp(F.img, cv2.GaussianBlur(rr_mask(880, 190, 14), (0, 0), 8), 100 + 8, y - 95 + 12, (110, 90, 60), 0.3 * qa, ink=False)
        stamp(F.img, rr_mask(880, 190, 14), 100, y - 95, PAPER_L, qa, ink=False)
        m = rr_mask(880, 190, 14); edge = np.clip(m - cv2.erode(m, np.ones((5, 5), np.uint8)), 0, 1)
        stamp(F.img, edge, 100, y - 95, VIO, qa, ink=False)
        text(F.img, "“the distant roar of heavy guns”", "oi", 60, 540, y - 22, VIO_D, qa, maxw=800)
        text(F.img, "REPORT FROM RODRIGUES, 1883", "cm", 28, 540, y + 50, RED, qa)

def s_globe(lt, t, ln):
    title("AROUND THE", 110, 540, 270, VIO_D, lt, 0.02)
    title("WHOLE PLANET", 120, 540, 400, RED, lt, kw(ln, "raced") - 0.1)
    st = max(0.5, kw(ln, "pressure") - 0.1)
    per = 1.7
    if lt < st: th = 0.0
    else:
        ph = ((lt - st) / per) % 2.0
        th = math.pi * ease(ph) if ph < 1 else math.pi * (1 - ease(ph - 1))
    lon0 = 78 + 10 * math.sin(lt * 0.5) + lt * 3; lat0 = 8
    globe(540, 900, lon0, lat0, th if lt >= st else None)
    # brass stand
    fill([(460, 1262), (620, 1262), (660, 1310), (420, 1310)], BRASS, 1, ink=False)
    line([(460, 1262), (620, 1262), (660, 1310), (420, 1310)], WOOD_D, 3, 1, closed=True, ink=False)
    text(F.img, "PRESSURE WAVE · 1883", "cm", 32, 540, 1390, VIO, seq(lt, st, 0.3))

BUMP_X = [130 + k * 136 for k in range(7)]
def sig_pass(xs):
    y = wig(xs * 1.7) * 0.6
    for k, bx in enumerate(BUMP_X):
        d = (xs - bx) / 17; A = 190 * 0.83 ** k
        y = y - A * d * np.exp(-d * d / 2) * 1.5
    return y
def s_passes(lt, t, ln):
    title("PASSES IN 5 DAYS", 76, 540, 500, VIO_D, lt, kw(ln, "5") - 0.1 if kw(ln, "5") > 0 else 2.5)
    cy = 1000; x0, x1 = 70, 1010
    # inset record card (like the Glasgow-style barograph sheets)
    line([(x0, cy), (x1, cy)], GRID, 2, 0.9)
    pen_x = x0 + (x1 - 20 - x0) * min(1, seq(lt, 0.15, dur(ln) * 0.66))
    xs = np.arange(x0, pen_x + 1, 2, dtype=np.float32)
    if len(xs) > 1:
        ys = sig_pass(xs) + cy
        line(np.stack([xs, ys], 1), VIO, 5, 1.0)
    for k, bx in enumerate(BUMP_X):
        if pen_x > bx + 28:
            u = seq(pen_x, bx + 28, 50)
            by = cy - 190 * 0.83 ** k * 1.0 - 70
            fill(ell(bx, by, 30 * back(u), 30 * back(u), n=28), RED, 1.0)
            text(F.img, str(k + 1), "ob", 40, bx, by + 1, PAPER_L, u, ink=False)
    for k in range(5):
        x = x0 + 40 + k * (x1 - x0 - 80) / 4
        text(F.img, f"DAY {k + 1}", "cm", 30, x, cy + 200, VIO, 0.95)
        line([(x, cy + 160), (x, cy + 176)], VIO, 3)
    nb = sum(1 for bx in BUMP_X if pen_x > bx + 28)
    if nb: title(f"×{nb}", 230, 540, 330, RED, 9, 0)
    else: title("×0", 230, 540, 330, (170, 150, 180), 9, 0)
    text(F.img, "BAROMETERS WORLDWIDE", "cm", 34, 540, 1290, VIO_D, seq(lt, 0.1, 0.3))
    yp = float(sig_pass(np.array([pen_x], np.float32))[0] + cy)
    if lt < dur(ln) * 0.9 + 0.3: nib(pen_x, yp, pivot=(pen_x + 330, cy - 40))

def s_end(lt, t, ln):
    tt = kw(ln, "true") - 0.12 if kw(ln, "true") > 0 else 0.8
    title("SOUNDS FAKE?", 120, 540, 330, VIO_D, lt, 0.02)
    # mahogany plate
    px0, py0, pw, ph = 130, 560, 820, 560
    stamp(F.img, cv2.GaussianBlur(rr_mask(pw, ph, 30), (0, 0), 14), px0 + 14, py0 + 22, (90, 70, 50), 0.45, ink=False)
    plate = CASE[BOTB + 20:BOTB + 20 + 1, :1]  # unused sample
    m = rr_mask(pw, ph, 30)
    reg = F.img[py0:py0 + ph, px0:px0 + pw]
    wood = CASE[BOTB - ph + 152:BOTB + 152, px0:px0 + pw] if False else None
    stamp(F.img, m, px0, py0, WOOD, 1.0, ink=False)
    gr = cv2.GaussianBlur(np.random.default_rng(9).random((ph, pw)).astype(np.float32), (0, 0), sigmaX=30, sigmaY=1.5)
    reg[:] = reg * (0.85 + 0.4 * (gr[..., None] - 0.5) * m[..., None] + 0.15 * (1 - m[..., None]))
    edge = np.clip(m - cv2.erode(m, np.ones((11, 11), np.uint8)), 0, 1)
    stamp(F.img, edge, px0, py0, BRASS, 1.0, ink=False)
    for sx_, sy_ in ((px0 + 40, py0 + 40), (px0 + pw - 40, py0 + 40), (px0 + 40, py0 + ph - 40), (px0 + pw - 40, py0 + ph - 40)):
        fill(ell(sx_, sy_, 13, 13, n=20), BRASS, 1, ink=False); line([(sx_ - 9, sy_ + 4), (sx_ + 9, sy_ - 4)], WOOD_D, 3, 1, ink=False)
    flip = seq(lt, tt, 0.18)
    ang = -0.62 + 1.24 * back(flip, 2.2)
    # labels
    text(F.img, "FAKE", "ob", 96, 300, 700, BRASS if flip < 0.5 else (120, 92, 52), 1.0, ink=False)
    tcol = RED if flip >= 0.5 else (120, 92, 52)
    if flip >= 0.5:
        m2, ox, oy = tmask("TRUE", "ob", 96); gl = cv2.GaussianBlur(m2, (0, 0), 14)
        stamp(F.img, gl, 780 + ox, 700 + oy, (255, 90, 60), 0.8, ink=False)
    text(F.img, "TRUE", "ob", 96, 780, 700, tcol, 1.0, ink=False)
    # toggle: base + lever
    cx, cy = 540, 930
    fill(ell(cx, cy + 10, 92, 92, n=60), WOOD_D, 0.6, ink=False)
    fill(ell(cx, cy, 86, 86, n=60), BRASS, 1, ink=False); fill(ell(cx - 10, cy - 12, 60, 60, n=60), BRASS_L, 0.5, ink=False)
    line(ell(cx, cy, 86, 86, n=60), WOOD_D, 3, 1, closed=True, ink=False)
    L = 230; ex, ey = cx + L * math.sin(ang), cy - L * math.cos(ang)
    nx, ny = math.cos(ang), math.sin(ang)
    lever = [(cx + nx * 20, cy + ny * 20), (ex + nx * 11, ey + ny * 11), (ex - nx * 11, ey - ny * 11), (cx - nx * 20, cy - ny * 20)]
    fill([(p[0] + 10, p[1] + 14) for p in lever], WOOD_D, 0.5, ink=False)
    fill(lever, BRASS, 1, ink=False); line(lever, WOOD_D, 3, 1, closed=True, ink=False)
    fill(ell(ex, ey, 34, 34, n=30), (30, 20, 22), 1, ink=False); fill(ell(ex - 9, ey - 10, 12, 12, n=16), (110, 90, 100), 0.8, ink=False)
    fill(ell(cx, cy, 30, 30, n=30), WOOD_D, 1, ink=False)
    # tiny arc scale
    for k in range(-4, 5):
        a_ = k * 0.16; r0, r1 = 120, 140 if k % 4 else 156
        line([(cx + r0 * math.sin(a_), cy - r0 * math.cos(a_)), (cx + r1 * math.sin(a_), cy - r1 * math.cos(a_))], BRASS, 3, 1, ink=False)
    rstamp("IT'S TRUE!", 92, 540, 1270, RED, lt, tt + 0.05, rot=-6)
    title("FOLLOW FOR MORE", 66, 540, 1440, VIO_D, lt, kw(ln, "follow") - 0.1 if kw(ln, "follow") > 0 else 2.0)

SCN = {"hook": s_hook, "tease": s_tease, "krakatoa": s_krakatoa, "ship": s_ship, "island": s_island,
       "globe": s_globe, "passes": s_passes, "end": s_end}

# ---------------- music ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(119)
BPM = 96; BEAT = 60 / BPM
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def bow(at, notes, d, g):
    x = np.arange(int(d * SR)) / SR; s = np.zeros_like(x)
    for m_ in notes:
        f = mf(m_) * (1 + 0.003 * np.sin(2 * np.pi * 5.2 * x))
        ph = 2 * np.pi * np.cumsum(f) / SR
        s += sum(np.sin(h * ph) / h ** 1.1 for h in range(1, 7))
    env = np.minimum(1, x / 0.25) * np.minimum(1, (d - x) / 0.4)
    place(music, at, (s * env).astype(np.float32), g)
def pluck(at, m_, g=0.04, d=0.5, bright=0.6):
    x = np.arange(int(d * SR)) / SR; f = mf(m_)
    s = (np.sin(2 * np.pi * f * x) + bright * np.sin(4 * np.pi * f * x) * np.exp(-x * 9)) * np.exp(-x * 6) * np.minimum(1, x * 400)
    place(music, at, s.astype(np.float32), g)
def tick(at, g=0.03, f=3000):
    x = np.arange(int(0.04 * SR)) / SR
    s = (rngm.normal(0, 1, len(x)) * 0.6 + np.sin(2 * np.pi * f * x)) * np.exp(-x * 180)
    place(music, at, s.astype(np.float32), g)
def timp(at, g=0.12, f=58):
    x = np.arange(int(1.2 * SR)) / SR
    s = np.sin(2 * np.pi * (f + 30 * np.exp(-x * 15)) * x) * np.exp(-x * 3.5) + rngm.normal(0, 1, len(x)) * np.exp(-x * 40) * 0.15
    place(music, at, s.astype(np.float32), g)
def boom(at, g=0.4, d=2.4, lp=30):
    x = np.arange(int(d * SR)) / SR
    nz = np.convolve(rngm.normal(0, 1, len(x)), np.ones(lp) / lp, mode="same")
    s = np.sin(2 * np.pi * (32 + 50 * np.exp(-x * 8)) * x) * np.exp(-x * 1.6) + nz * np.exp(-x * 2.2) * 2.5
    place(music, at, (s * np.minimum(1, x * 300)).astype(np.float32), g)
CH = [[38, 50, 57, 62], [34, 46, 53, 58], [31, 43, 50, 55], [33, 45, 52, 57]]   # Dm Bb Gm A
ARP = [[62, 65, 69, 65], [58, 62, 65, 62], [55, 58, 62, 58], [57, 61, 64, 61]]
k_ = 0
while k_ * 4 * BEAT < total + 1:
    tb = k_ * 4 * BEAT; bar = k_ % 4
    bow(tb, CH[bar][1:], 4 * BEAT + 0.3, 0.0045)
    pluck(tb, CH[bar][0], 0.09, 1.0, 0.3)
    for j in range(8): pluck(tb + j * BEAT / 2, ARP[bar][j % 4] + (12 if j >= 4 and bar % 2 else 0), 0.012, 0.35, 0.9)
    for j in range(4): tick(tb + j * BEAT, 0.035 if j % 2 == 0 else 0.025, 3200 if j % 2 == 0 else 2400)
    k_ += 1
hook_hit(music, 0.34); boom(0.0, 0.22, 1.6)
for i, ln in enumerate(LINES):
    if i > 0: whoosh(music, ln["_s"], 0.1, 0.35); timp(ln["_s"] + 0.02, 0.07)
kr = SC["krakatoa"]; boom(kr["_s"] + e_time(kr), 0.45, 2.6)
sh_ = SC["ship"]; timp(sh_["_s"] + kw(sh_, "eardrums") - 0.15, 0.12, 80)
isl = SC["island"]; arr_ = isl["_s"] + max(1.0, kw(isl, "away") - 0.1)
for k in range(3): boom(arr_ + 0.05 + k * 0.55, 0.12, 1.0, 120)
gl_ = SC["globe"]
ps = SC["passes"]
for k, bx in enumerate(BUMP_X):
    u = (bx + 28 - 70) / (1010 - 20 - 70)
    timp(ps["_s"] + 0.15 + u * dur(ps) * 0.66, 0.06 * 0.9 ** k, 62)
en = SC["end"]; te_ = en["_s"] + (kw(en, "true") - 0.12 if kw(en, "true") > 0 else 0.8)
tick(te_ + 0.05, 0.25, 900); tick(te_ + 0.09, 0.15, 1800)
for k, m_ in enumerate((62, 66, 69, 74)): pluck(te_ + 0.15 + 0.07 * k, m_, 0.045, 0.8, 0.9)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.45)

# ---------------- captions / progress ----------------
groups = caption_groups(words, 3)
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0] for i in g]; size = 64
    def width(sz): return sum(font("ob", sz).getlength(w_) for w_ in ws) + 22 * (len(ws) - 1)
    while width(size) > 800 and size > 44: size -= 4
    tw = width(size); bw = int(tw + 80); bh = int(size * 1.8)
    x0 = int(540 - bw / 2); y0 = int(CAP_Y - bh / 2)
    F.img = img
    stamp(img, cv2.GaussianBlur(rr_mask(bw, bh, 12), (0, 0), 6), x0 + 6, y0 + 9, (100, 80, 60), 0.35, ink=False)
    m = rr_mask(bw, bh, 12); stamp(img, m, x0, y0, PAPER_L, 1.0, ink=False)
    edge = np.clip(m - cv2.erode(m, np.ones((7, 7), np.uint8)), 0, 1); stamp(img, edge, x0, y0, VIO, 1.0, ink=False)
    line([(x0 + 14, y0 + 12), (x0 + bw - 14, y0 + 12)], BRASS, 2, 0.9, img=img, ink=False)
    line([(x0 + 14, y0 + bh - 12), (x0 + bw - 14, y0 + bh - 12)], BRASS, 2, 0.9, img=img, ink=False)
    x = 540 - tw / 2
    for i, w_ in zip(g, ws):
        wl = font("ob", size).getlength(w_); act = words[i][1] <= t < words[i][2]
        if act: stamp(img, rr_mask(int(wl + 22), int(size * 1.24), 8), int(x - 11), int(CAP_Y - size * 0.64), VIO, 1.0, ink=False)
        text(img, w_, "ob", size, x, CAP_Y + size * 0.02, PAPER_L if act else INKD, anchor="lm", ink=False)
        x += wl + 22

def progress(img, t):
    pr = min(1.0, t / total); y0 = 1860; F.img = img
    stamp(img, rr_mask(880, 14, 7), 100, y0 - 7, WOOD_D, 1.0, ink=False)
    stamp(img, rr_mask(872, 6, 3), 104, y0 - 3, (80, 60, 40), 1.0, ink=False)
    px = int(104 + 872 * pr)
    if px > 110: stamp(img, rr_mask(px - 104, 6, 3), 104, y0 - 3, (170, 110, 230), 1.0, ink=False)
    fill([(px, y0 + 2), (px - 12, y0 - 26), (px + 12, y0 - 26)], BRASS_L, 1.0, img=img, ink=False)
    line([(px, y0 + 2), (px - 12, y0 - 26), (px + 12, y0 - 26), (px, y0 + 2)], WOOD_D, 2, 1.0, img=img, ink=False)

# ---------------- frame ----------------
def scene_img(ln, lt, t):
    F.t = t; F.img = paper_bg(t)
    SCN[ln["scene"]["type"]](lt, t, ln)
    return F.img

def shake_of(t):
    kr = SC["krakatoa"]; te = kr["_s"] + e_time(kr)
    s = 0.0
    if 0 <= t - te < 0.8: s = 16 * math.exp(-(t - te) * 5)
    if t < 0.35: s = max(s, 12 * (1 - t / 0.35))
    return s
TR = 0.34
def frame_img(t, fi):
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    img = scene_img(ln, lt, t)
    if i > 0 and lt < TR:
        u = ease(lt / TR); prev = LINES[i - 1]
        old = scene_img(prev, prev["_se"] - prev["_s"] + lt, t)
        off = int(W * u)
        comp = np.empty_like(img)
        comp[:, :W - off] = old[:, off:]; comp[:, W - off:] = img[:, :off]
        k = 1 + int(70 * math.sin(math.pi * u))
        if k > 1: comp = cv2.blur(comp, (k, 1))
        if 0 < off < W:
            x = W - off; comp[:, max(0, x - 14):x] *= np.linspace(1, 0.7, min(14, x))[None, :, None]
        img = comp
    s = shake_of(t)
    if s > 0.5:
        dx, dy = s * math.sin(t * 91), s * math.cos(t * 73)
        img = cv2.warpAffine(img, np.float32([[1, 0, dx], [0, 1, dy]]), (W, H), borderMode=cv2.BORDER_REFLECT)
    img *= DRUM
    img[:] = img * (1 - CASE_SH[..., None])
    a = CASE_A[..., None]; img[:] = img * (1 - a) + CASE * a
    caption(img, t)
    progress(img, t)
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
