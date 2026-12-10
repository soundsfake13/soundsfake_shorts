"""Day 72 — SATIRICAL-PRINT style (Napoleon wasn't short).
A hand-coloured satirical etching of around 1800, but original:
- full-bleed cream laid paper (chain + laid lines, mottling, foxing) with an embossed copper PLATE MARK and a
  faint plate tone inside it;
- everything is drawn as ETCHED INK: wobbly lines that 'boil' at 8 fps, shading by engraved HATCHING (single,
  cross, triple; procedurally wobbled line screens), text in IM Fell English (roman / italic / small caps);
- HAND-COLOURING: transparent watercolour washes (Prussian blue, vermilion, ochre, sage) laid over the lines,
  slightly off-register, with granulation and darker dried edges, composited as multiply;
- figures are generic etched mannequins (no likeness): blank faces with dot eyes; the hero is only a bicorne hat
  and a blue coat; the caricature is a tiny figure under an enormous hat with a speech balloon;
- scene cuts are a PRESS ROLLER pass: the new impression is pulled from the top down behind a dark roller;
- captions sit on an engraved title-plate label; ending: an engraved brass lever slides FAKE -> TRUE.
Music: original harpsichord minuet (Karplus-Strong plucks), fife on the tease, comic slide on the cartoon.
Usage: python3 engine/styles/day72_satire.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

_F = {}
def F(kind, s):
    k = (kind, int(s))
    if k not in _F:
        name = {"rm": "IMFeENrm28P.ttf", "it": "IMFeENit28P.ttf", "sc": "IMFeENsc28P.ttf",
                "cap": "OldStandard-Bold.ttf"}[kind]
        _F[k] = ImageFont.truetype(f"{FONTS}/{name}", int(s))
    return _F[k]

C = lambda *v: np.array(v, np.float32)
INKC = C(36, 26, 22)
BLUE = (70, 98, 156); RED = (200, 66, 46); OCHRE = (222, 178, 84); SAGE = (128, 150, 104)
FLESH = (238, 200, 170); GREY = (150, 150, 150); BROWN = (156, 112, 74)

def fbm(h, w, seed, octaves=4, base=32):
    r = np.random.default_rng(seed); out = np.zeros((h, w), np.float32); amp = 1.0
    for o in range(octaves):
        s = max(2, base >> o)
        n = r.normal(0, 1, (h // s + 2, w // s + 2)).astype(np.float32)
        out += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) * amp; amp *= 0.5
    return out / 1.6

# ---------- paper ----------
PM = 34   # plate-mark inset
def make_paper():
    img = np.ones((H, W, 3), np.float32) * C(240, 228, 200)
    n1 = fbm(H, W, 1, 5, 160); n2 = fbm(H, W, 2, 3, 8)
    img *= (1 + 0.03 * n1[..., None] + 0.012 * n2[..., None])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img *= (1 - 0.018 * (np.sin(yy * 2.1) * 0.5 + 0.5))[..., None]          # laid lines
    chain = np.exp(-(((xx + 40) % 128) - 64) ** 2 / 6.0)
    img *= (1 - 0.03 * chain)[..., None]
    r = np.random.default_rng(5)
    fox = np.zeros((H, W), np.float32)
    for _ in range(26):
        cv2.circle(fox, (int(r.uniform(0, W)), int(r.uniform(0, H))), int(r.uniform(2, 9)), r.uniform(0.3, 1), -1)
    fox = cv2.GaussianBlur(fox, (0, 0), 3)
    img = img * (1 - 0.25 * fox[..., None]) + C(170, 120, 70) * 0.25 * fox[..., None]
    vig = 1 - 0.08 * ((((xx - W / 2) / W) ** 2 + ((yy - H / 2) / H) ** 2) * 3)
    img *= vig[..., None]
    # plate tone + embossed plate mark
    inside = np.zeros((H, W), np.float32); cv2.rectangle(inside, (PM, PM), (W - PM, H - PM), 1.0, -1)
    img *= (1 - 0.035 * inside)[..., None]
    edge = np.zeros((H, W), np.float32); cv2.rectangle(edge, (PM, PM), (W - PM, H - PM), 1.0, 2)
    sh = cv2.GaussianBlur(edge, (0, 0), 2.5)
    hi = np.roll(np.roll(sh, -3, 0), -3, 1)
    img *= (1 - 0.22 * sh)[..., None]; img += (hi * 18)[..., None]
    return img
PAPER = make_paper()
GRAN = (1 + 0.28 * np.clip(fbm(H, W, 11, 3, 6), -1.5, 1.5) + 0.12 * fbm(H, W, 12, 2, 60)).astype(np.float32)

# ---------- hatch screens (3 boil variants each) ----------
def screen(angle, sp, lw, seed):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    warp = fbm(H // 4, W // 4, seed, 3, 40); warp = cv2.resize(warp, (W, H))
    a = math.radians(angle)
    d = xx * math.cos(a) + yy * math.sin(a) + warp * 2.2
    dist = np.abs(((d / sp) % 1.0) - 0.5) * sp            # distance to the line *between* centres
    dist = sp / 2 - dist                                  # distance to line centre
    wv = lw * (0.75 + 0.35 * (fbm(H // 8, W // 8, seed + 50, 2, 30)[..., None][..., 0]))
    wv = cv2.resize(wv, (W, H))
    return np.clip((wv / 2 + 0.6 - dist) / 1.2, 0, 1).astype(np.float32)
SCR = {k: [screen(ang, 11, 2.3, 100 * i + j) for j in range(3)]
       for i, (k, ang) in enumerate((("a", 45), ("b", -45), ("c", 0)))}

# ---------- plate drawing ----------
BOIL = 0; SEEDC = [0]
class Plate:
    def __init__(self):
        self.ink = np.zeros((H, W), np.float32)
        self.h = {k: np.zeros((H, W), np.float32) for k in "abc"}
        self.wash = {}
    def jit(self, pts, amp=1.3):
        SEEDC[0] += 1
        r = np.random.default_rng(SEEDC[0] * 13 + BOIL)
        p = np.asarray(pts, np.float32)
        return (p + r.normal(0, amp, p.shape)).astype(np.int32)
    def line(self, p0, p1, w=4, a=1.0, n=6):
        pts = [(p0[0] + (p1[0] - p0[0]) * u, p0[1] + (p1[1] - p0[1]) * u) for u in np.linspace(0, 1, n)]
        cv2.polylines(self.ink, [self.jit(pts, 0.9)], False, a, max(1, int(w)), cv2.LINE_AA)
    def poly(self, pts, w=4, closed=True, a=1.0, amp=1.0):
        cv2.polylines(self.ink, [self.jit(pts, amp)], closed, a, max(1, int(w)), cv2.LINE_AA)
    def fill(self, pts, a=1.0, target=None):
        cv2.fillPoly(self.ink if target is None else target, [self.jit(pts, 0.8)], a, cv2.LINE_AA)
    def hatch(self, pts, kinds="a", a=1.0):
        m = np.zeros((H, W), np.float32); cv2.fillPoly(m, [self.jit(pts, 0.8)], a, cv2.LINE_AA)
        for k in kinds: self.h[k] = np.maximum(self.h[k], m)
    def hatch_mask(self, m, kinds="a"):
        for k in kinds: self.h[k] = np.maximum(self.h[k], m)
    def wm(self, col):
        if col not in self.wash: self.wash[col] = np.zeros((H, W), np.float32)
        return self.wash[col]
    def wpoly(self, col, pts, a=1.0, off=(5, 4)):
        p = np.asarray(pts, np.float32) + np.array(off, np.float32)
        cv2.fillPoly(self.wm(col), [p.astype(np.int32)], a, cv2.LINE_AA)
    def wcircle(self, col, c, r, a=1.0):
        cv2.circle(self.wm(col), (int(c[0] + 4), int(c[1] + 3)), int(r), a, -1, cv2.LINE_AA)
    def wrect(self, col, x0, y0, x1, y1, a=1.0):
        self.wpoly(col, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], a, (0, 0))
    def circle(self, c, r, w=4, a=1.0, fill=False):
        pts = [(c[0] + math.cos(u) * r, c[1] + math.sin(u) * r) for u in np.linspace(0, 2 * math.pi, 40)]
        if fill: self.fill(pts, a)
        else: self.poly(pts, w, True, a)
    # --- text ---
    def text(self, s, kind, size, cx, y, a=1.0, target=None, reveal=1.0, maxw=W - 150, scale=1.0, anchor="c"):
        arr = text_arr(s, kind, size, maxw)
        if scale != 1.0:
            arr = cv2.resize(arr, (max(1, int(arr.shape[1] * scale)), max(1, int(arr.shape[0] * scale))), interpolation=cv2.INTER_LINEAR)
        h_, w_ = arr.shape
        if reveal < 1.0:
            arr = arr.copy(); arr[:, int(w_ * max(0, reveal)):] = 0
        x0 = int(cx - w_ / 2) if anchor == "c" else int(cx)
        y0 = int(y - (h_ / 2 if scale != 1.0 else 0)) if anchor == "c" else int(y)
        tgt = self.ink if target is None else self.wm(target)
        paste(tgt, arr * a, x0, y0)
        return w_, h_
    def compose(self):
        img = PAPER.copy()
        for col, m in self.wash.items():
            if m.max() <= 0: continue
            b = cv2.GaussianBlur(m, (0, 0), 2.6)
            edge = np.clip(b - cv2.GaussianBlur(b, (0, 0), 7), 0, 1) * 1.4
            al = np.clip((b * 0.62 + edge * 0.5) * GRAN, 0, 0.95)[..., None]
            img = img * (1 - al * (1 - C(*col) / 255))
        tot = self.ink.copy()
        for k, sc_ in (("a", 0.92), ("b", 0.92), ("c", 0.8)):
            if self.h[k].max() > 0: tot = np.maximum(tot, self.h[k] * SCR[k][BOIL] * sc_)
        tot = np.clip(tot, 0, 1)[..., None]
        return img * (1 - tot) + INKC * tot

_T = {}
def text_arr(s, kind, size, maxw):
    key = (s, kind, size, maxw)
    if key not in _T:
        f = F(kind, size)
        while f.getlength(s) > maxw and size > 24: size -= 4; f = F(kind, size)
        bb = f.getbbox(s); w_, h_ = bb[2] + 8, int(size * 1.35)
        im = Image.new("L", (w_, h_), 0); ImageDraw.Draw(im).text((4, 0), s, font=f, fill=255)
        a = np.asarray(im, np.float32) / 255
        ys = np.where(a.max(1) > 0)[0]
        _T[key] = a[max(0, ys[0] - 2): ys[-1] + 3] if len(ys) else a
    return _T[key]

def paste(tgt, arr, x0, y0):
    h_, w_ = arr.shape
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w_), min(H, y0 + h_)
    if xb <= xa or yb <= ya: return
    tgt[ya:yb, xa:xb] = np.maximum(tgt[ya:yb, xa:xb], arr[ya - y0:yb - y0, xa - x0:xb - x0])

# ---------- figures ----------
def figure(p, cx, by, h, coat=BLUE, hat="bicorne", hat_k=1.0, face=True, arms="down", legs=0.0, breeches=True):
    r = h * 0.062
    hy = by - h + r * 1.12                       # head centre
    ys = by - h + 2.7 * r; sw = 1.95 * r
    ylg = by - 0.46 * h
    # legs
    for s in (-1, 1):
        lx = cx + s * 0.62 * r + s * legs * r
        leg = [(lx - 0.42 * r, ylg), (lx + 0.42 * r, ylg), (lx + 0.36 * r, by - 0.22 * h), (lx - 0.36 * r, by - 0.22 * h)]
        p.poly(leg, max(2, r * 0.12))
        if breeches: p.wpoly(OCHRE if coat != BLUE else (236, 230, 214), leg, 0.5)
        boot = [(lx - 0.42 * r, by - 0.24 * h), (lx + 0.42 * r, by - 0.24 * h), (lx + 0.45 * r, by - r * 0.35),
                (lx + s * 0.9 * r + 0.3 * r, by - r * 0.3), (lx + s * 0.9 * r + 0.3 * r, by), (lx - 0.5 * r, by)]
        p.fill(boot, 1.0)
    # coat
    coat_pts = [(cx - sw, ys), (cx + sw, ys), (cx + 1.65 * r, ys + 3.0 * r), (cx + 2.1 * r, by - 0.42 * h),
                (cx + 0.25 * r, by - 0.47 * h), (cx - 0.25 * r, by - 0.47 * h), (cx - 2.1 * r, by - 0.42 * h), (cx - 1.65 * r, ys + 3.0 * r)]
    p.poly(coat_pts, max(2, r * 0.14)); p.wpoly(coat, coat_pts, 0.9)
    p.hatch([(cx + 0.4 * r, ys + 0.3 * r), (cx + sw, ys), (cx + 1.65 * r, ys + 3.0 * r), (cx + 2.1 * r, by - 0.42 * h), (cx + 0.6 * r, by - 0.46 * h)], "a")
    p.line((cx, ys + 0.2 * r), (cx, by - 0.47 * h), max(2, r * 0.1))
    for k in range(4): p.circle((cx + 0.35 * r, ys + (0.9 + k * 0.75) * r), max(2, r * 0.1), fill=True)
    # lapels
    p.poly([(cx - 0.9 * r, ys), (cx, ys + 1.4 * r), (cx + 0.9 * r, ys)], max(2, r * 0.1), False)
    # arms
    for s in (-1, 1):
        if arms == "up":
            hand = (cx + s * 2.8 * r, ys - 2.0 * r)
        elif arms == "hips":
            hand = (cx + s * 1.5 * r, ys + 3.2 * r)
        else:
            hand = (cx + s * 2.15 * r, ys + 4.6 * r)
        sh_ = (cx + s * sw * 0.95, ys + 0.3 * r)
        if arms == "hips":
            elb = (cx + s * 3.0 * r, ys + 2.0 * r)
            for a0, a1 in ((sh_, elb), (elb, hand)):
                p.line(a0, a1, max(3, r * 0.55)); p.line(a0, a1, max(2, r * 0.35), a=0.0)
        else:
            p.line(sh_, hand, max(3, r * 0.62)); p.line(sh_, hand, max(2, r * 0.42), a=0.0)
            ux, uy = hand[0] - sh_[0], hand[1] - sh_[1]; L_ = math.hypot(ux, uy) or 1; nx, ny = -uy / L_ * r * 0.3, ux / L_ * r * 0.3
            sl = [(sh_[0] + nx, sh_[1] + ny), (hand[0] + nx, hand[1] + ny), (hand[0] - nx, hand[1] - ny), (sh_[0] - nx, sh_[1] - ny)]
            p.wpoly(coat, sl, 0.9); p.hatch(sl, "b", 0.8)
        p.circle(hand, r * 0.32, fill=False, w=max(2, r * 0.08))
    # head
    hp = [(cx + math.cos(u) * r, hy + math.sin(u) * r * 1.15) for u in np.linspace(0, 2 * math.pi, 36)]
    p.poly(hp, max(2, r * 0.1)); p.wpoly(FLESH, hp, 0.55, (2, 2))
    if face:
        for s in (-1, 1): p.circle((cx + s * 0.38 * r, hy - 0.05 * r), max(1.5, r * 0.09), fill=True)
        p.line((cx, hy + 0.05 * r), (cx + 0.12 * r, hy + 0.35 * r), max(1, r * 0.07))
    # hats
    k = hat_k
    if hat == "bicorne":
        top = hy - r * 0.55; wdt = 2.7 * r * k; ht = 1.9 * r * k
        pts = [(cx + wdt * math.cos(u), top - ht * math.sin(u) ** 0.8) for u in np.linspace(0, math.pi, 30)]
        pts += [(cx - wdt * 0.92, top + 0.2 * r * k), (cx, top + 0.05 * r * k), (cx + wdt * 0.92, top + 0.2 * r * k)]
        p.poly(pts, max(2, r * 0.13 * min(k, 1.6))); p.hatch(pts, "abc"); p.wpoly((48, 46, 58), pts, 1.0)
        cc = (cx - 0.9 * r * k, top - 0.9 * r * k)
        p.wcircle(RED, cc, 0.55 * r * k); p.wcircle(BLUE, cc, 0.32 * r * k)
        p.circle(cc, 0.55 * r * k, w=max(2, r * 0.08 * k))
    elif hat == "tricorne":
        top = hy - r * 0.6
        pts = [(cx - 1.8 * r, top + 0.2 * r), (cx - 1.1 * r, top - 1.2 * r), (cx + 1.1 * r, top - 1.2 * r), (cx + 1.8 * r, top + 0.2 * r), (cx, top - 0.2 * r)]
        p.poly(pts, max(2, r * 0.12)); p.hatch(pts, "ab")
    elif hat == "bear":     # tall grenadier fur cap
        top = hy - r * 0.5
        pts = [(cx - 1.25 * r, top + 0.2 * r), (cx - 1.4 * r, top - 2.6 * r), (cx, top - 3.2 * r), (cx + 1.4 * r, top - 2.6 * r), (cx + 1.25 * r, top + 0.2 * r)]
        p.poly(pts, max(2, r * 0.12)); p.hatch(pts, "abc")
    else:
        hair = [(cx - 1.05 * r, hy - 0.1 * r), (cx - 0.9 * r, hy - 1.0 * r), (cx, hy - 1.25 * r), (cx + 0.9 * r, hy - 1.0 * r), (cx + 1.05 * r, hy - 0.1 * r)]
        p.poly(hair, max(2, r * 0.1), False); p.hatch(hair + [(cx, hy - 0.6 * r)], "c")

def ground(p, x0, x1, y):
    p.line((x0, y), (x1, y), 4)
    p.hatch([(x0, y), (x1, y), (x1 - 30, y + 36), (x0 + 30, y + 36)], "c")

def frame_rule(p, x0, y0, x1, y1, w=5):
    p.poly([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], w, amp=0.6)
    p.poly([(x0 + 14, y0 + 14), (x1 - 14, y0 + 14), (x1 - 14, y1 - 14), (x0 + 14, y1 - 14)], 2, amp=0.6)

def stamp(p, s, cx, cy, size, rot=-10, u=1.0, col=RED):
    """red ink stamp that slams in (scale 1.6 -> 1)."""
    if u <= 0: return
    sc = 1 + 0.6 * (1 - eout(u))
    f = F("sc", int(size)); w_ = f.getlength(s)
    lay = Image.new("L", (int(w_ + 110), int(size * 1.6 + 60)), 0); d = ImageDraw.Draw(lay)
    d.rectangle([18, 18, lay.width - 18, lay.height - 18], outline=255, width=8)
    d.text(((lay.width - w_) / 2, 26), s, font=f, fill=255)
    lay = lay.rotate(rot, resample=Image.BICUBIC, expand=True)
    a = np.asarray(lay, np.float32) / 255
    rr = np.random.default_rng(len(s)); a *= np.clip(1 - 0.55 * (rr.random(a.shape) > 0.9), 0, 1)
    if sc != 1: a = cv2.resize(a, (int(a.shape[1] * sc), int(a.shape[0] * sc)))
    paste(p.wm(col), a * min(1.0, u * 3) * 1.6, int(cx - a.shape[1] / 2), int(cy - a.shape[0] / 2))

def balloon(p, cx, cy, rw, rh, tail, s, size=70, u=1.0):
    if u <= 0: return
    k = eout(u)
    pts = [(cx + math.cos(a) * rw * k * (1 + 0.04 * math.sin(a * 5)), cy + math.sin(a) * rh * k) for a in np.linspace(0, 2 * math.pi, 50)]
    m = np.zeros((H, W), np.float32); cv2.fillPoly(m, [np.array(pts, np.int32)], 1.0, cv2.LINE_AA)
    tp = [(cx - rw * 0.25 * k, cy + rh * 0.7 * k), tail, (cx + rw * 0.05 * k, cy + rh * 0.8 * k)]
    cv2.fillPoly(m, [np.array(tp, np.int32)], 1.0, cv2.LINE_AA)
    p.poly(pts, 4); p.poly(tp, 4, closed=False)
    p.ink *= (1 - cv2.erode(m, np.ones((7, 7), np.uint8)) * 0.0)
    if k > 0.6: p.text(s, "it", size, cx, cy - size * 0.55)

# ---------- scale for height scenes ----------
PXCM = 5.0; BY = 1440
def ycm(cm): return BY - cm * PXCM

def chart(p, x, cm_top=190, u=1.0, side="l"):
    """engraved height scale: feet/inch ticks left, cm right."""
    y0 = ycm(cm_top * u + 0 * (1 - u))
    p.line((x, BY), (x, ycm(140) - (ycm(140) - ycm(cm_top)) * u), 4)
    for inch in range(55, 76):
        cm = inch * 2.54
        if cm > 140 + (cm_top - 140) * u or cm < 140: continue
        y = ycm(cm); L = 34 if inch % 12 == 0 else (20 if inch % 6 == 0 else 12)
        p.line((x - L, y), (x, y), 3 if inch % 12 == 0 else 2, n=2)
        if inch % 12 == 0: p.text(f"{inch // 12} ft", "it", 44, x - 92, y - 24)
        elif inch % 6 == 0: p.text(f"{inch // 12}' {inch % 12}\"", "it", 30, x - 70, y - 15)
    for cm in range(140, int(cm_top) + 1, 5):
        if cm > 140 + (cm_top - 140) * u: continue
        y = ycm(cm); L = 26 if cm % 10 == 0 else 12
        p.line((x, y), (x + L, y), 2, n=2)
        if cm % 10 == 0: p.text(f"{cm}", "rm", 32, x + 60, y - 16)

def title(p, lines, y=128, sizes=(140, 120), kinds=("sc", "it"), red=(), lt=9.0, slam=True):
    for i, s in enumerate(lines):
        size = sizes[min(i, len(sizes) - 1)]; kind = kinds[min(i, len(kinds) - 1)]
        u = (lt - i * 0.12) / 0.3 if slam else 1.0
        if u <= 0: continue
        sc = 1 + 0.35 * (1 - eout(u))
        p.text(s, kind, size, W / 2, y + size * 0.55, scale=sc, maxw=W - 140)
        if i in red:
            w_ = text_arr(s, kind, size, W - 140).shape[1]
            p.wrect(RED, W / 2 - w_ / 2 - 10, y + size * 0.62, W / 2 + w_ / 2 + 10, y + size * 0.92, 0.9)
        y += size * 1.08
    return y

# ---------- scenes ----------
def hook(p, lt, dur):
    title(p, ["NAPOLEON", "wasn't short."], 110, (150, 140), ("sc", "it"), red=(1,), slam=False)
    ground(p, 120, 960, BY)
    chart(p, 250)
    figure(p, 560, BY, 168 * PXCM)
    yh = ycm(168)
    p.line((262, yh), (800, yh), 5); p.line((262, yh - 10), (262, yh + 10), 4)
    p.wrect(OCHRE, 640, yh - 72, 960, yh - 8, 0.9)
    p.poly([(640, yh - 72), (960, yh - 72), (960, yh - 8), (640, yh - 8)], 3)
    p.text("1.68 m", "sc", 54, 800, yh - 70)
    u = (lt - 0.55) / 0.25
    stamp(p, "MYTH", 830, ycm(120), 92, -12, u)

def tease(p, lt, dur):
    title(p, ["So why the", "short story?"], 110, (120, 130), ("it", "sc"), red=(1,), lt=lt)
    sway = math.sin(lt * 2.4) * 0.035 * math.exp(-lt * 0.6)
    cx, cy, fw, fh = W / 2, 980, 330, 330
    pin = (cx, 470)
    def R(x, y):
        dx, dy = x - pin[0], y - pin[1]
        return (pin[0] + dx * math.cos(sway) - dy * math.sin(sway), pin[1] + dx * math.sin(sway) + dy * math.cos(sway))
    p.line(pin, R(cx - 200, cy - fh), 3); p.line(pin, R(cx + 200, cy - fh), 3)
    p.circle(pin, 12, fill=True)
    outer = [R(cx - fw, cy - fh), R(cx + fw, cy - fh), R(cx + fw, cy + fh), R(cx - fw, cy + fh)]
    inner = [R(cx - fw + 46, cy - fh + 46), R(cx + fw - 46, cy - fh + 46), R(cx + fw - 46, cy + fh - 46), R(cx - fw + 46, cy + fh - 46)]
    p.poly(outer, 6); p.poly(inner, 4); p.wpoly(OCHRE, outer, 0.95); p.wpoly((250, 246, 236), inner, 1.0, (0, 0))
    p.hatch(inner, "ab", 1.0)
    for a in (0, 1, 2, 3):   # corner rosettes
        c = R(cx + (fw - 23) * (1 if a in (1, 2) else -1), cy + (fh - 23) * (1 if a in (2, 3) else -1)); p.circle(c, 12, 3)
    # big question mark scratched in, revealed
    m = np.zeros((H, W), np.float32)
    q = text_arr("?", "it", 520, 800)
    paste(m, q, int(cx - q.shape[1] / 2), int(cy - q.shape[0] / 2 - 10))
    p.h["a"] *= (1 - cv2.dilate(m, np.ones((15, 15), np.uint8)) * min(1, lt / 0.4))
    p.h["b"] *= (1 - cv2.dilate(m, np.ones((15, 15), np.uint8)) * min(1, lt / 0.4))
    plate_y = cy + fh + 60
    p.poly([(cx - 260, plate_y), (cx + 260, plate_y), (cx + 260, plate_y + 90), (cx - 260, plate_y + 90)], 3)
    p.text("A CARTOON · c. 1803", "sc", 46, cx, plate_y + 22)
    stamp(p, "WAIT FOR IT", cx + 120, cy + fh - 120, 64, -8, (lt - 1.0) / 0.25)

def measure(p, lt, dur):
    ground(p, 120, 960, BY)
    chart(p, 250, 190, min(1.0, 0.4 + lt / 0.6))
    figure(p, 580, BY, 168 * PXCM)
    # head-board drops onto the head
    u = eout(lt / 0.8)
    yh = ycm(168) - (1 - u) * 260
    p.line((262, yh), (860, yh), 7); p.hatch([(262, yh - 18), (860, yh - 18), (860, yh), (262, yh)], "c")
    cm = int(round(168 * u))
    p.wrect(OCHRE, 600, 120, 1000, 360, 0.95)
    p.poly([(600, 120), (1000, 120), (1000, 360), (600, 360)], 4); p.poly([(612, 132), (988, 132), (988, 348), (612, 348)], 2)
    p.text(f"{cm} cm", "sc", 110, 800, 150)
    p.text("5 ft 6 – 5 ft 7 in", "it", 54, 800, 272, a=min(1, max(0, (lt - 0.8) / 0.3)))
    p.text("measured", "it", 66, 300, 160); p.text("at his death", "it", 58, 300, 250)

def lineup(p, lt, dur):
    title(p, ["Average", "for his day"], 96, (120, 104), ("sc", "it"), red=(1,), lt=lt)
    ground(p, 70, 1010, BY)
    hs = [(164, None, SAGE, "tricorne"), (161, None, BROWN, "none"), (168, None, BLUE, "bicorne"), (166, None, OCHRE, "tricorne"), (163, None, (150, 90, 90), "none")]
    xs = [150, 330, 540, 750, 930]
    for i, ((cm, _, col, hat), x) in enumerate(zip(hs, xs)):
        u = eout((lt - i * 0.12) / 0.35)
        if u <= 0: continue
        by = BY + (1 - u) * 60
        figure(p, x, by, cm * PXCM * 0.86 * u + 1, coat=col, hat=hat)
    ya = BY - 165 * PXCM * 0.86
    rev = min(1.0, max(0.0, (lt - 0.7) / 0.6))
    if rev > 0:
        x1 = 70 + (1010 - 70) * rev
        for x in np.arange(70, x1, 34): p.line((x, ya), (min(x1, x + 20), ya), 4, n=2)
        p.wrect(RED, 70, ya - 8, x1, ya + 8, 0.7)
    if rev >= 1:
        p.text("average Frenchman: about 1.65 m", "it", 52, W / 2, 520, reveal=min(1, (lt - 1.3) / 0.4))
        p.line((W / 2 + 300, 580), (990, ya - 6), 3)
    yn = BY - 168 * PXCM * 0.86
    if lt > 1.6:
        p.line((540, yn - 30), (540, yn - 120), 4); p.poly([(525, yn - 50), (540, yn - 25), (555, yn - 50)], 4, False)

def inches(p, lt, dur):
    title(p, ["One inch", "isn't one inch"], 96, (120, 104), ("sc", "it"), red=(1,), lt=lt)
    k = 300  # px per cm
    rows = [("FRENCH  pouce", 2.707, BLUE, 640), ("ENGLISH  inch", 2.54, RED, 980)]
    for i, (lab, cm, col, y) in enumerate(rows):
        u = eout((lt - 0.25 - i * 0.35) / 0.6)
        if u <= 0: continue
        x0 = 110; x1 = x0 + cm * k * u
        p.text(lab, "sc", 56, x0, y - 110, anchor="l")
        box = [(x0, y), (x1, y), (x1, y + 120), (x0, y + 120)]
        p.poly(box, 5); p.wpoly(col, box, 0.95); p.hatch(box, "c", 0.55)
        for mm in range(0, int(cm * 10 * u) + 1):
            xx = x0 + mm * k / 10; L = 60 if mm % 10 == 0 else (40 if mm % 5 == 0 else 24)
            p.line((xx, y), (xx, y + L), 3, n=2)
        if u > 0.95: p.text(f"{cm:.2f} cm", "it", 60, x0 + cm * k - 140, y - 104, anchor="c")
    if lt > 1.5:
        xa, xb = 110 + 2.54 * k, 110 + 2.707 * k
        p.line((xa, 1130), (xa, 600), 3); p.line((xb, 1130), (xb, 600), 3)
        p.text("about 7 % longer", "sc", 72, W / 2, 1250, scale=1 + 0.3 * (1 - eout((lt - 1.5) / 0.25)))
    p.text("(drawn enlarged)", "it", 40, W / 2, 1380)

def card(p, x0, y0, x1, y1, col=None):
    pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    sh = [(x0 + 14, y1), (x1 + 14, y1), (x1 + 14, y0 + 14), (x1, y0 + 14), (x1, y1)]
    p.hatch([(x0 + 14, y1), (x1 + 14, y1), (x1 + 14, y1 + 16), (x0 + 14, y1 + 16)], "ab")
    p.hatch([(x1, y0 + 14), (x1 + 14, y0 + 14), (x1 + 14, y1 + 16), (x1, y1 + 16)], "ab")
    p.poly(pts, 4)
    if col: p.wpoly(col, pts, 0.6, (0, 0))

def ledger(p, lt, dur):
    title(p, ["Lost in", "translation"], 96, (120, 112), ("sc", "it"), red=(1,), lt=lt)
    card(p, 110, 520, 970, 820, (236, 224, 190))
    p.text("En France :", "it", 50, 150, 548, anchor="l")
    p.text("5 pieds 2 pouces", "it", 96, W / 2, 640, reveal=min(1, lt / 0.6), anchor="c")
    u = eout((lt - 0.7) / 0.4)
    if u > 0:
        p.line((W / 2, 840), (W / 2, 840 + 110 * u), 6)
        if u > 0.9: p.poly([(W / 2 - 22, 925), (W / 2, 955), (W / 2 + 22, 925)], 6, False)
    if lt > 0.9:
        card(p, 110, 980, 970, 1280, (236, 224, 190))
        p.text("In England :", "it", 50, 150, 1008, anchor="l")
        p.text("“5 foot 2” ?!", "it", 104, W / 2, 1100, reveal=min(1, (lt - 0.9) / 0.5), anchor="c")
    stamp(p, "TINY!", 860, 1040, 64, 10, (lt - 1.6) / 0.25)
    if lt > 2.1: p.text("really about 5 ft 6 in", "sc", 58, W / 2, 1360, reveal=min(1, (lt - 2.1) / 0.4))

def boney(p, lt, dur):
    # caricature print inside a ruled border with an engraved title
    frame_rule(p, 80, 96, 1000, 1470)
    p.text("LITTLE BONEY", "sc", 112, W / 2, 200, scale=1 + 0.3 * (1 - eout(lt / 0.3)), maxw=760)
    p.text("after the British cartoons, c. 1803", "it", 42, W / 2, 290)
    ground(p, 110, 970, 1400)
    # two towering, generic onlookers
    figure(p, 240, 1400, 1000 * 0.86, coat=SAGE, hat="bear", face=True, arms="down")
    figure(p, 860, 1400, 1000 * 0.86, coat=BROWN, hat="tricorne", face=True, arms="down")
    # tiny stomping figure under an enormous hat
    hop = abs(math.sin(lt * 7.0)) * 40
    figure(p, 545, 1400 - hop, 230, coat=BLUE, hat="bicorne", hat_k=2.4, arms="up", legs=0.4 if int(lt * 7 / math.pi) % 2 else -0.2)
    balloon(p, 560, 930, 150, 84, (548, 1120), "Grrr!!", 78, (lt - 0.35) / 0.3)
    stamp(p, "IT STUCK", W / 2, 640, 96, -8, (lt - (dur * 0.62)) / 0.25)

def end(p, lt, dur):
    click = spec["lines"][-1]["scene"].get("click_at", 0.5)
    title(p, ["Sounds fake?"], 150, (130,), ("it",), lt=9)
    cx, cy = W / 2, 820
    # engraved brass lever plate
    plate = [(130, cy - 170), (950, cy - 170), (950, cy + 170), (130, cy + 170)]
    p.poly(plate, 6); p.poly([(146, cy - 154), (934, cy - 154), (934, cy + 154), (146, cy + 154)], 2)
    p.wpoly(OCHRE, plate, 0.7, (0, 0))
    for sx in (160, 920):
        for sy in (cy - 140, cy + 140): p.circle((sx, sy), 9, 3); p.line((sx - 7, sy), (sx + 7, sy), 2, n=2)
    slot = [(250, cy - 22), (830, cy - 22), (830, cy + 22), (250, cy + 22)]
    p.fill(slot, 1.0)
    u = ease((lt - click) / 0.3)
    kx = 300 + 480 * u
    p.text("FAKE", "sc", 96, 300, cy - 150 + 6, a=1.0 - 0.6 * u)
    p.text("TRUE", "sc", 96, 780, cy - 150 + 6)
    if u > 0.98: p.text("TRUE", "sc", 96, 780, cy - 150 + 6, target=RED); p.wrect(RED, 700, cy - 56, 860, cy - 48, 1.0)
    # knob on a lever
    p.line((kx, cy), (kx + (u - 0.5) * 60, cy + 110), 14)
    p.circle((kx + (u - 0.5) * 60, cy + 120), 46, 5); p.wcircle(RED if u > 0.98 else OCHRE, (kx + (u - 0.5) * 60, cy + 120), 46, 1.0)
    p.hatch([(kx + (u - 0.5) * 60 + 46 * math.cos(a), cy + 120 + 46 * math.sin(a)) for a in np.linspace(-0.6, 2.2, 20)], "a")
    if u > 0.98:
        title(p, ["It's true."], 1060, (150,), ("sc",), red=(0,), lt=(lt - click - 0.3))
        for s in (-1, 1):   # laurel branches curving up around the title
            stem = [(W / 2 + s * (330 + 60 * math.sin(a)), 1250 - 200 * (1 - math.cos(a)) - 40 * a) for a in np.linspace(0, 1.3, 12)]
            p.poly(stem, 4, closed=False)
            for j in range(1, 11):
                bx, by = stem[j]; a0 = math.atan2(stem[j][1] - stem[j - 1][1], stem[j][0] - stem[j - 1][0])
                for side in (-1, 1):
                    aa = a0 + side * 0.9
                    leaf = [(bx + math.cos(aa) * 40 * (0.5 * math.sin(v * math.pi)) * 0 + math.cos(aa) * 44 * v + math.cos(aa + 1.57) * 12 * math.sin(v * math.pi),
                             by + math.sin(aa) * 44 * v + math.sin(aa + 1.57) * 12 * math.sin(v * math.pi)) for v in np.linspace(0, 1, 9)]
                    leaf += [(bx + math.cos(aa) * 44 * v - math.cos(aa + 1.57) * 12 * math.sin(v * math.pi),
                              by + math.sin(aa) * 44 * v - math.sin(aa + 1.57) * 12 * math.sin(v * math.pi)) for v in np.linspace(1, 0, 9)]
                    p.poly(leaf, 3); p.wpoly(SAGE, leaf, 1.0)
        p.text("Follow for more.", "it", 76, W / 2, 1300, reveal=min(1, (lt - click - 0.5) / 0.5))

SCENES = {"hook": hook, "tease": tease, "measure": measure, "lineup": lineup, "inches": inches, "ledger": ledger,
          "boney": boney, "end": end}

# ---------- narration ----------
voice, words, total = narrate(spec, lead=0.08)
LINES = spec["lines"]

_cache = {}
def plate_img(i, lt):
    global BOIL
    key = (i, int(lt * FPS))
    if key in _cache: return _cache[key]
    BOIL = int(lt * 8) % 3; SEEDC[0] = 0
    ln = LINES[i]; p = Plate()
    SCENES[ln["scene"]["type"]](p, lt, ln["_se"] - ln["_s"])
    img = p.compose()
    if len(_cache) > 6: _cache.clear()
    _cache[key] = img
    return img

def roller(new, old, ph):
    y = int(H * eout(min(1.0, ph)))
    img = old.copy(); img[:y] = new[:y]
    y0 = max(0, y - 46)
    if y > 0:
        g = np.linspace(0, 1, y - y0, dtype=np.float32)[:, None, None]
        img[y0:y] = img[y0:y] * (1 - 0.75 * g) + C(40, 32, 28) * 0.75 * g
        img[max(0, y - 30):max(0, y - 26)] += 40
    return img

def scene_rgb(t):
    ln = active_line(spec, t) or LINES[0]; i = LINES.index(ln)
    lt = max(0.0, t - ln["_s"]); img = plate_img(i, lt)
    if t > total - 0.35:      # loop back to the opening print
        return roller(plate_img(0, 0.0), img, (t - (total - 0.35)) / 0.33)
    if i > 0:
        ph = (t - (ln["_s"] - 0.12)) / 0.34
        if ph < 1:
            old = plate_img(i - 1, LINES[i - 1]["_se"] - LINES[i - 1]["_s"] - 0.13)
            return roller(img, old, ph)
    return img

# ---------- captions + progress ----------
groups = caption_groups(words, 3)
def caption(d, t):
    gi, g = group_at(groups, words, t)
    if g is None: return
    ws = [words[i][0] for i in g]; size = 78; f = F("cap", size)
    while f.getlength(" ".join(ws)) > W - 220 and size > 40: size -= 4; f = F("cap", size)
    gap = f.getlength(" ") + 6
    tw_ = sum(f.getlength(w) for w in ws) + gap * (len(ws) - 1); x = (W - tw_) / 2; y = 1584
    x0, x1, y0, y1 = x - 44, x + tw_ + 44, y - 22, y + size + 24
    d.rectangle([x0 + 8, y0 + 8, x1 + 8, y1 + 8], fill=(60, 40, 30, 120))
    d.rectangle([x0, y0, x1, y1], fill=(250, 243, 226, 255), outline=(36, 26, 22, 255), width=5)
    d.rectangle([x0 + 10, y0 + 10, x1 - 10, y1 - 10], outline=(36, 26, 22, 255), width=2)
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2]; wl = f.getlength(w)
        d.text((x, y - size * 0.1), w, font=f, fill=RED + (255,) if on else (30, 22, 18, 255))
        if on: d.rectangle([x, y + size + 2, x + wl, y + size + 8], fill=RED + (255,))
        x += wl + gap

def frame(t, fi):
    rgb = scene_rgb(t)
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).convert("RGBA")
    O = Image.new("RGBA", (W, H), (0, 0, 0, 0)); d = ImageDraw.Draw(O)
    caption(d, t)
    d.rectangle([PM + 16, H - PM - 22, W - PM - 16, H - PM - 14], fill=(36, 26, 22, 90))
    pw = int((W - 2 * PM - 32) * t / total)
    if pw > 1: d.rectangle([PM + 16, H - PM - 22, PM + 16 + pw, H - PM - 14], fill=RED + (255,))
    im.alpha_composite(O)
    return im.convert("RGB").tobytes()

# ---------- music: harpsichord minuet, fife, comic slide ----------
n = len(voice); music = np.zeros(n, np.float32); rng = np.random.default_rng(72)
def pluck(f, dur=1.2, bright=0.7):
    N = max(2, int(SR / f)); L = int(dur * SR); y = np.zeros(L + N + 1, np.float32)
    y[:N] = rng.uniform(-1, 1, N) * (1 - bright) + np.sign(rng.uniform(-1, 1, N)) * bright
    pos = N + 1
    while pos < L + N:
        e = min(pos + N, L + N)
        y[pos:e] = 0.994 * 0.5 * (y[pos - N:e - N] + y[pos - N - 1:e - N - 1]); pos = e
    return y[N:N + L] * np.exp(-np.arange(L) / SR * 2.0)
def fife(f, dur, gain=1.0):
    t_ = np.arange(int(dur * SR)) / SR
    s = np.sin(2 * np.pi * f * t_ + 0.004 * f * np.sin(2 * np.pi * 5.5 * t_)) + 0.2 * np.sin(4 * np.pi * f * t_)
    return (s * np.minimum(1, t_ / 0.03) * np.minimum(1, (dur - t_) / 0.06)).astype(np.float32) * gain
def drum(at, gain=0.3):
    t_ = np.arange(int(0.5 * SR)) / SR
    s = np.sin(2 * np.pi * (90 + 40 * np.exp(-t_ * 20)) * t_) * np.exp(-t_ * 7) + rng.normal(0, 1, len(t_)) * np.exp(-t_ * 50) * 0.3
    place(music, at, s.astype(np.float32), gain)
G = {"G3": 196.0, "A3": 220.0, "B3": 246.94, "C4": 261.63, "D4": 293.66, "E4": 329.63, "F#4": 369.99, "G4": 392.0,
     "A4": 440.0, "B4": 493.88, "C5": 523.25, "D5": 587.33, "E5": 659.25, "G2": 98.0, "D3": 146.83, "C3": 130.81}
mel = ["D5", "G4", "A4", "B4", "C5", "D5", "G4", None, "G4", "E5", "C5", "D5", "E5", "F#4", "G4", None,
       "C5", "D5", "C5", "B4", "A4", "B4", "C5", "B4", "A4", "G4", "F#4", "G4", "A4", "B4", "G4", "B4", "A4", None]
bassl = ["G2", "D3", "C3", "D3", "G2", "C3", "D3", "G2"]
BPM = 126; BEAT = 60 / BPM
k = 0; tt = 0.0
while tt < total:
    m_ = mel[k % len(mel)]
    if m_: place(music, tt, pluck(G[m_], 1.0, 0.75), 0.075)
    if k % 3 == 0:
        b = G[bassl[(k // 3) % len(bassl)]]; place(music, tt, pluck(b, 1.4, 0.5), 0.1); place(music, tt, pluck(b * 2, 1.0, 0.6), 0.04)
    tt += BEAT; k += 1
hook_hit(music, 0.3); drum(0.0, 0.4)
for i, ln in enumerate(LINES):
    s0 = ln["_s"]; typ = ln["scene"]["type"]
    if i > 0: whoosh(music, s0 - 0.04, 0.09, 0.34); drum(s0 - 0.02, 0.25)
    if typ == "hook": drum(s0 + 0.55, 0.35)
    if typ == "tease":
        for j, nt in enumerate(("D5", "E5", "D5", "B4")): place(music, s0 + 0.4 + j * 0.18, fife(G[nt] * 2, 0.16), 0.05)
        drum(s0 + 1.0, 0.3)
    if typ == "ledger": drum(s0 + 1.6, 0.35)
    if typ == "boney":
        tq = np.arange(int(0.7 * SR)) / SR; fq = 1400 * np.exp(-tq * 2.2) + 300
        place(music, s0 + 0.2, (np.sin(2 * np.pi * np.cumsum(fq) / SR) * np.minimum(1, (0.7 - tq) / 0.1)).astype(np.float32), 0.05)
        drum(s0 + (ln["_se"] - s0) * 0.62, 0.4)
    if typ == "end":
        c = s0 + ln["scene"].get("click_at", 0.5); drum(c, 0.4)
        for j, nt in enumerate(("G4", "B4", "D5", "G4")): place(music, c + 0.2 + j * 0.09, pluck(G[nt] * (2 if j == 3 else 1), 1.4, 0.8), 0.1)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.45)

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in LINES))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
