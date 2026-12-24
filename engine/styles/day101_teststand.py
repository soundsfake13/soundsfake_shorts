"""Day 101 — TEST-STAND style (bone is stronger than concrete).
A materials-lab TEST REPORT drawn as a living engineering drawing, unlike day 15's cyanotype blueprint:
- sheet: warm off-white drafting film with a faint 10 mm grid, a heavy drawing border with zone marks
  (A-F / 1-4) and a header strip ('SOUNDS FAKE MATERIALS LAB · TEST REPORT · SHEET 0N/08');
- everything is black technical linework plotted on by arc length (supersampled AA lines), dash-dot centre
  lines, dimension lines with arrowheads, leader-line callouts; ONE signal colour: international orange for
  loads, results and accents; steel grey for secondary geometry;
- standard SECTION HATCHES carry the materials: concrete = aggregate hatch (stipple dots + small triangles),
  bone = 45-degree cortical hatch around a spongy trabecular cell network (Voronoi), so the bar chart is
  literally filled with the two materials;
- machines in line drawing: a compression press (base, two columns, crosshead, hydraulic cylinder, piston with
  moving orange load chevrons, platens) with a mono LOAD read-out mounted on the column; tensile grips with
  dog-bone specimens; concrete cracks propagate in orange, chips fall; concrete tensile specimen snaps;
- type: Big Shoulders Display Black headlines (ink, orange accent words), IBM Plex Mono for labels and numbers;
- cuts: the next report sheet slides up over the old one with a soft shadow edge (plotter sheet feed);
- captions: Big Shoulders Black on a white callout box with a 3 px ink border; active word reversed out of an
  orange block; progress: ruler-scale line with orange fill;
- ending: a slide switch drawn as an orthographic part drawing with dimension lines; hatched knob slides
  FAKE -> TRUE, the track floods orange; loops back to the hook sheet.
Music: original 'lab machine' groove in D minor (muted kick, ratchet ticks, plucked bass, glassy lead),
hydraulic hiss under the press, crack crunches, a hard snap, plotter clicks on cuts.
Usage: python3 engine/styles/day101_teststand.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

PAPER = (244, 241, 233); GRID = (214, 220, 226); INK = (26, 26, 32); ORANGE = (255, 84, 10)
STEEL = (122, 130, 142); LIGHT = (200, 204, 210); WHITE = (255, 255, 255)
CAP_Y = 1620

FONTFILE = {"H": "BigShouldersDisplay-VF.ttf", "M": "IBMPlexMono-Medium.ttf"}
_F = {}
def font(kind, s, wgt=900):
    k = (kind, int(s), wgt)
    if k not in _F:
        f = ImageFont.truetype(os.path.join(FONTS, FONTFILE[kind]), int(s))
        if kind == "H": f.set_variation_by_axes([wgt])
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
def dur(typ): ln = SC[typ]; return ln["_se"] - ln["_s"]

# ---------------- sheet ----------------
def make_sheet():
    img = np.ones((H, W, 3), np.float32) * np.array(PAPER, np.float32)
    rng = np.random.default_rng(101)
    n = cv2.GaussianBlur(rng.normal(0, 1, (H // 4, W // 4)).astype(np.float32), (0, 0), 6)
    n = cv2.resize(n, (W, H)) * 18 + cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.8) * 2.2
    img += n[..., None]
    for x in range(40, W, 40):
        a = 0.55 if (x - 40) % 200 == 0 else 0.28
        img[:, x:x + 1] = img[:, x:x + 1] * (1 - a) + np.array(GRID, np.float32) * a
    for y in range(40, H, 40):
        a = 0.55 if (y - 40) % 200 == 0 else 0.28
        img[y:y + 1, :] = img[y:y + 1, :] * (1 - a) + np.array(GRID, np.float32) * a
    # border + zone marks
    cv2.rectangle(img, (34, 34), (W - 35, H - 35), INK, 2, cv2.LINE_AA)
    cv2.rectangle(img, (48, 48), (W - 49, H - 49), INK, 5, cv2.LINE_AA)
    for i in range(1, 4):
        x = int(48 + (W - 96) * i / 4); cv2.line(img, (x, 34), (x, 48), INK, 2); cv2.line(img, (x, H - 49), (x, H - 35), INK, 2)
    for i in range(1, 6):
        y = int(48 + (H - 96) * i / 6); cv2.line(img, (34, y), (48, y), INK, 2); cv2.line(img, (W - 49, y), (W - 35, y), INK, 2)
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(pil); f = font("M", 15)
    for i in range(4):
        x = 48 + (W - 96) * (i + 0.5) / 4; d.text((x, 41), str(i + 1), font=f, fill=INK, anchor="mm"); d.text((x, H - 42), str(i + 1), font=f, fill=INK, anchor="mm")
    for i in range(6):
        y = 48 + (H - 96) * (i + 0.5) / 6; d.text((41, y), "ABCDEF"[i], font=f, fill=INK, anchor="mm"); d.text((W - 42, y), "ABCDEF"[i], font=f, fill=INK, anchor="mm")
    # header strip
    d.rectangle([48, 48, W - 49, 128], fill=None, outline=INK, width=3)
    d.line([(700, 48), (700, 128)], fill=INK, width=3)
    d.text((72, 76), "SOUNDS FAKE MATERIALS LAB", font=font("M", 26), fill=INK, anchor="lm")
    d.text((72, 106), "TEST REPORT  SF-101  ·  SCALE 1:2", font=font("M", 18), fill=STEEL, anchor="lm")
    return np.asarray(pil).astype(np.float32)
SHEET = make_sheet()

def header_sheet_no(img, i):
    put(img, txt_spr(f"SHEET {i + 1:02d}/{len(LINES):02d}", "M", 28, INK), 868, 88)

# ---------------- drawing primitives ----------------
S8 = 8
def P(p): return (int(round(p[0] * S8)), int(round(p[1] * S8)))
def seg(img, a, b, col=INK, th=3):
    cv2.line(img, P(a), P(b), col, th, cv2.LINE_AA, 3)
def plen(pts):
    pts = np.asarray(pts, np.float32); d = np.sqrt(((pts[1:] - pts[:-1]) ** 2).sum(1)); return pts, d, d.sum()
def poly(img, pts, col=INK, th=3, frac=1.0, closed=False):
    if frac <= 0: return
    pts = list(pts)
    if closed: pts = pts + [pts[0]]
    pts, d, L = plen(pts)
    if frac >= 1:
        cv2.polylines(img, [np.round(pts * S8).astype(np.int32)], False, col, th, cv2.LINE_AA, 3); return
    tgt = L * frac; acc = 0; out = [pts[0]]
    for i in range(len(d)):
        if acc + d[i] >= tgt:
            r = (tgt - acc) / max(d[i], 1e-6); out.append(pts[i] + (pts[i + 1] - pts[i]) * r); break
        acc += d[i]; out.append(pts[i + 1])
    cv2.polylines(img, [np.round(np.array(out) * S8).astype(np.int32)], False, col, th, cv2.LINE_AA, 3)
def rect(img, x0, y0, x1, y1, col=INK, th=3, frac=1.0):
    poly(img, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], col, th, frac, closed=True)
def dashdot(img, a, b, col=STEEL, th=2, frac=1.0):
    a = np.array(a, np.float32); b = np.array(b, np.float32); L = np.linalg.norm(b - a) * frac
    if L <= 0: return
    u = (b - a) / np.linalg.norm(b - a); s = 0.0
    while s < L:
        seg(img, a + u * s, a + u * min(s + 34, L), col, th); s += 44
        if s < L: seg(img, a + u * s, a + u * min(s + 4, L), col, th)
        s += 14
def arrowhead(img, tip, direction, col=INK, size=18):
    d = np.array(direction, np.float32); d /= np.linalg.norm(d); n = np.array([-d[1], d[0]])
    tip = np.array(tip, np.float32); p1 = tip - d * size + n * size * 0.36; p2 = tip - d * size - n * size * 0.36
    cv2.fillPoly(img, [np.round(np.array([tip, p1, p2]) * S8).astype(np.int32)], col, cv2.LINE_AA, 3)
def dim(img, a, b, label, off, lt=1.0, col=INK, size=30, horizontal=None):
    """Dimension line between a and b, offset perpendicular by off, with extension lines, arrows and label."""
    if lt <= 0: return
    a = np.array(a, np.float32); b = np.array(b, np.float32); d = b - a; L = np.linalg.norm(d); d /= L
    n = np.array([-d[1], d[0]]); a2 = a + n * off; b2 = b + n * off
    seg(img, a + n * np.sign(off) * 8, a2 + n * np.sign(off) * 12, STEEL, 2); seg(img, b + n * np.sign(off) * 8, b2 + n * np.sign(off) * 12, STEEL, 2)
    m = (a2 + b2) / 2; e = ease(lt)
    seg(img, m - d * L / 2 * e, m + d * L / 2 * e, col, 2)
    if e > 0.95: arrowhead(img, a2, -d, col, 16); arrowhead(img, b2, d, col, 16)
    if label:
        ang = math.degrees(math.atan2(d[1], d[0]))
        spr = txt_spr(label, "M", size, col)
        if abs(ang) > 45:
            spr = rot_spr(spr)
        put(img, spr, m[0] + n[0] * 24 * np.sign(off), m[1] + n[1] * 24 * np.sign(off), a=seq(lt, 0.6, 0.4), bg=PAPER)

# ---------------- text ----------------
_SP = {}
def txt_spr(txt, kind, size, col, wgt=900, maxw=980):
    key = (txt, kind, size, col, wgt, maxw)
    if key not in _SP:
        s = size
        while font(kind, s, wgt).getlength(txt) > maxw and s > 16: s -= 2
        f2 = font(kind, 2 * s, wgt); pad = 10
        tw = int(font(kind, s, wgt).getlength(txt)) + 2 * pad; th = int(s * 1.3) + 2 * pad
        im = Image.new("L", (2 * tw, 2 * th), 0)
        ImageDraw.Draw(im).text((tw, th), txt, font=f2, fill=255, anchor="mm")
        a = np.asarray(im.resize((tw, th), Image.LANCZOS)).astype(np.float32) / 255
        _SP[key] = (np.array(col, np.float32), a, tw - 2 * pad)
    return _SP[key]
def rot_spr(spr):
    col, a, tw = spr; return (col, np.ascontiguousarray(np.rot90(a)), a.shape[0])
def put(img, spr, cx, cy, a=1.0, sc=1.0, bg=None, dx=0, dy=0):
    col, al, _ = spr
    if a <= 0.01: return
    if sc != 1.0:
        hh, ww = al.shape; al = cv2.resize(al, (max(2, int(ww * sc)), max(2, int(hh * sc))))
    hh, ww = al.shape; x0 = int(round(cx - ww / 2 + dx)); y0 = int(round(cy - hh / 2 + dy))
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + ww), min(H, y0 + hh)
    if X1 <= X0 or Y1 <= Y0: return
    sl = (slice(Y0 - y0, Y1 - y0), slice(X0 - x0, X1 - x0)); reg = img[Y0:Y1, X0:X1]
    if bg is not None:
        m = cv2.dilate(al, np.ones((9, 9), np.uint8))[sl][..., None] * a
        reg[:] = reg * (1 - m) + np.array(bg, np.float32) * m
    aa = al[sl][..., None] * a
    reg[:] = reg * (1 - aa) + col * aa
def head(img, txt, size, cy, lt, at, col=INK, cx=540, dur_=0.22):
    """Headline that wipes in left-to-right like a plotter (frame 0 safe when at < 0)."""
    u = seq(lt, at, dur_)
    if u <= 0: return
    spr = txt_spr(txt, "H", size, col)
    if u >= 1: put(img, spr, cx, cy); return
    c, al, tw = spr; al = al.copy(); cut = int(al.shape[1] * eout(u)); al[:, cut:] = 0
    put(img, (c, al, tw), cx, cy)
def rich(img, parts, size, cy, lt, at, cx=540, gap=None, dur_=0.22):
    sps = [txt_spr(p, "H", size, c) for p, c in parts]; gap = size * 0.22 if gap is None else gap
    ws = [s[2] for s in sps]; tot = sum(ws) + gap * (len(ws) - 1); x = cx - tot / 2
    for (p, c), w_ in zip(parts, ws):
        head(img, p, size, cy, lt, at, c, cx=x + w_ / 2, dur_=dur_); x += w_ + gap
def label(img, txt, x, y, lt, at, col=INK, size=30, anchor="c", bg=PAPER):
    u = seq(lt, at, 0.2)
    if u <= 0: return
    spr = txt_spr(txt, "M", size, col); w_ = spr[2]
    cx = x if anchor == "c" else (x + w_ / 2 if anchor == "l" else x - w_ / 2)
    put(img, spr, cx, y, a=u, bg=bg)
def callout(img, txt, tip, at_xy, lt, at, col=INK, size=30, box=False):
    """Leader line from tip to a label with a short shoulder."""
    u = seq(lt, at, 0.3)
    if u <= 0: return
    tip = np.array(tip, np.float32); el = np.array(at_xy, np.float32)
    cv2.circle(img, P(tip), 5 * S8, col, -1, cv2.LINE_AA, 3)
    poly(img, [tip, el], col, 2, frac=ease(u * 1.5))
    if u > 0.5:
        right = el[0] >= tip[0]; spr = txt_spr(txt, "M", size, WHITE if box else col); w_ = spr[2]
        sh_end = el + np.array([24 if right else -24, 0]); seg(img, el, sh_end, col, 2)
        cx = sh_end[0] + (w_ / 2 + 14) * (1 if right else -1)
        a = seq(u, 0.5, 0.5)
        if box:
            x0, x1 = cx - w_ / 2 - 12, cx + w_ / 2 + 12; y0, y1 = el[1] - size * 0.75, el[1] + size * 0.75
            reg = img[int(y0):int(y1), int(x0):int(x1)]; reg[:] = reg * (1 - a) + np.array(col, np.float32) * a
            put(img, spr, cx, el[1], a=a)
        else:
            put(img, spr, cx, el[1], a=a, bg=PAPER)
def stamp_box(img, txt, cx, cy, lt, at, col=ORANGE, size=64):
    u = seq(lt, at, 0.18)
    if u <= 0: return
    s = 1.25 - 0.25 * back(u)
    spr = txt_spr(txt, "H", int(size * s), col); w_ = spr[2]
    hw, hh = w_ / 2 + 22 * s, size * s * 0.72
    cv2.rectangle(img, P((cx - hw, cy - hh)), P((cx + hw, cy + hh)), col, 5, cv2.LINE_AA, 3)
    reg = img[int(cy - hh + 4):int(cy + hh - 3), int(cx - hw + 4):int(cx + hw - 3)]
    reg[:] = reg * 0.15 + np.array(PAPER, np.float32) * 0.85
    put(img, spr, cx, cy + 2)

# ---------------- hatches ----------------
_HC = {}
def comp_mask(img, x0, y0, m, col, a=1.0):
    x0, y0 = int(x0), int(y0); h, w = m.shape
    X0, Y0, X1, Y1 = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if X1 <= X0 or Y1 <= Y0: return
    mm = m[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0, None] * a
    reg = img[Y0:Y1, X0:X1]; reg[:] = reg * (1 - mm) + np.array(col, np.float32) * mm
def line_hatch(h, w, sp=18, ang=45, lw=2.2):
    k = ("lh", h, w, sp, ang, lw)
    if k not in _HC:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); c, s = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        d = (xx * c + yy * s) % sp; dd = np.minimum(d, sp - d)
        _HC[k] = np.clip(lw / 2 + 0.5 - dd, 0, 1)
    return _HC[k]
def aggregate_hatch(h, w, seed=3, dens=1.0):
    k = ("ag", h, w, seed, dens)
    if k not in _HC:
        rng = np.random.default_rng(seed); im = np.zeros((h * 2, w * 2), np.uint8)
        for _ in range(int(h * w / 260 * dens)):
            x, y = rng.uniform(0, w * 2), rng.uniform(0, h * 2)
            cv2.circle(im, (int(x * 4), int(y * 4)), int(rng.uniform(1.6, 3.2) * 4), 255, -1, cv2.LINE_AA, 2)
        for _ in range(int(h * w / 2600 * dens)):
            x, y = rng.uniform(0, w * 2), rng.uniform(0, h * 2); r = rng.uniform(9, 18); a0 = rng.uniform(0, 6.3)
            pts = np.array([[x + r * math.cos(a0 + j * 2.094), y + r * math.sin(a0 + j * 2.094)] for j in range(3)])
            cv2.polylines(im, [np.round(pts * 4).astype(np.int32)], True, 255, 2 * 4 // 2, cv2.LINE_AA, 2)
        _HC[k] = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return _HC[k]
def trabecular(h, w, seed=5, cell=26):
    k = ("tb", h, w, seed, cell)
    if k not in _HC:
        rng = np.random.default_rng(seed); sub = cv2.Subdiv2D((0, 0, w * 2, h * 2))
        for _ in range(int(w * h / (cell * cell))):
            sub.insert((float(rng.uniform(1, w * 2 - 1)), float(rng.uniform(1, h * 2 - 1))))
        facets, _ = sub.getVoronoiFacetList([])
        im = np.zeros((h * 2, w * 2), np.uint8)
        for f in facets:
            c = f.mean(0); f2 = c + (f - c) * 0.78
            cv2.polylines(im, [np.round(f2 * 4).astype(np.int32)], True, 255, 3 * 4 // 2, cv2.LINE_AA, 2)
        _HC[k] = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    return _HC[k]

# ---------------- bone geometry ----------------
_BM = {}
def bone_shape(L, wd, vertical=True):
    """Long bone silhouette (shaft + two knuckled ends). Returns (mask, contour pts relative to centre)."""
    k = (L, wd, vertical)
    if k not in _BM:
        pad = int(wd * 0.5); w2 = int(2 * L + 2 * pad); h2 = int(wd * 2.4 + 2 * pad)
        m = np.zeros((h2 * 2, w2 * 2), np.uint8); cy = h2; cx = w2
        cv2.rectangle(m, (int(cx - 2 * L), int(cy - 0.9 * wd)), (int(cx + 2 * L), int(cy + 0.9 * wd)), 255, -1)
        r = wd * 0.55
        for sx in (-1, 1):
            for sy in (-1, 1):
                cv2.circle(m, (int(cx + sx * 2 * (L - 0.12 * wd)), int(cy + sy * 2 * wd * 0.55)), int(2 * r), 255, -1, cv2.LINE_AA)
        m = cv2.GaussianBlur(m, (0, 0), wd * 0.2); m = (m > 128).astype(np.uint8) * 255
        # waist
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=len)[:, 0, :].astype(np.float32) / 2 - np.array([w2 / 2, h2 / 2], np.float32)
        c = c[::3]
        mk = cv2.resize(m, (w2, h2), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        if vertical:
            c = c[:, ::-1].copy(); mk = np.ascontiguousarray(mk.T)
        _BM[k] = (mk, c)
    return _BM[k]
def bone_L(span, wd): return span / 2 - 0.43 * wd - 4
def draw_bone(img, cx, cy, L, wd, lt_draw=1.0, vertical=True, fill=True, hatch_a=1.0):
    mk, c = bone_shape(L, wd, vertical); h, w = mk.shape
    if fill:
        comp_mask(img, cx - w / 2, cy - h / 2, mk, (250, 247, 238), 0.95)
        st = line_hatch(h, w, 22, -45, 1.6) * mk
        # light hatch only near the edge (shading convention)
        edge = np.clip(1 - cv2.erode(mk, np.ones((int(wd * 0.5), int(wd * 0.5)), np.uint8)), 0, 1)
        comp_mask(img, cx - w / 2, cy - h / 2, st * edge, STEEL, 0.6 * hatch_a * ease(lt_draw))
    poly(img, c + np.array([cx, cy]), INK, 4, frac=lt_draw, closed=True)

# ---------------- press ----------------
PX = 470; PCOL = 250
def press(img, platen_y, lt_draw=1.0, chev_t=0.0, load=0.0, read=None, read_col=ORANGE, base_y=1400, cross_y=660):
    cx = PX; xl, xr = cx - PCOL, cx + PCOL; u = lt_draw
    # base
    rect(img, xl - 90, base_y, xr + 90, base_y + 70, INK, 4, frac=ease(u * 3))
    comp_mask(img, xl - 88, base_y + 2, line_hatch(66, xr - xl + 176, 16, 45, 1.6), STEEL, 0.5 * ease(u * 3))
    # columns
    for x in (xl, xr):
        rect(img, x - 22, cross_y + 70, x + 22, base_y, INK, 3, frac=ease(u * 3 - 0.3))
        dashdot(img, (x, cross_y + 40), (x, base_y + 30), STEEL, 2, frac=ease(u * 3 - 0.5))
    # crosshead + cylinder
    rect(img, xl - 60, cross_y, xr + 60, cross_y + 70, INK, 4, frac=ease(u * 3 - 0.6))
    comp_mask(img, xl - 58, cross_y + 2, line_hatch(66, xr - xl + 116, 16, 45, 1.6), STEEL, 0.5 * ease(u * 3 - 0.6))
    rect(img, cx - 80, cross_y - 70, cx + 80, cross_y, INK, 4, frac=ease(u * 3 - 0.8))
    seg(img, (cx - 80, cross_y - 50), (cx + 80, cross_y - 50), INK, 2) if u > 0.4 else None
    # piston rod
    ry0 = cross_y + 70
    if platen_y - 40 > ry0:
        rect(img, cx - 34, ry0, cx + 34, platen_y - 40, INK, 3, frac=ease(u * 3 - 1.0))
        # load chevrons
        if load > 0:
            sp = 46; off = (chev_t * 120) % sp
            y = ry0 + 10 + off
            while y < platen_y - 54:
                a_ = load
                pts = np.array([(cx - 20, y - 12), (cx, y + 6), (cx + 20, y - 12)], np.float32)
                cv2.polylines(img, [np.round(pts * S8).astype(np.int32)], False, ORANGE, 5, cv2.LINE_AA, 3)
                y += sp
    # upper platen
    rect(img, cx - 150, platen_y - 40, cx + 150, platen_y, INK, 4, frac=ease(u * 3 - 1.2))
    # lower platen
    rect(img, cx - 150, base_y - 40, cx + 150, base_y, INK, 4, frac=ease(u * 3 - 1.2))
    dashdot(img, (cx, cross_y - 90), (cx, base_y + 62), STEEL, 2, frac=ease(u * 3 - 1.4))
    # read-out on the right column
    if read is not None:
        bx0, by0, bx1, by1 = xr + 60, 820, xr + 300, 1000
        a = ease(u * 3 - 1.6)
        rect(img, bx0, by0, bx1, by1, INK, 4, frac=a)
        seg(img, (xr + 22, 910), (bx0, 910), INK, 3) if a > 0.5 else None
        label(img, "LOAD  MPa", (bx0 + bx1) / 2, by0 + 28, 1, 0, STEEL, 22, bg=None)
        put(img, txt_spr(read, "M", 92, read_col), (bx0 + bx1) / 2, by0 + 106, a=a)

def concrete_cyl(img, cx, top, bot, wd=120, lt_draw=1.0, crack=0.0, burst=0.0, seed=7, bulge=0.0):
    x0, x1 = cx - wd, cx + wd; h = int(bot - top)
    ag = aggregate_hatch(h, int(2 * wd), seed)
    m = np.ones((h, int(2 * wd)), np.float32)
    comp_mask(img, x0, top, m, (238, 236, 230), 0.9)
    comp_mask(img, x0, top, ag, INK, 0.85 * ease(lt_draw))
    b = bulge
    pts_l = [(x0 - b * math.sin(math.pi * s), top + h * s) for s in np.linspace(0, 1, 12)]
    pts_r = [(x1 + b * math.sin(math.pi * s), top + h * s) for s in np.linspace(0, 1, 12)]
    poly(img, [(x0, top), (x1, top)] + pts_r[1:] + [(x0, bot)] + pts_l[::-1][1:], INK, 4, frac=lt_draw)
    if crack > 0:
        rng = np.random.default_rng(seed)
        for k in range(4):
            x = cx + rng.uniform(-0.6, 0.6) * wd; pts = [(x, top + 4)]; y = top + 4; dx = rng.choice([-1, 1]) * rng.uniform(0.25, 0.6)
            while y < bot - 4:
                y += rng.uniform(16, 30); x = np.clip(x + dx * 22 + rng.uniform(-14, 14), x0 + 6, x1 - 6); pts.append((x, min(y, bot - 4)))
            c = np.clip(crack * 1.6 - k * 0.2, 0, 1)
            poly(img, pts, ORANGE, 4 + int(5 * burst), frac=c)
    if burst > 0:
        rng = np.random.default_rng(seed + 9)
        for k in range(14):
            side = -1 if k % 2 else 1; y0 = top + rng.uniform(0.15, 0.85) * h; vx = side * rng.uniform(80, 260); vy = rng.uniform(-260, -40)
            tt = burst * 0.9; x = cx + side * wd + vx * tt; y = y0 + vy * tt + 900 * tt * tt
            if y > 1395: y = 1395
            r = rng.uniform(8, 18); a0 = rng.uniform(0, 6.3) + tt * 6
            pts = np.array([[x + r * math.cos(a0 + j * 2.094), y + r * math.sin(a0 + j * 2.094)] for j in range(3)])
            cv2.fillPoly(img, [np.round(pts * S8).astype(np.int32)], (238, 236, 230), cv2.LINE_AA, 3)
            cv2.polylines(img, [np.round(pts * S8).astype(np.int32)], True, INK, 3, cv2.LINE_AA, 3)

# ---------------- scenes ----------------
def readval(v): return f"{int(round(v)):>3d}"

def s_hook(img, lt, t, ln):
    head(img, "BONE IS", 138, 230, lt, -1, ORANGE)
    head(img, "STRONGER THAN", 138, 365, lt, -1)
    head(img, "CONCRETE.", 138, 500, lt, -1)
    v = 182 + 23 * eout(seq(lt, 0, 1.6)); pul = 3 * math.sin(lt * 9)
    top = 920
    press(img, top + pul * 0.3, 1.0, chev_t=t, load=1.0, read=readval(v), cross_y=710)
    draw_bone(img, PX, (top + 1360) / 2, bone_L(1360 - top, 84), 84)
    # broken concrete lying on the base, left of the press
    dim(img, (PX - 150, top), (PX - 150, 1360), "", -40, 1.0)
    callout(img, "FEMUR", (PX + 30, 1080), (PX + 170, 1210), lt, -1, INK, 30)
    label(img, "TEST 1 · AXIAL COMPRESSION", 540, 1490, lt, -1, STEEL, 28)

def s_tease(img, lt, t, ln):
    rich(img, [("NOT EVEN THE", INK)], 130, 250, lt, 0.0)
    rich(img, [("WEIRD", ORANGE), ("PART.", INK)], 130, 385, lt, 0.08)
    # bone across with cut line A-A
    u = seq(lt, 0.05, 0.6)
    draw_bone(img, 540, 610, 290, 76, lt_draw=u, vertical=False)
    if u > 0.6:
        a = seq(lt, 0.45, 0.3)
        dashdot(img, (540, 520), (540, 700), ORANGE, 4, frac=a)
        for yy, d in ((520, -1), (700, 1)):
            if a > 0.9:
                seg(img, (540, yy), (580, yy), ORANGE, 4); arrowhead(img, (600, yy), (1, 0), ORANGE, 22)
                label(img, "A", 625, yy, 1, 0, ORANGE, 34, bg=PAPER)
    # section A-A
    cx, cy, R = 540, 1100, 260; v = seq(lt, 0.7, 0.6)
    if v > 0:
        S = 2 * R + 8; yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) - S / 2; rr = np.sqrt(xx ** 2 + yy ** 2)
        outer = np.clip(R - rr + 0.5, 0, 1); inner = np.clip(R * 0.62 - rr + 0.5, 0, 1); ring = outer - inner
        comp_mask(img, cx - S / 2, cy - S / 2, outer, (250, 247, 238), 0.95 * ease(v))
        comp_mask(img, cx - S / 2, cy - S / 2, ring * line_hatch(S, S, 14, 45, 2.4), INK, ease(seq(lt, 0.9, 0.4)))
        comp_mask(img, cx - S / 2, cy - S / 2, inner * trabecular(S, S, 5, 30), STEEL, ease(seq(lt, 0.9, 0.5)))
        circ = [(cx + R * math.cos(a_), cy + R * math.sin(a_)) for a_ in np.linspace(-1.57, 4.71, 90)]
        poly(img, circ, INK, 4, frac=ease(v))
        circ = [(cx + R * 0.62 * math.cos(a_), cy + R * 0.62 * math.sin(a_)) for a_ in np.linspace(-1.57, 4.71, 70)]
        poly(img, circ, INK, 3, frac=ease(v))
        label(img, "SECTION A–A", 540, 790, lt, 0.8, INK, 34)
        callout(img, "COMPACT BONE", (cx + R * 0.7, cy - R * 0.55), (cx + 220, cy - 320), lt, 1.1, INK, 24)
        callout(img, "SPONGY BONE", (cx - R * 0.2, cy + R * 0.3), (cx - 250, cy + 330), lt, 1.3, INK, 26)

def press_scene(img, lt, t, ln, kind):
    top0 = 960
    if kind == "concrete":
        rich(img, [("CONCRETE", INK)], 150, 250, lt, 0.0)
        tf = kw(ln, "crushes") + 0.15
        rich(img, [("CRUSHES.", ORANGE)], 150, 395, lt, tf - 0.1)
        ramp = seq(lt, 0.3, tf - 0.3); v = 31 * ease(ramp)
        br = seq(lt, tf, 1.2)
        top = top0 + 2 * ramp + 34 * eout(br)
        press(img, top, seq(lt, 0, 0.35), chev_t=t, load=1.0 if br <= 0 else 0.4, read=readval(v), read_col=ORANGE if br <= 0 else INK)
        concrete_cyl(img, PX, top, 1360, 120, seq(lt, 0.1, 0.5), crack=seq(lt, tf - 0.5, 0.6), burst=br, bulge=10 * eout(br))
        dim(img, (PX + 120, top0), (PX + 120, 1360), "Ø150 × 300", -46, seq(lt, 0.4, 0.4), size=24)
        stamp_box(img, "FAILED", PX + 400, 1260, lt, tf + 0.1)
        callout(img, "20–40 MPa", (PX + 60, top + 120), (PX + 300, 1110), lt, kw(ln, "twenty") - 0.1, ORANGE, 32, box=True)
    else:
        rich(img, [("BONE", INK)], 150, 250, lt, 0.0)
        th = kw(ln, "holds")
        rich(img, [("HOLDS.", ORANGE)], 150, 395, lt, th - 0.05)
        tv = kw(ln, "200"); ramp = seq(lt, 0.3, max(0.5, tv + 0.4 - 0.3)); v = 205 * ease(ramp)
        top = top0 - 40 + 3 * ramp
        press(img, top, seq(lt, 0, 0.35), chev_t=t, load=1.0, read=readval(v))
        draw_bone(img, PX, (top + 1360) / 2, bone_L(1360 - top, 84), 84, lt_draw=seq(lt, 0.1, 0.5))
        # 'along its length' arrows
        al = seq(lt, kw(ln, "length") - 0.1, 0.4)
        if al > 0:
            for yy, d in ((top - 4, 1), (1362, -1)):
                pass
            seg(img, (PX - 200, top + 40), (PX - 200, top + 40 + 300 * eout(al)), ORANGE, 5)
            arrowhead(img, (PX - 200, top + 60 + 300 * eout(al)), (0, 1), ORANGE, 26)
            seg(img, (PX - 200, 1320), (PX - 200, 1320 - 300 * eout(al)), ORANGE, 5)
            arrowhead(img, (PX - 200, 1300 - 300 * eout(al)), (0, -1), ORANGE, 26)
        stamp_box(img, "HOLDS", PX + 400, 1260, lt, tv + 0.25)
        callout(img, "≈ 200 MPa", (PX + 30, top + 200), (PX + 300, 1110), lt, tv - 0.05, ORANGE, 32, box=True)
def s_concrete(img, lt, t, ln): press_scene(img, lt, t, ln, "concrete")
def s_bone(img, lt, t, ln): press_scene(img, lt, t, ln, "bone")

def s_bars(img, lt, t, ln):
    tr_ = kw(ln, "five")
    rich(img, [("≈ 5×", ORANGE)], 240, 300, lt, 0.0)
    head(img, "STRONGER", 120, 470, lt, 0.1)
    # axes
    ox, oy, aw, ah = 250, 1430, 700, 800; a = seq(lt, 0.0, 0.4)
    poly(img, [(ox, oy - ah - 30), (ox, oy), (ox + aw, oy)], INK, 4, frac=a)
    if a > 0.9:
        arrowhead(img, (ox, oy - ah - 40), (0, -1), INK, 20); arrowhead(img, (ox + aw + 10, oy), (1, 0), INK, 20)
    for v in range(0, 201, 50):
        y = oy - ah * v / 220
        if a > 0.5:
            seg(img, (ox - 14, y), (ox, y), INK, 3); label(img, str(v), ox - 26, y, 1, 0, INK, 26, anchor="r", bg=None)
            if v: dashdot(img, (ox + 4, y), (ox + aw, y), LIGHT, 1)
    lab = txt_spr("STRENGTH  MPa", "M", 24, STEEL); put(img, rot_spr(lab), ox - 100, oy - ah / 2, a=a)
    # bars filled with their section hatch
    bw = 200
    for i, (name, val, kind) in enumerate((("CONCRETE", 30, "c"), ("BONE", 170, "b"))):
        bx = ox + 110 + i * 310; g = eout(seq(lt, 0.2 + i * 0.25, 0.55)); hgt = int(ah * val / 220 * g)
        if hgt > 2:
            m = np.ones((hgt, bw), np.float32)
            comp_mask(img, bx, oy - hgt, m, (250, 247, 238), 1.0)
            if kind == "c": comp_mask(img, bx, oy - hgt, aggregate_hatch(hgt, bw, 11), INK, 0.9)
            else:
                comp_mask(img, bx, oy - hgt, trabecular(hgt, bw, 8, 28), STEEL, 0.9)
                fr = np.zeros((hgt, bw), np.float32); fr[:, :26] = 1; fr[:, -26:] = 1
                comp_mask(img, bx, oy - hgt, fr * line_hatch(hgt, bw, 12, 45, 2.2), INK, 1.0)
            rect(img, bx, oy - hgt, bx + bw, oy, INK, 4)
        label(img, name, bx + bw / 2, oy + 40, lt, 0.2 + i * 0.25, INK, 30)
    # 5x dimension between bar tops
    d = seq(lt, tr_ - 0.1, 0.5)
    if d > 0:
        y30 = oy - ah * 30 / 220; y170 = oy - ah * 170 / 220; xd = ox + 110 + 200 + 40
        dashdot(img, (ox + 110 + 200, y30), (xd + 70, y30), ORANGE, 2, frac=d)
        dim(img, (xd + 40, y30), (xd + 40, y170), "", 0, d, ORANGE)
        put(img, txt_spr("×5", "H", 90, ORANGE), 594, (y30 + y170) / 2 - 60, a=seq(d, 0.6, 0.4), bg=PAPER)

def grips(img, cx, top, bot, lt_draw, gap=0.0, kind="c", stretch=0.0):
    """Tensile test: dog-bone specimen between wedge grips (gap>0 = fractured, top half jumps up)."""
    a = lt_draw; wd, nk = 78, 44; mid = (top + bot) / 2
    def half(y0, y1, up):
        pts = [(cx - wd, y0), (cx + wd, y0), (cx + wd, y0 + 120 * (1 if up else -1) * -1 if False else y0)]
    off = gap
    # specimen outline (upper and lower parts), neck from top+170 to bot-170
    n0, n1 = top + 170, bot - 170
    def outline(sy0, sy1, upper):
        if upper:
            return [(cx - nk, sy1), (cx - nk, n0 + 40), (cx - wd, n0 - 30), (cx - wd, sy0), (cx + wd, sy0), (cx + wd, n0 - 30), (cx + nk, n0 + 40), (cx + nk, sy1)]
        return [(cx - nk, sy0), (cx - nk, n1 - 40), (cx - wd, n1 + 30), (cx - wd, sy1), (cx + wd, sy1), (cx + wd, n1 + 30), (cx + nk, n1 - 40), (cx + nk, sy0)]
    rng = np.random.default_rng(3)
    fr = [(cx - nk + 2 * nk * s, mid + rng.uniform(-12, 12)) for s in np.linspace(0, 1, 7)]
    st = stretch
    for upper in (True, False):
        dy = -off - st if upper else 0
        o = outline(top, mid, True) if upper else outline(mid, bot, False)
        o = [(x, y + dy) for x, y in o]
        # fill + hatch
        mk = np.zeros((int(bot - top + 200), 2 * wd + 4), np.float32)
        pts = np.array([(x - (cx - wd - 2), y - (top - 100)) for x, y in o] + ([(x - (cx - wd - 2), y - (top - 100) + dy) for x, y in fr[::-1]] if gap > 0 else []), np.float32)
        if gap <= 0:
            pts = np.array([(x - (cx - wd - 2), y - (top - 100)) for x, y in o], np.float32)
        cv2.fillPoly(mk, [np.round(pts * 4).astype(np.int32)], 1.0, cv2.LINE_AA, 2)
        hh, ww = mk.shape
        comp_mask(img, cx - wd - 2, top - 100, mk, (246, 244, 236), 0.95)
        hat = aggregate_hatch(hh, ww, 21 if upper else 22, 1.2) if kind == "c" else line_hatch(hh, ww, 14, 45, 2.0)
        comp_mask(img, cx - wd - 2, top - 100, mk * hat, INK if kind == "c" else STEEL, 0.85 * ease(a))
        if gap > 0:
            frp = [(x, y + dy) for x, y in fr]
            poly(img, o, INK, 4, frac=a); poly(img, frp, ORANGE, 4)
        else:
            poly(img, o, INK, 4, frac=a)
    # grips (hatched wedges)
    for gy, s in ((top - off - st, -1), (bot, 1)):
        y0, y1 = (gy - 40, gy + 150) if s < 0 else (gy - 150, gy + 40)
        m = np.ones((int(y1 - y0), 70), np.float32)
        for gx in (cx - wd - 72, cx + wd + 2):
            comp_mask(img, gx, y0, m * line_hatch(int(y1 - y0), 70, 12, 45, 2.0), STEEL, 0.8 * ease(a))
            rect(img, gx, y0, gx + 70, y1, INK, 4, frac=a)
        rect(img, cx - wd - 90, (y0 - 60) if s < 0 else y1, cx + wd + 90, y0 if s < 0 else y1 + 60, INK, 4, frac=a)

def pull_arrows(img, cx, top, bot, u, t):
    if u <= 0: return
    L = 50 * eout(u); ph = (t * 2.5) % 1 * 10
    seg(img, (cx, top - 110), (cx, top - 110 - L - ph), ORANGE, 6); arrowhead(img, (cx, top - 128 - L - ph), (0, -1), ORANGE, 28)
    seg(img, (cx, bot + 110), (cx, bot + 110 + L + ph), ORANGE, 6); arrowhead(img, (cx, bot + 128 + L + ph), (0, 1), ORANGE, 28)

def s_pull(img, lt, t, ln):
    rich(img, [("NOW", INK), ("PULL.", ORANGE)], 160, 260, lt, kw(ln, "pull") - 0.15)
    head(img, "THE WEIRD PART:", 100, 160 + 0, lt, 0.0) if False else head(img, "THE WEIRD PART", 90, 400, lt, 0.0, STEEL)
    for i, (cx, kind, name) in enumerate(((290, "c", "CONCRETE"), (790, "b", "BONE"))):
        grips(img, cx, 900, 1300, seq(lt, 0.1 + 0.15 * i, 0.5), kind=kind)
        pull_arrows(img, cx, 900, 1300, seq(lt, kw(ln, "pull"), 0.4), t)
        label(img, name, cx, 560, lt, 0.3 + 0.15 * i, INK, 34)
    label(img, "TEST 2 · TENSION", 540, 1100, lt, 0.5, STEEL, 24)

def s_snap(img, lt, t, ln):
    ts = kw(ln, "snaps"); th = kw(ln, "holds")
    rich(img, [("PULL TEST", INK)], 140, 250, lt, -1)
    rich(img, [("RESULTS", ORANGE)], 100, 380, lt, 0.0)
    g = eout(seq(lt, ts, 0.25)); cx = 290
    grips(img, cx, 900, 1300, 1.0, gap=40 * g if g > 0 else 0.0, kind="c")
    pull_arrows(img, cx, 900, 1300, 1.0 if g <= 0 else 1 - g, t)
    vc = 3 * ease(seq(lt, 0, ts)) if g <= 0 else 3
    label(img, "CONCRETE", cx, 560, 1, 0, INK, 34)
    put(img, txt_spr(f"{vc:.0f} MPa" if g <= 0 else "2–5 MPa", "M", 50, INK if g <= 0 else ORANGE), cx, 630, bg=PAPER)
    stamp_box(img, "SNAP!", cx + 40, 1100, lt, ts + 0.05, ORANGE, 70)
    cxb = 790; hv = seq(lt, 0, th + 0.8); vb = 135 * ease(hv)
    grips(img, cxb, 900, 1300, 1.0, kind="b", stretch=6 * ease(hv))
    pull_arrows(img, cxb, 900 - 6 * ease(hv), 1300, 1.0, t)
    label(img, "BONE", cxb, 560, 1, 0, INK, 34)
    put(img, txt_spr(f"{vb:.0f} MPa", "M", 50, ORANGE if hv >= 1 else INK), cxb, 630, bg=PAPER)
    stamp_box(img, "HOLDS", cxb, 1100, lt, th + 0.85, ORANGE, 70)

def s_end(img, lt, t, ln):
    t_its = wt(ln, 2) - 0.03
    head(img, "SOUNDS FAKE?", 150, 300, lt, 0.0)
    head(img, "IT'S TRUE.", 170, 470, lt, t_its, ORANGE)
    u = ease(seq(lt, t_its, 0.35))
    x0, x1, y0, y1 = 220, 860, 880, 1060
    r = (y1 - y0) / 2
    # track (stadium) outline + fill
    mk = np.zeros((int(y1 - y0) + 4, int(x1 - x0) + 4), np.float32)
    cv2.rectangle(mk, (int(r), 2), (int(x1 - x0 - r), int(y1 - y0)), 1.0, -1)
    cv2.circle(mk, (int(r) + 2, int(r) + 2), int(r), 1.0, -1, cv2.LINE_AA); cv2.circle(mk, (int(x1 - x0 - r) + 2, int(r) + 2), int(r), 1.0, -1, cv2.LINE_AA)
    kx = x0 + r + (x1 - x0 - 2 * r) * u
    fillm = mk.copy(); fillm[:, int(kx - x0):] = 0
    comp_mask(img, x0 - 2, y0 - 2, mk, (250, 247, 238), 1.0)
    comp_mask(img, x0 - 2, y0 - 2, fillm, ORANGE, 1.0)
    cs, _ = cv2.findContours((mk > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len)[:, 0, :].astype(np.float32) + np.array([x0 - 2, y0 - 2])
    poly(img, c[::2], INK, 5, frac=seq(lt, 0.0, 0.4), closed=True)
    dashdot(img, (x0 - 60, (y0 + y1) / 2), (x1 + 60, (y0 + y1) / 2), STEEL, 2)
    # knob: hatched circle
    R = r - 16; S = int(2 * R + 6); yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) - S / 2
    km = np.clip(R - np.sqrt(xx ** 2 + yy ** 2) + 0.5, 0, 1)
    comp_mask(img, kx - S / 2, (y0 + y1) / 2 - S / 2, km, WHITE, 1.0)
    comp_mask(img, kx - S / 2, (y0 + y1) / 2 - S / 2, km * line_hatch(S, S, 14, 45, 2.2), INK, 0.9)
    cv2.circle(img, P((kx, (y0 + y1) / 2)), int(R * S8), INK, 5, cv2.LINE_AA, 3)
    # labels + dimension
    put(img, txt_spr("FAKE", "H", 80, INK), x0 + 120, y0 - 70, a=1 - 0.65 * u)
    put(img, txt_spr("TRUE", "H", 80, ORANGE), x1 - 120, y0 - 70, a=0.35 + 0.65 * u)
    dim(img, (x0 + r, y1), (x1 - r, y1), "TRAVEL 100%", 80, seq(lt, 0.1, 0.4), size=26)
    head(img, "FOLLOW FOR MORE.", 84, 1420, lt, wt(ln, 4) - 0.05, INK)

SCN = {"hook": s_hook, "tease": s_tease, "concrete": s_concrete, "bone": s_bone, "bars": s_bars, "pull": s_pull, "snap": s_snap, "end": s_end}

# ---------------- music ----------------
n = int(total * SR); music = np.zeros(n, np.float32); rngm = np.random.default_rng(101)
def mf(m_): return 440 * 2 ** ((m_ - 69) / 12)
def pluck(at, m_, g=0.05, dur_=0.5, bright=1.0):
    x = np.arange(int(dur_ * SR)) / SR; f = mf(m_)
    s = sum(np.sin(2 * np.pi * f * h * x) * (bright ** (h - 1)) / h for h in (1, 2, 3, 4)) * np.exp(-x * 7)
    place(music, at, (s * np.minimum(1, x * 300)).astype(np.float32), g)
def kick(at, g=0.12):
    x = np.arange(int(0.25 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (46 + 80 * np.exp(-x * 32)) * x) * np.exp(-x * 13)).astype(np.float32), g)
def tick(at, g=0.03):
    x = np.arange(int(0.03 * SR)) / SR; s = rngm.normal(0, 1, len(x)) * np.exp(-x * 260)
    s = s - np.convolve(s, np.ones(3) / 3, mode="same"); place(music, at, s.astype(np.float32), g)
def hiss(at, d, g=0.03):
    x = np.arange(int(d * SR)) / SR; s = rngm.normal(0, 1, len(x)); s = s - np.convolve(s, np.ones(8) / 8, mode="same")
    env = np.minimum(1, x / 0.3) * np.minimum(1, (d - x) / 0.3); place(music, at, (s * env).astype(np.float32), g)
def crunch(at, g=0.12, d=0.5):
    x = np.arange(int(d * SR)) / SR; s = rngm.normal(0, 1, len(x)) * (rngm.random(len(x)) < 0.08) * np.exp(-x * 7)
    s = np.convolve(s, np.ones(5) / 5, mode="same"); place(music, at, s.astype(np.float32), g)
    kick(at, g * 0.8)
def snap(at, g=0.2):
    x = np.arange(int(0.12 * SR)) / SR; s = rngm.normal(0, 1, len(x)) * np.exp(-x * 60)
    place(music, at, s.astype(np.float32), g); kick(at, g * 0.6)
def clunk(at, g=0.08):
    x = np.arange(int(0.2 * SR)) / SR
    s = (np.sin(2 * np.pi * 180 * x) + 0.5 * np.sin(2 * np.pi * 413 * x)) * np.exp(-x * 30)
    place(music, at, s.astype(np.float32), g)
BPM = 112; Q = 60 / BPM
BASS = [38, 38, 41, 36]  # D D F C
LEAD = [[62, 65, 69, 65], [62, 65, 69, 72], [65, 69, 72, 69], [64, 67, 72, 67]]
b = 0
while b * Q * 4 < total:
    c = b % 4; t0 = b * Q * 4
    for j in range(4):
        tj = t0 + j * Q
        if tj < total - 0.2:
            kick(tj, 0.07 if j % 2 == 0 else 0.045)
            pluck(tj, BASS[c], 0.06, 0.45, 0.5); pluck(tj + Q / 2, BASS[c] + 12, 0.03, 0.3, 0.5)
            pluck(tj + Q / 4 * 3, LEAD[c][j], 0.018, 0.35, 0.3)
    for j in range(16):
        tick(t0 + j * Q / 4, 0.02 if j % 4 else 0.035)
    b += 1
hook_hit(music, 0.32)
for typ in ("hook", "concrete", "bone"):
    ln = SC[typ]; a = 0.0 if typ == "hook" else ln["_s"]; hiss(a, ln["_se"] - a, 0.02)
co = SC["concrete"]; crunch(co["_s"] + kw(co, "crushes") + 0.15, 0.16, 0.7)
for k in range(5): tick(co["_s"] + kw(co, "crushes") - 0.4 + k * 0.08, 0.06)
bo = SC["bone"]; clunk(bo["_s"] + kw(bo, "200") + 0.25, 0.1)
sn = SC["snap"]; snap(sn["_s"] + kw(sn, "snaps"), 0.22); clunk(sn["_s"] + kw(sn, "holds") + 0.85, 0.1)
for i, ln in enumerate(LINES):
    if i > 0: whoosh(music, ln["_s"], 0.08, 0.28); clunk(ln["_s"], 0.04)
en = SC["end"]; c0 = en["_s"] + wt(en, 2)
for j, m_ in enumerate((62, 65, 69, 74)): pluck(c0 + j * 0.06, m_, 0.05, 0.8, 0.6)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.45)

# ---------------- captions ----------------
groups = caption_groups(words, 3)
_CW = {}
def cap_word(wd, size):
    k = (wd, size)
    if k not in _CW:
        f = font("H", size, 900); tw = f.getlength(wd); pad = 12
        im = Image.new("L", (int(tw + 2 * pad), int(size * 1.4 + 2 * pad)), 0)
        ImageDraw.Draw(im).text((pad, pad + size * 0.7), wd, font=f, fill=255, anchor="lm")
        _CW[k] = (np.asarray(im).astype(np.float32) / 255, int(tw), pad)
    return _CW[k]
def caption(img, t):
    gi, g = group_at(groups, words, max(t, 0.12))
    if g is None: return
    ws = [words[i][0].upper() for i in g]; size = 92; gap = 26
    def width(sz): return sum(cap_word(w_, sz)[1] for w_ in ws) + gap * (len(ws) - 1)
    while width(size) > 880 and size > 50: size -= 4
    tw = width(size); x0, x1 = (W - tw) / 2 - 36, (W + tw) / 2 + 36; y0, y1 = CAP_Y - size * 0.72, CAP_Y + size * 0.72
    img[int(y0) + 8:int(y1) + 8, int(x0) + 8:int(x1) + 8] *= 0.82
    img[int(y0):int(y1), int(x0):int(x1)] = WHITE
    cv2.rectangle(img, P((x0, y0)), P((x1, y1)), INK, 4, cv2.LINE_AA, 3)
    x = (W - tw) / 2
    for i, w_ in zip(g, ws):
        m, tw_, pad = cap_word(w_, size); act = words[i][1] <= t < words[i][2]
        h, w = m.shape; xx0, yy0 = int(x - pad), int(CAP_Y - h / 2 + 2)
        if act:
            img[int(y0) + 10:int(y1) - 9, int(x - 10):int(x + tw_ + 10)] = ORANGE
        col = np.array(WHITE if act else INK, np.float32)
        img[yy0:yy0 + h, xx0:xx0 + w] = img[yy0:yy0 + h, xx0:xx0 + w] * (1 - m[..., None]) + col * m[..., None]
        x += tw_ + gap

# ---------------- frame ----------------
TR = 0.3
def scene_img(ln, lt, t):
    img = SHEET.copy(); i = LINES.index(ln); header_sheet_no(img, i)
    SCN[ln["scene"]["type"]](img, lt, t, ln); return img
def frame_img(t, fi):
    ln = line_at(t); i = LINES.index(ln); lt = t - ln["_s"] if i else t
    img = scene_img(ln, lt, t)
    if i > 0 and lt < TR:
        prev = LINES[i - 1]; old = scene_img(prev, prev["_se"] - prev["_s"] + lt, t)
        u = eout(lt / TR); yo = int(H * (1 - u))
        out = old.copy()
        if yo > 0:
            sh = np.linspace(0.75, 1.0, min(40, yo))[::-1]
            out[yo - len(sh):yo] *= sh[:, None, None]
        out[yo:] = img[:H - yo]; img = out
    caption(img, t)
    # progress: ruler scale
    y = 1822; img[y:y + 7, 90:990] = np.array(LIGHT, np.float32)
    x1 = int(90 + 900 * min(1.0, t / total))
    if x1 > 90: img[y:y + 7, 90:x1] = ORANGE
    for k in range(0, 25):
        x = 90 + int(900 * k / 24); hh = 16 if k % 4 == 0 else 9
        img[y - hh:y, x:x + 2] = INK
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
