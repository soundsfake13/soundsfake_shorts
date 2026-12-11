"""Day 74 — INDICATOR-LAB style (your stomach acid can dissolve a razor blade).
A glossy chemistry bench shot head-on, where the universal-indicator colour ramp (pH 0 red -> 7 green -> 14 violet)
IS the palette:
- wall of dark glazed teal lab tiles (bevelled faces, grout, diagonal gloss streak), black epoxy bench with a lit edge;
- glassware built from masks: every vessel (beaker, Erlenmeyer flask, J-shaped 'stomach' flask, thermometer, test
  strip) gets a translucent liquid with a moving wavy surface + surface sheen, depth shading, glass rim highlights,
  left/right shine bands and rising bubbles; objects inside the liquid are tinted by it;
- a generic double-edged steel blade (brushed gradient, bevelled edges, slotted centre) that corrodes with seeded
  pits/holes/nibbled edges, fizzes, and finally snaps into two halves;
- instruments: pH scale of 15 indicator cells with a sliding pin, digital lab balance %, timer, thermometer,
  hazard-stripe tape, hazard diamond on a white lab label, stomach-wall cross-section (acid / mucus gel gradient /
  columnar cells) with H+ and bicarbonate particles;
- fonts: Big Shoulders Display Black (headlines + captions), Martian Mono Bold (lab labels / readouts);
- cuts: an indicator-coloured liquid sheet DRAINS down the screen (wavy edge, bubbles) revealing the next scene;
  the video ends with acid rising back up so it loops into the hook;
- captions on a white lab label with a black border and an indicator-red chip on the active word;
  progress bar is the full pH rainbow;
- ending: a pH test strip is the FAKE -> TRUE switch; a drop-shaped knob slides over and the pad turns from acid red
  to neutral green.
Music: original 112 bpm A-minor 'lab' groove (marimba plucks, pizzicato bass, soft pad) + droplet plinks and fizz.
Usage: python3 engine/styles/day74_indicatorlab.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

_F = {}
def F(kind, s):
    s = max(8, int(s)); k = (kind, s)
    if k not in _F:
        if kind == "h":
            f = ImageFont.truetype(f"{FONTS}/BigShouldersDisplay-VF.ttf", int(s)); f.set_variation_by_name("Black")
        else:
            f = ImageFont.truetype(f"{FONTS}/MartianMono-VF.ttf", int(s)); f.set_variation_by_name("Bold")
        _F[k] = f
    return _F[k]

# ---------- palette ----------
PH = [(196, 22, 44), (232, 44, 46), (240, 92, 38), (246, 142, 36), (248, 192, 40), (232, 222, 52), (164, 208, 62),
      (54, 182, 86), (34, 160, 132), (36, 130, 186), (48, 92, 196), (82, 64, 178), (112, 52, 156), (124, 42, 132),
      (100, 30, 104)]
def ind(ph):
    ph = max(0.0, min(14.0, ph)); i = int(min(13, ph)); u = ph - i
    a, b = PH[i], PH[i + 1]
    return tuple(int(a[k] + (b[k] - a[k]) * u) for k in range(3))
WHITE = (244, 247, 246); INK = (14, 18, 20); HAZ = (255, 204, 0); STEEL = (176, 184, 192)
ACID = ind(1.3)

# ---------- static background: glazed tile wall + epoxy bench ----------
BENCH = 1430
def make_bg():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    T = 135; ox = (W - T * 8) / 2
    tx = (xx - ox) % T; ty = (yy + 40) % T
    base = np.array([20, 50, 56], np.float32)
    # tile face: soft pillow bevel (light top-left, dark bottom-right)
    bev = np.clip(np.minimum(tx, ty) / 10, 0, 1) - 0.35 * np.clip(1 - np.minimum(T - tx, T - ty) / 10, 0, 1)
    rng = np.random.default_rng(74)
    tid = ((xx - ox) // T).astype(int) * 31 + ((yy + 40) // T).astype(int) * 17
    var = (np.sin(tid * 12.9898) * 43758.5453) % 1
    face = base * (0.86 + 0.16 * var[..., None]) * (0.92 + 0.12 * bev[..., None])
    grout = (np.minimum(tx, ty) < 4) | (np.minimum(T - tx, T - ty) < 2)
    img = np.where(grout[..., None], np.array([8, 22, 25], np.float32), face)
    # gloss streak + top light
    streak = np.exp(-(((xx * 0.55 + yy * 0.45) - 820) / 120) ** 2) * 0.22 + np.exp(-(((xx * 0.55 + yy * 0.45) - 1010) / 40) ** 2) * 0.12
    img = img * (1 + streak[..., None]) + 60 * streak[..., None]
    light = 0.55 + 0.6 * np.exp(-((xx - W / 2) / 760) ** 2 - ((yy - 520) / 1100) ** 2)
    img = img * light[..., None]
    n = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.7)
    img += n[..., None] * 3
    # bench
    img[BENCH:BENCH + 26] = np.array([64, 70, 74], np.float32) * (1 - (yy[BENCH:BENCH + 26] - BENCH) / 40)[..., None] + 10
    img[BENCH:BENCH + 3] = np.array([150, 162, 168], np.float32)
    fr = yy[BENCH + 26:] - BENCH - 26
    img[BENCH + 26:] = np.array([16, 18, 20], np.float32) * (1 - 0.25 * fr / 500)[..., None] + n[BENCH + 26:, :, None] * 2.5
    # bench top reflection of the wall glow
    img[BENCH - 0:BENCH + 26] += 0
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).convert("RGBA")
BG = make_bg()

# ---------- text ----------
def fit(text, kind, size, maxw):
    f = F(kind, size)
    while f.getlength(text) > maxw and size > 20: size -= 4; f = F(kind, size)
    return f, size

def htext(im, text, y, size, fill=WHITE, kind="h", cx=W // 2, a=1.0, sc=1.0, shadow=True, maxw=W - 110):
    f, size = fit(text, kind, int(size), maxw)
    if sc != 1.0: f = F(kind, max(10, int(size * sc)))
    tw = f.getlength(text); x = cx - tw / 2; yy = y - (size * sc - size) / 2
    L = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(L)
    if shadow: d.text((x + 5, yy + 7), text, font=f, fill=(0, 0, 0, int(150 * a)))
    d.text((x, yy), text, font=f, fill=fill + (int(255 * a),))
    im.alpha_composite(L)
    return size

def slam(im, lines, lt, y0, gap=10, instant=False):
    """lines: [(text, size, color)] — each slams in (scale 1.3 -> 1) with a short stagger."""
    y = y0
    for j, (tx, s, col) in enumerate(lines):
        u = 1.0 if instant else eout((lt - 0.05 - j * 0.09) / 0.2)
        if u > 0: htext(im, tx, y, s, col, a=min(1, u * 1.4), sc=1 + 0.3 * (1 - u))
        y += s + gap
    return y

def tag(im, text, cx, cy, size=30, fg=INK, bg=WHITE, border=INK, a=1.0, pad=16):
    f = F("m", size); tw = f.getlength(text)
    L = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(L)
    box = [cx - tw / 2 - pad, cy - size * 0.75 - pad * 0.6, cx + tw / 2 + pad, cy + size * 0.75 + pad * 0.6]
    d.rounded_rectangle([box[0] + 4, box[1] + 6, box[2] + 4, box[3] + 6], radius=10, fill=(0, 0, 0, int(110 * a)))
    d.rounded_rectangle(box, radius=10, fill=bg + (int(255 * a),), outline=border + (int(255 * a),) if border else None, width=4)
    d.text((cx - tw / 2, cy - size * 0.68), text, font=f, fill=fg + (int(255 * a),))
    im.alpha_composite(L)

# ---------- glass from masks ----------
_MASKS = {}
def mask_cache(key, fn):
    if key not in _MASKS:
        m = fn().astype(bool); ys, xs = np.where(m)
        x0, x1, y0, y1 = xs.min() - 10, xs.max() + 11, ys.min() - 10, ys.max() + 11
        sub = m[y0:y1, x0:x1]
        k = np.ones((3, 3), np.uint8)
        dil = cv2.dilate(sub.astype(np.uint8), k, iterations=6).astype(bool)
        ero = cv2.erode(sub.astype(np.uint8), k, iterations=3).astype(bool)
        left = np.cumsum(sub, axis=1); right = np.cumsum(sub[:, ::-1], axis=1)[:, ::-1]
        _MASKS[key] = dict(m=sub, x0=x0, y0=y0, rim=dil & ~sub, inner=sub & ~ero, left=left, right=right,
                           Y=np.mgrid[y0:y1, x0:x1][0].astype(np.float32), X=np.mgrid[y0:y1, x0:x1][1].astype(np.float32),
                           top=ys.min(), bot=ys.max(), xl=xs.min(), xr=xs.max())
    return _MASKS[key]

def glass(im, M, level, color, t, alpha=0.62, wave=1.0, bubbles=10, seed=0, bub_rate=0.6):
    """Composite a glass vessel (mask M) with liquid up to `level` (y px) of `color` onto PIL RGBA `im`."""
    x0, y0 = M["x0"], M["y0"]; h, w = M["m"].shape
    arr = np.asarray(im.crop((x0, y0, x0 + w, y0 + h))).astype(np.float32)
    rgb = arr[..., :3]
    m = M["m"]; X, Y = M["X"], M["Y"]
    rgb[m] = rgb[m] * 0.9 + 255 * 0.05
    if level is not None:
        s = level + wave * (6 * np.sin(X * 0.028 + t * 3.6) + 3 * np.sin(X * 0.071 - t * 5.9))
        liq = m & (Y > s)
        col = np.array(color, np.float32)
        depth = np.clip((Y - level) / max(1, M["bot"] - level), 0, 1)
        shade = (1.08 - 0.35 * depth)[..., None]
        rgb[:] = np.where(liq[..., None], rgb * (1 - alpha) + col * shade * alpha, rgb)
        sheen = liq & (Y < s + 9)
        rgb[sheen] = rgb[sheen] * 0.45 + np.minimum(255, col * 1.25 + 70) * 0.55
        # glow of liquid
    # shine bands
    L, R = M["left"], M["right"]
    band = m & (L > 14) & (L < 40)
    rgb[band] = rgb[band] * 0.72 + 255 * 0.28
    band2 = m & (R > 12) & (R < 20)
    rgb[band2] = rgb[band2] * 0.8 + 255 * 0.2
    rgb[M["inner"]] = rgb[M["inner"]] * 0.55 + np.array([210, 236, 240]) * 0.45
    rim = M["rim"]
    arr[..., :3] = rgb
    arr[rim, :3] = arr[rim, :3] * 0.35 + np.array([236, 246, 248]) * 0.65
    arr[rim, 3] = 255
    im.paste(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)), (x0, y0))
    if level is not None and bubbles:
        d = ImageDraw.Draw(im); rng = np.random.default_rng(seed)
        for k in range(bubbles):
            bx = rng.uniform(M["xl"] + 30, M["xr"] - 30); ph = rng.uniform(0, 1); sp = rng.uniform(0.6, 1.4) * bub_rate
            r = rng.uniform(4, 11)
            u = (t * sp + ph) % 1
            by = M["bot"] - 20 - u * (M["bot"] - level - 20)
            bx2 = bx + 8 * math.sin(t * 5 + k)
            iy, ix = int(by) - y0, int(bx2) - x0
            if 0 <= iy < h and 0 <= ix < w and m[iy, ix] and by > level + 12:
                d.ellipse([bx2 - r, by - r, bx2 + r, by + r], outline=(255, 255, 255, 200), width=2)
                d.ellipse([bx2 - r * 0.45, by - r * 0.6, bx2 - r * 0.05, by - r * 0.2], fill=(255, 255, 255, 220))

def beaker_mask(cx, base, w, h):
    def fn():
        m = np.zeros((H, W), np.uint8)
        x0, x1, y0 = cx - w // 2, cx + w // 2, base - h
        cv2.rectangle(m, (x0, y0), (x1, base - 50), 1, -1)
        cv2.rectangle(m, (x0 + 50, y0), (x1 - 50, base), 1, -1)
        cv2.circle(m, (x0 + 50, base - 50), 50, 1, -1); cv2.circle(m, (x1 - 50, base - 50), 50, 1, -1)
        # lip flare + spout
        cv2.rectangle(m, (x0 - 12, y0), (x1 + 12, y0 + 16), 1, -1)
        pts = np.array([[x0 - 12, y0], [x0 - 40, y0 - 18], [x0 - 26, y0 + 22], [x0, y0 + 26]], np.int32)
        cv2.fillPoly(m, [pts], 1)
        return m
    return mask_cache(("beaker", cx, base, w, h), fn)

def beaker_ticks(im, cx, base, w, h, n=5, labels=True):
    d = ImageDraw.Draw(im); f = F("m", 22)
    x1 = cx + w // 2 - 34
    for k in range(1, n + 1):
        y = base - 40 - (h - 120) * k / (n + 0.5)
        d.line([x1 - 46, y, x1, y], fill=(255, 255, 255, 210), width=4)
        for q in range(1, 4):
            yq = y + (h - 120) / (n + 0.5) * q / 4
            d.line([x1 - 20, yq, x1, yq], fill=(255, 255, 255, 150), width=3)
        if labels and k >= 2: d.text((x1 - 150, y - 15), f"{k * 100}", font=f, fill=(255, 255, 255, 210))
    d.text((cx - w // 2 + 54, base - h + 40), "mL", font=F("m", 24), fill=(255, 255, 255, 190))

def flask_mask(cx, base, w, h):
    def fn():
        m = np.zeros((H, W), np.uint8); neck = int(w * 0.22); nh = int(h * 0.34)
        pts = np.array([[cx - neck // 2, base - h], [cx + neck // 2, base - h], [cx + neck // 2, base - h + nh],
                        [cx + w // 2, base - 40], [cx - w // 2, base - 40], [cx - neck // 2, base - h + nh]], np.int32)
        cv2.fillPoly(m, [pts], 1)
        cv2.rectangle(m, (cx - w // 2 + 30, base - 60), (cx + w // 2 - 30, base), 1, -1)
        cv2.circle(m, (cx - w // 2 + 34, base - 34), 34, 1, -1); cv2.circle(m, (cx + w // 2 - 34, base - 34), 34, 1, -1)
        cv2.rectangle(m, (cx - neck // 2 - 12, base - h), (cx + neck // 2 + 12, base - h + 18), 1, -1)
        return m
    return mask_cache(("flask", cx, base, w, h), fn)

def stomach_mask(cx, cy, s):
    """J-shaped vessel: union of circles along a curve with varying radius, plus an inlet tube."""
    def fn():
        m = np.zeros((H, W), np.uint8)
        for k in range(160):
            u = k / 159
            a = math.pi * (1.05 + 1.15 * u)
            x = cx + s * (0.15 + 0.55 * math.cos(a) * (1 - 0.15 * u)) + s * 0.35 * u
            y = cy - s * 0.65 + s * 1.05 * (u ** 0.8) * 0.9 - s * 0.25 * math.sin(u * math.pi) * 0 + s * 0.45 * math.sin(a) * -1
            r = s * (0.22 + 0.2 * math.sin(math.pi * min(1, u * 1.2))) * (1.0 - 0.45 * max(0, u - 0.75) / 0.25)
            cv2.circle(m, (int(x), int(y)), int(r), 1, -1)
        return m
    return mask_cache(("stomach", cx, cy, s), fn)

def tube_mask(x, y0, y1, r):
    def fn():
        m = np.zeros((H, W), np.uint8)
        cv2.rectangle(m, (x - r, y0), (x + r, y1), 1, -1); cv2.circle(m, (x, y1), int(r * 1.8), 1, -1)
        return m
    return mask_cache(("tube", x, y0, y1, r), fn)

# ---------- the blade ----------
_BL = {}
def blade_parts(L):
    if L in _BL: return _BL[L]
    Hh = int(L * 0.42); rng = np.random.default_rng(7)
    base = Image.new("L", (L, Hh), 0); d = ImageDraw.Draw(base)
    d.rounded_rectangle([0, 0, L - 1, Hh - 1], radius=int(Hh * 0.12), fill=255)
    cy = Hh // 2
    # slotted centre + notches (generic)
    d.rounded_rectangle([L * 0.2, cy - Hh * 0.07, L * 0.8, cy + Hh * 0.07], radius=int(Hh * 0.07), fill=0)
    for cxr, rr in ((0.5, 0.15), (0.3, 0.1), (0.7, 0.1)):
        d.ellipse([L * cxr - Hh * rr, cy - Hh * rr, L * cxr + Hh * rr, cy + Hh * rr], fill=0)
    for cxr in (0.5,):
        d.ellipse([L * cxr - Hh * 0.08, -Hh * 0.08, L * cxr + Hh * 0.08, Hh * 0.08], fill=0)
        d.ellipse([L * cxr - Hh * 0.08, Hh - Hh * 0.08, L * cxr + Hh * 0.08, Hh + Hh * 0.08], fill=0)
    d.ellipse([-Hh * 0.06, cy - Hh * 0.06, Hh * 0.06, cy + Hh * 0.06], fill=0)
    d.ellipse([L - Hh * 0.06, cy - Hh * 0.06, L + Hh * 0.06, cy + Hh * 0.06], fill=0)
    yy, xx = np.mgrid[0:Hh, 0:L].astype(np.float32)
    brushed = cv2.GaussianBlur(rng.normal(0, 1, (Hh, L)).astype(np.float32), (0, 0), sigmaX=18, sigmaY=0.6)
    grad = 0.82 + 0.22 * np.cos((xx / L - 0.35) * 2.4) + 0.05 * brushed
    edge = np.minimum(yy, Hh - 1 - yy)
    bevel = np.clip(1 - edge / (Hh * 0.09), 0, 1)
    col = np.array(STEEL, np.float32)[None, None] * grad[..., None]
    col = col * (1 - bevel[..., None] * 0.2) + 255 * bevel[..., None] * np.where(yy < cy, 0.5, 0.15)[..., None]
    pits = [(rng.uniform(0, L), rng.uniform(0, Hh), rng.uniform(1.5, 5), rng.uniform(0, 1)) for _ in range(700)]
    holes = [(rng.uniform(0.05, 0.95) * L, rng.choice([rng.uniform(0, 0.14), rng.uniform(0.86, 1)]) * Hh,
              rng.uniform(4, Hh * 0.08), rng.uniform(0.15, 1)) for _ in range(90)]
    _BL[L] = (np.asarray(base).astype(np.float32) / 255, col, pits, holes, Hh)
    return _BL[L]

def blade_img(L, ero=0.0):
    a, col, pits, holes, Hh = blade_parts(L)
    al = Image.fromarray((a * 255).astype(np.uint8)); d = ImageDraw.Draw(al)
    for x, y, r, th in holes:
        if th < ero: rr = r * min(1, (ero - th) * 4 + 0.3); d.ellipse([x - rr, y - rr, x + rr, y + rr], fill=0)
    c = Image.fromarray(np.clip(col * (1 - 0.35 * ero) + np.array([60, 40, 30]) * 0.35 * ero, 0, 255).astype(np.uint8))
    dc = ImageDraw.Draw(c)
    for x, y, r, th in pits:
        if th < ero * 1.3: dc.ellipse([x - r, y - r, x + r, y + r], fill=(82 + int(30 * th), 74, 70))
    img = c.convert("RGBA"); img.putalpha(al)
    return img

def paste_rot(im, sprite, cx, cy, ang, shadow=True):
    r = sprite.rotate(ang, resample=Image.BICUBIC, expand=True)
    if shadow:
        sh = Image.new("RGBA", r.size, (0, 0, 0, 0)); sh.putalpha(r.getchannel("A").point(lambda v: v * 0.45))
        sh = sh.filter(ImageFilter.GaussianBlur(8))
        im.alpha_composite(sh, (int(cx - r.width / 2 + 10), int(cy - r.height / 2 + 14)))
    im.alpha_composite(r, (int(cx - r.width / 2), int(cy - r.height / 2)))

def fizz(im, cx, cy, wid, t, n=26, seed=3, a=1.0, top=None):
    d = ImageDraw.Draw(im); rng = np.random.default_rng(seed)
    for k in range(n):
        x = cx + rng.uniform(-wid / 2, wid / 2); ph = rng.uniform(0, 1); sp = rng.uniform(1.2, 2.4)
        u = (t * sp + ph) % 1; y = cy - u * rng.uniform(140, 300)
        if top is not None and y < top: continue
        r = 2 + 5 * u
        d.ellipse([x - r + 4 * math.sin(t * 9 + k), y - r, x + r + 4 * math.sin(t * 9 + k), y + r],
                  outline=(255, 255, 255, int(220 * a * (1 - u * 0.6))), width=2)

def hazard_diamond(im, cx, cy, s, a=1.0):
    L = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(L)
    pts = [(cx, cy - s), (cx + s, cy), (cx, cy + s), (cx - s, cy)]
    d.polygon(pts, fill=(255, 255, 255, int(255 * a)), outline=(214, 30, 40, int(255 * a)))
    inner = [(cx, cy - s + 10), (cx + s - 10, cy), (cx, cy + s - 10), (cx - s + 10, cy)]
    d.line(inner + [inner[0]], fill=(214, 30, 40, int(255 * a)), width=max(4, int(s * 0.09)))
    # pictogram: two drops falling on a bitten bar
    for dx in (-0.28, 0.22):
        x = cx + dx * s; y = cy - 0.32 * s; r = s * 0.09
        d.ellipse([x - r, y - r * 0.2, x + r, y + r * 1.8], fill=INK + (int(255 * a),))
        d.polygon([(x - r * 0.8, y + r * 0.2), (x + r * 0.8, y + r * 0.2), (x, y - r * 1.4)], fill=INK + (int(255 * a),))
    d.rectangle([cx - 0.45 * s, cy + 0.12 * s, cx + 0.45 * s, cy + 0.3 * s], fill=INK + (int(255 * a),))
    for k in range(4):
        x = cx - 0.36 * s + k * 0.24 * s
        d.ellipse([x - 0.06 * s, cy + 0.06 * s, x + 0.06 * s, cy + 0.18 * s], fill=(255, 255, 255, int(255 * a)))
    im.alpha_composite(L)

def hazard_tape(im, y, h=64, text=None, a=1.0, shift=0.0):
    L = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(L)
    d.rectangle([0, y, W, y + h], fill=HAZ + (int(255 * a),))
    for k in range(-2, 24):
        x = k * 70 + (shift % 70)
        d.polygon([(x, y), (x + 34, y), (x + 34 - h, y + h), (x - h, y + h)], fill=INK + (int(255 * a),))
    im.alpha_composite(L)
    if text: tag(im, text, W // 2, y + h // 2, 30, a=a)

def ph_scale(im, y, lt, pin=None, label=None, x0=60, cw=64, reveal=True):
    d = ImageDraw.Draw(im); f = F("m", 26)
    d.rounded_rectangle([x0 - 14, y - 14, x0 + cw * 15 + 14, y + 104], radius=18, fill=(10, 14, 16, 220), outline=(230, 240, 240, 255), width=4)
    for k in range(15):
        u = 1.0 if not reveal else eout((lt * 24 - k) / 3)
        if u <= 0: continue
        hh = 64 * u
        d.rounded_rectangle([x0 + k * cw + 3, y + 64 - hh, x0 + (k + 1) * cw - 3, y + 64], radius=8, fill=PH[k] + (255,))
        tw = f.getlength(str(k)); d.text((x0 + k * cw + cw / 2 - tw / 2, y + 70), str(k), font=f, fill=WHITE + (255,))
    if pin is not None:
        px = x0 + (pin + 0.5) * cw
        col = ind(pin)
        d.polygon([(px - 26, y - 64), (px + 26, y - 64), (px, y - 18)], fill=WHITE + (255,), outline=INK + (255,))
        d.ellipse([px - 12, y - 52, px + 12, y - 28], fill=col + (255,))
        if label: tag(im, label, int(min(max(px, 200), W - 200)), y - 110, 30, bg=col, fg=WHITE if pin < 2.5 or pin > 9 else INK)

def readout(im, x0, y0, w, h, title, value, col=(255, 90, 60)):
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([x0 + 6, y0 + 10, x0 + w + 6, y0 + h + 10], radius=22, fill=(0, 0, 0, 120))
    d.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=22, fill=(222, 228, 226, 255), outline=INK + (255,), width=5)
    d.rounded_rectangle([x0 + 22, y0 + 56, x0 + w - 22, y0 + h - 22], radius=12, fill=(12, 20, 18, 255))
    f = F("m", 26); d.text((x0 + 26, y0 + 14), title, font=f, fill=INK + (255,))
    fs = int((h - 100) * 0.9); fv = F("m", fs)
    while fv.getlength(value) > w - 80: fs -= 4; fv = F("m", fs)
    tw = fv.getlength(value)
    d.text((x0 + w - 44 - tw, y0 + 56 + (h - 78 - fs) / 2 - fs * 0.1), value, font=fv, fill=col + (255,))

# ---------- scenes ----------
class Ctx: pass

def sc_hook(im, lt, dur, t):
    slam(im, [("YOUR STOMACH ACID", 128, WHITE), ("CAN DISSOLVE", 128, WHITE), ("A RAZOR BLADE", 158, ind(1.6))], lt, 150, instant=True)
    cx, base, w, h = 540, BENCH + 4, 560, 720
    M = beaker_mask(cx, base, w, h)
    lvl = base - h + 170
    ang = -14 + 6 * math.sin(t * 1.3); by = 1150 + 10 * math.sin(t * 1.7)
    paste_rot(im, blade_img(400, 0.08), cx - 10, by, ang, shadow=False)
    glass(im, M, lvl, ACID, t, alpha=0.46, bubbles=16, seed=1, bub_rate=0.8)
    fizz(im, cx - 10, by - 40, 340, t, 34, top=lvl + 14)
    beaker_ticks(im, cx, base, w, h)
    tag(im, "HCl · pH 1", cx - 80, base - 120, 34, bg=WHITE)
    hazard_diamond(im, cx + 160, base - 126, 54)
    return dict(liq=ACID)

def sc_tease(im, lt, dur, t):
    slam(im, [("SO WHY DOESN'T IT", 120, WHITE), ("DISSOLVE YOU?", 170, ind(7.2))], lt, 170)
    M = stomach_mask(560, 1010, 420)
    glass(im, M, M["top"] + (M["bot"] - M["top"]) * 0.42, ACID, t, alpha=0.6, bubbles=14, seed=4)
    u = eout((lt - 0.35) / 0.3)
    if u > 0:
        tag(im, "WAIT FOR IT…", 540, 1360, 40, bg=HAZ, a=u)
    # question-mark bubbles rising from the vessel
    d = ImageDraw.Draw(im)
    for k in range(3):
        q = (t * 0.5 + k / 3) % 1; x = 300 + k * 230 + 30 * math.sin(t * 2 + k); y = 1180 - q * 520
        f = F("h", int(60 + 50 * q)); a = int(255 * min(1, (1 - q) * 2) * min(1, q * 5))
        d.text((x, y), "?", font=f, fill=(255, 255, 255, a))
    return dict(liq=ind(7))

def sc_ph(im, lt, dur, t):
    slam(im, [("HYDROCHLORIC ACID", 130, ind(1.0))], lt, 150)
    u = eout((lt - 0.25) / 0.25)
    if u > 0: htext(im, "THE STOMACH'S KEY INGREDIENT", 300, 54, WHITE, kind="m", a=u, maxw=W - 140)
    pin = 7 - 5.5 * ease((lt - 0.7) / 1.0)
    ph_scale(im, 560, lt, pin=pin if lt > 0.35 else None, label=f"pH {pin:.1f}" if lt < 1.7 else "pH ≈ 1–2")
    # flask + HCl element-style tile
    M = flask_mask(380, BENCH + 4, 440, 600)
    glass(im, M, BENCH - 300, ind(max(1.3, pin)), t, alpha=0.62, bubbles=10, seed=5)
    tag(im, "STOMACH JUICE", 380, BENCH - 150, 26)
    a2 = eout((lt - 0.45) / 0.3)
    if a2 > 0:
        L = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(L)
        x0, y0 = 680, 880; s = 300
        d.rounded_rectangle([x0 + 8, y0 + 12, x0 + s + 8, y0 + s + 12], radius=24, fill=(0, 0, 0, int(120 * a2)))
        d.rounded_rectangle([x0, y0, x0 + s, y0 + s], radius=24, fill=ind(1.0) + (int(255 * a2),), outline=WHITE + (int(255 * a2),), width=6)
        d.text((x0 + 22, y0 + 16), "ACID", font=F("m", 30), fill=WHITE + (int(255 * a2),))
        f = F("h", 170); tw = f.getlength("HCl")
        d.text((x0 + s / 2 - tw / 2, y0 + 70), "HCl", font=f, fill=WHITE + (int(255 * a2),))
        im.alpha_composite(L)
    return dict(liq=ind(1.0))

def tl_hours(lt, dur, a, b):
    return a + (b - a) * ease(lt / max(0.1, dur))

def sc_lab(im, lt, dur, t):
    slam(im, [("1997 LAB TEST", 150, HAZ)], lt, 140)
    hazard_tape(im, 352, 60, "LAB ONLY · DON'T TRY THIS", shift=t * 40)
    cx, base, w, h = 430, BENCH + 4, 540, 620
    M = beaker_mask(cx, base, w, h); lvl = base - h + 150
    drop = eout((lt - 0.15) / 0.75)
    by = 520 + (1150 - 520) * drop; ang = -60 + 48 * drop
    if by < lvl: paste_rot(im, blade_img(330, 0.0), cx, by, ang)
    else: paste_rot(im, blade_img(330, 0.05 * min(1, lt / dur)), cx, by, ang, shadow=False)
    glass(im, M, lvl, ind(1.5), t, alpha=0.58, bubbles=12, seed=6)
    if by >= lvl: fizz(im, cx, by - 30, 300, t, 22, seed=8, top=lvl + 14)
    if by < lvl: d = ImageDraw.Draw(im); d.line([cx, 440, cx, by - 60], fill=(220, 228, 230, 200), width=3)
    # splash ring
    sp = (lt - 0.15 - 0.75 * 0.62)
    if 0 < sp < 0.5:
        d = ImageDraw.Draw(im); r = 40 + 300 * sp
        d.ellipse([cx - r, lvl - r * 0.12, cx + r, lvl + r * 0.12], outline=(255, 255, 255, int(255 * (1 - sp * 2))), width=4)
    beaker_ticks(im, cx, base, w, h)
    # thermometer
    TM = tube_mask(790, 560, 1300, 16)
    temp = ease((lt - 0.3) / 1.2)
    glass(im, TM, 1300 - 640 * temp, (226, 40, 40), t, alpha=0.95, wave=0, bubbles=0)
    d = ImageDraw.Draw(im)
    for k in range(8):
        y = 1240 - k * 80; d.line([818, y, 846, y], fill=(255, 255, 255, 220), width=3)
    tag(im, "37 °C", 900, 640, 40, bg=(226, 40, 40), fg=WHITE, a=min(1, temp * 2))
    tag(im, "BODY TEMP", 900, 720, 24, a=min(1, temp * 2))
    hrs = tl_hours(lt, dur, 0, 12)
    readout(im, 700, 860, 330, 200, "TIME", f"{int(hrs):02d}:{int((hrs % 1) * 60):02d}", col=(120, 255, 170))
    return dict(liq=ind(1.5))

SNAP = {}
def sc_result(im, lt, dur, t):
    i = Ctx.i; s0 = LINES[i]["_s"]
    if i not in SNAP:
        st = [w[1] for w in words if w[3] == i and w[0].lower().startswith("snap")]
        SNAP[i] = (st[0] - s0) if st else dur * 0.8
    tsnap = SNAP[i]
    k = ease((lt - 0.2) / max(0.5, tsnap - 1.0))
    pct = 100 - 37 * k
    readout(im, 120, 140, 840, 300, "BLADE WEIGHT · 24 h", f"{pct:.0f}%", col=ind(1.2) if k > 0.98 else (255, 120, 80))
    readout(im, 760, 470, 260, 150, "HOURS", f"{12 + 12 * k:.0f}", col=(120, 255, 170))
    if k > 0.98:
        u = back((lt - (0.2 + max(0.5, tsnap - 1.0))) / 0.25)
        if u > 0: tag(im, "−37%", 300, 545, int(60 * min(1.2, u)), bg=ind(1.0), fg=WHITE)
    # watch-glass dish with acid
    d = ImageDraw.Draw(im)
    cx, cy = 540, 1080
    d.ellipse([cx - 440, cy + 90, cx + 440, cy + 190], fill=(0, 0, 0, 110))
    d.ellipse([cx - 420, cy - 10, cx + 420, cy + 170], fill=ind(1.4) + (150,), outline=(236, 246, 248, 255), width=6)
    d.arc([cx - 380, cy + 10, cx + 380, cy + 150], 200, 340, fill=(255, 255, 255, 140), width=5)
    ero = 0.2 + 0.8 * k
    bl = blade_img(600, ero)
    ds = lt - tsnap
    if ds < 0:
        paste_rot(im, bl, cx, cy + 40 + 4 * math.sin(t * 3), 4)
        fizz(im, cx, cy + 60, 520, t, 30, seed=11)
    else:
        u = eout(ds / 0.35)
        bw, bh = bl.size
        jag = [(bw * 0.5 + (16 if j % 2 else -16), j * bh / 6) for j in range(7)]
        mk = Image.new("L", bl.size, 0); ImageDraw.Draw(mk).polygon([(0, 0)] + jag + [(0, bh)], fill=255)
        left = bl.copy(); la = Image.composite(bl.getchannel("A"), Image.new("L", bl.size, 0), mk); left.putalpha(la)
        right = bl.copy(); ra = Image.composite(Image.new("L", bl.size, 0), bl.getchannel("A"), mk); right.putalpha(ra)
        paste_rot(im, left, cx - 130 * u, cy + 40 + 24 * u, 4 + 14 * u)
        paste_rot(im, right, cx + 130 * u, cy + 40 + 12 * u, 4 - 12 * u)
        if ds < 0.5:
            rng = np.random.default_rng(12)
            for q in range(14):
                a_ = rng.uniform(0, 2 * math.pi); v = rng.uniform(150, 420)
                x = cx + math.cos(a_) * v * ds; y = cy + 40 + math.sin(a_) * v * ds + 600 * ds * ds
                d.polygon([(x, y - 6), (x + 5, y), (x, y + 6), (x - 5, y)], fill=(230, 236, 240, int(255 * (1 - ds * 2))))
        su = back(ds / 0.22)
        htext(im, "SNAP!", 700, 170 * min(1.15, su) if su > 0 else 10, HAZ, a=min(1, ds * 6))
    return dict(liq=ind(1.4))

def stomach_wall(im, t, lt, y0=420, y1=1400, renew=False):
    """Cross-section: acid lumen / mucus gel (pH gradient) / columnar cells."""
    x0, x1 = 70, W - 70
    ya, ym = y0 + 300, y0 + 600       # acid->mucus, mucus->cells boundary
    L = Image.new("RGBA", im.size, (0, 0, 0, 0)); d = ImageDraw.Draw(L)
    d.rounded_rectangle([x0 + 8, y0 + 12, x1 + 8, y1 + 12], radius=36, fill=(0, 0, 0, 120))
    im.alpha_composite(L)
    arr = np.zeros((y1 - y0, x1 - x0, 4), np.float32)
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    wa = ya + 10 * np.sin(xx * 0.02 + t * 1.5)
    wm = ym + 8 * np.sin(xx * 0.017 - t * 1.1 + 1)
    acid = yy < wa
    muc = (yy >= wa) & (yy < wm)
    ph = 1.6 + 5.4 * np.clip((yy - wa) / (wm - wa), 0, 1)
    ramp = np.array([ind(p) for p in np.linspace(1.6, 7, 64)], np.float32)
    idx = np.clip(((ph - 1.6) / 5.4 * 63).astype(int), 0, 63)
    col = np.where(acid[..., None], np.array(ind(1.3), np.float32) * (0.8 + 0.2 * np.sin(xx * 0.01 + yy * 0.02 + t)[..., None]),
                   ramp[idx] * 0.85 + 30)
    cells = yy >= wm
    col = np.where(cells[..., None], np.array([226, 140, 150], np.float32), col)
    arr[..., :3] = col; arr[..., 3] = 255
    # rounded panel alpha
    pm = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.rectangle(pm, (36, 0), (x1 - x0 - 36, y1 - y0), 1, -1); cv2.rectangle(pm, (0, 36), (x1 - x0, y1 - y0 - 36), 1, -1)
    for cx_, cy_ in ((36, 36), (x1 - x0 - 36, 36), (36, y1 - y0 - 36), (x1 - x0 - 36, y1 - y0 - 36)): cv2.circle(pm, (cx_, cy_), 36, 1, -1)
    arr[..., 3] *= pm
    P = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    dp = ImageDraw.Draw(P)
    # cells: columnar row(s); when renewing, the stack scrolls upward and top cells shed
    cw, chh = 86, 230
    scroll = (t * 70) % chh if renew else 0
    for row in range(-1, 3):
        for c in range(-1, 13):
            xc = c * cw + (row % 2) * cw / 2 + 8; yc = ym - y0 + row * chh - scroll + 8
            if yc + chh < ym - y0 - 60: continue
            shed = renew and yc < ym - y0 - 4
            off = 0
            if shed:
                q = (ym - y0 - yc) / chh; off = -q * 140
                a = int(255 * max(0, 1 - q * 1.5))
            else: a = 255
            if a <= 0: continue
            dp.rounded_rectangle([xc, yc + off, xc + cw - 10, yc + chh - 12 + off], radius=26, fill=(238, 160, 168, a), outline=(160, 60, 80, a), width=4)
            dp.ellipse([xc + cw / 2 - 22, yc + chh * 0.55 + off, xc + cw / 2 + 12, yc + chh * 0.55 + 40 + off], fill=(120, 50, 110, a))
            if renew and row == 2:
                pass
    # mucus gloss strands
    for k in range(6):
        yk = ya - y0 + 40 + k * 45
        pts = [(x, yk + 10 * math.sin(x * 0.012 + t + k)) for x in range(0, x1 - x0, 24)]
        dp.line(pts, fill=(255, 255, 255, 50), width=3)
    # particles: H+ falling (red, fading/greening), HCO3- rising (blue)
    rng = np.random.default_rng(21)
    fh = F("m", 22)
    for k in range(18):
        x = rng.uniform(40, x1 - x0 - 60); ph0 = rng.uniform(0, 1)
        u = (t * 0.35 + ph0) % 1; y = 30 + u * (ym - y0 - 120)
        deep = max(0.0, (y - (ya - y0)) / (ym - ya))
        a = int(255 * max(0, 1 - deep * 1.6))
        if a > 0:
            c = ind(1.0 + 6 * deep)
            dp.ellipse([x - 16, y - 16, x + 16, y + 16], fill=c + (a,), outline=(255, 255, 255, a), width=3)
            dp.text((x - 13, y - 14), "H+", font=fh, fill=(255, 255, 255, a))
    for k in range(14):
        x = rng.uniform(40, x1 - x0 - 60); ph0 = rng.uniform(0, 1)
        u = (t * 0.3 + ph0) % 1; y = (ym - y0) - u * (ym - ya) * 0.95
        a = int(255 * min(1, u * 5) * min(1, (1 - u) * 3))
        dp.ellipse([x - 12, y - 12, x + 12, y + 12], fill=(60, 120, 230, a), outline=(255, 255, 255, a), width=3)
    dp.rounded_rectangle([0, 0, x1 - x0 - 1, y1 - y0 - 1], radius=36, outline=(236, 246, 248, 255), width=7)
    im.alpha_composite(P, (x0, y0))
    return ya, ym

def sc_mucus(im, lt, dur, t):
    slam(im, [("THE MUCUS SHIELD", 140, ind(7.0))], lt, 150)
    ya, ym = stomach_wall(im, t, lt)
    u1, u2, u3 = (eout((lt - a) / 0.25) for a in (0.3, 0.6, 0.9))
    if u1 > 0: tag(im, "ACID · pH 2", 260, 480, 32, bg=ind(1.3), fg=WHITE, a=u1)
    if u2 > 0: tag(im, "MUCUS + BICARBONATE", 540, (ya + ym) // 2, 34, a=u2)
    if u3 > 0: tag(im, "pH ≈ 7 AT THE WALL", 760, ym + 90, 30, bg=ind(7.0), fg=WHITE, a=u3)
    return dict(liq=ind(7))

def sc_renew(im, lt, dur, t):
    slam(im, [("BRAND-NEW LINING", 130, WHITE), ("EVERY FEW DAYS", 130, ind(7.3))], lt, 120)
    ya, ym = stomach_wall(im, t + 3, lt, y0=480, renew=True)
    u = eout((lt - 0.4) / 0.3)
    if u > 0:
        tag(im, "OLD CELLS SHED ↑", 300, ym - 40, 30, bg=HAZ, a=u)
        tag(im, "NEW CELLS ↑", 780, 1300, 30, bg=ind(7.0), fg=WHITE, a=u)
    return dict(liq=ind(7.3))

def sc_end(im, lt, dur, t, ca=0.45):
    on = lt >= ca
    htext(im, "SOUNDS FAKE?", 160, 170, WHITE)
    # pH test strip switch
    x0, x1, y0, y1 = 120, W - 120, 560, 800
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([x0 + 8, y0 + 14, x1 + 8, y1 + 14], radius=26, fill=(0, 0, 0, 130))
    d.rounded_rectangle([x0, y0, x1, y1], radius=26, fill=WHITE + (255,), outline=INK + (255,), width=6)
    k = ease((lt - ca) / 0.35) if on else 0.0
    # pads: FAKE (red) and TRUE (turns green as the indicator develops)
    d.rounded_rectangle([x0 + 30, y0 + 30, x0 + 400, y1 - 30], radius=18, fill=ind(1.0 + 0.3 * k) + (255,))
    tcol = ind(1.0 + 6.2 * k) if on else (210, 214, 212)
    d.rounded_rectangle([x1 - 400, y0 + 30, x1 - 30, y1 - 30], radius=18, fill=tcol + (255,))
    f = F("h", 130)
    for txt, cx_, col in (("FAKE", x0 + 215, WHITE if not on else (255, 220, 220)), ("TRUE", x1 - 215, WHITE if on else (150, 156, 156))):
        tw = f.getlength(txt); d.text((cx_ - tw / 2, (y0 + y1) / 2 - 82), txt, font=f, fill=col + (255,))
    if on and k > 0.5:
        d.line([x0 + 70, (y0 + y1) / 2 + 8, x0 + 360, (y0 + y1) / 2 + 8], fill=INK + (255,), width=12)
    # drop-shaped knob sliding along
    kx = x0 + 215 + (x1 - x0 - 430) * k; ky = y1 + 70
    d.line([x0 + 215, ky, x1 - 215, ky], fill=(220, 228, 230, 200), width=8)
    d.ellipse([kx - 44, ky - 44, kx + 44, ky + 44], fill=ind(1.0 + 6.2 * k) + (255,), outline=WHITE + (255,), width=6)
    d.polygon([(kx - 32, ky - 28), (kx + 32, ky - 28), (kx, ky - 86)], fill=ind(1.0 + 6.2 * k) + (255,))
    d.ellipse([kx - 22, ky - 22, kx - 4, ky - 4], fill=(255, 255, 255, 200))
    if on:
        u = back((lt - ca - 0.15) / 0.25)
        if u > 0: htext(im, "IT'S TRUE.", 1000, 170 * min(1.1, u), ind(7.0), a=min(1, u))
        u2 = eout((lt - ca - 0.35) / 0.25)
        if u2 > 0: htext(im, "FOLLOW FOR MORE", 1200, 100, WHITE, a=u2)
    return dict(liq=ind(7))

SCENES = {"hook": sc_hook, "tease": sc_tease, "ph": sc_ph, "lab": sc_lab, "result": sc_result, "mucus": sc_mucus,
          "renew": sc_renew, "end": sc_end}

# ---------- narration ----------
voice, words, total = narrate(spec, lead=0.08)
LINES = spec["lines"]

def drain(im, u, color, t, rising=False):
    """Liquid sheet: u=0 full cover, u=1 gone (drains down). rising=True: u=0 empty, u=1 full."""
    level = (H + 60) * (u if not rising else 1 - u) - 30
    if level >= H: return
    yy = np.arange(H, dtype=np.float32)[:, None]; xx = np.arange(W, dtype=np.float32)[None, :]
    surf = level + 26 * np.sin(xx * 0.012 + t * 9) + 12 * np.sin(xx * 0.031 - t * 13)
    m = yy > surf
    arr = np.asarray(im).astype(np.float32)
    col = np.array(color, np.float32)
    shade = (0.9 + 0.2 * np.sin(xx * 0.004 + yy * 0.003))[..., None]
    arr[..., :3] = np.where(m[..., None], arr[..., :3] * 0.12 + col * shade * 0.88, arr[..., :3])
    edge = m & (yy < surf + 14)
    arr[edge, :3] = arr[edge, :3] * 0.3 + np.minimum(255, col * 1.3 + 80) * 0.7
    im.paste(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)))
    d = ImageDraw.Draw(im); rng = np.random.default_rng(int(t * 7))
    for k in range(40):
        x = rng.uniform(0, W); y = rng.uniform(min(max(level + 40, 0), H - 1), H); r = rng.uniform(5, 18)
        d.ellipse([x - r, y - r, x + r, y + r], outline=(255, 255, 255, 170), width=3)

def scene_img(i, lt, t):
    ln = LINES[i]; dur = ln["_se"] - ln["_s"]; Ctx.i = i
    im = BG.copy(); sc = ln["scene"]
    if sc["type"] == "end": info = sc_end(im, lt, dur, t, sc.get("click_at", 0.45))
    else: info = SCENES[sc["type"]](im, lt, dur, t)
    return im, info

CUT = 0.32
def frame_img(t):
    if t > total - 0.4:
        im, _ = scene_img(len(LINES) - 1, t - LINES[-1]["_s"], t)
        drain(im, (t - (total - 0.4)) / 0.4, ACID, t, rising=True)
        return im
    ln = active_line(spec, t) or LINES[0]; i = LINES.index(ln)
    lt = max(0.0, t - ln["_s"])
    im, info = scene_img(i, lt, t)
    if i > 0 and lt < CUT:
        prev = LINES[i - 1]["scene"]["type"]
        drain(im, eout(lt / CUT), ind([1.3, 7, 1.0, 1.5, 1.4, 7, 7.3, 7][min(i - 1, 7)]), t)
    return im

# ---------- captions + progress ----------
groups = caption_groups(words, 3)
CAP_Y = 1580
ACT = ind(1.0)
def caption(d, t):
    gi, g = group_at(groups, words, t)
    if g is None: return
    ws = [words[i][0] for i in g]; size = 84; f = F("h", size)
    while f.getlength(" ".join(ws)) > W - 220 and size > 40: size -= 4; f = F("h", size)
    gap = f.getlength(" ") + 8
    tw_ = sum(f.getlength(w) for w in ws) + gap * (len(ws) - 1); x = (W - tw_) / 2; y = CAP_Y
    d.rounded_rectangle([x - 38 + 6, y - 20 + 9, x + tw_ + 38 + 6, y + size + 22 + 9], radius=18, fill=(0, 0, 0, 160))
    d.rounded_rectangle([x - 38, y - 20, x + tw_ + 38, y + size + 22], radius=18, fill=WHITE + (255,), outline=INK + (255,), width=6)
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2]; wl = f.getlength(w)
        if on: d.rounded_rectangle([x - 8, y - 6, x + wl + 8, y + size + 8], radius=10, fill=ACT + (255,))
        d.text((x, y - size * 0.06), w, font=f, fill=WHITE if on else INK); x += wl + gap

BAR = np.array([ind(14 * x / (W - 60)) for x in range(W - 60)], np.uint8)
RFADE = (np.linspace(0.22, 0, 260)[:, None] * 255).astype(np.uint8)
def frame(t, fi):
    im = frame_img(t)
    ref = im.crop((0, BENCH - 260, W, BENCH)).transpose(Image.FLIP_TOP_BOTTOM)
    ref.putalpha(Image.fromarray(np.repeat(RFADE, W, axis=1)))
    im.alpha_composite(ref.filter(ImageFilter.GaussianBlur(3)), (0, BENCH + 26))
    d = ImageDraw.Draw(im)
    caption(d, t)
    d.rectangle([30, H - 20, W - 30, H - 8], fill=(40, 44, 46, 255))
    pw = int((W - 60) * t / total)
    if pw > 1:
        strip = Image.fromarray(np.repeat(BAR[None, :pw], 12, axis=0)).convert("RGBA")
        im.alpha_composite(strip, (30, H - 20))
    return im.convert("RGB").tobytes()

# ---------- music: 112 bpm A-minor lab groove ----------
n = len(voice); music = np.zeros(n, np.float32); rng = np.random.default_rng(74)
BPM = 112; BEAT = 60 / BPM
def marimba(f, dur=0.6):
    tt = np.arange(int(dur * SR)) / SR
    s = np.sin(2 * np.pi * f * tt) * np.exp(-tt * 9) + 0.35 * np.sin(2 * np.pi * f * 4 * tt) * np.exp(-tt * 30)
    return (s * (1 - np.exp(-tt * 400))).astype(np.float32)
def pizz(f, dur=0.35):
    tt = np.arange(int(dur * SR)) / SR
    s = np.sin(2 * np.pi * f * tt) + 0.4 * np.sin(2 * np.pi * 2 * f * tt)
    return (s * np.exp(-tt * 12) * (1 - np.exp(-tt * 300))).astype(np.float32)
def pad(fs, dur):
    tt = np.arange(int(dur * SR)) / SR
    s = sum(np.sin(2 * np.pi * f * tt) + 0.3 * np.sin(2 * np.pi * f * 1.003 * tt) for f in fs) / len(fs)
    env = np.minimum(1, tt / 0.4) * np.minimum(1, (dur - tt) / 0.4)
    return (s * env).astype(np.float32)
def plink(at, f0=1400, g=0.08):
    tt = np.arange(int(0.18 * SR)) / SR
    f = f0 * np.exp(-tt * 6) + 300
    s = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt * 22)
    place(music, at, s.astype(np.float32), g)
def fizzle(at, dur, g=0.03):
    nn = int(dur * SR); x = rng.normal(0, 1, nn); x = x - np.convolve(x, np.ones(3) / 3, "same")
    crackle = (rng.random(nn) > 0.997) * rng.normal(0, 3, nn)
    place(music, at, ((x * 0.5 + crackle) * np.minimum(1, np.arange(nn) / SR / 0.2)).astype(np.float32), g)
CH = [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63], [196.0, 246.94, 293.66], [164.81, 207.65, 246.94]]  # Am F G E
BASS = [110.0, 87.31, 98.0, 82.41]
MEL = [[440, 523.25, 659.25, 523.25], [440, 523.25, 698.46, 523.25], [392, 493.88, 587.33, 493.88], [415.3, 493.88, 659.25, 493.88]]
k = 0; tt_ = 0.0
while tt_ < total:
    bar, st = divmod(k, 8); ch = bar % 4
    if st == 0: place(music, tt_, pad(CH[ch], BEAT * 4), 0.05)
    if st in (0, 3, 4, 6): place(music, tt_, pizz(BASS[ch]), 0.16)
    if st % 2 == 0: place(music, tt_, marimba(MEL[ch][(st // 2) % 4]), 0.06)
    if st in (5, 7): place(music, tt_, marimba(MEL[ch][2] * 2, 0.3), 0.025)
    nn = int(0.03 * SR); place(music, tt_, (rng.normal(0, 1, nn) * np.exp(-np.arange(nn) / SR * 90)).astype(np.float32), 0.012 if st % 2 else 0.02)
    tt_ += BEAT / 2; k += 1
hook_hit(music, 0.34); fizzle(0.0, 2.0, 0.02)
for i, ln in enumerate(LINES):
    s0 = ln["_s"]
    if i > 0:
        whoosh(music, s0 - 0.02, 0.09, 0.32)
        for j in range(3): plink(s0 + 0.04 + j * 0.06, 1200 + 300 * j, 0.05)
    tp = ln["scene"]["type"]
    if tp in ("lab", "result"): fizzle(s0 + 0.9, (ln["_se"] - s0) - 1.0, 0.016)
    if tp == "result":
        st = [w[1] for w in words if w[3] == i and w[0].lower().startswith("snap")]
        if st:
            nn = int(0.08 * SR); x = rng.normal(0, 1, nn) * np.exp(-np.arange(nn) / SR * 50)
            place(music, st[0], (x + np.sin(2 * np.pi * 2600 * np.arange(nn) / SR) * np.exp(-np.arange(nn) / SR * 70)).astype(np.float32), 0.3)
            for q in range(5): plink(st[0] + 0.1 + q * 0.05, 2400 + 200 * q, 0.03)
    if tp == "end":
        c0 = s0 + ln["scene"].get("click_at", 0.45)
        nn = int(0.03 * SR); place(music, c0 - 0.02, rng.normal(0, 1, nn).astype(np.float32) * np.exp(-np.arange(nn) / SR * 200), 0.25)
        for j, fq in enumerate((659.25, 783.99, 987.77, 1318.5)): place(music, c0 + 0.1 + j * 0.07, tone(fq, 1.2, 3.0), 0.07)
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.45)

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt), int(float(tt) * FPS))).save(f"{work}_f{tt}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in LINES))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=22); print(f"done {total:.1f}s")
