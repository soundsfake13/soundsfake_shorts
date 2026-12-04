"""Day 58 — PATCHWORK QUILT FARM style (cows have best friends).
Fabric patchwork: fields as quilt squares with gingham/polka/stripe prints, running-stitch seams, cows made of
cut fabric with button eyes, embroidered heart-rate line; banjo + fiddle-ish plucks.
Usage: python3 engine/styles/day58_quilt.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]
_FC = {}
def BAL(s, w=800):
    k = (int(s), w)
    if k not in _FC:
        f = ImageFont.truetype(f"{FONTS}/Baloo2-VF.ttf", max(8, int(s)))
        try: f.set_variation_by_axes([w])
        except Exception: pass
        _FC[k] = f
    return _FC[k]
CREAM, RED, SAGE, MUST, SKY, PINK, INK, WHITE, BROWN = (248, 238, 220), (196, 70, 60), (130, 160, 110), (220, 170, 70), (140, 180, 210), (235, 160, 160), (60, 45, 40), (252, 250, 245), (120, 80, 55)
rng = np.random.default_rng(58)
WEAVE = (np.sin(np.mgrid[0:H, 0:W][1] * 1.3) * np.sin(np.mgrid[0:H, 0:W][0] * 1.3) * 5 + rng.normal(0, 3, (H, W))).astype(np.float32)[..., None]

def pattern_tile(w, h, base, kind, accent):
    im = Image.new("RGB", (w, h), base); d = ImageDraw.Draw(im)
    if kind == "gingham":
        for x in range(0, w, 40): d.rectangle([x, 0, x + 19, h], fill=tuple(int(c * 0.88) for c in base))
        for y in range(0, h, 40): d.rectangle([0, y, w, y + 19], fill=tuple(int(c * 0.88) for c in base))
    elif kind == "dots":
        for y in range(10, h, 36):
            for x in range(10 + (y // 36 % 2) * 18, w, 36): d.ellipse([x - 5, y - 5, x + 5, y + 5], fill=accent)
    elif kind == "stripes":
        for x in range(-h, w, 34): d.line([(x, h), (x + h, 0)], fill=accent, width=8)
    elif kind == "flowers":
        for y in range(20, h, 60):
            for x in range(20 + (y // 60 % 2) * 30, w, 60):
                for a in range(5): d.ellipse([x + 9 * math.cos(a * 1.256) - 6, y + 9 * math.sin(a * 1.256) - 6, x + 9 * math.cos(a * 1.256) + 6, y + 9 * math.sin(a * 1.256) + 6], fill=accent)
                d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=MUST)
    return im
def stitch(d, pts, col=WHITE, dash=16, gap=10, width=4, closed=True):
    pts = list(pts) + ([pts[0]] if closed else []); acc = 0.0
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        L = math.hypot(x1 - x0, y1 - y0) or 1; s = 0.0
        while s < L:
            ph = (acc + s) % (dash + gap)
            if ph < dash:
                e = min(L, s + dash - ph); d.line([(x0 + (x1 - x0) * s / L, y0 + (y1 - y0) * s / L), (x0 + (x1 - x0) * e / L, y0 + (y1 - y0) * e / L)], fill=col, width=width); s = e
            else: s += dash + gap - ph
        acc += L

def quilt_bg():
    img = Image.new("RGB", (W, H), CREAM); r = random.Random(3)
    combos = [(SAGE, "gingham", WHITE), (MUST, "dots", WHITE), (SKY, "stripes", WHITE), (PINK, "flowers", WHITE), ((150, 185, 120), "dots", (240, 230, 200)), ((205, 120, 100), "gingham", WHITE)]
    for y in range(0, H, 240):
        for x in range(0, W, 270):
            c = combos[(x // 270 + y // 240 * 2) % len(combos)]; img.paste(pattern_tile(270, 240, *c), (x, y))
    d = ImageDraw.Draw(img)
    for y in range(0, H, 240): stitch(d, [(0, y + 6), (W, y + 6)], closed=False)
    for x in range(0, W, 270): stitch(d, [(x + 6, 0), (x + 6, H)], closed=False)
    return np.asarray(img).astype(np.float32)
BG = quilt_bg() * 0.55 + np.array(CREAM, np.float32) * 0.45

def cow(d, cx, cy, s=1.0, flip=False, t=0.0, spot_seed=1, blush=False):
    f = -1 if flip else 1; bob = 6 * math.sin(t * 3 + spot_seed) * s
    P = lambda x, y: (cx + f * x * s, cy + y * s + bob)
    def E(x0, y0, x1, y1, c):
        a, b = P(x0, y0), P(x1, y1); d.ellipse([min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])], fill=c)
    for lx in (-110, -60, 60, 110):
        a, b = P(lx - 18, 60), P(lx + 18, 170); d.rounded_rectangle([min(a[0], b[0]), a[1], max(a[0], b[0]), b[1]], int(12 * s), fill=WHITE); d.rectangle([min(a[0], b[0]), b[1] - 22 * s, max(a[0], b[0]), b[1]], fill=INK)
    E(-170, -80, 170, 110, WHITE); stitch(d, [P(160 * math.cos(a), 15 + 88 * math.sin(a)) for a in np.linspace(0, 6.28, 40)], INK, 10, 8, 3)
    r = random.Random(spot_seed)
    for k in range(4):
        x, y, rr = r.uniform(-130, 110), r.uniform(-60, 70), r.uniform(25, 45); E(x - rr, y - rr * 0.8, x + rr, y + rr * 0.8, INK)
    E(150, -150, 290, -10, WHITE); E(190, -60, 300, 20, PINK)
    for nx in (225, 265): E(nx - 7, -30, nx + 7, -16, INK)
    E(205, -120, 229, -96, INK); E(211, -116, 219, -108, WHITE)
    E(140, -170, 185, -140, INK); E(270, -170, 310, -140, INK)
    if blush: E(240, -95, 275, -75, (240, 120, 130))
    a, b = P(-170, -20), P(-215, 60); d.line([a, b], fill=INK, width=int(8 * s))

def finish(img): return Image.fromarray((np.asarray(img).astype(np.float32) + WEAVE).clip(0, 255).astype(np.uint8))
def patch(d, s, y, size, col=CREAM, fg=INK, edge=RED):
    while d.textlength(s, font=BAL(size)) > W - 200: size -= 4
    tw = d.textlength(s, font=BAL(size)); box = [W / 2 - tw / 2 - 40, y - size * 0.7, W / 2 + tw / 2 + 40, y + size * 0.75]
    d.rounded_rectangle(box, 18, fill=col); stitch(d, [(box[0] + 12, box[1] + 12), (box[2] - 12, box[1] + 12), (box[2] - 12, box[3] - 12), (box[0] + 12, box[3] - 12)], edge, 14, 9, 4)
    d.text((W / 2, y + 4), s, font=BAL(size), fill=fg, anchor="mm")
def heart(d, cx, cy, s, col=RED):
    d.ellipse([cx - 60 * s, cy - 50 * s, cx + 4 * s, cy + 14 * s], fill=col); d.ellipse([cx - 4 * s, cy - 50 * s, cx + 60 * s, cy + 14 * s], fill=col)
    d.polygon([(cx - 58 * s, cy - 6 * s), (cx + 58 * s, cy - 6 * s), (cx, cy + 66 * s)], fill=col)
    stitch(d, [(cx - 40 * s, cy - 20 * s), (cx, cy + 40 * s), (cx + 40 * s, cy - 20 * s)], WHITE, 10, 7, 3, closed=False)

def base(): return Image.fromarray(BG.astype(np.uint8))
def S_hook(sc, lt, dur, t):
    img = base(); d = ImageDraw.Draw(img)
    patch(d, "COWS HAVE", 380, 100); patch(d, "BEST FRIENDS", 530, 120, RED, WHITE, WHITE)
    cow(d, 255, 1080, 0.9, False, t, 1); cow(d, 835, 1080, 0.9, True, t, 2)
    heart(d, W / 2 + 30, 820 + 10 * math.sin(t * 4), 0.9 + 0.08 * math.sin(t * 8))
    if sc.get("loop") and lt > 0.3: patch(d, "…THAT'S NOT THE WEIRD PART", 1460, 50)
    return finish(img)
def S_herd(sc, lt, dur, t):
    img = base(); d = ImageDraw.Draw(img); patch(d, "THOUSANDS OF OBSERVATIONS", 360, 64)
    r = random.Random(7); n = min(9, 1 + int(lt * 3.5))
    spots = [(200, 820), (520, 760), (850, 840), (300, 1080), (680, 1060), (180, 1330), (520, 1300), (860, 1320), (900, 1080)]
    for k in range(n): x, y = spots[k]; cow(d, x, y, 0.45, k % 2 == 1, t, k + 3)
    cnt = int(3000 * ease(lt / 3)); patch(d, f"TALLY: {cnt:,}", 1500, 56, MUST)
    if lt > 2.4:
        for (a, b) in ((0, 1), (3, 4), (6, 7)):
            (x0, y0), (x1, y1) = spots[a], spots[b]; stitch(d, [(x0, y0 - 80), (x1, y1 - 80)], RED, 14, 8, 6, closed=False)
    return finish(img)
def S_pair(sc, lt, dur, t):
    img = base(); d = ImageDraw.Draw(img); patch(d, "GRAZE · REST · REPEAT", 360, 74)
    off = 40 * math.sin(t * 1.2); cow(d, 255 + off, 1000, 0.9, False, t, 1); cow(d, 835 + off, 1010, 0.9, True, t, 2)
    for k in range(3): heart(d, W / 2 + off + (k - 1) * 90, 720 - (t * 60 + k * 50) % 160, 0.3)
    return finish(img)
def S_test(sc, lt, dur, t):
    img = base(); d = ImageDraw.Draw(img); patch(d, "THE 30-MINUTE TEST", 340, 84)
    for i, (y, lab, seed2) in enumerate(((760, "WITH BEST FRIEND", 2), (1260, "WITH A STRANGER", 9))):
        d.rounded_rectangle([90, y - 220, W - 90, y + 200], 30, fill=CREAM); stitch(d, [(104, y - 206), (W - 104, y - 206), (W - 104, y + 186), (104, y + 186)], BROWN)
        for k in range(6): d.line([(130 + k * 165, y - 200), (130 + k * 165, y + 180)], fill=BROWN, width=10)
        cow(d, 380, y + 20, 0.55, False, t, 1);
        if lt > 0.6 + i * 0.8: cow(d, 720, y + 20, 0.55, True, t, seed2, blush=(i == 0))
        d.text((W / 2, y - 250), lab, font=BAL(44), fill=INK, anchor="mm")
    clock = min(30, int(lt * 9)); patch(d, f"{clock:02d}:00 MIN", 1550, 54, MUST)
    return finish(img)
def S_result(sc, lt, dur, t):
    img = base(); d = ImageDraw.Draw(img); patch(d, "HEART RATE", 330, 90)
    for i, (y, lab, bpm, col) in enumerate(((700, "BEST FRIEND", 1.2, SAGE), (1150, "STRANGER", 2.4, RED))):
        d.rounded_rectangle([80, y - 170, W - 80, y + 170], 24, fill=CREAM); stitch(d, [(94, y - 156), (W - 94, y - 156), (W - 94, y + 156), (94, y + 156)], col)
        pts = []
        for x in range(120, W - 120, 6):
            tt = t - (W - 120 - x) / 300; ph = (tt * bpm) % 1.0; v = (1 - abs(ph - 0.15) / 0.05) if abs(ph - 0.15) < 0.05 else 0.0
            if i == 1: v *= 1.3
            pts.append((x, y + 40 - v * 110))
        stitch(d, pts, col, 12, 4, 7, closed=False)
        d.text((120, y - 130), lab, font=BAL(44), fill=INK, anchor="lm")
        if lt > 1.5: d.text((W - 120, y - 130), "CALM" if i == 0 else "STRESSED", font=BAL(48), fill=col, anchor="rm")
    if lt > 2.6: patch(d, "LOWER STRESS HORMONES TOO", 1460, 52, RED, WHITE, WHITE)
    return finish(img)
def S_end(sc, lt, dur, t):
    img = base(); d = ImageDraw.Draw(img); patch(d, "SOUNDS FAKE ?!", 360, 110)
    click = sc.get("click_at", 0.45); on = ease((lt - click) / 0.2); cx, cy, w_, h_ = W / 2, 620, 330, 140
    d.rounded_rectangle([cx - w_ / 2, cy - h_ / 2, cx + w_ / 2, cy + h_ / 2], h_ // 2, fill=RED if on > 0.5 else (200, 190, 170)); stitch(d, [(cx - w_ / 2 + 24, cy - h_ / 2 + 14), (cx + w_ / 2 - 24, cy - h_ / 2 + 14), (cx + w_ / 2 - 24, cy + h_ / 2 - 14), (cx - w_ / 2 + 24, cy + h_ / 2 - 14)])
    kx = cx - w_ / 2 + h_ / 2 + (w_ - h_) * on; d.ellipse([kx - h_ / 2 + 16, cy - h_ / 2 + 16, kx + h_ / 2 - 16, cy + h_ / 2 - 16], fill=CREAM)
    for bx in (-12, 12): d.ellipse([kx + bx - 7, cy - 7, kx + bx + 7, cy + 7], fill=INK)
    d.text((cx - w_ / 2 - 30, cy), "FAKE", font=BAL(62), fill=INK if on < 0.5 else (170, 160, 150), anchor="rm"); d.text((cx + w_ / 2 + 30, cy), "TRUE", font=BAL(62), fill=RED if on >= 0.5 else INK, anchor="lm")
    cow(d, 255, 1150, 0.9, False, t, 1, blush=True); cow(d, 835, 1150, 0.9, True, t, 2, blush=True); heart(d, W / 2 + 10, 900, 0.7)
    return finish(img)
SCENES = dict(hook=S_hook, herd=S_herd, pair=S_pair, test=S_test, result=S_result, end=S_end)

voice, words, total = narrate(spec, lead=0.08, default_gap=0.2, tail=0.6)
n = len(voice); music = np.zeros(n, np.float32)
roll = [392.0, 493.88, 587.33, 783.99, 587.33, 493.88, 440.0, 523.25, 659.25, 880.0, 659.25, 523.25, 392.0, 493.88, 587.33, 493.88]
for k in range(int(total / 0.2)):                                       # banjo roll
    place(music, k * 0.2, tone(roll[k % 16], 0.35, decay=12, harm=(1, 2, 3, 5)), 0.022)
    if k % 4 == 0: place(music, k * 0.2, tone((98.0, 146.83, 130.81, 98.0)[(k // 16) % 4], 0.5, decay=6, harm=(1, 2)), 0.07)
hook_hit(music, 0.3)
for s_ in scene_starts(spec): whoosh(music, s_, 0.08)
write_audio(voice, music, work + "_audio.wav", music_gain=0.5, duck=0.3)

groups = caption_groups(words, 3)
def caption(img, t):
    gi, g = group_at(groups, words, t)
    if g is None: return
    d = ImageDraw.Draw(img); ws = [words[i][0] for i in g]; size = 74
    while d.textlength(" ".join(ws), font=BAL(size)) > W - 200 and size > 36: size -= 4
    f = BAL(size); tw = d.textlength(" ".join(ws), font=f); x = (W - tw) / 2; y = 1650
    box = [x - 34, y - 14, x + tw + 34, y + size + 26]; d.rounded_rectangle(box, 20, fill=INK)
    stitch(d, [(box[0] + 10, box[1] + 10), (box[2] - 10, box[1] + 10), (box[2] - 10, box[3] - 10), (box[0] + 10, box[3] - 10)], MUST, 12, 8, 3)
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2] + 0.05
        d.text((x, y), w, font=f, fill=MUST if on else WHITE); x += d.textlength(w + " ", font=f)

def frame(t, fi):
    ln = active_line(spec, t) or spec["lines"][0]; lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]
    img = SCENES[ln["scene"]["type"]](ln["scene"], lt, dur, t); caption(img, t)
    ImageDraw.Draw(img).rectangle([0, H - 10, int(W * t / total), H], fill=RED); return img.tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), 0)).save(f"{work}_f{tt_}.png")
    else:
        render(total, frame, work + "_audio.wav", out_path); print(f"done {total:.1f}s")
