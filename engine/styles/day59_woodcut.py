"""Day 59 — MOONLIT WOODCUT style (owls can't move their eyes).
Relief-print look: deep indigo ink on moon-cream paper, carved parallel gouge lines for shading, rough edges,
a big owl whose head turns like a dial with a degree scale; slow plucked koto-free folk motif on low flute.
Usage: python3 engine/styles/day59_woodcut.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]
FELL = lambda s: ImageFont.truetype(f"{FONTS}/IMFeENsc28P.ttf", max(8, int(s)))
ALF = lambda s: ImageFont.truetype(f"{FONTS}/AlfaSlabOne-Regular.ttf", max(8, int(s)))
INK, PAPER, MOON, RUST, MID = (24, 30, 58), (236, 226, 200), (246, 236, 205), (190, 80, 50), (70, 80, 120)
rng = np.random.default_rng(59)
PAPER_TEX = (rng.normal(0, 5, (H, W, 1)) + np.asarray(Image.fromarray(rng.normal(128, 40, (H // 6, W // 6)).clip(0, 255).astype(np.uint8)).resize((W, H), Image.BICUBIC), np.float32)[..., None] * 0.06 - 8).astype(np.float32)

def gouge(d, box, spacing=14, ang=0.0, col=PAPER, width=4, seed=0):
    """carved parallel lines clipped to an ellipse box"""
    x0, y0, x1, y1 = box; cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2; r = random.Random(seed)
    c, s = math.cos(ang), math.sin(ang); L = max(rx, ry) * 1.5
    for k in range(int(-L), int(L), spacing):
        pts = []
        for j in range(-30, 31):
            u = j / 30 * L; x = cx + u * c - k * s; y = cy + u * s + k * c
            if ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 < 0.92 and r.random() > 0.04: pts.append((x, y))
            elif len(pts) > 1: d.line(pts, fill=col, width=width); pts = []
            else: pts = []
        if len(pts) > 1: d.line(pts, fill=col, width=width)

def owl(d, cx, cy, s=1.0, head_deg=0.0, blink=False, show_tubes=False):
    E = lambda x0, y0, x1, y1, c: d.ellipse([cx + x0 * s, cy + y0 * s, cx + x1 * s, cy + y1 * s], fill=c)
    E(-210, -60, 210, 380, INK); gouge(d, [cx - 200 * s, cy - 40 * s, cx + 200 * s, cy + 370 * s], int(18 * s) + 2, 0.5, MID, max(2, int(5 * s)), 1)
    E(-130, 20, 130, 340, MOON)
    for k in range(6):
        for j in range(4 - k % 2):
            x = -90 + j * 60 + (k % 2) * 30; y = 60 + k * 45; d.arc([cx + (x - 18) * s, cy + y * s, cx + (x + 18) * s, cy + (y + 24) * s], 20, 160, fill=INK, width=max(2, int(5 * s)))
    for fx in (-60, 40): E(fx - 10, 360, fx + 30, 400, RUST)
    # head rotates: use horizontal offset of face features (cos) to fake 3D dial turn
    a = math.radians(head_deg); vis = math.cos(a); off = math.sin(a) * 140 * s
    E(-230, -330, 230, 40, INK); gouge(d, [cx - 220 * s, cy - 320 * s, cx + 220 * s, cy + 30 * s], int(16 * s) + 2, -0.4, MID, max(2, int(4 * s)), 2)
    d.polygon([(cx - 200 * s, cy - 260 * s), (cx - 170 * s, cy - 390 * s), (cx - 110 * s, cy - 290 * s)], fill=INK)
    d.polygon([(cx + 200 * s, cy - 260 * s), (cx + 170 * s, cy - 390 * s), (cx + 110 * s, cy - 290 * s)], fill=INK)
    if vis > 0.05:
        for ex in (-1, 1):
            ox = cx + off + ex * 95 * s * vis; oy = cy - 150 * s; rx = 85 * s * vis; ry = 85 * s
            d.ellipse([ox - rx, oy - ry, ox + rx, oy + ry], fill=MOON)
            if show_tubes:
                d.rectangle([ox - rx * 0.7, oy - ry * 0.7, ox + rx * 0.7, oy + ry * 0.7], outline=RUST, width=max(2, int(6 * s)))
            if blink: d.line([(ox - rx * 0.8, oy), (ox + rx * 0.8, oy)], fill=INK, width=max(3, int(10 * s)))
            else:
                d.ellipse([ox - rx * 0.62, oy - ry * 0.62, ox + rx * 0.62, oy + ry * 0.62], fill=(230, 170, 60))
                d.ellipse([ox - rx * 0.36, oy - ry * 0.36, ox + rx * 0.36, oy + ry * 0.36], fill=INK)
                d.ellipse([ox - rx * 0.12 - 10 * s, oy - ry * 0.3, ox - rx * 0.12 + 8 * s, oy - ry * 0.3 + 18 * s], fill=MOON)
        d.polygon([(cx + off - 22 * s * vis, cy - 90 * s), (cx + off + 22 * s * vis, cy - 90 * s), (cx + off, cy - 30 * s)], fill=RUST)
    else:
        for k in range(5): d.arc([cx - 150 * s + k * 50 * s, cy - 230 * s, cx - 60 * s + k * 50 * s, cy - 120 * s], 200, 340, fill=MOON, width=max(2, int(5 * s)))

def paper():
    img = Image.new("RGB", (W, H), PAPER); d = ImageDraw.Draw(img)
    d.ellipse([W - 300, 600, W - 60, 840], fill=MOON); d.ellipse([W - 286, 614, W - 74, 826], outline=INK, width=4)
    for k in range(9): y = 1500 + k * 24; d.line([(0, y), (W, y + 10 * math.sin(k))], fill=INK, width=8 - k // 2)
    r = random.Random(4)
    for k in range(5):                                                     # pine silhouettes
        x = 60 + k * 240 + r.uniform(-30, 30); hgt = r.uniform(240, 380)
        for j in range(5): w_ = (5 - j) * 28; y = 1520 - j * hgt / 6; d.polygon([(x - w_, y), (x + w_, y), (x, y - hgt / 3)], fill=INK)
    return img
def finish(img):
    a = np.asarray(img).astype(np.float32) + PAPER_TEX; return Image.fromarray(a.clip(0, 255).astype(np.uint8))
def banner(d, s, y, size, font=ALF, col=INK, fg=PAPER):
    while d.textlength(s, font=font(size)) > W - 180: size -= 4
    tw = d.textlength(s, font=font(size)); x0, x1 = W / 2 - tw / 2 - 40, W / 2 + tw / 2 + 40
    d.polygon([(x0 - 30, y - size * 0.7), (x1 + 30, y - size * 0.7), (x1 + 6, y), (x1 + 30, y + size * 0.75), (x0 - 30, y + size * 0.75), (x0 - 6, y)], fill=col)
    d.text((W / 2, y + 2), s, font=font(size), fill=fg, anchor="mm")
def dial(d, cx, cy, R, deg):
    d.arc([cx - R, cy - R, cx + R, cy + R], 0, 360, fill=INK, width=6)
    for k in range(0, 360, 15):
        a = math.radians(k - 90); r0 = R - (26 if k % 90 == 0 else 14); d.line([(cx + r0 * math.cos(a), cy + r0 * math.sin(a)), (cx + R * math.cos(a), cy + R * math.sin(a))], fill=INK, width=4)
    a0 = -90; a1 = -90 + deg
    if abs(deg) > 1: d.arc([cx - R + 14, cy - R + 14, cx + R - 14, cy + R - 14], min(a0, a1), max(a0, a1), fill=RUST, width=22)
    a = math.radians(a1); d.line([(cx, cy), (cx + (R - 30) * math.cos(a), cy + (R - 30) * math.sin(a))], fill=INK, width=8)

def S_hook(sc, lt, dur, t):
    img = paper(); d = ImageDraw.Draw(img)
    banner(d, "OWLS CAN'T", 330, 100); banner(d, "MOVE THEIR EYES", 470, 96, col=RUST)
    deg = 0 if not sc.get("loop") else 90 * math.sin(lt * 2.2)
    owl(d, W / 2 - 40, 1050, 1.25, deg, blink=(t > 1 and int(t * 3) % 7 == 0))
    return finish(img)
def S_tubes(sc, lt, dur, t):
    img = paper(); d = ImageDraw.Draw(img); banner(d, "NOT BALLS. TUBES.", 330, 92)
    cx, cy = W / 2, 930; d.ellipse([cx - 380, cy - 300, cx + 380, cy + 300], fill=INK); gouge(d, [cx - 370, cy - 290, cx + 370, cy + 290], 16, 0.3, MID, 5, 3)
    p = ease((lt - 0.2) / 1.2)
    for ex in (-1, 1):
        x = cx + ex * 190; d.rounded_rectangle([x - 110, cy - 150, x + 110, cy + 150 * p + 10], 40, fill=MOON, outline=RUST, width=8)
        d.ellipse([x - 110, cy - 220, x + 110, cy - 80], fill=(230, 170, 60)); d.ellipse([x - 55, cy - 185, x + 55, cy - 115], fill=INK)
    if lt > 1.5:
        for ex in (-1, 1):
            x = cx + ex * 190; d.line([(x - 140, cy + 230), (x + 140, cy + 230)], fill=RUST, width=8)
        banner(d, "LOCKED IN THE SKULL", 1380, 62, col=RUST)
    return finish(img)
def S_turn(sc, lt, dur, t):
    img = paper(); d = ImageDraw.Draw(img); banner(d, "SO IT TURNS ITS HEAD", 330, 80)
    deg = 270 * ease((lt - 0.3) / 2.2) * (1 if int((lt + 0.3) / 3.2) % 2 == 0 else -1)
    owl(d, W / 2 - 220, 1100, 0.75, deg)
    dial(d, W / 2 + 250, 860, 190, deg); d.text((W / 2 + 250, 1100), f"{abs(int(deg))}°", font=ALF(90), fill=RUST, anchor="mm")
    return finish(img)
def S_human(sc, lt, dur, t):
    img = paper(); d = ImageDraw.Draw(img); banner(d, "YOU: ABOUT 90° MAX", 330, 74)
    cx, cy = W / 2, 980; deg = 80 * math.sin(lt * 2.4)
    d.ellipse([cx - 170, cy - 210, cx + 170, cy + 170], fill=INK); gouge(d, [cx - 160, cy - 200, cx + 160, cy + 160], 16, 0.4, MID, 4, 7)
    off = math.sin(math.radians(deg)) * 110; vis = math.cos(math.radians(deg))
    for ex in (-1, 1): d.ellipse([cx + off + ex * 60 * vis - 26 * vis, cy - 40, cx + off + ex * 60 * vis + 26 * vis, cy + 10], fill=MOON)
    d.rectangle([cx - 70, cy + 160, cx + 70, cy + 330], fill=INK)
    for k in range(2): d.line([(cx - 40 + k * 80, cy + 170), (cx - 40 + k * 80, cy + 320)], fill=RUST, width=12)
    if lt > 1.2: banner(d, "270° = TORN ARTERIES", 1420, 64, col=RUST)
    return finish(img)
def S_vessels(sc, lt, dur, t):
    img = paper(); d = ImageDraw.Draw(img); banner(d, "THE OWL'S SECRET", 330, 90)
    cx = W / 2; top, bot = 520, 1460
    for k in range(7):                                                     # neck vertebrae
        y = top + 80 + k * 120; d.rounded_rectangle([cx - 150, y - 40, cx + 150, y + 40], 24, fill=INK)
        d.ellipse([cx - 110, y - 22, cx - 60, y + 22], fill=PAPER); d.ellipse([cx + 60, y - 22, cx + 110, y + 22], fill=PAPER)
    flow = (t * 300) % 120
    for sx in (-85, 85):
        d.line([(cx + sx, top), (cx + sx, bot)], fill=RUST, width=14)
        for k in range(10):
            y = top + (k * 120 + flow) % (bot - top); d.ellipse([cx + sx - 9, y - 9, cx + sx + 9, y + 9], fill=MOON)
    if lt > 1.0:
        u = back((lt - 1.0) / 0.4); r_ = 70 * min(1.1, u)
        for sx in (-85, 85): d.ellipse([cx + sx - r_, top - r_ * 0.8, cx + sx + r_, top + r_ * 0.8], fill=RUST, outline=INK, width=4)
        d.text((cx, top - 110), "blood reservoirs", font=FELL(54), fill=INK, anchor="mm")
    if lt > 2.4: d.text((cx, bot + 40), "wide bone channels", font=FELL(54), fill=INK, anchor="mm")
    return finish(img)
def S_end(sc, lt, dur, t):
    img = paper(); d = ImageDraw.Draw(img); banner(d, "SOUNDS FAKE ?!", 330, 104)
    click = sc.get("click_at", 0.45); on = ease((lt - click) / 0.2); cx, cy, w_, h_ = W / 2, 560, 330, 140
    d.rounded_rectangle([cx - w_ / 2, cy - h_ / 2, cx + w_ / 2, cy + h_ / 2], h_ // 2, fill=RUST if on > 0.5 else (180, 170, 150), outline=INK, width=6)
    kx = cx - w_ / 2 + h_ / 2 + (w_ - h_) * on; d.ellipse([kx - h_ / 2 + 16, cy - h_ / 2 + 16, kx + h_ / 2 - 16, cy + h_ / 2 - 16], fill=MOON, outline=INK, width=4)
    d.text((cx - w_ / 2 - 30, cy), "FAKE", font=ALF(56), fill=INK if on < 0.5 else (160, 150, 130), anchor="rm"); d.text((cx + w_ / 2 + 30, cy), "TRUE", font=ALF(56), fill=RUST if on >= 0.5 else INK, anchor="lm")
    owl(d, W / 2, 1140, 0.95, 180 * (1 - ease((lt - click) / 0.5)) if lt > click else 180)
    return finish(img)
SCENES = dict(hook=S_hook, tubes=S_tubes, turn=S_turn, human=S_human, vessels=S_vessels, end=S_end)

voice, words, total = narrate(spec, lead=0.08, default_gap=0.2, tail=0.6)
n = len(voice); music = np.zeros(n, np.float32)
mel = [293.66, 349.23, 392.0, 440.0, 392.0, 349.23, 293.66, 261.63]
for k in range(int(total / 0.6)):                                       # low flute + hoot
    place(music, k * 0.6, tone(mel[k % 8], 0.9, decay=2.2, harm=(1, 2)), 0.03)
    if k % 4 == 0: place(music, k * 0.6, tone((73.42, 65.41, 87.31, 73.42)[(k // 4) % 4], 2.6, decay=0.9, harm=(1, 2, 3)), 0.05)
    if k % 16 == 9: place(music, k * 0.6, tone(392.0, 0.5, decay=4, harm=(1,)), 0.05); place(music, k * 0.6 + 0.55, tone(349.23, 0.7, decay=3, harm=(1,)), 0.05)
hook_hit(music, 0.3)
for s_ in scene_starts(spec): whoosh(music, s_, 0.08)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.3)

groups = caption_groups(words, 3)
def caption(img, t):
    gi, g = group_at(groups, words, t)
    if g is None: return
    d = ImageDraw.Draw(img); ws = [words[i][0] for i in g]; size = 70
    while d.textlength(" ".join(ws), font=ALF(size)) > W - 200 and size > 36: size -= 4
    f = ALF(size); tw = d.textlength(" ".join(ws), font=f); x = (W - tw) / 2; y = 1660
    d.rectangle([x - 30, y - 14, x + tw + 30, y + size + 28], fill=INK)
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2] + 0.05
        d.text((x, y), w, font=f, fill=(240, 180, 80) if on else PAPER); x += d.textlength(w + " ", font=f)

def frame(t, fi):
    ln = active_line(spec, t) or spec["lines"][0]; lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]
    img = SCENES[ln["scene"]["type"]](ln["scene"], lt, dur, t); caption(img, t)
    ImageDraw.Draw(img).rectangle([0, H - 10, int(W * t / total), H], fill=RUST); return img.tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), 0)).save(f"{work}_f{tt_}.png")
    else:
        render(total, frame, work + "_audio.wav", out_path); print(f"done {total:.1f}s")
