"""Day 57 — MARS ROVER-CAM style (Mars has blue sunsets).
Looks like a raw rover mast-camera feed: rust terrain in layered ridges, dusty grain, telemetry HUD
(sol counter, azimuth ticks, crosshair, REC), sky that swings between butterscotch day and blue sunset.
Usage: python3 engine/styles/day57_rovercam.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]
MONO = lambda s: ImageFont.truetype(f"{FONTS}/ShareTechMono-Regular.ttf", max(8, int(s)))
BAR = lambda s: ImageFont.truetype(f"{FONTS}/BarlowCondensed-Bold.ttf", max(8, int(s)))
HUD, AMBER, BLUE, CYAN, RUST, DARK, CREAM, RED = (220, 240, 230), (255, 190, 90), (90, 150, 230), (150, 210, 255), (170, 80, 40), (40, 18, 12), (250, 235, 210), (235, 70, 50)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
rng = np.random.default_rng(57)
GRAIN = [rng.normal(0, 9, (H // 3, W // 3, 1)).astype(np.float32) for _ in range(5)]
VIG = (1.08 - 0.55 * np.clip(((xx - W / 2) / W) ** 2 * 2.4 + ((yy - H / 2) / H) ** 2 * 1.8, 0, 1))[..., None]

def lerp(a, b, u): return tuple(a[i] + (b[i] - a[i]) * u for i in range(3))
DAY_TOP, DAY_BOT = (200, 140, 90), (230, 180, 120)
SUNSET_TOP, SUNSET_BOT = (60, 50, 70), (150, 110, 90)
HORIZON = 1180

def sky(sun_x, sun_y, mode):
    """mode 0 = butterscotch day, 1 = blue-glow sunset, -1 = earth (blue day)"""
    if mode >= 0:
        top, bot = lerp(DAY_TOP, SUNSET_TOP, mode), lerp(DAY_BOT, SUNSET_BOT, mode)
    else:
        top, bot = (60, 120, 210), (170, 205, 240)
    v = np.clip(yy / HORIZON, 0, 1)[..., None]
    a = np.array(top, np.float32) * (1 - v) + np.array(bot, np.float32) * v
    d2 = ((xx - sun_x) ** 2 + (yy - sun_y) ** 2) / (W * W)
    if mode > 0:                                                            # blue halo hugging the sun
        glow = np.exp(-d2 * 14)[..., None] * mode
        a = a * (1 - glow * 0.85) + np.array((120, 175, 245), np.float32) * glow * 0.85 + np.array((60, 90, 140), np.float32) * glow * 0.4
    sun = np.exp(-d2 * 900)[..., None]
    a = a + 255 * sun * (0.9 if mode >= 0 else 1)
    return a

def ridges(img, t, pan=0.0):
    d = ImageDraw.Draw(img); r = random.Random(5)
    layers = [(HORIZON - 40, (120, 60, 40), 70, 0.2), (HORIZON + 60, (140, 70, 40), 110, 0.45), (HORIZON + 230, (165, 85, 45), 150, 0.8), (HORIZON + 480, (190, 100, 55), 120, 1.3)]
    for k, (base, col, amp, par) in enumerate(layers):
        ph = r.uniform(0, 6); pts = [(0, H)]
        for x in range(0, W + 40, 40):
            xx_ = x + pan * par * 400
            y = base - amp * (0.5 + 0.35 * math.sin(xx_ * 0.004 + ph) + 0.15 * math.sin(xx_ * 0.013 + ph * 2))
            pts.append((x, y))
        pts.append((W, H)); d.polygon(pts, fill=col)
    for k in range(40):                                                     # rocks
        x = (r.uniform(0, W) + pan * 520) % (W + 100) - 50; y = r.uniform(HORIZON + 300, H - 40); s = r.uniform(8, 30) * (y - HORIZON) / 500
        d.ellipse([x - s * 1.4, y - s, x + s * 1.4, y + s * 0.6], fill=(95, 45, 25)); d.ellipse([x - s, y - s * 0.9, x + s * 0.4, y - s * 0.2], fill=(200, 120, 70))

def post(a, t):
    a = a * VIG + np.repeat(np.repeat(GRAIN[int(t * 15) % 5], 3, 0), 3, 1)[:H, :W]
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))

def hud(img, t, sol="SOL 956", label="MASTCAM-L", rec=True, az=None):
    d = ImageDraw.Draw(img)
    for (x, y, sx, sy) in ((40, 40, 1, 1), (W - 40, 40, -1, 1), (40, H - 360, 1, -1), (W - 40, H - 360, -1, -1)):
        d.line([(x, y), (x + 70 * sx, y)], fill=HUD, width=4); d.line([(x, y), (x, y + 70 * sy)], fill=HUD, width=4)
    d.text((80, 80), label, font=MONO(38), fill=HUD); d.text((W - 80, 80), sol, font=MONO(38), fill=AMBER, anchor="ra")
    if rec and int(t * 2) % 2 == 0: d.ellipse([80, 140, 104, 164], fill=RED); d.text((116, 132), "REC", font=MONO(34), fill=HUD)
    d.text((W - 80, 132), f"T+{t:05.1f}s", font=MONO(34), fill=HUD, anchor="ra")
    az = (247 + t * 2) if az is None else az
    for k in range(-6, 7):                                                  # azimuth tape
        x = W / 2 + k * 70 - (az % 10) * 7
        d.line([(x, 205), (x, 225 if k % 2 else 240)], fill=HUD, width=3)
    d.text((W / 2, 260), f"AZ {az:05.1f}°", font=MONO(32), fill=HUD, anchor="mt")
    cx, cy = W / 2, 760
    d.line([(cx - 60, cy), (cx - 20, cy)], fill=HUD, width=3); d.line([(cx + 20, cy), (cx + 60, cy)], fill=HUD, width=3)
    d.line([(cx, cy - 60), (cx, cy - 20)], fill=HUD, width=3); d.line([(cx, cy + 20), (cx, cy + 60)], fill=HUD, width=3)

def title(d, s, y, size, col=CREAM, font=BAR):
    while d.textlength(s, font=font(size)) > W - 140: size -= 4
    tw = d.textlength(s, font=font(size))
    d.rectangle([W / 2 - tw / 2 - 26, y - size * 0.62, W / 2 + tw / 2 + 26, y + size * 0.62], fill=(20, 12, 10))
    d.text((W / 2, y), s, font=font(size), fill=col, anchor="mm")

def scene_img(t, mode, sun_y, pan, sol="SOL 956", label="MASTCAM-L"):
    a = sky(W * 0.5, sun_y, mode); img = Image.fromarray(a.clip(0, 255).astype(np.uint8)); ridges(img, t, pan)
    img = post(np.asarray(img).astype(np.float32), t); hud(img, t, sol, label); return img

def S_hook(sc, lt, dur, t):
    img = scene_img(t, 1.0, HORIZON - 120 + t * 6, t * 0.03); d = ImageDraw.Draw(img)
    title(d, "ON MARS, THE SUNSET", 430, 92); title(d, "IS BLUE", 560, 150, CYAN)
    if sc.get("loop"):
        u = back(lt / 0.3)
        if u > 0: title(d, "…AND IT GETS WEIRDER", 1450, int(60 * min(1.1, u)), AMBER)
    return img
def S_rover(sc, lt, dur, t):
    mode = ease((lt - 0.4) / 2.5); img = scene_img(t, mode, 700 + 380 * ease(lt / dur), t * 0.05); d = ImageDraw.Draw(img)
    title(d, "CURIOSITY · GALE CRATER", 420, 64, AMBER); title(d, "APRIL 15, 2015", 520, 80)
    for k in range(4):                                                      # 4-frame sequence thumbnails
        on = lt > 0.8 + k * 0.6; x = 140 + k * 215; y = 1400
        d.rectangle([x, y, x + 190, y + 130], outline=HUD if on else (120, 110, 100), width=4)
        if on:
            th = Image.fromarray(sky(95, 30 + k * 25, 1.0)[::15, ::6][:130, :190].clip(0, 255).astype(np.uint8)).resize((182, 122)); img.paste(th, (x + 4, y + 4))
        d.text((x + 8, y + 136), f"IMG {k + 1}/4", font=MONO(26), fill=HUD)
    return img
def S_dust(sc, lt, dur, t):
    img = scene_img(t, 0.8, 900, t * 0.05, label="DUST · MICRO"); d = ImageDraw.Draw(img)
    title(d, "THE REASON: DUST", 420, 96)
    cx, cy, R = W / 2, 1000, 330                                            # magnifier with particles + rays
    d.ellipse([cx - R - 12, cy - R - 12, cx + R + 12, cy + R + 12], fill=HUD); d.ellipse([cx - R, cy - R, cx + R, cy + R], fill=(30, 20, 20))
    r = random.Random(2)
    for k in range(70):
        a = r.uniform(0, 6.28); rr = R * math.sqrt(r.random()) * 0.92; x = cx + rr * math.cos(a) + 6 * math.sin(t * 2 + k); y = cy + rr * math.sin(a) + 6 * math.cos(t * 2 + k); s = r.uniform(3, 7)
        d.ellipse([x - s, y - s, x + s, y + s], fill=(200, 120, 70))
    for (col, yoff, bend) in ((BLUE, -60, 0.05), (AMBER, 30, 1.0), (RED, 110, 1.6)):
        u = ease((lt - 0.4) / 1.2); x1 = cx - R + 2 * R * u
        if col == BLUE: d.line([(cx - R, cy + yoff), (x1, cy + yoff)], fill=col, width=10)
        else:
            xm = cx - R + R * 0.7; d.line([(cx - R, cy + yoff), (min(x1, xm), cy + yoff)], fill=col, width=10)
            if x1 > xm: d.line([(xm, cy + yoff), (xm + (x1 - xm) * 0.6, cy + yoff - 160 * bend * (x1 - xm) / R)], fill=col, width=10)
    if lt > 1.6: title(d, "BLUE SLIPS THROUGH", 1450, 66, CYAN)
    return img
def S_scatter(sc, lt, dur, t):
    img = scene_img(t, 1.0, 1000, t * 0.05); d = ImageDraw.Draw(img)
    title(d, "RED + YELLOW: EVERYWHERE", 420, 66, AMBER)
    r = random.Random(9)
    for k in range(60):
        a = r.uniform(-3.1, 0); sp = r.uniform(200, 700) * ease((lt - 0.2) / 1.5); x = W / 2 + sp * math.cos(a); y = 1000 + sp * math.sin(a) * 0.9
        d.ellipse([x - 7, y - 7, x + 7, y + 7], fill=(AMBER if k % 2 else RED))
    title(d, "BLUE: STAYS NEAR THE SUN", 1450, 60, CYAN)
    return img
def S_flip(sc, lt, dur, t):
    half = H // 2; sw = ease((lt - 2.4) / 0.5)
    top = Image.fromarray(sky(W / 2, 300, 0.0)[:half].clip(0, 255).astype(np.uint8))
    bot = Image.fromarray(sky(W / 2, 1150, 1.0)[half:].clip(0, 255).astype(np.uint8))
    img = Image.new("RGB", (W, H)); img.paste(top, (0, 0)); img.paste(bot, (0, half))
    d = ImageDraw.Draw(img); d.rectangle([0, half - 4, W, half + 4], fill=HUD)
    for y0 in (half - 150, H - 150):
        d.polygon([(0, y0 + 150)] + [(x, y0 + 40 * math.sin(x * 0.01 + y0)) for x in range(0, W + 40, 40)] + [(W, y0 + 150)], fill=RUST)
    img = post(np.asarray(img).astype(np.float32), t); d = ImageDraw.Draw(img)
    title(d, "MARS · DAY: ORANGE", 400, 70, AMBER); title(d, "MARS · SUNSET: BLUE", half + 220, 70, CYAN)
    if lt > 2.4:
        title(d, "EARTH: THE OPPOSITE", 820, int(70 + 10 * (1 - sw)), CREAM)
        d.text((W / 2, 900), "blue day · red sunset", font=MONO(44), fill=HUD, anchor="mm")
    hud(img, t, "MARS ⇄ EARTH" if False else "SOL 956", "COMPARE")
    return img
def S_end(sc, lt, dur, t):
    img = scene_img(t, 1.0, HORIZON - 40, t * 0.03); d = ImageDraw.Draw(img)
    title(d, "SOUNDS FAKE ?!", 450, 120)
    click = sc.get("click_at", 0.45); on = ease((lt - click) / 0.2); cx, cy, w_, h_ = W / 2, 700, 330, 140
    d.rounded_rectangle([cx - w_ / 2, cy - h_ / 2, cx + w_ / 2, cy + h_ / 2], h_ // 2, fill=(70, 140, 230) if on > 0.5 else (90, 70, 60), outline=HUD, width=5)
    kx = cx - w_ / 2 + h_ / 2 + (w_ - h_) * on; d.ellipse([kx - h_ / 2 + 16, cy - h_ / 2 + 16, kx + h_ / 2 - 16, cy + h_ / 2 - 16], fill=CREAM)
    d.text((cx - w_ / 2 - 30, cy), "FAKE", font=BAR(66), fill=CREAM if on < 0.5 else (140, 120, 110), anchor="rm"); d.text((cx + w_ / 2 + 30, cy), "TRUE", font=BAR(66), fill=CYAN if on >= 0.5 else (140, 120, 110), anchor="lm")
    return img
SCENES = dict(hook=S_hook, rover=S_rover, dust=S_dust, scatter=S_scatter, flip=S_flip, end=S_end)

voice, words, total = narrate(spec, lead=0.08, default_gap=0.2, tail=0.6)
n = len(voice); music = np.zeros(n, np.float32)
pad = [(55.0, 82.41, 110.0, 164.81), (49.0, 73.42, 98.0, 146.83), (43.65, 65.41, 87.31, 130.81), (49.0, 73.42, 110.0, 146.83)]
for k in range(int(total / 3.0) + 1):
    for f in pad[k % 4]: place(music, k * 3.0, tone(f, 3.6, decay=0.6, harm=(1, 2, 3)), 0.03)
for k in range(int(total / 0.75)):                                     # telemetry blips
    if k % 3 != 2: place(music, k * 0.75, tone(1760 if k % 4 else 2349, 0.06, decay=40, harm=(1,)), 0.025)
wind = np.convolve(np.random.default_rng(1).normal(0, 1, n).astype(np.float32), np.ones(200, np.float32) / 200, "same")
music += wind * 0.12 * (0.6 + 0.4 * np.sin(np.arange(n) / SR * 0.7)).astype(np.float32)
hook_hit(music, 0.35)
for s_ in scene_starts(spec): whoosh(music, s_, 0.1)
write_audio(voice, music, work + "_audio.wav", music_gain=0.55, duck=0.3)

groups = caption_groups(words, 3)
def caption(img, t):
    gi, g = group_at(groups, words, t)
    if g is None: return
    d = ImageDraw.Draw(img); ws = [words[i][0].upper() for i in g]; size = 80
    while d.textlength(" ".join(ws), font=BAR(size)) > W - 200 and size > 36: size -= 4
    f = BAR(size); tw = d.textlength(" ".join(ws), font=f); x = (W - tw) / 2; y = 1640
    d.rectangle([x - 28, y - 12, x + tw + 28, y + size + 22], fill=(15, 10, 8)); d.rectangle([x - 28, y - 12, x - 18, y + size + 22], fill=CYAN)
    for i, w in zip(g, ws):
        on = words[i][1] <= t < words[i][2] + 0.05
        d.text((x, y), w, font=f, fill=CYAN if on else CREAM); x += d.textlength(w + " ", font=f)

def frame(t, fi):
    ln = active_line(spec, t) or spec["lines"][0]; lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]
    img = SCENES[ln["scene"]["type"]](ln["scene"], lt, dur, t); caption(img, t)
    ImageDraw.Draw(img).rectangle([0, H - 10, int(W * t / total), H], fill=CYAN); return img.tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), 0)).save(f"{work}_f{tt_}.png")
    else:
        render(total, frame, work + "_audio.wav", out_path); print(f"done {total:.1f}s")
