"""Thumbnail for long-form ep09 (1280x720 JPG): storm sky, lightning, glowing temperature spike + '+27° IN 2 MINUTES?!'.
Usage: python3 engine/long/thumb_ep09.py out.jpg"""
import sys, math, random
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
W, H = 1280, 720
FD = os.environ.get("FONT_DIR", "/usr/share/fonts/opentype/inter/").rstrip("/") + "/"
BLK = lambda s: ImageFont.truetype(f"{FD}InterDisplay-Black.otf", s)
GOLD, WHITE, ICE = (255, 206, 70), (245, 248, 255), (130, 215, 255)

def lowf(h, w, cell, seed):
    r = np.random.default_rng(seed); s = r.random((h // cell + 2, w // cell + 2)).astype(np.float32)
    return np.clip(np.asarray(Image.fromarray(s, "F").resize((w, h), Image.BICUBIC)), 0, 1)
yy = np.linspace(0, 1, H, dtype=np.float32)[:, None, None]
bg = np.array([12, 18, 34], np.float32) * (1 - yy) + np.array([30, 22, 34], np.float32) * yy
cl = np.clip((lowf(H, W, 170, 3) * 0.6 + lowf(H, W, 60, 4) * 0.4 - 0.42) * 2.4, 0, 1) * np.clip(1.2 - yy[..., 0] * 1.3, 0, 1)
bg = bg + cl[..., None] * np.array([60, 74, 104], np.float32)
img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))

def jag(x0, y0, x1, y1, seed, rough=0.2, depth=6):
    r = random.Random(seed); pts = [(x0, y0), (x1, y1)]
    for _ in range(depth):
        new = [pts[0]]
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            L = math.hypot(bx - ax, by - ay); nx, ny = -(by - ay) / (L + 1e-6), (bx - ax) / (L + 1e-6); o = r.uniform(-1, 1) * L * rough
            new += [((ax + bx) / 2 + nx * o, (ay + by) / 2 + ny * o), (bx, by)]
        pts = new
    return pts
def glowline(pts, col, w, gcol, gw, blur):
    g = Image.new("L", (W, H), 0); ImageDraw.Draw(g).line(pts, fill=255, width=gw, joint="curve")
    img.paste(Image.new("RGB", (W, H), gcol), (0, 0), g.filter(ImageFilter.GaussianBlur(blur)))
    d = ImageDraw.Draw(img); d.line(pts, fill=col, width=w, joint="curve")
# lightning behind the graph
b = jag(560, -10, 470, 330, 5, 0.22); glowline(b, (225, 235, 255), 5, (120, 160, 255), 30, 14)
ImageDraw.Draw(img).line(b, fill=WHITE, width=2)
# temperature spike: -20 -> +7 in 2 minutes, then up and crash
x0, base, top = 90, 600, 250
pts = [(x0, base), (x0 + 18, top), (x0 + 330, top - 40), (x0 + 430, base)]
glowline(pts, (255, 196, 96), 14, (255, 130, 40), 60, 22)
d = ImageDraw.Draw(img)
for (x, y) in pts[:2]:
    g = Image.new("L", (W, H), 0); ImageDraw.Draw(g).ellipse([x - 30, y - 30, x + 30, y + 30], fill=230)
    img.paste(Image.new("RGB", (W, H), (255, 220, 160)), (0, 0), g.filter(ImageFilter.GaussianBlur(12)))
    d = ImageDraw.Draw(img); d.ellipse([x - 13, y - 13, x + 13, y + 13], fill=WHITE)
d.rounded_rectangle([x0 - 50, base + 34, x0 + 110, base + 94], 30, fill=ICE); d.text((x0 + 30, base + 64), "−20°", font=BLK(40), fill=(10, 16, 30), anchor="mm")
d.rounded_rectangle([x0 + 40, top - 92, x0 + 190, top - 32], 30, fill=GOLD); d.text((x0 + 115, top - 62), "+7°", font=BLK(40), fill=(10, 16, 30), anchor="mm")
# text (upper right; bottom-right corner left clear for YouTube's timestamp)
def T(s, size, x, y, col, maxw=640):
    while d.textlength(s, font=BLK(size)) > maxw: size -= 4
    f = BLK(size); d.text((x + 6, y + 7), s, font=f, fill=(0, 0, 0), anchor="mm"); d.text((x, y), s, font=f, fill=col, anchor="mm")
T("+27°", 230, 930, 200, GOLD)
T("IN 2", 120, 930, 375, WHITE)
T("MINUTES?!", 120, 930, 490, WHITE)
d.rounded_rectangle([40, 30, 400, 82], 24, fill=(10, 16, 30)); d.text((220, 56), "SOUNDS FAKE · WEATHER", font=BLK(28), fill=(225, 230, 245), anchor="mm")
img.save(sys.argv[1], quality=92); print("ok")
