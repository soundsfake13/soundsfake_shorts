"""Thumbnail for long-form ep15 (1280x720 JPG): a glowing sugar cube + 'ALL OF US IN THIS?!'.
Usage: python3 engine/long/thumb_ep15.py out.jpg"""
import os, sys, math, random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
W, H = 1280, 720; SS = 3
FD = os.environ.get("FONT_DIR", "/usr/share/fonts/opentype/inter/").rstrip("/") + "/"
BLK = lambda s: ImageFont.truetype(f"{FD}InterDisplay-Black.otf", s)
CYAN, CREAM, GOLD, BG = (80, 214, 255), (246, 248, 255), (255, 196, 80), (8, 12, 28)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
v = np.clip(1 - (((xx - W * 0.72) / (W * 0.6)) ** 2 + ((yy - H * 0.45) / (H * 0.85)) ** 2), 0, 1) ** 1.2
bg = np.array(BG, np.float32) * (0.4 + 1.6 * v[..., None]) + np.random.default_rng(1).normal(0, 2.5, (H, W, 1))
grid = (((xx % 64) < 1.3) | ((yy % 64) < 1.3)).astype(np.float32)
bg += grid[..., None] * np.array((14, 22, 46), np.float32) * (0.3 + 0.7 * v[..., None])
img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
g = Image.new("L", (W, H), 0); ImageDraw.Draw(g).ellipse([700, 90, 1180, 560], fill=200)
img.paste(Image.new("RGB", (W, H), (60, 120, 220)), (0, 0), g.filter(ImageFilter.GaussianBlur(90)))

big = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0)); d = ImageDraw.Draw(big)
cx, cy = 930, 380
r = random.Random(3)
# sugar cube
a, b = 150, 86
top = [(cx, cy - 2 * b), (cx + a, cy - b), (cx, cy), (cx - a, cy - b)]
left = [(cx - a, cy - b), (cx, cy), (cx, cy + 2 * b + 14), (cx - a, cy + b + 14)]
right = [(cx, cy), (cx + a, cy - b), (cx + a, cy + b + 14), (cx, cy + 2 * b + 14)]
P = lambda pts: [(x * SS, y * SS) for x, y in pts]
d.polygon(P(top), fill=(255, 255, 255)); d.polygon(P(left), fill=(214, 224, 244)); d.polygon(P(right), fill=(180, 192, 222))
for _ in range(90):
    f = r.choice((top, left, right)); u_, w_ = r.random(), r.random()
    x = f[0][0] + (f[1][0] - f[0][0]) * u_ + (f[3][0] - f[0][0]) * w_; y = f[0][1] + (f[1][1] - f[0][1]) * u_ + (f[3][1] - f[0][1]) * w_
    d.ellipse([(x - 4) * SS, (y - 4) * SS, (x + 4) * SS, (y + 4) * SS], fill=(236, 240, 252) if f is not top else (226, 232, 246))
sm = big.resize((W, H), Image.LANCZOS); img.paste(sm, (0, 0), sm)

def gt(xy, s, f, col, glow=True):
    if glow:
        m = Image.new("L", (W, H), 0); ImageDraw.Draw(m).text(xy, s, font=f, fill=170)
        img.paste(Image.new("RGB", (W, H), col), (0, 0), m.filter(ImageFilter.GaussianBlur(14)))
    dd = ImageDraw.Draw(img); dd.text((xy[0] + 5, xy[1] + 7), s, font=f, fill=(0, 0, 0)); dd.text(xy, s, font=f, fill=col)
gt((48, 150), "ALL OF US", BLK(122), CREAM, glow=False)
gt((44, 290), "IN THIS?!", BLK(138), CYAN)
d = ImageDraw.Draw(img)
d.rounded_rectangle([50, 52, 470, 108], 28, fill=GOLD); d.text((260, 80), "REAL PHYSICS", font=BLK(36), fill=(10, 14, 28), anchor="mm")
d.rounded_rectangle([50, 470, 560, 530], 30, fill=(14, 22, 48)); d.text((305, 500), "8 BILLION PEOPLE · 1 CUBE", font=BLK(30), fill=CREAM, anchor="mm")
img.save(sys.argv[1], quality=92); print("ok")
