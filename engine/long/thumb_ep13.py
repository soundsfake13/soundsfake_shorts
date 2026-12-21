"""Thumbnail for long-form ep13 (1280x720 JPG): lamplit T-shaped stone pillars + 'BUILT BEFORE FARMING?!'.
Usage: python3 engine/long/thumb_ep13.py out.jpg"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
W, H = 1280, 720
ED = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fonts") + "/"
FD = os.environ.get("FONT_DIR", "/usr/share/fonts/opentype/inter/").rstrip("/") + "/"
def CIN(s):
    f = ImageFont.truetype(ED + "Cinzel[wght].ttf", s)
    try: f.set_variation_by_name("Black")
    except Exception: pass
    return f
BLK = lambda s: ImageFont.truetype(f"{FD}InterDisplay-Black.otf", s)
GOLD, CREAM, TERRA, BG = (240, 186, 86), (248, 238, 214), (220, 96, 54), (26, 20, 16)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
lamp = np.clip(1 - (((xx - W * 0.72) / (W * 0.6)) ** 2 + ((yy - H * 0.45) / (H * 0.8)) ** 2), 0, 1) ** 1.3
bg = np.array(BG, np.float32) * (0.45 + 1.1 * lamp[..., None]) + np.random.default_rng(1).normal(0, 3, (H, W, 1))
img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(img)
# warm glow behind pillars
g = Image.new("L", (W, H), 0); ImageDraw.Draw(g).ellipse([700, 120, 1240, 660], fill=150)
img.paste(Image.new("RGB", (W, H), (150, 90, 36)), (0, 0), g.filter(ImageFilter.GaussianBlur(110))); d = ImageDraw.Draw(img)
def pillar(x, base, h, col, dark, carve=None):
    w = h * 0.26
    d.polygon([(x - w / 2, base), (x - w / 2 * 0.92, base - h * 0.78), (x + w / 2 * 0.92, base - h * 0.78), (x + w / 2, base)], fill=col)
    d.polygon([(x - w * 1.25, base - h * 0.78), (x - w * 1.18, base - h), (x + w * 1.18, base - h), (x + w * 1.25, base - h * 0.78)], fill=col)
    d.line([(x - w * 1.25, base - h * 0.78), (x + w * 1.25, base - h * 0.78)], fill=dark, width=4)
    d.polygon([(x + w / 2 * 0.6, base), (x + w / 2 * 0.55, base - h * 0.78), (x + w / 2 * 0.92, base - h * 0.78), (x + w / 2, base)], fill=dark)
    if carve:
        s = w / 150; y = base - h * 0.5; x0 = x - w * 0.05
        d.polygon([(x0 - 50 * s, y), (x0 + 30 * s, y - 8 * s), (x0 + 40 * s, y - 26 * s), (x0 + 48 * s, y - 10 * s), (x0 + 58 * s, y - 28 * s), (x0 + 60 * s, y - 4 * s), (x0 + 44 * s, y + 14 * s), (x0 - 40 * s, y + 16 * s)], fill=dark)
        d.polygon([(x0 - 50 * s, y), (x0 - 90 * s, y + 20 * s), (x0 - 40 * s, y + 14 * s)], fill=dark)
        for lx in (-34, -14, 18, 36): d.line([(x0 + lx * s, y + 12 * s), (x0 + lx * s, y + 46 * s)], fill=dark, width=max(2, int(6 * s)))
        pts = [(x0 - 60 * s + k * 8 * s, base - h * 0.22 + 14 * s * math.sin(k * 0.7)) for k in range(16)]
        d.line(pts, fill=dark, width=max(2, int(8 * s)), joint="curve")
d.ellipse([560, 610, 1400, 780], fill=(44, 34, 26))
pillar(830, 650, 330, (120, 104, 82), (80, 68, 54)); pillar(1250, 650, 330, (120, 104, 82), (80, 68, 54))
pillar(960, 690, 560, (222, 202, 162), (156, 132, 98), carve=True)
pillar(1180, 700, 520, (210, 190, 152), (148, 124, 92))
# text
def gt(xy, s, f, col, glow=True):
    if glow:
        m = Image.new("L", (W, H), 0); ImageDraw.Draw(m).text(xy, s, font=f, fill=170)
        img.paste(Image.new("RGB", (W, H), col), (0, 0), m.filter(ImageFilter.GaussianBlur(14)))
    dd = ImageDraw.Draw(img); dd.text((xy[0] + 5, xy[1] + 6), s, font=f, fill=(8, 6, 4)); dd.text(xy, s, font=f, fill=col)
gt((44, 120), "BUILT", CIN(132), CREAM, glow=False)
gt((44, 255), "BEFORE", CIN(132), CREAM, glow=False)
gt((40, 385), "FARMING?!", CIN(150), GOLD)
d = ImageDraw.Draw(img)
d.rounded_rectangle([44, 40, 470, 94], 12, fill=TERRA); d.text((257, 67), "11,500 YEARS OLD", font=BLK(32), fill=CREAM, anchor="mm")
img.save(sys.argv[1], quality=92); print("ok")
