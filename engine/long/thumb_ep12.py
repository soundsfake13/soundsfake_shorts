"""Thumbnail for long-form ep12 (1280x720 JPG): the 12-minute cliff. Usage: python3 engine/long/thumb_ep12.py out.jpg"""
import math, os, random, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
W, H = 1280, 720
FD = os.environ.get("FONT_DIR", "/usr/share/fonts/opentype/inter/").rstrip("/") + "/"
F = lambda s, w="Black": ImageFont.truetype(f"{FD}InterDisplay-{w}.otf", s)
r = random.Random(5)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
bg = np.zeros((H, W, 3), np.float32) + np.array([4, 6, 18])
bg += (np.exp(-(((xx - 1050) / 380) ** 2 + ((yy - 130) / 260) ** 2)) * 70)[..., None] * np.array([0.5, 0.8, 1.0])
img = Image.fromarray(bg.astype(np.uint8)); d = ImageDraw.Draw(img)
for _ in range(240):
    x, y, s = r.uniform(0, W), r.uniform(0, H), r.choice([1, 1, 2]); c = r.randint(120, 255); d.ellipse([x - s, y - s, x + s, y + s], fill=(c, c, 255))
# Uranus in the sky
cx, cy, R = 1060, 150, 95
X, Y = np.meshgrid(np.arange(-R, R, dtype=np.float32), np.arange(-R, R, dtype=np.float32))
d2 = (X ** 2 + Y ** 2) / R ** 2; disk = np.clip((1 - np.sqrt(d2)) * R, 0, 1); z = np.sqrt(np.clip(1 - d2, 0, 1))
lam = np.clip(-0.5 * X / R - 0.4 * Y / R + 0.75 * z, 0, 1)
col = np.array([150, 220, 230], np.float32) * (0.12 + 1.05 * lam)[..., None]
pl = Image.fromarray(np.dstack([np.clip(col, 0, 255), disk * 255]).astype(np.uint8), "RGBA"); img.paste(pl, (cx - R, cy - R), pl); d = ImageDraw.Draw(img)
# giant cliff on the right
top, floor_, edge = 150, 720, 820
face = [(edge + 14 * math.sin(k * 1.3) + k * 1.5, top + (floor_ - top) * k / 30) for k in range(31)]
d.polygon([(W, top + 10), (edge + 200, top - 6), (edge, top)] + face + [(W, H)], fill=(0, 0, 0))
d.polygon([(edge, top)] + face + [(edge - 60, floor_), (edge - 60, H), (W, H), (W, top + 10), (edge + 200, top - 6)], fill=(125, 127, 138))
m = Image.new("L", (W, H), 0); ImageDraw.Draw(m).polygon([(edge, top)] + face + [(W, H), (W, top + 10), (edge + 200, top - 6)], fill=255)
gx = np.clip((xx - edge) / (W - edge), 0, 1); gy_ = np.clip((yy - top) / (H - top), 0, 1)
shade = (np.array([70, 72, 85], np.float32) + (gx * 90 - gy_ * 30)[..., None] * np.array([1, 1, 1.05]) + np.random.default_rng(2).normal(0, 6, (H, W, 1))).clip(0, 255)
img.paste(Image.fromarray(shade.astype(np.uint8)), (0, 0), m); d = ImageDraw.Draw(img)
d.line([(edge, top)] + face, fill=(175, 178, 190), width=4); d.line([(edge, top), (edge + 200, top - 6), (W, top + 10)], fill=(190, 192, 205), width=4)
for k in range(0, 30, 3): d.line([face[k], (face[k][0] + 120, face[k][1] + 25)], fill=(60, 62, 72), width=3)
d.polygon([(0, floor_ - 30), (edge, floor_ - 10), (edge, H), (0, H)], fill=(80, 82, 92))
# tiny falling figure + dotted path
fx = edge - 40
for k in range(9): d.ellipse([fx - 3, top + 10 + k * 26 - 3, fx + 3, top + 10 + k * 26 + 3], fill=(200, 210, 230))
glow = Image.new("L", (W, H), 0); ImageDraw.Draw(glow).ellipse([fx - 30, 400 - 30, fx + 30, 400 + 30], fill=200)
img.paste(Image.new("RGB", (W, H), (130, 210, 255)), (0, 0), glow.filter(ImageFilter.GaussianBlur(14))); d = ImageDraw.Draw(img)
d.ellipse([fx - 13, 387, fx + 13, 413], fill=(255, 255, 255))
def outlined(x, y, s, size, fill, stroke=10):
    d.text((x, y), s, font=F(size), fill=fill, stroke_width=stroke, stroke_fill=(0, 0, 0))
outlined(50, 120, "FALLING", 128, (255, 255, 255))
outlined(50, 265, "FOR 12", 150, (255, 210, 70))
outlined(50, 430, "MINUTES?!", 128, (255, 90, 70))
d.rounded_rectangle([50, 620, 640, 684], 32, fill=(255, 210, 70))
d.text((345, 652), "10 STRANGE WORLDS THAT SOUND FAKE", font=F(28, "Bold"), fill=(14, 16, 30), anchor="mm")
img.save(sys.argv[1], quality=92)
print("ok")
