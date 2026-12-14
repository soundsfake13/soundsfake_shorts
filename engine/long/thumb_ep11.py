"""Thumbnail for long-form ep11 (1280x720 JPG): one glowing brain hemisphere + a ghost of the missing half,
'HALF A BRAIN?!'. Usage: python3 engine/long/thumb_ep11.py out.jpg"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
W, H = 1280, 720
FD = os.environ.get("FONT_DIR", "/usr/share/fonts/opentype/inter/").rstrip("/") + "/"
F = lambda s, w="Black": ImageFont.truetype(f"{FD}InterDisplay-{w}.otf", s)

yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
bg = np.zeros((H, W, 3), np.float32) + np.array([6, 4, 18])
bg += (np.exp(-(((xx - 330) / 420) ** 2 + ((yy - 380) / 400) ** 2)) * 70)[..., None] * np.array([0.7, 0.45, 1.0])
img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))

def folds(Wd, Hd, seed=7, freq=1 / 120.0, thick=0.32):
    r = np.random.default_rng(seed); y, x = np.mgrid[0:Hd, 0:Wd].astype(np.float32)
    wx = x + 25 * np.sin(y / 70 + 1.3) + 18 * np.sin(x / 45 + y / 90); wy = y + 25 * np.sin(x / 65 + 0.4) + 14 * np.cos(y / 40)
    f = np.zeros_like(x)
    for _ in range(4):
        a = r.uniform(0, np.pi); k = r.uniform(0.7, 1.3) * freq
        f += np.sin((wx * np.cos(a) + wy * np.sin(a)) * k * 2 * np.pi + r.uniform(0, 6.3))
    v = np.abs(np.sin(f * 2.0))
    return Image.fromarray((np.clip((thick - v) / thick, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.4))

# hemisphere mask (top view, flat medial side on the right), ghost half mirrored
cx, cy, hw, hh = 330, 375, 230, 300
m = Image.new("L", (W, H), 0); ImageDraw.Draw(m).ellipse([cx - hw, cy - hh, cx + hw, cy + hh], fill=255)
ImageDraw.Draw(m).rectangle([cx, 0, W, H], fill=0)
m = m.filter(ImageFilter.GaussianBlur(16)).point(lambda v: 255 if v > 128 else 0)
gx = cx + 44
ghost = Image.new("L", (W, H), 0); ImageDraw.Draw(ghost).ellipse([gx - hw, cy - hh, gx + hw, cy + hh], fill=255)
ImageDraw.Draw(ghost).rectangle([0, 0, gx, H], fill=0)
ghost = ghost.filter(ImageFilter.GaussianBlur(16)).point(lambda v: 255 if v > 128 else 0)
img.paste(Image.new("RGB", (W, H), (60, 40, 110)), (0, 0), ghost.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(5)))
d = ImageDraw.Draw(img)
for y in range(cy - hh + 30, cy + hh - 30, 34): d.line([(cx + 14, y), (cx + 28, y + 18)], fill=(150, 140, 200), width=4)   # dashed cut line
for blur, k in ((60, 0.9), (22, 0.9)):
    img.paste(Image.new("RGB", (W, H), (255, 190, 80)), (0, 0), m.filter(ImageFilter.GaussianBlur(blur)).point(lambda v, kk=k: int(v * kk)))
img.paste(Image.new("RGB", (W, H), (70, 40, 120)), (0, 0), m)
fo = folds(W, H); fm = Image.composite(fo, Image.new("L", (W, H), 0), m)
img.paste(Image.new("RGB", (W, H), (255, 200, 100)), (0, 0), fm)
img.paste(Image.new("RGB", (W, H), (255, 220, 140)), (0, 0), m.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(7)))
d = ImageDraw.Draw(img)

def outlined(x, y, s, size, fill, stroke=10):
    while d.textlength(s, font=F(size)) + 2 * stroke > W - x - 30 and size > 40: size -= 4
    d.text((x, y), s, font=F(size), fill=fill, stroke_width=stroke, stroke_fill=(0, 0, 0))
outlined(640, 120, "HALF", 190, (255, 255, 255))
outlined(640, 320, "A BRAIN?!", 150, (255, 205, 80))
d.rounded_rectangle([630, 40, 1110, 92], 26, fill=(96, 222, 255))
d.text((870, 66), "10 BRAIN FACTS THAT SOUND FAKE", font=F(26, "Bold"), fill=(10, 8, 26), anchor="mm")
img.save(sys.argv[1], quality=92)
print("ok")
