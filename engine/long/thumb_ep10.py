"""Thumbnail for long-form ep10 (1280x720 JPG): a glowing ancient flatbread on a chalkboard + 'OLDER THAN FARMING?!'.
Usage: python3 engine/long/thumb_ep10.py out.jpg"""
import os, sys, math, random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
W, H = 1280, 720
FD = os.environ.get("FONT_DIR", "/usr/share/fonts/opentype/inter/").rstrip("/") + "/"
BLK = lambda s: ImageFont.truetype(f"{FD}InterDisplay-Black.otf", s)
HAND = lambda s: ImageFont.truetype(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fonts", "Kalam-Bold.ttf"), s)
MUSTARD, WHITE, PINK = (255, 200, 86), (246, 244, 232), (255, 160, 196)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
bg = np.zeros((H, W, 3), np.float32) + np.array([16, 28, 24], np.float32)
r_ = np.random.default_rng(3).random((H // 60 + 1, W // 60 + 1)).astype(np.float32)
bg += (np.asarray(Image.fromarray((r_ * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)).astype(np.float32)[..., None] / 255 - 0.5) * 24
bg += (np.exp(-(((xx - 340) / 380) ** 2 + ((yy - 400) / 330) ** 2)) * 90)[..., None] * np.array([1.0, 0.7, 0.3], np.float32)
img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8)); d = ImageDraw.Draw(img)
# flatbread (left), slightly charred
cx, cy = 340, 420
sh = Image.new("L", (W, H), 0); ImageDraw.Draw(sh).ellipse([cx - 270, cy - 150, cx + 290, cy + 200], fill=170)
img.paste((4, 8, 6), (0, 0), sh.filter(ImageFilter.GaussianBlur(24))); d = ImageDraw.Draw(img)
d.ellipse([cx - 280, cy - 170, cx + 280, cy + 170], fill=(206, 156, 88), outline=(240, 232, 214), width=6)
d.ellipse([cx - 250, cy - 145, cx + 250, cy + 145], fill=(228, 186, 116))
rr = random.Random(5)
for k in range(34):
    x, y = cx + rr.uniform(-220, 220), cy + rr.uniform(-125, 125)
    if ((x - cx) / 230) ** 2 + ((y - cy) / 130) ** 2 < 1:
        r = rr.uniform(9, 24); d.ellipse([x - r, y - r * 0.7, x + r, y + r * 0.7], fill=(150, 96, 50) if k % 3 else (96, 58, 32))
# age tag
d.rounded_rectangle([150, 120, 560, 215], 26, fill=MUSTARD); d.text((355, 168), "14,400 YRS", font=BLK(66), fill=(14, 24, 21), anchor="mm")
# text (right, upper area; bottom-right corner left clear)
def T(s_, size, x, y, col):
    while d.textlength(s_, font=BLK(size)) > 560: size -= 4
    f = BLK(size); d.text((x + 5, y + 6), s_, font=f, fill=(0, 0, 0), anchor="mm"); d.text((x, y), s_, font=f, fill=col, anchor="mm")
T("OLDER", 150, 960, 180, WHITE)
T("THAN", 150, 960, 330, WHITE)
T("FARMING?!", 150, 960, 480, MUSTARD)
d.text((960, 585), "real bread. really.", font=HAND(54), fill=PINK, anchor="mm")
d.rounded_rectangle([40, 32, 370, 84], 24, fill=(10, 18, 15)); d.text((205, 58), "SOUNDS FAKE · DEEP DIVE", font=BLK(26), fill=(230, 236, 230), anchor="mm")
img.save(sys.argv[1], quality=92); print("ok")
