"""Thumbnail for long-form ep16 (1280x720 JPG): a glowing common swift against a night sky + 'NEVER LANDS?!'.
Usage: python3 engine/long/thumb_ep16.py out.jpg"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
W, H = 1280, 720; SS = 3
FD = os.environ.get("FONT_DIR", "/usr/share/fonts/opentype/inter/").rstrip("/") + "/"
BLK = lambda s: ImageFont.truetype(f"{FD}InterDisplay-Black.otf", s)
GOLD, CREAM, TEAL, BG = (255, 196, 72), (246, 248, 236), (96, 214, 206), (10, 18, 30)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
v = np.clip(1 - (((xx - W * 0.7) / (W * 0.6)) ** 2 + ((yy - H * 0.45) / (H * 0.85)) ** 2), 0, 1) ** 1.2
bg = np.array(BG, np.float32) * (0.4 + 1.6 * v[..., None]) + np.random.default_rng(1).normal(0, 2.5, (H, W, 1))
img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
d = ImageDraw.Draw(img); r = np.random.default_rng(4)
for _ in range(120):
    x, y, s = r.uniform(0, W), r.uniform(0, H), r.uniform(0.8, 2.2); c = int(r.uniform(90, 190)); d.ellipse([x - s, y - s, x + s, y + s], fill=(c, c, min(255, c + 30)))
g = Image.new("L", (W, H), 0); ImageDraw.Draw(g).ellipse([600, 60, 1260, 600], fill=170)
img.paste(Image.new("RGB", (W, H), (60, 90, 150)), (0, 0), g.filter(ImageFilter.GaussianBlur(110)))

def bez(p0, p1, p2, n=24): return [((1 - u) ** 2 * p0[0] + 2 * (1 - u) * u * p1[0] + u * u * p2[0], (1 - u) ** 2 * p0[1] + 2 * (1 - u) * u * p1[1] + u * u * p2[1]) for u in (i / n for i in range(n + 1))]
big = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0)); bd = ImageDraw.Draw(big)
cx, cy, k = 930, 300, 3.0; col = (20, 18, 20)
P = lambda pts: [(x * SS, y * SS) for x, y in pts]
for side in (-1, 1):
    pts = bez((cx, cy - 4 * k), (cx + side * 50 * k, cy - 26 * k), (cx + side * 100 * k, cy + 22 * k))
    pts += bez((cx + side * 100 * k, cy + 22 * k), (cx + side * 50 * k, cy - 6 * k), (cx, cy + 8 * k))
    bd.polygon(P(pts), fill=col)
bd.ellipse(P([(cx - 7 * k, cy - 12 * k), (cx + 7 * k, cy + 20 * k)]), fill=col); bd.ellipse(P([(cx - 6 * k, cy - 16 * k), (cx + 6 * k, cy - 4 * k)]), fill=col)
bd.polygon(P([(cx - 7 * k, cy + 16 * k), (cx + 7 * k, cy + 16 * k), (cx + 10 * k, cy + 36 * k), (cx, cy + 25 * k), (cx - 10 * k, cy + 36 * k)]), fill=col)
bd.ellipse(P([(cx - 3 * k, cy - 11 * k), (cx + 3 * k, cy - 7 * k)]), fill=(210, 206, 196))
sm = big.resize((W, H), Image.LANCZOS)
rim = sm.getchannel("A").filter(ImageFilter.GaussianBlur(10)); img.paste(Image.new("RGB", (W, H), (150, 190, 255)), (0, 0), rim.point(lambda a: int(a * 0.55)))
img.paste(sm, (0, 0), sm)

def gt(xy, s, f, col, glow=True):
    if glow:
        m = Image.new("L", (W, H), 0); ImageDraw.Draw(m).text(xy, s, font=f, fill=170)
        img.paste(Image.new("RGB", (W, H), col), (0, 0), m.filter(ImageFilter.GaussianBlur(14)))
    dd = ImageDraw.Draw(img); dd.text((xy[0] + 5, xy[1] + 7), s, font=f, fill=(0, 0, 0)); dd.text(xy, s, font=f, fill=col)
gt((48, 300), "NEVER", BLK(150), CREAM, glow=False)
gt((44, 460), "LANDS?!", BLK(156), GOLD)
d = ImageDraw.Draw(img)
d.rounded_rectangle([50, 200, 560, 262], 31, fill=TEAL); d.text((305, 231), "10 MONTHS IN THE AIR", font=BLK(36), fill=(10, 20, 24), anchor="mm")
img.save(sys.argv[1], quality=92); print("ok")
