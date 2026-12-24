"""Thumbnail for long-form ep14 (1280x720 JPG): glowing meshing gears + a planthopper + 'IT HAS GEARS?!'.
Usage: python3 engine/long/thumb_ep14.py out.jpg"""
import os, sys, math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
W, H = 1280, 720; SS = 3
FD = os.environ.get("FONT_DIR", "/usr/share/fonts/opentype/inter/").rstrip("/") + "/"
BLK = lambda s: ImageFont.truetype(f"{FD}InterDisplay-Black.otf", s)
AMBER, CREAM, LEAF, BG = (255, 188, 64), (246, 248, 236), (132, 214, 96), (10, 22, 16)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
v = np.clip(1 - (((xx - W * 0.68) / (W * 0.62)) ** 2 + ((yy - H * 0.5) / (H * 0.85)) ** 2), 0, 1) ** 1.2
bg = np.array(BG, np.float32) * (0.4 + 1.3 * v[..., None]) + np.random.default_rng(1).normal(0, 2.5, (H, W, 1))
img = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
g = Image.new("L", (W, H), 0); ImageDraw.Draw(g).ellipse([620, 90, 1240, 650], fill=170)
img.paste(Image.new("RGB", (W, H), (150, 96, 20)), (0, 0), g.filter(ImageFilter.GaussianBlur(120)))

big = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0)); d = ImageDraw.Draw(big)
def gear(cx, cy, R, n, rot, col=AMBER, dark=(150, 96, 24)):
    pts = []
    for i in range(n):
        a0 = rot + i * 2 * math.pi / n
        for (da, rr) in ((-0.30, 0.84), (-0.16, 1.11), (0.16, 1.11), (0.30, 0.84)):
            a = a0 + da * 2 * math.pi / n; pts.append(((cx + R * rr * math.cos(a)) * SS, (cy + R * rr * math.sin(a)) * SS))
    d.polygon(pts, fill=col)
    for (r, c) in ((0.62, dark), (0.5, (255, 224, 150)), (0.12, dark)): d.ellipse([(cx - R * r) * SS, (cy - R * r) * SS, (cx + R * r) * SS, (cy + R * r) * SS], fill=c)
    for i in range(5):
        a = rot + i * 2 * math.pi / 5; x, y = cx + R * 0.3 * math.cos(a), cy + R * 0.3 * math.sin(a)
        d.ellipse([(x - R * 0.08) * SS, (y - R * 0.08) * SS, (x + R * 0.08) * SS, (y + R * 0.08) * SS], fill=dark)
R = 140; gear(870, 400, R, 11, 0.12); gear(870 + R * 1.96, 400, R, 11, -0.12)
# planthopper riding on top (side view)
def P(pts): return [(x * SS, y * SS) for x, y in pts]
ox, oy, k = 770, 72, 1.9
def T(pts): return P([(ox + x * k, oy + y * k) for x, y in pts])
d.polygon(T([(12, 52), (26, 22), (58, 12), (86, 26), (96, 46), (88, 60), (30, 64)]), fill=(150, 170, 90))
d.polygon(T([(30, 30), (58, 20), (80, 30), (60, 40)]), fill=(180, 196, 112))
d.ellipse(T([(80, 33), (93, 46)]), fill=(50, 34, 24))
d.line(T([(44, 60), (30, 76), (52, 92), (18, 94)]), fill=(120, 138, 70), width=int(5 * k * SS / 2), joint="curve")
for x in (66, 78): d.line(T([(x, 60), (x + 4, 78), (x + 10, 82)]), fill=(120, 138, 70), width=int(3 * k * SS / 2))
img.paste(big.resize((W, H), Image.LANCZOS), (0, 0), big.resize((W, H), Image.LANCZOS))

def gt(xy, s, f, col, glow=True):
    if glow:
        m = Image.new("L", (W, H), 0); ImageDraw.Draw(m).text(xy, s, font=f, fill=170)
        img.paste(Image.new("RGB", (W, H), col), (0, 0), m.filter(ImageFilter.GaussianBlur(14)))
    dd = ImageDraw.Draw(img); dd.text((xy[0] + 5, xy[1] + 7), s, font=f, fill=(0, 0, 0)); dd.text(xy, s, font=f, fill=col)
gt((48, 160), "IT HAS", BLK(140), CREAM, glow=False)
gt((44, 310), "GEARS?!", BLK(146), AMBER)
d = ImageDraw.Draw(img)
d.rounded_rectangle([50, 52, 520, 108], 28, fill=LEAF); d.text((285, 80), "A REAL INSECT", font=BLK(36), fill=(10, 20, 10), anchor="mm")
img.save(sys.argv[1], quality=92); print("ok")
