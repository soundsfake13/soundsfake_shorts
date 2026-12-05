"""Day 63 — SONAR-CONTOUR style (a shrimp's heart is in its head).
A deep-sea sonar scope in the abyss:
- pitch-black water with a faint teal centre glow, drifting marine snow and a slow caustic shimmer;
- a sonar PPI display: dim range rings, bearing ticks, and a rotating beam whose light persists behind it
  (phosphor afterglow) - everything the beam crosses flares up, then settles to a dim glow;
- the shrimp is drawn as a TOPOGRAPHIC CONTOUR SCAN: iso-lines of the silhouette's distance field (glowing
  cyan, brighter rim, fading toward the core), segment arcs, jointed legs, swimmerets, long antennae, eye stalk;
- organs light up as sonar "contacts" in their own colours: coral beating heart (with lub-dub pulse rings),
  amber feathered gills, white-cyan brain lobes, amber striated tail muscle; hemolymph particles leave the heart
  through arteries, wash through the open body spaces and turn vivid blue as they pass the gills;
- head + chest drawn as two contour blobs whose distance fields smoothly merge, then morph into the carapace;
- type: Chakra Petch Bold glowing titles (cyan / coral / blue) that decode in from scrambled glyphs, Share Tech Mono
  HUD readouts and callout labels with leader lines;
- cuts are SONAR PINGS: a bright ring expands from the scope centre and the new scene is revealed inside it;
- captions: black glass panel with cyan rules, white words, active word black on a cyan block;
- ending: a sonar-glass slider FAKE -> TRUE whose knob is a pinging dot; the track floods cyan, then the frame
  dissolves back into the hook.
Music: original D-minor abyss bed (sub drone, slow detuned pad, sparse glassy arpeggio), sonar pings each beam
revolution and on cuts, heartbeat thumps in the heart scenes, bubbles.
Usage: python3 engine/styles/day63_sonar.py spec.json out.mp4 [t1,t2 preview]
"""
import json, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from core import *

spec = json.load(open(sys.argv[1])); out_path = sys.argv[2]; work = out_path[:-4]

CYAN = np.array((70, 235, 255), np.float32) / 255
TEAL = np.array((20, 120, 140), np.float32) / 255
CORAL = np.array((255, 92, 78), np.float32) / 255
AMBER = np.array((255, 176, 60), np.float32) / 255
WHITE = np.array((225, 250, 255), np.float32) / 255
BLUE = np.array((50, 110, 255), np.float32) / 255
PALE = np.array((200, 200, 185), np.float32) / 255
HEAD = "ChakraPetch-Bold.ttf"; SEMI = "ChakraPetch-SemiBold.ttf"; MONO = "ShareTechMono-Regular.ttf"

def cl(u): return max(0.0, min(1.0, u))

_F = {}
def F(name, s):
    k = (name, int(s))
    if k not in _F: _F[k] = ImageFont.truetype(f"{FONTS}/{name}", int(s))
    return _F[k]
_TM = {}
def tmask(s, font, size):
    k = (s, font, int(size))
    if k in _TM: return _TM[k]
    f = F(font, size); tw = f.getlength(s); asc, desc = f.getmetrics()
    im = Image.new("L", (int(tw) + 60, asc + desc + 60), 0); ImageDraw.Draw(im).text((30, 30), s, font=f, fill=255)
    m = np.asarray(im).astype(np.float32) / 255
    ys = np.where(m.max(1) > 0.02)[0]; xs = np.where(m.max(0) > 0.02)[0]
    if len(ys) == 0: m = np.zeros((2, 2), np.float32)
    else: m = m[ys[0]: ys[-1] + 1, xs[0]: xs[-1] + 1].copy()
    _TM[k] = m; return m

def add(buf, m, x0, y0, col, a=1.0):
    h, w = m.shape; x0, y0 = int(round(x0)), int(round(y0))
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + w, buf.shape[1]), min(y0 + h, buf.shape[0])
    if xa >= xb or ya >= yb: return
    buf[ya:yb, xa:xb] += m[ya - y0: yb - y0, xa - x0: xb - x0, None] * (np.asarray(col, np.float32) * a)

GLYPHS = "ABCDEFGHJKLMNPRSTUVXYZ0123456789#%/<>="
def gtext(buf, s, size, x, y, col, font=HEAD, anchor="c", a=1.0, decode=9.0, seed=0):
    """Glowing text; decode<1 shows scrambled glyphs settling left to right."""
    if decode < 1.0:
        r = np.random.default_rng(abs(seed + int(max(decode, 0) * 20)))
        n = len(s); k = int(n * cl(decode * 1.4) ** 0.8)
        s = s[:k] + "".join(c if c == " " else GLYPHS[r.integers(len(GLYPHS))] for c in s[k:])
    m = tmask(s, font, size); h, w = m.shape
    x0 = x - w / 2 if anchor == "c" else (x - w if anchor == "r" else x)
    add(buf, m, x0, y, col, a); return w, h

YY, XX = np.mgrid[0:H, 0:W].astype(np.float32)

# ---------------------------------------------------------------- shrimp geometry (canonical, full res)
S4 = 16
def P(pts): return np.round(np.asarray(pts, np.float64) * S4).astype(np.int32)
def poly(m, pts, v=255): cv2.fillPoly(m, [P(pts)], v, cv2.LINE_AA, shift=4)
def ell(m, c, ax, ang=0, v=255, th=-1):
    cv2.ellipse(m, (int(round(c[0] * S4)), int(round(c[1] * S4))), (max(1, int(ax[0] * S4)), max(1, int(ax[1] * S4))),
                ang, 0, 360, v, th, cv2.LINE_AA, shift=4)
def circ(m, c, r, v=255, th=-1):
    cv2.circle(m, (int(round(c[0] * S4)), int(round(c[1] * S4))), max(1, int(r * S4)), v, th, cv2.LINE_AA, shift=4)
def pline(m, pts, th, v=255, closed=False):
    cv2.polylines(m, [P(pts)], closed, v, max(1, int(round(th))), cv2.LINE_AA, shift=4)
def bez(p0, p1, p2, n=32):
    u = np.linspace(0, 1, n)[:, None]; p0, p1, p2 = map(np.asarray, (p0, p1, p2))
    return (1 - u) ** 2 * p0 + 2 * (1 - u) * u * p1 + u * u * p2

# abdomen spine: arc from behind the carapace, curving down to the tail
SEG_C = []
for i in range(7):
    a = math.radians(-70 + i * 21)
    SEG_C.append((600 + 250 * math.sin(math.radians(i * 21)) * 1.0 + 0, 0))
# explicit points for a natural curl
SEG_C = [(612, 868), (690, 872), (762, 892), (822, 930), (862, 982), (878, 1040), (870, 1094)]
SEG_R = [96, 90, 82, 73, 63, 54, 44]
CARA_C, CARA_AX, CARA_ANG = (430, 880), (200, 104), -4
EYE = (262, 842)

def carapace_mask():
    m = np.zeros((H, W), np.uint8)
    ell(m, CARA_C, CARA_AX, CARA_ANG)
    # rostrum (saw-toothed spike pointing forward)
    top = [(300, 806), (250, 800)]
    pts = [(330, 812), (236, 792), (226, 784), (204, 786), (186, 778), (164, 780), (128, 770), (172, 796), (240, 826), (320, 846)]
    poly(m, pts)
    return m

def shrimp_mask():
    m = carapace_mask()
    for c, r in zip(SEG_C, SEG_R): circ(m, c, r)
    # tail fan (telson + uropods)
    tip = SEG_C[-1]
    for ang, L, wdt in ((200, 150, 26), (222, 160, 34), (178, 150, 30)):
        a = math.radians(ang); c = (tip[0] + math.cos(a) * L * 0.55, tip[1] - math.sin(a) * L * 0.55)
        ell(m, c, (L * 0.55, wdt), -ang)
    return m

def sdf(mask):
    din = cv2.distanceTransform((mask > 127).astype(np.uint8), cv2.DIST_L2, 5)
    dout = cv2.distanceTransform((mask <= 127).astype(np.uint8), cv2.DIST_L2, 5)
    return din - dout

def contour_lines(d, spacing=15.0, rim=1.0, core_fade=90.0, width=1.3):
    """Iso-lines of a signed distance field (inside positive)."""
    fr = np.mod(np.maximum(d, 0), spacing); dl = np.minimum(fr, spacing - fr)
    iso = np.clip(1 - dl / width, 0, 1) * (d > 2) * np.exp(-np.maximum(d, 0) / core_fade)
    edge = np.exp(-np.abs(d) / 1.6) * rim
    halo = np.exp(-np.maximum(-d, 0) / 9) * (d < 0) * 0.10
    return np.clip(iso * 0.75 + edge + halo, 0, 2).astype(np.float32)

MASK = shrimp_mask(); D = sdf(MASK)
BODY = contour_lines(D)
DET = np.zeros((H, W), np.uint8)            # line details (drawn at 255 = full)
# segment boundary arcs
for i in range(len(SEG_C) - 1):
    a, b = np.array(SEG_C[i]), np.array(SEG_C[i + 1]); mid = (a + b) / 2; dvec = b - a
    nrm = np.array([-dvec[1], dvec[0]]) / np.linalg.norm(dvec); r = (SEG_R[i] + SEG_R[i + 1]) / 2 * 0.98
    pline(DET, bez(mid + nrm * r, mid + dvec * 0.18, mid - nrm * r, 24), 3)
# carapace groove + rear edge
pline(DET, bez((360, 800), (440, 860), (560, 820)), 2)
pline(DET, bez((600, 790), (640, 880), (600, 965)), 3)
# eye stalk + eye
pline(DET, [(300, 850), EYE], 6)
circ(DET, EYE, 24, 255, 3); circ(DET, (EYE[0] - 6, EYE[1] - 6), 7)
# antennae: long whips sweeping back over the body
for (p0, p1, p2, w) in (((250, 870), (60, 640), (620, 420), 3), ((262, 880), (20, 760), (520, 560), 3),
                         ((240, 880), (110, 900), (60, 980), 3), ((236, 876), (150, 940), (110, 1000), 3)):
    pline(DET, bez(p0, p1, p2, 60), w)
# antennal scale
pline(DET, [(262, 892), (170, 900), (150, 892), (250, 872)], 3, closed=True)
# walking legs: 5 jointed pairs under the carapace
for i, x in enumerate((310, 360, 410, 460, 510)):
    L1 = 70 + 6 * i; L2 = 78 + 4 * i
    kn = (x - 34 + 4 * i, 955 + L1)
    ft = (kn[0] + 30 - 6 * i, kn[1] + L2)
    pline(DET, [(x, 952), kn], 4); pline(DET, [kn, ft], 3)
    circ(DET, kn, 4)
# swimmerets under the abdomen
for i in range(1, 5):
    c = np.array(SEG_C[i]); r = SEG_R[i]
    base = c + np.array([-0.55, 0.83]) * r
    pline(DET, [tuple(base), tuple(base + np.array([-40, 60]))], 4)
    pline(DET, [tuple(base + np.array([-40, 60])), tuple(base + np.array([-62, 74]))], 3)
DET_F = cv2.GaussianBlur(DET.astype(np.float32) / 255, (0, 0), 0.6)
BODY_ALL = np.clip(BODY + DET_F, 0, 2)

# organs (canonical)
HEART_C = (515, 812)
BRAIN_C = (300, 866)
GILL_BOX = (360, 560, 905, 975)
def organ_heart(beat):
    m = np.zeros((H, W), np.uint8)
    s = 1 + 0.16 * beat
    poly(m, [(HEART_C[0] - 52 * s, HEART_C[1] + 4), (HEART_C[0] - 8 * s, HEART_C[1] - 30 * s),
             (HEART_C[0] + 50 * s, HEART_C[1] - 6 * s), (HEART_C[0] + 20 * s, HEART_C[1] + 28 * s)])
    m = cv2.GaussianBlur(m, (0, 0), 6)
    m = (m > 90).astype(np.uint8) * 255
    return contour_lines(sdf(m), spacing=7, core_fade=60, width=1.2) * 1.3 + (m > 0) * 0.18
def organ_brain():
    m = np.zeros((H, W), np.uint8)
    ell(m, (BRAIN_C[0] - 14, BRAIN_C[1]), (22, 16), 20); ell(m, (BRAIN_C[0] + 14, BRAIN_C[1] + 2), (22, 16), -20)
    return contour_lines(sdf(m), spacing=6, core_fade=40, width=1.1) * 1.3 + (m > 0) * 0.2
def organ_gills():
    m = np.zeros((H, W), np.uint8)
    for j in range(7):
        x = 380 + j * 27
        pline(m, bez((x, 910), (x + 22, 940), (x + 4, 972), 20), 3)
        for k in range(5):
            y = 918 + k * 11
            pline(m, [(x + 8, y), (x + 20, y + 6)], 2)
    return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 0.7) * 1.4
def organ_muscle():
    """Chevron striations filling the abdomen."""
    m = np.zeros((H, W), np.uint8)
    for i in range(len(SEG_C) - 1):
        a, b = np.array(SEG_C[i], np.float32), np.array(SEG_C[i + 1], np.float32)
        dvec = b - a; L = np.linalg.norm(dvec); u = dvec / L; nrm = np.array([-u[1], u[0]])
        for k in range(7):
            c = a + u * (L * (k + 0.5) / 7); r = SEG_R[i] * 0.82
            pline(m, [tuple(c + nrm * r), tuple(c + u * 16), tuple(c - nrm * r)], 3)
    abd = np.zeros((H, W), np.uint8)
    for c, r in zip(SEG_C, SEG_R): circ(abd, c, r - 10)
    m = np.minimum(m, abd)
    return cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), 0.8)
HEART_FR = [organ_heart(b) for b in np.linspace(0, 1, 6)]
BRAIN = organ_brain(); GILLS = organ_gills(); MUSCLE = organ_muscle()
# muscle reveal order: distance along abdomen
ABD_ORDER = np.clip((XX - 600) / 300, 0, 1)

def beat_at(t):
    ph = (t * 1.25) % 1.0
    return max(math.exp(-((ph - 0.05) / 0.06) ** 2), 0.65 * math.exp(-((ph - 0.28) / 0.06) ** 2))

# hemolymph paths (canonical): heart -> artery -> open sinuses -> gills -> heart
def path_pts(pts, n=120):
    pts = np.asarray(pts, np.float32); seg = np.linalg.norm(np.diff(pts, axis=0), axis=1); cum = np.r_[0, np.cumsum(seg)]
    s = np.linspace(0, cum[-1], n)
    return np.stack([np.interp(s, cum, pts[:, 0]), np.interp(s, cum, pts[:, 1])], 1), cum[-1]
PATHS = [
    [(515, 812), (420, 812), (330, 840), (300, 890), (330, 935), (400, 940), (470, 935), (520, 880), (515, 812)],
    [(530, 808), (640, 830), (740, 860), (820, 920), (850, 1000), (830, 1060), (790, 1010), (720, 950), (620, 930), (520, 945), (470, 925), (515, 812)],
    [(505, 820), (470, 870), (430, 990), (400, 1010), (380, 960), (440, 945), (515, 880), (515, 812)],
    [(520, 815), (600, 860), (680, 905), (760, 960), (700, 975), (600, 950), (500, 950), (440, 930), (500, 860), (520, 815)],
]
PATHS = [path_pts(p, 200) for p in PATHS]
GILL_POS = 0.0
rngp = np.random.default_rng(5)
PARTS = [(rngp.integers(len(PATHS)), rngp.random(), rngp.normal(0, 7, 2), 0.7 + 0.6 * rngp.random()) for _ in range(140)]

def draw_particles(Cbuf, lt, mode):
    """mode 'flow' = pale hemolymph; 'blue' = turns blue after passing the gill zone."""
    lay = np.zeros((H, W, 3), np.float32)
    for pi, u0, off, sp in PARTS:
        pts, L = PATHS[pi]
        u = (u0 + lt * sp * 160 / L) % 1.0
        p = pts[int(u * (len(pts) - 1))]
        wob = np.array([math.sin(lt * 3 + u0 * 20), math.cos(lt * 2.6 + u0 * 13)]) * 5
        x, y = p + off + wob
        if mode == "blue":
            # oxygenated after crossing the gill box; deoxygenated after leaving the heart
            gx0, gx1, gy0, gy1 = GILL_BOX
            k = int(u * (len(pts) - 1))
            seg = pts[: k + 1]
            passed = np.any((seg[:, 0] > gx0) & (seg[:, 0] < gx1) & (seg[:, 1] > gy0 - 10) & (seg[:, 1] < gy1))
            col = BLUE * 1.6 if passed else PALE * 0.8
            r = 6 if passed else 4
        else:
            col = PALE * 0.9; r = 4
        cv2.circle(lay, (int(x * 4), int(y * 4)), int(r * 4), tuple(float(c) for c in col), -1, cv2.LINE_AA, shift=2)
    Cbuf += lay

# ---------------------------------------------------------------- scope / screen space
PPI = (540.0, 1010.0)
ANG = np.arctan2(YY - PPI[1], XX - PPI[0]).astype(np.float32)
RAD = np.hypot(XX - PPI[0], YY - PPI[1]).astype(np.float32)
REV = 3.2
def beam_angle(t): return (t * 2 * math.pi / REV) % (2 * math.pi) - math.pi
def persist(t):
    b = beam_angle(t)
    d = np.mod(b - ANG, 2 * np.pi)
    return (0.42 + 0.9 * np.exp(-d / 0.55)).astype(np.float32), d

def scope_grid():
    g = np.zeros((H, W), np.float32)
    for r in (180, 360, 540, 720, 900):
        g += np.exp(-((RAD - r) / 1.1) ** 2) * 0.35
    m = np.zeros((H, W), np.uint8)
    for k in range(72):
        a = math.radians(k * 5); L = 26 if k % 6 == 0 else 12
        p0 = (PPI[0] + math.cos(a) * 720, PPI[1] + math.sin(a) * 720)
        p1 = (PPI[0] + math.cos(a) * (720 + L), PPI[1] + math.sin(a) * (720 + L))
        pline(m, [p0, p1], 2)
    for a in (0, 90, 180, 270):
        aa = math.radians(a)
        pline(m, [(PPI[0] + math.cos(aa) * 30, PPI[1] + math.sin(aa) * 30), (PPI[0] + math.cos(aa) * 900, PPI[1] + math.sin(aa) * 900)], 1, 120)
    g += m.astype(np.float32) / 255 * 0.5
    return g
GRID = scope_grid()

def background():
    g = np.exp(-(RAD / 900) ** 2)
    base = np.array((2, 7, 11), np.float32)[None, None] + g[..., None] * np.array((4, 26, 34), np.float32)[None, None]
    r = np.random.default_rng(3)
    nz = cv2.GaussianBlur(r.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 0.8) * 2.2
    vig = 1 - 0.55 * np.clip(((XX - W / 2) / (W * 0.75)) ** 2 + ((YY - H / 2) / (H * 0.7)) ** 2, 0, 1)
    return (base + nz[..., None]) * vig[..., None]
BG = background()
CAUS = [cv2.resize(np.abs(np.random.default_rng(40 + i).normal(0, 1, (24, 14))).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) for i in range(4)]

rs = np.random.default_rng(11)
SNOW = [(rs.random() * W, rs.random() * H, 1 + rs.random() * 2.4, 0.2 + rs.random() * 0.6, rs.random() * 6) for _ in range(150)]
def marine_snow(buf, t):
    for x0, y0, r, b, ph in SNOW:
        x = (x0 + math.sin(t * 0.4 + ph) * 12 + t * 6 * (r - 2)) % W
        y = (y0 - t * 14 * r) % H
        cv2.circle(buf, (int(x * 4), int(y * 4)), int(r * 4), (b * 0.55, b * 0.75, b * 0.8), -1, cv2.LINE_AA, shift=2)

def warp(C, cam):
    s, cx, cy = cam
    M = np.float32([[s, 0, cx - 540 * s], [0, s, cy - 900 * s]])
    return cv2.warpAffine(C, M, (W, H), flags=cv2.INTER_LINEAR)
def cpt(p, cam):
    s, cx, cy = cam; return (cx + (p[0] - 540) * s, cy + (p[1] - 900) * s)

def callout(buf, p_screen, label, side, lt0, col, y_off=-120, x_len=180):
    """Ring on a contact + leader line + mono label (appears at lt0 >= 0)."""
    if lt0 < 0: return
    u = eout(lt0 / 0.35)
    x, y = p_screen
    r = 44 * (0.6 + 0.4 * u) + 8 * math.sin(lt0 * 6) * (lt0 > 0.35)
    m = np.zeros((H, W), np.uint8)
    circ(m, (x, y), r, 255, 3)
    if lt0 < 0.8:
        rr = 44 + lt0 * 220; circ(m, (x, y), rr, int(255 * (1 - lt0 / 0.8)), 3)
    ex = x + side * (40 + x_len * u); ey = y + y_off
    pline(m, [(x + side * r * 0.7, y - r * 0.7), (x + side * 40 + side * 20, ey), (ex, ey)], 3)
    buf += (m.astype(np.float32) / 255)[..., None] * col
    if u > 0.5:
        gtext(buf, label, 46, ex + side * 12, ey - 28, col, MONO, "l" if side > 0 else "r", 1.0, decode=(lt0 - 0.2) / 0.35)

# ---------------------------------------------------------------- narration + timing
voice, words, total = narrate(spec, lead=0.08)
for ln in spec["lines"]:
    ln["_ws"] = {words[i][0].strip(".,!?:").lower(): words[i][1] for i in range(ln["_w0"], ln["_w1"])}

def hud(buf, t, ln):
    gtext(buf, "SONAR SCAN  //  SPECIMEN 63", 34, 48, 52, TEAL * 1.6, MONO, "l")
    bd = (math.degrees(beam_angle(t)) + 450) % 360
    gtext(buf, f"BRG {bd:05.1f}", 34, W - 48, 52, TEAL * 1.6, MONO, "r")
    gtext(buf, f"T+{t:05.2f}", 34, W - 48, 96, TEAL * 1.2, MONO, "r")

# ---------------------------------------------------------------- scenes: each returns a screen-space light buffer
def shrimp_buf(lt, t, cam, heart=0.0, brain=0.0, gills=0.0, muscle=0.0, parts=None, body=1.0, organ_t=None):
    C = np.zeros((H, W, 3), np.float32)
    C += BODY_ALL[..., None] * (CYAN * 0.85 * body)
    if heart > 0:
        hb = HEART_FR[int(round(beat_at(t) * 5))]
        C += hb[..., None] * (CORAL * 1.3 * heart)
    if brain > 0: C += BRAIN[..., None] * (WHITE * 1.2 * brain)
    if gills > 0: C += GILLS[..., None] * (AMBER * 1.2 * gills)
    if muscle > 0:
        C += (MUSCLE * (ABD_ORDER < muscle * 1.15))[..., None] * (AMBER * 1.0)
    if parts: draw_particles(C, lt, parts)
    S = warp(C, cam)
    S *= persist(t)[0][..., None]
    return S

def title2(buf, l1, l2, c1, c2, lt, size=112, y=210, gap=14, dec=True, seed=0):
    d1 = lt / 0.45 if dec else 9; d2 = (lt - 0.12) / 0.45 if dec else 9
    w, h = gtext(buf, l1, size, W / 2, y, c1, decode=d1, seed=seed)
    if l2: gtext(buf, l2, size, W / 2, y + size + gap, c2, decode=d2, seed=seed + 7)

CAM_FULL = (1.0, 540, 1040)

def sc_hook(ln, lt, dur, t):
    cam = (1.0, 540, 1050)
    S = shrimp_buf(lt, t, cam, heart=1.0)
    title2(S, "A SHRIMP'S HEART", "IS IN ITS HEAD.", WHITE * 1.1, CORAL * 1.3, lt, 104, 205, dec=False)
    callout(S, cpt(HEART_C, cam), "HEART", 1, 1.2 + lt, CORAL * 1.2, -150, 160)
    return S

def sc_tease(ln, lt, dur, t):
    cam = (0.92, 540, 1060)
    S = shrimp_buf(lt, t, cam, heart=0.35, body=0.9)
    title2(S, "THAT'S NOT EVEN", "THE WEIRD PART.", WHITE * 1.1, CYAN * 1.3, lt, 104, 210, seed=3)
    for k, (p, d) in enumerate(((GILL_BOX[0] + 100, 940), (300, 866), (800, 990))):
        a0 = lt - 0.35 - k * 0.22
        if a0 < 0: continue
        x, y = cpt((p, d), cam); bl = 0.6 + 0.4 * math.sin(lt * 9 + k * 2)
        m = np.zeros((H, W), np.uint8); circ(m, (x, y), 38, 255, 3)
        S += (m.astype(np.float32) / 255)[..., None] * (AMBER * bl)
        gtext(S, "?", 54, x, y - 30, AMBER * 1.3 * bl)
    gtext(S, f"UNKNOWN CONTACTS: {min(3, max(0, int((lt - 0.2) / 0.22)))}", 44, W / 2, 1420, AMBER * 1.2, MONO)
    return S

# fuse: two contour blobs merge (smooth union) then morph into the carapace
CARA_SDF_H = cv2.resize(sdf(carapace_mask()), (W // 2, H // 2)) / 2
Yh, Xh = np.mgrid[0:H // 2, 0:W // 2].astype(np.float32)
def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1); return a * h + b * (1 - h) - k * h * (1 - h)
def sc_fuse(ln, lt, dur, t):
    u = ease((lt - 0.2) / 1.1); v = ease((lt - 1.6) / 0.9)
    sep = 230 * (1 - u)
    c1 = (330 - sep, 900); c2 = (520 + sep, 900)
    d1 = -(np.hypot(Xh * 2 - c1[0], (Yh * 2 - c1[1]) * 1.15) - 120)
    d2 = -(np.hypot(Xh * 2 - c2[0], (Yh * 2 - c2[1]) * 1.25) - 130)
    dd = -smin(-d1, -d2, 60 * u + 1)
    dd = dd * (1 - v) + CARA_SDF_H * 2 * v
    L = contour_lines(cv2.resize(dd, (W, H)), spacing=15, core_fade=110)
    cam = (1.0, 540, 1040)
    C = L[..., None] * (CYAN * 0.95)
    if v > 0:
        ghost = BODY_ALL * (MASK < 128) + BODY_ALL * 0.0
        C += (ghost * (XX > 600) + DET_F * (XX <= 600))[..., None] * (CYAN * 0.45 * v)
    S = warp(C, cam) * persist(t)[0][..., None]
    gtext(S, "HEAD + CHEST", 110, W / 2, 210, WHITE * 1.1, decode=lt / 0.45, seed=5)
    gtext(S, "= ONE PIECE", 110, W / 2, 336, CYAN * 1.3, decode=(lt - 0.6) / 0.45, seed=9)
    if u < 0.6:
        a = 1 - u / 0.6
        gtext(S, "HEAD", 54, cpt(c1, cam)[0], 1150, WHITE * a, MONO)
        gtext(S, "CHEST", 54, cpt(c2, cam)[0], 1150, WHITE * a, MONO)
    if v > 0:
        gtext(S, "CEPHALOTHORAX", 58, W / 2, 1190, AMBER * 1.3 * v, MONO, decode=(lt - 1.6) / 0.5, seed=2)
        gtext(S, "one shell covers it all", 40, W / 2, 1270, TEAL * 2.0 * v, MONO)
    return S

def sc_organs(ln, lt, dur, t):
    cam = (1.5, 700, 1060)
    ws = ln["_ws"]; s0 = ln["_s"]
    th = ws.get("heart", s0 + 0.9) - s0; tg = ws.get("gills", s0 + 1.5) - s0; tb = ws.get("brain", s0 + 2.1) - s0
    S = shrimp_buf(lt, t, cam, heart=cl((lt - th + 0.1) / 0.2) * 1.0 + 0.25,
                   gills=cl((lt - tg + 0.1) / 0.2), brain=cl((lt - tb + 0.1) / 0.2))
    gtext(S, "PACKED INSIDE", 112, W / 2, 210, WHITE * 1.1, decode=lt / 0.45, seed=13)
    callout(S, cpt(HEART_C, cam), "HEART", 1, lt - th + 0.05, CORAL * 1.2, -160, 120)
    callout(S, cpt((460, 960), cam), "GILLS", 1, lt - tg + 0.05, AMBER * 1.2, 190, 140)
    callout(S, cpt(BRAIN_C, cam), "BRAIN", -1, lt - tb + 0.05, WHITE * 1.2, -170, 60)
    return S

def sc_tail(ln, lt, dur, t):
    cam = (1.05, 470, 1010)
    mu = ease((lt - 0.4) / 1.2)
    S = shrimp_buf(lt, t, cam, heart=0.3, muscle=mu)
    gtext(S, "THE TAIL?", 112, W / 2, 210, WHITE * 1.1, decode=lt / 0.4, seed=17)
    gtext(S, "ALMOST ALL MUSCLE", 96, W / 2, 340, AMBER * 1.3, decode=(lt - 0.8) / 0.45, seed=19)
    # muscle meter
    x0, x1, y = 200, 880, 1400
    m = np.zeros((H, W), np.uint8); cv2.rectangle(m, (x0, y), (x1, y + 26), 255, 2)
    S += (m.astype(np.float32) / 255)[..., None] * TEAL * 2
    cv2.rectangle(S, (x0 + 5, y + 5), (int(x0 + 5 + (x1 - x0 - 10) * mu * 0.92), y + 21), tuple(float(c) for c in AMBER * 1.2), -1)
    gtext(S, "MUSCLE", 36, x0, y - 48, AMBER * 1.1, MONO, "l")
    return S

def sc_flow(ln, lt, dur, t):
    cam = (1.2, 560, 1050)
    S = shrimp_buf(lt, t, cam, heart=1.0, parts="flow", body=0.8)
    gtext(S, "NO VEINS.", 118, W / 2, 210, WHITE * 1.1, decode=lt / 0.4, seed=23)
    gtext(S, "IT JUST FLOODS.", 104, W / 2, 344, CYAN * 1.3, decode=(lt - 0.9) / 0.45, seed=29)
    gtext(S, "OPEN CIRCULATION", 42, W / 2, 1420, TEAL * 2.2, MONO)
    return S

def sc_blue(ln, lt, dur, t):
    cam = (1.2, 560, 1050)
    S = shrimp_buf(lt + 3.0, t, cam, heart=1.0, gills=1.0, parts="blue", body=0.75)
    pulse = 1 + 0.08 * math.sin(lt * 5)
    gtext(S, "BLUE BLOOD.", 132, W / 2, 200, BLUE * 2.0 * pulse, decode=lt / 0.35, seed=31)
    # Cu element tile
    u = eout((lt - 0.9) / 0.4)
    if u > 0:
        x, y, s = W / 2, 1360, 1.0
        m = np.zeros((H, W), np.uint8)
        cv2.rectangle(m, (int(x - 230), int(y)), (int(x + 230), int(y + 150)), 255, 3)
        S += (m.astype(np.float32) / 255)[..., None] * BLUE * 2 * u
        gtext(S, "29", 34, x - 210, y + 14, WHITE * u, MONO, "l")
        gtext(S, "Cu", 96, x - 120, y + 28, BLUE * 2.2 * u, HEAD)
        gtext(S, "COPPER", 40, x + 10, y + 34, WHITE * u, MONO, "l")
        gtext(S, "HEMOCYANIN", 32, x + 10, y + 88, TEAL * 2.2 * u, MONO, "l")
    gtext(S, "O2 + Cu  =  BLUE", 44, W / 2, 380, WHITE * cl((lt - 0.5) / 0.3), MONO)
    return S

def sc_end(ln, lt, dur, t):
    S = np.zeros((H, W, 3), np.float32)
    ca = ln["scene"].get("click_at", 0.45)
    k = eout((lt - ca) / 0.35)
    gtext(S, "SOUNDS FAKE?", 116, W / 2, 420, WHITE * 1.1, decode=lt / 0.25, seed=37)
    gtext(S, "IT'S TRUE.", 136, W / 2, 560, CYAN * 1.4 * (0.3 + 0.7 * k), decode=(lt - ca) / 0.25, seed=41)
    # slider
    x0, x1, y = 200, 880, 900
    m = np.zeros((H, W), np.uint8)
    cv2.rectangle(m, (x0, y - 70), (x1, y + 70), 255, 3, cv2.LINE_AA)
    S += (m.astype(np.float32) / 255)[..., None] * CYAN * 1.2
    fill = np.zeros((H, W), np.float32)
    kx = x0 + 75 + (x1 - x0 - 150) * k
    cv2.rectangle(fill, (x0 + 8, y - 62), (int(kx), y + 62), 1.0, -1)
    S += fill[..., None] * CYAN * 0.35
    gtext(S, "FAKE", 70, x0 + 230, y - 36, WHITE * (1 - k) + CORAL * 0, HEAD)
    gtext(S, "TRUE", 70, x1 - 230, y - 36, (TEAL * 0.8) * (1 - k) + WHITE * 1.2 * k, HEAD)
    km = np.zeros((H, W), np.uint8); circ(km, (kx, y), 46); S += (km.astype(np.float32) / 255)[..., None] * CYAN * 1.4
    if lt > ca:
        for j in range(3):
            q = (lt - ca - j * 0.3)
            if 0 < q < 1.2:
                rm = np.zeros((H, W), np.uint8); circ(rm, (kx, y), 46 + q * 240, int(255 * (1 - q / 1.2)), 3)
                S += (rm.astype(np.float32) / 255)[..., None] * CYAN
    gtext(S, "FOLLOW FOR MORE", 64, W / 2, 1130, WHITE * cl((lt - 0.9) / 0.3), SEMI)
    S *= persist(t)[0][..., None] * 0.35 + 0.75
    return S

SCENES = dict(hook=sc_hook, tease=sc_tease, fuse=sc_fuse, organs=sc_organs, tail=sc_tail, flow=sc_flow, blue=sc_blue, end=sc_end)

# ---------------------------------------------------------------- music
music = np.zeros(int(SR * total) + SR, np.float32)
tt = np.arange(len(music)) / SR
def nt(semi): return 293.66 * 2 ** (semi / 12)   # D4
drone = (np.sin(2 * np.pi * 36.71 * tt) * 0.5 + np.sin(2 * np.pi * 73.42 * tt + np.sin(tt * 0.5)) * 0.25)
music += (drone * 0.22).astype(np.float32)
CH = [[0, 3, 7], [-2, 2, 5], [-4, 0, 3], [-5, -2, 2]]
for b in range(int(total / 3.2) + 1):
    t0 = b * 3.2; n = int(3.4 * SR); x = np.arange(n) / SR
    env = np.sin(np.pi * np.clip(x / 3.4, 0, 1)) ** 2
    pad = sum(np.sin(2 * np.pi * nt(s - 12) * x * (1 + dt)) for s in CH[b % 4] for dt in (-0.003, 0.003))
    place(music, t0, (pad * env * 0.05).astype(np.float32))
    for i, s in enumerate((CH[b % 4] + [12])[: 4]):
        if (b + i) % 3 == 2: continue
        place(music, t0 + 0.2 + i * 0.4, tone(nt(s + 12), 1.2, 3.0, (1, 2.76, 5.4), 0.6).astype(np.float32), 0.05)
def ping(at, gain=0.16, f=1180):
    x = np.arange(int(1.6 * SR)) / SR
    s = np.sin(2 * np.pi * f * x) * np.exp(-x * 4.5)
    for d, g in ((0.23, 0.35), (0.47, 0.15)):
        k = int(d * SR); s[k:] += s[: len(s) - k] * g
    place(music, at, s.astype(np.float32), gain)
def thump(at, gain=0.2):
    x = np.arange(int(0.3 * SR)) / SR
    place(music, at, (np.sin(2 * np.pi * (48 + 25 * np.exp(-x * 25)) * x) * np.exp(-x * 14)).astype(np.float32), gain)
k = 0
while k * REV < total:
    ping(k * REV + REV * 0.25, 0.06, 1180); k += 1
hook_hit(music, 0.38)
for i, ln in enumerate(spec["lines"]):
    s0 = ln["_s"]
    if i > 0: whoosh(music, s0 - 0.05, 0.08, 0.4); ping(s0 - 0.12, 0.17, 1320)
    if ln["scene"]["type"] in ("hook", "organs", "flow", "blue"):
        x = s0
        while x < ln["_se"]:
            ph0 = math.floor(x * 1.25) / 1.25
            for off in (0.04, 0.224):
                a = ph0 + off
                if s0 <= a < ln["_se"]: thump(a, 0.14)
            x = ph0 + 0.8
    if ln["scene"]["type"] in ("flow", "blue"):
        rb = np.random.default_rng(i)
        for _ in range(8):
            a = s0 + rb.random() * (ln["_se"] - s0); f = 500 + rb.random() * 700; x = np.arange(int(0.08 * SR)) / SR
            place(music, a, (np.sin(2 * np.pi * f * x * (1 + x * 8)) * np.exp(-x * 40)).astype(np.float32), 0.04)
    if ln["scene"]["type"] == "end":
        c = s0 + ln["scene"].get("click_at", 0.45)
        place(music, c, tone(1600, 0.05, 90, (1,)), 0.2)
        for j, s in enumerate((12, 15, 19, 24)): place(music, c + 0.1 + j * 0.08, tone(nt(s), 1.0, 3, (1, 2.76)), 0.08)
        ping(c, 0.2, 1480)
music = music[: len(voice)]
write_audio(voice, music, work + "_audio.wav", music_gain=0.6, duck=0.45)

# ---------------------------------------------------------------- compose
groups = caption_groups(words, 3)
CAP_Y = 1575
def caption(img, t):
    gi, g = group_at(groups, words, t)
    if g is None: return img
    ws = [words[i][0] for i in g]; size = 72
    while sum(tmask(w, SEMI, size).shape[1] for w in ws) + 28 * (len(ws) - 1) > W - 220 and size > 46: size -= 4
    wl = [tmask(w, SEMI, size).shape[1] for w in ws]
    tw = sum(wl) + 28 * (len(ws) - 1); x = (W - tw) / 2
    y0, y1 = CAP_Y - 24, CAP_Y + 112
    xa, xb = int(x - 44), int(x + tw + 44)
    img[y0:y1, xa:xb] *= 0.18
    img[y0:y0 + 3, xa:xb] = img[y0:y0 + 3, xa:xb] * 0.2 + np.array((70, 235, 255)) * 0.8
    img[y1 - 3:y1, xa:xb] = img[y1 - 3:y1, xa:xb] * 0.2 + np.array((70, 235, 255)) * 0.8
    for i, w, ww in zip(g, ws, wl):
        on = words[i][1] <= t < words[i][2]
        m = tmask(w, SEMI, size)
        yy = CAP_Y + (88 - m.shape[0]) / 2 + (8 if m.shape[0] < 50 else 0)
        if on:
            img[CAP_Y - 8: CAP_Y + 96, int(x - 12): int(x + ww + 12)] = np.array((70, 235, 255), np.float32)
            add(img, m, x, yy, -np.array((70, 235, 255), np.float32) + 4)
        else:
            add(img, m, x, yy, np.array((245, 252, 255), np.float32) - img[int(CAP_Y + 40), int(x)] * 0)
        x += ww + 28
    return img

def bloom(L):
    q = cv2.resize(L, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    b1 = cv2.GaussianBlur(q, (0, 0), 3); b2 = cv2.GaussianBlur(q, (0, 0), 12)
    return L + cv2.resize(b1 * 0.9 + b2 * 0.8, (W, H), interpolation=cv2.INTER_LINEAR)

def scene_light(ln, t):
    lt = max(0.0, t - ln["_s"]); dur = ln["_se"] - ln["_s"]
    return SCENES[ln["scene"]["type"]](ln, lt, dur, t)

TR = 0.45
def light_at(t):
    lines = spec["lines"]; ln = active_line(spec, t) or lines[0]; i = lines.index(ln)
    S = scene_light(ln, t)
    ph = (t - (ln["_s"] - 0.12)) / TR if i > 0 else 9
    if ph < 1.0:
        O = scene_light(lines[i - 1], t)
        R = eout(ph) * 1500
        inside = (RAD < R).astype(np.float32)
        ring = np.exp(-((RAD - R) / 10) ** 2) * (1 - ph) * 1.4
        S = S * inside[..., None] + O * (1 - inside[..., None]) + ring[..., None] * CYAN
    return S

def frame(t, fi):
    L = light_at(t)
    # scope grid + beam wedge
    pr, dd = persist(t)
    g = GRID * (0.35 + 0.65 * pr / 1.32)
    wedge = np.exp(-dd / 0.25) * 0.10 * (RAD < 900)
    L = L + (g * 0.35 + wedge)[..., None] * TEAL * 1.2
    marine_snow(L, t)
    hud(L, t, None)
    if t > total - 0.3:
        a = ease((t - (total - 0.3)) / 0.3)
        L = L * (1 - a) + scene_light(spec["lines"][0], spec["lines"][0]["_s"] + 0.0001) * a
    L = bloom(L)
    caus = (CAUS[int(t * 2) % 4] * (1 - (t * 2) % 1) + CAUS[(int(t * 2) + 1) % 4] * ((t * 2) % 1))
    img = BG * (0.85 + 0.25 * caus[..., None]) + L * 255
    img = caption(img, t)
    y = H - 34; pw = int((W - 100) * t / total)
    cv2.line(img, (50, y), (W - 50, y), (14, 50, 60), 8, cv2.LINE_AA)
    if pw > 1:
        cv2.line(img, (50, y), (50 + pw, y), (70, 235, 255), 8, cv2.LINE_AA)
        cv2.circle(img, (50 + pw, y), 10, (225, 250, 255), -1, cv2.LINE_AA)
    return np.clip(img, 0, 255).astype(np.uint8).tobytes()

if __name__ == "__main__":
    if len(sys.argv) > 3:
        for tt_ in sys.argv[3].split(","): Image.frombytes("RGB", (W, H), frame(float(tt_), int(float(tt_) * FPS))).save(f"{work}_f{tt_}.png")
        print(f"total {total:.1f}s; starts " + ", ".join(f"{ln['scene']['type']}@{ln['_s']:.1f}" for ln in spec["lines"]))
    else:
        render(total, frame, work + "_audio.wav", out_path, crf=24); print(f"done {total:.1f}s")
