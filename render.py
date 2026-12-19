"""Pixel-art renderer (the same art as the web page) and the 9:16 video panel.

The logical frame is 320 x 150 px: the 320 px track, ground line at y = 124.
"""
import json, os, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import game as g

HERE = os.path.dirname(os.path.abspath(__file__))
ART = json.load(open(os.path.join(HERE, "art", "sprites.json")))
PAL = {k: tuple(v) for k, v in ART["pal"].items()}
VW, VH, GROUND = 320, 150, 124
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def font(path, size):
    """DejaVu if installed (Linux, Colab), else Pillow's built-in font."""
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default(size)


def sprite(name):
    rows = ART["sprites"][name]
    h, w = len(rows), len(rows[0])
    a = np.zeros((h, w, 4), np.uint8)
    for y, r in enumerate(rows):
        for x, ch in enumerate(r):
            if ch != ".":
                a[y, x, :3] = PAL[ch]; a[y, x, 3] = 255
    return a


SPR = {k: sprite(k) for k in ART["sprites"]}


def cactus(n, big):
    """n cacti side by side: trunk + two arms, procedurally (same code in the page)."""
    cw, ch = (12, 25) if big else (8, 17)
    a = np.zeros((ch, cw * n, 4), np.uint8)
    def px(x, y, col):
        if 0 <= x < a.shape[1] and 0 <= y < ch:
            a[y, x, :3] = PAL[col]; a[y, x, 3] = 255
    for i in range(n):
        x0 = i * cw
        tw = 4 if big else 2            # trunk half-width
        cx = x0 + cw // 2
        for y in range(1, ch):
            for x in range(cx - tw // 2 - 1, cx + tw // 2 + 1):
                px(x, y, "G")
            px(cx - tw // 2 - 1, y, "N"); px(cx + tw // 2, y, "N"); px(cx - tw // 2, y, "H")
        for x in range(cx - tw // 2, cx + tw // 2):
            px(x, 0, "G")
        # arms
        ay = ch // 3 if big else ch // 3
        ah = ch // 3
        lx = x0 + (1 if big else 0); rx = x0 + cw - (2 if big else 1)
        for y in range(ay, ay + ah):
            px(lx, y, "G"); px(rx, y, "G")
        for x in range(lx, cx - tw // 2):
            px(x, ay + ah - 1, "G")
        for x in range(cx + tw // 2, rx + 1):
            px(x, ay + ah - 2, "G")
    # outline: any transparent pixel next to a body pixel becomes K
    body = a[:, :, 3] > 0
    out = np.zeros_like(body)
    out[1:, :] |= body[:-1, :]; out[:-1, :] |= body[1:, :]; out[:, 1:] |= body[:, :-1]; out[:, :-1] |= body[:, 1:]
    edge = out & ~body
    a[edge, :3] = PAL["K"]; a[edge, 3] = 255
    return a


def make_sky():
    img = np.zeros((VH, VW, 3), np.float64)
    top, bot = np.array([22, 16, 46]), np.array([120, 52, 78])
    for y in range(GROUND):
        f = (y / GROUND) ** 1.4
        img[y, :] = top * (1 - f) + bot * f
    rng = np.random.default_rng(3)
    for _ in range(50):
        x, y = rng.integers(0, VW), rng.integers(0, 70)
        b = 0.3 + 0.7 * rng.random()
        img[y, x] = img[y, x] * (1 - b) + 255 * b
    # big low sun
    yy, xx = np.mgrid[0:VH, 0:VW]
    m = (xx - 240) ** 2 + (yy - 92) ** 2 <= 26 ** 2
    img[m & (yy < GROUND)] = [255, 150, 60]
    for k, yb in enumerate(range(82, GROUND, 6)):     # sun stripes
        img[(yy == yb) & m] = [120 + 0 * k, 52, 78]
    return img.astype(np.uint8)


def make_mesas(width=640, base=GROUND, col=(70, 34, 66), seed=5, hmin=10, hmax=34):
    rng = np.random.default_rng(seed)
    a = np.zeros((VH, width, 4), np.uint8)
    x = 0
    while x < width:
        w = int(rng.integers(30, 90)); h = int(rng.integers(hmin, hmax))
        for xi in range(x, min(width, x + w)):
            slope = min(xi - x, x + w - 1 - xi, 4)
            top = base - h + (4 - slope)
            a[top:base, xi, :3] = col; a[top:base, xi, 3] = 255
        x += w + int(rng.integers(10, 60))
    return a


SKY = make_sky()
FAR = make_mesas(col=(60, 30, 62), seed=5, hmin=10, hmax=30)
NEAR = make_mesas(col=(84, 40, 64), seed=9, hmin=6, hmax=16)


def blit(img, spr, x, y):
    h, w = spr.shape[:2]
    x0, y0 = max(0, x), max(0, y); x1, y1 = min(img.shape[1], x + w), min(img.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    s = spr[y0 - y:y1 - y, x0 - x:x1 - x]
    m = s[:, :, 3] > 0
    img[y0:y1, x0:x1][m] = s[:, :, :3][m]


def draw_ground(img, dist):
    off = (dist // g.FP) % 32
    img[GROUND:GROUND + 2, :] = (255, 176, 80)
    img[GROUND + 2:, :] = (150, 74, 46)
    rng = np.random.default_rng(1)
    pebbles = [(int(rng.integers(0, 32 * 12)), int(rng.integers(GROUND + 4, VH - 2)), int(rng.integers(1, 3))) for _ in range(60)]
    for px, py, w in pebbles:
        x = (px - (dist // g.FP)) % (32 * 12) - 16
        if 0 <= x < VW - w:
            img[py, x:x + w] = (196, 108, 60)


def draw_logical(state, obstacles, t_anim=0, dead=False):
    """state: dict with y (units), air, duck, dist; obstacles: list of (x, w, h, e, k) in units."""
    img = SKY.copy()
    d = state["dist"] // g.FP
    for layer, par in ((FAR, 8), (NEAR, 3)):
        off = (d // par) % layer.shape[1]
        strip = np.concatenate([layer, layer], axis=1)[:, off:off + VW]
        m = strip[:, :, 3] > 0
        img[m] = strip[:, :, :3][m]
    draw_ground(img, state["dist"])
    for (x, w, h, e, k) in obstacles:
        sx = x // g.FP if x >= 0 else -((-x + g.FP - 1) // g.FP)
        if k == g.K_FLY:
            spr = SPR["fly_up"] if (t_anim // 10) % 2 == 0 else SPR["fly_down"]
            blit(img, spr, sx, GROUND - e // g.FP - 12)
        else:
            big = k == g.K_LARGE
            n = w // ((12 if big else 8) * g.FP)
            c = CACTI[(n, big)]
            blit(img, c, sx, GROUND - c.shape[0])
    y = state["y"] // g.FP
    if dead:
        spr = SPR["dead"] if not (state["duck"] and not state["air"]) else SPR["dead"]
        blit(img, spr, g.DINO_X - 1, GROUND - y - 22)
    elif state["duck"] and not state["air"]:
        spr = SPR["duck_a"] if (t_anim // 6) % 2 == 0 else SPR["duck_b"]
        blit(img, spr, g.DINO_X, GROUND - 13)
    elif state["air"]:
        blit(img, SPR["jump"], g.DINO_X - 1, GROUND - y - 22)
    else:
        spr = SPR["run_a"] if (t_anim // 6) % 2 == 0 else SPR["run_b"]
        blit(img, spr, g.DINO_X - 1, GROUND - 22)
    return img


CACTI = {(n, big): cactus(n, big) for n in (1, 2, 3) for big in (False, True)}


def trace(d, seed, max_frames=g.T_WIN):
    """Play a net (dict from a json file) and record everything the renderer and panel need."""
    inputs = [g.INPUT_NAMES.index(n) for n in d["inputs"]]
    th = np.array(d["theta"], float); sizes = np.array(d["sizes"], np.int64)
    m = max(d["sizes"]); ba = np.zeros(m); bb = np.zeros(m)
    G = g.Game(seed)
    fr = []
    while True:
        x = G.obs()
        xi = x[inputs]
        a = int(g.net_act(th, sizes, xi, ba, bb))
        outs = ba[:2].copy()
        st = {"t": G.t, "y": int(G.S[g.S_Y]), "air": int(G.S[g.S_AIR]), "duck": int(G.S[g.S_DUCK]),
              "dist": int(G.S[g.S_DIST]), "speed": int(G.S[g.S_SPEED]), "obs": [o[:5] for o in G.obstacles()],
              "x": x, "a": a, "out": outs, "dead": G.dead}
        fr.append(st)
        if G.dead or G.t >= max_frames:
            break
        G.step(a)
    return fr


def encode(frames_iter, out_path, fps=60, w=1080, h=1920):
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                          "-preset", "medium", "-movflags", "+faststart", out_path], stdin=subprocess.PIPE)
    n = 0
    for f in frames_iter:
        p.stdin.write(np.ascontiguousarray(f).tobytes()); n += 1
    p.stdin.close(); p.wait()
    return n


if __name__ == "__main__":
    # art preview: a few frames of the hand rule
    G = g.Game(4)
    imgs = []
    while G.t < 9000 and not G.dead:
        a = int(g.rule_act(G.S, G.O, 8.0, 8.0, 0.0))
        G.step(a)
        if G.t in (300, 8000, 8010, 8020, 8600):
            st = {"y": int(G.S[g.S_Y]), "air": int(G.S[g.S_AIR]), "duck": int(G.S[g.S_DUCK]), "dist": int(G.S[g.S_DIST])}
            imgs.append(draw_logical(st, [o[:5] for o in G.obstacles()], G.t))
    sheet = np.concatenate(imgs, axis=0)
    Image.fromarray(sheet).resize((VW * 3, sheet.shape[0] * 3), Image.NEAREST).save("/tmp/dino_art.png")
    print("ok")
