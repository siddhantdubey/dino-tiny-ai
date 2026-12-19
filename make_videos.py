"""1080x1920 clips: play-smallest-9x16.mp4 (the smallest winner beating a level) and
fail-9x16.mp4 (the next size down crashing).

  python make_videos.py play smallest.json SEED
  python make_videos.py fail NEXT_SMALLER.json SEED
"""
import json, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import game as g
import render as R

W, H = 1080, 1920
SC = 3
GX, GY = (W - R.VW * SC) // 2, 700
BG = (22, 15, 42)
SUN = (255, 140, 50)
INK = (255, 217, 168)
DIM = (190, 172, 200)


def font(sz, bold=True):
    return R.font(R.FONT if bold else R.FONT_R, sz)


F_TITLE, F_BIG, F_MID, F_SMALL, F_EQ = font(64), font(96), font(40), font(32, False), font(34)


def clock(t):
    s = t // g.FPS
    return f"{s // 60}:{s % 60:02d}"


def terms(d):
    """[(weight, input name)] for the jump output of a linear net, nonzero only; and its bias."""
    th = np.array(d["theta"]); n = d["sizes"][0]
    W_ = th[:n * 2].reshape(n, 2); b = th[n * 2:]
    return [(W_[i, 0], d["inputs"][i]) for i in range(n) if W_[i, 0] != 0], b[0], [(W_[i, 1], d["inputs"][i]) for i in range(n) if W_[i, 1] != 0], b[1]


class Panel:
    def __init__(self, d, title, sub, footer=()):
        self.d = d; self.title = title; self.sub = sub; self.footer = footer
        self.jt, self.jb, self.dt, self.db = terms(d)
        dec = d.get("decimals", 2)
        self.fmt = (lambda v: f"{int(v):+d}") if d.get("integer") else (lambda v: f"{v:+.{dec}f}")

    def frame(self, st, note=None, note_col=SUN, flash=0.0):
        img = Image.new("RGB", (W, H), BG)
        dr = ImageDraw.Draw(img)
        dr.text((W // 2, 130), self.title, font=F_TITLE, fill=INK, anchor="mm")
        dr.text((W // 2, 210), self.sub, font=F_SMALL, fill=DIM, anchor="mm")
        t = st["t"]
        top = t >= g.T_MAX_SPEED
        dr.text((GX, 400), "AT TOP SPEED" if top else "TIME", font=F_MID, fill=DIM)
        dr.text((GX, 450), (clock(t - g.T_MAX_SPEED) + " / 10:00") if top else clock(t), font=F_BIG, fill=(255, 255, 255))
        dr.text((GX + R.VW * SC, 410), f"speed {st['speed'] / g.FP:.2f} px/frame", font=F_SMALL, fill=DIM, anchor="ra")
        # progress bar to 12:00
        dr.rectangle([GX, 590, GX + R.VW * SC, 610], fill=(50, 34, 74))
        dr.rectangle([GX, 590, GX + int(R.VW * SC * min(1, t / g.T_WIN)), 610], fill=SUN)
        logical = R.draw_logical(st, st["obs"], t, dead=st["dead"])
        if flash:
            logical = (logical * (1 - flash) + 255 * flash).astype(np.uint8)
        big = Image.fromarray(logical).resize((R.VW * SC, R.VH * SC), Image.NEAREST)
        img.paste(big, (GX, GY))
        dr.rectangle([GX - 6, GY - 6, GX + R.VW * SC + 5, GY + R.VH * SC + 5], outline=(58, 39, 82), width=6)
        # the rule, live
        y = GY + R.VH * SC + 70
        dr.text((GX, y), "jump if", font=F_MID, fill=SUN); y += 90
        xs = dict(zip(g.INPUT_NAMES, st["x"]))
        total = self.jb
        for w, name in self.jt:
            v = xs[name]; total += w * v
            dr.text((GX + 30, y), f"{self.fmt(w)} × {name:<5}", font=F_EQ, fill=(255, 255, 255))
            dr.text((GX + 560, y), f"{name} = {v:+.2f}", font=F_EQ, fill=DIM); y += 52
        if self.jb != 0:
            dr.text((GX + 30, y), f"{self.fmt(self.jb)}", font=F_EQ, fill=(255, 255, 255)); y += 52
        dr.text((GX + 30, y), f"> 0      now {total:+.2f}", font=F_EQ, fill=INK); y += 70
        jump = st["a"] == 1 and not st["dead"]
        if self.dt or self.db:
            dr.text((GX, y), "duck if second output > 0", font=F_SMALL, fill=DIM); y += 50
        else:
            dr.text((GX, y), "(it never ducks)", font=F_SMALL, fill=DIM); y += 50
        bx = GX + R.VW * SC - 220
        dr.rectangle([bx, GY + R.VH * SC + 70, bx + 220, GY + R.VH * SC + 140], fill=SUN if jump else (40, 28, 60))
        dr.text((bx + 110, GY + R.VH * SC + 105), "JUMP", font=F_MID, fill=BG if jump else (110, 90, 130), anchor="mm")
        fy = 1640
        for line in self.footer:
            dr.text((W // 2, fy), line, font=F_SMALL, fill=DIM, anchor="mm"); fy += 48
        if note:
            w = dr.textlength(note, font=F_MID)
            dr.rectangle([W / 2 - w / 2 - 30, GY + 150, W / 2 + w / 2 + 30, GY + 250], fill=BG, outline=note_col, width=4)
            dr.text((W / 2, GY + 200), note, font=F_MID, fill=note_col, anchor="mm")
        return np.asarray(img)


def count(d):
    return int((np.array(d["theta"]) != 0).sum())


def play(path, seed):
    d = json.load(open(path))
    tr = R.trace(d, seed)
    assert not tr[-1]["dead"] and tr[-1]["t"] == g.T_WIN, "it died on this seed"
    n = count(d)
    P = Panel(d, f"This AI is {n} numbers", f"inputs: {', '.join(nm for _, nm in terms(d)[0])} · level {seed}",
              footer=["Beat the game = reach top speed (2:00),", "then 10 more minutes without a crash.",
                      "Tested on 30,100 unseen levels: 0 crashes."])
    T = g.T_WIN
    A = list(range(0, 360))                      # 6 s real time
    B = np.linspace(360, T - 300, 900).astype(int).tolist()   # 15 s fast-forward
    Cc = list(range(T - 300, T + 1))             # last 5 s real time
    ff = round((T - 660) / 900)
    seq = [(t, None) for t in A] + [(t, f"fast-forward ×{ff}") for t in B] + [(t, None) for t in Cc]
    seq += [(T, "10:00 at top speed. Beat it.")] * 150
    nf = R.encode((P.frame(tr[t], note=nt) for t, nt in seq), "play-smallest-9x16.mp4")
    print("play frames", nf)


def fail(path, seed):
    d = json.load(open(path))
    tr = R.trace(d, seed)
    assert tr[-1]["dead"], "it survived this seed"
    td = tr[-1]["t"]
    n = count(d)
    P = Panel(d, f"{n} numbers is not enough", f"inputs: {', '.join(nm for _, nm in terms(d)[0])} · level {seed}",
              footer=["Same rule without the third number (the −4).", "It crashes on 29% of levels:",
                      "triple cacti at the start, or jumping into high flyers."])
    pre = list(range(max(0, td - 480), td + 1))
    frames = [P.frame(tr[t]) for t in pre]
    frames += [P.frame(tr[td], flash=0.7)] * 3
    for t in range(max(0, td - 60), td + 1):         # quarter-speed replay of the last second
        frames += [P.frame(tr[t], note="replay ×¼")] * 4
    frames += [P.frame(tr[td], note=f"Crashed at {clock(td)}", note_col=(255, 100, 100))] * 150
    nf = R.encode(iter(frames), "fail-9x16.mp4")
    print("fail frames", nf, "death at", td)


if __name__ == "__main__":
    {"play": play, "fail": fail}[sys.argv[1]](sys.argv[2], int(sys.argv[3]))
