"""Exact jump windows: for an obstacle of each kind at a fixed speed, which take-off distances dx
(px from the dino's front to the obstacle, measured on the frame the jump is chosen) clear it?
Writes results/windows.json.  Uses the real game code (move_dino, hits)."""
import json
import numpy as np
import game as g

def clears(d_units, w, h, e, speed):
    O = np.zeros((g.MAXOB, 6), np.int64)
    O[0] = [(g.DINO_X + g.STAND_W) * g.FP + d_units, w, h, e, 0, 0]
    y, vy, air = 0, 0, 0
    a = 1
    for f in range(400):
        y, vy, air, duck, fall = g.move_dino(y, vy, air, a); a = 0
        O[0, 0] -= speed
        if g.hits(y, air, duck, O, 1):
            return False
        if O[0, 0] + w < g.DINO_X * g.FP:
            return True
    return True

kinds = {"small x1": (8, 17, 0), "small x3": (24, 17, 0), "large x1": (12, 25, 0), "large x3": (36, 25, 0),
         "flyer low": (20, 12, 2), "flyer mid": (20, 12, 15), "flyer high": (20, 12, 24)}
out = {}
for name, (w, h, e) in kinds.items():
    out[name] = {}
    for sp in range(g.SPEED0, g.SPEED_MAX + 1, 8):
        ok = [d for d in range(0, 400 * g.FP, 4) if clears(d, w * g.FP, h * g.FP, e * g.FP, sp)]
        out[name][sp / g.FP] = [min(ok) / g.FP, max(ok) / g.FP] if ok else None
json.dump(out, open("results/windows.json", "w"), indent=1)
for name in out:
    print(name, {k: v for k, v in list(out[name].items())[::2]})
# the two rules' trigger distances
for sp in (3.0, 4.0, 5.0, 6.5):
    print(sp, "AI (int6) triggers at dx <", round(14.5161 * sp - 12.9032, 1), "| rule2 <", 20.5 * sp - 35, "| rule1 <", 11 * sp)
