"""Hand-written rules. Constants are tuned on train seeds 0..999 (full 12-minute runs).

  rule1  (the brief's rule, 1 constant):  jump if dx < k * speed
  rule2  (the brief's rule + offset, 2):  jump if dx < k * speed - c
  rule3  (elevation-aware, 1 constant):   ignore high flyers, duck under mid flyers,
                                          jump anything else when dx < k * speed
dx in px from the dino's front to the obstacle, speed in px/frame.

  python handrules.py tune      -> results/handrules_tune.json
"""
import json, sys
import numpy as np
import game as g

TRAIN = np.arange(1000, dtype=np.int64)


def run(rule, p, seeds):
    if rule == "rule1":
        return g.eval_rule(seeds, g.T_WIN, 0, p["k"], 0.0, 0.0)
    if rule == "rule2":
        return g.eval_rule(seeds, g.T_WIN, 0, p["k"], 0.0, -p["c"])
    if rule == "rule3":
        return g.eval_rule(seeds, g.T_WIN, 1, p["k"], p["k"], 0.0)
    raise ValueError(rule)


def perfect(fr):
    return int((fr == g.T_WIN).sum())


def tune():
    out = {}
    # rule1: 1-D grid
    grid = [{"k": round(k, 2)} for k in np.arange(6, 20.001, 0.1)]
    res = [(perfect(fr := run("rule1", p, TRAIN)), float(fr.mean()), p) for p in grid]
    out["rule1"] = pick(res, grid, lambda p: [q for q in grid if abs(q["k"] - p["k"]) <= 0.21])
    # rule2: 2-D grid
    grid = [{"k": round(k, 2), "c": round(c, 1)} for k in np.arange(12, 24.001, 0.5) for c in np.arange(0, 60.01, 2.5)]
    res = [(perfect(fr := run("rule2", p, TRAIN)), float(fr.mean()), p) for p in grid]
    out["rule2"] = pick(res, grid, lambda p: [q for q in grid if abs(q["k"] - p["k"]) <= 0.51 and abs(q["c"] - p["c"]) <= 2.6])
    # rule3
    grid = [{"k": round(k, 2)} for k in np.arange(4, 14.001, 0.25)]
    res = [(perfect(fr := run("rule3", p, TRAIN)), float(fr.mean()), p) for p in grid]
    out["rule3"] = pick(res, grid, lambda p: [q for q in grid if abs(q["k"] - p["k"]) <= 0.26])
    json.dump(out, open("results/handrules_tune.json", "w"), indent=1)
    for r, v in out.items():
        print(r, v["best"], v["train_perfect"], "/ 1000; band:", v["n_perfect_settings"], "settings perfect")


def pick(res, grid, nbrs):
    """Most perfect runs; ties broken by how many neighbouring settings are also perfect (a setting in
    the middle of the working band, not on its edge), then by mean frames."""
    score = {json.dumps(p, sort_keys=True): (pf, mn) for pf, mn, p in res}
    def key(r):
        pf, mn, p = r
        nb = sum(score[json.dumps(q, sort_keys=True)][0] for q in nbrs(p))
        return (pf, nb, mn)
    best = max(res, key=key)
    return {"best": best[2], "train_perfect": best[0], "train_mean": best[1],
            "n_perfect_settings": sum(1 for r in res if r[0] == len(TRAIN)),
            "grid": [[r[2], r[0]] for r in res]}


if __name__ == "__main__":
    if sys.argv[1] == "tune":
        tune()
