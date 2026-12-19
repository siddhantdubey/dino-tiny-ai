"""Exhaustive search over every linear net with exactly 2 nonzero numbers.

A linear net has 16 slots (7 inputs + bias, for each of the 2 outputs). The policy only reads
output signs, so a pair of numbers (a, b) matters only through its direction: a = cos θ,
b = sin θ. For every pair of slots and θ on a 0.25° grid, play train seeds 0..N-1 (full runs).

  python exhaustive2.py [N]   -> results/exhaustive2.json
"""
import itertools, json, sys
import numpy as np
import game as g

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SEEDS = np.arange(N)
inputs = list(range(7))
sizes = [7, 2]
best = []
for i, j in itertools.combinations(range(16), 2):
    for deg in np.arange(0, 360, 0.25):
        th = np.zeros(16)
        th[i] = np.cos(np.radians(deg)); th[j] = np.sin(np.radians(deg))
        if abs(th[i]) < 1e-9 or abs(th[j]) < 1e-9:     # a 1-number net; skip
            continue
        # quick reject on 10 seeds first
        fr = g.evaluate(th, sizes, inputs, SEEDS[:10])
        if (fr == g.T_WIN).sum() < 5:
            best.append((int((fr == g.T_WIN).sum()), float(fr.mean()), i, j, deg, 10)); continue
        fr = g.evaluate(th, sizes, inputs, SEEDS)
        best.append((int((fr == g.T_WIN).sum()), float(fr.mean()), i, j, deg, N))
best.sort(key=lambda r: (-r[0] / r[5], -r[1]))
slot = lambda k: ("jump:" if k % 2 == 0 and k < 14 else "duck:" if k < 14 else ("jump:" if k == 14 else "duck:")) + (g.INPUT_NAMES[k // 2] if k < 14 else "bias")
top = [{"perfect": r[0], "n": r[5], "mean": r[1], "slots": [slot(r[2]), slot(r[3])], "deg": float(r[4])} for r in best[:20]]
json.dump({"n_seeds": N, "n_candidates": len(best), "top": top}, open("results/exhaustive2.json", "w"), indent=1)
for t in top[:10]:
    print(t)
