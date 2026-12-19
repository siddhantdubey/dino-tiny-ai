"""Greedy weight pruning scored on full 12-minute runs.

Each round tries zeroing every remaining nonzero number, keeps the zeroing that hurts least
(most perfect runs on train seeds 0..N-1, then mean frames), and stops when the best candidate
falls below --floor perfect runs. Writes each accepted step to OUT/step_XX_nzN.json.

  python prune.py runs/lin_..._p64.json results/prune_lin --seeds 1000 --floor 1000
"""
import argparse, json, os, time
import numpy as np
import game as g


def score(th, sizes, inputs, seeds):
    fr = g.evaluate(th, sizes, inputs, seeds)
    return int((fr == g.T_WIN).sum()), float(fr.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=1000)
    ap.add_argument("--floor", type=int, default=-1, help="min perfect runs to accept a step (default: all)")
    a = ap.parse_args()
    d = json.load(open(a.src))
    sizes, names = d["sizes"], d["inputs"]
    inputs = [g.INPUT_NAMES.index(n) for n in names]
    th = np.array(d["theta"], float)
    seeds = np.arange(a.seeds)
    floor = a.seeds if a.floor < 0 else a.floor
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "prune.log"), "a")

    def say(m):
        line = f"{time.strftime('%H:%M:%S')} {m}"; print(line, flush=True); logf.write(line + "\n"); logf.flush()

    s0 = score(th, sizes, inputs, seeds)
    say(f"start {a.src} nonzero={int((th != 0).sum())} train {s0[0]}/{a.seeds}")
    step = 0
    while True:
        # Stage A: every candidate on the first 200 seeds; ties (all perfect) go to the smallest |w|.
        res = []
        for i in np.nonzero(th)[0]:
            t2 = th.copy(); t2[i] = 0
            res.append((score(t2, sizes, inputs, seeds[:200]), i))
        if not res:
            break
        res.sort(key=lambda r: (-r[0][0], -r[0][1], abs(th[r[1]])))
        # Stage B: confirm on all seeds, in that order; accept the first that meets the floor.
        acc = None
        for (p200, m200), i in res[:6]:
            if p200 < min(200, floor):
                break
            t2 = th.copy(); t2[i] = 0
            perf, mean = score(t2, sizes, inputs, seeds)
            say(f"round {step}: try zero idx {i} (w={th[i]:+.4f}) -> 200-seed {p200}, full {perf}/{a.seeds} mean {mean:.0f}")
            if perf >= floor:
                acc = (perf, mean, i); break
        if acc is None:
            say(f"stop: no zeroing keeps {floor}/{a.seeds}; best 200-seed {[r[0][0] for r in res[:4]]}"); break
        perf, mean, i = acc
        th[i] = 0; step += 1
        nz = int((th != 0).sum())
        json.dump({**{k: v for k, v in d.items() if k not in ("theta",)}, "theta": th.tolist(), "nonzero": nz,
                   "train_perfect": perf, "train_n": a.seeds, "train_mean": mean, "from": a.src},
                  open(os.path.join(a.out, f"step_{step:02d}_nz{nz}.json"), "w"))


if __name__ == "__main__":
    main()
