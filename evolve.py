"""CMA-ES neuroevolution for one (architecture, input set) rung.

Fitness: mean fraction of the 12-minute run survived, on fresh train seeds (0..99,999) each
generation. Every 10 generations the best-so-far mean is checked on a fixed block of train seeds
(0..499 by default) and the best by (#perfect, mean) is kept. Selection and test seeds are not
touched here.

  python evolve.py --arch lin --inputs dx,w,h,elev,speed,y,vy --minutes 10
"""
import argparse, json, os, time
import numpy as np
import cma
import game as g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--inputs", default=",".join(g.INPUT_NAMES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pop", type=int, default=0)
    ap.add_argument("--seeds-per-gen", type=int, default=32)
    ap.add_argument("--check-seeds", type=int, default=500)
    ap.add_argument("--sigma0", type=float, default=0.5)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--init", default="")
    ap.add_argument("--freeze-zeros", action="store_true")
    ap.add_argument("--stop-perfect", action="store_true", help="stop once the check block is all perfect")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--frames", type=int, default=6000, help="respawn fitness: frames per training episode")
    ap.add_argument("--plain", action="store_true", help="fitness = frames survived (no respawn)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    names = a.inputs.split(",")
    inputs = [g.INPUT_NAMES.index(n) for n in names]
    sizes = g.sizes_for(a.arch, len(inputs))
    n = g.n_params(sizes)
    tag = f"{a.arch}_{'-'.join(names)}_s{a.seed}" + (f"_{a.tag}" if a.tag else "")
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, tag + ".log"), "w")

    def log(m):
        line = f"{time.strftime('%H:%M:%S')} {m}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    rng = np.random.default_rng(a.seed)
    x0 = rng.normal(0, 0.5, n)
    if a.init:
        x0 = np.array(json.load(open(a.init))["theta"], float)
    free = np.nonzero(x0 != 0)[0] if a.freeze_zeros else np.arange(n)
    full0 = x0.copy()

    # The policy only looks at the signs of the two outputs, so each output's (weights, bias) column
    # is scale-free. Normalising it to unit length stops CMA's sigma from drifting off (as it did
    # in the first linear run, sigma 0.5 -> 5).
    ni, no = sizes[-2], sizes[-1]
    p_last = n - (ni * no + no)

    def embed(z):
        t = full0 * 0; t[free] = z
        W = t[p_last:p_last + ni * no].reshape(ni, no); b = t[p_last + ni * no:]
        for j in range(no):
            nrm = np.sqrt((W[:, j] ** 2).sum() + b[j] ** 2)
            if nrm > 0:
                W[:, j] /= nrm; b[j] /= nrm
        t[p_last:p_last + ni * no] = W.ravel(); t[p_last + ni * no:] = b
        return t

    opts = {"seed": a.seed + 1, "verbose": -9, "tolflatfitness": 10**9, "tolfun": 0, "tolfunhist": 0,
            "tolstagnation": 10**9, "tolx": 0, "tolconditioncov": 1e20}
    if a.pop:
        opts["popsize"] = a.pop
    es = cma.CMAEvolutionStrategy(x0[free], a.sigma0, opts)
    check = np.arange(a.check_seeds)
    best = None; best_key = (-1, -1); t0 = time.time(); gen = 0
    log(f"{tag}: sizes {sizes}, {n} params ({len(free)} free), pop {es.popsize}")
    while time.time() - t0 < a.minutes * 60:
        Z = es.ask()
        seeds = rng.integers(0, 100_000, a.seeds_per_gen)
        fit = []
        # half the episodes start at frame 0, half at top speed
        starts = np.where(np.arange(len(seeds)) % 2 == 0, 0, g.T_MAX_SPEED).astype(np.int64)
        for z in Z:
            if a.plain:
                fr = g.evaluate(embed(z), sizes, inputs, seeds)
                fit.append(-fr.mean() / g.T_WIN)
            else:
                d = g.eval_deaths(embed(z), np.asarray(sizes, np.int64), np.asarray(inputs, np.int64),
                                  seeds.astype(np.int64), a.frames, starts)
                fit.append(d.mean())
        es.tell(Z, fit)
        gen += 1
        if gen % 10 == 0:
            th = embed(es.result.xbest if es.result.xbest is not None else es.mean)
            cand = [embed(es.mean), th]
            for c in cand:
                fr = g.evaluate(c, sizes, inputs, check)
                key = (int((fr == g.T_WIN).sum()), float(fr.mean()))
                if key > best_key:
                    best_key = key; best = c.copy()
                    json.dump({"arch": a.arch, "inputs": names, "sizes": sizes, "theta": best.tolist(),
                               "check_perfect": key[0], "check_n": len(check), "check_mean": key[1],
                               "gen": gen, "trainer": "cma-es " + ("survival" if a.plain else "respawn"), "tag": tag},
                              open(os.path.join(a.out, tag + ".json"), "w"))
            log(f"gen {gen} fit {min(fit):.4f} sigma {es.sigma:.3f} best check {best_key[0]}/{len(check)} mean {best_key[1]:.0f}")
            if a.stop_perfect and best_key[0] == len(check):
                break
    log(f"done: best check {best_key}")


if __name__ == "__main__":
    main()
