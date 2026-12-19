"""Size ladder for one net: float32, int8 (one scale per output), and the smallest integer width
that plays *identically* (the same action on every frame of 200 full train runs).

The policy only reads the signs of its outputs, so a linear net's output columns are scale-free:
an integer version needs no stored scale at all. For nets with hidden layers the hidden layer is
quantized with a per-layer scale (stored as one float32 per layer).

  python quant.py smallest.json
"""
import json, math, sys
import numpy as np
import game as g

SEEDS = np.arange(200)


def layers(theta, sizes):
    out, p = [], 0
    for ni, no in zip(sizes[:-1], sizes[1:]):
        W = theta[p:p + ni * no].reshape(ni, no); b = theta[p + ni * no:p + ni * no + no]
        out.append((W, b)); p += ni * no + no
    return out


def flat(L):
    return np.concatenate([np.r_[W.ravel(), b] for W, b in L])


def quantize(theta, sizes, bits, mult=1.0):
    """Round to signed `bits`-bit integers. Output layer: one free scale per output column (no cost).
    Hidden layers: per-layer scale (costs 4 bytes each). Returns (theta_q, n_scales)."""
    L = layers(np.asarray(theta, float), sizes)
    qmax = 2 ** (bits - 1) - 1
    out, n_scales = [], 0
    for li, (W, b) in enumerate(L):
        A = np.vstack([W, b[None]])
        if li == len(L) - 1:
            Q = np.zeros_like(A)
            for j in range(A.shape[1]):
                m = np.abs(A[:, j]).max()
                if m > 0:
                    Q[:, j] = np.round(A[:, j] / m * qmax * mult)
        else:
            m = np.abs(A).max(); s = m / qmax / mult
            Q = np.round(A / s) * s; n_scales += 1
        out.append((Q[:-1], Q[-1]))
    return flat(out), n_scales


def identical(t1, t2, sizes, inputs):
    same = g.same_play(t1, t2, sizes, inputs, SEEDS)
    perf = None
    if same:
        fr = g.evaluate(t2, sizes, inputs, SEEDS); perf = int((fr == g.T_WIN).sum())
    return same, perf


def ladder(d):
    th = np.array(d["theta"], float); sizes = d["sizes"]
    inputs = [g.INPUT_NAMES.index(n) for n in d["inputs"]]
    nz = int((th != 0).sum())
    res = {"nonzero": nz, "params": int(th.size), "bytes_float32": 4 * nz}
    q8, ns = quantize(th, sizes, 8)
    same8, perf8 = identical(th, q8, sizes, inputs)
    res.update(bytes_int8=nz + 4 * ns, int8_identical=same8, int8_perfect_200=perf8)
    lowest = None
    for bits in range(2, 17):
        for mult in np.linspace(1.0, 0.5, 26):
            qb, ns = quantize(th, sizes, bits, mult)
            if int((qb != 0).sum()) == 0:
                continue
            same, perf = identical(th, qb, sizes, inputs)
            if same:
                lowest = {"bits": bits, "mult": float(mult), "theta": qb.tolist(),
                          "bytes": math.ceil(nz * bits / 8) + 4 * ns, "n_scales": ns}
                break
        if lowest:
            break
    res["lowest_identical"] = lowest
    # plain rounding at every width: identical? and how many of 200 train runs it still wins
    table = {}
    for bits in range(2, 17):
        qb, ns = quantize(th, sizes, bits)
        same = g.same_play(th, qb, sizes, inputs, SEEDS)
        fr = g.evaluate(qb, sizes, inputs, SEEDS)
        table[bits] = {"identical": bool(same), "perfect_200": int((fr == g.T_WIN).sum()),
                       "bytes": math.ceil(nz * bits / 8) + 4 * ns, "theta": qb.tolist()}
    res["plain_rounding"] = table
    lw = [b for b in range(2, 17) if table[b]["perfect_200"] == 200]
    res["lowest_winning_200"] = min(lw) if lw else None
    return res


if __name__ == "__main__":
    d = json.load(open(sys.argv[1]))
    r = ladder(d)
    print(json.dumps({k: v for k, v in r.items() if k not in ("lowest_identical", "plain_rounding")}),
          "lowest identical:", r["lowest_identical"])
    for b, v in r["plain_rounding"].items():
        print(b, v["identical"], v["perfect_200"], v["bytes"], [round(x, 4) for x in v["theta"] if x != 0])
    out = sys.argv[1].replace(".json", "_quant.json")
    json.dump(r, open(out, "w"), indent=1)
