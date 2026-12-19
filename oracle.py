"""Exact beatability check: with full knowledge of the level, is there ANY action sequence that
survives to frame T? Forward reachability over the dino's (y, vy, air) states, frame by frame.
The level does not depend on the player, so one scroll per frame serves every state.

  python oracle.py 200000 200100     # -> how many of these seeds are survivable to T_WIN
"""
import sys
import numpy as np
from numba import njit
import game as g


@njit(cache=True)
def survivable(seed, T):
    S = np.zeros(g.S_LEN, np.int64); O = np.zeros((g.MAXOB, 6), np.int64)
    g.reset(S, O, seed)
    cap = 4096
    ys = np.zeros(cap, np.int64); vs = np.zeros(cap, np.int64); airs = np.zeros(cap, np.int64)
    n = 1
    ny = np.zeros(cap * 3, np.int64); nv = np.zeros(cap * 3, np.int64); na = np.zeros(cap * 3, np.int64)
    for t in range(T):
        g.scroll(S, O)
        S[g.S_T] += 1
        m = 0
        for i in range(n):
            for a in range(3):
                y, vy, air, duck, fall = g.move_dino(ys[i], vs[i], airs[i], a)
                if not g.hits(y, air, duck, O, S[g.S_NOB]):
                    ny[m] = y; nv[m] = vy; na[m] = air; m += 1
        if m == 0:
            return t
        # dedupe by key
        keys = np.empty(m, np.int64)
        for i in range(m):
            keys[i] = (ny[i] * 4096 + (nv[i] + 2048)) * 2 + na[i]
        keys = np.unique(keys)
        n = len(keys)
        if n > cap:
            n = cap
        for i in range(n):
            k = keys[i]
            airs[i] = k % 2; k //= 2
            vs[i] = k % 4096 - 2048; ys[i] = k // 4096
    return T


if __name__ == "__main__":
    a, b = int(sys.argv[1]), int(sys.argv[2])
    res = [survivable(s, g.T_WIN) for s in range(a, b)]
    ok = sum(r == g.T_WIN for r in res)
    print(f"seeds {a}..{b-1}: {ok}/{b-a} survivable to frame {g.T_WIN}; failures at {[ (s, r) for s, r in zip(range(a, b), res) if r < g.T_WIN][:10]}")
