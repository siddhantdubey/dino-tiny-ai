"""Write a starting point for a jump-only linear policy (the duck output is all zeros, so with
--freeze-zeros CMA only searches the jump weights).  python mkinit.py dx,speed out.json [--bias]"""
import json, sys
import numpy as np
names = sys.argv[1].split(","); out = sys.argv[2]
n = len(names); rng = np.random.default_rng(len(out))
W = np.zeros((n, 2)); W[:, 0] = rng.normal(0, 0.5, n); b = np.zeros(2)
if "--nobias" not in sys.argv:
    b[0] = rng.normal(0, 0.5)
json.dump({"arch": "lin", "inputs": names, "sizes": [n, 2], "theta": np.r_[W.ravel(), b].tolist()}, open(out, "w"))
