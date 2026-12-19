"""Selection gate, test-once, and stress, with a ledger so no candidate is tested twice.

  python final_eval.py select CAND.json [...]   # 1,000 selection seeds (100,000..100,999)
  python final_eval.py test CAND.json            # only if it passed selection; once per candidate
  python final_eval.py stress CAND.json N        # N fresh stress seeds from 300,000
  python final_eval.py rule-select|rule-test|rule-stress RULE [N]   # hand rules (handrules.py)

Every call appends to results/ledger.jsonl.
"""
import hashlib, json, sys, time
import numpy as np
import game as g
import handrules as H

SEL = np.arange(100_000, 101_000)
TEST = np.arange(200_000, 200_100)
STRESS0 = 300_000
LEDGER = "results/ledger.jsonl"


def key_of(d):
    return hashlib.sha1(json.dumps([d["inputs"], d["sizes"], [round(v, 12) for v in d["theta"]]]).encode()).hexdigest()[:12]


def ledger():
    try:
        return [json.loads(l) for l in open(LEDGER)]
    except FileNotFoundError:
        return []


def write(rec):
    rec["time"] = time.strftime("%Y-%m-%d %H:%M")
    open(LEDGER, "a").write(json.dumps(rec) + "\n")
    print(json.dumps(rec))


def summary(fr):
    deaths = int((fr < g.T_WIN).sum())
    return {"n": len(fr), "perfect": int(len(fr) - deaths), "deaths": deaths, "min_frames": int(fr.min()),
            "mean_frames": float(fr.mean()), "death_frames": sorted(int(x) for x in fr[fr < g.T_WIN])[:50]}


def net_eval(path, seeds):
    d = json.load(open(path))
    inputs = [g.INPUT_NAMES.index(n) for n in d["inputs"]]
    return d, g.evaluate(d["theta"], d["sizes"], inputs, seeds)


def main():
    cmd = sys.argv[1]
    if cmd == "select":
        for p in sys.argv[2:]:
            d, fr = net_eval(p, SEL)
            write({"stage": "select", "cand": p, "key": key_of(d), **summary(fr)})
    elif cmd == "test":
        p = sys.argv[2]
        d = json.load(open(p)); k = key_of(d)
        L = ledger()
        if any(r["stage"] == "test" and r["key"] == k for r in L):
            sys.exit(f"refusing: {p} ({k}) was already tested")
        if not any(r["stage"] == "select" and r["key"] == k and r["perfect"] == r["n"] == len(SEL) for r in L):
            sys.exit(f"refusing: {p} ({k}) has not passed 1,000/1,000 selection seeds")
        _, fr = net_eval(p, TEST)
        write({"stage": "test", "cand": p, "key": k, **summary(fr)})
    elif cmd == "stress":
        p, n = sys.argv[2], int(sys.argv[3])
        off = int(sys.argv[4]) if len(sys.argv) > 4 else 0
        d, fr = net_eval(p, np.arange(STRESS0 + off, STRESS0 + off + n))
        write({"stage": "stress", "cand": p, "key": key_of(d), "seeds": [STRESS0 + off, STRESS0 + off + n - 1], **summary(fr)})
    elif cmd.startswith("rule-"):
        stage = cmd[5:]; rule = sys.argv[2]
        tuned = json.load(open("results/handrules_tune.json"))[rule]["best"]
        k = f"{rule}:{json.dumps(tuned, sort_keys=True)}"
        if stage == "select":
            seeds = SEL
        elif stage == "test":
            L = ledger()
            if any(r["stage"] == "test" and r["key"] == k for r in L):
                sys.exit("refusing: already tested")
            if not any(r["stage"] == "select" and r["key"] == k and r["perfect"] == len(SEL) for r in L):
                sys.exit("refusing: not 1,000/1,000 on selection")
            seeds = TEST
        else:
            n = int(sys.argv[3]); off = int(sys.argv[4]) if len(sys.argv) > 4 else 0
            seeds = np.arange(STRESS0 + off, STRESS0 + off + n)
        fr = H.run(rule, tuned, seeds.astype(np.int64))
        write({"stage": stage, "cand": rule, "params": tuned, "key": k, **summary(fr)})


if __name__ == "__main__":
    main()
