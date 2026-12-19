import json, numpy as np
T=json.load(open('results/handrules_tune.json'))
for r,v in T.items():
    perf=[p for p,n in v['grid'] if n==1000]
    if not perf: print(r,'no perfect', v['best']); continue
    keys=sorted(perf[0]); X=np.array([[p[k] for k in keys] for p in perf]); c=X.mean(0)
    # scale each axis by its grid range so k and c count equally
    rng=X.max(0)-X.min(0); rng[rng==0]=1
    i=np.argmin((((X-c)/rng)**2).sum(1)); v['best']=perf[i]; v['center_of']=len(perf)
    v['band']={k:[float(X[:,j].min()),float(X[:,j].max())] for j,k in enumerate(keys)}
    print(r, v['best'], v['band'])
json.dump(T,open('results/handrules_tune.json','w'),indent=1)
