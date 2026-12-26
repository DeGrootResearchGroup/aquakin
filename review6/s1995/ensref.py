import json, sys
import numpy as np
from problems import P, Ref
for k in sys.argv[1:]:
    rng = np.random.default_rng(5); o = []
    for _ in range(60):
        th = np.array(P[k]["th"])*np.exp(rng.uniform(-np.log(3), np.log(3), 2)); v, t, _g = Ref(P[k], th=th).best({2: 300, 3: 80}[P[k]["n"]]); o.append(dict(th=th.tolist(), v=v, t=[float(x) for x in t]))
    json.dump(o, open(f"out/ens_{k}.json", "w")); print(k, "ok", flush=True)
