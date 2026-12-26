import json
from problems import P, Ref
o = {}
for k, p in P.items():
    v, t, vg = Ref(p).best(); o[k] = dict(v=v, t=t, grid=vg); print(k, round(v, 5), t, "plain grid", round(vg, 5), flush=True)
json.dump(o, open("out/ref.json", "w"))
