"""How many shipped-model parameters are fitted untransformed by default and large?"""
import glob, os, numpy as np, aquakin
tot = none = 0; big = {}
for f in sorted(glob.glob(os.path.dirname(aquakin.__file__) + "/models/*.yaml")):
    m = aquakin.load_model(os.path.basename(f)[:-5]); p = np.asarray(m.default_parameters())
    tr = m.parameter_transforms
    nn = [n for n in m.parameters if tr.get(n, "none") == "none"]
    tot += len(m.parameters); none += len(nn)
    for n in nn:
        v = abs(p[m.param_index[n]])
        if v > 1e3: big.setdefault(m.name, []).append((n, float(f"{v:.3g}"), m.parameter_bounds.get(n) if hasattr(m, "parameter_bounds") else None))
    print(f"{m.name:45s} params {len(m.parameters):4d}  transform none {len(nn):4d}  none and >1e3 {len(big.get(m.name, []))}")
print("total", tot, "none", none, "none & >1e3", sum(map(len, big.values())))
for k, v in big.items():
    print(k); [print("   ", x) for x in v]
