"""python run.py PROBLEM CLOCK(1|86400) CRITERION TAG ; the tree is on PYTHONPATH. Appends one JSON line per start to out/."""
import json, os, sys, tempfile, time, warnings
warnings.simplefilter("ignore")
import numpy as np, jax.numpy as jnp, aquakin
import aquakin.integrate.experiment_design as ed
from problems import P, Ref, starts, yaml
name, clock, crit, tag = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
print(aquakin.__file__); assert aquakin.__file__.startswith(os.environ["PYTHONPATH"].split(":")[0])
p = P[name]; f = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False); f.write(yaml(p, clock, "d" if clock == 1 else "s")); f.close()
m = aquakin.load_model_from_file(f.name); R = aquakin.BatchReactor(m, m.default_conditions()); ref = Ref(p)
ENS = os.environ.get("ENS")   # each start on its own problem: rate parameters times exp(U(-ln 3, ln 3))
if ENS: rows = json.load(open(f"out/ens_{name}.json"))
last = {}; mini = ed.minimize
def spy(*a, **k): r = mini(*a, **k); last.update(nfev=int(r.nfev)); return r
ed.minimize = spy
q = p["th"]; C0 = jnp.array(p["y0"](q)); kw = {"free_ic": aquakin.FreeICConfig([p["ic"]])} if "ic" in p else {}
t0 = time.time(); fo = open(f"out/{'ens_' if ENS else ''}{name}_{clock:g}_{crit}_{tag}.jsonl", "w" if os.environ.get("ROWS", "0:").startswith("0:") else "a")
lo_, hi_ = map(int, os.environ.get("ROWS", "0:60").split(":"))   # a slice of the starts, appended when it is not the first
for i, st in enumerate(starts(p, name)):
    if not lo_ <= i < hi_: continue
    d = dict(i=i, start=st.tolist())
    if ENS:
        th = np.array(rows[i]["th"]); ref = Ref(p, th=th); d["vref"] = rows[i]["v"]; dp = m.default_parameters()
        for nm, v, f in zip(p["names"], th, p["per_time"]): dp = dp.at[m.param_index[nm]].set(v/clock if f else v)
        kw["params"] = dp
    try:
        e = aquakin.Experiment(C0, st*clock, np.array(p["sig"]) if len(p["sig"]) > 1 else p["sig"][0], observed_species=p["obs"])
        r = aquakin.optimize_experiment(R, e, p["names"], criterion=crit, time_bounds=tuple(clock*x for x in p["win"]), min_spacing=p["gap"]*clock, **kw)
        t = np.asarray(r.experiments[0].t_obs)/clock
        d.update(t=t.tolist(), ld=float(ref.logdet(t)), value=r.value, v0=r.initial_value, ok=r.success, msg=r.message, nit=r.n_iter, **last)
    except Exception as x: d.update(err=str(x)[:200])
    fo.write(json.dumps(d)+"\n")
print(name, clock, crit, tag, "%.0f s" % (time.time()-t0))
