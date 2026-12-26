"""Last year's report numbers against the new aquakin: as reported, new defaults, reproduced."""
import json, sys, warnings
from pathlib import Path
import aquakin, jax.numpy as jnp
import aquakin.study as study
from aquakin.plant.bsm import build_bsm1
warnings.simplefilter("ignore")
here = Path(__file__).parent

def show(label, **cols):
    print(label)
    for k, v in cols.items(): print(f"   {k:34s}", {a: float(f"{b:.7g}") for a, b in v.items()})

# 01
model = aquakin.load_model("asm1")
plant = build_bsm1(model)
plant.add_influent("feed", model.influent({"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,
    "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}, Q=18446.0))
def eff(**kw):
    ss = plant.run_to_steady_state(**kw); assert ss.converged
    return {k: float(v) for k, v in plant.stream(ss.solution, "effluent").final_named(["SNH", "SNO", "SS", "SALK"]).items()}
old = model.default_parameters()
show("01 effluent, g/m3 (SALK mol/m3)", report={"SNH": .468, "SNO": 11.625, "SS": 2.391, "SALK": 3.949},
     new_defaults=eff(), old_params_settled=eff(params=old), reproduced_old_params_norm=eff(params=old, criterion="norm"))

# 02
m = aquakin.load_model_from_file(here / "project_new/models/cl2_decay.yaml")
r = aquakin.BatchReactor(m, aquakin.SpatialConditions.uniform(1, T=285.15))
t = jnp.array([0.0, 2.0, 4.0, 8.0, 12.0, 24.0])
y = jnp.array([[2.01], [1.88], [1.79], [1.60], [1.45], [1.09]])
def fit(p):
    f = aquakin.calibrate(r, m.default_concentrations(), y, t, ["bulk.k_bulk"], observed_species=["HOCl"],
                          loss="nll", sigma=0.02, priors=p)
    return {"k_bulk": f.params_named["bulk.k_bulk"], "std": f.params_named_std["bulk.k_bulk"]}
show("02 k_bulk at 20 C, 1/h", report={"k_bulk": 0.016983096525762974, "std": 0.0010639744866528854},
     new_defaults_no_prior=fit(None), reproduced_model_prior=fit(aquakin.PriorConfig()))

# 03
u = aquakin.load_model("uv_h2o2")
def uv(p, pH=7.5):
    c = aquakin.SpatialConditions.uniform(1, fluence_rate=1.0, OH_scavenging=5e4, pH=pH)
    s = aquakin.BatchReactor(u, c).solve(u.default_concentrations(), t_span=(0.0, 300.0), params=p).final
    return {k: float(s[k]) for k in ("H2O2", "OH", "target", "products", "HO2")}
p0 = u.default_parameters(); q = p0
for n in ("HO2_dismutation.k_HO2_HO2", "HO2_O2_dismutation.k_HO2_O2", "OH_H2O2.k_OH_HO2m"): q = q.at[u.param_index[n]].set(0.0)
rep = uv(q, 5.0); rep["products+HO2"] = rep["products"] + rep["HO2"]
show("03 mol/L after 300 s", report={"H2O2": 7.215533564915626e-05, "OH": 2.777769661617672e-12,
     "target": 7.60086557471796e-10, "products": 2.364484968314332e-06},
     new_defaults_pH7_5=uv(p0), new_pH6_5=uv(p0, 6.5), new_pH8_5=uv(p0, 8.5), reproduced_no_dismutation=rep)

# works/
for s in ("steady", "low_growth"):
    print(f"works/{s} effluent SNH, g N/m3")
    for lab, d in (("report", "project/works"), ("new version, same flowsheet", "project_new/works"),
                   ("new version, benchmark ASM1 set", "project_new/works_benchmark_params")):
        f = here / d / "studies" / s
        if "--rerun" in sys.argv and d != "project/works": study.run_study(f, replace=True)
        v = study.read_results(f)
        print("  ", f"{lab:34s}", float(study.read_named_values(f / "results/streams.yaml")["effluent"]["SNH"]))
