import warnings,pathlib,aquakin,numpy as np,jax.numpy as jnp
from aquakin.plant import *; import aquakin.plant as ap
from aquakin.plant.calibrate import PlantObservable
from aquakin.plant.saved.writer import measured_columns
pathlib.Path("tmp/gasm.yaml").write_text("""model: {name: digmini, description: own two-step digester}
species:
  - {name: S_ac, units: kg_COD/m3, composition: {COD: 1.0}, default_concentration: 1.0}
  - {name: S_ch4, units: kg_COD/m3, composition: {COD: 1.0}, default_concentration: 0.05}
  - {name: X_ac, units: kg_COD/m3, composition: {COD: 1.0}, default_concentration: 0.5}
parameters: {k: {value: 1.0, units: 1/d}}
reactions: [{name: up, rate: "k*[S_ac]", stoichiometry: {S_ac: -1, X_ac: 0.05, S_ch4: 0.95}}]
""")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); m=aquakin.load_model_from_file("tmp/gasm.yaml")
W=[str(x.message)[:150] for x in w if "ile <" not in str(x.message)]
p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("tank",m,volume=1000.,input_port_names=("in",))); p.add_influent("feed",InfluentSeries.constant(m,{"S_ac":2.},Q=100.),to="tank.in"); p.register_stream("effluent","tank.out")
sol=p.solve((0,60.),t_eval=jnp.array([0,60.]))
print(aquakin.__file__[-40:],"load warnings",W); print(np.round(np.asarray(sol.state[-1]),4),{k:float(v[-1]) for k,v in measured_columns(p,sol,[PlantObservable("effluent",["COD"])],p.default_parameters()).items()})
