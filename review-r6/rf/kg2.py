import sys,warnings,pathlib,aquakin,numpy as np,jax.numpy as jnp; warnings.simplefilter("always")
from aquakin.plant import *; from aquakin.plant.calibrate import PlantObservable
pathlib.Path("tmp/kgm.yaml").write_text("""model: {name: kgm, description: own model in kg}
species:
  - {name: S, units: kg_COD/m3, composition: {COD: 1.0}, default_concentration: 0.1}
  - {name: XB, units: kg_COD/m3, composition: {COD: 1.0}, default_concentration: 0.1, phase: particulate}
parameters: {k: {value: 1.0, units: 1/d, bounds: [0.01,100.0], transform: positive_log}}
reactions: [{name: up, rate: "k*[S]", stoichiometry: {S: -1, XB: 0.5}}]
""")
m=aquakin.load_model_from_file("tmp/kgm.yaml")
p=Plant("p",time_unit="d"); p.add_unit(CSTRUnit("tank",m,volume=100.,input_port_names=("in",))); p.add_influent("feed",InfluentSeries.constant(m,{"S":2.},Q=100.),to="tank.in"); p.register_stream("effluent","tank.out")
t=np.array([.25,.5,1.,2.,4.]); k=3.; 
S=2/(1+k)+(.1-2/(1+k))*np.exp(-(1+k)*t)
from scipy.integrate import solve_ivp
y=solve_ivp(lambda t,y:[2-y[0]-k*y[0],-y[1]+.5*k*y[0]],(0,4),[.1,.1],t_eval=t,rtol=1e-10,atol=1e-12).y.sum(0)
for lab,obs in (("COD data in kg COD/m3",y),("COD data in g COD/m3",y*1000)):
    try:
        r=p.calibrate(jnp.asarray(obs)[:,None],jnp.asarray(t),["kgm.k"],observables=[PlantObservable("effluent",["COD"])],t_span=(0.,4.)); print(aquakin.__file__[-28:],lab,"k =",r.params_named,"at_bound",r.at_bound,"converged",r.converged,"loss",float(r.loss))
    except Exception as e: print(lab,repr(e)[:300])
