import aquakin,jax.numpy as jnp
from aquakin.plant.bsm import *
model=aquakin.load_model('asm1');q=model.default_parameters();F={"SI": 30.0, "SS": 69.5, "XI": 51.2, "XS": 202.32, "XB_H": 28.17,"SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0}
b=build_bsm1(model);b.add_influent("feed", model.influent(F, Q=18446.0));r=b.steady_state(params=q)
print('iters',r.iterations,r.method)
s=b.run_to_steady_state(params=q);print('rtss days',s.time,float(b.stream(s.solution,'effluent').C_named('SNH')[-1]))
s=b.run_to_steady_state(params=q,criterion='norm');print('norm',s.time)
dyn = build_bsm1(model);dyn.add_influent("feed", load_bsm1_influent("dry", model))
f = dyn.solve(t_span=(0.0, 7.0), y0=r.state,params=q)
d = dyn.solve(t_span=(7.0, 14.0), t_eval=jnp.linspace(7.0, 14.0, 673),y0=f.state[-1],params=q)
ev = evaluate_bsm1(dyn, d);print('EQI',ev.eqi,ev.oci)
mb=dyn.mass_balance(d);print(mb['N'].relative_imbalance,mb['COD'].relative_imbalance,mb.closed(rtol=1e-2));print(ev)
