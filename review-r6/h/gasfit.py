"""An observed endpoint on the digester's headspace methane: which value does it read?"""
import warnings; warnings.simplefilter("ignore")
import numpy as np, jax.numpy as jnp, aquakin
from aquakin.plant import Plant, InfluentSeries, ADM1DigesterUnit
print(aquakin.__file__)
m=aquakin.load_model("adm1"); p=Plant("adm",time_unit="d")
p.add_unit(ADM1DigesterUnit("digester",m,volume=3400.)); p.add_influent("feed",InfluentSeries.constant(m,Q=170.),to="digester.inlet")
t=jnp.array([1.,2.,4.]); s=p.solve(t_span=(0.,4.),t_eval=t)
truth=np.asarray(s.C_named("digester","S_gas_ch4")); print("state S_gas_ch4", truth)
q=[k for k in m.parameters if "k_m_ac"==k or k.endswith("k_m_ac")][0]
for name in ("digester","digester.effluent"):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            r=p.calibrate(jnp.asarray(truth)[:,None],t,["adm1."+q],observables=[(name,["S_gas_ch4"])],optimizer=aquakin.OptimizerConfig(max_iter=3))
            print(name,"loss at the true parameters should be ~0; got",float(r.loss),r.params_named,"converged",r.converged,[str(x.message)[:140] for x in w])
        except Exception as e: print(name,type(e).__name__,str(e)[:250])
