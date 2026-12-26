"""evaluate(indices=True) on activated-sludge models that have SNH and SNO but not ASM1's other nitrogen states.
RIGHT: a note that the EQI is not defined there (as for asm3), not a KeyError; in asmn_n2o SNO is nitric oxide, not nitrate."""
import aquakin, jax.numpy as jnp, numpy as np
from aquakin.plant import *
for mn in ('asm2d_tud','asmn_n2o','asm3_biop'):
    m=aquakin.load_model(mn); p=aquakin.Plant('x',time_unit='d')
    ox=[s for s in m.species if s in('SO','SO2')][0]
    p.add_unit(aquakin.CSTRUnit('a',m,volume=1000.,input_port_names=['in'],conditions={c:{'T':293.15,'pH':7.2}.get(c,1.) for c in m.conditions_required},aeration=aquakin.Aeration(kla=100.,species=ox)))
    p.add_influent('feed',InfluentSeries.constant(m,Q=1000.,base='defaults'),to='a'); p.effluent_endpoint='a.out'
    s=p.solve(t_span=(0,1),t_eval=jnp.linspace(0,1,5))
    try: e=p.evaluate(s,settings=aquakin.EvaluationSettings(indices=True)); print(mn,'GOT',e.indices,e.notes)
    except Exception as e: print(mn,'GOT',type(e).__name__,e)
