import aquakin, jax.numpy as jnp, sys
from aquakin.plant import CSTRUnit, ADM1DigesterUnit
Y='''
model: {name: gc, description: d, version: "1", time_unit: day}
species:
  - {name: S, units: g/m3, default_concentration: 10.0}
  - {name: G_made, units: g/m3, default_concentration: 0.0, phase: gas}
reactions:
  - {name: r, rate: "k*[S]", stoichiometry: {S: -1.0, G_made: 0.5}, parameters: {k: {value: 1.0, units: 1/d}}}
'''
open('/tmp/claude-0/s/258095737608/scratchpad/r6/prs/2012/af/gc.yaml','w').write(Y)
import traceback
try:
    m=aquakin.load_model_file if hasattr(aquakin,'load_model_file') else None
    m=aquakin.load_model('/tmp/claude-0/s/258095737608/scratchpad/r6/prs/2012/af/gc.yaml')
    print(m.species_phases)
    u=CSTRUnit(name='t',model=m,volume=10.0,input_port_names=['f']); print('CSTR ok')
except Exception as e: print('CSTR',type(e).__name__,str(e)[:600])
