"""run_to_steady_state with a feed whose tracer starts at day 5. RIGHT: 100 (the feed's value from day 5 on), or a refusal; not the empty start reported as converged."""
import warnings
import aquakin,jax.numpy as jnp,os
from aquakin.plant import *
A=aquakin.load_model('asm1'); i=A.species_index['SI']
for nm,e in (('late feed','100*step(t-5)'),('daily pulse','100*step(0.1-mod(t-0.5,1))')):
    p=Plant('w',time_unit='d'); p.add_unit(CSTRUnit('a',A,volume=1000.,input_port_names=['in'],conditions={'T':293.15})); p.add_influent('feed',InfluentExpression(A,Q=1000.,composition={'SI':e}),to='a.in')
    y0=p.initial_state()*0.
    for f in ('run_to_steady_state','steady_state'):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            try: r=getattr(p,f)(y0=y0); print(os.environ['TREE'],nm,f,'converged',bool(r.converged),'SI',float(r.state[i]),'warnings',[str(x.message)[:150] for x in w])
            except Exception as ex: print(os.environ['TREE'],nm,f,type(ex).__name__,str(ex)[:300])
