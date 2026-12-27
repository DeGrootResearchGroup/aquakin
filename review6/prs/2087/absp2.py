import warnings
import aquakin; from aquakin.core import time_expr as TE; TE._PIECE_PROBES=(1e-3,.2,.35,.8,.999)
import jax.numpy as jnp,numpy as np,os
from aquakin.plant import *
A=aquakin.load_model('asm1'); i=A.species_index['SI']
def go(c,w,**k):
    p=Plant('w',time_unit='d'); p.add_unit(CSTRUnit('a',A,volume=1000.,input_port_names=['in'],conditions={'T':293.15}))
    ex=f"100*step({w}-abs(mod(t,1)-{c}))"
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter('always'); p.add_influent('feed',InfluentExpression(A,Q=1000.,composition={'SI':ex}),to='a.in')
        s=p.solve((0.,10.),t_eval=jnp.array([10.]),y0=p.initial_state().at[i].set(0.),**k)
    r=float(s.state[-1,i]); x=np.linspace(0,10,2000001); u=100.*(w>=abs(np.mod(x,1)-c)); right=np.trapezoid(u*np.exp(-(10-x)),x)
    print(os.environ['TREE'],ex,'got',round(r,5),'right',round(right,5),'warned',[str(q.message)[:70] for q in W if 'switch' in str(q.message)],flush=True)
for c,w in ((.1,.01),(.5,.01),(.9,.01),(.1,.05),(.2,.1)): go(c,w)
