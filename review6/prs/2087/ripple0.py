"""A steady feed of 20 g/m3 plus a ripple of 0.0001 g/m3 on for half of every 10 minutes, one mixed tank, 100 d. RIGHT: 20.00005 (mean feed), to 1e-4."""
import warnings; warnings.simplefilter('ignore')
import aquakin,jax.numpy as jnp,time,os
from aquakin.plant import *
A=aquakin.load_model('asm1'); i=A.species_index['SI']
p=Plant('w',time_unit='d'); p.add_unit(CSTRUnit('a',A,volume=1000.,input_port_names=['in'],conditions={'T':293.15}))
p.add_influent('feed',InfluentExpression(A,Q=1000.,composition={'SI':"20+0*mod(t,1/1440)"}),to='a.in')
t0=time.time()
try: r=float(p.solve((0.,100.),t_eval=jnp.array([0.,100.])).state[-1,i])
except Exception as e: r=type(e).__name__+' '+str(e)[:300]
print(os.environ['TREE'],r,f'{time.time()-t0:.0f}s')
