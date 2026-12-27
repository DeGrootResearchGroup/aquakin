import aquakin,jax.numpy as jnp
from aquakin.plant import *
A=aquakin.load_model('asm1')
class Lagoon(StorageTank if 'StorageTank' in globals() else CSTRUnit):
    def __init__(self,name,vol): CSTRUnit.__init__(self,name,A,volume=vol,input_port_names=['in'],conditions={'T':293.15})
class Lagoon(CSTRUnit):
    def __init__(self,name,vol): super().__init__(name,A,volume=vol,input_port_names=['in'],conditions={'T':293.15})
p=Plant('w',time_unit='d'); p.add_unit(Lagoon('a',600.)); p.add_influent('feed',A.influent(dict(SI=30.,XI=10.),Q=1000.),to='a.in')
f=lambda c:float(c.solve((0.,1.),t_eval=jnp.array([0.,1.])).state[-1].sum())
print('solve',f(p))
try: print('compiled',f(p.compile()))
except Exception as e: print('compile',type(e).__name__,e)
