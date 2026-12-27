import warnings; warnings.simplefilter('ignore')
import os,aquakin,inspect,dataclasses,jax.numpy as jnp
from aquakin.plant import *; from aquakin.plant import characterize as M
T=os.environ['TREE']; A=aquakin.load_model('asm1')
def say(n,f):
    try: r=f(); print(T,n,'OK',str(r)[:150],flush=True)
    except Exception as e: print(T,n,type(e).__name__,str(e)[:420],flush=True)
import aquakin.plant as P
f=getattr(aquakin,'characterize_influent',None) or getattr(P,'characterize_influent',None); print([n for n in dir(aquakin)+dir(P) if 'charact' in n.lower() or 'fractionat' in n.lower()])
C=lambda **k:(lambda:{n:round(float(aquakin.characterize_influent(A,**{**dict(flow=1000.,total_cod=500.,tkn=45.,ammonia=30.),**k}).C[0,A.species_index[n]]),2) for n in ('SI','SS','XS','XI')})
say('filtered 100 of 500 (20 %)',C(filtered_cod=100.)); say('filtered 80 of 500 (16 %)',C(filtered_cod=80.)); say('filtered 150 of 500 (30 %)',C(filtered_cod=150.)); say('flocculated 80.81, filtered 80.8',C(total_cod=300.,filtered_cod=80.8,flocculated_filtered_cod=80.81)); say('flocculated 100, filtered 100',C(filtered_cod=100.,flocculated_filtered_cod=100.))
@dataclasses.dataclass
class Mine(CSTRUnit):
    hours: dataclasses.InitVar[float]=dataclasses.field(kw_only=True)
    def __post_init__(self,hours): self.volume=hours*100./24 if hours else self.volume; super().__post_init__()
def own():
    p=Plant('w',time_unit='d'); p.add_unit(Mine('a',A,volume=1.,input_port_names=['in'],conditions={'T':293.15},hours=24.)); p.add_influent('f',A.influent(dict(SI=30.),Q=100.),to='a.in'); return float(p.solve((0.,1.),t_eval=jnp.array([0.,1.])).state[-1].sum())
say('own unit with InitVar',own)
