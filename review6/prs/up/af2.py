import warnings; warnings.simplefilter('ignore')
import aquakin,numpy as np,inspect,jax.numpy as jnp
f=None
for m in ('aquakin','aquakin.plant','aquakin.plant.metrics','aquakin.utils.composition','aquakin.plant.streams'):
    import importlib; M=importlib.import_module(m)
    if hasattr(M,'derived_TSS'): f=M.derived_TSS; break
print(aquakin.__version__,inspect.signature(f))
for n in ('asm2d','asm3'):
    m=aquakin.load_model(n); C=m.default_concentrations()
    for a in ((C,m),(m,C)):
        try: print(n,round(float(jnp.squeeze(f(*a))),1)); break
        except Exception as e: pass
from aquakin.plant import *; import tempfile
a=aquakin.load_model('asm1'); sp=list(a.species); r=sp[::-1]; vals={s:float(i+1) for i,s in enumerate(sp)}
p=tempfile.mktemp(suffix='.csv'); open(p,'w').write('t,Q,'+','.join(r)+'\n'+'\n'.join(f'{t},100,'+','.join(str(vals[s]) for s in r) for t in (0,1)))
import aquakin.plant as P
for nm in ('load_influent_csv','load_influent','read_influent_csv'):
    if hasattr(P,nm):
        try: s=getattr(P,nm)(p,a); C=np.asarray(s.C)[0]; print(nm,'wrong species',int(sum(abs(C[i]-vals[k])>1e-9 for i,k in enumerate(sp))),'of',len(sp))
        except Exception as e: print(nm,type(e).__name__,str(e)[:150])
