"""Every biological model: do the factors a settler is given add to the model's own TSS, at the default and at random states; are plants quiet or warned rightly; is the advice right when followed."""
import warnings; warnings.simplefilter('ignore')
import aquakin,numpy as np,jax.numpy as jnp; from aquakin.plant import *; from aquakin.plant._constants import *; from aquakin.core.phases import particulate_species
from aquakin.schema.loader import shipped_model_names
print(aquakin.__file__); r=np.random.default_rng(0)
for n in shipped_model_names():
    try: m=aquakin.load_model(n)
    except Exception as e: print(n,e); continue
    P=particulate_species(m)
    try: f,per=settler_tss_factors(m)
    except Exception as e: print(f'{n:44} {type(e).__name__} {str(e)[:120]} particulates {len(P)}'); continue
    st=lumped_tss_state(m); w=np.array([f.get(s,0.) for s in m.species]); D=np.asarray(m.default_concentrations()); out=[]
    for C in [D]+[D*r.uniform(0,3,len(D)) for _ in range(3)]: out.append((float(w@C),float(model_tss_grams(jnp.asarray(C),m))))
    from aquakin.plant import TakacsClarifier as T
    def warn(**k):
        try: p=Plant('p',time_unit='d'); p.add_unit(T('s',m,area=100.,height=4.,underflow_Q=100.,**k)); return [x[:110] for x in p.check().warnings]
        except Exception as e: return type(e).__name__+' '+str(e)[:110]
    print(f'{n:28} state {st} per_unit {per}',[f'{a/b-1:.0e}' if b else (a,b) for a,b in out],'| given:',warn(particulate_species=list(P),tss_factors=f,tss_factors_per_model_unit=per),'| no factors:',warn(particulate_species=list(P)),'| bare:',warn())
