import warnings,aquakin,jax.numpy as jnp,inspect,pathlib
from aquakin import *
print(aquakin.__file__)
Y='''
model: {name: old, description: d, version: "1", references: []}
species:
  - {name: SNO, units: g_N/m3, description: x, default_concentration: 1.0, composition: {N: 1.0}}
  - {name: S_h2, units: g_COD/m3, description: x, default_concentration: 1.0, composition: {COD: 1.0}}
  - {name: SNH, units: g_N/m3, description: x, default_concentration: 1.0, composition: {N: 1.0}}
conditions: [{name: T, description: t, units: K, default: 293.15}]
reactions: [{name: g, description: g, rate: "k*[SNO]", stoichiometry: {SNO: -1}, parameters: {k: {value: 1.0, units: 1/d}}}]
'''
for nm,y in (('missing',Y),('given',Y.replace('N: 1.0}}\n  - {name: S_h2','N: 1.0}, nitrogen_form: oxidized}\n  - {name: S_h2').replace('COD: 1.0}}','COD: 1.0}, dissolved_gas: true}')),('other name',Y.replace('SNO','MYNO'))):
    pathlib.Path('old.yaml').write_text(y)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        try: aquakin.load_model_from_file('old.yaml')
        except Exception as e: print(nm,type(e).__name__,e); continue
    print(nm,[str(x.message)[:400] for x in w if 'x64' not in str(x.message)])
m=load_model('asm1'); c=m.default_conditions()
import aquakin as A
for cls,k in ((BatchReactor,{}),):
    for a in ({'rtol':1e-6},{'max_steps':10},{'bogus':1}):
        try: cls(m,c,**a); print(cls.__name__,a,'accepted')
        except Exception as e: print(cls.__name__,a,type(e).__name__,str(e)[:200])
D=getattr(A,'DispersedFlowReactor'); print(inspect.signature(D))
def df(**k): return D(m,c,**{**dict(length=10.,velocity=100.,dispersion=5.,n_cells=20),**k})
try: r=df()
except Exception as e: print(type(e).__name__,str(e)[:300]); r=None
if r is not None:
    try: r.velocity=5.; print('edit accepted')
    except Exception as e: print('edit',type(e).__name__,str(e)[:200])
try: df(rtol=1e-6)
except Exception as e: print('moved',type(e).__name__,str(e)[:250])
try: aquakin.rank_experiments(None,[],use_priors=False)
except Exception as e: print('rank',type(e).__name__,str(e)[:250])
