import aquakin,numpy as np,jax.numpy as jnp,re,warnings
def T(name,f):
    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always'); r=f()
        print(f'## {name}: {str(r)[:1200]}', [str(x.category.__name__)+': '+str(x.message)[:260] for x in w] or '',flush=True)
    except Exception as e: print(f'## {name}: EXC {type(e).__name__}: {str(e)[:450]}',flush=True)
m=aquakin.load_model('precipitation_metal_phosphate_equilibrium')
print(m.species,[m.units_of(s) for s in m.species],dict(zip(m.species,map(float,m.default_concentrations()))))
import inspect; print(inspect.signature(m.precipitation_equilibrium))
def eq(pH,T_):
    C=m.concentrations({'S_Fe3':2.0,'S_PO4':2.0}); c=m.default_conditions().with_(pH=pH,T=T_)
    r=m.precipitation_equilibrium(C,m.default_parameters(),c.fields,0)
    C=np.array(getattr(r,'C',r)); return float(C[m.species.index('S_PO4')])*31
T('eq',lambda:[(p,t,round(eq(p,t),3)) for t in (293.15,298.15) for p in (6.,7.)])
for n in ('asm3_2step_n2o','asmn_n2o'):
    y=open(f'/home/user/aquakin/aquakin/models/{n}.yaml').read(); 
    for l in y.split('\n'):
        if re.search(r'NH3|HNO2|FNA',l) and ('"' in l) and len(l)<260: print(n,l.strip())
x=aquakin.load_model('asm3_2step_anammox'); print(re.search(r'mu_AMX.*',x.summary()).group(0)); 
x=aquakin.load_model('asm3_2step_comammox'); print(re.search(r'mu_CMX.*',x.summary()).group(0)); 
