import warnings,numpy as np,aquakin,inspect
warnings.simplefilter('ignore'); print(aquakin.__file__)
import tempfile; from pathlib import Path
d=Path(tempfile.mkdtemp()); (d/'m.yaml').write_text('''
model: {name: m}
species: [{name: A, units: g/m3, default_concentration: 10.0}]
parameters: {k: {value: 0.5, units: 1/d, transform: positive_log, prior: {mean: 0.5, std: 0.05}}}
reactions: [{name: r, rate: "k*[A]", stoichiometry: {A: -1}}]
''')
m=aquakin.load_model_from_file(d/'m.yaml'); r=aquakin.BatchReactor(m,m.default_conditions())
C0=m.default_concentrations(); t=np.array([0.5,1.,2.,3.]); y=10*np.exp(-0.8*t)[:,None]
print(inspect.signature(aquakin.calibrate))
for p in (None,aquakin.PriorConfig(),aquakin.PriorConfig(extra={'k':(1.0,0.2)},use_model=False)):
    for f in ('calibrate','profile_likelihood','fisher_information'):
        g=getattr(aquakin,f)
        try:
            if f=='calibrate': x=g(r,C0,y,t,['k'],sigma=0.5,loss='nll',priors=p); print(p,f,float(x.params[0]),x.params if hasattr(x,'params') else x)
            elif f=='fisher_information': x=g(r,C0,t,['k'],noise_sigma=0.5,priors=p); print(p,f,np.asarray(getattr(x,'fim',getattr(x,'information',None))))
            else: x=g(r,C0,y,t,'k',[0.7,0.8],free_params=['k'],sigma=0.5,priors=p); print(p,f,'ok')
        except Exception as e: print(p,f,type(e).__name__,str(e)[:200])
