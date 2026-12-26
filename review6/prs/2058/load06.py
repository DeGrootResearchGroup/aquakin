import warnings,numpy as np,aquakin,jax.numpy as jnp,sys
from pathlib import Path
warnings.simplefilter('ignore'); print(aquakin.__file__); src=open('band.py').read().split("save=Path")[0]; exec(src)
days=np.array([.1,.3,.6,1.])
for mu,u in (('s',None),('s','min'),('d','h')):
    m=model(mu); r=aquakin.BatchReactor(m,m.default_conditions()); f=aquakin.load_calibration(f'saved060/fit_{mu}_{u}'); kd=float(f.params[0])*S['d']/S[mu]; want=10*np.exp(-kd*days)
    for lab,t in (('times in fit unit',days*S['d']/S[u or mu]),('times in model unit',days*S['d']/S[mu])):
        print('saved by 0.6.0, model',mu,'fit',u,lab,np.max(np.abs(f.predictive_band(r,jnp.array([10.]),t,n_draw=9).median[:,0]/want-1)))
