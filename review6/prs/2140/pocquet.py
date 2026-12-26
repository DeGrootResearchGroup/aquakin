"""chi2/(N-p) of the recorded Pocquet NO/N2O calibration: residuals at the recorded values, plain solve."""
import warnings; warnings.simplefilter("ignore")
import numpy as np, jax.numpy as jnp, aquakin
from tests.validation import test_asmn_n2o_pocquet_batch as B
print(aquakin.__file__)
for mn,vals in B.NO_CALIBRATION.items():
    m=aquakin.load_model(mn); plant,y0,starts=B.table1_plant(m,B.MODELS[mn]); obs,sg=B.table1_observations(m,starts)
    def res(x):
        params=plant.parameter_values({f"{mn}.{k}":v for k,v in zip(vals,x)}); s=plant.solve((0,B.T_END),t_eval=jnp.asarray([B.T_END]),y0=y0,params=params,rtol=1e-8,atol=1e-10); n=B.nitrogen_contents(m); r=[]
        for k in range(1,7):
            e=np.array([float(s.C_named(f"run{k}",q)[-1]) for q in m.species]); r+=[e[m.species.index("SN2O")]]
            r+=[float(n@e)]
        r=(np.array(r)-obs[0])/sg[0]; return r[np.isfinite(r)]
    x=np.array([v for v,_ in vals.values()]); r=res(x); J=[]
    for i in range(2):
        d=np.zeros(2); d[i]=1e-3*x[i]; J.append((res(x+d)-res(x-d))/(2*d[i]))
    J=np.array(J).T; sd=np.sqrt(np.diag(np.linalg.inv(J.T@J))); f=np.sqrt(r@r/(r.size-2)); print(mn,"N",r.size,"factor %.2f"%f,"sd",sd,"recorded",[s for _,s in vals.values()],"widened",sd*f,"r",r.round(1),flush=True)
