"""predictive_band after a fit in minutes, on a model per day: at which t_eval does the band match the fitted curve?"""
import warnings; warnings.simplefilter("ignore")
import numpy as np, jax.numpy as jnp, aquakin
from aquakin.plant import *
A=aquakin.load_model("asm1"); R=aquakin.BatchReactor(A,A.default_conditions()); C0=A.default_concentrations(); tm=jnp.array([200.,600.,1200.])
y=R.solve(C0,t_span=(0.,1.),t_eval=tm/1440).C_named("SNH")
f=aquakin.calibrate(R,C0,y*jnp.array([1.01,.99,1.01]),tm,["muH"],observed_species=["SNH"],time_unit="min",loss="nll",sigma=.1,priors=None)
print("0.6.0" if "pkg060" in aquakin.__file__ else "main","curve",np.round(np.asarray(y),2))
for n,t in (("minutes",tm),("days",tm/1440)):
    b=f.predictive_band(R,C0,t,n_draw=20); m=[k for k in ("median","mean","center","best","y") if hasattr(b,k)]; v=np.asarray(getattr(b,m[0])) if m else None; print("  t_eval in",n,m[:1],None if v is None else np.round(v[:, A.species_index["SNH"]] if v.ndim==2 and v.shape[1]>1 else np.ravel(v),2))
g=TakacsClarifier("c",aquakin.load_model("asm2d"),area=1500.,height=4.,underflow_Q=100.,particulate_species=["XI","XS","XH","XTSS"])
