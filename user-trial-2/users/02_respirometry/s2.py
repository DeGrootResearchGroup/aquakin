from common import *
import sys
gn=aquakin.LaplaceConfig(method="gauss_newton",include_ic=True)
def fit(name,free,p,S=60.,X=310.,ic=None,**o):
    f=aquakin.calibrate(r,C0(S,X),our,t,free,observation_fn=our_fn,time_unit="min",loss="nll",sigma=0.6,initial_params=p,
      optimizer=aquakin.OptimizerConfig(n_starts=4,**o),laplace=gn if ic else True,free_ic=aquakin.FreeICConfig(ic,bounds=(1,2000)) if ic else None)
    print("\n##",name,f.converged,"chi2=%.2f"%(2*(f.loss-len(our)*np.log(.6))))
    print({k:(round(v,3),round(f.params_named_std[k],3)) for k,v in f.params_named.items()},f.ic_named,f.ic_named_std,f.at_bound)
    return f
F=["muH","KS","Y_H"]
wb=dict(use_model_bounds=False)
fit("kh=0",F,P(kh=0.))
fit("kh=0 bH=0",F,P(kh=0.,bH=0.))
fit("kh=0, wide",F,P(kh=0.),**wb)
for S in (50.,70.,120.): fit(f"kh=0 S0={S}",F,P(kh=0.),S=S,**wb)
for X in (250.,370.): fit(f"kh=0 X0={X}",F,P(kh=0.),X=X,**wb)
f=fit("free SS XB_H",F,P(kh=0.),ic=["SS","XB_H"],**wb)
rep=aquakin.identifiability(f); print(rep)
f=fit("Y=.67, free SS XB_H",F[:2],P(kh=0.),ic=["SS","XB_H"],**wb)
fit("Y=.67, free SS",F[:2],P(kh=0.),ic=["SS"],**wb)
