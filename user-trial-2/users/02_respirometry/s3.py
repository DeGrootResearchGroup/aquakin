from common import *
import time,pickle
gn=aquakin.LaplaceConfig(method="gauss_newton",include_ic=True)
kw=dict(observation_fn=our_fn,time_unit="min",loss="nll",sigma=0.6,laplace=gn)
wide=aquakin.OptimizerConfig(use_model_bounds=False)
p=P(kh=0.,muH=4.4,KS=20.)
T=time.time()
# both of Ravi's estimates as 20 % priors, everything free
f=aquakin.calibrate(r,C0(60,310),our,t,["muH","KS","Y_H"],initial_params=p,optimizer=wide,
   free_ic=aquakin.FreeICConfig(["SS","XB_H"],bounds=(1,2000),prior_log_std=0.2),**kw)
print("priors 20% on S0,X0:",f.params_named,f.params_named_std,f.ic_named,f.ic_named_std,"loss",f.loss)
print(f.joint_names); c=np.array(f.joint_cov);s=np.sqrt(np.diag(c));print(np.round(c/np.outer(s,s),2)); print(f.intervals(),time.time()-T)
# reduced: Y fixed
g=aquakin.calibrate(r,C0(119,302),our,t,["muH","KS"],initial_params=p,optimizer=wide,
   free_ic=aquakin.FreeICConfig(["SS","XB_H"],bounds=(1,2000)),**kw)
print(g.params_named,g.params_named_std,g.ic_named,g.joint_names); c=np.array(g.joint_cov);s=np.sqrt(np.diag(c));print(np.round(c/np.outer(s,s),2)); print(g.intervals(),time.time()-T)
S=aquakin.sample_posterior(g,r)
print("MCMC",S.r_hat,S.ess_bulk,S.acceptance_rate,time.time()-T)
print([a for a in dir(S) if a[0]!="_"])
np.savez("mcmc.npz",**{k:np.asarray(v) for k,v in S.params_named.items()},**({k+"_ic":np.asarray(v) for k,v in S.ic_named[0].items()} if hasattr(S,"ic_named") and S.ic_named else {}))
