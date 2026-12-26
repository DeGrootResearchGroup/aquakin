from common import *
import time
T=time.time()
pr=aquakin.profile_likelihood(r,C0(119.4,301.7),our,t,["muH","KS"],grid=np.array([2.,2.5,3.,3.5,4.4,5.5,7.,9.]),profile_param="muH",
  observation_fn=our_fn,time_unit="min",sigma=0.6,initial_params=P(kh=0.,muH=4.4,KS=21.),
  free_ic=aquakin.FreeICConfig(["SS","XB_H"],bounds=(1,2000)),optimizer=aquakin.OptimizerConfig(n_starts=1,use_model_bounds=False))
print(pr.ci,pr.mle,pr.delta,time.time()-T); print([a for a in dir(pr) if a[0]!='_']); print(pr)
