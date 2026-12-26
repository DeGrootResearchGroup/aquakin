from common import *
p=P()
s=r.solve(C0(),(0,120.),t,params=p,time_unit="min")
print("area data",np.trapezoid(our,t/60))
print("SO range",s.C_named("SO").min(),s.C_named("SO").max())
print("default", [round(float(our_fn(c,p)),2) for c in s.C[::5]]); print("SS",s.C_named("SS")[::5])
f=aquakin.calibrate(r,C0(),our,t,["muH","KS","Y_H"],observation_fn=our_fn,time_unit="min",loss="nll",sigma=0.6,initial_params=p)
print(f)
print(f.converged,f.message,f.params_named,f.params_named_std,f.at_bound,f.loss)
