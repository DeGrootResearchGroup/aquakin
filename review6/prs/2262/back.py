exec(open("2262/l.py").read().split("f=np.asarray(p.derivative")[0])
k=[n for n in names if n.endswith("muA")][0]; i=p.parameter_index(k); K=dict(fallback=False,check_washout=False); r=p.steady_state(params=base.at[i].set(.2),**K); x=lambda r:(r.method,bool(r.converged),r.iterations,float(p.named_state(r.state)["tank5"]["XB_A"]))
print("washed out",x(r)); print("back, no fallback",x(p.steady_state(params=base,y0=r.state,**K))); t=time.time(); print("back, default",x(p.steady_state(params=base,y0=r.state)),f"{time.time()-t:.0f}s")
import warnings
with warnings.catch_warnings(record=True) as w:
  warnings.simplefilter("always"); z=p.steady_state(params=base,y0=r.state); print("back, warnings",[str(a.message)[:160] for a in w])
s=p.solve((0.,1000.),t_eval=jnp.array([50.,100.,200.,400.,1000.]),y0=r.state,params=base).state; print("back in time (50,100,200,400,1000 d) XB_A",[float(f"{float(p.named_state(a)['tank5']['XB_A']):.3g}") for a in s])
