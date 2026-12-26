import sys; sys.argv=["x"]; exec(open("edit.py").read().split("for kind in sys.argv")[0])
m=model(); p=m.default_parameters(); k=float(p[0]); K=kw()
r=PlugFlowReactor(m,cond(),n_points=5,length=2.,velocity=.5,**K); r.solve(C0,params=p); r.length=1.; r.solve(C0,params=p)
n=PlugFlowReactor(m,cond(),n_points=5,length=1.,velocity=.5,**K); print("new pfr L=1 after an edit elsewhere: GOT",float(n.solve(C0,params=p).C[-1,0]),"RIGHT",float(np.exp(-k*2)))
r=PlugFlowReactor(m,cond(4),n_points=5,length=2.,velocity=.5,**K); r.conditions=cond(); r.solve(C0,params=p)
n=PlugFlowReactor(m,cond(),n_points=5,length=2.,velocity=.5,**K); print("after uniform conditions on a profile reactor: GOT",float(n.solve(C0,params=p).C[-1,0]),"RIGHT",float(np.exp(-k*4)))
for q in(copy.copy,copy.deepcopy):
    r=PlugFlowReactor(m,cond(),n_points=5,length=2.,velocity=.5,**K); r.solve(C0,params=p); c=q(r); c.length=1.; a=float(c.solve(C0,params=p).C[-1,0]); b=float(r.solve(C0,params=p).C[-1,0]); print(q.__name__,"edited copy GOT",a,"RIGHT",float(np.exp(-k*2)),"; original GOT",b,"RIGHT",float(np.exp(-k*4)))
t=jnp.linspace(.5,3.,5); R=BatchReactor(m,cond(),**K); obs=R.solve(C0,(0.,3.),t,params=p).C[:,:1]
try: f=aquakin.calibrate(R,C0,obs,t,observed_species=["A"],free_params=[m.parameters[0]] if not isinstance(m.parameters,dict) else list(m.parameters)[:1]); print("calibrate",np.asarray(f.params),"RIGHT",np.asarray(p))
except Exception as e: print("calibrate",type(e).__name__,str(e)[:200])
D=DispersedFlowReactor(m,cond(),AG(2.,6),.5,dispersion=.1,inlet={"A":1.,"B":0.},**K)
for f in ("with_inlet_clock",): 
    try: print(f,float(getattr(D,f)("s").solve(jnp.zeros(2),(0.,3.),TE,params=p).C.ravel()[-2]))
    except Exception as e: print(f,type(e).__name__,str(e)[:150])
