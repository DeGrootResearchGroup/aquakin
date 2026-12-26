import sys; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/derivs")
from harness import *; warnings.simplefilter("ignore")
from aquakin.plant import *
m=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/simple_model.yaml'); K="simple_decay.A_to_B.k"
p=Plant("p",time_unit="s"); p.add_unit(CSTRUnit(name="t",model=m,volume=100.,input_port_names=["in"],conditions={"T":293.15})); p.add_influent("f",m.influent({"A":1.},Q=10.),to="t.in")
y0=p.initial_state().at[0].set(2.); to=np.array([1.,2.,8.])
f=lambda k:.1/(.1+k)+(2-.1/(.1+k))*np.exp(-(.1+k)*to); J=(f(.1+1e-6)-f(.1-1e-6))/2e-6/.01
print("RIGHT std k",1/np.sqrt(J@J), "in log k", 10/np.sqrt(J@J))
for off in (0.,.01):
  D=f(.1)+off*np.array([1,-1,.5])
  for kw in ({},{"priors":None},{"priors":{}}):
    try:
        r=p.calibrate(D[:,None],to,[K],observables=[("t",["A"])],loss="nll",sigma=.01,laplace=True,y0=y0,**kw); print(off,kw,r.params_named,"std",r.params_named_std)
    except Exception as e: print(kw,type(e).__name__,str(e)[:200])
print("fisher",plant_fisher_information(p,[("t",["A"])],jnp.asarray(to),[K],sigma=.01,y0=y0).std())
print(m.parameters if hasattr(m,'parameters') else ''); 
