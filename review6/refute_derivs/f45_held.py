"""4: what uses the impossible steady storage volume. 5: fix trial (solve the IFT on the rows of J that are not all zero).
t (100 m3, A->B k=.1, Q=10) -> storage 50 m3 (default release 0). RIGHT: V=45; A=.5; dA/dk=-2.5; from V=45 a release of 30
(net -20) reaches the empty level 5 at t=2.0; tank still delivers 30 until then: volume delivered by t=10 = 45-5(+band)+100."""
import sys; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/derivs")
from harness import *; warnings.simplefilter("always")
from aquakin.plant import *
m=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/simple_model.yaml')
def mk(q=0.):
    p=Plant("p",time_unit="s"); p.add_unit(CSTRUnit(name="t",model=m,volume=100.,input_port_names=["in"],conditions={"T":293.15})); p.add_unit(StorageTank("s",m,volume=50.,output_flow=q)); p.connect("t.out","s.in"); p.add_influent("f",m.influent({"A":1.},Q=10.),to="t.in"); return p
p=mk(); s=p.steady_state(); print("steady",np.round(np.asarray(s.state),4),s.converged)
try: s2=p.run_to_steady_state(); print("run_to_steady V",float(s2.state[-1]))
except Exception as e: print("run_to_steady",type(e).__name__,str(e)[:200])
print("compartment volume",p.units["s"].compartment_volumes(s.state[2:],None))
q2=p.parameter_values({"s.output_flow":30.}); te=jnp.linspace(0.,3.,301)
for lab,y in (("from steady",s.state),("RIGHT from V=45",s.state.at[-1].set(45.))):
    r=p.solve((0.,3.),t_eval=te,params=q2,y0=y); V=np.asarray(r.state[:,-1]); print(lab,"V0",V[0],"empty at t=",float(te[np.argmax(V<5.)]),"delivered by 3:",10*3-(V[-1]-V[0]))
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always"); r=p.solve((0.,5.),t_eval=jnp.linspace(0,5.,6),y0=s.state); print("dynamic warm start, V stays",np.asarray(r.state[:,-1])); print("warnings",[str(x.message)[:120] for x in w])
S,J=p.steady_state_sensitivity(output_fn=lambda y:y,wrt=["simple_decay.A_to_B.k"],state=s.state,return_jacobian=True); print("GOT",np.asarray(S).ravel()); J=np.asarray(J); k=J.any(1); print("live rows",k)
pp=p.default_parameters(); Jt=np.asarray(jax.jacfwd(lambda z:p.derivative(s.state,params=pp.at[0].set(z)))(pp[0]))
x=np.zeros(J.shape[0]); x[k]=np.linalg.solve(J[np.ix_(k,k)],-Jt[k]); print("FIX trial dy/dk",x,"RIGHT tank",-2.5,2.5)
