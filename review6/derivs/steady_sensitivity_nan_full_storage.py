"""steady_state_sensitivity is NaN for every output once a StorageTank is full or empty; jax.grad(steady_state) is right.
RIGHT: upstream tank A* = 0.1/(0.1+k), dA/dk = -0.1/(0.1+k)^2 = -2.5 at k=0.1. Also prints the held volume: a 50 m3 tank
fills to 0.9*50 = 45 m3 in solve(), but steady_state() reports 54 to 58 m3 as converged."""
from harness import *; warnings.simplefilter("ignore")
from aquakin.plant import *
m=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/simple_model.yaml')
def tk(n): return CSTRUnit(name=n,model=m,volume=100.,input_port_names=["in"],conditions={"T":293.15})
for q in (0.,7.,12.):
    p=Plant("p",time_unit="s"); p.add_unit(tk("t")); p.add_unit(StorageTank("s",m,volume=50.,output_flow=q)); p.connect("t.out","s.in"); p.add_influent("f",m.influent({"A":1.},Q=10.),to="t.in")
    s=p.steady_state(); print("release",q,"converged",s.converged,np.asarray(s.state),"resid",s.residual)
    k=["simple_decay.A_to_B.k"]
    for md in("forward","reverse"): print("  dA_tank/dk RIGHT -2.5  GOT",p.steady_state_sensitivity(output_fn=lambda y:y[:1],wrt=k,mode=md))
    try: print("  grad steady_state",jax.grad(lambda z:p.steady_state(p.default_parameters().at[0].set(z)).state[0])(0.1))
    except Exception as e: print("  grad",type(e).__name__,str(e)[:300])
    print("  V RIGHT (solve to t=2000)",float(p.solve((0.,2000.)).state[-1,-1]),"GOT",float(s.state[-1]))
