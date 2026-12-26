"""Finding 8: a tank pumped down. Water by hand: V(t)=max(500-1000 t, 0) (in 1000, demand 2000, no lower level).
Tracer by hand: at V~0 the outflow is the inflow, so the release concentration is the feed's."""
import sys; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/units")
from common import *
m=tiny(0.,0.)
def run(ef,Q,T=3.,A="100+50*sin(2*pi*t)",qo=2000.):
    p=Plant("p",time_unit="d"); p.add_unit(StorageTank("st",m,volume=1000.,output_flow=qo,empty_fraction=ef,initial_fraction=.5))
    p.add_influent("in",InfluentExpression(Q=Q,composition={"A":A,"X":200.},model=m),to="st.in")
    t=jnp.linspace(0,T,int(T*4000)+1)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: s=p.solve((0.,T),t_eval=t)
        except Exception as e: print("ef",ef,"Q",Q,type(e).__name__,str(e)[:100]); return
    V=np.asarray(s.state)[:,-1]; o=p.stream(s,"st.out"); f=p.influents["in"]
    Ci=np.array([float(f.at(float(x)).C[0]) for x in t[-400::40]]); co=np.asarray(o.C)[-400::40,0]
    qi=np.asarray(jax.vmap(lambda x:f.at(x).Q)(t)); 
    print(f"ef {ef} Q {Q}: Vmin {V.min():.4g} Vend {V[-1]:.4g}; water out {np.trapezoid(np.asarray(o.Q),t):.2f} most possible {500+np.trapezoid(qi,t):.2f}; end |C_out-C_in| max {abs(Ci-co).max():.3g}; warnings {[str(x.message)[:60] for x in w]} check {p.check().ok}")
for ef in(0.1,0.,.005): run(ef,1000.); run(ef,"1000*(1-step(t-0.5))"); run(ef,"1000*(1-step(t-0.5))+1000*step(t-1.5)")
run(0.,"1000*(1-step(t-0.5))",A="100")
