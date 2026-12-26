"""Intermittent primary sludge pumping (f_PS expression that is 0 between pumpings).
RIGHT: conservation by hand. Influent solids in = solids out by both outlets + change held.
"""
from common import *
m=tiny(k=0.0,kh=0.0)
def run(f_PS):
    p=Plant("p",time_unit="d")
    pc=PrimaryClarifier("pc",m,volume=900.0,f_PS=f_PS,settling_species=("X",))
    p.add_unit(pc)
    p.add_influent("in",InfluentSeries.constant(m,{"A":100.,"X":200.},Q=20000.0),to="pc.inlet")
    t=jnp.linspace(0,2,4001)
    s=p.solve((0.,2.),t_eval=t)
    e=s.stream("pc.effluent") if hasattr(s,"stream") else p.stream(s,"pc.effluent"); u=p.stream(s,"pc.underflow")
    tr=lambda st: np.trapezoid(np.asarray(st.Q)*np.asarray(st.C)[:,2],np.asarray(st.t))
    X=np.asarray(s.state)[:,2]
    held=900*(X[-1]-X[0])
    print("f_PS",f_PS,"in",20000*200*2,"GOT out",tr(e)+tr(u),"held",held,"RIGHT out",20000*200*2-held, "eff X mean",np.asarray(e.C)[:,2].mean(), "sludge t",tr(u)/1e3)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); b=p.mass_balance(s); print(b.summary() if hasattr(b,"summary") else b)
run(0.007)
run("0.014*(1-step(t-1))")  # the sludge pump is off for the second day
