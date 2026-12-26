"""Finding 4 by hand at one instant: tank steady at the feed, so solids load in must equal load out. n_X from the unit's published formula by hand."""
import sys; sys.path.insert(0,"/tmp/claude-0/s/258095737608/scratchpad/r6/units")
from common import *
m=tiny(0.,0.); hrt=900/(20000+1e-3)*1440; nx=.65*(2.88*.85-.118)*(1.45+6.15*np.log(hrt))/.85/100; print("removal by hand",nx)
for f in("0.007","0.007*(1-step(t-1))","1e-6+0.007*(1-step(t-1))","0.014*(1-step(mod(t,1/24)-1/48))"):
    p=Plant("p",time_unit="d"); p.add_unit(PrimaryClarifier("pc",m,volume=900.,f_PS=f,settling_species=("X",))); p.add_influent("in",InfluentSeries.constant(m,{"A":100.,"X":200.},Q=20000.),to="pc.inlet")
    t=jnp.linspace(0,2,9601)+1e-9
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); s=p.solve((0.,2.1),t_eval=t); mb=p.mass_balance(s)
    e=p.stream(s,"pc.effluent"); u=p.stream(s,"pc.underflow"); L=np.asarray(e.Q)*np.asarray(e.C)[:,2]+np.asarray(u.Q)*np.asarray(u.C)[:,2]
    i=-300; print(f,"check",p.check().ok,"warn",[str(x.message)[:80] for x in w],"| mean solids out/in",(L.mean())/4e6,"min",L.min()/4e6,"predicted min",1-nx,"max sludge X",np.asarray(u.C)[:,2].max(), "COD closed",mb["COD"].relative_imbalance)
