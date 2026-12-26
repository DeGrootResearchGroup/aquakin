"""Forward sensitivity of a plant with an SBR steps over whole phases: solve() lands on every phase
switch (cycle_events), solve_sensitivity() does not, so after a long quiet react its step jumps the
decant. Its own state trajectory (ys) then disagrees with solve() by 50 m3 of a 100 m3 tank.
Volumes in closed form (storage-fed, never short): V falls 10*5 = 50 m3 in each decant and rises 50 in
each fill; at the end of cycle 1 V = 45+50-50 = 45 -> less what the holding volume could not give.
RIGHT = conservation: V after each cycle from piecewise-constant flows integrated by hand (Euler on the
phase table, exact because the volume right-hand side is piecewise linear), = solve(); dV/d(decant) by FD.
"""
from harness import *; warnings.simplefilter("ignore")
from aquakin.plant import *
from aquakin.plant import SBRPhase
from aquakin.plant.influent import InfluentExpression
m=aquakin.load_model_from_file('/home/user/aquakin/tests/fixtures/sbr_decay_model.yaml')
P=1440.  # a daily cycle, in the model's seconds read as minutes: 5 fill, 1388 react, 40 settle, 5 decant
ph=[SBRPhase("fill",5.,feed=True),SBRPhase("react",1388.,mixed=True),SBRPhase("settle",40.,settle=True),SBRPhase("decant",5.,decant=True),SBRPhase("idle",2.)]
pl=Plant("s",time_unit="s")
pl.add_unit(SBRUnit("sbr",m,ph,full_volume=100.,feed_flow=8.,decant_flow=8.,settling=InterfaceSettling(v_settle=2.,area=10.,remix_rate=1.),particulate_species=["B"],initial_fraction=.5,conditions={"T":293.15},feed="storage",storage_volume=100.))
pl.add_influent("f",m.influent({"A":1.},Q=40./P),to="sbr.feed")
te=jnp.asarray([P,2*P,3*P]); n=["sbr.decant_flow"]; vi=m.n_species
print("RIGHT V (each fill +40, each decant -40, storage never short): [50 50 50];  solve():",np.round(np.asarray(pl.solve((0.,3*P),t_eval=te).state[:,vi]),3))
ts,ys,S=pl.solve_sensitivity(None,n,t_span=(0.,3*P),t_eval=te)
print("GOT   V from solve_sensitivity:",np.round(np.asarray(ys[:,vi]),3))
f=lambda s:s.state[:,vi]
print("RIGHT dV/d(decant_flow) = -5 per decant done: [-5 -10 -15]")
print("GOT   dynamic_sensitivity(mode='forward'):",np.round(np.asarray(pl.dynamic_sensitivity(output_fn=f,t_span=(0.,3*P),t_eval=te,wrt=n,mode="forward")).ravel(),3))
