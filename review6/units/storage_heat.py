"""StorageTank under HeatBalanceTemperature: the tank is part full, its level follows inflow - release.
RIGHT: well mixed liquid, d(VT)/dt = Qin Tin - Qout T  ->  V(t) dT/dt = Qin (Tin - T), integrated in closed form for constant V (Qin=Qout)."""
from common import *
m=tiny(0.,0.)
def run(frac,Qin,Qout,cap=1000.):
    p=Plant("p",time_unit="d",temperature_model=ap.HeatBalanceTemperature()) if False else Plant("p",time_unit="d")
    p.set_temperature_model(ap.HeatBalanceTemperature())
    p.add_unit(StorageTank("st",m,volume=cap,output_flow=Qout,initial_fraction=frac))
    p.add_influent("in",InfluentExpression(m,Q=Qin,composition={"A":100.},T="283.15+10*step(t-1)"),to="st.in")
    t=jnp.linspace(0,20,20001); s=p.solve((0.,20.),t_eval=t); o=p.stream(s,"st.out"); T=np.asarray(o.T); V=p.states_by_unit(s.state)["st"][:,-1] if False else np.asarray(s.state)[:,5]
    i0=1000
    for i in (1200,1500,2000):
        tt=float(t[i])-1; V0=float(V[i0])
        r=293.15-(293.15-T[i0])*np.exp(-Qin*tt/V0)
        print(f"level {frac} (V={V0:.0f}, end {V[i]:.0f}) t={tt:.2f} d after the step: GOT T {T[i]:.2f}  RIGHT {r:.2f}")
run(0.2,200.,200.)
run(0.5,500.,500.)
print("--- full tank, most of the feed bypassed")
p=Plant("p",time_unit="d"); m=tiny(0.,0.); p.set_temperature_model(ap.HeatBalanceTemperature())
p.add_unit(StorageTank("st",m,volume=1000.,output_flow=100.,initial_fraction=.95))
p.add_influent("in",InfluentExpression(m,Q=2000.,composition={"A":100.},T="283.15+10*step(t-1)"),to="st.in")
t=jnp.linspace(0,3,3001); s=p.solve((0.,3.),t_eval=t); b=p.stream(s,"st.bypass");o=p.stream(s,"st.out")
print("just after a 10 K feed step: bypass Q",float(b.Q[1005]),"GOT bypass T",float(b.T[1005]),"RIGHT 293.15 (the bypass carries the feed; its C is the feed's)", "tank T GOT",float(b.T[1500]))
