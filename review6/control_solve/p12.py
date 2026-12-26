"""Shared sensor + shared controller + SBR/MBR/delay as sensed units; DO loop with two tanks at gains; alpha; Kla sat; asm1. Hand check of SO balance and PI state."""
from common import *
from aquakin import Aeration
m = aquakin.load_model("asm1"); i = m.species_index
p = Plant("p", time_unit="d")
p.add_unit(MixerUnit("mix", ["f", "ir"], m))
A = lambda **k: Aeration(do_setpoint=2.0, sensor="t2", controller="do", kla_max=300., **k)
p.add_unit(CSTRUnit("t1", m, volume=500., input_port_names=["in"], conditions={"T": 293.15}, aeration=A(gain=1.0)))
p.add_unit(CSTRUnit("t2", m, volume=500., input_port_names=["in"], conditions={"T": 293.15}, aeration=A(gain=.5)))
p.add_unit(DosingUnit("dc", Reagent.from_species(m, SS=4e5), setpoint=3., measured_species="SNO", sensor="t2", Kp=-1., flow_max=2.))
p.add_unit(SetpointSplitter("sp", m, {}, remainder_port="o", flow_signals={"ir": "q"}))
p.add_unit(ExpressionController("c", model=m, signal_name="q", law="clip(1000*[SNO],0,20000)"))
p.add_influent("f", aquakin.plant.influent.InfluentExpression(m, Q="1500+1000*sin(2*pi*t)", composition={"SS": 100., "XB_H": 800., "XB_A": 40., "SNH": 30., "SALK": 10.}), to="mix.f")
for a, b in [("mix","dc"),("dc","t1"),("t1","t2"),("t2","sp"),("sp.ir","mix.ir"),("t2","c.measured")]: p.connect(a, b)
s = p.solve((0., 2.), t_eval=jnp.linspace(0, 2., 201), rtol=1e-8); st, sig = audit(p, s)
sat = 8.0; import itertools
kla = np.array([g["_aer_do_kla"] for g in sig]) if "_aer_do_kla" in sig[0] else None; print(sig[0].keys())

t = float(s.t[100]); y = s.state[100]; nm = p.states_by_unit(y)
d = p.states_by_unit(p.derivative(y, t=t)); cs = {"t1": 1.0, "t2": .5}
q = Plant("q", time_unit="d")
for n in cs:
    q.add_unit(CSTRUnit(n, m, volume=500., input_port_names=["in"], conditions={"T": 293.15}, aeration=Aeration(kla=cs[n]*float(kla[100]))))
S1 = {k: (float(st[k][0][100]), st[k][1][100]) for k in (("dc", "out"), ("t1", "out"))}
for n, k in (("t1", ("dc", "out")), ("t2", ("t1", "out"))):
    q.add_influent("i"+n, aquakin.plant.influent.InfluentSeries.constant(m, {sp: float(v) for sp, v in zip(m.species, S1[k][1])}, Q=S1[k][0]), to=n+".in")
q.initial_state(); yq = jnp.concatenate([nm[n] for n in q._state_layout if n in nm]); dq = q.states_by_unit(q.derivative(yq))
for n in cs: print(n, "closed vs same open-loop kLa: max diff", float(abs(d[n]-dq[n]).max()), "of", float(abs(d[n]).max()))
print("SO t2 end", float(p.stream(s, "t2.out").C_named("SO")[-1]), "SNO", float(p.stream(s, "t2.out").C_named("SNO")[-1]), "dose", sig[-1], "kla range", kla.min(), kla.max())
