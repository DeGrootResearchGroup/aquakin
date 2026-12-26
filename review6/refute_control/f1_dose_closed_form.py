"""F1 by a different route: one tank, denitrification r = k C N (N -1, C -2.86). Q=100, V=50, k=.05, N_in=20, reagent C=5000.
RIGHT dose for N=5: solved by hand from the two steady balances (scipy fsolve), no plant code.
Also: what the default gain does started above, and below, the setpoint; alkali (species the dose raises)."""
from rc import *
from scipy.optimize import fsolve
Y = """
model: {name: dn, version: "1.0", description: d, references: []}
species:
  - {name: N, description: nitrate, units: g/m3, default_concentration: 0.0}
  - {name: C, description: carbon, units: g/m3, default_concentration: 0.0}
conditions: [{name: T, description: t, units: K, default: 293.15}]
reactions:
  - name: r
    description: d
    rate: "k * [C] * [N]"
    parameters: {k: {value: 0.05, units: "m3/g/d", bounds: [1.0e-4, 10.0]}}
    stoichiometry: {N: -1, C: -2.86}
"""
f = os.path.join(tempfile.mkdtemp(), "dn.yaml"); open(f, "w").write(Y); m = aquakin.load_model_from_file(f)
Q, V, k, Nin, CR, SP = 100., 50., .05, 20., 5000., 5.
def bal(x):
    q, C = x; r = k*C*SP*V
    return [Q*Nin - (Q+q)*SP - r, q*CR - (Q+q)*C - 2.86*r]
q, C = fsolve(bal, [1., 5.]); print(f"RIGHT dose {q:.4f} m3/d, C {C:.3f}")
def plant(species="N", sp=SP, **kw):
    p = Plant("p", time_unit="d"); p.add_unit(DosingUnit("carbon", Reagent.from_species(m, C=CR), setpoint=sp, measured_species=species, sensor="tank", flow_max=10., **kw))
    p.add_unit(CSTRUnit("tank", m, volume=V, input_port_names=["in"], conditions={"T": 293.15}))
    p.add_influent("f", m.influent({"N": Nin}, Q=Q), to="carbon.in"); p.connect("carbon", "tank"); return p
def rep(lab, p, N0=0.):
    y0 = p.initial_state(); names = [(u, e) for u, es in p.state_names().items() for e in es]; y0 = y0.at[names.index(("tank", "N"))].set(N0)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always"); s = p.solve((0., 40.), y0=y0); r = p.steady_state(y0=y0)
    for l, y in (("dynamic", s.state[-1]), ("steady ", r.state)):
        print(f"{lab:26s} {l} dose {float(list(p.signals_at(0., y).values())[0]):.4f}  N {float(p.states_by_unit(y)['tank'][0]):.3f} C {float(p.states_by_unit(y)['tank'][1]):.2f} conv {r.converged} warn {len(w)}")
rep("default Kp, N starts at 0", plant()); rep("default Kp, N starts at 20", plant(), 20.)
rep("Kp=-1, N starts at 0", plant(Kp=-1.)); rep("Kp=-1, N starts at 20", plant(Kp=-1.), 20.)
rep("default Kp, controls C=30", plant("C", 30.))
soft = dict(Ti=1., Tt=.5)
rep("Kp=-0.2 soft, N0=20", plant(Kp=-.2, **soft), 20.); rep("Kp=+0.2 soft, N0=20", plant(Kp=.2, **soft), 20.)
