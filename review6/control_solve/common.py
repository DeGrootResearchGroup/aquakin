"""Shared: a tiny model with closed forms and an independent stream/tank audit."""
import os, sys, warnings
sys.path.insert(0, "/home/user/aquakin")
import aquakin, jax, numpy as np, jax.numpy as jnp
from aquakin.plant import *
YAML = """
model:
  name: ab
  version: "1.0"
  description: "A->B first order, S inert tracer, D dosed inert."
  references: []
species:
  - {name: A, description: r, units: g/m3, default_concentration: 0.0}
  - {name: B, description: p, units: g/m3, default_concentration: 0.0}
  - {name: S, description: tracer, units: g/m3, default_concentration: 0.0}
  - {name: D, description: dosed, units: g/m3, default_concentration: 0.0}
conditions:
  - {name: T, description: t, units: K, default: 293.15}
reactions:
  - name: r
    description: d
    rate: "k * [A]"
    parameters:
      k: {value: 2.0, units: "d-1", bounds: [1.0e-3, 100.0]}
    stoichiometry: {A: -1, B: +1}
"""
def model():
    import tempfile
    p = os.path.join(tempfile.mkdtemp(), "ab.yaml"); open(p, "w").write(YAML)
    return aquakin.load_model_from_file(p)
def cstr(n, m, V, ports=("in",)):
    return CSTRUnit(n, m, volume=V, input_port_names=list(ports), conditions={"T": 293.15})

def audit(plant, sol, params=None, tol=1e-6, verbose=True):
    """Every unit at every saved time: flow and mass in == out for stateless units (dose added),
    equality of the CSTR rhs with a hand balance. Streams from plant.stream; balances by hand."""
    ts = np.asarray(sol.t); worst = {}
    st = {}
    for n, u in plant.units.items():
        for p in u.output_ports:
            s = plant.stream(sol, f"{n}.{p}"); st[(n, p)] = (np.asarray(s.Q), np.asarray(s.C))
    pf = sol.params
    from aquakin.plant.flow_setpoint import plant_influent_over_times
    for n in plant.influents:
        Q, C, _ = plant_influent_over_times(plant, n, ts, pf); st[(None, n)] = (np.asarray(Q), np.asarray(C))
    sv = {k: np.asarray(v) for k, v in jax.vmap(lambda t, y: plant.signals_at(t, y, pf))(jnp.asarray(ts), sol.state).items()}; sig = [{k: v[i] for k, v in sv.items()} for i in range(len(ts))]
    dy = jax.vmap(lambda t, y: plant._rhs(t, y, pf))(jnp.asarray(ts), sol.state)
    for n, u in plant.units.items():
        ins = [(c.from_unit, c.from_port) for c in plant.connections if c.to_unit == n]
        if not ins or not u.output_ports: continue
        Qi = sum(st[k][0] for k in ins); Mi = sum(st[k][0][:, None]*st[k][1] for k in ins)
        Qo = sum(st[(n, p)][0] for p in u.output_ports); Mo = sum(st[(n, p)][0][:, None]*st[(n, p)][1] for p in u.output_ports)
        if isinstance(u, DosingUnit):
            q = np.array([float(u.flow) if u.flow is not None else float(s[u.required_signals[0]])*u.gain for s in sig])
            Qi = Qi + q; Mi = Mi + q[:, None]*np.asarray(u.reagent.composition)
        if isinstance(u, CSTRUnit):
            idx = plant._state_layout[n][0]; C = np.asarray(sol.state[:, idx:idx+u.model.n_species])
            k = float(pf[plant.parameter_index("ab.r.k")]) if u.model.name == "ab" else None
            if k is None: worst[n] = (abs(Qi-Qo).max()/abs(Qi).max(), 0.); continue
            r = np.zeros_like(C); r[:, 0] = -k*C[:, 0]; r[:, 1] = k*C[:, 0]
            hand = (Mi - Qi[:, None]*C)/u.volume + r
            got = np.asarray(dy[:, idx:idx+u.model.n_species])
            worst[n] = (abs(Qi-Qo).max()/abs(Qi).max(), abs(hand-got).max()/max(abs(hand).max(), 1e-12))
        elif u.initial_state().size == 0:
            worst[n] = (abs(Qi-Qo).max()/max(abs(Qi).max(), 1e-12), abs(Mi-Mo).max()/max(abs(Mi).max(), 1e-12))
        else: worst[n] = ("state", "state")
    neg = {k: float(v[0].min()) for k, v in st.items() if v[0].min() < -1e-9}
    if verbose:
        print("  audit (flow err, mass err):", {n: tuple(f"{x:.1e}" if not isinstance(x, str) else x for x in w) for n, w in worst.items()}, "NEG" if neg else "", neg or "")
    return st, sig
