"""Temperature round controlled recycles (algebraic, heat balance): hand mixing; and an SBR fed by a controlled recycle."""
from common import *
from aquakin.plant.influent import InfluentExpression, InfluentSeries
import p1
m = p1.m
def T_audit(p, s):
    T = {}; Q = {}
    for n, u in p.units.items():
        for q in u.output_ports: x = p.stream(s, f"{n}.{q}"); T[(n, q)] = np.asarray(x.T); Q[(n, q)] = np.asarray(x.Q)
    ts = np.asarray(s.t)
    from aquakin.plant.flow_setpoint import plant_influent_over_times
    for n in p.influents: a, _, b = plant_influent_over_times(p, n, ts, s.params); T[(None, n)] = np.asarray(b); Q[(None, n)] = np.asarray(a)
    e = {}
    for n, u in p.units.items():
        ins = [(c.from_unit, c.from_port) for c in p.connections if c.to_unit == n]
        if not ins or not u.output_ports: continue
        h = sum(Q[k]*T[k] for k in ins)/sum(Q[k] for k in ins); e[n] = float(max(abs(T[(n, q)]-h).max() for q in u.output_ports))
    return e
for tol in (1e-8, None):
  for heat in (False, True):
    p = p1.build(tol); p.influents["feed"].T = "288+8*sin(3*t)"
    if heat:
        from aquakin.plant import HeatBalanceTemperature; p.set_temperature_model(HeatBalanceTemperature())
    s = p.solve((0., 2.), t_eval=jnp.linspace(0, 2., 81), rtol=1e-8); print("tol", tol, "heat", heat, "T errors by unit (tanks differ under heat balance)", {k: f"{v:.1e}" for k, v in T_audit(p, s).items()})
    if heat:
        i, n = p._temperature_block; d = np.asarray(jax.vmap(lambda t, y: p._rhs(t, y, s.params))(s.t, s.state))[:, i:i+n]; y = np.asarray(s.state)[:, i:i+n]
        Qm, Tm = [np.asarray(getattr(p.stream(s, "mix.out"), a)) for a in "QT"]; Q1 = np.asarray(p.stream(s, "t1.out").Q)
        print("   units", p._temperature_units, "tank1 dT GOT-RIGHT", abs(d[:, 0]-Qm/100.*(Tm-y[:, 0])).max(), "tank2", abs(d[:, 1]-Q1/200.*(y[:, 0]-y[:, 1])).max())
