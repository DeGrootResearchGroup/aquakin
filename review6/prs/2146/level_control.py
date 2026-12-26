"""Alone: a 50 m3 tank, full level 45, level controller set to hold 44.75 (0.895 of the volume), fed 10. RIGHT: the level never
reaches full, so nothing should go past the tank: everything leaves by `out`. (The controller releases bias+gain*(V-setpoint).)"""
from levels import *
for sp in (44.45,44.55,44.75,44.95):
    p=build(level_setpoint=sp,level_gain=2.,output_flow_bias=10.); t=np.linspace(0,60,6001); s=p.solve((0,60.),t_eval=jnp.asarray(t),rtol=1e-8,atol=1e-9)
    I=lambda k:np.trapezoid(np.asarray(s.stream(k).Q),t); z=p.steady_state(); q=p.outputs_at(0.,z.state); V=np.asarray(s.unit_state("store"))[:,2]
    print(f"setpoint {sp}: highest level {V.max():.3f}; released {I('store.out'):.2f}, bypassed {I('store.bypass'):.2f}; steady: level {float(p.named_state(z.state)['store']['V']):.4f} out {float(q['store','out'].Q):.3f} bypass {float(q['store','bypass'].Q):.3f}")
    for d in (-1e-6,1e-6):
        y=p.state_from_named({"store":{"A":1.,"B":2.,"V":sp+d}}); q=p.outputs_at(0.,y); print(f"      level {d:+.0e} from the setpoint: out {float(q['store','out'].Q):.4f} bypass {float(q['store','bypass'].Q):.4f}")
