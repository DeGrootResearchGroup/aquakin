"""Reverse-mode gradient of a plant whose recycle pump is off at the start and on later.

RIGHT: central finite differences of the plain forward solve (two steps, tight rtol), and the same
gradient with colored_jacobian=False. GOT: jax.grad with the coloured backward Jacobian
(on by default from 50 states; the tiny plant asks for it with colored_jacobian=True).
Plant: feed -> mix -> t1 -> t2 -> t3 -> splitter (pump back to mix, schedule '900*step(t-5)') -> out."""
from common import *
from aquakin import IntegratorConfig
def build(m, pump):
    p = Plant("p", time_unit="d")
    p.add_unit(MixerUnit("mix", ["f", "ir"], m))
    for n in ("t1", "t2", "t3"): p.add_unit(cstr(n, m, 200.))
    p.add_unit(SetpointSplitter("sp", m, {"ir": pump}, remainder_port="out") if not pump.startswith("sig") else
               SetpointSplitter("sp", m, {}, remainder_port="out", flow_signals={"ir": "q"}))
    if pump.startswith("sig"): p.add_unit(ExpressionController("c", signal_name="q", law=pump[3:]))
    p.add_influent("feed", aquakin.plant.influent.InfluentSeries.constant(m, {"A": 100.}, Q=300.), to="mix.f")
    for a, b in [("mix","t1"),("t1","t2"),("t2","t3"),("t3","sp"),("sp.ir","mix.ir")]: p.connect(a, b)
    return p
if __name__ == "__main__":
    m = model()
    for pump in ("900*step(t-5)", "sig900*step(t-5)"):
        p = build(m, pump); p.initial_state(); P0 = p.default_parameters(); k = p.parameter_index("ab.r.k"); ia = p._state_layout["t1"][0]
        def f(kv, tight=None, col=False):
            s = p.solve(t_span=(0., 6.), params=P0.at[k].set(kv), rtol=1e-8, integrator=IntegratorConfig(colored_jacobian=col))
            return s.state[-1][ia]
        fd = [float(f(2.+h)-f(2.-h))/(2*h) for h in (1e-2, 1e-3)]
        g = {c: float(jax.grad(lambda kv: f(kv, col=c))(2.)) for c in (True, False)}
        S = p.solve_sensitivity(P0, ["ab.r.k"], t_span=(0., 6.), settings=aquakin.plant.PlantSensitivitySettings(rtol=1e-8))[2]
        print(f"{pump:20s} RIGHT fd {fd}  GOT coloured {g[True]:.6f}  dense {g[False]:.6f} | solve_sensitivity", np.asarray(S)[-1][ia], flush=True)
