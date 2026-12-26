"""One 100 m3 tank, residence time 7 ms, decay A -> B at k per second, plant clock in seconds or days, one or five output times: plant sensitivity at tight tolerances.
RIGHT: dA/dk = -D/(D+k)^2 at steady state, D = 1/tau. Arguments: clock (s or d), number of outputs (1 or 5). Runs alone; set PYTHONPATH to the version to try."""
import sys, time, warnings
warnings.simplefilter("ignore")
import aquakin, jax, jax.numpy as jnp
import aquakin.integrate.forward_solve as fs
from aquakin.plant import CSTRUnit, InfluentSeries, Plant, PlantSensitivitySettings
print(aquakin.__file__)
unit, outs = sys.argv[1], int(sys.argv[2]); d = 86400.0 if unit == "d" else 1.0
steps, inner = [], fs._integrate
def counted(*a, **k):
    r = inner(*a, **k); jax.debug.callback(lambda *x: steps.append(tuple(int(v) for v in x)), *r[1]); return r
fs._integrate = counted
Y = """
model: {{name: fd, version: "1.0", description: "fast decay", references: []}}
species:
  - {{name: A, description: a, units: g/m3, default_concentration: 1.0}}
  - {{name: B, description: a, units: g/m3, default_concentration: 0.0}}
conditions:
  - {{name: T, description: t, units: K, default: 293.15}}
reactions:
  - {{name: r1, description: d, rate: "k*[A]", parameters: {{k: {{value: {k}, units: {u}-1, bounds: [1.0e-20, 1.0e20]}}}}, stoichiometry: {{A: -1, B: +1}}}}
"""
tau = 600.0 / 86400.0
for k in (1000.0, 10.0):
    name = f"fd_{k:g}.yaml"; open(name, "w").write(Y.format(k=k * d, u=unit)); m = aquakin.load_model_from_file(name)
    P = Plant("t", time_unit=unit)
    P.add_unit(CSTRUnit("tank", model=m, volume=100.0, input_port_names=["i"], conditions={"T": 293.15}))
    P.add_influent("f", InfluentSeries.constant(m, {"A": 1.0, "B": 0.0}, Q=100.0 * d / tau), to="tank.i")
    p = P.default_parameters(); n = [q for q in P.parameter_names() if q.endswith("r1.k")]; T = 60.0 / d; te = [0.0, 0.1 / k / d, 1 / k / d, 10 / k / d, T] if outs == 5 else [T]; right = -(1 / tau) / (1 / tau + k) ** 2
    for rt in (1e-6, 1e-8, 1e-10):
        steps.clear(); t = time.time()
        try:
            s = P.solve_sensitivity(p, n, t_span=(0.0, T), t_eval=jnp.asarray(te), y0=jnp.asarray([1.0, 0.0]), settings=PlantSensitivitySettings(rtol=rt, atol=rt * 1e-3, max_steps=30000))[2]
            jax.effects_barrier(); r = f"steps {steps[0]}, S relative error {abs(float(s[-1, 0, 0]) * d / right - 1):.1e}"
        except Exception as e:
            r = f"{type(e).__name__}: {str(e)[:120]!r}"
        print(f"k={k:g}/s rtol={rt:g}: {r}  ({time.time() - t:.0f} s)", flush=True)
