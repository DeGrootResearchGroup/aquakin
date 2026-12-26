"""Partial-nitritation/anammox (PN/A) with intermittent aeration.

The single-stage sidestream tank of ``pna_sidestream.py`` (a low-DO CSTR whose
clarifier returns its sludge) is first run with continuous aeration to its
steady state, as an operator would start it up. That state removes little
nitrogen: the oxygen the ammonia oxidizers (AOB) need inhibits anammox, so the
nitrite they make accumulates (see ``pna_sidestream.py``). The air is then
switched to a cycle: on for part of each hour, off for the rest. While it is on,
the AOB make nitrite; while it is off, the dissolved oxygen falls and anammox,
whose oxygen inhibition is reversible (Strous et al. 1997), turns the ammonium
and that nitrite into N2.

The cycle is an ``ExpressionController`` whose law is a function of the plant
clock ``t``, published as the signal the tank reads as its kLa:
``kla_on * step(on * P - mod(t, P))`` is ``kla_on`` for the first fraction ``on``
of every period ``P`` and 0 for the rest.

Two cycles with the same time-averaged kLa (4/d, the continuous value), each run
120 days, show what matters: kLa 16/d for a quarter of each hour and kLa 40/d
for a tenth of it both remove about 90 % of the nitrogen, where the continuous
tank removed 10 %. The oxygen the AOB receive is about the same in all three. What the
cycle adds is the time without oxygen, in which the anammox work. The shorter,
stronger pulses reach a higher oxygen peak and leave a little more ammonium.
"""
import jax.numpy as jnp
import numpy as np

import aquakin
from aquakin.plant import (
    Aeration,
    CSTRUnit,
    ExpressionController,
    IdealClarifier,
    InfluentSeries,
    Plant,
    RatioSplitter,
)

net = aquakin.load_model("asm3_2step_anammox")
NH4_IN, Q = 500.0, 100.0
CYCLE = 1.0 / 24.0  # one aeration cycle per hour, on the plant clock (d)


def build(cycle=None):
    """The PN/A tank, clarifier and sludge return; ``cycle`` is ``None`` for
    continuous aeration at kLa 4/d, else ``(kla_on, on_fraction)``."""
    solids = [s for s, phase in net.species_phases.items() if phase == "particulate"]
    aeration = (
        Aeration(kla=4.0, species="SO2")
        if cycle is None
        else Aeration(kla_signal="kla_cycle", species="SO2")
    )
    plant = Plant("pna_intermittent", time_unit="d")
    plant.add_unit(CSTRUnit(
        name="reactor", model=net, volume=3000.0, input_port_names=["in", "ras"],
        conditions={"T": 303.15}, aeration=aeration, output_port="out",
    ))
    if cycle is not None:
        kla_on, on = cycle
        plant.add_unit(ExpressionController(
            "cycle", model=None, signal_name="kla_cycle",
            law="kla_on * step(on * P - mod(t, P))",
            constants={"kla_on": kla_on, "on": on, "P": CYCLE},
        ))
    plant.add_unit(IdealClarifier("settler", net, underflow_Q=100.0, particulate_species=solids))
    plant.add_unit(RatioSplitter("split", net, {"waste": 0.1, "ras": 0.9}))
    plant.connect("reactor.out", "settler")
    plant.connect("settler.underflow", "split")
    plant.connect("split.ras", "reactor.ras")
    feed = InfluentSeries.constant(net, {"SNH4": NH4_IN, "SALK": 0.065}, Q=Q, base="zero")
    plant.add_influent("feed", feed, to="reactor.in")
    return plant


def last_day(plant, sol):
    """Mean effluent nitrogen, the reactor's biomass and its dissolved oxygen
    over the last day, which holds 24 whole cycles."""
    eff = plant.stream(sol, "settler.overflow")
    tank = plant.stream(sol, "reactor.out")
    out = {s: float(np.mean(eff.C_named(s))) for s in ("SNH4", "SNO2", "SNO3")}
    out |= {s: float(np.mean(tank.C_named(s))) for s in ("XAOB", "XNOB", "XAMX")}
    do = np.asarray(tank.C_named("SO2"))
    out["DO_mean"], out["DO_max"] = float(do.mean()), float(do.max())
    out["removal"] = 100.0 * (NH4_IN - out["SNH4"] - out["SNO2"] - out["SNO3"]) / NH4_IN
    return out


def report(label, r):
    print(f"  {label:<28} removal {r['removal']:5.1f} %   NH4 {r['SNH4']:6.1f}  "
          f"NO2 {r['SNO2']:5.1f}  NO3 {r['SNO3']:5.1f}   AOB {r['XAOB']:5.1f}  "
          f"AMX {r['XAMX']:5.1f}   DO mean {r['DO_mean']:.3f} max {r['DO_max']:.3f}")


# Start-up: continuous low aeration from a seeded tank to its steady state.
continuous = build()
seed = net.concentrations(
    {"XAOB": 100.0, "XNOB": 10.0, "XAMX": 150.0, "SO2": 0.3, "SALK": 0.065}, base="zero"
)
startup = continuous.solve(
    t_span=(0.0, 400.0), t_eval=jnp.linspace(399.0, 400.0, 97),
    y0=continuous.initial_state(overrides={"reactor": seed}),
    integrator=aquakin.IntegratorConfig(max_steps=400_000),
)
warm = startup.state[-1]

print("PN/A sidestream, 30 C, 500 g NH4-N/m3, sludge returned (last day of each run)")
report("continuous, kLa 4/d", last_day(continuous, startup))

# Then 120 days of each cycle from that state. The tank's state is the same
# whatever drives its aeration (the controller is stateless), so the start-up
# state seeds the cycling plant directly. The last day is saved every 1.5 min, so
# that the oxygen of a 6 min pulse is seen.
for kla_on, on in ((16.0, 0.25), (40.0, 0.10)):
    plant = build((kla_on, on))
    sol = plant.solve(
        t_span=(0.0, 120.0), t_eval=jnp.linspace(119.0, 120.0, 961),
        y0=warm,
        integrator=aquakin.IntegratorConfig(max_steps=2_000_000),
    )
    report(f"kLa {kla_on:.0f}/d, {100 * on:.0f} % of each hour", last_day(plant, sol))
