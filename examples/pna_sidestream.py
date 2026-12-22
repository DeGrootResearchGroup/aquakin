"""Single-stage partial-nitritation/anammox (PN/A) under continuous low aeration.

A continuously-fed, low-dissolved-oxygen CSTR with a clarifier returning its
sludge, treating a high-ammonium sidestream (e.g. digester reject water) with no
organic carbon. PN/A needs three groups in one tank: ammonia oxidizers (AOB)
partially nitritate the ammonium to nitrite, anammox combines the remaining
ammonium with that nitrite to N2, and nitrite oxidizers (NOB) are out-competed
and wash out.

This run shows why continuous low aeration does **not** reach PN/A in a
well-mixed suspended tank. The AOB need some dissolved oxygen (kLa = 4/d holds
it near 0.03 gO2/m3), but anammox is strongly, reversibly oxygen-inhibited: it
shows no activity at 0.5 % air saturation (Strous et al. 1997), and the model's
inhibition constant, fitted to those batches, leaves it only a few per cent of
its activity at this oxygen. So the AOB make nitrite that anammox cannot use:
nitrite accumulates to about half the feed, and only about a tenth of the nitrogen is
removed. No continuous aeration rate fixes it (less air starves the AOB, more
inhibits anammox further).

Full-scale single-stage PN/A does run at a measurable bulk oxygen, because the
anammox sit inside granules or a biofilm that the oxygen does not reach: the
ammonium removal Lu et al. (2018) measured in a granular reactor is 5 to 15
times what this model gives at that reactor's bulk oxygen. A well-mixed model
has no such shielding.
To run PN/A in one suspended tank, separate the two steps in time:
``pna_intermittent_aeration.py`` switches this tank to an aeration cycle and
restores the removal.

The other two couplings still hold: the sludge return keeps the slow-growing
anammox (0.065/d at 33 C, Strous et al. 1998; the tank's 30 d hydraulic
retention alone would wash it out), and the NOB, starved of oxygen, wash out.
"""
import jax.numpy as jnp

import aquakin
from aquakin.plant import Aeration, CSTRUnit, IdealClarifier, InfluentSeries, Plant, RatioSplitter

net = aquakin.load_model("asm3_2step_anammox")

# One low-DO CSTR (V/Q = 30 d HRT; kLa = 4/d holds DO ~ 0.03) and an ideal
# clarifier: its underflow returns to the tank, less 10 % wasted.
V, Q = 3000.0, 100.0
solids = [s for s, phase in net.species_phases.items() if phase == "particulate"]
tank = CSTRUnit(
    name="reactor", model=net, volume=V, input_port_names=["in", "ras"],
    conditions={"T": 303.15},                       # 30 C sidestream
    aeration=Aeration(kla=4.0, species="SO2"),       # low DO; SO2 is the O2 species
    output_port="out",
)
plant = Plant("pna_sidestream", time_unit="d")
plant.add_unit(tank)
plant.add_unit(IdealClarifier("settler", net, underflow_Q=100.0, particulate_species=solids))
plant.add_unit(RatioSplitter("split", net, {"waste": 0.1, "ras": 0.9}))
plant.connect("reactor.out", "settler")
plant.connect("settler.underflow", "split")
plant.connect("split.ras", "reactor.ras")

# High-ammonium reject water, alkalinity-limited for partial nitritation, no COD.
NH4_IN = 500.0
feed = InfluentSeries.constant(net, {"SNH4": NH4_IN, "SALK": 0.065}, Q=Q, base="zero")
plant.add_influent("feed", feed, to="reactor.in")

# Seed the three functional groups.
seed = net.concentrations(
    {"XAOB": 100.0, "XNOB": 10.0, "XAMX": 150.0, "SO2": 0.3, "SALK": 0.065},
    base="zero",
)
y0 = plant.initial_state(overrides={"reactor": seed})

# Anammox is slow -- integrate to a long pseudo-steady state.
t_eval = jnp.linspace(0.0, 400.0, 401)
sol = plant.solve(t_span=(0.0, 400.0), t_eval=t_eval, y0=y0,
                  integrator=aquakin.IntegratorConfig(max_steps=400_000))
eff = plant.stream(sol, "settler.overflow")
mixed = plant.stream(sol, "reactor.out")
g = lambda s: float(eff.C_named(s)[-1])
x = lambda s: float(mixed.C_named(s)[-1])

tin_eff = g("SNH4") + g("SNO2") + g("SNO3")
removal = 100.0 * (NH4_IN - tin_eff) / NH4_IN

print("Single-stage PN/A, continuous low aeration (30 C, HRT 30 d, sludge returned)")
print(f"  feed: {NH4_IN:.0f} g NH4-N/m3, no organic carbon")
print(f"  effluent  NH4 {g('SNH4'):6.1f}  NO2 {g('SNO2'):6.1f}  NO3 {g('SNO3'):6.1f}  "
      f"N2 {g('SN2'):6.1f}  (g N/m3), DO {x('SO2'):.3f} gO2/m3")
print(f"  biomass   AOB {x('XAOB'):6.1f}  NOB {x('XNOB'):6.1f}  AMX {x('XAMX'):6.1f}  (g COD/m3, in the tank)")
print(f"  total inorganic-N removal: {removal:.0f}%: nitrite accumulates, because the")
print("  oxygen the AOB need inhibits anammox; see pna_intermittent_aeration.py")
