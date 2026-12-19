"""Single-stage partial-nitritation/anammox (PN/A) sidestream deammonification.

A continuously-fed, low-dissolved-oxygen CSTR with a clarifier returning its
sludge, treating a high-ammonium sidestream
(e.g. digester reject water) by autotrophic nitrogen removal -- no organic carbon.
Three groups coexist in one tank: ammonia oxidisers (AOB) partially nitritate the
ammonium to nitrite, anammox combines the remaining ammonium with that nitrite to
N2, and nitrite oxidisers (NOB) are out-competed for nitrite and wash out.

The process is controlled by three couplings that this run demonstrates:

* Sludge retention keeps the slow-growing anammox. Its maximum growth rate is
  0.065/d at 33 C (Strous et al. 1998), about 0.049/d at 30 C, and in the low-DO
  tank the oxygen inhibition leaves only a fraction of that, so the tank's own
  30 d hydraulic retention would wash it out. The clarifier returns the sludge
  and wastes 10 % of its underflow, a sludge age of about five months.
* Low aeration holds the dissolved oxygen near ~0.045 gO2/m3. Anammox is strongly
  (reversibly) oxygen-inhibited (no activity at 0.5 % air saturation, Strous et
  al. 1997), so DO must stay low; it also limits nitratation. The window is
  narrow: at kLa = 6/d nitrite builds up to over 300 g N/m3 and the removal
  falls to about a third.
* Limited feed alkalinity caps nitritation at roughly half the ammonium (AOB stop
  when the alkalinity is spent), supplying anammox with a ~1:1.3 NH4:NO2 mix.

NOB suppression here is competitive: anammox keeps nitrite low, starving the NOB,
which (with the low DO) wash out. The residual effluent nitrate is the anammox
autotrophic-growth byproduct (~0.26 mol per mol N removed), not NOB activity.
"""
import jax.numpy as jnp

import aquakin
from aquakin.plant import Aeration, CSTRUnit, IdealClarifier, InfluentSeries, Plant, RatioSplitter

net = aquakin.load_model("asm3_2step_anammox")

# One low-DO CSTR (V/Q = 30 d HRT; kLa = 4/d holds DO ~ 0.045) and an ideal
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

print("Single-stage PN/A sidestream deammonification (30 C, HRT 30 d, sludge returned)")
print(f"  feed: {NH4_IN:.0f} g NH4-N/m3, no organic carbon")
print(f"  effluent  NH4 {g('SNH4'):6.1f}  NO2 {g('SNO2'):6.1f}  NO3 {g('SNO3'):6.1f}  "
      f"N2 {g('SN2'):6.1f}  (g N/m3), DO {x('SO2'):.3f} gO2/m3")
print(f"  biomass   AOB {x('XAOB'):6.1f}  NOB {x('XNOB'):6.1f}  AMX {x('XAMX'):6.1f}  (g COD/m3, in the tank)")
print(f"  total inorganic-N removal: {removal:.0f}%  (autotrophic, no carbon)")
print(f"  NOB {'washed out' if x('XNOB') < 1.0 else 'present'}; "
      f"effluent nitrate is the anammox byproduct (~26% of N removed)")
