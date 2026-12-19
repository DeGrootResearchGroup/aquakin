"""Single-stage partial-nitritation/anammox (PN/A) sidestream deammonification.

A continuously-fed low-DO CSTR on the asm3_2step_anammox model, with a
clarifier returning its sludge, must reach an autotrophic-nitrogen-removal
steady state: anammox is retained, NOB are out-competed for nitrite and wash
out, and most of the ammonium leaves as N2 with no organic carbon. At the
measured anammox growth rate (Strous et al. 1998) anammox survives only with
the sludge retained; the tank's hydraulic retention alone washes it out. This is a long (slow-anammox) plant solve, so it runs in the
merge-only slow suite; the gradient through the same plant is checked over a
short window in the fast tier.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import Aeration, CSTRUnit, IdealClarifier, InfluentSeries, Plant, RatioSplitter
from tests.finite_difference import central_fd

_SPECIES = ("SNH4", "SNO2", "SNO3", "SN2", "XAOB", "XNOB", "XAMX")


@pytest.fixture(scope="module")
def pna_effluent():
    """The PN/A plant solved once to 800 d; at 400 d and at 800 d, the soluble
    nitrogen of the clarified effluent and the biomass in the reactor, as
    ``{t: {species: value}}``.

    Both tests read only these two instants, so one solve serves them. The save
    times do not change the adaptive step sequence, so the 800 d state is the
    end point a separate 800 d solve gives; the 400 d state is read from the
    dense output rather than as the end point of a 400 d solve, which moves it
    by about 1e-8 relative, far inside every threshold below.
    """
    t_save = (400.0, 800.0)
    plant, y0 = _pna_plant()
    sol = plant.solve(t_span=(0.0, t_save[-1]),
                      t_eval=jnp.asarray(t_save),
                      y0=y0,
                      integrator=aquakin.IntegratorConfig(max_steps=400_000))
    eff = plant.stream(sol, "settler.overflow")
    tank = plant.stream(sol, "reactor.out")
    return {t: {s: float((tank if s.startswith("X") else eff).C_named(s)[i]) for s in _SPECIES}
            for i, t in enumerate(t_save)}


def _pna_plant():
    """The low-DO PN/A CSTR fed 500 g N/m3 of ammonium, an ideal clarifier
    returning its underflow (100 m3/d, 10 % of it wasted), seeded with AOB, NOB
    and anammox near its steady level; returns the plant and its seeded initial
    state."""
    net = aquakin.load_model("asm3_2step_anammox")
    solids = [s for s, phase in net.species_phases.items() if phase == "particulate"]
    tank = CSTRUnit(
        name="reactor", model=net, volume=3000.0, input_port_names=["in", "ras"],
        conditions={"T": 303.15},
        aeration=Aeration(kla=4.0, species="SO2"), output_port="out",
    )
    plant = Plant("pna", time_unit="d")
    plant.add_unit(tank)
    plant.add_unit(IdealClarifier("settler", net, underflow_Q=100.0, particulate_species=solids))
    plant.add_unit(RatioSplitter("split", net, {"waste": 0.1, "ras": 0.9}))
    plant.connect("reactor.out", "settler")
    plant.connect("settler.underflow", "split")
    plant.connect("split.ras", "reactor.ras")
    feed = InfluentSeries.constant(net, {"SNH4": 500.0, "SALK": 0.065}, Q=100.0,
                                   base="zero")
    plant.add_influent("feed", feed, to="reactor.in")
    seed = net.concentrations(
        {"XAOB": 100.0, "XNOB": 10.0, "XAMX": 150.0, "SO2": 0.3, "SALK": 0.065},
        base="zero")
    return plant, plant.initial_state(overrides={"reactor": seed})


@pytest.mark.slow
def test_pna_autotrophic_nitrogen_removal(pna_effluent):
    e = pna_effluent[400.0]
    assert all(np.isfinite(v) for v in e.values())
    NH4_in = 500.0
    tin_eff = e["SNH4"] + e["SNO2"] + e["SNO3"]
    removal = (NH4_in - tin_eff) / NH4_in
    assert removal > 0.7                              # autotrophic N removal
    # Anammox retained; NOB out-competed and washed out (PN/A signature).
    assert e["XAMX"] > 5.0
    assert e["XNOB"] < 1.0
    # Not full nitrification: nitrate stays near the anammox byproduct level,
    # well below what nitrifying all the ammonium would give.
    assert e["SNO3"] < 0.3 * NH4_in
    # N2 is the dominant product.
    assert e["SN2"] > 0.6 * NH4_in


@pytest.mark.slow
def test_pna_is_a_steady_state(pna_effluent):
    # The reported state must be a genuine steady state, not a transient: the
    # effluent at 400 d and 800 d agree.
    e400 = pna_effluent[400.0]
    e800 = pna_effluent[800.0]
    for s in ("SNH4", "SNO2", "SNO3", "XAMX", "XNOB"):
        assert e800[s] == pytest.approx(e400[s], abs=1.0)


def test_grad_in_anammox_growth_rate_matches_finite_difference():
    """``jax.grad`` of the effluent N2 after 2 d in the anammox ``mu_AMX``,
    through the same plant solve, matches a central finite difference (relative
    step 1e-4). Faster anammox makes more N2, so the derivative is positive. The
    solve runs at the default ``rtol = 1e-6``; they agree to about 1e-5.

    About 15 s, nearly all of it compiling the plant's forward and reverse solve:
    this is the fast tier's only check of the PN/A plant, as the 800 d solves
    above are slow.
    """
    plant, y0 = _pna_plant()
    i = plant.parameter_index("asm3_2step_anammox.mu_AMX")

    def effluent_n2(p):
        sol = plant.solve(t_span=(0.0, 2.0), t_eval=jnp.asarray([2.0]), y0=y0, params=p)
        return plant.stream(sol, "settler.overflow").C_named("SN2")[-1]

    p0 = plant.default_parameters()
    g = float(jax.grad(effluent_n2)(p0)[i])
    assert g > 0.0
    assert g == pytest.approx(central_fd(effluent_n2, p0, i), rel=1e-4, abs=0.0)
