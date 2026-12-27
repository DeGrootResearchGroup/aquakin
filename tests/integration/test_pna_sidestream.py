"""Single-stage partial-nitritation/anammox (PN/A) sidestream deammonification.

A continuously-fed CSTR on the asm3_2step_anammox model, with a clarifier
returning its sludge, fed ammonium with no organic carbon. Under continuous low
aeration the well-mixed tank does not reach autotrophic nitrogen removal: at the
dissolved oxygen the ammonia oxidizers need, the anammox oxygen inhibition
(``K_O2_AMX_inh``, fitted to Strous et al. 1997) leaves anammox a few per cent
of its activity, so nitrite accumulates. Single-stage PN/A at a measurable bulk
oxygen relies on granule or biofilm shielding, which a homogeneous model does
not represent (Lu et al. 2018, as found for #1653). Intermittent aeration
separates the two in time and restores the removal. These are long
(slow-anammox) plant solves, so they run in the merge-only slow suite, as does
the gradient through the same plant over a short window; the fast tier checks
that gradient through a batch solve of the model (test_asm_family.py).
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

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
from tests.finite_difference import central_fd

_SPECIES = ("SNH4", "SNO2", "SNO3", "SN2", "XAOB", "XNOB", "XAMX")
_HOUR = 1.0 / 24.0  # d, the period of the intermittent-aeration cycle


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


def _pna_plant(cycle=None):
    """The low-DO PN/A CSTR fed 500 g N/m3 of ammonium, an ideal clarifier
    returning its underflow (100 m3/d, 10 % of it wasted), seeded with AOB, NOB
    and anammox near its steady level; returns the plant and its seeded initial
    state.

    ``cycle`` is ``None`` for continuous aeration at kLa 4/d, else
    ``(kla_on, on_fraction)``: an ``ExpressionController`` sets the kLa to
    ``kla_on`` for that fraction of every hour and to 0 for the rest."""
    net = aquakin.load_model("asm3_2step_anammox")
    solids = [s for s, phase in net.species_phases.items() if phase == "particulate"]
    tank = CSTRUnit(
        name="reactor", model=net, volume=3000.0, input_port_names=["in", "ras"],
        conditions={"T": 303.15},
        aeration=(Aeration(kla=4.0, species="SO2") if cycle is None
                  else Aeration(kla_signal="kla_cycle", species="SO2")),
        output_port="out",
    )
    plant = Plant("pna", time_unit="d")
    plant.add_unit(tank)
    if cycle is not None:
        kla_on, on = cycle
        plant.add_unit(ExpressionController(
            "cycle", model=None, signal_name="kla_cycle",
            law="kla_on * step(on * P - mod(t, P))",
            constants={"kla_on": kla_on, "on": on, "P": _HOUR}))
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
def test_continuous_low_do_pna_accumulates_nitrite(pna_effluent):
    """Under continuous low aeration (kLa 4/d, DO about 0.03 g/m3) the tank
    removes under a fifth of the nitrogen: the AOB make nitrite, but anammox,
    inhibited to a few per cent of its activity, cannot use it, so more than
    150 g N/m3 of nitrite leaves. With the former ``K_O2_AMX_inh`` of 0.01
    the same tank removed over 70 % with almost no nitrite. The NOB still
    wash out, and anammox is retained by the sludge return."""
    e = pna_effluent[400.0]
    assert all(np.isfinite(v) for v in e.values())
    NH4_in = 500.0
    removal = (NH4_in - e["SNH4"] - e["SNO2"] - e["SNO3"]) / NH4_in
    assert removal < 0.2
    assert e["SNO2"] > 0.3 * NH4_in
    assert e["XNOB"] < 1.0
    assert e["XAMX"] > 5.0


@pytest.mark.slow
def test_continuous_low_do_pna_stays_failed(pna_effluent):
    """The low removal is the tank's lasting state, not a start-up transient:
    at 400 d and at 800 d alike it removes under a fifth of the nitrogen,
    with more than 150 g N/m3 of nitrite in the effluent (with the former
    constant both removed over 70 %)."""
    for t in (400.0, 800.0):
        e = pna_effluent[t]
        assert (500.0 - e["SNH4"] - e["SNO2"] - e["SNO3"]) / 500.0 < 0.2
        assert e["SNO2"] > 150.0


@pytest.mark.slow  # about 37 s, half of it the reverse pass
def test_grad_in_anammox_growth_rate_matches_finite_difference():
    """``jax.grad`` of the effluent N2 after 2 d in the anammox ``mu_AMX``,
    through the same plant solve, matches a central finite difference (relative
    step 1e-4). Faster anammox makes more N2, so the derivative is positive. The
    solve runs at the default ``rtol = 1e-6``; they agree to about 1e-5.

    About 37 s: 15 s compiling the plant's forward and reverse solve and 19 s
    in the reverse pass, whatever the horizon. The fast tier checks the same
    gradient through a batch solve of the model
    (``test_asm_family.py::test_two_step_variant_grad_matches_fd[anammox]``).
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


def test_aeration_cycle_is_on_for_its_fraction_of_each_hour():
    """The cycle law publishes ``kla_on`` for the first quarter of every hour
    and 0 for the rest, on the plant clock in days."""
    plant, y0 = _pna_plant(cycle=(16.0, 0.25))
    kla = {t: float(plant.signals_at(t * _HOUR, y0)["kla_cycle"])
           for t in (0.0, 0.1, 0.24, 0.26, 0.9, 3.1, 3.5)}
    assert kla == {0.0: 16.0, 0.1: 16.0, 0.24: 16.0, 0.26: 0.0, 0.9: 0.0, 3.1: 16.0, 3.5: 0.0}


@pytest.fixture(scope="module")
def intermittent_last_day():
    """The continuous plant run 400 d to its steady state, then each of two
    aeration cycles of the same mean kLa (4/d) run 120 d from that state;
    the mean effluent nitrogen, reactor biomass and dissolved oxygen over the
    last day (24 whole cycles) of each run, keyed ``None`` for the continuous
    run and by ``(kla_on, on_fraction)`` for a cycle."""
    plant, y0 = _pna_plant()
    t_end = 400.0
    sol = plant.solve(t_span=(0.0, t_end), t_eval=jnp.linspace(t_end - 1.0, t_end, 97), y0=y0,
                      integrator=aquakin.IntegratorConfig(max_steps=400_000))
    out = {None: _last_day(plant, sol)}
    warm = sol.state[-1]
    for cycle in ((16.0, 0.25), (40.0, 0.10)):
        cyc, _ = _pna_plant(cycle=cycle)
        s = cyc.solve(t_span=(0.0, 120.0), t_eval=jnp.linspace(119.0, 120.0, 961), y0=warm,
                      integrator=aquakin.IntegratorConfig(max_steps=2_000_000))
        out[cycle] = _last_day(cyc, s)
    return out


def _last_day(plant, sol):
    eff = plant.stream(sol, "settler.overflow")
    tank = plant.stream(sol, "reactor.out")
    r = {s: float(np.mean(eff.C_named(s))) for s in ("SNH4", "SNO2", "SNO3")}
    r |= {s: float(np.mean(tank.C_named(s))) for s in ("XAOB", "XNOB", "XAMX")}
    do = np.asarray(tank.C_named("SO2"))
    r["DO_mean"], r["DO_max"] = float(do.mean()), float(do.max())
    r["removal"] = (500.0 - r["SNH4"] - r["SNO2"] - r["SNO3"]) / 500.0
    return r


@pytest.mark.slow
def test_intermittent_aeration_restores_the_removal_continuous_aeration_loses(
    intermittent_last_day,
):
    """kLa 16/d for a quarter of each hour (the continuous mean, 4/d) lets
    anammox work while the air is off: from the continuous tank's state it
    removes over 70 % of the nitrogen, at least half the feed more than the
    continuous tank (with the former constant the two removed the same), with
    the nitrite used up and the anammox grown, while the dissolved oxygen now
    swings: its peak is several times its mean."""
    cont, cyc = intermittent_last_day[None], intermittent_last_day[(16.0, 0.25)]
    assert cyc["removal"] > 0.7
    assert cyc["removal"] > cont["removal"] + 0.5
    assert cyc["SNO2"] < 0.01 * cont["SNO2"]
    assert cyc["XAMX"] > 1.5 * cont["XAMX"]
    assert cyc["XNOB"] < 1.0
    assert cyc["DO_max"] > 3.0 * cyc["DO_mean"]
    assert cont["DO_max"] < 1.1 * cont["DO_mean"]  # continuous: no swing


@pytest.mark.slow
def test_short_strong_aeration_pulses_remove_as_much(intermittent_last_day):
    """kLa 40/d for a tenth of each hour has the same mean kLa and removes as much
    nitrogen as the quarter-hour cycle, about 89 % (solves with the step capped at
    a half, a quarter and an eighth of a pulse give 89.0 %). The solver used to
    step over most of its pulses, which left the tank without air and this test
    asserting that the oxidizers wash out (#2087)."""
    cont = intermittent_last_day[None]
    quarter, tenth = intermittent_last_day[(16.0, 0.25)], intermittent_last_day[(40.0, 0.10)]
    assert tenth["XAOB"] > 0.8 * cont["XAOB"]
    assert tenth["removal"] == pytest.approx(0.890, abs=0.005)
    assert quarter["removal"] == pytest.approx(0.897, abs=0.005)
    assert tenth["DO_max"] > 2.0 * quarter["DO_max"]  # the air is on, and stronger
