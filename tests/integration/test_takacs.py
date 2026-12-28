"""Tests for the Takács 1-D secondary clarifier."""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.core.tracing import is_traced
from aquakin.plant import Plant
from aquakin.plant.influent import InfluentSeries
from aquakin.plant.streams import Stream
from aquakin.plant.takacs import TakacsClarifier


def _clarifier_plant(asm1, *, Q_inlet=56000.0, overflow_Q=18446.0, C_inlet=None,
                     Q_after=None, **clarifier_kw):
    """A lone Takács settler fed at ``Q_inlet``; with ``Q_after`` the feed
    ramps linearly to it over day 0-1 and holds, so the blanket is transient."""
    plant = Plant("clarifier", time_unit="d")
    plant.add_unit(
        TakacsClarifier(
            name="clar",
            model=asm1,
            area=1500.0,
            height=4.0,
            overflow_Q=overflow_Q,
            **clarifier_kw,
        )
    )
    if C_inlet is None:
        C_inlet = asm1.default_concentrations()
    Q_end = Q_inlet if Q_after is None else Q_after
    inf = InfluentSeries(
        t=jnp.asarray([0.0, 1.0, 10.0]),
        Q=jnp.asarray([Q_inlet, Q_end, Q_end]),
        C=jnp.stack([C_inlet, C_inlet, C_inlet]),
        model=asm1,
    )
    plant.add_influent("feed", inf, to="clar.inlet")
    return plant


def test_solubles_pass_through(asm1):
    """Soluble species (SS, SNH, ...) must appear at the same concentration
    in both overflow and underflow because they don't settle."""
    # Make soluble SS distinctive in the inlet.
    C_inlet = asm1.concentrations(SS=50.0)
    plant = _clarifier_plant(asm1, C_inlet=C_inlet)
    sol = plant.solve(
        t_span=(0.0, 2.0), t_eval=jnp.asarray([0.0, 2.0]),
        rtol=1e-4, atol=1e-3,
    )
    # Reconstruct streams at t_end to inspect overflow / underflow.
    clar = plant.units["clar"]
    state = sol.state[-1]
    inf = plant.influents["feed"].at(jnp.asarray(2.0))
    streams = clar.compute_outputs(
        jnp.asarray(2.0), state, {"inlet": inf}, plant.default_parameters()
    )
    SS_idx = asm1.species_index["SS"]
    assert float(streams["overflow"].C[SS_idx]) == pytest.approx(50.0, rel=1e-6)
    assert float(streams["underflow"].C[SS_idx]) == pytest.approx(50.0, rel=1e-6)


def test_particulates_concentrate_in_underflow(asm1):
    """Particulates settle: at quasi-steady state the underflow X_BH
    concentration must significantly exceed the inlet, and the overflow
    must be much lower."""
    plant = _clarifier_plant(asm1)
    sol = plant.solve(
        t_span=(0.0, 2.0), t_eval=jnp.asarray([0.0, 2.0]),
        rtol=1e-4, atol=1e-3,
    )
    state = sol.state[-1]
    clar = plant.units["clar"]
    inf = plant.influents["feed"].at(jnp.asarray(2.0))
    streams = clar.compute_outputs(
        jnp.asarray(2.0), state, {"inlet": inf}, plant.default_parameters()
    )
    XBH_idx = asm1.species_index["XB_H"]
    overflow_XBH = float(streams["overflow"].C[XBH_idx])
    underflow_XBH = float(streams["underflow"].C[XBH_idx])
    assert overflow_XBH < float(inf.C[XBH_idx]), "particulates should clarify"
    assert underflow_XBH > float(inf.C[XBH_idx]), "particulates should thicken"


def _xbh_balance(asm1, plant, t_end):
    """Solve to ``t_end`` and return the clarifier's XB_H mass flows there,
    ``(mass_in, mass_out, accumulation)`` in g/d, the accumulation being the
    layer volume times the summed layer derivatives of the unit's ``rhs``, and
    the flows ``(Q_in, Q_over, Q_under)``."""
    sol = plant.solve(
        t_span=(0.0, t_end), t_eval=jnp.asarray([0.0, t_end]),
        rtol=1e-4, atol=1e-3,
    )
    state = sol.state[-1]
    clar = plant.units["clar"]
    params = plant.default_parameters()
    t = jnp.asarray(t_end)
    inf = plant.influents["feed"].at(t)
    streams = clar.compute_outputs(t, state, {"inlet": inf}, params)
    x = asm1.species_index["XB_H"]
    mass_in = float(inf.Q * inf.C[x])
    mass_out = sum(float(streams[s].Q * streams[s].C[x]) for s in ("overflow", "underflow"))
    rows = [i for i, n in enumerate(clar.state_names()) if n.endswith(".XB_H")]
    assert len(rows) == clar.n_layers
    d_state = clar.rhs(t, state, {"inlet": inf}, params)
    accumulation = clar.area * clar.height / clar.n_layers * float(jnp.sum(d_state[jnp.asarray(rows)]))
    flows = (float(inf.Q), float(streams["overflow"].Q), float(streams["underflow"].Q))
    return (mass_in, mass_out, accumulation), flows


def test_overall_mass_balance(asm1):
    """Flow splits exactly, and for a particulate species the settler conserves
    mass: inflow - outflow = accumulation in the layers, to round-off. By day 5
    the settler is at steady state, so in and out agree as well."""
    (mass_in, mass_out, accumulation), (Q_in, Q_over, Q_under) = _xbh_balance(
        asm1, _clarifier_plant(asm1), 5.0
    )
    assert Q_over + Q_under == pytest.approx(Q_in, rel=1e-6)
    assert mass_in - mass_out == pytest.approx(accumulation, abs=1e-10 * mass_in)
    # What still accumulates at day 5 is about 2e-11 of the inflow.
    assert mass_out == pytest.approx(mass_in, rel=1e-8)


def test_mass_balance_closes_while_the_blanket_moves(asm1):
    """With the feed ramping down over day 0-1 the settler is far from steady
    at day 0.5 (in and out differ by about 0.6 %), and inflow - outflow still
    equals the accumulation in the layers to round-off."""
    plant = _clarifier_plant(asm1, Q_after=30000.0)
    (mass_in, mass_out, accumulation), _ = _xbh_balance(asm1, plant, 0.5)
    assert abs(mass_in - mass_out) > 1e-3 * mass_in  # the balance is not trivial
    assert mass_in - mass_out == pytest.approx(accumulation, abs=1e-10 * mass_in)


def test_takacs_blanket_profile_and_clarification(asm1):
    """At a realistic (BSM1) solids loading the corrected Takács model must
    build a monotone sludge blanket (dense bottom, clear top), clarify the
    effluent strongly, thicken the underflow, and conserve solids tightly.

    This exercises the clarification-zone flux limiting (without it the effluent
    is poorly clarified) and the per-species flux apportioning (settling moves
    each species at the bulk velocity, conserving total settleable solids)."""
    from aquakin.plant.metrics import derived_TSS
    from aquakin.plant.streams import Stream

    C = asm1.concentrations({"XB_H": 2200.0, "XB_A": 120.0, "XS": 80.0,
                             "XI": 1100.0, "XP": 600.0, "XND": 5.0})
    Q_in, overflow = 36892.0, 18061.0   # ~BSM1 clarifier loading

    plant = Plant("clar_load", time_unit="d")
    clar = TakacsClarifier(name="clar", model=asm1, area=1500.0,
                           height=4.0, overflow_Q=overflow)
    plant.add_unit(clar)
    plant.add_influent("feed", InfluentSeries(
        t=jnp.asarray([0.0, 50.0]), Q=jnp.full((2,), Q_in),
        C=jnp.stack([C, C]), model=asm1), to="clar.inlet")
    sol = plant.solve(t_span=(0.0, 5.0), t_eval=jnp.asarray([0.0, 5.0]),
                      rtol=1e-5, atol=1e-3,
                      integrator=aquakin.IntegratorConfig(max_steps=200_000))
    assert jnp.all(jnp.isfinite(sol.state))

    st0, sz = plant._state_layout["clar"]
    lay = sol.state[-1, st0:st0 + sz].reshape((clar.n_layers, clar._n_part))
    tss = jnp.sum(lay * jnp.asarray(clar._part_tss_factors), axis=1)  # bottom->top
    # A settled blanket: bottom much denser than top, monotone non-increasing up.
    assert float(tss[0]) > 10.0 * float(tss[-1])
    assert bool(jnp.all(jnp.diff(tss) <= 1e-6))

    out = clar.compute_outputs(
        jnp.asarray(5.0), sol.state[-1, st0:st0 + sz],
        {"inlet": Stream(Q=jnp.asarray(Q_in), C=C, model=asm1)},
        plant.default_parameters())
    feed_tss = float(derived_TSS(C, asm1))
    eff_tss = float(derived_TSS(out["overflow"].C, asm1))
    und_tss = float(derived_TSS(out["underflow"].C, asm1))
    assert eff_tss < 0.05 * feed_tss       # strongly clarified effluent
    assert und_tss > 1.5 * feed_tss        # thickened underflow
    # Tight solids mass balance (corrected apportioning conserves TSS).
    mass_in = Q_in * feed_tss
    mass_out = overflow * eff_tss + (Q_in - overflow) * und_tss
    assert mass_out == pytest.approx(mass_in, rel=0.03)


def test_no_inflow_no_dynamics(asm1):
    """Initially the clarifier is at uniform default concentrations. With
    zero inflow (Q=0) and zero overflow, the clarifier should reach a
    quiescent state where particulates simply settle to the bottom."""
    plant = Plant("quiescent_clar", time_unit="d")
    plant.add_unit(
        TakacsClarifier(
            name="clar", model=asm1, area=1500.0, height=4.0,
            overflow_Q=0.0,
        )
    )
    inf = InfluentSeries(
        t=jnp.asarray([0.0, 10.0]),
        Q=jnp.asarray([0.0, 0.0]),
        C=jnp.stack([
            asm1.default_concentrations(),
            asm1.default_concentrations(),
        ]),
        model=asm1,
    )
    plant.add_influent("feed", inf, to="clar.inlet")
    sol = plant.solve(
        t_span=(0.0, 0.5), t_eval=jnp.asarray([0.0, 0.5]),
        rtol=1e-4, atol=1e-3,
    )
    # All particulate state must remain finite.
    assert jnp.all(jnp.isfinite(sol.state))


def test_shared_asm1_constants_are_single_source(asm1):
    """Clarifier/Takács settling sets and the metrics TSS set come from the one
    shared constants module, so they cannot drift apart."""
    from aquakin.plant import _constants, metrics
    from aquakin.plant import takacs as takacs_mod
    from aquakin.plant._constants import (
        ASM1_SETTLING_SPECIES,
        ASM1_TSS_FACTOR,
        ASM1_TSS_SPECIES,
    )
    from aquakin.plant.clarifier import IdealClarifier

    ideal = IdealClarifier(name="c", model=asm1, overflow_Q=1.0)
    tak = TakacsClarifier(name="t", model=asm1, area=1.0, height=4.0,
                          overflow_Q=1.0)
    assert tuple(ideal.particulate_species) == ASM1_SETTLING_SPECIES
    assert tuple(tak.particulate_species) == ASM1_SETTLING_SPECIES
    # Takács TSS factors: the TSS species at the shared factor, XND at zero.
    assert {
        **dict.fromkeys(ASM1_TSS_SPECIES, ASM1_TSS_FACTOR), "XND": 0.0} == takacs_mod._DEFAULT_TSS_FACTORS
    # Metrics reads the shared TSS definition, which on ASM1 is that set and factor.
    assert metrics.model_tss is _constants.model_tss
    assert _constants.tss_weights(asm1) == dict.fromkeys(ASM1_TSS_SPECIES, ASM1_TSS_FACTOR)


# --------------------------------------------------------------------------
# The interface flux: the Takács minimum, or the Godunov flux.
# --------------------------------------------------------------------------

_X_MIN = 8.42  # a BSM2 non-settleable floor (g/m³)


def _lumped(asm1, interface_flux):
    return TakacsClarifier(name="c", model=asm1, area=1500.0, height=4.0,
                           overflow_Q=18061.0, composition_mode="lumped_tss",
                           interface_flux=interface_flux)


def _interface_fluxes(clar, above, below):
    """``_interface_flux`` at interfaces 0..len(above)-1 (all below the feed),
    with ``F(X) = v_s(X) * X`` for each layer."""
    n = clar.n_layers - 1
    pad = n - len(above)
    a = jnp.asarray(list(above) + [100.0] * pad)
    b = jnp.asarray(list(below) + [100.0] * pad)
    x_min = jnp.asarray(_X_MIN)
    fa = clar._settling_velocity(a, x_min) * a
    fb = clar._settling_velocity(b, x_min) * b
    return np.asarray(clar._interface_flux(a, b, fa, fb, x_min))[: len(above)]


def _F(clar, X):
    X = jnp.asarray(X, dtype=float)
    return float(clar._settling_velocity(X, jnp.asarray(_X_MIN)) * X)


# --- the whole right-hand side against the published equations --------------


def _published_settler(C, C_in, factors, Q_in, Q_under, rule, area=1500.0, height=4.0):
    """``dC/dt`` of the ten-layer settler of BSM1 (Takacs et al. 1991; Alex et
    al. 2008), written as its layer-by-layer equations with the published
    coefficients, layer 0 at the bottom and the feed entering layer 5.

    ``C`` is ``(10, n)``; ``factors`` is each column's TSS per unit, zero for a
    column that only follows the liquid when no column has one."""
    n, feed, h = 10, 5, height / 10
    X, X_min = C @ factors, 0.00228 * float(C_in @ factors)

    def flux(x):
        v = 474.0 * (np.exp(-0.000576 * (x - X_min)) - np.exp(-0.00286 * (x - X_min)))
        return np.clip(v, 0.0, 250.0) * x

    settled = np.zeros((n + 1, C.shape[1]))  # through the bottom of each layer
    for upper in range(1, n):
        x_up, x_low = X[upper], X[upper - 1]
        if rule == "godunov":  # the least, or the greatest, flux between the two states
            between = flux(np.linspace(x_up, x_low, 400_001))
            down = between.min() if x_up <= x_low else between.max()
        elif upper > feed and x_low <= 3000.0:  # free settling into a dilute layer
            down = flux(x_up)
        else:
            down = min(flux(x_up), flux(x_low))
        settled[upper] = down * C[upper] / X[upper] if X[upper] > 0 else 0.0
    v_down, v_up = Q_under / area, (Q_in - Q_under) / area
    out = np.zeros_like(C)
    for k in range(n):
        if k < feed:
            moved = v_down * (C[k + 1] - C[k])
        elif k > feed:
            moved = v_up * (C[k - 1] - C[k])
        else:
            moved = Q_in / area * C_in - (v_up + v_down) * C[k]
        out[k] = (moved + settled[k + 1] - settled[k]) / h
    return out


# Layer TSS (g/m3), bottom up: a settled blanket, and one mid-upset with a dense
# layer over a dilute one above and below the feed and a layer over the 3000 of
# the clarification rule.
_PROFILES = {
    "settled": [6400.0, 356.0, 356.0, 356.0, 356.0, 356.0, 69.0, 29.5, 18.1, 12.5],
    "upset": [2500.0, 9000.0, 600.0, 4200.0, 1500.0, 5200.0, 3900.0, 4600.0, 40.0, 700.0],
    "dilute feed layer": [2500.0, 9000.0, 600.0, 4200.0, 1500.0, 40.0, 2500.0, 3100.0, 1500.0, 700.0],
}


@pytest.mark.parametrize("rule", ["takacs", "godunov"])
@pytest.mark.parametrize("profile", _PROFILES)
def test_the_right_hand_side_is_the_published_settler(asm1, rule, profile):
    """Every layer's derivative, of the solids by species (each layer of another
    composition), lumped as TSS, and of the solubles held in the layers."""
    X = np.asarray(_PROFILES[profile])
    kw = dict(name="clar", model=asm1, area=1500.0, height=4.0, underflow_Q=18831.0,
              interface_flux=rule, soluble_holdup=True)
    by_species = TakacsClarifier(**kw, composition_mode="per_species")
    lumped = TakacsClarifier(**kw, composition_mode="lumped_tss")
    solids, solubles = list(by_species.particulate_species), [
        s for s in asm1.species if s not in by_species.particulate_species
    ]
    factors = np.array([0.0 if s == "XND" else 0.75 for s in solids])
    rng = np.random.default_rng(3)
    shares = rng.uniform(0.2, 1.0, (10, len(solids)))
    C = shares * (X / (shares @ factors))[:, None]
    held = rng.uniform(1.0, 30.0, (10, len(solubles)))
    feed = asm1.default_concentrations()
    C_in = np.array([float(feed[asm1.species_index[s]]) for s in solids])
    S_in = np.array([float(feed[asm1.species_index[s]]) for s in solubles])
    inlet = {"inlet": Stream(Q=jnp.asarray(36892.0), C=feed, model=asm1)}
    flows = dict(Q_in=36892.0, Q_under=18831.0, rule=rule)

    expected = _published_settler(C, C_in, factors, **flows)
    # The solubles ride with the water: the same equations with nothing settling.
    dissolved = _published_settler(held, S_in, np.zeros(len(solubles)), **flows)
    # The greatest flux is found on a grid, to about 1e-9 of it.
    close = dict(rtol=1e-6, atol=1e-6 * np.abs(expected).max())
    state = jnp.asarray(np.concatenate([C.ravel(), held.ravel()]))
    got = np.asarray(by_species.rhs(0.0, state, inlet, None))
    np.testing.assert_allclose(got[: C.size].reshape(C.shape), expected, **close)
    np.testing.assert_allclose(got[C.size :].reshape(held.shape), dissolved, rtol=1e-9, atol=1e-6)
    state = jnp.asarray(np.concatenate([X, held.ravel()]))
    got = np.asarray(lumped.rhs(0.0, state, inlet, None))
    np.testing.assert_allclose(got[:10], expected @ factors, **close)
    np.testing.assert_allclose(got[10:].reshape(held.shape), dissolved, rtol=1e-9, atol=1e-6)


def test_each_outlet_takes_its_own_end_of_the_settler(asm1):
    """The overflow is the top layer and the underflow the bottom one, each
    species of each its own; the feed's temperature goes to both. The volume is
    the area times the height."""
    unit = TakacsClarifier(name="clar", model=asm1, area=1500.0, height=4.0, underflow_Q=18831.0,
                           soluble_holdup=True)
    assert unit.volume == 6000.0
    names = unit.state_names()
    state = jnp.arange(1.0, len(names) + 1.0)
    feed = Stream(Q=jnp.asarray(36892.0), C=asm1.default_concentrations(), model=asm1,
                  scalars={"T": jnp.asarray(285.0)})
    out = unit.compute_outputs(0.0, state, {"inlet": feed}, None)
    held = {name: float(v) for name, v in zip(names, state, strict=True)}
    for port, layer, flow in (("overflow", 10, 18061.0), ("underflow", 1, 18831.0)):
        assert float(out[port].Q) == pytest.approx(flow, rel=1e-12)
        assert float(out[port].scalars["T"]) == 285.0
        for species, c in zip(asm1.species, np.asarray(out[port].C), strict=True):
            assert c == held[f"layer{layer}.{species}"], (port, species)


def test_the_default_velocities_are_per_day_on_any_clock(asm1):
    """On an hourly plant the default settler, fed an hour's flow, changes in an
    hour by a 24th of what the daily one does in a day."""
    def rate(clock, per_day):
        unit = TakacsClarifier(name="clar", model=asm1, area=1500.0, height=4.0,
                               underflow_Q=18831.0 / per_day, composition_mode="lumped_tss")
        unit.set_time_unit(clock)
        feed = Stream(Q=jnp.asarray(36892.0 / per_day), C=asm1.default_concentrations(), model=asm1)
        return np.asarray(unit.rhs(0.0, jnp.asarray(_PROFILES["upset"]), {"inlet": feed}, None))

    np.testing.assert_allclose(rate("h", 24.0), rate("d", 1.0) / 24.0, rtol=1e-9)


def test_the_settled_start_thickens_the_feed_by_the_flow_ratio(asm1):
    """For a feed of 3000 g/m3 split 300 over and 100 under, a solids balance
    with a clear overflow gives an underflow of 3000 x 400 / 100 = 12 000. The
    layers up to the feed hold the feed and those above it 0.228 % of it."""
    unit = TakacsClarifier(name="clar", model=asm1, area=1500.0, height=4.0, overflow_Q=300.0,
                           composition_mode="lumped_tss", init_underflow_Q=100.0, init_feed_tss=3000.0)
    expected = [12000.0] + [3000.0] * 5 + [0.00228 * 3000.0] * 4
    np.testing.assert_allclose(unit.initial_state(), expected, rtol=1e-12)


def test_a_feed_layer_outside_the_settler_is_refused(asm1):
    with pytest.raises(ValueError, match="feed_layer"):
        TakacsClarifier(name="clar", model=asm1, area=1500.0, height=4.0, underflow_Q=1.0, feed_layer=10)
    top = TakacsClarifier(name="clar", model=asm1, area=1500.0, height=4.0, underflow_Q=1.0, feed_layer=9)
    assert top.feed_layer == 9


def test_flux_peak_is_the_maximum_of_the_settling_flux(asm1):
    """``_flux_peak`` finds the maximum of ``F(X) = v_s(X) * X``: no point of a
    fine grid exceeds it, and it sits within the grid spacing of the grid's
    best point (for the BSM parameters, ~1850 g/m³, past the ``vmax`` cap)."""
    clar = _lumped(asm1, "godunov")
    x_peak, f_peak = clar._flux_peak(jnp.asarray(_X_MIN))
    grid = np.linspace(_X_MIN, 20000.0, 400001)
    F = np.asarray(clar._settling_velocity(jnp.asarray(grid), jnp.asarray(_X_MIN))) * grid
    assert float(f_peak) >= F.max() * (1.0 - 1e-12)
    assert float(x_peak) == pytest.approx(grid[np.argmax(F)], abs=0.1)
    assert 1500.0 < float(x_peak) < 2500.0


def test_godunov_flux_equals_the_takacs_minimum_unless_the_upper_layer_is_denser(asm1):
    """Below the feed, with the upper layer the more dilute, both rules give the
    smaller flux. With it the denser they differ: on the rising branch of ``F``
    (layers below its peak) the Godunov flux is the upper layer's -- the flux
    whatever the ordering, so near-equal layers do not switch it -- where the
    Takács minimum holds the upper layer back to the lower one's; straddling
    the peak it is ``F`` at the peak; past it, the larger of the two."""
    takacs, godunov = _lumped(asm1, "takacs"), _lumped(asm1, "godunov")
    _, f_peak = godunov._flux_peak(jnp.asarray(_X_MIN))
    pairs = [  # (upper, lower)
        (430.0, 475.0),    # upper dilute, rising branch
        (475.0, 430.0),    # upper denser, rising branch
        (2500.0, 1000.0),  # upper denser, straddling the peak
        (6000.0, 3000.0),  # upper denser, falling branch
    ]
    t = _interface_fluxes(takacs, *zip(*pairs, strict=True))
    g = _interface_fluxes(godunov, *zip(*pairs, strict=True))
    F = {x: _F(godunov, x) for pair in pairs for x in pair}
    assert t[0] == pytest.approx(F[430.0]) and g[0] == pytest.approx(F[430.0])
    assert t[1] == pytest.approx(F[430.0])
    assert g[1] == pytest.approx(F[475.0])
    assert t[2] == pytest.approx(min(F[2500.0], F[1000.0]))
    assert g[2] == pytest.approx(float(f_peak))
    assert float(f_peak) > max(F[2500.0], F[1000.0])
    assert t[3] == pytest.approx(F[6000.0])
    assert g[3] == pytest.approx(F[3000.0])


def test_godunov_settling_conserves_solids(asm1):
    """The settling divergence only moves solids between layers: summed over the
    column it vanishes (no flux through the top or the bottom), for an
    arbitrary, partly inverted profile."""
    clar = _lumped(asm1, "godunov")
    tss = jnp.asarray([6800.0, 2200.0, 430.0, 450.0, 433.0, 475.0, 90.0, 35.0, 21.0, 14.0])
    div = clar._settling_divergence(tss[:, None], jnp.asarray(_X_MIN), 0.4,
                                    factors=jnp.ones((1,)))
    assert float(jnp.sum(div)) == pytest.approx(0.0, abs=1e-9 * float(jnp.max(jnp.abs(div))))
    assert float(jnp.max(jnp.abs(div))) > 0.0


def test_interface_flux_validation(asm1):
    """An unrecognised interface_flux is rejected at construction."""
    with pytest.raises(ValueError, match="interface_flux"):
        TakacsClarifier(name="c", model=asm1, area=1.0, height=4.0,
                        overflow_Q=1.0, interface_flux="bogus")


def test_composition_mode_validation(asm1):
    """An unrecognised composition_mode is rejected at construction."""
    with pytest.raises(ValueError, match="composition_mode"):
        TakacsClarifier(name="c", model=asm1, area=1.0, height=4.0,
                        overflow_Q=1.0, composition_mode="bogus")


def test_lumped_tss_state_size_and_initial_state(asm1):
    """lumped_tss carries one TSS value per layer; the uniform seed is the
    default composition summed to TSS, identical in every layer."""
    lm = TakacsClarifier(name="lm", model=asm1, area=1500.0, height=4.0,
                         overflow_Q=18446.0, composition_mode="lumped_tss")
    assert lm.state_size == lm.n_layers
    init = lm.initial_state()
    assert init.shape == (lm.n_layers,)
    part_def = jnp.asarray([float(asm1.default_concentrations()[i])
                            for i in lm._part_indices])
    expected = float(jnp.sum(part_def * jnp.asarray(lm._part_tss_factors)))
    assert bool(jnp.allclose(init, expected))


def test_lumped_tss_blanket_seed_matches_per_species(asm1):
    """With init_underflow_Q the settled-blanket TSS profile is shared: the
    lumped seed equals the per-species seed summed to TSS layer by layer."""
    kw = dict(model=asm1, area=1500.0, height=4.0, underflow_Q=18446.0,
              init_underflow_Q=18446.0)
    ps = TakacsClarifier(name="ps", composition_mode="per_species", **kw)
    lm = TakacsClarifier(name="lm", composition_mode="lumped_tss", **kw)
    ps_tss = jnp.sum(
        ps.initial_state().reshape((ps.n_layers, ps._n_part))
        * jnp.asarray(ps._part_tss_factors)[None, :], axis=1)
    assert bool(jnp.allclose(lm.initial_state(), ps_tss))


def test_lumped_tss_rhs_matches_per_species_aggregated(asm1):
    """The lumped per-layer dTSS/dt equals the per-species dTSS/dt aggregated
    over species for the SAME total-TSS profile and inlet -- both apply the
    identical Takács flux/convection math to the total solids."""
    from aquakin.plant.streams import Stream

    C = asm1.concentrations({"XB_H": 2200.0, "XB_A": 120.0, "XS": 80.0,
                             "XI": 1100.0, "XP": 600.0, "XND": 5.0})
    Q_in, overflow = 36892.0, 18061.0
    kw = dict(model=asm1, area=1500.0, height=4.0, overflow_Q=overflow)
    ps = TakacsClarifier(name="ps", composition_mode="per_species", **kw)
    lm = TakacsClarifier(name="lm", composition_mode="lumped_tss", **kw)

    part_def = jnp.asarray([float(C[i]) for i in ps._part_indices])
    feed_tss = float(jnp.sum(part_def * jnp.asarray(ps._part_tss_factors)))
    # A non-uniform settled profile (dense bottom, clear top), bottom -> top.
    scales = jnp.asarray([3.0, 1.5, 1.2, 1.0, 1.0, 1.0, 0.4, 0.2, 0.05, 0.02])
    ps_state = (scales[:, None] * part_def[None, :]).reshape(-1)
    lm_state = scales * feed_tss

    params = asm1.default_parameters()
    inlet = Stream(Q=jnp.asarray(Q_in), C=C, model=asm1)
    d_lm = lm.rhs(jnp.asarray(0.0), lm_state, {"inlet": inlet}, params)
    d_ps = ps.rhs(jnp.asarray(0.0), ps_state, {"inlet": inlet}, params)
    d_ps_tss = jnp.sum(
        d_ps.reshape((ps.n_layers, ps._n_part))
        * jnp.asarray(ps._part_tss_factors)[None, :], axis=1)
    assert d_lm.shape == (lm.n_layers,)
    assert bool(jnp.all(jnp.isfinite(d_lm)))
    # Equal up to the per-species apportioning's 1e-12 denominator guard,
    # relative to the (large) flux magnitude.
    assert bool(jnp.allclose(d_lm, d_ps_tss, rtol=1e-9, atol=1e-6))


def test_lumped_tss_outputs_clarify_thicken_passthrough(asm1):
    """lumped_tss compute_outputs: particulates scale by the boundary-layer /
    feed TSS ratio (clarified overflow, thickened underflow), solubles pass
    through, and a zero feed is guarded."""
    from aquakin.plant.metrics import derived_TSS
    from aquakin.plant.streams import Stream

    lm = TakacsClarifier(name="lm", model=asm1, area=1500.0, height=4.0,
                         overflow_Q=18061.0, composition_mode="lumped_tss")
    C = asm1.concentrations({"XB_H": 2200.0, "XB_A": 120.0, "XS": 80.0,
                             "XI": 1100.0, "XP": 600.0, "XND": 5.0,
                             "SS": 42.0, "SNH": 17.0})
    feed_tss = float(derived_TSS(C, asm1))
    # Bottom (index 0) thickened, top (index n-1) clarified.
    lm_state = jnp.asarray([3.0, 1.5, 1.2, 1.0, 1.0, 1.0, 0.4, 0.2, 0.05, 0.02]) * feed_tss

    params = asm1.default_parameters()
    out = lm.compute_outputs(
        jnp.asarray(0.0), lm_state,
        {"inlet": Stream(Q=jnp.asarray(36892.0), C=C, model=asm1)}, params)
    eff_tss = float(derived_TSS(out["overflow"].C, asm1))
    und_tss = float(derived_TSS(out["underflow"].C, asm1))
    assert eff_tss < feed_tss          # clarified
    assert und_tss > feed_tss          # thickened
    # Particulate scaling is the boundary-layer / feed TSS ratio.
    assert eff_tss == pytest.approx(0.02 * feed_tss, rel=1e-6)
    assert und_tss == pytest.approx(3.0 * feed_tss, rel=1e-6)
    # Solubles pass through unchanged in both outlets.
    for sp, val in (("SS", 42.0), ("SNH", 17.0)):
        i = asm1.species_index[sp]
        assert float(out["overflow"].C[i]) == pytest.approx(val, rel=1e-9)
        assert float(out["underflow"].C[i]) == pytest.approx(val, rel=1e-9)

    # Zero-feed guard: no NaN/Inf, particulates fall back to feed passthrough.
    out0 = lm.compute_outputs(
        jnp.asarray(0.0), lm_state,
        {"inlet": Stream(Q=jnp.asarray(0.0), C=jnp.zeros((asm1.n_species,)),
                         model=asm1)}, params)
    assert bool(jnp.all(jnp.isfinite(out0["overflow"].C)))
    assert bool(jnp.all(jnp.isfinite(out0["underflow"].C)))


def test_lumped_tss_solids_mass(asm1):
    """In lumped mode solids_mass sums the per-layer TSS over the layer volumes,
    matching the per-species mass for the same total-TSS profile."""
    kw = dict(model=asm1, area=1500.0, height=4.0, overflow_Q=18061.0)
    ps = TakacsClarifier(name="ps", composition_mode="per_species", **kw)
    lm = TakacsClarifier(name="lm", composition_mode="lumped_tss", **kw)
    part_def = jnp.asarray([float(asm1.default_concentrations()[i])
                            for i in ps._part_indices])
    feed_tss = float(jnp.sum(part_def * jnp.asarray(ps._part_tss_factors)))
    scales = jnp.asarray([3.0, 1.5, 1.2, 1.0, 1.0, 1.0, 0.4, 0.2, 0.05, 0.02])
    lm_state = scales * feed_tss
    ps_state = (scales[:, None] * part_def[None, :]).reshape(-1)
    layer_volume = lm.area * lm.height / lm.n_layers
    assert float(lm.solids_mass(lm_state)) == pytest.approx(
        float(jnp.sum(lm_state)) * layer_volume, rel=1e-12)
    assert float(lm.solids_mass(lm_state)) == pytest.approx(
        float(ps.solids_mass(ps_state)), rel=1e-9)


def _check_rhs_gradient_against_fd(clar, asm1):
    """``jax.grad`` of ``sum(rhs**2)`` w.r.t. the clarifier state and the inlet
    flow equals a central finite difference of the same loss.

    The clarifier reads none of the model's kinetic parameters, so the state and
    the inlet flow are what its ``rhs`` depends on. The state is the seeded
    blanket scaled per entry by a random factor: the seed has equal layers, which
    puts the Takacs ``min`` flux exactly on a kink, where AD takes one branch and
    a central difference averages the two. A relative step of 1e-4 has a
    truncation error near 1e-9 here, so ``rel=1e-7`` leaves a wide margin.
    """
    import jax

    from aquakin.plant.streams import Stream

    rng = np.random.default_rng(0)
    state = clar.initial_state() * jnp.asarray(rng.uniform(0.8, 1.2, clar.state_size))
    C = asm1.concentrations({"XB_H": 2200.0, "XI": 1100.0, "SS": 40.0, "SNH": 25.0})
    params = asm1.default_parameters()
    q0 = 36892.0

    def loss(y, q):
        d = clar.rhs(jnp.asarray(0.0), y, {"inlet": Stream(Q=q, C=C, model=asm1)}, params)
        return jnp.sum(d ** 2)

    g_y, g_q = jax.grad(loss, argnums=(0, 1))(state, jnp.asarray(q0))
    direction = jnp.asarray(rng.uniform(0.5, 1.5, clar.state_size)) * state
    eps = 1e-4
    fd_y = (loss(state + eps * direction, q0) - loss(state - eps * direction, q0)) / (2 * eps)
    fd_q = (loss(state, q0 * (1 + eps)) - loss(state, q0 * (1 - eps))) / (2 * eps * q0)
    assert float(fd_y) != 0.0 and float(fd_q) != 0.0
    assert float(g_y @ direction) == pytest.approx(float(fd_y), rel=1e-7)
    assert float(g_q) == pytest.approx(float(fd_q), rel=1e-7)


def test_lumped_tss_grad_through_rhs(asm1):
    """The lumped-mode rhs gradient w.r.t. its state and inlet flow matches a
    central finite difference."""
    lm = TakacsClarifier(name="lm", model=asm1, area=1500.0, height=4.0,
                         overflow_Q=18061.0, composition_mode="lumped_tss")
    _check_rhs_gradient_against_fd(lm, asm1)


@pytest.fixture(scope="module")
def transient_balances(asm1):
    """``{mode: MassBalance}`` of COD and N over days 0.5-2 of a lone settler
    whose feed flow ramps down over day 0-1, so the blanket is still filling,
    fed solids whose N per g TSS differs from the model default."""
    C = asm1.concentrations(XND=20.0, XI=200.0)
    out = {}
    for mode in ("lumped_tss", "per_species"):
        plant = _clarifier_plant(asm1, C_inlet=C, Q_after=30000.0,
                                 composition_mode=mode)
        sol = plant.solve(t_span=(0.0, 2.0), t_eval=jnp.linspace(0.5, 2.0, 33),
                          rtol=1e-6, atol=1e-6)
        out[mode] = plant.mass_balance(sol, components=("COD", "N"))
    return out


def test_lumped_tss_mass_balance_notes_approximate_nitrogen(transient_balances):
    """A lumped_tss settler's blanket N is valued at the default solids
    composition, so off steady state its N closure misses by ~1e-3 whatever the
    sampling while COD closes; the balance says so on N only, and following the
    note's advice (per_species) closes N with no note."""
    lumped = transient_balances["lumped_tss"]
    # COD is exact in both modes: only the trapezoid sampling (~5e-5 at 33 points).
    assert abs(lumped["COD"].relative_imbalance) < 2e-4
    assert lumped["COD"].notes == []
    # N misses by an order of magnitude more than the sampling error ...
    assert abs(lumped["N"].relative_imbalance) > 5e-4
    # ... and carries the settler's note, which summary() prints.
    assert len(lumped["N"].notes) == 1
    note = lumped["N"].notes[0]
    assert "TakacsClarifier 'clar'" in note and "composition_mode='per_species'" in note
    assert f"note (N): {note}" in lumped.summary()

    exact = transient_balances["per_species"]
    assert abs(exact["N"].relative_imbalance) < 2e-4
    assert exact["N"].notes == [] and exact["COD"].notes == []
    assert "note (" not in exact.summary()


def test_inventory_caveats_name_n_and_p_only_in_lumped_mode(asm1):
    """The declared layout's caveats are what the balance reads: N and P for a
    lumped_tss settler, on every layer's TSS entry, and nothing for
    per_species."""
    kw = dict(model=asm1, area=1500.0, height=4.0, overflow_Q=18446.0)
    lumped = TakacsClarifier(name="a", composition_mode="lumped_tss", **kw)
    exact = TakacsClarifier(name="b", composition_mode="per_species", **kw)
    assert all(e.approximate for e in lumped.state_layout().entries)
    assert sorted(lumped.state_layout().caveats()) == ["N", "P"]
    assert exact.state_layout().caveats() == {}


@pytest.mark.parametrize("interface_flux", ["takacs", "godunov"])
def test_lumped_tss_plant_solve(asm1, interface_flux):
    """A lumped_tss clarifier integrates in a plant to a finite, clarifying
    steady-ish state (clarified effluent, thickened underflow), with either
    interface flux."""
    from aquakin.plant.metrics import derived_TSS
    from aquakin.plant.streams import Stream

    C = asm1.concentrations({"XB_H": 2200.0, "XB_A": 120.0, "XS": 80.0,
                             "XI": 1100.0, "XP": 600.0, "XND": 5.0})
    Q_in, overflow = 36892.0, 18061.0
    plant = Plant("clar_lumped", time_unit="d")
    clar = TakacsClarifier(name="clar", model=asm1, area=1500.0, height=4.0,
                           overflow_Q=overflow, composition_mode="lumped_tss",
                           interface_flux=interface_flux)
    plant.add_unit(clar)
    plant.add_influent("feed", InfluentSeries(
        t=jnp.asarray([0.0, 50.0]), Q=jnp.full((2,), Q_in),
        C=jnp.stack([C, C]), model=asm1), to="clar.inlet")
    sol = plant.solve(t_span=(0.0, 5.0), t_eval=jnp.asarray([0.0, 5.0]),
                      rtol=1e-5, atol=1e-3,
                      integrator=aquakin.IntegratorConfig(max_steps=200_000))
    assert jnp.all(jnp.isfinite(sol.state))

    st0, sz = plant._state_layout["clar"]
    assert sz == clar.n_layers
    tss = sol.state[-1, st0:st0 + sz]                 # bottom -> top
    assert float(tss[0]) > 10.0 * float(tss[-1])      # dense bottom, clear top
    assert bool(jnp.all(jnp.diff(tss) <= 1e-6))       # monotone non-increasing up

    out = clar.compute_outputs(
        jnp.asarray(5.0), tss,
        {"inlet": Stream(Q=jnp.asarray(Q_in), C=C, model=asm1)},
        plant.default_parameters())
    feed_tss = float(derived_TSS(C, asm1))
    assert float(derived_TSS(out["overflow"].C, asm1)) < 0.05 * feed_tss
    assert float(derived_TSS(out["underflow"].C, asm1)) > 1.5 * feed_tss


def test_soluble_holdup_state_size_and_initial_state(asm1):
    """Opt-in soluble holdup appends an (n_layers, n_soluble) tail block, leaving
    the particulate head block (and the no-holdup state_size) unchanged."""
    kw = dict(model=asm1, area=1500.0, height=4.0, underflow_Q=18446.0)
    base = TakacsClarifier(name="b", **kw)
    held = TakacsClarifier(name="h", soluble_holdup=True, **kw)
    assert held.state_size == base.state_size + held.n_layers * held._n_sol
    y0 = held.initial_state()
    assert y0.shape[0] == held.state_size
    # Head block is byte-identical to the no-holdup initial state.
    assert bool(jnp.allclose(y0[: base.state_size], base.initial_state()))


def test_soluble_holdup_steady_state_invariance(asm1):
    """A non-reacting soluble at the uniform = feed profile is a fixed point
    (rhs ~ 0) and both outlets carry the feed concentration -- so soluble holdup
    leaves every steady state unchanged."""
    from aquakin.plant.streams import Stream

    held = TakacsClarifier(name="h", model=asm1, area=1500.0, height=4.0,
                           underflow_Q=18446.0, soluble_holdup=True)
    C = asm1.concentrations({"SS": 50.0, "SNH": 25.0})
    inlet = Stream(Q=jnp.asarray(20000.0), C=C, model=asm1)
    params = asm1.default_parameters()
    sol_idx = held._sol_idx_arr
    # State: particulate blanket seed + every soluble layer at the feed value.
    part0 = held._particulate_initial_state()
    sol_feed = jnp.tile(C[sol_idx], held.n_layers)
    y = jnp.concatenate([part0, sol_feed])
    _, sol_d = held._unpack(held.rhs(jnp.asarray(0.0), y, {"inlet": inlet}, params))
    assert float(jnp.max(jnp.abs(sol_d))) < 1e-9      # soluble block is at rest
    outs = held.compute_outputs(jnp.asarray(0.0), y, {"inlet": inlet}, params)
    assert bool(jnp.allclose(outs["overflow"].C[sol_idx], C[sol_idx]))
    assert bool(jnp.allclose(outs["underflow"].C[sol_idx], C[sol_idx]))


def test_soluble_holdup_damps_vs_passthrough(asm1):
    """With holdup the overflow soluble is the (lagged) top layer, not the
    instantaneous feed: perturbing a held layer shifts the outlet, and a plant
    solve shows the overflow soluble lagging a step change that the no-holdup
    clarifier passes through instantly."""
    from aquakin.plant.streams import Stream

    held = TakacsClarifier(name="h", model=asm1, area=1500.0, height=4.0,
                           underflow_Q=18446.0, soluble_holdup=True)
    C = asm1.concentrations({"SS": 50.0})
    inlet = Stream(Q=jnp.asarray(20000.0), C=C, model=asm1)
    params = asm1.default_parameters()
    sol_idx = held._sol_idx_arr
    part0 = held._particulate_initial_state()
    y = jnp.concatenate([part0, jnp.tile(C[sol_idx], held.n_layers)])
    base_over = held.compute_outputs(jnp.asarray(0.0), y, {"inlet": inlet}, params)[
        "overflow"].C[sol_idx]
    # Bump the first soluble in the TOP layer (overflow boundary) by +5.
    top0 = held._part_block_size + (held.n_layers - 1) * held._n_sol
    y_pert = y.at[top0].add(5.0)
    pert_over = held.compute_outputs(jnp.asarray(0.0), y_pert, {"inlet": inlet}, params)[
        "overflow"].C[sol_idx]
    assert float(pert_over[0] - base_over[0]) == pytest.approx(5.0, rel=1e-9)

    # Plant solve: step the influent SS up; the held overflow must lag the feed
    # at a short time (whereas a no-holdup clarifier equals the feed instantly).
    Q_in, overflow = 36892.0, 18446.0
    C_lo = asm1.concentrations({"XB_H": 2200.0, "XI": 1100.0, "SS": 10.0})
    C_hi = asm1.concentrations({"XB_H": 2200.0, "XI": 1100.0, "SS": 200.0})
    plant = Plant("clar_hold", time_unit="d")
    clar = TakacsClarifier(name="clar", model=asm1, area=1500.0, height=4.0,
                           underflow_Q=overflow, soluble_holdup=True)
    plant.add_unit(clar)
    plant.add_influent("feed", InfluentSeries(
        t=jnp.asarray([0.0, 0.0, 50.0]), Q=jnp.full((3,), Q_in),
        C=jnp.stack([C_lo, C_hi, C_hi]), model=asm1), to="clar.inlet")
    sol = plant.solve(t_span=(0.0, 0.05), t_eval=jnp.asarray([0.0, 0.05]),
                      rtol=1e-5, atol=1e-4,
                      integrator=aquakin.IntegratorConfig(max_steps=200_000))
    assert jnp.all(jnp.isfinite(sol.state))
    SS_idx = asm1.species_index["SS"]
    out = clar.compute_outputs(
        jnp.asarray(0.05), sol.state[-1],
        {"inlet": Stream(Q=jnp.asarray(Q_in), C=C_hi, model=asm1)},
        plant.default_parameters())
    # Overflow SS still well below the 200 feed shortly after the step: holdup.
    assert float(out["overflow"].C[SS_idx]) < 150.0


def test_soluble_holdup_grad_through_rhs(asm1):
    """The soluble-holdup rhs gradient w.r.t. its state (particulate and held
    soluble layers) and inlet flow matches a central finite difference."""
    held = TakacsClarifier(name="h", model=asm1, area=1500.0, height=4.0,
                           overflow_Q=18061.0, soluble_holdup=True)
    _check_rhs_gradient_against_fd(held, asm1)


def test_controlled_split_helper():
    """Shared overflow/underflow split helper used by both clarifiers."""
    from aquakin.plant._flow_split import (
        split_controlled_flows,
        validate_controlled_split,
    )

    # Exactly one of overflow/underflow must be set.
    with pytest.raises(ValueError, match="exactly one"):
        validate_controlled_split("X", None, None)
    with pytest.raises(ValueError, match="exactly one"):
        validate_controlled_split("X", 1.0, 2.0)
    with pytest.raises(ValueError, match="non-negative"):
        validate_controlled_split("X", None, -1.0)
    validate_controlled_split("X", None, 5.0)  # ok

    Q_in = jnp.asarray(100.0)
    # Fixed underflow -> overflow is the remainder.
    o, u = split_controlled_flows(None, 30.0, Q_in, clamp=True)
    assert float(o) == pytest.approx(70.0) and float(u) == pytest.approx(30.0)
    # Fixed overflow -> underflow is the remainder.
    o, u = split_controlled_flows(40.0, None, Q_in, clamp=True)
    assert float(o) == pytest.approx(40.0) and float(u) == pytest.approx(60.0)
    # clamp keeps both in [0, Q_in] when the feed dips below the setpoint.
    o, u = split_controlled_flows(None, 30.0, jnp.asarray(20.0), clamp=True)
    assert 0.0 <= float(o) <= 20.0 and 0.0 <= float(u) <= 20.0
    # clamp=False leaves the split affine (overflow may exceed Q_in).
    o, u = split_controlled_flows(None, 30.0, jnp.asarray(20.0), clamp=False)
    assert float(o) == pytest.approx(-10.0)  # 20 - 30, affine


def test_build_bsm1_takacs_defaults_to_reference_settler(asm1):
    """build_bsm1(use_takacs=True) follows the BSM1 reference secondary settler
    settler1dv4 (MODELTYPE=0): the solubles are held through the layers and the
    particulate phase is lumped TSS with the feed-scaled outlet composition.
    These are dynamic-only properties (the steady state is invariant to them).
    The BSM2 settler1dv5_bsm2 is lumped TSS as well; ``per_species`` has no
    reference counterpart. The one deliberate departure is the interface flux:
    Godunov by default, the reference Takács rule on request."""
    from aquakin.plant.bsm import build_bsm1

    cl = build_bsm1(model=asm1, use_takacs=True).units["clarifier"]
    assert isinstance(cl, TakacsClarifier)
    assert cl.composition_mode == "lumped_tss"
    assert cl.soluble_holdup is True
    assert cl.interface_flux == "godunov"  # the deliberate departure from settler1dv4
    takacs = build_bsm1(model=asm1, use_takacs=True, settler_interface_flux="takacs")
    assert takacs.units["clarifier"].interface_flux == "takacs"

    # The settings remain overridable for the BSM2-style settler.
    cl2 = build_bsm1(model=asm1, use_takacs=True,
                     settler_composition_mode="per_species",
                     settler_soluble_holdup=False).units["clarifier"]
    assert cl2.composition_mode == "per_species"
    assert cl2.soluble_holdup is False


def test_build_bsm2_defaults_to_reference_settler(asm1):
    """build_bsm2 follows the BSM2 reference secondary settler settler1dv5_bsm2
    by default -- lumped TSS with the solubles held through the ten layers --
    except for the interface flux: Godunov by default, the reference Takács rule
    on request. The old per_species, pass-through settler stays available."""
    from aquakin.plant.bsm import build_bsm2

    cl = build_bsm2().units["settler"]
    assert isinstance(cl, TakacsClarifier)
    assert cl.composition_mode == "lumped_tss"
    assert cl.soluble_holdup is True
    assert cl.interface_flux == "godunov"  # the deliberate departure from settler1dv5_bsm2
    assert build_bsm2(settler_interface_flux="takacs").units["settler"].interface_flux == "takacs"

    cl2 = build_bsm2(settler_composition_mode="per_species",
                     settler_soluble_holdup=False).units["settler"]
    assert cl2.composition_mode == "per_species"
    assert cl2.soluble_holdup is False


@pytest.mark.parametrize("composition_mode", ["per_species", "lumped_tss"])
@pytest.mark.parametrize("init_underflow_Q", [None, 18446.0])
@pytest.mark.parametrize("soluble_holdup", [False, True])
def test_initial_state_is_concrete_under_tracing(
    asm1, composition_mode, init_underflow_Q, soluble_holdup
):
    """``initial_state`` is built from constants only, so calling it inside a
    ``jax.jit`` trace (as ``Plant.solve`` does for its default ``atol``) neither
    raises a ConcretizationTypeError nor changes the seed (issue #594)."""
    import jax

    clar = TakacsClarifier(name="c", model=asm1, area=1500.0, height=4.0,
                           underflow_Q=18446.0, init_underflow_Q=init_underflow_Q,
                           composition_mode=composition_mode,
                           soluble_holdup=soluble_holdup)
    eager = clar.initial_state()
    traced = jax.jit(lambda: clar.initial_state())()
    assert traced.shape == (clar.state_size,)
    assert bool(jnp.array_equal(traced, eager))


def test_plant_default_atol_is_concrete_under_tracing(asm1):
    """The default ``atol`` ``Plant.solve`` forms from a concrete ``y0`` stays
    concrete inside a ``jax.jit`` trace (so tolerance-dependent host setup, like
    the colored adjoint builder, can read it) and equals the eager value."""
    import jax

    from aquakin.integrate._common import default_atol

    plant = _clarifier_plant(asm1)
    plant._build_state_layout()
    y0 = plant.initial_state()
    seen = {}

    def f():
        atol = plant._default_atol(y0)
        seen["concrete"] = not is_traced(atol)
        return atol

    traced = jax.jit(f)()
    assert seen["concrete"]
    assert bool(jnp.array_equal(traced, default_atol(y0, plant.initial_state())))


@pytest.mark.slow
def test_takacs_solve_is_jittable_and_differentiable(asm1):
    """``jax.jit`` and ``jax.grad`` of a short ``Plant.solve`` through the
    reference settler configuration (lumped TSS, soluble holdup) with the default
    ``atol``. The default tolerance formed inside the trace must equal the one
    formed eagerly and passed explicitly, so the traced value and gradient match
    that path exactly (issue #594). The first call is a jitted gradient w.r.t.
    ``y0``, so the colored adjoint builder is built while the default ``atol`` is
    a tracer.

    None of this depends on the plant's size, so it runs on the one-clarifier
    plant. The colored-backward size gate is lowered on this instance so the
    colored builder is built wherever the gate sits. The gradient w.r.t.
    the overflow setpoint (the one plant parameter the clarifier reads) matches a
    central finite difference: steps of 1e-3 and 1e-4 of the setpoint agree to
    about 1e-6, so ``rel=1e-5``."""
    import jax

    from aquakin.integrate._common import default_atol

    plant = _clarifier_plant(asm1, composition_mode="lumped_tss", soluble_holdup=True)
    plant._COLORED_MIN_STATES = 2                   # this instance only
    plant._build_state_layout()
    y0 = plant.initial_state()
    p0 = plant.parameter_values({})
    atol0 = default_atol(y0, plant.initial_state())
    T = 0.05

    def loss(p, atol=None, y=y0):
        s = plant.solve((0.0, T), t_eval=jnp.asarray([T]), params=p, y0=y, atol=atol)
        return jnp.sum(s.final_state ** 2)

    assert plant._colored._adjoint_builder is None
    g_y0 = jax.jit(jax.grad(lambda y: loss(p0, y=y)))(y0)
    assert plant._colored._adjoint_builder is not None
    assert bool(jnp.all(jnp.isfinite(g_y0)))
    assert float(jnp.max(jnp.abs(g_y0))) > 0.0

    v_default = jax.jit(loss)(p0)
    v_explicit = jax.jit(lambda p: loss(p, atol0))(p0)
    assert float(v_default) == float(v_explicit)

    g_default = jax.grad(loss)(p0)
    g_explicit = jax.grad(lambda p: loss(p, atol0))(p0)
    assert bool(jnp.array_equal(g_default, g_explicit))

    k = plant.parameter_index("clar.overflow_Q")
    h = 1e-3 * float(p0[k])
    fd = (float(loss(p0.at[k].add(h))) - float(loss(p0.at[k].add(-h)))) / (2 * h)
    assert fd != 0.0
    assert float(g_default[k]) == pytest.approx(fd, rel=1e-5)


def test_lumped_outlets_carry_the_blanket_when_the_feed_has_no_solids(asm1):
    """With a solids-free feed the lumped-TSS outlets had no feed composition to
    scale and carried no solids, while the settler state still lost the solids
    its outlets draw: the mass vanished. The TSS the outlets carry now equals
    what the blanket loses (the layers only exchange solids among themselves),
    each outlet at its boundary layer's TSS."""
    names = list(asm1.species)
    clar = TakacsClarifier(name="c", model=asm1, area=1500.0, height=4.0,
                           underflow_Q=18831.0, composition_mode="lumped_tss")
    blanket = jnp.asarray(np.linspace(6000.0, 10.0, clar.n_layers))
    clear = np.zeros(len(names))
    clear[names.index("SS")], clear[names.index("SNH")] = 50.0, 20.0
    feed = {"inlet": Stream(
        Q=jnp.asarray(36892.0), C=jnp.asarray(clear), model=asm1)}
    out = clar.compute_outputs(jnp.asarray(0.0), blanket, feed, None)
    layer_volume = 1500.0 * 4.0 / clar.n_layers
    blanket_loss = -float(np.sum(np.asarray(clar.rhs(jnp.asarray(0.0), blanket, feed, None))))
    blanket_loss *= layer_volume

    def tss(C):
        return float(np.sum(np.asarray(C)[clar._part_indices] * np.asarray(clar._factors_arr)))

    leaving = sum(float(s.Q) * tss(s.C) for s in out.values())
    assert leaving == pytest.approx(blanket_loss, rel=1e-10)
    assert tss(out["underflow"].C) == pytest.approx(6000.0, rel=1e-12)
    assert tss(out["overflow"].C) == pytest.approx(10.0, rel=1e-12)


def test_lumped_outlets_fall_back_to_the_tss_factor_when_the_defaults_hold_no_solids(
    sbr_model,
):
    """A model whose default concentrations hold no solids gives no default
    composition to discharge a blanket at, so a unit of TSS is shared equally
    among the species that count towards it: with B alone (TSS factor 2) the
    outlets carry B at half the boundary layer's TSS."""
    clar = TakacsClarifier(name="c", model=sbr_model, area=10.0, height=2.0, underflow_Q=1.0,
                           particulate_species=["B"], tss_factors={"B": 2.0},
                           composition_mode="lumped_tss", n_layers=4, feed_layer=1)
    blanket = jnp.asarray([400.0, 300.0, 200.0, 100.0])
    feed = {"inlet": Stream(Q=jnp.asarray(2.0), C=jnp.asarray([5.0, 0.0]), model=sbr_model)}
    out = clar.compute_outputs(jnp.asarray(0.0), blanket, feed, None)
    B = sbr_model.species_index["B"]
    assert float(out["underflow"].C[B]) == pytest.approx(200.0, rel=1e-12)
    assert float(out["overflow"].C[B]) == pytest.approx(50.0, rel=1e-12)


def _zero_default_solids_model():
    from aquakin.core.compiler import compile_model
    from aquakin.schema.loader import parse_model_yaml
    from aquakin.schema.model_spec import ModelSpec

    doc = parse_model_yaml(
        """
model: {name: zero_default_solids, version: "1.0", description: "zero default solids", references: []}
species:
  - {name: S, description: "Soluble", default_concentration: 1.0, units: "g/m3"}
  - {name: X1, description: "Particulate 1", default_concentration: 0.0, units: "g/m3"}
  - {name: X2, description: "Particulate 2", default_concentration: 0.0, units: "g/m3"}
parameters:
  k: {value: 0.0, units: "1/d"}
reactions:
  - name: decay
    rate: "k * [X1]"
    stoichiometry: {X1: -1.0, S: 1.0}
"""
    )
    return compile_model(ModelSpec.model_validate(doc))


def test_per_species_settled_start_splits_blanket_tss_equally_when_defaults_hold_no_solids():
    """With zero default solids, a per-species settled start shares each
    layer's TSS equally among the counted particulates (matching the lumped
    outlet fallback), so each layer's weighted sum equals its target TSS."""
    model = _zero_default_solids_model()
    clar = TakacsClarifier(
        name="c",
        model=model,
        area=10.0,
        height=4.0,
        n_layers=6,
        particulate_species=["X1", "X2"],
        tss_factors={"X1": 1.0, "X2": 2.0},
        underflow_Q=50.0,
        init_underflow_Q=50.0,
        composition_mode="per_species",
    )
    expected_per_tss = np.array([0.5, 0.25])  # (1/1)/2 and (1/2)/2
    assert np.allclose(np.asarray(clar._solids_per_tss), expected_per_tss, rtol=1e-12, atol=0.0)
    assert np.allclose(
        np.asarray(clar._equal_solids_per_tss()), expected_per_tss, rtol=1e-12, atol=0.0
    )

    y0 = np.asarray(clar.initial_state())
    part = y0[: clar.n_layers * clar._n_part].reshape(clar.n_layers, clar._n_part)
    factors = np.array([1.0, 2.0])
    target_tss = clar._initial_blanket_tss(0.0, 50.0)

    for layer in range(clar.n_layers):
        tss_share = part[layer] * factors
        assert float(np.sum(tss_share)) == pytest.approx(float(target_tss[layer]), rel=1e-12)
        assert float(tss_share[0]) == pytest.approx(float(target_tss[layer]) / 2.0, rel=1e-12)
        assert float(tss_share[1]) == pytest.approx(float(target_tss[layer]) / 2.0, rel=1e-12)


def test_per_species_settled_start_returns_zeros_when_no_particulates_count():
    """When defaults hold no solids and no particulate carries a nonzero TSS
    factor, the per-species settled start and helper both return zeros."""
    model = _zero_default_solids_model()
    clar = TakacsClarifier(
        name="c",
        model=model,
        area=10.0,
        height=4.0,
        n_layers=6,
        particulate_species=["X1", "X2"],
        tss_factors={"X1": 0.0, "X2": 0.0},
        underflow_Q=50.0,
        init_underflow_Q=50.0,
        composition_mode="per_species",
    )
    assert np.array_equal(np.asarray(clar._equal_solids_per_tss()), np.zeros(2))
    assert np.array_equal(np.asarray(clar._solids_per_tss), np.zeros(2))
    y0 = np.asarray(clar.initial_state())
    assert np.array_equal(y0[: clar.n_layers * clar._n_part], np.zeros(clar.n_layers * 2))


@pytest.mark.parametrize(
    ("part_units", "tss_units", "stoich_w", "expected_part_factor"),
    [
        ("kg_COD/m3", "g_TSS/m3", -750.0, 750.0),
        ("kg_COD/m3", "kg_TSS/m3", -0.75, 750.0),
        ("g_COD/m3", "kg_TSS/m3", -0.00075, 0.75),
    ],
)
def test_a2o_and_bsm1_settlers_do_not_double_scale_mixed_unit_lumped_tss(
    part_units, tss_units, stoich_w, expected_part_factor
):
    """build_a2o and build_bsm1 give the settler lumped_tss_weights as g TSS per
    model unit of each particulate, flagged tss_factors_per_model_unit, so
    TakacsClarifier._resolve_species_indices applies them as given: each solid
    is on the g/m3 basis exactly once for mixed-unit models."""
    from aquakin.core.compiler import compile_model
    from aquakin.plant.a2o import build_a2o
    from aquakin.plant.bsm.bsm1 import build_bsm1
    from aquakin.plant.cstr import Aeration
    from aquakin.schema.loader import parse_model_yaml
    from aquakin.schema.model_spec import ModelSpec

    doc = parse_model_yaml(
        f"""
model: {{name: mixed_lumped_settler, version: "1.0", description: "mixed", references: []}}
species:
  - {{name: SO2, description: "O2", default_concentration: 2.0, units: "g_O2/m3"}}
  - {{name: XS, description: "XS", default_concentration: 0.1, units: "{part_units}"}}
  - {{name: XH, description: "XH", default_concentration: 0.1, units: "{part_units}"}}
  - {{name: XTSS, description: "TSS", default_concentration: 150.0, units: "{tss_units}", lumped_tss: true}}
parameters:
  k: {{value: 0.0, units: "1/d"}}
reactions:
  - {{name: r_xs, rate: "k * [XS]", stoichiometry: {{XS: -1.0, XTSS: {stoich_w}}}}}
  - {{name: r_xh, rate: "k * [XH]", stoichiometry: {{XH: -1.0, XTSS: {stoich_w}}}}}
"""
    )
    model = compile_model(ModelSpec.model_validate(doc))
    aer = {f"tank{i}": Aeration(kla=240.0, species="SO2") for i in (3, 4, 5)}
    for clar in (build_a2o(model).units["clarifier"], build_bsm1(model, aeration=aer).units["clarifier"]):
        assert clar.tss_factors_per_model_unit is True
        assert clar.tss_factors["XS"] == pytest.approx(expected_part_factor, rel=1e-12)
        assert clar.tss_factors["XH"] == pytest.approx(expected_part_factor, rel=1e-12)
        assert clar.tss_factors["XTSS"] == 0.0
        part = dict(zip(clar.particulate_species, clar._part_tss_factors, strict=True))
        assert part["XS"] == pytest.approx(expected_part_factor, rel=1e-12)
        assert part["XH"] == pytest.approx(expected_part_factor, rel=1e-12)
        assert part["XTSS"] == 0.0
