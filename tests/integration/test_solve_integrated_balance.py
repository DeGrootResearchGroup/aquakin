"""The mass balance integrated by the solve: ``Plant.solve(balance=True)``.

With ``balance=True`` the solve integrates every boundary flux of the mass
balance (influents, doses, unit outputs, reactions, aeration transfer, vented
gas) on its own steps and stages, beside the states and outside their error
control. The states are the plain solve's, bit for bit; the balance closes to
the solver's accuracy and no longer depends on the saved times.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import Aeration, CSTRUnit, Plant
from aquakin.utils.composition import canonical_content
from tests.helpers import dosed_tank_plant, single_cstr_plant

COMPONENTS = ("COD", "N")


def _totals(mb, components=COMPONENTS):
    """Every flux total of a balance, per component."""
    return {q: (mb[q].inflow, mb[q].outflow, mb[q].gas) for q in components}


@pytest.fixture(scope="module")
def dosed_tank(asm1):
    """The aerated ASM1 tank on a varying influent and a feedback carbon dose,
    solved over one day with and without ``balance=True`` at a coarse and a
    fine save grid: every kind of boundary flux but a vented gas."""
    plant, *_ = dosed_tank_plant(asm1)
    solves = {}
    for n in (5, 41):
        t_eval = jnp.linspace(0.0, 1.0, n)
        solves[n] = (
            plant.solve(t_span=(0.0, 1.0), t_eval=t_eval),
            plant.solve(t_span=(0.0, 1.0), t_eval=t_eval, balance=True),
        )
    return plant, solves


def test_balance_leaves_the_states_bit_identical(dosed_tank):
    """The boundary fluxes are integrated outside the Newton system and the
    error control, so the saved states and their parameters are the plain
    solve's exactly, at every save grid; the plain solve integrates none."""
    _, solves = dosed_tank
    for plain, integrated in solves.values():
        assert np.array_equal(np.asarray(plain.state), np.asarray(integrated.state))
        assert np.array_equal(np.asarray(plain.t), np.asarray(integrated.t))
        assert plain.boundary_flux is None
        assert integrated.boundary_flux.values.shape == (
            plain.t.shape[0],
            integrated.boundary_flux.layout.size,
        )


def test_the_integrated_balance_closes_whatever_the_save_grid(dosed_tank):
    """In − out − gas − accumulation is the solve's own residual (its stage
    solves' Newton tolerance), about 1e-11 here, so 1e-8 is two decades of
    margin; the trapezoid over 5 saves leaves a percent. The flux totals do
    not depend on the saved times: the default Kvaerno3 does not step onto
    them, so both grids integrate the same steps, from the same first to the
    same last saved time."""
    plant, solves = dosed_tank
    coarse_plain, coarse = solves[5]
    _, fine = solves[41]
    mb_coarse = plant.mass_balance(coarse, effluent_ports=["tank.out"], components=COMPONENTS)
    mb_fine = plant.mass_balance(fine, effluent_ports=["tank.out"], components=COMPONENTS)
    trapezoid = plant.mass_balance(
        coarse_plain, effluent_ports=["tank.out"], components=COMPONENTS
    )
    for q in COMPONENTS:
        assert abs(mb_coarse[q].relative_imbalance) < 1e-8
        assert abs(mb_fine[q].relative_imbalance) < 1e-8
    assert abs(trapezoid["COD"].relative_imbalance) > 1e-4  # what the trapezoid leaves
    for q in COMPONENTS:
        np.testing.assert_allclose(_totals(mb_coarse)[q], _totals(mb_fine)[q], rtol=1e-12)
    assert mb_coarse["COD"].inflow_by_source.keys() == trapezoid["COD"].inflow_by_source.keys()
    assert mb_coarse.fluxes == "solve" and trapezoid.fluxes == "saved times"
    assert "fluxes integrated by the solve (balance=True)" in mb_coarse.summary()
    assert "solve with balance=True to integrate them" in trapezoid.summary()


def test_the_integrated_balance_reads_every_term_the_trapezoid_does(dosed_tank):
    """Term by term (influent, dose, outlet, aeration oxygen, reaction,
    denitrification), the integrated balance is the limit of the trapezoid:
    over 401 saves the trapezoid's own error is at most 2e-3 on these terms
    (its closure 1.5e-4; over 41 saves the reaction term is 14 % off), so
    5e-3 checks that both integrate the same boundary terms."""
    plant, solves = dosed_tank
    _, integrated = solves[41]
    plain = plant.solve(t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, 401))
    kw = dict(effluent_ports=["tank.out"], components=COMPONENTS)
    trapezoid, solved = plant.mass_balance(plain, **kw), plant.mass_balance(integrated, **kw)
    for source, grams in trapezoid["COD"].inflow_by_source.items():
        assert solved["COD"].inflow_by_source[source] == pytest.approx(grams, rel=5e-3)
    assert solved["COD"].outflow == pytest.approx(trapezoid["COD"].outflow, rel=5e-3)
    for term in ("aeration_O2", "reaction_COD", "denitrification_N2"):
        assert solved.gas_detail[term] == pytest.approx(trapezoid.gas_detail[term], rel=5e-3)


def test_integrated_inflow_is_the_closed_form(sbr_model):
    """A constant feed of ``Q = 10`` carrying ``A = 1`` (1 g COD each) for
    ``T = 50`` brings in exactly ``Q·A·T = 500`` g COD; the integrated balance
    of the single tank closes to the solve's accuracy."""
    plant = single_cstr_plant(sbr_model)
    sol = plant.solve(t_span=(0.0, 50.0), t_eval=jnp.linspace(0.0, 50.0, 3), balance=True)
    mb = plant.mass_balance(sol, components=("COD",))
    content = canonical_content(sbr_model, "COD", electron_acceptor_cod=False)
    assert mb["COD"].inflow == pytest.approx(10.0 * 1.0 * float(content[0]) * 50.0, rel=1e-12)
    assert abs(mb["COD"].relative_imbalance) < 1e-8


def test_the_window_starts_at_the_first_saved_time(sbr_model):
    """Saved from 20 of a solve that starts at 0, the balance is of the 30 s
    between the first and the last saved time: 300 g of the 500 fed."""
    plant = single_cstr_plant(sbr_model)
    sol = plant.solve(t_span=(0.0, 50.0), t_eval=jnp.asarray([20.0, 35.0, 50.0]), balance=True)
    mb = plant.mass_balance(sol, components=("COD",))
    assert mb.window == (20.0, 50.0)
    assert mb["COD"].inflow == pytest.approx(300.0, rel=1e-12)
    assert abs(mb["COD"].relative_imbalance) < 1e-8


def test_the_gas_stripped_in_the_solve_is_its_transfer_times_the_volume(asm1):
    """A 100 m3 tank whose aeration strips ammonia at ``0.05 kLa``: the nitrogen
    that leaves as gas with it is ``int 0.05 kLa [SNH] V dt`` g, integrated by
    hand over 1601 saves, and the integrated balances close with it."""
    plant = Plant("stripping", time_unit="d")
    aeration = Aeration(kla=100.0, stripped={"SNH": 0.05})
    plant.add_unit(CSTRUnit("tank", asm1, 100.0, ["in"], conditions={"T": 293.15}, aeration=aeration))
    feed = asm1.influent({"SS": 60.0, "SNH": 40.0, "SALK": 7.0}, Q=200.0, base="zero")
    plant.add_influent("feed", feed, to="tank.in")
    t = jnp.linspace(0.0, 1.0, 1601)
    sol = plant.solve(t_span=(0.0, 1.0), t_eval=t, balance=True)
    mb = plant.mass_balance(sol, components=COMPONENTS)
    # The trapezoid is off by 7.6e-6 here, and by four times that at half the saves.
    ammonia = np.asarray(sol.C_named("tank", "SNH"))
    stripped = float(np.trapezoid(0.05 * 100.0 * ammonia * 100.0, t))
    assert mb.gas_detail["stripped_N"] == pytest.approx(stripped, rel=2e-5)
    assert stripped > 0.1 * mb["N"].inflow
    for q in COMPONENTS:
        assert abs(mb[q].relative_imbalance) < 1e-6, q


@pytest.mark.parametrize("feed", ["continuous", "batch"])
def test_an_sbr_balance_is_exact_on_the_event_route(make_small_sbr_plant, feed):
    """The SBR solves segment by segment between its phase switches
    (``events=``); the driver carries the integrated fluxes across the
    segments and applies no reset to them. The states are the plain solve's,
    and the balance closes to the solve's accuracy whatever the save grid:
    there is no trapezoid across a switch to split."""
    plant = make_small_sbr_plant(feed)
    totals = []
    for n in (11, 271):
        t_eval = jnp.linspace(0.0, 270.0, n)
        kw = dict(t_span=(0.0, 270.0), t_eval=t_eval, rtol=1e-9, atol=1e-11)
        plain, integrated = plant.solve(**kw), plant.solve(**kw, balance=True)
        assert np.array_equal(np.asarray(plain.state), np.asarray(integrated.state))
        mb = plant.mass_balance(integrated, components=("COD",))
        assert abs(mb["COD"].relative_imbalance) < 1e-7  # 1.6e-9 measured
        totals.append(_totals(mb, ("COD",))["COD"])
    np.testing.assert_allclose(totals[0], totals[1], rtol=1e-12)


def test_an_sbr_balance_holds_at_order_5_and_with_only_the_end_saved(make_small_sbr_plant):
    """Kvaerno5 steps onto the save grid (its dense output is only third
    order), which on the event route lands the state's own right-hand side on
    it: the states stay the plain solve's and the balance closes. Saving only
    the end (``t_eval=None``) integrates the same fluxes to it, so its single
    row equals the last row of the gridded solve."""
    plant = make_small_sbr_plant("continuous")
    kw = dict(t_span=(0.0, 54.0), rtol=1e-9, atol=1e-11,
              integrator=aquakin.IntegratorConfig(order=5))
    t_eval = jnp.linspace(0.0, 54.0, 7)
    plain = plant.solve(**kw, t_eval=t_eval)
    gridded = plant.solve(**kw, t_eval=t_eval, balance=True)
    assert np.array_equal(np.asarray(plain.state), np.asarray(gridded.state))
    mb = plant.mass_balance(gridded, components=("COD",))
    assert abs(mb["COD"].relative_imbalance) < 1e-7
    end_only = plant.solve(**kw, balance=True)
    assert end_only.boundary_flux.values.shape[0] == 1
    np.testing.assert_allclose(
        np.asarray(end_only.boundary_flux.values[-1]),
        np.asarray(gridded.boundary_flux.values[-1]),
        rtol=1e-8,
    )


def _tank(t, a0, b0):
    """The single tank's closed form (dilution 0.1, decay 0.1, feed A = 1):
    ``A = 0.5 + c e^{-0.2t}``, ``B = 0.5 - c e^{-0.2t} + (b0 - 0.5 + c) e^{-0.1t}``,
    ``c = a0 - 0.5``."""
    c = a0 - 0.5
    return 0.5 + c * np.exp(-0.2 * t), 0.5 - c * np.exp(-0.2 * t) + (b0 - 0.5 + c) * np.exp(-0.1 * t)


def test_state_events_crossing_in_one_step_carry_the_integrals(sbr_model):
    """Two state events whose roots fall inside one step (t = 3 and 3.001):
    the driver solves the segment again to fire the earlier first, and keeps
    only the integrals of the solve it keeps. The states and the event times
    are the plain solve's. The resets are not fluxes: B set to 0 and A to 0.2
    move ``V·(0.2 − A) − V·B`` grams of COD at their roots, so the integrated
    balance misses exactly that. The model is linear, so its stage solves are
    exact and the match is to the event roots' location (1e-6 of it). At rtol =
    1e-6 one step spans both roots, so the earlier is found by a second solve:
    keeping the first solve's integrals instead is off by the millisecond of
    flux between the roots (6e-3 g), and losing a segment's integrals fails too."""
    from aquakin.integrate.events import Event

    plant = single_cstr_plant(sbr_model)
    t_early, t_late = 3.0, 3.001
    b = _tank(t_early, 0.2, 0.0)[1]
    a = _tank(t_late, 0.2, 0.0)[0]
    events = [
        Event(cond_fn=lambda t, y, _: y[0] - a, direction=1,
              apply=lambda t, y, _: y.at[0].set(0.2), name="late"),
        Event(cond_fn=lambda t, y, _: y[1] - b, direction=1,
              apply=lambda t, y, _: y.at[1].set(0.0), name="early"),
    ]
    kw = dict(t_span=(0.0, 4.0), t_eval=jnp.asarray([0.0, 2.0, 4.0]), y0=jnp.asarray([0.2, 0.0]),
              events=events, rtol=1e-6, atol=1e-9)
    plain, integrated = plant.solve(**kw), plant.solve(**kw, balance=True)
    assert [name for _, name in integrated.events_log] == ["early", "late"]
    assert integrated.events_log == plain.events_log
    assert np.array_equal(np.asarray(plain.state), np.asarray(integrated.state))
    mb = plant.mass_balance(integrated, components=("COD",))["COD"]
    moved = 100.0 * ((0.2 - a) + (0.0 - b))  # COD 1 g per unit of A and of B
    assert mb.imbalance == pytest.approx(-moved, rel=1e-6)


def test_integrated_fluxes_are_on_the_native_clock(sbr_model):
    """A solve reported in minutes integrates the same grams as one on the
    plant's own clock (seconds): the fluxes are per native time unit."""
    plant = single_cstr_plant(sbr_model)
    native = plant.solve(t_span=(0.0, 60.0), t_eval=jnp.asarray([0.0, 60.0]), balance=True)
    minutes = plant.solve(
        t_span=(0.0, 1.0), t_eval=jnp.asarray([0.0, 1.0]), time_unit="min", balance=True
    )
    a = plant.mass_balance(native, components=("COD",))["COD"]
    b = plant.mass_balance(minutes, components=("COD",))["COD"]
    assert b.inflow == pytest.approx(a.inflow, rel=1e-12)
    assert b.outflow == pytest.approx(a.outflow, rel=1e-9)


def test_the_integrated_outflow_gradient_matches_the_closed_form(simple_model):
    """Reverse mode through the solve (``method='through_solve'``): the tank's
    integrated outflow of A, ``Q ∫ A dt`` with ``A(t) = A∞ + (A0 − A∞)
    e^{−(D + k) t}``, ``D = Q/V``, ``A∞ = D/(D + k)``, differentiated in ``k``
    against the same derivative of the closed form."""
    plant = single_cstr_plant(simple_model)
    plant.solve(t_span=(0.0, 1.0))  # lays the parameters out
    k_index = plant.parameter_index("simple_decay.A_to_B.k")
    base = plant.default_parameters()
    y0 = jnp.asarray([0.5, 0.0])
    T, Q, D = 20.0, 10.0, 0.1
    through = aquakin.DifferentiationConfig(method="through_solve")

    def integrated(k):
        sol = plant.solve(
            t_span=(0.0, T), t_eval=jnp.asarray([0.0, T]), params=base.at[k_index].set(k),
            y0=y0, rtol=1e-10, atol=1e-12, diff=through, balance=True,
        )
        block = sol.boundary_flux.layout.block("outlet", ("tank", "out"))
        return sol.boundary_flux.values[-1, block.start] - sol.boundary_flux.values[0, block.start]

    def closed_form(k):
        rate = D + k
        a_inf = D / rate
        return Q * (a_inf * T + (0.5 - a_inf) * (1.0 - jnp.exp(-rate * T)) / rate)

    k = float(base[k_index])
    assert float(integrated(k)) == pytest.approx(float(closed_form(k)), rel=1e-8)
    assert float(jax.grad(integrated)(k)) == pytest.approx(
        float(jax.grad(closed_form)(k)), rel=1e-6
    )


def test_balance_is_refused_where_no_route_carries_it(make_cstr_plant):
    """``forward_fast`` steps the states alone, and the stable discrete
    adjoint's hand-written backward carries no fluxes: each refuses
    ``balance=True``, naming what to do instead, and following the advice
    (differentiating through the solve) gives the gradient."""
    plant = make_cstr_plant()
    with pytest.raises(ValueError, match=r"forward_fast cannot integrate the boundary fluxes"):
        plant.solve(t_span=(0.0, 1.0), forward_fast=True, balance=True)

    def final_b(k, **kw):
        params = plant.default_parameters().at[0].set(k)
        sol = plant.solve(t_span=(0.0, 5.0), t_eval=jnp.asarray([0.0, 5.0]), params=params,
                          balance=True, **kw)
        return sol.C_named("tank", "B")[-1]

    with pytest.raises(ValueError, match=r"stable discrete adjoint .* does not carry them"):
        jax.grad(final_b)(0.1)
    through = aquakin.DifferentiationConfig(method="through_solve")
    g = jax.grad(lambda k: final_b(k, diff=through))(0.1)
    g_plain = jax.grad(lambda k: plant.solve(
        t_span=(0.0, 5.0), t_eval=jnp.asarray([0.0, 5.0]),
        params=plant.default_parameters().at[0].set(k), diff=through,
    ).C_named("tank", "B")[-1])(0.1)
    assert float(g) == float(g_plain)


def test_boundary_flux_reads_a_window_and_names_a_missing_term(sbr_model):
    """``over_window`` is a term's integral from the first to the last saved
    time, ``rows`` keeps the saved times a window cuts a solution to, and an
    unknown term is a ``KeyError`` that names it."""
    plant = single_cstr_plant(sbr_model)
    sol = plant.solve(t_span=(0.0, 50.0), t_eval=jnp.linspace(0.0, 50.0, 6), balance=True)
    flux = sol.boundary_flux
    block = flux.layout.block("influent", "feed")
    values = np.asarray(flux.values)
    np.testing.assert_array_equal(
        flux.over_window("influent", "feed"),
        values[-1, block.start : block.start + block.size] - values[0, block.start : block.start + block.size],
    )
    np.testing.assert_allclose(flux.over_window("influent", "feed"), [500.0, 0.0], rtol=1e-12)
    kept = flux.rows(np.asarray([1, 3]))
    np.testing.assert_array_equal(np.asarray(kept.values), values[[1, 3]])
    assert flux.layout.named("influent") == ["feed"]
    with pytest.raises(KeyError, match=r"no integrated outlet flux named \('nope', 'out'\)"):
        flux.over_window("outlet", ("nope", "out"))


@pytest.mark.slow
@pytest.mark.parametrize("use_takacs", [False, True])
def test_bsm1_dynamic_balance_is_bit_identical_and_closes(asm1, use_takacs):
    """BSM1 on the dry-weather influent for one day from the warm start: the
    states are the plain solve's at both save grids, and with the ideal
    clarifier both COD and N close to 1e-8 (1e-10 measured; the trapezoid
    leaves 8.3e-2 COD over 25 saves). The Takács settler's lumped-TSS blanket
    values its N at a default composition, so there only COD is asserted."""
    from aquakin.plant.bsm.bsm1 import build_bsm1
    from aquakin.plant.bsm.warmstart import bsm1_warm_start
    from aquakin.plant.influent import load_bsm1_influent

    plant = build_bsm1(model=asm1, use_takacs=use_takacs)
    plant.add_influent("feed", load_bsm1_influent("dry", asm1), to="inlet_mix.fresh")
    y0 = jnp.asarray(bsm1_warm_start(plant))
    totals = []
    for n in (25, 97):
        t_eval = jnp.linspace(0.0, 1.0, n)
        plain = plant.solve(t_span=(0.0, 1.0), t_eval=t_eval, y0=y0)
        integrated = plant.solve(t_span=(0.0, 1.0), t_eval=t_eval, y0=y0, balance=True)
        assert np.array_equal(np.asarray(plain.state), np.asarray(integrated.state))
        mb = plant.mass_balance(integrated, components=COMPONENTS)
        closing = ("COD",) if use_takacs else COMPONENTS
        for q in closing:
            assert abs(mb[q].relative_imbalance) < 1e-8, mb.summary()
        totals.append(_totals(mb))
    for q in COMPONENTS:
        np.testing.assert_allclose(totals[0][q], totals[1][q], rtol=1e-12)


@pytest.mark.slow
def test_bsm2_balance_is_bit_identical_on_the_coloured_jacobian():
    """BSM2 (two models, a digester, recycles; 188 states, so the solve takes
    the coloured Jacobian) for one day from the warm start: the states are the
    plain solve's exactly, and the integrated balance is the same at 5 and 25
    saves. What it does not close is the plant's own: COD 8.1e-4, the residual
    BSM2 keeps at steady state, where the trapezoid's sampling error used to
    add 7.7e-2 over 5 saves; N carries the lumped-TSS settler's note."""
    from aquakin.plant.bsm.bsm2 import (
        bsm2_asm1_model,
        bsm2_constant_influent,
        bsm2_parameters,
        build_bsm2,
    )
    from aquakin.plant.bsm.warmstart import bsm2_warm_start

    asm1 = bsm2_asm1_model()
    adm1 = aquakin.load_model("adm1")
    plant = build_bsm2(asm1, adm1, do_control=False)
    plant.add_influent("feed", bsm2_constant_influent(asm1))
    kw = dict(
        params=bsm2_parameters(asm1, adm1),
        y0=jnp.asarray(bsm2_warm_start(plant)),
        rtol=1e-4,
        atol=1e-3,
        integrator=aquakin.IntegratorConfig(max_steps=300_000),
    )
    balances = []
    for n in (5, 25):
        t_eval = jnp.linspace(0.0, 1.0, n)
        plain = plant.solve((0.0, 1.0), t_eval=t_eval, **kw)
        integrated = plant.solve((0.0, 1.0), t_eval=t_eval, balance=True, **kw)
        assert np.array_equal(np.asarray(plain.state), np.asarray(integrated.state))
        balances.append(plant.mass_balance(integrated, components=COMPONENTS))
    for q in COMPONENTS:
        np.testing.assert_allclose(_totals(balances[0])[q], _totals(balances[1])[q], rtol=1e-12)
    assert balances[0]["COD"].relative_imbalance == pytest.approx(8.09e-4, rel=1e-2)
    assert any("lumped_tss" in note for note in balances[0]["N"].notes)
