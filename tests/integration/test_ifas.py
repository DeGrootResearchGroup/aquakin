"""IFAS / MBBR plant unit: a CSTR bulk coupled to a depth-resolved biofilm.

The unit wires the existing :class:`~aquakin.integrate.biofilm.BiofilmReactor`
into the flowsheet: its state is the bulk concentration plus the biofilm depth
profile, and its RHS is the biofilm diffusion--reaction core with the plant's
bulk convection + aeration added on the bulk compartment. The headline check is
that an IFAS tank removes more substrate (and nitrifies more) than an
equivalent CSTR -- the point of the intensification retrofit.
"""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import Aeration, CSTRUnit, IFASUnit, MBBRUnit, Plant
from aquakin.plant._constants import cod_carrying_species, lumped_tss_state
from aquakin.plant.ifas import _default_biofilm_fixed_mask
from aquakin.plant.state_layout import layout_inventory
from aquakin.plant.streams import Stream
from aquakin.schema.loader import shipped_model_names
from tests.conftest import FIXTURES


@pytest.fixture(scope="module")
def bm1_model():
    """The BM1 biofilm benchmark model, once for this module's tests."""
    return aquakin.load_model_from_file(FIXTURES / "bm1_biofilm.yaml")


def _ifas(asm1, **kw):
    base = dict(
        name="r",
        model=asm1,
        volume=1000.0,
        input_port_names=["in"],
        specific_surface_area=500.0,
        fill_fraction=0.4,
        biofilm_thickness=5e-4,
        n_layers=4,
        conditions={"T": 293.15},
    )
    base.update(kw)
    return IFASUnit(**base)


# --- unit-protocol surface (fast) -------------------------------------------


def test_state_size_and_ports(asm1):
    u = _ifas(asm1, n_layers=4)
    assert u.state_size == (4 + 1) * asm1.n_species
    assert u.input_ports == ["in"]
    assert u.output_ports == ["out"]
    assert u.initial_state().shape == (u.state_size,)


def test_mbbr_is_an_alias():
    assert MBBRUnit is IFASUnit


def test_validation_errors(asm1):
    with pytest.raises(ValueError, match="fill_fraction"):
        _ifas(asm1, fill_fraction=1.5)
    with pytest.raises(ValueError, match="missing required condition"):
        IFASUnit(
            "r",
            asm1,
            1000.0,
            ["in"],
            specific_surface_area=500.0,
            fill_fraction=0.4,
            biofilm_thickness=5e-4,
            conditions={},
        )


def test_default_fixed_mask_freezes_biomass_not_substrate(asm1):
    """The mature-biofilm default holds the biomass + inert structure (XB_H,
    XB_A, XP, XI) fixed but leaves the hydrolysis substrates (XS, XND) dynamic --
    freezing XS would make it a spurious SS source."""
    from aquakin.integrate.biofilm import _default_soluble_mask

    mask = _default_biofilm_fixed_mask(asm1, _default_soluble_mask(asm1))
    frozen = {s for s, f in zip(asm1.species, list(map(bool, mask)), strict=True) if f}
    assert frozen == {"XI", "XB_H", "XB_A", "XP"}
    assert "XS" not in frozen and "XND" not in frozen


def test_initial_state_seeds_bulk_and_layers(asm1):
    u = _ifas(asm1, biofilm_initial=asm1.concentrations({"XB_H": 3000.0}))
    y = u.initial_state().reshape(u._n_comp, asm1.n_species)
    xbh = asm1.species_index["XB_H"]
    assert float(y[0, xbh]) == float(asm1.default_concentrations()[xbh])  # bulk
    assert float(y[1, xbh]) == 3000.0  # layers


def test_compute_outputs_is_the_bulk(asm1):
    u = _ifas(asm1, aeration=Aeration(kla=240.0))
    y0 = u.initial_state()
    s = Stream(Q=jnp.asarray(500.0), C=asm1.default_concentrations(), model=asm1)
    out = u.compute_outputs(jnp.asarray(0.0), y0, {"in": s}, asm1.default_parameters())
    bulk = y0.reshape(u._n_comp, asm1.n_species)[0]
    assert jnp.allclose(out["out"].C, bulk)
    assert float(out["out"].Q) == 500.0


def test_rhs_is_finite(asm1):
    u = _ifas(
        asm1, aeration=Aeration(kla=240.0), biofilm_initial=asm1.concentrations({"XB_H": 3000.0})
    )
    s = Stream(
        Q=jnp.asarray(500.0),
        C=asm1.concentrations({"SS": 60.0, "SNH": 25.0, "SO": 2.0}),
        model=asm1,
    )
    d = u.rhs(jnp.asarray(0.0), u.initial_state(), {"in": s}, asm1.default_parameters())
    assert d.shape == (u.state_size,)
    assert jnp.all(jnp.isfinite(d))


def test_closed_loop_aeration_requires_signal(asm1):
    """A DO-setpoint IFAS reads a control signal (the plant auto-wires the
    controller from the Aeration spec, exactly as for a CSTR)."""
    u = _ifas(asm1, aeration=Aeration(do_setpoint=2.0))
    assert u.required_signals == ("_aer_r_kla",)


def test_a_controlled_tank_solves_in_a_coloured_plant(asm1):
    """From 50 states a plant colours its Jacobian from each unit's own pattern.
    A tank under oxygen control gives the pattern it has at a fixed kLa, since the
    transfer is diagonal in the species at any kLa, and the plant solves as it
    does with the dense Jacobian."""
    fixed = _ifas(asm1, n_layers=3, aeration=Aeration(kla=200.0)).coupling_pattern()
    tank = _ifas(asm1, n_layers=3, aeration=Aeration(do_setpoint=2.0))
    pattern = tank.coupling_pattern()
    np.testing.assert_array_equal(pattern.self_pattern, fixed.self_pattern)
    np.testing.assert_array_equal(pattern.inlet_pattern, fixed.inlet_pattern)

    plant = _plant(tank, asm1)
    assert plant.initial_state().size >= plant._COLORED_MIN_STATES
    coloured, dense = (
        plant.solve((0.0, 0.5), integrator=aquakin.IntegratorConfig(colored_jacobian=c)).state[-1]
        for c in ("auto", False)
    )
    np.testing.assert_allclose(coloured, dense, rtol=1e-3, atol=1e-3)


# --- the headline integration check (slow: real plant solves) ---------------


def _plant(unit, asm1):
    p = Plant("t", time_unit="d")
    p.add_unit(unit)
    p.add_influent(
        "feed",
        asm1.influent({"SS": 60.0, "SNH": 25.0, "XB_H": 50.0, "SO": 2.0}, Q=500.0),
        to="r.in",
    )
    return p


@pytest.mark.slow
def test_ifas_removes_more_than_equivalent_cstr(asm1):
    """An IFAS tank (same volume + aeration) removes more soluble COD and
    nitrifies more than a plain CSTR -- the attached biomass adds capacity."""
    cstr = CSTRUnit(
        "r", asm1, 1000.0, ["in"], conditions={"T": 293.15}, aeration=Aeration(kla=600.0)
    )
    ifas = _ifas(
        asm1,
        aeration=Aeration(kla=600.0),
        biofilm_initial=asm1.concentrations({"XB_H": 3000.0, "XB_A": 150.0}),
    )

    pc = _plant(cstr, asm1)
    sc = pc.run_to_steady_state()
    pi = _plant(ifas, asm1)
    si = pi.run_to_steady_state()
    assert sc.converged and si.converged

    ec = pc.stream(sc.solution, "r.out")
    ei = pi.stream(si.solution, "r.out")
    ss_c, ss_i = float(ec.C_named("SS")[-1]), float(ei.C_named("SS")[-1])
    nh_c, nh_i = float(ec.C_named("SNH")[-1]), float(ei.C_named("SNH")[-1])
    assert ss_i < ss_c  # more COD removal
    assert nh_i < nh_c  # more nitrification
    assert np.isfinite(ss_i) and ss_i >= 0.0


def test_ifas_plant_evaluates_kla_history(asm1):
    """The BSM evaluator must score a plant containing an IFAS tank.

    ``mixed_reactors`` collects the IFAS unit (it carries an ``aeration`` spec) and
    ``kla_history`` then reads its kLa through the readers the shared
    ``AerationUnit`` mixin supplies (``required_signals``, ``oxygen_kla``), so the
    evaluation does not raise ``AttributeError`` mid-way. Open-loop, so the
    constant-kLa tiling path is exercised."""
    from aquakin.plant.aeration_history import kla_history, mixed_reactors

    p = _plant(_ifas(asm1, aeration=Aeration(kla=600.0)), asm1)
    sol = p.solve(t_span=(0.0, 0.5), t_eval=jnp.array([0.25, 0.5]), y0=p.initial_state())
    reactors = mixed_reactors(p)
    assert "r" in reactors  # the IFAS tank is a reactor
    kla = kla_history(p, sol, p.default_parameters(), reactors)
    assert kla.shape == (2, 1)
    assert np.all(np.isfinite(np.asarray(kla))) and float(kla[0, 0]) == 600.0


@pytest.mark.slow
def test_grad_through_ifas_plant_matches_fd(asm1):
    """jax.grad flows through a plant containing an IFAS unit (the biofilm
    diffusion--reaction core is differentiable end to end), and matches a
    central finite difference of the same solve (step 1e-3 relative on muH)."""
    ifas = _ifas(
        asm1, aeration=Aeration(kla=600.0), biofilm_initial=asm1.concentrations({"XB_H": 3000.0})
    )
    p = _plant(ifas, asm1)
    muH = asm1.param_index["muH"]

    def loss(mu):
        params = asm1.default_parameters().at[muH].set(mu)
        sol = p.solve(t_span=(0.0, 1.0), t_eval=jnp.array([1.0]), params=params)
        return jnp.sum(sol.state)

    g = float(jax.grad(loss)(4.0))
    h = 4.0e-3
    fd = (float(loss(4.0 + h)) - float(loss(4.0 - h))) / (2.0 * h)
    assert g == pytest.approx(fd, rel=1e-3)


# --- layer resolution and the steady-state criterion -------------------------


def test_layer_resolution_reports_the_worst_single_layer_drop(asm1):
    """``layer_resolution`` measures how much of a soluble's profile falls across
    one layer -- the quantity the first-order discretization error tracks.

    Checked on hand-built profiles so the metric is pinned independently of any
    solve: a flat profile is perfectly resolved, and one that collapses inside a
    single layer is not.
    """
    u = _ifas(asm1, n_layers=4)
    ss, so = asm1.species_index["SS"], asm1.species_index["SO"]

    flat = jnp.zeros((5, asm1.n_species)).at[:, ss].set(10.0).at[:, so].set(2.0)
    assert u.layer_resolution(flat)["SS"] == pytest.approx(0.0, abs=0)

    # All of SS consumed between the bulk and the first layer.
    collapsed = jnp.zeros((5, asm1.n_species)).at[0, ss].set(10.0)
    assert u.layer_resolution(collapsed)["SS"] == pytest.approx(1.0)

    # Gradual decay is well resolved; the flat species is unaffected either way.
    gradual = jnp.zeros((5, asm1.n_species))
    gradual = gradual.at[:, ss].set(jnp.asarray([10.0, 9.0, 8.0, 7.0, 6.0]))
    gradual = gradual.at[:, so].set(2.0)
    report = u.layer_resolution(gradual)
    assert report["SS"] == pytest.approx(0.1)
    assert report["SO"] == pytest.approx(0.0, abs=0)
    # Particulates are not reported -- they never diffuse.
    assert "XB_H" not in report


def test_layer_resolution_accepts_a_flat_state(asm1):
    """The report reads a flat unit state, as ``states_by_unit`` hands it back."""
    u = _ifas(asm1, n_layers=4)
    flat = u.initial_state()
    assert set(u.layer_resolution(flat)) == {s for s in asm1.species if not s.startswith("X")}


def test_norm_steady_state_warning_threshold_and_message(asm1):
    """The guard fires on a misleading verdict and names the offending state.

    Exercised directly on the helper so the threshold and the message are pinned
    without a multi-minute solve. ``NORM_RESIDUAL_WARN_FACTOR * ss_rtol`` is the
    line: a healthy plant sits orders of magnitude inside it.
    """
    from aquakin.plant.plant import NORM_RESIDUAL_WARN_FACTOR

    plant = _plant(_ifas(asm1, n_layers=4, aeration=Aeration(kla=600.0)), asm1)
    plant._build_state_layout()
    state = plant.initial_state()
    floor = jnp.maximum(jnp.abs(state), 1e-6)
    ss_rtol = 1e-3

    quiet = NORM_RESIDUAL_WARN_FACTOR * ss_rtol / 10.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        plant._warn_if_norm_test_overstates(state, jnp.zeros_like(state), floor, quiet, ss_rtol)

    # One badly unsteady entry is enough, however large the rest of the state.
    worst = int(jnp.argmax(jnp.abs(state)))
    F = jnp.zeros_like(state).at[worst].set(5.0 * jnp.abs(state[worst]))
    loud = NORM_RESIDUAL_WARN_FACTOR * ss_rtol * 10.0
    with pytest.warns(RuntimeWarning, match="reported convergence") as caught:
        plant._warn_if_norm_test_overstates(state, F, floor, loud, ss_rtol)
    message = str(caught[0].message)
    assert plant._describe_state_index(worst) in message
    assert "scaled_residual" in message


@pytest.mark.slow
def test_norm_steady_state_warns_when_frozen_biomass_hides_a_moving_bulk(bm1_model):
    """A held-fixed biofilm inventory defeats the norm steady-state test.

    The attached biomass contributes ``n_layers * density`` to ``||y||`` but
    nothing to ``||dy/dt||``, so it inflates the tolerance the *bulk* is held to
    and the solve stops while the bulk is still moving. The solver cannot refuse
    to return -- but it must not call that converged without saying so.

    The configuration is a carrier-dominated tank whose bulk substrate is driven
    low by the biofilm: a small residual in absolute terms is then a large one
    relative to the bulk's own concentration, which is exactly the gap the norm
    test cannot see.
    """

    model = bm1_model
    unit = IFASUnit(
        "reactor",
        model,
        volume=1.25e-3,
        input_port_names=["in"],
        specific_surface_area=80.0,
        fill_fraction=1.0,
        biofilm_thickness=5e-4,
        n_layers=32,
        diffusivity=jnp.array([1e-4, 2e-4, 0.0]),
        boundary_layer=1e-9,
        conditions={"T": 293.15},
        aeration=Aeration(kla=1.0e6, do_sat=10.0, species="SO2"),
        biofilm_initial=model.concentrations({"XH": 1e4, "SS": 30.0, "SO2": 10.0}),
    )
    plant = Plant("t", time_unit="d")
    plant.add_unit(unit)
    plant.add_influent("feed", model.influent({"SS": 30.0, "SO2": 10.0}, Q=0.02), to="reactor.in")

    with pytest.warns(RuntimeWarning, match="reported convergence"):
        result = plant.run_to_steady_state(criterion="norm")
    assert not result.converged  # the check takes back the verdict the warning is about
    assert [f.name for f in result.check.findings if f.status == "failed"] == ["at rest"]
    assert result.residual > 0.1  # ... and why it is misleading

    # The componentwise criterion is the documented remedy and does not warn.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        tight = plant.run_to_steady_state(
            criterion="scaled_residual", tol=1e-7, scale_floor=1e-3, max_time=200.0
        )
    assert tight.residual < 0.1


# --- a biofilm that grows (moving boundary) ---------------------------------


def _growing(model, **kw):
    base = dict(
        name="r",
        model=model,
        volume=1.0,
        input_port_names=["in"],
        specific_surface_area=10.0,
        fill_fraction=1.0,
        biofilm_thickness=3.0e-5,
        n_layers=24,
        diffusivity=jnp.array([1e-4, 2e-4, 0.0]),
        boundary_layer=1e-9,
        conditions={"T": 293.15},
        aeration=Aeration(kla=1.0e6, do_sat=10.0, species="SO2"),
        dynamic_thickness=True,
        biofilm_density=1.0e4,
        detachment_rate=2.0e5,
        detachment_law="quadratic",
        biofilm_initial=model.concentrations({"XH": 1.0e4, "SS": 30.0, "SO2": 10.0}),
    )
    base.update(kw)
    return IFASUnit(**base)


def test_dynamic_thickness_adds_one_state_entry(bm1_model):
    """``L_f`` becomes a state: the last entry, named and seeded."""
    model = bm1_model
    u = _growing(model, n_layers=8)
    assert u.state_size == (8 + 1) * model.n_species + 1
    assert u.state_names()[-1] == "L_f"
    assert len(u.state_names()) == u.state_size
    y0 = u.initial_state()
    assert y0.shape == (u.state_size,)
    assert float(y0[-1]) == pytest.approx(3.0e-5)
    # The fixed-thickness unit is untouched: no extra entry, no L_f.
    fixed = _growing(
        model, n_layers=8, dynamic_thickness=False, biofilm_density=None, detachment_rate=0.0
    )
    assert fixed.state_size == (8 + 1) * model.n_species
    assert "L_f" not in fixed.state_names()


def test_dynamic_thickness_requires_a_coherent_configuration(bm1_model):
    model = bm1_model
    with pytest.raises(ValueError, match="biofilm_density"):
        _growing(model, biofilm_density=None)
    with pytest.raises(ValueError, match="detachment_law"):
        _growing(model, detachment_law="exponential")
    with pytest.raises(ValueError, match="detachment_rate"):
        _growing(model, detachment_rate=-1.0)
    # Freezing the attached biomass contradicts growing it.
    frozen = jnp.asarray([False, False, True])
    with pytest.raises(ValueError, match="cannot combine dynamic_thickness"):
        _growing(model, biofilm_fixed_mask=frozen)


def test_dynamic_thickness_warns_on_a_seed_off_the_stated_density(bm1_model):
    model = bm1_model
    with pytest.warns(RuntimeWarning, match="incompressible"):
        _growing(model, biofilm_initial=model.concentrations({"XH": 50.0}))


@pytest.mark.slow
@pytest.mark.parametrize("detach_rate", [1.0e5, 2.0e5, 4.0e5])
def test_growing_biofilm_settles_at_the_thickness_the_closure_predicts(detach_rate, bm1_model):
    """A fully penetrated film balances growth against quadratic detachment.

    With the substrate abundant everywhere inside, the net specific production
    is uniform, so ``dL_f/dt = mu_net*L_f - lambda*L_f**2`` and the steady
    thickness is ``mu_net/lambda``. A flow-dominated tank holds the bulk at the
    influent composition, which fixes ``mu_net`` without a second unknown.
    """
    model = bm1_model
    unit = _growing(model, detachment_rate=detach_rate)
    plant = Plant("g", time_unit="d")
    plant.add_unit(unit)
    plant.add_influent("feed", model.influent({"SS": 30.0, "SO2": 10.0}, Q=5000.0), to="r.in")

    sol = plant.solve(t_span=(0.0, 30.0), y0=plant.initial_state(), t_eval=jnp.asarray([30.0]))
    rows, thickness = unit._split(jnp.asarray(np.asarray(sol.state)[-1]))
    rows = np.asarray(rows)

    ss = rows[0, model.species_index["SS"]]
    o2 = rows[0, model.species_index["SO2"]]
    mu_net = 6.0 * ss / (4.0 + ss) * o2 / (0.2 + o2) - 0.4
    assert float(thickness) == pytest.approx(mu_net / detach_rate, rel=0.01)


@pytest.mark.slow
def test_growing_biofilm_stays_incompressible(bm1_model):
    """The film holds its stated density at every depth, which is the premise.

    The displacement velocity is derived from incompressibility, so if the
    advection were wrong the total particulate concentration would drift away
    from ``biofilm_density`` -- the sharpest check on the transport.
    """
    model = bm1_model
    unit = _growing(model)
    plant = Plant("g", time_unit="d")
    plant.add_unit(unit)
    plant.add_influent("feed", model.influent({"SS": 30.0, "SO2": 10.0}, Q=5000.0), to="r.in")

    sol = plant.solve(
        t_span=(0.0, 20.0), y0=plant.initial_state(), t_eval=jnp.linspace(1.0, 20.0, 5)
    )
    for row in np.asarray(sol.state):
        rows, thickness = unit._split(jnp.asarray(row))
        layers = np.asarray(rows)[1:, model.species_index["XH"]]
        np.testing.assert_allclose(layers, 1.0e4, rtol=1e-6)
        assert float(thickness) > 0.0


@pytest.mark.slow
def test_a_starved_biofilm_thins_instead_of_holding_its_thickness(bm1_model):
    """Decay outrunning growth must shrink the film -- the case a fixed
    thickness cannot represent at all."""
    model = bm1_model
    unit = _growing(model, biofilm_thickness=1.0e-4)
    plant = Plant("g", time_unit="d")
    plant.add_unit(unit)
    # No substrate in the feed: lysis runs, growth does not.
    plant.add_influent("feed", model.influent({"SS": 0.0, "SO2": 10.0}, Q=5000.0), to="r.in")

    sol = plant.solve(t_span=(0.0, 10.0), y0=plant.initial_state(), t_eval=jnp.asarray([0.0, 10.0]))
    start, end = np.asarray(sol.state)[0, -1], np.asarray(sol.state)[-1, -1]
    assert end < 0.5 * start
    assert end > 0.0


def _inventory(unit, state, cod, params):
    """The COD the unit holds at ``state``, as the mass balance reads it: its
    declared layout at its compartment volumes."""
    volumes = unit.compartment_volumes(state, params)
    held = layout_inventory(unit.state_layout(), unit.model.species, state, volumes, {"COD": cod})
    return held["COD"]


def test_the_tank_declares_its_inventory_to_the_mass_balance(asm1):
    """The plant mass balance must see the tank's liquid *and* its biofilm.

    An IFAS state is a depth profile, not a single concentration vector, so
    without an inventory contract the balance skips the unit entirely -- the
    bulk liquid as well as the attached biomass -- and the shortfall appears as
    an imbalance the size of the whole tank. The balance reads it from the
    unit's declared layout and compartment volumes.
    """
    u = _ifas(asm1, n_layers=4, biofilm_initial=asm1.concentrations({"XB_H": 3000.0}))
    assert u.state_layout().compartments == ("liquid", "film1", "film2", "film3", "film4")

    table = aquakin.composition_table(asm1)
    cod = np.asarray([table[s].get("COD", 0.0) for s in asm1.species])
    got = float(_inventory(u, u.initial_state(), cod, asm1.default_parameters()))

    rows = np.asarray(u.initial_state()).reshape(5, asm1.n_species)
    film_volume = u._area_per_volume * u.biofilm_thickness / u.n_layers
    expected = u.volume * (rows[0] @ cod + film_volume * sum(rows[k] @ cod for k in range(1, 5)))
    assert got == pytest.approx(expected, rel=1e-12)
    assert got > 0.0


def test_a_growing_biofilm_reports_the_inventory_of_its_current_thickness(bm1_model):
    """The attached inventory follows ``L_f``, not the configured seed value."""
    model = bm1_model
    u = _growing(model, n_layers=8)
    table = {s: {"COD": 1.0} for s in model.species}
    cod = np.asarray([table[s]["COD"] for s in model.species])

    thin = u.initial_state()
    thick = thin.at[-1].set(float(thin[-1]) * 3.0)
    params = model.default_parameters()
    inv_thin = float(_inventory(u, thin, cod, params))
    inv_thick = float(_inventory(u, thick, cod, params))

    # Only the biofilm term scales; the bulk contribution is unchanged.
    bulk_only = u.volume * float(np.asarray(thin).reshape(-1)[: model.n_species] @ cod)
    assert (inv_thick - bulk_only) == pytest.approx(3.0 * (inv_thin - bulk_only), rel=1e-12)


def test_growing_biofilm_declares_the_thickness_coupling(bm1_model):
    """``L_f`` must be declared coupled to everything, and everything to it.

    The thickness scales every flux in the film, and its own rate integrates
    production over the whole depth -- but those couplings run through saturated
    Monod terms that an AD probe cannot see, so they are declared rather than
    discovered. A gap here does not fail loudly; it silently corrupts gradients
    through the unit, which is why the declaration is pinned.
    """
    model = bm1_model
    unit = _growing(model, n_layers=6)
    pattern = unit.coupling_pattern()

    m, n = unit.state_size, model.n_species
    assert pattern.self_pattern.shape == (m, m)
    assert pattern.inlet_pattern.shape == (m, n)
    # The effluent is the bulk: the traced outlet reads neither the film nor
    # its thickness, so no downstream unit couples to them.
    from aquakin.plant.colored import _output_state_pattern

    feed = {"in": Stream(Q=jnp.asarray(1.0), C=jnp.ones(n), model=model)}
    out = _output_state_pattern(unit, unit.initial_state(), feed, None, {}, jnp.asarray(0.0))
    np.testing.assert_array_equal(out[:, :n], np.eye(n, dtype=bool))
    assert not out[:, n:].any()
    # The thickness is the final state entry: its row and column are dense.
    assert pattern.self_pattern[-1, :].all()
    assert pattern.self_pattern[:, -1].all()

    # A fixed-thickness unit has no such entry and is not made dense by this.
    fixed = _growing(
        model, n_layers=6, dynamic_thickness=False, biofilm_density=None, detachment_rate=0.0
    )
    fixed_pattern = fixed.coupling_pattern()
    assert fixed_pattern.self_pattern.shape == (fixed.state_size,) * 2
    assert not fixed_pattern.self_pattern.all()


@pytest.mark.parametrize("density", [0.0, -1.0])
def test_dynamic_thickness_rejects_a_non_positive_density(density, bm1_model):
    """Zero or negative density would divide by zero in the displacement
    velocity, so it is refused alongside the missing case."""
    with pytest.raises(ValueError, match="biofilm_density"):
        _growing(bm1_model, biofilm_density=density)


def test_dynamic_thickness_accepts_no_seed_without_warning(bm1_model):
    """With no explicit seed there is nothing to compare against the density,
    so the incompressibility warning must stay quiet."""
    model = bm1_model
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        unit = _growing(model, biofilm_initial=None)
    assert unit.state_size == (unit.n_layers + 1) * model.n_species + 1


def test_layer_resolution_tolerates_a_degenerate_surface_value(asm1):
    """A species the solve left non-finite reports zero rather than a NaN ratio.

    The report is a diagnostic read off a solved state; it must not itself raise
    or propagate a NaN when one species has gone bad, since that is exactly when
    a user reaches for it.
    """
    u = _ifas(asm1, n_layers=4)
    ss = asm1.species_index["SS"]
    state = jnp.zeros((5, asm1.n_species)).at[:, ss].set(jnp.nan)
    assert u.layer_resolution(state)["SS"] == 0.0


def test_unknown_state_index_is_described_by_position(asm1):
    """``_describe_state_index`` names what it can and falls back to the index.

    It runs inside a warning path, so it must never be the thing that raises.
    """
    plant = _plant(_ifas(asm1, n_layers=4, aeration=Aeration(kla=600.0)), asm1)
    plant._build_state_layout()
    assert plant._describe_state_index(0).endswith(f".{asm1.species[0]}")
    # An index outside the layout still produces a usable label.
    assert plant._describe_state_index(10_000) == "state[10000]"


# --- a specified total thickness (detachment_law="balance") ------------------


def test_balanced_detachment_rejects_a_rate(bm1_model):
    """The balanced law has no rate of its own, so supplying one is a mistake
    worth naming rather than silently ignoring."""
    with pytest.raises(ValueError, match="takes no detachment_rate"):
        _growing(bm1_model, detachment_law="balance", detachment_rate=1.0)


def test_balanced_detachment_is_an_accepted_law(bm1_model):
    """It builds with no rate, and an unknown law still names every option."""
    unit = _growing(bm1_model, detachment_law="balance", detachment_rate=0.0)
    assert unit.detachment_law == "balance"
    with pytest.raises(ValueError, match="balance"):
        _growing(bm1_model, detachment_law="exponential")


@pytest.mark.slow
def test_a_specified_thickness_is_held_while_the_film_still_grows(bm1_model):
    """``"balance"`` pins the total without freezing the film.

    This is the mode for a problem that specifies a biofilm thickness: the
    species still grow, advect and shed at the surface, but the total stays
    where it was put -- exactly, not to a tolerance, so a long solve cannot
    drift off the posed value.
    """
    model = bm1_model
    unit = _growing(
        model, biofilm_thickness=5.0e-4, n_layers=12, detachment_law="balance", detachment_rate=0.0
    )
    plant = Plant("g", time_unit="d")
    plant.add_unit(unit)
    plant.add_influent("feed", model.influent({"SS": 30.0, "SO2": 10.0}, Q=5000.0), to="r.in")

    sol = plant.solve(
        t_span=(0.0, 20.0), y0=plant.initial_state(), t_eval=jnp.linspace(0.0, 20.0, 5)
    )
    for row in np.asarray(sol.state):
        rows, thickness = unit._split(jnp.asarray(row))
        assert float(thickness) == pytest.approx(5.0e-4, rel=1e-9)
        # The film is still live: it holds its density at every depth.
        layers = np.asarray(rows)[1:, model.species_index["XH"]]
        np.testing.assert_allclose(layers, 1.0e4, rtol=1e-6)


@pytest.mark.slow
def test_the_two_thickness_modes_remain_independent(bm1_model):
    """A specified thickness and a predicted one are both available.

    The rate-driven laws still let the thickness follow from the physics; the
    balanced law still pins it. Adding the second must not have disturbed the
    first.
    """
    model = bm1_model
    common = dict(biofilm_thickness=3.0e-5, n_layers=16)

    pinned = _growing(model, detachment_law="balance", detachment_rate=0.0, **common)
    predicted = _growing(model, detachment_law="quadratic", detachment_rate=2.0e5, **common)

    results = {}
    for name, unit in (("pinned", pinned), ("predicted", predicted)):
        plant = Plant("g", time_unit="d")
        plant.add_unit(unit)
        plant.add_influent("feed", model.influent({"SS": 30.0, "SO2": 10.0}, Q=5000.0), to="r.in")
        sol = plant.solve(t_span=(0.0, 30.0), y0=plant.initial_state(), t_eval=jnp.asarray([30.0]))
        rows, thickness = unit._split(jnp.asarray(np.asarray(sol.state)[-1]))
        results[name] = (float(thickness), np.asarray(rows))

    pinned_thickness, _ = results["pinned"]
    predicted_thickness, rows = results["predicted"]

    assert pinned_thickness == pytest.approx(3.0e-5, rel=1e-9)

    # The predicted one leaves the seed and settles where growth balances
    # quadratic detachment, at mu_net/lambda -- here below the seed, so the
    # film thins rather than grows.
    ss = rows[0, model.species_index["SS"]]
    o2 = rows[0, model.species_index["SO2"]]
    mu_net = 6.0 * ss / (4.0 + ss) * o2 / (0.2 + o2) - 0.4
    assert predicted_thickness == pytest.approx(mu_net / 2.0e5, rel=0.01)
    assert abs(predicted_thickness - pinned_thickness) > 0.1 * pinned_thickness


def test_a_decaying_film_under_the_balance_law_thins_at_its_density(bm1_model):
    """A starved film under ``"balance"`` shrinks; it does not empty in place.

    Lysis with no growth makes the surface velocity inward. Detachment used to
    follow it inward, drawing the sterile bulk in at the surface, so the film
    lost density from the surface down at a pinned thickness (#1333: the
    surface layer at 544 of 10 000 after a day). Detachment now stops at zero,
    so the thickness falls at ``k_H * L_f`` and every layer stays at the density.
    """
    model = bm1_model
    unit = _growing(
        model,
        biofilm_thickness=1.0e-4,
        n_layers=8,
        detachment_law="balance",
        detachment_rate=0.0,
        biofilm_initial=model.concentrations({"XH": 1.0e4, "SS": 0.0, "SO2": 10.0}),
    )
    plant = Plant("g", time_unit="d")
    plant.add_unit(unit)
    plant.add_influent("feed", model.influent({"SS": 0.0, "SO2": 10.0}, Q=5000.0), to="r.in")
    # The bulk starts as starved as the film (the unit seeds it at the model
    # default), so nothing grows and the thinning is lysis alone.
    y0 = plant.initial_state().at[model.species_index["SS"]].set(0.0)
    sol = plant.solve(t_span=(0.0, 1.0), y0=y0, t_eval=jnp.asarray([1.0]))

    rows, thickness = unit._split(jnp.asarray(np.asarray(sol.state)[-1]))
    layers = np.asarray(rows)[1:, model.species_index["XH"]]
    np.testing.assert_allclose(layers, 1.0e4, rtol=1e-6)
    # Lysis at k_H = 0.4/d (bm1_biofilm.yaml) thins the film exponentially.
    assert float(thickness) == pytest.approx(1.0e-4 * np.exp(-0.4), rel=1e-4)


def _shrinking_decay_film(model, **kw):
    """A -> B with A soluble and B the attached matrix, thinning under
    quadratic detachment, for the soluble-conservation checks of #1333."""
    base = dict(
        name="r",
        model=model,
        volume=2.0,
        input_port_names=["in"],
        specific_surface_area=400.0,
        fill_fraction=0.5,
        biofilm_thickness=2.0e-4,
        n_layers=6,
        diffusivity=1.0e-5,
        boundary_layer=1.0e-4,
        conditions={"T": 293.15},
        soluble_mask=jnp.array([True, False]),
        dynamic_thickness=True,
        biofilm_density=1.0e4,
        detachment_law="quadratic",
        detachment_rate=2.0e5,
        biofilm_initial=jnp.array([50.0, 1.0e4]),
    )
    base.update(kw)
    return IFASUnit(**base)


@pytest.mark.parametrize("scheme", ["upwind", "limited"])
def test_a_moving_film_conserves_its_soluble_species(sbr_model, scheme):
    """The unit's inventory changes only by reaction while ``L_f`` moves.

    With no flow, d/dt of ``V (C_bulk + A_V dz sum(C_layers))`` must be the
    reaction alone: ``-k`` times A's inventory for A, ``+k`` for B. The
    particulates always closed; the solubles were off by exactly
    ``V A_V (dL_f/dt / n) sum(A_layers)`` (#1333: -51.1 against -0.855).
    """
    model = sbr_model
    n = 6
    unit = _shrinking_decay_film(model, advection_scheme=scheme)
    y = np.asarray(unit.initial_state()).copy()
    rows = y[:-1].reshape(n + 1, 2)
    rows[0] = [3.0, 7.0]
    rows[1:, 0] = 50.0 * np.random.default_rng(1).uniform(0.2, 1.0, n)
    y[:-1] = rows.reshape(-1)
    still = {"in": Stream(Q=jnp.asarray(0.0), C=jnp.zeros(2), model=model)}
    d = np.asarray(unit.rhs(jnp.asarray(0.0), jnp.asarray(y), still, model.default_parameters()))
    d_rows, dLdt = d[:-1].reshape(n + 1, 2), d[-1]
    assert dLdt < -1e-3  # the film is thinning fast

    volume, area_per_volume, thickness = 2.0, 200.0, y[-1]
    d_inventory = volume * (
        d_rows[0]
        + area_per_volume * (dLdt / n * rows[1:].sum(0) + thickness / n * d_rows[1:].sum(0))
    )
    k = 0.1
    reacted = volume * k * (rows[0, 0] + area_per_volume * thickness / n * rows[1:, 0].sum())
    np.testing.assert_allclose(d_inventory, [-reacted, reacted], rtol=1e-9)


def test_a_thinning_film_closes_the_plant_mass_balance(sbr_model):
    """``plant.mass_balance`` closes over a thickness transient (#1333).

    COD is conserved by A -> B, so inflow = outflow + accumulation. The film
    thins by 2% over the run; before the fix the pore water it gave up
    vanished, leaving 2.2e-3 of the inflow unaccounted. What remains (4e-5) is
    the trapezoid rule over 401 saved times on a reaction with a 10 s time
    constant, so the bound sits between the two.
    """
    model = sbr_model
    unit = _shrinking_decay_film(model, detachment_rate=5.0)  # per (m s)
    plant = Plant("g", time_unit="s")
    plant.add_unit(unit)
    plant.add_influent("feed", model.influent({"A": 50.0}, Q=1.0e-3), to="r.in")
    sol = plant.solve(
        t_span=(0.0, 20.0), y0=plant.initial_state(), t_eval=jnp.linspace(0.0, 20.0, 401)
    )
    thickness = np.asarray(sol.state)[:, -1]
    assert thickness[-1] < 0.985 * thickness[0]
    cod = plant.mass_balance(sol, components=("COD",))["COD"]
    assert cod.inflow == pytest.approx(1.0, rel=1e-12)
    assert abs(cod.relative_imbalance) < 2.0e-4


@pytest.mark.parametrize("seed_substrate", [30.0, 0.0])
def test_the_balance_law_pattern_covers_both_branches(bm1_model, seed_substrate):
    """The coupling pattern covers a growing and a thinning balanced film.

    Under ``"balance"`` detachment follows the surface velocity while it is
    outward and stops at zero when it is inward, and the AD probe only sees
    the branch the seed is on. The Jacobian at a state on the other branch
    must still lie inside the declared pattern, or the coloured Jacobian
    drops entries silently.
    """
    model = bm1_model
    unit = _growing(
        model,
        n_layers=6,
        detachment_law="balance",
        detachment_rate=0.0,
        biofilm_initial=model.concentrations({"XH": 1.0e4, "SS": seed_substrate, "SO2": 10.0}),
    )
    y = np.asarray(unit.initial_state()).copy()
    rows = y[:-1].reshape(7, -1)
    ss = model.species_index["SS"]
    # The other branch: substrate everywhere on a starved seed, none on a fed one.
    rows[:, ss] = np.linspace(5.0, 30.0, 7) if seed_substrate == 0.0 else 0.0
    y[:-1] = rows.reshape(-1)
    inflow = {"in": Stream(Q=jnp.asarray(0.02), C=model.default_concentrations(), model=model)}
    params = model.default_parameters()
    rhs = lambda s: unit.rhs(jnp.asarray(0.0), s, inflow, params)
    dLdt = float(rhs(jnp.asarray(y))[-1])
    assert (dLdt == 0.0) if seed_substrate == 0.0 else (dLdt < 0.0)

    jacobian = np.asarray(jax.jacfwd(rhs)(jnp.asarray(y)))
    pattern = np.asarray(unit.coupling_pattern().self_pattern)
    missing = (jacobian != 0.0) & ~pattern
    assert not missing.any(), f"{int(missing.sum())} Jacobian entries outside the pattern"


# --- mixing within the biofilm matrix ----------------------------------------


def _multispecies(model, **kw):
    base = dict(
        name="r",
        model=model,
        volume=1.25e-3,
        input_port_names=["in"],
        specific_surface_area=80.0,
        fill_fraction=1.0,
        biofilm_thickness=5.0e-4,
        n_layers=8,
        diffusivity=jnp.array([1.0e-4, 1.7e-4, 2.0e-4, 0.0, 0.0, 0.0]),
        boundary_layer=1.0e-8,
        conditions={"T": 293.15},
        aeration=Aeration(kla=1.0e6, do_sat=10.0, species="SO2"),
        biofilm_reactions=list(model.reaction_names),
        dynamic_thickness=True,
        biofilm_density=1.0e4,
        detachment_law="balance",
        detachment_rate=0.0,
        biofilm_initial=model.concentrations(
            {"XH": 5000.0, "XN": 2500.0, "XI": 2500.0, "SS": 30.0, "SN": 6.0, "SO2": 10.0}
        ),
    )
    base.update(kw)
    return IFASUnit(**base)


def _stratified_state(unit, model):
    """A film whose composition varies with depth but whose total is the density."""
    n_layers, n = unit.n_layers, model.n_species
    rows = np.zeros((n_layers + 1, n))
    rows[:, model.species_index["SS"]] = 20.0
    rows[:, model.species_index["SN"]] = 5.0
    rows[:, model.species_index["SO2"]] = 8.0
    het = np.linspace(0.85, 0.15, n_layers) * 1.0e4  # surface-rich heterotrophs
    nit = np.linspace(0.05, 0.45, n_layers) * 1.0e4
    rows[1:, model.species_index["XH"]] = het
    rows[1:, model.species_index["XN"]] = nit
    rows[1:, model.species_index["XI"]] = 1.0e4 - het - nit
    return jnp.concatenate([jnp.asarray(rows).reshape(-1), jnp.asarray([5.0e-4])])


def test_matrix_diffusivity_needs_a_growing_film(bm3_biofilm_model):
    """A mature biofilm holds its biomass fixed, so mixing it would do nothing.

    Silently ignoring a transport coefficient hides a misconfigured model, and
    the message has to name the keyword that turns the mode on.
    """
    model = bm3_biofilm_model
    with pytest.raises(ValueError, match="matrix_diffusivity needs dynamic_thickness=True"):
        _multispecies(
            model,
            matrix_diffusivity=1.0e-9,
            dynamic_thickness=False,
            biofilm_density=None,
            biofilm_initial=None,
        )
    # Following the advice gives a unit that builds and carries the setting.
    unit = _multispecies(model, matrix_diffusivity=1.0e-9)
    assert unit.matrix_diffusivity == 1.0e-9


def test_matrix_diffusivity_must_not_be_negative(bm3_biofilm_model):
    """A negative diffusivity would run the mixing backwards and sharpen fronts."""
    with pytest.raises(ValueError, match="matrix_diffusivity must not be negative"):
        _multispecies(bm3_biofilm_model, matrix_diffusivity=-1.0e-9)


def test_matrix_diffusivity_adds_exactly_the_kernel_term(bm3_biofilm_model):
    """The unit's right-hand side gains the mixing operator and nothing else.

    Checked against :func:`matrix_diffusion` applied to the same layers, which
    is itself pinned against the closed-form eigenvalue of the sealed-end
    operator in ``tests/unit/test_biofilm_growth.py``. The displacement
    velocity must *not* pick the term up -- mixing carries no net mass, so it
    cannot drive the moving boundary.
    """
    from aquakin.integrate.biofilm_growth import matrix_diffusion

    model = bm3_biofilm_model
    diffusivity = 4.0e-9
    plain = _multispecies(model)
    mixing = _multispecies(model, matrix_diffusivity=diffusivity)
    state = _stratified_state(plain, model)
    inflow = {"in": Stream(Q=jnp.asarray(0.02), C=model.default_concentrations(), model=model)}
    params = model.default_parameters()

    d_plain = np.asarray(plain.rhs(jnp.asarray(0.0), state, inflow, params))
    d_mixing = np.asarray(mixing.rhs(jnp.asarray(0.0), state, inflow, params))

    layers = state[: -1].reshape(plain.n_layers + 1, model.n_species)[1:]
    expected = np.asarray(
        matrix_diffusion(layers, diffusivity, 5.0e-4 / plain.n_layers, plain._advect_mask)
    )
    difference = (d_mixing - d_plain)[: -1].reshape(plain.n_layers + 1, model.n_species)
    # The two right-hand sides are differenced, so a layer the mixing does not
    # reach cancels only to the round-off of the rates themselves.
    roundoff = 1e-15 * float(np.max(np.abs(d_plain)))
    np.testing.assert_allclose(difference[1:], expected, rtol=1e-12, atol=roundoff)
    np.testing.assert_allclose(difference[0], 0.0, atol=roundoff)  # the bulk sees nothing
    assert d_mixing[-1] == d_plain[-1]  # nor does dL_f/dt


@pytest.mark.slow
def test_mixing_blunts_the_stratification_the_benchmark_distinguishes(bm3_biofilm_model):
    """Mixing moves a multispecies film toward an even biomass distribution.

    Advection alone sorts the species as sharply as their growth rates differ,
    which is the distinguishing feature of a model that lets the distribution
    develop naturally. Mixing has to interpolate from there toward the uniform
    distribution of the models that impose one, without disturbing the total:
    the film stays at its density and its thickness stays where it was put.
    """
    model = bm3_biofilm_model
    feed = model.influent({"SS": 30.0, "SN": 6.0, "SO2": 10.0}, Q=0.02)
    spread = {}
    for name, dmix in (("sharp", 0.0), ("mixed", 2.0e-8)):
        unit = _multispecies(model, n_layers=12, matrix_diffusivity=dmix)
        plant = Plant("bm3", time_unit="d")
        plant.add_unit(unit)
        plant.add_influent("feed", feed, to="r.in")
        sol = plant.solve(
            t_span=(0.0, 400.0), y0=plant.initial_state(), t_eval=jnp.asarray([400.0])
        )
        rows, thickness = unit._split(jnp.asarray(np.asarray(sol.state)[-1]))
        layers = np.asarray(rows)[1:]
        assert float(thickness) == pytest.approx(5.0e-4, rel=1e-9)
        particulate = layers[:, np.asarray(unit._advect_mask)]
        np.testing.assert_allclose(particulate.sum(axis=1), 1.0e4, rtol=1e-6)
        fraction = layers[:, model.species_index["XH"]] / 1.0e4
        spread[name] = float(fraction.max() - fraction.min())

    assert spread["mixed"] < 0.6 * spread["sharp"]


# --- the limited second-order advection scheme -------------------------------


def test_advection_scheme_must_be_a_known_one(bm3_biofilm_model):
    """A misspelled scheme is refused by name rather than falling back to upwind."""
    with pytest.raises(ValueError, match="advection_scheme must be one of"):
        _multispecies(bm3_biofilm_model, advection_scheme="muscl")


def test_the_limited_scheme_needs_a_growing_film(bm3_biofilm_model):
    """A mature biofilm advects nothing, so a scheme for it would be ignored silently.

    The message names the keyword that turns advection on; following it gives a
    unit that builds and carries the scheme.
    """
    model = bm3_biofilm_model
    with pytest.raises(ValueError, match="advection_scheme='limited' needs dynamic_thickness"):
        _multispecies(
            model,
            advection_scheme="limited",
            dynamic_thickness=False,
            biofilm_density=None,
            biofilm_initial=None,
        )
    unit = _multispecies(model, advection_scheme="limited")
    assert unit.advection_scheme == "limited"


def test_the_limited_scheme_changes_exactly_the_advective_term(bm3_biofilm_model):
    """The unit's right-hand side differs from upwind's by the kernel's difference alone.

    Checked against :func:`advection_transport` applied to the same layers under
    both schemes, which ``tests/unit/test_biofilm_growth.py`` pins against a
    linear profile, the film's density and a finite difference. The
    displacement velocity is built from the reaction term, read here from the
    same film with nothing advected or frozen; it, and the thickness rate, must
    not depend on the scheme.
    """
    from aquakin.integrate.biofilm_growth import advection_transport, advection_velocity

    model = bm3_biofilm_model
    upwind = _multispecies(model)
    limited = _multispecies(model, advection_scheme="limited")
    still = _multispecies(
        model,
        dynamic_thickness=False,
        biofilm_density=None,
        biofilm_fixed_mask=jnp.zeros(model.n_species, dtype=bool),
        biofilm_initial=None,
    )
    state = _stratified_state(upwind, model)
    inflow = {"in": Stream(Q=jnp.asarray(0.02), C=model.default_concentrations(), model=model)}
    params = model.default_parameters()
    t = jnp.asarray(0.0)

    d_upwind = np.asarray(upwind.rhs(t, state, inflow, params))
    d_limited = np.asarray(limited.rhs(t, state, inflow, params))
    assert d_limited[-1] == d_upwind[-1] == 0.0  # balanced detachment pins L_f under both

    n_comp, n = upwind.n_layers + 1, model.n_species
    rows = state[:-1].reshape(n_comp, n)
    mask = upwind._advect_mask
    dz = 5.0e-4 / upwind.n_layers
    reaction = still.rhs(t, state[:-1], inflow, params).reshape(n_comp, n)
    faces = advection_velocity(jnp.sum(reaction[1:] * mask, axis=1), 1.0e4, dz)
    layers_u, surface_u = advection_transport(rows[1:], rows[0], faces, 0.0, dz, mask)
    layers_l, surface_l = advection_transport(
        rows[1:], rows[0], faces, 0.0, dz, mask, scheme="limited", density=1.0e4
    )
    expected = np.zeros((n_comp, n))
    expected[1:] = np.asarray(layers_l - layers_u)
    expected[0] = np.asarray(surface_l - surface_u) * 80.0  # area per volume
    assert np.any(expected[1:] != 0.0)  # the profile is one the two schemes carry differently
    difference = (d_limited - d_upwind)[:-1].reshape(n_comp, n)
    # Differencing two right-hand sides cancels the shared terms only to their round-off.
    roundoff = 1e-14 * float(np.max(np.abs(d_upwind)))
    np.testing.assert_allclose(difference, expected, rtol=1e-9, atol=roundoff)


def test_the_coupling_pattern_covers_the_wider_limited_stencil(bm3_biofilm_model):
    """Every nonzero of the limited scheme's Jacobian is in the declared pattern.

    A reconstruction reaches two layers upwind, where upwinding reaches one, and
    the plant's coloured Jacobian is built from the unit's pattern: an entry it
    leaves out is silently dropped from Newton's matrix and from gradients. The
    pattern is discovered by AD over states, so it must see the wider stencil.
    """
    model = bm3_biofilm_model
    unit = _multispecies(model, advection_scheme="limited")
    state = _stratified_state(unit, model)
    inflow = {"in": Stream(Q=jnp.asarray(0.02), C=model.default_concentrations(), model=model)}
    params = model.default_parameters()
    jacobian = np.asarray(
        jax.jacfwd(lambda y: unit.rhs(jnp.asarray(0.0), y, inflow, params))(state)
    )
    pattern = np.asarray(unit.coupling_pattern().self_pattern)
    missing = (jacobian != 0.0) & ~pattern
    assert not missing.any(), f"{int(missing.sum())} Jacobian entries outside the pattern"
    # The check bites: the limited Jacobian reaches a layer two below its own.
    n = model.n_species
    xh = model.species_index["XH"]
    row, two_below = n * 2 + xh, n * 4 + xh  # layer 1's heterotrophs, layer 3's
    assert jacobian[row, two_below] != 0.0


@pytest.mark.slow
def test_grad_through_a_film_on_the_limited_scheme_matches_fd(bm3_biofilm_model):
    """``jax.grad`` through a plant solve of a film on the limited scheme is right.

    The loss is the heterotroph coverage after a day of growth on a
    stratified seed, differentiated by the heterotroph yield, which reaches it
    through the production, the displacement velocity and the reconstruction.
    The central difference uses a step of 1e-4 on a yield of 0.63; the solve's
    ``rtol`` of 1e-8 bounds the difference's error near 1e-5 of the value.
    Slow because compiling the differentiated solve takes about 25 s; the
    kernel's own gradient is checked against a difference in the fast tier
    (``tests/unit/test_biofilm_growth.py``).
    """
    model = bm3_biofilm_model
    unit = _multispecies(model, n_layers=4, advection_scheme="limited")
    plant = Plant("film", time_unit="d")
    plant.add_unit(unit)
    plant.add_influent(
        "feed", model.influent({"SS": 30.0, "SN": 6.0, "SO2": 10.0}, Q=0.02), to="r.in"
    )
    y0 = _stratified_state(unit, model)
    yield_h = model.param_index["Y_H"]
    xh = model.species_index["XH"]

    def coverage(value):
        params = model.default_parameters().at[yield_h].set(value)
        sol = plant.solve(
            t_span=(0.0, 1.0), y0=y0, params=params, t_eval=jnp.asarray([1.0]),
            rtol=1e-8, atol=1e-8,
        )
        rows = sol.state[-1, :-1].reshape(unit.n_layers + 1, model.n_species)
        return jnp.sum(rows[1:, xh])

    grad = float(jax.grad(coverage)(0.63))
    h = 1.0e-4
    fd = (float(coverage(0.63 + h)) - float(coverage(0.63 - h))) / (2 * h)
    assert abs(fd) > 0.0
    assert grad == pytest.approx(fd, rel=1e-4)


def test_the_mass_balance_counts_the_reactions_in_the_film(asm1):
    """The balance's gas term integrates each unit's reaction term, and the
    tank's took only the bulk: denitrification and oxidation in the film never
    reached it, leaving 14 % of the nitrogen unaccounted. With the film's
    reactions counted (each layer weighted by the film volume it holds) COD and
    N close to the trapezoid sampling error of a 2.5-minute grid over a day's
    transient (1.3e-3 and 1.6e-3; four times finer gives 1.5e-4 and 2.0e-4)."""
    from aquakin.plant import Aeration, Plant

    tank = _ifas(asm1, aeration=Aeration(kla=120.0),
                 biofilm_initial=asm1.concentrations({"XB_H": 3000.0, "XB_A": 500.0}))
    plant = Plant("p", time_unit="d")
    plant.add_unit(tank)
    plant.add_influent("feed", asm1.influent(
        {"SS": 69.5, "XS": 202.32, "SNH": 31.56, "SND": 6.95, "XND": 10.59, "SALK": 7.0,
         "SNO": 10.0}, Q=1000.0), to="r.in")
    sol = plant.solve(t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, 401))
    mb = plant.mass_balance(sol, components=("COD", "N"))
    assert abs(mb["COD"].relative_imbalance) < 3e-3
    assert abs(mb["N"].relative_imbalance) < 3e-3


def _tss_film(model, tss, scheme="upwind", tss_per_cod=0.9):
    """A growing film of heterotrophs at the stated density, with its lumped TSS."""
    rho = 5.0e4
    seed = np.array(model.default_concentrations())
    for s in model.species:
        if model.species_phases[s] == "particulate":
            seed[model.species_index[s]] = 0.0
    seed[model.species_index["XH"]] = rho
    seed[model.species_index[tss]] = tss_per_cod * rho
    return IFASUnit(
        name="r",
        model=model,
        volume=1000.0,
        input_port_names=["in"],
        specific_surface_area=500.0,
        fill_fraction=0.4,
        biofilm_thickness=4.0e-4,
        n_layers=6,
        conditions={"T": 293.15},
        dynamic_thickness=True,
        biofilm_density=rho,
        detachment_law="constant",
        detachment_rate=0.0,
        advection_scheme=scheme,
        biofilm_initial=jnp.asarray(seed),
    )


@pytest.mark.parametrize("scheme", ["upwind", "limited"])
@pytest.mark.parametrize(("name", "tss"), [("asm3", "XSS"), ("asm2d", "XTSS")])
def test_a_lumped_tss_state_does_not_grow_the_film(request, name, tss, scheme):
    """ASM3's XSS and ASM2d's XTSS weigh the film's solids a second time, in g TSS.

    The film grows at the production of the solids that make up its density,
    the particulates other than that state: with no detachment, ``dL_f/dt`` is
    their production integrated over the depth, over the density. Summing the
    TSS state in as well grew the film 1.6 (ASM3) to 1.9 (ASM2d) times too fast.
    The state is still carried with the matrix, in step with the solids it weighs.
    """
    model = request.getfixturevalue(name)
    unit = _tss_film(model, tss, scheme)
    state = unit.initial_state()
    feed = Stream(Q=jnp.asarray(0.0), C=model.default_concentrations(), model=model)
    params = model.default_parameters()
    rhs = np.asarray(unit.rhs(jnp.asarray(0.0), state, {"in": feed}, params))

    rows, thickness = unit._split(state)
    conditions = unit._reaction_conditions({"in": feed}, None, params)
    reaction, dz, _ = unit._compartment_rates(jnp.asarray(0.0), rows, thickness, conditions, params)
    reaction = np.asarray(reaction)[1:]
    solids = [
        model.species_index[s]
        for s in model.species
        if model.species_phases[s] == "particulate" and s != tss
    ]
    expected = reaction[:, solids].sum() * float(dz) / unit.biofilm_density
    assert expected > 0.0
    assert rhs[-1] == pytest.approx(expected, rel=1e-12)

    # Carried with the matrix: on a uniform film the TSS state's transport is
    # the heterotrophs' scaled by the seeded ratio.
    n = model.n_species
    layers = rhs[n:-1].reshape(unit.n_layers, n) - reaction
    i_tss, i_h = model.species_index[tss], model.species_index["XH"]
    assert np.abs(layers[:, i_h]).max() > 0.0
    np.testing.assert_allclose(layers[:, i_tss], 0.9 * layers[:, i_h], rtol=1e-9, atol=1e-12)


def test_a_lumped_tss_state_is_not_counted_in_the_seeded_density(asm3):
    """A film seeded at the stated density does not warn because of its TSS state."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # the off-density seed warning
        _tss_film(asm3, "XSS", tss_per_cod=1.2)


#: Particulates of the shipped models that do not count towards a film's COD
#: density: the lumped TSS states (g TSS) and ASM1's organic nitrogen (g N).
NOT_COD_SOLIDS = ("XTSS", "XSS", "XND")


def _default_seed(model, density):
    """The model's default concentrations with every particulate scaled so the
    COD-carrying particulates (all but :data:`NOT_COD_SOLIDS`) sum to
    ``density``."""
    d = np.asarray(model.default_concentrations())
    part = np.array([model.species_phases[s] == "particulate" for s in model.species])
    solids = part & np.array([s not in NOT_COD_SOLIDS for s in model.species])
    return np.where(part, d * density / d[solids].sum(), d)


@pytest.mark.parametrize("name", ["asm1", "asm3"])
@pytest.mark.parametrize("density", [None, 2.5e4])
def test_an_unseeded_film_starts_at_the_films_density(request, name, density):
    """Left unseeded, the film is the model's default composition at a biofilm's
    density, not at the suspended liquor's (ASM1's defaults hold 875 g COD/m3 of
    solids, about a twelfth of a film). ``biofilm_density`` sets that total;
    unset, it is 1e4 g COD/m3."""
    from aquakin.plant.ifas import DEFAULT_BIOFILM_DENSITY

    assert DEFAULT_BIOFILM_DENSITY == 1.0e4
    model = request.getfixturevalue(name)
    conditions = dict.fromkeys(model.conditions_required, 293.15)
    u = _ifas(model, conditions=conditions, biofilm_density=density)
    rows = np.asarray(u.initial_state()).reshape(u.n_layers + 1, model.n_species)
    expected = _default_seed(model, 1.0e4 if density is None else density)
    for layer in rows[1:]:
        np.testing.assert_allclose(layer, expected, rtol=1e-12)
    np.testing.assert_array_equal(rows[0], np.asarray(model.default_concentrations()))


@pytest.mark.parametrize(("density", "expected"), [(None, 10.0), (25.0, 25.0)])
def test_an_unseeded_film_on_a_kgcod_model_starts_at_the_films_density(asm1_kg, density, expected):
    """This model's solids are in kgCOD/m3, so the default film density of 1e4 g COD/m3
    is a total of 10 there, not 1e4 (#1643); a given ``biofilm_density`` is in
    the model's units and is used as given."""
    conditions = dict.fromkeys(asm1_kg.conditions_required, 293.15)
    u = _ifas(asm1_kg, conditions=conditions, n_layers=3, biofilm_density=density)
    rows = np.asarray(u.initial_state()).reshape(u.n_layers + 1, asm1_kg.n_species)
    solids = np.asarray(u._density_mask)
    assert {asm1_kg.species_units[s] for s, m in zip(asm1_kg.species, solids, strict=True) if m} == {
        "kgCOD/m3"
    }
    np.testing.assert_allclose(rows[1:, solids].sum(axis=1), expected, rtol=1e-12)
    # The film keeps the default composition: every solid scaled by one factor.
    d = np.asarray(asm1_kg.default_concentrations())
    np.testing.assert_allclose(rows[1:, solids], np.tile(d[solids] * expected / d[solids].sum(), (3, 1)),
                               rtol=1e-12)


def test_an_unseeded_film_refuses_a_non_positive_density(asm1):
    with pytest.raises(ValueError, match="biofilm_density must be positive"):
        _ifas(asm1, biofilm_density=0.0)


def test_an_unseeded_film_removes_as_a_seeded_film_does(asm1):
    """The default film nitrifies like one seeded at a biofilm's density: the
    suspended-liquor seed once held so little biomass that the tank's ammonia
    stayed about nine times as high as with a film seeded explicitly."""
    def effluent_SNH(unit):
        p = Plant("p", time_unit="d")
        p.add_unit(unit)
        p.add_influent(
            "feed", asm1.influent({"SS": 100.0, "SNH": 30.0, "SALK": 7.0}, Q=2000.0), to="r.in"
        )
        sol = p.solve((0.0, 60.0), t_eval=jnp.asarray([60.0]))
        return float(np.asarray(p.stream(sol, "r.out").C)[-1, asm1.species_index["SNH"]])

    common = dict(aeration=Aeration(kla=240.0), n_layers=8)
    unseeded = effluent_SNH(_ifas(asm1, **common))
    seeded = effluent_SNH(_ifas(asm1, biofilm_initial=jnp.asarray(_default_seed(asm1, 1.0e4)),
                                **common))
    assert unseeded == pytest.approx(seeded, rel=1e-9)
    assert unseeded < 2.0


def test_an_unseeded_film_without_particulates_keeps_the_defaults(simple_model):
    """A model whose defaults hold no particulates has nothing to scale to the
    density: its layers start at the defaults, as the bulk does."""
    model = simple_model
    assert not any(model.species_phases[s] == "particulate" for s in model.species)
    u = IFASUnit(name="r", model=model, volume=1.0, input_port_names=["in"],
                 specific_surface_area=10.0, fill_fraction=1.0, biofilm_thickness=1e-4,
                 n_layers=2, conditions=dict.fromkeys(model.conditions_required, 293.15))
    rows = np.asarray(u.initial_state()).reshape(3, model.n_species)
    np.testing.assert_array_equal(rows, np.tile(np.asarray(model.default_concentrations()), (3, 1)))


# --- what the film's density counts (#1544) ----------------------------------


@pytest.mark.parametrize(
    ("name", "not_counted"),
    [("asm1", {"XND"}), ("asm2d", {"XTSS", "XPP", "XMeOH", "XMeP"}), ("asm3", {"XSS"})],
)
def test_a_films_density_counts_only_its_cod_solids(request, name, not_counted):
    """``biofilm_density`` is a COD density, so the density sums the carried
    particulates that carry COD: ASM1's XND (g N), ASM2d's XPP (g P) and metal
    solids (g TSS), and the lumped TSS states, are carried but not counted."""
    model = request.getfixturevalue(name)
    u = _ifas(model, conditions=dict.fromkeys(model.conditions_required, 293.15))
    carried = {s for s in model.species if model.species_phases[s] == "particulate"}
    counted = {s for s, m in zip(model.species, np.asarray(u._density_mask), strict=True) if m}
    assert counted == carried - not_counted
    assert {s for s, m in zip(model.species, np.asarray(u._advect_mask), strict=True) if m} == carried


def _dLdt_with_xnd(asm1, xnd):
    """``dL_f/dt`` of a growing ASM1 film seeded at a COD density of 1e4, with
    ``xnd`` g N/m3 of particulate organic nitrogen."""
    seed = np.array(asm1.default_concentrations())
    for s, v in {"XB_H": 7000.0, "XB_A": 1000.0, "XI": 2000.0, "XS": 0.0, "XP": 0.0}.items():
        seed[asm1.species_index[s]] = v
    seed[asm1.species_index["XND"]] = xnd
    u = _ifas(asm1, dynamic_thickness=True, biofilm_density=1.0e4, detachment_law="constant",
              aeration=Aeration(kla=200.0), biofilm_initial=jnp.asarray(seed))
    p = Plant("p", time_unit="d")
    p.add_unit(u)
    p.add_influent("feed", asm1.influent({}, Q=1000.0), to="r.in")
    return float(np.asarray(p.derivative(p.initial_state()))[-1])


def test_a_growing_films_thickness_does_not_follow_its_organic_nitrogen(asm1):
    """XND is nitrogen (g N/m3) carried on the slowly biodegradable substrate:
    raising it changes no COD in the film, so it must not move the film's
    surface. Summed into the density with the COD solids, it once reversed the
    growth of this film (dL_f/dt from +8.8e-4 to -8.4e-5 m/d)."""
    low, high = _dLdt_with_xnd(asm1, 1.0), _dLdt_with_xnd(asm1, 500.0)
    assert low > 0.0
    assert high == pytest.approx(low, rel=1e-12)


def _monod_film(model, **kw):
    base = dict(name="r", model=model, volume=1.0, input_port_names=["in"],
                specific_surface_area=10.0, fill_fraction=1.0, biofilm_thickness=1e-4,
                n_layers=2, conditions={"T": 293.15})
    base.update(kw)
    return IFASUnit(**base)


def test_a_film_with_no_cod_solids_warns_once_that_its_density_is_in_their_units(
    monod_biofilm_model,
):
    """A model whose attached solids declare no COD (``XB`` in plain g/m3)
    falls back to summing them in their own units, and says so once, at the
    user's call: not again when the unit is read or its plant evaluated, and
    again after an edit in place rebuilds what the unit derives."""
    model = monod_biofilm_model
    with pytest.warns(UserWarning, match=r"'r': no carried particulate of model 'monod_biofilm'"
                      r" declares COD units, so the film's density sums XB") as record:
        u = _monod_film(model)
    assert [w.filename for w in record] == [__file__]
    assert [s for s, m in zip(model.species, np.asarray(u._density_mask), strict=True) if m] == ["XB"]
    seed = np.asarray(u.initial_state()).reshape(3, model.n_species)
    assert seed[1:, model.species_index["XB"]] == pytest.approx(1.0e4, rel=1e-12)
    p = Plant("p", time_unit="d")
    p.add_unit(u)
    p.add_influent("feed", model.influent({"SS": 10.0}, Q=1.0), to="r.in")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        p.derivative(p.initial_state())
    u.biofilm_density = 2.0e4
    with pytest.warns(UserWarning, match="sums XB in their own units"):
        seed = np.asarray(u.initial_state()).reshape(3, model.n_species)
    assert seed[1:, model.species_index["XB"]] == pytest.approx(2.0e4, rel=1e-12)


def test_a_mature_film_seeded_explicitly_never_reads_its_density_so_does_not_warn(
    monod_biofilm_model,
):
    """With the seed given and the film not growing, the density is read
    nowhere, so a model without COD solids is not warned about."""
    model = monod_biofilm_model
    seed = model.concentrations({"XB": 5000.0, "SS": 10.0})
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        u = _monod_film(model, biofilm_initial=seed)
    np.testing.assert_array_equal(np.asarray(u.initial_state()).reshape(3, -1)[1], seed)


def test_declaring_the_attached_solids_in_cod_silences_the_warning(bm1_model):
    """Following the warning's advice: the BM1 model's ``XH`` is declared in
    g_COD/m3, so the film's density counts it, as a growing film, without a
    warning."""
    model = bm1_model
    assert model.species_units["XH"] == "g_COD/m³"
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        u = _monod_film(model, dynamic_thickness=True, biofilm_density=1.0e4,
                        biofilm_initial=model.concentrations({"XH": 1.0e4}))
    counted = [s for s, m in zip(model.species, np.asarray(u._density_mask), strict=True) if m]
    assert counted == ["XH"]


# --- every attached solid is carried, counted in the density or not (#1903) ----

#: The shipped models holding a solid that is attached but carries no COD, so
#: that the film's density does not count it, and is not the lumped TSS state:
#: organic nitrogen, polyphosphate or a metal solid.
UNCOUNTED_SOLIDS = {
    "asm1": {"XND"},
    "asm1_ammonia_limitation": {"XND"},
    "asm2d": {"XPP", "XMeOH", "XMeP"},
    "asm2d_chemp": {"XPP", "X_FePO4", "X_FeOH3"},
    "asm2d_tud": {"XPP"},
    "asm3_biop": {"XPP"},
    "asmn_n2o": {"XND"},
}


def _carried_species(model):
    return [s for s in model.species if model.species_phases[s] == "particulate"]


def test_the_models_with_uncounted_solids_are_all_listed():
    """:data:`UNCOUNTED_SOLIDS` names every shipped model whose film would hold
    one beside COD solids, so a new model joins the tests below."""
    found = {}
    for name in shipped_model_names():
        model = aquakin.load_model(name)
        carried = _carried_species(model)
        cod = set(cod_carrying_species(model, carried))
        rest = set(carried) - cod - {lumped_tss_state(model)}
        if cod and rest:
            found[name] = rest
    assert found == UNCOUNTED_SOLIDS


def _transport(model, scheme, law, rate, layers):
    """What moves each species in a film with no feed and no aeration.

    Returns the unit, the bulk and layer rates less their reaction terms, those
    reaction terms, the concentrations, ``dL_f/dt``, the thickness and the film
    area per volume of tank. ``layers`` scales the seed, layer by layer.
    """
    seed = np.array(model.default_concentrations())
    carried = [model.species_index[s] for s in _carried_species(model)]
    seed[carried] = 100.0 + np.arange(len(carried))  # none zero, all different
    seed[carried] *= 1.0e4 / seed[np.isin(model.species, cod_carrying_species(
        model, _carried_species(model)))].sum()
    unit = _ifas(
        model, conditions=dict.fromkeys(model.conditions_required, 293.15), n_layers=4,
        dynamic_thickness=True, biofilm_density=1.0e4, detachment_law=law, detachment_rate=rate,
        advection_scheme=scheme, biofilm_initial=jnp.asarray(seed),
    )
    n = model.n_species
    state = np.array(unit.initial_state())
    rows = state[:-1].reshape(5, n)
    rows[1:, carried] *= np.asarray(layers)[:, None]
    state = jnp.asarray(state)
    feed = {"in": Stream(Q=jnp.asarray(0.0), C=model.default_concentrations(), model=model)}
    params = model.default_parameters()
    rhs = np.asarray(unit.rhs(jnp.asarray(0.0), state, feed, params))
    y, thickness = unit._split(state)
    conditions = unit._reaction_conditions(feed, None, params)
    rates, _, area = unit._compartment_rates(jnp.asarray(0.0), y, thickness, conditions, params)
    rates = np.asarray(rates)
    moved = rhs[:-1].reshape(5, n) - rates
    return unit, moved, rates, np.asarray(y), rhs[-1], float(thickness), float(area)


@pytest.mark.parametrize("scheme", ["upwind", "limited"])
@pytest.mark.parametrize(("law", "rate", "sign"), [("constant", 0.0, None), ("constant", 0.05, -1)])
@pytest.mark.parametrize("name", sorted(UNCOUNTED_SOLIDS))
def test_moving_the_film_creates_and_loses_no_species(name, law, rate, sign, scheme):
    """The matrix's movement only moves material: a tank's inventory of every
    species, bulk and film, changes by nothing but reaction and diffusion,
    whether the surface follows production alone or detachment thins the film.
    The solids outside the density (XPP, XND, the metal solids) once stayed at
    their concentration while the film's volume changed, so their P and N
    vanished as it thinned."""
    model = aquakin.load_model(name)
    unit, moved, rates, y, dLdt, thickness, area = _transport(
        model, scheme, law, rate, layers=[0.9, 1.0, 1.05, 1.1])
    assert dLdt != 0.0
    assert sign is None or np.sign(dLdt) == sign
    dz = thickness / unit.n_layers
    # d/dt of [bulk + area * dz * sum(layers)], less its reaction and diffusion.
    in_layers = area * dz * moved[1:].sum(axis=0)
    in_volume = area * dLdt / unit.n_layers * y[1:].sum(axis=0)
    scale = np.abs(moved[0]) + np.abs(in_layers) + np.abs(in_volume)
    # ``moved`` is a difference, so it carries the round-off of the rates.
    roundoff = 1e-14 * (np.abs(rates[0]) + area * dz * np.abs(rates[1:]).sum(axis=0))
    left = np.abs(moved[0] + in_layers + in_volume)
    wrong = [s for i, s in enumerate(model.species) if left[i] > 1e-11 * scale[i] + roundoff[i]]
    assert wrong == []
    for s in UNCOUNTED_SOLIDS[name]:  # the round-off allowed hides nothing
        i = model.species_index[s]
        assert roundoff[i] < 1e-6 * scale[i], s


@pytest.mark.parametrize("scheme", ["upwind", "limited"])
@pytest.mark.parametrize("name", sorted(UNCOUNTED_SOLIDS))
def test_a_solid_outside_the_density_moves_in_step_with_the_film(name, scheme):
    """On a film of one composition the matrix carries every attached solid at
    one velocity, so each one's transport is its concentration times a common
    rate, detachment into the bulk included. A pinned thickness hides a solid
    that is not carried from a balance; this does not."""
    model = aquakin.load_model(name)
    _, moved, _, y, _, _, _ = _transport(model, scheme, "constant", 0.05, layers=np.ones(4))
    i_ref = model.species_index[cod_carrying_species(model, _carried_species(model))[0]]
    for s in _carried_species(model):
        i = model.species_index[s]
        # What enters the bulk is the detached solid; compare layers and bulk alike.
        np.testing.assert_allclose(
            moved[:, i] / y[1, i], moved[:, i_ref] / y[1, i_ref], rtol=1e-9, atol=1e-12, err_msg=s)
    assert np.abs(moved[0, i_ref]) > 0.0


@pytest.mark.parametrize(
    ("name", "component", "feed"),
    [
        ("asm1", "N", {"SS": 70.0, "XS": 200.0, "SNH": 30.0, "XND": 10.6, "SALK": 7.0}),
        ("asm2d", "P", {"SF": 150.0, "SA": 60.0, "SNH4": 30.0, "SPO4": 8.0, "XS": 60.0,
                        "SALK": 0.008}),
    ],
)
def test_a_thinning_film_closes_the_phosphorus_and_nitrogen_balance(request, name, component, feed):
    """A film thinning over a plant solve keeps its N and P. An ASM2d film once
    lost a tenth of the balance's phosphorus, held in the polyphosphate its
    surface took with it."""
    model = request.getfixturevalue(name)
    unit = _ifas(model, dynamic_thickness=True, biofilm_density=1.0e4, detachment_law="constant",
                 detachment_rate=1.0e-4, n_layers=3,
                 aeration=Aeration(kla=100.0, species="SO2" if name == "asm2d" else "SO"))
    plant = Plant("p", time_unit="d")
    plant.add_unit(unit)
    plant.add_influent("feed", model.influent(feed, Q=3000.0), to="r.in")
    sol = plant.solve((0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, 11), balance=True)
    thickness = np.asarray(sol.unit_state("r"))[:, -1]
    assert thickness[-1] < 0.95 * thickness[0]
    balance = plant.mass_balance(sol, components=("COD", component))
    assert abs(balance[component].relative_imbalance) < 1.0e-6
    assert abs(balance["COD"].relative_imbalance) < 1.0e-6
