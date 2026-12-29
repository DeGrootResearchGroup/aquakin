"""An influent whose flow, temperature and composition are expressions of time.

The expression language itself is ``tests/unit/test_time_expressions.py``; this
is about an influent following one, and a plant being driven by it.
"""

import jax
import numpy as np
import pytest

import aquakin
from aquakin.plant import CSTRUnit, InfluentExpression, Plant
from tests.conftest import FIXTURES
from tests.finite_difference import central_fd

FEED = dict(SI=30.0, SS=69.5, XI=51.2, XS=202.32, XB_H=28.17, SND=6.95, XND=10.59, SALK=7.0)


def _tank(model, influent):
    plant = Plant("tank", time_unit="d")
    plant.add_unit(CSTRUnit("tank", model, 1000.0, ["in"], conditions={"T": 293.15}))
    plant.add_influent("feed", influent, to="tank.in")
    return plant


def test_a_diurnal_feed_follows_its_expression(asm1):
    influent = InfluentExpression(
        asm1,
        Q="18446 + 4000*sin(2*pi*t)",
        composition={"SNH": "31.6 + 8*sin(2*pi*t)", "SS": 69.5},
    )
    for t, q, snh in [(0.0, 18446.0, 31.6), (0.25, 22446.0, 39.6), (0.75, 14446.0, 23.6)]:
        stream = influent.at(t)
        assert float(stream.Q) == pytest.approx(q)
        assert float(stream.C[asm1.species_index["SNH"]]) == pytest.approx(snh)
        # A constant among expressions stays constant.
        assert float(stream.C[asm1.species_index["SS"]]) == pytest.approx(69.5)


def test_a_species_the_composition_does_not_name_is_absent(asm1):
    """Same convention as InfluentSeries.constant(base="zero"): an unnamed
    species is not in the feed rather than at its YAML reference value."""
    stream = InfluentExpression(asm1, Q=1.0, composition={"SNH": 5.0}).at(0.0)
    assert float(stream.C[asm1.species_index["XI"]]) == 0.0
    assert float(stream.C[asm1.species_index["SNH"]]) == 5.0


def test_a_plain_number_needs_no_expression(asm1):
    """So a partly-patterned feed costs nothing for the parts that are not."""
    influent = InfluentExpression(asm1, Q=2000.0, composition={"SNH": 30.0}, T=288.15)
    for t in (0.0, 5.0, 1e6):
        stream = influent.at(t)
        assert float(stream.Q) == 2000.0
        assert float(stream.scalars["T"]) == pytest.approx(288.15)


def test_temperature_is_carried_only_when_given(asm1):
    assert "T" not in InfluentExpression(asm1, Q=1.0).at(0.0).scalars
    assert float(
        InfluentExpression(asm1, Q=1.0, T="285 + 3*sin(2*pi*t)").at(0.25).scalars["T"]
    ) == (pytest.approx(288.0))


def test_the_expressions_keep_their_own_clock(asm1):
    """An expression written in days means days, even on a plant running on
    hours -- in_time_unit converts the t it is given and the flow it returns,
    not the expression."""
    daily = InfluentExpression(asm1, Q="2400*t", composition={"SNH": "t"})
    hourly = daily.in_time_unit("h")
    # Six hours in is a quarter of a day: the same point of the pattern...
    assert float(hourly.at(6.0).C[asm1.species_index["SNH"]]) == pytest.approx(0.25)
    assert float(daily.at(0.25).C[asm1.species_index["SNH"]]) == pytest.approx(0.25)
    # ...and the flow comes back per hour rather than per day.
    assert float(hourly.at(6.0).Q) == pytest.approx(float(daily.at(0.25).Q) / 24.0)
    # Asking for the clock it already has changes nothing.
    assert daily.in_time_unit(None) is daily


@pytest.mark.parametrize(
    ("units", "key", "expected"),
    [
        ({"Q": "m3/h"}, "Q", 2400.0),  # 100 m3/h on a model running on days
        ({"T": "degC"}, "T", 288.15),  # 15 degC
    ],
)
def test_declared_units_are_converted_as_the_expression_is_read(asm1, units, key, expected):
    """A string cannot be scaled in place the way a sampled array can, so the
    factor is applied to the result -- which is the same number."""
    # T is kelvin unless units declare degC.
    influent = InfluentExpression(asm1, Q=100.0, T=15.0 if "T" in units else 288.15, units=units)
    stream = influent.at(0.0)
    got = float(stream.Q) if key == "Q" else float(stream.scalars["T"])
    assert got == pytest.approx(expected)


def test_a_plant_is_driven_by_the_pattern(asm1):
    """The point of the feature: a dynamic run that follows a load pattern with
    no table file anywhere."""
    plant = _tank(
        asm1,
        InfluentExpression(
            asm1,
            Q="2000 + 500*sin(2*pi*t)",
            composition={**FEED, "SNH": "31.6 + 10*sin(2*pi*t)"},
        ),
    )
    t = np.linspace(0.0, 1.0, 25)
    solution = plant.solve(t_span=(0.0, 1.0), t_eval=t)
    stream = plant.stream(solution, "tank.out")
    Q = np.asarray(stream.Q)
    # The effluent flow is the feed flow, so it carries the swing exactly.
    assert Q.min() == pytest.approx(1500.0)
    assert Q.max() == pytest.approx(2500.0)
    assert np.all(np.isfinite(np.asarray(stream.C)))
    # And the reactor actually sees the load vary, not just the flow.
    snh = np.asarray(stream.C[:, asm1.species_index["SNH"]])
    assert snh.max() - snh.min() > 1.0


def test_a_gradient_flows_through_a_solve_the_pattern_drives(asm1):
    """It is evaluated inside the jitted right-hand side, so a calibration
    through a patterned feed has to stay differentiable: the gradient matches a
    central finite difference."""
    plant = _tank(asm1, InfluentExpression(asm1, Q="2000 + 500*sin(2*pi*t)", composition=FEED))
    t = np.array([0.0, 0.2])

    def final_snh(params):
        solution = plant.solve(t_span=(0.0, 0.2), t_eval=t, params=params)
        return plant.stream(solution, "tank.out", params).C[-1, asm1.species_index["SNH"]]

    p = plant.default_parameters()
    grad = np.asarray(jax.grad(final_snh)(p))
    assert np.all(np.isfinite(grad))
    i = asm1.param_index["muA"]
    assert grad[i] == pytest.approx(central_fd(final_snh, p, i), rel=1e-4)


@pytest.mark.parametrize("Q", ["2000 + 500*sqrt(t)", "2000 + 50*log(1 + t)"])
def test_a_pattern_on_a_singular_function_still_differentiates(asm1, Q):
    """``sqrt`` and ``log`` are guarded, and a clock is where it matters most.

    Their derivative is infinite at zero and **every solve starts at t = 0**, so
    an unguarded ``sqrt(t)`` sits on the singularity at the first step of every
    run. The failure is quiet: the forward solve is unaffected -- same
    trajectory, same answer -- and only the gradient breaks, as ``0 * inf = nan``
    in the backward linearization diverges the adjoint. It surfaces as an
    exhausted solver step budget, which points at the integrator rather than at
    the influent, so this is pinned rather than left to be rediscovered.

    ``log(1 + t)`` is the written form a clock wants: ``log``'s guard protects
    the gradient only, and its value at ``t = 0`` is still ``-inf``, which no
    guard can hide and which fails the forward solve honestly.

    The gradient is checked against a central finite difference, so a guard
    that returned a finite but wrong derivative would not pass.
    """
    plant = _tank(asm1, InfluentExpression(asm1, Q=Q, composition=FEED))
    t = np.array([0.0, 0.2])

    def final_snh(params):
        solution = plant.solve(t_span=(0.0, 0.2), t_eval=t, params=params)
        return plant.stream(solution, "tank.out", params).C[-1, asm1.species_index["SNH"]]

    p = plant.default_parameters()
    value = float(final_snh(p))
    assert np.isfinite(value)
    grad = np.asarray(jax.grad(final_snh)(p))
    assert np.all(np.isfinite(grad))
    i = asm1.param_index["muA"]
    assert grad[i] == pytest.approx(central_fd(final_snh, p, i), rel=1e-4)


def test_what_is_refused(asm1):
    with pytest.raises(ValueError, match="not species of model"):
        InfluentExpression(asm1, Q=1.0, composition={"NOPE": 1.0})
    with pytest.raises(ValueError, match="Did you mean"):
        InfluentExpression(asm1, Q=1.0, composition={"SNHH": 1.0})
    # An unreadable expression is a load-time error naming the field, not a
    # failure inside the first solve.
    with pytest.raises(ValueError, match="the flow:"):
        InfluentExpression(asm1, Q="1 +")
    with pytest.raises(ValueError, match="species 'SNH':"):
        InfluentExpression(asm1, Q=1.0, composition={"SNH": "wobble(t)"})
    with pytest.raises(ValueError, match="the temperature:"):
        InfluentExpression(asm1, Q=1.0, T="t +")
    with pytest.raises(ValueError, match="not 't', 'Q', 'T' or a species"):
        InfluentExpression(asm1, Q=1.0, units={"zz": "d"})
    with pytest.raises(ValueError, match="cannot be read"):
        InfluentExpression(asm1, Q=1.0, units={"Q": "furlongs"})
    with pytest.raises(ValueError, match="units values must be strings"):
        InfluentExpression(asm1, Q=1.0, units={"Q": 3.0})


def test_a_unit_measuring_another_quantity_is_refused(asm1):
    """Only the scale may differ. Converting a mass flow to a volume flow would
    need a density, which the influent has no way to know."""
    with pytest.raises(ValueError, match="cannot be converted to"):
        InfluentExpression(asm1, Q=1.0, units={"Q": "kg/d"})


@pytest.mark.parametrize("bad", ["hours", "kg"])
def test_a_clock_that_is_not_a_time_is_refused_at_every_entry(asm1, bad):
    """An unreadable clock gives no conversion factor, which used to act as a
    scale of 1 without a word; each way a feed is given a clock refuses it."""
    from aquakin.plant.influent import InfluentSeries, declare_clock

    message = "must be a unit of time such as 'd', 'h', 'min' or 's'"
    with pytest.raises(ValueError, match=f"time_unit {message}; got '{bad}'"):
        InfluentExpression(asm1, Q="100 + t", time_unit=bad)
    with pytest.raises(ValueError, match=f"clock {message}; got '{bad}'"):
        InfluentExpression(asm1, Q="100 + t").in_time_unit(bad)
    series = InfluentSeries.constant(asm1, Q=2400.0)
    with pytest.raises(ValueError, match=f"time_unit {message}; got '{bad}'"):
        series.in_time_unit(bad)
    with pytest.raises(ValueError, match=f"time_unit {message}; got '{bad}'"):
        declare_clock(series, bad)
    # A readable clock still converts: 2400 m³/d is 100 m³/h.
    assert float(series.in_time_unit("h").Q[0]) == pytest.approx(100.0, rel=1e-12)


# ---------------------------------------------------------------------------
# Through a flowsheet spec
# ---------------------------------------------------------------------------


def test_a_pattern_round_trips_through_a_spec_with_no_table_file(tmp_path, asm1):
    """The point of writing the feed as text: it goes in the spec as it stands,
    so there is no CSV to carry beside the flowsheet."""
    plant = _tank(
        asm1,
        InfluentExpression(
            asm1,
            Q="2000 + 500*sin(2*pi*t)",
            composition={**FEED, "SNH": "31.6 + 10*sin(2*pi*t)"},
            T=288.15,
        ),
    )
    spec = plant.to_spec(tmp_path / "flowsheet.yaml")
    entry = spec["units"]["feed"]
    assert entry["Q"] == "2000 + 500*sin(2*pi*t)"
    assert entry["composition"]["SNH"] == "31.6 + 10*sin(2*pi*t)"
    assert entry["composition"]["SS"] == 69.5  # a constant stays a number
    assert entry["series"] is None
    assert not (tmp_path / "data").exists()

    rebuilt = Plant.from_spec(tmp_path / "flowsheet.yaml")
    assert isinstance(rebuilt.influents["feed"], InfluentExpression)
    for t in (0.0, 0.25, 0.75):
        before, after = plant.influents["feed"].at(t), rebuilt.influents["feed"].at(t)
        assert float(before.Q) == pytest.approx(float(after.Q))
        np.testing.assert_allclose(np.asarray(before.C), np.asarray(after.C))
        assert float(before.scalars["T"]) == pytest.approx(float(after.scalars["T"]))


def test_a_feed_of_plain_numbers_is_still_a_sampled_series(tmp_path, asm1):
    """So every spec written before expressions existed reads back unchanged."""
    from aquakin.plant import InfluentSeries

    plant = _tank(asm1, InfluentSeries.constant(asm1, Q=2000.0, T=288.15, **FEED))
    plant.to_spec(tmp_path / "flowsheet.yaml")
    rebuilt = Plant.from_spec(tmp_path / "flowsheet.yaml")
    assert isinstance(rebuilt.influents["feed"], InfluentSeries)


def test_an_unreadable_expression_in_a_spec_names_the_setting(tmp_path, asm1):
    import yaml

    plant = _tank(asm1, InfluentExpression(asm1, Q=2000.0, composition=FEED))
    plant.to_spec(tmp_path / "flowsheet.yaml")
    doc = yaml.safe_load((tmp_path / "flowsheet.yaml").read_text())
    doc["units"]["feed"]["Q"] = "2000 + wobble(t)"
    (tmp_path / "flowsheet.yaml").write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="'Q'"):
        Plant.from_spec(tmp_path / "flowsheet.yaml")


def test_a_pattern_holding_a_non_finite_value_is_refused_by_the_spec(tmp_path, asm1):
    """``inf`` builds (it is a number), but a spec is strict JSON and holds no
    such value, so writing one has to say which influent and which field."""
    from aquakin.plant.spec import SpecError

    plant = _tank(asm1, InfluentExpression(asm1, Q=float("inf"), composition=FEED))
    with pytest.raises(SpecError, match=r"influent 'feed' holds a value that is not finite \(Q\)"):
        plant.to_spec(tmp_path / "flowsheet.yaml")


@pytest.fixture
def clockless_model(tmp_path):
    """The simple decay model with its rate constant's time unit removed, so
    the model has no inferable time unit."""
    text = (FIXTURES / "simple_model.yaml").read_text().replace('units: "s-1"', 'units: "1"')
    path = tmp_path / "clockless.yaml"
    path.write_text(text)
    model = aquakin.load_model_from_file(path)
    assert model.time_unit is None
    return model


def test_a_flow_unit_with_no_model_clock_is_refused(clockless_model):
    """A declared Q unit has nothing to convert to when the model fixes no time
    unit, so it is refused rather than silently left unconverted; given a clock
    of its own, the same feed is read."""
    with pytest.raises(ValueError, match=r"units declares \['Q'\], but model 'simple_decay' has no time unit"):
        InfluentExpression(clockless_model, Q="100", composition={"A": "1"}, units={"Q": "m3/h"})
    feed = InfluentExpression(
        clockless_model, Q="100", composition={"A": "1"}, units={"Q": "m3/h"}, time_unit="h"
    )
    assert float(feed.at(0.0).Q) == pytest.approx(100.0)
    # With no Q unit there is nothing to convert, so no clock is needed.
    plain = InfluentExpression(clockless_model, Q="100", composition={"A": "1"}, units={"A": "mmol/L"})
    assert float(plain.at(0.0).Q) == pytest.approx(100.0)



# ---------------------------------------------------------------------------
# Named constants: plant parameters an analysis can move
# ---------------------------------------------------------------------------

# A -> B at k = 0.1 /s in a 100 m3 tank fed 10 m3/s of A following
# a0 + amp*sin(2*pi*t/10) (the simple model, on its own clock of seconds).
K_DECAY, V_TANK, Q_FEED, PERIOD = 0.1, 100.0, 10.0, 10.0


def _decay_tank(simple_model, **constants):
    plant = Plant("tank", time_unit="s")
    plant.add_unit(CSTRUnit("tank", simple_model, V_TANK, ["in"], conditions={"T": 293.15}))
    feed = InfluentExpression(
        simple_model,
        Q="Q0",
        composition={"A": f"a0 + amp*sin(2*pi*t/{PERIOD:g})"},
        constants={"Q0": Q_FEED, "a0": 1.0, "amp": 0.5, **constants},
    )
    plant.add_influent("feed", feed, to="tank.in")
    return plant


def test_each_constant_is_a_plant_parameter_after_the_temperature_offset(asm1, simple_model):
    """In the order given, seeded with its value; an influent carrying a
    temperature has its offset first."""
    plant = _decay_tank(simple_model)
    names = [n for n in plant.parameter_names() if n.startswith("feed.")]
    assert names == ["feed.Q0", "feed.a0", "feed.amp"]
    defaults = plant.default_parameters()
    assert [float(defaults[plant.parameter_index(n)]) for n in names] == [Q_FEED, 1.0, 0.5]

    warm = _tank(
        asm1,
        InfluentExpression(asm1, Q="Q0", composition=FEED, T=288.15, constants={"Q0": 2000.0}),
    )
    assert [n for n in warm.parameter_names() if n.startswith("feed.")] == [
        "feed.T_offset",
        "feed.Q0",
    ]


def test_the_derivative_by_an_amplitude_is_the_closed_form(simple_model):
    """``dA/dt = (Q/V)(A_in(t) - A) - k A`` is linear, so its sensitivity to
    the amplitude obeys ``dS/dt = (Q/V) sin(w t) - lam S`` (``lam = Q/V + k``),
    with ``S(t) = (Q/V)(lam sin(w t) - w cos(w t) + w e^(-lam t)) / (lam^2 + w^2)``
    from ``S(0) = 0``."""
    plant = _decay_tank(simple_model)
    y0 = plant.initial_state().at[0].set(0.0).at[1].set(0.0)
    times = np.array([0.0, 4.0, 12.5, 20.0])
    i = plant.parameter_index("feed.amp")

    def tank_a(params):
        solution = plant.solve((0.0, 20.0), params=params, y0=y0, t_eval=times, rtol=1e-10)
        return solution.state[:, 0]

    sensitivity = np.asarray(jax.jacrev(tank_a)(plant.default_parameters())[:, i])
    lam, w, d = Q_FEED / V_TANK + K_DECAY, 2 * np.pi / PERIOD, Q_FEED / V_TANK
    expected = d * (lam * np.sin(w * times) - w * np.cos(w * times) + w * np.exp(-lam * times))
    np.testing.assert_allclose(sensitivity, expected / (lam**2 + w**2), rtol=1e-6, atol=1e-10)


def test_a_steady_state_moves_with_a_constant_by_the_closed_form(simple_model):
    """With no amplitude the tank settles at ``A = Q a0 / (Q + k V)``, so
    ``dA/dQ0 = a0 k V / (Q + k V)^2`` and ``dA/da0 = Q / (Q + k V)``."""
    plant = _decay_tank(simple_model, amp=0.0)
    params = plant.default_parameters()
    state = plant.steady_state(params, tol=1e-12).state
    denominator = Q_FEED + K_DECAY * V_TANK
    assert float(state[0]) == pytest.approx(Q_FEED / denominator, rel=1e-8)
    s = plant.steady_state_sensitivity(
        params, state=state, output_fn=lambda y: y[0], wrt=["feed.Q0", "feed.a0"]
    )
    expected = [[K_DECAY * V_TANK / denominator**2, Q_FEED / denominator]]
    np.testing.assert_allclose(np.asarray(s), expected, rtol=1e-7)


def test_a_vector_without_the_influent_s_block_reads_the_constants_given(simple_model):
    """A kinetic-only vector holds no slot for the influent, so its
    expressions read the values given (and a temperature gets no offset)."""
    from aquakin.plant.flow_setpoint import influent_stream

    plant = _decay_tank(simple_model, amp=0.0, a0=2.0)
    kinetic = plant.default_parameters()[: simple_model.n_params]
    full = plant.parameter_values({"feed.a0": 3.0})
    assert float(influent_stream(plant, "feed", 0.0, kinetic, None).C[0]) == 2.0
    assert float(influent_stream(plant, "feed", 0.0, full, None).C[0]) == 3.0


def test_the_reports_read_the_constants_the_solve_did(simple_model):
    """The influent a run's saved columns, chart and mass balance report is
    the one the solve was fed, at the run's parameters, not the constants given."""
    from aquakin.plant.charts import solution_table
    from aquakin.plant.saved.saving import influent_columns

    plant = _decay_tank(simple_model)
    params = plant.parameter_values({"feed.Q0": 4.0, "feed.amp": 0.2})
    times = np.linspace(0.0, 10.0, 11)
    solution = plant.solve((0.0, 10.0), params=params, t_eval=times)
    a_in = 1.0 + 0.2 * np.sin(2 * np.pi * times / PERIOD)

    columns = influent_columns(plant, times, params)
    np.testing.assert_allclose(columns["feed.Q"], 4.0)
    np.testing.assert_allclose(columns["feed.A"], a_in, rtol=1e-12)
    table = solution_table(solution, ["feed"], ["Q", "A"], params)
    np.testing.assert_allclose(np.asarray(table["columns"]["feed.Q"]), 4.0)
    # The tank passes the flow it is fed.
    np.testing.assert_allclose(np.asarray(plant.stream(solution, "tank.out", params).Q), 4.0)


def test_a_mass_balance_closes_at_the_constants_the_solve_read(asm1):
    """Read at the constants given, the inflow would be half the one solved."""
    plant = _tank(asm1, InfluentExpression(asm1, Q="Q0", composition=FEED, constants={"Q0": 2000.0}))
    params = plant.parameter_values({"feed.Q0": 4000.0})
    solution = plant.solve((0.0, 0.5), params=params, t_eval=np.linspace(0.0, 0.5, 401))
    balance = plant.mass_balance(solution, params=params, components=["COD", "N"])
    assert balance.closed(rtol=1e-3), balance.summary()


def test_a_check_before_the_solve_reads_the_constants_it_is_given(make_small_sbr_plant):
    """A batch-fed SBR compares its feed with its fill schedule before the
    solve: at a fill flow the parameters move off the schedule, it refuses."""
    plant = make_small_sbr_plant("batch")
    sbr = plant.units["sbr"]
    fed = Plant("fed", time_unit="s")
    fed.add_unit(sbr)
    fed.add_influent(
        "feed",
        InfluentExpression(
            sbr.model,
            Q="q*(1 - step(mod(t, 27) - 5))",
            composition={"A": 1.0},
            constants={"q": 10.0},
        ),
        to="sbr.feed",
    )
    fed.solve(t_span=(0.0, 1.0))
    with pytest.raises(ValueError, match=r"has feed='batch', but its inlet delivers Q=7"):
        fed.solve(t_span=(0.0, 1.0), params=fed.parameter_values({"feed.q": 7.0}))


def test_what_is_refused_of_a_constant(asm1):
    with pytest.raises(ValueError, match="no expression of the influent reads the constant 'B'"):
        InfluentExpression(asm1, Q="A", constants={"A": 1.0, "B": 2.0})
    with pytest.raises(ValueError, match="'T_offset' has the name of the influent's"):
        InfluentExpression(asm1, Q="T_offset", constants={"T_offset": 1.0})
    # A name the expression language already has is no constant's.
    for name in ("t", "pi", "sin"):
        with pytest.raises(ValueError, match=f"the constant '{name}' takes a name the expression"):
            InfluentExpression(asm1, Q=f"1 + {name}", constants={name: 1.0})


def test_constants_round_trip_through_a_spec(tmp_path, simple_model):
    plant = _decay_tank(simple_model)
    spec = plant.to_spec(tmp_path / "flowsheet.yaml")
    assert spec["units"]["feed"]["constants"] == {"Q0": Q_FEED, "a0": 1.0, "amp": 0.5}
    rebuilt = Plant.from_spec(tmp_path / "flowsheet.yaml")
    assert rebuilt.parameter_names() == plant.parameter_names()
    np.testing.assert_array_equal(rebuilt.default_parameters(), plant.default_parameters())



def test_a_spec_refuses_constants_beside_a_table(tmp_path, simple_model):
    import yaml

    plant = _decay_tank(simple_model)
    plant.to_spec(tmp_path / "flowsheet.yaml")
    doc = yaml.safe_load((tmp_path / "flowsheet.yaml").read_text())
    entry = doc["units"]["feed"]
    entry.update(series="feed.csv", Q=None, composition={})
    (tmp_path / "flowsheet.yaml").write_text(yaml.safe_dump(doc))
    with pytest.raises(ValueError, match="nor units or constants"):
        Plant.from_spec(tmp_path / "flowsheet.yaml")


def test_a_feeds_switches_are_on_the_plants_clock(simple_model):
    """Written in days, a daily pulse of an hour from day 2 is at hours 48 and 0, 1,
    24, 25, ... on a plant running on hours; which are not found does not change."""
    feed = InfluentExpression(
        simple_model, Q="100 + step(t - 2)", composition={"A": "step(1/24 - mod(t, 1))"},
        time_unit="d",
    )
    hourly = feed.in_time_unit("h")
    for f, scale in ((feed, 1.0), (hourly, 24.0)):
        np.testing.assert_allclose(np.asarray(f.switch_times()) / scale, [2.0])
        rows = np.asarray(f.repeating_switches()) / scale
        np.testing.assert_allclose(rows, [[0.0, 1.0], [1 / 24, 1.0]], atol=1e-12)
    hidden = InfluentExpression(simple_model, Q="100 + step(sin(t))", time_unit="d")
    assert hidden.unlocated_switches() == ["100 + step(sin(t))"]
    assert hidden.in_time_unit("h").unlocated_switches() == ["100 + step(sin(t))"]
