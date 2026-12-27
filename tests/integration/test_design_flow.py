"""A feed far from the flow its plant was designed for warns (#1888).

m3/h read as m3/d is 24 times too small, and an almost unfed plant treats its
wastewater very well. The builders record the flow their pumps are sized from;
the mean of the main feed is compared with it. No number changes.
"""

import warnings

import jax
import jax.numpy as jnp
import pytest

import aquakin
from aquakin.plant import (
    CSTRUnit,
    DesignFlowWarning,
    InfluentExpression,
    InfluentSeries,
    Plant,
    build_a2o,
)
from aquakin.plant.bsm import build_bsm1, build_bsm1_closed_loop, build_bsm2, load_bsm1_influent
from aquakin.plant.bsm.bsm2 import bsm2_asm1_model
from aquakin.plant.design_flow import DESIGN_FLOW_FACTOR, design_flow_finding
from aquakin.plant.influent import expression_flow
from aquakin.plant.spec import SpecError, check_spec, spec_fingerprint

BSM1_Q = 18446.0
FEED = {"SS": 69.5, "XS": 202.32, "XB_H": 28.17, "SNH": 31.56, "SALK": 7.0}


def _bsm1(asm1, Q=None, **options):
    plant = build_bsm1(asm1, use_takacs=False, **options)
    if Q is not None:
        plant.add_influent("feed", asm1.influent(FEED, Q=Q))
    return plant


def _caught(action):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        action()
    return [w for w in caught if w.category is DesignFlowWarning]


def test_the_builders_record_what_their_pumps_are_sized_from(asm1, adm1):
    assert _bsm1(asm1).design_flow == BSM1_Q
    assert _bsm1(asm1, Q_avg=9000.0).design_flow == 9000.0
    assert build_bsm1_closed_loop(asm1).design_flow == BSM1_Q
    assert build_bsm2(asm1, adm1).design_flow == 20648.0
    assert build_a2o(aquakin.load_model("asm2d"), Q_avg=5000.0).design_flow == 5000.0
    assert Plant("own", time_unit="d").design_flow is None


RUNS = {
    "solve": lambda plant: plant.solve(t_span=(0.0, 0.01)),
    "steady_state": lambda plant: plant.steady_state(),
    "solve_sensitivity": lambda plant: plant.solve_sensitivity(
        plant.default_parameters(), t_span=(0.0, 0.01), wrt=["asm1.muA"]),
}


@pytest.mark.parametrize("run", RUNS)
def test_a_feed_in_m3_per_hour_warns_once_at_the_callers_line(asm1, run):
    plant = _bsm1(asm1, BSM1_Q / 24.0)
    (found,) = _caught(lambda: RUNS[run](plant))
    message = str(found.message)
    for part in ("BSM1", "(feed)", "768.6 m³/d", "24 times smaller", "1.845e+04"):
        assert part in message
    assert found.filename == __file__


@pytest.mark.parametrize("factor, hint", [
    (1 / 24, "24 times smaller than the 1.845e+04 m³/d its pumps were sized for. "
             "Check the flow's unit (m³/h read as m³/d is 24 times too small)"),
    (24.0, "24 times larger than the 1.845e+04 m³/d its pumps were sized for. "
           "Check the flow's unit (m³/d read as m³/h is 24 times too large)"),
])
def test_the_hint_goes_the_way_the_flow_is_off(asm1, factor, hint):
    assert hint in design_flow_finding(_bsm1(asm1, factor * BSM1_Q))


def test_a_compiled_plant_warns_as_the_plant_does(asm1):
    """It is told the design flow each time it is compiled, as it is the endpoints."""
    plant = _bsm1(asm1, BSM1_Q / 24.0)
    compiled = plant.compile()
    assert compiled.design_flow == BSM1_Q
    assert len(_caught(lambda: RUNS["solve"](compiled))) == 1
    plant.design_flow = None
    assert plant.compile().design_flow is None
    assert _caught(lambda: RUNS["solve"](plant.compile())) == []


@pytest.mark.parametrize("weather", ["dry", "rain", "storm"])
def test_the_benchmark_weather_is_silent(asm1, weather):
    """The storm peaks at over three times the design flow; its mean does not."""
    plant = build_bsm1(asm1)
    feed = load_bsm1_influent(weather, asm1)
    plant.add_influent("feed", feed)
    assert design_flow_finding(plant) is None


@pytest.mark.parametrize("factor, warns", [
    (DESIGN_FLOW_FACTOR, False), (1.01 * DESIGN_FLOW_FACTOR, True),
    (1.0 / DESIGN_FLOW_FACTOR, False), (0.99 / DESIGN_FLOW_FACTOR, True),
])
def test_the_limits(asm1, factor, warns):
    assert (design_flow_finding(_bsm1(asm1, factor * BSM1_Q)) is not None) == warns


def test_the_mean_is_weighted_by_time(asm1):
    """One short sample at 40 times the flow in a ten-day record is a small part
    of the mean, though the plain average of the samples is over the limit."""
    Q = BSM1_Q * jnp.array([1.0, 1.0, 40.0, 1.0, 1.0])
    C = jnp.tile(asm1.concentrations(FEED, base="zero"), (5, 1))
    plant = _bsm1(asm1)
    plant.add_influent("feed", InfluentSeries(
        t=jnp.array([0.0, 5.0, 5.05, 5.1, 10.0]), Q=Q, C=C, model=asm1))
    assert float(Q.mean()) > DESIGN_FLOW_FACTOR * BSM1_Q
    assert design_flow_finding(plant) is None


def test_only_the_feed_at_the_inlet_is_judged(adm1):
    """The influent wired to BSM2's inlet, wherever its options put that port;
    a plant with no feed there has nothing to judge."""
    asm1 = bsm2_asm1_model()
    plant = build_bsm2(asm1, adm1)
    assert design_flow_finding(plant) is None       # no feed at the inlet yet
    plant.add_influent("feed", asm1.influent(FEED, Q=20648.0, T=288.15))
    assert design_flow_finding(plant) is None
    small = build_bsm2(asm1, adm1)
    small.add_influent("feed", asm1.influent(FEED, Q=860.0, T=288.15))
    assert "(feed)" in design_flow_finding(small)


def test_a_pattern_is_averaged_over_a_day_in_the_check_and_says_so(asm1):
    plant = _bsm1(asm1)
    plant.add_influent("feed", InfluentExpression(
        asm1, Q="768.6 + 300*sin(2*pi*t)", composition=FEED))
    (message,) = plant.check().warnings
    assert "over one day" in message and "768.6" in message


def test_the_check_reports_it_without_a_solve(asm1):
    plant = _bsm1(asm1, BSM1_Q / 24.0)
    result = plant.check()
    assert result.ok and "24 times smaller" in result.warnings[0]
    assert result.warnings[0] in check_spec(plant.to_spec())["warnings"]


def test_a_plant_without_a_design_flow_is_never_judged(asm1):
    plant = Plant("own", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, volume=1000.0, input_port_names=["in"],
                            conditions={"T": 293.15}))
    plant.add_influent("feed", asm1.influent(FEED, Q=1.0), to="tank.in")
    assert plant.check().warnings == []
    bsm1 = _bsm1(asm1, 1.0)
    bsm1.design_flow = None
    assert design_flow_finding(bsm1) is None


def test_a_flowsheet_file_keeps_it(asm1):
    spec = _bsm1(asm1, BSM1_Q, Q_avg=9000.0).to_spec()
    assert spec["design_flow"] == 9000.0
    assert Plant.from_spec(spec).design_flow == 9000.0


def test_a_flowsheet_file_without_it_opens_unchanged(asm1):
    """The entry is optional, and since it changes no result it is not part of
    the fingerprint: adding it makes no saved study stale."""
    spec = _bsm1(asm1, BSM1_Q / 24.0).to_spec()
    old = {k: v for k, v in spec.items() if k != "design_flow"}
    plant = Plant.from_spec(old)
    assert plant.design_flow is None and plant.check().warnings == []
    assert spec_fingerprint(old) == spec_fingerprint(spec)


@pytest.mark.parametrize("value", [0.0, -5.0, float("inf"), "many"])
def test_a_design_flow_that_is_no_flow_is_refused(asm1, value):
    spec = {**_bsm1(asm1, BSM1_Q).to_spec(), "design_flow": value}
    with pytest.raises(SpecError, match="design_flow"):
        Plant.from_spec(spec)


def test_a_record_of_one_sample_is_its_own_mean(asm1):
    C = asm1.concentrations(FEED, base="zero")[None]
    for Q, warns in ((BSM1_Q, False), (BSM1_Q / 24.0, True)):
        plant = _bsm1(asm1)
        plant.add_influent("feed", InfluentSeries(
            t=jnp.zeros(1), Q=jnp.full(1, Q), C=C, model=asm1))
        assert (design_flow_finding(plant) is not None) == warns


def test_a_feed_of_nothing_warns_without_a_ratio(asm1):
    """No division by the zero mean."""
    message = design_flow_finding(_bsm1(asm1, 0.0))
    assert "is 0 m³/d, far smaller than" in message


def test_a_flow_being_differentiated_is_not_judged(asm1):
    """The flow holds no number under a gradient: the check neither fails nor
    warns, though the value is 24 times too small."""
    found, C = [], jnp.tile(asm1.concentrations(FEED, base="zero"), (2, 1))

    def fed(Q):
        plant = _bsm1(asm1)
        plant.add_influent("feed", InfluentSeries(
            t=jnp.array([0.0, 1.0]), Q=jnp.stack([Q, Q]), C=C, model=asm1))
        found.append(design_flow_finding(plant))
        return Q

    assert float(jax.grad(fed)(BSM1_Q / 24.0)) == 1.0
    assert found == [None]


@pytest.mark.parametrize("recorded", [True, False])
def test_a_known_flow_is_judged_inside_a_trace(asm1, recorded):
    """A solve under ``jax.jit`` whose feed is concrete warns as one outside."""
    if recorded:
        plant = _bsm1(asm1, BSM1_Q / 24.0)
    else:
        plant = _bsm1(asm1)
        plant.add_influent("feed", InfluentExpression(asm1, BSM1_Q / 24.0, FEED))
    params, y0 = plant.default_parameters(), plant.initial_state()

    def end(scale):
        return plant.solve(t_span=(0.0, 0.01), params=params * scale, y0=y0).state

    assert len(_caught(lambda: jax.eval_shape(end, 1.0))) == 1


def test_a_record_at_one_instant_is_read_at_its_last_sample(asm1):
    """A repeated time writes a step, so a record may hold nothing else; its
    average over no time would be nan, and the feed is its last sample."""
    C = jnp.tile(asm1.concentrations(FEED, base="zero"), (2, 1))
    for Q, warns in (([1.0, BSM1_Q], False), ([BSM1_Q, 1.0], True)):
        plant = _bsm1(asm1)
        plant.add_influent("feed", InfluentSeries(t=jnp.ones(2), Q=jnp.array(Q), C=C, model=asm1))
        assert float(plant.influents["feed"].at(jnp.asarray(5.0)).Q) == Q[-1]
        assert (design_flow_finding(plant) is not None) == warns


def test_the_flow_alone_is_the_flow_of_the_whole_feed(asm1):
    """``expression_flow`` reads the flow without the composition: the same numbers as
    ``at``, for one time or many, varying or constant."""
    times = jnp.linspace(0.0, 1.0, 7)
    for Q in ("18446 + 3000*sin(2*pi*t)", "18446"):
        feed = InfluentExpression(asm1, Q=Q, composition=FEED)
        whole = jnp.array([feed.at(t).Q for t in times])
        assert expression_flow(feed, times).shape == (7,)
        assert jnp.array_equal(expression_flow(feed, times), whole)
        assert float(expression_flow(feed, times[2])) == float(whole[2])
