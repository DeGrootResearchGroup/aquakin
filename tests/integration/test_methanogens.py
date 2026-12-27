"""A digester whose methane producers are not growing warns (#1851).

The methane producers are found from what a model declares (methane by its
COD-to-carbon ratio, the populations whose growth forms it), and only a
digester is checked: a unit or reactor carrying a methane gas phase. A
producer is not growing when it has washed out (below ``WASHED_OUT_FRACTION``
of the largest biomass) or forms at less than ``GROWTH_TO_DECAY_FLOOR`` of its
decay; the measurements behind the threshold are on #1851. No number changes.
"""

import copy
import gc
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.core.methanogens import (
    GROWTH_TO_DECAY_FLOOR,
    MethanogensNotGrowingWarning,
    has_methane_gas_phase,
    methane_producers,
    not_growing_producers,
    state_pH,
    warn_not_growing_producers,
)
from aquakin.core.tracing import is_traced
from aquakin.integrate.dispersed_flow import TanksInSeries
from aquakin.plant import InfluentSeries, Plant
from aquakin.plant.biogas import digester_unit_name, is_digester
from aquakin.plant.cstr import CSTRUnit
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.errors import NoDigesterError
from aquakin.plant.headspace import HeadspaceDigesterUnit
from aquakin.plant.state_checks import check_returned_state
from aquakin.schema.loader import shipped_model_names
from tests.helpers import FeedTemperatureDigester
from tests.validation.bsm2_digester_reference import INFLUENT, Q_FEED, REFERENCE_SS, T_OP, V_LIQ

#: The one shipped model with methane producers; the three plant-wide examples
#: have AC and H2M (``test_the_plantwide_examples_have_ac_and_h2m``).
PRODUCERS = {"adm1": ("ac", "h2")}


def _reference_state(adm1, **changes):
    """BSM2's published digester state over adm1's defaults, with ``changes``."""
    C = np.asarray(adm1.default_concentrations()).copy()
    for name, value in {**REFERENCE_SS, **changes}.items():
        C[adm1.species_index[name]] = value
    return C


@pytest.fixture(scope="module")
def conditions():
    return aquakin.SpatialConditions.uniform(T=T_OP).fields


def _found(model, C, conditions):
    return {
        f.population: f.growth_to_decay
        for f in not_growing_producers(model, C, model.default_parameters(), conditions)
    }


@pytest.mark.parametrize("name", shipped_model_names())
def test_only_adm1_among_the_shipped_models_has_methane_producers(name):
    """adm1's acetoclastic and hydrogenotrophic methanogens are found from its
    stoichiometry and composition; no other shipped model forms methane, so a
    washed-out nitrifier in an activated sludge model is never checked."""
    model = aquakin.load_model(name)
    assert tuple(p.name for p in methane_producers(model)) == PRODUCERS.get(name, ())
    assert has_methane_gas_phase(model) == (name == "adm1")


def test_the_plantwide_examples_have_ac_and_h2m(plantwide_core):
    """The plant-wide core model's methanogens are found the same way, from a
    model that names its methane SCH4 and keeps its gas in the unit, not the state."""
    assert tuple(p.name for p in methane_producers(plantwide_core)) == ("AC", "H2M")
    assert not has_methane_gas_phase(plantwide_core)


def test_the_published_bsm2_digester_is_growing(adm1, conditions):
    """At BSM2's published steady state both producers grow (pH 7.26)."""
    C = _reference_state(adm1)
    assert state_pH(adm1, C, adm1.default_parameters(), conditions) == pytest.approx(7.26, abs=0.01)
    assert _found(adm1, C, conditions) == {}


def test_an_inhibited_producer_is_named_alone(adm1, conditions):
    """More strong anion lowers the pH to 4.9: the acetate consumers stop
    growing (far below the floor) while the hydrogen consumers still grow, so
    only ac is named. At pH 5.8 neither is."""
    acid = _reference_state(adm1, S_an=0.09)
    assert state_pH(adm1, acid, adm1.default_parameters(), conditions) == pytest.approx(4.89, abs=0.01)
    found = _found(adm1, acid, conditions)
    assert list(found) == ["ac"]
    assert found["ac"] < 1e-2 * GROWTH_TO_DECAY_FLOOR
    assert _found(adm1, _reference_state(adm1, S_an=0.07), conditions) == {}


def test_a_starved_producer_is_growing_and_a_washed_out_one_is_not(adm1, conditions):
    """With acetate and hydrogen at a healthy second stage's levels the
    producers still count as growing; with no X_ac at all, ac has washed out
    (no ratio is formed from vanishing rates)."""
    starved = _reference_state(adm1, S_ac=0.0038, S_h2=1.44e-8)
    assert _found(adm1, starved, conditions) == {}
    assert _found(adm1, _reference_state(adm1, X_ac=0.0), conditions) == {"ac": None}


def _adm1_digester(adm1):
    plant = Plant("digester", time_unit="d")
    plant.add_unit(ADM1DigesterUnit(name="dig", model=adm1, volume=V_LIQ, conditions={"T": T_OP}))
    plant.add_influent("feed", InfluentSeries.constant(adm1, Q=Q_FEED, **INFLUENT), to="dig")
    return plant


def _check(plant, state, params=None):
    params = plant.default_parameters() if params is None else params
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check_returned_state(plant, state, params, 0.0, stacklevel=1)
    return [str(w.message) for w in caught if issubclass(w.category, MethanogensNotGrowingWarning)]


def test_a_plant_digester_without_producers_warns_with_its_ph(adm1):
    """The plant's returned-state check names the digester, its pH and each
    producer that has washed out, and says what to check; the published state
    is quiet."""
    plant = _adm1_digester(adm1)
    healthy = plant.initial_state(overrides={"dig": jnp.asarray(_reference_state(adm1))})
    assert _check(plant, healthy) == []
    empty = plant.initial_state(overrides={"dig": jnp.asarray(_reference_state(adm1, X_ac=0.0, X_h2=0.0))})
    (message,) = _check(plant, empty)
    assert "in unit 'dig' (pH 7.26), ac has washed out" in message
    assert "h2 has washed out" in message
    assert "N_I" in message and "starting state" in message
    assert "acetate alone, gives hydrogen users little to live on" in message


def test_only_digesters_are_checked(asm1, plantwide_core):
    """An activated sludge tank with its nitrifiers washed out, and a
    plant-wide model's aerobic tank without methanogens, are not digesters and
    stay quiet; the same plant-wide model in a headspace digester is one."""
    assert not is_digester(CSTRUnit(name="t", model=asm1, volume=1.0, input_port_names=["inlet"], conditions={"T": 293.15}))
    tank = CSTRUnit(
        name="t", model=plantwide_core, volume=1.0, input_port_names=["inlet"], conditions={"T": 293.15, "pH": 7.0}
    )
    assert not is_digester(tank)
    assert is_digester(HeadspaceDigesterUnit(name="d", model=plantwide_core, volume=1.0, gas_volume=0.1,
                                             conditions={"T": 308.15, "pH": 7.1}))  # fmt: skip
    plant = Plant("aerobic", time_unit="d")
    plant.add_unit(CSTRUnit(name="aer", model=asm1, volume=1000.0, input_port_names=["inlet"], conditions={"T": 293.15}))
    feed = np.asarray(asm1.default_concentrations())
    plant.add_influent("feed", InfluentSeries.constant(asm1, Q=100.0, **dict(zip(asm1.species, feed, strict=True))), to="aer")
    washed = feed.copy()
    washed[asm1.species_index["XB_A"]] = 0.0
    assert _check(plant, plant.initial_state(overrides={"aer": jnp.asarray(washed)})) == []
    with pytest.raises(NoDigesterError, match="This plant has no anaerobic digester"):
        digester_unit_name(plant)


def test_the_digester_is_found_as_before(adm1):
    """An ADM1 digester is the plant's digester (``digester_unit_name``, which
    finds the unit whose ADM1 headspace ``digester_gas`` can read), and the
    digester the warning checks (``is_digester``)."""
    plant = _adm1_digester(adm1)
    assert digester_unit_name(plant) == "dig"
    assert is_digester(plant.units["dig"])


def test_tanks_in_series_without_producers_warn_per_cell(adm1):
    """A reactor's steady state is checked per cell: two tanks fed BSM2's
    digester feed and started with no methanogens, which the feed does not
    carry, can only settle with none, and both cells are named."""
    start = _reference_state(adm1, X_ac=0.0, X_h2=0.0)
    feed = np.asarray(_reference_state(adm1, **dict.fromkeys(REFERENCE_SS, 0.0)))
    for name, value in INFLUENT.items():
        feed[adm1.species_index[name]] = value
    reactor = TanksInSeries(adm1, aquakin.SpatialConditions.uniform(T=T_OP), 2, V_LIQ / Q_FEED, inlet=feed)
    with pytest.warns(MethanogensNotGrowingWarning, match=r"in cell 0 \(pH [\d.]+\), ac has washed out") as record:
        reactor.steady_state(guess=start)
    assert "in cell 1" in str(record[0].message)


# --- whole solves ------------------------------------------------------------

#: A primary sludge feed built from its measured totals (#1851): COD 42.6, VFA
#: 2.25, organic N 0.927 and ammonium N 0.244 kg/m3, 36 % of the COD inert.
#: The inerts take the nitrogen at N_I = g N / g COD, the protein the rest.
SLUDGE = dict(COD=42.6, VFA=2.25, ORG_N=0.927, TAN=0.244)


def _sludge_digester(adm1, n_i):
    cod, vfa = SLUDGE["COD"], SLUDGE["VFA"]
    inert = 0.36 * cod
    protein = max(0.0, (SLUDGE["ORG_N"] - n_i * inert) / 0.098)
    rest = cod - vfa - inert - protein
    plant = Plant("sludge", time_unit="d")
    plant.add_unit(ADM1DigesterUnit(name="dig", model=adm1, volume=2000.0))
    plant.add_influent(
        "sludge",
        InfluentSeries.constant(
            adm1, Q=100.0, S_ac=vfa, S_IN=SLUDGE["TAN"] / 14, S_IC=0.0129, S_cat=0.0107,
            X_I=inert, X_pr=protein, X_li=0.55 * rest, X_ch=0.45 * rest,
        ),
        to="dig",
    )
    return plant


@pytest.mark.slow
def test_a_healthy_digester_fed_acetate_alone_warns_of_its_hydrogen_users_only(adm1):
    """The false alarm the message describes: at 20 d on acetate, less than
    5 % of it is left, and only the hydrogen users are named.
    With 1 % of the COD as sugar they are above the size floor and nothing warns."""

    def digester(acetate, sugar):
        plant = Plant("acetate", time_unit="d")
        plant.add_unit(ADM1DigesterUnit(name="dig", model=adm1, volume=2000.0))
        feed = InfluentSeries.constant(
            adm1, Q=100.0, S_ac=acetate, S_su=sugar, S_IN=0.02, S_IC=0.02, S_cat=0.1
        )
        plant.add_influent("feed", feed, to="dig")
        return plant

    with pytest.warns(MethanogensNotGrowingWarning, match=r"\), h2 has washed out") as record:
        steady = digester(20.0, 0.0).steady_state()
    assert steady.converged
    message = str(record[0].message)
    assert "ac has washed out" not in message and "ac is not growing" not in message
    left = np.asarray(steady.state)[adm1.species_index["S_ac"]]
    assert left < 0.05 * 20.0
    with warnings.catch_warnings():
        warnings.simplefilter("error", MethanogensNotGrowingWarning)
        assert digester(19.8, 0.2).steady_state().converged


@pytest.mark.slow
@pytest.mark.parametrize("solver", ["steady_state", "run_to_steady_state"])
def test_the_failed_sludge_digester_warns_and_the_healthy_one_does_not(adm1, solver):
    """#1851's case: inerts carrying 0.06 g N/g COD leave the feed almost no
    protein, and the digester settles at pH 4.1 with both producers washed out,
    reported as converged. Both steady solvers now warn. With 0.028 the same
    feed digests at pH 7 and nothing warns."""
    with pytest.warns(MethanogensNotGrowingWarning, match=r"unit 'dig' \(pH 4\.\d\d\), ac has washed out"):
        failed = getattr(_sludge_digester(adm1, 0.06), solver)()
    assert failed.converged
    with warnings.catch_warnings():
        warnings.simplefilter("error", MethanogensNotGrowingWarning)
        assert getattr(_sludge_digester(adm1, 0.028), solver)().converged


@pytest.mark.slow
def test_a_healthy_second_stage_is_quiet(adm1):
    """BSM2's digester feeding a second stage of half its volume: the second
    stage's producers form at about a fifth of their decay (#1851), above the
    floor, and nothing warns."""
    plant = Plant("two_stages", time_unit="d")
    plant.add_unit(ADM1DigesterUnit(name="d1", model=adm1, volume=V_LIQ, conditions={"T": T_OP}))
    plant.add_unit(ADM1DigesterUnit(name="d2", model=adm1, volume=V_LIQ / 2, conditions={"T": T_OP}))
    plant.add_influent("feed", InfluentSeries.constant(adm1, Q=Q_FEED, **INFLUENT), to="d1")
    plant.connect("d1", "d2")
    start = jnp.asarray(_reference_state(adm1))
    y0 = plant.initial_state(overrides={"d1": start, "d2": start})
    with warnings.catch_warnings():
        warnings.simplefilter("error", MethanogensNotGrowingWarning)
        assert plant.steady_state(y0=y0).converged


def test_the_ph_named_is_the_one_the_rates_see(adm1, asm1, plantwide_core, conditions):
    """adm1 derives its pH from the state; the plant-wide core model reads it
    as a condition; asm1 has neither, so none is named."""
    assert state_pH(adm1, _reference_state(adm1), adm1.default_parameters(), conditions) == pytest.approx(7.26, abs=0.01)
    core_conditions = aquakin.SpatialConditions.uniform(T=308.15, pH=7.1).fields
    C = np.asarray(plantwide_core.default_concentrations())
    assert state_pH(plantwide_core, C, plantwide_core.default_parameters(), core_conditions) == 7.1
    asm1_C = np.asarray(asm1.default_concentrations())
    assert state_pH(asm1, asm1_C, asm1.default_parameters(), {"T": jnp.asarray([293.15])}) is None
    assert not_growing_producers(asm1, asm1_C, asm1.default_parameters(), {"T": jnp.asarray([293.15])}) == []


def test_an_inhibited_digester_warns_with_its_ratio(adm1):
    """In the plant, the acetate consumers at pH 4.9 are named as not growing,
    with how fast they form against their decay."""
    plant = _adm1_digester(adm1)
    acid = plant.initial_state(overrides={"dig": jnp.asarray(_reference_state(adm1, S_an=0.09))})
    (message,) = _check(plant, acid)
    assert "in unit 'dig' (pH 4.89), ac is not growing (it forms at 0.00011 of its decay)" in message
    assert "h2" not in message


def test_a_traced_state_is_not_checked(adm1, conditions):
    """Under ``jit`` the state has no value to read: nothing is checked."""
    C = jnp.asarray(_reference_state(adm1, X_ac=0.0))
    p = adm1.default_parameters()

    def traced(c):
        warn_not_growing_producers("traced state", [("", adm1, c, p, conditions, 0)])
        return c

    with warnings.catch_warnings():
        warnings.simplefilter("error", MethanogensNotGrowingWarning)
        jax.jit(traced)(C)
    with pytest.warns(MethanogensNotGrowingWarning, match="ac has washed out"):
        traced(C)


def test_a_plant_with_sensors_has_no_digester_and_does_not_crash():
    """A sensor has no model. Looking for the digester used to read
    ``unit.model.species_index`` on it and raise ``AttributeError``; now a
    plant without a digester says so (BSM1 with the benchmark's sensors)."""
    from aquakin.plant.bsm.bsm1 import build_bsm1_closed_loop

    plant = build_bsm1_closed_loop(sensors="benchmark")
    assert not any(is_digester(plant.units[name]) for name in plant.list_units())
    with pytest.raises(NoDigesterError, match="This plant has no anaerobic digester"):
        digester_unit_name(plant)


def test_a_digester_point_read_alone_is_the_one_the_plant_assembly_gives(adm1):
    """A digester held at its static temperature is checked from its own state
    and parameters, without assembling the plant's streams (seconds on BSM2):
    the point is the one the assembly hands its rates, to the bit."""
    from aquakin.plant.balance import reaction_point_term, unit_terms_at
    from aquakin.plant.state_checks import _reaction_points

    plant = _adm1_digester(adm1)
    state = plant.initial_state(overrides={"dig": jnp.asarray(_reference_state(adm1))})
    params = plant.default_parameters()
    alone = _reaction_points(plant, state, params, 0.0, ["dig"])["dig"]
    assembled = unit_terms_at(plant, 0.0, state, params, ["dig"], reaction_point_term)["dig"]
    for a, b in zip(alone[:2], assembled[:2], strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert alone[2].keys() == assembled[2].keys()
    for key in alone[2]:
        np.testing.assert_array_equal(np.asarray(alone[2][key]), np.asarray(assembled[2][key]))


def test_a_plain_tank_running_adm1_is_checked_through_the_assembly(adm1):
    """A CSTR running adm1 carries methane in a gas phase, so it is a digester;
    its kinetics follow its inlets, so its point comes from the plant's
    assembly, and with no acetate consumers it warns."""
    plant = Plant("tank", time_unit="d")
    plant.add_unit(FeedTemperatureDigester(name="tank", model=adm1, volume=V_LIQ, input_port_names=["inlet"],
                                           conditions={"T": T_OP}))
    plant.add_influent("feed", InfluentSeries.constant(adm1, Q=Q_FEED, **INFLUENT), to="tank.inlet")
    assert _check(plant, plant.initial_state(overrides={"tank": jnp.asarray(_reference_state(adm1))})) == []
    empty = plant.initial_state(overrides={"tank": jnp.asarray(_reference_state(adm1, X_ac=0.0))})
    (message,) = _check(plant, empty)
    assert "in unit 'tank' (pH 7.26), ac has washed out" in message


def _counting_rates(monkeypatch, model):
    """Record every call of ``model.rates`` from now on: ``True`` for a call on
    a concrete state (run eagerly), ``False`` for one being traced."""
    calls = []
    rates = model.rates

    def counted(C, *args):
        calls.append(not is_traced(C))
        return rates(C, *args)

    monkeypatch.setattr(model, "rates", counted)
    return calls


def test_a_repeated_steady_state_checks_its_digester_without_running_the_rates(adm1, monkeypatch):
    """The check runs one compiled program per model (#1961): a second steady
    state of the same digester plant neither evaluates the rates eagerly nor
    traces them again, where the eager check took 40 times the solve. The
    first steady state is still checked (its rates are traced, not run)."""
    plant = _adm1_digester(adm1)
    calls = _counting_rates(monkeypatch, adm1)
    y0 = plant.steady_state().state
    assert calls and not any(calls)
    calls.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error", MethanogensNotGrowingWarning)
        plant.steady_state(y0=y0)
    assert calls == []


def test_an_edited_digester_is_checked_as_edited(adm1, monkeypatch):
    """The compiled check takes the state, parameters and conditions as
    arguments: after the first check compiled it, a digester edited to no
    acetate consumers, to an acid state, or to a slow acetate uptake in its
    parameters is named as each, with no new trace."""
    plant = _adm1_digester(adm1)
    healthy = plant.initial_state(overrides={"dig": jnp.asarray(_reference_state(adm1))})
    assert _check(plant, healthy) == []
    calls = _counting_rates(monkeypatch, adm1)
    empty = plant.initial_state(overrides={"dig": jnp.asarray(_reference_state(adm1, X_ac=0.0))})
    (message,) = _check(plant, empty)
    assert "in unit 'dig' (pH 7.26), ac has washed out" in message
    acid = plant.initial_state(overrides={"dig": jnp.asarray(_reference_state(adm1, S_an=0.09))})
    (message,) = _check(plant, acid)
    assert "in unit 'dig' (pH 4.89), ac is not growing (it forms at 0.00011 of its decay)" in message
    i = plant.parameter_index("adm1.k_m_ac")
    slow = plant.default_parameters().at[i].multiply(1e-3)
    (message,) = _check(plant, healthy, slow)
    assert "in unit 'dig' (pH 7.26), ac is not growing" in message
    assert "h2" not in message
    assert calls == []


def test_a_collected_model_leaves_no_compiled_check_behind(adm1, conditions):
    """The compiled check is kept per model object, and dropped with it: the
    cache does not keep a model alive, so a model built and thrown away (a
    study rebuilding its plant) does not accumulate, and a later model at the
    same address finds no stale check."""
    from aquakin.core import methanogens

    other = copy.copy(adm1)
    found = {f.population for f in not_growing_producers(other, _reference_state(other, X_ac=0.0),
                                                          other.default_parameters(), conditions)}  # fmt: skip
    assert found == {"ac"}
    key = id(other)
    assert key in methanogens._PER_MODEL
    del other
    gc.collect()
    assert key not in methanogens._PER_MODEL


def test_a_place_without_methane_producers_is_passed_over(adm1, simple_model, conditions):
    """A model that declares no populations (the first-order decay fixture)
    has no methane producers and nothing to check: listed beside a digester
    whose acetate consumers washed out, it is not named, and alone it is
    quiet."""
    decay = ("cell 0", simple_model, np.asarray(simple_model.default_concentrations()),
             simple_model.default_parameters(), simple_model.default_conditions().fields, 0)  # fmt: skip
    empty = ("unit 'dig'", adm1, _reference_state(adm1, X_ac=0.0), adm1.default_parameters(), conditions, 0)
    with pytest.warns(MethanogensNotGrowingWarning) as record:
        warn_not_growing_producers("plant steady state", [decay, empty])
    (message,) = [str(w.message) for w in record]
    assert "in unit 'dig' (pH 7.26), ac has washed out" in message
    assert "cell 0" not in message
    with warnings.catch_warnings():
        warnings.simplefilter("error", MethanogensNotGrowingWarning)
        warn_not_growing_producers("plant steady state", [decay])
