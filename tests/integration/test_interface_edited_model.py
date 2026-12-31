"""An interface reads its nitrogen contents from the models the plant runs (#2103).

The docs' way to change a model in a plant is to assign a changed copy to its
units; the interface was built with the model as it was before.
"""

import dataclasses
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import yaml

import aquakin
from aquakin.plant import CSTRUnit, Plant, RatioSplitter, translators
from aquakin.plant.balance import _content_by_model
from aquakin.plant.control import ExpressionController, PIController
from aquakin.plant.design import sludge_metrics
from aquakin.plant.digester import ADM1DigesterUnit
from aquakin.plant.dosing import DosingUnit, Reagent
from aquakin.plant.errors import WiringError
from aquakin.plant.interfaces import ADM1toASM1, ASM1toADM1
from aquakin.plant.sensor import Sensor
from aquakin.plant.state_checks import check_solve_start
from aquakin.plant.wiring import translator_mismatch
from aquakin.schema.loader import load_model_from_file, shipped_model_data
from aquakin.utils.composition import canonical_content

SLUDGE = {"SI": 30.0, "SS": 50.0, "XI": 1500.0, "XS": 300.0, "XP": 900.0, "XB_H": 2000.0,
          "XB_A": 200.0, "SNH": 30.0, "SND": 5.0, "XND": 20.0, "SALK": 7.0}  # fmt: skip
#: g N/g COD of ASM1's biomass, as shipped and in the edited copies.
SHIPPED, EDITED = 0.086, 0.06


def _copy(tmp_path, base, name=None, *, values=None, units=None, reverse=False, drop=()):
    """``base`` as another file would give it: renamed, with parameters given
    other values or units, listed in the reverse order, or left out."""
    data = shipped_model_data(base)
    parameters = dict(data["parameters"])
    for key, unit in (units or {}).items():
        kept = {k: v for k, v in parameters[key].items() if k not in ("bounds", "prior", "transform")}
        parameters[key] = {**kept, "units": unit}  # those are in the old unit
    for key, value in (values or {}).items():
        parameters[key] = {**parameters[key], "value": value}
    for key in drop:
        del parameters[key]
    if reverse:
        parameters = dict(reversed(parameters.items()))
    data = {**data, "parameters": parameters, "model": {**data["model"], "name": name or base}}
    path = tmp_path / f"{name or base}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return load_model_from_file(path)


def _line(asm1, adm1):
    """A sludge tank feeding a digester, whose digestate enters a second tank."""
    plant = Plant("line", time_unit="d")
    plant.add_unit(CSTRUnit("sludge", asm1, 10.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(
        ADM1DigesterUnit(
            name="digester", model=adm1, volume=3400.0, conditions={"T": 308.15},
            input_port_names=["feed"],
        )
    )  # fmt: skip
    plant.add_unit(CSTRUnit("back", asm1, 10.0, ["in"], conditions={"T": 293.15}))
    plant.add_influent("feed", asm1.influent(SLUDGE, Q=170.0, T=293.15), to="sludge.in")
    plant.connect("sludge", "digester.feed", translator=ASM1toADM1(asm1, adm1))
    plant.connect("digester", "back.in", translator=ADM1toASM1(adm1, asm1))
    return plant


def _received(plant, params=None):
    """What the digester and the second tank are fed, ``(n_species,)`` each,
    with the sludge tank holding :data:`SLUDGE`."""
    plant.check()
    tank = plant.units["sludge"].model.concentrations(SLUDGE, base="zero")
    y0 = plant.initial_state(overrides={"sludge": tank})
    params = plant.default_parameters() if params is None else params
    inputs, _, _ = plant._unit_inputs_and_signals(0.0, plant._split_state(y0), params)
    return inputs["digester"]["feed"].C, inputs["back"]["in"].C


def _assign(plant, asm1=None, adm1=None):
    for name in ("sludge", "back"):
        plant.units[name].model = asm1 or plant.units[name].model
    plant.units["digester"].model = adm1 or plant.units["digester"].model
    return plant


CASES = {
    "edited copy": {"values": {"i_XB": EDITED}},
    "renamed": {"name": "mine", "values": {"i_XB": EDITED}},
    "in another order": {"values": {"i_XB": EDITED}, "reverse": True},
    "in another unit": {"values": {"i_XB": 1000.0 * EDITED}, "units": {"i_XB": "g_N/kg_COD"}},
}


@pytest.mark.parametrize("case", CASES)
def test_a_copy_assigned_to_the_units_is_what_the_interface_reads(tmp_path, asm1, adm1, case):
    """As the plant built with the copy from the start."""
    copy = _copy(tmp_path, "asm1", **CASES[case])
    got = _received(_assign(_line(asm1, adm1), asm1=copy))
    want = _received(_line(copy, adm1))
    # As numpy arrays: ``pytest.approx`` reads ``.flat``, which JAX arrays refuse.
    for a, b in zip(got, map(np.asarray, want), strict=True):
        assert a == pytest.approx(b, rel=1e-12)
    protein = adm1.species_index["X_pr"]
    assert got[0][protein] < 0.9 * _received(_line(asm1, adm1))[0][protein]  # the case bites


def test_the_digester_s_copy_is_read_too(tmp_path, asm1, adm1):
    copy = _copy(tmp_path, "adm1", "digester_model", values={"N_aa": 0.008}, reverse=True)
    got = _received(_assign(_line(asm1, adm1), adm1=copy))
    want = _received(_line(asm1, copy))
    for a, b in zip(got, map(np.asarray, want), strict=True):
        assert a == pytest.approx(b, rel=1e-12)


def test_a_content_the_copy_does_not_have_keeps_the_interface_s_own(asm1, adm1):
    """``i_XP`` left out of the units' model (and so of the reactions that read
    it): the other contents are the copy's, that one the model's the interface
    was built with."""
    copy = _without(asm1, "i_XP")
    own = asm1.default_parameters()
    run = copy.default_parameters().at[copy.param_index["i_XB"]].set(EDITED)
    want = own.at[asm1.param_index["i_XB"]].set(EDITED)
    np.testing.assert_array_equal(translators.parameters_as(asm1, copy, run), want)
    # So does one the copy gives in a unit that measures something else.
    molar = dataclasses.replace(asm1, parameter_units={**asm1.parameter_units, "i_XP": "mol/m3"})
    run = molar.default_parameters().at[molar.param_index["i_XP"]].set(5.0)
    np.testing.assert_array_equal(translators.parameters_as(asm1, molar, run), own)


@pytest.mark.parametrize("case", ["edited copy", "renamed", "in another order"])
def test_the_balance_counts_the_feed_with_the_copy_s_contents(tmp_path, asm1, case):
    """A tank whose model is replaced by the copy: the feed's nitrogen by hand
    (biomass at the copy's content, inerts at 0.06), and a balance that closes."""
    copy = _copy(tmp_path, "asm1", **CASES[case])
    plant = Plant("tank", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, 100.0, ["in"], conditions={"T": 293.15}))
    plant.add_influent("feed", asm1.influent(SLUDGE, Q=170.0, T=293.15), to="tank.in")
    plant.units["tank"].model = copy
    solution = plant.solve(t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, 5), balance=True)
    nitrogen = plant.mass_balance(solution)["N"]
    by_hand = 2200.0 * EDITED + 2400.0 * 0.06 + 30.0 + 5.0 + 20.0
    assert nitrogen.inflow == pytest.approx(170.0 * by_hand, rel=1e-9)
    assert abs(nitrogen.relative_imbalance) < 1e-8


def _piped(tmp_path, asm1, adm1, whose, case, name=None):
    """Sludge piped straight into the digester, beside a tank on the feed's
    model name; the feed's model or the tank's is the shipped one listed in
    another order or with a content in another unit."""
    changes = {
        "in another order": {"reverse": True},
        "in another unit": {"values": {"i_XB": 1000.0 * SHIPPED}, "units": {"i_XB": "g_N/kg_COD"}},
    }  # fmt: skip
    copy = _copy(tmp_path, "asm1", name, **changes[case])
    fed, run = (copy, asm1) if whose == "feed" else (asm1, copy)
    plant = Plant("piped", time_unit="d")
    plant.add_unit(CSTRUnit("tank", run, 100.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(
        ADM1DigesterUnit(
            name="digester", model=adm1, volume=3400.0, conditions={"T": 308.15},
            input_port_names=["feed"],
        )
    )  # fmt: skip
    plant.add_influent("water", run.influent(SLUDGE, Q=170.0, T=293.15), to="tank.in")
    sludge = fed.influent(SLUDGE, Q=170.0, T=293.15)
    plant.add_influent("sludge", sludge, to="digester.feed", translator=ASM1toADM1(fed, adm1))
    return plant


def test_a_feed_s_model_with_a_name_of_its_own_keeps_its_own_contents(tmp_path, asm1, adm1):
    """No unit runs a model of that name, so the run holds no parameters for it."""
    plant = _piped(tmp_path, asm1, adm1, "feed", "in another order", name="mine")
    plant.check()
    params = plant.parameter_values({"asm1.i_XB": EDITED})  # the tank's, not the feed's
    y0 = plant._split_state(plant.initial_state())
    inputs, _, _ = plant._unit_inputs_and_signals(0.0, y0, params)
    by_hand = 2200.0 * SHIPPED + 2400.0 * 0.06 + 30.0 + 5.0 + 20.0
    nitrogen = canonical_content(adm1, "N", electron_acceptor_cod=False)
    assert float(inputs["digester"]["feed"].C @ nitrogen) == pytest.approx(by_hand, rel=1e-6)


@pytest.mark.parametrize("content", [None, EDITED])
@pytest.mark.parametrize("case", ["in another order", "in another unit"])
@pytest.mark.parametrize("whose", ["feed", "units"])
def test_a_feed_s_model_is_read_through_the_units_model_of_its_name(
    tmp_path, asm1, adm1, whose, case, content
):
    """The run's parameters are laid out by the units' model, so a feed's model
    of that name reads them by name and unit, not by its own positions: the
    digester gets the nitrogen counted by hand, and the balance counts as much."""
    plant = _piped(tmp_path, asm1, adm1, whose, case)
    plant.check()
    params = plant.default_parameters()
    biomass = SHIPPED if content is None else content
    if content is not None:
        i = plant.parameter_index("asm1.i_XB")
        scale = 1000.0 if plant.units["tank"].model.parameter_units["i_XB"] == "g_N/kg_COD" else 1.0
        params = params.at[i].set(scale * content)
    inputs, _, _ = plant._unit_inputs_and_signals(0.0, plant._split_state(plant.initial_state()), params)
    by_hand = 2200.0 * biomass + 2400.0 * 0.06 + 30.0 + 5.0 + 20.0
    nitrogen = canonical_content(adm1, "N", electron_acceptor_cod=False)
    assert float(inputs["digester"]["feed"].C @ nitrogen) == pytest.approx(by_hand, rel=1e-6)
    weights = _content_by_model(plant, ("N",), params)["influent", "sludge"]["N"]
    fed = plant.influents["sludge"].model.concentrations(SLUDGE, base="zero")
    assert float(fed @ weights) == pytest.approx(by_hand, rel=1e-12)


@pytest.mark.parametrize("integrated", [True, False])
def test_a_feed_with_the_units_model_s_name_and_other_units_balances(asm1, asm1_kg, integrated):
    """The two models were told apart by name, so one's contents weighed the
    other's stream, 1000 times off, and the balance said it did not close."""
    feed_model = dataclasses.replace(asm1_kg, name=asm1.name)
    solids = {"SI", "SS", "XI", "XS", "XB_H", "XB_A", "XP"}
    in_kg = {s: v / 1000.0 if s in solids else v for s, v in SLUDGE.items()}
    plant = Plant("tank", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, 100.0, ["in"], conditions={"T": 293.15}))
    plant.add_influent("feed", feed_model.influent(in_kg, Q=170.0, T=293.15), to="tank.in")
    solution = plant.solve(
        t_span=(0.0, 1.0), t_eval=jnp.linspace(0.0, 1.0, 101), balance=integrated
    )
    balance = plant.mass_balance(solution)
    cod = sum(SLUDGE[s] for s in solids)
    nitrogen = 2200.0 * SHIPPED + 2400.0 * 0.06 + 30.0 + 5.0 + 20.0
    assert balance["COD"].inflow == pytest.approx(170.0 * cod, rel=1e-9)
    assert balance["N"].inflow == pytest.approx(170.0 * nitrogen, rel=1e-9)
    for component in ("COD", "N"):
        assert abs(balance[component].relative_imbalance) < (1e-8 if integrated else 1e-2)


def test_a_feed_that_crosses_a_translator_keeps_its_own_model(asm1, asm1_kg):
    """A feed in g into a tank in kg is weighed in g: only one that enters a
    unit as it is takes the unit's model."""
    plant = Plant("tank", time_unit="d")
    plant.add_unit(CSTRUnit("first", asm1, 100.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(CSTRUnit("tank", asm1_kg, 100.0, ["in"], conditions={"T": 293.15}))
    plant.add_influent("grams", asm1.influent(SLUDGE, Q=170.0, T=293.15), to="first.in")
    plant.add_influent("scaled", asm1.influent(SLUDGE, Q=170.0, T=293.15), to="tank.in")
    assert translators.feed_model(plant, "grams") is asm1 and translators.feed_model(plant, "scaled") is asm1
    plant.units["first"].model = dataclasses.replace(asm1, name="copy")
    assert translators.feed_model(plant, "grams") is plant.units["first"].model
    assert translators.feed_model(plant, "scaled") is asm1


def test_the_gradient_reaches_the_copy_s_nitrogen_content(tmp_path, asm1, adm1):
    """d(feed)/d(i_XB) through a renamed, reordered copy, against a difference."""
    copy = _copy(tmp_path, "asm1", "mine", values={"i_XB": EDITED}, reverse=True)
    plant = _assign(_line(asm1, adm1), asm1=copy)
    plant.check()
    params = plant.default_parameters()
    i = plant.parameter_index("mine.i_XB")
    protein = adm1.species_index["X_pr"]

    def fed(value):
        return _received(plant, params.at[i].set(value))[0][protein]

    step = 1e-4
    difference = (fed(EDITED + step) - fed(EDITED - step)) / (2.0 * step)
    assert float(jax.grad(fed)(EDITED)) == pytest.approx(float(difference), rel=1e-6)
    assert float(difference) > 1.0


# ----- a copy the plant's connections cannot read ----------------------------


def _molar(model):
    return dataclasses.replace(model, parameter_units={**model.parameter_units, "i_XB": "mol/m3"})


def _without(model, parameter):
    kept = [p for p in model.parameters if p != parameter]
    values = jnp.asarray([model.default_parameters()[model.param_index[p]] for p in kept])
    index = {p: i for i, p in enumerate(kept)}
    return dataclasses.replace(
        model, name="without", parameters=kept, param_index=index, _default_parameters=values
    )


def test_a_copy_in_other_units_is_refused_before_a_solve(asm1, adm1, asm1_kg):
    """The interface would read kg as g. ``connect`` refuses the same models."""
    plant = _assign(_line(asm1, adm1), asm1=asm1_kg)
    report = plant.check()
    assert not report.ok and len(report.wiring_errors) == 3  # the feed, and each interface
    assert "influent 'feed' -> sludge.in" in report.wiring_errors[0]
    for solve in (
        lambda: plant.solve(t_span=(0.0, 0.1), t_eval=jnp.array([0.1])),
        lambda: plant.steady_state(),
    ):
        with pytest.raises(WiringError, match=r"'SI' leaves in 'g_COD/m³' and is read in 'kgCOD/m3'"):
            solve()


@pytest.mark.parametrize(
    ("change", "message"),
    [(lambda m: _without(m, "i_XB"), "has no parameter 'i_XB'"), (_molar, "'i_XB' in 'mol/m3'")],
)
def test_a_copy_without_a_content_the_interface_reads_is_refused(asm1, adm1, change, message):
    plant = _assign(_line(asm1, adm1), asm1=change(asm1))
    problems = plant.check().wiring_errors
    assert len(problems) == 2 and all(message in p for p in problems)
    with pytest.raises(WiringError, match=message):
        plant.solve(t_span=(0.0, 0.1), t_eval=jnp.array([0.1]))


def test_units_changed_at_both_ends_of_a_plain_connection_are_accepted(asm1, asm1_kg):
    """A stream passed on as it is needs only that its two ends agree."""
    plant = Plant("two", time_unit="d")
    plant.add_unit(CSTRUnit("first", asm1, 100.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(CSTRUnit("second", asm1, 100.0, ["in"], conditions={"T": 293.15}))
    plant.add_influent("feed", asm1.influent(SLUDGE, Q=170.0, T=293.15), to="first.in")
    plant.connect("first", "second")
    plant.units["first"].model = plant.units["second"].model = asm1_kg
    (problem,) = plant.check().wiring_errors  # only the feed, still in grams
    assert "influent 'feed'" in problem and "made again from it" in problem
    plant.influents["feed"] = asm1_kg.influent(SLUDGE, Q=170.0, T=293.15)
    assert plant.check().wiring_errors == []  # as the message advises


def test_a_copy_with_another_species_is_refused(asm1):
    plant = Plant("tank", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, 100.0, ["in"], conditions={"T": 293.15}))
    plant.add_influent("feed", asm1.influent(SLUDGE, Q=170.0, T=293.15), to="tank.in")
    plant.units["tank"].model = aquakin.load_model("asm3")
    (problem,) = plant.check().wiring_errors
    assert "run 'asm1' and 'asm3', which list different species" in problem


@pytest.mark.parametrize(
    ("end", "message"),
    [
        ("species", r"translator's source model is 'adm1', but the source .* uses model 'asm1'"),
        ("units", r"for a source model declaring 'SI' in 'kgCOD/m3', but .* declares it in 'g_COD"),
    ],
)
def test_connect_refuses_a_translator_built_for_other_models(asm1, asm1_kg, adm1, end, message):
    """The same check, by the same function, when the connection is made."""
    built = ADM1toASM1(adm1, asm1) if end == "species" else ASM1toADM1(asm1_kg, adm1)
    plant = Plant("line", time_unit="d")
    plant.add_unit(CSTRUnit("sludge", asm1, 10.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(
        ADM1DigesterUnit(name="next", model=adm1, volume=10.0, conditions={"T": 308.15})
    )
    with pytest.raises(WiringError, match=message):
        plant.connect("sludge", "next", translator=built)


def test_a_tap_with_no_model_needs_no_match(asm1, adm1):
    """A connection into a unit without a model has nothing to disagree with."""
    assert translator_mismatch(ASM1toADM1(asm1, adm1), asm1, None) is None
    assert translator_mismatch(object(), asm1, adm1) is None


def _species_reversed(tmp_path):
    """The shipped ASM1 with its species listed the other way round."""
    data = shipped_model_data("asm1")
    path = tmp_path / "asm1.yaml"
    data = {**data, "species": list(reversed(data["species"]))}
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return load_model_from_file(path)


T_EVAL = jnp.array([0.05, 0.1])
READS = {
    "check that raises": lambda p, y0: p.check(raise_on_error=True),
    "one derivative": lambda p, y0: p.derivative(y0),
    "one set of streams": lambda p, y0: p.outputs_at(0.0, y0),
    "streams of a compiled plant": lambda p, y0: p.compile().outputs_at(0.0, y0),
    "one set of signals": lambda p, y0: p.signals_at(0.0, y0),
}
SOLVES = {
    "solve": lambda p, y0: p.solve(t_span=(0.0, 0.1), t_eval=T_EVAL),
    "steady state": lambda p, y0: p.steady_state(),
    "compiled": lambda p, y0: p.compile().solve(t_span=(0.0, 0.1), t_eval=T_EVAL),
    "under jit": lambda p, y0: jax.jit(
        lambda k: p.solve(t_span=(0.0, 0.1), t_eval=T_EVAL, y0=y0, params=k).state
    )(p.default_parameters()),
    "sensitivity": lambda p, y0: p.solve_sensitivity(
        p.default_parameters(), ["asm1.muH"], t_span=(0.0, 0.1), t_eval=T_EVAL
    ),
    "calibration": lambda p, y0: p.calibrate(
        jnp.ones((2, 1)), T_EVAL, ["asm1.muH"], target="back", observed_channels=["SNH"]
    ),
}


@pytest.mark.parametrize("read", {**SOLVES, **READS})
def test_species_in_another_order_are_refused_wherever_numbers_come_out(tmp_path, asm1, adm1, read):
    """The interface reads species by position: 1904 g N/m3 into the digester
    where 388 is right, although every name, unit and parameter is the same."""
    plant = _assign(_line(asm1, adm1), asm1=_species_reversed(tmp_path))
    problems = plant.check().wiring_errors
    assert len(problems) == 3 and "in another order" in problems[0]
    assert "sludge.out -> digester.feed" in problems[1]
    with pytest.raises(WiringError, match="in another order"):
        {**SOLVES, **READS}[read](plant, plant.initial_state())


def test_a_feed_with_the_units_model_s_name_and_other_units_is_not_refused(asm1, asm1_kg):
    """It crosses a translator built for its own model, in its own units, though
    the run's parameters are those of the units' model of that name."""
    plant = Plant("tank", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, 100.0, ["in"], conditions={"T": 293.15}))
    feed = dataclasses.replace(asm1_kg, name=asm1.name).influent(SLUDGE, Q=170.0, T=293.15)
    plant.add_influent("feed", feed, to="tank.in")
    assert plant.check().wiring_errors == []


def test_a_copy_with_other_parameter_values_is_not_refused(tmp_path, asm1, adm1):
    copy = _copy(tmp_path, "asm1", "mine", values={"i_XB": EDITED, "muH": 5.0}, reverse=True)
    plant = _assign(_line(asm1, adm1), asm1=copy)
    assert plant.check().wiring_errors == []
    assert plant.solve(t_span=(0.0, 0.1), t_eval=T_EVAL).state.shape[0] == 2


class _Reversing(translators.IdentityTranslator):
    """A user's translator that starts from the identity and maps the species."""

    def __init__(self, source, target):
        super().__init__(source)
        self.target_model = target
        self.order = jnp.array([source.species_index[s] for s in target.species])

    def translate(self, C_source, digester_pH=None):
        return C_source[self.order]


def _two_tanks(first, second):
    plant = Plant("two", time_unit="d")
    plant.add_unit(CSTRUnit("first", first, 100.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(CSTRUnit("second", second, 100.0, ["in"], conditions={"T": 293.15}))
    plant.add_influent("feed", first.influent(SLUDGE, Q=170.0, T=293.15), to="first.in")
    return plant


def test_a_translator_built_on_the_identity_is_judged_by_its_own_models(tmp_path, asm1):
    """It does not pass the stream on as it is, so its two ends may differ."""
    other = dataclasses.replace(_species_reversed(tmp_path), name="reversed")
    plant = _two_tanks(asm1, other)
    plant.connect("first", "second", translator=_Reversing(asm1, other))
    plant.check(raise_on_error=True)
    y0 = plant.initial_state(overrides={"first": asm1.concentrations(SLUDGE, base="zero")})
    inputs, _, _ = plant._unit_inputs_and_signals(
        0.0, plant._split_state(y0), plant.default_parameters()
    )
    received = inputs["second"]["in"].C
    assert float(received[other.species_index["SNH"]]) == SLUDGE["SNH"]
    plant.outputs_at(0.0, y0)
    plant.units["second"].model = asm1  # and one that no longer fits is refused
    with pytest.raises(WiringError, match="translator's target model is 'reversed'"):
        plant.outputs_at(0.0, y0)


def test_a_feed_through_a_translator_built_on_the_identity_keeps_its_own_model(asm1):
    copy = dataclasses.replace(asm1, name="copy")
    plant = Plant("tank", time_unit="d")
    plant.add_unit(CSTRUnit("tank", copy, 100.0, ["in"], conditions={"T": 293.15}))
    feed = asm1.influent(SLUDGE, Q=170.0, T=293.15)
    plant.add_influent("feed", feed, to="tank.in", translator=_Reversing(asm1, copy))
    assert translators.feed_model(plant, "feed") is asm1


@pytest.mark.parametrize("side", ["source", "target"])
def test_a_translator_that_declares_one_of_its_models_is_checked_on_that_side(asm1, adm1, side):
    class OneSided:
        def translate(self, C_source, digester_pH=None):
            return C_source

    translator = OneSided()
    setattr(translator, f"{side}_model", adm1)
    with pytest.raises(WiringError, match=f"translator's {side} model is 'adm1'"):
        _two_tanks(asm1, asm1).connect("first", "second", translator=translator)


# ----- an instrument, a controller and a feed's load ---------------------------


def _written_out(tmp_path, parameter, value):
    """``asm1`` with ``parameter`` removed and its value written where it was read."""
    data = shipped_model_data("asm1")

    def written(entry):
        if isinstance(entry, dict):
            return {k: written(v) for k, v in entry.items()}
        if isinstance(entry, list):
            return [written(v) for v in entry]
        if isinstance(entry, str) and parameter in entry:
            return value if entry == parameter else entry.replace(parameter, str(value))
        return entry

    parameters = {k: v for k, v in data["parameters"].items() if k != parameter}
    data = {k: written(v) for k, v in data.items() if k in ("species", "reactions", "conditions")} | {
        k: v for k, v in data.items() if k not in ("species", "reactions", "conditions", "parameters")
    }
    data["parameters"] = parameters
    data["model"] = {**data["model"], "name": "written_out"}
    path = tmp_path / "written_out.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return load_model_from_file(path)


INSTRUMENTS = {
    "sensor": lambda m: Sensor("meter", model=m, measured="TKN", signal_name="tkn", tau=0.01),
    "PI loop": lambda m: PIController(  # its output is the measured TKN
        "meter", m, "TKN", setpoint=0.0, Kp=-1.0, Ti=1.0, Tt=1.0, offset=0.0,
        out_min=-1e9, out_max=1e9, signal_name="tkn",
    ),
    "control law": lambda m: ExpressionController(
        "meter", model=m, signal_name="tkn", law="gain * TKN", constants={"gain": 1.0}
    ),
}  # fmt: skip


def _tank_and_meter(model, meter_model, instrument):
    """A fed tank of ``model`` and an instrument, not connected yet."""
    plant = Plant("metered", time_unit="d")
    plant.add_unit(CSTRUnit("tank", model, 100.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(INSTRUMENTS[instrument](meter_model))
    plant.add_influent("feed", model.influent(SLUDGE, Q=170.0, T=293.15), to="tank.in")
    return plant


def _metered(model, instrument, meter_model=None):
    """A tank of ``model`` with an instrument on its outlet."""
    plant = _tank_and_meter(model, meter_model or model, instrument)
    plant.connect("tank", "meter.measured")
    return plant


def _reading(plant, params=None):
    """The TKN measured in the tank while it holds :data:`SLUDGE`."""
    tank = plant.units["tank"].model.concentrations(SLUDGE, base="zero")
    y0 = plant.initial_state(overrides={"tank": tank})
    if isinstance(plant.units["meter"], Sensor):  # the first lag, still at zero, is driven to it
        return plant.states_by_unit(plant.derivative(y0, params))["meter"][0] * 0.01
    return plant.signals_at(0.0, y0, params)["tkn"]


def _tkn(biomass):
    return 2200.0 * biomass + 2400.0 * 0.06 + 30.0 + 5.0 + 20.0


@pytest.mark.parametrize("case", ["renamed", "in another order", "in another unit"])
@pytest.mark.parametrize("instrument", INSTRUMENTS)
def test_an_instrument_measures_with_the_model_its_tank_runs(tmp_path, asm1, instrument, case):
    """The tank alone is given the copy; the TKN by hand at the copy's content,
    and at the run's value of it. It read 388 where 331 is right."""
    plant = _metered(asm1, instrument)
    assert float(_reading(plant)) == pytest.approx(_tkn(SHIPPED), rel=1e-12)
    copy = _copy(tmp_path, "asm1", **{**CASES[case], "name": "mine"})
    plant.units["tank"].model = copy
    assert float(_reading(plant)) == pytest.approx(_tkn(EDITED), rel=1e-12)
    scale = 1000.0 if case == "in another unit" else 1.0
    params = plant.parameter_values({"mine.i_XB": 0.1 * scale})
    assert float(_reading(plant, params)) == pytest.approx(_tkn(0.1), rel=1e-9)
    assert plant.units["meter"].model is asm1  # the user's unit is left as it is


@pytest.mark.parametrize("instrument", INSTRUMENTS)
def test_an_instrument_measures_with_a_copy_that_dropped_the_parameter(tmp_path, asm1, instrument):
    """The copy has one parameter fewer, so the instrument's own settings (the
    lag, the gains) must still be found after them."""
    plant = _metered(asm1, instrument)
    plant.units["tank"].model = _written_out(tmp_path, "i_XB", EDITED)
    assert float(_reading(plant)) == pytest.approx(_tkn(EDITED), rel=1e-12)
    setting = {"sensor": "tau", "PI loop": "Kp", "control law": "gain"}[instrument]
    own = {"sensor": 0.02, "PI loop": -0.5, "control law": 0.5}[instrument]
    params = plant.parameter_values({f"meter.{setting}": own})
    assert float(_reading(plant, params)) == pytest.approx(_tkn(EDITED) / 2.0, rel=1e-12)


@pytest.mark.parametrize("instrument", INSTRUMENTS)
def test_the_gradient_of_a_reading_reaches_the_copy_s_content(tmp_path, asm1, instrument):
    """d(TKN)/d(i_XB) is the biomass, 2200 g COD/m3."""
    plant = _metered(asm1, instrument)
    plant.units["tank"].model = _copy(tmp_path, "asm1", "mine", values={"i_XB": EDITED}, reverse=True)
    params = plant.default_parameters()
    i = plant.parameter_index("mine.i_XB")
    slope = jax.grad(lambda v: _reading(plant, params.at[i].set(v)))(EDITED)
    assert float(slope) == pytest.approx(2200.0, rel=1e-9)


def test_a_solve_after_the_edit_lags_the_copy_s_reading(tmp_path, asm1):
    """The same plant solved before and after the edit: the sensor settles on
    the TKN of the tank's own state, by the contents the tank then runs."""
    plant = _metered(asm1, "sensor")
    copy = _copy(tmp_path, "asm1", "mine", values={"i_XB": EDITED})
    readings = {}
    for model, biomass in ((asm1, SHIPPED), (copy, EDITED)):
        plant.units["tank"].model = model
        solution = plant.solve(t_span=(0.0, 20.0), t_eval=jnp.array([20.0]))
        held = dict(zip(asm1.species, solution.unit_state("tank")[-1], strict=False))
        by_hand = (
            biomass * (held["XB_H"] + held["XB_A"])
            + 0.06 * (held["XI"] + held["XP"])
            + held["SNH"] + held["SND"] + held["XND"]
        )  # fmt: skip
        readings[biomass] = float(solution.unit_state("meter")[-1, 0])
        assert readings[biomass] == pytest.approx(float(by_hand), rel=1e-4)
    assert readings[EDITED] < 0.95 * readings[SHIPPED]


def test_an_instrument_behind_a_unit_conversion_keeps_its_own_model(tmp_path, asm1, asm1_kg):
    """It was given a model of its own when it was connected, as a feed that
    crosses a translator was."""
    plant = _metered(asm1, "control law", asm1_kg)
    plant.units["tank"].model = _copy(tmp_path, "asm1", "mine", values={"i_XB": EDITED})
    assert float(_reading(plant)) == pytest.approx(_tkn(SHIPPED), rel=1e-9)


def test_a_copy_that_cannot_give_the_channel_is_refused(asm1):
    """Every species of the copy is dissolved, so it has no solids to weigh as TSS."""
    plant = Plant("metered", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, 100.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(ExpressionController("meter", model=asm1, signal_name="tkn", law="TSS"))
    plant.add_influent("feed", asm1.influent(SLUDGE, Q=170.0, T=293.15), to="tank.in")
    plant.connect("tank", "meter.measured")
    want = float(_reading(plant))
    assert want == pytest.approx(0.75 * 4900.0, rel=1e-12)
    plant.units["tank"].model = dataclasses.replace(
        asm1, name="dissolved", species_phases=dict.fromkeys(asm1.species, "soluble")
    )
    with pytest.raises(WiringError, match="cannot give what 'meter' measures"):
        _reading(plant)
    plant.units["tank"].model = asm1
    assert float(_reading(plant)) == want


def test_the_feed_s_load_is_counted_with_the_copy_s_inert_fraction(tmp_path, asm1):
    """``f_P`` written out as 0.4 in the copy: the BOD of raw sewage is 0.65 of
    ``SS + XS + (1 - f_P) biomass``. It was read with the shipped 0.08."""
    plant = Plant("load", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, 100.0, ["in"], conditions={"T": 293.15}))
    plant.add_unit(RatioSplitter("split", asm1, {"effluent": 0.9, "waste": 0.1}))
    plant.add_influent("feed", asm1.influent(SLUDGE, Q=170.0, T=293.15), to="tank.in")
    plant.connect("tank", "split")
    copy = _written_out(tmp_path, "f_P", 0.4)
    for unit in plant.units.values():
        unit.model = copy
    solution = plant.solve(t_span=(0.0, 0.1), t_eval=T_EVAL)
    metrics = sludge_metrics(
        plant, solution, substrate="BOD", reactor_units=["tank"],
        effluent_port="split.effluent", waste_port="split.waste",
    )  # fmt: skip
    by_hand = 170.0 * 0.65 * (50.0 + 300.0 + 0.6 * 2200.0) / 1000.0
    assert metrics.influent_bod_load == pytest.approx(by_hand, rel=1e-9)


@pytest.mark.parametrize("instrument", INSTRUMENTS)
@pytest.mark.parametrize("link", ["the tank's model", "the instrument's model"])
def test_an_instrument_connected_with_a_model_of_its_own_keeps_it(
    tmp_path, asm1, instrument, link
):
    """A link given to ``connect`` joins two models chosen apart, whichever of
    them it names: the instrument's parameter moves its reading, before and after
    the tank gets a copy."""
    probe = _copy(tmp_path, "asm1", "probe", values={"i_XB": 0.1})
    plant = _tank_and_meter(asm1, probe, instrument)
    link_model = asm1 if link == "the tank's model" else probe
    plant.connect("tank", "meter.measured", translator=translators.IdentityTranslator(link_model))
    for tank_model in (asm1, _copy(tmp_path, "asm1", "mine", values={"i_XB": EDITED})):
        plant.units["tank"].model = tank_model
        assert float(_reading(plant)) == pytest.approx(_tkn(0.1), rel=1e-12)
        params = plant.parameter_values({"probe.i_XB": 0.12})
        assert float(_reading(plant, params)) == pytest.approx(_tkn(0.12), rel=1e-9)


@pytest.mark.parametrize("instrument", INSTRUMENTS)
def test_an_instrument_given_another_model_after_it_was_connected_keeps_it(
    tmp_path, asm1, instrument
):
    plant = _metered(asm1, instrument)
    plant.units["meter"].model = _copy(tmp_path, "asm1", "probe", values={"i_XB": 0.1})
    assert float(_reading(plant)) == pytest.approx(_tkn(0.1), rel=1e-12)


def test_an_instrument_on_two_plants_reads_each_tank_s_model(tmp_path, asm1):
    """One controller object in a plant that was edited and in one that was not;
    the compiled plant (a copy) reads as its plant does."""
    edited, plain = (_tank_and_meter(asm1, asm1, "control law") for _ in range(2))
    plain.units["meter"] = edited.units["meter"]
    for plant in (edited, plain):
        plant.connect("tank", "meter.measured")
    edited.units["tank"].model = _copy(tmp_path, "asm1", "mine", values={"i_XB": EDITED})
    for _ in range(2):
        assert float(_reading(edited)) == pytest.approx(_tkn(EDITED), rel=1e-12)
        assert float(_reading(plain)) == pytest.approx(_tkn(SHIPPED), rel=1e-12)
    tank = edited.units["tank"].model.concentrations(SLUDGE, base="zero")
    y0 = edited.initial_state(overrides={"tank": tank})
    compiled = edited.compile().signals_at(0.0, y0)["tkn"]
    assert float(compiled) == pytest.approx(_tkn(EDITED), rel=1e-12)


def test_a_reloaded_plant_s_instrument_follows_a_later_edit(tmp_path, asm1):
    plant = Plant.from_spec(_metered(asm1, "control law").to_spec())
    assert float(_reading(plant)) == pytest.approx(_tkn(SHIPPED), rel=1e-12)
    plant.units["tank"].model = _copy(tmp_path, "asm1", "mine", values={"i_XB": EDITED})
    assert float(_reading(plant)) == pytest.approx(_tkn(EDITED), rel=1e-12)


@pytest.mark.parametrize("instrument", INSTRUMENTS)
def test_an_instrument_moved_to_its_own_model_with_its_link_keeps_it(tmp_path, asm1, instrument):
    """The instrument and the link into it are both given another model after
    they were connected, so the link names the instrument's."""
    plant = _metered(asm1, instrument)
    probe = _copy(tmp_path, "asm1", "probe", values={"i_XB": 0.1})
    plant.units["meter"].model = probe
    link = dataclasses.replace(plant.connections[-1], translator=translators.IdentityTranslator(probe))
    plant.connections[-1] = link
    assert float(_reading(plant)) == pytest.approx(_tkn(0.1), rel=1e-12)


def test_a_link_built_on_another_instance_of_the_model_follows_the_tank(tmp_path, asm1):
    """The two units shared a model, whatever instance the link was given."""
    plant = _tank_and_meter(asm1, asm1, "control law")
    other = dataclasses.replace(asm1)
    plant.connect("tank", "meter.measured", translator=translators.IdentityTranslator(other))
    plant.units["tank"].model = _copy(tmp_path, "asm1", "mine", values={"i_XB": EDITED})
    assert float(_reading(plant)) == pytest.approx(_tkn(EDITED), rel=1e-12)


def test_the_model_a_connection_was_made_with_is_not_shown_or_compared(asm1):
    link = _metered(asm1, "sensor").connections[-1]
    assert link.shared_model is asm1
    bare = dataclasses.replace(link, shared_model=None)
    assert link == bare and repr(link) == repr(bare)


# ----- a copy given to some of the units ----------------------------------------


def _through(model, *units):
    """A fed tank and units its water passes, in a line."""
    plant = Plant("line", time_unit="d")
    plant.add_unit(CSTRUnit("tank", model, 100.0, ["in"], conditions={"T": 293.15}))
    plant.add_influent("feed", model.influent(SLUDGE, Q=170.0, T=293.15), to="tank.in")
    source = "tank"
    for unit in units:
        plant.add_unit(unit)
        plant.connect(source, unit.name)
        source = f"{unit.name}.{unit.output_ports[0]}" if unit.output_ports else source
    return plant


def _solve(plant, **kw):
    return plant.solve(t_span=(0.0, 0.1), t_eval=T_EVAL, **kw)


def _content_warnings(run):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run()
    return [str(w.message) for w in caught if "different contents" in str(w.message)]


def _judged(plant, params=None):
    """The warnings of what every solve checks before it runs, without solving."""
    plant.check()
    params = plant.default_parameters() if params is None else params
    return _content_warnings(lambda: check_solve_start(plant, params))


def _splitter(model, name="split"):
    return RatioSplitter(name, model, {"on": 0.5, "off": 0.5})


@pytest.mark.parametrize("run", ["solve", "steady state", "compiled"])
def test_a_splitter_left_on_the_old_model_is_warned_of(tmp_path, asm1, run):
    """The same water has two TKNs; assigning the copy, as the message says,
    makes them one and ends the warning."""
    plant = _through(asm1, _splitter(asm1))
    assert _content_warnings(lambda: _solve(plant)) == []
    copy = _copy(tmp_path, "asm1", "mine", values={"i_XB": EDITED})
    plant.units["tank"].model = copy
    (message,) = _content_warnings(lambda: SOLVES[run](plant, None))
    assert "tank.out -> split.in ('mine' to 'asm1'; N of XB_H: 0.06 and 0.086)" in message
    assert "feed" not in message  # it is read in the model of the unit it enters
    assert [w for w in plant.check().warnings if "different contents" in w] == [message]
    assert plant.check().ok

    def tkn(solution, port):
        return float(plant.stream(solution, port).reading("TKN")[-1])

    solution = _solve(plant)
    assert tkn(solution, "split.on") > 1.1 * tkn(solution, "tank.out")
    plant.units["split"].model = copy
    assert _content_warnings(lambda: _solve(plant)) == []
    solution = _solve(plant)
    assert tkn(solution, "split.on") == pytest.approx(tkn(solution, "tank.out"), rel=1e-12)


def test_a_dosing_unit_s_warning_names_its_reagent(tmp_path, asm1):
    """A dosing unit has no model of its own to assign: the advice is followed."""
    dose = DosingUnit("dose", Reagent.from_species(asm1, XB_H=1.0e4), flow=5.0)
    plant = _through(asm1, dose)
    copy = _copy(tmp_path, "asm1", "mine", values={"i_XB": EDITED})
    plant.units["tank"].model = copy
    (message,) = _content_warnings(lambda: _solve(plant))
    assert "plant.units['dose'].reagent = dataclasses.replace(plant.units['dose'].reagent" in message
    solution = _solve(plant, balance=True)
    assert abs(plant.mass_balance(solution)["N"].relative_imbalance) > 0.01
    plant.units["dose"].reagent = dataclasses.replace(plant.units["dose"].reagent, model=copy)
    assert _content_warnings(lambda: _solve(plant)) == []
    solution = _solve(plant, balance=True)
    assert abs(plant.mass_balance(solution)["N"].relative_imbalance) < 1e-8


def test_the_warning_goes_by_the_run_s_parameters(tmp_path, asm1):
    """Two models that differ in a rate constant alone are one to a reader of
    contents, until a run gives one of them another content; and the reverse."""
    plant = _through(asm1, _splitter(asm1))
    plant.units["tank"].model = _copy(tmp_path, "asm1", "mine", values={"muH": 5.0})
    assert _judged(plant) == []
    apart = plant.parameter_values({"mine.i_XB": 0.1})
    (message,) = _judged(plant, apart)
    assert "N of XB_H: 0.1 and 0.086" in message
    both = plant.parameter_values({"mine.i_XB": 0.1, "asm1.i_XB": 0.1})
    assert _judged(plant, both) == []


def test_a_traced_run_is_not_judged(tmp_path, asm1):
    """Its contents have no value to compare; the same run with values is."""
    plant = _through(asm1, _splitter(asm1))
    plant.units["tank"].model = _copy(tmp_path, "asm1", "mine", values={"i_XB": EDITED})
    params, y0 = plant.default_parameters(), plant.initial_state()
    traced = jax.jit(lambda p: _solve(plant, params=p, y0=y0).state)
    assert _content_warnings(lambda: traced(params)) == []
    closed_over = jax.jit(lambda k: k * _solve(plant, params=params, y0=y0).state)
    assert len(_content_warnings(lambda: closed_over(2.0))) == 1


def test_a_long_list_of_connections_is_cut_short(tmp_path, asm1):
    """Every second unit of a line has the copy: five links differ."""
    plant = _through(asm1, *(_splitter(asm1, f"s{i}") for i in range(1, 6)))
    copy = _copy(tmp_path, "asm1", "mine", values={"i_XB": EDITED})
    for name in ("tank", "s2", "s4"):
        plant.units[name].model = copy
    (message,) = _judged(plant)
    assert "tank.out -> s1.in" in message and "s2.on -> s3.in" in message
    assert "s3.on" not in message.split(" and 2 more.")[0]


@pytest.mark.parametrize("instrument", INSTRUMENTS)
def test_an_instrument_is_warned_of_only_where_it_reads_other_contents(tmp_path, asm1, instrument):
    copy = _copy(tmp_path, "asm1", "mine", values={"i_XB": EDITED})
    follows = _metered(asm1, instrument)
    follows.units["tank"].model = copy
    assert _judged(follows) == []
    apart = _metered(asm1, instrument)
    apart.units["meter"].model = copy
    (message,) = _judged(apart)
    assert "tank.out -> meter.measured ('asm1' to 'mine'" in message


def test_an_instrument_of_one_species_or_behind_a_conversion_is_not_warned_of(
    tmp_path, asm1, asm1_kg
):
    """A species' concentration has no contents in it, and an instrument behind a
    unit conversion keeps its model by the owner's decision."""
    plant = _through(asm1, Sensor("meter", model=asm1, measured="SNH", signal_name="s", tau=0.01))
    copy = _copy(tmp_path, "asm1", "mine", values={"i_XB": EDITED})
    plant.units["meter"].model = copy
    assert _judged(plant) == []
    behind = _metered(asm1, "sensor", asm1_kg)
    behind.units["tank"].model = copy
    assert _judged(behind) == []


def _dissolved(model):
    """``model`` with every species dissolved, so with no solids to weigh as TSS."""
    return dataclasses.replace(
        model, name="dissolved", species_phases=dict.fromkeys(model.species, "soluble")
    )


CANNOT = r"'tank' was given model 'dissolved', which cannot give what 'meter' measures"


@pytest.mark.parametrize("read", [r for r in {**SOLVES, **READS} if r != "calibration"])
@pytest.mark.parametrize("instrument", ["sensor", "control law"])
def test_an_instrument_whose_tank_cannot_give_its_channel_is_refused(asm1, instrument, read):
    meter = (
        Sensor("meter", model=asm1, measured="TSS", signal_name="tss", tau=0.01)
        if instrument == "sensor"
        else ExpressionController("meter", model=asm1, signal_name="tss", law="TSS")
    )
    plant = _through(asm1, meter)
    plant.units["tank"].model = _dissolved(asm1)
    (problem,) = plant.check().wiring_errors
    assert "tank.out -> meter.measured" in problem
    with pytest.raises(WiringError, match=CANNOT):
        {**SOLVES, **READS}[read](plant, plant.initial_state())


def test_the_refusal_s_advice_can_be_followed(tmp_path, asm1):
    """A tank model that gives the channel, or an instrument that measures
    something else; and an instrument on a model of its own is not refused."""
    plant = _through(asm1, Sensor("meter", model=asm1, measured="TSS", signal_name="s", tau=0.01))
    tank, meter = plant.units["tank"], plant.units["meter"]
    tank.model = _dissolved(asm1)
    with pytest.raises(WiringError, match=CANNOT):
        _solve(plant)
    meter.measured = "SNH"
    assert _reading(plant) == pytest.approx(SLUDGE["SNH"], rel=1e-12)
    meter.measured = "TSS"
    tank.model = _copy(tmp_path, "asm1", "mine", values={"i_XB": EDITED})
    assert _reading(plant) == pytest.approx(0.75 * 4900.0, rel=1e-12)
    tank.model = _dissolved(asm1)
    meter.model = _copy(tmp_path, "asm1", "probe")
    assert _reading(plant) == pytest.approx(0.75 * 4900.0, rel=1e-12)
