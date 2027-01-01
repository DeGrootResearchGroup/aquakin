"""``Plant.to_spec`` / ``Plant.from_spec``: a plant as plain data and back.

The central check is that a rebuilt plant is the same plant: the same spec, the
same initial state, and a bit-identical right-hand side at that state.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

import aquakin
from aquakin.plant import (
    ADM1DigesterUnit,
    ADM1toASM1,
    Aeration,
    ASM1toADM1,
    CSTRUnit,
    DosingUnit,
    HydraulicDelayUnit,
    InfluentSeries,
    MixerUnit,
    Plant,
    RatioSplitter,
    Reagent,
    TakacsClarifier,
)
from aquakin.plant.bsm import bsm2_constant_influent, build_bsm1, build_bsm2, load_bsm1_influent
from aquakin.plant.bsm.bsm2 import BSM2_ASM1_PARAMETERS, BSM2_CONSTANT_INFLUENT_T, bsm2_asm1_model
from aquakin.plant.catalog import build_unit
from aquakin.plant.spec import SpecError, SpecWarning, load_spec_file
from aquakin.plant.streams import Stream
from tests.catalog_cases import BUILDABLE

BSM2_PROJECT = Path(__file__).parents[2] / "aquakin" / "projects" / "bsm2"
FEED = dict(
    SI=30.0, SS=69.5, XI=51.2, XS=202.32, XB_H=28.17, SNH=31.56, SND=6.95, XND=10.59, SALK=7.0
)  # fmt: skip


@pytest.fixture(scope="module")
def bsm2_project_asm1():
    """The BSM2 example project's own ASM1 file (15 °C reference), once per module."""
    return aquakin.load_model_from_file(BSM2_PROJECT / "models" / "asm1_bsm2.yaml")


def _bsm1(**kw):
    plant = build_bsm1(**kw)
    plant.add_influent(
        "feed", InfluentSeries.constant(aquakin.load_model("asm1"), Q=18446.0, **FEED), to=plant.influent_endpoint
    )
    return plant


def _two_model_plant():
    """A small ASM1 line with a dosed reagent, an ADM1 digester behind two
    translators, and a temperature-carrying seed on the reject recycle."""
    p = Plant("two-model")
    p.add_unit(MixerUnit("mix", ["fresh", "reject"], aquakin.load_model("asm1")))
    p.add_unit(
        DosingUnit("carbon", Reagent.from_species(aquakin.load_model("asm1"), SS=400000.0, label="carbon"), flow=2.0)
    )
    p.add_unit(
        CSTRUnit(
            "tank", aquakin.load_model("asm1"), 1000.0, ["in"], conditions={"T": 293.15}, aeration=Aeration(kla=120.0)
        )
    )
    p.add_unit(RatioSplitter("split", aquakin.load_model("asm1"), {"to_digester": 0.02, "effluent": 0.98}))
    p.add_unit(ADM1DigesterUnit("digester", aquakin.load_model("adm1"), 3400.0, conditions={"T": 308.15}))
    p.add_influent(
        "feed", InfluentSeries.constant(aquakin.load_model("asm1"), Q=18446.0, T=288.15, **FEED), to="mix.fresh"
    )
    p.connect("mix", "carbon.in")
    p.connect("carbon.out", "tank")
    p.connect("tank", "split")
    p.connect("split.to_digester", "digester", translator=ASM1toADM1(aquakin.load_model("asm1"), aquakin.load_model("adm1")))
    seed = Stream(
        Q=np.float64(0.0),
        C=aquakin.load_model("asm1").default_concentrations(),
        model=aquakin.load_model("asm1"),
        scalars={"T": np.float64(308.15)},
    )
    p.connect(
        "digester",
        "mix.reject",
        translator=ADM1toASM1(aquakin.load_model("adm1"), aquakin.load_model("asm1"), pH_adm=7.2),
        initial_value=seed,
    )
    p.register_stream("effluent", "split.effluent")
    return p


def _assert_same_plant(p, q):
    assert q.to_spec() == p.to_spec()
    y = p.initial_state()
    np.testing.assert_array_equal(np.asarray(q.initial_state()), np.asarray(y))
    np.testing.assert_array_equal(np.asarray(q.derivative(y)), np.asarray(p.derivative(y)))


@pytest.mark.parametrize("use_takacs", [False, True])
def test_bsm1_round_trips_exactly(use_takacs):
    p = _bsm1(use_takacs=use_takacs)
    q = Plant.from_spec(p.to_spec())
    _assert_same_plant(p, q)
    assert q.list_streams() == p.list_streams()
    assert (q.influent_endpoint, q.effluent_endpoint) == (p.influent_endpoint, p.effluent_endpoint)


def test_an_ifas_plant_round_trips(tmp_path):
    """An IFAS unit's biofilm diffusivity at its default is left out of the spec
    (written only when set): reading the spec back, and saving it to a file,
    must build it with that default rather than refuse it."""
    p = Plant("ifas")
    p.add_unit(build_unit("ifas", "u", BUILDABLE["ifas"]))
    spec = p.to_spec()
    assert "diffusivity" not in spec["units"]["u"]
    q = Plant.from_spec(spec)
    assert q.units["u"].diffusivity == p.units["u"].diffusivity == 1e-4
    assert q.to_spec() == spec
    np.testing.assert_array_equal(np.asarray(q.initial_state()), np.asarray(p.initial_state()))
    p.to_spec(tmp_path / "ifas.yaml")
    assert Plant.from_spec(tmp_path / "ifas.yaml").to_spec() == spec



def test_a_saved_ifas_with_no_density_seeds_its_film_at_the_default(tmp_path):
    """IFAS tanks saved before the film's default seed was scaled store
    ``biofilm_density: null``; such a file still loads, unchanged on disk, and
    its unseeded film starts at the default density (1e4 g COD/m3), by value."""
    p = Plant("ifas", time_unit="d")
    p.add_unit(build_unit("ifas", "u", BUILDABLE["ifas"]))
    path = tmp_path / "ifas.yaml"
    p.to_spec(path)
    written = path.read_text()
    saved = yaml.safe_load(written)["units"]["u"]
    assert saved["biofilm_density"] is None and saved["biofilm_initial"] is None

    unit = Plant.from_spec(path).units["u"]
    assert path.read_text() == written
    model = unit.model
    d = np.asarray(model.default_concentrations())
    part = np.array([model.species_phases[s] == "particulate" for s in model.species])
    cod_solids = part & np.array([s != "XND" for s in model.species])  # ASM1: XND is g N
    expected = np.where(part, d * 1.0e4 / d[cod_solids].sum(), d)
    rows = np.asarray(unit.initial_state()).reshape(unit.n_layers + 1, model.n_species)
    np.testing.assert_allclose(rows[1:], np.tile(expected, (unit.n_layers, 1)), rtol=1e-12)

def test_an_ifas_diffusivity_and_detachment_law_are_spec_settings(tmp_path):
    """A scalar diffusivity, a boundary diffusivity and a detachment law are
    written, read back into the unit, and change the fingerprint."""
    from aquakin.plant import spec_fingerprint

    base = Plant("ifas", time_unit="d")
    base.add_unit(build_unit("ifas", "u", BUILDABLE["ifas"]))
    p = Plant("ifas", time_unit="d")
    settings = {"diffusivity": 2e-4, "boundary_diffusivity": 1e-3, "detachment_law": "linear"}
    p.add_unit(build_unit("ifas", "u", {**BUILDABLE["ifas"], **settings}))
    spec = p.to_spec()
    assert {k: spec["units"]["u"][k] for k in settings} == settings
    p.to_spec(tmp_path / "ifas.yaml")
    q = Plant.from_spec(tmp_path / "ifas.yaml")
    u = q.units["u"]
    assert (u.diffusivity, u.boundary_diffusivity, u.detachment_law) == (2e-4, 1e-3, "linear")
    assert q.to_spec() == spec
    assert spec_fingerprint(spec) != spec_fingerprint(base.to_spec())


def test_an_ifas_per_species_diffusivity_cannot_be_saved():
    """A per-species diffusivity is given from Python only: saving it is refused
    with the reason, never written as a list a spec cannot read back."""
    p = Plant("ifas", time_unit="d")
    unit = build_unit("ifas", "u", BUILDABLE["ifas"])
    unit.diffusivity = np.full(unit.model.n_species, 2e-4)
    p.add_unit(unit)
    with pytest.raises(
        SpecError, match=r"'diffusivity' .* a spec holds one number here; an array can only"
    ):
        p.to_spec()


def test_a_misspelled_detachment_law_is_refused_in_a_spec():
    spec = Plant("ifas", time_unit="d")
    spec.add_unit(build_unit("ifas", "u", BUILDABLE["ifas"]))
    doc = spec.to_spec()
    doc["units"]["u"]["detachment_law"] = "quadratik"
    with pytest.raises(SpecError, match=r"'detachment_law' must be one of .*'balance', got 'quadratik'"):
        Plant.from_spec(doc)


def test_every_setting_is_written_with_the_aquakin_version():
    spec = _bsm1(use_takacs=True).to_spec()
    assert spec["format"] == 2 and spec["aquakin"].startswith(aquakin.__version__)
    clarifier = spec["units"]["clarifier"]
    # Defaults are written too, so a later change of default cannot change the plant.
    assert clarifier["interface_flux"] == "godunov" and clarifier["n_layers"] == 10
    assert spec["units"]["tank3"]["aeration"]["Kp"] == 25.0
    assert spec["options"] == {
        "time_unit": "d",
        "recycle_passes": 3,
        "recycle_tol": 1e-8,
        "recycle_max_passes": 100,
        "temperature_model": "algebraic",
    }
    assert (
        spec["models"]["asm1"]["source"] == "shipped"
        and len(spec["models"]["asm1"]["sha256"]) == 64
    )


def test_a_spec_reads_back_from_yaml_and_json_files(tmp_path):
    p = _bsm1()
    for name in ("bsm1.yaml", "bsm1.json"):
        path = tmp_path / name
        p.to_spec(path)
        _assert_same_plant(p, Plant.from_spec(path))
    text = (tmp_path / "bsm1.yaml").read_text()
    assert "kind: cstr" in text and "inlet_mix.out -> tank1.inlet" in text
    json.loads((tmp_path / "bsm1.json").read_text())


def test_translators_seeds_reagents_and_influent_temperature_round_trip():
    p = _two_model_plant()
    spec = p.to_spec()
    reject = next(c for c in spec["connections"] if isinstance(c, dict) and c["to"] == "mix.reject")
    assert reject["translator"]["kind"] == "adm1_to_asm1" and reject["translator"]["pH_adm"] == 7.2
    assert reject["seed"]["Q"] == 0.0 and reject["seed"]["T"] == 308.15
    assert spec["units"]["carbon"]["reagent"] == {
        "model": "asm1",
        "label": "carbon",
        "composition": {"SS": 400000.0},
    }
    assert spec["units"]["feed"]["T"] == 288.15
    _assert_same_plant(p, Plant.from_spec(spec))


def test_labels_are_display_text_beside_stable_names():
    p = _bsm1()
    p.labels["tank3"] = "Aerobic zone 1"
    spec = p.to_spec()
    assert spec["units"]["tank3"]["label"] == "Aerobic zone 1"
    q = Plant.from_spec(spec)
    assert q.labels == {"tank3": "Aerobic zone 1"} and "tank3" in q.units
    _assert_same_plant(p, q)


def test_derived_controllers_are_not_written():
    p = Plant("closed-loop")
    aeration = Aeration(do_setpoint=2.0)
    p.add_unit(
        CSTRUnit("tank", aquakin.load_model("asm1"), 1333.0, ["in"], conditions={"T": 293.15}, aeration=aeration)
    )
    p.add_influent("feed", InfluentSeries.constant(aquakin.load_model("asm1"), Q=18446.0, **FEED), to="tank.in")
    y = p.initial_state()  # building the layout derives the DO controller
    assert p._derived_units == {"tank_aeration"}
    spec = p.to_spec()
    assert set(spec["units"]) == {"feed", "tank"}
    assert spec["connections"] == ["feed.out -> tank.in"]
    assert spec["units"]["tank"]["aeration"]["do_setpoint"] == 2.0
    q = Plant.from_spec(spec)
    np.testing.assert_array_equal(np.asarray(q.derivative(y)), np.asarray(p.derivative(y)))
    assert q._derived_units == {"tank_aeration"}


def test_a_sensor_at_an_outlet_round_trips():
    """``sensor="settler.overflow"`` is written as given, and the plant read back
    wires its controller to that outlet again: the same derivative."""
    asm1 = aquakin.load_model("asm1")
    p = Plant("sensed-overflow", time_unit="d")
    aeration = Aeration(do_setpoint=2.0, sensor="settler.overflow")
    p.add_unit(CSTRUnit("tank", asm1, 1333.0, ["in"], conditions={"T": 293.15}, aeration=aeration))
    p.add_unit(TakacsClarifier(name="settler", model=asm1, area=1500.0, height=4.0,
                               underflow_Q=1.8e4, soluble_holdup=True))
    p.add_influent("feed", InfluentSeries.constant(asm1, Q=18446.0, **FEED), to="tank.in")
    p.connect("tank.out", "settler")
    y = p.initial_state()
    spec = p.to_spec()
    assert spec["units"]["tank"]["aeration"]["sensor"] == "settler.overflow"
    q = Plant.from_spec(spec)
    np.testing.assert_array_equal(np.asarray(q.derivative(y)), np.asarray(p.derivative(y)))


def test_editor_layout_is_accepted_and_ignored():
    spec = _bsm1().to_spec() | {"layout": {"tank1": [0, 0]}}
    assert "layout" not in Plant.from_spec(spec).to_spec()


def test_the_bsm2_project_is_bsm2():
    """The shipped BSM2 project (a 15 degC ASM1 model file + flowsheet) rebuilds
    the plant build_bsm2 makes, run with the BSM2 parameter set."""
    q = Plant.from_spec(BSM2_PROJECT / "flowsheet.yaml")
    m15 = bsm2_asm1_model()
    ref = build_bsm2(asm1_model=m15)
    ref.add_influent(
        "influent",
        bsm2_constant_influent(m15, T=BSM2_CONSTANT_INFLUENT_T),
        to=ref.influent_endpoint,
    )
    params = ref.parameter_values({f"asm1.{k}": v for k, v in BSM2_ASM1_PARAMETERS.items()})
    np.testing.assert_array_equal(np.asarray(q.default_parameters()), np.asarray(params))
    y = ref.initial_state()
    np.testing.assert_array_equal(
        np.asarray(q.derivative(y)), np.asarray(ref.derivative(y, params))
    )
    assert Plant.from_spec(BSM2_PROJECT / "flowsheet.yaml").to_spec() == q.to_spec()


def test_a_changed_model_file_warns(tmp_path):
    shutil.copytree(BSM2_PROJECT, tmp_path / "bsm2")
    model = tmp_path / "bsm2" / "models" / "asm1_bsm2.yaml"
    model.write_text(model.read_text().replace("muH: {value: 4.0", "muH: {value: 4.5"))
    with pytest.warns(SpecWarning, match="model 'asm1_bsm2'.*has changed"):
        Plant.from_spec(tmp_path / "bsm2" / "flowsheet.yaml")


def test_what_a_spec_cannot_express_is_refused_by_name():
    with pytest.raises(SpecError, match="model 'asm1' is neither a shipped model"):
        build_bsm2().to_spec()
    p = build_bsm1()
    p.add_influent("feed", load_bsm1_influent("dry", aquakin.load_model("asm1")), to=p.influent_endpoint)
    with pytest.raises(
        SpecError, match=r"influent 'feed' varies in time; write the spec to a file"
    ):
        p.to_spec()
    p = Plant("delay")
    p.add_unit(
        HydraulicDelayUnit(
            "d", aquakin.load_model("asm1"), 0.1, initial_concentrations=aquakin.load_model("asm1").default_concentrations()
        )
    )
    with pytest.raises(SpecError, match="'initial_concentrations'"):
        p.to_spec()


def _units(change):
    def apply(s):
        units = dict(s["units"])
        change(units)
        return {**s, "units": units}

    return apply


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda s: s | {"extra": 1}, "extra: Extra inputs are not permitted"),
        (lambda s: s | {"format": 1}, "spec format 1 is not supported"),
        (lambda s: s | {"options": {"tol": 1}}, "options.tol: Extra inputs"),
        (_units(lambda u: u.update(tank1={"kind": "vat"})), "units.tank1: unknown unit kind .vat.; known kinds"),
        (_units(lambda u: u.update(tank1={"kind": "cstr", "model": "asm1"})), "units.tank1: .*'volume' is required"),
        (_units(lambda u: u.update(tank1={**u["tank1"], "aeraton": {"kla": 240.0}})), "'aeraton' is not a setting of cstr. Did you mean: aeration"),
        (_units(lambda u: u.update(tank1={**u["tank1"], "volume": "1000"})), "'volume' must be a real number"),
        (_units(lambda u: u.update(tank1={**u["tank1"], "model": "asm3"})), "model 'asm3' is not listed under 'models'"),
        (_units(lambda u: u.update({"tank.9": u["tank1"]})), "unit identifier 'tank.9'"),
        (lambda s: {**s, "connections": [*s["connections"], "tank1.out tank2.in"]}, r"connections\[11\]: write a connection"),
        (lambda s: {**s, "connections": [*s["connections"], "nowhere.out -> tank1.inlet"]}, r"connections\[11\]"),
        (lambda s: {**s, "connections": s["connections"][:-1]}, "influent 'feed' must feed exactly one"),
    ],
)  # fmt: skip
def test_a_bad_spec_says_where(change, message):
    with pytest.raises(SpecError, match=message):
        Plant.from_spec(change(_bsm1().to_spec()))


def test_yaml_is_read_with_yaml_1_2_scalars(tmp_path):
    spec = _bsm1().to_spec()
    text = yaml.safe_dump(spec, sort_keys=False)
    # Hand-edited forms YAML 1.1 would misread: 1e-8 as text, a port named on as True.
    text = text.replace("recycle_tol: 1.0e-08", "recycle_tol: 1e-8")
    text = text.replace("internal_recycle: 55338.0", "on: 55338.0")
    text = text.replace("tank5_split.internal_recycle", "tank5_split.on")
    path = tmp_path / "hand.yaml"
    path.write_text(text)
    data = load_spec_file(path)
    assert data["options"]["recycle_tol"] == 1e-8
    assert "on" in data["units"]["tank5_split"]["output_port_flows"]
    q = Plant.from_spec(path)
    assert q.units["tank5_split"].output_ports == ["on", "to_clarifier"]


def test_unit_names_the_plant_cannot_address_are_refused():
    from aquakin.plant import SetpointSplitter, WiringError

    for unit, message in (
        (SetpointSplitter("asm1", aquakin.load_model("asm1"), {"muH": 1.0}, "rest"),  # would shadow asm1.muH
         "unit name 'asm1' is the name of a model in this plant"),
        (CSTRUnit("tank.1", aquakin.load_model("asm1"), 1.0, ["in"], conditions={"T": 293.15}),
         r"unit name 'tank\.1' must start with a letter"),
        (CSTRUnit("tank", aquakin.load_model("asm1"), 1.0, ["in put"], conditions={"T": 293.15}),
         "port name 'in put' must start with a letter"),
    ):
        with pytest.raises(WiringError, match=message):
            Plant("x").add_unit(unit)
    with pytest.raises(WiringError, match=r"influent name 'feed\.1' must start with a letter"):
        Plant("x").add_influent("feed.1", InfluentSeries.constant(aquakin.load_model("asm1"), Q=1.0))
    # The same collision from the other side: the unit name came first, then a
    # unit that uses the model of that name.
    named_after_the_model = Plant("x")
    named_after_the_model.add_unit(MixerUnit("asm1", ["a", "b"], aquakin.load_model("asm3")))
    with pytest.raises(WiringError, match="uses model 'asm1', which is also a unit name in this plant"):
        named_after_the_model.add_unit(
            CSTRUnit("tank", aquakin.load_model("asm1"), 1.0, ["in"], conditions={"T": 293.15})
        )


def test_a_plant_built_before_the_model_cache_was_cleared_can_still_be_written(
    restored_model_cache,
):
    p = _bsm1()
    aquakin.clear_model_cache()
    _assert_same_plant(p, Plant.from_spec(p.to_spec()))


def test_a_modified_model_is_refused_and_a_model_file_is_found_by_itself(tmp_path, bsm2_project_asm1):
    with pytest.raises(SpecError, match="neither a shipped model"):
        p = build_bsm2(asm1_model=bsm2_asm1_model())  # dataclasses.replace of ASM1
        p.to_spec()
    m15 = bsm2_project_asm1
    p = build_bsm2(asm1_model=m15)
    p.add_influent(
        "influent", bsm2_constant_influent(m15, T=BSM2_CONSTANT_INFLUENT_T), to=p.influent_endpoint
    )
    # The model file sits outside the new project, so it is copied in beside it.
    spec = p.to_spec(tmp_path / "flowsheet.yaml")
    assert spec["models"]["asm1_bsm2"]["source"] == "models/asm1_bsm2.yaml"
    assert (tmp_path / "models" / "asm1_bsm2.yaml").read_text() == (
        BSM2_PROJECT / "models" / "asm1_bsm2.yaml"
    ).read_text()
    q = Plant.from_spec(tmp_path / "flowsheet.yaml")
    y = p.initial_state()
    np.testing.assert_array_equal(np.asarray(q.derivative(y)), np.asarray(p.derivative(y)))


def _dynamic_bsm1():
    p = build_bsm1()
    p.add_influent("feed", load_bsm1_influent("dry", aquakin.load_model("asm1")), to=p.influent_endpoint)
    return p


def test_a_time_varying_influent_is_written_as_a_table_beside_the_spec(tmp_path):
    p = _dynamic_bsm1()
    spec = p.to_spec(tmp_path / "flowsheet.yaml")
    feed = spec["units"]["feed"]
    assert feed["series"] == "data/feed.csv" and feed["Q"] is None
    assert len(spec["files"]["data/feed.csv"]) == 64
    assert (tmp_path / "data" / "feed.csv").read_text().startswith("t,Q,SI,SS,")
    q = Plant.from_spec(tmp_path / "flowsheet.yaml")
    a, b = p.influents["feed"], q.influents["feed"]
    for x, y in ((a.t, b.t), (a.Q, b.Q), (a.C, b.C)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    y0 = p.initial_state()
    for t in (0.0, 0.37):
        np.testing.assert_array_equal(
            np.asarray(q.derivative(y0, t=t)), np.asarray(p.derivative(y0, t=t))
        )
    # Written again, the plant refers to the same table rather than copying it.
    assert q.to_spec(tmp_path / "flowsheet.yaml") == spec


def test_a_changed_influent_table_warns(tmp_path):
    _dynamic_bsm1().to_spec(tmp_path / "flowsheet.yaml")
    table = tmp_path / "data" / "feed.csv"
    lines = table.read_text().splitlines()
    lines[1] = lines[1].replace(lines[1].split(",")[1], "1.0", 1)
    table.write_text("\n".join(lines) + "\n")
    with pytest.warns(SpecWarning, match="data/feed.csv has changed"):
        Plant.from_spec(tmp_path / "flowsheet.yaml")


def test_an_influent_table_reads_back_exactly(tmp_path):
    from aquakin.plant import read_influent_table, write_influent_table

    series = InfluentSeries.constant(aquakin.load_model("asm1"), Q=0.1 + 0.2, T=288.15, SS=1 / 3)
    path = write_influent_table(series, tmp_path / "inf.csv")
    back = read_influent_table(path, aquakin.load_model("asm1"))
    for x, y in ((series.t, back.t), (series.Q, back.Q), (series.C, back.C), (series.T, back.T)):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    (tmp_path / "bad.csv").write_text("t,Q,XX\n0,1,2\n1,1,2\n")
    with pytest.raises(ValueError, match=r"column\(s\) \['XX'\] are not species"):
        read_influent_table(tmp_path / "bad.csv", aquakin.load_model("asm1"))


def test_the_fingerprint_follows_what_the_plant_is_not_how_it_is_drawn(tmp_path):
    from aquakin.plant.spec import spec_fingerprint

    shutil.copytree(BSM2_PROJECT, tmp_path / "bsm2")
    path = tmp_path / "bsm2" / "flowsheet.yaml"
    base = spec_fingerprint(path)
    spec = load_spec_file(path)
    same = dict(spec, name="renamed", layout={"tank1": [0, 0]})
    same["units"] = {**spec["units"], "tank1": {**spec["units"]["tank1"], "label": "Zone 1"}}
    assert spec_fingerprint(same, base_dir=path.parent) == base
    # A model file moved elsewhere with the same content keeps it too.
    moved = tmp_path / "elsewhere" / "asm1_bsm2.yaml"
    moved.parent.mkdir()
    shutil.copy(tmp_path / "bsm2" / "models" / "asm1_bsm2.yaml", moved)
    relocated = dict(spec, models={**spec["models"], "asm1_bsm2": {"source": str(moved)}})
    assert spec_fingerprint(relocated) == base
    # Changing what is simulated changes it.
    tank = {**spec["units"]["tank1"], "volume": 1600.0}
    assert (
        spec_fingerprint(dict(spec, units={**spec["units"], "tank1": tank}), base_dir=path.parent)
        != base
    )
    assert (
        spec_fingerprint(dict(spec, connections=spec["connections"][:-1]), base_dir=path.parent)
        != base
    )
    model = tmp_path / "bsm2" / "models" / "asm1_bsm2.yaml"
    model.write_text(model.read_text().replace("muH: {value: 4.0", "muH: {value: 4.5"))
    unpinned = dict(
        spec, models={**spec["models"], "asm1_bsm2": {"source": "models/asm1_bsm2.yaml"}}
    )
    assert spec_fingerprint(unpinned, base_dir=path.parent) != base
    # A plant written again from its rebuilt self has the same fingerprint.
    rebuilt = Plant.from_spec(BSM2_PROJECT / "flowsheet.yaml").to_spec(tmp_path / "again.yaml")
    assert spec_fingerprint(rebuilt, base_dir=tmp_path) == spec_fingerprint(
        BSM2_PROJECT / "flowsheet.yaml"
    )


def test_the_fingerprint_reads_current_content_not_recorded_hashes(tmp_path):
    """An edited model changes the fingerprint even though the spec still records the
    old hash; spec_changes names the edit."""
    from aquakin.plant.spec import spec_changes, spec_fingerprint, spec_inputs

    shutil.copytree(BSM2_PROJECT, tmp_path / "bsm2")
    path = tmp_path / "bsm2" / "flowsheet.yaml"
    before = spec_inputs(path)
    assert spec_changes(path) == []
    model = tmp_path / "bsm2" / "models" / "asm1_bsm2.yaml"
    model.write_text(model.read_text().replace("muH: {value: 4.0", "muH: {value: 4.5"))
    after = spec_inputs(path)
    assert after["model:asm1_bsm2"] != before["model:asm1_bsm2"]
    assert after["flowsheet"] == before["flowsheet"] and after["model:adm1"] == before["model:adm1"]
    assert spec_fingerprint(path) != spec_fingerprint(BSM2_PROJECT / "flowsheet.yaml")
    assert spec_changes(path) == ["model 'asm1_bsm2' (models/asm1_bsm2.yaml) has changed"]


def test_the_fingerprint_follows_order_but_not_spelling():
    from aquakin.plant.spec import spec_fingerprint

    spec = _bsm1().to_spec()
    base = spec_fingerprint(spec)
    spelled = [c.replace(" -> ", "->") if isinstance(c, str) else c for c in spec["connections"]]
    as_maps = [
        {"from": c.split("->")[0].strip(), "to": c.split("->")[1].strip()}
        if isinstance(c, str)
        else c
        for c in spec["connections"]
    ]
    bare = [
        c.replace("tank1.out", "tank1") if isinstance(c, str) else c for c in spec["connections"]
    ]
    for connections in (spelled, as_maps, bare):
        assert spec_fingerprint(dict(spec, connections=connections)) == base
    reordered = dict(spec, units=dict(reversed(list(spec["units"].items()))))
    assert spec_fingerprint(reordered) != base


def test_a_model_file_edited_after_loading_is_refused(tmp_path):
    shutil.copytree(BSM2_PROJECT, tmp_path / "bsm2")
    p = Plant.from_spec(tmp_path / "bsm2" / "flowsheet.yaml")
    model = tmp_path / "bsm2" / "models" / "asm1_bsm2.yaml"
    model.write_text(model.read_text().replace("muH: {value: 4.0", "muH: {value: 7.0"))
    with pytest.raises(SpecError, match="has changed since model 'asm1_bsm2' was loaded"):
        p.to_spec(tmp_path / "again.yaml")


def test_files_from_outside_the_project_are_copied_in_and_never_overwritten(tmp_path):
    from aquakin.plant import read_influent_table, write_influent_table

    outside = write_influent_table(
        load_bsm1_influent("dry", aquakin.load_model("asm1")), tmp_path / "elsewhere" / "dry.csv"
    )
    p = build_bsm1()
    p.add_influent("feed", read_influent_table(outside, aquakin.load_model("asm1")), to=p.influent_endpoint)
    project = tmp_path / "project"
    spec = p.to_spec(project / "flowsheet.yaml")
    assert spec["units"]["feed"]["series"] == "data/feed.csv"
    assert (project / "data" / "feed.csv").read_bytes() == outside.read_bytes()
    assert not any(str(tmp_path / "elsewhere") in str(v) for v in spec["models"].values())
    # A different table already at data/feed.csv is not overwritten.
    (project / "data" / "feed.csv").write_text("t,Q\n0,1\n1,1\n")
    with pytest.raises(SpecError, match="already exists with different content"):
        p.to_spec(project / "flowsheet.yaml")


def test_yaml_1_2_reads_leading_zeros_and_dates_as_written(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text("a: 010\nb: 2026-01-01\nc: 0x1F\nd: on\n")
    assert load_spec_file(path) == {"a": 10, "b": "2026-01-01", "c": 31, "d": "on"}


def test_nan_and_misspelled_settings_are_refused_before_anything_is_written(tmp_path):
    from aquakin.plant.spec import write_spec

    target = tmp_path / "flowsheet.yaml"
    target.write_text("kept: true\n")
    spec = _bsm1().to_spec()
    for change, message in (
        ({"volume": float("nan")}, "'volume' must be a real number, got nan"),
        ({"volumee": 1000.0}, "'volumee' is not a setting of cstr"),
    ):
        bad = dict(spec, units={**spec["units"], "tank1": {**spec["units"]["tank1"], **change}})
        with pytest.raises(SpecError, match=message):
            write_spec(bad, target)
        assert target.read_text() == "kept: true\n"
    with pytest.raises(SpecError, match=r"units\.tank1"):
        Plant.from_spec(
            dict(
                spec,
                units={
                    **spec["units"],
                    "tank1": {**spec["units"]["tank1"], "volume": float("nan")},
                },
            )
        )


def test_a_draft_with_a_required_setting_unset_can_be_saved(tmp_path):
    from aquakin.plant.spec import check_spec, write_spec

    spec = _bsm1().to_spec()
    draft = dict(spec, units={**spec["units"], "tank1": {**spec["units"]["tank1"], "volume": None}})
    written = write_spec(draft, tmp_path / "draft.yaml")
    assert written["units"]["tank1"]["volume"] is None
    assert not check_spec(tmp_path / "draft.yaml")["ok"]


def test_writing_a_draft_does_not_give_a_required_setting_the_catalogues_value(tmp_path):
    """The catalogue places a new splitter with an even split so that it can be
    drawn; a saved file must not hold that as if the user had chosen it."""
    from aquakin.plant.spec import check_spec, write_spec

    spec = _bsm1().to_spec()
    draft = dict(spec, units={**spec["units"], "split": {"kind": "splitter", "model": "asm1"}})
    before = check_spec(draft)
    written = write_spec(draft, tmp_path / "draft.yaml")
    assert "output_port_ratios" not in written["units"]["split"]
    after = check_spec(tmp_path / "draft.yaml")
    assert before["error"] == after["error"] == "units.split: 'output_port_ratios' is required"


def test_check_spec_warns_of_an_evaluation_role_left_unnamed():
    """Naming the stream, as the warning says, clears it."""
    from aquakin.plant.spec import check_spec

    spec = _bsm1().to_spec()
    assert check_spec(spec)["warnings"] == []
    streams = {k: v for k, v in spec["streams"].items() if k != "wastage"}
    reply = check_spec(dict(spec, streams=streams))
    assert reply["ok"] and reply["warnings"] == [
        "no stream is named 'wastage': name it under streams: for an evaluation "
        "to report the sludge production and age"
    ]
    renamed = dict(spec, streams={**streams, "wastage": "underflow_split.waste"})
    assert check_spec(renamed)["warnings"] == []


def test_check_spec_reports_the_unit_audit(tmp_path):
    """A model whose rate constants declare no units gets the unit audit's
    warning in the reply, as plain data; the shipped BSM1 has no finding."""
    from aquakin.plant import CSTRUnit, Plant
    from aquakin.plant.spec import check_spec

    assert check_spec(_bsm1().to_spec())["unit_issues"] == []
    path = tmp_path / "no_units.yaml"
    path.write_text(
        """
model:
  name: no_units
  description: "rate constants without units"
species:
  - {name: A, units: g_COD/m3, default_concentration: 1.0}
conditions: []
reactions:
  - name: R
    rate: "k * [A]"
    parameters: {k: {value: 0.1}}
    stoichiometry: {A: -1}
"""
    )
    net = aquakin.load_model_from_file(str(path))
    plant = Plant("bare", time_unit="d")
    plant.add_unit(CSTRUnit("tank", net, 10.0, ["in"]))
    plant.add_influent("feed", net.influent(Q=1.0), to="tank.in")
    plant.to_spec(tmp_path / "bare.yaml")
    reply = check_spec(tmp_path / "bare.yaml")
    assert reply["ok"]
    (issue,) = reply["unit_issues"]
    assert issue["severity"] == "warning" and issue["where"] == "model 'no_units'"
    assert "its time unit cannot be inferred" in issue["detail"]

def test_whole_and_decimal_numbers_are_one_plant():
    from aquakin.plant.spec import spec_fingerprint

    spec = _bsm1().to_spec()
    tank = spec["units"]["tank1"]
    as_int = dict(
        spec,
        units={
            **spec["units"],
            "tank1": {
                **tank,
                "volume": int(tank["volume"]),
                "conditions": {
                    k: int(v) if float(v).is_integer() else v for k, v in tank["conditions"].items()
                },
            },
        },
    )
    assert spec_fingerprint(as_int) == spec_fingerprint(spec)


def _chain(folder: Path, top_extends: str) -> Path:
    """A model three files deep: mine -> base1 -> base0 -> shipped asm1."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "base0.yaml").write_text(
        "model:\n  name: base0\n  extends: asm1  # the shipped model\nparameters:\n  muH: {value: 5.0}\n"
    )
    (folder / "base1.yaml").write_text(
        "model:\n  name: base1\n  extends: base0.yaml\nparameters:\n  KS: {value: 12.0}\n"
    )
    top = folder / "mine.yaml"
    top.write_text(
        f"# a variant with a comment\nmodel:\n  name: mine\n  extends: {top_extends}  # parent\n"
        "parameters:\n  bH: {value: 0.5}\n"
    )
    return top


def _plant_of(model):
    p = Plant("p")
    p.add_unit(CSTRUnit("tank", model, 100.0, ["in"], conditions={"T": 293.15}))
    p.add_influent("feed", InfluentSeries.constant(model, Q=10.0, **FEED), to="tank.in")
    return p


def test_a_whole_extends_chain_from_outside_is_copied_in(tmp_path):
    from aquakin.plant.spec import spec_fingerprint

    top = _chain(tmp_path / "elsewhere", "base1.yaml")
    model = aquakin.load_model_from_file(top)
    p = _plant_of(model)
    project = tmp_path / "project"
    spec = p.to_spec(project / "flowsheet.yaml")
    assert spec["models"]["mine"]["source"] == "models/mine.yaml"
    copied = (project / "models" / "mine.yaml").read_text()
    assert "extends: base1.yaml  # parent" in copied and "# a variant with a comment" in copied
    assert "extends: base0.yaml" in (project / "models" / "base1.yaml").read_text()
    assert (project / "models" / "base0.yaml").is_file()
    # The copies build the same model, so the fingerprint is the original's.
    q = Plant.from_spec(project / "flowsheet.yaml")
    np.testing.assert_array_equal(
        np.asarray(q.default_parameters()), np.asarray(p.default_parameters())
    )
    assert spec_fingerprint(project / "flowsheet.yaml") == spec_fingerprint(
        p.to_spec(), base_dir=tmp_path
    )


def test_a_project_model_extending_a_file_outside_is_made_self_contained(tmp_path):
    shared = tmp_path / "shared"
    _chain(shared, "base1.yaml")
    project = tmp_path / "project"
    (project / "models").mkdir(parents=True)
    (project / "models" / "mine.yaml").write_text(
        "model:\n  name: mine\n  extends: ../../shared/base1.yaml\nparameters:\n  bH: {value: 0.5}\n"
    )
    p = _plant_of(aquakin.load_model_from_file(project / "models" / "mine.yaml"))
    p.to_spec(project / "flowsheet.yaml")
    assert "extends: base1.yaml" in (project / "models" / "mine.yaml").read_text()
    shutil.rmtree(shared)  # the project no longer needs it
    Plant.from_spec(project / "flowsheet.yaml")


def test_a_broken_chain_is_refused_and_nothing_is_written(tmp_path):
    top = _chain(tmp_path / "elsewhere", "base1.yaml")
    model = aquakin.load_model_from_file(top)
    p = _plant_of(model)
    spec = p.to_spec()
    (tmp_path / "elsewhere" / "base0.yaml").unlink()
    project = tmp_path / "project"
    with pytest.raises(SpecError, match=r"base0\.yaml', which does not exist"):
        aquakin.plant.write_spec(spec, project / "flowsheet.yaml", base_dir=tmp_path)
    assert not project.exists()


def test_an_in_memory_table_can_be_saved_twice(tmp_path):
    p = _dynamic_bsm1()
    first = p.to_spec(tmp_path / "flowsheet.yaml")
    assert p.to_spec(tmp_path / "flowsheet.yaml")["files"] == first["files"]


def test_a_file_model_may_not_take_a_shipped_name(tmp_path):
    path = tmp_path / "asm1.yaml"
    path.write_text("model:\n  name: asm1\n  extends: asm1\nparameters:\n  muH: {value: 5.0}\n")
    p = _plant_of(aquakin.load_model_from_file(path))
    with pytest.raises(SpecError, match="has the name of a shipped model"):
        p.to_spec()
    spec = {"format": 2, "models": {"asm1": {"source": str(path)}}, "units": {}}
    with pytest.raises(SpecError, match="'asm1' is the name of a shipped model"):
        Plant.from_spec(spec)


def test_an_unreadable_spec_file_is_a_spec_error(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text("units: [unclosed\n")
    with pytest.raises(SpecError, match="not a readable spec file"):
        Plant.from_spec(path)


def test_a_stream_may_not_share_an_influent_name():
    from aquakin.plant.errors import WiringError

    p = _bsm1()
    with pytest.raises(WiringError, match="is the name of an influent"):
        p.register_stream("feed", "clarifier.overflow")
    q = build_bsm1()
    q.register_stream("raw", "clarifier.overflow")
    with pytest.raises(WiringError, match="is already the name of a stream"):
        q.add_influent("raw", InfluentSeries.constant(aquakin.load_model("asm1"), Q=1.0), to=q.influent_endpoint)


def _with_translator(spec, **change):
    import copy

    out = copy.deepcopy(spec)
    entry = next(c for c in out["connections"] if not isinstance(c, str))
    entry["translator"].update(change)
    return out


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"kind": "nope"}, "translator kind 'nope' is not one of"),
        ({"bogus": 1}, "'bogus' is not a setting of translator asm1_to_adm1"),
        ({"strict": 1}, "translator setting 'strict' has the wrong type"),
        ({"frlixs": "x"}, "translator setting 'frlixs' has the wrong type"),
        ({"fnaa": 0.12}, "'fnaa' is 0.12 here and 0.098 in the models"),
        ({"pH_adm": [7.0]}, "translator setting 'pH_adm' has the wrong type"),
    ],
)
def test_translator_settings_are_checked_by_type(change, message):
    spec = _two_model_plant().to_spec()
    with pytest.raises(SpecError, match=message):
        Plant.from_spec(_with_translator(spec, **change))
    # A whole number where a decimal is expected is the same setting.
    q = Plant.from_spec(_with_translator(spec, pH_adm=7))
    assert q.to_spec() == spec


def test_specs_that_name_things_wrongly_are_refused(tmp_path):
    with pytest.raises(SpecError, match="a spec must be a mapping"):
        Plant.from_spec([1, 2])
    model = tmp_path / "mine.yaml"
    model.write_text("model:\n  name: mine\n  extends: asm1\n")
    spec = {"format": 2, "models": {"yours": {"source": str(model)}}, "units": {}}
    with pytest.raises(SpecError, match="is named 'mine', not 'yours'"):
        Plant.from_spec(spec)
    model.write_text("model: [\n")
    spec = {"format": 2, "models": {"mine": {"source": str(model)}}, "units": {}}
    with pytest.raises(SpecError, match=r"models\.mine: "):
        Plant.from_spec(spec)
    good = _bsm1().to_spec()
    with pytest.raises(SpecError, match=r"streams\.bad name: stream name .bad name. must start"):
        Plant.from_spec(dict(good, streams={"bad name": "clarifier.overflow"}))


def test_seeds_a_spec_cannot_hold_are_refused():
    import dataclasses

    p = _two_model_plant()
    last = p.connections[-1]
    seed = last.initial_value
    for bad, message in (
        (
            Stream(Q=seed.Q, C=seed.C, model=seed.model, scalars={"org": 1.0}),
            r"seed scalars \['org'\] cannot be written",
        ),
        (
            Stream(Q=seed.Q, C=aquakin.load_model("adm1").default_concentrations(), model=aquakin.load_model("adm1")),
            "a seed in another model",
        ),
    ):
        p.connections[-1] = dataclasses.replace(last, initial_value=bad)
        with pytest.raises(SpecError, match=message):
            p.to_spec()


def test_influents_a_spec_cannot_hold_are_refused(tmp_path):
    from aquakin.plant import read_influent_table, write_influent_table

    p = build_bsm1()
    p.add_influent(
        "feed", InfluentSeries.constant(aquakin.load_model("asm1"), Q=float("inf"), **FEED), to=p.influent_endpoint
    )
    with pytest.raises(SpecError, match="holds a value that is not finite"):
        p.to_spec()

    table = write_influent_table(load_bsm1_influent("dry", aquakin.load_model("asm1")), tmp_path / "dry.csv")
    q = build_bsm1()
    q.add_influent("feed", read_influent_table(table, aquakin.load_model("asm1")), to=q.influent_endpoint)
    table.write_text(table.read_text().replace("\n0.0", "\n0.0", 1) + "\n")
    with pytest.raises(SpecError, match="has changed since influent 'feed' was read"):
        q.to_spec(tmp_path / "project" / "flowsheet.yaml")


def test_extends_chains_that_cannot_be_copied_are_refused(tmp_path):
    from aquakin.plant.spec import write_spec

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a.yaml").write_text("model:\n  name: a\n  extends: b.yaml\n")
    (outside / "b.yaml").write_text("model:\n  name: b\n  extends: a.yaml\n")
    spec = {"format": 2, "models": {"a": {"source": str(outside / "a.yaml")}}, "units": {}}
    with pytest.raises(SpecError, match="returns to"):
        write_spec(spec, tmp_path / "p1" / "flowsheet.yaml")

    # An extends: written inline cannot be rewritten in place.
    (outside / "c.yaml").write_text("model: {name: c, extends: d.yaml}\n")
    (outside / "d.yaml").write_text("model:\n  name: d\n  extends: asm1\n")
    spec = {"format": 2, "models": {"c": {"source": str(outside / "c.yaml")}}, "units": {}}
    with pytest.raises(SpecError, match="cannot find its one 'extends:' line"):
        write_spec(spec, tmp_path / "p2" / "flowsheet.yaml")

    # Two models whose different bases would land on one file.
    for folder, value in (("one", 4.0), ("two", 5.0)):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "base.yaml").write_text(
            f"model:\n  name: base\n  extends: asm1\nparameters:\n  muH: {{value: {value}}}\n"
        )
        (tmp_path / folder / f"m{folder}.yaml").write_text(
            f"model:\n  name: m{folder}\n  extends: base.yaml\n"
        )
    spec = {
        "format": 2,
        "models": {f"m{f}": {"source": str(tmp_path / f / f"m{f}.yaml")} for f in ("one", "two")},
        "units": {},
    }
    with pytest.raises(SpecError, match="two different files would be written"):
        write_spec(spec, tmp_path / "p3" / "flowsheet.yaml")
    assert not (tmp_path / "p3").exists()


def test_write_spec_refuses_what_it_cannot_write(tmp_path):
    from aquakin.plant.spec import write_spec

    spec = _bsm1().to_spec()
    with pytest.raises(SpecError, match=r"units\.tank1: "):
        write_spec(
            dict(spec, units={**spec["units"], "tank1": {"kind": "vat"}}), tmp_path / "a.yaml"
        )
    feed = {**spec["units"]["feed"], "Q": None, "composition": {}, "series": "missing.csv"}
    with pytest.raises(SpecError, match=r"units.feed.series: .*missing.csv does not exist"):
        write_spec(dict(spec, units={**spec["units"], "feed": feed}), tmp_path / "b.yaml")
    with pytest.raises(SpecError, match="a value a spec file cannot"):
        write_spec(dict(spec, layout={"tank1": [float("nan"), 0.0]}), tmp_path / "c.yaml")
    assert not list(tmp_path.iterdir())


def test_infinity_has_one_spelling_in_the_fingerprint():
    from aquakin.plant.spec import spec_fingerprint

    m = aquakin.load_model("asm1")
    p = Plant("store", time_unit="d")
    p.add_unit(aquakin.plant.StorageTank("store", m, 100.0))
    p.add_influent("feed", InfluentSeries.constant(m, Q=10.0, **FEED), to="store.in")
    spec = p.to_spec()
    store = spec["units"]["store"]
    assert store["output_flow_max"] == "inf"
    prints = {
        spec_fingerprint(
            dict(spec, units={**spec["units"], "store": {**store, "output_flow_max": v}})
        )
        for v in ("inf", "+inf", " INF", float("inf"))
    }
    assert len(prints) == 1


def test_tables_and_unknown_kinds_in_fingerprints_and_changes(tmp_path):
    from aquakin.plant.spec import spec_changes, spec_fingerprint, spec_inputs

    p = _dynamic_bsm1()
    p.to_spec(tmp_path / "flowsheet.yaml")
    inputs = spec_inputs(tmp_path / "flowsheet.yaml")
    assert set(inputs) >= {"flowsheet", "model:asm1", "table:feed"}
    table = tmp_path / "data" / "feed.csv"
    table.write_text(table.read_text() + "\n")
    assert spec_changes(tmp_path / "flowsheet.yaml") == ["data/feed.csv has changed"]
    table.unlink()
    assert spec_changes(tmp_path / "flowsheet.yaml") == ["data/feed.csv is missing"]
    with pytest.raises(SpecError, match=r"feed\.csv does not exist"):
        spec_fingerprint(tmp_path / "flowsheet.yaml")
    spec = load_spec_file(tmp_path / "flowsheet.yaml")
    with pytest.raises(SpecError, match=r"units\.tank1: "):
        spec_fingerprint(dict(spec, units={"tank1": {"kind": "vat"}}), base_dir=tmp_path)


def test_the_version_falls_back_to_the_release_outside_a_checkout(monkeypatch, tmp_path):
    import subprocess

    import aquakin.plant.spec as spec_module
    from aquakin import __version__

    def broken(*args, **kwargs):
        raise subprocess.SubprocessError("no git")

    monkeypatch.setattr(subprocess, "run", broken)
    assert spec_module.aquakin_version() == __version__
    monkeypatch.setattr(spec_module, "__file__", str(tmp_path / "a" / "b" / "spec.py"))
    assert spec_module.aquakin_version() == __version__


def test_model_files_that_cannot_be_found_or_read(tmp_path):
    from aquakin.plant.spec import spec_changes, spec_fingerprint, write_spec

    relative = {"format": 2, "models": {"mine": {"source": "models/mine.yaml"}}, "units": {}}
    with pytest.raises(SpecError, match="needs the spec to be read from a file"):
        Plant.from_spec(relative)
    with pytest.raises(SpecError, match=r"model file .*mine\.yaml does not exist"):
        spec_fingerprint(relative, base_dir=tmp_path)
    with pytest.raises(SpecError, match=r"models\.mine: model file .*does not exist"):
        write_spec(relative, tmp_path / "out" / "flowsheet.yaml", base_dir=tmp_path)
    (tmp_path / "bad.yaml").write_text("model: [\n")
    bad = {"format": 2, "models": {"bad": {"source": str(tmp_path / "bad.yaml")}}, "units": {}}
    with pytest.raises(SpecError, match="is not valid YAML"):
        write_spec(bad, tmp_path / "out" / "flowsheet.yaml")
    with pytest.raises(SpecError, match="model name 'bad name'"):
        write_spec(
            {"format": 2, "models": {"bad name": {"source": "shipped"}}}, tmp_path / "x.yaml"
        )
    # A model recorded without a fingerprint is not reported as changed.
    assert spec_changes({"format": 2, "models": {"asm1": {"source": "shipped"}}}) == []


def test_two_bases_with_one_file_name_are_both_copied(tmp_path):
    for folder, _base in (("a", "../b/base.yaml"), ("b", "../c/base.yaml"), ("c", "asm1")):
        (tmp_path / folder).mkdir()
    (tmp_path / "a" / "top.yaml").write_text("model:\n  name: top\n  extends: ../b/base.yaml\n")
    (tmp_path / "b" / "base.yaml").write_text(
        "model:\n  name: middle\n  extends: ../c/base.yaml\nparameters:\n  KS: {value: 12.0}\n"
    )
    (tmp_path / "c" / "base.yaml").write_text(
        "model:\n  name: bottom\n  extends: asm1\nparameters:\n  muH: {value: 5.0}\n"
    )
    p = Plant("tank", time_unit="d")
    m = aquakin.load_model_from_file(tmp_path / "a" / "top.yaml")
    p.add_unit(CSTRUnit("tank", m, 100.0, ["in"], conditions={"T": 293.15}))
    p.add_influent("feed", InfluentSeries.constant(m, Q=10.0, **FEED), to="tank.in")
    project = tmp_path / "project"
    p.to_spec(project / "flowsheet.yaml")
    assert "extends: base.yaml" in (project / "models" / "top.yaml").read_text()
    assert "extends: base_2.yaml" in (project / "models" / "base.yaml").read_text()
    q = Plant.from_spec(project / "flowsheet.yaml")
    np.testing.assert_array_equal(
        np.asarray(q.default_parameters()), np.asarray(p.default_parameters())
    )


def test_what_to_spec_cannot_write_is_refused(tmp_path):
    from aquakin.plant import HeatBalanceTemperature

    class MyTemperature(HeatBalanceTemperature):
        pass

    p = _bsm1()
    p.set_temperature_model(MyTemperature())
    with pytest.raises(
        SpecError,
        match=r"temperature model MyTemperature cannot be written in a spec; "
        r"a spec names one of \['algebraic', 'heat_balance'\]",
    ):
        p.to_spec()

    class MyTranslator(ASM1toADM1):
        pass

    q = Plant("custom", time_unit="d")
    q.add_unit(ADM1DigesterUnit("digester", aquakin.load_model("adm1"), 3400.0, conditions={"T": 308.15}))
    q.add_influent(
        "feed",
        InfluentSeries.constant(aquakin.load_model("asm1"), Q=100.0, **FEED),
        to="digester",
        translator=MyTranslator(aquakin.load_model("asm1"), aquakin.load_model("adm1")),
    )
    with pytest.raises(SpecError, match="translator MyTranslator cannot be written"):
        q.to_spec()


def test_a_subclass_of_identity_translator_is_refused_by_to_spec():
    from aquakin.plant import translators

    class Own(translators.IdentityTranslator):
        def translate(self, C, digester_pH=None):
            return 0.5 * C

    p = Plant("x", time_unit="d")
    asm1 = aquakin.load_model("asm1")
    for name in ("a", "b"):
        p.add_unit(CSTRUnit(name, asm1, 100.0, ["in"], conditions={"T": 293.15}))
    p.add_influent("f", asm1.influent({"SI": 30.0}, Q=100.0, T=293.15), to="a.in")
    p.connect("a", "b", translator=Own(asm1))
    with pytest.raises(SpecError, match="translator Own cannot be written"):
        p.to_spec()


def test_a_subclass_of_identity_translator_on_an_influent_is_refused_by_to_spec():
    from aquakin.plant import translators

    class Own(translators.IdentityTranslator):
        def translate(self, C, digester_pH=None):
            return 0.5 * C

    p = Plant("x", time_unit="d")
    asm1 = aquakin.load_model("asm1")
    p.add_unit(CSTRUnit("a", asm1, 100.0, ["in"], conditions={"T": 293.15}))
    p.add_influent(
        "f",
        asm1.influent({"SI": 30.0}, Q=100.0, T=293.15),
        to="a.in",
        translator=Own(asm1),
    )
    with pytest.raises(SpecError, match="translator Own cannot be written"):
        p.to_spec()


def test_an_influent_feeding_through_a_translator_round_trips():
    p = Plant("fed", time_unit="d")
    p.add_unit(ADM1DigesterUnit("digester", aquakin.load_model("adm1"), 3400.0, conditions={"T": 308.15}))
    p.add_influent(
        "feed",
        InfluentSeries.constant(aquakin.load_model("asm1"), Q=100.0, **FEED),
        to="digester",
        translator=ASM1toADM1(aquakin.load_model("asm1"), aquakin.load_model("adm1")),
    )
    _assert_same_plant(p, Plant.from_spec(p.to_spec()))


def test_translator_and_seed_helpers(monkeypatch):
    import aquakin.plant.spec as spec_module
    from aquakin.plant.catalog import same_kind as _same_kind
    from aquakin.plant.spec import _build_seed, _build_translator, _Seed

    class Refusing:
        def __init__(self, source_model, target_model, rate: float = 1.0):
            raise ValueError("these two models do not meet")

    monkeypatch.setattr(spec_module, "_translators", lambda: {"refusing": Refusing})
    with pytest.raises(SpecError, match="x: translator: these two models"):
        _build_translator({"kind": "refusing", "rate": 2}, aquakin.load_model("asm1"), aquakin.load_model("adm1"), "x")
    seed = _build_seed(_Seed(), aquakin.load_model("asm1"))
    np.testing.assert_array_equal(np.asarray(seed.C), np.asarray(aquakin.load_model("asm1").default_concentrations()))
    assert _same_kind(None, "text") and not _same_kind(None, [1])
    assert not _same_kind(1.0, float("inf"))


def test_a_failed_write_leaves_no_temporary_file(tmp_path, monkeypatch):
    import os

    import aquakin.utils.result_files as result_files

    def broken(src, dst):
        raise OSError("disk full")

    # write_spec replaces the file through the shared atomic writer.
    monkeypatch.setattr(result_files.os, "replace", broken)
    with pytest.raises(OSError, match="disk full"):
        _bsm1().to_spec(tmp_path / "flowsheet.yaml")
    assert os.listdir(tmp_path) == []


def test_small_spec_helpers_on_their_edges(tmp_path):
    import dataclasses

    from aquakin.plant.catalog import same_kind as _same_kind
    from aquakin.plant.spec import (
        _canonical_endpoint,
        _extends_of,
        _translator_spec,
        spec_changes,
    )

    # A model file that is not a mapping extends nothing.
    assert _extends_of("- a\n- b\n", "list.yaml") is None
    # A bare endpoint of a unit with several ports keeps the port open.
    ports = {"split": (["in"], ["a", "b"])}
    assert _canonical_endpoint("split", ports, "output") == "split."
    assert _canonical_endpoint("split", ports, "input") == "split.in"
    assert _same_kind("text", "other") and not _same_kind("text", 1)

    t = ASM1toADM1(aquakin.load_model("asm1"), aquakin.load_model("adm1"))
    odd = dataclasses.replace(t)
    object.__setattr__(odd, "frlixs", [[0.1]])
    with pytest.raises(SpecError, match="translator setting 'frlixs' has no plain form"):
        _translator_spec(odd, "here")

    # A label for a unit the plant no longer has is not written.
    p = _bsm1()
    p.labels["ghost"] = "Gone"
    assert "ghost" not in p.to_spec()["units"]

    # A table that is still as recorded is not reported.
    q = _dynamic_bsm1()
    q.to_spec(tmp_path / "flowsheet.yaml")
    assert spec_changes(tmp_path / "flowsheet.yaml") == []


def test_influent_tables_that_cannot_be_read(tmp_path):
    from aquakin.plant import read_influent_table

    with pytest.raises(FileNotFoundError, match="Influent table not found"):
        read_influent_table(tmp_path / "missing.csv", aquakin.load_model("asm1"))
    (tmp_path / "noflow.csv").write_text("t,SS\n0,1\n1,1\n")
    with pytest.raises(ValueError, match="has no 'Q' column"):
        read_influent_table(tmp_path / "noflow.csv", aquakin.load_model("asm1"))


def test_a_model_file_read_with_another_activity_model_is_not_a_plain_file_model():
    from importlib.resources import files

    path = files("aquakin.models") / "adm1.yaml"
    m = aquakin.load_model_from_file(str(path), activity_model="davies")
    assert getattr(m, "_aquakin_source", None) is None


# -- a sequencing batch reactor: its phases and settling model ----------------


_SBR_SOLIDS = ["XI", "XS", "XB_H", "XB_A", "XP", "XND"]


def _sbr_plant(settling):
    """One batch-fed SBR on a fill-only feed (its last-but-one phase not mixed
    explicitly)."""
    from aquakin.plant import SBRPhase, SBRUnit
    from aquakin.plant.influent import InfluentExpression

    phases = [
        SBRPhase("fill", 0.10, feed=True),
        SBRPhase("react", 0.30, kla=240.0),
        SBRPhase("settle", 0.10, settle=True),
        SBRPhase("decant", 0.10, decant=True, mixed=False),
        SBRPhase("idle", 0.05),
    ]
    sbr = SBRUnit(
        "sbr",
        aquakin.load_model("asm1"),
        phases,
        full_volume=1000.0,
        feed_flow=5000.0,
        decant_flow=5000.0,
        settling=settling,
        particulate_species=_SBR_SOLIDS,
        initial_fraction=0.5,
        conditions={"T": 293.15},
        feed="batch",
    )
    p = Plant("sbr_plant", time_unit="d")
    p.add_unit(sbr)
    feed = InfluentExpression(
        aquakin.load_model("asm1"),
        Q="5000*(1 - step(mod(t, 0.65) - 0.1))",
        composition={"SS": 200.0, "SNH": 40.0, "XS": 150.0, "XB_H": 50.0},
    )
    p.add_influent("feed", feed, to="sbr.feed")
    return p


def _settling_arguments(settling) -> dict:
    return {f: getattr(settling, f) for f in ("v_settle", "area", "remix_rate", "n_layers")
            if hasattr(settling, f)}  # fmt: skip


_INTERFACE = {"kind": "interface", "v_settle": 400.0, "area": 200.0, "remix_rate": 1000.0,
              "max_thickening": 3.0}
_LAYERED = {"kind": "layered", "n_layers": 3, "v_settle": 50.0, "area": 20.0, "remix_rate": 1000.0}


@pytest.mark.parametrize("written", [_INTERFACE, _LAYERED], ids=["interface", "layered"])
def test_an_sbr_round_trips_through_a_spec_file(tmp_path, written):
    """Its phases are written as mappings of every SBRPhase field, its settling
    model as its kind and every argument, and the plant read back is the same."""
    from aquakin.plant import InterfaceSettling, LayeredSettling

    cls = {"interface": InterfaceSettling, "layered": LayeredSettling}[written["kind"]]
    p = _sbr_plant(cls(**{k: v for k, v in written.items() if k != "kind"}))
    path = tmp_path / "flowsheet.yaml"
    p.to_spec(path)
    unit = yaml.safe_load(path.read_text())["units"]["sbr"]
    assert unit["phases"][0] == {
        "name": "fill",
        "duration": 0.1,
        "feed": True,
        "decant": False,
        "waste": False,
        "kla": 0.0,
        "settle": False,
        "mixed": None,
    }
    assert unit["phases"][3]["mixed"] is False
    assert unit["settling"] == written

    q = Plant.from_spec(path)
    _assert_same_plant(p, q)
    a, b = p.units["sbr"], q.units["sbr"]
    assert tuple(b.phases) == tuple(a.phases)
    assert type(b.settling) is cls
    assert _settling_arguments(b.settling) == _settling_arguments(a.settling)


def test_an_sbr_read_from_a_spec_file_solves_bit_identically(
    tmp_path, sbr_model, make_small_sbr_plant
):
    """A whole cycle (fill, react, settle, decant, idle) of the plant and of the
    plant its spec file builds give the same states, bit for bit."""
    import jax.numpy as jnp

    p = make_small_sbr_plant()
    path = tmp_path / "flowsheet.yaml"
    p.to_spec(path)
    q = Plant.from_spec(path)
    t = jnp.linspace(0.0, 27.0, 28)
    # Solved at rtol=1e-9 so the volumes below are the integrator's to well
    # inside approx's 1e-6: at the default rtol=1e-6 the peak is 100.00008
    # (7.8e-7 relative, about 0.8 rtol), so any change to the step sequence
    # could fail the check; at 1e-9 it is 100.00000004 (4e-10 relative).
    a = p.solve(t_span=(0.0, 27.0), t_eval=t, rtol=1e-9)
    b = q.solve(t_span=(0.0, 27.0), t_eval=t, rtol=1e-9)
    np.testing.assert_array_equal(np.asarray(b.state), np.asarray(a.state))
    # The tank filled to 100 m3 and was decanted back: the solve did something.
    volume = np.asarray(a.unit_state("sbr")[:, sbr_model.n_species])
    assert volume.max() == pytest.approx(100.0) and volume[-1] == pytest.approx(50.0)


@pytest.mark.parametrize("feed", ["batch", "continuous", "storage"])
def test_each_sbr_feed_mode_round_trips_through_a_spec(make_small_sbr_plant, feed):
    """The feed mode and the holding volume's settings are written, and the plant
    read back has the same spec, fingerprint, initial state and right-hand side;
    the three modes are three different plants."""
    from aquakin.plant.spec import spec_fingerprint

    settings = {"storage_initial_fraction": 0.75} if feed == "storage" else {}
    p = make_small_sbr_plant(feed, **settings)
    spec = p.to_spec()
    unit = spec["units"]["sbr"]
    assert unit["feed"] == feed
    assert unit["feed_flow"] == (None if feed == "continuous" else 10.0)
    assert unit["storage_volume"] == (60.0 if feed == "storage" else None)
    assert unit["storage_initial_fraction"] == (0.75 if feed == "storage" else 0.5)
    q = Plant.from_spec(spec)
    _assert_same_plant(p, q)
    assert q.units["sbr"].output_ports == p.units["sbr"].output_ports
    others = {f: spec_fingerprint(make_small_sbr_plant(f).to_spec()) for f in
              ("batch", "continuous", "storage") if f != feed}  # fmt: skip
    assert spec_fingerprint(q.to_spec()) not in others.values()


def test_an_sbr_spec_without_a_feed_mode_is_refused_naming_the_modes(make_small_sbr_plant):
    """A spec written before SBRs took a feed mode does not say how the tank is
    fed: reading it is refused, naming the three modes; giving one reads it."""
    spec = make_small_sbr_plant().to_spec()
    unit = {k: v for k, v in spec["units"]["sbr"].items() if k != "feed"}
    old = {**spec, "units": {**spec["units"], "sbr": unit}}
    with pytest.raises(
        SpecError,
        match=r"^units\.sbr: 'feed' is required: one of 'continuous', 'storage', "
        r"'batch'",
    ):
        Plant.from_spec(old)
    fixed = {**spec, "units": {**spec["units"], "sbr": {**unit, "feed": "batch"}}}
    assert Plant.from_spec(fixed).units["sbr"].feed == "batch"


def test_an_sbr_spec_with_defaults_left_out_has_the_same_fingerprint():
    """Leaving out a phase field or a settling argument at its default is the
    same plant as writing it; changing one is not."""
    from aquakin.plant import InterfaceSettling
    from aquakin.plant.spec import spec_fingerprint

    spec = _sbr_plant(InterfaceSettling(v_settle=400.0, area=200.0)).to_spec()
    unit = spec["units"]["sbr"]
    defaults = {"feed": False, "decant": False, "waste": False, "kla": 0.0, "settle": False, "mixed": None}
    short = [
        {k: v for k, v in phase.items() if k not in defaults or v != defaults[k]}
        for phase in unit["phases"]
    ]
    assert short[1] == {"name": "react", "duration": 0.3, "kla": 240.0}
    assert short[3] == {"name": "decant", "duration": 0.1, "decant": True, "mixed": False}
    terse = {**unit, "phases": short, "settling": {"kind": "interface", "v_settle": 400, "area": 200}}
    base = spec_fingerprint(spec)
    assert spec_fingerprint({**spec, "units": {**spec["units"], "sbr": terse}}) == base
    longer = [*short[:1], {**short[1], "duration": 0.31}, *short[2:]]
    changed = {**unit, "phases": longer}
    assert spec_fingerprint({**spec, "units": {**spec["units"], "sbr": changed}}) != base


@pytest.mark.parametrize(
    ("phases", "settling", "message"),
    [
        ([{"name": "fill", "duration": 0.1, "kLa": 2.0}], None,
         r"'kLa' is not a setting of 'phases' entry 1 \(fill\)\. Did you mean: kla\?"),
        ([{"name": "fill", "duration": "long"}], None,
         r"'phases' entry 1 \(fill\) setting 'duration' has the wrong type \('long'\)"),
        ([{"name": "fill", "duration": 0.1}, {"name": "react"}], None,
         r"'phases' entry 2 \(react\) setting 'duration' is required"),
        ([{"name": "fill", "duration": 0.1, "mixed": "yes"}], None,
         r"'phases' entry 1 \(fill\) setting 'mixed' has the wrong type"),
        ([{"duration": 0.1, "feed": 1}], None, r"'phases' entry 1 setting 'feed' has the wrong type"),
        ({"fill": 0.1}, None, r"'phases' must be a list, got dict"),
        (["fill"], None, r"'phases' entry 1 must be a mapping, got str"),
        (None, {"kind": "plug"}, r"'settling' kind 'plug' is not one of \['interface', 'layered'\]"),
        (None, ["interface"], r"'settling' must be a mapping, got list"),
        (None, {"kind": "layered", "n_layers": 3.5}, r"'settling' setting 'n_layers' has the wrong type"),
        (None, {"kind": "interface", "area": 2.0}, r"'settling' setting 'v_settle' is required"),
        (None, {"kind": "interface", "v_settle": 1, "area": 2, "_particulate_mask": [1]},
         r"'_particulate_mask' is not a setting of 'settling' interface"),
    ],
)  # fmt: skip
def test_an_sbr_spec_that_cannot_be_read_names_the_entry(phases, settling, message):
    from aquakin.plant import InterfaceSettling

    spec = _sbr_plant(InterfaceSettling(v_settle=400.0, area=200.0)).to_spec()
    unit = dict(spec["units"]["sbr"])
    if phases is not None:
        unit["phases"] = phases
    if settling is not None:
        unit["settling"] = settling
    with pytest.raises(SpecError, match=rf"^units\.sbr: {message}"):
        Plant.from_spec({**spec, "units": {**spec["units"], "sbr": unit}})


def test_sized_units_round_trip_with_their_sizes_as_parameters():
    """``size_parameters`` is written, and the rebuilt plant has the same size
    parameters, at the same values."""
    p = Plant("sized", time_unit="d")
    p.add_unit(build_unit("cstr", "tank", {**BUILDABLE["cstr"], "size_parameters": True}))
    p.add_unit(build_unit("cstr", "fixed", BUILDABLE["cstr"]))
    spec = p.to_spec()
    assert spec["units"]["tank"]["size_parameters"] is True
    assert spec["units"]["fixed"].get("size_parameters", False) is False
    q = Plant.from_spec(spec)
    assert q.units["tank"].size_parameters and not q.units["fixed"].size_parameters
    assert "tank.volume" in q.parameter_names() and "fixed.volume" not in q.parameter_names()
    assert q.parameter_names() == p.parameter_names()
    np.testing.assert_array_equal(
        np.asarray(q.default_parameters()), np.asarray(p.default_parameters())
    )
    assert q.to_spec() == spec


def test_a_written_spec_reads_as_written_by_hand(tmp_path):
    """Two units holding the same list are each written in full (no ``&id001``
    anchor and ``*id001`` alias), and an unset endpoint is left out rather than
    written ``null``; the file reads back to the same plant."""
    from aquakin.plant.spec import spec_fingerprint, write_spec

    ports = ["in"]
    spec = {
        "name": "p",
        "options": {"time_unit": "d"},
        "models": {"asm1": {"source": "shipped"}},
        "units": {
            u: {"kind": "cstr", "model": "asm1", "volume": 1.0, "input_port_names": ports,
                "conditions": {"T": 293.15}}
            for u in ("a", "b")
        },
        "connections": ["a.out -> b.in"],
    }
    path = tmp_path / "f.yaml"
    write_spec(spec, path)
    text = path.read_text()
    assert "&id" not in text and "*id" not in text
    assert text.count("input_port_names:\n    - in\n") == 2
    assert "endpoint" not in text
    assert "aeration: null" in text  # a unit keeps every setting, unset ones too
    back = load_spec_file(path)
    plant = Plant.from_spec(back, base_dir=tmp_path)
    assert plant.influent_endpoint is None and plant.effluent_endpoint is None
    with_nulls = {**back, "influent_endpoint": None, "effluent_endpoint": None}
    assert spec_fingerprint(back) == spec_fingerprint(with_nulls)

    spec["effluent_endpoint"] = "b.out"
    write_spec(spec, path)
    assert "effluent_endpoint: b.out\n" in path.read_text()
    assert Plant.from_spec(load_spec_file(path), base_dir=tmp_path).effluent_endpoint == "b.out"


def _bsm2_heat_balance(model):
    """BSM2 with a first-order heat balance in every finite-volume tank."""
    from aquakin.plant import HeatBalanceTemperature

    plant = build_bsm2(asm1_model=model, temperature_model=HeatBalanceTemperature())
    plant.add_influent(
        "influent",
        bsm2_constant_influent(model, T=BSM2_CONSTANT_INFLUENT_T),
        to=plant.influent_endpoint,
    )
    return plant


def test_a_heat_balance_temperature_model_round_trips(tmp_path, bsm2_project_asm1):
    from aquakin.plant import HeatBalanceTemperature

    p = _bsm2_heat_balance(bsm2_project_asm1)
    spec = p.to_spec()
    assert spec["options"]["temperature_model"] == "heat_balance"
    q = Plant.from_spec(spec)
    assert type(q.temperature_model) is HeatBalanceTemperature
    # The temperature block is part of the state, so equal states and
    # derivatives mean the same heat balance.
    _assert_same_plant(p, q)
    p.to_spec(tmp_path / "flowsheet.yaml")
    text = (tmp_path / "flowsheet.yaml").read_text()
    assert "temperature_model: heat_balance" in text
    # Read from the file, the model is the copy beside it, so compare the plants.
    r = Plant.from_spec(tmp_path / "flowsheet.yaml")
    assert type(r.temperature_model) is HeatBalanceTemperature
    y = p.initial_state()
    np.testing.assert_array_equal(np.asarray(r.initial_state()), np.asarray(y))
    np.testing.assert_array_equal(np.asarray(r.derivative(y)), np.asarray(p.derivative(y)))


def test_the_temperature_model_is_in_the_fingerprint_but_its_default_is_not():
    """A flowsheet written before plants could name a temperature model keeps its
    fingerprint; choosing the heat balance changes it."""
    from aquakin.plant import spec_fingerprint

    spec = _bsm1().to_spec()
    before = {**spec, "options": {k: v for k, v in spec["options"].items() if k != "temperature_model"}}
    heat = {**spec, "options": {**spec["options"], "temperature_model": "heat_balance"}}
    assert spec_fingerprint(before) == spec_fingerprint(spec)
    assert spec_fingerprint(heat) != spec_fingerprint(spec)
    assert type(Plant.from_spec(before).temperature_model).__name__ == "AlgebraicTemperature"


def test_an_unknown_temperature_model_is_refused():
    spec = _bsm1().to_spec()
    spec["options"]["temperature_model"] = "isothermal"
    with pytest.raises(SpecError, match=r"options\.temperature_model"):
        Plant.from_spec(spec)


@pytest.mark.slow
def test_a_heat_balance_bsm2_from_its_spec_runs_as_built(bsm2_project_asm1):
    """The rebuilt plant reaches the same steady state and follows the same
    short dynamic run from it."""
    import jax.numpy as jnp

    p = _bsm2_heat_balance(bsm2_project_asm1)
    q = Plant.from_spec(p.to_spec())
    ss_p, ss_q = p.steady_state(), q.steady_state()
    np.testing.assert_allclose(np.asarray(ss_q.state), np.asarray(ss_p.state), rtol=1e-10, atol=1e-10)
    t_eval = jnp.linspace(0.0, 0.25, 6)
    sol_p = p.solve(t_span=(0.0, 0.25), t_eval=t_eval, y0=ss_p.state)
    sol_q = q.solve(t_span=(0.0, 0.25), t_eval=t_eval, y0=ss_q.state)
    np.testing.assert_allclose(np.asarray(sol_q.state), np.asarray(sol_p.state), rtol=1e-10, atol=1e-10)


def _small_spec(**changes):
    """A feed into one tank, as plain data; ``changes`` replace top-level keys."""
    spec = {
        "format": 2,
        "models": {"asm1": {"source": "shipped"}},
        "units": {
            "feed": {"kind": "influent", "model": "asm1", "Q": 100.0, "composition": {"SS": 50}},
            "tank": {
                "kind": "cstr",
                "model": "asm1",
                "volume": 1000.0,
                "input_port_names": ["in"],
                "conditions": {"T": 293.15},
            },
        },
        "connections": ["feed -> tank.in"],
    }
    return spec | changes


def test_a_spec_file_that_repeats_a_key_is_refused(tmp_path):
    """A unit given twice, or a setting given twice, is refused rather than read
    as the last one (#1340)."""
    text = yaml.safe_dump(_small_spec(), sort_keys=False)
    path = tmp_path / "flowsheet.yaml"
    path.write_text(text.replace("    volume: 1000.0\n", "    volume: 1000.0\n    volume: 99.0\n"))
    with pytest.raises(SpecError, match="found duplicate key 'volume'"):
        Plant.from_spec(path)
    path.write_text(text + "units:\n  other: {kind: mixer}\n")
    with pytest.raises(SpecError, match="found duplicate key 'units'"):
        load_spec_file(path)


@pytest.mark.parametrize("text", ["root:x:0:0:root:/root:/bin/bash\n", "- a\n- b\n", ""])
def test_a_file_that_is_no_mapping_is_no_spec(tmp_path, text):
    """A file whose top level is text or a list is a SpecError, not data read as a
    flowsheet (#1346)."""
    path = tmp_path / "passwd"
    path.write_text(text)
    with pytest.raises(SpecError, match="is not a spec file: its top level is"):
        load_spec_file(path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"options": {"recycle_pases": 3}}, "options.recycle_pases: Extra inputs"),
        ({"connections": ["feed -> tank.in -> x.in"]}, r"connections\[0\]: write a connection"),
        ({"streams": {"effluent": 3}}, "streams.effluent: Input should be a valid string"),
        (
            {"connections": [{"from": "feed", "to": "tank.in", "translator": {"kind": "nope"}}]},
            r"connections\[0\]: .*nope",
        ),
    ],
)
def test_write_spec_refuses_a_spec_the_reader_would_refuse_and_keeps_the_file(
    tmp_path, change, message
):
    """Everything ``from_spec`` checks of the document is checked before the
    file is replaced (#1340), so a refused save leaves the previous spec."""
    from aquakin.plant.spec import write_spec

    path = tmp_path / "flowsheet.yaml"
    write_spec(_small_spec(), path)
    before = path.read_bytes()
    with pytest.raises(SpecError, match=message):
        write_spec(_small_spec(**change), path)
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir()) == ["flowsheet.yaml"]


def test_an_influent_composition_written_as_an_integer_is_the_same_plant():
    """``SS: 50`` and ``SS: 50.0`` give one fingerprint (#1340)."""
    from aquakin.plant.spec import spec_fingerprint

    as_int, as_float = _small_spec(), _small_spec()
    as_float["units"] = {**as_float["units"], "feed": {**as_float["units"]["feed"], "composition": {"SS": 50.0}}}
    assert spec_fingerprint(as_int) == spec_fingerprint(as_float)


def _with_unit(uid, entry, **changes):
    spec = _small_spec(**changes)
    return spec | {"units": {**spec["units"], uid: entry}}


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (_with_unit("ast", {"kind": "activated_sludge_tank", "model": "asm1"}), r"units\.ast: 'zones' is required"),
        (_with_unit("split", {"kind": "splitter", "model": "asm1"}), r"units\.split: 'output_port_ratios' is required"),
        (
            _with_unit("pump", {"kind": "setpoint_splitter", "model": "asm1", "remainder_port": "rest"}),
            r"units\.pump: 'output_port_flows' is required",
        ),
        (_small_spec(streams={"effluent": "nope.out"}), r"streams\.effluent: Unknown unit 'nope'"),
        (_small_spec(streams={"effluent": "tank.banana"}), r"streams\.effluent: Unit 'tank' has no source port 'banana'"),
        (_small_spec(streams={"raw": "feed.banana"}), r"streams\.raw: influent 'feed' has the one port 'out'"),
        (_small_spec(effluent_endpoint="nope.out"), "effluent_endpoint: Unknown unit 'nope'"),
        (_small_spec(influent_endpoint="tank.banana"), "influent_endpoint: Unit 'tank' has no destination port 'banana'"),
        (_small_spec(connections=["feed.banana -> tank.in"]), r"connections\[0\] .*influent 'feed' has the one port 'out', not 'banana'"),
        (_small_spec(options={"recycle_passes": 0}), "options: recycle_passes must be >= 1"),
        (_small_spec(format=2.0), "spec format 2.0 is not supported"),
        (
            _with_unit("tank", {**_small_spec()["units"]["tank"], "input_port_names": ["in", "in"]}),
            r"units\.tank: unit 'tank' names its input port 'in' more than once",
        ),
    ],
)  # fmt: skip
def test_the_spec_reader_fills_in_nothing_and_names_where(spec, message):
    """A setting the constructor requires is never taken from the editor's
    placement default, every endpoint must exist, and every refusal is a
    ``SpecError`` saying where (#1340)."""
    with pytest.raises(SpecError, match=message):
        Plant.from_spec(spec)


def test_the_spec_reader_names_streams_and_endpoints_that_exist():
    plant = Plant.from_spec(
        _small_spec(
            streams={"effluent": "tank.out", "raw": "feed.out"},
            influent_endpoint="tank.in",
            effluent_endpoint="tank",
        )
    )
    assert plant.list_streams() == {"effluent": "tank.out", "raw": "feed.out"}
    assert (plant.influent_endpoint, plant.effluent_endpoint) == ("tank.in", "tank")


def test_a_draft_series_sha256_is_read_as_the_writer_and_fingerprint_take_it(tmp_path):
    """A format-2 draft's ``series_sha256`` beside an influent's settings is
    dropped by the reader as by ``write_spec`` and ``spec_fingerprint`` (#1340)."""
    from aquakin.plant.spec import spec_fingerprint, write_spec

    draft = _small_spec()
    draft["units"] = {**draft["units"], "feed": {**draft["units"]["feed"], "series_sha256": "abc"}}
    plant = Plant.from_spec(draft)
    assert plant.to_spec() == Plant.from_spec(_small_spec()).to_spec()
    assert spec_fingerprint(draft) == spec_fingerprint(_small_spec())
    written = write_spec(draft, tmp_path / "flowsheet.yaml")
    assert "series_sha256" not in written["units"]["feed"]


def _aerated_tank_spec(aeration):
    """A one-tank ASM1 spec whose tank has ``aeration``."""
    return {
        "format": 2, "name": "tank", "models": {"asm1": {"source": "shipped"}},
        "options": {"time_unit": "d"},
        "units": {"tank": {"kind": "cstr", "model": "asm1", "volume": 1000.0,
                           "conditions": {"T": 288.15}, "aeration": aeration}},
        "connections": [],
    }


def test_an_aeration_with_defaults_left_out_has_the_same_fingerprint():
    """An aeration that gives only its ``kla`` is the same plant as the one
    ``to_spec`` writes back with every field (#1443): the first save keeps the
    fingerprint, so the studies of a hand-written flowsheet stay fresh. It used
    to move on the first save and only the second was a fixed point. Changing
    a field the file left out still moves it."""
    from aquakin.plant.spec import spec_fingerprint

    spec = _aerated_tank_spec({"kla": 120.0})
    saved = Plant.from_spec(spec).to_spec()
    assert len(saved["units"]["tank"]["aeration"]) > 1  # written with every field
    assert spec_fingerprint(saved) == spec_fingerprint(spec)
    assert spec_fingerprint(_aerated_tank_spec({"kla": 120.0, "alpha": 0.8})) != spec_fingerprint(spec)


def test_an_aeration_the_class_refuses_is_fingerprinted_as_written():
    """A draft's aeration ``Aeration`` refuses (a negative ``kla``) has no
    filled form; it is fingerprinted as written, so a draft still gets a
    fingerprint, and another value gives another one."""
    from aquakin.plant.spec import spec_fingerprint

    a, b = spec_fingerprint(_aerated_tank_spec({"kla": -1.0})), spec_fingerprint(_aerated_tank_spec({"kla": -2.0}))
    assert a != b
    assert a != spec_fingerprint(_aerated_tank_spec({"kla": 1.0}))
