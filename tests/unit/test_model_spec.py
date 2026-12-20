"""Unit tests for the Pydantic model-file schema validators.

Each test triggers one specific ``raise`` in
:mod:`aquakin.schema.model_spec`, either through the public loader on a
malformed YAML written to ``tmp_path`` or by constructing the Pydantic model
directly.
"""


import pytest

import aquakin
from aquakin.schema.model_spec import (
    MineralIonSpec,
    MineralSpec,
    ModelSpec,
    ParameterSpec,
    PrecipitationSpec,
    PriorSpec,
    ReactionSpec,
    SpeciationSpec,
    SpeciesSpec,
    TemperatureCorrectionSpec,
)
from tests.helpers import write_yaml

# ----- SpeciesSpec.composition (lines 51, 53) ------------------------------


def test_empty_composition_quantity_name_raises():
    """A composition quantity keyed by the empty string is rejected."""
    with pytest.raises(ValueError, match="empty composition"):
        SpeciesSpec(name="A", composition={"": 1.0})


def test_non_finite_composition_value_raises():
    """A non-finite composition content value is rejected."""
    with pytest.raises(ValueError, match="must be finite"):
        SpeciesSpec(name="A", composition={"COD": float("inf")})


# ----- PriorSpec._validate (lines 95, 99, 101, 105) ------------------------


def test_prior_non_gaussian_dist_raises():
    """Only ``dist: gaussian`` is supported (line 95)."""
    with pytest.raises(ValueError, match="dist must be 'gaussian'"):
        PriorSpec(dist="uniform", mean=1.0, std=0.5)


def test_prior_declaring_both_mean_std_and_range_raises():
    """A prior must declare exactly one of {mean,std} or {range} (line 99)."""
    with pytest.raises(ValueError, match="exactly one of"):
        PriorSpec(mean=1.0, std=0.5, range=(0.0, 2.0))


def test_prior_declaring_neither_mean_std_nor_range_raises():
    """Declaring neither also trips the exactly-one check (line 99)."""
    with pytest.raises(ValueError, match="exactly one of"):
        PriorSpec()


def test_prior_non_positive_std_raises():
    """A prior std must be strictly positive (line 101)."""
    with pytest.raises(ValueError, match="prior std must be > 0"):
        PriorSpec(mean=1.0, std=0.0)


def test_prior_range_not_increasing_raises():
    """A prior range must satisfy low < high (line 105)."""
    with pytest.raises(ValueError, match="low < high"):
        PriorSpec(range=(2.0, 1.0))


# ----- ParameterSpec validators (lines 162, 170, 174, 176) -----------------


def test_parameter_bounds_low_above_high_raises():
    """Parameter bounds must satisfy low <= high (line 162)."""
    with pytest.raises(ValueError, match="bounds must satisfy low <= high"):
        ParameterSpec(value=0.5, bounds=(1.0, 0.1))


def test_parameter_unknown_transform_raises():
    """An unknown transform name is rejected (line 170)."""
    with pytest.raises(ValueError, match="transform must be one of"):
        ParameterSpec(value=0.5, transform="sqrt")


def test_parameter_positive_log_requires_positive_value_raises():
    """The positive_log transform requires value > 0 (line 174)."""
    with pytest.raises(ValueError, match="positive_log' requires value > 0"):
        ParameterSpec(value=0.0, transform="positive_log")


def test_parameter_logit_requires_unit_interval_value_raises():
    """The logit transform requires 0 < value < 1 (line 176)."""
    with pytest.raises(ValueError, match="logit' requires 0 < value < 1"):
        ParameterSpec(value=1.5, transform="logit")


# ----- ReactionSpec validators (lines 213, 222) ----------------------------


def test_reaction_empty_stoichiometry_raises():
    """A reaction with an empty stoichiometry is a no-op and rejected (line 213)."""
    with pytest.raises(ValueError, match="at least one species"):
        ReactionSpec(name="r1", rate="k", stoichiometry={})


def test_reaction_all_zero_stoichiometry_raises():
    """All-zero numeric stoichiometric coefficients contribute nothing (line 222)."""
    with pytest.raises(ValueError, match="all-zero stoichiometric"):
        ReactionSpec(name="r1", rate="k", stoichiometry={"A": 0.0, "B": 0.0})


# ----- SpeciationSpec._validate (lines 283, 289, 295, 300) -----------------


def test_speciation_bad_temperature_units_raises():
    """speciation.temperature_units must be celsius or kelvin (line 283)."""
    with pytest.raises(ValueError, match="temperature_units must be"):
        SpeciationSpec(temperature_units="fahrenheit")


def test_speciation_bad_activity_model_raises():
    """speciation.activity_model must be a known model (line 289)."""
    with pytest.raises(ValueError, match="activity_model must be one of"):
        SpeciationSpec(activity_model="bogus")


def test_speciation_unknown_total_system_raises():
    """A totals key outside the valid acid/base systems is rejected (line 295)."""
    with pytest.raises(ValueError, match="unknown systems"):
        SpeciationSpec(totals={"bogus": {"species": "S", "molar_mass": 1.0}})


def test_speciation_z_cation_mapping_bad_key_raises():
    """A z_cation_eq mapping must have exactly the key 'condition' (line 300)."""
    with pytest.raises(ValueError, match="exactly the key 'condition'"):
        SpeciationSpec(z_cation_eq={"foo": "bar"})


# ----- MineralSpec._validate_mode (lines 389, 417) -------------------------


def test_mineral_bad_mode_raises():
    """A mineral mode outside {kinetic, equilibrium} is rejected (line 389)."""
    with pytest.raises(ValueError, match="mode must be 'kinetic' or 'equilibrium'"):
        MineralSpec(
            name="m",
            pKsp=8.0,
            mode="bogus",
            ions=[MineralIonSpec(species="A", count=1, charge=1.0)],
        )


def test_equilibrium_mineral_with_rate_constant_raises():
    """An equilibrium-mode mineral takes no rate_constant (line 417)."""
    with pytest.raises(ValueError, match="takes no"):
        MineralSpec(
            name="m",
            pKsp=8.0,
            mode="equilibrium",
            solid="M_solid",
            rate_constant=ParameterSpec(value=1.0),
            ions=[MineralIonSpec(species="A", count=1, charge=1.0)],
        )


# ----- PrecipitationSpec._validate (lines 457, 463, 469, 480) --------------


def _kinetic_mineral(name="m", solid="M_solid", ions=None):
    """A minimal kinetic mineral with a solid + rate_constant."""
    if ions is None:
        ions = [MineralIonSpec(species="A", count=1, charge=1.0)]
    return MineralSpec(
        name=name,
        pKsp=8.0,
        solid=solid,
        rate_constant=ParameterSpec(value=1.0),
        ions=ions,
    )


def test_precipitation_bad_temperature_units_raises():
    """precipitation.temperature_units must be celsius or kelvin (line 457)."""
    with pytest.raises(ValueError, match="temperature_units must be"):
        PrecipitationSpec(temperature_units="rankine", minerals=[_kinetic_mineral()])


def test_precipitation_bad_activity_model_raises():
    """precipitation.activity_model must be a known model (line 463)."""
    with pytest.raises(ValueError, match="activity_model must be one of"):
        PrecipitationSpec(activity_model="bogus", minerals=[_kinetic_mineral()])


def test_precipitation_duplicate_mineral_names_raises():
    """Duplicate mineral names are rejected (line 469)."""
    with pytest.raises(ValueError, match="duplicate mineral names"):
        PrecipitationSpec(minerals=[_kinetic_mineral(name="dup"), _kinetic_mineral(name="dup")])


def test_precipitation_bad_ion_fraction_raises():
    """An unknown ion fraction is rejected (line 475)."""
    with pytest.raises(ValueError, match="fraction 'bogus' is"):
        PrecipitationSpec(
            minerals=[
                _kinetic_mineral(
                    ions=[MineralIonSpec(species="A", count=1, charge=1.0, fraction="bogus")]
                )
            ]
        )


def test_precipitation_ion_without_species_raises():
    """A non-special ion fraction with no species is rejected (line 480)."""
    with pytest.raises(ValueError, match="needs a 'species'"):
        PrecipitationSpec(
            minerals=[
                _kinetic_mineral(ions=[MineralIonSpec(count=1, charge=1.0, fraction="carbonate")])
            ]
        )


# ----- ModelSpec._check_consistency (lines 577, 584, 587) ------------------


def test_model_no_reactions_raises(tmp_path):
    """A model with no reactions (and no auto-derived precipitation) is rejected
    (line 577)."""
    p = write_yaml(
        tmp_path,
        """
        model: {name: bad}
        species:
          - {name: A, default_concentration: 1.0}
        reactions: []
        """,
    )
    with pytest.raises(ValueError, match="model has no reactions"):
        aquakin.load_model_from_file(p)


def test_model_duplicate_condition_names_raises():
    """Duplicate condition names are rejected (line 584)."""
    with pytest.raises(ValueError, match="Duplicate condition names"):
        ModelSpec(
            model={"name": "bad"},
            species=[{"name": "A", "default_concentration": 1.0}],
            conditions=[{"name": "T"}, {"name": "T"}],
            reactions=[{"name": "r1", "rate": "k", "stoichiometry": {"A": -1}}],
        )


def test_model_duplicate_reaction_names_raises():
    """Duplicate reaction names are rejected (line 587)."""
    with pytest.raises(ValueError, match="Duplicate reaction names"):
        ModelSpec(
            model={"name": "bad"},
            species=[{"name": "A", "default_concentration": 1.0}],
            reactions=[
                {"name": "r1", "rate": "k", "stoichiometry": {"A": -1}},
                {"name": "r1", "rate": "k", "stoichiometry": {"A": -1}},
            ],
        )


# ----- _synthesize_precipitation_reactions (lines 506, 512) ----------------


def test_precipitation_solid_not_declared_species_raises(tmp_path):
    """An auto-derived precipitation reaction whose solid is not a declared
    species is rejected (line 506)."""
    p = write_yaml(
        tmp_path,
        """
        model: {name: bad}
        species:
          - {name: A, default_concentration: 1.0}
        conditions:
          - {name: pH, default: 7.0}
          - {name: T, units: degC, default: 25.0}
        precipitation:
          minerals:
            - name: m
              pKsp: 8.0
              solid: M_solid
              rate_constant: {value: 1.0}
              ions:
                - {species: A, count: 1, charge: 1.0}
        """,
    )
    with pytest.raises(ValueError, match="is not a declared species"):
        aquakin.load_model_from_file(p)


def test_precipitation_ion_species_not_declared_raises(tmp_path):
    """An auto-derived precipitation reaction whose ion species is not declared
    is rejected (line 512)."""
    p = write_yaml(
        tmp_path,
        """
        model: {name: bad}
        species:
          - {name: M_solid, default_concentration: 0.0}
        conditions:
          - {name: pH, default: 7.0}
          - {name: T, units: degC, default: 25.0}
        precipitation:
          minerals:
            - name: m
              pKsp: 8.0
              solid: M_solid
              rate_constant: {value: 1.0}
              ions:
                - {species: A, count: 1, charge: 1.0}
        """,
    )
    with pytest.raises(ValueError, match="is not declared"):
        aquakin.load_model_from_file(p)


# ----- TemperatureCorrectionSpec._theta_positive (line 141) ----------------


def test_temperature_correction_non_positive_theta_raises():
    """A temperature correction theta must be strictly positive (line 141)."""
    with pytest.raises(ValueError, match="theta must be > 0"):
        TemperatureCorrectionSpec(theta=0.0, ref_T=293.15)


def test_temperature_correction_blank_theta_name_raises():
    """A theta given as a parameter name must name something: a blank string is
    refused, while a real name is accepted and kept."""
    with pytest.raises(ValueError, match="theta must be a number or a parameter name"):
        TemperatureCorrectionSpec(theta="  ", ref_T=293.15)
    assert TemperatureCorrectionSpec(theta="theta_mu", ref_T=293.15).theta == "theta_mu"


# ----- non-finite and boolean numbers (#1341) ------------------------------


_NOT_A_NUMBER = [
    (float("nan"), "finite number"),
    (float("inf"), "finite number"),
    (True, "got the boolean true"),
]


@pytest.mark.parametrize(("bad", "message"), _NOT_A_NUMBER)
@pytest.mark.parametrize(
    "build",
    [
        lambda v: ParameterSpec(value=v),
        lambda v: ParameterSpec(value=1.0, bounds=(0.0, v)),
        lambda v: SpeciesSpec(name="A", default_concentration=v),
        lambda v: ReactionSpec(name="r", rate="k", stoichiometry={"A": v}),
        lambda v: TemperatureCorrectionSpec(theta=v, ref_T=293.15),
        lambda v: TemperatureCorrectionSpec(theta=1.07, ref_T=v),
        lambda v: SpeciationSpec(z_cation_eq=v),
        lambda v: PriorSpec(mean=1.0, std=v),
        lambda v: MineralSpec(
            name="m", pKsp=v, ions=[MineralIonSpec(species="A", count=1, charge=1.0)]
        ),
    ],
    ids=[
        "value",
        "bounds",
        "default_concentration",
        "stoichiometry",
        "theta",
        "ref_T",
        "z_cation_eq",
        "prior_std",
        "pKsp",
    ],
)
def test_a_numeric_field_refuses_nan_inf_and_booleans(build, bad, message):
    """Every numeric field of the schema refuses ``.nan``, ``.inf`` and
    ``true``, which used to load and compile to NaN, inf or 1.0."""
    with pytest.raises(ValueError, match=message):
        build(bad)


def test_a_composition_content_refuses_a_boolean():
    with pytest.raises(ValueError, match="got the boolean true"):
        SpeciesSpec(name="A", composition={"COD": True})


def test_an_infinite_molar_mass_is_a_validation_error_not_an_overflow(tmp_path):
    """``molar_mass: .inf`` once raised ``OverflowError`` from the units audit;
    it is now refused by the schema, naming the field (#1341)."""
    p = write_yaml(
        tmp_path,
        """
        model: {name: m}
        species:
          - {name: A, units: g/m3, default_concentration: 1.0}
        conditions: [{name: T, units: degC, default: 20.0}]
        speciation:
          totals: {carbonate: {species: A, molar_mass: .inf}}
        reactions:
          - {name: r1, rate: "k * [A]", parameters: {k: {value: 1.0}}, stoichiometry: {A: -1}}
        """,
    )
    with pytest.raises(ValueError, match=r"molar_mass\n.*finite number"):
        aquakin.load_model_from_file(p)


def test_a_temperature_correction_on_an_undeclared_condition_is_refused_at_load(tmp_path):
    """The correction reads its condition on every rate evaluation; one the
    model does not declare is refused at load, naming it, instead of a bare
    ``KeyError`` from the first ``dCdt`` (#1341)."""
    p = write_yaml(
        tmp_path,
        """
        model: {name: m}
        species: [{name: A, default_concentration: 1.0}]
        conditions: [{name: T, units: K, default: 293.15}]
        reactions:
          - name: r1
            rate: "k * [A]"
            parameters:
              k: {value: 1.0, temperature: {theta: 1.07, ref_T: 293.15, condition: Tw}}
            stoichiometry: {A: -1}
        """,
    )
    with pytest.raises(ValueError, match=r"'r1.k' .* reading the condition 'Tw'.*Did you mean: T\?"):
        aquakin.load_model_from_file(p)


# ----- inconsistent declarations (#1344) -----------------------------------


@pytest.mark.parametrize(
    ("transform", "value", "bounds", "message"),
    [
        ("positive_log", 0.5, (-1.0, 1.0), "requires bounds above 0"),
        ("positive_log", 0.5, (0.0, 1.0), "requires bounds above 0"),
        ("logit", 0.5, (0.0, 5.0), r"must lie in \[0, 1\]"),
        ("logit", 0.5, (-0.1, 1.0), r"must lie in \[0, 1\]"),
    ],
)
def test_a_transform_refuses_bounds_outside_its_domain(transform, value, bounds, message):
    with pytest.raises(ValueError, match=message):
        ParameterSpec(value=value, bounds=bounds, transform=transform)


def test_a_transform_takes_bounds_inside_its_domain():
    assert ParameterSpec(value=0.5, bounds=(0.1, 1.0), transform="positive_log").bounds == (
        0.1,
        1.0,
    )
    assert ParameterSpec(value=0.5, bounds=(0.0, 1.0), transform="logit").bounds == (0.0, 1.0)


@pytest.mark.parametrize(
    "prior", [PriorSpec(mean=50.0, std=1.0), PriorSpec(range=(20.0, 30.0))], ids=["mean", "range"]
)
def test_a_prior_centred_outside_the_bounds_is_refused(prior):
    with pytest.raises(ValueError, match=r"prior is centred on \d+.0, outside .* bounds"):
        ParameterSpec(value=1.0, bounds=(0.0, 10.0), prior=prior)
    # On the bound itself it is reachable, and kept.
    assert ParameterSpec(value=1.0, bounds=(0.0, 50.0), prior=PriorSpec(mean=50.0, std=1.0)).prior


def test_a_mineral_listing_an_ion_twice_is_refused():
    ion = MineralIonSpec(species="Ca", count=1, charge=2.0)
    with pytest.raises(ValueError, match="mineral 'm' lists the ion 'Ca' twice"):
        MineralSpec(name="m", pKsp=8.0, ions=[ion, ion])
    proton = MineralIonSpec(count=1, charge=1.0, fraction="proton")
    with pytest.raises(ValueError, match="lists the ion 'proton' twice"):
        MineralSpec(name="m", pKsp=8.0, ions=[ion, proton, proton])


@pytest.mark.parametrize("name", ["", "a b]", "a b", "A]", "[A"])
def test_a_species_name_a_rate_expression_cannot_read_is_refused(name):
    """A species is read as ``[name]``; one the parser does not read back as
    itself, such as the empty name, could never be referenced (#1344)."""
    with pytest.raises(ValueError, match="cannot be written as '\\[name\\]'"):
        SpeciesSpec(name=name)


@pytest.mark.parametrize("name", ["A", "S_NH4", "NH4+", "SO4-2", "Br-", "X2"])
def test_a_species_name_with_a_charge_is_accepted(name):
    assert SpeciesSpec(name=name).name == name


def _two_reaction_model(model_params, first_name="R1", local="k"):
    return dict(
        model={"name": "t"},
        species=[{"name": "A", "default_concentration": 1.0}],
        parameters=model_params,
        reactions=[
            {
                "name": first_name,
                "rate": "k * [A]",
                "parameters": {local: {"value": 0.5}},
                "stoichiometry": {"A": -1},
            }
        ],
    )


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (_two_reaction_model({"R1.k": {"value": 100.0}}), "model-level parameter 'R1.k'"),
        (_two_reaction_model({}, first_name="R1.x"), "reaction 'R1.x'"),
        (_two_reaction_model({}, local="x.k"), "parameter of reaction 'R1' 'x.k'"),
    ],
    ids=["model-level", "reaction", "local"],
)
def test_a_dot_in_a_reaction_or_parameter_name_is_refused(data, message):
    """A model-level ``R1.k`` once shared the stored key of reaction ``R1``'s
    local ``k``, leaving the first value unreachable by name (#1344)."""
    with pytest.raises(ValueError, match=f"{message} contains '.'"):
        ModelSpec(**data)


_KELVIN_SPECIATION = """
model: {{name: sp}}
species:
  - {{name: A, default_concentration: 1.0e-3}}
conditions: [{{name: T, units: {T_units}, default: {T}}}]
speciation:
  temperature_field: T{units}
  totals: {{carbonate: {{species: A, molar_mass: 1.0}}}}
reactions:
  - name: r1
    rate: "k * [A] * {{pH}}"
    parameters: {{k: {{value: 1.0}}}}
    stoichiometry: {{A: -1}}
"""


def _sp_ph(tmp_path, T, units=""):
    import warnings as _w

    from aquakin.schema.model_spec import SpeciationUnitsWarning

    T_units = "K" if T > 200 else "degC"
    p = write_yaml(tmp_path, _KELVIN_SPECIATION.format(T=T, T_units=T_units, units=units))
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        m = aquakin.load_model_from_file(p)
    flagged = [str(w.message) for w in caught if issubclass(w.category, SpeciationUnitsWarning)]
    ph = float(m.derived_condition_fn(m.default_concentrations(), None, m.default_conditions().fields, 0)["pH"])
    return flagged, ph


def test_an_omitted_temperature_units_with_a_kelvin_default_warns_and_its_advice_works(tmp_path):
    """The Celsius default read a 293.15 condition as 566 K (#1344, owner's
    decision: warn, keep the default). Following the warning's advice gives
    the pH the Celsius spelling of the same temperature gives."""
    flagged, _ = _sp_ph(tmp_path, 293.15)
    assert len(flagged) == 1
    assert flagged[0].startswith("speciation: temperature_units is not given")
    assert "declares units 'K'. Write 'temperature_units: kelvin'" in flagged[0]
    advised, ph_kelvin = _sp_ph(tmp_path, 293.15, "\n  temperature_units: kelvin")
    celsius, ph_celsius = _sp_ph(tmp_path, 20.0)
    assert advised == [] and celsius == []
    assert ph_kelvin == pytest.approx(ph_celsius, rel=1e-12)


def test_a_temperature_units_written_as_celsius_on_a_kelvin_condition_is_refused(tmp_path):
    """Every temperature condition declares its unit (#1476), so a block's
    explicit scale that contradicts it is an error, not the author's choice."""
    with pytest.raises(ValueError, match=r"speciation: temperature_units is 'celsius', but condition 'T' declares units 'K'"):
        _sp_ph(tmp_path, 293.15, "\n  temperature_units: celsius")


def test_a_precipitation_block_omitting_temperature_units_warns_too():
    import warnings as _w

    from aquakin.schema.model_spec import SpeciationUnitsWarning

    data = dict(
        model={"name": "p"},
        species=[{"name": "Ca", "default_concentration": 1.0}, {"name": "X", "default_concentration": 1.0}],
        conditions=[{"name": "T", "units": "K", "default": 298.15}, {"name": "pH", "default": 7.0}],
        precipitation={
            "minerals": [
                {
                    "name": "m",
                    "pKsp": 8.0,
                    "solid": "X",
                    "rate_constant": {"value": 1.0},
                    "ions": [{"species": "Ca", "count": 1, "charge": 2.0}],
                }
            ]
        },
    )
    with pytest.warns(SpeciationUnitsWarning, match="^precipitation: temperature_units is not given"):
        ModelSpec(**data)
    with _w.catch_warnings():
        _w.simplefilter("error", SpeciationUnitsWarning)
        ModelSpec(**{**data, "precipitation": {**data["precipitation"], "temperature_units": "kelvin"}})


@pytest.mark.parametrize("n_iter", [1, 19])
def test_speciation_refuses_fewer_than_20_iterations(n_iter):
    """``n_iter: 1`` returned -6.5 for 1 mM HCl (true pH 3.0) with no sign it
    had not converged (#1341, owner's decision: at least 20)."""
    with pytest.raises(ValueError, match="greater than or equal to 20"):
        SpeciationSpec(n_iter=n_iter)
    assert SpeciationSpec(n_iter=20).n_iter == 20 and SpeciationSpec().n_iter == 40
