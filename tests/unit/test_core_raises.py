"""Regression tests for validation ``raise`` paths in the core compile pipeline.

These cover the load-time / builder-time guards that reject a malformed model:
unknown species/parameter lookups on a :class:`CompiledModel`, bad rate- and
stoichiometry-expression references, malformed ``speciation:`` /
``precipitation:`` declarations, and the vectorized-kernel index lookups. Each
test triggers exactly one guard via the most natural API (a small YAML load, a
``CompiledModel`` method, or the derived-fn builder called directly).
"""

import re
import tempfile

import pytest

import aquakin
from aquakin.core.parser import parse_rate_expression
from aquakin.core.precedence import MAX_DEPTH
from aquakin.core.precipitation_plan import plan_precipitation
from aquakin.core.speciation import build_ph_derived_fn
from aquakin.core.vector_kernel import build_vectorized_rates
from aquakin.schema.model_spec import MineralIonSpec, MineralSpec, PrecipitationSpec


def _load_yaml(text: str):
    """Write ``text`` to a temp YAML file and load it as a model."""
    p = tempfile.mktemp(suffix=".yaml")
    with open(p, "w") as f:
        f.write(text)
    return aquakin.load_model_from_file(p)


_SPECIES_A = "species:\n  - {name: A, units: mol/L, default_concentration: 1.0}\n"


# --- CompiledModel public-method lookups (core/model.py) ---------------------


def test_concentrations_unknown_species_raises():
    model = aquakin.load_model("asm1")
    with pytest.raises(KeyError, match="Unknown species 'Zzz'"):
        model.concentrations({"Zzz": 1.0})


def test_concentrations_bad_base_raises():
    model = aquakin.load_model("asm1")
    with pytest.raises(ValueError, match="base must be 'defaults' or 'zero'"):
        model.concentrations(base="bogus")


def test_override_vector_non_dict_raises():
    model = aquakin.load_model("asm1")
    with pytest.raises(TypeError, match="overrides must be a dict"):
        model.concentrations([1.0, 2.0])


def test_units_of_unknown_species_raises():
    model = aquakin.load_model("asm1")
    with pytest.raises(KeyError, match="Unknown species 'Zzz'"):
        model.units_of("Zzz")


def test_description_of_unknown_species_raises():
    model = aquakin.load_model("asm1")
    with pytest.raises(KeyError, match="Unknown species 'Zzz'"):
        model.description_of("Zzz")


def test_precipitation_equilibrium_without_block_raises():
    # asm1 declares no precipitation: block, so the equilibrium projection has
    # no equilibrium-mode mineral to solve for.
    model = aquakin.load_model("asm1")
    with pytest.raises(ValueError, match="requires a precipitation: block"):
        model.precipitation_equilibrium()


# --- compile-time reference validation (core/model.py) -----------------------


def test_rate_expression_undeclared_species_raises():
    with pytest.raises(KeyError, match="undeclared species 'Zzz'"):
        _load_yaml(
            "model: {name: b, description: d}\n"
            + _SPECIES_A
            + """conditions: []
reactions:
  - name: R
    rate: "k * [A] * [Zzz]"
    parameters: {k: {value: 0.1}}
    stoichiometry: {A: -1}
"""
        )


def test_rate_expression_undeclared_condition_raises():
    with pytest.raises(KeyError, match="undeclared condition 'Tzz'"):
        _load_yaml(
            "model: {name: b, description: d}\n"
            + _SPECIES_A
            + """conditions: []
reactions:
  - name: R
    rate: "k * [A] * {Tzz}"
    parameters: {k: {value: 0.1}}
    stoichiometry: {A: -1}
"""
        )


def test_rate_expression_unresolved_parameter_raises():
    with pytest.raises(KeyError, match="kbogus"):
        _load_yaml(
            "model: {name: b, description: d}\n"
            + _SPECIES_A
            + """conditions: []
reactions:
  - name: R
    rate: "kbogus * [A]"
    parameters: {k: {value: 0.1}}
    stoichiometry: {A: -1}
"""
        )


# --- "Did you mean?" close-match hinting (hints.did_you_mean consistency) -----

_TWO_SPECIES = (
    "species:\n"
    "  - {name: Alpha, units: mol/L, default_concentration: 1.0}\n"
    "  - {name: Beta, units: mol/L, default_concentration: 1.0}\n"
)


def test_rate_expression_species_typo_hints_close_match():
    # A near-miss species name in a rate expression gets a close-match suggestion
    # (the grad-student authoring ergonomics), not a full sorted dump.
    with pytest.raises(KeyError, match=r"Did you mean: Alpha\?"):
        _load_yaml(
            "model: {name: b, description: d}\n"
            + _TWO_SPECIES
            + """conditions: []
reactions:
  - name: R
    rate: "k * [Alphaa]"
    parameters: {k: {value: 0.1}}
    stoichiometry: {Alpha: -1}
"""
        )


def test_rate_expression_condition_typo_hints_close_match():
    with pytest.raises(KeyError, match=r"Did you mean: Temp\?"):
        _load_yaml(
            "model: {name: b, description: d}\n"
            + _SPECIES_A
            + """conditions:
  - {name: Temp, default: 293.15}
reactions:
  - name: R
    rate: "k * [A] * {Tempp}"
    parameters: {k: {value: 0.1}}
    stoichiometry: {A: -1}
"""
        )


def test_stoichiometry_species_typo_hints_close_match():
    # Stoichiometry keys are validated in the Pydantic schema layer (raised as a
    # ValueError by the loader), not the core compile pass -- the hint is routed
    # there too, so the ergonomics are consistent across both layers.
    with pytest.raises(ValueError, match=r"Did you mean: Alpha\?"):
        _load_yaml(
            "model: {name: b, description: d}\n"
            + _TWO_SPECIES
            + """conditions: []
reactions:
  - name: R
    rate: "k * [Alpha]"
    parameters: {k: {value: 0.1}}
    stoichiometry: {Alphaa: -1}
"""
        )


def test_named_expression_undeclared_species_raises():
    # An expression no reaction consumes is still validated at compile time.
    with pytest.raises(KeyError, match=r"Named expression 'unused'.*undeclared species 'Zzz'"):
        _load_yaml(
            "model: {name: b, description: d}\n"
            + _SPECIES_A
            + """conditions: []
expressions:
  unused: "[Zzz] * 2"
reactions:
  - name: R
    rate: "k * [A]"
    parameters: {k: {value: 0.1}}
    stoichiometry: {A: -1}
"""
        )


def test_named_expression_unknown_condition_raises():
    with pytest.raises(
        ValueError, match=r"Named expression 'unused'.*unknown condition field 'Tzz'"
    ):
        _load_yaml(
            "model: {name: b, description: d}\n"
            + _SPECIES_A
            + """conditions: []
expressions:
  unused: "{Tzz} * 2"
reactions:
  - name: R
    rate: "k * [A]"
    parameters: {k: {value: 0.1}}
    stoichiometry: {A: -1}
"""
        )


def test_stoichiometry_expression_unresolved_parameter_raises():
    with pytest.raises(KeyError, match="bogusparam"):
        _load_yaml(
            "model: {name: b, description: d}\n"
            "species:\n"
            "  - {name: A, units: mol/L, default_concentration: 1.0}\n"
            "  - {name: B, units: mol/L, default_concentration: 0.0}\n"
            """conditions: []
reactions:
  - name: R
    rate: "k * [A]"
    parameters: {k: {value: 0.1}}
    stoichiometry: {A: -1, B: "bogusparam * 2"}
"""
        )


# --- vectorized kernel index lookups (core/vector_kernel.py) -----------------


def test_vector_kernel_undeclared_species_raises():
    ast = parse_rate_expression("[Zzz]")
    with pytest.raises(KeyError, match="Species 'Zzz' not declared"):
        build_vectorized_rates([ast], ["R"], {}, {})


def test_vector_kernel_unresolved_parameter_raises():
    ast = parse_rate_expression("kbogus")
    with pytest.raises(KeyError, match=r"Parameter 'kbogus'.*not found"):
        build_vectorized_rates([ast], ["R"], {}, {})


# --- speciation builder validation (core/speciation.py) ----------------------


def test_speciation_bad_temperature_units_raises():
    with pytest.raises(ValueError, match="temperature_units must be 'celsius' or 'kelvin'"):
        build_ph_derived_fn({"temperature_field": "T", "temperature_units": "fahrenheit"}, {"A": 0})


def test_speciation_unknown_totals_key_raises():
    with pytest.raises(ValueError, match="'totals' has unknown systems"):
        build_ph_derived_fn(
            {"temperature_field": "T", "totals": {"bogus": {"species": "A", "molar_mass": 1.0}}},
            {"A": 0},
        )


def test_speciation_undeclared_species_raises():
    with pytest.raises(KeyError, match="undeclared species 'Zzz'"):
        build_ph_derived_fn(
            {
                "temperature_field": "T",
                "totals": {"carbonate": {"species": "Zzz", "molar_mass": 1.0}},
            },
            {"A": 0},
        )


# --- precipitation plan validation (core/precipitation_plan.py) --------------
# The schema checks each ion's fraction, that an ion has a species unless it is
# a pH special, and that an equilibrium mineral has a solid (test_model_spec.py,
# test_precipitation_equilibrium.py). The plan checks what only the compiled
# state knows: that each species named is declared.


def _validated_block(**mineral):
    return PrecipitationSpec(minerals=[MineralSpec(**mineral)]).model_dump()


def test_precipitation_equilibrium_undeclared_solid_raises():
    block = _validated_block(
        name="m",
        mode="equilibrium",
        solid="Zzz",
        pKsp=1.0,
        ions=[MineralIonSpec(species="A", molar_mass=1.0, count=1, charge=1)],
    )
    with pytest.raises(KeyError, match="solid 'Zzz' is not a declared"):
        plan_precipitation(block, {"A": 0})


@pytest.mark.parametrize("mode, solid", [("kinetic", None), ("equilibrium", "A")])
def test_precipitation_undeclared_ion_species_raises(mode, solid):
    block = _validated_block(
        name="m",
        mode=mode,
        solid=solid,
        pKsp=1.0,
        ions=[MineralIonSpec(species="Zzz", molar_mass=1.0, count=1, charge=1)],
    )
    with pytest.raises(KeyError, match="undeclared species 'Zzz'"):
        plan_precipitation(block, {"A": 0})


# --- more compile-time reference validation (core/model.py) ------------------


def test_unparseable_named_expression_raises():
    # A malformed named-expression formula surfaces at compile with the
    # offending expression name, wrapping the parser error.
    with pytest.raises(ValueError, match="Failed to parse named expression 'bad'"):
        _load_yaml(
            "model: {name: b, description: d}\n"
            + _SPECIES_A
            + """conditions: []
expressions:
  bad: "1 +"
reactions:
  - name: R
    rate: "k * [A]"
    parameters: {k: {value: 0.1}}
    stoichiometry: {A: -1}
"""
        )


_DEEP = "(" * 3000 + "1" + ")" * 3000


@pytest.mark.parametrize(
    ("expressions", "coefficient", "what"),
    [
        (f'expressions:\n  deep: "{_DEEP}"\n', "-1", "named expression 'deep'"),
        ("", f'"-{_DEEP}"', "stoichiometric coefficient 'R'/'A'"),
    ],
    ids=["named expression", "stoichiometric coefficient"],
)
def test_a_too_deep_expression_is_a_parse_error_naming_where_it_is(expressions, coefficient, what):
    # A nesting deeper than Python's recursion limit raised a bare
    # RecursionError (#1344); the parser now refuses it past MAX_DEPTH as its
    # own error, so it is reported, like any unreadable expression, with the
    # place it was written.
    body = (
        "model: {name: b, description: d}\n"
        + _SPECIES_A
        + "conditions: []\n"
        + expressions
        + f"""reactions:
  - name: R
    rate: "k * [A]"
    parameters: {{k: {{value: 0.1}}}}
    stoichiometry: {{A: {coefficient}}}
"""
    )
    with pytest.raises(ValueError, match=f"Failed to parse {re.escape(what)}: .*nested too deeply"):
        _load_yaml(body)



def _chained_expressions(links: int, width: int, rate: str) -> str:
    """A model whose named expressions ``e0 .. e<links-1>`` each add ``width``
    terms: ``e0`` is a sum of ``width`` copies of ``[A]`` (a tree ``width``
    levels deep) and each later one adds ``width - 1`` more to the one before,
    so each is within ``MAX_DEPTH`` on its own while the chain inlines deeper."""
    terms = " + ".join(["[A]"] * (width - 1))
    lines = [f'  e0: "[A] + {terms}"']
    lines += [f'  e{i}: "e{i - 1} + {terms}"' for i in range(1, links)]
    return (
        "model: {name: b, description: d}\n"
        + _SPECIES_A
        + "conditions: []\nexpressions:\n"
        + "\n".join(lines)
        + f"""
reactions:
  - name: R
    rate: "{rate}"
    parameters: {{k: {{value: 0.1}}}}
    stoichiometry: {{A: -1}}
"""
    )


@pytest.mark.parametrize(
    ("links", "width", "rate", "what", "levels", "chain"),
    [
        # e0 is 40 levels, e1 79, e2 118: each parses, the chain does not fit.
        (3, 40, "k * [A]", "named expression 'e2'", "118", "e2 -> e1 -> e0"),
        # e0 fills the limit; the rate's product is one level more.
        (1, MAX_DEPTH, "k * e0", "rate expression of reaction 'R'", "101", "e0"),
    ],
    ids=["named expression", "rate"],
)
def test_a_chain_of_named_expressions_too_deep_once_inlined(links, width, rate, what, levels, chain):
    # Each expression was parsed within MAX_DEPTH, but inlining a chain built
    # a deeper tree; a long enough chain raised a bare RecursionError (#1375).
    message = (
        f"The {what} is nested too deeply once its named expressions are inlined: "
        f"{levels} levels, more than {MAX_DEPTH}, through {chain}. "
        "Shorten that chain of named expressions."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        _load_yaml(_chained_expressions(links, width, rate))


def test_a_shortened_chain_of_named_expressions_loads_and_evaluates():
    # The advice: shorten the chain. Two links of 40 terms inline to 79 + 1
    # levels, within MAX_DEPTH, and the rate is k * 79 [A].
    model = _load_yaml(_chained_expressions(2, 40, "k * e1"))
    import jax.numpy as jnp

    conditions = model.default_conditions().fields
    rate = model.rates(jnp.asarray([2.0]), model.default_parameters(), conditions, 0)
    assert float(rate[0]) == pytest.approx(0.1 * 79 * 2.0, rel=1e-12)

def test_unparseable_stoichiometry_expression_raises():
    # A malformed stoichiometric-coefficient expression (as opposed to an
    # unresolved parameter) is reported at compile with the reaction/species.
    with pytest.raises(ValueError, match="Failed to parse stoichiometric coefficient 'R'"):
        _load_yaml(
            "model: {name: b, description: d}\n"
            "species:\n"
            "  - {name: A, units: mol/L, default_concentration: 1.0}\n"
            "  - {name: B, units: mol/L, default_concentration: 0.0}\n"
            """conditions: []
reactions:
  - name: R
    rate: "k * [A]"
    parameters: {k: {value: 0.1}}
    stoichiometry: {A: -1, B: "k *"}
"""
        )


def test_speciation_reads_undeclared_condition_raises():
    # The speciation block's temperature_field must be a declared condition.
    with pytest.raises(ValueError, match="speciation block reads condition field"):
        _load_yaml(
            "model: {name: b, description: d}\n"
            + _SPECIES_A
            + """conditions: []
speciation:
  temperature_field: T
  totals:
    carbonate: {species: A, molar_mass: 12000}
reactions:
  - name: R
    rate: "k * [A]"
    parameters: {k: {value: 0.1}}
    stoichiometry: {A: -1}
"""
        )


def test_speciation_produces_declared_condition_raises():
    # A speciation-produced field (here pH) must not also be declared in
    # 'conditions:' -- it is computed, not supplied.
    with pytest.raises(ValueError, match="speciation produces condition field"):
        _load_yaml(
            "model: {name: b, description: d}\n"
            + _SPECIES_A
            + """conditions:
  - {name: T, default: 298.15}
  - {name: pH, default: 7.0}
speciation:
  field: pH
  temperature_field: T
  temperature_units: kelvin
  totals:
    carbonate: {species: A, molar_mass: 12000}
reactions:
  - name: R
    rate: "k * [A]"
    parameters: {k: {value: 0.1}}
    stoichiometry: {A: -1}
"""
        )


_PRECIP_MINERAL = """precipitation:
  pH_field: pH
  temperature_field: T
  temperature_units: kelvin
  minerals:
    - name: struvite
      pKsp: 13.26
      order: 1
      solid: X_str
      rate_constant: {value: 1.0, units: "1/d"}
      ions:
        - {species: S_Mg, molar_mass: 1000, count: 1, charge: 2}
"""

_PRECIP_SPECIES = (
    "species:\n"
    "  - {name: S_Mg, units: mol/L, default_concentration: 1.0}\n"
    "  - {name: X_str, units: mol/L, default_concentration: 0.0}\n"
)


def test_precipitation_reads_undeclared_condition_raises():
    # The precipitation block reads pH, which here is neither declared nor
    # produced by a speciation: block.
    with pytest.raises(ValueError, match=r"precipitation .* reads condition field"):
        _load_yaml(
            "model: {name: b, description: d}\n"
            + _PRECIP_SPECIES
            + "conditions:\n  - {name: T, default: 298.15}\n"
            + _PRECIP_MINERAL
        )


def test_precipitation_produces_declared_condition_raises():
    # A precipitation-produced field (SI_<name>) must not collide with a
    # declared condition.
    with pytest.raises(ValueError, match=r"precipitation .* produces field"):
        _load_yaml(
            "model: {name: b, description: d}\n" + _PRECIP_SPECIES + "conditions:\n"
            "  - {name: T, default: 298.15}\n"
            "  - {name: pH, default: 7.0}\n"
            "  - {name: SI_struvite, default: 0.0}\n" + _PRECIP_MINERAL
        )


# --- introspection / composition-metadata guards (core/introspect.py) --------


def test_check_nitrogen_without_composition_metadata_raises(simple_model):
    # A model with no per-species composition: metadata cannot be nitrogen-
    # balanced; the guard asks the user to declare it or pass composition=.
    model = simple_model
    with pytest.raises(ValueError, match="no composition metadata"):
        model.check_nitrogen()


def test_rates_refuse_a_state_params_or_location_the_model_cannot_read(simple_model):
    """JAX clamps an out-of-bounds gather, so a short ``C`` or ``params``, or a
    ``loc_idx`` past the conditions, returned numbers read from the wrong
    entries (``dCdt(C=[3.0])`` on a 2-species model gave ``[-0.3, 0.3]``)
    (#1341)."""
    import jax.numpy as jnp

    m = simple_model
    C, p, f = m.default_concentrations(), m.default_parameters(), m.default_conditions().fields
    with pytest.raises(ValueError, match=r"C has shape \(1,\), expected \(2,\)"):
        m.dCdt(jnp.asarray([3.0]), p, f, 0)
    with pytest.raises(ValueError, match=r"params has shape \(0,\), expected \(1,\)"):
        m.rates(C, jnp.zeros(0), f, 0)
    with pytest.raises(ValueError, match=r"params has shape \(1, 1\)"):
        m.rates(C, p[None, :], f, 0)
    with pytest.raises(ValueError, match="loc_idx 3 is outside the condition 'T', which has 1"):
        m.rates(C, p, f, 3)
    # A longer vector is a plant's whole parameter vector: the model reads its
    # own leading entries and nothing past them.
    longer = jnp.concatenate([p, jnp.asarray([9.0, 9.0])])
    assert jnp.array_equal(m.dCdt(C, longer, f, 0), m.dCdt(C, p, f, 0))
    assert jnp.array_equal(m.rates(C, p, f, -1), m.rates(C, p, f, 0))
    # A traced index cannot be checked, and is not: under jit it is a gather.
    import jax

    traced = jax.jit(lambda i: m.rates(C, p, f, i))(jnp.asarray(0))
    assert jnp.array_equal(traced, m.rates(C, p, f, 0))
