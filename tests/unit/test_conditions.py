"""SpatialConditions, the OperatingConditions 0-D alias, and ``with_``."""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.core import conditions as _conditions
from aquakin.core import temperature as _temperature
from aquakin.core.conditions import OperatingConditions, SpatialConditions

# ----- OperatingConditions (0-D alias) ------------------------------------

def test_operating_conditions_is_single_location_spatial():
    oc = OperatingConditions(pH=7.5, T=293.15)
    assert isinstance(oc, SpatialConditions)
    assert oc.n_locations == 1
    assert float(oc.fields["pH"][0]) == 7.5
    assert float(oc.fields["T"][0]) == pytest.approx(293.15)
    # Scalar field values are stored as length-1 arrays.
    assert oc.fields["pH"].shape == (1,)


def test_operating_conditions_exported_at_top_level():
    assert aquakin.OperatingConditions is OperatingConditions


# ----- condition_defaults() scalar accessor -------------------------------

def test_condition_defaults_returns_scalar_dict():
    """The public scalar-dict counterpart to default_conditions() (the accessor
    that lets a plant builder seed a reactor's conditions= from the model's
    declared operating point, without reaching into the private
    _condition_defaults)."""
    net = aquakin.load_model("asm1")
    defaults = net.condition_defaults()
    assert isinstance(defaults, dict)
    # matches the SpatialConditions the model builds, field for field
    conds = net.default_conditions()
    assert set(defaults) == set(conds.fields)
    for name, value in defaults.items():
        assert float(conds.fields[name][0]) == pytest.approx(value)


def test_condition_defaults_is_a_copy():
    """Mutating the returned dict must not corrupt the model's stored defaults."""
    net = aquakin.load_model("asm1")
    d = net.condition_defaults()
    d["T"] = -999.0
    assert net.condition_defaults() != d  # the model's copy is untouched


def test_operating_conditions_validates_required():
    oc = OperatingConditions(pH=7.0)
    oc.validate_required(["pH"])
    with pytest.raises(ValueError, match=r"missing required fields: \['T'\]"):
        oc.validate_required(["pH", "T"])


def test_operating_conditions_works_in_reactor():
    """A reactor driven by OperatingConditions gives the same solution as one
    driven by the equivalent one-location SpatialConditions.uniform."""
    import numpy as np

    model = aquakin.load_model("ozone_bromate")
    fields = {"pH": 7.5, "OH_scavenging": 5.0e4}
    C0 = model.concentrations({"O3": 1.0e-4, "Br-": 1.0e-5})

    def solve(conditions):
        reactor = aquakin.BatchReactor(model, conditions)
        return np.asarray(reactor.solve(C0, t_span=(0.0, 600.0),
                                        t_eval=jnp.array([0.0, 600.0])).C)

    C = solve(OperatingConditions(**fields))
    # The ozone actually reacts (15% decays over the 600 s), so the comparison
    # is of a non-trivial solve.
    o3 = model.species_index["O3"]
    assert C[-1, o3] < 0.9 * C[0, o3]
    np.testing.assert_allclose(C, solve(SpatialConditions.uniform(**fields)),
                               rtol=1e-12, atol=0.0)


# ----- construction-time validation ---------------------------------------

def test_mismatched_field_lengths_rejected():
    """Every field must span the same number of locations; a length mismatch is a
    construction-time ValueError, not a silent broadcast."""
    with pytest.raises(ValueError, match="length"):
        SpatialConditions(fields={"pH": jnp.array([7.0, 7.1]),
                                  "T": jnp.array([293.15])})


def test_non_1d_field_rejected():
    """A condition field must be scalar (promoted to length-1) or 1-D; a 2-D array
    is rejected."""
    with pytest.raises(ValueError, match="1-D"):
        SpatialConditions(fields={"pH": jnp.ones((2, 2))})


def test_uniform_rejects_nonpositive_location_count():
    with pytest.raises(ValueError, match="n_locations"):
        SpatialConditions.uniform(0, pH=7.0)


def test_n_locations_zero_for_empty():
    assert SpatialConditions().n_locations == 0


def test_with_rejects_wrong_length_array_override():
    """A 1-D override is used as-is, so it must match the object's location count;
    a wrong length is caught when the merged object is re-validated."""
    sc = SpatialConditions.uniform(3, pH=7.0, T=293.15)
    with pytest.raises(ValueError, match="length"):
        sc.with_(T=jnp.array([280.0, 285.0]))


# ----- with_ ---------------------------------------------------------------

def test_with_overrides_field_and_leaves_original():
    base = SpatialConditions.uniform(pH=7.0, T=293.15)
    cold = base.with_(T=283.15)
    assert float(cold.fields["T"][0]) == pytest.approx(283.15)
    assert float(cold.fields["pH"][0]) == 7.0           # carried over
    assert float(base.fields["T"][0]) == pytest.approx(293.15)  # unchanged
    assert type(cold) is SpatialConditions


def test_with_rejects_an_undeclared_field():
    """``with_`` edits declared fields only: a name the object does not carry (a
    typo, or a condition the model never reads) raises, naming it and listing the
    declared fields, rather than adding a field nothing reads. Following the
    advice -- build the field set with ``uniform`` -- gives the intended value."""
    base = SpatialConditions.uniform(pH=7.0, T=293.15)
    with pytest.raises(ValueError, match=r"undeclared.*\['pHs'\].*\['T', 'pH'\].*Did you mean: pH"):
        base.with_(pHs=8.0)
    with pytest.raises(ValueError, match=r"undeclared.*\['DO'\]"):
        base.with_(T=283.15, DO=2.0)
    added = SpatialConditions.uniform(**{k: float(v[0]) for k, v in base.fields.items()}, DO=2.0)
    assert float(added.fields["DO"][0]) == 2.0
    assert float(added.fields["T"][0]) == pytest.approx(293.15)


def test_with_on_default_conditions():
    net = aquakin.load_model("asm1")
    cold = net.default_conditions().with_(T=283.15)
    assert float(cold.fields["T"][0]) == pytest.approx(283.15)


def test_with_broadcasts_scalar_and_accepts_array_for_multilocation():
    sc = SpatialConditions.uniform(3, pH=7.0, T=293.15)
    out = sc.with_(pH=8.0, T=jnp.array([280.0, 285.0, 290.0]))
    assert out.n_locations == 3
    assert jnp.allclose(out.fields["pH"], 8.0)          # scalar broadcast
    assert jnp.allclose(out.fields["T"], jnp.array([280.0, 285.0, 290.0]))


def test_with_on_operating_conditions_returns_single_location():
    oc = OperatingConditions(pH=7.5, T=293.15)
    out = oc.with_(pH=8.0)
    assert out.n_locations == 1
    assert float(out.fields["pH"][0]) == 8.0
    assert float(out.fields["T"][0]) == pytest.approx(293.15)


def test_condition_builders_are_ad_safe():
    """A *traced* condition value (a gradient w.r.t. an operating condition such
    as pH/T) must flow through the SpatialConditions builders instead of being
    float()-concretized -- which raised ConcretizationTypeError. Covers
    ``uniform``, ``with_`` and ``OperatingConditions``, including under jit."""
    import jax
    import numpy as np

    def field0(value, build):
        return build(value).fields["pH"][0]

    builders = {
        "uniform": lambda v: SpatialConditions.uniform(2, pH=v),
        "with_": lambda v: SpatialConditions.uniform(2, pH=7.0).with_(pH=v),
        "operating": lambda v: OperatingConditions(pH=v, T=293.15),
    }
    for name, build in builders.items():
        g = jax.grad(lambda v, build=build: field0(v, build))(jnp.asarray(7.5))
        assert np.isfinite(float(g)) and float(g) == pytest.approx(1.0), name
        # also composes under jit
        assert np.isfinite(float(jax.jit(jax.grad(lambda v, build=build: field0(v, build)))(
            jnp.asarray(7.5))))
        # value is unchanged for a concrete input
        assert float(build(8.0).fields["pH"][0]) == pytest.approx(8.0), name


def test_validate_required_refuses_a_field_the_model_does_not_declare():
    """A field no rate reads is refused, as `with_` refuses one (#1483)."""
    oc = OperatingConditions(T=293.15, Temp=283.15)
    with pytest.raises(ValueError, match=r"\['Temp'\] are not declared by the model"):
        oc.validate_required(["T"])


def test_reactor_refuses_a_state_derived_condition(adm1):
    """ADM1 derives pH from its state, overwriting a supplied pH, so a reactor
    given one is refused; without it the reactor holds exactly T (#1483)."""
    with pytest.raises(ValueError, match=r"\['pH'\] are not declared .* computes from its state"):
        aquakin.BatchReactor(adm1, OperatingConditions(T=308.15, pH=4.0))
    reactor = aquakin.BatchReactor(adm1, OperatingConditions(T=308.15))
    assert set(reactor.conditions.fields) == {"T"}
    assert float(reactor.conditions.fields["T"][0]) == 308.15


def test_reactor_refuses_a_misspelt_condition(asm1):
    with pytest.raises(ValueError, match=r"\['Temp'\] are not declared by the model, .* \['T'\]"):
        aquakin.BatchReactor(asm1, OperatingConditions(T=293.15, Temp=283.15))


# ----- a temperature on the other scale from the declared one (#1476) ------

def test_reactor_refuses_celsius_for_a_kelvin_model(asm1):
    """asm1 declares T in K: 15.0 would run every rate at theta ** (15 - 293.15),
    no reaction at all (#1476). Refused, and the value the message gives runs."""
    with pytest.raises(ValueError, match=r"BatchReactor: condition 'T' \(declared 'K'\) is in "
                       r"kelvin, but 15\.0 reads as Celsius; pass 288\.15 for 15 °C"):
        aquakin.BatchReactor(asm1, OperatingConditions(T=15.0))
    reactor = aquakin.BatchReactor(asm1, OperatingConditions(T=288.15))
    assert float(reactor.conditions.fields["T"][0]) == 288.15


def test_reactor_refuses_kelvin_for_a_celsius_model():
    """wats_sewer declares T in degC: 293.15 would scale its rates by about
    1e3 to 1e8 (#1476). Refused, naming the Celsius value to pass."""
    wats = aquakin.load_model("wats_sewer")
    given = {**wats.condition_defaults(), "T": 293.15}
    with pytest.raises(ValueError, match=r"is in Celsius, but 293\.15 reads as kelvin; pass 20 "):
        aquakin.BatchReactor(wats, OperatingConditions(**given))
    reactor = aquakin.BatchReactor(wats, OperatingConditions(**{**given, "T": 20.0}))
    assert float(reactor.conditions.fields["T"][0]) == 20.0


def test_dispersed_flow_reactor_refuses_a_temperature_on_the_other_scale(asm1):
    with pytest.raises(ValueError, match=r"DispersedFlowReactor: condition 'T' .* 15\.0 reads"):
        aquakin.DispersedFlowReactor(
            asm1,
            SpatialConditions.uniform(T=15.0),
            aquakin.AxialGeometry(1.0, 10),
            0.05,
            dispersion_number=0.1,
        )


def test_a_condition_without_a_declared_unit_is_not_checked():
    """A T declaring no unit keeps being read as given (an owner decision is
    pending for it), and a condition whose unit is not a temperature is skipped."""
    _conditions.refuse_conditions_on_other_scale({"T": "", "pH": "-"}, {"T": [15.0], "pH": [7.0]})


def test_every_location_is_checked_and_a_traced_value_is_passed():
    """One location on the other scale among several is refused; a value traced
    for a derivative cannot be read, so the check passes it (and the gradient of
    a function calling it is the function's own)."""
    import jax

    with pytest.raises(ValueError, match=r"but 20\.0 reads as Celsius"):
        _temperature.refuse_temperature_on_other_scale(jnp.array([293.15, 20.0]), "kelvin")

    def f(T):
        _temperature.refuse_temperature_on_other_scale(T, "kelvin")
        return 3.0 * T

    assert float(jax.grad(f)(15.0)) == 3.0


def test_plug_flow_reactor_refuses_a_temperature_on_the_other_scale(asm1):
    with pytest.raises(ValueError, match=r"PlugFlowReactor: condition 'T' .* 15\.0 reads as Celsius"):
        aquakin.PlugFlowReactor(asm1, SpatialConditions.uniform(T=15.0), 5, 1.0, 0.1)
    assert aquakin.PlugFlowReactor(asm1, SpatialConditions.uniform(T=288.15), 5, 1.0, 0.1).n_points == 5


def test_biofilm_reactor_refuses_a_temperature_on_the_other_scale(simple_model):
    def build(T):
        return aquakin.BiofilmReactor(
            simple_model,
            SpatialConditions.uniform(T=T),
            n_layers=4,
            thickness=1e-3,
            area_per_volume=100.0,
            diffusivity=1e-3,
            boundary_layer=1e-4,
        )

    with pytest.raises(ValueError, match=r"BiofilmReactor: condition 'T' .* 20\.0 reads as Celsius"):
        build(20.0)
    assert float(build(293.15).conditions.fields["T"][0]) == pytest.approx(293.15)


# ----- every route a reactor receives conditions by (#1591) -----------------


def test_a_batch_reactor_refuses_celsius_assigned_or_given_to_one_solve_and_its_advice_runs(simple_model):
    """``reactor.conditions = ...`` after construction and ``solve(conditions=...)``
    are checked as construction is; the value the message advises solves as a
    reactor built with it does."""
    reactor = aquakin.BatchReactor(simple_model, OperatingConditions(T=293.15))
    message = r"BatchReactor: condition 'T' \(declared 'K'\) is in kelvin, but 15\.0 reads as Celsius; pass 288\.15"
    with pytest.raises(ValueError, match=message):
        reactor.conditions = OperatingConditions(T=15.0)
    with pytest.raises(ValueError, match=message):
        reactor.solve(jnp.array([1.0, 0.0]), (0.0, 1.0), conditions=OperatingConditions(T=15.0))
    assert float(reactor.conditions.fields["T"][0]) == 293.15
    advised = reactor.solve(jnp.array([1.0, 0.0]), (0.0, 1.0), conditions=OperatingConditions(T=288.15))
    built = aquakin.BatchReactor(simple_model, OperatingConditions(T=288.15)).solve(jnp.array([1.0, 0.0]), (0.0, 1.0))
    assert jnp.array_equal(advised.C, built.C)
    reactor.conditions = OperatingConditions(T=288.15)
    assert float(reactor.conditions.fields["T"][0]) == 288.15


def _pfr(model, T):
    return aquakin.PlugFlowReactor(model, SpatialConditions.uniform(T=T), 5, 1.0, 0.1)


def _biofilm(model, T):
    return aquakin.BiofilmReactor(
        model, SpatialConditions.uniform(T=T), n_layers=4, thickness=1e-3,
        area_per_volume=100.0, diffusivity=1e-3, boundary_layer=1e-4,
    )


def _tanks(model, T):
    return aquakin.TanksInSeries(model, SpatialConditions.uniform(T=T), 3, 1.0, inlet={"A": 1.0})


@pytest.mark.parametrize(
    ("build", "name", "call"),
    [
        (_pfr, "PlugFlowReactor", lambda r, c: r.solve(jnp.array([1.0, 0.0]), conditions=c)),
        (_biofilm, "BiofilmReactor", lambda r, c: r.solve(jnp.array([1.0, 0.0]), (0.0, 1.0), conditions=c)),
        (_tanks, "TanksInSeries", lambda r, c: r.solve(jnp.zeros(2), (0.0, 1.0), conditions=c)),
    ],
)
def test_the_other_reactors_refuse_celsius_assigned_or_given_to_one_solve(simple_model, build, name, call):
    """The plug-flow, biofilm and axial-flow reactors check the same two routes."""
    reactor = build(simple_model, 293.15)
    message = rf"{name}: condition 'T' \(declared 'K'\) is in kelvin, but 15\.0 reads as Celsius"
    with pytest.raises(ValueError, match=message):
        call(reactor, SpatialConditions.uniform(T=15.0))
    with pytest.raises(ValueError, match=message):
        reactor.conditions = SpatialConditions.uniform(T=15.0)
    assert float(reactor.conditions.fields["T"][0]) == 293.15


def test_a_particle_track_refuses_a_celsius_temperature_and_its_advice_builds(simple_model):
    """Every sample of the track is checked, and the advised value builds."""
    t = jnp.array([0.0, 1.0, 2.0])
    with pytest.raises(ValueError, match=r"ParticleTrackReactor: condition 'T' .* 15\.0 reads as Celsius; pass 288\.15"):
        aquakin.ParticleTrackReactor(simple_model, aquakin.Track(t=t, fields={"T": jnp.array([293.15, 15.0, 293.15])}))
    track = aquakin.Track(t=t, fields={"T": jnp.array([293.15, 288.15, 293.15])})
    assert aquakin.ParticleTrackReactor(simple_model, track).track is track


def test_a_cfd_step_refuses_a_celsius_cell_and_its_advice_steps(simple_model):
    """One cell of three in Celsius is refused before the step; the advised value
    steps to the closed form (k = 0.1 1/s first-order decay of A over 1 s)."""
    cfd = aquakin.CFDReactor(simple_model)
    C = np.tile([1.0, 0.0], (3, 1))
    with pytest.raises(ValueError, match=r"CFDReactor\.step: condition 'T' .* 15\.0 reads as Celsius; pass 288\.15"):
        cfd.step(C, {"T": np.array([293.15, 15.0, 293.15])}, 1.0)
    out = cfd.step(C, {"T": np.array([293.15, 288.15, 293.15])}, 1.0)
    np.testing.assert_allclose(np.asarray(out)[:, 0], np.exp(-0.1), rtol=1e-5)
