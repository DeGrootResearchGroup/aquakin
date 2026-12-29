"""``calibrate`` on each kind of reactor with each way of differentiating: the right rate
constant, or a refusal, never the fit of another reactor.

Every reactor makes its own data at a known constant, so a fit that left out its feed,
film or flow would come back with another one.
"""

import re

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import DifferentiationConfig, OptimizerConfig
from aquakin.integrate.biofilm import solves_a_batch
from aquakin.integrate.calibration.problem import conditions_read
from aquakin.integrate.reactor_parameters import parameter_model
from tests.helpers import per_day

K, NAME = 0.6, "A_to_B.k"
T_OBS = np.linspace(1.0, 8.0, 8)
METHODS = {
    "through_solve": (DifferentiationConfig(method="through_solve"), "lbfgsb"),
    "forward": (DifferentiationConfig(mode="forward", method="through_solve"), "gauss_newton"),
    "stable": (DifferentiationConfig(method="stable"), "lbfgsb"),
}


def _reactor(kind, model):
    conditions = model.default_conditions()
    if kind == "batch":
        return aquakin.BatchReactor(model, conditions)
    if kind == "biofilm":
        return aquakin.BiofilmReactor(
            model, conditions, **per_day(dict(
                n_layers=4, thickness=1e-4, area_per_volume=100.0, diffusivity=1e-9,
                boundary_layer=1e-4, feed=jnp.array([1.0, 0.0]), dilution_rate=0.5,
            )),
        )
    inlet = {"A": 1.0, "B": 0.0}
    if kind == "tanks":
        return aquakin.TanksInSeries(model, conditions, n_tanks=3, residence_time=4.0, inlet=inlet)
    return aquakin.DispersedFlowReactor(
        model, conditions, aquakin.AxialGeometry(1.0, 8), 0.5, dispersion_number=0.1, inlet=inlet
    )


def _params(reactor, k):
    """The reactor's parameters (its own, a dispersion number, among them) at the rate ``k``."""
    names = parameter_model(reactor)
    return names.default_parameters().at[names.param_index[NAME]].set(k)


def _fit(reactor, data, diff, optimizer):
    return aquakin.calibrate(
        reactor, jnp.array([1.0, 0.0]), data, T_OBS, [NAME],
        initial_params=_params(reactor, 0.3),
        observed_species=["A"], laplace=False, diff=diff,
        optimizer=OptimizerConfig(method=optimizer),
    )


@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("kind", ["batch", "biofilm", "tanks", "dispersed"])
def test_a_fit_gives_the_reactors_own_constant_or_refuses(simple_model, kind, method):
    reactor = _reactor(kind, simple_model)
    C0 = jnp.array([1.0, 0.0])
    data = reactor.solve(C0, (0.0, 8.0), jnp.asarray(T_OBS), params=_params(reactor, K)).C[:, 0]
    if kind != "batch":  # else a fit of a batch would find the constant too
        assert np.abs(np.asarray(data) - np.exp(-K * T_OBS)).max() > 0.1
    diff, optimizer = METHODS[method]
    if method == "stable" and kind != "batch":
        name = re.escape(type(reactor).__name__)
        named = 'leave diff out, which is .*method="through_solve"'
        with pytest.raises(ValueError, match=f"without the transport of a {name}; {named}"):
            _fit(reactor, data, diff, optimizer)
        return
    assert _fit(reactor, data, diff, optimizer).params_named[NAME] == pytest.approx(K, rel=1e-3)


@pytest.mark.parametrize("method", ["through_solve", "forward"])
def test_a_plug_flow_reactor_is_refused_with_what_to_fit_instead(simple_model, method):
    reactor = aquakin.PlugFlowReactor(
        simple_model, simple_model.default_conditions(), length=2.0, velocity=0.25, n_points=9
    )
    with pytest.raises(ValueError, match="fit a BatchReactor, with t_obs = position / velocity"):
        _fit(reactor, np.ones(8), *METHODS[method])
    # What the message says to do gives the profile's constant.
    profile = reactor.solve(jnp.array([1.0, 0.0]), params=_params(reactor, K))
    batch = _reactor("batch", simple_model)
    fit = aquakin.calibrate(
        batch, jnp.array([1.0, 0.0]), np.asarray(profile.C)[1:, 0],
        np.linspace(0.0, 2.0, 9)[1:] / 0.25, [NAME], initial_params=_params(batch, 0.3),
        observed_species=["A"], laplace=False, diff=METHODS[method][0],
        optimizer=OptimizerConfig(method=METHODS[method][1]),
    )
    assert fit.params_named[NAME] == pytest.approx(K, rel=1e-3)


def _plug_flow(model, temperatures):
    """2 m at 0.25 m/s, so a position is not its residence time; with its profile."""
    conditions = aquakin.SpatialConditions({"T": jnp.asarray(temperatures)})
    reactor = aquakin.PlugFlowReactor(model, conditions, length=2.0, velocity=0.25, n_points=9)
    profile = reactor.solve(jnp.array([1.0, 0.0]), params=_params(reactor, K))
    return reactor, np.asarray(profile.C)[1:, 0]


@pytest.mark.parametrize("n", [1, 9])
def test_the_stable_method_fits_uniform_plug_flow_in_residence_time(temperature_decay_model, n):
    # The rate is k T / 293.15, so these conditions count: 303.15 all along it.
    reactor, profile = _plug_flow(temperature_decay_model, np.full(n, 303.15))
    fit = _fit(reactor, profile, *METHODS["stable"])  # T_OBS is position / velocity
    assert fit.params_named[NAME] == pytest.approx(K, rel=1e-3)


def test_the_stable_method_refuses_plug_flow_whose_conditions_change(temperature_decay_model):
    warming = np.linspace(293.15, 393.15, 9)
    reactor, profile = _plug_flow(temperature_decay_model, warming)
    with pytest.raises(ValueError, match=r"\['T'\] change along this PlugFlowReactor"):
        _fit(reactor, profile, *METHODS["stable"])


def test_a_condition_no_rate_reads_may_change_along_plug_flow(simple_model):
    """``T`` is declared by this model and read by none of its rates."""
    reactor, profile = _plug_flow(simple_model, np.linspace(293.15, 393.15, 9))
    fit = _fit(reactor, profile, *METHODS["stable"])
    assert fit.params_named[NAME] == pytest.approx(K, rel=1e-3)


def test_the_conditions_a_reaction_term_depends_on(simple_model, temperature_decay_model):
    assert conditions_read(simple_model) == set()
    assert conditions_read(temperature_decay_model) == {"T"}
    # Through the temperature correction of its constants alone.
    asm1 = aquakin.load_model("asm1")
    assert not any(rate.condition_names() for rate in asm1.rate_asts)
    assert conditions_read(asm1) == {"T"}
    # A pH solved from the state takes the conditions in ways no rate names.
    adm1 = aquakin.load_model("adm1")
    assert adm1.derived_condition_fn is not None
    assert conditions_read(adm1) == set(adm1.conditions_required)


def _film(model, **settings):
    film = dict(n_layers=4, thickness=1e-4, area_per_volume=1000.0, diffusivity=1e-9,
                boundary_layer=1e-4)
    return aquakin.BiofilmReactor(
        model, model.default_conditions(), **per_day({**film, **settings})
    )


def test_the_stable_method_fits_a_film_that_solves_a_batch(simple_model):
    """No feed and nothing held: every layer reacts as the bulk does, so none diffuses."""
    reactor = _film(simple_model)
    assert solves_a_batch(reactor)
    data = reactor.solve(jnp.array([1.0, 0.0]), (0.0, 8.0), jnp.asarray(T_OBS),
                         params=_params(reactor, K)).C[:, 0]
    np.testing.assert_allclose(data, np.exp(-K * T_OBS), rtol=1e-4)
    assert _fit(reactor, data, *METHODS["stable"]).params_named[NAME] == pytest.approx(K, rel=1e-3)


@pytest.mark.parametrize(
    "settings",
    [
        dict(feed=jnp.array([1.0, 0.0]), dilution_rate=0.5),
        dict(clamp_bulk=True),
        dict(fixed_mask=jnp.array([True, False])),
        dict(biofilm_reactions=["A_to_B"]),
        dict(max_density=jnp.array([0.0, 0.5])),
        dict(k_att=0.5, attach_mask=jnp.array([True, False])),
        dict(k_det=0.5, detach_mask=jnp.array([True, False])),
    ],
    ids=lambda settings: next(iter(settings)),
)
def test_the_stable_method_refuses_a_film_that_does_not_solve_a_batch(simple_model, settings):
    """Each of these sets a compartment apart, and its solve from a batch's."""
    reactor = _film(simple_model, **settings)
    data = reactor.solve(jnp.array([1.0, 0.0]), (0.0, 8.0), jnp.asarray(T_OBS),
                         params=_params(reactor, K)).C[:, 0]
    assert np.abs(np.asarray(data) - np.exp(-K * T_OBS)).max() > 1e-3
    with pytest.raises(ValueError, match="without the transport of a BiofilmReactor"):
        _fit(reactor, data, *METHODS["stable"])


def test_a_callers_own_batch_class_still_takes_the_stable_method(simple_model):
    """A reactor that is no aquakin class is taken for a batch, as its solve is here."""

    class Own:
        def __init__(self, batch):
            self._batch = batch

        def __getattr__(self, name):
            if name == "_batch":
                raise AttributeError(name)
            return getattr(self._batch, name)

    own = Own(_reactor("batch", simple_model))
    fit = _fit(own, np.exp(-K * T_OBS), *METHODS["stable"])
    assert fit.params_named[NAME] == pytest.approx(K, rel=1e-3)


@pytest.mark.parametrize("kind", ["batch", "biofilm"])
def test_the_gradient_advice_is_a_setting_the_reactor_takes(simple_model, monkeypatch, kind):
    """A gradient that is not finite advises the stable method for a batch alone."""
    from aquakin.integrate.calibration import objective

    build = objective._build_objective

    def broken(*args):
        bundle = build(*args)
        bundle.value_and_grad = lambda theta: (0.0, jnp.array([jnp.nan]))
        return bundle

    monkeypatch.setattr("aquakin.integrate.calibration.driver._build_objective", broken)
    with pytest.raises(RuntimeError) as err:
        _fit(_reactor(kind, simple_model), np.ones(8), *METHODS["through_solve"])
    assert ('method="stable"' in str(err.value)) == (kind == "batch")
    assert 'mode="forward"' in str(err.value)
