"""A fit whose start has an organism at exactly zero (#2159).

An ``asm1`` batch with plenty of oxygen and no nitrifiers over 60 d. Differentiated
through the solve, the ammonia's derivative by the heterotrophs' decay rate comes out
as 6.5e7 for -1.0: round-off of the derivative by the nitrifiers' seed. A fit then
returned its start, 0.806 or 0.434 for 0.62, with a standard deviation near 1e-7.
"""

import re
import warnings

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import DifferentiationConfig, OptimizerConfig
from aquakin.integrate.calibration import absent
from aquakin.integrate.reactor_parameters import parameter_model
from tests.helpers import FORWARD_MODE_MAX_STEPS

T_END = 60.0
T_OBS = jnp.linspace(5.0, T_END, 12)
BH = 0.62


def _start(model, nitrifiers=0.0):
    C = model.default_concentrations().at[model.species_index["SO"]].set(2000.0)
    return C.at[model.species_index["XB_A"]].set(nitrifiers)


@pytest.fixture(scope="module")
def batch(asm1):
    """``(reactor, C0, ammonia)``: exact data at the model's own ``bH``."""
    reactor = aquakin.BatchReactor(asm1, asm1.default_conditions())
    C0 = _start(asm1)
    ammonia = reactor.solve(C0, (0.0, T_END), t_eval=T_OBS).C[:, asm1.species_index["SNH"]]
    assert asm1.default_parameters()[asm1.param_index["bH"]] == BH
    return reactor, C0, ammonia


def _fit(batch, start, **kwargs):
    reactor, C0, ammonia = batch
    params = reactor.model.default_parameters().at[reactor.model.param_index["bH"]].set(start)
    return aquakin.calibrate(reactor, C0, ammonia, T_OBS, ["bH"], observed_species=["SNH"],
                             initial_params=params, priors=None, **kwargs)


@pytest.mark.parametrize("start", [0.806, 0.434])
def test_a_default_fit_without_nitrifiers_leaves_its_start(batch, start):
    """The fit and its standard deviation are the stable adjoint's to the last bit,
    since it is the same fit."""
    fit = _fit(batch, start)
    assert fit.converged
    assert fit.params_named["bH"] == pytest.approx(BH, rel=1e-5)
    named = _fit(batch, start, diff=DifferentiationConfig(method="stable"))
    assert fit.params_named == named.params_named
    assert fit.params_named_std == named.params_named_std
    assert fit.params_named_std["bH"] > 0.01  # 1e-7 before


def test_multistart_profile_and_sampler_follow_the_same_choice(batch):
    """Each start, each point of a profile and each draw is a solve of the same fit."""
    reactor, C0, ammonia = batch
    fit = _fit(batch, 0.806, optimizer=OptimizerConfig(n_starts=2, seed=0))
    assert fit.params_named["bH"] == pytest.approx(BH, rel=1e-5)
    # The sampler takes no gradient; its density solves with the fit's own forward model.
    assert fit._fit_record.forward_model.gradient == "stable_adjoint"

    profile = aquakin.profile_likelihood(
        reactor, C0, ammonia, T_OBS, ["bH", "KS"], profile_param="KS",
        grid=np.array([15.0, 20.0, 25.0]), observed_species=["SNH"], sigma=1.0, priors=None,
        initial_params=reactor.model.default_parameters().at[
            reactor.model.param_index["bH"]].set(0.806),
    )
    at_truth = profile.fits[1]
    assert at_truth.params_named["bH"] == pytest.approx(BH, rel=1e-4)


def test_a_fit_with_the_organism_or_with_a_diff_is_as_before(asm1, batch):
    """With nitrifiers there, and for a caller who names the route, nothing changes."""
    reactor, C0, _ = batch
    through = DifferentiationConfig(method="through_solve")
    assert absent.default_gradient(reactor, absent.absent_organisms(asm1, C0)) == "stable_adjoint"
    present = absent.absent_organisms(asm1, _start(asm1, 1e-6))
    assert present == [] and absent.default_gradient(reactor, present) == "jax_adjoint"
    with pytest.warns(UserWarning, match="'XB_A' at exactly 0.*Leave out diff"):
        kept = _fit(batch, 0.806, diff=through, laplace=False)
    assert kept._fit_record.forward_model.gradient == "jax_adjoint"  # as asked


@pytest.mark.slow  # three least-squares fits
def test_a_forward_mode_fit_is_right_and_warns_only_of_a_reverse_gradient(batch):
    """Forward derivatives keep the nitrifiers' at 0, so a fit that takes no other is right,
    its standard deviation too, and does not warn. L-BFGS-B takes a reverse gradient with
    it, so that fit warns; where it ends is round-off and is not checked."""
    reactor, C0, ammonia = batch
    capped = aquakin.BatchReactor(
        reactor.model, reactor.conditions, settings=aquakin.SolverSettings(
            integrator=aquakin.IntegratorConfig(max_steps=FORWARD_MODE_MAX_STEPS)))
    batch = capped, C0, ammonia
    least_squares = OptimizerConfig(method="gauss_newton")
    forward = DifferentiationConfig(mode="forward", method="through_solve")
    with pytest.warns(UserWarning, match="'XB_A' at exactly 0.*Leave out diff"):
        _fit(batch, 0.806, diff=forward, laplace=False)
    from_jacobian = aquakin.LaplaceConfig(method="gauss_newton")
    right = _fit(batch, 0.806, optimizer=least_squares, laplace=from_jacobian)
    assert right.params_named["bH"] == pytest.approx(BH, rel=1e-5)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="C0 has")
        fit = _fit(batch, 0.806, diff=forward, optimizer=least_squares, laplace=from_jacobian)
    assert fit.params_named["bH"] == pytest.approx(BH, rel=1e-5)
    assert fit.params_named_std["bH"] == pytest.approx(right.params_named_std["bH"], rel=1e-3)


@pytest.mark.parametrize("solver, covered", [(None, True), (diffrax.Kvaerno4(), True),
                                             (diffrax.Tsit5(), True), (diffrax.ImplicitEuler(), False)],
                         ids=["default", "Kvaerno4", "explicit", "implicit Euler"])
def test_which_fits_take_forward_derivatives_alone(asm1, solver, covered):
    """Not one by L-BFGS-B, not one whose Laplace Hessian differences a reverse gradient, and
    not one by an implicit solver whose steps do not keep the zero."""
    from types import SimpleNamespace

    reactor = aquakin.BatchReactor(asm1, asm1.default_conditions(), settings=aquakin.SolverSettings(
        integrator=aquakin.IntegratorConfig(solver=solver)))

    def alone(mode="forward", optimizer="gauss_newton", laplace=True, laplace_method="gauss_newton"):
        return absent.differentiates_forward_only(reactor, SimpleNamespace(
            ad_mode=mode, optimizer=optimizer, laplace=laplace, laplace_method=laplace_method))

    assert alone() is covered
    assert alone(laplace=False, laplace_method="fd") is covered
    assert not alone(laplace_method="fd")
    assert not alone(optimizer="lbfgsb")
    assert not alone(mode="reverse")


def test_which_starts_have_an_absent_organism(asm1):
    """One dataset of several is enough; a trace, a cell that has it, or a species that is
    no organism, is not."""
    without, trace = _start(asm1), _start(asm1, 1e-30)
    assert absent.absent_organisms(asm1, [trace, without]) == ["XB_A"]
    assert absent.absent_organisms(asm1, jnp.stack([without, trace])) == []
    assert absent.absent_organisms(asm1, jnp.stack([without, without])) == ["XB_A"]
    no_ammonia = trace.at[asm1.species_index["SNH"]].set(0.0)
    assert absent.absent_organisms(asm1, no_ammonia) == []


def test_a_start_whose_values_are_not_known_or_do_not_fit_has_none(asm1):
    """A traced ``C0`` cannot be read. One of the wrong length is refused by the fit, with
    its own message."""
    found = []
    jax.jit(lambda C0: found.append(absent.absent_organisms(asm1, C0)))(_start(asm1))
    assert found == [[]]
    assert absent.absent_organisms(asm1, jnp.zeros(3)) == []
    reactor = aquakin.BatchReactor(asm1, asm1.default_conditions())
    with pytest.raises(ValueError, match="C0 has shape"):
        aquakin.calibrate(reactor, jnp.zeros(3), jnp.zeros(12), T_OBS, ["bH"],
                          observed_species=["SNH"])


def _problem(reactor, C0, t_end):
    from types import SimpleNamespace

    names = parameter_model(reactor)
    return SimpleNamespace(datasets=[(C0, None, (0.0, t_end))],
                           p0_full=names.default_parameters())


def test_the_growth_of_a_batch_is_its_net_rate_summed(asm1):
    """With oxygen and ammonia to spare the nitrifiers' net rate is ``muA`` times their
    two saturation terms less ``bA``, which bounds the growth above and below; without
    oxygen they only decay; with the ammonia gone at the start it appears later."""
    reactor = aquakin.BatchReactor(asm1, asm1.default_conditions())
    p = asm1.default_parameters()
    muA, bA = (float(p[asm1.param_index[n]]) for n in ("muA", "bA"))
    C0 = _start(asm1)
    growth = absent.growth_along_solve(reactor, _problem(reactor, C0, T_END), ["XB_A"])["XB_A"]
    assert 0.9 * (muA - bA) * T_END < growth < (muA - bA) * T_END

    no_oxygen = C0.at[asm1.species_index["SO"]].set(0.0)
    assert absent.growth_along_solve(reactor, _problem(reactor, no_oxygen, T_END), ["XB_A"])["XB_A"] == 0.0

    no_ammonia = C0.at[asm1.species_index["SNH"]].set(0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # absent, but it could not grow
        absent.warn_if_absent_grows(reactor, _problem(reactor, no_oxygen, T_END), ["XB_A"])
    late = absent.growth_along_solve(reactor, _problem(reactor, no_ammonia, T_END), ["XB_A"])["XB_A"]
    assert absent.GROWTH_LIMIT < late < growth


def _tanks(asm1, residence_time):
    C0 = _start(asm1)
    return aquakin.TanksInSeries(asm1, asm1.default_conditions(), n_tanks=2,
                                 residence_time=residence_time, inlet=C0), C0


@pytest.mark.slow  # two fits of two tanks, 40 s
def test_a_reactor_that_cannot_take_it_warns_and_its_advice_is_right(asm1):
    """Two tanks at 60 d. Where the warned fit ends is round-off, 0.684 on one machine and
    0.621 on another, so only the warning is checked. With ``muA`` at 0, as it says, the
    fit finds 0.62 and there is no warning."""
    reactor, C0 = _tanks(asm1, 60.0)
    names = parameter_model(reactor)
    at = names.param_index
    ammonia = reactor.solve(C0, (0.0, T_END), t_eval=T_OBS).C[:, asm1.species_index["SNH"]]

    def fit(params):
        return aquakin.calibrate(reactor, C0, ammonia, T_OBS, ["bH"], observed_species=["SNH"],
                                 initial_params=params.at[at["bH"]].set(0.806), priors=None,
                                 laplace=False)

    params = names.default_parameters()
    with pytest.warns(UserWarning, match="'XB_A' at exactly 0.*Set the rate constant it grows by to 0"):
        fit(params)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="C0 has")
        right = fit(params.at[at["muA"]].set(0.0))
    assert right.params_named["bH"] == pytest.approx(BH, rel=1e-5)


def test_a_flow_that_washes_the_nitrifiers_out_does_not_warn(asm1):
    """A residence time of 1 d, against a net growth rate of 0.7 per day, in each reactor
    with a flow; and the message for one says to set the growth rate to 0."""
    tanks, C0 = _tanks(asm1, 1.0)
    pipe = aquakin.DispersedFlowReactor(asm1, asm1.default_conditions(), aquakin.AxialGeometry(2.0, 4),
                                        2.0, dispersion_number=0.1, inlet=C0)
    for reactor in (tanks, pipe):
        problem = _problem(reactor, C0, 5.0)
        assert absent.growth_along_solve(reactor, problem, ["XB_A"])["XB_A"] == 0.0
        assert "by to 0 in initial_params" in absent._remedy(reactor)


def test_nitrifiers_in_the_feed_are_not_absent(asm1):
    """At 0 at the start but fed: they are there from then on, and grow, with nothing wrong."""
    C0 = _start(asm1)
    reactor = aquakin.TanksInSeries(asm1, asm1.default_conditions(), n_tanks=2, residence_time=60.0,
                                    inlet=_start(asm1, 1.0))
    assert absent.growth_along_solve(reactor, _problem(reactor, C0, 5.0), ["XB_A"])["XB_A"] == 0.0


def test_a_solve_that_fails_is_left_to_the_fit(asm1):
    """The fit's own first solve fails the same way and says what to do; another error is
    not hidden."""
    problem = _problem(aquakin.BatchReactor(asm1, asm1.default_conditions()), _start(asm1), 1.0)

    class _Failing(aquakin.BatchReactor):
        def solve(self, *args, **kwargs):
            raise self.error

    reactor = _Failing(asm1, asm1.default_conditions())
    # A class with a solve of its own is not taken for a batch either.
    assert absent.default_gradient(reactor, ["XB_A"]) == "jax_adjoint"
    from aquakin.integrate._solver import StepBudgetError

    reactor.error = StepBudgetError("out of steps")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        absent.warn_if_absent_grows(reactor, problem, ["XB_A"])
    reactor.error = RuntimeError("another mistake")
    with pytest.raises(RuntimeError, match="another mistake"):
        absent.warn_if_absent_grows(reactor, problem, ["XB_A"])


@pytest.mark.parametrize("setting, named", [
    ({"dtmax": 0.5}, "dtmax"),
    ({"solver": diffrax.Tsit5()}, r"solver=Tsit5\(\)"),
    ({"solver": diffrax.ImplicitEuler()}, r"solver=ImplicitEuler\(\)"),
    ({"max_steps": 200_000}, "max_steps above 100,000"),
], ids=["dtmax", "explicit solver", "implicit Euler", "max_steps"])
def test_a_batch_with_a_setting_it_cannot_take_keeps_its_route_and_warns(asm1, batch, setting, named):
    """The stable solve would refuse the first three and stop short with the last. The
    warning names the setting; ``test_a_default_fit_...`` is the fit without any."""
    _, C0, _ = batch
    reactor = aquakin.BatchReactor(asm1, asm1.default_conditions(), settings=aquakin.SolverSettings(
        integrator=aquakin.IntegratorConfig(**setting)))
    assert absent.default_gradient(reactor, ["XB_A"]) == "jax_adjoint"
    advice = f"Leave out diff, and {named} in the reactor's IntegratorConfig: calibrate"
    assert re.match(advice, absent._remedy(reactor))
    if "dtmax" in setting:
        with pytest.warns(UserWarning, match="'XB_A' at exactly 0.*Leave out diff, and dtmax"):
            absent.warn_if_absent_grows(reactor, _problem(reactor, C0, T_END), ["XB_A"])


@pytest.mark.parametrize("solver", [diffrax.Tsit5(), diffrax.ImplicitEuler()],
                         ids=["explicit", "implicit Euler"])
def test_a_short_fit_with_such_a_solver_still_works(asm1, solver):
    """Five days without nitrifiers, too short for them to grow, so there is nothing to
    warn of; the switch raised an ``AttributeError`` here."""
    integrator = aquakin.IntegratorConfig(solver=solver)
    reactor = aquakin.BatchReactor(asm1, asm1.default_conditions(),
                                   settings=aquakin.SolverSettings(integrator=integrator))
    C0, t_obs = _start(asm1), jnp.linspace(0.5, 5.0, 10)
    ammonia = reactor.solve(C0, (0.0, 5.0), t_eval=t_obs).C[:, asm1.species_index["SNH"]]
    params = asm1.default_parameters().at[asm1.param_index["bH"]].set(0.7)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="C0 has")
        fit = aquakin.calibrate(reactor, C0, ammonia, t_obs, ["bH"], observed_species=["SNH"],
                                initial_params=params, priors=None, laplace=False)
    assert fit.converged
    assert fit.params_named["bH"] == pytest.approx(BH, rel=2e-3)  # its steps make the loss rough


@pytest.mark.parametrize("options", [{"order": 5}, {"solver": diffrax.Kvaerno4()},
                                     {"reuse_jacobian": True}, {"persistent_newton": True}],
                         ids=["order 5", "Kvaerno4", "reuse_jacobian", "persistent_newton"])
def test_every_other_integrator_takes_the_stable_adjoint(asm1, options):
    """The capability is the solver's, not a list of names, so each of these is checked by
    the gradient the stable adjoint gives with it."""
    from aquakin.integrate.discrete_adjoint import esdirk_adjoint_solve, has_esdirk_tableau

    reactor = aquakin.BatchReactor(asm1, asm1.default_conditions(), settings=aquakin.SolverSettings(
        integrator=aquakin.IntegratorConfig(**options)))
    assert absent.default_gradient(reactor, ["XB_A"]) == "stable_adjoint"
    assert has_esdirk_tableau(reactor.solver)
    k = 0.4

    def end(p):
        return esdirk_adjoint_solve(lambda t, y, q: -q * y, jnp.array([1.0]), p, (0.0, 2.0),
                                    order=reactor.order, solver=reactor.solver)[0]

    slope = float(jax.grad(end)(jnp.array([k]))[0])
    assert slope == pytest.approx(-2.0 * np.exp(-2.0 * k), rel=1e-5)
