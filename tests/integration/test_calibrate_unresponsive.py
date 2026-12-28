"""A fit whose observations respond to nothing it fits says so (#2098).

Such a fit has a gradient of exactly zero, so the optimizer stops at its start
and reports success: a growth rate fitted to an inert species, or to a
digester's gas read from its liquid effluent, came back unchanged and
"converged" without a word.
"""

import warnings
from functools import partial

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import CSTRUnit, InfluentSeries, Plant
from aquakin.plant.digester import ADM1DigesterUnit

T_OBS = jnp.asarray([0.5, 1.0, 2.0])
SAYS = "no observation responds to a small change of any fitted quantity"


@pytest.fixture(scope="module")
def batch(asm1):
    """An ASM1 batch at the model's defaults, and its solve over two days."""
    reactor = aquakin.BatchReactor(asm1, asm1.default_conditions())
    C0 = asm1.default_concentrations()
    return reactor, C0, reactor.solve(C0, t_span=(0.0, 2.0), t_eval=T_OBS)


def _fit(batch, species, data, free=("muA",), **kw):
    reactor, C0, _ = batch
    kw.setdefault("laplace", False)
    return aquakin.calibrate(reactor, C0, data, T_OBS, list(free), observed_species=[species], **kw)


def _quietly(fit):
    """The result of ``fit()``, which must not say that nothing responds."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")  # recorded, to look for one message
        result = fit()
    assert not [w for w in caught if SAYS in str(w.message)]
    return result


@pytest.mark.parametrize(
    "kw",
    [
        pytest.param({}, id="mse"),
        pytest.param({"loss": "nll", "sigma": 0.5}, id="nll"),
        pytest.param({"loss": "nll", "sigma": "estimate"}, id="estimated-noise"),
        pytest.param({"optimizer": aquakin.OptimizerConfig(method="gauss_newton")}, id="gauss-newton"),
        pytest.param({"optimizer": aquakin.OptimizerConfig(n_starts=3)}, id="several-starts"),
    ],
)
def test_a_growth_rate_fitted_to_an_inert_species_is_told(batch, kw):
    """No reaction makes or uses ASM1's ``SI``, whatever ``muA`` is."""
    data = np.asarray(batch[2].C_named("SI")) * 1.05
    with pytest.warns(RuntimeWarning, match=rf"{SAYS} \(muA\)") as told:
        fit = _fit(batch, "SI", data, **kw)
    assert {w.filename for w in told if SAYS in str(w.message)} == {__file__}  # the user's call
    assert not fit.converged
    assert fit.message == SAYS


def test_a_fit_moved_by_its_prior_alone_is_told(batch):
    """A prior away from the start moves the fit to its mean, which the data
    had no part in: the prior's own gradient does not count as a response."""
    data = np.asarray(batch[2].C_named("SI")) * 1.05
    priors = aquakin.PriorConfig(use_model=False, extra={"muA": (0.6, 0.1)})
    with pytest.warns(RuntimeWarning, match=SAYS):
        fit = _fit(batch, "SI", data, loss="nll", sigma=0.5, priors=priors)
    assert fit.params_named["muA"] == pytest.approx(0.6, rel=1e-4)


def test_a_plant_fitted_to_an_inert_species_is_told(asm1):
    plant = Plant("p", time_unit="d")
    plant.add_unit(CSTRUnit("tank", asm1, volume=1000.0, input_port_names=["in"],
                            conditions={"T": 293.15}))
    plant.add_influent("feed", InfluentSeries.constant(asm1, Q=300.0, SI=30.0, SS=60.0, SNH=30.0),
                       to="tank.in")
    with pytest.warns(RuntimeWarning, match=rf"{SAYS} \(asm1\.muA\)"):
        plant.calibrate(jnp.full((3, 1), 25.0), T_OBS, ["asm1.muA"],
                        observables=[("tank.out", ["SI"])])


def test_digester_gas_read_from_the_effluent_is_told_and_from_the_digester_is_fitted(adm1):
    """The liquid effluent carries none of the headspace's methane, so a fit to
    it there returns its start, 5.6, and says so (0.6.0 put the headspace's gas in
    that stream, and fitted 8.0). The unit's own name reads the headspace, and the
    fit recovers the uptake rate the data were made with, 8.0."""
    plant = Plant("digester", time_unit="d")
    plant.add_unit(ADM1DigesterUnit("digester", adm1, volume=3400.0, conditions={"T": 308.15},
                                    input_port_names=["feed"]))
    plant.add_influent("sludge", InfluentSeries.constant(adm1, Q=170.0), to="digester.feed")
    k, params = "adm1.k_m_ac", plant.default_parameters()
    i = plant.parameter_index(k)
    start = params.at[i].set(5.6)
    sol = plant.solve((0.0, 2.0), t_eval=T_OBS, params=params)
    data = sol.C_named("digester", "S_gas_ch4")[:, None]

    with pytest.warns(RuntimeWarning, match="read from the digester, not from its effluent"):
        lost = plant.calibrate(data, T_OBS, [k], params=start,
                               observables=[("digester.effluent", ["S_gas_ch4"])])
    assert not lost.converged
    assert lost.params_named[k] == pytest.approx(5.6)

    fit = _quietly(
        lambda: plant.calibrate(data, T_OBS, [k], params=start,
                                observables=[("digester", ["S_gas_ch4"])])
    )
    assert fit.params_named[k] == pytest.approx(8.0, rel=1e-3)


@pytest.mark.parametrize("sigma", [0.5, "estimate"])
def test_a_start_at_the_data_is_not_told(batch, sigma):
    """Where the predictions pass through every observation the gradient is zero
    too, though ``SNH`` responds to ``muA``."""
    fit = _quietly(
        lambda: _fit(batch, "SNH", batch[2].C_named("SNH"), loss="nll", sigma=sigma)
    )
    assert fit.n_iter == 0
    assert fit.converged


@pytest.mark.parametrize("kw", [{}, {"loss": "nll", "sigma": 0.5}], ids=["mse", "nll"])
def test_a_pool_started_at_the_mean_of_its_data_is_not_told(batch, kw):
    """The best start of an inert species is the mean of its data. There the
    residuals cancel and the gradient is exactly zero, though every one of them
    responds to the pool."""
    reactor, C0, _ = batch
    times = jnp.array([0.5, 1.0, 1.5, 2.0])
    pool = aquakin.FreeICConfig(["SI"], bounds=(1.0, 100.0))
    data = jnp.array([[4.0], [6.0], [3.0], [7.0]])

    def fit_at(mean):
        start = C0.at[reactor.model.species_index["SI"]].set(mean)
        return aquakin.calibrate(reactor, start, data * mean / 5.0, times, [], free_ic=pool,
                                 observed_species=["SI"], laplace=False, **kw)

    # The cancellation is exact at most of these means, by round-off not at all.
    for mean in (5.0, 10.0, 20.0, 40.0):
        assert _quietly(partial(fit_at, mean)).converged


def test_one_output_that_responds_is_enough(batch):
    """``XI`` is inert and ``SNH`` responds to ``muA``: the fit learns from ``SNH``."""
    data = np.asarray(batch[2].C_named("XI")) * 1.05, np.asarray(batch[2].C_named("SNH")) * 0.98
    reactor, C0, _ = batch
    _quietly(
        lambda: aquakin.calibrate(reactor, C0, np.stack(data, axis=1), T_OBS, ["muA"],
                                  observed_species=["XI", "SNH"], laplace=False)
    )


def test_a_start_that_ends_at_nan_is_not_told(shared_decay_reactor):
    """An observation function undefined on a band of ``k`` around the start: the
    loss is NaN there and its gradient zero, which says nothing about the data."""

    def undefined_near_3(C, p):
        return jnp.where(jnp.abs(p[0] - 3.0) < 0.5, jnp.nan, C[..., :1])

    fit = _quietly(
        lambda: aquakin.calibrate(
            shared_decay_reactor, jnp.array([1.0, 0.0]), jnp.exp(-0.1 * T_OBS)[:, None], T_OBS,
            ["A_to_B.k"], observation_fn=undefined_near_3, laplace=False,
            initial_params=jnp.array([3.0]),
        )
    )
    assert np.isnan(fit.loss)


def test_a_profile_s_inner_fits_are_not_told(shared_decay_reactor):
    """With ``k`` held at a grid point, the pool of ``B`` left to fit does not
    affect ``A``: true of the inner fit and nothing the user asked about."""
    data = jnp.exp(-0.1 * T_OBS)[:, None] * jnp.asarray([[1.01], [0.99], [1.01]])
    _quietly(
        lambda: aquakin.profile_likelihood(
            shared_decay_reactor, jnp.array([1.0, 0.1]), data, T_OBS, ["A_to_B.k"],
            profile_param="A_to_B.k", grid=np.array([0.05, 0.1, 0.15]), loss="nll", sigma=0.01,
            observed_species=["A"], free_ic=aquakin.FreeICConfig(["B"], bounds=(1e-6, 1.0)),
        )
    )
