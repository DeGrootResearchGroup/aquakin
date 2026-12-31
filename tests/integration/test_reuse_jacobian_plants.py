"""``reuse_jacobian=True`` on whole plants, and where a mineral turns sharply.

Three plants of 65, 188 and 518 states, solved at the loose tolerance a dynamic
run uses and compared with a tight solve by the default method; the gradients of
the smallest (the largest's take over 10 GB each; ``docs/plant_performance.md``
records them); and the stiff metal-phosphate batches whose stage iteration is the
hardest known (#1687).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin import DifferentiationConfig, IntegratorConfig, SolverSettings
from aquakin.plant.bsm import bsm1_warm_start, bsm2_warm_start, build_bsm1, build_bsm2
from aquakin.plant.bsm.bsm2 import bsm2_parameters
from aquakin.plant.influent import load_bsm1_influent, load_bsm2_influent
from tests.finite_difference import central_fd
from tests.validation import plantwide_full_scale as full_scale

REUSE = IntegratorConfig(reuse_jacobian=True)
LOOSE = dict(rtol=1e-4, atol=1e-3)
TIGHT = dict(rtol=1e-8, atol=1e-7)


@pytest.fixture(scope="module")
def bsm1(asm1):
    """BSM1's tanks with an ideal settler, under dry weather."""
    plant = build_bsm1(asm1, use_takacs=False)
    plant.add_influent("feed", load_bsm1_influent("dry", asm1))
    return plant, plant.default_parameters(), bsm1_warm_start(plant, asm1)


@pytest.fixture(scope="module")
def bsm2(bsm2_asm1, adm1):
    """BSM2 under dry weather."""
    plant = build_bsm2(asm1_model=bsm2_asm1, adm1_model=adm1)
    plant.add_influent("feed", load_bsm2_influent("dry", bsm2_asm1))
    return plant, bsm2_parameters(bsm2_asm1, adm1), bsm2_warm_start(plant, bsm2_asm1)


@pytest.fixture(scope="module")
def holten(tmp_path_factory):
    """WWTP Holten on the plant-wide model, from its nitrifying mixed liquor."""
    case = full_scale.HOLTEN_MAIN
    model = full_scale.model_with_organic_p(case.organic_p, tmp_path_factory.mktemp("models"))
    plant, params = full_scale.build("Holten", model, case)
    return plant, params, full_scale.start_state(plant, model, "nitrifying")


@pytest.mark.slow
@pytest.mark.parametrize("name, days", [("bsm1", 2.0), ("bsm2", 1.0), ("holten", 0.5)])
def test_a_plant_solve_agrees_with_a_tight_one(name, days, request):
    """The error over the saved times, in units of the solve's own tolerance, is
    a fraction of one in the root mean square (the default's is 0.1 to 0.2)."""
    plant, params, y0 = request.getfixturevalue(name)
    t_eval = jnp.linspace(0.0, days, 9)

    def solve(**kw):
        sol = plant.solve((0.0, days), t_eval, params=params, y0=y0, **kw)
        return np.asarray(sol.state)

    ours, tight = solve(**LOOSE, integrator=REUSE), solve(**TIGHT)
    error = (ours - tight) / (LOOSE["atol"] + LOOSE["rtol"] * np.abs(tight))
    assert np.sqrt(np.mean(error**2)) < 0.5


@pytest.mark.slow
@pytest.mark.parametrize(
    "diff, derivative",
    [
        (DifferentiationConfig(), jax.grad),
        (DifferentiationConfig(mode="forward", method="through_solve"), jax.jacfwd),
    ],
    ids=["stable", "forward"],
)
def test_a_plants_gradient_matches_finite_differences(bsm1, diff, derivative):
    """The end state of 65 states, each weighted by its size, with respect to
    the heterotrophs' growth rate, against differences of tight default solves."""
    plant, params, y0 = bsm1
    i = plant.parameter_index("asm1.muH")
    span, end = (0.0, 0.5), jnp.array([0.0, 0.5])

    def loss(p, **kw):
        y = plant.solve(span, end, params=p, y0=y0, **kw).state[-1]
        return jnp.sum(y / (jnp.abs(y0) + 1.0))

    reference = central_fd(lambda p: loss(p, rtol=1e-9, atol=1e-8), params, i, rel_step=1e-3)
    ours = derivative(
        lambda v: loss(params.at[i].set(v), rtol=1e-6, atol=1e-5, integrator=REUSE, diff=diff)
    )(params[i])
    assert float(ours) == pytest.approx(reference, rel=1e-4)


@pytest.mark.slow
@pytest.mark.parametrize("rtol", [1e-5, 1e-6, 1e-7])
def test_a_mineral_driven_onto_its_solubility(rtol):
    """Iron driven onto its phosphate's solubility, where a stage's iteration
    needs far more than two rounds: the solve gets through, to the phosphate the
    persistent iteration finds."""
    model = aquakin.load_model("precipitation_metal_phosphate_bounded")
    C0 = model.concentrations({"S_Fe3": 5.0, "S_PO4": 2.0, "S_Al": 0.0})
    conditions = model.default_conditions().with_(pH=6.0, T=298.15)

    def dissolved(**kw):
        integrator = IntegratorConfig(max_steps=20_000, **kw)
        reactor = aquakin.BatchReactor(
            model, conditions, settings=SolverSettings(rtol=rtol, integrator=integrator)
        )
        return float(reactor.solve(C0, (0.0, 5.0)).C_named("S_PO4")[-1])

    ours = dissolved(reuse_jacobian=True)
    assert ours == pytest.approx(dissolved(persistent_newton=True), rel=100 * rtol)
