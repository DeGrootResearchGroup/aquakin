"""Reverse-mode gradient of a dynamic solve through a recycle loop.

A two-tank anoxic / aerobic loop with a pumped internal recycle. The reverse
gradient (the default stable discrete adjoint) of the aerobic tank's oxygen
with respect to its kLa is checked against forward mode through the solve at
much tighter tolerances, a second AD route, and against a central finite
difference of those tight solves.

Both tests read the forward-mode reference, about 40 s of compile and over
8192 steps at ``rtol=1e-10`` (the start's transient, whatever the horizon), so
both are slow. The fast tier checks reverse mode through a recycle loop's
transient against a central difference in
``test_signal_pumps.py::test_the_dynamic_gradient_matches_a_finite_difference``.
"""

import jax
import jax.numpy as jnp
import pytest

import aquakin
from aquakin.plant import Aeration, CSTRUnit, InfluentSeries, Plant, SetpointSplitter

FEED = dict(
    SI=30.0, SS=69.5, XI=51.2, XS=202.32, XB_H=28.17, SNH=31.56, SND=6.95, XND=10.59, SALK=7.0
)
KLA = 120.0
FORWARD = aquakin.DifferentiationConfig(mode="forward", method="through_solve")


@pytest.fixture(scope="module")
def loop(asm1):
    T = {"T": 288.15}
    plant = Plant("loop", time_unit="d")
    plant.add_unit(CSTRUnit("anox", asm1, 4000.0, ["in", "rec"], conditions=T))
    plant.add_unit(CSTRUnit("aer", asm1, 6000.0, ["in"], conditions=T, aeration=Aeration(kla=KLA)))
    plant.add_unit(SetpointSplitter("pump", asm1, {"rec": 3000.0}, "out"))
    plant.add_influent("feed", InfluentSeries.constant(asm1, Q=1000.0, **FEED), to="anox.in")
    plant.connect("anox", "aer")
    plant.connect("aer", "pump")
    plant.connect("pump.rec", "anox.rec")
    base = plant.default_parameters()
    index = plant.parameter_index("aer.kla")
    so = asm1.species.index("SO")

    def oxygen(kla, **options):
        sol = plant.solve(
            t_span=(0.0, 0.5), t_eval=jnp.array([0.5]), params=base.at[index].set(kla), **options
        )
        return plant.states_by_unit(sol.state[-1])["aer"][so]

    return oxygen


@pytest.fixture(scope="module")
def reference(loop):
    """d(oxygen)/d(kLa) by forward mode with ``atol`` far below the default."""
    return float(jax.jacfwd(lambda k: loop(k, rtol=1e-10, atol=1e-12, diff=FORWARD))(KLA))


@pytest.mark.slow  # reads the 40 s forward-mode reference (module docstring)
def test_the_reference_matches_a_central_finite_difference(loop, reference):
    h = 0.12
    fd = (float(loop(KLA + h, rtol=1e-10, atol=1e-12)) - float(loop(KLA - h, rtol=1e-10, atol=1e-12))) / (2 * h)
    # The difference's own truncation and the solves' error at this step.
    assert fd == pytest.approx(reference, rel=1e-4, abs=0)


@pytest.mark.slow  # reads the 40 s forward-mode reference (module docstring)
def test_reverse_gradient_through_a_recycle_converges_with_rtol(loop, reference):
    """With ``atol`` left to its default, tightening ``rtol`` to 1e-9 brings
    the reverse gradient to the reference: the default absolute floor follows
    ``rtol``, so ``rtol`` alone sets the solve's accuracy."""
    grad = float(jax.grad(lambda k: loop(k, rtol=1e-9))(KLA))
    # Measured 6e-5 apart at rtol=1e-9; 3e-3 apart when the default floor
    # stayed at 1e-6 of each state's magnitude whatever rtol was.
    assert grad == pytest.approx(reference, rel=5e-4, abs=0)
