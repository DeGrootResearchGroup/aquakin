"""A short inlet pulse inside a long interval is seen by every reactor that
takes a time-varying inlet (#1611, step 1).

The reactors are found by what they declare: every exported reactor class whose
constructor takes an ``inlet`` (a mapping of species to numbers or expressions
of time). Each is built on the A -> B decay model, empty, and fed a pulse of
``A`` of height 1 for 10 s starting at 100 s, inside a 400 s window. Saved
times are not steps, so a solve that does not stop at the pulse's switches can
step over it however densely it saves. ``A + B`` is conserved by the reaction and carried
alike by the flow, so its outlet concentration integrated over the window is
the pulse's area, 10 (the outlet flux is the velocity times the outlet
concentration, and the inlet's is the velocity times the inlet's).

The window holds a little under seven mean residence times after the pulse
(60 s each), so the tail still in the reactor at the end is below 1e-4 of the
dose. The outlet is integrated with the trapezoidal rule every 0.5 s.
:data:`RTOL` covers both and the solver's tolerance.
"""

import inspect

import jax.numpy as jnp
import pytest

import aquakin

#: Allowed relative error of the outlet integral (see the module docstring).
RTOL = 1e-3
#: The pulse (s) and its area (height 1).
PULSE = (100.0, 110.0)
DOSE = PULSE[1] - PULSE[0]
T_END = 400.0
SAVED = jnp.arange(0.0, T_END + 0.25, 0.5)

#: How each reactor taking an inlet is built: a 30 m line at 0.5 m/s, or the
#: same mean residence time in tanks.
BUILDERS = {
    aquakin.DispersedFlowReactor: lambda m: aquakin.DispersedFlowReactor(
        m,
        m.default_conditions(),
        aquakin.AxialGeometry(length=30.0, n_cells=40),
        velocity=0.5,
        dispersion_number=0.05,
    ),
    aquakin.TanksInSeries: lambda m: aquakin.TanksInSeries(
        m, m.default_conditions(), n_tanks=10, residence_time=60.0
    ),
}


def test_every_reactor_taking_an_inlet_has_a_builder():
    """The parametrization below covers every exported class whose
    constructor takes an inlet, a new one included."""
    classes = [getattr(aquakin, name) for name in aquakin.__all__]
    taking = {
        obj
        for obj in classes
        if inspect.isclass(obj) and "inlet" in inspect.signature(obj.__init__).parameters
    }
    assert taking == set(BUILDERS)


@pytest.mark.parametrize("cls", list(BUILDERS), ids=lambda c: c.__name__)
def test_a_short_inlet_pulse_reaches_the_outlet(cls, simple_model):
    reactor = BUILDERS[cls](simple_model)
    sol = reactor.solve(
        jnp.zeros(2),
        (0.0, T_END),
        SAVED,
        inlet={"A": f"step(t - {PULSE[0]!r}) - step(t - {PULSE[1]!r})"},
    )
    total = sol.C_named("A") + sol.C_named("B")
    area = float(jnp.trapezoid(total, SAVED))
    assert area == pytest.approx(DOSE, rel=RTOL), f"{cls.__name__}: outlet carries {area:.4g}"
