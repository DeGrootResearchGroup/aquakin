"""A recycle loop with no outlet is refused before anything is solved.

Every exit of such a loop returns to it, so the flow fed into it can never
leave: the recycle flow map has an eigenvalue of 1, its flows have no steady
value, and the solve would otherwise run out of integrator steps with a message
about stiff transients. Checked here: the refusal from each solve entry point,
the loop it names (only the units on it), a splitter whose exits all return to
the loop, and that a loop with a way out, pumped or split, still solves.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from aquakin.plant import CSTRUnit, Plant, RatioSplitter, SetpointSplitter
from aquakin.plant.errors import WiringError
from aquakin.plant.influent import InfluentSeries

T = {"T": 293.15}
NO_OUTLET = "has no outlet: every stream leaving it returns to it"


def _feed(net):
    return InfluentSeries(
        t=jnp.asarray([0.0, 1000.0]),
        Q=jnp.asarray([10.0, 10.0]),
        C=jnp.asarray([[1.0, 0.0], [1.0, 0.0]]),
        model=net,
    )


def _two_tank_loop(net, *, pre_tank=False):
    """feed -> [pre ->] a -> b -> back to a, and nothing leaves a or b."""
    p = Plant("closed", time_unit="s")
    if pre_tank:
        p.add_unit(CSTRUnit("pre", net, 50.0, ["inlet"], conditions=T))
    p.add_unit(CSTRUnit("a", net, 100.0, ["inlet", "back"], conditions=T))
    p.add_unit(CSTRUnit("b", net, 100.0, ["inlet"], conditions=T))
    if pre_tank:
        p.add_influent("feed", _feed(net), to="pre.inlet")
        p.connect("pre", "a.inlet")
    else:
        p.add_influent("feed", _feed(net), to="a.inlet")
    p.connect("a", "b.inlet")
    p.connect("b", "a.back")
    return p


def test_each_solve_entry_point_refuses_the_loop(simple_model):
    """The dynamic solve, the run to steady state, the steady-state solve and
    the forward sensitivity all refuse before integrating, naming the loop's
    units."""
    message = rf"the recycle loop through 'a', 'b' {NO_OUTLET}"
    with pytest.raises(WiringError, match=message):
        _two_tank_loop(simple_model).solve(t_span=(0.0, 1.0))
    with pytest.raises(WiringError, match=message):
        _two_tank_loop(simple_model).run_to_steady_state()
    with pytest.raises(WiringError, match=message):
        _two_tank_loop(simple_model).steady_state()
    plant = _two_tank_loop(simple_model)
    with pytest.raises(WiringError, match=message):
        plant.solve_sensitivity(
            plant.default_parameters(), ["simple_decay.A_to_B.k"], t_span=(0.0, 1.0)
        )


def test_the_message_names_only_the_units_on_the_loop(simple_model):
    """A tank upstream of the loop feeds it but is not part of it."""
    with pytest.raises(WiringError) as caught:
        _two_tank_loop(simple_model, pre_tank=True).solve(t_span=(0.0, 1.0))
    assert "the recycle loop through 'a', 'b' has no outlet" in str(caught.value)
    assert "'pre'" not in str(caught.value)


def test_a_splitter_whose_exits_all_return_is_not_an_outlet(simple_model):
    """a -> split, both halves back to a: the split shares the flow between two
    returns, and nothing leaves."""
    p = Plant("split_loop", time_unit="s")
    p.add_unit(CSTRUnit("a", simple_model, 100.0, ["inlet", "r1", "r2"], conditions=T))
    p.add_unit(RatioSplitter("split", simple_model, {"o1": 0.3, "o2": 0.7}))
    p.add_influent("feed", _feed(simple_model), to="a.inlet")
    p.connect("a", "split.in")
    p.connect("split.o1", "a.r1")
    p.connect("split.o2", "a.r2")
    with pytest.raises(WiringError, match=rf"through 'a', 'split' {NO_OUTLET}"):
        p.solve(t_span=(0.0, 1.0))


@pytest.mark.parametrize("returned", ["pumped", "split"])
def test_a_loop_with_a_way_out_still_solves(simple_model, returned):
    """A pump returning a set 4 of the 10 fed, or a splitter returning 40% of
    it, leaves the loop an outlet: it solves, and at steady state the flow out
    equals the flow in."""
    p = Plant("open", time_unit="s")
    p.add_unit(CSTRUnit("a", simple_model, 100.0, ["inlet", "back"], conditions=T))
    if returned == "pumped":
        p.add_unit(SetpointSplitter("split", simple_model, {"back": 4.0}, remainder_port="out"))
    else:
        p.add_unit(RatioSplitter("split", simple_model, {"back": 0.4, "out": 0.6}))
    p.add_influent("feed", _feed(simple_model), to="a.inlet")
    p.connect("a", "split.in")
    p.connect("split.back", "a.back")
    sol = p.solve(t_span=(0.0, 1.0), t_eval=jnp.asarray([0.0, 1.0]))
    out = p.stream(sol, "split.out")
    back = p.stream(sol, "split.back")
    assert np.asarray(out.Q)[-1] == pytest.approx(10.0, rel=1e-12)
    # Split: back = 0.4 (10 + back), so back = 4/0.6.
    assert np.asarray(back.Q)[-1] == pytest.approx(4.0 / 0.6 if returned == "split" else 4.0)
