"""What a check says (:mod:`aquakin.integrate.checks`), and the steady-state check on
right-hand sides whose steady states and growth rates are known in closed form
(:mod:`aquakin.integrate.steady_check`)."""

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.integrate.checks import CheckFinding, CheckReport, warn_failed
from aquakin.integrate.steady_check import GROWTH_PER_DAY, SteadyCase, check_steady

OK = CheckFinding("a", "ok", "fine")
OPEN = CheckFinding("b", "could not tell", "two answers")
SUSPECT = CheckFinding("c", "suspect", "odd")
FAILED = CheckFinding("d", "failed", "wrong by 3")


@pytest.mark.parametrize("findings, status, reasons", [
    ((OK,), "ok", ""),
    ((OK, OPEN), "ok", ""),
    ((OPEN, SUSPECT), "suspect", "odd"),
    ((SUSPECT, FAILED, OK), "failed", "odd; wrong by 3"),
])
def test_the_worst_finding_is_the_word(findings, status, reasons):
    report = CheckReport(findings)
    assert report.status == status and report.reasons() == reasons


def test_a_report_prints_its_word_and_every_finding():
    lines = str(CheckReport((OK,)).adding(FAILED)).splitlines()
    assert lines[0] == "failed"
    assert [line.split() for line in lines[1:]] == [["ok", "a", "fine"], ["failed", "d", "wrong", "by", "3"]]


def test_only_a_failed_report_warns():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_failed("It", CheckReport((SUSPECT, OPEN)), "Look.")
    with pytest.warns(aquakin.CheckWarning, match=r"^It failed a check, so it is not converged: wrong by 3\. Look\. check=False"):
        warn_failed("It", CheckReport((FAILED,)), "Look.")


def _check(rhs, state, start, *, per_day=1.0, blocks=(), clamped=True):
    state, start = np.asarray(state, dtype=float), np.asarray(start, dtype=float)
    dynamics = jax.jit(lambda y: (rhs(y), jax.jacfwd(rhs)(y)))
    rate, jacobian = (np.asarray(part) for part in dynamics(state))
    return check_steady(SteadyCase(
        state=state, start=start, rate=rate, jacobian=jacobian, dynamics=dynamics, per_day=per_day, name=lambda i: f"y{i}", blocks=blocks,
        clamped=np.broadcast_to(clamped, state.shape),
    ))  # fmt: skip


def _found(report):
    return {finding.name: finding.status for finding in report.findings}


def _chemostat(unit):
    """Monod growth at D = 0.5 on a feed of 100 g/m3, in ``unit`` of a g/m3: washed out, the
    biomass grows by 2 * 100 / 110 - 0.5 = 1.318 per day."""

    def rhs(y):
        S, X = y / unit
        mu = 2.0 * S / (10.0 + S)
        return jnp.array([0.5 * (100.0 - S) - mu * X / 0.5, (mu - 0.5) * X]) * unit

    return rhs


@pytest.mark.parametrize("unit", [1.0, 1e-3, 1e3], ids=["g", "kg", "mg"])
@pytest.mark.parametrize("left", [3e-10, 1e-25, 0.0, -1e-12])
def test_a_washed_out_chemostat_fails_in_any_unit(unit, left):
    """#1471: washout was reported converged, in kg/m3 from any start. However little of the
    biomass is left, the start held it. At zero or below the growth is not in the rates, and
    the caller takes the Jacobian a trace above (``lifted``), as here."""
    from aquakin.integrate.steady_check import lifted, sizes

    rhs, start = _chemostat(unit), np.array([100.0, 1e-3]) * unit
    state = np.array([100.0, left]) * unit
    mask = np.ones(2, dtype=bool)
    at = lifted(state, start, sizes(state, start, ()), mask)
    assert (at[1] > 0.0) and (at[1] == state[1] or left <= 0.0)
    report = _check(rhs, at, start)
    assert _found(report) == {"stays put": "failed", "at rest": "ok"}
    assert "grows by 132 % per day, most in y1" in report.reasons()


def test_the_healthy_chemostat_passes():
    """S = 10 / 3 and X = 0.5 (100 - S), by hand."""
    S = 10.0 / 3.0
    report = _check(_chemostat(1.0), [S, 0.5 * (100.0 - S)], [100.0, 1e-3])
    assert report.status == "ok"


def test_a_biomass_the_start_did_not_hold_is_not_missed():
    """A plant started without an organism stays without it."""
    assert _check(_chemostat(1.0), [100.0, 0.0], [90.0, 0.0]).status == "ok"


@pytest.mark.parametrize("left, status", [(0.005, "ok"), (0.02, "failed")])
def test_the_distance_from_rest_is_a_part_of_the_state_on_any_clock(left, status):
    """``dy/dt = -k (y - 5)``: a state ``left`` of itself from 5, with the clock in days and in
    seconds, where the rate alone is 86 400 times smaller (#2016)."""
    y = 5.0 / (1.0 - left)
    for per_day in (1.0, 86400.0):
        report = _check(lambda y, k=0.1 / per_day: -k * (y - 5.0), [y], [50.0], per_day=per_day)
        assert _found(report) == {"stays put": "ok", "at rest": status}
    if status == "failed":
        assert report.reasons() == "y0 would still move by 1.98 % of its size"  # 0.1 / 0.101 of 2 %: 1000 days ahead


@pytest.mark.parametrize("state, status", [(0.4, "ok"), (0.6, "failed")])
def test_what_is_washing_out_is_measured_against_what_the_start_held(state, status):
    """An inert substance the feed does not bring falls for ever, always its whole size from
    zero: it has gone once less than 1 % of the start's 50 is left. One that falls to 5 from
    the same start is held to 1 % of itself."""
    assert _check(lambda y: -0.1 * y, [state], [50.0]).status == status
    assert _check(lambda y: -0.1 * (y - 5.0), [5.0 + state], [50.0]).status == "failed"


def test_a_state_is_measured_against_its_own_block():
    """0.02 of a state near 1e-3 kg/m3 from rest, beside another unit's 1e5 g/m3."""
    def rhs(y):
        return -0.1 * (y - jnp.array([1e5, 1e-3]))

    state, start = [1e5, 1.02e-3], [1e5, 0.0]
    assert _check(rhs, state, start).status == "ok"
    assert _check(rhs, state, start, blocks=[np.array([0]), np.array([1])]).status == "failed"


@pytest.mark.parametrize("below, status", [(-1.0, "could not tell"), (2.0, "failed")])
def test_a_growth_counts_only_if_the_states_close_by_show_it(below, status):
    """Where a rate switches, the derivative at the state takes one side of it: here the upper,
    where a disturbance grows by 3 per day. A settler whose layers hold the same solids does
    this, at BSM1's published steady state for one. What grows on both sides is reported at the
    slower rate, without what the switch adds."""
    def rhs(y):
        return jnp.where(y >= 1.0, 3.0, below) * (y - 1.0)

    report = _check(rhs, [1.0], [2.0])
    assert report.findings[0].status == status
    said = {"could not tell": "on one side of it only", "failed": "grows by 200 % per day, most in y0"}
    assert said[status] in report.findings[0].detail


def test_a_spiral_that_grows_fails():
    """A complex pair of eigenvalues, 0.2 +/- 3i, of a state that may be negative."""
    A = jnp.array([[0.2, 3.0], [-3.0, 0.2]])
    report = _check(lambda y: A @ y, [0.0, 0.0], [1.0, 1.0], clamped=False)
    assert _found(report)["stays put"] == "failed" and "20 % per day" in report.reasons()


def test_a_conserved_amount_at_rest_passes_and_one_that_piles_up_fails():
    """Two states that exchange, whose sum nothing changes: the Jacobian is singular. Fed
    0.1 per day, each gains 50 in the 1000 days looked ahead, 25 times its 2."""
    def exchange(y, fed=0.0):
        return jnp.array([y[1] - y[0], y[0] - y[1] + fed])

    assert _check(exchange, [2.0, 2.0], [1.0, 3.0]).status == "ok"
    report = _check(lambda y: exchange(y, 0.1), [2.0, 2.0], [1.0, 3.0])
    assert report.reasons() == "y1 would still move by 25 times its size"


@pytest.mark.parametrize("rate, status", [(1e-6, "ok"), (1e-4, "failed")])
def test_a_rest_too_far_ahead_to_reach_does_not_count(rate, status):
    """A state that makes for 10 times itself, at ``rate`` of the way per day. In the
    1000 days looked ahead it moves by 0.9 % of itself at the slower, and by 86 % at the faster."""
    assert _found(_check(lambda y: -rate * (y - 10.0), [1.0], [1.0]))["at rest"] == status


@pytest.mark.parametrize("switches", [1, 6, 12])
def test_switches_that_do_not_depend_on_each_other_are_settled_one_by_one(switches):
    """Each rate switches on its own, and about one state close by in ``2**switches`` is on
    the right side of all of them. A growth on both sides of its switch still fails, alone."""
    below = np.full(switches, -1.0)
    rhs = lambda b: lambda y: jnp.where(y >= 1.0, 700.0, b) * (y - 1.0)
    state, start = np.ones(switches), np.full(switches, 2.0)
    assert _check(rhs(below), state, start).findings[0].status == "could not tell"
    grows = np.append(below[1:], 0.05)
    found = _check(rhs(grows), state, start).findings[0]
    assert found.status == "failed"
    assert f"grows by 5 % per day, most in y{switches - 1}" in found.detail


def test_a_growth_of_exactly_the_limit_passes():
    """It makes the step to rest singular, and is not above the limit."""
    assert _check(lambda y: GROWTH_PER_DAY * (y - 1.0), [1.0], [2.0]).status == "ok"


def test_a_held_state_is_at_rest():
    """A state nothing moves (a film's fixed biomass) has a row of zeros and a zero rate."""
    assert _check(lambda y: jnp.array([0.0 * y[0], -y[1]]), [7.0, 0.0], [7.0, 1.0]).status == "ok"


def test_rates_that_are_not_finite_fail():
    report = _check(lambda y: jnp.sqrt(y) / y - 1.0, [0.0], [1.0])
    assert _found(report) == {"stays put": "could not tell", "at rest": "failed"}


def test_derivatives_that_are_nowhere_finite_cannot_tell():
    stays = _check(lambda y: y * jnp.nan, [1.0], [1.0]).findings[0]
    assert (stays.status, stays.detail) == ("could not tell", "the rates' derivatives are not finite")


def test_an_empty_state_passes():
    assert _check(lambda y: y, np.zeros(0), np.zeros(0)).status == "ok"
