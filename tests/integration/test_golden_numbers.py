"""Every shipped model and benchmark plant still gives its recorded numbers.

A change that moves any of them -- a rate expression, a parameter default, a
solver detail, a plant wiring -- fails here, on the pull request that made it,
naming each number that moved and by how much. If the move is meant, rewrite
the record with ``python scripts/update_golden.py <name>`` and say why in the
pull request; the owner approves it with ``numbers-changed-approved`` (a change
to the numbers a shipped model gives is the owner's decision, ``CLAUDE.md``).
What is recorded and how closely it must match: ``tests/golden_numbers.py``.
"""

import json

import pytest

from tests import golden_numbers as golden

#: Shipped models whose batch solve is too slow for the fast tier, and why. Each
#: is checked in full under ``slow`` and by its rates and ``dCdt`` in the fast
#: tier, which run the same rate expressions and inner solves.
SLOW_BATCH = {
    # About 40 s: its relaxation rates re-solve the coupled precipitation
    # equilibrium on every right-hand side, and the batch tolerances
    # (golden_numbers.BATCH_RTOL) take thousands of them. Its rates and dCdt
    # run that equilibrium solve once, in a few seconds.
    "precipitation_metal_phosphate_equilibrium",
}


def _check(name, recorded=None, computed=None):
    recorded = golden.read(name) if recorded is None else recorded
    computed = golden.values(name) if computed is None else computed
    problems = golden.differences(recorded, computed)
    assert not problems, (
        f"{name} no longer gives its recorded numbers:\n  "
        + "\n  ".join(problems[:20])
        + (f"\n  ... and {len(problems) - 20} more" if len(problems) > 20 else "")
        + f"\nIf this is meant, run `python scripts/update_golden.py {name}` and get the "
        "owner's numbers-changed-approved label."
    )


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=pytest.mark.slow) if name in SLOW_BATCH else name
        for name in golden.shipped_model_names()
    ],
)
def test_a_shipped_model_gives_its_recorded_numbers(name):
    _check(name)


@pytest.mark.parametrize("name", sorted(SLOW_BATCH))
def test_a_slow_batch_model_gives_its_recorded_rates(name):
    """The fast-tier check of a ``SLOW_BATCH`` model: its rates and ``dCdt`` at
    the default state, against the same record."""
    recorded = {k: v for k, v in golden.read(name).items() if k != "batch_end"}
    _check(name, recorded, golden.model_values(name, batch=False))


def test_bsm1_gives_its_recorded_steady_state():
    _check("bsm1")


@pytest.mark.slow
def test_a2o_gives_its_recorded_steady_state():
    """About 30-35 s (the 233-state plant's steady state from its warm start),
    over the fast tier's 30 s budget, so it runs with the slow tier. On a pull
    request, the ``asm2d`` record checks ASM2d's rates, BSM1's record the
    plant steady-state solve, and ``test_a2o.py`` the A2O wiring."""
    _check("a2o")


@pytest.mark.slow
def test_bsm2_gives_its_recorded_steady_state():
    """About 40-50 s, so it runs with the slow tier: on merge to main and on a
    full-ci pull request."""
    _check("bsm2")


def test_every_shipped_model_and_plant_has_a_record_and_nothing_else_does():
    expected = {*golden.shipped_model_names(), *golden.PLANTS}
    recorded = {p.stem for p in golden.GOLDEN.glob("*.json")}
    assert recorded == expected, (
        f"missing: {sorted(expected - recorded)}; without a model: {sorted(recorded - expected)}. "
        "Write a new model's record with scripts/update_golden.py."
    )


def test_each_example_project_keeps_its_flowsheet_fingerprint():
    """A saved study records its plant's fingerprint and goes stale when it
    moves, so a change to how a spec is read or digested must leave an
    unchanged flowsheet's fingerprint where it was."""
    recorded = json.loads(golden.FINGERPRINTS.read_text())
    computed = golden.project_fingerprints()
    assert computed, "no example project found"
    moved = sorted(k for k in recorded.keys() | computed.keys() if recorded.get(k) != computed.get(k))
    assert not moved, (
        f"the flowsheet fingerprint of {moved} moved, so every saved study of those plants "
        "would turn stale on upgrade. Leave a new setting out of the written spec at its "
        "default (`written_when_set`); if the format is meant to change, run "
        "`python scripts/update_golden.py --fingerprints` and get the owner's "
        "numbers-changed-approved label."
    )


# --- the comparison itself ----------------------------------------------------


def test_differences_names_what_moved_and_ignores_round_off():
    recorded = {"dCdt": {"A": 1.0, "B": 2.0, "Z": 0.0}, "steady": {"tank": {"S": 10.0}}}
    # Round-off: 1e-8 relative, and a zero moving by a few ulps of the largest value.
    same = {"dCdt": {"A": 1.0 + 1e-8, "B": 2.0, "Z": 1e-15}, "steady": {"tank": {"S": 10.0}}}
    assert golden.differences(recorded, same) == []
    moved = {"dCdt": {"A": 1.001, "B": 2.0, "Z": 1e-12, "C": 0.0}, "steady": {"tank": {"S": 10.1}}}
    assert golden.differences(recorded, moved) == [
        "dCdt.C: in only one of the record and the computed values",
        "dCdt.A: recorded 1.0, now 1.001 (relative change 1.0e-03)",
        "dCdt.Z: recorded 0.0, now 1e-12 (change 1.0e-12)",
        "steady.tank.S: recorded 10.0, now 10.1 (relative change 1.0e-02)",
    ]
