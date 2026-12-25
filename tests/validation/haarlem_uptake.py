"""Which phosphate affinity of poly-P storage fits WWTP Haarlem's uptake batches:
the rules (issue #1824; owner, 2026-12-24).

Committed before Fig. 4b and 4c of Brdjanovic et al. (2000), which hold the
measured curves, were opened. What had been seen by then: the paper's text and
tables, among them the measured maximum uptake rates (``UPTAKE_RATE``), and that
the authors fitted their glycogen formation rate on these tests. Nothing in this
module changes after this commit; the readings go in a module of their own.

**Question.** How phosphate uptake slows as phosphate runs out, for three
candidates on an equal footing (``CANDIDATES``): 0.2 g P/m3 (Rieger et al. 2001,
mainly from the literature), 0.31 (``plantwide_bio_p``'s; its source, López-Vázquez
et al. 2009, lists it as a switch, not a measured affinity) and 3.1 (Murnleitner et
al. 1997, from Smolders et al. 1995, who fitted it on an acetate-fed enrichment
with another rate law). They run in ``plantwide_bio_p``'s own rate law, so this
judges the constant in that law, not the papers' models.

**Data.** The measured points of Fig. 4b (aerobic) and 4c (anoxic): settled
return sludge, 20 C, pH 7.0. Each is read twice from the page image. A point's
error is the larger of half the marker's height and the two readings'
difference, and of half the replicates' range where the figure shows
replicates. If it shows one run, a rejection must also hold with the error
doubled. The authors' model lines are not used.

**Model.** ``full_scale_diagnosis.level_variant`` in a closed batch of PAOs, the
electron acceptor in excess, growth affinity at the level's own. The batch
starts at the first measured phosphate. Its volatile solids are the steepest
measured decline over ``UPTAKE_RATE``. The sludge's stores and PAO share are not
reported for the batches, so every combination in ``starts`` is run and a
conclusion must hold in all of them.

**One fitted number per batch, candidate and start**: a factor on the poly-P
storage rate constants, by least squares over the points at or above ``FIT_ABOVE``
only, where the three candidates' storage terms differ by at most a quarter.
Below it everything is a prediction.

**Can a batch judge?** (``can_judge``) Only if it has at least 3 points at or
above ``FIT_ABOVE``, at least 3 below ``LOW`` while phosphate is still falling,
and, at two or more of those low points, predictions for 0.31 and 3.1 that
differ by more than twice the point's error, at every start. Otherwise the
batch is *undetermined*. If both are, so is the test, and Rieger et al.'s (2001)
own uptake batches are tried once under these rules; then it stops.

**Judging.** The root mean square of (predicted - measured) / error over the
points below ``FIT_ABOVE``, up to and including the first at which phosphate is
gone (at or below its error): *consistent* at 2 or less, *rejected* above 3,
*unclear* between.

A candidate is *supported* if it is consistent, and both others are rejected, in
every batch that can judge and at every start. 0.2 and 0.31 are expected to be
indistinguishable; if both are consistent and 3.1 is rejected, that is said, and
neither is chosen. Anything else is *no conclusion*.

**Whatever the outcome, no constant changes.** One plant's batches do not settle
a constant on which the sources differ.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize_scalar

import aquakin
from tests.plantwide_states import PH7, T20, state_vector

CANDIDATES = (0.2, 0.31, 3.1)  # g P/m3
FIT_ABOVE = 10.0  # g P/m3
LOW = 5.0  # g P/m3
CONSISTENT, REJECTED = 2.0, 3.0
#: The measured maximum uptake rates (p. 853), g P per g VSS and day.
UPTAKE_RATE = {"aerobic": 2.2e-3 * 24.0, "anoxic": 1.7e-3 * 24.0}
#: An electron acceptor that never runs out nor limits (g/m3).
EXCESS = 1.0e4

COD_PER_VSS = 1.42
#: The sludge's stores and the PAOs' share of the volatile solids' COD: (low,
#: central, high). Poly-P 0.18 g P/g COD and PHA 0.30 g COD/g COD are the authors'
#: *simulated* plant sludge (Table 6), low and high at half and 1.5 times; the PAO
#: share is this test's assumption.
POLY_P = (0.09, 0.18, 0.26)  # the level's maximum, 0.30 P-mol/C-mol, is 0.268
PHA = (0.15, 0.30, 0.45)
PAO_SHARE = (0.15, 0.30, 0.60)
#: Glycogen (g COD/g COD): just under the level's maximum (0.27 C-mol/C-mol, 0.249).
#: The authors' "normal value" is about 0.4, which the level cannot hold.
GLYCOGEN = 0.24


@dataclass(frozen=True)
class Batch:
    """A batch's measured points, in time order.

    Parameters
    ----------
    acceptor : {"aerobic", "anoxic"}
    hours, phosphate, error : array-like
        Time (h), phosphate and its error (g P/m3).
    replicated : bool
        Whether the errors include replicates.
    """

    acceptor: str
    hours: np.ndarray
    phosphate: np.ndarray
    error: np.ndarray
    replicated: bool = False


def starts():
    """Every combination of poly-P, PHA and PAO share."""
    return list(itertools.product(POLY_P, PHA, PAO_SHARE))


def volatile_solids(batch):
    """g VSS/m3: the steepest measured decline over the reported maximum rate."""
    decline = -np.diff(batch.phosphate) / (np.diff(batch.hours) / 24.0)
    return float(np.max(decline)) / UPTAKE_RATE[batch.acceptor]


class Simulator:
    """The batch on ``level_variant``: phosphate at the measured times."""

    def __init__(self, model):
        self.model = model
        self.reactor = aquakin.BatchReactor(
            model,
            aquakin.SpatialConditions.uniform(T=T20, pH=PH7),
            settings=aquakin.SolverSettings(rtol=1e-7, atol=1e-6),
        )

    def __call__(self, batch, affinity, factor, start):
        """Phosphate (g P/m3) at ``batch.hours`` for a storage affinity, a factor
        on the storage rate constants and a start (poly-P, PHA, PAO share)."""
        poly_p, pha, share = start
        pao = share * COD_PER_VSS * volatile_solids(batch)
        acceptor = {"SO2": EXCESS} if batch.acceptor == "aerobic" else {"SNO3": EXCESS}
        C0 = state_vector(
            self.model,
            {
                "XPAO": pao, "XPP": poly_p * pao, "XPHA_PAO_AC": pha * pao, "XGLY_PAO": GLYCOGEN * pao,
                "SPO4": float(batch.phosphate[0]), "SNH4": EXCESS, "SIC": EXCESS, **acceptor,
            },
        )  # fmt: skip
        params = self.model.default_parameters()
        params = params.at[self.model.param_index["KP_PAO_STO"]].set(affinity)
        for name in ("k_PP_PAO_AC", "k_PP_PAO_PR"):
            params = params.at[self.model.param_index[name]].multiply(factor)
        days = jnp.asarray((batch.hours - batch.hours[0]) / 24.0)
        solution = self.reactor.solve(C0, t_span=(0.0, float(days[-1])), t_eval=days, params=params)
        return np.asarray(solution.C_named("SPO4"))


def fitted(simulate, batch, affinity, start):
    """``(factor, predicted phosphate)``, the factor fitted at or above ``FIT_ABOVE``."""
    high = batch.phosphate >= FIT_ABOVE

    def misfit(log_factor):
        predicted = simulate(batch, affinity, float(np.exp(log_factor)), start)
        return float(np.sum(((predicted - batch.phosphate)[high] / batch.error[high]) ** 2))

    grid = np.linspace(np.log(1e-3), np.log(1e3), 37)
    best = int(np.argmin([misfit(x) for x in grid]))
    bounds = (grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)])
    factor = float(np.exp(minimize_scalar(misfit, bounds=bounds, method="bounded").x))
    return factor, simulate(batch, affinity, factor, start)


def judged_points(batch):
    """The points a candidate is judged on: below ``FIT_ABOVE``, up to and
    including the first at which phosphate is gone."""
    gone = np.flatnonzero(batch.phosphate <= batch.error)
    last = gone[0] if gone.size else len(batch.phosphate) - 1
    return (batch.phosphate < FIT_ABOVE) & (np.arange(len(batch.phosphate)) <= last)


def low_points(batch):
    """The judged points below ``LOW``."""
    return judged_points(batch) & (batch.phosphate < LOW)


def can_judge(batch, predictions):
    """Whether the batch can judge; ``predictions`` maps (affinity, start) to
    predicted phosphate."""
    if np.sum(batch.phosphate >= FIT_ABOVE) < 3 or np.sum(low_points(batch)) < 3:
        return False
    low = low_points(batch)
    return all(
        np.sum(np.abs(predictions[0.31, s] - predictions[3.1, s])[low] > 2.0 * batch.error[low]) >= 2
        for s in {start for _, start in predictions}
    )


def classify(batch, predicted):
    """``"consistent"``, ``"rejected"`` or ``"unclear"`` for one prediction. A
    rejection by an unreplicated batch must also hold with the error doubled."""
    at = judged_points(batch)
    rms = float(np.sqrt(np.mean(((predicted - batch.phosphate)[at] / batch.error[at]) ** 2)))
    if rms <= CONSISTENT:
        return "consistent"
    return "rejected" if rms > REJECTED * (1.0 if batch.replicated else 2.0) else "unclear"


def conclusion(classes):
    """The outcome of the batches that can judge.

    Parameters
    ----------
    classes : dict
        ``{affinity: [class, ...]}`` over every judging batch and start.

    Returns
    -------
    str
        ``"undetermined"`` (no batch can judge), ``"<affinity> supported"``,
        ``"0.2 or 0.31, not 3.1"`` or ``"no conclusion"``.
    """
    if not any(classes.values()):
        return "undetermined"
    always = {k: set(classes[k]) for k in CANDIDATES}
    for k in CANDIDATES:
        if always[k] == {"consistent"} and all(always[o] == {"rejected"} for o in CANDIDATES if o != k):
            return f"{k} supported"
    if always[0.2] == always[0.31] == {"consistent"} and always[3.1] == {"rejected"}:
        return "0.2 or 0.31, not 3.1"
    return "no conclusion"
