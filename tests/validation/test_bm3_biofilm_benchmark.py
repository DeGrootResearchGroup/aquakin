"""Validation: the growing IFAS/MBBR film reproduces IWA biofilm Benchmark 3.

BM3 is the multispecies benchmark of the IWA Task Group on Biofilm Modeling.
Aerobic heterotrophs, aerobic autotrophic nitrifiers and inert biomass share one
film on BM1's physical domain, competing for the same 500 um of space at a fixed
total density. The point of the benchmark is not the fluxes but the
**distribution**: how a model places the three types through the depth is what
distinguishes it, and nine one-dimensional solutions were published side by side.

The published models fall into three families. ``W`` and ``M1`` let the
distribution develop from the relative growth rates, so the slow-growing
nitrifiers accumulate away from the outer surface; ``M2``, ``E``, ``PV1`` and
``RS3`` impose an even distribution; ``RS1`` makes the types independent and
``RS2`` imposes a layering a priori. ``PV2`` used zero-order kinetics and the
benchmark excludes it from its own means, as this module does.

aquakin's growing film (``dynamic_thickness=True``) is a Wanner--Gujer film, so
it belongs to the first family: nothing imposes a distribution, and the species
sort themselves because production anywhere inside displaces material outward.
What is checked here is accordingly (a) that every output but one falls inside
the envelope the published models span, and (b) that the film lands in the
*family* the benchmark's own classification puts a natural-distribution model in.

**The reactor is a mixing volume.** The published flux is ``Q*(C_in - C)/A_f``,
which is the biofilm's only if nothing reacts in the bulk. An IFAS tank's bulk
does react, and detached biomass goes on degrading substrate there, so every
reaction is passed in ``biofilm_reactions`` to run them in the layers alone.

**The one open gap.** Nitrifier coverage comes out above every published model
in the standard and low-N cases (and at the top of the range in the high-N one),
with the inert coverage correspondingly low; the total is exact, so it is the
split that differs. The benchmark's own classification is reproduced -- this is
the direction ``W``, ``M1`` and ``RS2`` already differ from the rest in -- but
the magnitude is not. It is pinned below rather than tolerated silently, so a
change to the film's transport has to confront it. Ruled out as causes: the
layer count (the figures below are grid-converged), the matrix-mixing
coefficient and the reading of ``q_max,N`` (both move coverage and flux the same
way, while the published pair needs them moved oppositely), the seed composition
and the growth history (the steady state is reached from a heterotroph-only and
a nitrifier-only seed alike, and from a thin film grown out under a rate-driven
detachment law).

References
----------
Rittmann, B.E., Schwarz, A.O., Eberl, H.J., Morgenroth, E., Perez, J., van
Loosdrecht, M. & Wanner, O. (2004). Results from the multi-species Benchmark
Problem (BM3) using one-dimensional models. Water Science and Technology
49(11-12), 163-168.
Wanner, O. & Gujer, W. (1986). A multispecies biofilm model. Biotechnology and
Bioengineering 28(3), 314-328.
"""

import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant import Aeration, IFASUnit, Plant
from tests.conftest import FIXTURES

pytestmark = pytest.mark.validation

# --- the benchmark's physical domain (its Table 1) ---------------------------
Q = 0.02  # m3/d
V_R = 1.25e-3  # m3
A_F = 0.1  # m2
L_F = 5.0e-4  # m, the specified total thickness
RHO = 1.0e4  # gCODX/m3, the maximum biomass density
CS_IN = 30.0  # gCOD/m3
CO2_BULK = 10.0  # gO2/m3
L_L = 1.0e-8  # m, the boundary layer: effectively none
DIFFUSIVITY = jnp.array([1.0e-4, 1.7e-4, 2.0e-4, 0.0, 0.0, 0.0])  # SS SN SO2 XH XN XI

# The nitrifier's maximum specific utilization rate, qmax,N = mu_max,N/Y_N, is
# the benchmark's Table 4 entry; the fixture carries Y_N onto the nitrogen basis
# its own oxygen coefficient is written against, and mu_max,N follows.
Q_MAX_N = 2.2
Y_N = 0.063 * 4.57

#: Published Table 5 / 6 / 7, one row per model, excluding PV2 as the benchmark
#: does: (C_S, C_N, J_S, J_N, heterotrophs, nitrifiers, inerts).
PUBLISHED = {
    6.0: {  # Table 5, the standard case
        "W": (5.39, 1.59, 4.92, 0.88, 1.88, 0.79, 2.33),
        "M1": (4.84, 1.45, 5.03, 0.91, 2.02, 0.83, 2.15),
        "M2": (4.94, 2.30, 5.01, 0.74, 3.91, 0.32, 0.77),
        "E": (4.96, 2.32, 5.01, 0.74, 3.91, 0.31, 0.78),
        "PV1": (5.20, 1.76, 4.96, 0.85, 3.86, 0.36, 0.77),
        "RS1": (4.36, 1.62, 5.13, 0.88, 3.90, 0.36, 0.74),
        "RS2": (4.39, 1.65, 5.12, 0.87, 2.23, 0.84, 1.93),
        "RS3": (4.94, 2.20, 5.01, 0.76, 3.90, 0.33, 0.77),
    },
    30.0: {  # Table 6, a high influent N:COD ratio
        "W": (5.86, 18.93, 4.83, 2.21, 1.73, 1.07, 2.20),
        "M1": (5.35, 17.03, 4.93, 2.59, 1.83, 1.24, 1.93),
        "M2": (5.12, 20.61, 4.98, 1.88, 3.68, 0.72, 0.61),
        "E": (5.13, 20.83, 4.97, 1.83, 3.67, 0.70, 0.63),
        "PV1": (5.54, 17.59, 4.91, 2.48, 3.46, 0.93, 0.61),
        "RS1": (4.36, 6.74, 5.13, 4.65, 3.12, 1.42, 0.46),
        "RS2": (4.47, 19.77, 5.11, 2.05, 1.82, 1.74, 1.44),
        "RS3": (5.21, 18.41, 4.96, 2.32, 3.51, 0.87, 0.62),
    },
    1.5: {  # Table 7, a low influent N:COD ratio
        "W": (5.19, 0.48, 4.96, 0.14, 2.00, 0.21, 2.80),
        "M1": (4.66, 0.45, 5.07, 0.15, 2.14, 0.21, 2.65),
        "M2": (4.81, 1.17, 5.04, 0.01, 4.12, 0.01, 0.87),
        "E": (4.82, 1.20, 5.04, 0.00, 4.12, 0.00, 0.88),
        "PV1": (5.06, 1.18, 4.99, 0.00, 4.11, 0.00, 0.89),
        "RS1": (4.36, 1.20, 5.13, 0.00, 4.14, 0.00, 0.86),
        "RS2": (4.36, 0.53, 5.13, 0.13, 2.53, 0.14, 2.33),
        "RS3": (4.81, 1.20, 5.04, 0.00, 4.12, 0.00, 0.88),
    },
}

OUTPUTS = ("C_S", "C_N", "J_S", "J_N", "heterotrophs", "nitrifiers", "inerts")
CASES = {6.0: "standard", 30.0: "high N:COD", 1.5: "low N:COD"}


def published_range(cn_in, output):
    """Smallest and largest published value of one output, over the eight models."""
    column = [row[OUTPUTS.index(output)] for row in PUBLISHED[cn_in].values()]
    return min(column), max(column)


def published_mean(cn_in, output):
    """The benchmark's own column mean, which it classifies each model against."""
    column = [row[OUTPUTS.index(output)] for row in PUBLISHED[cn_in].values()]
    return sum(column) / len(column)


@pytest.fixture(scope="module")
def model():
    return aquakin.load_model_from_file(str(FIXTURES / "bm3_biofilm.yaml"))


def _solve(model, cn_in, n_layers=96, t_end=1500.0):
    """The benchmark case, run out to a steady biofilm; returns its seven outputs."""
    params = model.parameter_values(
        {"autotroph_metabolism.mu_max_N": Q_MAX_N * Y_N, "Y_N": Y_N}
    )
    feed = {"SS": CS_IN, "SN": cn_in, "SO2": CO2_BULK}
    unit = IFASUnit(
        name="film",
        model=model,
        volume=V_R,
        input_port_names=["in"],
        specific_surface_area=A_F / V_R,
        fill_fraction=1.0,
        biofilm_thickness=L_F,
        n_layers=n_layers,
        diffusivity=DIFFUSIVITY,
        boundary_layer=L_L,
        boundary_diffusivity=DIFFUSIVITY,
        conditions={"T": 293.15},
        # Oxygen is held at the stated bulk value rather than consumed from it.
        aeration=Aeration(kla=1.0e6, do_sat=CO2_BULK, species="SO2"),
        # The benchmark's reactor is a mixing volume: every reaction runs in the
        # film alone, so the published flux Q*(C_in - C)/A_f is the biofilm's.
        biofilm_reactions=list(model.reaction_names),
        dynamic_thickness=True,
        biofilm_density=RHO,
        detachment_law="balance",  # the thickness is specified, not predicted
        detachment_rate=0.0,
        biofilm_initial=model.concentrations(
            {"XH": 5000.0, "XN": 2500.0, "XI": 2500.0, **feed}
        ),
    )
    plant = Plant("bm3", time_unit="d")
    plant.add_unit(unit)
    plant.add_influent("feed", model.influent(feed, Q=Q), to="film.in")
    solution = plant.solve(
        t_span=(0.0, t_end), y0=plant.initial_state(), params=params,
        t_eval=jnp.asarray([t_end]),
    )
    rows, thickness = unit._split(jnp.asarray(np.asarray(solution.state)[-1]))
    rows, thickness = np.asarray(rows), float(thickness)
    dz = thickness / n_layers
    c_s, c_n = rows[0, model.species_index["SS"]], rows[0, model.species_index["SN"]]
    coverage = {
        name: float(np.sum(rows[1:, model.species_index[sp]]) * dz)
        for name, sp in (("heterotrophs", "XH"), ("nitrifiers", "XN"), ("inerts", "XI"))
    }
    return {
        "C_S": float(c_s),
        "C_N": float(c_n),
        "J_S": Q * (CS_IN - float(c_s)) / A_F,
        "J_N": Q * (cn_in - float(c_n)) / A_F,
        "thickness": thickness,
        **coverage,
    }


@pytest.fixture(scope="module")
def solved(model):
    return {cn_in: _solve(model, cn_in) for cn_in in sorted(PUBLISHED)}


@pytest.mark.parametrize("cn_in", sorted(PUBLISHED))
@pytest.mark.parametrize("output", ("C_S", "C_N", "J_S", "J_N", "heterotrophs", "inerts"))
def test_outputs_fall_inside_the_published_envelope(solved, cn_in, output):
    """Each output lands between the smallest and largest published value.

    The benchmark's own measure of agreement: eight one-dimensional models with
    different distribution assumptions bracket each quantity, and a model that
    belongs among them reports inside that bracket. Nitrifier coverage is the
    one output that does not and is checked separately.
    """
    low, high = published_range(cn_in, output)
    value = solved[cn_in][output]
    assert low <= value <= high, (
        f"{CASES[cn_in]} case: {output} = {value:.3f}, published range {low}-{high}"
    )


@pytest.mark.parametrize("cn_in", sorted(PUBLISHED))
def test_the_film_matches_the_models_that_let_the_distribution_develop(solved, cn_in):
    """Heterotroph coverage and COD removal agree with ``W`` and ``M1``.

    Those two are the published models that, like this one, impose no
    distribution: the slow growers accumulate away from the surface because the
    growth rates put them there. Agreeing with them on the heterotrophs -- the
    fraction that sets COD removal -- is the substantive claim, since the
    benchmark's spread on these quantities comes almost entirely from how much
    the other types dilute the heterotrophs near the surface.
    """
    got = solved[cn_in]
    for output, tol in (("heterotrophs", 0.05), ("J_S", 0.02), ("C_S", 0.05)):
        natural = [PUBLISHED[cn_in][m][OUTPUTS.index(output)] for m in ("W", "M1")]
        closest = min(abs(got[output] - v) / v for v in natural)
        assert closest < tol, (
            f"{CASES[cn_in]} case: {output} = {got[output]:.3f} is more than "
            f"{tol:.0%} from both W and M1 ({natural})"
        )


@pytest.mark.parametrize("cn_in", sorted(PUBLISHED))
def test_the_slow_growers_are_protected(solved, cn_in):
    """The benchmark's classification: more nitrifiers and inerts, fewer heterotrophs.

    This is how the benchmark separates the models that accumulate slow growers
    away from the outer surface (``W``, ``M1``, ``RS2``) from those that impose
    an even distribution: each sits on a definite side of the column mean. A
    film whose species did not sort by depth would fail every one of these.
    """
    got = solved[cn_in]
    assert got["heterotrophs"] < published_mean(cn_in, "heterotrophs")
    assert got["nitrifiers"] > published_mean(cn_in, "nitrifiers")
    assert got["inerts"] > published_mean(cn_in, "inerts")


@pytest.mark.parametrize("cn_in", sorted(PUBLISHED))
def test_the_film_holds_its_specified_thickness_and_density(solved, cn_in):
    """The three coverages sum to ``rho * L_f``, which is what BM3 fixes.

    The benchmark specifies the thickness and the maximum density, so their
    product is the total surface coverage every model must report. Here it is a
    result -- the thickness is a state and the species are advected -- so it is
    the sharpest check that the moving-boundary transport conserved biomass over
    a long solve.
    """
    got = solved[cn_in]
    assert got["thickness"] == pytest.approx(L_F, rel=1e-9)
    total = got["heterotrophs"] + got["nitrifiers"] + got["inerts"]
    assert total == pytest.approx(RHO * L_F, rel=1e-6)


@pytest.mark.parametrize(
    ("cn_in", "expected"), [(6.0, 1.14), (30.0, 1.74), (1.5, 0.26)]
)
def test_nitrifier_coverage_is_recorded_above_the_published_envelope(solved, cn_in, expected):
    """The open gap, pinned so it cannot drift unnoticed.

    Nitrifier coverage runs above every published model in the standard and
    low-N cases and at the top of the range in the high-N one. The direction is
    the benchmark's own -- the natural-distribution models already report the
    most nitrifiers -- but the magnitude is not reproduced, and the inert
    coverage is low by the same amount. The module docstring lists what has been
    ruled out. These are the current grid-converged values; a transport change
    that moves them must say which way and why.
    """
    assert solved[cn_in]["nitrifiers"] == pytest.approx(expected, rel=0.02)
