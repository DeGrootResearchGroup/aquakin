"""The shipped ``uv_h2o2`` model against a full-scale UV/H2O2 reactor:
Audenaert et al. (2011), the five validation runs of Table 4 (p. 119).

**What the data are.** A full-scale UV/H2O2 reactor for water reuse at a
horticultural plant: four 205 W low-pressure lamps along four pipes, 7.3 L
irradiated, 1.2 cm between quartz sleeve and wall, treating secondary effluent
(p. 116). Five calibration runs and five validation runs, four to six months
apart, each at steady state: influent and effluent H2O2, UVA310 (total and
soluble) and pH. No micropollutant was measured ("no micro pollutant
concentrations were predicted, nor experimentally determined", p. 116), and
``uv_h2o2`` has no UVA310 or pH state, so the comparable output is the H2O2
consumed across the reactor.

**What it tests.** The paper finds the H2O2 concentration "a non-sensitive
variable", set by the incident light I0, the path length b and H2O2's
absorption and quantum yield, and I0 is fitted to this same reactor. So a pass
says that ``uv_h2o2``'s photolysis and H2O2 radical chemistry give the right net
H2O2 loss for a given light input. It says nothing about the OH exposure or the
micropollutant removal, the model's main use.

**How a run is set up** (fixed before the figures were read).

- Hydraulics: 25 CSTRs in series, from the authors' tracer test (p. 120), at
  each run's HRT (Table 4), solved to steady state.
- Light: the authors' volume-averaged Lambert-Beer photolysis, ``phi I0 (1 -
  10^-A) f_H2O2``, with ``A = b (eps_H2O2 [H2O2] + eps_HO2- [HO2-] + eps_UVA
  UVA310)`` from the run's influent (Table 3: b 1.2 cm, eps_H2O2 19.6, eps_HO2-
  228 M-1 cm-1, eps_UVA 2.04, phi 0.5) and the authors' I0 fitted on the
  calibration runs, 2.96e-5 einstein/(L s) (original model, p. 121). This sets
  each run's first-order photolysis constant, held at its influent value (H2O2
  is 4-12 % of A and UVA310 falls a few per cent).
- OH scavenging by the water: the authors' fitted NOM terms, ``k16 UVA310 +
  k19 TOC`` (k16 17,138 per cm-1 per s and k19 16,704 M-1 s-1, original model,
  p. 121-122); carbonate through ``uv_h2o2``'s own C_T chemistry, the total
  from the run's HCO3- and pH.
- Temperature: not reported; the validation runs were about 8 degC colder than
  the calibration runs (p. 122). ``uv_h2o2`` has no temperature dependence.

**The rules, fixed before the figures were read.** On the five validation
runs, with the H2O2 consumed = influent - effluent:

- (iii) against the measurements: the pooled ratio (sum of consumed, model /
  sum of consumed, measured) within [0.8, 1.25], and at least 80 % of the
  *informative* runs' effluent H2O2 inside the measured 95 % CI (plus the
  reading error). A run whose measured consumption has a 95 % CI (influent and
  effluent combined) that includes zero is uninformative for that count and is
  named; with fewer than three informative runs that rule gives no verdict.
- (i) against the authors' predicted consumption: the same pooled-ratio bounds.
- (ii) the authors' prediction against the measurements, by the same pooled
  ratio, so that a reader sees which miss is inherited.

The validation runs count as independent data only if both (iii) rules pass:
none of ``uv_h2o2``'s constants were fitted to this plant, but its light input
and NOM scavenging are the authors' values fitted on the calibration runs of the
same reactor. The calibration runs are recorded and not counted.

**How much the rule can see**, computed before the measured effluents were
read (``test_the_rule_cannot_see_the_radical_chemistry``): over the validation
runs, without HO2/O2- dismutation the consumption is 1.08 times the model's,
without OH + H2O2 0.99 times, and with I0 20 % lower or higher 0.82 or 1.18
times. All fall inside [0.8, 1.25]: this test cannot see the radical chemistry,
and only just sees a 20 % error in the light. Without dismutation one might
expect 1.5 times, as no HO2 then returns H2O2; but ``uv_h2o2`` has no OH + HO2,
so the HO2 simply accumulates (validation run 2's effluent: 2.5 uM with
dismutation, 209 uM without) and the carbonate radical then reacts with O2.-
rather than with H2O2 (that run's CO3- + H2O2 flux falls from 0.031 to
0.002 mM), which offsets part of the loss. Run 2, at 3.8 mM where H2O2 takes
most of the OH, consumes 1.29 times as much without dismutation, run 1 1.06
times, and runs 3-5 (at pH 8.1) at most 1.01 times.

**Results.** The figures' measured influents, used here, differ from Table 4's
nominal ones by at most 0.02 mM. Consumed H2O2 (mM) on the validation runs:

=====  =====  ======================  ==================
run    ours   measured (95 % CI)      authors' prediction
=====  =====  ======================  ==================
1      0.094  0.110 +/- 0.071         0.087
2      0.342  0.204 +/- 0.099         0.267
3      0.102  -0.030 +/- 0.064        0.107
4      0.348  0.231 +/- 0.103         0.348
5      0.486  0.341 +/- 0.188         0.475
=====  =====  ======================  ==================

- (iii) ``uv_h2o2`` **misses the validation data**: the pooled ratio is 1.60,
  and of the four informative runs only run 1's effluent lies inside the
  measured CI. Run 3 is uninformative: its measured effluent H2O2 is above its
  influent (a negative consumption, -0.030 mM, whose CI includes zero).
- (ii) **so does the published model**: its pooled ratio is 1.50. The authors
  note the slight underestimate of the effluent H2O2 and attribute it to the
  validation water being on average 8 degC colder than the calibration water
  (p. 123).
- (i) against the authors' prediction the pooled ratio is 1.07 (per run 1.07,
  1.28, 0.95, 1.00, 1.02). The excess grows with the dose (on the calibration
  runs 1.08 at 0.7 mM to 1.23 at 4 mM). A hand balance accounts for ours: the
  net loss is ``phi I0 f (1 - 10^-A) (1 + g)``, g in [0, 1] being the share of
  the OH that ends up costing H2O2 after dismutation returns half. For run 2 at
  its influent conditions that is 0.17-0.18 mM over 85 s for g = 0 and about
  0.36 for g = 1; ours, 0.342 (photolysis 0.172), is near g = 1, as expected at
  3.8 mM, where H2O2 takes most of the OH (0.274 mM of it, against 0.061 for
  bicarbonate). The authors' 0.267 is g about 0.5, below their run 4's (about
  0.77) at less than half the dose, which that balance does not predict. The
  difference from the authors at high dose is not explained.
- The test cannot see the radical chemistry, and OH exposure and
  micropollutant removal are untested.

The light and scavenging follow the authors' original model, which uses the
total UVA310 for both (p. 116): "For the original model, the absorbance of
the solution at 254 nm (A254) was calculated during each time step as follows:
A254 = b x (eps_H2O2 x [H2O2] + eps_HO2- x [HO2-] + eps_UVA310 x [UVA310])"
(Eq. 4), and "For describing UV shielding and radical scavenging with the
original model, one molar extinction coefficient, eps_UVA310 (cm-1/cm-1), and
a rate constant, k16 ((1/cm-1) s-1), were used, respectively."

The calibration runs (``CALIBRATION_FIGURE_6``), to which I0 was fitted, are
recorded and not counted: ours/measured 1.02 pooled, dominated by calibration
run 1, whose measured 0.33 mM (47 % of its influent) is four to five times
every model's 0.07-0.10; ours/authors 1.17; authors/measured 0.87.

References
----------
Audenaert, W.T.M., Vermeersch, Y., Van Hulle, S.W.H., Dejans, P., Dumoulin, A.
& Nopens, I. (2011). Application of a mechanistic UV/hydrogen peroxide model at
full-scale: sensitivity analysis, calibration and performance evaluation.
Chemical Engineering Journal 171, 113-126.
"""

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytestmark = pytest.mark.validation

#: Table 4 (p. 119): run, flow (L/s), HRT (s), influent H2O2 (mM), HCO3- (mM),
#: UVA310 total, soluble and particulate (1/cm), TOC (mM) and pH.
CALIBRATION_RUNS = [
    (1, 0.077, 95, 0.7, 4.46, 0.108, 0.056, 0.052, 1.7, 7.49),
    (2, 0.077, 95, 1.1, 4.46, 0.109, 0.059, 0.050, 1.7, 7.59),
    (3, 0.077, 95, 1.8, 4.41, 0.108, 0.060, 0.048, 1.7, 7.54),
    (4, 0.077, 95, 2.7, 4.41, 0.108, 0.060, 0.048, 1.7, 7.58),
    (5, 0.077, 95, 4.0, 4.41, 0.107, 0.059, 0.048, 1.7, 7.54),
]
VALIDATION_RUNS = [
    (1, 0.086, 85, 1.0, 2.59, 0.112, 0.051, 0.061, 1.9, 7.39),
    (2, 0.086, 85, 3.8, 2.59, 0.101, 0.046, 0.055, 1.9, 7.39),
    (3, 0.035, 212, 0.48, 6.172, 0.127, 0.070, 0.057, 2.0, 8.16),
    (4, 0.035, 212, 1.65, 5.987, 0.118, 0.061, 0.057, 2.9, 8.13),
    (5, 0.035, 212, 2.34, 6.099, 0.118, 0.058, 0.060, 2.4, 8.12),
]
#: Table 3 (p. 118) and the calibrated values of p. 121-122 (original model).
I0 = 2.96e-5  # einstein/(L s)
PATH = 1.2  # cm
PHI_H2O2 = 0.5  # mol/einstein
EPS_H2O2, EPS_HO2M, EPS_UVA310 = 19.6, 228.0, 2.04  # M-1 cm-1, and cm-1 per cm-1
K16, K19 = 17138.0, 16704.0  # per cm-1 per s, M-1 s-1
PKA_H2O2, PKA_H2CO3, PKA_HCO3 = 11.6, 6.3, 10.3
N_TANKS = 25
POOLED_BOUNDS = (0.8, 1.25)
WITHIN_CI_SHARE = 0.8
MIN_INFORMATIVE = 3

#: Fig. 9 (p. 123) and Fig. 6 (p. 121), per run: measured influent and its 95 %
#: CI half-width, measured effluent and its half-width, and the authors'
#: predicted effluent (mM). Read from the vector bars, scaled by the 0.5 mM
#: ticks (residual 0.0015 mM in Fig. 9, 0.0002 in Fig. 6); the CIs are the
#: error-bar lines, of three replicates.
VALIDATION_FIGURE_9 = [
    (1.0194, 0.0501, 0.9092, 0.0501, 0.9327),
    (3.8036, 0.0701, 3.5997, 0.0701, 3.5362),
    (0.4813, 0.0450, 0.5114, 0.0449, 0.3745),
    (1.6511, 0.1031, 1.4205, 0.0000, 1.3036),
    (2.3397, 0.1838, 1.9987, 0.0390, 1.8651),
]
CALIBRATION_FIGURE_6 = [
    (0.6985, 0.0236, 0.3687, 0.0234, 0.6310),
    (1.0992, 0.0235, 1.0213, 0.0000, 0.9930),
    (1.8014, 0.0234, 1.7091, 0.0236, 1.6347),
    (2.6986, 0.0235, 2.4609, 0.0236, 2.4681),
    (4.0000, 0.0236, 3.7198, 0.0406, 3.6809),
]
READING = 0.0015  # mM


def run_conditions(run, i0=I0):
    """A run's influent H2O2 and carbonate total (M), HRT (s), first-order H2O2
    photolysis constant (1/s), OH scavenging by the water (1/s) and pH."""
    _, _, hrt, h2o2_mm, hco3_mm, uva, _, _, toc_mm, ph = run
    h2o2 = h2o2_mm * 1e-3
    ho2m = 1.0 / (1.0 + 10.0 ** (PKA_H2O2 - ph))
    eps = EPS_H2O2 * (1.0 - ho2m) + EPS_HO2M * ho2m
    absorbance = PATH * (eps * h2o2 + EPS_UVA310 * uva)
    photolysis = PHI_H2O2 * i0 * (1.0 - 10.0 ** (-absorbance)) * PATH * eps / absorbance
    carbonate = hco3_mm * 1e-3 * (1.0 + 10.0 ** (PKA_H2CO3 - ph) + 10.0 ** (ph - PKA_HCO3))
    return dict(h2o2=h2o2, carbonate=carbonate, hrt=float(hrt), photolysis=photolysis,
                scavenging=K16 * uva + K19 * toc_mm * 1e-3, ph=ph)


_REACTORS = {}


def reactor(model):
    """A compiled steady state of the 25 tanks in series for many runs at once,
    one compile per model: ``f(params, C_in, HRT, fluence, scavenging, pH)``
    returns each run's effluent."""
    if model.name in _REACTORS:
        return _REACTORS[model.name]
    n = model.n_species

    def rhs(t, y, args):
        params, tau, c_in, fluence, scavenging, ph = args
        tanks = y.reshape(N_TANKS, n)
        cond = {"fluence_rate": jnp.reshape(fluence, (1,)), "OH_scavenging": jnp.reshape(scavenging, (1,)),
                "pH": jnp.reshape(ph, (1,))}
        reaction = jax.vmap(lambda c: model.dCdt(c, params, cond, 0))(tanks)
        upstream = jnp.concatenate([c_in[None], tanks[:-1]])
        return ((upstream - tanks) / tau + reaction).ravel()

    term = diffrax.ODETerm(rhs)

    def one(params, c_in, hrt, fluence, scavenging, ph):
        # Twelve residence times bring the effluent to its steady state.
        sol = diffrax.diffeqsolve(
            term, diffrax.Kvaerno5(), 0.0, 12.0 * hrt, 1e-3, jnp.tile(c_in, N_TANKS),
            args=(params, hrt / N_TANKS, c_in, fluence, scavenging, ph),
            stepsize_controller=diffrax.PIDController(rtol=1e-8, atol=1e-16), max_steps=400_000,
        )
        return sol.ys[-1].reshape(N_TANKS, n)[-1]

    _REACTORS[model.name] = jax.jit(jax.vmap(one, in_axes=(None, 0, 0, 0, 0, 0)))
    return _REACTORS[model.name]


def consumed_h2o2(model, runs, params=None, i0=I0):
    """Each run's H2O2 consumed across the reactor (mM)."""
    params = model.default_parameters() if params is None else params
    k_photo = float(params[model.param_index["H2O2_photolysis.k_photo"]])
    conds = [run_conditions(run, i0) for run in runs]
    zero = dict.fromkeys(model.species, 0.0)
    c_in = jnp.stack([model.concentrations({**zero, "H2O2": c["h2o2"], "C_T": c["carbonate"]}) for c in conds])
    out = reactor(model)(
        params,
        c_in,
        jnp.asarray([c["hrt"] for c in conds]),
        jnp.asarray([c["photolysis"] / k_photo for c in conds]),
        jnp.asarray([c["scavenging"] for c in conds]),
        jnp.asarray([c["ph"] for c in conds]),
    )
    h2o2 = model.species.index("H2O2")
    return 1e3 * (np.array([c["h2o2"] for c in conds]) - np.asarray(out)[:, h2o2])


@pytest.mark.slow  # five 25-tank steady states of the five runs, about 4 minutes
def test_the_rule_cannot_see_the_radical_chemistry(uv_h2o2):
    """Over the validation runs, removing HO2/O2- dismutation or OH + H2O2, or
    changing I0 by 20 %, moves the pooled consumption by less than the
    acceptance band: computed before the measured effluents were read, this
    says what a pass of the H2O2 rule can and cannot show."""
    p0 = uv_h2o2.default_parameters()
    base = consumed_h2o2(uv_h2o2, VALIDATION_RUNS).sum()

    def without(*names):
        p = p0
        for name in names:
            p = p.at[uv_h2o2.param_index[name]].set(0.0)
        return consumed_h2o2(uv_h2o2, VALIDATION_RUNS, params=p).sum() / base

    no_dismutation = without("HO2_dismutation.k_HO2_HO2", "HO2_O2_dismutation.k_HO2_O2")
    no_oh_h2o2 = without("OH_H2O2.k_OH_H2O2", "OH_H2O2.k_OH_HO2m")
    light = [consumed_h2o2(uv_h2o2, VALIDATION_RUNS, i0=I0 * s).sum() / base for s in (0.8, 1.2)]
    # The model's own numbers (rtol 1e-8 solve): recorded to 0.5 % of each.
    assert no_dismutation == pytest.approx(1.080, rel=5e-3)
    assert no_oh_h2o2 == pytest.approx(0.987, rel=5e-3)
    assert light == pytest.approx([0.816, 1.177], rel=5e-3)
    low, high = POOLED_BOUNDS
    assert all(low <= r <= high for r in (no_dismutation, no_oh_h2o2, *light))


def with_measured_influent(runs, figure):
    """``runs`` with the figure's measured influent H2O2 in place of Table 4's."""
    return [run[:3] + (row[0],) + run[4:] for run, row in zip(runs, figure, strict=True)]


def scores(ours, figure):
    """The rules on ``ours`` (consumed, mM) against ``figure``: the pooled
    ratios against the measurements and the authors, the authors' against the
    measurements, the informative runs and which of those our effluent lies
    in the measured CI of."""
    fig = np.asarray(figure)
    measured, predicted = fig[:, 0] - fig[:, 2], fig[:, 0] - fig[:, 4]
    informative = np.abs(measured) > np.hypot(fig[:, 1], fig[:, 3])
    inside = np.abs(fig[:, 0] - ours - fig[:, 2]) <= fig[:, 3] + READING
    return dict(
        ours_measured=float(ours.sum() / measured.sum()),
        ours_authors=float(ours.sum() / predicted.sum()),
        authors_measured=float(predicted.sum() / measured.sum()),
        informative=informative,
        inside=inside[informative],
    )


@pytest.fixture(scope="module")
def validation_consumed(uv_h2o2):
    return consumed_h2o2(uv_h2o2, with_measured_influent(VALIDATION_RUNS, VALIDATION_FIGURE_9))


def test_uv_h2o2_misses_the_validation_runs_as_the_published_model_does(validation_consumed):
    """On the five validation runs ``uv_h2o2`` consumes 1.60 times the measured
    H2O2 (pooled) and lies inside the measured CI in one of the four informative
    runs (run 3, whose measured effluent is above its influent, is not
    informative): both (iii) rules miss. The published model misses by 1.50,
    and ours is 1.07 times the authors' prediction, inside the band."""
    s = scores(validation_consumed, VALIDATION_FIGURE_9)
    low, high = POOLED_BOUNDS
    assert s["informative"].tolist() == [True, True, False, True, True]
    assert s["inside"].tolist() == [True, False, False, False]
    assert s["inside"].mean() < WITHIN_CI_SHARE and s["informative"].sum() >= MIN_INFORMATIVE
    assert not low <= s["ours_measured"] <= high
    assert low <= s["ours_authors"] <= high
    # Recorded to 5 %: a change detector for the model, not a measurement tolerance.
    assert s["ours_measured"] == pytest.approx(1.604, rel=0.05)
    assert s["ours_authors"] == pytest.approx(1.070, rel=0.05)
    assert s["authors_measured"] == pytest.approx(1.500, abs=5e-3)  # from the figure alone
    np.testing.assert_allclose(validation_consumed, [0.0943, 0.3424, 0.1015, 0.3478, 0.4864], rtol=0.05)
