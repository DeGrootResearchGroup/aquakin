# adm1

**Verified in part**: against the BSM2 digester benchmark's steady state, to
its published precision, and rate by rate against an independent simulator, at
35 °C. **Validated in the literature** at full scale with its default constants
(Shang et al. 2005). **Compared here
with two laboratory digesters at short retention times**, after fitting a few
constants at longer ones: in one it **missed** (the methane and alkalinity were
predicted, but not the volatile fatty acids, the pH or, at 7 days, the effluent
COD); in the other the result was **partial** (the gas and acetate were
predicted, the propionate was not). With the shipped constants it did much
worse in both. No full-scale comparison here.

IWA Anaerobic Digestion Model No. 1 (Batstone et al. 2002), in the BSM2
implementation of Rosen & Jeppsson (2006). Part of
[Verification and validation](model_validation.md).

## What it is for

Anaerobic digestion of sewage sludge: hydrolysis, acidogenesis,
acetogenesis and methanogenesis, with the gas phase and the acid–base
equilibria.

## Verification

Against the BSM2 benchmark's published reference results, to the benchmark's
own precision: alone, as the BSM2 digester, its steady state is within 0.3 %;
inside the whole BSM2 plant (with `asm1`), the digester is within 0.5 % and
its methane within 0.2 %.

### Against another simulator

QSDsan (Li et al. 2022) is an independent open-source simulator that also
implements this model. With the same constants and states, and at the same pH,
the 19 biochemical and 3 gas transfer rates agree to round-off at 35 °C, and so
do the coefficients, apart from conventions. The differences:

- **aquakin's:** its pH balance counts carbonate, which the published model does
  not (see *Limits*).
- **QSDsan's:** exact atomic weights where the published model has 12 and 14;
  carbon contents computed from molecular formulas, within 0.3 % of the
  published rounded values; and a water vapour pressure from a property
  library, 1 % above the BSM2 formula.

They are choices, not errors. As shipped, the two put the BSM2 digester's
acetate and gas-phase carbon dioxide within 0.5 % of each other; with these made
equal, every state agrees within 0.01 %. This compares two implementations, so
it is verification; it says nothing about how well the model describes a
digester.

## Validation

### In the literature

Shang et al. (2005) ran ADM1 at steady state, with its suggested constants
unchanged, against the digesters of two full-scale municipal plants (36 °C,
hydraulic retention times of 15 and 21 days). The digested solids, volatile
solids, volatile solids destruction, biogas production and biogas yield were
within 10 % of the plant data at the smaller plant and within 2 % at the
larger. Two cautions: the digester feed's COD fractions were not measured but
estimated with a proprietary plant simulator, with half of the primary sludge
assumed to bypass disintegration; and the printed biogas yields (0.09–0.11 m³
per kg of volatile solids destroyed) are about a tenth of what a COD balance
gives, so the gas comparison is of the paper's own figures. Batstone et al.
(2015) review the research that followed ADM1's publication.

Batstone & Keller (2003) ran ADM1 with its suggested constants at two
industrial sites, a paper mill's upflow sludge-blanket reactor and a digester
at a gelatine plant. At the paper mill they compare the gas flow over six
months in a figure; the acetate prediction was "quite poor" until its
half-saturation constant was raised from 0.15 to 2 kg COD/m³, which they put
down to slow diffusion into the granules.

### In aquakin

**A laboratory test at shorter retention times: missed.** Izzett et al. (1992)
digested primary sludge in a stirred 14 L digester at 37 °C and five retention
times (printed in Sötemann et al. 2005). Four constants were fitted to the
results at 20, 15 and 12 days: one hydrolysis rate, the biodegradable share of
the feed, the acetate half-saturation constant and the nitrogen content of the
inerts. The model then predicted 10 and 7 days. The rules and the pass marks
were written down before the first run, and the predictions before the results
at 10 and 7 days were read. The trivial rule beside it assumes that nothing
changes from the fitted retention times.

| Quantity | Measured, 10 / 7 d | `adm1` | Trivial rule | Pass mark | Outcome |
|---|---|---|---|---|---|
| Effluent COD (g/L) | 20.5 / 23.6 | 18.5 / 20.5 | 18.9 / 20.1 | 10 % | **missed** at 7 d (−13 %) |
| Methane (g COD/d) | 33.2 / 47.0 | 31.1 / 45.5 | 34.9 / 53.0 | 10 % | met |
| Volatile fatty acids (mg COD/L) | 28 / 50 | 104 / 164 | 26 / 26 | factor of 2, or 50 | **missed** |
| pH | 7.11 / 7.12 | 6.90 / 6.82 | 7.16 / 7.16 | 0.15 | **missed** |
| Alkalinity (mg CaCO₃/L) | 1951 / 1882 | 2067 / 1837 | 2044 / 2044 | 15 % | met |
| Ammonium (mg N/L) | 404 / 511 | 437 / 388 | 427 / 423 | 10 % | no test; −24 % at 7 d |

Effluent COD with methane, volatile fatty acids, and pH with alkalinity were
the three groups that counted, and none passes as a whole. Ammonium did not
count, because the model and the trivial rule predict nearly the same. For the
fatty acids and the pH the trivial rule is nearer than the model.

What the fit does and does not say:

- The fatty acids and pH are already missed at 20 to 12 days (53–85 against
  23–28 mg COD/L, and about 0.2 pH units low), so these are not failures of
  the prediction to shorter times alone.
- The acetate half-saturation constant ended on the lowest value allowed,
  0.04 kg COD/m³: the data ask for less fatty acid than the model
  leaves anywhere in the published range. It is not an estimate of that constant.
- The hydrolysis rate (1.6 1/d) is not identified. It trades off against the
  biodegradable share (0.67), so neither should be reused.

Explanations found after the scoring, which change no result:

- The printed pH does not agree with the printed alkalinity and gas
  composition, which at equilibrium give about 6.9 at every retention time,
  close to the model. Sötemann et al. (2005) report the same inconsistency and
  trust the pH least, because carbon dioxide escapes on sampling.
- Most of the excess fatty acid is propionate, butyrate and valerate, whose
  constants were not fitted.
- The measured COD balance closes at 108 % at both 10 and 7 days. The model
  conserves COD, so it cannot match the effluent COD and the methane exactly
  at once.

With the shipped constants the same feeds acidify the digester at all five
retention times (see the first limit).

**A laboratory test of a step in load: partial, with propionate missed.**
Siegrist et al. (2002, Fig. 9a) fed municipal raw sludge to a stirred 28 L
digester at 35 °C and cut its retention time from 17.5 to 8.7 and then to
5.3 days. After fitting three constants to the first two retention times (the
degradable share of the feed and the half-saturation constants of acetate and
propionate), the model predicted the ten days measured at 5.3 days. The
hydrolysis rate was fixed beforehand at the paper's 0.25 1/d. The rules and
pass marks were again written down first, and the fit and the predictions were
made with the 5.3-day data hidden. The trivial rule assumes the same gas per
COD fed, and acids unchanged, from 8.7 days.

| Quantity at 5.3 d | Measured | `adm1`, fitted | `adm1`, shipped constants | Trivial rule | Pass mark | Fitted model |
|---|---|---|---|---|---|---|
| Gas, mean (L/d) | 45.0 | 43.3 | 57.3 | 53.9 | 10 % | met |
| Acetate, mean (mg COD/L) | 138 | 123 | 562 | 36 | factor of 1.5 | met |
| Acetate, highest (mg COD/L) | 169 | 133 | 601 | 48 | factor of 1.5 | met |
| Propionate, mean (mg COD/L) | 75 | 46 | 102 | 23 | factor of 1.5 | **missed** |
| Propionate, highest (mg COD/L) | 101 | 48 | 106 | 36 | factor of 1.5 | **missed** |

**With the shipped constants, acetate is about four times too high and gas 27 %
too high.** (Shipped here means all but the nitrogen content of the inerts,
which follows the feed's measured nitrogen; see the first limit. This run was
not scored. Its propionate is inside the pass mark at
5.3 days but about twice the measured level at 8.7 days.)

What the result does and does not say:

- The acetate result is about its size, not its course. The measured acids
  swing from day to day (acetate 161, then 77, then 169 mg COD/L, and 99 at the
  end), while the model rises and stays flat. The model's feed is constant; the
  paper does not print how the real one varied.
- The acetate half-saturation constant ended on its lower bound,
  0.04 kg COD/m³, so it is not identified, and the acetate result depends partly
  on the range it was given. At 8.7 days the fitted model was already too high
  (45 against 36 mg COD/L).
- The propionate miss does not come from the hydrolysis rate or from how the
  feed was read: it stays when either is changed and the model refitted.
  Siegrist et al. report that their own model also fell short of the measured
  propionate here. That remark was known when the pass mark was set, so the
  mark for propionate is not a blind one.
- The figure's axes, and the paper's own simulated lines for the first two
  retention times, were visible while the constants were fitted.

**The two tests side by side.** They agree on two things. At short retention
times the shipped constants leave far more acid than was measured, though not
in the same way: Izzett's digester acidifies completely, because of the
nitrogen in its hand-built feed, while Siegrist's, whose feed was given its
measured nitrogen, stays healthy with too much acetate. And in both the data
pull the acetate half-saturation constant to the bottom of its published range,
from the shipped 0.15 to 0.04 kg COD/m³. That is an observation from two
laboratory digesters, not a recommended value: neither test identifies the
constant.

## Calibration checks

None beyond the fits above.

## Limits

- **Set the nitrogen content of the inerts from your sludge when you build a
  feed by hand.** The shipped `N_I`, 0.06 g N/g COD, is the BSM2 benchmark's
  value, raised from the original ADM1's 0.028 to match the benchmark's `asm1`
  (Rosen & Jeppsson 2006). Inside a BSM2-type plant that is consistent. In a
  feed built from measured primary sludge, with about a third of the COD
  inert, it can assign nearly all the organic nitrogen to the inerts and leave
  almost none for protein. The ammonium and alkalinity then come out too low
  and the model digester acidifies, to about pH 4 with no methane (a
  dynamic run gives no warning). Baquerizo et al. (2021) use 0.038 for primary sludge. Check that
  the feed's protein is positive and that the predicted ammonium is near the
  measured one.
- **The kinetic constants are the 35 °C values whatever `T` is.** Only the
  acid-base, Henry and gas constants follow it. A cooler digester then has less
  free ammonia to inhibit its acetate consumers, so they even grow about 25 %
  faster at 25 °C. A digester more than 5 °C from 35 °C therefore raises a
  `DigesterTemperatureWarning`, in a solve of a plant, in a steady state and in the
  `warnings` of `plant.check()`. For another temperature, set the rate constants
  yourself.
- A steady state whose acetate or hydrogen consumers are not growing is a
  digester that has failed, and the steady solvers warn with a
  `MethanogensNotGrowingWarning` naming them and the pH. A feed built by hand
  from measured sludge is the usual cause: at the default inert nitrogen content
  `N_I` (0.06 g N/g COD, the benchmark's), a third of the COD inert can take all
  the organic nitrogen, leaving too little protein, ammonium and alkalinity, and
  the digester sours (#1851). Set `N_I` from the sludge, then check the starting
  state. A digester fed acetate alone, with no sugars, amino acids or fatty
  acids, gets the warning though it is healthy: little in its feed makes hydrogen,
  so its hydrogen users are few (about 0.0006 of the largest biomass at 20 days).
- Verified at 35 °C only.
- **Carbonate in the pH balance is an addition.** The charge balance that sets
  the pH counts carbonate (CO₃²⁻) as well as bicarbonate; Batstone et al. (2002)
  and Rosen & Jeppsson (2006) have bicarbonate only. It is kept on purpose, as
  the more complete chemistry. At the BSM2 digester's steady state (pH 7.26) it
  lowers the pH by 0.0006 and the acetate by 0.1 %. At pH 8.5 it lowers the pH by
  about 0.04, which raises the acetate uptake rate by about 6 % through the
  free-ammonia inhibition, so expect a small difference from other ADM1
  programs in a digester with much ammonia at high pH.

## Sources

- Baquerizo, G., Fiat, J., Buffiere, P., Girault, R. & Gillot, S. (2021).
  Modelling the dynamic long-term performance of a full-scale digester treating
  sludge from an urban WRRF using an extended version of ADM1. *Chem. Eng. J.*
  423, 128870.
- Batstone, D.J. et al. (2002). *Anaerobic Digestion Model No. 1 (ADM1).* IWA
  Scientific and Technical Report No. 13.
- Batstone, D.J. & Keller, J. (2003). Industrial applications of the IWA
  anaerobic digestion model No. 1 (ADM1). *Water Sci. Technol.* 47(12),
  199–206.
- Batstone, D.J., Puyol, D., Flores-Alsina, X. & Rodríguez, J. (2015).
  Mathematical modelling of anaerobic digestion processes: applications and
  future needs. *Rev. Environ. Sci. Biotechnol.* 14.
- Gernaey, K.V. et al. (2014). *Benchmarking of Control Strategies for
  Wastewater Treatment Plants.* IWA Scientific and Technical Report No. 23.
- Izzett, H.B., Wentzel, M.C. & Ekama, G.A. (1992). *The Effect of Thermophilic
  Heat Treatment on the Anaerobic Digestibility of Primary Sludge.* Research
  Report W76, Department of Civil Engineering, University of Cape Town.
- Li, Y., Zhang, X., Morgan, V.L., Lohman, H.A.C., Rowles, L.S., Mittal, S.,
  Kogler, A., Cusick, R.D., Tarpeh, W.A. & Guest, J.S. (2022). QSDsan: an
  integrated platform for quantitative sustainable design of sanitation and
  resource recovery systems. *Environ. Sci.: Water Res. Technol.* 8,
  2289–2303. Compared: QSDsan 1.5.5.
- Rosen, C. & Jeppsson, U. (2006). *Aspects on ADM1 Implementation within the
  BSM2 Framework.* Lund University.
- Shang, Y., Johnson, B.R. & Sieger, R. (2005). Application of the IWA
  Anaerobic Digestion Model (ADM1) for simulating full-scale anaerobic sewage
  sludge digestion. *Water Sci. Technol.* 52(1–2), 487–492.
- Siegrist, H., Vogt, D., Garcia-Heras, J.L. & Gujer, W. (2002). Mathematical
  model for meso- and thermophilic anaerobic sewage sludge digestion. *Environ.
  Sci. Technol.* 36(5), 1113–1123.
- Sötemann, S.W., van Rensburg, P., Ristow, N.E., Wentzel, M.C., Loewenthal,
  R.E. & Ekama, G.A. (2005). Integrated chemical/physical and biological
  processes modelling. Part 2: anaerobic digestion of sewage sludges. *Water
  SA* 31(4).
