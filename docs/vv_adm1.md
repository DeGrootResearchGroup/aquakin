# adm1

**Verified in part**: against the BSM2 digester benchmark's steady state, to
its published precision, and rate by rate against an independent simulator, at
35 °C. **Validated in the literature**
at full scale with its default constants (Shang et al. 2005); no comparison
with measurements here yet.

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

### In aquakin

No comparison with measurements here.

## Calibration checks

None.

## Limits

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

- Batstone, D.J. et al. (2002). *Anaerobic Digestion Model No. 1 (ADM1).* IWA
  Scientific and Technical Report No. 13.
- Batstone, D.J., Puyol, D., Flores-Alsina, X. & Rodríguez, J. (2015).
  Mathematical modelling of anaerobic digestion processes: applications and
  future needs. *Rev. Environ. Sci. Biotechnol.* 14.
- Gernaey, K.V. et al. (2014). *Benchmarking of Control Strategies for
  Wastewater Treatment Plants.* IWA Scientific and Technical Report No. 23.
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
