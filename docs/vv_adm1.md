# adm1

**Verified in part**: against the BSM2 digester benchmark's steady state, to
its published precision; not yet rate by rate. **Validated in the literature**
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
its methane within 0.2 %. No rate-by-rate check against Batstone et al.'s
matrix yet.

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

- Verified on the benchmark's steady state only, at 35 °C.
- **The kinetic constants are the 35 °C values whatever `T` is.** Only the
  acid-base, Henry and gas constants follow it. A cooler digester then has less
  free ammonia to inhibit its acetate consumers, so they even grow about 25 %
  faster at 25 °C. A digester more than 5 °C from 35 °C therefore raises a
  `DigesterTemperatureWarning`, in a solve, in a steady state and in the
  `warnings` of `plant.check()`. For another temperature, set the rate constants
  yourself.
- A steady state whose acetate or hydrogen consumers are not growing is a
  digester that has failed, and the steady solvers warn with a
  `MethanogensNotGrowingWarning` naming them and the pH. A feed built by hand
  from measured sludge is the usual cause: at the default inert nitrogen content
  `N_I` (0.06 g N/g COD, the benchmark's), a third of the COD inert can take all
  the organic nitrogen, leaving too little protein, ammonium and alkalinity, and
  the digester sours (#1851). Set `N_I` from the sludge, then check the starting
  state.

## Sources

- Batstone, D.J. et al. (2002). *Anaerobic Digestion Model No. 1 (ADM1).* IWA
  Scientific and Technical Report No. 13.
- Batstone, D.J., Puyol, D., Flores-Alsina, X. & Rodríguez, J. (2015).
  Mathematical modelling of anaerobic digestion processes: applications and
  future needs. *Rev. Environ. Sci. Biotechnol.* 14.
- Gernaey, K.V. et al. (2014). *Benchmarking of Control Strategies for
  Wastewater Treatment Plants.* IWA Scientific and Technical Report No. 23.
- Rosen, C. & Jeppsson, U. (2006). *Aspects on ADM1 Implementation within the
  BSM2 Framework.* Lund University.
- Shang, Y., Johnson, B.R. & Sieger, R. (2005). Application of the IWA
  Anaerobic Digestion Model (ADM1) for simulating full-scale anaerobic sewage
  sludge digestion. *Water Sci. Technol.* 52(1–2), 487–492.
