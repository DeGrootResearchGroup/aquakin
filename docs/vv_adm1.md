# adm1

**Verified** against the BSM2 digester benchmark to its published precision.
**No comparison with measurements here**, and none of ADM1 against digester
data is held yet.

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

Batstone et al. (2015) review the research that followed ADM1's publication.
No study comparing ADM1 itself with digester measurements is held here yet.
Siegrist et al. (2002), which compared a sludge-digestion model with
laboratory and full-scale digesters, is a different model.

### In aquakin

No comparison with measurements here.

## Calibration checks

None.

## Limits

- Verified on the benchmark's steady state only, at 35 °C.

## Sources

Batstone, D.J. et al. (2002). *Anaerobic Digestion Model No. 1 (ADM1).* IWA
Scientific and Technical Report No. 13. Batstone, D.J., Puyol, D.,
Flores-Alsina, X. & Rodríguez, J. (2015). Mathematical modelling of anaerobic
digestion processes: applications and future needs. *Rev. Environ. Sci.
Biotechnol.* 14. Gernaey, K.V. et al. (2014). *Benchmarking of
Control Strategies for Wastewater Treatment Plants.* IWA Scientific and
Technical Report No. 23. Rosen, C. & Jeppsson, U. (2006). *Aspects on ADM1
Implementation within the BSM2 Framework.* Lund University. Siegrist, H.,
Vogt, D., Garcia-Heras, J.L. & Gujer, W. (2002). Mathematical model for meso-
and thermophilic anaerobic sewage sludge digestion. *Environ. Sci. Technol.*
36(5), 1113–1123.
