# precipitation_metal_phosphate (all three)

**Verified in part**: the rate law against the published one (at 25 °C), and
the equilibria against the closed form for strengite and Fe(OH)₃ coexisting.
**Compared with measurements, and missed:** residual phosphate at neutral pH is
set by an adsorption these models lack.

Chemical phosphorus removal by ferric and aluminium dosing: the phosphates
strengite and variscite, and the competing hydroxides ferrihydrite and
gibbsite, in the generalized precipitation framework of Kazadi Mbamba et al.
(2015). Three forms: `precipitation_metal_phosphate` (kinetic, power-law
driver), `_bounded` (kinetic, bounded driver) and `_equilibrium` (solved to
saturation equilibrium). Part of
[Verification and validation](model_validation.md).

## What it is for

The thermodynamics of iron and aluminium phosphate precipitation: which
minerals can form, and in what order, at a given pH and dose. Not for the
residual phosphate a dosed plant reaches at neutral pH.

## Verification

Every process rate, coefficient and dC/dt agrees with an independent
transcription of Kazadi Mbamba et al.'s rate law, written before the model file
was read, at 25 °C only. Not yet checked against a source that prints them: the
enthalpies of the acid–base constants, the solubility products taken from
Lindsay (1979), and the metals' rate constants, which the model files call fast
enough rather than sourced.

On the line where strengite and Fe(OH)₃ coexist, which the published
solubility products and acid constants give in closed form at 25 °C, the
equilibrium model lies on it at pH 4–7, and the kinetic and bounded models
relax onto it at pH 5 and 7, within 0.07 in log P. This checks the phosphate
speciation, the activity corrections and the equilibrium solve; it cannot
test the solubility products themselves, which the closed form shares with
the models.

```{figure} images/validation/precipitation_coexistence.png
:alt: dissolved phosphate against pH on the coexistence line, three precipitation models against the closed form
:width: 85%

The bounded model's solve at pH 5 can stop with a step-size failure on some
machines; the kinetic and equilibrium forms solve there.
```

## Validation

### In the literature

We have found no comparison of this structure (precipitation of the metal
phosphates and hydroxides, without adsorption) with measured residual
phosphate.
Smith et al. (2008, Fig. 1) found from titrations that FePO₄(s) does not form
above pH 5, and propose instead a model of phosphate complexation on hydrous
ferric oxide. Models that add adsorption and co-precipitation on hydrous
ferric oxide have been compared with measurements: Hauduc et al. (2015)
calibrated and validated one on Smith's and Szabó's experiments, and Kazadi
Mbamba et al. (2019) found simulated phosphorus within 5–10 % of the measured
in an iron-dosed pilot plant. These models do not have that adsorption.

### In aquakin

Against the ferric chemical-P experiments of Szabó et al. (2008), at 20 °C,
the residual phosphate (mg P/L) misses:

| Model | 17 jar tests, 11 min: model / measured | Fe/P 1.4, pH 6.8 jar, 20.5 min (measured about 0.6) | System A (0.62) | System B (0.50) |
|---|---|---|---|---|
| `precipitation_metal_phosphate` | 0.02–2.6, a factor of 4.3 (RMS of the log ratio) | 0.094 | 0.069 | 1.17 |
| `_bounded` | 1.3–370, median 28 | 3.95 | 0.079 | 1.66 |

The error has no fixed sign: too much removal at short contact, too little
with recycled sludge. `_equilibrium`, at Fe/P 1.4 and 4 mg P/L, leaves 0.047
at pH 6.0, rising to 0.82 at pH 7.0 and 4.0 (no removal) at pH 7.5. These
numbers come from a one-off comparison with Szabó's jar figures digitized;
it is not yet one of the validation tests, so it is not rerun on each change.

## Calibration checks

None.

## Limits

- No adsorption onto hydrous ferric oxide, so not for residual phosphate at
  neutral pH (see the [model catalogue](model_catalog.md)).
- The solubility products are checked only for consistency, not against
  measurements.

## Sources

- Batstone, D. & Flores-Alsina, X. (2022). *Generalised Physicochemical Model
  (PCM) for Wastewater Processes.* IWA Publishing, Table 3.3.
- Hauduc, H., Takács, I., Smith, S., Szabo, A., Murthy, S., Daigger, G.T. &
  Spérandio, M. (2015). A dynamic physicochemical model for chemical phosphorus
  removal. *Water Res.* 73, 157–170.
- Kazadi Mbamba, C., Batstone, D.J., Flores-Alsina, X. & Tait, S. (2015). A
  generalised chemical precipitation modelling approach in wastewater treatment
  applied to calcite. *Water Res.* 68, 342–353.
- Kazadi Mbamba, C., Lindblom, E., Flores-Alsina, X., Tait, S., Anderson, S.,
  Saagi, R., Batstone, D.J., Gernaey, K.V. & Jeppsson, U. (2019). Plant-wide
  model-based analysis of iron dosage strategies for chemical phosphorus
  removal in wastewater treatment systems. *Water Res.* 155, 12–25.
- Lindsay, W.L. (1979). *Chemical Equilibria in Soils.* Wiley, New York.
- Smith, S., Takács, I., Murthy, S., Daigger, G.T. & Szabó, A. (2008).
  Phosphate complexation model and its implications for chemical phosphorus
  removal. *Water Environ. Res.* 80(5), 428–438.
- Szabó, A., Takács, I., Murthy, S., Daigger, G.T., Licskó, I. & Smith, S.
  (2008). Significance of design and operational variables in chemical
  phosphorus removal. *Water Environ. Res.* 80(5), 407–416.
