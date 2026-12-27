# The plant-wide bio-P level on an A2O

`a2o_comparison.py` runs the plant-wide model's bio-P level
(`../models/plantwide_bio_p.yaml`) and the shipped `asm2d` on the same A2O
(`aquakin.plant.build_a2o`, ideal clarifier: the plant-wide model has no TSS state yet) with ASM2d's default influent, and prints, at each
steady state, the end of the anaerobic zone (fermentable substrate, VFA,
phosphate), the PAOs and the effluent phosphate. Run it as a script (about 10
minutes). `tests/validation/test_plantwide_bio_p_a2o.py` checks the results.

This compares two models, not a model with a plant. Against measurements at two
full-scale plants (WWTP Hardenberg and WWTP Holten) the level fails the
acceptance rules set beforehand: it leaves too much nitrate at the first and
does not nitrify at the second
(`tests/validation/test_plantwide_bio_p_full_scale.py`).

## The plant-wide influent

ASM2d's influent, species by species, with:

- its one VFA split into acetate and propionate, 75% / 25% by default (sewage
  VFA carries a propionate share; all acetate is a sensitivity case);
- alkalinity as inorganic carbon (1 mol per mol, 12 g C).

The reactors start from ASM2d's healthy mixed liquor, with PAO glycogen added
and both GAO groups at 50 g COD/m3, so the PAO / GAO competition starts from
both sides.

## Reading a steady state of this model

A steady state with no GAOs is an equilibrium whether or not GAOs can invade
it, and they invade slowly (a fraction of a percent per day), slower than the
pseudo-transient solver's convergence test can see. So each plant-wide steady
state is followed by a stability run: both GAO groups seeded at 1 g COD/m3 and
150 days forward; a negative growth rate means the state stands.

The GAOs grow aerobically only (they are given no anoxic processes: no source
in hand supports GAO denitrification). A propionate share, a lower temperature
or a higher pH favour the PAOs, as López-Vázquez et al. (2009) predict, and the
heterotrophs' fermentation also makes propionate, so both influents below give
a stable PAO state.

The start has no methanogens, and the influent brings none, so these steady states
hold only for a plant without them. This plant strips no gas, so the hydrogen that
fermentation makes stays dissolved (17 g COD/m3), which is not realistic. With a trace
of the hydrogen-using methanogens (`XH2M`) at the start they reach 28 g COD/m3, the
hydrogen falls to 0.004, and the last tank's phosphate goes from 0.127 to 0.109 g
P/m3 (measured with 0.02 g N/g COD in the inert solids).

## Results (20 C, pH 7)

| | SF end of anaerobic zone (g COD/m3) | PAO (g COD/m3) | Effluent PO4 (g P/m3) |
|---|---|---|---|
| ASM2d | 1.05 | 583 | 2.98 |
| plant-wide, VFA 75/25 | 0.35 | 1018 | 0.10 |
| plant-wide, all acetate | 0.35 | 999 | 0.19 |

Seeded GAOs die out in both plant-wide cases (Competibacter -0.020 and -0.004
1/d, Alphaproteobacteria -0.024 and -0.031 1/d). The plant-wide level removes
far more phosphate than ASM2d here: its anaerobic zone releases 33 g P/m3
against the influent's 8, with more substrate fermented there (hydrolysis by
the heterotrophs plus first-order hydrolysis, and fermentation at Barker and
Dold's rate) and no GAO denitrification competing in the anoxic zone. The
models differ in these processes, so the gap is a model difference, not a
check.
