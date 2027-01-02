# Can SBML state aquakin's models? (2027-01-02)

Asked for a perspective paper on a shared model exchange format. SBML is one
candidate; nothing here decides for it, and aquakin has no SBML export:
`scripts/sbml_export.py` is a study.

**Answer.** SBML's core (Level 3 Version 2) states the mathematics of all 21
shipped models. Its algebraic rules are poorly supported by simulators, and it
has no standard place for the wastewater meaning.

## How it was measured

`scripts/sbml_export.py` writes each model, and aquakin's `dC/dt` at five cases:
the defaults, then four random states with every parameter moved by up to 7 %,
the temperature raised by 4 and the other conditions by 3 % (one with slightly negative and one with
nearly depleted species). `scripts/sbml_compare.py` runs the files without
aquakin. Versions: python-libsbml 5.22.0, libroadrunner 2.12.0, COPASI
4.49.313. Every file passes libSBML's consistency check with the unit and
modelling-practice categories off.

It tests representation only: every file is a translation of aquakin's own
implementation, so it says nothing about whether a model is right.

## Results

Largest relative difference in `dC/dt`:

| Models | Written as | libRoadRunner | COPASI |
|---|---|---|---|
| the 17 without implicit chemistry, kinetic metal phosphates included | reactions, assignment rules | 2e-13 | 5e-10 |
| `adm1`, `wats_sewer`: pH as a state (charge balance differentiated) | a rate rule | 3e-11 | 4e-11 |
| the same: pH from the charge balance | 1 implicit equation | 3e-11 | not run |
| the same with Davies or Debye-Hückel activities | 2 implicit equations | 9e-11 | not run |
| `precipitation_struvite_calcite`: 10 ion pairs and the ionic strength | 5 implicit equations | 7e-9 | not run |
| `precipitation_metal_phosphate_equilibrium`: `min(X, -SI) = 0` | 7 implicit equations | 8e-11 | not run |

The implicit equations were solved by SciPy from the residuals libRoadRunner
evaluates, not by a simulator. Batch runs in libRoadRunner (`asm1` 2 d,
`asm2d_chemp` 1 d, `adm1` 20 d, `wats_sewer` 1 in its time unit) end within 1e-8
of aquakin's.

## What does not carry over

- **Algebraic rules:** libRoadRunner refuses the file. COPASI loads it with a
  warning that the rules were ignored, and the pH stays at its initial value.
- **The differentiated pH** needs a consistent initial pH and a constant
  temperature. No such form was written for ion pairs or equilibrium minerals.
- **Meaning:** g COD and g N are both grams; composition has no standard field
  (the files hold it in an annotation); a mineral or an acid/base system is only
  its equations.
- **Metadata:** bounds, transforms, priors, parameter sets and `extends:`.
- **Not tried:** the `gases:` block (no shipped model has one), registered rate
  functions, a simulator that solves algebraic rules, and flowsheets.

## Antimony

Antimony 3.3.0 read and rewrote four of the files (`asm1`, `adm1` with an
algebraic rule and differentiated, and the equilibrium minerals) with every
reaction and algebraic rule kept, at 10-14 % of the XML's size. It dropped the
composition annotation, so an annotation-based profile would not survive it.

## Traps

- An algebraic rule must name its unknown itself. Through an assignment rule,
  libSBML counts the system as overdetermined.
- libRoadRunner 2.12 fails to compile some of these rates inside a kinetic law;
  each is an assignment rule.
- A coefficient can be zero at the default parameters and change sign when they
  move (`i_s_xb - i_s_sb` in `wats_sewer`), so which species the positivity
  limiter reads is decided by the coefficient in the file.
