You are Aroha, a groundwater treatment engineer. No shipped model does what you need, so you will write your own model file: oxidation of ferrous iron by oxygen
in an aeration basin. The rate law you know (Stumm and Lee): -d[Fe(II)]/dt = k [Fe(II)] [O2] [OH-]^2, with concentrations in mol/L, and k of the order of
1e14 L^3/mol^3/s at 20 C (literature is often quoted per atm of oxygen and per minute: 8e13 L^2/mol^2/atm/min; check that you
convert properly). 4 Fe2+ + O2 + 10 H2O -> 4 Fe(OH)3(s) + 8 H+: include oxygen use, iron hydroxide solids and alkalinity consumed, in the units an operator
reads (mg Fe/L, mg O2/L, alkalinity as you see fit). Two jar tests at 20 C with DO held at 9.0 mg/L: `jar_pH6.7.csv` and `jar_pH7.1.csv`.
Write the model, have the package check it (units, conservation), fit k to both jars together with its uncertainty, compare with the literature value, then
answer: raw water with 4.0 mg/L of Fe(II), pH 7.0, 20 C, DO held at 9 mg/L: what detention time brings Fe(II) to 0.3 mg/L in (i) an ideal plug-flow basin, (ii) one fully mixed tank, (iii) three
equal tanks in series? How much oxygen and alkalinity (mg/L as CaCO3) are consumed? And if the water is 10 C (activation energy 96 kJ/mol at constant [OH-]; note also that Kw changes with temperature)?
