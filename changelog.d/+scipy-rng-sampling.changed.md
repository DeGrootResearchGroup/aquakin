The quasi-random designs behind `dgsm`, `sobol_indices` and the other sampling
screens now seed SciPy's Sobol and Latin-hypercube samplers through `rng=`,
the keyword SciPy is moving to, instead of the legacy `seed=`. The same `seed`
draws different points than in earlier releases, so screening results for a
given seed change, by the sampling error of the design and not systematically.
aquakin now requires SciPy 1.15 or later, where `rng=` was introduced.
