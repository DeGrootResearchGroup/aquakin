# Diary (Ravi)

1. Read README, front page, then `calibration` and `fit_uncertainty`, since fitting is my job.
   [GOOD] Calibration page is clear: CSV recipe, time_unit="min", loss="nll" vs "mse", sigma, FreeICConfig, include_ic.
   [MISSING DOC] Searching the docs for "respirometry"/"oxygen uptake" gives only two validation pages (ASM3, WATS): no page says how to turn ASM1 into an OUR I can fit.
   [MISLEADING] fit_uncertainty ("Comparing model structures") says a model-declared prior is "applied by default"; calibration ("Priors") says "They are not applied unless you ask". They contradict each other.
2. `aquakin.load_model("asm1")`; `print(model)`.
   [ANNOYING] printing the model dumps several screens of repr with AST nodes. I found `parameters`, `parameter_bounds`, `parameter_priors`, `summary` in dir() afterwards.
   Noticed: default XS=200, SO=2, SNO=5, XB_A=100 are a mixed liquor, not my flask. Time unit is d, and OUR will be g/m3/d.
3. How do I get OUR and hold DO? Reactors page: "A reactor has no aeration setting: oxygen transfer is a reaction of the model. Aerating a batch adds it to a shipped one."
   [GOOD] "Aerating a batch" (page *Your first model*) gives the YAML with `extends: asm1` and says exactly "To hold the oxygen at a value instead, write that value for SO_sat and a large kLa (1e5 /d)". It worked first time: SO 6.993 to 7.000.
   [ANNOYING] In the plain text I found that section only by grep; I would have looked for it in Reactors or Calibration.
   [MISSING DOC] OUR itself: no ready-made observable. I wrote `observation_fn(C,p) = -model.compute_stoich(p)[growth,SO]*model.rates(C,p,conditions.fields,0)[growth]/24`, from the API reference of CompiledModel. No example calls `rates` in an observation_fn; units (d -> h) are on me and nothing would warn if I forgot the 24.
   [GOOD] `help(model.concentrations)` and its base="zero" warning saved me from the default XS=200, XB_A=100.
4. First fit (s1.py), C0 = SS 60, XB_H 310, all else default: `calibrate(..., ["muH","KS","Y_H"], loss="nll", sigma=0.6)`, converged.
   muH 1.777+-0.018, KS 5.33+-0.34, Y_H 0.470+-0.003, chi2 about 25 for 38 dof. Good fit, tiny errors: tempting.
   [SILENT] Nothing says the errors are conditional on my rough 60 and 310. Also Y_H=0.47 is odd for acetate in ASM1 (0.67), and default decay+hydrolysis is making extra SS in this run, which my data has had subtracted.
5. s2.py: hydrolysis off (kh=0) since my record is only the exogenous uptake.
   Y_H landed on its declared bound 0.4 (chi2 202 for 38 dof). [GOOD] loud RuntimeWarning naming Y_H and 'lower', std nan. Widened with OptimizerConfig(use_model_bounds=False): muH 1.13, KS 6.6, Y_H 0.352, chi2 35.4.
   Repeated at other S0: 50 -> Y_H 0.22, muH 0.60; 70 -> 0.44, 1.66; 120 -> 0.672, 4.36 (chi2 23.7). So muH moves by a factor 7 for S0 50-120, while each fit claims about 1-2 % error. That is the whole story of this test. My first answer (step 4) is worthless.
   [GOOD] Freed SS and XB_H too (FreeICConfig + LaplaceConfig(method="gauss_newton", include_ic=True)): KS, Y_H, SS, XB_H std = inf, and `identifiability` names an exact null direction (XB_H .68, Y_H .61, SS .40, KS .10; muH 0). It is right: I can derive that (1-Y)S0, (1-Y)KS, (1-Y)X0/Y and muH are all that OUR sees.
   [MISLEADING] the same fit still prints point values (KS 17.9, Y_H 0.612, SS 102, XB_H 235) with converged=True and no warning beside the inf stds.
   [ANNOYING] print(result)/print(identifiability) are raw dataclass reprs; and the 'loadings' take a page of the docs to read as a product/ratio.
   [ANNOYING] multistart with free pools is slow: this script took 3 min, about 1 min per 5-parameter fit.
   With Y_H = 0.67 fixed and pools free: S0 = 119.4+-1.0, X0 = 302+-76, muH 4.4+-1.2, KS 21+-3.6. X0 agrees with my dilution test; S0 is twice my estimate.
6. s3.py. Both my estimates as 20 % priors (FreeICConfig(prior_log_std=0.2)), all five free: muH 2.8+-0.8, KS 11.8+-3.0, Y_H 0.53+-0.07, S0 83, X0 260: a compromise that pleases neither estimate.
   [ANNOYING] prior_log_std is one number for every pool; I wanted 20 % on S0 and 10-15 % on XB_H.
   [GOOD] `joint_cov` with `joint_names`, `intervals()` (log-space, asymmetric).
   [ANNOYING] No correlation matrix on the fit itself; I divided joint_cov by hand (identifiability(f).correlation has it).
   [GOOD] sample_posterior(g, reactor) with defaults: one line, 55 s. r_hat up to 1.014 and ess about 206 with the DEFAULT SamplerConfig, just outside the "below about 1.01" the page tells me to demand; no warning. Rerun longer in s5.
7. s4.py: does "baseline already subtracted" matter? Spiked minus unspiked in full ASM1 (decay+hydrolysis) is not the same curve as growth with kh=0 (at 90 min 14.9 against 14.4, tail 8.6 against 6.0). So I test a version with hydrolysis and a constant baseline subtracted.
   [MISSING DOC] nowhere says how to treat an endogenous baseline with ASM1.
8. s5.py. The key run: trust only XB_H=310, free S0: Y_H 0.676+-0.055, muH 4.4+-1.2, KS 21+-7, S0 122+-21, chi2 23.65. Trust S0=60 and X0=310: Y_H 0.352, chi2 35.35, 11.7 worse for one parameter (about 3.4 sigma). So the record itself argues against S0=60. I stop believing my 60.
   Baseline variant (hydrolysis on, constant baseline subtracted), Y .67: muH 3.6+-1.3, KS 16+-5, same picture. bH 0.3 instead of 0.62: muH 4.1.
   MCMC with 6000 draws: r_hat < 1.008, ess > 1100. [GOOD]
9. s6/s7: posterior propagated by hand to (muH, Y, KS | X0 310+-15 %), and next-test design with `fisher_information_from_fn`.
   [WRONG TURN] passing jnp times inside the function I differentiate: `reactor.solve(..., t_span=(0., te[-1]), ...)` -> "jax.errors.ConcretizationTypeError: Abstract tracer value encountered where concrete value is expected: traced array with shape float64[]" at `float(t_span[1])`. Nothing in my code looks traced: the listed "operations" are misleading for someone who has never used JAX. Cured by numpy times and float(te[-1]).
   [GOOD] Then 13 designs in 21 s, and base/prior information just adds as matrices.
   [ANNOYING] rank_experiments/fisher_information cannot say "dose known to 2 %, sludge shared by both flasks" (free_ic is one set per experiment), so I wrote the matrices myself.
10. s8.py: profile likelihood of muH (pools free): 95 % 2.4 to 7.1; MCMC 2.3 to 7.0; Laplace interval 2.6 to 7.5. [GOOD] three routes agree, 23 s, `time_unit` accepted although it only appears as **calibrate_kwargs.
    [ANNOYING] print(ProfileResult) dumps every inner fit.
11. final.py (2.5 min), fit.png, and design.py (renamed from s7.py). In the plot the two fits look nearly the same by eye; the S0 = 60 one runs high in the first 20 min, low from 30 to 75 min, high near 95 min and low at the end.
    [ANNOYING] predictive_band/sol.plot give species, not my OUR, so I plotted by hand.
    Belief dropped along the way: my S0 = 60. Belief kept unchecked: X0 = 310, meter noise 0.6 white (residuals suggest about 0.5), bH = 0.62.
    [ANNOYING] warnings are printed with a developer path (/home/user/aquakin/aquakin/integrate/calibrate.py:402) and an internal source line `return _run_fit(problem, fm, cfg, ...)`, not my own line that called calibrate.
