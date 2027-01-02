# Package structure

Annotated file tree of the `aquakin` package. Reference; read on demand.


```
aquakin/
│
├── aquakin/
│   ├── __init__.py                  # public API + jax x64 config
│   ├── __main__.py                  # `aquakin` command: `catalog`, `serve` (JSON lines), `mcp`, `study`
│   │
│   ├── core/
│   │   ├── charts/                  # charts drawn for every front end:
│   │   │   ├── spec.py              #   ChartSpec (series, axes, references, spans), plain data
│   │   │   ├── svg.py               #   to_svg: SVG in pure Python (the editor, the docs)
│   │   │   ├── mpl.py               #   draw: on matplotlib axes (sol.plot); to_png
│   │   │   └── text.py              #   summarize: what a chart shows, in words
│   │   ├── nodes.py                 # ASTNode base class + all node types
│   │   ├── parser.py                # recursive descent parser -> AST
│   │   ├── jumps.py                 # whether an expression jumps where a floor() or mod() does
│   │   ├── vector_kernel.py         # vectorized rate kernel: intern subexprs +
│   │   │                            #   batch each primitive (bit-identical to the
│   │   │                            #   scalar stack, smaller jaxpr -> faster compile)
│   │   ├── model.py                 # CompiledModel dataclass (runtime hot path:
│   │   │                            #   rates / dCdt / stoich)
│   │   ├── rate_inputs.py           # check_rate_inputs: the shapes CompiledModel.rates reads
│   │   ├── compiler.py              # compile_model(): spec -> CompiledModel, in
│   │   │                            #   stages (speciation, precipitation, parameters,
│   │   │                            #   expressions, reactions)
│   │   ├── introspect.py            # model summary / to_latex / unit + conservation
│   │   │                            #   audits (advisory surface, delegated from
│   │   │                            #   CompiledModel; lazy utils imports)
│   │   ├── petersen.py              # PetersenMatrix / petersen_matrix: a model as
│   │   │                            #   reactions x species, each coefficient as
│   │   │                            #   written and as a number; Markdown / LaTeX
│   │   ├── stoich_resolve.py        # `auto`/`?` coefficient resolver: solve a
│   │   │                            #   conservation-determined coefficient from the
│   │   │                            #   composition table + conserved_for (numeric, or
│   │   │                            #   a derived param-expression for yield-dependent)
│   │   ├── param_expressions.py     # expressions of parameters and numbers (a
│   │   │                            #   stoichiometric coefficient, a composition
│   │   │                            #   content): validate + compile to a ParamExpression
│   │   │                            #   (f(params), keeping its parsed AST)
│   │   ├── rational_expr.py         # exact rational expressions (Fraction constants,
│   │   │                            #   symbols, sums, products, integer powers):
│   │   │                            #   builders that fold exactly, exact roots,
│   │   │                            #   evaluation in any field, infix text
│   │   ├── rational.py              # rational_system(): a model's reaction term as an
│   │   │                            #   exact rational system at fixed conditions
│   │   │                            #   (known parameters, substitutions, an operating
│   │   │                            #   point for min/max) and named observables (a TKN),
│   │   │                            #   for identifiability analysis
│   │   ├── structural_identifiability.py # local_identifiability(): exact rank test of a
│   │   │                            #   batch experiment (output Taylor series as jets
│   │   │                            #   mod a prime; full rank is a certificate);
│   │   │                            #   StructuralIdentifiability.jl model writer
│   │   ├── symmetries.py            # affine output symmetries of a batch experiment:
│   │   │                            #   find_symmetries() (mod-p search, lifted),
│   │   │                            #   verify_symmetry() (exact proof), certify()
│   │   │                            #   (with the rank test: every verdict proved)
│   │   ├── parametric_symmetries.py # symmetries with polynomial coefficients:
│   │   │                            #   find_parametric_symmetries() (pointwise null
│   │   │                            #   space, support, lifted ansatz),
│   │   │                            #   prove_identifiability() (both searches + certify)
│   │   ├── identifiable_functions.py # identifiable_functions() (invariants of the
│   │   │                            #   proved symmetries, complete when their gradients
│   │   │                            #   reach the rank), reparameterize() (fix one
│   │   │                            #   coordinate per symmetry; the rest certified)
│   │   ├── sensor_sets.py           # minimal sensor sets: sensor_lattice() screens
│   │   │                            #   every subset of candidates, certify_sensor_sets()
│   │   │                            #   proves the minimal sufficient and maximal
│   │   │                            #   insufficient sets (so every subset)
│   │   ├── modular.py               # linear algebra mod a prime (row echelon, rank,
│   │   │                            #   null space), CRT and rational reconstruction
│   │   ├── polynomial.py            # exact multivariate polynomials and rational
│   │   │                            #   functions, for zero tests of small expressions
│   │   ├── declared_composition.py  # a model's declared species composition,
│   │   │                            #   compiled once, evaluated at a parameter vector
│   │   │                            #   and a COD convention
│   │   ├── conditions.py            # SpatialConditions dataclass
│   │   ├── context.py               # CompileContext dataclass
│   │   ├── ph_solver.py             # differentiable charge-balance pH solver
│   │   │                            #   (safeguarded Newton-bisection: globally convergent, no NaN)
│   │   ├── speciation.py            # speciation block -> derived pH condition fn
│   │   ├── ion_pairs.py             # aqueous ion pairs (CaCO3, MgHPO4, ...): the constant library
│   │   │                            #   and the Newton solve for the unpaired totals (IFT gradient)
│   │   ├── absent_minerals.py       # the warning for a mineral a solve had no solid of,
│   │   │                            #   when a trace of it would grow
│   │   ├── negative_states.py       # the warning for a solve that ends far below zero
│   │   ├── mineral_seeds.py         # the solids that precipitate only onto themselves
│   │   ├── precipitation_plan.py    # the validated precipitation block resolved once (species
│   │   │                            #   indices, distinct ionic-strength ions) for both engines
│   │   ├── precipitation.py         # precipitation block -> derived SI_/R_ condition fn
│   │   │                            #   (Kazadi Mbamba 2015; kinetic power-law OR bounded driver;
│   │   │                            #   reuses ph_solver constants/activities)
│   │   ├── precipitation_equilibrium.py # mode: equilibrium -> algebraic equilibrium solve
│   │   │                            #   (MINEQL/PHREEQC: log-free-ion + phase amounts, smoothed-FB
│   │   │                            #   complementarity; IFT-differentiable; -> Xeq_/projection)
│   │   ├── gases.py                 # gas library (Henry, diffusivity) + the
│   │   │                            #   gases: block -> CompiledModel.gases, read by
│   │   │                            #   the units that own a gas phase
│   │   ├── methanogens.py           # a digester's methane producers (inferred from the
│   │   │                            #   composition and stoichiometry) and whether they grow
│   │   ├── per_model.py             # per_model(): what is worked out once per model object
│   │   ├── phases.py                # each species' phase (declared, else the X / S_gas_
│   │   │                            #   name rule) -> CompiledModel.species_phases
│   │   ├── plausibility.py          # a dissolved species above 1 mol/L (a unit slip) warns
│   │   ├── populations.py           # populations: block -> CompiledModel.populations
│   │   │                            #   (biomass, stores, substrates; metadata only)
│   │   ├── positivity.py            # the positivity limiter: each species' threshold, each process' factor
│   │   ├── jacobian_pattern.py      # jacobian_pattern: a function's structural Jacobian
│   │   │                            #   sparsity read from its jaxpr (after asdex, MIT;
│   │   │                            #   LICENSES/asdex.txt); the coloured outlet pattern
│   │   ├── jaxpr_numpy.py           # numpy_bind: common lax primitives evaluated in NumPy
│   │   │                            #   (the tracer's walk; binding them compiles each)
│   │   ├── tracing.py               # is_traced: whether a value is a JAX tracer (the one
│   │   │                            #   check code that may run under jit / grad uses)
│   │   ├── parameter_set.py         # ParameterSet: a published parameter set's values and source
│   │   ├── provenance.py            # Source: where a loaded model or influent table came
│   │   │                            #   from (shipped / file, fingerprint), for the spec writer
│   │   ├── tolerance.py             # default_atol: the per-component solver noise floor
│   │   │                            #   (CompiledModel.atol and every integrator; re-exported
│   │   │                            #   from integrate/_solver.py and _common.py)
│   │   └── units.py                 # prettify_units: plain-ASCII unit exponents -> Unicode superscripts
│   │
│   ├── schema/
│   │   ├── model_spec.py          # Pydantic models
│   │   ├── precipitation.py         # the reactions a precipitation: block implies, and the
│   │   │                            #   molar-mass audit of speciation: / precipitation:
│   │   ├── inheritance.py           # model.extends: merge a base + add/modify/remove
│   │   ├── temperature_units.py     # load-time check that each temperature (ref_T, a block's
│   │   │                            #   temperature_units) is on its condition's scale
│   │   ├── parameter_sets.py        # published parameter sets: read the files, give a model
│   │   │                            #   their values before it is validated
│   │   └── loader.py                # YAML -> (resolve extends) -> Pydantic -> CompiledModel
│   │
│   ├── integrate/
│   │   ├── _common.py               # re-exports (via __all__) every name of the four
│   │   │                            #   modules below; existing imports go through it
│   │   ├── _config.py               # IntegratorConfig, DifferentiationConfig, SolverSettings, forward_adjoint /
│   │   │                            #   with_adjoint, check_finite_gradient + GradientCheckMixin;
│   │   │                            #   Reactor & ConditionedReactor Protocols (the latter adds
│   │   │                            #   `conditions`; sensitivity, calibrate and
│   │   │                            #   profile_likelihood require it. CFDReactor has
│   │   │                            #   step() not solve() -> not a Reactor); EditableReactor
│   │   │                            #   (settings of its own that can be assigned after it is
│   │   │                            #   built, which a kept design is keyed on); ReactorSolution
│   │   │                            #   (what solve() returns: a `C` array);
│   │   │                            #   ScaleCheckedConditions (a reactor's `conditions`, checked
│   │   │                            #   for a temperature on the wrong scale on every route in)
│   │   ├── _solution.py             # _HasNamedSpecies (C_named/units_named), Plottable /
│   │   │                            #   ExportableSolutionMixin (to_dataframe/to_csv),
│   │   │                            #   build_dataframe, require_pandas / require_matplotlib
│   │   ├── _cache.py                # the cross-instance compiled-solver cache
│   │   │                            #   (cached_jitted_solver) and its settings keys
│   │   ├── trace_release.py         # releases the traces JAX keeps of dropped plant programs
│   │   ├── _moved.py                # errors naming where a moved keyword went (settings=, priors=)
│   │   ├── _solver.py               # build_implicit_solver / build_step_controller (the one
│   │   │                            #   place a diffrax solver is built), _run_diffeqsolve,
│   │   │                            #   solve_chemistry (the one stoich-hoist + RHS + solve
│   │   │                            #   factory the Batch/PFR/Particle/CFD reactors all call),
│   │   │                            #   jitted_span_solve (the batch / biofilm / plant jitted solve),
│   │   │                            #   validate_t_eval, atol coercion / resolution,
│   │   │                            #   init_solver_settings / validate_C0_params, time units,
│   │   │                            #   friendly_solve_errors
│   │   ├── quadrature.py            # Quadrature / QuadratureSolver: running integrals of
│   │   │                            #   the state advanced from a Runge--Kutta solve's own
│   │   │                            #   stages, outside its Newton system and error test
│   │   │                            #   (the state's solve stays bit-identical)
│   │   ├── batch.py                 # BatchReactor, BatchSolution
│   │   ├── collapse.py              # which rate made a step size collapse: process
│   │   │                            #   elasticities and the StepCollapseError's diagnosis
│   │   ├── exact_zeros.py           # ExactZeros: the implicit solves' linear solver that
│   │   │                            #   keeps an absent organism at exactly 0
│   │   ├── absent_tangents.py       # restore_absent: a solver step's forward derivative
│   │   │                            #   keeps an absent organism's at exactly 0
│   │   ├── day_tolerance.py         # PerDay, rate_on_clock: a steady state's default
│   │   │                            #   tolerance, per day on every clock
│   │   ├── biofilm.py               # BiofilmReactor (layered 1-D diffusion-reaction)
│   │   ├── finite_volume.py         # the shared 1-D finite-volume core:
│   │   │                            #   Grid1D, diffusive_flux, upwind_flux, divergence,
│   │   │                            #   green_gauss_gradient + van_albada_slope +
│   │   │                            #   positivity_bounded_increment +
│   │   │                            #   limited_upwind_flux; the biofilm operators and
│   │   │                            #   the axial-flow reactors use it
│   │   ├── dispersed_flow.py        # DispersedFlowReactor, TanksInSeries,
│   │   │                            #   AxialFlowSolution (method of lines on the core)
│   │   ├── reactor_parameters.py    # ReactorParameters: a model's parameter vector with a
│   │   │                            #   reactor's own after it (the dispersion number);
│   │   │                            #   parameter_model(reactor) is what the fitting tools read
│   │   ├── steady.py                # pseudo-transient continuation steady solver +
│   │   │                            #   continuation / arclength drivers, generic in the RHS
│   │   │                            #   (Plant.steady_state, BiofilmReactor.steady_state;
│   │   │                            #   plant/steady.py re-exports the public names)
│   │   ├── checks.py                # CheckReport, CheckFinding, CheckWarning: what an independent
│   │   │                            #   check of a result found
│   │   ├── steady_check.py          # check_steady: whether a steady state stays put and is at rest
│   │   ├── pfr.py                   # PlugFlowReactor, PFRSolution
│   │   ├── particle.py              # Track, ParticleTrackReactor, integrate_ensemble
│   │   ├── mineral_check.py         # the reactors' call of core/absent_minerals.py
│   │   ├── negative_check.py        # the reactors' call of core/negative_states.py
│   │   ├── cfd.py                   # CFDReactor (Option C runtime coupling)
│   │   ├── sensitivity.py           # sensitivity(): local autodiff sensitivity
│   │   ├── fit.py                    # fit(), FitResult: deprecated L-BFGS-B point fitter
│   │   ├── global_sensitivity.py    # dgsm(), DGSMResult: derivative-based
│   │   │                            #   global (Sobol total-index) screen
│   │   ├── screen_inputs.py         # InputDistribution: a DGSM screen's uniform or
│   │   │                            #   Gaussian input draw, shared with the plant
│   │   ├── _qmc.py                   # shared Sobol samplers + unit sampler +
│   │   │                            #   fn(x)->output eval helpers (dgsm, Sobol, DoE)
│   │   ├── monte_carlo.py           # monte_carlo(): uncertainty propagation
│   │   │                            #   (distribution samplers -> inverse-CDF)
│   │   ├── variance_sensitivity.py  # sobol_indices(), SobolResult: Saltelli /
│   │   │                            #   Jansen first-order + total Sobol indices
│   │   ├── scenarios.py             # compare_scenarios() + kpi_comparison():
│   │   │                            #   scenario / standardized-report KPI tables
│   │   ├── design.py                # optimize_design() + Constraint: AD-gradient
│   │   │                            #   constrained design NLP
│   │   ├── forward_sensitivity.py   # solve_sensitivity / forward_sensitivity:
│   │   │                            #   augmented [y; S] variational solve giving
│   │   │                            #   cap-free exact stiff sensitivities
│   │   │                            #   (ForwardSensitivityMixin: the solve every
│   │   │                            #   reactor's solve_sensitivity runs)
│   │   ├── _simultaneous_corrector.py # CVODES simultaneous-corrector lineax
│   │   │                            #   solver (shared_factor=True, Option A):
│   │   │                            #   factorise the shared diagonal block once
│   │   ├── discrete_adjoint.py      # implicit_euler_adjoint_solve /
│   │   │                            #   esdirk_adjoint_solve (Kvaerno3/5): cap-free
│   │   │                            #   REVERSE-mode gradient via a hand-written
│   │   │                            #   discrete adjoint (no autodiff through the solve);
│   │   │                            #   esdirk_adjoint_trajectory: the adjoint lam(t)
│   │   │                            #   recorded at save times by the same sweep
│   │   ├── colored_jacobian.py      # ColoredVeryChord: sparse (column-compressed
│   │   │                            #   colored-AD) per-step Jacobian for the implicit
│   │   │                            #   stage solve; Plant.solve(colored_jacobian=True);
│   │   │                            #   colored_implicit_solver from a traced pattern
│   │   │                            #   (the axial-flow reactors)
│   │   ├── pattern_miss.py          # the check of each coloured backward step, its
│   │   │                            #   record and the one warning of a miss
│   │   ├── reused_jacobian.py       # ReusedJacobianKvaerno3: Kvaerno3 that keeps its
│   │   │                            #   Jacobian over steps (reuse_jacobian=True)
│   │   ├── banded.py                # BlockTridiagonalLU: lineax block-tridiagonal LU of a
│   │   │                            #   banded step matrix; linear_solver_for(pattern)
│   │   ├── forward_solve.py         # forward_solve: lean non-AD adaptive ESDIRK
│   │   │                            #   (lax.while_loop, no diffrax adjoint/optimistix/
│   │   │                            #   lineax); Plant.solve(forward_fast=True) -- ~3x
│   │   │                            #   faster compile, ~1.3-1.9x run, forward-only;
│   │   │                            #   staggered_sensitivity_solve on the same loop:
│   │   │                            #   Plant.solve_sensitivity's default corrector
│   │   ├── calibrate.py             # calibrate(): transforms, priors, Laplace posterior,
│   │   │                            #   multistart, free initial conditions, Gauss-Newton
│   │   │                            #   optimizer, posterior-predictive bands. Holds only
│   │   │                            #   the entry point and its public names; private
│   │   │                            #   helpers are imported from calibration/ directly
│   │   ├── calibration/             # calibrate()'s implementation, one concern each:
│   │   │   ├── config.py            #   OptimizerConfig / LaplaceConfig / FreeICConfig /
│   │   │   │                        #   PriorConfig / SamplerConfig
│   │   │   ├── observation.py       #   observe(), observation_fn handling (+ fisher.py)
│   │   │   ├── loss.py              #   loss / residual builders, NaN masking, sigma,
│   │   │   │                        #   observation-unit conversion
│   │   │   ├── coords.py            #   free-IC log-pool / simplex coordinates + names
│   │   │   ├── result.py            #   CalibrationResult, PredictiveBand, PosteriorSamples
│   │   │   ├── problem.py           #   _ReactorForwardModel (forward-solve seam),
│   │   │   │                        #   _CalibrationProblem and its resolver helpers
│   │   │   ├── objective.py         #   _FitConfig, jit-cached objective / residual / Jacobian
│   │   │   ├── multistart.py        #   starts, optimizer bounds, the multistart loop
│   │   │   ├── search_scale.py      #   each untransformed parameter divided by its size
│   │   │   │                        #   for the optimizer; whether a search that gained
│   │   │   │                        #   nothing is at a minimum
│   │   │   ├── laplace.py           #   Laplace posterior, at-bound checks
│   │   │   ├── noise.py             #   small-sample correction of an estimated noise:
│   │   │   │                        #   degrees of freedom per output and parameter
│   │   │   ├── response.py          #   nothing_responds(): no observation moves with the fit
│   │   │   ├── fit_check.py         #   check_fit: a finished fit checked apart from its search
│   │   │   ├── absent.py            #   the gradient of a fit without one of its organisms
│   │   │   ├── driver.py            #   _run_fit / _fit_result: shared with Plant.calibrate
│   │   │   ├── sampling.py          #   sample_posterior(): random-walk Metropolis on the
│   │   │   │                        #   fit's density, R-hat / ESS (+ Plant.sample_posterior)
│   │   │   └── criteria.py          #   log-likelihood / k / n of a fit; aic, aicc, bic,
│   │   │                            #   compare_models (public, re-exported by aquakin)
│   │   ├── charts.py                # fit_chart / profile_chart / histogram_chart: a
│   │   │                            #   calibration's results as ChartSpecs
│   │   ├── seam.py                  # the private integrate names aquakin.plant reuses,
│   │   │                            #   listed in one place (the only route; test-checked)
│   │   ├── _linalg.py               # null-direction tolerances shared by the Laplace
│   │   │                            #   covariance and identifiability
│   │   ├── candidate_design.py      # design_from_candidates(): budgeted choice from a
│   │   │                            #   pool of per-candidate Fisher matrices (relaxed,
│   │   │                            #   greedy, exchange, exhaustive)
│   │   ├── discrimination.py        # optimize_discrimination(), rank_discrimination(),
│   │   │                            #   DesignConfig: design to tell two fitted models
│   │   │                            #   apart (Buzzi-Ferraris / Hunter-Reiner)
│   │   ├── events.py                # Event + solve_with_events: located events
│   │   │                            #   (time / state root-crossing) + AD-safe state
│   │   │                            #   resets / mode switches, via a segmented solve
│   │   ├── experiment_design.py     # design_criterion(), rank_experiments(),
│   │   │                            #   optimize_experiment(): D/A/E/modified-E design
│   │   ├── fisher.py                # fisher_information(), Experiment: Fisher
│   │   │                            #   information of a design at assumed parameters;
│   │   │                            #   fisher_information_from_fn() for any JAX function
│   │   ├── identifiability.py       # identifiability(): eigen-directions, correlation,
│   │   │                            #   collinearity index, Cramer-Rao std from a Fisher matrix
│   │   └── profile.py               # profile_likelihood(): parameter / initial-condition
│   │                                #   profile-likelihood identifiability analysis
│   │
│   ├── plant/                       # plant flowsheets (units, builders: .claude/rules/plant.md)
│   │   ├── plant.py                 # Plant: construction, wiring; binds the modules below
│   │   │                            #   as methods (free functions taking the plant)
│   │   ├── layout.py                # Connection; the evaluation order, state and parameter
│   │   │                            #   layouts, as immutable values built from the flowsheet
│   │   ├── engine.py                # the plant evaluated at an instant: streams, signals, RHS
│   │   ├── stream_reading.py        # a solution's streams, mass balance, sludge age, biogas
│   │   ├── addressing.py            # parameters, states, units and ports by name
│   │   ├── dynamic_solve.py         # Plant.solve: the router, its four paths
│   │   │                            #   (jax_adjoint / forward_fast / stable_adjoint /
│   │   │                            #   events) and the jit builders
│   │   ├── steady_solve.py          # Plant.steady_state (PTC + fallback ladder),
│   │   │                            #   Plant.run_to_steady_state
│   │   ├── steady_check.py          # check_found_state: a steady state checked apart from its search
│   │   ├── design_flow.py           # DesignFlowWarning: a feed far from plant.design_flow
│   │   ├── state_checks.py          # check_returned_state: the one check of a returned
│   │   │                            #   steady state (store limits, digester producers, minerals)
│   │   ├── shared_limits.py         # a fit past a limit its settings share is continued within it
│   │   ├── washed_out.py            # WashedOutWarning: a steady state without an organism the plant keeps
│   │   ├── misread_constants.py     # a builder's rate constants read at the wrong temperature
│   │   ├── solids_check.py          # suspended solids missing from a plant's TSS: a feed or reagent
│   │   │                            #   without its solids state, a particulate no TSS counts, one a unit leaves out
│   │   ├── sensitivity.py           # Plant steady / dynamic sensitivity + DGSM
│   │   ├── sensitivity_settings.py  # PlantSensitivitySettings: solve_sensitivity's
│   │   │                            #   tolerances, step settings and corrector
│   │   ├── adjoint_trajectory.py    # Plant.adjoint_trajectory: lam(t) of an output,
│   │   │                            #   split by unit (PlantAdjointTrajectory)
│   │   ├── calibrate.py             # Plant.calibrate
│   │   ├── charts.py                # stream_chart: a solution's or saved streams as one
│   │   │                            #   table (solution_table / saved_table), then a ChartSpec
│   │   ├── oxygen_transferred.py    # the oxygen aeration transfers into each tank
│   │   ├── posterior.py             # Plant.sample_posterior
│   │   ├── former_settings.py       # interface settings a flowsheet saved by 0.6.0 names
│   │   ├── spec.py                  # Plant.from_spec / to_spec: the flowsheet spec
│   │   ├── model_edit.py            # a model's species / reactions / parameters edited
│   │   │                            #   from the editor: read, check, save (with the flowsheet)
│   │   ├── model_sets.py            # a model's published sets and Petersen matrix as plain data
│   │   ├── model_errors.py          # the problems a model's text has when loaded, by field
│   │   ├── derived_models.py        # the project's models that extend an edited one, and
│   │   │                            #   what the edit breaks in them
│   │   ├── species_hints.py         # what to pass when a species setting names none of the
│   │   │                            #   model's: its oxygen, solids and TSS factors
│   │   ├── species_references.py    # where a flowsheet names a species an edit adds or
│   │   │                            #   removes: drop, block or warn; drop_references
│   │   ├── model_check.py           # check_model: a model's load errors, unit and
│   │   │                            #   conservation audits (the worker and the MCP)
│   │   ├── unit_sweep.py            # unit_sweep: every unit's inputs, signals and outputs at
│   │   │                            #   one instant (the RHS and the mass balance read it)
│   │   ├── unlocated_switches.py    # the one warning of the plant's expressions of time
│   │   │                            #   whose switches a solve cannot find (Plant.check lists it)
│   │   ├── boundary_flux.py         # BoundaryTerms: the mass balance's flux terms at an
│   │   │                            #   instant, from one unit_sweep; the integrand,
│   │   │                            #   FluxLayout and BoundaryFlux of solve(balance=True)
│   │   ├── recycle.py               # RecycleResolver: recycle flows / concentrations
│   │   ├── collapse.py              # collapse_diagnoser: a plant solve's collapsed step,
│   │   │                            #   ranked over its kinetic units (ProcessRateUnit)
│   │   ├── colored.py               # ColoredJacobianManager: sparse plant Jacobians
│   │   ├── switch_constants.py      # the parameters that set when a step() switches, refused by every derivative
│   │   ├── solution_parameters.py   # the parameter vector a PlantSolution is read at (its own)
│   │   ├── mineral_check.py         # the plant's call of core/absent_minerals.py
│   │   ├── negative_check.py        # the plant's call of core/negative_states.py
│   │   ├── solve_cache.py           # SolveCache: the compiled-solve caches, and the checks that
│   │   │                            #   find an edit made since the last solve
│   │   ├── concrete.py              # is_concrete: whether a plant's checks can read its values as numbers
│   │   ├── compiled.py              # CompiledPlant: a plant's structure built once and never
│   │   │                            #   changed (Plant.compile), which every solve runs on
│   │   ├── solved_plant.py          # the plant a solution is read with; the copy one is built from
│   │   ├── derived.py               # derived(): a unit's state derived from its settings,
│   │   │                            #   rebuilt when one is edited in place; snapshot()
│   │   ├── internals.py             # the private Plant members other modules may use
│   │   ├── state_layout.py          # StateLayout: each state entry's phase, unit, compartment
│   │   │                            #   and carried species, declared by every unit
│   │   ├── temperature_check.py     # refuses a temperature a parameter vector sets on the
│   │   │                            #   wrong scale ("<unit>.T", an influent's T constants)
│   │   ├── solids_held.py           # the suspended solids a plant holds, and their change
│   │   │                            #   over a solution (sludge production counts it)
│   │   ├── sized.py                 # SizedUnit: unit sizes as opt-in plant parameters,
│   │   │                            #   unit_volume (the one reader outside a unit)
│   │   ├── unit_group.py            # UnitGroup on a plant: adds its members, resolves its
│   │   │                            #   endpoints, writes it back as one spec unit
│   │   ├── kept_species.py          # species names two models share for different things
│   │   ├── wiring.py                # each input port fed once, each outlet consumed once; the models each connection joins
│   │   │                            #   (taps excepted), no port named twice
│   │   ├── activated_sludge.py      # ActivatedSludgeTank / TankZone: a zoned basin built
│   │   │                            #   as CSTRs in series plus an internal-recycle pump
│   │   ├── control.py               # PIController, ExpressionController (signal producers)
│   │   ├── control_law.py           # control laws as expressions, compiled to JAX
│   │   ├── clock_defaults.py        # per-day defaults given on the plant's clock (day_default, fill_plant)
│   │   ├── control_loops.py         # auto-wires the PI controllers of units' feedback loops
│   │   │                            #   (ControlLoopSource: closed-loop aeration, feedback dosing),
│   │   │                            #   re-derived when a loop is edited
│   │   ├── sensor.py                # Sensor: an instrument (or actuator) whose reading lags
│   │   │                            #   what it measures (n first-order lags, noise, a range clip)
│   │   ├── time_record.py           # TimeRecord: samples (t, value) interpolated in time,
│   │   │                            #   read from and written to a two-column table
│   │   ├── n2o.py                   # the N2O aeration strips: direct_n2o_emission, and
│   │   │                            #   what evaluate's footprint counts
│   │   ├── noise.py                 # NoiseRecord: a sensor's noise, a TimeRecord
│   │   ├── recorded_signal.py       # RecordedSignal: replays a SignalRecord (a logged
│   │   │                            #   control signal) on the signal bus
│   │   ├── input_times.py           # when the inputs change: samples of records, switches
│   │   ├── wiring_pattern.py        # which states move which through the plant's streams
│   │   │                            #   and signals, for the coloured Jacobian
│   │   ├── edited_models.py         # units left on another model than their neighbours, and
│   │   │                            #   instruments whose tank's new model lacks their channel
│   │   ├── signal_bus.py            # signal checks, the cascade order of producers and the
│   │   │                            #   model each instrument reads in
│   │   ├── steady.py                # re-exports integrate/steady.py's PTC kernels
│   │   ├── aeration_history.py      # each aerated tank's kLa and volume over a
│   │   │                            #   solution, and the aeration energy on them
│   │   ├── biogas.py                # the digester's biogas from its headspace state
│   │   ├── phase_switches.py        # split_at_switches: a solution with a point either side
│   │   │                            #   of each SBR phase switch, for averages over time
│   │   ├── readings.py              # reading: TSS, COD, BOD, TKN, ... in g/m3 from
│   │   │                            #   concentrations and their model (reading_weights)
│   │   ├── performance.py           # evaluate_plant: effluent, energy, sludge and limits
│   │   │                            #   of any plant, from the streams it names (roles)
│   │   └── saved/                   # folders of saved results (a study's results/,
│   │       │                        #   PlantSolution.save): one writer, one reader
│   │       ├── common.py            # the file names, ResultsError
│   │       ├── index.py             # index.yaml: each table's columns, rows,
│   │       │                        #   time range and units (a unit's states'
│   │       │                        #   units and phases from its layout)
│   │       ├── statistics.py        # statistics.yaml: each series' statistics,
│   │       │                        #   a stream's flow-weighted means and loads
│   │       ├── saving.py            # each unit's state over time, the influents and outlets
│   │       ├── writer.py            # write_solution: a solution in time as saved results
│   │       ├── reader.py            # read_slice: a slice of one table, or its statistics
│   │       └── folder.py            # PlantSolution.save, load_results → SavedResults
│   │
│   ├── transport/
│   │   └── openfoam/
│   │       ├── bridge.py            # SpatialConditions <-> OpenFOAM interface
│   │       └── README.md            # coupling contract documentation
│   │
│   ├── projects/                    # project templates (new_project): bsm1/, bsm2/ (with its
│   │                                #   15 °C ASM1 model file), each with a steady and a
│   │                                #   dry-weather simulate study
│   │
│   ├── models/
│   │   ├── parameter_sets/          # published parameter sets, <model>/<set>.yaml
│   │   ├── ozone_bromate.yaml       # with explicit OH radical chemistry
│   │   ├── uv_h2o2.yaml             # UV/H2O2 AOP
│   │   ├── asm1.yaml                # Activated Sludge Model No. 1
│   │   ├── asm2d.yaml               # ASM2D (bio-P + denitrification)  [SUMO-derived]
│   │   ├── asm2d_chemp.yaml         # ASM2D + saturation-driven chemical-P (ferric); extends: asm2d
│   │   ├── asm2d_tud.yaml           # Delft TUD variant of ASM2D       [Meijer 2004 Tables 6–7; first imported from SUMO]
│   │   ├── asm3.yaml                # ASM3 (storage products replace hydrolysis)  [SUMO-derived]
│   │   ├── asm3_2step.yaml          # ASM3 + two-step nitrification/denitrification (explicit NO2; Kaelin 2009)
│   │   ├── asm3_2step_n2o.yaml      # asm3_2step + two-pathway AOB N2O (NH2OH/NO/N2O; Pocquet 2016); extends: asm3_2step
│   │   ├── asm3_2step_n2o_nhx.yaml  # asm3_2step_n2o with ammonia oxidation on total ammonium (Sumo4N), for mainstream plants
│   │   ├── asmn_n2o.yaml            # ASMN (Hiatt & Grady 2008; 4-step denitrification) + two-pathway AOB N2O (Pocquet 2016); ASM1 base
│   │   ├── asm3_2step_anammox.yaml  # asm3_2step + anammox (NH4+NO2->N2; Strous 1998/1999); extends: asm3_2step
│   │   ├── asm3_2step_comammox.yaml # asm3_2step + comammox complete nitrifier (Kits 2017); extends: asm3_2step
│   │   ├── asm3_biop.yaml           # ASM3 + bio-P extension           [SUMO-derived]
│   │   ├── adm1.yaml                # ADM1 anaerobic digestion (BSM2 form, Rosen-Jeppsson
│   │   │                            #   2006); complete: liquid + gas headspace, state-derived
│   │   │                            #   pH with explicit S_cat/S_an strong-ion states
│   │   ├── wats_sewer.yaml          # original reference-book WATS (Tables 9.1-9.4)
│   │   ├── precipitation_struvite_calcite.yaml  # mineral precipitation (Kazadi Mbamba 2015): struvite + calcite
│   │   ├── precipitation_metal_phosphate.yaml   # iron/Al chemical-P removal (FePO4/AlPO4 + Fe(OH)3/Al(OH)3 hydroxide fraction); kinetic power-law (AD-limited)
│   │   ├── precipitation_metal_phosphate_equilibrium.yaml  # mode: equilibrium (algebraic projection, differentiable)
│   │   └── precipitation_metal_phosphate_bounded.yaml      # supersaturation_form: bounded (differentiable dynamics)
│   │
│   ├── mcp/                         # `aquakin mcp`: tools for an AI assistant (`mcp` extra)
│   │   ├── server.py                # the reading tools (thin wrappers) and the MCPServer serving all
│   │   ├── projects.py              # tools that write a flowsheet and create / edit / run studies
│   │   ├── charts.py                # the chart tool: a study's charts as PNG (SVG without
│   │   │                            #   matplotlib) with their summary, as a Picture
│   │   ├── runs.py                  # starts a study run as a detached `aquakin study run` process
│   │   ├── scripts.py               # run_python (only with --allow-python): a script run in the
│   │   │                            #   project folder, its output bounded
│   │   ├── docs.py                  # the published guide pages: list / read / search (stdlib only,
│   │   │                            #   loaded by setup.py, which bundles them into guide/)
│   │   └── api.py                   # the public API's names, signatures and docstrings
│   │
│   ├── utils/
│   │   ├── blas_threads.py          # limit_scipy_openblas: one thread for SciPy's
│   │   │                            #   OpenBLAS, set once by aquakin/__init__.py
│   │   ├── latex.py                 # AST -> LaTeX rate expressions
│   │   ├── balance.py               # mass / electron (COD) conservation checks
│   │   ├── units.py                 # currency-aware dimensional check of rate
│   │   │                            #   expressions (model.check_units) and what it
│   │   │                            #   could check (units_coverage); re-exports
│   │   │                            #   unit_parse and unit_convert. Distinct from
│   │   │                            #   core/units.py, which only formats units
│   │   ├── unit_parse.py            # Dimension (currency-token algebra) and the
│   │   │                            #   tolerant unit-string parser parse_units
│   │   ├── unit_convert.py          # scale-aware units_match, conversion_factor,
│   │   │                            #   to_base_units, check_time_unit
│   │   ├── rtd.py                   # RTD analysis (E-curve, Morrill index) and the
│   │   │                            #   moment fits fit_dispersion / fit_tanks_in_series
│   │   ├── run_warnings.py          # collect_warnings: what a run warned about, kept
│   │   │                            #   in its record; raised_in names the scenario
│   │   ├── result_files.py          # result files keyed by name (YAML / CSV),
│   │   │                            #   read back bit for bit (studies, saved fits)
│   │   ├── user_frames.py           # USER_CALL_SKIP: a warning names the user's call
│   │   └── yaml_text.py             # load_yaml / dump_yaml: every YAML file aquakin
│   │                                #   reads or writes, with YAML 1.2 scalars
│   │
│   └── study/                       # studies: analyses saved in a project
│       ├── common.py                # file names, kinds, states, StudyError, time grids
│       ├── influents.py             # StudyPlant: a flowsheet study's plant, with the
│       │                            #   influents it feeds from its own tables
│       ├── study.py                 # study.yaml schema, run / check / freeze /
│       │                            #   unfreeze / copy (`aquakin study ...`)
│       ├── running.py               # the run in progress: running.yaml under an OS lock,
│       │                            #   its progress, cancel; one run of a study at a time
│       ├── reactor.py               # the reactor: target (a batch reactor in place
│       │                            #   of the flowsheet): inputs, freeze, runners
│       ├── analysis.py              # what both targets share: fit settings, data
│       │                            #   reading, the Fisher and profile writers
│       ├── project.py               # a project's aquakin.yaml: the CSV style of its results
│       ├── templates.py             # new_project / project_templates: start a project from
│       │                            #   a template folder of aquakin/projects
│       ├── restore.py               # a simulation's plant and solution from its saved
│       │                            #   unit states (no check of the study)
│       ├── simulate.py              # a flowsheet study's plant and a simulation's run
│       │                            #   into a results folder (simulate, scenarios)
│       ├── scenarios.py             # the scenarios kind: named runs or a sweep, each run's
│       │                            #   results in scenarios/<name>/, comparison.csv
│       ├── evaluation.py            # the evaluate kind: a simulation's plant judged by
│       │                            #   evaluate_plant (evaluation.yaml, compliance.csv)
│       ├── older_snapshot.py        # why a study frozen by 0.6.0 cannot run again
│       ├── rebuild.py               # rebuild_run: a fresh simulation's run, checked, then
│       │                            #   restored (restore.py)
│       ├── species_references.py    # study_references: the studies of a flowsheet (or of
│       │                            #   a model file) that name a species a model edit removes
│       ├── query.py                 # read_results: a study's table (its data, a rebuilt
│       │                            #   stream) through plant/saved/reader.py
│       ├── balance.py               # study_mass_balance: a run's mass balance, no solve
│       ├── size.py                  # estimate_results: a run's rows, columns and bytes
│       ├── manage.py                # delete_study (to the project's trash/), rename_study
│       ├── preview.py               # preview_table: a CSV table as a study would read it
│       ├── charts.py                # study_charts: a study's charts as SVG, for the editor
│       └── form.py                  # setting a study up and reading its results
│
├── aquakin_ui/                         # flowsheet editor `aquakin-ui` (`ui` extra)
│   ├── app.py                          # Editor: its state, drawing, undo, canvas events,
│   │                                   #   the unit form, wiring of the modules below
│   ├── page.py / study_page.py         # the trame / Vuetify page; the Studies tab + dialogs
│   ├── repeated.py                     # lists of records edited on the page (study dialog, unit form)
│   ├── kept_names.py                   # the names a change of model keeps for something else
│   ├── checks.py                       # aquakin's background checks of units and plant
│   ├── spec_view.py                    # the Spec tab: the worker's text of the spec
│   ├── files.py                        # open / save the spec, unsaved-edit questions
│   ├── projects.py                     # New project: a template copied into a folder, then opened
│   ├── disk.py                         # follows the project folder: reload a changed spec, relist studies
│   ├── unit_form.py                    # unit-form choices that redraw it; resending its rows
│   ├── plant_form.py                   # the plant settings panel (the flowsheet's options)
│   ├── model_panel.py / model_page.py  # the Model tab: edits checked and saved; its page
│   ├── parameter_sets.py               # the Model tab's published parameter set
│   ├── model_form.py                   # the model panel's draft and its edits (pure)
│   ├── studies.py                      # list / run / freeze studies, Simulate, results
│   ├── document.py                     # the flowsheet document (pure)
│   ├── forms.py                        # unit form from the catalogue (pure)
│   ├── study_form.py / results.py      # study dialog draft; results tables (pure; the
│   │                                   #   charts come drawn by the worker's study_charts)
│   ├── settings.py                     # the user's preferences file
│   ├── catalog.py / icons.py           # catalogue reply, port rules; icons + colours
│   ├── worker.py                       # client of the `aquakin serve` worker
│   ├── jobs.py                         # a study run in its own process (StudyRun)
│   ├── process.py                      # start_piped: one way to start those processes
│   ├── access.py                       # who may use the server: the launch's secret, Host / Origin check
│   ├── window.py                       # the editor's own window (pywebview), a child process
│   ├── launcher.py                     # --install-launcher: the macOS app, Windows shortcuts, Linux entry
│   ├── widget/                         # Vue Flow trame widget + built bundle (serve/)
│   └── icons/                          # line icons per unit kind; app/ the application icon
│                                       #   (scripts/make_app_icon.py)
│
├── installers/                         # install-aquakin.sh / .bat: uv-based editor installers for non-Python users;
│                                       #   scripts/stamp_installers.py pins each release's copy (release.yml)
├── ui-widget/                          # Vue source of the canvas widget (npm run build)
│
├── tests/
│   ├── conftest.py                # shared fixtures: the shipped models, simple_model, make_cstr_plant, ...
│   ├── helpers.py                 # plain functions tests call, written once (test_shared_fixtures.py)
│   ├── unit/
│   │   ├── test_parser.py
│   │   ├── test_nodes.py
│   │   ├── test_loader.py
│   │   └── test_model.py
│   ├── integration/
│   │   ├── test_batch_simple.py     # validates against analytical solution
│   │   └── test_pfr_simple.py
│   ├── validation/
│   │   ├── test_adm1_bsm2_steadystate.py # ADM1 vs published BSM2 AD steady state
│   │   └── test_takacs_vs_bsm1_reference.py # Takács settler vs published BSM1 settler derivative
│   └── fixtures/
│       ├── simple_model.yaml      # minimal 2-species toy model for unit tests
│       ├── wats_sewer_khalil_paper_balanced*.yaml  # stiff sewer sulfur model (+ two depth-resolved
│       │                          #   biofilm forms): the stiff-solver / adjoint test input
│       └── catalysed_decay.yaml   # A -> B on a constant catalyst: only k*[X]0 identifiable
│
├── examples/
│   ├── batch_bromate.py
│   ├── lagrangian_demo.py
│   ├── sensitivity_demo.py
│   ├── bsm1_dry_weather.py            # BSM1 open-loop steady state
│   ├── bsm1_target_srt.py             # hit a target sludge age (SRT) by solving for Qw
│   ├── bsm1_dynamic_influent.py       # BSM1 dry-vs-rain dynamic influent (warm-started)
│   ├── bsm2_steady_state.py           # BSM2 two-model open-loop steady state
│   ├── bsm2_seasonal_temperature.py   # BSM2 cold->warm nitrification effect
│   ├── dgsm_sensitivity_screen.py     # DGSM global sensitivity, forward==reverse
│   ├── ozone_demand_design.py  # worked example: identifiability + experiment design (docs page)
│   ├── ozone_demand.yaml       # its two-reaction ozone-demand model
│   ├── bsm2_ghg_cost_report.py     # GHG (N2O/CO2e) + cost reporting + scenario KPI table
│   └── event_handling.py           # located events: scheduled re-dosing + terminal cut-off
│   # NOTE: the sewer nitrate-dosing models, their batch-fitting / calibration /
│   # sensitivity scripts and their measurement data live in the separate
│   # paper-reproduction repository, not here.
│
├── docs/
│   ├── index.md
│   ├── model_format.md
│   ├── model_chemistry.md
│   ├── adding_models.md
│   ├── model_validation.md          # the Verification and validation section: terms, summary, the table of models
│   ├── vv_<model>.md                # one page per shipped model: verification, validation, calibration checks, limits
│   ├── images/validation/           # its figures, drawn by scripts/validation_figures.py from tests/validation
│   └── project_reference.md         # reference moved out of CLAUDE.md (not built)
│
├── .github/
│   ├── workflows/                   # CI and issue tracking (docs/ci.md)
│   ├── ISSUE_TEMPLATE/tracking.md   # an issue that takes several PRs: numbered steps
│   └── pull_request_template.md     # the PR description's sections
│
├── conftest.py                      # runs the README / user-guide examples as tests (Sybil)
├── plugins/aquakin/                 # the Claude Code plugin: starts `aquakin mcp`, with skills
├── .claude-plugin/marketplace.json  # the marketplace that lists the plugin
├── packaging/claude-desktop/        # the Claude Desktop extension's template (scripts/build_mcpb.py)
├── changelog.d/                     # one changelog fragment per change; towncrier builds CHANGELOG.md at release
├── pyproject.toml
├── README.md
├── CLAUDE.md                        # the briefing for Claude Code sessions
├── LICENSE
└── LICENSES/                        # licences of code adapted from other projects (asdex.txt) and of the editor bundle's Vue Flow, VueUse, d3 and IBM Plex fonts
```

**Key structural rules:**
- `core/` has no Pydantic dependency — only dataclasses and JAX
- `schema/` is the only module that imports Pydantic
- `models/` ships with the package, accessible via `importlib.resources`
- Unit tests use only `tests/fixtures/simple_model.yaml`, never `ozone_bromate.yaml`

---

