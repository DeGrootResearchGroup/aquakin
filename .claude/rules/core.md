---
paths:
  - "aquakin/core/**"
  - "aquakin/utils/**"
---

# Rules — `aquakin/core/`

AST rate evaluation, the expression languages' shared parsing, guarded
numerics, parameter namespacing and conditions. Loaded automatically when
editing files under `aquakin/core/` or `aquakin/utils/`.

**Topic rules split out of this file** (each auto-loads for its own files; read
it on demand when a change elsewhere, e.g. the wiring in `core/compiler.py` or the
schema in `schema/model_spec.py`, touches the topic):

| Rule | Loads for | Covers |
|---|---|---|
| `core-speciation.md` | `core/ph_solver.py`, `core/speciation.py` | the charge-balance pH solver, derived conditions, the `speciation:` block |
| `core-precipitation.md` | `core/precipitation.py`, `core/precipitation_equilibrium.py`, `core/precipitation_plan.py` | the precipitation rate law, the `precipitation:` block, the algebraic equilibrium mode |
| `core-rate-functions.md` | `core/nodes.py`, `core/registry.py`, `core/parser.py`, `core/vector_kernel.py` | registering a rate function, authoring a node (one `op`, everything derived), the vectorized rate kernel |

## Layering

`core` and `utils` are one level (they import each other) and must not import
`schema`, `integrate`, `plant` or `study`, not even inside a function body:
`tests/unit/test_layering.py` fails on one. A piece both `core` and a higher
layer need lives in `core` and is re-exported upward (`default_atol` is in
`core/tolerance.py`). The test allows exactly two exceptions, each because a
public `CompiledModel` method needs the layer above:
- `CompiledModel.influent` imports `plant.influent`, because `net.influent(...)`
  is how plants build their feed.
- `utils/composition.py` imports `schema.loader.load_model`, because
  `CompiledModel.composition()` falls back to a shipped model's table, picked
  from the `extends:` chain the loader recorded (`Source.bases`), and only the
  loader gives that base's species list to compare against.

Add no third: move the shared piece down instead.

**Compute no JAX array when a module is imported**: a module-level constant is
a Python float or a numpy array, never a `jnp` call (`LN10` in
`core/temperature.py` is a literal for this reason). Evaluating `jnp` at import
starts JAX's backend, and a process forked after that hangs on its first
compilation; the mutation run forks its workers from a process that has
imported aquakin. `test_workers_start_jax_after_the_fork` in
`tests/unit/test_check_mutants.py` fails on one.

## A model's `extends:` chain

- **Resolve `extends:` only through the loader** (`resolve_extends` in
  `schema/loader.py`), and read a loaded model's chain from `Source.bases`
  (`core/provenance.py`), which the loader fills from the resolution it
  validated. Do not re-read a model's files to find its base: a second copy of
  the name-versus-path rule drifts from the loader's (one took a backslash path
  for a shipped model's name), and the files may have changed since the model
  was built.

## Charts (`core/charts/`)

- **Every chart is a `ChartSpec` drawn by `to_svg` or `draw`.** A builder (the
  solutions' `species_chart`, `plant/charts.py`'s `stream_chart`) holds what the
  numbers mean; the renderers know nothing of wastewater, so the editor, the
  assistant and a notebook draw one chart the same way. Do not draw a chart
  anywhere else: the editor shows the SVG the worker's `study_charts` drew
  (`.claude/notes/charts-design.md`).
- **The SVG carries classes, never colours**, so the page's CSS themes it
  (light and dark, the hover; `aquakin_ui/page.py` styles every class `to_svg`
  writes, `ak-chart-c<i>` included). A change to what `to_svg` writes is checked
  against the files in `tests/fixtures/charts/`, the editor's own drawing
  before the move: change them only for a change meant to be seen.
- **`draw` leaves colours to matplotlib's cycle and passes `**kwargs` to
  every `ax.plot`**: `sol.plot` is built on it and must keep its figure.

## AST Rate Expression Evaluation

A rate expression is parsed to an AST once, at load time, and compiled to a
JAX callable; the tree is never walked in the hot path. Each node documents its
own mathematics in its docstring, and `core-rate-functions.md` covers how a node
is authored. The contract below is what the nodes must keep.

### Node Types

- **Leaves** are `SpeciesNode`, `ParamNode`, `ConditionNode` and
  `ConstantNode`. A condition is read as `condition_arrays[field][loc_idx]`
  inside the trace, so it stays differentiable.
- **A rate must stay finite, and so must its gradient, at a depleted state.**
  Species deplete to exactly zero in normal operation, so a singular derivative
  there is the common case, not a corner one. Every node whose arithmetic can
  reach one is guarded:

  | Spelling | Guard | Off the domain it returns |
  |---|---|---|
  | the Monod family, `safe_div` | `_safe_ratio` (`core/nodes.py`) | 0 where the denominator is exactly 0 |
  | `sqrt` | `safe_sqrt` (`core/kernels.py`) | 0, derivative 0 |
  | `**` | `safe_pow` (`core/kernels.py`) | exactly what plain `**` gave; derivative 0 |
  | `log` | `safe_log` (`core/kernels.py`) | `-inf` (the gradient only is guarded) |
  | `exp`, `max`, `min` | none | (smooth or subdifferentiable everywhere) |

- **Every guard is a double-where**: guard the argument as well as the result,
  because a single `where` still back-propagates a NaN through the masked
  branch.
- **What a guard returns off its domain is a modelling decision per function.**
  `log` keeps `-inf` because a logarithm has no finite limit at zero to adopt
  and inventing one would silently change the model; a model that uses `log`
  must keep its argument positive (`clip_negative_states`, or
  `log(1 + [X]/K)`). Do not "fix" it to a finite value.
- **`sqrt([X])` and `[X] ** 0.5` must agree**, which is why `**` is guarded
  too. `safe_pow` fires only at an exactly-zero base with an exponent below one
  and computes that branch under `stop_gradient`, so it changes no value.
- **A traced exponent must not meet `log(base)` at a non-positive base.** The
  generic `pow` JVP's exponent term `base ** exp * log(base)` is NaN there, and
  an explicit zero tangent (a parameter while only the state is differentiated,
  or any value read from the kernel's concatenated pool) does not cancel it, so
  the whole forward Jacobian goes NaN. `safe_pow` holds a traced exponent off
  the tape off the positive bases (its exponent derivative there is 0). Keep the
  guard in `safe_pow`, not in the kernel, so both evaluators keep one `op`; the
  `powc` kernel's static exponent is an op-count saving, not this guard.
- **Put a guarded numeric in `core/kernels.py` when a second language will
  evaluate it**, and nowhere else: the same spelling must mean the same thing in
  every language. `core/time_expr.py` binds `sqrt` and `log` to these, not to
  `jnp`; a clock starts every solve at `t = 0`, where their derivative is
  infinite, and the failure is quiet (the forward solve is right, the gradient
  breaks). `_safe_ratio` stays in `nodes.py` because only the rate language has
  the Monod family and `safe_div`.
- **A node's `op` is the one implementation**, shared by the scalar closure and
  the vectorized kernel, so the two paths are bit-identical by construction. Do
  not write a second evaluation of a node anywhere.

### One tokenizer, three languages (`core/lexer.py`)

aquakin reads three expression languages: rate expressions (`core/parser.py`),
expressions of time (`core/time_expr.py`) and measure expressions
(`plant/measures.py`). Control laws (`plant/control_law.py`) are the time
language's `ClosureParser` with other leaves. Their grammars and leaf rules
differ on purpose; how text becomes tokens does not.

- **Every language tokenizes with `core/lexer.py`'s `tokenize`.** Do not write
  another tokenizer: the lexing rules (an exponent is taken only when a digit
  follows, so `1e` is `1` then the name `e`) are subtle, and copies drift.
- **Each language keeps its own error class**, passed to `tokenize` as
  `error=`, so a message names the language the reader is writing in.
- **A parse error carries its position**: raise it through
  `located(error, message, position)`, so a front end marks `exc.position`
  (the editor's caret) without parsing the message. Write a token kind in a
  message with `spell(kind)` (`')'`, not `RPAREN`).

### One precedence, three languages (`core/precedence.py`)

- **Every language subclasses `PrecedenceParser`**, supplying `primary()` for
  its own leaves and one hook per operation (`add`, `subtract`, `multiply`,
  `divide`, `negate`, `power`). Do not give a language a grammar of its own.
- **A language that does not allow an operation raises in its hook**: that is
  how a measure expression stays affine. The base `power` already refuses, so a
  new language is safe before it has thought about powers.
- **Precedence is Python's**: a sign binds looser than a power (`-2**2` is
  `-(2**2)`), `**` is right-associative and its exponent may carry a sign.
- **Call arguments go through `arglist()`** (it takes Python's trailing comma),
  and arity through `accepts()` and `spell_arity()`, so the check and its
  message agree. An associative function (`ASSOCIATIVE_CALLS`: `max`, `min`)
  takes more arguments than it declares and folds left, as Python's builtins do.
- **An expression means what a Python reader thinks it means**; every departure
  is deliberate and listed. `tests/unit/test_python_consistency.py` draws that
  line against Python's own `eval`. **Touch the grammar, add to that corpus.**
- `core/lexer.py`, `core/precedence.py` and `core/kernels.py` are what the
  languages share. **A divergence between languages in any of them is a bug**,
  not a difference of taste.
- **Changing `core/lexer.py` or `core/precedence.py` is a `full-ci` change.**
  Guard it by re-parsing every expression in every shipped model, fixture and
  example and comparing the ASTs: a refactor that changes no AST changes no
  model.

### Parser

`core/parser.py` is a recursive-descent parser with no external parser
dependency, built on the precedence above. Species are written in square
brackets (`[O3]`), condition fields in braces, and a bare identifier is a rate
constant.

## The exact rational export (`core/rational.py`)

- **It writes a node as a rational function only through `_RATIONAL_NODES`**,
  and `tests/unit/test_rational.py` checks every entry against the node's `op`.
  A new node that is rational (a Hill term, say) gets an entry there; until it
  has one, the export refuses it, which is safe.
- **Anything of a fixed value is folded by the node's own `op`** (conditions,
  known parameters), never re-derived, and written with `exact` (the shortest
  decimal of the float, the number as a model file writes it).
- **It must equal `dCdt` where it holds**: every shipped model is either
  exported and compared with `dCdt`, or refused for a recorded reason
  (`SHIPPED` in that test); a new shipped model gets an entry.
- **The rank test claims a certificate only for full rank.** Reduction modulo
  a prime and evaluation at a point can only lower a rank, so full column rank
  proves identifiability and a deficiency is only probable. Do not report a
  deficiency as proved; it needs an exhibited symmetry.
- **Stop early on a repeated rank only when every coordinate is a column**
  (all initial states unknown): the observability chain's stabilization does
  not hold for a projection onto the parameters.
- **A symmetry is a candidate until `verify_symmetry` proves it**, whichever
  search found it (both build their conditions with `_Ansatz`): a lift can
  return a wrong small fraction. Widen the check only with an exact step,
  never by evaluating at random points, which proves nothing.
- **`certify` claims every verdict only when `span == n - rank`**: the rank test
  bounds the generic rank from below, the symmetries from above. Likewise
  `identifiable_functions` claims `complete` only on such a certificate.
- **Modular arithmetic lives in `core/modular.py`**; do not write another
  Gaussian elimination mod a prime.
- **Derive the insufficient sensor sets from the minimal sufficient ones**
  (`SensorLattice.insufficient`), never from the screen: only then do the two
  proved families classify every subset.

## Structural Jacobian patterns (`core/jacobian_pattern.py`)

- **The tracer must never miss a nonzero.** A primitive without a precise rule
  takes the conservative fallback (every output on every input) and records its
  name in `fallbacks`; a precise rule is added only with a test in
  `tests/unit/test_jacobian_pattern.py` that compares it with `jax.jacfwd`.
- **Only trace-time constants are known values.** A rule may drop a dependency
  for a known zero factor or resolve a known index; anything passed as an
  argument is unknown, whatever its value.
- **It follows the primal, not a `custom_jvp` rule**, so a custom derivative
  that is nonzero where its function is structurally constant would be missed.
- **The walk evaluates primitives with NumPy, not by binding them.** Binding a
  primitive eagerly compiles it for each new shape, which made a new reactor
  size cost seconds. A NumPy rule in `core/jaxpr_numpy.py` is added only for a
  result NumPy reproduces exactly (no transcendentals, powers or integer
  division), with a case in `tests/unit/test_jaxpr_numpy.py` comparing it with
  `primitive.bind`; anything else returns `None` and is bound.

## Parameter Namespacing

A rate constant is written by its local name (`k1`) and stored under
`reaction_name.k1`; a model-level parameter keeps its bare name. Users always
address the stored name (`free_params=["O3_Br_direct.k1"]`).

- **A bare name in a rate expression resolves reaction-local first, then
  model-level, through `core/context.resolve_param_key`.** Every reader of a
  rate expression's parameters (the scalar closure, the vectorized kernel, a
  `temperature.theta` reference, the units audit) calls it; do not write the
  lookup again, or two readers can disagree about which parameter a name means.
- The flat `params` vector and `param_index` are built once at
  compile time and stored in `CompiledModel`; rate constants are always read
  from `params`, never baked into a closure, so AD and calibration reach them.

## SpatialConditions

- **Conditions are arrays, indexed inside the trace.** `SpatialConditions`
  holds one 1-D array per field (shape `(n_locations,)`), and a rate indexes it
  with `loc_idx`, so a condition field can be differentiated and `vmap` turns the
  index into a gather.
- **`OperatingConditions` is a `SpatialConditions`**, built from scalars for one
  location, so it works unchanged in every reactor. Lead 0-D examples with it;
  use `SpatialConditions` (or `uniform`) for a spatially varying case.
- **`with_(**overrides)` must refuse a field the object does not carry**
  (`ValueError` listing the declared fields), because a misspelt name would add
  a field no rate reads. A new field is built with `uniform`. The recommended
  pattern is `model.default_conditions().with_(T=283.15)`.
