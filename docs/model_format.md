# YAML model format

A model file is a YAML document that declares the species, the conditions they
react under, the parameters, and the reactions. aquakin validates it when it is
loaded and compiles it into a differentiable rate function, so nothing has to be
rebuilt to change a model. This page is the reference for the format; for a
step-by-step introduction, see [Your first model](adding_models.md).

## A complete minimal model

First-order decay of a species `A` into `B`:

```yaml
# first_order_decay.yaml
model:
  name: first_order_decay
  version: "1.0"
  description: "A decays to B at a first-order rate."
  references:
    - "Textbook first-order kinetics."

species:
  - name: A
    units: mol/L
    default_concentration: 1.0e-3
  - name: B
    units: mol/L

parameters:
  k: {value: 0.01, units: 1/s, bounds: [1.0e-4, 1.0], transform: positive_log}

reactions:
  - name: decay
    reference: "Textbook first-order kinetics."
    rate: "k * [A]"
    stoichiometry: {A: -1, B: 1}
```

Load it from its file and inspect what aquakin read:

```python
import aquakin

model = aquakin.load_model_from_file("first_order_decay.yaml")
print(model.summary())    # species, reactions, parameters, and the time unit
```

`aquakin.load_model("<name>")` loads a model shipped with aquakin by name; see
the [Model catalogue](model_catalog.md).

## Top-level keys

Every key other than `model:`, `species:` and `reactions:` is optional.

```yaml
model:                    # metadata
  name: <str>
  version: "<str>"                # default "1.0"
  description: <str>
  references: [<str>, ...]        # literature citations
  extends: <model>                # optional: inherit a base model (see below)

species:                  # list of species
  - name: <str>
    description: <str>
    units: <str>                  # default "mol/L"
    default_concentration: <float>  # default 0.0
    composition: {<quantity>: <float or expression>, ...}  # e.g. {COD: 1.0, N: i_XB}
    excluded_from_lab_cod: <bool>  # default false: its COD counts in lab COD
    nitrogen_form: <str>          # oxidized | gas | kjeldahl; omitted: kjeldahl
    dissolved_gas: <bool>         # default false: a measured COD leaves it out
    lumped_tss: <bool>            # default false: the model's suspended-solids state
    phase: <str>                  # soluble | particulate | gas (see "Your first model")

conditions:               # list of condition fields (pH, T, light, ...)
  - name: <str>
    description: <str>
    units: <str>                  # default ""; a temperature must give "K" or "degC"
    default: <float>              # default 0.0

parameters_reference: <str>   # source of every parameter without its own `reference`

parameters:               # model-level (shared) parameters
  <name>:
    value: <float>
    units: <str>                  # also sets the model's time unit (see below)
    description: <str>            # optional: what the parameter is
    reference: <str>              # where the value comes from (see below)
    bounds: [<low>, <high>]
    transform: <str>              # "none" (default) | "positive_log" | "logit"
    prior: {mean: <float>, std: <float>}   # or {range: [<low>, <high>]}
    temperature:                  # rate constant * theta**(T - ref_T)
      theta: <float or name>      # per-degree factor, or a parameter's name
      ref_T: <float>              # temperature at which `value` applies
      condition: <str>            # temperature condition (default "T")

expressions:              # named intermediate rate expressions
  <name>: "<formula>"

conserved_for: [<quantity>, ...]  # default quantities to solve `auto` from

reactions:                # list of reactions
  - name: <str>
    description: <str>
    reference: <str>              # optional but encouraged
    rate: "<expression>"          # inline, or the name of an expression
    parameters:                   # reaction-local parameters (same keys as above)
      <local_name>: {value: <float>, ...}
    stoichiometry:
      <species_name>: <float, "<expression>", or auto>
    conserved_for: [<quantity>, ...]  # overrides the model-level list
    units_acknowledged: <str>     # why the rate's units are unconventional
    conservation_acknowledged: {<quantity>: <str>}  # why a quantity knowingly does not balance

speciation: {...}         # a pH computed from the state
precipitation: {...}      # mineral precipitation
gases: {...}              # which species are dissolved gases
populations: [...]        # biomass, stores, substrates, store_limits (see "Your first model")
positivity_limiter: {threshold: <float>, thresholds: {<species>: <float>}, exclude: [...]}  # see "Keeping states non-negative"
clip_negative_states: <bool>              # default false; every shipped model sets it

remove: {<block>: [<name>, ...]}  # with `extends:` only; species, conditions, reactions, populations, parameters, expressions
```

The `speciation:`, `precipitation:` and `gases:` blocks are described in
[pH, precipitation and dissolved gases](model_chemistry.md). An unknown key
is an error, so a misspelt key is reported at load rather than ignored, and a
reactor or plant unit given a condition the model does not declare refuses it.

## Units and the time unit

The solver never converts a value because of its `units:` string: every value
in the file is used exactly as written. The units matter in three ways.

**The parameter units set the model's time unit.** aquakin has no global time
unit. `t_span` and `t_eval` are read in whatever unit the rate constants are
written in, so the same `t_span=(0, 600)` is 600 seconds for a model whose rate
constants are in `1/s` and 600 days for one in `1/d`. aquakin reads that unit
from the parameter units and reports it as `model.time_unit` (`"s"`, `"min"`,
`"h"` or `"d"`); `model.summary()` prints it. It is `None` when no rate constant
declares a time unit, or when two of them disagree, which is almost always a
mistake: solving a plant with such a model warns and names the two. Declare a
unit on every rate constant, and write them all on the same time unit.

**They let `check_units` find dimensional mistakes**, as described in
[Checking units](#checking-units).

**They label and convert results on request.** A solution reports each species
in its declared unit, and `sol.C_named("SNH", units="mg/L")` converts to another
([Reading results](getting_started.md#reading-results)). A time may be spelled
out (`1/day`), and `mg/l`, `ng/L`, `MLD`, `kPa`, `%` and `kWh` are read too.

## Shared parameters vs reaction-local parameters

Most models of practical interest declare a kinetic constant (e.g. `muH`) once
and reuse it across several reactions. The top-level `parameters:` block is the
right home for these: it produces a single parameter slot that any number of
reactions can reference by its bare name, and calibration then tunes that one
slot.

A reaction's own `parameters:` block holds values that belong to that reaction
alone. Such a parameter is named `<reaction>.<name>` outside the model file, for
example in the list of parameters to fit,
`aquakin.calibrate(..., free_params=["decay.k"])` ([Calibration](calibration.md)).
A name cannot appear in both a model-level and a reaction-local `parameters:`
block; the loader rejects the shadowing. Because `.` joins the two parts, a
reaction or parameter name may not contain one.

## Where a value comes from: `reference` and `parameters_reference`

A parameter's `reference:` names the source of its `value`, ideally one of the
citations in `model: references:`. A top-level `parameters_reference:` covers
every parameter declared in the same file (model-level, reaction-local or a
mineral's `rate_constant`) that gives none of its own; one inherited through
`extends:` keeps its base model's. Neither key changes a result.

```yaml
parameters_reference: "Henze et al. (1987)"
parameters:
  muH: {value: 6.0, units: "1/d"}                     # Henze et al. (1987)
  KX:  {value: 0.03, units: "-", reference: "Gujer (2006)"}
```

## Bounds, transforms and priors

These three keys describe what is known about a parameter, for calibration and
analysis. None of them changes a forward solve.

- `bounds: [low, high]` are hard limits. `calibrate`,
  `profile_likelihood` and the design optimizers keep the parameter inside them.
- `transform:` chooses the scale on which calibration and sensitivity analysis
  work. Use `positive_log` for a quantity that must stay positive and can span
  orders of magnitude, such as a rate constant: the optimizer then works on its
  logarithm, so a step is a relative change. Use `logit` for a fraction that
  must stay between 0 and 1, such as a yield. The default `none` works on the
  value itself. The `bounds` must lie in the transform's domain: above 0 for
  `positive_log`, within `[0, 1]` for `logit`.
- `prior:` is a Gaussian belief about the value, added to the calibration
  objective. Write a measured value with its uncertainty as
  `prior: {mean: 0.67, std: 0.02}`, or a literature range as
  `prior: {range: [0.6, 0.75]}`, which is read as a Gaussian centred on the
  midpoint with the range spanning ±2 standard deviations. A prior's centre
  must lie within the `bounds`. The shipped `asm1` and `adm1` models declare
  priors on their calibration parameters.

## Temperature corrections

A rate constant with a `temperature:` block is multiplied by
`theta**(T - ref_T)` when the rates are evaluated, so its `value` is the
value at `ref_T`. `theta` is usually a number. It can also be the name of
another parameter, which makes the temperature sensitivity something you can
calibrate and analyze like any other parameter:

```yaml
parameters:
  theta_A: {value: 1.07, units: "-", bounds: [1.0, 1.15], prior: {mean: 1.07, std: 0.02}}
  muA: {value: 0.8, units: "1/d", temperature: {theta: theta_A, ref_T: 293.15}}
  bA:  {value: 0.05, units: "1/d", temperature: {theta: theta_A, ref_T: 293.15}}
```

Several rate constants may share one `theta` parameter. A name used in a
reaction's own `parameters:` block is looked up in that reaction first, then
among the model-level parameters. The `theta` parameter must be positive and
cannot carry a temperature correction itself. Without `bounds` it gets
`[1.0, 1.3]` when its value lies in that range, and without `units` it is
labelled `"-"`. Its sensitivity is zero at `T = ref_T`, so estimating it needs
data away from `ref_T` (at two or more temperatures alongside the rate constant
it scales). Only rate constants are corrected: a yield never is. `ref_T` is on
its condition's scale, which the condition declares as `units:` (`K` or
`degC`); a `ref_T` on the other scale is refused at load. A temperature
condition (`T`, or one a correction or block reads) without `units:` is refused.

## Named rate expressions

The `expressions:` block lets you factor out repeated sub-formulas. A
reaction's `rate:` can then be either an inline formula or a reference to
a named expression by bare name. Expressions can reference species, conditions,
parameters and other expressions; the loader resolves them in order and rejects
cycles.

Example:

```yaml
parameters:
  muH: {value: 6.0, units: 1/d, transform: positive_log}
  KS:  {value: 20.0, units: g_COD/m3}

expressions:
  rho_growth: "muH * [SS] / (KS + [SS]) * [XB_H]"

reactions:
  - name: aerobic_growth
    rate: "rho_growth"            # resolves to the expression's AST inline
    stoichiometry: {SS: -1.49, XB_H: 1.0}
```

## Rate expression grammar

A rate expression is built from three kinds of name, numbers, arithmetic and
function calls:

- **Species names** are delimited by square brackets, e.g. `[O3]`, `[Br-]`,
  `[BrO3-]`. Charge suffixes and digits inside the brackets are accepted.
- **Condition references** are delimited by curly braces, e.g. `{pH}`,
  `{fluence_rate}`, `{OH_scavenging}`. The named field must be declared in
  the `conditions:` block, or be produced by a `speciation:` or
  `precipitation:` block.
- **Identifiers without parentheses** name a parameter or a named expression.
  A reaction-local parameter is looked up first and is named
  `<reaction>.<name>` outside the model file; a model-level parameter or an
  expression keeps its bare name.
- **Identifiers with parentheses** call one of the
  [functions](#built-in-functions) below.

Examples mixing all three reference forms:

```yaml
rate: "k_photo * {fluence_rate} * [H2O2]"            # photolysis
rate: "k * [O3] * 10 ** ({pH} - 14)"                  # OH- catalyzed
rate: "{OH_scavenging} * [OH]"                        # lumped sink
```

The grammar of a rate expression:

```
expr    := term (('+' | '-') term)*
term    := unary (('*' | '/') unary)*
unary   := ('+' | '-') unary | power
power   := primary ('**' unary)?
primary := number
         | '[' species_name ']'
         | '{' condition_name '}'
         | identifier ('(' arglist ')')?
         | '(' expr ')'
arglist := expr (',' expr)* ','?
```

Precedence follows Python and ordinary mathematical notation, so `**` is
right-associative, a sign binds looser than it (`-k**2` is `-(k**2)`), and an
exponent may carry its own sign (`k**-1`). Bracket the base when you mean to
raise a negative value: `(0 - k)**2`.

The rest of the syntax follows Python too, so an expression generally means what
it looks like it means:

- A number may use Python's underscore separators, `18446_000`, and scientific
  notation, `1.5e-3`.
- A call may carry a trailing comma, `monod([SS], KS,)`, so a long one written
  across lines does not make its last argument special.
- `max` and `min` take any number of arguments, as Python's do: `max(a, b, c)`.
- `[X] ** 0.5` and `sqrt([X])` are the same thing, guard included: a fractional
  power of a species that can reach zero stays differentiable there.

What is deliberately *not* there is anything that cannot be differentiated or
traced: there are no comparisons, no `if`/`else`, and no `%` or `//`. `^` is not
an operator either — it is exclusive-or in Python and a power to most readers,
so rather than quietly meaning one of them it is refused. Write a power as `**`.

## Stoichiometry coefficients

Each entry of a reaction's `stoichiometry:` block is a **numeric literal**, a
**string expression** in the model's parameters, or **`auto`** (see
[Conservation](#conservation-composition-and-auto-coefficients)). Numeric
literals are precomputed; string expressions are evaluated at the start of every
`solve()` call from the current parameter vector, which means yield / N-content
/ fraction parameters can be calibrated alongside kinetic constants.

```yaml
parameters:
  Y_H: {value: 0.67, transform: logit, bounds: [0.4, 0.85]}

reactions:
  - name: aerobic_growth_heterotrophs
    rate: "rho_hetero_aerobic"
    stoichiometry:
      SS:   "-1 / Y_H"            # symbolic — Y_H is calibratable
      XB_H: 1.0                   # numeric literal — fixed
      SO:   "-(1 - Y_H) / Y_H"
```

A stoichiometric expression may only use numbers, parameters (reaction-local
or model-level) and arithmetic, including `**`. **Species references (`[X]`),
condition references (`{X}`), named expressions and function calls of any kind
are not allowed**: stoichiometry must be state-independent so it can be
evaluated once per integration rather than every ODE step.

The shipped `asm1.yaml` is the worked example: yields (`Y_H`, `Y_A`),
nitrogen content (`i_XB`, `i_XP`), and the decay fraction (`f_P`) are all
model-level parameters with symbolic stoichiometry. Calibrating `Y_H`
adjusts every coefficient that depends on it across aerobic and anoxic
heterotrophic growth in one step.

## Conservation: composition and `auto` coefficients

How to declare a composition, and when to use `auto`, is in [Declaring each
species' composition](adding_models.md#declaring-each-species-composition). The keys:

- `species[].composition`: `{<quantity>: <content>}`, each species' content of a conserved quantity in grams per gram (or per mole)
  of its own measure (quantity names are yours: `COD`, `N`, `P`, `S`, ...). A content is a number or an expression of parameters and
  numbers, as a stoichiometric coefficient is, and one written with parameters is read in the unit they declare (`g_N/kg_COD` is
  converted to grams per gram); write a molar mass times a content per mole (`12 * iC`) with that content in mol/g, or the mass as a
  g/mol parameter, else loading warns (as it does when the numbers come to less than 1; a parameter's value is not judged). `{}` declares a species that carries none. A model declares it on every species or on none.
- `auto` (or `?`) as a stoichiometric coefficient: solved at compile time from
  the balances named by `conserved_for:` (on the reaction, or model-level).
  Every species in the reaction needs numeric contents for those quantities,
  and with an expression among the other coefficients there must be one
  conserved quantity per `auto`. Quantity names are case-sensitive.
- `reactions[].conservation_acknowledged`: `{<quantity>: <reason>}`, the
  quantities the reaction knowingly does not balance, each with a written reason
  ([Acknowledging a known imbalance](adding_models.md#acknowledging-a-known-imbalance)).

| Species key (default) | What it says | It needs |
|---|---|---|
| `excluded_from_lab_cod` (`false`) | leave its COD out of the lab-COD convention (a measured `COD` channel, a plant's mass balance); the conservation check keeps it | a `COD` content |
| `nitrogen_form` | `oxidized` (in `NOx`), `gas` (in no nitrogen channel) or `kjeldahl` (in `TKN`, as when omitted) | an `N` content |
| `dissolved_gas` (`false`) | a gas dissolved in the liquid (ADM1's hydrogen and methane), lost from a sample before it is analyzed: a measured `COD` leaves it out, the conservation check and the mass balance keep it | a `composition:` and the `soluble` phase |
| `lumped_tss` (`false`) | the model's suspended-solids state (ASM2d's `XTSS`, ASM3's `XSS`), which its reactions keep at the TSS of its particulates: the measured `TSS` and the clarifiers read it; without one, TSS is 0.75 g per g COD of the particulates, and loading warns of a particulate that estimate leaves out (one in `g/m3`, a mineral in moles; not a content such as `g_N/m3`) | the `particulate` phase; one per model |

`model.composition(params=...)` gives the table, `model.check_conservation()` what does not balance.

## Built-in functions

The following functions may be called in any rate expression.

### Domain functions

- `arrhenius(A, Ea)` — `A * exp(-Ea / (R * T))`, with `R` = 8.314 J/(mol·K), so
  `Ea` is in J/mol and `T` in kelvin (converted if `T` declares `degC`). For the
  `theta**(T - ref_T)` form the activated-sludge models use, give the rate
  constant a [`temperature:` block](#temperature-corrections) instead.
- `pH_switch(pKa)` — `1 / (1 + 10**(pH - pKa))`, the protonated fraction.
  Requires a condition field named `pH`.
- `pH_inhibit(pH_LL, pH_UL)` — lower-pH Hill inhibition, `1` at high pH and
  `0` at low pH, spanning roughly the `[pH_LL, pH_UL]` window. Requires a
  condition field named `pH`; two number limits with `pH_LL >= pH_UL` are refused.
- `monod(X, K)` — `X / (K + X)`. Saturation Monod term; the standard
  substrate-limitation form in microbial kinetics.
- `monod_inh(X, K)` — `K / (K + X)`. Inhibition Monod; equal to
  `1 - monod(X, K)`. Used as an aerobic/anoxic switch in ASM-family models.
- `monod_ratio(A, B, K)` — `(A/B) / (K + A/B)`, written numerically as
  `A / (K*B + A)`. The substrate-to-biomass ratio form used in ASM
  hydrolysis kinetics.
- `monod_inh_ratio(A, B, K)` — `K / (K + A/B)`. The inhibition counterpart
  of `monod_ratio`. Appears in bio-P models as a gate on the
  storage-to-biomass ratio.
- `safe_div(num, denom)` — `num / denom`, but returns `0` (with a finite
  gradient) where `denom == 0` instead of `inf`/`NaN`. Use it for a ratio
  whose denominator can legitimately reach exactly zero — e.g. a
  substrate-competition fraction `safe_div([A], [A] + [B])` where both
  substrates can deplete to 0 — so the rate takes its physical limit `0`
  there, without padding the denominator with a small dimensionless constant.

### General math functions

For rate laws the domain vocabulary above does not cover.

- `exp(x)` — natural exponential. For an exponential factor that is not an
  Arrhenius temperature correction: a Beer–Lambert attenuation
  `exp(-alpha * {z})`, a thermal-inactivation term, an explicit sigmoid. The
  argument must be dimensionless, which `check_units` enforces.
- `log(x)` — natural logarithm, for a logarithmic driving force such as
  `R*T*log([Q] / K)`. The argument must be dimensionless (take the ratio
  first). For a base-10 logarithm, divide by `log(10)`.
- `sqrt(x)` — square root, the clearer spelling of half-order kinetics than
  `[X] ** 0.5`. Halves the argument's units, so a half-order rate constant
  must carry the matching half-order units.
- `min(a, b, ...)` — elementwise minimum; the ceiling counterpart of `max`. A
  two-sided clip is `min(hi, max(lo, x))`.
- `max(a, b, ...)` — elementwise maximum, as in `max(0, P_gas - P_atm)` for a one-way flux.
  At a tie its derivative and `min`'s are the two sides' mean, but `max(x, 0)` has `x`'s own
  if `x` only adds and multiplies concentrations and positive numbers, or divides by one.

`log` and `sqrt` are guarded so their **gradient** stays finite where the
underlying function's is not — at a fully depleted species, which is where a
half-order or logarithmic term routinely sits, and where an unguarded
derivative would be `inf` and would poison the whole parameter gradient.
`sqrt(0)` is `0`, and a (transiently) negative argument gives `0` rather than
`NaN`. `log` is different: a logarithm has no finite limit at zero, so the
value there is `-inf` and no stand-in is invented. A model using `log` must
keep its argument positive — set `clip_negative_states: true`, or write the
term so the argument cannot reach zero, e.g. `log(1 + [X]/K)`.

### Rate functions of your own

When your rate law needs a function none of the above provides, register one
instead of folding the term into a precomputed condition field — a coefficient
hidden in a condition field is outside the parameter vector, and so outside
calibration, sensitivity and identifiability.

A rate function is a small class: a frozen dataclass whose fields are its
arguments, carrying the name it is called by in a rate expression
(`FUNCTION_NAME`), an identifier (`KIND`: any string no built-in uses, usually
the same as `FUNCTION_NAME`) and the arithmetic itself (`op`), written with
`jax.numpy` so it differentiates. It subclasses `aquakin.RateFunction`, the base
every rate function shares, built-in or your own; its arguments are annotated
`aquakin.ASTNode`, the type of a parsed sub-expression.

```python
from dataclasses import dataclass
import aquakin
from aquakin.core.kernels import safe_pow

@dataclass(frozen=True)
class HillNode(aquakin.RateFunction):
    X: aquakin.ASTNode
    K: aquakin.ASTNode
    n: aquakin.ASTNode

    KIND = "hill"            # a unique identifier, usually the function name
    FUNCTION_NAME = "hill"   # how it is spelled in a rate expression

    @staticmethod
    def op(o):               # ONE tuple: the fields in order
        x, k, n = o
        xn = safe_pow(x, n)  # x**n, with a finite derivative at x = 0
        return xn / (safe_pow(k, n) + xn)

aquakin.register_rate_function(HillNode)
```

`register_rate_function` returns the class, so it also works as a decorator
(`@aquakin.register_rate_function` above `@dataclass(frozen=True)`).
`hill(X, K, n)` is now callable in any rate expression, and its constants are
ordinary model parameters:

```yaml
rate: "k * hill([S], K_h, n_h) * [S]"
```

A registered function is not second class. It parses, evaluates, reaches the
same batched rate kernel (bit-identically to its own scalar path), and
differentiates exactly as a built-in does.

Three things to know:

- **Register before loading.** A model compiles its rate expressions when it is
  loaded, so call `register_rate_function` before the `load_model` or
  `load_model_from_file` that loads a model using the function. A model file naming an
  unregistered function fails at load, listing what is available.
- **Names cannot shadow a built-in.** Registering `monod` is refused, because it
  would change what every existing model file using that name means; a `KIND`
  a built-in or another registered function already uses is refused too. Defining a
  node class is never on its own enough to add a function — only
  `register_rate_function` is.
- **Your `op` gets none of the built-in guards.** The built-in functions keep
  their gradients finite at a depleted species; plain `jax.numpy` arithmetic
  does not. A fractional power at zero has an infinite derivative — written as
  `x**n`, the example's Hill term with `n < 1` would have one at `x = 0`, which
  is where a depleted species sits, and it would poison the whole parameter
  gradient. Use the guarded helpers in `aquakin.core.kernels`: `safe_pow(x, e)`
  for `x**e`, `safe_sqrt(x)` and `safe_log(x)`. Each keeps the value exact and
  the derivative finite at zero (`safe_log`'s value there is still `-inf`, so
  keep its argument positive). None of them gives a negative base with a
  fractional exponent a real value: that is `NaN`, as it should be. Write the
  rest of the arithmetic so it stays finite over the states your model
  reaches.

Optionally, declare how the result's dimension follows from the arguments', so
`check_units` can check expressions using it. Without this the dimension is
simply unknown and the check is skipped for that subexpression:

```python
    @staticmethod
    def DIMENSION(args):          # args: each argument's Dimension, or None
        from aquakin.utils.units import DIMENSIONLESS
        return DIMENSIONLESS      # a Hill term is a saturation fraction
```

`aquakin.registered_rate_functions()` lists what is registered, and
`aquakin.core.registry.unregister_rate_function(name)` removes one — useful
when iterating in a notebook.

## Keeping states non-negative

A stiff solve can step a nearly depleted species slightly below zero, where a
Monod or ratio term gives a large, wrong rate and the solve can blow up. Two
opt-in keys guard against it. Where every concentration is non-negative the first
changes nothing; the second changes rates only below its threshold.

- `clip_negative_states: true` evaluates the rates (and a state-derived pH)
  with negative concentrations treated as zero. Transport and the reported
  states still use the unclipped values, so mass balances stay exact. Every
  shipped model sets it.
- `positivity_limiter: {threshold: 1.0e-3}` slows each process once a species it
  consumes falls below `threshold`, so that species approaches zero without
  crossing it. The whole process slows, so every reaction stays balanced.
  `threshold` is read in each species' own unit; `thresholds: {SALK: 1.0e-6}`
  gives a species its own where that number is a normal level (1 mol/m³ for an
  alkalinity in kmol/m³). `exclude: [...]` exempts species that normally sit
  below it, such as a dissolved metal (`asm2d_chemp` excludes iron). A default
  `threshold` above a consumed species' `default_concentration` warns.

The clip protects the rate laws from a negative input; the limiter keeps the
state from going negative. A model can use both.

## Inheriting a model: `extends:`

A model that differs from another by a few parameters or rates can inherit it
instead of copying it, so a correction to the base reaches every variant.
`model.extends:` names a shipped model, or a file path relative to the
extending file (anything containing `/` or ending in `.yaml`):

```yaml
model:
  name: asm1_cold
  extends: asm1
  description: "ASM1 with a slower autotroph growth rate and no ammonification."

parameters:
  muA: {value: 0.5}          # changes only the value; units, bounds and prior stay

remove:
  reactions: [ammonification]
```

The derived file is merged onto the base before it is validated:

- `remove:` first drops what it names from the base (an unknown name is an error), so a name
  declared again is replaced; a species not declared again leaves the base's stoichiometry (a coefficient the file gives it is an error).
- In `species:`, `conditions:`, `reactions:` and `populations:`, an entry
  whose `name` is in the base changes only the fields it gives (a new `rate`
  keeps the reaction's `stoichiometry`); a new name is added at the end. One
  list naming an entry twice is an error. A `stoichiometry:` merges species by
  species, and a species given as `null` is dropped: `{B: null, C: 1}` turns
  the base's `A -> B` into `A -> C`. `composition: {}` replaces the base's.
- Every other block merges key by key; a value that is not a mapping, such as a
  list or a number, replaces the base's.

New parameters are added after the base's, so the order of the parameter vector
can differ from a hand-written copy; refer to parameters by name. The shipped
`asm1_ammonia_limitation` model is `asm1` plus one extra switch, written this
way.

## Checking units

`model.check_units()` reads the `units:` strings on species, parameters and
conditions to check every rate expression for dimensional consistency. It is
currency- and scale-aware (`g_COD/m3` and `g_N/m3` differ, `mg/L` is `g/m3`,
`kg/m3` is another scale). It catches a Monod term comparing two currencies, a
sum of unlike terms, a dropped concentration factor, rates on different time
units, and a computed exponent that is not dimensionless or has a dimensioned
base (a temperature exponent, `theta ** ({T} - 293.15)`, is allowed).

It also checks each rate against the stoichiometry. A species whose
coefficient is a fixed `+1` or `-1` changes by exactly the rate, so the rate
must be in its concentration per time (1 g P taken up per unit: g P/m3/d). And
the species of one reaction must imply one scale: a numeric yield between `S`
in `g/m3` and `X` in `kg/m3` is flagged, a parameter declaring the conversion
(`g/kg`) is not; `check_stoichiometry=False` turns this part off. A blank or
unparseable unit is skipped: `aquakin.units_coverage(model)` reports which
reactions were checked in full, and which unit kept each other one from it.

A literal half-saturation constant written inline, as in
`0.1 / (0.1 + [S_NO])`, is read as an inhibition term (dimensionless) when it
is its own subexpression, for example a named expression.

Some published formulations are knowingly unconventional in their units, for
example a molar mass written as a bare number. Give such a reaction a written
reason:

```yaml
  - name: gas_outflow_h2
    rate: "q_gas_norm * [S_gas_h2]"
    units_acknowledged: "Partial pressures divide by molar masses written as bare numbers."
    stoichiometry: {S_gas_h2: -1.0}
```

`check_units()` then leaves that reaction's findings out of its result;
`check_units(include_acknowledged=True)` still shows them, and
`model.units_acknowledged` lists the reasons.

## Notes

- aquakin reads YAML 1.2, where only `true` and `false` are booleans: a
  species or parameter named `NO`, `ON`, `Y` or `N` needs no quotes, and
  `1e-5` is a number. (Older YAML 1.1 tools read `NO` as `false`; quoting it,
  `"NO"`, still works and keeps the file readable by them.)
- Every number must be finite (`.nan`, `.inf`, `1e999` and `true` are errors). A
  species name must read as `[name]` in a rate expression (`NH4+`; no space or
  bracket), and is not `Q` or `T`: those are a stream's flow and temperature.
- A mapping may not repeat a key (a species listed twice in one
  stoichiometry, say): the error names the key and both lines.
- `default_concentration` is a reference value, not an experimental initial
  condition. Override at runtime via the `C0` argument to `solve()`.
- `references` and `reference` are free-form: cite the source literature.
