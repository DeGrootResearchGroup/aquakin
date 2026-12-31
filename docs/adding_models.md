# Your first model

This page walks through writing a reaction model of your own, from an empty
file to a model you can solve, check and differentiate. The
[YAML model format](model_format.md) is the reference for every key used here.

The example is chlorine decay in a water sample. Free chlorine (HOCl) is used up
in two ways: quickly by a small amount of reactive material R, and slowly by
everything else in the water, which is in such excess that it is lumped into a
first-order rate.

| Reaction | Rate |
|---|---|
| HOCl + R → products | k_fast [HOCl][R] |
| HOCl → products | k_bulk [HOCl] |

## 1. Write the model file

Save this as `chlorine_decay.yaml`:

```yaml
# chlorine_decay.yaml
model:
  name: chlorine_decay
  version: "1.0"
  description: "Free chlorine decay with a fast-reacting fraction and a slow bulk demand."
  references:
    - "Your citation for the rate constants here."

species:
  - name: HOCl
    description: "Free chlorine"
    units: mg/L
    default_concentration: 2.0
  - name: R_fast
    description: "Fast-reacting chlorine demand"
    units: mg/L
    default_concentration: 0.5

conditions:
  - name: T
    description: "Water temperature"
    units: K
    default: 293.15

parameters:
  k_fast:
    value: 0.5
    units: L/(mg*h)
    bounds: [0.01, 10.0]
    transform: positive_log
  k_bulk:
    value: 0.05
    units: 1/h
    bounds: [0.001, 1.0]
    transform: positive_log
    temperature: {theta: 1.05, ref_T: 293.15}

clip_negative_states: true

reactions:
  - name: fast_demand
    reference: "Your citation"
    rate: "k_fast * [HOCl] * [R_fast]"
    stoichiometry: {HOCl: -1, R_fast: -1}
  - name: bulk_decay
    reference: "Your citation"
    rate: "k_bulk * [HOCl]"
    stoichiometry: {HOCl: -1}
```

What each block does:

- `species:` lists what the model tracks. `default_concentration` is a
  convenient starting point, not a measurement; you can give other initial
  concentrations when you solve.
- `conditions:` lists the fields the rates may depend on that are not species,
  here the temperature.
- `parameters:` holds the rate constants. They are declared at the top level so
  that a reaction refers to them by name, and calibration has one value to
  adjust. `bounds` and `transform` matter only when you calibrate or analyze
  the model: `positive_log` keeps a rate constant positive and lets it vary
  over orders of magnitude. The `temperature:` block makes `k_bulk` increase by
  5 % per degree above 20 °C (293.15 K).
- `clip_negative_states: true` evaluates the rates as if a negative
  concentration were zero. A stiff solve can step a nearly used-up species
  slightly below zero, where a rate such as `k_fast * [HOCl] * [R_fast]` would
  turn negative and run the reaction backwards. Every shipped model sets it;
  set it in yours.
- `reactions:` gives each reaction a rate, written in the
  [rate-expression language](model_format.md#rate-expression-grammar) with
  species in `[...]`, and a stoichiometry saying how much of each species one
  unit of rate consumes (negative) or produces (positive).

## 2. Load it and read it back

```python
import aquakin

model = aquakin.load_model_from_file("chlorine_decay.yaml")
print(model.summary())
```

The summary lists the species, conditions, reactions and parameters as aquakin
read them, and a line you should always check:

```text
  Time unit: h (t_span / t_eval are in hours)
```

aquakin has no fixed time unit. It reads the unit from your rate constants
(`1/h` here), and every time you pass to a solve is in that unit. If the line
says the time unit cannot be determined, a rate constant is missing its
`units:` or two of them use different time units.

To see the reactions laid out as a Petersen matrix, a row per reaction and a
column per species, with each coefficient as you wrote it and each rate beside
its row:

```python
matrix = model.petersen_matrix()
print(matrix.to_markdown())               # matrix.to_markdown(values=True) for numbers
```

`matrix.coefficients` holds the numbers at the default parameters (pass a
parameter vector to `petersen_matrix` for others), and `matrix.to_latex()`
writes the table for a paper.

## 3. Check it

```python
print(model.check_units())   # [] when every rate is dimensionally consistent
```

% invisible-code-block: python
%     assert model.check_units() == []

`check_units` reads the `units:` strings and checks each rate: that it is a
concentration per time, that terms added together have the same units, and
that a rate matches the species it changes one for one. An empty list means
no problems were found in the units it could read. It says nothing about a unit
that is missing or that aquakin cannot read, so give every species and parameter
one and look at `aquakin.units_coverage(model)`, which lists any reaction not
checked in full and the unit that stopped it. In a plant, `plant.check()` names a
parameter whose unit cannot be read in a rate. Write a pure number's unit as
`"-"` (`dimensionless`, `unitless` and `none` are read too).

If your species carry conserved quantities, such as COD, nitrogen or
phosphorus, declare them with `composition:` and
`model.check_conservation()` will report any reaction that does not balance
(see [Declaring each species' composition](#declaring-each-species-composition)).

## 4. Solve it

```python
reactor = aquakin.BatchReactor(model, model.default_conditions())
sol = reactor.solve(
    model.default_concentrations(),
    t_span=(0.0, 24.0),                # hours, the model's time unit
    params=model.default_parameters(),
)
print(sol.final_named(["HOCl"]))       # about 0.44 mg/L after 24 h
```

% invisible-code-block: python
%     assert round(float(sol.final_named(["HOCl"])["HOCl"]), 2) == 0.44

To solve at another temperature, change only that condition:

```python
cold = aquakin.BatchReactor(model, model.default_conditions().with_(T=283.15))
```

## 5. Differentiate it

Every solve can be differentiated with JAX, which is what sensitivity analysis
and calibration build on:

```python
import jax

def chlorine_after_24_h(params):
    sol = reactor.solve(model.default_concentrations(), t_span=(0.0, 24.0), params=params)
    return sol.C_named("HOCl")[-1]

print(model.parameters)                            # the order of the parameter vector
print(jax.grad(chlorine_after_24_h)(model.default_parameters()))
```

% invisible-code-block: python
%     _g = jax.grad(chlorine_after_24_h)(model.default_parameters())
%     _i = model.param_index
%     assert float(_g[_i["k_bulk"]]) < -1.0, "the k_bulk gradient stated below changed"
%     assert 0.0 < float(_g[_i["k_fast"]]) < 0.1, "the k_fast gradient stated below changed"

The second entry, for `k_bulk`, is large and negative: a faster bulk decay
leaves less chlorine. The first, for `k_fast`, is small and positive, which
may surprise: the fast demand uses up all of R_fast either way, so a larger
`k_fast` only makes that 0.5 mg/L drop happen sooner, and the slow first-order
decay then works on less chlorine for the rest of the day. The
[Sensitivity analysis](sensitivity_and_calibration.md) and
[Calibration](calibration.md) pages go on from here.

## Common mistakes

- **Mixed time units.** A rate constant in `1/d` beside one in `1/h` makes the
  time unit undetermined and the rates wrong by a factor of 24. `check_units`
  reports it.
- **`^` for a power.** Write `[X] ** 2`; `^` is refused.
- **The same parameter name at both levels.** A name declared in the top-level
  `parameters:` cannot also be declared in a reaction's own `parameters:`.
- **`log` of something that can reach zero.** Write `log(1 + [X]/K)`, or keep
  the argument positive some other way.

### A result far below zero

A solve that ends with a concentration more than 100 of its own tolerances below zero
gives a `NegativeStateWarning`: no amount can be negative. An amount below a millionth
of the largest concentration beside it is passed over.

- **Without `clip_negative_states: true`**, the rates may have run away from a state just
  below zero. Do not use the result: set the clip, or give a tighter `atol`.
- **With it**, the model's own equations go there: a process goes on using a species that
  has run out, because its rate has no term that stops it. Give the rate one, such as
  `[NH4]/(K + [NH4])`. (`asm1` takes up ammonia without; `asm1_ammonia_limitation` has
  it.) A start or a feed that gives a total less than its parts does the same to a total
  such as `XTSS`.

Charge balances (an alkalinity, or a species with `composition: {charge: ...}` alone)
may be negative, and are not checked. Nor is a solve inside `jax.jit` or `jax.grad`,
whose states have no values yet, and that includes the solves of `calibrate`,
`sample_posterior` and `monte_carlo`: solve once yourself with the fitted or a sampled
parameter vector. Only the last saved
state is judged, so look yourself for a dip in between, as when a plant starts far from
where it settles.

## Declaring each species' phase

Each species can say which phase it is in: `soluble`, `particulate`, or `gas`
for a gas-phase state the model carries itself, such as a digester headspace.
A clarifier settles the particulates, a biofilm holds them in place while the
other species diffuse. A clarifier settles the species in its own list, so a
particulate the model gains must be added to it: the editor does that, with its TSS factor, when a
unit changes model or a species is added in the **Model** tab, and
`plant.check()` (the **Checks** tab) warns about a particulate a clarifier or
separator leaves out. In a flowsheet written by hand, list them all:
`particulate_species` left out means ASM1's.

```yaml
species:
  - {name: SS, phase: soluble, units: g_COD/m3}
  - {name: XS, phase: particulate, units: g_COD/m3}
```

A species without `phase:` is particulate when its name starts with `X`, a gas
when it starts with `S_gas_`, and soluble otherwise, the naming convention of
the ASM and ADM families. Every shipped model declares the phase of every
species.

## Declaring each species' composition

A species can declare its content of conserved quantities, in its own measure,
with `composition:`. The quantity names are yours to choose (`COD`, `N`, `P`,
`S`, `charge`, ...): `{COD: 1.0}` for an organic measured as COD, `{COD: -1.0}`
for dissolved oxygen (an electron acceptor), `{COD: -2.86, N: 1.0}` for
nitrate-N. `model.check_conservation()` then multiplies each reaction's
stoichiometry by these contents and reports every reaction that does not
balance; it is a check you run, and loading never fails because of it. If the
model reduces nitrate but has no N₂ species, the check counts the N₂ that
leaves as a product: 1 g N per g N, and the nitrate's COD plus 40/14 g COD/g N
(so −24/14 when nitrate is −64/14, counted from ammonia as the ASM models do).
The same
table gives the COD, TN and TP of a measured channel and the contents a plant's
mass balance adds up.

A content is in grams of the quantity per unit of the species' own measure, read
in the unit the species declares. A species declared in an amount of substance
states its content in grams per mole: ammonium in `kmolN/m3` is `{N: 14.007}`
(grams of N per mole), and iron phosphate in `mol/m3` is `{P: 31.0}`. Written
`{N: 1.0}`, the ammonium would count as 1 g N per mole, 14 times too little.

A content may also be an expression of parameters and numbers, in the language
of a stoichiometric coefficient, so a calibrated fraction moves the table with
it:

```yaml
parameters:
  i_XB: {value: 0.086, units: g_N/g_COD}
  iCOD_NO3: {value: -4.571, units: g_COD/g_N}

species:
  - {name: XB_H, units: g_COD/m3, composition: {COD: 1.0, N: i_XB}}
  - {name: SNH,  units: g_N/m3,   composition: {N: 1.0}}
  - {name: SNO,  units: g_N/m3,   composition: {COD: iCOD_NO3, N: 1.0}, excluded_from_lab_cod: true, nitrogen_form: oxidized}
  - {name: SALK, units: mol/m3,   composition: {}}
```

`excluded_from_lab_cod: true` leaves a species' COD out of the lab-COD
convention, the COD a COD test measures, which a measured `COD` channel and a
plant's mass balance report. It marks oxidized nitrogen (nitrate, nitrite, N₂O,
N₂), whose COD only closes the electron balance of the stoichiometry: a COD test
does not oxidize it. The conservation check keeps it. A model declares
`composition:` on every species or on none; `{}` declares a species that carries
none of the quantities, so a species left out by mistake is refused at load
rather than counted as inert.

`nitrogen_form` tells a nitrogen measurement which nitrogen a species is:
`oxidized` (nitrate, nitrite) counts in `NOx` and `TN` but not `TKN`; `gas`
(dissolved N₂, N₂O, NO) counts in none of `TKN`, `NOx` and `TN`, as a TN test
does not see it; `kjeldahl`, like a species that declares none, is Kjeldahl
nitrogen and counts in `TKN` and `TN`. It is read from the declaration, never
from the species' name. A species that carries nitrogen and a negative COD (the
sign of an electron acceptor) but declares no form gets a warning when the
model loads, since it is most likely oxidized nitrogen that `TKN` would
otherwise count; declare `kjeldahl` for one that is not, such as hydroxylamine.

With the contents declared, a coefficient that a balance determines need not be
worked out by hand. Write it as `auto` (or `?`), and name the quantities to
balance in `conserved_for:`, on the reaction or once for the whole model:

```yaml
conserved_for: [COD]

species:
  - {name: SS,   units: g_COD/m3, composition: {COD: 1.0}}
  - {name: XB_H, units: g_COD/m3, composition: {COD: 1.0}}
  - {name: SO,   units: g_O2/m3,  composition: {COD: -1.0}}

parameters:
  Y_H: {value: 0.67, units: g_COD/g_COD, transform: logit}
  muH: {value: 6.0, units: 1/d, transform: positive_log}

reactions:
  - name: aerobic_growth
    rate: "muH * [XB_H]"
    stoichiometry: {SS: "-1 / Y_H", XB_H: 1, SO: auto}
```

aquakin solves the oxygen coefficient from the COD balance when the model is
compiled, here `-(1 - Y_H) / Y_H`. Because it follows `Y_H`, the reaction stays
balanced for every value calibration tries. There must be one conserved
quantity per `auto` coefficient when any other coefficient is an expression,
and every species in the reaction needs the relevant `composition:` entries,
written as numbers: a content written as an expression cannot be balanced on,
so write that reaction's coefficient instead of `auto`. The shipped WATS sewer
model declares `composition:` on every species.

### Acknowledging a known imbalance

A reaction that knowingly does not balance a quantity, by a convention the
model follows, says so with a written reason per quantity:

```yaml
  - name: gas_outflow_h2
    rate: "q_gas_norm * [S_gas_h2]"
    stoichiometry: {S_gas_h2: -1.0}
    conservation_acknowledged:
      COD: "The biogas leaves the digester through the headspace outlet, an open boundary."
```

`check_conservation()` and `check_nitrogen()` then leave that reaction and
quantity out of their result; `include_acknowledged=True` still shows them,
and `model.conservation_acknowledged` lists the reasons. Acknowledge only an
imbalance a convention explains (an open boundary, concentrations on different
volumes): one nobody can explain is a mistake in the stoichiometry. An
acknowledgement that covers no finding, because the reaction balances the
quantity or the composition has no quantity of that name, is reported with a
`ConservationAcknowledgementWarning`, so it does not outlive the imbalance it
was written for. A model that `extends:` another inherits its
acknowledgements, and drops one by giving it an empty reason (`COD: ""`).

## Declaring the microbial populations

A model with biomass declares its populations: which species is each one's
biomass, which stores it keeps, what it grows on, and which oxidized nitrogen
species it may produce. The rates do not read the block, but checks and tools
do, so they need not guess from species names (without it, `Plant.steady_state`
cannot warn that an organism was lost):

```yaml
populations:
  - {name: H, biomass: XH, stores: [XSTO], substrates: [SS, XS, XSTO]}
  - {name: AOB, biomass: XAOB, substrates: [SNH4], may_produce: [SNO2]}
```

`substrates` needs at least one entry; `stores` and `may_produce` default to
empty, and `description` is free text. Each biomass belongs to one population,
and a population cannot list its own biomass as a store or substrate. Every
shipped model with biomass declares the block. Its tests check that only a
population with `may_produce` oxidizes nitrogen, and only to those species, and
that a biomass grows only while one of its substrates is consumed. The compiled
model lists the block:

```python
asm3 = aquakin.load_model("asm3")
print([p.name for p in asm3.populations])   # ['H', 'A']
```

% invisible-code-block: python
% assert [p.name for p in asm3.populations] == ["H", "A"]
% assert asm3.populations[1].may_produce == ("SNOX",)

A population whose storage rates hold a store below a maximum ratio to its
biomass, as a max-ratio limiter `(fmax - f) / (Kf + fmax - f)` does, declares
that maximum, as a model-level parameter's name or a positive number:

```yaml
  - {name: PAO, biomass: XPAO, stores: [XPP, XPHA, XGLY], substrates: [XPHA, SA],
     store_limits: {XPP: fPP_max, XGLY: fGLY_max}}
```

Past the maximum such a limiter runs its process backwards, and further on it
has a pole, so a state there is outside the range the rates are written for.
The plant's `steady_state` and `run_to_steady_state` and a reactor's
`steady_state` warn with a `StoreLimitWarning` when the state they return has
a store more than 0.1 % past its maximum, read at the run's parameters. A store
that fills stops at its maximum, so a state on it does not warn, and neither
does a population below a thousandth of the largest biomass in the same place,
which has washed out. A dynamic solve's end state is not checked, nor are the
biofilm layers of a plant's IFAS unit (its bulk liquid is), nor a unit whose
state does not start with the model's concentrations (the layered settler).
The rates never read the limits. asm2d, asm2d_tud and asm3_biop declare
theirs:

```python
pao = aquakin.load_model("asm2d_tud").populations[1]
print(pao.store_limits)   # (('XPP', 'fPP_max'), ('XGLY', 'fGLY_max'))
```

% invisible-code-block: python
% assert pao.store_limits == (("XPP", "fPP_max"), ("XGLY", "fGLY_max"))

A digester needs its methane producers, and the same steady solvers say when
they are not growing: a `MethanogensNotGrowingWarning`. Nothing is declared for
it. Methane is the species whose composition carries COD and carbon in
methane's ratio (12 g C per 64 g COD), a methane producer is a population whose
growth forms it, and only a digester is checked: a unit with a gas headspace, or
a model with methane in a gas phase of its own, as adm1 has. A population counts
as not growing when its biomass is below a thousandth of the largest in the same
place, or when the processes forming it run at less than 1/30 of those destroying
it. A healthy digester's producers form at three to seven times their decay, and
a starved later stage's at about a tenth, because decayed biomass returns as
their substrate. In a model whose decay makes only inerts, a starved last stage
can fall below 1/30 and warn. The activated sludge models form no methane, so a
washed-out nitrifier never trips it. The message names the unit, the pH and each
producer. It means the digester has failed, as one whose acids have outrun their
consumers does: check the feed first, its nitrogen in particular, then the
starting state, since a solve started without methane producers and fed none
can only find a state without them. One healthy case warns too: a feed without
sugars, amino acids or fatty acids, such as acetate alone, gives the hydrogen
users little to live on, so they are alive but below a thousandth. If only they
are named, and the gas and the pH are as they should be, the digester is healthy. The measurements behind the threshold are on
issue #1851.

Under `extends:`, populations merge by `name` like reactions, and
`remove: {populations: [...]}` drops one.

## Building on a shipped model

To change a model aquakin ships, such as one rate constant or one rate law,
inherit it with `extends:` instead of copying it; see
[Inheriting a model](model_format.md#inheriting-a-model-extends). The
[Model catalogue](model_catalog.md) lists what is available.

### Aerating a batch

A reactor has no aeration setting, so oxygen transfer is a reaction added to the
model, here to ASM1 with a `kLa` and a saturation concentration as parameters (a
plant's tanks take [`Aeration`](plant_control.md) instead):

```yaml
# asm1_aerated.yaml
model:
  name: asm1_aerated
  extends: asm1
parameters:
  kLa: {value: 240.0, units: "1/d"}
  SO_sat: {value: 8.0, units: "g_O2/m3"}
reactions:
  - name: aeration
    rate: "kLa * (SO_sat - [SO])"
    stoichiometry: {SO: 1}
    conservation_acknowledged: {COD: "oxygen enters from the air"}
```

```python
aerated = aquakin.load_model_from_file("asm1_aerated.yaml")
batch = aquakin.BatchReactor(aerated, aerated.default_conditions())
C0_air = aerated.concentrations({"SS": 60.0, "SNH": 25.0, "XB_H": 500.0, "XB_A": 80.0, "SO": 2.0})
air_sol = batch.solve(C0_air, t_span=(0.0, 0.05))
print(f"oxygen after 0.05 d: {air_sol.final_named(['SO'])['SO']:.1f} g O2/m³")
# oxygen after 0.05 d: 2.1 g O2/m³
```

% invisible-code-block: python
%     assert f"{air_sol.final_named(['SO'])['SO']:.1f}" == "2.1"

To hold the oxygen at a value instead, write that value for `SO_sat` and a large
`kLa` (1e5 /d).

## Contributing a model to aquakin

A model that others would use can be added to the shipped set:

1. Put the YAML file in `aquakin/models/`. It then loads by name with
   `aquakin.load_model("<name>")`.
2. Cite the literature in `references:` and on each reaction's `reference:`.
3. Make sure `model.check_units()` returns no findings, and declare its
   `populations:` if it has biomass.
4. Add tests of its structure (species, key stoichiometry) and, where published
   data exist, a validation test against that data.
5. Describe it in the [Model catalogue](model_catalog.md) and the README.
