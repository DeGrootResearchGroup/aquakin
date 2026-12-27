# A unified plant-wide model: design proposal (2026-11-23)

Status: **in progress.** The core, bio-P and nitrite levels are built
(`examples/plantwide/models/`, tested in `tests/integration/test_plantwide_*.py`
and `tests/validation/test_plantwide_*.py`); the chemistry level is a proposal.
The owner's decisions so far are under *Decisions made*, and a later decision
replaces an earlier one where it says so; the questions under *Open decisions*
are the owner's.

## Purpose

aquakin currently simulates a plant with a separate literature model per unit
(ASM1 / ASM2d / ASM3 variants in the water line, ADM1 in the digester) and
converts the state at each boundary with an interface (`plant/interfaces.py`,
after Nopens et al., 2009). The interfaces work, but each one makes modelling
choices (how COD is partitioned, how nitrogen is drawn from a priority list of
pools, the pH the charge balance is evaluated at) that are not part of either
model. Everything that crosses a boundary passes through those choices.

Many plant-wide simulators instead use **one model in every unit**: a single
state set and process matrix, with the unit supplying only its conditions
(aeration, volume, temperature, solids separation). Biomass, nutrients and
minerals then carry through the whole plant without conversion, and COD, N, P
and charge balance across it by construction. That matters most for questions
that cross unit boundaries: phosphorus release and recovery in the sludge line,
struvite and calcite scaling, reject-water treatment, chemical P removal with
iron that ends up in the digester, and plant-wide pH and alkalinity.

This note proposes adding such a model **alongside** the existing ones. The
literature models and their interfaces stay: they carry the published
benchmarks (BSM1, BSM2) and remain the reference the unified model is checked
against.

## Principles

1. **Built from the primary literature.** Every process, rate expression,
   stoichiometric coefficient and default value is taken from a cited paper, or
   derived here and documented as our own choice. Each model file carries its
   sources in `references:`; each parameter whose default is our own choice says
   so in its `description` and gets a wide prior. The general scope of
   plant-wide simulators (which process groups such a model usually covers)
   informs which blocks to include; it is not a source of structure, names or
   values.
2. **One state basis.** Every species is in g/m³ on a single basis (COD for
   organics and biomass, N / P / inorganic C as the element, minerals as mass),
   including in the digester. No unit converts the state.
3. **Continuity by construction.** Every species declares `composition:` (COD,
   N, P, and charge from the chemistry level), and coefficients a balance
   determines are written as `auto`, so `check_conservation()` passes on every
   reaction and a change to a nutrient content reaches every balance.
4. **Each level is a complete, runnable model** that can be tested on its own
   against its source papers before the next level is added.
5. **Start small.** Processes whose effect is secondary (methanol utilizers,
   colloidal fractions, algae, dewatering water content, temperature as a
   state) are out of the first version, and are added later as further levels
   if a use case needs them.
6. **No unit-type switches.** Which organism groups are active in a unit
   follows from its conditions (oxygen, nitrate, temperature) alone; no process
   or parameter depends on whether the unit is a digester. BNRM1 (Seco et al.,
   2004) is the published precedent. The UCT plant-wide model (Ikumi, 2011)
   instead runs only the activated-sludge processes in activated-sludge units
   and only the digestion processes in the digester.

## Decisions made (owner, 2026-11-23)

1. **Keep propionate** (`SPRO`, propionate oxidizers `XPRO`): propionate and
   acetate degraders set digester stability (Siegrist et al., 2002), and all
   three digestion sources keep it.
2. **Methanogen and propionate-oxidizer kinetics from ADM1** (BSM2 values at
   35 C, converted from kg to g), with the temperature dependence of Siegrist
   et al. (2002), so the BSM2 digester comparison stays clean.
3. **A separate group of fermenting organisms** (acidogens, `XFE`), not the
   heterotrophs with a reduced anaerobic decay. (Replaced by decision 16.)
4. **The BNRM1 structure for fermentation and hydrolysis** (Seco et al., 2004;
   Barat et al., 2013): acidogens do all the fermentation, in every unit, and
   ASM2d's heterotrophic fermentation is removed; heterotrophs hydrolyze under
   every condition (ASM2d), and without oxygen and nitrate the acidogens
   hydrolyze as well (Contois, Sötemann et al., 2005). Two findings led here.
   Hydrolysis catalyzed by heterotrophs and acidogens together, with ASM2d's
   half-saturation, ran about ten times too fast in a seeded batch digester.
   And keeping ASM2d's heterotrophic fermentation (half-saturation 4 g/m³)
   beside acidogens (500 g/m³) starved the acidogens out of a continuous
   digester (20 d, 35 C), taking the hydrogen and propionate pathways with
   them. With the BNRM1 structure every anaerobic group persists and 83% of the
   biodegradable COD fed leaves as methane. (Replaced by decision 16; the
   figure is the 2026-11-23 model's, not the current one's.)
5. **Branching:** model work continues on the session branch after the design
   note's PR merged.

## Decisions made (owner, 2026-11-25), from the BSM2 digester comparison

6. **Heterotroph anaerobic hydrolysis factor `etafe` = 0.15** (was ASM2d's 0.4),
   from the comparison below; within the full-scale fits (Insel et al., 2022;
   Ozyildiz et al., 2023). (Replaced by decision 22: `etafe` is 0.4 again,
   beside a first-order hydrolysis.)
7. **Acidogen kinetics deferred to `plantwide_bio_p`:** the digester cannot
   tell the candidates apart, so ADM1's sugar degraders stay until an
   anaerobic-zone VFA comparison against `asm2d` on an A2O flowsheet.
   (Replaced by decision 16: there are no acidogens.)

## Decisions made (owner, 2026-11-26)

8. **Bio-P populations: metabolic PAOs and separate GAOs.** The PAO is the
   TU Delft metabolic form (Meijer et al., 2001; as in the shipped
   `asm2d_tud`), with polyphosphate, PHA and glycogen; the GAO is that of
   López-Vázquez et al. (2009), which extends the same metabolic model, so
   the two share one framework. Each population keeps its own PHA and
   glycogen. Their competition for acetate and propionate uses the core's
   separate `SA` and `SPRO`, so the A2O comparison that settles the acidogen
   kinetics (decision 7) also tests the PAO / GAO balance. Considered and
   left for later: fermentative PAOs (sugar and amino-acid uptake; recent
   metabolic models, parameters not yet settled), a metabolic shift of PAOs
   to glycogen-based metabolism when polyphosphate runs out, and a separate
   denitrifying-PAO group.

### The BSM2 digester comparison (2026-11-25)

This is the model of decisions 4 and 6, with acidogens; the current model's
digester is under *Digester states against ADM1*.

The BSM2 open-loop steady state's digester feed (aquakin's BSM2, the ASM1
`sludge_mix` output, 178.37 m3/d; through BSM2's interface it reproduces the
published ADM1 input to 0.2%) fed to the core in a `HeadspaceDigesterUnit` with
BSM2's dimensions (3400 m3 liquid, 300 m3 gas, 35 C, pH 7.26), solved 900 d to
steady state. ADM1 is the published BSM2 digester steady state. The feed maps
ASM1 to core species directly (XI + XP to XI, alkalinity to SIC), with total N
kept equal by putting the organic-N difference in ammonium.

| | ADM1 (BSM2) | etafe 0.4 | 0.3 | **0.15** | 0.1 |
|---|---|---|---|---|---|
| Methane (kg CH4/d) | 1065.3 | 1104.3 | 1088.9 | **1063.6** | 1054.6 |
| Particulate COD destroyed | 54.2% | 55.8% | 55.0% | **53.8%** | 53.3% |

- Acidogen half-saturation `K_S_su` 500 against 50 g/m3: methane +0.04%,
  destruction unchanged; only the residual SF moves (12.4 to 1.2 g/m3).
- The totals agree by different routes: the core treats 90% of decaying
  biomass as biodegradable (`fXI` 0.1) where BSM2's interface treats 68%
  (`frxs_adm`), so it makes 2.4 kg/m3 less inert COD (XI out 14.9 against
  ADM1's 17.2), and leaves 2.1 kg/m3 of XS unhydrolyzed (ADM1: 0.26 of
  composites and their fractions). At 0.15 the acidogens do about 75% of the
  hydrolysis.
- Propionate 17.6 g/m3 in both; acetate 130 against ADM1's 89; methane partial
  pressure 0.670 against 0.662 bar.
- Ammonium released (effluent minus feed) 1198 g N/m3 against ADM1's 1295
  (-7.5%). Effluent ammonium itself is not comparable: the core's inerts carry
  0.02 g N/g COD (ASM2d; 0.04 since decision 33) against BSM2's 0.06, so the
  difference enters the feed as ammonium.
- Pinned by `tests/validation/test_plantwide_core_digester.py`.

9. **Two GAO groups**, as López-Vázquez et al. (2009): *Competibacter*
   (acetate; propionate uptake negligible) and *Alphaproteobacteria*-GAO
   (propionate preferred, acetate at half the rate). The core's separate `SA`
   and `SPRO` are what tell them apart, and the paper's Fig. 4 benchmark needs
   both.
10. **PHA pools by origin, constant stoichiometry.** The source's yields depend
    on each population's stored-PHA composition (aerobic: through the
    acetyl- and propionyl-CoA fractions λ, β) and on pH (anaerobic), but the
    engine evaluates stoichiometry once per solve. Each population therefore
    keeps two PHA pools, PHA made from acetate and PHA made from propionate,
    each with its Table 1 composition, so its aerobic yields are constants.
    pH effects linear in the transport-energy term α(pH) (P release, glycogen
    use) are exact, carried in the rates; the nonlinear GAO acetate-PHA yield
    is fixed at a reference pH. The error of both against a faithful
    implementation of the source is measured before the level is committed.
    *Measured (2026-11-26)* with a reference implementation of the source
    (numpy/scipy, now `examples/plantwide/lopez_vazquez_2009`; the corrections below applied; PHA by type, yields
    from the current composition) on the source's own 36-condition grid
    (10/20/30 C, pH 6.0/7.0/7.5, four acetate:propionate ratios; reconstructed
    SBR: 6 h cycle, 2 h anaerobic, 3.5 h aerobic, 50% exchange, SRT 8 d, 5
    C-mmol/L VFA, 0.40 P-mmol/L, 50 d):
    - the reference reproduces the source's Fig. 6 outcome in 33 of 36
      conditions; the three others are at 30 C, a 7-12 point PAO excess at the
      60% dominance threshold, plausibly the unreported SBR operation; at 20 C
      the shares agree with Fig. 4 within a few points;
    - pools by origin with every pH-dependent amount in the rates (P release,
      glycogen use and PHA made per acid, as a rate times the coefficient,
      stoichiometry +1) and only the pool compositions fixed at pH 7: worst
      population-share deviation from the reference 3.1 points, outcome
      matching the reference in 35/36 and the paper in 34/36;
    - fixing the GAO acetate PHA yield at pH 7 instead costs up to 22 points
      at pH 6 and 7.5, so pH-dependent amounts go in the rates, not in fixed
      stoichiometry.
    *The generated model (`plantwide_bio_p`, 2026-11-29, after decisions
    21-26 and the maintenance correction)* on the same grid, through its own
    `dCdt`: worst deviation from the reference 12.3 points, every condition
    within 5 points except propionate at pH 7.5 (12 at 30 C, 6 at 20 C),
    outcome matching the reference in 35/36 and the paper in 33/36 (it was
    13.8, 34/36 and 32/36 on 2026-11-26). The pH 7.5 propionate gap is the COD-balanced PAO propionate
    stoichiometry above pH 7 (the source's PHA and glycogen lines there do not
    balance electrons, 0.56 e-/C-mol per pH unit; the model keeps the glycogen
    line and balances COD). Its PAO equals `asm2d_tud` to 1% in growth
    yields, except the anaerobic P release per acetate (see decision 13).
11. **Anoxic processes and decay come from elsewhere**: the source has neither.
    PAO anoxic processes from the TU Delft model (`asm2d_tud`); the GAOs get
    the same anoxic reduction factor, an assumption stated as such (replaced
    by decision 23: GAOs do not denitrify); PAOs and
    GAOs decay by the core's death-regeneration, releasing their storage
    pools (replaced by decision 12).

12. **PAO and GAO endogenous loss: the source's maintenance, plus decay only
    without oxygen and nitrate.** López-Vázquez et al. (2009) and the TU Delft
    model use maintenance alone, and the source's yields were calibrated with
    it; the core decays every group everywhere. Decay switched off under O2
    and NO3 lets bio-P sludge die and digest in the digester, without counting
    aerobic endogenous loss twice. Rate revised (owner, 2026-11-26) from
    ASM2d's b_PAO 0.2 1/d to 0.02 1/d, the core's anaerobic-group rate: at 0.2
    it also ran in the SBR's anaerobic phase, where the source has no decay,
    and moved the PAO-GAO outcome by up to 48 points at 30 C (to within about
    1 point with no decay, about 3 at 0.02). On death the pools are released: polyphosphate to
    phosphate and PHA to acetate (ASM2d's lysis), glycogen to `XS`. (This
    replaces decision 11's "decay by the core's death-regeneration".)

13. **PAO P release per acetate: the source's value** (owner, 2026-11-26),
    `1/4 + 0.16 pH - 0.7985` P-mol/C-mol (0.57 at pH 7, 0.55 g P/g COD), so
    the PAO-GAO competition stays as the source calibrated it; the intercept
    is a parameter with bounds and a prior that reach the full-scale TU Delft
    value (0.36, as in `asm2d_tud`), to be calibrated per plant.
14. **Storage switches on fractions of the biomass** (owner, 2026-11-26): the
    depletion switches on glycogen, poly-P and PHA act on the stored fractions
    (`K_fGLY`, `K_fPP`, `K_fPHA_store`, each the source's 0.01 C-mmol/L at its
    30 C-mmol/L starting biomass), as ASM2d writes `XPP/XPAO`, not on absolute
    concentrations as the source does. A population's rates then scale with
    its size, so the PAO / GAO outcome in a plant does not depend on its
    history (see *Why GAOs win on the A2O*). The SBR validation is unchanged
    within its tolerance.
15. **The A2O comparison's base influent VFA is 75% acetate, 25% propionate**
    (owner, 2026-11-26), typical of sewage and clear of the PAO / GAO
    boundary; all-acetate (ASM2d's default influent) is a sensitivity case.
16. **The heterotrophs ferment** (owner, 2026-11-26; replaces decisions 3, 4
    and 7): fermentation is heterotroph growth on `SF` without oxygen or
    nitrate, in every unit (Barker and Dold 1997; Hauduc et al. 2013), with
    the acetate / propionate / hydrogen split kept, uptake 3 1/d at 20 C
    (theta 1.04), half-saturation 5 g/m3, yield 0.1 (provisional; replaced
    by Barker & Dold's values, decision 24); the acidogens `XFE` and their Contois
    hydrolysis are removed, so hydrolysis is the heterotrophs' alone; and
    heterotroph decay without oxygen or nitrate is 0.25 of the aerobic rate
    (provisional likewise), which lets them persist in a digester on fermentation
    growth. Decision 4's reason (heterotroph fermentation starving the
    acidogens out of the digester) does not apply without acidogens. `etafe`
    is refitted to the BSM2 digester (replaced by decision 22): 0.144 (methane +0.1%, particulate COD
    destroyed 53.9% against ADM1's 54.2%). The digester's hydrolysis is then
    saturated in `XS/XH` (2545 against 2038 g/m3, with `KX` 0.1), a capacity
    proportional to `etafe`, so methane is steep in it: 0.12 gives -15.5%,
    0.135 -4.7%, 0.155 +3.9%, 0.2 +8.0%.

17. **`plantwide_nitrite`'s nitrifier and anammox kinetics come from papers**
    (owner, 2026-11-27, revised the same day after the NOB literature):
    AOB and NOB grow on total ammonium and total nitrite; AOB are inhibited by
    free nitrous acid only (0.2 g N/m3, Hellinga et al. 1998, who found no
    ammonia inhibition of AOB), NOB by free ammonia and free nitrous acid
    (Hiatt & Grady 2008's constants; Anthonisen et al. 1976's equilibria); oxygen half-saturations are apparent
    floc values, AOB 0.65 and NOB 0.23 (Daebel et al. 2007), since a model
    without diffusion takes apparent values (Picioreanu et al. 2016); growth
    AOB growth and decay are the WERF pair, 0.9 and 0.17 1/d (Jones et al.
    2005), decay theta 1.029 (Friedrich et al. 2017), ammonium half-saturation
    0.6 (Mannucci et al. 2020); NOB decay 0.089 1/d, theta 1.036 (Friedrich et
    al.). Growth thetas (AOB 1.104, NOB 1.075) are fitted so that net growth
    follows Kaelin et al.'s (2009) measured exp(0.120 / 0.078 (T - 20)) with
    decay on its own theta; AOB outgrow NOB above about 19 C (Hellinga et al.
    1998, 1999). Heterotroph nitrite half-saturation 0.05 (Latimer et al.
    2009). Anammox: Hao et
    al. (2002) with Arrhenius at 70 kJ/mol (Strous et al. 1999) and Strous et
    al.'s (1998) stoichiometry. No NOB mixotrophy.
18. **Heterotrophs denitrify in two steps at ASMN's step capacities** (owner,
    2026-11-27): NO3 to NO2 and NO2 to N2 run side by side, neither inhibiting
    the other, each on its own acceptor. ASMN's anoxic growth factors are 0.28
    (NO3 to NO2) and 0.16, 0.35, 0.35 (NO2 to NO to N2O to N2, one electron
    each); NO2 to N2 is lumped at the slowest step's capacity, 3 x 0.16 =
    0.48. Each inherited process keeps its own anoxic factor (ASM2d's 0.8 for
    the heterotrophs) and takes 0.28 / 0.8 and 0.48 / 0.8 of it. The
    four-step form is recorded in *The nitrite level* for the N2O level.
19. **PAOs and both GAO groups denitrify in two steps too** (owner,
    2026-11-27), with the same fractions of their own anoxic factors. (For the
    GAOs replaced by decision 23: they have no anoxic processes.)
20. **The level is generated** (owner, 2026-11-27):
    `_make_plantwide_nitrite.py` merges the core and the bio-P level and
    writes `plantwide_nitrite.yaml`; the closure declaration stays deferred.
21. **Storage is capped by PHA oxidation** (owner, 2026-11-29). López-Vázquez
    et al. (2009) take stored glycogen and poly-P out of the biomass PHA
    oxidation would make (Appendix 1: the storage rows carry biomass and an
    acceptor credit, no PHA), with rates not tied to PHA oxidation and
    growing as 1/f_GLY and 1/f_PP (Appendix 6). At low stores the published
    model therefore diverts more biomass than PHA oxidation makes, and a
    population releases oxygen or nitrate, or (at the nitrite level) turns N2
    into nitrite: at f_PHA 0.003 with no glycogen, a GAO population released
    up to 14 600 g O2/m3/d per 1000 g COD/m3. An independent review found it
    (2026-11-28); the conservation check cannot, since the acceptor and N2
    are `auto` closures, and the reference implementation shares it. Storage
    draws its electrons from PHA (Zeng et al. 2003a, Eq. 24-25), so in each
    population and zone the biomass storage diverts is capped at the biomass
    PHA oxidation makes (`store_cap_*`, 1 wherever the source is physical);
    the storage credit per unit of biomass is below growth's acceptor use, so
    the population's net acceptor use stays positive.
    `test_a_storing_population_never_makes_an_electron_acceptor` checks it
    over a grid of stores in both levels. The reference implementation keeps
    the source's form.
22. **Hydrolysis without oxygen or nitrate has two terms** (owner,
    2026-11-29; replaces the fitted `etafe` of decision 16). With hydrolysis
    by `XH` alone, a digester digested only because its feed carried
    heterotrophs: moving 9158 of the BSM2 feed's 10158 g/m3 of `XH` into
    `XS`, same COD, cut methane from 1067 to 113 kg/d. Now the heterotrophs
    hydrolyze at ASM2d's `etafe` 0.4 (dominant in activated sludge) and `XS`
    also hydrolyses first-order, `kH_AN` 0.25 1/d at 35 C, theta exp(0.024)
    (Siegrist et al. 2002, Table 3; dominant in a digester). First-order
    alone starved the A2O's anaerobic zone (PAOs washed out, effluent PO4
    9.17 g P/m3), since in activated sludge the literature hydrolysis is the
    heterotrophs', about ten times faster. No value is fitted. BSM2 feed:
    methane 1167 against ADM1's 1065 kg/d (+9.5%); low-`XH` feed 1212.
23. **GAOs do not denitrify** (owner, 2026-11-29): no source in hand supports
    GAO denitrification to N2 (Competibacter are reported to reduce nitrate
    mainly to nitrite, Defluviicoccus-type GAOs often not at all), and the
    GAOs' anoxic edge decided the A2O competition. GAOs grow aerobically
    only; anoxic GAOs are a sensitivity case.
24. **Fermentation kinetics are Barker & Dold's (1997)** (owner,
    2026-11-29): Tables 5-6, uptake 4.0 1/d (theta 1.029), half-saturation
    2.0 g COD/m3, yield 0.100, replacing the provisional 3.0 / 1.04 / 5.
25. **AOB ammonium half-saturation stays 0.6** (owner, 2026-11-29): Mannucci
    et al.'s (2020) batch value (set A). Their recommended 0.4 (set B) was
    fitted together with set B's growth and decay (0.72, 0.25), which this
    level does not use.
26. **The SHARON reactor is an example, not a test** (owner, 2026-11-29): see
    *SHARON* under *The nitrite level*; a SHARON test belongs at the
    chemistry level, which computes pH from the alkalinity.
27. **The bio-P level's nitrifiers are limited by phosphate** (owner,
    2026-12-24), with their own constant `KP_AUT` 0.01 g P/m3 (ASM2d, Henze et
    al. 2000, STR 9, Table 4.3; Rieger et al. 2001, Tables 7-8). The core has
    no phosphate, and the level had added only the phosphate the growth takes
    up, so nitrifiers grew without any and drove it below zero (a batch from
    0.02 reached -0.41 g P/m3). On the A2O the last tank's ammonium goes from
    0.182 to 0.202 g N/m3 and its phosphate from 0.108 to 0.107 g P/m3. The
    nitrite level removes `KP_AUT` with the one-step nitrifiers; its AOB, NOB
    and anammox have `KP_AOB`, `KP_NOB` and `KP_AMX`.
28. **PAO and GAO growth is limited by ammonium** (owner, 2026-12-24), in both
    levels: Monod with 0.05 g N/m3 on aerobic and anoxic PHA consumption, as
    Meijer (2004, Table 6b row 18; Table 7b rows 13 and 17) and ASM2d (STR 9,
    Table 4.3) have it for the PAOs (`KNH4_PAO`). Storage and maintenance have
    no such limit; the storage cap (decision 21) follows the limited growth.
    The GAOs' equal value (`KNH4_GAO`) is our own choice. Before, growth went
    on without ammonium and drew it below zero. On the A2O the last tank's
    phosphate goes from 0.108 to 0.117 g P/m3 (bio-P level) and from 0.127 to
    0.142 (nitrite level), ammonium and nitrate by less than 0.01 g N/m3;
    BSM1 holds no PAOs or GAOs and does not move.
29. **PAO anoxic maintenance keeps its full rate at the nitrite level**
    (owner, 2026-12-24; an exception to decision 19). It is a demand, not a
    denitrification capacity: the bio-P level does not reduce it, nor does
    Meijer (2004, Table 7b row 16). The two-step split had put it at 0.35 of
    the bio-P level's rate on nitrate alone. Its two steps now share the full
    rate in proportion to nitrate and nitrite. On the A2O, measured before
    decision 28, the last tank's phosphate goes from 0.127 to 0.224 g P/m3 and
    the PAOs from 1009 to 994 g COD/m3; BSM1 does not move.
30. **Each group has its own oxygen and nitrate constants** (owner,
    2026-12-24): hydrolysis (`KO2_HYD`, `KNO3_HYD`), heterotrophs (`_H`), PAOs
    (`_PAO`) and both GAO groups (`_GAO`), as ASM2d (STR 9, Table 4.3) lists
    them for the first three, all at the former shared values (0.2 g O2/m3,
    0.5 g N/m3), so every rate is bit-identical. The nitrite level splits the
    nitrite constant the same way (`KNO2_H`, `KNO2_PAO`), and the propionate
    oxidizers and the two methanogen groups get phosphate constants of their
    own (`KP_PRO`, `KP_AC`, `KP_H2M`). The nitrifiers' decay keeps the
    heterotrophs' switches, as Rieger et al. (2001, Table 7, rows 11-12) write
    it. López-Vázquez et al. (2009, Appendix 7) give 0.01 mmol O2/L (0.32
    g/m3) for the PAOs and GAOs; the default stays 0.2.
31. **Nitrifiers decay at 0.15 of the aerobic rate without oxygen or nitrate,
    and at 0.5 with nitrate** (owner, 2026-12-24), in every level. The first is
    their own factor `eta_b_AN_AUT`
    (Siegrist et al. 1999, Table 1: 0.025 +- 0.02 against 0.21 1/d at 20 C and
    0.035 +- 0.03 against 0.22 at 15-20 C, so 0.12 to 0.16, each uncertain by
    about its own size). It replaces the full rate in the core and bio-P
    levels and `eta_b_AN` 0.25 for AOB and NOB. The second, `eta_b_NOX_AUT`
    (same table: 0.10 +- 0.05 against 0.21 at 20 C, against 0.19 at 12 C), was
    the nitrite level's and now is every level's.
    Anammox, not measured, keeps 0.25 by its own `eta_b_AN_AMX`, our choice.
    Heterotrophs keep `eta_b_AN` 0.25, also our choice. Effect of the first alone:
    digester methane 1167 to 1162 kg/d, BSM1 ammonium 1.54 to 1.42 (core)
    and 2.41 to 2.39 g N/m3 (nitrite level), A2O 0.20 to 0.12 (bio-P level).
    The second then takes BSM1's core ammonium to 0.71 and nitrate from 12.34
    to 13.04 g N/m3, and the A2O's ammonium to 0.11 (bio-P level).
32. **Competibacter's propionate uptake stays at its 20 C value above 20 C**
    (owner, 2026-12-24), as López-Vázquez et al. (2009, Appendix 5, row 9)
    have it; the generator had given it the acetate uptake's step (+9%, on a
    rate of 0.01 C-mol/(C-mol h)).

33. **The inert solids hold 0.04 g N/g COD, not ASM2d's 0.02** (owner,
    2026-12-25), in every level. The reason is measured sludge nitrogen (*Nitrogen in
    the inert solids*), not closeness to BSM2, whose ASM1 has 0.06. The evidence
    gives a range, 0.028 to 0.062, and 0.04 is Koch et al.'s (2000, Table 3) printed
    value. They fitted it together with `XS` at 0.03; `XS` stays at ASM2d's 0.04
    here, which is our choice. `asm2d` is unchanged. Figures in this
    note dated before 2026-12-25 are at 0.02 unless they say otherwise.

### Nitrogen in the inert solids (2026-12-24)

Organic N per particulate COD, g N/g COD, at BSM2's steady state. The measured
ranges were written down before either plant was computed. "Calc" is our own
division of a source's N/VSS by its COD/VSS.

| | Measured | BSM2 as shipped | Core at 0.02 | Core at 0.04 |
|---|---|---|---|---|
| Primary sludge | 0.020 to 0.048 | 0.051 | 0.039 | 0.043 |
| Waste sludge | 0.055 to 0.084 | 0.070 | 0.043 | 0.054 |
| Digested sludge | 0.022 to 0.059 | 0.063 | 0.029 | 0.046 |
| Inert solids (inferred) | 0.028 to 0.062 | 0.06 | 0.02 | 0.04 |

- *Primary:* Izzett et al. (1992) in Sötemann et al. (2005, Table 6), 0.020 to
  0.022; Ikumi (2011, Table 5.4.4a), 0.023 to 0.048 (calc).
- *Waste:* Ikumi (2011), laboratory systems at 10 d, 0.055 to 0.084 (calc);
  Makinia et al. (2005, Table 2), a pilot, 0.068 (calc). Left out: Petersen et al.
  (2002, Table 3), a full-scale plant with industrial wastewater, 0.035 and 0.039,
  each +- about 0.013, which 0.02 would fit.
- *Digested:* Izzett, primary, 0.022 to 0.034 (calc); Ikumi, primary 0.033 to 0.051
  and waste 0.028 to 0.059 (calc). None is of primary and waste sludge mixed, so
  this range is a weak test.
- *Inert solids:* Ikumi, what 60 days of digestion leave: 0.040 from primary, 0.028
  to 0.059 from waste sludge. Koch et al. (2000) fitted 0.04 and Makinia et al.
  (2005, Table 4) 0.062 to the nitrogen of plants' sludge.
- Most of these are laboratory or pilot systems. A full-scale measurement of N and
  COD in mixed digested sludge would settle more than any of them.

### Known limits recorded with these decisions (2026-12-24)

- **Heterotrophs decay at the full rate with nitrate**, as ASM2d has it.
  Siegrist et al. (1999, Fig. 6) measured 0.1 against 0.5 1/d aerobic, a
  factor of 0.2. Applied alone to our 0.4 1/d it raises BSM1's nitrate by 2.7
  (core) to 3.1 g N/m3 (nitrite level), since less decay leaves less substrate
  to denitrify; the paper pairs it with 0.5 1/d aerobic, and its own such
  comparison moved effluent nitrate by 0.1 (Table 3, models B and C). It notes
  (pp. 133, 135) that a reduced anoxic decay has practically no effect on
  denitrification while decay makes particulate substrate. Not adopted.
- **The product fractions** of fermentation (`f_ac_fe`, `f_pro_fe`,
  `f_h2_fe`) and of propionate oxidation (`f_ac_pro`, `f_h2_pro`) are
  independent numbers that sum to 1 at their defaults. Changing one alone
  breaks the COD balance (`f_ac_fe` +5%: 0.026 g COD/g).
- `muAUT`'s theta is 1.1106677, where ASM2d's 20 and 10 C pair gives 1.110691
  (0.02% at 10 C).

## Independent review (2026-11-28) and what came of it

Four independent reviews (core, bio-P, nitrite, tests and claims) read the
levels against the papers. Their confirmed findings and the outcomes:

- **Storage outran PHA oxidation** (bio-P; nitrite level reversed): decision 21.
- **The digester depended on the feed's heterotrophs**: decision 22.
- **GAO denitrification had no source**: decision 23.
- **Provisional fermentation values**: decision 24 (Barker & Dold 1997).
- **SHARON outcome set by aeration**: decision 26.
- **Bio-P values against López-Vázquez et al. (2009) Tables 2 and 4.** The
  supplement (Appendices 1-7) settles these: the generator follows
  Appendix 5, the parameter set the published model ran with, and the main
  text disagrees with it. PAO uptake theta 1.095 (Table 2: 1.054); GAO uptake
  theta 1.211 (Table 2: 1.054); GAO PHA
  degradation, glycogen production and aerobic maintenance thetas 1.109,
  1.071, 1.046 (Table 2: 1.141, 1.090, 1.054); GAO k_PHA at 0.80 of Table
  4's (0.88 and 0.40); Alphaproteobacteria-GAO with one k_PHA 0.50 and
  k_GLY 0.06 for both PHA origins (Table 4 lists acetate values 1.10 and
  0.30). Kept as Appendix 5; the appendices are where the rate forms
  (Appendix 6) and stoichiometry (Appendix 1) are defined.
- **Rate constants inside rate expressions** (bio-P): moved into named
  parameters (`theta_*`, `K_pH_GAO`, `dalpha_PAO_HPr`, `dGLY_PAO_HPr`,
  `m_ATP_AER`), rates unchanged to 1e-10.
- **Anoxic PAO maintenance** used the aerobic delta and the anoxic rate
  reduction, so it ran at 0.6 of aerobic. It now uses the anoxic delta
  (0.928) in Zeng et al.'s m_S and no reduction: 0.106 against 0.073 1/d
  aerobic on acetate-derived PHA, as the TU Delft model's anoxic maintenance
  exceeds its aerobic (asm2d_tud `mNO` 0.09, `mO` 0.06).
- **Validation bounds without a source** were replaced by the properties the
  sources support (the A2O's GAO decline below zero; the digester's COD
  balance and feed-independence; the digester methane share as a bound).

Open from the review: the core's `eta_b_AN` 0.25 has no source (Barker &
Dold's 0.08 is the endogenous-residue fraction, not a decay factor;
Siegrist et al. 1999 is the candidate); temperature coefficients are applied
outside their sources' ranges (ASM2d's in the digester, Siegrist's in cold
activated sludge).

**`eta_b_AN` rechecked (2026-12-24).** No paper held gives 0.25. ASM2d (STR 9,
Table 4.3) and BNRM2 (Barat et al. 2013, supplement) do not reduce decay
without oxygen and nitrate (a factor of 1); Gernaey & Jorgensen (2004, Table 2)
have no decay there (0), and Rieger et al. (2001) neglect it as minimal.
Siegrist et al. (1999, *Water Sci. Technol.* 39(1), 129-137) measured
nitrifiers at 20 C (Table 1): 0.21 aerobic, 0.10 anoxic and 0.025 +- 0.02
1/d anaerobic, so 0.12 of aerobic without oxygen and nitrate and about 0.5
with nitrate. For heterotrophs (Fig. 6) they give 0.5 aerobic and 0.1 anoxic
and measured nothing without nitrate. The nitrifiers have their own factor
since (decision 31); the heterotrophs' stays 0.25, our choice. Effect of the
one factor, when every group shared it:

| `eta_b_AN` | digester methane (kg/d; ADM1 1065) | particulate COD destroyed | nitrite level on BSM1, tank 5 ammonium (g N/m3) |
|---|---|---|---|
| 0 | 786 | 39.8% | 2.31 |
| 0.1 | 1090 | 55.1% | - |
| 0.25 | 1167 | 59.0% | 2.41 |
| 0.5 | 1198 | 60.5% | - |
| 1 | 1163 | 58.8% | 2.75 |

Closed since: PAO and GAO maintenance stopped at exactly zero PHA, where both
pool shares were 0/0. The acetate share is now `1 - share_PR`, as the reference
implementation has it, and the A2O steady state converges with it
(`test_maintenance_does_not_stop_when_pha_runs_out`,
`test_steady_state_converges_and_gaos_cannot_invade_it`).

**Free ammonia (2026-11-29).** The core's ammonia equilibrium was ADM1's
pKa fixed at its 35 C value (8.955), while the nitrite level computed free
ammonia with Anthonisen et al.'s temperature-dependent form. The core now
defines Anthonisen's form once (`T_FA`, `free_ammonia`) and the nitrite level
inherits it. Its pKa is within 0.015 of ADM1's van't Hoff form between 20 and
35 C (8.94 against 8.955 at 35 C), so the digester moves little: acetate
138 to 143 g COD/m3, methane unchanged at 1167 kg/d.

**Digester states against ADM1 (2026-11-29, after decision 22).** The review
found ammonium 1988 against ADM1's 1322 g N/m3 and acetate 47% high. Rerun on
BSM2's digester feed (tank 5 of the 900-day run, g/m3):

| | core | ADM1 |
|---|---|---|
| ammonium (g N) | 2074 | 1323 |
| ammonium in the feed (g N) | 773 | 28 |
| acetate / propionate / butyrate + valerate (g COD) | 143 / 17.6 / - | 89 / 17.6 / 26 |
| total VFA (g COD) | 161 | 133 |
| soluble substrate: SF / sugars + amino acids + LCFA | 0.3 | 125 (LCFA 107) |
| slowly biodegradable: XS / Xc + carbohydrates + proteins + lipids | 112 | 256 |
| inerts | 14853 | 17216 |
| propionate oxidizers / acetoclastic / hydrogenotrophic | 203 / 724 / 334 | 101 / 677 / 285 |
| dissolved CH4 (g COD), inorganic C (g C) | 57, 1102 | 55, 1142 |

The ammonium gap is the feed translation, not digestion: total N is kept
equal, and the core's inerts and biomass carry less N than ASM1's (0.02 and
0.07 g N/g COD against 0.06 and 0.08), so the difference enters as ammonium
(745 of the 751 g N/m3). The acetate gap is mostly lumping: the core has no
butyrate or valerate, so total VFA is 21% high. ADM1 holds 107 g COD/m3 of
LCFA the core has no state for, and its inerts are higher because its
interface puts part of the feed's biomass into them, which the core instead
degrades (particulate COD destroyed 58.9% against 54.2%).

*With 0.04 g N/g COD in the inert solids (decision 33):* the translated feed holds
502 g N/m3 of ammonium and the digester 1768; methane is 1163 kg/d, acetate 119 g
COD/m3 and total VFA 137.

The competition test's 3-point tolerance was justified by the simplified
form's 3.1-point worst case; the generated model's is 12.3 points, all of it
at pH 7.5 (1.8 at most at pH 6.0 and 7.0, where the test's four cases sit).
The test now says so and names the pH 7.5 propionate case as a known gap. The
anoxic PAO yield against `asm2d_tud` and the generated nitrifier thetas are
labelled as regression pins in their tests.

## What the bio-P and acidogen sources give (read 2026-11-26)

- **López-Vázquez et al. (2009)** models three populations, not two:
  *Accumulibacter* (PAO), *Competibacter* (GAO, acetate only: propionate
  uptake 0.01 C-mmol/(C-mmol h)) and *Alphaproteobacteria*-GAO (propionate at
  0.20, acetate at 0.10). Each stores its own PHA, split into PHB, PHV and
  PH2MV by carbon source (Table 1), and glycogen; the PAO also polyphosphate.
  Its aerobic yields follow from δ = 1.85 ATP/NADH (the same for all) and the
  stored PHA composition, as in Murnleitner et al. (1997). Units C-mmol; 19
  processes, 21 components. The main text gives the anaerobic uptake rates
  and PHA splits (Table 1), temperature coefficients (Table 2), the calibrated
  aerobic rates per carbon source (Table 4) and the shared half-saturations;
  the online supplement (Appendices 1-7, read) gives the 14-component,
  19-process matrix, the anaerobic stoichiometry as functions of pH and of
  the PHA type made (App. 2), the aerobic yields from δ, K1, K2 and the PHA
  composition (App. 3, 4; biomass CH1.84O0.5N0.19P0.015), the temperature-
  and pH-dependent rate constants (App. 5: piecewise in T, constant above
  20 C for uptake; GAO uptake times 10^-pH/(1.2e-8 + 10^-pH)), the rate
  expressions with Murnleitner storage-fraction switches (App. 6) and the
  half-saturations and maximum storage fractions (App. 7). It has no anoxic
  processes and no decay (maintenance only), and works in C-mmol / P-mmol. Its Fig. 4 (population shares after 50 d for 36 combinations of
  10/20/30 C, pH 6.0/7.0/7.5 and four acetate:propionate ratios) is a
  benchmark a reimplementation should reproduce.
- **Two misprints in López-Vázquez et al. (2009), Appendix 2 (PAO P release):**
  - per acetate it prints `1/2 + α`; Smolders et al. (1994a), the source it
    cites, derives `1/4 + α` for the glycogen model it uses (Eq. 5; `1/2 + α`
    is that paper's rejected TCA-cycle model) and fits `0.19 pH - 0.85`
    P-mol/C-mol (Eq. 8; 0.48 at pH 7, 0.50 measured). The paper's own Fig. 2b
    model curve releases about 0.4 per acetate, not the 0.82 the misprint
    gives. Use `1/4 + α`, with α(pH) = `0.16 pH - 0.7985` as the paper
    takes it from Filipe et al. (2001d, Eq. 8; their Eq. 1 confirms the
    `1/4 + α` form), so the release is `0.16 pH - 0.55` (0.57 at pH 7). The
    literature spread is wide and unexplained: Smolders et al. (1994a)
    `0.19 pH - 0.85` (0.48), Smolders et al. (1995a) 0.36, and Filipe's own
    SBR 0.55 against 0.64 predicted at pH 7.4. Keep the intercept a
    parameter (prior over 0.36-0.57 at pH 7) so a calibration can move it;
  - per propionate it prints `2/9 - α` (0.04); `2/9 + α` (0.40) joins its
    own pH > 7.5 branch `0.20 pH - 1.1` exactly at 7.5, and the paper's Fig.
    2d model curve releases about 0.42 per propionate. Use `2/9 + α`.
- **Two more in its aerobic stoichiometry (Appendix 1, checked by electron and
  P balances with O2 and CO2 implicit):**
  - the storage rows (glycogen and poly-P formation, every population) print
    the biomass entry as `-i` with `i = -Y_SX / Y_S,store`, a net `+`; only
    the negative sign conserves electrons (residual < 1e-15 for PHB and for
    propionate-derived PHA, against about 7 e-/C-mmol for glycogen as
    printed). Storage diverts PHA from growth, so biomass falls: use
    `-Y_SX / Y_S,store`;
  - the aerobic maintenance rows' O2 entry `Y_SX / Y_OX - 1` balances only
    for a substrate of 4 e-/C-mol (glycogen); for PHA (4.5 to 5) it is short
    by `redox_PHA / 4 - 1` O2 per C-mmol, 0.5 to 0.9 e-/C-mmol of
    maintenance. Use the balanced `Y_SX / Y_OX - redox_PHA / 4`.
- **Two more, found when the supplement was reread (2026-12-24)**, neither
  carried into our code: Appendix 1's poly-P row has the same double negative
  on its phosphate entry (read literally, storing poly-P releases phosphate);
  and Appendix 2's PH2MV term for Alphaproteobacteria on propionate repeats
  the acetate one (0.025 against Table 1's 0.82, which closes the electrons).
- **Differences from the paper found then, not deliberate**: Competibacter's
  propionate uptake above 20 C (corrected, decision 32); and, left as they are,
  Appendix 7's oxygen half-saturation is 0.01 mmol/L (0.32 g/m3), where the
  level uses 0.2 (`KO2_PAO` and `KO2_GAO`, decision 30); Appendix 2 gives Competibacter's PHA
  from propionate as 0.05 / 0.70 / 0.75 PHB / PHV / PH2MV, where Table 1's
  0.10 / 0.58 / 0.82 is used (same total and electrons); `K_VFA_BIOP` takes
  acetate's COD factor for propionate too.
- **Two parameter details**: the PAO anaerobic maintenance's temperature
  factor 1.096^(T-20) is not capped above 20 C (the uptake and aerobic rates
  are; capping it gave a PAO excess at 30 C); the PAO glycogen rate on
  propionate is 0.008 (Table 4), where Appendix 5 prints 0.077 under a
  mislabelled symbol.
- **GAO anaerobic maintenance**, undefined in López-Vázquez's appendices
  (its matrix names `Y_PHA,mANA`, `Y_GLY,mANA` without values), comes from
  Zeng et al. (2003a), Eq. 21: 1 C-mol glycogen -> 1/6 PHB + 5/12 PHV +
  1/4 PH2MV + 1/6 CO2 (carbon and electrons close), at a glycogen
  consumption of 4.7e-3 C-mol/(C-mol h) measured = 2 m_ATP with 0.5 ATP per
  C-mol glycogen and m_ATP = 2.35e-3. López-Vázquez writes the rate as
  `0.5 m_ATP`, a quarter of that; use the measured value.
- Zeng, R.J., van Loosdrecht, M.C.M., Yuan, Z. & Keller, J. (2003a).
  Metabolic model for glycogen-accumulating organisms in anaerobic/aerobic
  activated sludge systems. *Biotechnol. Bioeng.* 81(1), 92–105.
  https://doi.org/10.1002/bit.10455 : confirms the aerobic yield expressions
  (its Eqs. 8-10, as López-Vázquez's Appendix 3), maintenance consuming PHA
  directly (Eq. 7), and the GAO acetate stoichiometry at pH 7 (Eq. I).
- Smolders, G.J.F., van der Meij, J., van Loosdrecht, M.C.M. & Heijnen, J.J.
  (1994a). Model of the anaerobic metabolism of the biological phosphorus
  removal process: stoichiometry and pH influence. *Biotechnol. Bioeng.*
  43(6), 461–470: glycogen model per C-mol acetate, 1/2 C-mol glycogen used,
  4/3 C-mol PHB made, 1/6 C-mol CO2, `1/4 + α` P released.
- Filipe, C.D.M., Daigger, G.T. & Grady, C.P.L. Jr. (2001d). Stoichiometry
  and kinetics of acetate uptake under anaerobic conditions by an enriched
  culture of phosphorus-accumulating organisms at different pHs.
  *Biotechnol. Bioeng.* 76(1), 32–43: α_PAO = 0.16 pH - 0.7985 (pH 6.5-8.0),
  maximum acetate uptake 0.185 C-mmol/(C-mmol h) independent of pH,
  anaerobic maintenance 2.0e-3 mmol ATP/(C-mmol h), PHV 11% of PHA.
- **Meijer et al. (2001)** prints no matrix; it uses the TUDP model of van
  Veldhuizen et al. (1999), as `asm2d_tud` does, with no propionate uptake.
- **Varga et al. (2018)**: separate PAOs (storing PHA only) and GAOs
  (glycogen only), extending Barker-Dold; ORP estimated from DO, NOx and
  methane switches GAO storage off and PAO fermentation on at low ORP; no
  acetate / propionate distinction. A different family from López-Vázquez,
  not used.
- **Ribes et al. (2002)**, primary-settler fermentation at 20 C, fits a
  separate acidogen group (`X_ACID`) in activated sludge: growth 2.14 1/d,
  half-saturation 15 g COD/m3 on fermentable substrate, yield 0.15, decay
  0.33 1/d, acetate inhibition (6500 g COD/m3), ammonium and phosphate
  limitation and a pH switch; products 0.58 acetate, 0.25 propionate, 0.17
  hydrogen (as the core). It is the candidate for decision 7 to compare
  against ADM1's sugar degraders; its decay is 16 times ADM1's, so adopting it
  means re-running the BSM2 digester comparison.
- **Solon et al. (2017)**: sludge-line P on a BSM2-type plant (single PAO
  group, ADM1 extended for P, S and Fe, minerals by saturation index): 129 kg
  P/d into the digester, 22% returning as soluble phosphate, effluent TP 6.4
  g/m3 open loop; model outputs, usable as a later plausibility check.

## Who ferments in activated sludge (A2O comparison, 2026-11-26)

**Finding.** On `build_a2o` (anaerobic zone 23% of the reactor volume, ASM2d's
default influent with all VFA as acetate, 20 C), the bio-P level's acidogens
wash out under every literature parameter set. The invasion rate (largest
eigenvalue of the plant Jacobian's `XFE` block at the acidogen-free steady
state) is negative for ADM1's sugar degraders (-0.052 1/d), ADM1 with
`K_S_su` 50 (-0.019), Ribes et al. (2002) (-0.194), and even ADM1 with no
decay (-0.045). Only Ribes with no decay (+0.136) or with decay scaled to the
anaerobic share (+0.060) invades. Without fermentation the anaerobic zone
ends at 14.9 g/m3 `SF` (ASM2d 0.93); effluent phosphate is 7.1 g P/m3 against
ASM2d's 5.1, PAOs 522 against 784 g COD/m3.

**What the literature does.**
- Fermentation is OHO (heterotroph) activity in ASM2d (a transformation,
  `qfe` 3/d, `KF` 4), Barker & Dold (1997; anaerobic growth, 4 1/d, `K` 2,
  yield 0.1, off with O2 or NO3), UCTPHO+, and Ikumi (2011; activated sludge
  only, with separate acidogens in the digester behind a model interface).
  Hauduc et al. (2013) review seven models: "fermentation is a growth process
  under anaerobic conditions for OHOs", and anaerobic growth "may not be
  neglected" for large anaerobic zones.
- BNRM1 (Seco et al., 2004) is the one with separate acidogens in activated
  sludge: fermentation inhibited by O2 only (it runs in anoxic zones),
  lysis unswitched; and in practice the acidogens are seeded with the influent
  (Ruano et al., 2012, p. 1011: "Because of the presence of acidogenic
  bacteria in the sewerage system, the simulations were carried out by
  considering these bacteria in the influent").
- Ruel et al. (2002) fit "heterotrophic acidogenic biomass" in 13 raw
  wastewaters at 20 C: 3 to 20 g COD/m3; growth 0.70 1/d, yield 0.10,
  half-saturation 8.5 g/m3, decay 0.20 1/d; products 0.45 to 0.60 acetate,
  0.27 to 0.49 propionate.
- Nielsen et al. (2012): glucose fermenters are 39% of the biovolume in ten
  full-scale EBPR plants, mostly Tetrasphaera (33%); "most seem to be
  facultative fermenters", and some take up glucose aerobically as well.

**Measured on the A2O** (steady states by PTC; "not conv." did not converge
and is indicative only):

| Variant | `SF` end of anaerobic zone | PAO | Competibacter | Effluent PO4 |
|---|---|---|---|---|
| ASM2d | 0.93 | 784 | - | 5.13 |
| acidogens, ADM1 kinetics (current) | 14.9 | 522 | 0 | 7.08 |
| heterotrophs ferment, 3 1/d substrate, `K` 5 (not conv.) | 0.48 | 1022 | 0 | 4.67 |
| BNRM1-type: fermentation off by O2 only, Ruel kinetics, 10 g/m3 acidogens in the influent | 5.4 | 806 | 0 | 5.82 |
| the same without influent acidogens | 13.9 | 0 | 552 | 9.69 |

**The PAO / GAO columns above are not steady states.** Two 400-day forward
solves of the current model, from warm starts differing only in the seeded
acidogens (50 and 0 g/m3), follow the same path within 2 g/m3: PAOs fall from
500 to 465 g COD/m3 between days 100 and 400 while Competibacter grows from 29
to 67 (about 0.3% per day). A PTC solve from the day-400 state converges
(residual 8e-7) to PAOs 0, Competibacter 560, effluent phosphate 9.7 g P/m3,
and every eigenvalue of the plant Jacobian there is negative (largest -0.049
1/d): Competibacter excludes the PAOs. The PAO-only states the earlier PTC
solves stopped at are equilibria (zero GAOs is invariant) that GAOs invade too
slowly for the convergence test to see. So on this level a PTC steady state
needs a stability check (the Jacobian's eigenvalues, or a long forward solve)
before its PAO / GAO split is read, and the acidogen variants above need the
same check. A full GAO takeover at 20 C on acetate at pH 7 is not what the
source predicts for its SBR (coexistence, 53% PAO and 46% Competibacter, the
validation case), so the cause in the A2O (the anoxic zone and the GAOs'
anoxic processes, carbon limitation, the recycles) is to be found before the
fermentation structure is chosen.

**Why GAOs win on the A2O (2026-11-26).** Two separate effects.

1. *The source's storage switches are on absolute concentrations* (as the
   level first had them; decision 14 replaced them): anaerobic uptake carried
   a Monod switch on the glycogen concentration (and the PAOs' on poly-P),
   aerobic glycogen storage one on PHA, with K = 0.31 to 0.36 g/m3 (the
   source's 0.01 C-mmol/L,
   the same form in `lopez_vazquez_2009/model.py`). Near 1 for a population of
   hundreds of g/m3, they throttle a rare one, so the outcome depends on
   history: a Competibacter seed of 1 g/m3 (glycogen 0.3) in the PAO-only
   steady state dies out (-0.077 1/d over days 60 to 120), a seed of 30 grows
   (+0.0023). With the three K at 1e-3 both seeds grow at +0.0045. The
   linearized invasion rate cannot see this (the storage ratios are 0/0 at
   zero biomass); a seeded forward solve can. In the source's SBR every
   population starts at about 1000 g COD/m3, so there the switches are inert.
   ASM2d writes its poly-P switch on the ratio `XPP/XPAO`, which has no such
   effect. With the switches on fractions (decision 14) the seeds grow at
   +0.0052 (1 g/m3) and +0.0048 (30 g/m3).
2. *The A2O's conditions sit on the PAO / GAO boundary*, tipped to
   Competibacter by the anoxic zone. In the source's SBR at 20 C, acetate,
   pH 7, the PAOs win slowly (53% at day 50, 65% at day 400; the generated
   model 54% and 67%), so the source's "coexistence" there is a 50-day
   snapshot. On the A2O (K at 1e-3, seed 1 g/m3, Competibacter growth rate
   days 60 to 120, 1/d): base +0.0045; no anoxic bio-P activity
   (`etaNO3_BIOP` 1e-6) +0.0002; no internal recycle +0.0034; sludge age 8 d
   instead of 19 +0.0030; anaerobic zone doubled +0.0030; no bio-P decay
   +0.0046; 15 C -0.037; pH 7.5 -0.013; feed VFA 75% acetate / 25%
   propionate -0.028. So the GAOs' edge is small and comes mostly from their
   anoxic processes (decision 11); temperature, pH and a propionate share,
   all as the source predicts, turn it to the PAOs.

Consequences: an A2O comparison at 20 C on all-acetate VFA tests the knife
edge, not the plant; a feed with a propionate share (typical of sewage) is
clear of it. The absolute storage switches are a choice for the owner
(faithful to the source and history-dependent, or written on ratios to the
biomass, as ASM2d does, which leaves the SBR validation's large populations
unchanged).

**Fermentation variants on the decided base (decisions 14 and 15).** 75%
acetate / 25% propionate VFA, 20 C, pH 7, storage switches on fractions.
Steady state by PTC, then both GAO groups seeded at 1 g/m3 (glycogen 0.3) and
150 days forward: in every variant both die out (-0.025 to -0.029 1/d over
days 75 to 150) and nothing else moves, so these are stable steady states
(g/m3; ASM2d, with one VFA, from its all-acetate run):

| Variant | `SF` end of anaerobic zone | PAO | Acidogens | Effluent PO4 |
|---|---|---|---|---|
| ASM2d | 0.93 | 784 | - | 5.13 |
| acidogens, ADM1 kinetics (current) | 14.5 | 571 | 0 (washed out) | 6.86 |
| heterotrophs ferment (3 1/d substrate, `K` 5, yield 0.1) | 0.47 | 1061 | - | 4.52 |
| BNRM1-type (off by O2 only, Ruel kinetics, 10 g/m3 acidogens in the influent) | 5.35 | 846 | 139 | 5.65 |
| as adopted then (decision 16: also slower anaerobic decay, `etafe` 0.144; before decisions 21-24) | 0.36 | 1057 | - | 4.41 |

## The core on BSM1 (2026-11-26)

`examples/plantwide/bsm1` runs the core and `asm2d` on `build_bsm1` (open loop,
ideal clarifier, 20 C) with BSM1's constant influent carried into each model's
species (`tests/validation/test_plantwide_core_bsm1.py`).

- *Aligned* (the core's fermentation off and anaerobic decay as aerobic;
  ASM2d's fermentation off and its `etafe` set to the core's): the steady
  states agree to six figures once ASM2d's positivity limiter (threshold
  1e-3) is off. With it on they differ by 0.2% (effluent ammonium 1.151
  against 1.153 g N/m3): oxygen in the anoxic tanks sits below the threshold,
  where the limiter throttles its uptake.
- *A defect it found:* the core split ASM2d's `SA` (all fermentation products)
  into acetate and propionate but gave the heterotrophs only acetate, so
  1.3 g COD/m3 of propionate (and 0.9 of hydrogen, with the aeration not
  stripping the declared gases) left the plant. The heterotrophs now grow on
  propionate with oxygen and nitrate, on ASM2d's VFA kinetics applied to
  acetate plus propionate (exactly ASM2d without propionate); the BSM1
  comparison strips the core's declared gases in the aerated tanks (gas
  transfer only, no biological uptake of hydrogen). Left: 0.004
  g COD/m3 of each.
- *As shipped*, the core leaves 11.0 g N/m3 of nitrate against ASM2d's 10.4,
  ammonium 1.11 against 1.12: its fermentation in the anoxic tanks turns some
  substrate into hydrogen, which is stripped rather than used for
  denitrification; the lower `etafe` (0.15 then; 0.4 since decision 22) and
  the slower anaerobic decay add to it.
- `build_a2o`'s aeration strips nothing, so on the A2O the core's hydrogen
  leaves in the effluent (a small COD loss); giving `build_a2o` the
  `aeration` argument `build_bsm1` has would fix that.

## The bio-P level at two full-scale plants (#1824, step 2, 2026-12-24)

**Finding: the level describes neither plant.** `plantwide_bio_p` ran at its own
constants on WWTP Hardenberg (Meijer et al. 2001) and WWTP Holten (van
Veldhuizen et al. 1999), on the layouts, targets and bands that judge
`asm2d_tud` there. The inputs the papers leave open, their ranges, the mapping
of the papers' constants and the acceptance rules were committed before the
first run (`tests/validation/plantwide_full_scale.py`, commit 3eaf63a) and did
not change. Every run is in `plantwide_full_scale_results.py`.

A quantity passes only if it is in its band in the main case and at every range
end. A plant is described if two thirds of its counted quantities pass, the
nitrate one among them, and both its anaerobic phosphate (in its band) and its
final phosphate (not above a limit) hold. The nitrite level was not run (owner).

**Hardenberg: 3 of 9 pass (6 needed)** (g/m3; X is particulate COD):

| Quantity | Band | Main case | Every start and range end | Class | Papers' constants |
|---|---|---|---|---|---|
| R1 PO4 | 19 to 29 | 27.5 | 26.2 to 30.8 | depends on the input | 24.2 |
| R2 PO4 | 3.5 to 11.3 | 5.71 | 5.28 to 7.24 | pass | 9.13 |
| R2 NH4 | 3.8 to 9 | 6.29 | 6.26 to 6.31 | pass | 6.53 |
| R2 NOx | 0.1 to 0.3 | 1.75 | 1.36 to 1.83 | miss | 1.59 |
| R4 NOx | 1.2 to 4.4 | 7.15 | 6.79 to 7.23 | miss | 5.06 |
| R4 Ptot | 149 to 161 | 162 | 153 to 187 | depends on the input | 151 |
| effluent NOx | 2.7 to 3.7 | 7.15 | 6.79 to 7.23 | miss | 5.06 |
| waste Ptot | 251 to 285 | 292 | 276 to 335 | depends on the input | 271 |
| waste X | 6812 to 10336 | 8454 | 8453 to 8460 | pass | 8447 |
| effluent PO4 | at most 1.2 | 0.522 | 0.35 to 2.21 | depends on the input | 0.852 |

**Holten: 0 of 7 pass (5 needed)** (g/m3):

| Quantity | Band | Main case | Every start and range end | Class | Papers' constants |
|---|---|---|---|---|---|
| anaerobic NH4 | 20 to 32 | 42.3 | 42.2 to 42.3 | miss | 41.9 |
| anaerobic PO4 | 17.3 to 26.7 | 37.3 | 36.7 to 41.8 | miss | 37 |
| anoxic NH4 | 12.2 to 20.4 | 43.2 | 43.1 to 43.3 | miss | 43.4 |
| anoxic PO4 | 5.54 to 9.06 | 36.6 | 35.8 to 37.5 | miss | 31.1 |
| simultaneous NH4 | 9.6 to 16.4 | 42.2 | 42.1 to 42.3 | miss | 42 |
| simultaneous PO4 | 2.9 to 5.1 | 0.0203 | 0.0172 to 0.0246 | miss | 0.0298 |
| aerobic NO3 | 11.1 to 17.5 | 0.0501 | 0.0405 to 0.0619 | miss | 0.00374 |
| aerobic PO4 | at most 0.8 | 0.00373 | 0.00319 to 0.00443 | pass | 0.000478 |

The last row of each table, the final phosphate, is a condition and not counted.

*The same runs with 0.04 g N/g COD in the inert solids* (decision 33; **post hoc**,
beside the verdicts, which stay). Every run was repeated
(`RERUN_INERT_N` in `plantwide_full_scale_results.py`). No class changes at either
plant: again 3 of 9 and 0 of 7. Main case, g/m3, where it moves by 1 % or more:

| Quantity | At 0.02 | At 0.04 | Every start and range end at 0.04 |
|---|---|---|---|
| Hardenberg, R2 NOx | 1.75 | 1.67 | 1.31 to 1.75 |
| Hardenberg, R4 and effluent NOx | 7.15 | 7.02 | 6.68 to 7.10 |
| Hardenberg, effluent PO4 | 0.522 | 0.465 | 0.287 to 2.15 |
| Holten, anaerobic NH4 | 42.3 | 40.4 | 40.4 to 40.5 |
| Holten, anoxic NH4 | 43.2 | 41.3 | 41.2 to 41.4 |
| Holten, simultaneous NH4 | 42.2 | 40.3 | 40.2 to 40.4 |

Hardenberg's ammonium is the paper's, so its feed there holds more N than before;
Holten's keeps the measured total, so its ammonium falls.

The papers' constants are reported only, since the authors fitted some of them
to these data: 6 of 9 quantities are in their bands at Hardenberg (all three
nitrate ones miss) and none at Holten, which does not nitrify with them either.

*What the runs show.*

- The verdicts do not rest on the ranges: in the main case alone Hardenberg
  has 4 of 9 and Holten 0 of 7.
- Hardenberg nitrifies fully (effluent NH4 0.14) and denitrifies too little.
  `asm2d_tud`'s defaults miss the same way (effluent NOx 5.9). The poly-P of
  the PAOs sits at its maximum (0.30 P-mol/C-mol) in the aerated tanks.
- Holten's nitrifiers wash out. The aerated phosphate falls to 0.004 g P/m3,
  below `KP_AUT` (0.01).
- Holten's PAOs hold about 2 C-mol of PHA per C-mol of biomass and almost no
  poly-P. The level limits glycogen and poly-P but not PHA.
- GAOs seeded at 1 g COD/m3 of each group die back over 150 days at both
  plants, Competibacter slowly at Hardenberg (-0.002 1/d). All four starts,
  one of them GAO-rich, end in the same state. COD, N and P balances close to
  1e-12 of the inflow.

*Post hoc runs* (chosen after the results; they move no verdict). Holten's main
case with other nitrifier constants:

| Run | Aerobic NO3 | Anaerobic NH4 | Anaerobic PO4 | Anoxic PO4 | In their bands |
|---|---|---|---|---|---|
| The level before step 1 (nitrifiers without a phosphate limit) | 10.7 | 22.0 | 39.1 | 17.7 | 2 of 7 |
| `KP_AUT` 0.001 (Meijer et al. 2001's value at Hardenberg) | 10.3 | 22.0 | 39.0 | 18.3 | 2 of 7 |
| The papers' constants with `KP_AUT` 0.001 | 0.85 | 40.1 | 36.5 | 30.1 | 0 of 7 |

The next rows start from the main steady state with 1 g COD/m3 of
hydrogenotrophic methanogens (`XH2M`) in every tank. The committed starts and
influents hold none, but a trace grows at both plants (0.06 1/d at Hardenberg,
0.12 at Holten), on the hydrogen of fermentation, which reaches 7 and 14 g
COD/m3 in the unaerated tanks. They change no quantity's class in the main case:

| Plant | `XH2M` at its highest, g COD/m3 | Nitrate | Anaerobic PO4 | Final PO4 |
|---|---|---|---|---|
| Hardenberg | 43 | 7.11 (without: 7.15) | 27.6 (27.5) | 0.45 (0.52) |
| Holten | 72 | 0.05 (0.05) | 36.8 (37.3) | 0.004 (0.004) |

So a full-scale case of this level should say whether it holds methanogens. The
other two anaerobic groups (`XPRO`, `XAC`) do not grow from a trace.

The first table shows that decision 27's phosphate limit is what stops
nitrification at Holten with the level's own constants. Without it the plant nitrifies and the phosphorus is
still wrong: too much released, and the simultaneous zone stripped to 0.01
against 4 g P/m3 measured. The earlier level nitrified only because its nitrifiers
grew without phosphate, so this is not a reason to undo decision 27.

*How the runs are solved* (chosen after the first solves failed and before any
result was read). From these starts the steady-state solver alone does not
converge: on Holten it stops at a point its checks refuse, on Hardenberg it
stalls. Each plant is therefore first run forward by a small implicit Euler
integrator (`plant_steady.ImplicitEuler`), for every case and start alike. It
only supplies the starting point: the steady state is then solved and accepted by
`plant.steady_state` at the usual tolerance and checks. It holds a population
absent from the start at zero. That was added after the results, when a rerun of
Hardenberg grew methanogens from rounding error; every recorded run was checked
and holds none. `plant.solve` in its
place reaches the same Holten state to 13 digits; on Hardenberg it stalls near
rest (#1687). Run two such solves at once only with one linear-algebra thread
each (#1838).

## Why neither plant is described (#1824, step 5, 2026-12-24)

**Everything in this section is post hoc**: chosen after the results above were
known. It changes no constant, band, rule or recorded result. The variants are
test-only (`tests/validation/full_scale_diagnosis.py`, with functions to rerun
them; nothing runs in CI but a fast check of the variants). "In bands" below
counts the **main case only**, so Hardenberg as recorded is 4 of 9 here against
the verdict's 3 of 9, which also asks for every range end.

**Short answer.** Holten: phosphate runs out in the aerated tanks, so the
nitrifiers wash out; the set-up feeds less phosphorus than the paper's simulation
did, and the PAOs take up what is left too hard. Hardenberg: too little nitrate
is removed in the aerated tanks, which the oxygen constant sets.

### Holten's shared set-up

Volumes, layout, flows, recycles, COD, oxygen, temperature and held solids match
van Veldhuizen et al. (1999). The influent does not (#1840). The recorded plants
take the organics' N and P out of Table 5's totals, leaving ammonium 37.1 and
phosphate 3.1 g/m3. The paper's Fig. 3 plots the influent at 51 and 7.3, which
are those totals, and its next point is the mix with the return flow at 51 and
7.3 (ammonium 28.1 calculated, 28.0 read; ours would give 23.4).

The influent alone does not bring nitrification back in either model, with the
organics' N and P left out ("totals", which keeps the measured TKN and total P)
or added ("on top", about 11.5 g P/m3).

*Correction (owner, 2026-12-24).* `holten_plant` now has three labelled influents
(`INFLUENT_CASES`): the measured totals, judged against the measurements; "as the
authors' simulation appears to have used" ("on top"), compared with their Table 8;
and the first one, by the characterization guideline the paper cites (Brdjanovic
et al. 2000, Table 2, subtract the organics' share), which speaks against "on
top". Bands and rules are as committed. The level's pre-registered verdict stands
as what was run first. Its main case on the two added influents, run after the
fault was found, has 0 of 7 in their bands with its own constants and with the
papers':

| Influent, constants | Aerobic NO3 | Anaerobic NH4 | Anaerobic PO4 | Aerobic PO4 |
|---|---|---|---|---|
| Measured totals, own | 0.04 | 47.8 | 44.6 | 0.004 |
| Measured totals, papers' | 0.01 | 48.2 | 40.0 | 0.001 |
| Authors' simulation (inferred), own | 0.51 | 54.4 | 57.9 | 0.004 |
| Authors' simulation (inferred), papers' | 0.03 | 55.5 | 42.1 | 0.001 |

With the level's own constants both states are stable against seeded GAOs and
close their COD, N and P balances; the papers' were not checked.

At 0.04 g N/g COD in the inert solids (decision 33, **post hoc**) the authors'
influent gives aerobic NO3 0.51 and 0.02 and anaerobic NH4 54.3 and 55.3 (own and
papers' constants), still 0 of 7. That influent carries the organics' N on top of
ammonium 51, so it now brings 66.65 g N/m3 instead of 64.93. The authors' model has
an inert content of its own, so this is no closer to what they simulated, only
consistent with the core. The measured totals give the organics no N, so their two
runs do not depend on the content. The tables of variants below are at 0.02.

*Phosphorus balance*, kg P/d, recorded influent (34.7 in): the stripper takes
16.9 on the level and 13.6 on `asm2d_tud` (the paper's constants). At the
measured anaerobic phosphate it takes 9.9, so the plant's sludge held more
phosphorus than either model's.

*Open:* the paper gives a sludge age of about 50 d; the models give 23 to 28 at
the held solids, and 32 to 33 at the plant's yearly waste flow, which does not
bring nitrification back at the recorded influent or with the totals kept.

### `asm2d_tud` at Holten: the influent and the glycogen rate

Aerobic NO3 (measured 14.3, the paper's simulation 14.1 g N/m3) with the paper's
constants, the influent "on top", and the 1999 paper's rate forms (its Table 2)
in place of Meijer's (2004), which the shipped model follows:

| 1999 change | Alone | All five but this one |
|---|---|---|
| Glycogen formation with `f_PHA^(2/3)` | 13.6 | 0.14 |
| PHA use with `f_PHA^(2/3)` | 0.15 | 13.7 |
| No glycogen maximum | 0.10 | 13.8 |
| No poly-P maximum | 0.09 | 13.9 |
| No anoxic acetate uptake | 0.11 | 13.8 |

- The glycogen rate form is what matters, and only with the influent "on top":
  at the recorded influent or with the totals kept, all five together do not
  nitrify.
- With all five and the paper's inhibition constant (0.01 for oxygen and nitrate,
  the caption of its Table 2; the shipped model has 0.2 and 0.5), `asm2d_tud`
  meets 6 of 9 of the paper's simulation (Table 8) and 5 of 7 measurements.
- The higher influent phosphorus is **inferred** from Fig. 3 and these runs. The
  paper measured 7.3 g P/m3 in total and does not say it used more.
- It depends on a disputed constant. At `k_GLY` 1.09, which the paper and Meijer
  et al. (2001) print, the plant nitrifies; at 0.45, which Brdjanovic et al.
  (2000, Tables 4 and 6) say van Veldhuizen used, it does not.

### The PAOs' phosphate constants

The level has one, `K_PO4_BIOP` 0.31 g P/m3, for growth and poly-P storage. The
1999 paper has 0.01 and 3.1.

| Constants | Holten, recorded influent: NO3, in bands | Holten, "on top" | Hardenberg: effluent NOx, in bands |
|---|---|---|---|
| As built | 0.05, 0 of 7 | 0.51, 0 of 7 | 7.15, 4 of 9 |
| Growth 0.01 | 0.00, 0 of 7 | not run | 7.20, 4 of 9 |
| Storage 3.1 | 9.1, 3 of 7 | 13.0, 4 of 7 | 7.30, 5 of 9 |
| Both | 0.00, 0 of 7 | 0.04, 0 of 7 | 7.33, 5 of 9 |
| Both and the paper's other constants | 0.01, 0 of 7 | 14.5, 4 of 7 | 5.09, 4 of 9 |
| The same with inhibition 0.01 | 0.00, 0 of 7 | 17.0, 4 of 7 | 9.84, 3 of 9 |

- A weaker storage affinity leaves phosphate for the nitrifiers (`KP_AUT` 0.01).
  A stronger growth affinity takes it: the PAOs then compete at the nitrifiers'
  own level.
- In Holten's last tank as built, poly-P storage takes 8.9 g P/m3/d, PAO growth
  1.5 and heterotrophs 0.8.
- The unused PHA falls from 1.9 to 0.65 C-mol/C-mol with storage at 3.1 and to
  0.35 with growth at 0.01.
- Anaerobic phosphate stays above its band at Holten in every variant (28 to 58).
- An inhibition constant of 0.01 alone washes the PAOs out of Hardenberg.
- **Where the values come from.** 3.1 (0.1 mmol/L) was fitted by Smolders et al.
  (1995), with the other aerobic constants, to cycles of an acetate-fed
  enrichment, in a rate law that falls linearly with stored PHB and poly-P;
  Murnleitner et al. (1997, Table V) and the 1999 paper took it over into another.
  The 0.2 of Rieger et al. (2001, Table 9) is mainly from the literature, the
  ASM2d default; Wichern et al. (2001) use 0.11 to 0.2. The level's own 0.31 is
  López-Vázquez et al.'s (2009, supplement, Appendix 7) 0.01 mmol/L, which they
  list as a *switch*, neither fitted nor cited. So 3.1 is the only one with
  measurements directly behind it, and none was fitted in the level's rate law.
  `K_VFA_BIOP` (0.032 g COD/m3) is a switch from the same table.

### Hardenberg's denitrification

Nitrate removed, kg N/d, one change at a time from the recorded main case (about
430 nitrified in each; 3.2 g N/m3 in the effluent needs roughly 27 more removed):

| Change | Effluent NOx (band 2.7 to 3.7) | Heterotrophs / PAOs | In aerated R3 and R4 | In bands |
|---|---|---|---|---|
| None | 7.15 | 101 / 279 | 73 | 4 |
| Oxygen constant 0.7, heterotrophs | 5.22 | 100 / 290 | 113 | 3 |
| Oxygen constant 0.7, PAOs | 4.39 | 61 / 344 | 166 | 4 |
| Oxygen constant 0.7, both | 3.22 | 77 / 334 | 218 | 6 |
| Heterotrophs' anoxic factor 1.0 (a bound) | 6.86 | 108 / 273 | 78 | 4 |
| PAO nitrate affinity 1.4 | 8.09 | 136 / 233 | 68 | 6 |
| The paper's PHA, glycogen and poly-P rates | 9.41 | 178 / 188 | 69 | 4 |
| The paper's acetate uptake | 6.14 | 68 / 315 | 66 | 3 |
| The paper's PAO temperature coefficients | 7.02 | 96 / 285 | 72 | 4 |
| Nitrifier phosphate affinity 0.001, full decay | 7.23 | 105 / 275 | 72 | 4 |
| All the paper's constants | 5.06 | 159 / 239 | 181 | 6 |

- The oxygen constant closes the gap, in the aerated tanks. No anoxic factor
  can: the PAOs' is already the paper's (0.8), and the heterotrophs' largest
  possible one gives 6.86.
- **The 0.7 is not independent evidence:** Meijer et al. (2001) fitted it to this
  plant. It stands for oxygen gradients in flocs and tanks, so it may be
  particular to the plant.
- With it, anaerobic phosphate leaves its band (33.7, band 19 to 29), so
  Hardenberg would still not count as described.

### What follows

No constant is changed. Both plants have now been seen, so a change needs a
source in the literature and a test on other data. For the storage affinity that
test is the next section.

## The storage affinity on uptake batches: undetermined (#1824, 2026-12-24)

Whether 0.2, 0.31 or 3.1 g P/m3 fits how measured phosphate uptake slows, in the
level's own rate law. The rules (`tests/validation/haarlem_uptake.py`; how they
apply to the second source, `rieger_uptake.py`) were committed before each figure
was opened. **No batch held can tell them apart, so the test is undetermined and no
constant changes.**

| Batch | Points at or above 10 / below 5 g P/m3 | Can it judge? |
|---|---|---|
| Haarlem, aerobic (Brdjanovic et al. 2000, Fig. 4b) | 5 / 4 | No: 0.31 and 3.1 differ by more than twice the error at one low point at most, at every start; two are needed |
| Haarlem, anoxic (Fig. 4c) | 7 / 0 | No: no low points |
| Neugut, aerobic (Rieger et al. 2001, Fig. 3) | 3 / 0 | No: no low points |
| Neugut, anoxic (Fig. 3) | 6 / 0 | No: no low points |

The anoxic and Neugut batches end at 5.1, 5.9 and 10.5 g P/m3. Neugut was not run,
since the count alone decides it.

How many of the 27 starts gave each class at Haarlem (consistent / unclear /
rejected), for the record; without a batch that can judge they carry no verdict:

| Batch | Solids | 0.2 | 0.31 | 3.1 |
|---|---|---|---|---|
| Aerobic | by the rule, 9.1 g VSS/L | 0 / 21 / 6 | 0 / 21 / 6 | 0 / 21 / 6 |
| Aerobic | printed, 1.9 (outside the rules) | 0 / 26 / 1 | 0 / 27 / 0 | 0 / 27 / 0 |
| Anoxic | by the rule, 3.5 | 22 / 5 / 0 | 22 / 5 / 0 | 20 / 7 / 0 |
| Anoxic | printed, 1.9 (outside the rules) | 25 / 2 / 0 | 24 / 3 / 0 | 24 / 3 / 0 |

- **The rule's solids contradict the figure.** It takes them from the steepest
  decline over the paper's maximum rate, which gives 9.1 g VSS/L for the aerobic
  batch where the figure prints 1.9: the first quarter hour falls far faster than
  the rate the paper reports. The rule was kept and the printed value run beside it;
  both are undetermined.
- **The level does not describe the aerobic batch at any of the three.** No start is
  consistent. With the rule's solids the fitted storage factor sits at its lower
  bound (0.001) in 11 of 27 starts, for each candidate, and the points above 10
  g P/m3 are missed (root mean square above 2 errors) in 19; with the printed solids
  they are missed in all 27. That says the starts, or the rate law's shape, are
  wrong for this sludge rather than the affinity.
- 3.1 was fitted to data in another rate law (above), so even a rejection here would
  have been of 3.1 in the level's law only.
- What would settle it: an uptake batch followed below 1 g P/m3 with several points
  under 5, on a sludge whose solids, poly-P and PHA are reported.

## BSM2 on the core against BSM2 as shipped (#1824, step 3, 2026-12-24)

A comparison of models, not a validation. Protocol, every table and the source of
each choice: `examples/plantwide/bsm2/README.md`; rerun with its
`bsm2_comparison.py`. The figures are of the rerun of 2026-12-25 with 0.04 g N/g COD
in the inert solids (decision 33); the first results had 0.02. The protocol and its
bands did not change. A is `build_bsm2` (`asm1`, `adm1`, interfaces), B the core in
every unit of the same plant.

**Finding: no defect on the plant-wide side; the plants differ mainly in nitrogen.**

| | A | B | Class |
|---|---|---|---|
| NO3, g N/m3 | 9.20 | 11.54 (12.27 at 0.02) | explained in combination |
| total N, g N/m3 | 11.25 | 13.05 (13.64 at 0.02) | agreement (explained by N contents at 0.02) |
| BOD5, g/m3 | 2.34 | 2.06 | explained in combination |
| sludge, kg TSS/d | 2683 | 2401 | explained (biomass left inert) |
| NH4, COD, TSS, quality index, methane (+7 %), oxygen | | | agreement |

- With A's N contents, constants, water-line processes and biomass inerts together,
  B gives A's nitrate (9.21). The 0.53 g N/m3 of total N left is ASM1's soluble
  organic N, which it ammonifies in a separate slow process.
- The largest nitrogen difference is one no effluent figure shows: the sludge takes
  157 kg N/d to disposal against 219 (105 at 0.02), since the core's `XI` holds 0.04
  g N/g COD against ASM1's 0.06.
- The interfaces lose little (0.27 % of the COD, as dissolved gas; 0.06 % of the N)
  but relabel 726 kg COD/d as inert. They carry no P, so they have no P error.
- Run time: the same as A's per simulated day, with 252 states against 188, and half
  the compile time (14 days: 79 against 77 s).
- Over a year nitrate stays outside its band (+1.47 g N/m3); in the cold the ammonium
  gap reaches 0.73 g N/m3 (1.15 at 0.02).
- The bio-P level is the core here (its PAOs and GAOs die out); the nitrite level
  leaves 1.9 g N/m3 of ammonium (3.3 at 0.02).

Whether to ship is open (*Open decisions*, 7).

## The nitrite level (`plantwide_nitrite`, design 2026-11-27)

Extends `plantwide_bio_p`; decisions 17 to 20. Sources: Hiatt & Grady (2008)
for denitrification and the nitrifiers' inhibition, Daebel et al. (2007) and
Mehrani et al. (2021) for their oxygen affinities and temperature, Hao et al.
(2002) and Strous et al. (1998) for anammox.

**States.** Adds `SNO2` (g N/m3), `XAOB`, `XNOB` and `XAMX` (biomass, the
core's composition); removes `XAUT` and the one-step nitrification.

**Switches.** With `I(x) = monod_inh(x, K)` and `M = 1 - I`: the reduction
steps use `anoxic_NO3 = I(O2) M(NO3; KNO3_H)` and `anoxic_NO2 = I(O2) M(NO2;
KNO2_H)`, each on its own acceptor as in ASMN. The processes that do not
reduce nitrogen (hydrolysis, decay, fermentation, anaerobic storage) use
`anoxic = I(O2) M(NO3 + NO2)` and `anaerobic = I(O2) I(NO3 + NO2)`, so
`aerobic + anoxic + anaerobic = 1` and without nitrite every switch is the
core's. The methanogens' `anaerobic_only` takes NO3 + NO2.

**Two-step reduction.** Every inherited process that consumes nitrate under
`anoxic` (heterotroph growth on SF, acetate, propionate; every PAO
anoxic process, the GAOs having none) becomes two: `f_NO3_NO2 * anoxic_NO3` with its electrons going
NO3 to NO2 (2 e per N: the nitrate coefficient times 5/2), and `f_NO2_N2 *
anoxic_NO2` going NO2 to N2 (3 e per N: the nitrate coefficient times 5/3, as
nitrite). Yields and the other coefficients are unchanged. `f_NO3_NO2` 0.35
and `f_NO2_N2` 0.6 are ASMN's 0.28 and 3 x 0.16 over ASM2d's 0.8; `KNO2_H` is
0.05 (Latimer et al. 2009; ASMN's is 0.2). In balance (nitrite made as fast as used, `r2 = 1.5 r1`) the
nitrate step limits, and the pair runs at 0.35 + 0.525 = 0.875 of the one
process's rate: ASMN's chain at 0.70 against ASM1's 0.8.

**Nitrifiers** (20 C). Growth is Monod in total ammonium (AOB) and total
nitrite (NOB), in oxygen, and non-competitively inhibited by free ammonia and
free nitrous acid:

| | AOB | NOB | source |
|---|---|---|---|
| max growth (1/d) | 0.9 | 0.78 | Jones et al. 2005 (WERF); Hiatt & Grady 2008 |
| growth theta | 1.104 | 1.075 | fitted to Kaelin et al. 2009's net growth (below) |
| decay (1/d), theta | 0.17, 1.029 | 0.089, 1.036 | WERF via Friedrich et al. 2017; Friedrich et al. (NOB activity loss) |
| substrate half-saturation (g N/m3) | NH4 0.6 | NO2 0.1 | Mannucci et al. 2020 (batch); Mehrani et al. 2021 (measured 0.06-0.14) |
| oxygen half-saturation (g/m3), apparent | 0.65 | 0.23 | Daebel et al. 2007, conventional sludge, 20 C |
| FA / FNA inhibition (g N/m3) | none / 0.2 | 0.2 / 0.04 | Hellinga et al. 1998; Hiatt & Grady 2008 |
| yield (g COD/g N) | 0.18 | 0.06 | Hiatt & Grady 2008 |

`FA = SNH4 10^pH / (exp(6344/T) + 10^pH)`, `FNA = SNO2 / (exp(-2300/T)
10^pH)`, as N. The NOB keep the core's ammonium nutrient term. Each group's
growth has its own phosphate affinity (`KP_AOB`, `KP_NOB`, `KP_AMX`), all
0.01 g P/m3, equal to the heterotrophs' `KP_H`: ASM2d (Henze et al. 2000, STR
9, Table 4.3) and Rieger et al. (2001, Table 8) list the nitrifiers' apart,
with that value; no source gives anammox one. ASMN's NOB mixotrophy is left out.

**Why these values (NOB literature, read 2026-11-27).** ASMN's NOB oxygen
half-saturation (1.2) and Hao et al.'s (2.2) wash the NOB out of BSM1 at 15 C,
against plant experience: Law et al. (2019) find Nitrospira and 0.3-0.7 g N/m3
of effluent nitrite at full scale at DO 0.8-1.2 and 4-6 d sludge age (30 C);
Liu et al. (2019) no nitrite at DO 0.3 (22 C, 20 d); Mehrani et al. (2021)
little accumulation in batch below DO 0.7. Measured values:

- intrinsic (dispersed cells): Nitrospira 0.54 (Blackburne et al. 2007), 0.33
  (Park et al. 2017), 0.13 (Manser 2005, cited by Blackburne); Picioreanu et
  al. use 0.03 (AOB) and 0.06 (NOB);
- apparent, on flocs: Daebel et al. 2007, conventional sludge (d50 100-110
  um, 20 C, 14 tests) AOB 0.65 (0.51-0.77), NOB 0.23 (0.19-0.29); MBR sludge
  0.42 and 0.28; Mehrani et al. 2021 AOB 0.30-0.39, NOB 0.20-0.36 (12, 20 C);
  Law et al. 2019 AOB 0.30, NOB 0.09 (30 C); Blackburne's Nitrobacter 0.43 to
  1.69 as floc median size goes 44 to 126 um.

Picioreanu et al.'s 3-D model explains the floc reversal (apparent AOB > NOB):
AOB colonies are larger and take more oxygen per cell, so their colonies have
steeper gradients; a 1-D homogeneous floc model never reverses. They state
that a model without diffusion takes apparent values, AOB's above NOB's.
Daebel et al. find K_O varies over weeks; they suggest treating it as
time-variable, a case-specific finding.

**AOB growth and decay (read 2026-11-27).** Growth and decay are taken as a
pair, since they are correlated in every fit (Mehrani et al. 2021; Friedrich
et al. 2017 for heterotrophs). For nitrifiers the decay rate is the biomass
loss rate under both death-regeneration and endogenous respiration (ASM2d and
ASM3 both use 0.15), so the conventions do not change the number.

| Source | AOB growth (1/d, 20 C) | AOB decay (1/d, 20 C) | Basis |
|---|---|---|---|
| Jones et al. 2005 (WERF) | 0.80-1.0 | 0.17 (basis) | several plants, real wastewater, three methods; growth theta 1.072, their test 1.07-1.1; one-step, ammonia oxidation limiting |
| Mannucci et al. 2020 | 0.72 (set B), 0.85 (set A) | 0.25, 0.35 | full-scale, 70% textile wastewater, sludge age 26 d; reference temperature not stated; K_NH 0.4 fitted to effluent, 0.6 from batch |
| Munz et al. 2011 | 1.05-1.4 | 0.28 aerobic, 0.07-0.16 anoxic | bench SBRs, synthetic feed, aerobic sludge age 2-5 d (ASM3 form) |
| Friedrich et al. 2017 (WERF 2016) | - | 0.136 (theta 1.023); NOB 0.089 (1.036) | decay only, loss of activity, 15-27 C; WERF basis 0.170 (1.029); ASM2/3 0.150 (1.116) |
| Hiatt & Grady 2008 | 0.78 | 0.096 | defaults |

Measured nitrifier decay depends weakly on temperature (theta 1.02-1.04,
Friedrich et al.); ASM2d's 1.116 overstates it. Munz et al.'s aerobically
grown sludge decays anoxically at 0.57 (AOB) and 0.45 (NOB) of the aerobic
rate, which supports the 0.5 anoxic factor; their alternating reactor gave
0.15-0.25. Growth rises at short sludge ages (Munz et al.'s literature summary:
AOB 1.0 at 10 d, 0.5 at 20 d), so Munz et al.'s high values reflect their 2-5 d.
**Growth temperature dependence (read 2026-11-27).** Kaelin et al. (2009)
measured net growth on municipal pilot sludge between 5 and 25 C: AOB
exp(0.120 (T - 20)), NOB exp(0.078 (T - 20)), both 0.47 1/d at 20 C, so AOB
outgrow NOB when warm; their pilot lost NOB in summer (effluent nitrite 1.97 g
N/m3 at 20 C, continuous aeration). Hellinga et al. (1998, 1999) use Hunik's
activation energies, 65 kJ/mol (AOB) and 45 (NOB), theta about 1.095 and
1.065 near 20 C, and state NOB grow faster at 16 C. Applying Kaelin's 1.127 to
growth alone, beside Friedrich's weak decay theta, washed the AOB out of BSM1
at 15 C (a 300-day run: ammonium 30 g N/m3); Kaelin's theta is of net growth.
So growth theta is fitted (least squares in log, 10-25 C) to make growth
minus decay follow Kaelin: AOB 1.104 (6% worst error), NOB 1.075 (0.6%);
NOB outgrow AOB below about 19 C. The earlier choices, AOB 1.072 (WERF) and
NOB 1.11 (Mehrani et al. 2021), had the order reversed. On BSM1 at 15 C the
fitted pair left 17.4 g N/m3 of ammonium (Hunik's pair 14.3; AOB 1.072,
7.84); after decisions 21-26 and the influent's XI nitrogen it leaves 15.91
(`examples/plantwide/bsm1`).

**SHARON (Hellinga et al. 1998).** Lab CSTR without sludge retention, 35 C,
1.5 d residence, 80 min aerobic / 40 min anoxic with methanol; centrate with
1000 g NH4-N/m3, HCO3/N 1.1 mol/mol, pH 8.1-8.4: NOB washed out and the
nitrite route held for two years, 80-85% conversion. Hellinga et al. found no
ammonia inhibition of AOB up to 6000 g NH4-N/m3 at pH 7 and 40 C (70 g
NH3-N/m3 by Hellinga et al. 1999's conversion; Anthonisen et al.'s
equilibrium gives about 95) and model AOB with FNA inhibition only (0.2 g HNO2-N/m3). With
ASMN's free-ammonia inhibition of AOB (1.0 g N/m3) the level loses AOB and
NOB in that reactor at 35 C (fixed pH 7.4, continuous aeration); without it,
AOB stay and NOB wash out (nitrite 569, ammonium 401 g N/m3), and at 20 C both
wash out. The AOB inhibition constant was the owner's decision (2026-11-28):
no free-ammonia inhibition of AOB and Hellinga et al.'s 0.2 for free nitrous
acid. `examples/plantwide/sharon` runs the reactor. It is not a test
(decision 26): at kLa 500 the 35 C reactor keeps its NOB and makes nitrate,
and at 20 C the AOB's net growth (0.73 1/d) exceeds the dilution rate (0.67),
so both outcomes come from oxygen limitation, not from the alkalinity limit
that sets Hellinga et al.'s result; a fixed-pH level cannot represent that.

Temperature (NOB): Blackburne et al.'s Nitrospira activity 0.44 e^(0.055 (T - 15))
(theta 1.057, 15-30 C, enriched culture, short-term) against Mehrani et al.'s
1.11 for both groups on full-scale sludge between 12 and 20 C; the latter is
the range that matters here. Park et al.'s growth rate (0.69 1/d) is inferred
from respirometry through a yield (0.14) that their own SI shows is 5-7 times
the recalculated pure-culture yields, so it is not used. Mehrani et al.'s
calibrated growth rates (AOB 0.57, NOB 0.11, apparently at 12 C, with
comammox in the model and decay fixed) are not used either.

**Anammox** (Hao et al. 2002, Table AIII, 30 C; the table cites Strous et al.
1998, who report 0.065 1/d at 32-33 C, as Hao et al.'s text does): max
growth 0.072 1/d, decay 0.003 1/d, both with theta 1.0994 (70 kJ/mol between
20 and 30 C; 0.028 1/d at 20 C, Hao et al. quote 0.03), ammonium 0.07 and
nitrite 0.05 g N/m3, oxygen inhibition 0.01 g/m3. Stoichiometry: Strous et
al.'s 1.32 NO2 and 0.26 NO3 per NH4, the ammonium and N2 from the COD and N
balances. Autotroph decay is x0.5 with nitrite or nitrate (Hao et al., after
Koch et al. 2000); without either, AOB and NOB x`eta_b_AN_AUT` 0.15 and
anammox x`eta_b_AN_AMX` 0.25 (decision 31).

**ASMN's four-step denitrification**, for the N2O level. Each step is
heterotroph growth `muH etag_i S/(KS_i + S) KOH/(KOH + SO) ...` (KOH 0.1,
KS 20, KS5 40 g COD/m3), all at anoxic yield `etaY YH` (0.9 x 0.6):

| step | etag | acceptor term | NO inhibition |
|---|---|---|---|
| R2 NO3 to NO2 | 0.28 | `SNO3/(0.2 + SNO3)` | none |
| R3 NO2 to NO | 0.16 | `SNO2/(0.2 + SNO2)` | `0.5/(0.5 + SNO)` |
| R4 NO to N2O | 0.35 | `SNO/(0.05 + SNO + SNO^2/0.3)` | self (Haldane, 0.3) |
| R5 N2O to N2 | 0.35 | `SN2O/(0.05 + SN2O)` | `0.075/(0.075 + SNO)` |

Nitrite does not inhibit any step (ASMN departs from von Schulthess et al.
here); NO inhibits its own and the neighbouring reductions. Alkalinity is
made in the nitrite-to-NO step. ASMN also has assimilative nitrate reduction
(R6, R7), not needed while ammonium is present.

**Built (2026-11-27).** `_make_plantwide_nitrite.py` writes 35 species, 88
reactions (since decision 23): 11 inherited nitrate-reducing processes (3
heterotroph, 8 PAO) each become a pair; COD, N, C and P close in every reaction and the units
check is clean. Checked (`tests/integration/test_plantwide_nitrite.py`,
`tests/validation/test_plantwide_nitrite_bsm1.py`):

- without nitrite every shared process runs at the bio-P level's rate, each
  pair's first step at 0.35 of it, the second steps idle;
- the AOB and NOB rates equal the forms above written out by hand, at 20 C /
  pH 7 and 15 C / pH 7.8; anammox equals Hao et al.'s at 30 and 20 C;
- anammox: 1.32 NO2 and 0.26 NO3 per NH4, N2 1.02 (Strous);
- on BSM1, tank 5 (g N/m3): at 20 C ammonium 2.41, nitrite 0.09, nitrate
  12.97; at 15 C 15.91, 0.28 and 5.93 (after decisions 21-26 and the
  influent's XI nitrogen, 2026-11-29; before it, 1.44, 0.07 and 12.15 at
  20 C). The heterotroph nitrite half-saturation 0.05 (Latimer et al. 2009;
  ASMN's 0.2 left 13.21 nitrate at 20 C and 0.61 nitrite in anoxic tank 2). With ASMN's NOB oxygen half-saturation (1.2) instead, nitrite 6.22 (5.40 before decisions 21-26, 3.23 before the influent's XI nitrogen) at
  20 C and NOB washout at 15 C. The published BSM1 steady state (ASM1, 15 C)
  is 1.73 ammonium and 10.42 nitrate; it is ASM1's output with agreed
  parameters, a reference between models, not data, and its nitrifier decay
  (0.05 1/d at 15 C) is a third of the measured rates. N, P and COD close over
  the plant with the stripped gases counted.

## Every new case starts with a trace of the anaerobic groups (owner, 2026-12-25)

A new plant-wide case starts with 0.01 g COD/m3 of each anaerobic group (`XPRO`,
`XAC`, `XH2M`) in every reactor. The trace goes in the starting state, not in the
influent, which would feed the group for ever. Cases recorded before this keep the
starts they have.

A group that is at zero and that the influent does not bring can never appear, so a
steady state without it says nothing about whether it would grow. The recorded cases
at Hardenberg and Holten, on BSM1 and on the A2O start with none of the three. The
core's fermentation makes hydrogen, and `XH2M` lives on it wherever the air does not
strip it. BSM2 is not affected: its digester starts with all three.

*Post hoc*, each recorded case again with the trace (inert solids at 0.02 g N/g COD;
no recorded result changes):

| | `XH2M` at the end, g COD/m3 | What moves |
|---|---|---|
| Hardenberg, bio-P | 20 to 25 in the tanks, 43 in the sludge blanket | counted quantities by at most 1.7 %, no class in the main case; effluent PO4 0.52 to 0.45 g P/m3 |
| A2O, bio-P | 28 | last tank's PO4 0.127 to 0.109 g P/m3, NO3 9.59 to 9.56 g N/m3; dissolved hydrogen 17 to 0.004 g COD/m3 |
| BSM1, core | dies out | nothing |

- `XPRO` and `XAC` die out in all three. Holten was not run with this trace; with 1 g
  COD/m3 of `XH2M` no class changed there (*Why neither plant is described*).
- **The recorded A2O case holds only without methanogens.** `build_a2o` strips no
  gas, so without them 17 g COD/m3 of hydrogen stays dissolved, which is not
  realistic.
- Each case builds its own start, so there is no shared constant for the trace. If a
  shared helper comes to build starts, the value belongs there.
- `ImplicitEuler` (`tests/validation/plant_steady.py`) holds a group at zero only
  below 1e-20 in every reactor, so it does not drop the trace.

## Structure: a linear `extends:` chain

```
plantwide_core       heterotrophs, one-step nitrification, hydrolysis,
                     fermentation, methanogenesis; COD and N
 └ plantwide_bio_p   + phosphate, polyphosphate-accumulating organisms, P contents
    └ plantwide_nitrite  + nitrite as an intermediate (AOB / NOB), two-step
                         denitrification, anammox
       └ plantwide_chem  + pH by speciation, cations, mineral precipitation,
                           iron-based chemical P removal, gas stripping
```

Model names are placeholders. The chain uses only what `schema/inheritance.py`
already supports: new species and reactions are appended, an existing reaction
changes only the fields a level gives, and `remove:` drops what a level
replaces (`plantwide_nitrite` removes the one-step nitrifier and `SNO3`'s role
as the only oxidized nitrogen).

**Why not several bases, or a new composition mechanism.** The blocks are not
additive: adding phosphate puts a P coefficient and a P-limitation term into
every existing growth process; adding nitrite adds new denitrification
reactions and changes the existing ones; adding pH puts an inhibition term on
every organism group. A module would have to edit the others, so merging
several bases would make the result depend on merge order and need a resolver
for shared species. A single chain keeps each level's change reviewable as one
concept and needs no format change.

### Cross-cutting terms as named expressions

The core defines the factors that later levels widen, once, in `expressions:`,
and every rate refers to them by name. A level then overrides one expression
instead of editing every rate. Proposed names:

| Expression | Core definition | Widened by |
|---|---|---|
| `nutrient_limit` | ammonium saturation | `plantwide_bio_p`: × phosphate saturation |
| `aerobic`, `anoxic`, `anaerobic` | O₂ / NO₃ switching | `plantwide_nitrite`: NO₂ + NO₃ |
| `ph_inhibition_<group>` | `1` | `plantwide_chem`: pH inhibition from the speciated pH |
| `nh3_inhibition_<group>` | from total ammonium | `plantwide_chem`: from free NH₃ |

### Closure species (deferred format decision)

Even with `auto`, adding phosphate means writing `SPO4: auto` into every
existing reaction's stoichiometry. A model-level declaration of which species
closes each balance (`closure: {N: SNH4, P: SPO4}`) would make that one line. It
is a model-format change, so it is **not** proposed yet: write
`plantwide_bio_p` by hand first, count how many of its edits are this
bookkeeping alone, and decide from that.

*Counted (2026-11-26):* `plantwide_bio_p` overrides all 16 core reactions
only to add `SPO4: auto` (10 of them also extend `conserved_for`) and 10 core
species only to add a P content; its 67 new reactions carry 201 `auto`
entries. A generator writes all of it from the core file, so the bookkeeping
costs nothing at this level. Recommendation: keep deferring the closure
declaration until a hand-written level (`plantwide_nitrite`, which adds
`SNO2` to every N-carrying reaction) shows the cost, and decide then.

## Proposed state set

Names follow ASM2d where ASM2d has the concept, so the models read naturally to
anyone who knows the IWA family.

**Core**

| Group | Species |
|---|---|
| Organics | `SF` fermentable substrate, `SA` acetate, `SPRO` propionate, `SI` soluble inert, `XS` slowly biodegradable, `XI` particulate inert |
| Biomass | `XH` heterotrophs (also the fermenters), `XAUT` nitrifiers, `XPRO` propionate oxidizers, `XAC` acetoclastic methanogens, `XH2M` hydrogenotrophic methanogens |
| Dissolved | `SO2`, `SNH4`, `SNO3`, `SN2`, `SH2`, `SCH4`, `SIC` (total inorganic carbon, g C/m³) |
| Not in the model | inorganic suspended solids (for TSS); the gas phase belongs to the units (see *Gas phase*) |

**`plantwide_bio_p` adds** `SPO4`, the PAOs `XPAO` with `XPP`, `XGLY_PAO` and
two PHA pools by origin `XPHA_PAO_AC`, `XPHA_PAO_PR` (decision 10), and two
GAO groups with the same three pools each: Competibacter `XGAOC` and
Alphaproteobacteria `XGAOA` (decision 8). 32 states.

**`plantwide_nitrite` replaces** `XAUT` with `XAOB`, `XNOB` and adds `SNO2`,
`XAMX`. 35 states.

**`plantwide_chem` adds** `SCa`, `SMg`, `SK`, lumped strong cations / anions,
`SFe3` / `SFe2` and the iron and mineral solids (calcite, struvite, a calcium
phosphate, iron phosphate / hydroxide), plus `G_NH3`.

## Processes and sources by level

### `plantwide_core`

| Processes | Primary source |
|---|---|
| Hydrolysis of `XS` by heterotrophs (aerobic, anoxic, and without O₂ and NO₃ at `etafe` 0.4), heterotroph growth on `SF` and `SA` (O₂, NO₃), nitrification | ASM2d (Henze et al., 1999) |
| First-order hydrolysis of `XS` without O₂ and NO₃, independent of the heterotrophs (decision 22) | Siegrist et al. (2002), Table 3 |
| Decay of every group by death-regeneration (heterotrophs and nitrifiers with ASM2d's `fXI` = 0.1); without O₂ and NO₃ heterotrophs at `eta_b_AN` = 0.25 and nitrifiers at `eta_b_AN_AUT` = 0.15 of the rate | ASM2d; the 0.15 from Siegrist et al. (1999), the 0.25 our choice (decision 31) |
| Fermentation as heterotroph growth without O₂ and NO₃, in every unit (decision 16) | Barker & Dold (1997), structure and kinetics (decision 24); Hauduc et al. (2013) |
| Fermentation products: acetate, propionate, hydrogen | split of Siegrist et al. (2002), Table 2 |
| Propionate oxidation, acetoclastic and hydrogenotrophic methanogenesis, their H₂ and NH₃ inhibition | ADM1 (Batstone et al., 2002; BSM2 values), temperature dependence of Siegrist et al. (2002) |
| Carbon contents of the organic components | Siegrist et al. (2002), Table 2 |

**Reconciliation choices this level makes:**
- ADM1's carbohydrate, protein and lipid pools and its sugar, amino acid, LCFA,
  butyrate and valerate degraders collapse into `XS` → `SF` →
  `SA` + `SPRO` + `SH2`; butyrate and valerate are dropped as minor (Siegrist et
  al., 2002; Sötemann et al., 2005).
- Anaerobic growth stops under oxygen and nitrate through inhibition terms with
  ASM2d's anaerobic-switch constants. No source gives these for this kind of
  model, so the parameters carry wide priors and say so.
- Fermentation is heterotroph growth here (decision 16) and a transformation
  without growth in ASM2d, so anaerobic zones differ from `asm2d`; the
  equivalence with `asm2d` holds under aerobic and anoxic
  conditions (and against `asm2d` with its fermentation switched off).
- Particulate organics the activated-sludge models treat as unbiodegradable
  stay largely unbiodegradable in a digester (Ikumi et al., 2014), so `XI` is
  inert in every unit and the first version has no anaerobic conversion of
  inert material.

### `plantwide_bio_p`

| Processes | Primary source |
|---|---|
| PAO: anaerobic VFA uptake into PHA with P release and glycogen use, polyphosphate and glycogen storage, growth on PHA (aerobic, anoxic), maintenance, decay of the cell and its pools | TU Delft metabolic model (Meijer et al., 2001), as in the shipped `asm2d_tud`; rates and temperature dependence of López-Vázquez et al. (2009), Appendices 5-6 |
| Storage capped by the PHA the population oxidizes (decision 21) | Zeng et al. (2003a), Eq. 24-25 |
| GAO (Competibacter, Alphaproteobacteria): anaerobic VFA uptake into PHA from glycogen, glycogen storage and growth on PHA (aerobic only, decision 23), maintenance, decay; acetate / propionate, temperature and pH effects on the competition | López-Vázquez et al. (2009), Appendices 1, 5, 6; Zeng et al. (2003a) |
| P release in the sludge line | checked against Solon et al. (2017) |

### `plantwide_nitrite`

| Processes | Primary source |
|---|---|
| AOB and NOB growth on ammonium / nitrite, decay | Jones et al. (2005); Hiatt & Grady (2008); Mannucci et al. (2020); Daebel et al. (2007); Mehrani et al. (2021); Friedrich et al. (2017); growth thetas fitted to Kaelin et al. (2009) |
| FNA inhibition of AOB (no FA inhibition); FA and FNA inhibition of NOB | Hellinga et al. (1998, 1999); Hiatt & Grady (2008); Anthonisen et al. (1976) |
| Two-step denitrification by heterotrophs and PAOs, nitrite half-saturation | Hiatt & Grady (2008); Latimer et al. (2009) |
| Anammox growth and decay | Hao et al. (2002); Strous et al. (1998, 1999) |

### `plantwide_chem`

| Processes | Primary source |
|---|---|
| pH and ion speciation, activity correction | Batstone et al. (2012); Flores-Alsina et al. (2015); the existing `speciation:` block |
| Mineral precipitation (calcite, struvite, calcium phosphate) | Kazadi Mbamba et al. (2015a, 2015b); the existing `precipitation:` block |
| Iron-based chemical P removal | either the saturation-index approach already in `asm2d_chemp`, or surface complexation (Smith et al., 2008; Hauduc et al., 2015) — open decision |
| CO₂ and NH₃ stripping | standard two-film gas transfer |

## Gas phase (owner, 2026-11-24)

The model carries no gas phase; the unit owns it (the method of Lizarralde et
al., 2015: the biochemical model is unchanged in the aqueous phase, and each
gas phase has its own balance in the unit).

- **The model declares its dissolved gases** in a `gases:` block, mapping each
  species onto a gas of a built-in library (`core/gases.py`) with the
  `molar_mass` that converts it to mol/L, and, for inorganic carbon, the
  `volatile_fraction` that transfers (H2CO3*). Any library value can be
  overridden per entry.
- **Library values.** Henry's-law solubility at 25 C and its temperature
  dependence: the first evaluated-review entries of Sander (2023), Burkholder
  et al. (2019) for O2, N2, CO2, CH4 and Fernandez-Prini et al. (2003) for H2.
  For CH4, CO2 and H2 these agree with BSM2's within a few percent. Diffusivity
  in water at 25 C: CRC Handbook, "Diffusion of gases in water". Transfer
  coefficient relative to oxygen: `(D / D_O2) ** 0.5`; CO2 gives 0.888, within
  the 0.88-0.92 Lizarralde et al. measured. NH3 is left for the chemistry
  level: its transfer is partly gas-film limited.
- **Units supply the gas side.** An aerated tank transfers every declared gas at
  its ratio times kLa_O2 toward its saturation in air at the tank temperature;
  an unaerated tank optionally by a surface kLa; the digester owns one
  headspace state per declared gas, held as a concentration in the gas volume
  as in BSM2, with one kLa for all gases and the BSM2 pressure-driven outflow.
- **Order:** the `gases:` block and library (done), the digester headspace
  (`HeadspaceDigesterUnit`, done: equal to ADM1's BSM2 headspace when given
  BSM2's constants; the plant-wide core's 20 d digester vents 64% CH4 / 36%
  CO2 and closes its COD and N balances; `plant.digester_gas` reports it,
  through `BiogasHeadspaceUnit`), then aeration
  (`Aeration(stripped="model")`, done: dry air at one atmosphere, `air=` to
  change it; oxygen keeps `do_sat`; the surface kLa of an unaerated tank is
  an `Aeration(kla=...)`, zero unless given).

## Engine and plant work the model needs

1. **Gas-phase species** (done): a model declares its dissolved gases in a
   `gases:` block and the unit owns the gas phase (*Gas phase* above).
2. **Gas transfer in aerated units** (done): `Aeration(stripped="model")`
   strips every gas the model declares.
3. **The digester unit** (done): `HeadspaceDigesterUnit` runs the g/m³ core.
4. **Performance.** The unified model is larger in every unit than the model it
   replaces there. Measure the right-hand side, the coloured Jacobian and a
   BSM2-sized dynamic and steady solve at each level before optimizing
   anything.

## Validation plan

- **Per reaction:** `check_conservation()` for COD, N and P (and charge at the
  chemistry level) passes on every reaction, as a unit test.
- **Per level, against its sources:**
  - core aerobic / anoxic reaction terms against `asm2d` with fermentation
    switched off (done: equal to 1e-6), then on a BSM1-type flowsheet (done,
    2026-11-26: the steady states agree to six figures with the processes the
    models do not share switched off and ASM2d's positivity limiter off; see
    *The core on BSM1*);
  - core digestion against `adm1` on the BSM2 digester feed: methane
    production, VS destruction, effluent ammonium (done; see *Digester
    states against ADM1*);
  - bio-P against `asm2d` / `asm2d_tud` on an A2O flowsheet (`asm2d` done,
    `examples/plantwide/a2o`; `asm2d_tud` not yet), and against measurements at
    WWTP Hardenberg and WWTP Holten (done, 2026-12-24: it describes neither; see
    *The bio-P level at two full-scale plants*);
  - nitrite and anammox against `asm3_2step` / `asm3_2step_anammox` batch
    cases;
  - pH and precipitation against the existing speciation and precipitation
    models' validation cases.
- **Plant-wide study:** BSM2 simulated twice — ASM1 / ADM1 with interfaces, and
  the unified model — comparing effluent quality, sludge production, biogas,
  the COD / N / P error the interfaces introduce, and the computational cost
  (done, 2026-12-24; see *BSM2 on the core against BSM2 as shipped*).
  The Fisher and profile tools then show which of the unified model's
  parameters plant data can identify.

## Open decisions (the owner's)

1. **Bio-P populations.** Settled: metabolic PAOs and separate GAOs
   (decision 8).
2. **Who ferments.** Settled: the heterotrophs (decision 16).
3. **Heterotroph anaerobic hydrolysis factor.** Settled: ASM2d's 0.4, beside
   a first-order hydrolysis at 0.25 1/d (decision 22, replacing the fitted
   0.15 and 0.144 of decisions 6 and 16).
4. **Iron chemistry.** Saturation-index precipitation (already in the
   repository) or surface complexation. Recommendation: start with the
   existing approach; add surface complexation as its own level if aged-iron
   and P-desorption behaviour is needed.
5. **Gas-phase species in the model format.** Settled: the `gases:` block.
6. **The closure declaration.** Deferred (decision 20): the levels are
   generated.
7. **Shipped or example.** Recommendation: keep the levels out of the shipped
   catalogue until the plant-wide study is done, then ship them with a catalogue
   entry. The study is done (2026-12-24) and found no defect; it reports and does
   not recommend, so the decision is open.

## References

DOIs were found from publisher, PubMed and repository records; three entries
have no DOI that could be confirmed and are marked. Check each against the
paper itself before citing it in a model file.

- Anthonisen, A.C., Loehr, R.C., Prakasam, T.B.S. & Srinath, E.G. (1976).
  Inhibition of nitrification by ammonia and nitrous acid. *J. Water Pollut.
  Control Fed.* 48(5), 835–852 (no DOI).
- Blackburne, R., Vadivelu, V.M., Yuan, Z. & Keller, J. (2007). Kinetic
  `characterisation` of an enriched Nitrospira culture with comparison to
  Nitrobacter. *Water Res.* 41(14), 3033–3042. doi:10.1016/j.watres.2007.01.043
- Barat, R. et al. (2013). Biological Nutrient Removal Model No. 2 (BNRM2): a
  general model for wastewater treatment plants. *Water Sci. Technol.* 67(7).
  https://doi.org/10.2166/wst.2013.004
- Barker, P.S. & Dold, P.L. (1997). General model for biological nutrient
  removal activated-sludge systems: model presentation. *Water Environ. Res.*
  69(5), 969–984. DOI not confirmed; the companion paper (model application,
  985–991) is https://doi.org/10.2175/106143097X125678.
- Batstone, D.J. et al. (2002). *Anaerobic Digestion Model No. 1 (ADM1).* IWA
  Scientific and Technical Report No. 13. ISBN 1 900222 78 7; no DOI
  confirmed.
- Batstone, D.J. et al. (2012). Towards a generalized physicochemical framework.
  *Water Sci. Technol.* 66(6), 1147–1161.
  https://doi.org/10.2166/wst.2012.300
- Daebel, H., Manser, R. & Gujer, W. (2007). Exploring temporal variations of
  oxygen saturation constants of nitrifying bacteria. *Water Res.* 41(5),
  1094–1102. doi:10.1016/j.watres.2006.11.011
- Flores-Alsina, X. et al. (2015). A plant-wide aqueous phase chemistry module
  describing pH variations and ion speciation/pairing in wastewater treatment
  process models. *Water Res.* 85, 255–265.
  https://doi.org/10.1016/j.watres.2015.07.014
- Friedrich, M., Jimenez, J., Pruden, A., Miller, J.H., Metch, J. & Takács, I.
  (2017). Rethinking growth and decay kinetics in activated sludge – towards a
  new adaptive kinetics approach. *Water Sci. Technol.* 75(3), 501–506.
  doi:10.2166/wst.2016.439
- Hao, X., Heijnen, J.J. & van Loosdrecht, M.C.M. (2002). Sensitivity analysis
  of a biofilm model describing a one-stage completely autotrophic nitrogen
  removal (CANON) process. *Biotechnol. Bioeng.* 77(3), 266–277.
  doi:10.1002/bit.10105
- Hauduc, H. et al. (2015). A dynamic physicochemical model for chemical
  phosphorus removal. *Water Res.* 73, 157–170.
  https://doi.org/10.1016/j.watres.2014.12.053
- Henze, M. et al. (1999). Activated Sludge Model No. 2d, ASM2d. *Water Sci.
  Technol.* 39(1), 165–182. https://doi.org/10.1016/S0273-1223(98)00829-4
- Hellinga, C., Schellen, A.A.J.C., Mulder, J.W., van Loosdrecht, M.C.M. &
  Heijnen, J.J. (1998). The SHARON process: an innovative method for nitrogen
  removal from ammonium-rich waste water. *Water Sci. Technol.* 37(9), 135–142.
  doi:10.1016/S0273-1223(98)00281-9
- Hellinga, C., van Loosdrecht, M.C.M. & Heijnen, J.J. (1999). Model based
  design of a novel process for nitrogen removal from concentrated flows.
  *Math. Comput. Model. Dyn. Syst.* 5(4), 351–371.
- Hiatt, W.C. & Grady, C.P.L. (2008). An updated process model for carbon
  oxidation, nitrification, and denitrification. *Water Environ. Res.* 80(11),
  2145–2156. https://doi.org/10.2175/106143008X304776
- Ikumi, D.S. (2011). *The development of a three phase plant-wide
  mathematical model for sewage treatment.* PhD thesis, University of Cape
  Town.
- Ikumi, D.S., Harding, T.H. & Ekama, G.A. (2014). Biodegradability of
  wastewater and activated sludge organics in anaerobic digestion. *Water Res.*
  56, 267–279. https://doi.org/10.1016/j.watres.2014.02.008
- Insel, G. et al. (2022). A comprehensive evaluation of process kinetics: a
  plant-wide approach for nutrient removal and biogas production. *Water Res.*
  118410. https://doi.org/10.1016/j.watres.2022.118410
- Jones, R.M., Bye, C.M. & Dold, P.L. (2005). Nitrification parameter
  measurement for plant design: experience and experimental issues with new
  methods. *Water Sci. Technol.* 52(10–11), 461–468. doi:10.2166/wst.2005.0724
- Kaelin, D. et al. (2009). Extension of ASM3 for two-step nitrification and
  denitrification and its calibration and validation with batch tests and
  pilot scale data. *Water Res.* 43(6), 1680–1692.
  https://doi.org/10.1016/j.watres.2008.12.039
- Kazadi Mbamba, C., Batstone, D.J., Flores-Alsina, X. & Tait, S. (2015a). A
  `generalised` chemical precipitation modelling approach in wastewater treatment
  applied to calcite. *Water Res.* 68, 342–353.
  https://doi.org/10.1016/j.watres.2014.10.011
- Kazadi Mbamba, C., Tait, S., Flores-Alsina, X. & Batstone, D.J. (2015b). A
  systematic study of multiple minerals precipitation modelling in wastewater
  treatment. *Water Res.* 85, 359–370.
  https://doi.org/10.1016/j.watres.2015.08.041
- Koch, G., Kühni, M., Gujer, W. & Siegrist, H. (2000). Calibration and
  validation of Activated Sludge Model No. 3 for Swiss municipal wastewater.
  *Water Res.* 34(14), 3580–3590. https://doi.org/10.1016/S0043-1354(00)00105-6
- Latimer, R.J., Pitt, P., Dold, P., Takács, I. & Lynch, T.J. (2009). Kinetic
  parameters for modeling two-step nitrification and denitrification: a case
  study. *Water Sci. Technol.* 59(4), 631–638. doi:10.2166/wst.2009.593
- Law, Y. et al. (2019). High dissolved oxygen selection against Nitrospira
  sublineage I in full-scale activated sludge. *Environ. Sci. Technol.* 53(14),
  8157–8166. doi:10.1021/acs.est.9b00955
- Liu, W., Chen, W., Yang, D. & Shen, Y. (2019). Functional and compositional
  characteristics of nitrifiers reveal the failure of achieving mainstream
  nitritation under limited oxygen or ammonia conditions. *Bioresour.
  Technol.* 275, 272–279. doi:10.1016/j.biortech.2018.12.065
- López-Vázquez, C.M. et al. (2009). Modeling the PAO–GAO competition: effects
  of carbon source, pH and temperature. *Water Res.* 43(2), 450–462.
  https://doi.org/10.1016/j.watres.2008.10.032
- Lizarralde, I. et al. (2015). A new general methodology for incorporating
  physico-chemical transformations into multi-phase wastewater treatment
  process models. *Water Res.* 74, 239–256.
  https://doi.org/10.1016/j.watres.2015.01.031
- Makinia, J., Rosenwinkel, K.-H. & Spering, V. (2005). Long-term simulation of
  the activated sludge process at the Hanover-Gümmerwald pilot WWTP. *Water Res.*
  39(8), 1489–1502. https://doi.org/10.1016/j.watres.2005.01.023
- Mehrani, M.-J., Lu, X., Kowal, P., Sobotka, D. & Makinia, J. (2021).
  Incorporation of the complete ammonia oxidation (comammox) process for
  modeling nitrification in suspended growth wastewater treatment systems.
  *J. Environ. Manage.* 297, 113223. doi:10.1016/j.jenvman.2021.113223
- Mannucci, A. et al. (2020). Ammonia oxidizing bacteria (AOB) kinetic
  parameters estimated using the actual maximum ammonia oxidation rate. *Int.
  Biodeterior. Biodegrad.* 147, 104876. doi:10.1016/j.ibiod.2019.104876
- Meijer, S.C.F., van Loosdrecht, M.C.M. & Heijnen, J.J. (2001). Metabolic
  modelling of full-scale biological nitrogen and phosphorus removing WWTP's.
  *Water Res.* 35(11), 2711–2723.
  https://doi.org/10.1016/S0043-1354(00)00567-4
- Munz, G., Lubello, C. & Oleszkiewicz, J.A. (2011). Factors affecting the
  growth rates of ammonium and nitrite oxidizing bacteria. *Chemosphere* 83(5),
  720–725. doi:10.1016/j.chemosphere.2011.01.058
- Nopens, I. et al. (2009). An ASM/ADM model interface for dynamic plant-wide
  simulation. *Water Res.* 43(7), 1913–1923.
  https://doi.org/10.1016/j.watres.2009.01.012
- Ozyildiz, G. et al. (2023). Restructuring anaerobic hydrolysis kinetics in
  plant-wide models for accurate prediction of biogas production. *Water Res.*
  120620. https://doi.org/10.1016/j.watres.2023.120620
- Sander, R. (2023). Compilation of Henry's law constants (version 5.0.0) for
  water as solvent. *Atmos. Chem. Phys.* 23, 10901–12440.
  https://doi.org/10.5194/acp-23-10901-2023
- Petersen, B., Gernaey, K., Henze, M. & Vanrolleghem, P.A. (2002). Evaluation of
  an ASM1 model calibration procedure on a municipal–industrial wastewater
  treatment plant. *J. Hydroinformatics* 4(1), 15–38.
- Picioreanu, C., Pérez, J. & van Loosdrecht, M.C.M. (2016). Impact of cell
  cluster size on apparent half-saturation coefficients for oxygen in
  nitrifying sludge and biofilms. *Water Res.* 106, 371–382.
  doi:10.1016/j.watres.2016.10.017
- Seco, A., Ribes, J., Serralta, J. & Ferrer, J. (2004). Biological nutrient
  removal model No.1 (BNRM1). *Water Sci. Technol.* 50(6), 69–78.
  https://doi.org/10.2166/wst.2004.0361
- Siegrist, H. et al. (2002). Mathematical model for meso- and thermophilic
  anaerobic sewage sludge digestion. *Environ. Sci. Technol.* 36(5), 1113–1123.
  https://doi.org/10.1021/es010139p
- Smith, S. et al. (2008). Phosphate complexation model and its implications
  for chemical phosphorus removal. *Water Environ. Res.* 80(5), 428–438.
  https://doi.org/10.1002/j.1554-7531.2008.tb00349.x
- Solon, K. et al. (2017). Plant-wide modelling of phosphorus transformations in
  wastewater treatment systems: impacts of control and operational strategies.
  *Water Res.* 113, 97–110. https://doi.org/10.1016/j.watres.2017.02.007
- Sötemann, S.W. et al. (2005). Integrated chemical, physical and biological
  processes modelling. Part 2: Anaerobic digestion of sewage sludges. *Water SA*
  31(4), 545–568. No DOI confirmed; open access at
  https://ajol.info/index.php/wsa/article/view/5145
- Strous, M., Heijnen, J.J., Kuenen, J.G. & Jetten, M.S.M. (1998). The
  sequencing batch reactor as a powerful tool for the study of slowly growing
  anaerobic ammonium-oxidizing microorganisms. *Appl. Microbiol. Biotechnol.*
  50(5), 589–596. https://doi.org/10.1007/s002530051340
- Strous, M., Kuenen, J.G. & Jetten, M.S.M. (1999). Key physiology of anaerobic
  ammonium oxidation. *Appl. Environ. Microbiol.* 65(7), 3248–3250.
  https://doi.org/10.1128/aem.65.7.3248-3250.1999
- Varga, E., Hauduc, H. et al. (2018). Recent advances in bio-P modelling – a
  new approach verified by full-scale observations. *Water Sci. Technol.*
  78(10), 2119–2130. Separate PAO and GAO populations (see *What the bio-P
  and acidogen sources give*), not one switching population as this note
  said earlier.
- Park, M.-R., Park, H. & Chandran, K. (2017). Molecular and kinetic
  characterization of planktonic Nitrospira spp. selectively enriched from
  activated sludge. *Environ. Sci. Technol.* 51(5), 2720–2728.
  doi:10.1021/acs.est.6b05184
- Ribes, J., Ferrer, J., Bouzas, A. & Seco, A. (2002). Modelling of an
  activated primary settling tank including the fermentation process and VFA
  elutriation. *Environ. Technol.* 23(10), 1147–1156. No DOI confirmed.
- van Veldhuizen, H.M., van Loosdrecht, M.C.M. & Heijnen, J.J. (1999).
  Modelling biological phosphorus and nitrogen removal in a full scale
  activated sludge process. *Water Res.* 33(16), 3459–3468.
  https://doi.org/10.1016/S0043-1354(99)00064-0
  https://doi.org/10.2166/wst.2018.490 (also presented at WRRmod 2018).
