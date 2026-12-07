# Plant: measurements moved out of the rule

Moved from `.claude/rules/plant.md` on 2026-11-23 during the #824 condensing.

## Vectorized stream reconstruction

`Plant.stream` / `plant.outputs_at` reconstruct the inter-unit streams from the
saved states (the plant integrates unit states only). The whole output sweep is
reconstructed in one `jax.vmap` pass over the saved times, each time's
`_resolve_streams` sweep batched into one XLA program, instead of a Python loop
of per-step sweeps. Measured effect: evaluating a 609-day hourly BSM2 dynamic run
dropped from about 20 minutes to a few seconds. `evaluate_bsm2`'s
digester-feed-temperature and closed-loop kLa histories are vmapped the same way.

## Primary clarifier inflow filter (`t_m`)

`PrimaryClarifier` with `t_m > 0` computes its HRT from a first-order filtered
inflow (one trailing state seeded at `initial_flow`) while the flow split stays
on the instantaneous inflow; `build_bsm2` sets `t_m = 0.125 d`,
`initial_flow = Q_ref`. On the 609-day BSM2 dynamic influent, running without
the filter put the average effluent S_NH 2.8% above the MATLAB benchmark
implementation; with the filter the gap was 0.1% (#646).

## JAX's persistent compilation cache and Diffrax solves

Moved from `.claude/rules/integration.md` on 2026-12-02: an earlier trial
found that neither an ASM1 reactor solve nor the BSM2 plant solve reused
anything across processes. **Re-measured on 2026-12-07 and no longer true**:
with every program admitted (`jax_persistent_cache_min_compile_time_secs` 0),
a second process running a plant test hit the cache for all 1,059 of its
compiles, the large solve programs included (`.claude/notes/test-memory-log.md`).
CI keeps the cache between runs for the fast jobs (`docs/ci.md`). Within one
process the in-process caches (`integrate/_cache.py`, the plant's
`SolveCache`) still avoid even the read.

## Per-process positivity limiter (2026-12-02)

The limiter was changed from scaling each species' net consumption to scaling
each process by its most-depleted reactant. Measured before the change:

- **Conservation, `asm2d`**, oxygen and nitrate at 0.2 of the 1e-3 threshold:
  the per-species limiter left 7.3e-4 of the COD flux and 1.2e-3 of the N flux
  unbalanced; per-process, round-off (~1e-17).
- **A2O steady state against the same plant with no limiter** (183 recorded
  values above 0.01): per-species, worst 2.3e-2 (clarifier layer 3, XPHA),
  median 6.4e-4, 67 above 1e-3; per-process, worst 3.9e-3, median 1.3e-4, 11
  above 1e-3.
- **A substrate whose normal level is below the threshold.** The plant-wide
  digester (`_digester_plant`, the model at #922's merge with a 1e-3 limiter
  added) settles with dissolved H2 at 2.4e-4 g COD/m3. Per-process throttles
  hydrogen uptake by `SH2/1e-3`, so H2 doubled (to 5.0e-4) and propionate rose
  8 % (16.8 to 18.1), the extra H2 inhibiting propionate oxidation. Such a
  species belongs in `positivity_limiter.exclude`.
- **The #921 stall** (800-day digester solve at #922's merge) is removed by
  either limiter (6-7 s against the step budget at 22 s); "most-depleted" and
  "product over reactants" factors gave identical results in every check, and
  the minimum was kept.
