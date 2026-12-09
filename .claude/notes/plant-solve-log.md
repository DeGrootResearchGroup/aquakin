# Plant solve: measurements moved out of the rule

Moved from `.claude/rules/plant-solve.md` during the #824 condensing. Accuracy
and validation measurements behind the recycle-resolution rules; the dynamic-solve
speedups went to `docs/plant_performance.md`.

## Exact affine recycle solve

- Validated as a fixed point on BSM1, the multi-model BSM2 and a
  temperature-carrying loop: residual ~1e-12.
- A recycle loop whose bare Gauss-Seidel would need thousands of passes (a
  clarifier in a high-capture stateless loop) is solved in one linear solve.

## Fixed-pass mop-up vs adaptive `recycle_tol`

- BSM2: the only iterating stream is the front mixer (influent + reject recycle),
  `rho ≈ 0.0066`, so the fixed 3 passes leave ~1e-6 residual.
- Synthetic tunable-`rho` map, error left by the fixed 3 passes: 13% at
  `rho = 0.5`, 73% at `rho = 0.9`, 97% at `rho = 0.99`. The adaptive solve reaches
  tolerance for `rho` up to 0.99, and its IFT gradient matches central finite
  differences to ~2e-10.
- Real BSM2 reject loop: the adaptive forward fixed point matches a 14-pass deep
  sweep to ~4e-15; its IFT tangent matches the deep-sweep gradient to ~6e-19.
- The adaptive default needs ~3 iterations from the affine seed on BSM (roughly
  neutral cost) and reproduces the published BSM2 / ADM1 / Takács validations
  unchanged.
- With the adaptive default, the `stable_adjoint` discrete adjoint composes with
  the recycle IFT tangent: the cached and probed `dM/dθ` gradients agree to
  ~1e-13 (float rounding, no longer bit-for-bit, since `M` is only the warm-start
  seed), and the cross-interface gradient matches finite differences to the FD
  floor.

## Cached map exactness

- Cached vs probed concentration map `M`: bit-identical RHS; the dynamic
  trajectory drifts ~1e-3 over multi-day runs from floating-point operation order
  (the cached `M` is formed once outside the integration loop), within the solver
  tolerance; validated steady states preserved.
- `stable_adjoint` with the primal / param RHS split: the gradient with respect
  to a kinetic parameter and a flow-setpoint parameter both match the per-call
  probe gradient bit-for-bit (measured before the adaptive `recycle_tol` default).
- Cached flow map `A`: RHS, Jacobian and steady state bit-identical to probing.
  On a sensitive time-varying run (dynamic BSM2) the cached and probed solves
  separate by ~9.5e-3 relative: the probe recomputes
  `A = one_pass(eye) − one_pass(0)` every step and the varying influent perturbs
  that cancellation's rounding by ~1e-16 per step, while the cache holds `A` at its
  constant value. The cached path is the cleaner of the two; the difference cannot
  amplify at a fixed point.

## Coloured vs dense Jacobian, remeasured (2026-11-26)

Behind `Plant._COLORED_MIN_STATES` (100 → 50). One plant per process,
one process at a time, on a 4-core host at load average 1–2. "Repeat" is the
faster of two repeat calls of the compiled program; "first" includes the
compile and, for coloured, the pattern build and guard. Spans from the warm
start, `rtol=1e-5, atol=1e-3`; BSM1 on the dry-weather influent, A²O and BSM2 on
their constant / dry influents, the CSTR chains (ASM1, no recycle) on a constant
feed. The gradient is the jitted `value_and_grad` of `sum(y(T)²)` w.r.t. the full
parameter vector (the discrete-adjoint `method="stable"` route); the coloured
and dense gradients agree to 10 significant figures on every plant.

| plant | states | colours | grad 1 d, repeat: dense / col (ratio) | grad first call: dense / col |
|---|---|---|---|---|
| 1 ASM1 CSTR | 13 | 8 | 0.07 / 0.07 s (1.00) | 6.9 / 21.0 s |
| 2-CSTR chain | 26 | 10 | 0.15 / 0.14 s (1.07) | 9.6 / 24.7 s |
| 4-CSTR chain | 52 | 11 | 0.39 / 0.35 s (1.11) | 17.6 / 34.9 s |
| BSM1, ideal clarifier | 65 | 14 | 3.43 / 2.25 s (1.52) | 38.4 / 69.9 s |
| 8-CSTR chain | 104 | 13 | 0.95 / 0.78 s (1.22) | 34.9 / 53.7 s |
| A²O (ASM2d), ideal clarifier | 133 | 20 | 5.91 / 3.46 s (1.71) | 125 / 179 s |
| BSM1, Takács | 145 | 15 | 9.40 / 6.82 s (1.38) | 50.0 / 102 s |
| 12-CSTR chain | 156 | 13 | 2.06 / 1.52 s (1.36) | 50.9 / 75.6 s |
| BSM2 (0.25 d span) | 188 | 66 | 7.02 s / not measured | 345 s / not measured |

| plant | fwd 1 d, repeat: dense / col | PTC repeat: dense / col | PTC first call: dense / col | PTC iterations |
|---|---|---|---|---|
| BSM1, ideal clarifier | 1.76 / 1.46 s | 0.04 / 7.31 s | 7.6 / 11.6 s | 45 / 45 |
| A²O | 2.51 / 1.95 s | 0.11 / 35.5 s | 32.5 / 49.5 s | 38 / 38 |
| BSM1, Takács | 4.83 / 2.36 s | 0.18 / 9.67 s | 8.4 / 17.0 s | 111 / 111 |
| BSM2 (fwd 0.25 d) | 3.22 / 1.81 s | 0.72 / 86.8 s (loaded host) | 70.9 / 217 s (loaded host) | 45 / 45 |

- **The backward (the gate's only subject).** Per gradient the coloured backward
  is never slower than dense: even from 26 states, 1.1× at 52 and 1.4–1.7× on
  the recycle plants from 65 states up. What it costs is a one-time 15–60 s on the
  first gradient of a plant (pattern build, guard, a larger compile), repaid after
  roughly 15–25 gradients at BSM1 size, so within any calibration. Below ~50
  states the per-gradient gain is under 10% and the one-time cost dominates,
  hence a gate of 50, below BSM1 with its ideal clarifier, which the old gate of
  100 left dense although the coloured backward is 1.5× faster there.
- **BSM2's coloured gradient was not measured:** the process was killed at the
  host's memory limit twice (16 GB shared with two other agents' JAX runs). BSM2
  is above the gate before and after the change.
- **Forward and PTC are opt-in (`colored_jacobian=True`), not gated.** The
  coloured forward is 1.2–2× faster. (These forward figures predate the fix
  that made the coloured forward keep the solve's `order`: its coloured runs
  were Kvaerno5 against a dense Kvaerno3. The next section remeasures them.) Coloured PTC is not in the compiled-solve
  cache (each call recompiles), so it loses on every call, and it reaches the
  same steady state in the same iteration count.
- **Do not measure this on a loaded host.** The same runs at load average 7–10
  (other agents' JAX processes) inflated the timings by up to 20×, unevenly
  between dense and coloured, which reverses or exaggerates the ratios: ideal
  BSM1's dense forward read 31 s per simulated day against 1.4 s coloured, its
  dense gradient 72 s against 33 s, and Takács BSM1's backward 87 s against 85
  s, where the quiet host gives 1.8 / 1.5, 3.4 / 2.3 and 9.4 / 6.8 s.

## Coloured vs dense forward solve, same method (2026-12-08)

Behind the forward gate of #1232, measured after the coloured forward was made
to keep the solve's `order` and Newton tolerances. `Plant.solve` over 14 days
from the warm start with the default `order=3` and the plant's default `atol`,
`colored_jacobian=True` against `False`, hourly output. One configuration per
process, one process at a time, on the quiet 4-core host. "First" includes the
compile and, for coloured, the pattern build and guard; "cached" is a second
call of the compiled solve. The error is the max over states and times of
|y − y_ref| / max|y_ref| against a dense rtol 1e-8 solve (`atol / 100`). The
chains are ASM1 CSTRs in series (1500 m³ each, no recycle, no aeration) on the
BSM1 influent; "BSM2 full" is `do_control=True`, `RejectStorage()`,
`InfluentBypass()`, `HydraulicDelay(tau=0.05)`.

| plant | influent | states | colours | first: dense / col (rtol 1e-6) | cached: dense / col (rtol 1e-6) | cached speed-up 1e-6 / 1e-5 | error 1e-6: dense / col |
|---|---|---|---|---|---|---|---|
| 1-CSTR chain | dry | 13 | 8 | 5.8 / 12.1 s | 2.2 / 1.7 s | 1.29 / 1.23× | 6.4e-5 / 6.4e-5 |
| 2-CSTR chain | dry | 26 | 10 | 8.3 / 15.4 s | 3.6 / 2.9 s | 1.24 / 1.25× | 1.8e-5 / 1.8e-5 |
| 4-CSTR chain | dry | 52 | 11 | 16.1 / 19.8 s | 8.8 / 6.4 s | 1.38 / 1.73× | 4.3e-5 / 4.3e-5 |
| 4-CSTR chain | storm | 52 | 11 | 17.1 / 19.4 s | 9.5 / 6.2 s | 1.53 / 1.57× | 4.3e-5 / 4.3e-5 |
| 6-CSTR chain | dry | 78 | 12 | 23.7 / 26.4 s | 14.0 / 10.1 s | 1.39 / 1.29× | 4.0e-5 / 4.0e-5 |
| BSM1, ideal clarifier | dry | 65 | 14 | 63.7 / 45.5 s | 47.1 / 21.7 s | 2.17 / 2.20× | 3.1e-5 / 3.1e-5 |
| BSM1, ideal clarifier | storm | 65 | 14 | 61.6 / 45.9 s | 46.8 / 20.6 s | 2.27 / 2.39× | 3.0e-5 / 3.0e-5 |
| BSM1, Takács | dry | 145 | 14 | 136 / 91.4 s | 116 / 54.9 s | 2.12 / 2.17× | 2.7e-5 / 2.7e-5 |
| BSM1, Takács | storm | 145 | 14 | 138 / 94.0 s | 120 / 54.5 s | 2.20 / 2.15× | 1.8e-5 / 1.8e-5 |
| BSM2 | dry | 188 | 66 | 351 / 308 s | 271 / 142 s | 1.91 / 1.69× | 1.7e-5 / 1.7e-5 |
| BSM2 | storm | 188 | 66 | 361 / 324 s | 264 / 158 s | 1.67 / 1.62× | 1.1e-5 / 1.1e-5 |
| BSM2 full | dry | 217 | 78 | 316 / 340 s | 205 / 162 s | 1.27 / 1.61× | 2.7e-5 / 2.3e-5 |
| BSM2 full | storm | 217 | 78 | 347 / 314 s | 216 / 138 s | 1.57 / 1.64× | 4.0e-5 / 2.6e-5 |

- **The coloured forward gives the dense trajectory.** It is bit-identical to
  the dense one on every plant here except BSM2 full, at both tolerances. On BSM2
  full the two differ by at most 3e-5 (rtol 1e-6) and 1.6e-4 (rtol 1e-5), less
  than either's own error. The cause is round-off: along the trajectory the
  coloured Jacobian differs from the dense one by at most 1.4e-12 on entries of
  10–10⁶, and the dense entries outside the pattern are all below 2e-17. The
  step controller amplifies that round-off into a different step sequence.
- **Cached, coloured is faster on every plant**, from 1.2× at 13 states to
  1.6–2.4× on the recycle plants.
- **The first call costs a fixed 3–7 s more coloured** (the pattern probe, the
  guard and a second compile). On the chains, up to 78 states, that loses on a
  one-off solve and is repaid within two or three cached solves; on BSM1 (65 and
  145 states) the first call is already faster; on the BSM2 plants it is within
  ±10% either way.
- **Golden numbers.** `tests/integration/test_golden_numbers.py` records model
  rates and plant steady states, not dynamic solves, so colouring the forward
  under `"auto"` moves no record. BSM2 full's dynamic trajectories move by the
  round-off above.

### The forward gate (2026-12-08)

More ASM1 chains, dry influent, rtol 1e-6, to find where the coloured forward
stops losing its first call (same setup as the table above):

| tanks | states | colours | first: dense / col | cached: dense / col | cached speed-up |
|---|---|---|---|---|---|
| 3 | 39 | 10 | 20.7 / 24.7 s | 9.2 / 7.6 s | 1.21× |
| 5 | 65 | 12 | 29.1 / 33.9 s | 16.4 / 12.0 s | 1.37× |
| 8 | 104 | 13 | 58.0 / 53.1 s | 42.5 / 25.8 s | 1.65× |
| 10 | 130 | 13 | 82.1 / 59.4 s | 57.0 / 30.1 s | 1.89× |
| 12 | 156 | 13 | 102 / 77.5 s | 79.6 / 45.2 s | 1.76× |
| 16 | 208 | 13 | 247 / 152 s | 187 / 96.9 s | 1.93× |

- On chains the first call crosses over between 78 and 104 states; on a
  recycle plant it has crossed by 65 (BSM1), because the solve takes more
  steps. The state count stands in for the step count, which is not known
  before the solve.
- **The forward takes the backward's gate of 50.** A gate of ~100 would leave
  BSM1 with its ideal clarifier dense: 18 s more on its first call and 2.2×
  slower on every solve. A gate of 50 costs the slow-repaying 50–80-state
  chains 3–5 s once.
