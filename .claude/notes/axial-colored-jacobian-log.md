# The coloured, banded implicit step of the axial-flow reactors (#946)

Measured 2026-12-07 in a cloud session (CPU), JAX 0.12. The setup:

- `DispersedFlowReactor` on the A → B decay fixture (2 species);
- length 1, velocity 0.05, dispersion number 0.01;
- `SolverSettings(1e-8)` with the default `IntegratorConfig` (Kvaerno3, factormax 3);
- inlet `step(t)`, span 0–40, 5 saved times.

"run" is a second, cached call.

| cells | states | dense run | coloured + banded run | speed-up | max abs profile difference |
|---|---|---|---|---|---|
| 10 | 20 | 0.25 s | 0.29 s | 0.9× | 1.0e-15 |
| 50 | 100 | 3.51 s | 2.48 s | 1.4× | 6.7e-16 |
| 160 | 320 | 46.2 s | 11.9 s | 3.9× | 7.8e-16 |
| 400 | 800 | 309 s | 45.3 s | 6.8× | 2.6e-15 |

The step counts are identical, because the step matrix is the same to round-off.

The traced pattern is a band with lower bandwidth 4 and upper bandwidth 2. The
limited scheme reaches two cells upstream: 2 cells × 2 species. It takes 8–9
colours whatever the number of cells.

Per-operation cost at 160 cells (320 states, µs, jitted, the mean of 200 calls):

| operation | dense | coloured / banded |
|---|---|---|
| right-hand side | 29 | — |
| Jacobian | 1064 (`jacfwd`) | 259 (8 colours) |
| factorization | 2412–2716 (LU) | 148 (block LU) |
| one solve | 230 | 133 |

At 400 cells:

| operation | dense | coloured / banded |
|---|---|---|
| Jacobian | 8200 µs | 1250 µs |
| LU | 8850–9590 µs | 281 µs (block) |

Colouring alone, with a dense LU, gave only 1.35× at 160 cells: the dense LU
dominated each step, so the block-tridiagonal solve is where most of the gain is.
Below about 25 cells the two are equal, which sets the `"auto"` gate
(`REACTOR_COLORED_MIN_STATES = 50`, the plant's figure).

## Forward sensitivity (#1188 step 1)

The same setup, `solve_sensitivity` with `sens_params=[0, 1]` (`k` and the
dispersion number), so the simultaneous corrector runs (Kvaerno5). "dense"
probes `M` on every state and LU-factorizes `D`; "coloured" probes by colour
(9 colours) and uses the block solve. Measured 2026-12-07, run = a cached call.

| cells | states | dense run | coloured run | speed-up | max abs `S` difference |
|---|---|---|---|---|---|
| 30 | 60 | 7.59 s | 8.57 s | 0.89× | 3.9e-10 |
| 50 | 100 | 22.1 s | 23.1 s | 0.96× | 4.8e-13 |
| 80 | 160 | 67.7 s | 47.9 s | 1.41× | 3.1e-10 |
| 110 | 220 | 226 s | 86.8 s | 2.6× | 3.4e-10 |
| 160 | 320 | 615 s | 200 s | 3.1× | — |

The crossover is near 110 states, so the sensitivity has its own `"auto"` gate,
`REACTOR_COLORED_SENSITIVITY_MIN_STATES = 120`. A sensitivity step costs much
more than a plain step outside the linear algebra (22 s against 3.5 s at 50
cells): the augmented right-hand side is `1 + k` JVPs, and the Kvaerno5 stages
are more numerous.

The coloured blocks equal the dense probes exactly (max difference 0.0 at 30
cells) and the block solve agrees with LU to 1e-14. The `S` difference is the
round-off moving the chord-Newton iterates and the step sizes. On the test's
span (0–40, 30 cells, `rtol=1e-8`) the dispersion-number sensitivity moved by
3.6e-8, while each solve was 3.5–3.8e-7 from an `rtol=1e-11` reference (dense
LU on the full augmented system, the dense corrector and the coloured one alike).

## Steady state (#1188 step 2)

`steady_state` with a `StructuredJacobian`: each PTC iteration's Jacobian by
colour, the step `(V/dt - J) dy = F` and the IFT gradient solved block by block.
Constant inlet, run = a cached call, first = a new reactor in a warm process.

The decay fixture (2 species):

| cells | states | dense first / run | coloured first / run | gradient run, dense / coloured |
|---|---|---|---|---|
| 50 | 100 | 0.91 s / 0.004 s | 1.90 s / 0.003 s | 0.005 s / 0.003 s |
| 160 | 320 | 1.05 s / 0.049 s | 2.25 s / 0.012 s | 0.043 s / 0.012 s |
| 400 | 800 | 1.25 s / 0.272 s | 3.11 s / 0.110 s | 0.295 s / 0.040 s |

Profiles agree to 1e-16 and the outlet gradient in `k` to 1e-14.

ASM1 (13 species), `tol=1e-6`, the inlet of a typical influent:

| cells | states | dense first / run | coloured first / run |
|---|---|---|---|
| 4 | 52 | 1.97 s / 0.010 s | 5.08 s / 0.008 s |
| 20 | 260 | 1.99 s / 0.122 s | 5.11 s / 0.025 s |
| 50 | 650 | 2.69 s / 0.827 s | 5.19 s / 0.070 s |
| 160 | 2080 | 10.8 s / 8.70 s | 6.81 s / 0.459 s |
| 400 | 5200 | 60.6 s / 60.4 s | 15.2 s / 2.10 s |

ASM1 takes 30–41 colours whatever the number of cells. A cached call wins from
the smallest size; the first call pays about 3 s more. Nearly all of that is the
pattern tracer, which evaluates trace-time constants one JAX primitive at a time:
each compiles for its shapes (about 100 small compiles), so it recurs for every
new reactor size. Warm, the trace itself takes 0.14 s. The `solve` path pays the
same.

`greedy_color` formed its column-conflict product `P.T @ P` in int32, which NumPy
multiplies without BLAS: 29 s at 2080 columns. In float64 (exact counts) it is
0.08 s.
