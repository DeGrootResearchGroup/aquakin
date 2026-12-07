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
