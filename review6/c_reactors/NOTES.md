# c_reactors: what was checked

Findings (each script prints got / right): f7, f6, f1, f2, f3, f4, f5. `common.py`, `nlref.py` + `nl.yaml` are helpers
(a three-species nonlinear loop with a condition `f`, and its LSODA reference at 1e-12). Outputs are in `out/`.

## Agreed with an independent reference
| what | reference | largest disagreement |
|---|---|---|
| batch: one reactor reused over 55 random combinations of rtol, atol, order, solver (Kvaerno4, Tsit5), dtmax, factormax, persistent Newton, conditions (own / override), params, start (zeros, 1e-3 scale), t0 (-3 to 1000), span, grid, time_unit, identity event (`fuzz_batch.py 0 25`, `7 30`) | LSODA 1e-12 | 12 x rtol at rtol 1e-8; median 0.1 x rtol |
| PFR (1, 2, 7 condition nodes), particle track (2 to 40 nodes, t0 < 0), CFD step (one step, ten substeps, an empty cell), order 3 and 5, rtol 1e-8 (`sweep_values.py`) | LSODA | 6e-8 relative |
| tanks in series: conditions per tank, step and sine inlet, t0 = 1, time_unit h, coloured or dense | Radau | 1.4e-7 (order 5), 1.8e-8 (order 3) |
| dispersed flow, first-order decay, D/uL 0.02, 0.2, 5 (`sweep_axial.py`) | Danckwerts closed form | 5e-6 at 100 cells, falling second order |
| biofilm, first-order film + boundary layer + feed, transient and steady | tanh Thiele closed form | 2e-5 at 10 layers, 4e-7 at 80 |
| concentration scale 1 to 1e-7 (`sweep_scale.py`, `sweep_axial.py`) | scaled problem | < 1.2e-5 batch, tanks with constant inlet, biofilm; 3.5e-4 tanks pulse; 2e-3 dispersed flow (the limiter's `atol / dx` scale: discretization size, not reported) |
| gradients through three time events (at t0, a reset by state x parameter, a reset by t), wrt k, dose, start and fraction, at / just after / between events; jacrev, jacfwd, jit, vmap, time_unit, end value, order 3 / 5, persistent Newton (`sweep_event_gradients.py`) | FD of the closed form | 2.7e-9 |
| gradient wrt t_eval through events | closed form | 1e-6 |
| state events: 94 random mixes of 1 to 3 state and time events, any direction (`fuzz_state_events.py 1 100`) | exact event-by-event simulation | order 3: 3.4 x rtol; event lists all right; order 5: f4 |
| first crossing of a smooth timer, 240 phases (`sweep_timer_phase.py`) | arithmetic | right, or raised (2, order 5) |
| `solve_sensitivity` (simultaneous, dense, own scale, 1 or 3 parameters), jacrev, jacfwd, order 3 / 5, coloured or dense, for batch, PFR, track, dispersed, tanks, biofilm (`sweep_sens.py`, rtol 1e-7) | fourth-order FD of tight solves | 7.8e-6 (tanks), others <= 2.3e-6 |
| steady states and implicit gradients wrt parameters, conditions, inlet, dispersion number: dispersed, tanks, biofilm (`sweep_steady.py`) | long transient, its FD and its AD | 1.3e-10 (the 3.9e-4 printed for tanks conditions is FD noise at a field of 1e-9; 1.8e-12 with no zero field, `sweep_discrete_adjoint.py`) |
| `esdirk_adjoint_solve` (order 3 / 5, low memory or not), implicit Euler, time-dependent field, t0 = 2 | FD of LSODA | 1.9e-8; 2e-4 for the first-order method |

Loud, as they should be: jax.grad through a state event (parameter, dose or threshold), an event time or a t_span as a
traced value.

## Dropped
- An inlet pulse written with exp, clip, mod or a non-affine step can be stepped over: documented in docs/influents.md
  (`sweep_inlet_forms.py` was written and not run).
- CFD cells far below the scale of the field get a looser relative error: documented.

## Not checked
Biofilm growth module and IFAS; carrier detachment, attachment and density cap; `forward_solve` and quadratures across
events (reached only through a plant); events on a plant; stiff shipped models; `calibrate(method="stable")` (area a);
the PTC continuation and arclength drivers.
