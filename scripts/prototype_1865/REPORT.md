# Cheaper plant Jacobians: what was tried and what it is worth (#1865)

Prototypes only, behind the `AQ_JAC` environment switches in
`aquakin/integrate/_jacobian_prototype.py`. Nothing here is a default.

Timings are run time after compiling, one core, one linear-algebra thread, idle
machine, given as the range over repeats. "Small" is the BSM1 tanks with an
ideal settler (65 states, 7 d); BSM2 has 188 states (3 d); Holten is the
plant-wide model (518 states, 1 d). Steps are accepted/rejected.

## Run time

| | small | BSM2 | Holten |
|---|---|---|---|
| shipped | 1.26-1.46 s (2214/532) | 4.60-4.97 s (1000/207) | 18.6-19.5 s (176/90) |
| 1. skip the unused build | 0.74-0.81 s, same steps | 3.53-3.84 s, same steps | 10.5-11.7 s, same steps |
| 2. more iterations, new Jacobian each step | 0.48-0.62 s (1622/347) | 3.01-3.53 s (897/284) | 6.04-6.83 s (111/41) |
| 3. reuse the Jacobian | 0.35-0.37 s (1605/332) | 2.05-2.54 s (905/283) | 4.24-4.56 s (98/31) |
| 3 with rule G (#1687) | 0.38-0.44 s | 2.12-2.27 s | 4.29-4.59 s |
| 3, also keeping the factorization | 0.37-0.44 s | 2.19-2.71 s | 4.64-4.66 s |
| 4. fewer tangents, on top of 1 | no gain | slower | 9.20-9.83 s |
| existing fast forward loop | 0.80-0.86 s (1529/610) | 3.11-3.45 s (919/295) | 3.26-3.45 s (72/4) |
| fast forward loop with 3 | 0.47-0.50 s | 1.91-2.09 s | 2.99-3.28 s (99/20) |

Option 3 is `AQ_JAC=reuse AQ_PRED=1 AQ_NIT=7 AQ_THETA=0.1`: one Jacobian, taken
at the second stage's extrapolated point, is kept until Newton slows or 50 steps
pass; up to 7 iterations per stage; the matrix is factorized again each step.
Over one BSM2 day it built 14-28 Jacobians against 810.

Compile time did not change measurably for option 1. For option 3 the first
gradient call on the small plant took 59-60 s forward (shipped 53-54 s) and
57-59 s with the stable adjoint (shipped 68-70 s).

## Error against a solve at rtol 1e-8

In units of the tolerance, rms / largest:

| | small | BSM2 | Holten |
|---|---|---|---|
| shipped, and option 1 | 0.106 / 0.95 | 0.101 / 1.41 | 0.199 / 4.61 |
| option 3 | 0.128 / 0.95 | 0.130 / 2.08 | 0.229 / 6.52 |
| fast loop | 0.145 / 1.26 | 0.135 / 2.12 | 0.231 / 7.84 |
| fast loop with 3 | 0.150 / 1.37 | 0.141 / 2.16 | 0.193 / 3.79 |

Option 3 is 15-30 % less accurate than shipped (rms), and about as accurate as
the fast loop or better.

## Gradients

Largest relative error over three kinetic parameters, against central
differences of solves at rtol 1e-9:

| | rtol 1e-4 | rtol 1e-6 |
|---|---|---|
| small, 3 with G: forward, reverse, stable, staggered | 8.8e-5 | 1.9e-6 |
| BSM2, shipped: forward, stable, staggered | 7.8e-6 | 1.7e-7 |
| BSM2, 3: forward, stable, staggered | 1.1e-5 | 1.7e-7 |

One gradient on the small plant (1 d): forward 1.37-1.58 s shipped, 1.14-1.48 s
with option 1, 0.41-0.59 s with option 3; stable adjoint 0.83-1.10 s, 0.69-0.89 s
and 0.53-0.54 s. The simultaneous corrector does not use option 3.

## Stiff precipitation states

48 solves with a 20,000-step budget. Completed: shipped 32, option 1 32,
option 3 44, rule G 47, option 3 with G 48. Every completed solve agrees on the
dissolved phosphorus.

## What each option means for users

- **1, skip the unused build.** Nothing moves: states, step counts and gradients
  are bit-identical where compared (all golden values; the three plants; five
  gradient routes on the small plant). Approved as its own pull request.
- **3, reuse.** Every default plant result moves within the tolerance, about as
  far as switching to the fast loop moves it. The golden record passed as it
  stands, without G. Other tests that compare numbers were not run with it.
- **4, fewer tangents.** Only for plants whose widest row is far below the number
  of colours. Not worth its complexity beside option 3, which removes most builds.
- **Fast loop.** Already shipped and forward only. On Holten it is still ahead of
  option 3 in the ordinary loop.

## Recommendation

1. Merge option 1.
2. Then take up option 3 with rule G as an owner decision: first as an opt-in
   solver setting, and as the default only after the full slow and validation
   suites have run with it.
3. Drop options 2 and 4 and the kept factorization.

## Not covered

- Option 3 works with the third-order method only. It would break the
  low-memory adjoint, which expects the present solver state; that was not run.
- Holten gradients were not checked with any option, nor BSM2's plain reverse
  and simultaneous routes. Precipitation was tested in reactors, not plants.
- Rule G was the prototype's own version, not the code of #1925.
- Holten's step counts differ from #1841's because the start state differs, and
  #1841's split of the run time was not repeated by its method.
- The compiled plant (#1627) was not studied: it changes where the pattern and
  colours are kept, and these prototypes do not touch that.
