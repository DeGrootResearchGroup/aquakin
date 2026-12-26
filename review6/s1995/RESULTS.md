# PR #1995 (pushed head 289dd7d7) against main (57860a69): which optimum does the D search end in?

Two trees that differ only by the PR's diff (it applied cleanly on main). 60 random legal starts per problem, the same for both.
"Within 1 %" = D-efficiency >= 0.99 against the best design of a dense numpy/scipy grid (`problems.py`, no aquakin).
Clock 1 = the natural unit, 86400 = the same model with its rates per second. `step0.1`/`step0.3` = a trial on a copy
(`mkfix.py`): first step held to 10 % / 30 % of the window. `ens_*` = every start on its own rate parameters (factor 1/3 to 3).
The author has a newer local version (search over gaps, two runs per start); it is NOT measured here.

## Rerun on another tree (one command, about 25 min, one process)

    bash /home/user/aquakin/review6/s1995/rerun.sh /absolute/path/to/tree TAG

It runs every problem on that tree and prints the table with main, the PR as pushed, and TAG; "lost, gained" are against main.
Table only: `python table.py base,pr,TAG 1,86400`. Records are in `out/`.

## Conclusion

- Not general: which tree is better depends on the problem. Per day the PR loses on a_abc2, b_decay_ic, e_abc3, gains on e_abc4,
  h_abc6, and does not differ on c_monod3, d_reversible3, f_issue. Totals over 8 problems: 301 -> 285 of 480 per day
  (62 lost, 46 gained, p 0.15), 292 -> 285 per second (66 lost, 59 gained, p 0.59). Random parameters: 183 -> 170 of 240
  (22 lost, 9 gained, p 0.03). The pooled p treats the starts as independent; the spread between problems is far larger.
- The PR does what it says: no start gives a different optimum (> 1 % efficiency) per day and per second; on main 108 of 480 do.
- Why: SLSQP's first step is minus the gradient of the scaled objective. Main divides by |log det F|, which holds units and sigma,
  so its step length is arbitrary; the PR takes the full gradient (median 5 to 35 window widths), so the first step goes to a bound
  or the spacing limit, and the basin is decided there. A longer or shorter step helps some problems and hurts others (`out/emu.txt`,
  200 starts on the scipy reference with fixed divisors 1, 3, 10, 30).
- Limiting the first step gave no net gain at 10 % (301 -> 301) and little at 30 % (301 -> 318, p 0.07), and lost on e_abc4.

## Also seen

- With the PR per second, more runs end with success=False ("Positive directional derivative for linesearch" or the iteration
  limit): 92 of 480 against 8 on main (per day 4 against 0). The designs are the same ones as per day.
- E control on a_abc2: identical on both trees, 60 of 60. In both, 8 starts raise "saveat.ts must be increasing or decreasing",
  hidden in a JAX callback error: SLSQP tries sampling times out of order (`e_error.py`).
- ens_c_monod3: 13 starts raise on every tree (singular starting design).

## Main and PR

| problem | clock | tree | within 1 % | median eff | p10 eff | mean eval / iter | raised / not success / poorer with success | lost, gained vs first | McNemar p |
|---|---|---|---|---|---|---|---|---|---|
| a_abc2 | 1 | base | 42/60 | 1.000 | 0.040 | 16 / 11 | 0 / 0 / 18 | | |
| a_abc2 | 1 | pr | 28/60 | 0.040 | 0.040 | 16 / 10 | 0 / 0 / 32 | 15, 1 | 0.00052 |
| a_abc2 | 86400 | base | 34/60 | 1.000 | 0.040 | 13 / 10 | 0 / 0 / 26 | | |
| a_abc2 | 86400 | pr | 28/60 | 0.040 | 0.040 | 16 / 10 | 0 / 0 / 32 | 9, 3 | 0.15 |
| b_decay_ic | 1 | base | 47/60 | 1.000 | 0.930 | 13 / 11 | 0 / 0 / 13 | | |
| b_decay_ic | 1 | pr | 28/60 | 0.930 | 0.930 | 18 / 11 | 0 / 4 / 29 | 21, 2 | 6.6e-05 |
| b_decay_ic | 86400 | base | 50/60 | 1.000 | 0.930 | 16 / 14 | 0 / 1 / 9 | | |
| b_decay_ic | 86400 | pr | 28/60 | 0.930 | 0.930 | 24 / 13 | 0 / 27 / 9 | 28, 6 | 0.0002 |
| c_monod3 | 1 | base | 51/60 | 0.999 | 0.708 | 17 / 12 | 0 / 0 / 9 | | |
| c_monod3 | 1 | pr | 52/60 | 1.000 | 0.708 | 18 / 13 | 0 / 0 / 8 | 1, 2 | 1 |
| c_monod3 | 86400 | base | 41/60 | 0.999 | 0.708 | 21 / 12 | 0 / 0 / 19 | | |
| c_monod3 | 86400 | pr | 52/60 | 1.000 | 0.708 | 22 / 13 | 0 / 0 / 8 | 0, 11 | 0.00098 |
| d_reversible3 | 1 | base | 60/60 | 1.000 | 0.995 | 21 / 18 | 0 / 0 / 0 | | |
| d_reversible3 | 1 | pr | 60/60 | 1.000 | 0.995 | 16 / 13 | 0 / 0 / 0 | 0, 0 | 1 |
| d_reversible3 | 86400 | base | 60/60 | 1.000 | 0.995 | 23 / 20 | 0 / 0 / 0 | | |
| d_reversible3 | 86400 | pr | 60/60 | 1.000 | 0.995 | 18 / 14 | 0 / 0 / 0 | 0, 0 | 1 |
| f_issue | 1 | base | 42/60 | 1.000 | 0.944 | 8 / 7 | 0 / 0 / 18 | | |
| f_issue | 1 | pr | 46/60 | 1.000 | 0.944 | 9 / 7 | 0 / 0 / 14 | 6, 10 | 0.45 |
| f_issue | 86400 | base | 59/60 | 1.000 | 1.000 | 10 / 10 | 0 / 0 / 1 | | |
| f_issue | 86400 | pr | 46/60 | 1.000 | 0.944 | 9 / 7 | 0 / 0 / 14 | 13, 0 | 0.00024 |
| e_abc4 | 1 | base | 14/60 | 0.909 | 0.822 | 17 / 14 | 0 / 0 / 46 | | |
| e_abc4 | 1 | pr | 27/60 | 0.909 | 0.909 | 17 / 12 | 0 / 0 / 33 | 3, 16 | 0.0044 |
| e_abc4 | 86400 | base | 4/60 | 0.909 | 0.822 | 38 / 20 | 0 / 0 / 56 | | |
| e_abc4 | 86400 | pr | 27/60 | 0.909 | 0.909 | 114 / 24 | 0 / 19 / 28 | 1, 24 | 1.5e-06 |
| e_abc3 | 1 | base | 42/60 | 1.000 | 0.959 | 16 / 12 | 0 / 0 / 18 | | |
| e_abc3 | 1 | pr | 31/60 | 1.000 | 0.867 | 15 / 11 | 0 / 0 / 29 | 15, 4 | 0.019 |
| e_abc3 | 86400 | base | 43/60 | 1.000 | 0.040 | 17 / 13 | 0 / 1 / 17 | | |
| e_abc3 | 86400 | pr | 31/60 | 1.000 | 0.867 | 20 / 12 | 0 / 6 / 23 | 14, 2 | 0.0042 |
   (a run beats the reference by 0.0029156834068846393 h_abc6 )
| h_abc6 | 1 | base | 3/60 | 0.770 | 0.770 | 21 / 18 | 0 / 0 / 57 | | |
| h_abc6 | 1 | pr | 13/60 | 0.962 | 0.770 | 19 / 13 | 0 / 0 / 47 | 1, 11 | 0.0063 |
   (a run beats the reference by 0.0029156833934465 h_abc6 )
| h_abc6 | 86400 | base | 1/60 | 0.770 | 0.770 | 114 / 32 | 0 / 6 / 53 | | |
| h_abc6 | 86400 | pr | 13/60 | 0.962 | 0.770 | 111 / 27 | 0 / 40 / 16 | 1, 13 | 0.0018 |
| ens_a_abc2 | 1 | base | 51/60 | 1.000 | 0.075 | 16 / 11 | 0 / 0 / 9 | | |
| ens_a_abc2 | 1 | pr | 49/60 | 1.000 | 0.072 | 18 / 12 | 0 / 0 / 11 | 3, 1 | 0.62 |
| ens_a_abc2 | 86400 | base | 45/60 | 1.000 | 0.069 | 14 / 11 | 0 / 0 / 15 | | |
| ens_f_issue | 1 | base | 55/60 | 1.000 | 0.996 | 7 / 6 | 0 / 0 / 5 | | |
| ens_f_issue | 1 | pr | 52/60 | 1.000 | 0.974 | 7 / 6 | 0 / 0 / 8 | 5, 2 | 0.45 |
| ens_f_issue | 86400 | base | 54/60 | 1.000 | 0.992 | 9 / 9 | 0 / 0 / 6 | | |
| ens_c_monod3 | 1 | base | 31/60 | 0.995 | 0.000 | 12 / 9 | 13 / 0 / 16 | | |
| ens_c_monod3 | 1 | pr | 29/60 | 0.969 | 0.000 | 13 / 10 | 13 / 0 / 18 | 4, 2 | 0.69 |
| ens_c_monod3 | 86400 | base | 35/60 | 0.999 | 0.000 | 13 / 10 | 13 / 0 / 12 | | |
| ens_e_abc3 | 1 | base | 46/60 | 1.000 | 0.649 | 16 / 12 | 0 / 0 / 14 | | |
| ens_e_abc3 | 1 | pr | 40/60 | 1.000 | 0.718 | 17 / 12 | 0 / 0 / 20 | 10, 4 | 0.18 |
| ens_e_abc3 | 86400 | base | 40/60 | 1.000 | 0.077 | 19 / 13 | 0 / 0 / 20 | | |
('1', 'fixed', 'pr') all problems: lost 62 gained 46 | good first tree 301 good this 285 | p 0.14857634761056204
('86400', 'fixed', 'pr') all problems: lost 66 gained 59 | good first tree 292 good this 285 | p 0.591683927094163
('1', 'random parameters', 'pr') all problems: lost 22 gained 9 | good first tree 183 good this 170 | p 0.029449373483657837

## With the first-step limit (per day)

| problem | clock | tree | within 1 % | median eff | p10 eff | mean eval / iter | raised / not success / poorer with success | lost, gained vs first | McNemar p |
|---|---|---|---|---|---|---|---|---|---|
| a_abc2 | 1 | base | 42/60 | 1.000 | 0.040 | 16 / 11 | 0 / 0 / 18 | | |
| a_abc2 | 1 | pr | 28/60 | 0.040 | 0.040 | 16 / 10 | 0 / 0 / 32 | 15, 1 | 0.00052 |
| a_abc2 | 1 | step0.1 | 33/60 | 1.000 | 0.040 | 13 / 12 | 0 / 0 / 27 | 13, 4 | 0.049 |
| a_abc2 | 1 | step0.3 | 40/60 | 1.000 | 0.040 | 15 / 11 | 0 / 0 / 20 | 7, 5 | 0.77 |
| b_decay_ic | 1 | base | 47/60 | 1.000 | 0.930 | 13 / 11 | 0 / 0 / 13 | | |
| b_decay_ic | 1 | pr | 28/60 | 0.930 | 0.930 | 18 / 11 | 0 / 4 / 29 | 21, 2 | 6.6e-05 |
| b_decay_ic | 1 | step0.1 | 56/60 | 1.000 | 1.000 | 22 / 20 | 0 / 0 / 4 | 2, 11 | 0.022 |
| b_decay_ic | 1 | step0.3 | 57/60 | 1.000 | 1.000 | 19 / 17 | 0 / 0 / 3 | 1, 11 | 0.0063 |
| c_monod3 | 1 | base | 51/60 | 0.999 | 0.708 | 17 / 12 | 0 / 0 / 9 | | |
| c_monod3 | 1 | pr | 52/60 | 1.000 | 0.708 | 18 / 13 | 0 / 0 / 8 | 1, 2 | 1 |
| c_monod3 | 1 | step0.1 | 43/60 | 0.999 | 0.708 | 17 / 15 | 0 / 0 / 17 | 9, 1 | 0.021 |
| c_monod3 | 1 | step0.3 | 46/60 | 0.999 | 0.708 | 15 / 13 | 0 / 0 / 14 | 7, 2 | 0.18 |
| d_reversible3 | 1 | base | 60/60 | 1.000 | 0.995 | 21 / 18 | 0 / 0 / 0 | | |
| d_reversible3 | 1 | pr | 60/60 | 1.000 | 0.995 | 16 / 13 | 0 / 0 / 0 | 0, 0 | 1 |
| d_reversible3 | 1 | step0.1 | 60/60 | 1.000 | 0.995 | 26 / 25 | 0 / 0 / 0 | 0, 0 | 1 |
| d_reversible3 | 1 | step0.3 | 60/60 | 1.000 | 0.995 | 24 / 22 | 0 / 0 / 0 | 0, 0 | 1 |
| f_issue | 1 | base | 42/60 | 1.000 | 0.944 | 8 / 7 | 0 / 0 / 18 | | |
| f_issue | 1 | pr | 46/60 | 1.000 | 0.944 | 9 / 7 | 0 / 0 / 14 | 6, 10 | 0.45 |
| f_issue | 1 | step0.1 | 59/60 | 1.000 | 1.000 | 11 / 10 | 0 / 0 / 1 | 0, 17 | 1.5e-05 |
| f_issue | 1 | step0.3 | 59/60 | 1.000 | 1.000 | 10 / 9 | 0 / 0 / 1 | 0, 17 | 1.5e-05 |
| e_abc4 | 1 | base | 14/60 | 0.909 | 0.822 | 17 / 14 | 0 / 0 / 46 | | |
| e_abc4 | 1 | pr | 27/60 | 0.909 | 0.909 | 17 / 12 | 0 / 0 / 33 | 3, 16 | 0.0044 |
| e_abc4 | 1 | step0.1 | 4/60 | 0.909 | 0.036 | 25 / 23 | 0 / 0 / 56 | 12, 2 | 0.013 |
| e_abc4 | 1 | step0.3 | 5/60 | 0.909 | 0.036 | 23 / 19 | 0 / 0 / 55 | 10, 1 | 0.012 |
| e_abc3 | 1 | base | 42/60 | 1.000 | 0.959 | 16 / 12 | 0 / 0 / 18 | | |
| e_abc3 | 1 | pr | 31/60 | 1.000 | 0.867 | 15 / 11 | 0 / 0 / 29 | 15, 4 | 0.019 |
| e_abc3 | 1 | step0.1 | 45/60 | 1.000 | 0.040 | 19 / 17 | 0 / 0 / 15 | 6, 9 | 0.61 |
| e_abc3 | 1 | step0.3 | 50/60 | 1.000 | 0.040 | 18 / 15 | 0 / 0 / 10 | 4, 12 | 0.077 |
   (a run beats the reference by 0.0029156834068846393 h_abc6 )
| h_abc6 | 1 | base | 3/60 | 0.770 | 0.770 | 21 / 18 | 0 / 0 / 57 | | |
| h_abc6 | 1 | pr | 13/60 | 0.962 | 0.770 | 19 / 13 | 0 / 0 / 47 | 1, 11 | 0.0063 |
| h_abc6 | 1 | step0.1 | 1/60 | 0.770 | 0.770 | 34 / 32 | 0 / 0 / 59 | 3, 1 | 0.62 |
| h_abc6 | 1 | step0.3 | 1/60 | 0.770 | 0.770 | 29 / 26 | 0 / 0 / 59 | 2, 0 | 0.5 |
| ens_a_abc2 | 1 | base | 51/60 | 1.000 | 0.075 | 16 / 11 | 0 / 0 / 9 | | |
| ens_a_abc2 | 1 | pr | 49/60 | 1.000 | 0.072 | 18 / 12 | 0 / 0 / 11 | 3, 1 | 0.62 |
| ens_a_abc2 | 1 | step0.1 | 43/60 | 1.000 | 0.065 | 15 / 12 | 0 / 0 / 17 | 8, 0 | 0.0078 |
| ens_a_abc2 | 1 | step0.3 | 47/60 | 1.000 | 0.069 | 16 / 12 | 0 / 0 / 13 | 7, 3 | 0.34 |
| ens_f_issue | 1 | base | 55/60 | 1.000 | 0.996 | 7 / 6 | 0 / 0 / 5 | | |
| ens_f_issue | 1 | pr | 52/60 | 1.000 | 0.974 | 7 / 6 | 0 / 0 / 8 | 5, 2 | 0.45 |
| ens_f_issue | 1 | step0.1 | 53/60 | 1.000 | 0.954 | 10 / 9 | 0 / 0 / 7 | 3, 1 | 0.62 |
| ens_f_issue | 1 | step0.3 | 54/60 | 1.000 | 0.995 | 8 / 8 | 0 / 0 / 6 | 1, 0 | 1 |
| ens_c_monod3 | 1 | base | 31/60 | 0.995 | 0.000 | 12 / 9 | 13 / 0 / 16 | | |
| ens_c_monod3 | 1 | pr | 29/60 | 0.969 | 0.000 | 13 / 10 | 13 / 0 / 18 | 4, 2 | 0.69 |
| ens_c_monod3 | 1 | step0.1 | 35/60 | 0.999 | 0.000 | 16 / 14 | 13 / 0 / 12 | 0, 4 | 0.12 |
| ens_c_monod3 | 1 | step0.3 | 36/60 | 1.000 | 0.000 | 13 / 12 | 13 / 0 / 11 | 0, 5 | 0.062 |
| ens_e_abc3 | 1 | base | 46/60 | 1.000 | 0.649 | 16 / 12 | 0 / 0 / 14 | | |
| ens_e_abc3 | 1 | pr | 40/60 | 1.000 | 0.718 | 17 / 12 | 0 / 0 / 20 | 10, 4 | 0.18 |
| ens_e_abc3 | 1 | step0.1 | 40/60 | 1.000 | 0.069 | 21 / 17 | 0 / 0 / 20 | 10, 4 | 0.18 |
| ens_e_abc3 | 1 | step0.3 | 47/60 | 1.000 | 0.080 | 18 / 15 | 0 / 0 / 13 | 4, 5 | 1 |
('1', 'fixed', 'pr') all problems: lost 62 gained 46 | good first tree 301 good this 285 | p 0.14857634761056204
('1', 'fixed', 'step0.1') all problems: lost 45 gained 45 | good first tree 301 good this 301 | p 1.0
('1', 'fixed', 'step0.3') all problems: lost 31 gained 48 | good first tree 301 good this 318 | p 0.07116340869529117
('1', 'random parameters', 'pr') all problems: lost 22 gained 9 | good first tree 183 good this 170 | p 0.029449373483657837
('1', 'random parameters', 'step0.1') all problems: lost 21 gained 9 | good first tree 183 good this 171 | p 0.04277394525706768
('1', 'random parameters', 'step0.3') all problems: lost 12 gained 13 | good first tree 183 good this 184 | p 1.0

## Scale sweep on the scipy reference, per cent of 200 starts within 1 % (mean evaluations)

problem | median max|g0| | v0 d | v0 s | /1 | /3 | /10 | /30 | step0.03 | step0.1 | step0.3
a_abc2 | 25.3 | 80% (17) | 65% (13) | 59% (17) | 62% (16) | 82% (17) | 80% (16) | 53% (15) | 60% (14) | 74% (15)
b_decay_ic | 25.1 | 77% (15) | 92% (17) | 54% (14) | 67% (13) | 87% (15) | 92% (17) | 92% (25) | 94% (23) | 95% (20)
c_monod3 | 34.7 | 78% (17) | 67% (14) | 83% (18) | 75% (16) | 70% (15) | 67% (14) | 69% (18) | 73% (17) | 76% (15)
d_reversible3 | 18.8 | 100% (21) | 100% (23) | 100% (16) | 100% (18) | 100% (20) | 100% (23) | 100% (28) | 100% (26) | 100% (24)
f_issue | 5.2 | 78% (8) | 94% (10) | 76% (9) | 76% (8) | 74% (8) | 94% (9) | 92% (12) | 94% (10) | 96% (9)
e_abc4 | 21.9 | 34% (18) | 11% (20) | 50% (18) | 45% (18) | 40% (18) | 28% (19) | 12% (30) | 12% (28) | 18% (22)
e_abc3 | 23.0 | 60% (17) | 70% (16) | 48% (16) | 53% (16) | 66% (17) | 64% (17) | 61% (22) | 64% (19) | 73% (18)
h_abc6 | 21.1 | 12% (22) | 2% (27) | 22% (19) | 23% (20) | 16% (21) | 2% (24) | 2% (40) | 2% (35) | 6% (33)
