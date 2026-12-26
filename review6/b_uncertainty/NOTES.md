# b_uncertainty: notes (review round 6)

Interim; the final state replaces this.

Findings so far
1. `f_profile_null.py`: profile threshold counts nuisance directions the data cannot see.
2. `f_profile_bound.py`, `sim_bound_np.py`: profile threshold, two outputs, estimated noise, best value on a bound.
3. `f_sampler_bound.py`: sampler with a parameter on its bound (error, or chains that cannot converge).

Checked and agreed: `sweep_linear.py`, `sweep_profile.py`, `sweep_sampler.py`, `check_draws.py`, `f_fd_zero.py`, `sweep_plant.py` (part).
