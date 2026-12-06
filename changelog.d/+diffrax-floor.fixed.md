aquakin now requires diffrax 0.7.2 or later. With diffrax 0.7.0 or 0.7.1, which
the previous requirement (`diffrax>=0.7`) allowed, stiff reactor and plant solves
could stop with "hit its integrator step budget": those releases' Newton iteration
could call a step diverged after its first iteration, so the solver kept
rejecting steps. Upgrading aquakin now brings diffrax up to a version without
the problem.
