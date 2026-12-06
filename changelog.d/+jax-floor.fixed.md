aquakin now requires jax and jaxlib 0.10.2 or later. With 0.10.0 or 0.10.1, which
the previous requirement (`jax>=0.10`) allowed, a second derivative through a
steady-state solve (a Hessian with respect to a parameter of a plant or reactor
steady state) failed with a `TypeError` raised inside JAX. Upgrading aquakin now
brings jax up to a version without the problem.
