aquakin now requires Python 3.12 or later, and jax and jaxlib 0.12.1 or later.
Python 3.11 is no longer supported: JAX stopped releasing for it at 0.10, so it
ran an older JAX than every other Python, which the test suite did not cover.
The higher JAX floor also rules out 0.10.0 and 0.10.1, under which a second
derivative through a steady-state solve (a Hessian with respect to a parameter
of a plant or reactor steady state) failed with a `TypeError` raised inside JAX.
