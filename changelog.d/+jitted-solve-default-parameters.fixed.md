A plant solve wrapped in `jax.jit` without explicit parameters ran on the
differentiation path whenever the plant had an operating parameter (an
open-loop kLa, a pump flow), which is slower and gave results that differed
from the same solve run directly by up to about 1e-9. The default parameters
are now a constant inside the trace, so such a solve runs the forward solve
and gives the same result.
