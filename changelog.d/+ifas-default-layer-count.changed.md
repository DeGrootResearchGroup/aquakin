`IFASUnit` (and `MBBRUnit`) now resolve the biofilm into **8 layers by
default**, down from 16. The surface boundary condition is applied at the film's
outer face, which makes the depth discretization second order, so 8 layers are
roughly ten times more accurate than the 16 they replace while halving the
biofilm state. Raise `n_layers` where the bulk concentration itself must be
tight; a model that passed `n_layers` explicitly is unaffected.
