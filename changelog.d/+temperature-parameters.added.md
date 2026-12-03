Temperature is a plant parameter. A reactor's or digester's static temperature
is `"<unit>.T"` (K), which sets its kinetics where nothing else does: a
temperature carried by the inflow, or a heat-balance state, takes precedence,
and a heated digester or an SBR always runs at it. An influent that carries a
temperature has `"<influent>.T_offset"` (K, default 0), added to its
temperature, so a plant whose temperature arrives with its feed, such as BSM2,
can be differentiated and calibrated with respect to it. A plant gives the same
results as before. Its parameter vector grows by these entries, so a
full-length vector saved from an earlier version raises a `ValueError` naming
the expected length; index plant parameters by name with
`plant.parameter_index`.
