`IFASUnit` / `MBBRUnit` take a `matrix_diffusivity`: how far a growing biofilm
mixes its attached species into one another. Advection alone stratifies a
multispecies film as sharply as the species' growth rates differ; this is the
one-dimensional stand-in for the spreading a two-dimensional model resolves, and
raising it walks the film from that stratification toward an even distribution.
One value serves every attached species, so the mixing moves composition without
moving mass and the film stays at its `biofilm_density`. Needs
`dynamic_thickness=True`.
