The biofilm surface boundary condition is now applied at the film's outer
**face** rather than at the first layer's centre. Applying it half a cell inside
the film overstated the bulk-to-surface flux to first order in the layer
thickness, which held the depth discretization to first order; it is now second
order, so halving the layer thickness quarters the error. At the default
`n_layers=16` the substrate flux of a thick, partially penetrated film
(`L_f/delta = 4`) moves from about 6% high to 0.16%, and results at every layer
count change accordingly for both `BiofilmReactor` and the `IFASUnit`.
