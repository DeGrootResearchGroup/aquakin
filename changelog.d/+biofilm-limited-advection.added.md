`IFASUnit` / `MBBRUnit` take an `advection_scheme`: `"limited"` carries the
attached species of a growing film (`dynamic_thickness=True`) with a
second-order, van Albada-limited (MUSCL) scheme held to `biofilm_density`,
instead of first-order upwinding. A stratified film then needs far fewer
layers: on the IWA multispecies benchmark, 20 layers bring the heterotroph
coverage within 4% of the converged film (upwinding: 8%), and 48 within 0.1%.
Upwinding remains the default, so existing results do not change.
`aquakin.integrate.finite_volume.limited_face_values` exposes the limited
reconstruction behind `limited_upwind_flux`.
