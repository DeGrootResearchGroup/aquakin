---
paths:
  - "aquakin/plant/ifas.py"
  - "aquakin/integrate/biofilm.py"
  - "aquakin/integrate/biofilm_growth.py"
  - "aquakin/integrate/finite_volume.py"
---

# Rules — the IFAS / MBBR biofilm unit

Split out of `.claude/rules/plant.md`.

**1-D transport goes through `integrate/finite_volume.py`.** The biofilm
diffusion and growth-advection operators build only their boundary face fluxes
and take the interior fluxes, the upwind flux and the divergence from it; a new
1-D operator does the same and does not hand-write another face-flux loop, so
conservation and upwinding have one implementation. Its arithmetic order is
load-bearing: the operators' RHS, Jacobian and reverse-mode gradients are
bit-identical to the hand-written versions they replaced, and a reordering that
is equal only to round-off breaks that.

**IFAS / MBBR biofilm (`plant/ifas.py`).** These things about this unit are
load-bearing and easy to get wrong.

- **Layer count.** The depth discretization is **second order**, and its error is
  set by the penetration ratio `L_f/delta`, `delta = sqrt(D_eff*K_s/(k*X_f))` —
  not by thickness alone. At `L_f/delta = 4`, four layers put the substrate flux
  **2.6%** low and eight (the default) **0.64%**; halving the layer thickness
  quarters the error. `IFASUnit.layer_resolution(state)` reads the achieved
  resolution off a solved state (largest fractional soluble drop across one
  layer); a few per cent is fine, near 1 means the substrate dies inside one
  cell. The error table is in the class docstring and pinned by
  `tests/validation/test_biofilm_analytical.py`.
- **A boundary face carries the half cell behind it.** The bulk<->surface
  transfer and the half cell between the surface face and the first centre act
  in series; `robin_face_value` (`integrate/finite_volume.py`) solves for the
  face value both it and the axial-flow inlet need. Using the first cell's
  centre as the face value instead applies the boundary condition half a cell
  inside the film, which is a first-order error — it is what held this
  discretization to first order. **Read the resulting flux from the film side**
  (`half_cell * (c_face - layers[0])`), never as `kL * (bulk - c_face)`: with a
  thin boundary layer `kL` is large and `c_face` sits almost on the bulk, so
  that form cancels and the rounding error reaches the layer rate magnified by
  `kL / dz`, which costs the solver its step budget on a fine grid.
- **The default seed is at a film's density** (`_layer_seed`, owner's decision,
  #1474): with `biofilm_initial` unset, the model's defaults with the carried
  species scaled so the density solids sum to `biofilm_density`, or to
  `DEFAULT_BIOFILM_DENSITY` (1e4 g COD/m³, the one such constant) when that is
  `None`, as saved specs store it. A given `biofilm_density` is in the model's
  units (the growing film divides by it raw); the default is in g/m³, so the
  seed weighs each species by `grams_per_m3_factors` against it (#1643). A mature film holds its seed for the whole
  run, so seeding it at suspended-liquor concentrations silently understates
  removal.
- **Steady state.** Do not run an IFAS plant to steady state with
  `run_to_steady_state(criterion="norm")`: the held-fixed attached biomass adds
  `n_layers * density` to `||y||` and nothing to `||dy/dt||`, so the test stops
  with the bulk still moving. Keep the default `"scaled_residual"`; the norm
  path warns past `NORM_RESIDUAL_WARN_FACTOR * ss_rtol`.
- **Growing the film (`dynamic_thickness=True`).** Thickness becomes the final
  state entry (`L_f`) instead of a fixed parameter, implementing Wanner & Gujer
  (1986) via `integrate/biofilm_growth.py`: incompressibility fixes the
  displacement velocity `u(z)` from the production integrated below `z`, species
  advect on a grid that stretches with the film, and `dL_f/dt = u(L_f) - u_det`.
  Two things the arbitrary Lagrangian–Eulerian form makes exact and must stay
  that way: the wall face is impermeable and the surface face carries exactly the
  detachment velocity. **The grid-dilation term `-X*(dL_f/dt)/L_f` is not
  optional** — the fluxes govern the mass in a cell, so recovering a
  concentration from them must account for the cell's own changing volume;
  without it a uniform film drifts off its own density (measured 2%) and the
  incompressibility the velocity was derived from is violated. A growing film
  **freezes nothing** (`biofilm_fixed_mask` is refused), since its inventory is
  what the balance solves for. **The density is the carried particulates that carry COD**
  (`_film_density_mask`, by `_constants.cod_carrying_species`, the rule that
  picks a model's TSS species; owner's decision, #1544): a lumped TSS state
  (`XTSS` / `XSS`, the same solids again in g TSS, #1474) and the solids in
  other units (ASM1's `XND`, ASM2d's `XPP`, metal solids) are carried with the
  film but stay out of the production that sets the displacement velocity, the
  seed's total and the seeded-density check. **Out of the density is not
  out of the transport**: `_advect` must move every species of `_advect_mask`,
  those by its second call (`_uncounted_mask`), or their N and P vanish as the
  film's volume changes (#1903); a COD balance, or a pinned thickness, does not
  show it. A model with no COD-carrying
  carried particulate falls back to all of them and warns once per build of
  the derived state, only where the density is read (a growing film or the
  default seed); its location skips `utils/user_frames.py` `USER_CALL_SKIP`.
  The thickness row/column of the coupling pattern
  is declared **dense**, because those couplings run through saturated Monod
  terms an AD probe cannot see. Validated against `L_f = mu_net/lambda` for a
  fully penetrated film and against BM1 cases 2 and 5, where the benchmark lets
  thickness be an output of the growth/lysis balance (`detachment_rate=0`, so the
  film settles where net production integrates to zero).
  **The thickness is either specified or predicted, chosen by `detachment_law`.**
  `"balance"` pins it: detachment is set to the velocity arriving at the surface
  (`balanced_detachment_velocity`), so `dL_f/dt` is **exactly** zero — not zero to
  a tolerance, which matters because a specified thickness must not drift over a
  long solve — while the species still advect, stratify and shed at the surface.
  It takes no `detachment_rate` and refuses one, since the velocity is not a free
  parameter under that law. The power laws (`"quadratic"`, `"linear"`,
  `"constant"`, via `DETACHMENT_POWERS`) instead let the thickness follow from
  the physics. A benchmark that fixes the film at a stated thickness (BM3, and
  BM1 cases 1, 3, 4) wants `"balance"`; one that lets lysis thin it (BM1 cases 2
  and 5) wants a rate-driven law with `detachment_rate=0`.
  **Detachment never runs inward** (`max(u(L_f), 0)`, owner's decision, #1333):
  an inward detachment carries the bulk's particulates (about none) in, emptying
  the film at a pinned thickness; a decaying film thins at its density instead.
  That kink puts the law on two branches, and the AD probe of the coupling
  pattern sees only the seed's, so `coupling_pattern` also probes the rate-free
  `"constant"` law (the thinning branch) and declares the bulk's carried rows
  coupled to every layer (the growing branch's detachment).
  **The solubles get the moving grid too** (`grid_motion_transport`): at zero
  material velocity, the swept face flux `sigma * dL_f/dt` (bulk liquid in at
  the surface as the film grows, pore water out as it thins) and the cell
  dilation. Without them soluble mass appeared or vanished at
  `A_V * dL_f/dt * mean(S)` whenever the thickness moved.
- **Mixing within the matrix (`matrix_diffusivity`).** Advection alone sorts the
  species as sharply as their growth rates differ, because nothing carries a
  population back against the displacement. `matrix_diffusion` adds the Fickian
  flux a one-dimensional model uses in place of resolving that spreading in two
  dimensions. Three things must hold. **One diffusivity serves every carried
  species**, so their fluxes sum to zero at every face and the film stays at
  `biofilm_density`; a per-species value breaks the incompressibility the
  displacement velocity rests on. **Both boundary faces carry no flux** — the
  wall is impermeable, and the surface already sheds at the one velocity the
  thickness balance is written with, so a surface flux would lose biomass
  `dL_f/dt` never accounted for. **It is added after the displacement velocity
  has been taken from the production**, because mixing carries no net mass and
  must not drive the moving boundary. It requires `dynamic_thickness=True` and
  is refused otherwise, since a mature biofilm's attached biomass is held fixed
  and the coefficient would do nothing. Raising it walks a multispecies film
  from the stratification advection alone produces toward an even distribution.
- **The limited advection scheme (`advection_scheme="limited"`).**
  `limited_advective_flux` takes its face values from `limited_face_values`
  (`integrate/finite_volume.py`), never a second reconstruction. Three things
  must hold. **The carried species are rescaled at each face to the upwind
  layer's total**: each species is limited on its own, so the reconstructed
  values stop summing to the density wherever the limiter treats species
  differently, and a face carrying more or less than the density compresses
  the film. **The surface face carries the surface layer outward and the bulk
  inward**, exactly as upwinding does: its downwind side is outside the film,
  so a reconstruction there is an unlimited extrapolation. **The limiter's
  flat-gradient constant is `LIMITER_FLATNESS` of the density**, which keeps the
  limiter differentiable on a uniform film. The wider stencil (two layers
  upwind) is discovered by the coupling pattern's AD probe, which a test
  pins. Upwinding stays the default, since changing it moves BM1/BM3 and the
  golden numbers (owner's decision).
- **A biofilm benchmark's reactor is a mixing volume, not an IFAS tank.** The
  published models report the biofilm flux as `Q(C_in − C)/A_f`, which is the
  biofilm's only if nothing reacts in the bulk; this unit's bulk does react, and
  detached biomass went on degrading substrate there, inflating `J_S` past what
  a film of pure heterotrophs at the stated density can deliver. Reproducing
  such a benchmark means passing every reaction in `biofilm_reactions`, which
  runs them in the layers alone and leaves the bulk a mixing volume. Closing
  this is what moved BM3's heterotroph coverage and COD flux onto the published
  values.
