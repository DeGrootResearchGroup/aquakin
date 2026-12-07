New shipped model `asmn_n2o`: the Activated Sludge Model for Nitrogen of
Hiatt & Grady (2008), with four-step heterotrophic denitrification through NO
and N2O, combined with the two-pathway ammonia-oxidizer N2O model of Pocquet et
al. (2016). It keeps the ASM1 state names, so it runs in `build_bsm1` with N2O
and NO stripped by `Aeration(stripped=...)`. The nitrogen demand that drives
assimilative nitrate reduction is written in consistent units (g N), which the
published equations are not.
