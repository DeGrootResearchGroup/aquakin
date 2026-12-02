A `HydraulicDelayUnit` whose `flow_outputs` is called without its state raises a
`ValueError` naming the unit, as a storage tank and a storage-fed SBR already
do, and `ad_union` given `n_states=0` raises a `ValueError` instead of
returning `None` for its pattern.
