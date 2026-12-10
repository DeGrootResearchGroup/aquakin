A flowsheet file can name the plant's temperature model:
`options: temperature_model: heat_balance` gives every finite-volume unit a
first-order heat balance (`HeatBalanceTemperature`), as
`build_bsm2(temperature_model=HeatBalanceTemperature())` does, and `algebraic`
(the default) keeps the instantaneous flow-weighted mixing. `Plant.to_spec`
writes it and `Plant.from_spec` reads it, so a heat-balance plant now saves and
rebuilds where it used to be refused. A flowsheet that leaves it out keeps its
fingerprint, so studies of it stay current.
