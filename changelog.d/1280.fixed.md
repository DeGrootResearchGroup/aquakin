`sludge_metrics`, and so `plant.sludge_age`, `evaluate_plant` and
`evaluate_bsm2`, evaluate the influent once over every save time instead of
once per save time joined with `jnp.stack`. That stack compiled a program with
one operand per save time: on a 609-day BSM2 run saved every 15 minutes (about
35,000 times) its compile ran past 36 GB of memory, and the evaluation now
takes about 30 seconds. The values are unchanged.
