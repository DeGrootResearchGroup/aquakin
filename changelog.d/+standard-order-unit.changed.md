`read_influent_csv` also refuses a unit it cannot read in a header that names
none of the model's species, whose columns are read in the BSM1 order, unless
`units=` gives that column's unit. `flow [MGD]` was read there as m³/d. A title
line (another number of columns than the data, or text in one cell alone) is
skipped as before.
