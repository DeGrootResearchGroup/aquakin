`plant.check_units()` names a parameter whose unit cannot be read in a rate, and says when a
model's rate constants are on different time units, instead of asking for units that
were declared. Loading a model warns when its `T` is declared in a unit that is not a
temperature aquakin reads (`deg C`, `degF`), since `arrhenius()` takes it in kelvin.
The unit reader takes `atm` (101 325 Pa), and `dimensionless`, `unitless` and `none` for
a pure number.
