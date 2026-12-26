`plant.check_units()` names a rate constant whose unit cannot be read, and says when a
model's rate constants are on different time units, instead of asking for units that
were declared. Loading a model warns when its `T` is declared in a unit that is not a
temperature aquakin reads (`deg C`, `degF`), since `arrhenius()` takes it in kelvin.
The unit reader takes `atm` (101 325 Pa).
