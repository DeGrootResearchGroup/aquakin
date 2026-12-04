The HOBr acidity constant of the `ozone_bromate` model is now one model-level
parameter, `pKa_HOBr`, shared by both hypobromite reactions; it was
`O3_OBr_oxidation.pKa`. Its value is unchanged (8.8). Code or saved calibrations
that address the old name must use `pKa_HOBr`, and the model's parameter vector
now starts with it, so a parameter looked up by position has moved by one.
