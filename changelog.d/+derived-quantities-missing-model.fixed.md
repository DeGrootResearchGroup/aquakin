`derived_TSS`, `derived_COD`, `derived_BOD` and `derived_TKN` given a
concentration array without `model=` raise a `TypeError` asking for the model,
instead of an `AttributeError` about `None`. A storage-fed `SBRUnit` or a
`StorageTank` whose `flow_outputs` is called without its state raises a
`ValueError` naming the unit.
