`sludge_metrics` given a `reactor_units` entry with no fixed volume (a
splitter, say), and a custom temperature model whose `tracked_units` lists
such a unit, raise a `TypeError` naming the unit instead of an
`AttributeError` about `volume`.
