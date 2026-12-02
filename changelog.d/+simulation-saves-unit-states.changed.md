A simulation in time now saves every unit's state over time, one table per unit
(`results/states/<unit>.csv`), and the plant's boundaries (the influents that
enter it and the streams that leave it) beside the streams it names, so nothing
the solve computed is lost. Set `states: none` (or a list of units) and
`boundaries: false` in the study to save less. A simulate study that names no
stream or observable is now accepted, since it saves these.
