A plant's solution from a script can be saved as a study saves its results:
`sol.save(folder, streams=..., observables=...)` writes every unit's state
over time, the plant's inlets and outlets, the streams and measured channels
named, the final state, the parameters, and the index and statistics, the same
files, byte for byte, as a `simulate` study's run. `aquakin.load_results(folder)`
reads them back a slice at a time (`.read(table, columns=, t=, every=,
stats=)`), with the reader `aquakin.study.read_results` uses, and opens a
study's `results/` folder too.
