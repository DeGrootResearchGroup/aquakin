A stream a simulation in time did not save, such as the return sludge or the
flow between two tanks, can be read afterwards: `read_results(path,
"stream:<name>")` rebuilds its flow, temperature and species from the unit
states the run saved, exactly as the run would have written them. It needs
every unit's state saved and the study fresh (or frozen), and says why when
either is missing. The `aquakin mcp` `query_results` tool takes the same table
name.
