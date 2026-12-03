`aquakin.study.estimate_results(path)` says how many rows, columns and bytes a
study's run will write before it runs, and warns above 200 MB with what to save
less of. The editor shows the warning when a run starts (the run goes ahead),
and `aquakin mcp` gains an `estimate_results` tool.
