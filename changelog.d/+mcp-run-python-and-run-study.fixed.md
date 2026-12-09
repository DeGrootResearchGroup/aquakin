`aquakin mcp`'s `run_python` stops everything a script started when it times
out, reads output that is not UTF-8 instead of failing, keeps only the end of a
long output in memory, lets a script import the project's own modules, and
refuses a `save_as` path that leaves the project through a link or `..`.
`run_study` no longer reports a run that began and then failed as one that
never started.
