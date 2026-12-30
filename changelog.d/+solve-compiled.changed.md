`Plant.solve` compiles the plant for you (`Plant.compile()`), and only again after an edit.
`sol.plant` is the `CompiledPlant` the solution was solved on, no longer a `Plant`. It
reads, solves and writes its spec the same way, but it cannot be edited: edit your `Plant`
and solve it again. `PlantSolution(..., plant=plant)` still takes a `Plant`, and compiles it.

Solving a plant now warns when you changed a setting of a unit of your own class after
building it, but a value its `__post_init__` worked out from that setting stayed as it was:
the solve uses the old value, as before. Set that value too, or work it out where it is used.

A subclass of `Plant` that overrides a method a solve uses, such as `initial_state`, no longer
changes the solve, which runs on the `CompiledPlant` with `Plant`'s own methods. A warning
names the method when a solve would have used it: pass what it changes to the solve, as
`y0=` or `params=`.
