`Plant.solve` compiles the plant for you (`Plant.compile()`), and only again after an edit.
`sol.plant` is the `CompiledPlant` the solution was solved on, no longer a `Plant`. It
reads, solves and writes its spec the same way, but it cannot be edited: edit your `Plant`
and solve it again. `PlantSolution(..., plant=plant)` still takes a `Plant`, and compiles it.

Solving a plant now warns when you changed a setting of a unit of your own class after
building it, but a value its `__post_init__` worked out from that setting stayed as it was:
the solve uses the old value, as before. Set that value too, or work it out where it is used.
