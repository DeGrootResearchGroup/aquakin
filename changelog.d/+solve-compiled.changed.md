`sol.plant` is the `CompiledPlant` the solution was solved on, no longer a `Plant`. It
reads, solves and writes its spec the same way, but it cannot be edited: edit your `Plant`
and solve it again. `PlantSolution(..., plant=plant)` still takes a `Plant`, and compiles it.

Solving a plant now refuses, with a `WiringError` naming the unit, a unit that holds an
attribute which is not one of its settings (declare it as a field), and one whose
`__post_init__` changes a setting each time it runs.
