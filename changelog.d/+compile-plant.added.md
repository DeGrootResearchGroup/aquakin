`Plant.compile()` builds a `CompiledPlant`: the plant's structure, worked out once and
never changed. It solves, reads, calibrates and writes its spec as the plant does, no later
edit of the plant reaches it, and an edit of the compiled plant itself is refused.
`Plant.solve` does not use it yet, so compiling first is optional and changes no result.
