A plant with an IFAS / MBBR unit can now be read back from its spec. Writing it
worked, but `Plant.from_spec` (and saving the spec to a file) refused it, saying
the unit's biofilm `diffusivity` could only be set from Python, although the
spec never set it.
