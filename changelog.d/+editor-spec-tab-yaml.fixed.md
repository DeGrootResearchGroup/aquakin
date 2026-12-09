The flowsheet editor's Spec tab now shows exactly the YAML that Save writes. It
used its own YAML 1.1 writer, so a name such as `1e5` appeared unquoted there,
although aquakin reads it back as a number under YAML 1.2.
