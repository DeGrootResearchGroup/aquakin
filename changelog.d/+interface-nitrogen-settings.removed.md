The `fnaa`, `fnxc`, `fnbac`, `fxni` and `fsni_adm` settings of `ASM1toADM1` and
`ADM1toASM1`, which the interfaces now read from the models' parameters. A
flowsheet saved with them, as every one that links ASM1 and ADM1 was, still
opens when each saved value equals the one the interface reads; saving it again
drops them. A value that differs is refused, with the parameter to set instead.
