Model files, studies, scenarios and saved results are now read as YAML 1.2,
as flowsheet specs already were. A species or parameter named `NO`, `ON`, `Y`
or `N` no longer needs quotes (YAML 1.1 read it as a boolean and the model
failed to load); only `true` and `false` are booleans, and a number written
`1e-5` is read as a number. Files aquakin writes quote any name an older YAML
1.1 reader would misread, so they stay readable by other tools.
Ten shipped models (`adm1`, `asm2d`, `asm2d_chemp`, `asm2d_tud`, `asm3`,
`asm3_biop`, `ozone_bromate`, `uv_h2o2`, `precipitation_metal_phosphate_bounded`
and `precipitation_metal_phosphate_equilibrium`) write some numbers that way, so
their content hash changes although their values do not: a saved flowsheet or
study that uses one reports the model as changed, or its results as stale, once;
run it again to clear it.
