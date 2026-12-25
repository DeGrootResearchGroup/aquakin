The descriptions of `precipitation_metal_phosphate_bounded` and `asm2d_chemp`
now say where the bounded precipitation driver is stiff: when a metal dosed in
excess of the phosphate drives an ion far below its solve tolerance, where a
dynamic solve can stop with a `StepCollapseError`. This text changes no number
either model gives (other corrections do), but it changes their model
fingerprints, so a study saved with either model shows as stale until it is run
again.
