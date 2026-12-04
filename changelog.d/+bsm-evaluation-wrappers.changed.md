`evaluate_bsm1` and `evaluate_bsm2` now compute their figures through
`evaluate_plant`, and give the same numbers. The BSM2 carbon dose counts every
dosing unit's COD rather than only a unit named `external_carbon`, and
`build_bsm2` registers the stream `thickener_underflow`.
