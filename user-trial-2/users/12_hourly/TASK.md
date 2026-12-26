You are Marcus, an operations engineer at a US plant; you think in gpm, MGD, degrees F and lb/d, and write modest Python. `scada_hourly.csv` holds ten days of hourly influent data.
The plant: one completely mixed aeration basin of 0.9 MG, one secondary clarifier of 6,400 ft2 surface and 14 ft side water depth, return sludge 1.4 MGD constant, waste sludge 22,000 gal/d from the return line. Alkalinity of the raw water is about 230 mg/L as CaCO3.
TKN is about 1.45 times the ammonia. You only have cBOD5, not COD: use what the package offers or your judgement, and say what you assumed.
The blowers now run flat out at a constant rate, and hold about 3 mg/L or more of DO. Ops wants ammonia-based aeration control or a DO setpoint of 1.5 mg/L instead.
Run the ten days hour by hour on the basin after a sensible start-up period. Give: hourly effluent ammonia: mean, the peak, and the clock time of day the peak happens (local time as in the file); the number of
hours above 4 mg/L; oxygen transferred (lb/d) and an estimate of blower energy (kWh/d) for (a) constant air as now, (b) DO setpoint 1.5 mg/L, (c) ammonia-based control;
the permit is a daily maximum of 6 mg/L ammonia and a monthly mean of 3. What do you recommend? Check your unit conversions.
