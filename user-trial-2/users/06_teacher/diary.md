# Diary, Prof. Lindqvist

**Step 1.** README, index, then `custom_flowsheets.txt` ("An activated-sludge line"), found by searching for "sludge age" and "temperature". [GOOD] The page has
almost exactly my plant (tank, clarifier, RAS, WAS, `sludge_age`, `set_temperature(10.0)`).
**Step 2.** `model.summary()` prints parameters with theta and reference temperature: muA 0.8, KNH_A 1, KOA 0.4, bA 0.05 at 20 C, theta 1.10757. [GOOD]
Exactly what I need for the hand formula. `Aeration(do_setpoint=2.0)` holds O at a known value, `size_activated_sludge` help explains V/Qw. [GOOD]
**Step 3.** `try1.py`: my plant (tank 500 m3, waste mixed liquor, IdealClarifier capture 1.0, `set_temperature`) worked first time. `check()` OK; `sludge_age` = 8.00 d as V/Qw. [GOOD]
At 10 C, steady ammonia: SRT 8 d 1.47, 5.5 d 4.97, 5.0 d 9.91, 4.7 d 25.0, 4.0 d 36.75 mg N/L.
[ANNOYING] every new plant costs about 9 s in `solve` even with a compile cache (first one about 20 s with steady state); nothing in the flowsheet page says to change
settings by `params` instead. Found "waste.was" and "tank.T" in `parameter_names()`.
**Step 4.** `try2.py`: one plant, `parameter_values({"waste.was":..,"tank.T":..})`, steady states from four starts. [GOOD] 0.05 s per solve after the first compile; matches the hand formula to 3-4 digits.
[SILENT] From a start with exactly zero nitrifiers, SRT 6 d and 8 d at 10 C is reported `converged=True` (method `ptc->forward`) with ammonia 38 mg/L, although nitrification
is possible there (3.3 / 1.5 from every other start). Mathematically a steady state (feed has no nitrifiers) but unstable. No warning. The A2O paragraph in plants.txt hints at it.
I will always start from the default/healthy sludge. `ss.converged` alone would have fooled a student who warm-starts from a washed-out run.
[ANNOYING] theta printed as 1.10757: rounded, so my hand value at 10 C is 0.002-0.02 mg/L off. Look for the full value.
**Step 5.** `try3.py`: doubled wastage (8 -> 4 d) at 10 C from the steady state, by `params=` in `solve`. Passes 10 mg/L after 10.06 d; same with rtol=1e-9. [GOOD] At 15 and 20 C it does not fail.
`model.temperature_corrections` prints bare tuples `(5, 0.10216662060081136, 293.15, 'T')` with no names: [ANNOYING] I had to guess 5 = muA's index and that the number is ln(theta).
[ANNOYING] each `solve` was 8-9 s (two per case, 16-19 s) for a 14-state plant, much slower than the steady states; I had to cut cases from my script.
**Step 6.** Wrote `exercise.py`: 35 s with an empty compile cache. [GOOD] Well inside 3 min.
**Step 7.** Did not want to trust agreement between the package and a formula alone, so `final.py` holds my own ASM1 in scipy. Ammonia agrees to 0.001 mg/L, failure day 10.056 vs 10.057. [GOOD]
A cruder nitrifier-only ODE of mine gave 9.3 d; I first doubted the package, but the crude one ignored the changing nitrogen uptake by heterotrophs.
[MISSING DOC] No page compares simulation with the textbook SRTmin formula, or says that V/Qw overstates the SRT when `capture_efficiency` is left at its 0.998 default: at V/Qw = 5.00 d the
true SRT is 4.82 d and ammonia 15.7 instead of 9.9. `size_activated_sludge` says "nominal... confirm it", which is fair, but the default would have given me a puzzling 4 % disagreement with the formula.
**Step 8.** Tried the mistakes a student will make. [GOOD] `tank.T: 10` gives "is in kelvin, but 10.0 reads as Celsius; pass 283.15"; `set_temperature(283.15)` the reverse; a wrong name gives "Did you mean: wastage.out?".
[ANNOYING] Two temperature conventions side by side: `set_temperature` in C, the parameter `tank.T` in K. The errors catch it, but I wrapped it in `settings()` for the students.
(One script hung on a stray `cat` of my own: not the package's fault.)
**Beliefs I did not check:** that ASM1's constants (bA 0.05) suit any real plant; I say so in solution.md.
