# Diary - Tom (text files + aquakin command)
1. Started at README -> plant_files, scenario_studies, influents, plant_evaluation pages. [GOOD] study kinds and 'lab:' feed match my job directly.
   No 'aquakin init'/'new' command (tried 'aquakin init': "invalid choice: 'init'"); templates only from Python or editor. [ANNOYING]
   [MISSING DOC] No complete hand-written flowsheet.yaml in the docs: the 'what-if' works is built only in Python; the file snippet for BSM1 has '...'. 
   (Trial housekeeping: my first 'aquakin catalog' redirect also wrote cat.json under /tmp/claude-0, which the brief forbids; I deleted that file, read nothing there, and used only my folder afterwards.)
2. 'aquakin catalog > catalog.json': 212 kB of JSON; no '--kind' filter, so I needed a one-line python to read it. [ANNOYING] (python -c use #1: convenience only)
3. Read custom_flowsheets 'An activated-sludge line' for wiring and catalog.json for setting names. [GOOD] the catalog help is thorough.
   [MISLEADING] custom_flowsheets says of heat-balance temperature "A flowsheet file cannot hold it"; plant_files and the catalog both offer 'options: temperature_model: heat_balance'.
4. Wrote works/flowsheet.yaml by hand, studies/steady. Ran first time in 9 s. [GOOD] lab: + Q as an expression with constants just works; units {T: degC} too.
   [MISSING DOC] The 'streams:' block of the file and that sha256 may be left out are nowhere shown; I guessed 'streams: {effluent: clarifier.overflow}' and was right.
   kLa120/WAS45 steady: NH4 0.26, NO3 27.9, TN 30.1 mg/L, effluent alk 1.48 mol/m3 (74 mg/L CaCO3). TN far over 18.
   Believed: oxygen saturation 8 mg/L at any temperature is the default (Aeration page); at 13 C real one is ~10.5 but kLa falls by 1.024^-7, the two about cancel, so I left temperature_correction off and treat kLa as the field kLa.
5. Sweep study: 12 runs in 43 s. [GOOD] energies, SRT, limits in one table.
   [ANNOYING] comparison.csv shows clarifier.underflow_Q (2430/2445/2470), not the waste flow; I had to do RAS+WAS myself (docs explain it, one line). 'aquakin study run' prints only 'fresh'; no table on screen, no units in the CSV header. CSV is 39 columns of 16 digits; needed spreadsheet/column.
   RESULT: no cell of the grid meets TN 18 (best 21.1 at kLa 60 / WAS 30). NH4 OK everywhere (<0.5).
6. How to make it 8 C? scenario_studies page says 'winter: {aeration.T: 283.15}'. Tried aeration.T: 281.15 and feed.T_offset: -5 side by side (cold-try).
   [SILENT] aeration.T: 281.15 gives EXACTLY the 13 C results to the last digit, 'finished', 'warnings: []', and comparison.csv prints aeration.T = 281.15 beside them. Reason (custom_flowsheets 'Plant temperature'): the feed carries T, which overrides the tank's. The scenarios page does not mention this. feed.T_offset: -5 works.
   I would have reported a false 8 C result had I not run both.
7. Extra sweep kLa 30-55 (sweep-low): both limits are met only in a narrow window, kLa ~45-55 (e.g. 50/WAS45: NH4 0.55, TN 11.7); at 40 nitrification collapses (NH4 14). So the asked grid contains no compliant cell; I add settings below it. Next check candidates with the daily cycle and at 8 C.
   Limit page read carefully: basis max WITH period = largest period MEAN. "Daily ammonia peak" therefore must be 'basis: max' with NO period; max+period: 1 would silently judge the daily average. [MISLEADING]-prone.
8. candidates (13 C) and candidates-8C, 14 d, 7 runs each, ~1m53 per study. [GOOD]
   Confirmed: 'max' = 0.64 but 'max, period: 1' = 0.43 for the same run (daily mean, not peak).
   Chosen: kLa 50 /d, WAS 45. Passes everything at 13 C and 8 C. kLa 60 fails TN also with the cycle (19.5-20.8).
9. permit-run (simulate) + permit (evaluate), cold-run + cold-permit. Running permit first: clear refusal "the simulate study 'permit-run' is not run; run it...". [GOOD]
   Scenario name 'kla+10pct' refused with a clear message; renamed. [GOOD]
   Two aeration energies for the same run: benchmark formula 444 kWh/d; aeration_system depth 4.5: 216 kWh/d - half! [MISLEADING] nothing in results says which to believe; docs: benchmark 1.8 kgO2/kWh is a FIELD efficiency, blower figure is on clean-water kLa (my alpha is 1). Will check with alpha 0.6.
10. robust (13 C, +/-10 % air, +10 % flow, K_OA 0.8, b_A 0.1): all pass; worst peak 2.55. long-check: days 53-60 same as days 7-14 within 0.1 mg/L.
    [SILENT]/ANNOYING 'states: none' dropped the energy from comparison.csv; I had to run blower-alpha separately (alpha 0.6, kLa 83 clean water: 359 kWh/d; alpha 1: 216; benchmark: 444).
11. Freeze: 'aquakin study freeze studies/permit' -> "fresh, frozen"; snapshot includes the simulation under it. [GOOD]
    Changed aeration volume 2000 -> 1800: all 13 other studies stale (exit 1), permit "fresh, frozen" (exit 0); re-running it on the changed flowsheet gives identical compliance.csv. Restored the file -> all fresh again. Label-only change stays fresh. [GOOD]
    [MISLEADING] plant_files says check "names what changed"; it says only "the flowsheet has changed", not which unit/setting. Must be diffed by hand.
    A kla change in the file marks permit-run stale though that study overrides kla itself. [ANNOYING]
    [MISLEADING] CLI: 'run' on existing results says "run it with replace=True" - the flag is --replace.
    The frozen simulation is only inside permit; studies/permit-run itself still follows the flowsheet and went stale - surprising at first, but documented.
12. Mistake tests: 'stream:' for 'streams:' refused; T: 13 without units refused with "13.0 reads as Celsius; pass 286.15". [GOOD]
Python use: show.sh and two inline snippets only to print columns of CSV/JSON; no page said there was a command for it. No aquakin Python API used.
