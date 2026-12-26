# Diary: Sofia, plant superintendent, flowsheet editor only

1. Read "Flowsheet files, studies and the editor". The first two thirds are Python and YAML; the editor section is far down the page and is a list of
   features, not a "draw your first plant" walkthrough. [MISSING DOC] no step-by-step from an empty canvas, no word on how to enter COD/TKN/alkalinity.
2. Started `aquakin-ui --no-browser --port 8708`, opened the printed address. Clean screen, palette with names I know (Influent, Activated sludge tank, Secondary clarifier). [GOOD]
3. Double-clicking a palette item does nothing; the hint "Drag a unit onto the canvas" is there, dragging works. (Tool note: my robot mouse cannot do native drag-and-drop, so I fired the
   same drag events by script; not a fault of the package.) Units landed far from where I dropped them the first time (the view re-fits after the first unit). [ANNOYING]
   The Activated sludge tank has "Zones" and an "Internal recycle" field, so one box could be my anoxic + aerobic tanks. Good vocabulary. [GOOD]
   Temperature is in K ("Condition T 293.15 K"). A superintendent thinks in C. [ANNOYING]
4. Influent form: flow Q and T fine, then 13 boxes SI, SS, XI, XS, XB_H... I do not have any of these; I have COD, TKN, ammonia, alkalinity. Below them, unexplained, "Lab: + Add a value"
   with empty "name" and "value" boxes and no list of the names. [ANNOYING] I found on the Influents page (after pages of Python) that the names are total_cod, tkn, ammonia, alkalinity
   (alkalinity in mg CaCO3/L, exactly what I have) and that they belong in the "Lab" field. [GOOD] once found.
5. Tried what I would type first: names COD, TKN, ammonia, alkalinity and T = 14.
   -> red text: "lab: 'COD' is not a measurement. The measurements are total_cod, tkn, ammonia, nox, alkalinity,..." then "the influent's T, without units={'T': 'degC'}, is in kelvin, but 14.0
   reads as Celsius; pass 287.15 for 14 °C." Both told me exactly what to type. [GOOD] The wording "units={'T': 'degC'}" is programmer talk, and the form could just take C. [ANNOYING]
6. Read "Activated-sludge tanks of several zones". It is written for exactly my plant: anoxic zone, aerobic zone with "DO setpoint", internal recycle as one number. One box instead of tanks + mixer + pump. [GOOD]
   Filled in zones anoxic 600, aerobic 1800 aerated DO 2, internal recycle 15000. For the return sludge I needed a second inlet: under More settings "Input port names" I typed "feed, ras" and
   two inlets appeared. Nothing in the form says so (placeholder "in (default)"); I got it from the Python example. [MISSING DOC]
   The two empty zones I had added before were dropped without a word when I clicked elsewhere. [SILENT] Small.
   DO setpoint box shows no unit (other boxes do). "Aeration: None" stays on screen although the zone is aerated: confusing. [ANNOYING]
   Tank "Condition T" says 293.15 K (20 C) while my influent is 14 C. Which one counts? The form does not say. The "Building your own flowsheet" page says the inflow's temperature wins. To be checked in the results.
7. Moved units with the mouse, fine. [GOOD] Secondary clarifier wants Area and Height ("'area' is required"). My task sheet had neither. I assumed 500 m2 x 4 m (about 10 m/d overflow rate, a normal value).
   The form gives no typical value or help text. There is no "return sludge" or "waste sludge" box: only "Underflow Q". From the "activated-sludge line" page: underflow = RAS + WAS (5000+110 = 5110),
   and a Setpoint splitter after it. That page is Python only. [MISSING DOC]
8. Setpoint splitter: "Output port flows", grey text "set: 0 (default)". Typed 5000 -> "write each entry as 'name: value' (not '5000')"; "ras: 5000" worked and the outlets renamed themselves ras / was. [GOOD] error, odd field. [ANNOYING]
   Noticed only now: when a field is focused, a help text about it appears at the very BOTTOM of the panel, below the fold on long forms (I had missed it for all earlier fields). [ANNOYING] So correction to 4, 6, 7: some help exists, where I did not see it.
   I named the overflow "effluent" and the waste "wastage" from drop-down lists of ready names. [GOOD]
9. Wired by dragging port to port; Checks tab: "None: aquakin built every unit and the plant", product streams clarifier overflow and waste, 1 recycle found by itself. [GOOD]
   Help for "Condition T" is "Spatially-uniform condition values of every zone (e.g. {"T": 293.15})": useless to me, and does not say that a feed temperature overrides it. [MISLEADING]
10. Typed my_plant.yaml in the top box, Save -> "saved /opt/trial/users/08_editor/my_plant.yaml". [GOOD] Looked at Model tab: "The model's own values"; full of chemistry, left it alone. It does not say (visibly) at what temperature the values hold.
11. Pressed Simulate.
   -> about a minute later a table opened: effluent COD 36.0, TKN 2.48, NOx 4.90, TN 7.38, TSS 10.8; 14.00 C, so the influent temperature was used, not the 20 C in the tank form. [GOOD] First run worked, no hunting for settings.
   Ammonia is NOT in the "Measured" table; it is SNH = 0.80 under the folded "Flow and species". Ammonia is what my permit is about. [ANNOYING] I believe SNH = ammonia-N because the influents page used it so.
   MLSS is nowhere: only streams leaving the plant are shown. [WRONG TURN] looked for it; must Edit the study.
   Files saved are .yaml, although the panel has a "Results tables (CSV)" choice. Nothing I can open in Excel, no export button in the results window. [MISLEADING]
12. The page "Comparing scenarios: what-if studies" is my question exactly (waste, winter, permit limits). [GOOD] It is written as YAML files and Python, not as clicks in the editor. [MISSING DOC]
13. Edit study: long form but plain; picked stream "activated_sludge_tank1_aerobic.out" from a list, added TSS. My label "Aeration basin" is not used in the list, only the identifier I could not change (greyed). [ANNOYING]
    Card says "stale: the study's settings have changed"; Run asks "Replace the results?" with "Copy first". [GOOD]
    -> MLSS (TSS, aerobic zone) 3,090 g/m3, DO 2.00. My own check: solids into clarifier 10,000 x 3,090 = solids out 5,110 x 6,037 + 4,890 x 10.8. Balances. SRT about 2400x3090/(110x6037+4890x10.8) = 10.3 d. I believe it.
14. New study -> kinds; "Scenarios" is last and hidden below the fold of the list, no scroll hint. [ANNOYING] small
15. Scenario form. "Add a value" -> parameter drop-down: 38 names, first 19 are asm1.muH, asm1.KS...; mine ("clarifier1.underflow_Q", "activated_sludge_tank1_aerobic.T") come after. No units or descriptions
    beside them, my labels not used. [ANNOYING] There is no "waste flow" to change: only underflow_Q = RAS + WAS, so 80/110/160 become 5080/5110/5160 (page "Comparing scenarios" explains this trick). [ANNOYING]
    For winter I follow the page's example "winter: {aeration.T: 283.15}": I set T of both my zones to 282.15 K.
16. Limits: "effluent SNH 3 mean", "effluent TN 15 mean": easy. [GOOD] Create, Run -> all four runs in well under a minute, one table with MLSS, SRT, energy, limits passed: just what I wanted. [GOOD]
17. BUT winter_9C came out identical to waste_110 to every digit: SNH 0.8017, TN 7.375, MLSS 3,095, "compliant true", "4 of 4 met every limit". The table shows aerobic.T = 282.1 for winter, which looks as if it had been
    used; only the line "effluent.T 14.00" gives it away. No warning anywhere. [SILENT] [MISLEADING] If I had read only the headline I would have told my manager winter is safe. Cause: my influent has its own temperature, which
    overrides the tank's (one sentence in the "custom flowsheets" page); the scenario page's own winter example uses the tank T because its feed has none.
    Way out: in the parameter list there is influent1.T_offset; the Influents page mentions it only in passing ("a feed that carries a temperature has its T_offset"). I use -5 (14 -> 9).
18. With T_offset = -5: effluent 9.00 C now. Winter ammonia 1.12 / 2.11 / 12.96 at waste 80 / 110 / 160; TN 7.57 / 7.94 / 15.69. "5 of 6 met every limit". Believable: nitrifiers wash out at short sludge age in the cold. [GOOD]
    The table is wider than the window: the sixth column, the ONLY failing one, is cut off with no visible sign that there is more to the right. [ANNOYING] Also a meaningless row "effluent.T.load 68,880", and limits appear as "limit_1", "limit_2"
    instead of "ammonia <= 3". [ANNOYING] SRT says 12.5 d, my hand sum on the tanks only gives 10.3 d; it does not say which sludge it counts. [MISSING DOC?] checking the page.
19. Save, close everything, reopen with Open.
    The wide table can be scrolled sideways, but then the row names scroll away. [ANNOYING]
    Reopen: pressing Open gives red "type the path of a flowsheet file to open": no file chooser, no recent files (in the browser version). I had to remember and type the name. [ANNOYING]
    After typing the name: drawing, both studies ("fresh") and all results are back, same numbers. [GOOD]
20. Something for the manager. No Export/Print/Copy button on the results or drawing. comparison.csv is in studies/waste_and_winter/results. For a picture, the scenarios page says a "sweep" draws charts with the limit as a line, so I set one up: waste x temperature.
    -> 12 runs in about a minute; winter ammonia 2.11 at 110, 3.05 at 125, 4.80 at 140, 12.96 at 160 m3/d. So in winter the ceiling is just under 125 m3/d. Charts at the bottom of the results. [GOOD]
    Column titles are "5080.0,-5.0"; charts are titled "limit_1", x axis is underflow 5,080-5,160: I must explain to my manager that this means waste 80-160 and that T_offset -5 means 9 C. [ANNOYING]
21. Chart shows what I want; picture kept as manager_ammonia_vs_waste.png by snipping the screen (there is no save/export button; "Close" is the only button). Titles and legends overlap in the small charts and the last axis label is clipped ("5,16"). [ANNOYING]
22. Wanted to test my guess of the clarifier size without touching my project: changed area to 350 and influent to 9 C, typed a new name (check_small_clarifier_winter.yaml) in the top box and pressed Simulate.
    [SILENT] [MISLEADING] It ignored the name I typed, put the old one back, and SAVED THE EXPERIMENT OVER my_plant.yaml (area 350, T 282.15 in the file) before asking "Replace the results of simulation_my_plant?". Pressing Cancel there
    kept the results but not my plant file. The other cards turned to "stale: the flowsheet has changed", which is how I noticed. The right order is: type name, press Save, then Simulate. No "Save as".
    Recovered: retyped the name, Save, then Simulate -> new file and its own study. [GOOD] Reopened my_plant.yaml, set area 500 and 287.15 back by hand; the study cards went back to "fresh" by themselves. [GOOD]
    Check result: 350 m2 at 9 C, waste 110: ammonia 2.21, TN 8.24, TSS 13.8 (500 m2: 2.11, 7.94, 11.3). Clarifier guess hardly matters for nitrogen, some for TSS. It also confirms the T_offset route, as here I set the influent itself to 9 C.
23. Stopped the server and browser.
