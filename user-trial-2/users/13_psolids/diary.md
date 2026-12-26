# Diary - Piotr, bio-P plant with inorganic solids

1. Read README, docs front page, searched docs for "inorganic", "ISS", "TSS". There is `build_a2o` on ASM2d - close to my plant.
   [MISSING DOC] No page says a word about influent inorganic suspended solids (ISS/grit/clay). Only state that could hold it is `XTSS`.
   [GOOD] model catalogue, `Aeration`, `Limit`, `size_activated_sludge`, `sludge_age` easy to find.
2. `model.tss_weights()` as quoted by the `derived_TSS` page ("Each species weighs its `tss_weights()` factor"):
   `AttributeError: 'CompiledModel' object has no attribute 'tss_weights'` [MISLEADING] page does not say where the function lives.
3. Tried `TakacsClarifier("c", asm2d, area=900, height=4, underflow_Q=...)` as in the "Flows" example of the flowsheet page:
   `ValueError ... particulate species ['XB_H','XB_A','XP','XND'] not in model species [...]`. [ANNOYING] defaults are ASM1's even when the model is ASM2d;
   the message lists species but does not say what `tss_factors` to give. The doc mentions `lumped_tss_settler_factors()` for exactly this, but it is
   nowhere in the reference [MISSING DOC]. Got out by building `build_a2o` and printing the attributes of its clarifier.
4. That print showed `tss_factors = {..., 'XTSS': 0.0, 'XMeOH': 1, 'XMeP': 1}`. So the settler's velocity comes from the sum of the particulates and IGNORES
   whatever extra I put in XTSS. Same with `derived_TSS`: XI=60, XS=200, XTSS=300 -> 195, not 300. [SILENT] [MISLEADING]
   (docs, model_format: "the measured TSS and the clarifiers read it" [XTSS] - false for the settler's velocity here.)
   `a2o_influent` doc even says overrides can give XTSS - so a person would do XTSS = particulates + 90 and believe it.
   Decision: test both the obvious way and one where the settler sees the clay, and compare.
5. My TKN 36/TP 6: asm2d default contents give TKN 39.8 and TP 8.0 for my COD fractions with measured NH4 and PO4. Must lower iN_/iP_ of XS and SF. (hand calc.)
   `characterize_influent` is ASM1 states only, so no help for a P model. [MISSING DOC]/gap
6. `Aeration(do_setpoint=2.0)` on ASM2d: `ValueError: 'aer' aeration species 'SO' is not in the model.` [ANNOYING] - clear, fixed with species="SO2" (seen from build_a2o). Third ASM1-only default.
7. try1: `evaluate`, `sludge_age` work on my own ASM2d flowsheet once streams have the right names [GOOD]. `steady_state` converged first time, 22 s [GOOD]. Qw=200 gave SRT 21 d, so more wastage.
   `plant.mass_balance(sol)` on a steady state: `ValueError: mass_balance needs a solution over a window of time...` [ANNOYING] but message tells the way out.
8. try2, Qw=360, clay as extra XTSS, settler set as build_a2o sets it ("naive"), nothing warned:
   [SILENT] [MISLEADING] ONE `evaluate()` REPORT CONTRADICTS ITSELF: `ev.effluent["TSS"]`=18.5 (with clay; 11.9 without) but `ev.sludge["production"]`=1822 kg/d and
   `ev.sludge["MLSS"]`=2607 - to the digit the same as WITHOUT clay. XTSS in the tank says 4051, wastage 360*7849/1000=2826 kg/d. 1003 kg/d of sludge missing, `notes` empty.
   `sludge_age(sol)` and `derived_TSS` the same (SRT 11.88 in both). Had I read only `evaluate`, I would have signed "clay raises effluent TSS, not MLSS or sludge".
   Also XAUT, XPAO in the effluent identical with/without clay => settler did not feel the clay, effluent TSS 18.5 is wrong too (settling velocity at 2.6 g/L instead of 4.1).
9. Two ways to make the settler see it: (A) `tss_factors={'XTSS':1, rest 0}`; (B) put clay in XMeOH as well as XTSS and set kPRE=kRED=0 so it does not react.
   Both give the same plant (XTSS aer 4106, effluent TSS 14.52, NH4 2.194). In B `derived_TSS`, `evaluate`, `sludge_age` all include the clay (MLSS 4101, production 2866). I use B. [GOOD] two routes agree.
   The trick (B) is chemistry abuse; nobody told me of it. A plain inert "XISS" would be the right thing.
10. `final.py` written: feed closes to COD 420/TKN 36/TP 6; clay balance closes 1080.00 = 58.56 + 1021.44; P balance 72.0 closes; XTSS = sum of parts to 2e-7. [GOOD]
    Noticed `sludge_age` SRT counts the clarifier blanket too (documented in its notes). On tanks alone the same plant is 10.4 d, which matters for the 4500 rule - test it.
11. sens.py: 1-day `mass_balance` closes COD, N, P to 1e-14 [GOOD] but it has no solids/TSS line, so it says nothing about the clay [MISSING]; I did that by hand.
    XMeOH with kPRE left on (what one would do without thinking): clay precipitates phosphate, ortho-P 0.10 instead of 0.18, MLSS 3822 instead of 3956, no warning [SILENT].
    At 12 d on tank solids only, MLSS is ~4500, just over the limit. Poorer settling (rh +50%) gives effluent TSS 48. So "yes" is conditional.
    Background run took ~3 min; two cases fell back `ptc->forward` (47-55 s), still converged.
12. Number I doubt: ortho-P 0.18 mg/L (uncalibrated ASM2d, steady load, lots of VFA+fermentation). Number I first believed: evaluate's MLSS/production in the XTSS way - wrong by 1.5 g/L and 1000 kg/d.
