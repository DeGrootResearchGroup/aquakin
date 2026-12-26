# Diary - Dana, winter upgrade

1. Started at README, index, then "Building a flowsheet" (custom_flowsheets) and "Influents".
   [GOOD] The as_line example is exactly my layout (anoxic + aerobic + nitrate recycle + clarifier + waste), incl. how to
   get SRT and temperature. [GOOD] characterize_influent takes exactly my lab data (COD, filtered COD, TKN, NH4, alkalinity as CaCO3).
   [GOOD] vv_asm1 page is honest: Zele plant at 10.5 C, effluent ammonia 1.5 g/m3 above measured with defaults.
2. Printed the asm1 model. [ANNOYING] print(model) dumps hundreds of lines of internals; model.summary() is what I wanted.
   Read summary: muA 0.8, bA 0.05 at 20 C, both theta 1.108. So at 9 C muA=0.26, bA=0.016 /d. My textbook (Metcalf 5th/WEF) uses
   muA 0.9, theta 1.072, bA 0.17 theta 1.029, i.e. much more decay. Must check my sizing against that; page vv_asm1 doesn't warn on low bA.
3. TSS is 0.75 x particulate COD. [MISSING DOC] Raw sewage, no primaries: influent mineral solids (grit/silt, ISS) are not in ASM1, so
   MLSS and waste sludge exclude them. Nothing in the influent or evaluation page says this. I'll add them by hand.
   Also ASM1 has no soluble unbiodegradable organic N, so effluent TN is ~1-1.5 mg/L low.
4. characterize_influent worked first time; states sum to 520 COD. [GOOD] XI+XP=95 (18% unbiodegradable particulate), reasonable raw sewage.
   [MISSING DOC] The API page says "see the module docstring for the scheme" but the page doesn't show it; found it only via Python.
   ISS: I estimate raw ISS 50 mg/L (TSS ~ 260, VSS/TSS 0.8).
5. Building plant.py from as_line, but wasting mixed liquor (Qw=V/SRT), DO control at 2.0.
6. Built first try, check() OK, steady state in 11 s. mass_balance refuses a steady state (one time) with a clear message telling me
   to solve 1 day from it. [ANNOYING] small: oxygen demand (kg/d), a basic design figure, isn't in evaluate(); need the balance or kLa x deficit x V.
7. First run (22,000 m3, SRT set 22 d, 9 C): NH4 0.80, NO3 5.2, TN 9.7, alk 103, MLSS 2150 (+ISS), waste 2145 kg/d, effluent TSS 33 (my guessed
   capture 0.9925 was too low), SRT 18.2 because effluent solids count. Balance closes to 1e-12. [GOOD]
   Hand check: XB_H per steady-state yield 0.67/(1+0.0975*18)=0.243 kg/kg bCOD vs model 0.248. Believed.
   [GOOD] sludge_age summary lists wasted and effluent solids separately.
8. Now I fix effluent TSS at 12 mg/L by back-computing capture; add ISS by hand; sweep SRT and anoxic fraction for V giving ~3500 mg/L total.
9. Sweep (sweep.log) at 9 C, all converged by ptc, smooth. (First attempt overran my 2-min shell limit; about 20 s per design point because of
   my fixed-point loop on SRT and effluent TSS - [ANNOYING]: no way to ask for a target SRT, the docs say "adjust the wastage".)
   NO3 ~5.2 = nitrified/(1+R) with R=4, as by hand. NH4 0.8-1.0 at aerobic SRT 12-14 d; 2.0+ at 8 d. Choose SRT 20 d, V 18,000 (30 % anoxic).
10. Next: oxygen for the client, both seasons, from the balance and by hand kLa*(Cs-DO)*V.
11. Oxygen: the mass_balance "gas" term for COD says 3821 kg/d at 9 C; my kLa*(Cs-DO)*V says 4785 kg/d. plants page describes the gas term as
   "oxygen transferred by aeration, ... nitrogen gas from denitrification". [MISLEADING] A reader who takes the COD gas as the oxygen
   demand undersizes the blowers by 20 %. Difference 964 = 1.714 x N2 (562 kg N/d): N2 carries negative COD (nitrate at -32/7).
   Hand: 3473 COD oxidized + 4.57*638 nitrified - 2.86*562 denitrified = 4782. So 4785 is right. Nearly believed 3821.
   signals_at gives the CLEAN kLa at 20 C; I needed x1.024^(T-20) and the Cs ratio by hand. Documented, but no ready kg O2/d.
12. [WRONG TURN] aquakin.oxygen_saturation doesn't exist, it is aquakin.plant.oxygen_saturation (Aeration page doesn't say where).
   Same total SRT kept in summer (same volumes, same Qw). Go to 25 % anoxic (4500/13500) - anoxic NO3 already 0.3, so volume isn't limiting.
13. Robustness: other nitrifier kinetics, peak month, DO 1.5, inerts, weaker carbon, real settler, diurnal.
14. sens.log. Base robust to temp 7 C, DO 1, Rint 2. Textbook (M&E) nitrifiers 0.86 vs 0.67: agree. [GOOD] InfluentFractions / parameter_values
   ("asm1.muA") overrides easy. But pessimistic nitrifiers (muA -20 %, bA x3) give NH4 3.0: fails. And +20 % load takes MLSS to 4,370.
   So raise volume to 20,000 (5,000 + 15,000), aerobic in 3 compartments. The model is silent that its default bA is low.
   Concern [SILENT]: ASM1 nitrifies regardless of alkalinity; need to judge alkalinity by hand (no warning from package even if it goes <0).
15. final.py/dyn.py ran. My "O2 check" does NOT close: balance route 4440 vs kLa route 4796 (8 % apart). And my earlier entry 11 was circular:
   the "562 kg N2" there was backed out from the gap, real N2 in the balance is ~360. [STUCK] Must settle which is right before signing an oxygen number.
16. Settled (o2chk.py): OUR from model.dCdt + DO carried in/out = 4796 exactly = kLa route. The COD "gas" of 3824 excludes nitrogen: it is
   oxygen less (4.57 x 438 nitrified - 2.86 x 360 denitrified). True hand sum from streams: 3795 + 2002 - 1030 + 29 DO = 4796. Oxygen = 4796 kg/d.
   So the 3821-as-oxygen reading in 11 is the trap [MISLEADING]; entry 11's nitrogen numbers are wrong, its 4785 right. ComponentBalance.gas text
   "left as gas / via an untracked electron acceptor" doesn't tell you it isn't the oxygen supplied. Cost me 3 steps.
   Also dCdt fails with numpy parameters: "'numpy.ndarray' object has no attribute 'at'" [ANNOYING].
17. Diurnal run (+/-30 % flow, +/-20 % strength, 9 C): mean NH4 0.72 mixed / 0.25 in 3 compartments; no surprise. [GOOD] InfluentExpression easy.
18. Final numbers with a 1000 m2 Takacs settler: same biology, effluent TSS 16 (19 at +20 % load). O2 by hand 4796 = kLa route 4796.
   Things I believed unchecked: BSM settling velocities (my sludge may settle worse), the SUMO default fractions, ISS 50 mg/L, 0.75 g TSS/g COD.
