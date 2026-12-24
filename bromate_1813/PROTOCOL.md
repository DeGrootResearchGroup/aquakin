Fixed before any variant was run.
Variants
 a     shipped
 b01   explicit Br, BrO. Pinkernell 2001 Table 1 as used by its authors (rxn 5,9,10,12,14,18; not 13, not 6)
 b98   explicit BrOH-,Br,Br2-,BrO,BrO2: von Gunten & Oliveras 1998 Table 2 as used (rxn 18 dropped) + O3+Br (44) + NOM sink
 b94   explicit, von Gunten & Hoigne 1994 Table 2 rxn 11-27 as used (Br2- + OBr- kept, no Br+O3, no NOM)
 c01   algebraic lump of b01 (Br, BrO at quasi-steady state)
 c98   c01 plus Br + OBr- -> BrO + Br- (1998 rxn 19)
All variants keep the shipped direct-ozone, ozone-decay and carbonate reactions and constants.
Br + NOM sink, s-1 (k x [NOM]):
 laboratory batches (Haag 1983; vG&H 1994): deionized water, so 0
 pilot (Krasner water, DOC not in the held papers): 0 / 2e3 (P&vG fit 1e9 x 2e-6 M, DOC 2.4 mg/L) / 1e4 (5x)
Pilot base inputs = those of the page's one-off: pH 8, pKa_HOBr 9, C_T 2.5 mM, OH_scavenging 0, dose and exposure of Table 3.
Pilot OH sink by NOM: 0 (the authors' set) and 4.8e4 s-1 (2e4 L/mg/s x 2.4 mg/L).

--- CO3- + DOM (fixed before any run of it) ---
CO3- + DOM -> sink, 40 L/(mg DOC s) (Larson & Zepp 1988), untuned. Pilot DOC not in held papers: 1, 2.5, 4 mg/L.
Primary (DOM both): DOM also takes OH, 2.5e4 L/(mg DOC s) (same paper), as OH_scavenging. The model has no measured Rct and no
 fitted OH scavenging, only O3 + OH- initiation and carbonate given as C_T, so this is counted once.
Isolating (DOM CO3 only): OH_scavenging 0, the authors' inputs.
OH yield: k_dec 58.33 (shipped) and 37.5 (1994, 1.5e-4 s-1 x 50 %).
Forms: a, c01 with Br+NOM sink 0; secondary c01 with Br+NOM sink 2e3/2.4 x DOC (Pinkernell fit scaled by DOC).
Lab runs: DOC 0, must reproduce the earlier numbers.

Lake test (Fig. 12, vG&H 1994): points digitized before running; DOC 1.7/3.5, halved in 1:1 dilution with alkalinity kept (paper caption).

--- Pilot with Krasner et al. 1993 inputs (Table 3, p. 78). Written before running. ---
Inputs: pH 8.0; DOC = TOC 2.8 mg/L (upper bound); alkalinity 102 mg CaCO3/L -> C_T 2.07 mM; pKa_HOBr 9 as before.
Br-: the ozonator INFLUENT of each set (0.22, 2.09, 2.09, 3.72); the 1994 "initial" values are Krasner's effluent bromide.
Exposure ends at 3.1 min (bromate sample). HIGH = trapezoid from the full dose at t=0 (what 1994 did); LOW = each contactor at its exit residual.
 Truth is expected between: ozone is transferred gradually in the first contactor and demand is met quickly.
Blind run 0.21 / 3.5 mg/L -> 27: residual at 3.1 min unknown; assume the same second-contactor decay ratio as the 2 mg/L run (0.14/0.45).
 3.42 / 2 -> 135: no residuals, not run.
Scoring: ln(model/measured) at the HIGH exposure; hit = within +/-30 % (the 1994 paper's own uncertainty).
 The "5" is at the reporting limit: scored as the interval 3.3-6.7 (5 +/- 1.7), distance zero inside it; hit = 2.3-8.7.
 Summary = RMS over the four runs; blind run kept out and reported apart. 2.03 and 3.33 are not monotonic, so also score their
 geometric mean (130) against the model's. Nothing tuned.
Variants: shipped / (c); no DOM / CO3- sink only / CO3- and OH; k_dec 58.3 / 37.5.
