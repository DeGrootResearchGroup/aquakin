# Materials for #1813: `ozone_bromate`'s bromide step and radical chemistry

Working files of the #1801 investigation, kept for #1813. **Nothing here is
adopted**: no variant is a shipped model, and this branch is not meant to be
merged. The results and their discussion are the comments on #1801.

## What is here

| Path | What it is |
|---|---|
| `PROTOCOL.md` | the variants, unknown inputs and scoring, each written before its runs |
| `yaml/a.yaml` | the shipped model at 31d0e7e (before #1818, which changed text only) |
| `yaml/b01.yaml` | explicit Br and BrO, the scheme of Pinkernell & von Gunten (2001), Table 1, as its authors used it |
| `yaml/b94.yaml`, `yaml/b98.yaml` | explicit schemes of von Gunten & Hoigné (1994), Table 2, and von Gunten & Oliveras (1998), Tables 2 and 3 |
| `yaml/c01.yaml` | the algebraic lump of `b01`: **form (c)** of #1801 |
| `yaml/c98.yaml` | `c01` plus Br + OBr⁻ (not a full lump of `b98`) |
| `scripts/build.py` | writes the variants from `a.yaml` |
| `scripts/bal.py` | bromine and electron balance of every reaction |
| `scripts/run.py`, `show.py` | every validation case and the first pilot inputs for one variant; prints the tables |
| `scripts/diag.py` | where the pilot miss comes from (OH yield, carbonate as a sink, single reactions off) |
| `scripts/low.py`, `cost.py` | example conditions; run time and tolerances |
| `scripts/self_reaction.py` | the carbonate radical's self-reaction |
| `scripts/dom.py` | the organic-matter sink: modes `pilot`, `lab`, `lake`, and `kras` (the pilots with Krasner et al.'s inputs) |
| `results/out_*.json` | `run.py`'s output, model / measured or µg/L |
| `data/` | the digitized lake points and the pilot inputs |

## Rerun

From `scripts/`, with aquakin installed. The scripts read the measured points
from `tests/validation/test_ozone_bromate_published.py`, so keep the folder at
the repository root.

```bash
python build.py && python bal.py
python run.py c01                 # any variant; about 45 s
python show.py                    # the tables, from results/
python diag.py kdec a             # also noCO3 a|b01; no23, noH, no23noself b98
python low.py c01
python cost.py
python self_reaction.py a 1.86e7  # the loss constant: 2k for k = 9.3e6
python dom.py a kras              # a or c01; kras, pilot, lab or lake
```

`dom.py` and `self_reaction.py` write their own YAML into `yaml/`.

## Data

- **`lake_waters_vonGunten1994_fig12.csv`**: von Gunten & Hoigné (1994),
  Fig. 12. pH 8, 1 mg/L bromide, 2 mg/L ozone. Read by eye from a 300 dpi
  rendering; axes 0–20 mg/L min and 0–300 µg/L. Estimated reading error:
  ±0.2 mg/L min and ±5 µg/L, by judgement, not measured. DOC is halved and the
  alkalinity kept in the 1:1 dilutions, as the caption says; `C_T` is taken
  equal to the alkalinity.
- **`pilot_krasner1993_table3.csv`**: Krasner et al. (1993), Table 3, utility D
  pilot; transcribed, not digitized. pH 8.0, TOC 2.8 mg/L, alkalinity 102 mg
  CaCO₃/L (`C_T` 2.07 mM). The exposures are computed here: high is the
  trapezoid from the full dose, low is each contactor at its outlet residual.
  The blind run's second residual is estimated from the first run's decay.
- **The Fig. 10 and Haag Fig. 4 points** are in the validation test.

## Cautions

- `run.py` and `dom.py pilot` use the first pilot inputs, which take effluent
  bromide and 2.5 mM `C_T`. `dom.py kras` has the corrected ones.
- The variants take the Br + NOM sink as a condition, `Br_sink`, so that it is
  easy to vary. As a shipped form it should be a parameter: a new condition
  breaks every caller that does not pass it.
- The organic-matter sink fails on the lake waters and the blind pilot run
  without an OH source from organic matter.

## Sources

- Krasner, S.W. et al. (1993). *J. AWWA* 85(1), 73–81.
- Larson, R.A. & Zepp, R.G. (1988). *Environ. Toxicol. Chem.* 7(4), 265–274.
- Neta, P., Huie, R.E. & Ross, A.B. (1988). *J. Phys. Chem. Ref. Data* 17(3),
  1027–1284.
- Pinkernell, U. & von Gunten, U. (2001). *Environ. Sci. Technol.* 35(12),
  2525–2531.
- von Gunten, U. & Hoigné, J. (1994). *Environ. Sci. Technol.* 28(7),
  1234–1242.
- von Gunten, U. & Oliveras, Y. (1998). *Environ. Sci. Technol.* 32(1), 63–70.
