"""Siegrist, Vogt, Garcia-Heras & Gujer (2002), Environ. Sci. Technol. 36,
1113-1123: the 28 L laboratory digester of Fig. 9a, whose retention time was cut
from 17.5 d to 8.7 d and then to 5.3 d at 35 degC.

``GAS``, ``ACETATE`` and ``PROPIONATE`` hold the measured points of the first two
retention times, read from an image with the 5.3 d period masked and used to fit
``adm1``. ``TEST_DATA`` holds those at 5.3 d, which it is scored on: read from the
whole figure after its predictions had been committed. The feed
values are the paper's printed averages as given in the protocol
(``.claude/notes/adm1-siegrist-protocol.md``), which fixes how they are used.

Reading the figure. Every point was read twice: ``(first, second)``.

- First: marker detection on the 2844 x 1725 px scan, taking the centre of each
  marker's bounding box; the ten gas and acetate markers that touch an axis or a
  line by matching the marker's shape. Axes from the tick marks: day 0 at
  x = 286 px and day 30 at 1663 px; the left axis has 0 at y = 1555 px and 180 at
  73; the right axis 0 at 1540 and 50 at 58.
- Second: by eye (the same reader) on crops enlarged three or four times, with the ticks of the
  axes read by eye on the whole image.
- The scan is rotated: the zero line rises 15 px from the left axis to the right
  one, 1.8 g COD/m3 or 0.5 l/d. Both readings take the zero line's height at the
  marker's own x. The markers fall on whole days to within 0.05 d.
- Gas belongs to the right axis, "Biogas production, l/d", which states neither a
  temperature nor whether the gas is dry; the acids to the left one, "Acetate,
  Propionate, g COD/m3".
- On day 23 the acetate square covers the top of the propionate triangle. The
  square is placed by its own top edge and the triangle by its base.
- A triangle is placed by the middle of its height. If the value were at its
  centroid instead, every propionate value would be 0.4 g COD/m3 lower.
- Before day 16 no acid was plotted, and before day 21 no propionate: at 17.5 d
  there is one acetate point and no propionate point.
- At 5.3 d every quantity has a point on each day from 37 to 46, none hidden; the
  first reading matched the marker's shape for twelve that touch a line or
  another marker. On days 43 and 44 the gas diamond lies over the lower part of the acetate
  square, and the simulated gas line crosses the square's top: those two squares
  are good to about 0.5 g COD/m3, the diamonds are placed by their white centres.
  The acetate squares of days 41 to 44 stand among the gas points at the top of
  the plot; their filled shape is what tells them apart.
"""

V_LIQUID = 28.0  # L
T_CELSIUS = 35.0

#: Retention times (d), and the days on which they changed: where the heads of
#: the arrows above the curves meet (16.39 and 36.38, good to about 0.1 d).
RETENTION = (17.5, 8.7, 5.3)
CHANGES = (16.4, 36.4)
END = 50.0  # the last day of the figure's time axis

#: Raw sludge, printed averages: g COD/L, g/L of the acids, g N/L.
FEED = {
    "COD": 40.0, "acetate": 1.5, "propionate": 0.7, "ammonium": 0.4, "nitrogen": 1.6, "pH": 6.8,
}
COD_FIG_9A = 42.0  # g COD/L, printed as "about 42" for the batch of Fig. 9a
#: Split of the hydrolysis products: amino acids, fatty acids, sugars, soluble inerts.
PRODUCTS = {"aa": 0.30, "fa": 0.45, "su": 0.20, "I": 0.05}

#: day -> biogas (L/d), read twice.
GAS = {
    0: (15.92, 15.92), 1: (16.24, 16.22), 2: (15.84, 15.80), 3: (15.41, 15.40),
    4: (15.75, 15.73), 5: (15.84, 15.83), 6: (16.03, 16.02), 7: (16.12, 16.11),
    8: (16.06, 16.04), 9: (17.32, 17.31), 10: (15.13, 15.13), 11: (15.12, 15.11),
    12: (15.77, 15.74), 13: (16.26, 16.24), 14: (16.51, 16.51), 15: (15.54, 15.52),
    16: (16.23, 16.22), 17: (24.19, 24.21), 18: (28.01, 28.00), 19: (28.96, 28.96),
    20: (29.91, 29.90), 21: (33.69, 33.68), 22: (34.09, 34.08), 23: (36.10, 36.10),
    24: (36.50, 36.55), 25: (35.68, 35.68), 26: (34.40, 34.38), 27: (33.48, 33.47),
    28: (33.37, 33.37), 29: (32.80, 32.79), 30: (33.91, 33.90), 31: (35.87, 35.87),
    32: (33.48, 33.48), 33: (33.07, 33.07), 34: (31.99, 31.98), 35: (31.22, 31.17),
    36: (30.71, 30.69),
}
#: day -> acetate (g COD/m3), read twice.
ACETATE = {
    16: (12.17, 12.04), 17: (17.96, 17.96), 18: (22.12, 22.02), 19: (22.99, 22.93),
    20: (20.22, 20.12), 21: (38.04, 37.96), 23: (38.15, 38.09), 24: (31.01, 30.91),
    25: (36.07, 35.98), 27: (45.05, 45.02), 29: (22.99, 22.90), 31: (48.30, 48.12),
    35: (48.16, 47.96),
}
#: day -> propionate (g COD/m3), read twice.
PROPIONATE = {
    21: (15.27, 15.13), 23: (36.33, 36.27), 24: (13.70, 13.55), 25: (13.66, 13.51),
    27: (18.33, 18.20), 29: (18.25, 18.13), 31: (30.21, 30.06), 35: (25.69, 25.52),
}

#: The points at 5.3 d, read twice: quantity -> day -> (first, second).
TEST_DATA = {
    "gas": {
        37: (32.59, 32.54), 38: (42.02, 42.04), 39: (45.81, 45.82), 40: (43.52, 43.53),
        41: (46.70, 46.72), 42: (47.09, 47.11), 43: (46.26, 46.22), 44: (46.65, 46.63),
        45: (46.61, 46.61), 46: (47.51, 47.54),
    },
    "acetate": {
        37: (48.21, 48.10), 38: (161.13, 161.15), 39: (77.10, 77.01), 40: (133.97, 134.07),
        41: (157.19, 157.20), 42: (165.23, 165.20), 43: (167.14, 166.98), 44: (169.17, 169.14),
        45: (137.00, 137.02), 46: (99.07, 99.01),
    },
    "propionate": {
        37: (30.35, 30.22), 38: (93.72, 93.67), 39: (40.85, 40.72), 40: (77.25, 77.17),
        41: (98.34, 98.27), 42: (101.22, 101.16), 43: (92.08, 92.00), 44: (78.92, 78.85),
        45: (63.58, 63.48), 46: (33.30, 33.15),
    },
}
