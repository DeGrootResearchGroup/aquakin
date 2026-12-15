"""Fit the headspace H2S oxidation rate of adm1_microaeration.yaml to field data.

The headspace of the study model is one well-mixed gas volume in which H2S is
oxidized at ``k_hs_h2s * [S_gas_h2s] * f(O2)``, with f the O2 factor of the
model (Monod in the O2 of the wall water film, equal to 1 at ``y_o2_ref``).
This script treats the gas phase alone: biogas enters with an H2S fraction and
the dosed O2 fraction and leaves after the biogas residence time, and O2 is
used at 0.5 mol per mol of H2S (oxidation to elemental sulfur). It fits one
``k_hs_h2s`` to the sites below, for one well-mixed volume (the model), for
2 and 3 well-mixed sections in series, and for plug flow.

Sites (residence time, inlet H2S, dosed O2, observed removal):

- Kobayashi et al. 2012: 338 m3 digester about 90% full, 481 m3/d of biogas,
  air at 20 m3/d (O2 about 1% of the biogas), 68.2% removal from 2000-4000 ppm.
- Ramos et al. 2014, periods M1 and M3: 25 L headspace, about 6 h, pure O2,
  0.56-0.86% O2 left in the biogas, 0.31-0.36% H2S removed to 0.00-0.03%.
- Muller et al. 2022, Fig. 3a: ln(C/C0) = -0.355 - 0.52 BRT (h) at about 1%
  residual O2, evaluated at 1.5, 4 and 8 h.

Di Costanzo et al. 2024 (pure O2 at 0.02-0.1% of the biogas, about 2 h) is
printed for comparison but not fitted: no form reproduces it (see the output).

Run with ``python studies/microaeration/headspace_fit.py``.
"""

import numpy as np
from scipy.optimize import brentq, minimize_scalar

K_H_O2 = 1.1042e-3  # kmol/m3/bar at 35 C, as in the model
P_GAS = 1.013  # bar
K_O2_HS = 3.2e-3  # kgO2/m3, as in the model
Y_O2_REF = 0.01  # O2 fraction at which the rate equals k_hs_h2s

# name, residence time (h), inlet H2S fraction, dosed O2 fraction, observed removal
SITES = [
    ("Kobayashi 2012", 1.6, 3500e-6, 0.0087, 0.682),
    ("Ramos 2014", 6.0, 3300e-6, 0.0140, 0.95),
    ("Muller 1.5 h", 1.5, 3000e-6, 0.0110, 1 - np.exp(-0.355 - 0.52 * 1.5)),
    ("Muller 4 h", 4.0, 3000e-6, 0.0110, 1 - np.exp(-0.355 - 0.52 * 4.0)),
    ("Muller 8 h", 8.0, 3000e-6, 0.0110, 1 - np.exp(-0.355 - 0.52 * 8.0)),
]
# Di Costanzo et al. 2024, Table 3: dosed O2 fraction, reported removal
DI_COSTANZO = [(0.96e-3, 0.982), (0.59e-3, 0.892), (0.40e-3, 0.813), (0.19e-3, 0.674)]


def o2_factor(y):
    """The model's O2 factor at headspace O2 fraction ``y``."""
    film = 32.0 * K_H_O2 * max(y, 0.0) * P_GAS
    film_ref = 32.0 * K_H_O2 * Y_O2_REF * P_GAS
    return film / (K_O2_HS + film) * (K_O2_HS + film_ref) / film_ref


def removal(k, tau, h0, y0, sections):
    """Fraction of H2S removed; ``tau`` in d, ``sections=None`` for plug flow."""
    if sections is None:
        steps = 4000
        h, y, dt = h0, y0, tau / steps
        for _ in range(steps):
            r = k * h * o2_factor(y)
            h -= r * dt
            y -= 0.5 * r * dt
        return 1 - h / h0
    h, y, t = h0, y0, tau / sections
    for _ in range(sections):
        h_in, y_in = h, y

        def balance(hh, h_in=h_in, y_in=y_in):
            return h_in - hh - t * k * hh * o2_factor(y_in - 0.5 * (h_in - hh))

        low = max(0.0, h_in - 2 * y_in) + 1e-15  # O2 cannot be used below zero
        h = brentq(balance, low, h_in) if balance(low) > 0 else low
        y = y_in - 0.5 * (h_in - h)
    return 1 - h / h0


def fit(sections):
    """Least-squares ``k_hs_h2s`` (1/d) over SITES and its rms error."""

    def sse(log_k):
        k = np.exp(log_k)
        return sum(
            (removal(k, tau / 24, h0, y0, sections) - obs) ** 2 for _, tau, h0, y0, obs in SITES
        )

    res = minimize_scalar(sse, bounds=(np.log(0.5), np.log(5000.0)), method="bounded")
    return float(np.exp(res.x)), float(np.sqrt(res.fun / len(SITES)))


if __name__ == "__main__":
    print("sites:", ", ".join(s[0] for s in SITES))
    for sections in (1, 2, 3, None):
        k, rms = fit(sections)
        label = "plug flow" if sections is None else f"{sections} section(s)"
        sites = "  ".join(
            f"{removal(k, tau / 24, h0, y0, sections):.2f}/{obs:.2f}"
            for _, tau, h0, y0, obs in SITES
        )
        dc = "  ".join(f"{removal(k, 2 / 24, 100e-6, y, sections):.2f}" for y, _ in DI_COSTANZO)
        print(f"{label:12s} k = {k:5.1f} 1/d  rms {rms:.3f}  model/observed {sites}")
        print(f"{'':12s} Di Costanzo at 2 h: {dc}  (observed 0.98 0.89 0.81 0.67)")
