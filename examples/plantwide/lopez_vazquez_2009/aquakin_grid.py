"""The plant-wide bio-P model (``plantwide_bio_p``) on the source's grid.

The same reconstructed SBR and 36 conditions as ``grid.py``, run with the
model's own reaction term (``CompiledModel.dCdt``) in the model's units
(g COD, g P), and compared with the source's Fig. 6 and with the faithful
reference (``grid.json``, written by ``grid.py``). Oxygen is held at 2 g/m3 in
the aerobic phase and at zero in the anaerobic one, as the source assumes;
ammonium and inorganic carbon are supplied in excess.
"""

import json
from pathlib import Path

import numpy as np
from grid import classify
from scipy.integrate import solve_ivp
from stoich import COD_X

import aquakin

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "models" / "plantwide_bio_p.yaml"
POPS = dict(PAO="XPAO", CMP="XGAOC", ALP="XGAOA")
GLY = dict(PAO="XGLY_PAO", CMP="XGLY_GAOC", ALP="XGLY_GAOA")
FMAX_GLY = dict(PAO=0.27, CMP=0.35, ALP=0.35)

m = aquakin.load_model_from_file(MODEL)
P0 = m.default_parameters()
IX = m.species_index


def _compiled_dcdt():
    """The model's reaction term, compiled once.

    jax is imported here, after aquakin has enabled its 64-bit mode, rather
    than at module level.

    Returns
    -------
    callable
        ``dcdt(C, T, pH)``: the time derivative of the concentrations ``C``
        (shape ``(n_species,)``, the model's units) per day, at temperature
        ``T`` (K) and ``pH``, with the default parameters.
    """
    import jax
    import jax.numpy as jnp

    @jax.jit
    def dcdt(C, T, pH):
        """Return the model's reaction term at ``C`` for temperature ``T`` (K) and ``pH``."""
        cond = {"T": jnp.reshape(T, (1,)), "pH": jnp.reshape(pH, (1,))}
        return m.dCdt(C, P0, cond, 0)

    return dcdt


_DCDT = _compiled_dcdt()


def rhs(t, y, T, pH, aerobic):
    """Time derivative of the batch state in one SBR phase, oxygen held fixed.

    Oxygen is set to 2 g O2/m3 in the aerobic phase and to zero in the
    anaerobic one, and its derivative is zero.

    Parameters
    ----------
    t : float
        Time, d (unused; the term is autonomous).
    y : array_like, shape (n_species,)
        Concentrations in the model's units (g COD/m3, g N/m3, g P/m3,
        g C/m3).
    T : float
        Temperature, K.
    pH : float
        The pH.
    aerobic : bool
        Whether the phase is aerobic.

    Returns
    -------
    numpy.ndarray, shape (n_species,)
        The time derivative, per day.
    """
    y = np.array(y)
    y[IX["SO2"]] = 2.0 if aerobic else 0.0
    d = np.array(_DCDT(y, T, pH))
    d[IX["SO2"]] = 0.0
    return d


def run(T, pH, f_hac, days=50.0, x0=30.0, srt_d=8.0, exchange=0.5,
        t_ana=2.0, t_aer=3.5, t_idle=0.5):
    """Run the model in the SBR of López-Vázquez et al. (2009) for one condition.

    Each cycle replaces ``exchange`` of the soluble species with feed, runs the
    anaerobic and the aerobic phase, and wastes particulates for the sludge
    retention time ``srt_d``. Each population starts at ``x0`` with glycogen
    (and the PAOs' poly-P) at 90% of its maximum fraction.

    Parameters
    ----------
    T : float
        Temperature, C.
    pH : float
        The pH.
    f_hac : float
        Fraction of the fed VFA carbon that is acetate (the rest propionate).
    days : float, optional
        Length of the run, d.
    x0 : float, optional
        Starting biomass of each population, C-mmol/L.
    srt_d : float, optional
        Sludge retention time, d.
    exchange : float, optional
        Volume exchange ratio: the fraction of the reactor replaced by feed
        each cycle.
    t_ana, t_aer, t_idle : float, optional
        Durations of the anaerobic, aerobic and settle/idle phases, h.

    Returns
    -------
    dict of str to float
        Each population's share of the final biomass (``"PAO"``, ``"CMP"``,
        ``"ALP"``), summing to 1.
    """
    hours = 1.0 / 24.0  # the model's clock is days
    y = np.zeros(m.n_species)
    for pop, x in POPS.items():
        y[IX[x]] = x0 * COD_X
        y[IX[GLY[pop]]] = 0.9 * FMAX_GLY[pop] * x0 * 32.0
    y[IX["XPP"]] = 0.9 * 0.30 * x0 * 31.0
    y[IX["SNH4"]] = 50.0
    y[IX["SIC"]] = 100.0
    cycle = t_ana + t_aer + t_idle
    waste = cycle / (srt_d * 24.0)
    soluble = [i for i, s in enumerate(m.species) if s.startswith("S")]
    particulate = [i for i, s in enumerate(m.species) if s.startswith("X")]
    feed = np.zeros(m.n_species)
    feed[IX["SA"]] = 5.0 * f_hac * 32.0 / exchange
    feed[IX["SPRO"]] = 5.0 * (1 - f_hac) * (112 / 3) / exchange
    feed[IX["SPO4"]] = 0.40 * 31.0 / exchange
    feed[IX["SNH4"]] = 50.0
    feed[IX["SIC"]] = 100.0
    for _ in range(round(days * 24 / cycle)):
        y[soluble] = (1 - exchange) * y[soluble] + exchange * feed[soluble]
        for aerobic, dur in ((False, t_ana), (True, t_aer)):
            sol = solve_ivp(rhs, (0, dur * hours), y, method="LSODA", args=(T + 273.15, pH, aerobic),
                            rtol=1e-6, atol=1e-6)
            # LSODA can end a phase a little below zero on a depleted state;
            # the next phase starts from the clipped state, as the engine's
            # negative-state clip would see it.
            y = np.maximum(sol.y[:, -1], 0.0)
        y[particulate] *= 1 - waste
    xs = {p: y[IX[x]] for p, x in POPS.items()}
    tot = sum(xs.values())
    return {p: xs[p] / tot for p in POPS}


if __name__ == "__main__":
    rows = json.loads((HERE / "grid.json").read_text())
    worst, agree_ref, agree_paper = 0.0, 0, 0
    for r in rows:
        fr = run(r["T"], r["pH"], r["f_hac"])
        dev = max(abs(fr[p] - r[p]) for p in POPS)
        worst = max(worst, dev)
        got = classify(fr)
        agree_ref += got == r["got"]
        agree_paper += got == r["paper"]
        print(f"HAc {r['f_hac']:4.2f} {r['T']:2d}C pH{r['pH']}: model PAO {fr['PAO']:.2f} CMP {fr['CMP']:.2f}"
              f" ALP {fr['ALP']:.2f} | ref {r['PAO']:.2f} {r['CMP']:.2f} {r['ALP']:.2f}  dev {dev:.3f}"
              f"  {got:12s} paper {r['paper']}", flush=True)
    print(f"worst deviation from the faithful reference {worst:.3f}; outcome agrees with the"
          f" reference {agree_ref}/36, with the paper {agree_paper}/36")
