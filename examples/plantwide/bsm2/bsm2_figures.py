"""The figures the BSM2 comparison reads from a solved plant, by one definition
for the plant with ASM1 and ADM1 and the plant on a plant-wide level.

Means are over a window of the solution: a load is the mean of flow times
concentration, a concentration that load over the mean flow.
"""

from __future__ import annotations

import jax
import numpy as np
from bsm2_plants import content

from aquakin.plant._constants import particulate_species, tss_weights
from aquakin.plant.balance import oxygen_transfer_history
from aquakin.plant.metrics import _EQI_WEIGHTS, BOD5_EFFLUENT_FACTOR, derived_BOD, derived_COD

BIOMASS = {"XB_H": "heterotrophs", "XH": "heterotrophs", "XB_A": "nitrifiers",
           "XAUT": "nitrifiers", "XAOB": "AOB", "XNOB": "NOB", "XPAO": "PAO",
           "XGAOC": "Competibacter", "XGAOA": "Alphaproteobacteria GAO", "XAMX": "anammox",
           "XPRO": "propionate oxidizers", "XAC": "acetoclastic methanogens",
           "XH2M": "hydrogenotrophic methanogens"}  # fmt: skip
ANAEROBIC = ("XPRO", "XAC", "XH2M")


def _sum(model, C, names):
    """The summed concentration of those of ``names`` the model has."""
    index = [model.species_index[n] for n in names if n in model.species_index]
    return np.asarray(C)[..., index].sum(axis=-1)


def _mean(t, values):
    """The time mean of ``values`` over ``t``."""
    return float(np.trapezoid(values, t) / (t[-1] - t[0]))


def biodegradable_cod(model, C, params):
    """The COD organisms can use, less what their decay leaves inert, g/m3.

    ASM1's is the benchmark's (``derived_BOD``). The core's is written out here
    because that function needs one inert fraction per species, and the core's
    acetate is taken up both by heterotrophs (``fXI``) and by methanogens
    (``fXI_AN``). It counts the same things: substrates in full, each biomass
    less its own inert fraction, and no dissolved gas.
    """
    if "XB_H" in model.species_index:
        return np.asarray(derived_BOD(C, model, params=params, factor=1.0))
    p = dict(zip(model.parameters, np.asarray(params), strict=True))
    living = [s for s in BIOMASS if s in model.species_index and s not in ANAEROBIC]
    stores = [s for s in model.species if s.startswith(("XPHA", "XGLY"))]
    return (
        _sum(model, C, ["SF", "SA", "SPRO", "XS", *stores])
        + (1.0 - p["fXI"]) * _sum(model, C, living)
        + (1.0 - p["fXI_AN"]) * _sum(model, C, ANAEROBIC)
    )


def solids(model, C):
    """Suspended solids, g/m3 (0.75 g/g COD on every particulate)."""
    return sum(w * np.asarray(C)[..., model.species_index[s]] for s, w in tss_weights(model).items())


class Window:
    """A plant's solution between two times, and its streams there."""

    def __init__(self, plant, solution, params, start=None):
        t = np.asarray(solution.t)
        self.keep = np.ones(t.size, bool) if start is None else t >= start - 1e-9
        self.t = t[self.keep]
        self.plant, self.solution, self.params = plant, solution, params

    def constants(self, model):
        """``model``'s slice of the parameters."""
        start, size = self.plant._parameter_layout.model_param_blocks[model.name]
        return self.params[start : start + size]

    def stream(self, name):
        """``(model, Q, C)`` of a stream over the window."""
        s = self.plant.stream(self.solution, name, self.params)
        return s.model, np.asarray(s.Q)[self.keep], np.asarray(s.C)[self.keep]

    def load(self, Q, values):
        """The mean of ``Q * values``, kg/d for g/m3."""
        return _mean(self.t, Q * values) / 1000.0

    def state(self, unit):
        """A unit's state over the window, shape ``(n_t, state_size)``."""
        return np.asarray(self.solution.unit_state(unit))[self.keep]


def effluent(w):
    """The effluent's flow-weighted means, g/m3, and BSM2's quality index, kg/d."""
    model, Q, C = w.stream("effluent")
    p = w.constants(model)
    oxidized = _sum(model, C, ("SNO", "SNO3", "SNO2"))
    n2 = _sum(model, C, ("SN2",))
    total_n = content(model, C, "N", p) - n2
    values = {
        "COD": np.asarray(derived_COD(C, model)),
        "BOD5": BOD5_EFFLUENT_FACTOR * biodegradable_cod(model, C, p),
        "TSS": solids(model, C),
        "NH4": _sum(model, C, ("SNH", "SNH4")),
        "NO3": oxidized,
        "TKN": total_n - oxidized,
        "total N": total_n,
    }
    flow = _mean(w.t, Q)
    out = {k: 1000.0 * w.load(Q, v) / flow for k, v in values.items()}
    weight = {"TSS": "TSS", "COD": "COD", "BOD5": "BOD", "TKN": "TKN", "NO3": "SNO"}
    index = sum(_EQI_WEIGHTS[b] * out[a] for a, b in weight.items()) * flow / 1000.0
    return {**out, "quality index": index, "flow": flow}


def sludge(w):
    """Sludge to disposal, reactor solids and sludge age."""
    model, Q, C = w.stream("disposal_sludge")
    p = w.constants(model)
    out = {
        "sludge": w.load(Q, solids(model, C)),
        "sludge COD": w.load(Q, np.asarray(derived_COD(C, model))),
        "sludge N": w.load(Q, content(model, C, "N", p)),
    }
    tanks = w.plant.activated_sludge_reactors()
    held, volume = 0.0, 0.0
    for name in tanks:
        unit = w.plant.units[name]
        held += unit.volume * _mean(w.t, solids(model, w.state(name)[:, : model.n_species])) / 1e3
        volume += unit.volume
    leaving = sum(w.load(q, solids(m, c)) for m, q, c in map(w.stream, ("wastage", "effluent")))
    return {**out, "reactor solids": 1e3 * held / volume, "sludge age (reactors)": held / leaving}


def digester(w):
    """Biogas, digestion and the digester's ammonium, VFA and pH."""
    gas = w.plant.digester_gas(w.solution, w.params)
    ch4, q, p = (np.asarray(x)[w.keep] for x in (gas.ch4, gas.Q, gas.p_ch4))
    m_in, q_in, c_in = w.stream("sludge_mix.out")
    m_out, q_out, c_out = w.stream("digester.effluent")

    def solid_cod(model, C):
        held = np.zeros_like(C)
        index = [model.species_index[s] for s in particulate_species(model)]
        held[..., index] = C[..., index]
        return content(model, held, "COD", w.constants(model))

    fed, left = w.load(q_in, solid_cod(m_in, c_in)), w.load(q_out, solid_cod(m_out, c_out))
    unit = w.plant.units["digester"]
    if "S_IN" in m_out.species_index:
        ammonium = 14000.0 * _sum(m_out, c_out, ("S_IN",))
        vfa = 1000.0 * _sum(m_out, c_out, ("S_va", "S_bu", "S_pro", "S_ac"))
        constants = w.plant._params_for_unit("digester", w.params)
        ph = np.asarray(jax.vmap(lambda y: unit.operating_pH(y, constants))(w.state("digester")))
    else:
        ammonium, vfa = _sum(m_out, c_out, ("SNH4",)), _sum(m_out, c_out, ("SA", "SPRO"))
        ph = np.full(w.t.shape, unit.conditions["pH"])
    return {
        "methane": _mean(w.t, ch4),
        "biogas": _mean(w.t, q),
        "CH4 pressure": _mean(w.t, p),
        "solids COD fed": fed,
        "solids COD destroyed %": 100.0 * (1.0 - left / fed),
        "digester NH4": _mean(w.t, ammonium),
        "digester VFA": _mean(w.t, vfa),
        "pH": [float(ph.min()), _mean(w.t, ph), float(ph.max())],
    }


def oxygen(w):
    """Oxygen transferred by the aeration, kg/d."""
    tanks = [n for n in w.plant.activated_sludge_reactors() if w.plant.units[n].aeration]
    history = oxygen_transfer_history(w.plant, w.solution, w.params, tanks)
    return sum(
        _mean(w.t, np.asarray(added)[w.keep].sum(axis=-1)) * w.plant.units[n].volume / 1e3
        for n, (added, _) in history.items()
    )


def tanks(w):
    """Ammonium, nitrate, oxygen and each biomass group per reactor, g/m3."""
    out = {}
    for name in w.plant.activated_sludge_reactors():
        model = w.plant.units[name].model
        C = w.state(name)[:, : model.n_species]
        row = {
            "NH4": _sum(model, C, ("SNH", "SNH4")),
            "NO3": _sum(model, C, ("SNO", "SNO3", "SNO2")),
            "O2": _sum(model, C, ("SO", "SO2")),
            "inert solids": _sum(model, C, ("XI", "XP")),
            "XS": _sum(model, C, ("XS",)),
        }
        row |= {BIOMASS[s]: _sum(model, C, (s,)) for s in model.species if s in BIOMASS}
        out[name] = {k: _mean(w.t, v) for k, v in row.items()}
    return out


def _labels(model, C, constants):
    """How a stream's COD and N are labelled: inert COD, ammonium N, organic N in
    inert COD and in the rest, g/m3."""
    inert = {"SI": 1.0, "XI": 1.0, "XP": 1.0, "S_I": 1000.0, "X_I": 1000.0}
    held = np.zeros_like(C)
    index = [model.species_index[s] for s in inert if s in model.species_index]
    held[..., index] = C[..., index]
    ammonium = _sum(model, C, ("SNH", "SNH4")) + 14000.0 * _sum(model, C, ("S_IN",))
    inert_n = content(model, held, "N", constants)
    oxidized = _sum(model, C, ("SNO", "SNO3"))
    return {
        "inert COD": content(model, held, "COD", constants),
        "ammonium N": ammonium,
        "inert N": inert_n,
        "biodegradable organic N": content(model, C, "N", constants) - ammonium - inert_n - oxidized,
    }


def interfaces(w):
    """What each connection to and from the digester does to COD and N, kg/d.

    By direction: the ``COD`` and ``N`` carried ``in`` and ``out`` and the
    difference ``lost``, and each label's change (``out`` less ``in``).
    """
    result = {}
    for c in w.plant.connections:
        if "digester" not in (c.from_unit, c.to_unit):
            continue
        source, Q, C = w.stream(f"{c.from_unit}.{c.from_port}")
        target = w.plant.units[c.to_unit].model
        p_in, p_out = w.constants(source), w.constants(target)
        ph = digester_ph_history(w) if hasattr(c.translator, "translate_with_parameters") else None
        if ph is None:
            after = np.stack([np.asarray(c.translator.translate(row)) for row in C])
        else:
            after = np.asarray(
                jax.vmap(
                    lambda row, h, t=c.translator, a=p_in, b=p_out: t.translate_with_parameters(
                        row, a, b, digester_pH=h
                    )
                )(C, ph)
            )
        row = {}
        for q in ("COD", "N"):
            before = w.load(Q, content(source, C, q, p_in))
            then = w.load(Q, content(target, after, q, p_out))
            row[q] = {"in": before, "out": then, "lost": before - then}
        a, b = _labels(source, C, p_in), _labels(target, after, p_out)
        row["relabelled"] = {k: w.load(Q, b[k] - a[k]) for k in a}
        result[f"{c.from_unit} to {c.to_unit}"] = row
    return result


def digester_ph_history(w):
    """The ADM1 digester's pH over the window."""
    unit = w.plant.units["digester"]
    constants = w.plant._params_for_unit("digester", w.params)
    return jax.vmap(lambda y: unit.operating_pH(y, constants))(w.state("digester"))


def balances(plant, solution, params):
    """The whole plant's COD and N balance over the solution, and P where the model
    has it, as fractions of the inflow, and the inflow in kg/d."""
    days = float(solution.t[-1] - solution.t[0])
    has_p = "SPO4" in plant.units["tank1"].model.species_index
    components = ("COD", "N", "P") if has_p else ("COD", "N")
    result = plant.mass_balance(solution, components=components, params=params)
    return {
        q: {
            "inflow": result[q].inflow / days / 1000.0,
            "open": result[q].imbalance / result[q].inflow,
            "accumulated": result[q].accumulation / result[q].inflow,
            "gas": result[q].gas / result[q].inflow,
            "notes": list(result[q].notes),
        }
        for q in components
    }


def periods(plant, solution, params, start, length=14.0):
    """Effluent nitrogen, methane, sludge and digester pH over each ``length`` days
    from ``start``, a list per quantity.

    ``soluble N`` is ammonium, nitrate and soluble organic N without the soluble
    inerts'; methane also as m3/d at 0 degC and 1 atm.
    """
    t = np.asarray(solution.t)
    out = {}
    for k in range(round(float(t[-1] - start) / length)):
        w = Window(plant, solution, params, start + k * length)
        w.keep &= t <= start + (k + 1) * length + 1e-9
        w.t = t[w.keep]
        e, gas = effluent(w), digester(w)
        model, Q, C = w.stream("effluent")
        if "SND" in model.species_index:
            organic = _sum(model, C, ("SND",))
        else:
            held = np.zeros_like(C)
            i = model.species_index["SF"]
            held[..., i] = C[..., i]
            organic = content(model, held, "N", w.constants(model))
        row = {
            "day": k * length + length / 2,
            "T": 15.0 - 5.5 * np.sin(2 * np.pi * (k + 0.5) * length / 364.0),
            "NH4": e["NH4"],
            "NO3": e["NO3"],
            "total N": e["total N"],
            "soluble N": e["NH4"] + e["NO3"] + 1e3 * w.load(Q, organic) / e["flow"],
            "methane": gas["methane"],
            "methane, m3/d": gas["methane"] * 1000.0 / 16.0 * 22.414 / 1000.0,
            "sludge": sludge(w)["sludge"],
            "pH": gas["pH"][1],
        }
        for name, x in row.items():
            out.setdefault(name, []).append(float(x))
    return out


def figures(plant, solution, params, start=None):
    """Every figure of the protocol over the solution from time ``start``.

    Parameters
    ----------
    plant : Plant
        The solved plant.
    solution : PlantSolution
        Its solution.
    params : jnp.ndarray
        The parameters it was solved with.
    start : float, optional
        Where the scored window starts; the whole solution if not given.

    Returns
    -------
    dict
        Figures by group, plain numbers.
    """
    w = Window(plant, solution, params, start)
    return {
        "effluent": effluent(w),
        "sludge": sludge(w),
        "digester": digester(w),
        "oxygen": oxygen(w),
        "tanks": tanks(w),
        "interfaces": interfaces(w),
        "balances": balances(plant, solution, params),
        "lowest state": float(np.min(np.asarray(solution.state))),
    }
