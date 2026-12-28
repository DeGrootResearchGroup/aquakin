"""Validation: the shipped ``asm1`` against a full-scale plant, the Zele WWTP
(Petersen et al. 2002).

Petersen et al. measured the influent and effluent of the Zele plant (Belgium,
municipal and industrial wastewater, no denitrification zone) every 2 h for six
days in November 1998, at 10.5 degC, with a rain event on the first day, and
calibrated ASM1 to the data. Every input of their dynamic model but the oxygen
is published: the layout (Fig. 14), the flows (Fig. 3), the influent (Figs 5-6,
characterized sample by sample, pp. 24-26) and the parameters (Table 5). Two
runs are compared with the effluent (Figs 16-18) and with the authors' own
simulation:

- **P, the prediction**: the shipped defaults, at 10.5 degC through the model's
  temperature factors. Nothing in it was fitted to this plant.
- **C, the reproduction**: Table 5's calibrated values (muH, muA, bH, bA, KS,
  KOH and eta_g were fitted to these same data by the authors, so run C shows
  that the shipped model reproduces their fit, not that it predicts).

The plant (Fig. 14): 24 aerated tanks of 100 m3 (six lanes of four in series),
a sludge line of two 100 m3 tanks, an ideal point settler passing 0.23 % of the
solids to the effluent, a 3500 m3 effluent buffer without reactions, and a
recycle line of five 80 m3 tanks from the settler underflow back to the head.
The underflow is 0.55 times the influent flow; sludge is wasted from the
recycle line as the plant's logbook records it (Fig. 3). Each run starts from
its steady state on the campaign-averaged influent, as the authors' did (steps
7-9).

Four inputs are not published or need a choice, stated here rather than tuned:

- **Dissolved oxygen** is not given. Each aerated tank holds it near a setpoint
  (a large kLa towards that setpoint); runs at 1, 2 and 3 g O2/m3 bracket it,
  and 2 is the central run.
- **The influent** is characterized as the paper does, per sample: S_S is the
  respirometric CODst (Fig. 5; its 13 missing samples are interpolated), S_I
  is the effluent CODsol less the effluent S_S of eq. (9), the rest of CODsol
  joins X_S, and the particulate COD is split into X_I and X_S by one fraction
  chosen so that the load-weighted average X_I is Table 4's 50 % of CODtot.
  Nitrogen follows eqs (14)-(16): SKN = TKN CODsol/CODtot, SND = SKN - 1.5 %
  S_I - SNH, XND = TKN - i_NXI X_I - SKN. Where SND comes out negative (a
  sample whose ammonium exceeds its soluble Kjeldahl nitrogen estimate: 41 of
  the 72) it is set to zero and XND takes the difference, so each sample keeps
  its measured TKN. XND itself comes out negative in one sample (-0.86 g N/m3) and
  is set to zero, which moves the effluent by 0.4 % of a peak at most (rounded).
- **i_NXI** is 3 % during the rain and 1 % after (p. 29), applied to the
  influent split only, as the authors did.
- **The tracer test** (Fig. 4) gives the mean residence time, 2.6 h, but not
  the flow during the test; the flow through the 2600 m3 of aeration tank and
  sludge line is taken as that volume over 2.6 h, influent plus recycle.

Results, against acceptance bars fixed before the first run (DO 2):

=====================================  ==============================  =========
Check                                  Run C / run P (bar)             Outcome
=====================================  ==============================  =========
Tracer RMS, Fig. 4                     0.083 (1.25 x authors' 0.067)   meets
Tracer peak time                       0.105 d (0.10 +/- 0.01)         meets
Waste sludge, 19,535 kg COD            +8 % / +12 % (10 % / 20 %)      meets
Sludge in the aeration tank, 4.0 g/L   3.72 g SS/L (15 %)              meets
Autotroph share of the sludge 0.0086   0.0058 (25 %); X_BA 30 vs 40    misses
Effluent SNH, mean bias                +0.48 / +1.47 (1.0 / 2.5)       meets
Effluent SNH, RMSE                     2.06 (1.25 x authors' 1.26)     misses
Effluent S_S, RMSE                     1.98 (1.25 x authors' 2.00)     meets
Run C to the authors' lines, RMS       SNH 1.10, S_S 1.36 (1.0)        misses
Removal described, Table 6 (%)         CODtot 96 / 97, CODsol 99 /     meets
                                       101, TKN 97 / 95 (94 / 85)
Ammonium removal described (%)         92.5 / 82 (94 / 85)             misses
Effluent SNO                           not testable without the        --
                                       plant's DO
=====================================  ==============================  =========

The tests assert exactly the checks that meet their bar. So the sludge
production, the solids and the hydraulics are reproduced; the effluent
ammonium is reproduced on average but not over time, with or without the
calibration, at the assumed oxygen. Neither run, nor the authors' calibrated
simulation, follows effluent SNH or S_S better than a constant at the measured
mean (RMSE 1.28 and 1.27; the authors' lines 1.26 and 2.00): these data cannot
show that a model's dynamics add skill.

The oxygen dominates the misses. At DO 1 the nitrifiers wash out at this
sludge age and temperature (X_BA = 0 in the steady state) and the effluent
SNH bias is +6.4 (C) and +8.2 (P); at DO 3 it is -1.2 and -0.7, with X_BA 37
in run C. The campaign-mean SNO lies between the DO 1 and DO 3 runs (0.0 and
7.7 g N/m3 against 4.48 measured), a range too wide to test anything. The
authors' fit itself presumably ran at another oxygen than 2. Two other
departures: Fig. 3's waste pulses average about 180 m3/d against Table 2's 248
(the steady state uses 248, as the authors' did), and their autotroph share
comes from their steady-state step, before muA and bA took their final values.
The DO 1 and DO 3 runs are ``run_campaign(model, characterize_influent(),
values, do=1.0)`` (or ``do=3.0``), with ``values`` ``ref.TABLE5_CALIBRATED`` or
``None``; they are not run here.

References
----------
Petersen, B., Gernaey, K., Henze, M. & Vanrolleghem, P.A. (2002). Evaluation
of an ASM1 model calibration procedure on a municipal-industrial wastewater
treatment plant. Journal of Hydroinformatics 4(1), 15-38.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import jax.numpy as jnp
import numpy as np
import pytest
import zele_reference as ref

import aquakin
from aquakin.plant import IdealClarifier, SetpointSplitter
from aquakin.plant.influent import InfluentSeries

pytestmark = pytest.mark.validation

T_PLANT = 273.15 + ref.T_CELSIUS
#: The kLa (1/d) that holds each aerated tank near its oxygen setpoint: with
#: the largest uptake in the head tanks the oxygen sits within a few tenths of
#: a g/m3 of the setpoint.
KLA_HOLD = 5000.0
DO_CENTRAL = 2.0
DO_BRACKET = (1.0, 3.0)
SAMPLE_DT = 1.0 / 48.0  # d: the solution is saved every 30 min


# --- the influent -------------------------------------------------------------------


@dataclass(frozen=True)
class Influent:
    """The characterized influent at the 2-h sample times.

    Attributes
    ----------
    t : np.ndarray
        Sample times (d), shape ``(n,)``.
    C : dict[str, np.ndarray]
        ASM1 species concentrations at each sample, each shape ``(n,)``.
    clipped : int
        Number of samples whose SND came out negative and was set to 0.
    """

    t: np.ndarray
    C: dict[str, np.ndarray]
    clipped: int


def influent_flow(t: np.ndarray) -> np.ndarray:
    """The influent flow (m3/d) at times ``t``: Fig. 3's 2-h steps."""
    starts = np.array([s for s, _ in ref.INFLUENT_Q_STEPS])
    values = np.array([q for _, q in ref.INFLUENT_Q_STEPS])
    return values[np.clip(np.searchsorted(starts, t, side="right") - 1, 0, None)]


def characterize_influent() -> Influent:
    """Fractionate each influent sample as Petersen et al. (pp. 24-26) did.

    Returns
    -------
    Influent
        The ASM1 influent at the CODtot sample times.
    """
    t = np.asarray(ref.INFLUENT_COD_TOT_T)
    cod_tot = np.asarray(ref.INFLUENT_COD_TOT)
    cod_sol = np.interp(t, ref.INFLUENT_COD_SOL_T, ref.INFLUENT_COD_SOL)
    cod_st = np.interp(t, ref.INFLUENT_COD_ST_T, ref.INFLUENT_COD_ST)
    tkn = np.interp(t, ref.INFLUENT_TKN_T, ref.INFLUENT_TKN)
    snh = np.interp(t, ref.INFLUENT_NH4_T, ref.INFLUENT_NH4)
    eff_tot = np.interp(t, ref.EFFLUENT_COD_TOT_T, ref.EFFLUENT_COD_TOT)
    eff_sol = np.interp(t, ref.EFFLUENT_COD_SOL_T, ref.EFFLUENT_COD_SOL)

    si = np.clip(eff_sol - ref.EFFLUENT_SS_PER_COD * eff_tot, 0.0, cod_sol)  # eqs (9)-(10)
    ss = np.minimum(cod_st, cod_sol - si)  # CODst beyond CODsol - S_I is particulate (p. 25)
    rest = cod_sol - si - ss  # eq. (11): S_rest joins X_S
    particulate = cod_tot - cod_sol  # eq. (12)
    q = influent_flow(t)
    xi_share = ref.TABLE4_FRACTIONS["XI"] * np.sum(q * cod_tot) / np.sum(q * particulate)
    xi = xi_share * particulate
    xs = particulate - xi + rest + (cod_st - ss)

    i_nxi = np.where(t < ref.RAIN_END, ref.I_NXI_RAIN, ref.I_NXI_DRY)
    skn = tkn * cod_sol / cod_tot  # eq. (14)
    snd = skn - ref.I_NSI * si - snh  # eq. (15)
    clipped = int(np.sum(snd < 0))
    snd = np.maximum(snd, 0.0)
    # eq. (16), written as the TKN balance (13) so that a clipped SND keeps the
    # sample's TKN: identical to TKN - i_NXI X_I - SKN wherever SND >= 0.
    xnd = tkn - i_nxi * xi - ref.I_NSI * si - snh - snd
    # One sample (t = 5.25 d) measured nearly all of its TKN as ammonium, and leaves
    # -0.86 g N/m3 of XND: 0.05 % of the campaign's XND load, set to 0.
    xnd = np.maximum(xnd, 0.0)
    C = {"SI": si, "SS": ss, "XI": xi, "XS": xs, "SNH": snh, "SND": snd, "XND": xnd}
    return Influent(t=t, C=C, clipped=clipped)


def load_weighted_fractions(influent: Influent) -> dict[str, float]:
    """The influent's load-weighted COD fractions, to set beside Table 4."""
    q = influent_flow(influent.t)
    total = sum(np.sum(q * influent.C[s]) for s in ("SI", "SS", "XI", "XS"))
    return {s: float(np.sum(q * influent.C[s]) / total) for s in ("SI", "SS", "XS", "XI")}


def influent_series(model, influent: Influent) -> InfluentSeries:
    """The dynamic influent: Fig. 3's flow steps with the characterized samples.

    The concentrations are interpolated linearly between the 2-h samples; the
    flow holds each 2-h average and steps between them.
    """
    edges = np.array([max(s, 0.0) for s, _ in ref.INFLUENT_Q_STEPS])
    flows = np.array([q for _, q in ref.INFLUENT_Q_STEPS])
    t = np.concatenate([[0.0], np.repeat(edges[1:], 2), [6.0]])
    Q = np.repeat(flows, 2)
    C = np.zeros((t.size, model.n_species))
    for species, values in influent.C.items():
        C[:, model.species_index[species]] = np.interp(t, influent.t, values)
    C[:, model.species_index["SALK"]] = 7.0  # not measured; no ASM1 rate reads it
    return InfluentSeries(t=jnp.asarray(t), Q=jnp.asarray(Q), C=jnp.asarray(C), model=model)


def average_influent(model, influent: Influent):
    """The campaign-averaged influent (flow-weighted), for the steady state."""
    t = np.linspace(0.0, 6.0, 6 * 288 + 1)
    q = influent_flow(t)
    mean = {s: float(np.sum(q * np.interp(t, influent.t, v)) / np.sum(q)) for s, v in influent.C.items()}
    return model.influent({**mean, "SALK": 7.0}, Q=float(q.mean()))


# --- the plant ----------------------------------------------------------------------


def _step_expression(name: str, edges, values) -> tuple[str, dict[str, float]]:
    """A piecewise-constant flow as a time expression ``v0 + sum(dv_k step(t - t_k))``."""
    constants = {f"{name}0": float(values[0])}
    terms = [f"{name}0"]
    for k in range(1, len(values)):
        constants[f"{name}_t{k}"] = float(edges[k])
        constants[f"{name}_d{k}"] = float(values[k] - values[k - 1])
        terms.append(f"{name}_d{k}*step(t - {name}_t{k})")
    return " + ".join(terms), constants


@dataclass(frozen=True)
class Flows:
    """The settler underflow and the sludge waste flow, as unit settings.

    Attributes
    ----------
    underflow, waste : float or str
        A constant flow (m3/d) or a time expression of it.
    underflow_constants, waste_constants : dict[str, float]
        The named numbers each expression reads.
    """

    underflow: float | str
    waste: float | str
    underflow_constants: dict[str, float]
    waste_constants: dict[str, float]


def constant_flows(q_in: float, q_waste: float) -> Flows:
    """Flows for a constant influent ``q_in``: underflow 0.55 ``q_in``."""
    return Flows(ref.RECYCLE_RATIO * q_in, q_waste, {}, {})


def campaign_flows() -> Flows:
    """Fig. 3's flows: the underflow follows the influent's 2-h steps, and the
    sludge is wasted in the logbook's pulses."""
    edges = [max(s, 0.0) for s, _ in ref.INFLUENT_Q_STEPS]
    under, under_constants = _step_expression(
        "Qu", edges, [ref.RECYCLE_RATIO * q for _, q in ref.INFLUENT_Q_STEPS]
    )
    w_edges, w_values = [0.0], [0.0]
    for start, end, flow in ref.WASTE_PULSES:
        w_edges += [start, end]
        w_values += [flow, 0.0]
    waste, waste_constants = _step_expression("Qw", w_edges, w_values)
    return Flows(under, waste, under_constants, waste_constants)


def build_zele(model, influent, *, do: float, flows: Flows, recycle_buffer: float = 0.0) -> aquakin.Plant:
    """The Zele plant of Fig. 14, without the effluent buffer (see :func:`buffered`).

    Parameters
    ----------
    model : CompiledModel
        The ASM1 model.
    influent : InfluentSeries
        The influent (dynamic or constant).
    do : float
        Oxygen setpoint of every aerated tank (g O2/m3).
    flows : Flows
        The underflow and waste flow (:func:`campaign_flows` or
        :func:`constant_flows`).
    recycle_buffer : float, optional
        Volume (m3) of a mixed tank on the settler underflow, the tracer
        model's 1000 m3 (p. 23); 0 (default) for none, as in Fig. 14.

    Returns
    -------
    aquakin.Plant
    """
    plant = aquakin.Plant("zele", time_unit="d")
    aeration = aquakin.Aeration(kla=KLA_HOLD, do_sat=do)
    tanks = [f"tank{k + 1}" for k in range(ref.AERATION_TANKS)]
    tanks += [f"line{k + 1}" for k in range(ref.SLUDGE_LINE_TANKS)]
    recycle = [f"recycle{k + 1}" for k in range(ref.RECYCLE_LINE_TANKS)]
    volumes = dict.fromkeys(tanks, ref.AERATION_TANK_VOLUME)
    volumes |= dict.fromkeys(recycle, ref.RECYCLE_LINE_TANK_VOLUME)
    if recycle_buffer:
        recycle.insert(0, "underflow_buffer")
        volumes["underflow_buffer"] = recycle_buffer
    for name, volume in volumes.items():
        ports = ["in", "ras"] if name == tanks[0] else ["in"]
        plant.add_unit(aquakin.CSTRUnit(name, model, volume=volume, input_port_names=ports,
                                        conditions={"T": T_PLANT}, aeration=aeration))
    plant.add_unit(IdealClarifier("settler", model, underflow_Q=flows.underflow,
                                  capture_efficiency=1.0 - ref.F_NS,
                                  constants=flows.underflow_constants))
    plant.add_unit(SetpointSplitter("waste_split", model, {"waste": flows.waste},
                                    remainder_port="ras", constants=flows.waste_constants))
    for upstream, downstream in pairwise(tanks):
        plant.connect(f"{upstream}.out", f"{downstream}.in")
    plant.connect(f"{tanks[-1]}.out", "settler")
    plant.connect("settler.underflow", f"{recycle[0]}.in")
    for upstream, downstream in pairwise(recycle):
        plant.connect(f"{upstream}.out", f"{downstream}.in")
    plant.connect(f"{recycle[-1]}.out", "waste_split")
    plant.connect("waste_split.ras", f"{tanks[0]}.ras")
    plant.add_influent("feed", influent, to=f"{tanks[0]}.in")
    return plant


# --- the parameter sets -------------------------------------------------------------


def parameters(plant: aquakin.Plant, values: dict[str, float] | None) -> jnp.ndarray:
    """The plant parameters with ``values`` holding at the plant temperature.

    Parameters
    ----------
    plant : aquakin.Plant
        A plant built by :func:`build_zele`.
    values : dict[str, float] or None
        ASM1 parameter values at 10.5 degC (Table 5's columns), or ``None`` for
        the shipped defaults, which the model's temperature factors carry to
        10.5 degC.

    Returns
    -------
    jnp.ndarray
        The plant parameter vector.
    """
    if values is None:
        return plant.parameter_values()
    model = plant.units["tank1"].model
    names = {int(i): name for name, i in model.param_index.items()}
    at_reference = dict(values)
    for index, ln_theta, ref_T, _ in model.temperature_corrections:
        name = names[int(index)]
        if name in at_reference:
            at_reference[name] = values[name] * float(np.exp(-ln_theta * (T_PLANT - ref_T)))
    return plant.parameter_values({f"{model.name}.{k}": v for k, v in at_reference.items()})


# --- the runs -----------------------------------------------------------------------


def buffered(t: np.ndarray, Q: np.ndarray, C: np.ndarray, volume: float) -> np.ndarray:
    """Pass a stream through a completely mixed tank without reactions.

    The authors' effluent buffer (3500 m3, p. 28) only delays and smooths the
    settler overflow, and nothing downstream feeds back, so it is applied to the
    solved overflow: ``dC/dt = Q/V (C_in - C)`` integrated exactly over each
    output interval with the inflow held at the interval's mean, starting from
    the inflow concentration.

    Parameters
    ----------
    t : np.ndarray
        Times (d), shape ``(n,)``, ascending.
    Q : np.ndarray
        Inflow (m3/d) at ``t``, shape ``(n,)``.
    C : np.ndarray
        Inflow concentrations at ``t``, shape ``(n, ...)``.
    volume : float
        Tank volume (m3).

    Returns
    -------
    np.ndarray
        The outflow concentrations at ``t``, the shape of ``C``.
    """
    out = np.empty_like(C)
    out[0] = C[0]
    for k in range(1, t.size):
        decay = np.exp(-0.5 * (Q[k] + Q[k - 1]) * (t[k] - t[k - 1]) / volume)
        out[k] = 0.5 * (C[k] + C[k - 1]) + (out[k - 1] - 0.5 * (C[k] + C[k - 1])) * decay
    return out


@dataclass(frozen=True)
class Run:
    """One dynamic run of the campaign.

    Attributes
    ----------
    t : np.ndarray
        Output times (d), shape ``(n,)``.
    effluent : dict[str, np.ndarray]
        Effluent concentrations after the buffer, each ``(n,)``.
    steady : dict[str, float]
        The starting steady state's checks: ``waste_cod`` (kg COD over the six
        days at the average waste flow), ``sludge_ss`` (g SS/L in the last
        aeration tank), ``xba`` (g COD/m3) and ``autotroph_fraction``.
    """

    t: np.ndarray
    effluent: dict[str, np.ndarray]
    steady: dict[str, float]


_PARTICULATE = ("XI", "XS", "XB_H", "XB_A", "XP")


def _steady_checks(plant: aquakin.Plant, state) -> dict[str, float]:
    index = plant.units["tank1"].model.species_index
    states = plant.states_by_unit(state)
    tank, recycle = states[f"tank{ref.AERATION_TANKS}"], states[f"recycle{ref.RECYCLE_LINE_TANKS}"]
    sludge = sum(float(tank[index[s]]) for s in _PARTICULATE)
    return {
        "waste_cod": ref.Q_WASTE_MEAN * sum(float(recycle[index[s]]) for s in _PARTICULATE) * 6.0 / 1e3,
        "sludge_ss": sludge / 1e3 / ref.COD_PER_SS,
        "xba": float(tank[index["XB_A"]]),
        "autotroph_fraction": float(tank[index["XB_A"]]) / sludge,
    }


def run_campaign(model, influent: Influent, values: dict[str, float] | None, *, do: float) -> Run:
    """Solve the six days from the steady state on the averaged influent.

    Parameters
    ----------
    model : CompiledModel
        The ASM1 model.
    influent : Influent
        The characterized influent.
    values : dict[str, float] or None
        Parameter values at 10.5 degC, or ``None`` for the shipped defaults.
    do : float
        The oxygen setpoint (g O2/m3).

    Returns
    -------
    Run
    """
    steady_plant = build_zele(model, average_influent(model, influent), do=do,
                              flows=constant_flows(ref.Q_IN_MEAN, ref.Q_WASTE_MEAN))
    steady = steady_plant.steady_state(parameters(steady_plant, values))
    assert bool(steady.converged)
    plant = build_zele(model, influent_series(model, influent), do=do, flows=campaign_flows())
    t_eval = jnp.arange(0.0, 6.0 + SAMPLE_DT / 2, SAMPLE_DT)
    solution = plant.solve((0.0, 6.0), t_eval, parameters(plant, values), y0=steady.state)
    overflow = plant.stream(solution, "settler.overflow")
    t, Q, C = np.asarray(solution.t), np.asarray(overflow.Q).reshape(-1), np.asarray(overflow.C)
    out = buffered(t, Q, C, ref.EFFLUENT_BUFFER_DYNAMIC)
    effluent = {s: out[:, i] for s, i in model.species_index.items()}
    return Run(t=t, effluent=effluent, steady=_steady_checks(steady_plant, steady.state))


#: Tracer test (Fig. 4): the mean residence time of the 2600 m3 of aeration tank
#: and sludge line was 2.6 h (p. 21), so influent plus underflow carried
#: 2600 m3 / 2.6 h through them.
TRACER_RESIDENCE_TIME = 2.6 / 24.0  # d
TRACER_MASS = 1500.0  # g LiCl as Li, the order Fig. 4's data imply
TRACER_Q_IN = (ref.AERATION_TANKS + ref.SLUDGE_LINE_TANKS) * ref.AERATION_TANK_VOLUME / (
    TRACER_RESIDENCE_TIME * (1.0 + ref.RECYCLE_RATIO)
)


def tracer_response(model) -> tuple[np.ndarray, np.ndarray]:
    """The LiCl pulse through the tracer model's layout (p. 23), per gram added.

    The tracer is carried as the inert soluble species S_I in a plant holding
    nothing else, so no reaction acts on it. TRACER_MASS grams enter the first
    tank at t = 0 (a mass of the order the data imply, so the concentrations
    stay well above the solver's absolute tolerance) and the response is read
    where the mixed liquor flows over into the clarifiers (the end of the
    sludge line).

    Parameters
    ----------
    model : CompiledModel
        The ASM1 model.

    Returns
    -------
    tuple of np.ndarray
        Times (d) every 0.005 d to 0.5 d, and the concentration per gram
        added (g/m3 per g).
    """
    plant = build_zele(model, model.influent({}, Q=TRACER_Q_IN), do=0.0,
                       flows=constant_flows(TRACER_Q_IN, 0.0),
                       recycle_buffer=ref.EFFLUENT_BUFFER_TRACER)
    empty = jnp.zeros(model.n_species)
    pulse = empty.at[model.species_index["SI"]].set(TRACER_MASS / ref.AERATION_TANK_VOLUME)
    y0 = plant.initial_state({name: (pulse if name == "tank1" else empty) for name in plant.units
                              if isinstance(plant.units[name], aquakin.CSTRUnit)})
    t_eval = jnp.linspace(0.0, 0.5, 101)
    solution = plant.solve((0.0, 0.5), t_eval, plant.parameter_values(), y0=y0)
    overflow = plant.stream(solution, f"line{ref.SLUDGE_LINE_TANKS}.out")
    return np.asarray(solution.t), np.asarray(overflow.C)[:, model.species_index["SI"]] / TRACER_MASS


def fit_tracer_mass(t: np.ndarray, response: np.ndarray) -> tuple[float, np.ndarray]:
    """The tracer mass that best fits Fig. 4's data, the case's one free scale.

    Returns
    -------
    tuple
        The mass (g) and the fitted concentrations at the data times (mg/L).
    """
    at_data = np.interp(ref.TRACER_LI_T, t, response)
    data = np.asarray(ref.TRACER_LI)
    mass = float(at_data @ data / (at_data @ at_data))
    return mass, mass * at_data


# --- scoring ------------------------------------------------------------------------


def errors(run: Run, species: str) -> dict[str, float]:
    """A run's effluent ``species`` against the data of Figs 16-18.

    Returns
    -------
    dict
        ``rmse`` and ``bias`` (simulated minus measured, at the sample times),
        ``authors_rmse`` (the authors' simulated line against the same data),
        ``constant_rmse`` (a constant at the measured mean) and ``to_authors``
        (the RMS distance of the run from the authors' line).
    """
    t = np.asarray(getattr(ref, f"EFFLUENT_{species}_T"))
    data = np.asarray(getattr(ref, f"EFFLUENT_{species}"))
    t_line = np.asarray(getattr(ref, f"AUTHORS_{species}_T"))
    line = np.asarray(getattr(ref, f"AUTHORS_{species}"))
    simulated = np.interp(t, run.t, run.effluent[species])
    return {
        "rmse": float(np.sqrt(np.mean((simulated - data) ** 2))),
        "bias": float(np.mean(simulated - data)),
        "authors_rmse": float(np.sqrt(np.mean((np.interp(t, t_line, line) - data) ** 2))),
        "constant_rmse": float(np.std(data)),
        "to_authors": float(np.sqrt(np.mean((np.interp(t_line, run.t, run.effluent[species]) - line) ** 2))),
    }


def removal_shares(model, run: Run) -> dict[str, float]:
    """Table 6: the share (%) of each measured removal the run describes.

    The removal is one minus the mean effluent over the mean influent, the
    influent measured and the effluent simulated, against Table 6's measured
    removals. The effluent TKN counts the nitrogen of the biomass and of the
    particulate products and inerts at the model's ``i_XB`` and ``i_XP``.
    """
    values = model.parameter_values()
    i_xb, i_xp = (float(values[model.param_index[k]]) for k in ("i_XB", "i_XP"))
    mean = {s: float(np.mean(c)) for s, c in run.effluent.items()}
    effluent = {
        "CODtot": sum(mean[s] for s in ("SI", "SS", *_PARTICULATE)),
        "CODsol": mean["SI"] + mean["SS"],
        "TKN": mean["SNH"] + mean["SND"] + mean["XND"] + i_xb * (mean["XB_H"] + mean["XB_A"])
        + i_xp * (mean["XP"] + mean["XI"]),
        "NH4": mean["SNH"],
    }
    influent = {"CODtot": ref.INFLUENT_COD_TOT, "CODsol": ref.INFLUENT_COD_SOL,
                "TKN": ref.INFLUENT_TKN, "NH4": ref.INFLUENT_NH4}
    removal = {k: 100.0 * (1.0 - effluent[k] / float(np.mean(influent[k]))) for k in effluent}
    return {k: 100.0 * removal[k] / ref.TABLE6_MEASURED[k] for k in effluent}


# --- the tests ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def influent():
    return characterize_influent()


@pytest.fixture(scope="module")
def run_c(asm1, influent):
    """Run C: Table 5's calibrated values, at the central oxygen setpoint."""
    return run_campaign(asm1, influent, ref.TABLE5_CALIBRATED, do=DO_CENTRAL)


@pytest.fixture(scope="module")
def run_p(asm1, influent):
    """Run P: the shipped defaults, at the central oxygen setpoint."""
    return run_campaign(asm1, influent, None, do=DO_CENTRAL)


def test_the_digitized_influent_carries_table_2s_loads():
    # The figures are read correctly: the flow-weighted COD and TKN loads of
    # Figs 3, 5 and 6 are Table 2's (5607 kg COD/d and 342 kg TKN/d).
    t = np.linspace(0.0, 6.0, 6 * 288 + 1)
    q = influent_flow(t)
    cod = np.mean(q * np.interp(t, ref.INFLUENT_COD_TOT_T, ref.INFLUENT_COD_TOT)) / 1e3
    tkn = np.mean(q * np.interp(t, ref.INFLUENT_TKN_T, ref.INFLUENT_TKN)) / 1e3
    assert cod == pytest.approx(5607.0, rel=0.01)
    assert tkn == pytest.approx(342.0, rel=0.01)


@pytest.mark.slow
def test_the_tracer_test_is_reproduced_by_the_layout(asm1):
    # R1: the layout's residence-time distribution, with the tracer mass as
    # its only free scale, fits Fig. 4 within 1.25 times the authors' own fit,
    # and peaks at 0.10 +/- 0.01 d.
    t, response = tracer_response(asm1)
    _, fitted = fit_tracer_mass(t, response)
    data = np.asarray(ref.TRACER_LI)
    authors = np.interp(ref.TRACER_LI_T, ref.AUTHORS_TRACER_LI_T, ref.AUTHORS_TRACER_LI)
    rms, authors_rms = (float(np.sqrt(np.mean((x - data) ** 2))) for x in (fitted, authors))
    assert rms <= 1.25 * authors_rms
    fine = np.linspace(0.0, 0.5, 1001)
    assert float(fine[np.argmax(np.interp(fine, t, response))]) == pytest.approx(0.10, abs=0.01)


@pytest.mark.slow
def test_the_sludge_balance_is_reproduced(run_c, run_p):
    # R2: the steady state on the averaged influent wastes the campaign's
    # sludge (19,535 kg COD) within 10 % with the calibrated values, 20 % with
    # the shipped ones, and holds Table 3's 4.0 g SS/L within 15 %.
    assert run_c.steady["waste_cod"] == pytest.approx(ref.WASTE_SLUDGE_COD_MEASURED, rel=0.10)
    assert run_c.steady["sludge_ss"] == pytest.approx(ref.SLUDGE_SS, rel=0.15)
    assert run_p.steady["waste_cod"] == pytest.approx(ref.WASTE_SLUDGE_COD_MEASURED, rel=0.20)


@pytest.mark.slow
def test_the_mean_effluent_ammonium_is_reproduced(run_c, run_p):
    # R3's bias part: the campaign-mean effluent SNH is within 1.0 g N/m3 of
    # the measured mean with the calibrated values, 2.5 with the shipped ones.
    # (Its RMSE is not: see the module docstring.)
    assert abs(errors(run_c, "SNH")["bias"]) <= 1.0
    assert abs(errors(run_p, "SNH")["bias"]) <= 2.5


@pytest.mark.slow
def test_the_calibrated_run_follows_effluent_ss_as_well_as_the_authors(run_c):
    # R4: effluent S_S within 1.25 times the RMSE of the authors' own line.
    score = errors(run_c, "SS")
    assert score["rmse"] <= 1.25 * score["authors_rmse"]


@pytest.mark.slow
def test_the_cod_and_tkn_removals_are_described(asm1, run_c, run_p):
    # R6 for the removals it meets: CODtot, CODsol and TKN to >= 94 % of the
    # measured removal with the calibrated values (the authors' 99-100 %),
    # >= 85 % with the shipped ones. NH4 is not met: see the module docstring.
    calibrated, shipped = removal_shares(asm1, run_c), removal_shares(asm1, run_p)
    for quantity in ("CODtot", "CODsol", "TKN"):
        assert calibrated[quantity] >= 94.0, quantity
        assert shipped[quantity] >= 85.0, quantity
