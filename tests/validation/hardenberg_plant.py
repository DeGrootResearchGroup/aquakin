"""WWTP Hardenberg (Meijer et al. 2001) as a plant of the shipped ``asm2d_tud``.

The plant, its averaged inputs and its averaged measurements, as Meijer, van
Loosdrecht & Heijnen (2001) give them, and the steady state of the plant built
from them. ``test_asm2d_tud_hardenberg.py`` compares the steady state with the
measurements; the figure script draws the same cases.

Layout (Fig. 1, p. 2712; Meijer 2004, section 3.2.3): influent -> R1 (anaerobic,
three tanks in series) -> S (selector) -> R2 (anoxic) -> R3 (alternately
aerated carrousel) -> R4 (aerated carrousel) -> settler. Recycle A takes R2's
mixed liquor to R1, B takes R4's to R2, C takes R4's to R3; the return sludge
goes to S through a non-aerated tank (the sludge blanket of the settler, Table
1), and the overflow of the sludge thickener enters R2. Each carrousel is six
tanks in a ring, its internal circulation estimated from the flow velocity.
"""

from dataclasses import dataclass

import numpy as np

from aquakin.plant import Plant
from aquakin.plant._builder_support import reactor_conditions
from aquakin.plant.clarifier import IdealClarifier
from aquakin.plant.cstr import Aeration, CSTRUnit
from aquakin.plant.mixer import SetpointSplitter

# --- Table 1 (p. 2713): volumes (m3) --------------------------------------------
V_R1 = 1480.0
V_S = 740.0
V_R2 = 2290.0
V_R3 = 4190.0
V_R4 = 4190.0
V_BLANKET = 150.0  # the sludge blanket settler, where the return sludge denitrifies
CARROUSEL_TANKS = 6
R1_TANKS = 3
#: Internal circulation of each carrousel (m3/d), Table 1.
Q_CIRCULATION = 635040.0

# --- Flows (m3/d): Table 1 measured, Table 4 (p. 2716) balanced -----------------
Q_IN = 6855.0
Q_THICKENER = 102.0  # Table 4, balanced
Q_RAS = 8226.0  # Table 4, balanced (1.2 Q_in)
Q_A = 22415.0  # Table 4, balanced
Q_B = 44300.0  # the calibrated value (p. 2717)
Q_C = 59174.0  # Table 1, measured
#: Recycle A is drawn from R2 at 4895 / 4654 times R2's solids (Table 4, X_A over
#: Table 3's measured R2 solids): the authors modelled settling in R2.
A_THICKENING = 4895.0 / 4654.0

# --- Table 3 (p. 2715): the controlled oxygen and solids ------------------------
DO_R3 = 0.6
DO_R4 = 2.8
X_R4 = 4693.0  # g COD/m3 particulate, held by the waste flow
#: The effluent particulate COD of the authors' simulation (Table 3, italics): a
#: fixed loss of solids over the settler, set from this, not compared.
X_EFFLUENT = 5.0

# --- Table 2 (p. 2714): the model influent (STOWA characterization) -------------
INFLUENT = {
    "SO": 0.0, "SF": 109.0, "SA": 91.0, "SNH": 52.0, "SNO": 0.0, "SPO": 6.6,
    "SI": 40.0, "SHCO": 0.008,  # 8 mol HCO3/m3 in the model's kmol/m3
    "XI": 174.8, "XS": 188.7, "XA": 0.01, "XH": 0.01, "XPAO": 0.01,
    "XPP": 0.001, "XPHA": 0.001, "XGLY": 0.001,
    "XTSS": 308.6,  # Table 2, measured TSS
}
#: The thickener overflow (Table 2): its solids are not given; it is taken as
#: clear water with the listed solubles.
THICKENER = {"SNH": 55.9, "SPO": 47.2, "SHCO": 0.008}

#: The campaign's temperature is not stated. Meijer (2004, Fig. 4.4) measured
#: 18.5-20 degC on 22 June 1998, the day before; its simulation used 17.6 degC.
T_CELSIUS = 17.6
T_BAND = (17.0, 20.0)

COD_PARTICULATES = ("XI", "XS", "XH", "XPAO", "XPHA", "XGLY", "XA")


@dataclass(frozen=True)
class Layout:
    """The choices the paper leaves open, each a stated assumption."""

    #: S and R2 as one tank (2001's sentence read literally) or two (2004).
    s_r2_separate: bool = True
    temperature_c: float = T_CELSIUS


def _tank(name, model, volume, inputs, conditions, aeration=None):
    return CSTRUnit(
        name=name,
        model=model,
        volume=volume,
        input_port_names=list(inputs),
        conditions=dict(conditions),
        aeration=aeration,
    )


def _carrousel(plant, model, prefix, volume, conditions, do_setpoint, inputs):
    """Six tanks in a ring; the last one's outlet splits into the circulation
    and the onward flow. Every tank is aerated by one controller that measures
    the third tank (Meijer 2004, section 4.2.4, for this plant's carrousels)."""
    v = volume / CARROUSEL_TANKS
    sensor = f"{prefix}3"
    for i in range(1, CARROUSEL_TANKS + 1):
        ports = ["circulation", *inputs] if i == 1 else ["in"]
        aeration = Aeration(do_setpoint=do_setpoint, controller=f"{prefix}_do", sensor=sensor)
        plant.add_unit(_tank(f"{prefix}{i}", model, v, ports, conditions, aeration))
        if i > 1:
            plant.connect(f"{prefix}{i - 1}", f"{prefix}{i}.in")
    plant.add_unit(
        SetpointSplitter(
            name=f"{prefix}_ring",
            model=model,
            output_port_flows={"circulation": Q_CIRCULATION},
            remainder_port="onward",
        )
    )
    plant.connect(f"{prefix}{CARROUSEL_TANKS}", f"{prefix}_ring")
    plant.connect(f"{prefix}_ring.circulation", f"{prefix}1.circulation")


#: The main case: S and R2 as two tanks, at 17.6 degC.
MAIN = Layout()


def hardenberg_plant(model, q_waste, layout=MAIN):
    """The plant at waste flow ``q_waste`` (m3/d)."""
    conditions = {**reactor_conditions(model), "T": 273.15 + layout.temperature_c}
    plant = Plant("Hardenberg", time_unit="d")
    particulates = [s for s in model.species if model.species_phases[s] == "particulate"]
    # R1: three anaerobic tanks; the first receives the influent and recycle A.
    plant.add_unit(_tank("R1_1", model, V_R1 / R1_TANKS, ["feed", "A"], conditions))
    for i in range(2, R1_TANKS + 1):
        plant.add_unit(_tank(f"R1_{i}", model, V_R1 / R1_TANKS, ["in"], conditions))
        plant.connect(f"R1_{i - 1}", f"R1_{i}.in")
    anoxic_in = ["thickener", "B"]
    if layout.s_r2_separate:
        plant.add_unit(_tank("S", model, V_S, ["in", "ras"], conditions))
        plant.add_unit(_tank("R2", model, V_R2, ["in", *anoxic_in], conditions))
        plant.connect(f"R1_{R1_TANKS}", "S.in")
        plant.connect("S", "R2.in")
    else:
        plant.add_unit(_tank("R2", model, V_S + V_R2, ["in", "ras", *anoxic_in], conditions))
        plant.connect(f"R1_{R1_TANKS}", "R2.in")
    # Recycle A leaves R2 thickened: an ideal split whose underflow is Q_A at
    # A_THICKENING times R2's particulates.
    q_r2 = Q_IN + Q_THICKENER + Q_A + Q_B + Q_RAS
    plant.add_unit(
        IdealClarifier(
            name="R2_A",
            model=model,
            underflow_Q=Q_A,
            capture_efficiency=A_THICKENING * Q_A / q_r2,
            particulate_species=particulates,
        )
    )
    plant.connect("R2", "R2_A")
    plant.connect("R2_A.underflow", "R1_1.A")
    _carrousel(plant, model, "R3", V_R3, conditions, DO_R3, ["in", "C"])
    plant.connect("R2_A.overflow", "R31.in")
    _carrousel(plant, model, "R4", V_R4, conditions, DO_R4, ["in"])
    plant.connect("R3_ring.onward", "R41.in")
    plant.add_unit(
        SetpointSplitter(
            name="R4_out",
            model=model,
            output_port_flows={"B": Q_B, "C": Q_C},
            remainder_port="settler",
        )
    )
    plant.connect("R4_ring.onward", "R4_out")
    plant.connect("R4_out.B", "R2.B")
    plant.connect("R4_out.C", "R31.C")
    # Settler: ideal, with the effluent solids a fixed loss.
    q_settler = Q_IN + Q_THICKENER + Q_RAS
    q_effluent = Q_IN + Q_THICKENER - q_waste
    plant.add_unit(
        IdealClarifier(
            name="settler",
            model=model,
            underflow_Q=Q_RAS + q_waste,
            capture_efficiency=1.0 - q_effluent * X_EFFLUENT / (q_settler * X_R4),
            particulate_species=particulates,
        )
    )
    plant.connect("R4_out.settler", "settler")
    plant.add_unit(
        SetpointSplitter(
            name="underflow", model=model, output_port_flows={"waste": q_waste}, remainder_port="ras"
        )
    )
    plant.connect("settler.underflow", "underflow")
    plant.add_unit(_tank("blanket", model, V_BLANKET, ["in"], conditions))
    plant.connect("underflow.ras", "blanket.in")
    plant.connect("blanket", "S.ras" if layout.s_r2_separate else "R2.ras")
    plant.add_influent("feed", model.influent(INFLUENT, Q=Q_IN), to="R1_1.feed")
    plant.add_influent("thickener", model.influent(THICKENER, Q=Q_THICKENER), to="R2.thickener")
    return plant


def particulate_cod(model, C):
    """Particulate COD (g COD/m3): the COD of the particulate states."""
    index = [model.species.index(s) for s in COD_PARTICULATES]
    return float(np.sum(np.asarray(C)[index]))


def model_parameters(model, values):
    """``model``'s default parameters with the constants ``values``."""
    params = model.default_parameters()
    for name, value in values.items():
        params = params.at[model.param_index[name]].set(value)
    return params


def total_phosphorus(model, C, values):
    """Total phosphorus (g P/m3) of a stream of ``model`` whose constants are
    the defaults with ``values``: each species' P content at those constants."""
    contents = model.composition(params=model_parameters(model, values))
    weights = np.array([float(contents[s].get("P", 0.0)) for s in model.species])
    return float(np.asarray(C) @ weights)




#: The waste flow is found to this precision of R4's particulate COD (g COD/m3),
#: a ten-thousandth of the controlled value.
X_R4_TOLERANCE = 0.5


def _waste_parameters(plant, params, q_waste):
    """``params`` with the waste flow ``q_waste`` and the settler set to match."""
    q_settler = Q_IN + Q_THICKENER + Q_RAS
    q_effluent = Q_IN + Q_THICKENER - q_waste
    values = {
        "underflow.waste": q_waste,
        "settler.underflow_Q": Q_RAS + q_waste,
        "settler.capture_efficiency": 1.0 - q_effluent * X_EFFLUENT / (q_settler * X_R4),
    }
    for name, value in values.items():
        params = params.at[plant.parameter_index(name)].set(value)
    return params


def with_values(plant, model, values, temperature_c=T_CELSIUS):
    """The plant's default parameters with the model constants ``values`` and
    every tank at ``temperature_c``."""
    params = plant.default_parameters()
    for name, value in values.items():
        params = params.at[plant.parameter_index(f"{model.name}.{name}")].set(value)
    for name in plant.parameter_names():
        if name.endswith(".T") and not name.startswith(f"{model.name}."):
            params = params.at[plant.parameter_index(name)].set(273.15 + temperature_c)
    return params


@dataclass(frozen=True)
class Steady:
    """A steady state that holds R4's particulate COD at ``X_R4``."""

    q_waste: float
    state: object
    streams: dict


def steady_at_controlled_solids(plant, model, params, q_waste=219.0, y0=None, max_steps=12):
    """The steady state whose waste flow holds R4's particulate COD at ``X_R4``.

    The secant method on the waste flow, each steady state warm-started from
    the last (the plant parameters change, not the plant, so nothing recompiles).

    Raises
    ------
    RuntimeError
        If a steady state does not converge, or the waste flow is not found in
        ``max_steps``.
    """

    def r4_solids(q):
        nonlocal y0
        p = _waste_parameters(plant, params, q)
        steady = plant.steady_state(p, y0, tol=1e-8)
        if not bool(steady.converged):
            raise RuntimeError(f"the steady state at a waste flow of {q:g} m3/d did not converge")
        y0 = steady.state
        streams = plant.outputs_at(0.0, steady.state, p)
        return particulate_cod(model, streams[("R46", "out")].C) - X_R4, steady.state, streams

    q0, q1 = q_waste, q_waste * 1.1
    f0, _, _ = r4_solids(q0)
    for _ in range(max_steps):
        f1, state, streams = r4_solids(q1)
        if abs(f1) < X_R4_TOLERANCE:
            return Steady(q1, state, streams)
        q0, q1, f0 = q1, q1 - f1 * (q1 - q0) / (f1 - f0), f1
    raise RuntimeError(f"no waste flow held R4 at {X_R4} g COD/m3 in {max_steps} steps")
