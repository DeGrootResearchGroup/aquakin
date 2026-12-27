"""WWTP Holten (van Veldhuizen et al. 1999) as a plant of the shipped ``asm2d_tud``.

The plant and its averaged inputs as van Veldhuizen, van Loosdrecht & Heijnen
(1999) give them for the two-day campaign of November 1995, and the steady state
of the plant built from them. ``test_asm2d_tud_holten.py`` compares it with the
measured profile (Fig. 3) and the authors' simulation (Table 8).

Layout (Fig. 2 and Table 4, the authors' SIMBA set-up): four anaerobic tanks
with the phosphate stripper between the third and the fourth, a selector that
receives the return sludge, four anoxic tanks (the last returning 9600 m3/d to
the first anaerobic tank), two simultaneous aerobic/anoxic tanks, four aerobic
tanks and the settler. The stripper withdraws 450 m3/d of phosphate-rich water,
which leaves the modelled plant (it is precipitated with iron elsewhere).
"""

from aquakin.plant import Plant
from aquakin.plant._builder_support import reactor_conditions
from aquakin.plant.clarifier import IdealClarifier
from aquakin.plant.cstr import Aeration, CSTRUnit
from aquakin.plant.mixer import SetpointSplitter
from tests.helpers import model_parameters
from tests.validation.plant_steady import (
    ImplicitEuler,
    oxygen_species,
    steady_holding,
    with_values,
)

# --- Table 4: the SIMBA tanks (m3) ------------------------------------------------
ANAEROBIC = (("An1", 87.5), ("An2", 87.5), ("An3", 80.5))
STRIPPER = 55.5
ANAEROBIC_4 = 39.0
SELECTOR = 79.0
ANOXIC = (("Ax1", 158.5), ("Ax2", 158.5), ("Ax3", 197.5), ("Ax4", 197.5))
SIMULTANEOUS = (("Si1", 395.0), ("Si2", 395.0))
AEROBIC = (("Ae1", 395.0), ("Ae2", 395.0), ("Ae3", 395.0), ("Ae4", 395.0))

# --- Table 5 (measurements of November 1995): flows (m3/d) --------------------------
Q_IN = 4757.0
Q_STRIPPER = 450.0
Q_RETURN = 9600.0  # anoxic compartment 4 to anaerobic compartment 1
Q_RAS = 10050.0
#: The yearly surplus sludge (1988-1992), for orientation only: in 1995 the
#: surplus was not measured, the MLSS being held instead.
Q_WASTE_YEARLY = 70.0

#: The mixed liquor suspended solids held by the waste flow (g TSS/m3), Table 5.
MLSS = 6500.0
MLSS_TOLERANCE = 1.0
#: The effluent suspended solids (g TSS/m3): not given; a typical clarified
#: effluent, which sets the settler's fixed loss of solids (not compared).
EFFLUENT_TSS = 10.0

# --- Dissolved oxygen (g/m3, p. 3463) and temperature -------------------------------
DO_SIMULTANEOUS = 0.2
DO_AEROBIC = 4.0
T_CELSIUS = 12.0  # p. 3463
T_RECORDED = (10.0, 14.0)

# --- Table 6 (validation and calibration) and Table 5: the influent -----------------
INFLUENT_COD = {"SF": 143.0, "SA": 71.0, "SI": 24.0, "XI": 86.0, "XS": 192.0}
INFLUENT_TKN = 51.0
INFLUENT_TP = 7.3
#: The influent's nitrogen and phosphorus, three ways (issue #1840). Table 5
#: measured Kjeldahl N and total P and the paper does not say how the simulation
#: split them. Until 2026-12-24 only the third was used.
#:
#: - ``MEASURED_TOTALS``, judged against the measurements: ammonium 51 and
#:   phosphate 7.3, the organics (``ORGANIC_CONTENTS``) with no N or P, so that
#:   Table 5's totals hold.
#: - ``AUTHORS_SIMULATION``, compared with the authors' simulation (Table 8):
#:   ammonium 51 and phosphate 7.3 with the organics' N and P on top (about 64 g
#:   N/m3 and 11.5 g P/m3 at ``asm2d_tud``'s contents). **Inferred**: Fig. 3 plots the influent at 51 and 7.3,
#:   and its next point is the mix with the return flow at those values; the
#:   paper does not state it.
#: - ``GUIDELINE``: the totals less the organics' N and P, as the Dutch
#:   characterization guideline the paper cites does it (Brdjanovic et al. 2000,
#:   Table 2): ammonium 37 and phosphate 3.1.
MEASURED_TOTALS = "measured totals"
AUTHORS_SIMULATION = "as the authors' simulation appears to have used"
GUIDELINE = "by the characterization guideline"
INFLUENT_CASES = (MEASURED_TOTALS, AUTHORS_SIMULATION, GUIDELINE)
#: ``asm2d_tud``'s N and P contents of the organics fed (SF, SI, XI, XS).
ORGANIC_CONTENTS = ("iN_SF", "iN_SI", "iN_XI", "iN_XS", "iP_SF", "iP_SI", "iP_XI", "iP_XS")
#: Alkalinity is not given: 5 mol HCO3/m3, in the model's kmol/m3.
INFLUENT_ALKALINITY = 0.005
#: The influent suspended solids: not given; the particulate COD at the
#: model's 0.75 g TSS/g COD.
TSS_PER_COD = 0.75


def case_constants(values, case):
    """``values`` with what ``case`` needs: ``MEASURED_TOTALS`` takes the N and P
    contents of the organics to zero, in the influent and in the plant."""
    return {**values, **(dict.fromkeys(ORGANIC_CONTENTS, 0.0) if case == MEASURED_TOTALS else {})}


def influent_composition(model, values, case=GUIDELINE):
    """The influent of ``case`` (one of ``INFLUENT_CASES``) at the constants
    ``values`` (``case_constants``'s): Table 6's COD, with Table 5's TKN and total
    P as ammonium and phosphate, less the organics' N and P for ``GUIDELINE``."""
    organic_n = organic_p = 0.0
    if case == GUIDELINE:
        contents = model.composition(params=model_parameters(model, values))
        organic_n = sum(float(contents[s].get("N", 0.0)) * c for s, c in INFLUENT_COD.items())
        organic_p = sum(float(contents[s].get("P", 0.0)) * c for s, c in INFLUENT_COD.items())
    return {
        **INFLUENT_COD,
        "SNH": INFLUENT_TKN - organic_n,
        "SPO": INFLUENT_TP - organic_p,
        "SNO": 0.0,
        "SO": 0.0,
        "SHCO": INFLUENT_ALKALINITY,
        "XH": 0.01, "XPAO": 0.01, "XA": 0.01, "XPP": 0.001, "XPHA": 0.001, "XGLY": 0.001,
        "XTSS": TSS_PER_COD * (INFLUENT_COD["XI"] + INFLUENT_COD["XS"]),
    }


def _tank(name, model, volume, inputs, conditions, do_setpoint=None, stripped=None):
    aeration = None
    if do_setpoint is not None:
        aeration = Aeration(species=oxygen_species(model), do_setpoint=do_setpoint, stripped=stripped)
    return CSTRUnit(
        name=name, model=model, volume=volume, input_port_names=list(inputs),
        conditions=dict(conditions), aeration=aeration,
    )


def _chain(plant, model, tanks, conditions, first_inputs, do_setpoint=None, stripped=None):
    """Tanks in series; the first takes ``first_inputs``. Returns the last name."""
    previous = None
    for i, (name, volume) in enumerate(tanks):
        inputs = first_inputs if i == 0 else ["in"]
        plant.add_unit(_tank(name, model, volume, inputs, conditions, do_setpoint, stripped))
        if previous is not None:
            plant.connect(previous, f"{name}.in")
        previous = name
    return previous


def holten_plant(
    model, values, q_waste=70.0, temperature_c=T_CELSIUS, *, influent=None, stripped=None, ph=None
):
    """The plant at waste flow ``q_waste`` (m3/d), its influent at the constants
    ``values`` (the influent's ammonium and phosphate depend on them), or
    ``influent`` in ``model``'s species when given; ``stripped`` is the aerated
    tanks' ``Aeration(stripped=)``; ``ph`` is every tank's pH, for a model that
    reads one (its default when None)."""
    influent = influent_composition(model, values) if influent is None else influent
    conditions = {**reactor_conditions(model), "T": 273.15 + temperature_c}
    if ph is not None:
        conditions["pH"] = ph
    particulates = [s for s in model.species if model.species_phases[s] == "particulate"]
    plant = Plant("Holten", time_unit="d")
    last = _chain(plant, model, ANAEROBIC, conditions, ["feed", "return"])
    plant.add_unit(_tank("stripper", model, STRIPPER, ["in"], conditions))
    plant.connect(last, "stripper.in")
    plant.add_unit(
        IdealClarifier(
            name="stripper_water", model=model, overflow_Q=Q_STRIPPER,
            capture_efficiency=1.0, particulate_species=particulates,
        )
    )
    plant.connect("stripper", "stripper_water")
    plant.add_unit(_tank("An4", model, ANAEROBIC_4, ["in"], conditions))
    plant.connect("stripper_water.underflow", "An4.in")
    plant.add_unit(_tank("selector", model, SELECTOR, ["in", "ras"], conditions))
    plant.connect("An4", "selector.in")
    last = _chain(plant, model, ANOXIC, conditions, ["in"])
    plant.connect("selector", "Ax1.in")
    plant.add_unit(
        SetpointSplitter(
            name="anoxic_out", model=model, output_port_flows={"return": Q_RETURN},
            remainder_port="onward",
        )
    )
    plant.connect(last, "anoxic_out")
    plant.connect("anoxic_out.return", "An1.return")
    last = _chain(plant, model, SIMULTANEOUS, conditions, ["in"], DO_SIMULTANEOUS, stripped)
    plant.connect("anoxic_out.onward", "Si1.in")
    aerobic_last = _chain(plant, model, AEROBIC, conditions, ["in"], DO_AEROBIC, stripped)
    plant.connect(last, "Ae1.in")
    q_settler = Q_IN - Q_STRIPPER + Q_RAS
    q_effluent = Q_IN - Q_STRIPPER - q_waste
    plant.add_unit(
        IdealClarifier(
            name="settler", model=model, underflow_Q=Q_RAS + q_waste,
            capture_efficiency=1.0 - q_effluent * EFFLUENT_TSS / (q_settler * MLSS),
            particulate_species=particulates,
        )
    )
    plant.connect(aerobic_last, "settler")
    plant.add_unit(
        SetpointSplitter(
            name="underflow", model=model, output_port_flows={"waste": q_waste},
            remainder_port="ras",
        )
    )
    plant.connect("settler.underflow", "underflow")
    plant.connect("underflow.ras", "selector.ras")
    plant.add_influent("feed", model.influent(influent, Q=Q_IN), to="An1.feed")
    return plant


def waste_parameters(plant, params, q_waste):
    q_settler = Q_IN - Q_STRIPPER + Q_RAS
    q_effluent = Q_IN - Q_STRIPPER - q_waste
    values = {
        "underflow.waste": q_waste,
        "settler.underflow_Q": Q_RAS + q_waste,
        "settler.capture_efficiency": 1.0 - q_effluent * EFFLUENT_TSS / (q_settler * MLSS),
    }
    for name, value in values.items():
        params = params.at[plant.parameter_index(name)].set(value)
    return params



def _tss_state(model, C):
    """asm2d_tud's suspended-solids state (g TSS/m3)."""
    return float(C[model.species.index("XTSS")])


def steady_at_held_mlss(plant, model, params, q_waste=70.0, y0=None, solids=_tss_state, settle=None):
    """The steady state whose waste flow holds the last aerobic tank's MLSS at
    ``MLSS``; ``solids(model, C)`` measures it (g TSS/m3); ``settle`` as
    for ``steady_holding``."""
    return steady_holding(
        plant,
        params,
        set_waste=lambda p, q: waste_parameters(plant, p, q),
        measured=lambda streams: solids(model, streams[("Ae4", "out")].C),
        target=MLSS,
        tolerance=MLSS_TOLERANCE,
        q_waste=q_waste,
        y0=y0,
        settle=settle,
    )


#: The mixed liquor ``settled_steady`` starts every tank from, nitrifying, with the
#: storage fractions well inside their maxima (g COD, N or P/m3; kmol/m3 for SHCO).
MIXED_LIQUOR = {
    "XI": 1800.0, "XS": 100.0, "XH": 1500.0, "XA": 120.0, "XPAO": 700.0, "XPP": 100.0, "XGLY": 200.0, "XPHA": 20.0,
    "SI": 24.0, "SNH": 5.0, "SNO": 5.0, "SPO": 5.0, "SHCO": 0.004, "XTSS": 4500.0,
}  # fmt: skip
SETTLE_DAYS = 3000.0


def settled_steady(model, values, case):
    """``asm2d_tud``'s steady state at the held solids, from ``MIXED_LIQUOR``.

    The plant is run forward ``SETTLE_DAYS`` at each waste flow before the
    steady-state solve. From the model's default start the solver's Newton steps
    can jump the pole of the glycogen limiter (XGLY/XPAO = 0.51), to a state no
    trajectory reaches (issue #1821).

    Parameters
    ----------
    model : CompiledModel
        ``asm2d_tud`` or a variant of it.
    values : dict
        Its constants (``holten_targets.RUNS``).
    case : str
        One of ``INFLUENT_CASES``.

    Returns
    -------
    plant_steady.Steady
    """
    values = case_constants(values, case)
    plant = holten_plant(model, values, influent=influent_composition(model, values, case))
    start = plant.initial_state(
        overrides=dict.fromkeys(plant.activated_sludge_reactors(), model.concentrations(MIXED_LIQUOR, base="zero"))
    )
    forward = ImplicitEuler(plant)
    return steady_at_held_mlss(
        plant, model, with_values(plant, model, values, T_CELSIUS), 95.0, start,
        settle=lambda params, state: forward(params, state, SETTLE_DAYS),
    )  # fmt: skip


ZONE_ENDS = {"anaerobic": "An4", "anoxic": "Ax4", "simultaneous": "Si2", "aerobic": "Ae4"}
_SOLUBLES = {"NH4": "SNH", "NO3": "SNO", "PO4": "SPO"}


def profile(model, streams):
    """``{(zone, variable): value}`` at the zone ends of ``asm2d_tud`` (g/m3)."""
    return {
        (zone, variable): float(streams[(tank, "out")].C[model.species.index(species)])
        for zone, tank in ZONE_ENDS.items()
        for variable, species in _SOLUBLES.items()
    }
