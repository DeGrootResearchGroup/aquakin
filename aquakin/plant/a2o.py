"""A²O biological-nutrient-removal plant builder (ASM2d).

The **A²O** (Anaerobic–Anoxic–Oxic) process is the canonical biological
nutrient-removal flowsheet: an anaerobic selector at the front (where
phosphorus-accumulating organisms release phosphate and store fermentation
products), an anoxic zone (denitrification), and an aerated zone (nitrification
and luxury phosphate uptake), followed by a secondary clarifier. Two recycles
close the loop:

- **Internal (mixed-liquor / nitrate) recycle** ``Q_a`` from the end of the
  aerobic zone back to the start of the anoxic zone — returns nitrate to be
  denitrified.
- **Return activated sludge** ``Q_r`` from the clarifier underflow back to the
  anaerobic zone, with the remainder wasted as ``Q_w``.

The secondary clarifier is the ten-layer Takács settler by default;
``use_takacs=False`` swaps in the fast stateless ``IdealClarifier``.

It runs the shipped ``asm2d`` model by default, which already carries the biological
phosphorus model (PAO / poly-P / PHA) and ASM2d's own simple metal-phosphate
precipitation (``XMeOH`` / ``XMeP``), so the plant simultaneously removes carbon,
nitrogen and phosphorus. It is the home for the chemical-phosphorus (metal-salt
dosing) demonstration that the BSM plants — built on the phosphorus-free ASM1 —
cannot host.

Unlike BSM1/BSM2 this is **not** a standardised benchmark; the default sizing is
a defensible municipal A²O design, not a published reference set, so use it as a
worked nutrient-removal flowsheet rather than a validation target.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from aquakin.core.mineral_seeds import seeded_solids
from aquakin.core.temperature import T_REF_20C
from aquakin.plant._builder_support import (
    add_secondary_clarifier,
    reactor_conditions,
    recycle_pump_flows,
    register_recycle_streams,
)
from aquakin.plant._constants import (
    lumped_tss_settler_factors,
    lumped_tss_state,
    solids_species,
    with_lumped_tss,
)
from aquakin.plant.cstr import Aeration, CSTRUnit
from aquakin.plant.dosing import DosingUnit, Reagent
from aquakin.plant.mixer import MixerUnit, SetpointSplitter
from aquakin.plant.plant import Plant
from aquakin.plant.units import stream_model
from aquakin.utils.units import units_match

if TYPE_CHECKING:  # pragma: no cover
    import jax.numpy as jnp

    from aquakin.core.model import CompiledModel
    from aquakin.plant.influent import InfluentSeries


# Default A²O design (a defensible municipal layout, not a published benchmark).
A2O_Q_AVG = 18446.0  # m³/d, dry-weather average (BSM scale, for a familiar size)
A2O_ANAEROBIC_VOLUMES = (750.0, 750.0)  # m³ — anaerobic selector
A2O_ANOXIC_VOLUMES = (750.0, 750.0)  # m³
A2O_AEROBIC_VOLUMES = (1333.0, 1333.0, 1333.0)  # m³
A2O_AEROBIC_KLA = (360.0, 360.0, 240.0)  # d⁻¹ (open-loop; high enough that
#   nitrifiers and PAOs coexist)
A2O_DO_SATURATION = 8.0  # g O₂ / m³
A2O_INTERNAL_RECYCLE_RATIO = 1.0  # Q_a / Q_in (aerobic → anoxic)
A2O_RAS_RATIO = 0.75  # Q_r / Q_in (underflow → anaerobic)
A2O_WASTAGE_FLOW = 250.0  # m³/d (an SRT of about 11 d, which the clarifier can hold)
A2O_CLARIFIER_AREA = 1500.0  # m²
A2O_CLARIFIER_HEIGHT = 4.0  # m

# A typical municipal ASM2d raw-influent composition, in the units the ``asm2d``
# model declares: g/m³ of COD, N or P, except the alkalinity SALK in kmol
# HCO₃⁻/m³ (0.007 kmol/m³ = 7 mol/m³, a moderately buffered municipal sewage).
# The fermentation product SA (volatile fatty acids) is what drives biological P
# removal in the anaerobic selector, so it is non-trivial. The suspended solids
# XTSS are not listed: ``a2o_influent`` sets them from these particulates with
# the model's own TSS factors.
A2O_INFLUENT = {
    "SO2": 0.0,
    "SF": 40.0,  # fermentable COD
    "SA": 50.0,  # volatile fatty acids (the bio-P electron / carbon donor)
    "SNH4": 25.0,  # ammonia N
    "SNO3": 0.0,
    "SPO4": 8.0,  # soluble inorganic P
    "SI": 30.0,  # soluble inert COD
    "SALK": 0.007,  # alkalinity (kmol/m³)
    "SN2": 0.0,
    "XI": 30.0,  # particulate inert COD
    "XS": 180.0,  # slowly biodegradable COD
    "XH": 40.0,  # heterotroph seed
}


@dataclass(frozen=True)
class FerricDose:
    """Ferric (or alum) metal-salt dose for simultaneous chemical-P removal.

    The metal is dosed into the aerobic zone, the chemical-P polish that runs
    alongside biological P removal. Dosing more metal drives the effluent
    phosphate lower (until metal is in excess). What is dosed is the metal the
    plant's model precipitates phosphate with (:func:`ferric_reagent`):

    - ``asm2d``: metal hydroxide ``XMeOH``, which its precipitation reaction
      (``kPRE·[SPO4]·[XMeOH]``) turns into metal phosphate ``XMeP``;
    - ``asm2d_chemp``: the same moles of iron, dissolved (``S_Fe3``), with a
      millionth of it (:data:`FERRIC_TRACE`) as each iron mineral, since they
      grow only onto solid already there.

    The same iron is not the same reagent: dissolved iron is acidic, as a ferric
    salt is, and metal hydroxide is not. Per mole of iron, ``asm2d_chemp`` loses
    3 equivalents of alkalinity forming Fe(OH)₃ and 1.5 forming FePO₄, where
    ``asm2d`` loses none and gains 1.5. So the ``asm2d_chemp`` plant has 3
    equivalents per mole less, at ``flow=5`` about 14 keq/d (0.76 mol/m³ of
    :data:`A2O_Q_AVG`, of the 7 mol/m³ in :data:`A2O_INFLUENT`), which can slow
    its nitrification.

    Parameters
    ----------
    flow : float
        Reagent dose flow (m³/d).
    xmeoh_conc : float
        Metal-hydroxide concentration of the neat reagent (g/m³ as ``XMeOH``,
        i.e. as Fe(OH)₃);
        the metal mass dosed is ``flow · xmeoh_conc``. Default a concentrated
        stock so a small flow delivers the dose.
    """

    flow: float
    xmeoh_conc: float = 1.0e5


#: Formula mass of Fe(OH)₃ (g/mol), from the IUPAC standard atomic weights
#: (Fe 55.845, O 15.999, H 1.008): the iron in a dose stated as metal hydroxide.
FE_OH3_MOLAR_MASS = 106.87

#: Each iron mineral in a dose of dissolved iron, per mole of that iron: enough
#: for the metal to precipitate in a tank with no solid left, and a millionth
#: of what the dose itself forms.
FERRIC_TRACE = 1.0e-6


def ferric_reagent(model: CompiledModel, ferric: FerricDose) -> Reagent:
    """The neat reagent of a :class:`FerricDose` in ``model``'s species.

    Parameters
    ----------
    model : CompiledModel
        The activated-sludge model of the dosed stream.
    ferric : FerricDose
        The dose, whose strength is stated as metal hydroxide.

    Returns
    -------
    Reagent
        Metal hydroxide ``XMeOH`` where the model has it; otherwise the same
        moles of dissolved iron ``S_Fe3`` with :data:`FERRIC_TRACE` of it as
        each mineral that iron precipitates to. The dose carries the TSS of its
        solids in the model's TSS state, where it has one.

    Raises
    ------
    ValueError
        If the model has neither ``XMeOH`` nor ``S_Fe3`` in mol/m3.
    """
    if "XMeOH" in model.species_index:
        dose = {"XMeOH": ferric.xmeoh_conc}
        return Reagent.from_species(model, with_lumped_tss(model, dose), label="ferric")
    if not units_match(model.species_units.get("S_Fe3", ""), "mol/m3"):
        raise ValueError(
            f"FerricDose doses metal hydroxide (XMeOH) or dissolved iron (S_Fe3 in mol/m3), "
            f"and model '{model.name}' has neither. Build the plant without it, and dose the "
            f"model's own metal with a DosingUnit and Reagent.from_species(...)."
        )
    iron = ferric.xmeoh_conc / FE_OH3_MOLAR_MASS
    trace = dict.fromkeys(seeded_solids(model, consuming="S_Fe3"), FERRIC_TRACE * iron)
    dose = {"S_Fe3": iron, **trace}
    if lumped_tss_state(model) is not None:
        dose = with_lumped_tss(model, dose)
    return Reagent.from_species(model, dose, label="ferric")


def a2o_influent(
    model: CompiledModel,
    *,
    Q: float = A2O_Q_AVG,
    T: float = T_REF_20C,
    overrides: dict[str, float] | None = None,
) -> InfluentSeries:
    """A constant municipal ASM2d influent for the A²O plant.

    Parameters
    ----------
    model : CompiledModel
        The ASM2d model (must match the one passed to :func:`build_a2o`).
    Q : float
        Influent flow (m³/d). Default the dry-weather average ``A2O_Q_AVG``.
    T : float
        Influent temperature (K). Default 20 °C.
    overrides : dict, optional
        Per-species concentration overrides on the default
        :data:`A2O_INFLUENT` composition (e.g. a higher P load).

    Returns
    -------
    InfluentSeries
        A constant-in-time, zero-based influent (unlisted species are 0,
        a mineral's solid included). Its
        suspended solids ``XTSS`` are the TSS of its particulates through the
        model's ``iTSS`` factors, unless ``overrides`` gives them.
    """
    comp = dict(A2O_INFLUENT)
    if overrides:
        comp.update(overrides)
    return model.influent(with_lumped_tss(model, comp), Q=Q, T=T)


#: A healthy bio-P mixed-liquor seed (g/m³, SALK in kmol/m³): an established EBPR
#: sludge with a large PAO population carrying stored poly-P. Seeding from a
#: healthy sludge (as a real plant is) avoids the slow, seed-sensitive cold-start
#: establishment of the PAO population. The particulates are the default plant's
#: steady-state mixed liquor in the last aerated tank, to two significant figures
#: (a 200-day solve of ``build_a2o`` on :func:`a2o_influent`), and the solubles a
#: generic aerated liquor. A dynamic
#: solve relaxes any healthy seed to the same operating point; the algebraic
#: ``Plant.steady_state`` needs the seed near it, since from a seed far off its
#: Newton steps can reach the other steady state, where the nitrifiers have
#: washed out. The suspended solids XTSS are not listed: ``a2o_warm_start`` sets
#: them from the particulates with the model's own TSS factors.
A2O_WARM_REACTOR_COMPOSITION = {
    "SO2": 2.0,
    "SF": 2.0,
    "SA": 2.0,
    "SNH4": 8.0,
    "SNO3": 2.0,
    "SPO4": 4.0,
    "SI": 30.0,
    "SALK": 0.007,
    "SN2": 5.0,
    "XI": 1700.0,
    "XS": 50.0,
    "XH": 1600.0,
    "XPAO": 580.0,
    "XPP": 180.0,
    "XPHA": 1.1,
    "XAUT": 79.0,
}


def a2o_warm_start(plant: Plant) -> jnp.ndarray:
    """A warm-start state vector for an :func:`build_a2o` plant.

    Seeds every activated-sludge reactor (the anaerobic/anoxic/aerobic CSTRs)
    with a healthy EBPR mixed liquor (:data:`A2O_WARM_REACTOR_COMPOSITION`) and
    every other unit at its default, so a ``plant.solve(y0=a2o_warm_start(plant))``
    starts from an established bio-P population rather than cold. The mixed
    liquor keeps the model's own trace of each mineral that grows only onto
    itself (``asm2d_chemp``'s iron solids), without which iron dosed to the
    plant could not precipitate.

    Parameters
    ----------
    plant : Plant
        A plant built by :func:`build_a2o`.

    Returns
    -------
    jnp.ndarray
        Flat initial-state vector for ``plant.solve(y0=...)``.
    """
    reactors = plant.activated_sludge_reactors()
    if not reactors:  # pragma: no cover - a build_a2o plant always has reactors
        raise ValueError("no activated-sludge reactor found in the plant")
    model = stream_model(plant.units[reactors[0]], reactors[0], "seed a warm start")
    defaults = model.default_concentrations()
    seeds = {s: float(defaults[model.species_index[s]]) for s in seeded_solids(model)}
    # The TSS state is the mixed liquor's own: the seeds are 7e-8 of it.
    composition = with_lumped_tss(model, A2O_WARM_REACTOR_COMPOSITION)
    ml = model.concentrations({**composition, **seeds}, base="zero")
    return plant.initial_state(overrides=dict.fromkeys(reactors, ml))


def _add_a2o_clarifier(
    plant: Plant, model: CompiledModel, Q_underflow: float, use_takacs: bool
) -> None:
    """Add the A²O secondary clarifier, named ``clarifier``, to ``plant``.

    Every particulate species of ``model`` (its ``phase``) settles: ASM2d's biomass, storage
    pools, inerts, TSS state and metal precipitates, or the particulates of
    whichever activated-sludge model is passed. The Takács settler reads the
    solids as TSS (each particulate through the model's ``iTSS`` factor, the TSS
    state itself at 0, so no solid is counted twice), which only a model with a
    TSS state carries; the ideal clarifier needs none.
    """
    particulates = list(solids_species(model)[0])
    add_secondary_clarifier(
        plant,
        model=model,
        underflow_Q=Q_underflow,
        use_takacs=use_takacs,
        takacs_kwargs=dict(
            area=A2O_CLARIFIER_AREA,
            height=A2O_CLARIFIER_HEIGHT,
            init_underflow_Q=Q_underflow,
            particulate_species=particulates,
            tss_factors=lumped_tss_settler_factors(model) if use_takacs else None,
            tss_factors_per_model_unit=True,
        ),
        ideal_kwargs=dict(particulate_species=particulates),
    )


def _add_a2o_zones(plant: Plant, model: CompiledModel, conditions) -> None:
    """Add the anaerobic selector, the anoxic mixer, the anoxic zone and the
    aerated aerobic zone, in flow order."""
    # ----- Anaerobic selector (no aeration) -----
    for i, vol in enumerate(A2O_ANAEROBIC_VOLUMES):
        plant.add_unit(
            CSTRUnit(
                name=f"anaer{i + 1}",
                model=model,
                volume=vol,
                input_port_names=["inlet"],
                conditions=conditions,
                aeration=None,
            )
        )

    # ----- Anoxic mixer: anaerobic outlet + internal (nitrate) recycle -----
    plant.add_unit(
        MixerUnit(
            name="anoxic_mix",
            input_port_names=["upstream", "internal_recycle"],
            model=model,
        )
    )

    # ----- Anoxic zone (denitrification, no aeration) -----
    for i, vol in enumerate(A2O_ANOXIC_VOLUMES):
        plant.add_unit(
            CSTRUnit(
                name=f"anox{i + 1}",
                model=model,
                volume=vol,
                input_port_names=["inlet"],
                conditions=conditions,
                aeration=None,
            )
        )

    # ----- Aerobic zone (nitrification + luxury P uptake) -----
    for i, vol in enumerate(A2O_AEROBIC_VOLUMES):
        plant.add_unit(
            CSTRUnit(
                name=f"aer{i + 1}",
                model=model,
                volume=vol,
                input_port_names=["inlet"],
                conditions=conditions,
                aeration=Aeration(kla=A2O_AEROBIC_KLA[i], do_sat=A2O_DO_SATURATION, species="SO2"),
            )
        )


def _wire_a2o(
    plant: Plant, model: CompiledModel, Qr: float, Q_design: float, ferric: FerricDose | None
) -> None:
    """Add the underflow splitter (RAS ``Qr`` + wastage) and the optional ferric
    dose, connect the A²O flowsheet and set its endpoints and named streams."""
    n_aer = len(A2O_AEROBIC_VOLUMES)
    # ----- Underflow splitter: RAS Qr + wastage Qw -----
    plant.add_unit(
        SetpointSplitter(
            name="underflow_split",
            model=model,
            output_port_flows={"ras": Qr},
            remainder_port="waste",
        )
    )

    # ----- Feed-forward edges -----
    plant.connect("front_mix", "anaer1")
    for i in range(1, len(A2O_ANAEROBIC_VOLUMES)):
        plant.connect(f"anaer{i}", f"anaer{i + 1}")
    plant.connect(f"anaer{len(A2O_ANAEROBIC_VOLUMES)}", "anoxic_mix.upstream")
    plant.connect("anoxic_mix", "anox1")
    for i in range(1, len(A2O_ANOXIC_VOLUMES)):
        plant.connect(f"anox{i}", f"anox{i + 1}")
    last_anox = f"anox{len(A2O_ANOXIC_VOLUMES)}"
    if ferric is not None:
        # Insert a metal-salt dosing unit on the line into the aerobic zone, so
        # the dosed metal precipitates phosphate (chemical-P) in the
        # aerated reactors alongside the biological uptake.
        plant.add_unit(DosingUnit("ferric_dose", ferric_reagent(model, ferric), flow=ferric.flow))
        plant.connect(last_anox, "ferric_dose.in")
        plant.connect("ferric_dose.out", "aer1")
    else:
        plant.connect(last_anox, "aer1")
    for i in range(1, n_aer):
        plant.connect(f"aer{i}", f"aer{i + 1}")
    plant.connect(f"aer{n_aer}", "aer_split")
    plant.connect("aer_split.to_clarifier", "clarifier")
    plant.connect("clarifier.underflow", "underflow_split")

    # ----- Recycles (auto-seeded zero-flow back-edges) -----
    plant.connect("aer_split.internal_recycle", "anoxic_mix.internal_recycle")
    plant.connect("underflow_split.ras", "front_mix.ras")

    # Canonical entry / exit endpoints.
    plant.influent_endpoint = "front_mix.fresh"
    plant.effluent_endpoint = "clarifier.overflow"
    plant.design_flow = Q_design

    # Semantic stream shortcuts.
    register_recycle_streams(
        plant,
        internal_recycle="aer_split.internal_recycle",
        ras="underflow_split.ras",
        wastage="underflow_split.waste",
    )


def build_a2o(
    model: CompiledModel | None = None,
    *,
    Q_avg: float = A2O_Q_AVG,
    wastage_flow: float = A2O_WASTAGE_FLOW,
    internal_recycle_ratio: float = A2O_INTERNAL_RECYCLE_RATIO,
    ras_ratio: float = A2O_RAS_RATIO,
    ferric: FerricDose | None = None,
    conditions: dict[str, float] | None = None,
    use_takacs: bool = True,
) -> Plant:
    """Assemble an A²O biological-nutrient-removal plant (ASM2d by default).

    Flowsheet (7 reactors): an anaerobic selector (2 tanks) → anoxic zone
    (2 tanks) → aerobic zone (3 tanks) → secondary clarifier, with the
    mixed-liquor internal recycle (aerobic → anoxic) and RAS (underflow →
    anaerobic) closing the loop. The two anaerobic and two anoxic tanks
    (``anaer1``, ``anaer2``, ``anox1``, ``anox2``) are 750 m³ each, the three
    aerobic tanks (``aer1`` to ``aer3``) 1333 m³ each, and the clarifier is
    1500 m² by 4 m deep, whatever ``Q_avg`` is. To change one, assign it on the
    plant built: ``plant.units["aer1"].volume = 2000.0``.

    Parameters
    ----------
    model : CompiledModel, optional
        The activated-sludge model. Defaults to ``aquakin.load_model("asm2d")``.
        Another model works if it names its particulates with an ``X`` prefix
        (they settle in the clarifier) and its oxygen ``SO2``; the ferric
        dose needs a metal :func:`ferric_reagent` knows, and the Takács settler a TSS state (``XTSS``
        or ``XSS``), so a model without one is built with
        ``use_takacs=False``.
    Q_avg : float
        Design inlet flow used to size the recycle pumps (m³/d).
    wastage_flow : float
        Sludge-wastage pump flow ``Q_w`` (m³/d). The clarifier underflow is
        ``Q_r + Q_w`` and the wastage is the free remainder after the RAS split.
    internal_recycle_ratio, ras_ratio : float
        ``Q_a / Q_avg`` (aerobic → anoxic nitrate recycle) and ``Q_r / Q_avg``
        (underflow → anaerobic return sludge).
    conditions : dict, optional
        Per-tank condition overrides (e.g. ``{"T": 288.15}`` for winter).
        Defaults to the model's declared defaults.
    use_takacs : bool
        If True (default), use the ten-layer Takács secondary clarifier, with
        its own per-layer solids state, settling between layers with the
        Godunov interface flux (:class:`~aquakin.plant.takacs.TakacsClarifier`'s
        defaults), at a settling velocity set by the solids' TSS through the
        model's ``iTSS`` factors. If False, use the fast stateless ``IdealClarifier``, which
        captures a fixed fraction of the particulates and has no state of its
        own.

    Returns
    -------
    Plant
        Fully wired A²O plant. Add the influent with
        ``plant.add_influent("feed", a2o_influent(model))`` and read the
        effluent off ``plant.effluent_endpoint``.

    Notes
    -----
    Not a standardised benchmark — the sizing is a representative municipal A²O
    design. Use :func:`a2o_influent` for a matching constant influent.
    """
    if model is None:
        import aquakin

        model = aquakin.load_model("asm2d")

    if conditions is None:
        conditions = reactor_conditions(model)

    plant = Plant("A2O", time_unit="d")

    # Controlled recycle-pump flows (constant volumetric setpoints off the design
    # flow, like the BSM plants -- see recycle_pump_flows / the SetpointSplitter
    # docstring).
    Qa, Qr, Qw, Q_underflow = recycle_pump_flows(
        internal_ratio=internal_recycle_ratio,
        ras_ratio=ras_ratio,
        Q_design=Q_avg,
        wastage=wastage_flow,
    )

    # ----- Front mixer: fresh influent + RAS -> anaerobic selector -----
    plant.add_unit(
        MixerUnit(
            name="front_mix",
            input_port_names=["fresh", "ras"],
            model=model,
        )
    )

    _add_a2o_zones(plant, model, conditions)

    # ----- Aerobic outlet splitter: internal recycle Qa + clarifier feed -----
    plant.add_unit(
        SetpointSplitter(
            name="aer_split",
            model=model,
            output_port_flows={"internal_recycle": Qa},
            remainder_port="to_clarifier",
        )
    )

    # ----- Secondary clarifier (Takács 1-D settler, or the fast IdealClarifier) -----
    _add_a2o_clarifier(plant, model, Q_underflow, use_takacs)

    _wire_a2o(plant, model, Qr, Q_avg, ferric)
    return plant
