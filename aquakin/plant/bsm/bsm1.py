"""BSM1 plant builder.

The IWA BSM1 plant: 5 CSTRs (2 anoxic + 3 aerobic) followed by a Takács
secondary clarifier, with two recycle streams:

- **Internal recycle** ``Q_a`` from tank 5 to tank 1 (mixed liquor return).
- **External recycle** ``Q_r`` from the clarifier underflow to tank 1
  (return activated sludge), with the rest being wastage ``Q_w``.

Reference design parameters (Copp 2002 / Alex 2008 Table 1.1):

- Tank volumes: V₁ = V₂ = 1000 m³ (anoxic); V₃ = V₄ = V₅ = 1333 m³ (aerobic).
- Aerated tanks: kLa₃ = kLa₄ = 240 d⁻¹; kLa₅ = 84 d⁻¹.
- Oxygen saturation: S_O,sat = 8 g/m³.
- Recycle ratios at average dry weather: Q_a / Q_in = 3; Q_r / Q_in = 1;
  Q_w = 385 m³/d.
- Clarifier: A = 1500 m², H = 4 m, 10 layers, feed at layer 5.

The secondary clarifier is the benchmark's ten-layer Takács settler by default;
``use_takacs=False`` swaps in the fast stateless ``IdealClarifier``.

**One deliberate departure from the benchmark:** the ten-layer
secondary clarifier settles solids between its layers with the Godunov flux of the
settling conservation law rather than the benchmark settler's Takács minimum-flux
rule (see :class:`~aquakin.plant.takacs.TakacsClarifier` ``interface_flux``). The
two agree wherever no layer is denser than the one below it; on BSM2 they give the
same steady state and differ under the dynamic influent by under 0.1% in the
effluent's mean concentrations, while the default makes dynamic solves several times
cheaper. ``settler_interface_flux="takacs"`` reproduces the benchmark settler
exactly.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import TYPE_CHECKING

from aquakin.plant._builder_support import (
    add_secondary_clarifier,
    reactor_conditions,
    recycle_pump_flows,
    register_recycle_streams,
)
from aquakin.plant._constants import (
    ASM1_TSS_FACTOR,
    lumped_tss_state,
    settler_tss_factors,
    solids_species,
)
from aquakin.plant.bsm.bsm1_instruments import (
    BSM1_NITRATE_SENSOR,
    NITRATE_MEASUREMENT_SIGNAL,
    actuated_aeration,
    add_do_loop,
    benchmark_sensor,
    check_sensor_options,
)
from aquakin.plant.bsm.bsm2 import BSM2_ASM1_PARAMETERS
from aquakin.plant.control import PIController
from aquakin.plant.cstr import Aeration, CSTRUnit
from aquakin.plant.mixer import MixerUnit, SetpointSplitter
from aquakin.plant.plant import Plant
from aquakin.plant.units import unit_model
from aquakin.utils.composition import nitrogen_forms

if TYPE_CHECKING:  # pragma: no cover
    import jax.numpy as jnp

    from aquakin.core.model import CompiledModel


# Reference design values (Copp 2002 Table 1.1 / Alex 2008 Table 1.7).
BSM1_TANK_VOLUMES = (1000.0, 1000.0, 1333.0, 1333.0, 1333.0)  # m³
BSM1_TANK_AEROBIC = (False, False, True, True, True)
BSM1_KLA = (0.0, 0.0, 240.0, 240.0, 84.0)  # d⁻¹ (open-loop reference)
BSM1_DO_SATURATION = 8.0  # g O2 / m³
BSM1_Q_AVG = 18446.0  # m³/d, dry-weather average
BSM1_INTERNAL_RECYCLE_RATIO = 3.0  # Q_a / Q_in
BSM1_EXTERNAL_RECYCLE_RATIO = 1.0  # Q_r / Q_in
BSM1_WASTAGE_FLOW = 385.0  # m³/d
BSM1_CLARIFIER_AREA = 1500.0  # m²
BSM1_CLARIFIER_HEIGHT = 4.0  # m

# The default closed loop (BSM1 report, Alex et al. 2008, section 5 and
# Appendix 3; the offsets, the anti-windup and the kLa limit as the benchmark's
# reference implementation sets them in reginit.m and sensorinit.m, where the
# report omits them or prints the nitrate tracking time as 1.015 d).
# DO in tank 5 on kLa5:
BSM1_DO_SETPOINT = 2.0  # g O2/m³ (SO5ref)
BSM1_DO_KP = 25.0  # d⁻¹ per g O2/m³ (KSO5)
BSM1_DO_TI = 0.002  # d (TiSO5)
BSM1_DO_TT = 0.001  # d, anti-windup tracking time (TtSO5)
BSM1_DO_KLA_OFFSET = 144.0  # d⁻¹ (KLa5offset)
BSM1_DO_KLA_MAX = 360.0  # d⁻¹ (KLa5_max)
# Nitrate in tank 2 on the internal recycle Qa:
BSM1_NITRATE_SETPOINT = 1.0  # g N/m³ (SNO2ref)
BSM1_NITRATE_KP = 10000.0  # m³/d per g N/m³ (KQintr)
BSM1_NITRATE_TI = 0.025  # d (TiQintr)
BSM1_NITRATE_TT = 0.015  # d, anti-windup tracking time (TtQintr)
BSM1_INTERNAL_RECYCLE_OFFSET = 18500.0  # m³/d (Qintroffset)
BSM1_INTERNAL_RECYCLE_MAX_RATIO = 5.0  # Qa_max / Q_avg (Qintr_max = 92230 m³/d)
#: The control signal the internal-recycle pump follows in the closed loop.
BSM1_INTERNAL_RECYCLE_SIGNAL = "bsm1_Qa"


def _settler_tss_factors(model, settling, tss, derived: bool) -> dict[str, float]:
    """The Takács settler's TSS weight for each settling particulate.

    When the TSS species were ``derived`` rather than given, each settling
    species weighs its :func:`~aquakin.plant._constants.tss_weights`, the
    clarifiers' one TSS definition. Otherwise each given TSS species weighs the
    ASM1 COD-to-TSS factor 0.75. Any other settling species (XND, the N carried
    on XS) weighs 0.

    Raises
    ------
    ValueError
        If the TSS species were derived and the model has no suspended solids:
        no TSS state, and no particulate carrying COD.
    """
    if derived:
        factors, _ = settler_tss_factors(model)
        return {sp: factors.get(sp, 0.0) for sp in settling}
    return {sp: (ASM1_TSS_FACTOR if sp in tss else 0.0) for sp in settling}


def _bsm1_solids(model, settling_species, tss_species) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The clarifier's settling and TSS species: those given, else the ASM1 sets
    for ASM1 and otherwise derived from ``model``. Raises ``ValueError`` if a TSS
    species does not settle."""
    derived_settling, derived_tss = solids_species(model)
    settling = tuple(settling_species) if settling_species is not None else derived_settling
    tss = tuple(tss_species) if tss_species is not None else derived_tss
    not_settling = set(tss) - set(settling)
    if not_settling:
        raise ValueError(
            f"build_bsm1 tss_species {sorted(not_settling)} are not settling species; "
            "every TSS species must also be in settling_species."
        )
    return settling, tss


def _add_bsm1_tanks(plant: Plant, model, conditions, aeration) -> None:
    """Add the five CSTRs ``tank1`` .. ``tank5``, aerated at the reference
    open-loop kLa unless ``aeration`` overrides a tank."""
    for i in range(5):
        name = f"tank{i + 1}"
        if aeration is not None and name in aeration:
            tank_aeration = aeration[name]
        elif BSM1_KLA[i] > 0:
            tank_aeration = Aeration(kla=BSM1_KLA[i], do_sat=BSM1_DO_SATURATION)
        else:
            tank_aeration = None
        plant.add_unit(
            CSTRUnit(
                name=name,
                model=model,
                volume=BSM1_TANK_VOLUMES[i],
                input_port_names=["inlet"],
                conditions=conditions,
                aeration=tank_aeration,
            )
        )


def bsm1_do_aeration(**overrides) -> Aeration:
    """Tank 5's aeration under BSM1's default dissolved-oxygen loop.

    A PI controller holds the oxygen at 2 g/m³ by setting kLa₅, with the
    published tuning (``Kp`` 25, ``Ti`` 0.002 d, ``Tt`` 0.001 d, anti-windup),
    an offset of 144 d⁻¹ and kLa₅ in [0, 360] d⁻¹.

    Parameters
    ----------
    **overrides
        :class:`~aquakin.plant.cstr.Aeration` arguments to change, such as the
        oxygen ``species`` and the ``stripped`` gases of a model other than
        ASM1 (``bsm1_do_aeration(species="SO2", stripped={"SN2O": 1.0})``).

    Returns
    -------
    Aeration
        The closed-loop aeration, for ``aeration={"tank5": ...}``.

    Examples
    --------
    >>> bsm1_do_aeration().kla_max
    360.0
    """
    settings = dict(
        do_setpoint=BSM1_DO_SETPOINT,
        do_sat=BSM1_DO_SATURATION,
        Kp=BSM1_DO_KP,
        Ti=BSM1_DO_TI,
        Tt=BSM1_DO_TT,
        kla_offset=BSM1_DO_KLA_OFFSET,
        kla_max=BSM1_DO_KLA_MAX,
    )
    return Aeration(**{**settings, **overrides})


def _add_internal_recycle(plant: Plant, model, Qa: float, layout: _BSM1Layout) -> None:
    """Add the splitter at tank 5's outlet: the internal-recycle pump and the
    remainder to the clarifier (the feed plus the RAS).

    With ``layout.nitrate_species`` the pump follows BSM1's nitrate loop, a PI
    controller holding that species in tank 2 at its setpoint, read directly or,
    with the benchmark's sensors, through the class B0 sensor
    ``"nitrate_sensor"``; otherwise it pumps the fixed flow ``Qa``.
    """
    fixed: dict[str, float | str] = {"internal_recycle": Qa}
    signals: dict[str, str] = {}
    nitrate_species = layout.nitrate_species
    if nitrate_species is not None:
        fixed, signals = {}, {"internal_recycle": BSM1_INTERNAL_RECYCLE_SIGNAL}
        sensed = layout.sensors == "benchmark"
        if sensed:
            noise = (layout.noise or {}).get("nitrate")
            plant.add_unit(
                benchmark_sensor(
                    "nitrate_sensor",
                    model,
                    nitrate_species,
                    BSM1_NITRATE_SENSOR,
                    NITRATE_MEASUREMENT_SIGNAL,
                    noise,
                )
            )
            plant.connect("tank2", "nitrate_sensor.measured")
        plant.add_unit(
            PIController(
                name="nitrate_control",
                model=None if sensed else model,
                measured_species=None if sensed else nitrate_species,
                measured_signal=NITRATE_MEASUREMENT_SIGNAL if sensed else None,
                setpoint=BSM1_NITRATE_SETPOINT,
                Kp=BSM1_NITRATE_KP,
                Ti=BSM1_NITRATE_TI,
                Tt=BSM1_NITRATE_TT,
                offset=BSM1_INTERNAL_RECYCLE_OFFSET,
                out_min=0.0,
                out_max=BSM1_INTERNAL_RECYCLE_MAX_RATIO * layout.Q_avg,
                signal_name=BSM1_INTERNAL_RECYCLE_SIGNAL,
            )
        )
        if not sensed:
            plant.connect("tank2", "nitrate_control.measured")
    plant.add_unit(
        SetpointSplitter(
            name="tank5_split",
            model=model,
            output_port_flows=fixed,
            remainder_port="to_clarifier",
            flow_signals=signals,
        )
    )


def _wire_bsm1(plant: Plant, model, Qr: float) -> None:
    """Add the underflow splitter (RAS ``Qr`` + wastage), connect the BSM1
    flowsheet and set its endpoints and named streams."""
    # ----- Underflow splitter (RAS + wastage) -----
    # The clarifier underflow (Qr + Qw) splits into the fixed RAS pump flow Qr
    # back to tank 1 and the remainder (wastage Qw), which leaves the plant.
    plant.add_unit(
        SetpointSplitter(
            name="underflow_split",
            model=model,
            output_port_flows={"ras": Qr},
            remainder_port="waste",
        )
    )

    # ----- Wire feed-forward edges -----
    # Influent and recycles will be added by caller via add_influent;
    # the wiring below assumes:
    #   inlet_mix:fresh  <- influent named "feed" (added by caller)
    #   tank1:inlet      <- inlet_mix:out
    #   tank2:inlet      <- tank1:out
    #   ...
    #   tank5_split:in   <- tank5:out
    #   clarifier:inlet  <- tank5_split:to_clarifier
    #   underflow_split:in <- clarifier:underflow
    # Recycles seeded with zero-flow streams:
    #   inlet_mix:internal_recycle <- tank5_split:internal_recycle
    #   inlet_mix:ras              <- underflow_split:ras
    # Note: clarifier.overflow is the effluent (not routed onward).

    # Reactor cascade: bare endpoints use each unit's sole in/out port.
    plant.connect("inlet_mix", "tank1")
    plant.connect("tank1", "tank2")
    plant.connect("tank2", "tank3")
    plant.connect("tank3", "tank4")
    plant.connect("tank4", "tank5")
    plant.connect("tank5", "tank5_split")
    plant.connect("tank5_split.to_clarifier", "clarifier")
    plant.connect("clarifier.underflow", "underflow_split")
    # Recycles (source evaluated after destination): auto-seeded with a
    # zero-flow stream, so no initial_value is needed.
    plant.connect("tank5_split.internal_recycle", "inlet_mix.internal_recycle")
    plant.connect("underflow_split.ras", "inlet_mix.ras")

    # Canonical entry / exit endpoints, so callers wire the influent with
    # ``plant.add_influent("feed", series)`` and read the effluent off
    # ``plant.effluent_endpoint`` instead of hard-coding a port.
    plant.influent_endpoint = "inlet_mix.fresh"
    plant.effluent_endpoint = "clarifier.overflow"

    # Semantic stream shortcuts (plant.stream(sol, "effluent"), plant.list_streams())
    # so the engineer reads by role rather than the internal "unit.port".
    register_recycle_streams(
        plant,
        internal_recycle="tank5_split.internal_recycle",
        ras="underflow_split.ras",
        wastage="underflow_split.waste",
    )


def build_bsm1(
    model: CompiledModel | None = None,
    *,
    Q_avg: float = BSM1_Q_AVG,
    wastage_flow: float = BSM1_WASTAGE_FLOW,
    conditions: dict[str, float] | None = None,
    use_takacs: bool = True,
    settler_soluble_holdup: bool = True,
    settler_composition_mode: str = "lumped_tss",
    settler_interface_flux: str = "godunov",
    aeration: dict | None = None,
    settling_species: tuple[str, ...] | list[str] | None = None,
    tss_species: tuple[str, ...] | list[str] | None = None,
) -> Plant:
    """Assemble the canonical BSM1 plant.

    Parameters
    ----------
    model : CompiledModel, optional
        Activated-sludge model. Defaults to ``aquakin.load_model("asm1")``. A
        model that names every ASM1 kinetic and stoichiometric parameter (``asm1``
        and the models that extend it) runs with the benchmark's own ASM1
        parameter set by default (:func:`bsm1_parameters`), not the model's
        textbook 20 °C defaults, so the plant reproduces the published BSM1
        results; pass ``params=model.default_parameters()`` to a solve or an
        evaluation to run the model's own defaults instead. Any
        other activated-sludge model works, with its own defaults; the clarifier's solids then come from
        ``settling_species`` / ``tss_species`` (derived from the model when not
        given). A model that names oxygen other than ``SO`` needs its aerated
        tanks given through ``aeration`` with that species, e.g. the shipped
        N₂O model ``asm3_2step_n2o_nhx`` (oxygen ``SO2``)::

            aer = Aeration(do_setpoint=2.0, species="SO2", stripped={"SN2O": 1.0})
            build_bsm1(model=load_model("asm3_2step_n2o_nhx"),
                       aeration={f"tank{i}": aer for i in (3, 4, 5)})

        Without that, the default aerated tanks name ``SO`` and the build
        raises. The influent is then given in that model's own species
        (``plant.add_influent(..., to=plant.influent_endpoint)``).
    Q_avg : float
        Average dry-weather inlet flow. Used to size the recycle streams
        (internal recycle and RAS). Default 18446 m³/d per Copp 2002.
    wastage_flow : float
        Sludge-wastage pump flow ``Qw`` (m³/d). The clarifier underflow is
        ``Qr + Qw`` and the wastage is the free remainder after the RAS split.
        Default 385 per Copp 2002; vary it to hit a target solids retention time
        (see ``examples/bsm1_target_srt.py``).
    conditions : dict[str, float], optional
        Override the per-tank conditions vector (e.g. set ``T=288.15`` for
        winter). Defaults to model's declared defaults.
    use_takacs : bool
        If True (default), use the benchmark's ten-layer Takács secondary
        clarifier, with its own per-layer solids state (and soluble state, see
        ``settler_soluble_holdup``). If False, use the fast stateless
        ``IdealClarifier``, which captures a fixed fraction of the particulates
        and has no state of its own.
    settler_soluble_holdup : bool
        When ``use_takacs=True``, carry the soluble species through the ten
        settler layers as well-mixed convective states, so the clarifier liquid
        volume damps the dynamic soluble effluent signal. Default True, matching
        the ten-layer soluble model of the BSM1 reference settler
        ``settler1dv4`` (MODELTYPE=0, the COST benchmark); the BSM2 settler
        ``settler1dv5_bsm2`` carries the solubles the same way. Set False for the
        simpler soluble pass-through. Ignored when ``use_takacs=False``. Leaves
        the steady state unchanged. Independent of
        ``settler_composition_mode``.
    settler_composition_mode : {"lumped_tss", "per_species"}
        When ``use_takacs=True``, how the settler tracks the particulate phase.
        ``"lumped_tss"`` (default) carries one total-suspended-solids value per
        layer and scales the outlet particulate composition from the
        instantaneous feed, reproducing the BSM1 reference ``settler1dv4``.
        ``"per_species"`` carries each particulate per layer (per-layer
        composition memory), which neither the BSM1 nor the BSM2 reference
        settler has (``settler1dv5_bsm2`` is also lumped TSS); it agrees with ``"lumped_tss"`` at steady state but diverges under dynamic
        flow. Ignored when ``use_takacs=False``.
    settler_interface_flux : {"takacs", "godunov"}
        When ``use_takacs=True``, the settling flux between adjacent settler
        layers (:class:`~aquakin.plant.takacs.TakacsClarifier`
        ``interface_flux``):
        ``"godunov"`` (default), the Godunov flux of the settling conservation
        law, or ``"takacs"``, the minimum-flux rule of the benchmark settler
        ``settler1dv4``, which differs from it only where the upper of two
        layers is the denser one. The default is a deliberate departure from
        the benchmark (see the module docstring); pass ``"takacs"`` to
        reproduce the benchmark settler exactly. Ignored when
        ``use_takacs=False``.
    aeration : dict, optional
        Per-tank :class:`~aquakin.plant.cstr.Aeration` overrides, keyed by tank
        name (``"tank1"`` .. ``"tank5"``); a value of ``None`` makes the tank
        unaerated. Tanks not listed keep the reference open-loop kLa. Use it for
        DO control (``Aeration(do_setpoint=2.0)``) or to strip dissolved gases
        alongside oxygen (``Aeration(kla=240, stripped={"SN2O": 1.0})``).
    settling_species, tss_species : sequence of str, optional
        The particulates that settle in the clarifier, and those counted as total
        suspended solids (the Takács settler's settling solids, at the COD-to-TSS
        factor 0.75). ``None`` (default) derives them from the model: the ASM1
        sets for ASM1, otherwise every ``X``-prefixed species settles and those
        carrying COD are TSS. A model that tracks its suspended solids as a state
        (``XTSS`` / ``XSS``: the ASM2d and ASM3 families) instead weighs each
        settling particulate by its own TSS factor (its ``iTSS`` parameters, as
        :func:`~aquakin.plant.a2o.build_a2o` does) unless ``tss_species`` is
        given. ``tss_species`` must be a subset of the settling species.

    Returns
    -------
    Plant
        Fully wired BSM1 plant ready to ``solve()``.

    Raises
    ------
    ValueError
        If a ``tss_species`` entry is not a settling species, or if the Takács
        settler's TSS species are derived from a model with no suspended solids
        (no TSS state and no particulate carrying COD); the ideal clarifier
        (``use_takacs=False``) needs no TSS.

    Notes
    -----
    The internal recycle (tank 5 → tank 1) and RAS recycle (clarifier
    underflow → tank 1) are seeded with the inlet's default
    concentration at zero flow on the first RHS pass. Steady-state
    behaviour is independent of this seed.
    """
    return _assemble_bsm1(
        _BSM1Layout(
            model=model,
            Q_avg=Q_avg,
            wastage_flow=wastage_flow,
            conditions=conditions,
            use_takacs=use_takacs,
            settler_soluble_holdup=settler_soluble_holdup,
            settler_composition_mode=settler_composition_mode,
            settler_interface_flux=settler_interface_flux,
            aeration=aeration,
            settling_species=settling_species,
            tss_species=tss_species,
        )
    )


def bsm1_parameters(plant: Plant) -> jnp.ndarray:
    """The plant's parameter vector with the BSM1 kinetic parameter set applied.

    The benchmark defines BSM1 with its own ASM1 parameter set (Alex et al.
    2008, the values of the benchmark's ``asm1init``: ``muH`` 4, ``KS`` 10,
    ``bH`` 0.3, ``muA`` 0.5, ``ka`` 0.05, ``KX`` 0.1, ``etah`` 0.8, ``i_XB`` 0.08,
    ...), which differs from the 20 °C textbook defaults of the shipped
    ``asm1``. It is the same set as BSM2's water line
    (:data:`aquakin.plant.bsm.bsm2.BSM2_ASM1_PARAMETERS`). :func:`build_bsm1`
    and :func:`build_bsm1_closed_loop` already make it the plant's default for
    an ASM1-named model, so this vector is the plant's
    :meth:`~aquakin.plant.Plant.parameter_values`; it is the starting point for
    a parameter vector built by hand (a perturbed or calibrated set) that
    should keep the benchmark values elsewhere.

    Parameters
    ----------
    plant : Plant
        A plant built by :func:`build_bsm1` or :func:`build_bsm1_closed_loop`.
        Its tanks' model must name every ASM1 parameter of the set (``asm1``
        and the models that extend it do).

    Returns
    -------
    jnp.ndarray
        The plant's full parameter vector: its defaults, with the tanks'
        model's ASM1 kinetic and stoichiometric parameters set to the BSM1
        values.

    Raises
    ------
    ValueError
        If the tanks' model lacks a parameter of the set.

    Examples
    --------
    >>> bsm1 = build_bsm1(aquakin.load_model("asm1"))
    >>> bsm1.add_influent("feed", feed)
    >>> ss = bsm1.steady_state(params=bsm1_parameters(bsm1))
    """
    model = unit_model(plant.units["tank1"])
    assert model is not None  # a BSM1 tank is a CSTRUnit, which always has a model
    missing = [name for name in BSM2_ASM1_PARAMETERS if name not in model.parameters]
    if missing:
        raise ValueError(
            f"bsm1_parameters needs an ASM1-named model in the BSM1 tanks; model "
            f"'{model.name}' lacks {', '.join(repr(m) for m in missing)}."
        )
    return plant.parameter_values(_benchmark_defaults(model))


def _benchmark_defaults(model: CompiledModel) -> dict[str, float]:
    """The BSM1 ASM1 set as plant parameter overrides, ``"<model>.<param>"`` ->
    value; empty for a model that does not name every parameter of the set."""
    if any(name not in model.parameters for name in BSM2_ASM1_PARAMETERS):
        return {}
    return {f"{model.name}.{name}": value for name, value in BSM2_ASM1_PARAMETERS.items()}


@dataclass(frozen=True)
class _BSM1Layout:
    """Every setting of one BSM1 build: :func:`build_bsm1`'s arguments."""

    model: CompiledModel | None
    Q_avg: float
    wastage_flow: float
    conditions: dict[str, float] | None
    use_takacs: bool
    settler_soluble_holdup: bool
    settler_composition_mode: str
    settler_interface_flux: str
    aeration: dict | None
    settling_species: tuple[str, ...] | list[str] | None
    tss_species: tuple[str, ...] | list[str] | None
    #: The nitrate the internal-recycle loop holds in tank 2 (``None``: a fixed pump).
    nitrate_species: str | None = None
    #: The closed loop's instruments: ``"ideal"`` or ``"benchmark"``.
    sensors: str = "ideal"
    #: Unit-variance noise for the benchmark sensors, by ``"do"`` / ``"nitrate"``.
    noise: dict | None = None
    #: With the benchmark's instruments, tank 5's closed-loop aeration as given.
    do_loop: Aeration | None = None


def _default_model() -> CompiledModel:
    """The model of a BSM1 built without one."""
    import aquakin

    return aquakin.load_model("asm1")


def _loop_nitrate(model: CompiledModel, given: str | None) -> str:
    """What the nitrate loop measures: ``given``, or the nitrate plus nitrite of
    ``model``, by the form each species declares (``nitrogen_form``) and not by
    its name, since ``SNO`` is nitrate in one model and nitric oxide in another.

    A model that declares none is read by ASM1's name, unless it declares that
    species a gas or has none so called: it is then refused, and asks for one.
    """
    try:
        forms = nitrogen_forms(model)
    except KeyError:  # no composition table
        forms = {}
    oxidized = [s for s in model.species if forms.get(s) == "oxidized"]
    if not oxidized and "SNO" in model.species_index and forms.get("SNO") != "gas":
        oxidized = ["SNO"]
    default = "NOx" if len(oxidized) > 1 else (oxidized or [None])[0]
    if given is None:
        if default is None:
            raise ValueError(
                f"model '{model.name}' does not say which species is its nitrate, which the "
                f"nitrate loop holds. Name it with nitrate_species=, or declare "
                f"nitrogen_form: oxidized on it in the model."
            )
        return default
    if forms.get(given) == "gas":
        hold = f" Leave nitrate_species out to hold {default!r}." if default else ""
        raise ValueError(
            f"nitrate_species={given!r}: in model '{model.name}' that is a nitrogen gas "
            f"({model.description_of(given)}), not nitrate.{hold}"
        )
    return given


def build_bsm1_closed_loop(
    model: CompiledModel | None = None,
    *,
    nitrate_species: str | None = None,
    sensors: str = "ideal",
    noise: dict | None = None,
    **options,
) -> Plant:
    """Assemble BSM1 under its default closed loop.

    Two PI controllers run the plant, as the benchmark defines them: one holds
    the dissolved oxygen in tank 5 at 2 g/m³ by setting kLa₅
    (:func:`bsm1_do_aeration`), the other the nitrate in tank 2 at 1 g N/m³ by
    setting the internal recycle, between no flow and five times ``Q_avg``. By
    default the sensors and actuators are ideal (no delay or noise); with
    ``sensors="benchmark"`` they are the report's (section 7): a class A DO
    sensor, a class B0 nitrate sensor and the kLa₅ actuator
    (:mod:`aquakin.plant.bsm.bsm1_instruments`). Under the constant influent and
    the BSM1 kinetic parameters either is the benchmark's closed-loop steady
    state, since a lagged reading settles on the value it measures.

    Parameters
    ----------
    model : CompiledModel, optional
        Activated-sludge model, as for :func:`build_bsm1` (default ASM1, run
        with the benchmark's ASM1 parameter set).
    nitrate_species : str, optional
        What the nitrate loop holds in tank 2: a species or a measurement
        channel. By default nitrate plus nitrite, as the benchmark's loop does:
        the model's own species where one holds both (``"SNO"`` in ASM1), else
        the channel ``"NOx"``. ``"SNO3"`` holds nitrate alone on a model that
        splits them.
    sensors : {"ideal", "benchmark"}
        The loops' instruments. ``"benchmark"`` adds the sensors
        ``"do_sensor"`` (tank 5, two lags, T90 1 min, 0 to 10 g/m³) and
        ``"nitrate_sensor"`` (tank 2, eight lags, T90 10 min, 0 to 20 g N/m³),
        which the controllers read, and the actuator ``"kla5_actuator"`` (two
        lags, T90 4 min, the aeration's kLa bounds) between the DO controller
        and tank 5. Their states start at zero: start a dynamic run from a
        steady state.
    noise : dict, optional
        With ``sensors="benchmark"``: ``{"do": record, "nitrate": record}``
        (either or both), each a :class:`~aquakin.plant.noise.NoiseRecord` of
        the benchmark's unit-variance noise, which the builder scales to 2.5 %
        of the sensor's range (0.25 g/m³ for DO, 0.5 g N/m³ for nitrate).
        aquakin does not ship the benchmark's noise file.
    **options
        Any other argument of :func:`build_bsm1`. Tank 5's aeration is
        :func:`bsm1_do_aeration` unless ``aeration`` gives ``"tank5"``: pass
        ``bsm1_do_aeration(species=...)`` for a model whose oxygen is not ``SO``.

    Returns
    -------
    Plant
        The BSM1 plant with its two loops: the nitrate controller
        ``"nitrate_control"`` (parameters ``"nitrate_control.setpoint"``,
        ``.Kp``, ...) and tank 5's DO controller ``"tank5_aeration"``. The
        internal recycle is the signal ``"bsm1_Qa"`` (``plant.signals_at``).

    Raises
    ------
    TypeError
        If ``options`` names an argument :func:`build_bsm1` does not take, or a
        noise value is not a ``NoiseRecord``.
    ValueError
        If ``nitrate_species`` is neither a species of ``model`` nor a
        measurement channel, or is one the model declares a nitrogen gas (nitric
        oxide, ``"SNO"`` in ``asmn_n2o``), or is left out for a model that does not
        say which species is its nitrate, ``sensors`` is neither choice, noise is given with
        ideal sensors or for another sensor, or, with the benchmark's sensors,
        tank 5's aeration is not a closed loop.
    """
    check_sensor_options(sensors, noise)
    bound = inspect.signature(build_bsm1).bind(model, **options)
    bound.apply_defaults()
    settings = dict(bound.arguments)
    aeration = {"tank5": bsm1_do_aeration(), **(settings["aeration"] or {})}
    do_loop = None
    if sensors == "benchmark":
        do_loop = aeration["tank5"]
        aeration["tank5"] = actuated_aeration(do_loop)
    settings["aeration"] = aeration
    if settings["model"] is None:
        settings["model"] = _default_model()
    nitrate_species = _loop_nitrate(settings["model"], nitrate_species)
    layout = _BSM1Layout(
        **settings, nitrate_species=nitrate_species, sensors=sensors, noise=noise, do_loop=do_loop
    )
    return _assemble_bsm1(layout)


def _assemble_bsm1(layout: _BSM1Layout) -> Plant:
    """Build the BSM1 plant ``layout`` describes (:func:`build_bsm1`)."""
    model, Q_avg, wastage_flow = layout.model, layout.Q_avg, layout.wastage_flow
    conditions, use_takacs, aeration = layout.conditions, layout.use_takacs, layout.aeration
    settler_soluble_holdup = layout.settler_soluble_holdup
    settler_composition_mode = layout.settler_composition_mode
    settler_interface_flux = layout.settler_interface_flux
    settling_species, tss_species = layout.settling_species, layout.tss_species
    if model is None:
        model = _default_model()

    if conditions is None:
        conditions = reactor_conditions(model)

    settling, tss = _bsm1_solids(model, settling_species, tss_species)
    unknown_tanks = set(aeration or {}) - {f"tank{i + 1}" for i in range(5)}
    if unknown_tanks:
        raise ValueError(
            f"build_bsm1 aeration= keys {sorted(unknown_tanks)} are not BSM1 tanks "
            "(tank1 .. tank5)."
        )

    plant = Plant("BSM1", time_unit="d")

    # ----- Influent mixer -----
    # Mixes the external influent + internal recycle + RAS into tank 1's inlet.
    plant.add_unit(
        MixerUnit(
            name="inlet_mix",
            input_port_names=["fresh", "internal_recycle", "ras"],
            model=model,
        )
    )

    _add_bsm1_tanks(plant, model, conditions, aeration)
    if layout.do_loop is not None:
        add_do_loop(plant, model, layout.do_loop, (layout.noise or {}).get("do"))

    # Controlled recycle-pump flows (BSM convention: constant volumetric setpoints
    # off the design flow ``Q_avg``, not fractions of throughput -- see
    # recycle_pump_flows / the SetpointSplitter docstring).
    Qa, Qr, Qw, Q_underflow = recycle_pump_flows(
        internal_ratio=BSM1_INTERNAL_RECYCLE_RATIO,
        ras_ratio=BSM1_EXTERNAL_RECYCLE_RATIO,
        Q_design=Q_avg,
        wastage=wastage_flow,
    )

    _add_internal_recycle(plant, model, Qa, layout)

    # ----- Clarifier (Takács 1-D settler, or the fast IdealClarifier) -----
    add_secondary_clarifier(
        plant,
        model=model,
        underflow_Q=Q_underflow,
        use_takacs=use_takacs,
        takacs_kwargs=dict(
            area=BSM1_CLARIFIER_AREA,
            height=BSM1_CLARIFIER_HEIGHT,
            # Settled-blanket initialization: the design underflow flow sets the
            # thickening ratio so the clarifier starts settled rather than uniform,
            # avoiding the violent startup transient.
            init_underflow_Q=Q_underflow,
            # The BSM1 reference settler (settler1dv4, MODELTYPE=0, the COST
            # benchmark) carries the solubles through the ten layers, so the
            # clarifier liquid volume damps the dynamic soluble effluent signal. On
            # by default to reproduce the reference; set False for the simpler
            # soluble pass-through. Leaves the steady state unchanged.
            soluble_holdup=settler_soluble_holdup,
            # The reference settler1dv4 sets the outlet particulate composition from
            # the instantaneous feed scaled by the boundary-layer TSS ratio
            # ("lumped_tss", the default here). The "per_species" alternative carries
            # per-layer composition memory the reference lacks, which diverges under
            # dynamic flow (same steady state). The BSM2 settler1dv5_bsm2 is also
            # lumped TSS.
            composition_mode=settler_composition_mode,
            interface_flux=settler_interface_flux,
            particulate_species=list(settling),
            tss_factors=(
                _settler_tss_factors(model, settling, tss, tss_species is None)
                if use_takacs
                else None
            ),
            # Factors derived from a TSS state are g TSS per model unit already.
            tss_factors_per_model_unit=(
                tss_species is None and lumped_tss_state(model) is not None
            ),
        ),
        ideal_kwargs=dict(particulate_species=list(settling)),
    )

    _wire_bsm1(plant, model, Qr)
    plant._parameter_defaults = _benchmark_defaults(model)
    return plant
