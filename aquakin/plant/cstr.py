"""Continuous-flow stirred-tank reactor (CSTR) with kinetics + aeration.

The CSTR is the workhorse unit for activated-sludge plants: each ASM tank
in BSM1 is a CSTR. The mass-balance equation for species i is::

    dC_i/dt = (Q_in / V) * (C_in,i - C_i)        # convection
              + S^T r(C, p, conditions)[i]       # chemistry
              + kLa_i * (C_sat,i - C_i)          # mass transfer (DO in aerobic)

Per-species ``kLa`` and ``C_sat`` make it trivial to model both anoxic
tanks (kLa=0 everywhere) and aerobic tanks (kLa_DO > 0) with the same
unit class. Dissolved gases stripped by the same air (N2O, NO, ...) are
further species with ``kLa_gas = ratio * kLa_O2`` and a saturation of ~0
(see ``Aeration(stripped=...)``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import jax.numpy as jnp

from aquakin.core.gases import (
    AIR_MOLE_FRACTIONS,
    ATMOSPHERE_PA,
    saturation,
    temperature_and_pH,
    volatile_concentration,
)
from aquakin.core.temperature import T_REF_20C, arrhenius_factor, refuse_temperature_on_other_scale
from aquakin.plant._constants import (
    MOST_TRANSFER_FACTOR,
    check_fraction,
    check_not_negative,
    check_positive,
    grams_per_m3_factors,
)
from aquakin.plant.clock_defaults import day_default, day_value
from aquakin.plant.coupling import CouplingAware
from aquakin.plant.derived import derived
from aquakin.plant.flow_setpoint import FlowParameterized
from aquakin.plant.kinetic import AdjustableTemperatureUnit
from aquakin.plant.species_hints import oxygen_hint
from aquakin.plant.state_layout import StateLayout, species_block
from aquakin.plant.streams import Stream, mixed_scalars
from aquakin.plant.units import ControlLoop, DeclaredStateUnit, PILoopSettings, StateOutletsUnit

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel


def oxygen_saturation(T_K):
    """Clean-water dissolved-oxygen saturation (mg/L) at 1 atm, zero salinity.

    The Benson--Krause / APHA Standard Methods correlation: ``ln(C_s)`` as a
    quartic in ``1/T`` with ``T`` in Kelvin. Gives ~9.09 mg/L at 20 degC and
    ~7.56 at 30 degC -- the ~15-20% swing across the activated-sludge operating
    band. Used only as a **ratio** ``C_s(T)/C_s(T_ref)`` to temperature-correct a
    user-supplied saturation, so the absolute calibration (salinity, pressure)
    cancels; those enter separately as the ``beta`` / ``pressure_factor``
    multipliers on :class:`Aeration`. Pure ``jnp`` so it is jit/AD-clean.

    Parameters
    ----------
    T_K : float or jnp.ndarray
        Temperature in Kelvin.

    Returns
    -------
    jnp.ndarray
        Saturation dissolved-oxygen concentration in mg/L (== g/m3).
    """
    T = jnp.asarray(T_K, dtype=float)
    ln_cs = (
        -139.34411 + 1.575701e5 / T - 6.642308e7 / T**2 + 1.243800e10 / T**3 - 8.621949e11 / T**4
    )
    return jnp.exp(ln_cs)


def oxygen_saturation_bsm2(T_K):
    """Dissolved-oxygen saturation (mg/L) by the IWA benchmark (BSM1/BSM2) van't
    Hoff correlation, normalised to 8.0 mg/L at 15 degC.

    This is the exact saturation the activated-sludge benchmark uses to
    temperature-correct the oxygen driving force, ``SO_sat(T) = 0.9997743214 *
    8/10.5 * 56.12 * 6791.5 * exp(-66.7354 + 87.4755/theta + 24.4526*ln(theta))``
    with ``theta = T_K/100``. It gives 8.0 at 15 degC, ~9.0 at 9.5 degC and ~7.2
    at 20.5 degC. Use it (rather than :func:`oxygen_saturation`, the Benson--Krause
    correlation, whose temperature *shape* differs by ~0.5 %) when matching the
    benchmark exactly. Pure ``jnp`` so it is jit/AD-clean.

    Parameters
    ----------
    T_K : float or jnp.ndarray
        Temperature in Kelvin.

    Returns
    -------
    jnp.ndarray
        Saturation dissolved-oxygen concentration in mg/L (== g/m3).
    """
    theta = jnp.asarray(T_K, dtype=float) / 100.0
    return (
        0.9997743214
        * 8.0
        / 10.5
        * (56.12 * 6791.5 * jnp.exp(-66.7354 + 87.4755 / theta + 24.4526 * jnp.log(theta)))
    )


# ``Aeration(stripped=...)`` value that strips every gas the model declares.
STRIP_MODEL_GASES = "model"

# Saturation-model registry: name -> C_s(T) callable used for the temperature
# correction ratio C_s(T)/C_s(ref_T).
_SATURATION_MODELS = {
    "benson_krause": oxygen_saturation,
    "bsm2": oxygen_saturation_bsm2,
}


#: The modes of an :class:`Aeration`, exactly one of which is given.
AERATION_MODES = ("kla", "do_setpoint", "kla_signal")


@dataclass(frozen=True)
class Aeration:
    """Aeration / dissolved-oxygen spec for a :class:`CSTRUnit`.

    The quantity a designer actually thinks in, instead of a raw mass-transfer
    coefficient on a state variable. Choose exactly one mode.

    **Open loop** -- a fixed mass-transfer coefficient (the saturation defaults
    sensibly, so the common case is one number)::

        Aeration(kla=120)                 # do_sat defaults to 8.0 gO2/m3
        Aeration(kla=120, do_sat=9.0)

    **Closed loop** -- a dissolved-oxygen setpoint. The plant auto-wires a PI
    controller that manipulates this tank's kLa to hold the setpoint::

        Aeration(do_setpoint=2.0)         # this tank holds DO = 2.0 on its own

    Several tanks share one controller by giving the same ``controller`` id -- the
    BSM2 design, one sensor driving several reactors at per-tank gains::

        Aeration(do_setpoint=2.0, controller="do", sensor="tank4", gain=1.0)
        Aeration(do_setpoint=2.0, controller="do", sensor="tank4", gain=0.5)

    **From a signal** -- the kLa is a control signal some other unit publishes
    (an :class:`~aquakin.plant.control.ExpressionController`, or any signal
    producer); nothing is auto-wired::

        Aeration(kla_signal="kla_tank3")  # kLa = signal * gain

    In every mode the kLa given -- the fixed ``kla``, or the controller output
    times ``gain`` -- is the **clean-water** kLa, the quantity the blowers
    deliver. The kLa the tank's mass balance applies is that times ``alpha`` and,
    with ``temperature_correction`` on, ``kla_theta**(T - ref_T)``. So a fouled
    tank (``alpha < 1``) under DO control drives its controller higher, and
    reaches ``kla_max`` sooner, than a clean one.

    Parameters
    ----------
    kla : float, optional
        Open-loop mass-transfer coefficient (1/time). Give exactly one of
        ``kla``, ``do_setpoint`` and ``kla_signal``. In a plant, the tank's
        ``kla``, ``alpha``, ``beta`` and ``do_sat`` are the parameters
        ``"<tank>.kla"`` and so on (``kla`` in open loop only).
    do_setpoint : float, optional
        Closed-loop dissolved-oxygen target (same units as ``species``).
    kla_signal : str, optional
        Name of the control signal that sets this tank's clean-water kLa
        (1/time, times ``gain``). A unit of the plant must publish it. ``alpha``,
        the temperature correction and co-stripped gases apply to it as to a
        fixed ``kla``.
    do_sat : float
        Saturation concentration in the aeration term ``kLa*(do_sat - C)``, in
        the unit of ``species``, unconverted. Default 8.0, the usual ASM oxygen
        saturation in gO2/m3: a model whose oxygen is in another unit must give
        its own, and :meth:`Plant.check_units` reports the value in g/m3 there.
    species : str
        The aerated species (default ``"SO"``).
    controller : str, optional
        Closed-loop only. Shared-controller id: tanks giving the same id share one
        PI controller (and the controller unit takes this name). ``None`` (the
        default) gives this tank its own dedicated controller.
    sensor : str, optional
        Closed-loop only. Where the controller measures the oxygen: a unit, read
        at its first outlet (a tank's contents), or one of its outlets as
        ``"unit.port"`` (``"settler.overflow"``). Defaults to the controlled
        tank itself (per-tank control).
    gain : float
        Closed loop or ``kla_signal``. This tank's share of the controller's kLa
        output (default 1.0), so one shared controller can drive tanks at
        different rates.
    Kp, Ti, Tt, kla_offset, kla_min, kla_max : float
        Closed-loop PI tuning and output bounds, on the plant's clock. Defaults
        are the BSM2 DO loop: Kp=25 (1/d per gO2/m3), Ti=0.002 d, Tt=0.001 d,
        offset 120, bounds [0, 360] d^-1; left unset (``None``), each is that
        value on the plant's clock (``kla_max`` is 15/h on an hour clock).

    temperature_correction : bool
        First of the oxygen-transfer corrections -- all **off / identity by
        default**, so a default ``Aeration`` is bit-faithful to the IWA benchmark
        constant-saturation, constant-kLa definition. When ``True``,
        temperature-correct the oxygen driving force using the
        tank's operating temperature (the flow-weighted inlet ``T`` the kinetics
        already use, falling back to the static ``T`` condition). The saturation
        is scaled by the clean-water ratio ``C_s(T)/C_s(ref_T)``
        (:func:`oxygen_saturation`) and the transfer coefficient by
        ``kla_theta**(T - ref_T)``, whether the kLa is fixed or comes from a
        controller (whose output is the clean-water kLa at ``ref_T``).
        ``False`` (default) leaves both constant. Removes the internal
        inconsistency whereby a warm run already speeds the (Arrhenius) biology
        while the oxygen saturation stays pinned.
    ref_T : float
        Reference temperature (Kelvin) at which ``do_sat`` and ``kla`` are
        specified, so the correction is unity there. Default 293.15 (20 degC).
    alpha : float
        Process kLa-transfer factor (alpha_F): a constant multiplier taking the
        clean-water kLa to process water (typically 0.4-0.7 in activated
        sludge). Default 1.0. Applied to every kLa: the fixed ``kla`` and the
        signal-driven one of ``do_setpoint`` and ``kla_signal`` alike.
    beta : float
        Salinity saturation factor: a constant multiplier on ``do_sat``
        (typically 0.95-0.99). Default 1.0.
    pressure_factor : float
        Elevation / barometric saturation factor: a constant multiplier on
        ``do_sat`` (``< 1`` at altitude). Default 1.0.
    kla_theta : float
        Arrhenius base for the ``kLa(T) = kLa*kla_theta**(T-ref_T)`` correction,
        fixed or signal-driven (only used when ``temperature_correction`` is
        on). Default 1.024, the standard value.
    saturation_model : str
        Which clean-water saturation correlation supplies the temperature-
        correction ratio ``C_s(T)/C_s(ref_T)``: ``"benson_krause"`` (default, the
        APHA correlation) or ``"bsm2"`` (the IWA benchmark van't Hoff formula,
        :func:`oxygen_saturation_bsm2`). Use ``"bsm2"`` to match the benchmark's
        oxygen driving force exactly; the two differ by ~0.5 % in shape. Only used
        when ``temperature_correction`` is on.
    stripped : dict, optional
        Dissolved gases stripped by the same aeration, alongside oxygen. Maps a
        species name to its mass-transfer ratio ``kLa_gas / kLa_O2`` (a float,
        saturation 0) or to a ``(ratio, saturation)`` pair. Each gas gets the
        term ``ratio * kLa_O2 * (sat - C)`` in the tank's mass balance, so it
        leaves the liquid inside the solve rather than through the effluent.
        ``kLa_O2`` is the tank's actual (process) oxygen transfer coefficient:
        the fixed ``kla`` or the controller signal times ``gain``, with
        ``alpha`` and, when enabled, the temperature factor. By
        penetration theory the ratio is the square root of the diffusivity
        ratio, close to 1 for N2O and NO (``{"SN2O": 1.0, "SNO": 1.0}``). The
        gas saturation is not temperature-corrected. ``"model"`` instead strips
        every dissolved gas the model declares in its ``gases:`` block (other
        than the aerated species): each at its ``kL_ratio``, toward the
        saturation in equilibrium with its share of ``air`` at the tank's
        temperature, ``H(T) * y * 101325 Pa * pressure_factor``; inorganic
        carbon transfers as its H2CO3* fraction at the tank's pH. Change a gas's
        solubility or transfer ratio in the model's ``gases:`` block. Default
        ``None`` (only oxygen is transferred). A tank with no blowers but some
        surface exchange is ``Aeration(kla=<surface kLa>, stripped="model")``.
    air : dict, optional
        With ``stripped="model"``: mole fractions of the gas the liquid meets,
        ``{gas: fraction}`` for library gases (``"N2"``, ``"CO2"``, ...),
        overriding those of dry air (:data:`aquakin.core.gases.AIR_MOLE_FRACTIONS`)
        for the gases given, e.g. ``{"CO2": 0.02}`` for a covered tank whose
        headspace holds CO2. Default ``None`` (dry air).
    """

    kla: float | None = None
    do_setpoint: float | None = None
    kla_signal: str | None = field(default=None, metadata={"written_when_set": True})
    do_sat: float = 8.0
    species: str = "SO"
    controller: str | None = None
    sensor: str | None = None
    gain: float = 1.0
    Kp: float | None = day_default(25.0, -1)
    Ti: float | None = day_default(0.002, 1)
    Tt: float | None = day_default(0.001, 1)
    kla_offset: float | None = day_default(120.0, -1)
    kla_min: float = 0.0
    kla_max: float | None = day_default(360.0, -1)
    temperature_correction: bool = False
    ref_T: float = T_REF_20C
    alpha: float = 1.0
    beta: float = 1.0
    pressure_factor: float = 1.0
    kla_theta: float = 1.024
    saturation_model: str = "benson_krause"
    stripped: dict | tuple | str | None = field(default=None, metadata={"written_when_set": True})
    air: dict | tuple | None = field(default=None, metadata={"written_when_set": True})

    def __post_init__(self) -> None:
        # Normalize ``stripped`` to a hashable tuple of (species, ratio, sat)
        # triples (the dataclass is frozen and hashable).
        object.__setattr__(self, "stripped", _normalize_stripped(self.stripped, self.species))
        object.__setattr__(self, "air", _normalize_air(self.air, self.stripped))
        given = [m for m in AERATION_MODES if getattr(self, m) is not None]
        if not given:
            raise ValueError(
                "Aeration requires exactly one of kla= (open loop), do_setpoint= "
                "(closed loop) or kla_signal= (kLa from a control signal); none was given."
            )
        if len(given) > 1:
            raise ValueError(
                f"Aeration requires exactly one of kla=, do_setpoint= or kla_signal=; "
                f"got {' and '.join(given)}."
            )
        check_transfer_corrections(self)
        if self.kla is not None and self.kla < 0.0:
            raise ValueError(f"Aeration kla must be >= 0, got {self.kla}.")
        check_not_negative(
            "Aeration", do_sat=self.do_sat, do_setpoint=self.do_setpoint, kla_min=self.kla_min
        )
        kla_max = day_value(self, "kla_max")
        if not self.kla_min <= kla_max:
            raise ValueError(
                f"Aeration kla_min ({self.kla_min}) must not exceed kla_max ({kla_max})."
            )

    @property
    def is_closed_loop(self) -> bool:
        return self.do_setpoint is not None

    def controller_id(self, unit_name: str) -> str:
        """The id that groups tanks onto one controller: the shared ``controller``
        if given, else the tank's own name (a dedicated per-tank controller)."""
        return self.controller if self.controller is not None else unit_name

    @property
    def reads_signal(self) -> bool:
        """Whether the kLa is read from the signal bus (closed loop, or ``kla_signal``)."""
        return self.kla is None

    def signal_name(self, unit_name: str) -> str:
        """The control-signal name the tank reads: ``kla_signal`` when given,
        otherwise the one its auto-wired controller publishes, derived from the
        controller id so a shared controller's tanks all resolve to the same
        signal."""
        if self.kla_signal is not None:
            return self.kla_signal
        return _aeration_signal_name(self.controller_id(unit_name))


def check_transfer_corrections(spec) -> None:
    """Refuse an unknown ``saturation_model``, a negative ``alpha``, ``beta`` or
    ``pressure_factor``, and a ``kla_theta`` that is not positive.

    The one check of the oxygen-transfer corrections, shared by
    :class:`Aeration` and :class:`~aquakin.plant.sbr.SBRAeration`.

    Parameters
    ----------
    spec : Aeration or SBRAeration
        The settings; messages name its class.

    Raises
    ------
    ValueError
        If a correction is out of its range.
    """
    what = type(spec).__name__
    if spec.saturation_model not in _SATURATION_MODELS:
        raise ValueError(
            f"Unknown saturation_model '{spec.saturation_model}'; choose "
            f"from {sorted(_SATURATION_MODELS)}."
        )
    for name in ("alpha", "beta", "pressure_factor"):
        if getattr(spec, name) < 0.0:
            raise ValueError(f"{what} {name} must be >= 0, got {getattr(spec, name)}.")
    # A factor above 1 is unusual but real (a surfactant can speed the transfer).
    check_fraction(what, MOST_TRANSFER_FACTOR, alpha=spec.alpha, beta=spec.beta)
    refuse_temperature_on_other_scale(spec.ref_T, "kelvin", what=f"{what} ref_T")
    if spec.kla_theta <= 0.0:
        raise ValueError(f"{what} kla_theta must be > 0, got {spec.kla_theta}.")


def _normalize_stripped(stripped, aerated_species: str) -> tuple | str:
    """``Aeration.stripped`` as a tuple of ``(species, ratio, saturation)``, or
    the string ``STRIP_MODEL_GASES`` unchanged.

    Accepts ``None``, that string, a ``{species: ratio}`` /
    ``{species: (ratio, sat)}`` mapping, or an already-normalized tuple of triples.
    """
    if stripped is None:
        return ()
    if isinstance(stripped, str):
        if stripped != STRIP_MODEL_GASES:
            raise ValueError(
                f"Aeration stripped must be {STRIP_MODEL_GASES!r}, a {{species: ratio}} "
                f"mapping or a tuple of (species, ratio, sat) triples; got {stripped!r}."
            )
        return stripped
    if isinstance(stripped, dict):
        items = []
        for sp, val in stripped.items():
            ratio, sat = val if isinstance(val, (tuple, list)) else (val, 0.0)
            items.append((sp, ratio, sat))
    else:
        items = list(stripped)
    out = []
    for item in items:
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            raise ValueError(
                "Aeration stripped must be a {species: ratio} or {species: (ratio, sat)} "
                f"mapping, or a tuple of (species, ratio, sat) triples; got entry {item!r}."
            )
        sp, ratio, sat = item
        sp, ratio, sat = str(sp), float(ratio), float(sat)
        if sp == aerated_species:
            raise ValueError(
                f"Aeration stripped gas '{sp}' is the aerated species itself; list only "
                "the other dissolved gases."
            )
        if ratio < 0.0:
            raise ValueError(f"Aeration stripped ratio for '{sp}' must be >= 0, got {ratio}.")
        if sat < 0.0:
            raise ValueError(f"Aeration stripped saturation for '{sp}' must be >= 0, got {sat}.")
        out.append((sp, ratio, sat))
    names = [sp for sp, _r, _s in out]
    if len(set(names)) != len(names):
        raise ValueError(f"Aeration stripped gases repeat a species: {names}.")
    return tuple(out)


def _normalize_air(air, stripped) -> tuple:
    """``Aeration.air`` as a sorted tuple of ``(gas, mole fraction)`` pairs.

    Raises
    ------
    ValueError
        If ``air`` is given without ``stripped="model"``, names a gas outside
        the library, or gives a fraction outside [0, 1].
    """
    if not air:  # None, or the empty list a spec writes for it
        return ()
    if stripped != STRIP_MODEL_GASES:
        raise ValueError(
            f"Aeration air is the gas the model's declared gases equilibrate with; "
            f"it needs stripped={STRIP_MODEL_GASES!r}."
        )
    items = air.items() if isinstance(air, dict) else air
    out = []
    for gas, fraction in items:
        if gas not in AIR_MOLE_FRACTIONS:
            raise ValueError(
                f"Aeration air names unknown gas '{gas}'; the library gases are "
                f"{sorted(AIR_MOLE_FRACTIONS)}."
            )
        if not 0.0 <= float(fraction) <= 1.0:
            raise ValueError(f"Aeration air fraction of '{gas}' must be in [0, 1], got {fraction}.")
        out.append((str(gas), float(fraction)))
    return tuple(sorted(out))


def _aeration_signal_name(controller_id: str) -> str:
    return f"_aer_{controller_id}_kla"


@dataclass(frozen=True)
class AerationVectors:
    """Precomputed per-species aeration vectors + temperature-correction config.

    Built once from an :class:`Aeration` spec by :func:`build_aeration_vectors`
    and applied each RHS call by :func:`aeration_transfer`. Shared by
    :class:`CSTRUnit` (the suspended tank) and the bulk of
    :class:`~aquakin.plant.ifas.IFASUnit`, so the closed-loop control, the
    constant beta/pressure folds, alpha and the temperature correction live in
    one place.

    The open-loop clean-water kLa is ``kla_shape * kla``: ``kla_shape`` is 1 on
    the aerated species, each stripped gas's transfer ratio on that gas and 0
    elsewhere, and ``kla`` is the fixed ``kla`` (``kla_default``) or, inside a
    plant, the tank's ``kla`` parameter. ``controlled`` holds each
    signal-driven species' signal and gain instead. :func:`delivered_kla` turns
    the clean-water kLa into the process kLa by ``alpha`` and the temperature
    factor, the same way for every mode.
    """

    kla_shape: jnp.ndarray  # (n_species,) open-loop kLa per unit of oxygen kLa
    sat_vec: jnp.ndarray  # (n_species,) saturation (beta/P folded)
    controlled: dict  # species -> (signal_name, gain)
    ref_T: float
    kla_theta: float
    temp_correct: bool
    saturation_model: str = "benson_krause"
    # The fixed open-loop oxygen kLa (0 when the kLa is signal-driven or the
    # tank is unaerated, where ``kla_shape`` is all zero).
    kla_default: float = 0.0
    # Co-stripped gases: species -> kLa_gas / kLa_O2. A closed-loop gas also
    # appears in ``controlled`` with gain * ratio.
    stripped: dict = field(default_factory=dict)
    # 1 at the aerated (oxygen) species, 0 elsewhere: the C_s(T)/C_s(ref)
    # temperature ratio applies to the oxygen saturation only.
    o2_mask: jnp.ndarray | None = None
    # stripped="model": ((DissolvedGas, partial pressure in Pa), ...), whose
    # saturation and volatile fraction are evaluated at the tank's conditions.
    gases: tuple = ()
    # Process-water transfer factor, applied to every kLa (fixed or controlled).
    alpha: float = 1.0


def build_aeration_vectors(aeration, model, unit_name: str) -> AerationVectors:
    """Translate an :class:`Aeration` spec into the per-species RHS vectors.

    The constant saturation corrections fold straight in: beta (salinity) and
    pressure_factor (elevation) onto the saturation. The kLa is kept as the
    clean-water kLa: the fixed ``kla``, or, for a species whose kLa is read from
    the signal bus, its ``(signal_name, gain)``. ``alpha`` is recorded on its own
    and applied with the temperature factor by :func:`delivered_kla`, so both
    modes are corrected at one point. All factors default to 1.0 / off, so a
    plain ``Aeration(kla=...)`` or ``aeration=None`` is unchanged.

    Parameters
    ----------
    aeration : Aeration or None
        The tank's aeration spec; ``None`` for an unaerated tank.
    model : CompiledModel
        The tank's kinetic model.
    unit_name : str
        The tank's name, for messages and the auto-wired signal name.

    Returns
    -------
    AerationVectors

    Raises
    ------
    ValueError
        If the aerated or a stripped species is not in the model.
    """
    controlled: dict[str, tuple[str, float]] = {}
    stripped: dict[str, float] = {}
    kla_shape = jnp.zeros((model.n_species,))
    kla_default = 0.0
    sat_vec = jnp.zeros((model.n_species,))
    o2_mask = None
    ref_T, kla_theta, temp_correct, alpha = T_REF_20C, 1.024, False, 1.0
    saturation_model = "benson_krause"
    gases: tuple = ()
    if aeration is not None:
        if aeration.species not in model.species_index:
            raise ValueError(
                f"'{unit_name}' aeration species '{aeration.species}' is not in the model. "
                f"{oxygen_hint(model)}"
            )
        idx = model.species_index[aeration.species]
        sat_vec = sat_vec.at[idx].set(
            float(aeration.do_sat) * float(aeration.beta) * float(aeration.pressure_factor)
        )
        o2_mask = jnp.zeros((model.n_species,)).at[idx].set(1.0)
        if aeration.reads_signal:
            controlled[aeration.species] = (aeration.signal_name(unit_name), aeration.gain)
        else:
            kla_shape = kla_shape.at[idx].set(1.0)
            kla_default = float(aeration.kla)
        # Co-stripped gases ride on the oxygen kLa: ratio * (open-loop kla, or
        # the controller signal * gain), corrected with it by delivered_kla.
        listed = aeration.stripped
        if listed == STRIP_MODEL_GASES:
            gases = _declared_gases(aeration, model, unit_name)
            listed = tuple((entry.species, entry.kL_ratio, 0.0) for entry, _p in gases)
        for sp, ratio, sat in listed:
            if sp not in model.species_index:
                raise ValueError(f"'{unit_name}' aeration stripped gas '{sp}' is not in the model.")
            g = model.species_index[sp]
            stripped[sp] = ratio
            sat_vec = sat_vec.at[g].set(sat)
            if aeration.reads_signal:
                controlled[sp] = (aeration.signal_name(unit_name), aeration.gain * ratio)
            else:
                kla_shape = kla_shape.at[g].set(ratio)
        ref_T = float(aeration.ref_T)
        alpha = float(aeration.alpha)
        kla_theta = float(aeration.kla_theta)
        temp_correct = bool(aeration.temperature_correction)
        saturation_model = aeration.saturation_model
    return AerationVectors(
        kla_shape,
        sat_vec,
        controlled,
        ref_T,
        kla_theta,
        temp_correct,
        saturation_model,
        kla_default=kla_default,
        stripped=stripped,
        o2_mask=o2_mask,
        gases=gases,
        alpha=alpha,
    )


def _declared_gases(aeration, model, unit_name: str) -> tuple:
    """``((DissolvedGas, partial pressure in Pa), ...)`` for ``stripped="model"``:
    every gas the model declares except the aerated species, each at its share
    of the air the tank is aerated with."""
    if model.gases is None:
        raise ValueError(
            f"'{unit_name}' aeration has stripped={STRIP_MODEL_GASES!r}, but model "
            f"'{model.name}' declares no dissolved gases; add a 'gases:' block to the "
            "model, or list the stripped gases as {species: ratio}."
        )
    air = {**AIR_MOLE_FRACTIONS, **dict(aeration.air)}
    pressure = ATMOSPHERE_PA * float(aeration.pressure_factor)
    return tuple(
        (entry, air[entry.gas] * pressure)
        for entry in model.gases.entries
        if entry.species != aeration.species
    )


def vectors_at_parameters(av: AerationVectors, do_sat, beta, alpha, pressure_factor):
    """The aeration vectors with the oxygen saturation set to
    ``do_sat * beta * pressure_factor`` and the process factor to ``alpha``.

    How a tank's ``do_sat``, ``beta`` and ``alpha`` plant parameters enter its
    aeration (:meth:`AerationUnit._vectors`, the SBR's included).

    Parameters
    ----------
    av : AerationVectors
        The vectors of an aerated tank (``o2_mask`` set).
    do_sat, beta, alpha : float or jnp.ndarray
        The parameter values.
    pressure_factor : float
        The spec's elevation factor on the saturation.

    Returns
    -------
    AerationVectors
    """
    o2 = av.o2_mask
    assert o2 is not None, "build_aeration_vectors sets it for an aerated tank"
    sat_o2 = do_sat * beta * float(pressure_factor)
    return replace(av, sat_vec=av.sat_vec * (1.0 - o2) + o2 * sat_o2, alpha=alpha)


def aeration_transfer(
    av: AerationVectors, C, T_eff, signals, model, conditions=None, params=None, kla=None
):
    """The per-species mass-transfer term ``kLa * (C_sat - C)`` for state ``C``.

    The kLa is the process kLa of :func:`delivered_kla` (the clean-water kLa,
    fixed or from its control signal, times ``alpha`` and, when enabled, the
    temperature factor). With the temperature correction enabled and a
    temperature available, the oxygen saturation is scaled by
    ``C_s(T)/C_s(ref)``. ``T_eff`` is the operating temperature (the
    flow-weighted inlet, else the static condition); pass ``None`` to skip the
    correction. A gas stripped as one the model declares (``stripped="model"``)
    is driven by ``kLa * (H(T) p - C_volatile)`` at the temperature and pH of
    ``conditions`` (the kinetics' conditions) and ``params``, which it then
    requires. ``kla`` is the open-loop oxygen kLa (the tank's plant parameter);
    ``None`` uses the fixed ``kla``.
    """
    kla_vec = delivered_kla(av, T_eff, signals, model, kla)
    sat_vec = av.sat_vec
    if av.temp_correct and T_eff is not None:
        c_s = _SATURATION_MODELS[av.saturation_model]
        sat_ratio = c_s(T_eff) / c_s(av.ref_T)
        if av.o2_mask is not None and av.stripped:
            # Correct the oxygen saturation only, not a co-stripped gas's.
            sat_vec = sat_vec * (1.0 + av.o2_mask * (sat_ratio - 1.0))
        else:
            sat_vec = sat_vec * sat_ratio
    if av.gases:
        sat_vec, C = _declared_gas_driving(av, sat_vec, C, model, conditions, params)
    return kla_vec * (sat_vec - C)


def _declared_gas_driving(av: AerationVectors, sat_vec, C, model, conditions, params):
    """The saturation vector and the transferable concentrations with each
    declared gas's entries evaluated at the tank's temperature and pH."""
    if conditions is None:
        raise ValueError(
            "Aeration of the model's declared gases needs the tank's conditions "
            "(temperature, pH); pass conditions= and params= to aeration_transfer."
        )
    T, pH = temperature_and_pH(model, C, params, conditions)
    volatile = C
    for entry, p in av.gases:
        sat_vec = sat_vec.at[entry.index].set(saturation(entry, T, p))
        volatile = volatile.at[entry.index].set(
            volatile_concentration(entry, C[entry.index], T, pH)
        )
    return sat_vec, volatile


def clean_water_kla(av: AerationVectors, signals, model, kla=None):
    """The per-species clean-water kLa: the open-loop kLa vector with each
    signal-driven species' entry set to its control signal times its gain
    (oxygen at ``gain``, a co-stripped gas at ``gain * ratio``).

    The one place a controller output becomes a kLa, shared by the RHS transfer
    term (through :func:`delivered_kla`) and the post-solve readers.

    Parameters
    ----------
    av : AerationVectors
        The tank's aeration vectors.
    signals : dict or None
        The control-signal bus; needed only when a kLa is signal-driven.
    model : CompiledModel
        The tank's kinetic model.
    kla : float or jnp.ndarray, optional
        The open-loop oxygen kLa (the tank's ``kla`` plant parameter). ``None``
        (default) uses the fixed ``kla`` of the spec.

    Returns
    -------
    jnp.ndarray
        Clean-water kLa per species, shape ``(n_species,)`` (1/time).

    Raises
    ------
    ValueError
        If a kLa is signal-driven and ``signals`` is ``None``.
    """
    kla_vec = av.kla_shape * (av.kla_default if kla is None else kla)
    if not av.controlled:
        return kla_vec
    if signals is None:
        raise ValueError(
            "Closed-loop aeration needs the control-signal bus, but rhs() "
            "was called without one (signals=None). A controlled reactor must "
            "be solved inside its plant, which supplies the signals "
            f"{sorted({sig for sig, _gain in av.controlled.values()})}; there is "
            "no open-loop kLa to fall back on, so running it this way would "
            "silently leave it unaerated."
        )
    for sp, (signal_name, gain) in av.controlled.items():
        kla_vec = kla_vec.at[model.species_index[sp]].set(signals[signal_name] * gain)
    return kla_vec


def delivered_kla(av: AerationVectors, T_eff, signals, model, kla=None):
    """The per-species process kLa the aeration term applies.

    The clean-water kLa of :func:`clean_water_kla` (fixed, or the control
    signal times its gain) times ``alpha`` and, when the temperature correction
    is on and ``T_eff`` is given, ``kla_theta**(T_eff - ref_T)``. Every mode
    goes through this one product, so a controller's output is corrected
    exactly as a fixed ``kla`` is.

    Parameters
    ----------
    av : AerationVectors
        The tank's aeration vectors.
    T_eff : float or jnp.ndarray or None
        The operating temperature (K); ``None`` skips the temperature factor.
    signals : dict or None
        The control-signal bus; needed only when a kLa is signal-driven.
    model : CompiledModel
        The tank's kinetic model.
    kla : float or jnp.ndarray, optional
        The open-loop oxygen kLa (see :func:`clean_water_kla`).

    Returns
    -------
    jnp.ndarray
        Process kLa per species, shape ``(n_species,)`` (1/time).
    """
    kla_vec = clean_water_kla(av, signals, model, kla) * av.alpha
    if av.temp_correct and T_eff is not None:
        kla_vec = kla_vec * arrhenius_factor(T_eff, av.ref_T, jnp.log(av.kla_theta))
    return kla_vec


def oxygen_saturation_advisories(model: CompiledModel, spec: Aeration | None) -> list[str]:
    """The warning an aeration's ``do_sat`` gets off the ``g/m3`` basis.

    ``do_sat`` is read in the unit of the aerated species, unconverted, while
    its default and the benchmark plants' value (8.0) are ``gO2/m3``. On a model
    whose oxygen is in another mass per volume the message gives the value in
    ``g/m3``, so a reader sees whether it is a saturation; on one whose oxygen
    is not a mass per volume (an amount in moles) it says the value cannot be
    compared with the ``g/m3`` one.

    Parameters
    ----------
    model : CompiledModel
        The aerated unit's model.
    spec : Aeration or None
        The unit's aeration; ``None`` for an unaerated unit.

    Returns
    -------
    list of str
        One message, or none when the unit is unaerated or its oxygen is in
        ``g/m3`` (``mg/L`` and a currency such as ``gO2/m3`` included).
    """
    if spec is None:
        return []
    unit = model.species_units.get(spec.species, "")
    (factor,), unconverted = grams_per_m3_factors(model, [spec.species])
    said = f"aeration do_sat = {spec.do_sat:g} is read in the unit of {spec.species} ({unit!r})"
    if unconverted:
        return [
            f"{said}, which is not a mass per volume, so it cannot be compared with the "
            f"usual 8 gO2/m3; give it in {unit!r}."
        ]
    if factor == 1.0:
        return []
    return [
        f"{said} without conversion, which is {spec.do_sat * factor:g} g/m3; the default "
        f"and the benchmark plants' 8.0 are g/m3 ({8.0 / factor:g} {unit}), so give "
        f"do_sat in {unit!r}."
    ]


class AerationUnit(FlowParameterized):
    """Mixin for a plant unit that aerates through an :class:`Aeration` spec.

    Translates the ``Aeration`` spec into the per-species RHS vectors once and
    exposes the readers the aeration-energy / O2-balance code and the control bus
    use, so a CSTR, an IFAS/MBBR tank and an MBR share one definition instead of
    each re-deriving them. A consumer sets ``self.aeration`` / ``self.model`` /
    ``self.name`` and calls :meth:`_setup_aeration` from its ``__post_init__``.

    Every reader takes the spec from :meth:`_aeration_spec`, its kLa from
    :meth:`_kla` and its operating temperature from :meth:`_aeration_conditions`,
    so a unit that aerates by a schedule rather than one ``Aeration`` (the SBR,
    whose kLa follows its phases and whose kinetics run at a static
    temperature) overrides those three and shares the rest. Such a unit's kLa
    depends on the time: it says so with :attr:`time_phased`, and every
    reader takes the plant time ``t``, which a tank with one kLa ignores.

    An open-loop tank's fixed ``kla`` is a plant parameter, ``"<tank>.kla"``
    (a :class:`~aquakin.plant.flow_setpoint.FlowSetpoint` in the unit's
    flow-parameter block), so steady states, dynamic solves and calibration are
    differentiable with respect to it. Every kLa the unit applies or reports is
    read from ``params`` through :meth:`_kla`; with no parameters it is the
    spec's ``kla``. A signal-driven kLa (closed loop, ``kla_signal``) is not a
    parameter.
    """

    # Declared, not stored: the consuming unit's own fields. The readers take
    # the spec from _aeration_spec, which the SBR (whose own ``aeration`` is an
    # SBRAeration) overrides.
    aeration: Aeration | None
    model: CompiledModel
    name: str
    # Every aerated unit is a KineticUnit, whose rate conditions at the
    # operating temperature the transfer terms read.
    _operating_conditions: Callable[..., tuple]

    def control_loop(self) -> ControlLoop | None:
        """The DO controller a closed-loop ``Aeration`` reads its kLa from
        (:class:`~aquakin.plant.units.ControlLoopSource`), or ``None`` open loop.

        Tanks group by ``controller`` (else each gets its own, named
        ``<tank>_aeration``); the sensor defaults to the tank, and the controller
        runs on the tank's model.
        """
        aer = self._aeration_spec
        if aer is None or not aer.is_closed_loop:
            return None
        assert aer.do_setpoint is not None, "a closed loop has a setpoint"
        cid = aer.controller_id(self.name)
        return ControlLoop(
            kind="aeration",
            controller_id=cid,
            controller_name=aer.controller
            if aer.controller is not None
            else f"{self.name}_aeration",
            requested_sensor=aer.sensor,
            sensor=aer.sensor if aer.sensor is not None else self.name,
            settings=PILoopSettings(
                measured_species=aer.species,
                setpoint=aer.do_setpoint,
                Kp=day_value(aer, "Kp"),
                Ti=day_value(aer, "Ti"),
                Tt=day_value(aer, "Tt"),
                offset=day_value(aer, "kla_offset"),
                out_min=aer.kla_min,
                out_max=day_value(aer, "kla_max"),
            ),
            signal_name=_aeration_signal_name(cid),
            model=self.model,
            tap_first_port=True,
        )

    def units_advisories(self, time_unit: str | None) -> list[str]:
        """Report ``do_sat`` when the aerated species is not in ``g/m3``
        (:class:`~aquakin.plant.units.UnitsAdvisoryUnit`); see
        :func:`oxygen_saturation_advisories`. ``time_unit`` is not read: the
        saturation is a concentration."""
        return oxygen_saturation_advisories(self.model, self._aeration_spec)

    def _setup_aeration(self) -> None:
        """Build the aeration vectors (:attr:`_av`) now, so a spec the model
        cannot take is refused at construction. Call from ``__post_init__``
        once ``aeration`` / ``model`` / ``name`` are set."""
        _ = self._av

    @property
    def _av(self) -> AerationVectors:
        """The per-species aeration vectors (fixed-kLa / saturation, the
        closed-loop signal map, the temperature-correction config) of the live
        spec, rebuilt when the unit's aeration, ``model`` or ``name`` is edited
        (:func:`~aquakin.plant.derived.derived`)."""
        spec = self._aeration_spec
        return derived(
            self,
            "_av_memo",
            (spec, self.model, self.name),
            lambda: build_aeration_vectors(spec, self.model, self.name),
        )

    @property
    def _aeration_spec(self) -> Aeration | None:
        """The ``Aeration`` the readers apply: the unit's ``aeration`` setting
        (``None`` for an unaerated tank)."""
        return self.aeration

    def settings_at(self, values: Mapping[str, float]) -> dict[str, object]:
        """The ``aeration`` parameters (``kla``, ``alpha``, ``beta``, ``do_sat``)
        put in the tank's spec, with the unit's own settings."""
        spec = self.aeration
        inside = {k: v for k, v in values.items() if k in self._aeration_setpoints()}
        aeration = {} if spec is None or not inside else {"aeration": replace(spec, **inside)}
        return {**super().settings_at(values), **aeration}

    @property
    def _open_loop(self) -> bool:
        """Whether the tank is aerated at a fixed (open-loop) ``kla``."""
        spec = self._aeration_spec
        return spec is not None and not spec.reads_signal

    def _setpoint_values(self) -> dict[str, float | str]:
        """The aeration's parameters (:meth:`_aeration_setpoints`) first, then
        the unit's own."""
        return {**self._aeration_setpoints(), **super()._setpoint_values()}

    def _aeration_setpoints(self) -> dict[str, float | str]:
        """The aeration's parameters: the open-loop ``kla`` (none when the kLa
        is signal-driven), then ``alpha``, ``beta`` and ``do_sat`` in every mode;
        none for an unaerated tank."""
        spec = self._aeration_spec
        if spec is None:
            return {}
        kla = {"kla": self._av.kla_default} if self._open_loop else {}
        factors = {k: getattr(spec, k) for k in ("alpha", "beta", "do_sat")}
        return {**kla, **factors}

    def _vectors(self, params) -> AerationVectors:
        """The aeration vectors at the unit's parameter vector ``params`` (its own
        settings when ``None``): ``alpha``, and the oxygen saturation
        ``do_sat * beta * pressure_factor``, from the tank's parameters."""
        spec = self._aeration_spec
        if spec is None:
            return self._av
        return vectors_at_parameters(
            self._av,
            self._setting("do_sat", params),
            self._setting("beta", params),
            self._setting("alpha", params),
            spec.pressure_factor,
        )

    def _kla(self, params, t=None):
        """The open-loop oxygen kLa: the tank's ``kla`` parameter from its slice
        of ``params``, the spec's ``kla`` when ``params`` is ``None`` or carries no
        parameter block, and ``None`` when the kLa is not open loop. The plant
        time ``t`` is unused: the tank has one kLa."""
        return self._setting("kla", params) if self._open_loop else None

    @property
    def time_phased(self) -> bool:
        """Whether the aeration and the mixing follow a schedule in plant time
        (an SBR's phases), so the kLa depends on ``t`` and not only on the
        control signals and parameters, and the tank may be left unstirred.
        False: the tank has one kLa, or its controller's, and is always mixed."""
        return False

    def mechanically_mixed(self, t) -> jnp.ndarray:
        """1 where the tank is stirred while it is not aerated, 0 where it is
        left quiescent, at plant time ``t``: the mixing-energy weight. 1: the
        tank is always mixed.

        Parameters
        ----------
        t : float or jnp.ndarray
            Plant time (unused: the tank is always mixed).

        Returns
        -------
        jnp.ndarray
            Scalar, 0 or 1.
        """
        return jnp.asarray(1.0)

    def _aeration_conditions(self, inputs: dict, signals: dict | None, params):
        """``(conditions, T)``: the rate conditions and the temperature the
        aeration term is corrected at, the unit's operating conditions
        (``KineticUnit._operating_conditions``)."""
        return self._operating_conditions(inputs, signals, params)

    def aeration_term(self, C, inputs: dict, params, signals: dict | None, t=None):
        """The aeration mass-transfer term ``dC/dt`` the unit's ``rhs`` adds,
        at the operating conditions the inputs and signals give.

        Parameters
        ----------
        C : jnp.ndarray
            The aerated liquid's concentrations, shape ``(n_species,)``.
        inputs : dict[str, Stream]
            The unit's input streams.
        params : jnp.ndarray
            The model's parameter vector.
        signals : dict or None
            The control-signal bus.
        t : float or jnp.ndarray, optional
            The plant time, which sets the kLa of a unit whose kLa varies in
            time (:attr:`time_phased`); unused otherwise.

        Returns
        -------
        jnp.ndarray
            Shape ``(n_species,)``, per the plant's time unit.
        """
        conditions, T_op = self._aeration_conditions(inputs, signals, params)
        return aeration_transfer(
            self._vectors(params),
            C,
            T_op,
            signals,
            self.model,
            conditions,
            params,
            self._kla(params, t),
        )

    @property
    def required_signals(self) -> tuple[str, ...]:
        """Control-signal names this unit reads from the bus in ``rhs`` (the
        closed-loop aeration signal, if any). The plant validates these are
        published -- by the controller it auto-wires from the ``Aeration`` spec --
        before solving."""
        # A co-stripped gas under closed loop reads the same signal as oxygen,
        # so de-duplicate (order kept).
        return tuple(dict.fromkeys(sig for sig, _gain in self._av.controlled.values()))

    @property
    def stripped_gases(self) -> dict:
        """The gases co-stripped with oxygen, ``{species: kLa_gas / kLa_O2}``
        (empty when the tank strips none)."""
        return dict(self._av.stripped)

    @property
    def saturation_vector(self) -> jnp.ndarray:
        """Per-species saturation of the aeration term, shape ``(n_species,)``:
        the oxygen ``do_sat`` (with ``beta`` and ``pressure_factor`` folded in)
        and each stripped gas's saturation; zero elsewhere. Not temperature
        corrected."""
        return self._av.sat_vec

    def kla_vector(
        self, signals: dict | None = None, *, process_water: bool = False, params=None, t=None
    ) -> jnp.ndarray:
        """Per-species mass-transfer coefficient, shape ``(n_species,)``.

        By default the **clean-water** kLa: the fixed ``kla`` on the aerated
        species, or the control signal times its gain when the kLa is
        signal-driven, and that times the transfer ratio on each stripped gas.
        It is the kLa the blowers produce and a controller manipulates, so the
        aeration-energy and blower-airflow formulas read it (a fouled tank,
        ``alpha < 1``, needs more of it to hold the same oxygen). With
        ``process_water=True`` it is that times ``alpha``: the kLa in process
        water at the reference temperature. Neither applies the
        ``kla_theta`` temperature factor, which needs the operating temperature;
        :meth:`oxygen_transfer` gives the transfer the solve applied, every
        correction included.

        Parameters
        ----------
        signals : dict, optional
            The control-signal bus at the time of interest
            (:meth:`Plant.signals_at`). Needed only when the kLa is
            signal-driven; ``None`` otherwise.
        process_water : bool
            Multiply by ``alpha`` (default ``False``).
        params : jnp.ndarray, optional
            The unit's parameter vector, which holds the open-loop ``kla`` and
            ``alpha`` parameters. ``None`` (default) reads the spec's.
        t : float or jnp.ndarray, optional
            The plant time, needed only when the kLa varies in time
            (:attr:`time_phased`).

        Returns
        -------
        jnp.ndarray
            kLa per species (1/time), zero for species aeration does not touch.

        Raises
        ------
        ValueError
            If the kLa is signal-driven and ``signals`` is ``None``.
        """
        if self._av.controlled and signals is None:
            raise ValueError(
                f"'{self.name}' is under closed-loop aeration control, so its kLa "
                "is the controller signal; pass the signal bus (plant.signals_at)."
            )
        kla = clean_water_kla(self._av, signals, self.model, self._kla(params, t))
        return kla * self._vectors(params).alpha if process_water else kla

    def oxygen_kla(
        self, signals: dict | None = None, *, process_water: bool = False, params=None, t=None
    ):
        """The tank's oxygen kLa: the entry of :meth:`kla_vector` for the
        aerated species named by ``aeration.species`` (``"SO"`` in ASM1,
        ``"SO2"`` in ASM3-based models), or 0 for an unaerated tank.

        Parameters
        ----------
        signals : dict, optional
            The control-signal bus, needed only when the kLa is signal-driven
            (see :meth:`kla_vector`).
        process_water : bool
            The process-water kLa (times ``alpha``) instead of the clean-water
            one (default ``False``; see :meth:`kla_vector`).
        params : jnp.ndarray, optional
            The unit's parameter vector (see :meth:`kla_vector`).
        t : float or jnp.ndarray, optional
            The plant time, needed only when the kLa varies in time
            (:attr:`time_phased`).

        Returns
        -------
        jnp.ndarray
            Scalar oxygen kLa (1/time).
        """
        spec = self._aeration_spec
        if spec is None:
            return jnp.asarray(0.0)
        kla = self.kla_vector(signals, process_water=process_water, params=params, t=t)
        return kla[self.model.species_index[spec.species]]

    @property
    def kla_temperature_corrected(self) -> bool:
        """Whether the delivered kLa carries the ``kla_theta`` temperature
        factor (``Aeration(temperature_correction=True)``), so that it depends on
        the operating temperature and not only on the control signals."""
        return self._av.temp_correct

    def delivered_oxygen_kla(self, inputs: dict, signals: dict | None, params=None, t=None):
        """The tank's oxygen kLa as its aeration term applies it: the
        clean-water kLa times ``alpha`` and, with the temperature correction on,
        ``kla_theta**(T - ref_T)`` at the operating temperature the inputs and
        signals give (:func:`delivered_kla`); 0 for an unaerated tank.

        Parameters
        ----------
        inputs : dict[str, Stream]
            The unit's input streams, which set its operating temperature.
        signals : dict or None
            The control-signal bus, needed only when the kLa is signal-driven.
        params : jnp.ndarray, optional
            The unit's parameter vector (see :meth:`kla_vector`).
        t : float or jnp.ndarray, optional
            The plant time, needed only when the kLa varies in time
            (:attr:`time_phased`).

        Returns
        -------
        jnp.ndarray
            Scalar process oxygen kLa (1/time).
        """
        spec = self._aeration_spec
        if spec is None:
            return jnp.asarray(0.0)
        _conditions, T_op = self._aeration_conditions(inputs, signals, params)
        kla = delivered_kla(self._vectors(params), T_op, signals, self.model, self._kla(params, t))
        return kla[self.model.species_index[spec.species]]

    def oxygen_transfer(
        self,
        t,
        state: jnp.ndarray,
        inputs: dict,
        params: jnp.ndarray,
        signals: dict | None,
    ):
        """The aeration transfer the mass balance integrates
        (:class:`~aquakin.plant.units.OxygenTransferUnit`): :meth:`aeration_term`,
        as the unit's ``rhs`` adds it, split into the oxygen and the other gases.

        Parameters
        ----------
        t : float or jnp.ndarray
            Plant time, which sets the kLa of a unit whose kLa varies in time.
        state : jnp.ndarray
            The unit's state; its leading ``n_species`` entries are the
            concentrations aeration acts on.
        inputs : dict[str, Stream]
            The unit's input streams, which set its operating temperature.
        params : jnp.ndarray
            The unit's parameter vector.
        signals : dict or None
            The control-signal bus, needed only under closed-loop control.

        Returns
        -------
        oxygen, stripped : jnp.ndarray
            Per-species transfer rate per unit volume, shape ``(n_species,)``:
            on the aerated oxygen species only, and on the co-stripped gases
            only. Both are zero for an unaerated tank.
        """
        n = self.model.n_species
        spec = self._aeration_spec
        if spec is None:
            return jnp.zeros((n,)), jnp.zeros((n,))
        transfer = self.aeration_term(state[:n], inputs, params, signals, t)
        o2_mask = jnp.zeros((n,)).at[self.model.species_index[spec.species]].set(1.0)
        return transfer * o2_mask, transfer * (1.0 - o2_mask)


@dataclass
class CSTRUnit(
    DeclaredStateUnit, StateOutletsUnit, AdjustableTemperatureUnit, AerationUnit, CouplingAware
):
    """A single continuous-flow stirred tank with kinetics + aeration.

    Parameters
    ----------
    name : str
        Unit identifier.
    model : CompiledModel
        Kinetic model whose rate functions provide the chemistry term.
    volume : float
        Tank liquid volume (m³).
    input_port_names : list[str]
        Names of the incoming-stream ports. Multiple inflows are summed
        (treated as a built-in mixer) before the mass balance.
    conditions : dict[str, float]
        Spatially-uniform condition values (e.g. ``{"T": 293.15}``). One
        value per condition declared by the model.
    aeration : Aeration, optional
        How the tank is aerated. ``None`` (default) is an anoxic/anaerobic tank
        (no aeration). ``Aeration(kla=120)`` is open-loop aeration at a fixed
        mass-transfer coefficient; ``Aeration(do_setpoint=2.0)`` is closed-loop
        dissolved-oxygen control, for which the plant auto-wires a PI controller
        on this tank's kLa (see :class:`Aeration`).
    output_port : str
        Name of the single output port.

    Other Parameters
    ----------------
    size_parameters : bool
        Make ``volume`` the plant parameter ``"<unit>.volume"``, for a design
        study that sizes the tank (default ``False``: a fixed size).
    """

    name: str
    model: CompiledModel
    volume: float
    input_port_names: list[str]
    conditions: dict[str, float] = field(default_factory=dict)
    aeration: Aeration | None = None
    output_port: str = "out"
    size_parameters: bool = field(default=False, metadata={"written_when_set": True})

    def __post_init__(self) -> None:
        check_positive(self.name, "volume", self.volume)
        self._init_conditions(self.conditions)
        # Translate the Aeration spec into the per-species RHS vectors (the
        # fixed-kLa / saturation vectors, the closed-loop signal map, and the
        # temperature-correction config) -- the AerationUnit mixin, shared with
        # the IFAS and MBR units.
        self._setup_aeration()

    def state_layout(self) -> StateLayout:
        """The declared state layout: the species concentrations in the tank's
        liquid."""
        return StateLayout.of(species_block(self.model))

    def compartment_volumes(self, state: jnp.ndarray, params) -> dict:
        """The tank's liquid volume (m³), its ``volume`` setting."""
        return {"liquid": self.volume_at(params)}

    @property
    def input_ports(self) -> list[str]:
        return list(self.input_port_names)

    @property
    def output_ports(self) -> list[str]:
        return [self.output_port]

    def initial_state(self) -> jnp.ndarray:
        return self.model.default_concentrations()

    def coupling_pattern(self):
        """Structural Jacobian sparsity.

        ``self`` is the reaction kinetics' coupling from the rate AST (a saturated
        Monod term is numerically invisible at any single state, so the syntactic
        dependency is needed, not a probe). ``inlet`` is the convective dilution
        ``(Q/V)(C_in - C)``, which couples each species' derivative to its own
        inlet concentration only -- the identity.
        """
        import numpy as np

        from aquakin.integrate.colored_jacobian import structural_sparsity_pattern
        from aquakin.plant.coupling import CouplingPattern

        n = self.model.n_species
        return CouplingPattern(
            self_pattern=structural_sparsity_pattern(self.model),
            inlet_pattern=np.eye(n, dtype=bool),
        )

    def compute_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict[str, Stream]:
        # Total inflow Q. The outflow equals the total inflow (constant
        # volume assumption; no accumulation of water).
        Q_total = jnp.zeros(())
        for name in self.input_port_names:
            Q_total = Q_total + inputs[name].Q
        return {
            self.output_port: Stream(
                Q=Q_total,
                C=state,
                model=self.model,
                scalars=mixed_scalars(inputs, self.input_port_names),
            )
        }

    def flow_outputs(self, input_flows: dict, params: jnp.ndarray, ctx=None) -> dict:
        """Outflow equals total inflow (constant-volume reactor)."""
        Q_total = jnp.zeros(())
        for name in self.input_port_names:
            Q_total = Q_total + input_flows[name]
        return {self.output_port: Q_total}

    def rhs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> jnp.ndarray:
        # Mix inflows (Q-weighted).
        Q_total = jnp.zeros(())
        mass_total = jnp.zeros((self.model.n_species,))
        for name in self.input_port_names:
            s = inputs[name]
            Q_total = Q_total + s.Q
            mass_total = mass_total + s.Q * s.C
        C_in = mass_total / (Q_total + 1e-12)

        # Convection.
        convection = (Q_total / self._size("volume", params)) * (C_in - state)

        # Chemistry at the operating temperature (the plant-supplied lagged tank
        # temperature, else the flow-weighted inlet, else the static condition),
        # through the canonical dCdt. Convection and aeration are added on top,
        # unlimited (the reaction term is the only one the limiter guards).
        conditions = self._reaction_conditions(inputs, signals, params)
        chemistry = self._reaction(state, params, conditions)
        # Aeration (mass transfer) at the process kLa (fixed or from its control
        # signal, times alpha and the optional temperature factor), with the
        # optional driving-force correction at the same temperature.
        aeration = self.aeration_term(state, inputs, params, signals)

        return convection + chemistry + aeration
