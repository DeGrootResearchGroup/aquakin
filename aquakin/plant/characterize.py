"""Influent characterization: lab / SCADA measurements -> ASM1 state vector.

A municipal influent is measured as aggregates -- total COD, TKN, ammonia,
alkalinity, and (if available) filtered / flocculated COD -- not as the 13
ASM1 state variables an `InfluentSeries` needs. :func:`characterize_influent`
and the lower-level :func:`fractionate` split those aggregates into ASM1 states,
following the SUMO Sumo1 raw-influent fractionation reduced to ASM1.

The COD is split first by filtration, then by biodegradability:

- **soluble** ``SCOD`` (flocculated filtered), **colloidal** ``CCOD`` (filtered
  minus flocculated), **particulate** (total minus filtered);
- soluble -> unbiodegradable ``SU`` + biodegradable ``SB`` (incl. VFA); colloidal
  -> ``CU`` + ``CB``; particulate -> unbiodegradable ``XU``, heterotrophs
  ``XOHO``, endogenous products ``XE``, and biodegradable ``XB`` (the remainder).

Reduced to ASM1 (colloidal behaves as slowly-hydrolysed particulate):

    SI   = SU                 # soluble unbiodegradable
    SS   = SB                 # soluble biodegradable (incl. VFA)
    XI   = CU + XU            # colloidal + particulate unbiodegradable
    XS   = CB + XB            # colloidal + particulate biodegradable
    XB_H = XOHO               # ordinary heterotrophs
    XP   = XE                 # endogenous products
    XB_A = 0                  # autotrophs ~ 0 in raw influent

A measured ``filtered_cod`` / ``flocculated_filtered_cod`` /
``soluble_inert_cod`` drives the corresponding split; absent, the SUMO default
fraction is used. Nitrogen: ``SNH`` from ammonia (or ``f_snh*TKN``); ``SND`` from
the soluble-biodegradable N content; ``XND`` as the TKN-balance remainder after
the nitrogen of the heterotrophs, the endogenous products and the inert
particulates (``XI``), each at the model's own composition when characterized
for a model (ASM1's ``i_XB`` / ``i_XP``), so the TKN the library derives from
the states is the measured one. Alkalinity (mg CaCO3/L) converts to ASM1's
``SALK`` (mol charge / m3) by dividing by 50. The fraction defaults are the SUMO
Sumo1 raw-influent tool's.

All splits are plain arithmetic, so :func:`fractionate` works element-wise on
scalars *or* arrays -- the per-row path :func:`read_influent_csv` uses to map an
aggregate-measurement CSV (a COD / TKN time series) to ASM1 states on load.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from aquakin.core.hints import did_you_mean
from aquakin.integrate._common import native_units_per_day
from aquakin.plant.influent import record_lab
from aquakin.utils.units import conversion_factor
from aquakin.utils.user_frames import USER_CALL_SKIP

# The ASM1 state names this module produces (the 13 ASM1 species).
ASM1_STATES = (
    "SI",
    "SS",
    "XI",
    "XS",
    "XB_H",
    "XB_A",
    "XP",
    "SO",
    "SNO",
    "SNH",
    "SND",
    "XND",
    "SALK",
)


#: The measurements a laboratory reports, as an influent's ``lab:`` names them
#: (each a keyword of :func:`fractionate`), with the unit each is given in.
LAB_MEASUREMENTS = {
    "total_cod": "g COD/m3",
    "tkn": "g N/m3",
    "ammonia": "g N/m3",
    "nox": "g N/m3",
    "alkalinity": "mg CaCO3/L",
    "filtered_cod": "g COD/m3",
    "flocculated_filtered_cod": "g COD/m3",
    "soluble_inert_cod": "g COD/m3",
}

#: The measurements a characterization cannot do without.
REQUIRED_LAB = ("total_cod", "tkn")


@dataclass(frozen=True)
class InfluentFractions:
    """Fractionation parameters for :func:`characterize_influent` / :func:`fractionate`.

    Defaults are the SUMO Sumo1 raw-influent tool's municipal values; the
    nitrogen-balance contents ``iN_xb`` / ``iN_xp`` / ``iN_xi`` are ASM1's
    ``i_XB`` / ``i_XP`` / ``i_XP``. Characterizing for a model
    (:func:`characterize_lab`, :func:`characterize_influent`) replaces the
    nitrogen contents not overridden with the model's own composition.

    Parameters
    ----------
    f_sccod : float
        Filtered COD (1.5 um, incl. colloids) as a fraction of total COD. Used
        only when ``filtered_cod`` is not measured.
    f_scod : float
        Flocculated-filtered (truly soluble) COD as a fraction of total COD.
        Used only when ``flocculated_filtered_cod`` is not measured.
    f_su : float
        Soluble unbiodegradable COD as a fraction of filtered COD. Used only
        when ``soluble_inert_cod`` is not measured.
    f_xu : float
        Particulate unbiodegradable COD as a fraction of total COD.
    f_oho : float
        Heterotroph biomass COD as a fraction of total COD.
    f_xe : float
        Endogenous-product COD as a fraction of the heterotroph COD.
    f_cu : float
        Colloidal unbiodegradable COD as a fraction of colloidal COD.
    f_snh : float
        Ammonia as a fraction of TKN. Used only when ``ammonia`` is not measured.
    iN_sb : float
        Nitrogen content of soluble biodegradable substrate (g N / g COD), used
        to set ``SND``.
    iN_xb, iN_xp : float
        Nitrogen content of biomass / endogenous products (g N / g COD), ASM1's
        ``i_XB`` / ``i_XP``; used to close the TKN balance onto ``XND``.
    iN_xi : float
        Nitrogen content of inert particulates ``XI`` (g N / g COD), ASM1's
        ``i_XP``; also used to close the TKN balance onto ``XND``.
    caco3_eq : float
        g CaCO3 per equivalent: ``SALK [mol/m3] = alkalinity [mg CaCO3/L] / caco3_eq``.
    """

    f_sccod: float = 0.405
    f_scod: float = 0.202
    f_su: float = 0.118
    f_xu: float = 0.14
    f_oho: float = 0.05
    f_xe: float = 0.20
    f_cu: float = 0.20
    f_snh: float = 0.70
    iN_sb: float = 0.04
    iN_xb: float = 0.086
    iN_xp: float = 0.06
    caco3_eq: float = 50.0
    default_alkalinity_mol: float = 7.0  # SALK when alkalinity is not supplied
    # Last, so that a call by position written before it existed means the same.
    iN_xi: float = 0.06


def fractionate(
    *,
    total_cod,
    tkn,
    ammonia=None,
    nox=0.0,
    alkalinity=None,
    filtered_cod=None,
    flocculated_filtered_cod=None,
    soluble_inert_cod=None,
    fractions: InfluentFractions = InfluentFractions(),
) -> dict:
    """Split influent aggregate measurements into ASM1 state values.

    Every argument may be a scalar or a same-shaped array (the array path is how
    a measurement time series is fractionated per row). Returns a mapping of ASM1
    state name -> value (same scalar/array shape), suitable for
    ``model.influent(...)`` or assembling an :class:`InfluentSeries`. See the
    module docstring for the scheme.

    Parameters
    ----------
    total_cod, tkn : float or array
        Total COD (g COD/m3) and total Kjeldahl nitrogen (g N/m3). Required.
    ammonia, nox, alkalinity : float or array, optional
        Ammonia (g N/m3; else ``f_snh*tkn``), nitrate+nitrite (g N/m3; default 0
        -> ``SNO``), and alkalinity (mg CaCO3/L -> ``SALK``; else a default).
    filtered_cod, flocculated_filtered_cod, soluble_inert_cod : float or array, optional
        Measured COD sub-fractions (g COD/m3). When given they drive the split;
        when absent the corresponding default fraction is used.
    fractions : InfluentFractions
        The fraction parameters (SUMO Sumo1 defaults).

    Raises
    ------
    ValueError
        If ``ammonia`` exceeds ``tkn`` (TKN includes ammonia), ``filtered_cod``
        exceeds ``total_cod``, or ``flocculated_filtered_cod`` exceeds
        ``filtered_cod``, by more than 1 % (within it the smaller is taken).

    Warns
    -----
    UserWarning
        If ``flocculated_filtered_cod`` is not given and its default is above
        ``filtered_cod``, which is then taken for it.
        If the COD fractionation does not close -- a COD fraction clamped
        negative (unusual ``filtered_cod`` / ``flocculated_filtered_cod``), so
        the ASM1 COD states sum to more than ``total_cod``. Or if the TKN
        balance does not close -- the organic nitrogen left for ``XND`` is
        negative and clamped to 0, so the states carry more nitrogen than
        ``tkn``.
    """
    f = fractions

    # TKN includes ammonia, so ammonia > TKN is an inconsistent measurement that
    # would force the organic-N pools negative; reject it rather than clamp.
    if ammonia is not None and np.any(np.asarray(ammonia) > np.asarray(tkn)):
        raise ValueError("ammonia exceeds tkn (TKN includes ammonia); check the measurements.")

    sccod = f.f_sccod * total_cod
    if filtered_cod is not None:
        sccod = _part_of(filtered_cod, total_cod, "filtered_cod", "total_cod")
    scod = f.f_scod * total_cod
    if flocculated_filtered_cod is not None:
        scod = _part_of(flocculated_filtered_cod, sccod, "flocculated_filtered_cod", "filtered_cod")
    elif np.any(np.asarray(scod) > np.asarray(sccod)):
        warnings.warn(
            f"flocculated_filtered_cod was not given, and its default, {f.f_scod:g} of total_cod, "
            "is above filtered_cod: it is taken as filtered_cod, so the influent has no colloidal "
            "COD. Give the measured value if you have it.",
            stacklevel=2,
            skip_file_prefixes=USER_CALL_SKIP,
        )
        scod = np.minimum(scod, sccod)
    ccod = sccod - scod  # colloidal COD
    pcod = total_cod - sccod  # particulate COD

    su = soluble_inert_cod if soluble_inert_cod is not None else f.f_su * sccod
    sb = scod - su  # soluble biodegradable (incl. VFA)
    cu = f.f_cu * ccod
    cb = ccod - cu  # colloidal biodegradable
    xu = f.f_xu * total_cod
    oho = f.f_oho * total_cod
    xe = f.f_xe * oho
    xb = pcod - xu - oho - xe  # particulate biodegradable

    SI = np.maximum(su, 0.0)
    SS = np.maximum(sb, 0.0)
    XI = np.maximum(cu + xu, 0.0)
    XS = np.maximum(cb + xb, 0.0)
    XB_H = np.maximum(oho, 0.0)
    XP = np.maximum(xe, 0.0)

    # The six COD states partition total_cod exactly (sum == total_cod) when no
    # fraction is negative. A negative fraction clamped to 0 (unusual filtered /
    # flocculated splits) ADDS COD, so the partition no longer closes -- warn
    # rather than silently return a non-conserving influent.
    cod_sum = SI + SS + XI + XS + XB_H + XP
    if np.any(np.asarray(cod_sum) > np.asarray(total_cod) * (1.0 + 1e-6) + 1e-9):
        warnings.warn(
            "Influent COD fractionation does not close: a COD fraction clamped "
            "negative (check filtered_cod / flocculated_filtered_cod), so the "
            "ASM1 COD states sum to more than total_cod.",
            stacklevel=2,
        )

    SNH = ammonia if ammonia is not None else f.f_snh * tkn
    SNO = nox
    SND = np.maximum(f.iN_sb * SS, 0.0)  # soluble biodegradable organic N
    # particulate biodegradable organic N closes the TKN balance: TKN excludes
    # nitrate, and ASM1 carries biomass, product and inert N via i_XB / i_XP.
    xnd = tkn - SNH - SND - f.iN_xb * XB_H - f.iN_xp * XP - f.iN_xi * XI
    if np.any(np.asarray(xnd) < -1e-9 * (1.0 + np.abs(np.asarray(tkn)))):
        warnings.warn(
            "Influent TKN fractionation does not close: the organic nitrogen "
            "left for XND is negative and clamped to 0 (ammonia, soluble organic "
            "N and the biomass / inert nitrogen exceed tkn), so the ASM1 "
            "nitrogen states sum to more than tkn.",
            stacklevel=2,
        )
    XND = np.maximum(xnd, 0.0)

    SALK = (
        alkalinity / f.caco3_eq
        if alkalinity is not None
        else _broadcast_like(f.default_alkalinity_mol, total_cod)
    )

    zero = _broadcast_like(0.0, total_cod)
    return {
        "SI": SI,
        "SS": SS,
        "XI": XI,
        "XS": XS,
        "XB_H": XB_H,
        "XB_A": zero,
        "XP": XP,
        "SO": zero,
        "SNO": _broadcast_like(SNO, total_cod),
        "SNH": SNH,
        "SND": SND,
        "XND": XND,
        "SALK": SALK,
    }


#: How far a measured part may be above the whole, as a fraction of it: laboratory rounding.
_LAB_ROUNDING = 0.01


def _part_of(part, whole, part_name: str, whole_name: str):
    """A filtered COD, taken as the COD it was filtered from where it is above it by
    laboratory rounding, and refused above that, naming the first row."""
    parts, wholes = np.broadcast_arrays(np.asarray(part, float), np.asarray(whole, float))
    above = np.flatnonzero(np.ravel(parts > wholes * (1.0 + _LAB_ROUNDING)))
    if above.size:
        i = above[0]
        where = f" (row {i + 1})" if parts.ndim else ""
        raise ValueError(
            f"{part_name} {np.ravel(parts)[i]:g} is above {whole_name} "
            f"{np.ravel(wholes)[i]:g}{where}, which it is a part of."
        )
    return np.minimum(part, whole)


def _broadcast_like(value, ref):
    """Return ``value`` shaped like ``ref`` (a scalar stays a float; an array
    reference makes a constant column), so every state in the returned mapping
    has matching shape."""
    if np.ndim(ref) == 0:
        return float(value) if np.ndim(value) == 0 else value
    return np.full(np.shape(ref), value) if np.ndim(value) == 0 else value


def characterize_influent(
    model,
    *,
    flow,
    total_cod,
    tkn,
    ammonia=None,
    nox=0.0,
    alkalinity=None,
    filtered_cod=None,
    flocculated_filtered_cod=None,
    soluble_inert_cod=None,
    fractions: InfluentFractions = InfluentFractions(),
    T=None,
):
    """Build a constant :class:`InfluentSeries` from influent measurements.

    Fractionates the measured aggregates into ASM1 states (see :func:`fractionate`
    and the module docstring) and returns a constant-in-time influent at flow
    ``flow``. The model must declare the ASM1 states.

    Parameters
    ----------
    model : CompiledModel
        An ASM1 (or ASM1-state-compatible) model.
    flow : float
        Volumetric flow (m3/d, whatever the model's time unit: the series holds
        it on that unit, as every influent does).
    total_cod, tkn, ammonia, nox, alkalinity, filtered_cod, flocculated_filtered_cod, soluble_inert_cod, fractions :
        Passed to :func:`fractionate`.
    T : float, optional
        Influent temperature (Kelvin), carried onto the series.

    Returns
    -------
    InfluentSeries

    Examples
    --------
    >>> net = aquakin.load_model("asm1")
    >>> inf = characterize_influent(net, flow=24000.0, total_cod=420.0,
    ...                             tkn=34.4, ammonia=24.0, alkalinity=330.0)
    """
    given = {
        "total_cod": total_cod,
        "tkn": tkn,
        "ammonia": ammonia,
        "nox": None if nox == 0.0 else nox,  # 0 is fractionate's own default
        "alkalinity": alkalinity,
        "filtered_cod": filtered_cod,
        "flocculated_filtered_cod": flocculated_filtered_cod,
        "soluble_inert_cod": soluble_inert_cod,
    }
    record = LabRecord(
        lab={k: float(v) for k, v in given.items() if v is not None},
        fractions=fraction_overrides(fractions),
    )
    feed = model.influent(
        characterize_lab(model, record.lab, record.fractions),
        Q=float(flow) / native_units_per_day(model.time_unit),
        T=T,
        base="zero",
    )
    return record_lab(feed, record)


@dataclass(frozen=True)
class LabRecord:
    """What an influent was characterized from, recorded on it so a flowsheet
    spec stores the measurements rather than the states derived from them.

    Attributes
    ----------
    lab : dict
        The measurements by :data:`LAB_MEASUREMENTS` name.
    fractions : dict
        The :class:`InfluentFractions` values that differ from the defaults.
    """

    lab: dict
    fractions: dict


def fraction_overrides(fractions: InfluentFractions) -> dict:
    """The fields of ``fractions`` that differ from :class:`InfluentFractions`' defaults.

    Parameters
    ----------
    fractions : InfluentFractions
        The fractions a characterization used.

    Returns
    -------
    dict
        Each changed field and its value.
    """
    default = InfluentFractions()
    return {
        f.name: float(getattr(fractions, f.name))
        for f in dataclasses.fields(InfluentFractions)
        if getattr(fractions, f.name) != getattr(default, f.name)
    }


def lab_fractions(overrides: Mapping[str, float] | None = None) -> InfluentFractions:
    """:class:`InfluentFractions` with some of its defaults replaced.

    Parameters
    ----------
    overrides : mapping, optional
        Field name -> value; the fields not named keep their defaults.

    Returns
    -------
    InfluentFractions

    Raises
    ------
    ValueError
        If a name is not a field of :class:`InfluentFractions`.
    """
    names = [f.name for f in dataclasses.fields(InfluentFractions)]
    for name in overrides or {}:
        if name not in names:
            raise ValueError(
                f"fractions: {name!r} is not a fraction.{did_you_mean(name, names)} "
                f"The fractions are {', '.join(names)}"
            )
    return dataclasses.replace(
        InfluentFractions(), **{k: float(v) for k, v in (overrides or {}).items()}
    )


#: The fractions that are a species' nitrogen content, and that species.
NITROGEN_CONTENTS = {"iN_xb": "XB_H", "iN_xp": "XP", "iN_xi": "XI"}


def model_fractions(model, overrides: Mapping[str, float] | None = None) -> InfluentFractions:
    """:class:`InfluentFractions` for characterizing an influent of ``model``.

    The nitrogen contents the TKN balance closes with (:data:`NITROGEN_CONTENTS`)
    are read from the model's own composition, so the states' nitrogen, summed
    as the mass balance and ``derived_TKN`` sum it, is the measured TKN. A
    content named in ``overrides`` is kept, as is the default of one the
    composition does not give.

    Parameters
    ----------
    model : CompiledModel
        The model the influent is for.
    overrides : mapping, optional
        Field name -> value, as :func:`lab_fractions` takes them.

    Returns
    -------
    InfluentFractions

    Raises
    ------
    ValueError
        If a name in ``overrides`` is not a field of :class:`InfluentFractions`.
    """
    given = dict(overrides or {})
    composition = model.composition()
    for name, species in NITROGEN_CONTENTS.items():
        content = composition.get(species, {})
        if name not in given and "N" in content:
            given[name] = content["N"]
    return lab_fractions(given)


def characterize_lab(
    model, lab: Mapping[str, float], fractions: Mapping[str, float] | None = None
) -> dict[str, float]:
    """The ASM1 states of an influent from its laboratory measurements.

    The one reading of a flowsheet influent's ``lab:`` and ``fractions:``, which
    :func:`characterize_influent` and the AI assistant's preview share.

    Parameters
    ----------
    model : CompiledModel
        A model with the ASM1 state variables.
    lab : mapping
        Measurements by :data:`LAB_MEASUREMENTS` name, in the units it gives;
        ``total_cod`` and ``tkn`` are required.
    fractions : mapping, optional
        :class:`InfluentFractions` values that replace the defaults.

    Returns
    -------
    dict
        ASM1 state name -> concentration in the model's units: the split is
        made in g/m3 (``SALK`` in mol/m3) and converted to each state's
        declared unit, so a model in ``kgCOD/m3`` gets kilograms.

    Raises
    ------
    ValueError
        If the model lacks an ASM1 state, a measurement or a fraction is not
        known, a required measurement is missing, the measurements disagree
        (see :func:`fractionate`), or the model declares a state with a nonzero
        value in a unit of another quantity (``SNH`` in moles).
    """
    _require_asm1_states(model)
    for name in lab:
        if name not in LAB_MEASUREMENTS:
            raise ValueError(
                f"lab: {name!r} is not a measurement.{did_you_mean(name, LAB_MEASUREMENTS)} "
                f"The measurements are {', '.join(LAB_MEASUREMENTS)}"
            )
    missing = [name for name in REQUIRED_LAB if name not in lab]
    if missing:
        raise ValueError(
            f"lab: needs {' and '.join(REQUIRED_LAB)}; {', '.join(missing)} is missing"
        )
    states = fractionate(
        **{k: float(v) for k, v in lab.items()}, fractions=model_fractions(model, fractions)
    )
    return {name: float(value) for name, value in in_model_units(model, states).items()}


#: The states :func:`fractionate` gives in mol/m3; the rest are in g/m3 of
#: their COD or N.
_FRACTIONATE_MOLAR = frozenset({"SALK"})


def in_model_units(model, states: Mapping[str, Any]) -> dict[str, Any]:
    """:func:`fractionate`'s states in the units ``model`` declares.

    ``fractionate`` works in g/m3 (``SALK`` in mol/m3); each state is scaled to
    its declared unit, so a model in ``kgCOD/m3`` gets kilograms. A state the
    model declares in that unit, or in none, is returned unchanged.

    Parameters
    ----------
    model : CompiledModel
        The model the states are for.
    states : mapping
        State name -> value or per-row array, as :func:`fractionate` returns.

    Returns
    -------
    dict
        The same names, in the model's units.

    Raises
    ------
    ValueError
        If a state is not zero and the model declares it in a unit of another
        quantity (an amount in moles for a state measured in grams), so no
        scale converts it.
    """
    out = {}
    for name, value in states.items():
        working = "mol/m3" if name in _FRACTIONATE_MOLAR else "g/m3"
        unit = model.species_units.get(name, "")
        try:
            factor = conversion_factor(working, unit)
        except ValueError as exc:
            if np.all(np.asarray(value) == 0.0):
                out[name] = value
                continue
            raise ValueError(
                f"lab: {name} is measured in {working}, which model '{model.name}' cannot "
                f"take in its unit {unit!r}; declare {name} in a unit of the same quantity"
            ) from exc
        out[name] = value if factor is None or factor == 1.0 else value * factor
    return out


def characterization_preview(
    model, lab: Mapping[str, float], fractions: Mapping[str, float] | None = None
) -> dict:
    """What :func:`characterize_lab` makes of some measurements, as plain data.

    What a flowsheet influent's ``lab:`` gives the plant, for a person to check
    before the flowsheet is written: each state with its unit, the fractions
    used and any warning the split raised.

    Parameters
    ----------
    model : CompiledModel
        A model with the ASM1 state variables.
    lab, fractions : mapping
        As :func:`characterize_lab` takes them.

    Returns
    -------
    dict
        ``{"model", "measured", "states", "fractions", "warnings"}``: the
        measurements and the states as ``{name: {"value", "unit"}}``, every
        fraction's value as the split used it (the defaults, and the model's own
        nitrogen contents, included), and the warnings' messages.

    Raises
    ------
    ValueError
        As :func:`characterize_lab` raises.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")  # recorded and returned, not shown
        states = characterize_lab(model, lab, fractions)
    return {
        "model": model.name,
        "measured": {k: {"value": float(v), "unit": LAB_MEASUREMENTS[k]} for k, v in lab.items()},
        "states": {
            k: {"value": v, "unit": model.species_units.get(k, "")} for k, v in states.items()
        },
        "fractions": dataclasses.asdict(model_fractions(model, fractions)),
        "warnings": [str(w.message) for w in caught],
    }


def _require_asm1_states(model) -> None:
    missing = [s for s in ASM1_STATES if s not in model.species_index]
    if missing:
        raise ValueError(
            f"characterizing an influent needs the ASM1 state variables; model "
            f"'{model.name}' is missing {missing}. The fractionation targets "
            f"the ASM1 13-state vector."
        )
