"""Canonical temperature-correction primitives.

The equilibrium / rate constants used across the library are tabulated at a
reference temperature and corrected to the operating temperature in one of two
forms. Both live here so the formula and the physical constants have a single
home -- the pH solver, the kinetic and equilibrium precipitation engines, and
the model rate-constant corrections all call these instead of re-deriving the
exponent inline.

* **van't Hoff** -- a thermodynamic equilibrium constant ``K`` measured at
  ``T_ref`` is corrected with an enthalpy of reaction ``dH`` (J/mol):

      K(T) = K(T_ref) * exp(dH * van_t_hoff_factor(T))

  or, in natural-log space, ``ln K(T) = ln K(T_ref) + dH * van_t_hoff_factor(T)``.

* **Arrhenius / theta** -- a rate constant carries a per-degree factor
  ``theta`` referenced at ``ref_T``:

      k(T) = k(ref_T) * theta**(T - ref_T) = k(ref_T) * arrhenius_factor(...)
"""

import jax.numpy as jnp
import numpy as np

from aquakin.core.tracing import is_traced

# Universal gas constant, J/(mol K).
R_GAS = 8.314462618

# Reference temperature for the tabulated pK / pKsp values (K), i.e. 25 degC.
T_REF_THERMO = 298.15

# Standard 20 degC reference (K). This is the base the ASM kinetic ``temperature``
# corrections are referenced to (``ref_T: 293.15`` in the model YAML) and the
# conventional operating point the standalone Python defaults use: the aeration
# kLa / DO-saturation temperature correction, the A2O influent builder, and the
# bare ``solve_ph`` temperature. Defined once so those defaults cannot drift
# apart -- a plant built without explicit conditions then applies every
# correction off the same base. (The model YAML carries its own literal, since it
# is data, not importable Python; ``build_bsm2`` reads it back from the model.)
T_REF_20C = 293.15

# Natural log of 10 (pK <-> ln K conversions), as XLA's ``log`` returns it: one
# ulp below the correctly rounded ``math.log(10.0)``, which every existing result
# was computed with. A literal, because evaluating ``jnp.log`` while the module
# is imported starts JAX's backend, and a process forked after that hangs on its
# first compilation (the mutation run forks its workers from one that has
# imported aquakin). ``tests/unit/test_core_helpers.py`` checks it equals
# ``jnp.log(10.0)``.
LN10 = float.fromhex("0x1.26bb1bbb55515p+1")

# 0 degC in kelvin.
ZERO_CELSIUS = 273.15

#: A temperature above this reads as kelvin: no water is 200 °C.
KELVIN_LIKE = 200.0

#: How a message names each scale.
SCALE_NAMES = {"kelvin": "kelvin", "celsius": "Celsius"}


def scale_of_value(value: float) -> str:
    """The temperature scale a value reads as: ``"kelvin"`` above
    :data:`KELVIN_LIKE`, else ``"celsius"``.

    Parameters
    ----------
    value : float
        A temperature.

    Returns
    -------
    str
        ``"kelvin"`` or ``"celsius"``.

    Examples
    --------
    >>> scale_of_value(293.15), scale_of_value(20.0)
    ('kelvin', 'celsius')
    """
    return "kelvin" if value > KELVIN_LIKE else "celsius"


def refuse_temperature_on_other_scale(value, scale: str, *, what: str = "T") -> None:
    """Refuse a temperature that reads as being on the other scale from ``scale``.

    A kelvin temperature passed in Celsius (``15.0`` for 288.15 K) or the other
    way round changes every temperature-corrected rate by about ``theta ** 273``
    and gives finite numbers, so it is refused where it is received. A value is
    read with :func:`scale_of_value`, the heuristic the loader's temperature
    audit uses. A value traced for a derivative cannot be read and is passed.

    Parameters
    ----------
    value : float or array-like
        The temperature, or one per location.
    scale : {"kelvin", "celsius"}
        The scale it must be on.
    what : str, optional
        How a message names it (``"condition 'T' of CSTRUnit 'tank'"``).

    Raises
    ------
    ValueError
        If a value reads as the other scale; the message gives the value
        converted to ``scale``.

    Examples
    --------
    >>> refuse_temperature_on_other_scale(288.15, "kelvin")
    >>> refuse_temperature_on_other_scale(15.0, "kelvin")
    Traceback (most recent call last):
    ...
    ValueError: T is in kelvin, but 15.0 reads as Celsius; pass 288.15 for 15 °C.
    """
    if is_traced(value):
        return
    values = np.ravel(np.asarray(value, dtype=float))
    # One comparison over the whole array, so a field of a million cells (a CFD
    # step's) costs no Python loop; the first value on the other scale is named.
    kelvin_like = values > KELVIN_LIKE
    wrong = ~kelvin_like if scale == "kelvin" else kelvin_like
    if not wrong.any():
        return
    v = float(values[np.argmax(wrong)])
    given = SCALE_NAMES[scale_of_value(v)]
    if scale == "kelvin":
        advice = f"pass {to_kelvin(v, 'celsius'):.6g} for {v:g} °C"
    else:
        advice = f"pass {from_kelvin(v, 'celsius'):.6g} for {v:g} K"
    raise ValueError(f"{what} is in {SCALE_NAMES[scale]}, but {v!r} reads as {given}; {advice}.")


def to_kelvin(T, units: str):
    """A temperature condition value in kelvin.

    Parameters
    ----------
    T : scalar or array
        The temperature as the model's conditions carry it.
    units : str
        ``"celsius"`` or ``"kelvin"``, as a ``speciation:``, ``precipitation:``
        or ``gases:`` block declares its ``temperature_units`` (the schema
        refuses any other value).

    Returns
    -------
    scalar or array
        ``T + 273.15`` for ``"celsius"``, otherwise ``T`` unchanged.

    Examples
    --------
    >>> to_kelvin(20.0, "celsius")
    293.15
    >>> to_kelvin(293.15, "kelvin")
    293.15
    """
    return T + ZERO_CELSIUS if units == "celsius" else T


def from_kelvin(T, units: str):
    """A temperature in kelvin, on the scale a model's conditions carry it.

    The inverse of :func:`to_kelvin`: a plant keeps every temperature in kelvin
    and hands a model its own scale.

    Parameters
    ----------
    T : scalar or array
        The temperature in kelvin.
    units : str
        ``"celsius"`` or ``"kelvin"``: the scale of the model's condition.

    Returns
    -------
    scalar or array
        ``T - 273.15`` for ``"celsius"``, otherwise ``T`` itself (the same
        object, so a kelvin model's arithmetic is unchanged).

    Examples
    --------
    >>> round(from_kelvin(293.15, "celsius"), 12)
    20.0
    >>> from_kelvin(293.15, "kelvin")
    293.15
    """
    return T - ZERO_CELSIUS if units == "celsius" else T


def van_t_hoff_factor(T_kelvin, T_ref=T_REF_THERMO):
    """The van't Hoff exponent factor ``(1/T_ref - 1/T) / R``.

    Multiply by the reaction enthalpy ``dH`` (J/mol) and exponentiate to correct
    an equilibrium constant from ``T_ref`` to ``T_kelvin``::

        K(T) = K(T_ref) * exp(dH * van_t_hoff_factor(T))

    ``dH = 0`` gives a factor that leaves the constant unchanged.

    Parameters
    ----------
    T_kelvin : scalar
        Absolute temperature in kelvin.
    T_ref : float, optional
        Reference temperature in kelvin (default :data:`T_REF_THERMO`, 25 degC).
    """
    return (1.0 / T_ref - 1.0 / T_kelvin) / R_GAS


def arrhenius_factor(T, ref_T, ln_theta):
    """The per-degree rate correction ``theta**(T - ref_T) = exp(ln_theta*(T-ref_T))``.

    Unity at ``T == ref_T``, so a model whose conditions sit at the reference
    temperature is unaffected. ``T``/``ref_T``/``ln_theta`` may be arrays (the
    correction is applied element-wise across a vector of rate constants).

    Parameters
    ----------
    T : scalar or array
        Operating temperature (same units as ``ref_T``; a difference is used, so
        kelvin and celsius give the same result).
    ref_T : scalar or array
        Reference temperature at which the rate-constant value is defined.
    ln_theta : scalar or array
        Natural log of the per-degree factor ``theta``.
    """
    return jnp.exp(ln_theta * (T - ref_T))
