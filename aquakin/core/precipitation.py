"""Mineral precipitation: saturation indices and SI-driven kinetic rates.

Implements the generalised chemical-precipitation framework of Kazadi Mbamba et
al. (2015): minerals precipitate (or dissolve) at a rate

    R = k_cryst * X_cryst * sign(sigma) * |sigma|^n

driven by the relative supersaturation of the aqueous phase,

    sigma = (IAP / Ksp)^(1/nu) - 1,   SI = log10(IAP / Ksp),

where ``IAP = prod_i (a_i)^(count_i)`` is the ion-activity product over the
mineral's constituent ions, ``Ksp`` its solubility product, ``nu = sum count_i``
the number of ions, and ``a_i`` the free-ion *activities* at the system pH. A
small non-zero ``X_cryst`` seed lets precipitation self-nucleate; ``sign(sigma)``
makes the same rate law describe dissolution when the phase is undersaturated
(``sigma < 0``).

The aqueous chemistry -- the temperature-corrected dissociation constants, the
free-ion fractions of the carbonate/phosphate/ammonia/sulfide acid-base systems,
and the Davies / Debye-Hückel activity coefficients -- is shared with the
charge-balance pH solver (:mod:`aquakin.core.ph_solver`). This module turns a
``precipitation:`` model block into a derived-condition callable that, given
the state and the system pH (supplied as a condition, e.g. by a ``speciation:``
block), exposes each mineral's saturation index ``SI_<name>`` and supersaturation
rate factor ``R_<name>`` as condition fields. A precipitation reaction then reads
``{R_<name>}`` in its rate and consumes the constituent ions / produces the solid
through ordinary stoichiometry.

Free Ca/Mg are the full declared total unless the block declares
``ion_pairs:`` (:mod:`aquakin.core.ion_pairs`), which leaves each paired
species its unpaired share; the ionic strength for the activity coefficients is the
declared ``ionic_strength_offset`` plus the mineral ions' contribution (each
distinct dissolved ion counted once, however many minerals share it), unless an
``ionic_strength_field`` is given (then it is read from that condition -- e.g.
the ionic strength a ``speciation:`` block solved the pH at, so the pH and the
saturation indices share one ionic strength).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.core.ion_pairs import TOTAL_FLOOR, solve_unpaired
from aquakin.core.kernels import at_least, safe_pow
from aquakin.core.ph_solver import (
    _conditional_constants,
    _log10_gamma,
    _sqrt_ionic_strength,
    debye_huckel_A,
    equilibrium_constants,
)
from aquakin.core.temperature import to_kelvin, van_t_hoff_factor

if TYPE_CHECKING:
    from aquakin.core.precipitation_plan import PlannedPairing, PrecipitationPlan


def _phosphate_denominator(h, K):
    """``[H3PO4] + [H2PO4-] + [HPO4 2-] + [PO4 3-]`` per ``[H3PO4]``, times ``h^3``."""
    return (
        h**3
        + K["po4_1"] * h * h
        + K["po4_1"] * K["po4_2"] * h
        + K["po4_1"] * K["po4_2"] * K["po4_3"]
    )


# Free-ion fraction of a total acid/base system as a function of h = [H+].
# Each returns the fraction present as one ion: the fully de/protonated ion the
# minerals use (CO3^2-, PO4^3-, NH4+, S^2-), or one of the intermediate ions
# (HCO3-, H2PO4-, HPO4^2-) an ion pair forms with or a rate may read through an
# ``activities:`` field (phosphate adsorption onto a hydroxide, for one).
_FRACTIONS = {
    "carbonate": lambda h, K: (
        (K["co3_1"] * K["co3_2"]) / (h * h + K["co3_1"] * h + K["co3_1"] * K["co3_2"])
    ),
    "bicarbonate": lambda h, K: (
        (K["co3_1"] * h) / (h * h + K["co3_1"] * h + K["co3_1"] * K["co3_2"])
    ),
    "phosphate": lambda h, K: (K["po4_1"] * K["po4_2"] * K["po4_3"]) / _phosphate_denominator(h, K),
    "hydrogen_phosphate": lambda h, K: (K["po4_1"] * K["po4_2"] * h) / _phosphate_denominator(h, K),
    "dihydrogen_phosphate": lambda h, K: (K["po4_1"] * h * h) / _phosphate_denominator(h, K),
    "ammonia": lambda h, K: h / (h + K["nh"]),
    "sulfide": lambda h, K: (K["s_1"] * K["s_2"]) / (h * h + K["s_1"] * h + K["s_1"] * K["s_2"]),
}

# Specials computed from pH / water alone (no species total): "proton" is the
# H+ activity (10^-pH) and "hydroxide" the OH- activity (Kw / [H+]). Used by
# minerals that incorporate a proton (DCPD, OCP) or a hydroxyl (the metal
# hydroxides Fe(OH)3 / Al(OH)3, hydroxylapatite).
PH_SPECIALS = ("proton", "hydroxide")

# An ion's ``fraction`` selects how its free activity is obtained: an acid/base
# system key (the species total times its de/protonated fraction at pH), a
# pH/water special ("proton" or "hydroxide"), or omitted -- a fully-free cation
# (the species total taken as the free ion). Single source of truth shared with
# the Pydantic schema.
VALID_PRECIP_FRACTIONS = tuple(_FRACTIONS) + PH_SPECIALS


def mineral_ionic_strength(C, h, K, ions, I_offset, unpaired=None):
    """Ionic strength of the background electrolyte plus the mineral ions.

    ``I = I_offset + 1/2 * sum_i z_i^2 * c_i`` over the distinct ions from
    :attr:`~aquakin.core.precipitation_plan.PrecipitationPlan.ionic_strength_ions`, with ``c_i`` the free-ion concentration (mol/L):
    the species total (clipped at 0) divided by its molar mass, times its
    acid/base free-ion fraction at ``h`` where one is declared.

    Parameters
    ----------
    C : jnp.ndarray
        State vector, shape (n_species,).
    h : scalar
        Hydrogen-ion activity ``10^-pH``.
    K : dict
        Dissociation constants from
        :func:`aquakin.core.ph_solver.equilibrium_constants`.
    ions : list of tuple
        The distinct ions from :attr:`~aquakin.core.precipitation_plan.PrecipitationPlan.ionic_strength_ions`.
    I_offset : float
        Background ionic strength (mol/L).
    unpaired : dict, optional
        The unpaired share of each paired species, by state index (see
        :func:`_pairing_solver`); a species not in it is wholly unpaired.

    Returns
    -------
    scalar
        The ionic strength (mol/L).
    """
    I = I_offset
    for idx, mm, z2, frac in ions:
        tot = at_least(C[idx], 0.0) / mm * (1.0 if unpaired is None else unpaired.get(idx, 1.0))
        free = tot * (_FRACTIONS[frac](h, K) if frac in _FRACTIONS else 1.0)
        I = I + 0.5 * z2 * free
    return I


def activity_per_total(h, K, I, A, model: str, *, ions_counted: bool = False) -> Callable:
    """Free-ion activity per unit total concentration, at ``a_H = h``.

    An acid/base system's species obey mass action in *activities*
    (``a_CO3 = K2 * a_HCO3 / a_H``) and mass balance in *concentrations*
    (``C_T = [H2CO3] + [HCO3-] + [CO3--]``). The fraction expressions of
    ``_FRACTIONS`` are written in concentrations, so with an activity model they
    take the conditional constants of the pH solver
    (:func:`aquakin.core.ph_solver._conditional_constants`,
    ``Kc = K * g_acid / (g_H * g_base)``) and the proton *concentration*
    ``[H+] = h / g1``; the activity is then ``g_z * C_T * fraction``. For
    carbonate this is ``a_CO3 = C_T * K1 K2 / (h^2 + K1 h / g1 + K1 K2 / g2)``.
    With ``model == "none"`` every ``g`` is 1 and the thermodynamic constants
    are used directly. Both precipitation engines read their activities here,
    so they agree with each other and with the pH solver.

    Parameters
    ----------
    h : scalar
        Hydrogen-ion activity ``10^-pH``.
    K : dict
        Thermodynamic dissociation constants from
        :func:`aquakin.core.ph_solver.equilibrium_constants`.
    I : scalar
        Ionic strength (mol/L); unused when ``model == "none"``.
    A : scalar
        Debye-Hückel ``A`` (:func:`aquakin.core.ph_solver.debye_huckel_A`);
        unused when ``model == "none"``.
    model : str
        Activity model: ``"none"``, ``"davies"`` or ``"debye_huckel"``
        (static, branched at trace time).
    ions_counted : bool, optional
        Whether ``I`` counts every ion ``per_total`` is asked for, so that at an ``I``
        of 0 none is there and the derivative stays finite
        (:func:`aquakin.core.ph_solver._sqrt_ionic_strength`).

    Returns
    -------
    callable
        ``per_total(z2, fraction) -> scalar``: the activity of the ion of
        charge-squared ``z2`` per mol/L of its species total. ``fraction`` is an
        acid/base system key of ``_FRACTIONS`` or ``None`` (a fully free ion);
        the pH specials (``proton``, ``hydroxide``) are not totals and are
        handled by the caller.
    """
    use_activity = model != "none"
    K_c, h_c = K, h
    if use_activity:
        I = jnp.maximum(I, 0.0)
        sqrt_I = _sqrt_ionic_strength(I, ions_counted)
        K_c, g1 = _conditional_constants(K, I, A, model, ions_counted=ions_counted)
        h_c = h / g1  # proton concentration

    def per_total(z2, fraction):
        fr = _FRACTIONS[fraction](h_c, K_c) if fraction in _FRACTIONS else 1.0
        if not use_activity:
            return 1.0 * fr
        return jnp.power(10.0, _log10_gamma(z2, sqrt_I, I, A, model)) * fr

    return per_total


class Aqueous(NamedTuple):
    """The aqueous chemistry of a block at one state and location.

    Attributes
    ----------
    h : scalar
        The H+ activity ``10^-pH``.
    K : dict
        The dissociation constants at the temperature.
    per_total : callable
        The :func:`activity_per_total` at the location's ionic strength.
    T_kelvin : scalar
        The temperature.
    unpaired : dict
        Each paired species' unpaired share by state index (empty without
        ``ion_pairs:``).
    """

    h: jnp.ndarray
    K: dict
    per_total: Callable
    T_kelvin: jnp.ndarray
    unpaired: dict


def _aqueous_state(plan: PrecipitationPlan) -> Callable:
    """The block's aqueous chemistry at one location, built once per plan.

    Both the kinetic minerals' saturation indices and the ``activities:``
    fields read their free-ion activities from this one function, so the two
    cannot disagree on the pH, the temperature, the ionic strength or the
    activity coefficients.

    Parameters
    ----------
    plan : PrecipitationPlan
        The block resolved by :func:`~aquakin.core.precipitation_plan.plan_precipitation`.

    Returns
    -------
    callable
        ``state(C, condition_arrays, loc_idx) -> Aqueous``.
    """
    temp_field, temp_units = plan.temperature_field, plan.temperature_units
    pH_field, model = plan.pH_field, plan.activity_model
    I_offset = plan.ionic_strength_offset
    # If set, read the ionic strength from this condition field (e.g. the one a
    # speciation block produces) instead of building it from ionic_strength_offset
    # + the mineral ions -- so the activity coefficients here match the ionic
    # strength the pH was solved at. The mineral ions are NOT added on top, since
    # a shared field already reflects the full solution composition.
    ic_field = plan.ionic_strength_field
    ic_ions = plan.ionic_strength_ions
    # An ``activities:`` ion of no mineral adds nothing to the ionic strength, and a
    # field's ionic strength is not known to count any.
    counted = {idx for idx, _, z2, _ in ic_ions if z2 > 0.0}
    read = {a.index for a in plan.activities} | {idx for idx, *_ in ic_ions}
    ions_counted = ic_field is None and read <= counted
    pair = None
    if plan.pairing is not None:
        solve_I = model != "none" and ic_field is None
        pair = _pairing_solver(plan.pairing, ic_ions, I_offset, model, solve_I)

    def state(C, condition_arrays, loc_idx):
        T = condition_arrays[temp_field][loc_idx]
        T_kelvin = to_kelvin(T, temp_units)
        pH = condition_arrays[pH_field][loc_idx]
        h = jnp.power(10.0, -pH)  # H+ activity (measurable-pH basis)
        K = equilibrium_constants(T_kelvin)

        # Ionic strength + activities (Davies / Debye-Hückel) once.
        I = A = 0.0  # unused without an activity model
        if model != "none":
            A = debye_huckel_A(T_kelvin)
            if ic_field is not None:
                # Share the ionic strength the pH solver converged at.
                I = condition_arrays[ic_field][loc_idx]
            else:
                # Self-contained: background electrolyte + each distinct
                # mineral ion counted once.
                I = mineral_ionic_strength(C, h, K, ic_ions, I_offset)
        unpaired: dict = {}
        if pair is not None:
            unpaired, I = pair(C, h, K, T_kelvin, I, A)
        per_total = activity_per_total(h, K, I, A, model, ions_counted=ions_counted)
        return Aqueous(h, K, per_total, T_kelvin, unpaired)

    return state


def _pairing_solver(pairing: PlannedPairing, ic_ions, I_offset, model: str, solve_I: bool):
    """The block's ion pairing at one state, built once per plan.

    Parameters
    ----------
    pairing : PlannedPairing
        The block's ``ion_pairs:``.
    ic_ions, I_offset
        The mineral ions and the background of the self-contained ionic
        strength (:func:`mineral_ionic_strength`).
    model : str
        The activity model.
    solve_I : bool
        Solve the ionic strength with the pairs (the self-contained ionic
        strength with an activity model): it counts the unpaired ions and the
        charged pairs, and sets the activity coefficients the pairs form at.
        Otherwise the ionic strength given is used as it is.

    Returns
    -------
    callable
        ``pair(C, h, K, T_kelvin, I, A) -> (unpaired, I)``: each paired
        species' unpaired share by state index, and the ionic strength.
    """
    comps = pairing.components
    n = len(comps)
    pairs = pairing.pairs
    incidence = np.zeros((n, len(pairs)))
    for j, p in enumerate(pairs):
        incidence[p.cation, j] = 1.0
        if p.ligand >= 0:
            incidence[p.ligand, j] = 1.0
    log_K = np.array([p.log_K for p in pairs])
    dH = np.array([p.dH for p in pairs])
    pair_z2 = np.array([p.z2 for p in pairs])

    # The pairs as index arrays, so their concentrations are a few vector
    # operations rather than an unrolled loop (it is traced several times).
    cation = np.array([p.cation for p in pairs])
    is_hydroxide = np.array([p.ligand < 0 for p in pairs])
    ligand = np.array([max(p.ligand, 0) for p in pairs])
    ligand_kinds = sorted({(p.ligand_z2, p.ligand_fraction) for p in pairs if p.ligand >= 0})
    ligand_kind = np.array(
        [0 if p.ligand < 0 else ligand_kinds.index((p.ligand_z2, p.ligand_fraction)) for p in pairs]
    )

    def concentrations(u, I_, h, K, A, K_pair):
        """Each pair's concentration (mol/L) at the unpaired totals ``u``."""
        per_total = activity_per_total(h, K, I_, A, model)
        per_ligand = jnp.stack([jnp.asarray(per_total(z2, f), float) for z2, f in ligand_kinds])
        a_ligand = jnp.where(is_hydroxide, K["w"] / h, u[ligand] * per_ligand[ligand_kind])
        a_cation = u[cation] * per_total(4.0, None)
        return K_pair * a_cation * a_ligand / per_total(pair_z2, None)

    def shares(u, totals):
        return {idx: u[k] / totals[k] for k, (_, idx, _) in enumerate(comps)}

    def residual(z, theta):
        C, h, K, I, A, totals, K_pair = theta
        u = jnp.exp(z[:n])
        I_ = jnp.exp(z[n]) if solve_I else I
        conc = concentrations(u, I_, h, K, A, K_pair)
        r = jnp.log(u + incidence @ conc) - jnp.log(totals)
        if solve_I:
            I_new = mineral_ionic_strength(C, h, K, ic_ions, I_offset, shares(u, totals))
            r = jnp.append(r, z[n] - jnp.log(I_new + 0.5 * jnp.sum(pair_z2 * conc)))
        return r

    def iteration_jacobian(z, theta):
        """The balances' Jacobian at a fixed ionic strength, in closed form: a
        pair's concentration is proportional to its cation's and ligand's
        unpaired totals, so ``d ln S_k / d ln u_j = (u_k delta_kj +
        sum_p M_kp M_jp c_p) / S_k``. The ionic strength's own row is the
        identity (its coupling is weak), which the iterations converge with."""
        C, h, K, I, A, totals, K_pair = theta
        u = jnp.exp(z[:n])
        I_ = jnp.exp(z[n]) if solve_I else I
        conc = concentrations(u, I_, h, K, A, K_pair)
        S = u + incidence @ conc
        J = (jnp.diag(u) + (incidence * conc) @ incidence.T) / S[:, None]
        if solve_I:
            J = jnp.pad(J, ((0, 1), (0, 1))).at[n, n].set(1.0)
        return J

    def pair(C, h, K, T_kelvin, I, A):
        totals = jnp.stack([at_least(C[idx], 0.0) / mm for _, idx, mm in comps])
        # The floor keeps each total's own derivative: the first of an ion pairs, and
        # so changes what the others leave free, though none is there yet.
        totals = jnp.where(
            totals < TOTAL_FLOOR, TOTAL_FLOOR + (totals - jax.lax.stop_gradient(totals)), totals
        )
        K_pair = jnp.power(10.0, log_K) * jnp.exp(dH * van_t_hoff_factor(T_kelvin))
        z0 = jnp.log(totals)
        if solve_I:
            z0 = jnp.append(z0, jnp.log(jnp.maximum(I, 1e-12)))
        z = solve_unpaired(residual, z0, (C, h, K, I, A, totals, K_pair), iteration_jacobian)
        return shares(jnp.exp(z[:n]), totals), (jnp.exp(z[n]) if solve_I else I)

    return pair


def _ion_activity(C, idx, mm, z2, frac, aq: Aqueous):
    """The free activity of one ion of the block at the state ``C``.

    ``proton`` is the H+ activity itself, ``hydroxide`` is ``Kw / [H+]``, and
    any other ion is its species total (clipped at 0, in mol/L) times its
    unpaired share (1 unless the block pairs it) and its
    :func:`activity_per_total`.
    """
    if frac == "proton":
        return aq.h
    if frac == "hydroxide":
        return aq.K["w"] / aq.h
    return at_least(C[idx], 0.0) / mm * aq.unpaired.get(idx, 1.0) * aq.per_total(z2, frac)


def build_activity_derived_fn(
    plan: PrecipitationPlan,
) -> tuple[Callable, list[str], set[str]]:
    """Compile the block's ``activities:`` into a derived-condition callable.

    Parameters
    ----------
    plan : PrecipitationPlan
        The block resolved by :func:`~aquakin.core.precipitation_plan.plan_precipitation`.

    Returns
    -------
    (derived_fn, produced_fields, required_fields)
        ``derived_fn(C, params, condition_arrays, loc_idx) -> dict`` produces
        each declared activity field, the free-ion activity (mol/L) at the
        current state, computed exactly as a mineral's ion is. The fields are
        read-only: they add nothing to the ionic strength, so declaring one
        changes no saturation index. ``produced_fields`` is empty when the
        block declares none.
    """
    activities = [(a.name, a.index, a.molar_mass, a.z2, a.fraction) for a in plan.activities]
    state = _aqueous_state(plan)

    def derived(C, params, condition_arrays, loc_idx) -> dict:
        aq = state(C, condition_arrays, loc_idx)
        return {
            name: _ion_activity(C, idx, mm, z2, frac, aq) for name, idx, mm, z2, frac in activities
        }

    return derived, [a[0] for a in activities], plan.required_fields()


def build_precipitation_derived_fn(
    plan: PrecipitationPlan,
) -> tuple[Callable, list[str], set[str]]:
    """Compile the kinetic minerals of a ``precipitation:`` block into a
    derived-condition callable.

    Parameters
    ----------
    plan : PrecipitationPlan
        The block resolved by :func:`~aquakin.core.precipitation_plan.plan_precipitation`.
        Each ``mode: kinetic`` mineral (``pKsp`` at the reference temperature;
        ``dH_sp`` the enthalpy of dissolution in J/mol, van't Hoff-correcting
        ``Ksp`` with temperature -- 0 leaves ``Ksp`` temperature-independent)
        gets a saturation index; ``mode: equilibrium`` minerals are left to
        :func:`aquakin.core.precipitation_equilibrium.build_precipitation_equilibrium_derived_fn`.

    Returns
    -------
    (derived_fn, produced_fields, required_fields)
        ``derived_fn(C, params, condition_arrays, loc_idx) -> dict`` produces
        ``SI_<name>`` and ``R_<name>`` per kinetic mineral; ``produced_fields``
        lists them; ``required_fields`` are the condition fields it reads (pH,
        T, and the ionic strength when it is read from a field).
    """
    # Each kinetic mineral as plain numbers / indices (no per-call lookups).
    # Equilibrium-mode minerals are handled by the algebraic equilibrium engine
    # (core/precipitation_equilibrium.py), not the kinetic SI/R factor here.
    minerals = []
    produced: list[str] = []
    for m in plan.of_mode("kinetic"):
        Ksp_ref = 10.0 ** (-m.pKsp)  # at the reference temperature _T_BASE
        nu = sum(ion.count for ion in m.ions)
        ions = [(ion.index, ion.molar_mass, ion.count, ion.z2, ion.fraction) for ion in m.ions]
        minerals.append((m.name, Ksp_ref, m.dH_sp, m.order, nu, ions, m.supersaturation_form))
        produced += [f"SI_{m.name}", f"R_{m.name}"]

    state = _aqueous_state(plan)

    def derived(C, params, condition_arrays, loc_idx) -> dict:
        aq = state(C, condition_arrays, loc_idx)

        # van't Hoff temperature correction of each Ksp (unity when dH_sp = 0):
        # Ksp(T) = Ksp(T_ref) * exp(dH_sp * factor). Same form and reference
        # temperature as the dissociation constants above.
        vant_hoff = van_t_hoff_factor(aq.T_kelvin)

        out = {}
        for name, Ksp_ref, dH_sp, order, nu, ions, form in minerals:
            Ksp = Ksp_ref * jnp.exp(dH_sp * vant_hoff)
            log_iap = 0.0
            for idx, mm, count, z2, frac in ions:
                a = _ion_activity(C, idx, mm, z2, frac, aq)
                # guard the log against a depleted ion (a -> 0)
                log_iap = log_iap + count * jnp.log(jnp.maximum(a, 1e-300))
            si = (log_iap - jnp.log(Ksp)) / jnp.log(10.0)  # log10(IAP/Ksp)
            if form == "bounded":
                # Thermodynamic driver bounded in (-1, 1): tanh(SI/(2 nu) ln10) =
                # (Omega^(1/nu) - 1)/(Omega^(1/nu) + 1). R -> +-1 far from
                # saturation and is 0 at SI = 0 (the same equilibrium as the
                # power law). Near SI = 0, dR/dC_ion = count / (2 nu C_ion), so
                # the rate Jacobian is ~k*X/(2 nu C_ion): ~k only while each ion
                # stays well above its solve tolerance, and stiff where an
                # equilibrium drives one far below it (a metal dosed in excess).
                r_factor = jnp.tanh(si * jnp.log(10.0) / (2.0 * nu))
            else:
                ratio = jnp.power(10.0, si)
                # safe_pow: with every ion at zero, 10**si underflows to exactly
                # 0, where the root's derivative is infinite and the Jacobian
                # all NaN; the guard keeps every value and gives derivative 0.
                sigma = safe_pow(ratio, 1.0 / nu) - 1.0
                r_factor = jnp.sign(sigma) * jnp.power(jnp.abs(sigma), order)
            out[f"SI_{name}"] = si
            out[f"R_{name}"] = r_factor
        return out

    return derived, produced, plan.required_fields()
