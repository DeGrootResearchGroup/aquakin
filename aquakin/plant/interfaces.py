"""ASM1 <-> ADM1 state interfaces for the BSM2 anaerobic digester loop.

Two :class:`~aquakin.plant.translators.StateTranslator` implementations that
convert a concentration vector between the activated-sludge model (ASM1, 13
states) and the anaerobic digestion model (ADM1, 26 liquid states), following
the continuity-based interfaces of Nopens et al. (2009) / Rosen & Jeppsson
(2006) as distributed with BSM2:

- :class:`ASM1toADM1` (``asm2adm``) — sludge fed to the digester. COD held by
  electron acceptors (O2, NO3) is removed first, then the remaining ASM COD is
  partitioned into ADM substrates (sugars, amino acids, proteins, carbohydrates,
  lipids, particulate inerts) under a nitrogen budget drawn greedily from a
  priority-ordered list of N pools. Inorganic carbon (``S_IC``) and the strong
  ion difference (``S_cat``/``S_an``) come from a charge balance at the digester
  pH.
- :class:`ADM1toASM1` (``adm2asm``) — digester effluent returned to the water
  line.

The nitrogen contents the interfaces carry across (of proteins, composites,
biomass and inerts) are the connected models' own parameters -- ``N_aa``,
``N_xc``, ``N_bac`` and ``N_I`` of ADM1, ``i_XB`` and ``i_XP`` of ASM1 -- read from
the parameter vector of the run, so a run or a sensitivity that changes one of
them changes the interface with it. A standalone ``translate`` call uses the
models' default values.

Both conserve total nitrogen, and conserve total COD whenever the ``asm2adm``
electron-acceptor (O₂ + NO₃) demand does not exceed the degradable COD it draws
from (SS + XS + XB_H + XB_A) — always true for a real, near-anoxic digester feed
(the only intended use), where SO ≈ SNO ≈ 0 and the demand is ≈ 0. In the
pathological case of a demand larger than the degradable COD (e.g. recycled
nitrate far exceeding the substrate), the leftover demand is dropped rather than
carried as a negative pool, so COD is then over-conserved; this mirrors the
reference BSM2 implementation and never arises for an anoxic feed. Construct
``ASM1toADM1(strict=True)`` to instead raise (jit/AD-safe) when the demand is not
fully absorbed, asserting the feed stays in the intended regime. Particulate
inerts pass between the models with their COD unchanged, so nitrogen is
conserved exactly when the ASM1 inert content ``i_XP`` equals the ADM1 content
``N_I`` (in gN/gCOD), as in BSM2. They are
pure, AD-clean functions of the concentration vector — the nested ``if/else`` N
cascades of the reference C are written here as branch-free greedy draws
(``jnp.minimum``), which are mathematically identical to the unrolled
conditionals.

The charge balances (inorganic carbon in ``asm2adm``, alkalinity in ``adm2asm``)
are evaluated at the **digester pH**, as in BSM2. Inside a plant the
digester's instantaneous, state-derived pH is fed in via
``translate(..., digester_pH=...)``: ``asm2adm`` (whose destination is the
digester) reads it from the destination unit, ``adm2asm`` (whose source is the
digester) from the source unit, both wired by ``Plant._collect_inputs`` through
the ``needs_dest_pH`` / ``needs_src_pH`` flags. The ``pH_adm`` parameter (default
7.0) is only the fallback for a standalone ``translate`` call with no plant to
supply the pH.

Units: the equations are written in fixed *working units* -- ASM1 in g/m3
(alkalinity in mol/m3) and ADM1 in kg/m3 and kmol/m3, the units of the shipped
models. Each translator reads the species units its two models declare and
converts into the working units on the way in and back on the way out, so a
model declared on another basis (an ADM1 in g/m3) translates correctly. A unit
that cannot be converted (a mass where the interface expects moles) raises when
the translator is constructed; one that cannot be read is taken to be the
working unit, with a warning.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, NamedTuple

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from aquakin.plant.streams import FEED_T_SCALAR
from aquakin.utils.unit_convert import states_currency
from aquakin.utils.units import conversion_factor, units_match

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel


# Nitrogen contents the interfaces read from the connected models' parameters,
# as field of _NitrogenContents -> parameter name. ADM1 declares its contents in
# kmolN/kgCOD and ASM1 in gN/gCOD; the interfaces work in gN/gCOD, 14 times the
# ADM1 measure.
_ADM1_NITROGEN = {
    "protein": "N_aa",  # amino acids and proteins (S_aa, X_pr)
    "composite": "N_xc",  # composites (X_c)
    "adm_biomass": "N_bac",  # ADM1 biomass (X_su ... X_h2)
    "adm_inert": "N_I",  # ADM1 inerts (S_I, X_I)
}
_ASM1_NITROGEN = {
    "asm_biomass": "i_XB",  # ASM1 biomass (XB_H, XB_A)
    "asm_inert": "i_XP",  # ASM1 particulate inerts (XI, XP)
}
#: Translator settings that releases up to 0.6.0 took as fixed nitrogen
#: contents: for each interface, the content it reads in their place (a field
#: of _NitrogenContents) and the model parameter that holds it. How a flowsheet
#: spec that still names one is read: aquakin.plant.former_settings.
_FORMER_SHARED = {
    "fnaa": ("protein", "N_aa of ADM1"),
    "fnxc": ("composite", "N_xc of ADM1"),
    "fsni_adm": ("adm_inert", "N_I of ADM1"),
}
FORMER_NITROGEN_SETTINGS = {
    "asm1_to_adm1": {
        **_FORMER_SHARED,
        "fnbac": ("asm_biomass", "i_XB of ASM1"),
        "fxni": ("adm_inert", "N_I of ADM1"),
    },
    "adm1_to_asm1": {
        **_FORMER_SHARED,
        "fnbac": ("adm_biomass", "N_bac of ADM1"),
        "fxni": ("asm_inert", "i_XP of ASM1"),
    },
}
_ADM1_NITROGEN_UNITS = "kmolN/kgCOD"
_ASM1_NITROGEN_UNITS = "g_N/g_COD"
_G_N_PER_G_COD_PER_KMOL_N_PER_KG_COD = 14.0


# Working units of the two interfaces: the units their equations (the 1000 g/kg
# and 14000 gN/kmolN factors, the charge balances) are written in -- the ASM1
# water line in g/m3 (alkalinity in mol/m3) and the ADM1 digester in kg/m3 and
# kmol/m3. Each translator converts the connected models' declared species units
# into these on the way in, and back on the way out (_unit_scales).
_ASM1_UNITS = {
    **dict.fromkeys(("SI", "SS", "XI", "XS", "XB_H", "XB_A", "XP"), "g_COD/m3"),
    "SO": "g_O2/m3",
    **dict.fromkeys(("SNO", "SNH", "SND", "XND"), "g_N/m3"),
    "SALK": "mol/m3",
}
_ADM1_COD_SPECIES = (
    "S_su S_aa S_fa S_va S_bu S_pro S_ac S_h2 S_ch4 S_I "
    "X_c X_ch X_pr X_li X_su X_aa X_fa X_c4 X_pro X_ac X_h2 X_I"
).split()
_ADM1_BIOMASS = ("X_su", "X_aa", "X_fa", "X_c4", "X_pro", "X_ac", "X_h2")
_ADM1_UNITS = {
    **dict.fromkeys(_ADM1_COD_SPECIES, "kgCOD/m3"),
    "S_IC": "kmolC/m3",
    "S_IN": "kmolN/m3",
    "S_cat": "kmol/m3",
    "S_an": "kmol/m3",
}


def _unit_scales(model, working_units: dict, side: str, owner: str):
    """Per-species factors ``f`` with ``x_working = f * x_model``.

    Reads ``model``'s declared species units and converts each species the
    interface uses into its working unit. Returns ``None`` when every factor is
    exactly 1 (the shipped models), so ``translate`` skips the scaling and stays
    bit-identical. Raises ``ValueError`` when a declared unit measures a
    different quantity (a mass where the interface expects moles). A unit that
    cannot be read is taken to be the working unit, with a warning.
    """
    scale = np.ones(model.n_species)
    for i, species in enumerate(model.species):
        working = working_units.get(species)
        if working is None:  # not read or written by the interface
            continue
        declared = model.species_units.get(species, "")
        try:
            factor = conversion_factor(declared, working)
        except ValueError as exc:
            raise ValueError(
                f"{owner}: {side} model '{model.name}' declares species '{species}' "
                f"in '{declared}', which cannot be converted to the '{working}' the "
                f"interface works in: {exc}"
            ) from None
        if factor is None:
            warnings.warn(
                f"{owner}: cannot read the units '{declared}' that {side} model "
                f"'{model.name}' declares for species '{species}'; assuming "
                f"'{working}'. Declare a parseable unit to have it converted.",
                stacklevel=4,
            )
            continue
        scale[i] = factor
    if np.all(scale == 1.0):
        return None
    return jnp.asarray(scale)


def _carried_pairs(model, read, carried_as, owner: str) -> tuple[tuple[int, int], ...]:
    """``(index, index of its pool)`` of each species of ``model`` that the
    interface has no equation for and counts with one it has (``carried_as``).

    Raises
    ------
    ValueError
        If a species holding COD or nitrogen is neither in ``read`` nor in
        ``carried_as`` (its mass would vanish at the interface), or if
        ``carried_as`` names a species the model lacks, one the interface reads
        already, or a pool that is not read or is in another unit.
    """
    carried_as = dict(carried_as or {})
    index = model.species_index
    for species, pool in carried_as.items():
        if species not in index or species in read:
            raise ValueError(
                f"{owner}: carried_as names '{species}', which is not a species of model "
                f"'{model.name}' that the interface leaves out"
            )
        if pool not in read:
            raise ValueError(
                f"{owner}: carried_as counts '{species}' with '{pool}', which the interface "
                f"does not read; it reads {list(read)}"
            )
        units = model.species_units
        if units_match(units.get(species, ""), units.get(pool, "")) is not True:
            raise ValueError(
                f"{owner}: carried_as counts '{species}' with '{pool}', but model "
                f"'{model.name}' declares them in '{units.get(species, '')}' and "
                f"'{units.get(pool, '')}'"
            )
    content = model.composition()
    for species, pool in carried_as.items():
        cod = [(content.get(s) or {}).get("COD", 0.0) for s in (species, pool)]
        if content and not math.isclose(*cod, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(
                f"{owner}: carried_as counts '{species}' with '{pool}', but they hold "
                f"{cod[0]:.4g} and {cod[1]:.4g} g COD per unit"
            )
    lost = [
        s
        for s in model.species
        if s not in read
        and s not in carried_as
        and model.species_phases[s] != "gas"
        and _holds_cod_or_nitrogen(
            content.get(s) if content else None, model.species_units.get(s, "")
        )
    ]
    if lost:
        raise ValueError(
            f"{owner}: model '{model.name}' has {lost}, which hold COD or nitrogen and have no "
            f"equation in the interface, so their mass would vanish there. Say which of its "
            f"species each is counted with, as carried_as={{'{lost[0]}': <species>}}, out of "
            f"{list(read)}."
        )
    return tuple((index[a], index[b]) for a, b in carried_as.items())


def _holds_cod_or_nitrogen(content: dict | None, units: str) -> bool:
    """Whether a species holds COD or N, by its composition, else its unit."""
    if content is not None:
        return any(content.get(q) for q in ("COD", "N"))
    return states_currency(units, "COD") or states_currency(units, "N")


class _Carried:
    """The species an interface counts with one it reads (``carried_as``).

    Calling it adds each one's concentration to its pool's and returns the
    nitrogen it holds beyond what the pool holds per unit, which the interface
    maps with the biomass's: a richer organism makes more protein (and ammonia
    once no COD is left to hold it), a poorer one less. A content
    written with the model's nitrogen parameters follows them: it is linear in
    them, so its slopes are read once.
    """

    def __init__(self, model, read, carried_as, biomass, owner: str) -> None:
        self._pairs = _carried_pairs(model, read, carried_as, owner)
        if not self._pairs:
            return
        self._defaults = model.default_parameters()
        at_defaults = self._differences(model, self._defaults)
        names = [*_ASM1_NITROGEN.values(), *_ADM1_NITROGEN.values()]
        self._at = [model.param_index[n] for n in names if n in model.param_index]
        steps = [self._differences(model, self._defaults.at[k].add(1.0)) for k in self._at]
        for (species, pool), missing in zip(self._pairs, -at_defaults, strict=True):
            if model.species[pool] not in biomass and missing > 1e-12:
                raise ValueError(
                    f"{owner}: carried_as counts '{model.species[species]}' with "
                    f"'{model.species[pool]}', which holds {missing:.4g} more g N per unit: "
                    "nothing there can make that up. Count it with a species that holds no "
                    "more nitrogen than it does"
                )
        self._difference = jnp.asarray(at_defaults)
        self._slopes = jnp.asarray(np.array(steps) - at_defaults)

    def _differences(self, model, params) -> np.ndarray:
        """N per unit of each carried species less its pool's, in g N/g."""
        content = model.composition(params=params)
        names = model.species
        N = np.array([(content.get(name) or {}).get("N", 0.0) for name in names])
        return np.array([N[a] - N[b] for a, b in self._pairs])

    def __call__(self, C, scale, params):
        """``(C, excess)``: the pools with the carried species added, and the
        excess nitrogen per volume in the pools' working mass unit."""
        if not self._pairs:
            return C, 0.0
        change = (
            0.0
            if params is None
            else params[jnp.asarray(self._at)] - self._defaults[jnp.asarray(self._at)]
        )
        difference = self._difference + (0.0 if params is None else change @ self._slopes)
        excess = 0.0
        for k, (species, pool) in enumerate(self._pairs):
            added = C[species]
            C = C.at[pool].add(added)
            excess = excess + difference[k] * added * (1.0 if scale is None else scale[pool])
        return C, excess


class _NitrogenContents(NamedTuple):
    """Nitrogen contents (gN/gCOD) of the pools the interfaces map."""

    protein: jnp.ndarray
    composite: jnp.ndarray
    adm_biomass: jnp.ndarray
    adm_inert: jnp.ndarray
    asm_biomass: jnp.ndarray
    asm_inert: jnp.ndarray


def _nitrogen_parameters(model, contents: dict, units: str, to_g: float, side: str, owner: str):
    """``(field, index, factor)`` for each nitrogen content ``model`` must declare.

    ``factor`` takes the parameter's value, in the unit ``model`` declares for
    it, to gN/gCOD. Raises ``ValueError`` when ``model`` has no such parameter or
    declares it in a unit that measures something else; a unit that cannot be
    read is taken to be ``units``, with a warning.
    """
    found = []
    for field, name in contents.items():
        if name not in model.param_index:
            raise ValueError(
                f"{owner}: {side} model '{model.name}' has no parameter '{name}', the "
                f"nitrogen content the interface reads for its {field.replace('_', ' ')}."
            )
        declared = model.parameter_units.get(name, "")
        try:
            factor = conversion_factor(declared, units)
        except ValueError as exc:
            raise ValueError(
                f"{owner}: {side} model '{model.name}' declares parameter '{name}' in "
                f"'{declared}', which cannot be converted to the '{units}' the interface "
                f"reads it in: {exc}"
            ) from None
        if factor is None:
            warnings.warn(
                f"{owner}: cannot read the units '{declared}' that {side} model "
                f"'{model.name}' declares for parameter '{name}'; assuming '{units}'. "
                "Declare a parseable unit to have it converted.",
                stacklevel=5,
            )
            factor = 1.0
        found.append((field, model.param_index[name], factor * to_g))
    return found


class _NitrogenReader:
    """Reads the interface nitrogen contents from the connected models' parameters.

    Built once per translator: it checks that each model declares the
    nitrogen-content parameters the interface reads and finds the factor from
    each declared unit to gN/gCOD. Called with the two models' parameter vectors
    (``None`` for a model's defaults), it returns their contents, AD-clean in
    both vectors.

    Parameters
    ----------
    asm_model, adm_model : CompiledModel
        The ASM1 and the ADM1 model the interface connects.
    owner : str
        The interface's name, for error messages.
    """

    def __init__(self, asm_model: CompiledModel, adm_model: CompiledModel, owner: str) -> None:
        self._asm_defaults = asm_model.default_parameters()
        self._adm_defaults = adm_model.default_parameters()
        self._asm = _nitrogen_parameters(
            asm_model, _ASM1_NITROGEN, _ASM1_NITROGEN_UNITS, 1.0, "ASM1", owner
        )
        self._adm = _nitrogen_parameters(
            adm_model,
            _ADM1_NITROGEN,
            _ADM1_NITROGEN_UNITS,
            _G_N_PER_G_COD_PER_KMOL_N_PER_KG_COD,
            "ADM1",
            owner,
        )

    def __call__(self, asm_params=None, adm_params=None) -> _NitrogenContents:
        """The nitrogen contents for these parameter vectors (``None``: defaults)."""
        asm = self._asm_defaults if asm_params is None else asm_params
        adm = self._adm_defaults if adm_params is None else adm_params
        values = {field: adm[i] * factor for field, i, factor in self._adm}
        values.update({field: asm[i] * factor for field, i, factor in self._asm})
        return _NitrogenContents(**values)


def nitrogen_contents(kind: str, source: tuple, target: tuple) -> _NitrogenContents:
    """
    The nitrogen contents an interface reads from its connected models.

    Parameters
    ----------
    kind : str
        ``"asm1_to_adm1"`` or ``"adm1_to_asm1"``.
    source, target : tuple
        ``(model, params)`` of each side: the model and its parameter vector,
        shape ``(n_params,)``.

    Returns
    -------
    _NitrogenContents
        The contents, in g N per g COD.
    """
    asm, adm = (source, target) if kind == "asm1_to_adm1" else (target, source)
    return _NitrogenReader(asm[0], adm[0], kind)(asm[1], adm[1])


@dataclass
class ASM1toADM1:
    """ASM1 -> ADM1 interface (``asm2adm``).

    Parameters
    ----------
    source_model : CompiledModel
        ASM1 model (13 states).
    target_model : CompiledModel
        ADM1 model (BSM2 form, 26 liquid + 3 gas states).
    pH_adm : float
        Digester pH used in the inorganic-carbon / charge balance (default 7.0).
    T_op : float
        Operating temperature (K) of the digester/interface (default 308.15).
    """

    #: The species, by name, it reads from the source stream and writes into the target.
    SOURCE_SPECIES: ClassVar[tuple[str, ...]] = tuple(_ASM1_UNITS)
    TARGET_SPECIES: ClassVar[tuple[str, ...]] = tuple(_ADM1_UNITS)

    source_model: CompiledModel
    target_model: CompiledModel
    pH_adm: float = 7.0
    T_op: float = 308.15
    # The inorganic-carbon charge balance is evaluated at the digester pH. When
    # the plant can supply the digester's instantaneous (state-derived) pH it is
    # fed in via ``translate(..., digester_pH=...)``; ``pH_adm`` is the fallback
    # for a standalone call. This flag tells the plant to read the pH from the
    # destination (digester) unit's state each step.
    needs_dest_pH: bool = True

    # When True, raise at runtime (via ``eqx.error_if``, so it is jit/AD-safe) if
    # the electron-acceptor (O2 + NO3) COD demand exceeds the degradable COD it
    # draws from -- the pathological regime where the surplus is silently dropped
    # and COD is over-conserved (see the module docstring). Default False
    # reproduces the reference BSM2 behaviour exactly; opt in to assert that a feed
    # stays within the interface's intended near-anoxic regime.
    strict: bool = False
    strict_tol: float = 1e-6

    # Interface stoichiometric parameters (BSM2 defaults). The nitrogen contents
    # of the pools the models share are read from the models' parameters
    # (_NitrogenReader); ASM1 has none for its soluble inerts, so it is set here.
    CODequiv: float = 40.0 / 14.0
    fsni: float = 0.0  # gN/gCOD in SI (ASM1: 0)
    frlixs: float = 0.7  # lipid fraction of non-N XS
    frlibac: float = 0.4  # lipid fraction of non-N biomass
    frxs_adm: float = 0.68  # anaerobically degradable fraction of biomass
    fdegrade_adm: float = 0.0  # AS XI/XP degradable in AD (BSM2: 0)
    # {species the source model gained: the SOURCE_SPECIES it is counted with}
    carried_as: dict[str, str] | None = None

    R: float = 0.083145
    T_base: float = 298.15
    pK_w_base: float = 14.0
    pK_a_va_base: float = 4.86
    pK_a_bu_base: float = 4.82
    pK_a_pro_base: float = 4.88
    pK_a_ac_base: float = 4.76
    pK_a_co2_base: float = 6.35
    pK_a_IN_base: float = 9.25

    def __post_init__(self) -> None:
        if self.fdegrade_adm != 0.0:
            raise NotImplementedError(
                "ASM1toADM1 only implements fdegrade_adm = 0 (the BSM2 value); "
                "the biodegradable-inert composite cascade is not ported."
            )
        si = self.source_model.species_index
        self._si = si
        # Temperature-corrected pK's (van't Hoff), precomputed constants.
        factor = (1.0 / self.T_base - 1.0 / self.T_op) / (100.0 * self.R)
        self._pK_a_co2 = self.pK_a_co2_base - math.log10(math.exp(7646.0 * factor))
        self._pK_a_IN = self.pK_a_IN_base - math.log10(math.exp(51965.0 * factor))
        self._pK_w = self.pK_w_base - math.log10(math.exp(55900.0 * factor))
        # pH-independent charge-contribution factors read by translate. The
        # pH-dependent CO2 / inorganic-N / VFA factors are recomputed locally in
        # translate at the digester's instantaneous pH, so they do not live here.
        self._alfa_NH = 1.0 / 14000.0
        self._alfa_alk = -0.001
        self._alfa_NO = -1.0 / 14000.0
        # Target indices for assembling the ADM1 output vector by name.
        self._ti = self.target_model.species_index
        # Factors from the models' declared species units to the working units.
        self._source_scale = _unit_scales(self.source_model, _ASM1_UNITS, "source", "ASM1toADM1")
        self._target_scale = _unit_scales(self.target_model, _ADM1_UNITS, "target", "ASM1toADM1")
        self._nitrogen = _NitrogenReader(self.source_model, self.target_model, "ASM1toADM1")
        self._carried = _Carried(
            self.source_model, self.SOURCE_SPECIES, self.carried_as, ("XB_H", "XB_A"), "ASM1toADM1"
        )
        kept = (1.0 - self.frxs_adm) * float(self._nitrogen().adm_inert)
        for species, pool in (self.carried_as or {}).items():
            held = self.source_model.composition().get(species, {}).get("N", 0.0)
            if pool in ("XB_H", "XB_A") and held < kept:
                raise ValueError(
                    f"ASM1toADM1: carried_as counts '{species}' with '{pool}', but it holds "
                    f"{held:.4g} g N per unit, less than the {kept:.4g} the inert part of "
                    "that biomass keeps"
                )

    def _remove_electron_acceptor_demand(self, c: dict, fnbac):
        """Strip the O2 + NO3 electron-acceptor COD demand hierarchically from the
        degradable pools (SS, then XS, XBH, XBA).

        ``c`` holds the ASM1 inputs by species name and ``fnbac`` is the nitrogen
        content (gN/gCOD) of ASM1 biomass. Returns ``(ut_SS, ut_XS, ut_XBH,
        ut_XBA, ut_SNH)`` -- the residual pools, with ``ut_SNH`` the influent
        ammonia augmented by the nitrogen released from the consumed biomass.
        """
        SO, SNO, SS, XS = c["SO"], c["SNO"], c["SS"], c["XS"]
        XBH, XBA, SNH = c["XB_H"], c["XB_A"], c["SNH"]
        demand = SO + self.CODequiv * SNO
        taken = jnp.minimum(demand, SS)
        ut_SS = SS - taken
        demand = demand - taken
        taken = jnp.minimum(demand, XS)
        ut_XS = XS - taken
        demand = demand - taken
        taken = jnp.minimum(demand, XBH)
        ut_XBH = XBH - taken
        n_released = taken * fnbac
        demand = demand - taken
        taken = jnp.minimum(demand, XBA)
        ut_XBA = XBA - taken
        n_released = n_released + taken * fnbac
        demand = demand - taken
        ut_SNH = SNH + n_released  # N released from consumed biomass
        if self.strict:
            # `demand` > 0 here means the electron-acceptor demand outran every
            # degradable COD pool, so the surplus is about to be dropped (COD
            # over-conserved). Flag it; AD-/jit-safe, and ut_SNH flows to the
            # output so the check is not eliminated.
            ut_SNH = eqx.error_if(
                ut_SNH,
                demand > self.strict_tol,
                "ASM1toADM1(strict=True): electron-acceptor (O2+NO3) COD demand "
                "exceeds the degradable COD (SS+XS+XB_H+XB_A); the surplus is "
                "dropped and total COD is over-conserved. This is a non-anoxic / "
                "nitrate-heavy feed outside the interface's intended regime.",
            )
        return ut_SS, ut_XS, ut_XBH, ut_XBA, ut_SNH

    def _inorganic_carbon_charge(self, SNO, SNH, SALK, S_IN, pH):
        """Inorganic-carbon and strong-ion charge balance at the digester ``pH``.

        The only pH-dependent part of the mapping; everything else is a
        pH-independent COD/N partition. Returns ``(S_IC, S_cat, S_an)``.
        """
        alfa_co2 = -1.0 / (1.0 + 10 ** (self._pK_a_co2 - pH))
        alfa_IN = (10 ** (self._pK_a_IN - pH)) / (1.0 + 10 ** (self._pK_a_IN - pH))
        S_IC = (
            (SNO * self._alfa_NO + SNH * self._alfa_NH + SALK * self._alfa_alk) - (S_IN * alfa_IN)
        ) / alfa_co2
        ScatminusSan = S_IN * alfa_IN + S_IC * alfa_co2 + 10 ** (-self._pK_w + pH) - 10 ** (-pH)
        S_cat = jnp.maximum(ScatminusSan, 0.0)
        S_an = jnp.maximum(-ScatminusSan, 0.0)
        return S_IC, S_cat, S_an

    def _substrates_to_amino_acids_and_proteins(self, n, ut_SS, ut_XS, ut_SND, ut_XND):
        """Map soluble substrate to amino acids and slowly biodegradable substrate
        to proteins, each limited by the organic nitrogen available to it.

        ``SS`` becomes amino acids (``S_aa``) as far as ``SND`` supplies their
        nitrogen; ``XS`` becomes proteins (``X_pr``) as far as ``XND`` does, and
        its remainder is split between lipids and carbohydrates. Returns
        ``(saa, ut_SS, ut_SND, xpr1, xli1, xch1, ut_XND)``; ``n`` holds the
        nitrogen contents.
        """
        fnaa, frlixs = n.protein, self.frlixs
        saa = jnp.minimum(ut_SS, ut_SND / fnaa)
        ut_SS = ut_SS - saa
        ut_SND = ut_SND - saa * fnaa
        xpr1 = jnp.minimum(ut_XS, ut_XND / fnaa)
        rem = ut_XS - xpr1
        xli1 = frlixs * rem
        xch1 = (1.0 - frlixs) * rem
        ut_XND = ut_XND - xpr1 * fnaa
        return saa, ut_SS, ut_SND, xpr1, xli1, xch1, ut_XND

    def _biomass_to_proteins(self, n, biomass, ut_XND, extra_N: ArrayLike = 0.0):
        """Map the residual biomass (``XB_H + XB_A``) to proteins, inerts, lipids
        and carbohydrates.

        The non-degradable fraction becomes ADM1 particulate inerts. The biomass
        nitrogen not held by those inerts makes proteins; when it falls short of
        the degradable COD, protein nitrogen is drawn from the leftover ``XND``
        (branch A) and any COD still left over becomes lipids and carbohydrates.
        Otherwise all degradable COD is protein and the surplus nitrogen returns
        to ``XND``. Returns ``(biomass_nobio, xpr2, xli2, xch2, ut_XND)``; ``n``
        holds the nitrogen contents.
        """
        fnaa, fnbac, fxni = n.protein, n.asm_biomass, n.adm_inert
        frlibac, frxs_adm = self.frlibac, self.frxs_adm
        biomass_nobio = biomass * (1.0 - frxs_adm)  # -> ADM XI
        biomass_bioN = biomass * fnbac + extra_N - biomass_nobio * fxni
        xpr2_base = biomass_bioN / fnaa
        remCOD0 = biomass - biomass_nobio - xpr2_base
        condA = xpr2_base <= (biomass - biomass_nobio)
        # Branch A: draw extra protein-N from leftover XND.
        condB = (ut_XND / fnaa) > remCOD0
        xpr2_A = xpr2_base + jnp.where(condB, remCOD0, ut_XND / fnaa)
        remCOD_A = jnp.where(condB, 0.0, remCOD0 - ut_XND / fnaa)
        utXND_A = jnp.where(condB, ut_XND - remCOD0 * fnaa, 0.0)
        xli2_A = frlibac * remCOD_A
        xch2_A = (1.0 - frlibac) * remCOD_A
        # Branch not-A: all biomass COD is protein; surplus N back to XND.
        xpr2_nA = biomass - biomass_nobio
        utXND_nA = ut_XND + biomass * fnbac + extra_N - biomass_nobio * fxni - xpr2_nA * fnaa
        xpr2 = jnp.where(condA, xpr2_A, xpr2_nA)
        xli2 = jnp.where(condA, xli2_A, 0.0)
        xch2 = jnp.where(condA, xch2_A, 0.0)
        ut_XND = jnp.where(condA, utXND_A, utXND_nA)
        return biomass_nobio, xpr2, xli2, xch2, ut_XND

    def _soluble_inerts(self, n, SI, ut_SS, ut_SND, ut_XND, ut_SNH):
        """Map ASM1 soluble inerts to ADM1 soluble inerts.

        ADM1 soluble inerts carry nitrogen that ASM1's do not, so each unit of
        COD made inert draws its nitrogen from ``SND``, then ``XND``, then
        ``SNH``; the COD that finds no nitrogen becomes monosaccharides. Returns
        ``(inertS, ut_SS, ut_SND, ut_XND, ut_SNH)``; ``n`` holds the nitrogen
        contents.
        """
        fsni, fsni_adm = self.fsni, n.adm_inert
        inertS = SI * (fsni / fsni_adm)
        ut_SI = SI - SI * (fsni / fsni_adm)
        taken = jnp.minimum(ut_SI, ut_SND / fsni_adm)
        inertS = inertS + taken
        ut_SI = ut_SI - taken
        ut_SND = ut_SND - taken * fsni_adm
        taken = jnp.minimum(ut_SI, ut_XND / fsni_adm)
        inertS = inertS + taken
        ut_SI = ut_SI - taken
        ut_XND = ut_XND - taken * fsni_adm
        taken = jnp.minimum(ut_SI, ut_SNH / fsni_adm)
        inertS = inertS + taken
        ut_SI = ut_SI - taken
        ut_SNH = ut_SNH - taken * fsni_adm
        ut_SS = ut_SS + ut_SI  # leftover SI COD -> monosaccharides
        return inertS, ut_SS, ut_SND, ut_XND, ut_SNH

    def translate(self, C_source: jnp.ndarray, digester_pH=None) -> jnp.ndarray:
        """Map an ASM1 concentration vector to ADM1, with the models' default
        nitrogen contents (see :meth:`translate_with_parameters`)."""
        return self.translate_with_parameters(C_source, None, None, digester_pH=digester_pH)

    def translate_with_parameters(
        self, C_source: jnp.ndarray, source_params, target_params, digester_pH=None
    ) -> jnp.ndarray:
        """Map an ASM1 concentration vector to ADM1.

        Parameters
        ----------
        C_source : jax.Array, shape (n_source_species,)
            ASM1 concentrations, in the units the source model declares.
        source_params, target_params : jax.Array or None
            Parameter vectors of the ASM1 and the ADM1 model, from which the
            nitrogen contents ``i_XB``, ``N_aa`` and ``N_I`` are read; ``None``
            uses that model's defaults.
        digester_pH : float, optional
            The digester pH for the charge balance; ``pH_adm`` when ``None``.

        Returns
        -------
        jax.Array, shape (n_target_species,)
            ADM1 concentrations, in the units the target model declares.
        """
        n = self._nitrogen(asm_params=source_params, adm_params=target_params)
        C_source, carried_N = self._carried(C_source, self._source_scale, source_params)
        if self._source_scale is not None:
            C_source = C_source * self._source_scale
        si = self._si
        # ASM1 inputs in the working units (gCOD/m3 or gN/m3).
        c = {name: C_source[si[name]] for name in _ASM1_UNITS}

        # --- 1) Remove COD demand of O2 + NO3, hierarchically SS, XS, XBH, XBA.
        ut_SS, ut_XS, ut_XBH, ut_XBA, ut_SNH = self._remove_electron_acceptor_demand(
            c, n.asm_biomass
        )
        # --- 2, 3) SS -> amino acids, XS -> proteins, each limited by its N.
        saa, ut_SS, ut_SND, xpr1, xli1, xch1, ut_XND = self._substrates_to_amino_acids_and_proteins(
            n, ut_SS, ut_XS, c["SND"], c["XND"]
        )
        # --- 4) Biomass (XBH+XBA) -> Xpr + XI; remainder -> Xli/Xch.
        biomass_nobio, xpr2, xli2, xch2, ut_XND = self._biomass_to_proteins(
            n, ut_XBH + ut_XBA, ut_XND, carried_N
        )
        # --- 5) Particulate inerts XI, XP -> ADM XI (fdegrade_adm = 0).
        # XI and XP are untouched by the COD-demand removal, so use originals.
        inertX = c["XI"] + c["XP"]
        # --- 6) ASM SI -> ADM SI inert; N drawn from SND, XND, SNH; remainder -> sugar.
        inertS, ut_SS, ut_SND, ut_XND, ut_SNH = self._soluble_inerts(
            n, c["SI"], ut_SS, ut_SND, ut_XND, ut_SNH
        )

        # --- 7) Assemble ADM1 outputs (kgCOD/m3, kmol/m3).
        S_IN = (ut_SNH + ut_SND + ut_XND) / 14000.0
        # Charge balance for inorganic carbon, evaluated at the digester pH. BSM2
        # feeds the digester's own pH into this balance, so ``digester_pH`` (the
        # digester's instantaneous state-derived pH, supplied by the plant) is
        # used when available; the fixed ``pH_adm`` is the standalone fallback.
        # (VFA outputs are zero here.)
        pH = self.pH_adm if digester_pH is None else digester_pH
        S_IC, S_cat, S_an = self._inorganic_carbon_charge(c["SNO"], c["SNH"], c["SALK"], S_IN, pH)

        ti = self._ti
        out = jnp.zeros((self.target_model.n_species,))
        out = out.at[ti["S_su"]].set(ut_SS / 1000.0)
        out = out.at[ti["S_aa"]].set(saa / 1000.0)
        out = out.at[ti["S_IC"]].set(S_IC)
        out = out.at[ti["S_IN"]].set(S_IN)
        out = out.at[ti["S_I"]].set(inertS / 1000.0)
        out = out.at[ti["X_ch"]].set((xch1 + xch2) / 1000.0)
        out = out.at[ti["X_pr"]].set((xpr1 + xpr2) / 1000.0)
        out = out.at[ti["X_li"]].set((xli1 + xli2) / 1000.0)
        out = out.at[ti["X_I"]].set((biomass_nobio + inertX) / 1000.0)
        out = out.at[ti["S_cat"]].set(S_cat)
        out = out.at[ti["S_an"]].set(S_an)
        if self._target_scale is not None:
            out = out / self._target_scale
        return out


@dataclass
class ADM1toASM1:
    """ADM1 -> ASM1 interface (``adm2asm``).

    Maps the digester effluent back to the water line. ADM biomass becomes
    slowly-biodegradable ``XS`` (degradable fraction ``frxs_as``) plus inert
    ``XP``; the soluble organics collapse to ``SS`` (H2 and CH4 are stripped to
    gas and so leave the COD balance); ADM inerts map to ``XI``/``SI``;
    inorganic N becomes ``SNH``; and ``SALK`` comes from a charge balance at the
    digester pH. Nitrogen is conserved; COD is conserved apart from the stripped
    ``S_h2`` + ``S_ch4``.

    Parameters
    ----------
    source_model : CompiledModel
        ADM1 model (BSM2 form).
    target_model : CompiledModel
        ASM1 model.
    pH_adm, T_op : float
        Digester pH and operating temperature for the charge balance.
    """

    #: The species, by name, it reads from the source stream and writes into the target.
    SOURCE_SPECIES: ClassVar[tuple[str, ...]] = tuple(_ADM1_UNITS)
    TARGET_SPECIES: ClassVar[tuple[str, ...]] = tuple(_ASM1_UNITS)

    source_model: CompiledModel
    target_model: CompiledModel
    pH_adm: float = 7.0
    T_op: float = 308.15
    # The alkalinity (SALK) charge balance is evaluated at the digester pH. The
    # source of this map IS the digester, so the plant feeds the source unit's
    # state-derived pH via ``translate(..., digester_pH=...)``; ``pH_adm`` is the
    # standalone fallback.
    needs_src_pH: bool = True

    # The nitrogen contents of the pools the models share are read from the
    # models' parameters (_NitrogenReader); ASM1 has none for its soluble
    # inerts, so it is set here.
    fsni: float = 0.0  # gN/gCOD in SI (ASM1: 0)
    frxs_as: float = 0.79  # aerobically degradable fraction of AD biomass
    fdegrade_as: float = 0.0
    # {species the source model gained: the SOURCE_SPECIES it is counted with}
    carried_as: dict[str, str] | None = None

    R: float = 0.083145
    T_base: float = 298.15
    pK_w_base: float = 14.0
    pK_a_va_base: float = 4.86
    pK_a_bu_base: float = 4.82
    pK_a_pro_base: float = 4.88
    pK_a_ac_base: float = 4.76
    pK_a_co2_base: float = 6.35
    pK_a_IN_base: float = 9.25

    def __post_init__(self) -> None:
        if self.fdegrade_as != 0.0:
            raise NotImplementedError(
                "ADM1toASM1 only implements fdegrade_as = 0 (the BSM2 value)."
            )
        self._si = self.source_model.species_index
        self._ti = self.target_model.species_index
        factor = (1.0 / self.T_base - 1.0 / self.T_op) / (100.0 * self.R)
        self._pK_a_co2 = self.pK_a_co2_base - math.log10(math.exp(7646.0 * factor))
        self._pK_a_IN = self.pK_a_IN_base - math.log10(math.exp(51965.0 * factor))
        # pH-independent charge-contribution factors read by translate. The
        # pH-dependent CO2 / inorganic-N / VFA factors are recomputed locally in
        # translate at the digester's instantaneous pH, so they do not live here.
        self._alfa_NH = 1.0 / 14000.0
        self._alfa_alk = -0.001
        # Factors from the models' declared species units to the working units.
        self._source_scale = _unit_scales(self.source_model, _ADM1_UNITS, "source", "ADM1toASM1")
        self._target_scale = _unit_scales(self.target_model, _ASM1_UNITS, "target", "ADM1toASM1")
        self._nitrogen = _NitrogenReader(self.target_model, self.source_model, "ADM1toASM1")
        self._carried = _Carried(
            self.source_model, self.SOURCE_SPECIES, self.carried_as, _ADM1_BIOMASS, "ADM1toASM1"
        )

    def translate_scalars(self, scalars: dict) -> dict:
        """The effluent's scalars on the water line: back at the temperature the
        digester's feed had (:data:`~aquakin.plant.streams.FEED_T_SCALAR`).

        BSM2's interface assumes heat exchangers, so the water line never sees
        the digester's operating temperature: its output temperature is the
        one that entered the ASM-to-ADM interface. A stream that carries no
        feed temperature keeps its own.

        Parameters
        ----------
        scalars : dict[str, jax.Array]
            The digester effluent's scalars.

        Returns
        -------
        dict[str, jax.Array]
            The same, with ``T`` the feed temperature where one is carried.
        """
        feed_T = scalars.pop(FEED_T_SCALAR, None)
        if feed_T is not None:
            scalars["T"] = feed_T
        return scalars

    def translate(self, C_source: jnp.ndarray, digester_pH=None) -> jnp.ndarray:
        """Map an ADM1 concentration vector to ASM1, with the models' default
        nitrogen contents (see :meth:`translate_with_parameters`)."""
        return self.translate_with_parameters(C_source, None, None, digester_pH=digester_pH)

    def translate_with_parameters(
        self, C_source: jnp.ndarray, source_params, target_params, digester_pH=None
    ) -> jnp.ndarray:
        """Map an ADM1 concentration vector to ASM1.

        Parameters
        ----------
        C_source : jax.Array, shape (n_source_species,)
            ADM1 concentrations, in the units the source model declares.
        source_params, target_params : jax.Array or None
            Parameter vectors of the ADM1 and the ASM1 model, from which the
            nitrogen contents ``N_aa``, ``N_xc``, ``N_bac``, ``N_I`` and ``i_XP``
            are read; ``None`` uses that model's defaults.
        digester_pH : float, optional
            The digester pH for the charge balance; ``pH_adm`` when ``None``.

        Returns
        -------
        jax.Array, shape (n_target_species,)
            ASM1 concentrations, in the units the target model declares.
        """
        n = self._nitrogen(asm_params=target_params, adm_params=source_params)
        C_source, carried_N = self._carried(C_source, self._source_scale, source_params)
        if self._source_scale is not None:
            C_source = C_source * self._source_scale
        si = self._si
        g = lambda name: C_source[si[name]]
        S_su, S_aa, S_fa = g("S_su"), g("S_aa"), g("S_fa")
        S_va, S_bu, S_pro, S_ac = g("S_va"), g("S_bu"), g("S_pro"), g("S_ac")
        S_IC, S_IN, S_I = g("S_IC"), g("S_IN"), g("S_I")
        X_c, X_ch, X_pr, X_li = g("X_c"), g("X_ch"), g("X_pr"), g("X_li")
        X_su, X_aa, X_fa = g("X_su"), g("X_aa"), g("X_fa")
        X_c4, X_pro, X_ac, X_h2 = g("X_c4"), g("X_pro"), g("X_ac"), g("X_h2")
        X_I = g("X_I")

        fnaa, fnxc, fnbac, fxni = n.protein, n.composite, n.adm_biomass, n.asm_inert
        fsni, fsni_adm = self.fsni, n.adm_inert

        # Biomass -> XS (degradable) + XP (inert); N bookkeeping to S_IN.
        biomass = 1000.0 * (X_su + X_aa + X_fa + X_c4 + X_pro + X_ac + X_h2)  # gCOD/m3
        XPtemp = biomass * (1.0 - self.frxs_as)
        XStemp = biomass - XPtemp  # = biomass*frxs_as
        S_IN_adj = (
            S_IN + biomass * fnbac / 14000.0 - XPtemp * fxni / 14000.0 - XStemp * fnxc / 14000.0
        )

        # Inert XI (AD) -> XI (ASM); inert SI (AD) -> SI (ASM), N freed to S_IN.
        inertX = X_I * 1000.0
        inertS = S_I
        S_IN_adj = S_IN_adj + S_I * (fsni_adm - fsni) / 14.0
        S_IN_adj = S_IN_adj + carried_N / 14.0  # beyond the pools', kg N/m3

        # ASM outputs (gCOD/m3, gN/m3). Biomass/SO/SNO are zero.
        SI = inertS * 1000.0
        XS = (X_c + X_ch + X_pr + X_li) * 1000.0 + XStemp
        XP = XPtemp
        XI = inertX
        SS = (S_su + S_aa + S_fa + S_va + S_bu + S_pro + S_ac) * 1000.0  # S_h2/S_ch4 stripped
        SND = fnaa * 1000.0 * S_aa
        XND = fnxc * XStemp + fnxc * 1000.0 * X_c + fnaa * 1000.0 * X_pr
        SNH = S_IN_adj * 14000.0

        # Alkalinity charge balance, evaluated at the digester pH (fed back from
        # the digester state when available, else the fixed pH_adm). These are
        # the only pH-dependent terms; everything above is a pH-independent
        # COD/N partition.
        pH = self.pH_adm if digester_pH is None else digester_pH
        alfa_va = 1.0 / 208.0 * (-1.0 / (1.0 + 10 ** (self.pK_a_va_base - pH)))
        alfa_bu = 1.0 / 160.0 * (-1.0 / (1.0 + 10 ** (self.pK_a_bu_base - pH)))
        alfa_pro = 1.0 / 112.0 * (-1.0 / (1.0 + 10 ** (self.pK_a_pro_base - pH)))
        alfa_ac = 1.0 / 64.0 * (-1.0 / (1.0 + 10 ** (self.pK_a_ac_base - pH)))
        alfa_co2 = -1.0 / (1.0 + 10 ** (self._pK_a_co2 - pH))
        alfa_IN = (10 ** (self._pK_a_IN - pH)) / (1.0 + 10 ** (self._pK_a_IN - pH))
        SALK = (
            S_va * alfa_va
            + S_bu * alfa_bu
            + S_pro * alfa_pro
            + S_ac * alfa_ac
            + S_IC * alfa_co2
            + S_IN * alfa_IN
            - SNH * self._alfa_NH
        ) / self._alfa_alk

        ti = self._ti
        out = jnp.zeros((self.target_model.n_species,))
        out = out.at[ti["SI"]].set(SI)
        out = out.at[ti["SS"]].set(SS)
        out = out.at[ti["XI"]].set(XI)
        out = out.at[ti["XS"]].set(XS)
        out = out.at[ti["XP"]].set(XP)
        out = out.at[ti["SNH"]].set(SNH)
        out = out.at[ti["SND"]].set(SND)
        out = out.at[ti["XND"]].set(XND)
        out = out.at[ti["SALK"]].set(SALK)
        if self._target_scale is not None:
            out = out / self._target_scale
        return out
