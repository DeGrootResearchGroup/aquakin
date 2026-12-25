"""Pydantic models for YAML model files.

These models are used only at load time. Once a ``ModelSpec`` has been
validated, it is converted to a :class:`~aquakin.core.model.CompiledModel`
and Pydantic is not used again on the hot path.
"""

from __future__ import annotations

import math
import warnings
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationInfo, model_validator
from pydantic.types import AllowInfNan

# The valid keys, specials and fractions below are defined once, in core, by the
# runtime that consumes them, so the schema validators and the runtime builders
# can never disagree.
from aquakin.core.declared_composition import content_unit_issue
from aquakin.core.gases import GAS_LIBRARY as _GAS_LIBRARY
from aquakin.core.gases import VALID_VOLATILE_FRACTIONS as _VALID_VOLATILE_FRACTIONS
from aquakin.core.hints import did_you_mean
from aquakin.core.ion_pairs import COMPONENTS as ION_PAIR_COMPONENTS
from aquakin.core.ion_pairs import ION_PAIRS
from aquakin.core.parser import ParseError, parse_rate_expression
from aquakin.core.ph_solver import check_activity_model
from aquakin.core.phases import phase_from_name
from aquakin.core.precipitation import PH_SPECIALS as _PRECIP_PH_SPECIALS
from aquakin.core.precipitation import VALID_PRECIP_FRACTIONS as _VALID_PRECIP_FRACTIONS
from aquakin.core.speciation import VALID_TOTAL_KEYS as _VALID_TOTAL_KEYS
from aquakin.schema.precipitation import (
    _audit_speciation_molar_mass,
    _check_ion_pairs_without_speciation,
    _synthesize_precipitation_reactions,
)

# Re-exported: tests/unit/test_speciation_units_audit.py imports them from here.
from aquakin.schema.precipitation import _is_power_of_ten as _is_power_of_ten
from aquakin.schema.precipitation import _units_measure as _units_measure
from aquakin.schema.temperature_units import (
    declare_kelvin,
    omitted_block_scale_advisories,
    temperature_unit_findings,
)
from aquakin.utils.unit_convert import cod_per_unit, names_element_mass, states_currency


def _refuse_bool(value):
    """Refuse a YAML ``true`` / ``false`` where a number belongs.

    Pydantic's lax float takes a boolean as 1.0 / 0.0, so ``value: true`` would
    load as a parameter of 1.0 without comment.
    """
    if isinstance(value, bool):
        raise ValueError(f"expected a number, got the boolean {str(value).lower()}")
    return value


#: A number a model file may hold: finite (``.nan`` and ``.inf`` are refused, as
#: is a value that overflows, ``1e999``) and not a boolean. Every numeric field
#: of the schema uses it, so no NaN or infinity reaches a compiled model; a
#: ``composition:`` content keeps its own finiteness check, which names the
#: species and quantity, and refuses a boolean through ``_NotBool``.
#: ``AllowInfNan`` comes before the validator: pydantic 2.0 puts a ``Field``
#: constraint on the validator's schema, which refuses it.
Real = Annotated[float, AllowInfNan(False), BeforeValidator(_refuse_bool)]
_NotBool = Annotated[float, BeforeValidator(_refuse_bool)]


class ModelFileWarning(UserWarning):
    """Advisory: a model file loads, but something in it looks unintended.

    The base class of every warning model loading issues about the file itself
    (a positivity-limiter threshold above a consumed species' normal range,
    particulates in a TSS unit with no lumped TSS state, a ``speciation:`` /
    ``precipitation:`` block that disagrees with its species' units or its
    temperature scale). Such a model still runs, but on a path its author may
    not have meant, so declare what the message names. Filter them all with
    ``warnings.filterwarnings("ignore", category=aquakin.ModelFileWarning)``.
    """


class SpeciationUnitsWarning(ModelFileWarning):
    """Advisory: a ``speciation:`` / ``precipitation:`` ``molar_mass`` looks
    dimensionally inconsistent with the referenced species' declared ``units``.

    Emitted (as a warning, not an error) at model load. The relationship between
    a block's ``molar_mass`` (which converts the species' state value to mol/L
    via ``mol/L = state / molar_mass``) and the species' declared units lives
    only in a YAML comment, so a hand-edit that breaks it silently shifts the
    computed pH / saturation index. Filter it with
    ``warnings.filterwarnings("ignore", category=aquakin.SpeciationUnitsWarning)``.
    """


class ModelMeta(BaseModel):
    """Top-level model metadata (``model:`` block)."""

    model_config = ConfigDict(extra="forbid")

    name: str
    version: str = "1.0"
    description: str = ""
    references: list[str] = Field(default_factory=list)


#: The channels every stream carries beside its species: its flow and its
#: temperature. A stream's channels share one namespace (saved results'
#: ``<stream>.Q`` / ``<stream>.T`` / ``<stream>.<species>`` columns, an
#: influent's ``units:`` keys), so no species may take one of these names.
STREAM_CHANNELS = ("Q", "T")


class SpeciesSpec(BaseModel):
    """One entry of the ``species:`` list."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    units: str = "mol/L"
    default_concentration: Real = Field(default=0.0, ge=0.0)
    # Optional per-species content of conserved quantities, in the species' own
    # measure -- e.g. ``{COD: 1.0}`` for an organic (1 g COD per g COD),
    # ``{COD: -1.0}`` for dissolved oxygen, ``{COD: 1.0, N: i_XB}`` for biomass
    # whose N content is a parameter. Quantity names are free-form (``COD`` /
    # ``N`` / ``P`` / ``S`` / ``Fe`` / ``charge`` ...). A value is a number or an
    # expression of parameters and numbers (the stoichiometry coefficient
    # language). ``None`` means not declared; ``{}`` declares a species that
    # carries none. A model declares it on every species or on none.
    composition: dict[str, _NotBool | str] | None = None
    # Leave this species' COD out of the lab-COD convention (what a COD test
    # measures): oxidized nitrogen, whose COD only closes the electron balance.
    excluded_from_lab_cod: bool = False
    # What a nitrogen measurement takes this species for: ``oxidized`` (nitrate,
    # nitrite: NOx, not Kjeldahl), ``gas`` (dissolved N2, N2O, NO: in neither
    # TKN nor TN) or ``kjeldahl`` (Kjeldahl nitrogen such as hydroxylamine).
    # Undeclared, a species counts in TKN; the compiler warns when one carrying
    # nitrogen has a negative COD, the mark of an oxidized form.
    nitrogen_form: Literal["oxidized", "gas", "kjeldahl"] | None = None
    # A gas dissolved in the liquid (hydrogen, methane): a sample loses it before
    # it is analyzed, so a measured COD leaves it out whatever its content.
    dissolved_gas: bool = False
    # The model's lumped suspended solids state (ASM2d's XTSS, ASM3's XSS): the
    # TSS of its particulates, kept by its reactions. At most one species, which
    # is particulate.
    lumped_tss: bool = False
    # ``soluble``, ``particulate`` or ``gas`` (a gas-phase state the model
    # carries, such as a digester headspace); see aquakin.core.phases. When
    # omitted, a name starting with ``X`` is particulate and any other soluble.
    phase: Literal["soluble", "particulate", "gas"] | None = None

    @model_validator(mode="after")
    def _name_readable_in_brackets(self) -> SpeciesSpec:
        # A rate expression reads a species as ``[name]``; a name the parser
        # does not read back as itself (empty, or holding a space or a bracket)
        # could never be referenced.
        try:
            read = parse_rate_expression(f"[{self.name}]").species()
        except ParseError:
            read = set()
        if read != {self.name}:
            raise ValueError(
                f"species name {self.name!r} cannot be written as '[name]' in a rate "
                f"expression; use letters, digits, '_' and a trailing charge such as "
                f"'NH4+' or 'SO4-2'"
            )
        return self

    @model_validator(mode="after")
    def _name_not_a_stream_channel(self) -> SpeciesSpec:
        if self.name in STREAM_CHANNELS:
            raise ValueError(
                f"species name {self.name!r} is taken: a stream's {self.name!r} is its "
                f"{'flow' if self.name == 'Q' else 'temperature'}, and a species of that "
                f"name would be read as it in saved results and influents; rename the "
                f"species (e.g. {self.name + '_'!r})"
            )
        return self

    @model_validator(mode="after")
    def _composition_entries(self) -> SpeciesSpec:
        for q, v in (self.composition or {}).items():
            if not q:
                raise ValueError(f"species '{self.name}' has an empty composition quantity name")
            if isinstance(v, str):
                if not v.strip():
                    raise ValueError(
                        f"species '{self.name}' composition[{q!r}] is an empty expression"
                    )
            elif not math.isfinite(v):
                raise ValueError(
                    f"species '{self.name}' composition[{q!r}] must be finite; got {v}"
                )
        if self.excluded_from_lab_cod and "COD" not in (self.composition or {}):
            raise ValueError(
                f"species '{self.name}' sets excluded_from_lab_cod but its composition "
                f"declares no COD to leave out; give it a `composition:` with a COD entry"
            )
        if self.dissolved_gas and self.composition is None:
            raise ValueError(
                f"species '{self.name}' sets dissolved_gas but declares no composition; give "
                f"it a `composition:` (a model declares one on every species or on none)"
            )
        if self.dissolved_gas and self.phase in ("particulate", "gas"):
            raise ValueError(
                f"species '{self.name}' sets dissolved_gas but is in the {self.phase} phase; "
                f"a dissolved gas is soluble"
            )
        if self.nitrogen_form is not None and not (self.composition or {}).get("N"):
            raise ValueError(
                f"species '{self.name}' sets nitrogen_form but its composition declares no "
                f"nitrogen; give it a `composition:` with an N entry"
            )
        return self


class ConditionSpec(BaseModel):
    """One entry of the ``conditions:`` list."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    units: str = ""
    default: Real = 0.0


_VALID_TRANSFORMS = ("none", "positive_log", "logit")


class PriorSpec(BaseModel):
    """Optional Gaussian prior on a parameter, in physical space.

    Declare the prior either with an explicit ``mean`` + ``std`` (e.g. a
    measured value with reported uncertainty), or with a literature
    ``range: [lo, hi]`` which is converted to a Gaussian centred on the range
    midpoint with ``std = (hi - lo) / 4`` (so the reported range spans about
    ``+-2 sigma``, i.e. ~95% of the prior mass). Used by
    :func:`aquakin.calibrate` to regularise the fit toward literature values,
    which makes otherwise non-identifiable parameter combinations well-posed.
    """

    model_config = ConfigDict(extra="forbid")

    dist: str = "gaussian"
    mean: Real | None = None
    std: Real | None = None
    range: tuple[Real, Real] | None = None

    @model_validator(mode="after")
    def _validate(self) -> PriorSpec:
        if self.dist != "gaussian":
            raise ValueError(f"prior.dist must be 'gaussian', got {self.dist!r}")
        has_mean_std = self.mean is not None and self.std is not None
        if has_mean_std == (self.range is not None):
            raise ValueError("prior must declare exactly one of {mean and std} or {range}")
        if self.std is not None and has_mean_std and self.std <= 0.0:
            raise ValueError(f"prior std must be > 0, got {self.std}")
        if self.range is not None:
            low, high = self.range
            if not (low < high):
                raise ValueError(f"prior range must satisfy low < high, got {self.range}")
        return self

    def resolved(self) -> tuple[float, float]:
        """Return the Gaussian ``(mean, std)`` in physical space."""
        if self.range is not None:
            low, high = self.range
            return (0.5 * (low + high), (high - low) / 4.0)
        assert self.mean is not None and self.std is not None, "the validator requires them"
        return (float(self.mean), float(self.std))


class TemperatureCorrectionSpec(BaseModel):
    """Optional Arrhenius-style temperature correction on a rate constant.

    When present, the parameter is multiplied by ``theta**(T - ref_T)`` during
    rate evaluation, where ``T`` is read from the ``condition`` field. The
    parameter ``value`` is therefore the value *at* ``ref_T`` (the correction is
    unity there). ``ref_T`` is in the same units as the temperature condition
    (Kelvin for the ASM/ADM models), and a difference is used, so Kelvin and
    Celsius give the same ``theta``.

    ``theta`` is the per-degree factor; for a parameter measured as ``p_hi`` at
    ``T_hi`` and ``p_lo`` at ``T_lo`` it is ``(p_hi / p_lo) ** (1 / (T_hi -
    T_lo))``. The correction is confined to the rate constants — it never
    touches stoichiometric (yield / composition) parameters.

    ``theta`` may also be the **name of a model parameter** (a string). The
    factor is then read from the parameter vector at evaluation, so ``theta`` can
    be calibrated, differentiated, and included in the sensitivity and
    identifiability tools like any other parameter. A reaction-local name is
    looked up in the owning reaction first, then among the model-level
    parameters. Several rate constants may share one ``theta`` parameter.
    """

    model_config = ConfigDict(extra="forbid")

    theta: Real | str
    ref_T: Real
    condition: str = "T"

    @model_validator(mode="after")
    def _theta_positive(self) -> TemperatureCorrectionSpec:
        if isinstance(self.theta, str):
            if not self.theta.strip():
                raise ValueError("temperature.theta must be a number or a parameter name")
            return self
        if self.theta <= 0.0:
            raise ValueError(f"temperature.theta must be > 0; got {self.theta}")
        return self


class ParameterSpec(BaseModel):
    """One entry of a reaction's ``parameters:`` block."""

    model_config = ConfigDict(extra="forbid")

    value: Real
    units: str = ""
    description: str = ""
    bounds: tuple[Real, Real] | None = None
    transform: str = "none"
    prior: PriorSpec | None = None
    temperature: TemperatureCorrectionSpec | None = None
    # The literature source of ``value``, as free text (a citation, ideally one
    # of the model's ``references``). Empty falls back to the file's
    # ``parameters_reference``. Advisory: nothing at run time reads it.
    reference: str = ""

    @model_validator(mode="after")
    def _bounds_bracket_value(self) -> ParameterSpec:
        if self.bounds is not None:
            low, high = self.bounds
            if not (low <= high):
                raise ValueError(f"bounds must satisfy low <= high, got {self.bounds}")
            if not (low <= self.value <= high):
                raise ValueError(f"parameter value {self.value} is outside bounds {self.bounds}")
        return self

    @model_validator(mode="after")
    def _transform_known(self) -> ParameterSpec:
        if self.transform not in _VALID_TRANSFORMS:
            raise ValueError(
                f"transform must be one of {_VALID_TRANSFORMS}, got {self.transform!r}"
            )
        if self.transform == "positive_log" and self.value <= 0.0:
            raise ValueError(f"transform 'positive_log' requires value > 0; got {self.value}")
        if self.transform == "logit" and not (0.0 < self.value < 1.0):
            raise ValueError(f"transform 'logit' requires 0 < value < 1; got {self.value}")
        if self.bounds is not None:
            low, high = self.bounds
            if self.transform == "positive_log" and low <= 0.0:
                raise ValueError(
                    f"transform 'positive_log' requires bounds above 0, whose log is "
                    f"finite; got {self.bounds}"
                )
            if self.transform == "logit" and not (low >= 0.0 and high <= 1.0):
                raise ValueError(
                    f"transform 'logit' maps onto (0, 1), so its bounds must lie in "
                    f"[0, 1]; got {self.bounds}"
                )
        return self

    @model_validator(mode="after")
    def _prior_centred_within_bounds(self) -> ParameterSpec:
        if self.prior is None or self.bounds is None:
            return self
        mean, _ = self.prior.resolved()
        low, high = self.bounds
        if not (low <= mean <= high):
            raise ValueError(
                f"the prior is centred on {mean}, outside the parameter's bounds "
                f"{self.bounds}, which no fit can reach"
            )
        return self


class ReactionSpec(BaseModel):
    """One entry of the ``reactions:`` list."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    reference: str = ""
    rate: str
    parameters: dict[str, ParameterSpec] = Field(default_factory=dict)
    # Each stoichiometric coefficient may be a literal numeric value OR a
    # string expression in the rate-expression grammar that depends only on
    # parameters (no species, conditions, or domain functions). String
    # entries are evaluated at compile / solve time using the actual
    # parameter values, which means yield / N-content / fraction
    # coefficients can be calibrated alongside the kinetic constants.
    #
    # The sentinel string ``auto`` (or ``?``) marks a coefficient to be SOLVED
    # from the declared conservation laws (this reaction's ``conserved_for``, or
    # the model default) instead of written by hand -- so a
    # conservation-determined coefficient cannot be written wrong. The other
    # participating coefficients must be numeric literals (their balance is solved
    # numerically at compile time), and every participating species must carry the
    # relevant ``composition:`` content.
    stoichiometry: dict[str, Real | str] = Field(default_factory=dict)
    # Conserved quantities (e.g. ``[COD, N, P]``) used to solve any ``auto``
    # coefficient in this reaction. ``None`` (the default) falls back to the
    # model-level ``conserved_for``.
    conserved_for: list[str] | None = None
    # A written reason this reaction's rate is knowingly dimensionally
    # unconventional (e.g. a molar mass written as a bare number). A non-empty
    # value moves the reaction's ``check_units`` findings out of the default
    # result, keeping them visible with ``include_acknowledged=True``.
    units_acknowledged: str = ""
    # Per conserved quantity (``COD``, ``N``, ...), a written reason this
    # reaction knowingly does not conserve it (a gas leaving through an open
    # boundary, concentrations in two volumes). A non-empty reason moves that
    # quantity's ``check_conservation`` finding out of the default result,
    # keeping it visible with ``include_acknowledged=True``; an empty one
    # acknowledges nothing, so a model that ``extends:`` this one can drop an
    # acknowledgement it inherits.
    conservation_acknowledged: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _stoichiometry_non_empty(self) -> ReactionSpec:
        if not self.stoichiometry:
            raise ValueError(
                f"Reaction '{self.name}' must declare at least one species in "
                f"its stoichiometry; an empty stoichiometry would be a no-op."
            )
        # The "all coefficients are zero" check applies only when every
        # entry is a numeric literal — string expressions may still evaluate
        # non-zero depending on parameter values.
        all_numeric = all(isinstance(coef, (int, float)) for coef in self.stoichiometry.values())
        if all_numeric and all(coef == 0 for coef in self.stoichiometry.values()):
            raise ValueError(
                f"Reaction '{self.name}' has all-zero stoichiometric "
                f"coefficients; this reaction would contribute nothing to dC/dt."
            )
        return self


class TotalSpec(BaseModel):
    """One acid/base total in a ``speciation.totals`` entry."""

    model_config = ConfigDict(extra="forbid")

    species: str
    molar_mass: Real = Field(gt=0.0)


class StrongIonSpec(BaseModel):
    """One fully-dissociated strong ion in ``speciation.strong_anions`` or
    ``speciation.strong_cations``. ``charge`` is the magnitude (positive); the
    list it appears in fixes the sign (anionic vs cationic)."""

    model_config = ConfigDict(extra="forbid")

    species: str
    molar_mass: Real = Field(gt=0.0)
    charge: Real = Field(gt=0.0)


class SpeciationSpec(BaseModel):
    """Optional ``speciation:`` block declaring a state-derived pH field.

    Maps state species onto the acid/base totals consumed by the
    charge-balance pH solver. The produced field (default ``pH``) is computed
    from the instantaneous state on every RHS evaluation and made available to
    ``{pH}`` / ``pH_switch(...)`` rate expressions.
    """

    model_config = ConfigDict(extra="forbid")

    field: str = "pH"
    temperature_field: str = "T"
    temperature_units: str = "celsius"
    z_cation_eq: Real | dict[str, str] = 0.0
    # 20 bisection-worst-case steps narrow the bracket to about 1e-6 in ln[H+];
    # fewer return an unconverged pH with nothing to say so.
    n_iter: int = Field(default=40, ge=20)
    activity_model: str = "none"
    # If set, also produce the self-consistent solution ionic strength under this
    # field name, so a precipitation block can share it (see PrecipitationSpec).
    ionic_strength_field: str | None = None
    totals: dict[str, TotalSpec] = Field(default_factory=dict)
    strong_anions: list[StrongIonSpec] = Field(default_factory=list)
    strong_cations: list[StrongIonSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate(self) -> SpeciationSpec:
        if self.temperature_units not in ("celsius", "kelvin"):
            raise ValueError(
                f"temperature_units must be 'celsius' or 'kelvin', got {self.temperature_units!r}"
            )
        check_activity_model(self.activity_model, "speciation.activity_model")
        unknown = set(self.totals) - set(_VALID_TOTAL_KEYS)
        if unknown:
            raise ValueError(
                f"speciation.totals has unknown systems {sorted(unknown)}; "
                f"valid keys are {_VALID_TOTAL_KEYS}"
            )
        if isinstance(self.z_cation_eq, dict) and set(self.z_cation_eq) != {"condition"}:
            raise ValueError("speciation.z_cation_eq mapping must have exactly the key 'condition'")
        return self


class GasEntrySpec(BaseModel):
    """One dissolved species in a ``gases:`` block.

    ``gas`` names a gas of the built-in library, whose solubility and
    diffusivity apply unless ``henry``, ``henry_temperature`` or ``kL_ratio``
    override them.
    """

    model_config = ConfigDict(extra="forbid")

    gas: str
    molar_mass: Real = Field(gt=0.0)
    volatile_fraction: str | None = None
    henry: Real | None = Field(default=None, gt=0.0)
    henry_temperature: Real | None = None
    kL_ratio: Real | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _validate(self) -> GasEntrySpec:
        if self.gas not in _GAS_LIBRARY:
            raise ValueError(
                f"gases: unknown gas {self.gas!r}{did_you_mean(self.gas, _GAS_LIBRARY)}; the "
                f"library has {sorted(_GAS_LIBRARY)}."
            )
        if (
            self.volatile_fraction is not None
            and self.volatile_fraction not in _VALID_VOLATILE_FRACTIONS
        ):
            raise ValueError(
                f"gases: volatile_fraction must be one of {_VALID_VOLATILE_FRACTIONS}; got "
                f"{self.volatile_fraction!r}."
            )
        return self


class GasesSpec(BaseModel):
    """Optional ``gases:`` block: which species are dissolved gases.

    The units that own a gas phase (aeration, a digester headspace) transfer
    these species; the model itself carries no gas phase. See
    :mod:`aquakin.core.gases`.
    """

    model_config = ConfigDict(extra="forbid")

    temperature_field: str = "T"
    temperature_units: str = "kelvin"
    pH_field: str | None = None
    species: dict[str, GasEntrySpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate(self) -> GasesSpec:
        if self.temperature_units not in ("celsius", "kelvin"):
            raise ValueError(
                "gases.temperature_units must be 'celsius' or 'kelvin', got "
                f"{self.temperature_units!r}"
            )
        return self


def _check_limiter_species(limiter: PositivityLimiterSpec | None, species_set: set[str]) -> None:
    """Refuse a ``positivity_limiter`` entry that names no species, and one both
    given a threshold and excluded."""
    if limiter is None:
        return
    for sp in limiter.thresholds:
        if sp not in species_set:
            raise ValueError(
                f"positivity_limiter.thresholds names undeclared species '{sp}'."
                f"{did_you_mean(sp, species_set)}"
            )
        if sp in limiter.exclude:
            raise ValueError(
                f"positivity_limiter gives '{sp}' a threshold and also excludes it; "
                "an excluded species is never throttled, so give it one or the other."
            )
    for sp in limiter.exclude:
        if sp not in species_set:
            raise ValueError(
                f"positivity_limiter.exclude names undeclared species '{sp}'."
                f"{did_you_mean(sp, species_set)}"
            )


def _warn_limiter_threshold(limiter: PositivityLimiterSpec | None, species, reactions) -> None:
    """Warn when the limiter's threshold sits above a consumed species' default.

    The threshold is absolute, in each species' own units, so the default
    ``1e-3`` throttles a mol/L model's reactants across their whole normal
    range. A species some reaction consumes (a negative numeric coefficient)
    whose declared ``default_concentration`` is positive but below the
    threshold, and that neither ``thresholds`` nor ``exclude`` lists, is the sign of that. A
    threshold the model sets itself is taken as chosen and not warned about.
    """
    if limiter is None or "threshold" in limiter.model_fields_set:
        return
    consumed = {
        sp
        for rxn in reactions
        for sp, coef in rxn.stoichiometry.items()
        if isinstance(coef, (int, float)) and coef < 0
    }
    low = sorted(
        s.name
        for s in species
        if s.name in consumed
        and s.name not in limiter.exclude
        and s.name not in limiter.thresholds
        and 0.0 < s.default_concentration < limiter.threshold
    )
    if low:
        warnings.warn(
            f"positivity_limiter: the default threshold {limiter.threshold!r} is above the "
            f"default_concentration of the consumed species {low}, so the limiter "
            "throttles their reactions across their normal range. Set "
            "positivity_limiter.threshold in the model's concentration units, give "
            "these species their own under positivity_limiter.thresholds, or list "
            "them under positivity_limiter.exclude.",
            ModelFileWarning,
            stacklevel=2,
        )


class PopulationSpec(BaseModel):
    """One entry of the optional ``populations:`` block: a microbial population.

    ``biomass`` is the species that is its active biomass, ``stores`` the
    internal storage species it keeps, ``substrates`` the species it grows on
    (wherever its biomass grows, one of them is consumed) and ``may_produce``
    the oxidized nitrogen species it may produce (a nitrifier's nitrite or
    nitrate). ``store_limits`` maps a store to the largest ratio of store to
    biomass the model's rates are written for: a model-level parameter's name,
    or a positive number. The block is metadata: the rates never read it.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    biomass: str
    stores: list[str] = Field(default_factory=list)
    substrates: list[str] = Field(min_length=1)
    may_produce: list[str] = Field(default_factory=list)
    store_limits: dict[str, str | Annotated[Real, Field(gt=0.0)]] = Field(default_factory=dict)
    description: str = ""


def _check_store_limits(pop: PopulationSpec, parameters: set[str]) -> None:
    """Refuse a ``store_limits`` entry whose key is not one of the population's
    stores, or whose value names no model-level parameter."""
    for store, limit in pop.store_limits.items():
        if store not in pop.stores:
            raise ValueError(
                f"Population '{pop.name}' store_limits names '{store}', which is not one of "
                f"its stores {pop.stores}.{did_you_mean(store, set(pop.stores))}"
            )
        if isinstance(limit, str) and limit not in parameters:
            raise ValueError(
                f"Population '{pop.name}' store_limits gives '{store}' the limit '{limit}', "
                f"which is not a model-level parameter.{did_you_mean(limit, parameters)}"
            )


def _check_populations(
    populations: list[PopulationSpec], species_set: set[str], parameters: set[str]
) -> None:
    """Refuse a ``populations:`` block that names an undeclared species, repeats
    a name, gives two populations one biomass, lists a population's biomass
    among its own stores or substrates, or gives a store limit that is not one
    of its stores or names no model-level parameter."""
    names = [p.name for p in populations]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate population names: {names}")
    owner: dict[str, str] = {}
    for pop in populations:
        fields = {
            "biomass": [pop.biomass],
            "stores": pop.stores,
            "substrates": pop.substrates,
            "may_produce": pop.may_produce,
        }
        for field_name, entries in fields.items():
            for sp in entries:
                if sp not in species_set:
                    raise ValueError(
                        f"Population '{pop.name}' {field_name} names undeclared species "
                        f"'{sp}'.{did_you_mean(sp, species_set)}"
                    )
        if pop.biomass in owner:
            raise ValueError(
                f"Populations '{owner[pop.biomass]}' and '{pop.name}' both declare "
                f"'{pop.biomass}' as their biomass; each biomass species belongs to "
                f"one population."
            )
        owner[pop.biomass] = pop.name
        if pop.biomass in pop.stores or pop.biomass in pop.substrates:
            raise ValueError(
                f"Population '{pop.name}' lists its biomass '{pop.biomass}' among its "
                f"own stores or substrates."
            )
        _check_store_limits(pop, parameters)


class PositivityLimiterSpec(BaseModel):
    """Optional ``positivity_limiter:`` block.

    Throttles each process as a whole as its most-depleted reactant falls below
    ``threshold``, preventing negative states and the stiffness they cause while
    keeping every reaction balanced. ``threshold`` is read in each species' own
    unit; ``thresholds`` gives a named species its own, for one whose unit makes
    the shared number a level it normally reaches. ``exclude`` lists species the limiter does
    not count as depleted: one whose normal range lies below ``threshold`` in
    its own units (a dissolved metal held near its solubility, dissolved
    hydrogen), where throttling would hold its consumers back.
    """

    model_config = ConfigDict(extra="forbid")

    threshold: Real = Field(default=1.0e-3, gt=0.0)
    thresholds: dict[str, Annotated[Real, Field(gt=0.0)]] = Field(default_factory=dict)
    exclude: list[str] = Field(default_factory=list)


class MineralIonSpec(BaseModel):
    """One constituent ion of a mineral in ``precipitation.minerals[].ions``.

    ``count`` is the ion's stoichiometric number in the mineral formula (e.g. 3
    for Ca in Ca3(PO4)2); ``charge`` its charge magnitude (for the activity
    coefficient). ``fraction`` selects how the free activity is obtained: an
    acid/base system (``carbonate``/``phosphate``/``ammonia``/``sulfide``) takes
    the species total times its de/protonated fraction at pH; ``proton`` is H+
    (activity = 10^-pH) and ``hydroxide`` is OH- (activity = Kw/[H+]), neither
    taking a ``species``; omitting it makes the ion a fully-free cation (the
    species total taken as the free ion).
    """

    model_config = ConfigDict(extra="forbid")

    species: str | None = None
    molar_mass: Real = Field(default=1.0, gt=0.0)
    count: int = Field(gt=0)
    charge: Real = Field(ge=0.0)
    fraction: str | None = None


class PrecipitationActivitySpec(BaseModel):
    """One free-ion activity in ``precipitation.activities``, exposed as a
    condition field a rate can read.

    The field ``name`` holds the ion's free activity (mol/L) at the current
    state, computed as a mineral's ion is: the ``species`` total (``molar_mass``
    converts it to mol/L) times the ``fraction`` present as this ion at the pH,
    times its activity coefficient for ``charge``. ``fraction`` is any
    acid/base form a mineral ion may use, including ``dihydrogen_phosphate``
    (H2PO4-) and ``hydrogen_phosphate`` (HPO4 2-), or omitted for a free ion;
    not a pH special, whose activity the pH already gives. The field is
    read-only: it adds nothing to the ionic strength.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    species: str
    molar_mass: Real = Field(default=1.0, gt=0.0)
    charge: Real = Field(ge=0.0)
    fraction: str | None = None


class IonPairComponentSpec(BaseModel):
    """The species a paired component's total is read from (``molar_mass``
    converts its state to mol/L)."""

    model_config = ConfigDict(extra="forbid")

    species: str
    molar_mass: Real = Field(default=1.0, gt=0.0)


class IonPairsSpec(BaseModel):
    """``precipitation.ion_pairs``: the aqueous ion pairs that lower the free ions.

    ``components`` maps each paired component (``Ca``, ``Mg``, ``carbonate``,
    ``phosphate``) to the species holding its total; ``pairs`` names the pairs
    to form, from :data:`aquakin.core.ion_pairs.ION_PAIRS` (``CaCO3``,
    ``CaHCO3``, ``CaOH``, ``CaHPO4``, ``CaH2PO4``, ``CaPO4``, ``MgPO4``,
    ``MgHPO4``, ``MgH2PO4``, ``MgOH``). Every mineral ion and ``activities:``
    field of a paired species then reads its unpaired share, and the ionic
    strength counts the charged pairs.
    """

    model_config = ConfigDict(extra="forbid")

    components: dict[str, IonPairComponentSpec]
    pairs: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate(self) -> IonPairsSpec:
        unknown = [c for c in self.components if c not in ION_PAIR_COMPONENTS]
        if unknown:
            raise ValueError(
                f"ion_pairs component(s) {unknown} unknown; valid: {ION_PAIR_COMPONENTS}."
            )
        if len(set(self.pairs)) != len(self.pairs):
            raise ValueError(f"duplicate ion pairs: {self.pairs}")
        for name in self.pairs:
            if name not in ION_PAIRS:
                raise ValueError(
                    f"ion pair {name!r} is not in the library; valid: {sorted(ION_PAIRS)}."
                )
            pair = ION_PAIRS[name]
            missing = [c for c in (pair.cation, pair.ligand) if c and c not in self.components]
            if missing:
                raise ValueError(
                    f"ion pair {name!r} needs the component(s) {missing}: declare the "
                    f"species holding each total under ion_pairs.components."
                )
        used = {c for name in self.pairs for c in (ION_PAIRS[name].cation, ION_PAIRS[name].ligand)}
        unused = [c for c in self.components if c not in used]
        if unused:
            raise ValueError(f"ion_pairs component(s) {unused} are in no declared pair.")
        species = [c.species for c in self.components.values()]
        if len(set(species)) != len(species):
            raise ValueError(f"ion_pairs components share a species: {species}")
        return self


class MineralSpec(BaseModel):
    """One mineral in a ``precipitation.minerals`` list.

    With the default ``mode: kinetic`` the mineral precipitates / dissolves at
    ``rate_constant * [solid] * sign(sigma) * |sigma|^order`` driven by the
    supersaturation ``sigma`` of the ion-activity product against ``Ksp``,
    exposing the rate factor ``R_<name>``. ``supersaturation_form: bounded``
    swaps the power law for the bounded driver ``tanh(SI/(2 nu) ln10)`` (a ``~k``
    rate Jacobian, for a differentiable dynamic solve of an ultra-insoluble
    mineral). ``pKsp`` is at the reference temperature; ``dH_sp`` is the enthalpy
    of dissolution (J/mol) that van't Hoff-corrects ``Ksp`` with temperature (0,
    the default, leaves ``Ksp`` temperature-independent).

    Declaring ``solid`` (the precipitate species) and ``rate_constant`` makes the
    kinetic precipitation **reaction auto-derived**: the engine consumes each
    constituent ion's ``species`` at ``-count * molar_mass / solid_molar_mass``
    (``-count`` when they share their units) and produces ``solid`` at ``+1``,
    with rate ``rate_constant * [solid] * {R_<name>}`` (so the stoichiometry is not
    written a second time). ``solid`` and ``rate_constant`` are set together or
    both omitted (the reaction is then hand-written, referencing ``{R_<name>}``).

    With ``mode: equilibrium`` the mineral is solved to its algebraic saturation
    equilibrium (``IAP = Ksp`` with complementarity, coupled across all
    equilibrium minerals); the engine exposes the equilibrium phase amount
    ``Xeq_<name>`` (in the solid's units) and the reaction is the hand-written
    relaxation toward it. ``solid`` is required (the phase reported), ``order`` /
    ``supersaturation_form`` are unused, and there is no ``rate_constant``."""

    model_config = ConfigDict(extra="forbid")

    name: str
    pKsp: Real
    order: Real = Field(default=1.0, gt=0.0)
    dH_sp: Real = 0.0  # enthalpy of dissolution (J/mol); van't Hoff Ksp(T)
    mode: str = "kinetic"  # "kinetic" (default) or "equilibrium"
    supersaturation_form: str = "power"  # kinetic mode: "power" or "bounded"
    ions: list[MineralIonSpec] = Field(min_length=1)
    solid: str | None = None  # precipitate species
    rate_constant: ParameterSpec | None = None  # crystallisation rate coefficient
    # Converts the solid's state to mol/L of formula units; omitted, the ions' shared molar_mass.
    solid_molar_mass: Real | None = Field(default=None, gt=0.0)

    @model_validator(mode="after")
    def _ions_listed_once(self) -> MineralSpec:
        seen = set()
        for ion in self.ions:
            key = (ion.species, ion.fraction)
            if key in seen:
                what = ion.species if ion.species is not None else ion.fraction
                raise ValueError(
                    f"mineral '{self.name}' lists the ion {what!r} twice; give it once, "
                    f"with its 'count' in the formula"
                )
            seen.add(key)
        return self

    @model_validator(mode="after")
    def _validate_mode(self) -> MineralSpec:
        if self.mode not in ("kinetic", "equilibrium"):
            raise ValueError(
                f"mineral '{self.name}' mode must be 'kinetic' or 'equilibrium'; got {self.mode!r}."
            )
        if self.supersaturation_form not in ("power", "bounded"):
            raise ValueError(
                f"mineral '{self.name}' supersaturation_form must be 'power' or "
                f"'bounded'; got {self.supersaturation_form!r}."
            )
        if self.mode == "kinetic" and self.supersaturation_form == "power" and self.order < 1.0:
            # The power driver sign(sigma)*|sigma|^order has derivative
            # order*|sigma|^(order-1) -> infinity as sigma -> 0 (at SI = 0, i.e.
            # equilibrium) when order < 1, so the rate Jacobian is unbounded there
            # and any sensitivity through the equilibrium is non-finite. order >= 1
            # keeps it finite; the 'bounded' (tanh) form has no such restriction.
            raise ValueError(
                f"mineral '{self.name}' has order={self.order} < 1 with the "
                f"'power' supersaturation form, whose rate gradient is infinite at "
                f"saturation (SI=0); use order >= 1, or supersaturation_form: "
                f"'bounded'."
            )
        if self.mode == "equilibrium":
            if self.solid is None:
                raise ValueError(
                    f"equilibrium-mode mineral '{self.name}' needs a 'solid:' "
                    f"species (the phase its equilibrium amount Xeq_{self.name} is "
                    f"reported for)."
                )
            if self.rate_constant is not None:
                raise ValueError(
                    f"equilibrium-mode mineral '{self.name}' takes no "
                    f"'rate_constant' (its reaction is the relaxation toward "
                    f"Xeq_{self.name}, written by hand)."
                )
        elif (self.solid is None) != (self.rate_constant is None):
            raise ValueError(
                f"mineral '{self.name}': 'solid' and 'rate_constant' must be set "
                f"together (they auto-derive the precipitation reaction), or both "
                f"omitted (the reaction is written by hand)."
            )
        return self


class PrecipitationSpec(BaseModel):
    """Optional ``precipitation:`` block declaring SI-driven mineral precipitation.

    Exposes, per mineral, a saturation index ``SI_<name>`` and a supersaturation
    rate factor ``R_<name>`` as condition fields, computed from the state and the
    system pH (a condition -- e.g. produced by a ``speciation:`` block) on every
    RHS evaluation. A precipitation reaction reads ``{R_<name>}`` in its rate.
    """

    model_config = ConfigDict(extra="forbid")

    pH_field: str = "pH"
    temperature_field: str = "T"
    temperature_units: str = "celsius"
    activity_model: str = "none"
    ionic_strength_offset: Real = Field(default=0.0, ge=0.0)
    # If set, read the ionic strength for the activity coefficients from this
    # condition field (e.g. a speciation block's ``ionic_strength_field``)
    # instead of ``ionic_strength_offset`` + the mineral ions -- so the pH and
    # the saturation indices use the same ionic strength.
    ionic_strength_field: str | None = None
    minerals: list[MineralSpec] = Field(min_length=1)
    # Free-ion activities exposed as condition fields (e.g. H2PO4- for a
    # phosphate adsorption rate); read-only, they change no saturation index.
    activities: list[PrecipitationActivitySpec] = Field(default_factory=list)
    # Aqueous ion pairs (CaCO3, MgHPO4, ...) that lower the free ions; opt-in.
    ion_pairs: IonPairsSpec | None = None

    @model_validator(mode="after")
    def _validate(self) -> PrecipitationSpec:
        if self.temperature_units not in ("celsius", "kelvin"):
            raise ValueError(
                f"temperature_units must be 'celsius' or 'kelvin', got {self.temperature_units!r}"
            )
        check_activity_model(self.activity_model, "precipitation.activity_model")
        names = [m.name for m in self.minerals]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate mineral names: {names}")
        # The per-mineral mode / supersaturation_form / solid validation lives in
        # MineralSpec._validate_mode; here we only check the ion declarations.
        for m in self.minerals:
            for ion in m.ions:
                if ion.fraction is not None and ion.fraction not in _VALID_PRECIP_FRACTIONS:
                    raise ValueError(
                        f"mineral '{m.name}' ion fraction {ion.fraction!r} is "
                        f"invalid; valid: {_VALID_PRECIP_FRACTIONS} (or omit)."
                    )
                if ion.fraction not in _PRECIP_PH_SPECIALS and ion.species is None:
                    raise ValueError(
                        f"mineral '{m.name}' ion needs a 'species' unless its "
                        f"fraction is one of {_PRECIP_PH_SPECIALS}."
                    )
        self._validate_activities()
        if self.ion_pairs is not None:
            equilibrium = [m.name for m in self.minerals if m.mode == "equilibrium"]
            if equilibrium:
                raise ValueError(
                    f"precipitation.ion_pairs is not supported with mode: equilibrium "
                    f"minerals ({equilibrium}): the equilibrium solve does not pair."
                )
        return self

    def _validate_activities(self) -> None:
        """Each ``activities:`` entry has a unique identifier name and a
        fraction taken from a species total (not a pH special)."""
        names = [a.name for a in self.activities]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate precipitation activity names: {names}")
        totals = tuple(f for f in _VALID_PRECIP_FRACTIONS if f not in _PRECIP_PH_SPECIALS)
        for a in self.activities:
            if not a.name.isidentifier():
                raise ValueError(
                    f"precipitation activity name {a.name!r} is not an identifier; "
                    f"a rate reads it as {{name}}, so use letters, digits and '_'."
                )
            if a.fraction is not None and a.fraction not in totals:
                raise ValueError(
                    f"precipitation activity {a.name!r} fraction {a.fraction!r} is "
                    f"invalid; valid: {totals} (or omit for a free ion). The pH "
                    f"specials {_PRECIP_PH_SPECIALS} have no species total."
                )


def _check_composition_declared(species: list[SpeciesSpec]) -> None:
    """A model declares ``composition:`` on every species or on none.

    A species left out of a declared table would otherwise count as carrying
    nothing, and a conservation check or a mass balance would treat it as
    inert without saying so.
    """
    missing = [s.name for s in species if s.composition is None]
    if missing and len(missing) < len(species):
        raise ValueError(
            f"species {missing} declare no `composition:` while the other species do; "
            f"a model declares it on every species or on none (write `composition: {{}}` "
            f"for a species that carries no conserved quantity)"
        )


def _warn_composition_units(
    species: list[SpeciesSpec], parameters: dict[str, ParameterSpec]
) -> None:
    """Warn of each composition content written with parameters whose unit
    cannot be derived, or is not the ratio a content has, so it is read as
    written (:func:`~aquakin.core.declared_composition.content_unit_issue`).

    A content is grams of its quantity per gram (or mole) of the species'
    measure; one written with parameters is converted from the units they
    declare. A content that does not parse, or names something other than a
    model-level parameter, is left to the compiler, which refuses it.

    Warns
    -----
    ModelFileWarning
        Naming the species, the quantity, the content, the unit found and the
        unit expected.
    """
    units = {name: p.units for name, p in parameters.items()}
    for sp in species:
        for quantity, content in (sp.composition or {}).items():
            if not isinstance(content, str):
                continue
            try:
                tree = parse_rate_expression(content)
            except ParseError:
                continue
            if not set(tree.param_names()) <= set(units):
                continue
            issue = content_unit_issue(tree, sp.units, units)
            if issue is not None:
                warnings.warn(
                    f"species '{sp.name}' (in {sp.units!r}) gives its {quantity} content as "
                    f"{content!r}, {issue}; it is read as written. A content is the grams of "
                    f"{quantity} per gram (or mole) of the species' measure: declare the units "
                    f"of the parameters in it so it can be converted.",
                    ModelFileWarning,
                    stacklevel=2,
                )


def _check_lumped_tss(species: list[SpeciesSpec]) -> None:
    """At most one species is the lumped TSS state, and it is particulate.

    A model with no lumped TSS state and a particulate the TSS estimate does
    not read (:func:`_solids_not_in_cod`) is warned: its clarifiers and TSS
    channel fall back to the ASM1 estimate (0.75 g TSS per g COD of every
    particulate). The units are only a hint for the warning; they decide nothing.
    """
    phases = {s.name: s.phase or phase_from_name(s.name) for s in species}
    flagged = [s.name for s in species if s.lumped_tss]
    if len(flagged) > 1:
        raise ValueError(f"species {flagged} all set lumped_tss; a model has one lumped TSS state")
    for name in flagged:
        if phases[name] != "particulate":
            raise ValueError(
                f"species '{name}' sets lumped_tss but is in the {phases[name]} phase; the "
                f"lumped TSS state is particulate"
            )
    if flagged:
        return
    left_out = _solids_not_in_cod([s for s in species if phases[s.name] == "particulate"])
    if left_out:
        in_tss = all(states_currency(s.units, "TSS") for s in left_out)
        what = "in a TSS unit" if in_tss else "not measured as COD"
        warnings.warn(
            f"species {[s.name for s in left_out]} are particulates {what}, but no species "
            f"sets lumped_tss: the model's TSS is then estimated as 0.75 g TSS per g COD of "
            f"its particulates, not read from a state. Set `lumped_tss: true` on the state that holds "
            f"the model's suspended solids, if it has one.",
            ModelFileWarning,
            stacklevel=2,
        )


def _solids_not_in_cod(particulates: list[SpeciesSpec]) -> list[SpeciesSpec]:
    """The particulates that may be suspended solids the TSS estimate does not read.

    Any not measured as COD, by its declared composition or else its unit,
    except a content of other solids: one in g of N, P, S or C (ASM1's ``XND``).
    Empty when no particulate is measured as COD, since TSS is then refused
    where it is read rather than estimated; one in a TSS unit is named even so.
    """
    declared = any(s.composition for s in particulates)
    in_cod = [
        # A COD content written as an expression counts, whatever it comes to.
        bool((s.composition or {}).get("COD")) if declared else cod_per_unit(s.units) == 1.0
        for s in particulates
    ]
    return [
        s
        for s, counted in zip(particulates, in_cod, strict=True)
        if not counted
        and not names_element_mass(s.units)
        and (any(in_cod) or states_currency(s.units, "TSS"))
    ]


def _check_no_namespace_dots(spec: ModelSpec) -> None:
    """Refuse a ``.`` in a reaction or parameter name.

    A reaction-local parameter is stored as ``<reaction>.<name>``, so a dot in
    either part, or in a model-level name, can make two parameters share a key
    (``R1.k`` at model level and ``k`` local to ``R1``) or make a rate read
    another reaction's parameter.
    """
    names = [("model-level parameter", p) for p in spec.parameters]
    for rxn in spec.reactions:
        names.append(("reaction", rxn.name))
        names += [(f"parameter of reaction '{rxn.name}'", p) for p in rxn.parameters]
    for what, name in names:
        if "." in name:
            raise ValueError(
                f"{what} {name!r} contains '.', which separates a reaction from its "
                f"local parameters ('<reaction>.<name>'); rename it"
            )


class ModelSpec(BaseModel):
    """Top-level YAML model file schema."""

    model_config = ConfigDict(extra="forbid")

    model: ModelMeta
    species: list[SpeciesSpec] = Field(min_length=1)
    conditions: list[ConditionSpec] = Field(default_factory=list)
    parameters: dict[str, ParameterSpec] = Field(default_factory=dict)
    # The source of every parameter declared in the same file (model-level and
    # reaction-local) that gives no ``reference`` of its own.
    parameters_reference: str = ""
    expressions: dict[str, str] = Field(default_factory=dict)
    # Default conserved quantities (e.g. ``[COD, N, P]``) used to solve any
    # ``auto`` stoichiometric coefficient in a reaction that does not declare its
    # own ``conserved_for``. Empty (the default) means a reaction using ``auto``
    # must declare its own list.
    conserved_for: list[str] = Field(default_factory=list)
    speciation: SpeciationSpec | None = None
    precipitation: PrecipitationSpec | None = None
    gases: GasesSpec | None = None
    positivity_limiter: PositivityLimiterSpec | None = None
    populations: list[PopulationSpec] = Field(default_factory=list)
    # Clamp concentrations to >= 0 when evaluating reaction rates (and any
    # state-derived condition). Protects the nonlinear kinetics from a
    # transiently-negative state; the raw state still drives transport and
    # outputs, so it is identity at feasible states. Mirrors the reference
    # IWA/BSM S-function ``xtemp = max(x, 0)`` convention.
    clip_negative_states: bool = False
    # May be empty when every process is an auto-derived precipitation reaction
    # (a mineral with a ``solid`` + ``rate_constant``); _check_consistency
    # synthesizes those and then requires the final list to be non-empty.
    reactions: list[ReactionSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_consistency(self, info: ValidationInfo) -> ModelSpec:
        species_names = [s.name for s in self.species]
        if len(set(species_names)) != len(species_names):
            raise ValueError(f"Duplicate species names: {species_names}")

        # Auto-derive precipitation reactions from any mineral declaring a
        # ``solid`` + ``rate_constant``, then validate them alongside the
        # hand-written reactions below (species references, name collisions).
        if self.precipitation is not None:
            # Idempotent: this after-validator may run again on a re-validation
            # (e.g. model_validate(model_dump(...)), where the dump already
            # contains the synthesized reactions). Skip any whose name is already
            # present, so the synthesized reactions are not double-appended.
            existing = {r.name for r in self.reactions}
            self.reactions = self.reactions + [
                ReactionSpec(**r)
                for r in _synthesize_precipitation_reactions(
                    self.precipitation, {sp.name: sp.units for sp in self.species}
                )
                if r["name"] not in existing
            ]
        if not self.reactions:
            raise ValueError(
                "model has no reactions: declare a 'reactions:' list, or a "
                "'precipitation:' block whose minerals carry 'solid' + "
                "'rate_constant' (which auto-derive the reactions)."
            )
        condition_names = [c.name for c in self.conditions]
        if len(set(condition_names)) != len(condition_names):
            raise ValueError(f"Duplicate condition names: {condition_names}")
        reaction_names = [r.name for r in self.reactions]
        if len(set(reaction_names)) != len(reaction_names):
            raise ValueError(f"Duplicate reaction names: {reaction_names}")

        _check_no_namespace_dots(self)
        species_set = set(species_names)
        for rxn in self.reactions:
            for sp in rxn.stoichiometry:
                if sp not in species_set:
                    raise ValueError(
                        f"Reaction '{rxn.name}' stoichiometry references undeclared "
                        f"species '{sp}'.{did_you_mean(sp, species_set)}"
                    )
        _check_limiter_species(self.positivity_limiter, species_set)
        _warn_limiter_threshold(self.positivity_limiter, self.species, self.reactions)
        _check_populations(self.populations, species_set, set(self.parameters))
        _check_composition_declared(self.species)
        _check_lumped_tss(self.species)
        _warn_composition_units(self.species, self.parameters)

        # Bare-identifier namespace collisions. Within a rate expression the
        # parser sees `name` as a parameter or expression reference; species
        # and conditions are syntactically disambiguated and excluded from
        # this collision set.
        global_params = set(self.parameters.keys())
        expressions = set(self.expressions.keys())
        collide_globals = global_params & expressions
        if collide_globals:
            raise ValueError(
                f"Names appear in both model parameters and expressions: {sorted(collide_globals)}"
            )
        for rxn in self.reactions:
            local_params = set(rxn.parameters.keys())
            shadowed = local_params & global_params
            if shadowed:
                raise ValueError(
                    f"Reaction '{rxn.name}' declares local parameter(s) "
                    f"{sorted(shadowed)} that shadow model-level parameter(s). "
                    f"Move the declaration to one place or rename."
                )
            shadowed_expr = local_params & expressions
            if shadowed_expr:
                raise ValueError(
                    f"Reaction '{rxn.name}' declares local parameter(s) "
                    f"{sorted(shadowed_expr)} that collide with named expression(s)."
                )

        # Advisory (warning, not error): flag a speciation/precipitation
        # molar_mass that looks dimensionally inconsistent with the referenced
        # species' declared units -- a silent pH / saturation-index shift a
        # hand-edit could introduce.
        # Every temperature condition declares its scale, and every temperature
        # the file reads is on it. Checked first: the advisories below read the
        # declared scale.
        if (info.context or {}).get("undeclared_as_kelvin"):
            assumed = declare_kelvin(self)
            if assumed:
                warnings.warn(
                    f"model '{self.model.name}' was saved by an earlier aquakin without a unit "
                    f"for its temperature ({', '.join(assumed)}); it is read in kelvin, as it "
                    "was then",
                    ModelFileWarning,
                    stacklevel=2,
                )
        errors = temperature_unit_findings(self)
        if errors:
            raise ValueError("; ".join(errors))
        _check_ion_pairs_without_speciation(self.speciation, self.precipitation)
        audits = _audit_speciation_molar_mass(self.species, self.speciation, self.precipitation)
        for msg in [*audits, *omitted_block_scale_advisories(self)]:
            warnings.warn(msg, SpeciationUnitsWarning, stacklevel=2)
        return self
