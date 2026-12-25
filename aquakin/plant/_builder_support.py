"""Shared construction helpers for the plant builders (BSM1 / BSM2 / A2O).

The three flowsheet builders (:func:`~aquakin.plant.bsm.build_bsm1`,
:func:`~aquakin.plant.bsm.build_bsm2`, :func:`~aquakin.plant.a2o.build_a2o`) share
several boilerplate steps: seeding the activated-sludge reactor conditions from
the model's declared defaults, computing the constant recycle-pump flows,
selecting the secondary clarifier, and registering the canonical semantic
streams. They live here once, with the shared rationale carried in one place, so
each builder reads as flowsheet topology rather than copy-paste.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

from aquakin.core.temperature import ZERO_CELSIUS
from aquakin.plant._constants import USER_CALL_SKIP
from aquakin.plant.clarifier import IdealClarifier
from aquakin.plant.takacs import TakacsClarifier
from aquakin.plant.units import unit_model
from aquakin.schema.parameter_sets import ParameterSetWarning, read_parameter_set

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel
    from aquakin.plant.plant import Plant


def reactor_conditions(
    model: CompiledModel, *, at_reference: bool | None = None
) -> dict[str, float]:
    """The scalar ``conditions=`` dict for the activated-sludge reactors.

    Each condition the model requires, set to the model's declared default via the
    public :meth:`~aquakin.core.model.CompiledModel.condition_defaults` accessor
    (so the builders do not reach into the private ``_condition_defaults``).

    With ``at_reference`` the temperature is the one the model's rate constants
    are referenced to, when they share one: a benchmark set published for 15 °C
    then gives the benchmark's rates, not those rates carried to the model's
    default 20 °C. By default that holds for a model loaded with a published
    parameter set.
    """
    if at_reference is None:
        at_reference = model.parameter_set is not None
    defaults = model.condition_defaults()
    conditions = {name: defaults[name] for name in model.conditions_required}
    if at_reference and "T" in conditions:
        references = {ref_T for _, _, ref_T, name in model.temperature_corrections if name == "T"}
        if len(references) == 1:
            conditions["T"] = float(references.pop())
    return conditions


def warn_benchmark_temperature(plant: Plant, name: str, series) -> None:
    """Warn when influent ``name`` carries a temperature into a plant that runs
    the benchmark's ASM1 constants on a model that reads them at another
    temperature than the 15 °C they hold at.

    The tanks follow the influent's temperature, so the model corrects the
    constants from the wrong one: at 15 °C, constants read as 20 °C values are
    slowed although they are 15 °C values already.
    """
    if series.T is None or not plant._parameter_defaults:
        return
    benchmark = read_parameter_set("asm1", "bsm")
    assert benchmark.temperature is not None, "the file gives it"
    holds_at = benchmark.temperature + ZERO_CELSIUS
    for model in {
        id(m): m for m in map(unit_model, plant.units.values()) if m is not None
    }.values():
        read_at = {ref_T for _, _, ref_T, of in model.temperature_corrections if of == "T"}
        runs_benchmark = all(
            plant._parameter_defaults.get(f"{model.name}.{constant}") == published.value
            for constant, published in benchmark.values.items()
        )
        if not runs_benchmark or all(abs(ref_T - holds_at) < 0.01 for ref_T in read_at):
            continue
        shown = " and ".join(f"{ref_T - ZERO_CELSIUS:g}" for ref_T in sorted(read_at))
        warnings.warn(
            f"influent '{name}' carries a temperature, and the tanks run at it. This plant runs "
            f"the benchmark's rate constants, which hold at {benchmark.temperature:g} °C, on a "
            f"model '{model.name}' that reads them as values at {shown} °C, so its rates are "
            "wrong. Load the model with the set that records their temperature, as in "
            'aquakin.load_model("asm1", parameter_set="bsm"), and make the plant and the '
            f"influent from it. A run given constants that do hold at {shown} °C, such as "
            f"params=model.default_parameters(), is not affected.",
            ParameterSetWarning,
            skip_file_prefixes=USER_CALL_SKIP,
        )


def recycle_pump_flows(*, internal_ratio, ras_ratio, Q_design, wastage):
    """The constant volumetric recycle-pump flows shared by the BSM / A2O layouts.

    Returns ``(Qa, Qr, Qw, Q_underflow)`` -- internal (nitrate) recycle, RAS,
    wastage, and the secondary-clarifier underflow ``Qr + Qw``. These are **fixed
    volumetric setpoints** off the design flow ``Q_design``, not fractions of
    throughput: a fixed fraction makes the recycle-flow loop gain near-singular off
    the design influent, so the plant blows up under dynamic flow (see
    :class:`~aquakin.plant.mixer.SetpointSplitter`). The clarifier effluent is the
    free remainder ``Q_e = Q_f - Q_underflow``.
    """
    Qa = internal_ratio * Q_design
    Qr = ras_ratio * Q_design
    Qw = wastage
    return Qa, Qr, Qw, Qr + Qw


def add_secondary_clarifier(
    plant: Plant,
    *,
    model: CompiledModel,
    underflow_Q,
    use_takacs: bool,
    takacs_kwargs: dict,
    ideal_kwargs: dict | None = None,
) -> None:
    """Add the ``"clarifier"`` unit, selecting the settler model.

    ``use_takacs`` picks the full Takacs 1-D layered secondary clarifier (the BSM
    reference); otherwise the fast, stateless ~99.8%-capture
    :class:`~aquakin.plant.clarifier.IdealClarifier` (its ``capture_efficiency``
    default). Both expose the same ``overflow`` / ``underflow`` ports, so the rest
    of the flowsheet graph is identical either way. ``takacs_kwargs`` /
    ``ideal_kwargs`` carry the per-plant settler geometry / options; ``name``,
    ``model`` and ``underflow_Q`` are shared.
    """
    if use_takacs:
        plant.add_unit(
            TakacsClarifier(name="clarifier", model=model, underflow_Q=underflow_Q, **takacs_kwargs)
        )
    else:
        plant.add_unit(
            IdealClarifier(
                name="clarifier", model=model, underflow_Q=underflow_Q, **(ideal_kwargs or {})
            )
        )


def register_recycle_streams(
    plant: Plant, *, internal_recycle: str, ras: str, wastage: str, effluent: str | None = None
) -> None:
    """Register the canonical semantic stream names shared by the BSM / A2O builders.

    ``effluent`` (defaults to :attr:`Plant.effluent_endpoint`), ``internal_recycle``,
    ``ras`` and ``wastage`` -- so ``plant.stream(sol, "ras")`` /
    ``plant.list_streams()`` read by role rather than by ``"unit.port"``. Each value
    is the source endpoint string.
    """
    endpoint = effluent or plant.effluent_endpoint
    assert endpoint is not None, "the builders set effluent_endpoint before registering streams"
    plant.register_stream("effluent", endpoint)
    plant.register_stream("internal_recycle", internal_recycle)
    plant.register_stream("ras", ras)
    plant.register_stream("wastage", wastage)
