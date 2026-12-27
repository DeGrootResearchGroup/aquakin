"""A plant flowsheet as plain data: :meth:`Plant.from_spec` and :meth:`Plant.to_spec`.

A *spec* is a JSON/YAML document that rebuilds a plant::

    format: 2
    aquakin: 0.3.0
    name: BSM1
    options: {recycle_passes: 3, recycle_tol: 1.0e-08, recycle_max_passes: 100,
              temperature_model: algebraic}
    models:
      asm1: {source: shipped, sha256: 3f9c...}
      asm1_bsm2: {source: models/asm1_bsm2.yaml, sha256: 8a01...}
    files:
      data/feed.csv: 51b2...
    units:
      feed: {kind: influent, model: asm1, series: data/feed.csv, ...}
      tank1: {kind: cstr, label: Anoxic zone 1, model: asm1, volume: 1000.0, ...}
    connections:
      - inlet_mix.out -> tank1.inlet
      - {from: sludge_mix.out, to: digester.inlet, translator: {kind: asm1_to_adm1, ...}}
      - {from: reject_mix.out, to: front_mix.reject, seed: {Q: 0.0, T: 293.15, ...}}
    streams: {effluent: clarifier.overflow}
    influent_endpoint: inlet_mix.fresh
    effluent_endpoint: clarifier.overflow

**Identity.** A unit's key is its stable identifier: the plant's unit name,
used by every connection, parameter (``"<unit>.<setpoint>"``), stream and
result. ``label`` is free display text (kept in :attr:`Plant.labels`), so
relabelling a unit changes nothing that refers to it. Names follow one rule
(:data:`aquakin.plant.errors.NAME_PATTERN`).

**Written in full.** Every setting is written, defaults included, together
with the aquakin version that wrote the file, so a spec means the same plant
whatever the defaults of the aquakin that reads it.

**A project travels whole.** Every model a unit uses is listed under
``models``: a shipped model, or a model YAML file inside the spec's folder (it
may ``extends:`` a shipped model). A time-varying influent is a table file
(``series``, see :func:`~aquakin.plant.influent.read_influent_table`) inside
the folder too, its sha256 under ``files``. :func:`write_spec` copies a file
from elsewhere into ``models/`` or ``data/`` beside the spec, so no spec it
writes points outside its folder. Each model records the fingerprint of the
content it was built from; reading a spec whose model or table has changed
since it was written warns (:class:`SpecWarning`).

**Validation.** The document is validated by a Pydantic schema and each unit's
settings strictly against the unit catalogue (:mod:`aquakin.plant.catalog`):
an unknown key or a mistyped value is an error naming where it is. YAML is read
with YAML 1.2 rules for scalars (``1e-5`` is a number; ``yes``, ``on`` and dates
are text).

**Provenance.** :func:`spec_inputs` fingerprints what a spec simulates, one
entry per input (the flowsheet, each model, each influent table), each hashed
from its *current* content; :func:`spec_fingerprint` combines them. A result
records them to tell later whether it is stale, and which input changed.

A unit of kind ``influent`` is a feed, constant or a table file; its single
connection becomes :meth:`Plant.add_influent`. Units the plant derives itself
(the PI controllers a closed-loop :class:`Aeration` or a feedback
:class:`DosingUnit` requires) are not written; they are derived again. What a
spec cannot express yet is refused by :meth:`Plant.to_spec` with a
:class:`SpecError` naming it rather than dropped: a model that is neither
shipped nor read from a file, a temperature model other than the two a spec
names, and settings only Python can give (arrays of initial concentrations).

The plant's temperature model is ``options: temperature_model``:
``algebraic`` (the default; each outlet is the flow-weighted mix of its
inlets) or ``heat_balance`` (:class:`~aquakin.plant.temperature.HeatBalanceTemperature`:
each finite-volume unit carries its temperature as a state).

An SBR's ``phases`` are a list of mappings with :class:`~aquakin.plant.sbr.SBRPhase`'s field names
and its ``settling`` a mapping naming a ``kind`` (``interface`` or ``layered``)
with that model's arguments; a field left out takes its default, and every
field is written. Its ``feed`` mode (``continuous``, ``storage`` or ``batch``)
is required, the holding volume's settings go with ``feed: storage``, and
``waste_flow`` goes with a phase that has ``waste: true``.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import math
import re
import tempfile
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from aquakin.core.time_expr import is_time_expression
from aquakin.plant.clock_defaults import on_clock
from aquakin.plant.errors import NAME_PATTERN, WiringError, error_reply
from aquakin.plant.misread_constants import misread_benchmark_constants
from aquakin.plant.performance import missing_roles
from aquakin.plant.unit_group import (
    group_as_solved,
    group_of,
    is_internal,
    spec_endpoint,
)
from aquakin.utils.result_files import write_text_atomic
from aquakin.utils.yaml_text import NotUTF8Error, dump_yaml, load_yaml, read_yaml_text

if TYPE_CHECKING:
    from aquakin.core.model import CompiledModel
    from aquakin.plant.influent import InfluentSeries
    from aquakin.plant.noise import NoiseRecord

__all__ = [
    "SPEC_FORMAT",
    "TEMPERATURE_MODELS",
    "TRANSLATORS",
    "SpecError",
    "SpecWarning",
    "aquakin_version",
    "check_spec",
    "load_spec_file",
    "option_defaults",
    "plant_from_spec",
    "plant_to_spec",
    "spec_changes",
    "spec_fingerprint",
    "spec_inputs",
    "write_spec",
]

#: The spec format version this module writes and reads.
SPEC_FORMAT = 2

#: Translator kinds a spec can name.
TRANSLATORS = ("asm1_to_adm1", "adm1_to_asm1")

_OPTION_KEYS = ("time_unit", "recycle_passes", "recycle_tol", "recycle_max_passes")

#: Temperature models a spec can name (``options: temperature_model:``), by the
#: name of the :mod:`aquakin.plant.temperature` class each one builds.
TEMPERATURE_MODELS = {
    "algebraic": "AlgebraicTemperature",
    "heat_balance": "HeatBalanceTemperature",
}


class SpecError(ValueError):
    """A spec that cannot be read, or a plant that cannot be written as one."""


class SpecWarning(UserWarning):
    """A spec read with a model or table whose content changed since it was written."""


def _translators() -> dict:
    from aquakin.plant.interfaces import ADM1toASM1, ASM1toADM1

    return {"asm1_to_adm1": ASM1toADM1, "adm1_to_asm1": ADM1toASM1}


def aquakin_version() -> str:
    """The aquakin version, with the git commit for a development checkout.

    Returns
    -------
    str
        ``"0.3.0"`` for an installed release, ``"0.3.0+g1a2b3c4"`` when aquakin
        runs from a git checkout (``+dirty`` added when it has local changes).
    """
    import subprocess

    from aquakin import __version__

    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists():
        return __version__
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return __version__
    return f"{__version__}+g{commit}" + (".dirty" if dirty else "")


def load_spec_file(path) -> dict:
    """Read a spec file as plain data: ``.json`` as JSON, anything else as YAML 1.2.

    Parameters
    ----------
    path : str or pathlib.Path
        The spec file.

    Returns
    -------
    dict

    Raises
    ------
    SpecError
        If the file is not valid YAML (or JSON), repeats a key, or its top
        level is not a mapping.
    """
    try:
        text = read_yaml_text(path)
        data = json.loads(text) if Path(path).suffix == ".json" else load_yaml(text)
    except NotUTF8Error as exc:
        raise SpecError(str(exc)) from None
    except (yaml.YAMLError, json.JSONDecodeError) as exc:
        raise SpecError(f"{path} is not a readable spec file: {exc}") from None
    if not isinstance(data, dict):
        raise SpecError(
            f"{path} is not a spec file: its top level is {type(data).__name__}, not a "
            f"mapping of format, models, units and connections"
        )
    return data


# ---------------------------------------------------------------------------
# The document schema
# ---------------------------------------------------------------------------

_STRICT = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


def _int_to_float(v):
    """Accept a whole number where a float is expected (``Q: 0``), nothing else."""
    return float(v) if isinstance(v, int) and not isinstance(v, bool) else v


class _Options(BaseModel):
    model_config = _STRICT
    # The plant's clock ("d", "h", ...); a spec written before plants declared
    # one leaves it out, and the models' common unit is used.
    time_unit: str | None = None
    recycle_passes: int = 3
    recycle_tol: float | None = 1e-8
    recycle_max_passes: int = 100
    # How reactor temperature is handled: "algebraic" (instantaneous
    # flow-weighted mixing) or "heat_balance" (a dynamic temperature state in
    # every finite-volume unit). The default is left out of the fingerprint, so
    # a spec written before plants could name one keeps its fingerprint.
    temperature_model: Literal["algebraic", "heat_balance"] = "algebraic"

    _floats = field_validator("recycle_tol", mode="before")(_int_to_float)


def option_defaults() -> dict:
    """The value of every plant-wide option (``options:``) a spec leaves out.

    Returns
    -------
    dict
        ``time_unit``, ``recycle_passes``, ``recycle_tol``,
        ``recycle_max_passes`` and ``temperature_model``, each at its default.
    """
    return _Options().model_dump()


def _fingerprinted_options(options: dict) -> dict:
    """The options as fingerprinted: the default temperature model left out."""
    out = dict(options)
    if out.get("temperature_model", "algebraic") == "algebraic":
        out.pop("temperature_model", None)
    return out


def _temperature_model(name: str):
    """A new instance of the temperature model a spec names."""
    from aquakin.plant import temperature

    return getattr(temperature, TEMPERATURE_MODELS[name])()


def _temperature_model_name(model) -> str:
    """The spec name of a plant's temperature model; refused if a spec has none."""
    from aquakin.plant import temperature

    for name, cls_name in TEMPERATURE_MODELS.items():
        if type(model) is getattr(temperature, cls_name):
            return name
    raise SpecError(
        f"temperature model {type(model).__name__} cannot be written in a spec; "
        f"a spec names one of {sorted(TEMPERATURE_MODELS)}"
    )


class _ModelRef(BaseModel):
    model_config = _STRICT
    source: str  # "shipped", or a model YAML path relative to the spec file
    sha256: str | None = None
    # A frozen copy of a shipped model (a study's snapshot): the file holds the
    # shipped model as it was, so it keeps the shipped name.
    copy_of: Literal["shipped"] | None = None
    # The plant's defaults for some of the model's parameters, in place of the
    # model's own (BSM1 runs ASM1 with the benchmark's set).
    parameters: dict[str, float] = {}
    # A published parameter set the model is loaded with; ``parameters`` go on
    # top of it. ``sha256`` is then of the model with the set's values.
    parameter_set: str | None = None

    @field_validator("parameters", mode="before")
    @classmethod
    def _int_values_to_float(cls, v):
        return {k: _int_to_float(x) for k, x in v.items()} if isinstance(v, dict) else v


class _Unit(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)
    kind: str
    label: str | None = None


class _Seed(BaseModel):
    model_config = _STRICT
    Q: float = 0.0
    T: float | None = None
    concentrations: dict[str, float] | Literal["default"] = "default"

    _floats = field_validator("Q", "T", mode="before")(_int_to_float)

    @field_validator("concentrations", mode="before")
    @classmethod
    def _int_values_to_float(cls, v):
        return {k: _int_to_float(x) for k, x in v.items()} if isinstance(v, dict) else v


class _Connection(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, populate_by_name=True, allow_inf_nan=False
    )
    source: str = Field(alias="from")
    to: str
    translator: dict[str, Any] | None = None
    seed: _Seed | None = None


def _check_identifier(what: str, name: str) -> str:
    if not NAME_PATTERN.match(name):
        raise ValueError(
            f"{what} {name!r} must start with a letter or '_' and hold only letters, digits, "
            f"'_' and '-'"
        )
    return name


class _Document(BaseModel):
    model_config = _STRICT
    format: Literal[2]
    aquakin: str | None = None
    name: str = "plant"
    options: _Options = _Options()
    models: dict[str, _ModelRef] = {}
    files: dict[str, str] = {}
    units: dict[str, _Unit] = {}
    connections: list[str | _Connection] = []
    streams: dict[str, str] = {}
    influent_endpoint: str | None = None
    effluent_endpoint: str | None = None
    design_flow: Annotated[float, Field(gt=0, allow_inf_nan=False)] | None = None
    layout: dict[str, Any] | None = None

    @field_validator("units")
    @classmethod
    def _unit_identifiers(cls, units):
        for uid in units:
            _check_identifier("unit identifier", uid)
        return units

    @field_validator("models")
    @classmethod
    def _model_names(cls, models):
        for name in models:
            _check_identifier("model name", name)
        return models


def _validate(data) -> _Document:
    if not isinstance(data, dict):
        raise SpecError("a spec must be a mapping")
    fmt = data.get("format")
    if type(fmt) is not int or fmt != SPEC_FORMAT:  # 2.0 or true is not the format 2
        raise SpecError(
            f"spec format {fmt!r} is not supported (this aquakin reads format "
            f"{SPEC_FORMAT}); write the plant again with Plant.to_spec"
        )
    try:
        return _Document.model_validate(data)
    except ValidationError as exc:
        lines = [
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
            for err in exc.errors(include_url=False)
        ]
        raise SpecError("invalid spec:\n  " + "\n  ".join(lines)) from None


def _parse_connection(entry, where: str) -> _Connection:
    if isinstance(entry, _Connection):
        return entry
    parts = [p.strip() for p in entry.split("->")]
    if len(parts) != 2 or not all(parts):
        raise SpecError(f"{where}: write a connection as 'unit.port -> unit.port', got {entry!r}")
    return _Connection(**{"from": parts[0], "to": parts[1]})


# ---------------------------------------------------------------------------
# Content fingerprints
# ---------------------------------------------------------------------------


def _model_fingerprint(path: Path, parameter_set: str | None = None) -> str:
    """The fingerprint of a model file as it is now, with a parameter set's
    values in it when the spec names one."""
    from aquakin.schema.loader import data_fingerprint, model_file_data

    if not path.is_file():
        raise SpecError(f"model file {path} does not exist")
    return data_fingerprint(model_file_data(path, parameter_set))


def _shipped_fingerprint(name: str, parameter_set: str | None = None) -> str:
    from aquakin.schema.loader import data_fingerprint, shipped_model_data

    return data_fingerprint(shipped_model_data(name, parameter_set))


def _ref_fingerprint(name: str, ref: _ModelRef, base_dir: Path | None) -> str:
    """The current fingerprint of the model a spec's ``models`` entry names."""
    try:
        if ref.source == "shipped":
            return _shipped_fingerprint(name, ref.parameter_set)
        return _model_fingerprint(
            _located(ref.source, base_dir, f"models.{name}"), ref.parameter_set
        )
    except SpecError:
        raise
    except ValueError as exc:
        raise SpecError(f"models.{name}: {exc}") from None


def _shipped_names() -> set[str]:
    from aquakin.schema.loader import shipped_model_names

    return set(shipped_model_names())


def _file_digest(path: Path) -> str:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except FileNotFoundError:
        raise SpecError(f"{path} does not exist") from None


def _located(source: str, base_dir: Path | None, where: str) -> Path:
    path = Path(source)
    if not path.is_absolute():
        if base_dir is None:
            raise SpecError(
                f"{where}: the relative path {source!r} needs the spec to be read from a "
                f"file, or base_dir="
            )
        path = base_dir / path
    return path


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------


def _loaded_fingerprint(loaded: CompiledModel | InfluentSeries | NoiseRecord) -> str:
    """The fingerprint the loader recorded on a model or table it read."""
    source = loaded._aquakin_source
    assert source is not None, "the spec reads every model and table through a loader"
    return source.fingerprint


def _load_models(doc: _Document, base_dir: Path | None) -> tuple[dict, dict]:
    """The spec's models by name, and the absolute path of each one read from a file."""
    from aquakin.schema.loader import load_model, load_model_from_file

    models, model_files = {}, {}
    for name, ref in doc.models.items():
        where = f"models.{name}"
        try:
            if ref.source == "shipped":
                model = load_model(name, parameter_set=ref.parameter_set)
            else:
                path = _located(ref.source, base_dir, where)
                model = load_model_from_file(path, parameter_set=ref.parameter_set)
                model_files[name] = path.resolve()
        except SpecError:
            raise
        except Exception as exc:
            raise SpecError(f"{where}: {error_reply(exc)['error']}") from None
        if ref.source != "shipped" and ref.copy_of is None and name in _shipped_names():
            raise SpecError(
                f"{where}: '{name}' is the name of a shipped model; give the model in "
                f"{ref.source!r} a name of its own"
            )
        if model.name != name:
            raise SpecError(
                f"{where}: the model in {ref.source!r} is named '{model.name}', not '{name}'"
            )
        digest = _loaded_fingerprint(model)
        if ref.sha256 is not None and ref.sha256 != digest:
            warnings.warn(
                f"model '{name}' ({ref.source}) has changed since this spec was written "
                f"(aquakin {doc.aquakin or 'unknown'}); the plant is built with the current model",
                SpecWarning,
                stacklevel=4,
            )
        models[name] = model
    return models, model_files


def _check_files(doc: _Document, base_dir: Path | None) -> None:
    for source, recorded in doc.files.items():
        path = _located(source, base_dir, f"files.{source}")
        if path.is_file() and _file_digest(path) != recorded:
            warnings.warn(
                f"{source} has changed since this spec was written "
                f"(aquakin {doc.aquakin or 'unknown'}); the plant is built with the current file",
                SpecWarning,
                stacklevel=4,
            )


def _table_settings(kind) -> list:
    """The settings of a unit kind held as table files (a sensor's ``noise``)."""
    return [s for s in kind.settings if s.type == "table"]


def _table_key(uid: str, name: str) -> str:
    """The key of the table of setting ``name`` of unit ``uid`` in
    :func:`spec_inputs` (``table:<key>``); an influent's own ``series`` is keyed
    by the unit alone. A unit name holds no ``.``, so no two keys collide."""
    return f"{uid}.{name}"


def _unit_of(endpoint: str) -> str:
    return endpoint.split(".", 1)[0]


def _check_model_names(settings: dict, models: dict, where: str) -> None:
    """Every model a unit names must be one the spec lists."""
    names = [settings.get("model")]
    if isinstance(settings.get("reagent"), dict):
        names.append(settings["reagent"].get("model"))
    for name in names:
        if name is not None and name not in models:
            raise SpecError(f"{where}: model '{name}' is not listed under 'models'")


#: A translator's constructor arguments that are not settings: the plant passes them.
_TRANSLATOR_MODELS = ("source_model", "target_model")


def _translator_settings(spec: dict, where: str) -> tuple[type, dict]:
    """The translator class and its settings, every one filled in, checked by type."""
    from aquakin.plant.catalog import kind_settings

    try:
        return kind_settings(spec, _translators(), "translator", _TRANSLATOR_MODELS)
    except ValueError as exc:
        raise SpecError(f"{where}: {exc}") from None


def _drop_former_settings(doc: _Document, models: dict) -> None:
    """Leave out of ``doc``'s connections the interface settings earlier releases
    saved (:mod:`aquakin.plant.former_settings`), refusing a value that is not
    the one the interface reads from ``models`` at the spec's parameters."""
    from aquakin.plant.former_settings import without_former_settings

    defaults = _parameter_defaults(doc, models)

    def model_of(endpoint: str):
        unit = doc.units.get(_unit_of(endpoint))
        name = None if unit is None else (unit.model_extra or {}).get("model")
        if name not in models:
            return None
        params = models[name].default_parameters()
        for key, value in defaults.items():
            owner, _, param = key.partition(".")
            if owner == name:
                params = params.at[models[name].param_index[param]].set(value)
        return models[name], params

    try:
        doc.connections = without_former_settings(doc.connections, model_of)
    except ValueError as exc:
        raise SpecError(str(exc)) from None


def _read_without_former_settings(spec: dict, base_dir: Path | None) -> _Document:
    """``spec`` validated, with :func:`_drop_former_settings` applied. The models
    are loaded only when a connection names such a setting."""
    from aquakin.plant.former_settings import names_former_settings

    doc = _validate(spec)
    if names_former_settings(doc.connections):
        with warnings.catch_warnings():
            # Whether a model has changed is reported when the plant is built.
            warnings.simplefilter("ignore", SpecWarning)
            models, _ = _load_models(doc, base_dir)
        _drop_former_settings(doc, models)
    return doc


def _build_translator(spec: dict, src_model, dst_model, where: str):
    cls, full = _translator_settings(spec, where)
    full.pop("kind")
    try:
        return cls(source_model=src_model, target_model=dst_model, **full)
    except Exception as exc:
        raise SpecError(f"{where}: translator: {error_reply(exc)['error']}") from None


def _build_seed(seed: _Seed, model):
    import jax.numpy as jnp

    from aquakin.plant.streams import Stream

    if seed.concentrations == "default":
        C = model.default_concentrations()
    else:
        C = model.concentrations(seed.concentrations, base="zero")
    scalars = {"T": jnp.asarray(seed.T)} if seed.T is not None else {}
    return Stream(Q=jnp.asarray(seed.Q), C=C, model=model, scalars=scalars)


def _resolve(spec, base_dir):
    if isinstance(spec, (str, Path)):
        base_dir = Path(spec).parent if base_dir is None else Path(base_dir)
        spec = load_spec_file(spec)
    elif base_dir is not None:
        base_dir = Path(base_dir)
    return spec, base_dir


def plant_from_spec(cls, spec, *, base_dir=None):
    """Build a plant from a spec (a mapping, or a ``.yaml`` / ``.json`` file path).

    Bound as the classmethod :meth:`Plant.from_spec`.

    Parameters
    ----------
    spec : dict or str or pathlib.Path
        The spec, or the path of a file holding it.
    base_dir : str or pathlib.Path, optional
        The directory model and table paths are relative to when ``spec`` is a
        mapping (a file's own directory otherwise).

    Returns
    -------
    Plant

    Raises
    ------
    SpecError
        If the spec is malformed, names an unknown kind, setting or model, or a
        unit cannot be built; the message says where (``units.tank1: ...``).

    Warns
    -----
    SpecWarning
        If a model or table differs from the fingerprint the spec recorded.
    """
    spec, base_dir = _resolve(spec, base_dir)
    doc = _validate(spec)
    models, model_files = _load_models(doc, base_dir)
    _drop_former_settings(doc, models)
    _check_files(doc, base_dir)

    options = doc.options.model_dump()
    temperature_model = options.pop("temperature_model")
    try:
        plant = cls(doc.name, **options)
    except (ValueError, TypeError) as exc:
        raise SpecError(f"options: {error_reply(exc)['error']}") from None
    plant._spec_model_files = model_files
    influents, tables = _add_units(plant, doc, models, base_dir)

    fed = dict.fromkeys(influents, 0)
    for i, raw in enumerate(doc.connections):
        where = f"connections[{i}]"
        entry = _parse_connection(raw, where)
        src, dst = entry.source, entry.to
        src_unit = _unit_of(src)
        try:
            dst_model = _endpoint_model(plant, dst, "destination")
            if src_unit in influents:
                _check_influent_source(src, src_unit)
                fed[src_unit] += 1
                translator = None
                if entry.translator:
                    translator = _build_translator(
                        entry.translator, influents[src_unit].model, dst_model, where
                    )
                plant.add_influent(src_unit, influents[src_unit], to=dst, translator=translator)
                continue
            kwargs = {}
            if entry.translator:
                kwargs["translator"] = _build_translator(
                    entry.translator, _endpoint_model(plant, src, "source"), dst_model, where
                )
            if entry.seed is not None:
                # A seed stands for the stream arriving at the destination, so it
                # is written in the destination's model (after any translator).
                kwargs["initial_value"] = _build_seed(entry.seed, dst_model)
            plant.connect(src, dst, **kwargs)
        except SpecError:
            raise
        except Exception as exc:
            raise SpecError(f"{where} ({src} -> {dst}): {error_reply(exc)['error']}") from None
    for name, n in fed.items():
        if n != 1:
            raise SpecError(f"influent '{name}' must feed exactly one unit input; it feeds {n}")

    _name_streams(plant, doc)
    if temperature_model != "algebraic":
        plant.set_temperature_model(_temperature_model(temperature_model))
    plant._parameter_defaults = _parameter_defaults(doc, models)
    plant._misread_defaults = tuple(
        misread
        for name, ref in doc.models.items()
        for misread in misread_benchmark_constants(models[name], ref.parameters)
    )
    # Rebuilt plants of one spec compile the same programs, so they share them
    # (a study run, the editor's worker); a change to this plant ends that.
    plant._solve_cache.share_as((cls, _built_fingerprint(doc, models, influents, tables)))
    return plant


def _add_units(plant, doc: _Document, models: dict, base_dir) -> tuple[dict, dict]:
    """Build and add each unit of a spec; return its influents (wired later,
    by its connections) and the table settings of its units, by name."""
    from aquakin.plant.catalog import build_unit, unit_kind, unset_spec_required

    influents, tables = {}, {}
    for uid, entry in doc.units.items():
        where = f"units.{uid}"
        settings = _without_draft_keys(entry.model_extra or {})
        _check_model_names(settings, models, where)
        try:
            kind = unit_kind(entry.kind)
        except KeyError as exc:
            raise SpecError(f"{where}: {exc.args[0]}") from None
        try:
            built = build_unit(
                entry.kind,
                uid,
                settings,
                models=models,
                base_dir=base_dir,
                clock=doc.options.time_unit,
            )
        except Exception as exc:
            raise SpecError(f"{where}: {error_reply(exc)['error']}") from None
        # A setting the constructor requires is never taken from the catalogue's
        # placement default (checked once the settings have built, so a setting
        # with no default is named first).
        for group in unset_spec_required(kind, settings):
            raise SpecError(
                f"{where}: '{group[0]}' is required"
                if len(group) == 1
                else f"{where}: give one of {', '.join(group)}"
            )
        if entry.kind == "influent":
            influents[uid] = built
        else:
            try:
                plant.add_unit(built)
            except (ValueError, TypeError) as exc:
                raise SpecError(f"{where}: {error_reply(exc)['error']}") from None
            for s in _table_settings(kind):
                if getattr(built, s.name) is not None:
                    tables[_table_key(uid, s.name)] = getattr(built, s.name)
        if entry.label is not None:
            plant.labels[uid] = entry.label
    return influents, tables


def _name_streams(plant, doc: _Document) -> None:
    """Register a spec's named streams and set its endpoints, each checked to
    name a unit and port the plant has."""
    for name, endpoint in doc.streams.items():
        try:
            _check_endpoint(plant, endpoint, "source")
            plant.register_stream(name, endpoint)
        except Exception as exc:
            raise SpecError(f"streams.{name}: {error_reply(exc)['error']}") from None
    for key, role in (("influent_endpoint", "destination"), ("effluent_endpoint", "source")):
        endpoint = getattr(doc, key)
        if endpoint is not None:
            try:
                _check_endpoint(plant, endpoint, role)
            except (KeyError, ValueError) as exc:
                raise SpecError(f"{key}: {error_reply(exc)['error']}") from None
        setattr(plant, key, endpoint)
    plant.design_flow = doc.design_flow


#: Keys a unit entry of a draft may hold that are no setting (a format-2 draft
#: kept an influent table's ``series_sha256`` beside it): the reader, the writer
#: and the fingerprint all drop them.
_DRAFT_KEYS = ("series_sha256",)


def _without_draft_keys(settings: dict) -> dict:
    return {k: v for k, v in settings.items() if k not in _DRAFT_KEYS}


def _check_influent_source(endpoint: str, name: str) -> None:
    """Refuse an influent connection whose source names a port an influent lacks."""
    port = endpoint.partition(".")[2]
    if port and port != "out":
        raise WiringError(f"influent '{name}' has the one port 'out', not '{port}'")


def _check_endpoint(plant, endpoint: str, role: str) -> None:
    """Refuse an endpoint naming a unit or port the plant lacks (an influent's
    ``out`` counts as a source, since a stream may name a feed)."""
    name = endpoint.partition(".")[0]
    if role == "source" and name in plant.influents:
        _check_influent_source(endpoint, name)
        return
    plant._parse_endpoint(endpoint, role=role)


def _parameter_defaults(doc: _Document, models: dict) -> dict[str, float]:
    """The ``models.<name>.parameters`` of a spec as plant parameter defaults,
    ``"<model>.<param>"`` -> value, each checked to be a parameter of its model."""
    defaults = {}
    for name, ref in doc.models.items():
        known = models[name].parameters
        for param, value in ref.parameters.items():
            if param not in known:
                close = difflib.get_close_matches(param, known, n=1)
                hint = f"; did you mean '{close[0]}'?" if close else ""
                raise SpecError(
                    f"models.{name}.parameters: '{param}' is not a parameter of model "
                    f"'{name}'{hint}"
                )
            defaults[f"{name}.{param}"] = value
    return defaults


def _endpoint_model(plant, endpoint: str, role: str):
    """The model of the unit an endpoint (a unit's or a tank's) names."""
    return plant.units[plant._parse_endpoint(endpoint, role=role)[0]].model


# ---------------------------------------------------------------------------
# From a plant
# ---------------------------------------------------------------------------


class _ModelRefs:
    """Names each model object of a plant and records where it came from.

    A model read from a file (``load_model_from_file`` records the path and the
    content it was built from) is written as that file, a model ``load_model``
    loaded as shipped. Anything else (a modified copy) is refused, since naming
    it would build a different plant; so is a file edited since it was loaded.
    """

    def __init__(self, extra_files: dict | None):
        self._files = {name: Path(p).resolve() for name, p in (extra_files or {}).items()}
        self.used: dict[str, dict] = {}

    def __call__(self, model) -> str:
        name = model.name
        if name in self.used:
            return name
        source = model._aquakin_source
        from_file = source is not None and source.kind == "file"
        pset = model.parameter_set.name if model.parameter_set is not None else None
        if from_file or name in self._files:
            if name in _shipped_names():
                raise SpecError(
                    f"model '{name}' is read from a file but has the name of a shipped model; "
                    f"give it a name of its own so a spec cannot mistake one for the other"
                )
            path = Path(source.location) if source is not None and from_file else self._files[name]
            loaded = source.fingerprint if source is not None and from_file else None
            current = _model_fingerprint(path, pset)
            if loaded is not None and current != loaded:
                raise SpecError(
                    f"model file {path} has changed since model '{name}' was loaded from it; "
                    f"load it again so the spec describes the plant in memory"
                )
            self.used[name] = {"source": str(path), "sha256": current}
        elif source is not None and source[:2] == ("shipped", name):
            self.used[name] = {"source": "shipped", "sha256": source.fingerprint}
        else:
            raise SpecError(
                f"model '{name}' is neither a shipped model as aquakin.load_model('{name}') "
                f"returns it nor read from a model file (a modified copy, say); write it as a "
                f"model file and load it with aquakin.load_model_from_file"
            )
        if pset is not None:
            self.used[name]["parameter_set"] = pset
        return name


def _with_parameters(used: dict[str, dict], defaults: dict[str, float]) -> dict[str, dict]:
    """The spec's ``models`` entries, each with the plant's defaults for its
    parameters (``Plant._parameter_defaults``) under ``parameters``."""
    models = {name: dict(ref) for name, ref in used.items()}
    for key, value in defaults.items():
        name, param = key.split(".", 1)
        models[name].setdefault("parameters", {})[param] = float(value)
    return models


class _TableRefs:
    """Names the file of each table setting of a plant's units (a sensor's noise).

    A value read from a file is written as that file, recorded in ``files`` with
    its sha256 (refused if the file changed since); one built in memory is kept
    in ``pending`` for :func:`write_spec` to write beside the spec.
    """

    def __init__(self):
        self.files: dict[str, str] = {}
        self.pending: dict[str, dict] = {}

    def __call__(self, unit: str, name: str, value) -> str | None:
        source = value._aquakin_source
        if source is None:
            self.pending.setdefault(unit, {})[name] = value
            return None
        path = Path(source.location)
        if _file_digest(path) != source.fingerprint:
            raise SpecError(
                f"table {path} has changed since '{name}' of unit '{unit}' was read from it"
            )
        self.files[str(path)] = source.fingerprint
        return str(path)


def _influent_entry(name, added, clock, refs) -> tuple[dict, dict]:
    """An influent's unit entry (:func:`_feed_entry`); one characterized from
    laboratory measurements is written as them (``lab``, ``fractions``), which
    ``catalog._influent`` characterizes again, rather than as its states, unless
    its states were edited since."""
    from aquakin.plant.influent import InfluentSeries, made_as_recorded

    entry, files = _feed_entry(name, added, clock, refs)
    # Every influent's entry holds the setting, as a spec written to a file
    # fills it: a pattern's constants, none for a sampled feed. At its default
    # it is left out of the fingerprint (written_when_set).
    entry.setdefault("constants", {})
    record = added._aquakin_lab
    if record is None:
        return entry, files
    states = "C" if isinstance(added, InfluentSeries) else "composition"
    # The measurements stand for a composition; a record in time has none.
    if "_series_object" in entry or not made_as_recorded(added, states):
        return entry, files
    lab = {"lab": dict(record.lab), "composition": {}}
    return entry | lab | ({"fractions": dict(record.fractions)} if record.fractions else {}), files


def _feed_entry(name, added, clock, refs) -> tuple[dict, dict]:
    """An influent's unit entry, and ``{absolute table path: sha256}`` for a series.

    ``added`` is the influent as it was added to the plant and ``clock`` the
    plant's time unit. The entry is what ``catalog._influent`` reads back: ``t``
    and ``Q`` on the plant's clock, or on the entry's ``time_unit`` when a
    pattern or a table file was written on another. A constant record is
    written in the form :func:`~aquakin.plant.influent.written_as_record`
    recognizes, and a pattern as its own settings, which the reader builds a
    pattern from whenever they are not in that form.
    """
    import numpy as np

    from aquakin.plant.influent import InfluentExpression, made_as_recorded, written_clock

    own = written_clock(added)
    # The feed's own clock is written when it is not the plant's, or when the
    # entry it was read from declared it all the same, so the file keeps it.
    own_clock = None if own == clock and added._aquakin_clock != own else own
    if isinstance(added, InfluentExpression):
        # A pattern is already the settings it was built from -- nothing is
        # sampled, so there is no table to write beside the spec.
        units = dict(added.units or {})
        return {
            "kind": "influent",
            "model": refs(added.model),
            "Q": _scheduled(name, "Q", added.Q),
            "T": None if added.T is None else _scheduled(name, "T", added.T),
            # __post_init__ makes the composition a dict.
            "composition": {
                sp: _scheduled(name, sp, v) for sp, v in (added.composition or {}).items()
            },
            "series": None,
            # units["t"] sets the clock and wins over time_unit, which is then
            # written only as the entry declared it.
            "time_unit": added._aquakin_clock if "t" in units else own_clock,
            "units": units or None,
            "constants": dict(added.constants or {}),
        }, {}

    # A record's values are written on the plant's clock (its model's units
    # otherwise, which construction already converted them to).
    series = added.in_time_unit(clock)
    Q, C = np.asarray(series.Q), np.asarray(series.C)
    T = None if series.T is None else np.asarray(series.T)
    constant = np.all(Q[0] == Q) and np.all(C[0] == C) and (T is None or np.all(T[0] == T))
    species = series.model.species
    out = {"kind": "influent", "model": refs(series.model)}
    if constant:
        composition = {sp: float(v) for sp, v in zip(species, C[0], strict=True) if v != 0.0}
        values = [float(Q[0]), *composition.values()] + ([] if T is None else [float(T[0])])
        if not all(math.isfinite(v) for v in values):
            raise SpecError(f"influent '{name}' holds a value that is not finite")
        return out | {
            "Q": float(Q[0]),
            "T": None if T is None else float(T[0]),
            "composition": composition,
            "series": None,
            "time_unit": None,
            "units": None,
        }, {}
    source = added._aquakin_source
    # A record edited since it was read is written as it is now, not as its file.
    if source is not None and source.kind == "file" and made_as_recorded(added):
        path = Path(source.location)
        if _file_digest(path) != source.fingerprint:
            raise SpecError(
                f"influent table {path} has changed since influent '{name}' was read from it"
            )
        files = {str(path): source.fingerprint}
    else:
        files = {}  # written by write_spec from the series in memory
        out["_series_object"] = series
    return out | {
        "Q": None,
        "T": None,
        "composition": {},
        "series": str(source.location) if source is not None and files else None,
        # The file as it stands is on its own clock; a series in memory is
        # written on the plant's.
        "time_unit": own_clock if files else None,
        "units": None,
    }, files


def _scheduled(name: str, key: str, value):
    """One value of a patterned influent, as a spec holds it: an expression stays
    the text it was written as, a number is written as a float."""
    if isinstance(value, str):
        return value
    value = float(value)
    if not math.isfinite(value):
        raise SpecError(f"influent '{name}' holds a value that is not finite ({key})")
    return value


def _translator_spec(t, where) -> dict:
    from aquakin.plant.catalog import kind_plain

    try:
        return kind_plain(t, _translators(), "translator", _TRANSLATOR_MODELS)
    except ValueError as exc:
        raise SpecError(f"{where}: {exc}") from None


def _seed_spec(stream, model, where) -> dict:
    import numpy as np

    if stream.model is not model:
        raise SpecError(f"{where}: a seed in another model than its destination unit's")
    extra = set(stream.scalars) - {"T"}
    if extra:
        raise SpecError(f"{where}: seed scalars {sorted(extra)} cannot be written in a spec")
    C = np.asarray(stream.C)
    return {
        "Q": float(stream.Q),
        "T": float(stream.scalars["T"]) if "T" in stream.scalars else None,
        "concentrations": {sp: float(v) for sp, v in zip(model.species, C, strict=True)},
    }


def _group_to_write(plant, name: str):
    """The unit group ``name`` as its member units now are, refused where it
    cannot say what they hold."""
    group, lost = group_as_solved(plant, name)
    if lost:
        raise SpecError(
            f"unit '{name}' is written to a file as one tank, which cannot say "
            f"{', '.join(lost)}: set it alike in every zone, or build the zones as "
            "separate units"
        )
    return group


def plant_to_spec(plant, path=None, *, models=None) -> dict:
    """The plant as a spec that :meth:`Plant.from_spec` rebuilds.

    Bound as :meth:`Plant.to_spec`. Every setting is written in full.

    Parameters
    ----------
    plant : Plant or CompiledPlant
        The plant to write.
    path : str or pathlib.Path, optional
        Write the spec to this file with :func:`write_spec`, which copies the
        models and influent tables it uses into ``models/`` and ``data/`` beside
        it when they are not already in its folder, and writes paths relative to
        it. Without a path, model files are named by absolute path, and a
        time-varying influent read from no file is refused.
    models : dict, optional
        ``{model name: model YAML path}`` for a model that was not read with
        ``load_model_from_file`` but is that file's content.

    Returns
    -------
    dict
        The spec (plain data), as written when ``path`` is given.

    Raises
    ------
    SpecError
        If the plant holds something a spec cannot express yet (the message
        names it), or a model or table file changed since it was read.
    """
    from aquakin.plant.catalog import unit_settings
    from aquakin.plant.translators import IdentityTranslator

    temperature_model = _temperature_model_name(plant.temperature_model)
    refs = _ModelRefs(models)
    tables = _TableRefs()
    derived = plant._derived_units
    files: dict[str, str] = {}

    units: dict[str, dict] = {}
    plant._settle_inputs()
    for name, series in plant._influents_added.items():
        units[name], f = _influent_entry(name, series, plant.time_unit, refs)
        files.update(f)
    groups = group_of(plant)
    order: list[str] = plant._insertion_order
    for member in order:
        if member in derived:
            continue
        # A group's members are written as the group, where its first one was added.
        written = groups.get(member, member)
        if written in units:
            continue
        unit = _group_to_write(plant, written) if member in groups else plant.units[member]
        try:
            kind, settings = unit_settings(unit, full=True, model_ref=refs, table_ref=tables)
        except ValueError as exc:
            raise SpecError(str(exc)) from None
        units[written] = {"kind": kind, **settings}
        if written in tables.pending:
            units[written]["_tables"] = tables.pending[written]
    for name, label in plant.labels.items():
        if name in units:
            entry = units[name]
            units[name] = {"kind": entry.pop("kind"), "label": label, **entry}

    connections = []
    for i, c in enumerate(plant.connections):
        if c.to_unit in derived or c.from_unit in derived or is_internal(plant, c):
            continue
        where = f"connection {i}"
        try:
            src = (
                f"{c.from_port}.out"
                if c.from_unit is None
                else spec_endpoint(plant, c.from_unit, c.from_port, "source")
            )
            dst = spec_endpoint(plant, c.to_unit, c.to_port, "destination")
        except WiringError as exc:
            raise SpecError(f"{where}: {exc}") from None
        extra = {}
        # Only the bare class means "no translation": a subclass of it is a
        # user's own translator and must be refused like any other.
        if type(c.translator) is not IdentityTranslator:
            extra["translator"] = _translator_spec(c.translator, where)
        if c.initial_value is not None:
            extra["seed"] = _seed_spec(c.initial_value, plant.units[c.to_unit].model, where)
        connections.append({"from": src, "to": dst, **extra} if extra else f"{src} -> {dst}")

    spec: dict[str, Any] = {
        "format": SPEC_FORMAT,
        "aquakin": aquakin_version(),
        "name": plant.name,
        "options": {
            **{key: getattr(plant, key) for key in _OPTION_KEYS},
            "temperature_model": temperature_model,
        },
        "models": _with_parameters(refs.used, plant._parameter_defaults),
        "files": files | tables.files,
        "units": units,
        "connections": connections,
        "streams": dict(plant.named_streams),
        "influent_endpoint": plant.influent_endpoint,
        "effluent_endpoint": plant.effluent_endpoint,
        "design_flow": plant.design_flow,
    }
    if path is not None:
        return write_spec(spec, path)
    pending = [u for u, e in units.items() if "_series_object" in e]
    if pending:
        raise SpecError(
            f"influent '{pending[0]}' varies in time; write the spec to a file "
            f"(Plant.to_spec(path)) so its series can be written beside it"
        )
    if tables.pending:
        unit, held = next(iter(tables.pending.items()))
        raise SpecError(
            f"'{next(iter(held))}' of unit '{unit}' was read from no file; write the spec "
            f"to a file (Plant.to_spec(path)) so its table can be written beside it"
        )
    return spec


# ---------------------------------------------------------------------------
# Writing a spec file (shared by Plant.to_spec and the flowsheet editor)
# ---------------------------------------------------------------------------


def _within(path: Path, folder: Path) -> Path | None:
    try:
        return path.resolve().relative_to(folder.resolve())
    except ValueError:
        return None


def _extends_of(text: str, where: str):
    """The ``extends:`` value of a model file's text (``None`` without one)."""
    try:
        data = load_yaml(text) or {}
    except yaml.YAMLError as exc:
        raise SpecError(f"{where} is not valid YAML: {exc}") from None
    if not isinstance(data, dict):
        return None
    meta = data.get("model")
    base = meta.get("extends") if isinstance(meta, dict) else None
    return base if base is not None else data.get("extends")


def _is_file_base(base) -> bool:
    """Whether an ``extends:`` value names a file (else a shipped model), as the loader reads it."""
    return isinstance(base, str) and ("/" in base or "\\" in base or base.endswith(".yaml"))


def _model_chain(src: Path, where: str) -> list[Path]:
    """A model file and every file it ``extends:``, in order (shipped bases end the chain)."""
    if not src.is_file():
        raise SpecError(f"{where}: model file {src} does not exist")
    chain = [src.resolve()]
    while True:
        base = _extends_of(read_yaml_text(chain[-1]), str(chain[-1]))
        if base is None or not _is_file_base(base):
            return chain
        nxt = Path(base)
        nxt = (nxt if nxt.is_absolute() else chain[-1].parent / nxt).resolve()
        if nxt in chain:
            raise SpecError(f"{where}: the extends chain of {src} returns to {nxt}")
        if not nxt.is_file():
            raise SpecError(f"{where}: {chain[-1]} extends {base!r}, which does not exist")
        chain.append(nxt)


_EXTENDS_LINE = re.compile(
    r"^(?P<head>[ \t]*extends[ \t]*:[ \t]*)(?P<q>['\"]?)[^'\"#\n]+?(?P=q)(?P<tail>[ \t]*(#.*)?)$",
    re.MULTILINE,
)


def _rewrite_extends(text: str, base: str, where: str) -> str:
    """``text`` with its one ``extends:`` line pointing at ``base`` (comments kept)."""
    found = _EXTENDS_LINE.findall(text)
    if len(found) != 1:
        raise SpecError(
            f"{where}: cannot find its one 'extends:' line to point it at the copied {base}"
        )
    return _EXTENDS_LINE.sub(lambda m: f"{m['head']}{base}{m['tail']}", text)


def _plan_model(name: str, src: Path, folder: Path, writes: list) -> str:
    """Where model ``name`` sits relative to the spec, adding any copies it needs to ``writes``.

    A model whose whole ``extends:`` chain lies inside the spec's folder stays where
    it is. Otherwise the whole chain is brought into ``models/`` (the model as
    ``<name>.yaml``, each base beside it, each file's ``extends:`` pointing at the
    next copy), so the project holds everything it is built from.
    """
    where = f"models.{name}"
    chain = _model_chain(src, where)
    if all(_within(p, folder) is not None for p in chain):
        inside = _within(src, folder)
        assert inside is not None, "src is the chain's first file"
        return inside.as_posix()
    dests = [folder / "models" / f"{name}.yaml"]
    used = {dests[0].name}
    for p in chain[1:]:
        candidate, i = f"{p.stem}.yaml", 2
        while candidate in used:
            candidate, i = f"{p.stem}_{i}.yaml", i + 1
        used.add(candidate)
        dests.append(folder / "models" / candidate)
    for i, (p, dest) in enumerate(zip(chain, dests, strict=True)):
        text = read_yaml_text(p)
        if i + 1 < len(chain):
            text = _rewrite_extends(text, dests[i + 1].name, str(p))
        writes.append((dest, text.encode(), f"model '{name}'", p))
    return f"models/{name}.yaml"


def _check_writes(writes: list) -> None:
    """Refuse a planned copy that would replace a different file, or two that disagree."""
    planned: dict[Path, bytes] = {}
    for dest, content, what, src in writes:
        key = dest.resolve()
        if key in planned and planned[key] != content:
            raise SpecError(f"{what}: two different files would be written to {dest}")
        planned[key] = content
        if dest.exists() and dest.read_bytes() != content:
            if src is not None and src.resolve() == key:
                continue  # the file itself, with its extends: line updated
            raise SpecError(
                f"{what}: {dest} already exists with different content; move it or rename "
                f"the {what.split()[0]} so its file can be written"
            )


def _do_writes(writes: list) -> None:
    for dest, content, _, _ in writes:
        if dest.exists() and dest.read_bytes() == content:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)


def _plan_table(source, dest: Path, content, folder: Path, base: Path, writes: list, what, where):
    """Plan a table file of a spec (an influent's series, a sensor's noise).

    The file is written at ``dest`` in ``folder`` from ``content`` when that is
    given (a table held in memory); otherwise the file at ``source`` stays where
    it is when it sits inside ``folder`` and is copied to ``dest`` when not.

    Returns
    -------
    tuple
        The path to write in the spec (relative to ``folder``), and the file's content.
    """
    if content is not None:
        writes.append((folder / dest, content, what, None))
        return dest.as_posix(), content
    src = _located(source, base, where)
    if not src.is_file():
        raise SpecError(f"{where}: {src} does not exist")
    content = src.read_bytes()
    rel = _within(src, folder)
    if rel is None:
        writes.append((folder / dest, content, what, src))
        rel = dest
    return rel.as_posix(), content


def _series_bytes(series) -> bytes:
    """An in-memory influent series as the table file :func:`write_influent_table` writes."""
    from aquakin.plant.influent import write_influent_table

    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "series.csv"
        write_influent_table(series, target)
        return target.read_bytes()


def _canonical_number(v):
    """A number setting in one spelling: a float, or ``"inf"`` / ``"-inf"``."""
    if isinstance(v, str):
        return v.strip().lower().replace("+", "")
    v = float(v)
    return v if math.isfinite(v) else ("inf" if v > 0 else "-inf")


def _canonical_parameters(parameters, name: str) -> dict[str, float]:
    """A model's parameter defaults (``models.<name>.parameters``) in one
    spelling: each a finite float, in name order."""
    if not isinstance(parameters, dict):
        raise SpecError(f"models.{name}.parameters must map parameter names to numbers")
    canonical = {}
    for param, value in sorted(parameters.items()):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise SpecError(f"models.{name}.parameters.{param}: {value!r} is not a finite number")
        canonical[param] = float(value)
    return canonical


def _digest_of(data) -> str:
    """The sha256 of ``data`` written as canonical JSON."""
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _canonical_scheduled(v):
    """A number-or-expression setting in one spelling: a number (``2000``,
    ``"2000"``, ``"inf"``) as :func:`_canonical_number` writes it, an expression
    as the text it was written as."""
    return v if is_time_expression(v) else _canonical_number(float(v))


def _canonical_settings(kind, settings: dict, where: str, time_unit: str | None) -> dict:
    """``settings`` checked strictly against ``kind`` and with every number a float.

    So that ``1000`` and ``1000.0`` (a hand edit, a JSON writer) are one plant.
    ``None`` values (unset; required ones too, in a draft) are kept as they are,
    but for a default stated per day (``clock_defaults.day_default``), which is
    its value on the plant's clock ``time_unit``, the number the plant runs with
    and ``to_spec`` writes.
    """
    from aquakin.plant.catalog import (
        aeration_field_unset,
        filled_aeration,
        filled_on_clock,
        validate_settings,
    )

    try:
        validate_settings(kind, {k: v for k, v in settings.items() if v is not None})
    except ValueError as exc:
        raise SpecError(f"{where}: {exc}") from None
    settings_of = {s.name: s for s in kind.settings}
    types = {name: s.type for name, s in settings_of.items()}
    out = {}
    for k, v in settings.items():
        t = types.get(k)
        per_day = settings_of[k].per_day if k in settings_of else None
        if v is None:
            out[k] = None if per_day is None else on_clock(per_day[0], per_day[1], time_unit)
        elif t == "number":
            out[k] = _canonical_number(v)
        elif t in ("port_map", "number_map", "conditions", "species_values"):
            out[k] = {key: _canonical_number(x) for key, x in v.items()}
        elif t == "scheduled_number":
            out[k] = _canonical_scheduled(v)
        elif t in ("scheduled_port_map", "scheduled_species_values"):
            out[k] = {key: _canonical_scheduled(x) for key, x in v.items()}
        elif t == "aeration":
            # Every field, so a default left out and one written out are one
            # plant (and one fingerprint), as for ``records`` below. A draft's
            # aeration the class refuses (a negative kla) builds no plant, so it
            # has no filled form: it is compared, and saved, as written.
            try:
                filled = filled_aeration(v, time_unit) if v else v
            except ValueError:
                filled = v
            out[k] = {
                key: _canonical_number(x)
                if isinstance(x, (int, float)) and not isinstance(x, bool)
                else x
                for key, x in filled.items()
                if not aeration_field_unset(key, x)
            }
        elif t in ("records", "tagged"):
            # Every argument of every record, so a default left out and one
            # written out are one plant (and one fingerprint).
            out[k] = filled_on_clock(settings_of[k], v, time_unit)
        elif t == "reagent":
            composition = {key: _canonical_number(x) for key, x in v.get("composition", {}).items()}
            out[k] = {**v, "composition": composition}
        else:
            out[k] = v
    return out


def write_spec(spec: dict, path, *, base_dir=None) -> dict:
    """Write a spec file that holds the whole plant, and return what was written.

    The one writer behind :meth:`Plant.to_spec` and the flowsheet editor's
    Save. It checks every unit's settings (a draft may leave required ones
    unset, and they stay so), fills in the optional ones from the catalogue
    defaults with every number a float,
    records the aquakin version and the current sha256 of every model and
    influent table, copies a model (with its whole ``extends:`` chain) or a
    table from outside the spec's folder into ``models/`` or
    ``data/<unit>.csv``, writes their paths relative to the spec, and replaces
    the file atomically (written to a temporary file, then renamed). Everything
    is checked before any file is touched, so a refused spec leaves the folder
    as it was.

    Parameters
    ----------
    spec : dict
        The spec to write (its relative paths are relative to ``base_dir``).
    path : str or pathlib.Path
        The spec file (``.json`` as JSON, anything else as YAML).
    base_dir : str or pathlib.Path, optional
        Where ``spec``'s relative paths point from (the editor's open folder);
        by default, the folder of ``path``.

    Returns
    -------
    dict
        The spec as written (plain JSON-compatible data).

    Raises
    ------
    SpecError
        If a unit kind or setting is unknown or of the wrong type (NaN included),
        a referenced file is missing, or a file to copy would overwrite another.
    """
    from aquakin.plant.catalog import table_bytes, unit_kind, unset_spec_required

    path = Path(path)
    folder = path.parent if str(path.parent) else Path(".")
    base = Path(base_dir) if base_dir is not None else folder
    spec = dict(spec)
    writes: list = []  # (destination, content, what, source file or None)

    models = {}
    for name, ref in (spec.get("models") or {}).items():
        _check_identifier_or_error("model name", name)
        source, pset = ref.get("source", "shipped"), ref.get("parameter_set")
        relative = "shipped"
        if source != "shipped":
            src = _located(source, base, f"models.{name}")
            relative = _plan_model(name, src, folder, writes)
        digest = _ref_fingerprint(name, _ModelRef(source=source, parameter_set=pset), base)
        models[name] = {"source": relative, "sha256": digest}
        for key in ("copy_of", "parameter_set"):
            if ref.get(key) is not None:
                models[name][key] = ref[key]
        if ref.get("parameters"):
            models[name]["parameters"] = _canonical_parameters(ref["parameters"], name)

    files: dict[str, str] = {}
    units = {}
    for uid, entry in (spec.get("units") or {}).items():
        entry = dict(entry)
        kind = entry.pop("kind")
        label = entry.pop("label", None)
        series_obj = entry.pop("_series_object", None)
        held = entry.pop("_tables", {})
        entry = _without_draft_keys(entry)
        try:
            k = unit_kind(kind)
        except KeyError as exc:
            raise SpecError(f"units.{uid}: {exc.args[0]}") from None
        clock = (spec.get("options") or {}).get("time_unit")
        # The catalogue's placement default for a setting the constructor requires
        # is not the user's value: it is left out, as the reader refuses it unset.
        unset = {n for group in unset_spec_required(k, entry) for n in group}
        filled = {n: v for n, v in {**k.defaults(), **entry}.items() if n not in unset}
        settings = _canonical_settings(k, filled, f"units.{uid}", clock)
        planned = []  # (setting, file name in data/, content held in memory or None, what)
        if kind == "influent" and (settings.get("series") is not None or series_obj is not None):
            content = None if series_obj is None else _series_bytes(series_obj)
            planned.append(("series", f"{uid}.csv", content, f"influent '{uid}'"))
        for t in _table_settings(k):
            if settings.get(t.name) is not None or t.name in held:
                content = None if t.name not in held else table_bytes(t, held[t.name])
                planned.append((t.name, f"{uid}_{t.name}.csv", content, f"unit '{uid}'"))
        for name, file_name, content, what in planned:
            dest = Path("data") / file_name
            where = f"units.{uid}.{name}"
            relative, content = _plan_table(
                settings.get(name), dest, content, folder, base, writes, what, where
            )
            settings[name] = relative
            files[relative] = hashlib.sha256(content).hexdigest()
        units[uid] = {"kind": kind, **({"label": label} if label else {}), **settings}

    out = {
        "format": SPEC_FORMAT,
        "aquakin": aquakin_version(),
        "name": spec.get("name", "plant"),
        "options": {**_Options().model_dump(), **(spec.get("options") or {})},
        "models": models,
        "files": files,
        "units": units,
        "connections": list(spec.get("connections") or []),
        "streams": dict(spec.get("streams") or {}),
    }
    for key in ("influent_endpoint", "effluent_endpoint", "design_flow"):
        if spec.get(key):  # unset is the default: a "null" line would only clutter the file
            out[key] = spec[key]
    if spec.get("layout"):
        out["layout"] = spec["layout"]
    # Read with the models where the spec has them now: not yet copied.
    given = {**out, "models": spec.get("models") or {}}
    current = _read_without_former_settings(given, base).connections
    out["connections"] = [
        {**entry, "translator": now.translator}
        if not isinstance(now, str) and now.translator
        else entry
        for entry, now in zip(out["connections"], current, strict=True)
    ]
    _check_document(out)
    try:
        json_text = json.dumps(out, indent=2, allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise SpecError(f"the spec holds a value a spec file cannot: {exc}") from None
    if path.suffix == ".json":
        text = json_text
    else:
        text = dump_yaml(out)
    _check_writes(writes)

    _do_writes(writes)
    write_text_atomic(path, text)
    return out


def _check_document(out: dict) -> None:
    """Check a spec about to be written as :func:`plant_from_spec` reads it:
    the document's schema (options, streams, endpoints), and each connection's
    form and translator. A unit's settings are checked by the caller."""
    doc = _validate(out)
    for i, raw in enumerate(doc.connections):
        where = f"connections[{i}]"
        connection = _parse_connection(raw, where)
        if connection.translator:
            _translator_settings(connection.translator, where)


def _check_identifier_or_error(what: str, name: str) -> None:
    try:
        _check_identifier(what, name)
    except ValueError as exc:
        raise SpecError(str(exc)) from None


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def _canonical_endpoint(endpoint: str, ports: dict, side: str) -> str:
    unit, _, port = endpoint.strip().partition(".")
    unit, port = unit.strip(), port.strip()
    if not port:
        found = ports.get(unit, ([], []))[0 if side == "input" else 1]
        if len(found) == 1:
            port = found[0]
    return f"{unit}.{port}"


def spec_inputs(spec, *, base_dir=None) -> dict[str, str]:
    """Fingerprints of what a spec simulates, one per input, from current content.

    Parameters
    ----------
    spec : dict or str or pathlib.Path
        The spec, or the path of a file holding it.
    base_dir : str or pathlib.Path, optional
        Where a mapping's relative paths point from (a file's own folder otherwise).

    Returns
    -------
    dict
        ``{"flowsheet": ..., "model:<name>": ..., "table:<unit>": ...}``: the
        flowsheet (options, units in order with every setting, connections in a
        canonical form, streams and endpoints; not layout, labels, the plant's
        name or where files sit), each model by the fingerprint of its current
        content, and each influent table by the sha256 of its current bytes.
        A result records these to tell, later, whether it is stale and which
        input changed.
    """
    spec, base_dir = _resolve(spec, base_dir)

    def model_digest(name, ref):
        return _ref_fingerprint(name, ref, base_dir)

    def table_digest(key, source):
        return _file_digest(_located(source, base_dir, f"units.{key}"))

    doc = _read_without_former_settings(spec, base_dir)
    return _inputs_of(doc, model_digest, table_digest)


def _inputs_of(doc: _Document, model_digest, table_digest) -> dict[str, str]:
    """:func:`spec_inputs` of a validated spec, its models and tables digested
    by the given callables.

    Parameters
    ----------
    doc : _Document
        The validated spec.
    model_digest : callable
        ``model_digest(name, ref)``: the fingerprint of model ``name``.
    table_digest : callable
        ``table_digest(key, source)``: the sha256 of the table read from
        ``source``, ``key`` naming it: an influent's unit name for its series,
        ``"<unit>.<setting>"`` for another table setting (a sensor's noise).

    Returns
    -------
    dict
        As :func:`spec_inputs` returns.
    """
    from aquakin.plant.catalog import unit_kind

    inputs = {f"model:{name}": model_digest(name, ref) for name, ref in doc.models.items()}
    # Only a model with parameter defaults gains an input, so specs written
    # before they could be set keep their fingerprints.
    inputs |= {
        f"parameters:{name}": _digest_of(ref.parameters)
        for name, ref in doc.models.items()
        if ref.parameters
    }
    units, ports = [], {}
    for uid, entry in doc.units.items():
        try:
            kind = unit_kind(entry.kind)
        except KeyError as exc:
            raise SpecError(f"units.{uid}: {exc.args[0]}") from None
        extra = _without_draft_keys(entry.model_extra or {})
        settings = _canonical_settings(
            kind, {**kind.defaults(), **extra}, f"units.{uid}", doc.options.time_unit
        )
        # A setting added after plants were first saved counts only once set.
        when_set = {s.name: s.default for s in kind.settings if s.written_when_set}
        settings = {k: v for k, v in settings.items() if k not in when_set or v != when_set[k]}
        ports[uid] = kind.ports_for(settings)
        if settings.get("series") is not None:
            inputs[f"table:{uid}"] = table_digest(uid, settings["series"])
            settings["series"] = "<table>"  # where the table sits does not matter
        for t in _table_settings(kind):
            if settings.get(t.name) is not None:
                key = _table_key(uid, t.name)
                inputs[f"table:{key}"] = table_digest(key, settings[t.name])
                settings[t.name] = "<table>"
        units.append([uid, entry.kind, settings])
    connections = []
    for i, raw in enumerate(doc.connections):
        c = _parse_connection(raw, f"connections[{i}]")
        connections.append(
            {
                "from": _canonical_endpoint(c.source, ports, "output"),
                "to": _canonical_endpoint(c.to, ports, "input"),
                "translator": _translator_settings(c.translator, f"connections[{i}]")[1]
                if c.translator
                else None,
                "seed": c.seed.model_dump() if c.seed is not None else None,
            }
        )
    # design_flow is left out: it only decides whether a feed warns.
    flowsheet = {
        "format": SPEC_FORMAT,
        "options": _fingerprinted_options(doc.options.model_dump()),
        "units": units,
        "connections": connections,
        "streams": doc.streams,
        "influent_endpoint": doc.influent_endpoint,
        "effluent_endpoint": doc.effluent_endpoint,
    }
    text = json.dumps(flowsheet, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {"flowsheet": hashlib.sha256(text.encode()).hexdigest(), **inputs}


def spec_fingerprint(spec, *, base_dir=None) -> str:
    """One fingerprint of the plant a spec builds: :func:`spec_inputs` combined.

    It changes when what is simulated changes (a setting, a connection, unit
    order, the content of a model or influent table) and not otherwise (layout,
    labels, the plant's name, how a connection is spelled, where a file sits).
    The aquakin version is left out: record it beside the fingerprint.

    Parameters
    ----------
    spec : dict or str or pathlib.Path
        The spec, or the path of a file holding it.
    base_dir : str or pathlib.Path, optional
        Where a mapping's relative paths point from.

    Returns
    -------
    str
        A 64-character hex digest.
    """
    return _combined(spec_inputs(spec, base_dir=base_dir))


def _combined(inputs: dict[str, str]) -> str:
    """One digest of :func:`spec_inputs`' fingerprints (:func:`spec_fingerprint`)."""
    text = json.dumps(inputs, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _built_fingerprint(doc: _Document, models: dict, influents: dict, tables: dict) -> str:
    """:func:`spec_fingerprint` of the plant :func:`plant_from_spec` built.

    The models and influent tables are digested as they were read (the
    fingerprint ``load_model`` / ``load_model_from_file`` and
    ``read_influent_table`` record on what they return), not as the files are
    now: a file edited after it was read, while the plant was built or before
    a cached shipped model was reloaded, must not give two different plants
    one fingerprint.

    Parameters
    ----------
    doc : _Document
        The validated spec.
    models : dict
        ``{name: CompiledModel}`` as loaded.
    influents : dict
        ``{unit: InfluentSeries}`` as built.
    tables : dict
        ``{"<unit>.<setting>": value}``: the other table settings as read (a
        sensor's :class:`~aquakin.plant.noise.NoiseRecord`).

    Returns
    -------
    str
        A 64-character hex digest.
    """
    inputs = _inputs_of(
        doc,
        lambda name, ref: _loaded_fingerprint(models[name]),
        lambda key, source: _loaded_fingerprint(
            influents[key] if key in influents else tables[key]
        ),
    )
    return _combined(inputs)


def spec_changes(spec, *, base_dir=None) -> list[str]:
    """The models and tables whose content differs from what the spec recorded.

    Parameters
    ----------
    spec : dict or str or pathlib.Path
        The spec, or the path of a file holding it.
    base_dir : str or pathlib.Path, optional
        Where a mapping's relative paths point from.

    Returns
    -------
    list of str
        One line per changed input (empty when nothing changed).
    """
    spec, base_dir = _resolve(spec, base_dir)
    doc = _validate(spec)
    changed = []
    for name, ref in doc.models.items():
        if ref.sha256 is None:
            continue
        if _ref_fingerprint(name, ref, base_dir) != ref.sha256:
            changed.append(f"model '{name}' ({ref.source}) has changed")
    for source, recorded in doc.files.items():
        path = _located(source, base_dir, source)
        if not path.is_file():
            changed.append(f"{source} is missing")
        elif _file_digest(path) != recorded:
            changed.append(f"{source} has changed")
    return changed


def check_spec(spec, *, base_dir=None) -> dict:
    """Build a plant from ``spec`` and report :meth:`Plant.check` on it.

    Parameters
    ----------
    spec : dict or str or pathlib.Path
        As for :meth:`Plant.from_spec`.
    base_dir : str or pathlib.Path, optional
        As for :meth:`Plant.from_spec`.

    Returns
    -------
    dict
        ``{"ok": True, "unfed": [...], "dangling": [...], "recycles": [...],
        "unit_issues": [...], "warnings": [...]}`` when the plant builds
        (``unfed`` input ports are the errors; ``unit_issues`` are the findings
        of :meth:`Plant.check_units`, each ``{"severity", "where", "detail"}``,
        an ``"error"`` being two declared units that disagree, which makes a
        solve wrong; ``warnings`` name the evaluation roles, ``effluent`` and
        ``wastage``, that a plant with an activated-sludge reactor does not
        name in its ``streams:``, after :attr:`PlantCheck.warnings`), or
        ``{"ok": False, "error": message, "type": class name}`` when it does
        not (see :func:`~aquakin.plant.errors.error_reply`).
    """
    from aquakin.plant.plant import Plant

    try:
        with warnings.catch_warnings():
            # The reply says only whether the plant builds and which ports are
            # unfed; a SpecWarning (a model or file changed since the spec was
            # written) is not part of it.
            warnings.simplefilter("ignore", SpecWarning)
            plant = Plant.from_spec(spec, base_dir=base_dir)
            result = plant.check()
    except Exception as exc:
        return {"ok": False, **error_reply(exc)}
    return {
        "ok": True,
        "unfed": list(result.unfed_ports),
        "dangling": list(result.dangling_outputs),
        "recycles": list(result.recycles),
        "unit_issues": [
            {"severity": i.severity, "where": i.where, "detail": i.detail}
            for i in result.unit_issues
        ],
        "warnings": list(result.warnings)
        + [
            f"no stream is named '{role}': name it under streams: for an evaluation "
            f"to report the {_ROLE_FIGURES[role]}"
            for role in missing_roles(plant)
        ],
    }


#: What an evaluation cannot report without each role ``check_spec`` warns about.
_ROLE_FIGURES = {
    "effluent": "effluent quality",
    "wastage": "sludge production and age",
}
