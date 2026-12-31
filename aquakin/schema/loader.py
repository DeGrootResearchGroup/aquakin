"""YAML -> validated ModelSpec -> CompiledModel."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import replace
from importlib.resources import files
from pathlib import Path
from typing import Literal

import yaml
from pydantic import ValidationError

from aquakin.core.compiler import compile_model
from aquakin.core.model import CompiledModel
from aquakin.core.parameter_set import ParameterSet
from aquakin.core.ph_solver import check_activity_model
from aquakin.core.provenance import Source
from aquakin.schema.inheritance import (
    apply_remove,
    drop_removed_species,
    merge_spec,
    pop_inheritance_keys,
    refuse_own_removed_coefficients,
)
from aquakin.schema.model_spec import ModelSpec
from aquakin.schema.parameter_sets import (
    ParameterSetWarning,
    apply_parameter_set,
    find_parameter_set,
    in_units_of,
    parameter_set_cautions,
    parameter_sets_of,
    unconverted_units,
)
from aquakin.utils.yaml_text import load_yaml, read_yaml_text


def parse_model_yaml(text: str):
    """Parse a model YAML document with the safe loader, refusing duplicate keys.

    Scalars follow YAML 1.2 (:class:`aquakin.utils.yaml_text.Yaml12Loader`), so
    a species or parameter named ``NO``, ``ON``, ``Y`` or ``N`` is a name, not a
    boolean, and needs no quotes.

    Parameters
    ----------
    text : str
        The YAML text.

    Returns
    -------
    object
        The parsed document (a mapping for a model file).

    Raises
    ------
    yaml.YAMLError
        If the text is not valid YAML, or a mapping in it repeats a key (the
        message names the key and both lines).
    """
    return load_yaml(text)


def _read_base(extends: str, base_dir, source: str, texts: Mapping[Path, str]):
    """Read a base model's YAML text for an ``extends:`` directive.

    ``extends`` is a shipped model *name* (resolved via the package
    resources), unless it contains a path separator or ends in ``.yaml``, in
    which case it is a path relative to the extending file's directory.
    A file in ``texts`` is given that text in place of what it holds on disk.
    Returns ``(text, base_dir_for_that_file, base)``, ``base`` naming the base
    as :attr:`Source.bases <aquakin.core.provenance.Source.bases>` does.
    """
    if "/" in extends or "\\" in extends or extends.endswith(".yaml"):
        p = Path(extends)
        if not p.is_absolute() and base_dir is not None:
            p = Path(base_dir) / p
        if not p.is_file():
            raise FileNotFoundError(f"{source}: extends: base file not found: {p}")
        text = texts.get(p.resolve())
        text = read_yaml_text(p) if text is None else text
        return text, p.parent, ("file", str(p.resolve()))
    resource = files("aquakin.models") / f"{extends}.yaml"
    if not resource.is_file():
        available = sorted(
            q.name.removesuffix(".yaml")
            for q in files("aquakin.models").iterdir()
            if q.name.endswith(".yaml")
        )
        raise FileNotFoundError(
            f"{source}: extends: base model '{extends}' not found. Available: {available}"
        )
    return resource.read_text(encoding="utf-8"), None, ("shipped", extends)


def _resolve_inheritance(
    data: dict, source: str, base_dir, seen: tuple, texts: Mapping[Path, str]
) -> tuple[dict, tuple]:
    """Resolve ``model.extends`` by merging onto the (recursively resolved)
    base mapping; apply ``remove:``. Returns a plain model mapping ready for
    schema validation, and the chain of bases it read, nearest first (see
    :attr:`Source.bases <aquakin.core.provenance.Source.bases>`). ``remove:``
    is applied to the base before the merge, so a name it drops can be declared
    afresh, and a species it drops loses its coefficients after the merge. A
    no-``extends`` mapping is returned unchanged, with an empty chain."""
    extends, remove = pop_inheritance_keys(data, source)
    if extends is None:
        if remove is not None:
            raise ValueError(
                f"{source}: 'remove:' has no effect without 'extends:' "
                f"(there is no base model to remove pieces from)."
            )
        return data, ()
    if extends in seen:
        raise ValueError(f"{source}: cyclic 'extends' chain: {' -> '.join(seen + (extends,))}.")
    base_text, base_base_dir, base = _read_base(extends, base_dir, source, texts)
    try:
        base_data = parse_model_yaml(base_text)
    except yaml.YAMLError as exc:
        raise ValueError(f"{source}: failed to parse base '{extends}': {exc}") from exc
    if not isinstance(base_data, dict):
        raise ValueError(f"{source}: base model '{extends}' top-level YAML must be a mapping.")
    base_data, further = _resolve_inheritance(
        base_data, f"base model '{extends}'", base_base_dir, seen + (extends,), texts
    )
    if remove is not None:
        base_data = apply_remove(base_data, remove, source)
        refuse_own_removed_coefficients(data, remove, source)
    merged = drop_removed_species(merge_spec(base_data, data, source=source), remove)
    return merged, (base, *further)


def resolve_extends(data: dict, source: str, base_dir=None) -> dict:
    """A parsed model mapping with its ``extends`` chain merged in, not yet validated.

    The one resolution of ``extends:`` (a shipped model's name, or a path
    relative to ``base_dir``) and ``remove:``, which every loader goes through.

    Parameters
    ----------
    data : dict
        The model YAML as :func:`parse_model_yaml` returns it. Its ``extends``
        and ``remove`` keys are taken out of it.
    source : str
        A name for messages.
    base_dir : str or Path, optional
        The directory a relative ``extends:`` path is read from.

    Returns
    -------
    dict
        The whole model as one mapping; ``data`` itself when it extends nothing.

    Raises
    ------
    FileNotFoundError
        If a base cannot be found.
    ValueError
        If the chain is cyclic, a base is not a YAML mapping, or ``remove:`` is
        given without ``extends:``.
    """
    return _resolve_inheritance(data, source, base_dir, (), {})[0]


def resolve_model_data(
    text: str, source: str, base_dir=None, *, texts: Mapping[Path, str] | None = None
) -> dict:
    """A model YAML's mapping with its ``extends`` chain merged in, not yet validated.

    Parameters
    ----------
    text : str
        The model YAML.
    source : str
        A name for messages.
    base_dir : str or Path, optional
        The directory a relative ``extends:`` path is read from.
    texts : mapping of pathlib.Path to str, optional
        The text to read for a base file, by its resolved path, in place of what
        it holds on disk: a base edited but not yet written.

    Returns
    -------
    dict
        The whole model as one mapping, as :class:`ModelSpec` validates it.

    Raises
    ------
    ValueError
        If the text is not a YAML mapping, or its ``extends`` chain cannot be
        resolved.
    """
    return _resolve_text(text, source, base_dir, texts)[0]


def _resolve_text(
    text: str, source: str, base_dir, texts: Mapping[Path, str] | None = None
) -> tuple[dict, tuple]:
    """:func:`resolve_model_data`'s mapping and the ``extends`` chain it read."""
    try:
        data = parse_model_yaml(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Failed to parse YAML from {source}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Top-level YAML in {source} must be a mapping, got {type(data).__name__}")
    return _resolve_inheritance(data, source, base_dir, (), texts or {})


def model_fingerprint(text: str, source: str, base_dir=None) -> str:
    """sha256 of a model YAML's content with its ``extends`` chain merged in.

    Two files that resolve to the same model (formatting and comments aside)
    have the same fingerprint, and a change to a base model reaches every model
    that extends it.

    Parameters
    ----------
    text : str
        The model YAML.
    source : str
        A name for messages.
    base_dir : str or Path, optional
        The directory a relative ``extends:`` path is read from.

    Returns
    -------
    str
        A 64-character hex digest.

    Raises
    ------
    ValueError
        If the text is not valid YAML or not a mapping, or its ``extends``
        chain is invalid: the model is read by :func:`resolve_model_data`.
    FileNotFoundError
        If a base model in the ``extends`` chain cannot be found.
    """
    return data_fingerprint(resolve_model_data(text, source, base_dir))


def data_fingerprint(data: dict) -> str:
    """:func:`model_fingerprint` of a mapping already resolved, such as
    :func:`shipped_model_data` and :func:`model_file_data` return."""
    import hashlib
    import json

    canonical = json.dumps(data, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _yaml_to_spec(text: str, source: str, *, base_dir=None) -> ModelSpec:
    return _validated(resolve_model_data(text, source, base_dir), source)


def _build(
    text: str,
    where: str,
    origin: tuple[Literal["shipped", "file"], str],
    *,
    base_dir=None,
    activity_model: str | None = None,
    parameter_set: str | None = None,
) -> CompiledModel:
    """Compile a model YAML, from one parse, with the options of :func:`load_model`.

    ``where`` names it in messages; ``origin`` is its ``(kind, location)``, as
    :class:`~aquakin.core.provenance.Source` records them.
    """
    data, bases = _resolve_text(text, where, base_dir)
    if activity_model is not None:
        data = _with_activity_model(data, activity_model)
    data, pset = _with_parameter_set(data, where, (origin, *bases), parameter_set)
    # Hashed before validation, so the fingerprint is of the content as written
    # whatever validation does with the mapping.
    fingerprint = data_fingerprint(data)
    spec = _validated(data, where)
    net = compile_model(spec)
    if pset is not None:
        cautions = parameter_set_cautions(pset, data, shipped_model_data(pset.model))
        net._parameter_set = replace(pset, cautions=cautions)
    if activity_model is None:
        # Where the model came from, for writing it into a flowsheet spec. Set
        # after construction, so a modified copy (dataclasses.replace) does not
        # carry it and is not mistaken for the loaded model. A model loaded with
        # an activity model has none, since a spec could not name that option;
        # a parameter set the model carries itself (``parameter_set``), and what
        # names the model by its source must name the set too.
        net._aquakin_source = Source(origin[0], origin[1], fingerprint, bases)
    return net


def _with_parameter_set(
    data: dict, where: str, lineage: tuple, parameter_set: str | None
) -> tuple[dict, ParameterSet | None]:
    """A resolved model's mapping with a published parameter set's values in it,
    and the set; the mapping as it is, and ``None``, without one.

    ``lineage`` is the model's own ``(kind, location)``, then its bases'."""
    if parameter_set is None:
        return data, None
    model = _validated(data, where).model.name
    shipped = [location for kind, location in lineage if kind == "shipped"]
    pset = find_parameter_set(parameter_set, model, shipped)
    pset = in_units_of(pset, data, shipped_model_data(pset.model))
    return apply_parameter_set(data, pset), pset


def _warn_parameter_set(net: CompiledModel) -> CompiledModel:
    """``net``, having warned (as from the loader's caller) of what does not fit
    exactly about the parameter set it was loaded with."""
    pset = net.parameter_set
    for caution in pset.cautions if pset is not None else ():
        warnings.warn(caution, ParameterSetWarning, stacklevel=3)
    return net


def _validated(data: dict, source: str) -> ModelSpec:
    try:
        return ModelSpec.model_validate(data)
    except ValidationError as exc:
        # Only schema-validation failures mean "bad model spec". Other
        # exceptions (e.g. RecursionError) are genuine bugs and must propagate
        # rather than be relabelled as invalid user input.
        raise ValueError(f"Invalid model specification in {source}: {exc}") from exc


def _with_activity_model(data: dict, activity_model: str) -> dict:
    """A resolved model's mapping with its speciation ``activity_model`` replaced.

    Lets a caller enable an ionic-strength activity correction on a shipped
    model whose YAML ships ``activity_model: none`` (e.g. ``adm1``), without
    editing the YAML. The mapping is changed before it is validated, so the
    checks that compare the two blocks' activity models see the one in use.
    Raises if the model has no ``speciation:`` block (there is no pH solver to
    correct) or the value is invalid.
    """
    check_activity_model(activity_model)
    speciation = data.get("speciation")
    if not isinstance(speciation, dict):
        raise ValueError(
            "activity_model override requires the model to declare a "
            "speciation: block (a state-derived pH); this model has none."
        )
    return {**data, "speciation": {**speciation, "activity_model": activity_model}}


# Built-in models are deterministic for a given name and are treated as
# immutable (nothing mutates a CompiledModel in place; temperature
# re-referencing etc. go through ``dataclasses.replace``, which copies). Caching
# the compiled object by name therefore (a) skips re-parsing + re-compiling the
# YAML on every call, and (b) -- the bigger win -- returns the *same* object each
# time, so a stable ``id(model)`` lets the cross-instance compiled-solver cache
# (see ``integrate/_cache.py``) share compiled solves across every reactor and
# test that loads the same model. Call ``clear_model_cache()`` to reset.
# A model loaded with a published parameter set is cached beside the plain one,
# keyed by both names.
_MODEL_CACHE: dict[tuple[str, str | None], CompiledModel] = {}


def clear_model_cache() -> None:
    """Clear the built-in-model cache (see :func:`load_model`)."""
    _MODEL_CACHE.clear()


def shipped_model_names() -> list[str]:
    """The names of the models aquakin ships, sorted.

    Returns
    -------
    list of str
    """
    return sorted(
        p.name.removesuffix(".yaml")
        for p in files("aquakin.models").iterdir()
        if p.name.endswith(".yaml")
    )


def shipped_model_text(name: str) -> str:
    """A shipped model's file as written, its ``extends`` chain not merged in.

    Parameters
    ----------
    name : str
        A name from :func:`shipped_model_names`.

    Returns
    -------
    str
        The model YAML.

    Raises
    ------
    FileNotFoundError
        If aquakin ships no model of that name.
    """
    return (files("aquakin.models") / f"{name}.yaml").read_text(encoding="utf-8")


def shipped_model_data(name: str, parameter_set: str | None = None) -> dict:
    """A shipped model's file as a mapping, its ``extends`` chain merged in, without compiling it.

    Parameters
    ----------
    name : str
        A name from :func:`shipped_model_names`.
    parameter_set : str, optional
        A published parameter set whose values to put in it, as
        :func:`load_model` does.

    Returns
    -------
    dict
    """
    where = f"built-in model '{name}'"
    data, bases = _resolve_text(shipped_model_text(name), where, None)
    return _with_parameter_set(data, where, (("shipped", name), *bases), parameter_set)[0]


def model_file_data(
    path: str | Path, parameter_set: str | None = None, *, where: str | None = None
) -> dict:
    """A model file as a mapping, its ``extends`` chain merged in, without compiling it.

    Parameters
    ----------
    path : str or pathlib.Path
        The model file.
    parameter_set : str, optional
        A published parameter set whose values to put in it, as
        :func:`load_model_from_file` does.
    where : str, optional
        A name for messages (default: the path).

    Returns
    -------
    dict

    Raises
    ------
    FileNotFoundError
        If there is no such file.
    ValueError
        If it is not a readable model, or the set does not fit it.
    """
    p = Path(path)
    return model_text_data(
        read_yaml_text(p), str(p) if where is None else where, p.parent, parameter_set
    )


def model_text_data(text: str, where: str, base_dir, parameter_set: str | None = None) -> dict:
    """:func:`model_file_data` of a file's ``text``, whether or not it is written yet.

    ``where`` is a name for messages, and ``base_dir`` the directory a relative
    ``extends:`` path is read from.
    """
    data, bases = _resolve_text(text, where, base_dir)
    return _with_parameter_set(data, where, bases, parameter_set)[0]


def text_unconverted_units(
    text: str, where: str, base_dir, parameter_set: str
) -> list[tuple[str, str, str]]:
    """The constants of ``parameter_set`` whose values cannot be converted to the
    unit a model file's ``text`` declares, as
    :func:`~aquakin.schema.parameter_sets.unconverted_units` lists them.

    ``where`` and ``base_dir`` are as :func:`model_text_data` takes them.
    """
    data, bases = _resolve_text(text, where, base_dir)
    data, pset = _with_parameter_set(data, where, bases, parameter_set)
    assert pset is not None, "a set was named"
    return unconverted_units(pset, data, shipped_model_data(pset.model))


def _shipped_file(name: str):
    """The resource of a shipped model's file, refused by the names there are."""
    resource = files("aquakin.models") / f"{name}.yaml"
    if not resource.is_file():
        available = shipped_model_names()
        raise FileNotFoundError(f"Built-in model '{name}' not found. Available: {available}")
    return resource


def load_model(
    name: str, *, activity_model: str | None = None, parameter_set: str | None = None
) -> CompiledModel:
    """
    Load a built-in model shipped with ``aquakin``.

    The compiled model is cached by name (and parameter set) and reused on
    subsequent calls (a ``CompiledModel`` is immutable in use). Use
    :func:`clear_model_cache` to reset the cache.

    Parameters
    ----------
    name : str
        Model name (e.g. ``"ozone_bromate"``).
    activity_model : str, optional
        Override the speciation ``activity_model`` (ionic-strength activity
        correction in the pH solver) -- e.g. ``"davies"`` to run ``adm1`` with
        activity coefficients instead of the shipped ``"none"`` (which uses molar
        concentrations directly, the ADM1/BSM2 convention). Requires the model
        to declare a ``speciation:`` block. When given, the cache is bypassed (so
        the default and the overridden model coexist); ``None`` (default)
        returns the cached default unchanged.
    parameter_set : str, optional
        A published parameter set to use in place of the model's defaults, by a
        name :func:`parameter_sets` lists (``"koch_2000"`` for ``asm3``). Its
        constants become the model's defaults, at the temperature the paper
        gives them for and with the paper's temperature factors where it has
        them; the rest stay the model's own. A value set on top of them
        (``model.parameter_values({...})``) is read at that same temperature.

    Returns
    -------
    CompiledModel

    Raises
    ------
    FileNotFoundError
        If aquakin ships no model of that name.
    ValueError
        If the model has no parameter set of that name.

    Warns
    -----
    ParameterSetWarning
        If constants of the set were fitted with another rate law, or are used
        in a rate this model changes from the one the set was published for.

    Examples
    --------
    >>> import aquakin
    >>> model = aquakin.load_model("asm3", parameter_set="koch_2000")
    >>> float(model.default_parameters()[model.param_index["KS"]])
    10.0
    """
    key = (name, parameter_set)
    net = _MODEL_CACHE.get(key) if activity_model is None else None
    if net is None:
        net = _build(
            _shipped_file(name).read_text(encoding="utf-8"),
            f"built-in model '{name}'",
            ("shipped", name),
            activity_model=activity_model,
            parameter_set=parameter_set,
        )
        if activity_model is None:
            _MODEL_CACHE[key] = net
    return _warn_parameter_set(net)


def load_model_from_file(
    path: str | Path, *, activity_model: str | None = None, parameter_set: str | None = None
) -> CompiledModel:
    """
    Load a model from a YAML file on disk.

    Parameters
    ----------
    path : str or Path
        Path to a YAML model file.
    activity_model : str, optional
        Override the speciation ``activity_model`` (see :func:`load_model`).
    parameter_set : str, optional
        A published parameter set of a shipped model the file ``extends:`` (see
        :func:`load_model`). Its values replace the file's own.

    Returns
    -------
    CompiledModel
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Model file not found: {p}")
    net = _build(
        read_yaml_text(p),
        str(p),
        ("file", str(p.resolve())),
        base_dir=p.parent,
        activity_model=activity_model,
        parameter_set=parameter_set,
    )
    return _warn_parameter_set(net)


def parameter_sets(model: str) -> list[ParameterSet]:
    """The published parameter sets a shipped model can be loaded with.

    A published parameter set is a starting point for calibration. It records
    what its authors used for their plant or culture. It does not mean the model
    has been validated for that wastewater, or for yours.

    Parameters
    ----------
    model : str
        A shipped model's name.

    Returns
    -------
    list of ParameterSet
        Its own sets by name, then those of the model it extends. ``print`` one
        to see its source, its values and the temperature each holds at.

    Raises
    ------
    FileNotFoundError
        If aquakin ships no model of that name.

    Examples
    --------
    >>> import aquakin
    >>> [s.name for s in aquakin.parameter_sets("asm3")]
    ['koch_2000', 'wichern_2001_koblenz']
    """
    text = _shipped_file(model).read_text(encoding="utf-8")
    _, bases = _resolve_text(text, f"built-in model '{model}'", None)
    return _sets_along((("shipped", model), *bases))


def file_parameter_sets(path: str | Path) -> list[ParameterSet]:
    """The published parameter sets a model file can be loaded with: those of
    the shipped models it extends, the nearest first (none for a file that
    extends no shipped model)."""
    p = Path(path)
    _, bases = _resolve_text(read_yaml_text(p), str(p), p.parent)
    return _sets_along(bases)


def _sets_along(lineage: tuple) -> list[ParameterSet]:
    return [s for kind, model in lineage if kind == "shipped" for s in parameter_sets_of(model)]
