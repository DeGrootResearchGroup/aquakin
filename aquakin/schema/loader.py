"""YAML -> validated ModelSpec -> CompiledModel."""

from __future__ import annotations

from collections.abc import Mapping
from importlib.resources import files
from pathlib import Path

import yaml
from pydantic import ValidationError

from aquakin.core.compiler import compile_model
from aquakin.core.model import CompiledModel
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
from aquakin.utils.yaml_text import load_yaml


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
        text = p.read_text(encoding="utf-8") if text is None else text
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
    return _data_fingerprint(resolve_model_data(text, source, base_dir))


def _data_fingerprint(data: dict) -> str:
    """:func:`model_fingerprint` of a mapping already resolved, so a loader that
    has resolved the YAML to build the model does not parse it a second time."""
    import hashlib
    import json

    canonical = json.dumps(data, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _yaml_to_spec(text: str, source: str, *, base_dir=None) -> ModelSpec:
    return _validated(resolve_model_data(text, source, base_dir), source)


def _resolved_spec(text: str, source: str, *, base_dir=None) -> tuple[ModelSpec, str, tuple]:
    """The validated model, its :func:`model_fingerprint` and its ``extends``
    chain, from one parse."""
    data, bases = _resolve_text(text, source, base_dir)
    # Hashed before validation, so the fingerprint is of the content as written
    # whatever validation does with the mapping.
    fingerprint = _data_fingerprint(data)
    return _validated(data, source), fingerprint, bases


def _validated(data: dict, source: str) -> ModelSpec:
    try:
        return ModelSpec.model_validate(data)
    except ValidationError as exc:
        # Only schema-validation failures mean "bad model spec". Other
        # exceptions (e.g. RecursionError) are genuine bugs and must propagate
        # rather than be relabelled as invalid user input.
        raise ValueError(f"Invalid model specification in {source}: {exc}") from exc


def _apply_activity_override(spec: ModelSpec, activity_model: str) -> ModelSpec:
    """Override the speciation ``activity_model`` on a loaded spec.

    Lets a caller enable an ionic-strength activity correction on a shipped
    model whose YAML ships ``activity_model: none`` (e.g. ``adm1``), without
    editing the YAML. Raises if the model has no ``speciation:`` block (there
    is no pH solver to correct) or the value is invalid.
    """
    # Validate the value here rather than relying on the speciation schema:
    # ``model_copy(update=...)`` below does NOT re-run Pydantic field validators
    # (Pydantic v2 assigns the updated fields directly), so an invalid
    # activity_model would otherwise slip through silently. This check is load-
    # bearing -- do not remove it as "already validated by the schema".
    check_activity_model(activity_model)
    if spec.speciation is None:
        raise ValueError(
            "activity_model override requires the model to declare a "
            "speciation: block (a state-derived pH); this model has none."
        )
    spec.speciation = spec.speciation.model_copy(update={"activity_model": activity_model})
    return spec


# Built-in models are deterministic for a given name and are treated as
# immutable (nothing mutates a CompiledModel in place; temperature
# re-referencing etc. go through ``dataclasses.replace``, which copies). Caching
# the compiled object by name therefore (a) skips re-parsing + re-compiling the
# YAML on every call, and (b) -- the bigger win -- returns the *same* object each
# time, so a stable ``id(model)`` lets the cross-instance compiled-solver cache
# (see ``integrate/_cache.py``) share compiled solves across every reactor and
# test that loads the same model. Call ``clear_model_cache()`` to reset.
_MODEL_CACHE: dict[str, CompiledModel] = {}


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


def shipped_model_data(name: str) -> dict:
    """A shipped model's file as a mapping, its ``extends`` chain merged in, without compiling it.

    Parameters
    ----------
    name : str
        A name from :func:`shipped_model_names`.

    Returns
    -------
    dict
    """
    return resolve_model_data(shipped_model_text(name), f"built-in model '{name}'")


def load_model(name: str, *, activity_model: str | None = None) -> CompiledModel:
    """
    Load a built-in model shipped with ``aquakin``.

    The compiled model is cached by name and reused on subsequent calls (a
    ``CompiledModel`` is immutable in use). Use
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

    Returns
    -------
    CompiledModel
    """
    if activity_model is None:
        cached = _MODEL_CACHE.get(name)
        if cached is not None:
            return cached
    resource = files("aquakin.models") / f"{name}.yaml"
    if not resource.is_file():
        available = shipped_model_names()
        raise FileNotFoundError(f"Built-in model '{name}' not found. Available: {available}")
    text = resource.read_text(encoding="utf-8")
    spec, fingerprint, bases = _resolved_spec(text, f"built-in model '{name}'")
    if activity_model is not None:
        spec = _apply_activity_override(spec, activity_model)
        return compile_model(spec)
    net = compile_model(spec)
    # Where the model came from, for writing it into a flowsheet spec. Set after
    # construction, so a modified copy (dataclasses.replace) does not carry it
    # and is not mistaken for the shipped model.
    net._aquakin_source = Source("shipped", name, fingerprint, bases)
    _MODEL_CACHE[name] = net
    return net


def load_model_from_file(path: str | Path, *, activity_model: str | None = None) -> CompiledModel:
    """
    Load a model from a YAML file on disk.

    Parameters
    ----------
    path : str or Path
        Path to a YAML model file.
    activity_model : str, optional
        Override the speciation ``activity_model`` (see :func:`load_model`).

    Returns
    -------
    CompiledModel
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Model file not found: {p}")
    text = p.read_text(encoding="utf-8")
    spec, fingerprint, bases = _resolved_spec(text, str(p), base_dir=p.parent)
    if activity_model is not None:
        spec = _apply_activity_override(spec, activity_model)
        return compile_model(spec)
    net = compile_model(spec)
    # See load_model; the fingerprint is the content this model was built from.
    net._aquakin_source = Source("file", str(p.resolve()), fingerprint, bases)
    return net
