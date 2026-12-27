"""The models of a project that extend an edited one, for a save of its edits.

A project model may ``extends:`` another, directly or through a third, so an
edit of the one is an edit of the other: a reaction of the derived model may
name a species, a parameter or an expression the edit removes, and the units and
studies that use the derived model may name a species it no longer has. Before
the edit is written, :func:`derived_models` loads each derived model with the
edited text in place of the file, and :func:`derived_references` reports what
would break, as :mod:`aquakin.plant.species_references` reports the edited
model's own.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from aquakin.core.model import CompiledModel
from aquakin.core.phases import phase_from_name
from aquakin.plant.catalog import load_model_file
from aquakin.plant.model_errors import _compiled_text, _error, _solid_factors
from aquakin.plant.spec import SpecError, _located, _model_chain, _within
from aquakin.plant.species_references import _ref, species_references
from aquakin.schema.loader import resolve_model_data
from aquakin.utils.yaml_text import read_yaml_text


@dataclass(frozen=True)
class DerivedModel:
    """A project's model that extends an edited one.

    Attributes
    ----------
    file : pathlib.Path
        Its file (resolved).
    removed, added : tuple of str
        The species it loses and gains by the edit.
    added_solids : dict of str to float or None
        Those it gains that are particulate, each with the TSS factor a settler
        counts it with (``None`` when the model does not determine it).
    errors : tuple of dict
        Why it would no longer load (``{"field", "error", "position"}``); empty
        when it would, or when it did not load before the edit either.
    """

    file: Path
    removed: tuple[str, ...]
    added: tuple[str, ...]
    added_solids: dict[str, float | None]
    errors: tuple[dict, ...]


def derived_models(
    spec: dict, edited: Path, text: str, folder: Path, base_dir: Path, model_files: Iterable = ()
) -> list[DerivedModel]:
    """The project's models that extend ``edited``, as they would be once it holds ``text``.

    Parameters
    ----------
    spec : dict
        The flowsheet.
    edited : pathlib.Path
        The edited model's file.
    text : str
        The YAML it is to hold.
    folder : pathlib.Path
        The project's folder: the model files in its ``models/`` are looked at.
    base_dir : pathlib.Path
        Where the flowsheet's relative paths point from: so are those it names.
    model_files : iterable of pathlib.Path
        More files to look at.

    Returns
    -------
    list of DerivedModel
        In the order of their files. A file that is not there, or whose
        ``extends:`` chain does not read, extends nothing.
    """
    edited = edited.resolve()
    files = {p.resolve() for p in (folder / "models").rglob("*.yaml")}
    files |= {p.resolve() for p in _model_files(spec, base_dir).values()}
    files |= {Path(p).resolve() for p in model_files}
    return [_derived(f, {edited: text}) for f in sorted(files) if edited in _bases(f)]


def _model_files(spec: dict, base_dir: Path) -> dict[str, Path]:
    """The file of each project model the flowsheet names."""
    return {
        name: _located(ref["source"], base_dir, f"models.{name}")
        for name, ref in (spec.get("models") or {}).items()
        if (ref or {}).get("source", "shipped") != "shipped"
    }


def _bases(file: Path) -> list[Path]:
    """The files ``file`` extends, nearest first."""
    try:
        return _model_chain(file, file.name)[1:]
    except SpecError:
        return []


def _derived(file: Path, texts: Mapping[Path, str]) -> DerivedModel:
    """``file`` as it would be with each file of ``texts`` holding its text."""
    was, errors_before, _ = _loaded(file, {})
    now, errors, model = _loaded(file, texts)
    if was is None or now is None:  # what it would lose is not known: only the error counts
        was, now = {}, {}
    added = tuple(s for s in now if s not in was)
    return DerivedModel(
        file,
        tuple(s for s in was if s not in now),
        added,
        _solid_factors(model, [s for s in added if now[s] == "particulate"]),
        () if errors_before else tuple(errors),
    )


def _loaded(
    file: Path, texts: Mapping[Path, str]
) -> tuple[dict[str, str] | None, list[dict], CompiledModel | None]:
    """``(species, problems, model)`` of a model file, each species with its phase
    (``None`` when its ``extends:`` chain does not merge), and the model when it loads."""
    text = read_yaml_text(file)
    try:
        data = resolve_model_data(text, str(file), file.parent, texts=texts)
    except (ValueError, FileNotFoundError) as exc:  # e.g. it removes what its base lost
        return None, [_error("model", str(exc))], None
    species = {
        s["name"]: s.get("phase") or phase_from_name(s["name"])
        for s in data.get("species") or []
        if isinstance(s, dict) and "name" in s
    }
    model, errors = _compiled_text(text, str(file), file.parent, texts)
    return species, errors, model


def derived_references(
    spec: dict, derived: Iterable[DerivedModel], folder: Path, base_dir: Path
) -> list[dict]:
    """What the edit does to each derived model and where ``spec`` uses it.

    Parameters
    ----------
    spec : dict
        The flowsheet.
    derived : iterable of DerivedModel
        As :func:`derived_models` gives them.
    folder, base_dir : pathlib.Path
        As :func:`derived_models` takes them.

    Returns
    -------
    list of dict
        As :func:`~aquakin.plant.species_references.species_references` gives
        them. A model that would no longer load blocks the save, with an empty
        ``species``; of one that would, each place the flowsheet names a species
        it loses or gains is given.
    """
    named = {name: path.resolve() for name, path in _model_files(spec, base_dir).items()}
    found = []
    for model in derived:
        if model.errors:
            shown = (_within(model.file, folder) or model.file).as_posix()
            why = "; ".join(e["error"] for e in model.errors)
            message = f"{shown} extends the edited model and would no longer load: {why}"
            found.append(_ref(["models", model.file.stem], "", "block", message))
            continue
        for name in (n for n, path in named.items() if path == model.file):
            found += species_references(
                spec,
                name,
                removed=model.removed,
                added=model.added,
                added_solids=model.added_solids,
                compiled=load_model_file(model.file) if model.removed else None,
                base_dir=base_dir,
            )
    return found
