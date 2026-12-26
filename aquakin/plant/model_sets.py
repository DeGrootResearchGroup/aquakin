"""A model's published parameter sets, and its Petersen matrix, as plain data for
a front end (:func:`aquakin.parameter_sets` is the Python side)."""

from __future__ import annotations

from aquakin.core.introspect import published_values
from aquakin.core.parameter_set import STARTING_POINT, at_temperature
from aquakin.schema.loader import (
    file_parameter_sets,
    load_model,
    load_model_from_file,
    parameter_sets,
)


def available_sets(model: str, path=None) -> list[dict]:
    """The published sets a shipped model (or the model file ``path``) can be
    loaded with, each ``{"name", "temperature", "wastewater"}`` as text."""
    sets = parameter_sets(model) if path is None else file_parameter_sets(path)
    return [
        {
            "name": s.name,
            "temperature": at_temperature(s.temperature),
            "wastewater": s.wastewater,
        }
        for s in sets
    ]


def load_with_set(model: str, path, parameter_set: str):
    """A shipped model, or the one in the file ``path``, with a published set."""
    if path is None:
        return load_model(model, parameter_set=parameter_set)
    return load_model_from_file(path, parameter_set=parameter_set)


def describe_parameter_set(model: str, path, parameter_set: str) -> dict:
    """What a front end shows of a model loaded with a published set.

    Parameters
    ----------
    model : str
        The model's name (a shipped model's, unless ``path`` is given).
    path : str or pathlib.Path or None
        The model's YAML file (a project model).
    parameter_set : str
        The set.

    Returns
    -------
    dict
        ``name``, ``model`` (the shipped model it was published for),
        ``source``, ``wastewater``, ``temperature``, ``covers`` and
        ``based_on`` of the set; ``notes`` on it; ``cautions``, what does not
        fit exactly on this model; ``starting_point``, what a published set is
        and is not; ``values``, ``{parameter: text}`` (the number, the
        temperature it holds at and where its temperature factor is from); and
        ``matrix``, the Petersen matrix at the set's values
        (:func:`petersen_document`).

    Raises
    ------
    ValueError
        If the model has no such set.
    """
    loaded = load_with_set(model, path, parameter_set)
    pset = loaded.parameter_set
    assert pset is not None, "it was loaded with one"
    return {
        "name": pset.name,
        "model": pset.model,
        "source": pset.source,
        "wastewater": pset.wastewater,
        "temperature": at_temperature(pset.temperature),
        "covers": pset.covers,
        "based_on": pset.based_on,
        "notes": list(pset.notes),
        "cautions": list(pset.cautions),
        "starting_point": STARTING_POINT,
        "values": published_values(loaded),
        "matrix": petersen_document(loaded),
    }


def petersen_document(compiled) -> dict:
    """The model's Petersen matrix as plain data for a front end.

    ``species`` (``name``, ``units``) are the columns; each of ``reactions``
    (``name``, ``rate`` as written) has one cell per species, ``text`` the
    coefficient as written (``""`` where the reaction does not name the
    species) and ``value`` its number at the default parameters, to four
    significant figures (``""`` likewise).
    """
    m = compiled.petersen_matrix()
    return {
        "species": [{"name": s, "units": u} for s, u in zip(m.species, m.units, strict=True)],
        "reactions": [
            {
                "name": name,
                "rate": rate,
                "cells": [
                    {"text": text, "value": f"{float(value):.4g}" if text else ""}
                    for text, value in zip(written, values, strict=True)
                ],
            }
            for name, rate, written, values in zip(
                m.reactions, m.rates, m.written, m.coefficients, strict=True
            )
        ],
    }
