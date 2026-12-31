"""A reactor's parameter vector when the reactor adds parameters of its own.

The fitting and sensitivity tools (:func:`aquakin.calibrate`,
:func:`aquakin.fisher_information`, :func:`aquakin.profile_likelihood`,
:func:`aquakin.sensitivity`) read a reactor's parameters by name from its model
and pass a parameter vector to ``reactor.solve(params=...)``. A reactor whose
transport has a parameter worth fitting (the dispersion number of a
:class:`~aquakin.DispersedFlowReactor`) declares it with a
:class:`ReactorParameters` view: the model's parameters, then the reactor's own,
in one vector its ``solve`` accepts. :func:`parameter_model` is the one place
those tools look the view up, so a reactor with no parameters of its own is
read exactly as before.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import jax.numpy as jnp

from aquakin.core.model import CompiledModel

__all__ = ["ReactorParameter", "ReactorParameters", "parameter_model", "parameter_vector"]


@dataclass(frozen=True)
class ReactorParameter:
    """One parameter a reactor adds to its model's.

    Parameters
    ----------
    name : str
        The parameter's name, as ``free_params`` and ``sens_params`` take it.
    default : float
        Its value on the reactor as built.
    transform : str
        The transform :func:`aquakin.calibrate` fits it under (``"positive_log"``
        for a quantity that must stay positive).
    bounds : tuple of float
        The range it may take.
    units : str
        Its units, for reports (``""`` for a dimensionless number).
    """

    name: str
    default: Any
    transform: str = "positive_log"
    bounds: tuple[float, float] = (0.0, float("inf"))
    units: str = ""


@dataclass(frozen=True, eq=False)
class ReactorParameters:
    """A model's parameter vector with a reactor's own parameters after it.

    It offers what the fitting tools read from a model by name
    (``parameters``, ``param_index``, ``n_params``, ``default_parameters()``,
    the declared transforms, priors, bounds and units) for the longer vector,
    and hands everything else (species, units, time unit) to the model.

    Parameters
    ----------
    model : CompiledModel
        The reaction model, whose parameters come first.
    extra : tuple of ReactorParameter
        The reactor's own parameters, in vector order after the model's.

    Raises
    ------
    ValueError
        If an extra parameter takes the name of one of the model's.
    """

    model: CompiledModel
    extra: tuple[ReactorParameter, ...]
    parameters: list[str] = field(init=False)
    param_index: dict[str, int] = field(init=False)

    def __post_init__(self):
        clash = [p.name for p in self.extra if p.name in self.model.param_index]
        if clash:
            raise ValueError(
                f"the model already has a parameter named {clash[0]!r}, which the "
                "reactor adds for its own; rename the model's parameter."
            )
        names = [*self.model.parameters, *(p.name for p in self.extra)]
        object.__setattr__(self, "parameters", names)
        object.__setattr__(self, "param_index", {name: i for i, name in enumerate(names)})

    def __getattr__(self, name):
        # Only reached for what the view does not define: the model's units,
        # time unit and the rest. Not ``model`` itself, which a view being copied
        # does not have yet: asking the model for it would never end.
        if name == "model":
            raise AttributeError(f"this {type(self).__name__} has no model set")
        return getattr(self.model, name)

    @property
    def species(self) -> list[str]:
        """The model's species, which name the state vector."""
        return self.model.species

    @property
    def species_index(self) -> dict[str, int]:
        """The model's species by name."""
        return self.model.species_index

    @property
    def n_params(self) -> int:
        """Length of the parameter vector: the model's, then the reactor's."""
        return len(self.parameters)

    @property
    def models(self) -> list[CompiledModel]:
        """The one model, so a saved fit records its fingerprint."""
        return [self.model]

    def default_parameters(self) -> jnp.ndarray:
        """The model's default parameters, then the reactor's own as built."""
        own = jnp.stack([jnp.asarray(p.default, dtype=float) for p in self.extra])
        return jnp.concatenate([self.model.default_parameters(), own])

    @property
    def parameter_transforms(self) -> dict[str, str]:
        return {**self.model.parameter_transforms, **{p.name: p.transform for p in self.extra}}

    @property
    def parameter_bounds(self) -> dict[str, tuple[float, float]]:
        return {**self.model.parameter_bounds, **{p.name: p.bounds for p in self.extra}}

    @property
    def parameter_units(self) -> dict[str, str]:
        return {**self.model.parameter_units, **{p.name: p.units for p in self.extra}}

    @property
    def parameter_priors(self) -> dict[str, tuple[float, float]]:
        return dict(self.model.parameter_priors)


@runtime_checkable
class _HasOwnParameters(Protocol):
    """A reactor that adds parameters to its model's (see :func:`parameter_model`)."""

    @property
    def parameter_model(self) -> ReactorParameters | CompiledModel: ...


def parameter_model(reactor) -> ReactorParameters | CompiledModel:
    """What names a reactor's parameter vector: its model, or its own view.

    Parameters
    ----------
    reactor : object
        Any reactor with a ``model``.

    Returns
    -------
    CompiledModel or ReactorParameters
        ``reactor.parameter_model`` when the reactor declares one, else
        ``reactor.model``.
    """
    if isinstance(reactor, _HasOwnParameters):
        return reactor.parameter_model
    return reactor.model


def parameter_vector(model, params) -> jnp.ndarray:
    """The full parameter vector as floats: ``params``, or the model's defaults.

    Floats whatever ``params`` holds, because a fitted value written into an
    integer vector would be truncated.

    Parameters
    ----------
    model : CompiledModel or ReactorParameters
        What names the vector (see :func:`parameter_model`).
    params : array-like, shape (n_params,), optional
        The caller's vector.

    Returns
    -------
    jnp.ndarray, shape (n_params,)
    """
    return model.default_parameters() if params is None else jnp.asarray(params, dtype=float)
