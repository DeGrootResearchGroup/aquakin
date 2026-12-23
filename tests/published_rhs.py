"""Compare a compiled model with its published equations transcribed into
plain NumPy (``tests/published/``): every process rate, every stoichiometric
coefficient and every species' dC/dt, at chosen states and temperatures
(#1739's "independent right-hand side").

A reference module gives ``SPECIES``, ``PROCESSES``, ``stoichiometry()`` (shape
``(n_processes, n_species)``) and ``rates(c, T_celsius)``, in the paper's own
names and units. A :class:`Correspondence` maps them onto the model's and
scales a species whose unit the model writes differently. A deliberate
difference between the model and the paper is a field of the correspondence
with its reason, never a looser tolerance.
"""

from dataclasses import dataclass, field

import jax.numpy as jnp
import numpy as np

#: The agreement expected of two evaluations of the same formula: round-off.
RTOL = 1e-12


@dataclass(frozen=True)
class Correspondence:
    """How a reference's names and units map onto a model's.

    Attributes
    ----------
    species : dict
        ``{reference name: model name}`` for every reference species.
    processes : dict
        ``{reference name: model reaction name}`` for every reference process.
    scale : dict
        ``{reference name: factor}``: one reference unit of the species is
        ``factor`` model units (alkalinity in mol/m3 against kmol/m3: 1e-3).
    differences : dict
        ``{what: why}``, each deliberate difference between the model and the
        paper that the comparison allows for, so the test names it.
    options : dict
        Keyword arguments of the reference's ``rates`` that reproduce a listed
        difference exactly (a rounded temperature factor), so the comparison
        stays at round-off.
    """

    species: dict
    processes: dict
    scale: dict = field(default_factory=dict)
    differences: dict = field(default_factory=dict)
    options: dict = field(default_factory=dict)


def model_state(model, reference, corr: Correspondence, c: dict) -> jnp.ndarray:
    """The model's concentration vector for reference concentrations ``c``
    (species the reference does not name are zero)."""
    values = dict.fromkeys(model.species, 0.0)
    for name in reference.SPECIES:
        if name in c:
            values[corr.species[name]] = c[name] * corr.scale.get(name, 1.0)
    return model.concentrations(values)


def model_terms(model, C, T_celsius: float, params=None):
    """The model's process rates (by reaction name), stoichiometric matrix and
    dC/dt at ``C`` and ``T_celsius``."""
    params = model.default_parameters() if params is None else params
    cond = {"T": jnp.asarray([T_celsius + 273.15])}
    rates = np.asarray(model.rates(C, params, cond, 0))
    stoich = np.asarray(model.compute_stoich(params))
    dcdt = np.asarray(model.dCdt(C, params, cond, 0))
    return dict(zip(model.reaction_names, rates, strict=True)), stoich, dcdt


def compare(model, reference, corr: Correspondence, c: dict, T_celsius: float) -> None:
    """Assert the model computes the reference's rates, stoichiometry and
    dC/dt at reference concentrations ``c`` and ``T_celsius``, to :data:`RTOL`.

    Raises
    ------
    AssertionError
        Naming the first process or species that differs.
    """
    rates, stoich, dcdt = model_terms(model, model_state(model, reference, corr, c), T_celsius)
    ref_rates = reference.rates(c, T_celsius, **corr.options)
    ref_stoich = reference.stoichiometry()
    scale = np.array([corr.scale.get(s, 1.0) for s in reference.SPECIES])
    cols = [model.species.index(corr.species[s]) for s in reference.SPECIES]
    rows = [model.reaction_names.index(corr.processes[p]) for p in reference.PROCESSES]
    assert sorted(rows) == list(range(len(model.reaction_names))), "unmapped processes"
    for j, process in enumerate(reference.PROCESSES):
        got = rates[corr.processes[process]]
        np.testing.assert_allclose(got, ref_rates[j], rtol=RTOL, err_msg=f"rate of {process}")
        np.testing.assert_allclose(
            stoich[rows[j], cols],
            ref_stoich[j] * scale,
            rtol=RTOL,
            atol=RTOL * np.abs(ref_stoich[j] * scale).max(),
            err_msg=f"stoichiometry of {process}",
        )
    expected = (ref_stoich.T @ ref_rates) * scale
    np.testing.assert_allclose(
        dcdt[cols], expected, rtol=RTOL, atol=RTOL * np.abs(expected).max(), err_msg="dC/dt"
    )
