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
from pathlib import Path

import jax.numpy as jnp
import numpy as np

import aquakin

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
    extra : tuple
        Model reactions (and species) the reference does not hold, checked by
        another test: a model that extends a published one adds them. Every
        other model reaction must be mapped.
    stoich_options : dict
        Keyword arguments of the reference's ``stoichiometry`` that reproduce
        a listed difference exactly (rounded yields, exact nitrogen).
    background : dict
        ``{model species: concentration}`` for species the reference does not
        hold (the nutrients a model adds to a published carbon matrix), so
        the model's positivity limiter does not throttle a process by one at
        zero. Each is given, never compared.
    temperature : str
        The unit of the model's ``T`` condition: ``"K"`` (the default) or
        ``"degC"``, as the model declares it.
    parameters : dict
        ``{reference constant: model parameter}``: the constants
        :func:`compare` moves apart with ``scaled=True``, so that two constants
        the paper gives the same value cannot stand in for each other.
    """

    species: dict
    processes: dict
    scale: dict = field(default_factory=dict)
    differences: dict = field(default_factory=dict)
    options: dict = field(default_factory=dict)
    parameters: dict = field(default_factory=dict)
    extra: tuple = ()
    stoich_options: dict = field(default_factory=dict)
    background: dict = field(default_factory=dict)
    temperature: str = "K"


def monod(s, k):
    """The saturation switch S / (K + S) of the published rate tables."""
    return s / (k + s)


def inhibition(s, k):
    """The inhibition switch K / (K + S) of the published rate tables."""
    return k / (k + s)


def balanced_matrix(species, processes, given: dict, unknowns: dict, balances: dict,
                    observable=None) -> np.ndarray:
    """A published process matrix whose open coefficients the paper leaves to
    its conservation rows (the x_j, y_j, z_j of a Gujer table), solved here.

    Parameters
    ----------
    species, processes : sequence of str
        The matrix's columns and rows, in the paper's order.
    given : dict
        ``{process: {species: value}}``: each row's printed coefficients.
    unknowns : dict
        ``{process: (unknown, ...)}``: each row's open coefficients, each an
        entry of ``balances``'s ``"carries"``: a species name, or a name of
        ``pairs`` (a coefficient ``x`` that is ``-x`` on one species and
        ``+x`` on another, as N2 and nitrate).
    balances : dict
        ``{"rows": {balance: {species: content}}, "solves": {unknown: balance},
        "pairs": {name: (minus species, plus species)}}``: the conserved
        quantities, which balance each kind of unknown closes, and the pairs.
    observable : dict, optional
        ``{"species": name, "content": {species: weight}}``: an observable
        column (suspended solids) set to the content of the rest of its row.

    Returns
    -------
    numpy.ndarray
        Shape ``(len(processes), len(species))``.
    """
    index = {s: n for n, s in enumerate(species)}
    rows = {
        name: np.array([content.get(s, 0.0) for s in species])
        for name, content in balances["rows"].items()
    }
    pairs = balances.get("pairs", {})
    out = np.zeros((len(processes), len(species)))
    for j, process in enumerate(processes):
        row = np.zeros(len(species))
        for s, value in given[process].items():
            row[index[s]] = value
        open_ = unknowns.get(process, ())
        if open_:
            basis = np.zeros((len(species), len(open_)))
            for k, u in enumerate(open_):
                if u in pairs:
                    minus, plus = pairs[u]
                    basis[index[minus], k], basis[index[plus], k] = -1.0, 1.0
                else:
                    basis[index[u], k] = 1.0
            comp = np.stack([rows[balances["solves"][u]] for u in open_])
            row = row + basis @ np.linalg.solve(comp @ basis, -comp @ row)
        if observable is not None:
            weights = np.array([observable["content"].get(s, 0.0) for s in species])
            row[index[observable["species"]]] = weights @ row
        out[j] = row
    return out


def model_state(model, reference, corr: Correspondence, c: dict) -> jnp.ndarray:
    """The model's concentration vector for reference concentrations ``c``
    (species the reference does not name are at ``corr.background``, else
    zero)."""
    values = dict.fromkeys(model.species, 0.0)
    values.update(corr.background)
    for name in reference.SPECIES:
        if name in c:
            values[corr.species[name]] = c[name] * corr.scale.get(name, 1.0)
    return model.concentrations(values)


def distinct_scale(corr: Correspondence) -> dict:
    """A factor for each of ``corr.parameters``, all different (1.01 to about
    1.5), so that every scaled constant takes a value no other one has."""
    return {name: 1.0 + 0.01 * (k + 1) for k, name in enumerate(sorted(corr.parameters))}


def model_terms(model, C, T_celsius: float, params=None, conditions=None, temperature="K"):
    """The model's process rates (by reaction name), stoichiometric matrix and
    dC/dt at ``C``, ``T_celsius`` and any other ``conditions`` (``{"pH": 7.2}``),
    its ``T`` condition in ``temperature`` units (``"K"`` or ``"degC"``)."""
    params = model.default_parameters() if params is None else params
    T = {"K": T_celsius + 273.15, "degC": T_celsius}[temperature]
    cond = {"T": T, **(conditions or {})}
    cond = {name: jnp.asarray([value]) for name, value in cond.items()}
    rates = np.asarray(model.rates(C, params, cond, 0))
    stoich = np.asarray(model.compute_stoich(params))
    dcdt = np.asarray(model.dCdt(C, params, cond, 0))
    return dict(zip(model.reaction_names, rates, strict=True)), stoich, dcdt


def compare(
    model, reference, corr: Correspondence, c: dict, T_celsius: float, scaled: bool = False,
    conditions: dict | None = None,
) -> None:
    """Assert the model computes the reference's rates, stoichiometry and
    dC/dt at reference concentrations ``c`` and ``T_celsius``, to :data:`RTOL`.

    With ``scaled``, both sides first multiply each of ``corr.parameters`` by
    its :func:`distinct_scale` factor (a rate constant's value at every
    temperature), so a constant used in place of another of equal default
    value is caught. ``conditions`` are the conditions other than temperature
    that the model declares (``{"pH": 7.2}``), passed to the reference's
    ``rates`` under the same names.

    Raises
    ------
    AssertionError
        Naming the first process or species that differs.
    """
    scale = distinct_scale(corr) if scaled else {}
    params = np.asarray(model.default_parameters()).copy()
    for name, factor in scale.items():
        params[model.param_index[corr.parameters[name]]] *= factor
    C = model_state(model, reference, corr, c)
    rates, stoich, dcdt = model_terms(
        model, C, T_celsius, jnp.asarray(params), conditions, corr.temperature
    )
    ref_rates = reference.rates(
        c, T_celsius, scale=scale, **corr.options, **(conditions or {})
    )
    ref_stoich = reference.stoichiometry(scale=scale, **corr.stoich_options)
    units = np.array([corr.scale.get(s, 1.0) for s in reference.SPECIES])
    cols = [model.species.index(corr.species[s]) for s in reference.SPECIES]
    rows = [model.reaction_names.index(corr.processes[p]) for p in reference.PROCESSES]
    unmapped = set(model.reaction_names) - set(corr.processes.values()) - set(corr.extra)
    assert not unmapped, f"model reactions the correspondence does not map: {sorted(unmapped)}"
    for j, process in enumerate(reference.PROCESSES):
        got = rates[corr.processes[process]]
        np.testing.assert_allclose(got, ref_rates[j], rtol=RTOL, err_msg=f"rate of {process}")
        np.testing.assert_allclose(
            stoich[rows[j], cols],
            ref_stoich[j] * units,
            rtol=RTOL,
            atol=RTOL * np.abs(ref_stoich[j] * units).max(),
            err_msg=f"stoichiometry of {process}",
        )
    # The extra reactions' share of dC/dt is the model's own, checked elsewhere.
    for name in corr.extra:
        if name in rates:
            dcdt = dcdt - stoich[model.reaction_names.index(name)] * rates[name]
    expected = (ref_stoich.T @ ref_rates) * units
    np.testing.assert_allclose(
        dcdt[cols], expected, rtol=RTOL, atol=RTOL * np.abs(expected).max(), err_msg="dC/dt"
    )


def idle_processes(
    reference, corr, states, temperatures=(10.0, 20.0), conditions=None
) -> list:
    """The reference's processes whose rate is zero in every one of
    ``states`` at every one of ``temperatures`` (at the defaults, each state
    at its own ``conditions`` where the model has any). A test
    asserts there are none: a process that never runs is compared only as
    0 = 0, so an error in it would pass."""
    running = np.zeros(len(reference.PROCESSES), dtype=bool)
    for c, others in zip(states, conditions or [None] * len(states), strict=True):
        for T in temperatures:
            r = reference.rates(c, T, scale=None, **corr.options, **(others or {}))
            running |= np.asarray(r) != 0.0
    return [p for p, on in zip(reference.PROCESSES, running, strict=True) if not on]


def planted_failures(
    name, old, new, tmp_path, reference, corr, states, temperatures, conditions=None
) -> int:
    """How many comparisons fail on shipped model ``name`` with ``old``
    replaced by ``new`` in its file (each of ``states`` at each of
    ``temperatures``, at the defaults and ``scaled``; ``conditions`` holds each
    state's, for a model with conditions other than temperature). A test asserts it is
    positive: proof that a passing comparison says something.

    Raises
    ------
    AssertionError
        If ``old`` does not occur exactly once in the model file.
    """
    text = (Path(aquakin.__file__).parent / "models" / f"{name}.yaml").read_text()
    assert text.count(old) == 1, f"{old!r} occurs {text.count(old)} times in {name}.yaml"
    path = tmp_path / f"{name}.yaml"
    path.write_text(text.replace(old, new))
    planted = aquakin.load_model_from_file(path)
    failures = 0
    for c, others in zip(states, conditions or [None] * len(states), strict=True):
        for T in temperatures:
            for scaled in (False, True):
                try:
                    compare(planted, reference, corr, c, T, scaled, others)
                except AssertionError:
                    failures += 1
    return failures
