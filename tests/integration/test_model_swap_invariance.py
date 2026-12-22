"""A model swapped into a catalogue unit in place solves and differentiates as a
plant built with it (#1611, step 1).

Each unit kind is built from its case (:mod:`tests.one_unit_plants`) and given a
coloured-Jacobian gradient, which builds the coloured builders for its model.
Its ``model`` is then set, in place, to a shipped model with the same species
and other reactions (ASM1 with ammonia limitation of heterotrophic growth for
ASM1: the same state, another Jacobian sparsity). The next coloured solve and
``jax.grad`` of the edited plant must be those of a plant built from the case
with that model, bit for bit: both compile the same program. Builders kept
from before the edit gave a gradient 7.8 % off on a CSTR, 1.1 % on an MBR and
0.2 % on an IFAS tank (#1645, fixed by #1683).

A kind takes part when its unit holds the model whose reactions it integrates:
- a unit group's members hold the model, not the group;
- a probe (a controller, a sensor) reads its buffer tank's stream, so its
  ``model`` names no reactions of its own;
- a stateless unit adds no rows to the Jacobian;
- an SBR's located cycle events refuse the coloured Jacobian;
- a model with no shipped sibling of the same species has nothing to swap to.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from aquakin.plant.units import CycleEventSource, UnitGroup
from aquakin.schema.loader import shipped_model_data, shipped_model_names
from tests.one_unit_plants import (
    CASES,
    build_case,
    catalogue_kinds,
    has_no_state,
    is_probe,
    one_unit_plant,
    stream_model_of,
)

COLOURED = aquakin.IntegratorConfig(colored_jacobian=True)
WINDOW = (0.0, 0.5)
SAVED = jnp.asarray([WINDOW[1]])


def _species(name: str) -> tuple:
    """The species of a shipped model, its ``extends`` resolved, uncompiled."""
    return tuple(s["name"] for s in shipped_model_data(name)["species"])


def sibling(model) -> str | None:
    """The first shipped model, by name, other than ``model`` with its species."""
    names = [n for n in shipped_model_names() if n != model.name]
    return next((n for n in names if _species(n) == tuple(model.species)), None)


def _swappable(kind: str) -> bool:
    """Whether ``kind``'s unit integrates its own model's reactions under the
    coloured Jacobian, with a sibling to swap to (module docstring)."""
    unit = build_case(kind)
    if isinstance(unit, UnitGroup) or is_probe(unit) or has_no_state(unit):
        return False
    if isinstance(unit, CycleEventSource):
        return False  # located events refuse colored_jacobian=True
    return sibling(stream_model_of(unit, CASES[kind])) is not None


SWAPPABLE = [k for k in catalogue_kinds() if k in CASES and _swappable(k)]


def _total(plant):
    """``params -> Σ state(t_end)`` of ``plant``'s coloured solve."""

    def total(params):
        sol = plant.solve(WINDOW, t_eval=SAVED, params=params, integrator=COLOURED)
        return jnp.sum(sol.state[-1])

    return total


def test_the_kinds_cover_a_reacting_unit_of_each_shape():
    """The parametrization reaches the units the bug was seen in, so a change
    to the exclusions cannot quietly empty it."""
    assert {"cstr", "mbr", "ifas"} <= set(SWAPPABLE)


# Each case compiles three reverse-mode gradients: 27-150 s measured (the IFAS
# film the longest). The fast tier keeps a tank's swap, in
# tests/integration/test_inplace_unit_edits.py.
@pytest.mark.slow
@pytest.mark.parametrize("kind", SWAPPABLE)
def test_a_model_swapped_in_place_solves_as_a_plant_built_with_it(kind):
    """After a coloured gradient on the case's model, the unit's ``model`` set
    to its sibling: the edited plant's coloured solve and gradient equal those
    of a plant built with the sibling."""
    edited = one_unit_plant(kind)
    jax.grad(_total(edited.plant))(edited.plant.default_parameters())
    model = sibling(stream_model_of(edited.unit, CASES[kind]))
    edited.plant.units["u"].model = aquakin.load_model(model)
    fresh = one_unit_plant(kind, settings={**CASES[kind], "model": model}).plant

    assert edited.plant.parameter_names() == fresh.parameter_names()
    params = fresh.default_parameters()
    np.testing.assert_array_equal(edited.plant.default_parameters(), params)
    states = [np.asarray(p.solve(WINDOW, t_eval=SAVED, integrator=COLOURED).state)
              for p in (edited.plant, fresh)]
    np.testing.assert_array_equal(*states)
    np.testing.assert_array_equal(
        np.asarray(jax.grad(_total(edited.plant))(params)),
        np.asarray(jax.grad(_total(fresh))(params)),
    )
