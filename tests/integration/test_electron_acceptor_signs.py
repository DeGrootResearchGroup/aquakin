"""Electron acceptors run one way: no model makes oxygen or takes up N2.

``check_conservation`` cannot see a set of reactions that runs its electron
acceptor backwards: when a model closes a reaction's COD and N balances with
O2 or N2 (an ``auto`` coefficient), the reaction balances whatever the sign
comes out to. A population that, in some state, releases oxygen or turns N2
back into nitrate or nitrite still conserves every quantity.

No shipped or example process produces oxygen (there are no phototrophs) or
fixes nitrogen, so the check is on the model's canonical reaction term
:meth:`~aquakin.core.model.CompiledModel.dCdt`, net of every reaction:
``dO2/dt <= 0`` and ``dN2/dt >= 0`` at every sampled state. Checking the net
term, not each reaction, lets a published form book a credit in one reaction
against a debit in another. The states are :func:`tests.helpers.random_states`:
each species drawn on a log scale around its default, with a random share set
to exactly zero, which reaches the depleted-store corners where such a flaw
shows (a population with stored PHA and no glycogen, for one).

The two species are found from the model's composition table, not their
names: oxygen is the species whose composition is exactly ``{COD: -1}``, and
N2 the one with nitrogen and -12/7 g COD per g N (its electron-accepting
capacity relative to ammonium). A model with no composition table, or with
neither species, has nothing to check.

Where a published model does run an acceptor backwards, the pair is listed in
``RECORDED_ACCEPTOR_REVERSALS`` with the reason. A pair that is reversed and
not listed fails; so does a listed pair that is no longer reversed at its
witness state in ``WITNESS_STATES``.
"""

import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import aquakin
from tests.helpers import ROOT, model_files, random_states, write_yaml

#: Random states drawn per species of each model.
N_PER_SPECIES = 100
#: The share of the species set to exactly zero in each state.
ZERO_SHARE = 0.3
#: A net rate this far past zero, relative to the gross flux of that species
#: through every reaction in that state, is round-off, not a reversal.
RELATIVE_TOL = 1e-9

#: "model file/species" pairs whose acceptor runs backwards in the model as
#: published. Each line says why. Do not add a pair to make the test pass: find
#: out which reactions reverse it. ``scripts/check_test_integrity.py`` reads this
#: table, so a new entry waits for the owner's ``test-weakening-approved``.
RECORDED_ACCEPTOR_REVERSALS = {
    # Polyphosphate storage runs backwards once XPP/XPAO exceeds its maximum:
    # the published ASM2d inhibition (K_MAX - XPP/XPAO)/(K_IPP + K_MAX - XPP/XPAO)
    # is negative for XPP/XPAO between K_MAX and K_MAX + K_IPP, and the
    # reversed storage row returns its oxygen (aerobic) or makes nitrate from N2
    # (anoxic). asm3_biop takes the same inhibition. The band is narrow, so the
    # sampled states hit it with some seeds and not others; the witness states
    # below pin it.
    "aquakin/models/asm2d.yaml/SO2",
    "aquakin/models/asm2d.yaml/SN2",
    "aquakin/models/asm3_biop.yaml/SO",
    "aquakin/models/asm3_biop.yaml/SN2",
    # The published metabolic model forms glycogen from PAO biomass, and the
    # glycogen row returns electron acceptor; with PHA consumption it nets to
    # PHA -> glycogen, which consumes acceptor, but the glycogen rate does not
    # require PHA consumption to be running. With the glycogen store empty and
    # stored PHA above about a tenth of the biomass, the PAOs release oxygen
    # (aerobic) and turn N2 into nitrate (anoxic). Kept as published (#1013).
    "aquakin/models/asm2d_tud.yaml/SO",
    "aquakin/models/asm2d_tud.yaml/SN2",
}

#: A state at which each recorded reversal happens (g/m3; unnamed species are 0).
WITNESS_STATES = {
    # Stored poly-P at 0.35 g P/g COD of PAO, between KMAX = 0.34 and
    # KMAX + KiPP = 0.36, where the inhibition is negative (above that its
    # numerator and denominator are both negative and it is positive again).
    "aquakin/models/asm2d.yaml/SO2": dict(
        SO2=2.0, SPO4=1.0, SALK=5.0, XPAO=1000.0, XPP=350.0, XPHA=50.0
    ),
    "aquakin/models/asm2d.yaml/SN2": dict(
        SNO3=5.0, SN2=10.0, SPO4=1.0, SALK=5.0, XPAO=1000.0, XPP=350.0, XPHA=50.0
    ),
    # asm3_biop: between Kmax_PAO = 0.2 and Kmax_PAO + KiPP_PAO = 0.25, with
    # no ammonium, so PAO growth stops. Aerobic at 0.24, where the inhibition
    # (-4) outweighs the PAOs' endogenous respiration.
    "aquakin/models/asm3_biop.yaml/SO": dict(
        SO=2.0, SPO4=1.0, SHCO=5.0, XPAO=1000.0, XPP=240.0, XPHA=50.0
    ),
    "aquakin/models/asm3_biop.yaml/SN2": dict(
        SNO=5.0, SN2=10.0, SPO4=10.0, SHCO=5.0, XPAO=1000.0, XPP=225.0, XPHA=200.0
    ),
    # No glycogen, stored PHA at a fifth of the biomass: aerobic, then anoxic.
    "aquakin/models/asm2d_tud.yaml/SO": dict(
        SO=2.0, SNH=10.0, SPO=10.0, SHCO=5.0, XPAO=1000.0, XPP=100.0, XPHA=200.0
    ),
    "aquakin/models/asm2d_tud.yaml/SN2": dict(
        SNO=5.0, SN2=10.0, SNH=10.0, SPO=10.0, SHCO=5.0, XPAO=1000.0, XPP=100.0, XPHA=200.0
    ),
}

#: N2's electron-accepting capacity relative to ammonium, g COD per g N: three
#: electrons per N, 8 g COD per electron-mole, 14 g N per mole.
N2_COD_PER_N = -24.0 / 14.0

#: The sign the net rate must not take: oxygen is never produced (+1), N2 is
#: never consumed (-1).
NEVER_PRODUCED, NEVER_CONSUMED = 1.0, -1.0


def _content(entry):
    return {q: v for q, v in entry.items() if v != 0.0}


def acceptors(composition):
    """``{species: direction}`` for the oxygen and N2 of a composition table,
    each with the sign its net rate must never take."""
    found = {}
    for species, entry in composition.items():
        content = _content(entry)
        if content == {"COD": -1.0}:
            found[species] = NEVER_PRODUCED
        elif set(content) == {"COD", "N"} and math.isclose(
            content["COD"] / content["N"], N2_COD_PER_N, rel_tol=1e-9
        ):
            found[species] = NEVER_CONSUMED
    return found


def _load(path):
    if path.startswith("aquakin/models/"):
        return aquakin.load_model(Path(path).stem)
    return aquakin.load_model_from_file(ROOT / path)


def reversed_acceptors(model, C=None):
    """The acceptors whose net rate in ``model`` takes the forbidden sign at
    some state of ``C``, ``(n_states, n_species)``; by default the sampled
    states."""
    params = model.default_parameters()
    found = acceptors(model.composition(params=params) or {})
    if not found:
        return set()
    fields = model.default_conditions().fields
    if C is None:
        C, _ = random_states(model, N_PER_SPECIES, ZERO_SHARE)
    rates, net = (
        np.asarray(jax.jit(jax.vmap(lambda c, f=f: f(c, params, fields, 0)))(jnp.asarray(C)))
        for f in (model.rates, model.dCdt)
    )
    assert np.all(np.isfinite(net)), f"{model.name}: non-finite at a non-negative state"
    stoich = np.abs(np.asarray(model.compute_stoich(params)))
    reversed_ = set()
    for species, direction in found.items():
        i = model.species_index[species]
        gross = np.abs(rates) @ stoich[:, i]
        if np.any(direction * net[:, i] > RELATIVE_TOL * gross):
            reversed_.add(species)
    return reversed_


def _recorded(path):
    return {
        pair.rsplit("/", 1)[1]
        for pair in RECORDED_ACCEPTOR_REVERSALS
        if pair.rsplit("/", 1)[0] == path
    }


@pytest.mark.parametrize("path", model_files())
def test_no_model_makes_oxygen_or_consumes_n2(path):
    """At every sampled state, net of every reaction, oxygen is not produced
    and N2 is not consumed, unless RECORDED_ACCEPTOR_REVERSALS says why."""
    found = reversed_acceptors(_load(path))
    assert found - _recorded(path) == set(), "runs backwards, not in RECORDED_ACCEPTOR_REVERSALS"


@pytest.mark.parametrize("pair", sorted(RECORDED_ACCEPTOR_REVERSALS))
def test_every_recorded_reversal_is_still_there(pair):
    """Each recorded reversal still happens at its witness state, so the list
    cannot outlive what it records. A witness is a fixed state, not a sampled
    one: the corner a reversal needs can be too rare for the random states to
    hit every time (asm2d's poly-P store above its maximum)."""
    path, species = pair.rsplit("/", 1)
    model = _load(path)
    C = np.array([[WITNESS_STATES[pair].get(s, 0.0) for s in model.species]])
    assert reversed_acceptors(model, C) == {species}


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("asm1", {"SO": NEVER_PRODUCED}),
        ("asm2d", {"SO2": NEVER_PRODUCED, "SN2": NEVER_CONSUMED}),
        # Nitrous oxide, nitric oxide and hydroxylamine are not N2.
        ("asm3_2step_n2o", {"SO2": NEVER_PRODUCED, "SN2": NEVER_CONSUMED}),
        ("wats_sewer", {"S_O": NEVER_PRODUCED}),
        ("adm1", {}),
    ],
)
def test_oxygen_and_n2_are_found_from_the_composition_table(name, expected):
    model = aquakin.load_model(name)
    assert acceptors(model.composition(params=model.default_parameters())) == expected


_REVERSING = """
model: {name: reversing}
species:
  - {name: S, composition: {COD: 1.0}}
  - {name: O, composition: {COD: -1.0}}
  - {name: NO3, composition: {COD: -4.571428571428571, N: 1.0}}
  - {name: N2, composition: {COD: -1.714285714285714, N: 1.0}}
parameters:
  k: {value: 1.0}
reactions:
  - name: respiration
    rate: "k * [S]"
    stoichiometry: {S: -1, O: -1}
  - name: backwards
    rate: "k * {rate}"
    stoichiometry: {stoichiometry}
"""


@pytest.mark.parametrize(
    ("rate", "stoichiometry", "found"),
    [
        # Releases more oxygen than respiration takes up wherever [O] > [S].
        ("[O]", "{O: 2}", {"O"}),
        # Turns N2 into nitrate.
        ("[N2]", "{N2: -1, NO3: 1}", {"N2"}),
        # Denitrification, the right way round.
        ("[NO3]", "{NO3: -1, N2: 1}", set()),
    ],
)
def test_the_check_finds_an_acceptor_run_backwards(tmp_path, rate, stoichiometry, found):
    text = _REVERSING.replace("{rate}", rate).replace("{stoichiometry}", stoichiometry)
    model = aquakin.load_model_from_file(write_yaml(tmp_path, text))
    assert reversed_acceptors(model) == found
