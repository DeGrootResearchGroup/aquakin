"""Finding: the plant-wide bio-P level describes neither of two full-scale plants.

``plantwide_bio_p`` at its own constants on WWTP Hardenberg (Meijer et al. 2001)
and WWTP Holten (van Veldhuizen et al. 1999), under inputs, ranges and acceptance
rules committed before its first run on either (``plantwide_full_scale``, where
they are written out):

- Hardenberg: 3 of 9 measured quantities pass (6 needed). Too little nitrate is
  denitrified (effluent 7.2 against 3.2 +/- 0.5 g N/m3, and 7.0 as the level is now), and the phosphorus
  conditions hold in the main case but not at every range end.
- Holten: 0 of 7 pass (5 needed). The plant does not nitrify: aerated phosphate
  falls to 0.004 g P/m3, below the 0.01 that halves the nitrifiers' growth.

Every run is recorded in ``plantwide_full_scale_results``. These tests rerun the
main case from the first start and hold it to its rerun at the level's present
inert nitrogen content (``RERUN_INERT_N``; the verdicts rest on ``RECORDED``, at the
content before), misses included, so a
change that moves a result, for better or worse, is seen and the record updated.
They carry no ``validates`` mark: this is a finding, not a validation. The
discussion is in ``.claude/notes/plantwide-model-design.md``.

About 5 minutes per plant, most of it compiling the steady-state solver.
"""

import pytest

from tests.validation import plantwide_full_scale as fs
from tests.validation.plant_steady import ImplicitEuler
from tests.validation.plantwide_full_scale_results import RERUN_INERT_N, recorded

pytestmark = pytest.mark.validation


@pytest.fixture(scope="module", params=["Hardenberg", "Holten"])
def main_case(request, tmp_path_factory):
    """``(plant name, model, plant, parameters at the held solids, steady state,
    precise run)`` of the main case from the first start (raises if it does not
    converge). The run is an ``ImplicitEuler`` at ``fs.PRECISE``, compiled once
    with the one that settles the plant."""
    name = request.param
    case = fs.CASES[name]["main"]
    model = fs.model_with_organic_p(case.organic_p, tmp_path_factory.mktemp(name))
    plant, params = fs.build(name, model, case)
    run = ImplicitEuler(plant)
    found = fs.steady(name, plant, model, params, fs.start_state(plant, model, "nitrifying"), run)
    precise = run.at_tolerances(**fs.PRECISE)
    return name, model, plant, fs.at_waste(name, plant, params, found.q_waste), found, precise


@pytest.mark.slow
def test_the_main_case_is_at_its_recorded_values(main_case):
    """Every counted quantity and the final phosphate, to 1 % or 0.002 g/m3, on
    the same side of their bands as the record."""
    name, model, _, _, found, _ = main_case
    record = recorded(name, "main, nitrifying", RERUN_INERT_N)
    values = fs.quantities(name, model, found.streams)
    values = {key: values[key] for key in record}
    assert values == pytest.approx(record, rel=0.01, abs=2e-3)
    assert fs.verdict(name, [values])[1] == fs.verdict(name, [record])[1]


@pytest.mark.slow
def test_seeded_gaos_die_back(main_case):
    """Rule 3: the steady state is stable against both GAO groups."""
    _, model, plant, params, found, run = main_case
    assert fs.is_stable(fs.gao_invasion(plant, model, params, found.state, run))


@pytest.mark.slow
def test_cod_nitrogen_and_phosphorus_balance(main_case):
    """Rule 3: what enters over a day leaves, to 1e-4 of the inflow."""
    _, _, plant, params, found, run = main_case
    assert max(fs.imbalances(plant, params, found.state, run).values()) < fs.BALANCE_TOLERANCE
