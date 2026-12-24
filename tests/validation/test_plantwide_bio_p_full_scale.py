"""Finding: the plant-wide bio-P level describes neither of two full-scale plants.

``plantwide_bio_p`` at its own constants on WWTP Hardenberg (Meijer et al. 2001)
and WWTP Holten (van Veldhuizen et al. 1999), under inputs, ranges and acceptance
rules committed before its first run on either (``plantwide_full_scale``, where
they are written out):

- Hardenberg: 3 of 9 measured quantities pass (6 needed). Too little nitrate is
  denitrified (effluent 7.2 against 3.2 +/- 0.5 g N/m3), and the phosphorus
  conditions hold in the main case but not at every range end.
- Holten: 0 of 7 pass (5 needed). The plant does not nitrify: aerated phosphate
  falls to 0.004 g P/m3, below the 0.01 that halves the nitrifiers' growth.

Every run is recorded in ``plantwide_full_scale_results``. These tests rerun the
main case from the first start and hold it to its record, misses included, so a
change that moves a result, for better or worse, is seen and the record updated.
They carry no ``validates`` mark: this is a finding, not a validation. The
discussion is in ``.claude/notes/plantwide-model-design.md``.

About 10 minutes per plant.
"""

import pytest

from tests.validation import plantwide_full_scale as fs
from tests.validation.plantwide_full_scale_results import recorded

pytestmark = [pytest.mark.validation, pytest.mark.slow]


@pytest.mark.parametrize("plant_name", ["Hardenberg", "Holten"])
def test_the_main_case_is_stable_balanced_and_at_its_recorded_values(plant_name, tmp_path):
    """The steady state converges, GAOs seeded into it die back, its COD, N and P
    balances close (rule 3), and every counted quantity and the final phosphate
    are at their recorded values (1 % or 0.002 g/m3), on the same side of their
    bands."""
    runs = dict(fs.run_main(plant_name, tmp_path, starts=("nitrifying",), published=False))
    assert set(runs) == {"main, nitrifying", "GAO invasion, main state 0", "balances, main state 0"}
    assert fs.is_stable(runs["GAO invasion, main state 0"])
    assert max(runs["balances, main state 0"].values()) < fs.BALANCE_TOLERANCE
    record = recorded(plant_name, "main, nitrifying")
    found = {key: runs["main, nitrifying"]["quantities"][key] for key in record}
    assert found == pytest.approx(record, rel=0.01, abs=2e-3)
    assert fs.verdict(plant_name, [found])[1] == fs.verdict(plant_name, [record])[1]
