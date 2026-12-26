"""The files of ``examples/sumo``: what SUMO is asked to run, and the answers.

The committed workbooks are simulated from their text by the independent reader
(``tests/sumoslang_reader.py``) with SciPy, and must give the answers aquakin
wrote beside them.
"""

import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from tests.sumoslang_reader import Plant, read_xlsx

EXAMPLE = Path(__file__).parents[2] / "examples" / "sumo"
KIT = EXAMPLE / "My Process Code"
WORKBOOKS = ["asm1_by_hand", "asm1_exported"]


@pytest.fixture(scope="module")
def script():
    sys.path.insert(0, str(EXAMPLE))
    try:
        spec = importlib.util.spec_from_file_location("make_asm1_kit", EXAMPLE / "make_asm1_kit.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.path.remove(str(EXAMPLE))
        sys.modules.pop("asm1_by_hand", None)


def expected(name):
    with open(EXAMPLE / f"expected_{name}.csv") as file:
        header, *rows = csv.reader(file)
    return header, rows


def simulate(workbook, days, settings=None):
    plant = Plant(KIT, f"{workbook} test", settings)
    solution = solve_ivp(
        lambda t, y: plant.rhs(y),
        (0.0, days[-1]),
        plant.initial(),
        "BDF",
        t_eval=days,
        rtol=1e-8,
        atol=1e-9,
    )
    assert solution.success
    return [symbol for _, symbol in plant.states], solution.y


@pytest.mark.parametrize("workbook", WORKBOOKS)
def test_the_batch_test_gives_the_expected_answers(workbook):
    header, rows = expected("batch")
    table = np.array(rows, dtype=float)
    symbols, found = simulate(workbook, table[:, 0] / 24.0, {"Influent..Q": 0})
    assert symbols == header[1:]
    # The answers are written to six figures.
    np.testing.assert_allclose(found.T, table[:, 1:], rtol=1e-5)


@pytest.mark.parametrize("workbook", WORKBOOKS)
def test_the_steady_tank_gives_the_expected_answers(workbook):
    _, rows = expected("steady")
    symbols, found = simulate(workbook, [400.0])
    assert symbols == [row[0] for row in rows]
    np.testing.assert_allclose(found[:, 0], [float(row[1]) for row in rows], rtol=1e-5)


def test_the_committed_answers_are_aquakins(script):
    header, rows = expected("batch")
    species, found = script.batch()
    assert list(species) == header[1:]
    np.testing.assert_allclose(found, np.array(rows, dtype=float)[:, 1:], rtol=1e-5)
    _, rows = expected("steady")
    _, found = script.steady()
    np.testing.assert_allclose(found, [float(row[1]) for row in rows], rtol=1e-5)


def test_the_committed_workbooks_are_what_the_script_writes(script, tmp_path):
    script.write_kit(tmp_path)
    committed = {p.relative_to(KIT): p for p in KIT.rglob("*") if p.is_file()}
    written = {p.relative_to(tmp_path): p for p in tmp_path.rglob("*") if p.is_file()}
    assert committed.keys() == written.keys()
    for name, path in committed.items():
        if path.suffix == ".xlsx":
            assert read_xlsx(path) == read_xlsx(written[name]), name
        else:
            assert path.read_bytes() == written[name].read_bytes(), name


def test_the_batch_test_stays_where_the_programs_agree():
    """No concentration of the batch test reaches zero, where the two programs
    treat a negative state differently."""
    _, rows = expected("batch")
    assert np.array(rows, dtype=float)[:, 1:].min() > 0.02


def test_the_committed_bsm1_files_are_what_the_script_writes(tmp_path):
    spec = importlib.util.spec_from_file_location("make_bsm1_sheet", EXAMPLE / "make_bsm1_sheet.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.write_bsm1(tmp_path)
    committed = EXAMPLE / "bsm1"
    for name in ("bsm1_setup.xlsx", "asm1_bsm1.xlsx"):
        assert read_xlsx(tmp_path / name) == read_xlsx(committed / name), name
    # The growth rate is the benchmark's, not the model file's default of 6.
    parameters = read_xlsx(committed / "asm1_bsm1.xlsx")["Parameters"]
    (row,) = [r for (r, c), text in parameters.items() if (c, text) == (2, "muH")]
    assert parameters[row, 4] == "4"
    written, kept = (
        np.genfromtxt(folder / "dry_weather.tsv", skip_header=2) for folder in (tmp_path, committed)
    )
    np.testing.assert_allclose(written, kept, rtol=1e-12)
